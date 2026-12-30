#include "graph.inc"

typedef struct vk_graph {
    buffer weights, scratch;
    uint32_t words, dim, logits, vocab;
    VkCommandBuffer cmd[4];
    VkPipeline pipelines[GRAPH_KINDS];
    VkFence fence;
} vk_graph;

static void graph_drop(void *state) {
    context *c = state;
    vk_graph *g = c->graph;
    if (!g) return;
    vkDeviceWaitIdle(c->device);
    if (g->cmd[0]) vkFreeCommandBuffers(c->device, c->pool, 4, g->cmd);
    for (unsigned i = 0; i < GRAPH_KINDS; ++i)
        vkDestroyPipeline(c->device, g->pipelines[i], NULL);
    vkDestroyFence(c->device, g->fence, NULL);
    clear(c, &g->weights);
    clear(c, &g->scratch);
    free(g);
    c->graph = NULL;
}

static int graph_begin(void *state, size_t weights, size_t scratch, uint32_t dim, char *error) {
    context *c = state;
    if (!c->graph_supported)
        GPU_ERROR("Vulkan graph requires Vulkan 1.1 and 32-lane compute subgroups with arithmetic and shuffle");
    vk_graph *g = c->graph = calloc(1, sizeof(vk_graph));
    if (!g) GPU_ERROR("Vulkan graph allocation failed");
    g->words = weights / 4;
    g->dim = dim;
    if (allocate(c, &g->weights, weights + GRAPH_TILE, 0, error) ||
        allocate(c, &g->scratch, scratch, 0, error)) return -1;
    bind_buffers(c, &g->weights, &g->scratch);
    VkCommandBufferAllocateInfo cmd = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 4
    };
    VK(vkAllocateCommandBuffers(c->device, &cmd, g->cmd));
    VkFenceCreateInfo fence = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VK(vkCreateFence(c->device, &fence, NULL, &g->fence));
#define CODE(k) [k] = {code##k, sizeof(code##k)}
    static const struct { const uint32_t *data; size_t bytes; } programs[GRAPH_KINDS] = {
        CODE(0), CODE(1), CODE(2), CODE(3), CODE(4), CODE(5), CODE(6), CODE(7), CODE(8),
        CODE(9), CODE(10), CODE(12), CODE(13), CODE(14), CODE(15), CODE(16), CODE(17)
    };
#undef CODE
    for (unsigned i = 0; i < GRAPH_KINDS; ++i) {
        if (!programs[i].data) continue;
        VkShaderModule module;
        VkShaderModuleCreateInfo info = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = programs[i].bytes, .pCode = programs[i].data };
        VK(vkCreateShaderModule(c->device, &info, NULL, &module));
        VkComputePipelineCreateInfo pipeline = {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = c->layout,
            .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module, .pName = "main" }
        };
        VkResult res = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &pipeline, NULL, &g->pipelines[i]);
        vkDestroyShaderModule(c->device, module, NULL);
        VK(res);
    }
    return 0;
}

static void graph_dispatch(context *c, VkCommandBuffer cmd, const graph_op *op) {
    uint32_t width = op->groups < 65535 ? op->groups : 65535;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->graph->pipelines[op->kind]);
    vkCmdPushConstants(cmd, c->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(*op), op);
    vkCmdDispatch(cmd, width, (op->groups + width - 1) / width, 1);
}

static int graph_put(void *state, uint32_t dst, uint32_t type, const void *data, size_t bytes, char *error) {
    context *c = state;
    vk_graph *g = c->graph;
    uint32_t stride = type ? disk_bytes(type) : 4;
    uint32_t limit = (GRAPH_TILE / stride) & ~1u;
    for (size_t offset = 0; offset < bytes;) {
        uint32_t count = (bytes - offset) / stride;
        if (count > limit) count = limit;
        size_t n = count * stride;
        memcpy(c->staging.map, (const char *)data + offset, n);
        VkBufferCopy copy = {0, (VkDeviceSize)(type ? g->words : dst) * 4, gpu_aligned(n)};
        if (begin(c, error)) return -1;
        vkCmdCopyBuffer(c->cmd, c->staging.handle, g->weights.handle, 1, &copy);
        if (type) {
            graph_op op = { .kind = 0, .groups = (count + 3) / 4, .a = g->words, .b = dst, .c = type, .d = count };
            barrier(c->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
            vkCmdBindDescriptorSets(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->layout, 0, 1, &c->set, 0, NULL);
            graph_dispatch(c, c->cmd, &op);
        }
        if (finish(c, error)) return -1;
        offset += n;
        dst += count * (type ? packed_words(type) : 1);
    }
    return 0;
}

static int projection(uint32_t kind) { return kind == 1 || kind >= 12; }

static int graph_record(void *state, const graph_op *ops, uint32_t count, uint32_t body, char *error) {
    context *c = state;
    vk_graph *g = c->graph;
    VkCommandBufferBeginInfo info = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    const VkPipelineStageFlags compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    const VkAccessFlags rw = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    g->logits = ops[count - 2].a;
    g->vocab = ops[count - 2].c;
    uint32_t pitch = ops[0].n;
    for (int mode = 0; mode < 4; ++mode) {
        int predict = mode & 1;
        VkCommandBuffer cmd = g->cmd[mode];
        VK(vkBeginCommandBuffer(cmd, &info));
        VkBufferCopy in[4] = { {0, 0, (g->dim + 8) * sizeof(float)} };
        for (unsigned r = 1; r < 4; ++r)
            in[r] = (VkBufferCopy){ (8 + r*g->dim) * 4, (8 + r*pitch) * 4, g->dim * 4 };
        vkCmdCopyBuffer(cmd, c->staging.handle, g->scratch.handle, mode >= 2 ? 4 : 1, in);
        barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | compute,
                VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, compute, rw);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->layout, 0, 1, &c->set, 0, NULL);
        for (uint32_t i = 0; i < (predict ? count : body); ++i) {
            if (!g->pipelines[ops[i].kind]) GPU_ERROR("missing Vulkan graph pipeline");
            // Consecutive projections on one input write disjoint rows.
            if (i && !(projection(ops[i].kind) && projection(ops[i-1].kind) && ops[i-1].b == ops[i].b))
                barrier(cmd, compute, VK_ACCESS_SHADER_WRITE_BIT, compute, rw);
            graph_op op = graph_shape(ops[i], mode, pitch);
            graph_dispatch(c, cmd, &op);
        }
        if (predict) {
            VkBufferCopy out = {4, 4, mode >= 2 ? 16 : 4};
            barrier(cmd, compute, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            vkCmdCopyBuffer(cmd, g->scratch.handle, c->staging.handle, 1, &out);
            barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                    VK_ACCESS_HOST_READ_BIT);
        }
        VK(vkEndCommandBuffer(cmd));
    }
    return 0;
}

static int graph_step(void *state, const float *x, uint32_t pos, int mode, uint32_t *answer, char *error) {
    context *c = state;
    vk_graph *g = c->graph;
    float *host = c->staging.map;
    host[0] = (float)pos;
    int rows = mode >= 2 ? 4 : 1;
    memcpy(host + 8, x, rows * g->dim * sizeof(float));
    VkSubmitInfo submit = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &g->cmd[mode]
    };
    VK(vkQueueSubmit(c->queue, 1, &submit, g->fence));
    VK(vkWaitForFences(c->device, 1, &g->fence, VK_TRUE, UINT64_MAX));
    VK(vkResetFences(c->device, 1, &g->fence));
    for (int i = 0; i < rows; ++i) answer[i] = (mode & 1) ? (uint32_t)host[1+i] : 0;
    return 0;
}

static int graph_logits(void *state, float *out, uint32_t count, char *error) {
    context *c = state;
    vk_graph *g = c->graph;
    if (g->vocab != count || count * sizeof(float) > c->staging.size) GPU_ERROR("invalid Vulkan logits size");
    VkBufferCopy copy = {g->logits * sizeof(float), 0, count * sizeof(float)};
    if (begin(c, error)) return -1;
    barrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    vkCmdCopyBuffer(c->cmd, g->scratch.handle, c->staging.handle, 1, &copy);
    barrier(c->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    if (finish(c, error)) return -1;
    memcpy(out, c->staging.map, copy.size);
    return 0;
}

const graph_api *colibri_graph_v1(void) {
    static const graph_api api = {graph_begin, graph_put, graph_record, graph_step, graph_drop, graph_logits};
    return &api;
}
