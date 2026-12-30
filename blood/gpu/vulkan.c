#include "api.h"
#include "graph.h"
#include <vulkan/vulkan.h>

static const uint32_t shader[] =
#include "kernel.inc"
;

#define VK(call) do { VkResult result = (call); if (result != VK_SUCCESS) \
    GPU_ERROR("Vulkan %s failed (%d)", #call, (int)result); } while (0)

typedef struct {
    VkBuffer handle;
    VkDeviceMemory memory;
    void *map;
    size_t size;
} buffer;

typedef struct {
    VkInstance instance;
    VkDevice device;
    VkQueue queue;
    VkPhysicalDeviceMemoryProperties memory;
    VkPhysicalDeviceLimits limits;
    VkCommandPool pool;
    VkCommandBuffer cmd;
    VkDescriptorSetLayout bindings;
    VkPipelineLayout layout;
    VkPipeline pipeline;
    VkShaderModule module;
    VkDescriptorPool descriptors;
    VkDescriptorSet set;
    buffer staging, scratch;
    int graph_supported;
    struct vk_graph *graph;
} context;

typedef struct { uint32_t cols, rows, inner, mode; } operation;

static void clear(context *c, buffer *b) {
    if (b->map) vkUnmapMemory(c->device, b->memory);
    vkDestroyBuffer(c->device, b->handle, NULL);
    vkFreeMemory(c->device, b->memory, NULL);
    *b = (buffer){0};
}

static int allocate(context *c, buffer *b, size_t size, int staging, char *error) {
    if (b->size >= size) return 0;
    if (!staging && size > c->limits.maxStorageBufferRange)
        GPU_ERROR("Vulkan buffer needs %zu bytes, device storage buffer limit is %u",
                  size, c->limits.maxStorageBufferRange);
    clear(c, b);
    VkBufferCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                 (staging ? 0 : VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)
    };
    VK(vkCreateBuffer(c->device, &info, NULL, &b->handle));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device, b->handle, &req);
    VkMemoryPropertyFlags flags = staging ?
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT :
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    uint32_t index = 0;
    for (; index < c->memory.memoryTypeCount; index++) {
        if ((req.memoryTypeBits & (1u << index)) &&
            (c->memory.memoryTypes[index].propertyFlags & flags) == flags) break;
    }
    if (index == c->memory.memoryTypeCount) GPU_ERROR("Vulkan memory type unavailable");
    VkMemoryAllocateInfo mem = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = index
    };
    VK(vkAllocateMemory(c->device, &mem, NULL, &b->memory));
    VK(vkBindBufferMemory(c->device, b->handle, b->memory, 0));
    if (staging) VK(vkMapMemory(c->device, b->memory, 0, size, 0, &b->map));
    b->size = size;
    return 0;
}

static int choose_device(context *c, char *error) {
    VkPhysicalDevice devices[32], selected = VK_NULL_HANDLE;
    uint32_t count = 32, family = 0;
    VK(vkEnumeratePhysicalDevices(c->instance, &count, devices));
    int best = 0;
    for (uint32_t i = 0; i < count; i++) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(devices[i], &props);
        // An explicitly requested GPU must not silently run via a CPU ICD.
        int rank = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 3 :
                   props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2 :
                   props.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU ? 1 : 0;
        if (rank <= best) continue;
        VkQueueFamilyProperties queues[64];
        uint32_t n = 64;
        vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &n, queues);
        for (uint32_t j = 0; j < n; j++) {
            if (!(queues[j].queueFlags & VK_QUEUE_COMPUTE_BIT)) continue;
            best = rank;
            selected = devices[i];
            family = j;
            c->limits = props.limits;
            if (!(queues[j].queueFlags & VK_QUEUE_GRAPHICS_BIT)) break;
        }
    }
    if (!selected) GPU_ERROR("no Vulkan GPU with a compute queue");
    vkGetPhysicalDeviceMemoryProperties(selected, &c->memory);
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(selected, &props);
    if (c->graph_supported && props.apiVersion >= VK_API_VERSION_1_1) {
        VkPhysicalDeviceSubgroupProperties sub = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES };
        VkPhysicalDeviceProperties2 details = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &sub };
        vkGetPhysicalDeviceProperties2(selected, &details);
        const uint32_t ops = VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
        c->graph_supported = sub.subgroupSize == 32 && (sub.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT)
            && (sub.supportedOperations & ops) == ops && c->limits.maxComputeSharedMemorySize >= 4100 * 4;
    } else c->graph_supported = 0;
    float priority = 1.0f;
    VkDeviceQueueCreateInfo queue = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = family,
        .queueCount = 1, .pQueuePriorities = &priority
    };
    VkDeviceCreateInfo device = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &queue
    };
    VK(vkCreateDevice(selected, &device, NULL, &c->device));
    vkGetDeviceQueue(c->device, family, 0, &c->queue);
    VkCommandPoolCreateInfo pool = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = family
    };
    VK(vkCreateCommandPool(c->device, &pool, NULL, &c->pool));
    VkCommandBufferAllocateInfo cmd = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1
    };
    VK(vkAllocateCommandBuffers(c->device, &cmd, &c->cmd));
    return 0;
}

static int create(void **state, char *error) {
    context *c = calloc(1, sizeof(*c));
    if (!c) GPU_ERROR("Vulkan host memory allocation failed");
    *state = c;
    uint32_t version = VK_API_VERSION_1_0;
    PFN_vkEnumerateInstanceVersion enumerate = (PFN_vkEnumerateInstanceVersion)
        vkGetInstanceProcAddr(NULL, "vkEnumerateInstanceVersion");
    if (enumerate) VK(enumerate(&version));
    c->graph_supported = version >= VK_API_VERSION_1_1;
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .apiVersion = c->graph_supported ? VK_API_VERSION_1_1 : VK_API_VERSION_1_0 };
    VkInstanceCreateInfo instance = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
    VK(vkCreateInstance(&instance, NULL, &c->instance));
    if (choose_device(c, error)) return -1;

    VkDescriptorSetLayoutBinding entries[2];
    for (uint32_t i = 0; i < 2; i++) {
        entries[i] = (VkDescriptorSetLayoutBinding) {
            .binding = i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT
        };
    }
    VkDescriptorSetLayoutCreateInfo bindings = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 2, .pBindings = entries
    };
    VK(vkCreateDescriptorSetLayout(c->device, &bindings, NULL, &c->bindings));
    VkPushConstantRange parameters = { VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(graph_op) };
    VkPipelineLayoutCreateInfo layout = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &c->bindings,
        .pushConstantRangeCount = 1, .pPushConstantRanges = &parameters
    };
    VK(vkCreatePipelineLayout(c->device, &layout, NULL, &c->layout));
    VkShaderModuleCreateInfo module = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof(shader), .pCode = shader
    };
    VK(vkCreateShaderModule(c->device, &module, NULL, &c->module));
    VkComputePipelineCreateInfo pipeline = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = c->module, .pName = "main"
        },
        .layout = c->layout
    };
    VK(vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &pipeline, NULL, &c->pipeline));
    VkDescriptorPoolSize size = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 };
    VkDescriptorPoolCreateInfo pool = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &size
    };
    VK(vkCreateDescriptorPool(c->device, &pool, NULL, &c->descriptors));
    VkDescriptorSetAllocateInfo alloc = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = c->descriptors, .descriptorSetCount = 1, .pSetLayouts = &c->bindings
    };
    VK(vkAllocateDescriptorSets(c->device, &alloc, &c->set));
    return allocate(c, &c->staging, GRAPH_TILE, 1, error);
}

static void destroy(void *state) {
    context *c = state;
    if (c->device) {
        vkDeviceWaitIdle(c->device);
        clear(c, &c->staging);
        clear(c, &c->scratch);
        vkDestroyCommandPool(c->device, c->pool, NULL);
        vkDestroyDescriptorPool(c->device, c->descriptors, NULL);
        vkDestroyPipeline(c->device, c->pipeline, NULL);
        vkDestroyShaderModule(c->device, c->module, NULL);
        vkDestroyPipelineLayout(c->device, c->layout, NULL);
        vkDestroyDescriptorSetLayout(c->device, c->bindings, NULL);
        vkDestroyDevice(c->device, NULL);
    }
    if (c->instance) vkDestroyInstance(c->instance, NULL);
    free(c);
}

static int begin(context *c, char *error) {
    VkCommandBufferBeginInfo begin = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    VK(vkBeginCommandBuffer(c->cmd, &begin));
    return 0;
}

static int finish(context *c, char *error) {
    VK(vkEndCommandBuffer(c->cmd));
    VkSubmitInfo submit = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1,
        .pCommandBuffers = &c->cmd
    };
    VK(vkQueueSubmit(c->queue, 1, &submit, VK_NULL_HANDLE));
    VK(vkQueueWaitIdle(c->queue));
    return 0;
}

static void barrier(VkCommandBuffer cmd, VkPipelineStageFlags src, VkAccessFlags writes,
                    VkPipelineStageFlags dst, VkAccessFlags reads) {
    VkMemoryBarrier memory = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = writes, .dstAccessMask = reads
    };
    vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &memory, 0, NULL, 0, NULL);
}

static int upload(void *state, void **handle, const void *data, size_t bytes,
                  const float *scales, size_t scale_bytes, char *error) {
    context *c = state;
    if (!*handle) *handle = calloc(1, sizeof(buffer));
    buffer *b = *handle;
    if (!b) GPU_ERROR("Vulkan host buffer allocation failed");
    size_t padded = gpu_aligned(bytes), size = padded + scale_bytes;
    if (allocate(c, b, size, 0, error)) return -1;
    // Fixed-size staging bounds host-visible allocations even for a large
    // vocabulary matrix. Always copy whole words, including the final tail.
    for (size_t pos = 0; pos < size; pos += c->staging.size) {
        size_t n = size - pos < c->staging.size ? size - pos : c->staging.size;
        char *dst = c->staging.map;
        if (pos < bytes) {
            size_t count = bytes - pos < n ? bytes - pos : n;
            memcpy(dst, (const char *)data + pos, count);
            if (count < n) memset(dst + count, 0, gpu_aligned(count) - count);
        }
        if (pos + n > padded) {
            size_t at = pos > padded ? pos : padded;
            memcpy(dst + (at - pos), (const char *)scales + (at - padded), pos + n - at);
        }
        if (begin(c, error)) return -1;
        VkBufferCopy copy = { 0, pos, n };
        vkCmdCopyBuffer(c->cmd, c->staging.handle, b->handle, 1, &copy);
        if (finish(c, error)) return -1;
    }
    return 0;
}

static void release(void *state, void *handle) {
    clear(state, handle);
    free(handle);
}

static void dispatch(context *c, operation op) {
    uint32_t groups = op.mode == 1 ? op.inner : op.rows;
    // The guaranteed maximum in either dimension is at least 65535.
    uint32_t width = groups < 65535 ? groups : 65535;
    vkCmdPushConstants(c->cmd, c->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(op), &op);
    vkCmdDispatch(c->cmd, width, (groups + width - 1) / width, 1);
}

static void bind_buffers(context *c, buffer *b, buffer *scratch) {
    VkDescriptorBufferInfo info[] = {
        { b->handle, 0, b->size }, { scratch->handle, 0, scratch->size }
    };
    VkWriteDescriptorSet writes[2];
    for (uint32_t i = 0; i < 2; i++) {
        writes[i] = (VkWriteDescriptorSet) {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = c->set, .dstBinding = i,
            .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &info[i]
        };
    }
    vkUpdateDescriptorSets(c->device, 2, writes, 0, NULL);
}

static int run(void *state, void *handle, const float *x, float *y, unsigned cols,
               unsigned rows, unsigned inner, unsigned dtype, char *error) {
    context *c = state;
    buffer *b = handle;
    size_t input = cols * sizeof(float), output = rows * sizeof(float);
    if (allocate(c, &c->scratch, input + output + inner * sizeof(float), 0, error) ||
        allocate(c, &c->staging, input > output ? input : output, 1, error)) return -1;
    bind_buffers(c, b, &c->scratch);
    memcpy(c->staging.map, x, input);
    if (begin(c, error)) return -1;
    VkBufferCopy in = { 0, 0, input }, out = { input, 0, output };
    vkCmdCopyBuffer(c->cmd, c->staging.handle, c->scratch.handle, 1, &in);
    // This also makes preceding weight uploads on this queue visible.
    barrier(c->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    vkCmdBindPipeline(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipeline);
    vkCmdBindDescriptorSets(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->layout, 0, 1, &c->set, 0, NULL);
    if (inner) {
        dispatch(c, (operation){ cols, rows, inner, 1 });
        barrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    }
    dispatch(c, (operation){ cols, rows, inner, inner ? 2 : dtype });
    barrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    vkCmdCopyBuffer(c->cmd, c->scratch.handle, c->staging.handle, 1, &out);
    barrier(c->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    if (finish(c, error)) return -1;
    memcpy(y, c->staging.map, output);
    return 0;
}

const gpu_api *colibri_gpu_v2(void) {
    static const gpu_api api = { create, destroy, upload, release, run };
    return &api;
}

#include "vulkan_graph.inc"
