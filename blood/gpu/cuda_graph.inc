#include "kernels.inc"

struct cuda_graph {
    uint *w, words, dim, pitch, logits, vocab;
    float *v, *host;
    cudaStream_t stream;
    cudaGraphExec_t exec[4];
};

static void graph_drop(void *state) {
    context *c = (context *)state;
    cuda_graph *g = c->graph;
    if (!g) return;
    if (g->stream) cudaStreamSynchronize(g->stream);
    for (auto exec : g->exec) if (exec) cudaGraphExecDestroy(exec);
    if (g->stream) cudaStreamDestroy(g->stream);
    if (g->host) cudaFreeHost(g->host);
    if (g->v) cudaFree(g->v);
    if (g->w) cudaFree(g->w);
    free(g);
    c->graph = nullptr;
    cudaGetLastError();
}

static int graph_begin(void *state, size_t weights, size_t scratch, uint32_t dim, char *error) {
    size_t available, total;
    CUDA(cudaMemGetInfo(&available, &total));
    if (weights + GRAPH_TILE + scratch + (128u << 20) > available || weights > UINT32_MAX - GRAPH_TILE)
        GPU_ERROR("insufficient free CUDA memory for resident graph");
    cuda_graph *g = ((context *)state)->graph = (cuda_graph *)calloc(1, sizeof(cuda_graph));
    if (!g) GPU_ERROR("CUDA graph host allocation failed");
    g->words = weights / 4;
    g->dim = dim;
    CUDA(cudaStreamCreateWithFlags(&g->stream, cudaStreamNonBlocking));
    CUDA(cudaMalloc(&g->w, weights + GRAPH_TILE));
    CUDA(cudaMalloc(&g->v, scratch));
    CUDA(cudaMallocHost(&g->host, (4 * dim + 8) * sizeof(float)));
    memset(g->host, 0, 8 * sizeof(float));
    return 0;
}

static int graph_put(void *state, uint32_t dst, uint32_t type, const void *data, size_t bytes, char *error) {
    cuda_graph *g = ((context *)state)->graph;
    if (!type) {
        CUDA(cudaMemcpyAsync(g->w + dst, data, bytes, cudaMemcpyHostToDevice, g->stream));
        // Blood may release a decoded Q8 buffer immediately after this call.
        CUDA(cudaStreamSynchronize(g->stream));
        return 0;
    }
    const uint stride = disk_bytes(type);
    const uint limit = (GRAPH_TILE / stride) & ~1u;
    for (size_t offset = 0; offset < bytes;) {
        uint count = (bytes - offset) / stride;
        if (count > limit) count = limit;
        graph_op op = {0, (count + 3) / 4, g->words, dst, type, count};
        CUDA(cudaMemcpyAsync(g->w + g->words, (const char *)data + offset, count * stride,
                             cudaMemcpyHostToDevice, g->stream));
        execute_graph<0><<<op.groups, GRAPH_THREADS, 0, g->stream>>>(op, g->w, g->v);
        CUDA(cudaGetLastError());
        offset += count * stride;
        dst += count * packed_words(type);
    }
    return 0;
}

static cudaError_t capture_steps(cuda_graph *g, const graph_op *ops, uint count, int mode) {
    cudaError_t status = cudaMemcpyAsync(g->v, g->host, (g->dim + 8) * sizeof(float),
                                         cudaMemcpyHostToDevice, g->stream);
    if (status != cudaSuccess) return status;
    if (mode >= 2) {
        status = cudaMemcpy2DAsync(g->v + 8 + g->pitch, g->pitch * sizeof(float),
                                   g->host + 8 + g->dim, g->dim * sizeof(float),
                                   g->dim * sizeof(float), 3, cudaMemcpyHostToDevice, g->stream);
        if (status != cudaSuccess) return status;
    }
    for (uint i = 0; i < count; ++i) {
        graph_op op = graph_shape(ops[i], mode, g->pitch);
#define LAUNCH(k) case k: execute_graph<k><<<op.groups, GRAPH_THREADS, 0, g->stream>>>(op, g->w, g->v); break
        switch (op.kind) {
            LAUNCH(1); LAUNCH(2); LAUNCH(3); LAUNCH(4); LAUNCH(5); LAUNCH(6);
            LAUNCH(7); LAUNCH(8); LAUNCH(9); LAUNCH(10); LAUNCH(12); LAUNCH(13); LAUNCH(14);
            LAUNCH(15); LAUNCH(16); LAUNCH(17);
            default: return cudaErrorInvalidValue;
        }
#undef LAUNCH
    }
    if (mode & 1) return cudaMemcpyAsync(g->host + 1, g->v + 1, (mode >= 2 ? 4 : 1) * sizeof(float), cudaMemcpyDeviceToHost, g->stream);
    return cudaGetLastError();
}

static int graph_record(void *state, const graph_op *ops, uint32_t count, uint32_t body, char *error) {
    cuda_graph *g = ((context *)state)->graph;
    CUDA(cudaStreamSynchronize(g->stream));
    g->logits = ops[count - 2].a;
    g->vocab = ops[count - 2].c;
    g->pitch = ops[0].n;
    for (int i = 0; i < 4; ++i) {
        cudaGraph_t graph = nullptr;
        CUDA(cudaStreamBeginCapture(g->stream, cudaStreamCaptureModeThreadLocal));
        cudaError_t status = capture_steps(g, ops, (i & 1) ? count : body, i);
        cudaError_t end = cudaStreamEndCapture(g->stream, &graph);
        if (status == cudaSuccess) status = end;
        if (status == cudaSuccess) status = cudaGraphInstantiate(&g->exec[i], graph, nullptr, nullptr, 0);
        if (graph) cudaGraphDestroy(graph);
        CUDA(status);
        CUDA(cudaGraphUpload(g->exec[i], g->stream));
    }
    CUDA(cudaStreamSynchronize(g->stream));
    return 0;
}

static int graph_step(void *state, const float *x, uint32_t pos, int mode, uint32_t *answer, char *error) {
    cuda_graph *g = ((context *)state)->graph;
    g->host[0] = (float)pos;
    int rows = mode >= 2 ? 4 : 1;
    memcpy(g->host + 8, x, rows * g->dim * sizeof(float));
    CUDA(cudaGraphLaunch(g->exec[mode], g->stream));
    CUDA(cudaStreamSynchronize(g->stream));
    for (int i = 0; i < rows; ++i) answer[i] = (mode & 1) ? (uint32_t)g->host[1+i] : 0;
    return 0;
}

static int graph_logits(void *state, float *out, uint32_t count, char *error) {
    cuda_graph *g = ((context *)state)->graph;
    if (g->vocab != count) GPU_ERROR("invalid CUDA logits size");
    CUDA(cudaMemcpy(out, g->v + g->logits, count * sizeof(float), cudaMemcpyDeviceToHost));
    return 0;
}

extern "C" const graph_api *colibri_graph_v1(void) {
    static const graph_api api = {graph_begin, graph_put, graph_record, graph_step, graph_drop, graph_logits};
    return &api;
}
