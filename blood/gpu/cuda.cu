#include "api.h"
#include "graph.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>

// One warp per row. All lanes participate in the reduction, even for
// matrices narrower than a warp or with a non-multiple-of-32 column count.
static constexpr unsigned threads = 256;
static unsigned blocks(unsigned rows) { return (rows + threads / 32 - 1) / (threads / 32); }

__device__ static float warp_sum(float v) {
    for (unsigned delta = 16; delta; delta /= 2)
        v += __shfl_down_sync(0xffffffff, v, delta);
    return v;
}

template <class Weight>
__global__ static void project(const Weight *__restrict__ w, const float *__restrict__ scale,
                               const float *__restrict__ x, float *y, unsigned rows, unsigned cols) {
    const unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const unsigned lane = threadIdx.x % 32;
    if (row >= rows) return;
    w += (size_t)row * cols;
    float sum = 0;
    for (unsigned i = lane; i < cols; i += 32)
        sum = fmaf((float)w[i], x[i], sum);
    sum = warp_sum(sum);
    if (!lane) y[row] = scale ? sum * scale[row] : sum;
}

__global__ static void swiglu(const int8_t *__restrict__ w, const float *__restrict__ scale,
                              const float *__restrict__ x, float *hidden, unsigned inner, unsigned cols) {
    const unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const unsigned lane = threadIdx.x % 32;
    if (row >= inner) return;
    w += row * cols;
    float gate = 0, up = 0;
    for (unsigned i = lane; i < cols; i += 32) {
        gate = fmaf((float)w[i], x[i], gate);
        up = fmaf((float)w[inner * cols + i], x[i], up);
    }
    gate = warp_sum(gate);
    up = warp_sum(up);
    if (!lane) {
        gate *= scale[row];
        up *= scale[inner + row];
        hidden[row] = gate / (1.0f + expf(-gate)) * up;
    }
}

// One warp handles the eight 32-value groups of each GGML K-block.
// All block sizes and FP16 fields are multiples of two bytes.
template <unsigned type>
__global__ static void packed(const uint8_t *__restrict__ w, const float *__restrict__ x,
                              float *y, unsigned rows, unsigned cols) {
    constexpr unsigned bytes = type == 12 ? 144 : type == 13 ? 176 : 210;
    const unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const unsigned lane = threadIdx.x % 32;
    if (row >= rows) return;
    w += (size_t)row * (cols / 256) * bytes;
    float sum = 0;
    for (unsigned base = 0; base < cols; base += 256, w += bytes) {
        const float d = __half2float(*(const __half *)(w + (type == 14 ? 208 : 0)));
        const float minimum = type == 14 ? 0 : __half2float(*(const __half *)(w + 2));
        #pragma unroll
        for (unsigned group = 0; group < 8; group++) {
            float value;
            if (type == 14) {
                unsigned lo = w[(group / 4) * 64 + (group % 2) * 32 + lane];
                unsigned hi = w[128 + (group / 4) * 32 + lane];
                lo = (lo >> (group / 2 % 2 * 4)) & 15;
                hi = (hi >> (group % 4 * 2)) & 3;
                int scale = (int8_t)w[192 + group * 2 + lane / 16];
                value = d * scale * ((int)(lo | (hi << 4)) - 32);
            } else {
                const unsigned a = w[4 + group % 4], b = w[8 + group % 4], c = w[12 + group % 4];
                unsigned scale = group < 4 ? a & 63 : (c & 15) | ((a >> 6) << 4);
                unsigned bias = group < 4 ? b & 63 : (c >> 4) | ((b >> 6) << 4);
                unsigned q = (w[bytes - 128 + group / 2 * 32 + lane] >> (group % 2 * 4)) & 15;
                if (type == 13) q |= ((w[16 + lane] >> group) & 1) << 4;
                value = d * scale * q - minimum * bias;
            }
            sum = fmaf(value, x[base + group * 32 + lane], sum);
        }
    }
    sum = warp_sum(sum);
    if (!lane) y[row] = sum;
}

#define CUDA(call) do { cudaError_t code = (call); if (code != cudaSuccess) \
    GPU_ERROR("CUDA %s: %s", #call, cudaGetErrorString(code)); } while (0)

struct context { struct cuda_graph *graph; float *scratch; size_t capacity; };

static int create(void **state, char *error) {
    CUDA(cudaSetDevice(0));
    *state = calloc(1, sizeof(context));
    if (!*state) GPU_ERROR("CUDA host memory allocation failed");
    return 0;
}

static void destroy(void *state) {
    context *c = (context *)state;
    cudaFree(c->scratch);
    free(c);
}

static int upload(void *, void **buffer, const void *data, size_t bytes,
                  const float *scales, size_t scale_bytes, char *error) {
    if (!*buffer) CUDA(cudaMalloc(buffer, gpu_aligned(bytes) + scale_bytes));
    CUDA(cudaMemcpy(*buffer, data, bytes, cudaMemcpyHostToDevice));
    if (scale_bytes)
        CUDA(cudaMemcpy((char *)*buffer + gpu_aligned(bytes), scales, scale_bytes, cudaMemcpyHostToDevice));
    return 0;
}

static void release(void *, void *buffer) { cudaFree(buffer); }

static int run(void *state, void *buffer, const float *input, float *output,
               unsigned cols, unsigned rows, unsigned inner, unsigned dtype, char *error) {
    context *c = (context *)state;
    const size_t count = (size_t)cols + rows + inner;
    if (c->capacity < count) {
        CUDA(cudaFree(c->scratch));
        c->scratch = nullptr;
        c->capacity = 0;
        CUDA(cudaMalloc(&c->scratch, count * sizeof(float)));
        c->capacity = count;
    }
    float *x = c->scratch, *y = x + cols, *hidden = y + rows;
    CUDA(cudaMemcpy(x, input, cols * sizeof(float), cudaMemcpyHostToDevice));
    if (dtype) {
        const uint8_t *w = (const uint8_t *)buffer;
        if (dtype == 12) packed<12><<<blocks(rows), threads>>>(w, x, y, rows, cols);
        if (dtype == 13) packed<13><<<blocks(rows), threads>>>(w, x, y, rows, cols);
        if (dtype == 14) packed<14><<<blocks(rows), threads>>>(w, x, y, rows, cols);
    } else if (inner) {
        const int8_t *w = (const int8_t *)buffer;
        const size_t stride = (size_t)cols * inner;
        const float *s = (const float *)(w + gpu_aligned(3 * stride));
        swiglu<<<blocks(inner), threads>>>(w, s, x, hidden, inner, cols);
        CUDA(cudaGetLastError());
        project<<<blocks(rows), threads>>>(w + 2 * stride, s + 2 * inner, hidden, y, rows, inner);
    } else {
        project<<<blocks(rows), threads>>>((const float *)buffer, nullptr, x, y, rows, cols);
    }
    CUDA(cudaGetLastError());
    CUDA(cudaMemcpy(output, y, rows * sizeof(float), cudaMemcpyDeviceToHost));
    return 0;
}

extern "C" const gpu_api *colibri_gpu_v2(void) {
    static const gpu_api api = { create, destroy, upload, release, run };
    return &api;
}

#include "cuda_graph.inc"
