// Device code only. Blood loads the fatbinary with the CUDA Driver API.
#include <stdint.h>
struct graph_op {
    uint32_t kind, groups, a,b,c,d,e,f,g,h,i,j,k,l,m,n;
};
#include <cuda_runtime.h>
#include <cuda_fp16.h>

// One warp per row. All lanes participate in the reduction, even for
// matrices narrower than a warp or with a non-multiple-of-32 column count.
__device__ static float warp_sum(float v) {
    for (unsigned delta = 16; delta; delta /= 2)
        v += __shfl_down_sync(0xffffffff, v, delta);
    return v;
}

template <class Weight>
__device__ static void project(const Weight *__restrict__ w, const float *__restrict__ scale,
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

__device__ static void swiglu(const int8_t *__restrict__ w, const float *__restrict__ scale,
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
__device__ static void packed(const uint8_t *__restrict__ w, const float *__restrict__ x,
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


extern "C" __global__ void graph_11(graph_op p, uint *weights, float *x) {
    unsigned cols = p.a, rows = p.b, inner = p.c, mode = p.d;
    float *y = x + cols, *hidden = y + rows;
    auto w = (const uint8_t *)weights;
    const unsigned stride = cols * inner;
    const float *scales = (const float *)(w + ((3u * stride + 3u) & ~3u));
    switch (mode) {
        case 0: project((const float *)w, nullptr, x, y, rows, cols); break;
        case 1: swiglu((const int8_t *)w, scales, x, hidden, inner, cols); break;
        case 2: project((const int8_t *)w + 2 * stride, scales + 2 * inner, hidden, y, rows, inner); break;
        case 12: packed<12>(w, x, y, rows, cols); break;
        case 13: packed<13>(w, x, y, rows, cols); break;
        case 14: packed<14>(w, x, y, rows, cols); break;
    }
}

#include "kernels.inc"
#define ENTRY(k) extern "C" __global__ void graph_##k(graph_op p, uint *w, float *v) { execute_graph<k>(p,w,v); }
ENTRY(0) ENTRY(1) ENTRY(2) ENTRY(3) ENTRY(4) ENTRY(5) ENTRY(6) ENTRY(7) ENTRY(8)
ENTRY(9) ENTRY(10) ENTRY(12) ENTRY(13) ENTRY(14) ENTRY(15) ENTRY(16) ENTRY(17)
