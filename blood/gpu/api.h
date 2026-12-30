#ifndef COLIBRI_GPU_API_H
#define COLIBRI_GPU_API_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// The loader owns device buffers, indexed by Blood's matrix or LRU slot key.
// The backend never retains host pointers. run must finish before it returns.
// For experts, upload packs int8 data, padding to four bytes, then F32 scales.
#define GPU_ERROR_SIZE 256
#define GPU_ERROR(...) do { snprintf(error, GPU_ERROR_SIZE, __VA_ARGS__); return -1; } while (0)
typedef struct {
    int (*create)(void **state, char *error);
    void (*destroy)(void *state);
    int (*upload)(void *state, void **buffer, const void *data, size_t bytes,
                  const float *scales, size_t scale_bytes, char *error);
    void (*release)(void *state, void *buffer);
    int (*run)(void *state, void *buffer, const float *x, float *y, unsigned cols,
               unsigned rows, unsigned inner, unsigned dtype, char *error);
} gpu_api;

static inline size_t gpu_aligned(size_t bytes) { return (bytes + 3u) & ~(size_t)3u; }

#ifdef __cplusplus
extern "C"
#endif
const gpu_api *colibri_gpu_v2(void);
#endif
