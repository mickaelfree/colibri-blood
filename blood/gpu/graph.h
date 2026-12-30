#ifndef COLIBRI_GRAPH_H
#define COLIBRI_GRAPH_H

// A plan is built by Blood after GGUF shape checks. It is never deserialized.
// All addresses are word offsets, not pointers. The only mutable inputs per
// step are the position and one or four embeddings. See graph.blood and kernels.inc.
typedef struct {
    uint32_t kind, groups, a,b,c,d,e,f,g,h,i,j,k,l,m,n;
} graph_op;

#define GRAPH_TILE (8u << 20)
#define GRAPH_KINDS 18
#define GRAPH_THREADS 128

// Mode bit 0 selects logits, bit 1 selects four consecutive tokens.
// Words 0..7 carry the position and up to four greedy answers.
static inline graph_op graph_shape(graph_op op, int mode, uint32_t pitch) {
    op.n = pitch;
    op.m = mode >= 2 ? 3 : 0;
    if (op.kind >= 12) {
        // Packed GEMV assigns two rows per warp, four in batch mode.
        uint32_t rows = op.m ? 4 : 2;
        if (op.m) op.kind += 3;
        op.groups = (op.groups + rows - 1) / rows;
    } else if (op.m && op.kind != 6 && op.kind != 7) {
        op.groups *= 4;
    }
    return op;
}

typedef struct {
    int (*begin)(void *, size_t, size_t, uint32_t, char *);
    int (*put)(void *, uint32_t, uint32_t, const void *, size_t, char *);
    int (*record)(void *, const graph_op *, uint32_t, uint32_t, char *);
    int (*step)(void *, const float *, uint32_t, int, uint32_t *, char *);
    void (*drop)(void *);
    int (*logits)(void *, float *, uint32_t, char *);
} graph_api;
#ifdef __cplusplus
extern "C"
#endif
const graph_api *colibri_graph_v1(void);

// The upload pass expands only scales. Quantized codes retain their bits.
static inline uint32_t disk_bytes(uint32_t type) {
    return type == 12 ? 144 : type == 13 ? 176 : type == 14 ? 210 : 0;
}
static inline uint32_t packed_words(uint32_t type) {
    return type == 12 ? 48 : type == 13 ? 56 : type == 14 ? 64 : 0;
}
#endif
