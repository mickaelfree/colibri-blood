// Linux loader. A CPU-only build needs neither GPU headers nor driver libraries.
#define _POSIX_C_SOURCE 200809L
#include "api.h"
#include "graph.h"
#include <dlfcn.h>
#include <limits.h>
#include <unistd.h>

typedef struct {
    void **tiles;
    size_t count;
    uint64_t id;
    unsigned rows, cols, inner, dtype;
} slot;

typedef struct {
    slot *entries;
    size_t count;
} table;

typedef struct {
    void *library, *state;
    const gpu_api *api;
    table dense, experts;
    const graph_api *graph;
    size_t words, dimension, scratch;
    int ready;
} session;

static void discard(session *s, slot *w) {
    for (size_t i = 0; i < w->count; i++)
        if (w->tiles[i]) s->api->release(s->state, w->tiles[i]);
    free(w->tiles);
    *w = (slot){0};
}

static void clear(session *s, table *t) {
    for (size_t i = 0; i < t->count; i++) discard(s, &t->entries[i]);
    free(t->entries);
}

void colibri_gpu_close(uint64_t device) {
    session *s = (session *)(uintptr_t)device;
    if (!s) return;
    if (s->graph) s->graph->drop(s->state);
    clear(s, &s->dense);
    clear(s, &s->experts);
    if (s->state) s->api->destroy(s->state);
    if (s->library) dlclose(s->library);
    free(s);
}

uint64_t colibri_gpu_open(uint32_t kind, char *error, size_t len) {
    if (len < GPU_ERROR_SIZE) return 0;
    session *s = calloc(1, sizeof(*s));
    if (!s) {
        snprintf(error, len, "cannot allocate GPU session");
        return 0;
    }
    // Never search the model directory or the working directory for code.
    const char *name = kind == 1 ? "libcolibri_cuda.so" : "libcolibri_vulkan.so";
    char path[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", path, sizeof(path) - 1);
    if (n <= 0 || (size_t)n >= sizeof(path) - 1) {
        snprintf(error, len, "cannot locate the executable via /proc/self/exe");
        goto failed;
    }
    path[n] = 0;
    char *slash = strrchr(path, '/');
    if (!slash || (size_t)(slash - path) + 2 + strlen(name) > sizeof(path)) {
        snprintf(error, len, "invalid GPU library path");
        goto failed;
    }
    strcpy(slash + 1, name);
    s->library = dlopen(path, RTLD_LOCAL | RTLD_NOW);
    if (!s->library) {
        snprintf(error, len, "cannot load %s beside executable: %s", name, dlerror());
        goto failed;
    }
    const gpu_api *(*entry)(void) = dlsym(s->library, "colibri_gpu_v2");
    if (!entry || !(s->api = entry())) {
        snprintf(error, len, "incompatible GPU library %s", name);
        goto failed;
    }
    if (s->api->create(&s->state, error)) goto failed;
    return (uintptr_t)s;
failed:
    colibri_gpu_close((uintptr_t)s);
    return 0;
}

static int dispatch(session *s, uint64_t key, uint64_t id, const void *data, size_t bytes,
                    const float *scales, size_t ns, const float *x, float *y,
                    size_t cols, size_t rows, size_t inner, unsigned dtype, char *error) {
    if (!s || !cols || !rows || cols > 0x7fffffffu || rows > 0x7fffffffu ||
        inner > UINT32_MAX || (inner && bytes > UINT32_MAX)) {
        GPU_ERROR("invalid GPU dispatch dimensions");
    }
    // Transient keys serve streamed matrices. Their contents can change on
    // every call, even if a key repeats. Never insert them in a cache.
    slot transient = {0};
    slot *w = &transient;
    if (key < 1000000) {
        table *t = inner ? &s->experts : &s->dense;
        if (key >= t->count) {
            size_t count = (key + 1) * 2;
            slot *entries = realloc(t->entries, count * sizeof(*entries));
            if (!entries) GPU_ERROR("cannot allocate GPU buffer table");
            memset(entries + t->count, 0, (count - t->count) * sizeof(*entries));
            t->entries = entries;
            t->count = count;
        }
        w = &t->entries[key];
    }
    // Keep each matrix tile within Vulkan's guaranteed 128 MiB storage
    // buffer range. Split on row boundaries, including for 210-byte Q6_K
    // blocks. The expert's three projections stay in a single allocation.
    const size_t stride = bytes / rows;
    const size_t height = inner ? rows : (128u << 20) / stride;
    if (!height) GPU_ERROR("GPU matrix row exceeds 128 MiB");
    if (w->tiles && (w->rows != rows || w->cols != cols || w->inner != inner || w->dtype != dtype))
        GPU_ERROR("GPU key reused with different dimensions");
    if (!w->tiles) {
        size_t count = (rows + height - 1) / height;
        w->tiles = calloc(count, sizeof(*w->tiles));
        if (!w->tiles) GPU_ERROR("cannot allocate GPU tile table");
        w->count = count;
        w->rows = rows;
        w->cols = cols;
        w->inner = inner;
        w->dtype = dtype;
    }
    int status = 0;
    for (size_t i = 0, row = 0; i < w->count; i++, row += height) {
        size_t n = rows - row < height ? rows - row : height;
        void **tile = &w->tiles[i];
        if (!*tile || w->id != id)
            status = s->api->upload(s->state, tile, (const char *)data + row * stride,
                                    n * stride, scales, ns * sizeof(float), error);
        if (!status)
            status = s->api->run(s->state, *tile, x, y + row, cols, n, inner, dtype, error);
        if (status) break;
        if (w == &transient) {
            s->api->release(s->state, *tile);
            *tile = NULL;
        }
    }
    w->id = id;
    if (status || w == &transient) discard(s, w);
    return status;
}

int32_t colibri_gpu_dense(uint64_t device, uint64_t key, const float *w, size_t nw,
                          const float *x, size_t nx, float *y, size_t ny,
                          char *error, size_t len) {
    if (len < GPU_ERROR_SIZE) return -1;
    if (!nx || nw % nx || nw / nx != ny || nw > SIZE_MAX / sizeof(float))
        GPU_ERROR("invalid GPU matrix dimensions");
    return dispatch((session *)(uintptr_t)device, key, 0, w, nw * sizeof(float),
                    NULL, 0, x, y, nx, ny, 0, 0, error);
}

int32_t colibri_gpu_expert(uint64_t device, uint64_t key, uint64_t id, const uint8_t *w, size_t nw,
                           const float *scales, size_t ns, const float *x, size_t nx, uint64_t inner,
                           float *y, size_t ny, char *error, size_t len) {
    if (len < GPU_ERROR_SIZE) return -1;
    if (!inner || inner > 131072 || nx > 65536 || nx != ny ||
        nw != 3 * inner * nx || ns != 2 * inner + nx)
        GPU_ERROR("invalid GPU expert dimensions");
    return dispatch((session *)(uintptr_t)device, key, id, w, nw, scales, ns, x, y, nx, ny, inner, 0, error);
}

int32_t colibri_gpu_packed(uint64_t device, uint64_t key, uint64_t dtype, const uint8_t *raw,
                           size_t n, const float *x, size_t nx, float *y, size_t ny,
                           char *error, size_t len) {
    if (len < GPU_ERROR_SIZE) return -1;
    size_t bytes = dtype == 12 ? 144 : dtype == 13 ? 176 : dtype == 14 ? 210 : 0;
    if (!bytes || !nx || !ny || nx % 256 || n % bytes || n / bytes % ny ||
        n / bytes / ny != nx / 256)
        GPU_ERROR("invalid packed GPU dimensions or type");
    return dispatch((session *)(uintptr_t)device, key, 0, raw, n, NULL, 0, x, y, nx, ny, 0, dtype, error);
}

// A v2 plugin without the optional graph extension still runs projections.
void colibri_graph_clear(uint64_t device) {
    session *s = (session *)(uintptr_t)device;
    if (s && s->graph) {
        s->graph->drop(s->state);
        s->graph = NULL;
        s->ready = 0;
    }
}

int32_t colibri_graph_begin(uint64_t device, uint64_t weights, uint64_t scratch,
                            uint64_t dim, char *error, size_t len) {
    if (len < GPU_ERROR_SIZE) return -1;
    session *s = (session *)(uintptr_t)device;
    if (!s || s->graph || !weights || !dim || dim > 65536 || scratch < dim + 4 ||
        weights > UINT32_MAX / 4 || scratch > UINT32_MAX / 4)
        GPU_ERROR("invalid graph size");
    const graph_api *(*entry)(void) = dlsym(s->library, "colibri_graph_v1");
    if (!entry || !(s->graph = entry())) GPU_ERROR("GPU module lacks graph support");
    s->words = weights;
    s->dimension = dim;
    s->scratch = scratch;
    return s->graph->begin(s->state, weights * 4, scratch * 4, dim, error);
}

int32_t colibri_graph_put(uint64_t device, uint64_t offset, uint64_t type,
                          const void *raw, size_t bytes, char *error, size_t len) {
    if (len < GPU_ERROR_SIZE) return -1;
    session *s = (session *)(uintptr_t)device;
    if (!s || !s->graph || s->ready || offset >= s->words || type > 14 || !bytes)
        GPU_ERROR("invalid graph upload");
    unsigned stride = type ? disk_bytes(type) : 4;
    if (!stride || bytes % stride || bytes / stride > (s->words - offset) / (type ? packed_words(type) : 1))
        GPU_ERROR("invalid graph weight span");
    return s->graph->put(s->state, offset, type, raw, bytes, error);
}

int32_t colibri_graph_record(uint64_t device, const uint32_t *words, size_t n,
                             uint64_t body, char *error, size_t len) {
    if (len < GPU_ERROR_SIZE) return -1;
    session *s = (session *)(uintptr_t)device;
    if (!s || !s->graph || s->ready || !body || n % 16 || body >= n/16 || n/16 > 32768)
        GPU_ERROR("invalid graph length");
    graph_op *ops = malloc(n * sizeof(*ops) / 16);
    if (!ops) GPU_ERROR("graph host allocation failed");
    memcpy(ops, words, n * sizeof(uint32_t));
    for (size_t i = 0; i < n/16; i++) {
        if (!ops[i].kind || ops[i].kind > 14 || ops[i].kind == 11 || !ops[i].groups || ops[i].groups > 262144) {
            free(ops);
            GPU_ERROR("invalid graph command");
        }
    }
    if (n/16 < 3 || ops[n/16-2].kind != 9 || ops[n/16-1].kind != 10 ||
        ops[n/16-2].c > 1048576 || ops[n/16-2].a + (size_t)ops[n/16-2].c > s->scratch ||
        ops[0].n < s->dimension || ops[0].n * (size_t)4 + 8 > s->scratch) {
        free(ops);
        GPU_ERROR("invalid graph output layout");
    }
    int result = s->graph->record(s->state, ops, n/16, body, error);
    free(ops);
    s->ready = !result;
    return result;
}

int32_t colibri_graph_step(uint64_t device, const float *x, size_t dim, uint64_t position,
                           uint32_t predict, uint32_t *answer, size_t count, char *error, size_t len) {
    if (len < GPU_ERROR_SIZE) return -1;
    session *s = (session *)(uintptr_t)device;
    if (!s || !s->ready || (count != 1 && count != 4) || dim != s->dimension * count || position > 4096 - count)
        GPU_ERROR("invalid graph input");
    return s->graph->step(s->state, x, position, 2 * (count == 4) + !!predict, answer, error);
}

int32_t colibri_graph_logits(uint64_t device, float *out, size_t count, char *error, size_t len) {
    if (len < GPU_ERROR_SIZE) return -1;
    session *s = (session *)(uintptr_t)device;
    if (!s || !s->ready || !count || count > 1048576) GPU_ERROR("invalid graph logits request");
    return s->graph->logits(s->state, out, count, error);
}
