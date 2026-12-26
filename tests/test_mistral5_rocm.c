/* Synthetic Mistral 5 checks for the gfx1151 fast paths. */
#include "ds4_gpu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

static void require_ok(int success, const char *label) {
    if (success) return;
    fprintf(stderr, "FAIL: %s\n", label);
    exit(1);
}

static ds4_gpu_tensor *tensor(const void *src, size_t bytes) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(bytes);
    require_ok(t && (!src || ds4_gpu_tensor_write(t, 0, src, bytes)), "tensor allocation/upload");
    return t;
}

static void exact(ds4_gpu_tensor *a, ds4_gpu_tensor *b, size_t bytes, const char *label) {
    const size_t chunk = 1u << 20;
    unsigned char *x = malloc(chunk), *y = malloc(chunk);
    for (size_t off = 0; off < bytes; off += chunk) {
        const size_t n = bytes - off < chunk ? bytes - off : chunk;
        require_ok(x && y && ds4_gpu_tensor_read(a, off, x, n) &&
                   ds4_gpu_tensor_read(b, off, y, n), "tensor readback");
        if (memcmp(x, y, n)) {
            size_t i = 0;
            while (x[i] == y[i]) i++;
            fprintf(stderr, "FAIL: %s at element %zu\n", label, (off+i)/4);
            exit(1);
        }
    }
    free(x);
    free(y);
}

static ds4_gpu_tensor *values(size_t count) {
    float *p = malloc(count * sizeof(float));
    require_ok(p != NULL, "input allocation");
    uint32_t state = 17;
    for (size_t i = 0; i < count; i++) {
        state = state * 1664525u + 1013904223u;
        p[i] = ((int)(state >> 8) - 8388608) * 0x1p-24f;
    }
    ds4_gpu_tensor *t = tensor(p, count * sizeof(float));
    free(p);
    return t;
}

static void experts(uint8_t *map, size_t size, unsigned T) {
    // Keep a 512-expert grid, but only materialize the 16 active experts.
    // Six short lists straddle both WMMA tile boundaries. The remaining
    // lists require multiple passes through the grid-stride loop.
    enum { K = 10, NE = 512, N = 16, LD = 768, FE = 4096 };
    const unsigned tail[] = {1, 16, 17, 31, 32, 33};
    int32_t ids[T*K];
    for (unsigned t = 0; t < T; t++)
        for (unsigned r = 0; r < K; r++)
            ids[t*K + (t+r)%K] = r < N-K && t < tail[r] ? K+r : r;
    ds4_gpu_tensor *sel = tensor(ids, sizeof(ids)), *counts = tensor(NULL, NE*4);
    ds4_gpu_tensor *lists = tensor(NULL, NE*T*4);
    require_ok(ds4_gpu_qwen4_moe_build_lists_tensor(lists, counts, sel, T, K, NE, T), "route lists");
    const size_t off = 80u << 20, bytes = (size_t)N*LD*FE/32*17;
    require_ok(off + bytes <= size, "MXFP4 weight range");
    for (size_t i = 0; i < bytes; i++)
        map[off+i] = i%17 ? (uint8_t)(i*151 + i/17) : (uint8_t)(118 + (i/17)%7);
    // The slot-backed path uses the original 16-route WMMA on the same lists.
    ds4_gpu_tensor *pool = tensor(map + off, bytes);
    for (int up = 0; up <= 1; up++) {
        const unsigned cols = up ? LD : FE, rows = up ? FE : LD;
        const size_t output = (size_t)T*K*rows*4;
        ds4_gpu_tensor *x = values((up ? T : T*K)*cols);
        ds4_gpu_tensor *y[2] = {tensor(NULL, output), tensor(NULL, output)};
        for (int i = 0; i < 2; i++)
            require_ok(ds4_gpu_m5_expert_mm_tensor(y[i], x, lists, counts, sel, i ? pool : NULL,
                map, size, off, 39, N, NE, T, K, cols, rows, up, 7.0f), "MXFP4 projection");
        exact(y[0], y[1], output, up ? "MXFP4 up" : "MXFP4 down");
        ds4_gpu_tensor_free(y[0]);
        ds4_gpu_tensor_free(y[1]);
        ds4_gpu_tensor_free(x);
    }
    ds4_gpu_tensor_free(pool);
    ds4_gpu_tensor_free(lists);
    ds4_gpu_tensor_free(counts);
    ds4_gpu_tensor_free(sel);
}

static void attention(void) {
    // One batch crosses the dense/sparse boundary. Quality mode retains
    // two heads per workgroup and the generic DSA scorer.
    enum { T = 33, H = 16, D = 256, K = 2048, POS = 2032 };
    int32_t indices[T*K];
    for (unsigned i = 0; i < T*K; i++) indices[i] = (i*37 + i/K) % K;
    ds4_gpu_tensor *sel = tensor(indices, sizeof(indices)), *q = values(T*H*D);
    ds4_gpu_tensor *k = values((POS+T)*D), *v = values((POS+T)*D);
    const size_t bytes = T*H*D*4;
    ds4_gpu_tensor *y[] = {tensor(NULL, bytes), tensor(NULL, bytes)};
    for (int i = 0; i < 2; i++) {
        ds4_gpu_set_quality(i != 0);
        require_ok(ds4_gpu_m5_attn_nope_mqa_tensor(y[i], NULL, q, k, v, sel, T, POS, H, 1, D, K),
                   "attention");
    }
    ds4_gpu_set_quality(false);
    exact(y[0], y[1], bytes, "four-head attention");
    ds4_gpu_tensor_free(y[0]);
    ds4_gpu_tensor_free(y[1]);
    ds4_gpu_tensor_free(sel);
    ds4_gpu_tensor_free(q);
    ds4_gpu_tensor_free(k);
    ds4_gpu_tensor_free(v);
}

static void dsa(unsigned pos, unsigned t) {
    enum { H = 4, D = 128, K = 2048 };
    const unsigned stride = pos + t + 19;
    ds4_gpu_tensor *q = values(t*H*D), *w = values(t*H), *k = values((pos+t)*D);
    ds4_gpu_tensor *scores[2], *sel[2];
    for (int i = 0; i < 2; i++) {
        scores[i] = tensor(NULL, t*stride*4);
        sel[i] = tensor(NULL, t*K*4);
        ds4_gpu_set_quality(i != 0);
        require_ok(ds4_gpu_tensor_fill_f32(scores[i], -1, t*stride) &&
                   ds4_gpu_tensor_fill_f32(sel[i], -1, t*K) &&
                   ds4_gpu_m5_dsa_select_tensor(sel[i], scores[i], q, w, k, t, pos, H, D, K), "DSA");
    }
    ds4_gpu_set_quality(false);
    exact(scores[0], scores[1], t*stride*4, "DSA scores and padding");
    exact(sel[0], sel[1], t*K*4, "DSA selected keys");
    for (int i = 0; i < 2; i++) {
        ds4_gpu_tensor_free(scores[i]);
        ds4_gpu_tensor_free(sel[i]);
    }
    ds4_gpu_tensor_free(q);
    ds4_gpu_tensor_free(w);
    ds4_gpu_tensor_free(k);
}

static void router(uint8_t *map, size_t size, unsigned T) {
    enum { E = 3072, NE = 512 };
    const size_t off = 112u << 20;
    require_ok(off + E*NE*4 <= size, "router weight range");
    float *weights = (float *)(map + off);
    for (unsigned i = 0; i < E*NE; i++) weights[i] = ((int)(i*73%257)-128) / 8192.0f;
    ds4_gpu_tensor *x = values(T*E), *y = tensor(NULL, T*NE*4), *ref = tensor(NULL, T*NE*4);
    require_ok(ds4_gpu_m5_dense_gemv_tensor(y, x, map, size, off, 0, T, E, NE) &&
               ds4_gpu_matmul_f32_tensor(ref, map, size, off, E, NE, x, T), "router projection");
    exact(y, ref, T*NE*4, "FP32 router vs SGEMM");
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(y);
    ds4_gpu_tensor_free(ref);
}

static void q8_mixer(uint8_t *map, size_t size) {
    enum { T = 33, K = 3072 };
    const uint32_t shapes[][6] = {{4096, 256, 256}, {3072, 9216, 4608, 24, 72, 1536}};
    float x[T * K];
    for (unsigned i = 0; i < T * K; i++)
        x[i] = ((int)(17 * i % 251) - 125) * (float)(1u << (i / K % 5)) / 1024;
    ds4_gpu_tensor *input = tensor(x, sizeof(x));
    size_t off = 0;
    for (unsigned s = 0; s < 2; s++) {
        const unsigned count = s ? 6 : 3;
        const uint32_t *rows = shapes[s];
        uint64_t offsets[6];
        ds4_gpu_tensor *out[6];
        for (unsigned i = 0; i < count; i++) {
            offsets[i] = off;
            const unsigned blocks = rows[i] * (K / 32);
            require_ok(off + blocks * 34 <= size, "Q8 weight range");
            for (unsigned j = 0; j < blocks; j++, off += 34) {
                // Distinct half scales and signed bytes for each projection.
                map[off] = 0;
                map[off+1] = 0x20 + 4 * ((j + i) % 5);
                for (unsigned k = 0; k < 32; k++)
                    map[off+2+k] = (uint8_t)((13 * i + 23 * j + 37 * k) % 255 - 127);
            }
            out[i] = tensor(NULL, T * rows[i] * sizeof(float));
        }
        require_ok(ds4_gpu_m5_project_q8_tensor(out, input, map, size, offsets, rows, count, T, K) == 1,
                   "shared Q8 prefill");
        for (unsigned i = 0; i < count; i++) {
            const size_t bytes = T * rows[i] * sizeof(float);
            ds4_gpu_tensor *ref = tensor(NULL, bytes);
            require_ok(ds4_gpu_qwen4_matmul_q8_0_tensor(ref, map, size, offsets[i], K, rows[i], input, T),
                       "individual Q8 projection");
            exact(out[i], ref, bytes, s ? "GDP mixer" : "attention mixer");
            ds4_gpu_tensor_free(ref);
            ds4_gpu_tensor_free(out[i]);
        }
    }
    ds4_gpu_tensor_free(input);
}

int main(void) {
    require_ok(ds4_gpu_init(), "GPU initialization");
    if (!ds4_gpu_dspark_gfx1151_fast_path()) {
        ds4_gpu_cleanup();
        puts("SKIP Mistral 5 ROCm tests require gfx1151");
        return 0;
    }
    const size_t size = 128u << 20;
    uint8_t *map = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    require_ok(map != MAP_FAILED && ds4_gpu_set_model_map(map, size), "model map");
    q8_mixer(map, size);
    experts(map, size, 820);
    experts(map, size, 2048);
    attention();
    dsa(2047, 2);
    dsa(2048, 1);
    dsa(16383, 2);
    router(map, size, 821);
    router(map, size, 2048);
    ds4_gpu_cleanup();
    munmap(map, size);
    puts("PASS Mistral 5 ROCm");
    return 0;
}
