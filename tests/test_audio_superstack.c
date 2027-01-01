/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_audio_superstack.c — End-to-End Integration Suite for Harmony v5.0
 *                                 Smart Turn v3 + Eager Full-Duplex + NPU Offload
 */

#define _GNU_SOURCE
#include "q4_audio_format.h"
#include "q4_eager_duplex.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg, ...)                                                    \
    do {                                                                         \
        if (cond) {                                                              \
            g_pass++;                                                            \
        } else {                                                                 \
            g_fail++;                                                            \
            fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __func__, __LINE__,       \
                    ##__VA_ARGS__);                                              \
        }                                                                        \
    } while (0)

static uint64_t rng_next(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ULL;
}

static float rng_sym(uint64_t *st, float scale) {
    float u = (float)((rng_next(st) >> 40) & 0xFFFFFFu) / 16777216.0f;
    return (u * 2.0f - 1.0f) * scale;
}

static size_t align64(size_t x) {
    return (x + 63u) & ~(size_t)63u;
}

static bool write_file_bytes(const char *path, const uint8_t *buf, size_t len) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return false;
    bool ok = (fwrite(buf, 1u, len, fp) == len);
    if (fclose(fp) != 0) ok = false;
    return ok;
}

static void gen_speech_10ms(int16_t *dst, size_t n, uint64_t offset, float amp) {
    for (size_t i = 0u; i < n; i++) {
        const double t = (double)(offset + i) / 16000.0;
        const double v = (double)amp * (0.50 * sin(2.0 * M_PI * 310.0 * t)
                                      + 0.30 * sin(2.0 * M_PI * 770.0 * t)
                                      + 0.15 * sin(2.0 * M_PI * 1490.0 * t)
                                      + 0.05 * sin(2.0 * M_PI * 2410.0 * t));
        long q = lrint(v * 32767.0);
        if (q >  32767L) q =  32767L;
        if (q < -32768L) q = -32768L;
        dst[i] = (int16_t)q;
    }
}

/* =========================================================================
 * 1. Synthetic Pack Builder Helpers
 * ========================================================================= */

typedef struct ss_tensor_s {
    char     name[64];
    uint32_t qtype;
    uint32_t n_dims;
    uint32_t dims[4];
    uint8_t *data;
    size_t   byte_size;
} ss_tensor_t;

typedef struct ss_builder_s {
    ss_tensor_t *items;
    uint32_t     count;
    uint32_t     cap;
} ss_builder_t;

static void ss_builder_free(ss_builder_t *b) {
    if (!b) return;
    for (uint32_t i = 0u; i < b->count; i++) free(b->items[i].data);
    free(b->items);
    memset(b, 0, sizeof(*b));
}

static bool ss_add_f32(ss_builder_t *b, const char *name,
                       uint32_t n_dims, uint32_t d0, uint32_t d1,
                       const float *vals_opt, uint64_t *seed, float scale, float offset) {
    if (b->count == b->cap) {
        uint32_t ncap = (b->cap == 0u) ? 256u : b->cap * 2u;
        ss_tensor_t *ni = (ss_tensor_t *)realloc(b->items, (size_t)ncap * sizeof(*ni));
        if (!ni) return false;
        b->items = ni;
        b->cap = ncap;
    }
    ss_tensor_t *t = &b->items[b->count++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->qtype   = Q4_AUD_QT_F32;
    t->n_dims  = n_dims;
    t->dims[0] = d0;
    t->dims[1] = (n_dims >= 2u) ? d1 : 0u;
    const size_t n = (size_t)d0 * ((n_dims >= 2u) ? (size_t)d1 : 1u);
    t->byte_size = n * sizeof(float);
    t->data = (uint8_t *)malloc(t->byte_size);
    if (!t->data) return false;
    float *fp = (float *)(void *)t->data;
    if (vals_opt) {
        memcpy(fp, vals_opt, t->byte_size);
    } else {
        for (size_t i = 0u; i < n; i++) fp[i] = offset + rng_sym(seed, scale);
    }
    return true;
}

static bool ss_add_q8(ss_builder_t *b, const char *name,
                      uint32_t rows, uint32_t cols, uint64_t *seed, float scale) {
    if (b->count == b->cap) {
        uint32_t ncap = (b->cap == 0u) ? 256u : b->cap * 2u;
        ss_tensor_t *ni = (ss_tensor_t *)realloc(b->items, (size_t)ncap * sizeof(*ni));
        if (!ni) return false;
        b->items = ni;
        b->cap = ncap;
    }
    ss_tensor_t *t = &b->items[b->count++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->qtype   = Q4_AUD_QT_Q8_0_G32;
    t->n_dims  = 2u;
    t->dims[0] = rows;
    t->dims[1] = cols;
    const size_t nb = ((size_t)cols + 31u) >> 5;
    const size_t rstride = nb * Q4_AUD_Q8_BLOCK_BYTES;
    t->byte_size = (size_t)rows * rstride;
    t->data = (uint8_t *)calloc(1u, t->byte_size);
    float *row_f = (float *)malloc((size_t)cols * sizeof(float));
    if (!t->data || !row_f) { free(row_f); return false; }
    for (uint32_t r = 0u; r < rows; r++) {
        for (uint32_t c = 0u; c < cols; c++) row_f[c] = rng_sym(seed, scale);
        q4_aud_quantize_q8_0(row_f, t->data + (size_t)r * rstride, cols);
    }
    free(row_f);
    return true;
}

static bool ss_add_convnext(ss_builder_t *b, const char *pfx,
                            uint32_t dim, uint32_t inter, uint32_t k, uint64_t *seed) {
    char nm[96];
    bool ok = true;
    snprintf(nm, sizeof(nm), "%s.dw.w", pfx);   ok &= ss_add_f32(b, nm, 2u, dim, k, NULL, seed, 0.08f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.dw.b", pfx);   ok &= ss_add_f32(b, nm, 1u, dim, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.norm.w", pfx); ok &= ss_add_f32(b, nm, 1u, dim, 0u, NULL, seed, 0.05f, 1.0f);
    snprintf(nm, sizeof(nm), "%s.norm.b", pfx); ok &= ss_add_f32(b, nm, 1u, dim, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.pw1.w", pfx);  ok &= ss_add_q8 (b, nm, inter, dim, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.pw1.b", pfx);  ok &= ss_add_f32(b, nm, 1u, inter, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.pw2.w", pfx);  ok &= ss_add_q8 (b, nm, dim, inter, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.pw2.b", pfx);  ok &= ss_add_f32(b, nm, 1u, dim, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.gamma", pfx);  ok &= ss_add_f32(b, nm, 1u, dim, 0u, NULL, seed, 0.05f, 0.5f);
    return ok;
}

static bool ss_add_rel_attn(ss_builder_t *b, const char *pfx,
                            uint32_t dim, uint32_t heads, uint32_t ffn, uint32_t win, uint64_t *seed) {
    char nm[96];
    const uint32_t dh = dim / heads;
    bool ok = true;
    snprintf(nm, sizeof(nm), "%s.rel_k", pfx); ok &= ss_add_f32(b, nm, 2u, 2u * win + 1u, dh, NULL, seed, 0.05f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.rel_v", pfx); ok &= ss_add_f32(b, nm, 2u, 2u * win + 1u, dh, NULL, seed, 0.05f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.q.w", pfx);   ok &= ss_add_q8 (b, nm, dim, dim, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.q.b", pfx);   ok &= ss_add_f32(b, nm, 1u, dim, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.k.w", pfx);   ok &= ss_add_q8 (b, nm, dim, dim, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.k.b", pfx);   ok &= ss_add_f32(b, nm, 1u, dim, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.v.w", pfx);   ok &= ss_add_q8 (b, nm, dim, dim, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.v.b", pfx);   ok &= ss_add_f32(b, nm, 1u, dim, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.o.w", pfx);   ok &= ss_add_q8 (b, nm, dim, dim, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.o.b", pfx);   ok &= ss_add_f32(b, nm, 1u, dim, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.n1.w", pfx);  ok &= ss_add_f32(b, nm, 1u, dim, 0u, NULL, seed, 0.05f, 1.0f);
    snprintf(nm, sizeof(nm), "%s.n1.b", pfx);  ok &= ss_add_f32(b, nm, 1u, dim, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.ff1.w", pfx); ok &= ss_add_q8 (b, nm, ffn, dim, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.ff1.b", pfx); ok &= ss_add_f32(b, nm, 1u, ffn, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.ff2.w", pfx); ok &= ss_add_q8 (b, nm, dim, ffn, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.ff2.b", pfx); ok &= ss_add_f32(b, nm, 1u, dim, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.n2.w", pfx);  ok &= ss_add_f32(b, nm, 1u, dim, 0u, NULL, seed, 0.05f, 1.0f);
    snprintf(nm, sizeof(nm), "%s.n2.b", pfx);  ok &= ss_add_f32(b, nm, 1u, dim, 0u, NULL, seed, 0.01f, 0.0f);
    return ok;
}

static bool ss_add_cross_attn(ss_builder_t *b, const char *pfx,
                              uint32_t q_d, uint32_t kv_d, uint32_t units, bool has_norm, uint64_t *seed) {
    char nm[96];
    bool ok = true;
    snprintf(nm, sizeof(nm), "%s.q.w", pfx); ok &= ss_add_q8 (b, nm, units, q_d,  seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.q.b", pfx); ok &= ss_add_f32(b, nm, 1u, units, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.k.w", pfx); ok &= ss_add_q8 (b, nm, units, kv_d, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.k.b", pfx); ok &= ss_add_f32(b, nm, 1u, units, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.v.w", pfx); ok &= ss_add_q8 (b, nm, units, kv_d, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.v.b", pfx); ok &= ss_add_f32(b, nm, 1u, units, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.o.w", pfx); ok &= ss_add_q8 (b, nm, q_d, units,  seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.o.b", pfx); ok &= ss_add_f32(b, nm, 1u, q_d,   0u, NULL, seed, 0.01f, 0.0f);
    if (has_norm) {
        snprintf(nm, sizeof(nm), "%s.norm.w", pfx); ok &= ss_add_f32(b, nm, 1u, q_d, 0u, NULL, seed, 0.05f, 1.0f);
        snprintf(nm, sizeof(nm), "%s.norm.b", pfx); ok &= ss_add_f32(b, nm, 1u, q_d, 0u, NULL, seed, 0.01f, 0.0f);
    }
    return ok;
}

/* =========================================================================
 * 2. Synthetic Smart Turn v3 (Q4ST v1) Pack Builder
 * ========================================================================= */

static bool st_add_i8(ss_builder_t *b, const char *name,
                      uint32_t n_dims, uint32_t d0, uint32_t d1, uint32_t d2,
                      uint64_t *seed, float scale) {
    if (b->count == b->cap) {
        uint32_t ncap = (b->cap == 0u) ? 64u : b->cap * 2u;
        ss_tensor_t *ni = (ss_tensor_t *)realloc(b->items, (size_t)ncap * sizeof(*ni));
        if (!ni) return false;
        b->items = ni;
        b->cap = ncap;
    }
    ss_tensor_t *t = &b->items[b->count++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->qtype   = Q4_ST_QT_I8_PER_ROW;
    t->n_dims  = n_dims;
    t->dims[0] = d0;
    t->dims[1] = d1;
    t->dims[2] = (n_dims >= 3u) ? d2 : 0u;
    const uint32_t rows = d0;
    const uint32_t k    = (n_dims >= 3u) ? (d1 * d2) : d1;
    const size_t rstride = (size_t)(4u + ((k + 3u) & ~3u));
    t->byte_size = (size_t)rows * rstride;
    t->data = (uint8_t *)calloc(1u, t->byte_size);
    if (!t->data) return false;
    for (uint32_t r = 0u; r < rows; r++) {
        uint8_t *row = t->data + (size_t)r * rstride;
        float sc = scale / 127.0f;
        memcpy(row, &sc, 4u);
        int8_t *qs = (int8_t *)(row + 4u);
        for (uint32_t j = 0u; j < k; j++) {
            int q = (int)lrintf(rng_sym(seed, 100.0f));
            if (q < -127) q = -127;
            if (q >  127) q =  127;
            qs[j] = (int8_t)q;
        }
    }
    return true;
}

static bool build_synthetic_smart_turn_q4st(const char *out_path, float final_bias, uint64_t seed_init) {
    uint64_t seed = seed_init;
    ss_builder_t b;
    memset(&b, 0, sizeof(b));

    const uint32_t d_model = 16u, n_heads = 2u, ffn = 32u, n_mels = 80u;
    const uint32_t max_pos = 50u, pool_h = 16u, cls_h1 = 16u, cls_h2 = 8u;
    float ones[64], zeros[64];
    for (int i = 0; i < 64; i++) { ones[i] = 1.0f; zeros[i] = 0.0f; }

    bool ok = true;
    ok &= st_add_i8 (&b, "enc.conv1.w",   3u, d_model, n_mels, 3u, &seed, 0.04f);
    ok &= ss_add_f32(&b, "enc.conv1.b",   1u, d_model, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= st_add_i8 (&b, "enc.conv2.w",   3u, d_model, d_model, 3u, &seed, 0.04f);
    ok &= ss_add_f32(&b, "enc.conv2.b",   1u, d_model, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= ss_add_f32(&b, "enc.pos_embed", 2u, max_pos, d_model, NULL, &seed, 0.05f, 0.0f);
    ok &= ss_add_f32(&b, "enc.L0.sa_ln.w",1u, d_model, 0u, ones,  &seed, 0.0f, 0.0f);
    ok &= ss_add_f32(&b, "enc.L0.sa_ln.b",1u, d_model, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= st_add_i8 (&b, "enc.L0.q.w",    2u, d_model, d_model, 0u, &seed, 0.05f);
    ok &= ss_add_f32(&b, "enc.L0.q.b",    1u, d_model, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= st_add_i8 (&b, "enc.L0.k.w",    2u, d_model, d_model, 0u, &seed, 0.05f);
    ok &= st_add_i8 (&b, "enc.L0.v.w",    2u, d_model, d_model, 0u, &seed, 0.05f);
    ok &= ss_add_f32(&b, "enc.L0.v.b",    1u, d_model, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= st_add_i8 (&b, "enc.L0.o.w",    2u, d_model, d_model, 0u, &seed, 0.05f);
    ok &= ss_add_f32(&b, "enc.L0.o.b",    1u, d_model, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= ss_add_f32(&b, "enc.L0.ff_ln.w",1u, d_model, 0u, ones,  &seed, 0.0f, 0.0f);
    ok &= ss_add_f32(&b, "enc.L0.ff_ln.b",1u, d_model, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= st_add_i8 (&b, "enc.L0.fc1.w",  2u, ffn, d_model, 0u, &seed, 0.05f);
    ok &= ss_add_f32(&b, "enc.L0.fc1.b",  1u, ffn, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= st_add_i8 (&b, "enc.L0.fc2.w",  2u, d_model, ffn, 0u, &seed, 0.05f);
    ok &= ss_add_f32(&b, "enc.L0.fc2.b",  1u, d_model, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= ss_add_f32(&b, "enc.ln.w",      1u, d_model, 0u, ones,  &seed, 0.0f, 0.0f);
    ok &= ss_add_f32(&b, "enc.ln.b",      1u, d_model, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= st_add_i8 (&b, "pool.fc1.w",    2u, pool_h, d_model, 0u, &seed, 0.05f);
    ok &= ss_add_f32(&b, "pool.fc1.b",    1u, pool_h, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= st_add_i8 (&b, "pool.fc2.w",    2u, 1u, pool_h, 0u, &seed, 0.05f);
    ok &= ss_add_f32(&b, "pool.fc2.b",    1u, 1u, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= st_add_i8 (&b, "cls.fc1.w",     2u, cls_h1, d_model, 0u, &seed, 0.05f);
    ok &= ss_add_f32(&b, "cls.fc1.b",     1u, cls_h1, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= ss_add_f32(&b, "cls.ln.w",      1u, cls_h1, 0u, ones,  &seed, 0.0f, 0.0f);
    ok &= ss_add_f32(&b, "cls.ln.b",      1u, cls_h1, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= st_add_i8 (&b, "cls.fc2.w",     2u, cls_h2, cls_h1, 0u, &seed, 0.05f);
    ok &= ss_add_f32(&b, "cls.fc2.b",     1u, cls_h2, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= st_add_i8 (&b, "cls.fc3.w",     2u, 1u, cls_h2, 0u, &seed, 0.02f);
    ok &= ss_add_f32(&b, "cls.fc3.b",     1u, 1u, 0u, &final_bias, &seed, 0.0f, 0.0f);
    if (!ok) { ss_builder_free(&b); return false; }

    char meta[512];
    int mlen = snprintf(meta, sizeof(meta),
        "{\"model_type\":\"smart_turn_v3\",\"license\":\"BSD-2-Clause\","
        "\"n_layers\":1,\"d_model\":%u,\"n_heads\":%u,\"ffn_dim\":%u,"
        "\"max_source_pos\":%u,\"pool_hidden\":%u,\"cls_h1\":%u,\"cls_h2\":%u,"
        "\"layer_norm_eps\":1e-5}",
        d_model, n_heads, ffn, max_pos, pool_h, cls_h1, cls_h2);

    const uint32_t nt = b.count;
    size_t cursor = Q4_ST_HEADER_BYTES;
    const size_t meta_off = cursor;
    cursor = align64(cursor + (size_t)mlen);
    const size_t tbl_off = cursor;
    cursor = align64(cursor + (size_t)nt * Q4_ST_TENSOR_ENTRY_SIZE);
    size_t *offs = (size_t *)calloc(nt, sizeof(size_t));
    if (!offs) { ss_builder_free(&b); return false; }
    for (uint32_t i = 0u; i < nt; i++) {
        offs[i] = align64(cursor);
        cursor = align64(offs[i] + b.items[i].byte_size);
    }

    uint8_t *buf = (uint8_t *)calloc(1u, cursor);
    if (!buf) { free(offs); ss_builder_free(&b); return false; }
    memcpy(buf + meta_off, meta, (size_t)mlen);
    q4_st_tensor_entry_t *tbl = (q4_st_tensor_entry_t *)(void *)(buf + tbl_off);
    for (uint32_t i = 0u; i < nt; i++) {
        memcpy(tbl[i].name, b.items[i].name, sizeof(tbl[i].name));
        tbl[i].name[63]  = '\0';
        tbl[i].qtype     = b.items[i].qtype;
        tbl[i].n_dims    = b.items[i].n_dims;
        for (int d = 0; d < 4; d++) tbl[i].dims[d] = b.items[i].dims[d];
        tbl[i].data_off  = (uint64_t)offs[i];
        tbl[i].byte_size = (uint64_t)b.items[i].byte_size;
        memcpy(buf + offs[i], b.items[i].data, b.items[i].byte_size);
    }
    free(offs);
    ss_builder_free(&b);

    q4_st_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic[0] = Q4_ST_MAGIC_0; hdr.magic[1] = Q4_ST_MAGIC_1;
    hdr.magic[2] = Q4_ST_MAGIC_2; hdr.magic[3] = Q4_ST_MAGIC_3;
    hdr.version          = Q4_ST_FORMAT_VERSION;
    hdr.model_kind       = Q4_ST_MODEL_SMART_TURN_V3;
    hdr.flags            = Q4_ST_FLAG_HAS_SHA256 | Q4_ST_FLAG_COMMERCIAL_OK | Q4_ST_FLAG_MULTILINGUAL_23;
    hdr.n_tensors        = nt;
    hdr.sample_rate      = 16000u;
    hdr.n_mel_bins       = n_mels;
    hdr.n_fft            = 400u;
    hdr.hop_length       = 160u;
    hdr.max_audio_sec    = 1u;
    hdr.meta_json_off    = (uint64_t)meta_off;
    hdr.meta_json_len    = (uint64_t)mlen;
    hdr.tensor_table_off = (uint64_t)tbl_off;
    q4_aud_sha256(buf + Q4_ST_HEADER_BYTES, cursor - Q4_ST_HEADER_BYTES, hdr.sha256);
    memcpy(buf, &hdr, sizeof(hdr));

    bool wr = write_file_bytes(out_path, buf, cursor);
    free(buf);
    return wr;
}

/* =========================================================================
 * 3. Streaming & Duplex Observers
 * ========================================================================= */

typedef struct ss_duplex_obs_s {
    q4_duplex_engine_t *deng;
    uint32_t            spec_triggers;
    uint32_t            commits;
    uint32_t            cancels;
    uint32_t            barge_ins;
    uint64_t            last_spec_gen;
    uint64_t            last_commit_gen;
    size_t              playback_samples;
    uint32_t            playback_calls;
    bool                leaked_during_spec;
    double              last_barge_ms;
} ss_duplex_obs_t;

static void ss_duplex_evt_cb(const q4_duplex_event_t *evt, void *user) {
    ss_duplex_obs_t *o = (ss_duplex_obs_t *)user;
    if (!o || !evt) return;
    if (evt->kind == Q4_DUPLEX_EVT_SPEC_ASR_TRIGGER) {
        o->spec_triggers++;
        o->last_spec_gen = evt->generation_id;
    } else if (evt->kind == Q4_DUPLEX_EVT_COMMIT_PLAYBACK) {
        o->commits++;
        o->last_commit_gen = evt->generation_id;
    } else if (evt->kind == Q4_DUPLEX_EVT_CANCEL_SPECULATION) {
        o->cancels++;
    } else if (evt->kind == Q4_DUPLEX_EVT_INSTANT_BARGE_IN_ABORT) {
        o->barge_ins++;
        o->last_barge_ms = evt->barge_in_latency_ms;
    }
}

static void ss_duplex_play_cb(const int16_t *pcm16,
                              size_t n_samples,
                              uint32_t sample_rate,
                              uint64_t generation_id,
                              bool is_final,
                              void *user) {
    (void)pcm16;
    (void)sample_rate;
    (void)generation_id;
    (void)is_final;
    ss_duplex_obs_t *o = (ss_duplex_obs_t *)user;
    if (!o) return;
    if (o->deng && q4_duplex_get_state(o->deng) == Q4_DUPLEX_STATE_PAUSE_SPECULATE) {
        o->leaked_during_spec = true;
    }
    o->playback_calls++;
    o->playback_samples += n_samples;
}

/* =========================================================================
 * 4. TSan Concurrency Stress Workers
 * ========================================================================= */

typedef struct ss_tsan_arg_s {
    q4_smart_turn_ctx_t *st_ctx;
    int                  worker_id;
    bool                 ok;
} ss_tsan_arg_t;

static void *ss_tsan_worker(void *arg) {
    ss_tsan_arg_t *w = (ss_tsan_arg_t *)arg;
    bool ok = true;
    for (int it = 0; it < 6; it++) {
        int16_t sp[1600];
        gen_speech_10ms(sp, 1600u, (uint64_t)(w->worker_id * 6 + it) * 1600u, 0.30f);
        q4_smart_turn_result_t sres;
        int src = q4_smart_turn_score_pcm16(w->st_ctx, sp, 1600u, 0.50f, &sres);
        ok &= (src == Q4_DUPLEX_OK && isfinite(sres.eot_prob) &&
               sres.eot_prob >= 0.0f && sres.eot_prob <= 1.0f);
    }
    w->ok = ok;
    return NULL;
}

typedef struct ss_npu_mock_s {
    _Atomic int      force_preempt;
    _Atomic uint64_t gemm_calls;
    _Atomic uint64_t dwconv_calls;
    _Atomic uint64_t mhsa_calls;
    _Atomic uint64_t layernorm_calls;
    _Atomic uint64_t barge_in_signals;
} ss_npu_mock_t;

static int ss_npu_mock_gemm(void *ctx, q4_audio_npu_domain_t domain,
                            const uint8_t *w_data, uint32_t qtype,
                            uint32_t M, uint32_t N, uint32_t K,
                            const float *bias_opt, const float *X, float *Y,
                            const _Atomic bool *abort_opt) {
    (void)domain;
    ss_npu_mock_t *mk = (ss_npu_mock_t *)ctx;
    if (abort_opt && atomic_load_explicit(abort_opt, memory_order_acquire)) {
        return Q4_AUD_NPU_ABORTED;
    }
    if (atomic_load_explicit(&mk->force_preempt, memory_order_acquire)) {
        return Q4_AUD_NPU_PREEMPTED;
    }
    if (qtype == Q4_AUD_NPU_QT_I8_PER_ROW) {
        const size_t rstride = (size_t)(4u + ((K + 3u) & ~3u));
        for (uint32_t m = 0u; m < M; ++m) {
            const float *xm = X + (size_t)m * K;
            float *ym = Y + (size_t)m * N;
            for (uint32_t r = 0u; r < N; ++r) {
                const uint8_t *rp = w_data + (size_t)r * rstride;
                float sc = 0.0f;
                memcpy(&sc, rp, sizeof(float));
                const int8_t *qs = (const int8_t *)(rp + 4u);
                float dot = 0.0f;
                for (uint32_t k = 0u; k < K; ++k) dot += (float)qs[k] * xm[k];
                ym[r] = (bias_opt ? bias_opt[r] : 0.0f) + sc * dot;
            }
        }
    } else if (qtype == (uint32_t)Q4_AUD_QT_Q8_0_G32 ||
               qtype == (uint32_t)Q4_AUD_QT_Q4_0_G32 ||
               qtype == (uint32_t)Q4_AUD_QT_F32 ||
               qtype == (uint32_t)Q4_AUD_QT_F16 ||
               qtype == (uint32_t)Q4_AUD_QT_BF16) {
        q4_aud_gemm(w_data, (q4_audio_qtype_t)qtype, M, N, K, bias_opt, X, Y, 1);
    } else {
        return Q4_AUD_NPU_UNAVAIL;
    }
    atomic_fetch_add_explicit(&mk->gemm_calls, 1ULL, memory_order_relaxed);
    return Q4_AUD_NPU_OK;
}

static int ss_npu_mock_dwconv1d(void *ctx, q4_audio_npu_domain_t domain,
                                const float *X, const float *W_kd, const float *bias_opt,
                                uint32_t T, uint32_t D, uint32_t K_tap, uint32_t dilation,
                                bool causal, bool edge_pad, float *Y,
                                const _Atomic bool *abort_opt) {
    (void)domain;
    ss_npu_mock_t *mk = (ss_npu_mock_t *)ctx;
    if (abort_opt && atomic_load_explicit(abort_opt, memory_order_acquire)) {
        return Q4_AUD_NPU_ABORTED;
    }
    if (atomic_load_explicit(&mk->force_preempt, memory_order_acquire)) {
        return Q4_AUD_NPU_PREEMPTED;
    }
    const int64_t span     = (int64_t)(K_tap - 1u) * (int64_t)dilation;
    const int64_t pad_left = causal ? span : (span / 2);
    const int64_t t_max    = (int64_t)T - 1;
    for (uint32_t t = 0u; t < T; ++t) {
        float *yr = Y + (size_t)t * D;
        if (bias_opt) memcpy(yr, bias_opt, (size_t)D * sizeof(float));
        else          memset(yr, 0, (size_t)D * sizeof(float));
        for (uint32_t k = 0u; k < K_tap; ++k) {
            int64_t ts = (int64_t)t + (int64_t)k * (int64_t)dilation - pad_left;
            if (edge_pad) {
                if (ts < 0) ts = 0;
                if (ts > t_max) ts = t_max;
            } else if (ts < 0 || ts > t_max) {
                continue;
            }
            const float *xt = X + (size_t)(uint64_t)ts * D;
            const float *wt = W_kd + (size_t)k * D;
            for (uint32_t d = 0u; d < D; ++d) yr[d] += xt[d] * wt[d];
        }
    }
    atomic_fetch_add_explicit(&mk->dwconv_calls, 1ULL, memory_order_relaxed);
    return Q4_AUD_NPU_OK;
}

static int ss_npu_mock_mhsa(void *ctx, q4_audio_npu_domain_t domain,
                            const float *Q, const float *K, const float *V,
                            uint32_t T, uint32_t n_heads, uint32_t head_dim,
                            float scale, bool causal,
                            const float *rope_cos_opt, const float *rope_sin_opt,
                            float *O, const _Atomic bool *abort_opt) {
    (void)domain; (void)rope_cos_opt; (void)rope_sin_opt;
    ss_npu_mock_t *mk = (ss_npu_mock_t *)ctx;
    if (abort_opt && atomic_load_explicit(abort_opt, memory_order_acquire)) {
        return Q4_AUD_NPU_ABORTED;
    }
    if (atomic_load_explicit(&mk->force_preempt, memory_order_acquire)) {
        return Q4_AUD_NPU_PREEMPTED;
    }
    const uint32_t D = n_heads * head_dim;
    const float sc = (scale > 0.0f) ? scale : (1.0f / sqrtf((float)head_dim));
    float *scores = (float *)malloc((size_t)T * sizeof(float));
    if (!scores) return Q4_AUD_NPU_UNAVAIL;
    for (uint32_t h = 0u; h < n_heads; ++h) {
        const uint32_t ho = h * head_dim;
        for (uint32_t qi = 0u; qi < T; ++qi) {
            const float *qr = Q + (size_t)qi * D + ho;
            const uint32_t klim = causal ? (qi + 1u) : T;
            float mx = -1e30f;
            for (uint32_t ki = 0u; ki < klim; ++ki) {
                const float *kr = K + (size_t)ki * D + ho;
                float dot = 0.0f;
                for (uint32_t d = 0u; d < head_dim; ++d) dot += qr[d] * kr[d];
                scores[ki] = dot * sc;
                if (scores[ki] > mx) mx = scores[ki];
            }
            float sm = 0.0f;
            for (uint32_t ki = 0u; ki < klim; ++ki) {
                scores[ki] = expf(scores[ki] - mx);
                sm += scores[ki];
            }
            const float inv = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
            float *od = O + (size_t)qi * D + ho;
            memset(od, 0, (size_t)head_dim * sizeof(float));
            for (uint32_t ki = 0u; ki < klim; ++ki) {
                const float p = scores[ki] * inv;
                const float *vr = V + (size_t)ki * D + ho;
                for (uint32_t d = 0u; d < head_dim; ++d) od[d] += p * vr[d];
            }
        }
    }
    free(scores);
    atomic_fetch_add_explicit(&mk->mhsa_calls, 1ULL, memory_order_relaxed);
    return Q4_AUD_NPU_OK;
}

static int ss_npu_mock_layernorm(void *ctx, q4_audio_npu_domain_t domain,
                                 const float *X, const float *weight, const float *bias_opt,
                                 uint32_t n_rows, uint32_t D, float eps, float *Y,
                                 const _Atomic bool *abort_opt) {
    (void)domain;
    ss_npu_mock_t *mk = (ss_npu_mock_t *)ctx;
    if (abort_opt && atomic_load_explicit(abort_opt, memory_order_acquire)) {
        return Q4_AUD_NPU_ABORTED;
    }
    if (atomic_load_explicit(&mk->force_preempt, memory_order_acquire)) {
        return Q4_AUD_NPU_PREEMPTED;
    }
    for (uint32_t r = 0u; r < n_rows; ++r) {
        const float *xr = X + (size_t)r * D;
        float *yr = Y + (size_t)r * D;
        double sum = 0.0;
        for (uint32_t d = 0u; d < D; ++d) sum += (double)xr[d];
        const double mean = sum / (double)D;
        double var = 0.0;
        for (uint32_t d = 0u; d < D; ++d) { double df = (double)xr[d] - mean; var += df * df; }
        const float inv = (float)(1.0 / sqrt(var / (double)D + (double)eps));
        for (uint32_t d = 0u; d < D; ++d) {
            yr[d] = (xr[d] - (float)mean) * inv * weight[d] + (bias_opt ? bias_opt[d] : 0.0f);
        }
    }
    atomic_fetch_add_explicit(&mk->layernorm_calls, 1ULL, memory_order_relaxed);
    return Q4_AUD_NPU_OK;
}

static void ss_npu_mock_barge_in(void *ctx) {
    ss_npu_mock_t *mk = (ss_npu_mock_t *)ctx;
    atomic_fetch_add_explicit(&mk->barge_in_signals, 1ULL, memory_order_relaxed);
}

/* =========================================================================
 * 5. Main End-to-End Voice Superstack Verification
 * ========================================================================= */

int main(void) {
    char q4st_hi_path[256];
    const long pid = (long)getpid();
    snprintf(q4st_hi_path, sizeof(q4st_hi_path), "/tmp/harmony_ss_q4st_%ld.q4st", pid);

    CHECK(build_synthetic_smart_turn_q4st(q4st_hi_path, +3.0f, 20260417ULL),
          "Build SHA-256-signed synthetic Smart Turn v3 Q4ST v1 (high EOT bias)");

    /* ---------------------------------------------------------------------
     * Test 1: Live Smart Turn v3 + Eager Full-Duplex Turn-Taking
     *         (EOT trigger -> eager Clause-1 hold -> resume-speech cancel ->
     *          commit -> chunked playback -> instant barge-in abort)
     * --------------------------------------------------------------------- */
    q4_smart_turn_ctx_t *st_ctx = NULL;
    {
        char err[256] = {0};
        int src = q4_smart_turn_open(q4st_hi_path, true, 2, &st_ctx, err, sizeof(err));
        CHECK(src == Q4_DUPLEX_OK && st_ctx != NULL, "Smart Turn v3 Q4ST open succeeds: %s", err);

        if (st_ctx) {
            int16_t sp_buf[3200];
            gen_speech_10ms(sp_buf, 3200u, 0u, 0.35f);
            q4_smart_turn_result_t sres;
            CHECK(q4_smart_turn_score_pcm16(st_ctx, sp_buf, 3200u, 0.50f, &sres) == Q4_DUPLEX_OK &&
                  isfinite(sres.eot_prob) && sres.eot_prob > 0.70f && sres.is_complete,
                  "Live Smart Turn v3 scores EOT probability=%.4f (> 0.70)", sres.eot_prob);

            ss_duplex_obs_t obs;
            memset(&obs, 0, sizeof(obs));

            q4_duplex_cfg_t dcfg;
            q4_duplex_cfg_default(&dcfg, Q4_DUPLEX_LANG_ARABIC);
            dcfg.playback_sample_rate = 24000u;
            dcfg.smart_turn_ctx       = st_ctx;
            dcfg.auto_cascade_spec    = false;
            dcfg.event_cb             = ss_duplex_evt_cb;
            dcfg.playback_cb          = ss_duplex_play_cb;
            dcfg.user                 = &obs;

            q4_duplex_engine_t *deng = NULL;
            CHECK(q4_duplex_create(&dcfg, &deng) == Q4_DUPLEX_OK && deng != NULL,
                  "Create Eager Full-Duplex engine wired to live Smart Turn v3");
            if (deng) {
                obs.deng = deng;
                int16_t sp10[160], sil10[160], synth_chunk[960];
                memset(sil10, 0, sizeof(sil10));
                gen_speech_10ms(synth_chunk, 960u, 0u, 0.25f);
                uint64_t off = 0u;

                for (int f = 0; f < 40; f++) {
                    gen_speech_10ms(sp10, 160u, off, 0.35f);
                    off += 160u;
                    (void)q4_duplex_push_audio_pcm16(deng, sp10, 160u, 16000u);
                }
                CHECK(q4_duplex_get_state(deng) == Q4_DUPLEX_STATE_SPEAKING,
                      "Duplex transitions IDLE -> SPEAKING on harmonic speech");

                for (int f = 0; f < 60 && q4_duplex_get_state(deng) != Q4_DUPLEX_STATE_PAUSE_SPECULATE; f++) {
                    (void)q4_duplex_push_audio_pcm16(deng, sil10, 160u, 16000u);
                }
                const uint64_t gen_spec = q4_duplex_get_generation(deng);
                CHECK(q4_duplex_get_state(deng) == Q4_DUPLEX_STATE_PAUSE_SPECULATE &&
                      obs.spec_triggers >= 1u && gen_spec > 0u,
                      "Smart Turn EOT triggers eager PAUSE_SPECULATE (gen=%llu, triggers=%u)",
                      (unsigned long long)gen_spec, obs.spec_triggers);

                CHECK(q4_duplex_notify_spec_asr_ready(deng, gen_spec, "hello") == Q4_DUPLEX_OK &&
                      q4_duplex_notify_spec_llm_clause1_ready(deng, gen_spec, "alhamdulillah") == Q4_DUPLEX_OK,
                      "Epoch-fenced eager ASR + LLM Clause-1 notifications accepted");

                CHECK(q4_duplex_push_held_tts_pcm16(deng, gen_spec, synth_chunk, 960u, false) == Q4_DUPLEX_OK &&
                      obs.playback_samples == 0u && !obs.leaked_during_spec,
                      "Held Clause-1 PCM16 emits ZERO speaker samples during PAUSE_SPECULATE");

                for (int f = 0; f < 18; f++) {
                    gen_speech_10ms(sp10, 160u, off, 0.38f);
                    off += 160u;
                    (void)q4_duplex_push_audio_pcm16(deng, sp10, 160u, 16000u);
                }
                const uint64_t gen_after_cancel = q4_duplex_get_generation(deng);
                q4_duplex_stats_t st_cancel;
                q4_duplex_get_stats(deng, &st_cancel);
                CHECK(obs.cancels >= 1u &&
                      gen_after_cancel > gen_spec &&
                      q4_duplex_get_state(deng) == Q4_DUPLEX_STATE_SPEAKING &&
                      st_cancel.held_samples_discarded > 0u &&
                      obs.playback_samples == 0u,
                      "Resume-speech cancels eager speculation cleanly (cancels=%u, discarded=%zu, leaked=%zu)",
                      obs.cancels, st_cancel.held_samples_discarded, obs.playback_samples);

                CHECK(q4_duplex_push_held_tts_pcm16(deng, gen_spec, synth_chunk, 160u, false) == Q4_DUPLEX_ERR_STALE_GEN,
                      "Stale-generation chunk rejected with Q4_DUPLEX_ERR_STALE_GEN");

                for (int f = 0; f < 100 && q4_duplex_get_state(deng) != Q4_DUPLEX_STATE_COMMIT_SPEAK; f++) {
                    (void)q4_duplex_push_audio_pcm16(deng, sil10, 160u, 16000u);
                }
                const uint64_t gen_commit = q4_duplex_get_generation(deng);
                CHECK(q4_duplex_get_state(deng) == Q4_DUPLEX_STATE_COMMIT_SPEAK && obs.commits >= 1u,
                      "Smart Turn EOT commits playback (state=%s, commits=%u, gen=%llu)",
                      q4_duplex_state_name(q4_duplex_get_state(deng)),
                      obs.commits, (unsigned long long)gen_commit);

                CHECK(q4_duplex_push_held_tts_pcm16(deng, gen_commit, synth_chunk, 480u, false) == Q4_DUPLEX_OK &&
                      q4_duplex_push_held_tts_pcm16(deng, gen_commit, synth_chunk, 480u, false) == Q4_DUPLEX_OK,
                      "Committed playback pushes live PCM16 chunks cleanly");
                (void)q4_duplex_trigger_barge_in(deng);
                CHECK(obs.playback_samples >= 960u &&
                      obs.barge_ins >= 1u &&
                      obs.last_barge_ms < 10.0 &&
                      q4_duplex_is_aborted(deng) &&
                      q4_duplex_get_state(deng) == Q4_DUPLEX_STATE_IDLE,
                      "Committed playback emits audio then aborts on BARGE_IN (played=%zu, barge_ms=%.3f)",
                      obs.playback_samples, obs.last_barge_ms);

                q4_duplex_destroy(deng);
            }
        }
    }

    /* ---------------------------------------------------------------------
     * Test 2: Concurrent Multi-Threaded TSan Stress (Smart Turn v3)
     * --------------------------------------------------------------------- */
    if (st_ctx) {
        pthread_t th[4];
        ss_tsan_arg_t args[4];
        bool created[4] = { false, false, false, false };
        for (int i = 0; i < 4; i++) {
            args[i].st_ctx    = st_ctx;
            args[i].worker_id = i;
            args[i].ok        = false;
            created[i] = (pthread_create(&th[i], NULL, ss_tsan_worker, &args[i]) == 0);
        }
        bool all_ok = true;
        for (int i = 0; i < 4; i++) {
            if (created[i]) pthread_join(th[i], NULL);
            all_ok &= (created[i] && args[i].ok);
        }
        CHECK(all_ok, "4-thread concurrent Smart Turn v3 TSan stress passes with 0 races");
    }

    /* ---------------------------------------------------------------------
     * Test 3: Pluggable NPU Offload + Preemption Lossless CPU Fallback (Smart Turn v3)
     * --------------------------------------------------------------------- */
    if (st_ctx) {
        int16_t sp_buf[3200];
        gen_speech_10ms(sp_buf, 3200u, 0u, 0.35f);

        q4_audio_npu_set_backend(NULL);
        q4_audio_npu_reset_stats();
        q4_smart_turn_result_t st_cpu;
        CHECK(q4_smart_turn_score_pcm16(st_ctx, sp_buf, 3200u, 0.50f, &st_cpu) == Q4_DUPLEX_OK,
              "CPU-only golden succeeds for Smart Turn v3");

        ss_npu_mock_t mk;
        memset(&mk, 0, sizeof(mk));
        q4_audio_npu_backend_t be;
        memset(&be, 0, sizeof(be));
        be.ctx             = &mk;
        be.gemm            = ss_npu_mock_gemm;
        be.dwconv1d        = ss_npu_mock_dwconv1d;
        be.mhsa            = ss_npu_mock_mhsa;
        be.layernorm       = ss_npu_mock_layernorm;
        be.signal_barge_in = ss_npu_mock_barge_in;
        CHECK(q4_audio_npu_set_backend(&be) == Q4_AUD_OK && q4_audio_npu_is_available(),
              "q4_audio_npu_set_backend activates pluggable NPU backend");

        q4_smart_turn_result_t st_npu;
        CHECK(q4_smart_turn_score_pcm16(st_ctx, sp_buf, 3200u, 0.50f, &st_npu) == Q4_DUPLEX_OK,
              "Live NPU offload succeeds for Smart Turn v3");

        q4_audio_npu_stats_t nst;
        q4_audio_npu_get_stats(&nst);
        CHECK(fabsf(st_npu.eot_prob - st_cpu.eot_prob) < 1e-4f &&
              nst.npu_calls_ok > 0u && nst.gemm_ok > 0u && nst.mhsa_ok > 0u && nst.layernorm_ok > 0u,
              "NPU offload matches CPU golden (d_eot=%.6f, ok=%llu gemm=%llu mhsa=%llu ln=%llu)",
              (double)fabsf(st_npu.eot_prob - st_cpu.eot_prob),
              (unsigned long long)nst.npu_calls_ok, (unsigned long long)nst.gemm_ok,
              (unsigned long long)nst.mhsa_ok, (unsigned long long)nst.layernorm_ok);

        atomic_store_explicit(&mk.force_preempt, 1, memory_order_release);
        q4_smart_turn_result_t st_fb;
        CHECK(q4_smart_turn_score_pcm16(st_ctx, sp_buf, 3200u, 0.50f, &st_fb) == Q4_DUPLEX_OK,
              "LLM preemption falls back seamlessly to ARMv8.0-A CPU kernels");
        q4_audio_npu_get_stats(&nst);
        CHECK(st_fb.eot_prob == st_cpu.eot_prob && nst.preempt_fallbacks > 0u,
              "Preemption fallback is bit-exact vs CPU golden (preempt_fallbacks=%llu)",
              (unsigned long long)nst.preempt_fallbacks);

        q4_audio_npu_set_backend(NULL);
    }

    q4_smart_turn_close(st_ctx);
    unlink(q4st_hi_path);

    printf("\n=== Harmony v5.0 Audio Superstack (Smart Turn + Duplex) Summary: %d passed, %d failed ===\n",
           g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
