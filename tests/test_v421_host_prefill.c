/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * test_v421_host_prefill.c - Verification Suite for Engine v4.2.1 Host Prefill
 *                            Coalesced token_embd I/O, >256-tok embd_hotpin,
 *                            & Priority-FIFO Engram Worker Dispatch
 */
#define _GNU_SOURCE

#include "q4_engram_async.h"
#include "q4_engram_hotpin.h"
#include "q4_runtime.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: ", __func__, __LINE__);             \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_fail++;                                                          \
            return false;                                                      \
        }                                                                      \
    } while (0)

static uint32_t f32_bits(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static float bf16_to_f32_ref(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static uint16_t f32_to_bf16_rne_ref(float x) {
    uint32_t u = f32_bits(x);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

static int write_all_fd(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0u;
    while (off < n) {
        ssize_t w = write(fd, p + off, n - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        off += (size_t)w;
    }
    return 0;
}

/* Create a 4 KiB-aligned synthetic BF16 token_embd backing file (vocab x 2048 BF16 = 4096 B/row) */
static bool make_bf16_embd_file(const char *path,
                                uint64_t data_off,
                                uint32_t vocab,
                                uint32_t dim,
                                uint16_t **out_table) {
    const size_t total_el = (size_t)vocab * (size_t)dim;
    uint16_t *tbl = (uint16_t *)malloc(total_el * sizeof(uint16_t));
    if (!tbl) return false;
    for (uint32_t v = 0u; v < vocab; v++) {
        for (uint32_t d = 0u; d < dim; d++) {
            float val = ((float)((int)((v * 17u + d * 31u) % 257u) - 128)) * 0.03125f;
            tbl[(size_t)v * dim + d] = f32_to_bf16_rne_ref(val);
        }
    }
    int fd = open(path, O_CREAT | O_TRUNC | O_RDWR, 0600);
    if (fd < 0) {
        free(tbl);
        return false;
    }
    if (data_off > 0ULL) {
        uint8_t *hdr = (uint8_t *)calloc(1u, (size_t)data_off);
        if (!hdr || write_all_fd(fd, hdr, (size_t)data_off) != 0) {
            free(hdr);
            close(fd);
            free(tbl);
            return false;
        }
        free(hdr);
    }
    int rc = write_all_fd(fd, tbl, total_el * sizeof(uint16_t));
    close(fd);
    if (rc != 0) {
        free(tbl);
        return false;
    }
    *out_table = tbl;
    return true;
}

/* Create a synthetic 2-plane int8-row2048 backing file (vocab x 2048 int8 + FP32 row scales).
 * Supports intentionally odd vocab (e.g. 513 -> unpadded final half-page!) to test fallback. */
static bool make_int8_2plane_embd_file(const char *path,
                                       uint64_t plane0_off,
                                       uint32_t vocab,
                                       uint32_t dim,
                                       int8_t **out_q,
                                       float **out_sc,
                                       q4_tensor_desc_t *out_td) {
    const size_t q_bytes = (size_t)vocab * (size_t)dim;
    const size_t s_bytes = (size_t)vocab * sizeof(float);
    int8_t *q = (int8_t *)malloc(q_bytes);
    float *sc = (float *)malloc(s_bytes);
    if (!q || !sc) {
        free(q);
        free(sc);
        return false;
    }
    for (uint32_t v = 0u; v < vocab; v++) {
        sc[v] = 0.005f + 0.0001f * (float)(v % 97u);
        for (uint32_t d = 0u; d < dim; d++) {
            q[(size_t)v * dim + d] = (int8_t)(((int)((v * 29u + d * 13u) % 251u)) - 125);
        }
    }
    int fd = open(path, O_CREAT | O_TRUNC | O_RDWR, 0600);
    if (fd < 0) {
        free(q);
        free(sc);
        return false;
    }
    if (plane0_off > 0ULL) {
        uint8_t *pad = (uint8_t *)calloc(1u, (size_t)plane0_off);
        if (!pad || write_all_fd(fd, pad, (size_t)plane0_off) != 0) {
            free(pad);
            close(fd);
            free(q);
            free(sc);
            return false;
        }
        free(pad);
    }
    int rc = write_all_fd(fd, q, q_bytes);
    if (rc == 0) rc = write_all_fd(fd, sc, s_bytes);
    close(fd);
    if (rc != 0) {
        free(q);
        free(sc);
        return false;
    }
    memset(out_td, 0, sizeof(*out_td));
    out_td->qtype         = Q4_QT_HVX_Q8_G64;
    out_td->file_offset   = plane0_off;
    out_td->byte_size     = q_bytes + s_bytes;
    out_td->n_planes      = 2u;
    out_td->scale_dtype   = Q4_SCALE_FP32;
    out_td->plane_off[0]  = 0u;
    out_td->plane_size[0] = (uint64_t)q_bytes;
    out_td->plane_off[1]  = (uint64_t)q_bytes;
    out_td->plane_size[1] = (uint64_t)s_bytes;
    *out_q  = q;
    *out_sc = sc;
    return true;
}

/* Create a small valid Q4E1 (v1) engram file so we can test concurrent PLE + embd_fd priority */
static bool make_q4e1_file(const char *path, uint32_t n_rows, uint32_t row_dim) {
    q4_engram_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic        = Q4_MAGIC_ENGRAM;
    hdr.version      = Q4_FORMAT_VERSION;
    hdr.header_bytes = (uint32_t)sizeof(hdr);
    hdr.qtype        = Q4_QT_BF16;
    hdr.row_dim      = row_dim;
    hdr.row_bytes    = row_dim * 2u;
    hdr.data_offset  = 4096ULL;
    hdr.n_rows_active = n_rows;
    hdr.n_rows_padded = n_rows;
    hdr.global_scale  = 1.0f;
    uint8_t page0[4096];
    memset(page0, 0, sizeof(page0));
    memcpy(page0, &hdr, sizeof(hdr));

    const size_t data_bytes = (size_t)n_rows * (size_t)hdr.row_bytes;
    const size_t padded_bytes = (data_bytes + 4095u) & ~4095u;
    uint16_t *rows = (uint16_t *)calloc(1u, padded_bytes);
    if (!rows) return false;
    for (uint32_t r = 0u; r < n_rows; r++) {
        for (uint32_t d = 0u; d < row_dim; d++) {
            float v = 0.01f * (float)((r + d) % 61u);
            rows[(size_t)r * row_dim + d] = f32_to_bf16_rne_ref(v);
        }
    }
    int fd = open(path, O_CREAT | O_TRUNC | O_RDWR, 0600);
    if (fd < 0) {
        free(rows);
        return false;
    }
    int rc = write_all_fd(fd, page0, sizeof(page0));
    if (rc == 0) rc = write_all_fd(fd, rows, padded_bytes);
    close(fd);
    free(rows);
    return (rc == 0);
}

/* Test 1: BF16 4096 B embd_fd sorting + 128 KiB coalescing (0-ULP FP32 + raw + BF16 fast path) */
static bool test_embd_bf16_coalesced_0ulp(void) {
    char path[256];
    snprintf(path, sizeof(path), "/tmp/test_v421_embd_bf16_%d.bin", (int)getpid());
    const uint32_t vocab = 640u;
    const uint32_t dim   = 2048u;
    uint16_t *tbl = NULL;
    CHECK(make_bf16_embd_file(path, 4096ULL, vocab, dim, &tbl), "create bf16 file");

    q4_engram_ctx_t *ctx = q4_engram_open(NULL, 4);
    CHECK(ctx != NULL, "q4_engram_open(NULL)");
    CHECK(q4_engram_attach_token_embd(ctx, path, 4096ULL, vocab, dim,
                                      Q4_QT_BF16, dim * 2u, dim * 2u) == 0,
          "attach bf16 embd");

    /* 600 tokens: shuffled contiguous range + 2-page gaps + large gap + duplicates + OOB */
    const size_t n_tok = 600u;
    int32_t *toks = (int32_t *)malloc(n_tok * sizeof(int32_t));
    float *out_f32 = (float *)calloc(n_tok * dim, sizeof(float));
    uint16_t *out_raw = (uint16_t *)calloc(n_tok * dim, sizeof(uint16_t));
    CHECK(toks && out_f32 && out_raw, "alloc buffers");

    for (size_t i = 0u; i < n_tok; i++) {
        if (i == 599u) {
            toks[i] = (int32_t)(vocab + 99u); /* OOB -> clamped to 0 */
        } else if (i < 300u) {
            /* Reverse order contiguous [10..309] -> must sort & coalesce into <=128 KiB runs! */
            toks[i] = (int32_t)(309u - i);
        } else if (i < 450u) {
            /* Duplicates from [10..159] */
            toks[i] = (int32_t)(10u + (i - 300u));
        } else if (i < 550u) {
            /* Small-gap sparse [400, 402, 404, ..., 598] (gap=1 page <= 4 gap pages) */
            toks[i] = (int32_t)(400u + (i - 450u) * 2u);
        } else {
            /* Mix of low & high tokens */
            toks[i] = (int32_t)((i * 37u) % vocab);
        }
    }

    q4_engram_stats_t st0, st1;
    q4_engram_get_stats(ctx, &st0);
    CHECK(q4_engram_read_token_embd(ctx, toks, n_tok, out_f32, (uint8_t *)out_raw) == 0,
          "q4_engram_read_token_embd failed");
    q4_engram_get_stats(ctx, &st1);

    /* Verify coalescing actually triggered on embd_fd */
    CHECK(st1.coalesced_runs > st0.coalesced_runs,
          "expected coalesced_runs > 0 on embd_fd (got %llu)",
          (unsigned long long)(st1.coalesced_runs - st0.coalesced_runs));
    CHECK(st1.coalesced_reads_saved >= 300ULL,
          "expected >= 300 coalesced_reads_saved (got %llu)",
          (unsigned long long)(st1.coalesced_reads_saved - st0.coalesced_reads_saved));
    CHECK(st1.dedup_saved >= 150ULL,
          "expected >= 150 dedup_saved (got %llu)",
          (unsigned long long)(st1.dedup_saved - st0.dedup_saved));

    /* Verify 100.000% 0-ULP bit-exactness on EVERY element of out_raw & out_f32 */
    for (size_t i = 0u; i < n_tok; i++) {
        uint32_t tid = (toks[i] >= 0 && (uint32_t)toks[i] < vocab) ? (uint32_t)toks[i] : 0u;
        const uint16_t *ref_row = tbl + (size_t)tid * dim;
        CHECK(memcmp(out_raw + i * dim, ref_row, dim * sizeof(uint16_t)) == 0,
              "raw BF16 mismatch at tok[%zu]=%d", i, toks[i]);
        for (uint32_t d = 0u; d < dim; d++) {
            float ref_f = bf16_to_f32_ref(ref_row[d]);
            CHECK(f32_bits(out_f32[i * dim + d]) == f32_bits(ref_f),
                  "FP32 bit mismatch at tok[%zu][%u]", i, d);
        }
    }

    /* Also verify q4_engram_read_token_embd_bf16 direct path on n_tok=512 */
    uint16_t *out_bf16 = (uint16_t *)calloc(512u * dim, sizeof(uint16_t));
    CHECK(out_bf16 != NULL, "alloc out_bf16");
    CHECK(q4_engram_read_token_embd_bf16(ctx, toks, 512u, out_bf16) == 0,
          "read_token_embd_bf16 failed");
    for (size_t i = 0u; i < 512u; i++) {
        uint32_t tid = (toks[i] >= 0 && (uint32_t)toks[i] < vocab) ? (uint32_t)toks[i] : 0u;
        CHECK(memcmp(out_bf16 + i * dim, tbl + (size_t)tid * dim, dim * sizeof(uint16_t)) == 0,
              "read_token_embd_bf16 mismatch at %zu", i);
    }

    free(out_bf16);
    free(out_raw);
    free(out_f32);
    free(toks);
    q4_engram_close(ctx);
    free(tbl);
    unlink(path);
    return true;
}

/* Test 2: 2-plane int8-row2048 (rpp=2) page dedup + coalescing + odd-tail EOF fallback */
static bool test_embd_int8_2plane_rpp2_and_tail(void) {
    char path[256];
    snprintf(path, sizeof(path), "/tmp/test_v421_embd_i8_%d.bin", (int)getpid());
    const uint32_t vocab = 513u; /* Intentionally odd -> final 2048 B half-page */
    const uint32_t dim   = 2048u;
    int8_t *q = NULL;
    float *sc = NULL;
    q4_tensor_desc_t td;
    CHECK(make_int8_2plane_embd_file(path, 4096ULL, vocab, dim, &q, &sc, &td),
          "create 2-plane int8 file");

    q4_engram_ctx_t *ctx = q4_engram_open(NULL, 4);
    CHECK(ctx != NULL, "q4_engram_open(NULL)");
    CHECK(q4_engram_attach_token_embd_desc(ctx, path, &td, 4096ULL, vocab, dim) == 0,
          "attach 2-plane int8 embd");

    const size_t n_tok = 513u;
    int32_t *toks = (int32_t *)malloc(n_tok * sizeof(int32_t));
    float *out_f32 = (float *)calloc(n_tok * dim, sizeof(float));
    int8_t *out_raw = (int8_t *)calloc(n_tok * dim, sizeof(int8_t));
    CHECK(toks && out_f32 && out_raw, "alloc buffers");
    for (size_t i = 0u; i < n_tok; i++) {
        toks[i] = (int32_t)(vocab - 1u - i); /* Reverse order incl. odd tail row 512 */
    }

    q4_engram_stats_t st0, st1;
    q4_engram_get_stats(ctx, &st0);
    CHECK(q4_engram_read_token_embd(ctx, toks, n_tok, out_f32, (uint8_t *)out_raw) == 0,
          "read 2-plane int8 failed");
    q4_engram_get_stats(ctx, &st1);

    /* 513 rows pack into 257 4 KiB pages -> >= 256 page-dedup saves + coalesced runs! */
    CHECK(st1.page_dedup_saved >= 256ULL,
          "expected >= 256 page_dedup_saved for rpp=2 (got %llu)",
          (unsigned long long)(st1.page_dedup_saved - st0.page_dedup_saved));
    CHECK(st1.coalesced_reads_saved >= 200ULL,
          "expected >= 200 coalesced_reads_saved for rpp=2 (got %llu)",
          (unsigned long long)(st1.coalesced_reads_saved - st0.coalesced_reads_saved));

    for (size_t i = 0u; i < n_tok; i++) {
        uint32_t tid = (uint32_t)toks[i];
        const int8_t *rq = q + (size_t)tid * dim;
        const float rs = sc[tid];
        CHECK(memcmp(out_raw + i * dim, rq, dim) == 0, "int8 raw mismatch at %zu", i);
        for (uint32_t d = 0u; d < dim; d++) {
            float ref_f = rs * (float)rq[d];
            CHECK(f32_bits(out_f32[i * dim + d]) == f32_bits(ref_f),
                  "int8 FP32 mismatch at tok[%zu][%u]", i, d);
        }
    }

    free(out_raw);
    free(out_f32);
    free(toks);
    q4_engram_close(ctx);
    free(q);
    free(sc);
    unlink(path);
    return true;
}

/* Test 3: embd_hotpin cap lifted for n_tok > 256 (100% hit 0-UFS + mixed hit/miss 0-ULP) */
static bool test_embd_hotpin_over_256_tokens(void) {
    char path[256];
    snprintf(path, sizeof(path), "/tmp/test_v421_hotpin_%d.bin", (int)getpid());
    const uint32_t vocab = 1024u;
    const uint32_t dim   = 2048u;
    uint16_t *tbl = NULL;
    CHECK(make_bf16_embd_file(path, 4096ULL, vocab, dim, &tbl), "create bf16 file");

    q4_engram_ctx_t *ctx = q4_engram_open(NULL, 4);
    CHECK(ctx != NULL, "q4_engram_open(NULL)");
    CHECK(q4_engram_attach_token_embd(ctx, path, 4096ULL, vocab, dim,
                                      Q4_QT_BF16, dim * 2u, dim * 2u) == 0,
          "attach bf16 embd");

    /* Pin tokens [0..199] in 1 MiB hotpin (200 * 4 KiB = 800 KiB < 1 MiB) */
    uint32_t prio_ids[200];
    for (uint32_t i = 0u; i < 200u; i++) prio_ids[i] = i;
    q4_hotpin_priority_t prio;
    memset(&prio, 0, sizeof(prio));
    prio.extra_priority_ids = prio_ids;
    prio.n_extra_priority   = 200u;
    CHECK(q4_engram_set_embed_hotpin_mb(ctx, 1u, &prio) == 0, "enable 1 MiB embd_hotpin");

    /* Case A: 512 tokens (> 256!), ALL in pinned [0..199] -> MUST serve 100% from RAM (0 UFS bytes!) */
    const size_t n_all_hit = 512u;
    int32_t *tok_hit = (int32_t *)malloc(n_all_hit * sizeof(int32_t));
    float *f32_hit = (float *)calloc(n_all_hit * dim, sizeof(float));
    CHECK(tok_hit && f32_hit, "alloc all-hit buffers");
    for (size_t i = 0u; i < n_all_hit; i++) {
        tok_hit[i] = (int32_t)(i % 200u);
    }

    q4_engram_stats_t s0, s1;
    q4_engram_lru_stats_t l0, l1;
    q4_engram_get_stats(ctx, &s0);
    q4_engram_get_lru_stats(ctx, &l0);
    CHECK(q4_engram_read_token_embd(ctx, tok_hit, n_all_hit, f32_hit, NULL) == 0,
          "all-hit >256 read failed");
    q4_engram_get_stats(ctx, &s1);
    q4_engram_get_lru_stats(ctx, &l1);

    CHECK(s1.ufs_bytes_read == s0.ufs_bytes_read,
          "expected 0 UFS bytes for 512-tok 100%% hotpin hit (got %llu)",
          (unsigned long long)(s1.ufs_bytes_read - s0.ufs_bytes_read));
    CHECK(l1.embd_hits - l0.embd_hits >= n_all_hit,
          "expected >= 512 embd_hits (got %llu)",
          (unsigned long long)(l1.embd_hits - l0.embd_hits));
    for (size_t i = 0u; i < n_all_hit; i++) {
        const uint16_t *ref = tbl + (size_t)tok_hit[i] * dim;
        for (uint32_t d = 0u; d < dim; d++) {
            CHECK(f32_bits(f32_hit[i * dim + d]) == f32_bits(bf16_to_f32_ref(ref[d])),
                  "all-hit >256 mismatch at [%zu][%u]", i, d);
        }
    }

    /* Case B: 640 tokens (> 256!), mixed 320 hotpin hits [0..199] + 320 misses [500..819] w/ dups */
    const size_t n_mix = 640u;
    int32_t *tok_mix = (int32_t *)malloc(n_mix * sizeof(int32_t));
    float *f32_mix = (float *)calloc(n_mix * dim, sizeof(float));
    uint16_t *raw_mix = (uint16_t *)calloc(n_mix * dim, sizeof(uint16_t));
    CHECK(tok_mix && f32_mix && raw_mix, "alloc mixed buffers");
    for (size_t i = 0u; i < n_mix; i++) {
        if ((i & 1u) == 0u) {
            tok_mix[i] = (int32_t)((i / 2u) % 200u); /* Hotpin hit */
        } else {
            tok_mix[i] = (int32_t)(500u + ((i / 2u) % 240u)); /* Miss w/ duplicates */
        }
    }

    q4_engram_get_stats(ctx, &s0);
    q4_engram_get_lru_stats(ctx, &l0);
    CHECK(q4_engram_read_token_embd(ctx, tok_mix, n_mix, f32_mix, (uint8_t *)raw_mix) == 0,
          "mixed >256 read failed");
    q4_engram_get_stats(ctx, &s1);
    q4_engram_get_lru_stats(ctx, &l1);

    CHECK(l1.embd_hits - l0.embd_hits >= 320ULL,
          "expected >= 320 hotpin hits in mixed 640-tok batch (got %llu)",
          (unsigned long long)(l1.embd_hits - l0.embd_hits));
    CHECK(s1.coalesced_reads_saved >= 200ULL,
          "expected misses in mixed >256 batch to coalesce (got %llu)",
          (unsigned long long)(s1.coalesced_reads_saved - s0.coalesced_reads_saved));

    for (size_t i = 0u; i < n_mix; i++) {
        const uint16_t *ref = tbl + (size_t)tok_mix[i] * dim;
        CHECK(memcmp(raw_mix + i * dim, ref, dim * sizeof(uint16_t)) == 0,
              "mixed >256 raw mismatch at %zu", i);
        for (uint32_t d = 0u; d < dim; d++) {
            CHECK(f32_bits(f32_mix[i * dim + d]) == f32_bits(bf16_to_f32_ref(ref[d])),
                  "mixed >256 FP32 mismatch at [%zu][%u]", i, d);
        }
    }

    free(raw_mix);
    free(f32_mix);
    free(tok_mix);
    free(f32_hit);
    free(tok_hit);
    q4_engram_close(ctx);
    free(tbl);
    unlink(path);
    return true;
}

/* Test 4: Concurrent multi-window PLE prefetch + embd_fd sync read across job_cursor wrap */
static bool test_concurrent_ple_windows_and_embd_fifo(void) {
    char ple_path[256], emb_path[256];
    snprintf(ple_path, sizeof(ple_path), "/tmp/test_v421_ple_%d.q4e", (int)getpid());
    snprintf(emb_path, sizeof(emb_path), "/tmp/test_v421_emb_%d.bin", (int)getpid());
    const uint32_t ple_rows = 2048u;
    const uint32_t ple_dim  = 32u;
    const uint32_t vocab    = 256u;
    const uint32_t emb_dim  = 2048u;
    uint16_t *emb_tbl = NULL;
    CHECK(make_q4e1_file(ple_path, ple_rows, ple_dim), "create q4e1 file");
    CHECK(make_bf16_embd_file(emb_path, 4096ULL, vocab, emb_dim, &emb_tbl), "create bf16 file");

    q4_engram_ctx_t *ctx = q4_engram_open(ple_path, 4);
    CHECK(ctx != NULL, "open q4e1");
    CHECK(q4_engram_attach_token_embd(ctx, emb_path, 4096ULL, vocab, emb_dim,
                                      Q4_QT_BF16, emb_dim * 2u, emb_dim * 2u) == 0,
          "attach embd");

    /* Advance job_cursor past 7 to force wrap-around (slot 7 -> slot 0, 1, 2) */
    int32_t hist[512];
    for (size_t i = 0u; i < 512u; i++) hist[i] = (int32_t)((i * 19u + 5u) % vocab);
    float *ple_out = (float *)calloc(512u * Q4_PLE_TOTAL_HEADS * ple_dim, sizeof(float));
    float *ple_ref = (float *)calloc(512u * Q4_PLE_TOTAL_HEADS * ple_dim, sizeof(float));
    float *emb_out = (float *)calloc(256u * emb_dim, sizeof(float));
    CHECK(ple_out && ple_ref && emb_out, "alloc buffers");

    /* Single monolithic reference PLE read */
    int jref = q4_engram_prefetch_async(ctx, hist, 512u, 0u, 512u, ple_ref, NULL);
    CHECK(jref >= 0 && q4_engram_wait(ctx, jref) == 0, "ref PLE read");

    /* Bump job_cursor to 7 via 6 quick reads */
    for (int r = 0; r < 6; r++) {
        int jr = q4_engram_prefetch_async(ctx, hist, 512u, 0u, 16u, ple_out, NULL);
        CHECK(jr >= 0 && q4_engram_wait(ctx, jr) == 0, "bump cursor");
    }

    /* Submit 4 progressive PLE windows [0..63], [64..191], [192..351], [352..511] across wrap,
     * THEN run synchronous embd_fd read concurrently while PLE windows are in flight! */
    memset(ple_out, 0, 512u * Q4_PLE_TOTAL_HEADS * ple_dim * sizeof(float));
    const size_t w_off[4] = { 0u, 64u, 192u, 352u };
    const size_t w_len[4] = { 64u, 128u, 160u, 160u };
    int jids[4];
    for (int w = 0; w < 4; w++) {
        jids[w] = q4_engram_prefetch_async(ctx, hist, 512u, w_off[w], w_len[w],
                                           ple_out + w_off[w] * Q4_PLE_TOTAL_HEADS * ple_dim, NULL);
        CHECK(jids[w] >= 0, "submit PLE window %d", w);
    }

    /* Concurrent synchronous embd_fd read (prio=2 preempts prio=1 PLE windows!) */
    CHECK(q4_engram_read_token_embd(ctx, hist, 256u, emb_out, NULL) == 0,
          "concurrent embd_fd read failed");

    for (int w = 0; w < 4; w++) {
        CHECK(q4_engram_wait(ctx, jids[w]) == 0, "wait PLE window %d", w);
    }

    /* Bit-exact check: split 4-window PLE == monolithic PLE */
    CHECK(memcmp(ple_out, ple_ref, 512u * Q4_PLE_TOTAL_HEADS * ple_dim * sizeof(float)) == 0,
          "split 4-window PLE != monolithic PLE");

    /* Bit-exact check: concurrent embd_fd == reference BF16 table */
    for (size_t i = 0u; i < 256u; i++) {
        const uint16_t *ref = emb_tbl + (size_t)hist[i] * emb_dim;
        for (uint32_t d = 0u; d < emb_dim; d++) {
            CHECK(f32_bits(emb_out[i * emb_dim + d]) == f32_bits(bf16_to_f32_ref(ref[d])),
                  "concurrent embd_fd mismatch at [%zu][%u]", i, d);
        }
    }

    free(emb_out);
    free(ple_ref);
    free(ple_out);
    q4_engram_close(ctx);
    free(emb_tbl);
    unlink(ple_path);
    unlink(emb_path);
    return true;
}

/* Test 5: CECAR auto PD-LRU 16 GB partial-fit guard (#4054 Item 3) */
static bool test_cecar_auto_pdlru_16gb_guard(void) {
    const uint64_t tot = 10240ULL;
    const uint64_t b16 = 9000ULL << 20;
    const uint64_t b8  = 2800ULL << 20;
    const uint64_t b12 = 4200ULL << 20;

    /* 16 GB 99.77%, 99.12%, 95.8%, 90.0%, 100% -> MUST NOT trigger auto PD-LRU */
    CHECK(!q4_cecar_auto_pdlru_should_enable(0u, b16, 16384.0, 10240ULL, tot), "16GB 100%%");
    CHECK(!q4_cecar_auto_pdlru_should_enable(0u, b16, 16384.0, 10216ULL, tot), "16GB 99.77%%");
    CHECK(!q4_cecar_auto_pdlru_should_enable(0u, b16, 16384.0, 10150ULL, tot), "16GB 99.12%%");
    CHECK(!q4_cecar_auto_pdlru_should_enable(0u, b16, 16384.0,  9810ULL, tot), "16GB 95.8%%");
    CHECK(!q4_cecar_auto_pdlru_should_enable(0u, b16, 16384.0,  9216ULL, tot), "16GB 90.0%% exact");
    /* 16 GB genuine heavy spill (<90%) -> allowed */
    CHECK(q4_cecar_auto_pdlru_should_enable(0u, b16, 16384.0,  9100ULL, tot), "16GB 88.9%% spill");
    /* 8 GB & 12 GB partial fit -> enabled (preserves Wave C1 8 GB wins!) */
    CHECK(q4_cecar_auto_pdlru_should_enable(2800u, b8, 16384.0, 3200ULL, tot), "8GB budget spill");
    CHECK(q4_cecar_auto_pdlru_should_enable(0u, b8, 8192.0, 3200ULL, tot), "8GB HW spill");
    CHECK(q4_cecar_auto_pdlru_should_enable(0u, b12, 12288.0, 7000ULL, tot), "12GB HW spill");
    /* 0 experts / full fit -> always false */
    CHECK(!q4_cecar_auto_pdlru_should_enable(2800u, b8, 8192.0, 0ULL, 0ULL), "total=0");
    CHECK(!q4_cecar_auto_pdlru_should_enable(2800u, b8, 8192.0, tot, tot), "full fit");
    return true;
}

/* Test 6: FITQ2 --gpu-pass-b default frac=45% + 8 GB / <85% UFS-spill auto-disable guard */
static bool test_gpu_pass_b_fitq2_frac45_and_ufs_guard(void) {
    CHECK(Q4_GPU_PASS_B_FRAC_PINGPONG_DEFAULT == 65u, "legacy V4 PP default stays 65");
    CHECK(Q4_GPU_PASS_B_FRAC_PINGPONG_DEFAULT_FITQ2 == 45u, "FITQ2 PP default is 45");

    /* Adaptive / fixed init checks */
    q4_pb_gpu_adapt_ctrl_t fq_fixed, fq_exp, fq_adapt, v4_fixed;
    q4_pb_gpu_adapt_init_ex(&fq_fixed, false, 34u, false, true,  true);
    q4_pb_gpu_adapt_init_ex(&fq_exp,   false, 50u, true,  true,  true);
    q4_pb_gpu_adapt_init_ex(&fq_adapt, true,  34u, false, true,  true);
    q4_pb_gpu_adapt_init_ex(&v4_fixed, false, 34u, false, true,  false);
    CHECK(fq_fixed.frac_cur == 45u && fq_fixed.frac_init == 45u, "FITQ2 PP fixed=45");
    CHECK(fq_exp.frac_cur   == 50u && fq_exp.frac_init   == 50u, "FITQ2 explicit override=50");
    CHECK(fq_adapt.enabled && fq_adapt.frac_init == 30u && fq_adapt.max_frac == 65u,
          "FITQ2 adaptive seed=30 cap=65");
    CHECK(v4_fixed.frac_cur == 65u && v4_fixed.frac_init == 65u, "V4 legacy PP fixed=65");

    /* 8 GB / <85% UFS-spill auto-disable guard + debug override */
    const uint64_t tot = 10240ULL;
    const uint64_t b16 = 9000ULL << 20;
    const uint64_t b8  = 2800ULL << 20;
    CHECK(q4_pass_b_gpu_blocked_by_ufs_spill(2800u, b8, 16384.0, 3500ULL, tot, NULL),
          "8GB ram_budget blocked");
    CHECK(q4_pass_b_gpu_blocked_by_ufs_spill(0u, b8, 8192.0, 0ULL, 0ULL, NULL),
          "8GB HW blocked before ecache");
    CHECK(q4_pass_b_gpu_blocked_by_ufs_spill(0u, b16, 16384.0, 8600ULL, tot, NULL),
          "16GB 84%% resident blocked");
    CHECK(!q4_pass_b_gpu_blocked_by_ufs_spill(0u, b16, 16384.0, 8704ULL, tot, NULL),
          "16GB 85.0%% exact allowed");
    CHECK(!q4_pass_b_gpu_blocked_by_ufs_spill(0u, b16, 16384.0, 10150ULL, tot, NULL),
          "16GB 99.12%% 1-slab jitter allowed");
    CHECK(!q4_pass_b_gpu_blocked_by_ufs_spill(0u, b16, 16384.0, tot, tot, NULL),
          "16GB 100%% allowed");
    CHECK(!q4_pass_b_gpu_blocked_by_ufs_spill(2800u, b8, 8192.0, 3000ULL, tot, "1"),
          "HARMONY_GPU_PASS_B_ALLOW_UFS_SPILL=1 override");
    return true;
}

typedef struct mock_csr_ctx {
    q4_two_pass_arena_t *arena;
    uint32_t             k_tok;
    uint32_t             top_k;
    uint32_t             pass_b_seen;
    uint16_t            *ref_tok;
    float               *ref_w;
    q4_two_pass_csr_t    ref_csr;
    bool                 csr_exact;
} mock_csr_ctx_t;

static int mock_csr_embed_init(void *vctx, uint32_t tok_off, uint32_t k_len, float *r_all_dst) {
    (void)vctx; (void)tok_off;
    memset(r_all_dst, 0, (size_t)k_len * Q4_HC_STREAMS * Q4_HIDDEN_SIZE * sizeof(float));
    return 0;
}

static int mock_csr_submit_cmd(void *vctx, const q4_cmd_t *cmd, q4_cpl_t *out_cpl) {
    mock_csr_ctx_t *mc = (mock_csr_ctx_t *)vctx;
    memset(out_cpl, 0, sizeof(*out_cpl));
    out_cpl->status = Q4_OK;
    if (cmd->opcode == Q4_OP_TWO_PASS_DENSE_PRE) {
        out_cpl->status = Q4_ERR_BAD_OPCODE;
        return Q4_ERR_BAD_OPCODE;
    }
    if (cmd->opcode == Q4_OP_TWO_PASS_PASS_A) {
        /* Deterministic synthetic routing for this sub-chunk (pos_start == sub_off for tok_off=0) */
        const uint32_t sub_off = cmd->pos_start;
        const uint32_t sub_k   = cmd->batch_k;
        for (uint32_t t = 0u; t < sub_k; t++) {
            const uint32_t gt = sub_off + t;
            if (gt >= mc->k_tok) return Q4_ERR_INVALID_ARG;
            for (uint32_t r = 0u; r < mc->top_k; r++) {
                uint16_t eid = (uint16_t)((gt * 17u + r * 31u + cmd->layer_id * 7u) % Q4_NUM_EXPERTS);
                mc->arena->router_idx[(size_t)gt * mc->top_k + r] = eid;
                mc->arena->router_w[(size_t)gt * mc->top_k + r]   = 0.125f + 0.01f * (float)r;
            }
        }
    } else if (cmd->opcode == Q4_OP_TWO_PASS_PASS_B) {
        /* Verify L2-hot CSR scatter in arena->csr_* matches direct reference bit-for-bit! */
        int brc = 0;
        if (cmd->layer_id < 2u) {
            brc = q4_two_pass_build_csr(mc->arena->router_idx, mc->arena->router_w,
                                        mc->k_tok, mc->top_k, Q4_NUM_EXPERTS,
                                        mc->ref_tok, mc->ref_w, &mc->ref_csr);
        } else {
            brc = q4_two_pass_build_csr_single_tok(mc->arena->router_idx, mc->arena->router_w,
                                                   mc->k_tok, mc->k_tok - 1u, mc->top_k, Q4_NUM_EXPERTS,
                                                   mc->ref_tok, mc->ref_w, &mc->ref_csr);
        }
        const uint32_t np = mc->ref_csr.total_pairs;
        if (brc != 0 ||
            memcmp(mc->arena->csr_offsets, mc->ref_csr.off, (Q4_NUM_EXPERTS + 1u) * sizeof(uint32_t)) != 0 ||
            memcmp(mc->arena->csr_tok_idx, mc->ref_tok, np * sizeof(uint16_t)) != 0 ||
            memcmp(mc->arena->csr_weights, mc->ref_w,   np * sizeof(float)) != 0) {
            mc->csr_exact = false;
        }
        mc->pass_b_seen++;
    }
    return Q4_OK;
}

/* Test 7: Q4_MOE_AB_MASK parser, cached sys_mem_total_mb, strict_quran_mode, & L2-hot CSR parity */
static bool test_moe_ab_mask_strict_quran_and_l2_csr(void) {
    CHECK(Q4_ACCEL_MOE_AB_WORK6_OVL == (1u << 25), "bit 25");
    CHECK(Q4_ACCEL_MOE_AB_HMX_NM64_2 == (1u << 26), "bit 26");
    CHECK(Q4_ACCEL_NO_BF16_RALL == (1u << 28), "bit 28");
    CHECK((Q4_ACCEL_MOE_AB_MASK_ALLOWED & 0x1Fu) == 0u, "zero collision with bits 0..4");
    CHECK(q4_parse_moe_ab_mask_env(NULL) == 0u, "NULL");
    CHECK(q4_parse_moe_ab_mask_env("") == 0u, "empty");
    CHECK(q4_parse_moe_ab_mask_env("0x2000000") == (1u << 25), "Work6 hex");
    CHECK(q4_parse_moe_ab_mask_env("0x4000000") == (1u << 26), "nm64_2 hex");
    CHECK(q4_parse_moe_ab_mask_env("0x6000000") == ((1u << 25) | (1u << 26)), "both hex");
    CHECK(q4_parse_moe_ab_mask_env("0x10000000") == (1u << 28), "NO_BF16_RALL hex");
    CHECK(q4_parse_moe_ab_mask_env("0xFFFFFFFF") == Q4_ACCEL_MOE_AB_MASK_ALLOWED,
          "masks strictly to bits 25..28");
    CHECK(q4_parse_moe_ab_mask_env("not_a_number") == 0u, "invalid -> 0");

    /* Live cpu-ref engine: cached sys_mem_total_mb + strict_quran_mode getter/setter + auto-detect */
    q4_engine_config_t cfg;
    q4_engine_config_default(&cfg);
    cfg.cpu_ref_mode = true;
    cfg.max_context  = 256u;
    cfg.verbose      = false;
    q4_engine_t *eng = q4_engine_open(&cfg);
    CHECK(eng != NULL, "q4_engine_open(cpu-ref)");
    CHECK(q4_engine_sys_mem_total_mb(eng) > 0.0, "cached sys_mem_total_mb > 0");
    CHECK(!q4_engine_get_strict_quran_mode(eng), "strict_quran_mode default false");
    q4_engine_set_strict_quran_mode(eng, true);
    CHECK(q4_engine_get_strict_quran_mode(eng), "strict_quran_mode true");
    /* Exercise full q4_generate under strict_quran_mode=true (exercises EVICT/trec bypass path cleanly) */
    {
        q4_gen_params_t gp;
        q4_gen_params_default(&gp);
        gp.max_tokens = 4;
        gp.spec_mode  = Q4_SPEC_DFLASH2;
        gp.sample.temperature = 0.0f;
        int32_t pt[4] = { 10, 20, 30, 40 };
        q4_turn_timings_t tm;
        q4_finish_reason_t fr = q4_generate(eng, pt, 4u, &gp, NULL, NULL, NULL, NULL, &tm);
        CHECK(fr != Q4_FINISH_ERROR && tm.gen_tokens > 0u,
              "q4_generate under strict_quran_mode=true succeeded (fr=%d gen=%u)",
              (int)fr, tm.gen_tokens);
    }
    q4_engine_set_strict_quran_mode(eng, false);
    CHECK(!q4_engine_get_strict_quran_mode(eng), "strict_quran_mode false");
    q4_engine_close(eng);

    /* L2-hot CSR scatter bit-exactness via q4_two_pass_execute_via_cmds */
    q4_two_pass_arena_t arena;
    CHECK(q4_two_pass_arena_init_host(&arena, 512u, Q4_TOP_K_EXPERTS) == 0,
          "init mock host arena");

    const uint32_t k_tok = 192u;
    const uint32_t np    = k_tok * Q4_TOP_K_EXPERTS;
    mock_csr_ctx_t mc;
    memset(&mc, 0, sizeof(mc));
    mc.arena     = &arena;
    mc.k_tok     = k_tok;
    mc.top_k     = Q4_TOP_K_EXPERTS;
    mc.ref_tok   = (uint16_t *)malloc(np * sizeof(uint16_t));
    mc.ref_w     = (float    *)malloc(np * sizeof(float));
    mc.csr_exact = true;
    CHECK(mc.ref_tok && mc.ref_w, "alloc ref CSR");

    q4_two_pass_dsp_transport_t tr;
    memset(&tr, 0, sizeof(tr));
    tr.ctx        = &mc;
    tr.embed_init = mock_csr_embed_init;
    tr.submit_cmd = mock_csr_submit_cmd;
    tr.max_k_super = 512u;
    q4_two_pass_stats_t st;
    memset(&st, 0, sizeof(st));
    bool used_fb = false;
    int rc = q4_two_pass_execute_via_cmds(&arena, &tr, k_tok, 3u, 64u, NULL, &st, &used_fb);
    CHECK(rc == 0 && !used_fb && mc.pass_b_seen == 3u && mc.csr_exact,
          "L2-hot CSR scatter bit-exact across 3 layers (rc=%d fb=%d seen=%u exact=%d)",
          rc, (int)used_fb, mc.pass_b_seen, (int)mc.csr_exact);

    free(mc.ref_tok);
    free(mc.ref_w);
    q4_two_pass_arena_free_host(&arena);
    return true;
}

int main(void) {
    struct {
        const char *name;
        bool (*fn)(void);
    } suite[] = {
        { "embd_bf16_coalesced_0ulp",              test_embd_bf16_coalesced_0ulp },
        { "embd_int8_2plane_rpp2_and_tail",        test_embd_int8_2plane_rpp2_and_tail },
        { "embd_hotpin_over_256_tokens",           test_embd_hotpin_over_256_tokens },
        { "concurrent_ple_windows_and_embd_fifo",  test_concurrent_ple_windows_and_embd_fifo },
        { "cecar_auto_pdlru_16gb_guard",           test_cecar_auto_pdlru_16gb_guard },
        { "gpu_pass_b_fitq2_frac45_and_ufs_guard", test_gpu_pass_b_fitq2_frac45_and_ufs_guard },
        { "moe_ab_mask_strict_quran_and_l2_csr",   test_moe_ab_mask_strict_quran_and_l2_csr },
    };
    const size_t n = sizeof(suite) / sizeof(suite[0]);
    for (size_t i = 0u; i < n; i++) {
        if (suite[i].fn()) {
            printf("[PASS] %s\n", suite[i].name);
            g_pass++;
        } else {
            printf("[FAIL] %s\n", suite[i].name);
        }
    }
    printf("SUMMARY: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
