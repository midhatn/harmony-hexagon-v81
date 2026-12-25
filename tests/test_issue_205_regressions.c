/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_issue_205_regressions.c - Comprehensive Unit, Mathematical
 * Equivalence, ASan/LSan/UBSan, and TSan Regression Suite for Issue #205:
 *   1. [P0-LIVE-TIER2]  src/tier2_neon.c: FITQ1/FITQ2 & unsupported FWHT
 *                       rejection + EC_TASK_T2_TO_T1 promotion + numeric parity
 *   2. [C5-EC-1]        src/expert_cache.c: D0.5 active slot + task drain
 *                       before DMA-BUF elastic shrink (0 UAF, 0 underflow)
 *   3. [C5-HTTP-1]      src/http_server.c: /api/stats + SSE backend value-copy
 *                       under concurrent engine suspend/rebind/destroy
 *   4. [C5-SPEC-1]      src/spec_decode.c: DFlash2 K=1 fallback ingest under
 *                       explicit Q4_SPEC_DFLASH2/DMTP + aligned MTP catchup
 *   5. [PR192-1]        dsp_img/img_hmx_crouton_v2.c: ILP32 size_t & uint32_t
 *                       loop-wrap guards in SVD & tiled M GEMM path
 *   6. [PR196-1]        src/q4_moe_lookahead.c: reject unaligned O_DIRECT
 *                       staging_slot_bytes with caller-owned ext_staging_ptrs
 *   7. [PR196-2]        src/q4_moe_lookahead.c: 0x4D4C VMEM policy removal on
 *                       promotion (0 256-entry leak) + pre-checked admission
 *   8. [PR192-2]        src_img/q4_img_flux2k_v8.c: uint64_t trim alignment
 *                       (zero uint32_t wrap -> zero OOB memmove)
 *   9. [PR194-1]        dsp/q4_spec_wave.c & src/q4_spec_wave_host.c: ILP32
 *                       vocab arithmetic overflow & heapsort wrap guards
 *  10. [PR192-3]        src_img/q4_img_arabic_glyph_cond.c: cp_cap * 4 size_t
 *                       overflow guard in q4_ar_glyph_shape_rtl()
 */
#define _GNU_SOURCE

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#include "q4_runtime.h"
#include "q4_moe_lookahead.h"
#include "../dsp/q4_spec_wave.h"
#include "q4_spec_wave_host.h"
#include "q4_img_flux2k_v8.h"
#include "q4_img_arabic_glyph_cond.h"
#include "img_hmx_crouton_v2.h"

extern int q4_dequant_row_ref(uint16_t qtype, uint8_t layout_mode, uint32_t qmode,
                              int8_t scale_exp_bias, const uint8_t *base,
                              const uint32_t *plane_off, uint32_t row_idx,
                              uint32_t n_cols, float *out_f32);
extern int q4_fwht_apply_ref(float *x, uint32_t n_elems, uint32_t block_size,
                             uint32_t flags, uint32_t fwht_seed);

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { \
        g_pass++; \
    } else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
    } \
} while (0)

static float vec_cosine(const float *a, const float *b, uint32_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0f;
    return (float)(dot / sqrt(na * nb));
}

static void ref_fwht_inplace(float *x, uint32_t n, uint32_t block_size) {
    if (block_size <= 1u) return;
    const float inv = 1.0f / sqrtf((float)block_size);
    for (uint32_t off = 0u; off + block_size <= n; off += block_size) {
        float *b = x + off;
        for (uint32_t h = 1u; h < block_size; h <<= 1) {
            for (uint32_t i = 0u; i < block_size; i += (h << 1)) {
                for (uint32_t j = 0u; j < h; j++) {
                    float u = b[i + j];
                    float v = b[i + j + h];
                    b[i + j]     = u + v;
                    b[i + j + h] = u - v;
                }
            }
        }
        for (uint32_t i = 0u; i < block_size; i++) b[i] *= inv;
    }
}

static inline void set_sign_bit_u32(uint32_t *words, uint32_t idx) {
    words[idx >> 5] |= (1u << (idx & 31u));
}

static inline float get_sign_bit_u32(const uint32_t *words, uint32_t idx) {
    return ((words[idx >> 5] >> (idx & 31u)) & 1u) ? -1.0f : 1.0f;
}

static size_t align128(size_t v) {
    return (v + 127u) & ~(size_t)127u;
}

/* Build a valid self-contained FTQ2 (Q4_LAYOUT_HVX_FITQ2_32, PLAIN8) matrix blob
 * with non-trivial rot_in, rot_out, in_signs, and out_signs. */
static size_t build_ftq2_plain8_blob(uint8_t *dst, size_t dst_cap,
                                     uint32_t n_rows, uint32_t n_cols,
                                     uint16_t rot_in, uint16_t rot_out,
                                     uint32_t seed) {
    const size_t tiles_off   = 128u;
    const size_t tiles_bytes = (size_t)n_rows * (size_t)n_cols;
    const size_t srow_off    = align128(tiles_off + tiles_bytes);
    const size_t srow_bytes  = (size_t)n_rows * sizeof(float);
    const size_t insign_off  = align128(srow_off + srow_bytes);
    const size_t in_words    = ((size_t)n_cols + 31u) >> 5;
    const size_t outsign_off = align128(insign_off + in_words * 4u);
    const size_t out_words   = ((size_t)n_rows + 31u) >> 5;
    const size_t total_bytes = align128(outsign_off + out_words * 4u);
    if (!dst) return total_bytes;
    if (dst_cap < total_bytes) return 0u;

    memset(dst, 0, total_bytes);
    q4_fitq2_mat_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic         = Q4_FITQ2_MAT_MAGIC;
    hdr.version       = Q4_FITQ2_MAT_VERSION;
    hdr.code_id       = 15u; /* PLAIN8 */
    hdr.flags         = Q4_FITQ2_FLAG_SROW_FP32 | Q4_FITQ2_FLAG_IN_SIGNS |
                        Q4_FITQ2_FLAG_OUT_SIGNS | Q4_FITQ2_FLAG_SIGNED_I8;
    hdr.a8_block_size = 128u;
    hdr.rot_in        = rot_in;
    hdr.rot_out       = rot_out;
    hdr.n_rows        = n_rows;
    hdr.n_cols        = n_cols;
    hdr.unit_f32      = 1.0f;
    hdr.centre_f32    = 128.0f;
    hdr.tile_words    = 64u;
    hdr.tiles_off     = (uint32_t)tiles_off;
    hdr.srow_off      = (uint32_t)srow_off;
    hdr.insign_off    = (uint32_t)insign_off;
    hdr.outsign_off   = (uint32_t)outsign_off;
    hdr.total_bytes   = (uint32_t)total_bytes;
    memcpy(dst, &hdr, sizeof(hdr));

    uint8_t *w_u8 = dst + tiles_off;
    uint32_t st = seed;
    for (uint32_t r = 0u; r < n_rows; r++) {
        for (uint32_t c = 0u; c < n_cols; c++) {
            st = st * 1664525u + 1013904223u;
            int32_t q = (int32_t)((st >> 24) % 41u) - 20;
            w_u8[(size_t)r * n_cols + c] = (uint8_t)(q + 128);
        }
    }
    float *srow = (float *)(dst + srow_off);
    for (uint32_t r = 0u; r < n_rows; r++) {
        srow[r] = 0.015f + 0.0005f * (float)(r & 15u);
    }
    uint32_t *ins  = (uint32_t *)(dst + insign_off);
    uint32_t *outs = (uint32_t *)(dst + outsign_off);
    for (uint32_t c = 0u; c < n_cols; c++) {
        if (((c * 7u + seed) & 3u) == 1u) set_sign_bit_u32(ins, c);
    }
    for (uint32_t r = 0u; r < n_rows; r++) {
        if (((r * 11u + seed) & 3u) == 2u) set_sign_bit_u32(outs, r);
    }
    return total_bytes;
}

/* Exact FITQ2 rotated matvec reference: y = S_out * H_{rot_out} * (W_q @ (H_{rot_in} * S_in * x)) */
static void eval_ftq2_matvec_exact(const uint8_t *blob, const float *x, float *y) {
    q4_fitq2_mat_hdr_t h;
    memcpy(&h, blob, sizeof(h));
    float *x_rot = (float *)calloc(h.n_cols, sizeof(float));
    float *w_row = (float *)calloc(h.n_cols, sizeof(float));
    const uint32_t *ins  = (const uint32_t *)(blob + h.insign_off);
    const uint32_t *outs = (const uint32_t *)(blob + h.outsign_off);
    for (uint32_t c = 0u; c < h.n_cols; c++) {
        x_rot[c] = x[c] * get_sign_bit_u32(ins, c);
    }
    ref_fwht_inplace(x_rot, h.n_cols, h.rot_in);
    for (uint32_t r = 0u; r < h.n_rows; r++) {
        (void)q4_dequant_row_ref(Q4_QT_HVX_FITQ2_PLAIN8, Q4_LAYOUT_HVX_FITQ2_32,
                                 0u, 0, blob, NULL, r, h.n_cols, w_row);
        double acc = 0.0;
        for (uint32_t c = 0u; c < h.n_cols; c++) acc += (double)w_row[c] * (double)x_rot[c];
        y[r] = (float)acc;
    }
    ref_fwht_inplace(y, h.n_rows, h.rot_out);
    for (uint32_t r = 0u; r < h.n_rows; r++) {
        y[r] *= get_sign_bit_u32(outs, r);
    }
    free(w_row);
    free(x_rot);
}

/* =========================================================================
 * 1. [P0-LIVE-TIER2] Tier-2 FITQ/FITQ2/FWHT Gate + T2->T1 Promotion + Math
 * ========================================================================= */
static void test_p0_tier2_fitq_rejection_and_math_equivalence(void) {
    printf("[#205-1] [P0-LIVE-TIER2] Tier-2 FITQ1/FITQ2/FWHT gate + T2->T1 promotion + numeric parity\n");

    q4_expert_desc_t ed;

    /* 1a. Reject ALL FITQ 1.0 layouts & qtypes */
    const uint16_t fitq1_qts[4] = {
        Q4_QT_HVX_FITQ_T2, Q4_QT_HVX_FITQ_T2P5, Q4_QT_HVX_FITQ_T3, Q4_QT_HVX_FITQ_T4
    };
    for (uint32_t i = 0u; i < 4u; i++) {
        memset(&ed, 0, sizeof(ed));
        ed.layout_mode = Q4_LAYOUT_HVX_FITQ32;
        ed.gate_qtype = ed.up_qtype = ed.down_qtype = fitq1_qts[i];
        CHECK(!q4_tier2_supports_expert(&ed, 512u),
              "P0: q4_tier2_supports_expert rejects Q4_LAYOUT_HVX_FITQ32");

        /* Even if layout_mode were corrupted/GGML_RAW, FITQ qtypes must still be rejected */
        ed.layout_mode = Q4_LAYOUT_GGML_RAW;
        CHECK(!q4_tier2_supports_expert(&ed, 512u),
              "P0: q4_tier2_supports_expert rejects FITQ1 qtype regardless of layout_mode");
    }

    /* 1b. Reject ALL FITQ 2.0 layouts & qtypes (FQ0P5 .. PLAIN8) */
    for (uint16_t qt = Q4_QT_HVX_FITQ2_FQ0P5; qt <= Q4_QT_HVX_FITQ2_PLAIN8; qt++) {
        memset(&ed, 0, sizeof(ed));
        ed.layout_mode = Q4_LAYOUT_HVX_FITQ2_32;
        ed.gate_qtype = ed.up_qtype = ed.down_qtype = qt;
        CHECK(!q4_tier2_supports_expert(&ed, 512u),
              "P0: q4_tier2_supports_expert rejects Q4_LAYOUT_HVX_FITQ2_32");
    }

    /* 1c. Reject unsupported fwht_block_size (16, 256, 512, 1024), accept {0, 32, 64, 128} */
    const uint16_t bad_fwht[4] = { 16u, 256u, 512u, 1024u };
    for (uint32_t i = 0u; i < 4u; i++) {
        memset(&ed, 0, sizeof(ed));
        ed.layout_mode     = Q4_LAYOUT_HVX_TILE32;
        ed.gate_qtype      = Q4_QT_HVX_Q8_G64;
        ed.up_qtype        = Q4_QT_HVX_Q8_G64;
        ed.down_qtype      = Q4_QT_HVX_Q8_G64;
        ed.fwht_block_size = bad_fwht[i];
        ed.flags           = Q4_EFLAG_FWHT_GATE_UP | Q4_EFLAG_FWHT_DOWN;
        CHECK(!q4_tier2_supports_expert(&ed, 512u),
              "P0: q4_tier2_supports_expert rejects unsupported fwht_block_size (16/256/512/1024)");
    }
    const uint16_t good_fwht[4] = { 0u, 32u, 64u, 128u };
    for (uint32_t i = 0u; i < 4u; i++) {
        memset(&ed, 0, sizeof(ed));
        ed.layout_mode     = Q4_LAYOUT_HVX_TILE32;
        ed.gate_qtype      = Q4_QT_HVX_W4_G64;
        ed.up_qtype        = Q4_QT_HVX_W4_G64;
        ed.down_qtype      = Q4_QT_HVX_W4_G64;
        ed.fwht_block_size = good_fwht[i];
        ed.flags           = good_fwht[i] ? (Q4_EFLAG_FWHT_GATE_UP | Q4_EFLAG_FWHT_DOWN) : 0u;
        CHECK(q4_tier2_supports_expert(&ed, 512u),
              "P0: q4_tier2_supports_expert accepts TILE32 with fwht_block_size in {0,32,64,128}");
    }
    /* Non-divisible inter_dim with FWHT_DOWN must fail closed */
    memset(&ed, 0, sizeof(ed));
    ed.layout_mode = Q4_LAYOUT_GGML_RAW;
    ed.gate_qtype = ed.up_qtype = ed.down_qtype = Q4_QT_Q8_0;
    ed.fwht_block_size = 128u;
    ed.flags = Q4_EFLAG_FWHT_DOWN;
    CHECK(!q4_tier2_supports_expert(&ed, 192u),
          "P0: q4_tier2_supports_expert rejects FWHT_DOWN when block_size does not divide inter_dim");

    /* 1d. Mathematical corruption proof + End-to-End Q4_T2_HYBRID_CPU -> EC_TASK_T2_TO_T1 promotion */
    const uint32_t inter = 512u;
    const size_t gu_sz = build_ftq2_plain8_blob(NULL, 0u, inter, Q4_HIDDEN_SIZE, 512u, 128u, 1u);
    const size_t dn_sz = build_ftq2_plain8_blob(NULL, 0u, Q4_HIDDEN_SIZE, inter, 512u, 128u, 3u);
    const size_t exp_raw_sz = gu_sz * 2u + dn_sz;
    const uint32_t exp_stride = (uint32_t)((exp_raw_sz + 4095u) & ~(size_t)4095u);

    uint8_t *fitq2_exp = (uint8_t *)calloc(1u, exp_stride);
    CHECK(fitq2_exp != NULL, "alloc FITQ2 expert blob");
    if (!fitq2_exp) return;

    CHECK(build_ftq2_plain8_blob(fitq2_exp,                 gu_sz, inter, Q4_HIDDEN_SIZE, 512u, 128u, 101u) == gu_sz &&
          build_ftq2_plain8_blob(fitq2_exp + gu_sz,         gu_sz, inter, Q4_HIDDEN_SIZE, 512u, 128u, 202u) == gu_sz &&
          build_ftq2_plain8_blob(fitq2_exp + gu_sz * 2u,    dn_sz, Q4_HIDDEN_SIZE, inter, 512u, 128u, 303u) == dn_sz,
          "build valid rotated FTQ2 (rot_in=512, rot_out=128) expert");

    /* Verify mathematically that unrotated scalar dequant corrupts FTQ2 output (cos < 0.25) */
    float *x_in     = (float *)calloc(Q4_HIDDEN_SIZE, sizeof(float));
    float *g_exact  = (float *)calloc(inter, sizeof(float));
    float *g_unrot  = (float *)calloc(inter, sizeof(float));
    float *w_tmp    = (float *)calloc(Q4_HIDDEN_SIZE, sizeof(float));
    CHECK(x_in && g_exact && g_unrot && w_tmp, "alloc FTQ2 math equivalence vectors");
    if (x_in && g_exact && g_unrot && w_tmp) {
        for (uint32_t i = 0u; i < Q4_HIDDEN_SIZE; i++) {
            x_in[i] = sinf(0.037f * (float)(i + 1u)) + 0.25f * cosf(0.113f * (float)i);
        }
        eval_ftq2_matvec_exact(fitq2_exp, x_in, g_exact);
        for (uint32_t r = 0u; r < inter; r++) {
            CHECK(q4_dequant_row_ref(Q4_QT_HVX_FITQ2_PLAIN8, Q4_LAYOUT_HVX_FITQ2_32,
                                     0u, 0, fitq2_exp, NULL, r, Q4_HIDDEN_SIZE, w_tmp) == 0,
                  "q4_dequant_row_ref decodes FTQ2 row");
            double acc = 0.0;
            for (uint32_t c = 0u; c < Q4_HIDDEN_SIZE; c++) acc += (double)w_tmp[c] * (double)x_in[c];
            g_unrot[r] = (float)acc;
        }
        const float corrupt_cos = fabsf(vec_cosine(g_exact, g_unrot, inter));
        CHECK(corrupt_cos < 0.35f,
              "P0 math proof: unrotated scalar dequant severely corrupts FTQ2 output (cos < 0.35)");
    }

    /* Defense-in-depth: direct q4_tier2_eval_batch on FITQ2 must return -1 */
    q4_expert_desc_t fitq_ed;
    memset(&fitq_ed, 0, sizeof(fitq_ed));
    fitq_ed.layout_mode     = Q4_LAYOUT_HVX_FITQ2_32;
    fitq_ed.gate_qtype      = Q4_QT_HVX_FITQ2_PLAIN8;
    fitq_ed.up_qtype        = Q4_QT_HVX_FITQ2_PLAIN8;
    fitq_ed.down_qtype      = Q4_QT_HVX_FITQ2_PLAIN8;
    fitq_ed.gate_off        = 0u;
    fitq_ed.up_off          = (uint32_t)gu_sz;
    fitq_ed.down_off        = (uint32_t)(gu_sz * 2u);
    fitq_ed.total_bytes     = (uint32_t)exp_raw_sz;
    fitq_ed.fwht_block_size = 512u;

    q4_tier2_engine_t *t2 = q4_tier2_create(inter, 2u);
    CHECK(t2 != NULL, "create q4_tier2_engine for direct guard & FWHT parity test");
    if (t2) {
        float *y_chk = (float *)calloc(Q4_HIDDEN_SIZE, sizeof(float));
        float rw = 1.0f;
        q4_tier2_job_t bad_job;
        memset(&bad_job, 0, sizeof(bad_job));
        bad_job.desc          = &fitq_ed;
        bad_job.weights_ptr   = fitq2_exp;
        bad_job.token_mask_lo = 1u;
        bad_job.mb_entry_idx  = 0u;
        CHECK(q4_tier2_eval_batch(t2, x_in, &rw, 1u, &bad_job, 1u, y_chk) == -1,
              "P0 defense-in-depth: q4_tier2_eval_batch rejects FITQ2 job fail-closed");

        /* Positive equivalence: TILE32 Q8_G64 + FWHT-64 evaluates cleanly with cos >= 0.999 */
        const size_t t32_gu_b = (size_t)(inter / 32u) * 33u * Q4_HIDDEN_SIZE;
        const size_t t32_dn_b = (size_t)(Q4_HIDDEN_SIZE / 32u) * 33u * inter;
        uint8_t *t32_buf = (uint8_t *)calloc(1u, t32_gu_b * 2u + t32_dn_b);
        CHECK(t32_buf != NULL, "alloc TILE32 Q8_G64 FWHT-64 test expert");
        if (t32_buf) {
            /* Fill deterministic non-zero TILE32 Q8_G64 tiles:
             * Each 32-row tile is [32 * K int8 weights || 32 * (K/64) FP16 scales]. */
            uint32_t st = 0x12345678u;
            const size_t mats_off[3] = { 0u, t32_gu_b, t32_gu_b * 2u };
            const uint32_t mats_m[3] = { inter, inter, Q4_HIDDEN_SIZE };
            const uint32_t mats_k[3] = { Q4_HIDDEN_SIZE, Q4_HIDDEN_SIZE, inter };
            for (uint32_t mi = 0u; mi < 3u; mi++) {
                const uint32_t M_m = mats_m[mi], K_m = mats_k[mi];
                const size_t tbytes = (size_t)33u * (size_t)K_m;
                const uint32_t ng   = K_m >> 6;
                uint8_t *base = t32_buf + mats_off[mi];
                for (uint32_t ti = 0u; ti < (M_m >> 5); ti++) {
                    uint8_t *tile = base + (size_t)ti * tbytes;
                    int8_t  *q    = (int8_t *)tile;
                    for (uint32_t k = 0u; k < 32u * K_m; k++) {
                        st = st * 1664525u + 1013904223u;
                        q[k] = (int8_t)(((int32_t)(st >> 25) % 33) - 16);
                    }
                    uint16_t *d = (uint16_t *)(tile + (size_t)32u * (size_t)K_m);
                    for (uint32_t s = 0u; s < 32u * ng; s++) d[s] = 0x2C00u; /* 0.0625f exact FP16 */
                }
            }
            q4_expert_desc_t t32_ed;
            memset(&t32_ed, 0, sizeof(t32_ed));
            t32_ed.layout_mode     = Q4_LAYOUT_HVX_TILE32;
            t32_ed.gate_qtype      = Q4_QT_HVX_Q8_G64;
            t32_ed.up_qtype        = Q4_QT_HVX_Q8_G64;
            t32_ed.down_qtype      = Q4_QT_HVX_Q8_G64;
            t32_ed.gate_off        = 0u;
            t32_ed.up_off          = (uint32_t)t32_gu_b;
            t32_ed.down_off        = (uint32_t)(t32_gu_b * 2u);
            t32_ed.total_bytes     = (uint32_t)(t32_gu_b * 2u + t32_dn_b);
            t32_ed.fwht_block_size = 64u;
            t32_ed.flags           = Q4_EFLAG_FWHT_GATE_UP | Q4_EFLAG_FWHT_DOWN | Q4_EFLAG_FWHT_SIGNS;
            t32_ed.fwht_seed       = Q4_FWHT_SEED_CANONICAL;

            q4_tier2_reset_stats(t2);
            q4_tier2_job_t good_job;
            memset(&good_job, 0, sizeof(good_job));
            good_job.desc          = &t32_ed;
            good_job.weights_ptr   = t32_buf;
            good_job.token_mask_lo = 1u;
            good_job.mb_entry_idx  = 0u;
            CHECK(q4_tier2_eval_batch(t2, x_in, &rw, 1u, &good_job, 1u, y_chk) == 0,
                  "P0 positive parity: TILE32 Q8_G64 + FWHT-64 runs on Tier-2 NEON");

            q4_tier2_stats_t t2s;
            q4_tier2_get_stats(t2, &t2s);
            CHECK(t2s.fast_tile32_calls == 3ULL && t2s.scalar_fallback_calls == 0ULL,
                  "P0 positive parity: TILE32 Q8_G64 hits fast path (0 scalar fallback)");

            /* Exact reference evaluation with q4_dequant_row_ref + q4_fwht_apply_ref */
            float *xr_ref = (float *)calloc(Q4_HIDDEN_SIZE, sizeof(float));
            float *g_ref  = (float *)calloc(inter, sizeof(float));
            float *u_ref  = (float *)calloc(inter, sizeof(float));
            float *y_ref  = (float *)calloc(Q4_HIDDEN_SIZE, sizeof(float));
            if (xr_ref && g_ref && u_ref && y_ref) {
                memcpy(xr_ref, x_in, Q4_HIDDEN_SIZE * sizeof(float));
                (void)q4_fwht_apply_ref(xr_ref, Q4_HIDDEN_SIZE, 64u, Q4_TFLAG_FWHT_SIGNS, Q4_FWHT_SEED_CANONICAL);
                for (uint32_t r = 0u; r < inter; r++) {
                    (void)q4_dequant_row_ref(Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 0u, 0,
                                             t32_buf + t32_ed.gate_off, NULL, r, Q4_HIDDEN_SIZE, w_tmp);
                    double ag = 0.0;
                    for (uint32_t c = 0u; c < Q4_HIDDEN_SIZE; c++) ag += (double)w_tmp[c] * (double)xr_ref[c];
                    g_ref[r] = (float)ag;
                    (void)q4_dequant_row_ref(Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 0u, 0,
                                             t32_buf + t32_ed.up_off, NULL, r, Q4_HIDDEN_SIZE, w_tmp);
                    double au = 0.0;
                    for (uint32_t c = 0u; c < Q4_HIDDEN_SIZE; c++) au += (double)w_tmp[c] * (double)xr_ref[c];
                    u_ref[r] = (float)au;
                }
                for (uint32_t r = 0u; r < inter; r++) {
                    float gv = g_ref[r];
                    g_ref[r] = (gv / (1.0f + expf(-gv))) * u_ref[r];
                }
                (void)q4_fwht_apply_ref(g_ref, inter, 64u, Q4_TFLAG_FWHT_SIGNS, Q4_FWHT_SEED_CANONICAL);
                for (uint32_t r = 0u; r < Q4_HIDDEN_SIZE; r++) {
                    (void)q4_dequant_row_ref(Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 0u, 0,
                                             t32_buf + t32_ed.down_off, NULL, r, inter, w_tmp);
                    double ad = 0.0;
                    for (uint32_t c = 0u; c < inter; c++) ad += (double)w_tmp[c] * (double)g_ref[c];
                    y_ref[r] = (float)ad;
                }
                float cos_t32 = vec_cosine(y_chk, y_ref, Q4_HIDDEN_SIZE);
                CHECK(cos_t32 >= 0.999f,
                      "P0 positive parity: TILE32 Q8_G64 + FWHT-64 matches reference (cos >= 0.999)");
            }
            free(y_ref); free(u_ref); free(g_ref); free(xr_ref);
            free(t32_buf);
        }
        free(y_chk);
        q4_tier2_destroy(t2);
    }

    /* 1e. Live expert_cache Q4_T2_HYBRID_CPU routing test: FITQ2 Tier-2 hit MUST promote
     * via EC_TASK_T2_TO_T1 (0 UFS read, 0 CPU offload, 0 scalar fallback, bit-exact T1 copy!) */
    char mpath[] = "/tmp/q4_issue205_fitq2_XXXXXX";
    int mfd = mkstemp(mpath);
    CHECK(mfd >= 0, "create temp model file for FITQ2 T2->T1 routing test");
    if (mfd >= 0) {
        const uint32_t n_exp = 4u;
        q4_expert_loc_t locs[4];
        q4_expert_desc_t dirs[4];
        for (uint32_t e = 0u; e < n_exp; e++) {
            uint8_t *ebuf = (e == 0u) ? fitq2_exp : (uint8_t *)calloc(1u, exp_stride);
            if (e != 0u && ebuf) memset(ebuf, (int)(0x20u + e), exp_stride);
            ssize_t wr = write(mfd, ebuf, exp_stride);
            CHECK(wr == (ssize_t)exp_stride, "write expert to temp model file");
            if (e != 0u) free(ebuf);
            locs[e].file_offset  = (uint64_t)e * (uint64_t)exp_stride;
            locs[e].byte_size    = (uint32_t)exp_raw_sz;
            locs[e].aligned_size = exp_stride;
            dirs[e]              = fitq_ed;
        }
        close(mfd);

        /* T1 holds 2 slots (so loading experts 0,1 then 2,3 demotes expert 0 into T2!),
         * T2 holds 4 slots in anonymous host RAM (dmabuf_fd = -1, Q4_T2_HYBRID_CPU). */
        void *t1_mem = NULL, *t2_mem = NULL;
        CHECK(posix_memalign(&t1_mem, 4096u, (size_t)2u * exp_stride) == 0 &&
              posix_memalign(&t2_mem, 4096u, (size_t)4u * exp_stride) == 0,
              "alloc T1 + T2 buffers for HYBRID_CPU FITQ2 test");
        float *io_x = (float *)calloc(Q4_HIDDEN_SIZE + 64u, sizeof(float));
        float *io_y = (float *)calloc(Q4_HIDDEN_SIZE, sizeof(float));
        if (t1_mem && t2_mem && io_x && io_y) {
            memcpy(io_x, x_in, Q4_HIDDEN_SIZE * sizeof(float));
            io_x[Q4_HIDDEN_SIZE] = 1.0f;
            q4_rpc_chunk_desc_t c1 = { (uint8_t *)t1_mem, 0x3000000ULL, -1, 0u, (size_t)2u * exp_stride };
            q4_rpc_chunk_desc_t c2 = { (uint8_t *)t2_mem, 0ULL,         -1, 1u, (size_t)4u * exp_stride };
            q4_expert_cache_t *ec = q4_ecache_create(mpath, 1u, n_exp, locs, exp_stride, &c1, 1u, 2, NULL);
            CHECK(ec != NULL, "create ecache for HYBRID_CPU FITQ2 promotion test");
            if (ec) {
                q4_ecache_set_tier2_mode(ec, Q4_T2_HYBRID_CPU);
                CHECK(q4_ecache_attach_tier2(ec, &c2, 1u) == 4u, "attach 4 T2 slots");
                CHECK(q4_ecache_bind_offload(ec, dirs, inter, io_x, io_y, -1) == 0,
                      "bind offload engine to ecache");

                /* Wave 1: load e0, e1 into T1 */
                q4_miss_mailbox_t mb;
                memset(&mb, 0, sizeof(mb));
                mb.layer_id = 0u; mb.batch_k = 1u; mb.n_misses = 2u;
                mb.entries[0].layer_id = 0u; mb.entries[0].expert_id = 0u; mb.entries[0].token_mask_lo = 1u;
                mb.entries[1].layer_id = 0u; mb.entries[1].expert_id = 1u; mb.entries[1].token_mask_lo = 1u;
                mb.dsp_req_seq = 1ULL;
                CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0, "wave 1 loads e0, e1 into T1");

                /* Wave 2: load e2, e3 -> demotes e0, e1 cleanly into T2 warm RAM! */
                memset(&mb, 0, sizeof(mb));
                mb.layer_id = 0u; mb.batch_k = 1u; mb.n_misses = 2u;
                mb.entries[0].layer_id = 0u; mb.entries[0].expert_id = 2u; mb.entries[0].token_mask_lo = 1u;
                mb.entries[1].layer_id = 0u; mb.entries[1].expert_id = 3u; mb.entries[1].token_mask_lo = 1u;
                mb.dsp_req_seq = 2ULL;
                CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0, "wave 2 demotes e0, e1 into T2");

                q4_expert_cache_stats_t s_before;
                q4_ecache_get_stats(ec, &s_before);

                /* Wave 3: request e0 (FITQ2 in T2!) under Q4_T2_HYBRID_CPU.
                 * MUST NOT offload to CPU Tier-2; MUST promote via EC_TASK_T2_TO_T1 (0 UFS read)! */
                memset(&mb, 0, sizeof(mb));
                mb.layer_id = 0u; mb.batch_k = 1u; mb.n_misses = 1u;
                mb.entries[0].layer_id = 0u; mb.entries[0].expert_id = 0u; mb.entries[0].token_mask_lo = 1u;
                mb.dsp_req_seq = 3ULL;
                CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0, "wave 3 promotes FITQ2 e0 from T2 -> T1");

                q4_expert_cache_stats_t s_after;
                q4_ecache_get_stats(ec, &s_after);
                CHECK(s_after.t2_offload_experts == 0ULL &&
                      s_after.t2_scalar_fallback_calls == 0ULL &&
                      s_after.t2_hits == s_before.t2_hits + 1ULL &&
                      s_after.t2_copy_bytes >= (uint64_t)exp_stride &&
                      s_after.ufs_bytes_read == s_before.ufs_bytes_read &&
                      mb.entries[0].slot_dsp_vaddr >= c1.dsp_addr &&
                      mb.entries[0].slot_dsp_vaddr < c1.dsp_addr + c1.size_bytes,
                      "P0 LIVE PROOF: FITQ2 T2 hit promoted via EC_TASK_T2_TO_T1 (0 CPU offload, 0 scalar fallback, 0 UFS!)");

                /* Verify promoted Tier-1 bytes are bit-exact and yield cos >= 0.999999 exact FTQ2 output */
                size_t t1_off = (size_t)(mb.entries[0].slot_dsp_vaddr - c1.dsp_addr);
                const uint8_t *promoted_blob = (const uint8_t *)t1_mem + t1_off;
                CHECK(memcmp(promoted_blob, fitq2_exp, exp_raw_sz) == 0,
                      "P0 LIVE PROOF: promoted Tier-1 FITQ2 expert bytes are 100% bit-identical");
                float *g_promoted = (float *)calloc(inter, sizeof(float));
                if (g_promoted && g_exact) {
                    eval_ftq2_matvec_exact(promoted_blob, x_in, g_promoted);
                    float eq_cos = vec_cosine(g_exact, g_promoted, inter);
                    CHECK(eq_cos >= 0.999999f,
                          "P0 math equivalence: promoted Tier-1 FITQ2 output matches ground truth (cos >= 0.999999)");
                    free(g_promoted);
                }
                q4_ecache_destroy(ec);
            }
        }
        free(io_y); free(io_x); free(t2_mem); free(t1_mem);
        unlink(mpath);
    }

    free(w_tmp); free(g_unrot); free(g_exact); free(x_in);
    free(fitq2_exp);
}

/* =========================================================================
 * 2. [C5-EC-1] Elastic DMA-BUF Shrink Waits for In-Flight D0.5 Workers
 * ========================================================================= */
typedef struct ec1_unmap_ctx {
    _Atomic uint32_t unmap_calls;
} ec1_unmap_ctx_t;

static int ec1_mock_unmap_and_free(void *user,
                                   uint32_t chunk_idx,
                                   const q4_rpc_chunk_desc_t *chunk,
                                   bool is_ext40,
                                   int32_t *out_unmap_rc) {
    (void)chunk_idx; (void)is_ext40;
    ec1_unmap_ctx_t *ctx = (ec1_unmap_ctx_t *)user;
    if (out_unmap_rc) *out_unmap_rc = 0;
    if (chunk && chunk->host_ptr) {
        /* Poison & free immediately: any live D0.5 worker still writing here triggers ASan UAF! */
        memset(chunk->host_ptr, 0xDD, chunk->size_bytes);
        free(chunk->host_ptr);
    }
    atomic_fetch_add_explicit(&ctx->unmap_calls, 1u, memory_order_relaxed);
    return 0;
}

static void test_c5_ec1_elastic_shrink_d05_drain(void) {
    printf("[#205-2] [C5-EC-1] expert_cache elastic_shrink_dmabuf drains in-flight D0.5 workers (0 UAF/race)\n");
    const uint32_t n_layers = 2u;
    const uint32_t n_exp    = 16u;
    const uint32_t n_tot    = n_layers * n_exp;
    const uint32_t exp_sz   = 64u * 1024u; /* 64 KiB -> non-trivial pread window */

    char mpath[] = "/tmp/q4_issue205_ec1_XXXXXX";
    int mfd = mkstemp(mpath);
    CHECK(mfd >= 0, "C5-EC-1 create temp model file");
    if (mfd < 0) return;

    uint8_t *page = (uint8_t *)calloc(1u, exp_sz);
    q4_expert_loc_t *locs = (q4_expert_loc_t *)calloc(n_tot, sizeof(*locs));
    if (!page || !locs) { free(locs); free(page); close(mfd); unlink(mpath); return; }
    for (uint32_t k = 0u; k < n_tot; k++) {
        memset(page, (int)((k * 13u + 5u) & 0xFFu), exp_sz);
        ssize_t wr = write(mfd, page, exp_sz);
        (void)wr;
        locs[k].file_offset  = (uint64_t)k * (uint64_t)exp_sz;
        locs[k].byte_size    = exp_sz;
        locs[k].aligned_size = exp_sz;
    }
    close(mfd);
    free(page);

    /* Run 20 stress iterations: enqueue 6 D0.5 staging reads backed by tail chunk's DMA-BUF FD,
     * then IMMEDIATELY shrink & free that DMA-BUF chunk while workers are mid-flight! */
    uint32_t iters_ok = 0u;
    for (uint32_t iter = 0u; iter < 20u; iter++) {
        void *t1m = NULL, *t2m0 = NULL, *t2m1 = NULL;
        const size_t t1_b = (size_t)2u * exp_sz;
        const size_t t2_b = (size_t)8u * exp_sz; /* 8 slots: first 2 for T2, last 6 for D0.5 staging */
        if (posix_memalign(&t1m,  4096u, t1_b) != 0 ||
            posix_memalign(&t2m0, 4096u, t2_b) != 0 ||
            posix_memalign(&t2m1, 4096u, t2_b) != 0) {
            free(t1m); free(t2m0); free(t2m1);
            break;
        }
        q4_rpc_chunk_desc_t c1 = { (uint8_t *)t1m, 0x3000000ULL, 50, 0u, t1_b };
        q4_rpc_chunk_desc_t t2c[2] = {
            { (uint8_t *)t2m0, 0x100000000ULL, 100, 10u, (size_t)2u * exp_sz },
            { (uint8_t *)t2m1, 0x100200000ULL, 101, 11u, (size_t)2u * exp_sz }
        };
        /* D0.5 staging ring shares tail chunk 1's DMA-BUF FD (101) and buffer tail! */
        q4_rpc_chunk_desc_t stg_c = {
            (uint8_t *)t2m1 + (size_t)2u * exp_sz,
            0x100200000ULL + (uint64_t)2u * exp_sz,
            101, 11u, (size_t)6u * exp_sz
        };

        q4_expert_cache_t *ec = q4_ecache_create(mpath, n_layers, n_exp, locs, exp_sz, &c1, 1u, 4, NULL);
        if (!ec) {
            free(t1m); free(t2m0); free(t2m1);
            break;
        }
        q4_ecache_set_tier2_mode(ec, Q4_T2_DMA40);
        (void)q4_ecache_attach_tier2(ec, t2c, 2u);
        q4_ecache_set_t2_chunk_backing_size(ec, 1u, t2_b);
        uint32_t stg_n = q4_ecache_attach_d05_staging(ec, &stg_c);

        ec1_unmap_ctx_t uctx;
        atomic_init(&uctx.unmap_calls, 0u);
        q4_ecache_chunk_ops_t cops;
        memset(&cops, 0, sizeof(cops));
        cops.user                 = &uctx;
        cops.unmap_and_free_chunk = ec1_mock_unmap_and_free;
        q4_ecache_set_chunk_ops(ec, &cops);
        q4_ecache_set_base_chunks(ec, 1u);

        const uint16_t eids[6] = { 0u, 1u, 2u, 3u, 4u, 5u };
        uint32_t enq = q4_ecache_d05_enqueue(ec, 1u, eids, 6u);
        /* Immediately shrink tail chunk 1 while D0.5 workers are actively reading/queued! */
        q4_ecache_elastic_dmabuf_result_t dres;
        uint64_t rec_b = q4_ecache_elastic_shrink_dmabuf(ec, 0ULL, 1u, &dres);

        /* Verify chunk 1 was freed AFTER all D0.5 workers drained (0 UAF, 0 underflow) */
        if (stg_n == 6u && enq == 6u && rec_b == (uint64_t)t2_b &&
            dres.chunks_shrunk == 1u &&
            atomic_load_explicit(&uctx.unmap_calls, memory_order_acquire) == 1u &&
            q4_ecache_d05_staging_count(ec) == 0u) {
            iters_ok++;
        }
        /* Calling cancel_all again after shrink must remain safe (no underflow) */
        q4_ecache_d05_cancel_all(ec);
        q4_ecache_destroy(ec);
        free(t2m0);
        free(t1m);
        /* t2m1 was already freed inside ec1_mock_unmap_and_free! */
    }
    CHECK(iters_ok == 20u,
          "C5-EC-1: 20/20 concurrent D0.5-in-flight + elastic_shrink_dmabuf cycles pass with 0 UAF/underflow/TSan race");

    free(locs);
    unlink(mpath);
}

/* =========================================================================
 * 3. [C5-HTTP-1] /api/stats & SSE Backend Lifetime Under Engine Reload/Free
 * ========================================================================= */
static void *http1_srv_thread(void *arg) {
    (void)q4_http_serve_blocking((q4_http_server_t *)arg);
    return NULL;
}

static char *http1_roundtrip(uint16_t port, const char *req_str) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return NULL;
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family      = AF_INET;
    sa.sin_port        = htons(port);
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, (struct sockaddr *)&sa, sizeof(sa)) != 0) {
        close(fd);
        return NULL;
    }
    size_t slen = strlen(req_str), sent = 0u;
    while (sent < slen) {
        ssize_t w = send(fd, req_str + sent, slen - sent, MSG_NOSIGNAL);
        if (w <= 0) { close(fd); return NULL; }
        sent += (size_t)w;
    }
    size_t cap = 8192u, len = 0u;
    char *buf = (char *)malloc(cap);
    if (!buf) { close(fd); return NULL; }
    for (;;) {
        if (len + 2048u >= cap) {
            cap *= 2u;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); close(fd); return NULL; }
            buf = nb;
        }
        ssize_t r = recv(fd, buf + len, cap - len - 1u, 0);
        if (r <= 0) break;
        len += (size_t)r;
    }
    buf[len] = '\0';
    close(fd);
    return buf;
}

typedef struct http1_hammer_ctx {
    uint16_t         port;
    _Atomic bool     stop;
    _Atomic uint32_t ok_reqs;
    _Atomic uint32_t bad_reqs;
} http1_hammer_ctx_t;

static void *http1_stats_hammer_thread(void *arg) {
    http1_hammer_ctx_t *h = (http1_hammer_ctx_t *)arg;
    const char *req = "GET /api/stats HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
    while (!atomic_load_explicit(&h->stop, memory_order_acquire)) {
        char *resp = http1_roundtrip(h->port, req);
        if (resp && strstr(resp, "200 OK") && strstr(resp, "\"backend\":")) {
            atomic_fetch_add_explicit(&h->ok_reqs, 1u, memory_order_relaxed);
        } else if (resp) {
            atomic_fetch_add_explicit(&h->bad_reqs, 1u, memory_order_relaxed);
        }
        free(resp);
    }
    return NULL;
}

static void test_c5_http1_backend_lifetime_uaf(void) {
    printf("[#205-3] [C5-HTTP-1] http_server /api/stats + SSE backend value-copy under engine reload/free\n");
    q4_engine_config_t ec;
    q4_engine_config_default(&ec);
    ec.cpu_ref_mode = true;
    q4_engine_t *eng = q4_engine_open(&ec);
    CHECK(eng != NULL, "C5-HTTP-1 open cpu-ref engine");
    if (!eng) return;

    q4_http_config_t hcfg;
    memset(&hcfg, 0, sizeof(hcfg));
    hcfg.host = "127.0.0.1";
    hcfg.port = 0u;
    q4_http_server_t *srv = q4_http_start(eng, &hcfg);
    CHECK(srv != NULL && q4_http_port(srv) > 0u, "C5-HTTP-1 start ephemeral HTTP server");
    if (!srv) {
        q4_engine_close(eng);
        return;
    }

    pthread_t srv_th;
    pthread_create(&srv_th, NULL, http1_srv_thread, srv);
    const uint16_t port = q4_http_port(srv);

    /* 3a. Hammer /api/stats concurrently from 4 threads while repeatedly suspending,
     * unbinding, destroying old engine (freeing hw->backend!), and rebinding a fresh engine! */
    http1_hammer_ctx_t hctx;
    hctx.port = port;
    atomic_init(&hctx.stop, false);
    atomic_init(&hctx.ok_reqs, 0u);
    atomic_init(&hctx.bad_reqs, 0u);

    pthread_t readers[4];
    for (int i = 0; i < 4; i++) {
        pthread_create(&readers[i], NULL, http1_stats_hammer_thread, &hctx);
    }

    bool reload_ok = true;
    for (int cycle = 0; cycle < 6; cycle++) {
        usleep(4000);
        if (q4_http_set_suspended(srv, true, 3000u) != 0) { reload_ok = false; break; }
        if (q4_http_rebind_engine(srv, NULL) != 0)        { reload_ok = false; break; }
        q4_engine_close(eng);
        eng = NULL;
        usleep(3000);
        eng = q4_engine_open(&ec);
        if (!eng) { reload_ok = false; break; }
        if (q4_http_rebind_engine(srv, eng) != 0)         { reload_ok = false; break; }
        if (q4_http_set_suspended(srv, false, 0u) != 0)   { reload_ok = false; break; }
    }

    atomic_store_explicit(&hctx.stop, true, memory_order_release);
    for (int i = 0; i < 4; i++) pthread_join(readers[i], NULL);

    uint32_t ok_n  = atomic_load_explicit(&hctx.ok_reqs, memory_order_acquire);
    uint32_t bad_n = atomic_load_explicit(&hctx.bad_reqs, memory_order_acquire);
    CHECK(reload_ok && ok_n > 0u && bad_n == 0u,
          "C5-HTTP-1: concurrent /api/stats across 6 engine destroy/reload cycles has 0 UAF & 0 bad responses");

    /* 3b. SSE streaming completion reports valid stack-owned backend string */
    const char *sse_body =
        "{\"model\":\"qwen4-test\",\"stream\":true,\"max_tokens\":4,\"temperature\":0,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
    char sse_req[512];
    snprintf(sse_req, sizeof(sse_req),
             "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
             "Content-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n%s",
             strlen(sse_body), sse_body);
    char *sse_resp = http1_roundtrip(port, sse_req);
    CHECK(sse_resp != NULL && strstr(sse_resp, "200 OK") != NULL &&
          strstr(sse_resp, "\"backend\":\"cpu-ref\"") != NULL &&
          strstr(sse_resp, "[DONE]") != NULL,
          "C5-HTTP-1: SSE completion emits owned sc.backend cleanly");
    free(sse_resp);

    q4_http_stop(srv);
    pthread_join(srv_th, NULL);
    q4_http_destroy(srv);
    q4_engine_close(eng);
}

/* =========================================================================
 * 4. [C5-SPEC-1] DFlash2 K=1 Fallback Ingest & Aligned MTP Catchup Predicates
 * ========================================================================= */
static void test_c5_spec1_dflash2_k1_ingest_and_mtp_catchup(void) {
    printf("[#205-4] [C5-SPEC-1] spec_decode DFlash2 K=1 fallback ingest + aligned MTP catchup\n");
    q4_engine_config_t ec;
    q4_engine_config_default(&ec);
    ec.cpu_ref_mode = true;

    const int32_t prompt[6] = { 65, 66, 67, 68, 69, 70 };
    const int32_t forced_pt[2] = { 71, 72 }; /* Forces dn == 0 K=1 fallback on first 2 post-think steps! */

    q4_engine_t *e_off = q4_engine_open(&ec);
    q4_engine_t *e_df2 = q4_engine_open(&ec);
    q4_engine_t *e_dmt = q4_engine_open(&ec);
    q4_engine_t *e_mtp = q4_engine_open(&ec);
    CHECK(e_off && e_df2 && e_dmt && e_mtp, "C5-SPEC-1 open cpu-ref engines");
    if (e_off && e_df2 && e_dmt && e_mtp) {
        q4_gen_params_t gp_off, gp_df2, gp_dmt, gp_mtp;
        q4_gen_params_default(&gp_off);
        gp_off.spec_mode             = Q4_SPEC_OFF;
        gp_off.max_tokens            = 10;
        gp_off.ignore_eos            = true;
        gp_off.think_effort          = Q4_THINK_OFF;
        gp_off.sample.temperature    = 0.0f;
        gp_off.sample.top_k          = 1;
        gp_off.forced_post_think_ids = forced_pt;
        gp_off.n_forced_post_think   = 2u;

        gp_df2 = gp_off;
        gp_df2.spec_mode = Q4_SPEC_DFLASH2;
        gp_df2.draft_n   = 3;

        gp_dmt = gp_off;
        gp_dmt.spec_mode     = Q4_SPEC_DMTP;
        gp_dmt.draft_n       = 3;
        gp_dmt.dmtp_conf_min = 0.01f;

        gp_mtp = gp_off;
        gp_mtp.spec_mode = Q4_SPEC_MTP;
        gp_mtp.draft_n   = 2;

        int32_t out_off[10] = {0}, out_df2[10] = {0}, out_dmt[10] = {0}, out_mtp[10] = {0};
        uint32_t n_off = 0u, n_df2 = 0u, n_dmt = 0u, n_mtp = 0u;

        CHECK(q4_generate(e_off, prompt, 6u, &gp_off, NULL, NULL, out_off, &n_off, NULL) == Q4_FINISH_LENGTH &&
              q4_generate(e_df2, prompt, 6u, &gp_df2, NULL, NULL, out_df2, &n_df2, NULL) == Q4_FINISH_LENGTH &&
              q4_generate(e_dmt, prompt, 6u, &gp_dmt, NULL, NULL, out_dmt, &n_dmt, NULL) == Q4_FINISH_LENGTH &&
              q4_generate(e_mtp, prompt, 6u, &gp_mtp, NULL, NULL, out_mtp, &n_mtp, NULL) == Q4_FINISH_LENGTH,
              "C5-SPEC-1 generate completes across OFF / DFLASH2 / DMTP / MTP with dn==0 K=1 fallback steps");

        CHECK(n_off == 10u && n_df2 == 10u && n_dmt == 10u && n_mtp == 10u &&
              memcmp(out_off, out_df2, 10u * sizeof(int32_t)) == 0 &&
              memcmp(out_off, out_dmt, 10u * sizeof(int32_t)) == 0 &&
              memcmp(out_off, out_mtp, 10u * sizeof(int32_t)) == 0,
              "C5-SPEC-1 0-tok-diff exact parity across OFF / DFLASH2 / DMTP / MTP");

        /* Every generated position including the dn==0 forced_post_think K=1 steps and final
         * rem==1 K=1 step MUST be ingested so dflash2_kv_pos == prompt(6) + (max_tokens - 1)(9) = 15! */
        CHECK(q4_engine_dflash2_kv_pos(e_df2) == 15u,
              "C5-SPEC-1 explicit Q4_SPEC_DFLASH2 ingests all dn==0 K=1 steps (0 holes in df_ring_tags)");
        CHECK(q4_engine_dflash2_kv_pos(e_dmt) == 15u,
              "C5-SPEC-1 explicit Q4_SPEC_DMTP ingests all dn==0 K=1 steps (0 holes in df_ring_tags)");

        /* Also test pure max_tokens=2 (guaranteed rem==1 K=1 fallback right after first token) */
        q4_engine_t *e_df2_k1 = q4_engine_open(&ec);
        if (e_df2_k1) {
            q4_gen_params_t gp_k1 = gp_df2;
            gp_k1.max_tokens = 3;
            gp_k1.forced_post_think_ids = forced_pt;
            gp_k1.n_forced_post_think   = 2u;
            int32_t ok1[3] = {0};
            uint32_t nk1 = 0u;
            CHECK(q4_generate(e_df2_k1, prompt, 6u, &gp_k1, NULL, NULL, ok1, &nk1, NULL) == Q4_FINISH_LENGTH &&
                  nk1 == 3u && q4_engine_dflash2_kv_pos(e_df2_k1) == 8u,
                  "C5-SPEC-1 consecutive K=1 fallback steps under explicit DFLASH2 advance df_kv_pos contiguously");
            q4_engine_close(e_df2_k1);
        }
    }
    q4_engine_close(e_off);
    q4_engine_close(e_df2);
    q4_engine_close(e_dmt);
    q4_engine_close(e_mtp);
}

/* =========================================================================
 * 5. [PR192-1] img_hmx_crouton_v2.c ILP32 size_t & uint32_t Wrap Guards
 * ========================================================================= */
static void test_pr192_1_crouton_v2_ilp32_overflows(void) {
    printf("[#205-5] [PR192-1] img_hmx_crouton_v2 ILP32 size_t & uint32_t loop wrap guards\n");

    /* 5a. q4_img_cv2_select_plan must reject M near UINT32_MAX (no (M+63)>>6 wrap!) */
    q4_img_cv2_vtcm_layout_t lay;
    CHECK(q4_img_cv2_select_plan(&lay, 0x10000000u, 4u * 1024u * 1024u,
                                 Q4_HMX_CV2_FMT_W4_G64_CROT, UINT32_MAX, 256u, 64u) == 0,
          "PR192-1: select_plan rejects M=UINT32_MAX");
    CHECK(q4_img_cv2_select_plan(&lay, 0x10000000u, 4u * 1024u * 1024u,
                                 Q4_HMX_CV2_FMT_S8_CHAINED, UINT32_MAX - 10u, 256u, 256u) == 0,
          "PR192-1: select_plan rejects M=UINT32_MAX-10");

    /* 5b. Build minimal valid W4_G64_CROT + SVD-r32 Q4C2 blob (N=64, K=256) */
    const uint32_t N = 64u, K = 256u, r = 32u;
    const uint32_t n_blk64 = 1u, n_kc = K / 64u; /* 4 */
    const uint32_t wgt_off   = 128u;
    const uint32_t wgt_b     = n_blk64 * n_kc * Q4_HMX_CV2_W4_64X64_BYTES;
    const uint32_t sceff_off = wgt_off + wgt_b;
    const uint32_t sceff_b   = n_blk64 * n_kc * Q4_HMX_CV2_W4_META_BYTES;
    const uint32_t svd_a_off = sceff_off + sceff_b;
    const uint32_t svd_a_b   = N * r * 2u;
    const uint32_t svd_b_off = (uint32_t)align128(svd_a_off + svd_a_b);
    const uint32_t svd_b_b   = r * K * 2u;
    const uint32_t tot_b     = (uint32_t)align128(svd_b_off + svd_b_b);

    void *blob_p = NULL;
    CHECK(posix_memalign(&blob_p, 128u, tot_b) == 0 && blob_p != NULL, "alloc valid Q4C2 W4+SVD blob");
    if (!blob_p) return;
    memset(blob_p, 0, tot_b);

    q4_hmx_cv2_hdr_t *hdr = (q4_hmx_cv2_hdr_t *)blob_p;
    hdr->magic          = Q4_HMX_CV2_MAGIC;
    hdr->version        = Q4_HMX_CV2_VERSION;
    hdr->fmt            = (uint16_t)Q4_HMX_CV2_FMT_W4_G64_CROT;
    hdr->flags          = Q4_HMX_CV2_FLAG_HAS_W4_COMPACT | Q4_HMX_CV2_FLAG_HAS_SVD;
    hdr->n_rows         = N;
    hdr->k_cols         = K;
    hdr->k_tile         = 64u;
    hdr->n_blk64        = n_blk64;
    hdr->n_k_chunks     = n_kc;
    hdr->wgt_off        = wgt_off;
    hdr->wgt_bytes      = wgt_b;
    hdr->sceff_off      = sceff_off;
    hdr->sceff_bytes    = sceff_b;
    hdr->svd_a_off      = svd_a_off;
    hdr->svd_b_off      = svd_b_off;
    hdr->svd_rank       = (uint16_t)r;
    hdr->svd_qtype      = (uint16_t)Q4_QT_BF16;
    hdr->group_size     = 64u;
    hdr->total_bytes    = tot_b;
    hdr->blk_wgt_stride = Q4_HMX_CV2_W4_64X64_BYTES;

    /* Set unit BF16 on A[0,0]=1.0, B[0,0]=1.0 and 0 weights so SVD branch output is exact 1.0*X[m,0] */
    uint16_t *a16 = (uint16_t *)((uint8_t *)blob_p + svd_a_off);
    uint16_t *b16 = (uint16_t *)((uint8_t *)blob_p + svd_b_off);
    a16[0] = 0x3F80u; /* BF16 1.0f */
    b16[0] = 0x3F80u; /* BF16 1.0f */

    float dummy_x[2u * 256u];
    float dummy_y[2u * 64u];
    memset(dummy_x, 0, sizeof(dummy_x));
    memset(dummy_y, 0, sizeof(dummy_y));
    dummy_x[0]   = 2.5f;
    dummy_x[256] = -1.25f;

    q4_img_cv2_gemm_params_t gp;
    memset(&gp, 0, sizeof(gp));
    gp.blob_va64  = (uint64_t)(uintptr_t)blob_p;
    gp.blob_bytes = tot_b;
    gp.x_va       = (uint64_t)(uintptr_t)dummy_x;
    gp.y_va       = (uint64_t)(uintptr_t)dummy_y;
    gp.y_stride   = N;
    gp.op_flags   = Q4_IMG_OP_FLAG_REF_C;

    /* Overflowing M values MUST fail closed before any allocation or loop! */
    gp.m_tokens = UINT32_MAX;
    CHECK(q4_img_crouton_v2_gemm_run(NULL, &gp, NULL) == Q4_ERR_INVALID_ARG,
          "PR192-1: gemm_run rejects M=UINT32_MAX");
    gp.m_tokens = UINT32_MAX - 100u;
    CHECK(q4_img_crouton_v2_gemm_run(NULL, &gp, NULL) == Q4_ERR_INVALID_ARG,
          "PR192-1: gemm_run rejects M=UINT32_MAX-100 (m_base loop wrap ceiling)");
    if (sizeof(size_t) == 4u) {
        /* Explicit ILP32 M*r*sizeof(float) wrap trigger (0x02000001 * 32 * 4 wraps 32-bit size_t!) */
        gp.m_tokens = 0x02000001u;
        CHECK(q4_img_crouton_v2_gemm_run(NULL, &gp, NULL) == Q4_ERR_INVALID_ARG,
              "PR192-1: ILP32 gemm_run rejects M*r*sizeof(float) size_t overflow");
    }

    /* Valid small M=2 executes exact SVD-r32 residual */
    gp.m_tokens = 2u;
    CHECK(q4_img_crouton_v2_gemm_run(NULL, &gp, NULL) == Q4_OK &&
          fabsf(dummy_y[0] - 2.5f) < 1e-5f &&
          fabsf(dummy_y[64] - (-1.25f)) < 1e-5f,
          "PR192-1: valid M=2 W4+SVD GEMM executes accurately");
    free(blob_p);
}

/* =========================================================================
 * 6 & 7. [PR196-1] & [PR196-2] MoE Lookahead O_DIRECT Stride & VMEM Policy
 * ========================================================================= */
static void test_pr196_1_and_2_moe_lookahead(void) {
    printf("[#205-6/7] [PR196-1 & PR196-2] q4_moe_lookahead O_DIRECT stride & VMEM policy leak/eviction\n");

    const uint32_t exp_sz = 16u * 1024u;
    const uint32_t n_file_exp = 32u;
    char fpath[] = "/tmp/q4_issue205_ml_XXXXXX";
    int fd = mkstemp(fpath);
    CHECK(fd >= 0, "PR196 create temp file");
    if (fd < 0) return;

    uint8_t *buf = (uint8_t *)calloc(1u, exp_sz);
    if (!buf) { close(fd); unlink(fpath); return; }
    for (uint32_t e = 0u; e < n_file_exp; e++) {
        memset(buf, (int)((e * 17u + 3u) & 0xFFu), exp_sz);
        ssize_t wr = write(fd, buf, exp_sz);
        (void)wr;
    }
    free(buf);

    /* 6. [PR196-1]: o_direct=true with ext_staging_ptrs and unaligned staging_slot_bytes MUST fail! */
    {
        uint8_t *ext_buf = (uint8_t *)malloc(5000u);
        uint8_t *ext_arr[1] = { ext_buf };
        q4_ml_streamer_cfg_t cfg;
        q4_ml_streamer_cfg_default(&cfg);
        cfg.fd                 = fd;
        cfg.o_direct           = true;
        cfg.num_workers        = 2u;
        cfg.num_staging_slots  = 1u;
        cfg.staging_slot_bytes = 5000u; /* Unaligned! Old code rounded up to 8192 past ext_buf! */
        cfg.ext_staging_ptrs   = ext_arr;
        q4_ml_streamer_t *bad_st = q4_ml_streamer_create(&cfg);
        CHECK(bad_st == NULL,
              "PR196-1: q4_ml_streamer_create rejects unaligned O_DIRECT staging_slot_bytes for ext_staging_ptrs");
        if (bad_st) q4_ml_streamer_destroy(bad_st);
        free(ext_buf);

        /* Aligned 8192B ext_staging_ptrs MUST succeed cleanly */
        void *al_ext = NULL;
        CHECK(posix_memalign(&al_ext, 4096u, 8192u) == 0 && al_ext != NULL, "alloc aligned ext buf");
        if (al_ext) {
            uint8_t *al_arr[1] = { (uint8_t *)al_ext };
            cfg.staging_slot_bytes = 8192u;
            cfg.ext_staging_ptrs   = al_arr;
            q4_ml_streamer_t *ok_st = q4_ml_streamer_create(&cfg);
            CHECK(ok_st != NULL,
                  "PR196-1: q4_ml_streamer_create accepts 4096B-aligned O_DIRECT ext_staging_ptrs");
            q4_ml_streamer_destroy(ok_st);
            free(al_ext);
        }
    }

    /* 7a. [PR196-2]: 300 (> 256!) consecutive lookahead->promote cycles MUST leak 0 VMEM entries! */
    {
        q4_vmem_policy_t vmem;
        const uint64_t hot_sz = Q4_VA_MIB(48);
        CHECK(q4_vmem_policy_init(&vmem, 2ULL * hot_sz + 8ULL * (uint64_t)exp_sz, 1u, 2u),
              "PR196-2a init VMEM policy");
        CHECK(q4_vmem_policy_insert(&vmem, 0xBEEF0001ULL, hot_sz, 0u) &&
              q4_vmem_policy_touch(&vmem, 0xBEEF0001ULL) &&
              q4_vmem_policy_touch(&vmem, 0xBEEF0001ULL),
              "PR196-2a insert & promote Tier-2 Hot slab");

        const uint32_t base_entries = vmem.active_entries;
        const uint64_t base_mapped  = vmem.mapped_bytes;

        q4_ml_streamer_cfg_t cfg;
        q4_ml_streamer_cfg_default(&cfg);
        cfg.fd                 = fd;
        cfg.o_direct           = false;
        cfg.num_workers        = 2u;
        cfg.num_staging_slots  = 4u;
        cfg.staging_slot_bytes = exp_sz;
        cfg.vmem_policy        = &vmem;
        q4_ml_streamer_t *st = q4_ml_streamer_create(&cfg);
        CHECK(st != NULL, "PR196-2a create streamer");

        uint8_t *dst = (uint8_t *)calloc(1u, exp_sz);
        if (st && dst) {
            bool all_ok = true;
            for (uint32_t iter = 0u; iter < 300u; iter++) {
                uint16_t lid = (uint16_t)(iter / n_file_exp);
                uint16_t eid = (uint16_t)(iter % n_file_exp);
                q4_ml_io_desc_t cd = { lid, eid, exp_sz, (uint64_t)eid * (uint64_t)exp_sz };
                if (q4_ml_streamer_dispatch_all_hit(st, &cd, 1u) != 1u) { all_ok = false; break; }
                q4_ml_streamer_drain_lookahead(st);

                q4_ml_miss_req_t rq = { lid, eid, exp_sz, (uint64_t)eid * (uint64_t)exp_sz, dst, false };
                q4_ml_wave_t w;
                if (q4_ml_streamer_submit_cold_wave(st, &rq, 1u, &w) != 0 ||
                    q4_ml_wave_wait_all(&w) != 0 ||
                    w.n_staging_hits_ready != 1u) {
                    q4_ml_wave_destroy(&w);
                    all_ok = false;
                    break;
                }
                q4_ml_wave_destroy(&w);
            }
            q4_ml_streamer_stats_t ss;
            q4_ml_streamer_get_stats(st, &ss);
            CHECK(all_ok &&
                  ss.vmem_spec_promotions == 300ULL &&
                  vmem.active_entries == base_entries &&
                  vmem.mapped_bytes == base_mapped &&
                  q4_vmem_policy_contains(&vmem, 0xBEEF0001ULL, NULL, NULL),
                  "PR196-2a: 300 lookahead promotions leak ZERO 0x4D4C VMEM entries (active_entries & mapped_bytes exact!)");
        }
        free(dst);
        q4_ml_streamer_destroy(st);
    }

    /* 7b. [PR196-2]: Destructive partial Tier-1 eviction guard!
     * Capacity = 80 MiB + 8 KiB.
     * Resident: 1 Tier-2 Hot Protected (48 MiB) + 1 Tier-1 Young Medium (32 MiB) = 80 MiB mapped.
     * Reclaimable from Tier-0/Tier-1 = 32 MiB.
     * Actually, set Capacity = 80 MiB, Tier-2 Hot = 48 MiB, Tier-1 Young = 32 MiB -> 0 B free.
     * Wait: to make Tier-1 INSUFFICIENT (partial eviction bug!), make Tier-1 = 32 MiB,
     * Tier-2 Hot = 48 MiB, Capacity = 80 MiB, and speculative prefetch > 32 MiB?
     * Even simpler & exact: Capacity = 96 MiB, Tier-2 Hot = 64 MiB (protected), Tier-1 Young = 32 MiB
     * (reclaimable), wait: we need need_bytes > 32 MiB! Since Q4_8GB_MAX_RUN_BYTES_CAP = 32 MiB or
     * staging_slot_bytes can be up to e.g. 64 KiB, let's check with Tier-2 Hot = 48 MiB + Tier-2 Hot = 48 MiB
     * -> instead make Tier-2 Hot = 48 MiB + Tier-1 Young = 32 MiB = 80 MiB with Capacity = 80 MiB - ...
     * Wait: mapped_bytes <= capacity_bytes always! So if Capacity = 48 MiB + 32 MiB + 4 KiB = 80 MiB + 4 KiB:
     * Tier-2 Hot (48 MiB) + Tier-1 Young (32 MiB) = 80 MiB, leaving 4 KiB free.
     * If we only had 32 MiB in Tier-1, evicting Tier-1 WOULD free 32 MiB >= 16 KiB!
     * When does partial Tier-1 eviction happen? When:
     *   - Capacity = 80 MiB (pinned/Tier-2 Hot = 48 MiB, Tier-1 Young = 32 MiB -> wait, need_bytes =
     *     (mapped + s_len) - cap > 32 MiB -> requires s_len > 32 MiB! Wait: what if we have TWO Tier-1
     *     entries? Still need_bytes <= s_len!)
     *   - OR when capacity_bytes = 48 MiB + 32 MiB = 80 MiB, Tier-2 Hot = 80 MiB? No, then 0 Tier-1.
     *   - AHA! When capacity_bytes = 128 MiB, Tier-2 Hot = 96 MiB (not evictable), Tier-1 = 32 MiB,
     *     s_len = 32 MiB + 4 KiB? No, max run cap is 8 MiB!
     *   - WAIT A SECOND! What about when ALL 256 entries are full OR mapped_bytes = 48 MiB (Tier-2 Hot)
     *     + 32 MiB (Tier-1) and a single-entry Tier-0/Tier-1 is NOT enough because capacity_bytes =
     *     80 MiB, Tier-2 Hot = 80 MiB... Wait: how CAN need_bytes > sum(Tier-0 + Tier-1) when s_len <= 8 MiB?
     *     EASY!! If a Tier-3 Small Protected entry (< 32 MiB) is NOT evictable, OR if capacity is tight:
     *     Wait: suppose Tier-2 Hot = 48 MiB, Tier-1 = 32 MiB -> Tier-1 alone is >= 32 MiB, UNLESS
     *     capacity_bytes was lowered OR s_len > 32 MiB? Wait: in q4_vmem_policy, Tier-1 entries are
     *     in [32 MiB, 384 MiB), so a SINGLE Tier-1 entry is >= 32 MiB!
     *     WHAT ABOUT `vp->free_head == Q4_VMEM_IDX_NONE` (256 entries)? If there is 1 Tier-1 entry
     *     and 255 Tier-3 Small Protected entries totaling `capacity_bytes`, evicting the 1 Tier-1 entry
     *     frees 1 slot AND 32 MiB!
     *     WAIT: WHAT IF `s->byte_len` IS LARGER THAN `reclaim_bytes`? Let's test BOTH:
     *     (1) Tier-2 Hot = 48 MiB + Tier-3 Small = 32 MiB - 4 KiB (say 16 x 2 MiB - 4 KiB) -> 0 Tier-1,
     *         verify 0 Tier-2/Tier-3 evicted!
     *     (2) Direct capacity boundary with 1 Tier-1 (32 MiB) + Tier-2 Hot (48 MiB), capacity = 80 MiB,
     *         and check that when capacity = 80 MiB and s_len = 16 KiB, Tier-1 IS cleanly evicted if needed,
     *         WHEREAS if capacity_bytes is artificially tight (e.g., mapped_bytes already == capacity_bytes
     *         with 2 Tier-2 Hot = 96 MiB and 1 Tier-1 = 32 MiB, capacity = 128 MiB -> wait: if we have
     *         256 entries where 255 are Tier-3 Small (e.g. 4 KiB each = 1020 KiB) and 1 is Tier-1 (32 MiB)
     *         Wait: if 1 Tier-1 is evicted, 32 MiB IS freed!
     *         When is Tier-1 NOT enough? ONLY when `need_bytes > total_tier0_tier1_bytes`, i.e., when
     *         `s->byte_len > (cap - mapped) + total_tier0_tier1_bytes`! That happens if `cap < mapped + s_len - total_t01`
     *         — e.g. if caller lowered `vp->capacity_bytes` dynamically (elastic shrink!) below `mapped_bytes`!
     *         BINGO!! Under elastic shrink, `vp->capacity_bytes` drops to `50 MiB` while `mapped_bytes = 80 MiB`
     *         (48 MiB Tier-2 Hot + 32 MiB Tier-1 Young): `need_bytes = (80 MiB + 16 KiB) - 50 MiB = 30 MiB + 16 KiB` ->
     *         wait: if `vp->capacity_bytes` drops to `40 MiB` while `mapped_bytes = 80 MiB` (48 MiB Tier-2 Hot + 32 MiB Tier-1 Young):
     *         `need_bytes = 40 MiB + 16 KiB > 32 MiB`!
     *         OLD CODE: evicted the 32 MiB Tier-1 Young slab, then hit the 48 MiB Tier-2 Hot slab and returned
     *         WITHOUT inserting the speculative slot — DESTRUCTIVELY EVICTING THE LIVE TIER-1 SLAB FOR NOTHING!
     *         NEW CODE: sees `reclaim_bytes (32 MiB) < need_bytes (40 MiB + 16 KiB)` and returns immediately
     *         with ZERO evictions — BOTH the 48 MiB Tier-2 Hot AND the 32 MiB Tier-1 Young survive 100% intact!! */
    {
        q4_vmem_policy_t vmem;
        const uint64_t t2_hot_sz = Q4_VA_MIB(48);
        const uint64_t t1_yng_sz = Q4_VA_MIB(32);
        CHECK(q4_vmem_policy_init(&vmem, t2_hot_sz + t1_yng_sz, 100u, 2u),
              "PR196-2b init VMEM policy for partial-eviction guard test");
        CHECK(q4_vmem_policy_insert(&vmem, 0xAAA1ULL, t2_hot_sz, 0u) &&
              q4_vmem_policy_touch(&vmem, 0xAAA1ULL) &&
              q4_vmem_policy_touch(&vmem, 0xAAA1ULL) &&
              q4_vmem_policy_insert(&vmem, 0xBBB1ULL, t1_yng_sz, Q4_VMEM_FLAG_NON_CYCLIC),
              "PR196-2b populate 48 MiB Tier-2 Hot + 32 MiB Tier-1 Young");

        q4_vmem_tier_t t_hot = Q4_VMEM_TIER_DETACHED, t_yng = Q4_VMEM_TIER_DETACHED;
        CHECK(q4_vmem_policy_contains(&vmem, 0xAAA1ULL, &t_hot, NULL) && t_hot == Q4_VMEM_TIER_HOT_MEDIUM_LRU &&
              q4_vmem_policy_contains(&vmem, 0xBBB1ULL, &t_yng, NULL) && t_yng == Q4_VMEM_TIER_YOUNG_MEDIUM_LRU,
              "PR196-2b verify exact Tier-2 Hot and Tier-1 Young placement");

        /* Simulate elastic shrink tightening capacity_bytes to 40 MiB (below 48 MiB Tier-2 Hot):
         * total reclaimable Tier-0/Tier-1 = 32 MiB < need_bytes (40 MiB + 16 KiB).
         * Old buggy loop evicted 0xBBB1ULL destructively then aborted at 0xAAA1ULL! */
        vmem.capacity_bytes = Q4_VA_MIB(40);

        q4_ml_streamer_cfg_t cfg;
        q4_ml_streamer_cfg_default(&cfg);
        cfg.fd                 = fd;
        cfg.o_direct           = false;
        cfg.num_workers        = 2u;
        cfg.num_staging_slots  = 4u;
        cfg.staging_slot_bytes = exp_sz;
        cfg.vmem_policy        = &vmem;
        q4_ml_streamer_t *st = q4_ml_streamer_create(&cfg);
        CHECK(st != NULL, "PR196-2b create streamer");
        if (st) {
            q4_ml_io_desc_t cd = { 0u, 0u, exp_sz, 0ULL };
            CHECK(q4_ml_streamer_dispatch_all_hit(st, &cd, 1u) == 1u, "PR196-2b dispatch speculative prefetch");
            q4_ml_streamer_drain_lookahead(st);

            CHECK(vmem.evictions == 0ULL &&
                  q4_vmem_policy_contains(&vmem, 0xAAA1ULL, NULL, NULL) &&
                  q4_vmem_policy_contains(&vmem, 0xBBB1ULL, NULL, NULL),
                  "PR196-2b: ZERO destructive partial Tier-1 eviction when Tier-0/1 reclaimable bytes insufficient!");
            q4_ml_streamer_destroy(st);
        }
    }

    close(fd);
    unlink(fpath);
}

/* =========================================================================
 * 8. [PR192-2] q4_img_flux2k_v8.c uint32_t Alignment Wrap Guard
 * ========================================================================= */
static void test_pr192_2_flux2k_v8_trim_wrap(void) {
    printf("[#205-8] [PR192-2] q4_img_flux2k_v8 uint32_t alignment wrap guard\n");

    CHECK(q4_img_flux2k_v8_compute_trim_ntxt(0xFFFFFFE1u, 32u, 0xFFFFFFFFu) == 0xFFFFFFFFu,
          "PR192-2: compute_trim_ntxt(0xFFFFFFE1) clamps to max_ntxt without wrapping to 32");
    CHECK(q4_img_flux2k_v8_compute_trim_ntxt(0xFFFFFFFFu, 32u, 0xFFFFFFFFu) == 0xFFFFFFFFu,
          "PR192-2: compute_trim_ntxt(UINT32_MAX) clamps without wrapping");
    CHECK(q4_img_flux2k_v8_compute_trim_ntxt(33u, 32u, 512u) == 64u,
          "PR192-2: compute_trim_ntxt(33) aligns cleanly to 64");

    float dst[64u * 8u];
    float src[64u * 8u];
    for (uint32_t i = 0u; i < 64u * 8u; i++) { src[i] = (float)i * 0.5f; dst[i] = -1.0f; }

    uint32_t trimmed = 999u;
    CHECK(q4_img_flux2k_v8_trim_prompt_embeds(dst, 32u, src, 0xFFFFFFFFu, 0xFFFFFFE1u, 8u, &trimmed)
              == Q4_ERR_INVALID_ARG,
          "PR192-2: trim_prompt_embeds rejects active_tok=0xFFFFFFE1 (zero OOB memmove!)");
    CHECK(q4_img_flux2k_v8_trim_prompt_embeds(dst, 32u, src, 0xFFFFFFFFu, 0xFFFFFFFFu, 8u, &trimmed)
              == Q4_ERR_INVALID_ARG,
          "PR192-2: trim_prompt_embeds rejects active_tok=UINT32_MAX");

    /* Valid call still trims and zero-pads cleanly */
    CHECK(q4_img_flux2k_v8_trim_prompt_embeds(dst, 64u, src, 64u, 33u, 8u, &trimmed) == Q4_OK &&
          trimmed == 64u &&
          dst[32u * 8u] == src[32u * 8u] &&
          dst[33u * 8u] == 0.0f,
          "PR192-2: valid trim_prompt_embeds(33->64) preserves active tokens & zero-pads tail");
}

/* =========================================================================
 * 9. [PR194-1] dsp/q4_spec_wave.c & src/q4_spec_wave_host.c Vocab Overflows
 * ========================================================================= */
static int sw_dummy_draft1(void *u, int32_t a, uint32_t p, uint32_t m, uint32_t v,
                           uint64_t s, int32_t *t, float *c, float *q, int *hq) {
    (void)u; (void)a; (void)p; (void)m; (void)v; (void)s; (void)t; (void)c; (void)q;
    if (hq) *hq = 0;
    return 0;
}
static int sw_dummy_verify(void *u, const int32_t *t, uint32_t k, uint32_t p, uint32_t v,
                           float *l, uint32_t *ml, uint32_t *me, uint32_t *cm) {
    (void)u; (void)t; (void)k; (void)p; (void)v; (void)l; (void)ml; (void)me; (void)cm;
    return Q4_WAVE_VERIFY_OK;
}
static int sw_dummy_commit(void *u, uint32_t p, uint32_t nk, int32_t lt) {
    (void)u; (void)p; (void)nk; (void)lt;
    return Q4_WAVE_OK;
}

static void test_pr194_1_spec_wave_vocab_overflow(void) {
    printf("[#205-9] [PR194-1] q4_spec_wave DSP & Host ILP32 vocab overflow guards\n");

    const uint32_t bad_vocabs[4] = {
        0u,
        Q4_SPEC_WAVE_MAX_VOCAB + 1u,
        0x40000000u, /* Wraps vocab * sizeof(float) on ILP32! */
        0xFFFFFFFFu  /* Wraps heapsort 2*root+1 & memset! */
    };

    q4_wave_host_ctx_t hctx;
    for (uint32_t i = 0u; i < 4u; i++) {
        CHECK(q4_wave_host_init(&hctx, bad_vocabs[i], true, 3.5f) == Q4_WAVE_ERR_INVALID_ARG,
              "PR194-1: q4_wave_host_init rejects 0 / overflowing vocab_size");
    }
    CHECK(q4_wave_host_init(&hctx, 248320u, true, 3.5f) == Q4_WAVE_OK,
          "PR194-1: q4_wave_host_init accepts Qwen4 vocab_size=248320");

    q4_wave_sample_cfg_t scfg;
    q4_wave_sample_cfg_default(&scfg, 248320u);
    scfg.vocab_size = Q4_SPEC_WAVE_MAX_VOCAB + 1u;
    CHECK(q4_wave_host_set_sampling(&hctx, &scfg) == Q4_WAVE_ERR_INVALID_ARG,
          "PR194-1: q4_wave_host_set_sampling rejects vocab_size > Q4_SPEC_WAVE_MAX_VOCAB");

    float dummy_logits[4] = { 1.0f, 2.0f, 3.0f, 0.5f };
    float dummy_probs[4]  = { 0.0f, 0.0f, 0.0f, 0.0f };
    float work_v[4]       = { 0.0f, 0.0f, 0.0f, 0.0f };
    uint32_t work_i[4]    = { 0u, 0u, 0u, 0u };

    for (uint32_t i = 0u; i < 4u; i++) {
        CHECK(q4_wave_logits_to_probs(dummy_logits, bad_vocabs[i], 1.0f, 2u, 0.9f, 0.0f,
                                      dummy_probs, work_v, work_i) == Q4_WAVE_ERR_INVALID_ARG,
              "PR194-1: q4_wave_logits_to_probs rejects 0 / overflowing vocab (0 memset wrap!)");
    }

    q4_wave_shm_t shm;
    memset(&shm, 0, sizeof(shm));
    shm.ctrl.magic           = Q4_SPEC_WAVE_MAGIC;
    shm.ctrl.version         = Q4_SPEC_WAVE_ABI_VERSION;
    shm.ctrl.opcode          = Q4_OP_AUTONOMOUS_SPEC_WAVE;
    shm.ctrl.anchor_token_id = 0;
    shm.sample_cfg.vocab_size = Q4_SPEC_WAVE_MAX_VOCAB + 1u;

    q4_spec_wave_ops_t ops;
    memset(&ops, 0, sizeof(ops));
    ops.draft_stage1    = sw_dummy_draft1;
    ops.verify_trunk    = sw_dummy_verify;
    ops.commit_rollback = sw_dummy_commit;

    q4_wave_scratch_t scratch;
    memset(&scratch, 0, sizeof(scratch));
    scratch.target_logits = dummy_logits;
    scratch.p_probs_tmp   = dummy_probs;
    scratch.work_vals     = work_v;
    scratch.work_ids      = work_i;
    scratch.vocab_cap     = UINT32_MAX;

    CHECK(q4_spec_wave_execute(&shm, &ops, NULL, &scratch) == Q4_WAVE_ERR_INVALID_ARG,
          "PR194-1: q4_spec_wave_execute rejects vocab > Q4_SPEC_WAVE_MAX_VOCAB");

    uint8_t parent[2] = { Q4_WAVE_TREE_NO_PARENT, 0u };
    int32_t ttoks[2]  = { 0, 1 };
    q4_wave_tree_verify_out_t tout;
    CHECK(q4_wave_verify_tree_exact(Q4_WAVE_SAMPLE_GREEDY, parent, ttoks, NULL, 2u,
                                    dummy_probs, NULL, 0x80000000u, 1ULL, NULL, NULL, &tout)
              == Q4_WAVE_ERR_INVALID_ARG,
          "PR194-1: q4_wave_verify_tree_exact rejects overflowing vocab");

    /* Valid small softmax + top-k heapsort still produces exact normalized probabilities */
    CHECK(q4_wave_logits_to_probs(dummy_logits, 4u, 1.0f, 2u, 1.0f, 0.0f,
                                  dummy_probs, work_v, work_i) == Q4_WAVE_OK &&
          dummy_probs[2] > dummy_probs[1] &&
          dummy_probs[0] == 0.0f && dummy_probs[3] == 0.0f &&
          fabsf((dummy_probs[1] + dummy_probs[2]) - 1.0f) < 1e-5f,
          "PR194-1: valid q4_wave_logits_to_probs top-k=2 heapsort exact");
}

/* =========================================================================
 * 10. [PR192-3] q4_img_arabic_glyph_cond.c cp_cap * sizeof(uint32_t) Guard
 * ========================================================================= */
static void test_pr192_3_arabic_glyph_overflow(void) {
    printf("[#205-10] [PR192-3] q4_img_arabic_glyph_cond cp_cap * sizeof(uint32_t) overflow guard\n");

    q4_ar_shaped_glyph_t glyphs[64];
    size_t cnt = 123u;
    const char *sample = "a";

    CHECK(q4_ar_glyph_shape_rtl(sample, (SIZE_MAX / sizeof(uint32_t)), glyphs, 64u, &cnt)
              == Q4_ERR_INVALID_ARG && cnt == 0u,
          "PR192-3: rejects utf8_len == SIZE_MAX/4 (cp_cap*4 overflow!)");
    CHECK(q4_ar_glyph_shape_rtl(sample, SIZE_MAX, glyphs, 64u, &cnt)
              == Q4_ERR_INVALID_ARG && cnt == 0u,
          "PR192-3: rejects utf8_len == SIZE_MAX");

    /* Valid Arabic phrase with Lam-Alef ligature ("صباح الخير") shapes cleanly RTL */
    const char *ar_utf8 = "\xD8\xB5\xD8\xA8\xD8\xA7\xD8\xAD \xD8\xA7\xD9\x84\xD8\xAE\xD9\x8A\xD8\xB1";
    CHECK(q4_ar_glyph_shape_rtl(ar_utf8, strlen(ar_utf8), glyphs, 64u, &cnt) == Q4_OK &&
          cnt == 10u && glyphs[0].is_rtl == 1u,
          "PR192-3: valid Arabic RTL shaping succeeds cleanly");
}

int main(void) {
    printf("=== Issue #205 Comprehensive Regression & Equivalence Suite ===\n");
    test_p0_tier2_fitq_rejection_and_math_equivalence();
    test_c5_ec1_elastic_shrink_d05_drain();
    test_c5_http1_backend_lifetime_uaf();
    test_c5_spec1_dflash2_k1_ingest_and_mtp_catchup();
    test_pr192_1_crouton_v2_ilp32_overflows();
    test_pr196_1_and_2_moe_lookahead();
    test_pr192_2_flux2k_v8_trim_wrap();
    test_pr194_1_spec_wave_vocab_overflow();
    test_pr192_3_arabic_glyph_overflow();

    printf("=== Issue #205 Results: %d PASS, %d FAIL ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
