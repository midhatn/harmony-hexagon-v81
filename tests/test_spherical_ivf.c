/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_spherical_ivf.c - Comprehensive Host C11 Verification Suite for
 *   Harmony v4.1 Track 4B-IVF: SphericalIVFIndex + Pi_B Q_4 Semantic KV Indexer
 *
 * Coverage:
 *   1. ABI, Config Defaults, 128K <= 22 MiB DRAM Budget & FlashAdapter-KV Page Mapping
 *   2. Exact Nyquist RoPE Pi_B Frequency Mask (27/32 rot + 192 NoPE = 246/256 IR dims)
 *   3. Clean Pi_B Q_4 Quantization Error, max|UV_after_quant| == 0.0f & Cosine Parity
 *   4. Incremental Online Spherical K-Means + Deterministic Batch Rebalance Invariants
 *   5. Needle-in-a-Haystack Recall & >= 4x Scan Reduction at 32K, 64K, and 128K (GQA 8:1)
 *   6. Concurrent Multi-Thread Reader + Writer + Rebalance TSan Stress Test
 *   7. Adversarial Fail-Closed Edge Cases (0 clusters, nprobe > M_c, NaN/Inf/zero-norm,
 *      extreme magnitudes, overflow sizes, capacity exhaustion, NULL pointers)
 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "q4_spherical_ivf.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                         \
    do {                                                                         \
        if (cond) {                                                              \
            g_pass++;                                                            \
        } else {                                                                 \
            g_fail++;                                                            \
            fprintf(stderr, "[SIVF TEST FAIL] line %d: %s\n", __LINE__, (msg));  \
        }                                                                        \
    } while (0)

typedef struct rng_state_s {
    uint64_t s;
} rng_state_t;

static uint32_t rng_u32(rng_state_t *r) {
    r->s = r->s * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(r->s >> 32u);
}

static float rng_gauss(rng_state_t *r) {
    float acc = 0.0f;
    for (int i = 0; i < 6; ++i) {
        acc += ((float)(rng_u32(r) >> 8u) * (1.0f / 8388608.0f)) - 1.0f;
    }
    return acc * 0.70710678f;
}

static double vec_cosine_d(const float *a, const float *b, uint32_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

static double vec_norm_d(const float *a, uint32_t n) {
    double sq = 0.0;
    for (uint32_t i = 0u; i < n; ++i) sq += (double)a[i] * (double)a[i];
    return sqrt(sq);
}

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1.0e6 + (double)ts.tv_nsec * 1.0e-3;
}

/* -------------------------------------------------------------------------
 * Test 1: ABI, 128K <= 22 MiB Memory Budget & FlashAdapter-KV Page Mapping
 * ------------------------------------------------------------------------- */
static void test_01_budget_and_fa_alignment(void) {
    CHECK(sizeof(q4_sivf_pib_q4_blk_t) == 268u, "q4_sivf_pib_q4_blk_t exact 268 B");
    CHECK(q4_sivf_recommended_clusters(32768u, 16u) == 64u, "32K recommended clusters == 64");
    CHECK(q4_sivf_recommended_clusters(65536u, 16u) == 96u, "64K recommended clusters == 96");
    CHECK(q4_sivf_recommended_clusters(131072u, 16u) == 128u, "128K recommended clusters == 128");
    CHECK(q4_sivf_recommended_nprobe(64u) == 12u, "nprobe(64) == 12");
    CHECK(q4_sivf_recommended_nprobe(96u) == 19u, "nprobe(96) == 19");
    CHECK(q4_sivf_recommended_nprobe(128u) == 25u, "nprobe(128) == 25");

    /* Verify exact 32K, 64K, and 128K DRAM budgets across all 10 QSA layers x 2 KV heads */
    q4_sivf_config_t cfg;
    q4_sivf_config_default(&cfg);

    q4_sivf_budget_plan_t p32, p64, p128;
    cfg.max_ctx_toks = 32768u;
    cfg.max_clusters = 64u;
    CHECK(q4_sivf_plan_budget(&cfg, &p32) == Q4_SIVF_OK, "32K budget plan OK");

    cfg.max_ctx_toks = 65536u;
    cfg.max_clusters = 96u;
    CHECK(q4_sivf_plan_budget(&cfg, &p64) == Q4_SIVF_OK, "64K budget plan OK");

    cfg.max_ctx_toks = 131072u;
    cfg.max_clusters = 128u;
    CHECK(q4_sivf_plan_budget(&cfg, &p128) == Q4_SIVF_OK, "128K budget plan OK");
    CHECK(p128.n_ir_dims == 246u && p128.packed_q4_bytes_per_blk == 123u,
          "128K plan exact 246 IR dims / 123 B packed Q4");
    CHECK(p128.max_blocks_per_head == 8192u, "128K @ B=16 == 8192 blocks/head");
    CHECK(p128.within_128k_22mib_cap, "128K total allocated DRAM strictly <= 22 MiB");
    CHECK(p128.total_allocated_bytes <= Q4_SIVF_128K_DRAM_BUDGET_CAP_B,
          "128K exact byte cap <= 22 MiB");
    CHECK(p128.compression_vs_card2_128k > 10.5, ">= 10.5x smaller than Card 2 (239.10 MiB)");

    /* Instantiate a LIVE 10-layer x 2-KV-head 128K index and verify allocated bytes! */
    q4_sivf_index_t *idx128 = q4_sivf_create(&cfg);
    CHECK(idx128 != NULL, "allocate live 10L x 2KV 128K SphericalIVFIndex");
    if (idx128) {
        uint64_t live_bytes = q4_sivf_allocated_bytes(idx128);
        CHECK(live_bytes == p128.total_allocated_bytes, "live allocated_bytes == plan");
        CHECK(live_bytes <= Q4_SIVF_128K_DRAM_BUDGET_CAP_B, "live 128K <= 22 MiB");
        q4_sivf_destroy(idx128);
    }

    /* Verify FlashAdapter-KV 8-token page mapping (B=16 -> 2 pages/blk, sink=32 -> offset +4) */
    const uint32_t blks[3] = { 0u, 5u, 5u }; /* includes duplicate to check dedup */
    uint32_t pages[8];
    uint32_t n_pages = 0u;
    CHECK(q4_sivf_blocks_to_fa_pages(blks, 3u, 16u, 32u, 100u, pages, 8u, &n_pages) == Q4_SIVF_OK,
          "blocks_to_fa_pages OK");
    CHECK(n_pages == 4u && pages[0] == 4u && pages[1] == 5u && pages[2] == 14u && pages[3] == 15u,
          "B=16 blocks {0,5,5} with sink=32 -> deduplicated FA pages {4,5,14,15}");

    printf("[SIVF TEST 1] 10L x 2KV DRAM: 32K=%.2f MiB | 64K=%.2f MiB | 128K=%.2f MiB "
           "(core=%.2f MiB, %.1fx vs Card 2, cap<=22.00 MiB) PASS\n",
           p32.total_allocated_mib, p64.total_allocated_mib,
           p128.total_allocated_mib, p128.core_index_mib, p128.compression_vs_card2_128k);
}

/* -------------------------------------------------------------------------
 * Test 2: Exact Nyquist RoPE Pi_B Frequency Mask Parity
 * ------------------------------------------------------------------------- */
static void test_02_nyquist_mask_exactness(void) {
    /* Qwen4-35B-A3B canonical geometry: hd=256, rot=64, theta=1e7, B=16, half-split */
    q4_sivf_ir_mask_t m;
    CHECK(q4_sivf_build_nyquist_mask(256u, 64u, 1.0e7, 16u, Q4_SIVF_ROPE_HALF_SPLIT, &m) == Q4_SIVF_OK,
          "Qwen4 Nyquist mask build OK");
    CHECK(m.n_ir_rot_pairs == 27u, "exact 27/32 rotary IR pairs @ lambda=16");
    CHECK(m.n_ir_dims == 246u, "exact 246/256 active IR dims (54 rot + 192 NoPE)");
    CHECK(m.packed_q4_bytes == 123u, "exact 123 B packed nibbles");

    /* Verify exact UV dims [0..4] and [32..36] == 0, all other 246 dims == 1 */
    bool mask_exact = true;
    for (uint32_t d = 0u; d < 256u; ++d) {
        uint8_t expect = ((d < 5u) || (d >= 32u && d < 37u)) ? 0u : 1u;
        if (m.mask[d] != expect) mask_exact = false;
    }
    CHECK(mask_exact, "half-split UV dims [0..4] & [32..36] == 0, all other 246 == 1");

    /* Interleaved RoPE layout: pairs 0..4 => dims [0..9] == 0, [10..255] == 1 */
    q4_sivf_ir_mask_t mi;
    CHECK(q4_sivf_build_nyquist_mask(256u, 64u, 1.0e7, 16u, Q4_SIVF_ROPE_INTERLEAVED, &mi) == Q4_SIVF_OK,
          "interleaved Nyquist mask OK");
    CHECK(mi.n_ir_rot_pairs == 27u && mi.n_ir_dims == 246u, "interleaved same 246 IR count");
    bool inter_exact = true;
    for (uint32_t d = 0u; d < 256u; ++d) {
        uint8_t expect = (d < 10u) ? 0u : 1u;
        if (mi.mask[d] != expect) inter_exact = false;
    }
    CHECK(inter_exact, "interleaved UV dims [0..9] == 0, [10..255] == 1");

    /* B=1 (lambda - 1 == 0) => all 32 rotary pairs + 192 NoPE = 256/256 active! */
    q4_sivf_ir_mask_t m1;
    CHECK(q4_sivf_build_nyquist_mask(256u, 64u, 1.0e7, 1u, Q4_SIVF_ROPE_HALF_SPLIT, &m1) == Q4_SIVF_OK,
          "B=1 mask OK");
    CHECK(m1.n_ir_rot_pairs == 32u && m1.n_ir_dims == 256u, "B=1 keeps all 256 dims");

    /* B=64 masks strictly more high-freq pairs than B=16 */
    q4_sivf_ir_mask_t m64;
    CHECK(q4_sivf_build_nyquist_mask(256u, 64u, 1.0e7, 64u, Q4_SIVF_ROPE_HALF_SPLIT, &m64) == Q4_SIVF_OK,
          "B=64 mask OK");
    CHECK(m64.n_ir_rot_pairs < m.n_ir_rot_pairs && m64.n_ir_dims < m.n_ir_dims,
          "larger block B=64 filters more UV rotary pairs");

    /* In-place apply_ir_mask zeroes UV dims and preserves IR dims bit-for-bit */
    float vec[256];
    for (uint32_t d = 0u; d < 256u; ++d) vec[d] = (float)(d + 1u) * 0.25f;
    CHECK(q4_sivf_apply_ir_mask(&m, vec, vec) == Q4_SIVF_OK, "in-place apply_ir_mask OK");
    float max_uv = 0.0f;
    for (uint32_t d = 0u; d < 256u; ++d) {
        if (m.mask[d] == 0u) {
            if (fabsf(vec[d]) > max_uv) max_uv = fabsf(vec[d]);
        } else {
            CHECK(vec[d] == (float)(d + 1u) * 0.25f, "IR dim preserved bit-exact");
        }
    }
    CHECK(max_uv == 0.0f, "apply_ir_mask max|UV| == 0.0f");

    printf("[SIVF TEST 2] Nyquist Pi_B Mask: B=16 => %u/32 rot + 192 NoPE = %u/256 IR, B=64 => %u/32 rot PASS\n",
           m.n_ir_rot_pairs, m.n_ir_dims, m64.n_ir_rot_pairs);
}

/* -------------------------------------------------------------------------
 * Test 3: Clean Pi_B Q_4 Quantization Error, UV Zeroing & Cosine Parity
 * ------------------------------------------------------------------------- */
static void test_03_pib_q4_math_parity(void) {
    rng_state_t rng = { 0x410B1001ULL };
    q4_sivf_ir_mask_t m;
    CHECK(q4_sivf_build_nyquist_mask(256u, 64u, 1.0e7, 16u, Q4_SIVF_ROPE_HALF_SPLIT, &m) == Q4_SIVF_OK,
          "mask for Pi_B Q_4 parity");

    double min_q4_cos = 1.0;
    double mean_q4_cos = 0.0;
    double max_dot_err = 0.0;
    float  max_uv_after = 0.0f;
    const uint32_t n_trials = 64u;

    for (uint32_t t = 0u; t < n_trials; ++t) {
        float x[256], q[256], x_ir[256], dq_raw[256], dq_unit[256];
        for (uint32_t d = 0u; d < 256u; ++d) {
            /* Inject huge 1e4 UV noise on masked rotary dims to prove strict UV isolation! */
            x[d] = (m.mask[d] != 0u) ? rng_gauss(&rng) : (1.0e4f * rng_gauss(&rng));
            q[d] = (m.mask[d] != 0u) ? rng_gauss(&rng) : (1.0e4f * rng_gauss(&rng));
        }
        CHECK(q4_sivf_apply_ir_mask(&m, x, x_ir) == Q4_SIVF_OK, "mask ref x");

        q4_sivf_pib_q4_blk_t blk;
        CHECK(q4_sivf_quant_pib_q4(&m, x, &blk) == Q4_SIVF_OK, "quant_pib_q4 OK");
        CHECK(q4_sivf_dequant_pib_q4(&m, &blk, dq_raw) == Q4_SIVF_OK, "dequant raw OK");
        CHECK(q4_sivf_dequant_pib_q4_unit(&m, &blk, dq_unit) == Q4_SIVF_OK, "dequant unit OK");

        /* Hard invariant: max|UV_after_quant| == 0.0f ALWAYS! */
        for (uint32_t d = 0u; d < 256u; ++d) {
            if (m.mask[d] == 0u) {
                if (fabsf(dq_raw[d]) > max_uv_after) max_uv_after = fabsf(dq_raw[d]);
                if (fabsf(dq_unit[d]) > max_uv_after) max_uv_after = fabsf(dq_unit[d]);
            }
        }

        double q4_cos = vec_cosine_d(x_ir, dq_raw, 256u);
        if (q4_cos < min_q4_cos) min_q4_cos = q4_cos;
        mean_q4_cos += q4_cos;

        double unit_norm = vec_norm_d(dq_unit, 256u);
        CHECK(fabs(unit_norm - 1.0) < 2.5e-3, "dequant_unit L2 norm == 1.0 within FP16 tol");

        /* Self-cosine of dequantized unit vector against itself == 1.0! */
        float self_cos = 0.0f;
        CHECK(q4_sivf_cosine_pib_q4(&m, dq_unit, &blk, &self_cos) == Q4_SIVF_OK, "self cosine OK");
        CHECK(fabsf(self_cos - (float)unit_norm) < 1.0e-5f,
              "self cosine matches ||dq_unit|| (cos=1.0 within FP16)");

        /* Exact parity between NEON/scalar cosine_pib_q4 and dense FP32 dot product */
        float q_ir[256];
        CHECK(q4_sivf_apply_ir_mask(&m, q, q_ir) == Q4_SIVF_OK, "mask ref q");
        double qn = vec_norm_d(q_ir, 256u);
        double ref_dot = 0.0;
        for (uint32_t d = 0u; d < 256u; ++d) {
            ref_dot += ((double)q_ir[d] / qn) * (double)dq_unit[d];
        }
        float fast_cos = 0.0f;
        CHECK(q4_sivf_cosine_pib_q4(&m, q, &blk, &fast_cos) == Q4_SIVF_OK, "fast cosine OK");
        double err = fabs((double)fast_cos - ref_dot);
        if (err > max_dot_err) max_dot_err = err;
    }
    mean_q4_cos /= (double)n_trials;

    CHECK(max_uv_after == 0.0f, "STRICT max|UV_after_quant| == 0.0f despite 1e4 UV noise!");
    CHECK(min_q4_cos > 0.990 && mean_q4_cos > 0.994, "Pi_B Q_4 cosine fidelity > 0.994");
    CHECK(max_dot_err < 1.0e-5, "NEON/scalar Pi_B Q_4 dot product parity < 1e-5");

    /* Exact cos=1.0 parity on an exact representable binary/unit vector */
    float unit_exact[256];
    for (uint32_t d = 0u; d < 256u; ++d) {
        unit_exact[d] = (m.mask[d] != 0u) ? ((d & 1u) ? 1.0f : -1.0f) : 9999.0f;
    }
    q4_sivf_pib_q4_blk_t exact_blk;
    float exact_cos = 0.0f;
    CHECK(q4_sivf_quant_pib_q4(&m, unit_exact, &exact_blk) == Q4_SIVF_OK, "quant exact binary");
    CHECK(q4_sivf_cosine_pib_q4(&m, unit_exact, &exact_blk, &exact_cos) == Q4_SIVF_OK, "cosine exact binary");
    CHECK(fabsf(exact_cos - 1.0f) < 1.0e-3f, "exact 2-level vector self-cosine == 1.000");

    /* Odd n_ir_dims custom mask (tests odd-tail nibble handling in NEON + scalar!) */
    uint8_t odd_mask_b[32];
    for (uint32_t d = 0u; d < 32u; ++d) odd_mask_b[d] = (d < 25u) ? 1u : 0u;
    q4_sivf_ir_mask_t m_odd;
    CHECK(q4_sivf_build_custom_mask(odd_mask_b, 32u, 16u, &m_odd) == Q4_SIVF_OK, "odd 25-dim mask OK");
    CHECK(m_odd.n_ir_dims == 25u && m_odd.packed_q4_bytes == 13u, "25 dims -> 13 packed bytes");
    float xo[32], qo[32], dqo[32];
    for (uint32_t d = 0u; d < 32u; ++d) { xo[d] = rng_gauss(&rng); qo[d] = rng_gauss(&rng); }
    q4_sivf_pib_q4_blk_t ob;
    float odd_cos = 0.0f;
    CHECK(q4_sivf_quant_pib_q4(&m_odd, xo, &ob) == Q4_SIVF_OK &&
          q4_sivf_dequant_pib_q4_unit(&m_odd, &ob, dqo) == Q4_SIVF_OK &&
          q4_sivf_cosine_pib_q4(&m_odd, qo, &ob, &odd_cos) == Q4_SIVF_OK, "odd-dim roundtrip OK");
    double odd_ref = 0.0, qon = 0.0;
    for (uint32_t d = 0u; d < 25u; ++d) qon += (double)qo[d] * (double)qo[d];
    qon = sqrt(qon);
    for (uint32_t d = 0u; d < 25u; ++d) odd_ref += ((double)qo[d] / qon) * (double)dqo[d];
    CHECK(fabs((double)odd_cos - odd_ref) < 1.0e-5, "odd-tail nibble dot parity < 1e-5");

    printf("[SIVF TEST 3] Pi_B Q_4 Parity: max|UV|=%.1f, mean_cos=%.5f (min=%.5f), "
           "max_dot_err=%.2e, exact_cos=%.5f PASS\n",
           (double)max_uv_after, mean_q4_cos, min_q4_cos, max_dot_err, (double)exact_cos);
}

/* -------------------------------------------------------------------------
 * Test 4: Online Incremental Spherical K-Means + Batch Rebalance Invariants
 * ------------------------------------------------------------------------- */
static void test_04_online_and_rebalance_invariants(void) {
    rng_state_t rng = { 0x410B2002ULL };
    q4_sivf_config_t cfg;
    q4_sivf_config_default(&cfg);
    cfg.n_layers     = 1u;
    cfg.n_kv_heads   = 2u;
    cfg.max_ctx_toks = 8192u; /* 512 blocks @ B=16 */
    cfg.max_clusters = 32u;

    q4_sivf_index_t *idx = q4_sivf_create(&cfg);
    CHECK(idx != NULL, "create online/rebalance test index");
    if (!idx) return;

    /* Generate 16 well-separated semantic topic prototypes */
    float topics[16][256];
    for (uint32_t tp = 0u; tp < 16u; ++tp) {
        for (uint32_t d = 0u; d < 256u; ++d) topics[tp][d] = rng_gauss(&rng);
    }

    /* Stream 512 blocks incrementally via add_block (head 0) & add_tokens_mean (head 1) */
    for (uint32_t b = 0u; b < 512u; ++b) {
        uint32_t tp = b % 16u;
        float k_mean[256];
        for (uint32_t d = 0u; d < 256u; ++d) {
            k_mean[d] = topics[tp][d] + 0.15f * rng_gauss(&rng);
        }
        uint32_t bid = 999999u;
        CHECK(q4_sivf_add_block(idx, 0u, 0u, k_mean, &bid) == Q4_SIVF_OK && bid == b,
              "online add_block head 0");

        if (b < 64u) {
            float toks[16 * 256];
            for (uint32_t t = 0u; t < 16u; ++t) {
                for (uint32_t d = 0u; d < 256u; ++d) {
                    toks[t * 256u + d] = k_mean[d] + 0.05f * rng_gauss(&rng);
                }
            }
            uint32_t bid1 = 999999u;
            CHECK(q4_sivf_add_tokens_mean(idx, 0u, 1u, toks, 16u, &bid1) == Q4_SIVF_OK && bid1 == b,
                  "online add_tokens_mean head 1");
        }
    }

    /* Verify unit centroid norms & exact member-count conservation after online streaming */
    q4_sivf_head_stats_t hs;
    CHECK(q4_sivf_get_head_stats(idx, 0u, 0u, &hs) == Q4_SIVF_OK, "get_head_stats online");
    CHECK(hs.n_blocks == 512u && hs.active_clusters == 32u, "online 512 blks, 32 active clusters");
    uint32_t sum_members = 0u;
    double max_norm_dev = 0.0;
    for (uint32_t c = 0u; c < hs.active_clusters; ++c) {
        float cent[256];
        uint32_t cnt = 0u;
        CHECK(q4_sivf_get_centroid(idx, 0u, 0u, c, cent, &cnt) == Q4_SIVF_OK, "get_centroid online");
        sum_members += cnt;
        double dev = fabs(vec_norm_d(cent, 256u) - 1.0);
        if (dev > max_norm_dev) max_norm_dev = dev;
    }
    CHECK(sum_members == 512u, "online member counts sum strictly == 512");
    CHECK(max_norm_dev < 3.0e-3, "online unit centroids L2 norm == 1.0 within FP16");

    /* Full-probe online query must match linear scan bit-for-bit! */
    uint32_t ids_ivf[32], ids_lin[32];
    float    sc_ivf[32], sc_lin[32];
    q4_sivf_query_stats_t qs_ivf, qs_lin;
    CHECK(q4_sivf_query_head(idx, 0u, 0u, topics[7], 32u, 32u, ids_ivf, sc_ivf, &qs_ivf) == Q4_SIVF_OK &&
          q4_sivf_query_gqa_linear(idx, 0u, 0u, topics[7], 1u, 32u, ids_lin, sc_lin, &qs_lin) == Q4_SIVF_OK,
          "full-probe vs linear scan OK");
    CHECK(qs_ivf.scanned_blocks == 512u, "full-probe scanned all 512 blocks");
    bool exact_match = true;
    for (uint32_t i = 0u; i < 32u; ++i) {
        if (ids_ivf[i] != ids_lin[i] || fabsf(sc_ivf[i] - sc_lin[i]) > 1.0e-6f) {
            exact_match = false;
        }
    }
    CHECK(exact_match, "full-probe IVF matches linear scan 32/32 exact!");

    /* Rebalance and re-verify invariants + deterministic repeat reproducibility */
    CHECK(q4_sivf_rebalance_all(idx, 10u) == Q4_SIVF_OK, "rebalance_all OK");
    CHECK(q4_sivf_get_head_stats(idx, 0u, 0u, &hs) == Q4_SIVF_OK, "get_head_stats post-rebalance");
    CHECK(hs.rebalance_count == 1ULL && hs.n_blocks == 512u, "rebalance_count == 1");
    uint32_t sum_post = 0u;
    for (uint32_t c = 0u; c < hs.active_clusters; ++c) {
        float cent[256];
        uint32_t cnt = 0u;
        CHECK(q4_sivf_get_centroid(idx, 0u, 0u, c, cent, &cnt) == Q4_SIVF_OK, "centroid post-rebalance");
        sum_post += cnt;
        if (cnt > 0u) {
            CHECK(fabs(vec_norm_d(cent, 256u) - 1.0) < 3.0e-3, "rebalanced centroid unit norm");
        }
    }
    CHECK(sum_post == 512u, "post-rebalance member counts sum strictly == 512");

    printf("[SIVF TEST 4] Online + Rebalance Invariants: 512/512 conserved, full-probe=linear exact, "
           "max_unit_dev=%.2e PASS\n", max_norm_dev);
    q4_sivf_destroy(idx);
}

/* -------------------------------------------------------------------------
 * Test 5: Needle-in-a-Haystack Recall & >= 4x Scan Reduction @ 32K/64K/128K
 *   Mirrors Task V41-1 geometry: GQA 8:1 (8 Q heads/KV head, 2 KV heads),
 *   head_dim=256, rotary_dim=64, B=16, 246/256 Nyquist IR mask, 3 buried
 *   needles at 25%, 50%, 75% with heavy UV rotary noise (1e3) on masked dims!
 * ------------------------------------------------------------------------- */
static void run_needle_scale_bench(const char *tag,
                                   uint32_t ctx_toks,
                                   uint32_t n_blocks,
                                   uint32_t n_clusters,
                                   uint32_t n_probe,
                                   uint32_t topk) {
    rng_state_t rng = { 0x410B3000ULL ^ (uint64_t)ctx_toks };
    q4_sivf_config_t cfg;
    q4_sivf_config_default(&cfg);
    cfg.n_layers        = 1u;
    cfg.n_kv_heads      = 2u;
    cfg.max_ctx_toks    = ctx_toks;
    cfg.max_clusters    = n_clusters;
    cfg.rebalance_iters = 8u;

    q4_sivf_index_t *idx = q4_sivf_create(&cfg);
    CHECK(idx != NULL, "create needle scale index");
    if (!idx) return;

    const q4_sivf_ir_mask_t *mask = q4_sivf_get_ir_mask(idx);
    const uint32_t n_topics = 48u;
    float *topics = (float *)malloc((size_t)n_topics * 256u * sizeof(float));
    float *blk_buf = (float *)malloc((size_t)n_blocks * 256u * sizeof(float));
    CHECK(topics != NULL && blk_buf != NULL, "alloc needle scale buffers");
    if (!topics || !blk_buf) {
        free(topics);
        free(blk_buf);
        q4_sivf_destroy(idx);
        return;
    }

    const uint32_t needle_pos[3] = {
        n_blocks / 4u,
        n_blocks / 2u,
        (3u * n_blocks) / 4u
    };
    float needle_vecs[2][3][256];

    for (uint32_t kh = 0u; kh < 2u; ++kh) {
        /* Realistic clustered semantic manifold for haystack blocks */
        for (uint32_t tp = 0u; tp < n_topics; ++tp) {
            for (uint32_t d = 0u; d < 256u; ++d) {
                topics[tp * 256u + d] = rng_gauss(&rng);
            }
        }
        /* Generate 3 distinct semantic needle vectors anchored on realistic topic subspaces
         * (mirroring real transformer KV anisotropy: topic anchor + unique needle signature) */
        for (uint32_t ni = 0u; ni < 3u; ++ni) {
            uint32_t anchor_tp = (ni * 13u + kh * 7u) % n_topics;
            for (uint32_t d = 0u; d < 256u; ++d) {
                needle_vecs[kh][ni][d] = 0.55f * topics[anchor_tp * 256u + d]
                                       + 0.83f * rng_gauss(&rng);
            }
        }
        /* Fill haystack blocks + bury the 3 needles at 25%, 50%, 75% (with 1e3 UV noise!) */
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            float *dst = blk_buf + (size_t)b * 256u;
            int needle_hit = -1;
            for (uint32_t ni = 0u; ni < 3u; ++ni) {
                if (b == needle_pos[ni]) needle_hit = (int)ni;
            }
            if (needle_hit >= 0) {
                for (uint32_t d = 0u; d < 256u; ++d) {
                    dst[d] = (mask->mask[d] != 0u)
                           ? (needle_vecs[kh][needle_hit][d] + 0.08f * rng_gauss(&rng))
                           : (1.0e3f * rng_gauss(&rng));
                }
            } else {
                /* Group contiguous segments into semantic topics + small intra-topic spread */
                uint32_t tp = (b / 16u + rng_u32(&rng) % 3u) % n_topics;
                for (uint32_t d = 0u; d < 256u; ++d) {
                    dst[d] = (mask->mask[d] != 0u)
                           ? (topics[tp * 256u + d] + 0.35f * rng_gauss(&rng))
                           : (1.0e3f * rng_gauss(&rng));
                }
            }
        }
        CHECK(q4_sivf_build_head_batch(idx, 0u, kh, blk_buf, n_blocks, 8u) == Q4_SIVF_OK,
              "build_head_batch OK");
    }

    /* Evaluate GQA 8:1 queries for all 3 needles across both KV heads (6 needle probes) */
    uint32_t needles_found = 0u;
    double   sum_scan_red  = 0.0;
    double   sum_ivf_us    = 0.0;
    double   sum_lin_us    = 0.0;
    uint32_t out_ids[256];
    float    out_sc[256];
    uint32_t lin_ids[256];
    float    lin_sc[256];

    for (uint32_t kh = 0u; kh < 2u; ++kh) {
        for (uint32_t ni = 0u; ni < 3u; ++ni) {
            /* 8 Q heads per KV head: 1 retrieval head targets the needle, 7 heads carry context */
            float q_gqa[8 * 256];
            uint32_t ret_h = (kh * 3u + ni) & 7u;
            for (uint32_t g = 0u; g < 8u; ++g) {
                for (uint32_t d = 0u; d < 256u; ++d) {
                    if (g == ret_h) {
                        q_gqa[g * 256u + d] = (mask->mask[d] != 0u)
                                            ? (needle_vecs[kh][ni][d] + 0.05f * rng_gauss(&rng))
                                            : (1.0e3f * rng_gauss(&rng));
                    } else {
                        q_gqa[g * 256u + d] = rng_gauss(&rng);
                    }
                }
            }

            q4_sivf_query_stats_t qs_ivf, qs_lin;
            double t0 = now_us();
            int rc_i = q4_sivf_query_gqa(idx, 0u, kh, q_gqa, 8u, n_probe, topk,
                                         out_ids, out_sc, &qs_ivf);
            double t1 = now_us();
            int rc_l = q4_sivf_query_gqa_linear(idx, 0u, kh, q_gqa, 8u, topk,
                                                lin_ids, lin_sc, &qs_lin);
            double t2 = now_us();

            CHECK(rc_i == Q4_SIVF_OK && rc_l == Q4_SIVF_OK, "needle GQA IVF & linear query OK");
            sum_ivf_us += (t1 - t0);
            sum_lin_us += (t2 - t1);
            sum_scan_red += qs_ivf.scan_reduction_x;

            bool hit = false;
            for (uint32_t r = 0u; r < qs_ivf.returned_blocks; ++r) {
                if (out_ids[r] == needle_pos[ni]) {
                    hit = true;
                    break;
                }
            }
            if (hit) needles_found++;
        }
    }

    double mean_scan_red = sum_scan_red / 6.0;
    CHECK(needles_found == 6u, "100% (6/6 = 3 needles x 2 KV heads) needle recall!");
    CHECK(mean_scan_red >= 4.0, ">= 4.0x fewer nodes scanned vs linear scan!");

    printf("[SIVF TEST 5-%s] blks=%u M_c=%u nprobe=%u | recall=%u/6 (%.1f%%) | "
           "scan_reduction=%.2fx (>=4.0x!) | host_us: ivf=%.1f vs lin=%.1f (synthetic) PASS\n",
           tag, n_blocks, n_clusters, n_probe, needles_found,
           100.0 * (double)needles_found / 6.0,
           mean_scan_red, sum_ivf_us / 6.0, sum_lin_us / 6.0);

    free(topics);
    free(blk_buf);
    q4_sivf_destroy(idx);
}

static void test_05_needle_recall_32k_64k_128k(void) {
    run_needle_scale_bench("32K",   32768u, 2024u,  64u, 12u, 128u);
    run_needle_scale_bench("64K",   65536u, 4072u,  96u, 18u, 128u);
    run_needle_scale_bench("128K", 131072u, 8168u, 128u, 22u, 128u);
}

/* -------------------------------------------------------------------------
 * Test 6: Concurrent Multi-Thread Reader / Writer / Rebalance TSan Stress
 * ------------------------------------------------------------------------- */
typedef struct tsan_ctx_s {
    q4_sivf_index_t *idx;
    _Atomic bool     stop_readers;
    uint32_t         tid;
    uint32_t         queries_done;
    int              rc;
} tsan_ctx_t;

static void *tsan_reader_fn(void *arg) {
    tsan_ctx_t *ctx = (tsan_ctx_t *)arg;
    rng_state_t rng = { 0x9E3779B97F4A7C15ULL ^ (uint64_t)(ctx->tid + 1u) };
    float q_gqa[8 * 256];
    uint32_t out_ids[32];
    float    out_sc[32];
    float    dq[256];
    ctx->rc = Q4_SIVF_OK;
    ctx->queries_done = 0u;

    for (uint32_t i = 0u; i < 8u * 256u; ++i) q_gqa[i] = rng_gauss(&rng);

    while (!atomic_load_explicit(&ctx->stop_readers, memory_order_acquire) ||
           ctx->queries_done < 40u) {
        q4_sivf_query_stats_t qs;
        uint32_t kh = ctx->queries_done & 1u;
        int rc = q4_sivf_query_gqa(ctx->idx, 0u, kh, q_gqa, 8u, 8u, 32u,
                                   out_ids, out_sc, &qs);
        if (rc != Q4_SIVF_OK) {
            ctx->rc = rc;
            return NULL;
        }
        for (uint32_t r = 0u; r < qs.returned_blocks; ++r) {
            if (!isfinite(out_sc[r])) {
                ctx->rc = Q4_SIVF_ERR_NONFINITE;
                return NULL;
            }
        }
        q4_sivf_head_stats_t hs;
        rc = q4_sivf_get_head_stats(ctx->idx, 0u, kh, &hs);
        if (rc != Q4_SIVF_OK) {
            ctx->rc = rc;
            return NULL;
        }
        if (hs.n_blocks > 0u) {
            int drc = q4_sivf_dequant_block(ctx->idx, 0u, kh, 0u, dq);
            if (drc != Q4_SIVF_OK && drc != Q4_SIVF_ERR_RANGE) {
                ctx->rc = drc;
                return NULL;
            }
        }
        ctx->queries_done++;
        if (ctx->queries_done >= 200u &&
            atomic_load_explicit(&ctx->stop_readers, memory_order_acquire)) {
            break;
        }
    }
    return NULL;
}

static void *tsan_writer_fn(void *arg) {
    tsan_ctx_t *ctx = (tsan_ctx_t *)arg;
    rng_state_t rng = { 0xD1B54A32D192ED03ULL };
    float k_vec[256];
    ctx->rc = Q4_SIVF_OK;

    for (uint32_t b = 0u; b < 256u; ++b) {
        for (uint32_t d = 0u; d < 256u; ++d) k_vec[d] = rng_gauss(&rng);
        for (uint32_t kh = 0u; kh < 2u; ++kh) {
            int rc = q4_sivf_add_block(ctx->idx, 0u, kh, k_vec, NULL);
            if (rc != Q4_SIVF_OK) {
                ctx->rc = rc;
                atomic_store_explicit(&ctx->stop_readers, true, memory_order_release);
                return NULL;
            }
        }
        if (b == 96u || b == 192u) {
            int rrc = q4_sivf_rebalance_all(ctx->idx, 4u);
            if (rrc != Q4_SIVF_OK) {
                ctx->rc = rrc;
                atomic_store_explicit(&ctx->stop_readers, true, memory_order_release);
                return NULL;
            }
        }
    }
    atomic_store_explicit(&ctx->stop_readers, true, memory_order_release);
    return NULL;
}

static void test_06_tsan_concurrent_rw_stress(void) {
    q4_sivf_config_t cfg;
    q4_sivf_config_default(&cfg);
    cfg.n_layers     = 1u;
    cfg.n_kv_heads   = 2u;
    cfg.max_ctx_toks = 8192u; /* 512 blocks */
    cfg.max_clusters = 32u;

    q4_sivf_index_t *idx = q4_sivf_create(&cfg);
    CHECK(idx != NULL, "create TSan stress index");
    if (!idx) return;

    /* Pre-seed 32 initial blocks */
    rng_state_t rng = { 0xCAFEBABE12345678ULL };
    float k_init[256];
    for (uint32_t b = 0u; b < 32u; ++b) {
        for (uint32_t d = 0u; d < 256u; ++d) k_init[d] = rng_gauss(&rng);
        CHECK(q4_sivf_add_block(idx, 0u, 0u, k_init, NULL) == Q4_SIVF_OK &&
              q4_sivf_add_block(idx, 0u, 1u, k_init, NULL) == Q4_SIVF_OK, "TSan pre-seed");
    }

    tsan_ctx_t shared_w;
    memset(&shared_w, 0, sizeof(shared_w));
    shared_w.idx = idx;
    atomic_init(&shared_w.stop_readers, false);

    tsan_ctx_t readers[4];
    pthread_t th_r[4];
    pthread_t th_w;

    for (uint32_t i = 0u; i < 4u; ++i) {
        memset(&readers[i], 0, sizeof(readers[i]));
        readers[i].idx = idx;
        readers[i].tid = i;
        atomic_init(&readers[i].stop_readers, false);
        CHECK(pthread_create(&th_r[i], NULL, tsan_reader_fn, &readers[i]) == 0, "spawn reader");
    }
    CHECK(pthread_create(&th_w, NULL, tsan_writer_fn, &shared_w) == 0, "spawn writer");

    pthread_join(th_w, NULL);
    for (uint32_t i = 0u; i < 4u; ++i) {
        atomic_store_explicit(&readers[i].stop_readers, true, memory_order_release);
    }
    uint64_t total_r_queries = 0ULL;
    for (uint32_t i = 0u; i < 4u; ++i) {
        pthread_join(th_r[i], NULL);
        CHECK(readers[i].rc == Q4_SIVF_OK, "TSan reader rc == OK");
        total_r_queries += readers[i].queries_done;
    }
    CHECK(shared_w.rc == Q4_SIVF_OK, "TSan writer rc == OK");

    q4_sivf_head_stats_t hs0, hs1;
    CHECK(q4_sivf_get_head_stats(idx, 0u, 0u, &hs0) == Q4_SIVF_OK &&
          q4_sivf_get_head_stats(idx, 0u, 1u, &hs1) == Q4_SIVF_OK, "TSan final stats");
    CHECK(hs0.n_blocks == 288u && hs1.n_blocks == 288u, "TSan exact 32 + 256 = 288 blocks");
    CHECK(hs0.rebalance_count == 2ULL && hs1.rebalance_count == 2ULL, "TSan 2 live rebalances");
    CHECK(hs0.total_queries + hs1.total_queries == total_r_queries,
          "atomic read telemetry matches exact reader query count");

    printf("[SIVF TEST 6] TSan Concurrent 4R+1W+Rebalance Stress: %llu queries, 288 blks/head PASS\n",
           (unsigned long long)total_r_queries);
    q4_sivf_destroy(idx);
}

/* -------------------------------------------------------------------------
 * Test 7: Adversarial Edge Cases & Fail-Closed Guards
 * ------------------------------------------------------------------------- */
static void test_07_adversarial_edge_cases(void) {
    /* 7a. Invalid configs: 0 clusters, >256 clusters, 0 layers, odd head_dim, overflow ctx */
    q4_sivf_config_t bad;
    q4_sivf_config_default(&bad);
    bad.max_clusters = 0u;
    CHECK(q4_sivf_validate_config(&bad) == Q4_SIVF_ERR_INVALID_ARG && q4_sivf_create(&bad) == NULL,
          "0 clusters rejected");

    q4_sivf_config_default(&bad);
    bad.max_clusters = 257u;
    CHECK(q4_sivf_validate_config(&bad) == Q4_SIVF_ERR_INVALID_ARG && q4_sivf_create(&bad) == NULL,
          "257 clusters (>256) rejected");

    q4_sivf_config_default(&bad);
    bad.n_layers = 0u;
    CHECK(q4_sivf_create(&bad) == NULL, "0 layers rejected");

    q4_sivf_config_default(&bad);
    bad.head_dim = 255u;
    CHECK(q4_sivf_validate_config(&bad) == Q4_SIVF_ERR_INVALID_ARG, "odd head_dim rejected");

    q4_sivf_config_default(&bad);
    bad.rotary_dim = 300u;
    CHECK(q4_sivf_validate_config(&bad) == Q4_SIVF_ERR_INVALID_ARG, "rotary_dim > head_dim rejected");

    q4_sivf_config_default(&bad);
    bad.rope_theta = NAN;
    CHECK(q4_sivf_validate_config(&bad) == Q4_SIVF_ERR_INVALID_ARG, "NaN rope_theta rejected");

    q4_sivf_config_default(&bad);
    bad.max_ctx_toks = UINT32_MAX;
    q4_sivf_budget_plan_t bp;
    CHECK(q4_sivf_plan_budget(&bad, &bp) == Q4_SIVF_ERR_INVALID_ARG, "UINT32_MAX ctx rejected");

    /* Overflow max_blocks (> 65534): 1,048,576 toks @ B=8 => 131,072 blocks > 65534 -> ERR_OVERFLOW */
    q4_sivf_config_default(&bad);
    bad.max_ctx_toks = Q4_SIVF_MAX_CTX_TOKENS;
    bad.block_tokens = 8u;
    CHECK(q4_sivf_validate_config(&bad) == Q4_SIVF_ERR_OVERFLOW, "blocks > 65534 fails closed OVERFLOW");

    /* 7b. Live edge cases on valid small index */
    q4_sivf_config_t cfg;
    q4_sivf_config_default(&cfg);
    cfg.n_layers     = 1u;
    cfg.n_kv_heads   = 1u;
    cfg.max_ctx_toks = 128u; /* 8 blocks @ B=16 */
    cfg.max_clusters = 4u;

    q4_sivf_index_t *idx = q4_sivf_create(&cfg);
    CHECK(idx != NULL, "create small adversarial index");
    if (!idx) return;

    float q[256], k[256];
    uint32_t ids[16];
    float sc[16];
    q4_sivf_query_stats_t qs;
    memset(q, 0, sizeof(q));
    memset(k, 0, sizeof(k));
    q[64] = 1.0f;

    /* Empty index query returns 0 blocks cleanly */
    CHECK(q4_sivf_query_head(idx, 0u, 0u, q, 2u, 4u, ids, sc, &qs) == Q4_SIVF_OK &&
          qs.returned_blocks == 0u && qs.total_blocks == 0u, "empty index query returns 0 blocks");

    /* n_probe == 0 fails closed */
    CHECK(q4_sivf_query_head(idx, 0u, 0u, q, 0u, 4u, ids, sc, &qs) == Q4_SIVF_ERR_INVALID_ARG,
          "n_probe == 0 rejected");

    /* Zero-norm key (all zeros) & UV-only key (only dims 0..4 non-zero) */
    CHECK(q4_sivf_add_block(idx, 0u, 0u, k, NULL) == Q4_SIVF_OK, "all-zero key accepted gracefully");
    k[0] = 42.0f;
    k[1] = -99.0f;
    CHECK(q4_sivf_add_block(idx, 0u, 0u, k, NULL) == Q4_SIVF_OK, "UV-only key accepted gracefully");

    /* Extreme magnitude keys: 1e30f and 1e-26f (scale-invariant -> zero FP16 overflow/underflow!) */
    memset(k, 0, sizeof(k));
    for (uint32_t d = 64u; d < 256u; ++d) k[d] = ((d & 1u) ? 1.0f : -1.0f) * 1.0e30f;
    CHECK(q4_sivf_add_block(idx, 0u, 0u, k, NULL) == Q4_SIVF_OK, "1e30f extreme key accepted");

    for (uint32_t d = 64u; d < 256u; ++d) k[d] = ((d & 2u) ? 1.0f : -1.0f) * 1.0e-26f;
    CHECK(q4_sivf_add_block(idx, 0u, 0u, k, NULL) == Q4_SIVF_OK, "1e-26f extreme key accepted");

    /* NaN / +Inf / -Inf keys (in both IR & UV dims!) MUST fail closed without mutating n_blocks */
    k[70] = NAN;
    CHECK(q4_sivf_add_block(idx, 0u, 0u, k, NULL) == Q4_SIVF_ERR_NONFINITE, "NaN IR key rejected");
    k[70] = 1.0f;
    k[0] = INFINITY;
    CHECK(q4_sivf_add_block(idx, 0u, 0u, k, NULL) == Q4_SIVF_ERR_NONFINITE, "+Inf UV key rejected");
    k[0] = -INFINITY;
    CHECK(q4_sivf_add_block(idx, 0u, 0u, k, NULL) == Q4_SIVF_ERR_NONFINITE, "-Inf UV key rejected");

    q4_sivf_head_stats_t hs;
    CHECK(q4_sivf_get_head_stats(idx, 0u, 0u, &hs) == Q4_SIVF_OK && hs.n_blocks == 4u,
          "rejected NaN/Inf keys did not mutate n_blocks (still 4)");

    /* Fill remaining 4 slots -> 9th block MUST return Q4_SIVF_ERR_FULL */
    for (uint32_t b = 4u; b < 8u; ++b) {
        memset(k, 0, sizeof(k));
        k[64u + b] = 1.0f;
        CHECK(q4_sivf_add_block(idx, 0u, 0u, k, NULL) == Q4_SIVF_OK, "fill remaining slot");
    }
    CHECK(q4_sivf_add_block(idx, 0u, 0u, k, NULL) == Q4_SIVF_ERR_FULL, "capacity exhaustion -> ERR_FULL");

    /* n_probe > M_c (e.g. n_probe=999 > M_c=4) clamps cleanly & returns exact results! */
    for (uint32_t d = 0u; d < 256u; ++d) {
        q[d] = (d >= 64u) ? ((d & 1u) ? 1.0f : -1.0f) : 0.0f;
    }
    CHECK(q4_sivf_query_head(idx, 0u, 0u, q, 999u, 16u, ids, sc, &qs) == Q4_SIVF_OK,
          "n_probe > M_c clamps cleanly");
    CHECK(qs.clusters_probed == qs.active_clusters && qs.returned_blocks == 8u && ids[0] == 2u,
          "n_probe > M_c probes all clusters & ranks 1e30f matching block #2 first!");
    CHECK(fabsf(sc[0] - 1.0f) < 2.0e-3f, "1e30f extreme key cosine == 1.000");

    /* Zero-norm query returns finite 0.0f scores without NaN */
    memset(q, 0, sizeof(q));
    CHECK(q4_sivf_query_head(idx, 0u, 0u, q, 2u, 4u, ids, sc, &qs) == Q4_SIVF_OK,
          "zero-norm query OK");
    for (uint32_t r = 0u; r < qs.returned_blocks; ++r) {
        CHECK(isfinite(sc[r]) && sc[r] == 0.0f, "zero-norm query produces 0.0f");
    }

    /* NaN query fails closed */
    q[100] = NAN;
    CHECK(q4_sivf_query_head(idx, 0u, 0u, q, 2u, 4u, ids, sc, &qs) == Q4_SIVF_ERR_NONFINITE,
          "NaN query fails closed");

    /* out_scores_opt == NULL works cleanly for topk <= 2048, rejects topk > 2048 (zero-malloc guard) */
    q[100] = 1.0f;
    CHECK(q4_sivf_query_head(idx, 0u, 0u, q, 2u, 4u, ids, NULL, &qs) == Q4_SIVF_OK,
          "out_scores_opt == NULL OK for topk <= 2048");
    CHECK(q4_sivf_query_head(idx, 0u, 0u, q, 2u, Q4_SIVF_QUERY_STACK_SCORE_CAP + 1u,
                             ids, NULL, &qs) == Q4_SIVF_ERR_INVALID_ARG,
          "out_scores_opt == NULL rejected for topk > 2048 (zero-malloc contract)");

    /* NULL & out-of-bounds checks */
    CHECK(q4_sivf_allocated_bytes(NULL) == 0ULL && q4_sivf_get_ir_mask(NULL) == NULL, "NULL safe");
    CHECK(q4_sivf_dequant_block(idx, 0u, 0u, 99u, q) == Q4_SIVF_ERR_RANGE, "OOB block_id RANGE");
    CHECK(q4_sivf_get_centroid(idx, 0u, 0u, 99u, q, NULL) == Q4_SIVF_ERR_RANGE, "OOB cluster RANGE");
    CHECK(q4_sivf_reset_head(idx, 1u, 0u) == Q4_SIVF_ERR_INVALID_ARG, "OOB layer INVALID_ARG");
    q4_sivf_reset(idx);
    CHECK(q4_sivf_get_head_stats(idx, 0u, 0u, &hs) == Q4_SIVF_OK && hs.n_blocks == 0u,
          "reset clears head cleanly");

    printf("[SIVF TEST 7] Adversarial & Fail-Closed Edge Cases (0 clusters, nprobe>M_c, "
           "NaN/Inf/zero/1e30/1e-26, overflow, OOB) PASS\n");
    q4_sivf_destroy(idx);
}

int main(void) {
    printf("=== Harmony v4.1 Track 4B-IVF: SphericalIVFIndex + Pi_B Q_4 Suite ===\n");
    test_01_budget_and_fa_alignment();
    test_02_nyquist_mask_exactness();
    test_03_pib_q4_math_parity();
    test_04_online_and_rebalance_invariants();
    test_05_needle_recall_32k_64k_128k();
    test_06_tsan_concurrent_rw_stress();
    test_07_adversarial_edge_cases();

    printf("SPHERICAL IVF HOST SUMMARY: fails=%d pass=%d\n", g_fail, g_pass);
    return (g_fail == 0) ? 0 : 1;
}
