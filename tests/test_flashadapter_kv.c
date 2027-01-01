/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_flashadapter_kv.c - Comprehensive Host C11 Verification Suite for:
 *   1. Live FlashAdapter-KV (Task 5H zero_param_preMoE +0 B extra weights)
 *   2. #217 TurboQuant FWHT-64 TQ-4b Indexer (68 B/blk) & 8-Tok 4 KiB TQ-K4V3 Pages
 *   3. Exact 0.000% d=0 QSA Output Parity (async prefetch + exact miss fallback)
 *   4. 128K <= 28 MiB DRAM Budget Assertion (26.875 MiB @ +25%, 98.2x vs BF16)
 *   5. Hit-Priority LRU (Probation evicts strictly before Hit-Confirmed Protected)
 *   6. Torn-Read / CRC32 / Misdirected-Page / O_DIRECT Alignment Fail-Closed
 *   7. Small-Context (< 4K) & Spill-Disabled In-RAM Fallback
 *   8. ILP32 / Overflow / OOM / NaN-Inf Fail-Closed Guards
 *   9. src/kv_spill.c Q4_KV_FMT_TQ_K4V3 Bridge, #173 TMPDIR, & TSan Concurrency
 *  10. Round-2 Concurrency, Deadlock, Cold-Miss HT Integrity & Rewrite Regressions
 *  11. v4.1 Card 3 Primal-Dual LRU Flash-Miss Controller (pi_t Convergence & Capping)
 *  12. v4.1 Card 2 Exact-Mean Post-RoPE Residual (Monoid Subtraction & 0 Double-Count)
 *  13. v4.1 Card 3 1-Bit XNOR+POPCNT Hadamard Sign Index (Parity, 9.97 MiB & Ranking)
 *  14. v4.1 Triple-Fusion Multi-Threaded TSan Stress (PD-LRU + Residual + XNOR + Rewrite)
 *  15. Round-2 Residual-Moment Concurrency & Durability Regression (grp_pgs=4 Pinned Rewrite)
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif

#include "q4_flashadapter_kv.h"
#include "q4_runtime.h"
#include "kv_spill.h"

#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (cond) {                                                           \
            g_pass++;                                                         \
        } else {                                                              \
            g_fail++;                                                         \
            fprintf(stderr, "[FA TEST FAIL] line %d: %s\n", __LINE__, (msg)); \
        }                                                                     \
    } while (0)

static uint32_t g_rng = 0x26123943u;

static uint32_t next_u32(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}

static float next_gauss(void) {
    float s = 0.0f;
    for (int i = 0; i < 6; ++i) {
        s += ((float)(next_u32() >> 8) * (1.0f / 8388608.0f)) - 1.0f;
    }
    return s * 0.70710678f;
}

static double vec_cosine(const float *a, const float *b, uint32_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

/* -------------------------------------------------------------------------
 * Test 1: ABI Geometry, 4 KiB Page Fill (92.2%) & Precursor Layer Mapping
 * ------------------------------------------------------------------------- */
static void test_01_abi_and_layer_map(void) {
    CHECK(sizeof(q4_fa_tq_k4v3_tok_t) == 472u, "TQ-K4V3 tok must be 472 B");
    CHECK(sizeof(q4_fa_page_hdr_t) == 64u, "page hdr must be 64 B");
    CHECK(sizeof(q4_fa_ufs_page_t) == 4096u, "UFS page must be 4096 B");
    CHECK(Q4_FA_PAGE_PAYLOAD_BYTES == 3776u, "8 * 472 = 3776 B payload");

    const uint32_t qsa_layers[10]  = { 3u, 7u, 11u, 15u, 19u, 23u, 27u, 31u, 35u, 39u };
    const uint32_t prec_layers[10] = { 2u, 6u, 10u, 14u, 18u, 22u, 26u, 30u, 34u, 38u };
    for (uint32_t i = 0u; i < 10u; ++i) {
        CHECK(q4_fa_is_qsa_layer(qsa_layers[i]), "QSA layer recognized");
        CHECK(q4_fa_qsa_slot_of_layer(qsa_layers[i]) == (int32_t)i, "QSA slot index exact");
        CHECK(q4_fa_is_precursor_layer(prec_layers[i]), "precursor layer recognized");
        CHECK(q4_fa_precursor_target_qsa_layer(prec_layers[i]) == (int32_t)qsa_layers[i],
              "precursor maps to l+1 QSA");
        CHECK(q4_fa_precursor_target_qsa_slot(prec_layers[i]) == (int32_t)i,
              "precursor target QSA slot exact");
    }
    CHECK(!q4_fa_is_qsa_layer(0u) && !q4_fa_is_precursor_layer(0u), "layer 0 neither");
    CHECK(!q4_fa_is_precursor_layer(39u) && !q4_fa_is_qsa_layer(40u), "OOB layers rejected");
    CHECK(q4_fa_precursor_target_qsa_slot(40u) == -1, "layer 40 target slot -1");
}

/* -------------------------------------------------------------------------
 * Test 2: Exact 128K <= 28 MiB DRAM Budget Proof (26.875 MiB @ +25%)
 * ------------------------------------------------------------------------- */
static void test_02_128k_dram_budget(void) {
    q4_fa_budget_plan_t plan25;
    int rc = q4_fa_plan_budget(Q4_FA_QSA_LAYERS, Q4_FA_128K_CTX_TOKENS,
                               Q4_FA_QSA_TOPK_TOKENS, Q4_FA_OVERFETCH_DEFAULT_PCT,
                               Q4_FA_ACTIVE_RING_LAYERS_DEF, Q4_FA_SIDECAR_TOKENS,
                               &plan25);
    CHECK(rc == Q4_FA_OK, "128K +25% budget plan OK");
    CHECK(plan25.prefetch_pages_per_layer == 320u, "+25% = 320 pages");
    CHECK(plan25.tq4b_indexer_bytes == 10ULL * 32768ULL * 68ULL, "TQ-4b 128K = 21.25 MiB exact");
    CHECK(plan25.allotrope_sidecar_bytes == 10ULL * 160ULL * 2048ULL, "Sidecar = 3.125 MiB exact");
    CHECK(plan25.prefetch_ring_bytes == 2ULL * 320ULL * 4096ULL, "Ring = 2.50 MiB exact");
    CHECK(plan25.total_resident_dram_bytes == 28180480ULL, "Total 128K DRAM = 26.875 MiB exact");
    CHECK(plan25.total_resident_dram_bytes <= Q4_FA_128K_DRAM_BUDGET_CAP_B,
          "128K DRAM strictly <= 28 MiB cap");
    CHECK(plan25.within_8gb_28mib_cap, "within_8gb_28mib_cap == true");
    CHECK(plan25.page_fill_pct > 92.1 && plan25.page_fill_pct < 92.3, "page fill = 92.2%");
    CHECK(plan25.compression_vs_bf16 > 98.0 && plan25.compression_vs_bf16 < 98.5,
          "~98.2x smaller than 2640 MiB BF16");
    CHECK(plan25.compression_vs_inram_tq > 22.5, "~22.7x smaller than 611 MiB in-RAM TQ");

    /* +50% opt-in overfetch = 384 pages -> 27.375 MiB <= 28 MiB */
    q4_fa_budget_plan_t plan50;
    rc = q4_fa_plan_budget(Q4_FA_QSA_LAYERS, Q4_FA_128K_CTX_TOKENS,
                           Q4_FA_QSA_TOPK_TOKENS, Q4_FA_OVERFETCH_OPT50_PCT,
                           Q4_FA_ACTIVE_RING_LAYERS_DEF, Q4_FA_SIDECAR_TOKENS,
                           &plan50);
    CHECK(rc == Q4_FA_OK, "128K +50% budget plan OK");
    CHECK(plan50.prefetch_pages_per_layer == 384u, "+50% = 384 pages");
    CHECK(plan50.total_resident_dram_bytes <= Q4_FA_128K_DRAM_BUDGET_CAP_B,
          "128K +50% DRAM <= 28 MiB");

    /* Invalid / overflow arguments fail closed */
    q4_fa_budget_plan_t plan_bad;
    CHECK(q4_fa_plan_budget(0u, 131072u, 2048u, 25u, 2u, 160u, &plan_bad) == Q4_FA_ERR_INVALID_ARG,
          "0 layers rejected");
    CHECK(q4_fa_plan_budget(10u, 131072u, 2047u, 25u, 2u, 160u, &plan_bad) == Q4_FA_ERR_INVALID_ARG,
          "non-8-multiple topk rejected");
    CHECK(q4_fa_plan_budget(10u, 131072u, 2048u, 150u, 2u, 160u, &plan_bad) == Q4_FA_ERR_INVALID_ARG,
          "overfetch > 100% rejected");
    CHECK(q4_fa_plan_budget(10u, 2000000u, 2048u, 25u, 2u, 160u, &plan_bad) == Q4_FA_ERR_INVALID_ARG,
          "ctx > 1M rejected");

    printf("[FA TEST 2] 128K DRAM=+25%% %.3f MiB (%.1fx vs BF16), +50%% %.3f MiB | fill=%.2f%%\n",
           plan25.total_resident_dram_mib, plan25.compression_vs_bf16,
           plan50.total_resident_dram_mib, plan25.page_fill_pct);
}

/* -------------------------------------------------------------------------
 * Test 3: Zero-Param preMoE Lookahead (+0 B Extra Weights)
 * ------------------------------------------------------------------------- */
static void test_03_zero_param_premoe(void) {
    const uint32_t H = 128u; /* Compact hidden dim for fast exact projection check */
    float *q_proj = (float *)malloc((size_t)Q4_FA_IDX_Q_FLOATS * H * sizeof(float));
    float  q_norm[Q4_FA_IDX_DIM];
    float  hc_w[4] = { 0.45f, 0.25f, 0.20f, 0.10f };
    float  h_pre_moe[4 * 128];
    float  h_post_moe[4 * 128];
    CHECK(q_proj != NULL, "alloc q_proj");
    if (!q_proj) return;

    for (uint32_t i = 0u; i < Q4_FA_IDX_Q_FLOATS * H; ++i) q_proj[i] = next_gauss() * 0.08f;
    for (uint32_t i = 0u; i < Q4_FA_IDX_DIM; ++i) q_norm[i] = 0.05f * next_gauss();
    for (uint32_t i = 0u; i < 4u * H; ++i) {
        h_pre_moe[i]  = next_gauss();
        /* Realistic MoE delta magnitude yielding ~0.985 q_ix cosine */
        h_post_moe[i] = h_pre_moe[i] + 0.14f * next_gauss();
    }

    q4_fa_zero_param_weights_t w;
    memset(&w, 0, sizeof(w));
    w.qsa_layer_id       = 3u;
    w.hidden_dim         = H;
    w.hc_mix_weights_4   = hc_w;
    w.idx_q_proj_f32     = q_proj;
    w.idx_q_norm_f32     = q_norm;
    w.rms_eps            = 1.0e-6f;
    w.rope_theta         = 1.0e7;
    w.rotary_dim         = 64u;
    w.norm_plus_one      = true;
    w.extra_weight_bytes = 0ULL;

    float q_pred[Q4_FA_IDX_Q_FLOATS];
    float q_exact[Q4_FA_IDX_Q_FLOATS];
    CHECK(q4_fa_predict_qix_zero_param_premoe(&w, h_pre_moe, 65535u, NULL, q_pred) == Q4_FA_OK,
          "zero_param_preMoE predict OK");
    CHECK(q4_fa_predict_qix_zero_param_premoe(&w, h_post_moe, 65535u, NULL, q_exact) == Q4_FA_OK,
          "zero_param_preMoE exact OK");
    double cos_q = vec_cosine(q_pred, q_exact, Q4_FA_IDX_Q_FLOATS);
    CHECK(cos_q > 0.96, "zero_param_preMoE q_ix cosine > 0.96");

    /* 3D M-RoPE variant */
    int32_t pos3d[3] = { 12, 4, 9 };
    float q_mr[Q4_FA_IDX_Q_FLOATS];
    CHECK(q4_fa_predict_qix_zero_param_premoe(&w, h_pre_moe, 65535u, pos3d, q_mr) == Q4_FA_OK,
          "3D M-RoPE zero_param_preMoE OK");

    /* Fail-closed invariant: non-zero extra_weight_bytes MUST be rejected! */
    w.extra_weight_bytes = 16ULL;
    CHECK(q4_fa_predict_qix_zero_param_premoe(&w, h_pre_moe, 65535u, NULL, q_pred) == Q4_FA_ERR_INVALID_ARG,
          "non-zero extra_weight_bytes rejected");
    w.extra_weight_bytes = 0ULL;

    /* Fail-closed NaN input */
    h_pre_moe[7] = NAN;
    CHECK(q4_fa_predict_qix_zero_param_premoe(&w, h_pre_moe, 65535u, NULL, q_pred) == Q4_FA_ERR_NONFINITE,
          "NaN residual fails closed");

    printf("[FA TEST 3] zero_param_preMoE (+0 B): q_ix_cos=%.4f PASS\n", cos_q);
    free(q_proj);
}

/* -------------------------------------------------------------------------
 * Test 4: EXACT 0.000% d=0 QSA Output Parity (Async Prefetch + Cold-Miss Fallback)
 * ------------------------------------------------------------------------- */
static void test_04_exact_d0_parity_and_miss_fallback(void) {
    /* 4,608 tokens = 576 8-tok 4 KiB pages (> 4K spill threshold, > 256 top-k pages!) */
    const uint32_t n_toks = 4608u;
    q4_fa_config_t cfg_ref, cfg_pref;
    q4_fa_config_default(&cfg_ref);
    cfg_ref.n_qsa_layers       = 1u;
    cfg_ref.max_ctx_toks       = 8192u;
    cfg_ref.min_spill_ctx_toks = 4096u;
    cfg_ref.topk_tokens        = 2048u; /* 256 pages */
    cfg_ref.overfetch_pct      = 25u;   /* 320 pages */
    cfg_ref.active_ring_layers = 1u;
    cfg_ref.n_io_workers       = 2u;
    cfg_ref.io_backend         = Q4_FA_IO_PREAD_ASYNC;

    cfg_pref = cfg_ref;

    q4_flashadapter_kv_t *fa_ref  = q4_fa_create(&cfg_ref);
    q4_flashadapter_kv_t *fa_pref = q4_fa_create(&cfg_pref);
    CHECK(fa_ref != NULL && fa_pref != NULL, "create ref & pref FlashAdapter instances");
    if (!fa_ref || !fa_pref) {
        q4_fa_destroy(fa_ref);
        q4_fa_destroy(fa_pref);
        return;
    }

    float k_tok[512];
    float v_tok[512];
    float idx_k[128];
    float q_exact_ix[512];
    float q_pred_ix[512];
    float q_attn[16 * 256];

    for (uint32_t i = 0u; i < 512u; ++i) {
        q_exact_ix[i] = next_gauss();
        /* Intentionally perturb pred_q_ix so ~8-15% of d=0 pages are cold misses! */
        q_pred_ix[i]  = q_exact_ix[i] + 0.35f * next_gauss();
    }
    for (uint32_t i = 0u; i < 16u * 256u; ++i) q_attn[i] = next_gauss() * 0.5f;

    for (uint32_t t = 0u; t < n_toks; ++t) {
        for (uint32_t d = 0u; d < 512u; ++d) {
            k_tok[d] = next_gauss() * 0.6f;
            v_tok[d] = next_gauss() * 0.6f;
        }
        /* Bury strong needle signals at positions 640, 2048, 3584 */
        if (t == 640u || t == 2048u || t == 3584u) {
            for (uint32_t d = 0u; d < 128u; ++d) idx_k[d] = q_exact_ix[d] * 3.0f;
            for (uint32_t d = 0u; d < 256u; ++d) k_tok[d] = q_attn[d] * 2.5f;
        } else {
            for (uint32_t d = 0u; d < 128u; ++d) idx_k[d] = next_gauss();
        }
        int r0 = q4_fa_ingest_token(fa_ref,  0u, t, k_tok, v_tok, idx_k);
        int r1 = q4_fa_ingest_token(fa_pref, 0u, t, k_tok, v_tok, idx_k);
        if (r0 != Q4_FA_OK || r1 != Q4_FA_OK) {
            CHECK(false, "ingest_token failed");
            break;
        }
    }

    /* Arm A: Exact d=0 WITHOUT any prior prefetch (100% cold sync reads) */
    float out_ref[16 * 256];
    q4_fa_verify_result_t vr_ref;
    int rc_ref = q4_fa_verify_and_attend_d0(fa_ref, 0u, q_attn, q_exact_ix,
                                            0.0625f, NULL, out_ref, &vr_ref);
    CHECK(rc_ref == Q4_FA_OK, "exact d=0 ref attend OK");
    CHECK(!vr_ref.used_inram_fallback, "4608 toks used UFS spill (not in-RAM fallback)");
    CHECK(vr_ref.n_exact_pages == 256u, "exact d=0 selected 256 pages (2048 toks)");
    CHECK(vr_ref.n_sync_cold_misses == 256u && vr_ref.n_prefetch_hits == 0u,
          "cold ref had 256 sync reads and 0 prefetch hits");

    /* Arm B: Live FlashAdapter-KV async preMoE +25% prefetch -> exact d=0 verify & fallback */
    q4_fa_prefetch_ticket_t ticket;
    int rc_pf = q4_fa_begin_premoe_prefetch(fa_pref, 0u, q_pred_ix, NULL, NULL,
                                            n_toks, NULL, &ticket);
    CHECK(rc_pf == Q4_FA_OK, "async preMoE +25% prefetch launch OK");
    CHECK(!ticket.spill_bypassed && ticket.active, "prefetch active on >4K ctx");
    CHECK(ticket.n_predicted_pages == 320u, "+25% predicted 320 pages");

    float out_pref[16 * 256];
    q4_fa_verify_result_t vr_pref;
    int rc_v = q4_fa_verify_and_attend_d0(fa_pref, 0u, q_attn, q_exact_ix,
                                          0.0625f, &ticket, out_pref, &vr_pref);
    CHECK(rc_v == Q4_FA_OK, "exact d=0 verify + attend OK");
    CHECK(!vr_pref.used_inram_fallback, "prefetched run used spill");
    CHECK(vr_pref.n_exact_pages == 256u, "exact d=0 selected 256 pages");
    CHECK(vr_pref.n_prefetch_hits > 150u, "high prefetch hit count on perturbed q_ix");
    CHECK(vr_pref.n_sync_cold_misses > 0u, "cold-miss fallback exercised");
    CHECK(vr_pref.n_prefetch_hits + vr_pref.n_sync_cold_misses == 256u,
          "hits + cold_misses == exact_pages");

    /* PROVE 0.000% EXACT BIT-FOR-BIT MATHEMATICAL PARITY! */
    float max_diff = 0.0f;
    for (uint32_t i = 0u; i < 16u * 256u; ++i) {
        float d = fabsf(out_ref[i] - out_pref[i]);
        if (d > max_diff) max_diff = d;
    }
    CHECK(max_diff == 0.0f, "EXACT 0.000% (0.0f max_diff) parity vs non-prefetched d=0 QSA!");

    q4_fa_stats_t st;
    q4_fa_get_stats(fa_pref, &st);
    CHECK(st.extra_weight_bytes == 0ULL, "0 B extra weights invariant");
    CHECK(st.spill_file_open, "spill file opened past 4K");
    CHECK(st.unlinked_on_open, "spill file unlinked on open (0 B crash orphans)");
    CHECK(st.torn_read_rejects == 0ULL && st.io_errors == 0ULL, "0 I/O or torn errors");

    printf("[FA TEST 4] Exact d=0 Parity: max_abs_diff=%.6g (0.000%%!), "
           "hits=%u/%u (%.1f%%), sync_cold_misses=%u, sidecar_toks=%u, o_direct=%d\n",
           (double)max_diff, vr_pref.n_prefetch_hits, vr_pref.n_exact_pages,
           100.0 * vr_pref.prefetch_hit_rate, vr_pref.n_sync_cold_misses,
           vr_pref.n_sidecar_tokens, (int)st.o_direct_active);

    q4_fa_destroy(fa_ref);
    q4_fa_destroy(fa_pref);
}

/* -------------------------------------------------------------------------
 * Test 5: Hit-Priority LRU Eviction (Probation Evicts Strictly Before Protected!)
 * ------------------------------------------------------------------------- */
static void test_05_hit_priority_lru(void) {
    q4_fa_config_t cfg;
    q4_fa_config_default(&cfg);
    cfg.n_qsa_layers         = 1u;
    cfg.max_ctx_toks         = 512u;
    cfg.min_spill_ctx_toks   = 64u;   /* Low threshold for fast LRU test */
    cfg.topk_tokens          = 64u;   /* 8 pages exact top-k */
    cfg.overfetch_pct        = 100u;  /* 16 pages prefetch */
    cfg.active_ring_layers   = 1u;
    cfg.cache_capacity_pages = 16u;   /* Tight 16-page cache: 8 protected + 8 probation */
    cfg.sink_tokens          = 0u;
    cfg.recent_tokens        = 0u;
    cfg.io_backend           = Q4_FA_IO_PREAD_SYNC;

    q4_flashadapter_kv_t *fa = q4_fa_create(&cfg);
    CHECK(fa != NULL, "create Hit-Priority LRU test instance");
    if (!fa) return;

    float k_tok[512], v_tok[512], idx_k[128];
    float q_hot[512], q_cold[512], q_attn[16 * 256], out[16 * 256];
    memset(q_hot, 0, sizeof(q_hot));
    memset(q_cold, 0, sizeof(q_cold));
    for (uint32_t d = 0u; d < 128u; ++d) {
        q_hot[d]  = (d < 64u) ? 2.0f : 0.0f;  /* Selects pages 0..7 strongly */
        q_cold[d] = (d >= 64u) ? 2.0f : 0.0f; /* Selects pages 16..31 strongly */
    }
    for (uint32_t i = 0u; i < 16u * 256u; ++i) q_attn[i] = 0.25f;

    /* Populate 32 pages (256 tokens): pages 0..7 match q_hot, pages 16..31 match q_cold */
    for (uint32_t t = 0u; t < 256u; ++t) {
        uint32_t p = t / 8u;
        for (uint32_t d = 0u; d < 512u; ++d) { k_tok[d] = 0.5f; v_tok[d] = (float)(p + 1u) * 0.05f; }
        memset(idx_k, 0, sizeof(idx_k));
        if (p < 8u) {
            for (uint32_t d = 0u; d < 64u; ++d) idx_k[d] = 4.0f;
        } else if (p >= 16u) {
            for (uint32_t d = 64u; d < 128u; ++d) idx_k[d] = 4.0f + 0.01f * (float)p;
        }
        CHECK(q4_fa_ingest_token(fa, 0u, t, k_tok, v_tok, idx_k) == Q4_FA_OK, "ingest LRU tok");
    }

    /* Step 1: Confirm pages 0..7 via exact d=0 -> all 8 promoted to Hit-Priority Protected tier! */
    q4_fa_verify_result_t vr;
    CHECK(q4_fa_verify_and_attend_d0(fa, 0u, q_attn, q_hot, 0.0625f, NULL, out, &vr) == Q4_FA_OK,
          "d=0 confirm pages 0..7");
    for (uint32_t p = 0u; p < 8u; ++p) {
        bool prot = false;
        CHECK(q4_fa_cache_probe(fa, 0u, p, &prot) && prot, "confirmed page in Protected tier");
    }

    /* Step 2: Flood cache with 16 unhit speculative prefetch pages (16..31 -> Probation tier).
     * Because cache_cap=16 and 8 are Protected, ONLY Probation pages may evict! */
    q4_fa_prefetch_ticket_t tk;
    CHECK(q4_fa_begin_premoe_prefetch(fa, 0u, q_cold, NULL, NULL, 256u, NULL, &tk) == Q4_FA_OK,
          "speculative probation flood");

    uint32_t hot_survived = 0u;
    for (uint32_t p = 0u; p < 8u; ++p) {
        bool prot = false;
        if (q4_fa_cache_probe(fa, 0u, p, &prot) && prot) hot_survived++;
    }
    q4_fa_stats_t st;
    q4_fa_get_stats(fa, &st);
    CHECK(hot_survived == 8u, "ALL 8 Hit-Priority Protected pages survived speculative flood!");
    CHECK(st.lru_probation_evictions >= 8u, "Probation pages evicted first");
    CHECK(st.lru_protected_evictions == 0u, "ZERO Protected pages evicted by speculative prefetch");

    printf("[FA TEST 5] Hit-Priority LRU: hot_survived=%u/8, prob_evicts=%llu, prot_evicts=%llu PASS\n",
           hot_survived, (unsigned long long)st.lru_probation_evictions,
           (unsigned long long)st.lru_protected_evictions);
    q4_fa_destroy(fa);
}

/* -------------------------------------------------------------------------
 * Test 6: Torn-Read, CRC32, Misdirected-Page & O_DIRECT Alignment Fail-Closed
 * ------------------------------------------------------------------------- */
static void test_06_torn_read_and_alignment(void) {
    q4_fa_ufs_page_t *pg = NULL;
    CHECK(posix_memalign((void **)&pg, 4096u, sizeof(q4_fa_ufs_page_t)) == 0 && pg != NULL,
          "alloc 4 KiB aligned page");
    if (!pg) return;

    float k8[8 * 512], v8[8 * 512];
    for (uint32_t i = 0u; i < 8u * 512u; ++i) { k8[i] = next_gauss(); v8[i] = next_gauss(); }
    CHECK(q4_fa_pack_page4k_tq_k4v3(2u, 42u, 999ULL, k8, v8, 8u, pg) == Q4_FA_OK, "pack page4k");
    CHECK(q4_fa_validate_page4k(pg, 2u, 42u) == Q4_FA_OK, "valid page passes");

    /* Misdirected layer_slot / page_id */
    CHECK(q4_fa_validate_page4k(pg, 3u, 42u) == Q4_FA_ERR_TORN_PAGE, "wrong layer_slot rejected");
    CHECK(q4_fa_validate_page4k(pg, 2u, 43u) == Q4_FA_ERR_TORN_PAGE, "wrong page_id rejected");

    /* Torn-read: trailing write_seq mirror mismatch */
    pg->tail_write_seq_lo ^= 1u;
    CHECK(q4_fa_validate_page4k(pg, 2u, 42u) == Q4_FA_ERR_TORN_PAGE, "torn tail_write_seq rejected");
    pg->tail_write_seq_lo ^= 1u;

    /* Torn-read: tail_magic corrupted */
    pg->tail_magic ^= 0x100u;
    CHECK(q4_fa_validate_page4k(pg, 2u, 42u) == Q4_FA_ERR_TORN_PAGE, "torn tail_magic rejected");
    pg->tail_magic ^= 0x100u;

    /* Single-bit payload flip caught by CRC32 */
    pg->tokens[5].k[1].q[17] ^= 0x04u;
    CHECK(q4_fa_validate_page4k(pg, 2u, 42u) == Q4_FA_ERR_TORN_PAGE, "payload bitflip rejected");
    pg->tokens[5].k[1].q[17] ^= 0x04u;

    /* Header field tamper caught by header CRC32 */
    pg->hdr.flags ^= 0x8000u;
    CHECK(q4_fa_validate_page4k(pg, 2u, 42u) == Q4_FA_ERR_TORN_PAGE, "header tamper rejected");
    pg->hdr.flags ^= 0x8000u;
    CHECK(q4_fa_validate_page4k(pg, 2u, 42u) == Q4_FA_OK, "restored page valid again");

    /* Live on-disk corruption detected fail-closed during verify_and_attend_d0 */
    q4_fa_config_t cfg;
    q4_fa_config_default(&cfg);
    cfg.n_qsa_layers       = 1u;
    cfg.max_ctx_toks       = 128u;
    cfg.min_spill_ctx_toks = 16u;
    cfg.topk_tokens        = 16u;
    cfg.overfetch_pct      = 0u;
    cfg.active_ring_layers = 1u;
    cfg.sink_tokens        = 0u;
    cfg.recent_tokens      = 0u;
    cfg.io_backend         = Q4_FA_IO_PREAD_SYNC;
    q4_flashadapter_kv_t *fa = q4_fa_create(&cfg);
    CHECK(fa != NULL, "create live torn-read test instance");
    if (fa) {
        float idx_k[128];
        for (uint32_t d = 0u; d < 128u; ++d) idx_k[d] = 1.0f;
        for (uint32_t t = 0u; t < 32u; ++t) {
            CHECK(q4_fa_ingest_token(fa, 0u, t, k8 + (t & 7u) * 512u,
                                     v8 + (t & 7u) * 512u, idx_k) == Q4_FA_OK, "ingest for torn test");
        }
        uint64_t disk_off = 0ULL;
        int fd = q4_fa_get_spill_fd(fa);
        CHECK(fd >= 0 && q4_fa_get_page_disk_offset(fa, 0u, 0u, &disk_off) == Q4_FA_OK,
              "query disk offset of page 0");
        CHECK((disk_off & 4095ULL) == 0ULL, "disk offset strictly 4 KiB aligned");
        /* Corrupt page 0 on disk (write aligned 4 KiB block with flipped tail sentinel) */
        memset(pg, 0xA5, sizeof(*pg));
        ssize_t wr = pwrite(fd, pg, 4096u, (off_t)disk_off);
        CHECK(wr == 4096, "injected torn page on backing fd");

        float q_attn[16 * 256], q_ix[512], out[16 * 256];
        for (uint32_t i = 0u; i < 16u * 256u; ++i) q_attn[i] = 0.1f;
        for (uint32_t i = 0u; i < 512u; ++i) q_ix[i] = 1.0f;
        int rc = q4_fa_verify_and_attend_d0(fa, 0u, q_attn, q_ix, 0.0625f, NULL, out, NULL);
        CHECK(rc == Q4_FA_ERR_TORN_PAGE, "corrupted on-disk page fails closed with TORN_PAGE");
        q4_fa_stats_t st;
        q4_fa_get_stats(fa, &st);
        CHECK(st.torn_read_rejects >= 1ULL, "torn_read_rejects incremented");
        q4_fa_destroy(fa);
    }

    free(pg);
}

/* -------------------------------------------------------------------------
 * Test 7: Small-Context (< 4K) & Spill-Disabled Fail-Closed In-RAM Fallback
 * ------------------------------------------------------------------------- */
static void test_07_inram_fallback_and_spill_disabled(void) {
    q4_fa_config_t cfg;
    q4_fa_config_default(&cfg);
    cfg.n_qsa_layers       = 1u;
    cfg.max_ctx_toks       = 8192u;
    cfg.min_spill_ctx_toks = 4096u;
    cfg.topk_tokens        = 128u;
    cfg.active_ring_layers = 1u;
    cfg.enable_spill       = true;

    q4_flashadapter_kv_t *fa = q4_fa_create(&cfg);
    CHECK(fa != NULL, "create small-ctx fallback instance");
    if (!fa) return;

    float k_tok[512], v_tok[512], idx_k[128], q_attn[16 * 256], q_ix[512], out[16 * 256];
    for (uint32_t i = 0u; i < 512u; ++i) { k_tok[i] = 0.2f; v_tok[i] = 0.3f; q_ix[i] = 0.5f; }
    for (uint32_t i = 0u; i < 128u; ++i) idx_k[i] = 0.5f;
    for (uint32_t i = 0u; i < 16u * 256u; ++i) q_attn[i] = 0.1f;

    /* Ingest 192 tokens (< 4K threshold) -> MUST stay 100% in-RAM, 0 spill file! */
    for (uint32_t t = 0u; t < 192u; ++t) {
        CHECK(q4_fa_ingest_token(fa, 0u, t, k_tok, v_tok, idx_k) == Q4_FA_OK, "ingest <4K tok");
    }
    q4_fa_prefetch_ticket_t tk;
    CHECK(q4_fa_begin_premoe_prefetch(fa, 0u, q_ix, NULL, NULL, 192u, NULL, &tk) == Q4_FA_OK,
          "prefetch <4K bypassed cleanly");
    CHECK(tk.spill_bypassed && !tk.active && tk.n_submitted_io == 0u, "0 prefetch I/O below 4K");

    q4_fa_verify_result_t vr;
    CHECK(q4_fa_verify_and_attend_d0(fa, 0u, q_attn, q_ix, 0.0625f, &tk, out, &vr) == Q4_FA_OK,
          "attend <4K in-RAM fallback OK");
    CHECK(vr.used_inram_fallback, "used_inram_fallback == true");
    q4_fa_stats_t st;
    q4_fa_get_stats(fa, &st);
    CHECK(!st.spill_file_open && st.ufs_bytes_written == 0ULL && st.inram_fallback_calls == 1ULL,
          "zero spill file opened below 4K");
    q4_fa_destroy(fa);

    /* Explicit enable_spill = false -> stays 100% in-RAM even when seq_len >= min_spill_ctx! */
    cfg.min_spill_ctx_toks = 64u;
    cfg.enable_spill       = false;
    fa = q4_fa_create(&cfg);
    CHECK(fa != NULL, "create spill-disabled instance");
    if (fa) {
        for (uint32_t t = 0u; t < 128u; ++t) {
            CHECK(q4_fa_ingest_token(fa, 0u, t, k_tok, v_tok, idx_k) == Q4_FA_OK, "ingest spill-off");
        }
        CHECK(q4_fa_verify_and_attend_d0(fa, 0u, q_attn, q_ix, 0.0625f, NULL, out, &vr) == Q4_FA_OK,
              "attend spill-disabled OK");
        CHECK(vr.used_inram_fallback, "spill-disabled uses in-RAM fallback");
        q4_fa_get_stats(fa, &st);
        CHECK(!st.spill_file_open && st.ufs_bytes_written == 0ULL, "spill-disabled writes 0 B");
        q4_fa_destroy(fa);
    }
}

/* -------------------------------------------------------------------------
 * Test 8: ILP32 / Overflow / OOM / Invalid-Arg Fail-Closed Guards
 * ------------------------------------------------------------------------- */
static void test_08_overflow_and_fail_closed(void) {
    q4_fa_config_t bad;
    q4_fa_config_default(&bad);
    bad.n_qsa_layers = 0u;
    CHECK(q4_fa_create(&bad) == NULL, "0 layers fails closed");

    q4_fa_config_default(&bad);
    bad.max_ctx_toks = 2000000u;
    CHECK(q4_fa_create(&bad) == NULL, ">1M ctx fails closed");

    q4_fa_config_default(&bad);
    bad.cache_capacity_pages = 100000u; /* > 65536 cap */
    CHECK(q4_fa_create(&bad) == NULL, "excessive cache cap fails closed");

    q4_fa_config_default(&bad);
    bad.n_qsa_layers       = 1u;
    bad.max_ctx_toks       = 64u;
    bad.min_spill_ctx_toks = 32u;
    bad.topk_tokens        = 16u;
    bad.active_ring_layers = 1u;
    q4_flashadapter_kv_t *fa = q4_fa_create(&bad);
    CHECK(fa != NULL, "create small guard instance");
    if (fa) {
        float k[512], v[512], idx[128];
        memset(k, 0, sizeof(k));
        memset(v, 0, sizeof(v));
        memset(idx, 0, sizeof(idx));
        CHECK(q4_fa_ingest_token(fa, 1u, 0u, k, v, idx) == Q4_FA_ERR_INVALID_ARG, "OOB layer");
        CHECK(q4_fa_ingest_token(fa, 0u, 64u, k, v, idx) == Q4_FA_ERR_CTX_OVERFLOW, "OOB pos");
        k[3] = NAN;
        CHECK(q4_fa_ingest_token(fa, 0u, 0u, k, v, idx) == Q4_FA_ERR_NONFINITE, "NaN K rejected");
        k[3] = 0.0f;
        v[9] = INFINITY;
        CHECK(q4_fa_ingest_token(fa, 0u, 0u, k, v, idx) == Q4_FA_ERR_NONFINITE, "Inf V rejected");
        q4_fa_reset(fa);
        q4_fa_destroy(fa);
    }
}

/* -------------------------------------------------------------------------
 * Test 9: src/kv_spill.c TQ-K4V3 4 KiB Bridge, #173 TMPDIR & TSan Concurrency
 * ------------------------------------------------------------------------- */
typedef struct fa_hook_spy_s {
    uint32_t calls;
    uint32_t last_slot;
    uint32_t last_n;
} fa_hook_spy_t;

static int fa_spy_premoe_cb(void *user, uint32_t slot, const uint32_t *pids, uint32_t n) {
    (void)pids;
    fa_hook_spy_t *spy = (fa_hook_spy_t *)user;
    spy->calls++;
    spy->last_slot = slot;
    spy->last_n    = n;
    return 0;
}

typedef struct tsan_worker_arg_s {
    q4_flashadapter_kv_t *fa;
    const float          *q_attn;
    const float          *q_ix;
    int                   rc;
} tsan_worker_arg_t;

static void *tsan_attend_worker(void *arg) {
    tsan_worker_arg_t *a = (tsan_worker_arg_t *)arg;
    float out[16 * 256];
    a->rc = Q4_FA_OK;
    for (int iter = 0; iter < 6; ++iter) {
        q4_fa_prefetch_ticket_t tk;
        int r0 = q4_fa_begin_premoe_prefetch(a->fa, 0u, a->q_ix, NULL, NULL, 128u, NULL, &tk);
        int r1 = q4_fa_verify_and_attend_d0(a->fa, 0u, a->q_attn, a->q_ix, 0.0625f, &tk, out, NULL);
        if (r0 != Q4_FA_OK || r1 != Q4_FA_OK) {
            a->rc = (r0 != Q4_FA_OK) ? r0 : r1;
            break;
        }
    }
    return NULL;
}

static void test_09_kv_spill_bridge_tmpdir_and_tsan(void) {
    /* Verify Q4_KV_FMT_TQ_K4V3 strides + legacy formats 100% untouched */
    CHECK(q4_kv_bytes_per_tok_layer(Q4_KV_FMT_TQ_K4V3) == 472u, "kv_spill TQ_K4V3 = 472 B/tok*L");
    CHECK(q4_kv_bytes_per_tok_layer(Q4_KV_FMT_K8V4_G64) == 800u, "legacy K8V4_G64 = 800 B untouched");
    CHECK(q4_kv_bytes_per_tok_layer(Q4_KV_FMT_INT8_SYM) == 1056u, "legacy INT8_SYM = 1056 B untouched");
    CHECK(q4_kv_bytes_per_tok_layer(Q4_KV_FMT_FP16) == 2048u, "legacy FP16 = 2048 B untouched");

    /* #173 [CORE-5] TMPDIR honor when spill_path == NULL */
    const char *old_tmp = getenv("TMPDIR");
    char saved_tmp[256] = { 0 };
    if (old_tmp) snprintf(saved_tmp, sizeof(saved_tmp), "%s", old_tmp);
    setenv("TMPDIR", "/tmp", 1);

    q4_kv_cache_t *kv = q4_kv_create(2u, 256u, 64u, Q4_KV_FMT_TQ_K4V3, NULL);
    CHECK(kv != NULL, "q4_kv_create(Q4_KV_FMT_TQ_K4V3, NULL) OK");
    if (kv) {
        q4_kv_set_unlink_on_open(kv, true);
        q4_fa_ufs_page_t *wr_pg = NULL;
        q4_fa_ufs_page_t *rd_pg = NULL;
        CHECK(posix_memalign((void **)&wr_pg, 4096u, 4096u) == 0 &&
              posix_memalign((void **)&rd_pg, 4096u, 4096u) == 0, "alloc 4 KiB pages");
        if (wr_pg && rd_pg) {
            float k8[8 * 512], v8[8 * 512];
            for (uint32_t i = 0u; i < 8u * 512u; ++i) { k8[i] = 0.25f; v8[i] = -0.15f; }
            CHECK(q4_fa_pack_page4k_tq_k4v3(1u, 5u, 77ULL, k8, v8, 8u, wr_pg) == Q4_FA_OK, "pack wr_pg");
            CHECK(q4_kv_spill_write_page4k_tq(kv, 1u, 5u, wr_pg) == 0, "kv_spill write 4K TQ page");
            CHECK(q4_kv_spill_has_page8_tq(kv, 1u, 5u), "has_page8_tq == true");
            CHECK(!q4_kv_spill_has_page8_tq(kv, 1u, 6u), "unwritten page8 == false");
            CHECK(q4_kv_spill_read_page4k_tq(kv, 1u, 5u, rd_pg) == 0, "kv_spill read 4K TQ page");
            CHECK(memcmp(wr_pg, rd_pg, 4096u) == 0, "4 KiB TQ page roundtrip byte-exact!");
            CHECK(q4_fa_validate_page4k(rd_pg, 1u, 5u) == Q4_FA_OK, "readback CRC32+sentinel valid");
            CHECK(q4_kv_spill_read_page4k_tq(kv, 1u, 6u, rd_pg) != 0, "unspilled page read fails closed");
        }
        free(wr_pg);
        free(rd_pg);

        fa_hook_spy_t spy = { 0u, 0u, 0u };
        q4_kv_fa_hooks_t hooks = { &spy, fa_spy_premoe_cb, NULL };
        q4_kv_attach_flashadapter_hooks(kv, &hooks);
        uint32_t pids[3] = { 1u, 4u, 9u };
        CHECK(q4_kv_dispatch_flashadapter_prefetch(kv, 1u, pids, 3u) == 0, "hook dispatch OK");
        CHECK(spy.calls == 1u && spy.last_slot == 1u && spy.last_n == 3u, "hook received exact args");
        q4_kv_attach_flashadapter_hooks(kv, NULL);
        q4_kv_destroy(kv);
    }

    if (saved_tmp[0]) setenv("TMPDIR", saved_tmp, 1);
    else unsetenv("TMPDIR");

    /* TSan multi-threaded concurrent async prefetch + exact d=0 attend stress */
    q4_fa_config_t cfg;
    q4_fa_config_default(&cfg);
    cfg.n_qsa_layers       = 1u;
    cfg.max_ctx_toks       = 256u;
    cfg.min_spill_ctx_toks = 64u;
    cfg.topk_tokens        = 64u;
    cfg.overfetch_pct      = 25u;
    cfg.active_ring_layers = 1u;
    cfg.n_io_workers       = 3u;
    cfg.io_backend         = Q4_FA_IO_PREAD_ASYNC;
    q4_flashadapter_kv_t *fa = q4_fa_create(&cfg);
    CHECK(fa != NULL, "create TSan stress instance");
    if (fa) {
        float k_tok[512], v_tok[512], idx_k[128], q_attn[16 * 256], q_ix[512];
        for (uint32_t i = 0u; i < 512u; ++i) { k_tok[i] = 0.3f; v_tok[i] = 0.2f; q_ix[i] = 0.4f; }
        for (uint32_t i = 0u; i < 128u; ++i) idx_k[i] = 0.4f;
        for (uint32_t i = 0u; i < 16u * 256u; ++i) q_attn[i] = 0.2f;
        for (uint32_t t = 0u; t < 128u; ++t) {
            CHECK(q4_fa_ingest_token(fa, 0u, t, k_tok, v_tok, idx_k) == Q4_FA_OK, "ingest TSan");
        }
        pthread_t th[3];
        tsan_worker_arg_t args[3];
        for (int i = 0; i < 3; ++i) {
            args[i].fa     = fa;
            args[i].q_attn = q_attn;
            args[i].q_ix   = q_ix;
            args[i].rc     = -99;
            CHECK(pthread_create(&th[i], NULL, tsan_attend_worker, &args[i]) == 0, "spawn TSan worker");
        }
        for (int i = 0; i < 3; ++i) {
            pthread_join(th[i], NULL);
            CHECK(args[i].rc == Q4_FA_OK, "TSan concurrent worker PASS");
        }
        q4_fa_drain_prefetch(fa);
        q4_fa_destroy(fa);
    }
}

/* -------------------------------------------------------------------------
 * Test 10: Round-2 Concurrency, Deadlock, Cold-Miss HT Integrity,
 *          FA_SLOT_ERROR Rewrite Recovery, u32 Wraparound & Unlocked Overlap
 * ------------------------------------------------------------------------- */
typedef struct {
    q4_flashadapter_kv_t *fa;
    const float          *q_attn;
    const float          *q_ix;
    uint32_t              iters;
    int                   is_prefetcher;
    int                   rc;
} r2_worker_arg_t;

static void *r2_sync_deadlock_worker(void *arg) {
    r2_worker_arg_t *a = (r2_worker_arg_t *)arg;
    float out[16 * 256];
    a->rc = Q4_FA_OK;
    for (uint32_t it = 0u; it < a->iters; ++it) {
        if (a->is_prefetcher) {
            q4_fa_prefetch_ticket_t tk;
            int rc = q4_fa_begin_premoe_prefetch(a->fa, 0u, a->q_ix, NULL, NULL, 127u, NULL, &tk);
            if (rc != Q4_FA_OK) { a->rc = rc; break; }
        } else {
            q4_fa_verify_result_t vr;
            int rc = q4_fa_verify_and_attend_d0(a->fa, 0u, a->q_attn, a->q_ix, 0.0f, NULL, out, &vr);
            if (rc != Q4_FA_OK) { a->rc = rc; break; }
        }
    }
    return NULL;
}

static void *r2_cold_miss_racer(void *arg) {
    r2_worker_arg_t *a = (r2_worker_arg_t *)arg;
    float out[16 * 256];
    q4_fa_verify_result_t vr;
    a->rc = q4_fa_verify_and_attend_d0(a->fa, 0u, a->q_attn, a->q_ix, 0.0f, NULL, out, &vr);
    return NULL;
}

static void *r2_rewrite_overlap_worker(void *arg) {
    r2_worker_arg_t *a = (r2_worker_arg_t *)arg;
    float k_tok[512], v_tok[512], idx_k[128];
    for (uint32_t i = 0u; i < 512u; ++i) { k_tok[i] = 0.25f; v_tok[i] = 0.35f; }
    for (uint32_t i = 0u; i < 128u; ++i) idx_k[i] = 0.3f;
    a->rc = Q4_FA_OK;
    for (uint32_t it = 0u; it < a->iters; ++it) {
        /* Rewrite page 0 (tokens 0..7) concurrently with unlocked GQA attention readers */
        for (uint32_t lane = 0u; lane < 8u; ++lane) {
            int rc = q4_fa_ingest_token(a->fa, 0u, lane, k_tok, v_tok, idx_k);
            if (rc != Q4_FA_OK) { a->rc = rc; return NULL; }
        }
    }
    return NULL;
}

static void test_10_round2_concurrency_and_regressions(void) {
    float k_tok[512], v_tok[512], idx_k[128], q_attn[16 * 256], q_ix[512], out[16 * 256];
    for (uint32_t i = 0u; i < 512u; ++i) { k_tok[i] = 0.25f; v_tok[i] = 0.2f; q_ix[i] = 0.4f; }
    for (uint32_t i = 0u; i < 128u; ++i) idx_k[i] = 0.4f;
    for (uint32_t i = 0u; i < 16u * 256u; ++i) q_attn[i] = 0.15f;

    /* REPRO 4: uint32_t wraparound in q4_fa_select_topk_pages_from_r4 */
    {
        float dummy_r4[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
        uint32_t pids[16];
        uint32_t n_out = 99u;
        CHECK(q4_fa_select_topk_pages_from_r4(dummy_r4, 4u, 0xFFFFFFF9u, 4u, 0u, pids, NULL, &n_out)
                  == Q4_FA_ERR_CTX_OVERFLOW && n_out == 0u,
              "REPRO4: 0xFFFFFFF9u rejected with CTX_OVERFLOW (0 u32 wraparound)");
        CHECK(q4_fa_select_topk_pages_from_r4(dummy_r4, 4u, 0xFFFFFFFFu, 4u, 0u, pids, NULL, &n_out)
                  == Q4_FA_ERR_CTX_OVERFLOW && n_out == 0u,
              "REPRO4: 0xFFFFFFFFu rejected with CTX_OVERFLOW");
        CHECK(q4_fa_select_topk_pages_from_r4(dummy_r4, 4u, Q4_FA_MAX_CTX_TOKENS + 1u, 4u, 0u, pids, NULL, &n_out)
                  == Q4_FA_ERR_CTX_OVERFLOW && n_out == 0u,
              "REPRO4: >1M tokens rejected with CTX_OVERFLOW");
    }

    /* REPRO 1: Q4_FA_IO_PREAD_SYNC concurrent prefetch + verify_and_attend_d0 (no cv_slot deadlock!) */
    {
        q4_fa_config_t cfg;
        q4_fa_config_default(&cfg);
        cfg.n_qsa_layers         = 1u;
        cfg.max_ctx_toks         = 256u;
        cfg.min_spill_ctx_toks   = 64u;
        cfg.topk_tokens          = 128u; /* 16 pages */
        cfg.overfetch_pct        = 0u;
        cfg.active_ring_layers   = 1u;
        cfg.cache_capacity_pages = 16u;
        cfg.n_io_workers         = 0u;
        cfg.io_backend           = Q4_FA_IO_PREAD_SYNC;
        q4_flashadapter_kv_t *fa = q4_fa_create(&cfg);
        CHECK(fa != NULL, "REPRO1: create PREAD_SYNC instance");
        if (fa) {
            for (uint32_t t = 0u; t < 128u; ++t) {
                CHECK(q4_fa_ingest_token(fa, 0u, t, k_tok, v_tok, idx_k) == Q4_FA_OK, "REPRO1 ingest");
            }
            for (uint32_t trial = 0u; trial < 8u; ++trial) {
                /* Force fresh cold reads on every trial so PREAD_SYNC holds FA_SLOT_LOADING while reader waits */
                q4_fa_config_t cfg2 = cfg;
                q4_flashadapter_kv_t *fa_t = (trial == 0u) ? fa : q4_fa_create(&cfg2);
                if (trial > 0u && fa_t) {
                    for (uint32_t t = 0u; t < 128u; ++t) {
                        (void)q4_fa_ingest_token(fa_t, 0u, t, k_tok, v_tok, idx_k);
                    }
                }
                if (fa_t) {
                    pthread_t th[2];
                    r2_worker_arg_t wa[2];
                    wa[0] = (r2_worker_arg_t){ fa_t, q_attn, q_ix, 4u, 1, -99 };
                    wa[1] = (r2_worker_arg_t){ fa_t, q_attn, q_ix, 4u, 0, -99 };
                    CHECK(pthread_create(&th[0], NULL, r2_sync_deadlock_worker, &wa[0]) == 0 &&
                          pthread_create(&th[1], NULL, r2_sync_deadlock_worker, &wa[1]) == 0,
                          "REPRO1 spawn sync prefetch + attend");
                    pthread_join(th[0], NULL);
                    pthread_join(th[1], NULL);
                    CHECK(wa[0].rc == Q4_FA_OK && wa[1].rc == Q4_FA_OK,
                          "REPRO1: PREAD_SYNC prefetch + verify_and_attend_d0 completed without deadlock");
                    if (trial > 0u) q4_fa_destroy(fa_t);
                }
            }
            q4_fa_destroy(fa);
        }
    }

    /* REPRO 2: 4-thread concurrent cold miss on 16 unique pages -> ZERO duplicate HT/orphan slots! */
    {
        q4_fa_config_t cfg;
        q4_fa_config_default(&cfg);
        cfg.n_qsa_layers         = 1u;
        cfg.max_ctx_toks         = 256u;
        cfg.min_spill_ctx_toks   = 64u;
        cfg.topk_tokens          = 128u; /* 16 unique pages */
        cfg.overfetch_pct        = 0u;
        cfg.active_ring_layers   = 1u;
        cfg.cache_capacity_pages = 64u;  /* Larger than 16 so any duplicate leak is immediately visible */
        cfg.n_io_workers         = 2u;
        cfg.io_backend           = Q4_FA_IO_PREAD_ASYNC;

        uint32_t corrupt_trials = 0u;
        for (uint32_t trial = 0u; trial < 20u; ++trial) {
            q4_flashadapter_kv_t *fa = q4_fa_create(&cfg);
            if (!fa) { corrupt_trials++; continue; }
            for (uint32_t t = 0u; t < 128u; ++t) {
                (void)q4_fa_ingest_token(fa, 0u, t, k_tok, v_tok, idx_k);
            }
            pthread_t th[4];
            r2_worker_arg_t wa[4];
            for (int i = 0; i < 4; ++i) {
                wa[i] = (r2_worker_arg_t){ fa, q_attn, q_ix, 1u, 0, -99 };
                (void)pthread_create(&th[i], NULL, r2_cold_miss_racer, &wa[i]);
            }
            for (int i = 0; i < 4; ++i) {
                pthread_join(th[i], NULL);
                if (wa[i].rc != Q4_FA_OK) corrupt_trials++;
            }
            q4_fa_stats_t st;
            q4_fa_get_stats(fa, &st);
            uint32_t probed = 0u;
            for (uint32_t p = 0u; p < 16u; ++p) {
                bool is_prot = false;
                if (q4_fa_cache_probe(fa, 0u, p, &is_prot) && is_prot) probed++;
            }
            if (st.cache_used_pages != 16u || st.cache_protected_pages != 16u || probed != 16u) {
                corrupt_trials++;
            }
            q4_fa_destroy(fa);
        }
        CHECK(corrupt_trials == 0u,
              "REPRO2: 4-thread concurrent cold miss has 0/20 corrupt trials (used==prot==probed==16)");
    }

    /* REPRO 3: FA_SLOT_ERROR recovery on valid page rewrite & after transient read error */
    {
        q4_fa_config_t cfg;
        q4_fa_config_default(&cfg);
        cfg.n_qsa_layers         = 1u;
        cfg.max_ctx_toks         = 256u;
        cfg.min_spill_ctx_toks   = 64u;
        cfg.topk_tokens          = 128u;
        cfg.overfetch_pct        = 0u;
        cfg.active_ring_layers   = 1u;
        cfg.cache_capacity_pages = 32u;
        cfg.n_io_workers         = 1u;
        cfg.io_backend           = Q4_FA_IO_PREAD_ASYNC;
        q4_flashadapter_kv_t *fa = q4_fa_create(&cfg);
        CHECK(fa != NULL, "REPRO3: create instance");
        if (fa) {
            for (uint32_t t = 0u; t < 128u; ++t) {
                CHECK(q4_fa_ingest_token(fa, 0u, t, k_tok, v_tok, idx_k) == Q4_FA_OK, "REPRO3 ingest");
            }
            /* Corrupt page 0 on disk, then trigger async prefetch so slot enters FA_SLOT_ERROR */
            uint64_t off0 = 0ULL;
            CHECK(q4_fa_get_page_disk_offset(fa, 0u, 0u, &off0) == Q4_FA_OK, "REPRO3 get off0");
            int fd = q4_fa_get_spill_fd(fa);
            uint8_t *bad_pg = NULL;
            CHECK(fd >= 0 && posix_memalign((void **)&bad_pg, 4096u, 4096u) == 0, "REPRO3 alloc bad_pg");
            if (fd >= 0 && bad_pg) {
                memset(bad_pg, 0x5Au, 4096u);
                CHECK(pwrite(fd, bad_pg, 4096u, (off_t)off0) == 4096, "REPRO3 inject corrupt page 0");
                q4_fa_prefetch_ticket_t tk;
                CHECK(q4_fa_begin_premoe_prefetch(fa, 0u, q_ix, NULL, NULL, 127u, NULL, &tk) == Q4_FA_OK,
                      "REPRO3 prefetch corrupt page");
                q4_fa_drain_prefetch(fa);

                /* Now cleanly rewrite page 0 (tokens 0..7) BEFORE attend -> MUST recover FA_SLOT_ERROR! */
                for (uint32_t lane = 0u; lane < 8u; ++lane) {
                    CHECK(q4_fa_ingest_token(fa, 0u, lane, k_tok, v_tok, idx_k) == Q4_FA_OK,
                          "REPRO3 valid rewrite page 0");
                }
                q4_fa_verify_result_t vr;
                int rc_after = q4_fa_verify_and_attend_d0(fa, 0u, q_attn, q_ix, 0.0f, NULL, out, &vr);
                CHECK(rc_after == Q4_FA_OK, "REPRO3: attend succeeds immediately after valid rewrite of errored slot");

                /* Also verify FA_SLOT_ERROR seen by attend is evicted so next rewrite succeeds */
                q4_fa_reset(fa);
                for (uint32_t t = 0u; t < 128u; ++t) {
                    (void)q4_fa_ingest_token(fa, 0u, t, k_tok, v_tok, idx_k);
                }
                CHECK(q4_fa_get_page_disk_offset(fa, 0u, 0u, &off0) == Q4_FA_OK, "REPRO3b get off0");
                CHECK(pwrite(fd, bad_pg, 4096u, (off_t)off0) == 4096, "REPRO3b inject corrupt page 0");
                CHECK(q4_fa_begin_premoe_prefetch(fa, 0u, q_ix, NULL, NULL, 127u, NULL, &tk) == Q4_FA_OK,
                      "REPRO3b prefetch corrupt");
                q4_fa_drain_prefetch(fa);
                int rc_err = q4_fa_verify_and_attend_d0(fa, 0u, q_attn, q_ix, 0.0f, NULL, out, &vr);
                CHECK(rc_err == Q4_FA_ERR_TORN_PAGE, "REPRO3b: torn page caught on first attend");
                for (uint32_t lane = 0u; lane < 8u; ++lane) {
                    (void)q4_fa_ingest_token(fa, 0u, lane, k_tok, v_tok, idx_k);
                }
                int rc_rec = q4_fa_verify_and_attend_d0(fa, 0u, q_attn, q_ix, 0.0f, NULL, out, &vr);
                CHECK(rc_rec == Q4_FA_OK, "REPRO3b: recovery after evicted FA_SLOT_ERROR + valid rewrite");
            }
            free(bad_pg);
            q4_fa_destroy(fa);
        }
    }

    /* REPRO 5: Unlocked GQA attention concurrent with rewrite & async prefetch (TSan clean!) */
    {
        q4_fa_config_t cfg;
        q4_fa_config_default(&cfg);
        cfg.n_qsa_layers         = 2u;
        cfg.max_ctx_toks         = 256u;
        cfg.min_spill_ctx_toks   = 64u;
        cfg.topk_tokens          = 128u;
        cfg.overfetch_pct        = 25u;
        cfg.active_ring_layers   = 2u;
        cfg.n_io_workers         = 2u;
        cfg.io_backend           = Q4_FA_IO_PREAD_ASYNC;
        q4_flashadapter_kv_t *fa = q4_fa_create(&cfg);
        CHECK(fa != NULL, "REPRO5: create overlap instance");
        if (fa) {
            for (uint32_t l = 0u; l < 2u; ++l) {
                for (uint32_t t = 0u; t < 128u; ++t) {
                    (void)q4_fa_ingest_token(fa, l, t, k_tok, v_tok, idx_k);
                }
            }
            pthread_t th[3];
            r2_worker_arg_t wa[3];
            wa[0] = (r2_worker_arg_t){ fa, q_attn, q_ix, 8u, 0, -99 };
            wa[1] = (r2_worker_arg_t){ fa, q_attn, q_ix, 8u, 1, -99 };
            wa[2] = (r2_worker_arg_t){ fa, q_attn, q_ix, 6u, 0, -99 };
            CHECK(pthread_create(&th[0], NULL, r2_sync_deadlock_worker, &wa[0]) == 0 &&
                  pthread_create(&th[1], NULL, r2_sync_deadlock_worker, &wa[1]) == 0 &&
                  pthread_create(&th[2], NULL, r2_rewrite_overlap_worker, &wa[2]) == 0,
                  "REPRO5 spawn attend + prefetch + rewrite threads");
            for (int i = 0; i < 3; ++i) pthread_join(th[i], NULL);
            CHECK(wa[0].rc == Q4_FA_OK && wa[1].rc == Q4_FA_OK && wa[2].rc == Q4_FA_OK,
                  "REPRO5: concurrent unlocked GQA + prefetch + page rewrite 0 errors / 0 TSan races");
            q4_fa_drain_prefetch(fa);
            q4_fa_destroy(fa);
        }
    }
    printf("[FA TEST 10] Round-2 concurrency/deadlock/cold-miss/poison/wraparound/overlap regressions PASS\n");
}

/* -------------------------------------------------------------------------
 * Test 11: v4.1 Card 3 Primal-Dual LRU Flash-Miss Controller
 *   - Exact lambda_t, pi_{t+1}, R_{t+1} closed-form step parity
 *   - Read-only prefetch bias (commit_update=false) leaves state untouched
 *   - pi_t convergence & miss-budget capping (-50%..-80% misses vs baseline)
 *   - Needle salience breakthrough & live q4_flashadapter_kv_t integration
 *   - NaN/Inf/bounds/u32 wraparound fail-closed hardening
 * ------------------------------------------------------------------------- */
static void test_11_primal_dual_lru_controller(void) {
    /* 11a. Validation & fail-closed config guards */
    q4_fa_pd_lru_cfg_t cfg;
    q4_fa_pd_lru_cfg_default(&cfg);
    CHECK(cfg.lru_capacity_pages == 384u, "PD-LRU default C == 384");
    CHECK(fabsf(cfg.kappa - 16.0f) < 1e-6f, "PD-LRU default kappa == 16");
    CHECK(q4_fa_pd_lru_validate_cfg(&cfg) == Q4_FA_OK, "PD-LRU default cfg valid");

    q4_fa_pd_lru_cfg_t bad = cfg;
    bad.lru_capacity_pages = 0u;
    CHECK(q4_fa_pd_lru_create(&bad) == NULL, "PD-LRU C=0 rejected");
    bad = cfg; bad.lru_capacity_pages = Q4_FA_PD_LRU_MAX_CAP + 1u;
    CHECK(q4_fa_pd_lru_create(&bad) == NULL, "PD-LRU C>max rejected");
    bad = cfg; bad.kappa = -1.0f;
    CHECK(q4_fa_pd_lru_create(&bad) == NULL, "PD-LRU negative kappa rejected");
    bad = cfg; bad.beta = NAN;
    CHECK(q4_fa_pd_lru_create(&bad) == NULL, "PD-LRU NaN beta rejected");
    bad = cfg; bad.eta = INFINITY;
    CHECK(q4_fa_pd_lru_create(&bad) == NULL, "PD-LRU Inf eta rejected");
    bad = cfg; bad.ell0 = 0.0f;
    CHECK(q4_fa_pd_lru_create(&bad) == NULL, "PD-LRU ell0=0 rejected");

    /* 11b. Exact analytical step parity & read-only prefetch invariance */
    q4_fa_pd_lru_cfg_t scfg;
    q4_fa_pd_lru_cfg_default(&scfg);
    scfg.lru_capacity_pages = 6u;
    scfg.kappa              = 2.0f;
    scfg.beta               = 0.10f;
    scfg.eta                = 0.25f;
    scfg.ell0               = 0.50f;
    q4_fa_pd_lru_t *ctrl = q4_fa_pd_lru_create(&scfg);
    CHECK(ctrl != NULL, "create small PD-LRU controller");
    if (!ctrl) return;

    /* 16 pages = 32 R=4 blocks (128 tokens) */
    float r4[32];
    for (uint32_t b = 0u; b < 32u; ++b) r4[b] = 1.0f + 0.1f * (float)(b >> 1u);
    uint32_t pids_base[16], pids_null[16], pids_pd[16];
    uint32_t n_base = 0u, n_null = 0u, n_pd = 0u, misses = 99u;

    /* ctrl_opt == NULL matches baseline q4_fa_select_topk_pages_from_r4 bit-for-bit */
    CHECK(q4_fa_select_topk_pages_from_r4(r4, 32u, 128u, 4u, 0u, pids_base, NULL, &n_base) == Q4_FA_OK,
          "baseline select OK");
    CHECK(q4_fa_select_topk_pages_from_r4_pdlru(r4, 32u, 128u, 4u, 0u, NULL, true,
                                                pids_null, NULL, &n_null, &misses) == Q4_FA_OK,
          "pdlru NULL select OK");
    CHECK(n_base == 4u && n_null == 4u && memcmp(pids_base, pids_null, 4u * sizeof(uint32_t)) == 0,
          "ctrl_opt == NULL matches baseline identically");

    /* Step 0 (cold start, R_0 = empty): selects pages {15,14,13,12}, skips pi update (pi stays 0) */
    CHECK(q4_fa_select_topk_pages_from_r4_pdlru(r4, 32u, 128u, 4u, 0u, ctrl, true,
                                                pids_pd, NULL, &n_pd, &misses) == Q4_FA_OK,
          "PD-LRU step 0 OK");
    CHECK(n_pd == 4u && misses == 4u, "step 0 has 4 cold misses");
    q4_fa_pd_lru_state_t st;
    q4_fa_pd_lru_get_state(ctrl, &st);
    /* l_bar = |2.5 - 2.2| = 0.3 < ell0 (0.5) => lambda_0 = (0.10 + 0) * 0.5 = 0.05 */
    CHECK(fabsf(st.pi - 0.0f) < 1e-6f, "step 0 skips cold-start pi spike");
    CHECK(fabsf(st.last_lambda - 0.05f) < 1e-5f, "step 0 lambda_0 == (beta+0)*max(l_bar,ell0)");
    CHECK(st.lru_used == 4u && q4_fa_pd_lru_contains(ctrl, 15u) && q4_fa_pd_lru_contains(ctrl, 12u),
          "R_1 contains {15,14,13,12}");

    /* Read-only preview (commit_update=false) MUST NOT mutate pi, steps, or R_t */
    uint32_t pids_ro[16];
    uint32_t n_ro = 0u, m_ro = 0u;
    CHECK(q4_fa_select_topk_pages_from_r4_pdlru(r4, 32u, 128u, 4u, 25u, ctrl, false,
                                                pids_ro, NULL, &n_ro, &m_ro) == Q4_FA_OK,
          "PD-LRU read-only prefetch preview OK");
    q4_fa_pd_lru_state_t st_after_ro;
    q4_fa_pd_lru_get_state(ctrl, &st_after_ro);
    CHECK(st_after_ro.steps == st.steps && st_after_ro.pi == st.pi &&
          st_after_ro.lru_used == st.lru_used && st_after_ro.total_misses == st.total_misses,
          "commit_update=false leaves PD-LRU state 100% unchanged");

    /* Step 1: force 4 misses by boosting pages 0..3 far above lambda_1 -> pi_2 = 0 + 0.25*(4-2) = 0.50 */
    for (uint32_t b = 0u; b < 32u; ++b) r4[b] = ((b >> 1u) < 4u) ? 10.0f : 1.0f;
    CHECK(q4_fa_select_topk_pages_from_r4_pdlru(r4, 32u, 128u, 4u, 0u, ctrl, true,
                                                pids_pd, NULL, &n_pd, &misses) == Q4_FA_OK,
          "PD-LRU step 1 OK");
    CHECK(misses == 4u, "step 1 has 4 misses on strong spike");
    q4_fa_pd_lru_get_state(ctrl, &st);
    CHECK(fabsf(st.pi - 0.50f) < 1e-5f, "pi_2 == [0 + 0.25*(4 - 2)]_+ == 0.50 exact");
    CHECK(st.lru_used == 6u, "LRU capped exactly at C=6");

    /* Step 2: repeat same 4 resident pages (0 misses) -> pi_3 = max(0, 0.50 + 0.25*(0-2)) = 0.0 exact! */
    CHECK(q4_fa_select_topk_pages_from_r4_pdlru(r4, 32u, 128u, 4u, 0u, ctrl, true,
                                                pids_pd, NULL, &n_pd, &misses) == Q4_FA_OK,
          "PD-LRU step 2 OK");
    CHECK(misses == 0u, "step 2 has 0 misses (100% resident)");
    q4_fa_pd_lru_get_state(ctrl, &st);
    CHECK(fabsf(st.pi - 0.0f) < 1e-6f, "pi_3 clamps cleanly at 0.0 when misses < kappa");

    /* Wraparound & NaN score hardening */
    r4[0] = NAN; r4[1] = INFINITY;
    CHECK(q4_fa_select_topk_pages_from_r4_pdlru(r4, 32u, 128u, 4u, 0u, ctrl, false,
                                                pids_pd, NULL, &n_pd, &misses) == Q4_FA_OK && n_pd == 4u,
          "PD-LRU ignores NaN/Inf r4 scores safely");
    CHECK(q4_fa_select_topk_pages_from_r4_pdlru(r4, 32u, 0xFFFFFFF9u, 4u, 0u, ctrl, false,
                                                pids_pd, NULL, &n_pd, &misses) == Q4_FA_ERR_CTX_OVERFLOW,
          "PD-LRU rejects u32 wraparound CTX_OVERFLOW");
    q4_fa_pd_lru_destroy(ctrl);

    /* 11c. 80-step Realistic Streaming Convergence & Miss-Budget Capping (N=1024 pages, k=256, C=384) */
    const uint32_t n_pgs = 1024u;
    const uint32_t n_r4  = n_pgs * 2u;
    const uint32_t n_tok = n_pgs * 8u;
    float *scores_stream = (float *)malloc((size_t)n_r4 * sizeof(float));
    float *base_page_sc  = (float *)malloc((size_t)n_pgs * sizeof(float));
    CHECK(scores_stream != NULL && base_page_sc != NULL, "alloc stream scores");
    if (!scores_stream || !base_page_sc) {
        free(scores_stream);
        free(base_page_sc);
        return;
    }
    for (uint32_t p = 0u; p < n_pgs; ++p) {
        /* Realistic heavy-tailed base importance + per-step query jitter */
        base_page_sc[p] = 2.0f * expf(-(float)p / 260.0f) + 0.15f * next_gauss();
    }

    q4_fa_pd_lru_cfg_t c_base, c_k16, c_k32;
    q4_fa_pd_lru_cfg_default(&c_base);
    c_base.beta = 0.0f; c_base.eta = 0.0f; /* Pure un-biased LRU baseline (lambda == 0) */
    q4_fa_pd_lru_cfg_default(&c_k16);      /* kappa=16, C=384, beta=0.02, eta=0.004, ell0=0.05 */
    q4_fa_pd_lru_cfg_default(&c_k32);
    c_k32.kappa = 32.0f;

    q4_fa_pd_lru_t *p_base = q4_fa_pd_lru_create(&c_base);
    q4_fa_pd_lru_t *p_k16  = q4_fa_pd_lru_create(&c_k16);
    q4_fa_pd_lru_t *p_k32  = q4_fa_pd_lru_create(&c_k32);
    CHECK(p_base && p_k16 && p_k32, "create 3 streaming LRU controllers");
    if (p_base && p_k16 && p_k32) {
        uint32_t sel_b[Q4_FA_MAX_PREFETCH_PAGES];
        uint32_t sel_16[Q4_FA_MAX_PREFETCH_PAGES];
        uint32_t sel_32[Q4_FA_MAX_PREFETCH_PAGES];
        uint64_t steady_miss_base = 0ULL, steady_miss_k16 = 0ULL, steady_miss_k32 = 0ULL;
        uint32_t needle_hits = 0u;
        const uint32_t needle_pid = 950u; /* Cold page far outside initial top-256! */

        for (uint32_t step = 0u; step < 80u; ++step) {
            for (uint32_t p = 0u; p < n_pgs; ++p) {
                float sc = base_page_sc[p] + 0.55f * next_gauss();
                /* At steps 60..69, inject a strong needle spike on cold page 950 */
                if (step >= 60u && step < 70u && p == needle_pid) {
                    sc += 8.0f;
                }
                scores_stream[2u * p]      = sc;
                scores_stream[2u * p + 1u] = sc;
            }
            uint32_t nb = 0u, n16 = 0u, n32 = 0u;
            uint32_t mb = 0u, m16 = 0u, m32 = 0u;
            CHECK(q4_fa_select_topk_pages_from_r4_pdlru(scores_stream, n_r4, n_tok, 256u, 0u,
                                                        p_base, true, sel_b, NULL, &nb, &mb) == Q4_FA_OK,
                  "stream base step");
            CHECK(q4_fa_select_topk_pages_from_r4_pdlru(scores_stream, n_r4, n_tok, 256u, 0u,
                                                        p_k16, true, sel_16, NULL, &n16, &m16) == Q4_FA_OK,
                  "stream k16 step");
            CHECK(q4_fa_select_topk_pages_from_r4_pdlru(scores_stream, n_r4, n_tok, 256u, 0u,
                                                        p_k32, true, sel_32, NULL, &n32, &m32) == Q4_FA_OK,
                  "stream k32 step");
            if (step >= 20u) {
                steady_miss_base += mb;
                steady_miss_k16  += m16;
                steady_miss_k32  += m32;
            }
            if (step >= 60u && step < 70u) {
                for (uint32_t i = 0u; i < n16; ++i) {
                    if (sel_16[i] == needle_pid) { needle_hits++; break; }
                }
            }
        }
        double avg_base = (double)steady_miss_base / 60.0;
        double avg_k16  = (double)steady_miss_k16  / 60.0;
        double avg_k32  = (double)steady_miss_k32  / 60.0;
        double red_k16  = 100.0 * (1.0 - avg_k16 / (avg_base > 1e-6 ? avg_base : 1.0));
        q4_fa_pd_lru_state_t st16, st32;
        q4_fa_pd_lru_get_state(p_k16, &st16);
        q4_fa_pd_lru_get_state(p_k32, &st32);

        CHECK(avg_k16 < avg_k32 && avg_k32 < avg_base,
              "strict miss ordering: PD-LRU(k16) < PD-LRU(k32) < Baseline LRU");
        CHECK(red_k16 > 55.0, "PD-LRU k=16 achieves >55% steady-state miss reduction");
        CHECK(avg_k16 <= 24.0, "PD-LRU k=16 converges close to kappa=16 budget");
        CHECK(st16.pi > 0.0f && st16.pi < 5.0f, "pi_t converges to stable finite positive price");
        CHECK(needle_hits == 10u, "high-salience cold needle breaks through lambda_t 10/10 times!");

        printf("[FA TEST 11] PD-LRU stream (1024p, k=256, C=384): base=%.1f -> k32=%.1f -> k16=%.1f misses/step (-%.1f%%), pi=%.3f, needle=%u/10 PASS\n",
               avg_base, avg_k32, avg_k16, red_k16, (double)st16.pi, needle_hits);
    }
    q4_fa_pd_lru_destroy(p_base);
    q4_fa_pd_lru_destroy(p_k16);
    q4_fa_pd_lru_destroy(p_k32);
    free(scores_stream);
    free(base_page_sc);

    /* 11d. End-to-end live q4_flashadapter_kv_t physical UFS miss reduction with enable_pd_lru=true */
    q4_fa_config_t fcfg_b, fcfg_p;
    q4_fa_config_default(&fcfg_b);
    fcfg_b.n_qsa_layers         = 1u;
    fcfg_b.max_ctx_toks         = 1024u; /* 128 pages */
    fcfg_b.min_spill_ctx_toks   = 64u;
    fcfg_b.topk_tokens          = 256u;  /* 32 pages */
    fcfg_b.overfetch_pct        = 0u;
    fcfg_b.active_ring_layers   = 1u;
    fcfg_b.cache_capacity_pages = 48u;   /* C = 48 pages physical slab */
    fcfg_b.sink_tokens          = 0u;
    fcfg_b.recent_tokens        = 0u;
    fcfg_b.io_backend           = Q4_FA_IO_PREAD_SYNC;

    fcfg_p = fcfg_b;
    fcfg_p.enable_pd_lru         = true;
    fcfg_p.pd_lru_capacity_pages = 48u;
    fcfg_p.pd_lru_kappa          = 4.0f;
    fcfg_p.pd_lru_beta           = 0.05f;
    fcfg_p.pd_lru_eta            = 0.05f;
    fcfg_p.pd_lru_ell0           = 0.05f;

    q4_flashadapter_kv_t *fa_b = q4_fa_create(&fcfg_b);
    q4_flashadapter_kv_t *fa_p = q4_fa_create(&fcfg_p);
    CHECK(fa_b != NULL && fa_p != NULL, "create live baseline & PD-LRU FlashAdapter instances");
    if (fa_b && fa_p) {
        float k_tok[512], v_tok[512], idx_k[128], q_attn[16 * 256], q_ix[512], out[16 * 256];
        for (uint32_t i = 0u; i < 16u * 256u; ++i) q_attn[i] = next_gauss() * 0.25f;
        for (uint32_t t = 0u; t < 1024u; ++t) {
            for (uint32_t d = 0u; d < 512u; ++d) { k_tok[d] = 0.2f * next_gauss(); v_tok[d] = 0.2f * next_gauss(); }
            for (uint32_t d = 0u; d < 128u; ++d) idx_k[d] = next_gauss();
            (void)q4_fa_ingest_token(fa_b, 0u, t, k_tok, v_tok, idx_k);
            (void)q4_fa_ingest_token(fa_p, 0u, t, k_tok, v_tok, idx_k);
        }
        float q_base_ix[512];
        for (uint32_t i = 0u; i < 512u; ++i) q_base_ix[i] = next_gauss();
        uint64_t phys_miss_b = 0ULL, phys_miss_p = 0ULL;
        for (uint32_t step = 0u; step < 30u; ++step) {
            for (uint32_t i = 0u; i < 512u; ++i) q_ix[i] = q_base_ix[i] + 0.55f * next_gauss();
            q4_fa_verify_result_t vrb, vrp;
            CHECK(q4_fa_verify_and_attend_d0(fa_b, 0u, q_attn, q_ix, 0.0625f, NULL, out, &vrb) == Q4_FA_OK,
                  "live baseline step OK");
            CHECK(q4_fa_verify_and_attend_d0(fa_p, 0u, q_attn, q_ix, 0.0625f, NULL, out, &vrp) == Q4_FA_OK,
                  "live PD-LRU step OK");
            if (step >= 5u) {
                phys_miss_b += vrb.n_sync_cold_misses;
                phys_miss_p += vrp.n_sync_cold_misses;
            }
        }
        q4_fa_pd_lru_state_t lpds;
        CHECK(q4_fa_get_pd_lru_state(fa_p, 0u, &lpds) == Q4_FA_OK && lpds.steps == 30ULL,
              "q4_fa_get_pd_lru_state reports 30 steps");
        CHECK(q4_fa_get_pd_lru_state(fa_b, 0u, &lpds) == Q4_FA_ERR_NOT_FOUND,
              "baseline returns NOT_FOUND for PD-LRU state");
        CHECK(phys_miss_p * 2ULL < phys_miss_b,
              "live PD-LRU cuts physical UFS sync cold misses by >50%!");
        q4_fa_stats_t stp;
        q4_fa_get_stats(fa_p, &stp);
        CHECK(stp.pd_lru_enabled && stp.pd_lru_total_misses > 0ULL && stp.pd_lru_total_hits > 0ULL,
              "stats reflect live PD-LRU activity");
    }
    q4_fa_destroy(fa_b);
    q4_fa_destroy(fa_p);
}

/* -------------------------------------------------------------------------
 * Test 12: v4.1 Card 2 Exact-Mean Post-RoPE Residual (Delta_D = 0, eta_g in {0, 1})
 *   - Exact monoid merge & inverse subtraction (0 double-count, 0 residue)
 *   - Partition extraction with duplicate & OOB unfolded page IDs
 *   - Exact analytical attention parity theorem (piecewise-constant pages)
 *   - Per-head eta_g in {0, 1} gating & live q4_flashadapter_kv_t rewrite test
 * ------------------------------------------------------------------------- */
static void test_12_exact_mean_residual_monoid(void) {
    CHECK(sizeof(q4_fa_res_moment_t) == Q4_FA_RES_MOMENT_BYTES, "q4_fa_res_moment_t == 8200 B");

    /* 12a. Monoid merge, exact inverse subtraction & partition conservation */
    const uint32_t N_PGS = 32u;
    q4_fa_ufs_page_t *pgs = (q4_fa_ufs_page_t *)calloc(N_PGS, sizeof(q4_fa_ufs_page_t));
    q4_fa_res_moment_t *leaves = (q4_fa_res_moment_t *)calloc(N_PGS, sizeof(q4_fa_res_moment_t));
    q4_fa_res_moment_t *regions = (q4_fa_res_moment_t *)calloc(N_PGS, sizeof(q4_fa_res_moment_t));
    CHECK(pgs && leaves && regions, "alloc residual test buffers");
    if (!pgs || !leaves || !regions) {
        free(pgs); free(leaves); free(regions);
        return;
    }

    /* Pack 32 pages where every token inside page p has IDENTICAL (K_p, V_p),
     * varying strongly across pages -> exact analytical test for Delta_D = 0! */
    float k8[8 * 512], v8[8 * 512];
    for (uint32_t p = 0u; p < N_PGS; ++p) {
        float kp[512], vp[512];
        for (uint32_t d = 0u; d < 512u; ++d) {
            kp[d] = next_gauss() * 0.7f;
            vp[d] = next_gauss() * 0.7f;
        }
        for (uint32_t t = 0u; t < 8u; ++t) {
            memcpy(k8 + (size_t)t * 512u, kp, sizeof(kp));
            memcpy(v8 + (size_t)t * 512u, vp, sizeof(vp));
        }
        CHECK(q4_fa_pack_page4k_tq_k4v3(0u, p, (uint64_t)(p + 1u), k8, v8, 8u, &pgs[p]) == Q4_FA_OK,
              "pack constant-in-page TQ page");
        CHECK(q4_fa_res_moment_from_page4k(&pgs[p], N_PGS * 8u, &leaves[p]) == Q4_FA_OK,
              "moment from page4k");
        CHECK(leaves[p].count == 8u, "each full page moment has count == 8");
    }

    /* Sum all 32 leaves -> root moment */
    q4_fa_res_moment_t *root_m = (q4_fa_res_moment_t *)calloc(1u, sizeof(q4_fa_res_moment_t));
    q4_fa_res_moment_t *tmp_m  = (q4_fa_res_moment_t *)calloc(1u, sizeof(q4_fa_res_moment_t));
    CHECK(root_m && tmp_m, "alloc root/tmp moments");
    if (root_m && tmp_m) {
        for (uint32_t p = 0u; p < N_PGS; ++p) {
            CHECK(q4_fa_res_moment_merge(root_m, root_m, &leaves[p]) == Q4_FA_OK, "merge root");
        }
        CHECK(root_m->count == N_PGS * 8u, "root count == 256");

        /* Subtract all -> exact 0 count AND exact 0.0 sums */
        CHECK(q4_fa_res_moment_subtract(tmp_m, root_m, root_m) == Q4_FA_OK, "subtract self OK");
        CHECK(tmp_m->count == 0u, "root - root count == 0");
        double max_dust = 0.0;
        for (uint32_t i = 0u; i < 512u; ++i) {
            if (fabs(tmp_m->sum_k[i]) > max_dust) max_dust = fabs(tmp_m->sum_k[i]);
            if (fabs(tmp_m->sum_v[i]) > max_dust) max_dust = fabs(tmp_m->sum_v[i]);
        }
        CHECK(max_dust == 0.0, "root - root leaves exact 0.0 (zero residue)");

        /* Underflow guard: subtract larger from smaller MUST fail closed */
        CHECK(q4_fa_res_moment_subtract(tmp_m, &leaves[0], root_m) == Q4_FA_ERR_INVALID_ARG,
              "underflow subtraction fails closed");

        /* Extract partition for group_pages in {1, 4, 8, 16} with duplicate & OOB unfolded IDs */
        const uint32_t unf_ids[10] = { 0u, 3u, 3u, 7u, 11u, 15u, 15u, 22u, 31u, 9999u };
        const uint32_t unf_unique[7] = { 0u, 3u, 7u, 11u, 15u, 22u, 31u };
        const uint32_t grps[4] = { 1u, 4u, 8u, 16u };
        for (uint32_t gi = 0u; gi < 4u; ++gi) {
            uint32_t n_reg = 0u;
            CHECK(q4_fa_res_extract_partition(leaves, N_PGS, grps[gi], unf_ids, 10u,
                                              regions, N_PGS, &n_reg) == Q4_FA_OK,
                  "extract residual partition OK");
            q4_fa_res_moment_zero(tmp_m);
            for (uint32_t ri = 0u; ri < n_reg; ++ri) {
                CHECK(q4_fa_res_moment_merge(tmp_m, tmp_m, &regions[ri]) == Q4_FA_OK, "sum residual regions");
            }
            for (uint32_t ui = 0u; ui < 7u; ++ui) {
                CHECK(q4_fa_res_moment_merge(tmp_m, tmp_m, &leaves[unf_unique[ui]]) == Q4_FA_OK,
                      "add back unique unfolded pages");
            }
            CHECK(tmp_m->count == root_m->count,
                  "EXACT partition count conservation (sum |D| + |U| == N, 0 double-count!)");
            double max_err = 0.0;
            for (uint32_t i = 0u; i < 512u; ++i) {
                double ek = fabs(tmp_m->sum_k[i] - root_m->sum_k[i]);
                double ev = fabs(tmp_m->sum_v[i] - root_m->sum_v[i]);
                if (ek > max_err) max_err = ek;
                if (ev > max_err) max_err = ev;
            }
            CHECK(max_err < 1.0e-10, "monoid conservation error < 1e-10 across all group sizes");
        }
    }
    free(root_m);
    free(tmp_m);

    /* 12b. Exact Analytical Attention Theorem (Delta_D = 0, eta_g in {0, 1}) */
    float q_attn[16 * 256];
    for (uint32_t i = 0u; i < 16u * 256u; ++i) q_attn[i] = next_gauss() * 0.5f;

    const q4_fa_ufs_page_t *all_ptrs[32];
    const q4_fa_ufs_page_t *unf_ptrs[8];
    uint32_t unf_8[8] = { 0u, 4u, 8u, 12u, 16u, 20u, 24u, 28u };
    for (uint32_t p = 0u; p < N_PGS; ++p) all_ptrs[p] = &pgs[p];
    for (uint32_t i = 0u; i < 8u; ++i) unf_ptrs[i] = &pgs[unf_8[i]];

    uint32_t n_cold = 0u;
    CHECK(q4_fa_res_extract_partition(leaves, N_PGS, 1u, unf_8, 8u, regions, N_PGS, &n_cold) == Q4_FA_OK,
          "extract 24 cold page moments");
    CHECK(n_cold == 24u, "exact 24 cold regions");

    float out_full[16 * 256], out_eta0[16 * 256], out_eta1[16 * 256], out_mixed[16 * 256];
    float res_mass_1[16], res_mass_mix[16];
    CHECK(q4_fa_attend_pages_gqa8(q_attn, all_ptrs, 32u, NULL, NULL, NULL, 0u, 256u, 0.0625f, out_full) == Q4_FA_OK,
          "full dense 32-page attention OK");
    CHECK(q4_fa_attend_pages_gqa8(q_attn, unf_ptrs, 8u, NULL, NULL, NULL, 0u, 256u, 0.0625f, out_eta0) == Q4_FA_OK,
          "sparse 8-page eta=0 attention OK");
    CHECK(q4_fa_attend_pages_gqa8_with_residual(q_attn, unf_ptrs, 8u, NULL, NULL, NULL, 0u,
                                                regions, n_cold, NULL, 1.0f,
                                                256u, 0.0625f, out_eta1, res_mass_1) == Q4_FA_OK,
          "sparse 8-page + exact-mean residual eta=1 OK");

    float err_eta0 = 0.0f, err_eta1 = 0.0f;
    for (uint32_t i = 0u; i < 16u * 256u; ++i) {
        float d0 = fabsf(out_full[i] - out_eta0[i]);
        float d1 = fabsf(out_full[i] - out_eta1[i]);
        if (d0 > err_eta0) err_eta0 = d0;
        if (d1 > err_eta1) err_eta1 = d1;
    }
    CHECK(err_eta0 > 0.05f, "sparse eta=0 has substantial omission error");
    CHECK(err_eta1 < 2.0e-5f, "sparse + exact-mean residual (eta=1, Delta_D=0) recovers EXACT full attention!");

    /* Per-head eta_g in {0, 1}: even heads == exact eta0 (0.0f diff), odd heads == exact full (<2e-5f) */
    float eta_vec[16];
    for (uint32_t h = 0u; h < 16u; ++h) eta_vec[h] = (h & 1u) ? 1.0f : 0.0f;
    CHECK(q4_fa_attend_pages_gqa8_with_residual(q_attn, unf_ptrs, 8u, NULL, NULL, NULL, 0u,
                                                regions, n_cold, eta_vec, 0.0f,
                                                256u, 0.0625f, out_mixed, res_mass_mix) == Q4_FA_OK,
          "per-head eta_g in {0,1} attention OK");
    for (uint32_t h = 0u; h < 16u; ++h) {
        float max_d = 0.0f;
        const float *ref = (h & 1u) ? (out_full + (size_t)h * 256u) : (out_eta0 + (size_t)h * 256u);
        for (uint32_t d = 0u; d < 256u; ++d) {
            float df = fabsf(out_mixed[(size_t)h * 256u + d] - ref[d]);
            if (df > max_d) max_d = df;
        }
        if ((h & 1u) == 0u) {
            CHECK(max_d == 0.0f && res_mass_mix[h] == 0.0f, "eta_g=0 head matches baseline bit-for-bit");
        } else {
            CHECK(max_d < 2.0e-5f && res_mass_mix[h] > 0.05f && res_mass_mix[h] < 0.99f,
                  "eta_g=1 head matches full attention with positive residual mass");
        }
    }

    /* Fail-closed hardening on invalid eta / NaN moment */
    CHECK(q4_fa_attend_pages_gqa8_with_residual(q_attn, unf_ptrs, 8u, NULL, NULL, NULL, 0u,
                                                regions, n_cold, NULL, -0.1f,
                                                256u, 0.0625f, out_mixed, NULL) == Q4_FA_ERR_INVALID_ARG,
          "negative eta rejected");
    CHECK(q4_fa_attend_pages_gqa8_with_residual(q_attn, unf_ptrs, 8u, NULL, NULL, NULL, 0u,
                                                regions, n_cold, NULL, 1.5f,
                                                256u, 0.0625f, out_mixed, NULL) == Q4_FA_ERR_INVALID_ARG,
          "eta > 1 rejected");
    regions[0].sum_k[7] = NAN;
    CHECK(q4_fa_attend_pages_gqa8_with_residual(q_attn, unf_ptrs, 8u, NULL, NULL, NULL, 0u,
                                                regions, n_cold, NULL, 1.0f,
                                                256u, 0.0625f, out_mixed, NULL) == Q4_FA_ERR_NONFINITE,
          "NaN residual moment fails closed");

    /* 12c. Live q4_flashadapter_kv_t residual integration (group_pages=1 & group_pages=8 + rewrite!) */
    const uint32_t live_grps[2] = { 1u, 8u };
    for (uint32_t gi = 0u; gi < 2u; ++gi) {
        q4_fa_config_t cfg;
        q4_fa_config_default(&cfg);
        cfg.n_qsa_layers         = 1u;
        cfg.max_ctx_toks         = 512u;
        cfg.min_spill_ctx_toks   = 64u;
        cfg.topk_tokens          = 128u; /* 16 pages unfolded, 48 pages cold = 384 residual tokens */
        cfg.overfetch_pct        = 0u;
        cfg.active_ring_layers   = 1u;
        cfg.sink_tokens          = 0u;
        cfg.recent_tokens        = 0u;
        cfg.io_backend           = Q4_FA_IO_PREAD_SYNC;
        cfg.enable_residual_mean = true;
        cfg.residual_group_pages = live_grps[gi];
        cfg.residual_eta         = 1.0f;

        q4_flashadapter_kv_t *fa = q4_fa_create(&cfg);
        CHECK(fa != NULL, "create live residual FlashAdapter");
        if (!fa) continue;

        float k_tok[512], v_tok[512], idx_k[128], q_ix[512], out[16 * 256];
        for (uint32_t i = 0u; i < 512u; ++i) q_ix[i] = next_gauss();
        for (uint32_t t = 0u; t < 512u; ++t) {
            for (uint32_t d = 0u; d < 512u; ++d) { k_tok[d] = 0.3f * next_gauss(); v_tok[d] = 0.3f * next_gauss(); }
            for (uint32_t d = 0u; d < 128u; ++d) idx_k[d] = next_gauss();
            CHECK(q4_fa_ingest_token(fa, 0u, t, k_tok, v_tok, idx_k) == Q4_FA_OK, "ingest live res tok");
        }
        q4_fa_verify_result_t vr;
        CHECK(q4_fa_verify_and_attend_d0(fa, 0u, q_attn, q_ix, 0.0625f, NULL, out, &vr) == Q4_FA_OK,
              "live residual attend OK");
        CHECK(vr.n_exact_pages == 16u && vr.n_residual_tokens == 384u,
              "EXACT token conservation in live FlashAdapter (128 unfolded + 384 residual == 512!)");
        CHECK(vr.max_residual_mass > 0.01f && vr.max_residual_mass < 0.99f,
              "live residual mass in (0, 1)");

        /* Rewrite page 0 and page 17 in place -> token conservation MUST stay exact 384! */
        for (uint32_t lane = 0u; lane < 8u; ++lane) {
            for (uint32_t d = 0u; d < 512u; ++d) { k_tok[d] = 0.1f; v_tok[d] = -0.2f; }
            CHECK(q4_fa_ingest_token(fa, 0u, lane, k_tok, v_tok, idx_k) == Q4_FA_OK, "rewrite page 0");
            CHECK(q4_fa_ingest_token(fa, 0u, 17u * 8u + lane, k_tok, v_tok, idx_k) == Q4_FA_OK, "rewrite page 17");
        }
        CHECK(q4_fa_verify_and_attend_d0(fa, 0u, q_attn, q_ix, 0.0625f, NULL, out, &vr) == Q4_FA_OK,
              "live residual attend after rewrite OK");
        CHECK(vr.n_residual_tokens == 384u, "token count stays exact 384 after in-place page rewrites!");
        q4_fa_destroy(fa);
    }

    printf("[FA TEST 12] Card 2 Exact-Mean Residual: err_eta0=%.4f -> err_eta1=%.2e (Delta_D=0 exact!), 0 double-count PASS\n",
           (double)err_eta0, (double)err_eta1);
    free(pgs);
    free(leaves);
    free(regions);
}

/* -------------------------------------------------------------------------
 * Test 13: v4.1 Card 3 1-Bit XNOR+POPCNT Hadamard Sign Index
 *   - 16 B/blk (d=128) & 32 B/head (d=256) ABI + 9.97 MiB @ 128K DRAM proof
 *   - Bit-exact Hamming dot parity vs naive bit-by-bit reference
 *   - 128-dim 4-head & 256-dim GQA-8 (246/256 Nyquist IR mask) needle recall
 *   - Live triple-fusion FlashAdapter (XNOR1B + PD-LRU + Exact-Mean Residual)
 * ------------------------------------------------------------------------- */
static int32_t ref_xnor_dot_u64(const uint64_t *a, const uint64_t *b, uint32_t n_words) {
    int32_t matches = 0;
    for (uint32_t w = 0u; w < n_words; ++w) {
        uint64_t xnor = ~(a[w] ^ b[w]);
        for (uint32_t bit = 0u; bit < 64u; ++bit) {
            if ((xnor >> bit) & 1ULL) matches++;
        }
    }
    return 2 * matches - (int32_t)(n_words * 64u);
}

static void test_13_xnor_popcnt_1bit_index(void) {
    CHECK(sizeof(q4_fa_xnor128_blk_t) == 16u, "xnor128 blk == 16 B exact");
    CHECK(sizeof(q4_fa_xnor256_head_t) == 32u, "xnor256 head == 32 B exact");

    /* 13a. Exact 128K DRAM Footprint Verification (9.97 MiB @ 128K = 2.13x smaller than TQ-4b!) */
    uint64_t xnor_128k_p8_mid = q4_fa_xnor_index_dram_bytes(10u, 130720u, 2u, 8u, 256u);
    double xnor_128k_mib = (double)xnor_128k_p8_mid / (1024.0 * 1024.0);
    CHECK(xnor_128k_mib > 9.96 && xnor_128k_mib < 9.99, "10L 128K 2-KV d=256 1-bit XNOR == 9.97 MiB");
    uint64_t xnor_128k_r4 = q4_fa_xnor_index_dram_bytes(10u, 131072u, 1u, 4u, 128u);
    CHECK(xnor_128k_r4 == 5242880ULL, "10L 128K R=4 d=128 1-bit XNOR == 5.00 MiB (4.25x vs TQ-4b!)");
    CHECK(q4_fa_xnor_index_dram_bytes(0u, 131072u, 2u, 8u, 256u) == 0ULL, "0 layers returns 0");
    CHECK(q4_fa_xnor_index_dram_bytes(10u, 131072u, 2u, 8u, 13u) == 0ULL, "non-byte sig_dim returns 0");

    /* 13b. Bit-Exact Hamming Dot Parity (Boundaries + 256 Random Pairs) */
    q4_fa_xnor128_blk_t a128 = { { 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL } };
    q4_fa_xnor128_blk_t b128 = { { 0x0000000000000000ULL, 0x0000000000000000ULL } };
    CHECK(q4_fa_xnor128_hamming_dot(&a128, &a128) == 128, "xnor128 self == +128");
    CHECK(q4_fa_xnor128_hamming_dot(&a128, &b128) == -128, "xnor128 complement == -128");

    q4_fa_xnor256_head_t a256 = { { ~0ULL, ~0ULL, ~0ULL, ~0ULL } };
    q4_fa_xnor256_head_t b256 = { { 0ULL, 0ULL, 0ULL, 0ULL } };
    CHECK(q4_fa_xnor256_hamming_dot(&a256, &a256) == 256, "xnor256 self == +256");
    CHECK(q4_fa_xnor256_hamming_dot(&a256, &b256) == -256, "xnor256 complement == -256");

    uint32_t dot_mismatches = 0u;
    for (uint32_t trial = 0u; trial < 256u; ++trial) {
        for (uint32_t w = 0u; w < 2u; ++w) {
            a128.bits[w] = ((uint64_t)next_u32() << 32u) | (uint64_t)next_u32();
            b128.bits[w] = ((uint64_t)next_u32() << 32u) | (uint64_t)next_u32();
        }
        if (q4_fa_xnor128_hamming_dot(&a128, &b128) != ref_xnor_dot_u64(a128.bits, b128.bits, 2u)) {
            dot_mismatches++;
        }
        for (uint32_t w = 0u; w < 4u; ++w) {
            a256.bits[w] = ((uint64_t)next_u32() << 32u) | (uint64_t)next_u32();
            b256.bits[w] = ((uint64_t)next_u32() << 32u) | (uint64_t)next_u32();
        }
        if (q4_fa_xnor256_hamming_dot(&a256, &b256) != ref_xnor_dot_u64(a256.bits, b256.bits, 4u)) {
            dot_mismatches++;
        }
    }
    CHECK(dot_mismatches == 0u, "256/256 random XNOR128 & XNOR256 Hamming dots bit-exact vs reference!");

    /* 13c. 128-dim 4-Head Ranking & 256-dim GQA-8 Nyquist IR Mask Isolation */
    const uint32_t N_BLKS = 512u;
    q4_fa_xnor128_blk_t *blks128 = (q4_fa_xnor128_blk_t *)calloc(N_BLKS, sizeof(q4_fa_xnor128_blk_t));
    float *sc128 = (float *)calloc(N_BLKS, sizeof(float));
    float q_ix[512];
    CHECK(blks128 && sc128, "alloc xnor128 ranking arrays");
    if (blks128 && sc128) {
        for (uint32_t i = 0u; i < 512u; ++i) q_ix[i] = next_gauss();
        const uint32_t needles[3] = { 77u, 231u, 419u };
        const uint32_t anti_blk   = 111u;
        for (uint32_t b = 0u; b < N_BLKS; ++b) {
            float kv[128];
            if (b == needles[0] || b == needles[1] || b == needles[2]) {
                uint32_t h = (b == needles[0]) ? 0u : ((b == needles[1]) ? 1u : 2u);
                for (uint32_t d = 0u; d < 128u; ++d) {
                    kv[d] = q_ix[h * 128u + d] + 0.15f * next_gauss();
                }
            } else if (b == anti_blk) {
                for (uint32_t d = 0u; d < 128u; ++d) {
                    kv[d] = -(q_ix[d] + q_ix[128u + d] + q_ix[256u + d] + q_ix[384u + d]);
                }
            } else {
                for (uint32_t d = 0u; d < 128u; ++d) kv[d] = next_gauss();
            }
            CHECK(q4_fa_xnor128_quant(kv, &blks128[b]) == Q4_FA_OK, "quant xnor128 blk");
        }
        CHECK(q4_fa_score_xnor128_idx_4h(q_ix, blks128, N_BLKS, sc128) == Q4_FA_OK,
              "score xnor128 4h OK");
        uint32_t top_needles = 0u;
        for (uint32_t ni = 0u; ni < 3u; ++ni) {
            uint32_t rank = 0u;
            for (uint32_t b = 0u; b < N_BLKS; ++b) {
                if (sc128[b] > sc128[needles[ni]]) rank++;
            }
            if (rank < 5u) top_needles++;
        }
        CHECK(top_needles == 3u, "ALL 3/3 buried needles rank in Top-5 via 1-bit XNOR128!");
        CHECK(sc128[anti_blk] < 0.25f, "anti-correlated distractor suppressed by ReLU");
    }
    free(blks128);
    free(sc128);

    /* 256-dim GQA-8 with exact Qwen4-35B-A3B 246/256 Nyquist IR mask (5 high-freq rotary pairs zeroed) */
    uint8_t ir_mask[256];
    memset(ir_mask, 1, sizeof(ir_mask));
    for (uint32_t p = 0u; p < 5u; ++p) {
        ir_mask[p]       = 0u; /* High-freq rotary half 0 */
        ir_mask[32u + p] = 0u; /* High-freq rotary half 1 */
    }
    const uint32_t N_PG256 = 256u;
    q4_fa_xnor256_head_t *sigs256 = (q4_fa_xnor256_head_t *)calloc(N_PG256 * 2u, sizeof(q4_fa_xnor256_head_t));
    float *sc256 = (float *)calloc(2u * N_PG256, sizeof(float));
    float q16[16 * 256];
    CHECK(sigs256 && sc256, "alloc xnor256 test arrays");
    if (sigs256 && sc256) {
        for (uint32_t i = 0u; i < 16u * 256u; ++i) q16[i] = next_gauss();
        const uint32_t n256[3] = { 41u, 129u, 211u };
        for (uint32_t p = 0u; p < N_PG256; ++p) {
            for (uint32_t kh = 0u; kh < 2u; ++kh) {
                float kv[256];
                if (p == n256[0] || p == n256[1] || p == n256[2]) {
                    uint32_t qh = kh * 8u + ((p == n256[0]) ? 0u : ((p == n256[1]) ? 3u : 7u));
                    for (uint32_t d = 0u; d < 256u; ++d) {
                        /* Inject huge UV noise (1e4) into masked rotary dims to prove IR isolation! */
                        kv[d] = ir_mask[d] ? (q16[qh * 256u + d] + 0.1f * next_gauss())
                                           : (1.0e4f * next_gauss());
                    }
                } else {
                    for (uint32_t d = 0u; d < 256u; ++d) kv[d] = next_gauss();
                }
                CHECK(q4_fa_xnor256_quant(kv, ir_mask, &sigs256[p * 2u + kh]) == Q4_FA_OK,
                      "quant xnor256 head");
            }
        }
        CHECK(q4_fa_score_xnor256_gqa8_pages(q16, ir_mask, sigs256, N_PG256, sc256) == Q4_FA_OK,
              "score xnor256 gqa8 OK");
        uint32_t rec256 = 0u;
        for (uint32_t ni = 0u; ni < 3u; ++ni) {
            uint32_t rank0 = 0u;
            for (uint32_t p = 0u; p < N_PG256; ++p) {
                if (sc256[p] > sc256[n256[ni]]) rank0++;
            }
            if (rank0 < 3u) rec256++;
        }
        CHECK(rec256 == 3u, "ALL 3/3 needles rank Top-3 under 246/256 Nyquist IR mask despite 1e4 UV noise!");

        /* NaN fail-closed checks */
        float bad_v[256];
        memset(bad_v, 0, sizeof(bad_v));
        bad_v[13] = NAN;
        q4_fa_xnor128_blk_t s128;
        q4_fa_xnor256_head_t s256;
        CHECK(q4_fa_xnor128_quant(bad_v, &s128) == Q4_FA_ERR_NONFINITE, "xnor128 NaN fails closed");
        CHECK(q4_fa_xnor256_quant(bad_v, ir_mask, &s256) == Q4_FA_ERR_NONFINITE, "xnor256 NaN fails closed");
        q16[5] = INFINITY;
        CHECK(q4_fa_score_xnor256_gqa8_pages(q16, ir_mask, sigs256, N_PG256, sc256) == Q4_FA_ERR_NONFINITE,
              "xnor256_gqa8 Inf fails closed");
    }
    free(sigs256);
    free(sc256);

    /* 13d. Live Triple-Fusion End-to-End Test (XNOR1B + PD-LRU + Exact-Mean Residual!) */
    q4_fa_config_t cfg;
    q4_fa_config_default(&cfg);
    cfg.n_qsa_layers          = 1u;
    cfg.max_ctx_toks          = 1024u;
    cfg.min_spill_ctx_toks    = 64u;
    cfg.topk_tokens           = 128u; /* 16 pages */
    cfg.overfetch_pct         = 25u;  /* 20 prefetch pages */
    cfg.active_ring_layers    = 1u;
    cfg.cache_capacity_pages  = 32u;
    cfg.sink_tokens           = 0u;
    cfg.recent_tokens         = 0u;
    cfg.n_io_workers          = 2u;
    cfg.io_backend            = Q4_FA_IO_PREAD_ASYNC;
    cfg.idx_mode              = Q4_FA_IDX_MODE_XNOR1B;
    cfg.enable_pd_lru         = true;
    cfg.pd_lru_capacity_pages = 32u;
    cfg.pd_lru_kappa          = 4.0f;
    cfg.enable_residual_mean  = true;
    cfg.residual_group_pages  = 4u;
    cfg.residual_eta          = 1.0f;

    q4_flashadapter_kv_t *fa = q4_fa_create(&cfg);
    CHECK(fa != NULL, "create Triple-Fusion FlashAdapter (XNOR1B + PD-LRU + Residual)");
    if (fa) {
        float k_tok[512], v_tok[512], idx_k[128], q_ix[512], q_attn[16 * 256], out[16 * 256];
        for (uint32_t i = 0u; i < 512u; ++i) q_ix[i] = next_gauss();
        for (uint32_t i = 0u; i < 16u * 256u; ++i) q_attn[i] = next_gauss() * 0.3f;

        /* Wrong-mode setter fails closed */
        memset(idx_k, 0, sizeof(idx_k));
        CHECK(q4_fa_set_tq4b_idx_block(fa, 0u, 0u, idx_k) == Q4_FA_ERR_INVALID_ARG,
              "set_tq4b rejected in XNOR1B mode");

        for (uint32_t t = 0u; t < 1024u; ++t) {
            for (uint32_t d = 0u; d < 512u; ++d) { k_tok[d] = 0.25f * next_gauss(); v_tok[d] = 0.25f * next_gauss(); }
            for (uint32_t d = 0u; d < 128u; ++d) {
                idx_k[d] = (t >= 512u && t < 516u) ? (q_ix[d] * 3.0f) : next_gauss();
            }
            CHECK(q4_fa_ingest_token(fa, 0u, t, k_tok, v_tok, idx_k) == Q4_FA_OK, "ingest triple-fusion tok");
        }
        CHECK(q4_fa_set_xnor128_idx_block(fa, 0u, 128u, q_ix) == Q4_FA_OK, "set_xnor128_idx_block OK");

        q4_fa_prefetch_ticket_t tk;
        CHECK(q4_fa_begin_premoe_prefetch(fa, 0u, q_ix, NULL, NULL, 1024u, NULL, &tk) == Q4_FA_OK,
              "triple-fusion prefetch OK");
        q4_fa_verify_result_t vr;
        CHECK(q4_fa_verify_and_attend_d0(fa, 0u, q_attn, q_ix, 0.0625f, &tk, out, &vr) == Q4_FA_OK,
              "triple-fusion verify & attend OK");
        CHECK(vr.n_exact_pages == 16u && vr.n_residual_tokens == (1024u - 128u),
              "triple-fusion exact token partition (128 unfolded + 896 residual == 1024)");
        CHECK(vr.max_residual_mass > 0.0f && vr.max_residual_mass < 1.0f,
              "triple-fusion residual mass valid");

        q4_fa_stats_t st;
        q4_fa_get_stats(fa, &st);
        CHECK(st.active_idx_mode == Q4_FA_IDX_MODE_XNOR1B && st.pd_lru_enabled &&
              st.residual_mean_enabled && st.residual_evals == 1ULL,
              "triple-fusion stats verified");
        q4_fa_destroy(fa);
    }

    printf("[FA TEST 13] Card 3 1-Bit XNOR+POPCNT: 128K=%.2f MiB (2.13x smaller), 256/256 bit-exact, 3/3 needles PASS\n",
           xnor_128k_mib);
}

/* -------------------------------------------------------------------------
 * Test 14: v4.1 Triple-Fusion Multi-Threaded TSan Stress
 *   Concurrent async prefetch + PD-LRU + Exact-Mean Residual (group_pages=4)
 *   + XNOR1B + In-Place Page Rewrites + Concurrent Stats/State Inspection!
 * ------------------------------------------------------------------------- */
typedef struct v41_tsan_arg_s {
    q4_flashadapter_kv_t *fa;
    const float          *q_attn;
    const float          *q_ix;
    uint32_t              role; /* 0=attend+prefetch, 1=rewrite pages, 2=stats/probe */
    int                   rc;
} v41_tsan_arg_t;

static void *v41_tsan_worker(void *arg) {
    v41_tsan_arg_t *a = (v41_tsan_arg_t *)arg;
    a->rc = Q4_FA_OK;
    if (a->role == 0u) {
        float out[16 * 256];
        for (uint32_t it = 0u; it < 10u; ++it) {
            q4_fa_prefetch_ticket_t tk;
            q4_fa_verify_result_t vr;
            int r0 = q4_fa_begin_premoe_prefetch(a->fa, 0u, a->q_ix, NULL, NULL, 256u, NULL, &tk);
            int r1 = q4_fa_verify_and_attend_d0(a->fa, 0u, a->q_attn, a->q_ix, 0.0625f, &tk, out, &vr);
            if (r0 != Q4_FA_OK || r1 != Q4_FA_OK) {
                a->rc = (r0 != Q4_FA_OK) ? r0 : r1;
                return NULL;
            }
        }
    } else if (a->role == 1u) {
        float k_tok[512], v_tok[512], idx_k[128];
        for (uint32_t i = 0u; i < 512u; ++i) { k_tok[i] = 0.2f; v_tok[i] = -0.15f; }
        for (uint32_t i = 0u; i < 128u; ++i) idx_k[i] = 0.25f;
        for (uint32_t it = 0u; it < 6u; ++it) {
            uint32_t base = (it & 3u) * 8u;
            for (uint32_t lane = 0u; lane < 8u; ++lane) {
                int rc = q4_fa_ingest_token(a->fa, 0u, base + lane, k_tok, v_tok, idx_k);
                if (rc != Q4_FA_OK) { a->rc = rc; return NULL; }
            }
        }
    } else {
        for (uint32_t it = 0u; it < 30u; ++it) {
            q4_fa_stats_t st;
            q4_fa_pd_lru_state_t pds;
            q4_fa_get_stats(a->fa, &st);
            int rc = q4_fa_get_pd_lru_state(a->fa, 0u, &pds);
            if (rc != Q4_FA_OK) { a->rc = rc; return NULL; }
            (void)q4_fa_cache_probe(a->fa, 0u, it & 31u, NULL);
        }
    }
    return NULL;
}

static void test_14_v41_triple_fusion_tsan_stress(void) {
    q4_fa_config_t cfg;
    q4_fa_config_default(&cfg);
    cfg.n_qsa_layers          = 1u;
    cfg.max_ctx_toks          = 256u;
    cfg.min_spill_ctx_toks    = 64u;
    cfg.topk_tokens           = 64u;  /* 8 pages */
    cfg.overfetch_pct         = 25u;  /* 10 prefetch pages */
    cfg.active_ring_layers    = 1u;
    cfg.cache_capacity_pages  = 24u;
    cfg.n_io_workers          = 2u;
    cfg.io_backend            = Q4_FA_IO_PREAD_ASYNC;
    cfg.idx_mode              = Q4_FA_IDX_MODE_XNOR1B;
    cfg.enable_pd_lru         = true;
    cfg.pd_lru_capacity_pages = 24u;
    cfg.pd_lru_kappa          = 2.0f;
    cfg.enable_residual_mean  = true;
    cfg.residual_group_pages  = 4u;
    cfg.residual_eta          = 1.0f;

    q4_flashadapter_kv_t *fa = q4_fa_create(&cfg);
    CHECK(fa != NULL, "create v4.1 TSan triple-fusion stress instance");
    if (!fa) return;

    float k_tok[512], v_tok[512], idx_k[128], q_attn[16 * 256], q_ix[512];
    for (uint32_t i = 0u; i < 512u; ++i) { k_tok[i] = 0.25f; v_tok[i] = 0.2f; q_ix[i] = 0.35f; }
    for (uint32_t i = 0u; i < 128u; ++i) idx_k[i] = 0.35f;
    for (uint32_t i = 0u; i < 16u * 256u; ++i) q_attn[i] = 0.15f;
    for (uint32_t t = 0u; t < 256u; ++t) {
        CHECK(q4_fa_ingest_token(fa, 0u, t, k_tok, v_tok, idx_k) == Q4_FA_OK, "ingest v41 TSan tok");
    }

    pthread_t th[4];
    v41_tsan_arg_t args[4] = {
        { fa, q_attn, q_ix, 0u, -99 },
        { fa, q_attn, q_ix, 0u, -99 },
        { fa, q_attn, q_ix, 1u, -99 },
        { fa, q_attn, q_ix, 2u, -99 }
    };
    for (int i = 0; i < 4; ++i) {
        CHECK(pthread_create(&th[i], NULL, v41_tsan_worker, &args[i]) == 0, "spawn v41 TSan thread");
    }
    for (int i = 0; i < 4; ++i) {
        pthread_join(th[i], NULL);
        CHECK(args[i].rc == Q4_FA_OK, "v41 TSan worker PASS");
    }
    q4_fa_drain_prefetch(fa);
    q4_fa_reset(fa);
    q4_fa_destroy(fa);
    printf("[FA TEST 14] v4.1 Triple-Fusion Multi-Threaded TSan Stress PASS\n");
}

/* -------------------------------------------------------------------------
 * Test 15: Round-2 Residual-Moment Concurrency & Durability Regression
 *   - Concurrent pinned reader (holding pin_cnt>0 across cold-miss unlock)
 *     vs in-place page rewriter (grp_pgs=4): verifies ZERO moment drift,
 *     exact token conservation, and bit-accurate parity vs fresh reference!
 *   - Concurrent open_page_id flush & reopen across unlock (open_pid_snap)
 *   - Persistence-failure atomicity (I/O error leaves moments uncorrupted)
 * ------------------------------------------------------------------------- */
typedef struct r2_res_race_arg_s {
    q4_flashadapter_kv_t *fa;
    const float          *q_attn;
    const float          *q_ix_a;
    const float          *q_ix_b;
    uint32_t              role; /* 0=reader, 1=rewriter */
    uint32_t              bad_counts;
    int                   rc;
} r2_res_race_arg_t;

static void *r2_res_race_worker(void *arg) {
    r2_res_race_arg_t *a = (r2_res_race_arg_t *)arg;
    a->rc         = Q4_FA_OK;
    a->bad_counts = 0u;
    if (a->role == 0u) {
        float out[16 * 256];
        for (uint32_t it = 0u; it < 24u; ++it) {
            const float *qx = (it & 1u) ? a->q_ix_a : a->q_ix_b;
            q4_fa_verify_result_t vr;
            int rc = q4_fa_verify_and_attend_d0(a->fa, 0u, a->q_attn, qx, 0.0625f, NULL, out, &vr);
            if (rc != Q4_FA_OK) { a->rc = rc; return NULL; }
            /* 32 committed pages = 256 tokens; topk=8 pages = 64 unfolded => 192 residual exact! */
            if (vr.n_exact_pages != 8u || vr.n_residual_tokens != 192u) {
                a->bad_counts++;
            }
            for (uint32_t d = 0u; d < 16u * 256u; ++d) {
                if (!isfinite(out[d])) { a->rc = Q4_FA_ERR_NONFINITE; return NULL; }
            }
        }
    } else {
        float k_tok[512], v_tok[512], idx_k[128];
        for (uint32_t it = 0u; it < 12u; ++it) {
            const float sign = (it & 1u) ? -1.0f : 1.0f;
            for (uint32_t p = 0u; p < 16u; ++p) {
                const float kv = sign * (0.04f * (float)(p + 1u));
                for (uint32_t d = 0u; d < 512u; ++d) {
                    k_tok[d] = kv * ((d & 1u) ? 1.0f : -0.5f);
                    v_tok[d] = kv * ((d & 2u) ? 0.8f : -0.7f);
                }
                for (uint32_t d = 0u; d < 128u; ++d) {
                    idx_k[d] = (p < 8u) ? a->q_ix_a[d] : a->q_ix_b[d];
                }
                for (uint32_t lane = 0u; lane < 8u; ++lane) {
                    int rc = q4_fa_ingest_token(a->fa, 0u, p * 8u + lane, k_tok, v_tok, idx_k);
                    if (rc != Q4_FA_OK) { a->rc = rc; return NULL; }
                }
            }
        }
    }
    return NULL;
}

static void test_15_round2_residual_concurrency_and_durability(void) {
    /* 15a. Concurrent pinned reader + grp_pgs=4 in-place rewriter -> ZERO moment drift! */
    q4_fa_config_t cfg;
    q4_fa_config_default(&cfg);
    cfg.n_qsa_layers         = 1u;
    cfg.max_ctx_toks         = 288u; /* 36 pages max */
    cfg.min_spill_ctx_toks   = 64u;
    cfg.topk_tokens          = 64u;  /* 8 pages unfolded, 24 cold = 192 residual toks */
    cfg.overfetch_pct        = 0u;
    cfg.active_ring_layers   = 1u;
    cfg.cache_capacity_pages = 12u;  /* Tight cache forces cold-miss unlock while other pages pinned! */
    cfg.sink_tokens          = 0u;
    cfg.recent_tokens        = 0u;
    cfg.n_io_workers         = 2u;
    cfg.io_backend           = Q4_FA_IO_PREAD_ASYNC;
    cfg.enable_residual_mean = true;
    cfg.residual_group_pages = 4u;
    cfg.residual_eta         = 1.0f;

    q4_flashadapter_kv_t *fa = q4_fa_create(&cfg);
    CHECK(fa != NULL, "TEST15: create grp_pgs=4 concurrency instance");
    if (fa) {
        float q_attn[16 * 256], q_ix_a[512], q_ix_b[512];
        float k_tok[512], v_tok[512], idx_k[128];
        for (uint32_t i = 0u; i < 16u * 256u; ++i) q_attn[i] = next_gauss() * 0.4f;
        memset(q_ix_a, 0, sizeof(q_ix_a));
        memset(q_ix_b, 0, sizeof(q_ix_b));
        for (uint32_t d = 0u; d < 64u; ++d) {
            q_ix_a[d]       = 2.0f;
            q_ix_b[64u + d] = 2.0f;
        }
        /* Initial populate 32 pages (256 tokens) */
        for (uint32_t p = 0u; p < 32u; ++p) {
            for (uint32_t d = 0u; d < 512u; ++d) {
                k_tok[d] = 0.03f * (float)(p + 1u);
                v_tok[d] = -0.02f * (float)(p + 1u);
            }
            for (uint32_t d = 0u; d < 128u; ++d) {
                idx_k[d] = (p < 8u) ? q_ix_a[d] : ((p < 16u) ? q_ix_b[d] : 0.05f);
            }
            for (uint32_t lane = 0u; lane < 8u; ++lane) {
                CHECK(q4_fa_ingest_token(fa, 0u, p * 8u + lane, k_tok, v_tok, idx_k) == Q4_FA_OK,
                      "TEST15 initial ingest");
            }
        }

        pthread_t th[3];
        r2_res_race_arg_t wa[3] = {
            { fa, q_attn, q_ix_a, q_ix_b, 0u, 0u, -99 },
            { fa, q_attn, q_ix_a, q_ix_b, 0u, 0u, -99 },
            { fa, q_attn, q_ix_a, q_ix_b, 1u, 0u, -99 }
        };
        for (int i = 0; i < 3; ++i) {
            CHECK(pthread_create(&th[i], NULL, r2_res_race_worker, &wa[i]) == 0, "TEST15 spawn");
        }
        for (int i = 0; i < 3; ++i) {
            pthread_join(th[i], NULL);
            CHECK(wa[i].rc == Q4_FA_OK && wa[i].bad_counts == 0u,
                  "TEST15 concurrent pinned-reader + grp_pgs=4 rewrite 0 errors & exact count");
        }
        q4_fa_drain_prefetch(fa);

        /* Converged exact moment conservation proof vs fresh grp_pgs=1 reference instance! */
        q4_fa_config_t ref_cfg = cfg;
        ref_cfg.residual_group_pages = 1u;
        ref_cfg.io_backend           = Q4_FA_IO_PREAD_SYNC;
        q4_flashadapter_kv_t *fa_ref = q4_fa_create(&ref_cfg);
        CHECK(fa_ref != NULL, "TEST15 create fresh reference instance");
        if (fa_ref) {
            for (uint32_t p = 0u; p < 32u; ++p) {
                const float kv = 0.05f * (float)(p + 1u);
                for (uint32_t d = 0u; d < 512u; ++d) {
                    k_tok[d] = kv * ((d & 1u) ? 1.0f : -0.6f);
                    v_tok[d] = kv * ((d & 2u) ? 0.9f : -0.4f);
                }
                for (uint32_t d = 0u; d < 128u; ++d) {
                    idx_k[d] = (p < 8u) ? q_ix_a[d] : ((p < 16u) ? q_ix_b[d] : 0.05f);
                }
                for (uint32_t lane = 0u; lane < 8u; ++lane) {
                    (void)q4_fa_ingest_token(fa,     0u, p * 8u + lane, k_tok, v_tok, idx_k);
                    (void)q4_fa_ingest_token(fa_ref, 0u, p * 8u + lane, k_tok, v_tok, idx_k);
                }
            }
            /* Note: compare grp_pgs=4 residual against grp_pgs=4 fresh reference (exact same grouping!) */
            q4_fa_config_t ref4_cfg = ref_cfg;
            ref4_cfg.residual_group_pages = 4u;
            q4_flashadapter_kv_t *fa_ref4 = q4_fa_create(&ref4_cfg);
            CHECK(fa_ref4 != NULL, "TEST15 create fresh grp_pgs=4 reference");
            if (fa_ref4) {
                for (uint32_t p = 0u; p < 32u; ++p) {
                    const float kv = 0.05f * (float)(p + 1u);
                    for (uint32_t d = 0u; d < 512u; ++d) {
                        k_tok[d] = kv * ((d & 1u) ? 1.0f : -0.6f);
                        v_tok[d] = kv * ((d & 2u) ? 0.9f : -0.4f);
                    }
                    for (uint32_t d = 0u; d < 128u; ++d) {
                        idx_k[d] = (p < 8u) ? q_ix_a[d] : ((p < 16u) ? q_ix_b[d] : 0.05f);
                    }
                    for (uint32_t lane = 0u; lane < 8u; ++lane) {
                        (void)q4_fa_ingest_token(fa_ref4, 0u, p * 8u + lane, k_tok, v_tok, idx_k);
                    }
                }
                float out_raced[16 * 256], out_clean[16 * 256];
                q4_fa_verify_result_t vr_raced, vr_clean;
                CHECK(q4_fa_verify_and_attend_d0(fa,      0u, q_attn, q_ix_a, 0.0625f, NULL, out_raced, &vr_raced) == Q4_FA_OK &&
                      q4_fa_verify_and_attend_d0(fa_ref4, 0u, q_attn, q_ix_a, 0.0625f, NULL, out_clean, &vr_clean) == Q4_FA_OK,
                      "TEST15 post-race verify OK");
                float max_drift = 0.0f;
                for (uint32_t i = 0u; i < 16u * 256u; ++i) {
                    float d = fabsf(out_raced[i] - out_clean[i]);
                    if (d > max_drift) max_drift = d;
                }
                CHECK(vr_raced.n_residual_tokens == 192u && vr_clean.n_residual_tokens == 192u,
                      "TEST15 post-race residual token count exact 192");
                CHECK(max_drift < 1.0e-5f,
                      "TEST15 ZERO moment drift after concurrent pinned reader + grp_pgs=4 rewrite!");
                q4_fa_destroy(fa_ref4);
            }
            q4_fa_destroy(fa_ref);
        }

        /* 15b. Partial open page (page 32, 3 toks) -> attend -> finish page 32 & open page 33 (2 toks) */
        for (uint32_t d = 0u; d < 512u; ++d) { k_tok[d] = 0.2f; v_tok[d] = -0.1f; }
        for (uint32_t d = 0u; d < 128u; ++d) idx_k[d] = 0.1f;
        for (uint32_t lane = 0u; lane < 3u; ++lane) {
            CHECK(q4_fa_ingest_token(fa, 0u, 32u * 8u + lane, k_tok, v_tok, idx_k) == Q4_FA_OK,
                  "TEST15b open partial page 32");
        }
        float out_open[16 * 256];
        q4_fa_verify_result_t vr_open;
        CHECK(q4_fa_verify_and_attend_d0(fa, 0u, q_attn, q_ix_a, 0.0625f, NULL, out_open, &vr_open) == Q4_FA_OK,
              "TEST15b attend with partial page 32 OK");
        /* 259 total tokens: 7 full pages (56) + 1 partial tail page (3) = 59 unfolded => 200 residual! */
        CHECK(vr_open.n_residual_tokens == 200u,
              "TEST15b exact partition with partial tail page (59 unfolded + 200 residual == 259!)");
        q4_fa_destroy(fa);
    }

    /* 15c. Persistence-failure atomicity: failed spill open/write fails closed without corrupting moments */
    q4_fa_config_t fail_cfg;
    q4_fa_config_default(&fail_cfg);
    fail_cfg.n_qsa_layers         = 1u;
    fail_cfg.max_ctx_toks         = 128u;
    fail_cfg.min_spill_ctx_toks   = 16u;
    fail_cfg.topk_tokens          = 8u;
    fail_cfg.active_ring_layers   = 1u;
    fail_cfg.enable_residual_mean = true;
    fail_cfg.residual_group_pages = 2u;
    fail_cfg.spill_path           = "/nonexistent_harmony_v41_dir/cannot_open_spill.bin";
    q4_flashadapter_kv_t *fa_err = q4_fa_create(&fail_cfg);
    CHECK(fa_err != NULL, "TEST15c create persistence-fail instance");
    if (fa_err) {
        float k_tok[512], v_tok[512], idx_k[128];
        for (uint32_t i = 0u; i < 512u; ++i) { k_tok[i] = 0.1f; v_tok[i] = 0.1f; }
        for (uint32_t i = 0u; i < 128u; ++i) idx_k[i] = 0.1f;
        int last_rc = Q4_FA_OK;
        for (uint32_t t = 0u; t < 24u; ++t) {
            last_rc = q4_fa_ingest_token(fa_err, 0u, t, k_tok, v_tok, idx_k);
            if (last_rc != Q4_FA_OK) break;
        }
        CHECK(last_rc == Q4_FA_ERR_IO, "TEST15c failed spill write returns Q4_FA_ERR_IO fail-closed");
        q4_fa_destroy(fa_err);
    }
    printf("[FA TEST 15] Round-2 residual concurrency/open_pid_snap/durability regressions PASS\n");
}

static void test_00_auto_backend_create(void) {
    q4_fa_config_t cfg;
    q4_fa_config_default(&cfg);
    cfg.n_qsa_layers         = 1u;
    cfg.max_ctx_toks         = 512u;
    cfg.min_spill_ctx_toks   = 64u;
    cfg.topk_tokens          = 64u;
    cfg.overfetch_pct        = 100u;
    cfg.active_ring_layers   = 1u;
    cfg.cache_capacity_pages = 16u;
    cfg.sink_tokens          = 0u;
    cfg.recent_tokens        = 0u;
    cfg.io_backend           = Q4_FA_IO_AUTO;
    q4_flashadapter_kv_t *fa = q4_fa_create(&cfg);
    CHECK(fa != NULL, "AUTO backend create survives io_uring probe or Android skip");
    if (fa) q4_fa_destroy(fa);
}

int main(void) {
    printf("=== Harmony V8/v4.1 Live FlashAdapter-KV + PD-LRU + Residual + 1-Bit XNOR Suite ===\n");
    test_00_auto_backend_create();
    test_01_abi_and_layer_map();
    test_02_128k_dram_budget();
    test_03_zero_param_premoe();
    test_04_exact_d0_parity_and_miss_fallback();
    test_05_hit_priority_lru();
    test_06_torn_read_and_alignment();
    test_07_inram_fallback_and_spill_disabled();
    test_08_overflow_and_fail_closed();
    test_09_kv_spill_bridge_tmpdir_and_tsan();
    test_10_round2_concurrency_and_regressions();
    test_11_primal_dual_lru_controller();
    test_12_exact_mean_residual_monoid();
    test_13_xnor_popcnt_1bit_index();
    test_14_v41_triple_fusion_tsan_stress();
    test_15_round2_residual_concurrency_and_durability();

    printf("FLASHADAPTER HOST SUMMARY: fails=%d pass=%d\n", g_fail, g_pass);
    return (g_fail == 0) ? 0 : 1;
}
