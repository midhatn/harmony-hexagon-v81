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

int main(void) {
    printf("=== Harmony V8 Live FlashAdapter-KV + #217 TurboQuant + kv_spill Suite ===\n");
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

    printf("FLASHADAPTER HOST SUMMARY: fails=%d pass=%d\n", g_fail, g_pass);
    return (g_fail == 0) ? 0 : 1;
}
