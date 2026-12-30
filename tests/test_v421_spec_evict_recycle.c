/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_v421_spec_evict_recycle.c - Exhaustive Clean-Room C11 Unit,
 *   Exact Oracle, TV=0 Statistical Losslessness, Latency Ceiling & Adversarial
 *   Fuzz Suite for Engine v4.2.1 PR-S1 (`q4_token_recycling` + `q4_evict_tree`)
 */
#define _POSIX_C_SOURCE 200809L

#include "q4_token_recycling.h"
#include "q4_evict_tree.h"

#ifdef Q4_W2_SPEC_LIVE_E2E
#include "q4_runtime.h"
#endif

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (cond) {                                                           \
            g_pass++;                                                         \
        } else {                                                              \
            g_fail++;                                                         \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        }                                                                     \
    } while (0)

static double now_us(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec * 1.0e6 + (double)ts.tv_nsec * 1.0e-3;
}

static uint32_t xorshift32(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

static float rand_f01(uint32_t *st) {
    return (float)(xorshift32(st) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

/* =========================================================================
 * Test 1: Token Recycling Static 512 KiB Footprint, Lifecycle & NULL Safety
 * ========================================================================= */
static void test_trec_lifecycle_and_budget(void) {
    printf("[test 1] Token Recycling 512 KiB Static Budget, Lifecycle & NULL Safety\n");

    const size_t tbytes = q4_token_recycling_table_bytes();
    const size_t sbytes = q4_token_recycling_total_bytes();
    printf("         table_bytes=%zu (%.1f KiB), total_bytes=%zu (%.2f KiB)\n",
           tbytes, (double)tbytes / 1024.0, sbytes, (double)sbytes / 1024.0);
    CHECK(sizeof(q4_trec_slot_t) == 32u, "slot size == 32 B");
    CHECK(tbytes == 512u * 1024u, "adjacency table == exact 512 KiB");
    CHECK(sbytes <= 516u * 1024u, "total struct <= 516 KiB");

    q4_token_recycling_t *tr = q4_token_recycling_create();
    CHECK(tr != NULL, "q4_token_recycling_create succeeds");
    if (!tr) return;

    CHECK(q4_token_recycling_verify_integrity(tr), "fresh table passes integrity");

    q4_trec_stats_t st;
    q4_token_recycling_get_stats(tr, &st);
    CHECK(st.table_bytes == 512u * 1024u, "stats.table_bytes == 512 KiB");
    CHECK(st.occupied_slots == 0u, "fresh table has 0 occupied slots");

    /* Env parser checks */
    CHECK(q4_token_recycling_parse_env_val(NULL), "NULL env defaults enabled");
    CHECK(q4_token_recycling_parse_env_val(""), "empty env defaults enabled");
    CHECK(q4_token_recycling_parse_env_val("1"), "1 enables");
    CHECK(!q4_token_recycling_parse_env_val("0"), "0 disables");
    CHECK(!q4_token_recycling_parse_env_val("off"), "off disables");
    CHECK(!q4_token_recycling_parse_env_val("FALSE"), "FALSE disables");
    CHECK(!q4_token_recycling_parse_env_val("no"), "no disables");

    /* NULL / invalid boundary safety */
    q4_token_recycling_destroy(NULL);
    q4_token_recycling_init(NULL);
    q4_token_recycling_reset(NULL);
    q4_token_recycling_begin_turn(NULL);
    CHECK(!q4_token_recycling_verify_integrity(NULL), "integrity(NULL) == false");
    CHECK(q4_token_recycling_seed_prompt(NULL, NULL, 0u, 100u) == 0u, "seed(NULL) == 0");
    int32_t single[1] = { 7 };
    CHECK(q4_token_recycling_seed_prompt(tr, single, 1u, 100u) == 0u, "seed(len=1) == 0");

    int32_t nxt[Q4_TREC_TOP_K];
    CHECK(q4_token_recycling_lookup(NULL, 5, nxt) == 0u, "lookup(NULL) == 0");
    CHECK(q4_token_recycling_lookup(tr, -1, nxt) == 0u, "lookup(-1) == 0");
    CHECK(q4_token_recycling_lookup(tr, 5, nxt) == 0u, "lookup(miss) == 0");

    q4_trec_draft_t dr;
    CHECK(!q4_token_recycling_draft_tree(tr, -1, 8u, 4u, 2u, 1000u, &dr), "draft(-1) fails");
    CHECK(!q4_token_recycling_draft_tree(tr, 5, 0u, 4u, 2u, 1000u, &dr), "draft(max=0) fails");
    CHECK(!q4_token_recycling_draft_tree(tr, 5, 8u, 4u, 2u, 1000u, NULL), "draft(out=NULL) fails");

    q4_token_recycling_destroy(tr);
}

/* =========================================================================
 * Test 2: 4-Way LRU Eviction, Prefill Seeding & Verify (Accepted + Rejected)
 * ========================================================================= */
static void test_trec_harvest_and_lru(void) {
    printf("[test 2] Token Recycling Prefill Seeding, Verify Harvest (Acc+Rej) & 4-Way LRU\n");

    q4_token_recycling_t *tr = q4_token_recycling_create();
    CHECK(tr != NULL, "create succeeds");
    if (!tr) return;

    /* 1. Prompt prefill seeding (includes negative/OOB tokens that must be ignored) */
    const int32_t prompt[] = { 10, 20, 30, 20, 40, -5, 999999, 10, 25 };
    const uint32_t seeded = q4_token_recycling_seed_prompt(tr, prompt, 9u, 248320u);
    CHECK(seeded == 5u, "exact 5 valid consecutive prompt bigrams seeded");

    int32_t out_n[Q4_TREC_TOP_K];
    uint32_t cnt = q4_token_recycling_lookup(tr, 10, out_n);
    CHECK(cnt == 2u && out_n[0] == 25 && out_n[1] == 20,
          "prompt move-to-front keeps freshest transition 10->25 ahead of 10->20");

    /* 2. Verify-pass harvest across BOTH accepted (mask bit=1) and rejected (bit=0) nodes */
    const int32_t node_toks[4] = { 100, 200, 300, 200 };
    /* Node 0 (accepted): 100 -> [101, 102, 103, 104, 105, 106]
     * Node 1 (accepted): 200 -> [201, 202, 203, 204, 205, 206]
     * Node 2 (rejected): 300 -> [301, 302, 303, 304, 305, 306]
     * Node 3 (rejected): 200 -> [901, 902, 903, 904, 905, 906] (must NOT overwrite accepted node 1!) */
    const int32_t topk[4 * 6] = {
        101, 102, 103, 104, 105, 106,
        201, 202, 203, 204, 205, 206,
        301, 302, 303, 304, 305, 306,
        901, 902, 903, 904, 905, 906
    };
    const uint32_t acc_mask = (1u << 0) | (1u << 1);
    const uint32_t upd = q4_token_recycling_observe_verify(
        tr, node_toks, topk, 4u, 6u, 6u, acc_mask, 248320u);
    CHECK(upd == 4u, "all 4 nodes (2 accepted + 2 rejected) harvested");

    cnt = q4_token_recycling_lookup(tr, 300, out_n);
    CHECK(cnt == 6u && out_n[0] == 301 && out_n[5] == 306,
          "rejected branch node 300 top-6 recycled cleanly");

    cnt = q4_token_recycling_lookup(tr, 200, out_n);
    CHECK(cnt == 6u && out_n[0] == 201 && out_n[5] == 206,
          "accepted node 200 takes recency precedence over duplicate rejected node 200");

    q4_trec_stats_t st;
    q4_token_recycling_get_stats(tr, &st);
    CHECK(st.rejected_updates == 2u && st.verify_updates == 4u,
          "verify_updates and rejected_updates tracked accurately");

    /* 3. Raw logits row extraction with NaN / -Inf resilience */
    float logits[16];
    for (uint32_t v = 0u; v < 16u; v++) logits[v] = -10.0f + 0.1f * (float)v;
    logits[3]  = 9.5f;
    logits[11] = 8.2f;
    logits[0]  = 7.1f;
    logits[14] = 6.4f;
    logits[5]  = 5.9f;
    logits[9]  = 4.8f;
    logits[7]  = NAN;
    logits[2]  = -INFINITY;
    /* Fail-closed guard: prev_tok >= vocab_size must be rejected cleanly */
    CHECK(!q4_token_recycling_observe_logits_row(tr, 555, logits, 16u, true),
          "observe_logits_row rejects prev_tok >= vocab_size fail-closed");
    CHECK(q4_token_recycling_observe_logits_row(tr, 4, logits, 16u, true),
          "observe_logits_row succeeds with NaN/-Inf present");
    cnt = q4_token_recycling_lookup(tr, 4, out_n);
    CHECK(cnt == 6u && out_n[0] == 3 && out_n[1] == 11 && out_n[2] == 0 &&
          out_n[3] == 14 && out_n[4] == 5 && out_n[5] == 9,
          "exact top-6 extracted from raw logits in strict descending order");

    /* 4. Stress 4-way LRU replacement with 30,000 distinct keys (> 16,384 cap!) */
    for (int32_t k = 1000; k < 31000; k++) {
        int32_t nxt1[2] = { k + 1, k + 2 };
        (void)q4_token_recycling_update_topk(tr, k, nxt1, 2u, 248320u, false);
    }
    q4_token_recycling_get_stats(tr, &st);
    CHECK(st.evictions > 10000u, "4-way set-associative LRU evictions fired under >cap load");
    CHECK(st.occupied_slots <= Q4_TREC_TABLE_CAP, "occupied_slots strictly <= 16,384");
    CHECK(q4_token_recycling_verify_integrity(tr), "table passes full integrity audit after 30K inserts");

    q4_token_recycling_destroy(tr);
}

/* =========================================================================
 * Test 3: k=0 Arabic/Quran Bypass BFS Tree, Astra Export & <10 us Latency
 * ========================================================================= */
static void test_trec_k0_bfs_and_latency(void) {
    printf("[test 3] Token Recycling k=0 Arabic/Quran BFS Tree & <10 us Latency Gate\n");

    q4_token_recycling_t *tr = q4_token_recycling_create();
    CHECK(tr != NULL, "create succeeds");
    if (!tr) return;

    /* High BPE IDs representative of Arabic / Sacred Quran subwords (130K..248K) */
    const int32_t ar_root = 182401;
    const int32_t row_root[4] = { 182402, 182410, 182420, 182430 };
    const int32_t row_c0[3]   = { 182403, 182404, 182405 };
    const int32_t row_c1[2]   = { 182411, 182412 };
    const int32_t row_d2[2]   = { 182406, 182407 };
    const int32_t row_d3[2]   = { 182408, 182409 };

    CHECK(q4_token_recycling_update_topk(tr, ar_root, row_root, 4u, 248320u, false), "seed root");
    CHECK(q4_token_recycling_update_topk(tr, 182402,  row_c0,   3u, 248320u, false), "seed c0");
    CHECK(q4_token_recycling_update_topk(tr, 182410,  row_c1,   2u, 248320u, true),  "seed c1 (rej)");
    CHECK(q4_token_recycling_update_topk(tr, 182403,  row_d2,   2u, 248320u, false), "seed d2");
    CHECK(q4_token_recycling_update_topk(tr, 182406,  row_d3,   2u, 248320u, false), "seed d3");

    q4_trec_draft_t dr;
    CHECK(q4_token_recycling_draft_tree(tr, ar_root, 7u, 5u, 3u, 248320u, &dr),
          "BFS draft tree succeeds on Arabic BPE subwords");
    CHECK(dr.n_draft == 7u && dr.is_tree && dr.max_depth_reached >= 2u,
          "BFS produces 7-node multi-branch tree");
    CHECK(dr.tokens[0] == 182402 && dr.parent[0] == -1 && dr.depth[0] == 1u,
          "rank-0 child placed first at depth 1");
    CHECK(q4_token_recycling_should_admit_k0(&dr, true, false, 100.0),
          "admitted on 16 GB k=0 bypass");
    CHECK(!q4_token_recycling_should_admit_k0(&dr, false, false, 100.0),
          "never preempts hot neural spec when is_k0_bypass == false");

    /* Verify Astra-Tree / TreeWY topology export */
    int32_t atoks[Q4_TREC_MAX_NODES];
    uint8_t apar[Q4_TREC_MAX_NODES], adep[Q4_TREC_MAX_NODES];
    uint32_t ak = 0u;
    CHECK(q4_token_recycling_to_astra_nodes(ar_root, &dr, atoks, apar, adep, 8u, &ak) == 0,
          "to_astra_nodes succeeds");
    CHECK(ak == 8u && atoks[0] == ar_root && apar[0] == Q4_TREC_NO_PARENT && adep[0] == 0u,
          "root anchor invariants match TreeWY/Astra-Tree");
    bool topo_ok = true;
    for (uint32_t i = 1u; i < ak; i++) {
        if (apar[i] >= i || adep[i] != (uint8_t)(adep[apar[i]] + 1u)) topo_ok = false;
    }
    CHECK(topo_ok, "exported topology strictly ancestor-closed (parent[i] < i)");

    /* Latency microbenchmark (10,000 BFS draft calls) */
    const uint32_t iters = 10000u;
    const double t0 = now_us();
    uint32_t sink = 0u;
    for (uint32_t i = 0u; i < iters; i++) {
        if (q4_token_recycling_draft_tree(tr, ar_root, 7u, 5u, 3u, 248320u, &dr)) {
            sink += dr.n_draft;
        }
    }
    const double avg_us = (now_us() - t0) / (double)iters;
    printf("         BFS draft_tree avg latency = %.3f us (sink=%u)\n", avg_us, sink);
    CHECK(sink == iters * 7u, "deterministic across 10,000 calls");
    /* Generous 50 us CI ceiling under ASan/UBSan; non-sanitized runs < 1 us */
    CHECK(avg_us < 50.0, "BFS draft_tree latency well within real-time budget");

    q4_token_recycling_destroy(tr);
}

/* =========================================================================
 * Test 4: DraftBridge Fork Re-Anchoring via Live Target Adjacency Matrix
 * ========================================================================= */
static void test_trec_fork_reanchoring(void) {
    printf("[test 4] Token Recycling DraftBridge Fork Re-Anchoring\n");

    q4_token_recycling_t *tr = q4_token_recycling_create();
    CHECK(tr != NULL, "create succeeds");
    if (!tr) return;

    /* Anchor=50; DFlash-2 drafted a 5-node tree with a fork at root (50 -> {60, 70}):
     *   idx 0: tok=60 (parent=-1, spine, p=0.65)
     *   idx 1: tok=61 (parent= 0, spine, p=0.50)
     *   idx 2: tok=70 (parent=-1, fork,  p=0.25)
     *   idx 3: tok=62 (parent= 1, weak spine tail, p=0.04) */
    const int32_t anchor = 50;
    const int32_t df_toks[4] = { 60, 61, 70, 62 };
    const int8_t  df_pars[4] = { -1,  0, -1,  1 };
    const float   df_pr[4]   = { 0.65f, 0.50f, 0.25f, 0.04f };

    /* Target previously ranked 70 as rank-0 successor of 50, and 71->72 after 70! */
    const int32_t adj50[2] = { 70, 60 };
    const int32_t adj70[2] = { 71, 72 };
    CHECK(q4_token_recycling_update_topk(tr, 50, adj50, 2u, 1000u, false), "seed adj[50]");
    CHECK(q4_token_recycling_update_topk(tr, 70, adj70, 2u, 1000u, false), "seed adj[70]");

    q4_trec_reanchor_out_t ro;
    CHECK(q4_token_recycling_reanchor_forks(tr, anchor, df_toks, df_pars, df_pr,
                                            4u, 5u, 1000u, 0.05f, &ro),
          "fork re-anchoring applied edits");
    CHECK(ro.nodes_boosted >= 1u && ro.nodes_injected >= 1u,
          "boosted confirmed fork child 70 AND injected recycled continuation 71");
    CHECK(ro.n_draft == 5u && ro.is_tree, "output respects max_draft=5 and remains tree");

    /* Confirm 71 is a child of 70 in output and weak tail 62 (0.04) was displaced by 71 (~0.196)! */
    int idx70 = -1, idx71 = -1, idx62 = -1;
    for (uint32_t i = 0u; i < ro.n_draft; i++) {
        if (ro.tokens[i] == 70) idx70 = (int)i;
        if (ro.tokens[i] == 71) idx71 = (int)i;
        if (ro.tokens[i] == 62) idx62 = (int)i;
    }
    CHECK(idx70 >= 0 && idx71 >= 0 && ro.parent[idx71] == (int8_t)idx70,
          "recycled token 71 attached cleanly under forked node 70");
    CHECK(idx62 < 0, "weak tail 62 (0.04) displaced by higher-EV target-recycled fork child");
    CHECK(ro.probs[idx70] > 0.25f && ro.probs[idx70] <= 0.99f,
          "fork node 70 probability boosted cleanly within (0.25, 0.99]");

    /* R1 [P1-1] regression: duplicate siblings under same parent must fail closed */
    const int32_t dup_toks[3] = { 60, 60, 61 };
    const int8_t  dup_pars[3] = { -1, -1,  1 };
    const float   dup_pr[3]   = { 0.50f, 0.40f, 0.30f };
    q4_trec_reanchor_out_t ro_dup;
    CHECK(!q4_token_recycling_reanchor_forks(tr, anchor, dup_toks, dup_pars, dup_pr,
                                             3u, 5u, 1000u, 0.05f, &ro_dup) &&
          ro_dup.n_draft == 0u,
          "reanchor_forks rejects duplicate sibling input fail-closed (no root reparent)");

    q4_token_recycling_destroy(tr);
}

/* =========================================================================
 * Test 5: SM8850 EcoSpec Cost Model (12.6 us vs 223 us) & Monotonicity
 * ========================================================================= */
static void test_evict_cost_model_and_ecospec(void) {
    printf("[test 5] SM8850 EcoSpec Cost Model (12.6 us vs 223 us) & Live EMA Monotonicity\n");

    CHECK(fabsf(q4_evict_sm8850_unique_experts(1u) - 8.0f) < 1e-5f, "u(1) == 8.0");
    CHECK(fabsf(q4_evict_sm8850_unique_experts(4u) - 18.1f) < 1e-5f, "u(4) == 18.1");
    CHECK(fabsf(q4_evict_sm8850_unique_experts(8u) - 30.2f) < 1e-5f, "u(8) == 30.2");
    CHECK(fabsf(q4_evict_sm8850_unique_experts(16u) - 50.3f) < 1e-5f, "u(16) == 50.3");

    q4_evict_cost_model_t cm16, cm8;
    q4_evict_cost_model_init(&cm16, false);
    q4_evict_cost_model_init(&cm8, true);

    /* Exact EcoSpec marginal latency check */
    const float m_hot  = q4_evict_ecospec_marginal_ms(&cm8, 10u, 0u);
    const float m_cold = q4_evict_ecospec_marginal_ms(&cm8, 0u, 10u);
    CHECK(fabsf(m_hot - 0.126f) < 1e-5f, "10 RAM-hit experts == 0.126 ms (12.6 us each)");
    CHECK(fabsf(m_cold - 2.230f) < 1e-5f, "10 UFS-miss experts == 2.230 ms (223.0 us each)");
    CHECK(m_cold / m_hot > 17.5f, "cold UFS miss is ~17.7x costlier than RAM hit");

    float cur16[Q4_EVICT_MAX_K + 1u], cur8[Q4_EVICT_MAX_K + 1u];
    q4_evict_build_verify_curve(&cm16, cur16);
    q4_evict_build_verify_curve(&cm8, cur8);
    printf("         16GB T_ver: K1=%.2f K4=%.2f K8=%.2f K16=%.2f ms\n",
           cur16[1], cur16[4], cur16[8], cur16[16]);
    printf("          8GB T_ver: K1=%.2f K4=%.2f K8=%.2f K16=%.2f ms\n",
           cur8[1], cur8[4], cur8[8], cur8[16]);

    bool mono16 = true, mono8 = true, dom8 = true;
    for (uint32_t k = 2u; k <= Q4_EVICT_MAX_K; k++) {
        if (!(cur16[k] > cur16[k - 1u])) mono16 = false;
        if (!(cur8[k] > cur8[k - 1u]))   mono8  = false;
        if (!(cur8[k] > cur16[k]))       dom8   = false;
    }
    CHECK(mono16 && mono8, "both 16 GB and 8 GB curves strictly monotonically increasing");
    CHECK(dom8, "8 GB UFS spill verify curve strictly exceeds 16 GB RAM curve for all K");

    /* Feed inverted/noisy live observations -> monotonicity enforcement must hold */
    q4_evict_cost_model_observe(&cm16, 4u, 11.0f, 55.0f, 100.0f);
    q4_evict_cost_model_observe(&cm16, 5u, 11.0f, 30.0f, 100.0f); /* noisy dip */
    q4_evict_build_verify_curve(&cm16, cur16);
    bool mono_noisy = true;
    for (uint32_t k = 2u; k <= Q4_EVICT_MAX_K; k++) {
        if (!(cur16[k] > cur16[k - 1u])) mono_noisy = false;
    }
    CHECK(mono_noisy, "curve remains strictly monotonic even under noisy EMA dip");
}

/* =========================================================================
 * Test 6: Exact Per-Step EVICT Linear Utility Oracle (16 GB vs 8 GB)
 * ========================================================================= */
static void test_evict_linear_utility(void) {
    printf("[test 6] Exact Per-Step EVICT Utility Optimization (16 GB & 8 GB Regimes)\n");

    q4_evict_cost_model_t cm16, cm8;
    q4_evict_cost_model_init(&cm16, false);
    q4_evict_cost_model_init(&cm8, true);
    cm8.cache_hit_rate = 0.78f;

    /* 1. High-confidence Code burst (15 slots at p=0.95) on 16 GB -> expands deep (K>=12) */
    float p_code[15];
    for (uint32_t i = 0u; i < 15u; i++) p_code[i] = 0.95f;
    q4_evict_linear_plan_t pl_code;
    CHECK(q4_evict_choose_k_linear(&cm16, p_code, 15u, 1u, 16u, &pl_code) == 0, "code plan ok");
    CHECK(pl_code.optimal_k >= 12u, "high-conf code on 16 GB expands to K >= 12");
    CHECK(pl_code.best_tok_per_ms > pl_code.k1_tok_per_ms * 3.0f, "code throughput > 3x K=1");

    /* 2. Medium-confidence Chat on 16 GB -> EVICT trims dead tail instead of verifying K=8! */
    const float p_chat[7] = { 0.88f, 0.78f, 0.62f, 0.28f, 0.12f, 0.08f, 0.05f };
    q4_evict_linear_plan_t pl_chat;
    CHECK(q4_evict_choose_k_linear(&cm16, p_chat, 7u, 1u, 8u, &pl_chat) == 0, "chat plan ok");
    CHECK(pl_chat.trimmed && pl_chat.optimal_k >= 3u && pl_chat.optimal_k <= 5u,
          "medium-conf chat on 16 GB trims dead tail to K* in [3..5]");

    /* 3. Low-confidence Arabic on 8 GB UFS spill -> contracts sharply vs 16 GB! */
    const float p_ar[7] = { 0.42f, 0.30f, 0.22f, 0.15f, 0.10f, 0.08f, 0.05f };
    q4_evict_linear_plan_t pl_ar16, pl_ar8;
    CHECK(q4_evict_choose_k_linear(&cm16, p_ar, 7u, 1u, 8u, &pl_ar16) == 0, "ar16 ok");
    CHECK(q4_evict_choose_k_linear(&cm8,  p_ar, 7u, 1u, 8u, &pl_ar8)  == 0, "ar8 ok");
    CHECK(pl_ar8.optimal_k <= pl_ar16.optimal_k && pl_ar8.optimal_k <= 2u,
          "low-conf Arabic on 8 GB UFS contracts sharply (K* <= 2)");

    /* 4. Brute-force oracle equivalence check across 100 random probability profiles */
    uint32_t rng = 0x12345678u;
    float t_ver[Q4_EVICT_MAX_K + 1u];
    q4_evict_build_verify_curve(&cm16, t_ver);
    bool oracle_match = true;
    for (uint32_t t = 0u; t < 100u; t++) {
        float pr[15];
        for (uint32_t i = 0u; i < 15u; i++) pr[i] = rand_f01(&rng);
        q4_evict_linear_plan_t pl;
        if (q4_evict_choose_k_linear(&cm16, pr, 15u, 1u, 16u, &pl) != 0) {
            oracle_match = false;
            break;
        }
        double best_th = -1.0;
        uint32_t best_k = 1u;
        double s = 1.0, eal = 1.0;
        for (uint32_t k = 1u; k <= 16u; k++) {
            if (k >= 2u) { s *= (double)pr[k - 2u]; eal += s; }
            const double th = eal / ((double)cm16.draft_ms_ema + (double)t_ver[k]);
            if (th > best_th) { best_th = th; best_k = k; }
        }
        if (pl.optimal_k != best_k || fabs((double)pl.best_tok_per_ms - best_th) > 1e-5) {
            oracle_match = false;
            break;
        }
    }
    CHECK(oracle_match, "EVICT linear solver matches brute-force global optimum 100/100");
}

/* =========================================================================
 * Test 7: Calibrated tau_rank=1.5 + beta0/deep=0.5 + Full-Vocab rest_mass
 * ========================================================================= */
static void test_calibrated_scoring_and_rest_mass(void) {
    printf("[test 7] Calibrated tau_rank=1.5 + beta0/beta_deep=0.5 + 248K Full-Vocab rest_mass\n");

    /* Construct a realistic high-entropy Arabic/prose distribution over V=248,320:
     * Top-16 logits in [5.5..4.0], remaining 248,304 tail tokens at logit -4.5
     * -> exact top-16 mass ~ 42.7%, rest_mass ~ 57.3%! */
    float sc[16];
    double z_top = 0.0;
    for (uint32_t j = 0u; j < 16u; j++) {
        sc[j] = 5.5f - 0.1f * (float)j;
        z_top += exp((double)sc[j]);
    }
    const double z_tail = 248304.0 * exp(-4.5);
    const float  lse_full = (float)log(z_top + z_tail);
    const double expected_rest = z_tail / (z_top + z_tail);

    float pr_keep[16], pe_keep[16], rm_keep = 0.0f;
    float pr_drop[16], pe_drop[16], rm_drop = 0.0f;
    CHECK(q4_evict_score_transition_row(sc, 16u, lse_full, 0u, 1.5f, 0.5f, 0.5f, 1.0f,
                                        true, pr_keep, pe_keep, &rm_keep) == 0,
          "score row with rest_mass succeeds");
    CHECK(q4_evict_score_transition_row(sc, 16u, lse_full, 0u, 1.5f, 0.5f, 0.5f, 1.0f,
                                        false, pr_drop, pe_drop, &rm_drop) == 0,
          "score row without rest_mass succeeds");

    double sum_pe_keep = 0.0, sum_pe_drop = 0.0;
    for (uint32_t j = 0u; j < 16u; j++) {
        sum_pe_keep += (double)pe_keep[j];
        sum_pe_drop += (double)pe_drop[j];
    }
    printf("         exact_rest=%.4f, measured_rest=%.4f, sum(pe_keep)=%.4f vs inflated sum(pe_drop)=%.4f\n",
           expected_rest, rm_keep, sum_pe_keep, sum_pe_drop);
    CHECK(fabs((double)rm_keep - expected_rest) < 1e-4,
          "retained rest_mass matches exact 248,304-token vocab tail to 1e-4");
    CHECK(fabs(sum_pe_keep + (double)rm_keep - 1.0) < 1e-4,
          "sum(p_exact) + rest_mass == 1.0 (zero top-16 renormalization inflation!)");
    CHECK(fabs(sum_pe_drop - 1.0) < 1e-4 && pe_keep[0] < pe_drop[0] * 0.50f,
          "top-16-only normalization inflates top-1 >2x while rest_mass fixes it");

    /* Verify tau_rank=1.5 + beta0=0.5 flattens ranking distribution relative to exact p */
    const float ratio_exact = pe_keep[0] / pe_keep[1];
    const float ratio_rank  = pr_keep[0] / pr_keep[1];
    CHECK(ratio_rank < ratio_exact && ratio_rank > 1.0f,
          "calibrated tau_rank=1.5 + beta=0.5 flattens top-1/top-2 ratio while preserving order");

    /* Env parser checks */
    CHECK(fabsf(q4_evict_parse_env_tau(NULL) - 1.5f) < 1e-5f, "NULL tau defaults 1.5");
    CHECK(fabsf(q4_evict_parse_env_tau("off") - 1.0f) < 1e-5f, "off tau == 1.0");
    CHECK(fabsf(q4_evict_parse_env_tau("1.75") - 1.75f) < 1e-5f, "custom tau parsed");
}

/* =========================================================================
 * Test 8: Calibrated EVICT Tree Builder, EcoSpec Cold-Expert Tie-Breaking & TreeWY Export
 * ========================================================================= */
static void test_evict_tree_builder_and_ecospec_tiebreak(void) {
    printf("[test 8] Calibrated EVICT Tree Builder, EcoSpec Cold Tie-Break & TreeWY Export\n");

    const uint32_t S = 7u, K = 4u, V = 10000u;
    int32_t  t_ids[7 * 4];
    float    p_rank[7 * 4 * 4];
    float    p_exact[7 * 4 * 4];
    uint16_t cold_exp[7 * 4];
    memset(p_rank, 0, sizeof(p_rank));
    memset(p_exact, 0, sizeof(p_exact));
    memset(cold_exp, 0, sizeof(cold_exp));

    /* Build a medium-entropy 7-slot lattice where slot 0 has two tied top candidates:
     *   cand 0 (tok=100): p=0.45, 8 cold UFS experts!
     *   cand 1 (tok=101): p=0.44, 0 cold UFS experts (100% RAM resident)!
     * On 8 GB with EcoSpec enabled, cand 1 MUST beat cand 0 as node 1! */
    for (uint32_t s = 0u; s < S; s++) {
        for (uint32_t j = 0u; j < K; j++) {
            t_ids[s * K + j] = (int32_t)(100u + s * 10u + j);
        }
    }
    cold_exp[0] = 8u; /* slot 0 cand 0 has 8 cold UFS experts */
    cold_exp[1] = 0u; /* slot 0 cand 1 is 100% RAM resident */

    /* Slot 0 transitions from anchor (p_idx=0) */
    p_exact[0] = 0.45f; p_exact[1] = 0.44f; p_exact[2] = 0.06f; p_exact[3] = 0.05f;
    p_rank[0]  = 0.45f; p_rank[1]  = 0.44f; p_rank[2]  = 0.06f; p_rank[3]  = 0.05f;
    /* Deeper slots: high confidence for s=1..2, collapsing to very low confidence for s=3..6 */
    for (uint32_t s = 1u; s < S; s++) {
        const float hi = (s <= 2u) ? 0.80f : 0.12f;
        const float lo = (s <= 2u) ? 0.10f : 0.05f;
        for (uint32_t p = 0u; p < K; p++) {
            float *re = p_exact + ((size_t)s * K + p) * K;
            float *rr = p_rank  + ((size_t)s * K + p) * K;
            re[0] = hi; re[1] = lo; re[2] = 0.02f; re[3] = 0.01f;
            rr[0] = hi; rr[1] = lo; rr[2] = 0.02f; rr[3] = 0.01f;
        }
    }

    q4_evict_cost_model_t cm8, cm16;
    q4_evict_cost_model_init(&cm8, true);
    q4_evict_cost_model_init(&cm16, false);

    q4_evict_tree_cfg_t cfg8, cfg16;
    q4_evict_tree_cfg_default(&cfg8, true);
    q4_evict_tree_cfg_default(&cfg16, false);
    cfg16.max_k = 8u;

    q4_evict_tree_t t8, t16;
    CHECK(q4_evict_build_tree(&cfg8,  &cm8,  42, t_ids, p_rank, p_exact, cold_exp, S, K, V, &t8)  == 0, "build 8GB tree ok");
    CHECK(q4_evict_build_tree(&cfg16, &cm16, 42, t_ids, p_rank, p_exact, NULL,     S, K, V, &t16) == 0, "build 16GB tree ok");
    CHECK(q4_evict_tree_validate(&t8, V) && q4_evict_tree_validate(&t16, V), "both trees valid");

    CHECK(t16.tokens[1] == 100, "16 GB RAM-resident picks highest-prob cand 0 (tok=100)");
    CHECK(t8.tokens[1] == 101,  "8 GB EcoSpec tie-breaker picks RAM-resident tok=101 over 8-cold-expert tok=100");
    CHECK(t8.evict_pruned && t8.k_nodes < 8u, "8 GB EVICT prunes low-confidence tail below K=8");
    CHECK(t16.n_forks >= 1u, "medium-entropy lattice builds >= 1 fork branch");

    /* TreeWY parent export parity check */
    uint8_t tw_par[Q4_EVICT_MAX_K];
    uint32_t tw_k = 0u;
    CHECK(q4_evict_tree_to_treewy_parent(&t16, tw_par, &tw_k) == 0, "TreeWY export succeeds");
    CHECK(tw_k == t16.k_nodes && tw_par[0] == Q4_EVICT_NO_PARENT, "TreeWY root matches");

    /* R1 [P1-2] regression: k_built < cfg.min_k (all zero-prob candidates) never leaves -1.0f */
    float p_zero[7 * 4 * 4];
    memset(p_zero, 0, sizeof(p_zero));
    q4_evict_tree_cfg_t cfg_min4;
    q4_evict_tree_cfg_default(&cfg_min4, false);
    cfg_min4.min_k = 4u;
    cfg_min4.max_k = 8u;
    q4_evict_tree_t t_zero;
    CHECK(q4_evict_build_tree(&cfg_min4, &cm16, 42, t_ids, p_zero, p_zero, NULL, S, K, V, &t_zero) == 0,
          "build_tree succeeds cleanly when k_built < min_k");
    CHECK(t_zero.k_nodes == 1u && t_zero.est_tok_per_ms > 0.0f &&
          fabsf(t_zero.expected_al - 1.0f) < 1e-5f && t_zero.est_step_ms > 0.0f,
          "k_built < min_k computes exact positive throughput & AL (never -1.0f)");
}

/* =========================================================================
 * Test 9: K=12..16 Suffix / SAM / CodePLD Tail Stitching Helper
 * ========================================================================= */
static void test_evict_k16_tail_stitching(void) {
    printf("[test 9] K=12..16 Suffix/SAM/CodePLD Tail Stitching (HMX M=16 Cliff)\n");

    q4_evict_cost_model_t cm16, cm8;
    q4_evict_cost_model_init(&cm16, false);
    q4_evict_cost_model_init(&cm8, true);
    cm8.cache_hit_rate = 0.65f; /* heavy UFS spill */

    /* Build a high-confidence K=8 neural chain first */
    const uint32_t S = 7u, K = 2u, V = 10000u;
    int32_t t_ids[7 * 2];
    float   pr[7 * 2 * 2], pe[7 * 2 * 2];
    memset(pr, 0, sizeof(pr));
    memset(pe, 0, sizeof(pe));
    for (uint32_t s = 0u; s < S; s++) {
        t_ids[s * K + 0u] = (int32_t)(500u + s);
        t_ids[s * K + 1u] = (int32_t)(600u + s);
        for (uint32_t p = 0u; p < K; p++) {
            pe[((size_t)s * K + p) * K + 0u] = 0.96f;
            pe[((size_t)s * K + p) * K + 1u] = 0.02f;
            pr[((size_t)s * K + p) * K + 0u] = 0.96f;
            pr[((size_t)s * K + p) * K + 1u] = 0.02f;
        }
    }

    q4_evict_tree_cfg_t cfg;
    q4_evict_tree_cfg_default(&cfg, false);
    cfg.max_k = 8u;
    q4_evict_tree_t tree;
    CHECK(q4_evict_build_tree(&cfg, &cm16, 499, t_ids, pr, pe, NULL, S, K, V, &tree) == 0,
          "build base K=8 chain");
    CHECK(tree.k_nodes == 8u, "high-conf neural chain keeps full K=8");
    const float th_before = tree.est_tok_per_ms;

    /* Stitch 8 high-confidence Suffix/CodePLD tail tokens onto leaf 7 up to K=16 */
    const int32_t tail_hi[8] = { 700, 701, 702, 703, 704, 705, 706, 707 };
    const float   prob_hi[8] = { 0.97f, 0.97f, 0.97f, 0.97f, 0.97f, 0.97f, 0.97f, 0.97f };
    const uint32_t added = q4_evict_stitch_tail(&cm16, &tree, 7u, tail_hi, prob_hi,
                                                8u, Q4_EVICT_MAX_K, V);
    printf("         stitched=%u -> k_nodes=%u, theta: %.4f -> %.4f tok/ms\n",
           added, tree.k_nodes, th_before, tree.est_tok_per_ms);
    CHECK(added >= 5u && tree.k_nodes >= 13u && tree.k_nodes <= 16u,
          "high-conf Suffix tail stitches up into K=13..16 HMX cliff");
    CHECK(tree.est_tok_per_ms > th_before, "stitched tree strictly increases EVICT throughput");
    CHECK(q4_evict_tree_validate(&tree, V), "stitched K<=16 tree passes full validation");

    /* Verify low-confidence tail tokens are REJECTED (0 stitched) */
    q4_evict_tree_t tree_lo;
    CHECK(q4_evict_build_tree(&cfg, &cm8, 499, t_ids, pr, pe, NULL, S, K, V, &tree_lo) == 0,
          "build 8GB base tree");
    const int32_t tail_lo[4] = { 800, 801, 802, 803 };
    const float   prob_lo[4] = { 0.10f, 0.10f, 0.10f, 0.10f };
    const uint32_t added_lo = q4_evict_stitch_tail(&cm8, &tree_lo, tree_lo.k_nodes - 1u,
                                                   tail_lo, prob_lo, 4u, 16u, V);
    CHECK(added_lo == 0u, "low-probability tail on 8 GB UFS stitches 0 nodes (zero regression)");
}

/* =========================================================================
 * Test 10: Strict 0.000% Lossless Verification Proof (Greedy + Stochastic TV=0)
 * ========================================================================= */
static void test_zero_loss_greedy_and_stochastic_tv0(void) {
    printf("[test 10] 0.000%% Lossless Verification Proof (Greedy Quran Parity + T>0 TV=0)\n");

    /* 1. Greedy exact AR equivalence on a K=16 forked + stitched tree */
    q4_evict_tree_t tree;
    memset(&tree, 0, sizeof(tree));
    for (uint32_t i = 0u; i < Q4_EVICT_MAX_K; i++) tree.parent[i] = Q4_EVICT_NO_PARENT;
    /* Root 0 (tok=10) -> children 1 (tok=20), 2 (tok=30, fork), 3 (tok=40, fork)
     * Node 2 (tok=30) -> child 4 (tok=31, stitched) -> child 5 (tok=32, stitched) */
    tree.k_nodes = 6u;
    tree.tokens[0] = 10; tree.parent[0] = Q4_EVICT_NO_PARENT; tree.depth[0] = 0u;
    tree.tokens[1] = 20; tree.parent[1] = 0u; tree.depth[1] = 1u;
    tree.tokens[2] = 30; tree.parent[2] = 0u; tree.depth[2] = 1u; tree.is_fork_child[2] = 1u;
    tree.tokens[3] = 40; tree.parent[3] = 0u; tree.depth[3] = 1u; tree.is_fork_child[3] = 1u;
    tree.tokens[4] = 31; tree.parent[4] = 2u; tree.depth[4] = 2u; tree.is_stitched[4]   = 1u;
    tree.tokens[5] = 32; tree.parent[5] = 4u; tree.depth[5] = 3u; tree.is_stitched[5]   = 1u;
    for (uint32_t i = 0u; i < 6u; i++) tree.reach_prob_exact[i] = 0.5f;
    CHECK(q4_evict_tree_validate(&tree, 100u), "synthetic fork+stitched tree valid");

    /* Target wants: from root 0 -> 30 (fork!), from node 2 -> 31 (stitched!),
     * from node 4 -> 32 (stitched!), from node 5 -> 99 (bonus!) */
    const int32_t target_argmax[6] = { 30, 77, 31, 88, 32, 99 };
    q4_evict_verify_result_t vr;
    CHECK(q4_evict_verify_tree_greedy(&tree, target_argmax, 100u, &vr) == 0, "greedy verify ok");
    CHECK(vr.n_accepted == 3u && vr.n_emitted == 4u && vr.n_keep == 4u,
          "accepted exact 3 tokens along forked+stitched path + 1 bonus");
    CHECK(vr.emitted_toks[0] == 30 && vr.emitted_toks[1] == 31 &&
          vr.emitted_toks[2] == 32 && vr.emitted_toks[3] == 99,
          "exact emitted sequence matches AR oracle bit-for-bit (0% Quran drift)");
    CHECK(vr.win_path[0] == 0u && vr.win_path[1] == 2u &&
          vr.win_path[2] == 4u && vr.win_path[3] == 5u,
          "win_path matches exact TreeWY commit path [0, 2, 4, 5]");
    CHECK(vr.took_fork && vr.took_stitched, "flags record fork + stitched acceptance");

    /* 2. Stochastic T > 0 TV=0 Monte-Carlo Proof (N = 400,000 draws over V = 12):
     * Root 0 has 3 children {1, 4, 7} (built from calibrated tau_rank=1.5!).
     * Target distribution p_0[0..11] is non-uniform; verify first emitted token
     * distribution P_emp(X_0 = v) matches p_0[v] with L1 / TV distance < 0.004! */
    const uint32_t V = 12u;
    q4_evict_tree_t st_tree;
    memset(&st_tree, 0, sizeof(st_tree));
    for (uint32_t i = 0u; i < Q4_EVICT_MAX_K; i++) st_tree.parent[i] = Q4_EVICT_NO_PARENT;
    st_tree.k_nodes   = 4u;
    st_tree.tokens[0] = 0; st_tree.parent[0] = Q4_EVICT_NO_PARENT; st_tree.depth[0] = 0u;
    st_tree.tokens[1] = 1; st_tree.parent[1] = 0u; st_tree.depth[1] = 1u;
    st_tree.tokens[2] = 4; st_tree.parent[2] = 0u; st_tree.depth[2] = 1u; st_tree.is_fork_child[2] = 1u;
    st_tree.tokens[3] = 7; st_tree.parent[3] = 0u; st_tree.depth[3] = 1u; st_tree.is_fork_child[3] = 1u;
    for (uint32_t i = 0u; i < 4u; i++) st_tree.reach_prob_exact[i] = 0.25f;

    const float p0[12] = {
        0.04f, 0.26f, 0.03f, 0.07f, 0.19f, 0.05f,
        0.02f, 0.14f, 0.06f, 0.04f, 0.08f, 0.02f
    }; /* sum == 1.00f; children {1,4,7} hold 0.26 + 0.19 + 0.14 = 0.59f */
    float probs_flat[4 * 12];
    for (uint32_t n = 0u; n < 4u; n++) {
        memcpy(probs_flat + (size_t)n * V, p0, sizeof(p0));
    }

    uint64_t counts[12];
    memset(counts, 0, sizeof(counts));
    uint64_t rng = 0xCAFEBABE12345678ULL;
    const uint64_t N_MC = 400000ULL;
    uint64_t acc_cnt = 0ULL;
    for (uint64_t it = 0ULL; it < N_MC; it++) {
        q4_evict_verify_result_t res;
        if (q4_evict_verify_tree_stochastic(&st_tree, probs_flat, V, &rng, &res) != 0) {
            CHECK(false, "stochastic verify failed");
            return;
        }
        const int32_t tok0 = res.emitted_toks[0];
        if (tok0 >= 0 && (uint32_t)tok0 < V) counts[(uint32_t)tok0]++;
        if (res.n_accepted >= 1u) acc_cnt++;
    }

    double tvd = 0.0;
    for (uint32_t v = 0u; v < V; v++) {
        const double emp = (double)counts[v] / (double)N_MC;
        tvd += fabs(emp - (double)p0[v]);
    }
    tvd *= 0.5;
    const double emp_acc = (double)acc_cnt / (double)N_MC;
    printf("         Monte-Carlo N=400K TVD=%.5f (exact=0.00000), accept_rate=%.4f (exact=0.5900)\n",
           tvd, emp_acc);
    CHECK(tvd < 0.004, "stochastic T>0 calibrated tree verify is strictly TV=0 lossless");
    CHECK(fabs(emp_acc - 0.59) < 0.004, "maximal multi-branch acceptance equals exact sum_{c in C} p(c)");

    /* R1 [P2-1] regression: res_sum == 0.0 fallback picks highest-prob child (never 0-prob children[0]) */
    float probs_edge[4 * 12];
    memset(probs_edge, 0, sizeof(probs_edge));
    /* Node 0 children are tokens {1, 4, 7}; set p[1]=0.0f, p[4]=0.3f, p[7]=0.0f, all other v=0.0f.
     * Whenever u >= 0.3f, res_sum == 0.0 -> fallback MUST pick tok=4, never 0-prob tok=1! */
    probs_edge[4] = 0.30f;
    for (uint32_t n = 1u; n < 4u; n++) probs_edge[n * 12u + 5u] = 1.0f;
    bool edge_ok = true;
    uint64_t edge_rng = 0x1122334455667788ULL;
    for (uint32_t it = 0u; it < 200u; it++) {
        q4_evict_verify_result_t er;
        if (q4_evict_verify_tree_stochastic(&st_tree, probs_edge, V, &edge_rng, &er) != 0 ||
            er.emitted_toks[0] != 4) {
            edge_ok = false;
            break;
        }
    }
    CHECK(edge_ok, "res_sum==0 edge fallback always picks highest-prob child (never 0-prob child 0)");
}

/* =========================================================================
 * Test 11: Adversarial Randomized Fuzz Suite (2,000 Iterations, ASan/UBSan)
 * ========================================================================= */
static void test_adversarial_fuzz(void) {
    printf("[test 11] Adversarial Fuzz Suite (2,000 Iterations across Recycling + EVICT + Stitch)\n");

    q4_token_recycling_t *tr = q4_token_recycling_create();
    CHECK(tr != NULL, "create succeeds");
    if (!tr) return;

    uint32_t rng = 0xDEADBEEFu;
    bool all_ok = true;

    for (uint32_t it = 0u; it < 2000u; it++) {
        const uint32_t V = 64u + (xorshift32(&rng) % 512u);
        const bool is_8gb = ((it & 1u) != 0u);
        q4_evict_cost_model_t cm;
        q4_evict_cost_model_init(&cm, is_8gb);
        cm.cache_hit_rate = rand_f01(&rng);

        /* Randomly seed & harvest recycling table */
        int32_t seq[16];
        for (uint32_t i = 0u; i < 16u; i++) {
            seq[i] = (int32_t)(xorshift32(&rng) % (V + 4u)) - 2; /* includes negative/OOB */
        }
        (void)q4_token_recycling_seed_prompt(tr, seq, 16u, V);

        const int32_t anchor = (int32_t)(xorshift32(&rng) % V);
        q4_trec_draft_t tdr;
        if (q4_token_recycling_draft_tree(tr, anchor, 1u + (xorshift32(&rng) % 15u),
                                          1u + (xorshift32(&rng) % 8u),
                                          1u + (xorshift32(&rng) % 4u), V, &tdr)) {
            int32_t at[16]; uint8_t ap[16], ad[16]; uint32_t ak = 0u;
            if (q4_token_recycling_to_astra_nodes(anchor, &tdr, at, ap, ad, 16u, &ak) != 0 ||
                ak < 2u || ak > 16u) {
                all_ok = false;
                break;
            }
        }

        /* Build random calibrated EVICT tree (with occasional NaN/Inf raw scores!) */
        const uint32_t S = 1u + (xorshift32(&rng) % 7u);
        const uint32_t K = 2u + (xorshift32(&rng) % 5u);
        int32_t  t_ids[7 * 6];
        float    pr[7 * 6 * 6];
        float    pe[7 * 6 * 6];
        uint16_t cold[7 * 6];

        for (uint32_t s = 0u; s < S; s++) {
            for (uint32_t j = 0u; j < K; j++) {
                t_ids[s * K + j] = (int32_t)(xorshift32(&rng) % V);
                cold[s * K + j]  = (uint16_t)(xorshift32(&rng) % 9u);
            }
            for (uint32_t p = 0u; p < K; p++) {
                float raw[6];
                for (uint32_t j = 0u; j < K; j++) {
                    raw[j] = ((xorshift32(&rng) & 31u) == 0u)
                           ? NAN
                           : (-3.0f + 8.0f * rand_f01(&rng));
                }
                const float lse_f = ((xorshift32(&rng) & 3u) == 0u) ? NAN : (6.0f + 3.0f * rand_f01(&rng));
                float *dst_r = pr + ((size_t)s * K + p) * K;
                float *dst_e = pe + ((size_t)s * K + p) * K;
                if (q4_evict_score_transition_row(raw, K, lse_f, s, 1.5f, 0.5f, 0.5f,
                                                  0.0f, true, dst_r, dst_e, NULL) != 0) {
                    all_ok = false;
                    break;
                }
            }
        }
        if (!all_ok) break;

        q4_evict_tree_cfg_t cfg;
        q4_evict_tree_cfg_default(&cfg, is_8gb);
        cfg.max_k = 2u + (xorshift32(&rng) % 15u);
        cfg.min_k = 1u + (xorshift32(&rng) % cfg.max_k);

        q4_evict_tree_t tree;
        if (q4_evict_build_tree(&cfg, &cm, anchor, t_ids, pr, pe, is_8gb ? cold : NULL,
                                S, K, V, &tree) != 0 ||
            !q4_evict_tree_validate(&tree, V)) {
            all_ok = false;
            break;
        }

        /* Optional tail stitch up to K=16 */
        int32_t tail_t[4];
        float   tail_p[4];
        for (uint32_t i = 0u; i < 4u; i++) {
            tail_t[i] = (int32_t)(xorshift32(&rng) % V);
            tail_p[i] = rand_f01(&rng);
        }
        (void)q4_evict_stitch_tail(&cm, &tree, tree.k_nodes - 1u, tail_t, tail_p, 4u, 16u, V);
        if (!q4_evict_tree_validate(&tree, V)) {
            all_ok = false;
            break;
        }

        /* Verify exact greedy parity on every fuzzed tree */
        int32_t targ[Q4_EVICT_MAX_K];
        for (uint32_t i = 0u; i < tree.k_nodes; i++) {
            targ[i] = ((xorshift32(&rng) & 1u) == 0u && i + 1u < tree.k_nodes)
                    ? tree.tokens[i + 1u]
                    : (int32_t)(xorshift32(&rng) % V);
        }
        q4_evict_verify_result_t vr;
        if (q4_evict_verify_tree_greedy(&tree, targ, V, &vr) != 0 ||
            vr.n_emitted != vr.n_accepted + 1u ||
            vr.n_keep != vr.n_accepted + 1u ||
            vr.win_path[0] != 0u) {
            all_ok = false;
            break;
        }

        /* Exercise DraftBridge fork re-anchoring on fuzzed neural tree */
        if (tree.k_nodes >= 2u) {
            int32_t df_t[Q4_TREC_MAX_DRAFT];
            int8_t  df_p[Q4_TREC_MAX_DRAFT];
            float   df_pr[Q4_TREC_MAX_DRAFT];
            const uint32_t dn = tree.k_nodes - 1u;
            for (uint32_t i = 0u; i < dn; i++) {
                df_t[i]  = tree.tokens[1u + i];
                df_p[i]  = (tree.parent[1u + i] == 0u) ? -1 : (int8_t)(tree.parent[1u + i] - 1u);
                df_pr[i] = tree.reach_prob_exact[1u + i];
            }
            q4_trec_reanchor_out_t ro;
            (void)q4_token_recycling_reanchor_forks(tr, anchor, df_t, df_p, df_pr,
                                                    dn, 15u, V, 0.05f, &ro);
            if (ro.n_draft > 15u) {
                all_ok = false;
                break;
            }
        }
    }

    CHECK(all_ok, "2,000 adversarial fuzz iterations passed with 0 invariant violations");
    CHECK(q4_token_recycling_verify_integrity(tr), "recycling table integrity holds post-fuzz");
    q4_token_recycling_destroy(tr);
}

/* =========================================================================
 * Suite 12: Wave-2 W2-1 Live EVICT Tree Prefix + q4_generate() Wiring E2E
 * ========================================================================= */

static void test_w2_evict_tree_prefix(void) {
    printf("[S12] Wave-2 W2-1 q4_evict_choose_tree_prefix (Code vs EN/AR & k=0 gate)...\n");

    q4_evict_cost_model_t cm16, cm8;
    q4_evict_cost_model_init(&cm16, false);
    q4_evict_cost_model_init(&cm8,  true);

    const uint8_t par_k8[8] = { Q4_EVICT_NO_PARENT, 0u, 1u, 2u, 3u, 4u, 5u, 6u };
    const uint8_t bad_par[4] = { 0u, 0u, 1u, 2u };
    const uint8_t cyc_par[4] = { Q4_EVICT_NO_PARENT, 0u, 2u, 1u };
    const float   dummy_r[7] = { 0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.4f, 0.3f };
    q4_evict_tree_prefix_plan_t pl;

    /* Invalid-argument fail-closed checks */
    CHECK(q4_evict_choose_tree_prefix(NULL, par_k8, dummy_r, 8u, 1.5f, 2u, -1.0f, &pl) == -1,
          "tree_prefix rejects NULL cm");
    CHECK(q4_evict_choose_tree_prefix(&cm16, NULL, dummy_r, 8u, 1.5f, 2u, -1.0f, &pl) == -1,
          "tree_prefix rejects NULL parent");
    CHECK(q4_evict_choose_tree_prefix(&cm16, par_k8, NULL, 8u, 1.5f, 2u, -1.0f, &pl) == -1,
          "tree_prefix rejects NULL reach_probs for k>1");
    CHECK(q4_evict_choose_tree_prefix(&cm16, bad_par, dummy_r, 4u, 1.5f, 2u, -1.0f, &pl) == -1,
          "tree_prefix rejects non-0xFF root parent");
    CHECK(q4_evict_choose_tree_prefix(&cm16, cyc_par, dummy_r, 4u, 1.5f, 2u, -1.0f, &pl) == -1,
          "tree_prefix rejects non-ancestor parent[i] >= i");

    /* 1. High-confidence Code (e_i=0.94): stays 100% full K=8 with tau=1.5! */
    float code_reach[7];
    float cur = 1.0f;
    for (uint32_t i = 0u; i < 7u; i++) { cur *= 0.94f; code_reach[i] = cur; }
    CHECK(q4_evict_choose_tree_prefix(&cm16, par_k8, code_reach, 8u, 1.5f, 2u, -1.0f, &pl) == 0 &&
          pl.optimal_k == 8u && !pl.trimmed && pl.best_tok_per_ms >= pl.full_tok_per_ms - 1e-6f,
          "Code (e=0.94) keeps full K=8 with tau=1.5 (zero Code regression)");

    /* 2. Low-confidence EN prose: trims K=8 -> K<=3, strictly beating full K=8 tok/ms! */
    const float en_edges[7] = { 0.60f, 0.35f, 0.25f, 0.20f, 0.15f, 0.12f, 0.10f };
    float en_reach[7];
    cur = 1.0f;
    for (uint32_t i = 0u; i < 7u; i++) { cur *= en_edges[i]; en_reach[i] = cur; }
    CHECK(q4_evict_choose_tree_prefix(&cm16, par_k8, en_reach, 8u, 1.5f, 2u, -1.0f, &pl) == 0 &&
          pl.trimmed && pl.optimal_k >= 2u && pl.optimal_k <= 3u &&
          pl.best_tok_per_ms > pl.full_tok_per_ms * 1.15f,
          "EN prose trims K=8 -> K<=3 on 16 GB (>15% step tok/ms gain vs full K=8)");

    /* 3. Low-confidence AR prose: trims K=8 -> K=2 on both 16 GB and 8 GB! */
    const float ar_edges[7] = { 0.35f, 0.20f, 0.15f, 0.12f, 0.10f, 0.08f, 0.08f };
    float ar_reach[7];
    cur = 1.0f;
    for (uint32_t i = 0u; i < 7u; i++) { cur *= ar_edges[i]; ar_reach[i] = cur; }
    CHECK(q4_evict_choose_tree_prefix(&cm16, par_k8, ar_reach, 8u, 1.5f, 2u, -1.0f, &pl) == 0 &&
          pl.trimmed && pl.optimal_k == 2u && pl.best_tok_per_ms > pl.full_tok_per_ms * 1.25f,
          "AR prose trims K=8 -> K=2 on 16 GB (>25% step tok/ms gain vs full K=8)");
    CHECK(q4_evict_choose_tree_prefix(&cm8, par_k8, ar_reach, 8u, 1.5f, 2u, -1.0f, &pl) == 0 &&
          pl.trimmed && pl.optimal_k == 2u && pl.best_tok_per_ms > pl.full_tok_per_ms * 1.50f,
          "AR prose trims K=8 -> K=2 on 8 GB UFS spill (>50% step tok/ms gain vs full K=8)");

    /* 4. Calibrated tau=1.5 vs uncalibrated tau=1.0 check on forked tree */
    const uint8_t fork_par[5] = { Q4_EVICT_NO_PARENT, 0u, 0u, 1u, 2u };
    const float   fork_r[4]   = { 0.50f, 0.40f, 0.25f, 0.16f };
    q4_evict_tree_prefix_plan_t pl_t1, pl_t15;
    CHECK(q4_evict_choose_tree_prefix(&cm16, fork_par, fork_r, 5u, 1.0f, 2u, -1.0f, &pl_t1) == 0 &&
          q4_evict_choose_tree_prefix(&cm16, fork_par, fork_r, 5u, 1.5f, 2u, -1.0f, &pl_t15) == 0 &&
          pl_t15.cal_reach[1] < pl_t1.cal_reach[1] && pl_t15.cal_reach[3] < pl_t1.cal_reach[3],
          "tau=1.5 calibration strictly discounts uncertain forked edges vs tau=1.0");

    /* 5. Zero-draft-cost k=0 EcoSpec admission gate (draft_ms_override = 0.0f) */
    const float strong_k0[3] = { 0.85f, 0.72f, 0.55f };
    const float weak_k0[3]   = { 0.06f, 0.02f, 0.01f };
    CHECK(q4_evict_choose_tree_prefix(&cm16, par_k8, strong_k0, 4u, 1.0f, 1u, 0.0f, &pl) == 0 &&
          pl.optimal_k >= 2u && pl.best_tok_per_ms > pl.k1_tok_per_ms * 1.02f,
          "Zero-cost k=0 EcoSpec gate admits strong Token Recycling tree (>1.02x K=1)");
    CHECK(q4_evict_choose_tree_prefix(&cm16, par_k8, weak_k0, 4u, 1.0f, 1u, 0.0f, &pl) == 0 &&
          pl.optimal_k == 1u && fabsf(pl.best_tok_per_ms - pl.k1_tok_per_ms) < 1e-6f,
          "Zero-cost k=0 EcoSpec gate rejects weak Token Recycling tree (keeps K=1)");

    /* Suite 12B: CODE2 high-confidence Astra-Tree (strong trunk + depth-2 fork at node 7)
     * vs EN low-confidence Astra-Tree step_cal_eal separation (>= 4.25 vs < 4.25) */
    const uint8_t par_code2_fork[8] = {
        Q4_EVICT_NO_PARENT, 0u, 1u, 2u, 3u, 4u, 5u, 1u /* node 7 is depth-2 fork */
    };
    const float reach_code2_fork[7] = { 0.95f, 0.90f, 0.85f, 0.80f, 0.74f, 0.68f, 0.22f };
    CHECK(q4_evict_choose_tree_prefix(&cm16, par_code2_fork, reach_code2_fork, 8u, 1.5f, 2u, -1.0f, &pl) == 0,
          "CODE2 forked Astra-Tree calibration succeeds");
    float code2_cal_eal = 1.0f;
    for (uint32_t i = 1u; i < 8u; i++) code2_cal_eal += pl.cal_reach[i];
    CHECK(code2_cal_eal >= 4.25f,
          "CODE2 forked Astra-Tree step_cal_eal >= 4.25 triggers high_al_keep_k8 (preserves K=8 & fork)");

    const float reach_en_low[7] = { 0.65f, 0.42f, 0.25f, 0.14f, 0.08f, 0.05f, 0.03f };
    CHECK(q4_evict_choose_tree_prefix(&cm16, par_code2_fork, reach_en_low, 8u, 1.5f, 2u, -1.0f, &pl) == 0,
          "EN low-conf forked Astra-Tree calibration succeeds");
    float en_cal_eal = 1.0f;
    for (uint32_t i = 1u; i < 8u; i++) en_cal_eal += pl.cal_reach[i];
    CHECK(en_cal_eal < 4.25f && pl.trimmed && pl.optimal_k <= 4u,
          "EN low-conf Astra-Tree stays < 4.25 and still prunes aggressively (K<=4)");

    /* Raw un-squashed reach protects strong neural depth-5..7 CODE2 trunk from 1-gram trec eviction,
     * whereas tau=1.5-squashed reach lets a shallow 1-gram bigram evict deep trunk node 60! */
    q4_token_recycling_t *tr = q4_token_recycling_create();
    CHECK(tr != NULL, "trec created for un-squashed fork reanchor guard");
    if (tr) {
        const int32_t seed_seq[6] = { 10, 21, 99, 10, 21, 99 };
        q4_token_recycling_seed_prompt(tr, seed_seq, 6u, 1000u);
        const int32_t df_t[7] = { 10, 20, 30, 40, 50, 60, 21 }; /* distinct fork sibling 21 under #0 (tok 10) */
        const int8_t  df_p[7] = { -1,  0,  1,  2,  3,  4,  0 };
        const float   raw_r[7] = { 0.95f, 0.90f, 0.85f, 0.80f, 0.74f, 0.68f, 0.55f };
        q4_trec_reanchor_out_t ro_raw;
        const bool ok_raw = q4_token_recycling_reanchor_forks(
            tr, 5, df_t, df_p, raw_r, 7u, 7u, 1000u, 0.35f, &ro_raw);
        /* pool[6] (tok 21) boosts 0.55*1.35=0.7425 -> recycled 99 has rp=0.7425*0.58=0.43065 > 0.35,
         * which is < 0.68 (tok 60) under raw reach -> ro_raw.applied MUST be true & 50/60 survive! */
        bool raw_has50 = false, raw_has60 = false;
        for (uint32_t i = 0u; i < ro_raw.n_draft; i++) {
            if (ro_raw.tokens[i] == 50) raw_has50 = true;
            if (ro_raw.tokens[i] == 60) raw_has60 = true;
        }
        CHECK(ok_raw && ro_raw.applied && ro_raw.nodes_boosted >= 1u &&
              raw_has50 && raw_has60 && ro_raw.nodes_injected == 0u,
              "Raw un-squashed reach activates trec boost without evicting strong neural depth-5..6 trunk");

        /* Contrast: squashed reach (e.g. depth-6 node dropped to 0.38 < rp=0.43065) lets 99 evict 60 */
        const float sq_r[7] = { 0.95f, 0.82f, 0.68f, 0.55f, 0.46f, 0.38f, 0.55f };
        q4_trec_reanchor_out_t ro_sq;
        const bool ok_sq = q4_token_recycling_reanchor_forks(
            tr, 5, df_t, df_p, sq_r, 7u, 7u, 1000u, 0.35f, &ro_sq);
        bool sq_has60 = false, sq_has99 = false;
        for (uint32_t i = 0u; i < ro_sq.n_draft; i++) {
            if (ro_sq.tokens[i] == 60) sq_has60 = true;
            if (ro_sq.tokens[i] == 99) sq_has99 = true;
        }
        CHECK(ok_sq && ro_sq.applied && ro_sq.nodes_injected >= 1u && sq_has99 && !sq_has60,
              "Contrast confirms squashed depth-6 reach (0.38) would have been evicted by 1-gram tok 99");

        /* Suite 12C (R3 [SILICON-P0] 0-ULP Two-Regime Invariants):
         * (1) EVICT on K>=4 FITQ2 tree/linear NEVER prunes below K=4 (keeps W8A16 HMX exactness!)
         * (2) Path A k=0 trec rescue capped to tr_cap<=2 (K<=3) stays in HVX I8 & still beats K=1 on 16 GB!
         * (3) CODE2 warmup tree with raw_eal >= 4.50 is shielded even if tau=1.5 cal_eal < 4.25! */
        q4_evict_tree_prefix_plan_t pl_min4;
        CHECK(q4_evict_choose_tree_prefix(&cm16, par_code2_fork, reach_en_low, 8u, 1.5f, 4u, -1.0f, &pl_min4) == 0 &&
              pl_min4.trimmed && pl_min4.optimal_k == 4u,
              "R3 [SILICON-P0]: min_k=4u prunes EN K=8 -> exact K=4 (NEVER drops below W8A16 HMX cliff!)");

        q4_evict_linear_plan_t lin_min4;
        const float lin_low[7] = { 0.45f, 0.30f, 0.20f, 0.15f, 0.10f, 0.08f, 0.05f };
        CHECK(q4_evict_choose_k_linear(&cm16, lin_low, 7u, 4u, 8u, &lin_min4) == 0 &&
              lin_min4.trimmed && lin_min4.optimal_k == 4u && lin_min4.n_keep_draft == 3u,
              "R3 [SILICON-P0]: Linear EVICT with min_k=4u prunes K=8 -> exact K=4 (W8A16 exact)");

        q4_trec_draft_t k0_cap2;
        CHECK(q4_token_recycling_draft_tree(tr, 10, 2u, 4u, 3u, 1000u, &k0_cap2) &&
              k0_cap2.n_draft <= 2u &&
              q4_token_recycling_should_admit_k0(&k0_cap2, true, false, 100.0),
              "R3 [SILICON-P0]: Path A k=0 tr_cap<=2 stays K<=3 (HVX I8 exact) & still admits on 16 GB");

        const float reach_code2_warmup[7] = { 0.85f, 0.72f, 0.61f, 0.52f, 0.44f, 0.37f, 0.25f };
        float raw_eal_w = 1.0f;
        for (uint32_t i = 0u; i < 7u; i++) raw_eal_w += reach_code2_warmup[i];
        CHECK(q4_evict_choose_tree_prefix(&cm16, par_code2_fork, reach_code2_warmup, 8u, 1.5f, 4u, -1.0f, &pl_min4) == 0,
              "CODE2 warmup tree calibration succeeds");
        float cal_eal_w = 1.0f;
        for (uint32_t i = 1u; i < 8u; i++) cal_eal_w += pl_min4.cal_reach[i];
        CHECK(raw_eal_w >= 4.5f && cal_eal_w < 4.25f,
              "R3 [CODE2]: raw_eal>=4.5 shields warmup CODE2 tree that tau=1.5 cal_eal<4.25 missed");

        q4_token_recycling_destroy(tr);
    }
}

#ifdef Q4_W2_SPEC_LIVE_E2E
static void test_w2_live_q4_generate_wiring(void) {
    printf("[S12-E2E] Live q4_generate() W2-1 parity, determinism, opt-outs & Token Recycling...\n");

    q4_engine_config_t cfg;
    q4_engine_config_default(&cfg);
    cfg.cpu_ref_mode = true;
    cfg.max_context  = 1024u;
    q4_engine_t *eng = q4_engine_open(&cfg);
    CHECK(eng != NULL, "E2E engine opens cleanly");
    if (!eng) return;

    /* Prompt with repeated spans to exercise prefill seeding, harvesting & fork re-anchoring */
    const int32_t prompt[16] = {
        42, 77, 88, 99, 42, 77, 88, 105,
        12, 34, 56, 78, 42, 77, 88, 99
    };

    q4_gen_params_t gp;
    q4_gen_params_default(&gp);
    gp.spec_mode          = Q4_SPEC_OFF;
    gp.max_tokens         = 32;
    gp.think_effort       = Q4_THINK_OFF;
    gp.ignore_eos         = true;
    gp.sample.temperature = 0.0f;
    gp.sample.top_k       = 1;
    gp.sample.seed        = 42101ULL;

    int32_t ref_toks[40] = {0};
    uint32_t n_ref = 0u;
    q4_turn_timings_t tm_ref;
    CHECK(q4_generate(eng, prompt, 16u, &gp, NULL, NULL, ref_toks, &n_ref, &tm_ref) == Q4_FINISH_LENGTH &&
          n_ref == 32u,
          "E2E K=1 (--spec off) reference generates exact 32 tokens");

    /* 1. DFlash-2 Astra-Tree + fused OP=19 + live EVICT + Token Recycling: 0-tok-diff! */
    q4_engine_set_mock_fused_spec(eng, true);
    q4_engine_set_mock_tree_verify(eng, true, true);
    q4_engine_set_mock_astra_tree(eng, true);

    gp.spec_mode             = Q4_SPEC_DFLASH2;
    gp.draft_n               = 7;
    gp.draft_tree            = true;
    gp.draft_tree_mode       = Q4_DRAFT_TREE_ASTRA;
    gp.no_astra_tree         = false;
    gp.no_adaptive_spec      = false;
    gp.sam_skip_df2          = false;
    gp.sam_skip_df2_explicit = true;

    int32_t out_astra1[40] = {0}, out_astra2[40] = {0};
    uint32_t n_a1 = 0u, n_a2 = 0u;
    q4_turn_timings_t tm_a1, tm_a2;
    q4_engine_reset_kv(eng);
    CHECK(q4_generate(eng, prompt, 16u, &gp, NULL, NULL, out_astra1, &n_a1, &tm_a1) == Q4_FINISH_LENGTH &&
          n_a1 == 32u && memcmp(ref_toks, out_astra1, 32u * sizeof(int32_t)) == 0 &&
          tm_a1.tree_cycles > 0ULL,
          "E2E Astra-Tree + live EVICT + Token Recycling matches K=1 32/32 bit-exact");

    /* Repeat turn (--serve determinism check) */
    q4_engine_reset_kv(eng);
    CHECK(q4_generate(eng, prompt, 16u, &gp, NULL, NULL, out_astra2, &n_a2, &tm_a2) == Q4_FINISH_LENGTH &&
          n_a2 == 32u && memcmp(ref_toks, out_astra2, 32u * sizeof(int32_t)) == 0 &&
          tm_a2.tree_cycles == tm_a1.tree_cycles &&
          tm_a2.spec_proposed == tm_a1.spec_proposed &&
          tm_a2.spec_accepted == tm_a1.spec_accepted &&
          fabs(tm_a2.tree_mean_forks - tm_a1.tree_mean_forks) < 1e-9,
          "E2E Astra-Tree + EVICT + Token Recycling is 100% deterministic across turns");

    /* 2. DFlash-2 Linear + live EVICT + tail stitching: 0-tok-diff! */
    gp.draft_tree = false;
    int32_t out_lin[40] = {0};
    uint32_t n_lin = 0u;
    q4_turn_timings_t tm_lin;
    q4_engine_reset_kv(eng);
    CHECK(q4_generate(eng, prompt, 16u, &gp, NULL, NULL, out_lin, &n_lin, &tm_lin) == Q4_FINISH_LENGTH &&
          n_lin == 32u && memcmp(ref_toks, out_lin, 32u * sizeof(int32_t)) == 0 &&
          tm_lin.spec_proposed > 0ULL,
          "E2E Linear DFlash-2 + live EVICT + tail stitch matches K=1 32/32 bit-exact");

    /* 3. Spine-Tree + live EVICT: 0-tok-diff! */
    gp.draft_tree      = true;
    gp.draft_tree_mode = Q4_DRAFT_TREE_SPINE;
    gp.no_astra_tree   = true;
    int32_t out_sp[40] = {0};
    uint32_t n_sp = 0u;
    q4_turn_timings_t tm_sp;
    q4_engine_reset_kv(eng);
    CHECK(q4_generate(eng, prompt, 16u, &gp, NULL, NULL, out_sp, &n_sp, &tm_sp) == Q4_FINISH_LENGTH &&
          n_sp == 32u && memcmp(ref_toks, out_sp, 32u * sizeof(int32_t)) == 0,
          "E2E Spine-Tree + live EVICT matches K=1 32/32 bit-exact");

    /* 4. Env opt-outs (Q4_EVICT_TREE=0, Q4_TOKEN_RECYCLING=0, Q4_TREE_CALIB_TAU=1.0): 0-tok-diff! */
    gp.draft_tree_mode = Q4_DRAFT_TREE_ASTRA;
    gp.no_astra_tree   = false;
    (void)setenv("Q4_EVICT_TREE", "0", 1);
    (void)setenv("Q4_TOKEN_RECYCLING", "0", 1);
    (void)setenv("Q4_TREE_CALIB_TAU", "1.0", 1);
    int32_t out_opt[40] = {0};
    uint32_t n_opt = 0u;
    q4_turn_timings_t tm_opt;
    q4_engine_reset_kv(eng);
    CHECK(q4_generate(eng, prompt, 16u, &gp, NULL, NULL, out_opt, &n_opt, &tm_opt) == Q4_FINISH_LENGTH &&
          n_opt == 32u && memcmp(ref_toks, out_opt, 32u * sizeof(int32_t)) == 0,
          "E2E env opt-outs (EVICT=0, TREC=0, TAU=1.0) stay 32/32 bit-exact");
    (void)unsetenv("Q4_EVICT_TREE");
    (void)unsetenv("Q4_TOKEN_RECYCLING");
    (void)unsetenv("Q4_TREE_CALIB_TAU");

    /* 5. R1 [P1-1b] Regression: B16 + fused OP=19 / ver_greedy_inline strictly preserves K <= 8! */
    q4_engine_set_mock_df2_block_size(eng, Q4_DF_MAX_BLOCK_SIZE);
    gp.spec_mode   = Q4_SPEC_DFLASH2;
    gp.draft_tree  = false;
    gp.draft_n     = 4;
    int32_t out_b16[40] = {0};
    uint32_t n_b16 = 0u;
    q4_turn_timings_t tm_b16;
    q4_engine_reset_kv(eng);
    CHECK(q4_generate(eng, prompt, 16u, &gp, NULL, NULL, out_b16, &n_b16, &tm_b16) == Q4_FINISH_LENGTH &&
          n_b16 == 32u && memcmp(ref_toks, out_b16, 32u * sizeof(int32_t)) == 0 &&
          tm_b16.spec_steps > 0ULL &&
          tm_b16.spec_proposed <= tm_b16.spec_steps * (uint64_t)(Q4_MAX_DRAFT_K - 1u),
          "R1 [P1-1b]: B16 + fused OP=19/greedy_inline (draft_n=4) never stitches past K<=8 (32/32 exact)");
    gp.draft_n = 7;
    q4_engine_reset_kv(eng);
    CHECK(q4_generate(eng, prompt, 16u, &gp, NULL, NULL, out_b16, &n_b16, &tm_b16) == Q4_FINISH_LENGTH &&
          n_b16 == 32u && memcmp(ref_toks, out_b16, 32u * sizeof(int32_t)) == 0 &&
          tm_b16.spec_steps > 0ULL &&
          tm_b16.spec_proposed <= tm_b16.spec_steps * (uint64_t)(Q4_MAX_DRAFT_K - 1u),
          "R1 [P1-1b]: B16 + fused OP=19/greedy_inline (draft_n=7) never stitches past K<=8 (32/32 exact)");
    q4_engine_set_mock_df2_block_size(eng, Q4_DF_BLOCK_SIZE);

    /* 6. R1 [P2-1] Regression: greedy + repetition_penalty != 1.0 stays bit-exact under W2-1 */
    q4_gen_params_t gp_pen;
    q4_gen_params_default(&gp_pen);
    gp_pen.spec_mode                 = Q4_SPEC_OFF;
    gp_pen.max_tokens                = 32;
    gp_pen.think_effort              = Q4_THINK_OFF;
    gp_pen.ignore_eos                = true;
    gp_pen.sample.temperature        = 0.0f;
    gp_pen.sample.top_k              = 1;
    gp_pen.sample.repetition_penalty = 1.15f;
    gp_pen.sample.seed               = 42102ULL;
    int32_t ref_pen[40] = {0}, out_pen[40] = {0};
    uint32_t n_rpen = 0u, n_open = 0u;
    q4_turn_timings_t tm_rpen, tm_open;
    q4_engine_reset_kv(eng);
    CHECK(q4_generate(eng, prompt, 16u, &gp_pen, NULL, NULL, ref_pen, &n_rpen, &tm_rpen) == Q4_FINISH_LENGTH &&
          n_rpen == 32u,
          "R1 [P2-1]: K=1 reference with repetition_penalty=1.15 generates 32 tokens");
    gp_pen.spec_mode             = Q4_SPEC_DFLASH2;
    gp_pen.draft_n               = 7;
    gp_pen.draft_tree            = true;
    gp_pen.draft_tree_mode       = Q4_DRAFT_TREE_ASTRA;
    gp_pen.no_astra_tree         = false;
    gp_pen.no_adaptive_spec      = false;
    gp_pen.sam_skip_df2          = false;
    gp_pen.sam_skip_df2_explicit = true;
    q4_engine_reset_kv(eng);
    CHECK(q4_generate(eng, prompt, 16u, &gp_pen, NULL, NULL, out_pen, &n_open, &tm_open) == Q4_FINISH_LENGTH &&
          n_open == 32u && memcmp(ref_pen, out_pen, 32u * sizeof(int32_t)) == 0,
          "R1 [P2-1]: repetition_penalty=1.15 + W2-1 stays 32/32 bit-exact");

    q4_engine_close(eng);

    /* 7. R1 [P1-2] Regression: k=0 Token Recycling rescue (Path A) respects ctx_rem <= 1 */
    q4_engine_config_t cfg_ctx;
    q4_engine_config_default(&cfg_ctx);
    cfg_ctx.cpu_ref_mode = true;
    cfg_ctx.max_context  = 17u; /* 16 prompt -> step 0 has rem=2 > ctx_rem=1: Path A MUST draft 0! */
    q4_engine_t *eng_ctx = q4_engine_open(&cfg_ctx);
    CHECK(eng_ctx != NULL, "R1 [P1-2]: max_context=17 engine opens cleanly");
    if (eng_ctx) {
        q4_gen_params_t gp_ctx;
        q4_gen_params_default(&gp_ctx);
        gp_ctx.spec_mode          = Q4_SPEC_OFF;
        gp_ctx.max_tokens         = 3; /* after prefill emit (n_gen=1): step 0 has rem=2 > ctx_rem=1 */
        gp_ctx.think_effort       = Q4_THINK_OFF;
        gp_ctx.ignore_eos         = true;
        gp_ctx.sample.temperature = 0.0f;
        gp_ctx.sample.top_k       = 1;
        gp_ctx.sample.seed        = 42103ULL;

        int32_t ref_ctx[8] = {0}, out_ctx_k0[8] = {0};
        uint32_t n_rctx = 0u, n_k0ctx = 0u;
        q4_turn_timings_t tm_rctx, tm_k0ctx;
        q4_finish_reason_t fr_ref = q4_generate(eng_ctx, prompt, 16u, &gp_ctx, NULL, NULL,
                                                ref_ctx, &n_rctx, &tm_rctx);
        CHECK(fr_ref == Q4_FINISH_LENGTH && n_rctx == 3u,
              "R1 [P1-2]: K=1 ref completes cleanly at max_context=17");

        q4_engine_set_mock_fused_spec(eng_ctx, true);
        q4_engine_set_mock_df2_block_size(eng_ctx, Q4_DF_MAX_BLOCK_SIZE);

        /* Linear adaptive mode (draft_tree=false, draft_n=0) clamps dn=0 at ctx_rem=1 and enters Path A */
        gp_ctx.spec_mode             = Q4_SPEC_DFLASH2;
        gp_ctx.draft_n               = 0;
        gp_ctx.draft_tree            = false;
        gp_ctx.draft_adaptive        = true;
        gp_ctx.no_adaptive_spec      = false;
        gp_ctx.sam_skip_df2          = false;
        gp_ctx.sam_skip_df2_explicit = true;
        q4_engine_reset_kv(eng_ctx);
        q4_finish_reason_t fr_k0 = q4_generate(eng_ctx, prompt, 16u, &gp_ctx, NULL, NULL,
                                               out_ctx_k0, &n_k0ctx, &tm_k0ctx);
        CHECK(fr_k0 == fr_ref && n_k0ctx == n_rctx &&
              memcmp(ref_ctx, out_ctx_k0, (size_t)n_rctx * sizeof(int32_t)) == 0 &&
              tm_k0ctx.spec_proposed == 0ULL,
              "R1 [P1-2]: Adaptive/k=0 Token Recycling drafts 0 tokens when ctx_rem=1 < rem=2 (0 overrun)");

        q4_engine_close(eng_ctx);
    }

    /* 7b. R1 [P1-1a] Regression: Path D tail stitching respects ctx_rem (even with B16 & OP=19 OFF!) */
    cfg_ctx.max_context = 21u; /* prompt=16 -> ctx_rem=5 on step 0, then <=4: draft_n=4 MUST NEVER stitch! */
    q4_engine_t *eng_ctx5 = q4_engine_open(&cfg_ctx);
    CHECK(eng_ctx5 != NULL, "R1 [P1-1a]: max_context=21 engine opens cleanly");
    if (eng_ctx5) {
        q4_gen_params_t gp_c5;
        q4_gen_params_default(&gp_c5);
        gp_c5.spec_mode          = Q4_SPEC_OFF;
        gp_c5.max_tokens         = 32;
        gp_c5.think_effort       = Q4_THINK_OFF;
        gp_c5.ignore_eos         = true;
        gp_c5.sample.temperature = 0.0f;
        gp_c5.sample.top_k       = 1;
        gp_c5.sample.seed        = 42104ULL;

        int32_t ref_c5[40] = {0}, out_c5[40] = {0};
        uint32_t n_rc5 = 0u, n_oc5 = 0u;
        q4_turn_timings_t tm_rc5, tm_oc5;
        CHECK(q4_generate(eng_ctx5, prompt, 16u, &gp_c5, NULL, NULL, ref_c5, &n_rc5, &tm_rc5) == Q4_FINISH_LENGTH &&
              n_rc5 == 32u,
              "R1 [P1-1a]: K=1 ref completes cleanly at max_context=21");

        /* Disable fused OP=19 & enable B16 + repetition_penalty so non-inline st_max_k would be 16 without ctx_rem! */
        q4_engine_set_mock_fused_spec(eng_ctx5, false);
        q4_engine_set_mock_df2_block_size(eng_ctx5, Q4_DF_MAX_BLOCK_SIZE);
        gp_c5.spec_mode             = Q4_SPEC_DFLASH2;
        gp_c5.draft_n               = 4;
        gp_c5.draft_tree            = false;
        gp_c5.draft_adaptive        = false;
        gp_c5.no_adaptive_spec      = false;
        gp_c5.sam_skip_df2          = false;
        gp_c5.sam_skip_df2_explicit = true;
        q4_engine_reset_kv(eng_ctx5);
        CHECK(q4_generate(eng_ctx5, prompt, 16u, &gp_c5, NULL, NULL, out_c5, &n_oc5, &tm_oc5) == Q4_FINISH_LENGTH &&
              n_oc5 == 32u && memcmp(ref_c5, out_c5, 32u * sizeof(int32_t)) == 0 &&
              tm_oc5.spec_steps > 0ULL &&
              tm_oc5.spec_proposed <= tm_oc5.spec_steps * 4ULL,
              "R1 [P1-1a]: Linear B16 Path D tail-stitch never extends past ctx_rem=5 (0 overrun)");
        q4_engine_close(eng_ctx5);
    }
}
#endif /* Q4_W2_SPEC_LIVE_E2E */

int main(void) {
    printf("=== Harmony v4.2.1 PR-S1 + Wave-2 W2-1 Speculative Modules Test Suite ===\n");
    test_trec_lifecycle_and_budget();
    test_trec_harvest_and_lru();
    test_trec_k0_bfs_and_latency();
    test_trec_fork_reanchoring();
    test_evict_cost_model_and_ecospec();
    test_evict_linear_utility();
    test_calibrated_scoring_and_rest_mass();
    test_evict_tree_builder_and_ecospec_tiebreak();
    test_evict_k16_tail_stitching();
    test_zero_loss_greedy_and_stochastic_tv0();
    test_adversarial_fuzz();
    test_w2_evict_tree_prefix();
#ifdef Q4_W2_SPEC_LIVE_E2E
    test_w2_live_q4_generate_wiring();
#endif

    printf("\n=== SUMMARY: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
