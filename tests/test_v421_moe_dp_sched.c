/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * test_v421_moe_dp_sched.c - Exhaustive unit, brute-force oracle, performance,
 *                            and adversarial fuzz tests for q4_moe_dp_sched.{h,c}.
 */
#if defined(Q4_MDP_LIVE_ECACHE_TESTS) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "q4_moe_dp_sched.h"

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef Q4_MDP_LIVE_ECACHE_TESTS
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <unistd.h>
#include "q4_moe_lookahead.h"
#include "q4_runtime.h"
#endif

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do {                                            \
    if (cond) {                                                          \
        g_pass++;                                                        \
    } else {                                                             \
        g_fail++;                                                        \
        fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));\
    }                                                                    \
} while (0)

static double now_ms(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static uint32_t xorshift32(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

static float rand01(uint32_t *st) {
    return (float)(xorshift32(st) & 0x00FFFFFFu) / 16777216.0f;
}

/* =========================================================================
 * Suite 1: Footprint Guards & Defensive API Validation
 * ========================================================================= */

static void test_footprint_and_invalid_args(void) {
    printf("[S1] Footprint guards & defensive argument validation\n");
    CHECK(sizeof(q4_dp_knapsack_ws_t) <= Q4_MDP_DP_WS_CAP_BYTES,
          "DP knapsack workspace strictly <= 57,800 B");
    printf("     sizeof(q4_dp_knapsack_ws_t) = %zu B (cap=%u B)\n",
           sizeof(q4_dp_knapsack_ws_t), Q4_MDP_DP_WS_CAP_BYTES);

    q4_dp_knapsack_ws_t ws;
    q4_dp_knapsack_cfg_t cfg;
    q4_dp_knapsack_result_t res;
    float dummy[4] = { 1.0f, 2.0f, 3.0f, 4.0f };

    q4_dp_knapsack_cfg_default(&cfg, 2u, 2u, 2u);
    CHECK(q4_dp_knapsack_solve(NULL, &cfg, dummy, NULL, &res) == -1, "DP rejects NULL ws");
    CHECK(q4_dp_knapsack_solve(&ws, NULL, dummy, NULL, &res) == -1, "DP rejects NULL cfg");
    CHECK(q4_dp_knapsack_solve(&ws, &cfg, NULL, NULL, &res) == -1, "DP rejects NULL freq");
    CHECK(q4_dp_knapsack_solve(&ws, &cfg, dummy, NULL, NULL) == -1, "DP rejects NULL out");
    cfg.num_layers = 0u;
    CHECK(q4_dp_knapsack_solve(&ws, &cfg, dummy, NULL, &res) == -1, "DP rejects 0 layers");
    cfg.num_layers = Q4_MDP_MAX_LAYERS + 1u;
    CHECK(q4_dp_knapsack_solve(&ws, &cfg, dummy, NULL, &res) == -1, "DP rejects >40 layers");

    q4_edf_prefetch_sched_t edf;
    q4_edf_sched_cfg_t ecfg;
    q4_edf_sched_cfg_default(&ecfg, 40u, 256u);
    CHECK(q4_edf_sched_init(NULL, &ecfg) == -1, "EDF rejects NULL sched");
    CHECK(q4_edf_sched_init(&edf, NULL) == -1, "EDF rejects NULL cfg");
    ecfg.num_layers = 0u;
    CHECK(q4_edf_sched_init(&edf, &ecfg) == -1, "EDF rejects 0 layers");

    q4_goodpred_ctrl_t gp;
    CHECK(q4_goodpred_init(NULL, NULL) == -1, "GoodPred rejects NULL");
    CHECK(q4_goodpred_init(&gp, NULL) == -1, "GoodPred rejects NULL cfg");

    q4_ssam_nll_ctrl_t ssam;
    CHECK(q4_ssam_nll_init(NULL, NULL) == -1, "sSAM rejects NULL");
    CHECK(q4_ssam_nll_init(&ssam, NULL) == -1, "sSAM rejects NULL cfg");

    CHECK(q4_dp_select_layer_victim(0u, NULL, NULL, NULL, NULL, NULL) == UINT32_MAX,
          "Victim selector handles 0/NULL safely");
    CHECK(q4_coact_greedy_cluster_seed_sparse(NULL, 8u, 2.0f, false, NULL, NULL) == 0u,
          "Coact sparse handles NULL safely");
    CHECK(q4_coact_greedy_cluster_seed_dense(0u, NULL, NULL, 8u, 2.0f, false, NULL, NULL) == 0u,
          "Coact dense handles 0/NULL safely");
}

/* =========================================================================
 * Suite 2: AdapMoE Exact Bellman DP vs Brute-Force Oracle + Non-Concave S-Curve
 * ========================================================================= */

static float brute_dp_oracle_4l(const float *curves, uint32_t stride, uint32_t E, uint32_t B) {
    float best = 1e30f;
    for (uint32_t a = 0u; a <= E && a <= B; a++) {
        for (uint32_t b = 0u; b <= E && a + b <= B; b++) {
            for (uint32_t c = 0u; c <= E && a + b + c <= B; c++) {
                uint32_t d = B - a - b - c;
                if (d > E) d = E;
                float tot = curves[0u * stride + a] + curves[1u * stride + b] +
                            curves[2u * stride + c] + curves[3u * stride + d];
                if (tot < best) best = tot;
            }
        }
    }
    return best;
}

static void test_dp_knapsack_oracle_and_perf(void) {
    printf("[S2] AdapMoE Exact Bellman DP vs brute-force oracle, S-curves & 40Lx256E perf\n");
    q4_dp_knapsack_ws_t ws;
    uint32_t rng = 0xC0FFEE42u;

    /* 2A: 30 randomized (L=4, E=24, q=1, B=16) exact brute-force oracle checks */
    int oracle_matches = 0;
    for (int trial = 0; trial < 30; trial++) {
        float freq[4u * 24u];
        float curves[4][25];
        for (uint32_t l = 0u; l < 4u; l++) {
            float alpha = 0.4f + 1.8f * rand01(&rng);
            float row[24];
            double sum = 0.0;
            for (uint32_t e = 0u; e < 24u; e++) {
                row[e] = powf((float)(e + 1u), -alpha) * (0.5f + rand01(&rng));
                freq[l * 24u + e] = row[e];
                sum += (double)row[e];
            }
            /* Sort descending to compute exact brute-force reference curves */
            for (uint32_t i = 0u; i < 24u; i++) {
                for (uint32_t j = i + 1u; j < 24u; j++) {
                    if (row[j] > row[i]) { float t = row[i]; row[i] = row[j]; row[j] = t; }
                }
            }
            double pref = 0.0;
            curves[l][0] = 1.0f;
            for (uint32_t k = 1u; k <= 24u; k++) {
                pref += (double)row[k - 1u];
                curves[l][k] = (float)(1.0 - pref / sum);
            }
        }

        q4_dp_knapsack_cfg_t cfg;
        q4_dp_knapsack_cfg_default(&cfg, 4u, 24u, 16u);
        cfg.quant_step         = 1u;
        cfg.outlier_layer_mask = 0ULL;

        q4_dp_knapsack_result_t res;
        int rc = q4_dp_knapsack_solve(&ws, &cfg, freq, NULL, &res);
        float brute = brute_dp_oracle_4l(&curves[0][0], 25u, 24u, 16u);
        if (rc == 0 && res.total_assigned <= 16u &&
            fabsf(res.expected_miss_cost - brute) < 1e-4f) {
            oracle_matches++;
        }
    }
    CHECK(oracle_matches == 30, "Bellman DP matches brute-force oracle on 30/30 random instances");

    /* 2B: Non-concave S-curve working-set cliff test (greedy Waterfill fails, DP wins!) */
    {
        float curves_flat[4u * 25u];
        float curves_2d[4][25];
        for (uint32_t k = 0u; k <= 24u; k++) {
            /* Layer 0: working-set cliff at k=12 (zero gain for k=0..11, huge drop at k=12!) */
            curves_2d[0][k] = (k < 12u) ? 1.0f : 0.05f;
            /* Layers 1..3: mild linear decay (slope = 0.02/slot) */
            for (uint32_t l = 1u; l < 4u; l++) {
                curves_2d[l][k] = 1.0f - 0.02f * (float)k;
            }
        }
        for (uint32_t l = 0u; l < 4u; l++) {
            memcpy(curves_flat + l * 25u, curves_2d[l], 25u * sizeof(float));
        }

        q4_dp_knapsack_cfg_t cfg;
        q4_dp_knapsack_cfg_default(&cfg, 4u, 24u, 16u);
        cfg.quant_step         = 1u;
        cfg.outlier_layer_mask = 0ULL;

        q4_dp_knapsack_result_t res;
        int rc = q4_dp_knapsack_solve_from_curves(&ws, &cfg, curves_flat, NULL, &res);
        float brute = brute_dp_oracle_4l(curves_flat, 25u, 24u, 16u);
        /* Greedy Waterfill gives 0 slots to Layer 0 (slope 0 at k=0), total cost = 4 - 16*0.02 = 3.68.
         * Optimal DP gives 12 slots to Layer 0 + 4 slots across Layers 1..3, cost = 0.05 + 3.0 - 0.08 = 2.97! */
        CHECK(rc == 0, "S-curve DP solve succeeds");
        CHECK(res.floors[0] == 12u, "S-curve DP jumps cliff to allocate exactly 12 slots to Layer 0");
        CHECK(fabsf(res.expected_miss_cost - brute) < 1e-4f, "S-curve DP matches exact brute-force optimum (2.97)");
        CHECK(res.expected_miss_cost + 0.50f < 3.68f, "S-curve DP beats greedy Waterfill by >0.50 miss rate");
        CHECK(res.expected_miss_cost + 0.50f < res.uniform_miss_cost,
              "S-curve DP strictly beats uniform allocation");
    }

    /* 2C: Full Qwen4-35B-A3B 40L x 256E 8 GB floor budget (1,320 slots, blk.39 outlier pin) + speed */
    {
        float freq40[Q4_MDP_MAX_LAYERS * Q4_MDP_MAX_EXPERTS];
        for (uint32_t l = 0u; l < Q4_MDP_MAX_LAYERS; l++) {
            /* Realistic heterogeneous skew: early/late layers steep Zipf, mid layers flatter */
            float alpha = (l < 6u || l >= 34u) ? 1.55f : 0.65f;
            for (uint32_t e = 0u; e < Q4_MDP_MAX_EXPERTS; e++) {
                uint32_t perm = (e * 37u + l * 13u) & 255u;
                freq40[l * Q4_MDP_MAX_EXPERTS + perm] = powf((float)(e + 1u), -alpha);
            }
        }
        q4_dp_knapsack_cfg_t cfg;
        q4_dp_knapsack_cfg_default(&cfg, 40u, 256u, 1320u);
        cfg.quant_step        = 4u;
        cfg.outlier_min_slots = 32u; /* blk.39 outlier floor */

        q4_dp_knapsack_result_t res;
        double t0 = now_ms();
        int rc = 0;
        for (int it = 0; it < 20; it++) {
            rc = q4_dp_knapsack_solve(&ws, &cfg, freq40, NULL, &res);
        }
        double avg_ms = (now_ms() - t0) / 20.0;
        printf("     40Lx256E DP Knapsack (B=1320, q=4): avg=%.3f ms | dp_miss=%.3f vs unif=%.3f\n",
               avg_ms, res.expected_miss_cost, res.uniform_miss_cost);

        uint32_t steep_sum = 0u, steep_cnt = 0u;
        uint32_t flat_sum  = 0u, flat_cnt  = 0u;
        for (uint32_t l = 0u; l < 40u; l++) {
            if (l == 39u) continue; /* outlier-pinned */
            if (l < 6u || l >= 34u) { steep_sum += res.floors[l]; steep_cnt++; }
            else                    { flat_sum  += res.floors[l]; flat_cnt++; }
        }
        CHECK(rc == 0, "40Lx256E DP solve succeeds");
        CHECK(res.total_assigned == 1320u, "40Lx256E assigns full 1,320-slot budget");
        CHECK(res.floors[39] >= 32u, "blk.39 outlier minimum floor >= 32 respected");
        CHECK(res.expected_miss_cost < res.uniform_miss_cost - 0.35f,
              "40Lx256E nonuniform DP strictly improves total miss cost over uniform");
        CHECK((double)steep_sum / (double)steep_cnt < (double)flat_sum / (double)flat_cnt,
              "40Lx256E DP sheds slots from steep-Zipf layers to flatter mid layers");
#if defined(__has_feature)
#  if __has_feature(address_sanitizer) || __has_feature(undefined_behavior_sanitizer) || __has_feature(thread_sanitizer)
#    define TEST_M2_HAS_SAN 1
#  endif
#endif
#if !defined(TEST_M2_HAS_SAN) && (defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_UNDEFINED__) || defined(__SANITIZE_THREAD__) || !defined(__OPTIMIZE__))
#  define TEST_M2_HAS_SAN 1
#endif
#if defined(TEST_M2_HAS_SAN)
        CHECK(avg_ms < 25.0, "40Lx256E DP solve latency well within sanitizer/debug bound (<25 ms)");
#else
        CHECK(avg_ms < 1.2, "40Lx256E DP solve latency meets <1.2 ms real-time spec at -O3");
#endif
    }
}

/* =========================================================================
 * Suite 3: O(L) Per-Layer Victim Selector
 * ========================================================================= */

static void test_layer_victim_selector(void) {
    printf("[S3] O(L) Per-layer victim selector (floor enforcement)\n");
    uint32_t res[40];
    uint32_t flr[40];
    q4_dp_layer_victim_cand_t cands[40];

    for (uint32_t l = 0u; l < 40u; l++) {
        flr[l] = 32u;
        res[l] = 32u; /* All at floor except layer 39 */
        cands[l].slot_id    = 100u + l;
        cands[l].rank_score = 0.05 * (double)l;
        cands[l].freq       = 1u;
    }
    res[39] = 40u; /* Strictly above floor */
    cands[39].rank_score = 9.5;

    uint32_t chosen_l = UINT32_MAX;
    bool respected = false;
    uint32_t sid = q4_dp_select_layer_victim(40u, res, flr, cands, &chosen_l, &respected);
    CHECK(sid == 139u && chosen_l == 39u && respected,
          "O(40) victim selector strictly respects layer floors even when floor-protected layers score lower");

    /* When ALL layers are at/below floor -> graceful fallback to global lowest score */
    res[39] = 32u;
    sid = q4_dp_select_layer_victim(40u, res, flr, cands, &chosen_l, &respected);
    CHECK(sid == 100u && chosen_l == 0u && !respected,
          "O(40) victim selector falls back cleanly when all layers are at floor");

    /* Deterministic tie-breaking on equal score -> lower freq, then lower slot_id */
    res[10] = 50u; res[11] = 50u;
    cands[10].rank_score = 1.0; cands[10].freq = 5u;
    cands[11].rank_score = 1.0; cands[11].freq = 2u;
    sid = q4_dp_select_layer_victim(40u, res, flr, cands, &chosen_l, &respected);
    CHECK(sid == 111u && chosen_l == 11u && respected,
          "Victim tie-break prefers lower freq deterministically");
}

/* =========================================================================
 * Suite 4: SeqMoE Matroid-EDF Prefetch Scheduler + Stale-Layer Zero-I/O Abort
 * ========================================================================= */

static void test_seqmoe_matroid_edf_scheduler(void) {
    printf("[S4] SeqMoE Matroid-EDF prefetch scheduler & brute-force matroid oracle\n");
    q4_edf_prefetch_sched_t s;
    q4_edf_sched_cfg_t cfg;
    q4_edf_sched_cfg_default(&cfg, 40u, 256u);
    cfg.cutoff_horizon      = 3u;
    cfg.b_cur_init          = 2u;
    cfg.b_avg_init          = 2.0f;
    cfg.pf_cap_under_demand = 0u;
    cfg.pf_cap_idle         = 4u;

    CHECK(q4_edf_sched_init(&s, &cfg) == 0, "EDF init succeeds");
    CHECK(q4_edf_capacity_for_dist(&s, 1u) == 2u, "C(1) = max(1, B_cur) = 2");
    CHECK(q4_edf_capacity_for_dist(&s, 2u) == 4u, "C(2) = 2 + floor(2*1) = 4");
    CHECK(q4_edf_capacity_for_dist(&s, 3u) == 6u, "C(3) = 2 + floor(2*2) = 6");

    /* Advance to pass 1, layer 5 */
    (void)q4_edf_sched_advance_layer(&s, 1ULL, 5u, 2u, 0.0f);

    /* Reject stale (layer <= 5) and out-of-horizon (layer > 8) */
    CHECK(!q4_edf_sched_submit(&s, 1ULL, 5u, 10u, 0.9f, 790u), "Rejects current layer as stale");
    CHECK(!q4_edf_sched_submit(&s, 1ULL, 4u, 10u, 0.9f, 790u), "Rejects past layer as stale");
    CHECK(!q4_edf_sched_submit(&s, 0ULL, 39u, 10u, 0.9f, 790u), "Rejects previous pass as stale");
    CHECK(!q4_edf_sched_submit(&s, 1ULL, 9u, 10u, 0.9f, 790u), "Rejects layer beyond cutoff horizon");

    /* Brute-force Matroid oracle on 12 competing tasks across d in {1,2,3} */
    const uint32_t d_in[12] = { 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3 };
    const float    c_in[12] = { 0.30f, 0.92f, 0.55f, 0.88f,
                                0.40f, 0.95f, 0.77f, 0.20f,
                                0.99f, 0.61f, 0.15f, 0.84f };
    for (uint32_t i = 0u; i < 12u; i++) {
        (void)q4_edf_sched_submit(&s, 1ULL, 5u + d_in[i], (uint16_t)(i + 1u), c_in[i], 790000u);
    }

    /* Brute-force enumerate all 2^12 = 4096 subsets satisfying prefix capacities (2, 4, 6) */
    float brute_best = 0.0f;
    for (uint32_t mask = 0u; mask < (1u << 12); mask++) {
        uint32_t c1 = 0u, c2 = 0u, c3 = 0u;
        float val = 0.0f;
        for (uint32_t i = 0u; i < 12u; i++) {
            if (((mask >> i) & 1u) == 0u) continue;
            if (d_in[i] <= 1u) c1++;
            if (d_in[i] <= 2u) c2++;
            if (d_in[i] <= 3u) c3++;
            val += c_in[i];
        }
        if (c1 <= 2u && c2 <= 4u && c3 <= 6u && val > brute_best) brute_best = val;
    }

    float sched_sum = 0.0f;
    uint32_t q1 = 0u, q2 = 0u, q3 = 0u;
    for (uint32_t i = 0u; i < s.count; i++) {
        int64_t fd = q4_edf_forward_distance(1ULL, 5u, s.items[i].pass_id, s.items[i].target_layer, 40u);
        if (fd <= 1) q1++;
        if (fd <= 2) q2++;
        if (fd <= 3) q3++;
        sched_sum += s.items[i].confidence;
    }
    CHECK(q1 <= 2u && q2 <= 4u && q3 <= 6u, "Matroid prefix capacity invariants C(1)<=2, C(2)<=4, C(3)<=6 hold");
    CHECK(fabsf(sched_sum - brute_best) < 1e-4f,
          "Matroid-Greedy queue achieves exact brute-force maximum expected hit sum");

    /* ExpertFetch demand throttling blocks pops without dropping queue items */
    q4_edf_prefetch_task_t task;
    uint32_t saved_cnt = s.count;
    CHECK(!q4_edf_sched_pop(&s, true, 0u, &task), "Demand-active throttle blocks pop when pf_cap_under_demand==0");
    CHECK(s.count == saved_cnt && s.stats.throttled_demand == 1ULL, "Throttled pop preserves queue intact");

    /* EDF pop ordering: earliest deadline first, then highest confidence */
    uint32_t prev_layer = 0u;
    float prev_conf = 2.0f;
    bool edf_ok = true;
    uint32_t popped = 0u;
    while (q4_edf_sched_pop(&s, false, 0u, &task)) {
        if (popped > 0u) {
            if (task.target_layer < prev_layer) edf_ok = false;
            if (task.target_layer == prev_layer && task.confidence > prev_conf) edf_ok = false;
        }
        prev_layer = task.target_layer;
        prev_conf  = task.confidence;
        popped++;
    }
    CHECK(edf_ok && popped == saved_cnt, "EDF pops strictly by earliest deadline then descending confidence");

    /* Cross-pass wrap + stale-layer 0 B UFS abort test */
    (void)q4_edf_sched_advance_layer(&s, 2ULL, 39u, 3u, 3.0f);
    CHECK(q4_edf_forward_distance(2ULL, 39u, 3ULL, 0u, 40u) == 1, "Pass wrap L39 -> next pass L0 has dist 1");
    CHECK(q4_edf_sched_submit(&s, 3ULL, 0u, 42u, 0.85f, 790000u), "Cross-pass L0 submit admitted");
    CHECK(q4_edf_sched_submit(&s, 3ULL, 1u, 43u, 0.75f, 790000u), "Cross-pass L1 submit admitted");
    /* Duplicate upgrades confidence */
    CHECK(q4_edf_sched_submit(&s, 3ULL, 0u, 42u, 0.95f, 790000u), "Duplicate submit upgrades confidence");
    CHECK(s.stats.dedup_upgraded == 1ULL && s.count == 2u, "Dedup keeps queue size 2");

    /* Advancing to pass 3 layer 0 MUST purge (3, 0) at 0 B UFS while keeping (3, 1) */
    uint32_t purged = q4_edf_sched_advance_layer(&s, 3ULL, 0u, 3u, 3.0f);
    CHECK(purged == 1u && s.count == 1u, "Advancing layer purges stale (3,0) immediately at 0 B UFS");
    CHECK(q4_edf_sched_pop(&s, false, 0u, &task) && task.target_layer == 1u && task.expert_id == 43u,
          "Only non-stale (3,1) remains and pops");
    /* Worker pre-pread check catches staleness after pop if DSP moved ahead */
    CHECK(!q4_edf_task_is_stale(&task, 3ULL, 0u, 40u), "Task (3,1) fresh at (3,0)");
    CHECK(q4_edf_task_is_stale(&task, 3ULL, 1u, 40u), "Task (3,1) detected stale at (3,1) before pread!");
}

/* =========================================================================
 * Suite 5: ProMoE Closed-Loop GoodPred(Delta) Auto-Tuner
 * ========================================================================= */

static void test_promoe_goodpred_tuner(void) {
    printf("[S5] ProMoE closed-loop GoodPred(Delta) auto-tuner\n");
    q4_goodpred_ctrl_t gp;
    q4_goodpred_cfg_t cfg;
    q4_goodpred_cfg_default(&cfg);
    cfg.max_horizon           = 2u;
    cfg.min_samples           = 12u;
    cfg.pause_cooldown_layers = 5u;

    CHECK(q4_goodpred_init(&gp, &cfg) == 0, "GoodPred init succeeds");

    /* 5A: Exact formula Acc * OnTime */
    q4_goodpred_observe(&gp, 1u, 10u, 8u, 6u); /* Acc=0.8, OnTime=0.75, GP=0.60 */
    float acc = 0.0f, ont = 0.0f;
    float score = q4_goodpred_score_for_horizon(&gp, 1u, &acc, &ont);
    CHECK(fabsf(acc - 0.80f) < 1e-4f && fabsf(ont - 0.75f) < 1e-4f && fabsf(score - 0.60f) < 1e-4f,
          "GoodPred = Acc * OnTime exact formula");

    /* 5B: High OnTime + High GoodPred ramps max_cold up */
    q4_goodpred_reset(&gp);
    q4_goodpred_decision_t dec;
    for (int i = 0; i < 6; i++) {
        q4_goodpred_observe(&gp, 1u, 4u, 3u, 3u); /* Acc=0.75, OnTime=1.0, GP=0.75 */
        q4_goodpred_step(&gp, &dec);
    }
    CHECK(dec.prefetch_enabled && dec.max_cold_per_layer > cfg.init_max_cold && gp.stat_ramps > 0ULL,
          "High OnTime & GoodPred ramps max_cold_per_layer upward");

    /* 5C: Late arrivals on Delta=1 while Delta=2 is on-time -> promotes horizon 1 -> 2 */
    q4_goodpred_reset(&gp);
    for (int i = 0; i < 8; i++) {
        q4_goodpred_observe(&gp, 1u, 4u, 3u, 1u); /* Acc=0.75, OnTime=0.33, GP=0.25 */
        q4_goodpred_observe(&gp, 2u, 4u, 3u, 3u); /* Acc=0.75, OnTime=1.00, GP=0.75 */
        q4_goodpred_step(&gp, &dec);
    }
    CHECK(dec.prefetch_enabled && dec.best_horizon == 2u && gp.stat_horizon_switches >= 1ULL,
          "Late Delta=1 + on-time Delta=2 automatically switches horizon 1 -> 2");

    /* 5D: Thermal UFS slowdown when at max_horizon -> throttles max_cold down */
    cfg.max_horizon = 1u;
    cfg.init_max_cold = 4u;
    CHECK(q4_goodpred_init(&gp, &cfg) == 0, "GoodPred re-init max_horizon=1");
    for (int i = 0; i < 8; i++) {
        q4_goodpred_observe(&gp, 1u, 4u, 3u, 1u); /* Acc=0.75, OnTime=0.33, GP=0.25 > pause(0.12) */
        q4_goodpred_step(&gp, &dec);
    }
    CHECK(dec.prefetch_enabled && dec.max_cold_per_layer < 4u && gp.stat_throttles > 0ULL,
          "Low OnTime at max_horizon throttles max_cold_per_layer down cleanly");

    /* 5E: Very low GoodPred (< 0.12) auto-pauses, then re-probes after cooldown */
    q4_goodpred_reset(&gp);
    for (int i = 0; i < 6; i++) {
        q4_goodpred_observe(&gp, 1u, 4u, 0u, 0u); /* GP = 0.0 */
        q4_goodpred_step(&gp, &dec);
    }
    CHECK(!dec.prefetch_enabled && dec.max_cold_per_layer == 0u && gp.stat_pauses == 1ULL,
          "Near-zero GoodPred triggers auto-pause (0 B wasted UFS)");
    for (uint32_t c = 0u; c < cfg.pause_cooldown_layers; c++) {
        q4_goodpred_step(&gp, &dec);
    }
    CHECK(dec.prefetch_enabled && dec.max_cold_per_layer >= 1u && gp.stat_reprobes == 1ULL,
          "Auto-pause re-probes automatically after cooldown expires");
    /* Stay enabled during probe grace window before min_samples fresh observations arrive */
    q4_goodpred_observe(&gp, 1u, 4u, 0u, 0u);
    q4_goodpred_step(&gp, &dec);
    CHECK(dec.prefetch_enabled, "Re-probe stays active until min_samples fresh samples collected");
    /* If domain genuinely stays unpredictable after min_samples fresh observations, re-pause */
    for (int i = 0; i < 6; i++) {
        q4_goodpred_observe(&gp, 1u, 4u, 0u, 0u);
        q4_goodpred_step(&gp, &dec);
    }
    CHECK(!dec.prefetch_enabled && gp.stat_pauses == 2ULL,
          "Re-probe cleanly re-pauses if domain remains unpredictable");
}

/* =========================================================================
 * Suite 6: SGLang#61586 Greedy Co-Activation Cluster Prior Seeder vs Oracle
 * ========================================================================= */

static uint32_t brute_coact_oracle(uint32_t ne, const float *freq, const float *mat,
                                   uint32_t cap, float lam, uint16_t *out_seed, float *out_sc) {
    uint8_t picked[Q4_MDP_MAX_EXPERTS];
    memset(picked, 0, sizeof(picked));
    uint32_t n_out = 0u;
    for (uint32_t t = 0u; t < cap; t++) {
        uint32_t best_e = UINT32_MAX;
        float best_g = -1.0f;
        for (uint32_t e = 0u; e < ne; e++) {
            if (picked[e]) continue;
            float g = freq[e];
            for (uint32_t u = 0u; u < ne; u++) {
                if (picked[u]) g += lam * mat[e * ne + u];
            }
            if (g > best_g) { best_g = g; best_e = e; }
        }
        if (best_e == UINT32_MAX || best_g <= 0.0f) break;
        picked[best_e] = 1u;
        out_seed[n_out] = (uint16_t)best_e;
        out_sc[n_out]   = best_g;
        n_out++;
    }
    return n_out;
}

static void test_sglang_coact_cluster_seeder(void) {
    printf("[S6] SGLang#61586 Greedy Co-Activation Cluster Prior Seeder vs O(C*E^2) oracle\n");

    /* 6A: Clique-vs-singleton proof */
    q4_coact_layer_t cl;
    q4_coact_layer_init(&cl, 64u);
    /* Singletons 0,1,2,3 have freq=10, zero co-activation */
    for (uint16_t e = 0u; e < 4u; e++) {
        q4_coact_layer_observe_topk(&cl, &e, 1u, 10.0f, 1.0f);
    }
    /* Clique {10,11,12,13} fires together 9 times, plus expert 10 fires 1.5 extra */
    const uint16_t clique[4] = { 10u, 11u, 12u, 13u };
    for (int r = 0; r < 9; r++) {
        q4_coact_layer_observe_topk(&cl, clique, 4u, 1.0f, 1.0f);
    }
    const uint16_t anchor = 10u;
    q4_coact_layer_observe_topk(&cl, &anchor, 1u, 1.5f, 1.0f);

    uint16_t seed[8];
    float scores[8];
    uint32_t got = q4_coact_greedy_cluster_seed_sparse(&cl, 4u, 2.0f, false, seed, scores);
    CHECK(got == 4u && seed[0] == 10u && seed[1] == 11u && seed[2] == 12u && seed[3] == 13u,
          "Greedy cluster seeder pulls full co-activated clique {10,11,12,13} ahead of freq-10 singletons");

    /* 6B: Full 256-expert exact equivalence vs naive O(C*E^2) brute-force oracle */
    static float dense_mat[Q4_MDP_MAX_EXPERTS * Q4_MDP_MAX_EXPERTS];
    float dense_freq[Q4_MDP_MAX_EXPERTS];
    memset(dense_mat, 0, sizeof(dense_mat));
    memset(dense_freq, 0, sizeof(dense_freq));
    q4_coact_layer_init(&cl, 256u);

    /* Generate 256 experts partitioned into 32 disjoint 8-expert cliques (<= 7 nbrs < 16 -> exact sparse!) */
    uint32_t rng = 0x51A66158u;
    for (uint32_t c = 0u; c < 32u; c++) {
        uint16_t grp[8];
        for (uint32_t k = 0u; k < 8u; k++) grp[k] = (uint16_t)(c * 8u + k);
        uint32_t reps = 1u + (xorshift32(&rng) % 12u);
        for (uint32_t r = 0u; r < reps; r++) {
            float w = 0.5f + rand01(&rng);
            q4_coact_layer_observe_topk(&cl, grp, 8u, w, 1.0f);
            for (uint32_t i = 0u; i < 8u; i++) dense_freq[grp[i]] += w;
            for (uint32_t i = 0u; i < 8u; i++) {
                for (uint32_t j = i + 1u; j < 8u; j++) {
                    dense_mat[grp[i] * 256u + grp[j]] += w;
                    dense_mat[grp[j] * 256u + grp[i]] += w;
                }
            }
        }
    }

    uint16_t seed_sp[64], seed_dn[64], seed_br[64];
    float sc_sp[64], sc_dn[64], sc_br[64];
    uint32_t n_sp = q4_coact_greedy_cluster_seed_sparse(&cl, 64u, 2.0f, false, seed_sp, sc_sp);
    uint32_t n_dn = q4_coact_greedy_cluster_seed_dense(256u, dense_freq, dense_mat, 64u, 2.0f, false, seed_dn, sc_dn);
    uint32_t n_br = brute_coact_oracle(256u, dense_freq, dense_mat, 64u, 2.0f, seed_br, sc_br);

    CHECK(n_sp == 64u && n_dn == 64u && n_br == 64u, "All 3 seeder paths emit 64 experts");
    bool exact_match = true;
    for (uint32_t i = 0u; i < 64u; i++) {
        if (seed_sp[i] != seed_br[i] || seed_dn[i] != seed_br[i] ||
            fabsf(sc_sp[i] - sc_br[i]) > 1e-3f || fabsf(sc_dn[i] - sc_br[i]) > 1e-3f) {
            exact_match = false;
            break;
        }
    }
    CHECK(exact_match, "Incremental O(C*E) sparse & dense seeders match brute-force O(C*E^2) oracle 64/64");
}

/* =========================================================================
 * Suite 7: sSAM Bounded-NLL Adaptive Copy-Ahead Width & Cold-KV QSA Pin
 * ========================================================================= */

static void test_ssam_bounded_nll_and_qsa_pin(void) {
    printf("[S7] sSAM Bounded-NLL adaptive copy-ahead & QSA cold-KV page pinning\n");
    q4_ssam_nll_ctrl_t c;
    q4_ssam_nll_cfg_t cfg;
    q4_ssam_nll_cfg_default(&cfg);
    CHECK(q4_ssam_nll_init(&c, &cfg) == 0, "sSAM NLL init succeeds");

    q4_ssam_nll_plan_t pl;
    /* 7A: Cold-start (no NLL observed yet) uses conservative cold_fallback_len=8 */
    q4_ssam_nll_plan(&c, 6u, 16u, 16u, false, 100.0f, &pl);
    CHECK(!pl.bypass_neural_draft && pl.copy_width == 0u && pl.reject_reason == 1u,
          "Cold-start rejects match_len=6 < cold_fallback_len=8");
    q4_ssam_nll_plan(&c, 8u, 16u, 16u, false, 100.0f, &pl);
    CHECK(pl.bypass_neural_draft && pl.copy_width == 8u && pl.reject_reason == 0u,
          "Cold-start admits match_len=8 cleanly");

    /* 7B: High-confidence verbatim recall (P=0.96 -> NLL=0.0408) */
    q4_ssam_nll_observe_prob(&c, 0.96f);
    q4_ssam_nll_observe_prob(&c, 0.96f);
    q4_ssam_nll_plan(&c, 20u, 20u, 16u, false, 100.0f, &pl);
    CHECK(pl.bypass_neural_draft && pl.copy_width == 16u,
          "16 GB verbatim recall unlocks full K=16 lossless copy-ahead");
    q4_ssam_nll_plan(&c, 20u, 20u, 16u, true, 60.4f, &pl);
    CHECK(pl.bypass_neural_draft && pl.copy_width == 6u,
          "8 GB cold spill (60.4% hit) caps copy-ahead safely at K=6");
    q4_ssam_nll_plan(&c, 20u, 20u, 16u, true, 92.5f, &pl);
    CHECK(pl.bypass_neural_draft && pl.copy_width == 10u,
          "8 GB hot cache (92.5% hit) expands safely to K=10");

    /* 7C: High-NLL boilerplate suppresses false SAM preemption of DFlash-2 */
    q4_ssam_nll_reset(&c);
    q4_ssam_nll_observe_prob(&c, 0.35f); /* -ln(0.35) = 1.050 > 0.70 */
    q4_ssam_nll_plan(&c, 14u, 16u, 16u, false, 100.0f, &pl);
    CHECK(!pl.bypass_neural_draft && pl.copy_width == 0u && pl.reject_reason == 2u,
          "High target NLL (1.05 nats) suppresses false SAM preemption even at match_len=14");

    /* 7D: Consecutive 0-accept outcome triggers bounded backoff & recovers */
    q4_ssam_nll_reset(&c);
    q4_ssam_nll_observe_prob(&c, 0.95f);
    q4_ssam_nll_observe_sam_outcome(&c, 8u, 0u);
    q4_ssam_nll_observe_sam_outcome(&c, 8u, 0u);
    for (uint32_t b = 0u; b < cfg.zero_accept_backoff; b++) {
        q4_ssam_nll_plan(&c, 12u, 16u, 16u, false, 100.0f, &pl);
        CHECK(!pl.bypass_neural_draft && pl.reject_reason == 3u, "Backoff suppresses SAM during cooldown");
    }
    q4_ssam_nll_plan(&c, 12u, 16u, 16u, false, 100.0f, &pl);
    CHECK(pl.bypass_neural_draft && pl.copy_width >= 8u, "SAM recovers cleanly after cooldown");

    /* 7E: Margin NLL monotonicity */
    float m_hi = q4_ssam_nll_from_top2_margin(6.0f);
    float m_lo = q4_ssam_nll_from_top2_margin(0.2f);
    CHECK(m_hi < 0.01f && m_lo > 0.50f && m_hi < m_lo, "Top-2 margin NLL bound is strictly monotone");

    /* 7F: Cold-KV QSA 2-page force-include pin bridge (0 B VRAM, 0 logit bias) */
    q4_ssam_qsa_pin_t pin;
    uint32_t np = q4_ssam_compute_qsa_pin_pages(&c, 6u, 1020u, 32768u, 2048u, &pin);
    CHECK(np == 2u && pin.page_ids[0] == 15u && pin.page_ids[1] == 16u,
          "Cold needle straddling page boundary pins exact 2 pages {15, 16}");
    np = q4_ssam_compute_qsa_pin_pages(&c, 6u, 1024u, 32768u, 2048u, &pin);
    CHECK(np == 1u && pin.page_ids[0] == 16u, "Cold needle inside single page pins exact 1 page {16}");
    np = q4_ssam_compute_qsa_pin_pages(&c, 6u, 31000u, 32768u, 2048u, &pin);
    CHECK(np == 0u, "Match already inside hot local window emits 0 redundant pins");
    np = q4_ssam_compute_qsa_pin_pages(&c, 2u, 1020u, 32768u, 2048u, &pin);
    CHECK(np == 0u, "Short match < min_pin_match emits 0 pins");
}

/* =========================================================================
 * Suite 8: Integrated 40-Layer Simulation + 3,000-Iter Adversarial Fuzzing
 * ========================================================================= */

static void test_coupled_sim_and_fuzz(void) {
    printf("[S8] Coupled 40L 8 GB simulation & 3,000-iteration adversarial fuzzing\n");

    q4_dp_knapsack_ws_t ws;
    q4_edf_prefetch_sched_t edf;
    q4_edf_sched_cfg_t ecfg;
    q4_goodpred_ctrl_t gp;
    q4_goodpred_cfg_t gcfg;
    q4_ssam_nll_ctrl_t ssam;
    q4_ssam_nll_cfg_t scfg;
    q4_coact_layer_t cl;

    q4_edf_sched_cfg_default(&ecfg, 40u, 256u);
    q4_edf_sched_init(&edf, &ecfg);
    q4_goodpred_cfg_default(&gcfg);
    q4_goodpred_init(&gp, &gcfg);
    q4_ssam_nll_cfg_default(&scfg);
    q4_ssam_nll_init(&ssam, &scfg);
    q4_coact_layer_init(&cl, 256u);

    uint32_t rng = 0xDEADBEEFu;
    for (uint64_t pass = 1ULL; pass <= 5ULL; pass++) {
        for (uint32_t l = 0u; l < 40u; l++) {
            (void)q4_edf_sched_advance_layer(&edf, pass, l, 4u, 3.5f);
            q4_goodpred_decision_t dec;
            q4_goodpred_step(&gp, &dec);
            q4_edf_sched_set_horizon(&edf, dec.best_horizon);
            if (dec.prefetch_enabled && l + 1u < 40u) {
                for (uint32_t k = 0u; k < dec.max_cold_per_layer; k++) {
                    uint16_t eid = (uint16_t)(xorshift32(&rng) & 255u);
                    (void)q4_edf_sched_submit(&edf, pass, l + 1u, eid, 0.25f + 0.70f * rand01(&rng), 790000u);
                }
            }
            q4_edf_prefetch_task_t t;
            uint32_t issued = 0u, useful = 0u, ontime = 0u;
            while (q4_edf_sched_pop(&edf, false, 0u, &t)) {
                issued++;
                if ((xorshift32(&rng) & 3u) != 0u) {
                    useful++;
                    if (!q4_edf_task_is_stale(&t, pass, l, 40u)) ontime++;
                }
            }
            if (issued > 0u) q4_goodpred_observe(&gp, dec.best_horizon, issued, useful, ontime);
        }
    }
    CHECK(edf.stats.popped_edf > 0ULL && gp.h[0].total_issued > 0ULL,
          "Coupled 5-pass x 40-layer simulation executes cleanly with live feedback");

    /* 3,000-iteration adversarial NaN / Inf / OOB / overflow fuzzing */
    const float bad_floats[7] = { NAN, INFINITY, -INFINITY, -0.0f, -1e20f, 1e38f, 0.5f };
    bool fuzz_clean = true;
    for (int it = 0; it < 3000; it++) {
        const float fval = bad_floats[xorshift32(&rng) % 7u];
        const uint32_t lay = xorshift32(&rng) % 64u;
        const uint16_t eid = (uint16_t)(xorshift32(&rng) % 512u);
        const uint64_t pid = (xorshift32(&rng) & 1u) ? (UINT64_MAX - 1ULL) : (uint64_t)(xorshift32(&rng) & 7u);

        (void)q4_edf_sched_submit(&edf, pid, lay, eid, fval, xorshift32(&rng));
        q4_edf_prefetch_task_t pt;
        if (q4_edf_sched_pop(&edf, (xorshift32(&rng) & 1u) != 0u, xorshift32(&rng) % 6u, &pt)) {
            if (!isfinite(pt.confidence) || pt.target_layer >= 40u || pt.expert_id >= 256u) {
                fuzz_clean = false;
            }
        }

        q4_goodpred_observe(&gp, xorshift32(&rng) % 5u, xorshift32(&rng) % 16u,
                            xorshift32(&rng) % 16u, xorshift32(&rng) % 16u);
        q4_goodpred_decision_t dec;
        q4_goodpred_step(&gp, &dec);
        if (!isfinite(dec.accuracy) || !isfinite(dec.ontime_rate) || !isfinite(dec.goodpred_score) ||
            dec.accuracy < 0.0f || dec.accuracy > 1.0f || dec.goodpred_score < 0.0f || dec.goodpred_score > 1.0f) {
            fuzz_clean = false;
        }

        q4_ssam_nll_observe_prob(&ssam, fval);
        q4_ssam_nll_observe_nll(&ssam, fval);
        q4_ssam_nll_plan_t pl;
        q4_ssam_nll_plan(&ssam, xorshift32(&rng) % 64u, xorshift32(&rng) % 32u,
                         16u, (xorshift32(&rng) & 1u) != 0u, fval, &pl);
        if (!isfinite(pl.nll_ewma) || pl.copy_width > 16u) fuzz_clean = false;

        q4_ssam_qsa_pin_t pin;
        uint32_t np = q4_ssam_compute_qsa_pin_pages(&ssam, xorshift32(&rng) % 32u,
                                                    xorshift32(&rng), xorshift32(&rng),
                                                    xorshift32(&rng) % 4096u, &pin);
        if (np > 2u) fuzz_clean = false;

        uint16_t fuzz_eids[4] = { eid, (uint16_t)(eid + 1u), 300u, 65535u };
        q4_coact_layer_observe_topk(&cl, fuzz_eids, 4u, fval, fval);
    }

    /* Fuzz DP knapsack with NaN/Inf/negative rows */
    {
        float bad_freq[4u * 16u];
        for (uint32_t i = 0u; i < 64u; i++) bad_freq[i] = bad_floats[i % 7u];
        q4_dp_knapsack_cfg_t dcfg;
        q4_dp_knapsack_cfg_default(&dcfg, 4u, 16u, 9999u);
        q4_dp_knapsack_result_t dres;
        int rc = q4_dp_knapsack_solve(&ws, &dcfg, bad_freq, NULL, &dres);
        if (rc != 0 || !isfinite(dres.expected_miss_cost) || dres.total_assigned > 64u) {
            fuzz_clean = false;
        }
    }
    CHECK(fuzz_clean, "3,000-iteration NaN/Inf/OOB/overflow fuzzing stays 100% finite and in-bounds");
}

/* =========================================================================
 * Suite 9: R1 Audit Regression Tests (P1-1..P1-3 & P2 Edge Hardening)
 * ========================================================================= */

static void test_r1_audit_regressions(void) {
    printf("[S9] R1 audit regressions (64b fd, full-queue matroid, ceil floors, float-cast, extreme sums)\n");

    /* [P1-1] 64-bit forward distance must never truncate mod 2^32 to bypass horizon */
    {
        q4_edf_sched_cfg_t cfg;
        q4_edf_sched_cfg_default(&cfg, 40u, 256u);
        cfg.cutoff_horizon = 2u;
        cfg.b_cur_init     = 2u;
        q4_edf_prefetch_sched_t edf;
        CHECK(q4_edf_sched_init(&edf, &cfg) == 0, "R1 P1-1: EDF init");
        CHECK(q4_edf_sched_submit(&edf, 0ULL, 1u, 10u, 0.90f, 100u), "R1 P1-1: real d=1 #1 admitted");
        CHECK(q4_edf_sched_submit(&edf, 0ULL, 1u, 11u, 0.85f, 100u), "R1 P1-1: real d=1 #2 admitted");
        /* pass=107374182, layer=17 -> fd = 107374182*40 + 17 = 4,294,967,297 = 2^32 + 1 */
        bool bogus = q4_edf_sched_submit(&edf, 107374182ULL, 17u, 99u, 0.99f, 100u);
        CHECK(!bogus && edf.count == 2u, "R1 P1-1: fd=2^32+1 rejected without evicting real d=1 tasks");
    }

    /* [P1-2] Full-queue (count==64) losing d=1 submit must NOT evict valid d=8 item */
    {
        q4_edf_sched_cfg_t cfg;
        q4_edf_sched_cfg_default(&cfg, 40u, 256u);
        cfg.cutoff_horizon = 8u;
        cfg.b_cur_init     = 4u;
        cfg.b_avg_init     = 10.0f; /* C(1)=4, C(8)=64 */
        q4_edf_prefetch_sched_t edf;
        CHECK(q4_edf_sched_init(&edf, &cfg) == 0, "R1 P1-2: EDF init");
        for (uint16_t i = 0u; i < 4u; i++) {
            (void)q4_edf_sched_submit(&edf, 0ULL, 1u, i, 0.96f + 0.01f * (float)i, 100u);
        }
        for (uint16_t i = 0u; i < 60u; i++) {
            (void)q4_edf_sched_submit(&edf, 0ULL, 8u, (uint16_t)(10u + i),
                                      0.10f + 0.001f * (float)i, 100u);
        }
        CHECK(edf.count == Q4_MDP_EDF_MAX_QUEUE, "R1 P1-2: queue filled cleanly to 64");
        bool kept = q4_edf_sched_submit(&edf, 0ULL, 1u, 200u, 0.50f, 100u);
        CHECK(!kept && edf.count == Q4_MDP_EDF_MAX_QUEUE,
              "R1 P1-2: losing d=1 task rejected while preserving all 64 optimal matroid items");
    }

    /* [P1-3a] global_min_slots & outlier_min_slots use ceil division (never violated) */
    {
        q4_dp_knapsack_ws_t ws;
        float freq[4u * 24u];
        float curves[4u * 25u];
        for (uint32_t l = 0u; l < 4u; l++) {
            for (uint32_t e = 0u; e < 24u; e++) {
                freq[l * 24u + e] = (l == 0u) ? 10.0f : 1.0f;
            }
            for (uint32_t k = 0u; k <= 24u; k++) {
                curves[l * 25u + k] = 1.0f - (float)k / 24.0f;
            }
        }
        q4_dp_knapsack_cfg_t cfg;
        q4_dp_knapsack_cfg_default(&cfg, 4u, 24u, 40u);
        cfg.quant_step         = 4u;
        cfg.global_min_slots   = 6u;
        cfg.outlier_layer_mask = (1ULL << 3u);
        cfg.outlier_min_slots  = 10u;

        q4_dp_knapsack_result_t res1, res2;
        int rc1 = q4_dp_knapsack_solve(&ws, &cfg, freq, NULL, &res1);
        int rc2 = q4_dp_knapsack_solve_from_curves(&ws, &cfg, curves, NULL, &res2);
        CHECK(rc1 == 0 && res1.floors[0] >= 6u && res1.floors[1] >= 6u &&
              res1.floors[2] >= 6u && res1.floors[3] >= 10u && res1.total_assigned == 40u,
              "R1 P1-3a: solve() honors ceil global_min_slots=6 and outlier_min_slots=10");
        CHECK(rc2 == 0 && res2.floors[0] >= 6u && res2.floors[1] >= 6u &&
              res2.floors[2] >= 6u && res2.floors[3] >= 10u && res2.total_assigned == 40u,
              "R1 P1-3a: solve_from_curves() honors ceil global_min_slots=6 and outlier_min_slots=10");
    }

    /* [P1-3b] Extreme UINT32_MAX inputs stay 100% free of float-cast-overflow UB */
    {
        q4_edf_sched_cfg_t ecfg;
        q4_edf_sched_cfg_default(&ecfg, 40u, 256u);
        q4_edf_prefetch_sched_t edf;
        (void)q4_edf_sched_init(&edf, &ecfg);
        uint32_t cap_max = q4_edf_capacity_for_dist(&edf, UINT32_MAX);
        CHECK(cap_max == Q4_MDP_EDF_MAX_QUEUE,
              "R1 P1-3b: q4_edf_capacity_for_dist(UINT32_MAX) saturates cleanly to 64 (0 UB)");

        q4_ssam_nll_cfg_t scfg;
        q4_ssam_nll_cfg_default(&scfg);
        q4_ssam_nll_ctrl_t ssam;
        (void)q4_ssam_nll_init(&ssam, &scfg);
        q4_ssam_nll_plan_t pl;
        q4_ssam_nll_plan(&ssam, UINT32_MAX, 16u, 16u, false, 0.0f, &pl);
        CHECK(pl.bypass_neural_draft && pl.copy_width == 16u,
              "R1 P1-3b: q4_ssam_nll_plan(UINT32_MAX) saturates cleanly to 16 (0 UB)");
    }

    /* [P2-1] Shrinking cutoff_horizon purges queued out-of-horizon tasks immediately */
    {
        q4_edf_sched_cfg_t ecfg;
        q4_edf_sched_cfg_default(&ecfg, 40u, 256u);
        ecfg.cutoff_horizon = 3u;
        q4_edf_prefetch_sched_t edf;
        (void)q4_edf_sched_init(&edf, &ecfg);
        CHECK(q4_edf_sched_submit(&edf, 0ULL, 1u, 1u, 0.80f, 100u), "R1 P2-1: submit d=1");
        CHECK(q4_edf_sched_submit(&edf, 0ULL, 3u, 2u, 0.90f, 100u), "R1 P2-1: submit d=3");
        q4_edf_sched_set_horizon(&edf, 1u);
        q4_edf_prefetch_task_t t;
        CHECK(edf.count == 1u && q4_edf_sched_pop(&edf, false, 0u, &t) && t.target_layer == 1u &&
              !q4_edf_sched_pop(&edf, false, 0u, &t),
              "R1 P2-1: shrinking horizon 3->1 purges queued layer=3 task");
    }

    /* [P2-2] Extreme 1e38f row sums stay finite in double (no +INF remainder skip) */
    {
        q4_dp_knapsack_ws_t ws;
        float freq[2u * 8u];
        for (uint32_t i = 0u; i < 16u; i++) freq[i] = 1.0e38f;
        q4_dp_knapsack_cfg_t cfg;
        q4_dp_knapsack_cfg_default(&cfg, 2u, 8u, 15u);
        cfg.quant_step         = 4u;
        cfg.outlier_layer_mask = 0ULL;
        q4_dp_knapsack_result_t res;
        int rc = q4_dp_knapsack_solve(&ws, &cfg, freq, NULL, &res);
        CHECK(rc == 0 && res.total_assigned == 15u && fabsf(res.expected_miss_cost - 0.125f) < 1e-4f,
              "R1 P2-2: 8x1e38f frequency rows avoid FP32 sum overflow and assign 15/15 (miss=0.125)");
    }

    /* [P2-3] GoodPred min_samples=0 clamp & Coact num_experts>256 defensive clamp */
    {
        q4_goodpred_cfg_t gcfg;
        q4_goodpred_cfg_default(&gcfg);
        gcfg.min_samples = 0u;
        q4_goodpred_ctrl_t gp;
        CHECK(q4_goodpred_init(&gp, &gcfg) == 0 && gp.cfg.min_samples == 1u,
              "R1 P2-3: GoodPred clamps min_samples=0 -> 1");
        q4_goodpred_decision_t dec;
        q4_goodpred_step(&gp, &dec);
        CHECK(dec.prefetch_enabled && gp.stat_pauses == 0ULL,
              "R1 P2-3: GoodPred does not pause at 0 observations");

        q4_coact_layer_t cl;
        q4_coact_layer_init(&cl, 16u);
        cl.num_experts = 9999u; /* Malformed caller overwrite */
        uint16_t eids[2] = { 1u, 2u };
        q4_coact_layer_observe_topk(&cl, eids, 2u, 1.0f, 0.9f);
        CHECK(cl.freq[1] > 0.0f && cl.freq[2] > 0.0f,
              "R1 P2-3: Coact defensively clamps malformed num_experts > 256 without OOB");
    }
}

/* =========================================================================
 * Suite 10: 8 GB Minimum Viable T1_exp Floor vs Auto-n_ctx Crossover Guard
 *           (ollama#21038 + #20883 Policy #1)
 * ========================================================================= */

static void test_8gb_t1_exp_floor_nctx_guard(void) {
    printf("[S10] Policy #1: 8 GB Minimum Viable T1_exp Floor vs Auto-n_ctx Guard\n");

    q4_t1_exp_floor_cfg_t cfg;
    q4_t1_exp_floor_cfg_default(&cfg, 40u, 256u, 768u * 1024u);
    q4_t1_exp_floor_plan_t pl;

    /* 1. Invalid args fail cleanly */
    CHECK(q4_t1_exp_floor_plan(NULL, 2800u, 0ULL, 8192.0, 1024ULL << 20, 65536u, 16384u, false, &pl) != 0 &&
          q4_t1_exp_floor_plan(&cfg, 2800u, 0ULL, 8192.0, 1024ULL << 20, 65536u, 16384u, false, NULL) != 0,
          "Policy #1 rejects NULL cfg/out");

    /* 2. 8 GB thrash-cliff trigger: 1024 MiB shared pool, 65536 auto-n_ctx x 16 KiB/tok = 1024 MiB KV
     *    would starve T1_exp to 0 slots -> guard trims auto-n_ctx and protects >= 640 T1 slots (480 MiB)! */
    const uint64_t pool_1g = 1024ULL << 20;
    CHECK(q4_t1_exp_floor_plan(&cfg, 2800u, 0ULL, 8192.0, pool_1g, 65536u, 16384u, false, &pl) == 0 &&
          pl.ram_tier_gb == 8u &&
          pl.guard_triggered && pl.thrash_cliff_avoided &&
          pl.required_t1_floor_bytes == (40ULL * 16ULL * 768ULL * 1024ULL) &&
          pl.protected_t1_bytes >= pl.required_t1_floor_bytes &&
          pl.protected_t1_slots >= 640u &&
          pl.effective_n_ctx >= 2048u && pl.effective_n_ctx < 65536u &&
          (pl.effective_n_ctx % 64u) == 0u &&
          pl.kv_bytes_trimmed > 0ULL,
          "Policy #1 8 GB cliff guard trims auto-n_ctx to protect >= 640 T1_exp slots (480 MiB)");

    /* 3. 8 GB short context (no starvation): 4096 tok x 16 KiB = 64 MiB KV leaves 960 MiB T1 -> 0 trim! */
    CHECK(q4_t1_exp_floor_plan(&cfg, 2800u, 0ULL, 8192.0, pool_1g, 4096u, 16384u, false, &pl) == 0 &&
          pl.ram_tier_gb == 8u && !pl.guard_triggered && !pl.thrash_cliff_avoided &&
          pl.effective_n_ctx == 4096u && pl.kv_bytes_trimmed == 0ULL &&
          pl.protected_t1_bytes == pool_1g - (4096ULL * 16384ULL),
          "Policy #1 8 GB short-context leaves auto-n_ctx untouched when T1_exp exceeds floor");

    /* 4. 12 GB tight budget: protects 40*20 = 800 T1 slots (600 MiB) and keeps n_ctx >= 4096 */
    const uint64_t pool_1200m = 1200ULL << 20;
    CHECK(q4_t1_exp_floor_plan(&cfg, 4096u, 0ULL, 12288.0, pool_1200m, 65536u, 16384u, false, &pl) == 0 &&
          pl.ram_tier_gb == 12u && pl.guard_triggered &&
          pl.protected_t1_slots >= 800u &&
          pl.effective_n_ctx >= 4096u && pl.effective_n_ctx < 65536u &&
          (pl.effective_n_ctx % 64u) == 0u,
          "Policy #1 12 GB tight budget protects >= 800 T1_exp slots & >= 4096 n_ctx");

    /* 5. 16 GB flagship: ZERO mutation regardless of n_ctx! */
    CHECK(q4_t1_exp_floor_plan(&cfg, 0u, 0ULL, 16384.0, pool_1g, 131072u, 16384u, false, &pl) == 0 &&
          pl.ram_tier_gb == 16u && !pl.guard_triggered && !pl.thrash_cliff_avoided &&
          pl.effective_n_ctx == 131072u && pl.kv_bytes_trimmed == 0ULL,
          "Policy #1 16 GB flagship never mutates n_ctx");

    /* 6. Explicit user --n-ctx override on 8 GB: ZERO mutation! */
    CHECK(q4_t1_exp_floor_plan(&cfg, 2800u, 0ULL, 8192.0, pool_1g, 65536u, 16384u, true, &pl) == 0 &&
          pl.ram_tier_gb == 8u && !pl.guard_triggered && !pl.thrash_cliff_avoided &&
          pl.effective_n_ctx == 65536u && pl.kv_bytes_trimmed == 0ULL,
          "Policy #1 explicit user --n-ctx override never mutated even on 8 GB");

    /* 7. Extreme tight 8 GB pool still preserves min_n_ctx_8gb = 2048 */
    const uint64_t pool_256m = 256ULL << 20;
    CHECK(q4_t1_exp_floor_plan(&cfg, 2800u, 0ULL, 8192.0, pool_256m, 16384u, 32768u, false, &pl) == 0 &&
          pl.guard_triggered && pl.effective_n_ctx == 2048u &&
          pl.protected_t1_bytes == (pool_256m - (2048ULL * 32768ULL)),
          "Policy #1 preserves min_n_ctx_8gb=2048 under extreme 256 MiB pool");

    /* 8. Extreme overflow & NaN safety */
    q4_t1_exp_floor_cfg_t ocfg = cfg;
    ocfg.num_layers              = UINT32_MAX;
    ocfg.avg_expert_stride_bytes = 4096u;
    CHECK(q4_t1_exp_floor_plan(&ocfg, 0u, 2800ULL << 20, NAN, UINT64_MAX,
                               UINT32_MAX, UINT32_MAX, false, &pl) == 0 &&
          pl.ram_tier_gb == 8u && pl.effective_n_ctx <= UINT32_MAX,
          "Policy #1 overflow & NaN inputs stay finite and UB-free");
}

#ifdef Q4_MDP_LIVE_ECACHE_TESTS

static int w2_create_mock_weights(const char *path,
                                  uint32_t n_layers,
                                  uint32_t n_exp,
                                  uint32_t exp_sz,
                                  q4_expert_loc_t *out_locs) {
    int fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return -1;
    uint8_t *buf = (uint8_t *)malloc(exp_sz);
    if (!buf) { close(fd); return -1; }
    uint64_t off = 0ULL;
    for (uint32_t l = 0u; l < n_layers; l++) {
        for (uint32_t e = 0u; e < n_exp; e++) {
            const uint32_t k = l * n_exp + e;
            const uint8_t pat = (uint8_t)(((l * 31u + e * 7u + 13u) & 0xFEu) | 1u);
            memset(buf, pat, exp_sz);
            buf[0] = (uint8_t)(l & 0xFFu);
            buf[1] = (uint8_t)(e & 0xFFu);
            buf[exp_sz - 1u] = (uint8_t)(pat ^ 0x5Au);
            if (pwrite(fd, buf, exp_sz, (off_t)off) != (ssize_t)exp_sz) {
                free(buf);
                close(fd);
                return -1;
            }
            out_locs[k].file_offset  = off;
            out_locs[k].byte_size    = exp_sz;
            out_locs[k].aligned_size = exp_sz;
            off += exp_sz;
        }
    }
    free(buf);
    close(fd);
    return 0;
}

/* =========================================================================
 * Suite 11: Live q4_expert_cache_t AdapMoE Bellman DP + Policy #1 Integration
 * ========================================================================= */

static void test_live_ecache_adapmoe_dp_and_policy1(void) {
    printf("[S11] Live q4_expert_cache_t: AdapMoE Bellman DP + Policy #1 Guard\n");

    char fpath[128];
    snprintf(fpath, sizeof(fpath), "/tmp/q4_w2_s11_%d.bin", (int)getpid());
    const uint32_t nl = 8u, ne = 64u, exp_sz = 4096u, t1_slots_n = 32u;
    q4_expert_loc_t *locs = (q4_expert_loc_t *)calloc((size_t)nl * ne, sizeof(*locs));
    uint8_t *t1_mem = NULL;
    CHECK(locs != NULL && w2_create_mock_weights(fpath, nl, ne, exp_sz, locs) == 0 &&
          posix_memalign((void **)&t1_mem, 4096u, (size_t)t1_slots_n * exp_sz) == 0 && t1_mem != NULL,
          "S11 setup mock 8x64 expert file + 32-slot T1 buffer");

    if (locs && t1_mem) {
        memset(t1_mem, 0, (size_t)t1_slots_n * exp_sz);
        q4_rpc_chunk_desc_t ch;
        memset(&ch, 0, sizeof(ch));
        ch.host_ptr   = t1_mem;
        ch.dsp_addr   = 0x10000000ULL;
        ch.size_bytes = (size_t)t1_slots_n * exp_sz;
        ch.dmabuf_fd  = -1;
        ch.region_id  = 1u;

        /* R3 Default-OFF Wave C1 Parity Check: ALL W2-2 experimental schedulers default OFF! */
        (void)unsetenv("HARMONY_MOE_DP_SCHED");
        (void)unsetenv("HARMONY_ADAPMOE_DP");
        (void)unsetenv("HARMONY_SEQMOE_EDF");
        (void)unsetenv("HARMONY_PROMOE_GP");
        (void)unsetenv("HARMONY_COACT_SEED");
        (void)unsetenv("HARMONY_BANK_AB_PIN");
        {
            q4_expert_cache_t *ec_def = q4_ecache_create(fpath, nl, ne, locs, exp_sz, &ch, 1u, 2, NULL);
            CHECK(ec_def != NULL && q4_ecache_get_w2_moe_flags(ec_def) == 0u &&
                  !q4_ecache_get_bank_ab_pin_enabled(ec_def),
                  "S11 R3 default-OFF: all W2-2 schedulers & Bank A/B default OFF (Wave C1 parity)");
            if (ec_def) {
                q4_expert_dispatch_entry_t de0[8];
                const uint16_t l1_h[4] = { 0u, 1u, 2u, 3u };
                for (uint32_t step = 0u; step < 80u; step++) {
                    uint16_t l0_s[4];
                    for (uint32_t j = 0u; j < 4u; j++) l0_s[j] = (uint16_t)((step * 4u + j) % 48u);
                    if (q4_ecache_prepare_layer(ec_def, 0u, l0_s, 4u, de0) >= 0) {
                        (void)q4_ecache_wait_layer(ec_def, de0, 4u);
                        q4_ecache_release_layer(ec_def, de0, 4u);
                    }
                    if (q4_ecache_prepare_layer(ec_def, 1u, l1_h, 4u, de0) >= 0) {
                        (void)q4_ecache_wait_layer(ec_def, de0, 4u);
                        q4_ecache_release_layer(ec_def, de0, 4u);
                    }
                }
                q4_ecache_w2_moe_stats_t wd;
                q4_ecache_get_w2_moe_stats(ec_def, &wd);
                q4_ecache_v41_policy_stats_t pd;
                q4_ecache_get_v41_policy_stats(ec_def, &pd);
                CHECK(wd.w2_enabled_flags == 0u && wd.dp_knapsack_solves == 0ULL &&
                      pd.adapmoe_layer_floor[0] > pd.adapmoe_layer_floor[1],
                      "S11 R3 default-OFF preserves Wave C1 linear floors with 0 Bellman DP solves");
                q4_ecache_destroy(ec_def);
            }
            /* Verify master HARMONY_MOE_DP_SCHED=1 + per-feature =0 ablation override */
            (void)setenv("HARMONY_MOE_DP_SCHED", "1", 1);
            (void)setenv("HARMONY_COACT_SEED", "0", 1);
            q4_expert_cache_t *ec_abl = q4_ecache_create(fpath, nl, ne, locs, exp_sz, &ch, 1u, 2, NULL);
            (void)unsetenv("HARMONY_MOE_DP_SCHED");
            (void)unsetenv("HARMONY_COACT_SEED");
            const uint32_t expected_abl = Q4_EC_W2_FLAG_ADAPMOE_DP | Q4_EC_W2_FLAG_SEQMOE_EDF | Q4_EC_W2_FLAG_PROMOE_GP;
            CHECK(ec_abl != NULL && q4_ecache_get_w2_moe_flags(ec_abl) == expected_abl,
                  "S11 R3 env parsing: HARMONY_MOE_DP_SCHED=1 + HARMONY_COACT_SEED=0 toggles cleanly");
            if (ec_abl) q4_ecache_destroy(ec_abl);
        }

        /* Opt-in HARMONY_ADAPMOE_DP=1 enables exact 40-Layer Bellman DP Knapsack */
        (void)setenv("HARMONY_ADAPMOE_DP", "1", 1);
        q4_expert_cache_t *ec = q4_ecache_create(fpath, nl, ne, locs, exp_sz, &ch, 1u, 2, NULL);
        (void)unsetenv("HARMONY_ADAPMOE_DP");
        CHECK(ec != NULL && q4_ecache_get_w2_moe_flags(ec) == Q4_EC_W2_FLAG_ADAPMOE_DP,
              "S11 create live q4_expert_cache_t with HARMONY_ADAPMOE_DP=1 opt-in");
        if (ec) {
            /* Drive asymmetric layer skew on 32-slot T1: Layer 1 hits 4 hot experts repeatedly
             * (m ~= 0.01); Layer 0 sweeps 48 distinct experts > 32 slots (m ~= 0.99) -> Bellman DP
             * allocates strictly higher residency floor to thrashing Layer 0 than saturated Layer 1!
             * Also verify R2 [P1-1]: Wave-0 (8 obs < 256) triggers 0 DP solves (no Wave-0 spike!). */
            q4_expert_dispatch_entry_t de[8];
            const uint16_t l1_hot[4] = { 0u, 1u, 2u, 3u };
            uint64_t solves_after_step0 = UINT64_MAX;
            for (uint32_t step = 0u; step < 80u; step++) {
                uint16_t l0_sweep[4];
                for (uint32_t j = 0u; j < 4u; j++) {
                    l0_sweep[j] = (uint16_t)((step * 4u + j) % 48u);
                }
                if (q4_ecache_prepare_layer(ec, 0u, l0_sweep, 4u, de) >= 0) {
                    (void)q4_ecache_wait_layer(ec, de, 4u);
                    q4_ecache_release_layer(ec, de, 4u);
                }
                if (q4_ecache_prepare_layer(ec, 1u, l1_hot, 4u, de) >= 0) {
                    (void)q4_ecache_wait_layer(ec, de, 4u);
                    q4_ecache_release_layer(ec, de, 4u);
                }
                if (step == 0u) {
                    q4_ecache_w2_moe_stats_t w0;
                    q4_ecache_get_w2_moe_stats(ec, &w0);
                    solves_after_step0 = w0.dp_knapsack_solves;
                }
            }

            q4_ecache_w2_moe_stats_t w2;
            q4_ecache_get_w2_moe_stats(ec, &w2);
            q4_ecache_v41_policy_stats_t ps;
            q4_ecache_get_v41_policy_stats(ec, &ps);
            CHECK(solves_after_step0 == 0ULL &&
                  w2.dp_knapsack_solves >= 2ULL &&
                  w2.dp_last_total_assigned > 0u &&
                  w2.dp_last_expected_miss <= w2.dp_last_uniform_miss + 1e-4f &&
                  ps.adapmoe_layer_floor[0] > ps.adapmoe_layer_floor[1],
                  "S11 live AdapMoE Bellman DP (R2 P1-1: 0 Wave-0 spike, >=2 out-of-lock solves, floor[L0] > floor[L1])");

            /* Live Policy #1 8 GB T1_exp Floor vs Auto-n_ctx Guard via q4_ecache_plan_8gb_t1_nctx_guard:
             * 8L * 16 min = 128 slots = 512 KiB floor; 16384 n_ctx * 64 B/tok = 1 MiB KV (> pool) -> trims! */
            q4_t1_exp_floor_plan_t lp;
            const uint64_t tight_pool = 1024ULL * 1024ULL; /* 1 MiB pool for 8L x 4 KiB stride */
            CHECK(q4_ecache_plan_8gb_t1_nctx_guard(ec, 2800u, 0ULL, 8192.0,
                                                   tight_pool, 16384u, 64u, false, &lp) == 0 &&
                  lp.guard_triggered && lp.effective_n_ctx < 16384u &&
                  lp.effective_n_ctx >= 2048u && lp.protected_t1_slots >= 128u,
                  "S11 live q4_ecache_plan_8gb_t1_nctx_guard trims auto-n_ctx on 8 GB cliff");
            q4_ecache_get_w2_moe_stats(ec, &w2);
            CHECK(w2.t1_nctx_guard_triggers == 1ULL && w2.t1_min_viable_slots >= 128u,
                  "S11 live Policy #1 records trigger counter & min_viable_slots");

            /* Explicit override & 16 GB must leave n_ctx untouched and NOT bump trigger counter */
            CHECK(q4_ecache_plan_8gb_t1_nctx_guard(ec, 2800u, 0ULL, 8192.0,
                                                   tight_pool, 16384u, 64u, true, &lp) == 0 &&
                  !lp.guard_triggered && lp.effective_n_ctx == 16384u,
                  "S11 live Policy #1 honors explicit_n_ctx_override=true with 0 trim");
            CHECK(q4_ecache_plan_8gb_t1_nctx_guard(ec, 0u, 0ULL, 16384.0,
                                                   tight_pool, 16384u, 64u, false, &lp) == 0 &&
                  !lp.guard_triggered && lp.effective_n_ctx == 16384u,
                  "S11 live Policy #1 leaves 16 GB untouched");
            q4_ecache_get_w2_moe_stats(ec, &w2);
            CHECK(w2.t1_nctx_guard_triggers == 1ULL,
                  "S11 trigger counter unchanged after override & 16 GB checks");

            q4_ecache_destroy(ec);
        }
    }
    free(t1_mem);
    free(locs);
    (void)unlink(fpath);
}

/* =========================================================================
 * Suite 12: Live SeqMoE Matroid-EDF + ProMoE GoodPred + SGLang#61586 CoAct
 *           + PR #343 R3 (t2==0 & <4 free d05_stg) Guard Preservation
 * ========================================================================= */

static void test_live_ecache_edf_goodpred_coact_and_c1_guards(void) {
    printf("[S12] Live SeqMoE EDF + ProMoE GoodPred + CoAct Seeder + PR #343 R3 Guards\n");

    char fpath[128];
    snprintf(fpath, sizeof(fpath), "/tmp/q4_w2_s12_%d.bin", (int)getpid());
    const uint32_t nl = 4u, ne = 64u, exp_sz = 4096u;
    q4_expert_loc_t *locs = (q4_expert_loc_t *)calloc((size_t)nl * ne, sizeof(*locs));
    uint8_t *t1_mem = NULL, *t2_mem = NULL, *stg_mem = NULL;
    CHECK(locs != NULL && w2_create_mock_weights(fpath, nl, ne, exp_sz, locs) == 0 &&
          posix_memalign((void **)&t1_mem,  4096u, (size_t)16u * exp_sz) == 0 &&
          posix_memalign((void **)&t2_mem,  4096u, (size_t)32u * exp_sz) == 0 &&
          posix_memalign((void **)&stg_mem, 4096u, (size_t)Q4_D05_STAGING_SLOTS * exp_sz) == 0,
          "S12 setup mock 4x64 file + T1 + T2 + d05_stg buffers");

    if (locs && t1_mem && t2_mem && stg_mem) {
        memset(t1_mem,  0, (size_t)16u * exp_sz);
        memset(t2_mem,  0, (size_t)32u * exp_sz);
        memset(stg_mem, 0, (size_t)Q4_D05_STAGING_SLOTS * exp_sz);
        q4_rpc_chunk_desc_t t1_ch = {0}, t2_ch = {0}, stg_ch = {0};
        t1_ch.host_ptr = t1_mem;  t1_ch.dsp_addr = 0x10000000ULL; t1_ch.size_bytes = (size_t)16u * exp_sz; t1_ch.dmabuf_fd = -1; t1_ch.region_id = 1u;
        t2_ch.host_ptr = t2_mem;  t2_ch.dsp_addr = 0x18000000ULL; t2_ch.size_bytes = (size_t)32u * exp_sz; t2_ch.dmabuf_fd = -1; t2_ch.region_id = 2u;
        stg_ch.host_ptr = stg_mem; stg_ch.dsp_addr = 0x1C000000ULL; stg_ch.size_bytes = (size_t)Q4_D05_STAGING_SLOTS * exp_sz; stg_ch.dmabuf_fd = -1; stg_ch.region_id = 3u;

        (void)unsetenv("HARMONY_MOE_DP_SCHED");
        (void)unsetenv("HARMONY_ADAPMOE_DP");
        (void)unsetenv("HARMONY_SEQMOE_EDF");
        (void)unsetenv("HARMONY_PROMOE_GP");
        (void)unsetenv("HARMONY_COACT_SEED");
        q4_expert_cache_t *ec = q4_ecache_create(fpath, nl, ne, locs, exp_sz, &t1_ch, 1u, 4, NULL);
        q4_moe_lookahead_t *la = q4_moe_lookahead_create(NULL);
        CHECK(ec != NULL && la != NULL && q4_ecache_get_w2_moe_flags(ec) == 0u,
              "S12 create live ecache (default OFF Wave C1 parity) + lookahead");

        if (ec && la) {
            q4_ecache_bind_lookahead(ec, la);
            q4_miss_mailbox_t mb;
            uint64_t seq = 1ULL;

            /* 1. PR #343 R3 Guard #1: t2_slots == 0 MUST keep mailbox lookahead dispatch OFF! */
            memset(&mb, 0, sizeof(mb));
            mb.layer_id = 0u; mb.batch_k = 1u; mb.n_misses = 2u;
            mb.entries[0].layer_id = 0u; mb.entries[0].expert_id = 1u;
            mb.entries[1].layer_id = 0u; mb.entries[1].expert_id = 2u;
            __atomic_store_n(&mb.dsp_req_seq, seq++, __ATOMIC_RELEASE);
            CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0, "S12 T2=0 mailbox serve succeeds");
            q4_ecache_drain_prefetch(ec);
            q4_ml_pred_stats_t lst0;
            q4_moe_lookahead_get_stats(la, &lst0);
            CHECK(lst0.observations == 1ULL && lst0.predictions_issued == 0ULL,
                  "S12 PR #343 R3 guard preserved: t2_slots==0 keeps lookahead dispatch OFF");

            /* 2. Attach T2 -> verify default-OFF Wave C1 parity first (lookahead dispatches directly
             *    with 0 EDF/GoodPred/CoAct interference!), then opt-in via runtime toggle Q4_EC_W2_FLAG_ALL! */
            CHECK(q4_ecache_attach_tier2(ec, &t2_ch, 1u) >= 24u, "S12 attach 24 T2 slots");
            const uint16_t tr_l0[2] = { 1u, 2u };
            const uint16_t tr_l1[2] = { 10u, 11u };
            const uint16_t tr_l2[2] = { 20u, 21u };
            for (uint32_t t = 0u; t < 4u; t++) {
                q4_moe_lookahead_observe_layer(la, 0u, t, tr_l0, NULL, 2u, NULL);
                q4_moe_lookahead_observe_layer(la, 1u, t, tr_l1, NULL, 2u, NULL);
                q4_moe_lookahead_observe_layer(la, 2u, t, tr_l2, NULL, 2u, NULL);
            }
            /* Default-OFF Wave C1 parity probe on L0 with distinct cold target pair {30,31} */
            const uint16_t tr_c1_l0[2] = { 5u, 6u };
            const uint16_t tr_c1_l1[2] = { 30u, 31u };
            for (uint32_t t = 0u; t < 4u; t++) {
                q4_moe_lookahead_observe_layer(la, 0u, 10u + t, tr_c1_l0, NULL, 2u, NULL);
                q4_moe_lookahead_observe_layer(la, 1u, 10u + t, tr_c1_l1, NULL, 2u, NULL);
            }
            memset(&mb, 0, sizeof(mb));
            mb.layer_id = 0u; mb.batch_k = 1u; mb.n_misses = 2u;
            mb.entries[0].layer_id = 0u; mb.entries[0].expert_id = 5u;
            mb.entries[1].layer_id = 0u; mb.entries[1].expert_id = 6u;
            __atomic_store_n(&mb.dsp_req_seq, seq++, __ATOMIC_RELEASE);
            (void)q4_ecache_serve_mailbox(ec, &mb);
            q4_ecache_drain_prefetch(ec);
            q4_ml_pred_stats_t lst_c1;
            q4_moe_lookahead_get_stats(la, &lst_c1);
            q4_ecache_w2_moe_stats_t w2;
            q4_ecache_get_w2_moe_stats(ec, &w2);
            CHECK(lst_c1.predictions_issued >= 1ULL &&
                  w2.w2_enabled_flags == 0u &&
                  w2.edf_submitted == 0ULL &&
                  w2.goodpred_h_issued[0] == 0ULL && w2.goodpred_h_issued[1] == 0ULL &&
                  w2.coact_observations == 0ULL,
                  "S12 R3 default-OFF Wave C1 parity: lookahead runs with 0 EDF/GoodPred/CoAct overhead");

            /* Now enable all W2-2 schedulers dynamically via runtime API (exercises lazy allocs too!) */
            q4_ecache_set_w2_moe_flags(ec, Q4_EC_W2_FLAG_ALL);
            CHECK(q4_ecache_get_w2_moe_flags(ec) == Q4_EC_W2_FLAG_ALL,
                  "S12 R3 runtime q4_ecache_set_w2_moe_flags(ALL) activates all 4 W2-2 schedulers");

            memset(&mb, 0, sizeof(mb));
            mb.layer_id = 0u; mb.batch_k = 1u; mb.n_misses = 2u;
            mb.entries[0].layer_id = 0u; mb.entries[0].expert_id = 1u;
            mb.entries[1].layer_id = 0u; mb.entries[1].expert_id = 2u;
            __atomic_store_n(&mb.dsp_req_seq, seq++, __ATOMIC_RELEASE);
            (void)q4_ecache_serve_mailbox(ec, &mb);
            q4_ecache_drain_prefetch(ec);
            q4_ml_pred_stats_t lst1;
            q4_moe_lookahead_get_stats(la, &lst1);
            q4_ecache_get_w2_moe_stats(ec, &w2);
            CHECK(lst1.predictions_issued > lst_c1.predictions_issued &&
                  w2.edf_submitted >= 2ULL && w2.edf_enqueued >= 2ULL && w2.edf_popped >= 2ULL,
                  "S12 T2>0 opt-in live lookahead routes through SeqMoE Matroid-EDF (submitted/enqueued/popped >= 2)");

            /* 2b. R2 [P1-2] Per-Horizon GoodPred(Delta) Attribution:
             *     Serve L1 (consumes H=1 from L0 and also issues H=1 for L2!) then serve L2
             *     (which received BOTH H=2 from L0 AND H=1 from L1!) -> BOTH h[0] & h[1] credited! */
            memset(&mb, 0, sizeof(mb));
            mb.layer_id = 1u; mb.batch_k = 1u; mb.n_misses = 2u;
            mb.entries[0].layer_id = 1u; mb.entries[0].expert_id = 10u;
            mb.entries[1].layer_id = 1u; mb.entries[1].expert_id = 11u;
            __atomic_store_n(&mb.dsp_req_seq, seq++, __ATOMIC_RELEASE);
            (void)q4_ecache_serve_mailbox(ec, &mb);
            q4_ecache_drain_prefetch(ec);

            memset(&mb, 0, sizeof(mb));
            mb.layer_id = 2u; mb.batch_k = 1u; mb.n_misses = 2u;
            mb.entries[0].layer_id = 2u; mb.entries[0].expert_id = 20u;
            mb.entries[1].layer_id = 2u; mb.entries[1].expert_id = 21u;
            __atomic_store_n(&mb.dsp_req_seq, seq++, __ATOMIC_RELEASE);
            (void)q4_ecache_serve_mailbox(ec, &mb);
            q4_ecache_drain_prefetch(ec);
            q4_ecache_get_w2_moe_stats(ec, &w2);
            CHECK(w2.goodpred_h_issued[0] > 0ULL && w2.goodpred_h_issued[1] > 0ULL,
                  "S12 R2 [P1-2]: GoodPred credits both H=1 and H=2 independently (L+1 never overwrites L+2)");

            /* 3. PR #343 R3 Guard #2: 6-slot d05_stg with <4 free slots MUST throttle lookahead OFF! */
            q4_moe_lookahead_get_stats(la, &lst1);
            const uint64_t pred_before_stg = lst1.predictions_issued;
            CHECK(q4_ecache_attach_d05_staging(ec, &stg_ch) == Q4_D05_STAGING_SLOTS,
                  "S12 attach 6-slot d05_stg");
            const uint16_t occ_eids[3] = { 15u, 16u, 17u };
            CHECK(q4_ecache_d05_enqueue(ec, 1u, occ_eids, 3u) == 3u, "S12 occupy 3/6 d05_stg slots");
            q4_ecache_drain_prefetch(ec);
            memset(&mb, 0, sizeof(mb));
            mb.layer_id = 0u; mb.batch_k = 1u; mb.n_misses = 2u;
            mb.entries[0].layer_id = 0u; mb.entries[0].expert_id = 1u;
            mb.entries[1].layer_id = 0u; mb.entries[1].expert_id = 2u;
            __atomic_store_n(&mb.dsp_req_seq, seq++, __ATOMIC_RELEASE);
            (void)q4_ecache_serve_mailbox(ec, &mb);
            q4_ecache_drain_prefetch(ec);
            q4_ml_pred_stats_t lst_stg;
            q4_moe_lookahead_get_stats(la, &lst_stg);
            CHECK(lst_stg.predictions_issued == pred_before_stg,
                  "S12 PR #343 R3 guard preserved: <4 free d05_stg slots throttles lookahead OFF");
            q4_ecache_d05_cancel_all(ec);

            /* 4. Live SGLang#61586 Co-Activation Cluster Prior Seeder on Layer 3:
             *    Clique {2, 3, 4, 5} co-activates together 12x; singleton {0} activates 11x with rotating partners. */
            for (uint32_t r = 0u; r < 12u; r++) {
                memset(&mb, 0, sizeof(mb));
                mb.layer_id = 3u; mb.batch_k = 1u; mb.n_misses = 4u;
                mb.entries[0].layer_id = 3u; mb.entries[0].expert_id = 2u;
                mb.entries[1].layer_id = 3u; mb.entries[1].expert_id = 3u;
                mb.entries[2].layer_id = 3u; mb.entries[2].expert_id = 4u;
                mb.entries[3].layer_id = 3u; mb.entries[3].expert_id = 5u;
                __atomic_store_n(&mb.dsp_req_seq, seq++, __ATOMIC_RELEASE);
                (void)q4_ecache_serve_mailbox(ec, &mb);

                if (r < 11u) {
                    memset(&mb, 0, sizeof(mb));
                    mb.layer_id = 3u; mb.batch_k = 1u; mb.n_misses = 2u;
                    mb.entries[0].layer_id = 3u; mb.entries[0].expert_id = 0u;
                    mb.entries[1].layer_id = 3u; mb.entries[1].expert_id = (uint16_t)(16u + r);
                    __atomic_store_n(&mb.dsp_req_seq, seq++, __ATOMIC_RELEASE);
                    (void)q4_ecache_serve_mailbox(ec, &mb);
                }
            }
            uint16_t co_seed[4] = { 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu };
            float    co_sc[4]   = { 0.0f };
            uint32_t n_cs = q4_ecache_seed_layer_coact_cluster(ec, 3u, 4u, 2.0f, co_seed, co_sc);
            uint32_t clique_hits = 0u;
            for (uint32_t i = 0u; i < n_cs; i++) {
                if (co_seed[i] >= 2u && co_seed[i] <= 5u) clique_hits++;
            }
            q4_ecache_get_w2_moe_stats(ec, &w2);
            CHECK(n_cs == 4u && clique_hits == 4u && w2.coact_observations >= 23ULL && w2.coact_seeds_used >= 1ULL,
                  "S12 live SGLang#61586 coact seeder ranks 4-expert clique {2,3,4,5} strictly above singleton");

            /* 4b. R2 [P0-1] Packed (pass<<16)|layer pass-wrap safety (L3 -> L0):
             *     Prefetch Layer 0 of next pass while at Layer 3, then immediately serve Layer 0
             *     (triggering pass increment + layer wrap in one atomic release store) -> 0 spurious aborts! */
            q4_ecache_bind_lookahead(ec, NULL);
            q4_ecache_set_prefetch(ec, 4u);
            q4_ecache_get_w2_moe_stats(ec, &w2);
            const uint64_t aborts_before_wrap = w2.edf_stale_aborted;
            const uint16_t wrap_l0_hints[2] = { 40u, 41u };
            uint32_t pf_wrap = q4_ecache_prefetch_layer(ec, 0u, wrap_l0_hints, 2u);
            memset(&mb, 0, sizeof(mb));
            mb.layer_id = 0u; mb.batch_k = 1u; mb.n_misses = 2u;
            mb.entries[0].layer_id = 0u; mb.entries[0].expert_id = 40u;
            mb.entries[1].layer_id = 0u; mb.entries[1].expert_id = 41u;
            __atomic_store_n(&mb.dsp_req_seq, seq++, __ATOMIC_RELEASE);
            int rc_wrap = q4_ecache_serve_mailbox(ec, &mb);
            q4_ecache_drain_prefetch(ec);
            q4_ecache_get_w2_moe_stats(ec, &w2);
            CHECK(pf_wrap >= 1u && rc_wrap == 0 && w2.edf_stale_aborted == aborts_before_wrap,
                  "S12 R2 [P0-1]: L3->L0 pass wrap has 0 spurious stale aborts & 0 pf_waits errors");

            /* 5. Live ProMoE GoodPred(Delta) Closed-Loop Auto-Pause under 0% Useful Prefetch Regime:
             *    Unbind lookahead, enable prefetch=4, prefetch 20+ distinct unused cold experts on Layer 2
             *    while Layer 2 demand waves request only {6, 7} -> GoodPred drops to 0.0 and auto-pauses! */
            q4_ecache_bind_lookahead(ec, NULL);
            q4_ecache_set_prefetch(ec, 4u);
            const uint16_t bad_hints[4] = { 56u, 57u, 58u, 59u };
            for (uint32_t step = 0u; step < 12u; step++) {
                uint16_t step_hints[4];
                for (uint32_t j = 0u; j < 4u; j++) {
                    step_hints[j] = (uint16_t)(24u + ((step * 4u + j) % 32u));
                }
                (void)q4_ecache_prefetch_layer(ec, 2u, step_hints, 4u);
                q4_ecache_drain_prefetch(ec);

                memset(&mb, 0, sizeof(mb));
                mb.layer_id = 2u; mb.batch_k = 1u; mb.n_misses = 2u;
                mb.entries[0].layer_id = 2u; mb.entries[0].expert_id = 6u;
                mb.entries[1].layer_id = 2u; mb.entries[1].expert_id = 7u;
                __atomic_store_n(&mb.dsp_req_seq, seq++, __ATOMIC_RELEASE);
                (void)q4_ecache_serve_mailbox(ec, &mb);
                q4_ecache_drain_prefetch(ec);

                q4_goodpred_decision_t gchk;
                q4_ecache_get_goodpred_decision(ec, &gchk);
                if (!gchk.prefetch_enabled) break;
            }
            q4_goodpred_decision_t gdec;
            q4_ecache_get_goodpred_decision(ec, &gdec);
            q4_ecache_get_w2_moe_stats(ec, &w2);
            uint32_t pf_while_paused = q4_ecache_prefetch_layer(ec, 2u, bad_hints, 4u);
            CHECK(!gdec.prefetch_enabled && w2.goodpred_paused && w2.goodpred_pauses >= 1ULL &&
                  pf_while_paused == 0u,
                  "S12 live ProMoE GoodPred auto-pauses on 0%-hit regime and gates prefetch to 0 B UFS");

            q4_ecache_destroy(ec);
            q4_moe_lookahead_destroy(la);
        } else {
            if (ec) q4_ecache_destroy(ec);
            if (la) q4_moe_lookahead_destroy(la);
        }
    }
    free(stg_mem);
    free(t2_mem);
    free(t1_mem);
    free(locs);
    (void)unlink(fpath);
}

/* =========================================================================
 * Suite 13: Live M1.6 Host Bank A/B Miss-Wave Pinning + NG-ISA-10 Buddy
 *           Safety + Quiescent Reclaim + Concurrent Mock-DSP TSan Stress
 * ========================================================================= */

typedef struct w2_s13_host_arg {
    q4_expert_cache_t *ec;
    q4_miss_mailbox_t *mb;
    _Atomic bool       stop;
    uint32_t           waves_served;
    int                err_rc;
} w2_s13_host_arg_t;

static void *w2_s13_host_poll_fn(void *arg) {
    w2_s13_host_arg_t *ha = (w2_s13_host_arg_t *)arg;
    while (!atomic_load_explicit(&ha->stop, memory_order_acquire)) {
        uint64_t rseq = __atomic_load_n(&ha->mb->dsp_req_seq, __ATOMIC_ACQUIRE);
        uint64_t aseq = __atomic_load_n(&ha->mb->host_ack_seq, __ATOMIC_ACQUIRE);
        if (rseq != aseq) {
            int rc = q4_ecache_serve_mailbox(ha->ec, ha->mb);
            if (rc != 0) ha->err_rc = rc;
            ha->waves_served++;
        } else {
            struct timespec ts = { 0, 50000L };
            nanosleep(&ts, NULL);
        }
    }
    return NULL;
}

static void test_live_ecache_bank_ab_pinning_and_tsan(void) {
    printf("[S13] Live M1.6 Host Bank A/B Miss-Wave Pinning + NG-ISA-10 + TSan Stress\n");

    char fpath[128];
    snprintf(fpath, sizeof(fpath), "/tmp/q4_w2_s13_%d.bin", (int)getpid());
    const uint32_t nl = 2u, ne = 32u, exp_sz = 4096u, n_slots = 16u;
    q4_expert_loc_t *locs = (q4_expert_loc_t *)calloc((size_t)nl * ne, sizeof(*locs));
    uint8_t *t1_mem = NULL;
    CHECK(locs != NULL && w2_create_mock_weights(fpath, nl, ne, exp_sz, locs) == 0 &&
          posix_memalign((void **)&t1_mem, 4096u, (size_t)n_slots * exp_sz) == 0 && t1_mem != NULL,
          "S13 setup mock 2x32 file + 16-slot T1 buffer");

    if (locs && t1_mem) {
        memset(t1_mem, 0, (size_t)n_slots * exp_sz);
        q4_rpc_chunk_desc_t ch;
        memset(&ch, 0, sizeof(ch));
        ch.host_ptr   = t1_mem;
        ch.dsp_addr   = 0x10000000ULL;
        ch.size_bytes = (size_t)n_slots * exp_sz;
        ch.dmabuf_fd  = -1;
        ch.region_id  = 1u;

        /* R2 [P0-2b]: Default OFF on v4.2.0/main DSP (avoids 2x dcache_flush_inv per miss
         * when DSP lacks M1.6 do_pipe_ab); explicit HARMONY_BANK_AB_PIN=1 opts in! */
        (void)unsetenv("HARMONY_BANK_AB_PIN");
        q4_expert_cache_t *ec_def = q4_ecache_create(fpath, nl, ne, locs, exp_sz, &ch, 1u, 4, NULL);
        CHECK(ec_def != NULL && !q4_ecache_get_bank_ab_pin_enabled(ec_def),
              "S13 R2 [P0-2b]: M1.6 Bank A/B pinning defaults OFF when HARMONY_BANK_AB_PIN unset");
        if (ec_def) q4_ecache_destroy(ec_def);

        (void)setenv("HARMONY_BANK_AB_PIN", "1", 1);
        q4_expert_cache_t *ec = q4_ecache_create(fpath, nl, ne, locs, exp_sz, &ch, 1u, 4, NULL);
        (void)unsetenv("HARMONY_BANK_AB_PIN");
        CHECK(ec != NULL && q4_ecache_get_bank_ab_pin_enabled(ec),
              "S13 R2 [P0-2b]: HARMONY_BANK_AB_PIN=1 enables M1.6 Bank A/B pinning cleanly");

        if (ec) {
            q4_exp_cache_hdr_t sh_hdr;
            uint32_t           sh_lookup[64];
            q4_exp_slot_t      sh_slots[16];
            q4_ecache_bind_shared_table(ec, &sh_hdr, sh_lookup, sh_slots);

            q4_miss_mailbox_t mb;
            uint64_t seq = 1ULL;

            /* 1. Single-token decode (batch_k == 1) & B=8 verify decode (batch_k == 8 < 32)
             *    must keep assigned_slot == Q4_SLOT_INVALID (R2 [P0-2b]) */
            memset(&mb, 0, sizeof(mb));
            mb.layer_id = 0u; mb.batch_k = 1u; mb.n_misses = 2u;
            mb.entries[0].layer_id = 0u; mb.entries[0].expert_id = 0u;
            mb.entries[0].total_bytes = exp_sz; mb.entries[0].assigned_slot = Q4_SLOT_INVALID;
            mb.entries[1].layer_id = 0u; mb.entries[1].expert_id = 1u;
            mb.entries[1].total_bytes = exp_sz; mb.entries[1].assigned_slot = Q4_SLOT_INVALID;
            __atomic_store_n(&mb.dsp_req_seq, seq++, __ATOMIC_RELEASE);
            CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0 &&
                  mb.entries[0].assigned_slot == Q4_SLOT_INVALID &&
                  mb.entries[1].assigned_slot == Q4_SLOT_INVALID,
                  "S13 batch_k==1 decode skips Bank A/B pinning (assigned_slot=INVALID)");

            memset(&mb, 0, sizeof(mb));
            mb.layer_id = 0u; mb.batch_k = 8u; mb.n_misses = 2u;
            mb.entries[0].layer_id = 0u; mb.entries[0].expert_id = 0u;
            mb.entries[0].total_bytes = exp_sz; mb.entries[0].assigned_slot = Q4_SLOT_INVALID;
            mb.entries[1].layer_id = 0u; mb.entries[1].expert_id = 1u;
            mb.entries[1].total_bytes = exp_sz; mb.entries[1].assigned_slot = Q4_SLOT_INVALID;
            __atomic_store_n(&mb.dsp_req_seq, seq++, __ATOMIC_RELEASE);
            CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0 &&
                  mb.entries[0].assigned_slot == Q4_SLOT_INVALID &&
                  mb.entries[1].assigned_slot == Q4_SLOT_INVALID,
                  "S13 R2 [P0-2b]: batch_k==8 decode skips Bank A/B pinning (gate batch_k>=32)");

            /* 1b. Legacy zero-filled mock (total_bytes==0, assigned_slot==0) stays #850-safe INVALID */
            memset(&mb, 0, sizeof(mb));
            mb.layer_id = 0u; mb.batch_k = 32u; mb.n_misses = 2u;
            mb.entries[0].layer_id = 0u; mb.entries[0].expert_id = 2u;
            mb.entries[1].layer_id = 0u; mb.entries[1].expert_id = 3u;
            __atomic_store_n(&mb.dsp_req_seq, seq++, __ATOMIC_RELEASE);
            CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0 &&
                  mb.entries[0].assigned_slot == Q4_SLOT_INVALID &&
                  mb.entries[1].assigned_slot == Q4_SLOT_INVALID,
                  "S13 legacy zero-filled mock (non-DSP contract) skips Bank A/B pinning cleanly");

            /* 2. Multi-wave prefill Bank A (batch_k=32, n=4, dyn_sh=16 >= 2*4): all 4 slots pinned ref_count==1! */
            memset(&mb, 0, sizeof(mb));
            mb.layer_id = 0u; mb.batch_k = 32u; mb.n_misses = 4u;
            for (uint32_t i = 0u; i < 4u; i++) {
                mb.entries[i].layer_id      = 0u;
                mb.entries[i].expert_id     = (uint16_t)(4u + i);
                mb.entries[i].total_bytes   = exp_sz;
                mb.entries[i].assigned_slot = Q4_SLOT_INVALID;
            }
            __atomic_store_n(&mb.dsp_req_seq, seq++, __ATOMIC_RELEASE);
            CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0, "S13 Wave A mailbox serve succeeds");

            uint32_t ba_slots[4];
            uint64_t ba_vas[4];
            bool ba_ok = true;
            for (uint32_t i = 0u; i < 4u; i++) {
                ba_slots[i] = mb.entries[i].assigned_slot;
                ba_vas[i]   = mb.entries[i].slot_dsp_vaddr;
                if (ba_slots[i] >= n_slots || ba_vas[i] == 0ULL ||
                    __atomic_load_n(&sh_slots[ba_slots[i]].ref_count, __ATOMIC_ACQUIRE) != 1u) {
                    ba_ok = false;
                }
            }
            q4_ecache_w2_moe_stats_t w2;
            q4_ecache_get_w2_moe_stats(ec, &w2);
            CHECK(ba_ok && w2.bank_ab_pinned == 4ULL,
                  "S13 Wave A pins all 4 slots with assigned_slot<16 & sh_slots[].ref_count==1");

            /* 3. Wave B on SAME layer while DSP still holds Bank A pinned:
             *    Host MUST NOT evict Bank A slots, Bank A payloads stay 100% intact,
             *    and Bank A ref_count remains == 1 until DSP unpins! */
            memset(&mb, 0, sizeof(mb));
            mb.layer_id = 0u; mb.batch_k = 32u; mb.n_misses = 4u;
            for (uint32_t i = 0u; i < 4u; i++) {
                mb.entries[i].layer_id      = 0u;
                mb.entries[i].expert_id     = (uint16_t)(8u + i);
                mb.entries[i].total_bytes   = exp_sz;
                mb.entries[i].assigned_slot = Q4_SLOT_INVALID;
            }
            __atomic_store_n(&mb.dsp_req_seq, seq++, __ATOMIC_RELEASE);
            CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0, "S13 Wave B concurrent-with-Bank-A serve succeeds");

            bool bb_disjoint = true;
            for (uint32_t i = 0u; i < 4u; i++) {
                if (__atomic_load_n(&sh_slots[ba_slots[i]].ref_count, __ATOMIC_ACQUIRE) != 1u) {
                    bb_disjoint = false;
                }
                const uint8_t *p = t1_mem + (size_t)(ba_vas[i] - ch.dsp_addr);
                if (p[0] != 0u || p[1] != (uint8_t)(4u + i)) bb_disjoint = false;
                for (uint32_t j = 0u; j < 4u; j++) {
                    if (mb.entries[j].slot_dsp_vaddr == ba_vas[i]) bb_disjoint = false;
                }
            }
            CHECK(bb_disjoint,
                  "S13 Wave B never evicts pinned Bank A slots & Bank A payloads remain 100% intact");

            /* 3b. R2 [P0-2a]: Mid-step layer transition MUST NOT mutate sh_slots[].ref_count!
             *     Serve Layer 1 wave mid-step -> Bank A pins remain == 1 and reclaims == 0 until quiescence! */
            memset(&mb, 0, sizeof(mb));
            mb.layer_id = 1u; mb.batch_k = 32u; mb.n_misses = 2u;
            mb.entries[0].layer_id = 1u; mb.entries[0].expert_id = 16u;
            mb.entries[0].total_bytes = exp_sz; mb.entries[0].assigned_slot = Q4_SLOT_INVALID;
            mb.entries[1].layer_id = 1u; mb.entries[1].expert_id = 17u;
            mb.entries[1].total_bytes = exp_sz; mb.entries[1].assigned_slot = Q4_SLOT_INVALID;
            __atomic_store_n(&mb.dsp_req_seq, seq++, __ATOMIC_RELEASE);
            CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0, "S13 Wave C (Layer 1) mid-step serve succeeds");
            bool mid_step_untouched = true;
            for (uint32_t i = 0u; i < 4u; i++) {
                if (__atomic_load_n(&sh_slots[ba_slots[i]].ref_count, __ATOMIC_ACQUIRE) != 1u) {
                    mid_step_untouched = false;
                }
            }
            q4_ecache_get_w2_moe_stats(ec, &w2);
            CHECK(mid_step_untouched && w2.bank_ab_quiescent_reclaims == 0ULL,
                  "S13 R2 [P0-2a]: zero mid-step ref_count decrements across waves & layer transitions");

            /* 4. Quiescent reclaim clears ALL Host Bank A/B pins (0 leaked ref_counts!) */
            q4_ecache_release_dma40_pins(ec);
            bool all_zero = true;
            for (uint32_t s = 0u; s < n_slots; s++) {
                if (__atomic_load_n(&sh_slots[s].ref_count, __ATOMIC_ACQUIRE) != 0u) all_zero = false;
            }
            q4_ecache_get_w2_moe_stats(ec, &w2);
            CHECK(all_zero && w2.bank_ab_quiescent_reclaims >= 8ULL,
                  "S13 q4_ecache_release_dma40_pins reclaims all step Bank A/B pins cleanly (0 leaks)");

            /* 5. NG-ISA-10 64-Byte Cacheline Buddy Safety Check:
             *    First fill remaining free T1 slots so all 16 slots are occupied (free_list empty).
             *    Then pin every EVEN slot {0,2,4,6,8,10,12,14} as if DSP holds dynamic hit pins.
             *    t1_slot_busy_dsp skips every pinned even slot, forcing eviction onto ODD slots
             *    {1,3,5,7,9,11,13,15}; EVERY odd slot's buddy (sh_sid^1) has ref_count==1 ->
             *    Host MUST skip writing sh_slots[odd].ref_count, return INVALID, & bump buddy_skips! */
            memset(&mb, 0, sizeof(mb));
            mb.layer_id = 0u; mb.batch_k = 1u; mb.n_misses = 4u;
            for (uint32_t i = 0u; i < 4u; i++) {
                mb.entries[i].layer_id  = 0u;
                mb.entries[i].expert_id = (uint16_t)(12u + i);
            }
            __atomic_store_n(&mb.dsp_req_seq, seq++, __ATOMIC_RELEASE);
            (void)q4_ecache_serve_mailbox(ec, &mb);
            q4_ecache_release_dma40_pins(ec);

            for (uint32_t s = 0u; s < n_slots; s += 2u) {
                __atomic_store_n(&sh_slots[s].ref_count, 1u, __ATOMIC_RELEASE);
            }
            q4_ecache_get_w2_moe_stats(ec, &w2);
            const uint64_t skips_before = w2.bank_ab_buddy_skips;
            memset(&mb, 0, sizeof(mb));
            mb.layer_id = 1u; mb.batch_k = 32u; mb.n_misses = 2u;
            mb.entries[0].layer_id = 1u; mb.entries[0].expert_id = 20u;
            mb.entries[0].total_bytes = exp_sz; mb.entries[0].assigned_slot = Q4_SLOT_INVALID;
            mb.entries[1].layer_id = 1u; mb.entries[1].expert_id = 21u;
            mb.entries[1].total_bytes = exp_sz; mb.entries[1].assigned_slot = Q4_SLOT_INVALID;
            __atomic_store_n(&mb.dsp_req_seq, seq++, __ATOMIC_RELEASE);
            CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0 &&
                  mb.entries[0].assigned_slot == Q4_SLOT_INVALID &&
                  mb.entries[1].assigned_slot == Q4_SLOT_INVALID,
                  "S13 NG-ISA-10 64B buddy guard refuses to write odd slot when even buddy is DSP-pinned");
            bool odds_untouched = true;
            for (uint32_t s = 1u; s < n_slots; s += 2u) {
                if (__atomic_load_n(&sh_slots[s].ref_count, __ATOMIC_ACQUIRE) != 0u) odds_untouched = false;
            }
            q4_ecache_get_w2_moe_stats(ec, &w2);
            CHECK(odds_untouched && (w2.bank_ab_buddy_skips >= skips_before + 2ULL),
                  "S13 NG-ISA-10 buddy guard leaves odd ref_counts==0 & increments bank_ab_buddy_skips");
            for (uint32_t s = 0u; s < n_slots; s += 2u) {
                __atomic_store_n(&sh_slots[s].ref_count, 0u, __ATOMIC_RELEASE);
            }

            /* 6. Runtime disable toggle forces assigned_slot == Q4_SLOT_INVALID even at batch_k=32 */
            q4_ecache_set_bank_ab_pin_enabled(ec, false);
            memset(&mb, 0, sizeof(mb));
            mb.layer_id = 1u; mb.batch_k = 32u; mb.n_misses = 2u;
            mb.entries[0].layer_id = 1u; mb.entries[0].expert_id = 22u;
            mb.entries[0].total_bytes = exp_sz; mb.entries[0].assigned_slot = Q4_SLOT_INVALID;
            mb.entries[1].layer_id = 1u; mb.entries[1].expert_id = 23u;
            mb.entries[1].total_bytes = exp_sz; mb.entries[1].assigned_slot = Q4_SLOT_INVALID;
            __atomic_store_n(&mb.dsp_req_seq, seq++, __ATOMIC_RELEASE);
            CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0 &&
                  mb.entries[0].assigned_slot == Q4_SLOT_INVALID &&
                  mb.entries[1].assigned_slot == Q4_SLOT_INVALID,
                  "S13 runtime toggle Bank A/B OFF cleanly falls back to assigned_slot=INVALID");
            q4_ecache_set_bank_ab_pin_enabled(ec, true);
            q4_ecache_release_dma40_pins(ec);

            /* 7. Concurrent Host + Mock-DSP Pipelined Bank A/B Stress (16 waves, batch_k=32 under TSan!) */
            memset(&mb, 0, sizeof(mb));
            w2_s13_host_arg_t harg;
            harg.ec           = ec;
            harg.mb           = &mb;
            harg.waves_served = 0u;
            harg.err_rc       = 0;
            atomic_init(&harg.stop, false);
            pthread_t hthr;
            CHECK(pthread_create(&hthr, NULL, w2_s13_host_poll_fn, &harg) == 0,
                  "S13 spawn concurrent Host mailbox worker for Bank A/B TSan stress");

            uint32_t prev_unpin[4] = { Q4_SLOT_INVALID, Q4_SLOT_INVALID, Q4_SLOT_INVALID, Q4_SLOT_INVALID };
            uint32_t n_prev_unpin  = 0u;
            uint64_t prev_vas[4]   = { 0ULL };
            uint16_t prev_lid[4]   = { 0u };
            uint16_t prev_eid[4]   = { 0u };
            bool tsan_payload_ok   = true;
            uint32_t tsan_ab_waves = 0u;

            for (uint32_t w = 0u; w < 16u; w++) {
                const uint32_t lid = (w / 8u) % nl;
                mb.layer_id = lid;
                mb.batch_k  = 32u;
                mb.n_misses = 2u;
                mb.entries[0].layer_id      = (uint16_t)lid;
                mb.entries[0].expert_id     = (uint16_t)((w * 2u) % ne);
                mb.entries[0].total_bytes   = exp_sz;
                mb.entries[0].assigned_slot = Q4_SLOT_INVALID;
                mb.entries[1].layer_id      = (uint16_t)lid;
                mb.entries[1].expert_id     = (uint16_t)((w * 2u + 1u) % ne);
                mb.entries[1].total_bytes   = exp_sz;
                mb.entries[1].assigned_slot = Q4_SLOT_INVALID;
                __atomic_store_n(&mb.host_ready_bitmap[0], 0ULL, __ATOMIC_RELAXED);
                const uint64_t wseq = (uint64_t)(w + 1u);
                __atomic_store_n(&mb.dsp_req_seq, wseq, __ATOMIC_RELEASE);

                /* While Host loads Wave w (Bank B), Mock DSP verifies Bank A payload & unpins! */
                for (uint32_t k = 0u; k < n_prev_unpin; k++) {
                    const uint8_t *p = t1_mem + (size_t)(prev_vas[k] - ch.dsp_addr);
                    if (p[0] != (uint8_t)prev_lid[k] || p[1] != (uint8_t)prev_eid[k]) {
                        tsan_payload_ok = false;
                    }
                    uint32_t si = prev_unpin[k];
                    if (si < n_slots) {
                        uint32_t cur = __atomic_load_n(&sh_slots[si].ref_count, __ATOMIC_ACQUIRE);
                        while (cur > 0u) {
                            if (__atomic_compare_exchange_n(&sh_slots[si].ref_count,
                                                            &cur, cur - 1u, false,
                                                            __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                                break;
                            }
                        }
                    }
                }
                n_prev_unpin = 0u;

                /* Canonical dsp/moe_fused.c order: wait for all host_ready_bitmap bits FIRST,
                 * THEN wait for host_ack_seq == wseq before reusing mb for the next wave! */
                while ((__atomic_load_n(&mb.host_ready_bitmap[0], __ATOMIC_ACQUIRE) & 0x3ULL) != 0x3ULL) {
                    struct timespec ts = { 0, 50000L };
                    nanosleep(&ts, NULL);
                }
                while (__atomic_load_n(&mb.host_ack_seq, __ATOMIC_ACQUIRE) != wseq) {
                    struct timespec ts = { 0, 50000L };
                    nanosleep(&ts, NULL);
                }
                bool all_pinned_wave = true;
                for (uint32_t i = 0u; i < 2u; i++) {
                    uint32_t as = mb.entries[i].assigned_slot;
                    uint64_t va = mb.entries[i].slot_dsp_vaddr;
                    if (va < ch.dsp_addr || va >= ch.dsp_addr + ch.size_bytes) {
                        tsan_payload_ok = false;
                    } else if (as < n_slots) {
                        prev_unpin[n_prev_unpin] = as;
                        prev_vas[n_prev_unpin]   = va;
                        prev_lid[n_prev_unpin]   = mb.entries[i].layer_id;
                        prev_eid[n_prev_unpin]   = mb.entries[i].expert_id;
                        n_prev_unpin++;
                    } else {
                        all_pinned_wave = false;
                    }
                }
                if (all_pinned_wave) tsan_ab_waves++;
            }
            /* Drain final wave unpins */
            for (uint32_t k = 0u; k < n_prev_unpin; k++) {
                uint32_t si = prev_unpin[k];
                if (si < n_slots) {
                    uint32_t cur = __atomic_load_n(&sh_slots[si].ref_count, __ATOMIC_ACQUIRE);
                    while (cur > 0u) {
                        if (__atomic_compare_exchange_n(&sh_slots[si].ref_count,
                                                        &cur, cur - 1u, false,
                                                        __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                            break;
                        }
                    }
                }
            }
            atomic_store_explicit(&harg.stop, true, memory_order_release);
            pthread_join(hthr, NULL);
            q4_ecache_release_dma40_pins(ec);

            bool final_zero = true;
            for (uint32_t s = 0u; s < n_slots; s++) {
                if (__atomic_load_n(&sh_slots[s].ref_count, __ATOMIC_ACQUIRE) != 0u) final_zero = false;
            }
            CHECK(harg.err_rc == 0 && harg.waves_served == 16u &&
                  tsan_payload_ok && tsan_ab_waves >= 8u && final_zero,
                  "S13 concurrent 16-wave Host<->Mock-DSP Bank A/B TSan stress: 0 errors, bit-exact, 0 leaked pins");

            q4_ecache_destroy(ec);
        }
    }
    free(t1_mem);
    free(locs);
    (void)unlink(fpath);
}

#endif /* Q4_MDP_LIVE_ECACHE_TESTS */

int main(void) {
    printf("=== test_v421_moe_dp_sched (PR-M2 + W2-2 Live MoE Scheduling & Bank A/B Suite) ===\n");
    test_footprint_and_invalid_args();
    test_dp_knapsack_oracle_and_perf();
    test_layer_victim_selector();
    test_seqmoe_matroid_edf_scheduler();
    test_promoe_goodpred_tuner();
    test_sglang_coact_cluster_seeder();
    test_ssam_bounded_nll_and_qsa_pin();
    test_coupled_sim_and_fuzz();
    test_r1_audit_regressions();
    test_8gb_t1_exp_floor_nctx_guard();
#ifdef Q4_MDP_LIVE_ECACHE_TESTS
    test_live_ecache_adapmoe_dp_and_policy1();
    test_live_ecache_edf_goodpred_coact_and_c1_guards();
    test_live_ecache_bank_ab_pinning_and_tsan();
#endif

    printf("=== SUMMARY: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
