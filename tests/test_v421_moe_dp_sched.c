/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * test_v421_moe_dp_sched.c - Exhaustive unit, brute-force oracle, performance,
 *                            and adversarial fuzz tests for q4_moe_dp_sched.{h,c}.
 */
#include "q4_moe_dp_sched.h"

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
#  if __has_feature(address_sanitizer) || __has_feature(undefined_behavior_sanitizer)
#    define TEST_M2_HAS_SAN 1
#  endif
#endif
#if !defined(TEST_M2_HAS_SAN) && (defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_UNDEFINED__) || !defined(__OPTIMIZE__))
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

int main(void) {
    printf("=== test_v421_moe_dp_sched (PR-M2 Clean-Room MoE Scheduling & sSAM Suite) ===\n");
    test_footprint_and_invalid_args();
    test_dp_knapsack_oracle_and_perf();
    test_layer_victim_selector();
    test_seqmoe_matroid_edf_scheduler();
    test_promoe_goodpred_tuner();
    test_sglang_coact_cluster_seeder();
    test_ssam_bounded_nll_and_qsa_pin();
    test_coupled_sim_and_fuzz();
    test_r1_audit_regressions();

    printf("=== SUMMARY: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
