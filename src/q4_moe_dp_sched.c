/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_moe_dp_sched.c - Clean-Room v4.2.1 MoE Cache, Prefetch & sSAM Co-Design Modules
 *
 * Zero dynamic heap allocations, zero non-const static mutable buffers,
 * strict NaN/Inf/OOB defensive hygiene, and 100% deterministic tie-breaking.
 */
#include "q4_moe_dp_sched.h"

#include <math.h>
#include <string.h>

/* =========================================================================
 * Internal Sanitization & Fast Sort Helpers
 * ========================================================================= */

static inline float mdp_sanitize_nonneg(float v) {
    if (!isfinite(v) || v <= 0.0f) return 0.0f;
    return v;
}

static inline float mdp_clampf(float v, float lo, float hi) {
    if (!isfinite(v)) return lo;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

/* Deterministic in-place descending Shell sort (Ciura gaps) for n <= 256.
 * Zero heap allocation, zero function-pointer overhead, < 2 us for n=256. */
static void mdp_sort_desc_f32(float *arr, uint32_t n) {
    static const uint32_t kGaps[7] = { 132u, 57u, 23u, 10u, 4u, 1u, 0u };
    for (uint32_t gi = 0u; kGaps[gi] != 0u; gi++) {
        const uint32_t gap = kGaps[gi];
        if (gap >= n) continue;
        for (uint32_t i = gap; i < n; i++) {
            const float val = arr[i];
            uint32_t j = i;
            while (j >= gap && arr[j - gap] < val) {
                arr[j] = arr[j - gap];
                j -= gap;
            }
            arr[j] = val;
        }
    }
}

/* =========================================================================
 * 1. Exact 40-Layer Bellman DP Cache Knapsack & O(L) Victim Selector
 * ========================================================================= */

/* Parameter-level restrict gives both GCC and Clang/LLVM true noalias metadata.
 * 4-way u-register-blocked relaxation cuts dst[] and ch[] memory traffic by 4x
 * while preserving exact ascending-u tie-breaking (strict '<' keeps smallest u). */
static void mdp_dp_relax_row1(const float *restrict src,
                              float *restrict dst,
                              uint32_t *restrict ch,
                              uint32_t len,
                              float cu,
                              uint32_t u) {
    for (uint32_t k = 0u; k < len; k++) {
        const float cand = src[k] + cu;
        if (cand < dst[k]) {
            dst[k] = cand;
            ch[k]  = u;
        }
    }
}

/* src_base points to dp_prev[j_core_lo - (u0 + 3)], so for each k:
 *   src_base[k + 3] == dp_prev[j - u0],
 *   src_base[k + 2] == dp_prev[j - (u0 + 1)],
 *   src_base[k + 1] == dp_prev[j - (u0 + 2)],
 *   src_base[k + 0] == dp_prev[j - (u0 + 3)]. */
static void mdp_dp_relax_row4(const float *restrict src_base,
                              float *restrict dst,
                              uint32_t *restrict ch,
                              uint32_t len,
                              float c0, float c1, float c2, float c3,
                              uint32_t u0) {
    const uint32_t u1 = u0 + 1u;
    const uint32_t u2 = u0 + 2u;
    const uint32_t u3 = u0 + 3u;
    for (uint32_t k = 0u; k < len; k++) {
        float    best = dst[k];
        uint32_t bu   = ch[k];
        const float v0 = src_base[k + 3u] + c0;
        const float v1 = src_base[k + 2u] + c1;
        const float v2 = src_base[k + 1u] + c2;
        const float v3 = src_base[k]      + c3;
        if (v0 < best) { best = v0; bu = u0; }
        if (v1 < best) { best = v1; bu = u1; }
        if (v2 < best) { best = v2; bu = u2; }
        if (v3 < best) { best = v3; bu = u3; }
        dst[k] = best;
        ch[k]  = bu;
    }
}

/* Shared exact Bellman DP solver operating on ws->cost_tbl[0..nl-1][0..max_u_layer].
 *
 * Uses reachable-capacity windows [prev_lo..prev_hi] and an interchanged (u outer,
 * contiguous unit-stride j inner) recurrence with pointer-swapping so GCC/Clang
 * auto-vectorize the inner loop cleanly with zero kInf checks and zero memcpy.
 * Deterministic tie-breaking: strict '<' with ascending u keeps the smallest u. */
static void mdp_run_bellman_dp(q4_dp_knapsack_ws_t *ws,
                               uint32_t nl,
                               uint32_t B,
                               const uint32_t *u_min,
                               const uint32_t *u_max,
                               uint32_t *out_units) {
    const float kInf = 1.0e30f;

    uint32_t suffix_min[Q4_MDP_MAX_LAYERS + 1u];
    suffix_min[nl] = 0u;
    for (uint32_t rev = 0u; rev < nl; rev++) {
        const uint32_t l = (nl - 1u) - rev;
        suffix_min[l] = suffix_min[l + 1u] + u_min[l];
    }

    float *dp_prev = ws->dp_prev;
    float *dp_cur  = ws->dp_cur;

    uint32_t prev_lo = u_min[0];
    uint32_t max_j0  = (B >= suffix_min[1]) ? (B - suffix_min[1]) : 0u;
    uint32_t prev_hi = (u_max[0] < max_j0) ? u_max[0] : max_j0;
    if (prev_lo > prev_hi) prev_lo = prev_hi;

    for (uint32_t u = prev_lo; u <= prev_hi; u++) {
        dp_prev[u]       = ws->cost_tbl[0][u];
        ws->choice[0][u] = (uint8_t)u;
    }

    uint32_t ch32_row[Q4_MDP_DP_MAX_UNITS + 1u];

    for (uint32_t l = 1u; l < nl; l++) {
        const float   *ct       = ws->cost_tbl[l];
        const uint32_t lo       = u_min[l];
        const uint32_t hi       = u_max[l];
        const uint32_t max_jl   = (B >= suffix_min[l + 1u]) ? (B - suffix_min[l + 1u]) : 0u;
        const uint32_t cur_lo   = prev_lo + lo;
        uint32_t       cur_hi   = prev_hi + hi;
        if (cur_hi > max_jl) cur_hi = max_jl;

        for (uint32_t j = cur_lo; j <= cur_hi; j++) {
            dp_cur[j]   = kInf;
            ch32_row[j] = lo;
        }

        uint32_t u = lo;
        while (u + 3u <= hi) {
            const uint32_t j_core_lo = prev_lo + u + 3u;
            const uint32_t j_core_hi = (prev_hi + u < cur_hi) ? (prev_hi + u) : cur_hi;
            if (j_core_lo <= j_core_hi) {
                /* Leading edge: j in [prev_lo + u .. j_core_lo - 1] (at most 3 items) */
                for (uint32_t t = 0u; t < 3u; t++) {
                    const uint32_t ut = u + t;
                    const uint32_t js = prev_lo + ut;
                    const uint32_t je = j_core_lo - 1u;
                    if (js <= je) {
                        mdp_dp_relax_row1(dp_prev + (js - ut),
                                          dp_cur + js,
                                          ch32_row + js,
                                          (je - js) + 1u, ct[ut], ut);
                    }
                }
                /* Main 4-way register-blocked interior */
                const uint32_t clen = (j_core_hi - j_core_lo) + 1u;
                mdp_dp_relax_row4(dp_prev + (j_core_lo - (u + 3u)),
                                  dp_cur + j_core_lo,
                                  ch32_row + j_core_lo,
                                  clen,
                                  ct[u], ct[u + 1u], ct[u + 2u], ct[u + 3u],
                                  u);
                /* Trailing edge: j in [j_core_hi + 1 .. min(prev_hi + ut, cur_hi)] */
                if (j_core_hi < cur_hi) {
                    for (uint32_t t = 1u; t <= 3u; t++) {
                        const uint32_t ut = u + t;
                        const uint32_t js = j_core_hi + 1u;
                        uint32_t je = prev_hi + ut;
                        if (je > cur_hi) je = cur_hi;
                        if (js <= je) {
                            mdp_dp_relax_row1(dp_prev + (js - ut),
                                              dp_cur + js,
                                              ch32_row + js,
                                              (je - js) + 1u, ct[ut], ut);
                        }
                    }
                }
                u += 4u;
                continue;
            }
            /* Fallback when window < 4 wide */
            const uint32_t j_start = prev_lo + u;
            if (j_start > cur_hi) break;
            uint32_t j_end = prev_hi + u;
            if (j_end > cur_hi) j_end = cur_hi;
            mdp_dp_relax_row1(dp_prev + prev_lo,
                              dp_cur + j_start,
                              ch32_row + j_start,
                              (j_end - j_start) + 1u, ct[u], u);
            u++;
        }
        for (; u <= hi; u++) {
            const uint32_t j_start = prev_lo + u;
            if (j_start > cur_hi) break;
            uint32_t j_end = prev_hi + u;
            if (j_end > cur_hi) j_end = cur_hi;
            mdp_dp_relax_row1(dp_prev + prev_lo,
                              dp_cur + j_start,
                              ch32_row + j_start,
                              (j_end - j_start) + 1u, ct[u], u);
        }

        uint8_t *choice_l = ws->choice[l];
        for (uint32_t j = cur_lo; j <= cur_hi; j++) {
            choice_l[j] = (uint8_t)ch32_row[j];
        }

        float *swap_tmp = dp_prev;
        dp_prev = dp_cur;
        dp_cur  = swap_tmp;
        prev_lo = cur_lo;
        prev_hi = cur_hi;
    }

    uint32_t best_j = prev_lo;
    float    best_v = dp_prev[prev_lo];
    for (uint32_t j = prev_lo + 1u; j <= prev_hi; j++) {
        if (dp_prev[j] < best_v) {
            best_v = dp_prev[j];
            best_j = j;
        }
    }

    uint32_t rem_j = best_j;
    for (uint32_t rev = 0u; rev < nl; rev++) {
        const uint32_t l = (nl - 1u) - rev;
        uint32_t u = (rem_j <= B) ? (uint32_t)ws->choice[l][rem_j] : 0u;
        if (u > rem_j) u = rem_j;
        out_units[l] = u;
        rem_j -= u;
    }
}

void q4_dp_knapsack_cfg_default(q4_dp_knapsack_cfg_t *cfg,
                                uint32_t num_layers,
                                uint32_t experts_per_layer,
                                uint32_t total_floor_budget) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->num_layers         = (num_layers > Q4_MDP_MAX_LAYERS) ? Q4_MDP_MAX_LAYERS : num_layers;
    cfg->experts_per_layer  = (experts_per_layer > Q4_MDP_MAX_EXPERTS)
                            ? Q4_MDP_MAX_EXPERTS : experts_per_layer;
    cfg->total_floor_budget = total_floor_budget;
    cfg->quant_step         = Q4_MDP_DP_DEFAULT_STEP;
    cfg->outlier_layer_mask = (cfg->num_layers > 0u && cfg->num_layers <= 64u)
                            ? (1ULL << (cfg->num_layers - 1u)) : 0ULL;
    cfg->outlier_min_slots  = 0u;
    cfg->global_min_slots   = 0u;
    cfg->global_max_slots   = cfg->experts_per_layer;
}

int q4_dp_knapsack_solve(q4_dp_knapsack_ws_t *ws,
                         const q4_dp_knapsack_cfg_t *cfg,
                         const float *freq_w_flat,
                         const float *layer_weights_opt,
                         q4_dp_knapsack_result_t *out) {
    if (!ws || !cfg || !freq_w_flat || !out) return -1;
    if (cfg->num_layers == 0u || cfg->num_layers > Q4_MDP_MAX_LAYERS ||
        cfg->experts_per_layer == 0u || cfg->experts_per_layer > Q4_MDP_MAX_EXPERTS) {
        return -1;
    }

    const uint32_t nl = cfg->num_layers;
    const uint32_t ne = cfg->experts_per_layer;
    const uint32_t max_possible = nl * ne;
    const uint32_t budget = (cfg->total_floor_budget > max_possible)
                          ? max_possible : cfg->total_floor_budget;

    memset(out, 0, sizeof(*out));

    /* Resolve safe quantization step q so quantized budget B <= Q4_MDP_DP_MAX_UNITS
     * and per-layer quantized max <= Q4_MDP_DP_MAX_LAYER_UNITS. */
    uint32_t q = (cfg->quant_step > 0u) ? cfg->quant_step : Q4_MDP_DP_DEFAULT_STEP;
    const uint32_t min_q_budget = (budget > 0u)
                                ? ((budget + Q4_MDP_DP_MAX_UNITS - 1u) / Q4_MDP_DP_MAX_UNITS)
                                : 1u;
    const uint32_t min_q_layer  = (ne + Q4_MDP_DP_MAX_LAYER_UNITS - 1u) / Q4_MDP_DP_MAX_LAYER_UNITS;
    if (q < min_q_budget) q = min_q_budget;
    if (q < min_q_layer)  q = min_q_layer;

    const uint32_t B = budget / q; /* Floor units; exact remainder distributed greedily below */
    const uint32_t max_u_layer = (ne + q - 1u) / q;
    const uint32_t gmax_slots  = (cfg->global_max_slots > 0u && cfg->global_max_slots < ne)
                               ? cfg->global_max_slots : ne;

    out->effective_step  = q;
    out->effective_units = B;

    uint32_t u_min[Q4_MDP_MAX_LAYERS];
    uint32_t u_max[Q4_MDP_MAX_LAYERS];
    float    l_wt[Q4_MDP_MAX_LAYERS];
    uint32_t sum_u_min = 0u;

    /* 1. Build exact per-layer quantized expected miss-cost table + uniform baseline. */
    const uint32_t unif_base = budget / nl;
    const uint32_t unif_rem  = budget % nl;
    float uniform_cost_acc   = 0.0f;

    for (uint32_t l = 0u; l < nl; l++) {
        const float *row = freq_w_flat + (size_t)l * (size_t)ne;
        double sum_f = 0.0;
        for (uint32_t e = 0u; e < ne; e++) {
            const float v = mdp_sanitize_nonneg(row[e]);
            ws->sorted_tmp[e] = v;
            sum_f += (double)v;
        }
        mdp_sort_desc_f32(ws->sorted_tmp, ne);
        ws->layer_total[l] = sum_f;

        float lw = 1.0f;
        if (layer_weights_opt) {
            const float w_in = layer_weights_opt[l];
            lw = (isfinite(w_in) && w_in >= 0.0f) ? ((w_in > 1.0e6f) ? 1.0e6f : w_in) : 1.0f;
        }
        l_wt[l] = lw;

        /* Precompute prefix sums for quantized units u in [0..max_u_layer]. */
        double pref = 0.0;
        uint32_t idx = 0u;
        for (uint32_t u = 0u; u <= max_u_layer; u++) {
            uint32_t slots = u * q;
            if (slots > ne) slots = ne;
            while (idx < slots) {
                pref += (double)ws->sorted_tmp[idx++];
            }
            float miss_rate;
            if (sum_f > 1e-30) {
                double hit = pref / sum_f;
                if (hit > 1.0) hit = 1.0;
                miss_rate = (float)(1.0 - hit);
            } else {
                miss_rate = 1.0f - ((float)slots / (float)ne);
            }
            ws->cost_tbl[l][u] = lw * miss_rate;
        }

        /* Exact uniform-budget baseline cost for telemetry comparison. */
        uint32_t u_slots = unif_base + ((l < unif_rem) ? 1u : 0u);
        if (u_slots > ne) u_slots = ne;
        if (sum_f > 1e-30) {
            double upref = 0.0;
            for (uint32_t e = 0u; e < u_slots; e++) upref += (double)ws->sorted_tmp[e];
            double hit = upref / sum_f;
            if (hit > 1.0) hit = 1.0;
            uniform_cost_acc += lw * (float)(1.0 - hit);
        } else {
            uniform_cost_acc += lw * (1.0f - ((float)u_slots / (float)ne));
        }

        /* Per-layer quantized bounds (honoring outlier_layer_mask + global bounds). */
        uint32_t min_s = cfg->global_min_slots;
        if ((cfg->outlier_layer_mask & (1ULL << l)) != 0ULL && cfg->outlier_min_slots > min_s) {
            min_s = cfg->outlier_min_slots;
        }
        if (min_s > gmax_slots) min_s = gmax_slots;
        uint32_t ul = (min_s + q - 1u) / q;
        uint32_t uh = gmax_slots / q;
        if (uh > max_u_layer) uh = max_u_layer;
        if (ul > uh) ul = uh;
        u_min[l] = ul;
        u_max[l] = uh;
        sum_u_min += ul;
    }
    out->uniform_miss_cost = uniform_cost_acc;

    /* If sum of requested minimum floors exceeds B, scale u_min down gracefully (0 infeasible!). */
    if (sum_u_min > B) {
        for (uint32_t l = 0u; l < nl; l++) {
            u_min[l] = (sum_u_min > 0u) ? (uint32_t)(((uint64_t)u_min[l] * B) / sum_u_min) : 0u;
        }
    }

    /* 2-3. Exact Bellman DP recurrence + optimal backtracking across all nl layers. */
    uint32_t dp_units[Q4_MDP_MAX_LAYERS];
    mdp_run_bellman_dp(ws, nl, B, u_min, u_max, dp_units);

    uint32_t assigned = 0u;
    for (uint32_t l = 0u; l < nl; l++) {
        uint32_t slots = dp_units[l] * q;
        if (slots > gmax_slots) slots = gmax_slots;
        out->floors[l] = slots;
        assigned += slots;
    }

    /* 4. Greedily allocate any unquantized remainder slots (< q or unused headroom)
     *    by exact marginal weighted hit gain mu_l(f_l) = lw * sorted_l[f_l] / total_l. */
    bool layer_touched[Q4_MDP_MAX_LAYERS];
    memset(layer_touched, 0, sizeof(layer_touched));

    if (assigned < budget) {
        /* Compute exact marginal gain of the next slot for each layer on the fly. */
        float next_gain[Q4_MDP_MAX_LAYERS];
        for (uint32_t l = 0u; l < nl; l++) {
            const uint32_t f = out->floors[l];
            if (f >= gmax_slots) {
                next_gain[l] = -1.0f;
                continue;
            }
            const float *row = freq_w_flat + (size_t)l * (size_t)ne;
            for (uint32_t e = 0u; e < ne; e++) ws->sorted_tmp[e] = mdp_sanitize_nonneg(row[e]);
            mdp_sort_desc_f32(ws->sorted_tmp, ne);
            const double tot = ws->layer_total[l];
            next_gain[l] = (tot > 1e-30)
                         ? (l_wt[l] * (float)((double)ws->sorted_tmp[f] / tot))
                         : (l_wt[l] / (float)ne);
        }

        while (assigned < budget) {
            uint32_t best_l = UINT32_MAX;
            float best_g = 0.0f;
            for (uint32_t l = 0u; l < nl; l++) {
                if (out->floors[l] >= gmax_slots) continue;
                if (next_gain[l] > best_g) {
                    best_g = next_gain[l];
                    best_l = l;
                }
            }
            if (best_l == UINT32_MAX) break;
            out->floors[best_l]++;
            layer_touched[best_l] = true;
            assigned++;
            const uint32_t nf = out->floors[best_l];
            if (nf >= gmax_slots) {
                next_gain[best_l] = -1.0f;
            } else {
                const float *row = freq_w_flat + (size_t)best_l * (size_t)ne;
                for (uint32_t e = 0u; e < ne; e++) ws->sorted_tmp[e] = mdp_sanitize_nonneg(row[e]);
                mdp_sort_desc_f32(ws->sorted_tmp, ne);
                const double tot = ws->layer_total[best_l];
                next_gain[best_l] = (tot > 1e-30)
                                  ? (l_wt[best_l] * (float)((double)ws->sorted_tmp[nf] / tot))
                                  : (l_wt[best_l] / (float)ne);
            }
        }
    }

    /* 5. Compute exact post-remainder expected miss cost (O(1) table lookup for
     *    untouched layers; only re-sort layers that received remainder slots). */
    float final_cost = 0.0f;
    for (uint32_t l = 0u; l < nl; l++) {
        if (!layer_touched[l]) {
            final_cost += ws->cost_tbl[l][dp_units[l]];
            continue;
        }
        const float *row = freq_w_flat + (size_t)l * (size_t)ne;
        for (uint32_t e = 0u; e < ne; e++) ws->sorted_tmp[e] = mdp_sanitize_nonneg(row[e]);
        mdp_sort_desc_f32(ws->sorted_tmp, ne);
        const uint32_t f = (out->floors[l] > ne) ? ne : out->floors[l];
        const double tot = ws->layer_total[l];
        if (tot > 1e-30) {
            double pref = 0.0;
            for (uint32_t e = 0u; e < f; e++) pref += (double)ws->sorted_tmp[e];
            double hit = pref / tot;
            if (hit > 1.0) hit = 1.0;
            final_cost += l_wt[l] * (float)(1.0 - hit);
        } else {
            final_cost += l_wt[l] * (1.0f - ((float)f / (float)ne));
        }
    }

    out->total_assigned     = assigned;
    out->expected_miss_cost = final_cost;
    return 0;
}

int q4_dp_knapsack_solve_from_curves(q4_dp_knapsack_ws_t *ws,
                                     const q4_dp_knapsack_cfg_t *cfg,
                                     const float *miss_curves_flat,
                                     const float *layer_weights_opt,
                                     q4_dp_knapsack_result_t *out) {
    if (!ws || !cfg || !miss_curves_flat || !out) return -1;
    if (cfg->num_layers == 0u || cfg->num_layers > Q4_MDP_MAX_LAYERS ||
        cfg->experts_per_layer == 0u || cfg->experts_per_layer > Q4_MDP_MAX_EXPERTS) {
        return -1;
    }

    const uint32_t nl     = cfg->num_layers;
    const uint32_t ne     = cfg->experts_per_layer;
    const uint32_t stride = ne + 1u;
    const uint32_t max_possible = nl * ne;
    const uint32_t budget = (cfg->total_floor_budget > max_possible)
                          ? max_possible : cfg->total_floor_budget;

    memset(out, 0, sizeof(*out));

    uint32_t q = (cfg->quant_step > 0u) ? cfg->quant_step : Q4_MDP_DP_DEFAULT_STEP;
    const uint32_t min_q_budget = (budget > 0u)
                                ? ((budget + Q4_MDP_DP_MAX_UNITS - 1u) / Q4_MDP_DP_MAX_UNITS)
                                : 1u;
    const uint32_t min_q_layer  = (ne + Q4_MDP_DP_MAX_LAYER_UNITS - 1u) / Q4_MDP_DP_MAX_LAYER_UNITS;
    if (q < min_q_budget) q = min_q_budget;
    if (q < min_q_layer)  q = min_q_layer;

    const uint32_t B           = budget / q;
    const uint32_t max_u_layer = (ne + q - 1u) / q;
    const uint32_t gmax_slots  = (cfg->global_max_slots > 0u && cfg->global_max_slots < ne)
                               ? cfg->global_max_slots : ne;

    out->effective_step  = q;
    out->effective_units = B;

    uint32_t u_min[Q4_MDP_MAX_LAYERS];
    uint32_t u_max[Q4_MDP_MAX_LAYERS];
    float    l_wt[Q4_MDP_MAX_LAYERS];
    uint32_t sum_u_min = 0u;

    const uint32_t unif_base = budget / nl;
    const uint32_t unif_rem  = budget % nl;
    float uniform_cost_acc   = 0.0f;

    for (uint32_t l = 0u; l < nl; l++) {
        const float *curve = miss_curves_flat + (size_t)l * (size_t)stride;
        float lw = 1.0f;
        if (layer_weights_opt) {
            const float w_in = layer_weights_opt[l];
            lw = (isfinite(w_in) && w_in >= 0.0f) ? ((w_in > 1.0e6f) ? 1.0e6f : w_in) : 1.0f;
        }
        l_wt[l] = lw;

        for (uint32_t u = 0u; u <= max_u_layer; u++) {
            uint32_t slots = u * q;
            if (slots > ne) slots = ne;
            const float mr = mdp_clampf(curve[slots], 0.0f, 1.0f);
            ws->cost_tbl[l][u] = lw * mr;
        }

        uint32_t u_slots = unif_base + ((l < unif_rem) ? 1u : 0u);
        if (u_slots > ne) u_slots = ne;
        uniform_cost_acc += lw * mdp_clampf(curve[u_slots], 0.0f, 1.0f);

        uint32_t min_s = cfg->global_min_slots;
        if ((cfg->outlier_layer_mask & (1ULL << l)) != 0ULL && cfg->outlier_min_slots > min_s) {
            min_s = cfg->outlier_min_slots;
        }
        if (min_s > gmax_slots) min_s = gmax_slots;
        uint32_t ul = (min_s + q - 1u) / q;
        uint32_t uh = gmax_slots / q;
        if (uh > max_u_layer) uh = max_u_layer;
        if (ul > uh) ul = uh;
        u_min[l] = ul;
        u_max[l] = uh;
        sum_u_min += ul;
    }
    out->uniform_miss_cost = uniform_cost_acc;

    if (sum_u_min > B) {
        for (uint32_t l = 0u; l < nl; l++) {
            u_min[l] = (sum_u_min > 0u) ? (uint32_t)(((uint64_t)u_min[l] * B) / sum_u_min) : 0u;
        }
    }

    uint32_t dp_units[Q4_MDP_MAX_LAYERS];
    mdp_run_bellman_dp(ws, nl, B, u_min, u_max, dp_units);

    uint32_t assigned = 0u;
    for (uint32_t l = 0u; l < nl; l++) {
        uint32_t slots = dp_units[l] * q;
        if (slots > gmax_slots) slots = gmax_slots;
        out->floors[l] = slots;
        assigned += slots;
    }

    /* Distribute remaining < q slots by steepest single-slot empirical drop. */
    while (assigned < budget) {
        uint32_t best_l = UINT32_MAX;
        float best_drop = 0.0f;
        for (uint32_t l = 0u; l < nl; l++) {
            const uint32_t f = out->floors[l];
            if (f >= gmax_slots || f >= ne) continue;
            const float *curve = miss_curves_flat + (size_t)l * (size_t)stride;
            const float c0 = mdp_clampf(curve[f], 0.0f, 1.0f);
            const float c1 = mdp_clampf(curve[f + 1u], 0.0f, 1.0f);
            const float drop = l_wt[l] * (c0 - c1);
            if (drop > best_drop) {
                best_drop = drop;
                best_l    = l;
            }
        }
        if (best_l == UINT32_MAX) break;
        out->floors[best_l]++;
        assigned++;
    }

    float final_cost = 0.0f;
    for (uint32_t l = 0u; l < nl; l++) {
        const float *curve = miss_curves_flat + (size_t)l * (size_t)stride;
        const uint32_t f = (out->floors[l] > ne) ? ne : out->floors[l];
        final_cost += l_wt[l] * mdp_clampf(curve[f], 0.0f, 1.0f);
    }

    out->total_assigned     = assigned;
    out->expected_miss_cost = final_cost;
    return 0;
}

uint32_t q4_dp_select_layer_victim(uint32_t num_layers,
                                   const uint32_t *layer_res,
                                   const uint32_t *layer_floor,
                                   const q4_dp_layer_victim_cand_t *cands,
                                   uint32_t *out_chosen_layer,
                                   bool *out_floor_respected) {
    if (out_chosen_layer)    *out_chosen_layer    = UINT32_MAX;
    if (out_floor_respected) *out_floor_respected = false;
    if (num_layers == 0u || !layer_res || !layer_floor || !cands) return UINT32_MAX;

    const uint32_t nl = (num_layers > Q4_MDP_MAX_LAYERS) ? Q4_MDP_MAX_LAYERS : num_layers;

    uint32_t best_unprot_slot  = UINT32_MAX;
    uint32_t best_unprot_layer = UINT32_MAX;
    double   best_unprot_score = 0.0;
    uint32_t best_unprot_freq  = UINT32_MAX;

    uint32_t best_any_slot     = UINT32_MAX;
    uint32_t best_any_layer    = UINT32_MAX;
    double   best_any_score    = 0.0;
    uint32_t best_any_freq     = UINT32_MAX;

    for (uint32_t l = 0u; l < nl; l++) {
        const uint32_t sid = cands[l].slot_id;
        if (sid == UINT32_MAX) continue;
        const double sc = isfinite(cands[l].rank_score) ? cands[l].rank_score : 0.0;
        const uint32_t fr = cands[l].freq;

        if (best_any_slot == UINT32_MAX || sc < best_any_score ||
            (sc == best_any_score && (fr < best_any_freq ||
             (fr == best_any_freq && sid < best_any_slot)))) {
            best_any_slot  = sid;
            best_any_layer = l;
            best_any_score = sc;
            best_any_freq  = fr;
        }

        const bool unprot = (layer_res[l] > layer_floor[l]);
        if (unprot) {
            if (best_unprot_slot == UINT32_MAX || sc < best_unprot_score ||
                (sc == best_unprot_score && (fr < best_unprot_freq ||
                 (fr == best_unprot_freq && sid < best_unprot_slot)))) {
                best_unprot_slot  = sid;
                best_unprot_layer = l;
                best_unprot_score = sc;
                best_unprot_freq  = fr;
            }
        }
    }

    if (best_unprot_slot != UINT32_MAX) {
        if (out_chosen_layer)    *out_chosen_layer    = best_unprot_layer;
        if (out_floor_respected) *out_floor_respected = true;
        return best_unprot_slot;
    }
    if (best_any_slot != UINT32_MAX) {
        if (out_chosen_layer)    *out_chosen_layer    = best_any_layer;
        if (out_floor_respected) *out_floor_respected = false;
        return best_any_slot;
    }
    return UINT32_MAX;
}

/* =========================================================================
 * 2. SeqMoE Matroid-Greedy + EDF Prefetch Scheduler & Stale-Layer Abort
 * ========================================================================= */

void q4_edf_sched_cfg_default(q4_edf_sched_cfg_t *cfg,
                              uint32_t num_layers,
                              uint32_t experts_per_layer) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->num_layers          = (num_layers > 0u && num_layers <= Q4_MDP_MAX_LAYERS)
                             ? num_layers : Q4_MDP_MAX_LAYERS;
    cfg->experts_per_layer   = (experts_per_layer > 0u && experts_per_layer <= Q4_MDP_MAX_EXPERTS)
                             ? experts_per_layer : Q4_MDP_MAX_EXPERTS;
    cfg->cutoff_horizon      = 2u;
    cfg->b_cur_init          = 4u;
    cfg->b_avg_init          = 4.0f;
    cfg->b_avg_alpha         = 0.25f;
    cfg->min_confidence      = 0.05f;
    cfg->pf_cap_under_demand = 0u;
    cfg->pf_cap_idle         = 4u;
}

int q4_edf_sched_init(q4_edf_prefetch_sched_t *s, const q4_edf_sched_cfg_t *cfg) {
    if (!s || !cfg) return -1;
    if (cfg->num_layers == 0u || cfg->num_layers > Q4_MDP_MAX_LAYERS ||
        cfg->experts_per_layer == 0u || cfg->experts_per_layer > Q4_MDP_MAX_EXPERTS) {
        return -1;
    }
    memset(s, 0, sizeof(*s));
    s->cfg = *cfg;
    if (s->cfg.cutoff_horizon == 0u) s->cfg.cutoff_horizon = 1u;
    if (s->cfg.cutoff_horizon > Q4_MDP_EDF_MAX_HORIZON) {
        s->cfg.cutoff_horizon = Q4_MDP_EDF_MAX_HORIZON;
    }
    if (s->cfg.b_cur_init == 0u) s->cfg.b_cur_init = 1u;
    s->cfg.b_avg_init     = mdp_clampf(s->cfg.b_avg_init, 0.5f, 32.0f);
    s->cfg.b_avg_alpha    = mdp_clampf(s->cfg.b_avg_alpha, 0.01f, 1.0f);
    s->cfg.min_confidence = mdp_clampf(s->cfg.min_confidence, 0.0f, 1.0f);
    s->b_cur              = s->cfg.b_cur_init;
    s->b_avg              = s->cfg.b_avg_init;
    return 0;
}

void q4_edf_sched_reset(q4_edf_prefetch_sched_t *s) {
    if (!s) return;
    q4_edf_sched_cfg_t saved = s->cfg;
    (void)q4_edf_sched_init(s, &saved);
}

int64_t q4_edf_forward_distance(uint64_t cur_pass,
                                uint32_t cur_layer,
                                uint64_t target_pass,
                                uint32_t target_layer,
                                uint32_t num_layers) {
    if (num_layers == 0u) return -1;
    if (target_pass < cur_pass) {
        const uint64_t pd = cur_pass - target_pass;
        if (pd > (uint64_t)(INT64_MAX / (int64_t)num_layers) - 2u) return INT64_MIN / 2;
        return -((int64_t)pd * (int64_t)num_layers) + ((int64_t)target_layer - (int64_t)cur_layer);
    }
    const uint64_t pd = target_pass - cur_pass;
    if (pd > (uint64_t)(INT64_MAX / (int64_t)num_layers) - 2u) return INT64_MAX / 2;
    return ((int64_t)pd * (int64_t)num_layers) + ((int64_t)target_layer - (int64_t)cur_layer);
}

bool q4_edf_task_is_stale(const q4_edf_prefetch_task_t *task,
                          uint64_t cur_pass,
                          uint32_t cur_layer,
                          uint32_t num_layers) {
    if (!task || num_layers == 0u) return true;
    return q4_edf_forward_distance(cur_pass, cur_layer,
                                   task->pass_id, task->target_layer, num_layers) <= 0;
}

uint32_t q4_edf_capacity_for_dist(const q4_edf_prefetch_sched_t *s, uint32_t fwd_dist) {
    if (!s || fwd_dist == 0u) return 0u;
    const uint32_t base = (s->b_cur > 1u) ? s->b_cur : 1u;
    if (base >= Q4_MDP_EDF_MAX_QUEUE) return Q4_MDP_EDF_MAX_QUEUE;
    const uint32_t rem = Q4_MDP_EDF_MAX_QUEUE - base;
    const double extra_d = (double)s->b_avg * (double)(fwd_dist - 1u);
    uint32_t extra = 0u;
    if (isfinite(extra_d) && extra_d > 0.0) {
        if (extra_d >= (double)rem) return Q4_MDP_EDF_MAX_QUEUE;
        extra = (uint32_t)floor(extra_d);
    }
    return base + extra;
}

static uint32_t edf_purge_stale_internal(q4_edf_prefetch_sched_t *s) {
    uint32_t dst = 0u;
    uint32_t purged = 0u;
    const int64_t max_h = (int64_t)s->cfg.cutoff_horizon;
    for (uint32_t i = 0u; i < s->count; i++) {
        const int64_t fd = q4_edf_forward_distance(s->cur_pass_id, s->cur_layer,
                                                   s->items[i].pass_id,
                                                   s->items[i].target_layer,
                                                   s->cfg.num_layers);
        if (fd <= 0) {
            purged++;
            continue;
        }
        if (fd > max_h) {
            s->stats.rejected_horizon++;
            continue;
        }
        if (dst != i) s->items[dst] = s->items[i];
        dst++;
    }
    s->count = dst;
    s->stats.stale_aborted_zero_io += (uint64_t)purged;
    return purged;
}

uint32_t q4_edf_sched_advance_layer(q4_edf_prefetch_sched_t *s,
                                    uint64_t cur_pass,
                                    uint32_t cur_layer,
                                    uint32_t new_b_cur,
                                    float observed_layer_budget_opt) {
    if (!s) return 0u;
    s->cur_pass_id = cur_pass;
    s->cur_layer   = (cur_layer < s->cfg.num_layers) ? cur_layer : (s->cfg.num_layers - 1u);
    s->b_cur       = (new_b_cur > 0u) ? new_b_cur : 1u;
    if (isfinite(observed_layer_budget_opt) && observed_layer_budget_opt > 0.0f) {
        const float obs = mdp_clampf(observed_layer_budget_opt, 0.5f, 32.0f);
        const float a   = s->cfg.b_avg_alpha;
        s->b_avg        = a * obs + (1.0f - a) * s->b_avg;
    }
    return edf_purge_stale_internal(s);
}

void q4_edf_sched_set_horizon(q4_edf_prefetch_sched_t *s, uint32_t cutoff_horizon) {
    if (!s) return;
    if (cutoff_horizon == 0u) cutoff_horizon = 1u;
    if (cutoff_horizon > Q4_MDP_EDF_MAX_HORIZON) cutoff_horizon = Q4_MDP_EDF_MAX_HORIZON;
    s->cfg.cutoff_horizon = cutoff_horizon;
    (void)edf_purge_stale_internal(s);
}

/* Enforce Matroid capacity invariant across every deadline prefix d = 1..cutoff_horizon:
 * |{ t in queue : fwd_dist(t) <= d }| <= C(d). Whenever exceeded, evict the lowest-confidence
 * element within [1..d] (tie-break: farthest deadline, then newest seq_id).
 * Returns true if `track_seq` survived in the queue. */
static bool edf_enforce_matroid(q4_edf_prefetch_sched_t *s, uint64_t track_seq) {
    bool survived = true;
    for (uint32_t d = 1u; d <= s->cfg.cutoff_horizon; d++) {
        const uint32_t cap = q4_edf_capacity_for_dist(s, d);
        for (;;) {
            uint32_t cnt = 0u;
            uint32_t worst_idx = UINT32_MAX;
            float    worst_conf = 2.0f;
            int64_t  worst_dist = -1;
            uint64_t worst_seq  = 0ULL;

            for (uint32_t i = 0u; i < s->count; i++) {
                const int64_t fd = q4_edf_forward_distance(s->cur_pass_id, s->cur_layer,
                                                           s->items[i].pass_id,
                                                           s->items[i].target_layer,
                                                           s->cfg.num_layers);
                if (fd > 0 && fd <= (int64_t)d) {
                    cnt++;
                    const float c = s->items[i].confidence;
                    const uint64_t sq = s->items[i].seq_id;
                    if (worst_idx == UINT32_MAX || c < worst_conf ||
                        (c == worst_conf && (fd > worst_dist ||
                         (fd == worst_dist && sq > worst_seq)))) {
                        worst_idx  = i;
                        worst_conf = c;
                        worst_dist = fd;
                        worst_seq  = sq;
                    }
                }
            }
            if (cnt <= cap || worst_idx == UINT32_MAX) break;
            if (s->items[worst_idx].seq_id == track_seq) survived = false;
            s->items[worst_idx] = s->items[s->count - 1u];
            s->count--;
            s->stats.matroid_pruned++;
        }
    }
    return survived;
}

bool q4_edf_sched_submit(q4_edf_prefetch_sched_t *s,
                         uint64_t target_pass,
                         uint32_t target_layer,
                         uint16_t expert_id,
                         float confidence,
                         uint32_t est_bytes) {
    if (!s) return false;
    s->stats.submitted++;

    if (target_layer >= s->cfg.num_layers || expert_id >= s->cfg.experts_per_layer) {
        s->stats.rejected_horizon++;
        return false;
    }
    if (!isfinite(confidence) || confidence < s->cfg.min_confidence || confidence <= 0.0f) {
        s->stats.rejected_low_conf++;
        return false;
    }
    const float conf = mdp_clampf(confidence, 0.0f, 1.0f);

    const int64_t fd = q4_edf_forward_distance(s->cur_pass_id, s->cur_layer,
                                               target_pass, target_layer, s->cfg.num_layers);
    if (fd <= 0) {
        s->stats.rejected_stale++;
        return false;
    }
    if (fd > (int64_t)s->cfg.cutoff_horizon) {
        s->stats.rejected_horizon++;
        return false;
    }

    (void)edf_purge_stale_internal(s);

    /* Deduplicate existing (pass_id, target_layer, expert_id): upgrade confidence cleanly. */
    for (uint32_t i = 0u; i < s->count; i++) {
        if (s->items[i].pass_id == target_pass &&
            s->items[i].target_layer == target_layer &&
            s->items[i].expert_id == expert_id) {
            if (conf > s->items[i].confidence) {
                s->items[i].confidence = conf;
            }
            if (est_bytes > 0u) s->items[i].est_bytes = est_bytes;
            s->stats.dedup_upgraded++;
            return true;
        }
    }

    /* Defensive invariant guard: queue holds <= Q4_MDP_EDF_MAX_QUEUE resident tasks,
     * so items[Q4_MDP_EDF_MAX_QUEUE] provides an exact staging slot before Matroid pruning. */
    if (s->count > Q4_MDP_EDF_MAX_QUEUE) s->count = Q4_MDP_EDF_MAX_QUEUE;

    const uint64_t seq = ++s->next_seq;
    q4_edf_prefetch_task_t *dst = &s->items[s->count++];
    dst->pass_id      = target_pass;
    dst->seq_id       = seq;
    dst->target_layer = target_layer;
    dst->expert_id    = expert_id;
    dst->reserved     = 0u;
    dst->confidence   = conf;
    dst->est_bytes    = est_bytes;

    const bool kept = edf_enforce_matroid(s, seq);
    if (kept) s->stats.enqueued++;
    return kept;
}

bool q4_edf_sched_pop(q4_edf_prefetch_sched_t *s,
                      bool demand_active,
                      uint32_t pf_running,
                      q4_edf_prefetch_task_t *out_task) {
    if (!s || !out_task) return false;
    (void)edf_purge_stale_internal(s);
    if (s->count == 0u) return false;

    const uint32_t cap = demand_active ? s->cfg.pf_cap_under_demand : s->cfg.pf_cap_idle;
    if (pf_running >= cap) {
        if (demand_active) s->stats.throttled_demand++;
        return false;
    }

    /* Earliest Deadline First (minimum fwd_dist > 0), tie-break: highest confidence,
     * then lowest expert_id, then oldest seq_id. */
    uint32_t best_idx  = 0u;
    int64_t  best_dist = q4_edf_forward_distance(s->cur_pass_id, s->cur_layer,
                                                 s->items[0].pass_id,
                                                 s->items[0].target_layer,
                                                 s->cfg.num_layers);
    for (uint32_t i = 1u; i < s->count; i++) {
        const int64_t d = q4_edf_forward_distance(s->cur_pass_id, s->cur_layer,
                                                  s->items[i].pass_id,
                                                  s->items[i].target_layer,
                                                  s->cfg.num_layers);
        const q4_edf_prefetch_task_t *a = &s->items[i];
        const q4_edf_prefetch_task_t *b = &s->items[best_idx];
        bool better = false;
        if (d < best_dist) {
            better = true;
        } else if (d == best_dist) {
            if (a->confidence > b->confidence) {
                better = true;
            } else if (a->confidence == b->confidence) {
                if (a->expert_id < b->expert_id ||
                    (a->expert_id == b->expert_id && a->seq_id < b->seq_id)) {
                    better = true;
                }
            }
        }
        if (better) {
            best_idx  = i;
            best_dist = d;
        }
    }

    *out_task = s->items[best_idx];
    s->items[best_idx] = s->items[s->count - 1u];
    s->count--;
    s->stats.popped_edf++;
    return true;
}

/* =========================================================================
 * 3. ProMoE Closed-Loop GoodPred(Delta) Prefetch Auto-Tuner
 * ========================================================================= */

void q4_goodpred_cfg_default(q4_goodpred_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_horizon           = 2u;
    cfg->hard_max_cold         = 8u;
    cfg->init_max_cold         = 4u;
    cfg->min_samples           = 16u;
    cfg->pause_cooldown_layers = 160u;
    cfg->ewma_decay            = 0.94f;
    cfg->pause_thresh          = 0.12f;
    cfg->ontime_low_thresh     = 0.65f;
    cfg->ontime_high_thresh    = 0.85f;
    cfg->ramp_gp_thresh        = 0.40f;
    cfg->switch_hysteresis     = 0.05f;
}

int q4_goodpred_init(q4_goodpred_ctrl_t *gp, const q4_goodpred_cfg_t *cfg) {
    if (!gp || !cfg) return -1;
    memset(gp, 0, sizeof(*gp));
    gp->cfg = *cfg;
    if (gp->cfg.max_horizon == 0u) gp->cfg.max_horizon = 1u;
    if (gp->cfg.max_horizon > Q4_MDP_GP_MAX_HORIZON) {
        gp->cfg.max_horizon = Q4_MDP_GP_MAX_HORIZON;
    }
    if (gp->cfg.hard_max_cold == 0u) gp->cfg.hard_max_cold = 1u;
    if (gp->cfg.init_max_cold == 0u) gp->cfg.init_max_cold = 1u;
    if (gp->cfg.init_max_cold > gp->cfg.hard_max_cold) {
        gp->cfg.init_max_cold = gp->cfg.hard_max_cold;
    }
    if (gp->cfg.min_samples == 0u) gp->cfg.min_samples = 1u;
    if (gp->cfg.pause_cooldown_layers == 0u) gp->cfg.pause_cooldown_layers = 1u;
    gp->cfg.ewma_decay         = mdp_clampf(gp->cfg.ewma_decay, 0.50f, 0.999f);
    gp->cfg.pause_thresh       = mdp_clampf(gp->cfg.pause_thresh, 0.0f, 0.95f);
    gp->cfg.ontime_low_thresh  = mdp_clampf(gp->cfg.ontime_low_thresh, 0.05f, 0.99f);
    gp->cfg.ontime_high_thresh = mdp_clampf(gp->cfg.ontime_high_thresh,
                                            gp->cfg.ontime_low_thresh, 1.0f);
    gp->cfg.ramp_gp_thresh     = mdp_clampf(gp->cfg.ramp_gp_thresh, 0.05f, 1.0f);
    gp->cfg.switch_hysteresis  = mdp_clampf(gp->cfg.switch_hysteresis, 0.0f, 0.5f);
    gp->cur_horizon            = 1u;
    gp->cur_max_cold           = gp->cfg.init_max_cold;
    return 0;
}

void q4_goodpred_reset(q4_goodpred_ctrl_t *gp) {
    if (!gp) return;
    q4_goodpred_cfg_t saved = gp->cfg;
    (void)q4_goodpred_init(gp, &saved);
}

void q4_goodpred_observe(q4_goodpred_ctrl_t *gp,
                         uint32_t horizon_delta,
                         uint32_t n_issued,
                         uint32_t n_useful,
                         uint32_t n_ontime) {
    if (!gp || horizon_delta == 0u || horizon_delta > gp->cfg.max_horizon || n_issued == 0u) {
        return;
    }
    if (n_useful > n_issued) n_useful = n_issued;
    if (n_ontime > n_useful) n_ontime = n_useful;

    q4_goodpred_horizon_state_t *hs = &gp->h[horizon_delta - 1u];
    const float d = gp->cfg.ewma_decay;
    hs->ewma_issued  = hs->ewma_issued * d + (float)n_issued;
    hs->ewma_useful  = hs->ewma_useful * d + (float)n_useful;
    hs->ewma_ontime  = hs->ewma_ontime * d + (float)n_ontime;
    hs->total_issued += (uint64_t)n_issued;
    hs->total_useful += (uint64_t)n_useful;
    hs->total_ontime += (uint64_t)n_ontime;
    hs->total_late   += (uint64_t)(n_useful - n_ontime);
}

float q4_goodpred_score_for_horizon(const q4_goodpred_ctrl_t *gp,
                                    uint32_t horizon_delta,
                                    float *out_acc,
                                    float *out_ontime) {
    if (out_acc)    *out_acc    = 0.0f;
    if (out_ontime) *out_ontime = 0.0f;
    if (!gp || horizon_delta == 0u || horizon_delta > gp->cfg.max_horizon) return 0.0f;

    const q4_goodpred_horizon_state_t *hs = &gp->h[horizon_delta - 1u];
    if (hs->ewma_issued <= 1e-6f) return 0.0f;

    const float acc    = mdp_clampf(hs->ewma_useful / hs->ewma_issued, 0.0f, 1.0f);
    const float ontime = (hs->ewma_useful > 1e-6f)
                       ? mdp_clampf(hs->ewma_ontime / hs->ewma_useful, 0.0f, 1.0f)
                       : 0.0f;
    if (out_acc)    *out_acc    = acc;
    if (out_ontime) *out_ontime = ontime;
    return acc * ontime;
}

void q4_goodpred_step(q4_goodpred_ctrl_t *gp, q4_goodpred_decision_t *out) {
    if (!gp || !out) return;
    memset(out, 0, sizeof(*out));

    /* Cooldown timer when paused -> periodic re-probe prevents permanent lock-out.
     * Upon waking, reset EWMAs and establish a fresh min_samples observation grace
     * window so stale zero-hit history does not re-pause before a single probe completes. */
    if (gp->paused) {
        if (gp->pause_rem_layers > 0u) gp->pause_rem_layers--;
        if (gp->pause_rem_layers == 0u) {
            gp->paused       = false;
            gp->cur_horizon  = 1u;
            gp->cur_max_cold = (gp->cfg.init_max_cold > 2u) ? 2u : gp->cfg.init_max_cold;
            uint64_t obs_now = 0ULL;
            for (uint32_t i = 0u; i < gp->cfg.max_horizon; i++) {
                gp->h[i].ewma_issued = 0.0f;
                gp->h[i].ewma_useful = 0.0f;
                gp->h[i].ewma_ontime = 0.0f;
                obs_now += gp->h[i].total_issued;
            }
            gp->reprobe_obs_floor = obs_now;
            gp->stat_reprobes++;
            out->prefetch_enabled   = true;
            out->best_horizon       = gp->cur_horizon;
            out->max_cold_per_layer = gp->cur_max_cold;
            return;
        }
        out->prefetch_enabled   = false;
        out->best_horizon       = gp->cur_horizon;
        out->max_cold_per_layer = 0u;
        return;
    }

    uint64_t total_obs = 0ULL;
    float scores[Q4_MDP_GP_MAX_HORIZON] = { 0.0f, 0.0f, 0.0f };
    float accs[Q4_MDP_GP_MAX_HORIZON]   = { 0.0f, 0.0f, 0.0f };
    float onts[Q4_MDP_GP_MAX_HORIZON]   = { 0.0f, 0.0f, 0.0f };

    uint32_t best_h = gp->cur_horizon;
    if (best_h == 0u || best_h > gp->cfg.max_horizon) best_h = 1u;
    float best_gp = 0.0f;

    for (uint32_t d = 1u; d <= gp->cfg.max_horizon; d++) {
        total_obs += gp->h[d - 1u].total_issued;
        scores[d - 1u] = q4_goodpred_score_for_horizon(gp, d, &accs[d - 1u], &onts[d - 1u]);
    }

    const uint64_t active_obs = (total_obs >= gp->reprobe_obs_floor)
                              ? (total_obs - gp->reprobe_obs_floor) : 0ULL;

    const float cur_gp = scores[best_h - 1u];
    best_gp = cur_gp;
    for (uint32_t d = 1u; d <= gp->cfg.max_horizon; d++) {
        if (d == best_h) continue;
        if (gp->h[d - 1u].total_issued < gp->cfg.min_samples / 2u) continue;
        if (scores[d - 1u] > best_gp + gp->cfg.switch_hysteresis) {
            best_gp = scores[d - 1u];
            best_h  = d;
        }
    }

    if (active_obs >= (uint64_t)gp->cfg.min_samples) {
        /* 1. Auto-pause if best achievable GoodPred falls below pause_thresh. */
        float max_any_gp = 0.0f;
        for (uint32_t d = 1u; d <= gp->cfg.max_horizon; d++) {
            if (scores[d - 1u] > max_any_gp) max_any_gp = scores[d - 1u];
        }
        if (max_any_gp < gp->cfg.pause_thresh) {
            gp->paused           = true;
            gp->pause_rem_layers = gp->cfg.pause_cooldown_layers;
            gp->stat_pauses++;
            out->prefetch_enabled   = false;
            out->best_horizon       = gp->cur_horizon;
            out->max_cold_per_layer = 0u;
            out->accuracy           = accs[best_h - 1u];
            out->ontime_rate        = onts[best_h - 1u];
            out->goodpred_score     = max_any_gp;
            return;
        }

        /* 2. Late-arrival mitigation: promote horizon if next horizon is competitive,
         *    otherwise throttle max_cold_per_layer down by 1. */
        const float cur_ont = onts[best_h - 1u];
        if (cur_ont < gp->cfg.ontime_low_thresh && gp->h[best_h - 1u].total_useful >= 4ULL) {
            if (best_h < gp->cfg.max_horizon &&
                (gp->h[best_h].total_issued < gp->cfg.min_samples / 2u ||
                 scores[best_h] >= 0.85f * scores[best_h - 1u])) {
                best_h = best_h + 1u;
            } else if (gp->cur_max_cold > 1u) {
                gp->cur_max_cold--;
                gp->stat_throttles++;
            }
        } else if (cur_ont >= gp->cfg.ontime_high_thresh &&
                   scores[best_h - 1u] >= gp->cfg.ramp_gp_thresh &&
                   gp->cur_max_cold < gp->cfg.hard_max_cold) {
            gp->cur_max_cold++;
            gp->stat_ramps++;
        }
    }

    if (best_h != gp->cur_horizon) {
        gp->cur_horizon = best_h;
        gp->stat_horizon_switches++;
    }

    out->prefetch_enabled   = true;
    out->best_horizon       = gp->cur_horizon;
    out->max_cold_per_layer = gp->cur_max_cold;
    out->accuracy           = accs[gp->cur_horizon - 1u];
    out->ontime_rate        = onts[gp->cur_horizon - 1u];
    out->goodpred_score     = scores[gp->cur_horizon - 1u];
}

/* =========================================================================
 * 4. SGLang#61586 Greedy Co-Activation Cluster Prior Seeder
 * ========================================================================= */

void q4_coact_layer_init(q4_coact_layer_t *cl, uint32_t num_experts) {
    if (!cl) return;
    memset(cl, 0, sizeof(*cl));
    cl->num_experts = (num_experts > 0u && num_experts <= Q4_MDP_MAX_EXPERTS)
                    ? num_experts : Q4_MDP_MAX_EXPERTS;
}

static void coact_add_directed_edge(q4_coact_layer_t *cl, uint32_t src, uint32_t dst, float w) {
    uint8_t cnt = cl->nbr_cnt[src];
    for (uint8_t i = 0u; i < cnt; i++) {
        if ((uint32_t)cl->nbr_id[src][i] == dst) {
            cl->nbr_w[src][i] += w;
            return;
        }
    }
    if (cnt < Q4_MDP_COACT_MAX_NBRS) {
        cl->nbr_id[src][cnt] = (uint8_t)dst;
        cl->nbr_w[src][cnt]  = w;
        cl->nbr_cnt[src]     = (uint8_t)(cnt + 1u);
        return;
    }
    /* Bounded Space-Saving replacement: replace weakest neighbor if strictly weaker. */
    uint8_t min_i = 0u;
    float min_w   = cl->nbr_w[src][0];
    for (uint8_t i = 1u; i < Q4_MDP_COACT_MAX_NBRS; i++) {
        if (cl->nbr_w[src][i] < min_w) {
            min_w = cl->nbr_w[src][i];
            min_i = i;
        }
    }
    if (w > min_w) {
        cl->nbr_id[src][min_i] = (uint8_t)dst;
        cl->nbr_w[src][min_i]  = w;
    }
}

void q4_coact_layer_observe_topk(q4_coact_layer_t *cl,
                                 const uint16_t *eids,
                                 uint32_t n_eids,
                                 float route_weight,
                                 float decay_opt) {
    if (!cl || !eids || n_eids == 0u) return;
    const float rw = mdp_sanitize_nonneg(route_weight);
    if (rw <= 0.0f) return;

    const uint32_t ne = (cl->num_experts > Q4_MDP_MAX_EXPERTS)
                      ? Q4_MDP_MAX_EXPERTS : cl->num_experts;
    if (ne == 0u) return;
    if (isfinite(decay_opt) && decay_opt > 0.0f && decay_opt < 1.0f) {
        for (uint32_t e = 0u; e < ne; e++) {
            cl->freq[e] *= decay_opt;
            uint8_t c = cl->nbr_cnt[e];
            if (c > Q4_MDP_COACT_MAX_NBRS) c = Q4_MDP_COACT_MAX_NBRS;
            for (uint8_t j = 0u; j < c; j++) cl->nbr_w[e][j] *= decay_opt;
        }
    }

    /* Deduplicate valid eids in [0..ne-1] (capped to Q4_MDP_TOP_K*2 = 16 for O(k^2) bound). */
    uint16_t uniq[16];
    uint32_t nu = 0u;
    for (uint32_t i = 0u; i < n_eids && nu < 16u; i++) {
        const uint16_t e = eids[i];
        if ((uint32_t)e >= ne) continue;
        bool seen = false;
        for (uint32_t j = 0u; j < nu; j++) {
            if (uniq[j] == e) { seen = true; break; }
        }
        if (!seen) uniq[nu++] = e;
    }

    for (uint32_t i = 0u; i < nu; i++) {
        cl->freq[uniq[i]] += rw;
    }
    for (uint32_t i = 0u; i < nu; i++) {
        for (uint32_t j = i + 1u; j < nu; j++) {
            coact_add_directed_edge(cl, uniq[i], uniq[j], rw);
            coact_add_directed_edge(cl, uniq[j], uniq[i], rw);
        }
    }
    cl->total_routes++;
}

uint32_t q4_coact_greedy_cluster_seed_sparse(const q4_coact_layer_t *cl,
                                             uint32_t seed_cap,
                                             float lambda_coact,
                                             bool fill_zero_tail,
                                             uint16_t *out_seed,
                                             float *out_scores_opt) {
    if (!cl || !out_seed || seed_cap == 0u || cl->num_experts == 0u) return 0u;
    const uint32_t ne = (cl->num_experts > Q4_MDP_MAX_EXPERTS)
                      ? Q4_MDP_MAX_EXPERTS : cl->num_experts;
    const uint32_t cap = (seed_cap > ne) ? ne : seed_cap;
    const float lam    = mdp_sanitize_nonneg(lambda_coact);

    float   gain[Q4_MDP_MAX_EXPERTS];
    uint8_t picked[Q4_MDP_MAX_EXPERTS];
    memset(picked, 0, sizeof(picked));
    for (uint32_t e = 0u; e < ne; e++) {
        gain[e] = mdp_sanitize_nonneg(cl->freq[e]);
    }

    uint32_t n_out = 0u;
    for (uint32_t t = 0u; t < cap; t++) {
        uint32_t best_e = UINT32_MAX;
        float    best_g = -1.0f;
        for (uint32_t e = 0u; e < ne; e++) {
            if (picked[e]) continue;
            if (gain[e] > best_g) {
                best_g = gain[e];
                best_e = e;
            }
        }
        if (best_e == UINT32_MAX || (!fill_zero_tail && best_g <= 0.0f)) break;

        picked[best_e] = 1u;
        out_seed[n_out] = (uint16_t)best_e;
        if (out_scores_opt) out_scores_opt[n_out] = best_g;
        n_out++;

        if (lam > 0.0f) {
            uint8_t nc = cl->nbr_cnt[best_e];
            if (nc > Q4_MDP_COACT_MAX_NBRS) nc = Q4_MDP_COACT_MAX_NBRS;
            for (uint8_t j = 0u; j < nc; j++) {
                const uint32_t nb = (uint32_t)cl->nbr_id[best_e][j];
                if (nb < ne && !picked[nb]) {
                    gain[nb] += lam * mdp_sanitize_nonneg(cl->nbr_w[best_e][j]);
                }
            }
        }
    }
    return n_out;
}

uint32_t q4_coact_greedy_cluster_seed_dense(uint32_t num_experts,
                                            const float *freq,
                                            const float *coact_mat,
                                            uint32_t seed_cap,
                                            float lambda_coact,
                                            bool fill_zero_tail,
                                            uint16_t *out_seed,
                                            float *out_scores_opt) {
    if (!freq || !out_seed || seed_cap == 0u ||
        num_experts == 0u || num_experts > Q4_MDP_MAX_EXPERTS) {
        return 0u;
    }
    const uint32_t ne  = num_experts;
    const uint32_t cap = (seed_cap > ne) ? ne : seed_cap;
    const float    lam = mdp_sanitize_nonneg(lambda_coact);

    float   gain[Q4_MDP_MAX_EXPERTS];
    uint8_t picked[Q4_MDP_MAX_EXPERTS];
    memset(picked, 0, sizeof(picked));
    for (uint32_t e = 0u; e < ne; e++) {
        gain[e] = mdp_sanitize_nonneg(freq[e]);
    }

    uint32_t n_out = 0u;
    for (uint32_t t = 0u; t < cap; t++) {
        uint32_t best_e = UINT32_MAX;
        float    best_g = -1.0f;
        for (uint32_t e = 0u; e < ne; e++) {
            if (picked[e]) continue;
            if (gain[e] > best_g) {
                best_g = gain[e];
                best_e = e;
            }
        }
        if (best_e == UINT32_MAX || (!fill_zero_tail && best_g <= 0.0f)) break;

        picked[best_e]  = 1u;
        out_seed[n_out] = (uint16_t)best_e;
        if (out_scores_opt) out_scores_opt[n_out] = best_g;
        n_out++;

        if (coact_mat && lam > 0.0f) {
            const float *row = coact_mat + (size_t)best_e * (size_t)ne;
            for (uint32_t v = 0u; v < ne; v++) {
                if (!picked[v]) {
                    gain[v] += lam * mdp_sanitize_nonneg(row[v]);
                }
            }
        }
    }
    return n_out;
}

/* =========================================================================
 * 5. sSAM Bounded-NLL Adaptive Copy-Ahead Width Gate & QSA Page-Pin Bridge
 * ========================================================================= */

void q4_ssam_nll_cfg_default(q4_ssam_nll_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->min_match_len       = 4u;
    cfg->cold_fallback_len   = 8u;
    cfg->max_k_16gb          = 16u;
    cfg->max_k_8gb           = 6u;
    cfg->max_k_8gb_hot       = 10u;
    cfg->hot_hit_pct         = 90.0f;
    cfg->nll_ewma_alpha      = 0.60f;
    cfg->nll_hi_reject       = 0.70f;
    cfg->nll_gamma           = 1.20f;
    cfg->zero_accept_backoff = 3u;
    cfg->qsa_page_tokens     = 64u;
    cfg->qsa_min_pin_match   = 4u;
    cfg->qsa_pin_lookahead   = 16u;
}

int q4_ssam_nll_init(q4_ssam_nll_ctrl_t *c, const q4_ssam_nll_cfg_t *cfg) {
    if (!c || !cfg) return -1;
    memset(c, 0, sizeof(*c));
    c->cfg = *cfg;
    if (c->cfg.min_match_len == 0u)     c->cfg.min_match_len     = 1u;
    if (c->cfg.cold_fallback_len < c->cfg.min_match_len) {
        c->cfg.cold_fallback_len = c->cfg.min_match_len;
    }
    if (c->cfg.max_k_16gb == 0u)        c->cfg.max_k_16gb        = 8u;
    if (c->cfg.max_k_8gb == 0u)         c->cfg.max_k_8gb         = 4u;
    if (c->cfg.max_k_8gb_hot < c->cfg.max_k_8gb) {
        c->cfg.max_k_8gb_hot = c->cfg.max_k_8gb;
    }
    c->cfg.hot_hit_pct    = mdp_clampf(c->cfg.hot_hit_pct, 50.0f, 100.0f);
    c->cfg.nll_ewma_alpha = mdp_clampf(c->cfg.nll_ewma_alpha, 0.05f, 1.0f);
    c->cfg.nll_hi_reject  = mdp_clampf(c->cfg.nll_hi_reject, 0.05f, 10.0f);
    c->cfg.nll_gamma      = mdp_clampf(c->cfg.nll_gamma, 0.0f, 5.0f);
    if (c->cfg.qsa_page_tokens == 0u)   c->cfg.qsa_page_tokens   = 64u;
    if (c->cfg.qsa_min_pin_match == 0u) c->cfg.qsa_min_pin_match = 4u;
    return 0;
}

void q4_ssam_nll_reset(q4_ssam_nll_ctrl_t *c) {
    if (!c) return;
    q4_ssam_nll_cfg_t saved = c->cfg;
    (void)q4_ssam_nll_init(c, &saved);
}

float q4_ssam_nll_from_prob(float target_prob) {
    if (!isfinite(target_prob) || target_prob <= 1.0e-7f) return 16.118095f; /* -ln(1e-7) */
    if (target_prob >= 1.0f) return 0.0f;
    return -logf(target_prob);
}

float q4_ssam_nll_from_top2_margin(float top1_minus_top2) {
    if (!isfinite(top1_minus_top2)) return 16.118095f;
    const float m = mdp_clampf(top1_minus_top2, 0.0f, 30.0f);
    /* Two-class lower bound on NLL: ln(1 + exp(-m)) >= 0 (exact upper bound on p1). */
    return log1pf(expf(-m));
}

void q4_ssam_nll_observe_nll(q4_ssam_nll_ctrl_t *c, float nll_nats) {
    if (!c) return;
    const float v = mdp_clampf(nll_nats, 0.0f, 16.118095f);
    if (!c->has_nll) {
        c->nll_ewma = v;
        c->has_nll  = true;
    } else {
        const float a = c->cfg.nll_ewma_alpha;
        c->nll_ewma   = a * v + (1.0f - a) * c->nll_ewma;
    }
}

void q4_ssam_nll_observe_prob(q4_ssam_nll_ctrl_t *c, float target_prob) {
    q4_ssam_nll_observe_nll(c, q4_ssam_nll_from_prob(target_prob));
}

void q4_ssam_nll_observe_sam_outcome(q4_ssam_nll_ctrl_t *c,
                                     uint32_t proposed_width,
                                     uint32_t accepted_tokens) {
    if (!c || proposed_width == 0u) return;
    if (accepted_tokens == 0u) {
        c->consec_zero_accept++;
        if (c->consec_zero_accept >= 2u && c->cfg.zero_accept_backoff > 0u) {
            c->backoff_rem = c->cfg.zero_accept_backoff;
        }
    } else {
        c->consec_zero_accept = 0u;
        c->backoff_rem        = 0u;
    }
}

void q4_ssam_nll_plan(q4_ssam_nll_ctrl_t *c,
                      uint32_t match_len,
                      uint32_t avail_continuation,
                      uint32_t hard_max_k,
                      bool is_8gb_spill,
                      float cache_hit_pct,
                      q4_ssam_nll_plan_t *out) {
    if (!c || !out) return;
    memset(out, 0, sizeof(*out));
    out->nll_ewma = c->nll_ewma;

    if (avail_continuation == 0u || hard_max_k == 0u) {
        out->reject_reason = 4u;
        return;
    }

    if (c->backoff_rem > 0u) {
        c->backoff_rem--;
        c->stat_rejected_backoff++;
        out->reject_reason = 3u;
        return;
    }

    /* Before any target NLL observation, fall back strictly to conservative length gate. */
    if (!c->has_nll) {
        if (match_len < c->cfg.cold_fallback_len) {
            c->stat_rejected_len++;
            out->reject_reason = 1u;
            return;
        }
    } else {
        if (match_len < c->cfg.min_match_len) {
            c->stat_rejected_len++;
            out->reject_reason = 1u;
            return;
        }
        if (c->nll_ewma > c->cfg.nll_hi_reject) {
            c->stat_rejected_nll++;
            out->reject_reason = 2u;
            return;
        }
    }

    uint32_t regime_cap = c->cfg.max_k_16gb;
    if (is_8gb_spill) {
        const bool hot = isfinite(cache_hit_pct) && (cache_hit_pct >= c->cfg.hot_hit_pct);
        regime_cap = hot ? c->cfg.max_k_8gb_hot : c->cfg.max_k_8gb;
    }
    if (regime_cap > hard_max_k) regime_cap = hard_max_k;
    if (regime_cap > avail_continuation) regime_cap = avail_continuation;

    if (regime_cap == 0u) {
        c->stat_rejected_nll++;
        out->reject_reason = 2u;
        return;
    }

    double scale = 1.0;
    if (c->has_nll) {
        scale = exp(-(double)c->cfg.nll_gamma * (double)c->nll_ewma);
    }
    const double raw_d = (double)match_len * scale;
    uint32_t width = 0u;
    if (isfinite(raw_d) && raw_d >= 1.0) {
        if (raw_d >= (double)regime_cap) {
            width = regime_cap;
        } else {
            width = (uint32_t)floor(raw_d);
        }
    }

    if (width == 0u) {
        c->stat_rejected_nll++;
        out->reject_reason = 2u;
        return;
    }

    c->stat_admitted++;
    out->bypass_neural_draft = true;
    out->copy_width          = width;
    out->reject_reason       = 0u;
}

uint32_t q4_ssam_compute_qsa_pin_pages(q4_ssam_nll_ctrl_t *c,
                                       uint32_t match_len,
                                       uint32_t match_endpos,
                                       uint32_t ctx_len,
                                       uint32_t local_window_tokens,
                                       q4_ssam_qsa_pin_t *out_pin) {
    if (!out_pin) return 0u;
    memset(out_pin, 0, sizeof(*out_pin));
    if (!c || match_len < c->cfg.qsa_min_pin_match) return 0u;
    if (ctx_len <= local_window_tokens) return 0u;

    const uint32_t cold_boundary = ctx_len - local_window_tokens;
    if (match_endpos >= cold_boundary) return 0u; /* Already inside local hot QSA window! */

    const uint32_t pg_tok = c->cfg.qsa_page_tokens;
    const uint32_t p0 = match_endpos / pg_tok;
    out_pin->page_ids[0] = p0;
    out_pin->n_pages     = 1u;

    const uint32_t look = (match_endpos <= UINT32_MAX - c->cfg.qsa_pin_lookahead)
                        ? (match_endpos + c->cfg.qsa_pin_lookahead) : match_endpos;
    if (look < cold_boundary) {
        const uint32_t p1 = look / pg_tok;
        if (p1 != p0) {
            out_pin->page_ids[1] = p1;
            out_pin->n_pages     = 2u;
        }
    }

    c->stat_qsa_pins_emitted += (uint64_t)out_pin->n_pages;
    return out_pin->n_pages;
}

/* =========================================================================
 * 6. 8 GB Minimum Viable T1_exp Floor vs Auto-n_ctx Crossover Guard
 *    (ollama#21038 + #20883 Policy #1)
 * ========================================================================= */

static uint32_t mdp_classify_ram_tier_gb(uint32_t ram_budget_mb,
                                         uint64_t effective_budget_bytes,
                                         double sys_mem_total_mb) {
    if (ram_budget_mb > 0u) {
        if (ram_budget_mb <= Q4_MDP_LOW_RAM_8GB_MB)  return 8u;
        if (ram_budget_mb <= Q4_MDP_LOW_RAM_12GB_MB) return 12u;
        return 16u;
    }
    if (effective_budget_bytes > 0ULL) {
        const uint64_t eff_mb = effective_budget_bytes >> 20;
        if (eff_mb <= (uint64_t)Q4_MDP_LOW_RAM_8GB_MB)  return 8u;
        if (eff_mb <= (uint64_t)Q4_MDP_LOW_RAM_12GB_MB) return 12u;
    }
    if (isfinite(sys_mem_total_mb) && sys_mem_total_mb > 0.0) {
        if (sys_mem_total_mb < 9216.0)  return 8u;
        if (sys_mem_total_mb < 13312.0) return 12u;
    }
    return 16u;
}

void q4_t1_exp_floor_cfg_default(q4_t1_exp_floor_cfg_t *cfg,
                                 uint32_t num_layers,
                                 uint32_t experts_per_layer,
                                 uint32_t avg_expert_stride_bytes) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->num_layers                 = (num_layers > 0u) ? num_layers : Q4_MDP_MAX_LAYERS;
    cfg->experts_per_layer          = (experts_per_layer > 0u) ? experts_per_layer : Q4_MDP_MAX_EXPERTS;
    cfg->avg_expert_stride_bytes    = (avg_expert_stride_bytes > 0u) ? avg_expert_stride_bytes : (1024u * 1024u);
    cfg->min_experts_per_layer_8gb  = Q4_MDP_MIN_EXP_PER_LAYER_8GB;
    cfg->min_experts_per_layer_12gb = Q4_MDP_MIN_EXP_PER_LAYER_12GB;
    cfg->min_t1_bytes_override      = 0ULL;
    cfg->max_t1_pool_pct            = 75u;
    cfg->min_n_ctx_8gb              = 2048u;
    cfg->min_n_ctx_12gb             = 4096u;
    cfg->kv_page_tokens             = 64u;
}

int q4_t1_exp_floor_plan(const q4_t1_exp_floor_cfg_t *cfg,
                         uint32_t ram_budget_mb,
                         uint64_t effective_budget_bytes,
                         double sys_mem_total_mb,
                         uint64_t available_pool_bytes,
                         uint32_t requested_n_ctx,
                         uint32_t kv_bytes_per_tok,
                         bool explicit_n_ctx_override,
                         q4_t1_exp_floor_plan_t *out) {
    if (!cfg || !out) return -1;
    memset(out, 0, sizeof(*out));

    const uint32_t tier = mdp_classify_ram_tier_gb(ram_budget_mb,
                                                   effective_budget_bytes,
                                                   sys_mem_total_mb);
    const uint32_t stride = (cfg->avg_expert_stride_bytes > 0u)
                          ? cfg->avg_expert_stride_bytes : 4096u;
    const uint64_t req_kv_bytes = (uint64_t)requested_n_ctx * (uint64_t)kv_bytes_per_tok;
    const uint64_t t1_if_full_kv = (available_pool_bytes > req_kv_bytes)
                                 ? (available_pool_bytes - req_kv_bytes) : 0ULL;

    out->ram_tier_gb     = tier;
    out->requested_n_ctx = requested_n_ctx;
    out->effective_n_ctx = requested_n_ctx;

    uint32_t min_epl = (tier == 8u) ? cfg->min_experts_per_layer_8gb : cfg->min_experts_per_layer_12gb;
    if (cfg->experts_per_layer > 0u && min_epl > cfg->experts_per_layer) {
        min_epl = cfg->experts_per_layer;
    }

    uint64_t raw_floor_b = 0ULL;
    if (cfg->min_t1_bytes_override > 0ULL) {
        raw_floor_b = cfg->min_t1_bytes_override;
    } else {
        const uint64_t total_min_slots = (uint64_t)cfg->num_layers * (uint64_t)min_epl;
        if (stride > 0u && total_min_slots <= UINT64_MAX / (uint64_t)stride) {
            raw_floor_b = total_min_slots * (uint64_t)stride;
        } else {
            raw_floor_b = available_pool_bytes;
        }
    }

    uint32_t max_pct = (cfg->max_t1_pool_pct > 0u && cfg->max_t1_pool_pct <= 90u)
                     ? cfg->max_t1_pool_pct : 75u;
    const uint64_t pool_cap_b = (available_pool_bytes / 100ULL) * (uint64_t)max_pct +
                                ((available_pool_bytes % 100ULL) * (uint64_t)max_pct) / 100ULL;
    if (raw_floor_b > pool_cap_b) raw_floor_b = pool_cap_b;

    out->required_t1_floor_bytes = (tier < 16u) ? raw_floor_b : 0ULL;

    /* Zero mutation on 16 GB flagship OR explicit user --n-ctx override! */
    if (tier >= 16u || explicit_n_ctx_override || kv_bytes_per_tok == 0u || requested_n_ctx == 0u) {
        const uint64_t slots64    = t1_if_full_kv / (uint64_t)stride;
        out->protected_t1_bytes   = t1_if_full_kv;
        out->protected_t1_slots   = (slots64 > UINT32_MAX) ? UINT32_MAX : (uint32_t)slots64;
        out->kv_bytes_trimmed     = 0ULL;
        out->guard_triggered      = false;
        out->thrash_cliff_avoided = false;
        return 0;
    }

    uint32_t min_ctx = (tier == 8u) ? cfg->min_n_ctx_8gb : cfg->min_n_ctx_12gb;
    if (min_ctx > requested_n_ctx) min_ctx = requested_n_ctx;
    const uint64_t min_kv_bytes = (uint64_t)min_ctx * (uint64_t)kv_bytes_per_tok;
    const uint64_t max_t1_with_min_kv = (available_pool_bytes > min_kv_bytes)
                                      ? (available_pool_bytes - min_kv_bytes) : 0ULL;
    const uint64_t target_t1_floor = (raw_floor_b < max_t1_with_min_kv)
                                   ? raw_floor_b : max_t1_with_min_kv;
    out->required_t1_floor_bytes = target_t1_floor;

    if (t1_if_full_kv >= target_t1_floor) {
        const uint64_t slots64    = t1_if_full_kv / (uint64_t)stride;
        out->protected_t1_bytes   = t1_if_full_kv;
        out->protected_t1_slots   = (slots64 > UINT32_MAX) ? UINT32_MAX : (uint32_t)slots64;
        out->kv_bytes_trimmed     = 0ULL;
        out->guard_triggered      = false;
        out->thrash_cliff_avoided = false;
        return 0;
    }

    /* Crossover guard fires: clamp auto-n_ctx so T1_exp stays >= target_t1_floor. */
    const uint64_t max_kv_b = (available_pool_bytes > target_t1_floor)
                            ? (available_pool_bytes - target_t1_floor) : 0ULL;
    uint64_t safe_ctx64 = max_kv_b / (uint64_t)kv_bytes_per_tok;
    if (safe_ctx64 > (uint64_t)requested_n_ctx) safe_ctx64 = (uint64_t)requested_n_ctx;
    uint32_t safe_ctx = (uint32_t)safe_ctx64;

    const uint32_t page = (cfg->kv_page_tokens > 0u) ? cfg->kv_page_tokens : 64u;
    if (page > 1u && safe_ctx >= page) {
        safe_ctx = (safe_ctx / page) * page;
    }
    if (safe_ctx < min_ctx) safe_ctx = min_ctx;
    if (safe_ctx > requested_n_ctx) safe_ctx = requested_n_ctx;

    const uint64_t eff_kv_bytes = (uint64_t)safe_ctx * (uint64_t)kv_bytes_per_tok;
    const uint64_t prot_t1_b    = (available_pool_bytes > eff_kv_bytes)
                                ? (available_pool_bytes - eff_kv_bytes) : 0ULL;

    const uint64_t slots64    = prot_t1_b / (uint64_t)stride;
    out->effective_n_ctx      = safe_ctx;
    out->protected_t1_bytes   = prot_t1_b;
    out->protected_t1_slots   = (slots64 > UINT32_MAX) ? UINT32_MAX : (uint32_t)slots64;
    out->kv_bytes_trimmed     = (req_kv_bytes > eff_kv_bytes) ? (req_kv_bytes - eff_kv_bytes) : 0ULL;
    out->guard_triggered      = (safe_ctx < requested_n_ctx);
    out->thrash_cliff_avoided = out->guard_triggered;
    return 0;
}
