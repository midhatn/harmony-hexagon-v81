/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_evict_tree.c - Clean-Room EVICT / CaDDTree Unimodal Per-Step Utility,
 *                   Calibrated Astra-Tree (tau_rank + beta0/deep + full-vocab
 *                   rest_mass), EcoSpec Residency Cost (12.6 us vs 223 us),
 *                   & K=12..16 Suffix/SAM/CodePLD Tail Stitching
 *
 * Zero external dependencies, strict ISO C11, zero heap allocations,
 * zero static mutable scratch buffers (100% multi-session reentrant).
 */
#include "q4_evict_tree.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Verbatim SM8850 Qwen4-35B-A3B unique routed experts/layer u(K) (K=0..16),
 * aligned bit-for-bit with dsp/q4_spec_wave.c:k_sm8850_unique_experts[]. */
static const float k_evict_sm8850_u[Q4_EVICT_MAX_K + 1u] = {
    0.0f,  /* K=0 */
    8.0f,  /* K=1 */
    11.8f, /* K=2 */
    15.1f, /* K=3 */
    18.1f, /* K=4 */
    21.3f, /* K=5 */
    24.4f, /* K=6 */
    27.3f, /* K=7 */
    30.2f, /* K=8 */
    32.9f, /* K=9 */
    35.5f, /* K=10 */
    38.1f, /* K=11 */
    40.6f, /* K=12 */
    43.1f, /* K=13 */
    45.5f, /* K=14 */
    47.9f, /* K=15 */
    50.3f  /* K=16 (TreeWY / HMX M=16 cliff) */
};

static inline float ev_clampf(float x, float lo, float hi) {
    if (!isfinite(x)) return lo;
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static inline bool ev_tok_valid(int32_t tok, uint32_t vocab_size) {
    if (tok < 0) return false;
    if (vocab_size > 0u && (uint32_t)tok >= vocab_size) return false;
    return true;
}

/* SplitMix64 deterministic PRNG step for lossless T>0 rejection sampling */
static inline double ev_rng_u01(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    return (double)(z >> 11) * (1.0 / 9007199254740992.0);
}

/* =========================================================================
 * 1. Configuration & Cold-Path Environment Helpers
 * ========================================================================= */

void q4_evict_cost_model_init(q4_evict_cost_model_t *cm, bool is_8gb_ufs) {
    if (!cm) return;
    memset(cm, 0, sizeof(*cm));
    cm->is_8gb_ufs     = is_8gb_ufs;
    cm->n_layers       = Q4_EVICT_DEFAULT_N_LAYERS;
    cm->dense_base_ms  = Q4_EVICT_DEFAULT_DENSE_MS;
    cm->per_tok_ms     = Q4_EVICT_DEFAULT_TOK_SLOPE_MS;
    cm->hit_expert_us  = Q4_EVICT_ECOSPEC_HIT_US;
    cm->miss_expert_us = Q4_EVICT_ECOSPEC_MISS_US;
    cm->cache_hit_rate = is_8gb_ufs ? 0.80f : 1.0f;
    cm->draft_ms_ema   = Q4_EVICT_DEFAULT_DRAFT_MS;
}

void q4_evict_tree_cfg_default(q4_evict_tree_cfg_t *cfg, bool is_8gb_ufs) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->min_k             = 2u;
    cfg->max_k             = is_8gb_ufs ? 8u : Q4_EVICT_MAX_K;
    cfg->max_branch        = 4u;
    cfg->tau_rank          = Q4_EVICT_DEFAULT_TAU_RANK;
    cfg->beta0             = Q4_EVICT_DEFAULT_BETA0;
    cfg->beta_deep         = Q4_EVICT_DEFAULT_BETA_DEEP;
    cfg->target_temp       = 0.0f;
    cfg->ecospec_weight    = is_8gb_ufs ? 1.0f : 0.0f;
    cfg->enable_evict_stop = true;
    cfg->retain_rest_mass  = true;
}

float q4_evict_parse_env_tau(const char *val) {
    if (!val || !val[0]) return Q4_EVICT_DEFAULT_TAU_RANK;
    if (strcmp(val, "off") == 0 || strcmp(val, "OFF") == 0 ||
        strcmp(val, "none") == 0 || strcmp(val, "1") == 0) {
        return 1.0f;
    }
    char *endp = NULL;
    float parsed = strtof(val, &endp);
    if (!endp || endp == val || *endp != '\0' || !isfinite(parsed)) {
        return Q4_EVICT_DEFAULT_TAU_RANK;
    }
    return ev_clampf(parsed, 0.25f, 4.0f);
}

float q4_evict_env_tau(void) {
    return q4_evict_parse_env_tau(getenv("Q4_TREE_CALIB_TAU"));
}

bool q4_evict_env_enabled(void) {
    const char *v = getenv("Q4_EVICT_TREE");
    if (!v || !v[0]) return true;
    if (strcmp(v, "0") == 0 || strcmp(v, "off") == 0 || strcmp(v, "OFF") == 0 ||
        strcmp(v, "false") == 0 || strcmp(v, "FALSE") == 0 ||
        strcmp(v, "no") == 0 || strcmp(v, "NO") == 0) {
        return false;
    }
    return true;
}

/* =========================================================================
 * 2. SM8850 Roofline + EcoSpec Residency Cost Model
 * ========================================================================= */

float q4_evict_sm8850_unique_experts(uint32_t k) {
    if (k == 0u) return 0.0f;
    if (k > Q4_EVICT_MAX_K) k = Q4_EVICT_MAX_K;
    return k_evict_sm8850_u[k];
}

void q4_evict_cost_model_observe(q4_evict_cost_model_t *cm,
                                 uint32_t verify_k,
                                 float draft_ms,
                                 float verify_ms,
                                 float cache_hit_pct) {
    if (!cm) return;
    if (isfinite(draft_ms) && draft_ms >= 0.0f) {
        cm->draft_ms_ema = (cm->draft_samples == 0u)
                         ? draft_ms
                         : (0.70f * cm->draft_ms_ema + 0.30f * draft_ms);
        cm->draft_samples++;
    }
    if (verify_k >= 1u && verify_k <= Q4_EVICT_MAX_K &&
        isfinite(verify_ms) && verify_ms > 0.0f) {
        const uint32_t n = cm->verify_samples[verify_k];
        cm->verify_ms_ema[verify_k] = (n == 0u)
                                    ? verify_ms
                                    : (0.70f * cm->verify_ms_ema[verify_k] + 0.30f * verify_ms);
        cm->verify_samples[verify_k] = n + 1u;
    }
    if (isfinite(cache_hit_pct) && cache_hit_pct >= 0.0f) {
        const float h = ev_clampf(cache_hit_pct * 0.01f, 0.0f, 1.0f);
        cm->cache_hit_rate = 0.65f * cm->cache_hit_rate + 0.35f * h;
    }
}

float q4_evict_ecospec_marginal_ms(const q4_evict_cost_model_t *cm,
                                   uint32_t n_hot_experts,
                                   uint32_t n_cold_experts) {
    const float hit_us  = (cm && isfinite(cm->hit_expert_us) && cm->hit_expert_us >= 0.0f)
                        ? cm->hit_expert_us : Q4_EVICT_ECOSPEC_HIT_US;
    const float miss_us = (cm && isfinite(cm->miss_expert_us) && cm->miss_expert_us >= 0.0f)
                        ? cm->miss_expert_us : Q4_EVICT_ECOSPEC_MISS_US;
    return ((float)n_hot_experts * hit_us + (float)n_cold_experts * miss_us) * 1.0e-3f;
}

void q4_evict_build_verify_curve(const q4_evict_cost_model_t *cm,
                                 float out_verify_ms[Q4_EVICT_MAX_K + 1u]) {
    if (!out_verify_ms) return;
    out_verify_ms[0] = 0.0f;

    const float n_layers = (cm && cm->n_layers > 0u)
                         ? (float)cm->n_layers : (float)Q4_EVICT_DEFAULT_N_LAYERS;
    const float base_ms  = (cm && isfinite(cm->dense_base_ms) && cm->dense_base_ms > 0.0f)
                         ? cm->dense_base_ms : Q4_EVICT_DEFAULT_DENSE_MS;
    const float tok_ms   = (cm && isfinite(cm->per_tok_ms) && cm->per_tok_ms >= 0.0f)
                         ? cm->per_tok_ms : Q4_EVICT_DEFAULT_TOK_SLOPE_MS;
    const float hit_us   = (cm && isfinite(cm->hit_expert_us) && cm->hit_expert_us >= 0.0f)
                         ? cm->hit_expert_us : Q4_EVICT_ECOSPEC_HIT_US;
    const float miss_us  = (cm && isfinite(cm->miss_expert_us) && cm->miss_expert_us >= 0.0f)
                         ? cm->miss_expert_us : Q4_EVICT_ECOSPEC_MISS_US;
    const float hit_frac = (cm && cm->is_8gb_ufs)
                         ? ev_clampf(cm->cache_hit_rate, 0.0f, 1.0f)
                         : 1.0f;
    const float eff_exp_ms = (hit_frac * hit_us + (1.0f - hit_frac) * miss_us) * 1.0e-3f;

    float model_t[Q4_EVICT_MAX_K + 1u];
    model_t[0] = 0.0f;
    for (uint32_t k = 1u; k <= Q4_EVICT_MAX_K; k++) {
        const float moe_ms = n_layers * k_evict_sm8850_u[k] * eff_exp_ms;
        model_t[k] = base_ms + tok_ms * (float)(k - 1u) + moe_ms;
    }

    /* Proportional hardware scaling from live observed per-K EMA samples */
    double ratio_sum = 0.0;
    double w_sum     = 0.0;
    if (cm) {
        for (uint32_t k = 1u; k <= Q4_EVICT_MAX_K; k++) {
            if (cm->verify_samples[k] > 0u && cm->verify_ms_ema[k] > 0.0f &&
                isfinite(cm->verify_ms_ema[k]) && model_t[k] > 0.0f) {
                const double w = (double)(cm->verify_samples[k] < 8u ? cm->verify_samples[k] : 8u);
                ratio_sum += w * ((double)cm->verify_ms_ema[k] / (double)model_t[k]);
                w_sum     += w;
            }
        }
    }
    float scale = (w_sum > 0.0) ? (float)(ratio_sum / w_sum) : 1.0f;
    if (!isfinite(scale) || scale <= 1.0e-4f) scale = 1.0f;

    for (uint32_t k = 1u; k <= Q4_EVICT_MAX_K; k++) {
        const float sm = model_t[k] * scale;
        float v = sm;
        if (cm && cm->verify_samples[k] > 0u && cm->verify_ms_ema[k] > 0.0f &&
            isfinite(cm->verify_ms_ema[k])) {
            const float n = (float)cm->verify_samples[k];
            const float w = n / (n + 2.0f);
            v = w * cm->verify_ms_ema[k] + (1.0f - w) * sm;
        }
        /* Strict physical monotonicity: verifying K tokens always costs > K-1 */
        if (k > 1u) {
            float min_dt = 0.25f * (model_t[k] - model_t[k - 1u]) * scale;
            if (min_dt < 1.0e-4f) min_dt = 1.0e-4f;
            if (v < out_verify_ms[k - 1u] + min_dt) {
                v = out_verify_ms[k - 1u] + min_dt;
            }
        }
        out_verify_ms[k] = v;
    }
}

float q4_evict_verify_ms_for_k(const q4_evict_cost_model_t *cm, uint32_t k) {
    if (k == 0u) return 0.0f;
    if (k > Q4_EVICT_MAX_K) k = Q4_EVICT_MAX_K;
    float curve[Q4_EVICT_MAX_K + 1u];
    q4_evict_build_verify_curve(cm, curve);
    return curve[k];
}

/* =========================================================================
 * 3. Exact Per-Step EVICT Linear Utility Solver
 * ========================================================================= */

int q4_evict_choose_k_linear(const q4_evict_cost_model_t *cm,
                             const float *slot_probs,
                             uint32_t n_draft,
                             uint32_t min_k,
                             uint32_t max_k,
                             q4_evict_linear_plan_t *out_plan) {
    if (!cm || !out_plan) return -1;
    if (n_draft > 0u && !slot_probs) return -1;
    memset(out_plan, 0, sizeof(*out_plan));

    if (n_draft > Q4_EVICT_MAX_DRAFT) n_draft = Q4_EVICT_MAX_DRAFT;
    const uint32_t avail_k = 1u + n_draft;
    if (min_k < 1u) min_k = 1u;
    if (min_k > avail_k) min_k = avail_k;
    if (max_k == 0u || max_k > avail_k) max_k = avail_k;
    if (max_k < min_k) max_k = min_k;

    float t_ver[Q4_EVICT_MAX_K + 1u];
    q4_evict_build_verify_curve(cm, t_ver);
    const float t_draft = (isfinite(cm->draft_ms_ema) && cm->draft_ms_ema >= 0.0f)
                        ? cm->draft_ms_ema : 0.0f;

    const float denom_k1 = t_draft + t_ver[1];
    out_plan->k1_tok_per_ms = (denom_k1 > 1.0e-6f) ? (1.0f / denom_k1) : 0.0f;

    double surv   = 1.0;
    double eal    = 1.0;
    uint32_t best_k = min_k;
    double best_theta = -1.0;
    double best_eal   = 1.0;
    double best_ms    = (double)denom_k1;

    for (uint32_t k = 1u; k <= max_k; k++) {
        if (k >= 2u) {
            const float pj = ev_clampf(slot_probs[k - 2u], 0.0f, 1.0f);
            surv *= (double)pj;
            eal  += surv;
        }
        if (k < min_k) continue;
        const double step_ms = (double)t_draft + (double)t_ver[k];
        const double theta   = (step_ms > 1.0e-6) ? (eal / step_ms) : 0.0;
        if (theta > best_theta) {
            best_theta = theta;
            best_k     = k;
            best_eal   = eal;
            best_ms    = step_ms;
        }
    }

    out_plan->optimal_k       = best_k;
    out_plan->n_keep_draft    = best_k - 1u;
    out_plan->expected_al     = (float)best_eal;
    out_plan->est_step_ms     = (float)best_ms;
    out_plan->best_tok_per_ms = (float)best_theta;
    out_plan->trimmed         = (out_plan->n_keep_draft < n_draft);
    return 0;
}

int q4_evict_choose_tree_prefix(const q4_evict_cost_model_t *cm,
                                const uint8_t *parent_idx,
                                const float *reach_probs_draft,
                                uint32_t k_nodes,
                                float tau_rank,
                                uint32_t min_k,
                                float draft_ms_override,
                                q4_evict_tree_prefix_plan_t *out_plan) {
    if (!cm || !parent_idx || !out_plan || k_nodes == 0u || k_nodes > Q4_EVICT_MAX_K) {
        return -1;
    }
    if (k_nodes > 1u && !reach_probs_draft) return -1;
    if (parent_idx[0] != Q4_EVICT_NO_PARENT) return -1;
    for (uint32_t i = 1u; i < k_nodes; i++) {
        if ((uint32_t)parent_idx[i] >= i) return -1;
    }

    memset(out_plan, 0, sizeof(*out_plan));

    const float eff_tau = (isfinite(tau_rank) && tau_rank > 1.0e-4f)
                        ? ev_clampf(tau_rank, 0.25f, 4.0f) : 1.0f;
    const bool apply_tau = (fabsf(eff_tau - 1.0f) > 1.0e-4f);

    float raw_reach[Q4_EVICT_MAX_K];
    raw_reach[0]           = 1.0f;
    out_plan->cal_reach[0] = 1.0f;
    for (uint32_t i = 1u; i < k_nodes; i++) {
        const uint8_t p = parent_idx[i];
        float r_i = ev_clampf(reach_probs_draft[i - 1u], 0.0f, 1.0f);
        const float r_p = raw_reach[p];
        if (r_i > r_p) r_i = r_p;
        raw_reach[i] = r_i;
        float e_i = (r_p > 1.0e-7f) ? ev_clampf(r_i / r_p, 0.0f, 1.0f) : 0.0f;
        if (apply_tau && e_i > 0.0f && e_i < 1.0f) {
            e_i = powf(e_i, eff_tau);
        }
        out_plan->cal_reach[i] = out_plan->cal_reach[p] * e_i;
    }

    uint32_t eff_min_k = (min_k < 1u) ? 1u : min_k;
    if (eff_min_k > k_nodes) eff_min_k = k_nodes;

    float t_ver[Q4_EVICT_MAX_K + 1u];
    q4_evict_build_verify_curve(cm, t_ver);
    float t_draft = 0.0f;
    if (isfinite(draft_ms_override) && draft_ms_override >= 0.0f) {
        t_draft = draft_ms_override;
    } else if (isfinite(cm->draft_ms_ema) && cm->draft_ms_ema >= 0.0f) {
        t_draft = cm->draft_ms_ema;
    }

    const float denom_k1    = t_draft + t_ver[1];
    out_plan->k1_tok_per_ms = (denom_k1 > 1.0e-6f) ? (1.0f / denom_k1) : 0.0f;

    double cum_eal    = 0.0;
    double best_theta = -1.0;
    double best_eal   = 1.0;
    double best_ms    = (double)denom_k1;
    uint32_t best_k   = eff_min_k;
    double full_theta = 0.0;

    for (uint32_t k = 1u; k <= k_nodes; k++) {
        cum_eal += (double)out_plan->cal_reach[k - 1u];
        const double step_ms = (double)t_draft + (double)t_ver[k];
        const double theta   = (step_ms > 1.0e-6) ? (cum_eal / step_ms) : 0.0;
        if (k == k_nodes) full_theta = theta;
        if (k >= eff_min_k && theta > best_theta) {
            best_theta = theta;
            best_k     = k;
            best_eal   = cum_eal;
            best_ms    = step_ms;
        }
    }

    out_plan->optimal_k       = best_k;
    out_plan->expected_al     = (float)best_eal;
    out_plan->est_step_ms     = (float)best_ms;
    out_plan->best_tok_per_ms = (float)best_theta;
    out_plan->full_tok_per_ms = (float)full_theta;
    out_plan->trimmed         = (best_k < k_nodes);
    return 0;
}

/* =========================================================================
 * 4. Calibrated Edge Scoring (tau_rank + beta0/deep + Full-Vocab rest_mass)
 * ========================================================================= */

int q4_evict_score_transition_row(const float *raw_scores,
                                  uint32_t n_cand,
                                  float lse_full_vocab,
                                  uint32_t depth,
                                  float tau_rank,
                                  float beta0,
                                  float beta_deep,
                                  float target_temp,
                                  bool retain_rest_mass,
                                  float *out_p_rank,
                                  float *out_p_exact,
                                  float *out_rest_mass) {
    if (!raw_scores || n_cand == 0u || n_cand > Q4_EVICT_SEL_TOP_K ||
        !out_p_rank || !out_p_exact) {
        return -1;
    }
    if (out_rest_mass) *out_rest_mass = 0.0f;

    const float eff_tau_r = (isfinite(tau_rank) && tau_rank > 1.0e-4f)
                          ? tau_rank : Q4_EVICT_DEFAULT_TAU_RANK;
    const float eff_tau_q = (isfinite(target_temp) && target_temp > 1.0e-4f)
                          ? target_temp : 1.0f;
    const float beta      = (depth == 0u)
                          ? ev_clampf(beta0, 0.05f, 2.0f)
                          : ev_clampf(beta_deep, 0.05f, 2.0f);

    float max_sc = -FLT_MAX;
    uint32_t n_valid = 0u;
    for (uint32_t j = 0u; j < n_cand; j++) {
        out_p_rank[j]  = 0.0f;
        out_p_exact[j] = 0.0f;
        if (isfinite(raw_scores[j]) && raw_scores[j] > -1.0e30f) {
            if (n_valid == 0u || raw_scores[j] > max_sc) max_sc = raw_scores[j];
            n_valid++;
        }
    }
    if (n_valid == 0u) return 0;

    /* 1. Compute exact uncalibrated probabilities at target_temp + full-vocab rest_mass */
    double z_top_q = 0.0;
    double w_q[Q4_EVICT_SEL_TOP_K];
    const double inv_tq = 1.0 / (double)eff_tau_q;
    for (uint32_t j = 0u; j < n_cand; j++) {
        if (isfinite(raw_scores[j]) && raw_scores[j] > -1.0e30f) {
            const double d = ((double)raw_scores[j] - (double)max_sc) * inv_tq;
            w_q[j] = (d >= -80.0) ? exp(d) : 0.0;
            z_top_q += w_q[j];
        } else {
            w_q[j] = 0.0;
        }
    }

    /* Retain full-vocab tail mass (248,304 non-top-16 tokens) when lse_full_vocab provided.
     * Note: lse_full_vocab is defined at temperature 1.0 over the raw unshifted logits;
     * for T != 1.0 we scale the excess tail mass conservatively by exp((lse_full - lse_top)/T). */
    double z_rest_q = 0.0;
    if (retain_rest_mass && isfinite(lse_full_vocab) && z_top_q > 0.0) {
        /* Compute T=1.0 top-K lse for exact tail comparison */
        double z_top_1 = 0.0;
        for (uint32_t j = 0u; j < n_cand; j++) {
            if (isfinite(raw_scores[j]) && raw_scores[j] > -1.0e30f) {
                const double d1 = (double)raw_scores[j] - (double)max_sc;
                if (d1 >= -80.0) z_top_1 += exp(d1);
            }
        }
        const double lse_top_1 = (double)max_sc + log(z_top_1 > 1.0e-30 ? z_top_1 : 1.0e-30);
        if ((double)lse_full_vocab > lse_top_1 + 1.0e-9) {
            const double diff = (double)lse_full_vocab - lse_top_1;
            const double rest_ratio = exp(diff * inv_tq) - 1.0;
            if (isfinite(rest_ratio) && rest_ratio > 0.0) {
                z_rest_q = z_top_q * rest_ratio;
            }
        }
    }

    const double z_tot_q = z_top_q + z_rest_q;
    const double inv_zq  = (z_tot_q > 0.0) ? (1.0 / z_tot_q) : 0.0;
    for (uint32_t j = 0u; j < n_cand; j++) {
        out_p_exact[j] = (float)(w_q[j] * inv_zq);
    }
    const double rest_mass = (z_tot_q > 0.0) ? (z_rest_q * inv_zq) : 0.0;
    if (out_rest_mass) *out_rest_mass = (float)rest_mass;

    /* 2. Compute calibrated ranking scores with tau_rank and depth beta (beta0/beta_deep),
     *    explicitly keeping the calibrated tail mass bucket so ranking does not inflate
     *    uncertain slots over confident slots! */
    double z_top_r = 0.0;
    double w_r[Q4_EVICT_SEL_TOP_K];
    const double inv_tr = (double)beta / (double)eff_tau_r;
    for (uint32_t j = 0u; j < n_cand; j++) {
        if (isfinite(raw_scores[j]) && raw_scores[j] > -1.0e30f) {
            const double d = ((double)raw_scores[j] - (double)max_sc) * inv_tr;
            w_r[j] = (d >= -80.0) ? exp(d) : 0.0;
            z_top_r += w_r[j];
        } else {
            w_r[j] = 0.0;
        }
    }

    double z_rest_r = 0.0;
    if (retain_rest_mass && rest_mass > 1.0e-9 && rest_mass < 1.0 - 1.0e-9 && z_top_r > 0.0) {
        /* Scale tail mass consistently with calibrated sharpness */
        const double tail_odds = rest_mass / (1.0 - rest_mass);
        z_rest_r = z_top_r * pow(tail_odds, (double)beta / (double)eff_tau_r);
    }
    const double z_tot_r = z_top_r + z_rest_r;
    const double inv_zr  = (z_tot_r > 0.0) ? (1.0 / z_tot_r) : 0.0;
    for (uint32_t j = 0u; j < n_cand; j++) {
        out_p_rank[j] = (float)(w_r[j] * inv_zr);
    }
    return 0;
}

void q4_evict_bellman_dp_solve(const float *p_rank_trans,
                               uint32_t n_slots,
                               uint32_t top_k,
                               float *out_v_dp) {
    if (!p_rank_trans || !out_v_dp || n_slots == 0u || n_slots > Q4_EVICT_MAX_DRAFT ||
        top_k == 0u || top_k > Q4_EVICT_SEL_TOP_K) {
        return;
    }
    for (uint32_t k = 0u; k < top_k; k++) {
        out_v_dp[(size_t)n_slots * top_k + k] = 0.0f;
    }
    for (uint32_t step = n_slots; step > 1u; step--) {
        const uint32_t i = step - 1u;
        const float *v_nxt = out_v_dp + (size_t)(i + 1u) * top_k;
        float       *v_cur = out_v_dp + (size_t)i * top_k;
        for (uint32_t p = 0u; p < top_k; p++) {
            const float *p_row = p_rank_trans + ((size_t)i * top_k + p) * top_k;
            float best_q = 0.0f;
            for (uint32_t k = 0u; k < top_k; k++) {
                const float pk = p_row[k];
                if (pk > 0.0f && isfinite(pk)) {
                    const float qv = pk * (1.0f + v_nxt[k]);
                    if (qv > best_q) best_q = qv;
                }
            }
            v_cur[p] = best_q;
        }
    }
}

/* =========================================================================
 * 5. Calibrated EVICT/CaDDTree + EcoSpec Best-First Tree Builder (K <= 16)
 * ========================================================================= */

typedef struct ev_front_cand {
    float    priority;         /* Calibrated Bellman EV penalized by EcoSpec cold cost */
    float    reach_rank;
    float    reach_exact;
    float    edge_exact;
    float    cold_ms;
    int32_t  token_id;
    uint8_t  depth;
    uint8_t  parent_id;
    uint8_t  cand_rank;
    uint8_t  used;
} ev_front_cand_t;

int q4_evict_build_tree(const q4_evict_tree_cfg_t *cfg,
                        const q4_evict_cost_model_t *cm,
                        int32_t anchor_tok,
                        const int32_t *t_ids,
                        const float *p_rank_trans,
                        const float *p_exact_trans,
                        const uint16_t *cand_cold_experts_opt,
                        uint32_t n_slots,
                        uint32_t top_k,
                        uint32_t vocab_size,
                        q4_evict_tree_t *out_tree) {
    if (!cfg || !cm || !t_ids || !p_rank_trans || !p_exact_trans || !out_tree ||
        !ev_tok_valid(anchor_tok, vocab_size) ||
        n_slots == 0u || n_slots > Q4_EVICT_MAX_DRAFT ||
        top_k == 0u || top_k > Q4_EVICT_SEL_TOP_K) {
        return -1;
    }

    memset(out_tree, 0, sizeof(*out_tree));
    for (uint32_t i = 0u; i < Q4_EVICT_MAX_K; i++) out_tree->parent[i] = Q4_EVICT_NO_PARENT;

    uint32_t max_k = cfg->max_k;
    if (max_k == 0u || max_k > Q4_EVICT_MAX_K) max_k = Q4_EVICT_MAX_K;
    uint32_t min_k = cfg->min_k;
    if (min_k < 1u) min_k = 1u;
    if (min_k > max_k) min_k = max_k;
    uint32_t max_b = cfg->max_branch;
    if (max_b == 0u) max_b = 1u;
    if (max_b > top_k) max_b = top_k;
    if (max_b > 8u) max_b = 8u;

    /* Solve exact calibrated Bellman DP on stack (16 * 16 * 4 B = 1,024 B, 0 mallocs) */
    float v_dp[(Q4_EVICT_MAX_DRAFT + 1u) * Q4_EVICT_SEL_TOP_K];
    memset(v_dp, 0, sizeof(v_dp));
    q4_evict_bellman_dp_solve(p_rank_trans, n_slots, top_k, v_dp);

    float t_ver[Q4_EVICT_MAX_K + 1u];
    q4_evict_build_verify_curve(cm, t_ver);
    const float t_draft = (isfinite(cm->draft_ms_ema) && cm->draft_ms_ema >= 0.0f)
                        ? cm->draft_ms_ema : 0.0f;
    const float eco_w   = ev_clampf(cfg->ecospec_weight, 0.0f, 1.0f);

    /* Root node 0 = anchor */
    out_tree->k_nodes             = 1u;
    out_tree->tokens[0]           = anchor_tok;
    out_tree->parent[0]           = Q4_EVICT_NO_PARENT;
    out_tree->depth[0]            = 0u;
    out_tree->reach_prob_exact[0] = 1.0f;
    out_tree->edge_prob_exact[0]  = 1.0f;
    out_tree->reach_prob_rank[0]  = 1.0f;
    out_tree->extra_cold_ms[0]    = 0.0f;

    /* Frontier cap <= 16 * 8 = 128 entries on stack (~4 KiB, 0 mallocs) */
    ev_front_cand_t front[128];
    uint8_t node_cand_rank[Q4_EVICT_MAX_K];
    uint8_t child_cnt[Q4_EVICT_MAX_K];
    memset(node_cand_rank, 0, sizeof(node_cand_rank));
    memset(child_cnt, 0, sizeof(child_cnt));

    uint32_t n_front  = 0u;
    uint32_t expand_u = 0u;
    bool need_expand  = (max_k > 1u);

    while (1) {
        if (need_expand) {
            const uint32_t slot = (uint32_t)out_tree->depth[expand_u];
            if (slot < n_slots) {
                const uint32_t p_idx = (slot == 0u) ? 0u : (uint32_t)node_cand_rank[expand_u];
                const float *pr_r    = p_rank_trans  + ((size_t)slot * top_k + p_idx) * top_k;
                const float *pr_e    = p_exact_trans + ((size_t)slot * top_k + p_idx) * top_k;
                const float *v_nxt   = v_dp          + (size_t)(slot + 1u) * top_k;

                float   prio[Q4_EVICT_SEL_TOP_K];
                float   cold_ms_arr[Q4_EVICT_SEL_TOP_K];
                uint8_t ord[Q4_EVICT_SEL_TOP_K];
                uint32_t nv = 0u;

                for (uint32_t j = 0u; j < top_k; j++) {
                    const uint32_t tidx = slot * top_k + j;
                    const int32_t  tok  = t_ids[tidx];
                    if (!ev_tok_valid(tok, vocab_size)) continue;
                    const float p_r = ev_clampf(pr_r[j], 0.0f, 1.0f);
                    if (p_r <= 0.0f) continue;

                    float c_ms = 0.0f;
                    if (cand_cold_experts_opt && eco_w > 0.0f) {
                        const uint32_t nc = (uint32_t)cand_cold_experts_opt[tidx];
                        c_ms = eco_w * q4_evict_ecospec_marginal_ms(cm, 0u, nc);
                    }
                    const float base_ev = out_tree->reach_prob_rank[expand_u] * p_r * (1.0f + v_nxt[j]);
                    /* EcoSpec utility-normalized priority: divide expected gain by (1 + c_ms / base_step_ms) */
                    const float denom_pen = 1.0f + (c_ms / (t_ver[1] > 1.0f ? t_ver[1] : 1.0f));
                    prio[j]        = base_ev / denom_pen;
                    cold_ms_arr[j] = c_ms;
                    ord[nv++]      = (uint8_t)j;
                }

                /* Stable insertion sort descending by EcoSpec-adjusted calibrated Bellman EV */
                for (uint32_t i = 1u; i < nv; i++) {
                    const uint8_t key = ord[i];
                    uint32_t pos = i;
                    while (pos > 0u && prio[ord[pos - 1u]] < prio[key]) {
                        ord[pos] = ord[pos - 1u];
                        pos--;
                    }
                    ord[pos] = key;
                }

                int32_t seen[8];
                uint32_t n_seen = 0u;
                const uint32_t lim = (nv < max_b) ? nv : max_b;
                for (uint32_t oi = 0u; oi < lim && n_front < 128u; oi++) {
                    const uint32_t j   = (uint32_t)ord[oi];
                    const int32_t  tok = t_ids[slot * top_k + j];
                    bool dup = false;
                    for (uint32_t si = 0u; si < n_seen; si++) {
                        if (seen[si] == tok) { dup = true; break; }
                    }
                    if (dup) continue;
                    if (n_seen < 8u) seen[n_seen++] = tok;

                    ev_front_cand_t *fc = &front[n_front++];
                    fc->priority    = prio[j];
                    fc->reach_rank  = out_tree->reach_prob_rank[expand_u]  * ev_clampf(pr_r[j], 0.0f, 1.0f);
                    fc->edge_exact  = ev_clampf(pr_e[j], 0.0f, 1.0f);
                    fc->reach_exact = out_tree->reach_prob_exact[expand_u] * fc->edge_exact;
                    fc->cold_ms     = cold_ms_arr[j];
                    fc->token_id    = tok;
                    fc->depth       = (uint8_t)(slot + 1u);
                    fc->parent_id   = (uint8_t)expand_u;
                    fc->cand_rank   = (uint8_t)j;
                    fc->used        = 0u;
                }
            }
            need_expand = false;
        }

        if (out_tree->k_nodes >= max_k) break;

        int best_i = -1;
        for (uint32_t fi = 0u; fi < n_front; fi++) {
            if (front[fi].used) continue;
            if (best_i < 0) {
                best_i = (int)fi;
            } else {
                const ev_front_cand_t *a = &front[fi];
                const ev_front_cand_t *b = &front[best_i];
                if (a->priority > b->priority ||
                    (a->priority == b->priority &&
                     (a->reach_exact > b->reach_exact ||
                      (a->reach_exact == b->reach_exact && a->depth < b->depth)))) {
                    best_i = (int)fi;
                }
            }
        }
        if (best_i < 0) break;

        ev_front_cand_t *pick = &front[best_i];
        pick->used = 1u;

        const uint32_t nid = out_tree->k_nodes++;
        out_tree->tokens[nid]           = pick->token_id;
        out_tree->parent[nid]           = pick->parent_id;
        out_tree->depth[nid]            = pick->depth;
        out_tree->reach_prob_rank[nid]  = pick->reach_rank;
        out_tree->reach_prob_exact[nid] = pick->reach_exact;
        out_tree->edge_prob_exact[nid]  = pick->edge_exact;
        out_tree->extra_cold_ms[nid]    = out_tree->extra_cold_ms[nid - 1u] + pick->cold_ms;
        node_cand_rank[nid]             = pick->cand_rank;

        child_cnt[pick->parent_id]++;
        if (child_cnt[pick->parent_id] >= 2u) {
            out_tree->is_fork_child[nid] = 1u;
            out_tree->n_forks++;
        }

        if (out_tree->k_nodes < max_k && (uint32_t)pick->depth < n_slots) {
            expand_u    = nid;
            need_expand = true;
        }
    }

    /* Exact global EVICT/CaDDTree throughput selection over the ancestor-closed prefix [min_k..k_built].
     * Because parent[i] < i for all i >= 1, trimming to any prefix k* <= k_built automatically
     * preserves 100% ancestor closure without rebuilding the tree! */
    const uint32_t k_built   = out_tree->k_nodes;
    const uint32_t eff_min_k = (min_k <= k_built) ? min_k : k_built;
    uint32_t best_k = k_built;
    double best_theta = -1.0;
    double best_eal   = 1.0;
    double best_ms    = (double)t_draft + (double)t_ver[1];

    double cum_eal = 0.0;
    for (uint32_t k = 1u; k <= k_built; k++) {
        cum_eal += (double)out_tree->reach_prob_exact[k - 1u];
        if (k < eff_min_k) continue;
        const double step_ms = (double)t_draft + (double)t_ver[k] + (double)out_tree->extra_cold_ms[k - 1u];
        const double theta   = (step_ms > 1.0e-6) ? (cum_eal / step_ms) : 0.0;
        if (!cfg->enable_evict_stop) {
            best_k     = k;
            best_theta = theta;
            best_eal   = cum_eal;
            best_ms    = step_ms;
        } else if (theta > best_theta) {
            best_theta = theta;
            best_k     = k;
            best_eal   = cum_eal;
            best_ms    = step_ms;
        }
    }

    if (cfg->enable_evict_stop && best_k < k_built) {
        out_tree->evict_pruned = true;
        out_tree->k_nodes      = best_k;
        /* Recompute n_forks accurately after prefix trim and scrub trimmed slots */
        uint32_t nf = 0u;
        for (uint32_t i = 1u; i < best_k; i++) {
            if (out_tree->is_fork_child[i]) nf++;
        }
        out_tree->n_forks = nf;
        for (uint32_t i = best_k; i < Q4_EVICT_MAX_K; i++) {
            out_tree->tokens[i]           = 0;
            out_tree->parent[i]           = Q4_EVICT_NO_PARENT;
            out_tree->depth[i]            = 0u;
            out_tree->is_fork_child[i]    = 0u;
            out_tree->reach_prob_exact[i] = 0.0f;
            out_tree->edge_prob_exact[i]  = 0.0f;
            out_tree->reach_prob_rank[i]  = 0.0f;
            out_tree->extra_cold_ms[i]    = 0.0f;
        }
    }

    out_tree->expected_al    = (float)best_eal;
    out_tree->est_step_ms    = (float)best_ms;
    out_tree->est_tok_per_ms = (float)best_theta;
    return 0;
}

/* =========================================================================
 * 6. K=12..16 Zero-Draft-Cost Suffix/SAM/CodePLD Tail Stitching Helper
 * ========================================================================= */

uint32_t q4_evict_stitch_tail(const q4_evict_cost_model_t *cm,
                              q4_evict_tree_t *tree,
                              uint32_t attach_node,
                              const int32_t *tail_tokens,
                              const float *tail_probs,
                              uint32_t n_tail,
                              uint32_t max_k,
                              uint32_t vocab_size) {
    if (!cm || !tree || !tail_tokens || !tail_probs || n_tail == 0u ||
        tree->k_nodes == 0u || tree->k_nodes >= Q4_EVICT_MAX_K ||
        attach_node >= tree->k_nodes) {
        return 0u;
    }
    if (max_k == 0u || max_k > Q4_EVICT_MAX_K) max_k = Q4_EVICT_MAX_K;
    if (tree->k_nodes >= max_k) return 0u;

    float t_ver[Q4_EVICT_MAX_K + 1u];
    q4_evict_build_verify_curve(cm, t_ver);
    const float t_draft = (isfinite(cm->draft_ms_ema) && cm->draft_ms_ema >= 0.0f)
                        ? cm->draft_ms_ema : 0.0f;

    /* Compute baseline throughput before stitching */
    double base_eal = 0.0;
    for (uint32_t i = 0u; i < tree->k_nodes; i++) {
        base_eal += (double)tree->reach_prob_exact[i];
    }
    const double base_cold = (double)tree->extra_cold_ms[tree->k_nodes - 1u];
    const double base_ms   = (double)t_draft + (double)t_ver[tree->k_nodes] + base_cold;
    double best_theta      = (base_ms > 1.0e-6) ? (base_eal / base_ms) : 0.0;

    /* Guard against duplicate first child under attach_node */
    if (!ev_tok_valid(tail_tokens[0], vocab_size)) return 0u;
    for (uint32_t i = 1u; i < tree->k_nodes; i++) {
        if (tree->parent[i] == (uint8_t)attach_node && tree->tokens[i] == tail_tokens[0]) {
            return 0u;
        }
    }

    const uint32_t room = max_k - tree->k_nodes;
    const uint32_t lim  = (n_tail < room) ? n_tail : room;

    /* Evaluate exact global optimal stitched prefix length in [0..lim] */
    double parent_reach = (double)tree->reach_prob_exact[attach_node];
    double sim_eal      = base_eal;
    double best_eal     = base_eal;
    double best_ms      = base_ms;
    uint32_t best_add   = 0u;
    double reach_arr[Q4_EVICT_MAX_DRAFT];
    float  edge_arr[Q4_EVICT_MAX_DRAFT];

    uint32_t valid_len = 0u;
    for (uint32_t s = 0u; s < lim; s++) {
        if (!ev_tok_valid(tail_tokens[s], vocab_size)) break;
        const float ep = ev_clampf(tail_probs[s], 0.0f, 1.0f);
        parent_reach *= (double)ep;
        reach_arr[s]  = parent_reach;
        edge_arr[s]   = ep;
        sim_eal      += parent_reach;
        valid_len     = s + 1u;

        const uint32_t cand_k = tree->k_nodes + valid_len;
        const double cand_ms  = (double)t_draft + (double)t_ver[cand_k] + base_cold;
        const double theta    = (cand_ms > 1.0e-6) ? (sim_eal / cand_ms) : 0.0;
        if (theta > best_theta + 1.0e-7) {
            best_theta = theta;
            best_eal   = sim_eal;
            best_ms    = cand_ms;
            best_add   = valid_len;
        }
    }

    if (best_add == 0u) return 0u;

    /* Check if attach_node already had a child -> first stitched node is a fork child */
    bool attach_had_child = false;
    for (uint32_t i = 1u; i < tree->k_nodes; i++) {
        if (tree->parent[i] == (uint8_t)attach_node) {
            attach_had_child = true;
            break;
        }
    }

    uint8_t cur_parent = (uint8_t)attach_node;
    for (uint32_t s = 0u; s < best_add; s++) {
        const uint32_t nid = tree->k_nodes++;
        tree->tokens[nid]           = tail_tokens[s];
        tree->parent[nid]           = cur_parent;
        tree->depth[nid]            = (uint8_t)(tree->depth[cur_parent] + 1u);
        tree->is_fork_child[nid]    = (s == 0u && attach_had_child) ? 1u : 0u;
        tree->is_stitched[nid]      = 1u;
        tree->reach_prob_exact[nid] = (float)reach_arr[s];
        tree->edge_prob_exact[nid]  = edge_arr[s];
        tree->reach_prob_rank[nid]  = (float)reach_arr[s];
        tree->extra_cold_ms[nid]    = (float)base_cold;
        if (tree->is_fork_child[nid]) tree->n_forks++;
        cur_parent = (uint8_t)nid;
    }

    tree->n_stitched_tail += best_add;
    tree->expected_al      = (float)best_eal;
    tree->est_step_ms      = (float)best_ms;
    tree->est_tok_per_ms   = (float)best_theta;
    return best_add;
}

/* =========================================================================
 * 7. Validation, TreeWY Export & 0.000% TVD Lossless Verifiers
 * ========================================================================= */

bool q4_evict_tree_validate(const q4_evict_tree_t *tree, uint32_t vocab_size) {
    if (!tree || tree->k_nodes == 0u || tree->k_nodes > Q4_EVICT_MAX_K) return false;
    if (tree->parent[0] != Q4_EVICT_NO_PARENT || tree->depth[0] != 0u) return false;
    if (!ev_tok_valid(tree->tokens[0], vocab_size)) return false;

    for (uint32_t i = 1u; i < tree->k_nodes; i++) {
        const uint8_t p = tree->parent[i];
        if (p >= i) return false;
        if (tree->depth[i] != (uint8_t)(tree->depth[p] + 1u)) return false;
        if (!ev_tok_valid(tree->tokens[i], vocab_size)) return false;
        if (!isfinite(tree->reach_prob_exact[i]) || tree->reach_prob_exact[i] < 0.0f ||
            tree->reach_prob_exact[i] > 1.0001f) {
            return false;
        }
        /* No duplicate siblings under the same parent */
        for (uint32_t j = 1u; j < i; j++) {
            if (tree->parent[j] == p && tree->tokens[j] == tree->tokens[i]) {
                return false;
            }
        }
    }
    return true;
}

int q4_evict_tree_to_treewy_parent(const q4_evict_tree_t *tree,
                                   uint8_t out_parent[Q4_EVICT_MAX_K],
                                   uint32_t *out_k) {
    if (out_k) *out_k = 0u;
    if (!tree || !out_parent || !q4_evict_tree_validate(tree, 0u)) return -1;
    for (uint32_t i = 0u; i < Q4_EVICT_MAX_K; i++) {
        out_parent[i] = (i < tree->k_nodes) ? tree->parent[i] : Q4_EVICT_NO_PARENT;
    }
    if (out_k) *out_k = tree->k_nodes;
    return 0;
}

int q4_evict_verify_tree_greedy(const q4_evict_tree_t *tree,
                                const int32_t *target_argmax,
                                uint32_t vocab_size,
                                q4_evict_verify_result_t *out) {
    if (!tree || !target_argmax || !out || !q4_evict_tree_validate(tree, vocab_size)) {
        return -1;
    }
    memset(out, 0, sizeof(*out));

    uint32_t cur = 0u;
    out->win_path[0] = 0u;
    out->n_keep      = 1u;

    while (1) {
        const int32_t t_tok = target_argmax[cur];
        if (!ev_tok_valid(t_tok, vocab_size)) return -1;

        uint32_t match_child = Q4_EVICT_MAX_K;
        for (uint32_t i = cur + 1u; i < tree->k_nodes; i++) {
            if (tree->parent[i] == (uint8_t)cur && tree->tokens[i] == t_tok) {
                match_child = i;
                break;
            }
        }
        if (match_child == Q4_EVICT_MAX_K) {
            out->emitted_toks[out->n_emitted++] = t_tok;
            out->bonus_or_corr_tok              = t_tok;
            break;
        }
        out->emitted_toks[out->n_emitted++] = t_tok;
        out->n_accepted++;
        out->win_path[out->n_keep++]        = (uint8_t)match_child;
        if (tree->is_fork_child[match_child]) out->took_fork = true;
        if (tree->is_stitched[match_child])   out->took_stitched = true;
        cur = match_child;
    }
    return 0;
}

int q4_evict_verify_tree_stochastic(const q4_evict_tree_t *tree,
                                    const float *target_probs_flat,
                                    uint32_t vocab_size,
                                    uint64_t *rng_state,
                                    q4_evict_verify_result_t *out) {
    if (!tree || !target_probs_flat || vocab_size == 0u || !rng_state || !out ||
        !q4_evict_tree_validate(tree, vocab_size)) {
        return -1;
    }
    memset(out, 0, sizeof(*out));

    uint32_t cur = 0u;
    out->win_path[0] = 0u;
    out->n_keep      = 1u;

    while (1) {
        const float *p_row = target_probs_flat + (size_t)cur * vocab_size;
        uint32_t children[Q4_EVICT_MAX_K];
        uint32_t n_ch = 0u;
        double sum_c  = 0.0;

        for (uint32_t i = cur + 1u; i < tree->k_nodes; i++) {
            if (tree->parent[i] == (uint8_t)cur) {
                children[n_ch++] = i;
                const int32_t ctok = tree->tokens[i];
                if (ctok >= 0 && (uint32_t)ctok < vocab_size) {
                    const float pv = p_row[(uint32_t)ctok];
                    if (isfinite(pv) && pv > 0.0f) sum_c += (double)pv;
                }
            }
        }

        const double u = ev_rng_u01(rng_state);
        if (n_ch > 0u && u < sum_c) {
            /* Accept exact child c_j with probability p(c_j) */
            double acc = 0.0;
            uint32_t picked = children[n_ch - 1u];
            for (uint32_t ci = 0u; ci < n_ch; ci++) {
                const uint32_t cid = children[ci];
                const int32_t ctok = tree->tokens[cid];
                const double pv = (ctok >= 0 && (uint32_t)ctok < vocab_size &&
                                   isfinite(p_row[(uint32_t)ctok]) && p_row[(uint32_t)ctok] > 0.0f)
                                ? (double)p_row[(uint32_t)ctok] : 0.0;
                acc += pv;
                if (u < acc) {
                    picked = cid;
                    break;
                }
            }
            out->emitted_toks[out->n_emitted++] = tree->tokens[picked];
            out->n_accepted++;
            out->win_path[out->n_keep++]        = (uint8_t)picked;
            if (tree->is_fork_child[picked]) out->took_fork = true;
            if (tree->is_stitched[picked])   out->took_stitched = true;
            cur = picked;
            continue;
        }

        /* Sample from exact residual distribution p_row restricted to V \ C(cur) */
        double res_sum = 0.0;
        for (uint32_t v = 0u; v < vocab_size; v++) {
            bool in_c = false;
            for (uint32_t ci = 0u; ci < n_ch; ci++) {
                if (tree->tokens[children[ci]] == (int32_t)v) { in_c = true; break; }
            }
            if (in_c) continue;
            const float pv = p_row[v];
            if (isfinite(pv) && pv > 0.0f) res_sum += (double)pv;
        }

        int32_t sampled = 0;
        if (res_sum > 0.0) {
            const double target_u = ev_rng_u01(rng_state) * res_sum;
            double acc = 0.0;
            int32_t last_nz = 0;
            for (uint32_t v = 0u; v < vocab_size; v++) {
                bool in_c = false;
                for (uint32_t ci = 0u; ci < n_ch; ci++) {
                    if (tree->tokens[children[ci]] == (int32_t)v) { in_c = true; break; }
                }
                if (in_c) continue;
                const float pv = p_row[v];
                if (!isfinite(pv) || pv <= 0.0f) continue;
                last_nz = (int32_t)v;
                acc += (double)pv;
                if (target_u < acc) {
                    sampled = (int32_t)v;
                    last_nz = -1;
                    break;
                }
            }
            if (last_nz >= 0) sampled = last_nz;
        } else if (n_ch > 0u) {
            /* Numerical edge case: C(cur) holds all non-zero mass -> pick highest-prob child */
            uint32_t best_cid = children[0];
            float best_p = -1.0f;
            for (uint32_t ci = 0u; ci < n_ch; ci++) {
                const uint32_t cid = children[ci];
                const int32_t ctok = tree->tokens[cid];
                if (ctok >= 0 && (uint32_t)ctok < vocab_size) {
                    const float pv = p_row[(uint32_t)ctok];
                    if (isfinite(pv) && pv > best_p) {
                        best_p   = pv;
                        best_cid = cid;
                    }
                }
            }
            sampled = tree->tokens[best_cid];
        }

        out->emitted_toks[out->n_emitted++] = sampled;
        out->bonus_or_corr_tok              = sampled;
        break;
    }
    return 0;
}
