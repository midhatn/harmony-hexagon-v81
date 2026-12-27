/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_adaptive_spec.h - Pure-math EWMA acceptance-length (AL) dynamic K and
 *                      Astra-Tree auto-throttling controller (zero hardcodes).
 *
 * Driven strictly by observed speculative acceptance length AL (tokens/step)
 * and unbiased truncated-geometric per-token acceptance probability p_hat:
 *   - Starts at requested user/default K + user_tree (zero penalty on high-AL
 *     streams such as code where AL >= 3 stays at 100% full K + Astra-Tree).
 *   - Downshift #1: al_ewma < 2.25 for >= 2 consecutive verify steps ->
 *       disable tree (use_tree = false, linear chain) and cap K = min(user_K, 4).
 *   - Downshift #2: al_ewma < 1.65 for >= 3 consecutive verify steps ->
 *       keep use_tree = false and cap K = min(user_K, 2).
 *   - Upshift (hysteresis):
 *       * Linear K=2 sustaining al_ewma >= 2.20 for >= 2 steps -> linear K=min(user_K, 4).
 *       * Linear K=4 sustaining al_ewma >= 3.10 for >= 2 steps -> restore user_K + user_tree.
 *   - Cleanly composes with stricter external caps (e.g. 8 GB UFS-spill adapt_8gb)
 *     via min(ext_k, adapt_al_k), never overriding a stricter cap.
 */
#ifndef Q4_ADAPTIVE_SPEC_H
#define Q4_ADAPTIVE_SPEC_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Pure-math controller thresholds & hysteresis constants ---- */
#define Q4_ADAPT_AL_EWMA_ALPHA           0.40f /* Fast-reacting EWMA alpha */
#define Q4_ADAPT_AL_DOWN1_THRESH         2.25f /* Full -> Linear K<=4, tree off */
#define Q4_ADAPT_AL_DOWN1_STREAK         2u    /* >= 2 consecutive verify steps */
#define Q4_ADAPT_AL_DOWN2_THRESH         1.65f /* Linear K<=4 -> Linear K<=2 */
#define Q4_ADAPT_AL_DOWN2_STREAK         3u    /* >= 3 consecutive verify steps */
#define Q4_ADAPT_AL_UP_K2_TO_K4_THRESH   2.20f /* Linear K<=2 -> Linear K<=4 */
#define Q4_ADAPT_AL_UP_K2_TO_K4_STREAK   2u    /* >= 2 consecutive verify steps */
#define Q4_ADAPT_AL_UP_K4_TO_FULL_THRESH 3.10f /* Linear K<=4 -> user_K + user_tree */
#define Q4_ADAPT_AL_UP_K4_TO_FULL_STREAK 2u    /* >= 2 consecutive verify steps */
#define Q4_ADAPT_AL_TIER1_MAX_K          4u
#define Q4_ADAPT_AL_TIER2_MAX_K          2u

typedef enum q4_adaptive_spec_tier {
    Q4_ADAPT_SPEC_TIER_FULL    = 0u, /* K = user_k,         use_tree = user_tree */
    Q4_ADAPT_SPEC_TIER_LINEAR4 = 1u, /* K = min(user_k, 4), use_tree = false     */
    Q4_ADAPT_SPEC_TIER_LINEAR2 = 2u  /* K = min(user_k, 2), use_tree = false     */
} q4_adaptive_spec_tier_t;

typedef struct q4_adaptive_spec {
    bool     enabled;        /* false when opted out (Q4_ADAPTIVE_SPEC=0 / --no-adaptive-spec) */
    bool     user_tree;      /* caller/default requested Astra-Tree / draft-tree */
    bool     use_tree;       /* current effective tree verification toggle */
    bool     has_full_tier;  /* true iff Tier 0 strictly differs from Tier 1 */
    bool     has_ewma;       /* true after first verify step observation */
    uint32_t user_k;         /* requested verify batch K (= 1 + draft_n, >= 1) */
    uint32_t eff_k;          /* current effective verify batch K cap */
    uint32_t tier;           /* q4_adaptive_spec_tier_t */
    float    al_ewma;        /* EWMA of step acceptance length (tokens/step) */
    float    ema_acc;        /* truncated-geometric EWMA numerator (accepted drafts) */
    float    ema_trials;     /* truncated-geometric EWMA denominator (Bernoulli trials) */
    uint32_t down1_streak;   /* consecutive steps with al_ewma < 2.25 in TIER_FULL */
    uint32_t down2_streak;   /* consecutive steps with al_ewma < 1.65 in TIER_LINEAR4 */
    uint32_t up_streak;      /* consecutive steps meeting active tier upshift threshold */
    uint64_t steps;          /* total verify steps observed */
    uint64_t downshifts;     /* total downshift transitions */
    uint64_t upshifts;       /* total upshift transitions */
    uint64_t tree_off_steps; /* verify steps executed with user_tree && !use_tree */
} q4_adaptive_spec_t;

static inline bool q4_adaptive_spec_parse_env_val(const char *val) {
    if (!val || !val[0]) return true; /* default: enabled */
    if (strcmp(val, "0") == 0 ||
        strcmp(val, "off") == 0 || strcmp(val, "OFF") == 0 ||
        strcmp(val, "false") == 0 || strcmp(val, "FALSE") == 0 ||
        strcmp(val, "no") == 0 || strcmp(val, "NO") == 0) {
        return false;
    }
    return true;
}

static inline bool q4_adaptive_spec_env_enabled(void) {
    return q4_adaptive_spec_parse_env_val(getenv("Q4_ADAPTIVE_SPEC"));
}

static inline float q4_adaptive_spec_powf_u32(float base, uint32_t exp) {
    float res = 1.0f;
    float b = base;
    uint32_t e = exp;
    while (e > 0u) {
        if (e & 1u) res *= b;
        b *= b;
        e >>= 1u;
    }
    return res;
}

static inline void q4_adaptive_spec_init(q4_adaptive_spec_t *c,
                                         uint32_t user_k,
                                         bool user_tree,
                                         bool enabled) {
    if (!c) return;
    memset(c, 0, sizeof(*c));
    if (user_k == 0u) user_k = 1u;

    c->user_k        = user_k;
    c->user_tree     = (user_k >= 2u) && user_tree;
    c->enabled       = enabled;
    c->has_full_tier = (user_k > Q4_ADAPT_AL_TIER1_MAX_K) || c->user_tree;
    c->al_ewma       = (float)user_k;

    if (!enabled) {
        c->tier     = Q4_ADAPT_SPEC_TIER_FULL;
        c->eff_k    = user_k;
        c->use_tree = c->user_tree;
    } else if (user_k <= Q4_ADAPT_AL_TIER2_MAX_K && !c->user_tree) {
        c->tier     = Q4_ADAPT_SPEC_TIER_LINEAR2;
        c->eff_k    = user_k;
        c->use_tree = false;
    } else if (c->has_full_tier) {
        c->tier     = Q4_ADAPT_SPEC_TIER_FULL;
        c->eff_k    = user_k;
        c->use_tree = c->user_tree;
    } else {
        c->tier     = Q4_ADAPT_SPEC_TIER_LINEAR4;
        c->eff_k    = user_k;
        c->use_tree = false;
    }
}

static inline void q4_adaptive_spec_reset(q4_adaptive_spec_t *c) {
    if (!c) return;
    q4_adaptive_spec_init(c, c->user_k, c->user_tree, c->enabled);
}

static inline uint32_t q4_adaptive_spec_current_k(const q4_adaptive_spec_t *c) {
    if (!c) return 1u;
    return c->enabled ? c->eff_k : c->user_k;
}

static inline bool q4_adaptive_spec_use_tree(const q4_adaptive_spec_t *c) {
    if (!c) return false;
    return c->enabled ? c->use_tree : c->user_tree;
}

/* Compose adaptive-AL cap with an external K cap (e.g. 8 GB UFS-spill adapt_8gb):
 * always returns min(ext_k, adapt_al_k) and never overrides a stricter cap. */
static inline uint32_t q4_adaptive_spec_compose_k(const q4_adaptive_spec_t *c,
                                                  uint32_t ext_k,
                                                  bool *out_use_tree) {
    if (!c) {
        if (out_use_tree) *out_use_tree = false;
        return ext_k;
    }
    const uint32_t al_k = q4_adaptive_spec_current_k(c);
    const uint32_t eff  = (ext_k < al_k) ? ext_k : al_k;
    bool tree = q4_adaptive_spec_use_tree(c);
    if (eff <= Q4_ADAPT_AL_TIER2_MAX_K) {
        tree = false; /* K<=2 has at most 1 draft child -> strictly linear */
    }
    if (out_use_tree) *out_use_tree = tree;
    return eff;
}

static inline uint32_t q4_adaptive_spec_update_ewma(q4_adaptive_spec_t *c,
                                                    float sample_al) {
    if (!c) return 1u;
    if (!c->enabled) return c->user_k;

    if (!isfinite(sample_al) || sample_al < 1.0f) sample_al = 1.0f;
    const float hi_cap = (c->user_k > 16u) ? (float)c->user_k : 16.0f;
    if (sample_al > hi_cap) sample_al = hi_cap;

    /* Count telemetry for the verify step that just executed */
    c->steps++;
    if (c->user_tree && !c->use_tree) {
        c->tree_off_steps++;
    }

    if (!c->has_ewma) {
        c->al_ewma  = sample_al;
        c->has_ewma = true;
    } else {
        c->al_ewma = (1.0f - Q4_ADAPT_AL_EWMA_ALPHA) * c->al_ewma
                   + Q4_ADAPT_AL_EWMA_ALPHA * sample_al;
    }

    if (c->tier == Q4_ADAPT_SPEC_TIER_FULL) {
        c->down2_streak = 0u;
        c->up_streak    = 0u;
        if (c->al_ewma < Q4_ADAPT_AL_DOWN1_THRESH) {
            c->down1_streak++;
            if (c->down1_streak >= Q4_ADAPT_AL_DOWN1_STREAK) {
                if (c->user_k <= Q4_ADAPT_AL_TIER2_MAX_K) {
                    if (c->use_tree) {
                        c->tier         = Q4_ADAPT_SPEC_TIER_LINEAR2;
                        c->eff_k        = c->user_k;
                        c->use_tree     = false;
                        c->down1_streak = 0u;
                        c->downshifts++;
                    }
                } else {
                    const uint32_t k1 = (c->user_k < Q4_ADAPT_AL_TIER1_MAX_K)
                                      ? c->user_k : Q4_ADAPT_AL_TIER1_MAX_K;
                    c->tier         = Q4_ADAPT_SPEC_TIER_LINEAR4;
                    c->eff_k        = k1;
                    c->use_tree     = false;
                    c->down1_streak = 0u;
                    c->down2_streak = 0u;
                    c->up_streak    = 0u;
                    c->downshifts++;
                }
            }
        } else {
            c->down1_streak = 0u;
        }
    } else if (c->tier == Q4_ADAPT_SPEC_TIER_LINEAR4) {
        c->down1_streak = 0u;
        if (c->al_ewma < Q4_ADAPT_AL_DOWN2_THRESH) {
            c->up_streak = 0u;
            if (c->eff_k > Q4_ADAPT_AL_TIER2_MAX_K) {
                c->down2_streak++;
                if (c->down2_streak >= Q4_ADAPT_AL_DOWN2_STREAK) {
                    const uint32_t k2 = (c->user_k < Q4_ADAPT_AL_TIER2_MAX_K)
                                      ? c->user_k : Q4_ADAPT_AL_TIER2_MAX_K;
                    c->tier         = Q4_ADAPT_SPEC_TIER_LINEAR2;
                    c->eff_k        = k2;
                    c->use_tree     = false;
                    c->down2_streak = 0u;
                    c->up_streak    = 0u;
                    c->downshifts++;
                }
            }
        } else if (c->has_full_tier && c->al_ewma >= Q4_ADAPT_AL_UP_K4_TO_FULL_THRESH) {
            c->down2_streak = 0u;
            c->up_streak++;
            if (c->up_streak >= Q4_ADAPT_AL_UP_K4_TO_FULL_STREAK) {
                c->tier         = Q4_ADAPT_SPEC_TIER_FULL;
                c->eff_k        = c->user_k;
                c->use_tree     = c->user_tree;
                c->down1_streak = 0u;
                c->down2_streak = 0u;
                c->up_streak    = 0u;
                c->upshifts++;
            }
        } else {
            c->down2_streak = 0u;
            c->up_streak    = 0u;
        }
    } else {
        /* Q4_ADAPT_SPEC_TIER_LINEAR2 */
        c->down1_streak = 0u;
        c->down2_streak = 0u;
        if (c->user_k > Q4_ADAPT_AL_TIER2_MAX_K) {
            if (c->al_ewma >= Q4_ADAPT_AL_UP_K2_TO_K4_THRESH) {
                c->up_streak++;
                if (c->up_streak >= Q4_ADAPT_AL_UP_K2_TO_K4_STREAK) {
                    const uint32_t k1 = (c->user_k < Q4_ADAPT_AL_TIER1_MAX_K)
                                      ? c->user_k : Q4_ADAPT_AL_TIER1_MAX_K;
                    c->tier         = Q4_ADAPT_SPEC_TIER_LINEAR4;
                    c->eff_k        = k1;
                    c->use_tree     = false;
                    c->up_streak    = 0u;
                    c->down2_streak = 0u;
                    c->upshifts++;
                }
            } else {
                c->up_streak = 0u;
            }
        } else if (c->has_full_tier) {
            if (c->al_ewma >= Q4_ADAPT_AL_UP_K4_TO_FULL_THRESH) {
                c->up_streak++;
                if (c->up_streak >= Q4_ADAPT_AL_UP_K4_TO_FULL_STREAK) {
                    c->tier      = Q4_ADAPT_SPEC_TIER_FULL;
                    c->eff_k     = c->user_k;
                    c->use_tree  = c->user_tree;
                    c->up_streak = 0u;
                    c->upshifts++;
                }
            } else {
                c->up_streak = 0u;
            }
        }
    }

    return c->eff_k;
}

/* Observe realized step acceptance length directly (tokens emitted in step, 1..K+1). */
static inline uint32_t q4_adaptive_spec_observe_al(q4_adaptive_spec_t *c,
                                                   float step_al) {
    return q4_adaptive_spec_update_ewma(c, step_al);
}

/* Observe a live speculative verify step with `actual_dn` drafted tokens and
 * `accepted_drafts` accepted draft tokens (0..actual_dn).
 * Uses unbiased truncated-geometric per-token acceptance probability p_hat to
 * unbias right-censored saturation (accepted_drafts == actual_dn) when capped
 * below user_k so K=2 (dn=1) and K=4 (dn=3) can cleanly detect high-AL recovery! */
static inline uint32_t q4_adaptive_spec_observe_step(q4_adaptive_spec_t *c,
                                                     uint32_t actual_dn,
                                                     uint32_t accepted_drafts) {
    if (!c) return 1u;
    if (!c->enabled) return c->user_k;
    if (actual_dn == 0u) return c->eff_k;
    if (accepted_drafts > actual_dn) accepted_drafts = actual_dn;

    const uint32_t n_trials = (accepted_drafts < actual_dn)
                            ? (accepted_drafts + 1u) : actual_dn;
    if (!c->has_ewma) {
        c->ema_acc    = (float)accepted_drafts;
        c->ema_trials = (float)n_trials;
    } else {
        c->ema_acc    = (1.0f - Q4_ADAPT_AL_EWMA_ALPHA) * c->ema_acc
                      + Q4_ADAPT_AL_EWMA_ALPHA * (float)accepted_drafts;
        c->ema_trials = (1.0f - Q4_ADAPT_AL_EWMA_ALPHA) * c->ema_trials
                      + Q4_ADAPT_AL_EWMA_ALPHA * (float)n_trials;
    }

    float p_hat = (c->ema_trials > 1e-6f) ? (c->ema_acc / c->ema_trials) : 0.0f;
    if (!isfinite(p_hat) || p_hat < 0.0f) p_hat = 0.0f;
    if (p_hat > 0.96f) p_hat = 0.96f;

    float sample_al = 1.0f + (float)accepted_drafts;
    if (accepted_drafts == actual_dn &&
        (actual_dn + 1u) < c->user_k) {
        const float p_pow = q4_adaptive_spec_powf_u32(p_hat, c->user_k);
        float proj_al = (p_hat >= 0.995f)
                      ? (float)c->user_k
                      : ((1.0f - p_pow) / (1.0f - p_hat));
        if (!isfinite(proj_al)) proj_al = sample_al;
        if (proj_al > (float)c->user_k) proj_al = (float)c->user_k;
        if (proj_al > sample_al) sample_al = proj_al;
    }

    return q4_adaptive_spec_update_ewma(c, sample_al);
}

static inline int q4_adaptive_spec_format_summary(const q4_adaptive_spec_t *c,
                                                  char *buf,
                                                  size_t cap) {
    if (!c || !buf || cap == 0u) return -1;
    return snprintf(buf, cap,
                    "adaptive_spec: downshifts=%llu upshifts=%llu tree_off_steps=%llu final_k=%u",
                    (unsigned long long)c->downshifts,
                    (unsigned long long)c->upshifts,
                    (unsigned long long)c->tree_off_steps,
                    q4_adaptive_spec_current_k(c));
}

#ifdef __cplusplus
}
#endif

#endif /* Q4_ADAPTIVE_SPEC_H */
