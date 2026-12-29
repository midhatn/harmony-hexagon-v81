/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_adaptive_spec.h - Pure-math EWMA acceptance-length (AL) dynamic K,
 *                      Astra-Tree auto-throttling, real-cost k=0 neural-bypass
 *                      contraction with exponential 8->16 anti-lock-in re-probes,
 *                      EMA-isolated k=0 SAM/N-gram fallback gating, and
 *                      Schmitt-trigger MoE hit-rate conf-cutoff hysteresis.
 *
 * Pure cost & acceptance math (zero language/UTF-8/prompt hardcodes):
 *   1. High-AL streams (e.g. Code AL>=3, p_geo>=0.72) stay 100% at user_K + user_tree
 *      with 0 downshifts and 0 SAM fallback preemption.
 *   2. Downshift #1: al_ewma < 2.25 for >= 2 consecutive verify steps ->
 *        disable tree (use_tree = false, linear chain) and cap K = min(user_K, 4).
 *   3. Downshift #2: al_ewma < 1.65 for >= 3 consecutive verify steps ->
 *        keep use_tree = false and cap K = min(user_K, 2).
 *   4. Real-cost k=0 neural bypass (MobiInfer #364/#382/#437):
 *        tracks live t_draft_ms_ema + per-K obs_comp_ms_ema[0..3]. When real
 *        ms/tok at linear K<=4 loses to K=1 (k=0) for >= 2 consecutive neural
 *        steps, contracts smoothly to k=0 (eff_k=1, ndraft=0: skips DFlash2
 *        draft & double-pass GDN verify/commit) with exponential 8->16 step
 *        anti-lock-in re-probes so low-AL -> high-AL transitions rapidly recover
 *        to K=4 -> K=8 + Astra-Tree.
 *   5. Zero-cost <20 us SAM/N-gram fallback during k=0 (MobiInfer #389/#431):
 *        allowed only while k=0 bypass is active and !is_neural_hot (p_geo < 0.72),
 *        strictly isolated from neural AL/p_geo/timing EWMAs.
 *   6. Schmitt-trigger MoE hit-rate conf-cutoff gate (MobiInfer #553):
 *        engages draft confidence cutoff (min_p=0.25, min_cum=0.15) when decode
 *        MoE cache hit rate <= 91% and bypasses it when >= 94%.
 *   7. Cleanly composes with stricter external caps (e.g. 8 GB UFS-spill adapt_8gb)
 *      via min(ext_k, adapt_al_k), never overriding a stricter cap.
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
#define Q4_ADAPT_AL_EWMA_ALPHA           0.40f /* Fast-reacting AL EWMA alpha */
#define Q4_ADAPT_TIMING_EWMA_ALPHA       0.30f /* Wall-clock ms EWMA alpha */
#define Q4_ADAPT_HIT_EWMA_ALPHA          0.35f /* Decode cache hit-rate EWMA alpha */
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

/* Real-cost k=0 neural-bypass & exponential 8->16 anti-lock-in re-probe constants */
#define Q4_ADAPT_K0_LOSE_MARGIN          1.02f /* Contract to k=0 when spec ms/tok > 1.02 * t_k1 */
#define Q4_ADAPT_K0_LOSE_STREAK          2u    /* >= 2 consecutive losing neural steps */
#define Q4_ADAPT_K0_RECOVER_MARGIN       0.98f /* Re-probe succeeds when spec ms/tok <= 0.98 * t_k1 */
#define Q4_ADAPT_K0_MIN_VALID_MS         0.05f /* Ignore sub-50us synthetic clocks for cost bypass */
#define Q4_ADAPT_K0_PROBE_MIN            8u    /* Initial re-probe interval (steps) */
#define Q4_ADAPT_K0_PROBE_MAX            16u   /* Exponential cap 8 -> 16 (anti-lock-in, #437) */

/* Neural-hot guard for zero-cost k=0 SAM/N-gram fallback (MobiInfer #389/#431) */
#define Q4_ADAPT_NEURAL_HOT_P_GEO        0.72f /* Keep pure DFlash2 untouched when p_geo >= 0.72 */
#define Q4_ADAPT_K0_SAM_MAX_DRAFT        4u    /* Cap zero-cost SAM fallback at K<=5 (dn<=4) */
#define Q4_ADAPT_K0_SAM_MIN_MATCH        3u    /* Min suffix match len during k=0 bypass */

/* Schmitt-trigger MoE hit-rate hysteresis gate for conf-cutoff (MobiInfer #553) */
#define Q4_ADAPT_CONF_HIT_ON_PCT         91.0f /* Engage conf-cutoff when hit_rate <= 91% */
#define Q4_ADAPT_CONF_HIT_OFF_PCT        94.0f /* Bypass conf-cutoff when hit_rate >= 94% */
#define Q4_ADAPT_CONF_MIN_P              0.25f /* Per-slot minimum draft top-1 confidence */
#define Q4_ADAPT_CONF_MIN_CUM            0.15f /* Cumulative prefix reach floor */

/* Opt-in DSP DFlash2 block-shrink bit (cmd->arg[7] bit 3, PR #278):
 * when set and 1 <= ndraft < 7, DSP runs B = ndraft + 1 (1.62x faster at B=4,
 * 2.04x faster at B=2); ndraft >= 7 stays bit-exact B=8. Opt out via Q4_DF2_SHRINK_B=0. */
#ifndef Q4_DF2_ARG7_SHRINK_B
#define Q4_DF2_ARG7_SHRINK_B             (1ULL << 3)
#endif
#define Q4_ADAPT_DF2_SHRINK_MAX_NDRAFT   7u

typedef enum q4_adaptive_spec_tier {
    Q4_ADAPT_SPEC_TIER_FULL    = 0u, /* K = user_k,         use_tree = user_tree */
    Q4_ADAPT_SPEC_TIER_LINEAR4 = 1u, /* K = min(user_k, 4), use_tree = false     */
    Q4_ADAPT_SPEC_TIER_LINEAR2 = 2u, /* K = min(user_k, 2), use_tree = false     */
    Q4_ADAPT_SPEC_TIER_BYPASS0 = 3u  /* K = 1 (ndraft = 0): neural bypass + SAM fallback */
} q4_adaptive_spec_tier_t;

typedef struct q4_adaptive_spec {
    bool     enabled;        /* false when opted out (Q4_ADAPTIVE_SPEC=0 / --no-adaptive-spec) */
    bool     user_tree;      /* caller/default requested Astra-Tree / draft-tree */
    bool     use_tree;       /* current effective tree verification toggle */
    bool     has_full_tier;  /* true iff Tier 0 strictly differs from Tier 1 */
    bool     has_ewma;       /* true after first neural verify step observation */
    uint32_t user_k;         /* requested verify batch K (= 1 + draft_n, >= 1) */
    uint32_t eff_k;          /* current effective verify batch K cap */
    uint32_t tier;           /* q4_adaptive_spec_tier_t */
    float    al_ewma;        /* EWMA of step acceptance length (tokens/step) */
    float    ema_acc;        /* truncated-geometric EWMA numerator (accepted drafts) */
    float    ema_trials;     /* truncated-geometric EWMA denominator (Bernoulli trials) */
    uint32_t down1_streak;   /* consecutive steps with al_ewma < 2.25 in TIER_FULL */
    uint32_t down2_streak;   /* consecutive steps with al_ewma < 1.65 in TIER_LINEAR4 */
    uint32_t up_streak;      /* consecutive steps meeting active tier upshift threshold */
    uint64_t steps;          /* total neural verify steps observed */
    uint64_t downshifts;     /* total downshift transitions */
    uint64_t upshifts;       /* total upshift transitions */
    uint64_t tree_off_steps; /* verify steps executed with user_tree && !use_tree */

    /* Real-cost k=0 contraction & exponential 8->16 re-probe state */
    float    t_draft_ms_ema;      /* EWMA of neural draft time (ms) */
    uint32_t t_draft_samples;
    float    obs_comp_ms_ema[4];  /* Per-K verify/AR compute+IO EWMA: [0]=K1, [1]=K2, [2]=K3..4, [3]=K>=5 */
    uint32_t obs_comp_samples[4];
    uint32_t k0_lose_streak;      /* consecutive neural steps losing to K=1 wall-clock ms/tok */
    uint32_t k0_probe_interval;   /* current exponential re-probe interval: 8 -> 16 */
    uint32_t k0_ar_steps_since_probe;
    bool     k0_reprobe_pending;
    uint64_t k0_entries;          /* times contracted into k=0 neural bypass */
    uint64_t k0_bypass_steps;     /* pure K=1 AR steps executed while in k=0 bypass */
    uint64_t k0_reprobes;         /* scheduled neural re-probe steps executed */
    uint64_t k0_reprobe_recoveries; /* re-probes that exited k=0 back to neural spec */
    uint64_t k0_sam_fb_steps;     /* zero-cost SAM/N-gram fallback steps during k=0 */
    uint64_t k0_sam_fb_accepted;  /* accepted draft tokens from zero-cost k=0 SAM fallback */

    /* Schmitt-trigger MoE hit-rate hysteresis gate for conf-cutoff (MobiInfer #553) */
    float    hit_rate_ewma;       /* Smoothed decode MoE cache hit rate [0..100], <0 = unmeasured */
    bool     has_hit_rate;
    bool     conf_cutoff_active;  /* ON <= 91%, OFF >= 94%, hold in (91%, 94%) */
    uint64_t conf_cutoff_trims;   /* draft steps pruned by conf-cutoff */
    uint64_t conf_cutoff_tokens_trimmed;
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

static inline bool q4_df2_shrink_b_env_enabled(void) {
    return q4_adaptive_spec_parse_env_val(getenv("Q4_DF2_SHRINK_B"));
}

static inline uint64_t q4_df2_shrink_b_arg7_bit(uint32_t ndraft, bool enabled) {
    return (enabled && ndraft >= 1u && ndraft < Q4_ADAPT_DF2_SHRINK_MAX_NDRAFT)
         ? Q4_DF2_ARG7_SHRINK_B : 0ULL;
}

#define Q4_DF2_FULL_B8_MIN_POS 4096u

static inline uint64_t q4_df2_shrink_b_arg7_for_ndraft(uint32_t ndraft) {
    return q4_df2_shrink_b_arg7_bit(ndraft, q4_df2_shrink_b_env_enabled());
}

/* =========================================================================
 * v4.1 Sink-Preserving DFlash2 KV Ring Policy (16 BOS Sinks + 8 GB W=1024 Fallback)
 *   - Default 12/16 GB: W=2048, n_sinks=16 -> ring_cap=2064 (10.08 MiB)
 *   - Default  8 GB:    W=1024, n_sinks=16 -> ring_cap=1040 ( 5.08 MiB, -4.92 MiB vs 2048)
 *   - Env overrides:
 *       Q4_DF2_KV_SINKS  = 0|off (legacy un-sinked opt-out) | 1..64 (default 16)
 *       Q4_DF2_KV_WINDOW = 1024 | 2048 (default auto by RAM budget)
 * ========================================================================= */
#ifndef Q4_DF_SINK_TOKENS_DEFAULT
#define Q4_DF_SINK_TOKENS_DEFAULT     16u
#endif
#ifndef Q4_DF_SINK_TOKENS_MAX
#define Q4_DF_SINK_TOKENS_MAX         64u
#endif
#ifndef Q4_DF_SLIDING_WINDOW_DEFAULT
#define Q4_DF_SLIDING_WINDOW_DEFAULT  2048u
#endif
#ifndef Q4_DF_SLIDING_WINDOW_8GB
#define Q4_DF_SLIDING_WINDOW_8GB      1024u
#endif
#ifndef Q4_DF_RING_SIZE_DEFAULT
#define Q4_DF_RING_SIZE_DEFAULT       2064u
#endif
#ifndef Q4_DF_RING_SIZE_8GB
#define Q4_DF_RING_SIZE_8GB           1040u
#endif
#ifndef Q4_DF_KV_CFG_MAGIC
#define Q4_DF_KV_CFG_MAGIC            0x4B563451u
#endif
#ifndef Q4_DF_KV_CFG_FLAG_NO_SINKS
#define Q4_DF_KV_CFG_FLAG_NO_SINKS    (1u << 0)
#endif
#ifndef Q4_DF_KV_CFG_FLAG_WIN_1024
#define Q4_DF_KV_CFG_FLAG_WIN_1024    (1u << 1)
#endif

typedef struct q4_df2_kv_ring_policy {
    uint32_t sliding_window; /* 2048 (12/16 GB) or 1024 (8 GB memory-pressure fallback) */
    uint32_t n_sinks;        /* 16 default BOS sinks, 0 when Q4_DF2_KV_SINKS=0 */
    uint32_t ring_cap;       /* 2064 (10.08 MiB) or 1040 (5.08 MiB) */
    uint8_t  flags;          /* Q4_DF_KV_CFG_FLAG_* */
    uint64_t packed_cfg;     /* Packed word for q4_state_desc_t.df_conv_state_vaddr */
    uint64_t kv_ring_bytes;  /* Exact [5, 2, ring_cap, 2, 128] FP16 bytes */
} q4_df2_kv_ring_policy_t;

static inline q4_df2_kv_ring_policy_t q4_df2_resolve_kv_ring_policy(
    uint32_t ram_budget_mb,
    uint32_t sys_mem_total_mb,
    const char *env_window,
    const char *env_sinks)
{
    q4_df2_kv_ring_policy_t pol;
    memset(&pol, 0, sizeof(pol));

    /* 1. Sliding window W: default 1024 under 8 GB memory budget (<=3072 MiB or <=9216 MiB total RAM),
     *    2048 on 12 GB / 16 GB+. Explicit Q4_DF2_KV_WINDOW=1024|2048 overrides auto-selection. */
    const bool is_8gb_tier = (ram_budget_mb > 0u && ram_budget_mb <= 3072u) ||
                             (ram_budget_mb == 0u && sys_mem_total_mb > 0u && sys_mem_total_mb <= 9216u);
    uint32_t win = is_8gb_tier ? Q4_DF_SLIDING_WINDOW_8GB : Q4_DF_SLIDING_WINDOW_DEFAULT;
    if (env_window && env_window[0]) {
        char *endp = NULL;
        unsigned long parsed = strtoul(env_window, &endp, 10);
        if (endp && endp != env_window && *endp == '\0') {
            if (parsed <= (unsigned long)Q4_DF_SLIDING_WINDOW_8GB && parsed >= 256ul) {
                win = Q4_DF_SLIDING_WINDOW_8GB;
            } else if (parsed >= (unsigned long)Q4_DF_SLIDING_WINDOW_DEFAULT) {
                win = Q4_DF_SLIDING_WINDOW_DEFAULT;
            }
        }
    }

    /* 2. BOS sinks: default 16; Q4_DF2_KV_SINKS=0/off/false disables sinks (legacy ring opt-out). */
    uint32_t sinks = Q4_DF_SINK_TOKENS_DEFAULT;
    uint8_t  flags = (win <= Q4_DF_SLIDING_WINDOW_8GB) ? Q4_DF_KV_CFG_FLAG_WIN_1024 : 0u;
    if (env_sinks && env_sinks[0]) {
        if (!q4_adaptive_spec_parse_env_val(env_sinks)) {
            sinks = 0u;
            flags |= Q4_DF_KV_CFG_FLAG_NO_SINKS;
        } else {
            char *endp = NULL;
            unsigned long parsed = strtoul(env_sinks, &endp, 10);
            if (endp && endp != env_sinks && *endp == '\0') {
                if (parsed == 0ul) {
                    sinks = 0u;
                    flags |= Q4_DF_KV_CFG_FLAG_NO_SINKS;
                } else {
                    if (parsed > (unsigned long)Q4_DF_SINK_TOKENS_MAX) {
                        parsed = (unsigned long)Q4_DF_SINK_TOKENS_MAX;
                    }
                    sinks = (uint32_t)parsed;
                }
            }
        }
    }

    /* 3. Ring slot capacity: W + max(sinks, 16) clamped to <= Q4_DF_RING_SIZE_DEFAULT (2064).
     *    12/16 GB (W=2048, sinks=16) -> 2064 slots = 10.08 MiB.
     *     8 GB    (W=1024, sinks=16) -> 1040 slots =  5.08 MiB (-4.92 MiB vs 2048). */
    const uint32_t pad = (sinks > 0u) ? sinks : Q4_DF_SINK_TOKENS_DEFAULT;
    uint32_t cap = win + pad;
    if (cap > Q4_DF_RING_SIZE_DEFAULT) cap = Q4_DF_RING_SIZE_DEFAULT;
    if (sinks > 0u && sinks < cap && win > cap - sinks) {
        win = cap - sinks;
    }

    pol.sliding_window = win;
    pol.n_sinks        = sinks;
    pol.ring_cap       = cap;
    pol.flags          = flags;
    pol.packed_cfg     = ((uint64_t)Q4_DF_KV_CFG_MAGIC << 32)
                       | ((uint64_t)(uint16_t)cap << 16)
                       | ((uint64_t)(uint8_t)sinks << 8)
                       | (uint64_t)flags;
    pol.kv_ring_bytes  = (uint64_t)5ULL * 2ULL * (uint64_t)cap * 2ULL * 128ULL * 2ULL;
    return pol;
}

static inline q4_df2_kv_ring_policy_t q4_df2_resolve_kv_ring_policy_env(
    uint32_t ram_budget_mb,
    uint32_t sys_mem_total_mb)
{
    return q4_df2_resolve_kv_ring_policy(ram_budget_mb, sys_mem_total_mb,
                                         getenv("Q4_DF2_KV_WINDOW"),
                                         getenv("Q4_DF2_KV_SINKS"));
}

/* Wave C1 (v4.2.1): Re-enable Q4_DF2_ARG7_SHRINK_B on 8 GB UFS spill when K_v < 8
 * (anchor_pos < 4096) so DFlash-2 cuts draft compute ~45% at K=2..4 while keeping the
 * deep-context (>= 4096) full-B=8 geometry guard and explicit Q4_DF2_SHRINK_B=0/1 overrides. */
static inline uint64_t q4_df2_shrink_b_arg7_for_ctx(uint32_t ndraft,
                                                    uint32_t anchor_pos,
                                                    bool ufs_spill_active) {
    const char *env = getenv("Q4_DF2_SHRINK_B");
    if (env && env[0]) {
        return q4_df2_shrink_b_arg7_bit(ndraft, q4_adaptive_spec_parse_env_val(env));
    }
    (void)ufs_spill_active;
    if (anchor_pos >= Q4_DF2_FULL_B8_MIN_POS) {
        return 0ULL;
    }
    return q4_df2_shrink_b_arg7_bit(ndraft, true);
}

/* Compute decode-delta MoE cache hit rate strictly from lookups after prefill.
 * Returns -1.0 when turn_lookups <= *io_prev_lookups (e.g. Decode Step 0 right after
 * prefill before any decode forward pass) so prefill hit rate never seeds conf-cutoff. */
static inline double q4_adaptive_spec_decode_delta_hit_pct(uint64_t turn_lookups,
                                                           uint64_t turn_hits,
                                                           uint64_t *io_prev_lookups,
                                                           uint64_t *io_prev_hits) {
    if (!io_prev_lookups || !io_prev_hits) return -1.0;
    if (turn_lookups <= *io_prev_lookups) return -1.0;
    const uint64_t d_l = turn_lookups - *io_prev_lookups;
    const uint64_t d_h = (turn_hits >= *io_prev_hits) ? (turn_hits - *io_prev_hits) : 0ULL;
    *io_prev_lookups = turn_lookups;
    *io_prev_hits    = turn_hits;
    double pct = 100.0 * (double)d_h / (double)d_l;
    if (!isfinite(pct) || pct < 0.0) pct = 0.0;
    if (pct > 100.0) pct = 100.0;
    return pct;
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

static inline uint32_t q4_adaptive_spec_comp_bucket(uint32_t k) {
    if (k <= 1u) return 0u;
    if (k == 2u) return 1u;
    if (k <= 4u) return 2u;
    return 3u;
}

static inline void q4_adaptive_spec_init(q4_adaptive_spec_t *c,
                                         uint32_t user_k,
                                         bool user_tree,
                                         bool enabled) {
    if (!c) return;
    memset(c, 0, sizeof(*c));
    if (user_k == 0u) user_k = 1u;

    c->user_k            = user_k;
    c->user_tree         = (user_k >= 2u) && user_tree;
    c->enabled           = enabled;
    c->has_full_tier     = (user_k > Q4_ADAPT_AL_TIER1_MAX_K) || c->user_tree;
    c->al_ewma           = (float)user_k;
    c->k0_probe_interval = Q4_ADAPT_K0_PROBE_MIN;
    c->hit_rate_ewma     = -1.0f;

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

static inline uint32_t q4_adaptive_spec_reprobe_k(const q4_adaptive_spec_t *c) {
    if (!c || c->user_k <= 1u) return 1u;
    return (c->user_k < Q4_ADAPT_AL_TIER1_MAX_K) ? c->user_k : Q4_ADAPT_AL_TIER1_MAX_K;
}

static inline uint32_t q4_adaptive_spec_current_k(const q4_adaptive_spec_t *c) {
    if (!c) return 1u;
    if (!c->enabled) return c->user_k;
    if (c->tier == Q4_ADAPT_SPEC_TIER_BYPASS0 && c->k0_reprobe_pending) {
        return q4_adaptive_spec_reprobe_k(c);
    }
    return c->eff_k;
}

static inline bool q4_adaptive_spec_use_tree(const q4_adaptive_spec_t *c) {
    if (!c) return false;
    if (!c->enabled) return c->user_tree;
    if (c->tier == Q4_ADAPT_SPEC_TIER_BYPASS0) return false;
    return c->use_tree;
}

/* True when neural DFlash2 is currently bypassed (k=0) and not on a scheduled re-probe. */
static inline bool q4_adaptive_spec_is_k0_bypass(const q4_adaptive_spec_t *c) {
    if (!c || !c->enabled) return false;
    return (c->tier == Q4_ADAPT_SPEC_TIER_BYPASS0 && !c->k0_reprobe_pending);
}

/* Bayesian cold-prior shrunk geometric acceptance probability p_geo in [0, 0.99]. */
static inline float q4_adaptive_spec_p_geo(const q4_adaptive_spec_t *c) {
    if (!c || !c->has_ewma) return 0.50f;
    const float prior_w = (c->steps < 4u) ? ((float)(4u - (uint32_t)c->steps) * 0.25f) : 0.0f;
    const float num = c->ema_acc + 0.50f * prior_w;
    const float den = c->ema_trials + prior_w;
    float p = (den > 1e-6f) ? (num / den) : 0.0f;
    if (!isfinite(p) || p < 0.0f) p = 0.0f;
    if (p > 0.99f) p = 0.99f;
    return p;
}

/* True when neural drafter is proven hot (p_geo >= 0.72 after warmup):
 * protects pure DFlash2 K=8 + Astra-Tree from SAM fallback interference (0% Code regression). */
static inline bool q4_adaptive_spec_is_neural_hot(const q4_adaptive_spec_t *c) {
    if (!c || !c->enabled || !c->has_ewma || c->steps < 2u) return false;
    if (q4_adaptive_spec_p_geo(c) >= Q4_ADAPT_NEURAL_HOT_P_GEO) return true;
    return (c->tier == Q4_ADAPT_SPEC_TIER_FULL && c->al_ewma >= 3.0f);
}

/* True when zero-cost <20 us host SAM/N-gram fallback is permitted during k=0 bypass. */
static inline bool q4_adaptive_spec_allow_k0_sam_fallback(const q4_adaptive_spec_t *c) {
    return q4_adaptive_spec_is_k0_bypass(c) && !q4_adaptive_spec_is_neural_hot(c);
}

/* Schmitt-trigger MoE cache hit-rate hysteresis gate for conf-cutoff (MobiInfer #553):
 *   - hit_pct < 0 or non-finite -> no cache telemetry (RAM-resident) -> OFF
 *   - hit_rate_ewma <= 91% -> ON
 *   - hit_rate_ewma >= 94% -> OFF
 *   - strictly inside (91%, 94%) -> hold current state (zero oscillation) */
static inline bool q4_adaptive_spec_update_hit_rate(q4_adaptive_spec_t *c,
                                                    double cache_hit_pct) {
    if (!c || !c->enabled) return false;
    if (!isfinite(cache_hit_pct) || cache_hit_pct < 0.0) {
        c->conf_cutoff_active = false;
        return false;
    }
    float h = (float)cache_hit_pct;
    if (h < 0.0f) h = 0.0f;
    if (h > 100.0f) h = 100.0f;

    if (!c->has_hit_rate) {
        c->hit_rate_ewma = h;
        c->has_hit_rate  = true;
    } else {
        c->hit_rate_ewma = (1.0f - Q4_ADAPT_HIT_EWMA_ALPHA) * c->hit_rate_ewma
                         + Q4_ADAPT_HIT_EWMA_ALPHA * h;
    }

    if (c->hit_rate_ewma <= Q4_ADAPT_CONF_HIT_ON_PCT) {
        c->conf_cutoff_active = true;
    } else if (c->hit_rate_ewma >= Q4_ADAPT_CONF_HIT_OFF_PCT) {
        c->conf_cutoff_active = false;
    }
    return c->conf_cutoff_active;
}

/* Causal (zero-lookahead, 100% lossless) draft tail pruning gated by Schmitt trigger.
 * Keeps slot 0 so neural verify still observes acceptance; prunes tail slots d >= 1
 * where p_d < 0.25 or cumulative reach < 0.15 (or after an uncertain slot 0 < 0.25). */
static inline uint32_t q4_adaptive_spec_conf_cutoff_len(q4_adaptive_spec_t *c,
                                                        const float *probs,
                                                        uint32_t n_draft) {
    if (!c || !c->enabled || !c->conf_cutoff_active || !probs || n_draft <= 1u) {
        return n_draft;
    }
    double cum = 1.0;
    uint32_t keep = 0u;
    for (uint32_t d = 0u; d < n_draft; d++) {
        float p = probs[d];
        if (!isfinite(p) || p > 1.0f) p = 1.0f;
        if (p < 0.0f) p = 0.0f;
        cum *= (double)p;
        if (d > 0u && (p < Q4_ADAPT_CONF_MIN_P || cum < (double)Q4_ADAPT_CONF_MIN_CUM)) {
            break;
        }
        keep = d + 1u;
        if (p < Q4_ADAPT_CONF_MIN_P || cum < (double)Q4_ADAPT_CONF_MIN_CUM) {
            break; /* d==0 kept; do not verify speculative descendants of a shaky root */
        }
    }
    if (keep < n_draft) {
        c->conf_cutoff_trims++;
        c->conf_cutoff_tokens_trimmed += (uint64_t)(n_draft - keep);
    }
    return keep;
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

/* Estimate pure K=1 (k=0) single-token wall-clock latency (ms):
 *   - Uses real measured obs_comp_ms_ema[0] once any K=1 step has executed.
 *   - Before the first K=1 step, derives a conservative physics-anchored upper bound
 *     from measured verify compute obs_comp_ms_ema[bucket(cur_k)] and MoE miss rate. */
static inline float q4_adaptive_spec_est_k1_ms(const q4_adaptive_spec_t *c,
                                               uint32_t cur_k) {
    if (!c) return 0.0f;
    if (c->obs_comp_samples[0] > 0u &&
        isfinite(c->obs_comp_ms_ema[0]) &&
        c->obs_comp_ms_ema[0] > Q4_ADAPT_K0_MIN_VALID_MS) {
        return c->obs_comp_ms_ema[0];
    }
    const uint32_t b = q4_adaptive_spec_comp_bucket(cur_k);
    if (b == 0u || c->obs_comp_samples[b] == 0u) return 0.0f;
    const float t_comp = c->obs_comp_ms_ema[b];
    if (!isfinite(t_comp) || t_comp <= Q4_ADAPT_K0_MIN_VALID_MS) return 0.0f;

    float miss = 0.0f;
    if (c->has_hit_rate && isfinite(c->hit_rate_ewma) &&
        c->hit_rate_ewma >= 0.0f && c->hit_rate_ewma <= 100.0f) {
        miss = 1.0f - c->hit_rate_ewma * 0.01f;
    }
    float ratio = 1.25f + 0.90f * miss;
    if (cur_k >= 5u)      ratio = 2.00f + 2.60f * miss;
    else if (cur_k >= 3u) ratio = 1.50f + 1.80f * miss;
    return t_comp / ratio;
}

static inline void q4_adaptive_spec_record_timing(q4_adaptive_spec_t *c,
                                                  uint32_t verify_k,
                                                  float draft_ms,
                                                  float comp_ms) {
    if (!c) return;
    if (isfinite(draft_ms) && draft_ms > 0.0f) {
        c->t_draft_ms_ema = (c->t_draft_samples == 0u)
                          ? draft_ms
                          : ((1.0f - Q4_ADAPT_TIMING_EWMA_ALPHA) * c->t_draft_ms_ema
                             + Q4_ADAPT_TIMING_EWMA_ALPHA * draft_ms);
        c->t_draft_samples++;
    }
    if (isfinite(comp_ms) && comp_ms > 0.0f) {
        const uint32_t b = q4_adaptive_spec_comp_bucket(verify_k);
        c->obs_comp_ms_ema[b] = (c->obs_comp_samples[b] == 0u)
                              ? comp_ms
                              : ((1.0f - Q4_ADAPT_TIMING_EWMA_ALPHA) * c->obs_comp_ms_ema[b]
                                 + Q4_ADAPT_TIMING_EWMA_ALPHA * comp_ms);
        c->obs_comp_samples[b]++;
    }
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
        c->down2_streak   = 0u;
        c->up_streak      = 0u;
        c->k0_lose_streak = 0u;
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
            c->down2_streak   = 0u;
            c->k0_lose_streak = 0u;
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
    } else if (c->tier == Q4_ADAPT_SPEC_TIER_LINEAR2) {
        c->down1_streak = 0u;
        c->down2_streak = 0u;
        if (c->user_k > Q4_ADAPT_AL_TIER2_MAX_K) {
            if (c->al_ewma >= Q4_ADAPT_AL_UP_K2_TO_K4_THRESH) {
                c->k0_lose_streak = 0u;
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
                c->k0_lose_streak = 0u;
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
    } else {
        /* Q4_ADAPT_SPEC_TIER_BYPASS0 untimed fallback recovery */
        c->k0_reprobe_pending      = false;
        c->k0_ar_steps_since_probe = 0u;
        c->k0_reprobes++;
        if (sample_al >= Q4_ADAPT_AL_UP_K2_TO_K4_THRESH) {
            const uint32_t rec_k = q4_adaptive_spec_reprobe_k(c);
            c->tier              = (rec_k > Q4_ADAPT_AL_TIER2_MAX_K)
                                 ? Q4_ADAPT_SPEC_TIER_LINEAR4
                                 : Q4_ADAPT_SPEC_TIER_LINEAR2;
            c->eff_k             = rec_k;
            c->use_tree          = false;
            c->al_ewma           = sample_al;
            c->k0_probe_interval = Q4_ADAPT_K0_PROBE_MIN;
            c->k0_lose_streak    = 0u;
            c->down2_streak      = 0u;
            c->up_streak         = 0u;
            c->upshifts++;
            c->k0_reprobe_recoveries++;
        } else if (c->k0_probe_interval < Q4_ADAPT_K0_PROBE_MAX) {
            uint32_t next_iv = c->k0_probe_interval * 2u;
            c->k0_probe_interval = (next_iv > Q4_ADAPT_K0_PROBE_MAX)
                                 ? Q4_ADAPT_K0_PROBE_MAX : next_iv;
        }
    }

    return c->eff_k;
}

/* Observe realized step acceptance length directly (tokens emitted in step, 1..K+1). */
static inline uint32_t q4_adaptive_spec_observe_al(q4_adaptive_spec_t *c,
                                                   float step_al) {
    return q4_adaptive_spec_update_ewma(c, step_al);
}

/* Observe a live neural speculative verify step with wall-clock timing (draft_ms, verify_ms).
 * Evaluates real-cost k=0 contraction when linear K<=4 loses to K=1 wall-clock ms/tok,
 * and handles anti-lock-in 8->16 re-probe evaluation when in TIER_BYPASS0.
 * Passing draft_ms<=0 && verify_ms<=0 preserves pure AL-only K=8/4/2 behavior. */
static inline uint32_t q4_adaptive_spec_observe_step_timed(q4_adaptive_spec_t *c,
                                                           uint32_t actual_dn,
                                                           uint32_t accepted_drafts,
                                                           float draft_ms,
                                                           float verify_ms) {
    if (!c) return 1u;
    if (!c->enabled) return c->user_k;
    if (actual_dn == 0u) return q4_adaptive_spec_current_k(c);
    if (accepted_drafts > actual_dn) accepted_drafts = actual_dn;

    const uint32_t step_k   = actual_dn + 1u;
    const uint32_t n_trials = (accepted_drafts < actual_dn)
                            ? (accepted_drafts + 1u) : actual_dn;
    const bool had_ewma_before = c->has_ewma;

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
    if (accepted_drafts == actual_dn && step_k < c->user_k) {
        const float p_pow = q4_adaptive_spec_powf_u32(p_hat, c->user_k);
        float proj_al = (p_hat >= 0.995f)
                      ? (float)c->user_k
                      : ((1.0f - p_pow) / (1.0f - p_hat));
        if (!isfinite(proj_al)) proj_al = sample_al;
        if (proj_al > (float)c->user_k) proj_al = (float)c->user_k;
        if (proj_al > sample_al) sample_al = proj_al;
    }

    const bool has_valid_timing = (isfinite(draft_ms) && draft_ms > Q4_ADAPT_K0_MIN_VALID_MS &&
                                   isfinite(verify_ms) && verify_ms > Q4_ADAPT_K0_MIN_VALID_MS);
    if (has_valid_timing) {
        q4_adaptive_spec_record_timing(c, step_k, draft_ms, verify_ms);
    }

    /* Special path: evaluating a scheduled 8->16 anti-lock-in re-probe while in TIER_BYPASS0 */
    if (c->tier == Q4_ADAPT_SPEC_TIER_BYPASS0) {
        c->steps++;
        if (c->user_tree) c->tree_off_steps++;
        c->k0_reprobe_pending      = false;
        c->k0_ar_steps_since_probe = 0u;
        c->k0_reprobes++;

        const float fresh_al = 1.0f + (float)accepted_drafts;
        const float t_k1_ref = q4_adaptive_spec_est_k1_ms(c, step_k);
        bool reprobe_wins = false;
        if (has_valid_timing && t_k1_ref > Q4_ADAPT_K0_MIN_VALID_MS) {
            const float step_ms_tok = (draft_ms + verify_ms) / fresh_al;
            reprobe_wins = (step_ms_tok <= t_k1_ref * Q4_ADAPT_K0_RECOVER_MARGIN);
        } else {
            reprobe_wins = (sample_al >= Q4_ADAPT_AL_UP_K2_TO_K4_THRESH);
        }

        if (reprobe_wins) {
            const uint32_t rec_k = q4_adaptive_spec_reprobe_k(c);
            c->tier              = (rec_k > Q4_ADAPT_AL_TIER2_MAX_K)
                                 ? Q4_ADAPT_SPEC_TIER_LINEAR4
                                 : Q4_ADAPT_SPEC_TIER_LINEAR2;
            c->eff_k             = rec_k;
            c->use_tree          = false;
            /* Anti-lock-in EWMA refresh (#437): clear stale pre-bypass low-AL inertia */
            c->al_ewma           = sample_al;
            c->has_ewma          = true;
            if (had_ewma_before) {
                const float fresh_p = (float)accepted_drafts / (float)n_trials;
                if (fresh_p > p_hat) {
                    c->ema_acc    = (float)accepted_drafts;
                    c->ema_trials = (float)n_trials;
                }
            }
            c->k0_probe_interval = Q4_ADAPT_K0_PROBE_MIN;
            c->k0_lose_streak    = 0u;
            c->down1_streak      = 0u;
            c->down2_streak      = 0u;
            c->up_streak         = 0u;
            c->upshifts++;
            c->k0_reprobe_recoveries++;
        } else {
            c->al_ewma  = had_ewma_before
                        ? ((1.0f - Q4_ADAPT_AL_EWMA_ALPHA) * c->al_ewma
                           + Q4_ADAPT_AL_EWMA_ALPHA * sample_al)
                        : sample_al;
            c->has_ewma = true;
            if (c->k0_probe_interval < Q4_ADAPT_K0_PROBE_MAX) {
                uint32_t next_iv = c->k0_probe_interval * 2u;
                c->k0_probe_interval = (next_iv > Q4_ADAPT_K0_PROBE_MAX)
                                     ? Q4_ADAPT_K0_PROBE_MAX : next_iv;
            }
        }
        return q4_adaptive_spec_current_k(c);
    }

    /* Normal tier update (FULL / LINEAR4 / LINEAR2) */
    const uint32_t prev_tier = c->tier;
    (void)q4_adaptive_spec_update_ewma(c, sample_al);

    /* Real-cost k=0 contraction (MobiInfer #364/#382):
     * Evaluate ONLY on low-AL (al_ewma < 2.25) steps that actually executed at linear K<=4
     * (never interrupts high-AL TIER_FULL or a recovering stream). */
    if (has_valid_timing && c->user_k >= 2u &&
        (prev_tier == Q4_ADAPT_SPEC_TIER_LINEAR4 || prev_tier == Q4_ADAPT_SPEC_TIER_LINEAR2) &&
        (c->tier == Q4_ADAPT_SPEC_TIER_LINEAR4 || c->tier == Q4_ADAPT_SPEC_TIER_LINEAR2)) {
        const uint32_t b = q4_adaptive_spec_comp_bucket(step_k);
        const float t_k1_ref = q4_adaptive_spec_est_k1_ms(c, step_k);
        if (c->al_ewma < Q4_ADAPT_AL_DOWN1_THRESH &&
            sample_al < Q4_ADAPT_AL_UP_K4_TO_FULL_THRESH &&
            t_k1_ref > Q4_ADAPT_K0_MIN_VALID_MS &&
            c->t_draft_samples > 0u && c->obs_comp_samples[b] > 0u) {
            float al_cur = c->al_ewma;
            if (al_cur < 1.0f) al_cur = 1.0f;
            if (al_cur > (float)step_k) al_cur = (float)step_k;
            const float spec_ms_tok = (c->t_draft_ms_ema + c->obs_comp_ms_ema[b]) / al_cur;
            if (spec_ms_tok > t_k1_ref * Q4_ADAPT_K0_LOSE_MARGIN) {
                c->k0_lose_streak++;
                if (c->k0_lose_streak >= Q4_ADAPT_K0_LOSE_STREAK) {
                    c->tier                    = Q4_ADAPT_SPEC_TIER_BYPASS0;
                    c->eff_k                   = 1u;
                    c->use_tree                = false;
                    c->k0_lose_streak          = 0u;
                    c->down1_streak            = 0u;
                    c->down2_streak            = 0u;
                    c->up_streak               = 0u;
                    c->k0_probe_interval       = Q4_ADAPT_K0_PROBE_MIN;
                    c->k0_ar_steps_since_probe = 0u;
                    c->k0_reprobe_pending      = false;
                    c->downshifts++;
                    c->k0_entries++;
                }
            } else {
                c->k0_lose_streak = 0u;
            }
        } else {
            c->k0_lose_streak = 0u;
        }
    }

    return q4_adaptive_spec_current_k(c);
}

/* Untimed 3-arg wrapper preserved for full backward compatibility with pure AL tests. */
static inline uint32_t q4_adaptive_spec_observe_step(q4_adaptive_spec_t *c,
                                                     uint32_t actual_dn,
                                                     uint32_t accepted_drafts) {
    return q4_adaptive_spec_observe_step_timed(c, actual_dn, accepted_drafts, 0.0f, 0.0f);
}

/* Observe a pure K=1 (k=0) single-token target decode step:
 * records real measured K=1 wall-clock latency obs_comp_ms_ema[0] and advances
 * the exponential 8->16 anti-lock-in re-probe schedule while in TIER_BYPASS0. */
static inline void q4_adaptive_spec_observe_ar_step(q4_adaptive_spec_t *c,
                                                    float ar_ms) {
    if (!c || !c->enabled) return;
    if (isfinite(ar_ms) && ar_ms > Q4_ADAPT_K0_MIN_VALID_MS) {
        q4_adaptive_spec_record_timing(c, 1u, 0.0f, ar_ms);
    }
    if (c->tier == Q4_ADAPT_SPEC_TIER_BYPASS0) {
        c->k0_bypass_steps++;
        if (c->user_tree) c->tree_off_steps++;
        if (!c->k0_reprobe_pending) {
            c->k0_ar_steps_since_probe++;
            const uint32_t iv = c->k0_probe_interval ? c->k0_probe_interval : Q4_ADAPT_K0_PROBE_MIN;
            /* Self-correction on unseen SoCs: once the first 2 real K=1 steps are measured,
             * if real K=1 turns out slower than prior linear K<=4 ms/tok, arm immediate re-probe. */
            bool early_reprobe = false;
            if (c->obs_comp_samples[0] == 2u &&
                c->t_draft_samples > 0u &&
                isfinite(c->obs_comp_ms_ema[0]) &&
                c->obs_comp_ms_ema[0] > Q4_ADAPT_K0_MIN_VALID_MS) {
                const uint32_t pb = (c->obs_comp_samples[2] > 0u) ? 2u
                                  : ((c->obs_comp_samples[1] > 0u) ? 1u : 0u);
                if (pb > 0u && isfinite(c->obs_comp_ms_ema[pb])) {
                    float al_ref = (c->al_ewma > 1.0f) ? c->al_ewma : 1.0f;
                    const float prev_ms_tok = (c->t_draft_ms_ema + c->obs_comp_ms_ema[pb]) / al_ref;
                    if (prev_ms_tok <= c->obs_comp_ms_ema[0] * 0.96f) {
                        early_reprobe = true;
                    }
                }
            }
            if (early_reprobe || c->k0_ar_steps_since_probe >= iv) {
                c->k0_ar_steps_since_probe = 0u;
                c->k0_reprobe_pending      = true;
            }
        }
    }
}

/* Observe a zero-cost <20 us SAM/N-gram fallback step executed during k=0 bypass.
 * STRICTLY EMA-ISOLATED (MobiInfer #389): does NOT mutate neural al_ewma, ema_acc,
 * ema_trials, t_draft_ms_ema, or obs_comp_ms_ema, while advancing the re-probe clock. */
static inline void q4_adaptive_spec_observe_k0_sam_step(q4_adaptive_spec_t *c,
                                                        uint32_t proposed,
                                                        uint32_t accepted) {
    if (!c || !c->enabled || proposed == 0u) return;
    if (accepted > proposed) accepted = proposed;
    c->k0_sam_fb_steps++;
    c->k0_sam_fb_accepted += (uint64_t)accepted;
    if (c->tier == Q4_ADAPT_SPEC_TIER_BYPASS0) {
        if (c->user_tree) c->tree_off_steps++;
        if (!c->k0_reprobe_pending) {
            c->k0_ar_steps_since_probe++;
            const uint32_t iv = c->k0_probe_interval ? c->k0_probe_interval : Q4_ADAPT_K0_PROBE_MIN;
            if (c->k0_ar_steps_since_probe >= iv) {
                c->k0_ar_steps_since_probe = 0u;
                c->k0_reprobe_pending      = true;
            }
        }
    }
}

static inline int q4_adaptive_spec_format_summary(const q4_adaptive_spec_t *c,
                                                  char *buf,
                                                  size_t cap) {
    if (!c || !buf || cap == 0u) return -1;
    const uint32_t fk = c->enabled ? c->eff_k : c->user_k;
    return snprintf(buf, cap,
                    "adaptive_spec: downshifts=%llu upshifts=%llu tree_off_steps=%llu final_k=%u "
                    "k0_steps=%llu k0_sam=%llu reprobes=%llu conf_trims=%llu",
                    (unsigned long long)c->downshifts,
                    (unsigned long long)c->upshifts,
                    (unsigned long long)c->tree_off_steps,
                    fk,
                    (unsigned long long)c->k0_bypass_steps,
                    (unsigned long long)c->k0_sam_fb_steps,
                    (unsigned long long)c->k0_reprobes,
                    (unsigned long long)c->conf_cutoff_trims);
}

#ifdef __cplusplus
}
#endif

#endif /* Q4_ADAPTIVE_SPEC_H */
