/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_moe_dp_sched.h - Clean-Room v4.2.1 MoE Cache, Prefetch & sSAM Co-Design Modules
 *
 * Five decoupled, zero-allocation, thread-reentrant ISO C11 subsystems designed
 * for 256-expert Top-8 MoE (Qwen4-35B-A3B) on 8 GB UFS-streamed and 16 GB
 * RAM-resident mobile accelerators (+0 B weight changes, 0.000% output drift):
 *
 *   1. Exact 40-Layer Bellman DP Cache Knapsack + O(L) Per-Layer Victim Selector
 *      (clean-room DP allocation math inspired by AdapMoE arXiv:2408.10284;
 *       strictly cache-floor allocation only — zero lossy expert dropping).
 *   2. Matroid-Greedy + Earliest-Deadline-First (EDF) Prefetch Scheduler +
 *      Zero-I/O Stale-Layer Cancellation (clean-room deadline math inspired by
 *      SeqMoE arXiv:2609.12978 & SP-MoE arXiv:2510.10302 cutoff horizon).
 *   3. Closed-Loop GoodPred(Delta) = Accuracy(Delta) * OnTimeFetchRate(Delta)
 *      Prefetch Horizon & Throttle Auto-Tuner (clean-room control law inspired
 *      by ProMoE arXiv:2410.22134).
 *   4. Incremental Greedy Co-Activation Cluster Prior Seeder
 *      (argmax_{e not in S} (freq[e] + lambda * sum_{u in S} w[e,u]);
 *       clean-room O(C*E) formulation inspired by SGLang#61586 Apache-2.0).
 *   5. Bounded-NLL Adaptive sSAM Copy-Ahead Width Gate & Cold-KV QSA Page-Pin
 *      Bridge (100% lossless TV=0 verification — zero target logit mutation!).
 *
 * Memory & Reentrancy Guardrails:
 *   - ZERO dynamic heap allocations inside any runtime function.
 *   - ZERO non-const static mutable buffers (100% multi-instance reentrant).
 *   - DP Knapsack workspace strictly <= 57,800 B (enforced by _Static_assert).
 */
#ifndef Q4_MOE_DP_SCHED_H
#define Q4_MOE_DP_SCHED_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#define Q4_MDP_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
extern "C" {
#else
#define Q4_MDP_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

/* =========================================================================
 * Common Architectural Bounds (Qwen4-35B-A3B: 40L x 256E Top-8)
 * ========================================================================= */

#define Q4_MDP_MAX_LAYERS           40u
#define Q4_MDP_MAX_EXPERTS         256u
#define Q4_MDP_TOP_K                 8u

/* =========================================================================
 * 1. Exact 40-Layer Bellman DP Cache Knapsack & O(L) Victim Selector
 * ========================================================================= */

#define Q4_MDP_DP_DEFAULT_STEP       4u   /* 4-slot quantization unit */
#define Q4_MDP_DP_MAX_UNITS        360u   /* Max quantized floor units (360*4 = 1,440 slots) */
#define Q4_MDP_DP_MAX_LAYER_UNITS   64u   /* 64 * 4 = 256 experts/layer */
#define Q4_MDP_DP_WS_CAP_BYTES   57800u   /* Hard <= 57.8 KiB workspace cap */

typedef struct q4_dp_knapsack_cfg {
    uint32_t num_layers;            /* Active layers in [1..Q4_MDP_MAX_LAYERS] */
    uint32_t experts_per_layer;     /* Experts per layer in [1..Q4_MDP_MAX_EXPERTS] */
    uint32_t total_floor_budget;    /* Total dynamic floor slots to distribute */
    uint32_t quant_step;            /* Slot step q (0 => auto >= 4 so units <= 360) */
    uint64_t outlier_layer_mask;    /* Optional bitmask of layers guaranteed >= outlier_min_slots */
    uint32_t outlier_min_slots;     /* Minimum floor slots for masked outlier layers (e.g. blk.39) */
    uint32_t global_min_slots;      /* Optional minimum floor slots per layer (default 0) */
    uint32_t global_max_slots;      /* Optional max floor slots per layer (0 => experts_per_layer) */
} q4_dp_knapsack_cfg_t;

typedef struct q4_dp_knapsack_ws {
    float   dp_prev[Q4_MDP_DP_MAX_UNITS + 1u];
    float   dp_cur[Q4_MDP_DP_MAX_UNITS + 1u];
    float   cost_tbl[Q4_MDP_MAX_LAYERS][Q4_MDP_DP_MAX_LAYER_UNITS + 1u];
    float   sorted_tmp[Q4_MDP_MAX_EXPERTS];
    double  layer_total[Q4_MDP_MAX_LAYERS];
    uint8_t choice[Q4_MDP_MAX_LAYERS][Q4_MDP_DP_MAX_UNITS + 1u];
} q4_dp_knapsack_ws_t;

Q4_MDP_STATIC_ASSERT(sizeof(q4_dp_knapsack_ws_t) <= Q4_MDP_DP_WS_CAP_BYTES,
                     "DP knapsack workspace must stay strictly <= 57,800 B");

typedef struct q4_dp_knapsack_result {
    uint32_t floors[Q4_MDP_MAX_LAYERS]; /* Optimal per-layer floor slot count */
    uint32_t total_assigned;            /* Sum of floors[0..num_layers-1] */
    uint32_t effective_step;            /* Actual quantization step q used */
    uint32_t effective_units;           /* Quantized budget units used */
    float    expected_miss_cost;        /* Total weighted miss rate after DP + remainder */
    float    uniform_miss_cost;         /* Baseline uniform-budget miss rate for comparison */
} q4_dp_knapsack_result_t;

typedef struct q4_dp_layer_victim_cand {
    uint32_t slot_id;                   /* UINT32_MAX if layer has no evictable candidate */
    double   rank_score;                /* Lower score => preferred eviction victim */
    uint32_t freq;                      /* Tie-breaker: lower freq evicted first */
} q4_dp_layer_victim_cand_t;

void q4_dp_knapsack_cfg_default(q4_dp_knapsack_cfg_t *cfg,
                                uint32_t num_layers,
                                uint32_t experts_per_layer,
                                uint32_t total_floor_budget);

/* Solve exact 40-layer DP cache floor knapsack using caller-provided workspace.
 * `freq_w_flat` has shape [num_layers * experts_per_layer] (row-major).
 * `layer_weights_opt` (optional, NULL => all 1.0f) scales each layer's miss penalty.
 * Returns 0 on success, -1 on invalid arguments. */
int q4_dp_knapsack_solve(q4_dp_knapsack_ws_t *ws,
                         const q4_dp_knapsack_cfg_t *cfg,
                         const float *freq_w_flat,
                         const float *layer_weights_opt,
                         q4_dp_knapsack_result_t *out);

/* Solve exact 40-layer DP cache floor knapsack directly from empirical per-layer
 * miss-rate curves `miss_curves_flat` of shape [num_layers * (experts_per_layer + 1)]
 * where entry [l * (E + 1) + k] is the empirical miss rate in [0, 1] at k cached slots
 * (supports arbitrary non-concave S-shaped working-set cliffs where greedy fails!).
 * Returns 0 on success, -1 on invalid arguments. */
int q4_dp_knapsack_solve_from_curves(q4_dp_knapsack_ws_t *ws,
                                     const q4_dp_knapsack_cfg_t *cfg,
                                     const float *miss_curves_flat,
                                     const float *layer_weights_opt,
                                     q4_dp_knapsack_result_t *out);

/* O(L) per-layer victim selector eliminating 16-slot global LRU tail-scan blindness.
 * Strictly picks the lowest-rank_score candidate among layers with
 * layer_res[l] > layer_floor[l]; falls back to lowest overall only if every
 * evictable layer is at or below its floor.
 * Returns chosen slot_id or UINT32_MAX if no evictable candidate exists. */
uint32_t q4_dp_select_layer_victim(uint32_t num_layers,
                                   const uint32_t *layer_res,
                                   const uint32_t *layer_floor,
                                   const q4_dp_layer_victim_cand_t *cands,
                                   uint32_t *out_chosen_layer,
                                   bool *out_floor_respected);

/* =========================================================================
 * 2. SeqMoE Matroid-Greedy + EDF Prefetch Scheduler & Stale-Layer Abort
 * ========================================================================= */

#define Q4_MDP_EDF_MAX_QUEUE        64u
#define Q4_MDP_EDF_MAX_HORIZON       8u

typedef struct q4_edf_prefetch_task {
    uint64_t pass_id;       /* Target forward pass counter */
    uint64_t seq_id;        /* Monotonic submission sequence (tie-break) */
    uint32_t target_layer;  /* Target layer deadline in [0..num_layers-1] */
    uint16_t expert_id;     /* Expert ID in [0..experts_per_layer-1] */
    uint16_t reserved;
    float    confidence;    /* Predicted hit probability in (0, 1] */
    uint32_t est_bytes;     /* Estimated UFS transfer bytes (e.g. 790 KiB) */
} q4_edf_prefetch_task_t;

typedef struct q4_edf_sched_cfg {
    uint32_t num_layers;             /* Total trunk layers (default 40) */
    uint32_t experts_per_layer;      /* Experts per layer (default 256) */
    uint32_t cutoff_horizon;         /* SP-MoE max forward layers ahead [1..8] (default 2) */
    uint32_t b_cur_init;             /* Initial current-layer transfer slot budget (>= 1) */
    float    b_avg_init;             /* Initial EMA experts readable per layer compute */
    float    b_avg_alpha;            /* EMA smoothing factor in (0, 1] (default 0.25) */
    float    min_confidence;         /* Minimum confidence threshold to enqueue (default 0.05) */
    uint32_t pf_cap_under_demand;    /* ExpertFetch cap while demand wave active (default 0) */
    uint32_t pf_cap_idle;            /* Concurrent prefetch workers while idle (default 4) */
} q4_edf_sched_cfg_t;

typedef struct q4_edf_sched_stats {
    uint64_t submitted;
    uint64_t enqueued;
    uint64_t dedup_upgraded;
    uint64_t rejected_stale;
    uint64_t rejected_horizon;
    uint64_t rejected_low_conf;
    uint64_t matroid_pruned;
    uint64_t popped_edf;
    uint64_t stale_aborted_zero_io;
    uint64_t throttled_demand;
} q4_edf_sched_stats_t;

typedef struct q4_edf_prefetch_sched {
    q4_edf_sched_cfg_t     cfg;
    uint64_t               cur_pass_id;
    uint32_t               cur_layer;
    uint32_t               b_cur;
    float                  b_avg;
    uint64_t               next_seq;
    uint32_t               count;
    q4_edf_prefetch_task_t items[Q4_MDP_EDF_MAX_QUEUE + 1u]; /* +1 staging slot for exact matroid */
    q4_edf_sched_stats_t   stats;
} q4_edf_prefetch_sched_t;

void q4_edf_sched_cfg_default(q4_edf_sched_cfg_t *cfg,
                              uint32_t num_layers,
                              uint32_t experts_per_layer);
int  q4_edf_sched_init(q4_edf_prefetch_sched_t *s, const q4_edf_sched_cfg_t *cfg);
void q4_edf_sched_reset(q4_edf_prefetch_sched_t *s);

/* Compute signed forward layer distance from (cur_pass, cur_layer) to
 * (target_pass, target_layer). Returns <= 0 iff the target is stale! */
int64_t q4_edf_forward_distance(uint64_t cur_pass,
                                uint32_t cur_layer,
                                uint64_t target_pass,
                                uint32_t target_layer,
                                uint32_t num_layers);

/* Fast pre-pread worker check: returns true iff task deadline has already passed
 * (caller MUST skip pread -> 0 B UFS read, 0 syscalls!). */
bool q4_edf_task_is_stale(const q4_edf_prefetch_task_t *task,
                          uint64_t cur_pass,
                          uint32_t cur_layer,
                          uint32_t num_layers);

/* Exact SeqMoE cumulative transfer capacity C(d) = max(1, B_cur) + floor(B_avg * (d - 1)) */
uint32_t q4_edf_capacity_for_dist(const q4_edf_prefetch_sched_t *s, uint32_t fwd_dist);

/* Advance current execution cursor, update B_cur/B_avg EMA from observed layer compute
 * vs UFS rate, and immediately purge all newly stale queued prefetches (0 B UFS).
 * Returns number of stale entries purged. */
uint32_t q4_edf_sched_advance_layer(q4_edf_prefetch_sched_t *s,
                                    uint64_t cur_pass,
                                    uint32_t cur_layer,
                                    uint32_t new_b_cur,
                                    float observed_layer_budget_opt);

/* Dynamically update SP-MoE cutoff horizon (e.g. from ProMoE GoodPred controller). */
void q4_edf_sched_set_horizon(q4_edf_prefetch_sched_t *s, uint32_t cutoff_horizon);

/* Submit candidate prefetch with Matroid-Greedy capacity pruning across all deadlines.
 * Returns true if candidate is resident in the queue after admission, false if rejected/pruned. */
bool q4_edf_sched_submit(q4_edf_prefetch_sched_t *s,
                         uint64_t target_pass,
                         uint32_t target_layer,
                         uint16_t expert_id,
                         float confidence,
                         uint32_t est_bytes);

/* Pop highest-priority Earliest-Deadline-First task (tie-break: highest confidence),
 * purging any stale entries first and respecting ExpertFetch demand throttling.
 * Returns true and populates *out_task if a ready task was popped. */
bool q4_edf_sched_pop(q4_edf_prefetch_sched_t *s,
                      bool demand_active,
                      uint32_t pf_running,
                      q4_edf_prefetch_task_t *out_task);

/* =========================================================================
 * 3. ProMoE Closed-Loop GoodPred(Delta) Prefetch Auto-Tuner
 * ========================================================================= */

#define Q4_MDP_GP_MAX_HORIZON        3u   /* Horizons Delta = 1, 2, 3 */

typedef struct q4_goodpred_cfg {
    uint32_t max_horizon;        /* Active horizons in [1..Q4_MDP_GP_MAX_HORIZON] (default 2) */
    uint32_t hard_max_cold;      /* Upper cap on prefetches/layer (default 8) */
    uint32_t init_max_cold;      /* Starting prefetches/layer (default 4) */
    uint32_t min_samples;        /* Warmup observations before pause/shrink (default 16) */
    uint32_t pause_cooldown_layers; /* Layers to wait before re-probing after pause (default 160) */
    float    ewma_decay;         /* Per-observation decay in (0, 1) (default 0.94) */
    float    pause_thresh;       /* Pause if best GoodPred < pause_thresh (default 0.12) */
    float    ontime_low_thresh;  /* Throttle/promote horizon if OnTime < 0.65 */
    float    ontime_high_thresh; /* Ramp max_cold if OnTime >= 0.85 & GoodPred >= ramp_gp */
    float    ramp_gp_thresh;     /* Minimum GoodPred to ramp up max_cold (default 0.40) */
    float    switch_hysteresis;  /* Margin required to switch horizon (default 0.05) */
} q4_goodpred_cfg_t;

typedef struct q4_goodpred_horizon_state {
    float    ewma_issued;
    float    ewma_useful;
    float    ewma_ontime;
    uint64_t total_issued;
    uint64_t total_useful;
    uint64_t total_ontime;
    uint64_t total_late;
} q4_goodpred_horizon_state_t;

typedef struct q4_goodpred_decision {
    bool     prefetch_enabled;   /* false when auto-paused (re-probes after cooldown) */
    uint32_t best_horizon;       /* Recommended horizon Delta in [1..max_horizon] */
    uint32_t max_cold_per_layer; /* Recommended per-layer cold prefetch cap */
    float    accuracy;           /* Current Acc(best_horizon) in [0, 1] */
    float    ontime_rate;        /* Current OnTime(best_horizon) in [0, 1] */
    float    goodpred_score;     /* Acc * OnTime in [0, 1] */
} q4_goodpred_decision_t;

typedef struct q4_goodpred_ctrl {
    q4_goodpred_cfg_t           cfg;
    q4_goodpred_horizon_state_t h[Q4_MDP_GP_MAX_HORIZON];
    uint32_t                    cur_horizon;
    uint32_t                    cur_max_cold;
    bool                        paused;
    uint32_t                    pause_rem_layers;
    uint64_t                    reprobe_obs_floor;
    uint64_t                    stat_horizon_switches;
    uint64_t                    stat_pauses;
    uint64_t                    stat_reprobes;
    uint64_t                    stat_throttles;
    uint64_t                    stat_ramps;
} q4_goodpred_ctrl_t;

void  q4_goodpred_cfg_default(q4_goodpred_cfg_t *cfg);
int   q4_goodpred_init(q4_goodpred_ctrl_t *gp, const q4_goodpred_cfg_t *cfg);
void  q4_goodpred_reset(q4_goodpred_ctrl_t *gp);

/* Record completed prefetch wave outcome for horizon Delta in [1..max_horizon].
 * `n_ontime` is clamped to `n_useful`, and `n_useful` is clamped to `n_issued`. */
void  q4_goodpred_observe(q4_goodpred_ctrl_t *gp,
                          uint32_t horizon_delta,
                          uint32_t n_issued,
                          uint32_t n_useful,
                          uint32_t n_ontime);

/* Query current GoodPred(Delta) metrics without mutating state. */
float q4_goodpred_score_for_horizon(const q4_goodpred_ctrl_t *gp,
                                    uint32_t horizon_delta,
                                    float *out_acc,
                                    float *out_ontime);

/* Execute one closed-loop control step (call once per layer or miss wave). */
void  q4_goodpred_step(q4_goodpred_ctrl_t *gp, q4_goodpred_decision_t *out);

/* =========================================================================
 * 4. SGLang#61586 Greedy Co-Activation Cluster Prior Seeder
 * ========================================================================= */

#define Q4_MDP_COACT_MAX_NBRS       16u  /* Bounded sparse top-16 neighbors/expert */

typedef struct q4_coact_layer {
    uint32_t num_experts;
    float    freq[Q4_MDP_MAX_EXPERTS];
    uint8_t  nbr_cnt[Q4_MDP_MAX_EXPERTS];
    uint8_t  nbr_id[Q4_MDP_MAX_EXPERTS][Q4_MDP_COACT_MAX_NBRS];
    float    nbr_w[Q4_MDP_MAX_EXPERTS][Q4_MDP_COACT_MAX_NBRS];
    uint64_t total_routes;
} q4_coact_layer_t;

void q4_coact_layer_init(q4_coact_layer_t *cl, uint32_t num_experts);

/* Observe one token's routed top-k experts (e.g. k=8 -> 28 unordered pairs)
 * updating both per-expert freq[] and symmetric co-activation edges.
 * Optional decay in (0, 1] scales existing stats before adding if < 1.0f. */
void q4_coact_layer_observe_topk(q4_coact_layer_t *cl,
                                 const uint16_t *eids,
                                 uint32_t n_eids,
                                 float route_weight,
                                 float decay_opt);

/* Incremental O(C * E) greedy co-activation cluster seed over sparse q4_coact_layer_t:
 * Repeatedly selects e* = argmax_{e not in S} (freq[e] + lambda_coact * sum_{u in S} w[e,u])
 * (default lambda_coact = 2.0f per SGLang#61586).
 * Returns exact number of experts written to out_seed[0..seed_cap-1]. */
uint32_t q4_coact_greedy_cluster_seed_sparse(const q4_coact_layer_t *cl,
                                             uint32_t seed_cap,
                                             float lambda_coact,
                                             bool fill_zero_tail,
                                             uint16_t *out_seed,
                                             float *out_scores_opt);

/* Exact dense symmetric matrix variant (`coact_mat[E * E]`, row-major, symmetric)
 * for offline/prefill exact co-activation cluster seeding (zero mallocs!). */
uint32_t q4_coact_greedy_cluster_seed_dense(uint32_t num_experts,
                                            const float *freq,
                                            const float *coact_mat,
                                            uint32_t seed_cap,
                                            float lambda_coact,
                                            bool fill_zero_tail,
                                            uint16_t *out_seed,
                                            float *out_scores_opt);

/* =========================================================================
 * 5. sSAM Bounded-NLL Adaptive Copy-Ahead Width Gate & QSA Page-Pin Bridge
 * ========================================================================= */

typedef struct q4_ssam_nll_cfg {
    uint32_t min_match_len;       /* Min suffix match length when NLL is confident (default 4) */
    uint32_t cold_fallback_len;   /* Fallback min length before any NLL observed (default 8) */
    uint32_t max_k_16gb;          /* Max lossless copy-ahead width on 16 GB RAM (default 16) */
    uint32_t max_k_8gb;           /* Max UFS-safe copy-ahead width on 8 GB spill (default 6) */
    uint32_t max_k_8gb_hot;       /* Expanded 8 GB width when cache_hit_pct >= hot_hit_pct (default 10) */
    float    hot_hit_pct;         /* Cache hit % threshold for max_k_8gb_hot (default 90.0f) */
    float    nll_ewma_alpha;      /* Target NLL EWMA smoothing factor (default 0.60f) */
    float    nll_hi_reject;       /* Suppress SAM DFlash-2 bypass if nll_ewma > 0.70 nats */
    float    nll_gamma;           /* Exponential width decay factor (default 1.20f) */
    uint32_t zero_accept_backoff; /* Cooldown steps after consecutive 0-accept SAM miss (default 3) */
    uint32_t qsa_page_tokens;     /* QSA KV page granularity (default 64) */
    uint32_t qsa_min_pin_match;   /* Min match_len to emit cold QSA page pin hint (default 4) */
    uint32_t qsa_pin_lookahead;   /* Token span forward from endpos for 2nd pinned page (default 16) */
} q4_ssam_nll_cfg_t;

typedef struct q4_ssam_nll_ctrl {
    q4_ssam_nll_cfg_t cfg;
    float             nll_ewma;
    bool              has_nll;
    uint32_t          consec_zero_accept;
    uint32_t          backoff_rem;
    uint64_t          stat_admitted;
    uint64_t          stat_rejected_nll;
    uint64_t          stat_rejected_len;
    uint64_t          stat_rejected_backoff;
    uint64_t          stat_qsa_pins_emitted;
} q4_ssam_nll_ctrl_t;

typedef struct q4_ssam_nll_plan {
    bool     bypass_neural_draft; /* true iff SAM copy-ahead should preempt neural drafter */
    uint32_t copy_width;          /* Lossless draft width K_sam in [0..hard_max_k] */
    float    nll_ewma;            /* Current smoothed target NLL in nats */
    uint8_t  reject_reason;       /* 0=admitted, 1=short_match, 2=high_nll, 3=backoff, 4=no_avail */
} q4_ssam_nll_plan_t;

typedef struct q4_ssam_qsa_pin {
    uint32_t n_pages;             /* 0, 1, or 2 cold KV page IDs to force-include in SBOX */
    uint32_t page_ids[2];
} q4_ssam_qsa_pin_t;

void  q4_ssam_nll_cfg_default(q4_ssam_nll_cfg_t *cfg);
int   q4_ssam_nll_init(q4_ssam_nll_ctrl_t *c, const q4_ssam_nll_cfg_t *cfg);
void  q4_ssam_nll_reset(q4_ssam_nll_ctrl_t *c);

/* Exact clamped NLL helpers (safe against NaN/Inf/0). */
float q4_ssam_nll_from_prob(float target_prob);
float q4_ssam_nll_from_top2_margin(float top1_minus_top2);

/* Feed verified target token probability or exact NLL into the EWMA tracker. */
void  q4_ssam_nll_observe_prob(q4_ssam_nll_ctrl_t *c, float target_prob);
void  q4_ssam_nll_observe_nll(q4_ssam_nll_ctrl_t *c, float nll_nats);

/* Feed SAM copy-ahead verification outcome (triggers bounded backoff on 0-accept streaks). */
void  q4_ssam_nll_observe_sam_outcome(q4_ssam_nll_ctrl_t *c,
                                      uint32_t proposed_width,
                                      uint32_t accepted_tokens);

/* Plan lossless TV=0 SAM copy-ahead width (NEVER mutates target logits!). */
void  q4_ssam_nll_plan(q4_ssam_nll_ctrl_t *c,
                       uint32_t match_len,
                       uint32_t avail_continuation,
                       uint32_t hard_max_k,
                       bool is_8gb_spill,
                       float cache_hit_pct,
                       q4_ssam_nll_plan_t *out);

/* Compute 0..2 cold QSA KV page IDs to force-include into HorizonKV Stage-1a SBOX
 * pruning whenever exact suffix match endpos lies in the cold/spilled prefix.
 * Strictly zero logit mutation & zero extra VRAM! */
uint32_t q4_ssam_compute_qsa_pin_pages(q4_ssam_nll_ctrl_t *c,
                                       uint32_t match_len,
                                       uint32_t match_endpos,
                                       uint32_t ctx_len,
                                       uint32_t local_window_tokens,
                                       q4_ssam_qsa_pin_t *out_pin);

/* =========================================================================
 * 6. 8 GB Minimum Viable T1_exp Floor vs Auto-n_ctx Crossover Guard
 *    (ollama#21038 + #20883 Policy #1)
 *
 * Ensures long-context auto-n_ctx on 8 GB (and tight 12 GB) mobile RAM
 * budgets never starves resident MoE Tier-1 experts below their thrashing
 * cliff. Strictly zero mutation on 16 GB flagships or explicit user n_ctx!
 * ========================================================================= */

#define Q4_MDP_LOW_RAM_8GB_MB        3200u
#define Q4_MDP_LOW_RAM_12GB_MB       4608u
#define Q4_MDP_MIN_EXP_PER_LAYER_8GB   16u
#define Q4_MDP_MIN_EXP_PER_LAYER_12GB  20u

typedef struct q4_t1_exp_floor_cfg {
    uint32_t num_layers;               /* MoE layers (e.g. 40 for Qwen4-35B-A3B) */
    uint32_t experts_per_layer;        /* Experts per layer (e.g. 256) */
    uint32_t avg_expert_stride_bytes;  /* Mean 4 KiB-aligned expert slot bytes */
    uint32_t min_experts_per_layer_8gb;/* Minimum viable slots/layer on 8 GB (def 16) */
    uint32_t min_experts_per_layer_12gb;/* Minimum viable slots/layer on 12 GB (def 20) */
    uint64_t min_t1_bytes_override;    /* Optional explicit T1_exp floor bytes (0 => auto) */
    uint32_t max_t1_pool_pct;          /* Cap T1 floor % of shared pool (def 75, <= 90) */
    uint32_t min_n_ctx_8gb;            /* Minimum auto-n_ctx preserved on 8 GB (def 2048) */
    uint32_t min_n_ctx_12gb;           /* Minimum auto-n_ctx preserved on 12 GB (def 4096) */
    uint32_t kv_page_tokens;           /* KV page alignment in tokens (def 64) */
} q4_t1_exp_floor_cfg_t;

typedef struct q4_t1_exp_floor_plan {
    uint32_t ram_tier_gb;              /* Classified tier: 8, 12, or 16 */
    uint32_t requested_n_ctx;          /* Caller-requested n_ctx */
    uint32_t effective_n_ctx;          /* Guarded n_ctx (== requested on 16 GB / explicit) */
    uint64_t required_t1_floor_bytes;  /* Minimum viable T1_exp floor bytes */
    uint64_t protected_t1_bytes;       /* Resulting T1_exp bytes after KV reservation */
    uint32_t protected_t1_slots;       /* Resulting T1_exp slots (protected_t1_bytes / stride) */
    uint64_t kv_bytes_trimmed;         /* Bytes reclaimed from auto-n_ctx to protect T1_exp */
    bool     guard_triggered;          /* true iff auto-n_ctx was trimmed to save T1_exp */
    bool     thrash_cliff_avoided;     /* true iff T1_exp would have dropped below floor */
} q4_t1_exp_floor_plan_t;

void q4_t1_exp_floor_cfg_default(q4_t1_exp_floor_cfg_t *cfg,
                                 uint32_t num_layers,
                                 uint32_t experts_per_layer,
                                 uint32_t avg_expert_stride_bytes);

int  q4_t1_exp_floor_plan(const q4_t1_exp_floor_cfg_t *cfg,
                          uint32_t ram_budget_mb,
                          uint64_t effective_budget_bytes,
                          double sys_mem_total_mb,
                          uint64_t available_pool_bytes,
                          uint32_t requested_n_ctx,
                          uint32_t kv_bytes_per_tok,
                          bool explicit_n_ctx_override,
                          q4_t1_exp_floor_plan_t *out);

/* =========================================================================
 * 7. Wave-2 Live q4_expert_cache_t Integration APIs & Telemetry
 *    (Implemented in src/expert_cache.c; forward-declared opaque handle)
 * ========================================================================= */

struct q4_expert_cache;

/* Opt-in Wave-2 MoE scheduler feature bitmask (ALL default OFF -> 100% Wave C1 parity;
 * enable via HARMONY_MOE_DP_SCHED=1, per-feature env vars, or q4_ecache_set_w2_moe_flags()). */
#define Q4_EC_W2_FLAG_ADAPMOE_DP   (1u << 0)  /* HARMONY_ADAPMOE_DP=1 */
#define Q4_EC_W2_FLAG_SEQMOE_EDF   (1u << 1)  /* HARMONY_SEQMOE_EDF=1 */
#define Q4_EC_W2_FLAG_PROMOE_GP    (1u << 2)  /* HARMONY_PROMOE_GP=1  */
#define Q4_EC_W2_FLAG_COACT_SEED   (1u << 3)  /* HARMONY_COACT_SEED=1 */
#define Q4_EC_W2_FLAG_ALL          (Q4_EC_W2_FLAG_ADAPMOE_DP | Q4_EC_W2_FLAG_SEQMOE_EDF | \
                                    Q4_EC_W2_FLAG_PROMOE_GP  | Q4_EC_W2_FLAG_COACT_SEED)

typedef struct q4_ecache_w2_moe_stats {
    /* Active opt-in Wave-2 feature bitmask (Q4_EC_W2_FLAG_*) */
    uint32_t w2_enabled_flags;
    /* AdapMoE Bellman DP Knapsack */
    uint64_t dp_knapsack_solves;
    float    dp_last_expected_miss;
    float    dp_last_uniform_miss;
    uint32_t dp_last_total_assigned;
    /* SeqMoE Matroid-EDF Prefetch Scheduler */
    uint64_t edf_submitted;
    uint64_t edf_enqueued;
    uint64_t edf_matroid_pruned;
    uint64_t edf_stale_aborted;
    uint64_t edf_popped;
    /* ProMoE GoodPred(Delta) Closed-Loop Auto-Tuner */
    uint32_t goodpred_horizon;
    uint32_t goodpred_max_cold;
    bool     goodpred_paused;
    float    goodpred_score;
    uint64_t goodpred_pauses;
    uint64_t goodpred_switches;
    uint64_t goodpred_h_issued[Q4_MDP_GP_MAX_HORIZON];
    /* SGLang#61586 Co-Activation Cluster Prior Seeder */
    uint64_t coact_observations;
    uint64_t coact_seeds_used;
    /* M1.6 Host Bank A/B Miss-Wave Pinning */
    bool     bank_ab_enabled;
    uint64_t bank_ab_pinned;
    uint64_t bank_ab_buddy_skips;
    uint64_t bank_ab_quiescent_reclaims;
    /* Policy #1: 8 GB T1_exp Floor vs Auto-n_ctx Crossover Guard */
    uint64_t t1_nctx_guard_triggers;
    uint32_t t1_min_viable_slots;
} q4_ecache_w2_moe_stats_t;

void     q4_ecache_get_w2_moe_stats(const struct q4_expert_cache *ec,
                                    q4_ecache_w2_moe_stats_t *out);
void     q4_ecache_set_w2_moe_flags(struct q4_expert_cache *ec, uint32_t flags);
uint32_t q4_ecache_get_w2_moe_flags(const struct q4_expert_cache *ec);
void     q4_ecache_set_bank_ab_pin_enabled(struct q4_expert_cache *ec, bool enable);
bool     q4_ecache_get_bank_ab_pin_enabled(const struct q4_expert_cache *ec);
void     q4_ecache_get_goodpred_decision(const struct q4_expert_cache *ec,
                                         q4_goodpred_decision_t *out_dec);
uint32_t q4_ecache_seed_layer_coact_cluster(const struct q4_expert_cache *ec,
                                            uint32_t layer_id,
                                            uint32_t seed_cap,
                                            float lambda_coact,
                                            uint16_t *out_seed,
                                            float *out_scores_opt);
int      q4_ecache_plan_8gb_t1_nctx_guard(struct q4_expert_cache *ec,
                                          uint32_t ram_budget_mb,
                                          uint64_t effective_budget_bytes,
                                          double sys_mem_total_mb,
                                          uint64_t available_pool_bytes,
                                          uint32_t requested_n_ctx,
                                          uint32_t kv_bytes_per_tok,
                                          bool explicit_n_ctx_override,
                                          q4_t1_exp_floor_plan_t *out_plan);

#ifdef __cplusplus
}
#endif

#endif /* Q4_MOE_DP_SCHED_H */
