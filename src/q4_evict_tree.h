/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_evict_tree.h - Clean-Room EVICT / CaDDTree Unimodal Per-Step Utility
 *                   Pruning, Calibrated Astra-Tree (tau_rank=1.5, beta0/deep=0.5,
 *                   Full-Vocab rest_mass), EcoSpec Residency Cost (12.6 us vs
 *                   223 us), & K=12..16 Suffix/SAM/CodePLD Tail Stitching
 *
 * Strictly valid ISO C11 (zero dynamic allocations, zero external dependencies,
 * binary-compatible with Harmony's K<=16 TreeWY GDN verifier & K<=8 Astra-Tree,
 * 0.000% distribution distortion / 0 Sacred Quran drift!).
 *
 * Synthesized Clean-Room Foundations:
 *   - EVICT (arXiv:2605.00342) & CaDDTree (arXiv:2606.01813, MIT):
 *       Exact per-step throughput maximization:
 *         k* = argmax_k (1 + sum_{j=1}^k prod_{i=1}^j p_i) / (T_draft + T_verify(k+1))
 *       active on BOTH 16 GB RAM-resident AND 8 GB UFS spill tiers.
 *   - EcoSpec (arXiv:2607.12696) & S2-MoE Exact Routing Pruner (arXiv:2608.15018, MIT):
 *       SM8850 per-expert residency cost accounting (12.6 us RAM hit vs 223 us
 *       UFS 4.1 cold miss) + cold-expert tie-breaking during tree expansion.
 *   - Calibrated DFlash-2 Lattice Tree (llama.cpp#36131 MIT, vLLM#78331 Apache-2.0)
 *     + DForkTree Full-Vocab rest_mass Retention (arXiv:2611.12356 Apache-2.0):
 *       Ranks candidate edges with calibrated tau_rank=1.5 & beta0/beta_deep=0.5
 *       while preserving exact uncalibrated target-temperature q_prob and full-
 *       vocab tail mass (248,304 non-top-16 tokens) for lossless TV=0 verification.
 *   - K=12..16 Zero-Draft-Cost Tail Stitching:
 *       Extends high-confidence neural leaves up to the TreeWY / HMX M=16 cliff
 *       using SuffixDecoding / SAM / CodePLD-N6 / Token Recycling tails strictly
 *       when incremental EVICT throughput theta(k+1) > theta(k).
 */
#ifndef Q4_EVICT_TREE_H
#define Q4_EVICT_TREE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#define Q4_EVICT_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
extern "C" {
#else
#define Q4_EVICT_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

/* =========================================================================
 * 1. Hardware & Algorithmic Constants (SM8850 Qwen4-35B-A3B 2.02 bpw)
 * ========================================================================= */

#define Q4_EVICT_MAX_K                16u     /* TreeWY / HMX M=16 cliff */
#define Q4_EVICT_MAX_DRAFT            15u     /* Q4_EVICT_MAX_K - 1 */
#define Q4_EVICT_SEL_TOP_K            16u     /* DFlash-2 CandidateSelector top-16 */
#define Q4_EVICT_NO_PARENT            0xFFu
#define Q4_EVICT_VOCAB_DEFAULT        248320u /* Qwen4-35B-A3B vocab (248,304 tail outside top-16) */

/* Calibrated lattice defaults (llama.cpp#36131 + vLLM#78331) */
#define Q4_EVICT_DEFAULT_TAU_RANK     1.5f
#define Q4_EVICT_DEFAULT_BETA0        0.5f
#define Q4_EVICT_DEFAULT_BETA_DEEP    0.5f

/* Verbatim SM8850 EcoSpec per-expert latency constants (592 KiB/expert @ 2.02 bpw) */
#define Q4_EVICT_ECOSPEC_HIT_US       12.6f   /* RAM-resident LPDDR5X read/unpack (us/expert) */
#define Q4_EVICT_ECOSPEC_MISS_US      223.0f  /* 8 GB UFS 4.1 cold miss stall (us/expert) */
#define Q4_EVICT_DEFAULT_N_LAYERS     40u
#define Q4_EVICT_DEFAULT_DENSE_MS     24.8f   /* B=1 dense trunk + GDN S DDR roofline floor (ms) */
#define Q4_EVICT_DEFAULT_TOK_SLOPE_MS 1.25f   /* Linear per-token attention/GDN/HC slope (ms/tok) */
#define Q4_EVICT_DEFAULT_DRAFT_MS     10.5f   /* Post-B1 DFlash-2 B=8 draft latency (ms) */

/* =========================================================================
 * 2. SM8850 Roofline + EcoSpec Residency Cost Model
 * ========================================================================= */

typedef struct q4_evict_cost_model {
    bool     is_8gb_ufs;                        /* false = 16 GB RAM-resident; true = 8 GB UFS spill */
    uint32_t n_layers;                          /* Trunk layers (default 40) */
    float    dense_base_ms;                     /* Fixed non-MoE verify base latency (ms) */
    float    per_tok_ms;                        /* Linear per-token verify slope (ms/tok) */
    float    hit_expert_us;                     /* EcoSpec RAM-hit cost per expert (default 12.6 us) */
    float    miss_expert_us;                    /* EcoSpec UFS-miss cost per expert (default 223.0 us) */
    float    cache_hit_rate;                    /* Live MoE cache hit fraction in [0.0..1.0] */
    float    draft_ms_ema;                      /* Live EMA of neural draft latency (ms) */
    uint32_t draft_samples;
    float    verify_ms_ema[Q4_EVICT_MAX_K + 1u];/* Live per-K verify latency EMA (indices 1..16) */
    uint32_t verify_samples[Q4_EVICT_MAX_K + 1u];
} q4_evict_cost_model_t;

/* Linear EVICT utility optimization plan */
typedef struct q4_evict_linear_plan {
    uint32_t optimal_k;        /* Optimal verify batch K* = 1 + n_keep in [min_k..max_k] */
    uint32_t n_keep_draft;     /* Optimal draft tokens to verify (K* - 1) in [0..15] */
    float    expected_al;      /* 1 + sum_{j=1}^{n_keep} prod_{i=1}^j p_i */
    float    est_step_ms;      /* T_draft + T_verify(K*) */
    float    best_tok_per_ms;  /* Maximal throughput theta(K*) (tokens/ms) */
    float    k1_tok_per_ms;    /* Baseline K=1 throughput 1 / (T_draft + T_verify(1)) */
    bool     trimmed;          /* true iff n_keep_draft < n_draft */
} q4_evict_linear_plan_t;

/* Ancestor-closed tree prefix EVICT/EcoSpec optimization plan (for live Astra/Spine/TRec trees) */
typedef struct q4_evict_tree_prefix_plan {
    uint32_t optimal_k;                      /* Optimal ancestor-closed prefix K* in [min_k..k_nodes] */
    float    expected_al;                    /* Calibrated 1 + sum_{i=1}^{K*-1} cal_reach[i] */
    float    est_step_ms;                    /* T_draft + T_verify(K*) */
    float    best_tok_per_ms;                /* Maximal throughput theta(K*) (tokens/ms) */
    float    full_tok_per_ms;                /* Unpruned throughput theta(k_nodes) (tokens/ms) */
    float    k1_tok_per_ms;                  /* Baseline K=1 throughput 1 / (T_draft + T_verify(1)) */
    float    cal_reach[Q4_EVICT_MAX_K];      /* Calibrated per-node reach probs [0..k_nodes-1] */
    bool     trimmed;                        /* true iff optimal_k < k_nodes */
} q4_evict_tree_prefix_plan_t;

/* Calibrated tree builder configuration */
typedef struct q4_evict_tree_cfg {
    uint32_t min_k;            /* Minimum total nodes K in [1..16] (default 2) */
    uint32_t max_k;            /* Maximum total nodes K in [1..16] (default 8; 16 w/ TreeWY) */
    uint32_t max_branch;       /* Max children per expanded node (default 4) */
    float    tau_rank;         /* Calibrated ranking temperature (default 1.5f; 1.0 = uncalib) */
    float    beta0;            /* Depth-0 edge calibration exponent (default 0.5f) */
    float    beta_deep;        /* Depth>=1 edge calibration exponent (default 0.5f) */
    float    target_temp;      /* Target sampling temperature (<=0.0f => greedy/1.0f q_prob) */
    float    ecospec_weight;   /* Cold-expert penalty scale in [0.0..1.0] (default 1.0 on 8 GB) */
    bool     enable_evict_stop;/* Apply exact EVICT/CaDDTree throughput stopping (default true) */
    bool     retain_rest_mass; /* Include full-vocab rest_mass outside top-K (default true) */
} q4_evict_tree_cfg_t;

/* Ancestor-closed K<=16 calibrated tree output (TreeWY & Astra-Tree compatible!) */
typedef struct q4_evict_tree {
    uint32_t k_nodes;                              /* Total nodes K in [1..16] (node 0 = anchor) */
    uint32_t n_forks;                              /* Total fork edges (sum(max(0, out_deg-1))) */
    uint32_t n_stitched_tail;                      /* Tail nodes appended via q4_evict_stitch_tail */
    int32_t  tokens[Q4_EVICT_MAX_K];               /* Node token IDs (tokens[0] = anchor) */
    uint8_t  parent[Q4_EVICT_MAX_K];               /* parent[0]=0xFF; parent[i]<i for i>=1 */
    uint8_t  depth[Q4_EVICT_MAX_K];                /* depth[0]=0; depth[i]=depth[parent[i]]+1 */
    uint8_t  is_fork_child[Q4_EVICT_MAX_K];        /* 1 iff non-primary sibling under parent */
    uint8_t  is_stitched[Q4_EVICT_MAX_K];          /* 1 iff appended by Suffix/SAM/CodePLD tail */
    float    reach_prob_exact[Q4_EVICT_MAX_K];     /* Exact uncalibrated reach prob (w/ rest_mass) */
    float    edge_prob_exact[Q4_EVICT_MAX_K];      /* Exact uncalibrated q_prob (for TV=0 verify!) */
    float    reach_prob_rank[Q4_EVICT_MAX_K];      /* Calibrated ranking score (tau_rank/beta) */
    float    extra_cold_ms[Q4_EVICT_MAX_K];        /* Cumulative EcoSpec cold-expert penalty (ms) */
    float    expected_al;                          /* Exact sum_{i=0}^{k-1} reach_prob_exact[i] */
    float    est_step_ms;                          /* T_draft + T_verify(k_nodes) + cold_ms */
    float    est_tok_per_ms;                       /* expected_al / est_step_ms */
    bool     evict_pruned;                         /* true iff EVICT stopped before max_k */
} q4_evict_tree_t;

/* Exact lossless verification result (greedy T==0 and stochastic T>0) */
typedef struct q4_evict_verify_result {
    uint8_t  win_path[Q4_EVICT_MAX_K];      /* Root-to-accepted node indices [0..n_keep-1] */
    int32_t  emitted_toks[Q4_EVICT_MAX_K];  /* Exact accepted draft tokens + bonus/corr token */
    uint32_t n_keep;                        /* 1..k_nodes (= 1 + n_accepted) */
    uint32_t n_accepted;                    /* 0..k_nodes - 1 */
    uint32_t n_emitted;                     /* Always n_accepted + 1 */
    int32_t  bonus_or_corr_tok;             /* Final emitted target token */
    bool     took_fork;                     /* true iff winning path took an is_fork_child node */
    bool     took_stitched;                 /* true iff winning path accepted >= 1 stitched node */
} q4_evict_verify_result_t;

/* =========================================================================
 * 3. Cold-Path Configuration & Environment Helpers
 * ========================================================================= */

void  q4_evict_cost_model_init(q4_evict_cost_model_t *cm, bool is_8gb_ufs);
void  q4_evict_tree_cfg_default(q4_evict_tree_cfg_t *cfg, bool is_8gb_ufs);
float q4_evict_parse_env_tau(const char *val);
float q4_evict_env_tau(void);
bool  q4_evict_env_enabled(void);

/* =========================================================================
 * 4. SM8850 Unique-Expert & EcoSpec Cost Model Functions
 * ========================================================================= */

/* Verbatim SM8850 Qwen4-35B-A3B unique routed experts/layer u(K) for K in [0..16]. */
float q4_evict_sm8850_unique_experts(uint32_t k);

/* Record live hardware timings and decode MoE cache hit rate [0..100] into EMA. */
void  q4_evict_cost_model_observe(q4_evict_cost_model_t *cm,
                                  uint32_t verify_k,
                                  float draft_ms,
                                  float verify_ms,
                                  float cache_hit_pct);

/* Compute full calibrated verification latency curve T_verify[1..16] (ms). */
void  q4_evict_build_verify_curve(const q4_evict_cost_model_t *cm,
                                  float out_verify_ms[Q4_EVICT_MAX_K + 1u]);

/* Convenience single-K verify latency query (ms) for K in [1..16]. */
float q4_evict_verify_ms_for_k(const q4_evict_cost_model_t *cm, uint32_t k);

/* EcoSpec marginal latency (ms) for activating `n_hot` RAM-resident experts
 * (12.6 us each) and `n_cold` UFS-spilled experts (223.0 us each). */
float q4_evict_ecospec_marginal_ms(const q4_evict_cost_model_t *cm,
                                   uint32_t n_hot_experts,
                                   uint32_t n_cold_experts);

/* =========================================================================
 * 5. Exact Per-Step EVICT Linear Utility Solver (16 GB & 8 GB)
 * ========================================================================= */

/* Computes exact global argmax k* maximizing:
 *   theta(k) = (1 + sum_{j=1}^k prod_{i=1}^j slot_probs[i-1]) / (T_draft + T_verify(k+1))
 * Returns 0 on success, -1 on invalid arguments. */
int q4_evict_choose_k_linear(const q4_evict_cost_model_t *cm,
                             const float *slot_probs,
                             uint32_t n_draft,
                             uint32_t min_k,
                             uint32_t max_k,
                             q4_evict_linear_plan_t *out_plan);

/* Exact per-step EVICT/EcoSpec prefix pruning over an already-ordered ancestor-closed tree
 * (e.g. live DSP Astra-Tree, Spine tree, or Token Recycling BFS tree):
 *   - Reconstructs calibrated edge probabilities e_cal = (reach[i] / reach[parent[i]])^tau_rank
 *     (correcting DSP top-16 uncalibrated softmax inflation on low-confidence EN/AR spans while
 *      leaving high-confidence Code chains untouched).
 *   - Finds global argmax K* in [min_k..k_nodes] maximizing
 *       theta(K) = (1 + sum_{i=1}^{K-1} cal_reach[i]) / (T_draft + T_verify(K)).
 *   - Pass draft_ms_override < 0.0f to use cm->draft_ms_ema (neural drafter), or 0.0f for
 *     zero-draft-cost CPU drafters (Token Recycling / SAM / SuffixTree).
 * Returns 0 on success, -1 on invalid arguments. */
int q4_evict_choose_tree_prefix(const q4_evict_cost_model_t *cm,
                                const uint8_t *parent_idx,
                                const float *reach_probs_draft,
                                uint32_t k_nodes,
                                float tau_rank,
                                uint32_t min_k,
                                float draft_ms_override,
                                q4_evict_tree_prefix_plan_t *out_plan);

/* =========================================================================
 * 6. Calibrated Transition Scoring (tau_rank + beta0/deep + Full-Vocab rest_mass)
 * ========================================================================= */

/* Scores one CandidateSelector transition row of `n_cand` (<= 16) raw logits:
 *   - If `isfinite(lse_full_vocab)` and `retain_rest_mass == true`, retains the
 *     exact probability mass outside the top-n_cand shortlist (248,304 vocab tail)
 *     so low-confidence Arabic/prose distributions are never inflated 2-3x!
 *   - `out_p_exact[j]` receives exact uncalibrated probabilities (at target_temp)
 *     for lossless TV=0 verification and exact expected acceptance accounting.
 *   - `out_p_rank[j]` receives calibrated edge ranking weights using `tau_rank`
 *     and `beta = (depth == 0 ? beta0 : beta_deep)`.
 * Returns 0 on success, -1 on invalid arguments. */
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
                                  float *out_rest_mass);

/* Exact backward Bellman DP over calibrated [n_slots][top_k][top_k] transitions:
 *   V[n_slots][k] = 0
 *   V[i][p]       = max_k p_rank_trans[i][p][k] * (1 + V[i+1][k])   for i = n_slots-1..1 */
void q4_evict_bellman_dp_solve(const float *p_rank_trans,
                               uint32_t n_slots,
                               uint32_t top_k,
                               float *out_v_dp);

/* =========================================================================
 * 7. Calibrated EVICT/CaDDTree + EcoSpec Best-First Tree Builder (K <= 16)
 * ========================================================================= */

/* Build an ancestor-closed calibrated tree up to cfg->max_k (<= 16) from:
 *   - t_ids[n_slots * top_k]: candidate token IDs per slot
 *   - p_rank_trans[n_slots * top_k * top_k]: calibrated transition ranking probs
 *   - p_exact_trans[n_slots * top_k * top_k]: exact uncalibrated probs (w/ rest_mass)
 *   - cand_cold_experts_opt[n_slots * top_k]: OPTIONAL predicted incremental cold
 *     UFS experts per candidate (NULL on 16 GB or when unavailable)
 * When cfg->enable_evict_stop is true, trims the popped sequence to the exact
 * global throughput optimum K* = argmax_n theta(n) in [min_k..max_k].
 * Returns 0 on success, -1 on invalid arguments. */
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
                        q4_evict_tree_t *out_tree);

/* =========================================================================
 * 8. K=12..16 Suffix / SAM / CodePLD / TokenRecycling Tail Stitching Helper
 * ========================================================================= */

/* Extends `tree` from `attach_node` (e.g., highest-reach leaf) up to `max_k` (<= 16)
 * using zero-draft-cost tail tokens (`tail_tokens[0..n_tail-1]`, `tail_probs[0..n_tail-1]`)
 * from SuffixDecoding / SAM / CodePLD-N6 / Token Recycling.
 * Only commits the prefix of tail tokens that STRICTLY improves EVICT throughput
 * theta(k) > theta_before (accounting for incremental SM8850 MoE u(K) cost!).
 * Returns number of tail nodes stitched (0 if none improve throughput). */
uint32_t q4_evict_stitch_tail(const q4_evict_cost_model_t *cm,
                              q4_evict_tree_t *tree,
                              uint32_t attach_node,
                              const int32_t *tail_tokens,
                              const float *tail_probs,
                              uint32_t n_tail,
                              uint32_t max_k,
                              uint32_t vocab_size);

/* =========================================================================
 * 9. Validation, TreeWY Export & 0.000% Lossless Verification Helpers
 * ========================================================================= */

bool q4_evict_tree_validate(const q4_evict_tree_t *tree, uint32_t vocab_size);

/* Export ancestor-closed parent[0..k-1] array compatible with q4_treewy_build_topo(). */
int  q4_evict_tree_to_treewy_parent(const q4_evict_tree_t *tree,
                                    uint8_t out_parent[Q4_EVICT_MAX_K],
                                    uint32_t *out_k);

/* Exact T == 0 greedy tree verification (0.000% Sacred Quran / AR drift). */
int  q4_evict_verify_tree_greedy(const q4_evict_tree_t *tree,
                                 const int32_t *target_argmax,
                                 uint32_t vocab_size,
                                 q4_evict_verify_result_t *out);

/* Exact TV == 0 lossless T > 0 verification for deterministic calibrated trees:
 * At each node u with target probability distribution p_u[0..vocab-1] and children
 * C(u), accepts child c with exact probability p_u(c) (maximal multi-branch sum
 * S = sum_{c in C(u)} p_u(c)), else samples from exact residual p_u restricted to
 * V \ C(u). Strictly preserves target distribution P(X = v) == p_u(v) for ALL v! */
int  q4_evict_verify_tree_stochastic(const q4_evict_tree_t *tree,
                                     const float *target_probs_flat,
                                     uint32_t vocab_size,
                                     uint64_t *rng_state,
                                     q4_evict_verify_result_t *out);

#ifdef __cplusplus
}
#endif

#endif /* Q4_EVICT_TREE_H */
