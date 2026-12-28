/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * sampler_neon.h - 248K-vocab ARM64 NEON direct-logits Top-K + fused penalties
 *
 * Clean-room C11 + ARMv8.2-A NEON implementation for Qwen4-35B-A3B (V=248,320):
 *   - Single-pass 16-wide NEON (4x-unrolled vmaxnmq_f32 / vcgtq_f32) threshold
 *     pre-filter avoiding full-vocab sorting on every token and 6-row verify burst.
 *   - O(1) sparse penalty fusion (repetition + presence + frequency penalties)
 *     via the exact set-partition identity TopK(U u P) == TopK(TopK(U) u P),
 *     guaranteeing 0-ULP greedy parity and bit-exact canonical Top-K/Top-p parity
 *     for BOTH monotonic and non-monotonic penalty configurations.
 *   - Bit-exact C11 scalar fallback on non-AArch64 hosts (x86_64 unit tests).
 */
#ifndef Q4_SAMPLER_NEON_H
#define Q4_SAMPLER_NEON_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct q4_neon_cand {
    float   val;
    int32_t id;
} q4_neon_cand_t;

typedef struct q4_neon_penalty_cfg {
    float   repetition_penalty; /* 1.0f = disabled; >0 applied as v/p if v>0 else v*p */
    float   presence_penalty;   /* 0.0f = disabled; flat subtraction if count >= 1 */
    float   frequency_penalty;  /* 0.0f = disabled; subtracted as freq_pen * count */
    int32_t rep_window;         /* <=0 uses full recent[] slice; default 64 */
} q4_neon_penalty_cfg_t;

/* Exact canonical NaN-safe argmax over logits[0..vocab-1].
 * Breaks ties deterministically by smallest token id. */
int32_t q4_sampler_neon_argmax(const float *logits, size_t vocab);

/* Exact canonical NaN-safe argmax with fused repetition + presence + frequency
 * penalties over recent[0..n_recent-1] (0 extra heap allocations). */
int32_t q4_sampler_neon_argmax_penalized(const float *logits,
                                         size_t vocab,
                                         const q4_neon_penalty_cfg_t *pcfg,
                                         const int32_t *recent,
                                         size_t n_recent);

/* Exact single-pass NEON direct-logits Top-K selection with fused repetition,
 * presence, and frequency penalties (MNN#5339 NaN-last ordering).
 *
 * Writes min(k, vocab) entries into out_cands[0..returned-1] sorted strictly by
 * (val DESC, id ASC), with NaN ranked strictly LAST (behind -INFINITY).
 * Requires out_cands capacity >= min(k, vocab). Returns count written. */
size_t q4_sampler_neon_topk_fused(const float *logits,
                                  size_t vocab,
                                  size_t k,
                                  const q4_neon_penalty_cfg_t *pcfg,
                                  const int32_t *recent,
                                  size_t n_recent,
                                  q4_neon_cand_t *out_cands);

/* Dynamic-threshold full-vocab pre-filter (used when top_k <= 0 / disabled):
 * finds exact penalized max_l in one 32-wide NEON pass, then collects all
 * tokens with penalized_logit >= (max_l - margin) into out_cands (up to cap),
 * sorted by (val DESC, id ASC). Guarantees >= 1 candidate (max_l token).
 * Returns count written, or (size_t)-1 if surviving count exceeds out_cap. */
size_t q4_sampler_neon_filter_above(const float *logits,
                                    size_t vocab,
                                    float margin_below_max,
                                    const q4_neon_penalty_cfg_t *pcfg,
                                    const int32_t *recent,
                                    size_t n_recent,
                                    q4_neon_cand_t *out_cands,
                                    size_t out_cap,
                                    float *out_max_logit);

/* Pre-computed max_l variant of q4_sampler_neon_filter_above (avoids redundant argmax pass). */
size_t q4_sampler_neon_filter_above_with_max(const float *logits,
                                             size_t vocab,
                                             float max_l,
                                             int32_t max_id,
                                             float margin_below_max,
                                             const q4_neon_penalty_cfg_t *pcfg,
                                             const int32_t *recent,
                                             size_t n_recent,
                                             q4_neon_cand_t *out_cands,
                                             size_t out_cap);

/* v4.2 (ik#3277): Exact FP64 full-vocab softmax partition sum Z = sum exp((v - max_l)/T)
 * with NEON exp-cutoff block skip (-88.0f*T) and O(1) sparse penalty fusion. */
double q4_sampler_neon_softmax_sum_f64(const float *logits,
                                       size_t vocab,
                                       float max_l,
                                       float temp,
                                       const q4_neon_penalty_cfg_t *pcfg,
                                       const int32_t *recent,
                                       size_t n_recent);

/* v4.2 (ik#3277): Zero-sort, zero-alloc pure temperature draw (top_k<=0, min_p<=0, top_p>=1). */
int32_t q4_sampler_neon_sample_nosort(const float *logits,
                                      size_t vocab,
                                      float max_l,
                                      float temp,
                                      double z_sum,
                                      float u_draw,
                                      const q4_neon_penalty_cfg_t *pcfg,
                                      const int32_t *recent,
                                      size_t n_recent);

/* v4.2 (ik#3277): Zero-sort, zero-alloc coupled Exponential-Race draw (top_k<=0, min_p<=0, top_p>=1). */
int32_t q4_sampler_neon_sample_coupled_nosort(const float *logits,
                                              size_t vocab,
                                              float max_l,
                                              float temp,
                                              uint64_t step_seed,
                                              const q4_neon_penalty_cfg_t *pcfg,
                                              const int32_t *recent,
                                              size_t n_recent);

/* v4.2 (ik#3277): Zero-sort, zero-alloc dense probability vector builder (top_k<=0, min_p<=0, top_p>=1). */
void q4_sampler_neon_build_probs_nosort(const float *logits,
                                        size_t vocab,
                                        float max_l,
                                        float temp,
                                        double z_sum,
                                        const q4_neon_penalty_cfg_t *pcfg,
                                        const int32_t *recent,
                                        size_t n_recent,
                                        float *out_probs);

/* Batched multi-row Top-K (e.g., B=1..8 speculative verify bursts):
 * logits_batch has row stride `vocab` floats (rows = n_rows).
 * out_cands_batch has row stride `k` entries; out_counts[r] receives count for row r. */
void q4_sampler_neon_topk_batch(const float *logits_batch,
                                size_t n_rows,
                                size_t vocab,
                                size_t k,
                                const q4_neon_penalty_cfg_t *pcfg,
                                const int32_t *recent,
                                size_t n_recent,
                                q4_neon_cand_t *out_cands_batch,
                                size_t *out_counts);

#ifdef __cplusplus
}
#endif

#endif /* Q4_SAMPLER_NEON_H */
