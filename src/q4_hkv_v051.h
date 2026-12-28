/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * src/q4_hkv_v051.h - Clean-Room C11 HorizonKV v0.2.1-v0.5.1 Enhancements
 *                     for Harmony Engine (Qwen4-35B-A3B 10-Layer QSA + GDN)
 *
 * Modular, zero-collision companion to include/q4_flashadapter_kv.h,
 * src/q4_kv_snapshot.h, and src/q4_kv_aead.h covering:
 *   1. layer % R Staggered QSA Block Refresh + cos < 0.55-Guarded ri=16 Policy
 *      (conservative default R=8; opt-in up to R=16 strictly drift-guarded)
 *   2. Layerwise Prefill L4 KV Spill Planner & Single-Layer Streaming Executor
 *      (spill KV pages layer-by-layer during 32K-1M prefill -> -3+ GiB peak RAM)
 *   3. Width-Debiased SBOX Upper-Bound Stage-1a Pruning (0 extra disk bytes,
 *      outward-rounded quantized bounds + Cauchy-Schwarz ball bound -> 100% recall)
 *   4. Active <think> Draft-Page Garbage Collection (Delta-Softmax + 0 B UFS
 *      draft wear + hole-free Survival-Time RoPE phase-shift compaction)
 *   5. Adaptive 3-Tier Host-RAM / UFS Auto-Tiering Policy (16 GB Host-RAM vs
 *      12 GB Hybrid vs 8 GB O_DIRECT UFS, unified KV+SBOX+MoE+Engram budget)
 *   6. Ephemeral ARMv8 AES-256-GCM AEAD + 0 ms Crypto-Shredding (src/q4_kv_aead.h)
 *   7. Generation-Isolated Append-Only .q4state Delta Log (multi-branch edit,
 *      instant rollback, crash-safe CRC32-chained trailer, 0 base-state rewrites)
 *
 * Strictly valid ISO C11, binary-identical on-disk ABI across LP64 & ILP32.
 */
#ifndef Q4_HKV_V051_H
#define Q4_HKV_V051_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "q4_flashadapter_kv.h"
#include "q4_kv_aead.h"
#include "q4_kv_snapshot.h"
#include "q4_runtime.h"

#ifdef __cplusplus
#define Q4_HKV_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
extern "C" {
#else
#define Q4_HKV_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

/* =========================================================================
 * 0. Status Codes & Canonical HorizonKV v0.5.1 Constants
 * ========================================================================= */

#define Q4_HKV_OK                    0
#define Q4_HKV_ERR_INVALID_ARG      (-1)
#define Q4_HKV_ERR_OOM              (-2)
#define Q4_HKV_ERR_OVERFLOW         (-3)
#define Q4_HKV_ERR_NONFINITE        (-4)
#define Q4_HKV_ERR_STATE            (-5)
#define Q4_HKV_ERR_IO               (-6)
#define Q4_HKV_ERR_CORRUPT          (-7)
#define Q4_HKV_ERR_NOT_FOUND        (-8)
#define Q4_HKV_ERR_CRYPTO           (-9)
#define Q4_HKV_ERR_BUDGET           (-10)

/* Enhancement 1: Staggered refresh & guarded ri=16 policy constants */
#define Q4_HKV051_REFRESH_MIN             1u
#define Q4_HKV051_REFRESH_DEFAULT         8u     /* Conservative default until Rule-1 confirms ri=16 */
#define Q4_HKV051_REFRESH_MAX             16u    /* Opt-in max when drift-guarded (cos >= 0.55) */
#define Q4_HKV051_DRIFT_TAU_MIN           0.55f  /* Mandatory minimum cosine threshold for R > 1 */
#define Q4_HKV051_DRIFT_TAU_DEFAULT       0.55f

/* Enhancement 3: SBOX Stage-1a pruning constants (0 extra disk bytes!) */
#define Q4_HKV_SBOX_IDX_DIM               Q4_FA_IDX_DIM    /* 128 */
#define Q4_HKV_SBOX_IDX_HEADS             Q4_FA_IDX_HEADS  /* 4 */
#define Q4_HKV_SBOX_DEFAULT_WIDTH         64u              /* 64 R=4 blks = 256 toks/SBOX */
#define Q4_HKV_SBOX_DEBIAS_ALPHA_DEFAULT  1.0f

/* Enhancement 4: Active <think> Draft-Page GC constants */
#define Q4_HKV_THINK_PAGE_TOKS            Q4_FA_TOKENS_PER_PAGE /* 8 tokens/page */
#define Q4_HKV_THINK_KV_FLOATS            (Q4_FA_KV_HEADS * Q4_FA_HEAD_DIM) /* 512 */
#define Q4_HKV_THINK_DEFAULT_PRUNE_TAU    0.01f

/* Enhancement 7: Generation-Isolated Append-Only .q4state Delta Log ABI */
#define Q4_DLOG_HDR_MAGIC                 0x4C443451u /* "Q4DL" LE */
#define Q4_DLOG_HDR_VERSION               1u
#define Q4_DLOG_HDR_BYTES                 128u
#define Q4_DLOG_REC_MAGIC                 0x52443451u /* "Q4DR" LE */
#define Q4_DLOG_REC_HDR_BYTES             64u
#define Q4_DLOG_TRAILER_MAGIC             0x54443451u /* "Q4DT" LE */
#define Q4_DLOG_TRAILER_BYTES             32u
#define Q4_DLOG_FLAG_AEAD                 (1u << 0)
#define Q4_DLOG_FLAG_IDENTITY             (1u << 1)
#define Q4_DLOG_BASE_GDN_STATE_BYTES      (615ULL * 1024ULL * 1024ULL / 10ULL) /* 61.5 MiB nominal base */
#define Q4_DLOG_MAX_REC_PAYLOAD_BYTES     (64ULL * 1024ULL * 1024ULL)

/* =========================================================================
 * 1. Enhancement 1: layer % R Staggered QSA Refresh + Guarded ri=16 Policy
 * ========================================================================= */

typedef enum q4_hkv_refresh_reason_e {
    Q4_HKV_REFRESH_NONE       = 0u, /* Reused cached working set (0 UFS refresh reads) */
    Q4_HKV_REFRESH_COLD_INIT  = 1u, /* Initial working set population */
    Q4_HKV_REFRESH_SCHEDULED  = 2u, /* Staggered (step + layer) % R == 0 or period cap */
    Q4_HKV_REFRESH_DRIFT      = 3u, /* Query cosine < drift_cos_tau (mandatory safety guard) */
    Q4_HKV_REFRESH_SEQ_JUMP   = 4u  /* Context length jumped > recent window */
} q4_hkv_refresh_reason_t;

typedef struct q4_hkv_refresh_policy_s {
    uint32_t n_qsa_layers;        /* Default 10 (1..11) */
    uint32_t refresh_interval;    /* Default 8; opt-in up to 16 when allow_extended_ri16 */
    float    drift_cos_tau;       /* Mandatory >= 0.55f when refresh_interval > 1 */
    uint32_t recent_seq_window;   /* Default 128 (Q4_FA_RECENT_TOKENS) */
    bool     stagger_by_layer;    /* Default true: (step + layer) % R eliminates sync spikes */
    bool     has_drift_guard;     /* Must be true whenever refresh_interval > 1 */
    bool     allow_extended_ri16; /* Default false (conservative <=8); true enables guarded R<=16 */
} q4_hkv_refresh_policy_t;

typedef struct q4_hkv_refresh_decision_s {
    bool                    should_refresh;
    q4_hkv_refresh_reason_t reason;
    float                   query_cosine;
    uint32_t                steps_since_refresh;
    uint32_t                stagger_phase;
} q4_hkv_refresh_decision_t;

typedef struct q4_hkv_stagger_layer_s {
    bool     valid;
    uint64_t last_refresh_step;
    uint32_t last_seq_len;
    float    last_q_ix[Q4_FA_IDX_Q_FLOATS];
} q4_hkv_stagger_layer_t;

typedef struct q4_hkv_stagger_stats_s {
    uint64_t total_evals;
    uint64_t total_reuses;
    uint64_t cold_init_refreshes;
    uint64_t scheduled_refreshes;
    uint64_t drift_refreshes;
    uint64_t seq_jump_refreshes;
    uint32_t max_concurrent_steady_layers; /* Peak layers refreshed in any single decode step > 0 */
    uint32_t theoretical_stagger_peak;     /* ceil(n_qsa_layers / R) */
} q4_hkv_stagger_stats_t;

typedef struct q4_hkv_stagger_scheduler_s {
    q4_hkv_refresh_policy_t policy;
    q4_hkv_stagger_layer_t  layers[Q4_FA_MAX_QSA_LAYERS];
    uint64_t                cur_step_tracked;
    uint32_t                cur_step_refreshes;
    bool                    has_cur_step;
    q4_hkv_stagger_stats_t  stats;
} q4_hkv_stagger_scheduler_t;

void     q4_hkv_refresh_policy_default(q4_hkv_refresh_policy_t *out_policy);
int      q4_hkv_refresh_policy_validate(const q4_hkv_refresh_policy_t *policy);
uint32_t q4_hkv_stagger_max_concurrent_layers(uint32_t n_qsa_layers,
                                              uint32_t refresh_interval,
                                              bool stagger_by_layer);
bool     q4_hkv_stagger_phase_due(uint64_t decode_step,
                                  uint32_t qsa_slot,
                                  uint32_t n_qsa_layers,
                                  uint32_t refresh_interval,
                                  bool stagger_by_layer);

int  q4_hkv_stagger_init(q4_hkv_stagger_scheduler_t *sched,
                         const q4_hkv_refresh_policy_t *policy);
void q4_hkv_stagger_reset(q4_hkv_stagger_scheduler_t *sched);

/* Evaluate whether qsa_slot must refresh its working set at decode_step. */
int  q4_hkv_stagger_eval(q4_hkv_stagger_scheduler_t *sched,
                         uint32_t qsa_slot,
                         uint64_t decode_step,
                         uint32_t seq_len,
                         const float q_ix_512[Q4_FA_IDX_Q_FLOATS],
                         q4_hkv_refresh_decision_t *out_dec);

/* Record a completed refresh (updates anchor query, step, and concurrency telemetry). */
int  q4_hkv_stagger_commit_refresh(q4_hkv_stagger_scheduler_t *sched,
                                   uint32_t qsa_slot,
                                   uint64_t decode_step,
                                   uint32_t seq_len,
                                   const float q_ix_512[Q4_FA_IDX_Q_FLOATS],
                                   q4_hkv_refresh_reason_t reason);

/* Record a working-set reuse step. */
int  q4_hkv_stagger_commit_reuse(q4_hkv_stagger_scheduler_t *sched,
                                 uint32_t qsa_slot);

void q4_hkv_stagger_get_stats(const q4_hkv_stagger_scheduler_t *sched,
                              q4_hkv_stagger_stats_t *out_stats);

/* =========================================================================
 * 2. Enhancement 2: Layerwise Prefill L4 KV Spill Planner & Executor
 * ========================================================================= */

typedef struct q4_hkv_layerwise_plan_s {
    uint32_t n_qsa_layers;
    uint32_t prefill_tokens;
    uint32_t kv_bytes_per_tok_layer;
    uint32_t pages_per_layer;
    uint32_t chunk_tokens;               /* Multiple of 8 tokens/page fitting RAM budget */
    uint32_t chunks_per_layer;
    uint64_t multilayer_buffered_bytes;  /* Naive all-layers-in-RAM prefill peak */
    uint64_t single_layer_full_bytes;    /* Unchunked 1-layer RAM */
    uint64_t layerwise_peak_ram_bytes;   /* Actual layerwise staging peak <= ram_budget */
    uint64_t ram_saved_bytes;            /* multilayer_buffered_bytes - layerwise_peak_ram */
    uint64_t total_ufs_spill_bytes;      /* 4 KiB-aligned TQ-K4V3 UFS spill across all layers */
    double   multilayer_buffered_gib;
    double   layerwise_peak_ram_mib;
    double   ram_saved_gib;
    bool     within_ram_budget;
} q4_hkv_layerwise_plan_t;

int q4_hkv_layerwise_plan_compute(uint32_t n_qsa_layers,
                                  uint32_t prefill_tokens,
                                  uint32_t kv_bytes_per_tok_layer,
                                  uint64_t ram_budget_bytes,
                                  q4_hkv_layerwise_plan_t *out_plan);

/* Optional L4 page spill sink callback (invoked per 4 KiB page as soon as filled).
 * If aead_session is attached, ct_4096_opt / nonce_opt / tag_opt carry the encrypted page. */
typedef int (*q4_hkv_l4_page_sink_fn)(void *user,
                                      uint32_t qsa_slot,
                                      uint32_t page_id,
                                      const q4_fa_ufs_page_t *plain_page,
                                      const uint8_t *ct_4096_opt,
                                      const uint8_t *nonce_12_opt,
                                      const uint8_t *tag_16_opt);

typedef struct q4_hkv_layerwise_stats_s {
    uint32_t layers_completed;
    uint32_t active_layer_slot;       /* UINT32_MAX when no layer is resident */
    uint64_t tokens_ingested;
    uint64_t pages_spilled;
    uint64_t ufs_bytes_written;
    uint64_t current_staging_bytes;
    uint64_t peak_staging_bytes;
    uint64_t aead_pages_sealed;
} q4_hkv_layerwise_stats_t;

typedef struct q4_hkv_layerwise_prefill q4_hkv_layerwise_prefill_t;

/* Create a strict single-layer-at-a-time prefill L4 KV spill executor.
 * Attach fa_opt (spills directly into q4_flashadapter_kv_t) and/or sink_cb_opt,
 * plus optional aead_opt for at-rest page encryption. */
q4_hkv_layerwise_prefill_t *q4_hkv_layerwise_prefill_create(uint32_t n_qsa_layers,
                                                            uint64_t generation_id,
                                                            q4_flashadapter_kv_t *fa_opt,
                                                            q4_kv_aead_session_t *aead_opt,
                                                            q4_hkv_l4_page_sink_fn sink_cb_opt,
                                                            void *sink_user_opt);
void q4_hkv_layerwise_prefill_destroy(q4_hkv_layerwise_prefill_t *ctx);

/* Begin prefilling a single QSA layer; fails closed if another layer is still open. */
int  q4_hkv_layerwise_begin_layer(q4_hkv_layerwise_prefill_t *ctx, uint32_t qsa_slot);

/* Stream n_tokens (k[n,512], v[n,512], optional idx_k[n,128]) for the active layer,
 * immediately packing and spilling full 8-token 4 KiB pages to L4 UFS. */
int  q4_hkv_layerwise_ingest(q4_hkv_layerwise_prefill_t *ctx,
                             uint32_t start_pos,
                             const float *k_post_rope_nx512,
                             const float *v_nx512,
                             const float *idx_k_nx128_opt,
                             uint32_t n_tokens);

/* Flush any partial tail page and immediately reclaim all transient staging RAM
 * for the active layer before moving on to the next layer. */
int  q4_hkv_layerwise_finish_layer(q4_hkv_layerwise_prefill_t *ctx);

void q4_hkv_layerwise_get_stats(const q4_hkv_layerwise_prefill_t *ctx,
                                q4_hkv_layerwise_stats_t *out_stats);

/* =========================================================================
 * 3. Enhancement 3: Width-Debiased SBOX Upper-Bound Stage-1a Pruning
 *    (0 Extra Disk Bytes; Outward-Rounded Bounds -> 100% Exact Needle Recall!)
 * ========================================================================= */

typedef struct q4_hkv_sbox_s {
    uint32_t base_r4_blk;                   /* First R=4 indexer block covered */
    uint32_t n_blocks;                      /* Number of blocks in this super-box (>= 1) */
    uint32_t reserved;
    float    min_val;                       /* Quantization origin */
    float    scale;                         /* Positive step (>= 0); dequant = min_val + scale*q */
    float    max_dev_l2;                    /* Exact upper bound on max_{b} ||k_b - center||_2 */
    float    max_key_l2;                    /* Exact upper bound on max_{b} ||k_b||_2 */
    float    sum_half_widths;               /* sum_{d=0..127} r_d (for width debiasing) */
    float    l2_half_widths;                /* ||r||_2 */
    uint8_t  lo_q[Q4_HKV_SBOX_IDX_DIM];     /* Outward-rounded floor: dequant(lo_q) <= true lo */
    uint8_t  hi_q[Q4_HKV_SBOX_IDX_DIM];     /* Outward-rounded ceil:  dequant(hi_q) >= true hi */
} q4_hkv_sbox_t;

Q4_HKV_STATIC_ASSERT(sizeof(q4_hkv_sbox_t) == 292u, "q4_hkv_sbox_t must be exact 292 bytes");

typedef struct q4_hkv_sbox_index_s {
    uint32_t       sbox_width_blks;         /* R=4 blocks per super-box (e.g. 16, 32, 64) */
    uint32_t       n_sboxes;
    uint32_t       cap_sboxes;
    uint32_t       total_r4_blocks;
    uint64_t       ram_bytes;
    uint64_t       extra_disk_bytes;        /* ALWAYS 0ULL! */
    q4_hkv_sbox_t *boxes;
} q4_hkv_sbox_index_t;

typedef struct q4_hkv_sbox_prune_stats_s {
    uint32_t total_sboxes;
    uint32_t sboxes_opened;
    uint32_t sboxes_pruned;
    uint32_t total_blocks;
    uint32_t blocks_scored;
    uint32_t blocks_pruned;
    double   sbox_prune_ratio;
    double   block_prune_ratio;
    uint64_t extra_disk_bytes;              /* ALWAYS 0ULL */
} q4_hkv_sbox_prune_stats_t;

/* Callback invoked ONLY for unpruned SBOXes during Stage-1a branch-and-bound.
 * Writes exact 4-head ReLU scores for [base_r4_blk .. base_r4_blk + n_blocks - 1]. */
typedef int (*q4_hkv_sbox_score_blocks_fn)(void *user,
                                           uint32_t sbox_id,
                                           uint32_t base_r4_blk,
                                           uint32_t n_blocks,
                                           const float q_ix_512[Q4_FA_IDX_Q_FLOATS],
                                           float *out_scores);

/* Build a single sound outward-rounded SBOX from n_blocks FP32 [n_blocks, 128] keys. */
int q4_hkv_sbox_build_f32(uint32_t base_r4_blk,
                          const float *bk_f32_nx128,
                          uint32_t n_blocks,
                          q4_hkv_sbox_t *out_box);

/* Build a single sound outward-rounded SBOX from n_blocks FP16 [n_blocks, 128] keys. */
int q4_hkv_sbox_build_f16(uint32_t base_r4_blk,
                          const uint16_t *bk_f16_nx128,
                          uint32_t n_blocks,
                          q4_hkv_sbox_t *out_box);

typedef enum q4_hkv_sbox_rank_mode_e {
    /* Rule-1 verified split (Qwen4-35B-A3B 32K):
     *   - Qwen4 ReLU QSA (d=128): Dual(UB+Mid) avoids pre-ReLU width-clipping loss.
     *   - Linear GQA/MLA (no ReLU): Dual(UB+WDB) beats UB_only by +10..+17 pp recall. */
    Q4_HKV_SBOX_RANK_DUAL_UB_MID = 0u, /* Default for Qwen4 ReLU QSA Indexer */
    Q4_HKV_SBOX_RANK_DUAL_UB_WDB = 1u, /* Width-debiased priority for linear GQA/MLA */
    Q4_HKV_SBOX_RANK_UB_ONLY     = 2u  /* Pure admissible upper-bound ordering */
} q4_hkv_sbox_rank_mode_t;

/* Compute exact admissible 4-head ReLU upper bound U(q, B) >= max_{b in B} S(q, k_b),
 * midpoint score Mid(q, B) = sum_h max(0, <q_h, c_B>), and width-debiased score. */
int q4_hkv_sbox_eval_4h(const q4_hkv_sbox_t *box,
                        const float q_ix_512[Q4_FA_IDX_Q_FLOATS],
                        float debias_alpha,
                        float *out_upper_bound,
                        float *out_mid_score_opt,
                        float *out_debiased_score);

/* Standard linear GQA/MLA SBOX evaluation (no ReLU; single head d=128):
 * returns exact admissible upper bound U(q, B) and width-debiased score WDB(q, B). */
int q4_hkv_sbox_eval_linear_1h(const q4_hkv_sbox_t *box,
                               const float q_128[Q4_HKV_SBOX_IDX_DIM],
                               float debias_alpha,
                               float *out_upper_bound,
                               float *out_debiased_score);

/* Build / free a full SBOX index over n_r4_blocks cold QSAIndexer keys (0 disk bytes). */
int  q4_hkv_sbox_index_build_f32(q4_hkv_sbox_index_t *idx,
                                 const float *bk_f32_nx128,
                                 uint32_t n_r4_blocks,
                                 uint32_t sbox_width_blks);
int  q4_hkv_sbox_index_build_f16(q4_hkv_sbox_index_t *idx,
                                 const uint16_t *bk_f16_nx128,
                                 uint32_t n_r4_blocks,
                                 uint32_t sbox_width_blks);
void q4_hkv_sbox_index_destroy(q4_hkv_sbox_index_t *idx);

/* Exact Stage-1a Branch-and-Bound Top-K Block Selection:
 *   - Supports Q4_HKV_SBOX_RANK_DUAL_UB_MID (Qwen4 ReLU QSA default),
 *     Q4_HKV_SBOX_RANK_DUAL_UB_WDB (width-debiased linear GQA/MLA), or UB_ONLY.
 *   - Prunes any super-box with upper_bound < heap_min_score (0 UFS reads, 0 false negatives!).
 *   - Optional max_sboxes_to_open (0 = unlimited exact 100% recall; >0 = bounded shortlist). */
int q4_hkv_sbox_stage1a_topk(const q4_hkv_sbox_index_t *idx,
                             const float q_ix_512[Q4_FA_IDX_Q_FLOATS],
                             uint32_t topk_blocks,
                             float debias_alpha,
                             q4_hkv_sbox_rank_mode_t rank_mode,
                             uint32_t max_sboxes_to_open,
                             q4_hkv_sbox_score_blocks_fn score_cb,
                             void *score_user,
                             uint32_t *out_blk_ids,
                             float *out_blk_scores_opt,
                             uint32_t *out_n_blocks,
                             q4_hkv_sbox_prune_stats_t *out_stats_opt);

/* =========================================================================
 * 4. Enhancement 4: Active <think> Draft-Page GC (Delta-Softmax +
 *                   Hole-Free Survival-Time RoPE Phase-Shift Compaction)
 * ========================================================================= */

typedef enum q4_hkv_think_gc_mode_e {
    Q4_HKV_THINK_GC_DISCARD_ALL   = 0u, /* Reclaim 100% of <think> draft pages in RAM */
    Q4_HKV_THINK_GC_DELTA_SOFTMAX = 1u  /* Keep only pages with max Delta-Softmax >= prune_tau */
} q4_hkv_think_gc_mode_t;

typedef struct q4_hkv_think_gc_result_s {
    uint32_t draft_pages_total;
    uint32_t draft_pages_reclaimed;
    uint32_t draft_pages_promoted;
    uint32_t draft_tokens_reclaimed;
    uint32_t draft_tokens_promoted;
    uint32_t new_committed_len;       /* Contiguous hole-free survival length */
    uint64_t ram_bytes_reclaimed;
    uint64_t ufs_bytes_avoided;       /* 4096 * draft_pages_reclaimed */
    uint64_t ufs_bytes_written_draft; /* ALWAYS 0ULL while drafting! */
} q4_hkv_think_gc_result_t;

typedef struct q4_hkv_think_gc q4_hkv_think_gc_t;

/* Pure algebraic Survival-Time RoPE phase-shift on a post-RoPE KV key [2, 256]:
 * rotates rotary dims [0..rotary_dim-1] by delta_pos = p_surv - p_orig so that
 * RoPE(p_orig) -> RoPE(p_surv) with ZERO K-projection recomputation and 0 NoPE drift. */
int q4_hkv_rope_phase_shift_k(float k_post_rope_512[Q4_HKV_THINK_KV_FLOATS],
                              int32_t delta_pos,
                              uint32_t rotary_dim,
                              double rope_theta,
                              bool half_split_layout);

q4_hkv_think_gc_t *q4_hkv_think_gc_create(uint32_t max_draft_pages,
                                          uint32_t rotary_dim,
                                          double rope_theta,
                                          bool half_split_layout);
void q4_hkv_think_gc_destroy(q4_hkv_think_gc_t *gc);

/* Open a <think> draft session anchored at committed_len (hole-free base position). */
int  q4_hkv_think_gc_begin_draft(q4_hkv_think_gc_t *gc, uint32_t committed_len);

/* Append one <think> draft token in RAM ONLY (0 B UFS write wear!). */
int  q4_hkv_think_gc_append_token(q4_hkv_think_gc_t *gc,
                                  uint32_t orig_pos,
                                  const float k_post_rope_512[Q4_HKV_THINK_KV_FLOATS],
                                  const float v_512[Q4_HKV_THINK_KV_FLOATS]);

/* Evaluate exact Delta-Softmax attention share for every staged draft page
 * against the committed context LSE (ctx_lse_m[16], ctx_lse_l[16]). */
int  q4_hkv_think_gc_eval_delta_softmax(q4_hkv_think_gc_t *gc,
                                        const float *q_post_rope_16x256,
                                        float attn_scale,
                                        const float *ctx_lse_m_16_opt,
                                        const float *ctx_lse_l_16_opt,
                                        float *out_page_delta_opt,
                                        uint32_t out_page_cap,
                                        uint32_t *out_n_pages_opt);

/* Close </think> draft: reclaim discarded pages in RAM (0 B UFS wear) and compact
 * any promoted pages to hole-free survival positions via exact Survival-Time RoPE. */
int  q4_hkv_think_gc_close_draft(q4_hkv_think_gc_t *gc,
                                 q4_hkv_think_gc_mode_t mode,
                                 float prune_tau,
                                 q4_hkv_think_gc_result_t *out_res);

/* Abort an active draft immediately (reclaims 100% RAM, 0 B UFS wear). */
int  q4_hkv_think_gc_abort_draft(q4_hkv_think_gc_t *gc,
                                 q4_hkv_think_gc_result_t *out_res_opt);

/* Read a compacted surviving token after close_draft (0 <= idx < draft_tokens_promoted). */
int  q4_hkv_think_gc_get_promoted_token(const q4_hkv_think_gc_t *gc,
                                        uint32_t idx,
                                        uint32_t *out_survival_pos,
                                        float out_k_512[Q4_HKV_THINK_KV_FLOATS],
                                        float out_v_512[Q4_HKV_THINK_KV_FLOATS]);

/* =========================================================================
 * 5. Enhancement 5: Adaptive 3-Tier Host-RAM / UFS Auto-Tiering Policy
 * ========================================================================= */

typedef enum q4_hkv_tier_mode_e {
    Q4_HKV_TIER_AUTO       = 0u, /* Auto-select from device RAM + pressure + unified budget */
    Q4_HKV_TIER_HOST_RAM   = 1u, /* 16 GB+: hot SBOX + cold index + warm KV in Host RAM */
    Q4_HKV_TIER_HYBRID     = 2u, /* 12 GB: SBOX in Host RAM + capped index + O_DIRECT spill */
    Q4_HKV_TIER_UFS_DIRECT = 3u  /* 8 GB / pressure: 0 MiB extra index RAM, O_DIRECT UFS */
} q4_hkv_tier_mode_t;

typedef struct q4_hkv_tier_input_s {
    q4_hkv_tier_mode_t      requested_mode;      /* Default Q4_HKV_TIER_AUTO */
    double                  total_device_ram_mb; /* e.g. 8192, 12288, 16384 */
    double                  mem_avail_mb;        /* Live /proc/meminfo MemAvailable */
    double                  swap_total_mb;
    double                  swap_free_mb;
    q4_mem_pressure_level_t pressure_level;      /* From q4_mem_pressure_eval */
    bool                    no_regrow_churn;     /* HyperOS sticky floor */
    uint32_t                n_qsa_layers;        /* Default 10 */
    uint32_t                context_len_toks;    /* Target context (32K..1M) */
    uint32_t                sbox_width_blks;     /* Default 64 */
    uint64_t                moe_budget_bytes;    /* Unified MoE expert cache budget */
    uint64_t                engram_budget_bytes; /* Unified Engram hot-pin budget */
    uint64_t                total_app_cap_bytes; /* 0 => auto from total_device_ram_mb */
} q4_hkv_tier_input_t;

typedef struct q4_hkv_tier_decision_s {
    q4_hkv_tier_mode_t selected_tier;
    bool               sbox_in_host_ram;
    bool               cold_idx_in_host_ram;
    bool               kv_o_direct_spill;
    bool               within_unified_cap;
    bool               sticky_demoted;
    uint32_t           idx_ram_cap_blks_per_layer;
    uint32_t           warm_kv_cache_pages;
    uint64_t           sbox_ram_bytes;
    uint64_t           cold_idx_ram_bytes;
    uint64_t           kv_ring_ram_bytes;
    uint64_t           kv_total_ram_bytes;
    uint64_t           unified_total_ram_bytes;
    uint64_t           effective_app_cap_bytes;
} q4_hkv_tier_decision_t;

typedef struct q4_hkv_tier_controller_s {
    q4_hkv_tier_mode_t active_tier;
    bool               sticky_floor_latched;
    uint64_t           last_demote_ns;
    uint32_t           regrow_cooldown_ms;
    double             rebound_avail_mb;
    uint64_t           demotions;
    uint64_t           promotions;
    uint64_t           regrow_blocked;
} q4_hkv_tier_controller_t;

void q4_hkv_tier_controller_init(q4_hkv_tier_controller_t *ctrl);

/* Evaluate adaptive 3-tier policy with hysteresis & HyperOS sticky-floor guard. */
int  q4_hkv_tier_evaluate(q4_hkv_tier_controller_t *ctrl,
                          const q4_hkv_tier_input_t *in,
                          uint64_t now_ns,
                          q4_hkv_tier_decision_t *out_dec);

/* Clean hook: apply 3-tier decision directly onto a q4_fa_config_t instance. */
int  q4_hkv_tier_apply_to_fa_config(const q4_hkv_tier_decision_t *dec,
                                    q4_fa_config_t *fa_cfg);

/* =========================================================================
 * 6. Enhancement 7: Generation-Isolated Append-Only .q4state Delta Log
 *    (Multi-Branch Editing, Instant Rollback, Crash-Safe CRC32 Trailer)
 * ========================================================================= */

typedef struct q4_dlog_file_hdr_s {
    uint32_t magic;                  /* @0   Q4_DLOG_HDR_MAGIC ("Q4DL") */
    uint16_t version;                /* @4   Q4_DLOG_HDR_VERSION (1) */
    uint16_t flags;                  /* @6   Q4_DLOG_FLAG_* */
    uint64_t created_ns;             /* @8   Monotonic/wall creation timestamp */
    uint64_t base_state_bytes;       /* @16  Size of immutable base .q4state (e.g. 61.5 MiB) */
    uint8_t  base_state_sha256[32];  /* @24  Immutable base .q4state SHA-256 anchor */
    uint8_t  identity_fp[32];        /* @56  Derived q4_cache_identity_t fingerprint (0 if unbound) */
    uint32_t header_crc32;           /* @88  IEEE 802.3 CRC32 over bytes [0..87] */
    uint8_t  reserved[36];           /* @92..127 Zero-padded to 128 B */
} q4_dlog_file_hdr_t;

typedef struct q4_dlog_rec_hdr_s {
    uint32_t magic;                  /* @0   Q4_DLOG_REC_MAGIC ("Q4DR") */
    uint16_t version;                /* @4   1 */
    uint16_t flags;                  /* @6   Q4_DLOG_FLAG_AEAD when payload encrypted */
    uint64_t record_seq;             /* @8   1-based monotonic append sequence */
    uint64_t gen_id;                 /* @16  Unique monotonic generation ID (>= 1) */
    uint64_t parent_gen_id;          /* @24  0 = base .q4state; >0 = parent generation ID */
    uint32_t branch_id;              /* @32  Logical conversation branch ID (>= 1) */
    uint32_t base_token_pos;         /* @36  Starting logical token position for this turn */
    uint32_t n_delta_tokens;         /* @40  Number of int32_t delta tokens */
    uint32_t n_kv_pages_delta;       /* @44  Number of uint32_t modified KV page IDs */
    uint32_t gdn_patch_bytes;        /* @48  Incremental GDN delta bytes (not full 61.5 MiB!) */
    uint32_t aux_bytes;              /* @52  Optional aux metadata bytes */
    uint32_t stored_payload_bytes;   /* @56  Bytes between rec_hdr and trailer (plain or AEAD) */
    uint32_t header_crc32;           /* @60  IEEE 802.3 CRC32 over bytes [0..59] */
} q4_dlog_rec_hdr_t;

typedef struct q4_dlog_rec_trailer_s {
    uint32_t magic;                  /* @0   Q4_DLOG_TRAILER_MAGIC ("Q4DT") */
    uint32_t branch_id;              /* @4   Mirrors rec_hdr.branch_id */
    uint64_t gen_id;                 /* @8   Mirrors rec_hdr.gen_id */
    uint64_t record_total_bytes;     /* @16  64 + stored_payload_bytes + 32 */
    uint32_t payload_crc32;          /* @24  IEEE 802.3 CRC32 over stored payload bytes */
    uint32_t chain_crc32;            /* @28  CRC32(prev_chain_crc32 || header_crc32 || payload_crc32) */
} q4_dlog_rec_trailer_t;

Q4_HKV_STATIC_ASSERT(sizeof(q4_dlog_file_hdr_t) == Q4_DLOG_HDR_BYTES,
                     "q4_dlog_file_hdr_t must be exact 128 bytes");
Q4_HKV_STATIC_ASSERT(sizeof(q4_dlog_rec_hdr_t) == Q4_DLOG_REC_HDR_BYTES,
                     "q4_dlog_rec_hdr_t must be exact 64 bytes");
Q4_HKV_STATIC_ASSERT(sizeof(q4_dlog_rec_trailer_t) == Q4_DLOG_TRAILER_BYTES,
                     "q4_dlog_rec_trailer_t must be exact 32 bytes");

typedef struct q4_hkv_dlog_stats_s {
    uint32_t committed_records;
    uint32_t active_branches;
    uint64_t active_gen_id;
    uint64_t log_file_bytes;
    uint64_t base_state_bytes;
    uint64_t base_state_rewrites;       /* ALWAYS 0ULL! */
    uint64_t bytes_saved_vs_rewrites;   /* committed_records * base_state_bytes - log_file_bytes */
    uint64_t recovered_torn_tail_bytes; /* Truncated torn bytes safely repaired on open */
    bool     aead_protected;
} q4_hkv_dlog_stats_t;

typedef struct q4_hkv_dlog_lineage_s {
    int32_t  *tokens;                   /* Concatenated delta tokens along ancestor chain */
    uint32_t  n_tokens;
    uint32_t *kv_page_ids;              /* Concatenated KV page delta IDs along chain */
    uint32_t  n_kv_pages;
    uint8_t  *latest_gdn_patch;         /* Latest non-empty GDN patch on chain (NULL if none) */
    size_t    latest_gdn_patch_bytes;
    uint8_t  *latest_aux;               /* Latest non-empty aux blob on chain (NULL if none) */
    size_t    latest_aux_bytes;
    uint32_t  depth;                    /* Number of delta records in lineage */
    uint64_t  target_gen_id;
    uint32_t  branch_id;
} q4_hkv_dlog_lineage_t;

typedef struct q4_hkv_dlog q4_hkv_dlog_t;

/* Open (or create) a generation-isolated append-only .q4state delta log.
 * Performs fail-closed header/base_sha256/identity validation and crash-safe
 * CRC32-chained trailer scanning with automatic torn-tail truncation recovery. */
int  q4_hkv_dlog_open(const char *path,
                      const uint8_t base_state_sha256[32],
                      uint64_t base_state_bytes,
                      const q4_cache_identity_t *identity_or_null,
                      q4_kv_aead_session_t *aead_or_null,
                      bool create_if_missing,
                      q4_hkv_dlog_t **out_log);

void q4_hkv_dlog_close(q4_hkv_dlog_t *log);

/* Fork a new isolated conversation branch from historical generation from_gen_id (0=base). */
int  q4_hkv_dlog_fork_branch(q4_hkv_dlog_t *log,
                             uint64_t from_gen_id,
                             uint32_t *out_branch_id);

/* Append one turn/checkpoint delta record atomically to the log (0 base-state rewrites!). */
int  q4_hkv_dlog_append_turn(q4_hkv_dlog_t *log,
                             uint32_t branch_id,
                             uint64_t parent_gen_id,
                             uint32_t base_token_pos,
                             const int32_t *delta_tokens,
                             uint32_t n_delta_tokens,
                             const uint32_t *kv_page_ids,
                             uint32_t n_kv_pages,
                             const uint8_t *gdn_patch,
                             uint32_t gdn_patch_bytes,
                             const uint8_t *aux_data,
                             uint32_t aux_bytes,
                             uint64_t *out_gen_id);

/* Instant rollback of active head to any committed generation ID (0 = base state). */
int  q4_hkv_dlog_rollback(q4_hkv_dlog_t *log, uint64_t target_gen_id);

/* Resolve ordered ancestor chain [gen_1, ..., target_gen_id] (oldest -> newest). */
int  q4_hkv_dlog_resolve_chain(const q4_hkv_dlog_t *log,
                               uint64_t target_gen_id,
                               uint64_t *out_chain,
                               uint32_t chain_cap,
                               uint32_t *out_depth);

/* Materialize exact isolated state delta along base -> ... -> target_gen_id.
 * Completely excludes records on sibling/abandoned branches. Caller frees via
 * q4_hkv_dlog_lineage_free(). */
int  q4_hkv_dlog_materialize_lineage(q4_hkv_dlog_t *log,
                                     uint64_t target_gen_id,
                                     q4_hkv_dlog_lineage_t *out_lin);

void q4_hkv_dlog_lineage_free(q4_hkv_dlog_lineage_t *lin);

void q4_hkv_dlog_get_stats(const q4_hkv_dlog_t *log,
                           q4_hkv_dlog_stats_t *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* Q4_HKV_V051_H */
