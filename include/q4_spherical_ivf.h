/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * include/q4_spherical_ivf.h - Harmony v4.1 Track 4B-IVF:
 *   Pure-C11 + Base ARMv8.0-A NEON SphericalIVFIndex + Pi_B Q_4 Semantic KV Indexer
 *
 * Strictly valid ISO C11 & C++17 (-Wpedantic -Werror) header with binary-identical
 * ABI across LP64 (ARM64 / x86-64) and ILP32 (ARMv7a / Hexagon cDSP).
 *
 * Mathematical & Real-Data Design Basis (Task V41-1 Track 1B, Qwen4-35B-A3B 32K/64K/128K):
 *   1. RoPE-Coherent Nyquist Frequency Mask (Pi_B):
 *      For block granularity B = lambda (default 16 tokens = 2 contiguous 8-token
 *      FlashAdapter-KV 4 KiB UFS pages) and rotary base theta (default 1e7,
 *      rotary_dim = 64, head_dim = 256):
 *        IR active pairs: { m in [0, rotary_dim/2) : theta_m * (B - 1) < pi/2 }
 *        plus all NoPE dimensions [rotary_dim, head_dim).
 *      On Qwen4-35B-A3B (B=16): 27/32 rotary IR pairs + 192 NoPE = 246/256 active IR dims.
 *   2. Clean Post-Quantization Masked 4-Bit Descriptors (Pi_B Q_4):
 *      Min/max computed strictly over active IR dims on unit-normalized keys;
 *      packed 4-bit nibbles store ONLY the n_ir_dims active coordinates (123 B/blk
 *      for n_ir_dims=246) + 2x FP16 unit affine parameters (4 B/blk), guaranteeing
 *      max|UV_after_quant| == 0.0f and zero FP16 overflow/underflow at any norm.
 *   3. Two-Level Spherical IVF Semantic Routing:
 *      Per-KV-head L2-normalized unit centroids (M_c in 1..256, e.g. 64/96/128)
 *      maintained via incremental online spherical k-means and/or deterministic
 *      batch spherical k-means rebalance. Level-1 probes top-nprobe clusters by
 *      GQA max-head cosine; Level-2 scores ONLY member blocks in those clusters
 *      via base ARMv8.0-A NEON (zero dotprod/i8mm/fullfp16 ISA leaks) with ZERO
 *      heap allocation during query.
 *   4. Bounded Deterministic Memory Budget (<= 22 MiB @ 128K, 10 QSA layers x 2 KV heads):
 *      At 128K (131,072 toks, B=16 => 8,192 blks, M_c=128, n_ir=246):
 *        - Packed Pi_B Q_4 descriptors + affine params + assigns + inverted lists: 20.31 MiB
 *        - FP16 unit centroids + cluster headers + structs:                         1.22 MiB
 *        - TOTAL live allocated DRAM across all 10 QSA layers x 2 KV heads:        21.53 MiB
 *          (<= 22.00 MiB hard cap; ~11.1x smaller than Card 2 dyadic box-tree!)
 *   5. Zero Mutable Globals & Lock-Safe Concurrency:
 *      Per-(layer, kv_head) pthread_rwlock_t + atomic read telemetry: concurrent
 *      readers never contend on locks and are 100% TSan-clean with concurrent writers.
 */
#ifndef Q4_SPHERICAL_IVF_H
#define Q4_SPHERICAL_IVF_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#define Q4_SIVF_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
extern "C" {
#else
#define Q4_SIVF_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

/* =========================================================================
 * 1. Canonical Geometry, Alignment with FlashAdapter-KV & Status Codes
 * ========================================================================= */

#define Q4_SIVF_QSA_LAYERS               10u     /* Qwen4-35B-A3B QSA layers {3,7,...,39} */
#define Q4_SIVF_MAX_QSA_LAYERS           11u     /* 10 trunk + optional 1 MTP slot */
#define Q4_SIVF_Q_HEADS                  16u     /* Qwen4-35B-A3B Q heads */
#define Q4_SIVF_KV_HEADS                 2u      /* Qwen4-35B-A3B KV heads */
#define Q4_SIVF_MAX_KV_HEADS             8u
#define Q4_SIVF_GQA_GROUP_DEFAULT        8u      /* 16 / 2 = GQA 8:1 */
#define Q4_SIVF_MAX_GQA_GROUP            16u     /* Bounded stack scratch for zero-malloc query */
#define Q4_SIVF_HEAD_DIM_DEFAULT         256u    /* 64 RoPE + 192 NoPE */
#define Q4_SIVF_MAX_HEAD_DIM             512u    /* Bounded stack scratch */
#define Q4_SIVF_ROTARY_DIM_DEFAULT       64u     /* partial_rotary_factor = 0.25 */
#define Q4_SIVF_ROPE_THETA_DEFAULT       1.0e7

#define Q4_SIVF_BLOCK_TOKENS_DEFAULT     16u     /* B = 16 tokens = 2 x 8-tok FlashAdapter pages */
#define Q4_SIVF_FA_TOKENS_PER_PAGE       8u      /* Matches Q4_FA_TOKENS_PER_PAGE */
#define Q4_SIVF_SINK_TOKENS_DEFAULT      32u     /* Matches Q4_FA_SINK_TOKENS */

#define Q4_SIVF_MIN_CLUSTERS             1u
#define Q4_SIVF_CLUSTERS_32K_DEFAULT     64u
#define Q4_SIVF_CLUSTERS_64K_DEFAULT     96u
#define Q4_SIVF_CLUSTERS_128K_DEFAULT    128u
#define Q4_SIVF_MAX_CLUSTERS             256u    /* uint8_t cluster_id in [0..255] */
#define Q4_SIVF_DEFAULT_REBALANCE_ITERS  10u
#define Q4_SIVF_MAX_REBALANCE_ITERS      64u

#define Q4_SIVF_128K_CTX_TOKENS          131072u
#define Q4_SIVF_MAX_CTX_TOKENS           1048576u
#define Q4_SIVF_MAX_BLOCKS               65534u  /* 0xFFFF reserved as list sentinel */
#define Q4_SIVF_QUERY_STACK_SCORE_CAP    2048u   /* Max topk without caller out_scores buffer */
#define Q4_SIVF_128K_DRAM_BUDGET_CAP_B   (22ULL * 1024ULL * 1024ULL) /* <= 22 MiB hard cap */

/* Status codes */
#define Q4_SIVF_OK                       0
#define Q4_SIVF_ERR_INVALID_ARG          (-1)
#define Q4_SIVF_ERR_OOM                  (-2)
#define Q4_SIVF_ERR_OVERFLOW             (-3)
#define Q4_SIVF_ERR_NONFINITE            (-4)
#define Q4_SIVF_ERR_FULL                 (-5)
#define Q4_SIVF_ERR_RANGE                (-6)

/* =========================================================================
 * 2. ABI-Fixed Public Structures (LP64 == ILP32 Safe)
 * ========================================================================= */

typedef enum q4_sivf_rope_layout_e {
    Q4_SIVF_ROPE_HALF_SPLIT  = 0, /* HF/Qwen4 half-split: (m, m + rotary_dim/2) */
    Q4_SIVF_ROPE_INTERLEAVED = 1  /* Interleaved pairs:   (2*m, 2*m + 1) */
} q4_sivf_rope_layout_t;

/* RoPE-coherent Nyquist frequency mask Pi_B. */
typedef struct q4_sivf_ir_mask_s {
    uint32_t head_dim;                            /* Total head dimension (even, <= 512) */
    uint32_t rotary_dim;                          /* Rotary prefix dims (even, <= head_dim) */
    uint32_t block_tokens;                        /* Block length lambda = B (>= 1) */
    uint32_t n_ir_rot_pairs;                      /* Active rotary pairs with theta_m*(B-1) < pi/2 */
    uint32_t n_ir_dims;                           /* Total active IR dims (2*n_ir_rot_pairs + NoPE) */
    uint32_t packed_q4_bytes;                     /* (n_ir_dims + 1u) / 2u */
    uint32_t rope_layout;                         /* q4_sivf_rope_layout_t */
    uint32_t reserved;                            /* Zero-padded for ILP32==LP64 alignment */
    double   rope_theta;                          /* RoPE frequency base (e.g. 1e7) */
    uint8_t  mask[Q4_SIVF_MAX_HEAD_DIM];          /* 1 = IR active, 0 = UV masked */
    uint16_t active_idx[Q4_SIVF_MAX_HEAD_DIM];    /* Sorted active dim indices [0..n_ir_dims-1] */
} q4_sivf_ir_mask_t;

/* Standalone clean post-quantization Pi_B Q_4 block descriptor (for unit/codec APIs). */
typedef struct q4_sivf_pib_q4_blk_s {
    uint16_t xmin_f16;                            /* Raw IR min (FP16, clamped finite) */
    uint16_t scale_f16;                           /* Raw IR (max - min) / 15 (FP16, clamped finite) */
    uint16_t unit_xmin_f16;                       /* Unit-sphere IR min / ||x_hat||_2 (FP16) */
    uint16_t unit_scale_f16;                      /* Unit-sphere IR scale / ||x_hat||_2 (FP16) */
    uint16_t n_ir_dims;                           /* Active IR dim count matching mask */
    uint8_t  is_zero;                             /* 1 iff active IR subvector has zero/subnormal norm */
    uint8_t  reserved;                            /* Zero-padded */
    uint8_t  codes[Q4_SIVF_MAX_HEAD_DIM / 2u];    /* Packed 4-bit nibbles (lo=2i, hi=2i+1) */
} q4_sivf_pib_q4_blk_t;

Q4_SIVF_STATIC_ASSERT(sizeof(q4_sivf_pib_q4_blk_t) == 268u,
                      "q4_sivf_pib_q4_blk_t must be exact 268 bytes");

/* Runtime configuration for SphericalIVFIndex. */
typedef struct q4_sivf_config_s {
    uint32_t              n_layers;         /* Default 10 (1..11) */
    uint32_t              n_kv_heads;       /* Default 2 (1..8) */
    uint32_t              head_dim;         /* Default 256 (even, 2..512) */
    uint32_t              rotary_dim;       /* Default 64 (even, <= head_dim) */
    uint32_t              block_tokens;     /* Default 16 (>= 1) */
    uint32_t              max_ctx_toks;     /* Default 131072 (<= 1,048,576) */
    uint32_t              max_clusters;     /* M_c per KV head: 1..256 (default 128 @ 128K) */
    double                rope_theta;       /* Default 1e7 (> 1.0 when rotary_dim > 0) */
    q4_sivf_rope_layout_t rope_layout;      /* Default Q4_SIVF_ROPE_HALF_SPLIT */
    uint32_t              rebalance_iters;  /* Default 10 (1..64) */
} q4_sivf_config_t;

/* Exact overflow-safe DRAM footprint plan across all layers x KV heads. */
typedef struct q4_sivf_budget_plan_s {
    uint32_t n_layers;
    uint32_t n_kv_heads;
    uint32_t context_len_toks;
    uint32_t block_tokens;
    uint32_t max_blocks_per_head;
    uint32_t max_clusters;
    uint32_t n_ir_dims;
    uint32_t packed_q4_bytes_per_blk;
    uint64_t descriptors_bytes;             /* Packed Q4 codes + unit FP16 (a, s) */
    uint64_t assignments_bytes;             /* uint8_t cluster_id per block */
    uint64_t inverted_list_bytes;           /* uint16_t next_blk + cluster_head/count */
    uint64_t centroids_bytes;               /* FP16 unit centroids [M_c, n_ir_dims] */
    uint64_t overhead_bytes;                /* Control structs, masks & locks */
    uint64_t core_index_bytes;              /* descriptors + assignments + centroids */
    uint64_t total_allocated_bytes;         /* All live RAM including inverted lists & overhead */
    double   core_index_mib;
    double   total_allocated_mib;
    double   compression_vs_card2_128k;     /* vs 239.10 MiB Card 2 dyadic box-tree @ 128K */
    bool     within_128k_22mib_cap;
} q4_sivf_budget_plan_t;

/* Per-query routing & scan-reduction telemetry. */
typedef struct q4_sivf_query_stats_s {
    uint32_t total_blocks;                  /* Total blocks currently indexed in KV head */
    uint32_t active_clusters;               /* Level-1 clusters evaluated */
    uint32_t clusters_probed;               /* Effective n_probe = min(n_probe, active_clusters) */
    uint32_t scanned_blocks;                /* Level-2 candidate member blocks scored */
    uint32_t total_nodes_scanned;           /* active_clusters + scanned_blocks */
    uint32_t returned_blocks;               /* Number of output blocks written (<= topk) */
    double   scan_reduction_x;              /* total_blocks / max(1, total_nodes_scanned) */
} q4_sivf_query_stats_t;

/* Per-(layer, kv_head) snapshot telemetry. */
typedef struct q4_sivf_head_stats_s {
    uint32_t n_blocks;
    uint32_t max_blocks;
    uint32_t active_clusters;
    uint32_t max_clusters;
    uint32_t min_cluster_size;
    uint32_t max_cluster_size;
    uint64_t rebalance_count;
    uint64_t total_queries;
    uint64_t total_centroids_scanned;
    uint64_t total_blocks_scanned;
} q4_sivf_head_stats_t;

typedef struct q4_sivf_index q4_sivf_index_t;

/* =========================================================================
 * 3. Pure Zero-Alloc Nyquist Pi_B Mask, Pi_B Q_4 Codec & Budget Helpers
 * ========================================================================= */

/* Recommended cluster count M_c (64 @ <=32K, 96 @ <=64K, 128 @ 128K+) and n_probe. */
uint32_t q4_sivf_recommended_clusters(uint32_t context_len_toks, uint32_t block_tokens);
uint32_t q4_sivf_recommended_nprobe(uint32_t n_clusters);

/* Portable IEEE-754 binary16 helpers (round-to-nearest-even, zero UB). */
uint16_t q4_sivf_f32_to_f16(float x);
float    q4_sivf_f16_to_f32(uint16_t h);

/* Build exact RoPE-coherent Nyquist IR mask Pi_B: theta_m * (block_tokens - 1) < pi/2. */
int q4_sivf_build_nyquist_mask(uint32_t head_dim,
                               uint32_t rotary_dim,
                               double rope_theta,
                               uint32_t block_tokens,
                               q4_sivf_rope_layout_t layout,
                               q4_sivf_ir_mask_t *out_mask);

/* Build Pi_B mask from an explicit 0/1 byte array of length head_dim (>= 1 active dim). */
int q4_sivf_build_custom_mask(const uint8_t *mask_bytes,
                              uint32_t head_dim,
                              uint32_t block_tokens,
                              q4_sivf_ir_mask_t *out_mask);

/* Apply Pi_B mask (in-place safe): hard-zeros UV dims, fails closed on NaN/Inf. */
int q4_sivf_apply_ir_mask(const q4_sivf_ir_mask_t *mask,
                          const float *in_vec,
                          float *out_vec);

/* Clean post-quantization Pi_B Q_4 block quantizer (matches coherence-llm quantize_4bit_clean):
 * computes min/max strictly over active IR dims and guarantees max|UV_after_quant| == 0.0f. */
int q4_sivf_quant_pib_q4(const q4_sivf_ir_mask_t *mask,
                         const float *in_vec,
                         q4_sivf_pib_q4_blk_t *out_blk);

/* Reconstruct raw (unnormalized) dequantized vector with UV dims hard-zeroed (== 0.0f). */
int q4_sivf_dequant_pib_q4(const q4_sivf_ir_mask_t *mask,
                           const q4_sivf_pib_q4_blk_t *blk,
                           float *out_vec);

/* Reconstruct L2-unit-normalized Pi_B Q_4 vector with UV dims hard-zeroed (== 0.0f). */
int q4_sivf_dequant_pib_q4_unit(const q4_sivf_ir_mask_t *mask,
                                const q4_sivf_pib_q4_blk_t *blk,
                                float *out_vec);

/* Fast base ARMv8.0-A NEON cosine similarity between pre-RoPE query q[head_dim]
 * and a Pi_B Q_4 block descriptor (returns 0.0f on zero-norm query or zero-norm block). */
int q4_sivf_cosine_pib_q4(const q4_sivf_ir_mask_t *mask,
                          const float *q_pre_rope,
                          const q4_sivf_pib_q4_blk_t *blk,
                          float *out_cosine);

/* Overflow-safe DRAM budget planner across all layers x KV heads. */
int q4_sivf_plan_budget(const q4_sivf_config_t *cfg, q4_sivf_budget_plan_t *out_plan);

/* Convert selected IVF block IDs (of block_tokens, multiple of 8) with optional
 * sink_tokens offset (multiple of 8, e.g. 32) into unique 8-token FlashAdapter-KV
 * 4 KiB UFS page IDs (compatible with include/q4_flashadapter_kv.h). */
int q4_sivf_blocks_to_fa_pages(const uint32_t *block_ids,
                               uint32_t n_blocks,
                               uint32_t block_tokens,
                               uint32_t sink_tokens,
                               uint32_t max_page_id_excl,
                               uint32_t *out_page_ids,
                               uint32_t out_page_cap,
                               uint32_t *out_n_pages);

/* =========================================================================
 * 4. SphericalIVFIndex Runtime Engine (Zero Mutable Globals, TSan-Clean)
 * ========================================================================= */

void             q4_sivf_config_default(q4_sivf_config_t *cfg);
int              q4_sivf_validate_config(const q4_sivf_config_t *cfg);
q4_sivf_index_t *q4_sivf_create(const q4_sivf_config_t *cfg);
void             q4_sivf_destroy(q4_sivf_index_t *idx);
int              q4_sivf_reset_head(q4_sivf_index_t *idx, uint32_t layer, uint32_t kv_head);
void             q4_sivf_reset(q4_sivf_index_t *idx);

/* Query exact live allocated byte footprint and immutable IR mask of an index instance. */
uint64_t                 q4_sivf_allocated_bytes(const q4_sivf_index_t *idx);
const q4_sivf_ir_mask_t *q4_sivf_get_ir_mask(const q4_sivf_index_t *idx);

/* Incremental online insertion of one pre-averaged block key vector k_mean[head_dim]
 * into (layer, kv_head). Updates unit cluster centroid via online spherical k-means. */
int q4_sivf_add_block(q4_sivf_index_t *idx,
                      uint32_t layer,
                      uint32_t kv_head,
                      const float *block_k_mean_f32,
                      uint32_t *out_block_id_opt);

/* Incremental online insertion directly from n_toks raw pre-RoPE token keys
 * k_tokens[n_toks, head_dim] (averages in IEEE-754 double, then Pi_B Q_4 quantizes). */
int q4_sivf_add_tokens_mean(q4_sivf_index_t *idx,
                            uint32_t layer,
                            uint32_t kv_head,
                            const float *k_tokens_f32,
                            uint32_t n_toks,
                            uint32_t *out_block_id_opt);

/* Batch ingest n_blocks block mean vectors [n_blocks, head_dim] into (layer, kv_head)
 * (replacing any existing blocks in that head) and run deterministic spherical k-means
 * (matches coherence-llm SphericalIVFIndex.build verbatim). */
int q4_sivf_build_head_batch(q4_sivf_index_t *idx,
                             uint32_t layer,
                             uint32_t kv_head,
                             const float *block_means_f32,
                             uint32_t n_blocks,
                             uint32_t n_iters);

/* Deterministic spherical k-means rebalance over currently stored Pi_B Q_4 blocks
 * in (layer, kv_head), rebuilding centroids and ascending-order inverted lists. */
int q4_sivf_rebalance_head(q4_sivf_index_t *idx,
                           uint32_t layer,
                           uint32_t kv_head,
                           uint32_t n_iters);

/* Rebalance all (layer, kv_head) partitions sequentially (single-head lock at a time). */
int q4_sivf_rebalance_all(q4_sivf_index_t *idx, uint32_t n_iters);

/* Two-level Spherical IVF query (ZERO heap allocations during query!):
 *   - Level 1: score all active unit centroids against GQA group q_pre_rope_gqa
 *     [n_q_heads_in_group, head_dim] (max cosine across GQA heads), select top
 *     min(n_probe, active_clusters) clusters.
 *   - Level 2: score ONLY member blocks in the probed clusters via Pi_B Q_4
 *     base ARMv8.0-A NEON kernel, returning top-k block IDs in deterministic
 *     descending-score / ascending-block_id order.
 *   - When out_scores_opt == NULL, topk is capped at Q4_SIVF_QUERY_STACK_SCORE_CAP (2048)
 *     to guarantee zero malloc; pass out_scores_opt for arbitrary topk. */
int q4_sivf_query_gqa(q4_sivf_index_t *idx,
                      uint32_t layer,
                      uint32_t kv_head,
                      const float *q_pre_rope_gqa,
                      uint32_t n_q_heads_in_group,
                      uint32_t n_probe,
                      uint32_t topk,
                      uint32_t *out_block_ids,
                      float *out_scores_opt,
                      q4_sivf_query_stats_t *out_stats_opt);

/* Convenience single-query-head wrapper around q4_sivf_query_gqa(..., 1, ...). */
int q4_sivf_query_head(q4_sivf_index_t *idx,
                       uint32_t layer,
                       uint32_t kv_head,
                       const float *q_pre_rope,
                       uint32_t n_probe,
                       uint32_t topk,
                       uint32_t *out_block_ids,
                       float *out_scores_opt,
                       q4_sivf_query_stats_t *out_stats_opt);

/* Exact full linear-scan reference over all stored Pi_B Q_4 blocks (zero malloc),
 * for recall & scan-reduction benchmarking against q4_sivf_query_gqa. */
int q4_sivf_query_gqa_linear(q4_sivf_index_t *idx,
                             uint32_t layer,
                             uint32_t kv_head,
                             const float *q_pre_rope_gqa,
                             uint32_t n_q_heads_in_group,
                             uint32_t topk,
                             uint32_t *out_block_ids,
                             float *out_scores_opt,
                             q4_sivf_query_stats_t *out_stats_opt);

/* Inspection & diagnostic helpers (TSan-clean under per-head rdlock). */
int q4_sivf_get_head_stats(q4_sivf_index_t *idx,
                           uint32_t layer,
                           uint32_t kv_head,
                           q4_sivf_head_stats_t *out_stats);

int q4_sivf_dequant_block(q4_sivf_index_t *idx,
                          uint32_t layer,
                          uint32_t kv_head,
                          uint32_t block_id,
                          float *out_unit_vec_head_dim);

int q4_sivf_get_centroid(q4_sivf_index_t *idx,
                         uint32_t layer,
                         uint32_t kv_head,
                         uint32_t cluster_id,
                         float *out_unit_vec_head_dim,
                         uint32_t *out_member_count_opt);

#ifdef __cplusplus
}
#endif

#endif /* Q4_SPHERICAL_IVF_H */
