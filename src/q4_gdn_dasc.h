/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * q4_gdn_dasc.h - Clean-room Decay-Aware State Compression (DASC, arXiv:2608.30386v3)
 *                 + FP32-Scale S = c * U (arXiv:2612.29580v1) + q8_0 Cold .q4state
 *                 Snapshot Compaction for Hybrid Gated DeltaNet (GDN) Models
 *
 * Design invariants:
 *   - 0 ms live B=1 decode overhead: live decode remains 100% pure FP32 (dtype=0);
 *     DASC + S=c*U + q8_0 applies strictly to cold .q4state/.q4pc snapshots &
 *     inactive rolling checkpoint slots.
 *   - 100% compatible with existing shipped v4.1.0 .q4rm containers (+0 B download):
 *     derives per-head decay retention horizons tau_h directly from Q4_TID_SSM_A
 *     and Q4_TID_SSM_DT_BIAS tensors already inside .q4rm.
 *   - Fail-closed container ("Q4DS" v1, 64-byte header + dual IEEE CRC32 over header
 *     and payload) with strict Sacred Quran / zero-prune safety latch.
 */
#ifndef Q4_GDN_DASC_H
#define Q4_GDN_DASC_H

#include "q4_runtime.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_DASC_MAGIC                 0x53443451u /* "Q4DS" little-endian */
#define Q4_DASC_VERSION               1u
#define Q4_DASC_HDR_BYTES             64u
#define Q4_DASC_MAX_LAYERS            64u
#define Q4_DASC_MAX_HEADS             64u
#define Q4_DASC_MAX_TOTAL_HEADS       (Q4_DASC_MAX_LAYERS * Q4_DASC_MAX_HEADS)
#define Q4_DASC_Q8_BLOCK_ELEMS        64u
#define Q4_DASC_Q8_BLOCK_BYTES        68u         /* 4 B FP32 block scale + 64 B int8_t */
/* Distinct q4_prefix_state_t.gdn_state_dtype discriminator for "Q4DS" blobs
 * (never overloads legacy 0=FP32, 1=FP16, or 2=Q8_0 "Q4G8", so legacy importers fail closed). */
#define Q4_GDN_STATE_DTYPE_DASC       3u

typedef enum q4_dasc_codec {
    Q4_DASC_CODEC_Q8_0         = 1, /* Per-head FP32 c_h + block64 q8_0 (~7.8-9.8 MiB @ 50-61% keep) */
    Q4_DASC_CODEC_FP16_CU      = 2, /* arXiv:2612.29580 S = c_h * U_fp16 (exact FP32 scale, ~15-30 MiB) */
    Q4_DASC_CODEC_HYBRID_CU_Q8 = 3  /* Long-horizon heads FP16_CU + mid-horizon Q8_0_CU + short pruned */
} q4_dasc_codec_t;

typedef enum q4_dasc_head_tier {
    Q4_DASC_TIER_PRUNED   = 0, /* Short-horizon head omitted (zero-filled / suffix-refreshed) */
    Q4_DASC_TIER_Q8_0_CU  = 1, /* Stored as FP32 c_h * block64 q8_0 */
    Q4_DASC_TIER_FP16_CU  = 2  /* Stored as FP32 c_h * IEEE-754 FP16 U_h */
} q4_dasc_head_tier_t;

typedef struct q4_dasc_cfg {
    q4_dasc_codec_t codec;                /* Default: Q4_DASC_CODEC_Q8_0 */
    uint32_t        suffix_refresh_toks;  /* Trailing replay window W (default: 64; 0 = no replay) */
    float           safety_gamma;         /* Prune iff tau_h < W / gamma (default: 4.0 -> e^-4 = 1.8%) */
    float           max_prune_tau;        /* Optional hard cap on prune threshold (0 = unset) */
    float           long_tau_thresh;      /* HYBRID mode: promote tau_h >= thresh to FP16_CU (def: 512.0) */
    float           min_keep_frac;        /* Global floor of kept heads in (0, 1] (default: 0.45) */
    uint32_t        min_heads_per_layer;  /* Per-layer floor of kept heads (default: 2) */
    bool            strict_no_prune;      /* Sacred Quran / zero-drift latch: keeps 100% of heads */
} q4_dasc_cfg_t;

typedef struct q4_dasc_profile {
    uint32_t n_layers;                                   /* GDN layers (30 for Qwen4-35B-A3B) */
    uint32_t n_heads;                                    /* Value heads/layer (32 for Qwen4) */
    uint32_t head_dim;                                   /* State dim D (128 -> 128x128/head) */
    uint32_t total_heads;                                /* n_layers * n_heads */
    uint32_t kept_heads;                                 /* Count of non-pruned heads */
    uint32_t fp16_heads;                                 /* Count of Q4_DASC_TIER_FP16_CU heads */
    uint32_t q8_heads;                                   /* Count of Q4_DASC_TIER_Q8_0_CU heads */
    uint32_t pruned_heads;                               /* Count of Q4_DASC_TIER_PRUNED heads */
    uint32_t recommended_suffix_toks;                    /* Minimum replay tokens for bounded tail */
    float    effective_prune_tau;                        /* Actual tau cutoff used */
    float    tau_p50;                                    /* Median retention horizon (tokens) */
    float    tau_max;                                    /* Max finite retention horizon */
    float    tau_toks[Q4_DASC_MAX_TOTAL_HEADS];          /* Per-head baseline tau_h = 1/(|A|*softplus(dt_b)) */
    uint8_t  head_tier[Q4_DASC_MAX_TOTAL_HEADS];         /* q4_dasc_head_tier_t per head */
    bool     valid;
} q4_dasc_profile_t;

typedef struct q4_dasc_stats {
    uint64_t raw_fp32_bytes;
    uint64_t packed_bytes;
    uint64_t bytes_saved;
    double   compression_ratio;
    uint32_t total_heads;
    uint32_t kept_heads;
    uint32_t fp16_heads;
    uint32_t q8_heads;
    uint32_t pruned_heads;
    uint32_t recommended_suffix_toks;
    uint8_t  codec;
} q4_dasc_stats_t;

typedef struct q4_dasc_peek_info {
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t kept_heads;
    uint32_t fp16_heads;
    uint32_t q8_heads;
    uint32_t recommended_suffix_toks;
    uint8_t  codec;
    uint64_t raw_fp32_floats;
    uint64_t payload_bytes;
} q4_dasc_peek_info_t;

void q4_dasc_cfg_default(q4_dasc_cfg_t *cfg);

/* Derive per-head retention horizons tau_h and DASC tier classification from model decay weights.
 * - ssm_a[n_layers * n_heads]:
 *     if is_prenegated_a == true:  pre-negated -exp(A_log) (exact Q4_TID_SSM_A in .q4rm)
 *     if is_prenegated_a == false: raw A_log (PyTorch / HF linear_attn.A_log)
 * - dt_bias[n_layers * n_heads]: optional F32 dt_bias (NULL -> zeros, softplus(0)=ln(2)).
 * Returns 0 on success, -1 on invalid inputs. */
int q4_dasc_profile_from_weights(const float *ssm_a,
                                 const float *dt_bias,
                                 bool is_prenegated_a,
                                 uint32_t n_layers,
                                 uint32_t n_heads,
                                 uint32_t head_dim,
                                 const q4_dasc_cfg_t *cfg,
                                 q4_dasc_profile_t *out);

/* Read Q4_TID_SSM_A & Q4_TID_SSM_DT_BIAS directly from an untouched shipped v4.1.0 .q4rm
 * container (O_RDONLY|O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC + S_ISREG + POSIX_FADV_DONTNEED).
 * Returns 0 on success, -1 if file missing/invalid or lacks GDN decay tensors. */
int q4_dasc_profile_from_q4rm_file(const char *q4rm_path,
                                   const q4_dasc_cfg_t *cfg,
                                   q4_dasc_profile_t *out);

/* Compute exact packed byte size of a Q4DS v1 blob for `profile` (0 on invalid/overflow). */
size_t q4_dasc_packed_bytes(const q4_dasc_profile_t *profile);

/* Detect whether raw buffer starts with Q4DS v1 magic ("Q4DS"). */
bool q4_dasc_is_blob(const uint8_t *src, size_t src_bytes);

/* Validate Q4DS v1 header + CRC32 (header only; fast O(1) peek) and extract dimensions. */
int q4_dasc_peek_header(const uint8_t *src, size_t src_bytes, q4_dasc_peek_info_t *out);

/* Pack FP32 GDN recurrent state [n_layers, n_heads, head_dim, head_dim] into Q4DS v1 blob.
 * Returns 0 on success, -1 on error (never writes past dst_cap). */
int q4_dasc_pack_fp32(const float *src_s,
                      size_t n_floats,
                      const q4_dasc_profile_t *profile,
                      uint8_t *dst,
                      size_t dst_cap,
                      size_t *out_bytes,
                      q4_dasc_stats_t *out_stats);

/* Unpack Q4DS v1 blob back into caller's FP32 [n_layers, n_heads, head_dim, head_dim] buffer.
 * Verifies BOTH header CRC32 and payload CRC32 fail-closed BEFORE mutating dst_s!
 * Pruned heads are deterministically zero-filled; kept heads are reconstructed via S = c_h * U. */
int q4_dasc_unpack_fp32(const uint8_t *src,
                        size_t src_bytes,
                        float *dst_s,
                        size_t n_floats,
                        q4_dasc_stats_t *out_stats);

/* arXiv:2612.29580 Algorithm 1 helper: exact FP32 scale-absorbed decay update on S = c * U_fp16.
 * Prevents slow-decay GDN heads (g_decay ~ 0.99996) from stalling under round-to-nearest FP16! */
void q4_dasc_cu_apply_decay_step(float *c_inout,
                                 uint16_t *u_fp16,
                                 size_t n_elems,
                                 float g_decay);

/* Compact / expand a q4_prefix_state_t's gdn_s_data in place using DASC + S=c*U + q8_0.
 * Zero live B=1 decode impact; tags compacted states with Q4_GDN_STATE_DTYPE_DASC (3u)
 * distinct from legacy Q4_GDN_STATE_DTYPE_Q8_0 (2u / "Q4G8") so legacy .q4state importers
 * fail closed until unpacked back to exact FP32 via q4_dasc_expand_prefix_state() (or
 * transparently via q4_gdn_ckpt_ring_restore_best(..., expand_to_fp32=true, ...)). */
int q4_dasc_compact_prefix_state(q4_prefix_state_t *st,
                                 const q4_dasc_profile_t *profile,
                                 q4_dasc_stats_t *out_stats);
int q4_dasc_expand_prefix_state(q4_prefix_state_t *st,
                                q4_dasc_stats_t *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* Q4_GDN_DASC_H */
