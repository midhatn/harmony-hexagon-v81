/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026-2027 Harmony Contributors
 *
 * src/q4_v50_prefetch_dflash.h - Harmony v5.0 Core Performance & Speculative Guards:
 *   - Track 5.0-1D: B > 1 survival-weighted W_l x_early prefetch (k <= 4..6/L),
 *                   Edge0#238 held-slot ring guard, Mobiinfer#496 DECODE_SPLIT_OVERLAP,
 *                   llama.cpp#35306 Decayed-CRF Tier-2 cache eviction,
 *                   HARMONY_V5_PREFETCH_MODE=off|b0|b_bias + hard b=0 Sacred Quran lock.
 *   - Track 5.0-1C: DFlash-2 hc_mix + explicit target_layer_ids fail-closed guard,
 *                   dflash#160 Q8/BF16 act guard, dflash#172/#183 lossless GDN snapshot+replay,
 *                   llama.cpp#33537 inp_out_ids compact row selection (-68%..-86% buf),
 *                   dflash#184/#186 decoupled verify width (n_max=3..5 on 256E MoE),
 *                   colibri#3706/#3442 2K sliding ring snapshot persistence,
 *                   DSpine#21 zero-dep copy-draft bypass (4..15 exact copied tokens).
 *
 * Strictly valid ISO C11, zero external ML runtimes.
 */
#ifndef Q4_V50_PREFETCH_DFLASH_H
#define Q4_V50_PREFETCH_DFLASH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "q4_format.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. Runtime Kill-Switch & Sacred Quran Hard b=0 Isolation (Track 5.0-1D/1E)
 * ========================================================================= */

typedef enum q4_v50_prefetch_mode_e {
    Q4_V50_PREFETCH_OFF    = 0, /* Kill-switch: disable W_l x_early lookahead & router bias */
    Q4_V50_PREFETCH_B0     = 1, /* Safe default: W_l x_early prefetch with exact b = 0 routing */
    Q4_V50_PREFETCH_B_BIAS = 2  /* Opt-in residency bias (ALWAYS forced to B0 in strict_quran_mode!) */
} q4_v50_prefetch_mode_t;

#define Q4_V50_PREFETCH_CAP_MIN         4u
#define Q4_V50_PREFETCH_CAP_DEFAULT     4u
#define Q4_V50_PREFETCH_CAP_MAX         6u
#define Q4_V50_PREFETCH_MAX_VERIFY_K    8u
#define Q4_V50_SPLIT_OVERLAP_MAX_RATIO  0.65f /* Mobiinfer#496: W/E <= 65% */
#define Q4_V50_CRF_DEFAULT_HALF_LIFE    64.0  /* llama.cpp#35306 Decayed-CRF half-life (steps) */

q4_v50_prefetch_mode_t q4_v50_parse_prefetch_mode(const char *env_val);
const char            *q4_v50_prefetch_mode_name(q4_v50_prefetch_mode_t mode);

/* Hard invariant: when strict_quran_mode is true, NEVER permit b_bias (forces b=0!). */
q4_v50_prefetch_mode_t q4_v50_effective_prefetch_mode(q4_v50_prefetch_mode_t requested,
                                                      bool strict_quran_mode);

/* Returns 0.0f whenever strict_quran_mode is true OR mode != Q4_V50_PREFETCH_B_BIAS. */
float q4_v50_effective_router_bias(float requested_bias,
                                   q4_v50_prefetch_mode_t mode,
                                   bool strict_quran_mode);

/* =========================================================================
 * 2. B > 1 Survival-Weighted W_l x_early Prefetch Ranking (k <= 4..6/L)
 * ========================================================================= */

/* Build geometric survival probabilities P_survive(t) = alpha^t, P[0] = 1.0f. */
void q4_v50_build_survival_weights(uint32_t batch_k,
                                   float accept_alpha,
                                   float *out_p_survive);

/* Rank uncached candidate experts across B = batch_k verify tokens by:
 *   score(e) = sum_{t=0..K-1} P_survive(t) * (1[e in top_k(t)] + bounded_margin_tiebreak)
 * Hard-caps output count at clamp(max_cold_cap, 1, Q4_V50_PREFETCH_CAP_MAX = 6).
 * Returns number of cold candidates emitted (0..6). */
uint32_t q4_v50_rank_b_gt_1_lookahead(const float *early_logits_kxe,
                                      uint32_t batch_k,
                                      uint32_t n_experts,
                                      uint32_t top_k,
                                      const float *p_survive_opt,
                                      const uint8_t *resident_mask256_opt,
                                      uint32_t max_cold_cap,
                                      uint16_t *out_eids,
                                      float *out_scores_opt);

/* =========================================================================
 * 3. Mobiinfer #496 DECODE_SPLIT_OVERLAP Planner (W/E <= 65%)
 * ========================================================================= */

typedef enum q4_v50_split_overlap_mode_e {
    Q4_V50_SPLIT_ALL_HIT           = 0, /* W == 0: 100% resident hits, 0 UFS I/O */
    Q4_V50_SPLIT_HIT_FIRST_OVERLAP = 1, /* 0 < W < E && W/E <= 65%: overlap HTP hits w/ UFS misses */
    Q4_V50_SPLIT_MISS_KICK_FIRST   = 2  /* W == E || W/E > 65%: kick all UFS misses before shared/hits */
} q4_v50_split_overlap_mode_t;

typedef struct q4_v50_split_overlap_plan_s {
    q4_v50_split_overlap_mode_t mode;
    uint32_t                    n_unique;
    uint32_t                    n_hits;
    uint32_t                    n_misses;
    float                       miss_ratio; /* W / E */
} q4_v50_split_overlap_plan_t;

void q4_v50_plan_decode_split_overlap(uint32_t n_unique_experts,
                                      uint32_t n_miss_experts,
                                      float max_overlap_ratio,
                                      q4_v50_split_overlap_plan_t *out_plan);

/* =========================================================================
 * 4. llama.cpp #35306 Decayed-CRF Tier-2 Cache Eviction + Edge0 #238 Held Guard
 * ========================================================================= */

double q4_v50_crf_decay_only(double prev_score,
                             uint64_t prev_step,
                             uint64_t now_step,
                             double half_life_steps);

double q4_v50_crf_touch(double prev_score,
                        uint64_t prev_step,
                        uint64_t now_step,
                        double half_life_steps);

typedef struct q4_v50_t2_slot_meta_s {
    uint32_t expert_key;
    double   crf_score;
    uint64_t last_step;
    uint32_t held_pins;   /* Edge0 #238: >0 => strictly un-evictable / un-recyclable! */
    uint8_t  is_protected;/* Mobiinfer #582: prefetch forbidden from evicting protected slot */
    uint8_t  is_pinned;
    uint8_t  in_flight;
    uint8_t  occupied;
} q4_v50_t2_slot_meta_t;

/* Select coldest evictable Tier-2 victim using Decayed-CRF while strictly honoring
 * Edge0 #238 held_pins > 0, in_flight, is_pinned, and (for prefetch) is_protected.
 * Returns slot index or UINT32_MAX if all slots are held/protected. */
uint32_t q4_v50_crf_select_victim(const q4_v50_t2_slot_meta_t *slots,
                                  uint32_t n_slots,
                                  uint64_t now_step,
                                  double half_life_steps,
                                  bool is_prefetch);

/* =========================================================================
 * 5. Track 5.0-1C DFlash-2 Hardening Guards
 * ========================================================================= */

#define Q4_V50_DF2_NMAX_MIN             3u
#define Q4_V50_DF2_NMAX_DEFAULT         4u
#define Q4_V50_DF2_NMAX_MAX             5u
#define Q4_V50_DF2_MOE_EXPERT_THRESHOLD 64u

/* Bit 9 of q4_dflash2_header_t.flags: illegal W4A16 activation flag (dflash#160) */
#ifndef Q4_DF_FLAG_UNSAFE_W4A16_ACT
#define Q4_DF_FLAG_UNSAFE_W4A16_ACT     (1u << 9)
#endif

/* Fail-closed DFlash-2 contract validation:
 *  - RadixArk Disc #15: enforce tap_style == Q4_DF_TAP_BLOCK_INPUT (hc_mix) unless allow_legacy
 *  - dflash#156: validate strictly ascending explicit target_layer_ids + exact 1:1 capture match
 *  - dflash#160: reject W4A16 activation flag (require Q8/BF16/F16/F32 acts)
 *  - colibri#3706: require sliding_window >= 2048 & ring_capacity >= sliding_window */
int q4_v50_validate_dflash2_contract(const q4_dflash2_header_t *hdr,
                                     uint32_t model_n_layers,
                                     const uint32_t *captured_tap_ids_opt,
                                     uint32_t n_captured_opt,
                                     bool allow_legacy_block_output,
                                     char *err_buf,
                                     size_t err_cap);

/* dflash#184/#186: Decoupled verify width n_max = 3..5 on 256E MoE while keeping B=8 draft! */
uint32_t q4_v50_df2_decoupled_verify_width(uint32_t draft_b,
                                           uint32_t requested_n_max,
                                           uint32_t n_experts);

/* Parse HARMONY_DF2_VERIFY_NMAX env (0/unset => default 4; clamps to [3..5] for MoE). */
uint32_t q4_v50_parse_df2_verify_nmax(const char *env_val);

/* llama.cpp#33537: Compact inp_out_ids row selection (-68%..-86% logits/hidden buffer shrink). */
typedef struct q4_v50_inp_out_plan_s {
    uint32_t total_batch_rows;
    uint32_t n_out_rows;
    uint32_t out_row_ids[Q4_DF_MAX_BLOCK_SIZE];
    size_t   full_buf_bytes;
    size_t   compact_buf_bytes;
    float    bytes_saved_pct;
} q4_v50_inp_out_plan_t;

int q4_v50_inp_out_ids_build(uint32_t total_batch_rows,
                             uint32_t first_out_row,
                             uint32_t n_out_rows,
                             size_t bytes_per_row,
                             q4_v50_inp_out_plan_t *out_plan);

/* DSpine PR #21: Zero-dependency exact copy-draft bypass (4..15 tokens, 0 ms neural draft!).
 * Searches hist[0 .. hist_len - 1] for the longest (tie-break: most recent) suffix match of
 * length >= min_match (default 4) ending at hist[hist_len - 1], and copies up to max_draft
 * (clamped <= 15) continuation tokens into out_tokens[]. Returns count copied (0 = no match). */
#define Q4_V50_COPY_DRAFT_MIN_MATCH     4u
#define Q4_V50_COPY_DRAFT_MAX_TOKENS    15u
#define Q4_V50_COPY_DRAFT_SCAN_WINDOW   4096u

uint32_t q4_v50_copy_draft_propose(const int32_t *hist,
                                   uint32_t hist_len,
                                   uint32_t min_match,
                                   uint32_t max_draft,
                                   int32_t *out_tokens,
                                   uint32_t *out_match_pos_opt,
                                   uint32_t *out_match_len_opt);

/* colibri#3706/#3442: CRC32-protected 2K DFlash-2 sliding ring snapshot persistence. */
#define Q4_V50_DF2_RING_SNAP_MAGIC      0x52324644u /* "DF2R" LE */
#define Q4_V50_DF2_RING_SNAP_VERSION    1u

typedef struct q4_v50_df2_ring_snap_hdr_s {
    uint32_t magic;
    uint32_t version;
    uint32_t n_layers;
    uint32_t sliding_window;
    uint32_t ring_capacity;
    uint32_t n_heads_kv;
    uint32_t head_dim;
    uint32_t write_pos;
    uint32_t valid_len;
    uint32_t n_sinks;
    uint32_t payload_bytes;
    uint32_t payload_crc32;
    uint32_t header_crc32;
    uint32_t reserved[3];
} q4_v50_df2_ring_snap_hdr_t;
_Static_assert(sizeof(q4_v50_df2_ring_snap_hdr_t) == 64u, "df2 ring snap hdr must be 64 B");

int q4_v50_df2_ring_snap_encode(const q4_v50_df2_ring_snap_hdr_t *meta_in,
                                const uint16_t *ring_f16_payload,
                                uint8_t *out_buf,
                                size_t out_cap,
                                size_t *out_written);

int q4_v50_df2_ring_snap_decode(const uint8_t *buf,
                                size_t buf_len,
                                q4_v50_df2_ring_snap_hdr_t *out_meta,
                                uint16_t *out_ring_f16,
                                size_t out_ring_cap_elems);

/* dflash#172/#183: Lossless GDN verify snapshot+replay guard.
 * Refuses lossy FP16/Q8 compaction during active verify and checks exact 64-bit hash parity. */
int q4_v50_gdn_verify_lossless_check(uint64_t hash_before_verify,
                                     uint64_t hash_after_rollback,
                                     bool gdn_q8_compacted,
                                     bool gdn_f16_lossy_active);

#ifdef __cplusplus
}
#endif

#endif /* Q4_V50_PREFETCH_DFLASH_H */
