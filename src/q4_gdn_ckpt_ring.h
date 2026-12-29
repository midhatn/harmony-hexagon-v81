/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * q4_gdn_ckpt_ring.h - Clean-room 4-Slot Rolling Pre-<think> / T-4 GDN Checkpoint Ring
 *                      (qualcomm/GenieX#1695 + LiteRT-LM#3165 + LiteRT-LM#4933)
 *
 * Eliminates catastrophic full re-prefill on hybrid GDN + QSA multi-turn chat when
 * chat templates strip prior <think>...</think> blocks 2-4 tokens before the previous
 * prompt end:
 *   - Automatically plans T-4 & pre-<think> cutpoints (+ optional pinned system slot).
 *   - Gap-minimization eviction policy (GenieX#1695): when full, evicts the interior
 *     non-pinned checkpoint closest in token distance to its predecessor so turn
 *     boundaries survive bursts of closely-spaced tool-call steps.
 *   - Strict LiteRT-LM#3165 shared-engine corruption guard: binds model_fp_sha256,
 *     owner_epoch, exact token prefix memcmp, visual-prompt rejection, and GDN state
 *     digest so a mismatched recurrent state can NEVER be silently reused.
 *   - Zero-copy pointer-move handoff (LiteRT-LM#4933) + optional DASC compaction
 *     (all 4 rolling checkpoints fit in ~32-40 MiB instead of 240 MiB!).
 */
#ifndef Q4_GDN_CKPT_RING_H
#define Q4_GDN_CKPT_RING_H

#include "q4_gdn_dasc.h"
#include "q4_runtime.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_GDN_CKPT_MAX_SLOTS        4u
#define Q4_GDN_CKPT_DEFAULT_BACKOFF  4u /* GenieX#1695 T-4 pre-end rollback margin */

typedef enum q4_gdn_ckpt_kind {
    Q4_CKPT_KIND_SYSTEM    = 1, /* Pinned system-prompt boundary */
    Q4_CKPT_KIND_PRE_THINK = 2, /* Immediately before <think> open token */
    Q4_CKPT_KIND_TAIL_T4   = 3, /* T-4 safety checkpoint short of prompt end */
    Q4_CKPT_KIND_TURN_END  = 4  /* Full turn-end checkpoint */
} q4_gdn_ckpt_kind_t;

typedef struct q4_gdn_ckpt_ring_cfg {
    uint32_t max_slots;       /* Active rolling slots in [1..4] (default: 4) */
    uint32_t tail_backoff;    /* T-N fallback distance before prompt end (default: 4) */
    bool     pin_system_slot; /* Protect Q4_CKPT_KIND_SYSTEM from gap eviction (default: true) */
    bool     compact_dasc;    /* Transparently apply DASC profile when non-NULL (default: false) */
    uint64_t ram_cap_bytes;   /* Optional hard RAM cap across all slots (0 = unlimited) */
} q4_gdn_ckpt_ring_cfg_t;

typedef struct q4_gdn_ckpt_slot_meta {
    bool               valid;
    bool               pinned;
    bool               dasc_compacted;
    q4_gdn_ckpt_kind_t kind;
    uint32_t           n_tokens;
    uint32_t           seq_len;
    uint32_t           recommended_suffix_toks;
    uint64_t           owner_epoch;
    uint64_t           tok_fnv64;
    uint64_t           gdn_state_fnv64;
    uint64_t           ram_bytes;
    uint64_t           dasc_saved_bytes;
    uint64_t           save_seq;
} q4_gdn_ckpt_slot_meta_t;

typedef struct q4_gdn_ckpt_ring_stats {
    uint32_t active_slots;
    uint32_t max_slots;
    uint64_t total_ram_bytes;
    uint64_t total_dasc_bytes_saved;
    uint64_t saves;
    uint64_t in_place_updates;
    uint64_t gap_evictions;
    uint64_t ram_cap_evictions;
    uint64_t lookups;
    uint64_t hits;
    uint64_t pre_think_hits;
    uint64_t tail_t4_hits;
    uint64_t identity_rejections; /* LiteRT-LM#3165 mismatches caught fail-closed */
    uint64_t visual_rejections;
    uint64_t total_tokens_reused;
} q4_gdn_ckpt_ring_stats_t;

typedef struct q4_gdn_ckpt_ring q4_gdn_ckpt_ring_t;

void q4_gdn_ckpt_ring_cfg_default(q4_gdn_ckpt_ring_cfg_t *cfg);

/* Plan sorted deduplicated checkpoint cutpoints for a prompt (GenieX#1695).
 * Always places a T-4 cutpoint (when prompt > tail_backoff + 4 and no pre-<think>
 * cutpoint is already within [n_prompt - tail_backoff - 2, n_prompt - 1]). */
uint32_t q4_gdn_ckpt_plan_cutpoints(const int32_t *prompt_ids,
                                    uint32_t n_prompt,
                                    int32_t tok_think_open,
                                    uint32_t system_boundary_pos,
                                    uint32_t tail_backoff,
                                    bool include_turn_end,
                                    uint32_t *out_positions,
                                    uint8_t *out_kinds,
                                    uint32_t max_cutpoints);

q4_gdn_ckpt_ring_t *q4_gdn_ckpt_ring_create(const q4_gdn_ckpt_ring_cfg_t *cfg,
                                            const q4_dasc_profile_t *dasc_profile_opt);
void                q4_gdn_ckpt_ring_destroy(q4_gdn_ckpt_ring_t *ring);
void                q4_gdn_ckpt_ring_clear(q4_gdn_ckpt_ring_t *ring);

/* Update active DASC profile (thread-safe; NULL disables DASC compaction for future saves). */
void q4_gdn_ckpt_ring_set_dasc_profile(q4_gdn_ckpt_ring_t *ring,
                                       const q4_dasc_profile_t *dasc_profile_opt);

/* Zero-copy move-save (LiteRT-LM#4933): transfers ownership of io_state buffers into the ring
 * and zeroes *io_state on success (caller retains ownership on error).
 * Refuses visual prompts (has_visual == true) fail-closed. */
int q4_gdn_ckpt_ring_save_move(q4_gdn_ckpt_ring_t *ring,
                               const uint8_t model_fp_sha256[32],
                               uint64_t owner_epoch,
                               const int32_t *tokens,
                               uint32_t n_tokens,
                               q4_gdn_ckpt_kind_t kind,
                               bool has_visual,
                               q4_prefix_state_t *io_state);

/* Find and clone the longest strictly-verified matching checkpoint (< n_prompt, <= max_match_len).
 * Enforces LiteRT-LM#3165 invariants: exact model_fp_sha256, owner_epoch, non-visual,
 * and byte-exact memcmp over tokens[0..slot_len-1].
 * If expand_to_fp32 == true and the matched slot was DASC-compacted, unpacks gdn_s_data
 * back into exact FP32 before returning so live B=1 decode pays 0 ms tax!
 * Returns 1 on hit (caller owns *out_state and frees via q4_prefix_state_free), 0 on miss, -1 on err. */
int q4_gdn_ckpt_ring_restore_best(q4_gdn_ckpt_ring_t *ring,
                                  const uint8_t model_fp_sha256[32],
                                  uint64_t owner_epoch,
                                  const int32_t *prompt_ids,
                                  uint32_t n_prompt,
                                  uint32_t max_match_len,
                                  bool has_visual,
                                  bool expand_to_fp32,
                                  q4_prefix_state_t *out_state,
                                  q4_gdn_ckpt_slot_meta_t *out_meta);

/* Live q4_engine_t bridge helpers (zero DSP changes; uses q4_engine_export/import_state) */
int q4_gdn_ckpt_ring_capture_engine(q4_gdn_ckpt_ring_t *ring,
                                    q4_engine_t *eng,
                                    const int32_t *prompt_ids,
                                    uint32_t n_tokens,
                                    q4_gdn_ckpt_kind_t kind);
int q4_gdn_ckpt_ring_restore_engine(q4_gdn_ckpt_ring_t *ring,
                                    q4_engine_t *eng,
                                    const int32_t *prompt_ids,
                                    uint32_t n_prompt,
                                    uint32_t max_match_len,
                                    uint32_t *out_matched_len,
                                    q4_gdn_ckpt_slot_meta_t *out_meta);

void q4_gdn_ckpt_ring_get_stats(const q4_gdn_ckpt_ring_t *ring, q4_gdn_ckpt_ring_stats_t *out);
int  q4_gdn_ckpt_ring_get_slot_meta(const q4_gdn_ckpt_ring_t *ring,
                                    uint32_t slot_idx,
                                    q4_gdn_ckpt_slot_meta_t *out);

#ifdef __cplusplus
}
#endif

#endif /* Q4_GDN_CKPT_RING_H */
