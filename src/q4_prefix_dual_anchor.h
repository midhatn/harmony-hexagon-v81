/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * src/q4_prefix_dual_anchor.h - Clean-Room [CR-1] Sticky Landmark Context Folding +
 *   Dual-Anchor (P_sys+tools + P_landmark + P_pre_think + P_end) Hybrid GDN+QSA
 *   Prefix Checkpointing (bridging q4_gdn_ckpt_ring + q4_gdn_dasc + q4_prefill_evict)
 *   AND sSAM -> HorizonKV Exact 2-Page Force-Include Bridge (0 B VRAM, 0% Quran drift)
 *
 * Design invariants:
 *   1. +0 B model weight changes, 0 B extra VRAM/VTCM, 0.000% Sacred Quran drift:
 *      - Sticky Landmark folding enforces a strict_no_fold verbatim/Quran latch that
 *        never alters or compacts a single token when engaged.
 *      - Dual-Anchor prefix hits require exact model_fp_sha256, owner_epoch, fold_epoch,
 *        media_digest[32], and byte-exact token memcmp verification (zero hash-collision
 *        risk; fail-closed on any mismatch or corruption).
 *      - Protected P_sys+tools anchor bank (up to 4 pinned profiles) isolates shared
 *        system+tools prefixes from single-turn evictions, side calls (title/summary),
 *        and multi-tab switches.
 *      - Optional crash-safe bounded LRU disk spill ("Q4DA" v1, 128-byte LE header +
 *        dual IEEE CRC32 + atomic O_CREAT|O_EXCL|O_NOFOLLOW rename) preserves anchors
 *        across model switches.
 *      - sSAM -> HorizonKV bridge injects <= 2 exact cold KV pages
 *        { floor(p* / B_page), floor((p* + lookahead) / B_page) } as force-include
 *        hints into Stage-1a SBOX/page selection with ZERO logit bias (TV = 0).
 *   2. Strictly valid ISO C11 & C++17 clean header; binary-identical LE wire ABI
 *      across LP64 & ILP32; zero static mutable scratch buffers; thread-safe.
 */
#ifndef Q4_PREFIX_DUAL_ANCHOR_H
#define Q4_PREFIX_DUAL_ANCHOR_H

#include "q4_gdn_ckpt_ring.h"
#include "q4_gdn_dasc.h"
#include "q4_hkv_v051.h"
#include "q4_prefill_evict.h"
#include "q4_runtime.h"
#include "sam_spec.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#define Q4_PDA_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
extern "C" {
#else
#define Q4_PDA_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

/* =========================================================================
 * 0. Status Codes & Canonical Constants
 * ========================================================================= */

#define Q4_PDA_OK                     0
#define Q4_PDA_ERR_INVALID_ARG      (-1)
#define Q4_PDA_ERR_OOM              (-2)
#define Q4_PDA_ERR_OVERFLOW         (-3)
#define Q4_PDA_ERR_STATE            (-4)
#define Q4_PDA_ERR_IO               (-5)
#define Q4_PDA_ERR_CORRUPT          (-6)
#define Q4_PDA_ERR_BUDGET           (-7)
#define Q4_PDA_ERR_BLOCKED_VERBATIM (-8)

#define Q4_PDA_MAX_SYS_SLOTS          4u
#define Q4_PDA_MAX_PLANNED_ANCHORS   32u
#define Q4_PDA_MIN_SYS_ANCHOR_TOKS   64u
#define Q4_PDA_MAX_TOKENS       2097152u

/* Disk spill container ("Q4DA" v1, LP64/ILP32-identical 128-byte LE wire header) */
#define Q4_PDA_SPILL_MAGIC       0x41443451u /* "Q4DA" little-endian */
#define Q4_PDA_SPILL_VERSION     1u
#define Q4_PDA_SPILL_HDR_BYTES   128u
#define Q4_PDA_SPILL_MAX_ENTRIES 64u
#define Q4_PDA_SPILL_DEF_MAX_MB  1024ULL

/* Sticky Landmark defaults */
#define Q4_LANDMARK_DEF_TRIGGER_RATIO   0.75f
#define Q4_LANDMARK_DEF_MIN_FOLD_SPAN   128u
#define Q4_LANDMARK_DEF_PRESERVE_RECENT 256u

/* sSAM -> HorizonKV exact 2-page force-include defaults (#3825) */
#define Q4_SAM_HKV_MAX_PIN_PAGES        2u
#define Q4_SAM_HKV_DEF_MIN_MATCH_LEN    4u
#define Q4_SAM_HKV_DEF_PAGE_TOKENS      64u
#define Q4_SAM_HKV_DEF_LOOKAHEAD_TOKS   16u
#define Q4_SAM_HKV_DEF_LOCAL_WINDOW     128u
#define Q4_SAM_HKV_MAX_PIN_R4_BLOCKS    32u /* 2 pages * 16 R=4 blocks/page */

/* =========================================================================
 * 1. [CR-1] Sticky Landmark Context Folding (Hybrid GDN+QSA Prefix-Preserving)
 * ========================================================================= */

typedef enum q4_landmark_fold_decision {
    Q4_LANDMARK_NO_FOLD          = 0, /* Below trigger threshold or insufficient foldable span */
    Q4_LANDMARK_SHOULD_FOLD      = 1, /* Ready to fold [sys_end .. fold_src_end) -> landmark */
    Q4_LANDMARK_BLOCKED_VERBATIM = 2  /* Blocked by strict_no_fold (Sacred Quran / verbatim) */
} q4_landmark_fold_decision_t;

typedef struct q4_landmark_cfg {
    uint32_t max_ctx_tokens;       /* Active context capacity (must be > 0) */
    float    fold_trigger_ratio;   /* Fold trigger fraction in (0.10, 0.98], default 0.75 */
    uint32_t min_fold_span_toks;   /* Minimum replaceable span length, default 128 */
    uint32_t preserve_recent_toks; /* Unfolded recent tail kept verbatim, default 256 */
    bool     strict_no_fold;       /* Sacred Quran / verbatim latch: NEVER fold tokens */
} q4_landmark_cfg_t;

typedef struct q4_landmark_fold_plan {
    q4_landmark_fold_decision_t decision;
    uint32_t sys_tools_end;        /* [0 .. sys_tools_end) stays untouched */
    uint32_t fold_src_start;       /* First token eligible to summarize */
    uint32_t fold_src_end;         /* Exclusive end of summarized span */
    uint32_t recent_tail_start;    /* First token of preserved recent tail */
    uint32_t trigger_tokens;       /* Computed trigger threshold */
    bool     is_refold;            /* True if replacing a prior frozen landmark */
} q4_landmark_fold_plan_t;

typedef struct q4_landmark_stats {
    bool     has_landmark;
    uint64_t fold_epoch;           /* Increments on every committed fold / refold */
    uint32_t sys_tools_tokens;     /* Length of immutable system+tools prefix */
    uint32_t summary_tokens;       /* Length of frozen summary block */
    uint32_t landmark_end_tokens;  /* sys_tools_tokens + summary_tokens */
    uint64_t total_folds;
    uint64_t total_refolds;
    uint64_t total_tokens_folded;
    uint64_t verbatim_blocks;
    uint64_t prefix_hits;
    uint64_t prefix_divergences;
    uint64_t landmark_fnv64;
} q4_landmark_stats_t;

typedef struct q4_sticky_landmark q4_sticky_landmark_t;

void q4_landmark_cfg_default(q4_landmark_cfg_t *cfg, uint32_t max_ctx_tokens);

q4_sticky_landmark_t *q4_landmark_create(const q4_landmark_cfg_t *cfg);
void                  q4_landmark_destroy(q4_sticky_landmark_t *lm);
void                  q4_landmark_reset(q4_sticky_landmark_t *lm);
int                   q4_landmark_set_strict_no_fold(q4_sticky_landmark_t *lm, bool strict);

/* Evaluate whether a prompt of `cur_tokens` with system+tools boundary `sys_tools_end`
 * should trigger Sticky Landmark folding. Pure decision; does not mutate state. */
int q4_landmark_plan_fold(q4_sticky_landmark_t *lm,
                          uint32_t cur_tokens,
                          uint32_t sys_tools_end,
                          q4_landmark_fold_plan_t *out_plan);

/* Freeze the immutable landmark prefix: [sys_tools_tokens || summary_tokens].
 * Once committed, all subsequent turns built with q4_landmark_build_folded_prompt()
 * emit byte-identical tokens [0 .. landmark_end) so GDN S-state and QSA KV caches
 * achieve ~100% prefix-cache hit across multi-turn chats.
 * Fails closed with Q4_PDA_ERR_BLOCKED_VERBATIM when strict_no_fold is enabled. */
int q4_landmark_commit_fold(q4_sticky_landmark_t *lm,
                            const int32_t *sys_tools_tokens,
                            uint32_t n_sys_tools,
                            const int32_t *summary_tokens,
                            uint32_t n_summary,
                            uint32_t original_folded_tokens,
                            uint64_t *out_fold_epoch_opt);

/* Assemble [frozen_sys_tools || frozen_summary || active_tail_tokens] into out_prompt.
 * Caller passes out_prompt == NULL (with out_len != NULL) to query required token count. */
int q4_landmark_build_folded_prompt(const q4_sticky_landmark_t *lm,
                                    const int32_t *active_tail_tokens,
                                    uint32_t n_active_tail,
                                    int32_t *out_prompt,
                                    uint32_t out_cap,
                                    uint32_t *out_len);

/* Verify byte-exact immutability of candidate prompt[0 .. landmark_end - 1].
 * Returns 1 if landmark exists and matches byte-for-byte, 0 on mismatch/no landmark, <0 on err. */
int q4_landmark_verify_prefix_immutable(q4_sticky_landmark_t *lm,
                                        const int32_t *prompt_ids,
                                        uint32_t n_prompt,
                                        uint32_t *out_landmark_end_opt);

void q4_landmark_get_stats(const q4_sticky_landmark_t *lm, q4_landmark_stats_t *out);

/* =========================================================================
 * 2. [CR-1] Dual-Anchor Hybrid GDN+QSA Prefix Coordinator
 *    (Bridges q4_gdn_ckpt_ring + q4_gdn_dasc + q4_prefill_evict + Disk Spill)
 * ========================================================================= */

typedef enum q4_pda_anchor_kind {
    Q4_PDA_ANCHOR_SYS_TOOLS = 1, /* Pinned P_sys+tools boundary (protected bank) */
    Q4_PDA_ANCHOR_LANDMARK  = 2, /* Frozen Sticky Landmark boundary */
    Q4_PDA_ANCHOR_PRE_THINK = 3, /* Immediately before <think> open token */
    Q4_PDA_ANCHOR_TAIL_T4   = 4, /* T-4 safety checkpoint short of prompt end */
    Q4_PDA_ANCHOR_TURN_END  = 5  /* Full turn-end checkpoint (P_end) */
} q4_pda_anchor_kind_t;

typedef enum q4_pda_restore_source {
    Q4_PDA_SRC_NONE       = 0,
    Q4_PDA_SRC_GDN_RING   = 1, /* Matched inside 4-slot rolling q4_gdn_ckpt_ring */
    Q4_PDA_SRC_SYS_BANK   = 2, /* Matched inside protected P_sys+tools bank */
    Q4_PDA_SRC_DISK_SPILL = 3  /* Matched from crash-safe "Q4DA" disk spill store */
} q4_pda_restore_source_t;

/* Optional pre-restore reclaim callback (e.g. shrink idle MoE cache before loading
 * a large snapshot on 8-12 GB phones). Invoked with internal mutex UNLOCKED. */
typedef uint64_t (*q4_pda_pre_restore_reclaim_fn)(void *user_ctx, uint64_t est_restore_bytes);

typedef struct q4_pda_cfg {
    uint32_t max_sys_slots;           /* Protected P_sys+tools slots [1..4], default 4 */
    uint32_t ring_max_slots;          /* Rolling ring slots [1..4], default 4 */
    uint32_t tail_backoff;            /* T-N fallback distance, default 4 */
    uint32_t min_sys_anchor_tokens;   /* Min tokens to anchor P_sys+tools, default 64 */
    uint64_t ram_cap_bytes;           /* Combined RAM cap across sys bank + ring (0=unlimited) */
    bool     enable_dasc_compaction;  /* Compact inactive slots via DASC when !strict_quran */
    bool     strict_quran_mode;       /* Zero-drift latch: disables lossy DASC & landmark fold */
    bool     allow_media_hash_match;  /* Allow prefix reuse iff 32-byte media_digest matches */
    bool     enable_disk_spill;       /* Persist anchors across model switches when dir set */
    char     spill_dir[512];          /* Optional disk spill directory (empty = RAM-only) */
    uint64_t max_spill_bytes;         /* Disk spill LRU cap (default 1 GiB when enabled) */
    q4_pda_pre_restore_reclaim_fn pre_restore_reclaim_fn;
    void                         *pre_restore_reclaim_ctx;
} q4_pda_cfg_t;

typedef struct q4_pda_anchor_plan {
    uint32_t count;
    uint32_t positions[Q4_PDA_MAX_PLANNED_ANCHORS];
    uint8_t  kinds[Q4_PDA_MAX_PLANNED_ANCHORS]; /* q4_pda_anchor_kind_t */
} q4_pda_anchor_plan_t;

typedef struct q4_pda_restore_info {
    bool                    hit;
    q4_pda_restore_source_t source;
    q4_pda_anchor_kind_t    anchor_kind;
    uint32_t                matched_tokens;
    uint32_t                seq_len;
    uint64_t                owner_epoch;
    uint64_t                fold_epoch;
    uint64_t                reclaimed_before_restore;
    bool                    expanded_from_dasc;
    bool                    has_media;
} q4_pda_restore_info_t;

typedef struct q4_pda_stats {
    uint32_t sys_slots_active;
    uint32_t ring_slots_active;
    uint32_t spill_files_tracked;
    uint64_t sys_ram_bytes;
    uint64_t ring_ram_bytes;
    uint64_t total_ram_bytes;
    uint64_t total_spill_bytes;
    uint64_t total_dasc_bytes_saved;
    uint64_t saves_sys;
    uint64_t saves_ring;
    uint64_t saves_spill;
    uint64_t lookups;
    uint64_t hits_sys;
    uint64_t hits_ring;
    uint64_t hits_spill;
    uint64_t identity_rejections;
    uint64_t media_rejections;
    uint64_t corrupt_spill_rejections;
    uint64_t spill_evictions;
    uint64_t total_tokens_reused;
    uint64_t prefill_evict_runs;
    uint64_t prefill_evict_bytes_reclaimed;
} q4_pda_stats_t;

typedef struct q4_prefix_dual_anchor q4_prefix_dual_anchor_t;

void q4_pda_cfg_default(q4_pda_cfg_t *cfg);

/* Detect system+tools boundary by scanning for the (n_sys_turns)-th closing/opening
 * chat-turn delimiter (im_start_tok_id), matching Harmony's Qwen4 template layout.
 * Returns boundary token index (>= min_tokens and < n_prompt), or 0 if not found. */
uint32_t q4_pda_find_sys_tools_boundary(const int32_t *prompt_ids,
                                        uint32_t n_prompt,
                                        int32_t im_start_tok_id,
                                        uint32_t n_sys_turns,
                                        uint32_t min_tokens);

/* Plan sorted, deduplicated dual-anchor cutpoints combining:
 *   P_sys+tools + optional P_landmark + q4_gdn_ckpt_plan_cutpoints(pre-<think>, T-4, P_end). */
int q4_pda_plan_anchors(const int32_t *prompt_ids,
                        uint32_t n_prompt,
                        int32_t tok_think_open,
                        uint32_t sys_tools_boundary_pos,
                        uint32_t landmark_boundary_pos,
                        uint32_t tail_backoff,
                        bool include_turn_end,
                        q4_pda_anchor_plan_t *out_plan);

/* Create coordinator, optionally attaching a DASC profile and a post-prefill eviction ctx.
 * Non-owning references to dasc_profile_opt (copied) and evict_ctx_opt (caller keeps alive). */
q4_prefix_dual_anchor_t *q4_pda_create(const q4_pda_cfg_t *cfg,
                                       const q4_dasc_profile_t *dasc_profile_opt,
                                       q4_prefill_evict_ctx_t *evict_ctx_opt);
void q4_pda_destroy(q4_prefix_dual_anchor_t *pda);
void q4_pda_clear_ram(q4_prefix_dual_anchor_t *pda);

/* Update DASC profile or Sacred Quran strict latch at runtime (thread-safe). */
void q4_pda_set_dasc_profile(q4_prefix_dual_anchor_t *pda,
                             const q4_dasc_profile_t *dasc_profile_opt);
void q4_pda_set_strict_quran_mode(q4_prefix_dual_anchor_t *pda, bool strict);

/* Zero-copy move-save of a checkpoint anchor into RAM (+ optional disk spill).
 * - Q4_PDA_ANCHOR_SYS_TOOLS saves into the protected P_sys+tools bank (never evicted
 *   by rolling turn/tool traffic).
 * - LANDMARK / PRE_THINK / TAIL_T4 / TURN_END route into the rolling q4_gdn_ckpt_ring
 *   (or media-keyed bank when has_media && allow_media_hash_match).
 * - On success, ownership of io_state buffers transfers to `pda` and *io_state is zeroed.
 *   On error, caller retains full ownership of *io_state. */
int q4_pda_save_anchor_move(q4_prefix_dual_anchor_t *pda,
                            const uint8_t model_fp_sha256[32],
                            uint64_t owner_epoch,
                            uint64_t fold_epoch,
                            const int32_t *tokens,
                            uint32_t n_tokens,
                            q4_pda_anchor_kind_t anchor_kind,
                            bool has_media,
                            const uint8_t media_digest_opt[32],
                            q4_prefix_state_t *io_state);

/* Find and restore the longest strictly-verified prefix anchor (< n_prompt, <= max_match_len)
 * across (1) rolling GDN ring, (2) protected P_sys+tools bank, and (3) disk spill store.
 * Returns 1 on hit (caller owns *out_state and frees via q4_prefix_state_free), 0 on miss, <0 on err. */
int q4_pda_restore_best(q4_prefix_dual_anchor_t *pda,
                        const uint8_t model_fp_sha256[32],
                        uint64_t owner_epoch,
                        uint64_t fold_epoch,
                        const int32_t *prompt_ids,
                        uint32_t n_prompt,
                        uint32_t max_match_len,
                        bool has_media,
                        const uint8_t media_digest_opt[32],
                        bool expand_to_fp32,
                        q4_prefix_state_t *out_state,
                        q4_pda_restore_info_t *out_info);

/* Bridge to q4_prefill_evict: select tier policy and run 4-stage post-prefill workspace
 * eviction immediately after prefill finishes so 8/12 GB hot-expert caches reclaim RAM. */
int q4_pda_on_prefill_complete(q4_prefix_dual_anchor_t *pda,
                               uint32_t prompt_tokens,
                               uint32_t ram_budget_mb,
                               double mem_total_mb,
                               double mem_avail_mb,
                               bool is_ufs_spill_mode,
                               q4_prefill_evict_run_stats_t *out_evict_stats_opt);

void q4_pda_get_stats(const q4_prefix_dual_anchor_t *pda, q4_pda_stats_t *out);

/* =========================================================================
 * 3. #3825 sSAM -> HorizonKV Exact 2-Page Force-Include Bridge
 *    (0 B VRAM, 0 Logit Bias / TV = 0, 100% Literal Recall at 32K-1M)
 * ========================================================================= */

typedef struct q4_sam_hkv_cfg {
    uint32_t min_match_len;        /* Minimum SAM suffix match length L (default: 4) */
    uint32_t page_tokens;          /* KV page granularity B_page (default: 64 tokens) */
    uint32_t lookahead_tokens;     /* Continuation offset for 2nd page (default: 16 tokens) */
    uint32_t local_window_tokens;  /* Recent hot window already kept in RAM (default: 128) */
    uint32_t max_pin_r4_blocks;    /* Cap on force-included R=4 blocks (default: 8, <= 32) */
} q4_sam_hkv_cfg_t;

typedef struct q4_sam_hkv_hint {
    bool     active;                                     /* True iff cold 1..2-page pin valid */
    uint32_t match_end_pos;                              /* p* from SAM automaton */
    uint32_t match_len;                                  /* L from SAM automaton */
    uint32_t page_tokens;                                /* B_page used */
    uint32_t n_pages;                                    /* 0, 1, or 2 distinct cold pages */
    uint32_t page_ids[Q4_SAM_HKV_MAX_PIN_PAGES];         /* { floor(p_end / B), floor((p_end + 16) / B) } */
    uint32_t n_r4_blocks;                                /* Exact R=4 indexer blocks pinned */
    uint32_t r4_block_ids[Q4_SAM_HKV_MAX_PIN_R4_BLOCKS]; /* Deduplicated, sorted ascending */
    uint32_t n_sboxes;                                   /* 0..2 distinct SBOX IDs covering pins */
    uint32_t sbox_ids[Q4_SAM_HKV_MAX_PIN_PAGES];         /* Deduplicated SBOX IDs */
} q4_sam_hkv_hint_t;

typedef struct q4_sam_hkv_bridge_stats {
    uint64_t queries;
    uint64_t hints_active;
    uint64_t hints_skipped_short;
    uint64_t hints_skipped_local;
    uint64_t sboxes_force_opened;
    uint64_t blocks_force_included;
    uint64_t blocks_already_present;
} q4_sam_hkv_bridge_stats_t;

void q4_sam_hkv_cfg_default(q4_sam_hkv_cfg_t *cfg);

/* Extract exact 2-page cold force-include hint from raw SAM match coordinates
 * (match_end_pos = p*, match_len = L) against context length `ctx_len`.
 * `sbox_width_blks_opt` (0 = default Q4_HKV_SBOX_DEFAULT_WIDTH=64) maps pinned
 * R=4 blocks to HorizonKV SBOX IDs; `total_r4_blocks_opt` (0 = derive from cold_limit). */
int q4_sam_hkv_extract_hint_raw(const q4_sam_hkv_cfg_t *cfg_opt,
                                uint32_t match_end_pos,
                                uint32_t match_len,
                                uint32_t ctx_len,
                                uint32_t total_r4_blocks_opt,
                                uint32_t sbox_width_blks_opt,
                                q4_sam_hkv_hint_t *out_hint);

/* Direct bridge from live q4_sam_spec_t (0 B extra VRAM, O(1) CPU). */
int q4_sam_hkv_extract_hint(const q4_sam_hkv_cfg_t *cfg_opt,
                            const q4_sam_spec_t *sam,
                            uint32_t ctx_len,
                            uint32_t total_r4_blocks_opt,
                            uint32_t sbox_width_blks_opt,
                            q4_sam_hkv_hint_t *out_hint);

/* Zero-allocation page-list force-include merge: ensures all hint->page_ids[0..n_pages-1]
 * appear in `io_page_ids[0..*io_n_pages - 1]` (strictly deduplicated, <= topk_pages).
 * Replaces only the lowest-priority tail slots when full. Zero logit bias! */
int q4_sam_hkv_merge_pinned_pages(const q4_sam_hkv_hint_t *hint,
                                  uint32_t *io_page_ids,
                                  uint32_t *io_n_pages,
                                  uint32_t topk_pages,
                                  uint32_t *out_newly_pinned_opt);

/* Exact Stage-1a SBOX Top-K wrapper with sSAM 2-page force-include:
 *   1. Executes standard q4_hkv_sbox_stage1a_topk() unchanged.
 *   2. When hint != NULL && hint->active, ensures every pinned R=4 block covering
 *      the literal match continuation is scored with the EXACT unmodified score_cb
 *      (opening its SBOX if bounded max_sboxes_to_open pruned it) and force-included
 *      into out_blk_ids[0..*out_n_blocks - 1] (<= topk_blocks, zero duplicates,
 *      zero fabricated scores, zero logit mutation). */
int q4_sam_hkv_sbox_stage1a_topk(const q4_hkv_sbox_index_t *idx,
                                 const float q_ix_512[Q4_FA_IDX_Q_FLOATS],
                                 uint32_t topk_blocks,
                                 float debias_alpha,
                                 q4_hkv_sbox_rank_mode_t rank_mode,
                                 uint32_t max_sboxes_to_open,
                                 q4_hkv_sbox_score_blocks_fn score_cb,
                                 void *score_user,
                                 const q4_sam_hkv_hint_t *hint_opt,
                                 uint32_t *out_blk_ids,
                                 float *out_blk_scores_opt,
                                 uint32_t *out_n_blocks,
                                 q4_hkv_sbox_prune_stats_t *out_stats_opt,
                                 q4_sam_hkv_bridge_stats_t *io_bridge_stats_opt);

/* =========================================================================
 * 4. Sacred Quran Verbatim Detector & Live q4_engine_t Bridge (W2-3)
 * ========================================================================= */

/* Conservative fail-closed UTF-8 Sacred Quran / Tajweed detector:
 * returns true if `utf8[0..len)` contains Qur'anic annotation signs
 * (U+06D6..U+06ED, U+0610..U+061A), Bismillah/Surah/Ayah/Quran Arabic or
 * English markers, so Sticky Landmark Folding & DASC compaction latch
 * strict_no_fold / strict_quran_mode (0.000% Quran drift!). */
bool q4_pda_text_is_sacred_quran(const char *utf8, size_t len);

/* Live q4_engine_t integration hooks (implemented in src/fastrpc_bridge.c):
 * - Zero extra RAM (+0 B) until q4_engine_ensure_dual_anchor() is called.
 * - Pre-restore reclaim hooks into q4_dmabuf_arbiter_global() cleanly. */
q4_prefix_dual_anchor_t *q4_engine_dual_anchor(q4_engine_t *eng);
q4_prefix_dual_anchor_t *q4_engine_ensure_dual_anchor(q4_engine_t *eng);

/* Update / query / clear the live sSAM -> HorizonKV cold 2-page pin hint on `eng`.
 * When `eng->flashkv` is active, immediately queues async 0-wait prefetch of the
 * pinned 1-2 cold pages; `q4_engine_flashkv_retrieve_and_attend()` and
 * `q4_engine_flashkv_prefill_select_chunked()` automatically force-include them
 * with 0 B extra VRAM and TV=0 unmodified scores! */
int  q4_engine_sam_hkv_update_hint(q4_engine_t *eng,
                                   const q4_sam_spec_t *sam,
                                   uint32_t ctx_len,
                                   uint32_t total_r4_blocks_opt,
                                   q4_sam_hkv_hint_t *out_hint_opt);
int  q4_engine_sam_hkv_update_hint_raw(q4_engine_t *eng,
                                       uint32_t match_end_pos,
                                       uint32_t match_len,
                                       uint32_t ctx_len,
                                       uint32_t total_r4_blocks_opt,
                                       q4_sam_hkv_hint_t *out_hint_opt);
void q4_engine_sam_hkv_clear_hint(q4_engine_t *eng);
bool q4_engine_sam_hkv_get_hint(const q4_engine_t *eng, q4_sam_hkv_hint_t *out_hint);
void q4_engine_sam_hkv_get_stats(const q4_engine_t *eng,
                                 uint64_t *out_hints_applied,
                                 uint64_t *out_pages_pinned);

int  q4_engine_sam_hkv_sbox_stage1a_topk(q4_engine_t *eng,
                                         const q4_hkv_sbox_index_t *idx,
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

#ifdef __cplusplus
}
#endif

#endif /* Q4_PREFIX_DUAL_ANCHOR_H */
