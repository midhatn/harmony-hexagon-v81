/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_8gb_hopt_sota.h - Clean-room v4.2 8 GB UFS Streaming & H-OPT SOTA Module
 *
 * Four decoupled, zero-dependency, Apache-2.0 clean-room runtime subsystems:
 *   1. Thread-Local Page/4KiB-Aligned mmap O_DIRECT Bounce-Buffer Pool (HKV#45):
 *      Eliminates per-call posix_memalign/free mmap_lock & ARM64 TLB shootdowns
 *      across QD=16 random UFS reads while strictly honoring NG-ODIR-DMABUF
 *      (never O_DIRECT into ION/DMA-BUF VM_PFNMAP pages; never io_uring).
 *   2. Zero-I/O Prefill Ring-to-Cache Top-K Expert Harvest & RAM-to-RAM Tail-Hit
 *      Preservation (llama.cpp#34660 Item #6 + MobiInfer#560):
 *      40 KiB (40x256 uint32) routing histogram + rank-tiered 6/3/1/0 clock_ref
 *      + blk.39 outlier pin priority + strictly 0-byte UFS DRAM-to-DRAM harvest.
 *   3. Per-Layer Eviction-Floor Protection, Speculative-Priority KV-over-MoE
 *      Pressure Ladder & Urgent Demand Zero-Cooldown Bypass (MobiInfer#776/#721/#777):
 *      Two-pass contiguous per-layer chunk floor + KV-before-MoE preservation/restore
 *      + monotonic eff_low_kb = max(shrink_low_kb, caller_low_kb) urgent bypass.
 *   4. H-OPT Finite-Horizon Eviction/Prefetch + Calibrated Lattice Tree (tau=1.5)
 *      & Full B=8 Draft / Truncated K_v=2..5 Verify Prefix (arXiv:2612.35846 +
 *      llama.cpp#36131 + llama.cpp#35503):
 *      Decouples trained B=8 diffusion draft geometry from 8 GB UFS verify prefix
 *      K_v in [2..5], uses lookahead tokens K_v..7 for Belady finite-horizon tau
 *      eviction & overrun-guarded prefetch, and builds tau=1.5 calibrated trees
 *      with exact uncalibrated q_prob + O(1) sibling normalizer for lossless T>0.
 */
#ifndef Q4_8GB_HOPT_SOTA_H
#define Q4_8GB_HOPT_SOTA_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct q4_spec_tree;
struct q4_tree_win_path;

/* =========================================================================
 * 1. Thread-Local Page/4KiB-Aligned mmap O_DIRECT Bounce Pool (HKV#45)
 * ========================================================================= */
#define Q4_ODIRECT_TLS_MIN_ALIGN   4096u
#define Q4_ODIRECT_TLS_INIT_BYTES  (256u * 1024u)       /* 256 KiB per-thread initial slab */
#define Q4_ODIRECT_TLS_MAX_BYTES   (4u * 1024u * 1024u) /* 4 MiB per-thread persistent cap */
#define Q4_ODIRECT_TLS_MAX_THREADS 256u                 /* Static BSS slots: 0 malloc!     */

typedef struct q4_odirect_tls_stats {
    uint64_t pool_hits;
    uint64_t pool_misses_mmap;
    uint64_t pool_grows;
    uint64_t pool_trims;
    uint64_t pool_oversized_calls;
    uint64_t active_threads;
    uint64_t mapped_bytes_current;
    uint64_t mapped_bytes_peak;
} q4_odirect_tls_stats_t;

/* Acquire a page/4KiB-aligned private anonymous mmap bounce buffer for O_DIRECT I/O.
 * Hot-path hit is lock-free via _Thread_local pointer. Requests > Q4_ODIRECT_TLS_MAX_BYTES
 * allocate an ephemeral mmap (*out_ephemeral = true) released via q4_odirect_tls_release(). */
uint8_t *q4_odirect_tls_acquire(size_t min_bytes, size_t *out_cap, bool *out_ephemeral);

/* Release an acquired buffer (instant no-op for persistent TLS buffers; munmap if ephemeral). */
void     q4_odirect_tls_release(uint8_t *buf, size_t cap, bool ephemeral);

/* Advise MADV_DONTNEED on current thread's persistent bounce buffer (reclaims RSS, keeps VA). */
uint64_t q4_odirect_tls_trim(void);

/* Explicitly munmap and release current thread's persistent bounce slot (thread-exit automatic). */
void     q4_odirect_tls_destroy_current(void);

void     q4_odirect_tls_get_stats(q4_odirect_tls_stats_t *out);
void     q4_odirect_tls_reset_stats(void);

/* Dedicated page/4KiB-aligned mmap slab helpers for persistent worker/write bounce buffers. */
uint8_t *q4_odirect_slab_alloc(size_t min_bytes, size_t *out_mapped_bytes);
void     q4_odirect_slab_free(uint8_t *ptr, size_t mapped_bytes);
uint64_t q4_odirect_slab_dontneed(uint8_t *ptr, size_t mapped_bytes);

/* =========================================================================
 * 2. Zero-I/O Prefill Ring-to-Cache Top-K Expert Harvest & Tail-Hit
 *    Preservation (llama.cpp#34660 Item #6 + MobiInfer#560)
 * ========================================================================= */
#define Q4_HARVEST_MAX_LAYERS   40u
#define Q4_HARVEST_MAX_EXPERTS  256u
#define Q4_HARVEST_HIST_BYTES   (Q4_HARVEST_MAX_LAYERS * Q4_HARVEST_MAX_EXPERTS * sizeof(uint32_t))

#define Q4_HARVEST_CLOCK_TIER0  6u /* Top 25% hot core / blk.39 outlier */
#define Q4_HARVEST_CLOCK_TIER1  3u /* 25-50% warm                       */
#define Q4_HARVEST_CLOCK_TIER2  1u /* 50-75% probationary               */
#define Q4_HARVEST_CLOCK_TIER3  0u /* >75% cold tail                    */

#define Q4_HARVEST_SRC_NOT_IN_RAM 0u /* Never read from UFS during harvest! */
#define Q4_HARVEST_SRC_IN_CACHE   1u /* Already in decode cache: promote    */
#define Q4_HARVEST_SRC_IN_RING    2u /* Resident in prefill ring: RAM copy  */
#define Q4_HARVEST_SRC_IN_T2_TAIL 3u /* Resident in T2 tail: preserve/copy  */

typedef struct q4_prefill_harvest {
    /* Exact 40 KiB (40 x 256 x uint32_t) routing histogram for Qwen4-35B-A3B */
    uint32_t counts[Q4_HARVEST_MAX_LAYERS][Q4_HARVEST_MAX_EXPERTS];
    uint64_t layer_total_routes[Q4_HARVEST_MAX_LAYERS];
    uint32_t num_layers;
    uint32_t experts_per_layer;
    uint64_t outlier_layer_mask;      /* Default: bit (num_layers - 1), i.e. blk.39 */
    uint64_t stat_zero_io_promotions;
    uint64_t stat_ram_ring_copies;
    uint64_t stat_tail_hits_preserved;
    uint64_t stat_ufs_bytes_avoided;
    uint64_t stat_ufs_bytes_read;     /* Strict invariant: always 0ULL */
} q4_prefill_harvest_t;

typedef struct q4_harvest_entry {
    uint16_t expert_id;
    uint8_t  clock_ref;      /* 6 / 3 / 1 / 0 */
    uint8_t  is_outlier_pin; /* 1 if blk.39 (or masked outlier layer) top-K pin */
    uint8_t  src_location;   /* Q4_HARVEST_SRC_* */
    uint8_t  reserved[3];
    uint32_t count;
} q4_harvest_entry_t;

typedef struct q4_harvest_plan {
    uint32_t           layer_id;
    uint32_t           n_entries;
    uint32_t           n_promote_in_place;
    uint32_t           n_copy_from_ring;
    uint32_t           n_preserve_tail;
    uint32_t           n_skipped_not_in_ram;
    uint32_t           n_outlier_pinned;
    uint64_t           ufs_bytes_required; /* Strict invariant: always 0ULL */
    q4_harvest_entry_t entries[Q4_HARVEST_MAX_EXPERTS];
} q4_harvest_plan_t;

typedef int (*q4_harvest_ram_copy_fn)(void *user,
                                      uint32_t layer_id,
                                      uint16_t expert_id,
                                      uint8_t src_location,
                                      uint8_t clock_ref,
                                      bool pin_outlier,
                                      uint64_t *out_bytes_copied);

void    q4_prefill_harvest_init(q4_prefill_harvest_t *h,
                                uint32_t num_layers,
                                uint32_t experts_per_layer);
void    q4_prefill_harvest_reset(q4_prefill_harvest_t *h);
void    q4_prefill_harvest_record_layer(q4_prefill_harvest_t *h,
                                        uint32_t layer_id,
                                        const uint32_t *counts,
                                        uint32_t n_experts);
void    q4_prefill_harvest_record_ids(q4_prefill_harvest_t *h,
                                      uint32_t layer_id,
                                      const uint16_t *expert_ids,
                                      uint32_t n_ids);
uint8_t q4_prefill_harvest_clock_ref_for_rank(uint32_t rank,
                                              uint32_t capacity,
                                              bool is_outlier_layer);
int     q4_prefill_harvest_plan_layer(const q4_prefill_harvest_t *h,
                                      uint32_t layer_id,
                                      uint32_t cache_cap_for_layer,
                                      const uint8_t *in_cache_mask256,
                                      const uint8_t *in_ring_mask256,
                                      const uint8_t *in_t2_tail_mask256,
                                      q4_harvest_plan_t *out_plan);
int     q4_prefill_harvest_execute_zero_io(q4_prefill_harvest_t *h,
                                           const q4_harvest_plan_t *plan,
                                           q4_harvest_ram_copy_fn copy_cb,
                                           void *user);

/* =========================================================================
 * 3. Per-Layer Eviction-Floor Protection, KV-over-MoE Pressure Ladder &
 *    Urgent Demand Zero-Cooldown Bypass (MobiInfer#776/#721/#777)
 * ========================================================================= */
#define Q4_EVICT_FLOOR_MAX_LAYERS 64u
#define Q4_EVICT_FLOOR_MAX_STEPS  512u

typedef struct q4_evict_floor_step {
    uint16_t layer_id;
    uint16_t chunk_idx;   /* Always highest resident index -> preserves [0..r-1] contiguous */
    uint8_t  pass_id;     /* 1 = floor-protected pass, 2 = deadlock-fallback pass */
    uint8_t  reserved[3];
    uint64_t chunk_bytes;
} q4_evict_floor_step_t;

typedef struct q4_evict_floor_plan {
    uint32_t              n_steps;
    uint32_t              pass1_evictions;
    uint32_t              pass2_fallback_evictions;
    uint32_t              auto_pressure_floor;
    uint64_t              total_reclaimed_bytes;
    bool                  target_met;
    q4_evict_floor_step_t steps[Q4_EVICT_FLOOR_MAX_STEPS];
} q4_evict_floor_plan_t;

uint32_t q4_evict_floor_compute_auto(uint32_t max_resident_chunks,
                                     uint32_t n_layers,
                                     uint32_t base_chunks,
                                     uint32_t chunks_per_layer);

int q4_evict_floor_plan(const uint32_t *layer_res,
                        const uint32_t *layer_min_floor,
                        const uint64_t *layer_chunk_bytes,
                        uint32_t n_layers,
                        uint32_t chunks_per_layer,
                        uint32_t base_chunks,
                        uint32_t max_resident_chunks,
                        uint64_t outlier_protect_mask,
                        uint64_t target_reclaim_bytes,
                        bool allow_pass2_fallback,
                        q4_evict_floor_plan_t *out_plan,
                        uint32_t *out_final_res);

typedef enum q4_ladder_action {
    Q4_LADDER_NONE           = 0,
    Q4_LADDER_TRIM_EPHEMERAL = 1,
    Q4_LADDER_SHRINK_MOE     = 2,
    Q4_LADDER_SPILL_KV       = 3,
    Q4_LADDER_RESTORE_KV     = 4,
    Q4_LADDER_REGROW_MOE     = 5
} q4_ladder_action_t;

typedef struct q4_pressure_ladder_state {
    uint64_t moe_shrunk_bytes;
    uint64_t kv_spilled_bytes;
    bool     kv_unpinned;
    bool     sticky_no_regrow;
    uint64_t stat_moe_first_shrinks;
    uint64_t stat_kv_spills_avoided;
    uint64_t stat_kv_first_restores;
    uint64_t stat_reset_immediate_kv_restores;
} q4_pressure_ladder_state_t;

typedef struct q4_pressure_ladder_shrink_plan {
    q4_ladder_action_t actions[4];
    uint32_t           n_actions;
    uint64_t           ephemeral_target_bytes;
    uint64_t           moe_target_bytes;
    uint64_t           kv_target_bytes;
    bool               kv_spared;
} q4_pressure_ladder_shrink_plan_t;

typedef struct q4_pressure_ladder_restore_plan {
    q4_ladder_action_t actions[2];
    uint32_t           n_actions;
    bool               restore_kv_first;
    bool               allow_moe_regrow;
} q4_pressure_ladder_restore_plan_t;

void q4_pressure_ladder_init(q4_pressure_ladder_state_t *st, bool sticky_no_regrow);
void q4_pressure_ladder_plan_shrink(q4_pressure_ladder_state_t *st,
                                    uint64_t target_reclaim_bytes,
                                    uint64_t avail_ephemeral_bytes,
                                    uint64_t avail_moe_reclaim_bytes,
                                    uint64_t avail_kv_spill_bytes,
                                    bool is_emergency,
                                    q4_pressure_ladder_shrink_plan_t *out);
void q4_pressure_ladder_plan_restore(q4_pressure_ladder_state_t *st,
                                     bool force_override_sticky,
                                     q4_pressure_ladder_restore_plan_t *out);
bool q4_pressure_ladder_on_session_reset(q4_pressure_ladder_state_t *st);

typedef struct q4_urgent_cooldown {
    uint64_t routine_cooldown_ns;
    uint64_t next_routine_allowed_ns;
    uint64_t shrink_low_kb;
    uint64_t stat_routine_triggers;
    uint64_t stat_cooldown_blocks;
    uint64_t stat_urgent_bypasses;
} q4_urgent_cooldown_t;

typedef struct q4_urgent_decision {
    bool     should_shrink;
    bool     bypassed_cooldown;
    uint64_t eff_low_kb;
    uint64_t deficit_kb;
    uint64_t next_routine_allowed_ns;
} q4_urgent_decision_t;

void q4_urgent_cooldown_init(q4_urgent_cooldown_t *c,
                             uint64_t shrink_low_kb,
                             uint32_t routine_cooldown_ms);
void q4_urgent_cooldown_eval(q4_urgent_cooldown_t *c,
                             uint64_t now_monotonic_ns,
                             uint64_t mem_avail_kb,
                             uint64_t caller_low_kb,
                             uint32_t need_mb,
                             uint32_t cooldown_ms,
                             q4_urgent_decision_t *out);

/* =========================================================================
 * 4. H-OPT Finite-Horizon Eviction/Prefetch + Calibrated Lattice Tree
 *    (tau=1.5) & Full B=8 / K_v=2..5 Prefix Split (arXiv:2612.35846 +
 *    llama.cpp#36131 + llama.cpp#35503)
 * ========================================================================= */
#define Q4_TREE_CALIB_TAU_DEFAULT  1.5f
#define Q4_TREE_CALIB_MAX_NODES    8u
#define Q4_HOPT_FULL_DRAFT_B       8u    /* Full trained DFlash-2 block size */
#define Q4_HOPT_UFS_MIN_KV         2u    /* Minimum 8 GB UFS verify prefix   */
#define Q4_HOPT_UFS_MAX_KV         5u    /* Maximum 8 GB UFS verify prefix   */
#define Q4_HOPT_DEEP_CTX_B8_POS    4096u /* Keep full B=8 at deep ctx (#35503) */
#define Q4_HOPT_TIER1_CORE_K       8u    /* Top-8 earliest-tau core protected */
#define Q4_HOPT_TIER2_HORIZON_K    32u   /* Ranks 9..32 horizon tier          */
#define Q4_HOPT_TAU_INF            0xFFFFFFFFu

typedef struct q4_tree_calib_meta {
    float q_prob[Q4_TREE_CALIB_MAX_NODES];       /* Exact uncalibrated draft q(tok|parent) */
    float sibling_norm[Q4_TREE_CALIB_MAX_NODES]; /* O(1) residual 1 - sum_{prev sib} q     */
    float calib_reach[Q4_TREE_CALIB_MAX_NODES];  /* tau-calibrated path score (shape only) */
    float tau_used;
    bool  auto_collapsed_linear;
} q4_tree_calib_meta_t;

/* Build K<=8 ancestor-closed calibrated best-first lattice tree (llama.cpp#36131).
 * Uses p^(1/tau) for expansion ranking while storing exact uncalibrated q_prob[]
 * and O(1) sibling normalizers for lossless T>0 verification. Optional per-candidate
 * cold_expert_penalty in [0, 0.5] applies EcoSpec UFS-miss tie-breaking. */
int q4_tree_build_calibrated_lattice_k8(uint32_t anchor_tok,
                                        const uint32_t *cand_ids,
                                        const float *cand_probs,
                                        const float *cand_cold_penalty,
                                        uint32_t n_slots,
                                        uint32_t top_c,
                                        uint32_t max_nodes,
                                        uint32_t max_branch,
                                        float tau,
                                        struct q4_spec_tree *out_tree,
                                        q4_tree_calib_meta_t *out_meta);

/* Read Q4_TREE_CALIB_TAU env var (default 1.5f; returns 1.0f if "1" or "off"). */
float q4_tree_calib_env_tau(void);

/* Exact TV=0 lossless T>0 verification for deterministic calibrated lattice trees:
 * accepts child c_i with exact probability p(c_i) (maximal multi-branch acceptance
 * sum_{c in C(u)} p(c)), else samples from exact residual p restricted to V \ C(u). */
int q4_tree_verify_sample_lattice_t_gt_0(const struct q4_spec_tree *tree,
                                         const float *target_probs_flat,
                                         uint32_t vocab,
                                         uint32_t max_accept,
                                         uint64_t *rng_state,
                                         struct q4_tree_win_path *out_win);

/* Exact TV=0 lossless T>0 sequential multi-sibling rejection sampling for stochastically
 * sampled trees using exact uncalibrated meta->q_prob[] and O(1) meta->sibling_norm[].
 * _ws() accepts a caller-owned double[vocab] workspace (zero heap alloc on hot paths);
 * the wrapper uses a 1024-double stack fast path for small vocabularies. */
int q4_tree_verify_sample_stoch_t_gt_0_ws(const struct q4_spec_tree *tree,
                                          const q4_tree_calib_meta_t *meta,
                                          const float *target_probs_flat,
                                          const float *draft_probs_flat,
                                          uint32_t vocab,
                                          uint32_t max_accept,
                                          uint64_t *rng_state,
                                          double *scratch_vocab,
                                          struct q4_tree_win_path *out_win);
int q4_tree_verify_sample_stoch_t_gt_0(const struct q4_spec_tree *tree,
                                       const q4_tree_calib_meta_t *meta,
                                       const float *target_probs_flat,
                                       const float *draft_probs_flat,
                                       uint32_t vocab,
                                       uint32_t max_accept,
                                       uint64_t *rng_state,
                                       struct q4_tree_win_path *out_win);

typedef struct q4_hopt_ctrl {
    uint32_t num_layers;
    uint32_t experts_per_layer;
    uint32_t draft_b;           /* Trained draft block size (default 8) */
    uint32_t verify_kv;         /* Verified prefix tokens K_v in [2..8] */
    bool     ufs_spill_active;
    uint64_t decode_step;
    /* Compact 40 KiB relative next-use tau table (Q4_HOPT_TAU_INF = unpredicted Tier 3) */
    uint32_t tau_rel[Q4_HARVEST_MAX_LAYERS][Q4_HARVEST_MAX_EXPERTS];
    float    overrun_ema;       /* Fraction of prefetches arriving late [0..1] */
    uint32_t pf_budget;         /* Active overrun-guarded prefetch depth [0..8] */
    uint32_t pf_budget_min;
    uint32_t pf_budget_max;
    uint64_t stat_horizon_updates;
    uint64_t stat_tier1_spared;
    uint64_t stat_tier3_evicted;
    uint64_t stat_overrun_throttles;
    uint64_t stat_overrun_recoveries;
    uint64_t stat_full_b8_preserved;
} q4_hopt_ctrl_t;

void     q4_hopt_init(q4_hopt_ctrl_t *h,
                      uint32_t num_layers,
                      uint32_t experts_per_layer,
                      bool ufs_spill_active);
void     q4_hopt_reset(q4_hopt_ctrl_t *h);
bool     q4_hopt_should_keep_full_b8(uint32_t anchor_pos, bool ufs_spill_active);
uint32_t q4_hopt_choose_verify_kv(const q4_hopt_ctrl_t *h,
                                  double cache_hit_pct,
                                  double accept_len_ewma,
                                  bool ufs_spill_active);
uint64_t q4_hopt_calc_tau(uint64_t decode_step,
                          uint32_t num_layers,
                          uint32_t verify_kv,
                          uint32_t draft_offset_d,
                          uint32_t layer_id);
void     q4_hopt_begin_step(q4_hopt_ctrl_t *h, uint64_t decode_step, uint32_t verify_kv);
void     q4_hopt_record_predicted_experts(q4_hopt_ctrl_t *h,
                                          uint32_t layer_id,
                                          uint32_t draft_offset_d,
                                          const uint16_t *expert_ids,
                                          uint32_t n_experts);
uint8_t  q4_hopt_classify_tier(const q4_hopt_ctrl_t *h,
                               uint32_t layer_id,
                               uint16_t expert_id,
                               uint32_t *out_tau_rel);
int32_t  q4_hopt_pick_evict_victim(q4_hopt_ctrl_t *h,
                                   uint32_t layer_id,
                                   const uint16_t *cand_experts,
                                   const uint32_t *cand_lru_age,
                                   uint32_t n_cands);
uint32_t q4_hopt_observe_prefetch_overrun(q4_hopt_ctrl_t *h,
                                          uint32_t issued,
                                          uint32_t late_overruns);

#ifdef __cplusplus
}
#endif

#endif /* Q4_8GB_HOPT_SOTA_H */
