/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * q4_prefill_evict.h - Clean-room 4-Stage Post-Prefill Workspace/Runner Eviction
 *                      (google-ai-edge/LiteRT#13339 + Morrowmake/fitq#131)
 *
 * Eliminates steady-state decode RSS bloat, Linux buddy compaction stalls, and
 * major page faults on RAM-constrained (8 GB / 12 GB) Android devices while
 * respecting MNN#5060 sticky-pool discipline on 16 GB all-resident flagships:
 *
 *   Stage 1 (All tiers):   POSIX_FADV_DONTNEED across registered streamed weight/spill
 *                          file descriptors (prevents sticky Active(file) Linux buddy
 *                          compaction failure per fitq#131, 0 ms FastRPC remap cost).
 *   Stage 2 (<=12 GB):     Host transient prefill/repack scratch eviction via
 *                          madvise(MADV_DONTNEED), munmap, or free.
 *   Stage 3 (<=8 GB / low MemAvail): Ephemeral prefill-only runner/arena teardown
 *                          (e.g. idle K_super=512..1024 TWO_PASS DMA-BUF arena +
 *                          vision/taps staging) returning 50-120 MiB to PD-LRU/OS
 *                          immediately before decode begins.
 *   Stage 4 (<=12 GB):     Allocator purge (mallopt M_PURGE_ALL / malloc_trim(0))
 *                          gated on reclaimed_bytes >= purge_min_bytes, with
 *                          VmRSS before/after accounting.
 */
#ifndef Q4_PREFILL_EVICT_H
#define Q4_PREFILL_EVICT_H

#include "q4_runtime.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_PREFILL_EVICT_MAX_FDS       16u
#define Q4_PREFILL_EVICT_MAX_HOST_BUFS 32u
#define Q4_PREFILL_EVICT_MAX_RUNNERS    8u

typedef enum q4_prefill_evict_policy {
    Q4_EVICT_POLICY_OFF         = 0, /* Explicit A/B bypass (Q4_POST_PREFILL_EVICT=0) */
    Q4_EVICT_POLICY_STICKY_16GB = 1, /* 16 GB flagship: Stage 1 fadvise only (keep DSP pools sticky) */
    Q4_EVICT_POLICY_BALANCED    = 2, /* 12 GB mid-tier: Stages 1+2+4 (+Stage 3 if MemAvail low) */
    Q4_EVICT_POLICY_AGGRESSIVE  = 3  /* 8 GB / UFS spill / low MemAvail: all 4 stages */
} q4_prefill_evict_policy_t;

typedef enum q4_evict_host_buf_kind {
    Q4_EVICT_BUF_MADVISE = 1, /* Reusable page-aligned buffer: madvise(MADV_DONTNEED), VA kept */
    Q4_EVICT_BUF_MUNMAP  = 2, /* Ephemeral mmap: madvise(MADV_DONTNEED) + munmap + *slot=NULL */
    Q4_EVICT_BUF_FREE    = 3  /* Ephemeral malloc/memalign: free + *slot=NULL */
} q4_evict_host_buf_kind_t;

/* Runner teardown callback: releases ephemeral prefill-only arena/buffers and returns bytes freed. */
typedef uint64_t (*q4_prefill_runner_evict_fn)(void *user_ctx);

typedef struct q4_prefill_evict_cfg {
    bool     has_policy_override;
    q4_prefill_evict_policy_t policy_override;
    uint32_t min_prompt_tokens;       /* Skip Stages 2-4 on tiny prompts (default: 32) */
    uint64_t purge_min_bytes;         /* Stage 4 allocator purge gate (default: 4 MiB) */
    double   low_mem_avail_mb;        /* Escalate BALANCED -> AGGRESSIVE below this (def: 1800.0) */
    double   critical_mem_avail_mb;   /* Escalate even STICKY_16GB -> BALANCED below this (def: 1100.0) */
} q4_prefill_evict_cfg_t;

typedef struct q4_prefill_evict_run_stats {
    q4_prefill_evict_policy_t policy_applied;
    uint32_t stage1_fds_advised;
    uint64_t stage1_fadvise_bytes;
    uint32_t stage2_bufs_evicted;
    uint64_t stage2_bytes_released;
    uint32_t stage3_runners_evicted;
    uint64_t stage3_bytes_released;
    bool     stage4_allocator_purged;
    uint64_t total_bytes_reclaimed;   /* Stage 2 + Stage 3 bytes released */
    double   vm_rss_before_mb;
    double   vm_rss_after_mb;
    double   elapsed_ms;
} q4_prefill_evict_run_stats_t;

typedef struct q4_prefill_evict_totals {
    uint64_t runs;
    uint64_t stage1_calls;
    uint64_t stage2_bytes_total;
    uint64_t stage3_bytes_total;
    uint64_t stage4_purges;
} q4_prefill_evict_totals_t;

typedef struct q4_prefill_evict_ctx q4_prefill_evict_ctx_t;

void q4_prefill_evict_cfg_default(q4_prefill_evict_cfg_t *cfg);
const char *q4_prefill_evict_policy_name(q4_prefill_evict_policy_t policy);
q4_prefill_evict_policy_t q4_prefill_evict_parse_env(const char *env_val,
                                                     bool *out_explicit);

/* Tier-aware policy selector synthesizing LiteRT#13339 (8/12 GB) & MNN#5060 (16 GB sticky). */
q4_prefill_evict_policy_t q4_prefill_evict_select_policy(uint32_t ram_budget_mb,
                                                         double mem_total_mb,
                                                         double mem_avail_mb,
                                                         bool is_ufs_spill_mode,
                                                         const q4_prefill_evict_cfg_t *cfg);

q4_prefill_evict_ctx_t *q4_prefill_evict_create(const q4_prefill_evict_cfg_t *cfg);
void                    q4_prefill_evict_destroy(q4_prefill_evict_ctx_t *ctx);

/* Stage 1: Register a streamed file descriptor for post-prefill POSIX_FADV_DONTNEED.
 * Returns handle index >= 0 on success, -1 if full/invalid. */
int q4_prefill_evict_register_fd(q4_prefill_evict_ctx_t *ctx,
                                 int fd,
                                 uint64_t off,
                                 uint64_t len,
                                 const char *label);
int q4_prefill_evict_unregister_fd(q4_prefill_evict_ctx_t *ctx, int handle);

/* Stage 2: Register a transient host prefill/repack buffer pointer slot.
 * `ptr_slot` points to caller's pointer variable (`void *buf`); for MUNMAP/FREE,
 * `*ptr_slot` is atomically nulled after release so repeated calls are idempotent! */
int q4_prefill_evict_register_host_buf(q4_prefill_evict_ctx_t *ctx,
                                       void **ptr_slot,
                                       size_t *bytes_slot,
                                       q4_evict_host_buf_kind_t kind,
                                       const char *label);
int q4_prefill_evict_unregister_host_buf(q4_prefill_evict_ctx_t *ctx, int handle);

/* Stage 3: Register an ephemeral prefill-only runner/arena teardown callback.
 * Callbacks are invoked with the context mutex UNLOCKED so callbacks may safely query
 * q4_prefill_evict_get_totals() or unregister handles without self-deadlock. */
int q4_prefill_evict_register_runner(q4_prefill_evict_ctx_t *ctx,
                                     const char *name,
                                     q4_prefill_runner_evict_fn teardown_fn,
                                     void *user_ctx);
int q4_prefill_evict_unregister_runner(q4_prefill_evict_ctx_t *ctx, int handle);

/* Execute the 4-stage post-prefill eviction pipeline (zero heap allocations!). */
int q4_prefill_evict_run(q4_prefill_evict_ctx_t *ctx,
                         q4_prefill_evict_policy_t policy,
                         uint32_t prompt_tokens,
                         q4_prefill_evict_run_stats_t *out_stats);

/* Live q4_engine_t convenience entry: auto-selects tier policy from engine RAM budget,
 * UFS spill mode, and live /proc/meminfo, then executes the 4-stage eviction pass. */
int q4_prefill_evict_run_for_engine(q4_prefill_evict_ctx_t *ctx,
                                    const q4_engine_t *eng,
                                    uint32_t prompt_tokens,
                                    q4_prefill_evict_run_stats_t *out_stats);

void q4_prefill_evict_get_totals(const q4_prefill_evict_ctx_t *ctx,
                                 q4_prefill_evict_totals_t *out);

#ifdef __cplusplus
}
#endif

#endif /* Q4_PREFILL_EVICT_H */
