/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * src/q4_cdsp_health_guard.h — Process-Wide CDSP Quarantined DMA-BUF Ledger,
 *                              Multi-Engine HyperOS DMA-BUF Arbiter, Pre-Snapshot
 *                              MoE Reclaim Planner & Persistent CDSP Crash-Loop
 *                              Probe Sentinel
 *
 * Clean-room Apache-2.0 ISO C11 implementation (zero vendor dependencies,
 * thread-safe, ASan/UBSan clean):
 *   1. Process-global atomic quarantined DMA-BUF / rpcmem byte ledger
 *      (`g_quarantined_dmabuf_bytes`) surviving engine close/reloads so an
 *      unconfirmed FastRPC unmap cannot silently cause multi-GiB reload OOMs.
 *   2. Unified multi-engine DMA-BUF arbiter covering LLM, ImageGen, OCR, Audio,
 *      and Auxiliary engines with HyperOS / MIUI 1.5 GiB DMA-BUF cap detection,
 *      pre-snapshot idle MoE growth shrink planning, and idle/thermal teardown
 *      policy.
 *   3. Crash-safe POSIX atomic file sentinel (`write` + `fsync` + `rename`)
 *      guarding `libcdsprpc.so` initialization against OEM driver boot-loops,
 *      with automatic recovery on OS/app build fingerprint change (OTA) or
 *      cooldown expiry.
 */
#ifndef Q4_CDSP_HEALTH_GUARD_H
#define Q4_CDSP_HEALTH_GUARD_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Constants & Error Codes
 * ========================================================================= */

#define Q4_CDSP_GUARD_OK                  0
#define Q4_CDSP_GUARD_ERR_INVALID        -1
#define Q4_CDSP_GUARD_ERR_BUDGET_LOW     -2
#define Q4_CDSP_GUARD_ERR_CAP_EXCEEDED   -3
#define Q4_CDSP_GUARD_ERR_IO             -4

/* Conservative HyperOS / MIUI per-process ION/DMA-BUF ceiling (1.5 GiB). */
#define Q4_HYPEROS_DMABUF_CAP_BYTES      (1536ULL * 1024ULL * 1024ULL)

/* Mobiinfer #377/#379: Conservative HONOR MagicOS DMA-BUF / RAM ceiling (2.0 GiB DMA-BUF, 55% RAM). */
#define Q4_MAGICOS_DMABUF_CAP_BYTES      (2048ULL * 1024ULL * 1024ULL)

/* Mobiinfer #351/#465: Android 17 libcdsprpc.so Scudo abort fallback BEFORE 3rd retry (max 2 tries). */
#define Q4_CDSP_SCUDO_MAX_RETRIES        2u

/* IRIDIS: Hard 60% MemTotal LMK survival cutoff. */
#define Q4_IRIDIS_LMK_MEMTOTAL_PCT       60u

/* Default graceful idle teardown window (60 seconds in background). */
#define Q4_CDSP_IDLE_TEARDOWN_DEFAULT_MS (60000ULL)

/* Default crash-loop sentinel parameters (2 crashes within 24 hours). */
#define Q4_CDSP_SENTINEL_DEFAULT_MAX_CRASHES 2u
#define Q4_CDSP_SENTINEL_DEFAULT_COOLDOWN_MS (24ULL * 3600ULL * 1000ULL)

/* Thermal severity levels aligned with Android PowerManager / AThermalManager. */
typedef enum q4_cdsp_thermal_level_e {
    Q4_CDSP_THERMAL_NONE      = 0,
    Q4_CDSP_THERMAL_LIGHT     = 1,
    Q4_CDSP_THERMAL_MODERATE  = 2,
    Q4_CDSP_THERMAL_SEVERE    = 3,
    Q4_CDSP_THERMAL_CRITICAL  = 4,
    Q4_CDSP_THERMAL_EMERGENCY = 5,
    Q4_CDSP_THERMAL_SHUTDOWN  = 6
} q4_cdsp_thermal_level_t;

/* Engine slots tracked by the unified multi-engine DMA-BUF arbiter. */
typedef enum q4_dmabuf_engine_slot_e {
    Q4_DMABUF_SLOT_LLM   = 0,
    Q4_DMABUF_SLOT_IMG   = 1,
    Q4_DMABUF_SLOT_OCR   = 2,
    Q4_DMABUF_SLOT_AUDIO = 3,
    Q4_DMABUF_SLOT_AUX   = 4,
    Q4_DMABUF_SLOT_COUNT = 5
} q4_dmabuf_engine_slot_t;

/* =========================================================================
 * 1. Process-Global Atomic Quarantined DMA-BUF / rpcmem Ledger
 * ========================================================================= */

typedef struct q4_cdsp_quarantine_stats_s {
    uint64_t live_bytes;       /* Currently pinned unconfirmed DMA-BUF bytes */
    uint64_t peak_bytes;       /* Process-lifetime peak quarantined bytes    */
    uint32_t live_count;       /* Currently quarantined mapping count        */
    uint32_t total_faults;     /* Process-lifetime quarantine fault events   */
    uint32_t total_reclaimed;  /* Process-lifetime late-reclaim successes    */
    int32_t  last_error_code;  /* Last FastRPC / HAP unmap error recorded    */
} q4_cdsp_quarantine_stats_t;

/* Record unconfirmed/leaked DMA-BUF bytes that remain pinned in the process
 * after a failed CDSP unmap (e.g. FastRPC 0x27). Overflow-saturating & lock-free. */
uint64_t q4_cdsp_quarantine_record_bytes(uint64_t bytes, int32_t unmap_err);

/* Subtract bytes when a previously quarantined mapping is successfully unmapped.
 * Clamps cleanly at 0 (never underflows). */
uint64_t q4_cdsp_quarantine_reclaim_bytes(uint64_t bytes);

/* Read current process-global quarantined DMA-BUF bytes (acquire semantics). */
uint64_t q4_cdsp_quarantine_get_bytes(void);

/* Capture a snapshot of process-global quarantine counters. */
void q4_cdsp_quarantine_get_stats(q4_cdsp_quarantine_stats_t *out);

/* Compute effective reload budget after deducting process-global quarantined
 * DMA-BUF bytes. Returns Q4_CDSP_GUARD_OK if `effective >= min_floor_bytes`,
 * or Q4_CDSP_GUARD_ERR_BUDGET_LOW if reloading would risk LMKD/OOM failure. */
int q4_cdsp_quarantine_effective_budget(uint64_t  raw_budget_bytes,
                                        uint64_t  min_floor_bytes,
                                        uint64_t *out_effective_bytes);

/* Test-only helper: reset all process-global quarantine atomics to 0. */
void q4_cdsp_quarantine_reset_for_test(void);

/* =========================================================================
 * 2. Unified Multi-Engine DMA-BUF & HyperOS 1.5 GiB Cap Arbiter
 * ========================================================================= */

typedef struct q4_dmabuf_oem_policy_s {
    uint64_t cap_bytes;             /* Effective total DMA-BUF cap across all engines */
    uint8_t  is_hyperos_or_miui;    /* 1 if Xiaomi/Redmi/POCO HyperOS/MIUI detected   */
    uint8_t  disable_elastic_resize;/* 1 to default elastic DMA-BUF resize OFF        */
    uint8_t  is_honor_magicos;      /* 1 if HONOR MagicOS detected (Mobiinfer #379)   */
    uint8_t  pad[5];
} q4_dmabuf_oem_policy_t;

typedef struct q4_dmabuf_arbiter_snapshot_s {
    uint64_t cap_bytes;
    uint64_t quarantined_bytes;
    uint64_t total_reserved_bytes;
    uint64_t available_bytes;
    uint64_t slot_bytes[Q4_DMABUF_SLOT_COUNT];
    uint8_t  is_hyperos_or_miui;
    uint8_t  disable_elastic_resize;
    uint8_t  pad[6];
} q4_dmabuf_arbiter_snapshot_t;

typedef struct q4_dmabuf_arbiter_s q4_dmabuf_arbiter_t;

/* Classify OEM/OS DMA-BUF cap policy without touching Android system properties
 * directly (caller passes `ro.product.brand`, `ro.product.manufacturer`,
 * `ro.mi.os.version.name`, `ro.miui.ui.version.name`, or NULL).
 * `default_cap_bytes` is used for non-HyperOS devices; if `override_cap_bytes > 0`,
 * it overrides the computed cap while preserving HyperOS detection flags. */
void q4_dmabuf_detect_oem_policy(const char             *brand,
                                 const char             *manufacturer,
                                 const char             *hyperos_ver,
                                 const char             *miui_ver,
                                 uint64_t                default_cap_bytes,
                                 uint64_t                override_cap_bytes,
                                 q4_dmabuf_oem_policy_t *out_policy);

/* Mobiinfer #377/#379: Extended OEM policy covering Xiaomi HyperOS (1.5 GiB DMA-BUF)
 * AND HONOR MagicOS (2.0 GiB DMA-BUF cap + no elastic resize churn). */
void q4_dmabuf_detect_oem_policy_ex(const char             *brand,
                                    const char             *manufacturer,
                                    const char             *hyperos_ver,
                                    const char             *miui_ver,
                                    const char             *magicos_ver,
                                    uint64_t                default_cap_bytes,
                                    uint64_t                override_cap_bytes,
                                    q4_dmabuf_oem_policy_t *out_policy);

/* Mobiinfer #351/#465: Android 17 libcdsprpc.so Scudo abort guard.
 * Returns true iff attempt_idx (0-based consecutive failure count) is strictly < 2
 * so callers fall back cleanly to ARM64 CPU BEFORE the 3rd retry! */
bool q4_cdsp_scudo_allow_retry(uint32_t consecutive_failures);

/* IRIDIS 60% MemTotal LMK cutoff helpers. */
uint64_t q4_lmk_60pct_budget_bytes(double mem_total_mb);
bool     q4_lmk_exceeds_60pct(uint64_t requested_bytes, double mem_total_mb);

/* Create / destroy an independent arbiter instance (thread-safe). */
q4_dmabuf_arbiter_t *q4_dmabuf_arbiter_create(const q4_dmabuf_oem_policy_t *policy);
void                 q4_dmabuf_arbiter_destroy(q4_dmabuf_arbiter_t *arb);

/* Process-global default arbiter singleton (lazy pthread_once init). */
q4_dmabuf_arbiter_t *q4_dmabuf_arbiter_global(void);

/* Update effective policy (e.g. once Android OEM props are read at JNI init). */
int q4_dmabuf_arbiter_set_policy(q4_dmabuf_arbiter_t          *arb,
                                 const q4_dmabuf_oem_policy_t *policy);

/* Atomically attempt to reserve `bytes` of DMA-BUF for `slot`.
 * Checks `total_reserved + g_quarantined_dmabuf_bytes + bytes <= cap_bytes`.
 * Returns Q4_CDSP_GUARD_OK on admission or Q4_CDSP_GUARD_ERR_CAP_EXCEEDED
 * without mutating state; fills optional `out_snap`. */
int q4_dmabuf_arbiter_try_reserve(q4_dmabuf_arbiter_t          *arb,
                                  q4_dmabuf_engine_slot_t       slot,
                                  uint64_t                      bytes,
                                  q4_dmabuf_arbiter_snapshot_t *out_snap);

/* Release `bytes` previously reserved by `slot` (saturates at 0). */
int q4_dmabuf_arbiter_release(q4_dmabuf_arbiter_t          *arb,
                              q4_dmabuf_engine_slot_t       slot,
                              uint64_t                      bytes,
                              q4_dmabuf_arbiter_snapshot_t *out_snap);

/* Query current multi-engine DMA-BUF accounting snapshot. */
int q4_dmabuf_arbiter_snapshot(q4_dmabuf_arbiter_t          *arb,
                               q4_dmabuf_arbiter_snapshot_t *out_snap);

/* Plan how many bytes of idle elastic MoE growth should be reclaimed BEFORE
 * restoring a KV/GDN prefix snapshot of size `snapshot_bytes`, while preserving
 * `layer_floor_bytes` of resident experts.
 * Returns Q4_CDSP_GUARD_OK when `snapshot_bytes` fits after shrinking by
 * `*out_shrink_bytes`, or Q4_CDSP_GUARD_ERR_CAP_EXCEEDED if even maximum legal
 * shrink (`idle_moe_growth_bytes` capped above `layer_floor_bytes`) is not enough. */
int q4_dmabuf_arbiter_plan_pre_snapshot_reclaim(q4_dmabuf_arbiter_t *arb,
                                                uint64_t             snapshot_bytes,
                                                uint64_t             current_moe_bytes,
                                                uint64_t             idle_moe_growth_bytes,
                                                uint64_t             layer_floor_bytes,
                                                uint64_t            *out_shrink_bytes);

/* Determine whether background idle duration or thermal severity warrants
 * graceful CDSP/DMA-BUF teardown to avoid Android LMKD / thermal faults. */
bool q4_dmabuf_should_teardown_idle(uint64_t                idle_ms,
                                    uint64_t                idle_threshold_ms,
                                    q4_cdsp_thermal_level_t thermal_level,
                                    bool                    app_backgrounded,
                                    bool                    task_swiped_away);

/* =========================================================================
 * 3. Persistent CDSP Startup-Probe Crash-Loop Sentinel
 * ========================================================================= */

typedef enum q4_cdsp_probe_action_e {
    Q4_CDSP_PROBE_ALLOW              = 0, /* Safe to open libcdsprpc.so / CDSP      */
    Q4_CDSP_PROBE_FALLBACK_SAFE_MODE = 1  /* Crash-loop tripped: skip CDSP -> CPU/GPU */
} q4_cdsp_probe_action_t;

typedef struct q4_cdsp_sentinel_decision_s {
    q4_cdsp_probe_action_t action;
    uint32_t               prior_fail_count;
    uint32_t               new_fail_count;
    uint8_t                detected_prior_crash;     /* 1 if previous in_progress==1 */
    uint8_t                cleared_by_fingerprint;   /* 1 if OTA/app update reset it */
    uint8_t                cleared_by_cooldown;      /* 1 if cooldown window elapsed */
    uint8_t                recovered_from_corrupt;   /* 1 if sentinel file was bad   */
} q4_cdsp_sentinel_decision_t;

/* Call BEFORE touching `libcdsprpc.so` / FastRPC initialization.
 * Reads existing sentinel (if any), detects interrupted prior crashes
 * (`in_progress==1`), auto-resets on `build_fingerprint` change or cooldown
 * expiry, and either:
 *   - returns Q4_CDSP_PROBE_FALLBACK_SAFE_MODE (`in_progress=0` written), OR
 *   - atomically persists `in_progress=1` (`write` + `fsync` + `rename`) and
 *     returns Q4_CDSP_PROBE_ALLOW. */
int q4_cdsp_sentinel_begin_probe(const char                  *sentinel_path,
                                 const char                  *build_fingerprint,
                                 uint64_t                     now_ms,
                                 uint32_t                     max_crashes,
                                 uint64_t                     cooldown_ms,
                                 q4_cdsp_sentinel_decision_t *out_decision);

/* Call immediately after CDSP / FastRPC initializes cleanly (`fail_count=0`). */
int q4_cdsp_sentinel_end_probe_ok(const char *sentinel_path,
                                  const char *build_fingerprint,
                                  uint64_t    now_ms);

/* Call if CDSP initialization returned a clean error without crashing. */
int q4_cdsp_sentinel_end_probe_err(const char *sentinel_path,
                                   const char *build_fingerprint,
                                   uint64_t    now_ms);

/* Manual user reset ("Re-enable Hexagon NPU"): unlinks sentinel file if present. */
int q4_cdsp_sentinel_reset(const char *sentinel_path);

/* =========================================================================
 * 4. One-Shot Startup Safe-Fit Retry Policy (ollama#21038 Policy #2)
 * ========================================================================= */

typedef struct q4_safefit_retry_plan_s {
    uint32_t orig_ram_budget_mb;
    uint32_t orig_max_context;
    uint32_t orig_kv_resident_toks;
    uint32_t orig_engram_cache_mb;
    uint32_t retry_ram_budget_mb;
    uint32_t retry_max_context;
    uint32_t retry_kv_resident_toks;
    uint32_t retry_engram_cache_mb;
    uint64_t arbiter_cap_bytes;
    uint64_t quarantined_bytes;
    uint8_t  attempted;              /* 1 if safe-fit retry was executed */
    uint8_t  succeeded;              /* 1 if safe-fit retry succeeded    */
    uint8_t  drop_dma40;             /* 1 to fall back DMA40 -> hybrid   */
    uint8_t  drop_flashkv;           /* 1 to disable eager flashkv alloc */
    uint8_t  pad[4];
    char     reason[128];
} q4_safefit_retry_plan_t;

/* Classify whether an engine-open failure message indicates OEM DMA-BUF / OOM /
 * FastRPC VA exhaustion (retryable once under a leaner safe-fit profile) versus
 * a deterministic non-retryable error (corrupt file, bad CLI arg, unsupported SoC). */
bool q4_cdsp_open_err_is_safefit_retryable(const char *open_err);

/* Compute a strictly leaner one-shot startup safe-fit profile bounded by the
 * OEM DMA-BUF arbiter cap and live quarantined bytes.
 * Returns true iff at least one resource knob strictly shrank (guarantees
 * bounded one-shot termination; never loops). */
bool q4_cdsp_plan_safefit_retry(uint32_t                 cur_ram_budget_mb,
                                uint32_t                 cur_max_context,
                                uint32_t                 cur_kv_resident_toks,
                                uint32_t                 cur_engram_cache_mb,
                                double                   sys_mem_total_mb,
                                double                   sys_mem_avail_mb,
                                uint64_t                 arbiter_cap_bytes,
                                uint64_t                 quarantined_bytes,
                                bool                     is_hyperos_or_miui,
                                bool                     cur_tier2_is_dma40,
                                bool                     cur_flashkv_enable,
                                const char              *open_err_opt,
                                q4_safefit_retry_plan_t *out_plan);

/* Forward-declared live engine open wrapper (implemented in src/fastrpc_bridge.c):
 * Calls q4_engine_open_with_frspec_fallback(), and if startup fails on a
 * retryable OEM DMA-BUF / OOM error (and Q4_SAFEFIT_RETRY != "0"), drops ONCE
 * to the leaner safe-fit profile and retries with 0 FD/DMA-BUF leaks. */
struct q4_engine;
struct q4_engine_config;
struct q4_engine *q4_engine_open_with_safefit_retry(struct q4_engine_config *ecfg,
                                                    bool                    *out_frspec_dropped,
                                                    q4_safefit_retry_plan_t *out_plan_opt);

/* Retrieve live CDSP health-guard arbiter + quarantine telemetry from an engine. */
void q4_engine_get_cdsp_health_snapshot(const struct q4_engine       *eng,
                                        q4_dmabuf_arbiter_snapshot_t *out_arb_snap,
                                        q4_cdsp_quarantine_stats_t   *out_q_stats,
                                        uint64_t                     *out_engine_reserved_bytes);

#ifdef __cplusplus
}
#endif

#endif /* Q4_CDSP_HEALTH_GUARD_H */
