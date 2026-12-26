/*
 * adpf_hint.h - BS-A1 Android 16 ADPF (APerformanceHint) CPU+GPU session helper
 *
 * Uses runtime dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL) so neither q4-npu
 * nor libharmony_engine.so acquires any new DT_NEEDED entries. Compiles as a
 * clean thread-safe state-tracked no-op on non-Android hosts.
 *
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 */
#ifndef Q4_ADPF_HINT_H
#define Q4_ADPF_HINT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Maximum unique worker TIDs tracked in a single ADPF performance hint session. */
#define Q4_ADPF_MAX_TIDS 32u

typedef struct q4_adpf_hint q4_adpf_hint_t;

int32_t          q4_adpf_current_tid(void);
q4_adpf_hint_t  *q4_adpf_hint_create(bool has_gpu);
void             q4_adpf_hint_destroy(q4_adpf_hint_t *h);

/* Open/close the APerformanceHintSession anchored to the server/driver thread TID. */
void             q4_adpf_hint_attach_base_tid(q4_adpf_hint_t *h, int32_t tid);
void             q4_adpf_hint_close_session(q4_adpf_hint_t *h);

/* Multi-TID worker registration (e.g., expert_cache I/O pool + engram_ufs workers
 * alongside the main inference thread). Thread-safe, deduplicated, bounded by
 * Q4_ADPF_MAX_TIDS, and synced via Android APerformanceHint_createSession /
 * APerformanceHint_setThreads (fail-closed dlopen("libandroid.so") on non-Android
 * or older API levels).
 *
 * - q4_adpf_hint_register_tid: if tid <= 0, uses q4_adpf_current_tid(). Returns 0
 *   on success (including idempotent duplicate), -1 on NULL/invalid TID/full list.
 * - q4_adpf_hint_unregister_tid: if tid <= 0, uses q4_adpf_current_tid(). Returns 0
 *   if removed, -1 on NULL/invalid TID/not found.
 * - q4_adpf_hint_register_tids: atomically registers a batch of positive TIDs in a
 *   single session update (returns 0 on success, -1 with no state change if any TID
 *   is <= 0 or capacity would be exceeded). */
int              q4_adpf_hint_register_tid(q4_adpf_hint_t *h, int32_t tid);
int              q4_adpf_hint_unregister_tid(q4_adpf_hint_t *h, int32_t tid);
int              q4_adpf_hint_register_tids(q4_adpf_hint_t *h,
                                            const int32_t *tids,
                                            size_t count);
void             q4_adpf_hint_clear_tids(q4_adpf_hint_t *h);

/* Active request lifecycle: lifts uclamp_min via notifyWorkloadIncrease(cpu=true,
 * gpu=has_gpu) + initial overrun report, and restores setPreferPowerEfficiency(true)
 * on end_work / idle / Android thermal status >= 2 (MODERATE). */
void             q4_adpf_hint_begin_work(q4_adpf_hint_t *h, int32_t worker_tid);
void             q4_adpf_hint_report_work(q4_adpf_hint_t *h, int64_t work_ns);
void             q4_adpf_hint_end_work(q4_adpf_hint_t *h);
void             q4_adpf_hint_set_thermal(q4_adpf_hint_t *h, int android_thermal_status);

/* Inspection helpers (used by unit tests & telemetry). */
bool             q4_adpf_hint_is_power_eff(const q4_adpf_hint_t *h);
bool             q4_adpf_hint_is_in_work(const q4_adpf_hint_t *h);
int              q4_adpf_hint_thermal_level(const q4_adpf_hint_t *h);
bool             q4_adpf_hint_is_session_open(const q4_adpf_hint_t *h);
size_t           q4_adpf_hint_tid_count(const q4_adpf_hint_t *h);
size_t           q4_adpf_hint_get_tids(const q4_adpf_hint_t *h,
                                       int32_t *out_tids,
                                       size_t max_tids);
uint64_t         q4_adpf_hint_set_threads_calls(const q4_adpf_hint_t *h);

#ifdef __cplusplus
}
#endif

#endif /* Q4_ADPF_HINT_H */
