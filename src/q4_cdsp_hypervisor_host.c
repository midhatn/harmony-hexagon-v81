/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * src/q4_cdsp_hypervisor_host.c — Host-Side Single-PD CDSP Lease Coordinator
 *                                 & <= 20 ms Barge-In Preemption Engine
 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "q4_cdsp_hypervisor_host.h"
#define Q4_ST3_NPU_IMPL 1
#include "../src_audio/q4_st3_npu_abi.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#if defined(__ANDROID__) && defined(Q4_AUDIO_FASTRPC_DLOPEN) && defined(Q4_AUDIO_HAVE_DSP_STUB)
#include <dlfcn.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#if defined(__has_include)
#  if __has_include(<linux/dma-buf.h>)
#    include <linux/dma-buf.h>
#    define Q4_HYP_HAVE_DMABUF_IOCTL 1
#  endif
#  if __has_include(<sys/system_properties.h>)
#    include <sys/system_properties.h>
#    define Q4_HYP_HAVE_SYS_PROP 1
#  endif
#endif
#include "remote.h"
#include "rpcmem.h"
#include "q4_dsp.h"
#include <android/log.h>
#define Q4_HYP_AUD_LOGI(...) __android_log_print(ANDROID_LOG_INFO,  "HarmonyAudioNPU", __VA_ARGS__)
#define Q4_HYP_AUD_LOGW(...) __android_log_print(ANDROID_LOG_WARN,  "HarmonyAudioNPU", __VA_ARGS__)
#else
#define Q4_HYP_AUD_LOGI(...) ((void)0)
#define Q4_HYP_AUD_LOGW(...) ((void)0)
#endif

#if defined(__aarch64__) && defined(Q4_AUDIO_FASTRPC_DLOPEN) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(Q4_AUDIO_FASTRPC_DLOPEN) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

uint64_t q4_hyp_host_monotonic_us(void) {
    struct timespec ts;
    memset(&ts, 0, sizeof(ts));
#if defined(CLOCK_MONOTONIC)
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)(ts.tv_nsec / 1000L);
    }
#endif
    if (clock_gettime(CLOCK_REALTIME, &ts) == 0) {
        return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)(ts.tv_nsec / 1000L);
    }
    return 0ULL;
}

static inline uint64_t hc_now_us(const q4_hyp_host_coord_t *hc) {
    if (hc && hc->backend.now_us) {
        return hc->backend.now_us(hc->backend_ctx);
    }
    return q4_hyp_host_monotonic_us();
}

static void hc_compute_abs_timeout(const q4_hyp_host_coord_t *hc,
                                   uint32_t timeout_ms,
                                   struct timespec *out_ts) {
    memset(out_ts, 0, sizeof(*out_ts));
#if defined(CLOCK_MONOTONIC)
    const clockid_t clk = hc->cond_uses_monotonic ? CLOCK_MONOTONIC : CLOCK_REALTIME;
#else
    (void)hc;
    const clockid_t clk = CLOCK_REALTIME;
#endif
    (void)clock_gettime(clk, out_ts);
    const uint64_t add_ns = (uint64_t)timeout_ms * 1000000ULL;
    const uint64_t total_ns = (uint64_t)out_ts->tv_nsec + add_ns;
    out_ts->tv_sec  += (time_t)(total_ns / 1000000000ULL);
    out_ts->tv_nsec  = (long)(total_ns % 1000000000ULL);
}

static void hc_sync_shm_locked(q4_hyp_host_coord_t *hc) {
    if (!hc->shm_ctrl) return;
    q4_hyp_shm_ctrl_t *s = hc->shm_ctrl;
    s->magic                = Q4_HYP_ABI_MAGIC;
    s->version              = Q4_HYP_ABI_VERSION;
    s->preempt_req          = atomic_load_explicit(&hc->preempt_req, memory_order_relaxed);
    s->preempt_target_mod   = atomic_load_explicit(&hc->preempt_target_mod, memory_order_relaxed);
    s->preempt_seq          = atomic_load_explicit(&hc->preempt_seq, memory_order_relaxed);
    s->preempt_requester_id = atomic_load_explicit(&hc->preempt_requester_id, memory_order_relaxed);
    s->preempt_deadline_us  = atomic_load_explicit(&hc->preempt_deadline_us, memory_order_relaxed);
    s->idle_timeout_ms      = hc->idle_timeout_ms;

    s->active_mod           = (uint32_t)hc->active_mod;
    s->power_state          = (uint32_t)hc->power_state;
    s->active_owner_id      = hc->active_owner_id;
    s->active_ops           = hc->active_ops;
    s->lease_gen            = hc->lease_gen;
    s->preempt_ack_seq      = atomic_load_explicit(&hc->preempt_ack_seq, memory_order_relaxed);
    s->vtcm_bytes           = hc->vtcm_bytes;
    s->vtcm_tier_mb         = hc->vtcm_tier_mb;

    s->mod_switches         = hc->mod_switches;
    s->preempt_yields       = hc->preempt_yields;
    s->idle_entries         = hc->idle_entries;
    s->idle_wakeups         = hc->idle_wakeups;
    s->hmx_power_off_calls  = hc->hmx_power_off_calls;
    s->hvx_power_off_calls  = hc->hvx_power_off_calls;
    s->last_preempt_us      = hc->last_preempt_us;
    s->max_preempt_us       = hc->max_preempt_us;

    s->dcvs_votes           = hc->dcvs_votes;
    s->ceng_votes           = hc->ceng_votes;
    s->hvx_power_votes      = hc->hvx_power_votes;
    s->hmx_power_votes      = hc->hmx_power_votes;
}

static inline uint64_t hc_sat_add_u64(uint64_t a, uint64_t b) {
    return (UINT64_MAX - a < b) ? UINT64_MAX : (a + b);
}

static void hc_signal_preempt_locked(q4_hyp_host_coord_t *hc,
                                     q4_hyp_modality_t target_mod,
                                     uint32_t requester_id,
                                     uint64_t budget_us,
                                     uint64_t now_us) {
    if (budget_us == 0ULL || budget_us > Q4_HYP_DEFAULT_PREEMPT_BUDGET_US) {
        budget_us = Q4_HYP_DEFAULT_PREEMPT_BUDGET_US;
    }
    const uint64_t deadline = hc_sat_add_u64(now_us, budget_us);
    const uint32_t already_req = atomic_load_explicit(&hc->preempt_req, memory_order_relaxed);
    atomic_store_explicit(&hc->preempt_target_mod, (uint32_t)target_mod, memory_order_relaxed);
    atomic_store_explicit(&hc->preempt_requester_id, requester_id, memory_order_relaxed);
    if (!already_req) {
        atomic_store_explicit(&hc->preempt_requested_us, now_us, memory_order_relaxed);
    }
    atomic_store_explicit(&hc->preempt_deadline_us, deadline, memory_order_relaxed);
    atomic_fetch_add_explicit(&hc->preempt_seq, 1u, memory_order_acq_rel);
    atomic_store_explicit(&hc->preempt_req, 1u, memory_order_release);
    hc->preempt_requests++;
    hc_sync_shm_locked(hc);

    if (hc->backend.on_preempt_signal) {
        hc->backend.on_preempt_signal(hc->backend_ctx, target_mod, requester_id, deadline);
    }
}

/* Reconcile sticky preempt_req when an implicitly-preempting waiter departs (BUSY/TIMEOUT/err).
 * If another higher-priority waiter remains queued, retarget preemption to it; otherwise clear! */
static void hc_reconcile_preempt_on_depart_locked(q4_hyp_host_coord_t *hc,
                                                  uint32_t departing_owner_id) {
    if (!hc->preempt_from_waiter) return;
    if (atomic_load_explicit(&hc->preempt_req, memory_order_acquire) == 0u) {
        hc->preempt_from_waiter = false;
        return;
    }
    const uint32_t req_id = atomic_load_explicit(&hc->preempt_requester_id, memory_order_relaxed);
    if (req_id != departing_owner_id) return;

    uint32_t best_idx = Q4_HYP_HOST_MAX_WAITERS;
    for (uint32_t i = 0u; i < Q4_HYP_HOST_MAX_WAITERS; ++i) {
        if (!hc->waiters[i].in_use) continue;
        if (hc->active_ops > 0u && hc->waiters[i].priority <= hc->active_priority) continue;
        if (best_idx >= Q4_HYP_HOST_MAX_WAITERS ||
            hc->waiters[i].priority > hc->waiters[best_idx].priority ||
            (hc->waiters[i].priority == hc->waiters[best_idx].priority &&
             hc->waiters[i].enqueue_seq < hc->waiters[best_idx].enqueue_seq)) {
            best_idx = i;
        }
    }
    if (best_idx < Q4_HYP_HOST_MAX_WAITERS) {
        atomic_store_explicit(&hc->preempt_target_mod, (uint32_t)hc->waiters[best_idx].modality, memory_order_relaxed);
        atomic_store_explicit(&hc->preempt_requester_id, hc->waiters[best_idx].owner_id, memory_order_relaxed);
    } else {
        atomic_store_explicit(&hc->preempt_req, 0u, memory_order_release);
        hc->preempt_from_waiter = false;
    }
    hc_sync_shm_locked(hc);
}

static bool hc_waiter_is_best_locked(const q4_hyp_host_coord_t *hc, uint32_t my_idx) {
    const q4_hyp_host_waiter_t *me = &hc->waiters[my_idx];
    for (uint32_t i = 0u; i < Q4_HYP_HOST_MAX_WAITERS; ++i) {
        if (i == my_idx || !hc->waiters[i].in_use) continue;
        if (hc->waiters[i].priority > me->priority) return false;
        if (hc->waiters[i].priority == me->priority &&
            hc->waiters[i].enqueue_seq < me->enqueue_seq) {
            return false;
        }
    }
    return true;
}

static int hc_apply_idle_min_locked(q4_hyp_host_coord_t *hc, uint64_t now_us) {
    if (hc->active_ops > 0u) return Q4_HYP_ERR_BUSY;
    if (hc->power_state == Q4_HYP_PWR_IDLE_MIN) return Q4_HYP_OK;

    /* #2095 SAFE: ONLY DCVS/CENG MIN step-down; NEVER HMX/HVX power-off! */
    if (hc->backend.on_set_power_idle_min) {
        int rc = hc->backend.on_set_power_idle_min(hc->backend_ctx);
        if (rc != Q4_HYP_OK) return rc;
    }
    hc->dcvs_votes       = 0u;
    hc->ceng_votes       = 0u;
    hc->power_state      = Q4_HYP_PWR_IDLE_MIN;
    hc->idle_entries++;
    if (now_us > hc->last_activity_us) hc->last_activity_us = now_us;
    hc_sync_shm_locked(hc);
    return Q4_HYP_OK;
}

int q4_hyp_host_init(q4_hyp_host_coord_t *hc,
                     uintptr_t vtcm_base,
                     uint32_t vtcm_bytes,
                     const q4_hyp_host_backend_t *backend_opt,
                     void *backend_ctx,
                     q4_hyp_shm_ctrl_t *shm_ctrl_opt,
                     uint32_t idle_timeout_ms) {
    if (!hc) return Q4_HYP_ERR_ARG;
    if (vtcm_base == 0u || (vtcm_base & (Q4_HYP_ALIGN_HMX_CROUTON - 1u)) != 0u) {
        return Q4_HYP_ERR_ALIGN;
    }
    if (vtcm_bytes < Q4_HYP_VTCM_MIN_BYTES) {
        return Q4_HYP_ERR_VTCM;
    }
    if (vtcm_base + (uintptr_t)vtcm_bytes < vtcm_base) {
        return Q4_HYP_ERR_VTCM;
    }

    memset(hc, 0, sizeof(*hc));
    if (pthread_mutex_init(&hc->mu, NULL) != 0) {
        return Q4_HYP_ERR_STATE;
    }

    pthread_condattr_t cattr;
    if (pthread_condattr_init(&cattr) != 0) {
        (void)pthread_mutex_destroy(&hc->mu);
        return Q4_HYP_ERR_STATE;
    }
#if defined(CLOCK_MONOTONIC)
    if (pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC) == 0) {
        hc->cond_uses_monotonic = true;
    }
#endif
    if (pthread_cond_init(&hc->cv, &cattr) != 0) {
        (void)pthread_condattr_destroy(&cattr);
        (void)pthread_mutex_destroy(&hc->mu);
        return Q4_HYP_ERR_STATE;
    }
    (void)pthread_condattr_destroy(&cattr);

    atomic_init(&hc->preempt_req, 0u);
    atomic_init(&hc->preempt_target_mod, (uint32_t)Q4_HYP_MOD_IDLE);
    atomic_init(&hc->preempt_seq, 0u);
    atomic_init(&hc->preempt_ack_seq, 0u);
    atomic_init(&hc->preempt_requester_id, 0u);
    atomic_init(&hc->preempt_requested_us, 0ULL);
    atomic_init(&hc->preempt_deadline_us, 0ULL);
    atomic_init(&hc->ext_abort_flag_addr, (uintptr_t)0u);
    atomic_init(&hc->local_abort_flag, 0u);
    atomic_init(&hc->barge_in_aborts, 0ULL);

    hc->vtcm_base    = vtcm_base;
    hc->vtcm_bytes   = vtcm_bytes;
    hc->vtcm_tier_mb = q4_hyp_vtcm_tier_mb(vtcm_bytes);
    if (backend_opt) hc->backend = *backend_opt;
    hc->backend_ctx  = backend_ctx;
    hc->shm_ctrl     = shm_ctrl_opt;

    if (idle_timeout_ms > Q4_HYP_MAX_IDLE_TIMEOUT_MS) {
        idle_timeout_ms = Q4_HYP_MAX_IDLE_TIMEOUT_MS;
    }
    hc->idle_timeout_ms  = idle_timeout_ms;
    hc->idle_timeout_us  = (uint64_t)idle_timeout_ms * 1000ULL;
    hc->last_activity_us = hc_now_us(hc);
    hc->active_mod       = Q4_HYP_MOD_IDLE;
    hc->power_state      = Q4_HYP_PWR_TURBO;
    hc->dcvs_votes       = 1u;
    hc->ceng_votes       = 1u;
    hc->hvx_power_votes  = 1u;
    hc->hmx_power_votes  = 1u;
    hc->initialized      = true;

    hc_sync_shm_locked(hc);
    return Q4_HYP_OK;
}

int q4_hyp_host_destroy(q4_hyp_host_coord_t *hc) {
    if (!hc) return Q4_HYP_ERR_ARG;

    (void)pthread_mutex_lock(&hc->mu);
    if (!hc->initialized) {
        (void)pthread_mutex_unlock(&hc->mu);
        return Q4_HYP_ERR_STATE;
    }
    if (hc->active_ops > 0u) {
        (void)pthread_mutex_unlock(&hc->mu);
        return Q4_HYP_ERR_BUSY;
    }
    for (uint32_t i = 0u; i < Q4_HYP_HOST_MAX_WAITERS; ++i) {
        if (hc->waiters[i].in_use) {
            (void)pthread_mutex_unlock(&hc->mu);
            return Q4_HYP_ERR_BUSY;
        }
    }

    hc->shutting_down = true;
    (void)pthread_cond_broadcast(&hc->cv);

    /* Ensure zero leaked votes on final shutdown */
    hc->dcvs_votes      = 0u;
    hc->ceng_votes      = 0u;
    hc->hvx_power_votes = 0u;
    hc->hmx_power_votes = 0u;
    hc->active_mod      = Q4_HYP_MOD_IDLE;
    hc->power_state     = Q4_HYP_PWR_SHUTDOWN;
    hc->initialized         = false;
    hc->preempt_from_waiter = false;
    atomic_store_explicit(&hc->preempt_req, 0u, memory_order_release);
    hc_sync_shm_locked(hc);

    (void)pthread_mutex_unlock(&hc->mu);
    (void)pthread_cond_destroy(&hc->cv);
    (void)pthread_mutex_destroy(&hc->mu);
    return Q4_HYP_OK;
}

int q4_hyp_host_acquire_lease(q4_hyp_host_coord_t *hc,
                              q4_hyp_modality_t mod,
                              uint32_t owner_id,
                              uint32_t priority,
                              uint32_t timeout_ms,
                              q4_hyp_lease_t *out_lease) {
    if (!hc || !out_lease || owner_id == 0u || !q4_hyp_modality_is_compute(mod)) {
        return Q4_HYP_ERR_ARG;
    }
    memset(out_lease, 0, sizeof(*out_lease));

    if (priority == 0u) {
        priority = (uint32_t)q4_hyp_default_priority(mod);
    }

    (void)pthread_mutex_lock(&hc->mu);
    if (!hc->initialized || hc->shutting_down) {
        (void)pthread_mutex_unlock(&hc->mu);
        return Q4_HYP_ERR_STATE;
    }

    /* Register waiter slot for strict priority ordering + FIFO tie-breaking */
    uint32_t wslot = Q4_HYP_HOST_MAX_WAITERS;
    for (uint32_t i = 0u; i < Q4_HYP_HOST_MAX_WAITERS; ++i) {
        if (!hc->waiters[i].in_use) {
            wslot = i;
            break;
        }
    }
    if (wslot >= Q4_HYP_HOST_MAX_WAITERS) {
        (void)pthread_mutex_unlock(&hc->mu);
        return Q4_HYP_ERR_OOM;
    }

    hc->waiters[wslot].in_use      = 1u;
    hc->waiters[wslot].priority    = priority;
    hc->waiters[wslot].owner_id    = owner_id;
    hc->waiters[wslot].modality    = mod;
    hc->waiters[wslot].enqueue_seq = ++hc->next_enqueue_seq;

    struct timespec abs_ts;
    if (timeout_ms > 0u) {
        hc_compute_abs_timeout(hc, timeout_ms, &abs_ts);
    }

    bool triggered_preempt = false;
    while (hc->initialized && !hc->shutting_down) {
        if (hc->active_ops == 0u && hc_waiter_is_best_locked(hc, wslot)) {
            break;
        }

        if (timeout_ms == 0u) {
            hc->waiters[wslot].in_use = 0u;
            hc_reconcile_preempt_on_depart_locked(hc, owner_id);
            if (hc->active_ops == 0u) {
                (void)pthread_cond_broadcast(&hc->cv);
            }
            (void)pthread_mutex_unlock(&hc->mu);
            return Q4_HYP_ERR_BUSY;
        }

        /* Higher-priority modality (e.g. Voice barge-in) signals <= 20 ms cooperative yield,
         * gated to the highest-priority queued waiter so lower-priority waiters never clobber
         * a pending higher-priority barge-in target or cause immediate self-preemption. */
        if (hc->active_ops > 0u && priority > hc->active_priority &&
            hc_waiter_is_best_locked(hc, wslot) && !triggered_preempt) {
            const uint64_t now_us = hc_now_us(hc);
            hc_signal_preempt_locked(hc, mod, owner_id, Q4_HYP_DEFAULT_PREEMPT_BUDGET_US, now_us);
            hc->preempt_from_waiter = true;
            triggered_preempt = true;
        }

        int wrc = pthread_cond_timedwait(&hc->cv, &hc->mu, &abs_ts);
        if (wrc == ETIMEDOUT) {
            if (hc->active_ops == 0u && hc_waiter_is_best_locked(hc, wslot)) {
                break;
            }
            hc->waiters[wslot].in_use = 0u;
            hc_reconcile_preempt_on_depart_locked(hc, owner_id);
            if (hc->active_ops == 0u) {
                (void)pthread_cond_broadcast(&hc->cv);
            }
            (void)pthread_mutex_unlock(&hc->mu);
            return Q4_HYP_ERR_TIMEOUT;
        }
    }

    hc->waiters[wslot].in_use = 0u;
    if (!hc->initialized || hc->shutting_down) {
        hc_reconcile_preempt_on_depart_locked(hc, owner_id);
        (void)pthread_mutex_unlock(&hc->mu);
        return Q4_HYP_ERR_STATE;
    }

    const uint64_t t0 = hc_now_us(hc);

    /* Wake DCVS/CENG if currently in #2095-safe IDLE_MIN */
    if (hc->power_state == Q4_HYP_PWR_IDLE_MIN) {
        if (hc->backend.on_set_power_turbo) {
            int prc = hc->backend.on_set_power_turbo(hc->backend_ctx);
            if (prc != Q4_HYP_OK) {
                hc_reconcile_preempt_on_depart_locked(hc, owner_id);
                hc_sync_shm_locked(hc);
                (void)pthread_cond_broadcast(&hc->cv);
                (void)pthread_mutex_unlock(&hc->mu);
                return prc;
            }
        }
        hc->dcvs_votes  = 1u;
        hc->ceng_votes  = 1u;
        hc->power_state = Q4_HYP_PWR_TURBO;
        hc->idle_wakeups++;
    }

    const q4_hyp_modality_t prev_mod = hc->active_mod;
    const uint32_t next_gen = hc->lease_gen + 1u;
    if (hc->backend.on_switch_modality) {
        int brc = hc->backend.on_switch_modality(hc->backend_ctx, prev_mod, mod, owner_id, next_gen);
        if (brc != Q4_HYP_OK) {
            hc_reconcile_preempt_on_depart_locked(hc, owner_id);
            hc_sync_shm_locked(hc);
            (void)pthread_cond_broadcast(&hc->cv);
            (void)pthread_mutex_unlock(&hc->mu);
            return brc;
        }
    }

    const uint64_t t1 = hc_now_us(hc);
    if (prev_mod != mod) {
        hc->mod_switches++;
        const uint64_t sw_us = (t1 >= t0) ? (t1 - t0) : 0ULL;
        hc->last_switch_us = sw_us;
        if (sw_us > hc->max_switch_us) hc->max_switch_us = sw_us;
    }

    hc->active_mod       = mod;
    hc->active_owner_id  = owner_id;
    hc->active_priority  = priority;
    hc->active_ops       = 1u;
    hc->lease_gen        = next_gen;
    hc->lease_acquires++;
    hc->last_activity_us = t1;

    /* Complete preemption telemetry if this acquire satisfies an active preemption */
    if (atomic_load_explicit(&hc->preempt_req, memory_order_acquire) != 0u &&
        atomic_load_explicit(&hc->preempt_target_mod, memory_order_relaxed) == (uint32_t)mod) {
        const uint32_t req_id = atomic_load_explicit(&hc->preempt_requester_id, memory_order_relaxed);
        if (req_id == 0u || req_id == owner_id) {
            const uint64_t req_us = atomic_load_explicit(&hc->preempt_requested_us, memory_order_relaxed);
            const uint64_t lat_us = (t1 >= req_us && req_us > 0ULL) ? (t1 - req_us) : 0ULL;
            hc->last_preempt_us = lat_us;
            if (lat_us > hc->max_preempt_us) hc->max_preempt_us = lat_us;
            if (lat_us <= Q4_HYP_DEFAULT_PREEMPT_BUDGET_US) {
                hc->barge_in_within_20ms++;
            } else {
                hc->barge_in_over_20ms++;
            }
            const uint32_t seq = atomic_load_explicit(&hc->preempt_seq, memory_order_relaxed);
            atomic_store_explicit(&hc->preempt_ack_seq, seq, memory_order_relaxed);
            atomic_store_explicit(&hc->preempt_req, 0u, memory_order_release);
            hc->preempt_from_waiter = false;
        }
    }

    out_lease->modality    = mod;
    out_lease->owner_id    = owner_id;
    out_lease->priority    = priority;
    out_lease->lease_gen   = next_gen;
    out_lease->acquired_us = t1;
    out_lease->vtcm_base   = hc->vtcm_base;
    out_lease->vtcm_bytes  = hc->vtcm_bytes;
    out_lease->active      = 1u;

    hc_sync_shm_locked(hc);
    (void)pthread_mutex_unlock(&hc->mu);
    return Q4_HYP_OK;
}

int q4_hyp_host_release_lease(q4_hyp_host_coord_t *hc,
                              q4_hyp_lease_t *lease) {
    if (!hc || !lease) return Q4_HYP_ERR_ARG;

    (void)pthread_mutex_lock(&hc->mu);
    if (!hc->initialized) {
        (void)pthread_mutex_unlock(&hc->mu);
        return Q4_HYP_ERR_STATE;
    }
    if (!lease->active ||
        hc->active_ops == 0u ||
        hc->active_mod != lease->modality ||
        hc->active_owner_id != lease->owner_id ||
        hc->lease_gen != lease->lease_gen) {
        (void)pthread_mutex_unlock(&hc->mu);
        return Q4_HYP_ERR_STALE_LEASE;
    }

    if (hc->backend.on_release_modality) {
        (void)hc->backend.on_release_modality(hc->backend_ctx,
                                              lease->modality,
                                              lease->owner_id,
                                              lease->lease_gen);
    }

    hc->active_ops       = 0u;
    hc->active_owner_id  = 0u;
    hc->active_priority  = 0u;
    hc->last_activity_us = hc_now_us(hc);

    if (atomic_load_explicit(&hc->preempt_req, memory_order_acquire) != 0u) {
        hc->preempt_yields++;
    }

    lease->active = 0u;
    hc_sync_shm_locked(hc);
    (void)pthread_cond_broadcast(&hc->cv);
    (void)pthread_mutex_unlock(&hc->mu);
    return Q4_HYP_OK;
}

int q4_hyp_host_trigger_barge_in(q4_hyp_host_coord_t *hc,
                                 q4_hyp_modality_t target_mod,
                                 uint32_t requester_id,
                                 uint64_t budget_us) {
    if (!hc || requester_id == 0u || !q4_hyp_modality_is_compute(target_mod)) {
        return Q4_HYP_ERR_ARG;
    }

    (void)pthread_mutex_lock(&hc->mu);
    if (!hc->initialized || hc->shutting_down) {
        (void)pthread_mutex_unlock(&hc->mu);
        return Q4_HYP_ERR_STATE;
    }
    const uint64_t now_us = hc_now_us(hc);
    hc->preempt_from_waiter = false;
    hc_signal_preempt_locked(hc, target_mod, requester_id, budget_us, now_us);
    (void)pthread_mutex_unlock(&hc->mu);
    return Q4_HYP_OK;
}

void q4_hyp_host_clear_preempt(q4_hyp_host_coord_t *hc) {
    if (!hc) return;
    (void)pthread_mutex_lock(&hc->mu);
    if (hc->initialized) {
        hc->preempt_from_waiter = false;
        atomic_store_explicit(&hc->preempt_req, 0u, memory_order_release);
        hc_sync_shm_locked(hc);
    }
    (void)pthread_mutex_unlock(&hc->mu);
}

bool q4_hyp_host_poll_preempt(const q4_hyp_host_coord_t *hc,
                              const q4_hyp_lease_t *lease) {
    if (!hc || !lease || !lease->active) return false;
    if (atomic_load_explicit(&hc->preempt_req, memory_order_acquire) == 0u) {
        return false;
    }
    const uint32_t target = atomic_load_explicit(&hc->preempt_target_mod, memory_order_relaxed);
    if (target == (uint32_t)lease->modality) {
        const uint32_t req_id = atomic_load_explicit(&hc->preempt_requester_id, memory_order_relaxed);
        return (req_id != lease->owner_id);
    }
    return true;
}

int q4_hyp_host_force_idle_power(q4_hyp_host_coord_t *hc) {
    if (!hc) return Q4_HYP_ERR_ARG;
    (void)pthread_mutex_lock(&hc->mu);
    if (!hc->initialized) {
        (void)pthread_mutex_unlock(&hc->mu);
        return Q4_HYP_ERR_STATE;
    }
    int rc = hc_apply_idle_min_locked(hc, hc_now_us(hc));
    (void)pthread_mutex_unlock(&hc->mu);
    return rc;
}

int q4_hyp_host_check_idle(q4_hyp_host_coord_t *hc) {
    if (!hc) return Q4_HYP_ERR_ARG;
    (void)pthread_mutex_lock(&hc->mu);
    if (!hc->initialized) {
        (void)pthread_mutex_unlock(&hc->mu);
        return Q4_HYP_ERR_STATE;
    }
    int rc = Q4_HYP_OK;
    const uint64_t now_us = hc_now_us(hc);
    if (hc->power_state == Q4_HYP_PWR_TURBO &&
        hc->active_ops == 0u &&
        hc->idle_timeout_us > 0ULL &&
        now_us >= hc->last_activity_us &&
        (now_us - hc->last_activity_us) >= hc->idle_timeout_us) {
        rc = hc_apply_idle_min_locked(hc, now_us);
    }
    (void)pthread_mutex_unlock(&hc->mu);
    return rc;
}

int q4_hyp_host_get_stats(q4_hyp_host_coord_t *hc,
                          q4_hyp_host_stats_t *out_stats) {
    if (!hc || !out_stats) return Q4_HYP_ERR_ARG;
    memset(out_stats, 0, sizeof(*out_stats));

    (void)pthread_mutex_lock(&hc->mu);
    out_stats->active_mod           = hc->active_mod;
    out_stats->power_state          = hc->power_state;
    out_stats->active_owner_id      = hc->active_owner_id;
    out_stats->active_priority      = hc->active_priority;
    out_stats->lease_gen            = hc->lease_gen;
    out_stats->vtcm_bytes           = hc->vtcm_bytes;
    out_stats->vtcm_tier_mb         = hc->vtcm_tier_mb;
    out_stats->mod_switches         = hc->mod_switches;
    out_stats->lease_acquires       = hc->lease_acquires;
    out_stats->preempt_requests     = hc->preempt_requests;
    out_stats->preempt_yields       = hc->preempt_yields;
    out_stats->barge_in_within_20ms = hc->barge_in_within_20ms;
    out_stats->barge_in_over_20ms   = hc->barge_in_over_20ms;
    out_stats->idle_entries         = hc->idle_entries;
    out_stats->idle_wakeups         = hc->idle_wakeups;
    out_stats->hmx_power_off_calls  = hc->hmx_power_off_calls;
    out_stats->hvx_power_off_calls  = hc->hvx_power_off_calls;
    out_stats->dcvs_votes           = hc->dcvs_votes;
    out_stats->ceng_votes           = hc->ceng_votes;
    out_stats->hvx_power_votes      = hc->hvx_power_votes;
    out_stats->hmx_power_votes      = hc->hmx_power_votes;
    out_stats->last_switch_us       = hc->last_switch_us;
    out_stats->max_switch_us        = hc->max_switch_us;
    out_stats->last_preempt_us      = hc->last_preempt_us;
    out_stats->max_preempt_us       = hc->max_preempt_us;
    out_stats->barge_in_aborts      = atomic_load_explicit(&hc->barge_in_aborts, memory_order_relaxed);
    (void)pthread_mutex_unlock(&hc->mu);
    return Q4_HYP_OK;
}

void q4_hyp_host_bind_abort_flag(q4_hyp_host_coord_t *hc, const uint32_t *ext_abort_flag_opt) {
    if (!hc) return;
    atomic_store_explicit(&hc->ext_abort_flag_addr, (uintptr_t)ext_abort_flag_opt, memory_order_release);
}

void q4_hyp_host_trigger_abort(q4_hyp_host_coord_t *hc) {
    if (!hc) return;
    atomic_store_explicit(&hc->local_abort_flag, 1u, memory_order_release);
    atomic_fetch_add_explicit(&hc->barge_in_aborts, 1ULL, memory_order_relaxed);
}

void q4_hyp_host_clear_abort(q4_hyp_host_coord_t *hc) {
    if (!hc) return;
    atomic_store_explicit(&hc->local_abort_flag, 0u, memory_order_release);
}

bool q4_hyp_host_is_aborted(const q4_hyp_host_coord_t *hc) {
    if (!hc) return false;
    if (atomic_load_explicit(&hc->local_abort_flag, memory_order_acquire) != 0u) {
        return true;
    }
    const uintptr_t va = atomic_load_explicit(&hc->ext_abort_flag_addr, memory_order_acquire);
    if (va != (uintptr_t)0u) {
        const uint32_t *flag = (const uint32_t *)va;
        if (__atomic_load_n(flag, __ATOMIC_ACQUIRE) != 0u) {
            return true;
        }
    }
    return false;
}

/* =========================================================================
 * v4.1 Track 5C-Audio: Injectable Host Audio HMX Transport Bridge
 * ========================================================================= */

#define Q4_HYP_BRIDGE_OK           0
#define Q4_HYP_BRIDGE_UNAVAIL     -1
#define Q4_HYP_BRIDGE_UNSUPPORTED -3
#define Q4_HYP_BRIDGE_PREEMPTED  -14
#define Q4_HYP_BRIDGE_ABORTED    -15

static q4_hyp_modality_t hc_audio_domain_to_mod(uint32_t domain) {
    if (domain == (uint32_t)Q4_HYP_MOD_AUDIO_TTS) return Q4_HYP_MOD_AUDIO_TTS;
    return Q4_HYP_MOD_AUDIO_ASR;
}

int q4_hyp_host_audio_bridge_init(q4_hyp_host_audio_bridge_t *br,
                                  q4_hyp_host_coord_t *coord,
                                  q4_hyp_host_submit_cmd_fn_t submit_cmd,
                                  void *transport_ctx,
                                  uint32_t owner_id_base,
                                  uint32_t acquire_timeout_ms) {
    if (!br || !coord || !submit_cmd) return Q4_HYP_ERR_ARG;
    memset(br, 0, sizeof(*br));
    br->coord              = coord;
    br->submit_cmd         = submit_cmd;
    br->transport_ctx      = transport_ctx;
    br->owner_id_base      = (owner_id_base != 0u) ? owner_id_base : 0x564F4900u; /* "VOI\0" */
    br->acquire_timeout_ms = acquire_timeout_ms;
    br->default_flags      = Q4_AUD_HMX_FLAG_AUTO_LEASE;
    atomic_init(&br->enabled, 1u);
    atomic_init(&br->cmd_seq, 1ULL);
    __atomic_store_n(&br->dsp_abort_flag, 0u, __ATOMIC_RELEASE);
    atomic_init(&br->ops_submitted, 0ULL);
    atomic_init(&br->ops_ok, 0ULL);
    atomic_init(&br->ops_preempted, 0ULL);
    atomic_init(&br->ops_aborted, 0ULL);
    atomic_init(&br->ops_fallback, 0ULL);
    atomic_init(&br->total_dsp_pcycles, 0ULL);
    return Q4_HYP_OK;
}

void q4_hyp_host_audio_bridge_set_enabled(q4_hyp_host_audio_bridge_t *br, bool enabled) {
    if (!br) return;
    atomic_store_explicit(&br->enabled, enabled ? 1u : 0u, memory_order_release);
}

void q4_hyp_host_audio_bridge_get_stats(const q4_hyp_host_audio_bridge_t *br,
                                        q4_hyp_host_audio_bridge_stats_t *out_stats) {
    if (!out_stats) return;
    memset(out_stats, 0, sizeof(*out_stats));
    if (!br) return;
    out_stats->ops_submitted     = atomic_load_explicit(&br->ops_submitted, memory_order_relaxed);
    out_stats->ops_ok            = atomic_load_explicit(&br->ops_ok, memory_order_relaxed);
    out_stats->ops_preempted     = atomic_load_explicit(&br->ops_preempted, memory_order_relaxed);
    out_stats->ops_aborted       = atomic_load_explicit(&br->ops_aborted, memory_order_relaxed);
    out_stats->ops_fallback      = atomic_load_explicit(&br->ops_fallback, memory_order_relaxed);
    out_stats->total_dsp_pcycles = atomic_load_explicit(&br->total_dsp_pcycles, memory_order_relaxed);
}

void q4_hyp_host_audio_bridge_signal_barge_in(void *ctx) {
    q4_hyp_host_audio_bridge_t *br = (q4_hyp_host_audio_bridge_t *)ctx;
    if (!br) return;
    /* Scope audio barge-in strictly to the TTS abort flag so ASR & Smart Turn v3.2
     * stay live on Hexagon NPU while capturing the user's interrupting speech. */
    __atomic_store_n(&br->dsp_abort_flag, 1u, __ATOMIC_RELEASE);
    if (br->on_barge_in_cb) {
        br->on_barge_in_cb(br->transport_ctx, 1u);
    }
}

void q4_hyp_host_audio_bridge_clear_barge_in(void *ctx) {
    q4_hyp_host_audio_bridge_t *br = (q4_hyp_host_audio_bridge_t *)ctx;
    if (!br) return;
    __atomic_store_n(&br->dsp_abort_flag, 0u, __ATOMIC_RELEASE);
    if (br->on_barge_in_cb) {
        br->on_barge_in_cb(br->transport_ctx, 0u);
    }
}

static int hc_bridge_exec_desc(q4_hyp_host_audio_bridge_t *br,
                               uint32_t domain,
                               q4_audio_hmx_op_desc_t *desc,
                               const _Atomic bool *abort_opt) {
    if (!br || !br->coord || !br->submit_cmd || !desc) {
        return Q4_HYP_BRIDGE_UNAVAIL;
    }
    if (atomic_load_explicit(&br->enabled, memory_order_acquire) == 0u) {
        atomic_fetch_add_explicit(&br->ops_fallback, 1ULL, memory_order_relaxed);
        return Q4_HYP_BRIDGE_UNAVAIL;
    }
    const bool is_tts = (domain == (uint32_t)Q4_HYP_MOD_AUDIO_TTS);
    if ((abort_opt && atomic_load_explicit(abort_opt, memory_order_acquire)) ||
        (is_tts && __atomic_load_n(&br->dsp_abort_flag, __ATOMIC_ACQUIRE) != 0u) ||
        q4_hyp_host_is_aborted(br->coord)) {
        atomic_fetch_add_explicit(&br->ops_aborted, 1ULL, memory_order_relaxed);
        return Q4_HYP_BRIDGE_ABORTED;
    }

    const q4_hyp_modality_t mod = hc_audio_domain_to_mod(domain);
    const uint32_t owner_id     = br->owner_id_base | (domain & 0xFFu);
    const uint32_t prio         = (uint32_t)q4_hyp_default_priority(mod);

    q4_hyp_lease_t lease;
    memset(&lease, 0, sizeof(lease));
    const int lrc = q4_hyp_host_acquire_lease(br->coord, mod, owner_id, prio,
                                              br->acquire_timeout_ms, &lease);
    if (lrc != Q4_HYP_OK) {
        if (lrc == Q4_HYP_ERR_BUSY || lrc == Q4_HYP_ERR_TIMEOUT || lrc == Q4_HYP_ERR_PREEMPTED) {
            atomic_fetch_add_explicit(&br->ops_preempted, 1ULL, memory_order_relaxed);
            return Q4_HYP_BRIDGE_PREEMPTED;
        }
        atomic_fetch_add_explicit(&br->ops_fallback, 1ULL, memory_order_relaxed);
        return Q4_HYP_BRIDGE_UNAVAIL;
    }

    if (q4_hyp_host_poll_preempt(br->coord, &lease)) {
        (void)q4_hyp_host_release_lease(br->coord, &lease);
        atomic_fetch_add_explicit(&br->ops_preempted, 1ULL, memory_order_relaxed);
        return Q4_HYP_BRIDGE_PREEMPTED;
    }

    desc->magic            = Q4_AUD_HMX_DESC_MAGIC;
    desc->version          = Q4_AUD_HMX_DESC_VERSION;
    desc->flags           |= br->default_flags;
    desc->modality         = (uint32_t)mod;
    desc->priority         = prio;
    desc->deadline_us      = (uint32_t)Q4_HYP_DEFAULT_PREEMPT_BUDGET_US;
    desc->lease_token      = ((uint64_t)lease.lease_gen << 32) | (uint64_t)lease.owner_id;
    desc->abort_flag_vaddr = is_tts ? (uint64_t)(uintptr_t)&br->dsp_abort_flag : 0ULL;

    q4_cmd_t cmd;
    q4_cpl_t cpl;
    memset(&cmd, 0, sizeof(cmd));
    memset(&cpl, 0, sizeof(cpl));
    cmd.seq       = atomic_fetch_add_explicit(&br->cmd_seq, 1ULL, memory_order_relaxed);
    cmd.opcode    = Q4_OP_AUDIO_HMX_EXEC;
    cmd.aux_vaddr = (uint64_t)(uintptr_t)desc;

    atomic_fetch_add_explicit(&br->ops_submitted, 1ULL, memory_order_relaxed);
    const int trc = br->submit_cmd(br->transport_ctx, &cmd, &cpl);
    (void)q4_hyp_host_release_lease(br->coord, &lease);

    if (trc != 0 && trc != Q4_ERR_AUDIO_PREEMPTED && trc != Q4_ERR_AUDIO_ABORTED) {
        atomic_fetch_add_explicit(&br->ops_fallback, 1ULL, memory_order_relaxed);
        return Q4_HYP_BRIDGE_UNAVAIL;
    }
    atomic_fetch_add_explicit(&br->total_dsp_pcycles, cpl.out_val[0], memory_order_relaxed);

    const int32_t st = (cpl.status != Q4_OK) ? cpl.status : (int32_t)trc;
    if (st == Q4_OK) {
        atomic_fetch_add_explicit(&br->ops_ok, 1ULL, memory_order_relaxed);
        return Q4_HYP_BRIDGE_OK;
    }
    if (st == Q4_ERR_AUDIO_ABORTED) {
        atomic_fetch_add_explicit(&br->ops_aborted, 1ULL, memory_order_relaxed);
        return Q4_HYP_BRIDGE_ABORTED;
    }
    if (st == Q4_ERR_AUDIO_PREEMPTED) {
        atomic_fetch_add_explicit(&br->ops_preempted, 1ULL, memory_order_relaxed);
        return Q4_HYP_BRIDGE_PREEMPTED;
    }
    if ((st == Q4_ERR_BAD_OPCODE || st == Q4_ERR_INVALID_ARG) &&
        desc->op >= Q4_AUD_HMX_OP_GEMM_PRECROT) {
        atomic_fetch_add_explicit(&br->ops_fallback, 1ULL, memory_order_relaxed);
        return Q4_HYP_BRIDGE_UNSUPPORTED;
    }
    atomic_fetch_add_explicit(&br->ops_fallback, 1ULL, memory_order_relaxed);
    return Q4_HYP_BRIDGE_UNAVAIL;
}

int q4_hyp_host_audio_bridge_gemm(void *ctx,
                                  uint32_t domain,
                                  const uint8_t *w_data,
                                  uint32_t qtype,
                                  uint32_t M,
                                  uint32_t N,
                                  uint32_t K,
                                  const float *bias_opt,
                                  const float *X,
                                  float *Y,
                                  const _Atomic bool *abort_opt) {
    q4_hyp_host_audio_bridge_t *br = (q4_hyp_host_audio_bridge_t *)ctx;
    if (!w_data || !X || !Y || M == 0u || N == 0u || K == 0u) return Q4_HYP_BRIDGE_UNAVAIL;
    q4_audio_hmx_op_desc_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.op         = (M == 1u) ? Q4_AUD_HMX_OP_GEMV : Q4_AUD_HMX_OP_GEMM;
    desc.model_kind = domain;
    desc.qtype      = qtype;
    desc.m          = M;
    desc.n          = N;
    desc.k          = K;
    desc.a_vaddr    = (uint64_t)(uintptr_t)X;
    desc.b_vaddr    = (uint64_t)(uintptr_t)w_data;
    desc.c_vaddr    = (uint64_t)(uintptr_t)bias_opt;
    desc.out_vaddr  = (uint64_t)(uintptr_t)Y;
    return hc_bridge_exec_desc(br, domain, &desc, abort_opt);
}

int q4_hyp_host_audio_bridge_dwconv1d(void *ctx,
                                      uint32_t domain,
                                      const float *X,
                                      const float *W_kd,
                                      const float *bias_opt,
                                      uint32_t T,
                                      uint32_t D,
                                      uint32_t K_tap,
                                      uint32_t dilation,
                                      bool causal,
                                      bool edge_pad,
                                      float *Y,
                                      const _Atomic bool *abort_opt) {
    q4_hyp_host_audio_bridge_t *br = (q4_hyp_host_audio_bridge_t *)ctx;
    if (!X || !W_kd || !Y || T == 0u || D == 0u || K_tap == 0u) return Q4_HYP_BRIDGE_UNAVAIL;
    q4_audio_hmx_op_desc_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.op         = Q4_AUD_HMX_OP_DWCONV1D;
    desc.flags      = (causal ? Q4_AUD_HMX_FLAG_CAUSAL : 0u) |
                      (edge_pad ? Q4_AUD_HMX_FLAG_EDGE_PAD : 0u);
    desc.model_kind = domain;
    desc.m          = T;
    desc.n          = D;
    desc.k          = K_tap;
    desc.param0     = (dilation > 0u) ? dilation : 1u;
    desc.a_vaddr    = (uint64_t)(uintptr_t)X;
    desc.b_vaddr    = (uint64_t)(uintptr_t)W_kd;
    desc.c_vaddr    = (uint64_t)(uintptr_t)bias_opt;
    desc.out_vaddr  = (uint64_t)(uintptr_t)Y;
    return hc_bridge_exec_desc(br, domain, &desc, abort_opt);
}

int q4_hyp_host_audio_bridge_mhsa(void *ctx,
                                  uint32_t domain,
                                  const float *Q,
                                  const float *K,
                                  const float *V,
                                  uint32_t T,
                                  uint32_t n_heads,
                                  uint32_t head_dim,
                                  float scale,
                                  bool causal,
                                  const float *rope_cos_opt,
                                  const float *rope_sin_opt,
                                  float *O,
                                  const _Atomic bool *abort_opt) {
    q4_hyp_host_audio_bridge_t *br = (q4_hyp_host_audio_bridge_t *)ctx;
    if (!Q || !K || !V || !O || T == 0u || n_heads == 0u || head_dim == 0u) {
        return Q4_HYP_BRIDGE_UNAVAIL;
    }
    /* Note: if caller supplied separate non-contiguous RoPE cos/sin pointers, fall back cleanly. */
    if ((rope_cos_opt != NULL) != (rope_sin_opt != NULL)) {
        return Q4_HYP_BRIDGE_UNAVAIL;
    }
    q4_audio_hmx_op_desc_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.op         = Q4_AUD_HMX_OP_MHSA;
    desc.flags      = (causal ? Q4_AUD_HMX_FLAG_CAUSAL : 0u);
    desc.model_kind = domain;
    desc.m          = T;
    desc.n          = n_heads;
    desc.k          = head_dim;
    desc.fparam0    = scale;
    desc.a_vaddr    = (uint64_t)(uintptr_t)Q;
    desc.b_vaddr    = (uint64_t)(uintptr_t)K;
    desc.c_vaddr    = (uint64_t)(uintptr_t)V;
    desc.out_vaddr  = (uint64_t)(uintptr_t)O;
    if (rope_cos_opt && rope_sin_opt) {
        const size_t half_elems = (size_t)T * (size_t)(head_dim >> 1);
        if (rope_sin_opt != rope_cos_opt + half_elems) {
            return Q4_HYP_BRIDGE_UNAVAIL;
        }
        const uint64_t eva = (uint64_t)(uintptr_t)rope_cos_opt;
        desc.flags         |= Q4_AUD_HMX_FLAG_ROPE_NEOX;
        desc.extra_vaddr_lo = (uint32_t)(eva & 0xFFFFFFFFULL);
        desc.extra_vaddr_hi = (uint32_t)(eva >> 32);
    }
    return hc_bridge_exec_desc(br, domain, &desc, abort_opt);
}

int q4_hyp_host_audio_bridge_swiglu(void *ctx,
                                    uint32_t domain,
                                    const float *gate,
                                    const float *up,
                                    uint32_t n_elems,
                                    float *out,
                                    const _Atomic bool *abort_opt) {
    q4_hyp_host_audio_bridge_t *br = (q4_hyp_host_audio_bridge_t *)ctx;
    if (!gate || !up || !out || n_elems == 0u) return Q4_HYP_BRIDGE_UNAVAIL;
    q4_audio_hmx_op_desc_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.op         = Q4_AUD_HMX_OP_SWIGLU;
    desc.model_kind = domain;
    desc.m          = n_elems;
    desc.a_vaddr    = (uint64_t)(uintptr_t)gate;
    desc.b_vaddr    = (uint64_t)(uintptr_t)up;
    desc.out_vaddr  = (uint64_t)(uintptr_t)out;
    return hc_bridge_exec_desc(br, domain, &desc, abort_opt);
}

int q4_hyp_host_audio_bridge_layernorm(void *ctx,
                                       uint32_t domain,
                                       const float *X,
                                       const float *weight,
                                       const float *bias_opt,
                                       uint32_t n_rows,
                                       uint32_t D,
                                       float eps,
                                       float *Y,
                                       const _Atomic bool *abort_opt) {
    q4_hyp_host_audio_bridge_t *br = (q4_hyp_host_audio_bridge_t *)ctx;
    if (!X || !weight || !Y || n_rows == 0u || D == 0u) return Q4_HYP_BRIDGE_UNAVAIL;
    q4_audio_hmx_op_desc_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.op         = Q4_AUD_HMX_OP_LAYERNORM;
    desc.model_kind = domain;
    desc.m          = n_rows;
    desc.n          = D;
    desc.fparam0    = eps;
    desc.a_vaddr    = (uint64_t)(uintptr_t)X;
    desc.b_vaddr    = (uint64_t)(uintptr_t)weight;
    desc.c_vaddr    = (uint64_t)(uintptr_t)bias_opt;
    desc.out_vaddr  = (uint64_t)(uintptr_t)Y;
    return hc_bridge_exec_desc(br, domain, &desc, abort_opt);
}

/* =========================================================================
 * v4.1 GAP-1: Portable 32-bit CDSP Staging Layout & Standalone Live CDSP
 *             FastRPC Audio Runtime (libharmony_audio_engine.so / q4-audio)
 * ========================================================================= */

#define Q4_HYP_AUD_RING_BYTES        65536u
#define Q4_HYP_AUD_RING_DESC_OFF     52224u /* 128B aligned tail slot (> sizeof(q4_ipc_ring_t)=52096) */
#define Q4_HYP_AUD_RING_ABORT_OFF    52352u /* 128B aligned uncached < 1 ms barge-in abort word */
#define Q4_HYP_AUD_STAGE_INIT_BYTES  (8u * 1024u * 1024u)
#define Q4_HYP_AUD_STAGE_MAX_BYTES   (64u * 1024u * 1024u)

static inline bool hc_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a == 0ULL || b == 0ULL) {
        *out = 0ULL;
        return true;
    }
    if (a > UINT64_MAX / b) return false;
    *out = a * b;
    return true;
}

static inline bool hc_align128_u64(uint64_t v, uint64_t *out) {
    if (v > UINT64_MAX - 127ULL) return false;
    *out = (v + 127ULL) & ~127ULL;
    return true;
}

static size_t hc_audio_wgt_row_bytes(uint32_t qtype, uint32_t K) {
    if (K == 0u) return 0u;
    uint64_t b64 = 0ULL;
    switch (qtype) {
        case 0u: /* F32 */
            b64 = (uint64_t)K * 4ULL;
            break;
        case 1u: /* F16 */
        case 4u: /* BF16 */
            b64 = (uint64_t)K * 2ULL;
            break;
        case 2u: /* Q8_0_G32: 34 B / 32 elems */
            b64 = (((uint64_t)K + 31ULL) >> 5) * 34ULL;
            break;
        case 3u: /* Q4_0_G32: 18 B / 32 elems */
            b64 = (((uint64_t)K + 31ULL) >> 5) * 18ULL;
            break;
        case 7u: /* FITQ4_FWHT64: 34 B / 64 elems */
            b64 = (((uint64_t)K + 63ULL) >> 6) * 34ULL;
            break;
        case 8u: /* I8_PER_ROW: 4 B f32 scale + align4(K) int8 */
            b64 = 4ULL + (((uint64_t)K + 3ULL) & ~3ULL);
            break;
        default:
            return 0u;
    }
    if (b64 == 0ULL || b64 > (uint64_t)Q4_HYP_AUD_STAGE_MAX_BYTES) return 0u;
    return (size_t)b64;
}

static bool hc_stage_add(uint64_t *cursor, uint64_t bytes, size_t *out_off, size_t *out_bytes) {
    if (bytes == 0ULL) {
        *out_off = 0u;
        *out_bytes = 0u;
        return true;
    }
    uint64_t aligned = 0ULL;
    if (!hc_align128_u64(bytes, &aligned)) return false;
    if (*cursor > UINT64_MAX - aligned) return false;
    const uint64_t next = *cursor + aligned;
    if (next > (uint64_t)Q4_HYP_AUD_STAGE_MAX_BYTES) return false;
    *out_off   = (size_t)(*cursor);
    *out_bytes = (size_t)bytes;
    *cursor    = next;
    return true;
}

int q4_hyp_host_audio_stage_plan(const q4_audio_hmx_op_desc_t *host_desc,
                                 q4_hyp_audio_stage_plan_t *out_plan) {
    if (!host_desc || !out_plan) return Q4_HYP_ERR_ARG;
    memset(out_plan, 0, sizeof(*out_plan));
    if (host_desc->magic != Q4_AUD_HMX_DESC_MAGIC ||
        host_desc->version != Q4_AUD_HMX_DESC_VERSION ||
        host_desc->a_vaddr == 0ULL || host_desc->out_vaddr == 0ULL) {
        return Q4_HYP_ERR_ARG;
    }

    uint64_t a_b = 0ULL, b_b = 0ULL, c_b = 0ULL, e_b = 0ULL, o_b = 0ULL;
    switch (host_desc->op) {
        case Q4_AUD_HMX_OP_GEMM:
        case Q4_AUD_HMX_OP_GEMV: {
            const uint32_t M = (host_desc->op == Q4_AUD_HMX_OP_GEMV) ? 1u : host_desc->m;
            const uint32_t N = host_desc->n;
            const uint32_t K = host_desc->k;
            const size_t rstride = hc_audio_wgt_row_bytes(host_desc->qtype, K);
            if (M == 0u || N == 0u || K == 0u || rstride == 0u || host_desc->b_vaddr == 0ULL) {
                return Q4_HYP_ERR_ARG;
            }
            uint64_t mk = 0ULL, mn = 0ULL;
            if (!hc_mul_u64((uint64_t)M, (uint64_t)K, &mk) ||
                !hc_mul_u64(mk, sizeof(float), &a_b) ||
                !hc_mul_u64((uint64_t)N, (uint64_t)rstride, &b_b) ||
                !hc_mul_u64((uint64_t)M, (uint64_t)N, &mn) ||
                !hc_mul_u64(mn, sizeof(float), &o_b)) {
                return Q4_HYP_ERR_ARG;
            }
            if (host_desc->c_vaddr != 0ULL) {
                if (!hc_mul_u64((uint64_t)N, sizeof(float), &c_b)) return Q4_HYP_ERR_ARG;
            }
            break;
        }
        case Q4_AUD_HMX_OP_DWCONV1D: {
            const uint32_t T = host_desc->m;
            const uint32_t D = host_desc->n;
            const uint32_t K = host_desc->k;
            if (T == 0u || D == 0u || K == 0u || host_desc->b_vaddr == 0ULL) {
                return Q4_HYP_ERR_ARG;
            }
            uint64_t td = 0ULL, kd = 0ULL;
            if (!hc_mul_u64((uint64_t)T, (uint64_t)D, &td) ||
                !hc_mul_u64(td, sizeof(float), &a_b) ||
                !hc_mul_u64((uint64_t)K, (uint64_t)D, &kd) ||
                !hc_mul_u64(kd, sizeof(float), &b_b)) {
                return Q4_HYP_ERR_ARG;
            }
            o_b = a_b;
            if (host_desc->c_vaddr != 0ULL) {
                if (!hc_mul_u64((uint64_t)D, sizeof(float), &c_b)) return Q4_HYP_ERR_ARG;
            }
            break;
        }
        case Q4_AUD_HMX_OP_MHSA: {
            const uint32_t T  = host_desc->m;
            const uint32_t H  = host_desc->n;
            const uint32_t HD = host_desc->k;
            if (T == 0u || H == 0u || HD == 0u || !isfinite(host_desc->fparam0) ||
                host_desc->b_vaddr == 0ULL || host_desc->c_vaddr == 0ULL) {
                return Q4_HYP_ERR_ARG;
            }
            uint64_t th = 0ULL, thd = 0ULL;
            if (!hc_mul_u64((uint64_t)T, (uint64_t)H, &th) ||
                !hc_mul_u64(th, (uint64_t)HD, &thd) ||
                !hc_mul_u64(thd, sizeof(float), &a_b)) {
                return Q4_HYP_ERR_ARG;
            }
            b_b = a_b;
            c_b = a_b;
            o_b = a_b;
            if ((host_desc->flags & Q4_AUD_HMX_FLAG_ROPE_NEOX) != 0u) {
                const uint64_t eva = ((uint64_t)host_desc->extra_vaddr_hi << 32) |
                                     (uint64_t)host_desc->extra_vaddr_lo;
                if ((HD & 1u) != 0u || eva == 0ULL) return Q4_HYP_ERR_ARG;
                uint64_t thalf = 0ULL, hb = 0ULL;
                if (!hc_mul_u64((uint64_t)T, (uint64_t)(HD >> 1), &thalf) ||
                    !hc_mul_u64(thalf, sizeof(float), &hb) ||
                    !hc_mul_u64(2ULL, hb, &e_b)) {
                    return Q4_HYP_ERR_ARG;
                }
            }
            break;
        }
        case Q4_AUD_HMX_OP_SWIGLU: {
            const uint32_t ne = host_desc->m;
            if (ne == 0u || host_desc->b_vaddr == 0ULL) return Q4_HYP_ERR_ARG;
            if (!hc_mul_u64((uint64_t)ne, sizeof(float), &a_b)) return Q4_HYP_ERR_ARG;
            b_b = a_b;
            o_b = a_b;
            break;
        }
        case Q4_AUD_HMX_OP_LAYERNORM: {
            const uint32_t R = host_desc->m;
            const uint32_t D = host_desc->n;
            if (R == 0u || D == 0u || host_desc->b_vaddr == 0ULL ||
                !isfinite(host_desc->fparam0) || host_desc->fparam0 < 0.0f) {
                return Q4_HYP_ERR_ARG;
            }
            uint64_t rd = 0ULL;
            if (!hc_mul_u64((uint64_t)R, (uint64_t)D, &rd) ||
                !hc_mul_u64(rd, sizeof(float), &a_b) ||
                !hc_mul_u64((uint64_t)D, sizeof(float), &b_b)) {
                return Q4_HYP_ERR_ARG;
            }
            o_b = a_b;
            if (host_desc->c_vaddr != 0ULL) c_b = b_b;
            break;
        }
        default:
            return Q4_HYP_ERR_ARG;
    }

    uint64_t cursor = 0ULL;
    if (!hc_stage_add(&cursor, a_b, &out_plan->a_off, &out_plan->a_bytes) ||
        !hc_stage_add(&cursor, b_b, &out_plan->b_off, &out_plan->b_bytes) ||
        !hc_stage_add(&cursor, c_b, &out_plan->c_off, &out_plan->c_bytes) ||
        !hc_stage_add(&cursor, e_b, &out_plan->extra_off, &out_plan->extra_bytes) ||
        !hc_stage_add(&cursor, o_b, &out_plan->out_off, &out_plan->out_bytes)) {
        memset(out_plan, 0, sizeof(*out_plan));
        return Q4_HYP_ERR_OOM;
    }
    out_plan->total_bytes = (size_t)cursor;
    return Q4_HYP_OK;
}

int q4_hyp_host_audio_stage_pack(const q4_audio_hmx_op_desc_t *host_desc,
                                 const q4_hyp_audio_stage_plan_t *plan,
                                 uint8_t *stage_host_ptr,
                                 uint64_t stage_dsp_va,
                                 uint64_t abort_dsp_va,
                                 q4_audio_hmx_op_desc_t *out_dsp_desc) {
    if (!host_desc || !plan || !stage_host_ptr || !out_dsp_desc || plan->total_bytes == 0u) {
        return Q4_HYP_ERR_ARG;
    }
    if (stage_dsp_va == 0ULL ||
        stage_dsp_va > 0x100000000ULL - (uint64_t)plan->total_bytes) {
        return Q4_HYP_ERR_ARG;
    }
    if (host_desc->abort_flag_vaddr != 0ULL &&
        (abort_dsp_va == 0ULL || abort_dsp_va > 0x100000000ULL - sizeof(uint32_t))) {
        return Q4_HYP_ERR_ARG;
    }

    *out_dsp_desc = *host_desc;
    if (plan->a_bytes > 0u) {
        memcpy(stage_host_ptr + plan->a_off, (const void *)(uintptr_t)host_desc->a_vaddr, plan->a_bytes);
        out_dsp_desc->a_vaddr = stage_dsp_va + (uint64_t)plan->a_off;
    }
    if (plan->b_bytes > 0u) {
        memcpy(stage_host_ptr + plan->b_off, (const void *)(uintptr_t)host_desc->b_vaddr, plan->b_bytes);
        out_dsp_desc->b_vaddr = stage_dsp_va + (uint64_t)plan->b_off;
    }
    if (plan->c_bytes > 0u && host_desc->c_vaddr != 0ULL) {
        memcpy(stage_host_ptr + plan->c_off, (const void *)(uintptr_t)host_desc->c_vaddr, plan->c_bytes);
        out_dsp_desc->c_vaddr = stage_dsp_va + (uint64_t)plan->c_off;
    } else {
        out_dsp_desc->c_vaddr = 0ULL;
    }
    if (plan->extra_bytes > 0u) {
        const uint64_t eva = ((uint64_t)host_desc->extra_vaddr_hi << 32) |
                             (uint64_t)host_desc->extra_vaddr_lo;
        memcpy(stage_host_ptr + plan->extra_off, (const void *)(uintptr_t)eva, plan->extra_bytes);
        const uint64_t dsp_eva = stage_dsp_va + (uint64_t)plan->extra_off;
        out_dsp_desc->extra_vaddr_lo = (uint32_t)(dsp_eva & 0xFFFFFFFFULL);
        out_dsp_desc->extra_vaddr_hi = (uint32_t)(dsp_eva >> 32);
    } else {
        out_dsp_desc->extra_vaddr_lo = 0u;
        out_dsp_desc->extra_vaddr_hi = 0u;
    }
    out_dsp_desc->out_vaddr        = stage_dsp_va + (uint64_t)plan->out_off;
    out_dsp_desc->abort_flag_vaddr = (host_desc->abort_flag_vaddr != 0ULL) ? abort_dsp_va : 0ULL;
    return Q4_HYP_OK;
}

void q4_hyp_host_audio_stage_unpack(const q4_audio_hmx_op_desc_t *host_desc,
                                    const q4_hyp_audio_stage_plan_t *plan,
                                    const uint8_t *stage_host_ptr) {
    if (!host_desc || !plan || !stage_host_ptr || plan->out_bytes == 0u || host_desc->out_vaddr == 0ULL) {
        return;
    }
    memcpy((void *)(uintptr_t)host_desc->out_vaddr, stage_host_ptr + plan->out_off, plan->out_bytes);
}

#if defined(__ANDROID__) && defined(Q4_AUDIO_FASTRPC_DLOPEN) && defined(Q4_AUDIO_HAVE_DSP_STUB)

/* Play-Store-compliant runtime dlopen("libcdsprpc.so") FastRPC shim for
 * libharmony_audio_engine.so & q4-audio (0 vendor DT_NEEDED, 0 RUNPATH). */
typedef int   (*pfn_aud_h64_open)(const char *, remote_handle64 *);
typedef int   (*pfn_aud_h64_invoke)(remote_handle64, uint32_t, remote_arg *);
typedef int   (*pfn_aud_h64_close)(remote_handle64);
typedef int   (*pfn_aud_h64_control)(remote_handle64, uint32_t, void *, uint32_t);
typedef int   (*pfn_aud_h_control)(uint32_t, void *, uint32_t);
typedef int   (*pfn_aud_sess_control)(uint32_t, void *, uint32_t);
typedef int   (*pfn_aud_fastrpc_mmap)(int, int, void *, int, size_t, enum fastrpc_map_flags);
typedef int   (*pfn_aud_fastrpc_munmap)(int, int, void *, size_t);
typedef void *(*pfn_aud_rpcmem_alloc2)(int, uint32, size_t);
typedef void *(*pfn_aud_rpcmem_alloc)(int, uint32, int);
typedef void  (*pfn_aud_rpcmem_free)(void *);
typedef int   (*pfn_aud_rpcmem_to_fd)(void *);

typedef struct aud_fastrpc_dl_s {
    void                  *dl_handle;
    bool                   ready;
    pfn_aud_h64_open       h64_open;
    pfn_aud_h64_invoke     h64_invoke;
    pfn_aud_h64_close      h64_close;
    pfn_aud_h64_control    h64_control;
    pfn_aud_h_control      h_control;
    pfn_aud_sess_control   sess_control;
    pfn_aud_fastrpc_mmap   frpc_mmap;
    pfn_aud_fastrpc_munmap frpc_munmap;
    pfn_aud_rpcmem_alloc2  mem_alloc2;
    pfn_aud_rpcmem_alloc   mem_alloc;
    pfn_aud_rpcmem_free    mem_free;
    pfn_aud_rpcmem_to_fd   mem_to_fd;
} aud_fastrpc_dl_t;

static pthread_once_t   g_aud_frpc_once = PTHREAD_ONCE_INIT;
static aud_fastrpc_dl_t g_aud_frpc_dl;

static void aud_fastrpc_dl_load_once(void) {
    static const char *const k_cands[] = {
        "libcdsprpc.so",
        "/vendor/lib64/libcdsprpc.so",
        "/system/lib64/libcdsprpc.so",
        "/vendor/lib/libcdsprpc.so",
        "/system/lib/libcdsprpc.so"
    };
    for (size_t i = 0u; i < sizeof(k_cands) / sizeof(k_cands[0]); i++) {
        void *h = dlopen(k_cands[i], RTLD_NOW | RTLD_LOCAL);
        if (!h) continue;
        aud_fastrpc_dl_t t;
        memset(&t, 0, sizeof(t));
        t.dl_handle    = h;
        t.h64_open     = (pfn_aud_h64_open)(uintptr_t)dlsym(h, "remote_handle64_open");
        t.h64_invoke   = (pfn_aud_h64_invoke)(uintptr_t)dlsym(h, "remote_handle64_invoke");
        t.h64_close    = (pfn_aud_h64_close)(uintptr_t)dlsym(h, "remote_handle64_close");
        t.h64_control  = (pfn_aud_h64_control)(uintptr_t)dlsym(h, "remote_handle64_control");
        t.h_control    = (pfn_aud_h_control)(uintptr_t)dlsym(h, "remote_handle_control");
        t.sess_control = (pfn_aud_sess_control)(uintptr_t)dlsym(h, "remote_session_control");
        t.frpc_mmap    = (pfn_aud_fastrpc_mmap)(uintptr_t)dlsym(h, "fastrpc_mmap");
        t.frpc_munmap  = (pfn_aud_fastrpc_munmap)(uintptr_t)dlsym(h, "fastrpc_munmap");
        t.mem_alloc2   = (pfn_aud_rpcmem_alloc2)(uintptr_t)dlsym(h, "rpcmem_alloc2");
        t.mem_alloc    = (pfn_aud_rpcmem_alloc)(uintptr_t)dlsym(h, "rpcmem_alloc");
        t.mem_free     = (pfn_aud_rpcmem_free)(uintptr_t)dlsym(h, "rpcmem_free");
        t.mem_to_fd    = (pfn_aud_rpcmem_to_fd)(uintptr_t)dlsym(h, "rpcmem_to_fd");
        if (t.h64_open && t.h64_invoke && t.h64_close &&
            t.h64_control && t.h_control && t.sess_control &&
            t.frpc_mmap && t.frpc_munmap &&
            (t.mem_alloc2 || t.mem_alloc) && t.mem_free && t.mem_to_fd) {
            t.ready = true;
            g_aud_frpc_dl = t;
            Q4_HYP_AUD_LOGI("Loaded libcdsprpc from %s", k_cands[i]);
            return;
        }
        dlclose(h);
    }
    g_aud_frpc_dl.dl_handle = NULL;
    g_aud_frpc_dl.ready     = false;
}

static bool aud_fastrpc_dl_available(void) {
    pthread_once(&g_aud_frpc_once, aud_fastrpc_dl_load_once);
    return g_aud_frpc_dl.ready;
}

int remote_handle64_open(const char *name, remote_handle64 *ph) {
    if (!aud_fastrpc_dl_available()) return -1;
    return g_aud_frpc_dl.h64_open(name, ph);
}
int remote_handle64_invoke(remote_handle64 h, uint32_t dwScalars, remote_arg *pra) {
    if (!aud_fastrpc_dl_available()) return -1;
    return g_aud_frpc_dl.h64_invoke(h, dwScalars, pra);
}
int remote_handle64_close(remote_handle64 h) {
    if (!aud_fastrpc_dl_available()) return -1;
    return g_aud_frpc_dl.h64_close(h);
}
int remote_handle64_control(remote_handle64 h, uint32_t req, void *data, uint32_t datalen) {
    if (!aud_fastrpc_dl_available()) return -1;
    return g_aud_frpc_dl.h64_control(h, req, data, datalen);
}
int remote_handle_control(uint32_t req, void *data, uint32_t datalen) {
    if (!aud_fastrpc_dl_available()) return -1;
    return g_aud_frpc_dl.h_control(req, data, datalen);
}
int remote_session_control(uint32_t req, void *data, uint32_t datalen) {
    if (!aud_fastrpc_dl_available()) return -1;
    return g_aud_frpc_dl.sess_control(req, data, datalen);
}
int fastrpc_mmap(int domain, int fd, void *addr, int offset, size_t length, enum fastrpc_map_flags flags) {
    if (!aud_fastrpc_dl_available()) return -1;
    return g_aud_frpc_dl.frpc_mmap(domain, fd, addr, offset, length, flags);
}
int fastrpc_munmap(int domain, int fd, void *addr, size_t length) {
    if (!aud_fastrpc_dl_available()) return -1;
    return g_aud_frpc_dl.frpc_munmap(domain, fd, addr, length);
}
void *rpcmem_alloc2(int heapid, uint32 flags, size_t size) {
    if (!aud_fastrpc_dl_available()) return NULL;
    if (g_aud_frpc_dl.mem_alloc2) return g_aud_frpc_dl.mem_alloc2(heapid, flags, size);
    if (g_aud_frpc_dl.mem_alloc && size <= (size_t)INT_MAX) {
        return g_aud_frpc_dl.mem_alloc(heapid, flags, (int)size);
    }
    return NULL;
}
void rpcmem_free(void *po) {
    if (!aud_fastrpc_dl_available() || !po) return;
    g_aud_frpc_dl.mem_free(po);
}
int rpcmem_to_fd(void *po) {
    if (!aud_fastrpc_dl_available() || !po) return -1;
    return g_aud_frpc_dl.mem_to_fd(po);
}

static inline void aud_cdsp_dsb_osh(void) {
#if defined(__aarch64__)
    __asm__ __volatile__("dsb osh" ::: "memory");
#else
    __sync_synchronize();
#endif
}

static void aud_cdsp_dmabuf_sync(int32_t fd, uint64_t flags) {
#if defined(Q4_HYP_HAVE_DMABUF_IOCTL) && defined(DMA_BUF_IOCTL_SYNC)
    if (fd >= 0) {
        struct dma_buf_sync s;
        s.flags = flags;
        while (ioctl((int)fd, DMA_BUF_IOCTL_SYNC, &s) != 0 && errno == EINTR) {}
    }
#else
    (void)fd;
    (void)flags;
#endif
}

static uint32_t aud_cdsp_norm_arch_hex(uint32_t raw) {
    if (raw == 0u) return 0u;
    if (raw < 96u) return ((raw / 10u) << 4u) | (raw % 10u);
    return raw & 0xFFu;
}

typedef struct aud_cdsp_fastrpc_s {
    pthread_mutex_t mu;
    bool            mu_init;
    remote_handle64 dsp_h;
    bool            dsp_open;
    bool            sess_init;

    /* 64 KiB uncached RPCMEM ring + tail slots (desc @ 52224, abort_flag @ 52352) */
    q4_ipc_ring_t  *ring;
    int32_t         ring_fd;
    uint64_t        ring_dva;
    bool            ring_mapped;
    bool            ring_va_mapped;
    uint64_t        ring_seq;

    /* Growable 32-bit T1 RPCMEM staging slab for audio op inputs/outputs */
    uint8_t        *stage_ptr;
    size_t          stage_cap;
    int32_t         stage_fd;
    uint64_t        stage_dva;
    bool            stage_mapped;
    bool            stage_va_mapped;

    uint32_t        vtcm_bytes;
    bool            iocoherent;
} aud_cdsp_fastrpc_t;

static bool aud_env_truthy(const char *name) {
    const char *v = getenv(name);
    return (v && v[0] != '\0' && strcmp(v, "0") != 0 &&
            strcmp(v, "false") != 0 && strcmp(v, "off") != 0);
}

static bool aud_env_falsy(const char *name) {
    const char *v = getenv(name);
    return (v && (strcmp(v, "0") == 0 || strcmp(v, "false") == 0 || strcmp(v, "off") == 0));
}

static bool aud_soc_has_cdsp_iocoherent(void) {
#if defined(Q4_HYP_HAVE_SYS_PROP)
    char soc[PROP_VALUE_MAX];
    memset(soc, 0, sizeof(soc));
    if (__system_property_get("ro.soc.model", soc) > 0) {
        if (strncmp(soc, "SM8850", 6) == 0 || strncmp(soc, "SM8950", 6) == 0 ||
            strstr(soc, "Kaanapali") != NULL || strstr(soc, "KAANAPALI") != NULL) {
            return true;
        }
    }
#endif
    static const char *const dt_paths[] = {
        "/proc/device-tree/soc/qcom,cdsp/dma-coherent",
        "/proc/device-tree/soc/cdsp-iommu/dma-coherent",
        "/sys/firmware/devicetree/base/soc/qcom,cdsp/dma-coherent"
    };
    for (size_t i = 0u; i < sizeof(dt_paths) / sizeof(dt_paths[0]); ++i) {
        if (access(dt_paths[i], F_OK) == 0) return true;
    }
    return false;
}

/* Fail-closed 128 B IO-coherency canary (mirrors src/expert_cache.c:627-755):
 * bypasses DMA_BUF_IOCTL_SYNC ONLY when env permits AND hardware-coherent silicon
 * passes a 2-pass 128 B alias-mmap + dsb osh roundtrip against a real DMA-BUF fd. */
static bool aud_cdsp_probe_iocoherent_128b(void) {
    if (aud_env_truthy("Q4_FORCE_DMABUF_SYNC") || aud_env_falsy("Q4_IOCOHERENT_CANARY")) {
        return false;
    }
    if (aud_env_truthy("Q4_NO_DMABUF_SYNC")) {
        return true;
    }
#if defined(__aarch64__) && defined(Q4_HYP_HAVE_DMABUF_IOCTL) && defined(DMA_BUF_IOCTL_SYNC)
    if (!aud_soc_has_cdsp_iocoherent()) return false;

    const size_t probe_bytes = 4096u;
    void *p = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, probe_bytes);
    if (!p) return false;
    int32_t fd = rpcmem_to_fd(p);
    if (fd < 0) {
        rpcmem_free(p);
        return false;
    }
    struct dma_buf_sync chk;
    chk.flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ;
    if (ioctl((int)fd, DMA_BUF_IOCTL_SYNC, &chk) != 0) {
        rpcmem_free(p);
        return false;
    }
    chk.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ;
    if (ioctl((int)fd, DMA_BUF_IOCTL_SYNC, &chk) != 0) {
        rpcmem_free(p);
        return false;
    }

    void *alias = mmap(NULL, probe_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, (int)fd, 0);
    if (alias == MAP_FAILED) {
        rpcmem_free(p);
        return false;
    }

    uint8_t pat[128];
    uint8_t obs[128];
    bool ok = true;
    for (uint32_t pass = 0u; pass < 2u && ok; ++pass) {
        for (uint32_t i = 0u; i < 128u; ++i) {
            pat[i] = (pass == 0u) ? (uint8_t)(0xA5u ^ i) : (uint8_t)(0x5Au ^ (i * 13u));
        }
        memcpy(p, pat, 128u);
        aud_cdsp_dsb_osh();
        memcpy(obs, alias, 128u);
        if (memcmp(obs, pat, 128u) != 0) ok = false;
    }
    munmap(alias, probe_bytes);
    rpcmem_free(p);
    return ok;
#else
    return false;
#endif
}

static void aud_cdsp_free_stage_locked(aud_cdsp_fastrpc_t *s) {
    if (!s) return;
    if (s->stage_va_mapped && s->dsp_open && s->stage_fd >= 0) {
        int32_t urc = 0;
        (void)q4_dsp_unmap_fd_va(s->dsp_h, s->stage_fd, &urc);
        s->stage_va_mapped = false;
    }
    if (s->stage_mapped && s->stage_ptr && s->stage_fd >= 0) {
        (void)fastrpc_munmap(CDSP_DOMAIN_ID, s->stage_fd, s->stage_ptr, s->stage_cap);
        s->stage_mapped = false;
    }
    if (s->stage_ptr) {
        rpcmem_free(s->stage_ptr);
        s->stage_ptr = NULL;
    }
    s->stage_fd  = -1;
    s->stage_cap = 0u;
    s->stage_dva = 0ULL;
}

static bool aud_cdsp_ensure_stage_locked(aud_cdsp_fastrpc_t *s, size_t need_bytes) {
    if (need_bytes > Q4_HYP_AUD_STAGE_MAX_BYTES) return false;
    if (s->stage_ptr && s->stage_cap >= need_bytes) return true;

    size_t alloc_b = (s->stage_cap > 0u) ? s->stage_cap : Q4_HYP_AUD_STAGE_INIT_BYTES;
    while (alloc_b < need_bytes) {
        if (alloc_b >= Q4_HYP_AUD_STAGE_MAX_BYTES / 2u) {
            alloc_b = Q4_HYP_AUD_STAGE_MAX_BYTES;
            break;
        }
        alloc_b *= 2u;
    }
    alloc_b = (alloc_b + 4095u) & ~(size_t)4095u;
    if (alloc_b > Q4_HYP_AUD_STAGE_MAX_BYTES) alloc_b = Q4_HYP_AUD_STAGE_MAX_BYTES;

    aud_cdsp_free_stage_locked(s);

    void *p = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, alloc_b);
    if (!p) return false;
    int32_t fd = rpcmem_to_fd(p);
    if (fd < 0) {
        rpcmem_free(p);
        return false;
    }
    if (fastrpc_mmap(CDSP_DOMAIN_ID, fd, p, 0, alloc_b, FASTRPC_MAP_FD) != 0) {
        rpcmem_free(p);
        return false;
    }
    int32_t mrc = -1;
    uint64 dva = 0ULL, dpa = 0ULL;
    if (q4_dsp_map_fd_va(s->dsp_h, fd, &mrc, &dva, &dpa) != 0 || mrc != 0 ||
        dva == 0ULL || dva > 0x100000000ULL - (uint64_t)alloc_b) {
        if (mrc == 0) {
            int32_t urc = 0;
            (void)q4_dsp_unmap_fd_va(s->dsp_h, fd, &urc);
        }
        (void)fastrpc_munmap(CDSP_DOMAIN_ID, fd, p, alloc_b);
        rpcmem_free(p);
        return false;
    }
    s->stage_ptr       = (uint8_t *)p;
    s->stage_cap       = alloc_b;
    s->stage_fd        = fd;
    s->stage_dva       = (uint64_t)dva;
    s->stage_mapped    = true;
    s->stage_va_mapped = true;
    return true;
}

static void aud_cdsp_fastrpc_close(aud_cdsp_fastrpc_t *s) {
    if (!s) return;
    if (s->mu_init) (void)pthread_mutex_lock(&s->mu);
    if (s->sess_init && s->dsp_open) {
        if (s->ring) {
            __atomic_store_n(&s->ring->shutdown_req, 1u, __ATOMIC_RELEASE);
            aud_cdsp_dsb_osh();
        }
        (void)q4_dsp_shutdown_session(s->dsp_h);
        s->sess_init = false;
    }
    aud_cdsp_free_stage_locked(s);
    if (s->ring_va_mapped && s->dsp_open && s->ring_fd >= 0) {
        int32_t urc = 0;
        (void)q4_dsp_unmap_fd_va(s->dsp_h, s->ring_fd, &urc);
        s->ring_va_mapped = false;
    }
    if (s->ring_mapped && s->ring && s->ring_fd >= 0) {
        (void)fastrpc_munmap(CDSP_DOMAIN_ID, s->ring_fd, s->ring, Q4_HYP_AUD_RING_BYTES);
        s->ring_mapped = false;
    }
    if (s->ring) {
        rpcmem_free(s->ring);
        s->ring = NULL;
    }
    s->ring_fd  = -1;
    s->ring_dva = 0ULL;
    if (s->dsp_open) {
        (void)q4_dsp_close(s->dsp_h);
        s->dsp_open = false;
    }
    if (s->mu_init) {
        (void)pthread_mutex_unlock(&s->mu);
        (void)pthread_mutex_destroy(&s->mu);
        s->mu_init = false;
    }
    free(s);
}

static int aud_cdsp_ring_exec_locked(aud_cdsp_fastrpc_t *s,
                                     const q4_cmd_t *cmd,
                                     q4_cpl_t *out_cpl) {
    if (!s || !s->dsp_open || !s->sess_init || !s->ring || !cmd || !out_cpl) {
        return Q4_ERR_NOT_INIT;
    }
    q4_ipc_ring_t *r = s->ring;
    const uint64_t head = __atomic_load_n(&r->cmd_head, __ATOMIC_ACQUIRE);
    const uint32_t cidx = (uint32_t)(head & Q4_IPC_RING_MASK);
    q4_cmd_t local = *cmd;
    local.seq = ++s->ring_seq;
    r->cmds[cidx] = local;
    aud_cdsp_dsb_osh();
    __atomic_store_n(&r->cmd_head, head + 1ULL, __ATOMIC_RELEASE);
    aud_cdsp_dsb_osh();

    uint64 done = 0ULL, pcyc = 0ULL;
    const int rpc_rc = q4_dsp_run_ring_loop(s->dsp_h, 0u, 1u, &done, &pcyc);
    aud_cdsp_dsb_osh();

    const uint64_t cpl_h = __atomic_load_n(&r->cpl_head, __ATOMIC_ACQUIRE);
    const uint64_t cpl_t = __atomic_load_n(&r->cpl_tail, __ATOMIC_ACQUIRE);
    if (cpl_h > cpl_t) {
        q4_cpl_t got = r->cpls[(uint32_t)(cpl_t & Q4_IPC_RING_MASK)];
        __atomic_store_n(&r->cpl_tail, cpl_t + 1ULL, __ATOMIC_RELEASE);
        aud_cdsp_dsb_osh();
        *out_cpl = got;
        return got.status;
    }
    memset(out_cpl, 0, sizeof(*out_cpl));
    out_cpl->seq    = local.seq;
    out_cpl->opcode = local.opcode;
    out_cpl->status = (rpc_rc != 0) ? Q4_ERR_INTERNAL : Q4_ERR_TIMEOUT;
    return out_cpl->status;
}

static void aud_cdsp_barge_in_cb(void *transport_ctx, uint32_t flag) {
    aud_cdsp_fastrpc_t *s = (aud_cdsp_fastrpc_t *)transport_ctx;
    if (!s || !s->ring) return;
    /* Lock-free < 1 ms write directly into uncached RPCMEM tail word polled by CDSP */
    uint32_t *dsp_flag = (uint32_t *)((uint8_t *)s->ring + Q4_HYP_AUD_RING_ABORT_OFF);
    __atomic_store_n(dsp_flag, flag, __ATOMIC_RELEASE);
    aud_cdsp_dsb_osh();
}

static int aud_cdsp_submit_cmd(void *transport_ctx,
                               const q4_cmd_t *cmd,
                               q4_cpl_t *out_cpl) {
    aud_cdsp_fastrpc_t *s = (aud_cdsp_fastrpc_t *)transport_ctx;
    if (!s || !cmd || !out_cpl) return Q4_ERR_INVALID_ARG;
    memset(out_cpl, 0, sizeof(*out_cpl));

    if (cmd->opcode != Q4_OP_AUDIO_HMX_EXEC) {
        (void)pthread_mutex_lock(&s->mu);
        const int rc = aud_cdsp_ring_exec_locked(s, cmd, out_cpl);
        (void)pthread_mutex_unlock(&s->mu);
        return rc;
    }

    if (cmd->aux_vaddr == 0ULL) return Q4_ERR_INVALID_ARG;
    const q4_audio_hmx_op_desc_t *hdesc =
        (const q4_audio_hmx_op_desc_t *)(uintptr_t)cmd->aux_vaddr;

    /* Fast path for persistent pre-croutonized bank ops (7..10): all buffers are already
     * mapped as 32-bit T1 CDSP VAs inside persistent weight + scratch banks (0 weight copies!). */
    const bool is_premapped_op = (hdesc->op == Q4_AUD_HMX_OP_GEMM_PRECROT  ||
                                  hdesc->op == Q4_AUD_HMX_OP_ST3_CONVSTACK ||
                                  hdesc->op == Q4_AUD_HMX_OP_ST3_VOCODER   ||
                                  hdesc->op == Q4_AUD_HMX_OP_ST3_VE_STEP);
    if (is_premapped_op) {
        (void)pthread_mutex_lock(&s->mu);
        q4_audio_hmx_op_desc_t *ring_desc =
            (q4_audio_hmx_op_desc_t *)((uint8_t *)s->ring + Q4_HYP_AUD_RING_DESC_OFF);
        const uint64_t desc_dva  = s->ring_dva + (uint64_t)Q4_HYP_AUD_RING_DESC_OFF;
        const uint64_t abort_dva = s->ring_dva + (uint64_t)Q4_HYP_AUD_RING_ABORT_OFF;
        *ring_desc = *hdesc;
        if (s->iocoherent) ring_desc->flags |= Q4_AUD_HMX_FLAG_IO_COHERENT;
        ring_desc->abort_flag_vaddr = (hdesc->abort_flag_vaddr != 0ULL) ? abort_dva : 0ULL;
        aud_cdsp_dsb_osh();

        q4_cmd_t dsp_cmd = *cmd;
        dsp_cmd.aux_vaddr = desc_dva;
        const int rc = aud_cdsp_ring_exec_locked(s, &dsp_cmd, out_cpl);
        (void)pthread_mutex_unlock(&s->mu);
        return rc;
    }

    q4_hyp_audio_stage_plan_t plan;
    if (q4_hyp_host_audio_stage_plan(hdesc, &plan) != Q4_HYP_OK) {
        return Q4_ERR_INVALID_ARG;
    }

    (void)pthread_mutex_lock(&s->mu);
    if (!aud_cdsp_ensure_stage_locked(s, plan.total_bytes)) {
        (void)pthread_mutex_unlock(&s->mu);
        return Q4_ERR_OOM_VTCM;
    }

    q4_audio_hmx_op_desc_t *ring_desc =
        (q4_audio_hmx_op_desc_t *)((uint8_t *)s->ring + Q4_HYP_AUD_RING_DESC_OFF);
    const uint64_t desc_dva  = s->ring_dva + (uint64_t)Q4_HYP_AUD_RING_DESC_OFF;
    const uint64_t abort_dva = s->ring_dva + (uint64_t)Q4_HYP_AUD_RING_ABORT_OFF;

#if defined(Q4_HYP_HAVE_DMABUF_IOCTL) && defined(DMA_BUF_SYNC_START)
    if (!s->iocoherent) aud_cdsp_dmabuf_sync(s->stage_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
#endif
    const int prc = q4_hyp_host_audio_stage_pack(hdesc, &plan, s->stage_ptr,
                                                 s->stage_dva, abort_dva, ring_desc);
    if (prc == Q4_HYP_OK && s->iocoherent) {
        ring_desc->flags |= Q4_AUD_HMX_FLAG_IO_COHERENT;
    }
#if defined(Q4_HYP_HAVE_DMABUF_IOCTL) && defined(DMA_BUF_SYNC_END)
    if (!s->iocoherent) aud_cdsp_dmabuf_sync(s->stage_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
#endif
    if (prc != Q4_HYP_OK) {
        (void)pthread_mutex_unlock(&s->mu);
        return Q4_ERR_INVALID_ARG;
    }
    aud_cdsp_dsb_osh();

    q4_cmd_t dsp_cmd = *cmd;
    dsp_cmd.aux_vaddr = desc_dva;
    const int rc = aud_cdsp_ring_exec_locked(s, &dsp_cmd, out_cpl);
    if (rc == Q4_OK && out_cpl->status == Q4_OK) {
#if defined(Q4_HYP_HAVE_DMABUF_IOCTL) && defined(DMA_BUF_SYNC_START)
        if (!s->iocoherent) aud_cdsp_dmabuf_sync(s->stage_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
#endif
        q4_hyp_host_audio_stage_unpack(hdesc, &plan, s->stage_ptr);
#if defined(Q4_HYP_HAVE_DMABUF_IOCTL) && defined(DMA_BUF_SYNC_END)
        if (!s->iocoherent) aud_cdsp_dmabuf_sync(s->stage_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
#endif
    }
    (void)pthread_mutex_unlock(&s->mu);
    return rc;
}

static aud_cdsp_fastrpc_t *aud_cdsp_fastrpc_open(void) {
    /* 1. Fast non-crashing device-node preflight (x86_64 emulator / non-Qualcomm fallback) */
    static const char *const k_devs[4] = {
        "/dev/fastrpc-cdsp",
        "/dev/adsprpc-smd",
        "/dev/fastrpc-cdsp-secure",
        "/dev/fastrpc-nsp1000"
    };
    bool has_dev = false;
    for (size_t i = 0u; i < 4u; i++) {
        if (access(k_devs[i], R_OK) == 0) {
            has_dev = true;
            break;
        }
    }
    if (!has_dev) return NULL;

    /* 2. Runtime dlopen("libcdsprpc.so") */
    if (!aud_fastrpc_dl_available()) return NULL;

    /* 3. Probe Hexagon CDSP arch (require v79/v81/v85 >= 0x79) */
    uint32_t arch_raw = 0u;
    {
        fastrpc_capability cap;
        memset(&cap, 0, sizeof(cap));
        cap.domain       = CDSP_DOMAIN_ID;
        cap.attribute_ID = ARCH_VER;
        if (remote_handle_control(DSPRPC_GET_DSP_INFO, &cap, sizeof(cap)) == 0 && cap.capability != 0u) {
            arch_raw = cap.capability;
        }
    }
    const uint32_t arch_hex = aud_cdsp_norm_arch_hex(arch_raw);
    if (arch_hex != 0u && arch_hex < 0x79u) {
        Q4_HYP_AUD_LOGW("Hexagon CDSP arch 0x%02x < 0x79; falling back to CPU NEON", arch_hex);
        return NULL;
    }

    struct remote_rpc_control_unsigned_module um;
    memset(&um, 0, sizeof(um));
    um.domain = CDSP_DOMAIN_ID;
    um.enable = 1;
    (void)remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof(um));

    aud_cdsp_fastrpc_t *s = (aud_cdsp_fastrpc_t *)calloc(1u, sizeof(*s));
    if (!s) return NULL;
    s->ring_fd  = -1;
    s->stage_fd = -1;
    if (pthread_mutex_init(&s->mu, NULL) != 0) {
        free(s);
        return NULL;
    }
    s->mu_init = true;

    const char *uris[4];
    size_t n_uris = 0u;
    if (arch_hex >= 0x85u) {
        uris[n_uris++] = "file:///libq4_dsp_skel_v85.so?q4_dsp_skel_handle_invoke&_modver=1.0&_dom=cdsp";
        uris[n_uris++] = q4_dsp_URI "&_dom=cdsp";
    } else if (arch_hex == 0x79u) {
        uris[n_uris++] = "file:///libq4_dsp_skel_v79.so?q4_dsp_skel_handle_invoke&_modver=1.0&_dom=cdsp";
        uris[n_uris++] = q4_dsp_URI "&_dom=cdsp";
    } else {
        uris[n_uris++] = q4_dsp_URI "&_dom=cdsp";
        uris[n_uris++] = "file:///libq4_dsp_skel_v79.so?q4_dsp_skel_handle_invoke&_modver=1.0&_dom=cdsp";
        uris[n_uris++] = "file:///libq4_dsp_skel_v85.so?q4_dsp_skel_handle_invoke&_modver=1.0&_dom=cdsp";
    }

    int orc = -1;
    for (size_t i = 0u; i < n_uris; i++) {
        orc = q4_dsp_open(uris[i], &s->dsp_h);
        if (orc == 0) break;
    }
    if (orc != 0) {
        aud_cdsp_fastrpc_close(s);
        return NULL;
    }
    s->dsp_open = true;

    uint32_t abi = 0u, hwt = 0u, hvx = 0u, hmx = 0u, vtcm = 0u, clk = 0u;
    int32_t pwr_rc = -1, hmx_rc = -1;
    (void)q4_dsp_get_caps(s->dsp_h, &abi, &hwt, &hvx, &hmx, &vtcm, &clk, &pwr_rc, &hmx_rc);

    void *rp = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, Q4_HYP_AUD_RING_BYTES);
    if (!rp) {
        aud_cdsp_fastrpc_close(s);
        return NULL;
    }
    memset(rp, 0, Q4_HYP_AUD_RING_BYTES);
    s->ring    = (q4_ipc_ring_t *)rp;
    s->ring_fd = rpcmem_to_fd(rp);
    if (s->ring_fd < 0) {
        aud_cdsp_fastrpc_close(s);
        return NULL;
    }
    s->ring->magic                   = Q4_IPC_MAGIC;
    s->ring->abi_version             = Q4_IPC_ABI_VERSION;
    s->ring->ring_bytes              = (uint32_t)sizeof(q4_ipc_ring_t);
    s->ring->ring_cap                = Q4_IPC_RING_CAP;
    s->ring->doorbell_mode           = Q4_DOORBELL_ADAPTIVE;
    s->ring->spin_iters_before_yield = 50000u;
    s->ring->requested_threads       = hvx ? hvx : 8u;
    s->ring->watchdog_max_pcycles    = (clk ? (uint64_t)clk : 2112ULL) * 1000000ULL;

    if (fastrpc_mmap(CDSP_DOMAIN_ID, s->ring_fd, rp, 0, Q4_HYP_AUD_RING_BYTES, FASTRPC_MAP_FD) != 0) {
        aud_cdsp_fastrpc_close(s);
        return NULL;
    }
    s->ring_mapped = true;

    int32_t mrc = -1;
    uint64 r_dva = 0ULL, r_dpa = 0ULL;
    if (q4_dsp_map_fd_va(s->dsp_h, s->ring_fd, &mrc, &r_dva, &r_dpa) != 0 || mrc != 0 ||
        r_dva == 0ULL || r_dva > 0x100000000ULL - (uint64_t)Q4_HYP_AUD_RING_BYTES) {
        if (mrc == 0) s->ring_va_mapped = true;
        aud_cdsp_fastrpc_close(s);
        return NULL;
    }
    s->ring_va_mapped = true;
    s->ring_dva       = (uint64_t)r_dva;
    aud_cdsp_dsb_osh();

    uint32_t act_w = 0u;
    if (q4_dsp_init_session(s->dsp_h, s->ring_dva, Q4_HYP_AUD_RING_BYTES,
                            s->ring->requested_threads, 0u, &act_w) != 0) {
        aud_cdsp_fastrpc_close(s);
        return NULL;
    }
    s->sess_init = true;

    /* 4. Live Q4_OP_PING verifying Q4_DSP_CAP_AUDIO_HMX_HYP + HMX + VTCM */
    q4_cmd_t pcmd;
    q4_cpl_t pcpl;
    memset(&pcmd, 0, sizeof(pcmd));
    memset(&pcpl, 0, sizeof(pcpl));
    pcmd.opcode = Q4_OP_PING;
    (void)pthread_mutex_lock(&s->mu);
    const int prc = aud_cdsp_ring_exec_locked(s, &pcmd, &pcpl);
    (void)pthread_mutex_unlock(&s->mu);

    const uint32_t live_vtcm = (pcpl.out_val[1] >= (uint64_t)Q4_HYP_VTCM_MIN_BYTES &&
                                pcpl.out_val[1] <= 0xFFFFFFFFULL)
                             ? (uint32_t)pcpl.out_val[1]
                             : vtcm;
    const bool has_hyp_cap = ((pcpl.flags & Q4_DSP_CAP_AUDIO_HMX_HYP) != 0u);
    const bool has_hmx     = (pcpl.out_val[3] != 0ULL || hmx > 0u);
    if (prc != Q4_OK || pcpl.status != Q4_OK || !has_hyp_cap || !has_hmx ||
        live_vtcm < Q4_HYP_VTCM_MIN_BYTES) {
        Q4_HYP_AUD_LOGW("CDSP PING lacks AUDIO_HMX_HYP (rc=%d flags=0x%x vtcm=%u hmx=%d); CPU fallback",
                        prc, pcpl.flags, live_vtcm, (int)has_hmx);
        aud_cdsp_fastrpc_close(s);
        return NULL;
    }

    s->vtcm_bytes = live_vtcm;
    s->iocoherent = aud_cdsp_probe_iocoherent_128b();
    Q4_HYP_AUD_LOGI("Live Hexagon CDSP Audio HMX ready (arch=0x%02x vtcm=%.1f MiB workers=%u iocoherent=%d)",
                    arch_hex, (double)live_vtcm / (1024.0 * 1024.0), act_w, (int)s->iocoherent);
    return s;
}

#endif /* __ANDROID__ && Q4_AUDIO_FASTRPC_DLOPEN && Q4_AUDIO_HAVE_DSP_STUB */

typedef struct hc_audio_live_rt_s {
    pthread_mutex_t             mu;
    pthread_cond_t              inflight_cv;
    uint32_t                    refs;
    uint32_t                    inflight_ops;
    bool                        active;
    bool                        closing;
    uint64_t                    gen;
    q4_hyp_host_coord_t         coord;
    q4_hyp_host_audio_bridge_t  bridge;
#if defined(__ANDROID__) && defined(Q4_AUDIO_FASTRPC_DLOPEN) && defined(Q4_AUDIO_HAVE_DSP_STUB)
    aud_cdsp_fastrpc_t         *cdsp;
#endif
    /* Injectable host test transport (NULL in production) */
    q4_hyp_host_submit_cmd_fn_t test_submit;
    void                       *test_ctx;
    uint32_t                    test_vtcm_bytes;
} hc_audio_live_rt_t;

static hc_audio_live_rt_t g_hc_audio_rt = {
    .mu           = PTHREAD_MUTEX_INITIALIZER,
    .inflight_cv  = PTHREAD_COND_INITIALIZER,
    .refs         = 0u,
    .inflight_ops = 0u,
    .active       = false,
    .closing      = false
};

void q4_hyp_host_audio_runtime_set_test_transport(q4_hyp_host_submit_cmd_fn_t submit_fn,
                                                  void *transport_ctx,
                                                  uint32_t vtcm_bytes) {
    (void)pthread_mutex_lock(&g_hc_audio_rt.mu);
    while (g_hc_audio_rt.closing) {
        (void)pthread_cond_wait(&g_hc_audio_rt.inflight_cv, &g_hc_audio_rt.mu);
    }
    g_hc_audio_rt.test_submit     = submit_fn;
    g_hc_audio_rt.test_ctx        = transport_ctx;
    g_hc_audio_rt.test_vtcm_bytes = (vtcm_bytes >= Q4_HYP_VTCM_MIN_BYTES)
                                  ? vtcm_bytes
                                  : Q4_HYP_VTCM_8MB_BYTES;
    (void)pthread_mutex_unlock(&g_hc_audio_rt.mu);
}

bool q4_hyp_host_audio_runtime_is_active(void) {
    (void)pthread_mutex_lock(&g_hc_audio_rt.mu);
    const bool act = (g_hc_audio_rt.active && !g_hc_audio_rt.closing);
    (void)pthread_mutex_unlock(&g_hc_audio_rt.mu);
    return act;
}

int q4_hyp_host_audio_runtime_acquire(void **out_bridge_ctx) {
    if (out_bridge_ctx) *out_bridge_ctx = NULL;
    if (!out_bridge_ctx) return Q4_HYP_ERR_ARG;

    (void)pthread_mutex_lock(&g_hc_audio_rt.mu);
    while (g_hc_audio_rt.closing) {
        (void)pthread_cond_wait(&g_hc_audio_rt.inflight_cv, &g_hc_audio_rt.mu);
    }
    if (g_hc_audio_rt.active) {
        if (g_hc_audio_rt.refs < UINT32_MAX) {
            g_hc_audio_rt.refs++;
        }
        *out_bridge_ctx = &g_hc_audio_rt.bridge;
        (void)pthread_mutex_unlock(&g_hc_audio_rt.mu);
        return Q4_HYP_OK;
    }

    q4_hyp_host_submit_cmd_fn_t submit_fn = NULL;
    void                       *tctx      = NULL;
    uint32_t                    vtcm_b    = 0u;
    void                      (*barge_cb)(void *, uint32_t) = NULL;

    if (g_hc_audio_rt.test_submit != NULL) {
        /* Verify live Q4_OP_PING capability handshake on injected transport */
        q4_cmd_t pcmd;
        q4_cpl_t pcpl;
        memset(&pcmd, 0, sizeof(pcmd));
        memset(&pcpl, 0, sizeof(pcpl));
        pcmd.opcode = Q4_OP_PING;
        const int prc = g_hc_audio_rt.test_submit(g_hc_audio_rt.test_ctx, &pcmd, &pcpl);
        if (prc != Q4_OK || pcpl.status != Q4_OK ||
            (pcpl.flags & Q4_DSP_CAP_AUDIO_HMX_HYP) == 0u) {
            (void)pthread_mutex_unlock(&g_hc_audio_rt.mu);
            return Q4_HYP_ERR_STATE;
        }
        submit_fn = g_hc_audio_rt.test_submit;
        tctx      = g_hc_audio_rt.test_ctx;
        vtcm_b    = g_hc_audio_rt.test_vtcm_bytes;
    }
#if defined(__ANDROID__) && defined(Q4_AUDIO_FASTRPC_DLOPEN) && defined(Q4_AUDIO_HAVE_DSP_STUB)
    else {
        aud_cdsp_fastrpc_t *cdsp = aud_cdsp_fastrpc_open();
        if (!cdsp) {
            (void)pthread_mutex_unlock(&g_hc_audio_rt.mu);
            return Q4_HYP_ERR_STATE;
        }
        g_hc_audio_rt.cdsp = cdsp;
        submit_fn          = aud_cdsp_submit_cmd;
        tctx               = cdsp;
        vtcm_b             = cdsp->vtcm_bytes;
        barge_cb           = aud_cdsp_barge_in_cb;
    }
#endif

    if (!submit_fn) {
        (void)pthread_mutex_unlock(&g_hc_audio_rt.mu);
        return Q4_HYP_ERR_STATE;
    }

    const int crc = q4_hyp_host_init(&g_hc_audio_rt.coord,
                                     (uintptr_t)Q4_HYP_ALIGN_HMX_CROUTON,
                                     vtcm_b, NULL, NULL, NULL, 2000u);
    if (crc != Q4_HYP_OK) {
#if defined(__ANDROID__) && defined(Q4_AUDIO_FASTRPC_DLOPEN) && defined(Q4_AUDIO_HAVE_DSP_STUB)
        if (g_hc_audio_rt.cdsp) {
            aud_cdsp_fastrpc_close(g_hc_audio_rt.cdsp);
            g_hc_audio_rt.cdsp = NULL;
        }
#endif
        (void)pthread_mutex_unlock(&g_hc_audio_rt.mu);
        return crc;
    }

    const int brc = q4_hyp_host_audio_bridge_init(&g_hc_audio_rt.bridge,
                                                  &g_hc_audio_rt.coord,
                                                  submit_fn, tctx,
                                                  0x564F4900u, 20u);
    if (brc != Q4_HYP_OK) {
        (void)q4_hyp_host_destroy(&g_hc_audio_rt.coord);
#if defined(__ANDROID__) && defined(Q4_AUDIO_FASTRPC_DLOPEN) && defined(Q4_AUDIO_HAVE_DSP_STUB)
        if (g_hc_audio_rt.cdsp) {
            aud_cdsp_fastrpc_close(g_hc_audio_rt.cdsp);
            g_hc_audio_rt.cdsp = NULL;
        }
#endif
        (void)pthread_mutex_unlock(&g_hc_audio_rt.mu);
        return brc;
    }
    g_hc_audio_rt.bridge.on_barge_in_cb = barge_cb;
    g_hc_audio_rt.active = true;
    g_hc_audio_rt.gen++;
    g_hc_audio_rt.refs   = 1u;
    *out_bridge_ctx      = &g_hc_audio_rt.bridge;
    (void)pthread_mutex_unlock(&g_hc_audio_rt.mu);
    return Q4_HYP_OK;
}

void q4_hyp_host_audio_runtime_release(void) {
    (void)pthread_mutex_lock(&g_hc_audio_rt.mu);
    if (!g_hc_audio_rt.active || g_hc_audio_rt.refs == 0u) {
        (void)pthread_mutex_unlock(&g_hc_audio_rt.mu);
        return;
    }
    g_hc_audio_rt.refs--;
    if (g_hc_audio_rt.refs > 0u) {
        (void)pthread_mutex_unlock(&g_hc_audio_rt.mu);
        return;
    }
    /* Block new op_enter() calls immediately and drain all active fused/bank ops before
     * tearing down coord, closing the CDSP FastRPC handle, or zeroing bridge (0 TOCTOU UAF). */
    g_hc_audio_rt.active  = false;
    g_hc_audio_rt.closing = true;
    while (g_hc_audio_rt.inflight_ops > 0u) {
        (void)pthread_cond_wait(&g_hc_audio_rt.inflight_cv, &g_hc_audio_rt.mu);
    }
    g_hc_audio_rt.gen++;
    g_hc_audio_rt.bridge.on_barge_in_cb = NULL;
    (void)q4_hyp_host_destroy(&g_hc_audio_rt.coord);
#if defined(__ANDROID__) && defined(Q4_AUDIO_FASTRPC_DLOPEN) && defined(Q4_AUDIO_HAVE_DSP_STUB)
    if (g_hc_audio_rt.cdsp) {
        aud_cdsp_fastrpc_close(g_hc_audio_rt.cdsp);
        g_hc_audio_rt.cdsp = NULL;
    }
#endif
    memset(&g_hc_audio_rt.bridge, 0, sizeof(g_hc_audio_rt.bridge));
    g_hc_audio_rt.closing = false;
    (void)pthread_cond_broadcast(&g_hc_audio_rt.inflight_cv);
    (void)pthread_mutex_unlock(&g_hc_audio_rt.mu);
}

static bool hc_audio_runtime_op_enter_any(void **out_bridge, uint64_t *out_gen) {
    if (out_bridge) *out_bridge = NULL;
    if (out_gen)    *out_gen    = 0ULL;
    (void)pthread_mutex_lock(&g_hc_audio_rt.mu);
    if (!g_hc_audio_rt.active || g_hc_audio_rt.closing || g_hc_audio_rt.refs == 0u ||
        g_hc_audio_rt.inflight_ops == UINT32_MAX) {
        (void)pthread_mutex_unlock(&g_hc_audio_rt.mu);
        return false;
    }
    g_hc_audio_rt.inflight_ops++;
    if (out_bridge) *out_bridge = (void *)&g_hc_audio_rt.bridge;
    if (out_gen)    *out_gen    = g_hc_audio_rt.gen;
    (void)pthread_mutex_unlock(&g_hc_audio_rt.mu);
    return true;
}

static bool hc_audio_runtime_op_enter(uint64_t expected_gen, const void *expected_bridge) {
    if (expected_gen == 0ULL || expected_bridge == NULL) return false;
    (void)pthread_mutex_lock(&g_hc_audio_rt.mu);
    if (!g_hc_audio_rt.active || g_hc_audio_rt.closing || g_hc_audio_rt.refs == 0u ||
        g_hc_audio_rt.gen != expected_gen ||
        (const void *)&g_hc_audio_rt.bridge != expected_bridge ||
        g_hc_audio_rt.inflight_ops == UINT32_MAX) {
        (void)pthread_mutex_unlock(&g_hc_audio_rt.mu);
        return false;
    }
    g_hc_audio_rt.inflight_ops++;
    (void)pthread_mutex_unlock(&g_hc_audio_rt.mu);
    return true;
}

static void hc_audio_runtime_op_exit(void) {
    (void)pthread_mutex_lock(&g_hc_audio_rt.mu);
    if (g_hc_audio_rt.inflight_ops > 0u) {
        g_hc_audio_rt.inflight_ops--;
        if (g_hc_audio_rt.inflight_ops == 0u) {
            (void)pthread_cond_broadcast(&g_hc_audio_rt.inflight_cv);
        }
    }
    (void)pthread_mutex_unlock(&g_hc_audio_rt.mu);
}

void *q4_hyp_host_audio_runtime_get_bridge(void) {
    (void)pthread_mutex_lock(&g_hc_audio_rt.mu);
    void *br = (g_hc_audio_rt.active && !g_hc_audio_rt.closing)
             ? (void *)&g_hc_audio_rt.bridge : NULL;
    (void)pthread_mutex_unlock(&g_hc_audio_rt.mu);
    return br;
}

bool q4_hyp_host_audio_runtime_is_iocoherent(void) {
    (void)pthread_mutex_lock(&g_hc_audio_rt.mu);
    bool coh = false;
#if defined(__ANDROID__) && defined(Q4_AUDIO_FASTRPC_DLOPEN) && defined(Q4_AUDIO_HAVE_DSP_STUB)
    if (g_hc_audio_rt.active && !g_hc_audio_rt.closing && g_hc_audio_rt.cdsp) {
        coh = g_hc_audio_rt.cdsp->iocoherent;
    }
#endif
    (void)pthread_mutex_unlock(&g_hc_audio_rt.mu);
    return coh;
}

/* =========================================================================
 * v4.2 Track 4.2-7: Persistent Pre-Croutonized DMA-BUF Weight & Scratch Bank
 *                   + Zero-Weight-Copy Fused Supertonic-3 Subgraph Dispatch
 * ========================================================================= */

#define Q4_HYP_AUD_BANK_MAX_BYTES (192u * 1024u * 1024u)

struct q4_hyp_audio_wgt_bank_s {
    q4_hyp_host_audio_bridge_t *bridge;
    uint64_t                    runtime_gen;
    uint8_t                    *host_ptr;
    uint64_t                    dsp_va;
    size_t                      cap_bytes;
    size_t                      used_bytes;
    bool                        is_dmabuf;
    bool                        iocoherent;
    int32_t                     dmabuf_fd;
    bool                        mapped_fastrpc;
    bool                        mapped_dsp_va;
    bool                        committed;
};

static _Atomic uint64_t g_hc_aud_bank_live     = 0ULL;
static _Atomic uint64_t g_hc_aud_bank_live_b   = 0ULL;
static _Atomic uint64_t g_hc_aud_bank_created  = 0ULL;
static _Atomic uint64_t g_hc_aud_bank_destroyed= 0ULL;

void q4_hyp_audio_wgt_bank_get_stats(q4_hyp_audio_bank_stats_t *out_stats) {
    if (!out_stats) return;
    out_stats->live_banks      = atomic_load_explicit(&g_hc_aud_bank_live, memory_order_acquire);
    out_stats->live_bytes      = atomic_load_explicit(&g_hc_aud_bank_live_b, memory_order_acquire);
    out_stats->total_created   = atomic_load_explicit(&g_hc_aud_bank_created, memory_order_acquire);
    out_stats->total_destroyed = atomic_load_explicit(&g_hc_aud_bank_destroyed, memory_order_acquire);
}

static inline float hc_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp5 = (h >> 10) & 0x1Fu;
    const uint32_t man  = h & 0x03FFu;
    uint32_t u = 0u;
    if (exp5 == 0x1Fu) {
        u = sign | 0x7F800000u | (man << 13);
    } else if (exp5 == 0u) {
        if (man == 0u) {
            u = sign;
        } else {
            const uint32_t scale_u = 0x33800000u; /* 2^-24 exact */
            float scale_f = 0.0f;
            memcpy(&scale_f, &scale_u, sizeof(scale_f));
            const float mag = (float)man * scale_f;
            return sign ? -mag : mag;
        }
    } else {
        u = sign | ((exp5 + 112u) << 23) | (man << 13);
    }
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float hc_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t hc_rd_u16(const uint8_t *p) {
    uint16_t v = 0u;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline float hc_rd_f32(const uint8_t *p) {
    float v = 0.0f;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline int8_t hc_round_clamp_i8(float v) {
    if (!isfinite(v)) return 0;
    if (v >= 127.0f)  return 127;
    if (v <= -127.0f) return -127;
    const int32_t q = (int32_t)(v + ((v >= 0.0f) ? 0.5f : -0.5f));
    if (q > 127)  return 127;
    if (q < -127) return -127;
    return (int8_t)q;
}

static inline uint32_t hc_clz32(uint32_t v) {
    if (v == 0u) return 32u;
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_clz(v);
#else
    uint32_t n = 0u;
    for (int b = 31; b >= 0; --b) {
        if ((v & (1u << (uint32_t)b)) != 0u) break;
        n++;
    }
    return n;
#endif
}

/* Bit-exact replica of dsp/q4_audio_hmx.c aud_pack_wgt_32x64_s8_acc_portable &
 * aud_fill_i8_bias_f32sc_portable so host pre-croutonized DMA-BUF banks match
 * Hexagon v81/v79/v85 HMX hardware natively with 0 online packing on DSP! */
static void hc_pack_crot_32x64_s8(const int8_t *src_32x64,
                                  uint8_t *dst_2k,
                                  int32_t sum_32[32],
                                  uint32_t l1_32[32]) {
    for (uint32_t k4 = 0u; k4 < 16u; ++k4) {
        for (uint32_t c = 0u; c < 32u; ++c) {
            const int8_t *s = src_32x64 + c * 64u + k4 * 4u;
            uint8_t *d      = dst_2k + k4 * 128u + c * 4u;
            for (uint32_t b = 0u; b < 4u; ++b) {
                const int8_t v = s[b];
                d[b] = (uint8_t)v;
                sum_32[c] += (int32_t)v;
                l1_32[c]  += (uint32_t)((v < 0) ? -(int32_t)v : (int32_t)v);
            }
        }
    }
}

static void hc_fill_i8_bias_f32sc(uint32_t *dst_256b,
                                  const int32_t sum_32[32],
                                  const uint32_t l1_32[32],
                                  float sc_eff_32[32],
                                  const float sc_f32_32[32]) {
    for (uint32_t c = 0u; c < 32u; ++c) {
        const uint32_t mag  = l1_32[c] << 7;
        const int32_t  clz  = (int32_t)hc_clz32(mag);
        const int32_t  rawp = 17 - clz;
        const uint32_t p    = (rawp > 0) ? (uint32_t)rawp : 0u;
        const uint32_t expw = (16u - p) << 10;
        const uint32_t hr   = (1u << p) >> 1;
        const int32_t  sh   = (int32_t)((uint32_t)sum_32[c] << 7);
        const uint32_t ib   = (32768u << p) + hr - (uint32_t)sh;
        dst_256b[c]         = expw;
        dst_256b[32u + c]   = ib;

        const uint32_t pow2_u = 0x3F800000u + (p << 23);
        float pow2_f = 1.0f;
        memcpy(&pow2_f, &pow2_u, sizeof(pow2_f));
        sc_eff_32[c] = sc_f32_32[c] * pow2_f;
    }
}

static int hc_audio_wgt_bank_create_ex(void *bridge_ctx,
                                       uint64_t pinned_gen,
                                       bool caller_holds_rt_pin,
                                       size_t capacity_bytes,
                                       q4_hyp_audio_wgt_bank_t **out_bank) {
    if (out_bank) *out_bank = NULL;
    if (!out_bank || capacity_bytes == 0u || capacity_bytes > Q4_HYP_AUD_BANK_MAX_BYTES) {
        return Q4_HYP_ERR_ARG;
    }
    const size_t cap_4k = (capacity_bytes + 4095u) & ~(size_t)4095u;
    if (cap_4k == 0u || cap_4k > Q4_HYP_AUD_BANK_MAX_BYTES) return Q4_HYP_ERR_ARG;

    const bool is_singleton = (bridge_ctx == (void *)&g_hc_audio_rt.bridge);
    bool need_rt_exit = false;
    uint64_t rt_gen = 0ULL;
    if (is_singleton) {
        if (caller_holds_rt_pin) {
            if (pinned_gen == 0ULL) return Q4_HYP_ERR_STATE;
            rt_gen = pinned_gen;
        } else {
            void *live_br = NULL;
            if (!hc_audio_runtime_op_enter_any(&live_br, &rt_gen) || live_br != bridge_ctx) {
                return Q4_HYP_ERR_STATE;
            }
            need_rt_exit = true;
        }
    }

    q4_hyp_audio_wgt_bank_t *bank = (q4_hyp_audio_wgt_bank_t *)calloc(1u, sizeof(*bank));
    if (!bank) {
        if (need_rt_exit) hc_audio_runtime_op_exit();
        return Q4_HYP_ERR_OOM;
    }
    bank->bridge      = (q4_hyp_host_audio_bridge_t *)bridge_ctx;
    bank->runtime_gen = rt_gen;
    bank->cap_bytes   = cap_4k;
    bank->dmabuf_fd   = -1;

#if defined(__ANDROID__) && defined(Q4_AUDIO_FASTRPC_DLOPEN) && defined(Q4_AUDIO_HAVE_DSP_STUB)
    if (bank->bridge && bank->bridge->submit_cmd == aud_cdsp_submit_cmd &&
        bank->bridge->transport_ctx != NULL) {
        aud_cdsp_fastrpc_t *s = (aud_cdsp_fastrpc_t *)bank->bridge->transport_ctx;
        void *p = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, cap_4k);
        if (!p) {
            free(bank);
            if (need_rt_exit) hc_audio_runtime_op_exit();
            return Q4_HYP_ERR_OOM;
        }
        int32_t fd = rpcmem_to_fd(p);
        if (fd < 0) {
            rpcmem_free(p);
            free(bank);
            if (need_rt_exit) hc_audio_runtime_op_exit();
            return Q4_HYP_ERR_OOM;
        }
        if (fastrpc_mmap(CDSP_DOMAIN_ID, fd, p, 0, cap_4k, FASTRPC_MAP_FD) != 0) {
            rpcmem_free(p);
            free(bank);
            if (need_rt_exit) hc_audio_runtime_op_exit();
            return Q4_HYP_ERR_STATE;
        }
        (void)pthread_mutex_lock(&s->mu);
        int32_t mrc = -1;
        uint64 dva = 0ULL, dpa = 0ULL;
        const int map_rc = q4_dsp_map_fd_va(s->dsp_h, fd, &mrc, &dva, &dpa);
        (void)pthread_mutex_unlock(&s->mu);
        if (map_rc != 0 || mrc != 0 || dva == 0ULL ||
            dva > 0x100000000ULL - (uint64_t)cap_4k) {
            if (mrc == 0) {
                (void)pthread_mutex_lock(&s->mu);
                int32_t urc = 0;
                (void)q4_dsp_unmap_fd_va(s->dsp_h, fd, &urc);
                (void)pthread_mutex_unlock(&s->mu);
            }
            (void)fastrpc_munmap(CDSP_DOMAIN_ID, fd, p, cap_4k);
            rpcmem_free(p);
            free(bank);
            if (need_rt_exit) hc_audio_runtime_op_exit();
            return Q4_HYP_ERR_STATE;
        }
        bank->host_ptr       = (uint8_t *)p;
        bank->dsp_va         = (uint64_t)dva;
        bank->is_dmabuf      = true;
        bank->iocoherent     = s->iocoherent;
        bank->dmabuf_fd      = fd;
        bank->mapped_fastrpc = true;
        bank->mapped_dsp_va  = true;
    } else
#endif
    {
        void *p = NULL;
        if (posix_memalign(&p, 2048u, cap_4k) != 0 || !p) {
            free(bank);
            if (need_rt_exit) hc_audio_runtime_op_exit();
            return Q4_HYP_ERR_OOM;
        }
        memset(p, 0, cap_4k);
        bank->host_ptr   = (uint8_t *)p;
        bank->dsp_va     = (uint64_t)(uintptr_t)p;
        bank->is_dmabuf  = false;
        bank->iocoherent = false;
    }

    if (need_rt_exit) hc_audio_runtime_op_exit();
    atomic_fetch_add_explicit(&g_hc_aud_bank_live, 1ULL, memory_order_acq_rel);
    atomic_fetch_add_explicit(&g_hc_aud_bank_live_b, (uint64_t)cap_4k, memory_order_acq_rel);
    atomic_fetch_add_explicit(&g_hc_aud_bank_created, 1ULL, memory_order_relaxed);
    *out_bank = bank;
    return Q4_HYP_OK;
}

int q4_hyp_audio_wgt_bank_create(void *bridge_ctx,
                                 size_t capacity_bytes,
                                 q4_hyp_audio_wgt_bank_t **out_bank) {
    return hc_audio_wgt_bank_create_ex(bridge_ctx, 0ULL, false, capacity_bytes, out_bank);
}

static void hc_audio_wgt_bank_destroy_ex(q4_hyp_audio_wgt_bank_t *bank,
                                         uint64_t pinned_gen,
                                         bool caller_holds_rt_pin) {
    if (!bank) return;
    const size_t cap = bank->cap_bytes;
#if defined(__ANDROID__) && defined(Q4_AUDIO_FASTRPC_DLOPEN) && defined(Q4_AUDIO_HAVE_DSP_STUB)
    if (bank->is_dmabuf) {
        if (bank->mapped_dsp_va && bank->dmabuf_fd >= 0 && bank->bridge != NULL) {
            bool need_rt_exit = false;
            bool can_unmap_dsp = false;
            if (bank->bridge == &g_hc_audio_rt.bridge) {
                if (caller_holds_rt_pin) {
                    can_unmap_dsp = (bank->runtime_gen != 0ULL && bank->runtime_gen == pinned_gen);
                } else if (hc_audio_runtime_op_enter(bank->runtime_gen, (const void *)bank->bridge)) {
                    can_unmap_dsp = true;
                    need_rt_exit  = true;
                }
            } else {
                can_unmap_dsp = true;
            }
            if (can_unmap_dsp && bank->bridge->submit_cmd == aud_cdsp_submit_cmd &&
                bank->bridge->transport_ctx != NULL) {
                aud_cdsp_fastrpc_t *s = (aud_cdsp_fastrpc_t *)bank->bridge->transport_ctx;
                if (s->dsp_open) {
                    (void)pthread_mutex_lock(&s->mu);
                    int32_t urc = 0;
                    (void)q4_dsp_unmap_fd_va(s->dsp_h, bank->dmabuf_fd, &urc);
                    (void)pthread_mutex_unlock(&s->mu);
                }
            }
            if (need_rt_exit) hc_audio_runtime_op_exit();
            bank->mapped_dsp_va = false;
        }
        if (bank->mapped_fastrpc && bank->host_ptr && bank->dmabuf_fd >= 0) {
            (void)fastrpc_munmap(CDSP_DOMAIN_ID, bank->dmabuf_fd, bank->host_ptr, bank->cap_bytes);
            bank->mapped_fastrpc = false;
        }
        if (bank->host_ptr) {
            rpcmem_free(bank->host_ptr);
            bank->host_ptr = NULL;
        }
    } else
#else
    (void)pinned_gen;
    (void)caller_holds_rt_pin;
#endif
    {
        free(bank->host_ptr);
        bank->host_ptr = NULL;
    }
    free(bank);
    atomic_fetch_sub_explicit(&g_hc_aud_bank_live, 1ULL, memory_order_acq_rel);
    atomic_fetch_sub_explicit(&g_hc_aud_bank_live_b, (uint64_t)cap, memory_order_acq_rel);
    atomic_fetch_add_explicit(&g_hc_aud_bank_destroyed, 1ULL, memory_order_relaxed);
}

void q4_hyp_audio_wgt_bank_destroy(q4_hyp_audio_wgt_bank_t *bank) {
    hc_audio_wgt_bank_destroy_ex(bank, 0ULL, false);
}

void q4_hyp_audio_wgt_bank_reset(q4_hyp_audio_wgt_bank_t *bank) {
    if (!bank) return;
    bank->used_bytes = 0u;
    bank->committed  = false;
}

void *q4_hyp_audio_wgt_bank_alloc(q4_hyp_audio_wgt_bank_t *bank,
                                  size_t bytes,
                                  size_t align,
                                  uint64_t *out_dsp_va) {
    if (out_dsp_va) *out_dsp_va = 0ULL;
    if (!bank || !bank->host_ptr || bytes == 0u) return NULL;
    if (align < 16u) align = 16u;
    if ((align & (align - 1u)) != 0u) return NULL;
    if (bank->used_bytes > SIZE_MAX - (align - 1u)) return NULL;
    const size_t off = (bank->used_bytes + (align - 1u)) & ~(align - 1u);
    if (bytes > bank->cap_bytes || off > bank->cap_bytes - bytes) return NULL;
    bank->used_bytes = off + bytes;
    if (out_dsp_va) *out_dsp_va = bank->dsp_va + (uint64_t)off;
    return bank->host_ptr + off;
}

uint64_t q4_hyp_audio_wgt_bank_copy(q4_hyp_audio_wgt_bank_t *bank,
                                    const void *src,
                                    size_t bytes,
                                    size_t align) {
    if (!bank || !src || bytes == 0u) return 0ULL;
    uint64_t dva = 0ULL;
    void *dst = q4_hyp_audio_wgt_bank_alloc(bank, bytes, align, &dva);
    if (!dst) return 0ULL;
    memcpy(dst, src, bytes);
    return dva;
}

int q4_hyp_audio_wgt_bank_pack_mat(q4_hyp_audio_wgt_bank_t *bank,
                                   const uint8_t *raw_w,
                                   uint32_t qtype,
                                   uint32_t N,
                                   uint32_t K,
                                   uint32_t k_chunk,
                                   const float *f_bias_opt,
                                   q4_audio_precrot_mat_t *out_mat) {
    if (!bank || !raw_w || !out_mat || N == 0u || (N & 63u) != 0u ||
        K == 0u || k_chunk < 64u || k_chunk > 1024u || (k_chunk & 63u) != 0u ||
        (K % k_chunk) != 0u) {
        return Q4_HYP_ERR_ARG;
    }
    if (qtype != 0u && qtype != 1u && qtype != 2u && qtype != 3u && qtype != 4u) {
        return Q4_HYP_ERR_ARG;
    }

    const uint32_t n_tiles  = N >> 6;
    const uint32_t n_chunks = K / k_chunk;
    const uint32_t g64_pc   = k_chunk >> 6;
    const size_t   crot_b   = (size_t)N * (size_t)K;
    const size_t   bias_b   = (size_t)n_tiles * (size_t)n_chunks * 512u;
    const size_t   sc_b     = (size_t)n_tiles * (size_t)n_chunks * 64u * sizeof(float);

    uint64_t crot_va = 0ULL, bias_va = 0ULL, sc_va = 0ULL, fb_va = 0ULL;
    uint8_t  *crot_buf = (uint8_t  *)q4_hyp_audio_wgt_bank_alloc(bank, crot_b, 2048u, &crot_va);
    uint32_t *bias_buf = (uint32_t *)q4_hyp_audio_wgt_bank_alloc(bank, bias_b,  256u, &bias_va);
    float    *sc_buf   = (float    *)q4_hyp_audio_wgt_bank_alloc(bank, sc_b,    128u, &sc_va);
    if (!crot_buf || !bias_buf || !sc_buf) return Q4_HYP_ERR_OOM;

    if (f_bias_opt) {
        fb_va = q4_hyp_audio_wgt_bank_copy(bank, f_bias_opt, (size_t)N * sizeof(float), 128u);
        if (fb_va == 0ULL) return Q4_HYP_ERR_OOM;
    }

    const size_t rstride = hc_audio_wgt_row_bytes(qtype, K);
    const uint32_t blk_b = (qtype == 2u) ? 34u : 18u;
    const uint32_t nb_row = K >> 5;
    if (rstride == 0u) return Q4_HYP_ERR_ARG;

    int8_t   blk32x64[32u * 64u];
    int32_t  sum_32[32];
    uint32_t l1_32[32];
    float    row_sc[32];

    for (uint32_t t = 0u; t < n_tiles; ++t) {
        for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
            const uint32_t k0 = ch * k_chunk;
            const size_t tc   = (size_t)t * n_chunks + ch;
            uint8_t  *tcrot   = crot_buf + tc * ((size_t)k_chunk * 64u);
            uint32_t *tbias   = bias_buf + tc * 128u;
            float    *tsc     = sc_buf   + tc * 64u;

            for (uint32_t half = 0u; half < 2u; ++half) {
                const uint32_t r0 = t * 64u + half * 32u;
                uint8_t *hcrot = tcrot + (size_t)half * ((size_t)k_chunk * 32u);

                /* Step 1: Per-row scale across this k_chunk */
                for (uint32_t r = 0u; r < 32u; ++r) {
                    const uint32_t row = r0 + r;
                    if (qtype == 2u || qtype == 3u) {
                        const uint32_t b0 = k0 >> 5;
                        const uint32_t b1 = (k0 + k_chunk) >> 5;
                        float dmax = 0.0f;
                        for (uint32_t b = b0; b < b1; ++b) {
                            const uint8_t *bp = raw_w + ((size_t)row * nb_row + b) * blk_b;
                            const float d = fabsf(hc_f16_to_f32(hc_rd_u16(bp)));
                            if (d > dmax) dmax = d;
                        }
                        row_sc[r] = (qtype == 3u) ? (dmax / 15.0f) : dmax;
                    } else {
                        const uint8_t *rp = raw_w + (size_t)row * rstride;
                        float amax = 0.0f;
                        for (uint32_t kk = k0; kk < k0 + k_chunk; ++kk) {
                            float v = 0.0f;
                            if (qtype == 0u)      v = hc_rd_f32(rp + (size_t)kk * 4u);
                            else if (qtype == 1u) v = hc_f16_to_f32(hc_rd_u16(rp + (size_t)kk * 2u));
                            else                  v = hc_bf16_to_f32(hc_rd_u16(rp + (size_t)kk * 2u));
                            const float av = fabsf(v);
                            if (isfinite(av) && av > amax) amax = av;
                        }
                        row_sc[r] = amax / 127.0f;
                    }
                }

                memset(sum_32, 0, sizeof(sum_32));
                memset(l1_32,  0, sizeof(l1_32));

                /* Step 2: Pack 32x64 sub-blocks into native HMX int8 crotons */
                for (uint32_t g = 0u; g < g64_pc; ++g) {
                    const uint32_t gk0 = k0 + g * 64u;
                    const uint32_t kb  = gk0 >> 5;
                    for (uint32_t r = 0u; r < 32u; ++r) {
                        const uint32_t row = r0 + r;
                        const float inv_sc = (isfinite(row_sc[r]) && row_sc[r] >= 1.0e-30f)
                                           ? (1.0f / row_sc[r]) : 0.0f;
                        int8_t *dst_r = blk32x64 + r * 64u;

                        if (qtype == 2u || qtype == 3u) {
                            for (uint32_t sb = 0u; sb < 2u; ++sb) {
                                const uint8_t *bp = raw_w + ((size_t)row * nb_row + kb + sb) * blk_b;
                                const float d = hc_f16_to_f32(hc_rd_u16(bp));
                                const float ratio = d * inv_sc;
                                int8_t *dst_sb = dst_r + sb * 32u;
                                if (qtype == 2u) {
                                    const int8_t *qs = (const int8_t *)(bp + 2u);
                                    if (fabsf(ratio - 1.0f) < 1e-6f) {
                                        memcpy(dst_sb, qs, 32u);
                                    } else if (fabsf(ratio + 1.0f) < 1e-6f) {
                                        for (uint32_t j = 0u; j < 32u; ++j) {
                                            int32_t v = -(int32_t)qs[j];
                                            if (v > 127) v = 127;
                                            dst_sb[j] = (int8_t)v;
                                        }
                                    } else {
                                        for (uint32_t j = 0u; j < 32u; ++j) {
                                            dst_sb[j] = hc_round_clamp_i8((float)qs[j] * ratio);
                                        }
                                    }
                                } else {
                                    const uint8_t *qs = bp + 2u;
                                    for (uint32_t j = 0u; j < 16u; ++j) {
                                        const int32_t q_lo = (int32_t)(qs[j] & 0x0Fu) - 8;
                                        const int32_t q_hi = (int32_t)(qs[j] >> 4) - 8;
                                        dst_sb[j]       = hc_round_clamp_i8((float)q_lo * ratio);
                                        dst_sb[j + 16u] = hc_round_clamp_i8((float)q_hi * ratio);
                                    }
                                }
                            }
                        } else {
                            const uint8_t *rp = raw_w + (size_t)row * rstride;
                            for (uint32_t j = 0u; j < 64u; ++j) {
                                const uint32_t kk = gk0 + j;
                                float v = 0.0f;
                                if (qtype == 0u)      v = hc_rd_f32(rp + (size_t)kk * 4u);
                                else if (qtype == 1u) v = hc_f16_to_f32(hc_rd_u16(rp + (size_t)kk * 2u));
                                else                  v = hc_bf16_to_f32(hc_rd_u16(rp + (size_t)kk * 2u));
                                dst_r[j] = hc_round_clamp_i8(v * inv_sc);
                            }
                        }
                    }
                    hc_pack_crot_32x64_s8(blk32x64, hcrot + (size_t)g * 2048u, sum_32, l1_32);
                }

                hc_fill_i8_bias_f32sc(tbias + (size_t)half * 64u, sum_32, l1_32,
                                      tsc + (size_t)half * 32u, row_sc);
            }
        }
    }

    memset(out_mat, 0, sizeof(*out_mat));
    out_mat->crot_va   = crot_va;
    out_mat->bias_va   = bias_va;
    out_mat->sc_va     = sc_va;
    out_mat->n         = N;
    out_mat->k         = K;
    out_mat->k_chunk   = k_chunk;
    out_mat->qtype     = qtype;
    out_mat->f_bias_va = fb_va;
    return Q4_HYP_OK;
}

static void aud_wgt_bank_cpu_write_begin(q4_hyp_audio_wgt_bank_t *bank) {
    if (!bank) return;
#if defined(__ANDROID__) && defined(Q4_AUDIO_FASTRPC_DLOPEN) && defined(Q4_AUDIO_HAVE_DSP_STUB)
    if (bank->is_dmabuf && bank->dmabuf_fd >= 0 && !bank->iocoherent) {
#if defined(Q4_HYP_HAVE_DMABUF_IOCTL) && defined(DMA_BUF_SYNC_START)
        aud_cdsp_dmabuf_sync(bank->dmabuf_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
#endif
    }
#endif
}

static void aud_wgt_bank_cpu_write_end(q4_hyp_audio_wgt_bank_t *bank) {
    if (!bank) return;
#if defined(__ANDROID__) && defined(Q4_AUDIO_FASTRPC_DLOPEN) && defined(Q4_AUDIO_HAVE_DSP_STUB)
    if (bank->is_dmabuf && bank->dmabuf_fd >= 0) {
        if (!bank->iocoherent) {
#if defined(Q4_HYP_HAVE_DMABUF_IOCTL) && defined(DMA_BUF_SYNC_END)
            aud_cdsp_dmabuf_sync(bank->dmabuf_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
#endif
        }
        aud_cdsp_dsb_osh();
    }
#endif
}

static void aud_wgt_bank_cpu_read_begin(q4_hyp_audio_wgt_bank_t *bank) {
    if (!bank) return;
#if defined(__ANDROID__) && defined(Q4_AUDIO_FASTRPC_DLOPEN) && defined(Q4_AUDIO_HAVE_DSP_STUB)
    if (bank->is_dmabuf && bank->dmabuf_fd >= 0) {
        aud_cdsp_dsb_osh();
        if (!bank->iocoherent) {
#if defined(Q4_HYP_HAVE_DMABUF_IOCTL) && defined(DMA_BUF_SYNC_START)
            aud_cdsp_dmabuf_sync(bank->dmabuf_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
#endif
        }
    }
#endif
}

static void aud_wgt_bank_cpu_read_end(q4_hyp_audio_wgt_bank_t *bank) {
    if (!bank) return;
#if defined(__ANDROID__) && defined(Q4_AUDIO_FASTRPC_DLOPEN) && defined(Q4_AUDIO_HAVE_DSP_STUB)
    if (bank->is_dmabuf && bank->dmabuf_fd >= 0) {
        if (!bank->iocoherent) {
#if defined(Q4_HYP_HAVE_DMABUF_IOCTL) && defined(DMA_BUF_SYNC_END)
            aud_cdsp_dmabuf_sync(bank->dmabuf_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
#endif
        }
        aud_cdsp_dsb_osh();
    }
#endif
}

void q4_hyp_audio_wgt_bank_sync_to_dsp(q4_hyp_audio_wgt_bank_t *bank) {
    aud_wgt_bank_cpu_write_end(bank);
}

void q4_hyp_audio_wgt_bank_sync_from_dsp(q4_hyp_audio_wgt_bank_t *bank) {
    aud_wgt_bank_cpu_read_begin(bank);
    aud_wgt_bank_cpu_read_end(bank);
}

static int hc_audio_wgt_bank_commit_ex(q4_hyp_audio_wgt_bank_t *bank,
                                       uint64_t pinned_gen,
                                       bool caller_holds_rt_pin) {
    if (!bank || !bank->host_ptr || bank->used_bytes == 0u) return Q4_HYP_ERR_ARG;
    q4_hyp_audio_wgt_bank_sync_to_dsp(bank);
#if defined(__ANDROID__) && defined(Q4_AUDIO_FASTRPC_DLOPEN) && defined(Q4_AUDIO_HAVE_DSP_STUB)
    /* 1-shot CDSP L2 invalidation of the static persistent weight bank so subsequent
     * VE & Vocoder subgraphs never re-invalidate 94+ MiB of read-only weights! */
    if (bank->is_dmabuf && bank->bridge != NULL) {
        bool need_rt_exit = false;
        if (bank->bridge == &g_hc_audio_rt.bridge) {
            if (caller_holds_rt_pin) {
                if (bank->runtime_gen == 0ULL || bank->runtime_gen != pinned_gen) {
                    return Q4_HYP_ERR_STATE;
                }
            } else {
                if (!hc_audio_runtime_op_enter(bank->runtime_gen, (const void *)bank->bridge)) {
                    return Q4_HYP_ERR_STATE;
                }
                need_rt_exit = true;
            }
        }
        int commit_rc = Q4_HYP_OK;
        if (bank->bridge->submit_cmd == aud_cdsp_submit_cmd) {
            q4_cmd_t cmd;
            q4_cpl_t cpl;
            memset(&cmd, 0, sizeof(cmd));
            memset(&cpl, 0, sizeof(cpl));
            cmd.opcode    = Q4_OP_AUDIO_HYP_CTRL;
            cmd.arg[0]    = Q4_AUD_HYP_ACT_DCACHE_INV;
            cmd.arg[1]    = (uint64_t)bank->used_bytes;
            cmd.aux_vaddr = bank->dsp_va;
            const int rc  = bank->bridge->submit_cmd(bank->bridge->transport_ctx, &cmd, &cpl);
            if (rc != Q4_OK || cpl.status != Q4_OK) commit_rc = Q4_HYP_ERR_STATE;
        }
        if (need_rt_exit) hc_audio_runtime_op_exit();
        if (commit_rc != Q4_HYP_OK) return commit_rc;
    }
#else
    (void)pinned_gen;
    (void)caller_holds_rt_pin;
#endif
    bank->committed = true;
    return Q4_HYP_OK;
}

int q4_hyp_audio_wgt_bank_commit(q4_hyp_audio_wgt_bank_t *bank) {
    return hc_audio_wgt_bank_commit_ex(bank, 0ULL, false);
}

size_t q4_hyp_audio_wgt_bank_used_bytes(const q4_hyp_audio_wgt_bank_t *bank) {
    return bank ? bank->used_bytes : 0u;
}

size_t q4_hyp_audio_wgt_bank_capacity_bytes(const q4_hyp_audio_wgt_bank_t *bank) {
    return bank ? bank->cap_bytes : 0u;
}

int q4_hyp_host_audio_bridge_gemm_precrot(void *ctx,
                                          uint32_t domain,
                                          uint64_t x_dsp_va,
                                          uint64_t mat_dsp_va,
                                          uint64_t bias_dsp_va_opt,
                                          uint64_t y_dsp_va,
                                          uint32_t M,
                                          uint32_t N,
                                          uint32_t K,
                                          uint32_t post_op,
                                          float post_param,
                                          const _Atomic bool *abort_opt) {
    q4_hyp_host_audio_bridge_t *br = (q4_hyp_host_audio_bridge_t *)ctx;
    if (!br || x_dsp_va == 0ULL || mat_dsp_va == 0ULL || y_dsp_va == 0ULL ||
        M == 0u || N == 0u || K == 0u) {
        return Q4_HYP_BRIDGE_UNAVAIL;
    }
    q4_audio_hmx_op_desc_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.op         = Q4_AUD_HMX_OP_GEMM_PRECROT;
    desc.model_kind = domain;
    desc.m          = M;
    desc.n          = N;
    desc.k          = K;
    desc.param0     = post_op;
    desc.fparam0    = post_param;
    desc.a_vaddr    = x_dsp_va;
    desc.b_vaddr    = mat_dsp_va;
    desc.c_vaddr    = bias_dsp_va_opt;
    desc.out_vaddr  = y_dsp_va;
    return hc_bridge_exec_desc(br, domain, &desc, abort_opt);
}

int q4_hyp_host_audio_bridge_st3_convstack(void *ctx,
                                           uint64_t desc_dsp_va,
                                           uint64_t x_inout_dsp_va,
                                           const _Atomic bool *abort_opt) {
    q4_hyp_host_audio_bridge_t *br = (q4_hyp_host_audio_bridge_t *)ctx;
    if (!br || desc_dsp_va == 0ULL || x_inout_dsp_va == 0ULL) return Q4_HYP_BRIDGE_UNAVAIL;
    q4_audio_hmx_op_desc_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.op         = Q4_AUD_HMX_OP_ST3_CONVSTACK;
    desc.model_kind = (uint32_t)Q4_HYP_MOD_AUDIO_TTS;
    desc.a_vaddr    = desc_dsp_va;
    desc.out_vaddr  = x_inout_dsp_va;
    return hc_bridge_exec_desc(br, (uint32_t)Q4_HYP_MOD_AUDIO_TTS, &desc, abort_opt);
}

int q4_hyp_host_audio_bridge_st3_vocoder(void *ctx,
                                         uint64_t desc_dsp_va,
                                         uint64_t pcm_out_dsp_va,
                                         const _Atomic bool *abort_opt) {
    q4_hyp_host_audio_bridge_t *br = (q4_hyp_host_audio_bridge_t *)ctx;
    if (!br || desc_dsp_va == 0ULL || pcm_out_dsp_va == 0ULL) return Q4_HYP_BRIDGE_UNAVAIL;
    q4_audio_hmx_op_desc_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.op         = Q4_AUD_HMX_OP_ST3_VOCODER;
    desc.model_kind = (uint32_t)Q4_HYP_MOD_AUDIO_TTS;
    desc.a_vaddr    = desc_dsp_va;
    desc.out_vaddr  = pcm_out_dsp_va;
    return hc_bridge_exec_desc(br, (uint32_t)Q4_HYP_MOD_AUDIO_TTS, &desc, abort_opt);
}

int q4_hyp_host_audio_bridge_st3_ve_step(void *ctx,
                                         uint64_t desc_dsp_va,
                                         uint64_t xt_inout_dsp_va,
                                         const _Atomic bool *abort_opt) {
    q4_hyp_host_audio_bridge_t *br = (q4_hyp_host_audio_bridge_t *)ctx;
    if (!br || desc_dsp_va == 0ULL || xt_inout_dsp_va == 0ULL) return Q4_HYP_BRIDGE_UNAVAIL;
    q4_audio_hmx_op_desc_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.op         = Q4_AUD_HMX_OP_ST3_VE_STEP;
    desc.model_kind = (uint32_t)Q4_HYP_MOD_AUDIO_TTS;
    desc.a_vaddr    = desc_dsp_va;
    desc.out_vaddr  = xt_inout_dsp_va;
    return hc_bridge_exec_desc(br, (uint32_t)Q4_HYP_MOD_AUDIO_TTS, &desc, abort_opt);
}

/* =========================================================================
 * v4.2 Track 4.2-7: Supertonic-3 Persistent-Bank Fused Subgraph Session
 *                   (Implements src_audio/q4_st3_npu_abi.h)
 * ========================================================================= */

#define Q4_ST3_NPU_SCRATCH_MAX_BYTES (64u * 1024u * 1024u)

typedef struct q4_st3_npu_session_s {
    void                    *bridge;
    uint64_t                 runtime_gen;
    q4_hyp_audio_wgt_bank_t *wgt_bank;
    q4_hyp_audio_wgt_bank_t *scratch_bank;

    /* Cached geometry */
    uint32_t c_lat;
    uint32_t ve_dim;
    uint32_t ve_inter;
    uint32_t ve_n_blocks;
    uint32_t ve_tattn_heads;
    uint32_t ve_tattn_units;
    uint32_t ve_sattn_heads;
    uint32_t ve_sattn_units;
    uint32_t ve_last_layers;
    uint32_t proj_in_qtype;
    uint32_t proj_out_qtype;

    uint32_t voc_dim;
    uint32_t voc_inter;
    uint32_t voc_conv_layers;
    uint32_t voc_head1_k;
    uint32_t voc_head_hdim;
    uint32_t base_chunk_size;
    float    voc_head_prelu;

    /* Pre-mapped DSP VAs inside wgt_bank */
    uint64_t ve_proj_in_va;
    uint64_t ve_proj_out_va;
    uint64_t ve_blocks_va;
    uint64_t ve_last_va;

    uint64_t voc_layers_va;
    uint64_t voc_bn_sc_va;
    uint64_t voc_bn_sh_va;
    q4_audio_precrot_mat_t voc_head1_w;
    q4_audio_precrot_mat_t voc_head2_w;
} q4_st3_npu_session_t;

static size_t st3_npu_mat_bank_bytes(uint32_t N, uint32_t K, uint32_t k_chunk, bool has_bias) {
    const size_t n_tiles  = (size_t)(N >> 6);
    const size_t n_chunks = (size_t)(K / k_chunk);
    size_t b = (size_t)N * (size_t)K + 2048u;
    b += n_tiles * n_chunks * 512u + 256u;
    b += n_tiles * n_chunks * 64u * sizeof(float) + 128u;
    if (has_bias) b += (size_t)N * sizeof(float) + 128u;
    return b;
}

static size_t st3_npu_conv_bank_bytes(const q4_st3_npu_conv_view_t *cv) {
    size_t b = (size_t)cv->kernel_k * (size_t)cv->dim * sizeof(float) + 128u;
    b += 4u * ((size_t)cv->dim * sizeof(float) + 128u);
    b += st3_npu_mat_bank_bytes(cv->inter, cv->dim, 64u, cv->pw1_b != NULL);
    b += st3_npu_mat_bank_bytes(cv->dim, cv->inter, 64u, cv->pw2_b != NULL);
    return b;
}

static bool st3_npu_conv_view_valid(const q4_st3_npu_conv_view_t *cv) {
    if (!cv || !cv->dw_kc || !cv->dw_b || !cv->norm_w || !cv->norm_b || !cv->gamma ||
        !cv->pw1_w.data || !cv->pw2_w.data ||
        cv->dim == 0u || (cv->dim & 63u) != 0u ||
        cv->inter == 0u || (cv->inter & 63u) != 0u ||
        cv->kernel_k == 0u || cv->dilation == 0u ||
        cv->pw1_w.rows != cv->inter || cv->pw1_w.cols != cv->dim ||
        cv->pw2_w.rows != cv->dim   || cv->pw2_w.cols != cv->inter) {
        return false;
    }
    return true;
}

static int st3_npu_pack_conv_layer(q4_hyp_audio_wgt_bank_t *bank,
                                   const q4_st3_npu_conv_view_t *cv,
                                   uint32_t layer_flags,
                                   q4_audio_st3_conv_layer_t *out_desc) {
    memset(out_desc, 0, sizeof(*out_desc));
    const size_t dw_b  = (size_t)cv->kernel_k * (size_t)cv->dim * sizeof(float);
    const size_t vec_b = (size_t)cv->dim * sizeof(float);

    out_desc->dw_kc_va  = q4_hyp_audio_wgt_bank_copy(bank, cv->dw_kc, dw_b, 128u);
    out_desc->dw_b_va   = q4_hyp_audio_wgt_bank_copy(bank, cv->dw_b, vec_b, 128u);
    out_desc->norm_w_va = q4_hyp_audio_wgt_bank_copy(bank, cv->norm_w, vec_b, 128u);
    out_desc->norm_b_va = q4_hyp_audio_wgt_bank_copy(bank, cv->norm_b, vec_b, 128u);
    out_desc->gamma_va  = q4_hyp_audio_wgt_bank_copy(bank, cv->gamma, vec_b, 128u);
    if (!out_desc->dw_kc_va || !out_desc->dw_b_va || !out_desc->norm_w_va ||
        !out_desc->norm_b_va || !out_desc->gamma_va) {
        return Q4_HYP_ERR_OOM;
    }
    int rc = q4_hyp_audio_wgt_bank_pack_mat(bank, cv->pw1_w.data, cv->pw1_w.qtype,
                                            cv->inter, cv->dim, 64u, cv->pw1_b, &out_desc->pw1);
    if (rc != Q4_HYP_OK) return rc;
    rc = q4_hyp_audio_wgt_bank_pack_mat(bank, cv->pw2_w.data, cv->pw2_w.qtype,
                                        cv->dim, cv->inter, 64u, cv->pw2_b, &out_desc->pw2);
    if (rc != Q4_HYP_OK) return rc;

    out_desc->dim      = cv->dim;
    out_desc->inter    = cv->inter;
    out_desc->kernel_k = cv->kernel_k;
    out_desc->dilation = cv->dilation;
    out_desc->flags    = layer_flags;
    out_desc->ln_eps   = 1e-6f;
    return Q4_HYP_OK;
}

static int st3_npu_pack_xattn(q4_hyp_audio_wgt_bank_t *bank,
                              const q4_st3_npu_xattn_view_t *xa,
                              uint32_t dim,
                              uint32_t n_heads,
                              uint32_t units,
                              q4_audio_st3_cross_attn_t *out_ca) {
    if (!xa || !xa->q_w.data || !xa->o_w.data || !xa->norm_w || !xa->norm_b ||
        xa->q_w.rows != units || xa->q_w.cols != dim ||
        xa->o_w.rows != dim   || xa->o_w.cols != units) {
        return Q4_HYP_ERR_ARG;
    }
    memset(out_ca, 0, sizeof(*out_ca));
    int rc = q4_hyp_audio_wgt_bank_pack_mat(bank, xa->q_w.data, xa->q_w.qtype,
                                            units, dim, 64u, xa->q_b, &out_ca->q_w);
    if (rc != Q4_HYP_OK) return rc;
    rc = q4_hyp_audio_wgt_bank_pack_mat(bank, xa->o_w.data, xa->o_w.qtype,
                                        dim, units, 64u, xa->o_b, &out_ca->o_w);
    if (rc != Q4_HYP_OK) return rc;
    const size_t dim_b = (size_t)dim * sizeof(float);
    out_ca->norm_w_va = q4_hyp_audio_wgt_bank_copy(bank, xa->norm_w, dim_b, 128u);
    out_ca->norm_b_va = q4_hyp_audio_wgt_bank_copy(bank, xa->norm_b, dim_b, 128u);
    if (!out_ca->norm_w_va || !out_ca->norm_b_va) return Q4_HYP_ERR_OOM;
    out_ca->n_heads   = n_heads;
    out_ca->units     = units;
    out_ca->inv_scale = 1.0f / 16.0f;
    out_ca->ln_eps    = 1e-6f;
    return Q4_HYP_OK;
}

static void st3_npu_session_destroy_ex(void **io_session,
                                       uint64_t pinned_gen,
                                       bool caller_holds_rt_pin) {
    if (!io_session || !*io_session) return;
    q4_st3_npu_session_t *sess = (q4_st3_npu_session_t *)(*io_session);
    *io_session = NULL;
    hc_audio_wgt_bank_destroy_ex(sess->scratch_bank, pinned_gen, caller_holds_rt_pin);
    hc_audio_wgt_bank_destroy_ex(sess->wgt_bank, pinned_gen, caller_holds_rt_pin);
    free(sess);
}

void q4_st3_npu_session_destroy(void **io_session) {
    st3_npu_session_destroy_ex(io_session, 0ULL, false);
}

/* Must only be called while caller holds an active g_hc_audio_rt inflight_ops pin for sess->runtime_gen. */
static bool st3_npu_ensure_scratch_pinned(q4_st3_npu_session_t *sess, size_t need_bytes) {
    if (!sess || need_bytes == 0u || need_bytes > Q4_ST3_NPU_SCRATCH_MAX_BYTES) return false;
    if (sess->scratch_bank &&
        q4_hyp_audio_wgt_bank_capacity_bytes(sess->scratch_bank) >= need_bytes) {
        q4_hyp_audio_wgt_bank_reset(sess->scratch_bank);
        return true;
    }
    size_t cap = (need_bytes < 4u * 1024u * 1024u) ? (4u * 1024u * 1024u) : need_bytes;
    cap = (cap + 65535u) & ~(size_t)65535u;
    if (cap > Q4_ST3_NPU_SCRATCH_MAX_BYTES) cap = Q4_ST3_NPU_SCRATCH_MAX_BYTES;
    if (cap < need_bytes) return false;
    hc_audio_wgt_bank_destroy_ex(sess->scratch_bank, sess->runtime_gen, true);
    sess->scratch_bank = NULL;
    if (hc_audio_wgt_bank_create_ex(sess->bridge, sess->runtime_gen, true,
                                    cap, &sess->scratch_bank) != Q4_HYP_OK) {
        return false;
    }
    return true;
}

static int st3_npu_session_ensure_pinned(void **io_session,
                                         const q4_st3_npu_model_view_t *view,
                                         void *br,
                                         uint64_t rt_gen) {
    if (*io_session != NULL) {
        q4_st3_npu_session_t *cur = (q4_st3_npu_session_t *)(*io_session);
        if (cur->bridge == br && cur->runtime_gen == rt_gen && cur->wgt_bank != NULL) {
            return Q4_ST3_NPU_OK;
        }
        st3_npu_session_destroy_ex(io_session, rt_gen, true);
    }

    /* Validate 64-aligned geometry required by HMX 32x64 croton tiles */
    if (view->c_lat == 0u || view->ve_dim == 0u || (view->ve_dim & 63u) != 0u ||
        view->ve_inter == 0u || (view->ve_inter & 63u) != 0u ||
        view->ve_n_blocks == 0u || view->ve_n_blocks > Q4_AUD_ST3_MAX_VE_BLOCKS ||
        view->ve_last_layers == 0u || view->ve_last_layers > Q4_AUD_ST3_MAX_CONV_LAYERS ||
        view->ve_tattn_heads == 0u || view->ve_tattn_units == 0u ||
        view->ve_tattn_units > view->ve_dim || (view->ve_tattn_units & 63u) != 0u ||
        view->ve_sattn_heads == 0u || view->ve_sattn_units == 0u ||
        view->ve_sattn_units > view->ve_dim || (view->ve_sattn_units & 63u) != 0u ||
        view->voc_dim == 0u || (view->voc_dim & 63u) != 0u ||
        view->voc_inter == 0u || (view->voc_inter & 63u) != 0u ||
        view->voc_conv_layers == 0u || view->voc_conv_layers > Q4_AUD_ST3_MAX_CONV_LAYERS ||
        view->voc_head1_k == 0u || view->voc_head_hdim == 0u || (view->voc_head_hdim & 63u) != 0u ||
        view->base_chunk_size == 0u || (view->base_chunk_size & 63u) != 0u ||
        !view->ve_proj_in.data || !view->ve_proj_out.data ||
        !view->voc_bn_w || !view->voc_bn_b || !view->voc_bn_mean || !view->voc_bn_var ||
        !view->voc_head1_w.data || !view->voc_head2_w.data) {
        return Q4_ST3_NPU_UNAVAIL;
    }
    const size_t pin_rs  = hc_audio_wgt_row_bytes(view->ve_proj_in.qtype, view->c_lat);
    const size_t pout_rs = hc_audio_wgt_row_bytes(view->ve_proj_out.qtype, view->ve_dim);
    if (pin_rs == 0u || pout_rs == 0u) return Q4_ST3_NPU_UNAVAIL;

    size_t need = 512u * 1024u;
    need += (size_t)view->ve_dim * pin_rs + 256u;
    need += (size_t)view->c_lat  * pout_rs + 256u;
    need += (size_t)view->ve_n_blocks * sizeof(q4_audio_st3_ve_block_t) + 256u;
    for (uint32_t b = 0u; b < view->ve_n_blocks; ++b) {
        const q4_st3_npu_ve_block_view_t *bv = &view->ve_blocks[b];
        if (bv->n_c0 == 0u || bv->n_c0 > Q4_AUD_ST3_MAX_CONV_LAYERS - 2u) return Q4_ST3_NPU_UNAVAIL;
        need += (size_t)(bv->n_c0 + 2u) * sizeof(q4_audio_st3_conv_layer_t) + 256u;
        for (uint32_t ci = 0u; ci < bv->n_c0; ++ci) {
            if (!st3_npu_conv_view_valid(&bv->c0[ci])) return Q4_ST3_NPU_UNAVAIL;
            need += st3_npu_conv_bank_bytes(&bv->c0[ci]);
        }
        if (!st3_npu_conv_view_valid(&bv->c1) || !st3_npu_conv_view_valid(&bv->c2)) {
            return Q4_ST3_NPU_UNAVAIL;
        }
        need += st3_npu_conv_bank_bytes(&bv->c1) + st3_npu_conv_bank_bytes(&bv->c2);
        need += st3_npu_mat_bank_bytes(view->ve_tattn_units, view->ve_dim, 64u, bv->tattn.q_b != NULL);
        need += st3_npu_mat_bank_bytes(view->ve_dim, view->ve_tattn_units, 64u, bv->tattn.o_b != NULL);
        need += st3_npu_mat_bank_bytes(view->ve_sattn_units, view->ve_dim, 64u, bv->sattn.q_b != NULL);
        need += st3_npu_mat_bank_bytes(view->ve_dim, view->ve_sattn_units, 64u, bv->sattn.o_b != NULL);
        need += 4u * ((size_t)view->ve_dim * sizeof(float) + 128u);
    }
    need += (size_t)view->ve_last_layers * sizeof(q4_audio_st3_conv_layer_t) + 256u;
    for (uint32_t li = 0u; li < view->ve_last_layers; ++li) {
        if (!st3_npu_conv_view_valid(&view->ve_last[li])) return Q4_ST3_NPU_UNAVAIL;
        need += st3_npu_conv_bank_bytes(&view->ve_last[li]);
    }
    need += (size_t)view->voc_conv_layers * sizeof(q4_audio_st3_conv_layer_t) + 256u;
    for (uint32_t vi = 0u; vi < view->voc_conv_layers; ++vi) {
        if (!st3_npu_conv_view_valid(&view->voc_conv[vi])) return Q4_ST3_NPU_UNAVAIL;
        need += st3_npu_conv_bank_bytes(&view->voc_conv[vi]);
    }
    need += 2u * ((size_t)view->voc_dim * sizeof(float) + 128u);
    need += st3_npu_mat_bank_bytes(view->voc_head_hdim, view->voc_head1_k * view->voc_dim, 64u,
                                   view->voc_head1_b != NULL);
    need += st3_npu_mat_bank_bytes(view->base_chunk_size, view->voc_head_hdim, 64u, false);
    if (need > Q4_HYP_AUD_BANK_MAX_BYTES) return Q4_ST3_NPU_UNAVAIL;

    q4_st3_npu_session_t *sess = (q4_st3_npu_session_t *)calloc(1u, sizeof(*sess));
    if (!sess) return Q4_ST3_NPU_UNAVAIL;
    sess->bridge          = br;
    sess->runtime_gen     = rt_gen;
    sess->c_lat           = view->c_lat;
    sess->ve_dim          = view->ve_dim;
    sess->ve_inter        = view->ve_inter;
    sess->ve_n_blocks     = view->ve_n_blocks;
    sess->ve_tattn_heads  = view->ve_tattn_heads;
    sess->ve_tattn_units  = view->ve_tattn_units;
    sess->ve_sattn_heads  = view->ve_sattn_heads;
    sess->ve_sattn_units  = view->ve_sattn_units;
    sess->ve_last_layers  = view->ve_last_layers;
    sess->proj_in_qtype   = view->ve_proj_in.qtype;
    sess->proj_out_qtype  = view->ve_proj_out.qtype;
    sess->voc_dim         = view->voc_dim;
    sess->voc_inter       = view->voc_inter;
    sess->voc_conv_layers = view->voc_conv_layers;
    sess->voc_head1_k     = view->voc_head1_k;
    sess->voc_head_hdim   = view->voc_head_hdim;
    sess->base_chunk_size = view->base_chunk_size;
    sess->voc_head_prelu  = view->voc_head_prelu;

    if (hc_audio_wgt_bank_create_ex(br, rt_gen, true, need, &sess->wgt_bank) != Q4_HYP_OK) {
        free(sess);
        return Q4_ST3_NPU_UNAVAIL;
    }

    q4_hyp_audio_wgt_bank_t *wb = sess->wgt_bank;
    int rc = Q4_HYP_OK;
    aud_wgt_bank_cpu_write_begin(wb);

    sess->ve_proj_in_va  = q4_hyp_audio_wgt_bank_copy(wb, view->ve_proj_in.data,
                                                      (size_t)view->ve_dim * pin_rs, 128u);
    sess->ve_proj_out_va = q4_hyp_audio_wgt_bank_copy(wb, view->ve_proj_out.data,
                                                      (size_t)view->c_lat * pout_rs, 128u);
    if (!sess->ve_proj_in_va || !sess->ve_proj_out_va) rc = Q4_HYP_ERR_OOM;

    q4_audio_st3_ve_block_t *ve_blks = (q4_audio_st3_ve_block_t *)q4_hyp_audio_wgt_bank_alloc(
        wb, (size_t)view->ve_n_blocks * sizeof(*ve_blks), 128u, &sess->ve_blocks_va);
    if (!ve_blks) rc = Q4_HYP_ERR_OOM;

    for (uint32_t b = 0u; b < view->ve_n_blocks && rc == Q4_HYP_OK; ++b) {
        const q4_st3_npu_ve_block_view_t *bv = &view->ve_blocks[b];
        q4_audio_st3_ve_block_t *dst_b = &ve_blks[b];
        memset(dst_b, 0, sizeof(*dst_b));
        dst_b->n_c0 = bv->n_c0;
        q4_audio_st3_conv_layer_t *cl = (q4_audio_st3_conv_layer_t *)q4_hyp_audio_wgt_bank_alloc(
            wb, (size_t)(bv->n_c0 + 2u) * sizeof(*cl), 128u, &dst_b->conv_layers_va);
        if (!cl) { rc = Q4_HYP_ERR_OOM; break; }
        for (uint32_t ci = 0u; ci < bv->n_c0 && rc == Q4_HYP_OK; ++ci) {
            rc = st3_npu_pack_conv_layer(wb, &bv->c0[ci], Q4_AUD_HMX_FLAG_EDGE_PAD, &cl[ci]);
        }
        if (rc == Q4_HYP_OK) {
            rc = st3_npu_pack_conv_layer(wb, &bv->c1, Q4_AUD_HMX_FLAG_EDGE_PAD, &cl[bv->n_c0]);
        }
        if (rc == Q4_HYP_OK) {
            rc = st3_npu_pack_conv_layer(wb, &bv->c2, Q4_AUD_HMX_FLAG_EDGE_PAD, &cl[bv->n_c0 + 1u]);
        }
        if (rc == Q4_HYP_OK) {
            rc = st3_npu_pack_xattn(wb, &bv->tattn, view->ve_dim,
                                    view->ve_tattn_heads, view->ve_tattn_units, &dst_b->tattn);
        }
        if (rc == Q4_HYP_OK) {
            rc = st3_npu_pack_xattn(wb, &bv->sattn, view->ve_dim,
                                    view->ve_sattn_heads, view->ve_sattn_units, &dst_b->sattn);
        }
    }

    if (rc == Q4_HYP_OK) {
        q4_audio_st3_conv_layer_t *vl = (q4_audio_st3_conv_layer_t *)q4_hyp_audio_wgt_bank_alloc(
            wb, (size_t)view->ve_last_layers * sizeof(*vl), 128u, &sess->ve_last_va);
        if (!vl) {
            rc = Q4_HYP_ERR_OOM;
        } else {
            for (uint32_t li = 0u; li < view->ve_last_layers && rc == Q4_HYP_OK; ++li) {
                rc = st3_npu_pack_conv_layer(wb, &view->ve_last[li], Q4_AUD_HMX_FLAG_EDGE_PAD, &vl[li]);
            }
        }
    }

    if (rc == Q4_HYP_OK) {
        q4_audio_st3_conv_layer_t *vcl = (q4_audio_st3_conv_layer_t *)q4_hyp_audio_wgt_bank_alloc(
            wb, (size_t)view->voc_conv_layers * sizeof(*vcl), 128u, &sess->voc_layers_va);
        if (!vcl) {
            rc = Q4_HYP_ERR_OOM;
        } else {
            const uint32_t voc_flags = Q4_AUD_HMX_FLAG_CAUSAL | Q4_AUD_HMX_FLAG_EDGE_PAD;
            for (uint32_t vi = 0u; vi < view->voc_conv_layers && rc == Q4_HYP_OK; ++vi) {
                rc = st3_npu_pack_conv_layer(wb, &view->voc_conv[vi], voc_flags, &vcl[vi]);
            }
        }
    }

    if (rc == Q4_HYP_OK) {
        float *bn_sc = (float *)q4_hyp_audio_wgt_bank_alloc(
            wb, (size_t)view->voc_dim * sizeof(float), 128u, &sess->voc_bn_sc_va);
        float *bn_sh = (float *)q4_hyp_audio_wgt_bank_alloc(
            wb, (size_t)view->voc_dim * sizeof(float), 128u, &sess->voc_bn_sh_va);
        if (!bn_sc || !bn_sh) {
            rc = Q4_HYP_ERR_OOM;
        } else {
            for (uint32_t c = 0u; c < view->voc_dim; ++c) {
                const float inv = 1.0f / sqrtf(view->voc_bn_var[c] + 1e-5f);
                bn_sc[c] = view->voc_bn_w[c] * inv;
                bn_sh[c] = view->voc_bn_b[c] - view->voc_bn_mean[c] * bn_sc[c];
            }
        }
    }

    if (rc == Q4_HYP_OK) {
        rc = q4_hyp_audio_wgt_bank_pack_mat(wb, view->voc_head1_w.data, view->voc_head1_w.qtype,
                                            view->voc_head_hdim, view->voc_head1_k * view->voc_dim,
                                            64u, view->voc_head1_b, &sess->voc_head1_w);
    }
    if (rc == Q4_HYP_OK) {
        rc = q4_hyp_audio_wgt_bank_pack_mat(wb, view->voc_head2_w.data, view->voc_head2_w.qtype,
                                            view->base_chunk_size, view->voc_head_hdim,
                                            64u, NULL, &sess->voc_head2_w);
    }
    if (rc == Q4_HYP_OK) {
        rc = hc_audio_wgt_bank_commit_ex(wb, rt_gen, true);
    } else {
        aud_wgt_bank_cpu_write_end(wb);
    }
    if (rc != Q4_HYP_OK) {
        void *tmp = sess;
        st3_npu_session_destroy_ex(&tmp, rt_gen, true);
        return Q4_ST3_NPU_UNAVAIL;
    }

    Q4_HYP_AUD_LOGI("Supertonic-3 persistent HMX bank ready (%.2f MiB)",
                    (double)q4_hyp_audio_wgt_bank_used_bytes(wb) / (1024.0 * 1024.0));
    *io_session = sess;
    return Q4_ST3_NPU_OK;
}

int q4_st3_npu_session_ensure(void **io_session,
                              const q4_st3_npu_model_view_t *view) {
    if (!io_session || !view) return Q4_ST3_NPU_UNAVAIL;
    void *br = NULL;
    uint64_t rt_gen = 0ULL;
    if (!hc_audio_runtime_op_enter_any(&br, &rt_gen)) return Q4_ST3_NPU_UNAVAIL;
    const int rc = st3_npu_session_ensure_pinned(io_session, view, br, rt_gen);
    hc_audio_runtime_op_exit();
    return rc;
}

static int st3_npu_run_ve_all_steps_pinned(q4_st3_npu_session_t *sess,
                                           float *xt_inout,
                                           uint32_t T_lat,
                                           uint32_t L_text,
                                           uint32_t Tk_style,
                                           uint32_t total_steps,
                                           const q4_st3_npu_ve_kv_ptrs_t *kv,
                                           const float *rope_theta,
                                           const float *t_add_steps_blocks_dim,
                                           float dt,
                                           float w_cond,
                                           float w_uncond,
                                           const _Atomic bool *abort_opt) {
    const uint32_t D      = sess->ve_dim;
    const uint32_t inter  = sess->ve_inter;
    const uint32_t c_lat  = sess->c_lat;
    const uint32_t nb     = sess->ve_n_blocks;
    const uint32_t t_dh   = sess->ve_tattn_units / sess->ve_tattn_heads;
    const uint32_t s_max  = (L_text > Tk_style) ? L_text : Tk_style;

    if (total_steps == 0u || total_steps > 64u) {
        return Q4_ST3_NPU_UNAVAIL;
    }

    const size_t xt_b        = (size_t)T_lat * (size_t)c_lat * sizeof(float);
    const size_t h_b         = (size_t)T_lat * (size_t)D * sizeof(float);
    const size_t h2_b        = 2u * h_b;
    const size_t ti_b        = (size_t)T_lat * (size_t)inter * sizeof(float);
    const size_t ti2_b       = 2u * ti_b;
    const size_t tkv_b       = (size_t)L_text * (size_t)sess->ve_tattn_units * sizeof(float);
    const size_t skv_b       = (size_t)Tk_style * (size_t)sess->ve_sattn_units * sizeof(float);
    const size_t rope_b      = (size_t)(t_dh >> 1) * sizeof(float);
    const size_t tadd_step_b = (size_t)nb * (size_t)D * sizeof(float);
    const size_t tadd_all_b  = (size_t)total_steps * tadd_step_b;
    const size_t scores_b    = 16u * (size_t)s_max * sizeof(float);

    const size_t need = sizeof(q4_audio_st3_ve_step_desc_t) +
                        (size_t)nb * sizeof(q4_audio_st3_ve_kv_t) +
                        3u * xt_b + 4u * h2_b + ti2_b +
                        (size_t)nb * (4u * tkv_b + 4u * skv_b) +
                        rope_b + tadd_all_b + scores_b + 65536u;
    if (!st3_npu_ensure_scratch_pinned(sess, need)) {
        return Q4_ST3_NPU_UNAVAIL;
    }

    q4_hyp_audio_wgt_bank_t *sb = sess->scratch_bank;
    uint64_t desc_va = 0ULL, kvt_va = 0ULL, xt_va = 0ULL, h_va = 0ULL, tmpc_va = 0ULL;
    uint64_t tmpi_va = 0ULL, qscr_va = 0ULL, cscr_va = 0ULL, vc_va = 0ULL, vu_va = 0ULL;
    uint64_t sscr_va = 0ULL;

    aud_wgt_bank_cpu_write_begin(sb);
    q4_audio_st3_ve_step_desc_t *desc =
        (q4_audio_st3_ve_step_desc_t *)q4_hyp_audio_wgt_bank_alloc(sb, sizeof(*desc), 128u, &desc_va);
    q4_audio_st3_ve_kv_t *kvt =
        (q4_audio_st3_ve_kv_t *)q4_hyp_audio_wgt_bank_alloc(sb, (size_t)nb * sizeof(*kvt), 128u, &kvt_va);
    float *xt_buf = (float *)q4_hyp_audio_wgt_bank_alloc(sb, xt_b, 128u, &xt_va);
    void  *h_buf  = q4_hyp_audio_wgt_bank_alloc(sb, h2_b, 128u, &h_va);
    void  *tc_buf = q4_hyp_audio_wgt_bank_alloc(sb, h2_b, 128u, &tmpc_va);
    void  *ti_buf = q4_hyp_audio_wgt_bank_alloc(sb, ti2_b, 128u, &tmpi_va);
    void  *qs_buf = q4_hyp_audio_wgt_bank_alloc(sb, h2_b, 128u, &qscr_va);
    void  *cs_buf = q4_hyp_audio_wgt_bank_alloc(sb, h2_b, 128u, &cscr_va);
    void  *vc_buf = q4_hyp_audio_wgt_bank_alloc(sb, xt_b, 128u, &vc_va);
    void  *vu_buf = q4_hyp_audio_wgt_bank_alloc(sb, xt_b, 128u, &vu_va);
    void  *ss_buf = q4_hyp_audio_wgt_bank_alloc(sb, scores_b, 128u, &sscr_va);
    const uint64_t rope_va = q4_hyp_audio_wgt_bank_copy(sb, rope_theta, rope_b, 128u);
    const uint64_t tadd_va = q4_hyp_audio_wgt_bank_copy(sb, t_add_steps_blocks_dim, tadd_all_b, 128u);

    if (!desc || !kvt || !xt_buf || !h_buf || !tc_buf || !ti_buf ||
        !qs_buf || !cs_buf || !vc_buf || !vu_buf || !ss_buf || !rope_va || !tadd_va) {
        aud_wgt_bank_cpu_write_end(sb);
        return Q4_ST3_NPU_UNAVAIL;
    }

    memcpy(xt_buf, xt_inout, xt_b);
    for (uint32_t b = 0u; b < nb; ++b) {
        if (!kv->tk_cond[b] || !kv->tv_cond[b] || !kv->tk_uncond[b] || !kv->tv_uncond[b] ||
            !kv->sk_cond[b] || !kv->sv_cond[b] || !kv->sk_uncond[b] || !kv->sv_uncond[b]) {
            aud_wgt_bank_cpu_write_end(sb);
            return Q4_ST3_NPU_UNAVAIL;
        }
        kvt[b].tk_cond_va   = q4_hyp_audio_wgt_bank_copy(sb, kv->tk_cond[b],   tkv_b, 128u);
        kvt[b].tv_cond_va   = q4_hyp_audio_wgt_bank_copy(sb, kv->tv_cond[b],   tkv_b, 128u);
        kvt[b].tk_uncond_va = q4_hyp_audio_wgt_bank_copy(sb, kv->tk_uncond[b], tkv_b, 128u);
        kvt[b].tv_uncond_va = q4_hyp_audio_wgt_bank_copy(sb, kv->tv_uncond[b], tkv_b, 128u);
        kvt[b].sk_cond_va   = q4_hyp_audio_wgt_bank_copy(sb, kv->sk_cond[b],   skv_b, 128u);
        kvt[b].sv_cond_va   = q4_hyp_audio_wgt_bank_copy(sb, kv->sv_cond[b],   skv_b, 128u);
        kvt[b].sk_uncond_va = q4_hyp_audio_wgt_bank_copy(sb, kv->sk_uncond[b], skv_b, 128u);
        kvt[b].sv_uncond_va = q4_hyp_audio_wgt_bank_copy(sb, kv->sv_uncond[b], skv_b, 128u);
        if (!kvt[b].tk_cond_va || !kvt[b].tv_cond_va || !kvt[b].tk_uncond_va || !kvt[b].tv_uncond_va ||
            !kvt[b].sk_cond_va || !kvt[b].sv_cond_va || !kvt[b].sk_uncond_va || !kvt[b].sv_uncond_va) {
            aud_wgt_bank_cpu_write_end(sb);
            return Q4_ST3_NPU_UNAVAIL;
        }
    }

    memset(desc, 0, sizeof(*desc));
    desc->magic             = Q4_AUD_ST3_SUBGRAPH_MAGIC;
    desc->version           = Q4_AUD_ST3_VE_SUBGRAPH_VERSION_V2;
    desc->t_lat             = T_lat;
    desc->l_text            = L_text;
    desc->tk_style          = Tk_style;
    desc->dim               = D;
    desc->inter             = inter;
    desc->c_lat             = c_lat;
    desc->n_blocks          = nb;
    desc->n_last_layers     = sess->ve_last_layers;
    desc->proj_in_qtype     = sess->proj_in_qtype;
    desc->proj_out_qtype    = sess->proj_out_qtype;
    desc->dt                = dt;
    desc->w_cond            = w_cond;
    desc->w_uncond          = w_uncond;
    desc->flags             = Q4_AUD_HMX_FLAG_CFG2_BATCHED;
    desc->blocks_va         = sess->ve_blocks_va;
    desc->last_layers_va    = sess->ve_last_va;
    desc->kv_table_va       = kvt_va;
    desc->proj_in_w_va      = sess->ve_proj_in_va;
    desc->proj_out_w_va     = sess->ve_proj_out_va;
    desc->xt_inout_va       = xt_va;
    desc->h_va              = h_va;
    desc->tmp_c_va          = tmpc_va;
    desc->tmp_i_va          = tmpi_va;
    desc->q_scratch_va      = qscr_va;
    desc->ctx_scratch_va    = cscr_va;
    desc->v_cond_va         = vc_va;
    desc->v_uncond_va       = vu_va;
    desc->rope_theta_va     = rope_va;
    desc->scores_scratch_va = sscr_va;
    desc->t_add_va          = tadd_va;
    desc->reserved_u64[0]   = (uint64_t)total_steps;
    aud_wgt_bank_cpu_write_end(sb);

    if (abort_opt && atomic_load_explicit(abort_opt, memory_order_acquire)) {
        return Q4_ST3_NPU_ABORTED;
    }
    /* Fused multi-step CFG-batched VE ODE execution (5 -> 1 FastRPC call, -50% DDR weight reads!) */
    const int brc = q4_hyp_host_audio_bridge_st3_ve_step(sess->bridge, desc_va, xt_va, abort_opt);
    if (brc == Q4_HYP_BRIDGE_ABORTED)     return Q4_ST3_NPU_ABORTED;
    if (brc == Q4_HYP_BRIDGE_PREEMPTED)   return Q4_ST3_NPU_PREEMPT;
    if (brc == Q4_HYP_BRIDGE_UNSUPPORTED) return Q4_ST3_NPU_UNSUPPORTED;
    if (brc != Q4_HYP_BRIDGE_OK)          return Q4_ST3_NPU_UNAVAIL;

    aud_wgt_bank_cpu_read_begin(sb);
    memcpy(xt_inout, xt_buf, xt_b);
    aud_wgt_bank_cpu_read_end(sb);
    return Q4_ST3_NPU_OK;
}

int q4_st3_npu_run_ve_all_steps(void *session,
                                float *xt_inout,
                                uint32_t T_lat,
                                uint32_t L_text,
                                uint32_t Tk_style,
                                uint32_t total_steps,
                                const q4_st3_npu_ve_kv_ptrs_t *kv,
                                const float *rope_theta,
                                const float *t_add_steps_blocks_dim,
                                float dt,
                                float w_cond,
                                float w_uncond,
                                const _Atomic bool *abort_opt) {
    q4_st3_npu_session_t *sess = (q4_st3_npu_session_t *)session;
    if (!sess || !sess->bridge || !sess->wgt_bank || !xt_inout || !kv || !rope_theta ||
        !t_add_steps_blocks_dim || T_lat == 0u || L_text == 0u || Tk_style == 0u ||
        total_steps == 0u) {
        return Q4_ST3_NPU_UNAVAIL;
    }
    if (!hc_audio_runtime_op_enter(sess->runtime_gen, sess->bridge)) {
        return Q4_ST3_NPU_UNAVAIL;
    }
    const int rc = st3_npu_run_ve_all_steps_pinned(sess, xt_inout, T_lat, L_text, Tk_style,
                                                   total_steps, kv, rope_theta,
                                                   t_add_steps_blocks_dim, dt, w_cond, w_uncond,
                                                   abort_opt);
    hc_audio_runtime_op_exit();
    return rc;
}

static int st3_npu_run_vocoder_pinned(q4_st3_npu_session_t *sess,
                                      const float *vh_post_embed,
                                      uint32_t T_voc,
                                      float *pcm_out,
                                      const _Atomic bool *abort_opt) {
    const size_t vh_b   = (size_t)T_voc * (size_t)sess->voc_dim * sizeof(float);
    const size_t ti_b   = (size_t)T_voc * (size_t)sess->voc_inter * sizeof(float);
    const size_t cols_b = (size_t)T_voc * (size_t)sess->voc_head1_k * (size_t)sess->voc_dim * sizeof(float);
    const size_t h1_b   = (size_t)T_voc * (size_t)sess->voc_head_hdim * sizeof(float);
    const size_t pcm_b  = (size_t)T_voc * (size_t)sess->base_chunk_size * sizeof(float);
    const size_t need   = sizeof(q4_audio_st3_vocoder_desc_t) + 2u * vh_b + ti_b + cols_b + h1_b + pcm_b + 32768u;

    if (!st3_npu_ensure_scratch_pinned(sess, need)) {
        return Q4_ST3_NPU_UNAVAIL;
    }

    q4_hyp_audio_wgt_bank_t *sb = sess->scratch_bank;
    uint64_t desc_va = 0ULL, vh_va = 0ULL, tc_va = 0ULL, ti_va = 0ULL;
    uint64_t cols_va = 0ULL, h1_va = 0ULL, pcm_va = 0ULL;

    aud_wgt_bank_cpu_write_begin(sb);
    q4_audio_st3_vocoder_desc_t *desc =
        (q4_audio_st3_vocoder_desc_t *)q4_hyp_audio_wgt_bank_alloc(sb, sizeof(*desc), 128u, &desc_va);
    float *vh_buf  = (float *)q4_hyp_audio_wgt_bank_alloc(sb, vh_b, 128u, &vh_va);
    void  *tc_buf  = q4_hyp_audio_wgt_bank_alloc(sb, vh_b, 128u, &tc_va);
    void  *ti_buf  = q4_hyp_audio_wgt_bank_alloc(sb, ti_b, 128u, &ti_va);
    void  *col_buf = q4_hyp_audio_wgt_bank_alloc(sb, cols_b, 128u, &cols_va);
    void  *h1_buf  = q4_hyp_audio_wgt_bank_alloc(sb, h1_b, 128u, &h1_va);
    float *pcm_buf = (float *)q4_hyp_audio_wgt_bank_alloc(sb, pcm_b, 128u, &pcm_va);
    if (!desc || !vh_buf || !tc_buf || !ti_buf || !col_buf || !h1_buf || !pcm_buf) {
        aud_wgt_bank_cpu_write_end(sb);
        return Q4_ST3_NPU_UNAVAIL;
    }

    memcpy(vh_buf, vh_post_embed, vh_b);
    memset(desc, 0, sizeof(*desc));
    desc->magic           = Q4_AUD_ST3_SUBGRAPH_MAGIC;
    desc->version         = Q4_AUD_ST3_SUBGRAPH_VERSION;
    desc->t_voc           = T_voc;
    desc->dim             = sess->voc_dim;
    desc->inter           = sess->voc_inter;
    desc->n_conv_layers   = sess->voc_conv_layers;
    desc->head1_k         = sess->voc_head1_k;
    desc->head_hdim       = sess->voc_head_hdim;
    desc->base_chunk_size = sess->base_chunk_size;
    desc->head_prelu      = sess->voc_head_prelu;
    desc->conv_layers_va  = sess->voc_layers_va;
    desc->vh_inout_va     = vh_va;
    desc->tmp_c_va        = tc_va;
    desc->tmp_i_va        = ti_va;
    desc->head1_cols_va   = cols_va;
    desc->head1_out_va    = h1_va;
    desc->pcm_out_va      = pcm_va;
    desc->bn_sc_va        = sess->voc_bn_sc_va;
    desc->bn_sh_va        = sess->voc_bn_sh_va;
    desc->head1_w         = sess->voc_head1_w;
    desc->head2_w         = sess->voc_head2_w;
    aud_wgt_bank_cpu_write_end(sb);

    const int brc = q4_hyp_host_audio_bridge_st3_vocoder(sess->bridge, desc_va, pcm_va, abort_opt);
    if (brc == Q4_HYP_BRIDGE_ABORTED)     return Q4_ST3_NPU_ABORTED;
    if (brc == Q4_HYP_BRIDGE_PREEMPTED)   return Q4_ST3_NPU_PREEMPT;
    if (brc == Q4_HYP_BRIDGE_UNSUPPORTED) return Q4_ST3_NPU_UNSUPPORTED;
    if (brc != Q4_HYP_BRIDGE_OK)          return Q4_ST3_NPU_UNAVAIL;

    aud_wgt_bank_cpu_read_begin(sb);
    memcpy(pcm_out, pcm_buf, pcm_b);
    aud_wgt_bank_cpu_read_end(sb);
    return Q4_ST3_NPU_OK;
}

int q4_st3_npu_run_vocoder(void *session,
                           const float *vh_post_embed,
                           uint32_t T_voc,
                           float *pcm_out,
                           const _Atomic bool *abort_opt) {
    q4_st3_npu_session_t *sess = (q4_st3_npu_session_t *)session;
    if (!sess || !sess->bridge || !sess->wgt_bank || !vh_post_embed || !pcm_out || T_voc == 0u) {
        return Q4_ST3_NPU_UNAVAIL;
    }
    if (!hc_audio_runtime_op_enter(sess->runtime_gen, sess->bridge)) {
        return Q4_ST3_NPU_UNAVAIL;
    }
    const int rc = st3_npu_run_vocoder_pinned(sess, vh_post_embed, T_voc, pcm_out, abort_opt);
    hc_audio_runtime_op_exit();
    return rc;
}

#if defined(__aarch64__) && defined(Q4_AUDIO_FASTRPC_DLOPEN) && defined(__clang__)
#pragma clang attribute pop
#endif
