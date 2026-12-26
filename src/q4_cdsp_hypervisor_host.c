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

#include <errno.h>
#include <string.h>
#include <time.h>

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

#define Q4_HYP_BRIDGE_OK         0
#define Q4_HYP_BRIDGE_UNAVAIL   -1
#define Q4_HYP_BRIDGE_PREEMPTED -14
#define Q4_HYP_BRIDGE_ABORTED   -15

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
}

void q4_hyp_host_audio_bridge_clear_barge_in(void *ctx) {
    q4_hyp_host_audio_bridge_t *br = (q4_hyp_host_audio_bridge_t *)ctx;
    if (!br) return;
    __atomic_store_n(&br->dsp_abort_flag, 0u, __ATOMIC_RELEASE);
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
