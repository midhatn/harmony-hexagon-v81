/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * thermal_guard.c - Cancel-aware NDK AThermalManager guard (dlopen-only),
 *                   RAM-tiered ZRAM watermarks, exact .q4rm dense probe,
 *                   non-Prime worker pinning, and KMP_BLOCKTIME=0 init.
 */
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64
#include "thermal_guard.h"
#include "q4_runtime.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef void *(*pfn_athermal_acquire_t)(void);
typedef int32_t (*pfn_athermal_get_status_t)(void *mgr);
typedef float (*pfn_athermal_get_headroom_t)(void *mgr, int forecast_seconds);
typedef void (*pfn_athermal_release_t)(void *mgr);

static inline uint32_t tg_f32_to_u32(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static inline float tg_u32_to_f32(uint32_t u) {
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint32_t tg_nan_bits(void) {
    return tg_f32_to_u32((float)NAN);
}

struct q4_thermal_guard {
    void                        *dl_handle;
    void                        *mgr;
    pfn_athermal_acquire_t       fn_acquire;
    pfn_athermal_get_status_t    fn_get_status;
    pfn_athermal_get_headroom_t  fn_get_headroom;
    pfn_athermal_release_t       fn_release;
    bool                         ndk_loaded;
    bool                         headroom_ndk_loaded;
    pthread_mutex_t              headroom_mu;

    _Atomic uint32_t             poll_interval_ms;
    _Atomic uint32_t             severe_ms;
    _Atomic uint32_t             critical_ms;
    _Atomic uint32_t             emergency_ms;

    _Atomic uint32_t             headroom_poll_ms;
    _Atomic uint32_t             headroom_warn_bits;
    _Atomic uint32_t             headroom_cliff_bits;
    _Atomic uint32_t             proactive_warn_ms;
    _Atomic uint32_t             proactive_cliff_ms;

    _Atomic int32_t              mock_status;          /* -1 = disabled */
    _Atomic int32_t              cached_status;
    _Atomic uint64_t             last_poll_ns;
    _Atomic uint32_t             mock_headroom_bits;   /* NAN = disabled */
    _Atomic uint32_t             cached_headroom_bits; /* NAN = unavailable */
    _Atomic uint64_t             last_headroom_poll_ns;
    _Atomic uint64_t             stat_checks;
    _Atomic uint64_t             stat_cooldowns;
    _Atomic uint64_t             stat_cancels;
    _Atomic uint64_t             stat_sleep_ms;
    _Atomic uint64_t             stat_headroom_polls;
    _Atomic uint64_t             stat_proactive_events;

    /* v4.2.1 decoupled Bus-MAX / Core-Stepped 4-tier CDSP ladder state */
    pthread_mutex_t              cdsp_cb_mu;
    q4_thermal_cdsp_mode_cb_t    cdsp_cb;
    void                        *cdsp_cb_user;
    _Atomic uint32_t             last_cdsp_tier;
    _Atomic uint32_t             last_cdsp_power_mode;
    _Atomic uint64_t             stat_cdsp_transitions;

    /* Mobiinfer #820/#830: 13 s sustained THERMAL_STATUS_CRITICAL hysteresis state */
    _Atomic uint64_t             critical_since_ms;
    _Atomic bool                 critical_active;
    _Atomic uint64_t             stat_transient_critical_absorbed;
};

static void tg_sleep_ms(uint32_t ms) {
    if (ms == 0u) return;
    struct timespec req;
    req.tv_sec  = (time_t)(ms / 1000u);
    req.tv_nsec = (long)((ms % 1000u) * 1000000u);
    while (nanosleep(&req, &req) == -1 && errno == EINTR) {
        /* resume remaining slice */
    }
}

q4_thermal_guard_t *q4_thermal_guard_create(void) {
    q4_thermal_guard_t *g = (q4_thermal_guard_t *)calloc(1u, sizeof(*g));
    if (!g) return NULL;

    pthread_mutex_init(&g->headroom_mu, NULL);
    pthread_mutex_init(&g->cdsp_cb_mu, NULL);

    atomic_init(&g->poll_interval_ms,    Q4_THERMAL_DEFAULT_POLL_MS);
    atomic_init(&g->severe_ms,           Q4_THERMAL_SEVERE_COOLDOWN_MS);
    atomic_init(&g->critical_ms,         Q4_THERMAL_CRIT_COOLDOWN_MS);
    atomic_init(&g->emergency_ms,        Q4_THERMAL_EMERG_COOLDOWN_MS);

    atomic_init(&g->headroom_poll_ms,    Q4_THERMAL_HEADROOM_DEFAULT_POLL_MS);
    atomic_init(&g->headroom_warn_bits,  tg_f32_to_u32(Q4_THERMAL_HEADROOM_WARN_THRESH));
    atomic_init(&g->headroom_cliff_bits, tg_f32_to_u32(Q4_THERMAL_HEADROOM_CLIFF_THRESH));
    atomic_init(&g->proactive_warn_ms,   Q4_THERMAL_PROACTIVE_WARN_MS);
    atomic_init(&g->proactive_cliff_ms,  Q4_THERMAL_PROACTIVE_CLIFF_MS);

    const uint32_t nan_u32 = tg_nan_bits();
    atomic_init(&g->mock_status, -1);
    atomic_init(&g->cached_status, Q4_THERMAL_NONE);
    atomic_init(&g->last_poll_ns, 0ULL);
    atomic_init(&g->mock_headroom_bits, nan_u32);
    atomic_init(&g->cached_headroom_bits, nan_u32);
    atomic_init(&g->last_headroom_poll_ns, 0ULL);
    atomic_init(&g->stat_checks, 0ULL);
    atomic_init(&g->stat_cooldowns, 0ULL);
    atomic_init(&g->stat_cancels, 0ULL);
    atomic_init(&g->stat_sleep_ms, 0ULL);
    atomic_init(&g->stat_headroom_polls, 0ULL);
    atomic_init(&g->stat_proactive_events, 0ULL);
    atomic_init(&g->last_cdsp_tier, (uint32_t)Q4_THERMAL_CDSP_TIER_0_BURST);
    atomic_init(&g->last_cdsp_power_mode, Q4_THERMAL_CDSP_MODE_TURBO);
    atomic_init(&g->stat_cdsp_transitions, 0ULL);
    atomic_init(&g->critical_since_ms, 0ULL);
    atomic_init(&g->critical_active, false);
    atomic_init(&g->stat_transient_critical_absorbed, 0ULL);

    /* Strictly runtime dlopen("libandroid.so") -> ZERO extra DT_NEEDED on any binary! */
    void *h = dlopen("libandroid.so", RTLD_LAZY | RTLD_LOCAL);
    if (h) {
        pfn_athermal_acquire_t    fa = (pfn_athermal_acquire_t)(uintptr_t)dlsym(h, "AThermal_acquireManager");
        pfn_athermal_get_status_t fg = (pfn_athermal_get_status_t)(uintptr_t)dlsym(h, "AThermal_getCurrentThermalStatus");
        pfn_athermal_release_t    fr = (pfn_athermal_release_t)(uintptr_t)dlsym(h, "AThermal_releaseManager");
        if (fa && fg && fr) {
            void *mgr = fa();
            if (mgr) {
                g->dl_handle     = h;
                g->mgr           = mgr;
                g->fn_acquire    = fa;
                g->fn_get_status = fg;
                g->fn_release    = fr;
                g->ndk_loaded    = true;
                /* Optional API 31+ 10-second predictive thermal headroom symbol */
                pfn_athermal_get_headroom_t fh =
                    (pfn_athermal_get_headroom_t)(uintptr_t)dlsym(h, "AThermal_getThermalHeadroom");
                if (fh) {
                    g->fn_get_headroom     = fh;
                    g->headroom_ndk_loaded = true;
                }
                return g;
            }
        }
        dlclose(h);
    }
    return g;
}

void q4_thermal_guard_destroy(q4_thermal_guard_t *g) {
    if (!g) return;
    if (g->mgr && g->fn_release) {
        g->fn_release(g->mgr);
    }
    if (g->dl_handle) {
        dlclose(g->dl_handle);
    }
    pthread_mutex_destroy(&g->cdsp_cb_mu);
    pthread_mutex_destroy(&g->headroom_mu);
    free(g);
}

void q4_thermal_guard_configure(q4_thermal_guard_t *g,
                                uint32_t poll_interval_ms,
                                uint32_t severe_ms,
                                uint32_t critical_ms,
                                uint32_t emergency_ms) {
    if (!g) return;
    atomic_store_explicit(&g->poll_interval_ms, poll_interval_ms, memory_order_relaxed);
    if (severe_ms > 0u)    atomic_store_explicit(&g->severe_ms,    severe_ms,    memory_order_relaxed);
    if (critical_ms > 0u)  atomic_store_explicit(&g->critical_ms,  critical_ms,  memory_order_relaxed);
    if (emergency_ms > 0u) atomic_store_explicit(&g->emergency_ms, emergency_ms, memory_order_relaxed);
}

void q4_thermal_guard_configure_headroom(q4_thermal_guard_t *g,
                                         uint32_t poll_interval_ms,
                                         float warn_thresh,
                                         float cliff_thresh,
                                         uint32_t warn_ms,
                                         uint32_t cliff_ms) {
    if (!g) return;
    pthread_mutex_lock(&g->headroom_mu);
    if (poll_interval_ms > 0u) {
        uint32_t eff = (poll_interval_ms < Q4_THERMAL_HEADROOM_MIN_POLL_MS)
                       ? Q4_THERMAL_HEADROOM_MIN_POLL_MS
                       : poll_interval_ms;
        atomic_store_explicit(&g->headroom_poll_ms, eff, memory_order_relaxed);
    }

    float cur_w = tg_u32_to_f32(atomic_load_explicit(&g->headroom_warn_bits, memory_order_relaxed));
    float cur_c = tg_u32_to_f32(atomic_load_explicit(&g->headroom_cliff_bits, memory_order_relaxed));
    float new_w = (isfinite(warn_thresh)  && warn_thresh  > 0.0f && warn_thresh  <= 1.0f) ? warn_thresh  : cur_w;
    float new_c = (isfinite(cliff_thresh) && cliff_thresh > 0.0f && cliff_thresh <= 1.0f) ? cliff_thresh : cur_c;
    if (new_w < new_c) {
        atomic_store_explicit(&g->headroom_warn_bits,  tg_f32_to_u32(new_w), memory_order_release);
        atomic_store_explicit(&g->headroom_cliff_bits, tg_f32_to_u32(new_c), memory_order_release);
    }

    if (warn_ms  > 0u) atomic_store_explicit(&g->proactive_warn_ms,  warn_ms,  memory_order_relaxed);
    if (cliff_ms > 0u) atomic_store_explicit(&g->proactive_cliff_ms, cliff_ms, memory_order_relaxed);
    pthread_mutex_unlock(&g->headroom_mu);
}

void q4_thermal_guard_set_mock_status(q4_thermal_guard_t *g, int32_t mock_status) {
    if (!g) return;
    atomic_store_explicit(&g->mock_status, mock_status, memory_order_release);
    if (mock_status >= 0) {
        atomic_store_explicit(&g->cached_status, mock_status, memory_order_release);
    }
}

void q4_thermal_guard_set_mock_headroom(q4_thermal_guard_t *g, float mock_headroom_10s) {
    if (!g) return;
    if (isfinite(mock_headroom_10s) && mock_headroom_10s >= 0.0f) {
        uint32_t bits = tg_f32_to_u32(mock_headroom_10s);
        atomic_store_explicit(&g->mock_headroom_bits, bits, memory_order_release);
        atomic_store_explicit(&g->cached_headroom_bits, bits, memory_order_release);
    } else {
        uint32_t nan_u32 = tg_nan_bits();
        atomic_store_explicit(&g->mock_headroom_bits, nan_u32, memory_order_release);
        atomic_store_explicit(&g->cached_headroom_bits, nan_u32, memory_order_release);
        atomic_store_explicit(&g->last_headroom_poll_ns, 0ULL, memory_order_release);
    }
}

int32_t q4_thermal_guard_status(q4_thermal_guard_t *g) {
    if (!g) return Q4_THERMAL_NONE;
    int32_t mock = atomic_load_explicit(&g->mock_status, memory_order_acquire);
    if (mock >= 0) {
        atomic_store_explicit(&g->cached_status, mock, memory_order_relaxed);
        return mock;
    }
    if (!g->ndk_loaded || !g->mgr || !g->fn_get_status) {
        return Q4_THERMAL_NONE;
    }

    uint64_t now = q4_now_ns();
    uint64_t prev = atomic_load_explicit(&g->last_poll_ns, memory_order_acquire);
    uint32_t pms = atomic_load_explicit(&g->poll_interval_ms, memory_order_relaxed);
    uint64_t interval_ns = (uint64_t)pms * 1000000ULL;
    if (prev != 0ULL && interval_ns > 0ULL && now >= prev && (now - prev) < interval_ns) {
        return atomic_load_explicit(&g->cached_status, memory_order_acquire);
    }

    int32_t st = g->fn_get_status(g->mgr);
    if (st < Q4_THERMAL_NONE) st = Q4_THERMAL_NONE;
    atomic_store_explicit(&g->cached_status, st, memory_order_release);
    atomic_store_explicit(&g->last_poll_ns, now, memory_order_release);
    return st;
}

float q4_thermal_guard_headroom_10s(q4_thermal_guard_t *g) {
    if (!g) return (float)NAN;

    uint32_t mock_bits = atomic_load_explicit(&g->mock_headroom_bits, memory_order_acquire);
    float mock = tg_u32_to_f32(mock_bits);
    if (isfinite(mock) && mock >= 0.0f) {
        atomic_store_explicit(&g->cached_headroom_bits, mock_bits, memory_order_release);
        atomic_fetch_add_explicit(&g->stat_headroom_polls, 1ULL, memory_order_relaxed);
        return mock;
    }

    if (!g->headroom_ndk_loaded || !g->mgr || !g->fn_get_headroom) {
        return (float)NAN;
    }

    uint32_t pms = atomic_load_explicit(&g->headroom_poll_ms, memory_order_relaxed);
    if (pms < Q4_THERMAL_HEADROOM_MIN_POLL_MS) pms = Q4_THERMAL_HEADROOM_MIN_POLL_MS;
    uint64_t interval_ns = (uint64_t)pms * 1000000ULL;
    uint64_t now = q4_now_ns();
    uint64_t prev = atomic_load_explicit(&g->last_headroom_poll_ns, memory_order_acquire);
    if (prev != 0ULL && now >= prev && (now - prev) < interval_ns) {
        return tg_u32_to_f32(atomic_load_explicit(&g->cached_headroom_bits, memory_order_acquire));
    }

    /* Serialize live NDK headroom queries so concurrent threads never violate Android's
     * ~1 Hz rate limit and trigger spurious NaN returns. */
    pthread_mutex_lock(&g->headroom_mu);
    now  = q4_now_ns();
    prev = atomic_load_explicit(&g->last_headroom_poll_ns, memory_order_acquire);
    if (prev != 0ULL && now >= prev && (now - prev) < interval_ns) {
        float cached = tg_u32_to_f32(atomic_load_explicit(&g->cached_headroom_bits, memory_order_acquire));
        pthread_mutex_unlock(&g->headroom_mu);
        return cached;
    }

    float hr = g->fn_get_headroom(g->mgr, Q4_THERMAL_HEADROOM_FORECAST_SEC);
    atomic_fetch_add_explicit(&g->stat_headroom_polls, 1ULL, memory_order_relaxed);
    if (!isfinite(hr) || hr < 0.0f) {
        hr = (float)NAN;
    }
    atomic_store_explicit(&g->cached_headroom_bits, tg_f32_to_u32(hr), memory_order_release);
    atomic_store_explicit(&g->last_headroom_poll_ns, now, memory_order_release);
    pthread_mutex_unlock(&g->headroom_mu);
    return hr;
}

uint32_t q4_thermal_guard_proactive_cooldown_ms(const q4_thermal_guard_t *g,
                                                float headroom_10s) {
    if (!g || !isfinite(headroom_10s) || headroom_10s < 0.0f) {
        return 0u;
    }
    const float warn_th  = tg_u32_to_f32(atomic_load_explicit(&g->headroom_warn_bits,  memory_order_acquire));
    const float cliff_th = tg_u32_to_f32(atomic_load_explicit(&g->headroom_cliff_bits, memory_order_acquire));
    if (headroom_10s >= 1.0f) {
        uint32_t sev   = atomic_load_explicit(&g->severe_ms,          memory_order_relaxed);
        uint32_t cliff = atomic_load_explicit(&g->proactive_cliff_ms, memory_order_relaxed);
        return (sev >= cliff) ? sev : cliff;
    }
    if (headroom_10s >= cliff_th) {
        return atomic_load_explicit(&g->proactive_cliff_ms, memory_order_relaxed);
    }
    if (headroom_10s >= warn_th) {
        return atomic_load_explicit(&g->proactive_warn_ms, memory_order_relaxed);
    }
    return 0u;
}

q4_thermal_cdsp_tier_t q4_thermal_guard_eval_cdsp_tier(int32_t thermal_status,
                                                       float headroom_10s,
                                                       q4_thermal_cdsp_tier_t prev_tier) {
    q4_thermal_cdsp_tier_t st_floor = Q4_THERMAL_CDSP_TIER_0_BURST;
    if (thermal_status >= Q4_THERMAL_SEVERE) {
        st_floor = Q4_THERMAL_CDSP_TIER_3_CLIFF;
    } else if (thermal_status >= Q4_THERMAL_MODERATE) {
        st_floor = Q4_THERMAL_CDSP_TIER_1_WARM;
    }

    if (!isfinite(headroom_10s) || headroom_10s < 0.0f) {
        return st_floor;
    }

    const float t1_up   = Q4_THERMAL_LADDER_T1_THRESH;
    const float t2_up   = Q4_THERMAL_LADDER_T2_THRESH;
    const float t3_up   = Q4_THERMAL_LADDER_T3_THRESH;
    const float t1_down = Q4_THERMAL_LADDER_T1_THRESH - Q4_THERMAL_LADDER_HYSTERESIS;
    const float t2_down = Q4_THERMAL_LADDER_T2_THRESH - Q4_THERMAL_LADDER_HYSTERESIS;
    const float t3_down = Q4_THERMAL_LADDER_T3_THRESH - Q4_THERMAL_LADDER_HYSTERESIS;

    q4_thermal_cdsp_tier_t hr_tier = Q4_THERMAL_CDSP_TIER_0_BURST;
    if (headroom_10s >= t3_up ||
        (prev_tier >= Q4_THERMAL_CDSP_TIER_3_CLIFF && headroom_10s >= t3_down)) {
        hr_tier = Q4_THERMAL_CDSP_TIER_3_CLIFF;
    } else if (headroom_10s >= t2_up ||
               (prev_tier >= Q4_THERMAL_CDSP_TIER_2_HOT && headroom_10s >= t2_down)) {
        hr_tier = Q4_THERMAL_CDSP_TIER_2_HOT;
    } else if (headroom_10s >= t1_up ||
               (prev_tier >= Q4_THERMAL_CDSP_TIER_1_WARM && headroom_10s >= t1_down)) {
        hr_tier = Q4_THERMAL_CDSP_TIER_1_WARM;
    }

    return (hr_tier >= st_floor) ? hr_tier : st_floor;
}

void q4_thermal_guard_set_cdsp_cb(q4_thermal_guard_t *g,
                                  q4_thermal_cdsp_mode_cb_t cb,
                                  void *user) {
    if (!g) return;
    pthread_mutex_lock(&g->cdsp_cb_mu);
    g->cdsp_cb      = cb;
    g->cdsp_cb_user = user;
    pthread_mutex_unlock(&g->cdsp_cb_mu);
}

void q4_thermal_guard_plan_cdsp(q4_thermal_guard_t *g,
                                bool is_decode_phase,
                                q4_thermal_cdsp_plan_t *out) {
    q4_thermal_cdsp_plan_t local;
    memset(&local, 0, sizeof(local));
    local.tier            = Q4_THERMAL_CDSP_TIER_0_BURST;
    local.cdsp_power_mode = is_decode_phase ? Q4_THERMAL_CDSP_MODE_DECODE_BW_OPT
                                            : Q4_THERMAL_CDSP_MODE_TURBO;
    if (!g) {
        if (out) *out = local;
        return;
    }

    /* Serialize thermal sampling, tier evaluation, callback dispatch, and state commit under
     * cdsp_cb_mu (strict lock order: cdsp_cb_mu -> headroom_mu). Guarantees:
     *   1. q4_thermal_guard_set_cdsp_cb(g, NULL, NULL) waits for any in-flight cb (0 cb_user UAF).
     *   2. Concurrent callers cannot reorder thermal-cliff RPC delivery.
     *   3. Non-zero cb return leaves last_cdsp_tier/last_cdsp_power_mode uncommitted so retries run. */
    pthread_mutex_lock(&g->cdsp_cb_mu);

    const int32_t st = q4_thermal_guard_status(g);
    const float   hr = q4_thermal_guard_headroom_10s(g);

    const q4_thermal_cdsp_tier_t prev_tier =
        (q4_thermal_cdsp_tier_t)atomic_load_explicit(&g->last_cdsp_tier, memory_order_acquire);
    const uint32_t prev_mode =
        atomic_load_explicit(&g->last_cdsp_power_mode, memory_order_acquire);
    const q4_thermal_cdsp_tier_t next_tier =
        q4_thermal_guard_eval_cdsp_tier(st, hr, prev_tier);

    uint32_t mode = Q4_THERMAL_CDSP_MODE_TURBO;
    uint32_t fallback_sleep = 0u;
    switch (next_tier) {
        case Q4_THERMAL_CDSP_TIER_3_CLIFF:
            mode = Q4_THERMAL_CDSP_MODE_T3;
            if (st >= Q4_THERMAL_EMERGENCY) {
                fallback_sleep = atomic_load_explicit(&g->emergency_ms, memory_order_relaxed);
            } else if (st >= Q4_THERMAL_CRITICAL) {
                fallback_sleep = atomic_load_explicit(&g->critical_ms, memory_order_relaxed);
            } else if (st >= Q4_THERMAL_SEVERE) {
                fallback_sleep = atomic_load_explicit(&g->severe_ms, memory_order_relaxed);
            } else {
                fallback_sleep = q4_thermal_guard_proactive_cooldown_ms(g, hr);
            }
            break;
        case Q4_THERMAL_CDSP_TIER_2_HOT:
            mode = Q4_THERMAL_CDSP_MODE_T2;
            break;
        case Q4_THERMAL_CDSP_TIER_1_WARM:
            mode = Q4_THERMAL_CDSP_MODE_T1;
            break;
        case Q4_THERMAL_CDSP_TIER_0_BURST:
        default:
            mode = is_decode_phase ? Q4_THERMAL_CDSP_MODE_DECODE_BW_OPT
                                   : Q4_THERMAL_CDSP_MODE_TURBO;
            break;
    }

    const bool want_change = (prev_mode != mode) || (prev_tier != next_tier);
    bool changed = false;
    if (want_change) {
        int32_t cb_rc = 0;
        if (g->cdsp_cb) {
            cb_rc = g->cdsp_cb(mode, g->cdsp_cb_user);
        }
        if (cb_rc == 0) {
            atomic_store_explicit(&g->last_cdsp_power_mode, mode, memory_order_release);
            atomic_store_explicit(&g->last_cdsp_tier, (uint32_t)next_tier, memory_order_release);
            atomic_fetch_add_explicit(&g->stat_cdsp_transitions, 1ULL, memory_order_relaxed);
            changed = true;
        }
    }

    pthread_mutex_unlock(&g->cdsp_cb_mu);

    local.tier              = next_tier;
    local.cdsp_power_mode   = mode;
    local.fallback_sleep_ms = fallback_sleep;
    local.prefer_non_prime  = (next_tier >= Q4_THERMAL_CDSP_TIER_2_HOT);
    local.release_gpu_peel  = (next_tier >= Q4_THERMAL_CDSP_TIER_2_HOT);
    local.tier_changed      = changed;
    if (out) *out = local;
}

static inline bool tg_is_cancelled(const _Atomic bool *cancel_flag,
                                   q4_thermal_cancel_cb_t cancel_cb,
                                   void *cancel_user) {
    if (cancel_flag && atomic_load_explicit(cancel_flag, memory_order_acquire)) return true;
    if (cancel_cb && cancel_cb(cancel_user)) return true;
    return false;
}

q4_thermal_wait_rc_t q4_thermal_guard_check_and_cooldown(q4_thermal_guard_t *g,
                                                         const _Atomic bool *cancel_flag,
                                                         q4_thermal_cancel_cb_t cancel_cb,
                                                         void *cancel_user,
                                                         uint32_t *out_slept_ms) {
    if (out_slept_ms) *out_slept_ms = 0u;
    if (!g) return Q4_THERMAL_OK;
    atomic_fetch_add_explicit(&g->stat_checks, 1ULL, memory_order_relaxed);

    int32_t st = q4_thermal_guard_status(g);
    uint32_t status_ms = 0u;
    if (st >= Q4_THERMAL_EMERGENCY) {
        status_ms = atomic_load_explicit(&g->emergency_ms, memory_order_relaxed);
    } else if (st >= Q4_THERMAL_CRITICAL) {
        status_ms = atomic_load_explicit(&g->critical_ms, memory_order_relaxed);
    } else if (st >= Q4_THERMAL_SEVERE) {
        status_ms = atomic_load_explicit(&g->severe_ms, memory_order_relaxed);
    }

    float hr_10s = q4_thermal_guard_headroom_10s(g);
    uint32_t proactive_ms = q4_thermal_guard_proactive_cooldown_ms(g, hr_10s);
    uint32_t target_ms = (status_ms >= proactive_ms) ? status_ms : proactive_ms;

    /* Zero overhead below SEVERE when 10s headroom is unavailable (NaN) or healthy! */
    if (target_ms == 0u) {
        return Q4_THERMAL_OK;
    }

    if (status_ms == 0u && proactive_ms > 0u) {
        atomic_fetch_add_explicit(&g->stat_proactive_events, 1ULL, memory_order_relaxed);
    }
    atomic_fetch_add_explicit(&g->stat_cooldowns, 1ULL, memory_order_relaxed);

    uint64_t t0_ns = q4_now_ns();
    uint32_t rem_ms = target_ms;
    while (rem_ms > 0u) {
        if (tg_is_cancelled(cancel_flag, cancel_cb, cancel_user)) {
            uint32_t elapsed = (uint32_t)((q4_now_ns() - t0_ns) / 1000000ULL);
            atomic_fetch_add_explicit(&g->stat_cancels, 1ULL, memory_order_relaxed);
            atomic_fetch_add_explicit(&g->stat_sleep_ms, (uint64_t)elapsed, memory_order_relaxed);
            if (out_slept_ms) *out_slept_ms = elapsed;
            return Q4_THERMAL_CANCELLED;
        }
        uint32_t slice = (rem_ms > Q4_THERMAL_POLL_SLICE_MS) ? Q4_THERMAL_POLL_SLICE_MS : rem_ms;
        tg_sleep_ms(slice);
        rem_ms -= slice;
    }

    if (tg_is_cancelled(cancel_flag, cancel_cb, cancel_user)) {
        uint32_t elapsed = (uint32_t)((q4_now_ns() - t0_ns) / 1000000ULL);
        atomic_fetch_add_explicit(&g->stat_cancels, 1ULL, memory_order_relaxed);
        atomic_fetch_add_explicit(&g->stat_sleep_ms, (uint64_t)elapsed, memory_order_relaxed);
        if (out_slept_ms) *out_slept_ms = elapsed;
        return Q4_THERMAL_CANCELLED;
    }

    uint32_t elapsed = (uint32_t)((q4_now_ns() - t0_ns) / 1000000ULL);
    atomic_fetch_add_explicit(&g->stat_sleep_ms, (uint64_t)elapsed, memory_order_relaxed);
    if (out_slept_ms) *out_slept_ms = elapsed;
    return Q4_THERMAL_COOLED;
}

void q4_thermal_guard_get_stats(const q4_thermal_guard_t *g,
                                q4_thermal_guard_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->last_headroom_10s = (float)NAN;
    if (!g) return;
    out->ndk_loaded          = g->ndk_loaded;
    out->last_status         = atomic_load_explicit(&g->cached_status, memory_order_acquire);
    out->checks              = atomic_load_explicit(&g->stat_checks, memory_order_relaxed);
    out->cooldown_events     = atomic_load_explicit(&g->stat_cooldowns, memory_order_relaxed);
    out->cancel_breaks       = atomic_load_explicit(&g->stat_cancels, memory_order_relaxed);
    out->total_sleep_ms      = atomic_load_explicit(&g->stat_sleep_ms, memory_order_relaxed);
    out->headroom_ndk_loaded = g->headroom_ndk_loaded;
    out->last_headroom_10s   = tg_u32_to_f32(atomic_load_explicit(&g->cached_headroom_bits, memory_order_acquire));
    out->headroom_polls        = atomic_load_explicit(&g->stat_headroom_polls, memory_order_relaxed);
    out->proactive_events      = atomic_load_explicit(&g->stat_proactive_events, memory_order_relaxed);
    out->last_cdsp_tier        = atomic_load_explicit(&g->last_cdsp_tier, memory_order_acquire);
    out->last_cdsp_power_mode  = atomic_load_explicit(&g->last_cdsp_power_mode, memory_order_acquire);
    out->cdsp_tier_transitions = atomic_load_explicit(&g->stat_cdsp_transitions, memory_order_relaxed);
}

void q4_thermal_guard_reset_critical_hysteresis(q4_thermal_guard_t *g) {
    if (!g) return;
    pthread_mutex_lock(&g->cdsp_cb_mu);
    atomic_store_explicit(&g->critical_active, false, memory_order_release);
    atomic_store_explicit(&g->critical_since_ms, 0ULL, memory_order_release);
    pthread_mutex_unlock(&g->cdsp_cb_mu);
}

bool q4_thermal_guard_should_hard_unload(q4_thermal_guard_t *g,
                                         int32_t thermal_status,
                                         uint64_t now_ms,
                                         uint64_t *out_sustained_ms_opt) {
    if (out_sustained_ms_opt) *out_sustained_ms_opt = 0ULL;
    if (thermal_status >= Q4_THERMAL_EMERGENCY) {
        if (out_sustained_ms_opt) *out_sustained_ms_opt = Q4_THERMAL_CRITICAL_UNLOAD_HYSTERESIS_MS;
        return true;
    }
    if (!g) {
        return false;
    }
    if (thermal_status < Q4_THERMAL_CRITICAL) {
        pthread_mutex_lock(&g->cdsp_cb_mu);
        atomic_store_explicit(&g->critical_active, false, memory_order_release);
        atomic_store_explicit(&g->critical_since_ms, 0ULL, memory_order_release);
        pthread_mutex_unlock(&g->cdsp_cb_mu);
        return false;
    }

    pthread_mutex_lock(&g->cdsp_cb_mu);
    const bool was_active = atomic_load_explicit(&g->critical_active, memory_order_acquire);
    uint64_t since = atomic_load_explicit(&g->critical_since_ms, memory_order_acquire);
    if (!was_active || now_ms < since) {
        since = now_ms;
        atomic_store_explicit(&g->critical_since_ms, since, memory_order_release);
        atomic_store_explicit(&g->critical_active, true, memory_order_release);
        atomic_fetch_add_explicit(&g->stat_transient_critical_absorbed, 1ULL, memory_order_relaxed);
        pthread_mutex_unlock(&g->cdsp_cb_mu);
        if (out_sustained_ms_opt) *out_sustained_ms_opt = 0ULL;
        return false;
    }
    const uint64_t elapsed = now_ms - since;
    pthread_mutex_unlock(&g->cdsp_cb_mu);
    if (out_sustained_ms_opt) *out_sustained_ms_opt = elapsed;
    if (elapsed >= Q4_THERMAL_CRITICAL_UNLOAD_HYSTERESIS_MS) {
        return true;
    }
    atomic_fetch_add_explicit(&g->stat_transient_critical_absorbed, 1ULL, memory_order_relaxed);
    return false;
}

/* ============================================================================
 * RAM-Tiered ZRAM-Safe Hysteresis Watermarks
 * ============================================================================ */
void q4_mem_watermarks_for_tier(double mem_total_mb,
                                bool streaming_kv,
                                q4_mem_watermarks_t *out) {
    if (!out) return;
    const bool is_16g = (mem_total_mb >= Q4_MEM_TIER_16GB_MIN_MB);
    double low  = is_16g ? Q4_MEM_WM_16GB_LOW_MB  : Q4_MEM_WM_12GB_LOW_MB;
    double high = is_16g ? Q4_MEM_WM_16GB_HIGH_MB : Q4_MEM_WM_12GB_HIGH_MB;
    if (streaming_kv) {
        if (low  < Q4_MEM_WM_STREAM_KV_LOW_MB)  low  = Q4_MEM_WM_STREAM_KV_LOW_MB;
        if (high < Q4_MEM_WM_STREAM_KV_HIGH_MB) high = Q4_MEM_WM_STREAM_KV_HIGH_MB;
    }
    out->low_mb       = low;
    out->high_mb      = high;
    out->is_16gb_plus = is_16g;
    out->streaming_kv = streaming_kv;
}

bool q4_mem_watermark_eval(double mem_avail_mb,
                           const q4_mem_watermarks_t *wm,
                           bool prev_under_pressure) {
    /* Negative or non-finite values indicate an unreadable/unknown reading;
     * 0.0 MiB is a valid critical low-memory reading and MUST trigger pressure. */
    if (!wm || !isfinite(mem_avail_mb) || mem_avail_mb < 0.0) return prev_under_pressure;
    if (!prev_under_pressure) {
        return mem_avail_mb < wm->low_mb;
    }
    return mem_avail_mb < wm->high_mb;
}

/* ============================================================================
 * Exact .q4rm Header + Tensor Directory Dense-Byte Probe
 * ============================================================================ */
static inline bool tg_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return false;
    *out = a + b;
    return true;
}

static inline bool tg_u64_fits_size(uint64_t v) {
#if SIZE_MAX < UINT64_MAX
    return v <= (uint64_t)SIZE_MAX;
#else
    (void)v;
    return true;
#endif
}

int q4_rm_probe_exact_dense_bytes(const char *q4rm_path, q4_rm_dense_probe_t *out) {
    if (!q4rm_path || !q4rm_path[0] || !out) return -1;
    memset(out, 0, sizeof(*out));

#ifndef O_NONBLOCK
#define O_NONBLOCK 0
#endif
    int fd = open(q4rm_path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return -1;

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < (off_t)sizeof(q4_rm_header_t)) {
        close(fd);
        return -1;
    }
    int fl = fcntl(fd, F_GETFL);
    if (fl < 0 || fcntl(fd, F_SETFL, fl & ~O_NONBLOCK) != 0) {
        close(fd);
        return -1;
    }
    out->file_total_bytes = (uint64_t)st.st_size;

    q4_rm_header_t hdr;
    ssize_t nr = pread(fd, &hdr, sizeof(hdr), 0);
    if (nr != (ssize_t)sizeof(hdr) ||
        hdr.magic != Q4_MAGIC_RM ||
        hdr.version != Q4_FORMAT_VERSION ||
        hdr.header_bytes != sizeof(q4_rm_header_t)) {
        close(fd);
        return -1;
    }

    out->hdr_dense_data_bytes  = hdr.dense_data_bytes;
    out->hdr_expert_data_bytes = hdr.expert_data_bytes;

    if (hdr.tensor_count > 0ULL) {
        if (hdr.tensor_count > 65536ULL) {
            (void)q4_fadvise_dontneed(fd, 0, 0);
            close(fd);
            return -1;
        }
        const uint64_t dir_bytes = hdr.tensor_count * (uint64_t)sizeof(q4_tensor_desc_t);
        if (hdr.tensor_dir_off > out->file_total_bytes ||
            dir_bytes > out->file_total_bytes - hdr.tensor_dir_off ||
            !tg_u64_fits_size(dir_bytes)) {
            (void)q4_fadvise_dontneed(fd, 0, 0);
            close(fd);
            return -1;
        }
        q4_tensor_desc_t *tds = (q4_tensor_desc_t *)malloc((size_t)dir_bytes);
        if (!tds) {
            (void)q4_fadvise_dontneed(fd, 0, 0);
            close(fd);
            return -1;
        }
        size_t got = 0u;
        bool ok = true;
        while (got < (size_t)dir_bytes) {
            ssize_t r = pread(fd, (uint8_t *)tds + got, (size_t)dir_bytes - got,
                              (off_t)(hdr.tensor_dir_off + (uint64_t)got));
            if (r < 0) {
                if (errno == EINTR) continue;
                ok = false;
                break;
            }
            if (r == 0) { ok = false; break; }
            got += (size_t)r;
        }
        if (!ok) {
            free(tds);
            (void)q4_fadvise_dontneed(fd, 0, 0);
            close(fd);
            return -1;
        }

        uint64_t trunk_b = 0ULL, lm_b = 0ULL, mtp_b = 0ULL, stream_b = 0ULL;
        uint32_t n_res = 0u, n_str = 0u;
        for (uint64_t i = 0ULL; i < hdr.tensor_count; i++) {
            const q4_tensor_desc_t *td = &tds[i];
            const bool is_stream = ((td->flags & Q4_TFLAG_ODIRECT_STREAM) != 0u) ||
                                   (td->tensor_id == Q4_TID_TOKEN_EMBD) ||
                                   (td->region_hint == Q4_MHINT_EMBD_ODIRECT);
            if (is_stream) {
                if (!tg_add_u64(stream_b, td->byte_size, &stream_b)) { ok = false; break; }
                n_str++;
                continue;
            }
            n_res++;
            if (td->tensor_id == Q4_TID_OUTPUT_LM_HEAD ||
                td->region_hint == Q4_MHINT_LM_HEAD) {
                if (!tg_add_u64(lm_b, td->byte_size, &lm_b)) { ok = false; break; }
            } else if (td->layer_id == Q4_MTP_LAYER_ID ||
                       td->region_hint == Q4_MHINT_MTP_DENSE) {
                if (!tg_add_u64(mtp_b, td->byte_size, &mtp_b)) { ok = false; break; }
            } else {
                if (!tg_add_u64(trunk_b, td->byte_size, &trunk_b)) { ok = false; break; }
            }
        }
        free(tds);

        uint64_t res_tot = 0ULL;
        if (!ok || !tg_add_u64(trunk_b, lm_b, &res_tot) || !tg_add_u64(res_tot, mtp_b, &res_tot)) {
            (void)q4_fadvise_dontneed(fd, 0, 0);
            close(fd);
            return -1;
        }
        out->trunk_dense_bytes          = trunk_b;
        out->lm_head_bytes              = lm_b;
        out->mtp_dense_bytes            = mtp_b;
        out->odirect_stream_bytes       = stream_b;
        out->exact_resident_dense_bytes = res_tot;
        out->n_resident_tensors         = n_res;
        out->n_streamed_tensors         = n_str;
        out->used_tensor_dir            = true;
    }

    if (!out->used_tensor_dir) {
        /* Fallback ONLY when tensor_count == 0 (synthetic minimal header): use header fields,
         * NEVER total file size! */
        uint64_t res_tot = 0ULL;
        if (!tg_add_u64(hdr.dense_data_bytes, hdr.lm_head_data_bytes, &res_tot) ||
            !tg_add_u64(res_tot, hdr.mtp_data_bytes, &res_tot)) {
            (void)q4_fadvise_dontneed(fd, 0, 0);
            close(fd);
            return -1;
        }
        out->trunk_dense_bytes          = hdr.dense_data_bytes;
        out->lm_head_bytes              = hdr.lm_head_data_bytes;
        out->mtp_dense_bytes            = hdr.mtp_data_bytes;
        out->odirect_stream_bytes       = hdr.embd_data_bytes;
        out->exact_resident_dense_bytes = res_tot;
    }

    (void)q4_fadvise_dontneed(fd, 0, 0);
    close(fd);
    return 0;
}

/* ============================================================================
 * Non-Prime & cpu0-IRQ-Safe Worker Pinning + nice(+4) + KMP_BLOCKTIME=0 Init
 * ============================================================================ */
static uint32_t popcount_u64(uint64_t x) {
    uint32_t c = 0u;
    while (x != 0ULL) {
        x &= (x - 1ULL);
        c++;
    }
    return c;
}

uint64_t q4_cpu_build_irq_safe_mask(uint32_t n_cpus) {
    if (n_cpus == 0u) return 0ULL;
    if (n_cpus > 64u) n_cpus = 64u;
    uint64_t full_mask = (n_cpus == 64u) ? UINT64_MAX : ((1ULL << n_cpus) - 1ULL);
    /* #1519: Avoid Linux IRQ core cpu0 whenever n_cpus >= 4; graceful fallback on small hosts */
    if (n_cpus >= 4u) {
        return full_mask & ~1ULL;
    }
    return full_mask;
}

uint64_t q4_cpu_build_non_prime_mask(const uint64_t *max_freq_khz, uint32_t n_cpus) {
    if (!max_freq_khz || n_cpus == 0u) return 0ULL;
    if (n_cpus > 64u) n_cpus = 64u;

    uint64_t full_mask = (n_cpus == 64u) ? UINT64_MAX : ((1ULL << n_cpus) - 1ULL);
    if (n_cpus <= 2u) return full_mask;

    uint64_t max_f = 0ULL;
    uint64_t min_f = UINT64_MAX;
    uint32_t valid = 0u;
    for (uint32_t i = 0u; i < n_cpus; i++) {
        if (max_freq_khz[i] > 0ULL) {
            if (max_freq_khz[i] > max_f) max_f = max_freq_khz[i];
            if (max_freq_khz[i] < min_f) min_f = max_freq_khz[i];
            valid++;
        }
    }

    uint64_t mask = full_mask;
    if (valid >= 3u && max_f > 0ULL && max_f != min_f) {
        uint64_t non_prime = 0ULL;
        uint32_t np_count  = 0u;
        for (uint32_t i = 0u; i < n_cpus; i++) {
            if (max_freq_khz[i] > 0ULL && max_freq_khz[i] < max_f) {
                non_prime |= (1ULL << i);
                np_count++;
            }
        }
        if (np_count >= 2u) mask = non_prime;
    }

    /* #1519: Strictly avoid Linux IRQ core cpu0 when n_cpus >= 4 and >= 2 cores remain */
    if (n_cpus >= 4u && (mask & 1ULL) != 0ULL && popcount_u64(mask & ~1ULL) >= 2u) {
        mask &= ~1ULL;
    }
    return mask;
}

static pthread_once_t g_np_mask_once = PTHREAD_ONCE_INIT;
static uint64_t       g_np_mask      = 0ULL;
static uint32_t       g_np_ncpus     = 0u;

static void detect_non_prime_once(void) {
    long n_on = sysconf(_SC_NPROCESSORS_CONF);
    if (n_on <= 0L) n_on = sysconf(_SC_NPROCESSORS_ONLN);
    if (n_on <= 0L) n_on = 1L;
    if (n_on > 64L) n_on = 64L;
    g_np_ncpus = (uint32_t)n_on;

    uint64_t freqs[64];
    memset(freqs, 0, sizeof(freqs));
    for (uint32_t i = 0u; i < g_np_ncpus; i++) {
        char path[96];
        snprintf(path, sizeof(path),
                 "/sys/devices/system/cpu/cpu%u/cpufreq/cpuinfo_max_freq", i);
        FILE *f = fopen(path, "r");
        if (f) {
            unsigned long long khz = 0ULL;
            if (fscanf(f, "%llu", &khz) == 1) freqs[i] = (uint64_t)khz;
            fclose(f);
        }
    }
    g_np_mask = q4_cpu_build_non_prime_mask(freqs, g_np_ncpus);
}

uint64_t q4_cpu_detect_non_prime_mask(uint32_t *out_n_cpus) {
    pthread_once(&g_np_mask_once, detect_non_prime_once);
    if (out_n_cpus) *out_n_cpus = g_np_ncpus;
    return g_np_mask;
}

int q4_thread_pin_non_prime(bool is_io_worker) {
    uint32_t ncpus = 0u;
    uint64_t mask = q4_cpu_detect_non_prime_mask(&ncpus);
    uint64_t full = (ncpus >= 64u) ? UINT64_MAX : ((ncpus > 0u) ? ((1ULL << ncpus) - 1ULL) : 0ULL);

#if defined(__linux__) || defined(__ANDROID__)
    if (mask != 0ULL && mask != full) {
        cpu_set_t cur, cs;
        bool has_cur = (sched_getaffinity(0, sizeof(cur), &cur) == 0);
        CPU_ZERO(&cs);
        for (uint32_t i = 0u; i < ncpus && i < (uint32_t)CPU_SETSIZE; i++) {
            if ((mask & (1ULL << i)) != 0ULL && (!has_cur || CPU_ISSET((int)i, &cur))) {
                CPU_SET((int)i, &cs);
            }
        }
        if (CPU_COUNT(&cs) > 0) {
            (void)sched_setaffinity(0, sizeof(cs), &cs);
        }
    }
    if (is_io_worker) {
        (void)setpriority(PRIO_PROCESS, 0, 4);
    }
#else
    (void)mask;
    (void)full;
    (void)is_io_worker;
#endif
    return 0;
}

int q4_thread_pin_avoid_cpu0(void) {
#if defined(__linux__) || defined(__ANDROID__)
    uint32_t ncpus = 0u;
    (void)q4_cpu_detect_non_prime_mask(&ncpus);
    if (ncpus < 4u) return 0;
    cpu_set_t cur;
    if (sched_getaffinity(0, sizeof(cur), &cur) != 0) return 0;
    if (CPU_ISSET(0, &cur) && CPU_COUNT(&cur) >= 2) {
        CPU_CLR(0, &cur);
        (void)sched_setaffinity(0, sizeof(cur), &cur);
    }
#endif
    return 0;
}

static pthread_once_t g_env_init_once = PTHREAD_ONCE_INIT;

static void runtime_init_env_once(void) {
    /* Prevent OpenMP / libomp worker pools from busy-spinning on big/Prime cores */
    (void)setenv("KMP_BLOCKTIME", "0", 0);
}

void q4_runtime_init_env(void) {
    pthread_once(&g_env_init_once, runtime_init_env_once);
}
