/*
 * adpf_hint.c - BS-A1 / v4.1 Android ADPF (APerformanceHint) Multi-TID CPU+GPU session helper
 *
 * Clones src/vision_enc.c's proven runtime dlopen("libandroid.so") pattern with
 * zero extra DT_NEEDED, protecting active inference + registered worker pools
 * (e.g., expert_cache I/O & engram_ufs threads) from Android Doze/EAS little-core
 * throttling via APerformanceHint_createSession / APerformanceHint_setThreads
 * while strictly preserving battery life via setPreferPowerEfficiency(true) on
 * idle or thermal >= 2.
 *
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 */
#define _GNU_SOURCE
#include "adpf_hint.h"

#include <dlfcn.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#if defined(__linux__) || defined(__ANDROID__)
#include <sys/syscall.h>
#endif

typedef struct APerformanceHintManager APerformanceHintManager;
typedef struct APerformanceHintSession APerformanceHintSession;

typedef APerformanceHintManager *(*q4_adpf_get_mgr_fn)(void);
typedef APerformanceHintSession *(*q4_adpf_create_fn)(
    APerformanceHintManager *, const int32_t *, size_t, int64_t);
typedef void    (*q4_adpf_close_fn)(APerformanceHintSession *);
typedef int     (*q4_adpf_report_fn)(APerformanceHintSession *, int64_t);
typedef int64_t (*q4_adpf_rate_fn)(APerformanceHintManager *);
typedef int     (*q4_adpf_pref_eff_fn)(APerformanceHintSession *, bool);
typedef int     (*q4_adpf_workload_inc_fn)(APerformanceHintSession *, bool, bool, const char *);
typedef int     (*q4_adpf_set_threads_fn)(APerformanceHintSession *, const pid_t *, size_t);

#define Q4_ADPF_TARGET_NS        4000000LL   /* 4 ms target -> immediate OPP boost for active turns */
#define Q4_ADPF_MIN_INTERVAL_NS  1000000LL   /* >= 1 ms floor */
#define Q4_ADPF_MAX_INTERVAL_NS 10000000LL   /* <= 10 ms ceiling */

struct q4_adpf_hint {
    pthread_mutex_t mu;
    bool            has_gpu;
    bool            in_work;
    bool            prefer_power_eff;
    bool            dl_unavailable;
    int             thermal_lvl;
    int32_t         base_tid;
    int32_t         active_worker_tid;
    int32_t         extra_tids[Q4_ADPF_MAX_TIDS];
    size_t          extra_tid_count;
    int32_t         applied_tids[Q4_ADPF_MAX_TIDS];
    size_t          applied_tid_count;
    uint64_t        set_threads_calls;
    int64_t         target_ns;
    int64_t         min_interval_ns;
    int64_t         last_report_ns;
    void                    *dl;
    APerformanceHintSession *sess;
    q4_adpf_close_fn         fn_close;
    q4_adpf_report_fn        fn_report;
    q4_adpf_pref_eff_fn      fn_pref_eff;
    q4_adpf_workload_inc_fn  fn_workload_inc;
    q4_adpf_set_threads_fn   fn_set_threads;
};

static int64_t adpf_now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0LL;
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

static bool adpf_tid_in_list(const int32_t *list, size_t count, int32_t tid) {
    for (size_t i = 0u; i < count; i++) {
        if (list[i] == tid) return true;
    }
    return false;
}

/* Build deterministic deduplicated effective TID list:
 *   1. base_tid (driver / server thread)
 *   2. active_worker_tid (current inference request thread, while in_work)
 *   3. persistent registered worker TIDs (expert_cache I/O pool, engram_ufs, etc.)
 * Bounded strictly to Q4_ADPF_MAX_TIDS. Caller holds h->mu. */
static size_t adpf_build_tid_list_locked(const q4_adpf_hint_t *h,
                                         int32_t out[Q4_ADPF_MAX_TIDS]) {
    size_t nt = 0u;
    if (h->base_tid > 0) {
        out[nt++] = h->base_tid;
    }
    if (h->in_work && h->active_worker_tid > 0 &&
        !adpf_tid_in_list(out, nt, h->active_worker_tid) &&
        nt < Q4_ADPF_MAX_TIDS) {
        out[nt++] = h->active_worker_tid;
    }
    for (size_t i = 0u; i < h->extra_tid_count && nt < Q4_ADPF_MAX_TIDS; i++) {
        int32_t tid = h->extra_tids[i];
        if (tid > 0 && !adpf_tid_in_list(out, nt, tid)) {
            out[nt++] = tid;
        }
    }
    return nt;
}

static int32_t adpf_fallback_primary_tid_locked(const q4_adpf_hint_t *h,
                                                const int32_t *tids,
                                                size_t nt) {
    if (h->in_work && h->active_worker_tid > 0) return h->active_worker_tid;
    if (h->base_tid > 0) return h->base_tid;
    return (nt > 0u) ? tids[0] : 0;
}

static int adpf_call_set_threads_locked(q4_adpf_hint_t *h,
                                        const int32_t *tids,
                                        size_t nt) {
    if (!h->sess || !h->fn_set_threads || nt == 0u || nt > Q4_ADPF_MAX_TIDS) {
        return -1;
    }
    pid_t ptids[Q4_ADPF_MAX_TIDS];
    for (size_t i = 0u; i < nt; i++) {
        ptids[i] = (pid_t)tids[i];
    }
    return h->fn_set_threads(h->sess, ptids, nt);
}

static void adpf_sync_threads_locked(q4_adpf_hint_t *h) {
    if (!h->sess || !h->fn_set_threads) return;

    int32_t tids[Q4_ADPF_MAX_TIDS];
    size_t nt = adpf_build_tid_list_locked(h, tids);
    if (nt == 0u) return;

    if (nt == h->applied_tid_count &&
        memcmp(tids, h->applied_tids, nt * sizeof(int32_t)) == 0) {
        return;
    }

    if (adpf_call_set_threads_locked(h, tids, nt) == 0) {
        memcpy(h->applied_tids, tids, nt * sizeof(int32_t));
        h->applied_tid_count = nt;
        h->set_threads_calls++;
        return;
    }

    /* Fail-safe defense: if a registered worker thread exited before unregistering,
     * retry with just the active/base thread so the primary inference thread never
     * loses ADPF scheduling hints. */
    if (nt > 1u) {
        int32_t fallback = adpf_fallback_primary_tid_locked(h, tids, nt);
        if (fallback > 0) {
            int32_t single[1] = { fallback };
            if (adpf_call_set_threads_locked(h, single, 1u) == 0) {
                h->applied_tids[0]   = fallback;
                h->applied_tid_count = 1u;
                h->set_threads_calls++;
            }
        }
    }
}

static void adpf_open_locked(q4_adpf_hint_t *h) {
    if (h->sess || h->dl_unavailable) return;

    int32_t tids[Q4_ADPF_MAX_TIDS];
    size_t nt = adpf_build_tid_list_locked(h, tids);
    if (nt == 0u) return;

    /* Fail-closed runtime dlopen("libandroid.so") -> ZERO extra DT_NEEDED on any binary! */
    void *dl = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
        h->dl_unavailable = true;
        return;
    }

    q4_adpf_get_mgr_fn get_mgr = (q4_adpf_get_mgr_fn)(uintptr_t)dlsym(dl, "APerformanceHint_getManager");
    q4_adpf_create_fn  create  = (q4_adpf_create_fn)(uintptr_t)dlsym(dl, "APerformanceHint_createSession");
    q4_adpf_close_fn   close_f = (q4_adpf_close_fn)(uintptr_t)dlsym(dl, "APerformanceHint_closeSession");
    if (!get_mgr || !create || !close_f) {
        dlclose(dl);
        h->dl_unavailable = true;
        return;
    }

    APerformanceHintManager *mgr = get_mgr();
    if (!mgr) {
        dlclose(dl);
        h->dl_unavailable = true;
        return;
    }

    APerformanceHintSession *sess = create(mgr, tids, nt, h->target_ns);
    if (!sess && nt > 1u) {
        int32_t fallback = adpf_fallback_primary_tid_locked(h, tids, nt);
        if (fallback > 0) {
            int32_t single[1] = { fallback };
            sess = create(mgr, single, 1u, h->target_ns);
            if (sess) {
                tids[0] = fallback;
                nt      = 1u;
            }
        }
    }
    if (!sess) {
        dlclose(dl);
        return;
    }

    h->dl              = dl;
    h->sess            = sess;
    h->fn_close        = close_f;
    h->fn_report       = (q4_adpf_report_fn)(uintptr_t)dlsym(dl, "APerformanceHint_reportActualWorkDuration");
    h->fn_pref_eff     = (q4_adpf_pref_eff_fn)(uintptr_t)dlsym(dl, "APerformanceHint_setPreferPowerEfficiency");
    h->fn_workload_inc = (q4_adpf_workload_inc_fn)(uintptr_t)dlsym(dl, "APerformanceHint_notifyWorkloadIncrease");
    h->fn_set_threads  = (q4_adpf_set_threads_fn)(uintptr_t)dlsym(dl, "APerformanceHint_setThreads");

    q4_adpf_rate_fn rate_f = (q4_adpf_rate_fn)(uintptr_t)dlsym(dl, "APerformanceHint_getPreferredUpdateRateNanos");
    if (rate_f) {
        int64_t r = rate_f(mgr);
        if (r > 0) {
            if (r < Q4_ADPF_MIN_INTERVAL_NS) r = Q4_ADPF_MIN_INTERVAL_NS;
            if (r > Q4_ADPF_MAX_INTERVAL_NS) r = Q4_ADPF_MAX_INTERVAL_NS;
            h->min_interval_ns = r;
        }
    }

    memcpy(h->applied_tids, tids, nt * sizeof(int32_t));
    h->applied_tid_count = nt;
    if (h->fn_pref_eff) {
        (void)h->fn_pref_eff(h->sess, h->prefer_power_eff);
    }
}

static void adpf_close_locked(q4_adpf_hint_t *h) {
    if (h->sess && h->fn_close) {
        if (h->fn_pref_eff) (void)h->fn_pref_eff(h->sess, true);
        h->fn_close(h->sess);
        h->sess = NULL;
    }
    if (h->dl) {
        dlclose(h->dl);
        h->dl = NULL;
    }
    h->fn_close          = NULL;
    h->fn_report         = NULL;
    h->fn_pref_eff       = NULL;
    h->fn_workload_inc   = NULL;
    h->fn_set_threads    = NULL;
    h->active_worker_tid = 0;
    h->applied_tid_count = 0u;
}

int32_t q4_adpf_current_tid(void) {
#if defined(__linux__) || defined(__ANDROID__)
    return (int32_t)syscall(SYS_gettid);
#else
    return 0;
#endif
}

q4_adpf_hint_t *q4_adpf_hint_create(bool has_gpu) {
    q4_adpf_hint_t *h = (q4_adpf_hint_t *)calloc(1, sizeof(*h));
    if (!h) return NULL;
    pthread_mutex_init(&h->mu, NULL);
    h->has_gpu          = has_gpu;
    h->in_work          = false;
    h->prefer_power_eff = true;
    h->dl_unavailable   = false;
    h->thermal_lvl      = 0;
    h->target_ns        = Q4_ADPF_TARGET_NS;
    h->min_interval_ns  = Q4_ADPF_MAX_INTERVAL_NS;
    return h;
}

void q4_adpf_hint_attach_base_tid(q4_adpf_hint_t *h, int32_t tid) {
    if (!h) return;
    if (tid <= 0) tid = q4_adpf_current_tid();
    if (tid <= 0) return;
    pthread_mutex_lock(&h->mu);
    h->base_tid = tid;
    if (!h->sess) {
        adpf_open_locked(h);
    } else {
        adpf_sync_threads_locked(h);
    }
    pthread_mutex_unlock(&h->mu);
}

void q4_adpf_hint_close_session(q4_adpf_hint_t *h) {
    if (!h) return;
    pthread_mutex_lock(&h->mu);
    h->in_work          = false;
    h->prefer_power_eff = true;
    adpf_close_locked(h);
    pthread_mutex_unlock(&h->mu);
}

void q4_adpf_hint_destroy(q4_adpf_hint_t *h) {
    if (!h) return;
    q4_adpf_hint_close_session(h);
    pthread_mutex_destroy(&h->mu);
    free(h);
}

int q4_adpf_hint_register_tid(q4_adpf_hint_t *h, int32_t tid) {
    if (!h) return -1;
    if (tid <= 0) tid = q4_adpf_current_tid();
    if (tid <= 0) return -1;

    pthread_mutex_lock(&h->mu);
    if (adpf_tid_in_list(h->extra_tids, h->extra_tid_count, tid)) {
        pthread_mutex_unlock(&h->mu);
        return 0;
    }
    if (h->extra_tid_count >= Q4_ADPF_MAX_TIDS) {
        pthread_mutex_unlock(&h->mu);
        return -1;
    }
    h->extra_tids[h->extra_tid_count++] = tid;
    if (h->sess) {
        adpf_sync_threads_locked(h);
    }
    pthread_mutex_unlock(&h->mu);
    return 0;
}

int q4_adpf_hint_unregister_tid(q4_adpf_hint_t *h, int32_t tid) {
    if (!h) return -1;
    if (tid <= 0) tid = q4_adpf_current_tid();
    if (tid <= 0) return -1;

    pthread_mutex_lock(&h->mu);
    for (size_t i = 0u; i < h->extra_tid_count; i++) {
        if (h->extra_tids[i] == tid) {
            for (size_t j = i + 1u; j < h->extra_tid_count; j++) {
                h->extra_tids[j - 1u] = h->extra_tids[j];
            }
            h->extra_tid_count--;
            if (h->sess) {
                adpf_sync_threads_locked(h);
            }
            pthread_mutex_unlock(&h->mu);
            return 0;
        }
    }
    pthread_mutex_unlock(&h->mu);
    return -1;
}

int q4_adpf_hint_register_tids(q4_adpf_hint_t *h,
                               const int32_t *tids,
                               size_t count) {
    if (!h) return -1;
    if (count == 0u) return 0;
    if (!tids) return -1;

    /* Validate all elements up front before touching state (atomic batch contract). */
    for (size_t i = 0u; i < count; i++) {
        if (tids[i] <= 0) return -1;
    }

    pthread_mutex_lock(&h->mu);
    int32_t to_add[Q4_ADPF_MAX_TIDS];
    size_t  n_add = 0u;
    for (size_t i = 0u; i < count; i++) {
        int32_t t = tids[i];
        if (adpf_tid_in_list(h->extra_tids, h->extra_tid_count, t) ||
            adpf_tid_in_list(to_add, n_add, t)) {
            continue;
        }
        if (h->extra_tid_count + n_add >= Q4_ADPF_MAX_TIDS) {
            pthread_mutex_unlock(&h->mu);
            return -1;
        }
        to_add[n_add++] = t;
    }

    for (size_t i = 0u; i < n_add; i++) {
        h->extra_tids[h->extra_tid_count++] = to_add[i];
    }
    if (n_add > 0u && h->sess) {
        adpf_sync_threads_locked(h);
    }
    pthread_mutex_unlock(&h->mu);
    return 0;
}

int q4_adpf_hint_unregister_tids(q4_adpf_hint_t *h,
                                 const int32_t *tids,
                                 size_t count) {
    if (!h) return -1;
    if (count == 0u) return 0;
    if (!tids) return -1;

    pthread_mutex_lock(&h->mu);
    size_t removed = 0u;
    size_t write_i = 0u;
    for (size_t i = 0u; i < h->extra_tid_count; i++) {
        const int32_t cur = h->extra_tids[i];
        bool drop = false;
        for (size_t k = 0u; k < count; k++) {
            if (tids[k] > 0 && tids[k] == cur) {
                drop = true;
                break;
            }
        }
        if (drop) {
            removed++;
        } else {
            h->extra_tids[write_i++] = cur;
        }
    }
    h->extra_tid_count = write_i;
    if (removed > 0u && h->sess) {
        adpf_sync_threads_locked(h);
    }
    pthread_mutex_unlock(&h->mu);
    return (int)removed;
}

void q4_adpf_hint_clear_tids(q4_adpf_hint_t *h) {
    if (!h) return;
    pthread_mutex_lock(&h->mu);
    if (h->extra_tid_count > 0u) {
        h->extra_tid_count = 0u;
        if (h->sess) {
            adpf_sync_threads_locked(h);
        }
    }
    pthread_mutex_unlock(&h->mu);
}

void q4_adpf_hint_begin_work(q4_adpf_hint_t *h, int32_t worker_tid) {
    if (!h) return;
    if (worker_tid <= 0) worker_tid = q4_adpf_current_tid();
    pthread_mutex_lock(&h->mu);
    h->in_work = true;
    h->active_worker_tid = (worker_tid > 0) ? worker_tid : 0;
    const bool eff = (h->thermal_lvl >= 2);
    h->prefer_power_eff = eff;

    if (!h->sess) {
        if (h->base_tid <= 0 && worker_tid > 0) {
            h->base_tid = worker_tid;
        }
        adpf_open_locked(h);
    }
    if (h->sess) {
        adpf_sync_threads_locked(h);
        if (h->fn_pref_eff) {
            (void)h->fn_pref_eff(h->sess, eff);
        }
        if (!eff) {
            if (h->fn_workload_inc) {
                (void)h->fn_workload_inc(h->sess, true, h->has_gpu, "q4_eng");
            }
            if (h->fn_report) {
                (void)h->fn_report(h->sess, h->target_ns * 4LL);
                h->last_report_ns = adpf_now_ns();
            }
        }
    }
    pthread_mutex_unlock(&h->mu);
}

void q4_adpf_hint_report_work(q4_adpf_hint_t *h, int64_t work_ns) {
    if (!h) return;
    pthread_mutex_lock(&h->mu);
    if (h->sess && h->fn_report && h->in_work && !h->prefer_power_eff && h->thermal_lvl < 2) {
        int64_t now = adpf_now_ns();
        if (now - h->last_report_ns >= h->min_interval_ns) {
            int64_t dur = (work_ns > 0LL) ? work_ns : (h->target_ns * 4LL);
            (void)h->fn_report(h->sess, dur);
            h->last_report_ns = now;
        }
    }
    pthread_mutex_unlock(&h->mu);
}

void q4_adpf_hint_end_work(q4_adpf_hint_t *h) {
    if (!h) return;
    pthread_mutex_lock(&h->mu);
    h->in_work           = false;
    h->active_worker_tid = 0;
    h->prefer_power_eff  = true;
    if (h->sess) {
        if (h->fn_pref_eff) {
            (void)h->fn_pref_eff(h->sess, true);
        }
        adpf_sync_threads_locked(h);
    }
    pthread_mutex_unlock(&h->mu);
}

void q4_adpf_hint_set_thermal(q4_adpf_hint_t *h, int android_thermal_status) {
    if (!h) return;
    if (android_thermal_status < 0) android_thermal_status = 0;
    pthread_mutex_lock(&h->mu);
    h->thermal_lvl = android_thermal_status;
    const bool eff = (h->thermal_lvl >= 2) || !h->in_work;
    h->prefer_power_eff = eff;
    if (h->sess && h->fn_pref_eff) {
        (void)h->fn_pref_eff(h->sess, eff);
    }
    pthread_mutex_unlock(&h->mu);
}

bool q4_adpf_hint_is_power_eff(const q4_adpf_hint_t *h) {
    if (!h) return true;
    q4_adpf_hint_t *mh = (q4_adpf_hint_t *)h;
    pthread_mutex_lock(&mh->mu);
    bool v = mh->prefer_power_eff;
    pthread_mutex_unlock(&mh->mu);
    return v;
}

bool q4_adpf_hint_is_in_work(const q4_adpf_hint_t *h) {
    if (!h) return false;
    q4_adpf_hint_t *mh = (q4_adpf_hint_t *)h;
    pthread_mutex_lock(&mh->mu);
    bool v = mh->in_work;
    pthread_mutex_unlock(&mh->mu);
    return v;
}

int q4_adpf_hint_thermal_level(const q4_adpf_hint_t *h) {
    if (!h) return 0;
    q4_adpf_hint_t *mh = (q4_adpf_hint_t *)h;
    pthread_mutex_lock(&mh->mu);
    int v = mh->thermal_lvl;
    pthread_mutex_unlock(&mh->mu);
    return v;
}

bool q4_adpf_hint_is_session_open(const q4_adpf_hint_t *h) {
    if (!h) return false;
    q4_adpf_hint_t *mh = (q4_adpf_hint_t *)h;
    pthread_mutex_lock(&mh->mu);
    bool v = (mh->sess != NULL);
    pthread_mutex_unlock(&mh->mu);
    return v;
}

size_t q4_adpf_hint_tid_count(const q4_adpf_hint_t *h) {
    if (!h) return 0u;
    q4_adpf_hint_t *mh = (q4_adpf_hint_t *)h;
    pthread_mutex_lock(&mh->mu);
    int32_t tids[Q4_ADPF_MAX_TIDS];
    size_t nt = adpf_build_tid_list_locked(mh, tids);
    pthread_mutex_unlock(&mh->mu);
    return nt;
}

size_t q4_adpf_hint_get_tids(const q4_adpf_hint_t *h,
                             int32_t *out_tids,
                             size_t max_tids) {
    if (!h) return 0u;
    q4_adpf_hint_t *mh = (q4_adpf_hint_t *)h;
    pthread_mutex_lock(&mh->mu);
    int32_t tids[Q4_ADPF_MAX_TIDS];
    size_t nt = adpf_build_tid_list_locked(mh, tids);
    if (out_tids && max_tids > 0u && nt > 0u) {
        size_t copy_n = (nt < max_tids) ? nt : max_tids;
        memcpy(out_tids, tids, copy_n * sizeof(int32_t));
    }
    pthread_mutex_unlock(&mh->mu);
    return nt;
}

uint64_t q4_adpf_hint_set_threads_calls(const q4_adpf_hint_t *h) {
    if (!h) return 0ULL;
    q4_adpf_hint_t *mh = (q4_adpf_hint_t *)h;
    pthread_mutex_lock(&mh->mu);
    uint64_t v = mh->set_threads_calls;
    pthread_mutex_unlock(&mh->mu);
    return v;
}
