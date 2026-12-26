/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * test_adpf_thermal_v41.c - Dedicated C11 unit + TSan concurrency suite for
 *                           v4.1 Multi-TID ADPF & Proactive 10s Thermal Headroom
 *
 * Exercises:
 *   1. Multi-TID ADPF registration, deduplication, ordering, batch atomicity,
 *      Q4_ADPF_MAX_TIDS capacity boundary, unregister/clear, active work TID
 *      lifecycle, thermal >= 2 power-efficiency enforcement, and fail-closed
 *      dlopen("libandroid.so") on non-Android hosts.
 *   2. Proactive 10-second predictive thermal headroom (API 31+
 *      AThermal_getThermalHeadroom(mgr, 10)) threshold math, NaN/Inf/negative
 *      clean fallback, poll floor clamping, proactive warn/cliff/severe pacing,
 *      cancel-flag and cancel-callback interruption, and reactive/proactive max
 *      precedence.
 *   3. 8-thread concurrent TSan race stress tests on both modules.
 */
#define _GNU_SOURCE
#include "adpf_hint.h"
#include "thermal_guard.h"
#include "q4_runtime.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#ifndef Q4_LINK_FULL_RUNTIME
uint64_t q4_now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0ULL;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

int q4_fadvise_dontneed(int fd, uint64_t off, uint64_t len) {
    (void)fd;
    (void)off;
    (void)len;
    return 0;
}
#endif

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            g_pass++;                                                          \
        } else {                                                               \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __func__, __LINE__, (msg));  \
            g_fail++;                                                          \
        }                                                                      \
    } while (0)

static void sleep_ms_exact(uint32_t ms) {
    struct timespec req;
    req.tv_sec  = (time_t)(ms / 1000u);
    req.tv_nsec = (long)((ms % 1000u) * 1000000u);
    while (nanosleep(&req, &req) == -1) {
        /* resume */
    }
}

/* =========================================================================
 * 1. Multi-TID ADPF Unit Tests
 * ========================================================================= */

static void test_adpf_null_and_fail_closed(void) {
    CHECK(q4_adpf_hint_register_tid(NULL, 100) == -1, "NULL register_tid returns -1");
    CHECK(q4_adpf_hint_unregister_tid(NULL, 100) == -1, "NULL unregister_tid returns -1");
    int32_t batch[2] = { 101, 102 };
    CHECK(q4_adpf_hint_register_tids(NULL, batch, 2u) == -1, "NULL register_tids returns -1");
    q4_adpf_hint_clear_tids(NULL);
    CHECK(q4_adpf_hint_tid_count(NULL) == 0u, "NULL tid_count returns 0");
    CHECK(q4_adpf_hint_get_tids(NULL, batch, 2u) == 0u, "NULL get_tids returns 0");
    CHECK(!q4_adpf_hint_is_session_open(NULL), "NULL is_session_open returns false");
    CHECK(q4_adpf_hint_set_threads_calls(NULL) == 0ULL, "NULL set_threads_calls returns 0");

    q4_adpf_hint_t *h = q4_adpf_hint_create(true);
    CHECK(h != NULL, "adpf_hint_create succeeds");
    if (!h) return;

    CHECK(q4_adpf_hint_is_power_eff(h) && !q4_adpf_hint_is_in_work(h),
          "ADPF starts idle & power-efficient");
    CHECK(!q4_adpf_hint_is_session_open(h), "session starts closed");
    CHECK(q4_adpf_hint_tid_count(h) == 0u, "initial TID count is 0");

    /* Attach base TID & begin work on non-Android host: dlopen("libandroid.so") must fail closed */
    int32_t self_tid = q4_adpf_current_tid();
    CHECK(self_tid > 0, "current_tid > 0 on Linux/Android");
    q4_adpf_hint_attach_base_tid(h, self_tid);
    CHECK(q4_adpf_hint_tid_count(h) == 1u, "base TID recorded even when libandroid.so absent");
#if !defined(__ANDROID__)
    CHECK(!q4_adpf_hint_is_session_open(h) && q4_adpf_hint_set_threads_calls(h) == 0ULL,
          "non-Android host fails closed on dlopen(libandroid.so)");
#endif
    q4_adpf_hint_begin_work(h, self_tid);
    CHECK(q4_adpf_hint_is_in_work(h) && !q4_adpf_hint_is_power_eff(h),
          "begin_work lifts power-efficiency while active");
    q4_adpf_hint_report_work(h, 6000000LL);
    q4_adpf_hint_end_work(h);
    CHECK(!q4_adpf_hint_is_in_work(h) && q4_adpf_hint_is_power_eff(h),
          "end_work restores power-efficiency");
    q4_adpf_hint_destroy(h);
}

static void test_adpf_multi_tid_registry_and_dedup(void) {
    q4_adpf_hint_t *h = q4_adpf_hint_create(false);
    CHECK(h != NULL, "create ADPF hint for multi-TID test");
    if (!h) return;

    /* Register expert_cache I/O pool + engram_ufs worker TIDs before attaching base TID */
    const int32_t io_pool[4] = { 2001, 2002, 2003, 2004 };
    const int32_t engram_pool[3] = { 3001, 2002, 3002 }; /* includes duplicate 2002 */
    CHECK(q4_adpf_hint_register_tids(h, io_pool, 4u) == 0, "batch register expert_cache pool");
    CHECK(q4_adpf_hint_register_tids(h, engram_pool, 3u) == 0, "batch register engram_ufs pool w/ dup");
    CHECK(q4_adpf_hint_register_tid(h, 2001) == 0, "idempotent duplicate register_tid returns 0");
    CHECK(q4_adpf_hint_tid_count(h) == 6u, "6 unique worker TIDs tracked");

    /* Attach base driver TID (1000) and start active inference thread (1001) */
    q4_adpf_hint_attach_base_tid(h, 1000);
    CHECK(q4_adpf_hint_tid_count(h) == 7u, "base + 6 worker TIDs = 7");

    q4_adpf_hint_begin_work(h, 1001);
    int32_t out[Q4_ADPF_MAX_TIDS];
    size_t n = q4_adpf_hint_get_tids(h, out, Q4_ADPF_MAX_TIDS);
    CHECK(n == 8u, "base + active_worker + 6 pool workers = 8 unique TIDs");
    CHECK(out[0] == 1000 && out[1] == 1001 && out[2] == 2001 && out[3] == 2002 &&
          out[4] == 2003 && out[5] == 2004 && out[6] == 3001 && out[7] == 3002,
          "deterministic ordering: [base, active_worker, extra_tids...]");

    /* Truncated buffer & NULL query */
    int32_t small[3] = { 0, 0, 0 };
    CHECK(q4_adpf_hint_get_tids(h, small, 3u) == 8u &&
          small[0] == 1000 && small[1] == 1001 && small[2] == 2001,
          "get_tids copies prefix cleanly when max_tids < total");
    CHECK(q4_adpf_hint_get_tids(h, NULL, 0u) == 8u, "get_tids(NULL, 0) returns exact count");

    /* When active_worker matches a registered worker (2003), deduplicate cleanly */
    q4_adpf_hint_begin_work(h, 2003);
    n = q4_adpf_hint_get_tids(h, out, Q4_ADPF_MAX_TIDS);
    CHECK(n == 7u && out[0] == 1000 && out[1] == 2003,
          "active_worker deduplicated against extra_tids");

    /* end_work drops transient active_worker while retaining base + persistent worker pools */
    q4_adpf_hint_begin_work(h, 9999);
    CHECK(q4_adpf_hint_tid_count(h) == 8u, "transient worker 9999 included during work");
    q4_adpf_hint_end_work(h);
    n = q4_adpf_hint_get_tids(h, out, Q4_ADPF_MAX_TIDS);
    CHECK(n == 7u && out[0] == 1000 && out[1] == 2001 && out[6] == 3002,
          "end_work removes transient worker 9999 while keeping base + registered pools");

    /* Unregister middle, first, last, and missing */
    CHECK(q4_adpf_hint_unregister_tid(h, 2003) == 0, "unregister middle TID 2003");
    CHECK(q4_adpf_hint_unregister_tid(h, 2001) == 0, "unregister first TID 2001");
    CHECK(q4_adpf_hint_unregister_tid(h, 3002) == 0, "unregister last TID 3002");
    CHECK(q4_adpf_hint_unregister_tid(h, 2003) == -1, "unregister already-removed TID returns -1");
    n = q4_adpf_hint_get_tids(h, out, Q4_ADPF_MAX_TIDS);
    CHECK(n == 4u && out[0] == 1000 && out[1] == 2002 && out[2] == 2004 && out[3] == 3001,
          "order preserved after unregistrations");

    /* Invalid batch arguments are strictly atomic (zero partial writes) */
    const int32_t bad_batch[3] = { 4001, 0, 4002 };
    const int32_t neg_batch[2] = { 4001, -7 };
    CHECK(q4_adpf_hint_register_tids(h, NULL, 1u) == -1, "NULL array with count>0 fails");
    CHECK(q4_adpf_hint_register_tids(h, NULL, 0u) == 0, "count==0 is clean no-op");
    CHECK(q4_adpf_hint_register_tids(h, bad_batch, 3u) == -1, "batch with 0 TID rejected");
    CHECK(q4_adpf_hint_register_tids(h, neg_batch, 2u) == -1, "batch with negative TID rejected");
    CHECK(q4_adpf_hint_tid_count(h) == 4u, "rejected batches leave TID state untouched");

    /* Capacity boundary: fill to Q4_ADPF_MAX_TIDS (32) and verify overflow rejection */
    q4_adpf_hint_clear_tids(h);
    CHECK(q4_adpf_hint_tid_count(h) == 1u, "clear_tids keeps base_tid");
    int32_t full_batch[Q4_ADPF_MAX_TIDS];
    for (size_t i = 0u; i < Q4_ADPF_MAX_TIDS; i++) {
        full_batch[i] = (int32_t)(5000u + i);
    }
    CHECK(q4_adpf_hint_register_tids(h, full_batch, Q4_ADPF_MAX_TIDS) == 0,
          "registering exact Q4_ADPF_MAX_TIDS (32) succeeds");
    CHECK(q4_adpf_hint_register_tid(h, 9001) == -1, "33rd unique worker TID rejected cleanly");
    CHECK(q4_adpf_hint_register_tid(h, 5000) == 0, "duplicate of existing TID still idempotent when full");

    /* When 32 extras + base + active_worker exist, effective list stays bounded at 32 with base+active first */
    q4_adpf_hint_begin_work(h, 1001);
    n = q4_adpf_hint_get_tids(h, out, Q4_ADPF_MAX_TIDS);
    CHECK(n == Q4_ADPF_MAX_TIDS && out[0] == 1000 && out[1] == 1001 && out[2] == 5000,
          "effective list bounded at Q4_ADPF_MAX_TIDS and prioritizes base + active_worker");

    /* Oversized batch atomicity: 31 present + 2 new must reject WITHOUT adding either new TID */
    CHECK(q4_adpf_hint_unregister_tid(h, 5031) == 0, "free 1 slot (31 extras)");
    const int32_t overflow_pair[2] = { 8001, 8002 };
    CHECK(q4_adpf_hint_register_tids(h, overflow_pair, 2u) == -1,
          "batch exceeding remaining capacity rejected atomically");
    CHECK(q4_adpf_hint_unregister_tid(h, 8001) == -1 &&
          q4_adpf_hint_unregister_tid(h, 8002) == -1,
          "no partial insert from rejected overflow batch");

    /* Close session preserves registered pool TIDs for subsequent turns */
    q4_adpf_hint_close_session(h);
    CHECK(!q4_adpf_hint_is_in_work(h) && q4_adpf_hint_is_power_eff(h) &&
          q4_adpf_hint_tid_count(h) == Q4_ADPF_MAX_TIDS,
          "close_session resets work state while retaining base + pool TIDs");

    q4_adpf_hint_destroy(h);
}

/* =========================================================================
 * 2. Proactive 10-Second Predictive Thermal Headroom Unit Tests
 * ========================================================================= */

typedef struct {
    _Atomic bool *flag;
    uint32_t      delay_ms;
} cancel_delay_arg_t;

static void *cancel_delay_thread(void *arg) {
    cancel_delay_arg_t *a = (cancel_delay_arg_t *)arg;
    sleep_ms_exact(a->delay_ms);
    atomic_store_explicit(a->flag, true, memory_order_release);
    return NULL;
}

static bool cb_cancel_after_n(void *user) {
    _Atomic int *cnt = (_Atomic int *)user;
    int v = atomic_fetch_add_explicit(cnt, 1, memory_order_acq_rel);
    return v >= 2;
}

static void test_thermal_headroom_null_and_fallback(void) {
    q4_thermal_guard_configure_headroom(NULL, 1500u, 0.85f, 0.95f, 10u, 25u);
    q4_thermal_guard_set_mock_headroom(NULL, 0.90f);
    CHECK(isnan(q4_thermal_guard_headroom_10s(NULL)), "NULL headroom_10s returns NAN");
    CHECK(q4_thermal_guard_proactive_cooldown_ms(NULL, 0.99f) == 0u,
          "NULL proactive_cooldown_ms returns 0");

    q4_thermal_guard_stats_t st_null;
    q4_thermal_guard_get_stats(NULL, &st_null);
    CHECK(isnan(st_null.last_headroom_10s) && !st_null.headroom_ndk_loaded &&
          st_null.proactive_events == 0ULL,
          "get_stats(NULL) sets last_headroom_10s=NAN and zeros counters");

    q4_thermal_guard_t *g = q4_thermal_guard_create();
    CHECK(g != NULL, "thermal_guard_create succeeds");
    if (!g) return;

#if !defined(__ANDROID__)
    CHECK(!q4_thermal_guard_status(g), "non-Android status defaults to NONE");
    float hr0 = q4_thermal_guard_headroom_10s(g);
    CHECK(isnan(hr0), "non-Android headroom_10s fails closed to NAN");

    q4_thermal_guard_stats_t st;
    q4_thermal_guard_get_stats(g, &st);
    CHECK(!st.ndk_loaded && !st.headroom_ndk_loaded && isnan(st.last_headroom_10s) &&
          st.headroom_polls == 0ULL && st.proactive_events == 0ULL,
          "non-Android stats report headroom_ndk_loaded=false and NAN");

    uint32_t slept = 999u;
    uint64_t t0 = q4_now_ns();
    q4_thermal_wait_rc_t rc = q4_thermal_guard_check_and_cooldown(g, NULL, NULL, NULL, &slept);
    double dt_ms = (double)(q4_now_ns() - t0) * 1e-6;
    CHECK(rc == Q4_THERMAL_OK && slept == 0u && dt_ms < 5.0,
          "NAN headroom fallback incurs 0 ms overhead below SEVERE");
#endif
    q4_thermal_guard_destroy(g);
}

static void test_thermal_headroom_thresholds_and_pacing(void) {
    q4_thermal_guard_t *g = q4_thermal_guard_create();
    CHECK(g != NULL, "create thermal guard for headroom pacing tests");
    if (!g) return;

    /* Default thresholds: warn=0.85 (10 ms), cliff=0.95 (25 ms), severe=50 ms */
    CHECK(q4_thermal_guard_proactive_cooldown_ms(g, (float)NAN) == 0u, "NAN -> 0 ms");
    CHECK(q4_thermal_guard_proactive_cooldown_ms(g, (float)INFINITY) == 0u, "+Inf -> 0 ms");
    CHECK(q4_thermal_guard_proactive_cooldown_ms(g, (float)-INFINITY) == 0u, "-Inf -> 0 ms");
    CHECK(q4_thermal_guard_proactive_cooldown_ms(g, -0.25f) == 0u, "negative -> 0 ms");
    CHECK(q4_thermal_guard_proactive_cooldown_ms(g, 0.0f) == 0u, "0.00 -> 0 ms");
    CHECK(q4_thermal_guard_proactive_cooldown_ms(g, 0.849f) == 0u, "0.849 -> 0 ms");
    CHECK(q4_thermal_guard_proactive_cooldown_ms(g, 0.85f) == Q4_THERMAL_PROACTIVE_WARN_MS,
          "0.85 -> 10 ms warn pacing");
    CHECK(q4_thermal_guard_proactive_cooldown_ms(g, 0.949f) == Q4_THERMAL_PROACTIVE_WARN_MS,
          "0.949 -> 10 ms warn pacing");
    CHECK(q4_thermal_guard_proactive_cooldown_ms(g, 0.95f) == Q4_THERMAL_PROACTIVE_CLIFF_MS,
          "0.95 -> 25 ms cliff-imminent pacing");
    CHECK(q4_thermal_guard_proactive_cooldown_ms(g, 0.999f) == Q4_THERMAL_PROACTIVE_CLIFF_MS,
          "0.999 -> 25 ms cliff-imminent pacing");
    CHECK(q4_thermal_guard_proactive_cooldown_ms(g, 1.0f) == Q4_THERMAL_SEVERE_COOLDOWN_MS,
          "1.00 -> 50 ms severe pacing");
    CHECK(q4_thermal_guard_proactive_cooldown_ms(g, 1.35f) == Q4_THERMAL_SEVERE_COOLDOWN_MS,
          "1.35 -> 50 ms severe pacing");

    /* Invalid threshold configurations must be ignored fail-closed */
    q4_thermal_guard_configure_headroom(g, 500u, 0.95f, 0.80f, 0u, 0u); /* inverted */
    q4_thermal_guard_configure_headroom(g, 0u, (float)NAN, -1.0f, 0u, 0u);
    CHECK(q4_thermal_guard_proactive_cooldown_ms(g, 0.85f) == Q4_THERMAL_PROACTIVE_WARN_MS &&
          q4_thermal_guard_proactive_cooldown_ms(g, 0.95f) == Q4_THERMAL_PROACTIVE_CLIFF_MS,
          "invalid/inverted headroom threshold configs ignored fail-closed");

    /* Valid custom configuration + monotonicity when cliff_ms > severe_ms */
    q4_thermal_guard_configure(g, 0u, 20u, 250u, 400u);
    q4_thermal_guard_configure_headroom(g, 1200u, 0.80f, 0.92f, 12u, 30u);
    CHECK(q4_thermal_guard_proactive_cooldown_ms(g, 0.79f) == 0u &&
          q4_thermal_guard_proactive_cooldown_ms(g, 0.80f) == 12u &&
          q4_thermal_guard_proactive_cooldown_ms(g, 0.92f) == 30u &&
          q4_thermal_guard_proactive_cooldown_ms(g, 1.05f) == 30u,
          "custom thresholds work and >=1.0 preserves monotonicity max(severe_ms, cliff_ms)");

    /* Live proactive pacing at status=MODERATE (below SEVERE): warns & paces before 1.86 GHz cliff */
    q4_thermal_guard_set_mock_status(g, Q4_THERMAL_MODERATE);
    q4_thermal_guard_set_mock_headroom(g, 0.75f);
    uint32_t slept = 999u;
    q4_thermal_wait_rc_t rc = q4_thermal_guard_check_and_cooldown(g, NULL, NULL, NULL, &slept);
    CHECK(rc == Q4_THERMAL_OK && slept == 0u, "0.75 headroom + MODERATE -> 0 ms OK");

    q4_thermal_guard_set_mock_headroom(g, 0.88f); /* warn zone: 12 ms */
    slept = 0u;
    rc = q4_thermal_guard_check_and_cooldown(g, NULL, NULL, NULL, &slept);
    CHECK(rc == Q4_THERMAL_COOLED && slept >= 8u, "0.88 headroom + MODERATE -> proactive warn sleep");

    /* Cliff-imminent zone: cancel-flag interrupts long proactive pacing cleanly */
    q4_thermal_guard_configure_headroom(g, 1200u, 0.80f, 0.92f, 12u, 250u);
    q4_thermal_guard_set_mock_headroom(g, 0.96f);
    _Atomic bool cflag = false;
    cancel_delay_arg_t carg = { .flag = &cflag, .delay_ms = 15u };
    pthread_t th;
    pthread_create(&th, NULL, cancel_delay_thread, &carg);
    uint64_t tc0 = q4_now_ns();
    rc = q4_thermal_guard_check_and_cooldown(g, &cflag, NULL, NULL, &slept);
    double dt_cancel = (double)(q4_now_ns() - tc0) * 1e-6;
    pthread_join(th, NULL);
    CHECK(rc == Q4_THERMAL_CANCELLED && dt_cancel < 120.0,
          "proactive cliff pacing is immediately cancel-interruptible via cancel_flag");

    /* Cancel-callback interrupts proactive pacing cleanly too */
    _Atomic int cb_cnt = 0;
    rc = q4_thermal_guard_check_and_cooldown(g, NULL, cb_cancel_after_n, &cb_cnt, &slept);
    CHECK(rc == Q4_THERMAL_CANCELLED, "proactive pacing interrupted via cancel_cb");

    /* Reactive CRITICAL overrides smaller proactive warn_ms without incrementing proactive_events */
    q4_thermal_guard_stats_t before, after;
    q4_thermal_guard_get_stats(g, &before);
    q4_thermal_guard_configure(g, 0u, 20u, 30u, 400u);
    q4_thermal_guard_configure_headroom(g, 1200u, 0.80f, 0.92f, 10u, 20u);
    q4_thermal_guard_set_mock_status(g, Q4_THERMAL_CRITICAL);
    q4_thermal_guard_set_mock_headroom(g, 0.85f);
    slept = 0u;
    rc = q4_thermal_guard_check_and_cooldown(g, NULL, NULL, NULL, &slept);
    q4_thermal_guard_get_stats(g, &after);
    CHECK(rc == Q4_THERMAL_COOLED && slept >= 22u &&
          after.proactive_events == before.proactive_events &&
          after.cooldown_events == before.cooldown_events + 1ULL &&
          fabsf(after.last_headroom_10s - 0.85f) < 1e-6f &&
          after.headroom_polls > before.headroom_polls,
          "reactive CRITICAL wins over smaller proactive warn without double-counting proactive_events");

    /* Disabling mock headroom via NAN restores clean NAN fallback & 0 ms overhead */
    q4_thermal_guard_set_mock_status(g, Q4_THERMAL_LIGHT);
    q4_thermal_guard_set_mock_headroom(g, (float)NAN);
    CHECK(isnan(q4_thermal_guard_headroom_10s(g)), "setting mock headroom to NAN disables mock");
    slept = 999u;
    rc = q4_thermal_guard_check_and_cooldown(g, NULL, NULL, NULL, &slept);
    CHECK(rc == Q4_THERMAL_OK && slept == 0u, "after NAN fallback, LIGHT status has 0 ms overhead");

    q4_thermal_guard_destroy(g);
}

/* =========================================================================
 * 3. 8-Thread Concurrent TSan Stress Tests
 * ========================================================================= */

typedef struct {
    q4_adpf_hint_t     *adpf;
    q4_thermal_guard_t *tg;
    int                 id;
} stress_arg_t;

static void *adpf_stress_worker(void *arg) {
    stress_arg_t *sa = (stress_arg_t *)arg;
    q4_adpf_hint_t *h = sa->adpf;
    int32_t base = 10000 + sa->id * 100;
    int32_t out[Q4_ADPF_MAX_TIDS];

    for (int i = 0; i < 600; i++) {
        int32_t tid = base + (i & 3);
        (void)q4_adpf_hint_register_tid(h, tid);
        if ((i & 7) == 0) {
            int32_t pair[2] = { base + 10, base + 11 };
            (void)q4_adpf_hint_register_tids(h, pair, 2u);
        }
        q4_adpf_hint_begin_work(h, tid);
        q4_adpf_hint_report_work(h, 5000000LL);
        (void)q4_adpf_hint_get_tids(h, out, Q4_ADPF_MAX_TIDS);
        (void)q4_adpf_hint_tid_count(h);
        (void)q4_adpf_hint_is_power_eff(h);
        (void)q4_adpf_hint_is_in_work(h);
        q4_adpf_hint_set_thermal(h, i & 3);
        q4_adpf_hint_end_work(h);
        (void)q4_adpf_hint_unregister_tid(h, tid);
        if ((i & 31) == 0) {
            q4_adpf_hint_clear_tids(h);
        }
    }
    return NULL;
}

static void *thermal_stress_worker(void *arg) {
    stress_arg_t *sa = (stress_arg_t *)arg;
    q4_thermal_guard_t *g = sa->tg;
    _Atomic bool always_cancel = true;
    q4_thermal_guard_stats_t st;

    for (int i = 0; i < 600; i++) {
        if ((i & 7) == 0) {
            q4_thermal_guard_configure_headroom(
                g, 1000u + (uint32_t)((i + sa->id) & 511),
                0.82f, 0.94f, 10u, 25u);
        }
        float mock_v = ((i + sa->id) & 3) == 0 ? (float)NAN : (0.70f + 0.10f * (float)((i + sa->id) & 3));
        q4_thermal_guard_set_mock_headroom(g, mock_v);
        q4_thermal_guard_set_mock_status(g, (i + sa->id) & 3);
        float hr = q4_thermal_guard_headroom_10s(g);
        (void)q4_thermal_guard_proactive_cooldown_ms(g, hr);
        uint32_t slept = 0u;
        (void)q4_thermal_guard_check_and_cooldown(g, &always_cancel, NULL, NULL, &slept);
        q4_thermal_guard_get_stats(g, &st);
    }
    return NULL;
}

static void test_concurrent_tsan_stress(void) {
    q4_adpf_hint_t *adpf = q4_adpf_hint_create(true);
    q4_thermal_guard_t *tg = q4_thermal_guard_create();
    CHECK(adpf != NULL && tg != NULL, "create handles for 8-thread TSan stress");
    if (!adpf || !tg) {
        q4_adpf_hint_destroy(adpf);
        q4_thermal_guard_destroy(tg);
        return;
    }

    q4_adpf_hint_attach_base_tid(adpf, q4_adpf_current_tid());

    pthread_t adpf_th[8];
    pthread_t tg_th[8];
    stress_arg_t args[8];
    for (int i = 0; i < 8; i++) {
        args[i].adpf = adpf;
        args[i].tg   = tg;
        args[i].id   = i;
        pthread_create(&adpf_th[i], NULL, adpf_stress_worker, &args[i]);
        pthread_create(&tg_th[i],   NULL, thermal_stress_worker, &args[i]);
    }
    for (int i = 0; i < 8; i++) {
        pthread_join(adpf_th[i], NULL);
        pthread_join(tg_th[i], NULL);
    }

    q4_thermal_guard_stats_t st;
    q4_thermal_guard_get_stats(tg, &st);
    CHECK(st.checks == 4800ULL, "all 8x600 concurrent thermal checks accounted for");
    CHECK(q4_adpf_hint_tid_count(adpf) <= Q4_ADPF_MAX_TIDS, "ADPF TID count bounded after stress");

    q4_adpf_hint_destroy(adpf);
    q4_thermal_guard_destroy(tg);
}

int main(void) {
    test_adpf_null_and_fail_closed();
    test_adpf_multi_tid_registry_and_dedup();
    test_thermal_headroom_null_and_fallback();
    test_thermal_headroom_thresholds_and_pacing();
    test_concurrent_tsan_stress();

    printf("test_adpf_thermal_v41 summary: passed=%d failed=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
