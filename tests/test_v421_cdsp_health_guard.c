/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_v421_cdsp_health_guard.c — Exhaustive Unit & Concurrency Tests
 *                                       for src/q4_cdsp_health_guard.{h,c}
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "../src/q4_cdsp_health_guard.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_fails = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));  \
            g_fails++;                                                         \
        }                                                                      \
    } while (0)

/* -------------------------------------------------------------------------
 * 1. Process-Global Atomic Quarantined DMA-BUF Ledger
 * ------------------------------------------------------------------------- */
typedef struct q_hammer_arg_s {
    uint64_t chunk_bytes;
    int      iters;
} q_hammer_arg_t;

static void *quarantine_hammer_worker(void *arg) {
    const q_hammer_arg_t *a = (const q_hammer_arg_t *)arg;
    for (int i = 0; i < a->iters; ++i) {
        (void)q4_cdsp_quarantine_record_bytes(a->chunk_bytes, 0x27);
    }
    return NULL;
}

static void test_quarantine_ledger(void) {
    q4_cdsp_quarantine_reset_for_test();
    CHECK(q4_cdsp_quarantine_get_bytes() == 0ULL, "initial quarantined bytes == 0");

    /* Basic record, stats, effective budget, and reload gate */
    const uint64_t mib = 1024ULL * 1024ULL;
    CHECK(q4_cdsp_quarantine_record_bytes(512ULL * mib, 0x27) == 512ULL * mib, "record 512 MiB");
    CHECK(q4_cdsp_quarantine_record_bytes(256ULL * mib, -19) == 768ULL * mib, "record +256 MiB");

    q4_cdsp_quarantine_stats_t st;
    q4_cdsp_quarantine_get_stats(&st);
    CHECK(st.live_bytes == 768ULL * mib, "live_bytes == 768 MiB");
    CHECK(st.peak_bytes == 768ULL * mib, "peak_bytes == 768 MiB");
    CHECK(st.live_count == 2u, "live_count == 2");
    CHECK(st.total_faults == 2u, "total_faults == 2");
    CHECK(st.last_error_code == -19, "last_error_code == -19");

    uint64_t eff = 0ULL;
    CHECK(q4_cdsp_quarantine_effective_budget(2048ULL * mib, 1024ULL * mib, &eff) == Q4_CDSP_GUARD_OK,
          "2048 - 768 = 1280 MiB >= 1024 MiB floor");
    CHECK(eff == 1280ULL * mib, "effective budget == 1280 MiB");

    CHECK(q4_cdsp_quarantine_effective_budget(1024ULL * mib, 512ULL * mib, &eff) == Q4_CDSP_GUARD_ERR_BUDGET_LOW,
          "1024 - 768 = 256 MiB < 512 MiB floor -> reject reload");
    CHECK(eff == 256ULL * mib, "effective budget reported on low");

    /* Reclaim & underflow clamp */
    CHECK(q4_cdsp_quarantine_reclaim_bytes(256ULL * mib) == 512ULL * mib, "reclaim 256 MiB");
    CHECK(q4_cdsp_quarantine_reclaim_bytes(9999ULL * mib) == 0ULL, "reclaim clamps at 0");
    q4_cdsp_quarantine_get_stats(&st);
    CHECK(st.live_bytes == 0ULL && st.live_count == 0u && st.peak_bytes == 768ULL * mib,
          "peak preserved after reclaim");

    /* Overflow saturation */
    CHECK(q4_cdsp_quarantine_record_bytes(UINT64_MAX - 10ULL, 1) == UINT64_MAX - 10ULL, "near max");
    CHECK(q4_cdsp_quarantine_record_bytes(100ULL, 2) == UINT64_MAX, "saturates at UINT64_MAX");

    /* 8-thread concurrent atomic hammer */
    q4_cdsp_quarantine_reset_for_test();
    pthread_t tids[8];
    q_hammer_arg_t arg = { 4096ULL, 10000 };
    for (int i = 0; i < 8; ++i) {
        CHECK(pthread_create(&tids[i], NULL, quarantine_hammer_worker, &arg) == 0, "spawn thread");
    }
    for (int i = 0; i < 8; ++i) {
        pthread_join(tids[i], NULL);
    }
    CHECK(q4_cdsp_quarantine_get_bytes() == 8ULL * 10000ULL * 4096ULL, "exact concurrent atomic sum");
    q4_cdsp_quarantine_reset_for_test();
}

/* -------------------------------------------------------------------------
 * 2. HyperOS OEM Policy & Multi-Engine DMA-BUF Arbiter
 * ------------------------------------------------------------------------- */
static void test_hyperos_and_arbiter(void) {
    q4_cdsp_quarantine_reset_for_test();
    const uint64_t mib = 1024ULL * 1024ULL;

    /* Xiaomi / HyperOS detection */
    q4_dmabuf_oem_policy_t pol;
    q4_dmabuf_detect_oem_policy("Redmi", "Xiaomi", "OS2.0.101.0", NULL,
                                8192ULL * mib, 0ULL, &pol);
    CHECK(pol.is_hyperos_or_miui == 1u, "Redmi/HyperOS detected");
    CHECK(pol.disable_elastic_resize == 1u, "HyperOS disables elastic resize");
    CHECK(pol.cap_bytes == Q4_HYPEROS_DMABUF_CAP_BYTES, "HyperOS cap == 1.5 GiB");

    /* POCO / MIUI detection */
    q4_dmabuf_detect_oem_policy("POCO", "Xiaomi", NULL, "V14",
                                4096ULL * mib, 0ULL, &pol);
    CHECK(pol.is_hyperos_or_miui == 1u && pol.cap_bytes == Q4_HYPEROS_DMABUF_CAP_BYTES,
          "POCO/MIUI capped at 1.5 GiB");

    /* Non-Xiaomi flagship keeps full tier cap */
    q4_dmabuf_oem_policy_t non_mi;
    q4_dmabuf_detect_oem_policy("nubia", "nubia", NULL, NULL,
                                8192ULL * mib, 0ULL, &non_mi);
    CHECK(non_mi.is_hyperos_or_miui == 0u, "non-Xiaomi not flagged");
    CHECK(non_mi.disable_elastic_resize == 0u, "non-Xiaomi elastic resize enabled");
    CHECK(non_mi.cap_bytes == 8192ULL * mib, "non-Xiaomi keeps 8 GiB cap");

    /* Explicit override */
    q4_dmabuf_detect_oem_policy("Xiaomi", "Xiaomi", "OS2.0", NULL,
                                8192ULL * mib, 2048ULL * mib, &pol);
    CHECK(pol.is_hyperos_or_miui == 1u && pol.cap_bytes == 2048ULL * mib,
          "explicit override respected");

    /* Arbiter cross-engine admission under HyperOS 1.5 GiB cap */
    q4_dmabuf_detect_oem_policy("Xiaomi", "Xiaomi", "OS2.0", NULL,
                                8192ULL * mib, 0ULL, &pol);
    q4_dmabuf_arbiter_t *arb = q4_dmabuf_arbiter_create(&pol);
    CHECK(arb != NULL, "arbiter create");

    q4_dmabuf_arbiter_snapshot_t snap;
    CHECK(q4_dmabuf_arbiter_try_reserve(arb, Q4_DMABUF_SLOT_LLM, 1024ULL * mib, &snap) == Q4_CDSP_GUARD_OK,
          "LLM reserves 1024 MiB");
    CHECK(snap.available_bytes == 512ULL * mib, "512 MiB remaining");

    CHECK(q4_dmabuf_arbiter_try_reserve(arb, Q4_DMABUF_SLOT_OCR, 256ULL * mib, &snap) == Q4_CDSP_GUARD_OK,
          "OCR reserves 256 MiB");
    CHECK(snap.available_bytes == 256ULL * mib, "256 MiB remaining");

    /* ImageGen asking 384 MiB must be rejected without mutating state */
    CHECK(q4_dmabuf_arbiter_try_reserve(arb, Q4_DMABUF_SLOT_IMG, 384ULL * mib, &snap) == Q4_CDSP_GUARD_ERR_CAP_EXCEEDED,
          "IMG 384 MiB rejected under 1.5 GiB cap");
    CHECK(snap.slot_bytes[Q4_DMABUF_SLOT_IMG] == 0ULL && snap.available_bytes == 256ULL * mib,
          "rejected reservation leaves state intact");

    /* Process-global quarantine immediately shrinks available arbiter headroom */
    (void)q4_cdsp_quarantine_record_bytes(128ULL * mib, 0x27);
    CHECK(q4_dmabuf_arbiter_try_reserve(arb, Q4_DMABUF_SLOT_AUDIO, 200ULL * mib, &snap) == Q4_CDSP_GUARD_ERR_CAP_EXCEEDED,
          "quarantined 128 MiB leaves only 128 MiB -> 200 MiB rejected");
    CHECK(snap.available_bytes == 128ULL * mib && snap.quarantined_bytes == 128ULL * mib,
          "snapshot reflects quarantined bytes");

    /* Pre-snapshot MoE reclaim planner: need 300 MiB snapshot with 128 MiB avail -> deficit 172 MiB */
    uint64_t shrink = 0ULL;
    CHECK(q4_dmabuf_arbiter_plan_pre_snapshot_reclaim(
              arb, 300ULL * mib, 640ULL * mib, 320ULL * mib, 400ULL * mib, &shrink) == Q4_CDSP_GUARD_OK,
          "pre-snapshot shrink feasible within layer floor");
    CHECK(shrink == 172ULL * mib, "exact shrink == 172 MiB");

    /* When layer floor leaves only 100 MiB reclaimable, deficit 172 MiB reports CAP_EXCEEDED */
    CHECK(q4_dmabuf_arbiter_plan_pre_snapshot_reclaim(
              arb, 300ULL * mib, 500ULL * mib, 320ULL * mib, 400ULL * mib, &shrink) == Q4_CDSP_GUARD_ERR_CAP_EXCEEDED,
          "respects layer floor");
    CHECK(shrink == 100ULL * mib, "reports max legal shrink == 100 MiB");

    /* Overflow safety on reservation */
    CHECK(q4_dmabuf_arbiter_try_reserve(arb, Q4_DMABUF_SLOT_AUX, UINT64_MAX, &snap) == Q4_CDSP_GUARD_ERR_CAP_EXCEEDED,
          "UINT64_MAX rejected cleanly");

    /* Release & verify */
    CHECK(q4_dmabuf_arbiter_release(arb, Q4_DMABUF_SLOT_OCR, 256ULL * mib, &snap) == Q4_CDSP_GUARD_OK,
          "OCR release 256 MiB");
    CHECK(snap.available_bytes == 384ULL * mib, "384 MiB available after release");

    /* Idle & thermal teardown helper */
    CHECK(!q4_dmabuf_should_teardown_idle(59999ULL, 60000ULL, Q4_CDSP_THERMAL_SEVERE, true, false),
          "59.999s bg + SEVERE stays warm");
    CHECK(q4_dmabuf_should_teardown_idle(60000ULL, 60000ULL, Q4_CDSP_THERMAL_NONE, true, false),
          "60s bg triggers idle teardown");
    CHECK(!q4_dmabuf_should_teardown_idle(120000ULL, 60000ULL, Q4_CDSP_THERMAL_NONE, false, false),
          "foreground idle does not teardown");
    CHECK(q4_dmabuf_should_teardown_idle(0ULL, 60000ULL, Q4_CDSP_THERMAL_CRITICAL, false, false),
          "thermal CRITICAL triggers teardown");
    CHECK(q4_dmabuf_should_teardown_idle(0ULL, 60000ULL, Q4_CDSP_THERMAL_NONE, false, true),
          "task swipe-away triggers teardown");

    /* Singleton sanity */
    CHECK(q4_dmabuf_arbiter_global() != NULL, "global arbiter singleton non-null");

    q4_dmabuf_arbiter_destroy(arb);
    q4_cdsp_quarantine_reset_for_test();
}

/* -------------------------------------------------------------------------
 * 3. Persistent CDSP Startup-Probe Crash-Loop Sentinel
 * ------------------------------------------------------------------------- */
static void test_cdsp_sentinel(void) {
    char tmpl[] = "/tmp/q4_cdsp_sentinel_test_XXXXXX";
    char *dir = mkdtemp(tmpl);
    CHECK(dir != NULL, "mkdtemp for sentinel tests");
    if (!dir) return;

    char path[256];
    snprintf(path, sizeof(path), "%s/cdsp_probe.sentinel", dir);

    q4_cdsp_sentinel_decision_t dec;
    const uint64_t t0 = 1000000ULL;
    const uint64_t cd = 3600000ULL; /* 1 hour */

    /* Fresh start -> ALLOW */
    CHECK(q4_cdsp_sentinel_begin_probe(path, "build-v1", t0, 2u, cd, &dec) == Q4_CDSP_GUARD_OK,
          "fresh begin_probe");
    CHECK(dec.action == Q4_CDSP_PROBE_ALLOW && dec.detected_prior_crash == 0u,
          "fresh start allows CDSP");

    /* Simulate Crash #1: process dies before end_probe -> next launch sees in_progress==1 */
    CHECK(q4_cdsp_sentinel_begin_probe(path, "build-v1", t0 + 5000ULL, 2u, cd, &dec) == Q4_CDSP_GUARD_OK,
          "post-crash-1 begin_probe");
    CHECK(dec.detected_prior_crash == 1u && dec.new_fail_count == 1u && dec.action == Q4_CDSP_PROBE_ALLOW,
          "1st crash recorded, still allows 1 retry");

    /* Simulate Crash #2: process dies again -> fail_count reaches 2 -> SAFE MODE! */
    CHECK(q4_cdsp_sentinel_begin_probe(path, "build-v1", t0 + 10000ULL, 2u, cd, &dec) == Q4_CDSP_GUARD_OK,
          "post-crash-2 begin_probe");
    CHECK(dec.detected_prior_crash == 1u && dec.new_fail_count == 2u &&
          dec.action == Q4_CDSP_PROBE_FALLBACK_SAFE_MODE,
          "2nd crash trips FALLBACK_SAFE_MODE");

    /* Subsequent launch within cooldown stays in SAFE MODE without bumping fail_count */
    CHECK(q4_cdsp_sentinel_begin_probe(path, "build-v1", t0 + 20000ULL, 2u, cd, &dec) == Q4_CDSP_GUARD_OK,
          "safe-mode sticky within cooldown");
    CHECK(dec.action == Q4_CDSP_PROBE_FALLBACK_SAFE_MODE && dec.detected_prior_crash == 0u &&
          dec.new_fail_count == 2u,
          "stays in safe mode cleanly");

    /* Cooldown expiry -> automatically allows retry! */
    CHECK(q4_cdsp_sentinel_begin_probe(path, "build-v1", t0 + 5000ULL + cd + 1000ULL, 2u, cd, &dec) == Q4_CDSP_GUARD_OK,
          "cooldown expiry re-enables probe");
    CHECK(dec.cleared_by_cooldown == 1u && dec.action == Q4_CDSP_PROBE_ALLOW && dec.new_fail_count == 0u,
          "cooldown clears fail_count");

    /* Clean success clears state */
    CHECK(q4_cdsp_sentinel_end_probe_ok(path, "build-v1", t0 + cd + 7000ULL) == Q4_CDSP_GUARD_OK,
          "end_probe_ok");

    /* Trip crash-loop again via clean end_probe_err x2, then verify OTA fingerprint auto-reset */
    CHECK(q4_cdsp_sentinel_end_probe_err(path, "build-v1", t0 + 100ULL) == Q4_CDSP_GUARD_OK, "err 1");
    CHECK(q4_cdsp_sentinel_end_probe_err(path, "build-v1", t0 + 200ULL) == Q4_CDSP_GUARD_OK, "err 2");
    CHECK(q4_cdsp_sentinel_begin_probe(path, "build-v1", t0 + 300ULL, 2u, cd, &dec) == Q4_CDSP_GUARD_OK, "tripped");
    CHECK(dec.action == Q4_CDSP_PROBE_FALLBACK_SAFE_MODE, "graceful errors also trip safe mode");

    CHECK(q4_cdsp_sentinel_begin_probe(path, "build-v2-ota", t0 + 400ULL, 2u, cd, &dec) == Q4_CDSP_GUARD_OK,
          "OTA fingerprint change");
    CHECK(dec.cleared_by_fingerprint == 1u && dec.action == Q4_CDSP_PROBE_ALLOW && dec.new_fail_count == 0u,
          "OTA fingerprint resets crash history");

    /* Corrupt sentinel file -> fail-safe recovery */
    int fd = open(path, O_WRONLY | O_TRUNC | O_CREAT, 0600);
    CHECK(fd >= 0, "open corrupt sentinel");
    if (fd >= 0) {
        const char junk[] = "corrupt!!!not_a_sentinel\n";
        ssize_t wn = write(fd, junk, sizeof(junk) - 1u);
        CHECK(wn == (ssize_t)(sizeof(junk) - 1u), "write corrupt sentinel");
        close(fd);
    }
    CHECK(q4_cdsp_sentinel_begin_probe(path, "build-v2-ota", t0 + 500ULL, 2u, cd, &dec) == Q4_CDSP_GUARD_OK,
          "recover from corrupt sentinel");
    CHECK(dec.recovered_from_corrupt == 1u && dec.action == Q4_CDSP_PROBE_ALLOW,
          "corrupt sentinel recovers cleanly");

    /* Manual reset unlinks sentinel */
    CHECK(q4_cdsp_sentinel_reset(path) == Q4_CDSP_GUARD_OK, "manual reset");
    CHECK(q4_cdsp_sentinel_reset(path) == Q4_CDSP_GUARD_OK, "idempotent reset when absent");

    (void)rmdir(dir);
}

int main(void) {
    test_quarantine_ledger();
    test_hyperos_and_arbiter();
    test_cdsp_sentinel();
    if (g_fails != 0) {
        fprintf(stderr, "test_v421_cdsp_health_guard: FAILED (%d failures)\n", g_fails);
        return 1;
    }
    printf("test_v421_cdsp_health_guard: ALL PASS (0 failures)\n");
    return 0;
}
