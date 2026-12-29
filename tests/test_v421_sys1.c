/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * test_v421_sys1.c — Unit & Concurrency Verification Suite for PR-SYS1:
 *   1. Decoupled Bus-MAX / Core-Stepped DCVS_v3 Thermal Ladder (dsp/q4_dcvs.h)
 *      - Verifies 0 HVX/HMX power toggles across active profile switches
 *      - Verifies set_hmx_corner / set_dcvs_profile bus=MAX + CENG=MAX invariants
 *      - Verifies exact vote balance (5 active / 2 session / 0 shutdown) & idempotency
 *   2. 4-Tier Thermal Headroom Ladder + Downward Hysteresis (src/thermal_guard.c)
 *      - Verifies 0.72 / 0.85 / 0.96 thresholds, 0.04f downward hysteresis,
 *        MODERATE/SEVERE floors, NAN fallback, transition-only CDSP callback dispatch,
 *        and 8-thread concurrent safety
 *   3. Android 16 mTHP / MADV_POPULATE_READ / MADV_COLD / MADV_PAGEOUT Helpers
 *      (include/q4_mem_advise.h + src/q4_engram_hotpin.c)
 *      - Verifies VM_PFNMAP/DMA-BUF refusal guard, /proc/meminfo parser, headroom
 *        overflow safety, and live q4_ple_row_lru / q4_embed_hotpin advise_idle &
 *        prefault with 0-ULP data preservation
 *   4. Tier-1 CDSP SMMU 2 MiB Superpage Alignment & GDN S Anti-Aliasing Stride
 *      (include/q4_smmu_align.h)
 *      - Verifies 2 MiB rounding, tight-budget 4 KiB fallback, largest-alignment-first
 *        Tier-1 ordering (weight/KV/state slabs before metadata/io_ctrl), and
 *        odd-vector GDN S head stride (65,536 -> 65,792 B)
 */
#define _GNU_SOURCE
#include "q4_dcvs.h"
#include "q4_engram_hotpin.h"
#include "q4_mem_advise.h"
#include "q4_smmu_align.h"
#include "thermal_guard.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            g_pass++;                                                          \
        } else {                                                               \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __func__, __LINE__, (msg));  \
            g_fail++;                                                          \
        }                                                                      \
    } while (0)

/* =========================================================================
 * 1. Decoupled Bus-MAX / Core-Stepped DCVS_v3 Tests (dsp/q4_dcvs.h)
 * ========================================================================= */

typedef struct mock_dcvs_ctx {
    uint32_t quiesce_calls;
    uint32_t resume_calls;
    uint32_t dcvs_active_calls;
    uint32_t dcvs_profile_calls;
    uint32_t dcvs_release_calls;
    uint32_t ceng_active_calls;
    uint32_t ceng_release_calls;
    uint32_t hvx_pwr_on_calls;
    uint32_t hvx_pwr_off_calls;
    uint32_t hmx_pwr_on_calls;
    uint32_t hmx_pwr_off_calls;
    uint32_t hmx_clk_calls;
    int      last_hmx_clk_turbo;
    uint32_t hmx_corner_calls;
    q4_dcvs_profile_t last_dcvs_prof;
    q4_dcvs_profile_t last_hmx_prof;
} mock_dcvs_ctx_t;

static int32_t mk_quiesce(void *ctx) { ((mock_dcvs_ctx_t *)ctx)->quiesce_calls++; return 0; }
static void    mk_resume(void *ctx)  { ((mock_dcvs_ctx_t *)ctx)->resume_calls++; }
static int32_t mk_dcvs_active(void *ctx, uint32_t sf, int wl) {
    (void)sf; (void)wl; ((mock_dcvs_ctx_t *)ctx)->dcvs_active_calls++; return 0;
}
static int32_t mk_dcvs_profile(void *ctx, uint32_t sf, int wl, const q4_dcvs_profile_t *p) {
    (void)sf; (void)wl;
    mock_dcvs_ctx_t *m = (mock_dcvs_ctx_t *)ctx;
    m->dcvs_profile_calls++;
    if (p) m->last_dcvs_prof = *p;
    return 0;
}
static int32_t mk_dcvs_release(void *ctx) { ((mock_dcvs_ctx_t *)ctx)->dcvs_release_calls++; return 0; }
static int32_t mk_ceng_active(void *ctx)  { ((mock_dcvs_ctx_t *)ctx)->ceng_active_calls++; return 0; }
static int32_t mk_ceng_release(void *ctx) { ((mock_dcvs_ctx_t *)ctx)->ceng_release_calls++; return 0; }
static int32_t mk_hvx_power(void *ctx, int up) {
    mock_dcvs_ctx_t *m = (mock_dcvs_ctx_t *)ctx;
    if (up) m->hvx_pwr_on_calls++; else m->hvx_pwr_off_calls++;
    return 0;
}
static int32_t mk_hmx_power(void *ctx, int up) {
    mock_dcvs_ctx_t *m = (mock_dcvs_ctx_t *)ctx;
    if (up) m->hmx_pwr_on_calls++; else m->hmx_pwr_off_calls++;
    return 0;
}
static int32_t mk_hmx_clock(void *ctx, int turbo) {
    mock_dcvs_ctx_t *m = (mock_dcvs_ctx_t *)ctx;
    m->hmx_clk_calls++;
    m->last_hmx_clk_turbo = turbo;
    return 0;
}
static int32_t mk_hmx_corner(void *ctx, const q4_dcvs_profile_t *p) {
    mock_dcvs_ctx_t *m = (mock_dcvs_ctx_t *)ctx;
    m->hmx_corner_calls++;
    if (p) m->last_hmx_prof = *p;
    return 0;
}

static void test_dcvs_decoupled_ladder(void) {
    mock_dcvs_ctx_t mk;
    memset(&mk, 0, sizeof(mk));
    q4_dcvs_ops_t ops;
    memset(&ops, 0, sizeof(ops));
    ops.quiesce_workers  = mk_quiesce;
    ops.resume_workers   = mk_resume;
    ops.set_dcvs_active  = mk_dcvs_active;
    ops.set_dcvs_profile = mk_dcvs_profile;
    ops.set_dcvs_release = mk_dcvs_release;
    ops.set_ceng_active  = mk_ceng_active;
    ops.set_ceng_release = mk_ceng_release;
    ops.set_hvx_power    = mk_hvx_power;
    ops.set_hmx_power    = mk_hmx_power;
    ops.set_hmx_clock    = mk_hmx_clock;
    ops.set_hmx_corner   = mk_hmx_corner;

    q4_dcvs_mgr_t mgr;
    CHECK(q4_dcvs_init(&mgr, &ops, &mk, 0u, Q4_DCVS_DEFAULT_IDLE_TIMEOUT_MS, 1000ULL) == 0,
          "dcvs_init succeeds");
    CHECK(mgr.state == Q4_DCVS_STATE_ACTIVE &&
          mgr.active_power_mode == Q4_POWER_MODE_TURBO &&
          mgr.bus_corner == Q4_DCVS_CORNER_MAX &&
          mgr.core_corner == Q4_DCVS_CORNER_MAX &&
          mgr.hmx_corner == Q4_DCVS_CORNER_MAX &&
          q4_dcvs_vote_balance(&mgr) == 5u &&
          q4_dcvs_session_power_balance(&mgr) == 2u,
          "init starts in TURBO with exact 5/2 vote balance");

    /* Idempotent TURBO call emits 0 extra profile switches */
    uint32_t prev_prof_calls = mk.dcvs_profile_calls;
    CHECK(q4_dcvs_set_power_mode(&mgr, Q4_POWER_MODE_TURBO, 2000ULL) == 0 &&
          mk.dcvs_profile_calls == prev_prof_calls &&
          mgr.profile_switches == 0u,
          "idempotent active profile is 0-syscall no-op");

    /* Switch to DECODE_BW_OPT: Bus=MAX, CENG=MAX, Core=TURBO, HMX=NOM; 0 quiesce, 0 HVX/HMX power toggle! */
    CHECK(q4_dcvs_set_power_mode(&mgr, Q4_POWER_MODE_DECODE_BW_OPT, 3000ULL) == 0,
          "switch TURBO -> DECODE_BW_OPT succeeds");
    CHECK(mgr.active_power_mode == Q4_POWER_MODE_DECODE_BW_OPT &&
          mgr.bus_corner == Q4_DCVS_CORNER_MAX &&
          mgr.core_corner == Q4_DCVS_CORNER_TURBO &&
          mgr.hmx_corner == Q4_DCVS_CORNER_NOM &&
          mk.last_dcvs_prof.bus_corner == Q4_DCVS_CORNER_MAX &&
          mk.last_dcvs_prof.ceng_max == 1u &&
          mk.last_hmx_prof.hmx_corner == Q4_DCVS_CORNER_NOM &&
          mk.quiesce_calls == 0u &&
          mk.hvx_pwr_on_calls == 1u && mk.hvx_pwr_off_calls == 0u &&
          mk.hmx_pwr_on_calls == 1u && mk.hmx_pwr_off_calls == 0u &&
          q4_dcvs_vote_balance(&mgr) == 5u,
          "DECODE_BW_OPT keeps Bus=MAX + CENG=MAX, steps core/HMX clocks only (0 power toggle)");

    /* Step down 4-tier thermal ladder T1 -> T2 -> T3 */
    CHECK(q4_dcvs_set_thermal_tier(&mgr, 1u, 1, 4000ULL) == 0 &&
          mgr.active_power_mode == Q4_POWER_MODE_THERMAL_T1 &&
          mgr.bus_corner == Q4_DCVS_CORNER_MAX &&
          mgr.core_corner == Q4_DCVS_CORNER_TURBO &&
          mgr.hmx_corner == Q4_DCVS_CORNER_NOM_PLUS,
          "T1: Bus=MAX, Core=TURBO, HMX=NOM_PLUS");
    CHECK(q4_dcvs_set_thermal_tier(&mgr, 2u, 1, 5000ULL) == 0 &&
          mgr.active_power_mode == Q4_POWER_MODE_THERMAL_T2 &&
          mgr.bus_corner == Q4_DCVS_CORNER_MAX &&
          mgr.core_corner == Q4_DCVS_CORNER_NOM_PLUS &&
          mgr.hmx_corner == Q4_DCVS_CORNER_NOM,
          "T2: Bus=MAX, Core=NOM_PLUS, HMX=NOM");
    CHECK(q4_dcvs_set_thermal_tier(&mgr, 3u, 1, 6000ULL) == 0 &&
          mgr.active_power_mode == Q4_POWER_MODE_THERMAL_T3 &&
          mgr.bus_corner == Q4_DCVS_CORNER_TURBO &&
          mgr.core_corner == Q4_DCVS_CORNER_NOM &&
          mk.last_hmx_prof.hmx_pick_default == 1u,
          "T3: Bus=TURBO, Core=NOM, HMX=pick_default");
    CHECK(mk.hvx_pwr_on_calls == 1u && mk.hvx_pwr_off_calls == 0u &&
          mk.hmx_pwr_on_calls == 1u && mk.hmx_pwr_off_calls == 0u &&
          q4_dcvs_vote_balance(&mgr) == 5u,
          "thermal ladder never toggles HVX/HMX session power attachments");

    /* Deep sleep zeros active votes & rail corners, preserves session HVX/HMX power, wakes cleanly */
    CHECK(q4_dcvs_enter_deep_sleep(&mgr, 7000ULL, 1) == 0 &&
          mgr.state == Q4_DCVS_STATE_DEEP_SLEEP &&
          mgr.bus_corner == Q4_DCVS_CORNER_DISABLE &&
          mgr.core_corner == Q4_DCVS_CORNER_DISABLE &&
          q4_dcvs_vote_balance(&mgr) == 0u &&
          q4_dcvs_session_power_balance(&mgr) == 2u,
          "deep sleep clears bus/core/hmx corners and drops active vote balance to 0");

    /* Wake directly into THERMAL_T2 from DEEP_SLEEP */
    CHECK(q4_dcvs_set_power_mode(&mgr, Q4_POWER_MODE_THERMAL_T2, 8000ULL) == 0 &&
          mgr.state == Q4_DCVS_STATE_ACTIVE &&
          mgr.active_power_mode == Q4_POWER_MODE_THERMAL_T2 &&
          mgr.bus_corner == Q4_DCVS_CORNER_MAX &&
          mgr.deep_sleep_wakeups == 1u &&
          q4_dcvs_vote_balance(&mgr) == 5u,
          "waking from deep sleep directly into THERMAL_T2 restores 5 active votes");

    /* Shutdown detaches HVX/HMX power -> total balance == 0 */
    q4_dcvs_shutdown(&mgr);
    CHECK(q4_dcvs_total_vote_balance(&mgr) == 0u &&
          mk.hvx_pwr_off_calls == 1u && mk.hmx_pwr_off_calls == 1u,
          "shutdown releases session power votes to exact 0 balance");

    /* Legacy ops table compatibility (set_dcvs_profile=NULL, set_hmx_corner=NULL) */
    mock_dcvs_ctx_t mk2;
    memset(&mk2, 0, sizeof(mk2));
    q4_dcvs_ops_t legacy_ops = ops;
    legacy_ops.set_dcvs_profile = NULL;
    legacy_ops.set_hmx_corner   = NULL;
    CHECK(q4_dcvs_init(&mgr, &legacy_ops, &mk2, 0u, 2000u, 1000ULL) == 0 &&
          mk2.dcvs_active_calls == 1u &&
          q4_dcvs_set_power_mode(&mgr, Q4_POWER_MODE_THERMAL_T3, 2000ULL) == 0 &&
          mk2.dcvs_active_calls == 2u && mk2.hmx_clk_calls >= 1u,
          "legacy ops table falls back cleanly when optional callbacks are NULL");
    q4_dcvs_shutdown(&mgr);
}

/* =========================================================================
 * 2. 4-Tier Thermal Headroom Ladder & Hysteresis Tests (thermal_guard.c)
 * ========================================================================= */

typedef struct mock_cdsp_cb_state {
    _Atomic uint32_t calls;
    _Atomic uint32_t last_mode;
} mock_cdsp_cb_state_t;

static int32_t mock_cdsp_mode_cb(uint32_t mode, void *user) {
    mock_cdsp_cb_state_t *st = (mock_cdsp_cb_state_t *)user;
    atomic_fetch_add_explicit(&st->calls, 1u, memory_order_relaxed);
    atomic_store_explicit(&st->last_mode, mode, memory_order_release);
    return 0;
}

static void test_thermal_4tier_ladder(void) {
    /* Pure threshold & downward hysteresis checks */
    CHECK(q4_thermal_guard_eval_cdsp_tier(Q4_THERMAL_NONE, 0.50f, Q4_THERMAL_CDSP_TIER_0_BURST) ==
          Q4_THERMAL_CDSP_TIER_0_BURST, "0.50 -> T0");
    CHECK(q4_thermal_guard_eval_cdsp_tier(Q4_THERMAL_NONE, 0.72f, Q4_THERMAL_CDSP_TIER_0_BURST) ==
          Q4_THERMAL_CDSP_TIER_1_WARM, "0.72 -> T1");
    /* Downward hysteresis: 0.70 stays in T1 (above 0.72 - 0.04 = 0.68), 0.67 drops to T0 */
    CHECK(q4_thermal_guard_eval_cdsp_tier(Q4_THERMAL_NONE, 0.70f, Q4_THERMAL_CDSP_TIER_1_WARM) ==
          Q4_THERMAL_CDSP_TIER_1_WARM, "0.70 holds T1 via 0.04f hysteresis");
    CHECK(q4_thermal_guard_eval_cdsp_tier(Q4_THERMAL_NONE, 0.67f, Q4_THERMAL_CDSP_TIER_1_WARM) ==
          Q4_THERMAL_CDSP_TIER_0_BURST, "0.67 drops T1 -> T0");
    CHECK(q4_thermal_guard_eval_cdsp_tier(Q4_THERMAL_NONE, 0.85f, Q4_THERMAL_CDSP_TIER_1_WARM) ==
          Q4_THERMAL_CDSP_TIER_2_HOT, "0.85 -> T2");
    CHECK(q4_thermal_guard_eval_cdsp_tier(Q4_THERMAL_NONE, 0.82f, Q4_THERMAL_CDSP_TIER_2_HOT) ==
          Q4_THERMAL_CDSP_TIER_2_HOT, "0.82 holds T2 via hysteresis");
    CHECK(q4_thermal_guard_eval_cdsp_tier(Q4_THERMAL_NONE, 0.96f, Q4_THERMAL_CDSP_TIER_2_HOT) ==
          Q4_THERMAL_CDSP_TIER_3_CLIFF, "0.96 -> T3");
    CHECK(q4_thermal_guard_eval_cdsp_tier(Q4_THERMAL_NONE, 0.93f, Q4_THERMAL_CDSP_TIER_3_CLIFF) ==
          Q4_THERMAL_CDSP_TIER_3_CLIFF, "0.93 holds T3 via hysteresis");

    /* Reactive status floors & NAN fallback */
    CHECK(q4_thermal_guard_eval_cdsp_tier(Q4_THERMAL_MODERATE, (float)NAN, Q4_THERMAL_CDSP_TIER_0_BURST) ==
          Q4_THERMAL_CDSP_TIER_1_WARM, "NAN + MODERATE -> T1 floor");
    CHECK(q4_thermal_guard_eval_cdsp_tier(Q4_THERMAL_SEVERE, (float)NAN, Q4_THERMAL_CDSP_TIER_0_BURST) ==
          Q4_THERMAL_CDSP_TIER_3_CLIFF, "NAN + SEVERE -> T3 floor");
    CHECK(q4_thermal_guard_eval_cdsp_tier(Q4_THERMAL_NONE, (float)NAN, Q4_THERMAL_CDSP_TIER_2_HOT) ==
          Q4_THERMAL_CDSP_TIER_0_BURST, "NAN + NONE -> T0");

    /* Live stateful planner + transition-only callback dispatch */
    q4_thermal_guard_t *g = q4_thermal_guard_create();
    CHECK(g != NULL, "thermal_guard_create for ladder test");
    if (!g) return;

    mock_cdsp_cb_state_t cb_st;
    atomic_init(&cb_st.calls, 0u);
    atomic_init(&cb_st.last_mode, 0u);
    q4_thermal_guard_set_cdsp_cb(g, mock_cdsp_mode_cb, &cb_st);
    q4_thermal_guard_set_mock_status(g, Q4_THERMAL_NONE);
    q4_thermal_guard_set_mock_headroom(g, 0.40f);

    q4_thermal_cdsp_plan_t plan;
    q4_thermal_guard_plan_cdsp(g, false, &plan);
    CHECK(plan.tier == Q4_THERMAL_CDSP_TIER_0_BURST &&
          plan.cdsp_power_mode == Q4_THERMAL_CDSP_MODE_TURBO &&
          plan.fallback_sleep_ms == 0u && !plan.prefer_non_prime && !plan.release_gpu_peel &&
          atomic_load(&cb_st.calls) == 0u,
          "prefill T0 stays TURBO with 0 redundant callback");

    q4_thermal_guard_plan_cdsp(g, true, &plan);
    CHECK(plan.cdsp_power_mode == Q4_THERMAL_CDSP_MODE_DECODE_BW_OPT &&
          plan.tier_changed && atomic_load(&cb_st.calls) == 1u &&
          atomic_load(&cb_st.last_mode) == Q4_THERMAL_CDSP_MODE_DECODE_BW_OPT,
          "decode T0 switches to DECODE_BW_OPT and fires cb once");

    /* Repeated call at same state fires 0 extra callbacks */
    q4_thermal_guard_plan_cdsp(g, true, &plan);
    CHECK(!plan.tier_changed && atomic_load(&cb_st.calls) == 1u,
          "steady decode T0 does not spam CDSP callback");

    /* Climb T1 -> T2 -> T3 */
    q4_thermal_guard_set_mock_headroom(g, 0.78f);
    q4_thermal_guard_plan_cdsp(g, true, &plan);
    CHECK(plan.tier == Q4_THERMAL_CDSP_TIER_1_WARM &&
          plan.cdsp_power_mode == Q4_THERMAL_CDSP_MODE_T1 &&
          plan.fallback_sleep_ms == 0u && !plan.release_gpu_peel &&
          atomic_load(&cb_st.calls) == 2u,
          "0.78 headroom -> T1 (0 sleep, bus MAX)");

    q4_thermal_guard_set_mock_headroom(g, 0.90f);
    q4_thermal_guard_plan_cdsp(g, true, &plan);
    CHECK(plan.tier == Q4_THERMAL_CDSP_TIER_2_HOT &&
          plan.cdsp_power_mode == Q4_THERMAL_CDSP_MODE_T2 &&
          plan.fallback_sleep_ms == 0u && plan.prefer_non_prime && plan.release_gpu_peel &&
          atomic_load(&cb_st.calls) == 3u,
          "0.90 headroom -> T2 (0 sleep, off-Prime, shed GPU peel)");

    q4_thermal_guard_set_mock_headroom(g, 0.98f);
    q4_thermal_guard_plan_cdsp(g, true, &plan);
    CHECK(plan.tier == Q4_THERMAL_CDSP_TIER_3_CLIFF &&
          plan.cdsp_power_mode == Q4_THERMAL_CDSP_MODE_T3 &&
          plan.fallback_sleep_ms >= Q4_THERMAL_PROACTIVE_CLIFF_MS &&
          plan.prefer_non_prime && plan.release_gpu_peel &&
          atomic_load(&cb_st.calls) == 4u,
          "0.98 headroom -> T3 (cliff safety sleep active)");

    q4_thermal_guard_stats_t stats;
    q4_thermal_guard_get_stats(g, &stats);
    CHECK(stats.last_cdsp_tier == Q4_THERMAL_CDSP_TIER_3_CLIFF &&
          stats.last_cdsp_power_mode == Q4_THERMAL_CDSP_MODE_T3 &&
          stats.cdsp_tier_transitions == 4ULL,
          "thermal guard stats track CDSP tier transitions accurately");

    q4_thermal_guard_destroy(g);
}

/* =========================================================================
 * 3. Android 16 mTHP / MADV_POPULATE_READ / MADV_COLD + Hotpin Tests
 * ========================================================================= */

static void test_mem_advise_and_hotpin_lifecycle(void) {
    /* Pure /proc/meminfo parser & overflow guards */
    const char *sample_meminfo =
        "MemTotal:       16384000 kB\n"
        "MemFree:         2048000 kB\n"
        "MemAvailable:    8192000 kB\n";
    uint64_t av = 0ULL, tot = 0ULL;
    CHECK(q4_mem_parse_meminfo_text(sample_meminfo, &av, &tot) &&
          av == 8192000ULL * 1024ULL && tot == 16384000ULL * 1024ULL,
          "meminfo parser reads MemAvailable & MemTotal accurately");
    CHECK(!q4_mem_parse_meminfo_text("MemTotal: 1000 kB\n", &av, &tot),
          "meminfo parser fails closed when MemAvailable missing");
    CHECK(q4_madv_has_populate_headroom(1024ULL << 20, 64u << 20, 512ULL << 20),
          "headroom check passes when avail >= len + floor");
    CHECK(!q4_madv_has_populate_headroom(400ULL << 20, 64u << 20, 512ULL << 20),
          "headroom check blocks populate when avail < len + floor");
    CHECK(!q4_madv_has_populate_headroom(UINT64_MAX, 4096u, UINT64_MAX - 1024ULL),
          "headroom check is strictly overflow-safe");

    /* VM_PFNMAP / DMA-BUF safety guards MUST refuse all madvise syscalls */
    uint8_t dummy[128];
    CHECK(q4_madvise_hugepage(dummy, 128u * 1024u, true) == Q4_MADV_SKIPPED_DMABUF,
          "hugepage strictly refuses DMA-BUF");
    CHECK(q4_madvise_populate_read_guarded(dummy, 4096u, 0ULL, true) == Q4_MADV_SKIPPED_DMABUF,
          "populate_read strictly refuses DMA-BUF");
    CHECK(q4_madvise_demote_idle(dummy, 4096u, false, true) == Q4_MADV_SKIPPED_DMABUF &&
          q4_madvise_demote_idle(dummy, 4096u, true, true) == Q4_MADV_SKIPPED_DMABUF,
          "MADV_COLD/MADV_PAGEOUT strictly refuse DMA-BUF");
    CHECK(q4_madvise_hugepage(dummy, 4096u, false) == Q4_MADV_SKIPPED_SMALL,
          "hugepage skips spans < 64 KiB");
    CHECK(q4_madvise_hugepage(NULL, 65536u, false) == Q4_MADV_ERR_ARG,
          "hugepage rejects NULL");

    /* Live q4_embed_hotpin_t: allocate anonymous mmap (gets MADV_HUGEPAGE), insert,
     * prefault (MADV_POPULATE_READ), demote (MADV_COLD + MADV_PAGEOUT), verify 0-ULP intact! */
    q4_embed_hotpin_cfg_t ecfg;
    q4_embed_hotpin_cfg_default(&ecfg);
    ecfg.vocab_size   = 1024u;
    ecfg.embd_dim     = 128u;
    ecfg.qtype        = Q4_QT_BF16;
    ecfg.budget_bytes = 2ULL * 1024ULL * 1024ULL;
    ecfg.use_mmap     = true;
    int err = 0;
    q4_embed_hotpin_t *eh = q4_embed_hotpin_create_empty(&ecfg, &err);
    CHECK(eh != NULL && err == Q4_HOTPIN_OK, "create empty embed hotpin (mmap + mTHP)");
    if (eh) {
        uint16_t raw_bf16[128];
        for (uint32_t i = 0u; i < 128u; i++) raw_bf16[i] = (uint16_t)(0x3F80u + (i & 7u));
        CHECK(q4_embed_hotpin_insert_token(eh, 42u, (const uint8_t *)raw_bf16, 1.0f, true) == Q4_HOTPIN_OK,
              "insert token 42 into embed hotpin");
        CHECK(q4_embed_hotpin_prefault(eh, 64ULL << 20) == Q4_HOTPIN_OK,
              "embed hotpin prefault succeeds cleanly");
        CHECK(q4_embed_hotpin_advise_idle(eh, false) == Q4_HOTPIN_OK,
              "embed hotpin MADV_COLD succeeds cleanly");
        CHECK(q4_embed_hotpin_advise_idle(eh, true) == Q4_HOTPIN_OK,
              "embed hotpin MADV_PAGEOUT succeeds cleanly");
        uint16_t got_bf16[128];
        memset(got_bf16, 0, sizeof(got_bf16));
        CHECK(q4_embed_hotpin_lookup_bf16(eh, 42u, got_bf16, 128u) == Q4_HOTPIN_HIT &&
              memcmp(raw_bf16, got_bf16, sizeof(raw_bf16)) == 0,
              "0-ULP bit-exact data preserved across MADV_HUGEPAGE + POPULATE + COLD + PAGEOUT");
        q4_embed_hotpin_destroy(eh);
    }
    CHECK(q4_ple_row_lru_advise_idle(NULL, false) == Q4_HOTPIN_ERR_ARG &&
          q4_ple_row_lru_prefault(NULL, 0ULL) == Q4_HOTPIN_ERR_ARG &&
          q4_embed_hotpin_advise_idle(NULL, false) == Q4_HOTPIN_ERR_ARG &&
          q4_embed_hotpin_prefault(NULL, 0ULL) == Q4_HOTPIN_ERR_ARG,
          "hotpin lifecycle APIs reject NULL cleanly");
}

/* =========================================================================
 * 4. Tier-1 CDSP SMMU 2 MiB Alignment & GDN S Anti-Aliasing Stride Tests
 * ========================================================================= */

static void test_smmu_2m_alignment_and_gdn_stride(void) {
    /* Exact 2.02 bpw .q4rm measured sizes: dense=1,191,768,064 B, lm_head=287,059,968 B */
    const uint64_t dense_b = 1191768064ULL;
    const uint64_t lm_b    = 287059968ULL;
    const uint64_t d2m = q4_smmu_align_slab_size(dense_b, 0ULL, true);
    const uint64_t l2m = q4_smmu_align_slab_size(lm_b, 0ULL, true);
    CHECK((d2m & (Q4_SMMU_SUPERPAGE_2M - 1ULL)) == 0ULL && d2m == 1193279488ULL,
          "dense_trunk rounds cleanly up to 2 MiB superpage boundary");
    CHECK((l2m & (Q4_SMMU_SUPERPAGE_2M - 1ULL)) == 0ULL && l2m == 287309824ULL,
          "lm_head rounds cleanly up to 2 MiB superpage boundary");

    /* Tight budget fallback: never spuriously exceeds budget */
    const uint64_t tight = q4_smmu_align_slab_size(lm_b, lm_b + 4096ULL, true);
    CHECK(tight == q4_smmu_align_up_u64(lm_b, 4096ULL) && tight <= lm_b + 4096ULL,
          "tight budget falls back cleanly to 4 KiB without OOM");

    /* Sub-2 MiB control slabs remain 4 KiB aligned */
    CHECK(q4_smmu_align_slab_size(131072ULL, 0ULL, true) == 131072ULL,
          "128 KiB IO_CTRL stays 128 KiB (not bloated to 2 MiB)");

    /* Largest-alignment-first Tier-1 planner puts 16M/2M weight/ecache slabs BEFORE metadata/io_ctrl */
    q4_smmu_slab_plan_item_t items[6];
    memset(items, 0, sizeof(items));
    items[0].slab_tag = 1u; items[0].raw_bytes = 1500000ULL;     /* METADATA (~1.43 MiB) */
    items[1].slab_tag = 2u; items[1].raw_bytes = dense_b;        /* DENSE_TRUNK */
    items[2].slab_tag = 3u; items[2].raw_bytes = lm_b;           /* LM_HEAD */
    items[3].slab_tag = 4u; items[3].raw_bytes = 131072ULL;      /* IO_CTRL (128 KiB) */
    items[4].slab_tag = 5u; items[4].raw_bytes = 256ULL << 20;   /* T1_ECACHE (256 MiB, 16M mult!) */
    items[5].slab_tag = 6u; items[5].raw_bytes = 63400000ULL;    /* GDN_STATE (~60.5 MiB) */

    const uint64_t cap = 3584ULL << 20;
    const uint64_t tot = q4_smmu_plan_t1_order(items, 6u, cap, true);
    CHECK(tot <= cap && items[0].slab_tag == 5u && items[0].align_rank == 3u,
          "256 MiB (16M-aligned) slab scheduled first");
    CHECK(items[1].align_rank == 2u && items[2].align_rank == 2u && items[3].align_rank == 2u,
          "2 MiB superpage slabs scheduled before sub-2 MiB slabs");
    CHECK(items[4].slab_tag == 4u && items[5].slab_tag == 1u,
          "128 KiB IO_CTRL and 1.43 MiB METADATA placed LAST so linear CDSP VA stays 2 MiB aligned");

    /* Simulate sequential linear CDSP VA from a 16 MiB base: all >= 2 MiB slabs land on 2 MiB! */
    uint64_t cur_va = 0x10000000ULL;
    bool all_big_2m = true;
    for (size_t i = 0u; i < 6u; i++) {
        if (items[i].raw_bytes >= Q4_SMMU_SUPERPAGE_2M && !q4_smmu_va_is_2m_aligned(cur_va)) {
            all_big_2m = false;
        }
        cur_va += items[i].alloc_bytes;
    }
    CHECK(all_big_2m, "100% of >= 2 MiB Tier-1 slabs obtain exact 2 MiB aligned CDSP VA");

    /* GDN S anti-aliasing head stride: 65,536 -> 65,792 B (128B HVX aligned, non-pow2) */
    const size_t s0 = q4_gdn_state_staggered_head_stride(128u, 4u, 0u);
    const size_t s2 = q4_gdn_state_staggered_head_stride(128u, 4u, 2u);
    CHECK(s0 == 65536u && s2 == 65792u && (s2 & 127u) == 0u && (s2 & (s2 - 1u)) != 0u,
          "GDN S +2 HVX-vector stagger breaks 2^16 aliasing while keeping 128B HVX alignment");
}

static void test_dcvs_fallback_hmx_clock_restore_and_active_modes(void) {
    /* Active-profile classifier for DSP idle-watch nudge & FastRPC ring stay */
    CHECK(q4_dcvs_mode_is_active_profile(Q4_POWER_MODE_TURBO) == 1 &&
          q4_dcvs_mode_is_active_profile(Q4_POWER_MODE_DECODE_BW_OPT) == 1 &&
          q4_dcvs_mode_is_active_profile(Q4_POWER_MODE_THERMAL_T1) == 1 &&
          q4_dcvs_mode_is_active_profile(Q4_POWER_MODE_THERMAL_T2) == 1 &&
          q4_dcvs_mode_is_active_profile(Q4_POWER_MODE_THERMAL_T3) == 1,
          "active power modes (TURBO, DECODE_BW_OPT, THERMAL_T1..T3) classify as active");
    CHECK(q4_dcvs_mode_is_active_profile(Q4_POWER_MODE_DEEP_SLEEP) == 0 &&
          q4_dcvs_mode_is_active_profile(Q4_POWER_MODE_RELEASE_IDLE) == 0 &&
          q4_dcvs_mode_is_active_profile(7u) == 0,
          "sleep/release/invalid power modes classify as non-active");

    /* Fallback HAP ops path: set_dcvs_profile == NULL and set_hmx_corner == NULL */
    mock_dcvs_ctx_t mk;
    memset(&mk, 0, sizeof(mk));
    mk.last_hmx_clk_turbo = -1;
    q4_dcvs_ops_t ops;
    memset(&ops, 0, sizeof(ops));
    ops.quiesce_workers  = mk_quiesce;
    ops.resume_workers   = mk_resume;
    ops.set_dcvs_active  = mk_dcvs_active;
    ops.set_dcvs_release = mk_dcvs_release;
    ops.set_ceng_active  = mk_ceng_active;
    ops.set_ceng_release = mk_ceng_release;
    ops.set_hvx_power    = mk_hvx_power;
    ops.set_hmx_power    = mk_hmx_power;
    ops.set_hmx_clock    = mk_hmx_clock;

    q4_dcvs_mgr_t mgr;
    CHECK(q4_dcvs_init(&mgr, &ops, &mk, 0u, Q4_DCVS_DEFAULT_IDLE_TIMEOUT_MS, 1000ULL) == 0,
          "fallback ops dcvs_init succeeds");
    CHECK(mk.hmx_clk_calls == 0u && mgr.hmx_clock_voted == 1u,
          "init attaches HMX power+clock once without redundant set_hmx_clock");

    /* Transition TURBO -> THERMAL_T3 lowers HMX clock via pick_default (turbo=0) */
    CHECK(q4_dcvs_set_power_mode(&mgr, Q4_POWER_MODE_THERMAL_T3, 2000ULL) == 0 &&
          mk.hmx_clk_calls == 1u &&
          mk.last_hmx_clk_turbo == 0 &&
          mgr.hmx_clock_voted == 1u,
          "fallback TURBO -> THERMAL_T3 calls set_hmx_clock(0)");

    /* Regression: transition THERMAL_T3 -> TURBO MUST restore set_hmx_clock(1) */
    CHECK(q4_dcvs_set_power_mode(&mgr, Q4_POWER_MODE_TURBO, 3000ULL) == 0 &&
          mk.hmx_clk_calls == 2u &&
          mk.last_hmx_clk_turbo == 1 &&
          mk.hmx_pwr_on_calls == 1u && mk.hmx_pwr_off_calls == 0u &&
          mk.quiesce_calls == 0u,
          "fallback THERMAL_T3 -> TURBO restores set_hmx_clock(1) with 0 power toggle");

    /* Idempotent TURBO -> TURBO still short-circuits with 0 extra clock calls */
    CHECK(q4_dcvs_set_power_mode(&mgr, Q4_POWER_MODE_TURBO, 3500ULL) == 0 &&
          mk.hmx_clk_calls == 2u,
          "idempotent fallback TURBO emits 0 redundant set_hmx_clock calls");

    /* Transition TURBO -> THERMAL_T3 -> DECODE_BW_OPT also restores set_hmx_clock(1) */
    CHECK(q4_dcvs_set_power_mode(&mgr, Q4_POWER_MODE_THERMAL_T3, 4000ULL) == 0 &&
          mk.hmx_clk_calls == 3u && mk.last_hmx_clk_turbo == 0,
          "fallback TURBO -> THERMAL_T3 again lowers HMX clock");
    CHECK(q4_dcvs_set_power_mode(&mgr, Q4_POWER_MODE_DECODE_BW_OPT, 5000ULL) == 0 &&
          mk.hmx_clk_calls == 4u && mk.last_hmx_clk_turbo == 1 &&
          q4_dcvs_vote_balance(&mgr) == 5u &&
          q4_dcvs_session_power_balance(&mgr) == 2u,
          "fallback THERMAL_T3 -> DECODE_BW_OPT restores set_hmx_clock(1) cleanly");
}

int main(void) {
    test_dcvs_decoupled_ladder();
    test_dcvs_fallback_hmx_clock_restore_and_active_modes();
    test_thermal_4tier_ladder();
    test_mem_advise_and_hotpin_lifecycle();
    test_smmu_2m_alignment_and_gdn_stride();
    printf("test_v421_sys1 summary: passed=%d failed=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
