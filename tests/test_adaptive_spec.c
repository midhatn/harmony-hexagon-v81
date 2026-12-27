/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * test_adaptive_spec.c - Host C11 unit & E2E verification for EWMA
 *                        acceptance-length (AL) dynamic K and Astra-Tree
 *                        auto-throttling (src/q4_adaptive_spec.h).
 *
 * Can be compiled standalone (zero external deps, only -Isrc):
 *   gcc -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined \
 *       -Isrc tests/test_adaptive_spec.c -o /tmp/test_adaptive_spec
 *
 * Or linked with host core objects (-DQ4_ADAPTIVE_SPEC_E2E -DQ4_ENABLE_TEST_MOCKS)
 * via src/build_host.sh cpu to also execute live q4_8gb_adapt_k & q4_generate() E2E tests.
 */
#define _GNU_SOURCE
#include "q4_adaptive_spec.h"

#ifdef Q4_ADAPTIVE_SPEC_E2E
#include "q4_runtime.h"
#include "q4_8gb_stream.h"
#endif

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do {                                                \
    if (cond) {                                                              \
        g_pass++;                                                            \
    } else {                                                                 \
        g_fail++;                                                            \
        fprintf(stderr, "  [FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));  \
    }                                                                        \
} while (0)

/* (a) High-AL Code (AL ~ 5.3) stays K=8 + Astra-Tree 100% of steps (0 downshifts) */
static void test_code_high_al_stays_k8_tree(void) {
    printf("[test] (a) Code AL=5.3 stays K=8 + Astra-Tree 100%% of steps (0 downshifts)...\n");

    q4_adaptive_spec_t c;
    q4_adaptive_spec_init(&c, 8u, true, true);
    CHECK(q4_adaptive_spec_current_k(&c) == 8u && q4_adaptive_spec_use_tree(&c),
          "starts at user_K=8 + Astra-Tree");

    /* Deterministic code pattern with mean AL = 5.33 (accepted drafts in 3..6), plus isolated 1-step dip */
    const uint32_t acc_pat[12] = { 4u, 5u, 4u, 6u, 3u, 5u, 0u, 5u, 4u, 6u, 4u, 5u };
    bool all_k8_tree = true;
    for (int i = 0; i < 60; i++) {
        uint32_t k = q4_adaptive_spec_observe_step(&c, 7u, acc_pat[i % 12]);
        if (k != 8u || !q4_adaptive_spec_use_tree(&c)) all_k8_tree = false;
    }
    CHECK(all_k8_tree && c.downshifts == 0ULL && c.upshifts == 0ULL &&
          c.tree_off_steps == 0ULL && c.steps == 60ULL,
          "Code AL=5.3 stays 100% K=8 + tree across 60 steps (0 downshifts, 0 tree_off_steps)");

    /* Boundary check: step 1..2 accept >= 3 (AL >= 3.0 -> accepted_drafts >= 2) stays K=8 + tree */
    q4_adaptive_spec_reset(&c);
    for (int i = 0; i < 16; i++) {
        (void)q4_adaptive_spec_observe_step(&c, 7u, 2u); /* step_al = 3.0 */
    }
    CHECK(q4_adaptive_spec_current_k(&c) == 8u && q4_adaptive_spec_use_tree(&c) &&
          c.downshifts == 0ULL && c.tree_off_steps == 0ULL,
          "Step AL=3.0 (accepted_drafts=2) stays K=8 + tree 100% of steps");
}

/* (b) Low-AL Arabic (AL ~ 1.8) drops tree & caps K<=4 within 2-3 steps, zero oscillation */
static void test_low_al_arabic_drops_tree_and_k4(void) {
    printf("[test] (b) Arabic AL=1.8 drops tree & caps K<=4 within 2-3 steps...\n");

    q4_adaptive_spec_t c;
    q4_adaptive_spec_init(&c, 8u, true, true);

    /* Pattern with mean AL = 1.80: {2, 2, 1, 2, 2} -> accepted_drafts {1, 1, 0, 1, 1} */
    const uint32_t ar_acc[5] = { 1u, 1u, 0u, 1u, 1u };
    uint32_t downshift_step = 0u;
    for (uint32_t step = 1u; step <= 40u; step++) {
        uint32_t dn = q4_adaptive_spec_current_k(&c) - 1u;
        uint32_t acc = ar_acc[(step - 1u) % 5u];
        if (acc > dn) acc = dn;
        (void)q4_adaptive_spec_observe_step(&c, dn, acc);
        if (downshift_step == 0u && !q4_adaptive_spec_use_tree(&c) &&
            q4_adaptive_spec_current_k(&c) <= 4u) {
            downshift_step = step;
        }
    }
    CHECK(downshift_step >= 2u && downshift_step <= 3u,
          "Arabic AL=1.8 disables tree & caps K<=4 within 2-3 verify steps");
    CHECK(q4_adaptive_spec_current_k(&c) == 4u && !q4_adaptive_spec_use_tree(&c),
          "Arabic AL=1.8 settles calmly at linear K=4 (no overshoot to K=2)");
    CHECK(c.downshifts == 1ULL && c.upshifts == 0ULL && c.tree_off_steps == 38ULL,
          "Arabic AL=1.8 exhibits zero oscillation (downshifts=1, upshifts=0, tree_off_steps=38)");

    /* Even with lucky first step AL=3 followed by AL=1, 2, 2 -> drops by step 3 */
    q4_adaptive_spec_reset(&c);
    (void)q4_adaptive_spec_observe_al(&c, 3.0f);
    CHECK(q4_adaptive_spec_current_k(&c) == 8u && q4_adaptive_spec_use_tree(&c),
          "Lucky step 1 (AL=3) stays K=8 + tree");
    (void)q4_adaptive_spec_observe_al(&c, 1.0f); /* ewma = 0.6*3 + 0.4*1 = 2.20 < 2.25 (streak=1) */
    CHECK(q4_adaptive_spec_current_k(&c) == 8u && q4_adaptive_spec_use_tree(&c),
          "Single dip step stays K=8 + tree (hysteresis streak=1)");
    (void)q4_adaptive_spec_observe_al(&c, 2.0f); /* ewma = 0.6*2.20 + 0.4*2 = 2.12 < 2.25 (streak=2) */
    CHECK(q4_adaptive_spec_current_k(&c) == 4u && !q4_adaptive_spec_use_tree(&c) &&
          c.downshifts == 1ULL,
          "Lucky step 1 + two low steps drops tree & caps K=4 on step 3");
}

/* (c) Very-low-AL prose (P64/D128 AL=1.25) drops cleanly to K=2 */
static void test_very_low_al_p64_drops_to_k2(void) {
    printf("[test] (c) P64/D128 AL=1.25 drops to linear K=2 (0 oscillation)...\n");

    q4_adaptive_spec_t c;
    q4_adaptive_spec_init(&c, 8u, true, true);

    /* Pattern with mean AL = 1.25: {1, 1, 1, 2} -> accepted_drafts {0, 0, 0, 1} */
    const uint32_t low_acc[4] = { 0u, 0u, 0u, 1u };
    uint32_t k4_step = 0u, k2_step = 0u;
    for (uint32_t step = 1u; step <= 50u; step++) {
        uint32_t dn = q4_adaptive_spec_current_k(&c) - 1u;
        uint32_t acc = low_acc[(step - 1u) % 4u];
        if (acc > dn) acc = dn;
        (void)q4_adaptive_spec_observe_step(&c, dn, acc);
        if (k4_step == 0u && q4_adaptive_spec_current_k(&c) == 4u) k4_step = step;
        if (k2_step == 0u && q4_adaptive_spec_current_k(&c) == 2u) k2_step = step;
    }
    CHECK(k4_step == 2u && k2_step >= 5u && k2_step <= 6u,
          "P64/D128 AL=1.25 steps down K=8->4 at step 2 and K=4->2 by step 5-6");
    CHECK(q4_adaptive_spec_current_k(&c) == 2u && !q4_adaptive_spec_use_tree(&c),
          "P64/D128 stays at linear K=2");
    CHECK(c.downshifts == 2ULL && c.upshifts == 0ULL,
          "P64/D128 has exactly 2 downshifts and 0 false upshifts over 50 steps");
}

/* (d) Mixed Arabic/Prose -> Code stream upshifts cleanly back to K=8 + Astra-Tree */
static void test_mixed_stream_upshift_recovery(void) {
    printf("[test] (d) Mixed Arabic->Code and P64->Code streams upshift back to K=8 + tree...\n");

    /* Phase 1: Arabic (K=8+tree -> K=4 linear) -> Code block (K=4 linear -> K=8+tree) */
    q4_adaptive_spec_t c;
    q4_adaptive_spec_init(&c, 8u, true, true);
    const uint32_t ar_acc[5] = { 1u, 1u, 0u, 1u, 1u };
    for (int i = 0; i < 15; i++) {
        uint32_t dn = q4_adaptive_spec_current_k(&c) - 1u;
        uint32_t acc = ar_acc[i % 5];
        if (acc > dn) acc = dn;
        (void)q4_adaptive_spec_observe_step(&c, dn, acc);
    }
    CHECK(q4_adaptive_spec_current_k(&c) == 4u && !q4_adaptive_spec_use_tree(&c),
          "Mixed stream phase 1 (Arabic) drops to linear K=4");

    /* Transition into Python code block: high acceptance (saturated at K=4 -> dn=3, acc=3) */
    uint32_t recover_steps = 0u;
    for (uint32_t i = 1u; i <= 12u; i++) {
        uint32_t dn = q4_adaptive_spec_current_k(&c) - 1u;
        uint32_t acc = (dn >= 5u) ? 5u : dn;
        (void)q4_adaptive_spec_observe_step(&c, dn, acc);
        if (recover_steps == 0u && q4_adaptive_spec_current_k(&c) == 8u &&
            q4_adaptive_spec_use_tree(&c)) {
            recover_steps = i;
        }
    }
    CHECK(recover_steps >= 2u && recover_steps <= 4u,
          "Mixed Arabic->Code upshifts back to K=8 + Astra-Tree within 2-4 steps");
    CHECK(c.downshifts == 1ULL && c.upshifts == 1ULL &&
          q4_adaptive_spec_current_k(&c) == 8u && q4_adaptive_spec_use_tree(&c),
          "Mixed Arabic->Code cleanly restores K=8 + tree (downshifts=1, upshifts=1)");

    /* Phase 2: Full ladder K=8+tree -> K=4 -> K=2 -> K=4 -> K=8+tree -> K=4 (OFF->ON->OFF) */
    q4_adaptive_spec_reset(&c);
    for (int i = 0; i < 10; i++) {
        uint32_t dn = q4_adaptive_spec_current_k(&c) - 1u;
        (void)q4_adaptive_spec_observe_step(&c, dn, 0u);
    }
    CHECK(q4_adaptive_spec_current_k(&c) == 2u && !q4_adaptive_spec_use_tree(&c) &&
          c.downshifts == 2ULL,
          "Full ladder drops K=8+tree -> K=4 -> K=2 on sustained AL=1.0");

    /* Recover from K=2 (dn=1) via saturated 1/1 steps -> K=4 -> K=8+tree */
    bool hit_k4_intermediate = false;
    bool hit_k8_restored = false;
    for (int i = 0; i < 16; i++) {
        uint32_t dn = q4_adaptive_spec_current_k(&c) - 1u;
        (void)q4_adaptive_spec_observe_step(&c, dn, dn); /* 100% saturated at active K */
        if (q4_adaptive_spec_current_k(&c) == 4u && !q4_adaptive_spec_use_tree(&c)) {
            hit_k4_intermediate = true;
        }
        if (q4_adaptive_spec_current_k(&c) == 8u && q4_adaptive_spec_use_tree(&c)) {
            hit_k8_restored = true;
            break;
        }
    }
    CHECK(hit_k4_intermediate && hit_k8_restored && c.upshifts == 2ULL,
          "Full ladder recovers K=2 -> linear K=4 -> K=8+tree without skipping K=4");

    /* Drop back down again (tree ON -> OFF -> ON -> OFF) */
    for (int i = 0; i < 4; i++) {
        uint32_t dn = q4_adaptive_spec_current_k(&c) - 1u;
        (void)q4_adaptive_spec_observe_step(&c, dn, 0u);
    }
    CHECK(q4_adaptive_spec_current_k(&c) == 4u && !q4_adaptive_spec_use_tree(&c) &&
          c.downshifts == 3ULL,
          "Full ladder downshifts cleanly a second time (tree ON->OFF->ON->OFF)");

    /* Direct observe_al() K=2 -> K=4 upshift check (accepting 2-3 tokens at K=2) */
    q4_adaptive_spec_reset(&c);
    for (int i = 0; i < 6; i++) (void)q4_adaptive_spec_observe_al(&c, 1.0f);
    CHECK(q4_adaptive_spec_current_k(&c) == 2u, "observe_al drops to K=2");
    (void)q4_adaptive_spec_observe_al(&c, 3.0f); /* ewma = 0.6*1.0 + 0.4*3.0 = 1.80 */
    (void)q4_adaptive_spec_observe_al(&c, 3.0f); /* ewma = 0.6*1.8 + 0.4*3.0 = 2.28 >= 2.20 (streak=1) */
    CHECK(q4_adaptive_spec_current_k(&c) == 2u, "observe_al K=2->K=4 requires >=2 consecutive steps");
    (void)q4_adaptive_spec_observe_al(&c, 2.5f); /* ewma = 0.6*2.28 + 0.4*2.5 = 2.368 >= 2.20 (streak=2) */
    CHECK(q4_adaptive_spec_current_k(&c) == 4u && !q4_adaptive_spec_use_tree(&c),
          "observe_al upshifts K=2 -> linear K=4 after 2 steps >= 2.20");
}

/* (e) Composition with stricter external caps (8 GB adapt_8gb) */
static void test_adapt_8gb_composition(void) {
    printf("[test] (e) Composition with stricter adapt_8gb caps (min(ext_k, adapt_al_k))...\n");

    q4_adaptive_spec_t c;
    q4_adaptive_spec_init(&c, 8u, true, true);

    bool allow_tree = false;
    /* adapt_al at K=8+tree, adapt_8gb stricter at K=4 / K=2 / K=1 -> NEVER overridden! */
    CHECK(q4_adaptive_spec_compose_k(&c, 4u, &allow_tree) == 4u && allow_tree,
          "compose_k(ext=4, al=8+tree) respects stricter ext_k=4");
    CHECK(q4_adaptive_spec_compose_k(&c, 2u, &allow_tree) == 2u && !allow_tree,
          "compose_k(ext=2, al=8+tree) respects stricter ext_k=2 and disables tree");
    CHECK(q4_adaptive_spec_compose_k(&c, 1u, &allow_tree) == 1u && !allow_tree,
          "compose_k(ext=1, al=8+tree) respects stricter ext_k=1 (AR stand-down)");

    /* adapt_al drops to K=4 linear while 16 GB ext_k=8 -> adapt_al enforces K=4, tree=false */
    (void)q4_adaptive_spec_observe_al(&c, 1.8f);
    (void)q4_adaptive_spec_observe_al(&c, 1.8f);
    CHECK(q4_adaptive_spec_compose_k(&c, 8u, &allow_tree) == 4u && !allow_tree,
          "compose_k(ext=8, al=4+linear) enforces K=4 and tree=false");
    /* If adapt_8gb is even stricter at K=2, min(2, 4) == 2 wins */
    CHECK(q4_adaptive_spec_compose_k(&c, 2u, &allow_tree) == 2u && !allow_tree,
          "compose_k(ext=2, al=4+linear) preserves stricter 8GB K=2 cap");

#ifdef Q4_ADAPTIVE_SPEC_E2E
    /* Live q4_8gb_adapt_k_t + q4_adaptive_spec_t joint simulation under 8 GB UFS spill */
    q4_8gb_adapt_k_cfg_t cfg8;
    q4_8gb_adapt_k_cfg_default(&cfg8);
    cfg8.ram_budget_mb    = 2800u;
    cfg8.mem_total_mb     = 7800.0;
    cfg8.has_expert_spill = true;
    q4_8gb_adapt_k_t a8;
    q4_8gb_adapt_k_init(&a8, &cfg8);

    q4_adaptive_spec_reset(&c);
    bool never_exceeded_8gb = true;
    for (int i = 0; i < 20; i++) {
        uint32_t dn8 = q4_8gb_adapt_k_cap_draft_n(&a8, 30.0, 7u);
        bool t_ok = false;
        uint32_t eff_k = q4_adaptive_spec_compose_k(&c, dn8 + 1u, &t_ok);
        if (eff_k > dn8 + 1u) never_exceeded_8gb = false;
        uint32_t eff_dn = (eff_k > 1u) ? (eff_k - 1u) : 0u;
        uint32_t acc = (eff_dn > 0u) ? ((i % 4 == 0) ? 1u : 0u) : 0u;
        (void)q4_8gb_adapt_k_observe_step(&a8, eff_dn, acc, 30.0);
        if (eff_dn > 0u) (void)q4_adaptive_spec_observe_step(&c, eff_dn, acc);
    }
    CHECK(never_exceeded_8gb && q4_8gb_adapt_k_choose_k(&a8) <= 2u,
          "Live 8GB UFS-spill + adapt_al composition NEVER overrides stricter 8GB cap");
#endif
}

/* (f) Q4_ADAPTIVE_SPEC=0 opt-out and --no-adaptive-spec */
static void test_opt_out_env_and_flag(void) {
    printf("[test] (f) Q4_ADAPTIVE_SPEC=0 env parser & disabled controller pass-through...\n");

    CHECK(q4_adaptive_spec_parse_env_val(NULL) == true,    "env unset -> enabled");
    CHECK(q4_adaptive_spec_parse_env_val("") == true,      "env empty -> enabled");
    CHECK(q4_adaptive_spec_parse_env_val("1") == true,     "env=1 -> enabled");
    CHECK(q4_adaptive_spec_parse_env_val("true") == true,  "env=true -> enabled");
    CHECK(q4_adaptive_spec_parse_env_val("0") == false,    "env=0 -> disabled");
    CHECK(q4_adaptive_spec_parse_env_val("off") == false,  "env=off -> disabled");
    CHECK(q4_adaptive_spec_parse_env_val("OFF") == false,  "env=OFF -> disabled");
    CHECK(q4_adaptive_spec_parse_env_val("false") == false,"env=false -> disabled");
    CHECK(q4_adaptive_spec_parse_env_val("no") == false,   "env=no -> disabled");

    /* Live getenv check */
    (void)setenv("Q4_ADAPTIVE_SPEC", "0", 1);
    CHECK(!q4_adaptive_spec_env_enabled(), "Q4_ADAPTIVE_SPEC=0 disables controller");
    (void)setenv("Q4_ADAPTIVE_SPEC", "1", 1);
    CHECK(q4_adaptive_spec_env_enabled(), "Q4_ADAPTIVE_SPEC=1 re-enables controller");
    (void)unsetenv("Q4_ADAPTIVE_SPEC");
    CHECK(q4_adaptive_spec_env_enabled(), "unset Q4_ADAPTIVE_SPEC defaults to enabled");

    /* Disabled controller stays permanently at user_K + user_tree regardless of AL=1.0 */
    q4_adaptive_spec_t c;
    q4_adaptive_spec_init(&c, 8u, true, false);
    for (int i = 0; i < 20; i++) {
        uint32_t k = q4_adaptive_spec_observe_step(&c, 7u, 0u);
        CHECK(k == 8u && q4_adaptive_spec_use_tree(&c), "disabled controller keeps K=8+tree");
    }
    CHECK(c.downshifts == 0ULL && c.upshifts == 0ULL && c.tree_off_steps == 0ULL,
          "disabled controller records 0 downshifts/upshifts/tree_off_steps");
}

/* (g) Edge cases: user_K=1,2,4,8, tree=off, NaN/Inf, summary format, --serve reset */
static void test_edge_cases_and_serve_reset(void) {
    printf("[test] (g) Edge cases (user_K=1,2,4,8, tree=off, NaN/Inf, summary, --serve reset)...\n");

    q4_adaptive_spec_t c;

    /* user_K=1 (--spec off) */
    q4_adaptive_spec_init(&c, 1u, false, true);
    for (int i = 0; i < 10; i++) (void)q4_adaptive_spec_observe_al(&c, 1.0f);
    CHECK(q4_adaptive_spec_current_k(&c) == 1u && !q4_adaptive_spec_use_tree(&c) &&
          c.downshifts == 0ULL && c.upshifts == 0ULL && c.tree_off_steps == 0ULL,
          "user_K=1 stays K=1, tree=off, 0 transitions");

    /* user_K=0 sanitized to 1 */
    q4_adaptive_spec_init(&c, 0u, true, true);
    CHECK(q4_adaptive_spec_current_k(&c) == 1u && !q4_adaptive_spec_use_tree(&c),
          "user_K=0 sanitized to K=1, tree=off");

    /* user_K=2 (explicit --draft-n 1), tree=off */
    q4_adaptive_spec_init(&c, 2u, false, true);
    for (int i = 0; i < 10; i++) (void)q4_adaptive_spec_observe_step(&c, 1u, 0u);
    CHECK(q4_adaptive_spec_current_k(&c) == 2u && !q4_adaptive_spec_use_tree(&c) &&
          c.downshifts == 0ULL && c.upshifts == 0ULL,
          "user_K=2 tree=off never downshifts below K=2");

    /* user_K=4, tree=off: no fake tier-0->tier-1 transition on AL=1.9; drops K=4->K=2 on AL=1.2 */
    q4_adaptive_spec_init(&c, 4u, false, true);
    for (int i = 0; i < 10; i++) (void)q4_adaptive_spec_observe_al(&c, 1.9f);
    CHECK(q4_adaptive_spec_current_k(&c) == 4u && !q4_adaptive_spec_use_tree(&c) &&
          c.downshifts == 0ULL && c.tree_off_steps == 0ULL,
          "user_K=4 tree=off holds K=4 on AL=1.9 with 0 spurious downshifts");
    for (int i = 0; i < 5; i++) (void)q4_adaptive_spec_observe_al(&c, 1.2f);
    CHECK(q4_adaptive_spec_current_k(&c) == 2u && c.downshifts == 1ULL && c.tree_off_steps == 0ULL,
          "user_K=4 tree=off drops K=4->K=2 on AL=1.2 (downshifts=1, tree_off_steps=0)");
    for (int i = 0; i < 6; i++) (void)q4_adaptive_spec_observe_step(&c, 1u, 1u);
    CHECK(q4_adaptive_spec_current_k(&c) == 4u && !q4_adaptive_spec_use_tree(&c) &&
          c.upshifts == 1ULL,
          "user_K=4 tree=off recovers K=2->K=4 cleanly (never enables tree)");

    /* user_K=8, tree=off: drops K=8->4->2 and recovers 2->4->8 with tree ALWAYS false */
    q4_adaptive_spec_init(&c, 8u, false, true);
    for (int i = 0; i < 8; i++) (void)q4_adaptive_spec_observe_al(&c, 1.0f);
    CHECK(q4_adaptive_spec_current_k(&c) == 2u && !q4_adaptive_spec_use_tree(&c) &&
          c.downshifts == 2ULL && c.tree_off_steps == 0ULL,
          "user_K=8 tree=off drops 8->4->2 with tree_off_steps=0");
    for (int i = 0; i < 10; i++) (void)q4_adaptive_spec_observe_al(&c, 4.0f);
    CHECK(q4_adaptive_spec_current_k(&c) == 8u && !q4_adaptive_spec_use_tree(&c) &&
          c.upshifts == 2ULL,
          "user_K=8 tree=off recovers 2->4->8 keeping tree=off");

    /* NaN / Inf / negative input safety */
    q4_adaptive_spec_init(&c, 8u, true, true);
    (void)q4_adaptive_spec_observe_al(&c, NAN);
    (void)q4_adaptive_spec_observe_al(&c, -INFINITY);
    CHECK(isfinite(c.al_ewma) && q4_adaptive_spec_current_k(&c) == 4u,
          "NaN / -Inf sanitized safely to AL=1.0 without corrupting al_ewma");

    /* Exact -v summary formatting */
    char sbuf[160];
    int slen = q4_adaptive_spec_format_summary(&c, sbuf, sizeof(sbuf));
    CHECK(slen > 0 &&
          strstr(sbuf, "adaptive_spec: downshifts=1 upshifts=0 tree_off_steps=0 final_k=4") != NULL,
          "summary formatter emits exact 'adaptive_spec: downshifts=.. upshifts=.. tree_off_steps=.. final_k=..' line");

    /* --serve per-request reset restores clean initial Tier 0 state */
    q4_adaptive_spec_reset(&c);
    CHECK(q4_adaptive_spec_current_k(&c) == 8u && q4_adaptive_spec_use_tree(&c) &&
          c.downshifts == 0ULL && c.upshifts == 0ULL && c.tree_off_steps == 0ULL &&
          c.steps == 0ULL && !c.has_ewma,
          "q4_adaptive_spec_reset restores clean K=8 + tree state for next --serve request");
}

#ifdef Q4_ADAPTIVE_SPEC_E2E
/* (h) End-to-end q4_generate() lossless parity, opt-out, small --draft-n & --serve reset */
static void test_e2e_spec_decode_integration(void) {
    printf("[test] (h) Live E2E q4_generate() parity, tree toggle, opt-out, --draft-n 1/2 & reset...\n");

    q4_engine_config_t cfg;
    q4_engine_config_default(&cfg);
    cfg.cpu_ref_mode = true;
    cfg.max_context  = 1024u;
    q4_engine_t *eng = q4_engine_open(&cfg);
    CHECK(eng != NULL, "E2E engine opens cleanly");
    if (!eng) return;

    const int32_t prompt[6] = { 12, 34, 56, 78, 90, 102 };
    int32_t out_off[32] = {0};
    uint32_t n_off = 0u;
    q4_gen_params_t gp;
    q4_gen_params_default(&gp);
    gp.spec_mode          = Q4_SPEC_OFF;
    gp.max_tokens         = 24;
    gp.think_effort       = Q4_THINK_OFF;
    gp.ignore_eos         = true;
    gp.sample.temperature = 0.0f;
    gp.sample.top_k       = 1;
    gp.sample.seed        = 41001ULL;
    q4_turn_timings_t tm_off;
    CHECK(q4_generate(eng, prompt, 6u, &gp, NULL, NULL, out_off, &n_off, &tm_off) == Q4_FINISH_LENGTH &&
          n_off == 24u && tm_off.adaptive_spec_downshifts == 0ULL && tm_off.adaptive_spec_final_k == 1u,
          "E2E --spec off untouched (24 tok, final_k=1, 0 downshifts)");

    /* Explicit --draft-n 1 and --draft-n 2 without tree stay untouched & bit-exact */
    for (int dn = 1; dn <= 2; dn++) {
        int32_t out_d[32] = {0};
        uint32_t n_d = 0u;
        q4_turn_timings_t tm_d;
        gp.spec_mode = Q4_SPEC_DFLASH2;
        gp.draft_n   = dn;
        gp.draft_tree = false;
        gp.sam_skip_df2 = false;
        gp.sam_skip_df2_explicit = true;
        q4_engine_reset_kv(eng);
        CHECK(q4_generate(eng, prompt, 6u, &gp, NULL, NULL, out_d, &n_d, &tm_d) == Q4_FINISH_LENGTH &&
              n_d == 24u && memcmp(out_off, out_d, 24u * sizeof(int32_t)) == 0 &&
              tm_d.adaptive_spec_downshifts == 0ULL && tm_d.adaptive_spec_final_k == (uint32_t)(dn + 1),
              "E2E explicit --draft-n 1/2 untouched and 0-tok-diff vs --spec off");
    }

    /* Live Astra-Tree K=8 + fused OP=19 with adaptive-spec ON vs --no-adaptive-spec vs Q4_ADAPTIVE_SPEC=0 */
    q4_engine_set_mock_fused_spec(eng, true);
    q4_engine_set_mock_tree_verify(eng, true, true);
    q4_engine_set_mock_astra_tree(eng, true);

    int32_t out_adapt[32] = {0}, out_noflag[32] = {0}, out_noenv[32] = {0}, out_req2[32] = {0};
    uint32_t n_ad = 0u, n_nf = 0u, n_ne = 0u, n_r2 = 0u;
    q4_turn_timings_t tm_ad, tm_nf, tm_ne, tm_r2;

    gp.spec_mode             = Q4_SPEC_DFLASH2;
    gp.draft_n               = 7;
    gp.draft_tree            = true;
    gp.draft_tree_mode       = Q4_DRAFT_TREE_ASTRA;
    gp.no_astra_tree         = false;
    gp.no_adaptive_spec      = false;
    gp.sam_skip_df2          = false;
    gp.sam_skip_df2_explicit = true;
    q4_engine_reset_kv(eng);
    CHECK(q4_generate(eng, prompt, 6u, &gp, NULL, NULL, out_adapt, &n_ad, &tm_ad) == Q4_FINISH_LENGTH &&
          n_ad == 24u && memcmp(out_off, out_adapt, 24u * sizeof(int32_t)) == 0 &&
          tm_ad.tree_cycles > 0ULL,
          "E2E Astra-Tree K=8 + adaptive-spec ON achieves 0-tok-diff lossless parity vs K=1");

    /* Second consecutive request (simulating --serve) gets fresh reset and identical telemetry */
    q4_engine_reset_kv(eng);
    CHECK(q4_generate(eng, prompt, 6u, &gp, NULL, NULL, out_req2, &n_r2, &tm_r2) == Q4_FINISH_LENGTH &&
          n_r2 == 24u && memcmp(out_off, out_req2, 24u * sizeof(int32_t)) == 0 &&
          tm_r2.adaptive_spec_downshifts == tm_ad.adaptive_spec_downshifts &&
          tm_r2.adaptive_spec_final_k == tm_ad.adaptive_spec_final_k &&
          tm_r2.tree_cycles == tm_ad.tree_cycles,
          "E2E consecutive --serve request resets adaptive-spec state identically");

    /* --no-adaptive-spec opt-out */
    gp.no_adaptive_spec = true;
    q4_engine_reset_kv(eng);
    CHECK(q4_generate(eng, prompt, 6u, &gp, NULL, NULL, out_noflag, &n_nf, &tm_nf) == Q4_FINISH_LENGTH &&
          n_nf == 24u && memcmp(out_off, out_noflag, 24u * sizeof(int32_t)) == 0 &&
          tm_nf.adaptive_spec_downshifts == 0ULL && tm_nf.adaptive_spec_tree_off_steps == 0ULL &&
          tm_nf.adaptive_spec_final_k == 8u,
          "E2E --no-adaptive-spec disables throttling (0 downshifts, final_k=8)");

    /* Q4_ADAPTIVE_SPEC=0 env opt-out */
    gp.no_adaptive_spec = false;
    (void)setenv("Q4_ADAPTIVE_SPEC", "0", 1);
    q4_engine_reset_kv(eng);
    CHECK(q4_generate(eng, prompt, 6u, &gp, NULL, NULL, out_noenv, &n_ne, &tm_ne) == Q4_FINISH_LENGTH &&
          n_ne == 24u && memcmp(out_off, out_noenv, 24u * sizeof(int32_t)) == 0 &&
          tm_ne.adaptive_spec_downshifts == 0ULL && tm_ne.adaptive_spec_tree_off_steps == 0ULL &&
          tm_ne.adaptive_spec_final_k == 8u,
          "E2E Q4_ADAPTIVE_SPEC=0 env disables throttling (0 downshifts, final_k=8)");
    (void)unsetenv("Q4_ADAPTIVE_SPEC");

    q4_engine_close(eng);
}
#endif /* Q4_ADAPTIVE_SPEC_E2E */

int main(void) {
    printf("=== test_adaptive_spec (v4.1 Catch #2 EWMA-AL Dynamic K & Astra-Tree) ===\n");
    test_code_high_al_stays_k8_tree();
    test_low_al_arabic_drops_tree_and_k4();
    test_very_low_al_p64_drops_to_k2();
    test_mixed_stream_upshift_recovery();
    test_adapt_8gb_composition();
    test_opt_out_env_and_flag();
    test_edge_cases_and_serve_reset();
#ifdef Q4_ADAPTIVE_SPEC_E2E
    test_e2e_spec_decode_integration();
#endif
    printf("RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
