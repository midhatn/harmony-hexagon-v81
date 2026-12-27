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

/* (i) Real-cost k=0 neural-bypass contraction, 8->16 anti-lock-in re-probes,
 *     EMA-isolated k=0 SAM fallback & Arabic -> Code full recovery (MobiInfer #364/#382/#389/#437) */
static void test_k0_real_cost_bypass_and_sam_fallback(void) {
    printf("[test] (i) Real-cost k=0 bypass, 8->16 anti-lock-in re-probe & EMA-isolated SAM fallback...\n");

    /* 1. High-AL Code (AL=5.82, SM8850 G10A-2 timings): 0% downshifts, 0% k=0, neural_hot=true */
    q4_adaptive_spec_t c;
    q4_adaptive_spec_init(&c, 8u, true, true);
    (void)q4_adaptive_spec_update_hit_rate(&c, 80.5);
    const uint32_t code_acc[6] = { 5u, 5u, 4u, 6u, 5u, 4u };
    for (int i = 0; i < 30; i++) {
        uint32_t k = q4_adaptive_spec_observe_step_timed(&c, 7u, code_acc[i % 6], 28.0f, 249.0f);
        CHECK(k == 8u && q4_adaptive_spec_use_tree(&c) && !q4_adaptive_spec_is_k0_bypass(&c),
              "Code AL=5.82 stays 100% K=8 + Astra-Tree under real SM8850 timings");
    }
    CHECK(c.downshifts == 0ULL && c.k0_entries == 0ULL && c.k0_bypass_steps == 0ULL &&
          q4_adaptive_spec_is_neural_hot(&c) && !q4_adaptive_spec_allow_k0_sam_fallback(&c),
          "Code AL=5.82 is neural_hot (p_geo>=0.72), 0 downshifts, k=0 SAM fallback blocked");

    /* 2. Low-AL Arabic (AL=1.75, SM8850 G10A-3A timings: draft=24.5ms, K=4 ver=159ms, K=1=78ms):
     *    drops K=8+tree -> linear K=4 -> contracts to k=0 within 4 steps! */
    q4_adaptive_spec_reset(&c);
    (void)q4_adaptive_spec_update_hit_rate(&c, 84.5);
    const uint32_t ar_acc[4] = { 1u, 0u, 1u, 1u }; /* mean AL = 1.75 */
    uint32_t k0_enter_step = 0u;
    for (uint32_t s = 1u; s <= 6u; s++) {
        uint32_t k_now = q4_adaptive_spec_current_k(&c);
        uint32_t dn = (k_now > 1u) ? (k_now - 1u) : 0u;
        if (dn == 0u) break;
        float vms = (k_now >= 5u) ? 230.0f : ((k_now >= 3u) ? 159.0f : 120.0f);
        uint32_t acc = ar_acc[(s - 1u) % 4u];
        if (acc > dn) acc = dn;
        (void)q4_adaptive_spec_observe_step_timed(&c, dn, acc, 24.5f, vms);
        if (k0_enter_step == 0u && q4_adaptive_spec_is_k0_bypass(&c)) {
            k0_enter_step = s;
        }
    }
    CHECK(k0_enter_step >= 3u && k0_enter_step <= 5u &&
          q4_adaptive_spec_is_k0_bypass(&c) && q4_adaptive_spec_current_k(&c) == 1u &&
          !q4_adaptive_spec_use_tree(&c) && c.k0_entries == 1ULL &&
          c.k0_probe_interval == Q4_ADAPT_K0_PROBE_MIN,
          "Arabic AL=1.75 contracts to k=0 (eff_k=1) with initial re-probe interval=8");
    CHECK(q4_adaptive_spec_allow_k0_sam_fallback(&c) && !q4_adaptive_spec_is_neural_hot(&c),
          "During k=0 bypass on Arabic, zero-cost SAM/N-gram fallback is permitted");

    /* 3. EMA isolation during k=0 SAM fallback (#389) + 8->16 exponential re-probe (#437):
     *    Run 5 pure K=1 AR steps (78 ms) + 3 SAM fallback steps (total 8 steps -> triggers re-probe #1!) */
    const float saved_ewma = c.al_ewma;
    const float saved_acc  = c.ema_acc;
    const float saved_tri  = c.ema_trials;
    const float saved_td   = c.t_draft_ms_ema;
    for (int i = 0; i < 5; i++) {
        q4_adaptive_spec_observe_ar_step(&c, 78.0f);
    }
    for (int i = 0; i < 3; i++) {
        q4_adaptive_spec_observe_k0_sam_step(&c, 4u, 4u); /* 4/4 SAM hits MUST NOT pollute neural EWMA! */
    }
    CHECK(c.al_ewma == saved_ewma && c.ema_acc == saved_acc && c.ema_trials == saved_tri &&
          c.t_draft_ms_ema == saved_td && c.k0_sam_fb_steps == 3ULL && c.k0_sam_fb_accepted == 12ULL,
          "k=0 SAM fallback is 100% EMA-isolated from neural al_ewma/p_geo/t_draft_ms_ema");
    CHECK(c.k0_reprobe_pending && q4_adaptive_spec_current_k(&c) == 4u &&
          !q4_adaptive_spec_is_k0_bypass(&c) && !q4_adaptive_spec_use_tree(&c),
          "After 8 k=0 steps (5 AR + 3 SAM), scheduled K=4 re-probe arms cleanly");
    CHECK(fabsf(c.obs_comp_ms_ema[0] - 78.0f) < 1e-3f,
          "Real measured K=1 wall-clock latency locked into obs_comp_ms_ema[0]=78ms");

    /* Re-probe #1 STILL Arabic (AL=1.0, 183.5 ms/tok > 78 ms/tok) -> stays k=0, backs off 8->16 */
    (void)q4_adaptive_spec_observe_step_timed(&c, 3u, 0u, 24.5f, 159.0f);
    CHECK(q4_adaptive_spec_is_k0_bypass(&c) && c.k0_reprobes == 1ULL &&
          c.k0_reprobe_recoveries == 0ULL && c.k0_probe_interval == 16u,
          "Failed re-probe #1 keeps k=0 and backs off interval 8 -> 16");

    /* Run 15 AR steps (not yet pending), then 16th arms re-probe #2 (capped at 16!) */
    for (int i = 0; i < 15; i++) {
        q4_adaptive_spec_observe_ar_step(&c, 78.0f);
        CHECK(!c.k0_reprobe_pending, "re-probe #2 waits full 16 steps");
    }
    q4_adaptive_spec_observe_ar_step(&c, 78.0f);
    CHECK(c.k0_reprobe_pending && q4_adaptive_spec_current_k(&c) == 4u,
          "16th k=0 step arms re-probe #2 (anti-lock-in cap at 16)");

    /* Failed re-probe #2 keeps cap at 16 (never grows to 32 -> anti-lock-in!) */
    (void)q4_adaptive_spec_observe_step_timed(&c, 3u, 0u, 24.5f, 159.0f);
    CHECK(q4_adaptive_spec_is_k0_bypass(&c) && c.k0_probe_interval == 16u,
          "Anti-lock-in caps exponential re-probe interval at 16 (never 32+)");

    /* 4. Arabic -> Code transition: 16 steps later, re-probe #3 hits Code (acc=3/3 -> AL=4, 43.6ms/tok < 78ms/tok):
     *    IMMEDIATELY exits k=0 -> linear K=4 -> upshifts to K=8 + Astra-Tree in 2 steps! */
    for (int i = 0; i < 16; i++) q4_adaptive_spec_observe_ar_step(&c, 78.0f);
    CHECK(c.k0_reprobe_pending, "re-probe #3 armed after 16 steps");
    (void)q4_adaptive_spec_observe_step_timed(&c, 3u, 3u, 24.5f, 150.0f);
    CHECK(!q4_adaptive_spec_is_k0_bypass(&c) && q4_adaptive_spec_current_k(&c) == 4u &&
          c.k0_reprobe_recoveries == 1ULL && c.k0_probe_interval == 8u,
          "Arabic->Code re-probe #3 immediately exits k=0 -> linear K=4 & resets interval to 8");
    (void)q4_adaptive_spec_observe_step_timed(&c, 3u, 3u, 24.5f, 150.0f);
    (void)q4_adaptive_spec_observe_step_timed(&c, 3u, 3u, 24.5f, 150.0f);
    CHECK(q4_adaptive_spec_current_k(&c) == 8u && q4_adaptive_spec_use_tree(&c),
          "Arabic->Code recovers all the way back to K=8 + Astra-Tree within 2 steps after re-probe");

    /* 5. Moderate-AL prose where K=4 BEATS K=1 (AL=2.6, 51.9 ms/tok < 78 ms/tok) NEVER contracts to k=0 */
    q4_adaptive_spec_reset(&c);
    (void)q4_adaptive_spec_update_hit_rate(&c, 95.0);
    q4_adaptive_spec_observe_ar_step(&c, 78.0f);
    (void)q4_adaptive_spec_observe_step_timed(&c, 7u, 1u, 15.0f, 160.0f);
    (void)q4_adaptive_spec_observe_step_timed(&c, 7u, 1u, 15.0f, 160.0f);
    CHECK(q4_adaptive_spec_current_k(&c) == 4u, "drops to K=4 first");
    for (int i = 0; i < 10; i++) {
        (void)q4_adaptive_spec_observe_step_timed(&c, 3u, (i % 2 == 0) ? 2u : 1u, 15.0f, 110.0f);
    }
    CHECK(q4_adaptive_spec_current_k(&c) == 4u && !q4_adaptive_spec_is_k0_bypass(&c) &&
          c.k0_entries == 0ULL,
          "Fast drafter beating K=1 stays at K=4 (0 false k=0 contractions)");

    /* 6. Strict min() composition during k=0 re-probe with stricter 8GB cap */
    q4_adaptive_spec_reset(&c);
    (void)q4_adaptive_spec_update_hit_rate(&c, 30.0);
    (void)q4_adaptive_spec_observe_step_timed(&c, 7u, 0u, 24.0f, 260.0f);
    (void)q4_adaptive_spec_observe_step_timed(&c, 7u, 0u, 24.0f, 260.0f);
    (void)q4_adaptive_spec_observe_step_timed(&c, 3u, 0u, 24.0f, 220.0f);
    (void)q4_adaptive_spec_observe_step_timed(&c, 3u, 0u, 24.0f, 220.0f);
    CHECK(q4_adaptive_spec_is_k0_bypass(&c), "8GB low-AL enters k=0 bypass");
    for (int i = 0; i < 8; i++) q4_adaptive_spec_observe_ar_step(&c, 120.0f);
    bool t_ok = true;
    CHECK(c.k0_reprobe_pending &&
          q4_adaptive_spec_compose_k(&c, 2u, &t_ok) == 2u && !t_ok &&
          q4_adaptive_spec_compose_k(&c, 1u, &t_ok) == 1u && !t_ok,
          "Scheduled k=0 re-probe NEVER overrides stricter 8GB K=2 or K=1 AR stand-down");

    /* 7. Self-correction on unseen SoCs: if real K=1 turns out slower than prior K=4 ms/tok,
     *    2 measured K=1 steps immediately arm an early re-probe and recover to K=4! */
    q4_adaptive_spec_reset(&c);
    (void)q4_adaptive_spec_update_hit_rate(&c, 85.0);
    (void)q4_adaptive_spec_observe_step_timed(&c, 7u, 1u, 24.5f, 230.0f);
    (void)q4_adaptive_spec_observe_step_timed(&c, 7u, 0u, 24.5f, 230.0f);
    (void)q4_adaptive_spec_observe_step_timed(&c, 3u, 1u, 24.5f, 159.0f);
    (void)q4_adaptive_spec_observe_step_timed(&c, 3u, 1u, 24.5f, 159.0f);
    CHECK(q4_adaptive_spec_is_k0_bypass(&c), "enters k=0 under unmeasured K=1 prior");
    q4_adaptive_spec_observe_ar_step(&c, 120.0f);
    CHECK(!c.k0_reprobe_pending, "waits for 2 real K=1 samples before self-correcting");
    q4_adaptive_spec_observe_ar_step(&c, 120.0f);
    CHECK(c.k0_reprobe_pending && q4_adaptive_spec_current_k(&c) == 4u,
          "2 slow real K=1 steps (120ms > prior K=4 99ms/tok) immediately arm early re-probe");
    (void)q4_adaptive_spec_observe_step_timed(&c, 3u, 1u, 24.5f, 159.0f);
    CHECK(!q4_adaptive_spec_is_k0_bypass(&c) && q4_adaptive_spec_current_k(&c) == 4u,
          "Early self-correction re-probe exits k=0 cleanly back to K=4");

    /* 8. Summary line preserves original prefix + appends k0/sam/reprobe/conf telemetry */
    char sbuf[256];
    int slen = q4_adaptive_spec_format_summary(&c, sbuf, sizeof(sbuf));
    CHECK(slen > 0 && strstr(sbuf, "adaptive_spec: downshifts=") != NULL &&
          strstr(sbuf, "k0_steps=") != NULL && strstr(sbuf, "k0_sam=") != NULL &&
          strstr(sbuf, "reprobes=") != NULL && strstr(sbuf, "conf_trims=") != NULL,
          "Summary formatter emits full adaptive_spec + k0/sam/reprobe/conf_trims telemetry");
}

/* (j) Schmitt-trigger MoE hit-rate hysteresis gate for conf-cutoff (MobiInfer #553) */
static void test_schmitt_trigger_conf_cutoff(void) {
    printf("[test] (j) Schmitt-trigger MoE hit-rate conf-cutoff gate (ON<=91%%, OFF>=94%%)...\n");

    q4_adaptive_spec_t c;
    q4_adaptive_spec_init(&c, 8u, false, true);

    const float noisy_probs[7] = { 0.80f, 0.70f, 0.20f, 0.90f, 0.90f, 0.90f, 0.90f };
    const float cum_probs[7]   = { 0.50f, 0.45f, 0.40f, 0.40f, 0.40f, 0.40f, 0.40f };
    const float hot_probs[7]   = { 0.92f, 0.88f, 0.85f, 0.84f, 0.82f, 0.80f, 0.78f };
    const float weak0_probs[7] = { 0.15f, 0.90f, 0.90f, 0.90f, 0.90f, 0.90f, 0.90f };

    /* High hit (95% >= 94%) -> conf-cutoff OFF (0% regression at high hit!) */
    CHECK(!q4_adaptive_spec_update_hit_rate(&c, 95.0) && !c.conf_cutoff_active,
          "hit=95% keeps conf-cutoff OFF");
    CHECK(q4_adaptive_spec_conf_cutoff_len(&c, noisy_probs, 7u) == 7u &&
          c.conf_cutoff_trims == 0ULL,
          "At hit=95%, conf-cutoff is bypassed (0 trims even on low tail probs)");

    /* Deadband from OFF (92.5% in (91%, 94%)) -> holds OFF */
    for (int i = 0; i < 6; i++) (void)q4_adaptive_spec_update_hit_rate(&c, 92.5);
    CHECK(!c.conf_cutoff_active, "Deadband 92.5% from OFF holds conf-cutoff OFF");

    /* Drop to 86% hit (<= 91%) -> flips ON and prunes low-confidence tails */
    for (int i = 0; i < 4; i++) (void)q4_adaptive_spec_update_hit_rate(&c, 86.0);
    CHECK(c.conf_cutoff_active, "hit=86% (<=91%) engages conf-cutoff ON");
    CHECK(q4_adaptive_spec_conf_cutoff_len(&c, noisy_probs, 7u) == 2u,
          "At hit=86%, min_p=0.25 prunes tail at d=2 (p=0.20) -> keeps 2");
    CHECK(q4_adaptive_spec_conf_cutoff_len(&c, cum_probs, 7u) == 2u,
          "At hit=86%, min_cum=0.15 prunes tail at d=2 (cum=0.09) -> keeps 2");
    CHECK(q4_adaptive_spec_conf_cutoff_len(&c, weak0_probs, 7u) == 1u,
          "At hit=86%, weak root p0=0.15 keeps d=0 only (1) & prunes descendants");
    CHECK(q4_adaptive_spec_conf_cutoff_len(&c, hot_probs, 7u) == 7u,
          "At hit=86%, high-confidence Code prefix (all p>=0.78, cum=0.30) keeps all 7");
    CHECK(c.conf_cutoff_trims == 3ULL && c.conf_cutoff_tokens_trimmed == 16ULL,
          "conf_cutoff telemetry tracks exact trim count & pruned draft tokens");

    /* Deadband from ON (92.5% in (91%, 94%)) -> holds ON (Schmitt hysteresis!) */
    for (int i = 0; i < 10; i++) (void)q4_adaptive_spec_update_hit_rate(&c, 92.5);
    CHECK(c.conf_cutoff_active, "Deadband 92.5% from ON holds conf-cutoff ON (zero chatter)");

    /* Recover to 96% hit (>= 94%) -> flips OFF */
    for (int i = 0; i < 6; i++) (void)q4_adaptive_spec_update_hit_rate(&c, 96.0);
    CHECK(!c.conf_cutoff_active && q4_adaptive_spec_conf_cutoff_len(&c, noisy_probs, 7u) == 7u,
          "hit=96% (>=94%) turns conf-cutoff back OFF");

    /* Unmeasured / RAM-resident sentinel (< 0.0) -> OFF */
    (void)q4_adaptive_spec_update_hit_rate(&c, 80.0);
    CHECK(!q4_adaptive_spec_update_hit_rate(&c, -1.0) && !c.conf_cutoff_active,
          "Unmeasured sentinel (-1.0 / RAM-resident) disables conf-cutoff");
}

/* (k) Q4_DF2_ARG7_SHRINK_B (cmd->arg[7] bit 3) policy, opt-out, Step-0 prefill isolation & AL>=4 Code hold */
static void test_df2_shrink_b_and_step0_isolation(void) {
    printf("[test] (k) Q4_DF2_ARG7_SHRINK_B (arg[7] bit 3), Q4_DF2_SHRINK_B=0 & Step-0 hit-rate isolation...\n");

    /* 1. Pure bit helper: ndraft 1..6 sets bit 3, ndraft 0 or >= 7 clears bit 3 */
    CHECK(Q4_DF2_ARG7_SHRINK_B == (1ULL << 3), "Q4_DF2_ARG7_SHRINK_B matches DSP cmd->arg[7] bit 3");
    CHECK(q4_df2_shrink_b_arg7_bit(0u, true) == 0ULL, "ndraft=0 clears SHRINK_B");
    for (uint32_t d = 1u; d <= 6u; d++) {
        CHECK(q4_df2_shrink_b_arg7_bit(d, true) == Q4_DF2_ARG7_SHRINK_B,
              "ndraft in [1..6] sets Q4_DF2_ARG7_SHRINK_B when enabled");
        CHECK(q4_df2_shrink_b_arg7_bit(d, false) == 0ULL,
              "ndraft in [1..6] clears Q4_DF2_ARG7_SHRINK_B when disabled");
    }
    CHECK(q4_df2_shrink_b_arg7_bit(7u, true) == 0ULL &&
          q4_df2_shrink_b_arg7_bit(8u, true) == 0ULL &&
          q4_df2_shrink_b_arg7_bit(15u, true) == 0ULL,
          "ndraft>=7 (K=8+ Code) clears SHRINK_B (B=8 bit-exact untouched)");

    /* 2. Env toggle Q4_DF2_SHRINK_B=0|off|false|no|1 */
    (void)unsetenv("Q4_DF2_SHRINK_B");
    CHECK(q4_df2_shrink_b_env_enabled() &&
          q4_df2_shrink_b_arg7_for_ndraft(3u) == Q4_DF2_ARG7_SHRINK_B &&
          q4_df2_shrink_b_arg7_for_ndraft(1u) == Q4_DF2_ARG7_SHRINK_B &&
          q4_df2_shrink_b_arg7_for_ndraft(7u) == 0ULL,
          "Default Q4_DF2_SHRINK_B is ON for ndraft<7 and OFF for ndraft>=7");
    const char *off_vals[4] = { "0", "off", "false", "no" };
    for (int i = 0; i < 4; i++) {
        (void)setenv("Q4_DF2_SHRINK_B", off_vals[i], 1);
        CHECK(!q4_df2_shrink_b_env_enabled() &&
              q4_df2_shrink_b_arg7_for_ndraft(3u) == 0ULL &&
              q4_df2_shrink_b_arg7_for_ndraft(1u) == 0ULL,
              "Q4_DF2_SHRINK_B=0|off|false|no cleanly disables SHRINK_B");
    }
    (void)setenv("Q4_DF2_SHRINK_B", "1", 1);
    CHECK(q4_df2_shrink_b_env_enabled() &&
          q4_df2_shrink_b_arg7_for_ndraft(3u) == Q4_DF2_ARG7_SHRINK_B,
          "Q4_DF2_SHRINK_B=1 enables SHRINK_B for ndraft<7");
    (void)unsetenv("Q4_DF2_SHRINK_B");

    /* 3. Step-0 decode-delta isolation (#3175 [P2]): prefill low hit rate must NOT seed Step-0 conf-cutoff */
    q4_adaptive_spec_t c;
    q4_adaptive_spec_init(&c, 8u, false, true);
    uint64_t prev_l = 1000ULL, prev_h = 400ULL; /* Prefill finished at 40% hit rate */
    double d0 = q4_adaptive_spec_decode_delta_hit_pct(1000ULL, 400ULL, &prev_l, &prev_h);
    CHECK(d0 < 0.0 && !c.has_hit_rate && !c.conf_cutoff_active &&
          prev_l == 1000ULL && prev_h == 400ULL,
          "Step 0 (turn_lookups==prefill_lookups) returns -1.0 and does NOT seed hit_rate_ewma");
    /* Step 1: 100 decode lookups with 96 hits (96% decode hit) -> stays OFF despite 40% prefill! */
    double d1 = q4_adaptive_spec_decode_delta_hit_pct(1100ULL, 496ULL, &prev_l, &prev_h);
    CHECK(fabs(d1 - 96.0) < 1e-6 && !q4_adaptive_spec_update_hit_rate(&c, d1) &&
          c.has_hit_rate && fabsf(c.hit_rate_ewma - 96.0f) < 1e-3f && !c.conf_cutoff_active,
          "Step 1 decode delta (96%) seeds hit_rate_ewma cleanly with zero prefill bias");
    /* Step 2 with 0 new lookups -> returns -1.0 and leaves existing warm decode EWMA untouched */
    double d_idle = q4_adaptive_spec_decode_delta_hit_pct(1100ULL, 496ULL, &prev_l, &prev_h);
    CHECK(d_idle < 0.0 && fabsf(c.hit_rate_ewma - 96.0f) < 1e-3f && !c.conf_cutoff_active,
          "Zero-lookup step returns -1.0 without corrupting warm decode EWMA");
    /* Step 3..6: decode hit drops to 82% -> Schmitt trigger engages ON */
    for (int i = 0; i < 4; i++) {
        double dk = q4_adaptive_spec_decode_delta_hit_pct(prev_l + 100ULL, prev_h + 82ULL, &prev_l, &prev_h);
        (void)q4_adaptive_spec_update_hit_rate(&c, dk);
    }
    CHECK(c.conf_cutoff_active, "Sustained decode-delta hit=82% engages Schmitt conf-cutoff ON");

    /* 4. Steady Code AL >= 4.0 keeps 100% K=8 + Astra-Tree (0 downshifts, SHRINK_B=0) */
    q4_adaptive_spec_init(&c, 8u, true, true);
    for (int i = 0; i < 24; i++) {
        uint32_t acc = (i % 4 == 0) ? 4u : 3u; /* AL = 4.25 (>= 4.0) */
        uint32_t k = q4_adaptive_spec_observe_step_timed(&c, 7u, acc, 26.0f, 220.0f);
        CHECK(k == 8u && q4_adaptive_spec_use_tree(&c) &&
              q4_df2_shrink_b_arg7_for_ndraft(k - 1u) == 0ULL,
              "Code AL>=4.0 stays K=8 + Astra-Tree with 0 downshifts and B=8 untouched");
    }
    CHECK(c.downshifts == 0ULL && c.tree_off_steps == 0ULL && c.k0_entries == 0ULL,
          "Code AL>=4.0 records 0 downshifts, 0 tree_off_steps, 0 k0_entries");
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

    /* E2E OP=19 cmd builder Q4_DF2_ARG7_SHRINK_B wiring: ndraft<7 sets bit 3, ndraft=7 & env=0 clear it */
    {
        q4_cmd_t cmd;
        (void)unsetenv("Q4_DF2_SHRINK_B");
        CHECK(q4_spec_build_cmd_commit_and_draft_tree(0x70000000ULL, 2u, 16u, 3u, 42,
                                                      true, true, false, NULL, false, 0u, &cmd) == 0 &&
              (cmd.arg[7] & Q4_DF2_ARG7_SHRINK_B) == Q4_DF2_ARG7_SHRINK_B,
              "E2E OP=19 cmd builder sets Q4_DF2_ARG7_SHRINK_B for ndraft=3 (B=4)");
        CHECK(q4_spec_build_cmd_commit_and_draft_tree(0x70000000ULL, 4u, 20u, 7u, 42,
                                                      true, true, false, NULL, false, 0u, &cmd) == 0 &&
              (cmd.arg[7] & Q4_DF2_ARG7_SHRINK_B) == 0ULL,
              "E2E OP=19 cmd builder clears Q4_DF2_ARG7_SHRINK_B for ndraft=7 (B=8 Code)");
        CHECK(q4_spec_build_cmd_commit_and_draft_tree(0x70000000ULL, 1u, 24u, 0u, 42,
                                                      true, true, false, NULL, false, 0u, &cmd) == 0 &&
              (cmd.arg[7] & Q4_DF2_ARG7_SHRINK_B) == 0ULL,
              "E2E OP=19 cmd builder clears Q4_DF2_ARG7_SHRINK_B for ndraft=0");
        (void)setenv("Q4_DF2_SHRINK_B", "0", 1);
        CHECK(q4_spec_build_cmd_commit_and_draft_tree(0x70000000ULL, 2u, 16u, 3u, 42,
                                                      true, true, false, NULL, false, 0u, &cmd) == 0 &&
              (cmd.arg[7] & Q4_DF2_ARG7_SHRINK_B) == 0ULL,
              "E2E OP=19 cmd builder honors Q4_DF2_SHRINK_B=0 opt-out for ndraft=3");
        (void)unsetenv("Q4_DF2_SHRINK_B");
    }

    q4_engine_close(eng);
}
#endif /* Q4_ADAPTIVE_SPEC_E2E */

static void test_df2_sink_kv_ring_policy(void) {
    printf("[test] (l) v4.1 Sink-Preserving DFlash2 KV Ring Policy (16 BOS Sinks + 8 GB W=1024 Fallback)...\n");

    /* Default 16 GB & 12 GB tiers: W=2048, n_sinks=16, ring_cap=2064 (10.08 MiB) */
    q4_df2_kv_ring_policy_t p16 = q4_df2_resolve_kv_ring_policy(7720u, 15872u, NULL, NULL);
    q4_df2_kv_ring_policy_t p12 = q4_df2_resolve_kv_ring_policy(6656u, 11776u, NULL, NULL);
    CHECK(p16.sliding_window == 2048u && p16.n_sinks == 16u && p16.ring_cap == 2064u &&
          p16.kv_ring_bytes == 10567680ULL && (p16.flags & Q4_DF_KV_CFG_FLAG_WIN_1024) == 0u &&
          (p16.flags & Q4_DF_KV_CFG_FLAG_NO_SINKS) == 0u,
          "16 GB tier selects W=2048 + sink16 -> ring_cap=2064 (10.08 MiB)");
    CHECK(p12.sliding_window == 2048u && p12.n_sinks == 16u && p12.ring_cap == 2064u &&
          p12.kv_ring_bytes == 10567680ULL,
          "12 GB tier selects W=2048 + sink16 -> ring_cap=2064 (10.08 MiB)");

    /* 8 GB memory-pressure tier (ram_budget<=3072 MiB or sys_mem<=9216 MiB): W=1024, sink16, 5.08 MiB */
    q4_df2_kv_ring_policy_t p8_budget = q4_df2_resolve_kv_ring_policy(3072u, 7680u, NULL, NULL);
    q4_df2_kv_ring_policy_t p8_sys    = q4_df2_resolve_kv_ring_policy(0u,    7680u, NULL, NULL);
    CHECK(p8_budget.sliding_window == 1024u && p8_budget.n_sinks == 16u &&
          p8_budget.ring_cap == 1040u && p8_budget.kv_ring_bytes == 5324800ULL &&
          (p8_budget.flags & Q4_DF_KV_CFG_FLAG_WIN_1024) != 0u &&
          (p16.kv_ring_bytes - p8_budget.kv_ring_bytes) == 5242880ULL,
          "8 GB ram_budget<=3072 selects W=1024 + sink16 -> ring_cap=1040 (5.08 MiB, -5.00 MiB vs 2064)");
    CHECK(p8_sys.sliding_window == 1024u && p8_sys.n_sinks == 16u && p8_sys.ring_cap == 1040u,
          "8 GB sys_mem<=9216 auto-selects W=1024 + sink16");

    /* Explicit env overrides: Q4_DF2_KV_SINKS=0 opt-out, Q4_DF2_KV_WINDOW=1024/2048 */
    q4_df2_kv_ring_policy_t p_optout = q4_df2_resolve_kv_ring_policy(7720u, 15872u, NULL, "0");
    q4_df2_kv_ring_policy_t p_w1024  = q4_df2_resolve_kv_ring_policy(7720u, 15872u, "1024", NULL);
    q4_df2_kv_ring_policy_t p_w2048  = q4_df2_resolve_kv_ring_policy(3072u, 7680u,  "2048", NULL);
    CHECK(p_optout.n_sinks == 0u && (p_optout.flags & Q4_DF_KV_CFG_FLAG_NO_SINKS) != 0u &&
          p_optout.sliding_window == 2048u && p_optout.ring_cap == 2064u,
          "Q4_DF2_KV_SINKS=0 cleanly disables BOS sinks (legacy ring opt-out)");
    CHECK(p_w1024.sliding_window == 1024u && p_w1024.n_sinks == 16u && p_w1024.ring_cap == 1040u,
          "Q4_DF2_KV_WINDOW=1024 forces 5.08 MiB compact ring on 16 GB");
    CHECK(p_w2048.sliding_window == 2048u && p_w2048.n_sinks == 16u && p_w2048.ring_cap == 2064u,
          "Q4_DF2_KV_WINDOW=2048 overrides 8 GB default when explicitly requested");

    /* Packed IPC round-trip via env wrapper */
    (void)setenv("Q4_DF2_KV_WINDOW", "1024", 1);
    (void)setenv("Q4_DF2_KV_SINKS",  "16",   1);
    q4_df2_kv_ring_policy_t p_env = q4_df2_resolve_kv_ring_policy_env(7720u, 15872u);
    CHECK(p_env.sliding_window == 1024u && p_env.n_sinks == 16u && p_env.ring_cap == 1040u &&
          (uint32_t)(p_env.packed_cfg >> 32) == Q4_DF_KV_CFG_MAGIC,
          "q4_df2_resolve_kv_ring_policy_env reads Q4_DF2_KV_WINDOW & Q4_DF2_KV_SINKS");
    (void)unsetenv("Q4_DF2_KV_WINDOW");
    (void)unsetenv("Q4_DF2_KV_SINKS");
}

int main(void) {
    printf("=== test_adaptive_spec (v4.1 Catch #2 EWMA-AL Dynamic K & Astra-Tree) ===\n");
    test_code_high_al_stays_k8_tree();
    test_low_al_arabic_drops_tree_and_k4();
    test_very_low_al_p64_drops_to_k2();
    test_mixed_stream_upshift_recovery();
    test_adapt_8gb_composition();
    test_opt_out_env_and_flag();
    test_edge_cases_and_serve_reset();
    test_k0_real_cost_bypass_and_sam_fallback();
    test_schmitt_trigger_conf_cutoff();
    test_df2_shrink_b_and_step0_isolation();
    test_df2_sink_kv_ring_policy();
#ifdef Q4_ADAPTIVE_SPEC_E2E
    test_e2e_spec_decode_integration();
#endif
    printf("RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
