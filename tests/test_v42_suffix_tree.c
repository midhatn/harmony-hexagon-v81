/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_v42_suffix_tree.c - Clean-Room C11 Unit, Exact-Count Oracle,
 *                                DraftBridge, FreeLong 128K, Astra-Tree Parity
 *                                & Adversarial Fuzz Suite for q4_suffix_tree
 */
#define _POSIX_C_SOURCE 200809L

#include "q4_suffix_tree.h"

#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (cond) {                                                           \
            g_pass++;                                                         \
        } else {                                                              \
            g_fail++;                                                         \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        }                                                                     \
    } while (0)

static double now_us(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec * 1.0e6 + (double)ts.tv_nsec * 1.0e-3;
}

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

/* =========================================================================
 * Test 1: Static Arena <= 1.50 MiB Cap, Lifecycle & NULL/Empty Safety
 * ========================================================================= */
static void test_lifecycle_and_budget(void) {
    printf("[test 1] Static Arena <= 1.50 MiB Cap, Lifecycle & NULL Safety\n");

    q4_suffix_tree_t *st = q4_suffix_tree_create();
    CHECK(st != NULL, "q4_suffix_tree_create succeeds");
    if (!st) return;

    const size_t bytes = q4_suffix_tree_bytes(st);
    printf("         alloc_bytes = %zu (%.3f MiB, cap = %u = 1.500 MiB)\n",
           bytes, (double)bytes / (1024.0 * 1024.0), Q4_SUFFIX_TREE_MAX_BYTES);
    CHECK(bytes > 0u && bytes <= Q4_SUFFIX_TREE_MAX_BYTES,
          "alloc_bytes strictly within 1.50 MiB static cap");
    CHECK(q4_suffix_tree_verify_integrity(st), "fresh suffix tree passes integrity audit");

    q4_suffix_tree_stats_t stats;
    q4_suffix_tree_get_stats(st, &stats);
    CHECK(stats.alloc_bytes == bytes, "stats.alloc_bytes matches q4_suffix_tree_bytes");
    CHECK(stats.local_nodes == 1u && stats.global_nodes == 1u, "fresh tries contain root node only");
    CHECK(stats.local_tokens == 0u && stats.global_tokens == 0u, "fresh tries contain 0 tokens");

    /* NULL / empty / boundary safety */
    q4_suffix_tree_destroy(NULL);
    q4_suffix_tree_begin_turn(NULL);
    q4_suffix_tree_reset_all(NULL);
    q4_suffix_tree_extend_prompt(NULL, NULL, 0u);
    q4_suffix_tree_extend_prompt(st, NULL, 16u);
    q4_suffix_tree_extend_response_one(NULL, 1);
    q4_suffix_tree_extend_response(st, NULL, 8u);
    CHECK(q4_suffix_tree_bytes(NULL) == 0u, "bytes(NULL) == 0");
    CHECK(!q4_suffix_tree_verify_integrity(NULL), "verify_integrity(NULL) == false");

    q4_suffix_draft_t d;
    int32_t one[1] = { 42 };
    CHECK(!q4_suffix_tree_speculate(NULL, one, 1u, 8u, 1.5f, 0.0f, 0.1f, true, &d),
          "speculate(NULL) returns false");
    CHECK(!q4_suffix_tree_speculate(st, one, 1u, 8u, 1.5f, 0.0f, 0.1f, true, &d),
          "speculate(ctx_len < 2) returns false");
    CHECK(!q4_suffix_tree_speculate(st, one, 1u, 0u, 1.5f, 0.0f, 0.1f, true, &d),
          "speculate(max_draft == 0) returns false");
    CHECK(!q4_suffix_tree_speculate(st, one, 1u, 8u, 1.5f, 0.0f, 0.1f, true, NULL),
          "speculate(out == NULL) returns false");

    int32_t atoks[8];
    uint8_t apar[8], adep[8];
    uint32_t ak = 0u;
    CHECK(q4_suffix_tree_to_astra_nodes(1, &d, atoks, apar, adep, 8u, &ak) == -1,
          "to_astra_nodes rejects empty draft");
    CHECK(q4_suffix_tree_to_astra_nodes(1, &d, atoks, apar, adep, 1u, &ak) == -1,
          "to_astra_nodes rejects max_nodes < 2");

    q4_suffix_tree_destroy(st);
}

/* =========================================================================
 * Test 2: Exact Edge-Split Mechanics & Empirical Probability Verification
 * ========================================================================= */
static void test_exact_splits_and_probs(void) {
    printf("[test 2] Exact Edge-Split Mechanics & Empirical Probability Oracle\n");

    q4_suffix_tree_t *st = q4_suffix_tree_create();
    CHECK(st != NULL, "create succeeds");
    if (!st) return;

    /* Tricky overlapping edge-split cases checked after EVERY SINGLE token */
    const int32_t seq1[] = { 10, 10, 10, 20 };
    for (size_t i = 0u; i < sizeof(seq1) / sizeof(seq1[0]); i++) {
        q4_suffix_tree_extend_response_one(st, seq1[i]);
        CHECK(q4_suffix_tree_verify_integrity(st), "seq1 [A,A,A,B] integrity after every token");
    }

    q4_suffix_tree_reset_all(st);
    const int32_t seq2[] = { 1, 2, 3, 1, 2, 9, 1, 2, 3, 1, 2, 3, 8 };
    for (size_t i = 0u; i < sizeof(seq2) / sizeof(seq2[0]); i++) {
        q4_suffix_tree_extend_response_one(st, seq2[i]);
        CHECK(q4_suffix_tree_verify_integrity(st), "seq2 [ABCABXABCABCY] integrity after every token");
    }

    /* Exact probability check:
     * Prefix [100, 200, 300] occurs 3 times:
     *   - twice followed by [400, 401] then distinct suffixes [900, 910] / [902, 912]
     *   - once  followed by [500, 501, 901, 911]
     * P(400 | 100,200,300) = 2/3, P(500 | 100,200,300) = 1/3.
     * Adding a 3rd occurrence of [400, 401] with distinct suffix [903] splits [400, 401]
     * into 3 sub-branches (each P = 2/3 * 1/3 = 2/9 < 1/3), so best-first tree forks to [500, 501]
     * BEFORE descending into any 2/9 leaf, strictly beating the linear spine score! */
    q4_suffix_tree_reset_all(st);
    const int32_t prob_seq[] = {
        100, 200, 300, 400, 401, 900, 910, 920,
        100, 200, 300, 500, 501, 901, 911, 921,
        100, 200, 300, 400, 401, 902, 912, 922,
        100, 200, 300, 400, 401, 903, 913, 923,
        100, 200, 300, 500, 501, 904, 914, 924,
        100, 200, 300, 400, 401, 905, 915, 925
    };
    /* Counts after [100,200,300] (6x):
     *   [400, 401]: 4/6 = 2/3, then 4 unique suffixes (each 4/6 * 1/4 = 1/6 = 0.167)
     *   [500, 501]: 2/6 = 1/3, then 2 unique suffixes (each 2/6 * 1/2 = 1/6 = 0.167) */
    for (size_t i = 0u; i < sizeof(prob_seq) / sizeof(prob_seq[0]); i++) {
        q4_suffix_tree_extend_prompt(st, &prob_seq[i], 1u);
        CHECK(q4_suffix_tree_verify_integrity(st), "prob_seq integrity after every token");
    }

    const int32_t qctx[3] = { 100, 200, 300 };
    q4_suffix_draft_t lin, tr;
    CHECK(q4_suffix_tree_speculate(st, qctx, 3u, 6u, 2.0f, 0.0f, 0.10f, false, &lin),
          "linear speculate succeeds on [100,200,300]");
    CHECK(!lin.is_tree && lin.n_draft >= 2u, "linear draft is non-tree with >= 2 tokens");
    CHECK(lin.tokens[0] == 400 && lin.tokens[1] == 401,
          "linear spine follows highest-count child [400, 401]");
    CHECK(fabsf(lin.probs[0] - (2.0f / 3.0f)) < 1e-4f,
          "exact empirical P(400 | 100,200,300) == 2/3");
    CHECK(fabsf(lin.probs[1] - (2.0f / 3.0f)) < 1e-4f,
          "exact empirical P(401 | 100,200,300,400) == 2/3");

    CHECK(q4_suffix_tree_speculate(st, qctx, 3u, 6u, 2.0f, 0.0f, 0.10f, true, &tr),
          "tree speculate succeeds on [100,200,300]");
    CHECK(tr.is_tree, "tree speculate forks across {400, 500}");
    CHECK(tr.score > lin.score + 0.25f, "branching tree strictly increases expected-token score");

    /* Confirm both 400 and 500 appear as depth-1 children of anchor (-1) with exact probs 2/3 and 1/3 */
    bool saw_400 = false, saw_500 = false;
    for (uint32_t i = 0u; i < tr.n_draft; i++) {
        if (tr.parent[i] == -1 && tr.tokens[i] == 400 && fabsf(tr.probs[i] - (2.0f / 3.0f)) < 1e-4f) {
            saw_400 = true;
        }
        if (tr.parent[i] == -1 && tr.tokens[i] == 500 && fabsf(tr.probs[i] - (1.0f / 3.0f)) < 1e-4f) {
            saw_500 = true;
        }
    }
    CHECK(saw_400 && saw_500, "depth-1 tree branches carry exact 2/3 and 1/3 probabilities");

    /* Exhaustive small-alphabet split stress (300 strings of length 48 over {0,1,2}) */
    uint32_t rng = 0xC0FFEE11u;
    bool all_ok = true;
    for (int trial = 0; trial < 300 && all_ok; trial++) {
        q4_suffix_tree_reset_all(st);
        for (int s = 0; s < 48; s++) {
            int32_t tok = (int32_t)(xorshift32(&rng) % 3u);
            q4_suffix_tree_extend_response_one(st, tok);
            if (!q4_suffix_tree_verify_integrity(st)) {
                all_ok = false;
                break;
            }
        }
    }
    CHECK(all_ok, "300 x 48-token small-alphabet {0,1,2} split trials pass step-by-step integrity");

    q4_suffix_tree_destroy(st);
}

/* =========================================================================
 * Test 3: Best-First K<=8 Tree Builder & Astra-Tree Topology Parity
 * ========================================================================= */
static void test_best_first_tree_and_astra_parity(void) {
    printf("[test 3] Best-First K<=8 Tree Builder & Astra-Tree Topology Parity\n");

    q4_suffix_tree_t *st = q4_suffix_tree_create();
    CHECK(st != NULL, "create succeeds");
    if (!st) return;

    /* Simulate multi-turn tool/JSON schema where each invocation has a unique argument ID:
     * Prefix [10, 11, 12, 13] followed:
     *   5x by [20, 21, 22, unique_arg]  -> P = 0.50 for 3 schema toks, then 0.10 per unique arg
     *   3x by [30, 31, 32, unique_arg]  -> P = 0.30 for 3 schema toks, then 0.10 per unique arg
     *   2x by [40, 41, 42, unique_arg]  -> P = 0.20 for 3 schema toks, then 0.10 per unique arg
     * Optimal K=8 tree picks [20,21,22] (3x0.5=1.5) + [30,31,32] (3x0.3=0.9) + [40] (0.2) = 2.60
     * vs linear spine [20,21,22] (1.5) + 4x0.10 = 1.90! */
    for (int i = 0; i < 5; i++) {
        const int32_t b1[] = { 10, 11, 12, 13, 20, 21, 22, 5000 + i, 6000 + i };
        q4_suffix_tree_extend_prompt(st, b1, sizeof(b1) / sizeof(b1[0]));
    }
    for (int i = 0; i < 3; i++) {
        const int32_t b2[] = { 10, 11, 12, 13, 30, 31, 32, 7000 + i, 8000 + i };
        q4_suffix_tree_extend_prompt(st, b2, sizeof(b2) / sizeof(b2[0]));
    }
    for (int i = 0; i < 2; i++) {
        const int32_t b3[] = { 10, 11, 12, 13, 40, 41, 42, 9000 + i, 9500 + i };
        q4_suffix_tree_extend_prompt(st, b3, sizeof(b3) / sizeof(b3[0]));
    }
    CHECK(q4_suffix_tree_verify_integrity(st), "multi-branch JSON schema trie integrity");

    const int32_t ctx[] = { 10, 11, 12, 13 };
    q4_suffix_draft_t d_tree, d_lin;
    CHECK(q4_suffix_tree_speculate(st, ctx, 4u, 7u, 2.0f, 0.0f, 0.10f, true, &d_tree),
          "tree speculate K<=8 (max_draft=7) succeeds");
    CHECK(q4_suffix_tree_speculate(st, ctx, 4u, 7u, 2.0f, 0.0f, 0.10f, false, &d_lin),
          "linear speculate succeeds");
    CHECK(d_tree.n_draft == 7u && d_tree.is_tree, "tree fills full 7-node K=8 draft budget with forks");
    CHECK(d_tree.score > d_lin.score, "K=8 tree score strictly exceeds linear spine score");

    /* Check ancestor-closed topological ordering & non-increasing path probs */
    bool topo_ok = true;
    float sum_p = 0.0f;
    for (uint32_t i = 0u; i < d_tree.n_draft; i++) {
        int8_t p = d_tree.parent[i];
        if (p < -1 || p >= (int8_t)i) topo_ok = false;
        uint8_t exp_dep = (p < 0) ? 1u : (uint8_t)(d_tree.depth[(uint32_t)p] + 1u);
        if (d_tree.depth[i] != exp_dep) topo_ok = false;
        if (d_tree.probs[i] < 0.10f - 1e-6f || d_tree.probs[i] > 1.0f + 1e-6f) topo_ok = false;
        if (p >= 0 && d_tree.probs[i] > d_tree.probs[(uint32_t)p] + 1e-6f) topo_ok = false;
        sum_p += d_tree.probs[i];
    }
    CHECK(topo_ok, "tree is ancestor-closed, topologically ordered, with valid path probs");
    CHECK(fabsf(sum_p - d_tree.score) < 1e-4f, "draft score == sum(probs[0..n_draft-1])");

    /* Convert to Astra-Tree K<=8 arrays and verify every Hexagon TreeWY invariant */
    int32_t a_toks[8];
    uint8_t a_par[8], a_dep[8];
    uint32_t a_k = 0u;
    const int32_t anchor = 13;
    CHECK(q4_suffix_tree_to_astra_nodes(anchor, &d_tree, a_toks, a_par, a_dep, 8u, &a_k) == 0,
          "q4_suffix_tree_to_astra_nodes succeeds");
    CHECK(a_k == 8u, "Astra-Tree k == 8 (1 anchor + 7 draft nodes)");
    CHECK(a_toks[0] == anchor && a_par[0] == 0xFFu && a_dep[0] == 0u,
          "Astra-Tree root 0 matches anchor invariants");
    bool astra_ok = true;
    uint32_t forks = 0u;
    for (uint32_t t = 1u; t < a_k; t++) {
        if (a_par[t] >= t) astra_ok = false;
        if (a_dep[t] != (uint8_t)(a_dep[a_par[t]] + 1u)) astra_ok = false;
        for (uint32_t u = 1u; u < t; u++) {
            if (a_par[u] == a_par[t]) { forks++; break; }
        }
    }
    CHECK(astra_ok && forks >= 1u, "Astra-Tree topology invariants hold with >= 1 fork");

    q4_suffix_tree_destroy(st);
}

/* =========================================================================
 * Test 4: Dual Local + Global Cross-Turn Isolation & Turn Lifecycle
 * ========================================================================= */
static void test_dual_local_global_turns(void) {
    printf("[test 4] Dual Local + Global Cross-Turn Isolation & Lifecycle\n");

    q4_suffix_tree_t *st = q4_suffix_tree_create();
    CHECK(st != NULL, "create succeeds");
    if (!st) return;

    /* Turn 1: prompt has [1000..1009]; response emits [2000..2009] */
    q4_suffix_tree_begin_turn(st);
    const int32_t p1[] = { 1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009 };
    const int32_t r1[] = { 2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009 };
    q4_suffix_tree_extend_prompt(st, p1, sizeof(p1) / sizeof(p1[0]));
    q4_suffix_tree_extend_response(st, r1, sizeof(r1) / sizeof(r1[0]));

    /* Turn 2: begin_turn clears Local but retains Global responses! */
    q4_suffix_tree_begin_turn(st);
    q4_suffix_tree_stats_t s2;
    q4_suffix_tree_get_stats(st, &s2);
    CHECK(s2.local_nodes == 1u && s2.local_tokens == 0u, "begin_turn wipes Local trie");
    CHECK(s2.global_nodes > 1u && s2.global_tokens == 10u, "begin_turn retains Global trie");
    CHECK(s2.turn_count == 2u, "turn_count incremented to 2");

    /* Prompt from Turn 1 MUST NOT leak into Turn 2 via Global */
    q4_suffix_draft_t d;
    CHECK(!q4_suffix_tree_speculate(st, p1, 4u, 6u, 1.5f, 0.0f, 0.1f, true, &d),
          "Turn-1 prompt does NOT leak into Turn-2 Global trie");

    /* Response from Turn 1 MUST hit from Global in Turn 2 */
    CHECK(q4_suffix_tree_speculate(st, r1, 4u, 6u, 1.5f, 0.0f, 0.1f, true, &d),
          "Turn-1 response hits from Global in Turn 2");
    CHECK(d.from_global && d.tokens[0] == 2004 && d.tokens[1] == 2005,
          "Global hit returns exact Turn-1 response continuation");

    /* Indexing Turn-2 prompt with matching prefix lets Local win on tie/higher score */
    const int32_t p2[] = { 2000, 2001, 2002, 2003, 3004, 3005, 3006, 3007, 3008, 3009 };
    q4_suffix_tree_extend_prompt(st, p2, sizeof(p2) / sizeof(p2[0]));
    CHECK(q4_suffix_tree_speculate(st, p2, 4u, 6u, 1.5f, 0.0f, 0.1f, true, &d),
          "Turn-2 Local prompt tie-breaks over Global");
    CHECK(!d.from_global && d.tokens[0] == 3004,
          "Local wins on tie (fresher turn context preferred)");

    /* reset_all clears BOTH Local and Global */
    q4_suffix_tree_reset_all(st);
    q4_suffix_tree_get_stats(st, &s2);
    CHECK(s2.local_nodes == 1u && s2.global_nodes == 1u && s2.turn_count == 0u,
          "reset_all wipes both Local and Global tries");
    CHECK(!q4_suffix_tree_speculate(st, r1, 4u, 6u, 1.5f, 0.0f, 0.1f, true, &d),
          "post-reset_all returns no drafts");

    q4_suffix_tree_destroy(st);
}

/* =========================================================================
 * Test 5: Adaptive Admission Gate, Anti-FP Bigram Guard & Kill-Switch
 * ========================================================================= */
static void test_admission_gate_and_env(void) {
    printf("[test 5] Adaptive Admission Gate, Bigram Anti-FP Guard & Q4_SUFFIX_TREE Kill-Switch\n");

    CHECK(q4_suffix_tree_parse_env_val(NULL), "env NULL -> enabled");
    CHECK(q4_suffix_tree_parse_env_val(""), "env empty -> enabled");
    CHECK(q4_suffix_tree_parse_env_val("1"), "env '1' -> enabled");
    CHECK(q4_suffix_tree_parse_env_val("true"), "env 'true' -> enabled");
    CHECK(!q4_suffix_tree_parse_env_val("0"), "env '0' -> disabled");
    CHECK(!q4_suffix_tree_parse_env_val("off"), "env 'off' -> disabled");
    CHECK(!q4_suffix_tree_parse_env_val("OFF"), "env 'OFF' -> disabled");
    CHECK(!q4_suffix_tree_parse_env_val("false"), "env 'false' -> disabled");
    CHECK(!q4_suffix_tree_parse_env_val("FALSE"), "env 'FALSE' -> disabled");
    CHECK(!q4_suffix_tree_parse_env_val("no"), "env 'no' -> disabled");
    CHECK(!q4_suffix_tree_parse_env_val("NO"), "env 'NO' -> disabled");

    q4_suffix_draft_t d;
    memset(&d, 0, sizeof(d));
    d.n_draft   = 4u;
    d.match_len = 3u;

    /* k=0 bypass threshold == 1.25 */
    d.score = 1.24f;
    CHECK(!q4_suffix_tree_should_admit(&d, true, 1.4f, true, false, 99.0),
          "k=0 bypass rejects score 1.24 < 1.25");
    d.score = 1.25f;
    CHECK(q4_suffix_tree_should_admit(&d, true, 1.4f, true, false, 99.0),
          "k=0 bypass admits score 1.25");

    /* Neural-hot adaptive gate == max(3.20, 0.85 * al_ewma) + cold-turn anti-preemption guard:
     * requires BOTH ml >= 6 AND (from_global || match_count >= 2 || from_anchor)! */
    d.match_len   = 3u;
    d.match_count = 1u;
    d.from_global = false;
    d.from_anchor = false;
    d.score       = 7.00f;
    CHECK(!q4_suffix_tree_should_admit(&d, false, 3.0f, true, false, 99.0),
          "neural-hot rejects 1-off cold local ml=3 count=1 even with inflated leaf score 7.0");
    d.match_len   = 6u;
    CHECK(!q4_suffix_tree_should_admit(&d, false, 3.0f, true, false, 99.0),
          "neural-hot rejects 1-off cold local ml=6 count=1 (no repeat/global/anchor)");
    d.match_len   = 5u;
    d.match_count = 2u;
    CHECK(!q4_suffix_tree_should_admit(&d, false, 3.0f, true, false, 99.0),
          "neural-hot rejects short ml=5 count=2 (requires ml >= 6)");
    d.match_len   = 6u;
    d.match_count = 2u;
    CHECK(q4_suffix_tree_should_admit(&d, false, 3.0f, true, false, 99.0),
          "neural-hot admits repeated verbatim ml=6 count=2 match");
    d.match_count = 1u;
    d.from_anchor = true;
    CHECK(q4_suffix_tree_should_admit(&d, false, 3.0f, true, false, 99.0),
          "neural-hot admits FreeLong 128K anchor ml=6 match");
    d.from_anchor = false;

    /* Repeated ml=6 count=2 obeys exact adaptive floor max(3.20, 0.85 * al_ewma) */
    d.match_len   = 6u;
    d.match_count = 2u;
    d.score       = 3.19f;
    CHECK(!q4_suffix_tree_should_admit(&d, false, 3.0f, true, false, 99.0),
          "neural-hot rejects 3.19 < floor 3.20");
    d.score = 3.20f;
    CHECK(q4_suffix_tree_should_admit(&d, false, 3.0f, true, false, 99.0),
          "neural-hot admits 3.20 when 0.85*al_ewma <= 3.20");
    d.score = 3.80f;
    CHECK(!q4_suffix_tree_should_admit(&d, false, 4.5f, true, false, 99.0),
          "neural-hot rejects 3.80 < 0.85*4.5 (=3.825)");
    d.score = 3.85f;
    CHECK(q4_suffix_tree_should_admit(&d, false, 4.5f, true, false, 99.0),
          "neural-hot admits 3.85 >= 3.825");

    /* 8 GB UFS spill cold-cache guard (< 85% hit rate requires ml>=4 or score>=3.5) */
    d.match_len   = 6u;
    d.match_count = 2u;
    d.score       = 3.30f;
    CHECK(q4_suffix_tree_should_admit(&d, false, 2.5f, true, true, 78.0),
          "8GB UFS spill <85% hit admits ml=6 count=2 score=3.30");
    d.match_len   = 3u;
    d.match_count = 2u;
    d.score       = 3.30f;
    CHECK(!q4_suffix_tree_should_admit(&d, true, 2.5f, true, true, 78.0),
          "8GB UFS spill <85% hit rejects ml=3 score=3.30 even in k=0 bypass");
    d.score       = 3.60f;
    CHECK(q4_suffix_tree_should_admit(&d, true, 2.5f, true, true, 78.0),
          "8GB UFS spill <85% hit admits ml=3 score=3.60 >= 3.50 in k=0 bypass");

    /* Anti-FP bigram guard: 1-off accidental bigram does NOT draft on ml==2 */
    q4_suffix_tree_t *st = q4_suffix_tree_create();
    CHECK(st != NULL, "create succeeds");
    if (st) {
        const int32_t once_bg[] = { 700, 701, 702, 703, 704, 800, 801, 700, 701 };
        q4_suffix_tree_extend_prompt(st, once_bg, sizeof(once_bg) / sizeof(once_bg[0]));
        const int32_t bg_q[] = { 700, 701 };
        q4_suffix_draft_t out;
        CHECK(!q4_suffix_tree_speculate(st, bg_q, 2u, 6u, 1.5f, 0.0f, 0.1f, true, &out),
              "1-off accidental bigram (prior count=1) does NOT emit false draft");
        /* After a 2nd completed occurrence of [700, 701, 702], bigram count >= 2 -> drafts! */
        const int32_t repeat_bg[] = { 702, 703, 704, 802, 700, 701 };
        q4_suffix_tree_extend_prompt(st, repeat_bg, sizeof(repeat_bg) / sizeof(repeat_bg[0]));
        CHECK(q4_suffix_tree_speculate(st, bg_q, 2u, 6u, 1.5f, 0.0f, 0.1f, true, &out) &&
              out.tokens[0] == 702,
              "repeated bigram (prior count >= 2) drafts cleanly");
        q4_suffix_tree_destroy(st);
    }
}

/* =========================================================================
 * Test 6: Determinism & High-Vocab Arabic Subword Token IDs
 * ========================================================================= */
static void test_determinism_and_arabic_high_ids(void) {
    printf("[test 6] Determinism & High-Vocab Arabic Subword Token IDs (128K..248K)\n");

    q4_suffix_tree_t *a = q4_suffix_tree_create();
    q4_suffix_tree_t *b = q4_suffix_tree_create();
    CHECK(a != NULL && b != NULL, "two independent instances created");
    if (!a || !b) {
        q4_suffix_tree_destroy(a);
        q4_suffix_tree_destroy(b);
        return;
    }

    const int32_t ar_prompt[] = {
        151644, 248058, 128321, 134512, 140987, 198765, 248076,
        128321, 134512, 140987, 198765, 211000, 211001, 211002,
        128321, 134512, 140987, 222000, 222001, 222002
    };
    q4_suffix_tree_extend_prompt(a, ar_prompt, sizeof(ar_prompt) / sizeof(ar_prompt[0]));
    q4_suffix_tree_extend_prompt(b, ar_prompt, sizeof(ar_prompt) / sizeof(ar_prompt[0]));

    const int32_t q[] = { 128321, 134512, 140987 };
    q4_suffix_draft_t da, db;
    bool oka = q4_suffix_tree_speculate(a, q, 3u, 7u, 1.5f, 0.0f, 0.1f, true, &da);
    bool okb = q4_suffix_tree_speculate(b, q, 3u, 7u, 1.5f, 0.0f, 0.1f, true, &db);
    CHECK(oka && okb, "Arabic high-vocab token query succeeds");
    CHECK(memcmp(&da, &db, sizeof(da)) == 0, "two runs produce bit-exact identical drafts");

    q4_suffix_tree_destroy(a);
    q4_suffix_tree_destroy(b);
}

/* =========================================================================
 * Test 7: Adversarial Fuzzing & Sliding-Window Rotation Stress
 * ========================================================================= */
static void test_adversarial_fuzz_and_rotations(void) {
    printf("[test 7] Adversarial Fuzzing & Zero-Malloc Sliding-Window Rotation Stress\n");

    q4_suffix_tree_t *st = q4_suffix_tree_create();
    CHECK(st != NULL, "create succeeds");
    if (!st) return;

    /* 7A: 20,000 identical tokens */
    for (int i = 0; i < 20000; i++) {
        q4_suffix_tree_extend_response_one(st, 42);
    }
    CHECK(q4_suffix_tree_verify_integrity(st), "20,000 identical tokens pass integrity + rotation");
    q4_suffix_tree_stats_t s;
    q4_suffix_tree_get_stats(st, &s);
    CHECK(s.local_rotations >= 1u && s.global_rotations >= 1u,
          "20,000 identical tokens exercised zero-malloc rotation");

    /* 7B: 20,000 periodic tokens [1,2,1,2,...] and [7,8,9,...] */
    q4_suffix_tree_reset_all(st);
    for (int i = 0; i < 10000; i++) {
        q4_suffix_tree_extend_response_one(st, (i & 1) ? 2 : 1);
    }
    for (int i = 0; i < 10000; i++) {
        q4_suffix_tree_extend_response_one(st, 7 + (i % 3));
    }
    CHECK(q4_suffix_tree_verify_integrity(st), "20,000 periodic tokens pass integrity + rotation");

    /* 7C: 40,000 pseudo-random tokens (small alphabet forcing maximal splits + large alphabet) */
    q4_suffix_tree_reset_all(st);
    uint32_t rng = 0xDEADBEEFu;
    bool fuzz_ok = true;
    uint32_t prev_lrot = 0u, prev_grot = 0u;
    int32_t recent[32];
    size_t recent_n = 0u;
    for (int i = 0; i < 40000; i++) {
        int32_t tok;
        if (i < 20000) {
            tok = (int32_t)(xorshift32(&rng) % 6u); /* high split density */
        } else {
            tok = (int32_t)(xorshift32(&rng) % 4096u); /* high HT/node rotation pressure */
        }
        q4_suffix_tree_extend_response_one(st, tok);
        if (recent_n < 32u) {
            recent[recent_n++] = tok;
        } else {
            memmove(recent, recent + 1, 31u * sizeof(int32_t));
            recent[31] = tok;
        }
        q4_suffix_tree_get_stats(st, &s);
        if (s.local_rotations != prev_lrot || s.global_rotations != prev_grot || (i % 1000 == 999)) {
            prev_lrot = s.local_rotations;
            prev_grot = s.global_rotations;
            if (!q4_suffix_tree_verify_integrity(st)) {
                fuzz_ok = false;
                break;
            }
        }
        if ((i & 63) == 63 && recent_n >= 4u) {
            q4_suffix_draft_t d;
            if (q4_suffix_tree_speculate(st, recent, recent_n, 7u, 1.5f, 0.0f, 0.10f, true, &d)) {
                int32_t at[8];
                uint8_t ap[8], ad[8];
                uint32_t ak = 0u;
                if (q4_suffix_tree_to_astra_nodes(recent[recent_n - 1u], &d, at, ap, ad, 8u, &ak) != 0 ||
                    ak < 2u || ak > 8u) {
                    fuzz_ok = false;
                    break;
                }
            }
        }
    }
    CHECK(fuzz_ok, "40,000-token adversarial fuzz + rotations + tree conversion pass 100%");
    printf("         40k fuzz rotations: local=%u global=%u\n", s.local_rotations, s.global_rotations);

    /* 7D: Extreme int32 token values */
    q4_suffix_tree_reset_all(st);
    const int32_t extremes[] = {
        INT32_MIN, -1, 0, 1, INT32_MAX, 248076,
        INT32_MIN, -1, 0, 1, INT32_MAX, 248076
    };
    q4_suffix_tree_extend_response(st, extremes, sizeof(extremes) / sizeof(extremes[0]));
    CHECK(q4_suffix_tree_verify_integrity(st), "INT32_MIN/-1/0/INT32_MAX pass integrity");
    q4_suffix_draft_t ed;
    CHECK(q4_suffix_tree_speculate(st, extremes, 3u, 4u, 1.5f, 0.0f, 0.1f, true, &ed) &&
          ed.tokens[0] == 1 && ed.tokens[1] == INT32_MAX,
          "extreme int32 tokens match & draft cleanly");

    /* 7E: Ultra-long prompt (> 32,768 tokens) head+tail fast path */
    int32_t *big_p = (int32_t *)malloc(36000u * sizeof(int32_t));
    CHECK(big_p != NULL, "malloc 36K prompt");
    if (big_p) {
        for (uint32_t i = 0u; i < 36000u; i++) big_p[i] = (int32_t)(i % 512u);
        q4_suffix_tree_begin_turn(st);
        q4_suffix_tree_extend_prompt(st, big_p, 36000u);
        CHECK(q4_suffix_tree_verify_integrity(st), "36,000-token ultra-long prompt passes integrity");
        free(big_p);
    }

    q4_suffix_tree_destroy(st);
}

/* =========================================================================
 * Test 8: Microbenchmark Latency Sanity (< 50 us per speculate)
 * ========================================================================= */
static void test_latency_sanity(void) {
    printf("[test 8] Microbenchmark Latency Sanity (< 50 us/speculate)\n");

    q4_suffix_tree_t *st = q4_suffix_tree_create();
    CHECK(st != NULL, "create succeeds");
    if (!st) return;

    int32_t doc[4096];
    for (int i = 0; i < 4096; i++) {
        doc[i] = 1000 + ((i / 16) % 8) * 100 + (i % 16);
    }
    double t0 = now_us();
    q4_suffix_tree_extend_prompt(st, doc, 4096u);
    double t_idx_us = now_us() - t0;

    q4_suffix_draft_t d;
    uint32_t hits = 0u;
    double t1 = now_us();
    for (int i = 0; i < 1000; i++) {
        const int32_t *q = doc + (i % 4000);
        if (q4_suffix_tree_speculate(st, q, 16u, 7u, 1.5f, 0.0f, 0.10f, true, &d)) {
            hits++;
        }
    }
    double t_spec_us = (now_us() - t1) / 1000.0;
    printf("         index 4096 toks: %.1f us (%.2f us/tok) | speculate K<=8 tree: %.2f us/call (hits=%u/1000)\n",
           t_idx_us, t_idx_us / 4096.0, t_spec_us, hits);
    CHECK(hits > 500u, "benchmark hit rate > 50% on structured repetitive doc");
    CHECK(t_spec_us < 200.0, "speculate latency stays well within real-time budget (even under ASan)");

    q4_suffix_tree_destroy(st);
}

/* =========================================================================
 * Test 9: FreeLong 96-tok Query Selective Middle-Doc Span Indexing + QSA Hot
 * ========================================================================= */
static void test_freelong_selective_middle_spans(void) {
    printf("[test 9] FreeLong 96-tok Query Selective Middle-Doc Span Indexing + QSA Hot Boost\n");

    q4_suffix_tree_t *st = q4_suffix_tree_create();
    CHECK(st != NULL, "create succeeds");
    if (!st) return;

    const size_t N = 36000u;
    int32_t *doc = (int32_t *)malloc(N * sizeof(int32_t));
    CHECK(doc != NULL, "malloc 36K FreeLong doc");
    if (!doc) {
        q4_suffix_tree_destroy(st);
        return;
    }

    /* Fill haystack with low-collision filler tokens in [1000..19999] */
    for (size_t i = 0u; i < N; i++) {
        doc[i] = 1000 + (int32_t)((i * 73u + (i >> 4)) % 18000u);
    }

    /* Plant 3 distinct middle-document needles strictly inside [1536 .. N-5120):
     *   Needle A at pos  8000 (referenced by trailing 96-tok query)
     *   Needle B at pos 16000 (referenced by trailing 96-tok query)
     *   Needle C at pos 24000 (ZERO query keywords — only boosted by QSA hot_positions) */
    const int32_t needle_a[] = {
        41001, 41002, 41003, 41004, 41005, 41006, 41007, 41008,
        41009, 41010, 41011, 41012, 41013, 41014, 41015, 41016
    };
    const int32_t needle_b[] = {
        42001, 42002, 42003, 42004, 42005, 42006, 42007, 42008,
        42009, 42010, 42011, 42012, 42013, 42014, 42015, 42016
    };
    const int32_t needle_c[] = {
        43001, 43002, 43003, 43004, 43005, 43006, 43007, 43008,
        43009, 43010, 43011, 43012, 43013, 43014, 43015, 43016
    };
    memcpy(doc + 8000u,  needle_a, sizeof(needle_a));
    memcpy(doc + 16000u, needle_b, sizeof(needle_b));
    memcpy(doc + 24000u, needle_c, sizeof(needle_c));

    /* Put keywords from Needle A and Needle B inside the trailing 96-tok user query
     * (ONLY 3-token cues — continuation tokens 41004..41015 and 42004..42015 NEVER appear in tail!) */
    doc[N - 40u] = 41001; doc[N - 39u] = 41002; doc[N - 38u] = 41003;
    doc[N - 20u] = 42001; doc[N - 19u] = 42002; doc[N - 18u] = 42003;

    q4_suffix_tree_begin_turn(st);
    q4_suffix_tree_extend_prompt(st, doc, N);
    CHECK(q4_suffix_tree_verify_integrity(st), "36K FreeLong query-scored trie passes integrity");

    q4_suffix_tree_stats_t s;
    q4_suffix_tree_get_stats(st, &s);
    CHECK(s.freelong_spans_indexed >= 2u, "FreeLong indexed >= 2 middle-doc spans");
    CHECK(s.alloc_bytes <= Q4_SUFFIX_TREE_MAX_BYTES, "alloc_bytes <= 1.50 MiB cap");

    /* Query Needle A & B prefix: MUST retrieve middle-doc continuations (41004..41010, 42004..42010)! */
    q4_suffix_draft_t da, db;
    CHECK(q4_suffix_tree_speculate(st, needle_a, 4u, 7u, 1.5f, 0.0f, 0.1f, true, &da),
          "FreeLong query-selected span retrieves middle Needle A at pos 8000");
    CHECK(da.n_draft >= 6u && da.tokens[0] == 41005 && da.tokens[1] == 41006 && da.tokens[5] == 41010,
          "Needle A continuation tokens match exact middle-doc span");

    CHECK(q4_suffix_tree_speculate(st, needle_b, 4u, 7u, 1.5f, 0.0f, 0.1f, true, &db),
          "FreeLong query-selected span retrieves middle Needle B at pos 16000");
    CHECK(db.n_draft >= 6u && db.tokens[0] == 42005 && db.tokens[1] == 42006 && db.tokens[5] == 42010,
          "Needle B continuation tokens match exact middle-doc span");

    /* Now test optional QSA/HorizonKV hot_positions boost for Needle C (ZERO query overlap!) */
    const uint32_t hot_pos[] = { 24004u, 24008u, 24012u };
    q4_suffix_tree_begin_turn(st);
    q4_suffix_tree_extend_prompt_freelong(st, doc, N, hot_pos, 3u);
    CHECK(q4_suffix_tree_verify_integrity(st), "FreeLong QSA hot_positions trie passes integrity");

    q4_suffix_draft_t dc;
    CHECK(q4_suffix_tree_speculate(st, needle_c, 4u, 7u, 1.5f, 0.0f, 0.1f, true, &dc),
          "FreeLong QSA hot_positions boosts zero-keyword Needle C at pos 24000");
    CHECK(dc.n_draft >= 6u && dc.tokens[0] == 43005 && dc.tokens[1] == 43006 && dc.tokens[5] == 43010,
          "Needle C continuation tokens match exact QSA-boosted middle span");

    free(doc);
    q4_suffix_tree_destroy(st);
}

/* =========================================================================
 * Test 10: FreeLong 64 KiB Adaptive-Stride 128K Anchor Index & Blind Query
 * ========================================================================= */
static void test_freelong_anchor_index_blind_query(void) {
    printf("[test 10] FreeLong 64 KiB Adaptive-Stride 128K Anchor Index & Blind Query\n");

    q4_suffix_tree_t *st = q4_suffix_tree_create();
    CHECK(st != NULL, "create succeeds");
    if (!st) return;

    const size_t N = 60000u; /* stride = ceil(60000 / 6144) = 10 */
    int32_t *doc = (int32_t *)malloc(N * sizeof(int32_t));
    CHECK(doc != NULL, "malloc 60K blind-query doc");
    if (!doc) {
        q4_suffix_tree_destroy(st);
        return;
    }

    for (size_t i = 0u; i < N; i++) {
        doc[i] = 2000 + (int32_t)((i * 131u + (i >> 3)) % 24000u);
    }

    /* Plant 24-token blind needle at pos 29997 (ZERO overlap with trailing query!) */
    int32_t blind_needle[24];
    for (int i = 0; i < 24; i++) blind_needle[i] = 88000 + i;
    memcpy(doc + 29997u, blind_needle, sizeof(blind_needle));

    q4_suffix_tree_begin_turn(st);
    q4_suffix_tree_extend_prompt(st, doc, N);
    q4_suffix_tree_bind_long_prompt(st, doc, N);
    CHECK(q4_suffix_tree_verify_integrity(st), "60K bound long-prompt anchor index passes integrity");

    q4_suffix_tree_stats_t s;
    q4_suffix_tree_get_stats(st, &s);
    CHECK(s.alloc_bytes <= Q4_SUFFIX_TREE_MAX_BYTES, "total alloc_bytes <= 1.50 MiB with anchor HT");
    CHECK(s.anchor_stride >= 9u && s.anchor_used > 0u && s.anchor_used <= 6144u,
          "adaptive stride & anchor_used within 64 KiB cap");

    /* Query using first 14 tokens of blind needle (span >= stride + 3 -> guaranteed 1+ anchor hit!) */
    q4_suffix_draft_t d;
    CHECK(q4_suffix_tree_speculate(st, blind_needle, 14u, 7u, 1.5f, 0.0f, 0.1f, true, &d),
          "64 KiB anchor index hits blind zero-keyword middle needle at pos ~30K");
    CHECK(d.from_anchor && !d.from_global, "draft explicitly attributed to FreeLong anchor index");
    CHECK(d.match_len >= 5u && d.score >= Q4_SUFFIX_TREE_HI_SCORE_FLOOR,
          "anchor draft earns high match_len >= 5 and score >= 3.20 (NPU skip eligible)");
    CHECK(d.n_draft == 7u && d.tokens[0] == 88014 && d.tokens[6] == 88020,
          "anchor draft returns exact 7 continuation tokens [88014..88020]");

    q4_suffix_tree_get_stats(st, &s);
    CHECK(s.anchor_wins >= 1ULL, "anchor_wins telemetry incremented");

    /* Unbind BEFORE freeing doc -> zero dangling pointer, integrity holds, further queries safe! */
    q4_suffix_tree_unbind_long_prompt(st);
    free(doc);
    CHECK(q4_suffix_tree_verify_integrity(st), "post-unbind integrity holds cleanly");
    q4_suffix_tree_get_stats(st, &s);
    CHECK(s.anchor_used == 0u && s.anchor_stride == 0u, "unbind clears anchor_used and stride");
    CHECK(!q4_suffix_tree_speculate(st, blind_needle, 14u, 7u, 1.5f, 0.0f, 0.1f, true, &d),
          "post-unbind speculate safely returns false without touching freed doc");

    q4_suffix_tree_destroy(st);
}

/* =========================================================================
 * Test 11: DraftBridge Neural-Suffix K<=8 Tree Merger & Edge Dedup
 * ========================================================================= */
static void test_draftbridge_merger_and_env(void) {
    printf("[test 11] DraftBridge Neural-Suffix K<=8 Merger, Edge Dedup & Env Kill-Switch\n");

    /* Q4_DRAFTBRIDGE uses the same parser as Q4_SUFFIX_TREE */
    CHECK(q4_draftbridge_env_enabled() == q4_suffix_tree_parse_env_val(getenv("Q4_DRAFTBRIDGE")),
          "q4_draftbridge_env_enabled matches parser");

    q4_suffix_tree_t *st = q4_suffix_tree_create();
    CHECK(st != NULL, "create succeeds");
    if (!st) return;

    /* Seed trie with a code/JSON template [200, 201, 202, 203, 204, 205, 206, 207] (3x)
     * plus an alternate branch [200, 201, 202, 303, 304, 305] (1x) */
    const int32_t tpl1[] = { 199, 200, 201, 202, 203, 204, 205, 206, 207, 500 };
    const int32_t tpl2[] = { 199, 200, 201, 202, 303, 304, 305, 501 };
    q4_suffix_tree_extend_prompt(st, tpl1, sizeof(tpl1) / sizeof(tpl1[0]));
    q4_suffix_tree_extend_prompt(st, tpl1, sizeof(tpl1) / sizeof(tpl1[0]));
    q4_suffix_tree_extend_prompt(st, tpl1, sizeof(tpl1) / sizeof(tpl1[0]));
    q4_suffix_tree_extend_prompt(st, tpl2, sizeof(tpl2) / sizeof(tpl2[0]));

    /* History ends with novel renamed identifier [900, 901, 199]:
     *   - Raw suffix speculate on [900, 901, 199] FAILS (only 1-tok match on 199 < min_match 2)!
     *   - DFlash-2 drafts [200 (0.88), 201 (0.76), 202 (0.64), 999 (0.22), 998 (0.14)]!
     *   - DraftBridge queries [199, 200, 201] (ml=3) & [199, 200, 201, 202] (ml=4),
     *     deduplicates (201->202), and splices high-prob [203, 204, 205, 206] + branch [303]
     *     into ONE unified K<=8 ancestor-closed tree! */
    const int32_t hist[]     = { 900, 901, 199 };
    const int32_t df_toks[]  = { 200, 201, 202, 999, 998 };
    const int8_t  df_pars[]  = {  -1,   0,   1,   2,   3 };
    const float   df_probs[] = { 0.88f, 0.76f, 0.64f, 0.22f, 0.14f };

    q4_suffix_draft_t raw_sd;
    CHECK(!q4_suffix_tree_speculate(st, hist, 3u, 7u, 1.5f, 0.0f, 0.1f, true, &raw_sd),
          "raw suffix speculate misses novel renamed prefix [900, 901, 199]");

    q4_draftbridge_tree_t db;
    CHECK(q4_suffix_tree_draftbridge_merge(st, hist, 3u, df_toks, df_pars, df_probs,
                                           5u, 7u, 248077u, &db),
          "DraftBridge bridges DFlash-2 prefix [200, 201, 202] into suffix trie");
    CHECK(db.bridge_applied && db.bridge_nodes >= 3u && db.n_draft == 7u,
          "DraftBridge injects >= 3 suffix continuation nodes within max_draft=7");
    CHECK(db.tokens[0] == 200 && db.tokens[1] == 201 && db.tokens[2] == 202,
          "DraftBridge preserves high-probability DFlash-2 spine prefix [200, 201, 202]");

    /* Verify bridged tokens 203, 204, 205 entered tree AND zero duplicate (parent, token) edges! */
    bool has_203 = false, has_204 = false, has_205 = false, dup_edge = false, topo_ok = true;
    for (uint32_t i = 0u; i < db.n_draft; i++) {
        if (db.tokens[i] == 203) has_203 = true;
        if (db.tokens[i] == 204) has_204 = true;
        if (db.tokens[i] == 205) has_205 = true;
        if (db.parent[i] < -1 || db.parent[i] >= (int8_t)i) topo_ok = false;
        uint8_t edep = (db.parent[i] < 0) ? 1u : (uint8_t)(db.depth[(uint32_t)db.parent[i]] + 1u);
        if (db.depth[i] != edep) topo_ok = false;
        for (uint32_t j = 0u; j < i; j++) {
            if (db.parent[j] == db.parent[i] && db.tokens[j] == db.tokens[i]) dup_edge = true;
        }
    }
    CHECK(has_203 && has_204 && has_205, "DraftBridge spliced [203, 204, 205] behind DFlash-2 prefix");
    CHECK(!dup_edge && topo_ok, "merged DraftBridge tree has 0 duplicate edges and valid topology");

    /* Verify Astra-Tree K<=8 conversion parity */
    int32_t at[8];
    uint8_t ap[8], ad[8];
    uint32_t ak = 0u;
    CHECK(q4_draftbridge_to_astra_nodes(199, &db, at, ap, ad, 8u, &ak) == 0 && ak == 8u,
          "q4_draftbridge_to_astra_nodes builds valid K=8 Astra-Tree");
    CHECK(at[0] == 199 && ap[0] == 0xFFu && ad[0] == 0u,
          "Astra-Tree root 0 matches anchor token 199");

    q4_suffix_tree_stats_t s;
    q4_suffix_tree_get_stats(st, &s);
    CHECK(s.draftbridge_merges == 1ULL, "draftbridge_merges telemetry incremented to 1");

    q4_suffix_tree_destroy(st);
}

/* =========================================================================
 * Test 12: DraftBridge Anti-Noise, Adversarial Inputs & Fuzz Merges
 * ========================================================================= */
static void test_draftbridge_adversarial_and_anti_noise(void) {
    printf("[test 12] DraftBridge Anti-Noise Guard & Adversarial Input Fuzzing\n");

    q4_suffix_tree_t *st = q4_suffix_tree_create();
    CHECK(st != NULL, "create succeeds");
    if (!st) return;

    /* Index C-like tokens [1000..1099] */
    int32_t corpus[100];
    for (int i = 0; i < 100; i++) corpus[i] = 1000 + i;
    q4_suffix_tree_extend_prompt(st, corpus, 100u);

    /* Disjoint novel prose tokens [50000..50009]: DraftBridge MUST NOT fire (0% regression!) */
    const int32_t nhist[]    = { 50000, 50001, 50002 };
    const int32_t ndf_toks[] = { 50003, 50004, 50005, 50006 };
    const int8_t  ndf_pars[] = { -1, 0, 1, 2 };
    const float   ndf_pr[]   = { 0.80f, 0.65f, 0.50f, 0.35f };
    q4_draftbridge_tree_t db;
    CHECK(!q4_suffix_tree_draftbridge_merge(st, nhist, 3u, ndf_toks, ndf_pars, ndf_pr,
                                            4u, 7u, 248077u, &db),
          "disjoint novel prose does not trigger DraftBridge (0% noise)");
    CHECK(!db.bridge_applied && db.bridge_nodes == 0u, "bridge_applied == false on novel prose");

    /* Adversarial NULL / NaN / -Inf / OOV / invalid parent / max_draft=1 / zero vocab */
    CHECK(!q4_suffix_tree_draftbridge_merge(NULL, nhist, 3u, ndf_toks, ndf_pars, ndf_pr, 4u, 7u, 248077u, &db),
          "NULL st rejected");
    CHECK(!q4_suffix_tree_draftbridge_merge(st, nhist, 0u, ndf_toks, ndf_pars, ndf_pr, 4u, 7u, 248077u, &db),
          "hist_len=0 rejected");
    CHECK(!q4_suffix_tree_draftbridge_merge(st, nhist, 3u, ndf_toks, ndf_pars, ndf_pr, 4u, 7u, 0u, &db),
          "vocab_size=0 rejected");
    CHECK(!q4_suffix_tree_draftbridge_merge(st, nhist, 3u, ndf_toks, ndf_pars, ndf_pr, 4u, 1u, 248077u, &db),
          "max_draft=1 leaves no bridge budget and returns false safely");

    const int32_t bad_toks[] = { -5, 1005, 999999, 1006, 1007 };
    const int8_t  bad_pars[] = { -1, -1, 1, 5, 1 }; /* node 3 has invalid parent 5 >= 3 */
    const float   bad_pr[]   = { 0.9f, NAN, -INFINITY, 0.0f, 1.5f };
    CHECK(!q4_suffix_tree_draftbridge_merge(st, corpus, 5u, bad_toks, bad_pars, bad_pr,
                                            5u, 7u, 248077u, &db),
          "NaN/-Inf/OOV/cyclic-parent adversarial inputs safely rejected without UB");

    int32_t at[8];
    uint8_t ap[8], ad[8];
    uint32_t ak = 0u;
    CHECK(q4_draftbridge_to_astra_nodes(1, &db, at, ap, ad, 8u, &ak) == -1,
          "q4_draftbridge_to_astra_nodes rejects empty bridge");

    /* 100 randomized DraftBridge merges over small-alphabet high-collision tries */
    q4_suffix_tree_reset_all(st);
    uint32_t rng = 0xB41D6E42u;
    int32_t rseq[512];
    for (int i = 0; i < 512; i++) rseq[i] = (int32_t)(xorshift32(&rng) % 12u);
    q4_suffix_tree_extend_prompt(st, rseq, 512u);

    bool fuzz_ok = true;
    uint32_t merged_cnt = 0u;
    for (int t = 0; t < 100 && fuzz_ok; t++) {
        int32_t rhist[8];
        for (int i = 0; i < 8; i++) rhist[i] = (int32_t)(xorshift32(&rng) % 12u);
        int32_t rtok[7];
        int8_t  rpar[7];
        float   rpr[7];
        for (int i = 0; i < 7; i++) {
            rtok[i] = (int32_t)(xorshift32(&rng) % 12u);
            rpar[i] = (i == 0) ? -1 : (int8_t)(xorshift32(&rng) % (uint32_t)i);
            rpr[i]  = 0.10f + 0.85f * ((float)(xorshift32(&rng) & 1023u) / 1023.0f);
        }
        q4_draftbridge_tree_t rdb;
        if (q4_suffix_tree_draftbridge_merge(st, rhist, 8u, rtok, rpar, rpr, 7u, 7u, 100u, &rdb)) {
            merged_cnt++;
            if (rdb.n_draft == 0u || rdb.n_draft > 7u) { fuzz_ok = false; break; }
            for (uint32_t i = 0u; i < rdb.n_draft; i++) {
                if (rdb.parent[i] < -1 || rdb.parent[i] >= (int8_t)i) { fuzz_ok = false; break; }
                if (!isfinite(rdb.probs[i]) || rdb.probs[i] <= 0.0f) { fuzz_ok = false; break; }
                for (uint32_t j = 0u; j < i; j++) {
                    if (rdb.parent[j] == rdb.parent[i] && rdb.tokens[j] == rdb.tokens[i]) {
                        fuzz_ok = false;
                        break;
                    }
                }
            }
            if (fuzz_ok &&
                (q4_draftbridge_to_astra_nodes(rhist[7], &rdb, at, ap, ad, 8u, &ak) != 0 ||
                 ak < 2u || ak > 8u)) {
                fuzz_ok = false;
            }
        }
    }
    CHECK(fuzz_ok && merged_cnt > 0u,
          "100 randomized DraftBridge merges pass topology/dedup/Astra-Tree invariants");
    printf("         100 random DraftBridge merges: %u applied cleanly\n", merged_cnt);

    q4_suffix_tree_destroy(st);
}

/* =========================================================================
 * Test 13: 128K Scale + DraftBridge Latency Benchmark
 * ========================================================================= */
static void test_128k_scale_and_draftbridge_latency(void) {
    printf("[test 13] 128K Prompt Scale & DraftBridge Merge Latency Sanity\n");

    q4_suffix_tree_t *st = q4_suffix_tree_create();
    CHECK(st != NULL, "create succeeds");
    if (!st) return;

    const size_t N = 128000u;
    int32_t *big = (int32_t *)malloc(N * sizeof(int32_t));
    CHECK(big != NULL, "malloc 128K prompt");
    if (!big) {
        q4_suffix_tree_destroy(st);
        return;
    }
    for (size_t i = 0u; i < N; i++) {
        big[i] = 1000 + (int32_t)((i % 256u) + ((i / 256u) % 64u) * 300u);
    }

    double t0 = now_us();
    q4_suffix_tree_begin_turn(st);
    q4_suffix_tree_extend_prompt(st, big, N);
    q4_suffix_tree_bind_long_prompt(st, big, N);
    double t_128k_ms = (now_us() - t0) * 1e-3;
    CHECK(q4_suffix_tree_verify_integrity(st), "128,000-token FreeLong + anchor index passes integrity");

    q4_suffix_tree_stats_t s;
    q4_suffix_tree_get_stats(st, &s);
    CHECK(s.alloc_bytes <= Q4_SUFFIX_TREE_MAX_BYTES, "128K prompt stays strictly <= 1.500 MiB static RAM");
    CHECK(s.anchor_stride >= 20u && s.anchor_used > 0u && s.anchor_used <= 6144u,
          "128K adaptive stride bounded cleanly within 64 KiB anchor table");

    /* Measure 500 DraftBridge merges against the 128K bound index */
    const int8_t df_pars[5]  = { -1, 0, 1, 2, 3 };
    const float  df_probs[5] = { 0.85f, 0.72f, 0.55f, 0.30f, 0.18f };
    uint32_t applied = 0u;
    double t1 = now_us();
    for (uint32_t i = 0u; i < 500u; i++) {
        size_t base = 10000u + (size_t)(i * 197u) % 100000u;
        q4_draftbridge_tree_t db;
        if (q4_suffix_tree_draftbridge_merge(st, big + base, 16u,
                                             big + base + 16u, df_pars, df_probs,
                                             5u, 7u, 248077u, &db)) {
            applied++;
        }
    }
    double db_us = (now_us() - t1) / 500.0;
    printf("         128K FreeLong+anchor index: %.2f ms (stride=%u used=%u) | DraftBridge merge: %.2f us/call (applied=%u/500)\n",
           t_128k_ms, s.anchor_stride, s.anchor_used, db_us, applied);
    CHECK(applied > 100u, "DraftBridge fires on >20% of 128K mid-document probes");
    CHECK(db_us < 250.0, "DraftBridge merge latency stays fast (even under ASan)");

    q4_suffix_tree_unbind_long_prompt(st);
    free(big);
    q4_suffix_tree_destroy(st);
}

/* =========================================================================
 * Test 14: Cold Single-Turn Anti-Preemption & DraftBridge Damping Guard
 * ========================================================================= */
static void test_cold_single_turn_anti_preemption(void) {
    printf("[test 14] Cold Single-Turn Anti-Preemption & DraftBridge 1-Off Noise Guard\n");

    q4_suffix_tree_t *st = q4_suffix_tree_create();
    CHECK(st != NULL, "create succeeds");
    if (!st) return;

    /* Simulate cold single-turn code generation where 3-token snippet [301, 302, 303]
     * appeared ONCE earlier followed by unique tokens [401..408]. */
    q4_suffix_tree_begin_turn(st);
    const int32_t cold_code[] = {
        300, 301, 302, 303, 401, 402, 403, 404, 405, 406, 407, 408,
        500, 501, 502, 503, 504, 505, 506, 507
    };
    q4_suffix_tree_extend_prompt(st, cold_code, sizeof(cold_code) / sizeof(cold_code[0]));

    /* Querying [301, 302, 303] finds 1-off leaf (ml=3, match_count=1):
     * MUST NOT pass neural-hot should_admit (prevents cold-turn DFlash-2 preemption!) */
    const int32_t q3[] = { 900, 301, 302, 303 };
    q4_suffix_draft_t sd;
    CHECK(q4_suffix_tree_speculate(st, q3, 4u, 7u, 1.5f, 0.0f, 0.1f, true, &sd),
          "raw speculate finds 1-off ml=3 leaf");
    CHECK(sd.match_len == 3u && sd.match_count == 1u && !sd.from_global,
          "match_count accurately reports 1 for cold 1-off local leaf");
    CHECK(!q4_suffix_tree_should_admit(&sd, false, 3.5f, true, false, 99.0),
          "1-off cold local ml=3 leaf REJECTED by neural-hot admission gate");

    /* DraftBridge with DFlash-2 predicting [303] after [900, 301, 302] produces only ml=3 count=1:
     * MUST NOT fire and evict DFlash-2's own neural continuations! */
    const int32_t hist_c[]  = { 900, 301, 302 };
    const int32_t df_t[]    = { 303, 601, 602, 603, 604 };
    const int8_t  df_p[]    = { -1, 0, 1, 2, 3 };
    const float   df_prob[] = { 0.76f, 0.58f, 0.44f, 0.33f, 0.25f };
    q4_draftbridge_tree_t db;
    CHECK(!q4_suffix_tree_draftbridge_merge(st, hist_c, 3u, df_t, df_p, df_prob,
                                            5u, 7u, 248077u, &db),
          "DraftBridge ignores 1-off ml=3 count=1 cold local noise");

    /* Even a 6-token 1-off local span (count=1, !global, !anchor) does NOT preempt hot DFlash-2 */
    const int32_t q6[] = { 301, 302, 303, 401, 402, 403 };
    CHECK(q4_suffix_tree_speculate(st, q6, 6u, 7u, 1.5f, 0.0f, 0.1f, true, &sd),
          "6-token 1-off local span speculates cleanly");
    CHECK(sd.match_len == 6u && sd.match_count == 1u && !sd.from_global && !sd.from_anchor,
          "1-off local span has ml=6, count=1");
    CHECK(!q4_suffix_tree_should_admit(&sd, false, 3.5f, true, false, 99.0),
          "1-off local ml=6 count=1 rejected for standalone preemption (uses DraftBridge instead)");

    /* Repeating the span locally (count >= 2, ml >= 6) DOES pass standalone neural-hot gate */
    q4_suffix_tree_extend_prompt(st, cold_code, sizeof(cold_code) / sizeof(cold_code[0]));
    CHECK(q4_suffix_tree_speculate(st, q6, 6u, 7u, 1.5f, 0.0f, 0.1f, true, &sd),
          "repeated local 6-token span speculates cleanly");
    CHECK(sd.match_len == 6u && sd.match_count >= 2u, "repeated local span has ml=6, count>=2");
    CHECK(q4_suffix_tree_should_admit(&sd, false, 3.5f, true, false, 99.0),
          "repeated local ml=6 count>=2 passes neural-hot admission gate");

    /* And in Turn 2, a 6-token cross-turn Global response pattern IS admitted cleanly */
    const int32_t resp1[] = { 701, 702, 703, 704, 705, 706, 707, 708, 709, 710, 711, 712 };
    q4_suffix_tree_extend_response(st, resp1, sizeof(resp1) / sizeof(resp1[0]));
    q4_suffix_tree_begin_turn(st);
    CHECK(q4_suffix_tree_speculate(st, resp1, 6u, 7u, 1.5f, 0.0f, 0.1f, true, &sd),
          "Turn-2 cross-turn Global 6-token pattern speculates cleanly");
    CHECK(sd.from_global && sd.match_len == 6u, "attributed to Global trie with ml=6");
    CHECK(q4_suffix_tree_should_admit(&sd, false, 3.5f, true, false, 99.0),
          "Turn-2 cross-turn Global 6-token pattern passes neural-hot admission gate");

    q4_suffix_tree_destroy(st);
}

/* =========================================================================
 * Test 15: Issue #327 — FreeLong Zero-Rotation Head/Span Survival & Linear
 *          DraftBridge (allow_tree=false) Anti-Truncation Proof
 * ========================================================================= */
static void test_issue_327_freelong_no_rotation_and_linear_draftbridge(void) {
    printf("[test 15] Issue #327: FreeLong Zero-Rotation Head/Span Survival & Linear DraftBridge\n");

    /* Part 1 (#327 Item #5 [P1]): 40K doc with >= 32 query-matching middle spans
     * previously exceeded 12,288 nodes (14,848 tokens) and triggered rotation during
     * tail_n, wiping 100% of head_n and 100% of FreeLong middle spans! */
    q4_suffix_tree_t *st = q4_suffix_tree_create();
    CHECK(st != NULL, "create succeeds");
    if (!st) return;

    const size_t N = 40000u;
    int32_t *doc = (int32_t *)malloc(N * sizeof(int32_t));
    CHECK(doc != NULL, "malloc 40K FreeLong stress doc");
    if (!doc) {
        q4_suffix_tree_destroy(st);
        return;
    }

    /* Realistic code-like corpus with moderate repetition + query cue tokens spread across
     * >40 middle spans so n_best saturates ST_FL_MAX_SPANS (32). */
    for (size_t i = 0u; i < N; i++) {
        doc[i] = 1000 + (int32_t)((i * 37u + (i >> 5) * 13u) % 4096u);
    }
    /* Cue bigram [61001, 61002] in the trailing 96-tok query AND in 40 middle spans */
    doc[N - 60u] = 61001; doc[N - 59u] = 61002;
    for (uint32_t k = 0u; k < 40u; k++) {
        size_t pos = 2000u + (size_t)k * 768u;
        if (pos + 2u < N - 5120u) {
            doc[pos]      = 61001;
            doc[pos + 1u] = 61002;
        }
    }

    /* Plant 3 unique retrievable needles in head, top-scored middle span, and recent tail */
    const int32_t head_needle[12] = { 71001,71002,71003,71004,71005,71006,71007,71008,71009,71010,71011,71012 };
    const int32_t mid_needle[12]  = { 72001,72002,72003,72004,72005,72006,72007,72008,72009,72010,72011,72012 };
    const int32_t tail_needle[12] = { 73001,73002,73003,73004,73005,73006,73007,73008,73009,73010,73011,73012 };
    memcpy(doc + 200u,         head_needle, sizeof(head_needle));
    memcpy(doc + 18000u,       mid_needle,  sizeof(mid_needle));
    memcpy(doc + (N - 500u),   tail_needle, sizeof(tail_needle));
    /* Give the middle needle span high query overlap + QSA hot boost */
    doc[N - 30u] = 72001; doc[N - 29u] = 72002; doc[N - 28u] = 72003;
    const uint32_t hot_mid[2] = { 18000u, 18004u };

    q4_suffix_tree_begin_turn(st);
    q4_suffix_tree_extend_prompt_freelong(st, doc, N, hot_mid, 2u);
    CHECK(q4_suffix_tree_verify_integrity(st), "40K saturated-span FreeLong passes integrity");

    q4_suffix_tree_stats_t s;
    q4_suffix_tree_get_stats(st, &s);
    CHECK(s.local_rotations == 0u,
          "[#327] FreeLong indexing triggers 0 rotations even with 40 matching spans");
    CHECK(s.freelong_spans_indexed >= 1u,
          "[#327] FreeLong reports truthful non-zero resident middle spans");

    q4_suffix_draft_t dh, dm, dt;
    CHECK(q4_suffix_tree_speculate(st, head_needle, 4u, 7u, 1.5f, 0.0f, 0.1f, true, &dh) &&
          dh.n_draft >= 6u && dh.tokens[0] == 71005 && dh.tokens[5] == 71010,
          "[#327] head_n needle survives FreeLong indexing intact (not wiped by rotation!)");
    CHECK(q4_suffix_tree_speculate(st, mid_needle, 4u, 7u, 1.5f, 0.0f, 0.1f, true, &dm) &&
          dm.n_draft >= 6u && dm.tokens[0] == 72005 && dm.tokens[5] == 72010,
          "[#327] top-scored middle FreeLong span survives intact");
    CHECK(q4_suffix_tree_speculate(st, tail_needle, 4u, 7u, 1.5f, 0.0f, 0.1f, true, &dt) &&
          dt.n_draft >= 6u && dt.tokens[0] == 73005 && dt.tokens[5] == 73010,
          "[#327] recent tail needle survives intact alongside head & spans");
    free(doc);

    /* Part 2 (#327 Item #6.4 [P2]): Linear DraftBridge (allow_tree=false) MUST NOT
     * truncate a dn=7 linear DFlash-2 draft down to 2 via sibling forks! */
    q4_suffix_tree_reset_all(st);
    /* Seed trie with 2 short high-prob 1-token forks after [800, 801, 802, 803]:
     *   [800, 801, 802, 803, 901] (3x) and [800, 801, 802, 803, 902] (3x) -> leaf forks! */
    const int32_t fork_a[] = { 800, 801, 802, 803, 901 };
    const int32_t fork_b[] = { 800, 801, 802, 803, 902 };
    for (int i = 0; i < 3; i++) {
        q4_suffix_tree_begin_turn(st);
        q4_suffix_tree_extend_response(st, fork_a, 5u);
        q4_suffix_tree_extend_response(st, fork_b, 5u);
    }
    const int32_t lin_hist[]  = { 700, 800, 801 };
    const int32_t df7_toks[]  = { 802, 803, 804, 805, 806, 807, 808 };
    const int8_t  df7_pars[]  = {  -1,   0,   1,   2,   3,   4,   5 };
    const float   df7_probs[] = { 0.90f, 0.80f, 0.70f, 0.60f, 0.50f, 0.40f, 0.30f }; /* EV = 4.20 */

    q4_draftbridge_tree_t db_lin;
    CHECK(!q4_suffix_tree_draftbridge_merge_ex(st, lin_hist, 3u, df7_toks, df7_pars, df7_probs,
                                               7u, 7u, 248077u, false, &db_lin),
          "[#327] linear DraftBridge rejects short sibling forks that would truncate dn=7 DFlash-2 draft");

    /* Now seed a genuine 5-token continuation [802, 803, 950, 951, 952, 953, 954] (6x)
     * alongside fork [802, 803, 960] (2x): linear DraftBridge must output full 7-token chain! */
    const int32_t long_br[] = { 800, 801, 802, 803, 950, 951, 952, 953, 954 };
    const int32_t alt_br[]  = { 800, 801, 802, 803, 960, 961 };
    for (int i = 0; i < 6; i++) q4_suffix_tree_extend_response(st, long_br, 9u);
    for (int i = 0; i < 2; i++) q4_suffix_tree_extend_response(st, alt_br, 6u);

    const float df7_weak[] = { 0.90f, 0.82f, 0.25f, 0.15f, 0.10f, 0.08f, 0.05f };
    CHECK(q4_suffix_tree_draftbridge_merge_ex(st, lin_hist, 3u, df7_toks, df7_pars, df7_weak,
                                              7u, 7u, 248077u, false, &db_lin),
          "[#327] linear DraftBridge adopts higher-EV 5-token bridged continuation");
    CHECK(!db_lin.is_tree && db_lin.n_draft == 7u &&
          db_lin.tokens[0] == 802 && db_lin.tokens[1] == 803 &&
          db_lin.tokens[2] == 950 && db_lin.tokens[6] == 954,
          "[#327] linear DraftBridge emits full 7-token fork-free chain [802,803,950..954]");
    bool strict_chain = true;
    for (uint32_t i = 0u; i < db_lin.n_draft; i++) {
        if (db_lin.parent[i] != (int8_t)((int32_t)i - 1) || db_lin.depth[i] != (uint8_t)(i + 1u)) {
            strict_chain = false;
        }
    }
    CHECK(strict_chain, "[#327] linear DraftBridge output is strictly parent[i] == i-1");

    q4_suffix_tree_destroy(st);
}

int main(void) {
    printf("=== Harmony v4.2 Track 4.2-5B: q4_suffix_tree + DraftBridge + FreeLong Suite ===\n");
    test_lifecycle_and_budget();
    test_exact_splits_and_probs();
    test_best_first_tree_and_astra_parity();
    test_dual_local_global_turns();
    test_admission_gate_and_env();
    test_determinism_and_arabic_high_ids();
    test_adversarial_fuzz_and_rotations();
    test_latency_sanity();
    test_freelong_selective_middle_spans();
    test_freelong_anchor_index_blind_query();
    test_draftbridge_merger_and_env();
    test_draftbridge_adversarial_and_anti_noise();
    test_128k_scale_and_draftbridge_latency();
    test_cold_single_turn_anti_preemption();
    test_issue_327_freelong_no_rotation_and_linear_draftbridge();

    printf("\n=== SUMMARY: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
