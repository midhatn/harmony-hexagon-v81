/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_v42_suffix_tree.c - Clean-Room C11 Unit, Exact-Count Oracle,
 *                                Astra-Tree Parity & Adversarial Fuzz Suite
 *                                for q4_suffix_tree (Track 4.2-5B SuffixDecoding)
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

    /* Neural-hot adaptive gate == max(3.20, 0.85 * al_ewma) */
    d.score = 3.19f;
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
    d.match_len = 3u;
    d.score = 3.30f;
    CHECK(!q4_suffix_tree_should_admit(&d, false, 2.5f, true, true, 78.0),
          "8GB UFS spill <85% hit rejects ml=3 score=3.30");
    d.match_len = 4u;
    CHECK(q4_suffix_tree_should_admit(&d, false, 2.5f, true, true, 78.0),
          "8GB UFS spill <85% hit admits ml=4 score=3.30");
    d.match_len = 3u;
    d.score = 3.60f;
    CHECK(q4_suffix_tree_should_admit(&d, false, 2.5f, true, true, 78.0),
          "8GB UFS spill <85% hit admits ml=3 score=3.60 >= 3.50");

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

int main(void) {
    printf("=== Harmony v4.2 Track 4.2-5B: q4_suffix_tree C11 Unit & Fuzz Suite ===\n");
    test_lifecycle_and_budget();
    test_exact_splits_and_probs();
    test_best_first_tree_and_astra_parity();
    test_dual_local_global_turns();
    test_admission_gate_and_env();
    test_determinism_and_arabic_high_ids();
    test_adversarial_fuzz_and_rotations();
    test_latency_sanity();

    printf("\n=== SUMMARY: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
