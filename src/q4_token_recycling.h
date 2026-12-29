/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_token_recycling.h - Clean-Room Static 512 KiB L2-Resident Target-Logit
 *                        Adjacency Matrix (Token Recycling, arXiv:2408.08696)
 *                        for Zero-Weight Lossless Speculative Decoding
 *
 * Design invariants (100% clean-room ISO C11, +0 B model weights, 0.000% TVD):
 *   - Fixed 16,384-slot x 32 B open-addressed 4-way set-associative table
 *     (exact 512 KiB adjacency arena, L2-resident on Oryon v3, 0 B VRAM/DMA-BUF,
 *     zero dynamic allocations or rehashing during decode).
 *   - Captures top-6 target-predicted next tokens at EVERY verified AND rejected
 *     target lm_head position (plus zero-cost prompt bigram seeding during prefill).
 *   - Two lossless injection paths (100% target-verified, 0 Sacred Quran drift):
 *       1. k=0 Neural-Bypass Rescue: <10 us CPU BFS draft tree (K<=16, TreeWY/
 *          Astra-Tree compatible) when DFlash-2 is bypassed on low-AL spans
 *          (Arabic / Sacred Quran / unfamiliar prose) at 0 ms neural draft cost.
 *       2. DraftBridge Fork Re-Anchoring: Supplies live, request-local target
 *          transition priors at forked branch nodes (zero-download alternative
 *          to offline 155 MiB n-gram count tables).
 */
#ifndef Q4_TOKEN_RECYCLING_H
#define Q4_TOKEN_RECYCLING_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#define Q4_TREC_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
extern "C" {
#else
#define Q4_TREC_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

/* =========================================================================
 * 1. Compile-Time Geometry & Hard Footprint Bounds
 * ========================================================================= */

#define Q4_TREC_TABLE_CAP            16384u /* Power of 2: 16,384 x 32 B = exact 512 KiB */
#define Q4_TREC_TABLE_MASK           (Q4_TREC_TABLE_CAP - 1u)
#define Q4_TREC_ASSOC_WAYS           4u     /* 4-way bounded probe window (2 cachelines) */
#define Q4_TREC_TOP_K                6u     /* Top-6 target-predicted next tokens per key */
#define Q4_TREC_TABLE_BYTES          (Q4_TREC_TABLE_CAP * 32u) /* 524,288 B == 512 KiB */
#define Q4_TREC_MAX_DRAFT            15u    /* Max drafted nodes (K = 1 + 15 <= 16 TreeWY) */
#define Q4_TREC_MAX_NODES            16u    /* Anchor + Q4_TREC_MAX_DRAFT */
#define Q4_TREC_MAX_DEPTH            8u     /* Max BFS tree depth */
#define Q4_TREC_MAX_BRANCH           4u     /* Max children expanded per node in BFS */
#define Q4_TREC_EMPTY_TOK            (-1)
#define Q4_TREC_NO_PARENT            0xFFu
#define Q4_TREC_K0_SCORE_GATE_RAM    0.45f  /* Min expected accepted tokens in 16 GB k=0 */
#define Q4_TREC_K0_SCORE_GATE_SPILL  1.10f  /* Stricter gate under 8 GB UFS spill */

/* =========================================================================
 * 2. ABI-Fixed Structures (Zero Dynamic Allocations on Hot Path)
 * ========================================================================= */

typedef struct q4_trec_slot {
    int32_t  key_tok;                 /* @0  Predecessor token ID (-1 = empty) */
    uint32_t stamp;                   /* @4  Monotonic recency stamp for 4-way LRU */
    int32_t  next_tok[Q4_TREC_TOP_K]; /* @8  Top-6 target next tokens (-1 = empty) */
} q4_trec_slot_t;

Q4_TREC_STATIC_ASSERT(sizeof(q4_trec_slot_t) == 32u,
                      "q4_trec_slot_t must be exact 32 bytes (16,384 slots == 512 KiB)");

typedef struct q4_trec_stats {
    size_t   table_bytes;        /* Exact adjacency table bytes (524,288 B) */
    size_t   total_bytes;        /* Total struct bytes */
    uint32_t occupied_slots;     /* Currently populated keys in [0..16384] */
    uint64_t prompt_transitions; /* Bigrams seeded from prompt prefill */
    uint64_t verify_updates;     /* Node rows harvested from target verify passes */
    uint64_t rejected_updates;   /* Harvested rows explicitly from rejected draft nodes */
    uint64_t evictions;          /* 4-way set-associative LRU replacements */
    uint64_t lookups;            /* Total adjacency table probes */
    uint64_t lookup_hits;        /* Probes returning >= 1 recycled candidate */
    uint64_t draft_calls;        /* BFS k=0 draft calls */
    uint64_t draft_hits;         /* BFS calls producing >= 1 draft token */
    uint64_t fork_reanchors;     /* DraftBridge fork re-anchor calls with >= 1 edit */
    uint64_t fork_nodes_added;   /* Recycled nodes injected/rescored at forks */
} q4_trec_stats_t;

typedef struct q4_token_recycling {
    q4_trec_slot_t slots[Q4_TREC_TABLE_CAP]; /* Exact 524,288 B (512 KiB L2-resident!) */
    uint32_t       clock_stamp;
    uint32_t       occupied_slots;
    uint64_t       prompt_transitions;
    uint64_t       verify_updates;
    uint64_t       rejected_updates;
    uint64_t       evictions;
    uint64_t       lookups;
    uint64_t       lookup_hits;
    uint64_t       draft_calls;
    uint64_t       draft_hits;
    uint64_t       fork_reanchors;
    uint64_t       fork_nodes_added;
} q4_token_recycling_t;

/* Draft output compatible with q4_suffix_draft_t / DraftBridge / TreeWY / Astra-Tree */
typedef struct q4_trec_draft {
    int32_t  tokens[Q4_TREC_MAX_DRAFT]; /* Drafted token IDs (excluding anchor) */
    int8_t   parent[Q4_TREC_MAX_DRAFT]; /* -1 = child of anchor, else 0..i-1 */
    uint8_t  depth[Q4_TREC_MAX_DRAFT];  /* 1-based depth below anchor */
    float    probs[Q4_TREC_MAX_DRAFT];  /* Monotonic empirical reach probability in (0, 1] */
    uint32_t n_draft;                   /* Active drafted nodes in [0..15] */
    uint32_t max_depth_reached;         /* Max depth in [0..8] */
    float    score;                     /* sum(probs[0..n_draft-1]) = expected accepted */
    bool     is_tree;                   /* true iff >= 1 fork exists */
} q4_trec_draft_t;

/* Fork re-anchoring output (ancestor-closed DraftBridge-compatible merged tree) */
typedef struct q4_trec_reanchor_out {
    int32_t  tokens[Q4_TREC_MAX_DRAFT];
    int8_t   parent[Q4_TREC_MAX_DRAFT]; /* -1 = child of anchor, else 0..i-1 */
    uint8_t  depth[Q4_TREC_MAX_DRAFT];  /* 1-based depth */
    float    probs[Q4_TREC_MAX_DRAFT];  /* Updated reach probabilities */
    uint32_t n_draft;                   /* Merged draft count in [0..15] */
    uint32_t nodes_boosted;             /* Existing fork children confirmed by target adj */
    uint32_t nodes_injected;            /* New recycled nodes added/replacing weak tails */
    float    score;                     /* sum(probs[0..n_draft-1]) */
    bool     applied;                   /* true iff >= 1 boost or injection occurred */
    bool     is_tree;
} q4_trec_reanchor_out_t;

/* =========================================================================
 * 3. Cold-Path Environment Toggle (Call Once Per Session/Turn Only)
 * ========================================================================= */

bool q4_token_recycling_parse_env_val(const char *val);
bool q4_token_recycling_env_enabled(void);

/* =========================================================================
 * 4. Lifecycle & Static Footprint Introspection
 * ========================================================================= */

q4_token_recycling_t *q4_token_recycling_create(void);
void                  q4_token_recycling_destroy(q4_token_recycling_t *tr);

/* In-place init/reset for caller-owned static/arena storage (0 heap allocations) */
void   q4_token_recycling_init(q4_token_recycling_t *tr);
void   q4_token_recycling_reset(q4_token_recycling_t *tr);
void   q4_token_recycling_begin_turn(q4_token_recycling_t *tr);

size_t q4_token_recycling_table_bytes(void);
size_t q4_token_recycling_total_bytes(void);
void   q4_token_recycling_get_stats(const q4_token_recycling_t *tr, q4_trec_stats_t *out);
bool   q4_token_recycling_verify_integrity(const q4_token_recycling_t *tr);

/* =========================================================================
 * 5. Prefill Seeding & Verify-Pass Target Logit Harvesting
 * ========================================================================= */

/* Seed consecutive prompt bigrams (tokens[i] -> tokens[i+1]) during prefill. */
uint32_t q4_token_recycling_seed_prompt(q4_token_recycling_t *tr,
                                        const int32_t *tokens,
                                        size_t n_tokens,
                                        uint32_t vocab_size);

/* Update adjacency row for one predecessor key using target top-k predicted tokens
 * (ordered best-first). Deduplicates and retains prior tail entries when n_topk < 6. */
bool     q4_token_recycling_update_topk(q4_token_recycling_t *tr,
                                        int32_t prev_tok,
                                        const int32_t *topk_next,
                                        uint32_t n_topk,
                                        uint32_t vocab_size,
                                        bool is_rejected_branch);

/* Harvest target top-k predictions across ALL K verified nodes (both accepted AND
 * rejected branches!) in a single O(K) pass after target verification.
 *   - node_tokens[0..k_nodes-1]: input token ID at each verified tree/chain node
 *   - target_topk[i * topk_stride + r]: rank-r target predicted next token for node i
 *   - accepted_mask: optional bitmask (bit i == 1 if node i was on accepted path;
 *                    0 = unknown/all counted as verified) */
uint32_t q4_token_recycling_observe_verify(q4_token_recycling_t *tr,
                                           const int32_t *node_tokens,
                                           const int32_t *target_topk,
                                           uint32_t k_nodes,
                                           uint32_t topk_k,
                                           uint32_t topk_stride,
                                           uint32_t accepted_mask,
                                           uint32_t vocab_size);

/* Convenience helper: extract exact top-6 tokens from a single raw target logit row
 * and update adj[prev_tok] (zero heap allocations). */
bool     q4_token_recycling_observe_logits_row(q4_token_recycling_t *tr,
                                               int32_t prev_tok,
                                               const float *logits,
                                               uint32_t vocab_size,
                                               bool is_rejected_branch);

/* Read up to 6 recycled next-token candidates for `key_tok` (returns count in [0..6]). */
uint32_t q4_token_recycling_lookup(q4_token_recycling_t *tr,
                                   int32_t key_tok,
                                   int32_t out_next[Q4_TREC_TOP_K]);

/* =========================================================================
 * 6. k=0 Neural-Bypass BFS Drafter & DraftBridge Fork Re-Anchoring
 * ========================================================================= */

/* Build an ancestor-closed BFS draft tree rooted at `anchor_tok` in < 10 us CPU.
 * Produces up to `max_draft` (<= 15) nodes with depth <= `max_depth` (<= 8) and
 * branching <= `max_branch` (<= 4). Returns true iff out->n_draft > 0. */
bool q4_token_recycling_draft_tree(q4_token_recycling_t *tr,
                                   int32_t anchor_tok,
                                   uint32_t max_draft,
                                   uint32_t max_depth,
                                   uint32_t max_branch,
                                   uint32_t vocab_size,
                                   q4_trec_draft_t *out);

/* Zero-regression admission gate for k=0 Arabic/Quran/prose neural bypass. */
bool q4_token_recycling_should_admit_k0(const q4_trec_draft_t *draft,
                                        bool is_k0_bypass,
                                        bool ufs_spill,
                                        double cache_hit_pct);

/* Convert drafted tree into 0-based anchor-rooted Astra-Tree / TreeWY topology:
 * out_tokens[0] = anchor_tok, out_parent[0] = 0xFF, out_depth[0] = 0.
 * Returns 0 on success, -1 on invalid arguments. */
int  q4_token_recycling_to_astra_nodes(int32_t anchor_tok,
                                       const q4_trec_draft_t *draft,
                                       int32_t *out_tokens,
                                       uint8_t *out_parent,
                                       uint8_t *out_depth,
                                       uint32_t max_nodes,
                                       uint32_t *out_k);

/* DraftBridge Fork Re-Anchoring:
 * Given a neural draft tree (`df_tokens[0..df_n-1]`, `df_parent`, `df_probs`),
 * identifies forked nodes (non-primary children or children of multi-child parents)
 * and re-anchors their subtrees using live target-logit adjacency transitions:
 *   1. Boosts existing children under forked parents that appear in adj[parent]
 *      (multiplicative target-agreement weight capped <= 0.99f).
 *   2. Injects high-rank recycled continuations under forked nodes into unused
 *      budget (up to `max_draft`) or displacing weak non-fork tail leaves below
 *      `min_displace_prob`.
 * Guarantees valid ancestor-closed topology with zero duplicate siblings and
 * 0.000% accuracy loss when verified by target. Returns true iff >= 1 edit applied. */
bool q4_token_recycling_reanchor_forks(q4_token_recycling_t *tr,
                                       int32_t anchor_tok,
                                       const int32_t *df_tokens,
                                       const int8_t *df_parent,
                                       const float *df_probs,
                                       uint32_t df_n,
                                       uint32_t max_draft,
                                       uint32_t vocab_size,
                                       float min_displace_prob,
                                       q4_trec_reanchor_out_t *out);

#ifdef __cplusplus
}
#endif

#endif /* Q4_TOKEN_RECYCLING_H */
