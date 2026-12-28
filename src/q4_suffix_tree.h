/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_suffix_tree.h - Clean-Room Zero-VRAM C11 SuffixDecoding Compressed Trie
 *                    & Best-First Tree Drafter (Apache-2.0)
 *
 * Implements dual Local (current prompt + turn) and Global (cross-turn session
 * response) path-compressed suffix tries in a strict <= 1.50 MiB static arena
 * with zero per-token heap allocations, zero VRAM/DMA-BUF usage, and zero DSP
 * edits. Emits ancestor-closed K<=8..16 probability-scored draft trees wired
 * directly into Harmony's existing Astra-Tree + TreeWY GDN lossless verifier.
 */
#ifndef Q4_SUFFIX_TREE_H
#define Q4_SUFFIX_TREE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_SUFFIX_TREE_MAX_DEPTH       32u
#define Q4_SUFFIX_TREE_MAX_DRAFT       16u
#define Q4_SUFFIX_TREE_MAX_BYTES       (1536u * 1024u) /* Hard 1.50 MiB static RAM cap */
#define Q4_SUFFIX_TREE_DEFAULT_FACTOR  1.5f
#define Q4_SUFFIX_TREE_DEFAULT_OFFSET  0.0f
#define Q4_SUFFIX_TREE_DEFAULT_MIN_P   0.10f
#define Q4_SUFFIX_TREE_K0_SCORE_GATE   1.25f
#define Q4_SUFFIX_TREE_HI_SCORE_FLOOR  3.20f
#define Q4_SUFFIX_TREE_HI_AL_MULT      0.85f

typedef struct q4_suffix_tree q4_suffix_tree_t;

typedef struct q4_suffix_draft {
    int32_t  tokens[Q4_SUFFIX_TREE_MAX_DRAFT];
    int8_t   parent[Q4_SUFFIX_TREE_MAX_DRAFT]; /* -1 = child of anchor root, else 0..i-1 */
    uint8_t  depth[Q4_SUFFIX_TREE_MAX_DRAFT];  /* 1-based depth below anchor */
    float    probs[Q4_SUFFIX_TREE_MAX_DRAFT];  /* empirical reach probability in (0, 1] */
    uint32_t n_draft;                          /* number of draft nodes in [0..16] */
    uint32_t match_len;                        /* matched context suffix length */
    float    score;                            /* sum(probs[0..n_draft-1]) = expected accepted */
    bool     from_global;                      /* true iff Global cross-turn trie won */
    bool     is_tree;                          /* true iff topology contains >= 1 fork */
} q4_suffix_draft_t;

typedef struct q4_suffix_tree_stats {
    size_t   alloc_bytes;
    uint32_t local_nodes;
    uint32_t local_max_nodes;
    uint32_t local_tokens;
    uint32_t local_rotations;
    uint32_t global_nodes;
    uint32_t global_max_nodes;
    uint32_t global_tokens;
    uint32_t global_rotations;
    uint32_t turn_count;
    uint64_t local_wins;
    uint64_t global_wins;
} q4_suffix_tree_stats_t;

/* Parse Q4_SUFFIX_TREE env value (default enabled; 0/off/false/no disables).
 * Call once per turn (never inside hot decode loops). */
bool q4_suffix_tree_parse_env_val(const char *val);
bool q4_suffix_tree_env_enabled(void);

/* Lifecycle: single upfront allocation <= 1.50 MiB; zero malloc during decode. */
q4_suffix_tree_t *q4_suffix_tree_create(void);
void              q4_suffix_tree_destroy(q4_suffix_tree_t *st);

/* Turn & session management:
 *   - begin_turn: clears Local trie, keeps Global cross-turn response trie.
 *   - reset_all:  clears both Local and Global tries (e.g. KV/session reset). */
void q4_suffix_tree_begin_turn(q4_suffix_tree_t *st);
void q4_suffix_tree_reset_all(q4_suffix_tree_t *st);

/* Indexing:
 *   - extend_prompt:   indexes prompt tokens into Local trie only.
 *   - extend_response: indexes generated tokens into BOTH Local and Global tries. */
void q4_suffix_tree_extend_prompt(q4_suffix_tree_t *st,
                                  const int32_t *tokens,
                                  size_t n_tokens);
void q4_suffix_tree_extend_response_one(q4_suffix_tree_t *st, int32_t token);
void q4_suffix_tree_extend_response(q4_suffix_tree_t *st,
                                    const int32_t *tokens,
                                    size_t n_tokens);

/* Speculate next draft path or ancestor-closed K<=max_draft tree from ctx tail.
 * Picks higher expected-token score between Local and Global tries.
 * Returns true iff out->n_draft > 0. */
bool q4_suffix_tree_speculate(q4_suffix_tree_t *st,
                              const int32_t *ctx,
                              size_t ctx_len,
                              uint32_t max_draft,
                              float factor,
                              float offset,
                              float min_prob,
                              bool use_tree,
                              q4_suffix_draft_t *out);

/* Adaptive zero-regression admission gate:
 *   - k=0 bypass: admit iff score >= 1.25 (rescues repetitive spans at 0 ms draft).
 *   - neural-hot: admit iff score >= max(3.20, 0.85 * al_ewma).
 *   - 8 GB UFS spill (< 85% cache hit): additionally requires match_len >= 4 or score >= 3.5. */
bool q4_suffix_tree_should_admit(const q4_suffix_draft_t *draft,
                                 bool is_k0_bypass,
                                 float al_ewma,
                                 bool has_al_ewma,
                                 bool ufs_spill,
                                 double cache_hit_pct);

/* Convert draft to 1-based anchor-rooted Astra-Tree topology arrays
 * (out_tokens[0]=anchor_tok, out_parent[0]=0xFF, out_depth[0]=0).
 * Returns 0 on success, -1 on invalid arguments. */
int q4_suffix_tree_to_astra_nodes(int32_t anchor_tok,
                                  const q4_suffix_draft_t *draft,
                                  int32_t *out_tokens,
                                  uint8_t *out_parent,
                                  uint8_t *out_depth,
                                  uint32_t max_nodes,
                                  uint32_t *out_k);

/* Introspection & integrity audit (used by unit/fuzz tests). */
size_t q4_suffix_tree_bytes(const q4_suffix_tree_t *st);
void   q4_suffix_tree_get_stats(const q4_suffix_tree_t *st, q4_suffix_tree_stats_t *out);
bool   q4_suffix_tree_verify_integrity(const q4_suffix_tree_t *st);

#ifdef __cplusplus
}
#endif

#endif /* Q4_SUFFIX_TREE_H */
