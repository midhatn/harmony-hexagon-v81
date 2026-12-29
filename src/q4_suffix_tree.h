/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_suffix_tree.h - Clean-Room Zero-VRAM C11 SuffixDecoding Compressed Trie,
 *                    DraftBridge (arXiv:2612.23924) Neural-Suffix K<=8 Merger,
 *                    & FreeLong (arXiv:2612.03576) 128K Selective Span Indexer
 *
 * Implements dual Local (current prompt + turn) and Global (cross-turn session
 * response) path-compressed suffix tries plus a 64 KiB adaptive-stride 128K
 * long-prompt anchor index in a strict <= 1.50 MiB static arena (~1.454 MiB)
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
    uint32_t match_count;                      /* historical count at matched trie node (1 for anchor) */
    float    score;                            /* sum(probs[0..n_draft-1]) = expected accepted */
    bool     from_global;                      /* true iff Global cross-turn trie won */
    bool     from_anchor;                      /* true iff FreeLong 128K anchor index won */
    bool     is_tree;                          /* true iff topology contains >= 1 fork */
} q4_suffix_draft_t;

typedef struct q4_draftbridge_tree {
    int32_t  tokens[Q4_SUFFIX_TREE_MAX_DRAFT];
    int8_t   parent[Q4_SUFFIX_TREE_MAX_DRAFT]; /* -1 = child of anchor root, else 0..i-1 */
    uint8_t  depth[Q4_SUFFIX_TREE_MAX_DRAFT];  /* 1-based depth below anchor */
    float    probs[Q4_SUFFIX_TREE_MAX_DRAFT];  /* unified reach probability in (0, 1] */
    uint32_t n_draft;                          /* merged draft node count in [0..16] */
    float    score;                            /* sum(probs[0..n_draft-1]) */
    bool     is_tree;                          /* true iff merged topology has >= 1 fork */
    bool     bridge_applied;                   /* true iff >= 1 suffix/anchor node entered merged tree */
    uint32_t bridge_nodes;                     /* count of non-DFlash2 nodes contributed by bridge */
} q4_draftbridge_tree_t;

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
    uint64_t anchor_wins;
    uint64_t draftbridge_merges;
    uint32_t freelong_spans_indexed;
    uint32_t anchor_stride;
    uint32_t anchor_used;
} q4_suffix_tree_stats_t;

/* Parse Q4_SUFFIX_TREE / Q4_DRAFTBRIDGE env values (default enabled; 0/off/false/no disables).
 * Call once per turn (never inside hot decode loops). */
bool q4_suffix_tree_parse_env_val(const char *val);
bool q4_suffix_tree_env_enabled(void);
bool q4_draftbridge_env_enabled(void);

/* Lifecycle: single upfront allocation <= 1.50 MiB; zero malloc during decode. */
q4_suffix_tree_t *q4_suffix_tree_create(void);
void              q4_suffix_tree_destroy(q4_suffix_tree_t *st);

/* Turn & session management:
 *   - begin_turn: clears Local trie & FreeLong prompt binding, keeps Global cross-turn trie.
 *   - reset_all:  clears Local, Global, and FreeLong prompt binding. */
void q4_suffix_tree_begin_turn(q4_suffix_tree_t *st);
void q4_suffix_tree_reset_all(q4_suffix_tree_t *st);

/* Prompt & response indexing:
 *   - extend_prompt:          indexes prompt into Local trie using FreeLong selective
 *                             middle-document span selection when n_tokens > 15,360.
 *   - extend_prompt_freelong: same, with optional QSA/HorizonKV hot token positions
 *                             boosted into the selected middle-document spans.
 *   - bind_long_prompt:       builds the 64 KiB adaptive-stride 3-gram anchor index over
 *                             a caller-owned long prompt buffer (zero copy; call unbind
 *                             before freeing prompt_tokens!).
 *   - extend_response*:       indexes generated tokens into BOTH Local and Global tries. */
void q4_suffix_tree_extend_prompt(q4_suffix_tree_t *st,
                                  const int32_t *tokens,
                                  size_t n_tokens);
void q4_suffix_tree_extend_prompt_freelong(q4_suffix_tree_t *st,
                                           const int32_t *tokens,
                                           size_t n_tokens,
                                           const uint32_t *hot_positions,
                                           size_t n_hot_positions);
void q4_suffix_tree_bind_long_prompt(q4_suffix_tree_t *st,
                                     const int32_t *prompt_tokens,
                                     size_t n_prompt);
void q4_suffix_tree_unbind_long_prompt(q4_suffix_tree_t *st);

void q4_suffix_tree_extend_response_one(q4_suffix_tree_t *st, int32_t token);
void q4_suffix_tree_extend_response(q4_suffix_tree_t *st,
                                    const int32_t *tokens,
                                    size_t n_tokens);

/* Speculate next draft path or ancestor-closed K<=max_draft tree from ctx tail.
 * Picks higher expected-token score across Local, Global, and FreeLong 128K anchor index.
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

/* DraftBridge (arXiv:2612.23924): Query Local+Global+FreeLong with prefixes
 * d_0..d_{p-1} (p in 1..3) of DFlash-2's draft tree/spine and merge retrieved
 * continuations + DFlash-2 candidates into one optimal ancestor-closed K<=max_draft
 * tree maximizing expected accepted tokens sum(probs).
 * 0 B heap allocation, 100% lossless when verified by target.
 * Returns true iff >= 1 bridge node entered the merged output tree. */
bool q4_suffix_tree_draftbridge_merge(q4_suffix_tree_t *st,
                                      const int32_t *hist,
                                      size_t hist_len,
                                      const int32_t *df_tokens,
                                      const int8_t *df_parent,
                                      const float *df_probs,
                                      uint32_t df_n,
                                      uint32_t max_draft,
                                      uint32_t vocab_size,
                                      q4_draftbridge_tree_t *out);

/* Extended DraftBridge merger with explicit `allow_tree` mode:
 *   - allow_tree == true:  builds optimal ancestor-closed K<=max_draft tree (Astra-Tree).
 *   - allow_tree == false: selects the single highest-EV root-to-leaf linear chain
 *                          of length <= max_draft without sibling forks displacing tail nodes. */
bool q4_suffix_tree_draftbridge_merge_ex(q4_suffix_tree_t *st,
                                         const int32_t *hist,
                                         size_t hist_len,
                                         const int32_t *df_tokens,
                                         const int8_t *df_parent,
                                         const float *df_probs,
                                         uint32_t df_n,
                                         uint32_t max_draft,
                                         uint32_t vocab_size,
                                         bool allow_tree,
                                         q4_draftbridge_tree_t *out);

/* Adaptive zero-regression admission gate:
 *   - k=0 bypass: admit iff score >= 1.25 (rescues repetitive spans at 0 ms draft).
 *   - neural-hot: requires match_len >= 6 AND (from_global || match_count >= 2 || from_anchor)
 *                 AND score >= max(3.20, 0.85 * al_ewma) so 1-off or short cold-turn local
 *                 matches never preempt DFlash-2 or discard overlapped prefetches.
 *   - 8 GB UFS spill (< 85% cache hit): additionally requires match_len >= 4 or score >= 3.5. */
bool q4_suffix_tree_should_admit(const q4_suffix_draft_t *draft,
                                 bool is_k0_bypass,
                                 float al_ewma,
                                 bool has_al_ewma,
                                 bool ufs_spill,
                                 double cache_hit_pct);

/* Convert suffix draft or DraftBridge merged tree to 1-based anchor-rooted Astra-Tree
 * topology arrays (out_tokens[0]=anchor_tok, out_parent[0]=0xFF, out_depth[0]=0).
 * Returns 0 on success, -1 on invalid arguments. */
int q4_suffix_tree_to_astra_nodes(int32_t anchor_tok,
                                  const q4_suffix_draft_t *draft,
                                  int32_t *out_tokens,
                                  uint8_t *out_parent,
                                  uint8_t *out_depth,
                                  uint32_t max_nodes,
                                  uint32_t *out_k);

int q4_draftbridge_to_astra_nodes(int32_t anchor_tok,
                                  const q4_draftbridge_tree_t *bridge,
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
