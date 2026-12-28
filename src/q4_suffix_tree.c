/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_suffix_tree.c - Clean-Room Zero-VRAM C11 SuffixDecoding Compressed Trie
 *                    & Best-First Tree Drafter
 */
#include "q4_suffix_tree.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Fixed static arena capacities sized strictly below Q4_SUFFIX_TREE_MAX_BYTES (1.50 MiB):
 *   Local : 12288 nodes (384 KiB) + 12288 tail (48 KiB) + 32768 HT (384 KiB) + 16384 tok (64 KiB) = 880 KiB
 *   Global:  8192 nodes (256 KiB) +  8192 tail (32 KiB) + 16384 HT (192 KiB) + 16384 tok (64 KiB) = 544 KiB
 *   Total : 1,424 KiB + structs (~1,426 KiB = 1.393 MiB < 1.50 MiB, 0 B VRAM/DMA-BUF). */
#define ST_LOCAL_MAX_NODES   12288u
#define ST_LOCAL_HT_CAP      32768u /* power of 2; max load = 37.5% */
#define ST_LOCAL_TOK_CAP     16384u

#define ST_GLOBAL_MAX_NODES  8192u
#define ST_GLOBAL_HT_CAP     16384u /* power of 2; max load = 50.0% */
#define ST_GLOBAL_TOK_CAP    16384u

/* UINT64_MAX cannot collide with any valid key ((uint64_t)parent << 32) | (uint32_t)tok
 * because parent < max_nodes <= 12,288 << 0xFFFFFFFFu. */
#define ST_HT_EMPTY_KEY      UINT64_MAX
#define ST_HEAP_CAP          128u
#define ST_MIN_MATCH_LEN     2u

typedef struct st_node {
    uint32_t count;       /* occurrences ending at or passing through this node */
    uint32_t ref_idx;     /* starting index in trie->tokens[] */
    uint16_t len;         /* edge length in tokens (0 for root, >= 1 otherwise) */
    uint16_t depth;       /* cumulative depth from root (<= Q4_SUFFIX_TREE_MAX_DEPTH) */
    uint32_t parent;      /* parent node index */
    uint32_t first_child; /* head of descending-count child list (0 = none) */
    uint32_t next_sib;    /* next lower-or-equal count sibling (0 = tail) */
    uint32_t prev_sib;    /* prev higher-or-equal count sibling (0 = head) */
    int32_t  first_tok;   /* first token on edge */
} st_node_t;

_Static_assert(sizeof(st_node_t) == 32u, "st_node_t must be 32 bytes");

typedef struct st_active {
    uint32_t nid;
    uint16_t off;
    uint16_t dep;
} st_active_t;

typedef struct st_trie {
    uint32_t    max_nodes;
    uint32_t    ht_cap;
    uint32_t    tok_cap;
    uint32_t    node_len;
    uint32_t    ht_used;
    uint32_t    tok_len;
    uint32_t    rotations;

    st_node_t  *nodes;      /* [max_nodes] */
    uint32_t   *tail_child; /* [max_nodes] O(1) tail pointer for child sibling list */
    uint64_t   *ht_keys;    /* [ht_cap] parallel array -> 12 B/slot with zero struct padding */
    uint32_t   *ht_vals;    /* [ht_cap] */
    int32_t    *tokens;     /* [tok_cap] */

    st_active_t active[Q4_SUFFIX_TREE_MAX_DEPTH + 2u];
    uint32_t    active_len;
} st_trie_t;

struct q4_suffix_tree {
    st_trie_t local;
    st_trie_t global;
    size_t    alloc_bytes;
    uint32_t  turn_count;
    uint64_t  local_wins;
    uint64_t  global_wins;
};

static inline uint64_t st_make_key(uint32_t parent, int32_t tok) {
    return ((uint64_t)parent << 32) | (uint64_t)(uint32_t)tok;
}

static inline uint32_t st_hash64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return (uint32_t)x;
}

static size_t st_trie_calc_bytes(uint32_t max_nodes, uint32_t ht_cap, uint32_t tok_cap) {
    return (size_t)max_nodes * sizeof(st_node_t)
         + (size_t)max_nodes * sizeof(uint32_t)
         + (size_t)ht_cap    * sizeof(uint64_t)
         + (size_t)ht_cap    * sizeof(uint32_t)
         + (size_t)tok_cap   * sizeof(int32_t);
}

static void st_trie_reset(st_trie_t *t) {
    if (!t) return;
    t->node_len   = 1u; /* node 0 = root */
    t->ht_used    = 0u;
    t->tok_len    = 0u;
    t->active_len = 0u;
    memset(&t->nodes[0], 0, sizeof(st_node_t));
    t->tail_child[0] = 0u;
    memset(t->ht_keys, 0xFF, (size_t)t->ht_cap * sizeof(uint64_t));
    memset(t->ht_vals, 0, (size_t)t->ht_cap * sizeof(uint32_t));
}

static bool st_trie_init(st_trie_t *t, uint32_t max_nodes, uint32_t ht_cap, uint32_t tok_cap) {
    memset(t, 0, sizeof(*t));
    t->max_nodes = max_nodes;
    t->ht_cap    = ht_cap;
    t->tok_cap   = tok_cap;

    t->nodes      = (st_node_t *)calloc(max_nodes, sizeof(st_node_t));
    t->tail_child = (uint32_t *)calloc(max_nodes, sizeof(uint32_t));
    t->ht_keys    = (uint64_t *)malloc((size_t)ht_cap * sizeof(uint64_t));
    t->ht_vals    = (uint32_t *)calloc(ht_cap, sizeof(uint32_t));
    t->tokens     = (int32_t *)calloc(tok_cap, sizeof(int32_t));
    if (!t->nodes || !t->tail_child || !t->ht_keys || !t->ht_vals || !t->tokens) {
        free(t->nodes);      t->nodes      = NULL;
        free(t->tail_child); t->tail_child = NULL;
        free(t->ht_keys);    t->ht_keys    = NULL;
        free(t->ht_vals);    t->ht_vals    = NULL;
        free(t->tokens);     t->tokens     = NULL;
        return false;
    }
    st_trie_reset(t);
    return true;
}

static void st_trie_free(st_trie_t *t) {
    if (!t) return;
    free(t->nodes);      t->nodes      = NULL;
    free(t->tail_child); t->tail_child = NULL;
    free(t->ht_keys);    t->ht_keys    = NULL;
    free(t->ht_vals);    t->ht_vals    = NULL;
    free(t->tokens);     t->tokens     = NULL;
}

static uint32_t st_ht_get(const st_trie_t *t, uint32_t parent, int32_t tok) {
    const uint64_t k    = st_make_key(parent, tok);
    const uint32_t mask = t->ht_cap - 1u;
    uint32_t idx        = st_hash64(k) & mask;
    for (uint32_t probe = 0u; probe < t->ht_cap; probe++) {
        uint64_t ek = t->ht_keys[idx];
        if (ek == ST_HT_EMPTY_KEY) return 0u;
        if (ek == k) return t->ht_vals[idx];
        idx = (idx + 1u) & mask;
    }
    return 0u;
}

static void st_ht_put(st_trie_t *t, uint32_t parent, int32_t tok, uint32_t child_id) {
    const uint64_t k    = st_make_key(parent, tok);
    const uint32_t mask = t->ht_cap - 1u;
    uint32_t idx        = st_hash64(k) & mask;
    for (uint32_t probe = 0u; probe < t->ht_cap; probe++) {
        uint64_t ek = t->ht_keys[idx];
        if (ek == ST_HT_EMPTY_KEY) {
            t->ht_keys[idx] = k;
            t->ht_vals[idx] = child_id;
            t->ht_used++;
            return;
        }
        if (ek == k) {
            t->ht_vals[idx] = child_id;
            return;
        }
        idx = (idx + 1u) & mask;
    }
}

/* Zero-tombstone backward-shift deletion preserving exact linear-probing invariants. */
static void st_ht_del(st_trie_t *t, uint32_t parent, int32_t tok) {
    const uint64_t k    = st_make_key(parent, tok);
    const uint32_t mask = t->ht_cap - 1u;
    uint32_t idx        = st_hash64(k) & mask;
    for (uint32_t probe = 0u; probe < t->ht_cap; probe++) {
        uint64_t ek = t->ht_keys[idx];
        if (ek == ST_HT_EMPTY_KEY) return;
        if (ek == k) {
            uint32_t hole = idx;
            uint32_t j    = (idx + 1u) & mask;
            while (t->ht_keys[j] != ST_HT_EMPTY_KEY) {
                uint32_t ideal     = st_hash64(t->ht_keys[j]) & mask;
                uint32_t dist_j    = (j - ideal) & mask;
                uint32_t dist_hole = (hole - ideal) & mask;
                if (dist_hole < dist_j) {
                    t->ht_keys[hole] = t->ht_keys[j];
                    t->ht_vals[hole] = t->ht_vals[j];
                    hole             = j;
                }
                j = (j + 1u) & mask;
            }
            t->ht_keys[hole] = ST_HT_EMPTY_KEY;
            t->ht_vals[hole] = 0u;
            if (t->ht_used > 0u) t->ht_used--;
            return;
        }
        idx = (idx + 1u) & mask;
    }
}

static uint32_t st_alloc_node(st_trie_t *t,
                              uint32_t count,
                              uint32_t ref_idx,
                              uint16_t len,
                              uint16_t depth,
                              uint32_t parent,
                              int32_t first_tok) {
    if (t->node_len >= t->max_nodes) return 0u;
    uint32_t id = t->node_len++;
    st_node_t *nd = &t->nodes[id];
    nd->count       = count;
    nd->ref_idx     = ref_idx;
    nd->len         = len;
    nd->depth       = depth;
    nd->parent      = parent;
    nd->first_child = 0u;
    nd->next_sib    = 0u;
    nd->prev_sib    = 0u;
    nd->first_tok   = first_tok;
    t->tail_child[id] = 0u;
    return id;
}

/* Append new child (count == 1) at tail of parent's descending-count sibling list in O(1). */
static void st_append_child_tail(st_trie_t *t, uint32_t parent, uint32_t child) {
    uint32_t tc = t->tail_child[parent];
    t->nodes[child].prev_sib = tc;
    t->nodes[child].next_sib = 0u;
    if (tc == 0u) {
        t->nodes[parent].first_child = child;
    } else {
        t->nodes[tc].next_sib = child;
    }
    t->tail_child[parent] = child;
}

/* Restore descending-count sibling order after incrementing nodes[nid].count. */
static void st_bubble_up(st_trie_t *t, uint32_t nid) {
    if (nid == 0u) return;
    st_node_t *nd = &t->nodes[nid];
    uint32_t par  = nd->parent;
    uint32_t cnt  = nd->count;
    while (nd->prev_sib != 0u && cnt > t->nodes[nd->prev_sib].count) {
        uint32_t p  = nd->prev_sib;
        uint32_t pp = t->nodes[p].prev_sib;
        uint32_t n  = nd->next_sib;

        /* Unlink nid and re-insert right before p */
        t->nodes[p].next_sib = n;
        if (n != 0u) {
            t->nodes[n].prev_sib = p;
        } else {
            t->tail_child[par] = p;
        }

        nd->prev_sib = pp;
        nd->next_sib = p;
        t->nodes[p].prev_sib = nid;
        if (pp != 0u) {
            t->nodes[pp].next_sib = nid;
        } else {
            t->nodes[par].first_child = nid;
        }
    }
}

static bool st_match_exact(const st_trie_t *t,
                           const int32_t *ctx,
                           size_t len,
                           uint32_t *out_nid,
                           uint16_t *out_off) {
    uint32_t nid = 0u;
    uint16_t off = 0u;
    for (size_t i = 0u; i < len; i++) {
        int32_t tok = ctx[i];
        if (off >= t->nodes[nid].len) {
            uint32_t cid = st_ht_get(t, nid, tok);
            if (cid == 0u) return false;
            nid = cid;
            off = 0u;
        }
        if (t->tokens[t->nodes[nid].ref_idx + (uint32_t)off] != tok) return false;
        off++;
    }
    *out_nid = nid;
    *out_off = off;
    return true;
}

static void st_trie_append_one_norot(st_trie_t *t, int32_t tok) {
    const uint32_t pos = t->tok_len++;
    t->tokens[pos]     = tok;
    t->nodes[0].count++;

    st_active_t next_act[Q4_SUFFIX_TREE_MAX_DEPTH + 2u];
    uint32_t    next_len  = 0u;
    bool        did_split = false;

    for (uint32_t ai = 0u; ai < t->active_len; ai++) {
        uint32_t nid = t->active[ai].nid;
        uint16_t off = t->active[ai].off;
        uint16_t dep = t->active[ai].dep;
        if (dep >= Q4_SUFFIX_TREE_MAX_DEPTH) continue;

        /* Re-sync if an earlier suffix split this node during the same step */
        if (off > t->nodes[nid].len) {
            if (!st_match_exact(t, t->tokens + (pos - dep), dep, &nid, &off)) continue;
        }

        st_node_t *nd = &t->nodes[nid];
        if (off < nd->len) {
            if (t->tokens[nd->ref_idx + (uint32_t)off] == tok) {
                const uint16_t next_off = (uint16_t)(off + 1u);
                /* Exact edge-completion count: increment only when full edge completes. */
                if (next_off == nd->len) {
                    nd->count++;
                    st_bubble_up(t, nid);
                }
                if (dep + 1u < Q4_SUFFIX_TREE_MAX_DEPTH && next_len < Q4_SUFFIX_TREE_MAX_DEPTH) {
                    next_act[next_len].nid = nid;
                    next_act[next_len].off = next_off;
                    next_act[next_len].dep = (uint16_t)(dep + 1u);
                    next_len++;
                }
            } else {
                /* Split compressed edge `nid` at `off` into truncated `nid` -> {`rem_id`, `leaf_id`}. */
                const uint32_t old_cnt  = nd->count;
                const uint32_t old_ref  = nd->ref_idx;
                const uint16_t old_len  = nd->len;
                const uint16_t old_dep  = nd->depth;
                const uint32_t old_fc   = nd->first_child;
                const uint32_t old_tc   = t->tail_child[nid];
                const uint16_t rem_len  = (uint16_t)(old_len - off);
                const int32_t  rem_tok  = t->tokens[old_ref + (uint32_t)off];

                uint32_t rem_id = st_alloc_node(t, old_cnt, old_ref + (uint32_t)off,
                                                rem_len, old_dep, nid, rem_tok);
                if (rem_id == 0u) continue;
                t->nodes[rem_id].first_child = old_fc;
                t->tail_child[rem_id]        = old_tc;

                /* Re-parent and re-key old children from `nid` to `rem_id`. */
                for (uint32_t c = old_fc; c != 0u; c = t->nodes[c].next_sib) {
                    t->nodes[c].parent = rem_id;
                    st_ht_del(t, nid, t->nodes[c].first_tok);
                    st_ht_put(t, rem_id, t->nodes[c].first_tok, c);
                }

                /* Truncate `nid` to [0..off) and increment its count. */
                nd = &t->nodes[nid];
                nd->len         = off;
                nd->depth       = (uint16_t)(old_dep - rem_len);
                nd->count       = old_cnt + 1u;
                nd->first_child = rem_id;
                t->tail_child[nid] = rem_id;
                st_ht_put(t, nid, rem_tok, rem_id);
                st_bubble_up(t, nid);

                /* Attach new leaf for `tok` at tail of `nid`'s child list (`count=1 <= old_cnt`). */
                uint32_t leaf_id = st_alloc_node(t, 1u, pos, 1u,
                                                 (uint16_t)(t->nodes[nid].depth + 1u), nid, tok);
                if (leaf_id != 0u) {
                    st_append_child_tail(t, nid, leaf_id);
                    st_ht_put(t, nid, tok, leaf_id);
                    if (dep + 1u < Q4_SUFFIX_TREE_MAX_DEPTH && next_len < Q4_SUFFIX_TREE_MAX_DEPTH) {
                        next_act[next_len].nid = leaf_id;
                        next_act[next_len].off = 1u;
                        next_act[next_len].dep = (uint16_t)(dep + 1u);
                        next_len++;
                    }
                }
                did_split = true;
            }
        } else {
            /* At end of node `nid` (`off == nd->len`) */
            uint32_t cid = st_ht_get(t, nid, tok);
            if (cid != 0u) {
                if (t->nodes[cid].len == 1u) {
                    t->nodes[cid].count++;
                    st_bubble_up(t, cid);
                }
                if (dep + 1u < Q4_SUFFIX_TREE_MAX_DEPTH && next_len < Q4_SUFFIX_TREE_MAX_DEPTH) {
                    next_act[next_len].nid = cid;
                    next_act[next_len].off = 1u;
                    next_act[next_len].dep = (uint16_t)(dep + 1u);
                    next_len++;
                }
            } else if (nd->first_child == 0u && nd->count == 1u &&
                       nd->ref_idx + (uint32_t)nd->len == pos &&
                       nd->depth < Q4_SUFFIX_TREE_MAX_DEPTH) {
                /* Unique active leaf ending right at pos-1 -> extend in place (0 nodes allocated!) */
                nd->len++;
                nd->depth++;
                if (dep + 1u < Q4_SUFFIX_TREE_MAX_DEPTH && next_len < Q4_SUFFIX_TREE_MAX_DEPTH) {
                    next_act[next_len].nid = nid;
                    next_act[next_len].off = nd->len;
                    next_act[next_len].dep = (uint16_t)(dep + 1u);
                    next_len++;
                }
            } else {
                uint32_t leaf_id = st_alloc_node(t, 1u, pos, 1u,
                                                 (uint16_t)(nd->depth + 1u), nid, tok);
                if (leaf_id != 0u) {
                    st_append_child_tail(t, nid, leaf_id);
                    st_ht_put(t, nid, tok, leaf_id);
                    if (dep + 1u < Q4_SUFFIX_TREE_MAX_DEPTH && next_len < Q4_SUFFIX_TREE_MAX_DEPTH) {
                        next_act[next_len].nid = leaf_id;
                        next_act[next_len].off = 1u;
                        next_act[next_len].dep = (uint16_t)(dep + 1u);
                        next_len++;
                    }
                }
            }
        }
    }

    /* Length-1 suffix starting at root */
    uint32_t rcid = st_ht_get(t, 0u, tok);
    if (rcid != 0u) {
        if (t->nodes[rcid].len == 1u) {
            t->nodes[rcid].count++;
            st_bubble_up(t, rcid);
        }
        if (next_len < Q4_SUFFIX_TREE_MAX_DEPTH) {
            next_act[next_len].nid = rcid;
            next_act[next_len].off = 1u;
            next_act[next_len].dep = 1u;
            next_len++;
        }
    } else {
        uint32_t leaf_id = st_alloc_node(t, 1u, pos, 1u, 1u, 0u, tok);
        if (leaf_id != 0u) {
            st_append_child_tail(t, 0u, leaf_id);
            st_ht_put(t, 0u, tok, leaf_id);
            if (next_len < Q4_SUFFIX_TREE_MAX_DEPTH) {
                next_act[next_len].nid = leaf_id;
                next_act[next_len].off = 1u;
                next_act[next_len].dep = 1u;
                next_len++;
            }
        }
    }

    /* Re-validate active offsets only when a split occurred during this step. */
    if (did_split) {
        uint32_t out_len = 0u;
        for (uint32_t i = 0u; i < next_len; i++) {
            uint32_t nid = next_act[i].nid;
            uint16_t off = next_act[i].off;
            uint16_t dep = next_act[i].dep;
            if (off > t->nodes[nid].len) {
                if (!st_match_exact(t, t->tokens + (pos + 1u - dep), dep, &nid, &off)) continue;
            }
            next_act[out_len].nid = nid;
            next_act[out_len].off = off;
            next_act[out_len].dep = dep;
            out_len++;
        }
        next_len = out_len;
    }

    memcpy(t->active, next_act, (size_t)next_len * sizeof(st_active_t));
    t->active_len = next_len;
}

/* Zero-malloc sliding-window arena rotation: preserves trailing quarter of tokens. */
static void st_trie_rotate_if_needed(st_trie_t *t) {
    const uint32_t margin = 2u * Q4_SUFFIX_TREE_MAX_DEPTH + 4u;
    const bool nodes_full = (t->node_len + margin >= t->max_nodes);
    const bool ht_full    = (t->ht_used + margin >= (t->ht_cap * 3u) / 4u);
    const bool tok_full   = (t->tok_len + 1u >= t->tok_cap);
    if (!nodes_full && !ht_full && !tok_full) return;

    uint32_t keep_n = t->tok_cap / 4u;
    if (keep_n > t->max_nodes / 8u) keep_n = t->max_nodes / 8u;
    if (keep_n > t->tok_len)        keep_n = t->tok_len;

    /* Copy trailing `keep_n` tokens to the disjoint upper quarter [tok_cap - keep_n .. tok_cap)
     * so we can reset and re-index in place with ZERO heap allocation! */
    const uint32_t save_off = t->tok_cap - keep_n;
    if (keep_n > 0u) {
        memmove(t->tokens + save_off, t->tokens + (t->tok_len - keep_n),
                (size_t)keep_n * sizeof(int32_t));
    }
    st_trie_reset(t);
    t->rotations++;
    const uint32_t ht_limit = (t->ht_cap * 3u) / 4u;
    for (uint32_t i = 0u; i < keep_n; i++) {
        /* Guarantee >= margin free nodes & HT slots after rotation even on adversarial inputs */
        if (t->node_len + 2u * margin >= t->max_nodes ||
            t->ht_used + 2u * margin >= ht_limit ||
            t->tok_len >= save_off) {
            break;
        }
        st_trie_append_one_norot(t, t->tokens[save_off + i]);
    }
}

static void st_trie_append_one(st_trie_t *t, int32_t tok) {
    st_trie_rotate_if_needed(t);
    st_trie_append_one_norot(t, tok);
}

/* ---- Speculation: Linear Spine & Best-First Max-Heap Tree ---- */

static void st_speculate_linear(const st_trie_t *t,
                                uint32_t nid,
                                uint16_t off,
                                uint32_t max_tokens,
                                float min_prob,
                                q4_suffix_draft_t *out) {
    memset(out, 0, sizeof(*out));
    float prob  = 1.0f;
    float score = 0.0f;
    while (out->n_draft < max_tokens && prob >= min_prob) {
        const st_node_t *nd = &t->nodes[nid];
        if (off < nd->len) {
            uint32_t idx = out->n_draft++;
            out->tokens[idx] = t->tokens[nd->ref_idx + (uint32_t)off];
            out->parent[idx] = (int8_t)((int32_t)idx - 1);
            out->depth[idx]  = (uint8_t)(idx + 1u);
            out->probs[idx]  = prob;
            score += prob;
            off++;
        } else {
            uint32_t cid = nd->first_child; /* highest-count child is always at head */
            if (cid == 0u || nd->count == 0u) break;
            prob *= (float)t->nodes[cid].count / (float)nd->count;
            if (!isfinite(prob) || prob < min_prob) break;
            nid = cid;
            off = 0u;
        }
    }
    out->score   = score;
    out->is_tree = false;
}

typedef struct st_heap_item {
    float    prob;
    uint32_t seq;
    uint32_t nid;
    uint16_t off;
    int8_t   parent;
} st_heap_item_t;

static inline bool st_heap_higher(const st_heap_item_t *a, const st_heap_item_t *b) {
    if (a->prob != b->prob) return a->prob > b->prob;
    return a->seq < b->seq; /* deterministic FIFO tie-break explores sibling breadth first */
}

static void st_heap_push(st_heap_item_t *heap, uint32_t *io_len, st_heap_item_t item) {
    if (*io_len >= ST_HEAP_CAP) return;
    uint32_t i = (*io_len)++;
    heap[i] = item;
    while (i > 0u) {
        uint32_t p = (i - 1u) >> 1;
        if (!st_heap_higher(&heap[i], &heap[p])) break;
        st_heap_item_t tmp = heap[p];
        heap[p] = heap[i];
        heap[i] = tmp;
        i = p;
    }
}

static st_heap_item_t st_heap_pop(st_heap_item_t *heap, uint32_t *io_len) {
    st_heap_item_t top = heap[0];
    uint32_t n = --(*io_len);
    if (n > 0u) {
        heap[0] = heap[n];
        uint32_t i = 0u;
        for (;;) {
            uint32_t l = (i << 1) + 1u;
            uint32_t r = l + 1u;
            uint32_t b = i;
            if (l < n && st_heap_higher(&heap[l], &heap[b])) b = l;
            if (r < n && st_heap_higher(&heap[r], &heap[b])) b = r;
            if (b == i) break;
            st_heap_item_t tmp = heap[i];
            heap[i] = heap[b];
            heap[b] = tmp;
            i = b;
        }
    }
    return top;
}

static void st_speculate_tree(const st_trie_t *t,
                              uint32_t nid,
                              uint16_t off,
                              uint32_t max_tokens,
                              float min_prob,
                              q4_suffix_draft_t *out) {
    memset(out, 0, sizeof(*out));
    st_heap_item_t heap[ST_HEAP_CAP];
    uint32_t heap_len = 0u;
    uint32_t seq      = 0u;
    uint8_t  out_deg[Q4_SUFFIX_TREE_MAX_DRAFT + 1u];
    memset(out_deg, 0, sizeof(out_deg));

    st_heap_item_t root_item = { 1.0f, seq++, nid, off, -1 };
    st_heap_push(heap, &heap_len, root_item);

    float score = 0.0f;
    while (out->n_draft < max_tokens && heap_len > 0u) {
        st_heap_item_t it = st_heap_pop(heap, &heap_len);
        if (!isfinite(it.prob) || it.prob < min_prob) break;
        const st_node_t *nd = &t->nodes[it.nid];
        if (it.off < nd->len) {
            uint32_t idx = out->n_draft++;
            out->tokens[idx] = t->tokens[nd->ref_idx + (uint32_t)it.off];
            out->parent[idx] = it.parent;
            out->depth[idx]  = (it.parent < 0) ? 1u : (uint8_t)(out->depth[(uint32_t)it.parent] + 1u);
            out->probs[idx]  = it.prob;
            score += it.prob;
            out_deg[(uint32_t)(it.parent + 1)]++;

            st_heap_item_t nxt = { it.prob, seq++, it.nid, (uint16_t)(it.off + 1u), (int8_t)idx };
            st_heap_push(heap, &heap_len, nxt);
        } else {
            if (nd->count == 0u) continue;
            const float inv_cnt = 1.0f / (float)nd->count;
            for (uint32_t cid = nd->first_child; cid != 0u; cid = t->nodes[cid].next_sib) {
                float cp = it.prob * ((float)t->nodes[cid].count * inv_cnt);
                if (!isfinite(cp) || cp < min_prob) break; /* children sorted descending -> early exit */
                st_heap_item_t ch = { cp, seq++, cid, 0u, it.parent };
                st_heap_push(heap, &heap_len, ch);
            }
        }
    }

    bool has_fork = false;
    for (uint32_t i = 0u; i <= out->n_draft; i++) {
        if (out_deg[i] >= 2u) { has_fork = true; break; }
    }
    out->score   = score;
    out->is_tree = has_fork;
}

static bool st_trie_speculate(const st_trie_t *t,
                              const int32_t *ctx,
                              size_t ctx_len,
                              uint32_t max_draft,
                              float factor,
                              float offset,
                              float min_prob,
                              bool use_tree,
                              q4_suffix_draft_t *best) {
    memset(best, 0, sizeof(*best));
    if (!t || !ctx || ctx_len < ST_MIN_MATCH_LEN || max_draft == 0u || t->tok_len == 0u) {
        return false;
    }
    if (max_draft > Q4_SUFFIX_TREE_MAX_DRAFT) max_draft = Q4_SUFFIX_TREE_MAX_DRAFT;
    if (!isfinite(factor) || factor <= 0.0f) factor = Q4_SUFFIX_TREE_DEFAULT_FACTOR;
    if (!isfinite(offset))                   offset = Q4_SUFFIX_TREE_DEFAULT_OFFSET;
    if (!isfinite(min_prob) || min_prob <= 0.0f || min_prob > 1.0f) {
        min_prob = Q4_SUFFIX_TREE_DEFAULT_MIN_P;
    }

    size_t max_ml = ctx_len;
    if (max_ml >= Q4_SUFFIX_TREE_MAX_DEPTH) max_ml = Q4_SUFFIX_TREE_MAX_DEPTH - 1u;

    for (size_t ml = ST_MIN_MATCH_LEN; ml <= max_ml; ml++) {
        uint32_t nid = 0u;
        uint16_t off = 0u;
        if (!st_match_exact(t, ctx + (ctx_len - ml), ml, &nid, &off)) {
            break; /* no suffix of length >= ml can match if length ml missed */
        }
        /* Anti-false-positive guard: 2-token matches require >= 2 historical occurrences
         * so 1-off accidental bigrams in novel prose never emit bogus drafts. */
        if (ml == ST_MIN_MATCH_LEN && t->nodes[nid].count < 2u) {
            continue;
        }
        float flim = (float)ml * factor + offset + 1e-6f;
        if (flim < 1.0f) continue;
        uint32_t lim = (flim >= (float)max_draft) ? max_draft : (uint32_t)flim;
        if (lim == 0u) continue;

        q4_suffix_draft_t cand;
        if (use_tree && lim >= 2u) {
            st_speculate_tree(t, nid, off, lim, min_prob, &cand);
        } else {
            st_speculate_linear(t, nid, off, lim, min_prob, &cand);
        }
        if (cand.n_draft > 0u && cand.score >= best->score) {
            *best = cand;
            best->match_len = (uint32_t)ml;
        }
    }
    return (best->n_draft > 0u);
}

/* ---- Public API ---- */

bool q4_suffix_tree_parse_env_val(const char *val) {
    if (!val || !val[0]) return true;
    if (strcmp(val, "0") == 0 ||
        strcmp(val, "off") == 0 || strcmp(val, "OFF") == 0 ||
        strcmp(val, "false") == 0 || strcmp(val, "FALSE") == 0 ||
        strcmp(val, "no") == 0 || strcmp(val, "NO") == 0) {
        return false;
    }
    return true;
}

bool q4_suffix_tree_env_enabled(void) {
    return q4_suffix_tree_parse_env_val(getenv("Q4_SUFFIX_TREE"));
}

q4_suffix_tree_t *q4_suffix_tree_create(void) {
    const size_t total_b = sizeof(struct q4_suffix_tree)
                         + st_trie_calc_bytes(ST_LOCAL_MAX_NODES, ST_LOCAL_HT_CAP, ST_LOCAL_TOK_CAP)
                         + st_trie_calc_bytes(ST_GLOBAL_MAX_NODES, ST_GLOBAL_HT_CAP, ST_GLOBAL_TOK_CAP);
    if (total_b > Q4_SUFFIX_TREE_MAX_BYTES) return NULL;

    q4_suffix_tree_t *st = (q4_suffix_tree_t *)calloc(1, sizeof(*st));
    if (!st) return NULL;
    if (!st_trie_init(&st->local, ST_LOCAL_MAX_NODES, ST_LOCAL_HT_CAP, ST_LOCAL_TOK_CAP) ||
        !st_trie_init(&st->global, ST_GLOBAL_MAX_NODES, ST_GLOBAL_HT_CAP, ST_GLOBAL_TOK_CAP)) {
        q4_suffix_tree_destroy(st);
        return NULL;
    }
    st->alloc_bytes = total_b;
    return st;
}

void q4_suffix_tree_destroy(q4_suffix_tree_t *st) {
    if (!st) return;
    st_trie_free(&st->local);
    st_trie_free(&st->global);
    free(st);
}

void q4_suffix_tree_begin_turn(q4_suffix_tree_t *st) {
    if (!st) return;
    st_trie_reset(&st->local);
    st->global.active_len = 0u; /* break cross-turn suffix continuity cleanly */
    st->turn_count++;
}

void q4_suffix_tree_reset_all(q4_suffix_tree_t *st) {
    if (!st) return;
    st_trie_reset(&st->local);
    st_trie_reset(&st->global);
    st->turn_count  = 0u;
    st->local_wins  = 0ULL;
    st->global_wins = 0ULL;
}

void q4_suffix_tree_extend_prompt(q4_suffix_tree_t *st,
                                  const int32_t *tokens,
                                  size_t n_tokens) {
    if (!st || !tokens || n_tokens == 0u) return;
    /* For ultra-long prompts (> 32K), index the most relevant leading + trailing span
     * without thrashing rotation multiple times. */
    const size_t max_tail = (size_t)ST_LOCAL_TOK_CAP - 1024u;
    if (n_tokens > max_tail) {
        const size_t head_n = 2048u;
        const size_t tail_n = max_tail - head_n;
        for (size_t i = 0u; i < head_n; i++) {
            st_trie_append_one(&st->local, tokens[i]);
        }
        st->local.active_len = 0u;
        for (size_t i = n_tokens - tail_n; i < n_tokens; i++) {
            st_trie_append_one(&st->local, tokens[i]);
        }
        return;
    }
    for (size_t i = 0u; i < n_tokens; i++) {
        st_trie_append_one(&st->local, tokens[i]);
    }
}

void q4_suffix_tree_extend_response_one(q4_suffix_tree_t *st, int32_t token) {
    if (!st) return;
    st_trie_append_one(&st->local, token);
    st_trie_append_one(&st->global, token);
}

void q4_suffix_tree_extend_response(q4_suffix_tree_t *st,
                                    const int32_t *tokens,
                                    size_t n_tokens) {
    if (!st || !tokens || n_tokens == 0u) return;
    for (size_t i = 0u; i < n_tokens; i++) {
        st_trie_append_one(&st->local, tokens[i]);
        st_trie_append_one(&st->global, tokens[i]);
    }
}

bool q4_suffix_tree_speculate(q4_suffix_tree_t *st,
                              const int32_t *ctx,
                              size_t ctx_len,
                              uint32_t max_draft,
                              float factor,
                              float offset,
                              float min_prob,
                              bool use_tree,
                              q4_suffix_draft_t *out) {
    if (!out) return false;
    memset(out, 0, sizeof(*out));
    if (!st || !ctx || ctx_len < ST_MIN_MATCH_LEN || max_draft == 0u) return false;

    q4_suffix_draft_t d_loc, d_glb;
    bool ok_loc = st_trie_speculate(&st->local, ctx, ctx_len, max_draft,
                                    factor, offset, min_prob, use_tree, &d_loc);
    bool ok_glb = st_trie_speculate(&st->global, ctx, ctx_len, max_draft,
                                    factor, offset, min_prob, use_tree, &d_glb);
    if (!ok_loc && !ok_glb) return false;

    /* Prefer Local on ties (fresher prompt/turn context), else Global when strictly higher score */
    if (ok_glb && (!ok_loc || d_glb.score > d_loc.score)) {
        *out             = d_glb;
        out->from_global = true;
        st->global_wins++;
    } else {
        *out             = d_loc;
        out->from_global = false;
        st->local_wins++;
    }
    return true;
}

bool q4_suffix_tree_should_admit(const q4_suffix_draft_t *draft,
                                 bool is_k0_bypass,
                                 float al_ewma,
                                 bool has_al_ewma,
                                 bool ufs_spill,
                                 double cache_hit_pct) {
    if (!draft || draft->n_draft == 0u || !isfinite(draft->score)) return false;
    if (draft->match_len < ST_MIN_MATCH_LEN) return false;

    /* 8 GB UFS spill safety: avoid widening cold MoE fan-out on weak suffix matches */
    if (ufs_spill && isfinite(cache_hit_pct) && cache_hit_pct >= 0.0 && cache_hit_pct < 85.0) {
        if (draft->match_len < 4u && draft->score < 3.50f) return false;
    }

    if (is_k0_bypass) {
        return (draft->score >= Q4_SUFFIX_TREE_K0_SCORE_GATE);
    }

    float thresh = Q4_SUFFIX_TREE_HI_SCORE_FLOOR;
    if (has_al_ewma && isfinite(al_ewma) && al_ewma > 0.0f) {
        float al_gate = Q4_SUFFIX_TREE_HI_AL_MULT * al_ewma;
        if (al_gate > thresh) thresh = al_gate;
    }
    return (draft->score >= thresh);
}

int q4_suffix_tree_to_astra_nodes(int32_t anchor_tok,
                                  const q4_suffix_draft_t *draft,
                                  int32_t *out_tokens,
                                  uint8_t *out_parent,
                                  uint8_t *out_depth,
                                  uint32_t max_nodes,
                                  uint32_t *out_k) {
    if (!draft || !out_tokens || !out_parent || !out_depth || !out_k || max_nodes < 2u) {
        return -1;
    }
    if (draft->n_draft == 0u || draft->n_draft > Q4_SUFFIX_TREE_MAX_DRAFT) return -1;

    uint32_t k = 1u + draft->n_draft;
    if (k > max_nodes) k = max_nodes;

    out_tokens[0] = anchor_tok;
    out_parent[0] = 0xFFu;
    out_depth[0]  = 0u;
    for (uint32_t i = 0u; i < k - 1u; i++) {
        int8_t p = draft->parent[i];
        if (p < -1 || p >= (int8_t)i) return -1;
        uint8_t par1 = (p < 0) ? 0u : (uint8_t)(p + 1);
        out_tokens[1u + i] = draft->tokens[i];
        out_parent[1u + i] = par1;
        out_depth[1u + i]  = (uint8_t)(out_depth[par1] + 1u);
    }
    *out_k = k;
    return 0;
}

size_t q4_suffix_tree_bytes(const q4_suffix_tree_t *st) {
    return st ? st->alloc_bytes : 0u;
}

void q4_suffix_tree_get_stats(const q4_suffix_tree_t *st, q4_suffix_tree_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!st) return;
    out->alloc_bytes      = st->alloc_bytes;
    out->local_nodes      = st->local.node_len;
    out->local_max_nodes  = st->local.max_nodes;
    out->local_tokens     = st->local.tok_len;
    out->local_rotations  = st->local.rotations;
    out->global_nodes     = st->global.node_len;
    out->global_max_nodes = st->global.max_nodes;
    out->global_tokens    = st->global.tok_len;
    out->global_rotations = st->global.rotations;
    out->turn_count       = st->turn_count;
    out->local_wins       = st->local_wins;
    out->global_wins      = st->global_wins;
}

static bool st_trie_verify_integrity(const st_trie_t *t) {
    if (!t || !t->nodes || !t->tail_child || !t->ht_keys || !t->ht_vals || !t->tokens) {
        return false;
    }
    if (t->node_len == 0u || t->node_len > t->max_nodes) return false;
    if (t->tok_len > t->tok_cap) return false;
    if (t->nodes[0].len != 0u || t->nodes[0].depth != 0u || t->nodes[0].parent != 0u) return false;

    uint32_t total_edges = 0u;
    for (uint32_t u = 0u; u < t->node_len; u++) {
        const st_node_t *nd = &t->nodes[u];
        if (u > 0u) {
            if (nd->len == 0u || nd->count == 0u) return false;
            if (nd->parent >= t->node_len) return false;
            if (nd->depth != (uint16_t)(t->nodes[nd->parent].depth + nd->len)) return false;
            if (nd->depth > Q4_SUFFIX_TREE_MAX_DEPTH) return false;
            if (nd->ref_idx + (uint32_t)nd->len > t->tok_len) return false;
            if (t->tokens[nd->ref_idx] != nd->first_tok) return false;
            if (st_ht_get(t, nd->parent, nd->first_tok) != u) return false;
        }
        uint32_t prev = 0u;
        uint32_t prev_cnt = UINT32_MAX;
        uint32_t visited = 0u;
        uint64_t child_cnt_sum = 0ULL;
        for (uint32_t c = nd->first_child; c != 0u; c = t->nodes[c].next_sib) {
            if (c >= t->node_len || visited >= t->node_len) return false;
            if (t->nodes[c].parent != u) return false;
            if (t->nodes[c].prev_sib != prev) return false;
            if (t->nodes[c].count > prev_cnt) return false;
            prev_cnt = t->nodes[c].count;
            child_cnt_sum += (uint64_t)t->nodes[c].count;
            prev = c;
            visited++;
            total_edges++;
        }
        if (t->tail_child[u] != prev) return false;
        if (child_cnt_sum > (uint64_t)nd->count) return false;
    }
    if (t->active_len > Q4_SUFFIX_TREE_MAX_DEPTH) return false;
    for (uint32_t ai = 0u; ai < t->active_len; ai++) {
        uint32_t anid = t->active[ai].nid;
        if (anid == 0u || anid >= t->node_len) return false;
        if (t->active[ai].off == 0u || t->active[ai].off > t->nodes[anid].len) return false;
        if (t->active[ai].dep == 0u || t->active[ai].dep > Q4_SUFFIX_TREE_MAX_DEPTH) return false;
    }
    if (total_edges != t->node_len - 1u) return false;
    if (total_edges != t->ht_used) return false;
    return true;
}

bool q4_suffix_tree_verify_integrity(const q4_suffix_tree_t *st) {
    if (!st || st->alloc_bytes > Q4_SUFFIX_TREE_MAX_BYTES) return false;
    return st_trie_verify_integrity(&st->local) && st_trie_verify_integrity(&st->global);
}
