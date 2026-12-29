/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_suffix_tree.c - Clean-Room Zero-VRAM C11 SuffixDecoding Compressed Trie,
 *                    DraftBridge (arXiv:2612.23924) Neural-Suffix K<=8 Merger,
 *                    & FreeLong (arXiv:2612.03576) 128K Selective Span Indexer
 */
#include "q4_suffix_tree.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Fixed static arena capacities sized strictly below Q4_SUFFIX_TREE_MAX_BYTES (1.50 MiB):
 *   Local  : 12288 nodes (384 KiB) + 12288 tail (48 KiB) + 32768 HT (384 KiB) + 16384 tok (64 KiB) = 880 KiB
 *   Global :  8192 nodes (256 KiB) +  8192 tail (32 KiB) + 16384 HT (192 KiB) + 16384 tok (64 KiB) = 544 KiB
 *   Anchor :  8192 hash  ( 32 KiB) +  8192 pos  (32 KiB) (FreeLong 128K adaptive-stride 3-gram HT) =  64 KiB
 *   Total  : 1,488 KiB + structs (~1,489 KiB = 1.454 MiB < 1.50 MiB, 0 B VRAM/DMA-BUF). */
#define ST_LOCAL_MAX_NODES   12288u
#define ST_LOCAL_HT_CAP      32768u /* power of 2; max load = 37.5% */
#define ST_LOCAL_TOK_CAP     16384u

#define ST_GLOBAL_MAX_NODES  8192u
#define ST_GLOBAL_HT_CAP     16384u /* power of 2; max load = 50.0% */
#define ST_GLOBAL_TOK_CAP    16384u

#define ST_ANCHOR_HT_CAP     8192u  /* power of 2; max 6,144 entries (load <= 75%) */
#define ST_ANCHOR_MAX_USED   6144u
#define ST_ANCHOR_EMPTY      UINT32_MAX

#define ST_FL_HEAD_TOKS      1536u
#define ST_FL_TAIL_TOKS      5120u
#define ST_FL_TAIL_RECENT    2048u  /* Always-resident recency tail (incl. 96-tok user query) */
#define ST_FL_QUERY_TOKS     96u
#define ST_FL_SPAN_LEN       256u
#define ST_FL_SPAN_STRIDE    128u
#define ST_FL_MAX_SPANS      32u    /* Up to 32 candidate spans, dynamically bounded to arena */
#define ST_DB_POOL_CAP       64u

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
    st_trie_t      local;
    st_trie_t      global;
    /* FreeLong 64 KiB adaptive-stride 128K long-prompt anchor table (caller-owned prompt_ref) */
    uint32_t      *anchor_hash;   /* [ST_ANCHOR_HT_CAP] */
    uint32_t      *anchor_pos;    /* [ST_ANCHOR_HT_CAP] */
    const int32_t *prompt_ref;    /* non-owning prompt pointer (bound/unbound per turn) */
    size_t         prompt_ref_len;
    uint32_t       anchor_stride;
    uint32_t       anchor_used;
    uint32_t       freelong_spans_indexed;

    size_t         alloc_bytes;
    uint32_t       turn_count;
    uint64_t       local_wins;
    uint64_t       global_wins;
    uint64_t       anchor_wins;
    uint64_t       draftbridge_merges;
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

static inline uint32_t st_hash3(int32_t a, int32_t b, int32_t c) {
    uint64_t x = ((uint64_t)(uint32_t)a * 0x9E3779B97F4A7C15ULL)
               ^ ((uint64_t)(uint32_t)b * 0xBF58476D1CE4E5B9ULL)
               ^ ((uint64_t)(uint32_t)c * 0x94D049BB133111EBULL);
    uint32_t h = st_hash64(x);
    return (h == ST_ANCHOR_EMPTY) ? 0x9E3779B9u : h;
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

/* Exact prior occurrence count of prefix (nid, off) with >= 1 observed continuation,
 * including any in-flight mid-edge active suffix strictly past `off` (off < active.off < nlen). */
static uint32_t st_effective_match_count(const st_trie_t *t, uint32_t nid, uint16_t off) {
    uint32_t cnt = t->nodes[nid].count;
    const uint16_t nlen = t->nodes[nid].len;
    for (uint32_t ai = 0u; ai < t->active_len; ai++) {
        if (t->active[ai].nid == nid && t->active[ai].off > off && t->active[ai].off < nlen) {
            cnt++;
        }
    }
    return cnt;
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
        const uint32_t eff_cnt = st_effective_match_count(t, nid, off);
        /* Anti-false-positive guard: 2-token matches require >= 2 historical occurrences
         * so 1-off accidental bigrams in novel prose never emit bogus drafts. */
        if (ml == ST_MIN_MATCH_LEN && eff_cnt < 2u) {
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
            best->match_len   = (uint32_t)ml;
            best->match_count = eff_cnt;
        }
    }
    return (best->n_draft > 0u);
}

/* ---- FreeLong 64 KiB 128K Anchor Index Lookup ---- */

static void st_anchor_clear(q4_suffix_tree_t *st) {
    if (!st) return;
    if (st->anchor_hash) {
        memset(st->anchor_hash, 0xFF, (size_t)ST_ANCHOR_HT_CAP * sizeof(uint32_t));
    }
    if (st->anchor_pos) {
        memset(st->anchor_pos, 0, (size_t)ST_ANCHOR_HT_CAP * sizeof(uint32_t));
    }
    st->prompt_ref     = NULL;
    st->prompt_ref_len = 0u;
    st->anchor_stride  = 0u;
    st->anchor_used    = 0u;
}

static bool st_anchor_speculate(const q4_suffix_tree_t *st,
                                const int32_t *ctx,
                                size_t ctx_len,
                                uint32_t max_draft,
                                q4_suffix_draft_t *out) {
    memset(out, 0, sizeof(*out));
    if (!st || !st->prompt_ref || !st->anchor_hash || !st->anchor_pos ||
        st->anchor_used == 0u || st->anchor_stride == 0u ||
        !ctx || ctx_len < 4u || max_draft == 0u) {
        return false;
    }
    if (max_draft > Q4_SUFFIX_TREE_MAX_DRAFT) max_draft = Q4_SUFFIX_TREE_MAX_DRAFT;

    const int32_t *pbuf  = st->prompt_ref;
    const size_t   plen  = st->prompt_ref_len;
    const uint32_t mask  = ST_ANCHOR_HT_CAP - 1u;
    uint32_t max_off     = st->anchor_stride;
    if ((size_t)max_off > ctx_len - 3u) max_off = (uint32_t)(ctx_len - 3u);
    if (max_off > 28u) max_off = 28u;

    uint32_t best_ml    = 0u;
    size_t   best_start = 0u;

    for (uint32_t off = 0u; off < max_off; off++) {
        const size_t   kstart = ctx_len - 3u - (size_t)off;
        const int32_t  t0     = ctx[kstart];
        const int32_t  t1     = ctx[kstart + 1u];
        const int32_t  t2     = ctx[kstart + 2u];
        const uint32_t h      = st_hash3(t0, t1, t2);
        uint32_t idx          = h & mask;

        for (uint32_t probe = 0u; probe < 64u; probe++) {
            const uint32_t eh = st->anchor_hash[idx];
            if (eh == ST_ANCHOR_EMPTY) break;
            if (eh == h) {
                const size_t p = (size_t)st->anchor_pos[idx];
                if (p + 3u + (size_t)off < plen &&
                    pbuf[p] == t0 && pbuf[p + 1u] == t1 && pbuf[p + 2u] == t2) {
                    bool fwd_ok = true;
                    for (uint32_t j = 0u; j < off; j++) {
                        if (pbuf[p + 3u + (size_t)j] != ctx[kstart + 3u + (size_t)j]) {
                            fwd_ok = false;
                            break;
                        }
                    }
                    if (fwd_ok) {
                        uint32_t ml = 3u + off;
                        size_t b = 1u;
                        while (ml < Q4_SUFFIX_TREE_MAX_DEPTH && kstart >= b && p >= b) {
                            if (pbuf[p - b] != ctx[kstart - b]) break;
                            ml++;
                            b++;
                        }
                        if (ml >= 4u && ml > best_ml) {
                            best_ml    = ml;
                            best_start = p + 3u + (size_t)off;
                        }
                    }
                }
            }
            idx = (idx + 1u) & mask;
        }
    }

    if (best_ml < 4u || best_start >= plen) return false;
    uint32_t take = max_draft;
    if ((size_t)take > plen - best_start) take = (uint32_t)(plen - best_start);
    if (take == 0u) return false;

    const float conf = (best_ml == 4u) ? 0.82f : ((best_ml == 5u) ? 0.90f : 0.95f);
    float prob  = 1.0f;
    float score = 0.0f;
    for (uint32_t i = 0u; i < take; i++) {
        prob *= conf;
        out->tokens[i] = pbuf[best_start + (size_t)i];
        out->parent[i] = (int8_t)((int32_t)i - 1);
        out->depth[i]  = (uint8_t)(i + 1u);
        out->probs[i]  = prob;
        score += prob;
    }
    out->n_draft     = take;
    out->match_len   = best_ml;
    out->match_count = 1u;
    out->score       = score;
    out->from_anchor = true;
    out->is_tree     = false;
    return true;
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

bool q4_draftbridge_env_enabled(void) {
    return q4_suffix_tree_parse_env_val(getenv("Q4_DRAFTBRIDGE"));
}

q4_suffix_tree_t *q4_suffix_tree_create(void) {
    const size_t anchor_b = (size_t)ST_ANCHOR_HT_CAP * (sizeof(uint32_t) + sizeof(uint32_t));
    const size_t total_b  = sizeof(struct q4_suffix_tree)
                          + st_trie_calc_bytes(ST_LOCAL_MAX_NODES, ST_LOCAL_HT_CAP, ST_LOCAL_TOK_CAP)
                          + st_trie_calc_bytes(ST_GLOBAL_MAX_NODES, ST_GLOBAL_HT_CAP, ST_GLOBAL_TOK_CAP)
                          + anchor_b;
    if (total_b > Q4_SUFFIX_TREE_MAX_BYTES) return NULL;

    q4_suffix_tree_t *st = (q4_suffix_tree_t *)calloc(1, sizeof(*st));
    if (!st) return NULL;
    st->anchor_hash = (uint32_t *)malloc((size_t)ST_ANCHOR_HT_CAP * sizeof(uint32_t));
    st->anchor_pos  = (uint32_t *)calloc(ST_ANCHOR_HT_CAP, sizeof(uint32_t));
    if (!st->anchor_hash || !st->anchor_pos ||
        !st_trie_init(&st->local, ST_LOCAL_MAX_NODES, ST_LOCAL_HT_CAP, ST_LOCAL_TOK_CAP) ||
        !st_trie_init(&st->global, ST_GLOBAL_MAX_NODES, ST_GLOBAL_HT_CAP, ST_GLOBAL_TOK_CAP)) {
        q4_suffix_tree_destroy(st);
        return NULL;
    }
    st_anchor_clear(st);
    st->alloc_bytes = total_b;
    return st;
}

void q4_suffix_tree_destroy(q4_suffix_tree_t *st) {
    if (!st) return;
    st_trie_free(&st->local);
    st_trie_free(&st->global);
    free(st->anchor_hash); st->anchor_hash = NULL;
    free(st->anchor_pos);  st->anchor_pos  = NULL;
    free(st);
}

void q4_suffix_tree_begin_turn(q4_suffix_tree_t *st) {
    if (!st) return;
    st_trie_reset(&st->local);
    st_anchor_clear(st);
    st->freelong_spans_indexed = 0u;
    st->global.active_len      = 0u; /* break cross-turn suffix continuity cleanly */
    st->turn_count++;
}

void q4_suffix_tree_reset_all(q4_suffix_tree_t *st) {
    if (!st) return;
    st_trie_reset(&st->local);
    st_trie_reset(&st->global);
    st_anchor_clear(st);
    st->freelong_spans_indexed = 0u;
    st->turn_count             = 0u;
    st->local_wins             = 0ULL;
    st->global_wins            = 0ULL;
    st->anchor_wins            = 0ULL;
    st->draftbridge_merges     = 0ULL;
}

typedef struct st_fl_span {
    float  score;
    size_t start;
    size_t len;
} st_fl_span_t;

void q4_suffix_tree_extend_prompt_freelong(q4_suffix_tree_t *st,
                                           const int32_t *tokens,
                                           size_t n_tokens,
                                           const uint32_t *hot_positions,
                                           size_t n_hot_positions) {
    if (!st || !tokens || n_tokens == 0u) return;
    st->freelong_spans_indexed = 0u;
    const size_t max_direct = (size_t)ST_LOCAL_TOK_CAP - 1024u;
    if (n_tokens <= max_direct) {
        for (size_t i = 0u; i < n_tokens; i++) {
            st_trie_append_one(&st->local, tokens[i]);
        }
        return;
    }

    /* FreeLong host selective middle-document span indexing (0 heap allocs):
     *   1. Keep leading system/header prefix (1,536 toks) + trailing recency tail (5,120 toks).
     *   2. Score non-overlapping 256-tok spans across the middle [1536 .. n-5120) against the
     *      trailing 96-tok user query (unigram + bigram overlap) plus optional QSA/HorizonKV
     *      hot token positions, indexing up to 32 top spans (<= 8,192 middle tokens). */
    const size_t head_n = ST_FL_HEAD_TOKS;
    const size_t tail_n = ST_FL_TAIL_TOKS;
    const size_t mid_lo = head_n;
    const size_t mid_hi = (n_tokens > head_n + tail_n) ? (n_tokens - tail_n) : head_n;

    /* Compact stack open-addressed unigram & bigram sets for trailing 96-tok user query */
    int32_t  q_uni_k[256];
    uint8_t  q_uni_id[256]; /* 1..96 slot index, 0 = empty */
    uint64_t q_bi_k[256];
    uint8_t  q_bi_used[256];
    memset(q_uni_id, 0, sizeof(q_uni_id));
    memset(q_bi_used, 0, sizeof(q_bi_used));

    const size_t q_len   = (n_tokens > ST_FL_QUERY_TOKS) ? (size_t)ST_FL_QUERY_TOKS : n_tokens;
    const size_t q_start = n_tokens - q_len;
    uint8_t next_uid = 1u;
    for (size_t i = 0u; i < q_len; i++) {
        int32_t tk = tokens[q_start + i];
        uint32_t slot = st_hash64((uint64_t)(uint32_t)tk) & 255u;
        for (uint32_t p = 0u; p < 256u; p++) {
            if (q_uni_id[slot] == 0u) {
                q_uni_k[slot]  = tk;
                q_uni_id[slot] = (next_uid <= 127u) ? next_uid++ : 127u;
                break;
            }
            if (q_uni_k[slot] == tk) break;
            slot = (slot + 1u) & 255u;
        }
        if (i + 1u < q_len) {
            uint64_t bk = ((uint64_t)(uint32_t)tk << 32) | (uint64_t)(uint32_t)tokens[q_start + i + 1u];
            uint32_t bslot = st_hash64(bk) & 255u;
            for (uint32_t p = 0u; p < 256u; p++) {
                if (!q_bi_used[bslot]) {
                    q_bi_k[bslot]    = bk;
                    q_bi_used[bslot] = 1u;
                    break;
                }
                if (q_bi_k[bslot] == bk) break;
                bslot = (bslot + 1u) & 255u;
            }
        }
    }

    st_fl_span_t best[ST_FL_MAX_SPANS];
    uint32_t n_best = 0u;

    for (size_t s0 = mid_lo; s0 + 32u <= mid_hi; s0 += ST_FL_SPAN_STRIDE) {
        size_t s1 = s0 + ST_FL_SPAN_LEN;
        if (s1 > mid_hi) s1 = mid_hi;
        const size_t slen = s1 - s0;
        if (slen < 32u) continue;

        uint64_t seen_lo = 0ULL, seen_hi = 0ULL;
        float sc = 0.0f;
        for (size_t i = 0u; i < slen; i++) {
            int32_t tk = tokens[s0 + i];
            uint32_t slot = st_hash64((uint64_t)(uint32_t)tk) & 255u;
            for (uint32_t p = 0u; p < 256u; p++) {
                uint8_t uid = q_uni_id[slot];
                if (uid == 0u) break;
                if (q_uni_k[slot] == tk) {
                    uint32_t bit = (uint32_t)(uid - 1u);
                    if (bit < 64u) {
                        if (!(seen_lo & (1ULL << bit))) { seen_lo |= (1ULL << bit); sc += 1.5f; }
                    } else if (bit < 128u) {
                        if (!(seen_hi & (1ULL << (bit - 64u)))) { seen_hi |= (1ULL << (bit - 64u)); sc += 1.5f; }
                    }
                    break;
                }
                slot = (slot + 1u) & 255u;
            }
            if (i + 1u < slen) {
                uint64_t bk = ((uint64_t)(uint32_t)tk << 32) | (uint64_t)(uint32_t)tokens[s0 + i + 1u];
                uint32_t bslot = st_hash64(bk) & 255u;
                for (uint32_t p = 0u; p < 256u; p++) {
                    if (!q_bi_used[bslot]) break;
                    if (q_bi_k[bslot] == bk) { sc += 4.0f; break; }
                    bslot = (bslot + 1u) & 255u;
                }
            }
        }
        if (hot_positions && n_hot_positions > 0u) {
            for (size_t hi = 0u; hi < n_hot_positions; hi++) {
                const size_t hp = (size_t)hot_positions[hi];
                if (hp >= s0 && hp < s1) sc += 12.0f;
            }
        }
        if (sc <= 0.0f) continue;

        /* Skip overlap with an already-kept higher-or-equal span; replace overlapped weaker span */
        bool blocked = false;
        int  ov_idx  = -1;
        for (uint32_t bi = 0u; bi < n_best; bi++) {
            const size_t a0 = best[bi].start;
            const size_t a1 = a0 + best[bi].len;
            if (!(s1 <= a0 || s0 >= a1)) {
                if (best[bi].score >= sc) {
                    blocked = true;
                    break;
                }
                ov_idx = (int)bi;
                break;
            }
        }
        if (blocked) continue;
        if (ov_idx >= 0) {
            best[ov_idx].score = sc;
            best[ov_idx].start = s0;
            best[ov_idx].len   = slen;
            continue;
        }
        if (n_best < ST_FL_MAX_SPANS) {
            best[n_best].score = sc;
            best[n_best].start = s0;
            best[n_best].len   = slen;
            n_best++;
        } else {
            uint32_t min_i = 0u;
            for (uint32_t bi = 1u; bi < n_best; bi++) {
                if (best[bi].score < best[min_i].score) min_i = bi;
            }
            if (sc > best[min_i].score) {
                best[min_i].score = sc;
                best[min_i].start = s0;
                best[min_i].len   = slen;
            }
        }
    }

    /* Sort chosen spans by DESCENDING relevance score so highest-value query/QSA needles
     * are always indexed first within the exact remaining node/HT/token budget! */
    for (uint32_t i = 1u; i < n_best; i++) {
        st_fl_span_t key = best[i];
        uint32_t j = i;
        while (j > 0u &&
               (best[j - 1u].score < key.score ||
                (best[j - 1u].score == key.score && best[j - 1u].start > key.start))) {
            best[j] = best[j - 1u];
            j--;
        }
        best[j] = key;
    }

    /* Strictly cap indexing below rotation thresholds (+ decode headroom) so FreeLong NEVER
     * triggers st_trie_rotate_if_needed() and NEVER wipes head or middle-doc spans! */
    const uint32_t rot_margin  = 2u * Q4_SUFFIX_TREE_MAX_DEPTH + 4u;
    const uint32_t dec_reserve = 512u;
    const uint32_t node_limit  = (st->local.max_nodes > rot_margin + dec_reserve)
                               ? (st->local.max_nodes - rot_margin - dec_reserve) : 0u;
    const uint32_t ht_max_safe = (st->local.ht_cap * 3u) / 4u;
    const uint32_t ht_limit    = (ht_max_safe > rot_margin + dec_reserve)
                               ? (ht_max_safe - rot_margin - dec_reserve) : 0u;
    const uint32_t tok_limit   = (st->local.tok_cap > dec_reserve + 1u)
                               ? (st->local.tok_cap - dec_reserve - 1u) : 0u;

    /* Priority 1: Always-resident recent tail [n_tokens - recent_n .. n_tokens) */
    const size_t recent_n = (tail_n > ST_FL_TAIL_RECENT) ? (size_t)ST_FL_TAIL_RECENT : tail_n;
    st->local.active_len = 0u;
    for (size_t i = n_tokens - recent_n; i < n_tokens; i++) {
        if (st->local.node_len + rot_margin >= node_limit ||
            st->local.ht_used + rot_margin >= ht_limit ||
            st->local.tok_len >= tok_limit) {
            break;
        }
        st_trie_append_one_norot(&st->local, tokens[i]);
    }

    /* Priority 2: Leading system/header prefix [0 .. head_n), leaving >= 2048 nodes for spans */
    const uint32_t head_node_cap = (node_limit > 2048u + rot_margin)
                                 ? (node_limit - 2048u) : node_limit;
    st->local.active_len = 0u;
    for (size_t i = 0u; i < head_n; i++) {
        if (st->local.node_len + rot_margin >= head_node_cap ||
            st->local.ht_used + rot_margin >= ht_limit ||
            st->local.tok_len >= tok_limit) {
            break;
        }
        st_trie_append_one_norot(&st->local, tokens[i]);
    }

    /* Priority 3: Top-scored FreeLong middle-document spans (exact measured node budget!) */
    uint32_t spans_indexed = 0u;
    for (uint32_t bi = 0u; bi < n_best; bi++) {
        if (st->local.node_len + rot_margin + 64u >= node_limit ||
            st->local.ht_used + rot_margin + 64u >= ht_limit ||
            st->local.tok_len + 32u >= tok_limit) {
            break;
        }
        st->local.active_len = 0u;
        const size_t s0 = best[bi].start;
        const size_t sl = best[bi].len;
        size_t pushed = 0u;
        for (size_t k = 0u; k < sl; k++) {
            if (st->local.node_len + rot_margin >= node_limit ||
                st->local.ht_used + rot_margin >= ht_limit ||
                st->local.tok_len >= tok_limit) {
                break;
            }
            st_trie_append_one_norot(&st->local, tokens[s0 + k]);
            pushed++;
        }
        if (pushed >= 32u) spans_indexed++;
    }
    st->freelong_spans_indexed = spans_indexed;

    /* Priority 4: Fill any spare budget with older tail [n_tokens - tail_n .. n_tokens - recent_n) */
    if (tail_n > recent_n &&
        st->local.node_len + rot_margin < node_limit &&
        st->local.ht_used + rot_margin < ht_limit &&
        st->local.tok_len < tok_limit) {
        const size_t older_lo  = n_tokens - tail_n;
        const size_t older_hi  = n_tokens - recent_n;
        const size_t older_len = older_hi - older_lo;
        const uint32_t rem_nodes = node_limit - (st->local.node_len + rot_margin);
        const uint32_t rem_toks  = tok_limit - st->local.tok_len;
        size_t take = older_len;
        if (take > (size_t)rem_nodes) take = (size_t)rem_nodes;
        if (take > (size_t)rem_toks)  take = (size_t)rem_toks;
        st->local.active_len = 0u;
        for (size_t i = older_hi - take; i < older_hi; i++) {
            if (st->local.node_len + rot_margin >= node_limit ||
                st->local.ht_used + rot_margin >= ht_limit ||
                st->local.tok_len >= tok_limit) {
                break;
            }
            st_trie_append_one_norot(&st->local, tokens[i]);
        }
    }
    st->local.active_len = 0u;
}

void q4_suffix_tree_extend_prompt(q4_suffix_tree_t *st,
                                  const int32_t *tokens,
                                  size_t n_tokens) {
    q4_suffix_tree_extend_prompt_freelong(st, tokens, n_tokens, NULL, 0u);
}

void q4_suffix_tree_bind_long_prompt(q4_suffix_tree_t *st,
                                     const int32_t *prompt_tokens,
                                     size_t n_prompt) {
    if (!st) return;
    st_anchor_clear(st);
    const size_t max_direct = (size_t)ST_LOCAL_TOK_CAP - 1024u;
    if (!prompt_tokens || n_prompt <= max_direct || !st->anchor_hash || !st->anchor_pos) {
        return;
    }

    uint32_t stride = (uint32_t)((n_prompt + (size_t)ST_ANCHOR_MAX_USED - 1u) / (size_t)ST_ANCHOR_MAX_USED);
    if (stride < 2u) stride = 2u;
    st->prompt_ref     = prompt_tokens;
    st->prompt_ref_len = n_prompt;
    st->anchor_stride  = stride;

    const uint32_t mask = ST_ANCHOR_HT_CAP - 1u;
    for (size_t p = 0u; p + 4u < n_prompt && st->anchor_used < ST_ANCHOR_MAX_USED; p += (size_t)stride) {
        const uint32_t h = st_hash3(prompt_tokens[p], prompt_tokens[p + 1u], prompt_tokens[p + 2u]);
        uint32_t idx     = h & mask;
        uint32_t dup_cnt = 0u;
        for (uint32_t probe = 0u; probe < ST_ANCHOR_HT_CAP; probe++) {
            const uint32_t eh = st->anchor_hash[idx];
            if (eh == ST_ANCHOR_EMPTY) {
                st->anchor_hash[idx] = h;
                st->anchor_pos[idx]  = (uint32_t)p;
                st->anchor_used++;
                break;
            }
            if (eh == h) {
                dup_cnt++;
                if (dup_cnt >= 4u) break; /* bound chain length on repetitive tokens */
            }
            idx = (idx + 1u) & mask;
        }
    }
}

void q4_suffix_tree_unbind_long_prompt(q4_suffix_tree_t *st) {
    if (!st) return;
    st_anchor_clear(st);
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

    q4_suffix_draft_t d_loc, d_glb, d_anc;
    bool ok_loc = st_trie_speculate(&st->local, ctx, ctx_len, max_draft,
                                    factor, offset, min_prob, use_tree, &d_loc);
    bool ok_glb = st_trie_speculate(&st->global, ctx, ctx_len, max_draft,
                                    factor, offset, min_prob, use_tree, &d_glb);
    bool ok_anc = st_anchor_speculate(st, ctx, ctx_len, max_draft, &d_anc);
    if (!ok_loc && !ok_glb && !ok_anc) return false;

    /* Pick highest expected-token score across Local, Global, and FreeLong 128K Anchor Index.
     * Prefer Local on ties, else Global, else Anchor when strictly higher score. */
    int winner = 0; /* 1=local, 2=global, 3=anchor */
    float best_sc = -1.0f;
    if (ok_loc) {
        winner  = 1;
        best_sc = d_loc.score;
    }
    if (ok_glb && d_glb.score > best_sc) {
        winner  = 2;
        best_sc = d_glb.score;
    }
    if (ok_anc && d_anc.score > best_sc) {
        winner  = 3;
    }

    if (winner == 3) {
        *out             = d_anc;
        out->from_anchor = true;
        st->anchor_wins++;
    } else if (winner == 2) {
        *out             = d_glb;
        out->from_global = true;
        st->global_wins++;
    } else {
        *out = d_loc;
        st->local_wins++;
    }
    return true;
}

/* ---- DraftBridge (arXiv:2612.23924) Neural-Suffix K<=8 Tree Merger ---- */

typedef struct st_db_heap_item {
    float    prob;
    uint32_t seq;
    uint8_t  pool_id;
} st_db_heap_item_t;

static inline bool st_db_heap_higher(const st_db_heap_item_t *a, const st_db_heap_item_t *b) {
    if (a->prob != b->prob) return a->prob > b->prob;
    return a->seq < b->seq;
}

static void st_db_heap_push(st_db_heap_item_t *heap, uint32_t *io_len, st_db_heap_item_t item) {
    if (*io_len >= ST_DB_POOL_CAP) return;
    uint32_t i = (*io_len)++;
    heap[i] = item;
    while (i > 0u) {
        uint32_t p = (i - 1u) >> 1;
        if (!st_db_heap_higher(&heap[i], &heap[p])) break;
        st_db_heap_item_t tmp = heap[p];
        heap[p] = heap[i];
        heap[i] = tmp;
        i = p;
    }
}

static st_db_heap_item_t st_db_heap_pop(st_db_heap_item_t *heap, uint32_t *io_len) {
    st_db_heap_item_t top = heap[0];
    uint32_t n = --(*io_len);
    if (n > 0u) {
        heap[0] = heap[n];
        uint32_t i = 0u;
        for (;;) {
            uint32_t l = (i << 1) + 1u;
            uint32_t r = l + 1u;
            uint32_t b = i;
            if (l < n && st_db_heap_higher(&heap[l], &heap[b])) b = l;
            if (r < n && st_db_heap_higher(&heap[r], &heap[b])) b = r;
            if (b == i) break;
            st_db_heap_item_t tmp = heap[i];
            heap[i] = heap[b];
            heap[b] = tmp;
            i = b;
        }
    }
    return top;
}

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
                                         q4_draftbridge_tree_t *out) {
    if (!out) return false;
    memset(out, 0, sizeof(*out));
    if (!st || !hist || hist_len == 0u || !df_tokens || !df_parent || !df_probs ||
        df_n == 0u || max_draft == 0u || vocab_size == 0u) {
        return false;
    }
    if (df_n > Q4_SUFFIX_TREE_MAX_DRAFT)      df_n      = Q4_SUFFIX_TREE_MAX_DRAFT;
    if (max_draft > Q4_SUFFIX_TREE_MAX_DRAFT) max_draft = Q4_SUFFIX_TREE_MAX_DRAFT;

    int32_t pool_tok[ST_DB_POOL_CAP];
    int8_t  pool_par[ST_DB_POOL_CAP];
    float   pool_prob[ST_DB_POOL_CAP];
    uint8_t pool_is_br[ST_DB_POOL_CAP];
    uint8_t pool_dep[ST_DB_POOL_CAP];
    uint32_t pool_n = 0u;

    /* Seed unified candidate pool with valid DFlash-2 draft nodes */
    int8_t df_to_pool[Q4_SUFFIX_TREE_MAX_DRAFT];
    for (uint32_t i = 0u; i < df_n; i++) {
        df_to_pool[i] = -1;
        int32_t tk = df_tokens[i];
        int8_t  pr = df_parent[i];
        float   pb = df_probs[i];
        if (tk < 0 || (uint32_t)tk >= vocab_size || !isfinite(pb) || pb <= 0.0f) continue;
        if (pr < -1 || pr >= (int8_t)i) continue;
        int8_t mapped_par = -1;
        if (pr >= 0) {
            mapped_par = df_to_pool[(uint32_t)pr];
            if (mapped_par < 0) continue;
        }
        const uint8_t dep = (mapped_par < 0) ? 1u : (uint8_t)(pool_dep[(uint32_t)mapped_par] + 1u);
        if (dep > max_draft) continue;
        if (pb > 1.0f) pb = 1.0f;
        if (mapped_par >= 0 && pb > pool_prob[(uint32_t)mapped_par]) {
            pb = pool_prob[(uint32_t)mapped_par];
        }
        /* Deduplicate identical (parent, token) edges even in malformed DFlash-2 inputs */
        int dup_df = -1;
        for (uint32_t e = 0u; e < pool_n; e++) {
            if (pool_par[e] == mapped_par && pool_tok[e] == tk) {
                dup_df = (int)e;
                break;
            }
        }
        if (dup_df >= 0) {
            if (pb > pool_prob[dup_df]) pool_prob[dup_df] = pb;
            df_to_pool[i] = (int8_t)dup_df;
            continue;
        }
        uint32_t pid     = pool_n++;
        pool_tok[pid]    = tk;
        pool_par[pid]    = mapped_par;
        pool_prob[pid]   = pb;
        pool_is_br[pid]  = 0u;
        pool_dep[pid]    = dep;
        df_to_pool[i]    = (int8_t)pid;
    }
    if (pool_n == 0u) return false;
    const uint32_t df_pool_n = pool_n;

    /* Extract highest-probability primary spine prefix (up to depth 3) of DFlash-2 tree */
    uint32_t spine[3];
    uint32_t spine_len = 0u;
    int8_t   want_par  = -1;
    while (spine_len < 3u) {
        int   best_i = -1;
        float best_p = -1.0f;
        for (uint32_t i = 0u; i < df_pool_n; i++) {
            if (pool_par[i] == want_par && pool_prob[i] > best_p) {
                best_p = pool_prob[i];
                best_i = (int)i;
            }
        }
        if (best_i < 0) break;
        spine[spine_len++] = (uint32_t)best_i;
        want_par = (int8_t)best_i;
    }
    if (spine_len == 0u) return false;

    bool any_bridge_cand = false;
    for (uint32_t plen = 1u; plen <= spine_len; plen++) {
        const uint32_t anchor_pid  = spine[plen - 1u];
        const float    anchor_prob = pool_prob[anchor_pid];
        if (anchor_prob < 0.20f) break;
        if (plen >= max_draft)   break;
        const uint32_t rem_cap = max_draft - plen;

        /* Build bridged context tail = [hist_tail .. df_spine[0..plen-1]] on stack */
        int32_t bctx[Q4_SUFFIX_TREE_MAX_DEPTH];
        size_t max_h = (size_t)Q4_SUFFIX_TREE_MAX_DEPTH - 1u - (size_t)plen;
        size_t h_take = (hist_len > max_h) ? max_h : hist_len;
        if (h_take > 0u) {
            memcpy(bctx, hist + (hist_len - h_take), h_take * sizeof(int32_t));
        }
        for (uint32_t k = 0u; k < plen; k++) {
            bctx[h_take + (size_t)k] = pool_tok[spine[k]];
        }
        const size_t bctx_len = h_take + (size_t)plen;

        q4_suffix_draft_t sd;
        if (!q4_suffix_tree_speculate(st, bctx, bctx_len, rem_cap,
                                      Q4_SUFFIX_TREE_DEFAULT_FACTOR,
                                      Q4_SUFFIX_TREE_DEFAULT_OFFSET,
                                      0.15f, allow_tree, &sd)) {
            continue;
        }
        /* Anti-noise guard: reject 1-off short local matches (ml < 4, count < 2, !global)
         * so cold single-turn generations never evict valid DFlash-2 spine tokens. */
        if (sd.match_len < 4u &&
            !(sd.match_len >= 3u && (sd.match_count >= 2u || sd.from_global))) {
            continue;
        }
        const float br_base = (sd.match_count >= 2u || sd.from_global) ? 0.92f
                            : ((sd.match_len >= 6u) ? 0.88f : 0.65f);
        const bool  br_damp = (sd.match_count < 2u && !sd.from_global && !sd.from_anchor);

        int8_t sd_to_pool[Q4_SUFFIX_TREE_MAX_DRAFT];
        for (uint32_t j = 0u; j < sd.n_draft; j++) {
            sd_to_pool[j] = -1;
            const int32_t tk = sd.tokens[j];
            if (tk < 0 || (uint32_t)tk >= vocab_size) continue;
            int8_t p_pool = -1;
            if (sd.parent[j] < 0) {
                p_pool = (int8_t)anchor_pid;
            } else if ((uint32_t)sd.parent[j] < j) {
                p_pool = sd_to_pool[(uint32_t)sd.parent[j]];
                if (p_pool < 0) continue;
            } else {
                continue;
            }
            const uint8_t dep = (uint8_t)(pool_dep[(uint32_t)p_pool] + 1u);
            if (dep > max_draft) continue;
            float p_br = anchor_prob * sd.probs[j] * br_base;
            if (br_damp && sd.depth[j] > 1u) {
                for (uint32_t dk = 1u; dk < sd.depth[j]; dk++) p_br *= 0.90f;
            }
            if (!isfinite(p_br) || p_br <= 0.0f) continue;

            /* Deduplicate identical (parent, token) edge by taking max probability */
            int existing = -1;
            for (uint32_t e = 0u; e < pool_n; e++) {
                if (pool_par[e] == p_pool && pool_tok[e] == tk) {
                    existing = (int)e;
                    break;
                }
            }
            if (existing >= 0) {
                if (p_br > pool_prob[existing]) pool_prob[existing] = p_br;
                sd_to_pool[j] = (int8_t)existing;
            } else if (pool_n < ST_DB_POOL_CAP) {
                uint32_t nid    = pool_n++;
                pool_tok[nid]   = tk;
                pool_par[nid]   = p_pool;
                pool_prob[nid]  = p_br;
                pool_is_br[nid] = 1u;
                pool_dep[nid]   = dep;
                sd_to_pool[j]   = (int8_t)nid;
                any_bridge_cand = true;
            }
        }
    }

    if (!any_bridge_cand) return false;

    if (!allow_tree) {
        /* Linear-only mode (exact DP on rooted forest, 0 heap allocs):
         * pick the single highest-EV root-to-leaf path of length <= max_draft so
         * sibling forks NEVER displace tail nodes of DFlash-2's linear draft! */
        float   best_ev[ST_DB_POOL_CAP];
        int8_t  best_ch[ST_DB_POOL_CAP];
        uint8_t best_len[ST_DB_POOL_CAP];

        for (int32_t i = (int32_t)pool_n - 1; i >= 0; i--) {
            best_ev[i]  = pool_prob[i];
            best_ch[i]  = -1;
            best_len[i] = 1u;
            for (uint32_t c = (uint32_t)i + 1u; c < pool_n; c++) {
                if (pool_par[c] != (int8_t)i) continue;
                const float cand_ev = pool_prob[i] + best_ev[c];
                const uint8_t cand_len = (uint8_t)(1u + best_len[c]);
                if (cand_ev > best_ev[i] ||
                    (cand_ev == best_ev[i] && cand_len > best_len[i])) {
                    best_ev[i]  = cand_ev;
                    best_ch[i]  = (int8_t)c;
                    best_len[i] = cand_len;
                }
            }
        }

        int     best_root = -1;
        float   best_root_ev = -1.0f;
        uint8_t best_root_len = 0u;
        for (uint32_t i = 0u; i < pool_n; i++) {
            if (pool_par[i] != -1) continue;
            if (best_root < 0 || best_ev[i] > best_root_ev ||
                (best_ev[i] == best_root_ev && best_len[i] > best_root_len)) {
                best_root     = (int)i;
                best_root_ev  = best_ev[i];
                best_root_len = best_len[i];
            }
        }
        if (best_root < 0) return false;

        float    score    = 0.0f;
        uint32_t br_nodes = 0u;
        int32_t  cur      = best_root;
        while (cur >= 0 && out->n_draft < max_draft) {
            const uint32_t oid = out->n_draft++;
            out->tokens[oid]   = pool_tok[cur];
            out->parent[oid]   = (int8_t)((int32_t)oid - 1);
            out->depth[oid]    = (uint8_t)(oid + 1u);
            out->probs[oid]    = pool_prob[cur];
            score += pool_prob[cur];
            if (pool_is_br[cur]) br_nodes++;
            cur = best_ch[cur];
        }
        if (br_nodes == 0u) {
            memset(out, 0, sizeof(*out));
            return false;
        }
        out->score          = score;
        out->is_tree        = false;
        out->bridge_nodes   = br_nodes;
        out->bridge_applied = true;
        st->draftbridge_merges++;
        return true;
    }

    /* Best-first ancestor-closed selection of top `max_draft` nodes from unified pool */
    st_db_heap_item_t heap[ST_DB_POOL_CAP];
    uint32_t heap_len = 0u;
    uint32_t seq      = 0u;
    int8_t   pool_to_out[ST_DB_POOL_CAP];
    memset(pool_to_out, -1, sizeof(pool_to_out));
    uint8_t  out_deg[Q4_SUFFIX_TREE_MAX_DRAFT + 1u];
    memset(out_deg, 0, sizeof(out_deg));

    for (uint32_t i = 0u; i < pool_n; i++) {
        if (pool_par[i] == -1) {
            st_db_heap_item_t it = { pool_prob[i], seq++, (uint8_t)i };
            st_db_heap_push(heap, &heap_len, it);
        }
    }

    float    score    = 0.0f;
    uint32_t br_nodes = 0u;
    while (out->n_draft < max_draft && heap_len > 0u) {
        st_db_heap_item_t it = st_db_heap_pop(heap, &heap_len);
        const uint32_t pid   = (uint32_t)it.pool_id;
        const int8_t   ppar  = pool_par[pid];
        const int8_t   opar  = (ppar < 0) ? -1 : pool_to_out[(uint32_t)ppar];
        if (ppar >= 0 && opar < 0) continue;

        const uint32_t oid  = out->n_draft++;
        pool_to_out[pid]    = (int8_t)oid;
        out->tokens[oid]    = pool_tok[pid];
        out->parent[oid]    = opar;
        out->depth[oid]     = (opar < 0) ? 1u : (uint8_t)(out->depth[(uint32_t)opar] + 1u);
        out->probs[oid]     = it.prob;
        score += it.prob;
        out_deg[(uint32_t)(opar + 1)]++;
        if (pool_is_br[pid]) br_nodes++;

        for (uint32_t c = 0u; c < pool_n; c++) {
            if (pool_par[c] == (int8_t)pid) {
                st_db_heap_item_t ch = { pool_prob[c], seq++, (uint8_t)c };
                st_db_heap_push(heap, &heap_len, ch);
            }
        }
    }

    bool has_fork = false;
    for (uint32_t i = 0u; i <= out->n_draft; i++) {
        if (out_deg[i] >= 2u) { has_fork = true; break; }
    }
    out->score          = score;
    out->is_tree        = has_fork;
    out->bridge_nodes   = br_nodes;
    out->bridge_applied = (br_nodes > 0u);
    if (out->bridge_applied) st->draftbridge_merges++;
    return out->bridge_applied;
}

bool q4_suffix_tree_draftbridge_merge(q4_suffix_tree_t *st,
                                      const int32_t *hist,
                                      size_t hist_len,
                                      const int32_t *df_tokens,
                                      const int8_t *df_parent,
                                      const float *df_probs,
                                      uint32_t df_n,
                                      uint32_t max_draft,
                                      uint32_t vocab_size,
                                      q4_draftbridge_tree_t *out) {
    return q4_suffix_tree_draftbridge_merge_ex(st, hist, hist_len,
                                               df_tokens, df_parent, df_probs,
                                               df_n, max_draft, vocab_size,
                                               true, out);
}

int q4_draftbridge_to_astra_nodes(int32_t anchor_tok,
                                  const q4_draftbridge_tree_t *bridge,
                                  int32_t *out_tokens,
                                  uint8_t *out_parent,
                                  uint8_t *out_depth,
                                  uint32_t max_nodes,
                                  uint32_t *out_k) {
    if (!bridge || !out_tokens || !out_parent || !out_depth || !out_k || max_nodes < 2u) {
        return -1;
    }
    if (bridge->n_draft == 0u || bridge->n_draft > Q4_SUFFIX_TREE_MAX_DRAFT) return -1;

    uint32_t k = 1u + bridge->n_draft;
    if (k > max_nodes) k = max_nodes;

    out_tokens[0] = anchor_tok;
    out_parent[0] = 0xFFu;
    out_depth[0]  = 0u;
    for (uint32_t i = 0u; i < k - 1u; i++) {
        int8_t p = bridge->parent[i];
        if (p < -1 || p >= (int8_t)i) return -1;
        uint8_t par1 = (p < 0) ? 0u : (uint8_t)(p + 1);
        out_tokens[1u + i] = bridge->tokens[i];
        out_parent[1u + i] = par1;
        out_depth[1u + i]  = (uint8_t)(out_depth[par1] + 1u);
    }
    *out_k = k;
    return 0;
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

    /* Cold single-turn neural-hot guard: 1-off or short local matches (count < 2 or ml < 6)
     * produce inflated leaf probs=1.0 and can reject early, triggering DFlash-2 KV catch-up.
     * Require BOTH a long verbatim match (ml >= 6) AND repeated/cross-turn/FreeLong-anchor
     * provenance (from_global || match_count >= 2 || from_anchor) before standalone suffix
     * replacement; shorter/1-off prefixes instead extend DFlash-2 losslessly via DraftBridge. */
    if (draft->match_len < 6u ||
        !(draft->from_global || draft->match_count >= 2u || draft->from_anchor)) {
        return false;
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
    out->alloc_bytes            = st->alloc_bytes;
    out->local_nodes            = st->local.node_len;
    out->local_max_nodes        = st->local.max_nodes;
    out->local_tokens           = st->local.tok_len;
    out->local_rotations        = st->local.rotations;
    out->global_nodes           = st->global.node_len;
    out->global_max_nodes       = st->global.max_nodes;
    out->global_tokens          = st->global.tok_len;
    out->global_rotations       = st->global.rotations;
    out->turn_count             = st->turn_count;
    out->local_wins             = st->local_wins;
    out->global_wins            = st->global_wins;
    out->anchor_wins            = st->anchor_wins;
    out->draftbridge_merges     = st->draftbridge_merges;
    out->freelong_spans_indexed = st->freelong_spans_indexed;
    out->anchor_stride          = st->anchor_stride;
    out->anchor_used            = st->anchor_used;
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
    if (!st->anchor_hash || !st->anchor_pos) return false;
    if (st->anchor_used > ST_ANCHOR_MAX_USED) return false;
    uint32_t occ = 0u;
    for (uint32_t i = 0u; i < ST_ANCHOR_HT_CAP; i++) {
        if (st->anchor_hash[i] != ST_ANCHOR_EMPTY) {
            occ++;
            if (!st->prompt_ref || (size_t)st->anchor_pos[i] + 3u >= st->prompt_ref_len) {
                return false;
            }
        }
    }
    if (occ != st->anchor_used) return false;
    return st_trie_verify_integrity(&st->local) && st_trie_verify_integrity(&st->global);
}
