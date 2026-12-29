/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_token_recycling.c - Clean-Room Static 512 KiB L2-Resident Target-Logit
 *                        Adjacency Matrix (Token Recycling, arXiv:2408.08696)
 *
 * Zero external dependencies, strict ISO C11, zero hot-loop allocations,
 * zero static mutable scratch buffers (100% multi-session reentrant).
 */
#include "q4_token_recycling.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Rank-decay priors for recycled target top-6 successors (sum = 1.00f).
 * Rank 0 reflects the target's top-1 argmax transition; ranks 1..5 reflect
 * runner-up target logit transitions observed during prior verify passes. */
static const float k_trec_rank_prior[Q4_TREC_TOP_K] = {
    0.58f, 0.20f, 0.10f, 0.06f, 0.035f, 0.025f
};

/* Fork-agreement multiplicative boost factors when a neural draft child under
 * a forked parent matches target adjacency rank 0..5. */
static const float k_trec_fork_boost[Q4_TREC_TOP_K] = {
    1.35f, 1.22f, 1.14f, 1.08f, 1.04f, 1.02f
};

static inline uint32_t trec_hash_tok(int32_t tok) {
    uint32_t x = (uint32_t)tok;
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

static inline uint32_t trec_set_base(int32_t tok) {
    /* Align to 4-way set boundary so each set occupies 4 contiguous slots (128 B). */
    return (trec_hash_tok(tok) & Q4_TREC_TABLE_MASK) & ~(Q4_TREC_ASSOC_WAYS - 1u);
}

static inline bool trec_tok_valid(int32_t tok, uint32_t vocab_size) {
    if (tok < 0) return false;
    if (vocab_size > 0u && (uint32_t)tok >= vocab_size) return false;
    return true;
}

static inline float trec_clamp_prob(float p) {
    if (!isfinite(p) || p < 0.0f) return 0.0f;
    if (p > 1.0f) return 1.0f;
    return p;
}

static q4_trec_slot_t *trec_find_slot(q4_token_recycling_t *tr, int32_t key_tok) {
    const uint32_t base = trec_set_base(key_tok);
    for (uint32_t w = 0u; w < Q4_TREC_ASSOC_WAYS; w++) {
        q4_trec_slot_t *s = &tr->slots[base + w];
        if (s->key_tok == key_tok) return s;
    }
    return NULL;
}

static q4_trec_slot_t *trec_find_or_alloc_slot(q4_token_recycling_t *tr, int32_t key_tok) {
    const uint32_t base = trec_set_base(key_tok);
    q4_trec_slot_t *empty_slot  = NULL;
    q4_trec_slot_t *oldest_slot = &tr->slots[base];
    uint32_t oldest_age = 0u;
    const uint32_t now = ++tr->clock_stamp;

    for (uint32_t w = 0u; w < Q4_TREC_ASSOC_WAYS; w++) {
        q4_trec_slot_t *s = &tr->slots[base + w];
        if (s->key_tok == key_tok) {
            s->stamp = now;
            return s;
        }
        if (s->key_tok == Q4_TREC_EMPTY_TOK) {
            if (!empty_slot) empty_slot = s;
        } else {
            const uint32_t age = now - s->stamp;
            if (age >= oldest_age) {
                oldest_age  = age;
                oldest_slot = s;
            }
        }
    }

    q4_trec_slot_t *dst = empty_slot ? empty_slot : oldest_slot;
    if (empty_slot) {
        tr->occupied_slots++;
    } else {
        tr->evictions++;
    }
    dst->key_tok = key_tok;
    dst->stamp   = now;
    for (uint32_t k = 0u; k < Q4_TREC_TOP_K; k++) {
        dst->next_tok[k] = Q4_TREC_EMPTY_TOK;
    }
    return dst;
}

/* =========================================================================
 * Environment Helpers (Cold-Path Only)
 * ========================================================================= */

bool q4_token_recycling_parse_env_val(const char *val) {
    if (!val || !val[0]) return true; /* default: enabled */
    if (strcmp(val, "0") == 0 ||
        strcmp(val, "off") == 0 || strcmp(val, "OFF") == 0 ||
        strcmp(val, "false") == 0 || strcmp(val, "FALSE") == 0 ||
        strcmp(val, "no") == 0 || strcmp(val, "NO") == 0) {
        return false;
    }
    return true;
}

bool q4_token_recycling_env_enabled(void) {
    return q4_token_recycling_parse_env_val(getenv("Q4_TOKEN_RECYCLING"));
}

/* =========================================================================
 * Lifecycle & Introspection
 * ========================================================================= */

void q4_token_recycling_init(q4_token_recycling_t *tr) {
    if (!tr) return;
    q4_token_recycling_reset(tr);
}

void q4_token_recycling_reset(q4_token_recycling_t *tr) {
    if (!tr) return;
    memset(tr, 0, sizeof(*tr));
    for (uint32_t i = 0u; i < Q4_TREC_TABLE_CAP; i++) {
        tr->slots[i].key_tok = Q4_TREC_EMPTY_TOK;
        for (uint32_t k = 0u; k < Q4_TREC_TOP_K; k++) {
            tr->slots[i].next_tok[k] = Q4_TREC_EMPTY_TOK;
        }
    }
}

void q4_token_recycling_begin_turn(q4_token_recycling_t *tr) {
    /* Preserve cross-turn learned target adjacency matrix across multi-turn chat;
     * session isolation calls q4_token_recycling_reset(). */
    (void)tr;
}

q4_token_recycling_t *q4_token_recycling_create(void) {
    q4_token_recycling_t *tr = (q4_token_recycling_t *)malloc(sizeof(*tr));
    if (!tr) return NULL;
    q4_token_recycling_init(tr);
    return tr;
}

void q4_token_recycling_destroy(q4_token_recycling_t *tr) {
    free(tr);
}

size_t q4_token_recycling_table_bytes(void) {
    return (size_t)Q4_TREC_TABLE_BYTES;
}

size_t q4_token_recycling_total_bytes(void) {
    return sizeof(q4_token_recycling_t);
}

void q4_token_recycling_get_stats(const q4_token_recycling_t *tr, q4_trec_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->table_bytes = (size_t)Q4_TREC_TABLE_BYTES;
    out->total_bytes = sizeof(q4_token_recycling_t);
    if (!tr) return;
    out->occupied_slots     = tr->occupied_slots;
    out->prompt_transitions = tr->prompt_transitions;
    out->verify_updates     = tr->verify_updates;
    out->rejected_updates   = tr->rejected_updates;
    out->evictions          = tr->evictions;
    out->lookups            = tr->lookups;
    out->lookup_hits        = tr->lookup_hits;
    out->draft_calls        = tr->draft_calls;
    out->draft_hits         = tr->draft_hits;
    out->fork_reanchors     = tr->fork_reanchors;
    out->fork_nodes_added   = tr->fork_nodes_added;
}

bool q4_token_recycling_verify_integrity(const q4_token_recycling_t *tr) {
    if (!tr) return false;
    uint32_t occ = 0u;
    for (uint32_t set = 0u; set < Q4_TREC_TABLE_CAP; set += Q4_TREC_ASSOC_WAYS) {
        for (uint32_t w = 0u; w < Q4_TREC_ASSOC_WAYS; w++) {
            const q4_trec_slot_t *s = &tr->slots[set + w];
            if (s->key_tok == Q4_TREC_EMPTY_TOK) continue;
            if (s->key_tok < 0) return false;
            if (trec_set_base(s->key_tok) != set) return false;
            /* No duplicate keys inside the same 4-way set */
            for (uint32_t w0 = 0u; w0 < w; w0++) {
                if (tr->slots[set + w0].key_tok == s->key_tok) return false;
            }
            /* Compact non-empty next_tok[] prefix with no duplicate successors */
            bool seen_empty = false;
            for (uint32_t k = 0u; k < Q4_TREC_TOP_K; k++) {
                const int32_t nt = s->next_tok[k];
                if (nt == Q4_TREC_EMPTY_TOK) {
                    seen_empty = true;
                    continue;
                }
                if (seen_empty || nt < 0) return false;
                for (uint32_t k0 = 0u; k0 < k; k0++) {
                    if (s->next_tok[k0] == nt) return false;
                }
            }
            occ++;
        }
    }
    return (occ == tr->occupied_slots);
}

/* =========================================================================
 * Prefill Seeding & Target Verify Harvesting
 * ========================================================================= */

static void trec_merge_into_slot(q4_trec_slot_t *slot,
                                 const int32_t *fresh_toks,
                                 uint32_t n_fresh,
                                 uint32_t vocab_size) {
    int32_t merged[Q4_TREC_TOP_K];
    uint32_t m = 0u;

    /* 1. Place freshest target top-k tokens first (deduplicated, valid only) */
    for (uint32_t i = 0u; i < n_fresh && m < Q4_TREC_TOP_K; i++) {
        const int32_t tok = fresh_toks[i];
        if (!trec_tok_valid(tok, vocab_size)) continue;
        bool dup = false;
        for (uint32_t j = 0u; j < m; j++) {
            if (merged[j] == tok) { dup = true; break; }
        }
        if (!dup) merged[m++] = tok;
    }

    /* 2. Fill remaining tail slots from prior adjacency entries (deduplicated) */
    for (uint32_t i = 0u; i < Q4_TREC_TOP_K && m < Q4_TREC_TOP_K; i++) {
        const int32_t tok = slot->next_tok[i];
        if (tok == Q4_TREC_EMPTY_TOK) break;
        if (!trec_tok_valid(tok, vocab_size)) continue;
        bool dup = false;
        for (uint32_t j = 0u; j < m; j++) {
            if (merged[j] == tok) { dup = true; break; }
        }
        if (!dup) merged[m++] = tok;
    }

    for (uint32_t i = 0u; i < m; i++) {
        slot->next_tok[i] = merged[i];
    }
    for (uint32_t i = m; i < Q4_TREC_TOP_K; i++) {
        slot->next_tok[i] = Q4_TREC_EMPTY_TOK;
    }
}

uint32_t q4_token_recycling_seed_prompt(q4_token_recycling_t *tr,
                                        const int32_t *tokens,
                                        size_t n_tokens,
                                        uint32_t vocab_size) {
    if (!tr || !tokens || n_tokens < 2u) return 0u;
    uint32_t seeded = 0u;
    for (size_t i = 0u; i + 1u < n_tokens; i++) {
        const int32_t prev = tokens[i];
        const int32_t nxt  = tokens[i + 1u];
        if (!trec_tok_valid(prev, vocab_size) || !trec_tok_valid(nxt, vocab_size)) {
            continue;
        }
        q4_trec_slot_t *slot = trec_find_or_alloc_slot(tr, prev);
        trec_merge_into_slot(slot, &nxt, 1u, vocab_size);
        seeded++;
    }
    tr->prompt_transitions += (uint64_t)seeded;
    return seeded;
}

bool q4_token_recycling_update_topk(q4_token_recycling_t *tr,
                                    int32_t prev_tok,
                                    const int32_t *topk_next,
                                    uint32_t n_topk,
                                    uint32_t vocab_size,
                                    bool is_rejected_branch) {
    if (!tr || !topk_next || n_topk == 0u || !trec_tok_valid(prev_tok, vocab_size)) {
        return false;
    }
    /* Verify at least one valid successor exists before mutating/evicting a slot */
    bool has_valid = false;
    for (uint32_t i = 0u; i < n_topk; i++) {
        if (trec_tok_valid(topk_next[i], vocab_size)) {
            has_valid = true;
            break;
        }
    }
    if (!has_valid) return false;

    q4_trec_slot_t *slot = trec_find_or_alloc_slot(tr, prev_tok);
    trec_merge_into_slot(slot, topk_next, n_topk, vocab_size);
    tr->verify_updates++;
    if (is_rejected_branch) tr->rejected_updates++;
    return true;
}

uint32_t q4_token_recycling_observe_verify(q4_token_recycling_t *tr,
                                           const int32_t *node_tokens,
                                           const int32_t *target_topk,
                                           uint32_t k_nodes,
                                           uint32_t topk_k,
                                           uint32_t topk_stride,
                                           uint32_t accepted_mask,
                                           uint32_t vocab_size) {
    if (!tr || !node_tokens || !target_topk || k_nodes == 0u || topk_k == 0u) {
        return 0u;
    }
    const uint32_t eff_k = (k_nodes > Q4_TREC_MAX_NODES) ? Q4_TREC_MAX_NODES : k_nodes;
    const uint32_t eff_stride = (topk_stride >= topk_k) ? topk_stride : topk_k;
    uint32_t updated = 0u;

    /* Update rejected branches FIRST, then accepted nodes LAST so accepted-path
     * transitions take recency priority when two nodes share the same token ID! */
    for (uint32_t pass = 0u; pass < 2u; pass++) {
        for (uint32_t i = 0u; i < eff_k; i++) {
            const bool is_acc = (accepted_mask == 0u) || (((accepted_mask >> i) & 1u) != 0u);
            const bool is_rej = !is_acc;
            if ((pass == 0u && !is_rej) || (pass == 1u && is_rej)) continue;
            const int32_t *row = target_topk + (size_t)i * eff_stride;
            if (q4_token_recycling_update_topk(tr, node_tokens[i], row, topk_k,
                                               vocab_size, is_rej)) {
                updated++;
            }
        }
    }
    return updated;
}

bool q4_token_recycling_observe_logits_row(q4_token_recycling_t *tr,
                                           int32_t prev_tok,
                                           const float *logits,
                                           uint32_t vocab_size,
                                           bool is_rejected_branch) {
    if (!tr || !logits || vocab_size == 0u || !trec_tok_valid(prev_tok, vocab_size)) {
        return false;
    }
    float   top_v[Q4_TREC_TOP_K];
    int32_t top_i[Q4_TREC_TOP_K];
    uint32_t count = 0u;
    for (uint32_t k = 0u; k < Q4_TREC_TOP_K; k++) {
        top_v[k] = -FLT_MAX;
        top_i[k] = Q4_TREC_EMPTY_TOK;
    }

    for (uint32_t v = 0u; v < vocab_size; v++) {
        const float val = logits[v];
        if (!isfinite(val)) continue;
        if (count == Q4_TREC_TOP_K && val <= top_v[Q4_TREC_TOP_K - 1u]) continue;
        uint32_t pos = count;
        if (pos == Q4_TREC_TOP_K) pos = Q4_TREC_TOP_K - 1u;
        else count++;
        while (pos > 0u && val > top_v[pos - 1u]) {
            top_v[pos] = top_v[pos - 1u];
            top_i[pos] = top_i[pos - 1u];
            pos--;
        }
        top_v[pos] = val;
        top_i[pos] = (int32_t)v;
    }

    if (count == 0u) return false;
    return q4_token_recycling_update_topk(tr, prev_tok, top_i, count,
                                          vocab_size, is_rejected_branch);
}

uint32_t q4_token_recycling_lookup(q4_token_recycling_t *tr,
                                   int32_t key_tok,
                                   int32_t out_next[Q4_TREC_TOP_K]) {
    if (!out_next) return 0u;
    for (uint32_t k = 0u; k < Q4_TREC_TOP_K; k++) out_next[k] = Q4_TREC_EMPTY_TOK;
    if (!tr || key_tok < 0) return 0u;
    tr->lookups++;
    q4_trec_slot_t *s = trec_find_slot(tr, key_tok);
    if (!s) return 0u;
    uint32_t n = 0u;
    for (uint32_t k = 0u; k < Q4_TREC_TOP_K; k++) {
        if (s->next_tok[k] == Q4_TREC_EMPTY_TOK) break;
        out_next[n++] = s->next_tok[k];
    }
    if (n > 0u) {
        s->stamp = ++tr->clock_stamp;
        tr->lookup_hits++;
    }
    return n;
}

/* =========================================================================
 * k=0 Neural-Bypass BFS Draft Tree Builder (< 10 us CPU)
 * ========================================================================= */

typedef struct trec_front_item {
    float   reach_prob;
    int32_t token;
    int8_t  parent;   /* -1 = anchor, else 0..n_draft-1 */
    uint8_t depth;    /* 1..max_depth */
    uint8_t rank;     /* 0..Q4_TREC_TOP_K-1 */
    uint8_t used;
} trec_front_item_t;

bool q4_token_recycling_draft_tree(q4_token_recycling_t *tr,
                                   int32_t anchor_tok,
                                   uint32_t max_draft,
                                   uint32_t max_depth,
                                   uint32_t max_branch,
                                   uint32_t vocab_size,
                                   q4_trec_draft_t *out) {
    if (!out) return false;
    memset(out, 0, sizeof(*out));
    if (!tr || !trec_tok_valid(anchor_tok, vocab_size) || max_draft == 0u) {
        return false;
    }
    tr->draft_calls++;

    if (max_draft > Q4_TREC_MAX_DRAFT) max_draft = Q4_TREC_MAX_DRAFT;
    if (max_depth == 0u || max_depth > Q4_TREC_MAX_DEPTH) max_depth = Q4_TREC_MAX_DEPTH;
    if (max_branch == 0u) max_branch = 1u;
    if (max_branch > Q4_TREC_MAX_BRANCH) max_branch = Q4_TREC_MAX_BRANCH;

    /* Frontier capacity <= (1 + 15) * 4 = 64 entries on stack (1,024 B, 0 mallocs) */
    trec_front_item_t front[64];
    uint32_t n_front = 0u;
    uint8_t  child_cnt[Q4_TREC_MAX_NODES];
    memset(child_cnt, 0, sizeof(child_cnt));

    /* Expand root anchor into frontier */
    int32_t cands[Q4_TREC_TOP_K];
    uint32_t nc = q4_token_recycling_lookup(tr, anchor_tok, cands);
    if (nc == 0u) return false;
    if (nc > max_branch) nc = max_branch;

    for (uint32_t r = 0u; r < nc && n_front < 64u; r++) {
        if (!trec_tok_valid(cands[r], vocab_size)) continue;
        trec_front_item_t *fi = &front[n_front++];
        fi->reach_prob = k_trec_rank_prior[r];
        fi->token      = cands[r];
        fi->parent     = -1;
        fi->depth      = 1u;
        fi->rank       = (uint8_t)r;
        fi->used       = 0u;
    }

    while (out->n_draft < max_draft) {
        int best_i = -1;
        for (uint32_t i = 0u; i < n_front; i++) {
            if (front[i].used) continue;
            if (best_i < 0) {
                best_i = (int)i;
            } else {
                const trec_front_item_t *a = &front[i];
                const trec_front_item_t *b = &front[best_i];
                if (a->reach_prob > b->reach_prob ||
                    (a->reach_prob == b->reach_prob &&
                     (a->depth < b->depth ||
                      (a->depth == b->depth && a->rank < b->rank)))) {
                    best_i = (int)i;
                }
            }
        }
        if (best_i < 0) break;

        trec_front_item_t *pick = &front[best_i];
        pick->used = 1u;

        /* Enforce zero duplicate siblings under the same parent */
        bool dup_sib = false;
        for (uint32_t j = 0u; j < out->n_draft; j++) {
            if (out->parent[j] == pick->parent && out->tokens[j] == pick->token) {
                dup_sib = true;
                break;
            }
        }
        if (dup_sib) continue;

        const uint32_t idx = out->n_draft++;
        out->tokens[idx] = pick->token;
        out->parent[idx] = pick->parent;
        out->depth[idx]  = pick->depth;
        out->probs[idx]  = pick->reach_prob;
        out->score      += pick->reach_prob;
        if (pick->depth > out->max_depth_reached) out->max_depth_reached = pick->depth;

        const uint32_t p_slot = (pick->parent < 0) ? 0u : (uint32_t)(pick->parent + 1);
        if (p_slot < Q4_TREC_MAX_NODES) {
            child_cnt[p_slot]++;
            if (child_cnt[p_slot] >= 2u) out->is_tree = true;
        }

        if (out->n_draft < max_draft && pick->depth < max_depth) {
            uint32_t n_sub = q4_token_recycling_lookup(tr, pick->token, cands);
            /* Narrow branching at deeper levels to preserve spine depth within K<=15 */
            const uint32_t eff_b = (pick->depth >= 2u && max_branch > 2u) ? 2u : max_branch;
            if (n_sub > eff_b) n_sub = eff_b;
            for (uint32_t r = 0u; r < n_sub && n_front < 64u; r++) {
                if (!trec_tok_valid(cands[r], vocab_size)) continue;
                const float rp = pick->reach_prob * k_trec_rank_prior[r];
                if (rp < 0.02f) continue;
                trec_front_item_t *fi = &front[n_front++];
                fi->reach_prob = rp;
                fi->token      = cands[r];
                fi->parent     = (int8_t)idx;
                fi->depth      = (uint8_t)(pick->depth + 1u);
                fi->rank       = (uint8_t)r;
                fi->used       = 0u;
            }
        }
    }

    if (out->n_draft > 0u) {
        tr->draft_hits++;
        return true;
    }
    return false;
}

bool q4_token_recycling_should_admit_k0(const q4_trec_draft_t *draft,
                                        bool is_k0_bypass,
                                        bool ufs_spill,
                                        double cache_hit_pct) {
    if (!draft || !is_k0_bypass || draft->n_draft == 0u) return false;
    if (!isfinite(draft->score)) return false;
    if (ufs_spill && isfinite(cache_hit_pct) && cache_hit_pct >= 0.0 && cache_hit_pct < 85.0) {
        return draft->score >= Q4_TREC_K0_SCORE_GATE_SPILL;
    }
    return draft->score >= Q4_TREC_K0_SCORE_GATE_RAM;
}

int q4_token_recycling_to_astra_nodes(int32_t anchor_tok,
                                      const q4_trec_draft_t *draft,
                                      int32_t *out_tokens,
                                      uint8_t *out_parent,
                                      uint8_t *out_depth,
                                      uint32_t max_nodes,
                                      uint32_t *out_k) {
    if (out_k) *out_k = 0u;
    if (!draft || !out_tokens || !out_parent || !out_depth ||
        anchor_tok < 0 || max_nodes < 2u || draft->n_draft == 0u) {
        return -1;
    }
    const uint32_t lim = (max_nodes > Q4_TREC_MAX_NODES) ? Q4_TREC_MAX_NODES : max_nodes;
    const uint32_t n_copy = (draft->n_draft <= lim - 1u) ? draft->n_draft : (lim - 1u);

    out_tokens[0] = anchor_tok;
    out_parent[0] = Q4_TREC_NO_PARENT;
    out_depth[0]  = 0u;

    for (uint32_t i = 0u; i < n_copy; i++) {
        const int8_t p = draft->parent[i];
        if (p < -1 || p >= (int8_t)i) return -1;
        const uint8_t p_u8 = (p < 0) ? 0u : (uint8_t)(p + 1);
        const uint8_t dep  = (uint8_t)(out_depth[p_u8] + 1u);
        out_tokens[1u + i] = draft->tokens[i];
        out_parent[1u + i] = p_u8;
        out_depth[1u + i]  = dep;
    }
    if (out_k) *out_k = 1u + n_copy;
    return 0;
}

/* =========================================================================
 * DraftBridge Fork Re-Anchoring (Live Target-Logit Continuity at Forks)
 * ========================================================================= */

typedef struct trec_pool_node {
    int32_t  token;
    int8_t   parent;    /* -1 = anchor, else index in pool */
    uint8_t  depth;
    float    prob;
    bool     from_recycle;
    bool     boosted;
    bool     selected;
} trec_pool_node_t;

bool q4_token_recycling_reanchor_forks(q4_token_recycling_t *tr,
                                       int32_t anchor_tok,
                                       const int32_t *df_tokens,
                                       const int8_t *df_parent,
                                       const float *df_probs,
                                       uint32_t df_n,
                                       uint32_t max_draft,
                                       uint32_t vocab_size,
                                       float min_displace_prob,
                                       q4_trec_reanchor_out_t *out) {
    if (!out) return false;
    memset(out, 0, sizeof(*out));
    if (!tr || !df_tokens || !df_parent || !df_probs ||
        df_n == 0u || max_draft == 0u || !trec_tok_valid(anchor_tok, vocab_size)) {
        return false;
    }
    if (df_n > Q4_TREC_MAX_DRAFT) df_n = Q4_TREC_MAX_DRAFT;
    if (max_draft > Q4_TREC_MAX_DRAFT) max_draft = Q4_TREC_MAX_DRAFT;
    if (!isfinite(min_displace_prob) || min_displace_prob < 0.0f) min_displace_prob = 0.0f;

    /* Validate input ancestor-closed tree & count direct children per parent */
    uint8_t orig_children[Q4_TREC_MAX_NODES];
    memset(orig_children, 0, sizeof(orig_children));
    uint8_t orig_depth[Q4_TREC_MAX_DRAFT];
    bool    is_fork_branch[Q4_TREC_MAX_DRAFT];
    memset(is_fork_branch, 0, sizeof(is_fork_branch));

    for (uint32_t i = 0u; i < df_n; i++) {
        const int8_t p = df_parent[i];
        if (p < -1 || p >= (int8_t)i || !trec_tok_valid(df_tokens[i], vocab_size)) {
            return false;
        }
        /* Reject duplicate siblings under the same parent fail-closed */
        for (uint32_t j = 0u; j < i; j++) {
            if (df_parent[j] == p && df_tokens[j] == df_tokens[i]) {
                return false;
            }
        }
        orig_depth[i] = (p < 0) ? 1u : (uint8_t)(orig_depth[(uint32_t)p] + 1u);
        const uint32_t ps = (p < 0) ? 0u : (uint32_t)(p + 1);
        orig_children[ps]++;
        /* Node belongs to a forked branch if it is a non-first sibling OR descends from one */
        if (orig_children[ps] >= 2u || (p >= 0 && is_fork_branch[(uint32_t)p])) {
            is_fork_branch[i] = true;
        }
    }

    /* Candidate pool: original df_n (<=15) + up to 2 recycled children per forked node (<=48) */
    trec_pool_node_t pool[64];
    uint32_t n_pool = 0u;

    /* 1. Copy original neural nodes into pool, boosting forked children confirmed by adj */
    for (uint32_t i = 0u; i < df_n; i++) {
        const int8_t p = df_parent[i];
        const int32_t parent_tok = (p < 0) ? anchor_tok : df_tokens[(uint32_t)p];
        float prob = trec_clamp_prob(df_probs[i]);
        bool boosted = false;

        if (is_fork_branch[i]) {
            int32_t adj[Q4_TREC_TOP_K];
            const uint32_t na = q4_token_recycling_lookup(tr, parent_tok, adj);
            for (uint32_t r = 0u; r < na; r++) {
                if (adj[r] == df_tokens[i]) {
                    prob = prob * k_trec_fork_boost[r];
                    if (prob > 0.99f) prob = 0.99f;
                    boosted = true;
                    break;
                }
            }
        }

        trec_pool_node_t *pn = &pool[n_pool++];
        pn->token        = df_tokens[i];
        pn->parent       = p;
        pn->depth        = orig_depth[i];
        pn->prob         = prob;
        pn->from_recycle = false;
        pn->boosted      = boosted;
        pn->selected     = false;
    }

    /* 2. Re-anchor forked nodes with top-2 live target-recycled continuations */
    for (uint32_t i = 0u; i < df_n && n_pool < 64u; i++) {
        if (!is_fork_branch[i]) continue;
        if (pool[i].depth >= Q4_TREC_MAX_DEPTH) continue;

        int32_t adj[Q4_TREC_TOP_K];
        const uint32_t na = q4_token_recycling_lookup(tr, pool[i].token, adj);
        const uint32_t add_lim = (na < 2u) ? na : 2u;
        for (uint32_t r = 0u; r < add_lim && n_pool < 64u; r++) {
            const int32_t cand = adj[r];
            if (!trec_tok_valid(cand, vocab_size)) continue;
            /* Skip if already a child of node i in the neural draft */
            bool exists = false;
            for (uint32_t j = 0u; j < n_pool; j++) {
                if (pool[j].parent == (int8_t)i && pool[j].token == cand) {
                    exists = true;
                    break;
                }
            }
            if (exists) continue;
            const float rp = pool[i].prob * k_trec_rank_prior[r];
            if (rp <= min_displace_prob) continue;

            trec_pool_node_t *pn = &pool[n_pool++];
            pn->token        = cand;
            pn->parent       = (int8_t)i;
            pn->depth        = (uint8_t)(pool[i].depth + 1u);
            pn->prob         = rp;
            pn->from_recycle = true;
            pn->boosted      = false;
            pn->selected     = false;
        }
    }

    /* 3. Ancestor-closed greedy max-EV selection up to max_draft nodes */
    int8_t pool_to_out[64];
    for (uint32_t i = 0u; i < 64u; i++) pool_to_out[i] = -1;
    uint8_t out_children[Q4_TREC_MAX_NODES];
    memset(out_children, 0, sizeof(out_children));

    uint32_t boosted_cnt  = 0u;
    uint32_t injected_cnt = 0u;

    while (out->n_draft < max_draft) {
        int best_i = -1;
        for (uint32_t i = 0u; i < n_pool; i++) {
            if (pool[i].selected) continue;
            const int8_t p = pool[i].parent;
            if (p >= 0 && (!pool[(uint32_t)p].selected || pool_to_out[(uint32_t)p] < 0)) {
                continue; /* Parent must already be emitted into output */
            }
            if (best_i < 0) {
                best_i = (int)i;
            } else {
                const trec_pool_node_t *a = &pool[i];
                const trec_pool_node_t *b = &pool[best_i];
                if (a->prob > b->prob ||
                    (a->prob == b->prob &&
                     (!a->from_recycle && b->from_recycle))) {
                    best_i = (int)i;
                }
            }
        }
        if (best_i < 0) break;

        trec_pool_node_t *pick = &pool[best_i];
        pick->selected = true;

        const int8_t out_p = (pick->parent < 0) ? -1 : pool_to_out[(uint32_t)pick->parent];
        /* Guard duplicate siblings in final output */
        bool dup = false;
        for (uint32_t j = 0u; j < out->n_draft; j++) {
            if (out->parent[j] == out_p && out->tokens[j] == pick->token) {
                dup = true;
                break;
            }
        }
        if (dup) continue;

        const uint32_t oid = out->n_draft++;
        pool_to_out[(uint32_t)best_i] = (int8_t)oid;
        out->tokens[oid] = pick->token;
        out->parent[oid] = out_p;
        out->depth[oid]  = (out_p < 0) ? 1u : (uint8_t)(out->depth[(uint32_t)out_p] + 1u);
        out->probs[oid]  = pick->prob;
        out->score      += pick->prob;

        const uint32_t ps = (out_p < 0) ? 0u : (uint32_t)(out_p + 1);
        if (ps < Q4_TREC_MAX_NODES) {
            out_children[ps]++;
            if (out_children[ps] >= 2u) out->is_tree = true;
        }
        if (pick->boosted)      boosted_cnt++;
        if (pick->from_recycle) injected_cnt++;
    }

    out->nodes_boosted  = boosted_cnt;
    out->nodes_injected = injected_cnt;
    out->applied        = (boosted_cnt > 0u || injected_cnt > 0u);
    if (out->applied) {
        tr->fork_reanchors++;
        tr->fork_nodes_added += (uint64_t)(boosted_cnt + injected_cnt);
    }
    return out->applied;
}
