/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * q4_gdn_ckpt_ring.c - Clean-room 4-Slot Rolling Pre-<think> / T-4 GDN Checkpoint Ring
 */
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64

#include "q4_gdn_ckpt_ring.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

typedef struct ckpt_slot {
    bool               valid;
    bool               pinned;
    bool               dasc_compacted;
    q4_gdn_ckpt_kind_t kind;
    uint8_t            model_fp_sha256[32];
    uint64_t           owner_epoch;
    int32_t           *tokens;
    uint32_t           n_tokens;
    uint32_t           recommended_suffix_toks;
    uint64_t           tok_fnv64;
    uint64_t           gdn_state_fnv64;
    uint64_t           ram_bytes;
    uint64_t           dasc_saved_bytes;
    uint64_t           save_seq;
    q4_prefix_state_t  state;
} ckpt_slot_t;

struct q4_gdn_ckpt_ring {
    pthread_mutex_t         mu;
    q4_gdn_ckpt_ring_cfg_t  cfg;
    bool                    has_dasc_profile;
    q4_dasc_profile_t       dasc_profile;
    ckpt_slot_t             slots[Q4_GDN_CKPT_MAX_SLOTS];
    uint64_t                next_save_seq;
    q4_gdn_ckpt_ring_stats_t stats;
};

static uint64_t ckpt_fnv1a_bytes(const void *data, size_t n) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0u; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t ckpt_state_bytes(const q4_prefix_state_t *st, uint32_t n_tokens) {
    if (!st) return 0ULL;
    uint64_t sum = (uint64_t)n_tokens * (uint64_t)sizeof(int32_t);
    sum += st->kv_bytes;
    sum += st->gdn_s_bytes;
    sum += st->gdn_conv_bytes;
    sum += st->ple_conv_bytes;
    sum += st->aux_bytes;
    return sum;
}

static void ckpt_slot_clear(ckpt_slot_t *s) {
    if (!s) return;
    free(s->tokens);
    q4_prefix_state_free(&s->state);
    memset(s, 0, sizeof(*s));
}

static int ckpt_clone_state(const q4_prefix_state_t *src, q4_prefix_state_t *dst) {
    if (!src || !dst) return -1;
    memset(dst, 0, sizeof(*dst));
    *dst = *src;
    dst->kv_data       = NULL;
    dst->gdn_s_data    = NULL;
    dst->gdn_conv_data = NULL;
    dst->ple_conv_data = NULL;
    dst->aux_data      = NULL;

    struct {
        const uint8_t *s;
        uint8_t      **d;
        uint64_t       n;
    } bufs[5] = {
        { src->kv_data,       &dst->kv_data,       src->kv_bytes       },
        { src->gdn_s_data,    &dst->gdn_s_data,    src->gdn_s_bytes    },
        { src->gdn_conv_data, &dst->gdn_conv_data, src->gdn_conv_bytes },
        { src->ple_conv_data, &dst->ple_conv_data, src->ple_conv_bytes },
        { src->aux_data,      &dst->aux_data,      src->aux_bytes      },
    };
    for (int i = 0; i < 5; i++) {
        if (bufs[i].n == 0ULL) continue;
        if (!bufs[i].s || bufs[i].n > (uint64_t)SIZE_MAX) {
            q4_prefix_state_free(dst);
            return -1;
        }
        uint8_t *cp = (uint8_t *)malloc((size_t)bufs[i].n);
        if (!cp) {
            q4_prefix_state_free(dst);
            return -1;
        }
        memcpy(cp, bufs[i].s, (size_t)bufs[i].n);
        *bufs[i].d = cp;
    }
    return 0;
}

static void ckpt_fill_meta(const ckpt_slot_t *s, q4_gdn_ckpt_slot_meta_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!s || !s->valid) return;
    out->valid                   = true;
    out->pinned                  = s->pinned;
    out->dasc_compacted          = s->dasc_compacted;
    out->kind                    = s->kind;
    out->n_tokens                = s->n_tokens;
    out->seq_len                 = s->state.seq_len;
    out->recommended_suffix_toks = s->recommended_suffix_toks;
    out->owner_epoch             = s->owner_epoch;
    out->tok_fnv64               = s->tok_fnv64;
    out->gdn_state_fnv64         = s->gdn_state_fnv64;
    out->ram_bytes               = s->ram_bytes;
    out->dasc_saved_bytes        = s->dasc_saved_bytes;
    out->save_seq                = s->save_seq;
}

void q4_gdn_ckpt_ring_cfg_default(q4_gdn_ckpt_ring_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_slots       = Q4_GDN_CKPT_MAX_SLOTS;
    cfg->tail_backoff    = Q4_GDN_CKPT_DEFAULT_BACKOFF;
    cfg->pin_system_slot = true;
    cfg->compact_dasc    = false;
    cfg->ram_cap_bytes   = 0ULL;
}

static uint32_t ckpt_insert_cutpoint(uint32_t *pos, uint8_t *kinds,
                                     uint32_t cnt, uint32_t max_c,
                                     uint32_t p, uint8_t k) {
    if (p == 0u || max_c == 0u) return cnt;
    for (uint32_t i = 0u; i < cnt; i++) {
        if (pos[i] == p) {
            /* Prefer higher-priority semantic label (SYSTEM > PRE_THINK > TAIL_T4 > TURN_END) */
            if (k < kinds[i]) kinds[i] = k;
            return cnt;
        }
    }
    if (cnt >= max_c) return cnt;
    uint32_t ins = 0u;
    while (ins < cnt && pos[ins] < p) ins++;
    if (ins < cnt) {
        memmove(pos   + ins + 1u, pos   + ins, (size_t)(cnt - ins) * sizeof(pos[0]));
        memmove(kinds + ins + 1u, kinds + ins, (size_t)(cnt - ins) * sizeof(kinds[0]));
    }
    pos[ins]   = p;
    kinds[ins] = k;
    return cnt + 1u;
}

uint32_t q4_gdn_ckpt_plan_cutpoints(const int32_t *prompt_ids,
                                    uint32_t n_prompt,
                                    int32_t tok_think_open,
                                    uint32_t system_boundary_pos,
                                    uint32_t tail_backoff,
                                    bool include_turn_end,
                                    uint32_t *out_positions,
                                    uint8_t *out_kinds,
                                    uint32_t max_cutpoints) {
    if (!prompt_ids || n_prompt == 0u || !out_positions || !out_kinds || max_cutpoints == 0u) {
        return 0u;
    }
    uint32_t cnt = 0u;

    /* 1. Optional pinned system-prompt boundary (>= 64 tokens) */
    if (system_boundary_pos >= 64u && system_boundary_pos < n_prompt) {
        cnt = ckpt_insert_cutpoint(out_positions, out_kinds, cnt, max_cutpoints,
                                   system_boundary_pos, (uint8_t)Q4_CKPT_KIND_SYSTEM);
    }

    /* 2. Pre-<think> boundaries (exact point where Qwen3.5/Qwen4 multi-turn templates diverge) */
    bool has_near_tail_pre_think = false;
    const uint32_t near_lo = (n_prompt > tail_backoff + 2u) ? (n_prompt - tail_backoff - 2u) : 1u;
    if (tok_think_open >= 0) {
        for (uint32_t i = 1u; i < n_prompt; i++) {
            if (prompt_ids[i] == tok_think_open) {
                cnt = ckpt_insert_cutpoint(out_positions, out_kinds, cnt, max_cutpoints,
                                           i, (uint8_t)Q4_CKPT_KIND_PRE_THINK);
                if (i >= near_lo && i < n_prompt) has_near_tail_pre_think = true;
            }
        }
    }

    /* 3. GenieX#1695 T-4 fallback cutpoint when no pre-<think> already protects the tail */
    if (tail_backoff > 0u && n_prompt > tail_backoff + 4u && !has_near_tail_pre_think) {
        const uint32_t t4_pos = n_prompt - tail_backoff;
        cnt = ckpt_insert_cutpoint(out_positions, out_kinds, cnt, max_cutpoints,
                                   t4_pos, (uint8_t)Q4_CKPT_KIND_TAIL_T4);
    }

    /* 4. Optional exact turn-end checkpoint */
    if (include_turn_end) {
        cnt = ckpt_insert_cutpoint(out_positions, out_kinds, cnt, max_cutpoints,
                                   n_prompt, (uint8_t)Q4_CKPT_KIND_TURN_END);
    }
    return cnt;
}

q4_gdn_ckpt_ring_t *q4_gdn_ckpt_ring_create(const q4_gdn_ckpt_ring_cfg_t *cfg_in,
                                            const q4_dasc_profile_t *dasc_profile_opt) {
    q4_gdn_ckpt_ring_t *r = (q4_gdn_ckpt_ring_t *)calloc(1u, sizeof(*r));
    if (!r) return NULL;
    if (pthread_mutex_init(&r->mu, NULL) != 0) {
        free(r);
        return NULL;
    }
    if (cfg_in) r->cfg = *cfg_in;
    else        q4_gdn_ckpt_ring_cfg_default(&r->cfg);
    if (r->cfg.max_slots == 0u || r->cfg.max_slots > Q4_GDN_CKPT_MAX_SLOTS) {
        r->cfg.max_slots = Q4_GDN_CKPT_MAX_SLOTS;
    }
    if (dasc_profile_opt && dasc_profile_opt->valid) {
        r->dasc_profile     = *dasc_profile_opt;
        r->has_dasc_profile = true;
    }
    r->stats.max_slots = r->cfg.max_slots;
    return r;
}

void q4_gdn_ckpt_ring_destroy(q4_gdn_ckpt_ring_t *ring) {
    if (!ring) return;
    pthread_mutex_lock(&ring->mu);
    for (uint32_t i = 0u; i < Q4_GDN_CKPT_MAX_SLOTS; i++) {
        ckpt_slot_clear(&ring->slots[i]);
    }
    pthread_mutex_unlock(&ring->mu);
    pthread_mutex_destroy(&ring->mu);
    free(ring);
}

void q4_gdn_ckpt_ring_clear(q4_gdn_ckpt_ring_t *ring) {
    if (!ring) return;
    pthread_mutex_lock(&ring->mu);
    for (uint32_t i = 0u; i < Q4_GDN_CKPT_MAX_SLOTS; i++) {
        ckpt_slot_clear(&ring->slots[i]);
    }
    ring->stats.active_slots           = 0u;
    ring->stats.total_ram_bytes        = 0ULL;
    ring->stats.total_dasc_bytes_saved = 0ULL;
    pthread_mutex_unlock(&ring->mu);
}

void q4_gdn_ckpt_ring_set_dasc_profile(q4_gdn_ckpt_ring_t *ring,
                                       const q4_dasc_profile_t *dasc_profile_opt) {
    if (!ring) return;
    pthread_mutex_lock(&ring->mu);
    if (dasc_profile_opt && dasc_profile_opt->valid) {
        ring->dasc_profile     = *dasc_profile_opt;
        ring->has_dasc_profile = true;
    } else {
        memset(&ring->dasc_profile, 0, sizeof(ring->dasc_profile));
        ring->has_dasc_profile = false;
    }
    pthread_mutex_unlock(&ring->mu);
}

static void ckpt_recompute_totals_locked(q4_gdn_ckpt_ring_t *ring) {
    uint32_t act = 0u;
    uint64_t ram = 0ULL;
    uint64_t sav = 0ULL;
    for (uint32_t i = 0u; i < ring->cfg.max_slots; i++) {
        if (!ring->slots[i].valid) continue;
        act++;
        ram += ring->slots[i].ram_bytes;
        sav += ring->slots[i].dasc_saved_bytes;
    }
    ring->stats.active_slots           = act;
    ring->stats.total_ram_bytes        = ram;
    ring->stats.total_dasc_bytes_saved = sav;
}

/* GenieX#1695 exact gap-minimization victim selection:
 * Sort occupied slots by token position and pick the non-pinned slot minimizing
 * (pos[i] - pos[i - 1]) so distant multi-turn boundaries survive dense tool steps! */
static int ckpt_select_gap_victim_locked(const q4_gdn_ckpt_ring_t *ring, bool allow_pinned) {
    uint32_t ord[Q4_GDN_CKPT_MAX_SLOTS];
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < ring->cfg.max_slots; i++) {
        if (ring->slots[i].valid) ord[n++] = i;
    }
    if (n == 0u) return -1;

    /* Insertion sort <= 4 slots by ascending n_tokens (tie-break by save_seq) */
    for (uint32_t i = 1u; i < n; i++) {
        uint32_t cur = ord[i];
        uint32_t j = i;
        while (j > 0u) {
            uint32_t prev = ord[j - 1u];
            if (ring->slots[prev].n_tokens < ring->slots[cur].n_tokens ||
                (ring->slots[prev].n_tokens == ring->slots[cur].n_tokens &&
                 ring->slots[prev].save_seq <= ring->slots[cur].save_seq)) {
                break;
            }
            ord[j] = prev;
            j--;
        }
        ord[j] = cur;
    }

    int      best_slot = -1;
    uint64_t best_gap  = UINT64_MAX;
    uint64_t best_seq  = UINT64_MAX;
    for (uint32_t k = 0u; k < n; k++) {
        const uint32_t si = ord[k];
        const ckpt_slot_t *s = &ring->slots[si];
        if (!allow_pinned && s->pinned) continue;
        const uint32_t prev_pos = (k > 0u) ? ring->slots[ord[k - 1u]].n_tokens : 0u;
        const uint64_t gap = (s->n_tokens >= prev_pos) ? (uint64_t)(s->n_tokens - prev_pos) : 0ULL;
        if (best_slot < 0 || gap < best_gap || (gap == best_gap && s->save_seq < best_seq)) {
            best_slot = (int)si;
            best_gap  = gap;
            best_seq  = s->save_seq;
        }
    }
    if (best_slot < 0 && !allow_pinned) {
        return ckpt_select_gap_victim_locked(ring, true);
    }
    return best_slot;
}

int q4_gdn_ckpt_ring_save_move(q4_gdn_ckpt_ring_t *ring,
                               const uint8_t model_fp_sha256[32],
                               uint64_t owner_epoch,
                               const int32_t *tokens,
                               uint32_t n_tokens,
                               q4_gdn_ckpt_kind_t kind,
                               bool has_visual,
                               q4_prefix_state_t *io_state) {
    if (!ring || !model_fp_sha256 || !tokens || n_tokens == 0u || !io_state) return -1;
    if (n_tokens > (UINT32_MAX / (uint32_t)sizeof(int32_t))) return -1;
    if (io_state->seq_len != n_tokens) return -1;

    pthread_mutex_lock(&ring->mu);
    if (has_visual || q4_prefix_tokens_have_visual_pad(tokens, n_tokens)) {
        ring->stats.visual_rejections++;
        pthread_mutex_unlock(&ring->mu);
        return -1;
    }

    int32_t *tok_copy = (int32_t *)malloc((size_t)n_tokens * sizeof(int32_t));
    if (!tok_copy) {
        pthread_mutex_unlock(&ring->mu);
        return -1;
    }
    memcpy(tok_copy, tokens, (size_t)n_tokens * sizeof(int32_t));
    const uint64_t tok_hash = ckpt_fnv1a_bytes(tok_copy, (size_t)n_tokens * sizeof(int32_t));
    const uint64_t gdn_hash = (io_state->gdn_s_data && io_state->gdn_s_bytes > 0ULL)
                            ? ckpt_fnv1a_bytes(io_state->gdn_s_data, (size_t)io_state->gdn_s_bytes)
                            : 0ULL;

    /* Optional DASC + S=c*U + q8_0 compaction into a temporary buffer BEFORE any
     * error check so caller's *io_state remains 100% untouched if save_move fails! */
    uint8_t *dasc_buf     = NULL;
    size_t   dasc_written = 0u;
    bool     dasc_done    = false;
    uint64_t dasc_saved   = 0ULL;
    uint32_t rec_suffix   = 0u;
    if (ring->cfg.compact_dasc && ring->has_dasc_profile &&
        io_state->gdn_state_dtype == Q4_GDN_STATE_DTYPE_FP32 &&
        io_state->gdn_s_data && io_state->gdn_s_bytes > 0ULL &&
        (io_state->gdn_s_bytes % (uint64_t)sizeof(float)) == 0ULL) {
        const size_t n_floats = (size_t)(io_state->gdn_s_bytes / (uint64_t)sizeof(float));
        const size_t need     = q4_dasc_packed_bytes(&ring->dasc_profile);
        if (need > 0u && (uint64_t)need < io_state->gdn_s_bytes) {
            uint8_t *tmp = (uint8_t *)malloc(need);
            if (tmp) {
                q4_dasc_stats_t dstats;
                if (q4_dasc_pack_fp32((const float *)(const void *)io_state->gdn_s_data,
                                      n_floats, &ring->dasc_profile,
                                      tmp, need, &dasc_written, &dstats) == 0) {
                    dasc_buf   = tmp;
                    dasc_done  = true;
                    dasc_saved = dstats.bytes_saved;
                    rec_suffix = dstats.recommended_suffix_toks;
                } else {
                    free(tmp);
                }
            }
        }
    }

    uint64_t new_ram = ckpt_state_bytes(io_state, n_tokens);
    if (dasc_done) {
        new_ram = (new_ram - io_state->gdn_s_bytes) + (uint64_t)dasc_written;
    }
    if (ring->cfg.ram_cap_bytes > 0ULL && new_ram > ring->cfg.ram_cap_bytes) {
        free(dasc_buf);
        free(tok_copy);
        pthread_mutex_unlock(&ring->mu);
        return -1;
    }

    /* 1. Check for exact existing prefix match (in-place refresh, 0 eviction) */
    int target = -1;
    bool is_update = false;
    for (uint32_t i = 0u; i < ring->cfg.max_slots; i++) {
        ckpt_slot_t *s = &ring->slots[i];
        if (!s->valid) continue;
        if (s->n_tokens == n_tokens && s->tok_fnv64 == tok_hash &&
            s->owner_epoch == owner_epoch &&
            memcmp(s->model_fp_sha256, model_fp_sha256, 32u) == 0 &&
            memcmp(s->tokens, tok_copy, (size_t)n_tokens * sizeof(int32_t)) == 0) {
            target = (int)i;
            is_update = true;
            break;
        }
    }

    /* 2. Find an empty slot if not updating in place */
    if (target < 0) {
        for (uint32_t i = 0u; i < ring->cfg.max_slots; i++) {
            if (!ring->slots[i].valid) {
                target = (int)i;
                break;
            }
        }
    }

    /* 3. Ring full -> apply GenieX#1695 gap-minimization eviction */
    if (target < 0) {
        target = ckpt_select_gap_victim_locked(ring, false);
        if (target < 0) {
            free(dasc_buf);
            free(tok_copy);
            pthread_mutex_unlock(&ring->mu);
            return -1;
        }
        ring->stats.gap_evictions++;
    }

    /* Clear target slot BEFORE enforcing RAM cap for remaining slots */
    ckpt_slot_clear(&ring->slots[target]);
    ckpt_recompute_totals_locked(ring);

    if (ring->cfg.ram_cap_bytes > 0ULL) {
        while (ring->stats.total_ram_bytes + new_ram > ring->cfg.ram_cap_bytes) {
            int vic = ckpt_select_gap_victim_locked(ring, false);
            if (vic < 0) break;
            ckpt_slot_clear(&ring->slots[vic]);
            ring->stats.ram_cap_evictions++;
            ckpt_recompute_totals_locked(ring);
        }
    }

    /* Zero-copy pointer ownership move (LiteRT-LM#4933) — atomic commit point */
    ckpt_slot_t *dst = &ring->slots[target];
    dst->valid                   = true;
    dst->pinned                  = (kind == Q4_CKPT_KIND_SYSTEM) && ring->cfg.pin_system_slot;
    dst->dasc_compacted          = dasc_done;
    dst->kind                    = kind;
    memcpy(dst->model_fp_sha256, model_fp_sha256, 32u);
    dst->owner_epoch             = owner_epoch;
    dst->tokens                  = tok_copy;
    dst->n_tokens                = n_tokens;
    dst->recommended_suffix_toks = rec_suffix;
    dst->tok_fnv64               = tok_hash;
    dst->gdn_state_fnv64         = gdn_hash;
    dst->ram_bytes               = new_ram;
    dst->dasc_saved_bytes        = dasc_saved;
    dst->save_seq                = ++ring->next_save_seq;
    dst->state                   = *io_state;
    if (dasc_done) {
        free(dst->state.gdn_s_data);
        dst->state.gdn_s_data      = dasc_buf;
        dst->state.gdn_s_bytes     = (uint64_t)dasc_written;
        dst->state.gdn_state_dtype = Q4_GDN_STATE_DTYPE_DASC;
    }
    memset(io_state, 0, sizeof(*io_state));

    ring->stats.saves++;
    if (is_update) ring->stats.in_place_updates++;
    ckpt_recompute_totals_locked(ring);
    pthread_mutex_unlock(&ring->mu);
    return 0;
}

int q4_gdn_ckpt_ring_restore_best(q4_gdn_ckpt_ring_t *ring,
                                  const uint8_t model_fp_sha256[32],
                                  uint64_t owner_epoch,
                                  const int32_t *prompt_ids,
                                  uint32_t n_prompt,
                                  uint32_t max_match_len,
                                  bool has_visual,
                                  bool expand_to_fp32,
                                  q4_prefix_state_t *out_state,
                                  q4_gdn_ckpt_slot_meta_t *out_meta) {
    if (out_state) memset(out_state, 0, sizeof(*out_state));
    if (out_meta)  memset(out_meta, 0, sizeof(*out_meta));
    if (!ring || !model_fp_sha256 || !prompt_ids || n_prompt <= 1u || !out_state) return -1;

    pthread_mutex_lock(&ring->mu);
    ring->stats.lookups++;
    if (has_visual || q4_prefix_tokens_have_visual_pad(prompt_ids, n_prompt)) {
        ring->stats.visual_rejections++;
        pthread_mutex_unlock(&ring->mu);
        return 0;
    }

    uint32_t cap = n_prompt - 1u; /* Always keep >= 1 token for final logit emission */
    if (max_match_len > 0u && max_match_len < cap) cap = max_match_len;

    int      best_si  = -1;
    uint32_t best_len = 0u;
    bool     saw_identity_mismatch = false;

    for (uint32_t i = 0u; i < ring->cfg.max_slots; i++) {
        const ckpt_slot_t *s = &ring->slots[i];
        if (!s->valid || !s->tokens || s->n_tokens == 0u || s->n_tokens > cap) continue;
        /* LiteRT-LM#3165: strict model fingerprint + owner epoch binding BEFORE token match */
        if (s->owner_epoch != owner_epoch ||
            memcmp(s->model_fp_sha256, model_fp_sha256, 32u) != 0) {
            saw_identity_mismatch = true;
            continue;
        }
        /* Exact byte-for-byte prefix verification (never hash-only!) */
        if (memcmp(s->tokens, prompt_ids, (size_t)s->n_tokens * sizeof(int32_t)) != 0) {
            continue;
        }
        if (s->n_tokens > best_len) {
            best_len = s->n_tokens;
            best_si  = (int)i;
        }
    }

    if (best_si < 0) {
        if (saw_identity_mismatch) ring->stats.identity_rejections++;
        pthread_mutex_unlock(&ring->mu);
        return 0;
    }

    const ckpt_slot_t *hit = &ring->slots[best_si];
    q4_prefix_state_t cloned;
    if (ckpt_clone_state(&hit->state, &cloned) != 0) {
        pthread_mutex_unlock(&ring->mu);
        return -1;
    }
    q4_gdn_ckpt_slot_meta_t meta;
    ckpt_fill_meta(hit, &meta);

    if (expand_to_fp32 && cloned.gdn_state_dtype != Q4_GDN_STATE_DTYPE_FP32 &&
        cloned.gdn_s_data && cloned.gdn_s_bytes > 0ULL) {
        int erc = -1;
        if (cloned.gdn_state_dtype == Q4_GDN_STATE_DTYPE_DASC ||
            q4_dasc_is_blob(cloned.gdn_s_data, (size_t)cloned.gdn_s_bytes)) {
            erc = q4_dasc_expand_prefix_state(&cloned, NULL);
        } else {
            erc = q4_prefix_state_expand_gdn_fp32(&cloned);
        }
        if (erc != 0) {
            q4_prefix_state_free(&cloned);
            pthread_mutex_unlock(&ring->mu);
            return -1;
        }
    }

    ring->stats.hits++;
    if (hit->kind == Q4_CKPT_KIND_PRE_THINK) ring->stats.pre_think_hits++;
    else if (hit->kind == Q4_CKPT_KIND_TAIL_T4) ring->stats.tail_t4_hits++;
    ring->stats.total_tokens_reused += (uint64_t)hit->n_tokens;
    pthread_mutex_unlock(&ring->mu);

    *out_state = cloned;
    if (out_meta) *out_meta = meta;
    return 1;
}

int q4_gdn_ckpt_ring_capture_engine(q4_gdn_ckpt_ring_t *ring,
                                    q4_engine_t *eng,
                                    const int32_t *prompt_ids,
                                    uint32_t n_tokens,
                                    q4_gdn_ckpt_kind_t kind) {
    if (!ring || !eng || !prompt_ids || n_tokens == 0u) return -1;
    if (q4_engine_kv_pos(eng) != n_tokens) return -1;
    const bool has_vis = q4_prefix_tokens_have_visual_pad(prompt_ids, n_tokens);
    if (has_vis) return -1;

    uint8_t fp[32];
    q4_engine_get_model_fp_sha256(eng, fp);
    const uint64_t epoch = q4_engine_get_owner_epoch(eng);

    q4_prefix_state_t st;
    memset(&st, 0, sizeof(st));
    if (q4_engine_export_state(eng, prompt_ids, n_tokens, &st) != 0) {
        return -1;
    }
    int rc = q4_gdn_ckpt_ring_save_move(ring, fp, epoch, prompt_ids, n_tokens, kind, false, &st);
    if (rc != 0) q4_prefix_state_free(&st);
    return rc;
}

int q4_gdn_ckpt_ring_restore_engine(q4_gdn_ckpt_ring_t *ring,
                                    q4_engine_t *eng,
                                    const int32_t *prompt_ids,
                                    uint32_t n_prompt,
                                    uint32_t max_match_len,
                                    uint32_t *out_matched_len,
                                    q4_gdn_ckpt_slot_meta_t *out_meta) {
    if (out_matched_len) *out_matched_len = 0u;
    if (out_meta) memset(out_meta, 0, sizeof(*out_meta));
    if (!ring || !eng || !prompt_ids || n_prompt <= 1u) return -1;

    uint8_t fp[32];
    q4_engine_get_model_fp_sha256(eng, fp);
    const uint64_t epoch = q4_engine_get_owner_epoch(eng);

    q4_prefix_state_t st;
    q4_gdn_ckpt_slot_meta_t meta;
    int rc = q4_gdn_ckpt_ring_restore_best(ring, fp, epoch, prompt_ids, n_prompt,
                                           max_match_len, false, true, &st, &meta);
    if (rc != 1) return rc;

    int irc = q4_engine_import_state(eng, &st);
    q4_prefix_state_free(&st);
    if (irc != 0) return -1;

    if (out_matched_len) *out_matched_len = meta.n_tokens;
    if (out_meta) *out_meta = meta;
    return 1;
}

void q4_gdn_ckpt_ring_get_stats(const q4_gdn_ckpt_ring_t *ring, q4_gdn_ckpt_ring_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!ring) return;
    q4_gdn_ckpt_ring_t *mr = (q4_gdn_ckpt_ring_t *)ring;
    pthread_mutex_lock(&mr->mu);
    *out = mr->stats;
    pthread_mutex_unlock(&mr->mu);
}

int q4_gdn_ckpt_ring_get_slot_meta(const q4_gdn_ckpt_ring_t *ring,
                                   uint32_t slot_idx,
                                   q4_gdn_ckpt_slot_meta_t *out) {
    if (!ring || !out || slot_idx >= Q4_GDN_CKPT_MAX_SLOTS) return -1;
    q4_gdn_ckpt_ring_t *mr = (q4_gdn_ckpt_ring_t *)ring;
    pthread_mutex_lock(&mr->mu);
    ckpt_fill_meta(&mr->slots[slot_idx], out);
    pthread_mutex_unlock(&mr->mu);
    return 0;
}
