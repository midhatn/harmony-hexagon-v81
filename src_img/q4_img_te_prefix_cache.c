/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_te_prefix_cache.c — Clean-Room Warm Text-Encoder KV Prefix Cache &
 *                            blend_per_batch Streaming Tiled VAE Decode
 */

#define _GNU_SOURCE
#include "q4_img_te_prefix_cache.h"
#include "q4_img_flux2k_v8.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

static bool pc_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

/* =========================================================================
 * Part 1: Warm Causal Text-Encoder KV Prefix Cache
 * ========================================================================= */

typedef struct te_pcache_entry {
    bool     valid;
    uint64_t lru_tick;
    int32_t *token_ids;
    uint32_t n_tok;
    uint32_t n_valid;
    uint32_t kv_tokens; /* Number of prefix tokens stored in kv_buf (<= n_valid) */
    void    *kv_buf;    /* [n_layers, 2 (K/V), kv_tokens, kv_dim] in FP32 or FP16 */
    float   *embeds;    /* [n_tok, embed_out_dim] FP32 */
    size_t   entry_bytes;
} te_pcache_entry_t;

struct q4_img_te_prefix_cache {
    q4_img_te_prefix_cache_cfg_t cfg;
    q4_img_te_model_sig_t        sig;
    size_t                       kv_dim;
    size_t                       elem_bytes;
    te_pcache_entry_t           *entries;
    uint64_t                     tick_ctr;

    /* Stats */
    uint64_t                     lookups;
    uint64_t                     exact_hits;
    uint64_t                     prefix_hits;
    uint64_t                     misses;
    uint64_t                     evictions;
    uint64_t                     tokens_reused;
    uint64_t                     tokens_total;
    size_t                       used_bytes;
    size_t                       peak_bytes;
    uint32_t                     live_entries;
};

void q4_img_te_prefix_cache_cfg_default(q4_img_te_prefix_cache_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_entries       = Q4_IMG_TE_PCACHE_DEFAULT_MAX_ENTRIES;
    cfg->max_bytes         = Q4_IMG_TE_PCACHE_DEFAULT_MAX_BYTES;
    cfg->min_prefix_tokens = Q4_IMG_TE_PCACHE_DEFAULT_MIN_PREFIX;
    cfg->kv_dtype          = Q4_IMG_TE_KV_F32;
}

static bool te_sig_valid(const q4_img_te_model_sig_t *sig) {
    if (!sig || sig->n_layers == 0u || sig->n_layers > 64u ||
        sig->n_kv_heads == 0u || sig->n_kv_heads > 128u ||
        sig->head_dim == 0u || sig->head_dim > 512u ||
        sig->embed_out_dim == 0u || sig->embed_out_dim > 32768u) {
        return false;
    }
    return true;
}

static bool te_sig_equal(const q4_img_te_model_sig_t *a, const q4_img_te_model_sig_t *b) {
    return (a->arch_id == b->arch_id &&
            a->n_layers == b->n_layers &&
            a->n_kv_heads == b->n_kv_heads &&
            a->head_dim == b->head_dim &&
            a->embed_out_dim == b->embed_out_dim &&
            memcmp(a->te_sha256, b->te_sha256, 32u) == 0);
}

static void te_entry_free(q4_img_te_prefix_cache_t *c, te_pcache_entry_t *e) {
    if (!e) return;
    if (e->valid) {
        if (c->used_bytes >= e->entry_bytes) c->used_bytes -= e->entry_bytes;
        else                                 c->used_bytes  = 0u;
        if (c->live_entries > 0u) c->live_entries--;
    }
    free(e->token_ids);
    free(e->kv_buf);
    free(e->embeds);
    memset(e, 0, sizeof(*e));
}

q4_img_te_prefix_cache_t *q4_img_te_prefix_cache_create(
    const q4_img_te_prefix_cache_cfg_t *cfg,
    const q4_img_te_model_sig_t *sig) {
    if (!te_sig_valid(sig)) return NULL;

    q4_img_te_prefix_cache_cfg_t lcfg;
    if (cfg) lcfg = *cfg;
    else     q4_img_te_prefix_cache_cfg_default(&lcfg);

    if (lcfg.max_entries == 0u) lcfg.max_entries = Q4_IMG_TE_PCACHE_DEFAULT_MAX_ENTRIES;
    if (lcfg.max_entries > Q4_IMG_TE_PCACHE_MAX_ENTRIES_CAP) {
        lcfg.max_entries = Q4_IMG_TE_PCACHE_MAX_ENTRIES_CAP;
    }
    if (lcfg.max_bytes == 0u) lcfg.max_bytes = Q4_IMG_TE_PCACHE_DEFAULT_MAX_BYTES;
    if (lcfg.min_prefix_tokens == 0u) lcfg.min_prefix_tokens = 1u;

    q4_img_te_prefix_cache_t *c = (q4_img_te_prefix_cache_t *)calloc(1u, sizeof(*c));
    if (!c) return NULL;
    c->entries = (te_pcache_entry_t *)calloc(lcfg.max_entries, sizeof(te_pcache_entry_t));
    if (!c->entries) {
        free(c);
        return NULL;
    }
    c->cfg        = lcfg;
    c->sig        = *sig;
    c->kv_dim     = (size_t)sig->n_kv_heads * (size_t)sig->head_dim;
    c->elem_bytes = (lcfg.kv_dtype == Q4_IMG_TE_KV_F16) ? sizeof(uint16_t) : sizeof(float);
    return c;
}

void q4_img_te_prefix_cache_clear(q4_img_te_prefix_cache_t *cache) {
    if (!cache || !cache->entries) return;
    for (uint32_t i = 0u; i < cache->cfg.max_entries; i++) {
        te_entry_free(cache, &cache->entries[i]);
    }
    cache->used_bytes   = 0u;
    cache->live_entries = 0u;
}

void q4_img_te_prefix_cache_destroy(q4_img_te_prefix_cache_t *cache) {
    if (!cache) return;
    q4_img_te_prefix_cache_clear(cache);
    free(cache->entries);
    free(cache);
}

int q4_img_te_prefix_cache_reset_model(q4_img_te_prefix_cache_t *cache,
                                       const q4_img_te_model_sig_t *sig) {
    if (!cache || !te_sig_valid(sig)) return Q4_IMG_ERR_ARG;
    if (!te_sig_equal(&cache->sig, sig)) {
        q4_img_te_prefix_cache_clear(cache);
        cache->sig    = *sig;
        cache->kv_dim = (size_t)sig->n_kv_heads * (size_t)sig->head_dim;
    }
    return Q4_IMG_OK;
}

int q4_img_te_prefix_cache_match(q4_img_te_prefix_cache_t *cache,
                                 const int32_t *token_ids,
                                 uint32_t n_tok,
                                 uint32_t n_valid,
                                 q4_img_te_prefix_match_t *out_match) {
    if (out_match) memset(out_match, 0, sizeof(*out_match));
    if (!cache || !token_ids || !out_match || n_tok == 0u || n_valid == 0u || n_valid > n_tok) {
        return Q4_IMG_ERR_ARG;
    }

    cache->lookups++;
    cache->tokens_total += (uint64_t)n_tok;

    uint32_t best_slot = 0u;
    uint32_t best_lcp  = 0u;
    bool     best_exact = false;

    for (uint32_t i = 0u; i < cache->cfg.max_entries; i++) {
        const te_pcache_entry_t *e = &cache->entries[i];
        if (!e->valid || !e->token_ids) continue;

        /* Check full exact match first (includes pad length n_tok & n_valid) */
        if (e->n_tok == n_tok && e->n_valid == n_valid &&
            memcmp(e->token_ids, token_ids, (size_t)n_tok * sizeof(int32_t)) == 0) {
            best_slot  = i;
            best_lcp   = n_valid;
            best_exact = true;
            break;
        }

        /* Otherwise compute Longest Common Prefix over cached KV-backed valid tokens */
        uint32_t lim = e->kv_tokens;
        if (n_valid < lim) lim = n_valid;
        uint32_t lcp = 0u;
        while (lcp < lim && e->token_ids[lcp] == token_ids[lcp]) {
            lcp++;
        }
        if (lcp >= cache->cfg.min_prefix_tokens && lcp > best_lcp) {
            best_lcp  = lcp;
            best_slot = i;
        }
    }

    if (best_exact) {
        cache->entries[best_slot].lru_tick = ++cache->tick_ctr;
        cache->exact_hits++;
        cache->tokens_reused += (uint64_t)n_tok;
        out_match->exact_hit             = true;
        out_match->prefix_hit            = true;
        out_match->entry_slot            = best_slot;
        out_match->matched_prefix_tokens = n_valid;
        out_match->cached_n_tok          = cache->entries[best_slot].n_tok;
        out_match->cached_n_valid        = cache->entries[best_slot].n_valid;
    } else if (best_lcp >= cache->cfg.min_prefix_tokens) {
        cache->entries[best_slot].lru_tick = ++cache->tick_ctr;
        cache->prefix_hits++;
        cache->tokens_reused += (uint64_t)best_lcp;
        out_match->exact_hit             = false;
        out_match->prefix_hit            = true;
        out_match->entry_slot            = best_slot;
        out_match->matched_prefix_tokens = best_lcp;
        out_match->cached_n_tok          = cache->entries[best_slot].n_tok;
        out_match->cached_n_valid        = cache->entries[best_slot].n_valid;
    } else {
        cache->misses++;
    }
    return Q4_IMG_OK;
}

int q4_img_te_prefix_cache_read_layer_kv(const q4_img_te_prefix_cache_t *cache,
                                         uint32_t entry_slot,
                                         uint32_t layer_idx,
                                         uint32_t n_prefix,
                                         float *out_k_f32,
                                         float *out_v_f32) {
    if (!cache || !out_k_f32 || !out_v_f32 ||
        entry_slot >= cache->cfg.max_entries ||
        layer_idx >= cache->sig.n_layers || n_prefix == 0u) {
        return Q4_IMG_ERR_ARG;
    }
    const te_pcache_entry_t *e = &cache->entries[entry_slot];
    if (!e->valid || !e->kv_buf || n_prefix > e->kv_tokens) {
        return Q4_IMG_ERR_ARG;
    }

    const size_t plane_elems = (size_t)e->kv_tokens * cache->kv_dim;
    const size_t copy_elems  = (size_t)n_prefix * cache->kv_dim;
    const size_t layer_off_e = (size_t)layer_idx * 2u * plane_elems;

    if (cache->cfg.kv_dtype == Q4_IMG_TE_KV_F32) {
        const float *base = (const float *)e->kv_buf + layer_off_e;
        memcpy(out_k_f32, base, copy_elems * sizeof(float));
        memcpy(out_v_f32, base + plane_elems, copy_elems * sizeof(float));
    } else {
        const uint16_t *base = (const uint16_t *)e->kv_buf + layer_off_e;
        const uint16_t *ks   = base;
        const uint16_t *vs   = base + plane_elems;
        for (size_t i = 0u; i < copy_elems; i++) {
            out_k_f32[i] = q4_img_flux2k_v8_f16_to_f32(ks[i]);
            out_v_f32[i] = q4_img_flux2k_v8_f16_to_f32(vs[i]);
        }
    }
    return Q4_IMG_OK;
}

int q4_img_te_prefix_cache_read_embeds(const q4_img_te_prefix_cache_t *cache,
                                       uint32_t entry_slot,
                                       uint32_t n_tokens,
                                       float *out_embeds_f32) {
    if (!cache || !out_embeds_f32 || entry_slot >= cache->cfg.max_entries || n_tokens == 0u) {
        return Q4_IMG_ERR_ARG;
    }
    const te_pcache_entry_t *e = &cache->entries[entry_slot];
    if (!e->valid || !e->embeds || n_tokens > e->n_tok) {
        return Q4_IMG_ERR_ARG;
    }
    memcpy(out_embeds_f32, e->embeds,
           (size_t)n_tokens * (size_t)cache->sig.embed_out_dim * sizeof(float));
    return Q4_IMG_OK;
}

static bool te_calc_entry_bytes(const q4_img_te_prefix_cache_t *c,
                                uint32_t n_tok,
                                uint32_t kv_tok,
                                size_t *out_tok_b,
                                size_t *out_kv_b,
                                size_t *out_emb_b,
                                size_t *out_tot_b) {
    size_t tb = 0u, eb = 0u, kv_plane = 0u, kv_all = 0u, kb = 0u;
    if (!pc_mul_size((size_t)n_tok, sizeof(int32_t), &tb)) return false;
    size_t emb_el = 0u;
    if (!pc_mul_size((size_t)n_tok, (size_t)c->sig.embed_out_dim, &emb_el) ||
        !pc_mul_size(emb_el, sizeof(float), &eb)) {
        return false;
    }
    if (kv_tok > 0u) {
        if (!pc_mul_size((size_t)kv_tok, c->kv_dim, &kv_plane) ||
            !pc_mul_size(kv_plane, (size_t)c->sig.n_layers * 2u, &kv_all) ||
            !pc_mul_size(kv_all, c->elem_bytes, &kb)) {
            return false;
        }
    }
    if (tb > SIZE_MAX - eb || (tb + eb) > SIZE_MAX - kb) return false;
    *out_tok_b = tb;
    *out_kv_b  = kb;
    *out_emb_b = eb;
    *out_tot_b = tb + eb + kb;
    return true;
}

int q4_img_te_prefix_cache_store(q4_img_te_prefix_cache_t *cache,
                                 const int32_t *token_ids,
                                 uint32_t n_tok,
                                 uint32_t n_valid,
                                 const float *const *layer_k_f32,
                                 const float *const *layer_v_f32,
                                 const float *prompt_embeds_f32,
                                 uint32_t store_kv_tokens) {
    if (!cache || !token_ids || !prompt_embeds_f32 || n_tok == 0u ||
        n_valid == 0u || n_valid > n_tok) {
        return Q4_IMG_ERR_ARG;
    }
    uint32_t kv_tok = store_kv_tokens;
    if (kv_tok > n_valid) kv_tok = n_valid;
    if (kv_tok > 0u && (!layer_k_f32 || !layer_v_f32)) {
        return Q4_IMG_ERR_ARG;
    }
    if (kv_tok > 0u) {
        for (uint32_t l = 0u; l < cache->sig.n_layers; l++) {
            if (!layer_k_f32[l] || !layer_v_f32[l]) return Q4_IMG_ERR_ARG;
        }
    }

    /* Check budget; gracefully trim kv_tok if needed so embeds still fit under max_bytes */
    size_t tok_b = 0u, kv_b = 0u, emb_b = 0u, tot_b = 0u;
    if (!te_calc_entry_bytes(cache, n_tok, kv_tok, &tok_b, &kv_b, &emb_b, &tot_b)) {
        return Q4_IMG_ERR_OOM;
    }
    if (tot_b > cache->cfg.max_bytes) {
        if (tok_b + emb_b > cache->cfg.max_bytes) {
            return Q4_IMG_ERR_OOM;
        }
        const size_t avail_kv_b   = cache->cfg.max_bytes - (tok_b + emb_b);
        const size_t per_tok_kv_b = (size_t)cache->sig.n_layers * 2u * cache->kv_dim * cache->elem_bytes;
        kv_tok = (per_tok_kv_b > 0u) ? (uint32_t)(avail_kv_b / per_tok_kv_b) : 0u;
        if (!te_calc_entry_bytes(cache, n_tok, kv_tok, &tok_b, &kv_b, &emb_b, &tot_b) ||
            tot_b > cache->cfg.max_bytes) {
            return Q4_IMG_ERR_OOM;
        }
    }

    /* Allocate new entry buffers BEFORE evicting existing entries (fail-safe!) */
    int32_t *ntok = (int32_t *)malloc(tok_b);
    float   *nemb = (float   *)malloc(emb_b);
    void    *nkv  = (kv_b > 0u) ? malloc(kv_b) : NULL;
    if (!ntok || !nemb || (kv_b > 0u && !nkv)) {
        free(ntok); free(nemb); free(nkv);
        return Q4_IMG_ERR_OOM;
    }
    memcpy(ntok, token_ids, tok_b);
    memcpy(nemb, prompt_embeds_f32, emb_b);

    if (kv_tok > 0u && nkv) {
        const size_t plane_elems = (size_t)kv_tok * cache->kv_dim;
        for (uint32_t l = 0u; l < cache->sig.n_layers; l++) {
            const size_t layer_off_e = (size_t)l * 2u * plane_elems;
            if (cache->cfg.kv_dtype == Q4_IMG_TE_KV_F32) {
                float *dst = (float *)nkv + layer_off_e;
                memcpy(dst, layer_k_f32[l], plane_elems * sizeof(float));
                memcpy(dst + plane_elems, layer_v_f32[l], plane_elems * sizeof(float));
            } else {
                uint16_t *dst = (uint16_t *)nkv + layer_off_e;
                for (size_t i = 0u; i < plane_elems; i++) {
                    dst[i]               = q4_img_flux2k_v8_f32_to_f16(layer_k_f32[l][i]);
                    dst[plane_elems + i] = q4_img_flux2k_v8_f32_to_f16(layer_v_f32[l][i]);
                }
            }
        }
    }

    /* Replace duplicate exact prompt entry if already present */
    int target_slot = -1;
    for (uint32_t i = 0u; i < cache->cfg.max_entries; i++) {
        const te_pcache_entry_t *e = &cache->entries[i];
        if (e->valid && e->n_tok == n_tok && e->n_valid == n_valid &&
            memcmp(e->token_ids, token_ids, tok_b) == 0) {
            te_entry_free(cache, &cache->entries[i]);
            target_slot = (int)i;
            break;
        }
    }

    /* Evict LRU entries until RAM cap has room AND a free slot is available */
    while (cache->used_bytes + tot_b > cache->cfg.max_bytes) {
        int victim = -1;
        uint64_t oldest = UINT64_MAX;
        for (uint32_t i = 0u; i < cache->cfg.max_entries; i++) {
            if (cache->entries[i].valid && cache->entries[i].lru_tick < oldest) {
                oldest = cache->entries[i].lru_tick;
                victim = (int)i;
            }
        }
        if (victim < 0) break;
        te_entry_free(cache, &cache->entries[victim]);
        cache->evictions++;
    }

    if (target_slot < 0) {
        for (uint32_t i = 0u; i < cache->cfg.max_entries; i++) {
            if (!cache->entries[i].valid) {
                target_slot = (int)i;
                break;
            }
        }
    }
    if (target_slot < 0) {
        uint64_t oldest = UINT64_MAX;
        for (uint32_t i = 0u; i < cache->cfg.max_entries; i++) {
            if (cache->entries[i].lru_tick < oldest) {
                oldest      = cache->entries[i].lru_tick;
                target_slot = (int)i;
            }
        }
        if (target_slot >= 0) {
            te_entry_free(cache, &cache->entries[target_slot]);
            cache->evictions++;
        }
    }

    if (target_slot < 0 || cache->used_bytes + tot_b > cache->cfg.max_bytes) {
        free(ntok); free(nemb); free(nkv);
        return Q4_IMG_ERR_OOM;
    }

    te_pcache_entry_t *dst_e = &cache->entries[target_slot];
    dst_e->valid       = true;
    dst_e->lru_tick    = ++cache->tick_ctr;
    dst_e->token_ids   = ntok;
    dst_e->n_tok       = n_tok;
    dst_e->n_valid     = n_valid;
    dst_e->kv_tokens   = kv_tok;
    dst_e->kv_buf      = nkv;
    dst_e->embeds      = nemb;
    dst_e->entry_bytes = tot_b;

    cache->used_bytes += tot_b;
    cache->live_entries++;
    if (cache->used_bytes > cache->peak_bytes) {
        cache->peak_bytes = cache->used_bytes;
    }
    return Q4_IMG_OK;
}

void q4_img_te_prefix_cache_get_stats(const q4_img_te_prefix_cache_t *cache,
                                      q4_img_te_prefix_cache_stats_t *out_stats) {
    if (!out_stats) return;
    memset(out_stats, 0, sizeof(*out_stats));
    if (!cache) return;
    out_stats->lookups       = cache->lookups;
    out_stats->exact_hits    = cache->exact_hits;
    out_stats->prefix_hits   = cache->prefix_hits;
    out_stats->misses        = cache->misses;
    out_stats->evictions     = cache->evictions;
    out_stats->tokens_reused = cache->tokens_reused;
    out_stats->tokens_total  = cache->tokens_total;
    out_stats->used_bytes    = cache->used_bytes;
    out_stats->peak_bytes    = cache->peak_bytes;
    out_stats->max_bytes     = cache->cfg.max_bytes;
    out_stats->live_entries  = cache->live_entries;
}

/* Exact causal Qwen3-style GQA + SwiGLU layer helper (supports cold prefix_len==0
 * and warm prefix_len>0 with 0-ULP bit-exact equivalence in FP32!) */
static void te_rmsnorm_rows_local(const float *x, size_t x_cap, const float *gamma,
                                  float *y, size_t y_cap,
                                  uint32_t n_rows, uint32_t dim, float eps) {
    for (uint32_t r = 0u; r < n_rows; r++) {
        const size_t off = (size_t)r * dim;
        if (off + dim > x_cap || off + dim > y_cap) break;
        const float *xr = x + off;
        float       *yr = y + off;
        double ss = 0.0;
        for (uint32_t d = 0u; d < dim; d++) ss += (double)xr[d] * (double)xr[d];
        const float inv = (float)(1.0 / sqrt(ss / (double)dim + (double)eps));
        for (uint32_t d = 0u; d < dim; d++) {
            yr[d] = xr[d] * inv * (gamma ? gamma[d] : 1.0f);
        }
    }
}

static void te_linear_f32(const float *X, size_t x_cap, const float *W,
                          float *Y, size_t y_cap,
                          uint32_t M, uint32_t N, uint32_t K) {
    for (uint32_t m = 0u; m < M; m++) {
        const size_t x_off = (size_t)m * K;
        const size_t y_off = (size_t)m * N;
        if (x_off + K > x_cap || y_off + N > y_cap) break;
        const float *xm = X + x_off;
        float       *ym = Y + y_off;
        for (uint32_t n = 0u; n < N; n++) {
            const float *wn = W + (size_t)n * K;
            double acc = 0.0;
            for (uint32_t k = 0u; k < K; k++) acc += (double)xm[k] * (double)wn[k];
            ym[n] = (float)acc;
        }
    }
}

static void te_apply_neox_rope_offset(float *x, size_t x_cap, uint32_t n_suf, uint32_t pos_offset,
                                      uint32_t n_heads, uint32_t head_dim, float theta) {
    const uint32_t half = head_dim / 2u;
    for (uint32_t t = 0u; t < n_suf; t++) {
        const double pos = (double)(pos_offset + t);
        for (uint32_t h = 0u; h < n_heads; h++) {
            const size_t off = ((size_t)t * n_heads + h) * head_dim;
            if (off + head_dim > x_cap) break;
            float *xh = x + off;
            for (uint32_t i = 0u; i < half; i++) {
                const double inv_f = 1.0 / pow((double)theta, (double)(2u * i) / (double)head_dim);
                const double ang   = pos * inv_f;
                const float  c     = (float)cos(ang);
                const float  s     = (float)sin(ang);
                const float  x0    = xh[i];
                const float  x1    = xh[i + half];
                xh[i]        = x0 * c - x1 * s;
                xh[i + half] = x1 * c + x0 * s;
            }
        }
    }
}

int q4_img_te_prefix_eval_layer_f32(const q4_img_te_causal_layer_f32_t *ly,
                                    uint32_t n_tok,
                                    uint32_t n_valid,
                                    uint32_t prefix_len,
                                    const float *k_prefix_opt,
                                    const float *v_prefix_opt,
                                    float *x_suffix_io,
                                    float *out_k_full_opt,
                                    float *out_v_full_opt) {
    if (!ly || !x_suffix_io || n_tok == 0u || n_tok > 4096u ||
        n_valid == 0u || n_valid > n_tok ||
        prefix_len >= n_tok || prefix_len > n_valid ||
        ly->hidden_size == 0u || ly->hidden_size > 16384u ||
        ly->mlp_dim == 0u || ly->mlp_dim > 65536u ||
        ly->n_heads == 0u || ly->n_heads > 128u ||
        ly->n_kv_heads == 0u || ly->n_kv_heads > 128u ||
        (ly->n_heads % ly->n_kv_heads) != 0u ||
        ly->head_dim == 0u || ly->head_dim > 512u || (ly->head_dim & 1u) != 0u ||
        !ly->in_norm || !ly->q_proj || !ly->k_proj || !ly->v_proj || !ly->o_proj ||
        !ly->post_norm || !ly->gate_proj || !ly->up_proj || !ly->down_proj) {
        return Q4_IMG_ERR_ARG;
    }
    if (prefix_len > 0u && (!k_prefix_opt || !v_prefix_opt)) {
        return Q4_IMG_ERR_ARG;
    }

    const uint32_t H      = ly->hidden_size;
    const uint32_t M      = ly->mlp_dim;
    const uint32_t n_h    = ly->n_heads;
    const uint32_t n_kvh  = ly->n_kv_heads;
    const uint32_t hd     = ly->head_dim;
    const uint32_t q_dim  = n_h * hd;
    const uint32_t kv_dim = n_kvh * hd;
    const uint32_t n_suf  = n_tok - prefix_len;
    const float    eps    = (ly->norm_eps > 0.0f) ? ly->norm_eps : 1e-6f;
    const float    theta  = (ly->rope_theta > 10.0f) ? ly->rope_theta : 1000000.0f;

    const size_t x_el   = (size_t)n_suf * H;
    const size_t q_el   = (size_t)n_suf * q_dim;
    const size_t kv_el  = (size_t)n_tok * kv_dim;
    const size_t kvs_el = (size_t)n_suf * kv_dim;
    const size_t m_el   = (size_t)n_suf * M;

    float *x_norm = (float *)calloc(x_el, sizeof(float));
    float *Q      = (float *)calloc(q_el, sizeof(float));
    float *K_full = (float *)calloc(kv_el, sizeof(float));
    float *V_full = (float *)calloc(kv_el, sizeof(float));
    float *O_attn = (float *)calloc(q_el, sizeof(float));
    float *O_proj = (float *)calloc(x_el, sizeof(float));
    float *G_buf  = (float *)calloc(m_el, sizeof(float));
    float *U_buf  = (float *)calloc(m_el, sizeof(float));
    float *scores = (float *)calloc((size_t)n_tok, sizeof(float));
    if (!x_norm || !Q || !K_full || !V_full || !O_attn || !O_proj || !G_buf || !U_buf || !scores) {
        free(x_norm); free(Q); free(K_full); free(V_full);
        free(O_attn); free(O_proj); free(G_buf); free(U_buf); free(scores);
        return Q4_IMG_ERR_OOM;
    }

    /* 1. Input RMSNorm + suffix Q/K/V projections */
    te_rmsnorm_rows_local(x_suffix_io, x_el, ly->in_norm, x_norm, x_el, n_suf, H, eps);
    te_linear_f32(x_norm, x_el, ly->q_proj, Q, q_el, n_suf, q_dim, H);

    const size_t pref_kv_el = (size_t)prefix_len * kv_dim;
    float *K_suf = K_full + pref_kv_el;
    float *V_suf = V_full + pref_kv_el;
    if (prefix_len > 0u) {
        memcpy(K_full, k_prefix_opt, pref_kv_el * sizeof(float));
        memcpy(V_full, v_prefix_opt, pref_kv_el * sizeof(float));
    }
    te_linear_f32(x_norm, x_el, ly->k_proj, K_suf, kvs_el, n_suf, kv_dim, H);
    te_linear_f32(x_norm, x_el, ly->v_proj, V_suf, kvs_el, n_suf, kv_dim, H);

    /* 2. Per-head Q/K RMSNorm + 1D NeoX RoPE at absolute positions [prefix_len..n_tok-1] */
    if (ly->q_norm) te_rmsnorm_rows_local(Q, q_el, ly->q_norm, Q, q_el, n_suf * n_h, hd, eps);
    if (ly->k_norm) te_rmsnorm_rows_local(K_suf, kvs_el, ly->k_norm, K_suf, kvs_el, n_suf * n_kvh, hd, eps);
    te_apply_neox_rope_offset(Q, q_el, n_suf, prefix_len, n_h, hd, theta);
    te_apply_neox_rope_offset(K_suf, kvs_el, n_suf, prefix_len, n_kvh, hd, theta);

    if (out_k_full_opt) memcpy(out_k_full_opt, K_full, kv_el * sizeof(float));
    if (out_v_full_opt) memcpy(out_v_full_opt, V_full, kv_el * sizeof(float));

    /* 3. Exact causal right-padded GQA attention over [0..min(q_abs, n_valid-1)] */
    const uint32_t g_ratio = n_h / n_kvh;
    const float    scale   = 1.0f / sqrtf((float)hd);
    memset(O_attn, 0, q_el * sizeof(float));

    for (uint32_t qi = 0u; qi < n_suf; qi++) {
        const uint32_t q_abs = prefix_len + qi;
        uint32_t kv_lim = (q_abs + 1u < n_valid) ? (q_abs + 1u) : n_valid;
        if (kv_lim == 0u || kv_lim > n_tok) continue;
        for (uint32_t h = 0u; h < n_h; h++) {
            const uint32_t kvh = h / g_ratio;
            const size_t q_off = ((size_t)qi * n_h + h) * hd;
            if (q_off + hd > q_el) break;
            const float *qh = Q + q_off;
            float max_s = -FLT_MAX;
            for (uint32_t kv = 0u; kv < kv_lim; kv++) {
                const size_t k_off = ((size_t)kv * n_kvh + kvh) * hd;
                if (k_off + hd > kv_el) { scores[kv] = 0.0f; continue; }
                const float *kh = K_full + k_off;
                double dot = 0.0;
                for (uint32_t d = 0u; d < hd; d++) dot += (double)qh[d] * (double)kh[d];
                const float sc = (float)dot * scale;
                scores[kv] = sc;
                if (sc > max_s) max_s = sc;
            }
            double sum_e = 0.0;
            for (uint32_t kv = 0u; kv < kv_lim; kv++) {
                const float ex = expf(scores[kv] - max_s);
                scores[kv] = ex;
                sum_e += (double)ex;
            }
            const float inv_s = (sum_e > 0.0) ? (float)(1.0 / sum_e) : 0.0f;
            float *oh = O_attn + q_off;
            for (uint32_t kv = 0u; kv < kv_lim; kv++) {
                const size_t v_off = ((size_t)kv * n_kvh + kvh) * hd;
                if (v_off + hd > kv_el) continue;
                const float w = scores[kv] * inv_s;
                const float *vh = V_full + v_off;
                for (uint32_t d = 0u; d < hd; d++) oh[d] += w * vh[d];
            }
        }
    }

    /* 4. O_proj + residual */
    te_linear_f32(O_attn, q_el, ly->o_proj, O_proj, x_el, n_suf, H, q_dim);
    for (size_t i = 0u; i < x_el; i++) x_suffix_io[i] += O_proj[i];

    /* 5. Post-norm + SwiGLU MLP + residual */
    te_rmsnorm_rows_local(x_suffix_io, x_el, ly->post_norm, x_norm, x_el, n_suf, H, eps);
    te_linear_f32(x_norm, x_el, ly->gate_proj, G_buf, m_el, n_suf, M, H);
    te_linear_f32(x_norm, x_el, ly->up_proj,   U_buf, m_el, n_suf, M, H);
    for (size_t i = 0u; i < m_el; i++) {
        const float g = G_buf[i];
        const float silu_g = g / (1.0f + expf(-g));
        G_buf[i] = silu_g * U_buf[i];
    }
    te_linear_f32(G_buf, m_el, ly->down_proj, O_proj, x_el, n_suf, H, M);
    for (size_t i = 0u; i < x_el; i++) x_suffix_io[i] += O_proj[i];

    free(x_norm); free(Q); free(K_full); free(V_full);
    free(O_attn); free(O_proj); free(G_buf); free(U_buf); free(scores);
    return Q4_IMG_OK;
}

/* =========================================================================
 * Part 2: blend_per_batch Streaming Tiled VAE Decode
 * ========================================================================= */

static float bpb_feather_1d(uint32_t pos, uint32_t len, uint32_t ov,
                            bool is_first, bool is_last, bool cosine) {
    float w = 1.0f;
    if (!is_first && ov > 0u && pos < ov) {
        float r = ((float)pos + 0.5f) / (float)ov;
        if (cosine) r = 0.5f - 0.5f * cosf(3.14159265358979323846f * r);
        if (r < w) w = r;
    }
    if (!is_last && ov > 0u && pos + ov >= len) {
        const uint32_t dist = len - 1u - pos;
        float r = ((float)dist + 0.5f) / (float)ov;
        if (cosine) r = 0.5f - 0.5f * cosf(3.14159265358979323846f * r);
        if (r < w) w = r;
    }
    return (w > 1e-4f) ? w : 1e-4f;
}

static uint8_t bpb_f32_to_u8(float v) {
    if (!isfinite(v)) return 0u;
    float s = (v * 0.5f + 0.5f) * 255.0f;
    if (s <= 0.0f) return 0u;
    if (s >= 255.0f) return 255u;
    return (uint8_t)(s + 0.5f);
}

void q4_img_vae_bpb_cfg_default(q4_img_vae_bpb_cfg_t *cfg,
                                uint32_t out_w,
                                uint32_t out_h,
                                uint32_t scale_factor) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    const uint32_t sf = (scale_factor > 0u) ? scale_factor : 16u;
    const uint32_t max_side = (out_w > out_h) ? out_w : out_h;
    cfg->scale_factor   = sf;
    cfg->tile_px        = (max_side >= 768u) ? 512u : 256u;
    cfg->overlap_px     = (cfg->tile_px >= 512u) ? 64u : 32u;
    cfg->batch_tiles    = 1u;
    cfg->cosine_feather = false; /* Exact parity with linear feathering by default */
}

static uint64_t bpb_u64_mul_sat(uint64_t a, uint64_t b) {
    if (a == 0ULL || b == 0ULL) return 0ULL;
    if (a > UINT64_MAX / b) return UINT64_MAX;
    return a * b;
}

static uint64_t bpb_u64_add_sat(uint64_t a, uint64_t b) {
    if (a > UINT64_MAX - b) return UINT64_MAX;
    return a + b;
}

uint64_t q4_img_flux2_vae_est_peak_bytes(uint32_t w_px,
                                         uint32_t h_px,
                                         uint32_t c0,
                                         uint32_t c1,
                                         uint32_t c2,
                                         uint32_t c3,
                                         bool gpu_opencl) {
    if (w_px == 0u || h_px == 0u) return 0ULL;
    const uint64_t ch0 = (c0 > 0u) ? (uint64_t)c0 : 128ULL;
    const uint64_t ch1 = (c1 > 0u) ? (uint64_t)c1 : 256ULL;
    const uint64_t ch2 = (c2 > 0u) ? (uint64_t)c2 : 512ULL;
    const uint64_t ch3 = (c3 > 0u) ? (uint64_t)c3 : 512ULL;

    const uint64_t w0  = ((uint64_t)w_px + 7ULL) / 8ULL;
    const uint64_t h0  = ((uint64_t)h_px + 7ULL) / 8ULL;
    const uint64_t sp0 = bpb_u64_mul_sat(w0, h0);

    const uint64_t sp4  = bpb_u64_mul_sat(sp0, 4ULL);
    const uint64_t sp16 = bpb_u64_mul_sat(sp0, 16ULL);
    const uint64_t sp64 = bpb_u64_mul_sat(sp0, 64ULL);

    const uint64_t cands[8] = {
        bpb_u64_mul_sat(ch3, sp0),
        bpb_u64_mul_sat(ch2, sp4),
        bpb_u64_mul_sat(ch1, sp16),
        bpb_u64_mul_sat(ch0, sp64),
        bpb_u64_mul_sat(ch3, sp4),
        bpb_u64_mul_sat(ch2, sp16),
        bpb_u64_mul_sat(ch1, sp64),
        bpb_u64_mul_sat(bpb_u64_mul_sat(3ULL, ch3), sp0)
    };
    uint64_t peak_el = cands[0];
    for (int i = 1; i < 8; i++) {
        if (cands[i] > peak_el) peak_el = cands[i];
    }

    /* OpenCL decoder keeps 3x FP32 (cur, nxt, tmp_f32) + 1x FP16 (tmp_f16) = 14 B/elem;
     * CPU/Hexagon decoder keeps 2x FP32 + conv2d/upsample staging ~= 10 B/elem. */
    const uint64_t act_bpe  = gpu_opencl ? 14ULL : 10ULL;
    const uint64_t act_b    = bpb_u64_mul_sat(peak_el, act_bpe);
    const uint64_t rgb_b    = bpb_u64_mul_sat(bpb_u64_mul_sat((uint64_t)w_px, (uint64_t)h_px),
                                              3ULL * (uint64_t)sizeof(float));
    /* Loaded BF16/FP16 VAE weights (~169 MiB) + OpenCL/host allocator overhead. */
    const uint64_t base_w_b = 192ULL * 1024ULL * 1024ULL;
    return bpb_u64_add_sat(bpb_u64_add_sat(act_b, rgb_b), base_w_b);
}

static uint32_t bpb_overlap_for_tile(uint32_t tile_px) {
    if (tile_px >= 512u) return 64u;
    if (tile_px >= 384u) return 48u;
    return 32u;
}

void q4_img_flux2_vae_plan_decode_live(uint32_t dec_w,
                                       uint32_t dec_h,
                                       uint32_t c0,
                                       uint32_t c1,
                                       uint32_t c2,
                                       uint32_t c3,
                                       bool gpu_opencl,
                                       uint64_t live_avail_bytes,
                                       bool low_ram_device,
                                       bool force_bpb,
                                       uint32_t req_tile_px,
                                       q4_img_flux2_decode_plan_t *out_plan) {
    if (!out_plan) return;
    memset(out_plan, 0, sizeof(*out_plan));
    if (dec_w == 0u || dec_h == 0u) return;

    const uint64_t k_os_floor = 1024ULL * 1024ULL * 1024ULL; /* 1.0 GiB Android LMKD reserve */
    const uint64_t full_peak  = q4_img_flux2_vae_est_peak_bytes(dec_w, dec_h, c0, c1, c2, c3,
                                                                gpu_opencl);
    const uint32_t max_side   = (dec_w > dec_h) ? dec_w : dec_h;
    const bool     can_tile   = (dec_w > 256u || dec_h > 256u);

    out_plan->full_est_peak_bytes    = full_peak;
    out_plan->planned_est_peak_bytes = full_peak;
    out_plan->live_avail_bytes       = live_avail_bytes;
    out_plan->reserve_floor_bytes    = k_os_floor;

    const bool has_req_tile = (req_tile_px >= 64u && req_tile_px <= 1024u);

    if (live_avail_bytes == 0ULL) {
        /* Non-Linux or unreadable /proc/meminfo: preserve exact legacy heuristic. */
        const bool want_bpb = force_bpb || (low_ram_device && (dec_w > 512u || dec_h > 512u));
        out_plan->use_blend_per_batch = want_bpb;
        if (want_bpb) {
            const uint32_t tpx = has_req_tile ? req_tile_px : ((max_side >= 768u) ? 512u : 256u);
            const uint32_t tw  = (tpx < dec_w) ? tpx : dec_w;
            const uint32_t th  = (tpx < dec_h) ? tpx : dec_h;
            out_plan->tile_px    = tpx;
            out_plan->overlap_px = bpb_overlap_for_tile(tpx);
            out_plan->planned_est_peak_bytes =
                q4_img_flux2_vae_est_peak_bytes(tw, th, c0, c1, c2, c3, gpu_opencl);
        }
        return;
    }

    const uint64_t usable_b = (live_avail_bytes > k_os_floor)
                            ? (live_avail_bytes - k_os_floor)
                            : 0ULL;
    const bool need_bpb_for_mem = can_tile && (full_peak > usable_b);
    const bool want_bpb = force_bpb || need_bpb_for_mem ||
                          (low_ram_device && (dec_w > 512u || dec_h > 512u));

    out_plan->use_blend_per_batch = want_bpb;
    if (!want_bpb) return;

    if (has_req_tile) {
        const uint32_t tw = (req_tile_px < dec_w) ? req_tile_px : dec_w;
        const uint32_t th = (req_tile_px < dec_h) ? req_tile_px : dec_h;
        const uint64_t tile_b  = q4_img_flux2_vae_est_peak_bytes(tw, th, c0, c1, c2, c3, gpu_opencl);
        const uint64_t strip_b = bpb_u64_mul_sat(bpb_u64_mul_sat((uint64_t)th, (uint64_t)dec_w),
                                                 4ULL * (uint64_t)sizeof(float));
        out_plan->tile_px                = req_tile_px;
        out_plan->overlap_px             = bpb_overlap_for_tile(req_tile_px);
        out_plan->planned_est_peak_bytes = bpb_u64_add_sat(tile_b, strip_b);
        return;
    }

    /* Automatic tile selection from live MemAvailable: choose the largest candidate
     * tile strictly smaller than max_side (or 256 if force_bpb on <= 256px) whose
     * activation + rolling-strip footprint fits within usable_b; fall back to 256px. */
    static const uint32_t k_cands[3] = { 512u, 384u, 256u };
    uint32_t chosen_tpx = 256u;
    uint64_t chosen_est = 0ULL;
    bool     found_fit  = false;
    for (int i = 0; i < 3; i++) {
        const uint32_t tpx = k_cands[i];
        if (tpx >= max_side && tpx > 256u) continue;
        const uint32_t tw = (tpx < dec_w) ? tpx : dec_w;
        const uint32_t th = (tpx < dec_h) ? tpx : dec_h;
        const uint64_t tile_b  = q4_img_flux2_vae_est_peak_bytes(tw, th, c0, c1, c2, c3, gpu_opencl);
        const uint64_t strip_b = bpb_u64_mul_sat(bpb_u64_mul_sat((uint64_t)th, (uint64_t)dec_w),
                                                 4ULL * (uint64_t)sizeof(float));
        const uint64_t tot_b   = bpb_u64_add_sat(tile_b, strip_b);
        chosen_tpx = tpx;
        chosen_est = tot_b;
        if (tot_b <= usable_b) {
            found_fit = true;
            break;
        }
    }
    if (!found_fit) {
        const uint32_t tw = (256u < dec_w) ? 256u : dec_w;
        const uint32_t th = (256u < dec_h) ? 256u : dec_h;
        const uint64_t tile_b  = q4_img_flux2_vae_est_peak_bytes(tw, th, c0, c1, c2, c3, gpu_opencl);
        const uint64_t strip_b = bpb_u64_mul_sat(bpb_u64_mul_sat((uint64_t)th, (uint64_t)dec_w),
                                                 4ULL * (uint64_t)sizeof(float));
        chosen_tpx = 256u;
        chosen_est = bpb_u64_add_sat(tile_b, strip_b);
    }

    out_plan->tile_px                = chosen_tpx;
    out_plan->overlap_px             = bpb_overlap_for_tile(chosen_tpx);
    out_plan->planned_est_peak_bytes = chosen_est;
}

static uint32_t bpb_count_tiles_1d(uint32_t total_lat, uint32_t tile_lat, uint32_t stride_lat) {
    if (total_lat <= tile_lat) return 1u;
    uint32_t cnt = 0u;
    for (uint32_t p0 = 0u; p0 < total_lat; ) {
        uint32_t p1 = p0 + tile_lat;
        cnt++;
        if (p1 >= total_lat) break;
        p0 += stride_lat;
    }
    return cnt;
}

int q4_img_vae_bpb_estimate_memory(uint32_t out_w,
                                   uint32_t out_h,
                                   uint32_t c_lat,
                                   uint32_t c_out,
                                   uint32_t vae_c0,
                                   uint32_t vae_c1,
                                   const q4_img_vae_bpb_cfg_t *cfg,
                                   q4_img_vae_bpb_mem_report_t *out_rep) {
    if (!cfg || !out_rep || out_w == 0u || out_h == 0u || c_lat == 0u ||
        c_out == 0u || cfg->scale_factor == 0u ||
        (out_w % cfg->scale_factor) != 0u || (out_h % cfg->scale_factor) != 0u) {
        return Q4_IMG_ERR_ARG;
    }
    memset(out_rep, 0, sizeof(*out_rep));

    const uint32_t sf       = cfg->scale_factor;
    const uint32_t w_lat    = out_w / sf;
    const uint32_t h_lat    = out_h / sf;
    uint32_t tile_lat = (cfg->tile_px >= sf) ? (cfg->tile_px / sf) : ((h_lat > w_lat) ? h_lat : w_lat);
    if (tile_lat == 0u) tile_lat = 1u;
    uint32_t ov_lat = cfg->overlap_px / sf;
    if (ov_lat >= tile_lat) ov_lat = (tile_lat > 1u) ? (tile_lat / 2u) : 0u;
    const uint32_t stride_lat = (tile_lat > ov_lat) ? (tile_lat - ov_lat) : 1u;

    const uint32_t tile_w_lat = (tile_lat < w_lat) ? tile_lat : w_lat;
    const uint32_t tile_h_lat = (tile_lat < h_lat) ? tile_lat : h_lat;
    const uint32_t tile_w     = tile_w_lat * sf;
    const uint32_t tile_h     = tile_h_lat * sf;
    const uint32_t tx         = bpb_count_tiles_1d(w_lat, tile_lat, stride_lat);
    const uint32_t ty         = bpb_count_tiles_1d(h_lat, tile_lat, stride_lat);
    const uint32_t n_tiles    = tx * ty;
    const uint32_t batch      = (cfg->batch_tiles > 0u) ? cfg->batch_tiles : 1u;

    /* AutoencoderKLFlux2 activation scratch: 3x FP32 (cur, nxt, tmp_f32) + 1x FP16 (tmp_f16)
     * = 14 bytes/elem across peak upsample channel count (max(C0, C1) at full spatial tile!). */
    const uint32_t peak_c = (vae_c1 > vae_c0) ? vae_c1 : (vae_c0 ? vae_c0 : 192u);
    const size_t full_sp  = (size_t)out_w * (size_t)out_h;
    const size_t tile_sp  = (size_t)tile_w * (size_t)tile_h;
    const size_t bytes_per_act_el = 3u * sizeof(float) + sizeof(uint16_t); /* 14 B */

    const size_t naive_untiled_vae = (size_t)peak_c * full_sp * bytes_per_act_el;
    const size_t bpb_tile_vae      = (size_t)peak_c * tile_sp * bytes_per_act_el;

    const size_t one_tile_io       = ((size_t)c_lat * tile_w_lat * tile_h_lat +
                                      (size_t)c_out * tile_sp) * sizeof(float);
    const size_t naive_all_stitch  = (size_t)n_tiles * one_tile_io +
                                     ((size_t)c_out + 1u) * full_sp * sizeof(float);
    const size_t strip_sp          = (size_t)tile_h * (size_t)out_w;
    const size_t bpb_stitch        = (size_t)batch * one_tile_io +
                                     ((size_t)c_out + 1u) * strip_sp * sizeof(float);

    out_rep->out_w                           = out_w;
    out_rep->out_h                           = out_h;
    out_rep->tile_w                          = tile_w;
    out_rep->tile_h                          = tile_h;
    out_rep->tiles_x                         = tx;
    out_rep->tiles_y                         = ty;
    out_rep->total_tiles                     = n_tiles;
    out_rep->naive_untiled_vae_scratch_bytes = naive_untiled_vae;
    out_rep->naive_alltiles_stitch_bytes     = naive_all_stitch;
    out_rep->bpb_tile_vae_scratch_bytes      = bpb_tile_vae;
    out_rep->bpb_stitch_scratch_bytes        = bpb_stitch;
    out_rep->total_naive_bytes               = naive_untiled_vae + naive_all_stitch;
    out_rep->total_bpb_bytes                 = bpb_tile_vae + bpb_stitch;
    if (out_rep->total_naive_bytes > 0u) {
        out_rep->scratch_reduction_pct =
            100.0 * ((double)out_rep->total_naive_bytes - (double)out_rep->total_bpb_bytes) /
            (double)out_rep->total_naive_bytes;
    }
    if (naive_all_stitch > 0u) {
        out_rep->stitch_reduction_pct =
            100.0 * ((double)naive_all_stitch - (double)bpb_stitch) / (double)naive_all_stitch;
    }
    return Q4_IMG_OK;
}

typedef struct bpb_tile_job {
    uint32_t lx0, lw;
    bool     x_first, x_last;
} bpb_tile_job_t;

static int vae_bpb_decode_internal(const float *latents_chw,
                                   uint32_t c_lat,
                                   uint32_t h_lat,
                                   uint32_t w_lat,
                                   uint32_t c_out,
                                   const q4_img_vae_bpb_cfg_t *cfg,
                                   q4_img_vae_bpb_tile_fn tile_fn,
                                   void *user,
                                   float *out_chw_f32,
                                   uint8_t *out_rgb_u8,
                                   q4_img_vae_bpb_stats_t *out_stats) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!latents_chw || !cfg || !tile_fn || (!out_chw_f32 && !out_rgb_u8) ||
        c_lat == 0u || h_lat == 0u || w_lat == 0u || c_out == 0u || c_out > 4u ||
        cfg->scale_factor == 0u || h_lat > 4096u || w_lat > 4096u) {
        return Q4_IMG_ERR_ARG;
    }
    if (out_rgb_u8 && c_out != 3u) return Q4_IMG_ERR_ARG;

    const uint32_t sf = cfg->scale_factor;
    if (h_lat > 16384u / sf || w_lat > 16384u / sf) return Q4_IMG_ERR_ARG;
    const uint32_t out_h = h_lat * sf;
    const uint32_t out_w = w_lat * sf;
    const size_t   out_sp = (size_t)out_h * (size_t)out_w;
    const size_t   lat_sp = (size_t)h_lat * (size_t)w_lat;

    uint32_t tile_lat = (cfg->tile_px >= sf) ? (cfg->tile_px / sf) : ((h_lat > w_lat) ? h_lat : w_lat);
    if (tile_lat == 0u) tile_lat = 1u;
    uint32_t ov_lat = cfg->overlap_px / sf;
    if (ov_lat >= tile_lat) ov_lat = (tile_lat > 1u) ? (tile_lat / 2u) : 0u;
    const uint32_t stride_lat = (tile_lat > ov_lat) ? (tile_lat - ov_lat) : 1u;

    const uint32_t max_lh  = (tile_lat < h_lat) ? tile_lat : h_lat;
    const uint32_t max_lw  = (tile_lat < w_lat) ? tile_lat : w_lat;
    const uint32_t strip_h = max_lh * sf;
    const uint32_t max_tw  = max_lw * sf;
    const uint32_t ov_px   = ov_lat * sf;
    const uint32_t batch_cap = (cfg->batch_tiles >= 1u && cfg->batch_tiles <= 4u)
                             ? cfg->batch_tiles : 1u;

    size_t strip_sp = 0u, strip_acc_b = 0u, strip_w_b = 0u;
    size_t tile_in_el = 0u, tile_out_el = 0u, tile_in_b = 0u, tile_out_b = 0u;
    if (!pc_mul_size((size_t)strip_h, (size_t)out_w, &strip_sp) ||
        !pc_mul_size(strip_sp, (size_t)c_out * sizeof(float), &strip_acc_b) ||
        !pc_mul_size(strip_sp, sizeof(float), &strip_w_b) ||
        !pc_mul_size((size_t)c_lat, (size_t)max_lh * (size_t)max_lw, &tile_in_el) ||
        !pc_mul_size(tile_in_el, (size_t)batch_cap * sizeof(float), &tile_in_b) ||
        !pc_mul_size((size_t)c_out, (size_t)strip_h * (size_t)max_tw, &tile_out_el) ||
        !pc_mul_size(tile_out_el, (size_t)batch_cap * sizeof(float), &tile_out_b)) {
        return Q4_IMG_ERR_OOM;
    }

    /* Rolling row-strip accumulator: height == strip_h (NOT full out_h!) */
    const size_t strip_acc_el = strip_sp * (size_t)c_out;
    if (strip_sp == 0u || strip_acc_el == 0u) return Q4_IMG_ERR_ARG;
    float *strip_acc = (float *)calloc(strip_acc_el, sizeof(float));
    float *strip_w   = (float *)calloc(strip_sp, sizeof(float));
    float *tile_in   = (float *)malloc(tile_in_b);
    float *tile_out  = (float *)malloc(tile_out_b);
    if (!strip_acc || !strip_w || !tile_in || !tile_out) {
        free(strip_acc); free(strip_w); free(tile_in); free(tile_out);
        return Q4_IMG_ERR_OOM;
    }

    const size_t peak_stitch_bytes = strip_acc_b + strip_w_b + tile_in_b + tile_out_b;
    const uint32_t tx = bpb_count_tiles_1d(w_lat, tile_lat, stride_lat);
    const uint32_t ty = bpb_count_tiles_1d(h_lat, tile_lat, stride_lat);
    const size_t naive_stitch_bytes =
        (size_t)(tx * ty) * (tile_in_el + tile_out_el) * sizeof(float) +
        ((size_t)c_out + 1u) * out_sp * sizeof(float);

    /* Pre-list horizontal tile spans for each row band */
    bpb_tile_job_t *x_jobs = (bpb_tile_job_t *)malloc((size_t)tx * sizeof(bpb_tile_job_t));
    if (!x_jobs) {
        free(strip_acc); free(strip_w); free(tile_in); free(tile_out);
        return Q4_IMG_ERR_OOM;
    }
    uint32_t n_x = 0u;
    for (uint32_t lx0 = 0u; lx0 < w_lat && n_x < tx; ) {
        uint32_t lx1 = lx0 + tile_lat;
        if (lx1 > w_lat) {
            lx1 = w_lat;
            lx0 = (w_lat > tile_lat) ? (w_lat - tile_lat) : 0u;
        }
        x_jobs[n_x].lx0     = lx0;
        x_jobs[n_x].lw      = lx1 - lx0;
        x_jobs[n_x].x_first = (lx0 == 0u);
        x_jobs[n_x].x_last  = (lx1 == w_lat);
        n_x++;
        if (lx1 == w_lat) break;
        lx0 += stride_lat;
    }

    int      rc            = Q4_IMG_OK;
    uint32_t flushed_y     = 0u;
    uint32_t tiles_decoded = 0u;
    uint32_t bands_flushed = 0u;

    for (uint32_t ly0 = 0u; ly0 < h_lat && rc == Q4_IMG_OK; ) {
        uint32_t ly1 = ly0 + tile_lat;
        if (ly1 > h_lat) {
            ly1 = h_lat;
            ly0 = (h_lat > tile_lat) ? (h_lat - tile_lat) : 0u;
        }
        const uint32_t lh      = ly1 - ly0;
        const bool     y_first = (ly0 == 0u);
        const bool     y_last  = (ly1 == h_lat);
        const uint32_t oy0     = ly0 * sf;
        const uint32_t th      = lh * sf;

        /* Determine exact next row-band start so we know which rows can flush immediately */
        uint32_t flush_end_y = out_h;
        if (!y_last) {
            uint32_t next_ly0 = ly0 + stride_lat;
            if (next_ly0 + tile_lat > h_lat) {
                next_ly0 = (h_lat > tile_lat) ? (h_lat - tile_lat) : 0u;
            }
            flush_end_y = next_ly0 * sf;
        }

        /* Process horizontal tiles in micro-batches of batch_cap, blending IMMEDIATELY per batch! */
        for (uint32_t xi = 0u; xi < n_x && rc == Q4_IMG_OK; xi += batch_cap) {
            const uint32_t nb = (xi + batch_cap <= n_x) ? batch_cap : (n_x - xi);

            /* 1. Extract & decode batch tiles */
            for (uint32_t b = 0u; b < nb && rc == Q4_IMG_OK; b++) {
                const bpb_tile_job_t *xj = &x_jobs[xi + b];
                float *tin  = tile_in  + (size_t)b * tile_in_el;
                float *tout = tile_out + (size_t)b * tile_out_el;
                for (uint32_t ch = 0u; ch < c_lat; ch++) {
                    const float *src_ch = latents_chw + (size_t)ch * lat_sp;
                    float       *dst_ch = tin + (size_t)ch * lh * xj->lw;
                    for (uint32_t r = 0u; r < lh; r++) {
                        memcpy(dst_ch + (size_t)r * xj->lw,
                               src_ch + (size_t)(ly0 + r) * w_lat + xj->lx0,
                               (size_t)xj->lw * sizeof(float));
                    }
                }
                const uint32_t tw = xj->lw * sf;
                rc = tile_fn(tin, c_lat, lh, xj->lw, tout, c_out, th, tw, user);
                if (rc == Q4_IMG_OK) tiles_decoded++;
            }

            /* 2. blend_per_batch: accumulate directly into circular rolling row-strip */
            for (uint32_t b = 0u; b < nb && rc == Q4_IMG_OK; b++) {
                const bpb_tile_job_t *xj = &x_jobs[xi + b];
                if (xj->lx0 >= w_lat || xj->lw == 0u || xj->lw > max_lw || xj->lw > w_lat - xj->lx0) {
                    rc = Q4_IMG_ERR_FORMAT;
                    break;
                }
                const float *tout = tile_out + (size_t)b * tile_out_el;
                const uint32_t ox0 = xj->lx0 * sf;
                const uint32_t tw  = xj->lw * sf;
                const size_t   tsp = (size_t)th * (size_t)tw;
                if (ox0 >= out_w || tw > out_w - ox0 || (size_t)c_out * tsp > tile_out_el) {
                    rc = Q4_IMG_ERR_FORMAT;
                    break;
                }

                for (uint32_t ty_i = 0u; ty_i < th; ty_i++) {
                    const float    wy    = bpb_feather_1d(ty_i, th, ov_px, y_first, y_last, cfg->cosine_feather);
                    const uint32_t gy    = oy0 + ty_i;
                    const uint32_t sloty = gy % strip_h;
                    const size_t   drow  = (size_t)sloty * out_w + ox0;
                    const size_t   srow  = (size_t)ty_i * tw;
                    for (uint32_t tx_i = 0u; tx_i < tw; tx_i++) {
                        const float  wt = wy * bpb_feather_1d(tx_i, tw, ov_px, xj->x_first, xj->x_last, cfg->cosine_feather);
                        const size_t di = drow + tx_i;
                        const size_t si = srow + tx_i;
                        if (di >= strip_sp || si >= tsp) continue;
                        for (uint32_t ch = 0u; ch < c_out; ch++) {
                            const size_t sa_i = (size_t)ch * strip_sp + di;
                            const size_t to_i = (size_t)ch * tsp + si;
                            if (sa_i < strip_acc_el && to_i < tile_out_el) {
                                strip_acc[sa_i] += tout[to_i] * wt;
                            }
                        }
                        strip_w[di] += wt;
                    }
                }
            }
        }

        /* 3. Flush finalized rows [flushed_y .. flush_end_y) and immediately recycle slots! */
        if (rc == Q4_IMG_OK && flush_end_y > flushed_y) {
            for (uint32_t gy = flushed_y; gy < flush_end_y; gy++) {
                const uint32_t sloty = gy % strip_h;
                const size_t   sbase = (size_t)sloty * out_w;
                const size_t   gbase = (size_t)gy * out_w;
                for (uint32_t gx = 0u; gx < out_w; gx++) {
                    const size_t si  = sbase + gx;
                    const float  w   = strip_w[si];
                    const float  inv = (w > 1e-12f) ? (1.0f / w) : 1.0f;
                    if (out_chw_f32) {
                        for (uint32_t ch = 0u; ch < c_out; ch++) {
                            const size_t ch_s = (size_t)ch * strip_sp + si;
                            out_chw_f32[(size_t)ch * out_sp + gbase + gx] = strip_acc[ch_s] * inv;
                            strip_acc[ch_s] = 0.0f;
                        }
                    } else if (out_rgb_u8) {
                        const size_t po = (gbase + gx) * 3u;
                        for (uint32_t ch = 0u; ch < 3u; ch++) {
                            const size_t ch_s = (size_t)ch * strip_sp + si;
                            out_rgb_u8[po + ch] = bpb_f32_to_u8(strip_acc[ch_s] * inv);
                            strip_acc[ch_s] = 0.0f;
                        }
                    }
                    strip_w[si] = 0.0f;
                }
            }
            flushed_y = flush_end_y;
            bands_flushed++;
        }

        if (y_last) break;
        ly0 += stride_lat;
    }

    if (rc == Q4_IMG_OK && out_stats) {
        out_stats->tiles_decoded      = tiles_decoded;
        out_stats->row_bands_flushed  = bands_flushed;
        out_stats->peak_stitch_bytes  = peak_stitch_bytes;
        out_stats->naive_stitch_bytes = naive_stitch_bytes;
        if (naive_stitch_bytes > 0u && naive_stitch_bytes >= peak_stitch_bytes) {
            out_stats->stitch_savings_pct =
                100.0 * (double)(naive_stitch_bytes - peak_stitch_bytes) / (double)naive_stitch_bytes;
        }
    }

    free(x_jobs);
    free(strip_acc);
    free(strip_w);
    free(tile_in);
    free(tile_out);
    return rc;
}

int q4_img_vae_decode_blend_per_batch_f32(const float *latents_chw,
                                          uint32_t c_lat,
                                          uint32_t h_lat,
                                          uint32_t w_lat,
                                          uint32_t c_out,
                                          const q4_img_vae_bpb_cfg_t *cfg,
                                          q4_img_vae_bpb_tile_fn tile_fn,
                                          void *user,
                                          float *out_chw_f32,
                                          q4_img_vae_bpb_stats_t *out_stats) {
    return vae_bpb_decode_internal(latents_chw, c_lat, h_lat, w_lat, c_out,
                                   cfg, tile_fn, user, out_chw_f32, NULL, out_stats);
}

int q4_img_vae_decode_blend_per_batch_rgb_u8(const float *latents_chw,
                                             uint32_t c_lat,
                                             uint32_t h_lat,
                                             uint32_t w_lat,
                                             const q4_img_vae_bpb_cfg_t *cfg,
                                             q4_img_vae_bpb_tile_fn tile_fn,
                                             void *user,
                                             uint8_t *out_rgb_u8,
                                             q4_img_vae_bpb_stats_t *out_stats) {
    return vae_bpb_decode_internal(latents_chw, c_lat, h_lat, w_lat, 3u,
                                   cfg, tile_fn, user, NULL, out_rgb_u8, out_stats);
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
