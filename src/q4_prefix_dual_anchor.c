/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * src/q4_prefix_dual_anchor.c - Clean-Room [CR-1] Sticky Landmark Context Folding +
 *   Dual-Anchor (P_sys+tools + P_landmark + P_pre_think + P_end) Hybrid GDN+QSA
 *   Prefix Checkpointing (bridging q4_gdn_ckpt_ring + q4_gdn_dasc + q4_prefill_evict)
 *   AND #3825 sSAM -> HorizonKV Exact 2-Page Force-Include Bridge
 */
#define _GNU_SOURCE
#if !defined(__CPROVER__) && !defined(_FILE_OFFSET_BITS)
#define _FILE_OFFSET_BITS 64
#endif

#include "q4_prefix_dual_anchor.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef O_NOFOLLOW
#define O_NOFOLLOW 0
#endif
#ifndef O_CLOEXEC
#define O_CLOEXEC 0
#endif
#ifndef O_DIRECTORY
#define O_DIRECTORY 0
#endif

static _Atomic uint64_t g_pda_tmp_seq = 0;

_Static_assert(sizeof(off_t) >= 8, "q4_prefix_dual_anchor.c requires 64-bit off_t");

/* Fixed 96-byte identity + RNG sub-header at start of Q4DA spill payload:
 *   [0..31]  model_fp_sha256[32]
 *   [32..63] media_digest[32]
 *   [64..95] rng_state[4] (LE u64) */
#define PDA_SPILL_ID_BYTES  96u
#define PDA_SPILL_FLAG_DASC (1u << 0)

/* =========================================================================
 * 0. Portable LE Serialization, Constant-Time Compare, CRC32 & FNV-1a 64
 * ========================================================================= */

static inline void pda_wr_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8u) & 0xFFu);
}

static inline void pda_wr_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8u) & 0xFFu);
    p[2] = (uint8_t)((v >> 16u) & 0xFFu);
    p[3] = (uint8_t)((v >> 24u) & 0xFFu);
}

static inline void pda_wr_u64_le(uint8_t *p, uint64_t v) {
    for (uint32_t i = 0u; i < 8u; ++i) {
        p[i] = (uint8_t)((v >> (i * 8u)) & 0xFFu);
    }
}

static inline uint16_t pda_rd_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8u));
}

static inline uint32_t pda_rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8u) |
           ((uint32_t)p[2] << 16u) |
           ((uint32_t)p[3] << 24u);
}

static inline uint64_t pda_rd_u64_le(const uint8_t *p) {
    uint64_t v = 0ULL;
    for (uint32_t i = 0u; i < 8u; ++i) {
        v |= ((uint64_t)p[i]) << (i * 8u);
    }
    return v;
}

static bool pda_ct_memeq(const uint8_t *a, const uint8_t *b, size_t len) {
    if (len == 0u) return true;
    if (!a || !b) return false;
    volatile uint8_t diff = 0u;
    for (size_t i = 0u; i < len; ++i) {
        diff = (uint8_t)(diff | (uint8_t)(a[i] ^ b[i]));
    }
    return diff == 0u;
}

/* Thread-safe table-free bitwise IEEE 802.3 CRC32 (zero static mutable LUTs). */
static uint32_t pda_crc32_update(uint32_t crc_state, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = crc_state;
    for (size_t i = 0u; i < len; ++i) {
        crc ^= (uint32_t)p[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = (uint32_t)-(int32_t)(crc & 1u);
            crc = (crc >> 1u) ^ (0xEDB88320u & mask);
        }
    }
    return crc;
}

static uint32_t pda_crc32_buf(const void *data, size_t len) {
    return ~pda_crc32_update(0xFFFFFFFFu, data, len);
}

static uint64_t pda_fnv64_tokens(const int32_t *tokens, uint32_t n_tokens) {
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0u; i < n_tokens; ++i) {
        uint32_t u = (uint32_t)tokens[i];
        uint8_t le[4];
        pda_wr_u32_le(le, u);
        for (uint32_t b = 0u; b < 4u; ++b) {
            h ^= (uint64_t)le[b];
            h *= 1099511628211ULL;
        }
    }
    return h;
}

static uint64_t pda_mix_epochs(uint64_t owner_epoch, uint64_t fold_epoch) {
    /* Deterministic bijective-style mix so q4_gdn_ckpt_ring rejects stale fold_epochs fail-closed. */
    uint64_t x = owner_epoch ^ (fold_epoch * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
    x ^= x >> 30u;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27u;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31u;
    return x;
}

static inline bool pda_u64_add_checked(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return false;
    *out = a + b;
    return true;
}

static inline bool pda_u64_fits_size(uint64_t v) {
#if SIZE_MAX < UINT64_MAX
    return v <= (uint64_t)SIZE_MAX;
#else
    (void)v;
    return true;
#endif
}

static bool pda_state_total_bytes(const q4_prefix_state_t *st, uint32_t n_tokens, uint64_t *out) {
    if (!st || !out) return false;
    const uint64_t secs[6] = {
        (uint64_t)n_tokens * (uint64_t)sizeof(int32_t),
        st->kv_bytes,
        st->gdn_s_bytes,
        st->gdn_conv_bytes,
        st->ple_conv_bytes,
        st->aux_bytes
    };
    uint64_t sum = 0ULL;
    for (int i = 0; i < 6; ++i) {
        if (!pda_u64_add_checked(sum, secs[i], &sum)) return false;
    }
    *out = sum;
    return true;
}

static bool pda_state_validate_ptrs(const q4_prefix_state_t *st) {
    if (!st) return false;
    if (st->kv_bytes       > 0ULL && (!st->kv_data       || !pda_u64_fits_size(st->kv_bytes)))       return false;
    if (st->gdn_s_bytes    > 0ULL && (!st->gdn_s_data    || !pda_u64_fits_size(st->gdn_s_bytes)))    return false;
    if (st->gdn_conv_bytes > 0ULL && (!st->gdn_conv_data || !pda_u64_fits_size(st->gdn_conv_bytes))) return false;
    if (st->ple_conv_bytes > 0ULL && (!st->ple_conv_data || !pda_u64_fits_size(st->ple_conv_bytes))) return false;
    if (st->aux_bytes      > 0ULL && (!st->aux_data      || !pda_u64_fits_size(st->aux_bytes)))      return false;
    return true;
}

static int pda_clone_state(const q4_prefix_state_t *src, q4_prefix_state_t *dst) {
    if (!src || !dst || !pda_state_validate_ptrs(src)) return Q4_PDA_ERR_INVALID_ARG;
    memset(dst, 0, sizeof(*dst));
    *dst               = *src;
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
        { src->aux_data,      &dst->aux_data,      src->aux_bytes      }
    };
    for (int i = 0; i < 5; ++i) {
        if (bufs[i].n == 0ULL) continue;
        if (!pda_u64_fits_size(bufs[i].n)) {
            q4_prefix_state_free(dst);
            return Q4_PDA_ERR_OVERFLOW;
        }
        uint8_t *cp = (uint8_t *)malloc((size_t)bufs[i].n);
        if (!cp) {
            q4_prefix_state_free(dst);
            return Q4_PDA_ERR_OOM;
        }
        memcpy(cp, bufs[i].s, (size_t)bufs[i].n);
        *bufs[i].d = cp;
    }
    return Q4_PDA_OK;
}

static bool pda_dasc_has_pruned_heads(const q4_prefix_state_t *st) {
    if (!st || st->gdn_state_dtype != Q4_GDN_STATE_DTYPE_DASC || !st->gdn_s_data) {
        return false;
    }
    if (!pda_u64_fits_size(st->gdn_s_bytes)) return true;
    q4_dasc_peek_info_t pi;
    if (q4_dasc_peek_header(st->gdn_s_data, (size_t)st->gdn_s_bytes, &pi) != 0) {
        return true; /* Corrupt/unparseable DASC fails closed under strict mode */
    }
    const uint64_t total_heads = (uint64_t)pi.n_layers * (uint64_t)pi.n_heads;
    return (uint64_t)pi.kept_heads < total_heads;
}

/* =========================================================================
 * 1. [CR-1] Sticky Landmark Context Folding Implementation
 * ========================================================================= */

struct q4_sticky_landmark {
    pthread_mutex_t  mu;
    q4_landmark_cfg_t cfg;
    bool             has_landmark;
    uint64_t         fold_epoch;
    int32_t         *sys_tokens;
    uint32_t         n_sys_tokens;
    int32_t         *sum_tokens;
    uint32_t         n_sum_tokens;
    uint64_t         landmark_fnv64;
    uint64_t         total_folds;
    uint64_t         total_refolds;
    uint64_t         total_tokens_folded;
    uint64_t         verbatim_blocks;
    uint64_t         prefix_hits;
    uint64_t         prefix_divergences;
};

void q4_landmark_cfg_default(q4_landmark_cfg_t *cfg, uint32_t max_ctx_tokens) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_ctx_tokens       = (max_ctx_tokens > 0u) ? max_ctx_tokens : 8192u;
    cfg->fold_trigger_ratio   = Q4_LANDMARK_DEF_TRIGGER_RATIO;
    cfg->min_fold_span_toks   = Q4_LANDMARK_DEF_MIN_FOLD_SPAN;
    cfg->preserve_recent_toks = Q4_LANDMARK_DEF_PRESERVE_RECENT;
    cfg->strict_no_fold       = false;
}

static bool landmark_cfg_valid(const q4_landmark_cfg_t *cfg) {
    if (!cfg || cfg->max_ctx_tokens == 0u || cfg->max_ctx_tokens > Q4_PDA_MAX_TOKENS) {
        return false;
    }
    if (!isfinite(cfg->fold_trigger_ratio) ||
        cfg->fold_trigger_ratio <= 0.10f ||
        cfg->fold_trigger_ratio > 0.98f) {
        return false;
    }
    if (cfg->min_fold_span_toks == 0u) return false;
    return true;
}

q4_sticky_landmark_t *q4_landmark_create(const q4_landmark_cfg_t *cfg_in) {
    q4_landmark_cfg_t cfg;
    if (cfg_in) {
        cfg = *cfg_in;
    } else {
        q4_landmark_cfg_default(&cfg, 8192u);
    }
    if (!landmark_cfg_valid(&cfg)) return NULL;

    q4_sticky_landmark_t *lm = (q4_sticky_landmark_t *)calloc(1u, sizeof(*lm));
    if (!lm) return NULL;
    if (pthread_mutex_init(&lm->mu, NULL) != 0) {
        free(lm);
        return NULL;
    }
    lm->cfg = cfg;
    return lm;
}

void q4_landmark_destroy(q4_sticky_landmark_t *lm) {
    if (!lm) return;
    pthread_mutex_lock(&lm->mu);
    free(lm->sys_tokens);
    free(lm->sum_tokens);
    lm->sys_tokens = NULL;
    lm->sum_tokens = NULL;
    pthread_mutex_unlock(&lm->mu);
    pthread_mutex_destroy(&lm->mu);
    free(lm);
}

void q4_landmark_reset(q4_sticky_landmark_t *lm) {
    if (!lm) return;
    pthread_mutex_lock(&lm->mu);
    free(lm->sys_tokens);
    free(lm->sum_tokens);
    lm->sys_tokens     = NULL;
    lm->sum_tokens     = NULL;
    lm->n_sys_tokens   = 0u;
    lm->n_sum_tokens   = 0u;
    lm->has_landmark   = false;
    lm->landmark_fnv64 = 0ULL;
    lm->fold_epoch++;
    pthread_mutex_unlock(&lm->mu);
}

int q4_landmark_set_strict_no_fold(q4_sticky_landmark_t *lm, bool strict) {
    if (!lm) return Q4_PDA_ERR_INVALID_ARG;
    pthread_mutex_lock(&lm->mu);
    lm->cfg.strict_no_fold = strict;
    pthread_mutex_unlock(&lm->mu);
    return Q4_PDA_OK;
}

int q4_landmark_plan_fold(q4_sticky_landmark_t *lm,
                          uint32_t cur_tokens,
                          uint32_t sys_tools_end,
                          q4_landmark_fold_plan_t *out_plan) {
    if (out_plan) memset(out_plan, 0, sizeof(*out_plan));
    if (!lm || !out_plan) return Q4_PDA_ERR_INVALID_ARG;
    if (sys_tools_end > cur_tokens) return Q4_PDA_ERR_INVALID_ARG;

    pthread_mutex_lock(&lm->mu);
    const double trig_d = floor((double)lm->cfg.max_ctx_tokens * (double)lm->cfg.fold_trigger_ratio);
    uint32_t trig = (trig_d >= 1.0) ? (uint32_t)trig_d : 1u;
    if (trig > lm->cfg.max_ctx_tokens) trig = lm->cfg.max_ctx_tokens;

    out_plan->sys_tools_end  = sys_tools_end;
    out_plan->trigger_tokens = trig;
    out_plan->is_refold      = lm->has_landmark;

    if (lm->cfg.strict_no_fold) {
        out_plan->decision = Q4_LANDMARK_BLOCKED_VERBATIM;
        if (cur_tokens >= trig) {
            lm->verbatim_blocks++;
        }
        pthread_mutex_unlock(&lm->mu);
        return Q4_PDA_OK;
    }

    if (cur_tokens < trig) {
        out_plan->decision = Q4_LANDMARK_NO_FOLD;
        pthread_mutex_unlock(&lm->mu);
        return Q4_PDA_OK;
    }

    const uint32_t recent_start = (cur_tokens > lm->cfg.preserve_recent_toks)
                                ? (cur_tokens - lm->cfg.preserve_recent_toks)
                                : sys_tools_end;
    if (recent_start <= sys_tools_end ||
        (recent_start - sys_tools_end) < lm->cfg.min_fold_span_toks) {
        out_plan->decision = Q4_LANDMARK_NO_FOLD;
        pthread_mutex_unlock(&lm->mu);
        return Q4_PDA_OK;
    }

    out_plan->decision          = Q4_LANDMARK_SHOULD_FOLD;
    out_plan->fold_src_start    = sys_tools_end;
    out_plan->fold_src_end      = recent_start;
    out_plan->recent_tail_start = recent_start;
    pthread_mutex_unlock(&lm->mu);
    return Q4_PDA_OK;
}

int q4_landmark_commit_fold(q4_sticky_landmark_t *lm,
                            const int32_t *sys_tools_tokens,
                            uint32_t n_sys_tools,
                            const int32_t *summary_tokens,
                            uint32_t n_summary,
                            uint32_t original_folded_tokens,
                            uint64_t *out_fold_epoch_opt) {
    if (out_fold_epoch_opt) *out_fold_epoch_opt = 0ULL;
    if (!lm || !summary_tokens || n_summary == 0u) return Q4_PDA_ERR_INVALID_ARG;
    if (n_sys_tools > 0u && !sys_tools_tokens) return Q4_PDA_ERR_INVALID_ARG;
    if ((uint64_t)n_sys_tools + (uint64_t)n_summary > (uint64_t)Q4_PDA_MAX_TOKENS) {
        return Q4_PDA_ERR_OVERFLOW;
    }

    pthread_mutex_lock(&lm->mu);
    if (lm->cfg.strict_no_fold) {
        lm->verbatim_blocks++;
        pthread_mutex_unlock(&lm->mu);
        return Q4_PDA_ERR_BLOCKED_VERBATIM;
    }
    if ((uint64_t)n_sys_tools + (uint64_t)n_summary >= (uint64_t)lm->cfg.max_ctx_tokens) {
        pthread_mutex_unlock(&lm->mu);
        return Q4_PDA_ERR_BUDGET;
    }

    int32_t *new_sys = NULL;
    if (n_sys_tools > 0u) {
        new_sys = (int32_t *)malloc((size_t)n_sys_tools * sizeof(int32_t));
        if (!new_sys) {
            pthread_mutex_unlock(&lm->mu);
            return Q4_PDA_ERR_OOM;
        }
        memcpy(new_sys, sys_tools_tokens, (size_t)n_sys_tools * sizeof(int32_t));
    }
    int32_t *new_sum = (int32_t *)malloc((size_t)n_summary * sizeof(int32_t));
    if (!new_sum) {
        free(new_sys);
        pthread_mutex_unlock(&lm->mu);
        return Q4_PDA_ERR_OOM;
    }
    memcpy(new_sum, summary_tokens, (size_t)n_summary * sizeof(int32_t));

    /* Compute combined canonical FNV-1a 64 hash over [sys || sum] */
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0u; i < n_sys_tools; ++i) {
        uint8_t le[4];
        pda_wr_u32_le(le, (uint32_t)new_sys[i]);
        for (uint32_t b = 0u; b < 4u; ++b) {
            h ^= (uint64_t)le[b];
            h *= 1099511628211ULL;
        }
    }
    for (uint32_t i = 0u; i < n_summary; ++i) {
        uint8_t le[4];
        pda_wr_u32_le(le, (uint32_t)new_sum[i]);
        for (uint32_t b = 0u; b < 4u; ++b) {
            h ^= (uint64_t)le[b];
            h *= 1099511628211ULL;
        }
    }

    const bool was_folded = lm->has_landmark;
    free(lm->sys_tokens);
    free(lm->sum_tokens);
    lm->sys_tokens     = new_sys;
    lm->n_sys_tokens   = n_sys_tools;
    lm->sum_tokens     = new_sum;
    lm->n_sum_tokens   = n_summary;
    lm->has_landmark   = true;
    lm->landmark_fnv64 = h;
    lm->fold_epoch++;
    lm->total_folds++;
    if (was_folded) lm->total_refolds++;
    lm->total_tokens_folded += (uint64_t)original_folded_tokens;

    if (out_fold_epoch_opt) *out_fold_epoch_opt = lm->fold_epoch;
    pthread_mutex_unlock(&lm->mu);
    return Q4_PDA_OK;
}

int q4_landmark_build_folded_prompt(const q4_sticky_landmark_t *lm,
                                    const int32_t *active_tail_tokens,
                                    uint32_t n_active_tail,
                                    int32_t *out_prompt,
                                    uint32_t out_cap,
                                    uint32_t *out_len) {
    if (out_len) *out_len = 0u;
    if (!lm || !out_len) return Q4_PDA_ERR_INVALID_ARG;
    if (n_active_tail > 0u && !active_tail_tokens) return Q4_PDA_ERR_INVALID_ARG;

    q4_sticky_landmark_t *mlm = (q4_sticky_landmark_t *)lm;
    pthread_mutex_lock(&mlm->mu);
    if (!mlm->has_landmark) {
        pthread_mutex_unlock(&mlm->mu);
        return Q4_PDA_ERR_STATE;
    }

    const uint64_t need64 = (uint64_t)mlm->n_sys_tokens +
                            (uint64_t)mlm->n_sum_tokens +
                            (uint64_t)n_active_tail;
    if (need64 > (uint64_t)Q4_PDA_MAX_TOKENS) {
        pthread_mutex_unlock(&mlm->mu);
        return Q4_PDA_ERR_OVERFLOW;
    }
    const uint32_t need = (uint32_t)need64;
    *out_len = need;

    if (!out_prompt) {
        pthread_mutex_unlock(&mlm->mu);
        return Q4_PDA_OK;
    }
    if (out_cap < need) {
        pthread_mutex_unlock(&mlm->mu);
        return Q4_PDA_ERR_BUDGET;
    }

    uint32_t off = 0u;
    if (mlm->n_sys_tokens > 0u) {
        memcpy(out_prompt + off, mlm->sys_tokens, (size_t)mlm->n_sys_tokens * sizeof(int32_t));
        off += mlm->n_sys_tokens;
    }
    if (mlm->n_sum_tokens > 0u) {
        memcpy(out_prompt + off, mlm->sum_tokens, (size_t)mlm->n_sum_tokens * sizeof(int32_t));
        off += mlm->n_sum_tokens;
    }
    if (n_active_tail > 0u) {
        memcpy(out_prompt + off, active_tail_tokens, (size_t)n_active_tail * sizeof(int32_t));
    }
    pthread_mutex_unlock(&mlm->mu);
    return Q4_PDA_OK;
}

int q4_landmark_verify_prefix_immutable(q4_sticky_landmark_t *lm,
                                        const int32_t *prompt_ids,
                                        uint32_t n_prompt,
                                        uint32_t *out_landmark_end_opt) {
    if (out_landmark_end_opt) *out_landmark_end_opt = 0u;
    if (!lm || !prompt_ids) return Q4_PDA_ERR_INVALID_ARG;

    pthread_mutex_lock(&lm->mu);
    if (!lm->has_landmark) {
        pthread_mutex_unlock(&lm->mu);
        return 0;
    }
    const uint32_t lm_end = lm->n_sys_tokens + lm->n_sum_tokens;
    if (n_prompt < lm_end) {
        lm->prefix_divergences++;
        pthread_mutex_unlock(&lm->mu);
        return 0;
    }
    bool ok = true;
    if (lm->n_sys_tokens > 0u &&
        memcmp(prompt_ids, lm->sys_tokens, (size_t)lm->n_sys_tokens * sizeof(int32_t)) != 0) {
        ok = false;
    }
    if (ok && lm->n_sum_tokens > 0u &&
        memcmp(prompt_ids + lm->n_sys_tokens, lm->sum_tokens,
               (size_t)lm->n_sum_tokens * sizeof(int32_t)) != 0) {
        ok = false;
    }
    if (ok) {
        lm->prefix_hits++;
        if (out_landmark_end_opt) *out_landmark_end_opt = lm_end;
    } else {
        lm->prefix_divergences++;
    }
    pthread_mutex_unlock(&lm->mu);
    return ok ? 1 : 0;
}

void q4_landmark_get_stats(const q4_sticky_landmark_t *lm, q4_landmark_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!lm) return;
    q4_sticky_landmark_t *mlm = (q4_sticky_landmark_t *)lm;
    pthread_mutex_lock(&mlm->mu);
    out->has_landmark        = mlm->has_landmark;
    out->fold_epoch          = mlm->fold_epoch;
    out->sys_tools_tokens    = mlm->n_sys_tokens;
    out->summary_tokens      = mlm->n_sum_tokens;
    out->landmark_end_tokens = mlm->n_sys_tokens + mlm->n_sum_tokens;
    out->total_folds         = mlm->total_folds;
    out->total_refolds       = mlm->total_refolds;
    out->total_tokens_folded = mlm->total_tokens_folded;
    out->verbatim_blocks     = mlm->verbatim_blocks;
    out->prefix_hits         = mlm->prefix_hits;
    out->prefix_divergences  = mlm->prefix_divergences;
    out->landmark_fnv64      = mlm->landmark_fnv64;
    pthread_mutex_unlock(&mlm->mu);
}

/* =========================================================================
 * 2. [CR-1] Dual-Anchor Hybrid GDN+QSA Prefix Coordinator Implementation
 * ========================================================================= */

typedef struct pda_mem_slot {
    bool                 valid;
    bool                 dasc_compacted;
    bool                 has_media;
    q4_pda_anchor_kind_t anchor_kind;
    uint8_t              model_fp_sha256[32];
    uint8_t              media_digest[32];
    uint64_t             owner_epoch;
    uint64_t             fold_epoch;
    uint32_t             n_tokens;
    int32_t             *tokens;
    uint64_t             tok_fnv64;
    uint64_t             ram_bytes;
    uint64_t             dasc_saved_bytes;
    uint64_t             lru_seq;
    q4_prefix_state_t    state;
} pda_mem_slot_t;

typedef struct pda_spill_entry {
    bool                 valid;
    bool                 has_media;
    q4_pda_anchor_kind_t anchor_kind;
    uint8_t              model_fp_sha256[32];
    uint8_t              media_digest[32];
    uint64_t             owner_epoch;
    uint64_t             fold_epoch;
    uint32_t             n_tokens;
    uint32_t             seq_len;
    uint64_t             file_bytes;
    uint64_t             lru_seq;
    char                 path[640];
} pda_spill_entry_t;

struct q4_prefix_dual_anchor {
    pthread_mutex_t         mu;
    q4_pda_cfg_t            cfg;
    bool                    has_dasc_profile;
    q4_dasc_profile_t       dasc_profile;
    q4_gdn_ckpt_ring_t     *ring;
    q4_prefill_evict_ctx_t *evict_ctx; /* non-owning */

    /* Protected P_sys+tools bank + optional media-hashed bank */
    pda_mem_slot_t          sys_bank[Q4_PDA_MAX_SYS_SLOTS];
    pda_mem_slot_t          media_bank[Q4_PDA_MAX_SYS_SLOTS];

    /* Bounded spill directory index */
    pda_spill_entry_t       spill_entries[Q4_PDA_SPILL_MAX_ENTRIES];
    uint32_t                n_spill_entries;
    uint64_t                total_spill_bytes;

    uint64_t                next_lru_seq;
    q4_pda_stats_t          stats;
};

static void pda_mem_slot_clear(pda_mem_slot_t *s) {
    if (!s) return;
    free(s->tokens);
    q4_prefix_state_free(&s->state);
    memset(s, 0, sizeof(*s));
}

static uint64_t pda_bank_ram_bytes_locked(const pda_mem_slot_t *bank, uint32_t cap) {
    uint64_t total = 0ULL;
    for (uint32_t i = 0u; i < cap; ++i) {
        if (bank[i].valid) total += bank[i].ram_bytes;
    }
    return total;
}

static uint32_t pda_bank_active_count_locked(const pda_mem_slot_t *bank, uint32_t cap) {
    uint32_t cnt = 0u;
    for (uint32_t i = 0u; i < cap; ++i) {
        if (bank[i].valid) cnt++;
    }
    return cnt;
}

static void pda_sync_stats_locked(q4_prefix_dual_anchor_t *pda) {
    q4_gdn_ckpt_ring_stats_t rstats;
    memset(&rstats, 0, sizeof(rstats));
    if (pda->ring) {
        q4_gdn_ckpt_ring_get_stats(pda->ring, &rstats);
    }
    const uint64_t sys_b   = pda_bank_ram_bytes_locked(pda->sys_bank, Q4_PDA_MAX_SYS_SLOTS);
    const uint64_t media_b = pda_bank_ram_bytes_locked(pda->media_bank, Q4_PDA_MAX_SYS_SLOTS);

    pda->stats.sys_slots_active    = pda_bank_active_count_locked(pda->sys_bank, Q4_PDA_MAX_SYS_SLOTS);
    pda->stats.ring_slots_active   = rstats.active_slots +
                                     pda_bank_active_count_locked(pda->media_bank, Q4_PDA_MAX_SYS_SLOTS);
    pda->stats.sys_ram_bytes       = sys_b;
    pda->stats.ring_ram_bytes      = rstats.total_ram_bytes + media_b;
    pda->stats.total_ram_bytes     = sys_b + rstats.total_ram_bytes + media_b;
    pda->stats.spill_files_tracked = pda->n_spill_entries;
    pda->stats.total_spill_bytes   = pda->total_spill_bytes;

    uint64_t dasc_saved = rstats.total_dasc_bytes_saved;
    for (uint32_t i = 0u; i < Q4_PDA_MAX_SYS_SLOTS; ++i) {
        if (pda->sys_bank[i].valid)   dasc_saved += pda->sys_bank[i].dasc_saved_bytes;
        if (pda->media_bank[i].valid) dasc_saved += pda->media_bank[i].dasc_saved_bytes;
    }
    pda->stats.total_dasc_bytes_saved = dasc_saved;
}

static bool pda_can_compact_dasc_locked(const q4_prefix_dual_anchor_t *pda) {
    if (!pda || pda->cfg.strict_quran_mode || !pda->cfg.enable_dasc_compaction) {
        return false;
    }
    return pda->has_dasc_profile && pda->dasc_profile.valid;
}

/* ---- Q4DA v1 Crash-Safe Disk Spill Helpers ---- */

static void pda_fsync_dir(const char *dir_path) {
    if (!dir_path || dir_path[0] == '\0') return;
    int dfd = open(dir_path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd < 0) return;
    /* Best-effort directory durability for F2FS/ext4 after atomic rename();
     * ignore EINVAL/EROFS on filesystems that do not support directory fsync. */
    (void)fsync(dfd);
    (void)close(dfd);
}

static int pda_write_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0u;
    while (done < len) {
        ssize_t w = write(fd, p + done, len - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        done += (size_t)w;
    }
    return 0;
}

static int pda_pread_exact(int fd, void *buf, size_t len, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0u;
    while (done < len) {
        ssize_t r = pread(fd, p + done, len - done, (off_t)(off + (uint64_t)done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

typedef struct pda_spill_hdr_parsed {
    uint8_t  anchor_kind;
    uint8_t  has_media;
    uint8_t  moe_top_k;
    uint8_t  moe_k_train;
    uint8_t  moe_norm_cal;
    uint8_t  has_rng;
    uint16_t flags;
    uint32_t n_tokens;
    uint32_t seq_len;
    uint32_t kv_format;
    uint32_t gdn_state_dtype;
    uint32_t mtp_seq_len;
    uint32_t df_ctx_len;
    uint32_t df_epoch;
    uint64_t owner_epoch;
    uint64_t fold_epoch;
    uint64_t kv_bytes;
    uint64_t gdn_s_bytes;
    uint64_t gdn_conv_bytes;
    uint64_t ple_conv_bytes;
    uint64_t aux_bytes;
    int32_t  ngram_window[3];
    uint32_t payload_crc32;
    uint64_t expected_file_bytes;
} pda_spill_hdr_parsed_t;

static int pda_parse_and_verify_spill_hdr(const uint8_t hdr[Q4_PDA_SPILL_HDR_BYTES],
                                          uint64_t actual_file_bytes,
                                          pda_spill_hdr_parsed_t *out) {
    if (!hdr || !out) return Q4_PDA_ERR_INVALID_ARG;
    memset(out, 0, sizeof(*out));
    if (actual_file_bytes < (uint64_t)(Q4_PDA_SPILL_HDR_BYTES + PDA_SPILL_ID_BYTES)) {
        return Q4_PDA_ERR_CORRUPT;
    }
    const uint32_t magic   = pda_rd_u32_le(hdr + 0u);
    const uint32_t version = pda_rd_u32_le(hdr + 4u);
    const uint32_t hbytes  = pda_rd_u32_le(hdr + 8u);
    if (magic != Q4_PDA_SPILL_MAGIC ||
        version != Q4_PDA_SPILL_VERSION ||
        hbytes != Q4_PDA_SPILL_HDR_BYTES) {
        return Q4_PDA_ERR_CORRUPT;
    }
    const uint32_t stored_hcrc = pda_rd_u32_le(hdr + 120u);
    const uint32_t calc_hcrc   = pda_crc32_buf(hdr, 120u);
    if (stored_hcrc != calc_hcrc) {
        return Q4_PDA_ERR_CORRUPT;
    }

    out->anchor_kind     = hdr[12u];
    out->has_media       = hdr[13u];
    out->moe_top_k       = hdr[14u];
    out->moe_k_train     = hdr[15u];
    out->moe_norm_cal    = hdr[16u];
    out->has_rng         = hdr[17u];
    out->flags           = pda_rd_u16_le(hdr + 18u);
    out->n_tokens        = pda_rd_u32_le(hdr + 20u);
    out->seq_len         = pda_rd_u32_le(hdr + 24u);
    out->kv_format       = pda_rd_u32_le(hdr + 28u);
    out->gdn_state_dtype = pda_rd_u32_le(hdr + 32u);
    out->mtp_seq_len     = pda_rd_u32_le(hdr + 36u);
    out->df_ctx_len      = pda_rd_u32_le(hdr + 40u);
    out->df_epoch        = pda_rd_u32_le(hdr + 44u);
    out->owner_epoch     = pda_rd_u64_le(hdr + 48u);
    out->fold_epoch      = pda_rd_u64_le(hdr + 56u);
    out->kv_bytes        = pda_rd_u64_le(hdr + 64u);
    out->gdn_s_bytes     = pda_rd_u64_le(hdr + 72u);
    out->gdn_conv_bytes  = pda_rd_u64_le(hdr + 80u);
    out->ple_conv_bytes  = pda_rd_u64_le(hdr + 88u);
    out->aux_bytes       = pda_rd_u64_le(hdr + 96u);
    out->ngram_window[0] = (int32_t)pda_rd_u32_le(hdr + 104u);
    out->ngram_window[1] = (int32_t)pda_rd_u32_le(hdr + 108u);
    out->ngram_window[2] = (int32_t)pda_rd_u32_le(hdr + 112u);
    out->payload_crc32   = pda_rd_u32_le(hdr + 116u);

    if (out->anchor_kind < (uint8_t)Q4_PDA_ANCHOR_SYS_TOOLS ||
        out->anchor_kind > (uint8_t)Q4_PDA_ANCHOR_TURN_END ||
        out->has_media > 1u ||
        out->n_tokens == 0u ||
        out->n_tokens > Q4_PDA_MAX_TOKENS) {
        return Q4_PDA_ERR_CORRUPT;
    }

    uint64_t expected = (uint64_t)Q4_PDA_SPILL_HDR_BYTES + (uint64_t)PDA_SPILL_ID_BYTES;
    const uint64_t secs[6] = {
        (uint64_t)out->n_tokens * (uint64_t)sizeof(int32_t),
        out->kv_bytes,
        out->gdn_s_bytes,
        out->gdn_conv_bytes,
        out->ple_conv_bytes,
        out->aux_bytes
    };
    for (int i = 0; i < 6; ++i) {
        if (!pda_u64_add_checked(expected, secs[i], &expected)) return Q4_PDA_ERR_CORRUPT;
    }
    if (expected != actual_file_bytes) {
        return Q4_PDA_ERR_CORRUPT; /* Reject truncated or trailing-garbage files fail-closed */
    }
    out->expected_file_bytes = expected;
    return Q4_PDA_OK;
}

static bool pda_filename_is_spill(const char *name) {
    if (!name) return false;
    if (strncmp(name, "pda_", 4u) != 0) return false;
    const size_t len = strlen(name);
    if (len < 10u || strcmp(name + len - 5u, ".q4da") != 0) return false;
    for (size_t i = 0u; i < len; ++i) {
        if (name[i] == '/' || name[i] == '\\') return false;
    }
    return true;
}

static void pda_spill_compact_invalid_locked(q4_prefix_dual_anchor_t *pda) {
    if (!pda || pda->n_spill_entries == 0u) return;
    uint32_t write_idx = 0u;
    const uint32_t old_n = pda->n_spill_entries;
    for (uint32_t i = 0u; i < old_n; ++i) {
        if (!pda->spill_entries[i].valid) {
            if (pda->spill_entries[i].path[0] != '\0') {
                (void)unlink(pda->spill_entries[i].path);
            }
            if (pda->total_spill_bytes >= pda->spill_entries[i].file_bytes) {
                pda->total_spill_bytes -= pda->spill_entries[i].file_bytes;
            } else {
                pda->total_spill_bytes = 0ULL;
            }
            continue;
        }
        if (write_idx != i) {
            pda->spill_entries[write_idx] = pda->spill_entries[i];
        }
        write_idx++;
    }
    if (write_idx < old_n) {
        memset(&pda->spill_entries[write_idx], 0,
               (size_t)(old_n - write_idx) * sizeof(pda->spill_entries[0]));
        pda->n_spill_entries = write_idx;
        pda_sync_stats_locked(pda);
    }
}

static void pda_spill_evict_locked(q4_prefix_dual_anchor_t *pda, const char *keep_path_opt) {
    if (!pda || pda->cfg.max_spill_bytes == 0ULL) return;
    while (pda->total_spill_bytes > pda->cfg.max_spill_bytes && pda->n_spill_entries > 0u) {
        int victim = -1;
        /* Prefer evicting non-SYS_TOOLS entries first, then oldest lru_seq */
        for (int pass = 0; pass < 2 && victim < 0; ++pass) {
            uint64_t best_lru = UINT64_MAX;
            for (uint32_t i = 0u; i < pda->n_spill_entries; ++i) {
                const pda_spill_entry_t *e = &pda->spill_entries[i];
                if (!e->valid) continue;
                if (keep_path_opt && strcmp(e->path, keep_path_opt) == 0) continue;
                if (pass == 0 && e->anchor_kind == Q4_PDA_ANCHOR_SYS_TOOLS) continue;
                if (e->lru_seq < best_lru) {
                    best_lru = e->lru_seq;
                    victim   = (int)i;
                }
            }
        }
        if (victim < 0) break;
        const uint32_t vi = (uint32_t)victim;
        (void)unlink(pda->spill_entries[vi].path);
        if (pda->total_spill_bytes >= pda->spill_entries[vi].file_bytes) {
            pda->total_spill_bytes -= pda->spill_entries[vi].file_bytes;
        } else {
            pda->total_spill_bytes = 0ULL;
        }
        if (vi + 1u < pda->n_spill_entries) {
            memmove(&pda->spill_entries[vi], &pda->spill_entries[vi + 1u],
                    (size_t)(pda->n_spill_entries - 1u - vi) * sizeof(pda->spill_entries[0]));
        }
        pda->n_spill_entries--;
        memset(&pda->spill_entries[pda->n_spill_entries], 0, sizeof(pda->spill_entries[0]));
        pda->stats.spill_evictions++;
    }
}

static void pda_spill_scan_dir_locked(q4_prefix_dual_anchor_t *pda) {
    if (!pda || !pda->cfg.enable_disk_spill || pda->cfg.spill_dir[0] == '\0') return;
    DIR *dp = opendir(pda->cfg.spill_dir);
    if (!dp) return;

    struct dirent *de = NULL;
    while ((de = readdir(dp)) != NULL) {
        if (!pda_filename_is_spill(de->d_name)) continue;
        if (pda->n_spill_entries >= Q4_PDA_SPILL_MAX_ENTRIES) break;

        char full[640];
        int pn = snprintf(full, sizeof(full), "%s/%s", pda->cfg.spill_dir, de->d_name);
        if (pn <= 0 || (size_t)pn >= sizeof(full)) continue;

        int fd = open(full, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        if (fd < 0) continue;
        struct stat st;
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
            close(fd);
            continue;
        }
        uint8_t hdr[Q4_PDA_SPILL_HDR_BYTES];
        uint8_t id_blk[PDA_SPILL_ID_BYTES];
        if (pda_pread_exact(fd, hdr, sizeof(hdr), 0ULL) != 0 ||
            pda_pread_exact(fd, id_blk, sizeof(id_blk), (uint64_t)Q4_PDA_SPILL_HDR_BYTES) != 0) {
            pda->stats.corrupt_spill_rejections++;
            close(fd);
            continue;
        }
        close(fd);

        pda_spill_hdr_parsed_t ph;
        if (pda_parse_and_verify_spill_hdr(hdr, (uint64_t)st.st_size, &ph) != Q4_PDA_OK) {
            pda->stats.corrupt_spill_rejections++;
            continue;
        }

        pda_spill_entry_t *e = &pda->spill_entries[pda->n_spill_entries++];
        memset(e, 0, sizeof(*e));
        e->valid       = true;
        e->has_media   = (ph.has_media != 0u);
        e->anchor_kind = (q4_pda_anchor_kind_t)ph.anchor_kind;
        memcpy(e->model_fp_sha256, id_blk, 32u);
        memcpy(e->media_digest,    id_blk + 32u, 32u);
        e->owner_epoch = ph.owner_epoch;
        e->fold_epoch  = ph.fold_epoch;
        e->n_tokens    = ph.n_tokens;
        e->seq_len     = ph.seq_len;
        e->file_bytes  = (uint64_t)st.st_size;
        e->lru_seq     = ++pda->next_lru_seq;
        memcpy(e->path, full, (size_t)pn + 1u);
        pda->total_spill_bytes += e->file_bytes;
    }
    closedir(dp);
    pda_spill_evict_locked(pda, NULL);
}

static int pda_spill_write_file_locked(q4_prefix_dual_anchor_t *pda,
                                       const uint8_t model_fp_sha256[32],
                                       uint64_t owner_epoch,
                                       uint64_t fold_epoch,
                                       const int32_t *tokens,
                                       uint32_t n_tokens,
                                       q4_pda_anchor_kind_t anchor_kind,
                                       bool has_media,
                                       const uint8_t media_digest[32],
                                       const q4_prefix_state_t *st) {
    if (!pda || !pda->cfg.enable_disk_spill || pda->cfg.spill_dir[0] == '\0') {
        return Q4_PDA_OK;
    }
    if (!pda_state_validate_ptrs(st)) return Q4_PDA_ERR_INVALID_ARG;

    const uint64_t tok_bytes = (uint64_t)n_tokens * (uint64_t)sizeof(int32_t);
    uint64_t total_file = (uint64_t)Q4_PDA_SPILL_HDR_BYTES + (uint64_t)PDA_SPILL_ID_BYTES;
    const uint64_t secs[6] = {
        tok_bytes, st->kv_bytes, st->gdn_s_bytes,
        st->gdn_conv_bytes, st->ple_conv_bytes, st->aux_bytes
    };
    for (int i = 0; i < 6; ++i) {
        if (!pda_u64_add_checked(total_file, secs[i], &total_file)) return Q4_PDA_ERR_OVERFLOW;
    }
    if (pda->cfg.max_spill_bytes > 0ULL && total_file > pda->cfg.max_spill_bytes) {
        return Q4_PDA_ERR_BUDGET;
    }

    /* Build identity + RNG sub-header and LE token buffer */
    uint8_t id_blk[PDA_SPILL_ID_BYTES];
    memset(id_blk, 0, sizeof(id_blk));
    memcpy(id_blk, model_fp_sha256, 32u);
    if (has_media && media_digest) memcpy(id_blk + 32u, media_digest, 32u);
    for (uint32_t r = 0u; r < 4u; ++r) {
        pda_wr_u64_le(id_blk + 64u + (size_t)r * 8u, st->has_rng ? st->rng_state[r] : 0ULL);
    }

    if (!pda_u64_fits_size(tok_bytes)) return Q4_PDA_ERR_OVERFLOW;
    uint8_t *tok_le = (uint8_t *)malloc((size_t)tok_bytes);
    if (!tok_le) return Q4_PDA_ERR_OOM;
    for (uint32_t i = 0u; i < n_tokens; ++i) {
        pda_wr_u32_le(tok_le + (size_t)i * 4u, (uint32_t)tokens[i]);
    }

    /* Streaming payload CRC32 across all sections */
    uint32_t pcrc = 0xFFFFFFFFu;
    pcrc = pda_crc32_update(pcrc, id_blk, sizeof(id_blk));
    pcrc = pda_crc32_update(pcrc, tok_le, (size_t)tok_bytes);
    if (st->kv_bytes       > 0ULL) pcrc = pda_crc32_update(pcrc, st->kv_data,       (size_t)st->kv_bytes);
    if (st->gdn_s_bytes    > 0ULL) pcrc = pda_crc32_update(pcrc, st->gdn_s_data,    (size_t)st->gdn_s_bytes);
    if (st->gdn_conv_bytes > 0ULL) pcrc = pda_crc32_update(pcrc, st->gdn_conv_data, (size_t)st->gdn_conv_bytes);
    if (st->ple_conv_bytes > 0ULL) pcrc = pda_crc32_update(pcrc, st->ple_conv_data, (size_t)st->ple_conv_bytes);
    if (st->aux_bytes      > 0ULL) pcrc = pda_crc32_update(pcrc, st->aux_data,      (size_t)st->aux_bytes);
    pcrc = ~pcrc;

    uint8_t hdr[Q4_PDA_SPILL_HDR_BYTES];
    memset(hdr, 0, sizeof(hdr));
    pda_wr_u32_le(hdr + 0u,  Q4_PDA_SPILL_MAGIC);
    pda_wr_u32_le(hdr + 4u,  Q4_PDA_SPILL_VERSION);
    pda_wr_u32_le(hdr + 8u,  Q4_PDA_SPILL_HDR_BYTES);
    hdr[12u] = (uint8_t)anchor_kind;
    hdr[13u] = has_media ? 1u : 0u;
    hdr[14u] = st->moe_top_k;
    hdr[15u] = st->moe_k_train;
    hdr[16u] = st->moe_norm_cal;
    hdr[17u] = st->has_rng ? 1u : 0u;
    pda_wr_u16_le(hdr + 18u, (st->gdn_state_dtype == Q4_GDN_STATE_DTYPE_DASC) ? PDA_SPILL_FLAG_DASC : 0u);
    pda_wr_u32_le(hdr + 20u, n_tokens);
    pda_wr_u32_le(hdr + 24u, st->seq_len);
    pda_wr_u32_le(hdr + 28u, st->kv_format);
    pda_wr_u32_le(hdr + 32u, st->gdn_state_dtype);
    pda_wr_u32_le(hdr + 36u, st->mtp_seq_len);
    pda_wr_u32_le(hdr + 40u, st->df_ctx_len);
    pda_wr_u32_le(hdr + 44u, st->df_epoch);
    pda_wr_u64_le(hdr + 48u, owner_epoch);
    pda_wr_u64_le(hdr + 56u, fold_epoch);
    pda_wr_u64_le(hdr + 64u, st->kv_bytes);
    pda_wr_u64_le(hdr + 72u, st->gdn_s_bytes);
    pda_wr_u64_le(hdr + 80u, st->gdn_conv_bytes);
    pda_wr_u64_le(hdr + 88u, st->ple_conv_bytes);
    pda_wr_u64_le(hdr + 96u, st->aux_bytes);
    pda_wr_u32_le(hdr + 104u, (uint32_t)st->ngram_window[0]);
    pda_wr_u32_le(hdr + 108u, (uint32_t)st->ngram_window[1]);
    pda_wr_u32_le(hdr + 112u, (uint32_t)st->ngram_window[2]);
    pda_wr_u32_le(hdr + 116u, pcrc);
    pda_wr_u32_le(hdr + 120u, pda_crc32_buf(hdr, 120u));
    pda_wr_u32_le(hdr + 124u, 0u);

    const uint64_t tok_hash = pda_fnv64_tokens(tokens, n_tokens);
    /* Mix model_fp + media_digest into a second 64-bit tag so model switches or distinct
     * images with identical prompt tokens never overwrite each other's spill files. */
    uint64_t id_hash = 14695981039346656037ULL;
    for (uint32_t i = 0u; i < 64u; ++i) {
        id_hash ^= (uint64_t)id_blk[i];
        id_hash *= 1099511628211ULL;
    }
    id_hash ^= owner_epoch;
    id_hash *= 1099511628211ULL;
    if (anchor_kind != Q4_PDA_ANCHOR_SYS_TOOLS) {
        id_hash ^= fold_epoch;
        id_hash *= 1099511628211ULL;
    }
    const uint64_t seq_no = atomic_fetch_add_explicit(&g_pda_tmp_seq, 1ULL, memory_order_relaxed) + 1ULL;
    char tmp_path[640];
    char dst_path[640];
    int tn = snprintf(tmp_path, sizeof(tmp_path), "%s/.pda_tmp_%lu_%llu.tmp",
                      pda->cfg.spill_dir, (unsigned long)getpid(), (unsigned long long)seq_no);
    int dn = snprintf(dst_path, sizeof(dst_path), "%s/pda_k%u_n%u_%016llx_%016llx.q4da",
                      pda->cfg.spill_dir, (unsigned)anchor_kind, (unsigned)n_tokens,
                      (unsigned long long)tok_hash, (unsigned long long)id_hash);
    if (tn <= 0 || (size_t)tn >= sizeof(tmp_path) ||
        dn <= 0 || (size_t)dn >= sizeof(dst_path)) {
        free(tok_le);
        return Q4_PDA_ERR_IO;
    }

    int fd = open(tmp_path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
        free(tok_le);
        return Q4_PDA_ERR_IO;
    }

    int wrc = 0;
    if (pda_write_all(fd, hdr, sizeof(hdr)) != 0 ||
        pda_write_all(fd, id_blk, sizeof(id_blk)) != 0 ||
        pda_write_all(fd, tok_le, (size_t)tok_bytes) != 0) {
        wrc = -1;
    }
    if (wrc == 0 && st->kv_bytes       > 0ULL && pda_write_all(fd, st->kv_data,       (size_t)st->kv_bytes)       != 0) wrc = -1;
    if (wrc == 0 && st->gdn_s_bytes    > 0ULL && pda_write_all(fd, st->gdn_s_data,    (size_t)st->gdn_s_bytes)    != 0) wrc = -1;
    if (wrc == 0 && st->gdn_conv_bytes > 0ULL && pda_write_all(fd, st->gdn_conv_data, (size_t)st->gdn_conv_bytes) != 0) wrc = -1;
    if (wrc == 0 && st->ple_conv_bytes > 0ULL && pda_write_all(fd, st->ple_conv_data, (size_t)st->ple_conv_bytes) != 0) wrc = -1;
    if (wrc == 0 && st->aux_bytes      > 0ULL && pda_write_all(fd, st->aux_data,      (size_t)st->aux_bytes)      != 0) wrc = -1;
    if (wrc == 0 && fsync(fd) != 0) wrc = -1;
    if (close(fd) != 0) wrc = -1;
    free(tok_le);

    if (wrc != 0) {
        (void)unlink(tmp_path);
        return Q4_PDA_ERR_IO;
    }

    /* Guard against destination symlink replacement */
    struct stat dst_st;
    if (lstat(dst_path, &dst_st) == 0 && !S_ISREG(dst_st.st_mode)) {
        (void)unlink(tmp_path);
        return Q4_PDA_ERR_IO;
    }
    if (rename(tmp_path, dst_path) != 0) {
        (void)unlink(tmp_path);
        return Q4_PDA_ERR_IO;
    }
    pda_fsync_dir(pda->cfg.spill_dir);

    /* Update or insert in spill index */
    int existing = -1;
    for (uint32_t i = 0u; i < pda->n_spill_entries; ++i) {
        if (pda->spill_entries[i].valid && strcmp(pda->spill_entries[i].path, dst_path) == 0) {
            existing = (int)i;
            break;
        }
    }
    pda_spill_entry_t *ent = NULL;
    if (existing >= 0) {
        ent = &pda->spill_entries[(uint32_t)existing];
        if (pda->total_spill_bytes >= ent->file_bytes) {
            pda->total_spill_bytes -= ent->file_bytes;
        } else {
            pda->total_spill_bytes = 0ULL;
        }
    } else {
        if (pda->n_spill_entries >= Q4_PDA_SPILL_MAX_ENTRIES) {
            /* Evict one oldest non-SYS_TOOLS spill slot first, else oldest overall */
            int victim = -1;
            for (int pass = 0; pass < 2 && victim < 0; ++pass) {
                uint64_t oldest = UINT64_MAX;
                for (uint32_t i = 0u; i < pda->n_spill_entries; ++i) {
                    if (pass == 0 && pda->spill_entries[i].anchor_kind == Q4_PDA_ANCHOR_SYS_TOOLS) continue;
                    if (pda->spill_entries[i].lru_seq < oldest) {
                        oldest = pda->spill_entries[i].lru_seq;
                        victim = (int)i;
                    }
                }
            }
            const uint32_t vi = (victim >= 0) ? (uint32_t)victim : 0u;
            (void)unlink(pda->spill_entries[vi].path);
            if (pda->total_spill_bytes >= pda->spill_entries[vi].file_bytes) {
                pda->total_spill_bytes -= pda->spill_entries[vi].file_bytes;
            } else {
                pda->total_spill_bytes = 0ULL;
            }
            ent = &pda->spill_entries[vi];
            pda->stats.spill_evictions++;
        } else {
            ent = &pda->spill_entries[pda->n_spill_entries++];
        }
    }
    memset(ent, 0, sizeof(*ent));
    ent->valid       = true;
    ent->has_media   = has_media;
    ent->anchor_kind = anchor_kind;
    memcpy(ent->model_fp_sha256, model_fp_sha256, 32u);
    if (has_media && media_digest) memcpy(ent->media_digest, media_digest, 32u);
    ent->owner_epoch = owner_epoch;
    ent->fold_epoch  = fold_epoch;
    ent->n_tokens    = n_tokens;
    ent->seq_len     = st->seq_len;
    ent->file_bytes  = total_file;
    ent->lru_seq     = ++pda->next_lru_seq;
    memcpy(ent->path, dst_path, (size_t)dn + 1u);
    pda->total_spill_bytes += total_file;
    pda->stats.saves_spill++;

    pda_spill_evict_locked(pda, dst_path);
    return Q4_PDA_OK;
}

static int pda_spill_load_file_verify(const char *path,
                                      const uint8_t expected_model_fp[32],
                                      uint64_t expected_owner_epoch,
                                      uint64_t expected_fold_epoch,
                                      const int32_t *prompt_ids,
                                      uint32_t n_prompt,
                                      uint32_t max_match_len,
                                      bool expected_has_media,
                                      const uint8_t expected_media_digest[32],
                                      bool strict_quran_mode,
                                      q4_prefix_state_t *out_state,
                                      q4_pda_anchor_kind_t *out_kind,
                                      uint32_t *out_n_tokens,
                                      bool *out_corrupt) {
    if (out_corrupt) *out_corrupt = false;
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return 0;

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        close(fd);
        if (out_corrupt) *out_corrupt = true;
        return Q4_PDA_ERR_CORRUPT;
    }

    uint8_t hdr[Q4_PDA_SPILL_HDR_BYTES];
    if (pda_pread_exact(fd, hdr, sizeof(hdr), 0ULL) != 0) {
        close(fd);
        if (out_corrupt) *out_corrupt = true;
        return Q4_PDA_ERR_CORRUPT;
    }

    pda_spill_hdr_parsed_t ph;
    if (pda_parse_and_verify_spill_hdr(hdr, (uint64_t)st.st_size, &ph) != Q4_PDA_OK) {
        close(fd);
        if (out_corrupt) *out_corrupt = true;
        return Q4_PDA_ERR_CORRUPT;
    }

    if (ph.n_tokens >= n_prompt || ph.n_tokens > max_match_len) {
        close(fd);
        return 0;
    }
    if (ph.owner_epoch != expected_owner_epoch ||
        (ph.anchor_kind != (uint8_t)Q4_PDA_ANCHOR_SYS_TOOLS && ph.fold_epoch != expected_fold_epoch)) {
        close(fd);
        return 0;
    }
    if ((ph.has_media != 0u) != expected_has_media) {
        close(fd);
        return 0;
    }

    const uint64_t payload_bytes = ph.expected_file_bytes - (uint64_t)Q4_PDA_SPILL_HDR_BYTES;
    if (!pda_u64_fits_size(payload_bytes)) {
        close(fd);
        return Q4_PDA_ERR_OVERFLOW;
    }
    uint8_t *raw = (uint8_t *)malloc((size_t)payload_bytes);
    if (!raw) {
        close(fd);
        return Q4_PDA_ERR_OOM;
    }
    if (pda_pread_exact(fd, raw, (size_t)payload_bytes, (uint64_t)Q4_PDA_SPILL_HDR_BYTES) != 0) {
        free(raw);
        close(fd);
        if (out_corrupt) *out_corrupt = true;
        return Q4_PDA_ERR_CORRUPT;
    }
    close(fd);

    if (pda_crc32_buf(raw, (size_t)payload_bytes) != ph.payload_crc32) {
        free(raw);
        if (out_corrupt) *out_corrupt = true;
        return Q4_PDA_ERR_CORRUPT;
    }

    /* Fail-closed identity & media verification */
    if (!pda_ct_memeq(raw, expected_model_fp, 32u)) {
        free(raw);
        return 0;
    }
    if (expected_has_media &&
        (!expected_media_digest || !pda_ct_memeq(raw + 32u, expected_media_digest, 32u))) {
        free(raw);
        return 0;
    }

    /* Exact token-by-token verification (zero hash-collision risk) */
    size_t off = PDA_SPILL_ID_BYTES;
    for (uint32_t i = 0u; i < ph.n_tokens; ++i) {
        const int32_t t = (int32_t)pda_rd_u32_le(raw + off + (size_t)i * 4u);
        if (t != prompt_ids[i]) {
            free(raw);
            return 0;
        }
    }
    off += (size_t)ph.n_tokens * sizeof(int32_t);

    q4_prefix_state_t loaded;
    memset(&loaded, 0, sizeof(loaded));
    loaded.kv_format       = ph.kv_format;
    loaded.gdn_state_dtype = ph.gdn_state_dtype;
    loaded.seq_len         = ph.seq_len;
    loaded.mtp_seq_len     = ph.mtp_seq_len;
    loaded.df_ctx_len      = ph.df_ctx_len;
    loaded.df_epoch        = ph.df_epoch;
    loaded.ngram_window[0] = ph.ngram_window[0];
    loaded.ngram_window[1] = ph.ngram_window[1];
    loaded.ngram_window[2] = ph.ngram_window[2];
    loaded.has_rng         = (ph.has_rng != 0u);
    for (uint32_t r = 0u; r < 4u; ++r) {
        loaded.rng_state[r] = pda_rd_u64_le(raw + 64u + (size_t)r * 8u);
    }
    loaded.moe_top_k      = ph.moe_top_k;
    loaded.moe_k_train    = ph.moe_k_train;
    loaded.moe_norm_cal   = ph.moe_norm_cal;
    loaded.kv_bytes       = ph.kv_bytes;
    loaded.gdn_s_bytes    = ph.gdn_s_bytes;
    loaded.gdn_conv_bytes = ph.gdn_conv_bytes;
    loaded.ple_conv_bytes = ph.ple_conv_bytes;
    loaded.aux_bytes      = ph.aux_bytes;

    struct {
        uint8_t **dst;
        uint64_t  len;
    } secs[5] = {
        { &loaded.kv_data,       ph.kv_bytes       },
        { &loaded.gdn_s_data,    ph.gdn_s_bytes    },
        { &loaded.gdn_conv_data, ph.gdn_conv_bytes },
        { &loaded.ple_conv_data, ph.ple_conv_bytes },
        { &loaded.aux_data,      ph.aux_bytes      }
    };
    for (int i = 0; i < 5; ++i) {
        if (secs[i].len == 0ULL) continue;
        uint8_t *buf = (uint8_t *)malloc((size_t)secs[i].len);
        if (!buf) {
            q4_prefix_state_free(&loaded);
            free(raw);
            return Q4_PDA_ERR_OOM;
        }
        memcpy(buf, raw + off, (size_t)secs[i].len);
        *secs[i].dst = buf;
        off += (size_t)secs[i].len;
    }
    free(raw);

    if (strict_quran_mode && pda_dasc_has_pruned_heads(&loaded)) {
        q4_prefix_state_free(&loaded);
        return 0;
    }

    *out_state    = loaded;
    *out_kind     = (q4_pda_anchor_kind_t)ph.anchor_kind;
    *out_n_tokens = ph.n_tokens;
    return 1;
}

/* ---- Public Dual-Anchor Coordinator APIs ---- */

void q4_pda_cfg_default(q4_pda_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_sys_slots          = Q4_PDA_MAX_SYS_SLOTS;
    cfg->ring_max_slots         = Q4_GDN_CKPT_MAX_SLOTS;
    cfg->tail_backoff           = Q4_GDN_CKPT_DEFAULT_BACKOFF;
    cfg->min_sys_anchor_tokens  = Q4_PDA_MIN_SYS_ANCHOR_TOKS;
    cfg->ram_cap_bytes          = 0ULL;
    cfg->enable_dasc_compaction = false;
    cfg->strict_quran_mode      = false;
    cfg->allow_media_hash_match = true;
    cfg->enable_disk_spill      = false;
    cfg->max_spill_bytes        = Q4_PDA_SPILL_DEF_MAX_MB * 1024ULL * 1024ULL;
}

uint32_t q4_pda_find_sys_tools_boundary(const int32_t *prompt_ids,
                                        uint32_t n_prompt,
                                        int32_t im_start_tok_id,
                                        uint32_t n_sys_turns,
                                        uint32_t min_tokens) {
    if (!prompt_ids || n_prompt == 0u || im_start_tok_id < 0 || n_sys_turns == 0u) {
        return 0u;
    }
    /* Each Qwen4 system/developer turn starts with <|im_start|>. The boundary right after
     * `n_sys_turns` system turns is the index of the (n_sys_turns + 1)-th <|im_start|>! */
    uint32_t seen = 0u;
    for (uint32_t i = 0u; i < n_prompt; ++i) {
        if (prompt_ids[i] == im_start_tok_id) {
            seen++;
            if (seen == n_sys_turns + 1u) {
                return (i >= min_tokens && i < n_prompt) ? i : 0u;
            }
        }
    }
    return 0u;
}

static void pda_plan_insert(q4_pda_anchor_plan_t *plan, uint32_t pos, q4_pda_anchor_kind_t kind) {
    if (!plan || pos == 0u) return;
    for (uint32_t i = 0u; i < plan->count; ++i) {
        if (plan->positions[i] == pos) {
            /* Keep higher-priority anchor kind (lower enum numeric value) */
            if ((uint8_t)kind < plan->kinds[i]) {
                plan->kinds[i] = (uint8_t)kind;
            }
            return;
        }
    }
    if (plan->count >= Q4_PDA_MAX_PLANNED_ANCHORS) return;
    uint32_t ins = 0u;
    while (ins < plan->count && plan->positions[ins] < pos) ins++;
    if (ins < plan->count) {
        memmove(plan->positions + ins + 1u, plan->positions + ins,
                (size_t)(plan->count - ins) * sizeof(plan->positions[0]));
        memmove(plan->kinds + ins + 1u, plan->kinds + ins,
                (size_t)(plan->count - ins) * sizeof(plan->kinds[0]));
    }
    plan->positions[ins] = pos;
    plan->kinds[ins]     = (uint8_t)kind;
    plan->count++;
}

int q4_pda_plan_anchors(const int32_t *prompt_ids,
                        uint32_t n_prompt,
                        int32_t tok_think_open,
                        uint32_t sys_tools_boundary_pos,
                        uint32_t landmark_boundary_pos,
                        uint32_t tail_backoff,
                        bool include_turn_end,
                        q4_pda_anchor_plan_t *out_plan) {
    if (out_plan) memset(out_plan, 0, sizeof(*out_plan));
    if (!prompt_ids || n_prompt == 0u || !out_plan) return Q4_PDA_ERR_INVALID_ARG;

    /* 1. Delegate base cutpoint planning to q4_gdn_ckpt_plan_cutpoints() */
    uint32_t ring_pos[Q4_PDA_MAX_PLANNED_ANCHORS];
    uint8_t  ring_knd[Q4_PDA_MAX_PLANNED_ANCHORS];
    const uint32_t n_ring = q4_gdn_ckpt_plan_cutpoints(
        prompt_ids, n_prompt, tok_think_open, sys_tools_boundary_pos,
        tail_backoff, include_turn_end, ring_pos, ring_knd, Q4_PDA_MAX_PLANNED_ANCHORS);

    for (uint32_t i = 0u; i < n_ring; ++i) {
        q4_pda_anchor_kind_t ak = Q4_PDA_ANCHOR_TURN_END;
        if (ring_knd[i] == (uint8_t)Q4_CKPT_KIND_SYSTEM)         ak = Q4_PDA_ANCHOR_SYS_TOOLS;
        else if (ring_knd[i] == (uint8_t)Q4_CKPT_KIND_PRE_THINK) ak = Q4_PDA_ANCHOR_PRE_THINK;
        else if (ring_knd[i] == (uint8_t)Q4_CKPT_KIND_TAIL_T4)   ak = Q4_PDA_ANCHOR_TAIL_T4;
        else                                                     ak = Q4_PDA_ANCHOR_TURN_END;
        pda_plan_insert(out_plan, ring_pos[i], ak);
    }

    /* 2. Add explicit P_sys+tools even if custom boundary < 64 was provided explicitly?
     *    Keep >= Q4_PDA_MIN_SYS_ANCHOR_TOKS safety floor matching q4_gdn_ckpt_plan_cutpoints. */
    if (sys_tools_boundary_pos >= Q4_PDA_MIN_SYS_ANCHOR_TOKS && sys_tools_boundary_pos < n_prompt) {
        pda_plan_insert(out_plan, sys_tools_boundary_pos, Q4_PDA_ANCHOR_SYS_TOOLS);
    }

    /* 3. Add frozen Sticky Landmark boundary (takes precedence over generic T-4/turn-end) */
    if (landmark_boundary_pos > 0u && landmark_boundary_pos < n_prompt) {
        pda_plan_insert(out_plan, landmark_boundary_pos, Q4_PDA_ANCHOR_LANDMARK);
    }
    return Q4_PDA_OK;
}

q4_prefix_dual_anchor_t *q4_pda_create(const q4_pda_cfg_t *cfg_in,
                                       const q4_dasc_profile_t *dasc_profile_opt,
                                       q4_prefill_evict_ctx_t *evict_ctx_opt) {
    q4_pda_cfg_t cfg;
    if (cfg_in) cfg = *cfg_in;
    else        q4_pda_cfg_default(&cfg);

    if (cfg.max_sys_slots == 0u || cfg.max_sys_slots > Q4_PDA_MAX_SYS_SLOTS) {
        cfg.max_sys_slots = Q4_PDA_MAX_SYS_SLOTS;
    }
    if (cfg.ring_max_slots == 0u || cfg.ring_max_slots > Q4_GDN_CKPT_MAX_SLOTS) {
        cfg.ring_max_slots = Q4_GDN_CKPT_MAX_SLOTS;
    }
    if (cfg.min_sys_anchor_tokens == 0u) {
        cfg.min_sys_anchor_tokens = Q4_PDA_MIN_SYS_ANCHOR_TOKS;
    }

    q4_prefix_dual_anchor_t *pda = (q4_prefix_dual_anchor_t *)calloc(1u, sizeof(*pda));
    if (!pda) return NULL;
    if (pthread_mutex_init(&pda->mu, NULL) != 0) {
        free(pda);
        return NULL;
    }

    pda->cfg       = cfg;
    pda->evict_ctx = evict_ctx_opt;
    if (dasc_profile_opt && dasc_profile_opt->valid) {
        pda->dasc_profile     = *dasc_profile_opt;
        pda->has_dasc_profile = true;
    }

    q4_gdn_ckpt_ring_cfg_t rcfg;
    q4_gdn_ckpt_ring_cfg_default(&rcfg);
    rcfg.max_slots       = cfg.ring_max_slots;
    rcfg.tail_backoff    = cfg.tail_backoff;
    rcfg.pin_system_slot = true;
    rcfg.compact_dasc    = cfg.enable_dasc_compaction;
    rcfg.ram_cap_bytes   = cfg.ram_cap_bytes;

    pda->ring = q4_gdn_ckpt_ring_create(
        &rcfg, pda_can_compact_dasc_locked(pda) ? &pda->dasc_profile : NULL);
    if (!pda->ring) {
        pthread_mutex_destroy(&pda->mu);
        free(pda);
        return NULL;
    }

    if (cfg.enable_disk_spill && cfg.spill_dir[0] != '\0') {
        pda_spill_scan_dir_locked(pda);
    }
    pda_sync_stats_locked(pda);
    return pda;
}

void q4_pda_destroy(q4_prefix_dual_anchor_t *pda) {
    if (!pda) return;
    pthread_mutex_lock(&pda->mu);
    for (uint32_t i = 0u; i < Q4_PDA_MAX_SYS_SLOTS; ++i) {
        pda_mem_slot_clear(&pda->sys_bank[i]);
        pda_mem_slot_clear(&pda->media_bank[i]);
    }
    if (pda->ring) {
        q4_gdn_ckpt_ring_destroy(pda->ring);
        pda->ring = NULL;
    }
    pthread_mutex_unlock(&pda->mu);
    pthread_mutex_destroy(&pda->mu);
    free(pda);
}

void q4_pda_clear_ram(q4_prefix_dual_anchor_t *pda) {
    if (!pda) return;
    pthread_mutex_lock(&pda->mu);
    for (uint32_t i = 0u; i < Q4_PDA_MAX_SYS_SLOTS; ++i) {
        pda_mem_slot_clear(&pda->sys_bank[i]);
        pda_mem_slot_clear(&pda->media_bank[i]);
    }
    if (pda->ring) q4_gdn_ckpt_ring_clear(pda->ring);
    pda_sync_stats_locked(pda);
    pthread_mutex_unlock(&pda->mu);
}

void q4_pda_set_dasc_profile(q4_prefix_dual_anchor_t *pda,
                             const q4_dasc_profile_t *dasc_profile_opt) {
    if (!pda) return;
    pthread_mutex_lock(&pda->mu);
    if (dasc_profile_opt && dasc_profile_opt->valid) {
        pda->dasc_profile     = *dasc_profile_opt;
        pda->has_dasc_profile = true;
    } else {
        memset(&pda->dasc_profile, 0, sizeof(pda->dasc_profile));
        pda->has_dasc_profile = false;
    }
    if (pda->ring) {
        q4_gdn_ckpt_ring_set_dasc_profile(
            pda->ring, pda_can_compact_dasc_locked(pda) ? &pda->dasc_profile : NULL);
    }
    pthread_mutex_unlock(&pda->mu);
}

void q4_pda_set_strict_quran_mode(q4_prefix_dual_anchor_t *pda, bool strict) {
    if (!pda) return;
    pthread_mutex_lock(&pda->mu);
    pda->cfg.strict_quran_mode = strict;
    if (pda->ring) {
        q4_gdn_ckpt_ring_set_dasc_profile(
            pda->ring, pda_can_compact_dasc_locked(pda) ? &pda->dasc_profile : NULL);
    }
    pthread_mutex_unlock(&pda->mu);
}

static int pda_save_into_bank_locked(q4_prefix_dual_anchor_t *pda,
                                     pda_mem_slot_t *bank,
                                     uint32_t max_slots,
                                     const uint8_t model_fp_sha256[32],
                                     uint64_t owner_epoch,
                                     uint64_t fold_epoch,
                                     const int32_t *tokens,
                                     uint32_t n_tokens,
                                     q4_pda_anchor_kind_t anchor_kind,
                                     bool has_media,
                                     const uint8_t media_digest_opt[32],
                                     q4_prefix_state_t *io_state) {
    if (max_slots == 0u || max_slots > Q4_PDA_MAX_SYS_SLOTS) {
        return Q4_PDA_ERR_INVALID_ARG;
    }
    uint64_t raw_bytes = 0ULL;
    if (!pda_state_total_bytes(io_state, n_tokens, &raw_bytes)) {
        return Q4_PDA_ERR_OVERFLOW;
    }
    if (pda->cfg.ram_cap_bytes > 0ULL && raw_bytes > pda->cfg.ram_cap_bytes &&
        !pda_can_compact_dasc_locked(pda)) {
        return Q4_PDA_ERR_BUDGET;
    }

    int32_t *tok_cp = (int32_t *)malloc((size_t)n_tokens * sizeof(int32_t));
    if (!tok_cp) return Q4_PDA_ERR_OOM;
    memcpy(tok_cp, tokens, (size_t)n_tokens * sizeof(int32_t));

    /* Optional DASC compaction into a separate buffer so *io_state is NEVER mutated on error! */
    q4_prefix_state_t staged = *io_state;
    uint8_t *packed_dasc = NULL;
    uint64_t packed_dasc_bytes = 0ULL;
    bool dasc_applied = false;
    uint64_t dasc_saved = 0ULL;

    if (pda_can_compact_dasc_locked(pda) &&
        staged.gdn_state_dtype == 0u &&
        staged.gdn_s_data != NULL &&
        staged.gdn_s_bytes > 0ULL) {
        const size_t expected_f32_b = (size_t)pda->dasc_profile.total_heads *
                                      (size_t)pda->dasc_profile.head_dim *
                                      (size_t)pda->dasc_profile.head_dim * sizeof(float);
        if ((uint64_t)expected_f32_b == staged.gdn_s_bytes) {
            const size_t packed_need = q4_dasc_packed_bytes(&pda->dasc_profile);
            if (packed_need > 0u) {
                uint8_t *packed = (uint8_t *)malloc(packed_need);
                if (packed) {
                    size_t out_b = 0u;
                    q4_dasc_stats_t dstats;
                    memset(&dstats, 0, sizeof(dstats));
                    if (q4_dasc_pack_fp32((const float *)(const void *)staged.gdn_s_data,
                                          expected_f32_b / sizeof(float),
                                          &pda->dasc_profile,
                                          packed, packed_need, &out_b, &dstats) == 0 &&
                        out_b > 0u && out_b < staged.gdn_s_bytes) {
                        packed_dasc       = packed;
                        packed_dasc_bytes = (uint64_t)out_b;
                        dasc_applied      = true;
                        dasc_saved        = dstats.bytes_saved;
                    } else {
                        free(packed);
                    }
                }
            }
        }
    }

    q4_prefix_state_t sized_view = staged;
    if (dasc_applied) {
        sized_view.gdn_s_data      = packed_dasc;
        sized_view.gdn_s_bytes     = packed_dasc_bytes;
        sized_view.gdn_state_dtype = Q4_GDN_STATE_DTYPE_DASC;
    }

    uint64_t final_bytes = 0ULL;
    if (!pda_state_total_bytes(&sized_view, n_tokens, &final_bytes)) {
        free(packed_dasc);
        free(tok_cp);
        return Q4_PDA_ERR_OVERFLOW;
    }
    if (pda->cfg.ram_cap_bytes > 0ULL && final_bytes > pda->cfg.ram_cap_bytes) {
        free(packed_dasc);
        free(tok_cp);
        return Q4_PDA_ERR_BUDGET;
    }

    /* Committed: safe to replace gdn_s_data with DASC-compacted buffer */
    if (dasc_applied) {
        free(staged.gdn_s_data);
        staged.gdn_s_data      = packed_dasc;
        staged.gdn_s_bytes     = packed_dasc_bytes;
        staged.gdn_state_dtype = Q4_GDN_STATE_DTYPE_DASC;
    }

    /* Check for exact in-place update or empty slot, else LRU victim */
    int target = -1;
    for (uint32_t i = 0u; i < max_slots; ++i) {
        if (!bank[i].valid) {
            if (target < 0) target = (int)i;
            continue;
        }
        if (bank[i].n_tokens == n_tokens &&
            bank[i].owner_epoch == owner_epoch &&
            bank[i].has_media == has_media &&
            pda_ct_memeq(bank[i].model_fp_sha256, model_fp_sha256, 32u) &&
            (!has_media || (media_digest_opt && pda_ct_memeq(bank[i].media_digest, media_digest_opt, 32u))) &&
            memcmp(bank[i].tokens, tokens, (size_t)n_tokens * sizeof(int32_t)) == 0) {
            target = (int)i;
            break;
        }
    }
    if (target < 0) {
        target = 0;
        uint64_t best_lru = bank[0].lru_seq;
        for (uint32_t i = 1u; i < max_slots; ++i) {
            if (bank[i].lru_seq < best_lru) {
                best_lru = bank[i].lru_seq;
                target   = (int)i;
            }
        }
    }

    /* Evict oldest other slots if combined RAM (sys_bank + media_bank + ring) exceeds ram_cap_bytes */
    if (pda->cfg.ram_cap_bytes > 0ULL) {
        pda_mem_slot_t *other_bank = (bank == pda->sys_bank) ? pda->media_bank : pda->sys_bank;
        const uint32_t raw_other_cap = (bank == pda->sys_bank) ? Q4_PDA_MAX_SYS_SLOTS : pda->cfg.max_sys_slots;
        const uint32_t other_cap = (raw_other_cap <= Q4_PDA_MAX_SYS_SLOTS) ? raw_other_cap : Q4_PDA_MAX_SYS_SLOTS;
        q4_gdn_ckpt_ring_stats_t rstats;
        memset(&rstats, 0, sizeof(rstats));
        if (pda->ring) q4_gdn_ckpt_ring_get_stats(pda->ring, &rstats);

        for (;;) {
            uint64_t used_bank = 0ULL;
            for (uint32_t i = 0u; i < max_slots; ++i) {
                if (bank[i].valid && (int)i != target) used_bank += bank[i].ram_bytes;
            }
            const uint64_t used_other = pda_bank_ram_bytes_locked(other_bank, other_cap);
            uint64_t total_needed = 0ULL;
            if (!pda_u64_add_checked(used_bank, used_other, &total_needed) ||
                !pda_u64_add_checked(total_needed, rstats.total_ram_bytes, &total_needed) ||
                !pda_u64_add_checked(total_needed, final_bytes, &total_needed)) {
                total_needed = UINT64_MAX;
            }
            if (total_needed <= pda->cfg.ram_cap_bytes) break;

            /* Prefer evicting non-sys media_bank slots first when saving into sys_bank,
             * then oldest non-target slot in the active bank. */
            int ev = -1;
            if (bank == pda->sys_bank) {
                uint64_t oldest_m = UINT64_MAX;
                for (uint32_t i = 0u; i < other_cap; ++i) {
                    if (other_bank[i].valid && other_bank[i].lru_seq < oldest_m) {
                        oldest_m = other_bank[i].lru_seq;
                        ev       = (int)i;
                    }
                }
                if (ev >= 0) {
                    pda_mem_slot_clear(&other_bank[(uint32_t)ev]);
                    continue;
                }
            }
            uint64_t oldest = UINT64_MAX;
            for (uint32_t i = 0u; i < max_slots; ++i) {
                if (bank[i].valid && (int)i != target && bank[i].lru_seq < oldest) {
                    oldest = bank[i].lru_seq;
                    ev     = (int)i;
                }
            }
            if (ev < 0) break;
            pda_mem_slot_clear(&bank[(uint32_t)ev]);
        }
    }

    pda_mem_slot_t *dst = &bank[(uint32_t)target];
    pda_mem_slot_clear(dst);
    dst->valid            = true;
    dst->dasc_compacted   = dasc_applied;
    dst->has_media        = has_media;
    dst->anchor_kind      = anchor_kind;
    memcpy(dst->model_fp_sha256, model_fp_sha256, 32u);
    if (has_media && media_digest_opt) memcpy(dst->media_digest, media_digest_opt, 32u);
    dst->owner_epoch      = owner_epoch;
    dst->fold_epoch       = fold_epoch;
    dst->n_tokens         = n_tokens;
    dst->tokens           = tok_cp;
    dst->tok_fnv64        = pda_fnv64_tokens(tokens, n_tokens);
    dst->ram_bytes        = final_bytes;
    dst->dasc_saved_bytes = dasc_saved;
    dst->lru_seq          = ++pda->next_lru_seq;
    dst->state            = staged;

    /* Ownership transferred -> zero caller's struct */
    memset(io_state, 0, sizeof(*io_state));
    return Q4_PDA_OK;
}

int q4_pda_save_anchor_move(q4_prefix_dual_anchor_t *pda,
                            const uint8_t model_fp_sha256[32],
                            uint64_t owner_epoch,
                            uint64_t fold_epoch,
                            const int32_t *tokens,
                            uint32_t n_tokens,
                            q4_pda_anchor_kind_t anchor_kind,
                            bool has_media,
                            const uint8_t media_digest_opt[32],
                            q4_prefix_state_t *io_state) {
    if (!pda || !model_fp_sha256 || !tokens || n_tokens == 0u ||
        n_tokens > Q4_PDA_MAX_TOKENS || !io_state || !pda_state_validate_ptrs(io_state)) {
        return Q4_PDA_ERR_INVALID_ARG;
    }
    if (anchor_kind < Q4_PDA_ANCHOR_SYS_TOOLS || anchor_kind > Q4_PDA_ANCHOR_TURN_END) {
        return Q4_PDA_ERR_INVALID_ARG;
    }

    pthread_mutex_lock(&pda->mu);
    if (has_media && (!pda->cfg.allow_media_hash_match || !media_digest_opt)) {
        pda->stats.media_rejections++;
        pthread_mutex_unlock(&pda->mu);
        return Q4_PDA_ERR_STATE;
    }
    if (pda->cfg.strict_quran_mode && pda_dasc_has_pruned_heads(io_state)) {
        pthread_mutex_unlock(&pda->mu);
        return Q4_PDA_ERR_BLOCKED_VERBATIM;
    }

    int rc = Q4_PDA_OK;
    if (anchor_kind == Q4_PDA_ANCHOR_SYS_TOOLS) {
        /* Persist spill before move-zeroing io_state? Or spill from bank slot after move! */
        rc = pda_save_into_bank_locked(pda, pda->sys_bank, pda->cfg.max_sys_slots,
                                       model_fp_sha256, owner_epoch, fold_epoch,
                                       tokens, n_tokens, anchor_kind,
                                       has_media, media_digest_opt, io_state);
        if (rc == Q4_PDA_OK) {
            pda->stats.saves_sys++;
            if (pda->cfg.enable_disk_spill && pda->cfg.spill_dir[0] != '\0') {
                /* Find the slot we just saved (highest lru_seq) and spill it */
                const pda_mem_slot_t *latest = NULL;
                for (uint32_t i = 0u; i < pda->cfg.max_sys_slots; ++i) {
                    if (pda->sys_bank[i].valid &&
                        (!latest || pda->sys_bank[i].lru_seq > latest->lru_seq)) {
                        latest = &pda->sys_bank[i];
                    }
                }
                if (latest) {
                    (void)pda_spill_write_file_locked(pda, model_fp_sha256, owner_epoch, fold_epoch,
                                                      latest->tokens, latest->n_tokens, anchor_kind,
                                                      has_media, media_digest_opt, &latest->state);
                }
            }
        }
    } else if (has_media) {
        rc = pda_save_into_bank_locked(pda, pda->media_bank, Q4_PDA_MAX_SYS_SLOTS,
                                       model_fp_sha256, owner_epoch, fold_epoch,
                                       tokens, n_tokens, anchor_kind,
                                       true, media_digest_opt, io_state);
        if (rc == Q4_PDA_OK) {
            pda->stats.saves_ring++;
            if (pda->cfg.enable_disk_spill && pda->cfg.spill_dir[0] != '\0') {
                const pda_mem_slot_t *latest = NULL;
                for (uint32_t i = 0u; i < Q4_PDA_MAX_SYS_SLOTS; ++i) {
                    if (pda->media_bank[i].valid &&
                        (!latest || pda->media_bank[i].lru_seq > latest->lru_seq)) {
                        latest = &pda->media_bank[i];
                    }
                }
                if (latest) {
                    (void)pda_spill_write_file_locked(pda, model_fp_sha256, owner_epoch, fold_epoch,
                                                      latest->tokens, latest->n_tokens, anchor_kind,
                                                      true, media_digest_opt, &latest->state);
                }
            }
        }
    } else {
        /* Route non-media conversation anchors (LANDMARK, PRE_THINK, TAIL_T4, TURN_END)
         * directly through q4_gdn_ckpt_ring_save_move() with mixed (owner_epoch, fold_epoch).
         * Clone minimal state for disk spill ONLY if ring save succeeds (zero orphan spill files). */
        q4_prefix_state_t spill_copy;
        memset(&spill_copy, 0, sizeof(spill_copy));
        bool have_spill_copy = false;
        if (pda->cfg.enable_disk_spill && pda->cfg.spill_dir[0] != '\0') {
            if (pda_clone_state(io_state, &spill_copy) == Q4_PDA_OK) {
                have_spill_copy = true;
            }
        }
        q4_gdn_ckpt_kind_t rkind = Q4_CKPT_KIND_TURN_END;
        if (anchor_kind == Q4_PDA_ANCHOR_LANDMARK)       rkind = Q4_CKPT_KIND_SYSTEM; /* Pinned! */
        else if (anchor_kind == Q4_PDA_ANCHOR_PRE_THINK) rkind = Q4_CKPT_KIND_PRE_THINK;
        else if (anchor_kind == Q4_PDA_ANCHOR_TAIL_T4)   rkind = Q4_CKPT_KIND_TAIL_T4;

        const uint64_t eff_epoch = pda_mix_epochs(owner_epoch, fold_epoch);
        int rrc = q4_gdn_ckpt_ring_save_move(pda->ring, model_fp_sha256, eff_epoch,
                                             tokens, n_tokens, rkind, false, io_state);
        if (rrc == 0) {
            pda->stats.saves_ring++;
            if (have_spill_copy) {
                if (pda_can_compact_dasc_locked(pda) && spill_copy.gdn_state_dtype == 0u) {
                    (void)q4_dasc_compact_prefix_state(&spill_copy, &pda->dasc_profile, NULL);
                }
                (void)pda_spill_write_file_locked(pda, model_fp_sha256, owner_epoch, fold_epoch,
                                                  tokens, n_tokens, anchor_kind,
                                                  false, NULL, &spill_copy);
            }
            rc = Q4_PDA_OK;
        } else {
            rc = Q4_PDA_ERR_BUDGET;
        }
        if (have_spill_copy) {
            q4_prefix_state_free(&spill_copy);
        }
    }

    pda_sync_stats_locked(pda);
    pthread_mutex_unlock(&pda->mu);
    return rc;
}

static int pda_find_best_in_bank_locked(pda_mem_slot_t *bank,
                                        uint32_t cap,
                                        const uint8_t model_fp_sha256[32],
                                        uint64_t owner_epoch,
                                        uint64_t fold_epoch,
                                        bool check_fold_epoch,
                                        const int32_t *prompt_ids,
                                        uint32_t max_len,
                                        bool has_media,
                                        const uint8_t media_digest_opt[32],
                                        bool strict_quran_mode,
                                        uint64_t *io_id_rejects,
                                        uint64_t *io_media_rejects) {
    int best_i = -1;
    uint32_t best_len = 0u;
    for (uint32_t i = 0u; i < cap; ++i) {
        const pda_mem_slot_t *s = &bank[i];
        if (!s->valid || !s->tokens || s->n_tokens == 0u || s->n_tokens > max_len) continue;
        if (!pda_ct_memeq(s->model_fp_sha256, model_fp_sha256, 32u) ||
            s->owner_epoch != owner_epoch ||
            (check_fold_epoch && s->fold_epoch != fold_epoch)) {
            if (io_id_rejects) (*io_id_rejects)++;
            continue;
        }
        if (s->has_media != has_media) {
            if (io_media_rejects) (*io_media_rejects)++;
            continue;
        }
        if (has_media &&
            (!media_digest_opt || !pda_ct_memeq(s->media_digest, media_digest_opt, 32u))) {
            if (io_media_rejects) (*io_media_rejects)++;
            continue;
        }
        if (strict_quran_mode && pda_dasc_has_pruned_heads(&s->state)) {
            continue;
        }
        if (memcmp(s->tokens, prompt_ids, (size_t)s->n_tokens * sizeof(int32_t)) != 0) {
            continue;
        }
        if (s->n_tokens > best_len) {
            best_len = s->n_tokens;
            best_i   = (int)i;
        }
    }
    return best_i;
}

int q4_pda_restore_best(q4_prefix_dual_anchor_t *pda,
                        const uint8_t model_fp_sha256[32],
                        uint64_t owner_epoch,
                        uint64_t fold_epoch,
                        const int32_t *prompt_ids,
                        uint32_t n_prompt,
                        uint32_t max_match_len,
                        bool has_media,
                        const uint8_t media_digest_opt[32],
                        bool expand_to_fp32,
                        q4_prefix_state_t *out_state,
                        q4_pda_restore_info_t *out_info) {
    if (out_state) memset(out_state, 0, sizeof(*out_state));
    if (out_info)  memset(out_info,  0, sizeof(*out_info));
    if (!pda || !model_fp_sha256 || !prompt_ids || n_prompt <= 1u || !out_state) {
        return Q4_PDA_ERR_INVALID_ARG;
    }

    uint32_t cap_len = n_prompt - 1u;
    if (max_match_len > 0u && max_match_len < cap_len) cap_len = max_match_len;
    if (cap_len == 0u) return 0;

    /* Snapshot optional pre-restore reclaim hook before inspecting candidates */
    pthread_mutex_lock(&pda->mu);
    pda->stats.lookups++;
    if (has_media && (!pda->cfg.allow_media_hash_match || !media_digest_opt)) {
        pda->stats.media_rejections++;
        pthread_mutex_unlock(&pda->mu);
        return 0;
    }

    const q4_pda_pre_restore_reclaim_fn reclaim_fn = pda->cfg.pre_restore_reclaim_fn;
    void *reclaim_ctx                              = pda->cfg.pre_restore_reclaim_ctx;
    const bool strict_q                            = pda->cfg.strict_quran_mode;

    /* Candidate 1: Protected P_sys+tools bank (fold_epoch independent!) */
    const int sys_idx = pda_find_best_in_bank_locked(
        pda->sys_bank, pda->cfg.max_sys_slots, model_fp_sha256, owner_epoch, fold_epoch, false,
        prompt_ids, cap_len, has_media, media_digest_opt, strict_q,
        &pda->stats.identity_rejections, &pda->stats.media_rejections);

    /* Candidate 2: Media bank (if has_media) OR rolling q4_gdn_ckpt_ring */
    int media_idx = -1;
    uint32_t ring_best_len = 0u;
    if (has_media) {
        media_idx = pda_find_best_in_bank_locked(
            pda->media_bank, Q4_PDA_MAX_SYS_SLOTS, model_fp_sha256, owner_epoch, fold_epoch, true,
            prompt_ids, cap_len, true, media_digest_opt, strict_q,
            &pda->stats.identity_rejections, &pda->stats.media_rejections);
    } else if (pda->ring) {
        /* Peek active ring slots to see longest potential match before cloning */
        const uint64_t eff_epoch = pda_mix_epochs(owner_epoch, fold_epoch);
        for (uint32_t si = 0u; si < Q4_GDN_CKPT_MAX_SLOTS; ++si) {
            q4_gdn_ckpt_slot_meta_t sm;
            if (q4_gdn_ckpt_ring_get_slot_meta(pda->ring, si, &sm) == 0 && sm.valid) {
                if (sm.owner_epoch == eff_epoch && sm.n_tokens <= cap_len &&
                    sm.n_tokens > ring_best_len) {
                    ring_best_len = sm.n_tokens;
                }
            }
        }
    }

    /* Candidate 3: Estimate disk spill restore size if any eligible spill entry exists */
    int spill_idx = -1;
    uint32_t spill_cand_len = 0u;
    uint64_t spill_est_bytes = 0ULL;
    if (pda->cfg.enable_disk_spill && pda->n_spill_entries > 0u) {
        for (uint32_t i = 0u; i < pda->n_spill_entries; ++i) {
            const pda_spill_entry_t *e = &pda->spill_entries[i];
            if (!e->valid || e->n_tokens == 0u || e->n_tokens > cap_len) continue;
            if (!pda_ct_memeq(e->model_fp_sha256, model_fp_sha256, 32u) ||
                e->owner_epoch != owner_epoch ||
                (e->anchor_kind != Q4_PDA_ANCHOR_SYS_TOOLS && e->fold_epoch != fold_epoch)) {
                continue;
            }
            if (e->has_media != has_media) continue;
            if (has_media && !pda_ct_memeq(e->media_digest, media_digest_opt, 32u)) continue;
            if (e->n_tokens > spill_cand_len) {
                spill_cand_len  = e->n_tokens;
                spill_idx       = (int)i;
                spill_est_bytes = e->file_bytes;
            }
        }
    }

    uint64_t est_restore_bytes = 0ULL;
    if (sys_idx >= 0)   est_restore_bytes = pda->sys_bank[(uint32_t)sys_idx].ram_bytes;
    if (media_idx >= 0 && pda->media_bank[(uint32_t)media_idx].ram_bytes > est_restore_bytes) {
        est_restore_bytes = pda->media_bank[(uint32_t)media_idx].ram_bytes;
    }
    if (spill_est_bytes > est_restore_bytes) est_restore_bytes = spill_est_bytes;
    const bool any_candidate = (sys_idx >= 0 || media_idx >= 0 || ring_best_len > 0u || spill_idx >= 0);
    pthread_mutex_unlock(&pda->mu);

    /* Invoke optional pre-restore reclaim callback UNLOCKED to guarantee zero deadlock! */
    uint64_t reclaimed = 0ULL;
    if (any_candidate && reclaim_fn) {
        reclaimed = reclaim_fn(reclaim_ctx, est_restore_bytes);
    }

    /* Evaluate rolling ring hit (exact memcmp + model_fp + mixed epoch inside ring) */
    q4_prefix_state_t ring_st;
    memset(&ring_st, 0, sizeof(ring_st));
    q4_gdn_ckpt_slot_meta_t ring_meta;
    memset(&ring_meta, 0, sizeof(ring_meta));
    bool have_ring_hit = false;

    pthread_mutex_lock(&pda->mu);
    if (!has_media && pda->ring) {
        const uint64_t eff_epoch = pda_mix_epochs(owner_epoch, fold_epoch);
        /* Under strict_quran_mode, defer FP32 expansion until AFTER checking DASC header
         * for pruned heads (ring expand resets gdn_state_dtype to 0u). */
        const bool ring_expand = (expand_to_fp32 && !pda->cfg.strict_quran_mode);
        int rrc = q4_gdn_ckpt_ring_restore_best(pda->ring, model_fp_sha256, eff_epoch,
                                                prompt_ids, n_prompt, cap_len, false,
                                                ring_expand, &ring_st, &ring_meta);
        if (rrc == 1) {
            if (pda->cfg.strict_quran_mode && pda_dasc_has_pruned_heads(&ring_st)) {
                q4_prefix_state_free(&ring_st);
            } else if (expand_to_fp32 && !ring_expand &&
                       ring_st.gdn_state_dtype == Q4_GDN_STATE_DTYPE_DASC) {
                if (q4_dasc_expand_prefix_state(&ring_st, NULL) != 0) {
                    q4_prefix_state_free(&ring_st);
                } else {
                    have_ring_hit = true;
                }
            } else {
                have_ring_hit = true;
            }
        }
    }

    /* Re-check banks under lock (in case another thread modified while unlocked) */
    const int cur_sys = pda_find_best_in_bank_locked(
        pda->sys_bank, pda->cfg.max_sys_slots, model_fp_sha256, owner_epoch, fold_epoch, false,
        prompt_ids, cap_len, has_media, media_digest_opt, pda->cfg.strict_quran_mode,
        NULL, NULL);
    const uint32_t cur_sys_len = (cur_sys >= 0) ? pda->sys_bank[(uint32_t)cur_sys].n_tokens : 0u;

    int cur_med = -1;
    uint32_t cur_med_len = 0u;
    if (has_media) {
        cur_med = pda_find_best_in_bank_locked(
            pda->media_bank, Q4_PDA_MAX_SYS_SLOTS, model_fp_sha256, owner_epoch, fold_epoch, true,
            prompt_ids, cap_len, true, media_digest_opt, pda->cfg.strict_quran_mode,
            NULL, NULL);
        if (cur_med >= 0) cur_med_len = pda->media_bank[(uint32_t)cur_med].n_tokens;
    }

    const uint32_t ram_ring_len = have_ring_hit ? ring_meta.n_tokens : cur_med_len;
    const uint32_t best_ram_len = (ram_ring_len >= cur_sys_len) ? ram_ring_len : cur_sys_len;

    /* Try disk spill only if a spill file could beat best_ram_len */
    q4_prefix_state_t spill_st;
    memset(&spill_st, 0, sizeof(spill_st));
    q4_pda_anchor_kind_t spill_kind = Q4_PDA_ANCHOR_TURN_END;
    uint32_t spill_len = 0u;
    bool have_spill_hit = false;

    if (pda->cfg.enable_disk_spill && pda->n_spill_entries > 0u) {
        /* Try all eligible spill entries in strictly descending n_tokens order until
         * the longest exact token-verified match is found (never stops on unrelated-chat miss). */
        bool spill_tried[Q4_PDA_SPILL_MAX_ENTRIES];
        memset(spill_tried, 0, sizeof(spill_tried));
        bool saw_corrupt = false;
        for (;;) {
            int cand = -1;
            uint32_t cand_len = best_ram_len;
            for (uint32_t i = 0u; i < pda->n_spill_entries; ++i) {
                if (spill_tried[i]) continue;
                const pda_spill_entry_t *e = &pda->spill_entries[i];
                if (!e->valid || e->n_tokens <= cand_len || e->n_tokens > cap_len) continue;
                if (!pda_ct_memeq(e->model_fp_sha256, model_fp_sha256, 32u) ||
                    e->owner_epoch != owner_epoch ||
                    (e->anchor_kind != Q4_PDA_ANCHOR_SYS_TOOLS && e->fold_epoch != fold_epoch)) {
                    continue;
                }
                if (e->has_media != has_media) continue;
                if (has_media && !pda_ct_memeq(e->media_digest, media_digest_opt, 32u)) continue;
                cand_len = e->n_tokens;
                cand     = (int)i;
            }
            if (cand < 0) break;
            spill_tried[(uint32_t)cand] = true;

            bool was_corrupt = false;
            int lrc = pda_spill_load_file_verify(
                pda->spill_entries[(uint32_t)cand].path,
                model_fp_sha256, owner_epoch, fold_epoch,
                prompt_ids, n_prompt, cap_len,
                has_media, media_digest_opt, pda->cfg.strict_quran_mode,
                &spill_st, &spill_kind, &spill_len, &was_corrupt);
            if (lrc == 1) {
                pda->spill_entries[(uint32_t)cand].lru_seq = ++pda->next_lru_seq;
                have_spill_hit = true;
                break;
            }
            if (was_corrupt) {
                pda->stats.corrupt_spill_rejections++;
                pda->spill_entries[(uint32_t)cand].valid = false;
                saw_corrupt = true;
            }
        }
        if (saw_corrupt) {
            pda_spill_compact_invalid_locked(pda);
        }
    }

    /* Select the strictly longest verified winner across Spill, Ring/Media, and Sys Bank */
    if (have_spill_hit && spill_len > best_ram_len) {
        if (have_ring_hit) q4_prefix_state_free(&ring_st);
        bool expanded = false;
        if (expand_to_fp32 && spill_st.gdn_state_dtype == Q4_GDN_STATE_DTYPE_DASC &&
            spill_st.gdn_s_data && q4_dasc_is_blob(spill_st.gdn_s_data, (size_t)spill_st.gdn_s_bytes)) {
            if (q4_dasc_expand_prefix_state(&spill_st, NULL) != 0) {
                q4_prefix_state_free(&spill_st);
                pda->stats.corrupt_spill_rejections++;
                pthread_mutex_unlock(&pda->mu);
                return Q4_PDA_ERR_CORRUPT;
            }
            expanded = true;
        }
        *out_state = spill_st;
        pda->stats.hits_spill++;
        pda->stats.total_tokens_reused += (uint64_t)spill_len;
        if (out_info) {
            out_info->hit                      = true;
            out_info->source                   = Q4_PDA_SRC_DISK_SPILL;
            out_info->anchor_kind              = spill_kind;
            out_info->matched_tokens           = spill_len;
            out_info->seq_len                  = out_state->seq_len;
            out_info->owner_epoch              = owner_epoch;
            out_info->fold_epoch               = fold_epoch;
            out_info->reclaimed_before_restore = reclaimed;
            out_info->expanded_from_dasc       = expanded;
            out_info->has_media                = has_media;
        }
        pthread_mutex_unlock(&pda->mu);
        return 1;
    }
    if (have_spill_hit) q4_prefix_state_free(&spill_st);

    if (ram_ring_len > 0u && ram_ring_len >= cur_sys_len) {
        if (have_ring_hit) {
            *out_state = ring_st;
            pda->stats.hits_ring++;
            pda->stats.total_tokens_reused += (uint64_t)ring_meta.n_tokens;
            q4_pda_anchor_kind_t ak = Q4_PDA_ANCHOR_TURN_END;
            if (ring_meta.kind == Q4_CKPT_KIND_SYSTEM)         ak = Q4_PDA_ANCHOR_LANDMARK;
            else if (ring_meta.kind == Q4_CKPT_KIND_PRE_THINK) ak = Q4_PDA_ANCHOR_PRE_THINK;
            else if (ring_meta.kind == Q4_CKPT_KIND_TAIL_T4)   ak = Q4_PDA_ANCHOR_TAIL_T4;
            if (out_info) {
                out_info->hit                      = true;
                out_info->source                   = Q4_PDA_SRC_GDN_RING;
                out_info->anchor_kind              = ak;
                out_info->matched_tokens           = ring_meta.n_tokens;
                out_info->seq_len                  = out_state->seq_len;
                out_info->owner_epoch              = owner_epoch;
                out_info->fold_epoch               = fold_epoch;
                out_info->reclaimed_before_restore = reclaimed;
                out_info->expanded_from_dasc       = ring_meta.dasc_compacted && expand_to_fp32;
                out_info->has_media                = false;
            }
            pthread_mutex_unlock(&pda->mu);
            return 1;
        }
        if (cur_med >= 0) {
            pda_mem_slot_t *ms = &pda->media_bank[(uint32_t)cur_med];
            q4_prefix_state_t cp;
            int crc = pda_clone_state(&ms->state, &cp);
            if (crc != Q4_PDA_OK) {
                pthread_mutex_unlock(&pda->mu);
                return crc;
            }
            bool expanded = false;
            if (expand_to_fp32 && ms->dasc_compacted && cp.gdn_s_data &&
                q4_dasc_is_blob(cp.gdn_s_data, (size_t)cp.gdn_s_bytes)) {
                if (q4_dasc_expand_prefix_state(&cp, NULL) != 0) {
                    q4_prefix_state_free(&cp);
                    pthread_mutex_unlock(&pda->mu);
                    return Q4_PDA_ERR_CORRUPT;
                }
                expanded = true;
            }
            ms->lru_seq = ++pda->next_lru_seq;
            *out_state  = cp;
            pda->stats.hits_ring++;
            pda->stats.total_tokens_reused += (uint64_t)ms->n_tokens;
            if (out_info) {
                out_info->hit                      = true;
                out_info->source                   = Q4_PDA_SRC_GDN_RING;
                out_info->anchor_kind              = ms->anchor_kind;
                out_info->matched_tokens           = ms->n_tokens;
                out_info->seq_len                  = out_state->seq_len;
                out_info->owner_epoch              = ms->owner_epoch;
                out_info->fold_epoch               = ms->fold_epoch;
                out_info->reclaimed_before_restore = reclaimed;
                out_info->expanded_from_dasc       = expanded;
                out_info->has_media                = true;
            }
            pthread_mutex_unlock(&pda->mu);
            return 1;
        }
    }
    if (have_ring_hit) q4_prefix_state_free(&ring_st);

    if (cur_sys >= 0) {
        pda_mem_slot_t *ss = &pda->sys_bank[(uint32_t)cur_sys];
        q4_prefix_state_t cp;
        int crc = pda_clone_state(&ss->state, &cp);
        if (crc != Q4_PDA_OK) {
            pthread_mutex_unlock(&pda->mu);
            return crc;
        }
        bool expanded = false;
        if (expand_to_fp32 && ss->dasc_compacted && cp.gdn_s_data &&
            q4_dasc_is_blob(cp.gdn_s_data, (size_t)cp.gdn_s_bytes)) {
            if (q4_dasc_expand_prefix_state(&cp, NULL) != 0) {
                q4_prefix_state_free(&cp);
                pthread_mutex_unlock(&pda->mu);
                return Q4_PDA_ERR_CORRUPT;
            }
            expanded = true;
        }
        ss->lru_seq = ++pda->next_lru_seq;
        *out_state  = cp;
        pda->stats.hits_sys++;
        pda->stats.total_tokens_reused += (uint64_t)ss->n_tokens;
        if (out_info) {
            out_info->hit                      = true;
            out_info->source                   = Q4_PDA_SRC_SYS_BANK;
            out_info->anchor_kind              = Q4_PDA_ANCHOR_SYS_TOOLS;
            out_info->matched_tokens           = ss->n_tokens;
            out_info->seq_len                  = out_state->seq_len;
            out_info->owner_epoch              = ss->owner_epoch;
            out_info->fold_epoch               = ss->fold_epoch;
            out_info->reclaimed_before_restore = reclaimed;
            out_info->expanded_from_dasc       = expanded;
            out_info->has_media                = ss->has_media;
        }
        pthread_mutex_unlock(&pda->mu);
        return 1;
    }

    pthread_mutex_unlock(&pda->mu);
    return 0;
}

int q4_pda_on_prefill_complete(q4_prefix_dual_anchor_t *pda,
                               uint32_t prompt_tokens,
                               uint32_t ram_budget_mb,
                               double mem_total_mb,
                               double mem_avail_mb,
                               bool is_ufs_spill_mode,
                               q4_prefill_evict_run_stats_t *out_evict_stats_opt) {
    if (out_evict_stats_opt) memset(out_evict_stats_opt, 0, sizeof(*out_evict_stats_opt));
    if (!pda) return Q4_PDA_ERR_INVALID_ARG;

    pthread_mutex_lock(&pda->mu);
    q4_prefill_evict_ctx_t *ectx = pda->evict_ctx;
    pthread_mutex_unlock(&pda->mu);

    if (!ectx) return Q4_PDA_OK;

    const q4_prefill_evict_policy_t pol = q4_prefill_evict_select_policy(
        ram_budget_mb, mem_total_mb, mem_avail_mb, is_ufs_spill_mode, NULL);
    q4_prefill_evict_run_stats_t rstats;
    memset(&rstats, 0, sizeof(rstats));
    int rc = q4_prefill_evict_run(ectx, pol, prompt_tokens, &rstats);
    if (rc != 0) return Q4_PDA_ERR_STATE;

    pthread_mutex_lock(&pda->mu);
    pda->stats.prefill_evict_runs++;
    pda->stats.prefill_evict_bytes_reclaimed += rstats.total_bytes_reclaimed;
    pthread_mutex_unlock(&pda->mu);

    if (out_evict_stats_opt) *out_evict_stats_opt = rstats;
    return Q4_PDA_OK;
}

void q4_pda_get_stats(const q4_prefix_dual_anchor_t *pda, q4_pda_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!pda) return;
    q4_prefix_dual_anchor_t *mpda = (q4_prefix_dual_anchor_t *)pda;
    pthread_mutex_lock(&mpda->mu);
    pda_sync_stats_locked(mpda);
    *out = mpda->stats;
    pthread_mutex_unlock(&mpda->mu);
}

/* =========================================================================
 * 3. #3825 sSAM -> HorizonKV Exact 2-Page Force-Include Bridge
 * ========================================================================= */

void q4_sam_hkv_cfg_default(q4_sam_hkv_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->min_match_len       = Q4_SAM_HKV_DEF_MIN_MATCH_LEN;
    cfg->page_tokens         = Q4_SAM_HKV_DEF_PAGE_TOKENS;
    cfg->lookahead_tokens    = Q4_SAM_HKV_DEF_LOOKAHEAD_TOKS;
    cfg->local_window_tokens = Q4_SAM_HKV_DEF_LOCAL_WINDOW;
    cfg->max_pin_r4_blocks   = 8u; /* Covers exact match + 16-tok lookahead + page neighbors */
}

static void sam_hkv_add_u32_sorted_unique(uint32_t *arr, uint32_t *cnt, uint32_t cap, uint32_t val) {
    for (uint32_t i = 0u; i < *cnt; ++i) {
        if (arr[i] == val) return;
    }
    if (*cnt >= cap) return;
    uint32_t ins = 0u;
    while (ins < *cnt && arr[ins] < val) ins++;
    if (ins < *cnt) {
        memmove(arr + ins + 1u, arr + ins, (size_t)(*cnt - ins) * sizeof(uint32_t));
    }
    arr[ins] = val;
    (*cnt)++;
}

int q4_sam_hkv_extract_hint_raw(const q4_sam_hkv_cfg_t *cfg_opt,
                                uint32_t match_end_pos,
                                uint32_t match_len,
                                uint32_t ctx_len,
                                uint32_t total_r4_blocks_opt,
                                uint32_t sbox_width_blks_opt,
                                q4_sam_hkv_hint_t *out_hint) {
    if (out_hint) memset(out_hint, 0, sizeof(*out_hint));
    if (!out_hint) return Q4_PDA_ERR_INVALID_ARG;

    q4_sam_hkv_cfg_t cfg;
    if (cfg_opt) cfg = *cfg_opt;
    else         q4_sam_hkv_cfg_default(&cfg);

    if (cfg.page_tokens == 0u || cfg.min_match_len == 0u) return Q4_PDA_ERR_INVALID_ARG;
    if (cfg.max_pin_r4_blocks == 0u || cfg.max_pin_r4_blocks > Q4_SAM_HKV_MAX_PIN_R4_BLOCKS) {
        cfg.max_pin_r4_blocks = Q4_SAM_HKV_MAX_PIN_R4_BLOCKS;
    }

    const uint32_t sbox_w = (sbox_width_blks_opt > 0u) ? sbox_width_blks_opt
                                                       : Q4_HKV_SBOX_DEFAULT_WIDTH;

    out_hint->match_end_pos = match_end_pos;
    out_hint->match_len     = match_len;
    out_hint->page_tokens   = cfg.page_tokens;

    /* Gate 1: minimum suffix match length L >= min_match_len (default 4) */
    if (match_len < cfg.min_match_len) {
        return Q4_PDA_OK;
    }
    /* Gate 2: cold/spilled QSA history only (match_end_pos < ctx_len - local_window) */
    if (ctx_len <= cfg.local_window_tokens) {
        return Q4_PDA_OK;
    }
    const uint32_t cold_limit = ctx_len - cfg.local_window_tokens;
    if (match_end_pos >= cold_limit) {
        return Q4_PDA_OK;
    }

    /* Exact 2-page pin set: { floor(p* / B_page), floor((p* + lookahead) / B_page) } */
    const uint32_t page0 = match_end_pos / cfg.page_tokens;
    uint32_t pos1 = match_end_pos;
    if (cfg.lookahead_tokens <= cold_limit - 1u - match_end_pos) {
        pos1 = match_end_pos + cfg.lookahead_tokens;
    } else {
        pos1 = cold_limit - 1u;
    }
    const uint32_t page1 = pos1 / cfg.page_tokens;

    out_hint->page_ids[0u] = page0;
    out_hint->n_pages      = 1u;
    if (page1 != page0) {
        out_hint->page_ids[1u] = page1;
        out_hint->n_pages      = 2u;
    }

    /* Derive exact R=4 QSA indexer block IDs covering [match_end_pos .. pos1]
     * (plus boundary blocks of the 1..2 pinned pages up to cfg.max_pin_r4_blocks). */
    const uint64_t max_r4_u64 = (total_r4_blocks_opt > 0u)
                              ? (uint64_t)total_r4_blocks_opt
                              : (((uint64_t)cold_limit + (uint64_t)Q4_FA_IDX_R_BLOCK - 1ULL) /
                                 (uint64_t)Q4_FA_IDX_R_BLOCK);
    const uint32_t max_r4 = (max_r4_u64 > (uint64_t)UINT32_MAX) ? UINT32_MAX : (uint32_t)max_r4_u64;
    if (max_r4 == 0u) {
        out_hint->n_pages = 0u;
        return Q4_PDA_OK;
    }

    /* Priority 1: Exact R=4 blocks spanning the literal match & continuation [p* .. pos1] */
    const uint32_t b_start = match_end_pos / Q4_FA_IDX_R_BLOCK;
    const uint32_t b_end   = pos1 / Q4_FA_IDX_R_BLOCK;
    for (uint32_t b = b_start; b <= b_end && b < max_r4; ++b) {
        sam_hkv_add_u32_sorted_unique(out_hint->r4_block_ids, &out_hint->n_r4_blocks,
                                      cfg.max_pin_r4_blocks, b);
    }
    /* Priority 2: Leading R=4 block of each pinned page (if capacity remains) */
    for (uint32_t pi = 0u; pi < out_hint->n_pages; ++pi) {
        const uint64_t p_tok0 = (uint64_t)out_hint->page_ids[pi] * (uint64_t)cfg.page_tokens;
        const uint64_t p_blk0 = p_tok0 / (uint64_t)Q4_FA_IDX_R_BLOCK;
        if (p_blk0 < (uint64_t)max_r4) {
            sam_hkv_add_u32_sorted_unique(out_hint->r4_block_ids, &out_hint->n_r4_blocks,
                                          cfg.max_pin_r4_blocks, (uint32_t)p_blk0);
        }
    }

    /* Map pinned R=4 blocks to deduplicated HorizonKV SBOX IDs */
    for (uint32_t i = 0u; i < out_hint->n_r4_blocks; ++i) {
        const uint32_t sid = out_hint->r4_block_ids[i] / sbox_w;
        sam_hkv_add_u32_sorted_unique(out_hint->sbox_ids, &out_hint->n_sboxes,
                                      Q4_SAM_HKV_MAX_PIN_PAGES, sid);
    }

    out_hint->active = (out_hint->n_pages > 0u && out_hint->n_r4_blocks > 0u);
    return Q4_PDA_OK;
}

int q4_sam_hkv_extract_hint(const q4_sam_hkv_cfg_t *cfg_opt,
                            const q4_sam_spec_t *sam,
                            uint32_t ctx_len,
                            uint32_t total_r4_blocks_opt,
                            uint32_t sbox_width_blks_opt,
                            q4_sam_hkv_hint_t *out_hint) {
    if (out_hint) memset(out_hint, 0, sizeof(*out_hint));
    if (!out_hint) return Q4_PDA_ERR_INVALID_ARG;
    if (!sam) return Q4_PDA_OK;

    const uint32_t mlen = q4_sam_spec_match_len(sam);
    const uint32_t mend = q4_sam_spec_match_end(sam);
    if (mend == 0u) return Q4_PDA_OK;
    return q4_sam_hkv_extract_hint_raw(cfg_opt, mend, mlen, ctx_len,
                                       total_r4_blocks_opt, sbox_width_blks_opt, out_hint);
}

int q4_sam_hkv_merge_pinned_pages(const q4_sam_hkv_hint_t *hint,
                                  uint32_t *io_page_ids,
                                  uint32_t *io_n_pages,
                                  uint32_t topk_pages,
                                  uint32_t *out_newly_pinned_opt) {
    if (out_newly_pinned_opt) *out_newly_pinned_opt = 0u;
    if (!io_page_ids || !io_n_pages || topk_pages == 0u || *io_n_pages > topk_pages) {
        return Q4_PDA_ERR_INVALID_ARG;
    }
    if (!hint || !hint->active || hint->n_pages == 0u) {
        return Q4_PDA_OK;
    }

    /* Deduplicate incoming hint page IDs (handles hand-crafted/fuzz hints safely) */
    uint32_t pins[Q4_SAM_HKV_MAX_PIN_PAGES];
    uint32_t n_pins = 0u;
    const uint32_t raw_n = (hint->n_pages <= Q4_SAM_HKV_MAX_PIN_PAGES)
                         ? hint->n_pages : Q4_SAM_HKV_MAX_PIN_PAGES;
    for (uint32_t i = 0u; i < raw_n; ++i) {
        const uint32_t p = hint->page_ids[i];
        bool dup = false;
        for (uint32_t j = 0u; j < n_pins; ++j) {
            if (pins[j] == p) { dup = true; break; }
        }
        if (!dup) pins[n_pins++] = p;
    }

    uint32_t n = *io_n_pages;
    uint32_t newly_pinned = 0u;
    for (uint32_t pi = 0u; pi < n_pins; ++pi) {
        const uint32_t target_p = pins[pi];
        bool found = false;
        for (uint32_t i = 0u; i < n; ++i) {
            if (io_page_ids[i] == target_p) {
                found = true;
                break;
            }
        }
        if (found) continue;

        if (n < topk_pages) {
            io_page_ids[n++] = target_p;
            newly_pinned++;
        } else {
            /* Replace lowest-priority tail slot that is NOT itself a pinned page */
            bool replaced = false;
            for (uint32_t idx = n; idx > 0u; --idx) {
                const uint32_t pos = idx - 1u;
                bool is_pin = false;
                for (uint32_t pj = 0u; pj < n_pins; ++pj) {
                    if (io_page_ids[pos] == pins[pj]) { is_pin = true; break; }
                }
                if (!is_pin) {
                    io_page_ids[pos] = target_p;
                    newly_pinned++;
                    replaced = true;
                    break;
                }
            }
            if (!replaced) break;
        }
    }

    *io_n_pages = n;
    if (out_newly_pinned_opt) *out_newly_pinned_opt = newly_pinned;
    return Q4_PDA_OK;
}

typedef struct sam_hkv_blk_pair {
    uint32_t blk_id;
    float    score;
} sam_hkv_blk_pair_t;

static int cmp_sam_hkv_blk_desc(const void *a, const void *b) {
    const sam_hkv_blk_pair_t *pa = (const sam_hkv_blk_pair_t *)a;
    const sam_hkv_blk_pair_t *pb = (const sam_hkv_blk_pair_t *)b;
    if (pa->score > pb->score) return -1;
    if (pa->score < pb->score) return 1;
    return (pa->blk_id < pb->blk_id) ? -1 : ((pa->blk_id > pb->blk_id) ? 1 : 0);
}

int q4_sam_hkv_sbox_stage1a_topk(const q4_hkv_sbox_index_t *idx,
                                 const float q_ix_512[Q4_FA_IDX_Q_FLOATS],
                                 uint32_t topk_blocks,
                                 float debias_alpha,
                                 q4_hkv_sbox_rank_mode_t rank_mode,
                                 uint32_t max_sboxes_to_open,
                                 q4_hkv_sbox_score_blocks_fn score_cb,
                                 void *score_user,
                                 const q4_sam_hkv_hint_t *hint_opt,
                                 uint32_t *out_blk_ids,
                                 float *out_blk_scores_opt,
                                 uint32_t *out_n_blocks,
                                 q4_hkv_sbox_prune_stats_t *out_stats_opt,
                                 q4_sam_hkv_bridge_stats_t *io_bridge_stats_opt) {
    if (io_bridge_stats_opt) io_bridge_stats_opt->queries++;

    int rc = q4_hkv_sbox_stage1a_topk(idx, q_ix_512, topk_blocks, debias_alpha,
                                      rank_mode, max_sboxes_to_open, score_cb, score_user,
                                      out_blk_ids, out_blk_scores_opt, out_n_blocks, out_stats_opt);
    if (rc != Q4_HKV_OK) return rc;

    if (!hint_opt || !hint_opt->active || hint_opt->n_r4_blocks == 0u ||
        idx->total_r4_blocks == 0u || idx->n_sboxes == 0u || idx->sbox_width_blks == 0u) {
        if (io_bridge_stats_opt && hint_opt && !hint_opt->active) {
            if (hint_opt->match_len < Q4_SAM_HKV_DEF_MIN_MATCH_LEN) {
                io_bridge_stats_opt->hints_skipped_short++;
            } else {
                io_bridge_stats_opt->hints_skipped_local++;
            }
        }
        return Q4_HKV_OK;
    }

    if (io_bridge_stats_opt) io_bridge_stats_opt->hints_active++;

    /* Deduplicate & bounds-filter pinned R=4 block IDs */
    uint32_t valid_pins[Q4_SAM_HKV_MAX_PIN_R4_BLOCKS];
    uint32_t n_valid_pins = 0u;
    const uint32_t raw_nb = (hint_opt->n_r4_blocks <= Q4_SAM_HKV_MAX_PIN_R4_BLOCKS)
                          ? hint_opt->n_r4_blocks : Q4_SAM_HKV_MAX_PIN_R4_BLOCKS;
    const uint32_t pin_cap = (topk_blocks < Q4_SAM_HKV_MAX_PIN_R4_BLOCKS)
                           ? topk_blocks : Q4_SAM_HKV_MAX_PIN_R4_BLOCKS;
    for (uint32_t i = 0u; i < raw_nb && n_valid_pins < pin_cap; ++i) {
        const uint32_t b = hint_opt->r4_block_ids[i];
        if (b >= idx->total_r4_blocks) continue;
        bool dup = false;
        for (uint32_t j = 0u; j < n_valid_pins; ++j) {
            if (valid_pins[j] == b) { dup = true; break; }
        }
        if (!dup) valid_pins[n_valid_pins++] = b;
    }
    if (n_valid_pins == 0u) return Q4_HKV_OK;

    /* Identify which pinned blocks are missing from Stage-1a output */
    uint32_t n = *out_n_blocks;
    uint32_t missing_blks[Q4_SAM_HKV_MAX_PIN_R4_BLOCKS];
    uint32_t n_missing = 0u;
    for (uint32_t pi = 0u; pi < n_valid_pins; ++pi) {
        const uint32_t target_b = valid_pins[pi];
        bool present = false;
        for (uint32_t i = 0u; i < n; ++i) {
            if (out_blk_ids[i] == target_b) {
                present = true;
                break;
            }
        }
        if (present) {
            if (io_bridge_stats_opt) io_bridge_stats_opt->blocks_already_present++;
        } else {
            missing_blks[n_missing++] = target_b;
        }
    }
    if (n_missing == 0u) return Q4_HKV_OK;

    /* Score each distinct SBOX containing missing pinned blocks using the EXACT unmodified score_cb.
     * Single scratch allocation strictly outside loops (perf-lint clean). */
    float *sbox_scores = (float *)malloc((size_t)idx->sbox_width_blks * sizeof(float));
    if (!sbox_scores) return Q4_HKV_ERR_OOM;

    float missing_scores[Q4_SAM_HKV_MAX_PIN_R4_BLOCKS];
    for (uint32_t i = 0u; i < n_missing; ++i) missing_scores[i] = 0.0f;

    uint32_t scored_sboxes[Q4_SAM_HKV_MAX_PIN_R4_BLOCKS];
    uint32_t n_scored_sboxes = 0u;
    for (uint32_t mi = 0u; mi < n_missing; ++mi) {
        const uint32_t blk = missing_blks[mi];
        const uint32_t sid = blk / idx->sbox_width_blks;
        if (sid >= idx->n_sboxes) continue;

        bool already_scored = false;
        for (uint32_t si = 0u; si < n_scored_sboxes; ++si) {
            if (scored_sboxes[si] == sid) { already_scored = true; break; }
        }
        if (already_scored) continue;

        const q4_hkv_sbox_t *box = &idx->boxes[sid];
        if (box->n_blocks == 0u || box->n_blocks > idx->sbox_width_blks) {
            free(sbox_scores);
            return Q4_HKV_ERR_STATE;
        }
        if (score_cb(score_user, sid, box->base_r4_blk, box->n_blocks, q_ix_512, sbox_scores) != 0) {
            free(sbox_scores);
            return Q4_HKV_ERR_IO;
        }
        scored_sboxes[n_scored_sboxes++] = sid;
        if (io_bridge_stats_opt) io_bridge_stats_opt->sboxes_force_opened++;

        /* Populate exact unmodified scores for all missing blocks residing in this SBOX */
        for (uint32_t mj = mi; mj < n_missing; ++mj) {
            const uint32_t b2 = missing_blks[mj];
            if (b2 >= box->base_r4_blk && b2 < box->base_r4_blk + box->n_blocks) {
                float sc = sbox_scores[b2 - box->base_r4_blk];
                if (!isfinite(sc)) sc = 0.0f;
                missing_scores[mj] = sc;
            }
        }
    }
    free(sbox_scores);

    /* Force-include missing pinned blocks by replacing lowest-scoring non-pinned tail entries */
    for (uint32_t mi = 0u; mi < n_missing; ++mi) {
        const uint32_t blk = missing_blks[mi];
        const float    sc  = missing_scores[mi];
        if (n < topk_blocks) {
            out_blk_ids[n] = blk;
            if (out_blk_scores_opt) out_blk_scores_opt[n] = sc;
            n++;
            if (io_bridge_stats_opt) io_bridge_stats_opt->blocks_force_included++;
        } else {
            bool replaced = false;
            for (uint32_t idx_rev = n; idx_rev > 0u; --idx_rev) {
                const uint32_t pos = idx_rev - 1u;
                bool is_pin = false;
                for (uint32_t pj = 0u; pj < n_valid_pins; ++pj) {
                    if (out_blk_ids[pos] == valid_pins[pj]) { is_pin = true; break; }
                }
                if (!is_pin) {
                    out_blk_ids[pos] = blk;
                    if (out_blk_scores_opt) out_blk_scores_opt[pos] = sc;
                    if (io_bridge_stats_opt) io_bridge_stats_opt->blocks_force_included++;
                    replaced = true;
                    break;
                }
            }
            if (!replaced) break;
        }
    }
    *out_n_blocks = n;

    /* Preserve exact descending score order when caller requested scores (0 score distortion!) */
    if (out_blk_scores_opt && n > 1u) {
        sam_hkv_blk_pair_t *pairs = (sam_hkv_blk_pair_t *)malloc((size_t)n * sizeof(sam_hkv_blk_pair_t));
        if (!pairs) return Q4_HKV_ERR_OOM;
        for (uint32_t i = 0u; i < n; ++i) {
            pairs[i].blk_id = out_blk_ids[i];
            pairs[i].score  = out_blk_scores_opt[i];
        }
        qsort(pairs, (size_t)n, sizeof(sam_hkv_blk_pair_t), cmp_sam_hkv_blk_desc);
        for (uint32_t i = 0u; i < n; ++i) {
            out_blk_ids[i]        = pairs[i].blk_id;
            out_blk_scores_opt[i] = pairs[i].score;
        }
        free(pairs);
    }

    return Q4_HKV_OK;
}

/* =========================================================================
 * 4. Conservative Sacred Quran / Tajweed UTF-8 Verbatim Detector
 * ========================================================================= */

static bool pda_contains_bytes(const uint8_t *hay, size_t hlen,
                               const uint8_t *ndl, size_t nlen) {
    if (!hay || !ndl || nlen == 0u || hlen < nlen) return false;
    for (size_t i = 0u; i + nlen <= hlen; ++i) {
        if (memcmp(hay + i, ndl, nlen) == 0) return true;
    }
    return false;
}

static bool pda_contains_ascii_icase(const char *hay, size_t hlen, const char *ndl) {
    if (!hay || !ndl || ndl[0] == '\0') return false;
    const size_t nlen = strlen(ndl);
    if (hlen < nlen) return false;
    for (size_t i = 0u; i + nlen <= hlen; ++i) {
        size_t j = 0u;
        while (j < nlen) {
            unsigned char a = (unsigned char)hay[i + j];
            unsigned char b = (unsigned char)ndl[j];
            if (a >= 'A' && a <= 'Z') a = (unsigned char)(a + ('a' - 'A'));
            if (b >= 'A' && b <= 'Z') b = (unsigned char)(b + ('a' - 'A'));
            if (a != b) break;
            ++j;
        }
        if (j == nlen) return true;
    }
    return false;
}

bool q4_pda_text_is_sacred_quran(const char *utf8, size_t len) {
    if (!utf8 || len == 0u) return false;
    const uint8_t *b = (const uint8_t *)utf8;

    /* 1. UTF-8 Uthmani / Mushaf Qur'anic marks (matches include/q4_quran_tajweed.h):
     *    - U+0610..U+061A (0xD8 0x90..0x9A): honorific/Qur'anic signs
     *    - U+0670..U+0671 (0xD9 0xB0..0xB1): Dagger Alif & Alif Wasla
     *    - U+06D6..U+06ED (0xDB 0x96..0xAD): Uthmani Waqf / Sajdah / small letters
     *    - U+08F0..U+08F2 (0xE0 0xA3 0xB0..0xB2): Uthmani sequential open tanween
     *    Plus conservative Arabic harakat/tashkeel density guard (>= 6 marks in
     *    U+064B..U+0655 = 0xD9 0x8B..0x95) protecting vocalized verses from all 114 Surahs. */
    uint32_t harakat_cnt = 0u;
    for (size_t i = 0u; i + 1u < len; ++i) {
        if (b[i] == 0xD8u && b[i + 1u] >= 0x90u && b[i + 1u] <= 0x9Au) return true;
        if (b[i] == 0xD9u && (b[i + 1u] == 0xB0u || b[i + 1u] == 0xB1u)) return true;
        if (b[i] == 0xDBu && b[i + 1u] >= 0x96u && b[i + 1u] <= 0xADu) return true;
        if (b[i] == 0xD9u && b[i + 1u] >= 0x8Bu && b[i + 1u] <= 0x95u) {
            if (++harakat_cnt >= 6u) return true;
        }
        if (i + 2u < len && b[i] == 0xE0u && b[i + 1u] == 0xA3u &&
            b[i + 2u] >= 0xB0u && b[i + 2u] <= 0xB2u) {
            return true;
        }
    }

    /* 2. Exact UTF-8 Arabic Quran / Surah / Ayah / Mushaf / Bismillah markers AND
     *    canonical plain-script (unvocalized) Quranic verse phrases (Al-Fatihah,
     *    Al-Ikhlas, Al-Mu'awwidhatayn, Ayat al-Kursi, Al-Baqarah opening). */
    static const uint8_t k_ar_quran[]   = { 0xD9,0x82,0xD8,0xB1,0xD8,0xA2,0xD9,0x86 };
    static const uint8_t k_ar_surah[]   = { 0xD8,0xB3,0xD9,0x88,0xD8,0xB1,0xD8,0xA9 };
    static const uint8_t k_ar_ayah[]    = { 0xD8,0xA2,0xD9,0x8A,0xD8,0xA9 };
    static const uint8_t k_ar_ayaat[]   = { 0xD8,0xA2,0xD9,0x8A,0xD8,0xA7,0xD8,0xAA };
    static const uint8_t k_ar_bism[]    = { 0xD8,0xA8,0xD8,0xB3,0xD9,0x85,0x20,
                                            0xD8,0xA7,0xD9,0x84,0xD9,0x84,0xD9,0x87 };
    static const uint8_t k_ar_tajweed[] = { 0xD8,0xAA,0xD8,0xAC,0xD9,0x88,0xD9,0x8A,0xD8,0xAF };
    static const uint8_t k_ar_mushaf[]  = { 0xD9,0x85,0xD8,0xB5,0xD8,0xAD,0xD9,0x81 };
    static const uint8_t k_ar_tilawah[] = { 0xD8,0xAA,0xD9,0x84,0xD8,0xA7,0xD9,0x88,0xD8,0xA9 };
    static const uint8_t k_ar_audhu[]   = { 0xD8,0xA3,0xD8,0xB9,0xD9,0x88,0xD8,0xB0,0x20,
                                            0xD8,0xA8,0xD8,0xA7,0xD9,0x84,0xD9,0x84,0xD9,0x87 };
    static const uint8_t k_ar_fatiha1[] = { 0xD8,0xA7,0xD9,0x84,0xD8,0xAD,0xD9,0x85,0xD8,0xAF,0x20,
                                            0xD9,0x84,0xD9,0x84,0xD9,0x87,0x20,0xD8,0xB1,0xD8,0xA8,0x20,
                                            0xD8,0xA7,0xD9,0x84,0xD8,0xB9,0xD8,0xA7,0xD9,0x84,0xD9,0x85,
                                            0xD9,0x8A,0xD9,0x86 };
    static const uint8_t k_ar_fatiha2[] = { 0xD8,0xA7,0xD9,0x84,0xD8,0xB1,0xD8,0xAD,0xD9,0x85,0xD9,0x86,
                                            0x20,0xD8,0xA7,0xD9,0x84,0xD8,0xB1,0xD8,0xAD,0xD9,0x8A,0xD9,0x85 };
    static const uint8_t k_ar_fatiha3[] = { 0xD9,0x85,0xD8,0xA7,0xD9,0x84,0xD9,0x83,0x20,
                                            0xD9,0x8A,0xD9,0x88,0xD9,0x85,0x20,
                                            0xD8,0xA7,0xD9,0x84,0xD8,0xAF,0xD9,0x8A,0xD9,0x86 };
    static const uint8_t k_ar_fatiha4[] = { 0xD8,0xA5,0xD9,0x8A,0xD8,0xA7,0xD9,0x83,0x20,
                                            0xD9,0x86,0xD8,0xB9,0xD8,0xA8,0xD8,0xAF };
    static const uint8_t k_ar_fatiha5[] = { 0xD8,0xA7,0xD9,0x87,0xD8,0xAF,0xD9,0x86,0xD8,0xA7,0x20,
                                            0xD8,0xA7,0xD9,0x84,0xD8,0xB5,0xD8,0xB1,0xD8,0xA7,0xD8,0xB7 };
    static const uint8_t k_ar_ikhlas1[] = { 0xD9,0x82,0xD9,0x84,0x20,0xD9,0x87,0xD9,0x88,0x20,
                                            0xD8,0xA7,0xD9,0x84,0xD9,0x84,0xD9,0x87,0x20,
                                            0xD8,0xA3,0xD8,0xAD,0xD8,0xAF };
    static const uint8_t k_ar_ikhlas1b[]= { 0xD9,0x82,0xD9,0x84,0x20,0xD9,0x87,0xD9,0x88,0x20,
                                            0xD8,0xA7,0xD9,0x84,0xD9,0x84,0xD9,0x87,0x20,
                                            0xD8,0xA7,0xD8,0xAD,0xD8,0xAF };
    static const uint8_t k_ar_ikhlas2[] = { 0xD8,0xA7,0xD9,0x84,0xD9,0x84,0xD9,0x87,0x20,
                                            0xD8,0xA7,0xD9,0x84,0xD8,0xB5,0xD9,0x85,0xD8,0xAF };
    static const uint8_t k_ar_muaw1[]   = { 0xD9,0x82,0xD9,0x84,0x20,0xD8,0xA3,0xD8,0xB9,0xD9,0x88,
                                            0xD8,0xB0,0x20,0xD8,0xA8,0xD8,0xB1,0xD8,0xA8 };
    static const uint8_t k_ar_muaw1b[]  = { 0xD9,0x82,0xD9,0x84,0x20,0xD8,0xA7,0xD8,0xB9,0xD9,0x88,
                                            0xD8,0xB0,0x20,0xD8,0xA8,0xD8,0xB1,0xD8,0xA8 };
    static const uint8_t k_ar_kursi[]   = { 0xD8,0xA7,0xD9,0x84,0xD8,0xAD,0xD9,0x8A,0x20,
                                            0xD8,0xA7,0xD9,0x84,0xD9,0x82,0xD9,0x8A,0xD9,0x88,0xD9,0x85 };
    static const uint8_t k_ar_baqarah[] = { 0xD8,0xB0,0xD9,0x84,0xD9,0x83,0x20,
                                            0xD8,0xA7,0xD9,0x84,0xD9,0x83,0xD8,0xAA,0xD8,0xA7,0xD8,0xA8,
                                            0x20,0xD9,0x84,0xD8,0xA7,0x20,0xD8,0xB1,0xD9,0x8A,0xD8,0xA8 };
    static const uint8_t k_ar_sadaqa[]  = { 0xD8,0xB5,0xD8,0xAF,0xD9,0x82,0x20,
                                            0xD8,0xA7,0xD9,0x84,0xD9,0x84,0xD9,0x87,0x20,
                                            0xD8,0xA7,0xD9,0x84,0xD8,0xB9,0xD8,0xB8,0xD9,0x8A,0xD9,0x85 };
    if (pda_contains_bytes(b, len, k_ar_quran,    sizeof(k_ar_quran))    ||
        pda_contains_bytes(b, len, k_ar_surah,    sizeof(k_ar_surah))    ||
        pda_contains_bytes(b, len, k_ar_ayah,     sizeof(k_ar_ayah))     ||
        pda_contains_bytes(b, len, k_ar_ayaat,    sizeof(k_ar_ayaat))    ||
        pda_contains_bytes(b, len, k_ar_bism,     sizeof(k_ar_bism))     ||
        pda_contains_bytes(b, len, k_ar_tajweed,  sizeof(k_ar_tajweed))  ||
        pda_contains_bytes(b, len, k_ar_mushaf,   sizeof(k_ar_mushaf))   ||
        pda_contains_bytes(b, len, k_ar_tilawah,  sizeof(k_ar_tilawah))  ||
        pda_contains_bytes(b, len, k_ar_audhu,    sizeof(k_ar_audhu))    ||
        pda_contains_bytes(b, len, k_ar_fatiha1,  sizeof(k_ar_fatiha1))  ||
        pda_contains_bytes(b, len, k_ar_fatiha2,  sizeof(k_ar_fatiha2))  ||
        pda_contains_bytes(b, len, k_ar_fatiha3,  sizeof(k_ar_fatiha3))  ||
        pda_contains_bytes(b, len, k_ar_fatiha4,  sizeof(k_ar_fatiha4))  ||
        pda_contains_bytes(b, len, k_ar_fatiha5,  sizeof(k_ar_fatiha5))  ||
        pda_contains_bytes(b, len, k_ar_ikhlas1,  sizeof(k_ar_ikhlas1))  ||
        pda_contains_bytes(b, len, k_ar_ikhlas1b, sizeof(k_ar_ikhlas1b)) ||
        pda_contains_bytes(b, len, k_ar_ikhlas2,  sizeof(k_ar_ikhlas2))  ||
        pda_contains_bytes(b, len, k_ar_muaw1,    sizeof(k_ar_muaw1))    ||
        pda_contains_bytes(b, len, k_ar_muaw1b,   sizeof(k_ar_muaw1b))   ||
        pda_contains_bytes(b, len, k_ar_kursi,    sizeof(k_ar_kursi))    ||
        pda_contains_bytes(b, len, k_ar_baqarah,  sizeof(k_ar_baqarah))  ||
        pda_contains_bytes(b, len, k_ar_sadaqa,   sizeof(k_ar_sadaqa))) {
        return true;
    }

    /* 3. Case-insensitive English / transliterated Sacred Quran markers */
    static const char *const k_en_markers[] = {
        "quran", "qur'an", "surah", "ayah", "tajweed", "bismillah",
        "mushaf", "al-fatiha", "al-ikhlas", "al-baqarah", "ayat al-kursi"
    };
    for (size_t i = 0u; i < sizeof(k_en_markers) / sizeof(k_en_markers[0]); ++i) {
        if (pda_contains_ascii_icase(utf8, len, k_en_markers[i])) return true;
    }

    return false;
}
