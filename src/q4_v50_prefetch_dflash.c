/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026-2027 Harmony Contributors
 *
 * src/q4_v50_prefetch_dflash.c - Harmony v5.0 Core Performance & Speculative Guards
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "q4_v50_prefetch_dflash.h"

#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

static void v50_set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0u || !fmt) return;
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static uint32_t v50_crc32(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; ++i) {
        crc ^= (uint32_t)p[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = (uint32_t)-(int32_t)(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

/* =========================================================================
 * 1. Runtime Kill-Switch & Sacred Quran Hard b=0 Isolation
 * ========================================================================= */

q4_v50_prefetch_mode_t q4_v50_parse_prefetch_mode(const char *env_val) {
    if (!env_val || env_val[0] == '\0') return Q4_V50_PREFETCH_B0;
    if (strcasecmp(env_val, "off") == 0 || strcmp(env_val, "0") == 0 ||
        strcasecmp(env_val, "false") == 0 || strcasecmp(env_val, "none") == 0) {
        return Q4_V50_PREFETCH_OFF;
    }
    if (strcasecmp(env_val, "b_bias") == 0 || strcasecmp(env_val, "bbias") == 0 ||
        strcasecmp(env_val, "bias") == 0) {
        return Q4_V50_PREFETCH_B_BIAS;
    }
    if (strcasecmp(env_val, "b0") == 0 || strcasecmp(env_val, "b=0") == 0 ||
        strcasecmp(env_val, "on") == 0 || strcmp(env_val, "1") == 0 ||
        strcasecmp(env_val, "auto") == 0) {
        return Q4_V50_PREFETCH_B0;
    }
    return Q4_V50_PREFETCH_B0;
}

const char *q4_v50_prefetch_mode_name(q4_v50_prefetch_mode_t mode) {
    switch (mode) {
        case Q4_V50_PREFETCH_OFF:    return "off";
        case Q4_V50_PREFETCH_B_BIAS: return "b_bias";
        case Q4_V50_PREFETCH_B0:
        default:                     return "b0";
    }
}

q4_v50_prefetch_mode_t q4_v50_effective_prefetch_mode(q4_v50_prefetch_mode_t requested,
                                                      bool strict_quran_mode) {
    if (requested == Q4_V50_PREFETCH_OFF) return Q4_V50_PREFETCH_OFF;
    if (strict_quran_mode) return Q4_V50_PREFETCH_B0; /* 100% Sacred Quran b=0 hard lock! */
    return (requested == Q4_V50_PREFETCH_B_BIAS) ? Q4_V50_PREFETCH_B_BIAS : Q4_V50_PREFETCH_B0;
}

float q4_v50_effective_router_bias(float requested_bias,
                                   q4_v50_prefetch_mode_t mode,
                                   bool strict_quran_mode) {
    if (strict_quran_mode || mode != Q4_V50_PREFETCH_B_BIAS) return 0.0f;
    if (!isfinite(requested_bias) || requested_bias <= 0.0f) return 0.0f;
    return requested_bias;
}

/* =========================================================================
 * 2. B > 1 Survival-Weighted W_l x_early Prefetch Ranking (k <= 4..6/L)
 * ========================================================================= */

void q4_v50_build_survival_weights(uint32_t batch_k,
                                   float accept_alpha,
                                   float *out_p_survive) {
    if (!out_p_survive || batch_k == 0u) return;
    float a = isfinite(accept_alpha) ? accept_alpha : 0.65f;
    if (a < 0.05f) a = 0.05f;
    if (a > 0.99f) a = 0.99f;
    float p = 1.0f;
    for (uint32_t t = 0u; t < batch_k; ++t) {
        out_p_survive[t] = p;
        p *= a;
    }
}

uint32_t q4_v50_rank_b_gt_1_lookahead(const float *early_logits_kxe,
                                      uint32_t batch_k,
                                      uint32_t n_experts,
                                      uint32_t top_k,
                                      const float *p_survive_opt,
                                      const uint8_t *resident_mask256_opt,
                                      uint32_t max_cold_cap,
                                      uint16_t *out_eids,
                                      float *out_scores_opt) {
    if (!early_logits_kxe || !out_eids || batch_k == 0u ||
        n_experts == 0u || n_experts > Q4_NUM_EXPERTS) {
        return 0u;
    }
    if (batch_k > Q4_V50_PREFETCH_MAX_VERIFY_K) batch_k = Q4_V50_PREFETCH_MAX_VERIFY_K;
    if (top_k == 0u) top_k = Q4_TOP_K_EXPERTS;
    if (top_k > 16u) top_k = 16u;
    if (top_k > n_experts) top_k = n_experts;

    uint32_t cap = (max_cold_cap == 0u) ? Q4_V50_PREFETCH_CAP_DEFAULT : max_cold_cap;
    if (cap > Q4_V50_PREFETCH_CAP_MAX) cap = Q4_V50_PREFETCH_CAP_MAX;

    float ps_def[Q4_V50_PREFETCH_MAX_VERIFY_K];
    const float *ps = p_survive_opt;
    if (!ps) {
        q4_v50_build_survival_weights(batch_k, 0.65f, ps_def);
        ps = ps_def;
    }

    float scores[Q4_NUM_EXPERTS];
    memset(scores, 0, sizeof(scores));

    for (uint32_t t = 0u; t < batch_k; ++t) {
        const float wt = (isfinite(ps[t]) && ps[t] > 0.0f) ? ps[t] : 0.0f;
        if (wt <= 0.0f) continue;

        const float *rl = early_logits_kxe + (size_t)t * (size_t)n_experts;
        float topv[16];
        for (uint32_t k = 0u; k < top_k; ++k) topv[k] = -1e30f;
        for (uint32_t e = 0u; e < n_experts; ++e) {
            const float v = isfinite(rl[e]) ? rl[e] : -1e30f;
            if (v > topv[top_k - 1u]) {
                uint32_t pos = top_k - 1u;
                while (pos > 0u && v > topv[pos - 1u]) {
                    topv[pos] = topv[pos - 1u];
                    pos--;
                }
                topv[pos] = v;
            }
        }
        const float th = topv[top_k - 1u];
        for (uint32_t e = 0u; e < n_experts; ++e) {
            if (resident_mask256_opt && resident_mask256_opt[e] != 0u) continue;
            const float v = isfinite(rl[e]) ? rl[e] : -1e30f;
            const float margin = v - th;
            float tie = margin * 0.01f;
            if (tie > 0.05f) tie = 0.05f;
            if (tie < -0.05f) tie = -0.05f;
            if (v >= th) {
                scores[e] += wt * (1.0f + tie);
            } else if (margin > -1.5f) {
                /* Near-boundary candidate contributes strictly < 0.05 * wt (never outranks top-k hit) */
                scores[e] += wt * (0.05f * (1.0f + margin / 1.5f));
            }
        }
    }

    uint16_t best_e[Q4_V50_PREFETCH_CAP_MAX];
    float    best_s[Q4_V50_PREFETCH_CAP_MAX];
    uint32_t n_out = 0u;

    for (uint32_t e = 0u; e < n_experts; ++e) {
        if (resident_mask256_opt && resident_mask256_opt[e] != 0u) continue;
        const float sc = scores[e];
        if (sc <= 0.0f) continue;
        if (n_out < cap) {
            uint32_t pos = n_out++;
            while (pos > 0u && sc > best_s[pos - 1u]) {
                best_s[pos] = best_s[pos - 1u];
                best_e[pos] = best_e[pos - 1u];
                pos--;
            }
            best_s[pos] = sc;
            best_e[pos] = (uint16_t)e;
        } else if (sc > best_s[cap - 1u]) {
            uint32_t pos = cap - 1u;
            while (pos > 0u && sc > best_s[pos - 1u]) {
                best_s[pos] = best_s[pos - 1u];
                best_e[pos] = best_e[pos - 1u];
                pos--;
            }
            best_s[pos] = sc;
            best_e[pos] = (uint16_t)e;
        }
    }

    for (uint32_t i = 0u; i < n_out; ++i) {
        out_eids[i] = best_e[i];
        if (out_scores_opt) out_scores_opt[i] = best_s[i];
    }
    return n_out;
}

/* =========================================================================
 * 3. Mobiinfer #496 DECODE_SPLIT_OVERLAP Planner (W/E <= 65%)
 * ========================================================================= */

void q4_v50_plan_decode_split_overlap(uint32_t n_unique_experts,
                                      uint32_t n_miss_experts,
                                      float max_overlap_ratio,
                                      q4_v50_split_overlap_plan_t *out_plan) {
    if (!out_plan) return;
    memset(out_plan, 0, sizeof(*out_plan));
    if (n_miss_experts > n_unique_experts) n_miss_experts = n_unique_experts;

    out_plan->n_unique = n_unique_experts;
    out_plan->n_misses = n_miss_experts;
    out_plan->n_hits   = n_unique_experts - n_miss_experts;
    out_plan->miss_ratio = (n_unique_experts > 0u)
                         ? ((float)n_miss_experts / (float)n_unique_experts) : 0.0f;

    float cap = (isfinite(max_overlap_ratio) && max_overlap_ratio > 0.0f && max_overlap_ratio <= 1.0f)
              ? max_overlap_ratio : Q4_V50_SPLIT_OVERLAP_MAX_RATIO;

    if (n_miss_experts == 0u) {
        out_plan->mode = Q4_V50_SPLIT_ALL_HIT;
    } else if (out_plan->n_hits > 0u && out_plan->miss_ratio <= cap + 1e-6f) {
        out_plan->mode = Q4_V50_SPLIT_HIT_FIRST_OVERLAP;
    } else {
        out_plan->mode = Q4_V50_SPLIT_MISS_KICK_FIRST;
    }
}

/* =========================================================================
 * 4. llama.cpp #35306 Decayed-CRF Tier-2 Cache Eviction + Edge0 #238 Guard
 * ========================================================================= */

double q4_v50_crf_decay_only(double prev_score,
                             uint64_t prev_step,
                             uint64_t now_step,
                             double half_life_steps) {
    if (!isfinite(prev_score) || prev_score <= 0.0) return 0.0;
    if (now_step <= prev_step) return prev_score;
    const double hl = (isfinite(half_life_steps) && half_life_steps > 1.0)
                    ? half_life_steps : Q4_V50_CRF_DEFAULT_HALF_LIFE;
    const double dt = (double)(now_step - prev_step);
    if (dt >= hl * 64.0) return 0.0;
    return prev_score * exp2(-dt / hl);
}

double q4_v50_crf_touch(double prev_score,
                        uint64_t prev_step,
                        uint64_t now_step,
                        double half_life_steps) {
    return q4_v50_crf_decay_only(prev_score, prev_step, now_step, half_life_steps) + 1.0;
}

uint32_t q4_v50_crf_select_victim(const q4_v50_t2_slot_meta_t *slots,
                                  uint32_t n_slots,
                                  uint64_t now_step,
                                  double half_life_steps,
                                  bool is_prefetch) {
    if (!slots || n_slots == 0u) return UINT32_MAX;
    uint32_t best = UINT32_MAX;
    double   best_sc = 0.0;
    uint64_t best_ts = UINT64_MAX;

    for (uint32_t i = 0u; i < n_slots; ++i) {
        const q4_v50_t2_slot_meta_t *s = &slots[i];
        if (!s->occupied) continue;
        if (s->held_pins > 0u || s->is_pinned || s->in_flight) continue; /* Edge0 #238 held-slot guard */
        if (is_prefetch && s->is_protected) continue;                    /* Mobiinfer #582 guard */

        const double sc = q4_v50_crf_decay_only(s->crf_score, s->last_step, now_step, half_life_steps);
        if (best == UINT32_MAX || sc < best_sc || (sc == best_sc && s->last_step < best_ts)) {
            best    = i;
            best_sc = sc;
            best_ts = s->last_step;
        }
    }
    return best;
}

/* =========================================================================
 * 5. Track 5.0-1C DFlash-2 Hardening Guards
 * ========================================================================= */

int q4_v50_validate_dflash2_contract(const q4_dflash2_header_t *hdr,
                                     uint32_t model_n_layers,
                                     const uint32_t *captured_tap_ids_opt,
                                     uint32_t n_captured_opt,
                                     bool allow_legacy_block_output,
                                     char *err_buf,
                                     size_t err_cap) {
    if (!hdr) {
        v50_set_err(err_buf, err_cap, "null DFlash-2 header");
        return -1;
    }
    if (hdr->magic != Q4_MAGIC_DFLASH2 || hdr->header_bytes != sizeof(*hdr)) {
        v50_set_err(err_buf, err_cap, "invalid DFlash-2 header magic/size");
        return -1;
    }
    /* RadixArk Disc #15: hc_mix (Q4_DF_TAP_BLOCK_INPUT) is mandatory; wrong tap drops MAL 4.8->2.8! */
    if (!allow_legacy_block_output && hdr->tap_style != Q4_DF_TAP_BLOCK_INPUT) {
        v50_set_err(err_buf, err_cap,
                    "DFlash-2 tap_style=%u refused: requires Q4_DF_TAP_BLOCK_INPUT (hc_mix)",
                    (unsigned)hdr->tap_style);
        return -2;
    }
    /* dflash#156: Explicit strictly ascending in-bounds target_layer_ids */
    if (q4_dflash2_validate_tap_layers(hdr, model_n_layers) != 0) {
        v50_set_err(err_buf, err_cap,
                    "DFlash-2 target_layer_ids invalid/unsorted/out-of-bounds for n_layers=%u",
                    (unsigned)model_n_layers);
        return -3;
    }
    if (captured_tap_ids_opt != NULL && n_captured_opt > 0u) {
        if (q4_dflash2_tap_layers_match(hdr->target_layer_ids, hdr->n_target_layers,
                                        captured_tap_ids_opt, n_captured_opt) != 0) {
            v50_set_err(err_buf, err_cap,
                        "DFlash-2 trained target_layer_ids do not match captured trunk tap IDs 1:1");
            return -4;
        }
    }
    /* dflash#160: Never allow W4A16 activations (6.25% accuracy collapse); require Q8/BF16+ */
    if ((hdr->flags & Q4_DF_FLAG_UNSAFE_W4A16_ACT) != 0u) {
        v50_set_err(err_buf, err_cap,
                    "DFlash-2 W4A16 activation flag refused (dflash#160 requires Q8/BF16 acts)");
        return -5;
    }
    /* colibri#3706: Enforce >= 2K sliding window & ring capacity */
    if (hdr->sliding_window < Q4_DF_SLIDING_WINDOW || hdr->ring_capacity < hdr->sliding_window) {
        v50_set_err(err_buf, err_cap,
                    "DFlash-2 sliding_window=%u / ring_capacity=%u below 2K guard",
                    (unsigned)hdr->sliding_window, (unsigned)hdr->ring_capacity);
        return -6;
    }
    return 0;
}

uint32_t q4_v50_df2_decoupled_verify_width(uint32_t draft_b,
                                           uint32_t requested_n_max,
                                           uint32_t n_experts) {
    uint32_t max_draft = (draft_b > 1u) ? (draft_b - 1u) : 1u;
    if (n_experts < Q4_V50_DF2_MOE_EXPERT_THRESHOLD) {
        uint32_t n = (requested_n_max > 0u) ? requested_n_max : max_draft;
        return (n > max_draft) ? max_draft : n;
    }
    /* dflash#184/#186: On 256-expert MoE, decouple verify width n_max into [3..5] (default 4). */
    uint32_t n = (requested_n_max == 0u) ? Q4_V50_DF2_NMAX_DEFAULT : requested_n_max;
    if (n < Q4_V50_DF2_NMAX_MIN) n = Q4_V50_DF2_NMAX_MIN;
    if (n > Q4_V50_DF2_NMAX_MAX) n = Q4_V50_DF2_NMAX_MAX;
    if (n > max_draft) n = max_draft;
    return n;
}

uint32_t q4_v50_parse_df2_verify_nmax(const char *env_val) {
    if (!env_val || env_val[0] < '0' || env_val[0] > '9') return Q4_V50_DF2_NMAX_DEFAULT;
    errno = 0;
    char *endp = NULL;
    unsigned long v = strtoul(env_val, &endp, 10);
    if (errno != 0 || !endp || endp == env_val || *endp != '\0') return Q4_V50_DF2_NMAX_DEFAULT;
    if (v < (unsigned long)Q4_V50_DF2_NMAX_MIN) return Q4_V50_DF2_NMAX_MIN;
    if (v > (unsigned long)Q4_V50_DF2_NMAX_MAX) return Q4_V50_DF2_NMAX_MAX;
    return (uint32_t)v;
}

int q4_v50_inp_out_ids_build(uint32_t total_batch_rows,
                             uint32_t first_out_row,
                             uint32_t n_out_rows,
                             size_t bytes_per_row,
                             q4_v50_inp_out_plan_t *out_plan) {
    if (!out_plan || total_batch_rows == 0u || n_out_rows == 0u ||
        n_out_rows > Q4_DF_MAX_BLOCK_SIZE || bytes_per_row == 0u) {
        return -1;
    }
    if (first_out_row > total_batch_rows || n_out_rows > total_batch_rows - first_out_row) {
        return -1;
    }
    if ((size_t)total_batch_rows > SIZE_MAX / bytes_per_row ||
        (size_t)n_out_rows > SIZE_MAX / bytes_per_row) {
        return -1;
    }
    memset(out_plan, 0, sizeof(*out_plan));
    out_plan->total_batch_rows = total_batch_rows;
    out_plan->n_out_rows       = n_out_rows;
    for (uint32_t i = 0u; i < n_out_rows; ++i) {
        out_plan->out_row_ids[i] = first_out_row + i;
    }
    out_plan->full_buf_bytes    = (size_t)total_batch_rows * bytes_per_row;
    out_plan->compact_buf_bytes = (size_t)n_out_rows * bytes_per_row;
    out_plan->bytes_saved_pct   = (out_plan->full_buf_bytes > 0u)
        ? (100.0f * (float)(out_plan->full_buf_bytes - out_plan->compact_buf_bytes) /
           (float)out_plan->full_buf_bytes)
        : 0.0f;
    return 0;
}

uint32_t q4_v50_copy_draft_propose(const int32_t *hist,
                                   uint32_t hist_len,
                                   uint32_t min_match,
                                   uint32_t max_draft,
                                   int32_t *out_tokens,
                                   uint32_t *out_match_pos_opt,
                                   uint32_t *out_match_len_opt) {
    if (out_match_pos_opt) *out_match_pos_opt = 0u;
    if (out_match_len_opt) *out_match_len_opt = 0u;
    if (!hist || !out_tokens || max_draft == 0u) return 0u;

    if (min_match < Q4_V50_COPY_DRAFT_MIN_MATCH) min_match = Q4_V50_COPY_DRAFT_MIN_MATCH;
    if (max_draft > Q4_V50_COPY_DRAFT_MAX_TOKENS) max_draft = Q4_V50_COPY_DRAFT_MAX_TOKENS;
    if (hist_len <= min_match) return 0u;

    const uint32_t scan_lo = (hist_len > Q4_V50_COPY_DRAFT_SCAN_WINDOW)
                           ? (hist_len - Q4_V50_COPY_DRAFT_SCAN_WINDOW) : 0u;
    const int32_t last_tok = hist[hist_len - 1u];

    uint32_t best_len = 0u;
    uint32_t best_end = 0u;

    /* Scan backwards from most recent prior position to favor fresh matches on ties */
    for (uint32_t cand_end = hist_len - 1u; cand_end > scan_lo + min_match - 1u; --cand_end) {
        const uint32_t p = cand_end - 1u; /* Index matching hist[hist_len - 1] */
        if (hist[p] != last_tok) continue;
        /* Need at least 1 continuation token after p (which is guaranteed since p <= hist_len - 2) */
        uint32_t m = 1u;
        const uint32_t max_m = (p + 1u < 32u) ? (p + 1u) : 32u;
        while (m < max_m && hist[p - m] == hist[hist_len - 1u - m]) {
            m++;
        }
        if (m >= min_match && m > best_len) {
            best_len = m;
            best_end = p;
            if (best_len >= 16u) break; /* Sufficiently strong exact suffix match */
        }
    }

    if (best_len < min_match) return 0u;

    const uint32_t copy_start = best_end + 1u;
    uint32_t avail = hist_len - copy_start;
    if (avail > max_draft) avail = max_draft;
    for (uint32_t i = 0u; i < avail; ++i) {
        out_tokens[i] = hist[copy_start + i];
    }
    if (out_match_pos_opt) *out_match_pos_opt = copy_start - best_len;
    if (out_match_len_opt) *out_match_len_opt = best_len;
    return avail;
}

static inline bool v50_u64_fits_size(uint64_t v) {
#if SIZE_MAX < UINT64_MAX
    return v <= (uint64_t)SIZE_MAX;
#else
    (void)v;
    return true;
#endif
}

static bool v50_df2_ring_elems_checked(uint32_t n_layers,
                                       uint32_t ring_cap,
                                       uint32_t n_heads_kv,
                                       uint32_t head_dim,
                                       uint64_t *out_elems) {
    uint64_t acc = (uint64_t)n_layers;
    const uint64_t factors[4] = {
        2ULL,
        (uint64_t)ring_cap,
        (uint64_t)n_heads_kv,
        (uint64_t)head_dim
    };
    for (size_t i = 0u; i < 4u; ++i) {
        if (factors[i] == 0ULL || acc > UINT64_MAX / factors[i]) return false;
        acc *= factors[i];
    }
    *out_elems = acc;
    return true;
}

int q4_v50_df2_ring_snap_encode(const q4_v50_df2_ring_snap_hdr_t *meta_in,
                                const uint16_t *ring_f16_payload,
                                uint8_t *out_buf,
                                size_t out_cap,
                                size_t *out_written) {
    if (out_written) *out_written = 0u;
    if (!meta_in || !ring_f16_payload || !out_buf) return -1;
    if (meta_in->n_layers == 0u || meta_in->ring_capacity == 0u ||
        meta_in->sliding_window < Q4_DF_SLIDING_WINDOW ||
        meta_in->ring_capacity < meta_in->sliding_window ||
        meta_in->n_heads_kv == 0u || meta_in->head_dim == 0u) {
        return -1;
    }
    uint64_t elems = 0ULL;
    if (!v50_df2_ring_elems_checked(meta_in->n_layers, meta_in->ring_capacity,
                                    meta_in->n_heads_kv, meta_in->head_dim, &elems)) {
        return -1;
    }
    if (elems > (uint64_t)(UINT32_MAX / 2u)) return -1;
    const uint32_t pbytes = (uint32_t)(elems * 2ULL);
    if (!v50_u64_fits_size((uint64_t)sizeof(q4_v50_df2_ring_snap_hdr_t) + (uint64_t)pbytes)) return -1;
    const size_t total = sizeof(q4_v50_df2_ring_snap_hdr_t) + (size_t)pbytes;
    if (out_cap < total) return -1;

    q4_v50_df2_ring_snap_hdr_t h = *meta_in;
    h.magic         = Q4_V50_DF2_RING_SNAP_MAGIC;
    h.version       = Q4_V50_DF2_RING_SNAP_VERSION;
    h.payload_bytes = pbytes;
    h.payload_crc32 = v50_crc32(ring_f16_payload, pbytes);
    h.header_crc32  = 0u;
    memset(h.reserved, 0, sizeof(h.reserved));
    h.header_crc32  = v50_crc32(&h, sizeof(h));

    memcpy(out_buf, &h, sizeof(h));
    memcpy(out_buf + sizeof(h), ring_f16_payload, pbytes);
    if (out_written) *out_written = total;
    return 0;
}

int q4_v50_df2_ring_snap_decode(const uint8_t *buf,
                                size_t buf_len,
                                q4_v50_df2_ring_snap_hdr_t *out_meta,
                                uint16_t *out_ring_f16,
                                size_t out_ring_cap_elems) {
    if (!buf || buf_len < sizeof(q4_v50_df2_ring_snap_hdr_t) || !out_meta || !out_ring_f16) {
        return -1;
    }
    q4_v50_df2_ring_snap_hdr_t h;
    memcpy(&h, buf, sizeof(h));
    if (h.magic != Q4_V50_DF2_RING_SNAP_MAGIC || h.version != Q4_V50_DF2_RING_SNAP_VERSION) {
        return -1;
    }
    const uint32_t saved_hcrc = h.header_crc32;
    h.header_crc32 = 0u;
    if (v50_crc32(&h, sizeof(h)) != saved_hcrc) return -2;
    h.header_crc32 = saved_hcrc;

    if (h.sliding_window < Q4_DF_SLIDING_WINDOW || h.ring_capacity < h.sliding_window ||
        h.n_layers == 0u || h.n_heads_kv == 0u || h.head_dim == 0u) {
        return -3;
    }
    uint64_t expected_elems = 0ULL;
    if (!v50_df2_ring_elems_checked(h.n_layers, h.ring_capacity,
                                    h.n_heads_kv, h.head_dim, &expected_elems) ||
        expected_elems > (uint64_t)out_ring_cap_elems ||
        expected_elems > (uint64_t)(UINT32_MAX / 2u) ||
        expected_elems * 2ULL != (uint64_t)h.payload_bytes ||
        !v50_u64_fits_size((uint64_t)sizeof(h) + (uint64_t)h.payload_bytes) ||
        buf_len != sizeof(h) + (size_t)h.payload_bytes) {
        return -4;
    }
    const uint8_t *payload = buf + sizeof(h);
    if (v50_crc32(payload, h.payload_bytes) != h.payload_crc32) return -5;

    memcpy(out_ring_f16, payload, h.payload_bytes);
    *out_meta = h;
    return 0;
}

int q4_v50_gdn_verify_lossless_check(uint64_t hash_before_verify,
                                     uint64_t hash_after_rollback,
                                     bool gdn_q8_compacted,
                                     bool gdn_f16_lossy_active) {
    if (gdn_q8_compacted || gdn_f16_lossy_active) return -1;
    if (hash_before_verify != hash_after_rollback) return -2;
    return 0;
}
