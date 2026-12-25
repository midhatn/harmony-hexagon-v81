/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * src/q4_flashadapter_kv.c - Harmony V8 Live FlashAdapter-KV
 *   (Task 5H zero_param_preMoE +0 B extra weights)
 *   + #217 TurboQuant FWHT-64 TQ-4b QSA Indexer & 8-Token 4 KiB TQ-K4V3 UFS Pages
 *   + Hit-Priority LRU Page Cache & Async O_DIRECT Prefetch + Exact d=0 Verification
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif

#include "q4_flashadapter_kv.h"

#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__linux__) || defined(__ANDROID__)
#include <sys/mman.h>
#include <sys/syscall.h>
#if defined(__has_include)
#if __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#define Q4_FA_HAS_IO_URING_HDR 1
#endif
#endif
#endif

#ifndef Q4_FA_HAS_IO_URING_HDR
#define Q4_FA_HAS_IO_URING_HDR 0
#endif

#ifndef O_DIRECT
#define O_DIRECT 0
#endif
#ifndef O_NOFOLLOW
#define O_NOFOLLOW 0
#endif
#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

#define Q4_FA_INVALID_U32  0xFFFFFFFFu
#define Q4_FA_EMPTY_KEY    0xFFFFFFFFFFFFFFFFULL
#define Q4_FA_MAX_WORKERS  8u
#define Q4_FA_JOB_Q_CAP    1024u /* Power of two */
#define Q4_FA_JOB_Q_MASK   (Q4_FA_JOB_Q_CAP - 1u)

/* =========================================================================
 * 1. Overflow-Safe Arithmetic & IEEE 802.3 CRC32
 * ========================================================================= */

static inline bool fa_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0ULL && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

static inline bool fa_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return false;
    *out = a + b;
    return true;
}

static inline bool fa_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

static inline uint64_t fa_make_key(uint32_t layer_slot, uint32_t page_id) {
    return (((uint64_t)layer_slot) << 32u) | (uint64_t)page_id;
}

static inline uint32_t fa_hash_u64(uint64_t x) {
    x ^= x >> 33u;
    x *= 0xFF51AFD7ED558CCDULL;
    x ^= x >> 33u;
    x *= 0xC4CEB9FE1A85EC53ULL;
    x ^= x >> 33u;
    return (uint32_t)x;
}

static inline uint32_t fa_next_pow2(uint32_t v) {
    if (v <= 1u) return 1u;
    if (v > (1u << 30u)) return 0u;
    uint32_t p = 1u;
    while (p < v) p <<= 1u;
    return p;
}

static inline bool fa_f32_nonfinite(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    return ((u & 0x7F800000u) == 0x7F800000u);
}

static inline bool fa_buf_has_nonfinite(const float *x, uint32_t n) {
    for (uint32_t i = 0u; i < n; ++i) {
        if (fa_f32_nonfinite(x[i])) return true;
    }
    return false;
}

uint32_t q4_fa_crc32(const void *data, size_t len) {
    if (!data && len > 0u) return 0u;
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; ++i) {
        crc ^= (uint32_t)p[i];
        for (uint32_t b = 0u; b < 8u; ++b) {
            uint32_t mask = (uint32_t)-(int32_t)(crc & 1u);
            crc = (crc >> 1u) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

static void *fa_alloc_aligned(size_t align, size_t bytes) {
    if (bytes == 0u) return NULL;
    if (align < sizeof(void *)) align = sizeof(void *);
    if ((align & (align - 1u)) != 0u) return NULL;
    if (bytes > SIZE_MAX - align) return NULL;
    size_t padded = (bytes + align - 1u) & ~(align - 1u);
    void *ptr = NULL;
    if (posix_memalign(&ptr, align, padded) != 0 || !ptr) return NULL;
    memset(ptr, 0, padded);
    return ptr;
}

/* =========================================================================
 * 2. Exact Overflow-Safe 128K Budget Planner
 * ========================================================================= */

int q4_fa_plan_budget(uint32_t n_qsa_layers,
                      uint32_t context_len_toks,
                      uint32_t topk_tokens,
                      uint32_t overfetch_pct,
                      uint32_t active_ring_layers,
                      uint32_t sidecar_toks_per_layer,
                      q4_fa_budget_plan_t *out_plan) {
    if (!out_plan) return Q4_FA_ERR_INVALID_ARG;
    memset(out_plan, 0, sizeof(*out_plan));

    if (n_qsa_layers == 0u || n_qsa_layers > Q4_FA_MAX_QSA_LAYERS ||
        context_len_toks == 0u || context_len_toks > Q4_FA_MAX_CTX_TOKENS ||
        topk_tokens == 0u || (topk_tokens % Q4_FA_TOKENS_PER_PAGE) != 0u ||
        topk_tokens > Q4_FA_QSA_TOPK_TOKENS ||
        overfetch_pct > Q4_FA_OVERFETCH_MAX_PCT ||
        active_ring_layers == 0u || active_ring_layers > n_qsa_layers) {
        return Q4_FA_ERR_INVALID_ARG;
    }

    const uint32_t topk_pages = topk_tokens / Q4_FA_TOKENS_PER_PAGE;
    const uint64_t pref_pages_u64 = (uint64_t)topk_pages +
        (((uint64_t)topk_pages * (uint64_t)overfetch_pct) / 100ULL);
    if (pref_pages_u64 == 0ULL || pref_pages_u64 > Q4_FA_MAX_PREFETCH_PAGES) {
        return Q4_FA_ERR_OVERFLOW;
    }
    const uint32_t pref_pages = (uint32_t)pref_pages_u64;

    const uint64_t n_idx_blks = ((uint64_t)context_len_toks + (uint64_t)Q4_FA_IDX_R_BLOCK - 1ULL)
                              / (uint64_t)Q4_FA_IDX_R_BLOCK;
    const uint64_t n_ufs_pages = ((uint64_t)context_len_toks + (uint64_t)Q4_FA_TOKENS_PER_PAGE - 1ULL)
                               / (uint64_t)Q4_FA_TOKENS_PER_PAGE;
    const uint64_t eff_side_toks = (sidecar_toks_per_layer <= context_len_toks)
                                 ? (uint64_t)sidecar_toks_per_layer
                                 : (uint64_t)context_len_toks;

    uint64_t tq4b_idx_b = 0ULL;
    uint64_t sidecar_b  = 0ULL;
    uint64_t ring_b     = 0ULL;
    uint64_t meta_b     = 0ULL;
    uint64_t total_res  = 0ULL;
    uint64_t total_meta = 0ULL;
    uint64_t ufs_b      = 0ULL;
    uint64_t bf16_kv_b  = 0ULL;
    uint64_t bf16_idx_b = 0ULL;
    uint64_t bf16_tot_b = 0ULL;
    uint64_t inram_kv_b = 0ULL;
    uint64_t inram_tot  = 0ULL;
    uint64_t tmp0 = 0ULL, tmp1 = 0ULL;

    /* Resident TQ-4b Indexer: n_qsa_layers * n_idx_blks * 68 B */
    if (!fa_mul_u64((uint64_t)n_qsa_layers, n_idx_blks, &tmp0) ||
        !fa_mul_u64(tmp0, (uint64_t)Q4_TQ_IDX_TQ4B_BLK_BYTES, &tq4b_idx_b)) {
        return Q4_FA_ERR_OVERFLOW;
    }

    /* Resident Allotrope FP16 sink+recent sidecar: n_qsa_layers * eff_side_toks * 2048 B */
    if (!fa_mul_u64((uint64_t)n_qsa_layers, eff_side_toks, &tmp0) ||
        !fa_mul_u64(tmp0, (uint64_t)Q4_TQ_BASELINE_BF16_TOK_BYTES, &sidecar_b)) {
        return Q4_FA_ERR_OVERFLOW;
    }

    /* Active Async Prefetch Ring: active_ring_layers * pref_pages * 4096 B */
    if (!fa_mul_u64((uint64_t)active_ring_layers, (uint64_t)pref_pages, &tmp0) ||
        !fa_mul_u64(tmp0, (uint64_t)Q4_FA_PAGE_BYTES, &ring_b)) {
        return Q4_FA_ERR_OVERFLOW;
    }

    /* Bounded Cache Directory Metadata (~64 B per cache slot + 8 B per disk page offset entry) */
    if (!fa_mul_u64((uint64_t)n_qsa_layers, n_ufs_pages, &tmp0) ||
        !fa_mul_u64(tmp0, 8ULL, &tmp1) ||
        !fa_mul_u64((uint64_t)active_ring_layers * (uint64_t)pref_pages, 64ULL, &meta_b) ||
        !fa_add_u64(meta_b, tmp1, &meta_b)) {
        return Q4_FA_ERR_OVERFLOW;
    }

    if (!fa_add_u64(tq4b_idx_b, sidecar_b, &tmp0) ||
        !fa_add_u64(tmp0, ring_b, &total_res) ||
        !fa_add_u64(total_res, meta_b, &total_meta)) {
        return Q4_FA_ERR_OVERFLOW;
    }

    /* On-disk 4 KiB UFS footprint */
    if (!fa_mul_u64((uint64_t)n_qsa_layers, n_ufs_pages, &tmp0) ||
        !fa_mul_u64(tmp0, (uint64_t)Q4_FA_PAGE_BYTES, &ufs_b)) {
        return Q4_FA_ERR_OVERFLOW;
    }

    /* Baselines: BF16 KV + BF16 Indexer, and In-RAM TQ-K4V3 + TQ-4b Indexer */
    if (!fa_mul_u64((uint64_t)n_qsa_layers, (uint64_t)context_len_toks, &tmp0) ||
        !fa_mul_u64(tmp0, (uint64_t)Q4_TQ_BASELINE_BF16_TOK_BYTES, &bf16_kv_b) ||
        !fa_mul_u64((uint64_t)n_qsa_layers, n_idx_blks, &tmp1) ||
        !fa_mul_u64(tmp1, (uint64_t)Q4_TQ_IDX_BF16_BLK_BYTES, &bf16_idx_b) ||
        !fa_add_u64(bf16_kv_b, bf16_idx_b, &bf16_tot_b) ||
        !fa_mul_u64(tmp0, (uint64_t)Q4_FA_TQ_K4V3_TOK_BYTES, &inram_kv_b) ||
        !fa_add_u64(inram_kv_b, tq4b_idx_b, &inram_tot)) {
        return Q4_FA_ERR_OVERFLOW;
    }

    const double inv_mib = 1.0 / (1024.0 * 1024.0);
    out_plan->n_qsa_layers               = n_qsa_layers;
    out_plan->context_len_toks           = context_len_toks;
    out_plan->topk_pages                 = topk_pages;
    out_plan->overfetch_pct              = overfetch_pct;
    out_plan->prefetch_pages_per_layer   = pref_pages;
    out_plan->active_ring_layers         = active_ring_layers;
    out_plan->sidecar_toks_per_layer     = (uint32_t)eff_side_toks;
    out_plan->tq4b_indexer_bytes         = tq4b_idx_b;
    out_plan->allotrope_sidecar_bytes    = sidecar_b;
    out_plan->prefetch_ring_bytes        = ring_b;
    out_plan->metadata_bytes             = meta_b;
    out_plan->total_resident_dram_bytes  = total_res;
    out_plan->total_with_meta_bytes      = total_meta;
    out_plan->ufs_spill_footprint_bytes  = ufs_b;
    out_plan->baseline_bf16_total_bytes  = bf16_tot_b;
    out_plan->baseline_inram_tqk4v3_bytes = inram_tot;
    out_plan->tq4b_indexer_mib           = (double)tq4b_idx_b * inv_mib;
    out_plan->allotrope_sidecar_mib      = (double)sidecar_b * inv_mib;
    out_plan->prefetch_ring_mib          = (double)ring_b * inv_mib;
    out_plan->total_resident_dram_mib    = (double)total_res * inv_mib;
    out_plan->total_with_meta_mib        = (double)total_meta * inv_mib;
    out_plan->page_fill_pct              = 100.0 * (double)Q4_FA_PAGE_PAYLOAD_BYTES / (double)Q4_FA_PAGE_BYTES;
    out_plan->compression_vs_bf16        = (total_res > 0ULL) ? ((double)bf16_tot_b / (double)total_res) : 0.0;
    out_plan->compression_vs_inram_tq    = (total_res > 0ULL) ? ((double)inram_tot / (double)total_res) : 0.0;
    out_plan->within_8gb_28mib_cap       = (total_res <= Q4_FA_128K_DRAM_BUDGET_CAP_B);
    return Q4_FA_OK;
}

/* =========================================================================
 * 3. 4 KiB TQ-K4V3 Page Pack / Validate (CRC32 + Torn-Read Sentinel)
 * ========================================================================= */

int q4_fa_pack_page4k_tq_k4v3(uint16_t layer_slot,
                              uint32_t page_id,
                              uint64_t write_seq,
                              const float *k_toks_f32,
                              const float *v_toks_f32,
                              uint16_t valid_tokens,
                              q4_fa_ufs_page_t *out_page) {
    if (!k_toks_f32 || !v_toks_f32 || !out_page) return Q4_FA_ERR_INVALID_ARG;
    if (layer_slot >= Q4_FA_MAX_QSA_LAYERS) return Q4_FA_ERR_INVALID_ARG;
    if (valid_tokens == 0u || valid_tokens > Q4_FA_TOKENS_PER_PAGE) return Q4_FA_ERR_INVALID_ARG;

    memset(out_page, 0, sizeof(*out_page));
    for (uint16_t t = 0u; t < valid_tokens; ++t) {
        const float *kt = k_toks_f32 + (size_t)t * (size_t)(Q4_FA_KV_HEADS * Q4_FA_HEAD_DIM);
        const float *vt = v_toks_f32 + (size_t)t * (size_t)(Q4_FA_KV_HEADS * Q4_FA_HEAD_DIM);
        for (uint32_t kh = 0u; kh < Q4_FA_KV_HEADS; ++kh) {
            int rk = q4_tq_quant_k4_head(kt + (size_t)kh * Q4_FA_HEAD_DIM,
                                         &out_page->tokens[t].k[kh]);
            if (rk != Q4_TQ_OK) {
                memset(out_page, 0, sizeof(*out_page));
                return (rk == Q4_TQ_ERR_NONFINITE) ? Q4_FA_ERR_NONFINITE : Q4_FA_ERR_INVALID_ARG;
            }
            int rv = q4_tq_quant_v3_head(vt + (size_t)kh * Q4_FA_HEAD_DIM,
                                         &out_page->tokens[t].v[kh]);
            if (rv != Q4_TQ_OK) {
                memset(out_page, 0, sizeof(*out_page));
                return (rv == Q4_TQ_ERR_NONFINITE) ? Q4_FA_ERR_NONFINITE : Q4_FA_ERR_INVALID_ARG;
            }
        }
    }

    out_page->hdr.magic         = Q4_FA_PAGE_MAGIC;
    out_page->hdr.version       = Q4_FA_PAGE_VERSION;
    out_page->hdr.layer_slot    = layer_slot;
    out_page->hdr.page_id       = page_id;
    out_page->hdr.valid_tokens  = valid_tokens;
    out_page->hdr.flags         = Q4_FA_PAGE_FLAG_TQ_K4V3;
    out_page->hdr.write_seq     = write_seq;
    out_page->hdr.payload_crc32 = q4_fa_crc32(out_page->tokens, sizeof(out_page->tokens));
    out_page->hdr.header_crc32  = q4_fa_crc32(&out_page->hdr, offsetof(q4_fa_page_hdr_t, header_crc32));
    out_page->tail_write_seq_lo = (uint32_t)(write_seq & 0xFFFFFFFFULL);
    out_page->tail_magic        = Q4_FA_PAGE_TAIL_MAGIC;
    return Q4_FA_OK;
}

int q4_fa_validate_page4k(const q4_fa_ufs_page_t *page,
                          uint16_t expected_layer_slot,
                          uint32_t expected_page_id) {
    if (!page) return Q4_FA_ERR_INVALID_ARG;
    if (page->hdr.magic != Q4_FA_PAGE_MAGIC ||
        page->hdr.version != Q4_FA_PAGE_VERSION ||
        page->tail_magic != Q4_FA_PAGE_TAIL_MAGIC) {
        return Q4_FA_ERR_TORN_PAGE;
    }
    if (page->tail_write_seq_lo != (uint32_t)(page->hdr.write_seq & 0xFFFFFFFFULL)) {
        return Q4_FA_ERR_TORN_PAGE;
    }
    if (page->hdr.layer_slot != expected_layer_slot ||
        page->hdr.page_id != expected_page_id ||
        page->hdr.valid_tokens == 0u ||
        page->hdr.valid_tokens > Q4_FA_TOKENS_PER_PAGE) {
        return Q4_FA_ERR_TORN_PAGE;
    }
    const uint32_t hcrc = q4_fa_crc32(&page->hdr, offsetof(q4_fa_page_hdr_t, header_crc32));
    if (hcrc != page->hdr.header_crc32) {
        return Q4_FA_ERR_TORN_PAGE;
    }
    const uint32_t pcrc = q4_fa_crc32(page->tokens, sizeof(page->tokens));
    if (pcrc != page->hdr.payload_crc32) {
        return Q4_FA_ERR_TORN_PAGE;
    }
    return Q4_FA_OK;
}

/* =========================================================================
 * 4. Zero-Param preMoE Lookahead (+0 B Extra Weights) & TQ-4b Indexer Top-K
 * ========================================================================= */

static void fa_rms_norm_128(float *out, const float *x, const float *w_opt,
                            float eps, bool plus_one) {
    double ssq = 0.0;
    for (uint32_t d = 0u; d < Q4_FA_IDX_DIM; ++d) {
        double v = (double)x[d];
        ssq += v * v;
    }
    const float inv_rms = (float)(1.0 / sqrt(ssq / (double)Q4_FA_IDX_DIM + (double)eps));
    for (uint32_t d = 0u; d < Q4_FA_IDX_DIM; ++d) {
        float w = w_opt ? (plus_one ? (1.0f + w_opt[d]) : w_opt[d]) : 1.0f;
        out[d] = x[d] * inv_rms * w;
    }
}

static void fa_apply_rope_neox_4x128(float q_ix[Q4_FA_IDX_Q_FLOATS],
                                     uint32_t pos,
                                     const int32_t *pos_3d_opt,
                                     uint32_t rotary_dim,
                                     double theta) {
    if (rotary_dim == 0u || rotary_dim > Q4_FA_IDX_DIM || (rotary_dim & 1u) != 0u) return;
    const uint32_t half = rotary_dim >> 1u;
    const double two_pi = 2.0 * M_PI;
    float cos_tab[64];
    float sin_tab[64];

    for (uint32_t p = 0u; p < half; ++p) {
        double inv_freq = pow(theta, -2.0 * (double)p / (double)rotary_dim);
        double pval = (double)pos;
        if (pos_3d_opt) {
            pval = (double)pos_3d_opt[p % 3u];
        }
        double turns = (pval * inv_freq) / two_pi;
        double frac  = turns - floor(turns);
        double ang   = frac * two_pi;
        cos_tab[p] = (float)cos(ang);
        sin_tab[p] = (float)sin(ang);
    }

    for (uint32_t h = 0u; h < Q4_FA_IDX_HEADS; ++h) {
        float *qh = q_ix + (size_t)h * Q4_FA_IDX_DIM;
        for (uint32_t p = 0u; p < half; ++p) {
            float x0 = qh[p];
            float x1 = qh[p + half];
            qh[p]        = x0 * cos_tab[p] - x1 * sin_tab[p];
            qh[p + half] = x1 * cos_tab[p] + x0 * sin_tab[p];
        }
    }
}

int q4_fa_predict_qix_zero_param_premoe(const q4_fa_zero_param_weights_t *weights,
                                        const float *h_pre_moe,
                                        uint32_t pos,
                                        const int32_t *pos_3d_opt,
                                        float out_q_ix_512[Q4_FA_IDX_Q_FLOATS]) {
    if (!weights || !h_pre_moe || !out_q_ix_512) return Q4_FA_ERR_INVALID_ARG;
    if (!weights->idx_q_proj_f32 || weights->hidden_dim == 0u ||
        weights->hidden_dim > Q4_FA_HIDDEN_DIM) {
        return Q4_FA_ERR_INVALID_ARG;
    }
    if (weights->extra_weight_bytes != 0ULL) {
        /* Fail-closed invariant: zero_param_preMoE MUST use 0 B extra weights! */
        return Q4_FA_ERR_INVALID_ARG;
    }

    const uint32_t H = weights->hidden_dim;
    float h_collapsed[Q4_FA_HIDDEN_DIM];
    if (weights->hc_mix_weights_4) {
        if (fa_buf_has_nonfinite(weights->hc_mix_weights_4, Q4_FA_HC_STREAMS) ||
            fa_buf_has_nonfinite(h_pre_moe, Q4_FA_HC_STREAMS * H)) {
            memset(out_q_ix_512, 0, Q4_FA_IDX_Q_FLOATS * sizeof(float));
            return Q4_FA_ERR_NONFINITE;
        }
        const float w0 = weights->hc_mix_weights_4[0];
        const float w1 = weights->hc_mix_weights_4[1];
        const float w2 = weights->hc_mix_weights_4[2];
        const float w3 = weights->hc_mix_weights_4[3];
        const float *s0 = h_pre_moe + (size_t)0u * H;
        const float *s1 = h_pre_moe + (size_t)1u * H;
        const float *s2 = h_pre_moe + (size_t)2u * H;
        const float *s3 = h_pre_moe + (size_t)3u * H;
        for (uint32_t d = 0u; d < H; ++d) {
            h_collapsed[d] = w0 * s0[d] + w1 * s1[d] + w2 * s2[d] + w3 * s3[d];
        }
    } else {
        if (fa_buf_has_nonfinite(h_pre_moe, H)) {
            memset(out_q_ix_512, 0, Q4_FA_IDX_Q_FLOATS * sizeof(float));
            return Q4_FA_ERR_NONFINITE;
        }
        memcpy(h_collapsed, h_pre_moe, (size_t)H * sizeof(float));
    }

    /* Project through layer l's ALREADY-OWNED indexer.q_proj [512, H] */
    float iq_raw[Q4_FA_IDX_Q_FLOATS];
    for (uint32_t r = 0u; r < Q4_FA_IDX_Q_FLOATS; ++r) {
        const float *wr = weights->idx_q_proj_f32 + (size_t)r * H;
        float acc = 0.0f;
        for (uint32_t d = 0u; d < H; ++d) {
            acc += wr[d] * h_collapsed[d];
        }
        if (fa_f32_nonfinite(acc)) {
            memset(out_q_ix_512, 0, Q4_FA_IDX_Q_FLOATS * sizeof(float));
            return Q4_FA_ERR_NONFINITE;
        }
        iq_raw[r] = acc;
    }

    const float eps = (weights->rms_eps > 0.0f) ? weights->rms_eps : 1.0e-6f;
    for (uint32_t h = 0u; h < Q4_FA_IDX_HEADS; ++h) {
        fa_rms_norm_128(out_q_ix_512 + (size_t)h * Q4_FA_IDX_DIM,
                        iq_raw + (size_t)h * Q4_FA_IDX_DIM,
                        weights->idx_q_norm_f32,
                        eps,
                        weights->norm_plus_one);
    }

    const uint32_t rdim  = (weights->rotary_dim > 0u) ? weights->rotary_dim : Q4_FA_ROTARY_DIM;
    const double   theta = (weights->rope_theta > 0.0) ? weights->rope_theta : Q4_FA_ROPE_THETA_DEFAULT;
    fa_apply_rope_neox_4x128(out_q_ix_512, pos, pos_3d_opt, rdim, theta);

    if (fa_buf_has_nonfinite(out_q_ix_512, Q4_FA_IDX_Q_FLOATS)) {
        memset(out_q_ix_512, 0, Q4_FA_IDX_Q_FLOATS * sizeof(float));
        return Q4_FA_ERR_NONFINITE;
    }
    return Q4_FA_OK;
}

int q4_fa_score_tq4b_idx_4h(const float q_ix_512[Q4_FA_IDX_Q_FLOATS],
                            const q4_tq_idx_tq4b_blk_t *blocks,
                            uint32_t n_r4_blocks,
                            float *out_r4_scores) {
    if (n_r4_blocks == 0u) return Q4_FA_OK;
    if (!q_ix_512 || !blocks || !out_r4_scores) return Q4_FA_ERR_INVALID_ARG;
    if (fa_buf_has_nonfinite(q_ix_512, Q4_FA_IDX_Q_FLOATS)) {
        memset(out_r4_scores, 0, (size_t)n_r4_blocks * sizeof(float));
        return Q4_FA_ERR_NONFINITE;
    }

    memset(out_r4_scores, 0, (size_t)n_r4_blocks * sizeof(float));
    /* Chunked scoring (zero heap alloc, <= 1 KiB stack!) */
    float chunk_sc[256];
    for (uint32_t b0 = 0u; b0 < n_r4_blocks; b0 += 256u) {
        const uint32_t nb = (n_r4_blocks - b0 > 256u) ? 256u : (n_r4_blocks - b0);
        for (uint32_t h = 0u; h < Q4_FA_IDX_HEADS; ++h) {
            int rc = q4_tq_idx_score_tq4b(q_ix_512 + (size_t)h * Q4_FA_IDX_DIM,
                                          blocks + b0,
                                          nb,
                                          chunk_sc);
            if (rc != Q4_TQ_OK) {
                memset(out_r4_scores, 0, (size_t)n_r4_blocks * sizeof(float));
                return (rc == Q4_TQ_ERR_NONFINITE) ? Q4_FA_ERR_NONFINITE : Q4_FA_ERR_INVALID_ARG;
            }
            for (uint32_t i = 0u; i < nb; ++i) {
                float d = chunk_sc[i];
                if (!fa_f32_nonfinite(d) && d > 0.0f) {
                    out_r4_scores[b0 + i] += d;
                }
            }
        }
    }
    return Q4_FA_OK;
}

typedef struct fa_pscore_s {
    float    score;
    uint32_t page_id;
} fa_pscore_t;

static inline bool fa_pscore_worse(fa_pscore_t a, fa_pscore_t b) {
    return (a.score < b.score) || (a.score == b.score && a.page_id > b.page_id);
}

static void fa_heap_push_or_replace(fa_pscore_t *heap, uint32_t *hsz,
                                    uint32_t k_cap, fa_pscore_t cand) {
    uint32_t n = *hsz;
    if (n < k_cap) {
        uint32_t i = n++;
        while (i > 0u) {
            uint32_t p = (i - 1u) >> 1u;
            if (!fa_pscore_worse(cand, heap[p])) break;
            heap[i] = heap[p];
            i = p;
        }
        heap[i] = cand;
        *hsz = n;
        return;
    }
    if (!fa_pscore_worse(heap[0], cand)) return;
    uint32_t i = 0u;
    for (;;) {
        uint32_t l = (i << 1u) + 1u;
        if (l >= n) break;
        uint32_t r = l + 1u;
        uint32_t w = (r < n && fa_pscore_worse(heap[r], heap[l])) ? r : l;
        if (!fa_pscore_worse(heap[w], cand)) break;
        heap[i] = heap[w];
        i = w;
    }
    heap[i] = cand;
}

static int fa_cmp_pscore_desc(const void *pa, const void *pb) {
    const fa_pscore_t *a = (const fa_pscore_t *)pa;
    const fa_pscore_t *b = (const fa_pscore_t *)pb;
    if (a->score > b->score) return -1;
    if (a->score < b->score) return  1;
    return (a->page_id < b->page_id) ? -1 : ((a->page_id > b->page_id) ? 1 : 0);
}

int q4_fa_select_topk_pages_from_r4(const float *r4_scores,
                                    uint32_t n_r4_blocks,
                                    uint32_t n_kv_toks,
                                    uint32_t topk_pages,
                                    uint32_t overfetch_pct,
                                    uint32_t *out_page_ids,
                                    float *out_page_scores_opt,
                                    uint32_t *out_n_pages) {
    if (!out_page_ids || !out_n_pages) return Q4_FA_ERR_INVALID_ARG;
    *out_n_pages = 0u;
    if (topk_pages == 0u || overfetch_pct > Q4_FA_OVERFETCH_MAX_PCT) return Q4_FA_ERR_INVALID_ARG;
    if (n_kv_toks == 0u) return Q4_FA_OK;
    if (n_kv_toks > Q4_FA_MAX_CTX_TOKENS) return Q4_FA_ERR_CTX_OVERFLOW;
    if (n_r4_blocks > 0u && !r4_scores) return Q4_FA_ERR_INVALID_ARG;

    const uint32_t n_pages = ((n_kv_toks - 1u) / Q4_FA_TOKENS_PER_PAGE) + 1u;
    uint64_t k_want_u64 = (uint64_t)topk_pages +
                          (((uint64_t)topk_pages * (uint64_t)overfetch_pct) / 100ULL);
    if (k_want_u64 > Q4_FA_MAX_PREFETCH_PAGES) k_want_u64 = Q4_FA_MAX_PREFETCH_PAGES;
    uint32_t k_cap = (uint32_t)k_want_u64;
    if (k_cap > n_pages) k_cap = n_pages;

    fa_pscore_t heap[Q4_FA_MAX_PREFETCH_PAGES];
    uint32_t hsz = 0u;
    const uint32_t tail_page = (n_kv_toks - 1u) / Q4_FA_TOKENS_PER_PAGE;
    const bool has_tail = ((n_kv_toks % Q4_FA_TOKENS_PER_PAGE) != 0u);

    for (uint32_t p = 0u; p < n_pages; ++p) {
        const uint32_t b0 = p * Q4_FA_IDX_BLKS_PER_PAGE;
        const uint32_t b1 = b0 + 1u;
        float sc = -FLT_MAX;
        if (b0 < n_r4_blocks) {
            float s0 = r4_scores[b0];
            if (!fa_f32_nonfinite(s0) && s0 > sc) sc = s0;
        }
        if (b1 < n_r4_blocks) {
            float s1 = r4_scores[b1];
            if (!fa_f32_nonfinite(s1) && s1 > sc) sc = s1;
        }
        if (sc == -FLT_MAX) sc = 0.0f;
        if (has_tail && p == tail_page) sc += 1.0e9f;
        fa_pscore_t cand = { sc, p };
        fa_heap_push_or_replace(heap, &hsz, k_cap, cand);
    }

    if (hsz > 1u) {
        qsort(heap, hsz, sizeof(fa_pscore_t), fa_cmp_pscore_desc);
    }
    for (uint32_t i = 0u; i < hsz; ++i) {
        out_page_ids[i] = heap[i].page_id;
        if (out_page_scores_opt) out_page_scores_opt[i] = heap[i].score;
    }
    *out_n_pages = hsz;
    return Q4_FA_OK;
}

/* =========================================================================
 * 5. Exact GQA 8:1 Attention over 4 KiB TQ-K4V3 Pages + FP16 Sidecar
 *    (Zero per-token inverse FWHT via #217 + Exact Cascade LSE Merge!)
 * ========================================================================= */

static bool fa_pos_in_sorted_or_small(uint32_t pos, const uint32_t *arr, uint32_t n) {
    for (uint32_t i = 0u; i < n; ++i) {
        if (arr[i] == pos) return true;
    }
    return false;
}

int q4_fa_attend_pages_gqa8(const float *q_post_rope_16x256,
                            const q4_fa_ufs_page_t *const *pages,
                            uint32_t n_pages,
                            const uint16_t *sidecar_k_f16,
                            const uint16_t *sidecar_v_f16,
                            const uint32_t *sidecar_pos,
                            uint32_t n_sidecar_toks,
                            uint32_t max_visible_tok,
                            float attn_scale,
                            float *out_16x256) {
    if (!q_post_rope_16x256 || !out_16x256) return Q4_FA_ERR_INVALID_ARG;
    if (n_pages > 0u && !pages) return Q4_FA_ERR_INVALID_ARG;
    if (n_sidecar_toks > 0u && (!sidecar_k_f16 || !sidecar_v_f16 || !sidecar_pos)) {
        return Q4_FA_ERR_INVALID_ARG;
    }
    if (fa_buf_has_nonfinite(q_post_rope_16x256, Q4_FA_Q_HEADS * Q4_FA_HEAD_DIM)) {
        memset(out_16x256, 0, (size_t)(Q4_FA_Q_HEADS * Q4_FA_HEAD_DIM) * sizeof(float));
        return Q4_FA_ERR_NONFINITE;
    }
    if (attn_scale <= 0.0f) attn_scale = Q4_TQ_DEFAULT_ATTN_SCALE;

    memset(out_16x256, 0, (size_t)(Q4_FA_Q_HEADS * Q4_FA_HEAD_DIM) * sizeof(float));

    for (uint32_t qh = 0u; qh < Q4_FA_Q_HEADS; ++qh) {
        const uint32_t kh = qh / (Q4_FA_Q_HEADS / Q4_FA_KV_HEADS);
        const float *q_vec = q_post_rope_16x256 + (size_t)qh * Q4_FA_HEAD_DIM;
        float *o_vec = out_16x256 + (size_t)qh * Q4_FA_HEAD_DIM;

        /* Partition 1: TQ-K4V3 4 KiB pages in Hadamard domain (0 per-token inverse FWHT!) */
        q4_tq_q_prep_t q_prep;
        int rc = q4_tq_prepare_query_head(q_vec, &q_prep);
        if (rc != Q4_TQ_OK) {
            memset(out_16x256, 0, (size_t)(Q4_FA_Q_HEADS * Q4_FA_HEAD_DIM) * sizeof(float));
            return Q4_FA_ERR_NONFINITE;
        }

        float m_tq = -FLT_MAX;
        float l_tq = 0.0f;
        float o_had[Q4_FA_HEAD_DIM];
        memset(o_had, 0, sizeof(o_had));

        for (uint32_t pi = 0u; pi < n_pages; ++pi) {
            const q4_fa_ufs_page_t *pg = pages[pi];
            if (!pg) continue;
            const uint32_t base_pos = pg->hdr.page_id * Q4_FA_TOKENS_PER_PAGE;
            const uint32_t nv = (pg->hdr.valid_tokens <= Q4_FA_TOKENS_PER_PAGE)
                              ? pg->hdr.valid_tokens : Q4_FA_TOKENS_PER_PAGE;
            q4_tq_k4_head_t k_batch[Q4_FA_TOKENS_PER_PAGE];
            q4_tq_v3_head_t v_batch[Q4_FA_TOKENS_PER_PAGE];
            uint32_t cnt = 0u;
            for (uint32_t t = 0u; t < nv; ++t) {
                const uint32_t pos = base_pos + t;
                if (pos >= max_visible_tok) continue;
                /* Avoid double-counting tokens resident in Allotrope FP16 sidecar */
                if (n_sidecar_toks > 0u && fa_pos_in_sorted_or_small(pos, sidecar_pos, n_sidecar_toks)) {
                    continue;
                }
                k_batch[cnt] = pg->tokens[t].k[kh];
                v_batch[cnt] = pg->tokens[t].v[kh];
                cnt++;
            }
            if (cnt == 0u) continue;

            float scores[Q4_FA_TOKENS_PER_PAGE];
            rc = q4_tq_score_k4_batch(&q_prep, k_batch, NULL, cnt, cnt, attn_scale, scores);
            if (rc != Q4_TQ_OK) {
                memset(out_16x256, 0, (size_t)(Q4_FA_Q_HEADS * Q4_FA_HEAD_DIM) * sizeof(float));
                return Q4_FA_ERR_NONFINITE;
            }
            float blk_m = -FLT_MAX;
            for (uint32_t j = 0u; j < cnt; ++j) {
                if (scores[j] > blk_m) blk_m = scores[j];
            }
            const float new_m = (blk_m > m_tq) ? blk_m : m_tq;
            const float alpha = (l_tq > 0.0f) ? expf(m_tq - new_m) : 0.0f;
            float weights[Q4_FA_TOKENS_PER_PAGE];
            float blk_l = 0.0f;
            for (uint32_t j = 0u; j < cnt; ++j) {
                float w = expf(scores[j] - new_m);
                weights[j] = w;
                blk_l += w;
            }
            if (alpha != 1.0f) {
                for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) o_had[d] *= alpha;
            }
            /* Accumulate weighted V directly in Hadamard domain (0 inverse FWHT per token!) */
            for (uint32_t j = 0u; j < cnt; ++j) {
                const float w = weights[j];
                if (w == 0.0f) continue;
                const q4_tq_v3_head_t *vh = &v_batch[j];
                const float *c3 = q4_tq_lloyd3_centroids();
                const float sc0 = q4_tq_f16_to_f32(vh->scale_f16[0]);
                const float sc1 = q4_tq_f16_to_f32(vh->scale_f16[1]);
                if (fa_f32_nonfinite(sc0) || fa_f32_nonfinite(sc1)) {
                    memset(out_16x256, 0, (size_t)(Q4_FA_Q_HEADS * Q4_FA_HEAD_DIM) * sizeof(float));
                    return Q4_FA_ERR_NONFINITE;
                }
                const float ws[4] = { w * sc0, w * sc0, w * sc1, w * sc1 };
                for (uint32_t b = 0u; b < 4u; ++b) {
                    const uint8_t *lo2 = vh->q + (size_t)b * 16u;
                    const uint8_t *hi1 = vh->q + 64u + (size_t)b * 8u;
                    const float wsb = ws[b];
                    float *od = o_had + (size_t)b * 64u;
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        const uint8_t lb = lo2[i];
                        const uint8_t hb_lo = hi1[i >> 2u];
                        const uint8_t hb_hi = hi1[4u + (i >> 2u)];
                        const uint32_t sh0 = (i & 3u) * 2u;
                        const uint32_t sh1 = sh0 + 1u;
                        const uint32_t c00 = (uint32_t)((lb >> 0u) & 3u) | (uint32_t)(((hb_lo >> sh0) & 1u) << 2u);
                        const uint32_t c01 = (uint32_t)((lb >> 2u) & 3u) | (uint32_t)(((hb_lo >> sh1) & 1u) << 2u);
                        const uint32_t c10 = (uint32_t)((lb >> 4u) & 3u) | (uint32_t)(((hb_hi >> sh0) & 1u) << 2u);
                        const uint32_t c11 = (uint32_t)((lb >> 6u) & 3u) | (uint32_t)(((hb_hi >> sh1) & 1u) << 2u);
                        od[2u * i]          += wsb * c3[c00];
                        od[2u * i + 1u]     += wsb * c3[c01];
                        od[32u + 2u * i]    += wsb * c3[c10];
                        od[32u + 2u * i + 1u] += wsb * c3[c11];
                    }
                }
            }
            l_tq = l_tq * alpha + blk_l;
            m_tq = new_m;
        }

        /* ONE single inverse 4x FWHT-64 on the accumulated TQ output head! */
        float o_tq[Q4_FA_HEAD_DIM];
        if (l_tq > 0.0f) {
            rc = q4_tq_fwht64_f32(o_tq, o_had, Q4_TQ_BLOCKS_PER_HEAD);
            if (rc != Q4_TQ_OK) {
                memset(out_16x256, 0, (size_t)(Q4_FA_Q_HEADS * Q4_FA_HEAD_DIM) * sizeof(float));
                return Q4_FA_ERR_NONFINITE;
            }
        } else {
            memset(o_tq, 0, sizeof(o_tq));
        }

        /* Partition 2: Allotrope 32+128 FP16 Sink/Recent Sidecar */
        float m_fp = -FLT_MAX;
        float l_fp = 0.0f;
        float o_fp[Q4_FA_HEAD_DIM];
        memset(o_fp, 0, sizeof(o_fp));

        for (uint32_t si = 0u; si < n_sidecar_toks; ++si) {
            if (sidecar_pos[si] >= max_visible_tok) continue;
            const uint16_t *ks = sidecar_k_f16 + ((size_t)si * Q4_FA_KV_HEADS + kh) * Q4_FA_HEAD_DIM;
            const uint16_t *vs = sidecar_v_f16 + ((size_t)si * Q4_FA_KV_HEADS + kh) * Q4_FA_HEAD_DIM;
            float dot = 0.0f;
            for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) {
                dot += q_vec[d] * q4_tq_f16_to_f32(ks[d]);
            }
            const float sc = dot * attn_scale;
            if (fa_f32_nonfinite(sc)) continue;
            if (sc > m_fp) {
                const float ep = (l_fp > 0.0f) ? expf(m_fp - sc) : 0.0f;
                for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) {
                    o_fp[d] = o_fp[d] * ep + q4_tq_f16_to_f32(vs[d]);
                }
                l_fp = l_fp * ep + 1.0f;
                m_fp = sc;
            } else {
                const float w = expf(sc - m_fp);
                for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) {
                    o_fp[d] += w * q4_tq_f16_to_f32(vs[d]);
                }
                l_fp += w;
            }
        }

        /* Exact Cascade Online-Softmax LSE Merge of Partition 1 (TQ) + Partition 2 (FP16) */
        if (l_tq > 0.0f && l_fp > 0.0f) {
            const float m_g  = (m_tq > m_fp) ? m_tq : m_fp;
            const float w_tq = expf(m_tq - m_g);
            const float w_fp = expf(m_fp - m_g);
            const float l_g  = l_tq * w_tq + l_fp * w_fp;
            const float inv  = (l_g > 0.0f) ? (1.0f / l_g) : 0.0f;
            for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) {
                o_vec[d] = (o_tq[d] * w_tq + o_fp[d] * w_fp) * inv;
            }
        } else if (l_tq > 0.0f) {
            const float inv = 1.0f / l_tq;
            for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) o_vec[d] = o_tq[d] * inv;
        } else if (l_fp > 0.0f) {
            const float inv = 1.0f / l_fp;
            for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) o_vec[d] = o_fp[d] * inv;
        }
    }

    return Q4_FA_OK;
}

/* =========================================================================
 * 6. Hit-Priority LRU Page Cache + Async O_DIRECT / io_uring Prefetch Engine
 * ========================================================================= */

typedef enum fa_slot_state_e {
    FA_SLOT_FREE     = 0,
    FA_SLOT_LOADING  = 1,
    FA_SLOT_READY    = 2,
    FA_SLOT_ERROR    = 3
} fa_slot_state_t;

typedef struct fa_cache_slot_s {
    uint64_t key;           /* fa_make_key(layer_slot, page_id) or Q4_FA_EMPTY_KEY */
    uint16_t layer_slot;
    uint8_t  state;         /* fa_slot_state_t */
    uint8_t  is_protected;  /* 0 = probation (unhit prefetch), 1 = hit-confirmed protected! */
    uint32_t page_id;
    uint32_t pin_cnt;       /* > 0 while I/O or attention holds this slot */
    uint32_t lru_prev;      /* Intrusive doubly-linked list within its tier (probation/protected) */
    uint32_t lru_next;
    int      last_err;
} fa_cache_slot_t;

typedef struct fa_prefetch_job_s {
    uint32_t slot_idx;
    uint16_t layer_slot;
    uint32_t page_id;
    uint64_t disk_off;
} fa_prefetch_job_t;

typedef struct fa_layer_state_s {
    uint32_t              seq_len;
    uint32_t              pages_cap;        /* max_ctx / 8 */
    uint64_t             *page_disk_off;    /* [pages_cap] UINT64_MAX = not spilled yet */

    /* Resident TQ-4b QSA Indexer (68 B per R=4 block -> 21.25 MiB @ 128K across 10L) */
    uint32_t              idx_cap_blocks;
    q4_tq_idx_tq4b_blk_t *idx_tq4b;         /* [idx_cap_blocks] */
    float                 idx_tail_acc[Q4_FA_IDX_DIM];
    uint32_t              idx_tail_cnt;

    /* Staging buffer for current partially-filled 8-tok page (0..7 tokens) */
    uint32_t              open_page_id;
    uint16_t              open_valid_toks;
    float                 open_k[Q4_FA_TOKENS_PER_PAGE * Q4_FA_KV_HEADS * Q4_FA_HEAD_DIM];
    float                 open_v[Q4_FA_TOKENS_PER_PAGE * Q4_FA_KV_HEADS * Q4_FA_HEAD_DIM];

    /* Resident Allotrope 32+128 FP16 Sink/Recent Sidecar (3.125 MiB @ 10L) */
    uint16_t             *sidecar_k_f16;    /* [sidecar_cap * 512] */
    uint16_t             *sidecar_v_f16;    /* [sidecar_cap * 512] */
    uint32_t             *sidecar_pos;      /* [sidecar_cap] Q4_FA_INVALID_U32 if empty */
    uint32_t              sidecar_cap;

    /* Lazy In-RAM Fallback KV (< min_spill_ctx_toks OR !enable_spill) */
    q4_fa_ufs_page_t     *inram_pages;      /* Lazily allocated only up to inram_cap_pages */
    uint32_t              inram_cap_pages;
    uint8_t              *inram_valid;      /* [inram_cap_pages] */
} fa_layer_state_t;

struct q4_flashadapter_kv {
    q4_fa_config_t     cfg;
    uint32_t           topk_pages;
    uint32_t           prefetch_pages_per_layer;
    uint32_t           cache_cap;
    uint32_t           ht_cap;
    uint32_t           ht_mask;

    /* Hit-Priority LRU 4 KiB-aligned Page Cache */
    q4_fa_ufs_page_t  *cache_slab;          /* [cache_cap] 4096-aligned */
    fa_cache_slot_t   *slots;               /* [cache_cap] */
    uint64_t          *ht_keys;             /* [ht_cap] */
    uint32_t          *ht_slots;            /* [ht_cap] */
    uint32_t           free_head;
    uint32_t           prob_head;           /* Probation (prefetch) MRU */
    uint32_t           prob_tail;           /* Probation (prefetch) LRU -> FIRST eviction victim! */
    uint32_t           prot_head;           /* Hit-Priority Protected MRU */
    uint32_t           prot_tail;           /* Hit-Priority Protected LRU -> LAST eviction victim! */
    uint32_t           used_pages;
    uint32_t           prob_count;
    uint32_t           prot_count;

    /* Per-QSA-layer state [cfg.n_qsa_layers] */
    fa_layer_state_t  *layers;

    /* 4 KiB-aligned Backing UFS Spill File (lazily opened ONLY when seq_len >= min_spill_ctx!) */
    char               spill_path[512];
    bool               owns_spill_file;
    bool               unlinked_on_open;
    int                spill_fd;
    bool               spill_o_direct;
    bool               io_uring_probed;
    bool               io_uring_avail;
    q4_fa_io_backend_t active_backend;
    uint64_t           next_disk_off;
    uint64_t           next_write_seq;
    uint64_t           next_ticket_id;

    /* Reusable 4 KiB-aligned bounce buffer for sync pwrite / sync cold-miss pread */
    q4_fa_ufs_page_t  *sync_io_buf;

    /* Async Prefetch Worker Pool (TSan-clean bounded ring + condvar) */
    bool               pool_started;
    bool               pool_shutdown;
    uint32_t           n_workers;
    pthread_t          workers[Q4_FA_MAX_WORKERS];
    fa_prefetch_job_t  job_q[Q4_FA_JOB_Q_CAP];
    uint32_t           job_head;
    uint32_t           job_tail;
    uint32_t           jobs_inflight;

    pthread_mutex_t    mu;
    pthread_cond_t     cv_work;
    pthread_cond_t     cv_slot;
    bool               sync_init;

    /* Telemetry */
    q4_fa_stats_t      stats;
};

/* =========================================================================
 * 7. Two-Tier Hit-Priority LRU & Backward-Shift Hash Table Internals
 * ========================================================================= */

static void fa_tier_remove(q4_flashadapter_kv_t *fa, uint32_t s) {
    fa_cache_slot_t *sl = &fa->slots[s];
    uint32_t *head = sl->is_protected ? &fa->prot_head : &fa->prob_head;
    uint32_t *tail = sl->is_protected ? &fa->prot_tail : &fa->prob_tail;
    uint32_t *cnt  = sl->is_protected ? &fa->prot_count : &fa->prob_count;

    if (sl->lru_prev != Q4_FA_INVALID_U32) fa->slots[sl->lru_prev].lru_next = sl->lru_next;
    else *head = sl->lru_next;
    if (sl->lru_next != Q4_FA_INVALID_U32) fa->slots[sl->lru_next].lru_prev = sl->lru_prev;
    else *tail = sl->lru_prev;
    sl->lru_prev = Q4_FA_INVALID_U32;
    sl->lru_next = Q4_FA_INVALID_U32;
    if (*cnt > 0u) (*cnt)--;
}

static void fa_tier_push_front(q4_flashadapter_kv_t *fa, uint32_t s, bool protected_tier) {
    fa_cache_slot_t *sl = &fa->slots[s];
    sl->is_protected = protected_tier ? 1u : 0u;
    uint32_t *head = protected_tier ? &fa->prot_head : &fa->prob_head;
    uint32_t *tail = protected_tier ? &fa->prot_tail : &fa->prob_tail;
    uint32_t *cnt  = protected_tier ? &fa->prot_count : &fa->prob_count;

    sl->lru_prev = Q4_FA_INVALID_U32;
    sl->lru_next = *head;
    if (*head != Q4_FA_INVALID_U32) fa->slots[*head].lru_prev = s;
    else *tail = s;
    *head = s;
    (*cnt)++;
}

static uint32_t fa_ht_find(const q4_flashadapter_kv_t *fa, uint64_t key) {
    if (!fa || !fa->ht_keys || fa->ht_cap == 0u || key == Q4_FA_EMPTY_KEY) {
        return Q4_FA_INVALID_U32;
    }
    uint32_t idx = fa_hash_u64(key) & fa->ht_mask;
    for (uint32_t step = 0u; step < fa->ht_cap; ++step) {
        uint64_t k = fa->ht_keys[idx];
        if (k == key) return fa->ht_slots[idx];
        if (k == Q4_FA_EMPTY_KEY) return Q4_FA_INVALID_U32;
        idx = (idx + 1u) & fa->ht_mask;
    }
    return Q4_FA_INVALID_U32;
}

static bool fa_ht_insert(q4_flashadapter_kv_t *fa, uint64_t key, uint32_t slot_idx) {
    uint32_t idx = fa_hash_u64(key) & fa->ht_mask;
    for (uint32_t step = 0u; step < fa->ht_cap; ++step) {
        uint64_t k = fa->ht_keys[idx];
        if (k == Q4_FA_EMPTY_KEY || k == key) {
            fa->ht_keys[idx]  = key;
            fa->ht_slots[idx] = slot_idx;
            return true;
        }
        idx = (idx + 1u) & fa->ht_mask;
    }
    return false;
}

static void fa_ht_erase(q4_flashadapter_kv_t *fa, uint64_t key) {
    if (key == Q4_FA_EMPTY_KEY) return;
    uint32_t idx = fa_hash_u64(key) & fa->ht_mask;
    uint32_t pos = Q4_FA_INVALID_U32;
    for (uint32_t step = 0u; step < fa->ht_cap; ++step) {
        uint64_t k = fa->ht_keys[idx];
        if (k == key) {
            pos = idx;
            break;
        }
        if (k == Q4_FA_EMPTY_KEY) return;
        idx = (idx + 1u) & fa->ht_mask;
    }
    if (pos == Q4_FA_INVALID_U32) return;

    /* Backward-shift deletion: zero tombstones forever! */
    uint32_t hole = pos;
    uint32_t cur  = (hole + 1u) & fa->ht_mask;
    for (;;) {
        uint64_t ck = fa->ht_keys[cur];
        if (ck == Q4_FA_EMPTY_KEY) break;
        uint32_t home = fa_hash_u64(ck) & fa->ht_mask;
        uint32_t dist_cur  = (cur - home) & fa->ht_mask;
        uint32_t dist_hole = (cur - hole) & fa->ht_mask;
        if (dist_cur >= dist_hole) {
            fa->ht_keys[hole]  = ck;
            fa->ht_slots[hole] = fa->ht_slots[cur];
            hole = cur;
        }
        cur = (cur + 1u) & fa->ht_mask;
    }
    fa->ht_keys[hole]  = Q4_FA_EMPTY_KEY;
    fa->ht_slots[hole] = Q4_FA_INVALID_U32;
}

/* Acquire a free or evicted Hit-Priority LRU slot (caller holds fa->mu).
 * ALWAYS evicts unpinned probation (unhit speculative prefetch) pages FIRST! */
static uint32_t fa_cache_acquire_slot_locked(q4_flashadapter_kv_t *fa) {
    if (fa->free_head != Q4_FA_INVALID_U32) {
        uint32_t s = fa->free_head;
        fa->free_head = fa->slots[s].lru_next;
        fa->slots[s].lru_prev = Q4_FA_INVALID_U32;
        fa->slots[s].lru_next = Q4_FA_INVALID_U32;
        fa->used_pages++;
        return s;
    }

    /* 1. Hit-Priority Rule: scan unpinned probation (unhit prefetch) LRU tail first! */
    uint32_t vic = fa->prob_tail;
    while (vic != Q4_FA_INVALID_U32 &&
           (fa->slots[vic].pin_cnt > 0u || fa->slots[vic].state == FA_SLOT_LOADING)) {
        vic = fa->slots[vic].lru_prev;
    }
    if (vic != Q4_FA_INVALID_U32) {
        fa_tier_remove(fa, vic);
        fa_ht_erase(fa, fa->slots[vic].key);
        fa->slots[vic].key = Q4_FA_EMPTY_KEY;
        fa->slots[vic].state = FA_SLOT_FREE;
        fa->stats.lru_probation_evictions++;
        return vic;
    }

    /* 2. Only evict from Hit-Priority protected LRU tail when zero probation victims exist. */
    vic = fa->prot_tail;
    while (vic != Q4_FA_INVALID_U32 &&
           (fa->slots[vic].pin_cnt > 0u || fa->slots[vic].state == FA_SLOT_LOADING)) {
        vic = fa->slots[vic].lru_prev;
    }
    if (vic != Q4_FA_INVALID_U32) {
        fa_tier_remove(fa, vic);
        fa_ht_erase(fa, fa->slots[vic].key);
        fa->slots[vic].key = Q4_FA_EMPTY_KEY;
        fa->slots[vic].state = FA_SLOT_FREE;
        fa->stats.lru_protected_evictions++;
        return vic;
    }

    return Q4_FA_INVALID_U32;
}

static void fa_cache_promote_hit_locked(q4_flashadapter_kv_t *fa, uint32_t s) {
    if (s >= fa->cache_cap) return;
    fa_cache_slot_t *sl = &fa->slots[s];
    const bool was_prob = (sl->is_protected == 0u);
    fa_tier_remove(fa, s);
    fa_tier_push_front(fa, s, true);
    if (was_prob) fa->stats.lru_promotions++;
}

static void fa_evict_slot_locked(q4_flashadapter_kv_t *fa, uint32_t s) {
    if (s >= fa->cache_cap) return;
    fa_cache_slot_t *sl = &fa->slots[s];
    if (sl->state == FA_SLOT_FREE) return;
    fa_tier_remove(fa, s);
    if (sl->key != Q4_FA_EMPTY_KEY) {
        fa_ht_erase(fa, sl->key);
    }
    sl->key      = Q4_FA_EMPTY_KEY;
    sl->state    = FA_SLOT_FREE;
    sl->last_err = Q4_FA_OK;
    sl->pin_cnt  = 0u;
    sl->lru_next = fa->free_head;
    fa->free_head = s;
    if (fa->used_pages > 0u) fa->used_pages--;
}

/* =========================================================================
 * 8. 4 KiB O_DIRECT File I/O + Safe io_uring Runtime Probe
 * ========================================================================= */

static bool fa_probe_io_uring_available(void) {
#if Q4_FA_HAS_IO_URING_HDR && defined(SYS_io_uring_setup)
    struct io_uring_params p;
    memset(&p, 0, sizeof(p));
    long fd = syscall(SYS_io_uring_setup, 4u, &p);
    if (fd >= 0) {
        close((int)fd);
        return true;
    }
#endif
    return false;
}

static int fa_ensure_spill_file_locked(q4_flashadapter_kv_t *fa) {
    if (fa->spill_fd >= 0) return Q4_FA_OK;
    if (!fa->cfg.enable_spill) return Q4_FA_ERR_IO;

    if (!fa->spill_path[0]) {
        /* Issue #173 [CORE-5]: prefer TMPDIR on Android where /tmp is non-writable */
        const char *tmp_dir = getenv("TMPDIR");
        if (!tmp_dir || !tmp_dir[0]) tmp_dir = "/tmp";
        snprintf(fa->spill_path, sizeof(fa->spill_path),
                 "%s/q4_fa_kv_spill_%d_%p.bin", tmp_dir, (int)getpid(), (void *)fa);
        fa->owns_spill_file = true;
    }
    (void)unlink(fa->spill_path);

    int fd = -1;
    bool od = false;
#if O_DIRECT != 0
    if (fa->cfg.use_o_direct) {
        fd = open(fa->spill_path, O_CREAT | O_RDWR | O_TRUNC | O_DIRECT | O_NOFOLLOW, 0600);
        if (fd >= 0) od = true;
    }
#endif
    if (fd < 0) {
        fd = open(fa->spill_path, O_CREAT | O_RDWR | O_TRUNC | O_NOFOLLOW, 0600);
        if (fd < 0) return Q4_FA_ERR_IO;
        od = false;
    }
    fa->spill_fd       = fd;
    fa->spill_o_direct = od;
    if (fa->cfg.unlink_on_open && unlink(fa->spill_path) == 0) {
        fa->unlinked_on_open = true;
    }
    return Q4_FA_OK;
}

static int fa_pwrite_page4k(int fd, bool o_direct, uint64_t off, const q4_fa_ufs_page_t *page) {
    if (fd < 0 || !page) return Q4_FA_ERR_INVALID_ARG;
    if ((off & (Q4_FA_PAGE_BYTES - 1ULL)) != 0ULL) return Q4_FA_ERR_ALIGN;
    if (o_direct && (((uintptr_t)page & (Q4_FA_PAGE_BYTES - 1u)) != 0u)) {
        return Q4_FA_ERR_ALIGN;
    }
    const uint8_t *buf = (const uint8_t *)page;
    size_t done = 0u;
    while (done < Q4_FA_PAGE_BYTES) {
        ssize_t r = pwrite(fd, buf + done, Q4_FA_PAGE_BYTES - done, (off_t)(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return Q4_FA_ERR_IO;
        }
        if (r == 0) return Q4_FA_ERR_IO;
        done += (size_t)r;
    }
#if defined(POSIX_FADV_DONTNEED)
    if (!o_direct) {
        (void)posix_fadvise(fd, (off_t)off, (off_t)Q4_FA_PAGE_BYTES, POSIX_FADV_DONTNEED);
    }
#endif
    return Q4_FA_OK;
}

static int fa_pread_page4k(int fd, bool o_direct, uint64_t off, q4_fa_ufs_page_t *out_page) {
    if (fd < 0 || !out_page) return Q4_FA_ERR_INVALID_ARG;
    if ((off & (Q4_FA_PAGE_BYTES - 1ULL)) != 0ULL) return Q4_FA_ERR_ALIGN;
    if (o_direct && (((uintptr_t)out_page & (Q4_FA_PAGE_BYTES - 1u)) != 0u)) {
        return Q4_FA_ERR_ALIGN;
    }
    uint8_t *buf = (uint8_t *)out_page;
    size_t done = 0u;
    while (done < Q4_FA_PAGE_BYTES) {
        ssize_t r = pread(fd, buf + done, Q4_FA_PAGE_BYTES - done, (off_t)(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return Q4_FA_ERR_IO;
        }
        if (r == 0) return Q4_FA_ERR_TORN_PAGE; /* Unexpected EOF / short read */
        done += (size_t)r;
    }
#if defined(POSIX_FADV_DONTNEED)
    if (!o_direct) {
        (void)posix_fadvise(fd, (off_t)off, (off_t)Q4_FA_PAGE_BYTES, POSIX_FADV_DONTNEED);
    }
#endif
    return Q4_FA_OK;
}

static void *fa_prefetch_worker_fn(void *arg) {
    q4_flashadapter_kv_t *fa = (q4_flashadapter_kv_t *)arg;
    q4_fa_ufs_page_t *bounce = (q4_fa_ufs_page_t *)fa_alloc_aligned(Q4_FA_PAGE_BYTES, sizeof(q4_fa_ufs_page_t));

    pthread_mutex_lock(&fa->mu);
    for (;;) {
        while (!fa->pool_shutdown && fa->job_head == fa->job_tail) {
            pthread_cond_wait(&fa->cv_work, &fa->mu);
        }
        if (fa->pool_shutdown && fa->job_head == fa->job_tail) break;

        fa_prefetch_job_t job = fa->job_q[fa->job_head];
        fa->job_head = (fa->job_head + 1u) & Q4_FA_JOB_Q_MASK;
        const int  fd       = fa->spill_fd;
        const bool o_direct = fa->spill_o_direct;
        pthread_mutex_unlock(&fa->mu);

        int rc = Q4_FA_ERR_OOM;
        if (bounce) {
            rc = fa_pread_page4k(fd, o_direct, job.disk_off, bounce);
            if (rc == Q4_FA_OK) {
                rc = q4_fa_validate_page4k(bounce, job.layer_slot, job.page_id);
            }
        }

        pthread_mutex_lock(&fa->mu);
        fa_cache_slot_t *sl = &fa->slots[job.slot_idx];
        if (rc == Q4_FA_OK && bounce) {
            memcpy(&fa->cache_slab[job.slot_idx], bounce, sizeof(q4_fa_ufs_page_t));
            sl->state    = FA_SLOT_READY;
            sl->last_err = Q4_FA_OK;
            fa->stats.prefetch_pages_completed++;
            fa->stats.ufs_bytes_read_async += Q4_FA_PAGE_BYTES;
        } else {
            sl->state    = FA_SLOT_ERROR;
            sl->last_err = rc;
            if (rc == Q4_FA_ERR_TORN_PAGE) fa->stats.torn_read_rejects++;
            else fa->stats.io_errors++;
        }
        if (sl->pin_cnt > 0u) sl->pin_cnt--;
        if (fa->jobs_inflight > 0u) fa->jobs_inflight--;
        pthread_cond_broadcast(&fa->cv_slot);
    }
    pthread_mutex_unlock(&fa->mu);
    free(bounce);
    return NULL;
}

static void fa_ensure_pool_locked(q4_flashadapter_kv_t *fa) {
    if (fa->pool_started || fa->active_backend == Q4_FA_IO_PREAD_SYNC) return;
    fa->pool_started  = true;
    fa->pool_shutdown = false;
    uint32_t want = fa->cfg.n_io_workers;
    if (want == 0u) want = 1u;
    if (want > Q4_FA_MAX_WORKERS) want = Q4_FA_MAX_WORKERS;

    uint32_t created = 0u;
    for (uint32_t i = 0u; i < want; ++i) {
        if (pthread_create(&fa->workers[created], NULL, fa_prefetch_worker_fn, fa) != 0) {
            break;
        }
        created++;
    }
    fa->n_workers = created;
    if (created == 0u) {
        fa->active_backend = Q4_FA_IO_PREAD_SYNC;
    }
}

/* =========================================================================
 * 9. Lifecycle, Validation & Reset
 * ========================================================================= */

void q4_fa_config_default(q4_fa_config_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_qsa_layers         = Q4_FA_QSA_LAYERS;
    cfg->max_ctx_toks         = Q4_FA_128K_CTX_TOKENS;
    cfg->min_spill_ctx_toks   = Q4_FA_MIN_SPILL_CTX_DEFAULT;
    cfg->topk_tokens          = Q4_FA_QSA_TOPK_TOKENS;
    cfg->overfetch_pct        = Q4_FA_OVERFETCH_DEFAULT_PCT;
    cfg->cache_capacity_pages = 0u; /* Auto: active_ring_layers * prefetch_pages */
    cfg->active_ring_layers   = Q4_FA_ACTIVE_RING_LAYERS_DEF;
    cfg->sink_tokens          = Q4_FA_SINK_TOKENS;
    cfg->recent_tokens        = Q4_FA_RECENT_TOKENS;
    cfg->n_io_workers         = 2u;
    cfg->enable_spill         = true;
    cfg->use_o_direct         = true;
    cfg->unlink_on_open       = true;
    cfg->io_backend           = Q4_FA_IO_AUTO;
    cfg->spill_path           = NULL;
}

int q4_fa_validate_config(const q4_fa_config_t *cfg) {
    if (!cfg) return Q4_FA_ERR_INVALID_ARG;
    if (cfg->n_qsa_layers == 0u || cfg->n_qsa_layers > Q4_FA_MAX_QSA_LAYERS) {
        return Q4_FA_ERR_INVALID_ARG;
    }
    if (cfg->max_ctx_toks < Q4_FA_TOKENS_PER_PAGE || cfg->max_ctx_toks > Q4_FA_MAX_CTX_TOKENS) {
        return Q4_FA_ERR_INVALID_ARG;
    }
    if (cfg->topk_tokens == 0u || (cfg->topk_tokens % Q4_FA_TOKENS_PER_PAGE) != 0u ||
        cfg->topk_tokens > Q4_FA_QSA_TOPK_TOKENS) {
        return Q4_FA_ERR_INVALID_ARG;
    }
    if (cfg->overfetch_pct > Q4_FA_OVERFETCH_MAX_PCT) return Q4_FA_ERR_INVALID_ARG;
    if (cfg->active_ring_layers == 0u || cfg->active_ring_layers > cfg->n_qsa_layers) {
        return Q4_FA_ERR_INVALID_ARG;
    }
    if (cfg->n_io_workers > Q4_FA_MAX_WORKERS) return Q4_FA_ERR_INVALID_ARG;
    if (cfg->sink_tokens > 1024u || cfg->recent_tokens > 4096u) return Q4_FA_ERR_INVALID_ARG;
    if (cfg->io_backend > Q4_FA_IO_PREAD_SYNC) return Q4_FA_ERR_INVALID_ARG;
    return Q4_FA_OK;
}

static void fa_layer_free(fa_layer_state_t *ls) {
    if (!ls) return;
    free(ls->page_disk_off);
    free(ls->idx_tq4b);
    free(ls->sidecar_k_f16);
    free(ls->sidecar_v_f16);
    free(ls->sidecar_pos);
    free(ls->inram_pages);
    free(ls->inram_valid);
    memset(ls, 0, sizeof(*ls));
}

q4_flashadapter_kv_t *q4_fa_create(const q4_fa_config_t *cfg) {
    q4_fa_config_t local_cfg;
    if (!cfg) {
        q4_fa_config_default(&local_cfg);
        cfg = &local_cfg;
    }
    if (q4_fa_validate_config(cfg) != Q4_FA_OK) return NULL;

    q4_flashadapter_kv_t *fa = (q4_flashadapter_kv_t *)calloc(1u, sizeof(*fa));
    if (!fa) return NULL;
    fa->cfg = *cfg;
    fa->spill_fd = -1;
    fa->next_write_seq = 1ULL;
    fa->next_ticket_id = 1ULL;
    fa->topk_pages = cfg->topk_tokens / Q4_FA_TOKENS_PER_PAGE;
    uint64_t pref_u64 = (uint64_t)fa->topk_pages +
                        (((uint64_t)fa->topk_pages * (uint64_t)cfg->overfetch_pct) / 100ULL);
    if (pref_u64 == 0ULL || pref_u64 > Q4_FA_MAX_PREFETCH_PAGES) {
        free(fa);
        return NULL;
    }
    fa->prefetch_pages_per_layer = (uint32_t)pref_u64;

    uint64_t cap_u64 = (cfg->cache_capacity_pages > 0u)
                     ? (uint64_t)cfg->cache_capacity_pages
                     : ((uint64_t)cfg->active_ring_layers * (uint64_t)fa->prefetch_pages_per_layer);
    if (cap_u64 == 0ULL || cap_u64 > 65536ULL) {
        free(fa);
        return NULL;
    }
    fa->cache_cap = (uint32_t)cap_u64;
    fa->ht_cap    = fa_next_pow2(fa->cache_cap * 2u);
    if (fa->ht_cap < 8u) fa->ht_cap = 8u;
    fa->ht_mask   = fa->ht_cap - 1u;

    if (cfg->spill_path && cfg->spill_path[0]) {
        snprintf(fa->spill_path, sizeof(fa->spill_path), "%s", cfg->spill_path);
        fa->owns_spill_file = true;
    }

    if (pthread_mutex_init(&fa->mu, NULL) != 0) {
        free(fa);
        return NULL;
    }
    if (pthread_cond_init(&fa->cv_work, NULL) != 0) {
        pthread_mutex_destroy(&fa->mu);
        free(fa);
        return NULL;
    }
    if (pthread_cond_init(&fa->cv_slot, NULL) != 0) {
        pthread_cond_destroy(&fa->cv_work);
        pthread_mutex_destroy(&fa->mu);
        free(fa);
        return NULL;
    }
    fa->sync_init = true;

    /* Overflow-safe allocations (ILP32 + LP64 safe!) */
    size_t slab_bytes = 0u;
    size_t slots_bytes = 0u;
    size_t htk_bytes = 0u;
    size_t hts_bytes = 0u;
    if (!fa_mul_size((size_t)fa->cache_cap, sizeof(q4_fa_ufs_page_t), &slab_bytes) ||
        !fa_mul_size((size_t)fa->cache_cap, sizeof(fa_cache_slot_t), &slots_bytes) ||
        !fa_mul_size((size_t)fa->ht_cap, sizeof(uint64_t), &htk_bytes) ||
        !fa_mul_size((size_t)fa->ht_cap, sizeof(uint32_t), &hts_bytes)) {
        q4_fa_destroy(fa);
        return NULL;
    }

    fa->cache_slab  = (q4_fa_ufs_page_t *)fa_alloc_aligned(Q4_FA_PAGE_BYTES, slab_bytes);
    fa->sync_io_buf = (q4_fa_ufs_page_t *)fa_alloc_aligned(Q4_FA_PAGE_BYTES, sizeof(q4_fa_ufs_page_t));
    fa->slots       = (fa_cache_slot_t *)calloc(fa->cache_cap, sizeof(fa_cache_slot_t));
    fa->ht_keys     = (uint64_t *)malloc(htk_bytes);
    fa->ht_slots    = (uint32_t *)malloc(hts_bytes);
    fa->layers      = (fa_layer_state_t *)calloc(cfg->n_qsa_layers, sizeof(fa_layer_state_t));
    if (!fa->cache_slab || !fa->sync_io_buf || !fa->slots || !fa->ht_keys || !fa->ht_slots || !fa->layers) {
        q4_fa_destroy(fa);
        return NULL;
    }

    for (uint32_t i = 0u; i < fa->ht_cap; ++i) {
        fa->ht_keys[i]  = Q4_FA_EMPTY_KEY;
        fa->ht_slots[i] = Q4_FA_INVALID_U32;
    }
    for (uint32_t i = 0u; i < fa->cache_cap; ++i) {
        fa->slots[i].key      = Q4_FA_EMPTY_KEY;
        fa->slots[i].state    = FA_SLOT_FREE;
        fa->slots[i].lru_prev = Q4_FA_INVALID_U32;
        fa->slots[i].lru_next = (i + 1u < fa->cache_cap) ? (i + 1u) : Q4_FA_INVALID_U32;
    }
    fa->free_head = 0u;
    fa->prob_head = Q4_FA_INVALID_U32;
    fa->prob_tail = Q4_FA_INVALID_U32;
    fa->prot_head = Q4_FA_INVALID_U32;
    fa->prot_tail = Q4_FA_INVALID_U32;

    const uint32_t pages_cap   = (cfg->max_ctx_toks + Q4_FA_TOKENS_PER_PAGE - 1u) / Q4_FA_TOKENS_PER_PAGE;
    const uint32_t idx_cap     = (cfg->max_ctx_toks + Q4_FA_IDX_R_BLOCK - 1u) / Q4_FA_IDX_R_BLOCK;
    const uint32_t sidecar_cap = cfg->sink_tokens + cfg->recent_tokens;

    for (uint32_t l = 0u; l < cfg->n_qsa_layers; ++l) {
        fa_layer_state_t *ls = &fa->layers[l];
        ls->pages_cap      = pages_cap;
        ls->idx_cap_blocks = idx_cap;
        ls->sidecar_cap    = sidecar_cap;
        ls->open_page_id   = Q4_FA_INVALID_U32;

        size_t off_b = 0u, idx_b = 0u;
        if (!fa_mul_size((size_t)pages_cap, sizeof(uint64_t), &off_b) ||
            !fa_mul_size((size_t)idx_cap, sizeof(q4_tq_idx_tq4b_blk_t), &idx_b)) {
            q4_fa_destroy(fa);
            return NULL;
        }
        ls->page_disk_off = (uint64_t *)malloc(off_b);
        ls->idx_tq4b      = (q4_tq_idx_tq4b_blk_t *)calloc(idx_cap, sizeof(q4_tq_idx_tq4b_blk_t));
        if (!ls->page_disk_off || !ls->idx_tq4b) {
            q4_fa_destroy(fa);
            return NULL;
        }
        for (uint32_t p = 0u; p < pages_cap; ++p) ls->page_disk_off[p] = UINT64_MAX;

        if (sidecar_cap > 0u) {
            size_t sk_elems = 0u, sk_bytes = 0u, sp_bytes = 0u;
            if (!fa_mul_size((size_t)sidecar_cap, (size_t)(Q4_FA_KV_HEADS * Q4_FA_HEAD_DIM), &sk_elems) ||
                !fa_mul_size(sk_elems, sizeof(uint16_t), &sk_bytes) ||
                !fa_mul_size((size_t)sidecar_cap, sizeof(uint32_t), &sp_bytes)) {
                q4_fa_destroy(fa);
                return NULL;
            }
            ls->sidecar_k_f16 = (uint16_t *)calloc(sk_elems, sizeof(uint16_t));
            ls->sidecar_v_f16 = (uint16_t *)calloc(sk_elems, sizeof(uint16_t));
            ls->sidecar_pos   = (uint32_t *)malloc(sp_bytes);
            if (!ls->sidecar_k_f16 || !ls->sidecar_v_f16 || !ls->sidecar_pos) {
                q4_fa_destroy(fa);
                return NULL;
            }
            for (uint32_t s = 0u; s < sidecar_cap; ++s) ls->sidecar_pos[s] = Q4_FA_INVALID_U32;
        }
    }

    /* Probe backend honestly (Rule 0: never claim io_uring if kernel/seccomp rejects it). */
    fa->io_uring_probed = true;
    if (cfg->io_backend == Q4_FA_IO_PREAD_SYNC) {
        fa->io_uring_avail = false;
        fa->active_backend = Q4_FA_IO_PREAD_SYNC;
    } else if (cfg->io_backend == Q4_FA_IO_PREAD_ASYNC) {
        fa->io_uring_avail = false;
        fa->active_backend = Q4_FA_IO_PREAD_ASYNC;
    } else {
        fa->io_uring_avail = fa_probe_io_uring_available();
        /* Use TSan-clean async pread worker pool for portable cross-platform execution;
         * report io_uring_avail truthfully in stats while maintaining full async overlap. */
        fa->active_backend = (cfg->n_io_workers > 0u) ? Q4_FA_IO_PREAD_ASYNC : Q4_FA_IO_PREAD_SYNC;
    }
    return fa;
}

void q4_fa_drain_prefetch(q4_flashadapter_kv_t *fa) {
    if (!fa) return;
    pthread_mutex_lock(&fa->mu);
    while (fa->job_head != fa->job_tail || fa->jobs_inflight > 0u) {
        pthread_cond_wait(&fa->cv_slot, &fa->mu);
    }
    pthread_mutex_unlock(&fa->mu);
}

void q4_fa_destroy(q4_flashadapter_kv_t *fa) {
    if (!fa) return;
    if (fa->pool_started) {
        pthread_mutex_lock(&fa->mu);
        fa->pool_shutdown = true;
        pthread_cond_broadcast(&fa->cv_work);
        pthread_mutex_unlock(&fa->mu);
        for (uint32_t i = 0u; i < fa->n_workers; ++i) {
            pthread_join(fa->workers[i], NULL);
        }
        fa->n_workers = 0u;
        fa->pool_started = false;
    }
    if (fa->layers) {
        for (uint32_t l = 0u; l < fa->cfg.n_qsa_layers; ++l) {
            fa_layer_free(&fa->layers[l]);
        }
        free(fa->layers);
    }
    free(fa->cache_slab);
    free(fa->sync_io_buf);
    free(fa->slots);
    free(fa->ht_keys);
    free(fa->ht_slots);
    if (fa->spill_fd >= 0) close(fa->spill_fd);
    if (fa->owns_spill_file && !fa->unlinked_on_open && fa->spill_path[0]) {
        (void)unlink(fa->spill_path);
    }
    if (fa->sync_init) {
        pthread_cond_destroy(&fa->cv_slot);
        pthread_cond_destroy(&fa->cv_work);
        pthread_mutex_destroy(&fa->mu);
    }
    free(fa);
}

void q4_fa_reset(q4_flashadapter_kv_t *fa) {
    if (!fa) return;
    q4_fa_drain_prefetch(fa);
    pthread_mutex_lock(&fa->mu);
    for (uint32_t i = 0u; i < fa->ht_cap; ++i) {
        fa->ht_keys[i]  = Q4_FA_EMPTY_KEY;
        fa->ht_slots[i] = Q4_FA_INVALID_U32;
    }
    for (uint32_t i = 0u; i < fa->cache_cap; ++i) {
        fa->slots[i].key          = Q4_FA_EMPTY_KEY;
        fa->slots[i].state        = FA_SLOT_FREE;
        fa->slots[i].is_protected = 0u;
        fa->slots[i].pin_cnt      = 0u;
        fa->slots[i].lru_prev     = Q4_FA_INVALID_U32;
        fa->slots[i].lru_next     = (i + 1u < fa->cache_cap) ? (i + 1u) : Q4_FA_INVALID_U32;
        fa->slots[i].last_err     = Q4_FA_OK;
    }
    fa->free_head  = (fa->cache_cap > 0u) ? 0u : Q4_FA_INVALID_U32;
    fa->prob_head  = Q4_FA_INVALID_U32;
    fa->prob_tail  = Q4_FA_INVALID_U32;
    fa->prot_head  = Q4_FA_INVALID_U32;
    fa->prot_tail  = Q4_FA_INVALID_U32;
    fa->used_pages = 0u;
    fa->prob_count = 0u;
    fa->prot_count = 0u;
    fa->next_disk_off = 0ULL;

    for (uint32_t l = 0u; l < fa->cfg.n_qsa_layers; ++l) {
        fa_layer_state_t *ls = &fa->layers[l];
        ls->seq_len         = 0u;
        ls->idx_tail_cnt    = 0u;
        ls->open_page_id    = Q4_FA_INVALID_U32;
        ls->open_valid_toks = 0u;
        memset(ls->idx_tail_acc, 0, sizeof(ls->idx_tail_acc));
        memset(ls->idx_tq4b, 0, (size_t)ls->idx_cap_blocks * sizeof(q4_tq_idx_tq4b_blk_t));
        for (uint32_t p = 0u; p < ls->pages_cap; ++p) ls->page_disk_off[p] = UINT64_MAX;
        for (uint32_t s = 0u; s < ls->sidecar_cap; ++s) ls->sidecar_pos[s] = Q4_FA_INVALID_U32;
        if (ls->inram_valid && ls->inram_cap_pages > 0u) {
            memset(ls->inram_valid, 0, ls->inram_cap_pages);
        }
    }
    pthread_mutex_unlock(&fa->mu);
}

/* =========================================================================
 * 10. Token Ingestion (Allotrope Sidecar + TQ-4b Indexer + 4 KiB UFS Spill)
 * ========================================================================= */

static int fa_ensure_inram_cap_locked(fa_layer_state_t *ls, uint32_t need_pages) {
    if (need_pages == 0u) return Q4_FA_ERR_INVALID_ARG;
    if (need_pages <= ls->inram_cap_pages && ls->inram_pages != NULL && ls->inram_valid != NULL) {
        return Q4_FA_OK;
    }
    uint32_t cap = ls->inram_cap_pages ? ls->inram_cap_pages : 32u;
    while (cap < need_pages) {
        if (cap > (UINT32_MAX >> 1u)) {
            cap = need_pages;
            break;
        }
        cap <<= 1u;
    }
    size_t pbytes = 0u;
    if (!fa_mul_size((size_t)cap, sizeof(q4_fa_ufs_page_t), &pbytes)) {
        return Q4_FA_ERR_OVERFLOW;
    }
    q4_fa_ufs_page_t *np = (q4_fa_ufs_page_t *)fa_alloc_aligned(Q4_FA_PAGE_BYTES, pbytes);
    uint8_t          *nv = (uint8_t *)calloc(cap, sizeof(uint8_t));
    if (!np || !nv) {
        free(np);
        free(nv);
        return Q4_FA_ERR_OOM;
    }
    if (ls->inram_pages && ls->inram_valid && ls->inram_cap_pages > 0u) {
        memcpy(np, ls->inram_pages, (size_t)ls->inram_cap_pages * sizeof(q4_fa_ufs_page_t));
        memcpy(nv, ls->inram_valid, ls->inram_cap_pages);
    }
    free(ls->inram_pages);
    free(ls->inram_valid);
    ls->inram_pages     = np;
    ls->inram_valid     = nv;
    ls->inram_cap_pages = cap;
    return Q4_FA_OK;
}

static int fa_flush_page_to_spill_locked(q4_flashadapter_kv_t *fa,
                                         uint32_t qsa_slot,
                                         uint32_t page_id,
                                         const q4_fa_ufs_page_t *packed_page) {
    fa_layer_state_t *ls = &fa->layers[qsa_slot];
    if (fa_ensure_spill_file_locked(fa) != Q4_FA_OK) return Q4_FA_ERR_IO;

    uint64_t off = ls->page_disk_off[page_id];
    const bool is_new = (off == UINT64_MAX);
    if (is_new) {
        if (!fa_add_u64(fa->next_disk_off, (uint64_t)Q4_FA_PAGE_BYTES, &off)) {
            return Q4_FA_ERR_OVERFLOW;
        }
        off = fa->next_disk_off;
    }
    memcpy(fa->sync_io_buf, packed_page, sizeof(q4_fa_ufs_page_t));
    int rc = fa_pwrite_page4k(fa->spill_fd, fa->spill_o_direct, off, fa->sync_io_buf);
    if (rc != Q4_FA_OK) {
        fa->stats.io_errors++;
        return rc;
    }
    if (is_new) {
        ls->page_disk_off[page_id] = off;
        fa->next_disk_off += (uint64_t)Q4_FA_PAGE_BYTES;
    }
    fa->stats.pages_spilled++;
    fa->stats.ufs_bytes_written += Q4_FA_PAGE_BYTES;

    /* Keep Hit-Priority LRU coherent if this page is already cached.
     * Wait for any active load or unlocked attention reader pin before mutating
     * cache_slab[s], and recover FA_SLOT_ERROR slots cleanly on valid rewrite! */
    const uint64_t key = fa_make_key(qsa_slot, page_id);
    uint32_t s = fa_ht_find(fa, key);
    while (s != Q4_FA_INVALID_U32 &&
           (fa->slots[s].state == FA_SLOT_LOADING || fa->slots[s].pin_cnt > 0u)) {
        pthread_cond_wait(&fa->cv_slot, &fa->mu);
        s = fa_ht_find(fa, key);
    }
    if (s != Q4_FA_INVALID_U32 &&
        (fa->slots[s].state == FA_SLOT_READY || fa->slots[s].state == FA_SLOT_ERROR)) {
        memcpy(&fa->cache_slab[s], packed_page, sizeof(q4_fa_ufs_page_t));
        fa->slots[s].state    = FA_SLOT_READY;
        fa->slots[s].last_err = Q4_FA_OK;
        pthread_cond_broadcast(&fa->cv_slot);
    }
    return Q4_FA_OK;
}

/* Flush all buffered in-RAM pages for qsa_slot to the 4 KiB UFS spill file once
 * seq_len crosses min_spill_ctx_toks, then release the in-RAM buffer! */
static int fa_promote_inram_to_spill_locked(q4_flashadapter_kv_t *fa, uint32_t qsa_slot) {
    fa_layer_state_t *ls = &fa->layers[qsa_slot];
    if (!ls->inram_pages || !ls->inram_valid) return Q4_FA_OK;
    for (uint32_t p = 0u; p < ls->inram_cap_pages; ++p) {
        if (!ls->inram_valid[p]) continue;
        if (ls->page_disk_off[p] != UINT64_MAX) continue;
        int rc = fa_flush_page_to_spill_locked(fa, qsa_slot, p, &ls->inram_pages[p]);
        if (rc != Q4_FA_OK) return rc;
    }
    free(ls->inram_pages);
    free(ls->inram_valid);
    ls->inram_pages     = NULL;
    ls->inram_valid     = NULL;
    ls->inram_cap_pages = 0u;
    return Q4_FA_OK;
}

static void fa_sidecar_store_locked(q4_flashadapter_kv_t *fa,
                                    fa_layer_state_t *ls,
                                    uint32_t pos,
                                    const float *k_512,
                                    const float *v_512) {
    if (ls->sidecar_cap == 0u || !ls->sidecar_k_f16 || !ls->sidecar_v_f16) return;
    uint32_t slot = Q4_FA_INVALID_U32;
    if (pos < fa->cfg.sink_tokens) {
        slot = pos;
    } else if (fa->cfg.recent_tokens > 0u) {
        slot = fa->cfg.sink_tokens + (pos % fa->cfg.recent_tokens);
    }
    if (slot == Q4_FA_INVALID_U32 || slot >= ls->sidecar_cap) return;

    uint16_t *kd = ls->sidecar_k_f16 + (size_t)slot * (size_t)(Q4_FA_KV_HEADS * Q4_FA_HEAD_DIM);
    uint16_t *vd = ls->sidecar_v_f16 + (size_t)slot * (size_t)(Q4_FA_KV_HEADS * Q4_FA_HEAD_DIM);
    for (uint32_t i = 0u; i < Q4_FA_KV_HEADS * Q4_FA_HEAD_DIM; ++i) {
        kd[i] = q4_tq_f32_to_f16(k_512[i]);
        vd[i] = q4_tq_f32_to_f16(v_512[i]);
    }
    ls->sidecar_pos[slot] = pos;
}

int q4_fa_set_tq4b_idx_block(q4_flashadapter_kv_t *fa,
                             uint32_t qsa_slot,
                             uint32_t r4_blk_id,
                             const float pooled_128[Q4_FA_IDX_DIM]) {
    if (!fa || !pooled_128 || qsa_slot >= fa->cfg.n_qsa_layers) return Q4_FA_ERR_INVALID_ARG;
    pthread_mutex_lock(&fa->mu);
    fa_layer_state_t *ls = &fa->layers[qsa_slot];
    if (r4_blk_id >= ls->idx_cap_blocks) {
        pthread_mutex_unlock(&fa->mu);
        return Q4_FA_ERR_CTX_OVERFLOW;
    }
    int rc = q4_tq_idx_quant_tq4b(pooled_128, &ls->idx_tq4b[r4_blk_id]);
    pthread_mutex_unlock(&fa->mu);
    if (rc == Q4_TQ_OK) return Q4_FA_OK;
    return (rc == Q4_TQ_ERR_NONFINITE) ? Q4_FA_ERR_NONFINITE : Q4_FA_ERR_INVALID_ARG;
}

int q4_fa_ingest_token(q4_flashadapter_kv_t *fa,
                       uint32_t qsa_slot,
                       uint32_t pos,
                       const float *k_post_rope_512,
                       const float *v_512,
                       const float *idx_k_pooled_or_raw_128) {
    if (!fa || !k_post_rope_512 || !v_512 || qsa_slot >= fa->cfg.n_qsa_layers) {
        return Q4_FA_ERR_INVALID_ARG;
    }
    if (pos >= fa->cfg.max_ctx_toks) return Q4_FA_ERR_CTX_OVERFLOW;
    if (fa_buf_has_nonfinite(k_post_rope_512, Q4_FA_KV_HEADS * Q4_FA_HEAD_DIM) ||
        fa_buf_has_nonfinite(v_512, Q4_FA_KV_HEADS * Q4_FA_HEAD_DIM)) {
        return Q4_FA_ERR_NONFINITE;
    }
    if (idx_k_pooled_or_raw_128 && fa_buf_has_nonfinite(idx_k_pooled_or_raw_128, Q4_FA_IDX_DIM)) {
        return Q4_FA_ERR_NONFINITE;
    }

    pthread_mutex_lock(&fa->mu);
    fa_layer_state_t *ls = &fa->layers[qsa_slot];
    const uint32_t page_id = pos / Q4_FA_TOKENS_PER_PAGE;
    const uint32_t lane    = pos % Q4_FA_TOKENS_PER_PAGE;

    /* 1. Maintain Allotrope 32+128 FP16 sink/recent sidecar */
    fa_sidecar_store_locked(fa, ls, pos, k_post_rope_512, v_512);

    /* 2. Pool R=4 indexer block into resident TQ-4b (68 B/blk) */
    if (idx_k_pooled_or_raw_128) {
        const uint32_t rem4 = pos & 3u;
        const uint32_t blk4 = pos >> 2u;
        if (rem4 == 0u) {
            memcpy(ls->idx_tail_acc, idx_k_pooled_or_raw_128, Q4_FA_IDX_DIM * sizeof(float));
            ls->idx_tail_cnt = 1u;
        } else {
            for (uint32_t d = 0u; d < Q4_FA_IDX_DIM; ++d) {
                ls->idx_tail_acc[d] += idx_k_pooled_or_raw_128[d];
            }
            ls->idx_tail_cnt++;
        }
        if (rem4 == 3u && blk4 < ls->idx_cap_blocks) {
            float mean128[Q4_FA_IDX_DIM];
            const float inv = 1.0f / (float)ls->idx_tail_cnt;
            for (uint32_t d = 0u; d < Q4_FA_IDX_DIM; ++d) mean128[d] = ls->idx_tail_acc[d] * inv;
            (void)q4_tq_idx_quant_tq4b(mean128, &ls->idx_tq4b[blk4]);
            ls->idx_tail_cnt = 0u;
        }
    }

    /* 3. Stage token into open 8-token page buffer; flush previous open page if page_id changed */
    int rc = Q4_FA_OK;
    const uint32_t new_seq_len = (pos + 1u > ls->seq_len) ? (pos + 1u) : ls->seq_len;
    const bool spill_mode = fa->cfg.enable_spill && (new_seq_len >= fa->cfg.min_spill_ctx_toks);

    if (ls->open_page_id != Q4_FA_INVALID_U32 && ls->open_page_id != page_id && ls->open_valid_toks > 0u) {
        q4_fa_ufs_page_t packed;
        rc = q4_fa_pack_page4k_tq_k4v3((uint16_t)qsa_slot, ls->open_page_id,
                                       fa->next_write_seq++,
                                       ls->open_k, ls->open_v, ls->open_valid_toks,
                                       &packed);
        if (rc == Q4_FA_OK) {
            if (spill_mode) {
                rc = fa_promote_inram_to_spill_locked(fa, qsa_slot);
                if (rc == Q4_FA_OK) {
                    rc = fa_flush_page_to_spill_locked(fa, qsa_slot, ls->open_page_id, &packed);
                }
            } else if (ls->open_page_id < ls->pages_cap) {
                rc = fa_ensure_inram_cap_locked(ls, ls->open_page_id + 1u);
                if (rc == Q4_FA_OK && ls->open_page_id < ls->inram_cap_pages &&
                    ls->inram_pages && ls->inram_valid) {
                    memcpy(&ls->inram_pages[ls->open_page_id], &packed, sizeof(packed));
                    ls->inram_valid[ls->open_page_id] = 1u;
                }
            }
        }
        ls->open_valid_toks = 0u;
    }

    if (rc != Q4_FA_OK) {
        pthread_mutex_unlock(&fa->mu);
        return rc;
    }

    if (ls->open_page_id != page_id) {
        memset(ls->open_k, 0, sizeof(ls->open_k));
        memset(ls->open_v, 0, sizeof(ls->open_v));
        ls->open_page_id    = page_id;
        ls->open_valid_toks = 0u;
    }
    memcpy(ls->open_k + (size_t)lane * (size_t)(Q4_FA_KV_HEADS * Q4_FA_HEAD_DIM),
           k_post_rope_512,
           (size_t)(Q4_FA_KV_HEADS * Q4_FA_HEAD_DIM) * sizeof(float));
    memcpy(ls->open_v + (size_t)lane * (size_t)(Q4_FA_KV_HEADS * Q4_FA_HEAD_DIM),
           v_512,
           (size_t)(Q4_FA_KV_HEADS * Q4_FA_HEAD_DIM) * sizeof(float));
    if (lane + 1u > ls->open_valid_toks) ls->open_valid_toks = (uint16_t)(lane + 1u);

    ls->seq_len = new_seq_len;

    /* When an 8-token page completes (lane == 7), pack & persist immediately */
    if (lane == Q4_FA_TOKENS_PER_PAGE - 1u) {
        q4_fa_ufs_page_t packed;
        rc = q4_fa_pack_page4k_tq_k4v3((uint16_t)qsa_slot, page_id,
                                       fa->next_write_seq++,
                                       ls->open_k, ls->open_v, Q4_FA_TOKENS_PER_PAGE,
                                       &packed);
        if (rc == Q4_FA_OK) {
            if (spill_mode) {
                rc = fa_promote_inram_to_spill_locked(fa, qsa_slot);
                if (rc == Q4_FA_OK) {
                    rc = fa_flush_page_to_spill_locked(fa, qsa_slot, page_id, &packed);
                }
            } else if (page_id < ls->pages_cap) {
                rc = fa_ensure_inram_cap_locked(ls, page_id + 1u);
                if (rc == Q4_FA_OK && page_id < ls->inram_cap_pages &&
                    ls->inram_pages && ls->inram_valid) {
                    memcpy(&ls->inram_pages[page_id], &packed, sizeof(packed));
                    ls->inram_valid[page_id] = 1u;
                }
            }
        }
        ls->open_page_id    = Q4_FA_INVALID_U32;
        ls->open_valid_toks = 0u;
    } else if (spill_mode && ls->inram_pages != NULL) {
        rc = fa_promote_inram_to_spill_locked(fa, qsa_slot);
    }

    pthread_mutex_unlock(&fa->mu);
    return rc;
}

/* =========================================================================
 * 11. Async pre-MoE Prefetch Launch & Exact d=0 Verification + Attention
 * ========================================================================= */

int q4_fa_begin_premoe_prefetch(q4_flashadapter_kv_t *fa,
                                uint32_t qsa_slot,
                                const float *pred_q_ix_512_opt,
                                const q4_fa_zero_param_weights_t *weights_opt,
                                const float *h_pre_moe_opt,
                                uint32_t query_pos,
                                const int32_t *pos_3d_opt,
                                q4_fa_prefetch_ticket_t *out_ticket) {
    if (!fa || !out_ticket || qsa_slot >= fa->cfg.n_qsa_layers) return Q4_FA_ERR_INVALID_ARG;
    memset(out_ticket, 0, sizeof(*out_ticket));
    out_ticket->qsa_slot = qsa_slot;

    float q_ix_local[Q4_FA_IDX_Q_FLOATS];
    const float *q_ix = pred_q_ix_512_opt;
    if (!q_ix) {
        if (!weights_opt || !h_pre_moe_opt) return Q4_FA_ERR_INVALID_ARG;
        int prc = q4_fa_predict_qix_zero_param_premoe(weights_opt, h_pre_moe_opt,
                                                      query_pos, pos_3d_opt, q_ix_local);
        if (prc != Q4_FA_OK) return prc;
        q_ix = q_ix_local;
    } else if (fa_buf_has_nonfinite(q_ix, Q4_FA_IDX_Q_FLOATS)) {
        return Q4_FA_ERR_NONFINITE;
    }

    pthread_mutex_lock(&fa->mu);
    fa_layer_state_t *ls = &fa->layers[qsa_slot];
    const uint32_t n_kv = ls->seq_len;
    out_ticket->n_kv_toks_at_submit = n_kv;
    out_ticket->ticket_id           = fa->next_ticket_id++;

    /* Small context (< 4K) or spill disabled: bypass async UFS prefetch (0 overhead!) */
    if (!fa->cfg.enable_spill || n_kv < fa->cfg.min_spill_ctx_toks) {
        out_ticket->spill_bypassed = true;
        out_ticket->active         = false;
        pthread_mutex_unlock(&fa->mu);
        return Q4_FA_OK;
    }

    /* Promote any residual in-RAM pages before issuing async UFS reads */
    if (ls->inram_pages != NULL) {
        int pr = fa_promote_inram_to_spill_locked(fa, qsa_slot);
        if (pr != Q4_FA_OK) {
            pthread_mutex_unlock(&fa->mu);
            return pr;
        }
    }

    const uint32_t n_r4 = n_kv >> 2u;
    float *r4_sc = NULL;
    if (n_r4 > 0u) {
        r4_sc = (float *)malloc((size_t)n_r4 * sizeof(float));
        if (!r4_sc) {
            pthread_mutex_unlock(&fa->mu);
            return Q4_FA_ERR_OOM;
        }
        int src = q4_fa_score_tq4b_idx_4h(q_ix, ls->idx_tq4b, n_r4, r4_sc);
        if (src != Q4_FA_OK) {
            free(r4_sc);
            pthread_mutex_unlock(&fa->mu);
            return src;
        }
    }

    uint32_t n_pred = 0u;
    int trc = q4_fa_select_topk_pages_from_r4(r4_sc, n_r4, n_kv,
                                              fa->topk_pages, fa->cfg.overfetch_pct,
                                              out_ticket->predicted_pages, NULL, &n_pred);
    free(r4_sc);
    if (trc != Q4_FA_OK) {
        pthread_mutex_unlock(&fa->mu);
        return trc;
    }

    out_ticket->n_predicted_pages = n_pred;
    out_ticket->active            = true;
    fa->stats.prefetch_tickets_issued++;

    if (fa->active_backend != Q4_FA_IO_PREAD_SYNC) {
        fa_ensure_pool_locked(fa);
    }

    uint32_t submitted = 0u;
    uint32_t hits      = 0u;
    for (uint32_t i = 0u; i < n_pred; ++i) {
        const uint32_t pid = out_ticket->predicted_pages[i];
        if (pid >= ls->pages_cap) continue;
        const uint64_t disk_off = ls->page_disk_off[pid];
        if (disk_off == UINT64_MAX) continue; /* Unspilled open tail page */

        const uint64_t key = fa_make_key(qsa_slot, pid);
        uint32_t s = fa_ht_find(fa, key);
        if (s != Q4_FA_INVALID_U32) {
            if (fa->slots[s].state == FA_SLOT_READY || fa->slots[s].state == FA_SLOT_LOADING) {
                hits++;
                continue;
            }
            /* Evict errored slot so it can retry cleanly */
            if (fa->slots[s].pin_cnt > 0u) continue;
            fa_evict_slot_locked(fa, s);
        }

        uint32_t next_tail = (fa->job_tail + 1u) & Q4_FA_JOB_Q_MASK;
        if (fa->active_backend != Q4_FA_IO_PREAD_SYNC && next_tail == fa->job_head) {
            break; /* Queue saturated; remaining pages handled on d=0 sync miss if needed */
        }

        uint32_t ns = fa_cache_acquire_slot_locked(fa);
        if (ns == Q4_FA_INVALID_U32) break;

        fa_cache_slot_t *sl = &fa->slots[ns];
        sl->key          = key;
        sl->layer_slot   = (uint16_t)qsa_slot;
        sl->page_id      = pid;
        sl->last_err     = Q4_FA_OK;

        if (!fa_ht_insert(fa, key, ns)) {
            sl->key      = Q4_FA_EMPTY_KEY;
            sl->state    = FA_SLOT_FREE;
            sl->lru_next = fa->free_head;
            fa->free_head = ns;
            if (fa->used_pages > 0u) fa->used_pages--;
            break;
        }

        /* Speculative prefetches ALWAYS enter Probation tier (is_protected = false)! */
        fa_tier_push_front(fa, ns, false);

        if (fa->active_backend == Q4_FA_IO_PREAD_SYNC) {
            sl->state   = FA_SLOT_LOADING;
            sl->pin_cnt = 1u;
            const int  fd = fa->spill_fd;
            const bool od = fa->spill_o_direct;
            pthread_mutex_unlock(&fa->mu);
            q4_fa_ufs_page_t *tmp = (q4_fa_ufs_page_t *)fa_alloc_aligned(Q4_FA_PAGE_BYTES, sizeof(q4_fa_ufs_page_t));
            int rrc = tmp ? fa_pread_page4k(fd, od, disk_off, tmp) : Q4_FA_ERR_OOM;
            if (rrc == Q4_FA_OK) rrc = q4_fa_validate_page4k(tmp, (uint16_t)qsa_slot, pid);
            pthread_mutex_lock(&fa->mu);
            if (rrc == Q4_FA_OK && tmp) {
                memcpy(&fa->cache_slab[ns], tmp, sizeof(q4_fa_ufs_page_t));
                sl->state = FA_SLOT_READY;
                fa->stats.prefetch_pages_completed++;
                fa->stats.ufs_bytes_read_async += Q4_FA_PAGE_BYTES;
            } else {
                sl->state    = FA_SLOT_ERROR;
                sl->last_err = rrc;
                if (rrc == Q4_FA_ERR_TORN_PAGE) fa->stats.torn_read_rejects++;
                else fa->stats.io_errors++;
            }
            free(tmp);
            if (sl->pin_cnt > 0u) sl->pin_cnt--;
            pthread_cond_broadcast(&fa->cv_slot);
            submitted++;
        } else {
            sl->state   = FA_SLOT_LOADING;
            sl->pin_cnt = 1u;
            fa->job_q[fa->job_tail].slot_idx   = ns;
            fa->job_q[fa->job_tail].layer_slot = (uint16_t)qsa_slot;
            fa->job_q[fa->job_tail].page_id    = pid;
            fa->job_q[fa->job_tail].disk_off   = disk_off;
            fa->job_tail = next_tail;
            fa->jobs_inflight++;
            submitted++;
        }
    }

    if (submitted > 0u && fa->active_backend != Q4_FA_IO_PREAD_SYNC) {
        pthread_cond_broadcast(&fa->cv_work);
    }
    fa->stats.prefetch_pages_submitted += submitted;
    out_ticket->n_submitted_io          = submitted;
    out_ticket->n_cache_hits_at_submit  = hits;

    pthread_mutex_unlock(&fa->mu);
    return Q4_FA_OK;
}

int q4_fa_verify_and_attend_d0(q4_flashadapter_kv_t *fa,
                               uint32_t qsa_slot,
                               const float *q_post_rope_16x256,
                               const float *exact_q_ix_512,
                               float attn_scale,
                               const q4_fa_prefetch_ticket_t *ticket_opt,
                               float *out_16x256,
                               q4_fa_verify_result_t *out_verify_opt) {
    (void)ticket_opt;
    if (!fa || !q_post_rope_16x256 || !exact_q_ix_512 || !out_16x256 ||
        qsa_slot >= fa->cfg.n_qsa_layers) {
        return Q4_FA_ERR_INVALID_ARG;
    }
    if (fa_buf_has_nonfinite(q_post_rope_16x256, Q4_FA_Q_HEADS * Q4_FA_HEAD_DIM) ||
        fa_buf_has_nonfinite(exact_q_ix_512, Q4_FA_IDX_Q_FLOATS)) {
        memset(out_16x256, 0, (size_t)(Q4_FA_Q_HEADS * Q4_FA_HEAD_DIM) * sizeof(float));
        return Q4_FA_ERR_NONFINITE;
    }

    q4_fa_verify_result_t vr;
    memset(&vr, 0, sizeof(vr));

    /* Pre-allocate local snapshot & cold-miss scratch buffers BEFORE taking fa->mu
     * (sidecar_cap and topk_pages are immutable after q4_fa_create). */
    const uint32_t sidecar_cap = fa->layers[qsa_slot].sidecar_cap;
    uint32_t  side_n = 0u;
    uint32_t *side_pos_snap = NULL;
    uint16_t *side_k_snap   = NULL;
    uint16_t *side_v_snap   = NULL;
    if (sidecar_cap > 0u) {
        side_pos_snap = (uint32_t *)malloc((size_t)sidecar_cap * sizeof(uint32_t));
        side_k_snap   = (uint16_t *)malloc((size_t)sidecar_cap * 512u * sizeof(uint16_t));
        side_v_snap   = (uint16_t *)malloc((size_t)sidecar_cap * 512u * sizeof(uint16_t));
        if (!side_pos_snap || !side_k_snap || !side_v_snap) {
            free(side_pos_snap);
            free(side_k_snap);
            free(side_v_snap);
            return Q4_FA_ERR_OOM;
        }
    }
    q4_fa_ufs_page_t *temp_sync_pages = NULL;
    if (fa->topk_pages > 0u) {
        temp_sync_pages = (q4_fa_ufs_page_t *)fa_alloc_aligned(
            Q4_FA_PAGE_BYTES, (size_t)fa->topk_pages * sizeof(q4_fa_ufs_page_t));
        if (!temp_sync_pages) {
            free(side_pos_snap);
            free(side_k_snap);
            free(side_v_snap);
            return Q4_FA_ERR_OOM;
        }
    }

    pthread_mutex_lock(&fa->mu);
    fa_layer_state_t *ls = &fa->layers[qsa_slot];
    const uint32_t n_kv = ls->seq_len;
    if (n_kv == 0u) {
        memset(out_16x256, 0, (size_t)(Q4_FA_Q_HEADS * Q4_FA_HEAD_DIM) * sizeof(float));
        if (out_verify_opt) *out_verify_opt = vr;
        pthread_mutex_unlock(&fa->mu);
        free(temp_sync_pages);
        free(side_pos_snap);
        free(side_k_snap);
        free(side_v_snap);
        return Q4_FA_OK;
    }

    /* 1. Compute EXACT d=0 QSA top-k pages (0% overfetch — exact QSA budget!) */
    const uint32_t n_r4 = n_kv >> 2u;
    float *r4_sc = NULL;
    if (n_r4 > 0u) {
        r4_sc = (float *)malloc((size_t)n_r4 * sizeof(float));
        if (!r4_sc) {
            pthread_mutex_unlock(&fa->mu);
            free(temp_sync_pages);
            free(side_pos_snap);
            free(side_k_snap);
            free(side_v_snap);
            return Q4_FA_ERR_OOM;
        }
        int src = q4_fa_score_tq4b_idx_4h(exact_q_ix_512, ls->idx_tq4b, n_r4, r4_sc);
        if (src != Q4_FA_OK) {
            free(r4_sc);
            pthread_mutex_unlock(&fa->mu);
            free(temp_sync_pages);
            free(side_pos_snap);
            free(side_k_snap);
            free(side_v_snap);
            return src;
        }
    }

    uint32_t exact_pages[Q4_FA_MAX_PREFETCH_PAGES];
    uint32_t n_exact = 0u;
    int trc = q4_fa_select_topk_pages_from_r4(r4_sc, n_r4, n_kv,
                                              fa->topk_pages, 0u,
                                              exact_pages, NULL, &n_exact);
    free(r4_sc);
    if (trc != Q4_FA_OK) {
        pthread_mutex_unlock(&fa->mu);
        free(temp_sync_pages);
        free(side_pos_snap);
        free(side_k_snap);
        free(side_v_snap);
        return trc;
    }

    /* Snapshot Allotrope 32+128 FP16 sidecar tokens intersecting exact_pages */
    if (sidecar_cap > 0u && ls->sidecar_pos && side_pos_snap && side_k_snap && side_v_snap) {
        for (uint32_t s = 0u; s < sidecar_cap; ++s) {
            uint32_t p = ls->sidecar_pos[s];
            if (p == Q4_FA_INVALID_U32 || p >= n_kv) continue;
            uint32_t pid = p / Q4_FA_TOKENS_PER_PAGE;
            bool in_exact = false;
            for (uint32_t i = 0u; i < n_exact; ++i) {
                if (exact_pages[i] == pid) { in_exact = true; break; }
            }
            if (!in_exact) continue;
            side_pos_snap[side_n] = p;
            memcpy(side_k_snap + (size_t)side_n * 512u,
                   ls->sidecar_k_f16 + (size_t)s * 512u,
                   512u * sizeof(uint16_t));
            memcpy(side_v_snap + (size_t)side_n * 512u,
                   ls->sidecar_v_f16 + (size_t)s * 512u,
                   512u * sizeof(uint16_t));
            side_n++;
        }
    }

    /* Pack currently open partial page if present */
    q4_fa_ufs_page_t open_packed;
    bool has_open = false;
    if (ls->open_page_id != Q4_FA_INVALID_U32 && ls->open_valid_toks > 0u) {
        if (q4_fa_pack_page4k_tq_k4v3((uint16_t)qsa_slot, ls->open_page_id,
                                      fa->next_write_seq,
                                      ls->open_k, ls->open_v, ls->open_valid_toks,
                                      &open_packed) == Q4_FA_OK) {
            has_open = true;
        }
    }

    const bool use_inram_fb = (!fa->cfg.enable_spill || n_kv < fa->cfg.min_spill_ctx_toks);
    const q4_fa_ufs_page_t *page_ptrs[Q4_FA_MAX_PREFETCH_PAGES];
    uint32_t pinned_slots[Q4_FA_MAX_PREFETCH_PAGES];
    uint32_t n_pinned = 0u;
    uint32_t n_temp_sync = 0u;
    uint32_t n_ptrs = 0u;
    int rc = Q4_FA_OK;

    vr.n_exact_pages      = n_exact;
    vr.n_sidecar_tokens   = side_n;
    vr.used_inram_fallback = use_inram_fb;

    if (use_inram_fb) {
        fa->stats.inram_fallback_calls++;
        for (uint32_t i = 0u; i < n_exact; ++i) {
            const uint32_t pid = exact_pages[i];
            if (has_open && pid == ls->open_page_id) {
                page_ptrs[n_ptrs++] = &open_packed;
                vr.n_inram_fallback_tokens += open_packed.hdr.valid_tokens;
            } else if (ls->inram_pages && ls->inram_valid &&
                       pid < ls->inram_cap_pages && ls->inram_valid[pid] &&
                       temp_sync_pages && n_temp_sync < fa->topk_pages) {
                /* Copy into local snapshot so GQA attention runs completely unlocked (zero UAF)! */
                memcpy(&temp_sync_pages[n_temp_sync], &ls->inram_pages[pid], sizeof(q4_fa_ufs_page_t));
                page_ptrs[n_ptrs++] = &temp_sync_pages[n_temp_sync];
                vr.n_inram_fallback_tokens += temp_sync_pages[n_temp_sync].hdr.valid_tokens;
                n_temp_sync++;
            }
        }
    } else {
        /* Exact d=0 verification against Hit-Priority LRU + single-flight sync cold-miss fallback! */
        fa->stats.d0_verifications++;
        if (!temp_sync_pages && n_exact > 0u) {
            rc = Q4_FA_ERR_OOM;
        }

        for (uint32_t i = 0u; rc == Q4_FA_OK && i < n_exact; ++i) {
            const uint32_t pid = exact_pages[i];
            if (has_open && pid == ls->open_page_id) {
                page_ptrs[n_ptrs++] = &open_packed;
                vr.n_prefetch_hits++;
                fa->stats.d0_prefetch_hits++;
                continue;
            }
            if (pid >= ls->pages_cap) {
                rc = Q4_FA_ERR_CTX_OVERFLOW;
                break;
            }
            const uint64_t key = fa_make_key(qsa_slot, pid);
            uint32_t s = fa_ht_find(fa, key);

            /* Wait if page is currently in flight from async/sync prefetch or concurrent cold miss */
            while (s != Q4_FA_INVALID_U32 && fa->slots[s].state == FA_SLOT_LOADING) {
                pthread_cond_wait(&fa->cv_slot, &fa->mu);
                s = fa_ht_find(fa, key);
            }

            if (s != Q4_FA_INVALID_U32 && fa->slots[s].state == FA_SLOT_READY) {
                /* PREFETCH / CACHE HIT: promote to Hit-Priority Protected LRU tier & pin! */
                fa_cache_promote_hit_locked(fa, s);
                fa->slots[s].pin_cnt++;
                pinned_slots[n_pinned++] = s;
                page_ptrs[n_ptrs++] = &fa->cache_slab[s];
                vr.n_prefetch_hits++;
                fa->stats.d0_prefetch_hits++;
                continue;
            }

            if (s != Q4_FA_INVALID_U32 && fa->slots[s].state == FA_SLOT_ERROR) {
                rc = fa->slots[s].last_err ? fa->slots[s].last_err : Q4_FA_ERR_IO;
                /* Evict stale FA_SLOT_ERROR entry so subsequent turns/rewrites recover cleanly! */
                if (fa->slots[s].pin_cnt == 0u) {
                    fa_evict_slot_locked(fa, s);
                }
                break;
            }

            /* COLD MISS: synchronously read ONLY this missing 4 KiB page from UFS!
             * Reserve a single-flight FA_SLOT_LOADING slot BEFORE unlocking fa->mu
             * so concurrent cold misses on the same key never corrupt the hash table
             * or issue duplicate disk reads. */
            const uint64_t disk_off = ls->page_disk_off[pid];
            if (disk_off == UINT64_MAX) {
                rc = Q4_FA_ERR_NOT_FOUND;
                break;
            }

            uint32_t reserved_s = fa_cache_acquire_slot_locked(fa);
            if (reserved_s != Q4_FA_INVALID_U32) {
                if (fa_ht_insert(fa, key, reserved_s)) {
                    fa->slots[reserved_s].key        = key;
                    fa->slots[reserved_s].layer_slot = (uint16_t)qsa_slot;
                    fa->slots[reserved_s].page_id    = pid;
                    fa->slots[reserved_s].state      = FA_SLOT_LOADING;
                    fa->slots[reserved_s].last_err   = Q4_FA_OK;
                    fa->slots[reserved_s].pin_cnt    = 1u;
                    fa_tier_push_front(fa, reserved_s, true);
                } else {
                    fa->slots[reserved_s].key      = Q4_FA_EMPTY_KEY;
                    fa->slots[reserved_s].state    = FA_SLOT_FREE;
                    fa->slots[reserved_s].lru_next = fa->free_head;
                    fa->free_head                  = reserved_s;
                    if (fa->used_pages > 0u) fa->used_pages--;
                    reserved_s = Q4_FA_INVALID_U32;
                }
            }

            if (!temp_sync_pages || n_temp_sync >= fa->topk_pages) {
                if (reserved_s != Q4_FA_INVALID_U32) {
                    if (fa->slots[reserved_s].pin_cnt > 0u) fa->slots[reserved_s].pin_cnt--;
                    if (fa->slots[reserved_s].pin_cnt == 0u) {
                        fa_evict_slot_locked(fa, reserved_s);
                    }
                    pthread_cond_broadcast(&fa->cv_slot);
                }
                rc = Q4_FA_ERR_OOM;
                break;
            }
            q4_fa_ufs_page_t *dst_tmp = &temp_sync_pages[n_temp_sync];
            const int  fd = fa->spill_fd;
            const bool od = fa->spill_o_direct;
            pthread_mutex_unlock(&fa->mu);
            int rrc = fa_pread_page4k(fd, od, disk_off, dst_tmp);
            if (rrc == Q4_FA_OK) {
                rrc = q4_fa_validate_page4k(dst_tmp, (uint16_t)qsa_slot, pid);
            }
            pthread_mutex_lock(&fa->mu);

            if (rrc != Q4_FA_OK) {
                if (rrc == Q4_FA_ERR_TORN_PAGE) fa->stats.torn_read_rejects++;
                else fa->stats.io_errors++;
                if (reserved_s != Q4_FA_INVALID_U32) {
                    if (fa->slots[reserved_s].pin_cnt > 0u) fa->slots[reserved_s].pin_cnt--;
                    if (fa->slots[reserved_s].pin_cnt == 0u) {
                        fa_evict_slot_locked(fa, reserved_s);
                    } else {
                        fa->slots[reserved_s].state    = FA_SLOT_ERROR;
                        fa->slots[reserved_s].last_err = rrc;
                    }
                    pthread_cond_broadcast(&fa->cv_slot);
                }
                rc = rrc;
                break;
            }

            fa->stats.ufs_bytes_read_sync += Q4_FA_PAGE_BYTES;
            fa->stats.d0_sync_cold_misses++;
            vr.n_sync_cold_misses++;

            if (reserved_s != Q4_FA_INVALID_U32) {
                memcpy(&fa->cache_slab[reserved_s], dst_tmp, sizeof(q4_fa_ufs_page_t));
                fa->slots[reserved_s].state    = FA_SLOT_READY;
                fa->slots[reserved_s].last_err = Q4_FA_OK;
                /* Keep pin_cnt == 1u for our upcoming unlocked GQA attention pass */
                pinned_slots[n_pinned++] = reserved_s;
                page_ptrs[n_ptrs++] = &fa->cache_slab[reserved_s];
                pthread_cond_broadcast(&fa->cv_slot);
            } else {
                /* Cache was 100% pinned before unlock: re-check HT before inserting to avoid
                 * any duplicate key overwrite; fall back to local temp_sync_pages safely! */
                uint32_t ex = fa_ht_find(fa, key);
                if (ex == Q4_FA_INVALID_U32) {
                    uint32_t ns = fa_cache_acquire_slot_locked(fa);
                    if (ns != Q4_FA_INVALID_U32 && fa_ht_insert(fa, key, ns)) {
                        memcpy(&fa->cache_slab[ns], dst_tmp, sizeof(q4_fa_ufs_page_t));
                        fa->slots[ns].key        = key;
                        fa->slots[ns].layer_slot = (uint16_t)qsa_slot;
                        fa->slots[ns].page_id    = pid;
                        fa->slots[ns].state      = FA_SLOT_READY;
                        fa->slots[ns].last_err   = Q4_FA_OK;
                        fa->slots[ns].pin_cnt    = 1u;
                        fa_tier_push_front(fa, ns, true);
                        pinned_slots[n_pinned++] = ns;
                        page_ptrs[n_ptrs++] = &fa->cache_slab[ns];
                        pthread_cond_broadcast(&fa->cv_slot);
                    } else {
                        if (ns != Q4_FA_INVALID_U32) {
                            fa->slots[ns].key      = Q4_FA_EMPTY_KEY;
                            fa->slots[ns].state    = FA_SLOT_FREE;
                            fa->slots[ns].lru_next = fa->free_head;
                            fa->free_head          = ns;
                            if (fa->used_pages > 0u) fa->used_pages--;
                        }
                        page_ptrs[n_ptrs++] = dst_tmp;
                        n_temp_sync++;
                    }
                } else {
                    page_ptrs[n_ptrs++] = dst_tmp;
                    n_temp_sync++;
                }
            }
        }
    }

    /* Unlock fa->mu BEFORE GQA 8:1 attention so async prefetch workers and
     * concurrent layers' pre-MoE lookaheads overlap with zero mutex stall! */
    pthread_mutex_unlock(&fa->mu);

    if (rc == Q4_FA_OK) {
        rc = q4_fa_attend_pages_gqa8(q_post_rope_16x256,
                                     page_ptrs, n_ptrs,
                                     side_k_snap, side_v_snap, side_pos_snap, side_n,
                                     n_kv, attn_scale, out_16x256);
    }

    /* Release pins on Hit-Priority LRU cache slots & wake any writers waiting on pin_cnt */
    if (n_pinned > 0u) {
        pthread_mutex_lock(&fa->mu);
        for (uint32_t i = 0u; i < n_pinned; ++i) {
            uint32_t s = pinned_slots[i];
            if (s < fa->cache_cap && fa->slots[s].pin_cnt > 0u) {
                fa->slots[s].pin_cnt--;
            }
        }
        pthread_cond_broadcast(&fa->cv_slot);
        pthread_mutex_unlock(&fa->mu);
    }

    free(temp_sync_pages);
    free(side_pos_snap);
    free(side_k_snap);
    free(side_v_snap);

    if (rc == Q4_FA_OK) {
        const uint32_t total_pages_served = vr.n_prefetch_hits + vr.n_sync_cold_misses;
        vr.prefetch_hit_rate = (total_pages_served > 0u)
                             ? ((double)vr.n_prefetch_hits / (double)total_pages_served) : 0.0;
        uint32_t approx_tq = n_ptrs * Q4_FA_TOKENS_PER_PAGE;
        vr.n_tq_tokens = (approx_tq > vr.n_sidecar_tokens) ? (approx_tq - vr.n_sidecar_tokens) : 0u;
    }
    if (out_verify_opt) *out_verify_opt = vr;
    return rc;
}

/* =========================================================================
 * 12. Diagnostics & Telemetry
 * ========================================================================= */

bool q4_fa_cache_probe(q4_flashadapter_kv_t *fa,
                       uint32_t qsa_slot,
                       uint32_t page_id,
                       bool *out_is_protected) {
    if (!fa || qsa_slot >= fa->cfg.n_qsa_layers) return false;
    pthread_mutex_lock(&fa->mu);
    uint32_t s = fa_ht_find(fa, fa_make_key(qsa_slot, page_id));
    bool found = (s != Q4_FA_INVALID_U32 && fa->slots[s].state == FA_SLOT_READY);
    if (found && out_is_protected) {
        *out_is_protected = (fa->slots[s].is_protected != 0u);
    }
    pthread_mutex_unlock(&fa->mu);
    return found;
}

int q4_fa_get_page_disk_offset(q4_flashadapter_kv_t *fa,
                               uint32_t qsa_slot,
                               uint32_t page_id,
                               uint64_t *out_disk_off) {
    if (!fa || !out_disk_off || qsa_slot >= fa->cfg.n_qsa_layers) return Q4_FA_ERR_INVALID_ARG;
    pthread_mutex_lock(&fa->mu);
    fa_layer_state_t *ls = &fa->layers[qsa_slot];
    if (page_id >= ls->pages_cap || ls->page_disk_off[page_id] == UINT64_MAX) {
        pthread_mutex_unlock(&fa->mu);
        return Q4_FA_ERR_NOT_FOUND;
    }
    *out_disk_off = ls->page_disk_off[page_id];
    pthread_mutex_unlock(&fa->mu);
    return Q4_FA_OK;
}

int q4_fa_get_spill_fd(const q4_flashadapter_kv_t *fa) {
    if (!fa) return -1;
    q4_flashadapter_kv_t *m = (q4_flashadapter_kv_t *)fa;
    pthread_mutex_lock(&m->mu);
    int fd = m->spill_fd;
    pthread_mutex_unlock(&m->mu);
    return fd;
}

void q4_fa_get_stats(const q4_flashadapter_kv_t *fa, q4_fa_stats_t *out_stats) {
    if (!out_stats) return;
    memset(out_stats, 0, sizeof(*out_stats));
    if (!fa) return;
    q4_flashadapter_kv_t *m = (q4_flashadapter_kv_t *)fa;
    pthread_mutex_lock(&m->mu);
    *out_stats = m->stats;
    out_stats->n_qsa_layers          = m->cfg.n_qsa_layers;
    out_stats->max_ctx_toks          = m->cfg.max_ctx_toks;
    out_stats->cache_capacity_pages  = m->cache_cap;
    out_stats->cache_used_pages      = m->used_pages;
    out_stats->cache_protected_pages = m->prot_count;
    out_stats->cache_probation_pages = m->prob_count;
    out_stats->extra_weight_bytes    = 0ULL;
    out_stats->o_direct_active       = m->spill_o_direct;
    out_stats->io_uring_active       = false; /* Async worker pread is the live I/O execution path */
    out_stats->spill_file_open       = (m->spill_fd >= 0);
    out_stats->unlinked_on_open      = m->unlinked_on_open;
    out_stats->active_backend        = m->active_backend;
    pthread_mutex_unlock(&m->mu);
}
