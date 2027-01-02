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
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define Q4_FA_USE_ARM64_NEON 1
#else
#define Q4_FA_USE_ARM64_NEON 0
#endif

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
#ifndef O_CLOEXEC
#define O_CLOEXEC 0
#endif
#ifndef O_DIRECTORY
#define O_DIRECTORY 0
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

static inline bool fa_add_size(size_t a, size_t b, size_t *out) {
    if (b > SIZE_MAX - a) return false;
    *out = a + b;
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

static inline bool fa_f64_nonfinite(double x) {
    uint64_t u = 0ULL;
    memcpy(&u, &x, sizeof(u));
    return ((u & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL);
}

static inline bool fa_buf_has_nonfinite(const float *x, uint32_t n) {
    for (uint32_t i = 0u; i < n; ++i) {
        if (fa_f32_nonfinite(x[i])) return true;
    }
    return false;
}

static inline bool fa_f64_buf_has_nonfinite(const double *x, uint32_t n) {
    for (uint32_t i = 0u; i < n; ++i) {
        if (fa_f64_nonfinite(x[i])) return true;
    }
    return false;
}

static inline bool fa_bitmap_get(const uint8_t *bm, uint32_t idx) {
    return ((bm[idx >> 3u] >> (idx & 7u)) & 1u) != 0u;
}

static inline void fa_bitmap_set(uint8_t *bm, uint32_t idx) {
    bm[idx >> 3u] |= (uint8_t)(1u << (idx & 7u));
}

#if !Q4_FA_USE_ARM64_NEON
static inline uint32_t fa_popcnt64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_popcountll(x);
#else
    x = x - ((x >> 1u) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2u) & 0x3333333333333333ULL);
    x = (x + (x >> 4u)) & 0x0F0F0F0F0F0F0F0FULL;
    return (uint32_t)((x * 0x0101010101010101ULL) >> 56u);
#endif
}
#endif

static inline uint32_t fa_xnor128_popcnt_u64(const uint64_t a[2], const uint64_t b[2]) {
#if Q4_FA_USE_ARM64_NEON
    uint8x16_t va    = vld1q_u8((const uint8_t *)a);
    uint8x16_t vb    = vld1q_u8((const uint8_t *)b);
    uint8x16_t vxnor = vmvnq_u8(veorq_u8(va, vb));
    return (uint32_t)vaddlvq_u8(vcntq_u8(vxnor));
#else
    return fa_popcnt64(~(a[0] ^ b[0])) + fa_popcnt64(~(a[1] ^ b[1]));
#endif
}

static inline uint32_t fa_xnor256_popcnt_u64(const uint64_t a[4], const uint64_t b[4]) {
#if Q4_FA_USE_ARM64_NEON
    uint8x16_t va0 = vld1q_u8((const uint8_t *)&a[0]);
    uint8x16_t vb0 = vld1q_u8((const uint8_t *)&b[0]);
    uint8x16_t va1 = vld1q_u8((const uint8_t *)&a[2]);
    uint8x16_t vb1 = vld1q_u8((const uint8_t *)&b[2]);
    uint8x16_t c0  = vcntq_u8(vmvnq_u8(veorq_u8(va0, vb0)));
    uint8x16_t c1  = vcntq_u8(vmvnq_u8(veorq_u8(va1, vb1)));
    return (uint32_t)vaddlvq_u8(vaddq_u8(c0, c1));
#else
    return fa_popcnt64(~(a[0] ^ b[0])) +
           fa_popcnt64(~(a[1] ^ b[1])) +
           fa_popcnt64(~(a[2] ^ b[2])) +
           fa_popcnt64(~(a[3] ^ b[3]));
#endif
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
    if (!heap || !hsz || k_cap == 0u) return;
    uint32_t n = *hsz;
    if (n > k_cap) n = k_cap;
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

int q4_fa_attend_pages_gqa_ex(const float *q_post_rope_qhx256,
                              uint32_t q_heads,
                              uint32_t kv_heads,
                              const q4_fa_ufs_page_t *const *pages,
                              uint32_t n_pages,
                              const uint16_t *sidecar_k_f16,
                              const uint16_t *sidecar_v_f16,
                              const uint32_t *sidecar_pos,
                              uint32_t n_sidecar_toks,
                              uint32_t max_visible_tok,
                              float attn_scale,
                              float *out_qhx256) {
    if (!q_post_rope_qhx256 || !out_qhx256) return Q4_FA_ERR_INVALID_ARG;
    if (q_heads == 0u || kv_heads == 0u || kv_heads > Q4_FA_KV_HEADS ||
        (q_heads % kv_heads) != 0u || (q_heads / kv_heads) > Q4_FA_MAX_GQA_RATIO) {
        return Q4_FA_ERR_INVALID_ARG;
    }
    if (q_heads == Q4_FA_Q_HEADS && kv_heads == Q4_FA_KV_HEADS) {
        return q4_fa_attend_pages_gqa8(q_post_rope_qhx256, pages, n_pages,
                                       sidecar_k_f16, sidecar_v_f16, sidecar_pos,
                                       n_sidecar_toks, max_visible_tok, attn_scale,
                                       out_qhx256);
    }
    if (n_pages > 0u && !pages) return Q4_FA_ERR_INVALID_ARG;
    if (n_sidecar_toks > 0u && (!sidecar_k_f16 || !sidecar_v_f16 || !sidecar_pos)) {
        return Q4_FA_ERR_INVALID_ARG;
    }
    if (fa_f32_nonfinite(attn_scale) || attn_scale <= 0.0f) return Q4_FA_ERR_INVALID_ARG;
    if (fa_buf_has_nonfinite(q_post_rope_qhx256, q_heads * Q4_FA_HEAD_DIM)) {
        return Q4_FA_ERR_NONFINITE;
    }

    const uint32_t q_per_kv = q_heads / kv_heads;
    /* Process in batches of up to 8 Q heads per KV head using exact GQA8 kernel or
     * direct online softmax over dequantized pages + FP16 sidecar (supports 16:1 GQA!). */
    for (uint32_t qh = 0u; qh < q_heads; ++qh) {
        const uint32_t kvh = qh / q_per_kv;
        const float *qv    = q_post_rope_qhx256 + (size_t)qh * Q4_FA_HEAD_DIM;
        float       *ov    = out_qhx256 + (size_t)qh * Q4_FA_HEAD_DIM;

        double m = -DBL_MAX;
        double l = 0.0;
        double acc[Q4_FA_HEAD_DIM];
        memset(acc, 0, sizeof(acc));

        float k_dec[Q4_FA_HEAD_DIM];
        float v_dec[Q4_FA_HEAD_DIM];
        for (uint32_t pi = 0u; pi < n_pages; ++pi) {
            const q4_fa_ufs_page_t *pg = pages[pi];
            if (!pg) return Q4_FA_ERR_INVALID_ARG;
            const uint32_t base_pos = pg->hdr.page_id * Q4_FA_TOKENS_PER_PAGE;
            const uint32_t n_valid  = pg->hdr.valid_tokens;
            for (uint32_t t = 0u; t < n_valid && t < Q4_FA_TOKENS_PER_PAGE; ++t) {
                const uint32_t pos = base_pos + t;
                if (pos >= max_visible_tok) continue;
                bool dup_side = false;
                for (uint32_t s = 0u; s < n_sidecar_toks; ++s) {
                    if (sidecar_pos[s] == pos) { dup_side = true; break; }
                }
                if (dup_side) continue;
                if (q4_tq_dequant_k4_head(&pg->tokens[t].k[kvh], k_dec) != Q4_TQ_OK ||
                    q4_tq_dequant_v3_head(&pg->tokens[t].v[kvh], v_dec) != Q4_TQ_OK) {
                    return Q4_FA_ERR_TORN_PAGE;
                }
                double dot = 0.0;
                for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) dot += (double)qv[d] * (double)k_dec[d];
                const double sc = dot * (double)attn_scale;
                if (sc > m) {
                    const double rs = (l > 0.0) ? exp(m - sc) : 0.0;
                    l = l * rs + 1.0;
                    for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) acc[d] = acc[d] * rs + (double)v_dec[d];
                    m = sc;
                } else {
                    const double w = exp(sc - m);
                    l += w;
                    for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) acc[d] += w * (double)v_dec[d];
                }
            }
        }
        for (uint32_t s = 0u; s < n_sidecar_toks; ++s) {
            if (sidecar_pos[s] >= max_visible_tok) continue;
            const uint16_t *ks = sidecar_k_f16 + ((size_t)s * (size_t)kv_heads + (size_t)kvh) * Q4_FA_HEAD_DIM;
            const uint16_t *vs = sidecar_v_f16 + ((size_t)s * (size_t)kv_heads + (size_t)kvh) * Q4_FA_HEAD_DIM;
            double dot = 0.0;
            for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) {
                const float kf = q4_tq_f16_to_f32(ks[d]);
                v_dec[d]       = q4_tq_f16_to_f32(vs[d]);
                dot += (double)qv[d] * (double)kf;
            }
            const double sc = dot * (double)attn_scale;
            if (sc > m) {
                const double rs = (l > 0.0) ? exp(m - sc) : 0.0;
                l = l * rs + 1.0;
                for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) acc[d] = acc[d] * rs + (double)v_dec[d];
                m = sc;
            } else {
                const double w = exp(sc - m);
                l += w;
                for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) acc[d] += w * (double)v_dec[d];
            }
        }
        const double inv_l = (l > 0.0) ? (1.0 / l) : 0.0;
        for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) ov[d] = (float)(acc[d] * inv_l);
    }
    return Q4_FA_OK;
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
    return q4_fa_attend_pages_gqa8_with_residual(q_post_rope_16x256,
                                                 pages, n_pages,
                                                 sidecar_k_f16, sidecar_v_f16,
                                                 sidecar_pos, n_sidecar_toks,
                                                 NULL, 0u,
                                                 NULL, 0.0f,
                                                 max_visible_tok, attn_scale,
                                                 out_16x256, NULL);
}

int q4_fa_attend_pages_gqa8_with_residual(const float *q_post_rope_16x256,
                                          const q4_fa_ufs_page_t *const *pages,
                                          uint32_t n_pages,
                                          const uint16_t *sidecar_k_f16,
                                          const uint16_t *sidecar_v_f16,
                                          const uint32_t *sidecar_pos,
                                          uint32_t n_sidecar_toks,
                                          const q4_fa_res_moment_t *res_regions,
                                          uint32_t n_res_regions,
                                          const float *eta_per_head_16_opt,
                                          float eta_default,
                                          uint32_t max_visible_tok,
                                          float attn_scale,
                                          float *out_16x256,
                                          float *out_res_mass_16_opt) {
    if (!q_post_rope_16x256 || !out_16x256) return Q4_FA_ERR_INVALID_ARG;
    if (n_pages > 0u && !pages) return Q4_FA_ERR_INVALID_ARG;
    if (n_sidecar_toks > 0u && (!sidecar_k_f16 || !sidecar_v_f16 || !sidecar_pos)) {
        return Q4_FA_ERR_INVALID_ARG;
    }
    if (n_res_regions > 0u && !res_regions) return Q4_FA_ERR_INVALID_ARG;
    if (fa_f32_nonfinite(eta_default) || eta_default < 0.0f || eta_default > 1.0f) {
        memset(out_16x256, 0, (size_t)(Q4_FA_Q_HEADS * Q4_FA_HEAD_DIM) * sizeof(float));
        return Q4_FA_ERR_INVALID_ARG;
    }
    if (eta_per_head_16_opt) {
        for (uint32_t h = 0u; h < Q4_FA_Q_HEADS; ++h) {
            float eh = eta_per_head_16_opt[h];
            if (fa_f32_nonfinite(eh) || eh < 0.0f || eh > 1.0f) {
                memset(out_16x256, 0, (size_t)(Q4_FA_Q_HEADS * Q4_FA_HEAD_DIM) * sizeof(float));
                return Q4_FA_ERR_INVALID_ARG;
            }
        }
    }
    if (fa_f32_nonfinite(attn_scale)) {
        memset(out_16x256, 0, (size_t)(Q4_FA_Q_HEADS * Q4_FA_HEAD_DIM) * sizeof(float));
        return Q4_FA_ERR_NONFINITE;
    }
    if (fa_buf_has_nonfinite(q_post_rope_16x256, Q4_FA_Q_HEADS * Q4_FA_HEAD_DIM)) {
        memset(out_16x256, 0, (size_t)(Q4_FA_Q_HEADS * Q4_FA_HEAD_DIM) * sizeof(float));
        return Q4_FA_ERR_NONFINITE;
    }
    if (attn_scale <= 0.0f) attn_scale = Q4_TQ_DEFAULT_ATTN_SCALE;

    memset(out_16x256, 0, (size_t)(Q4_FA_Q_HEADS * Q4_FA_HEAD_DIM) * sizeof(float));
    if (out_res_mass_16_opt) {
        memset(out_res_mass_16_opt, 0, Q4_FA_Q_HEADS * sizeof(float));
    }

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
                uint8_t u128[128];
                uint8_t w128[128];
                for (uint32_t i = 0u; i < 64u; ++i) {
                    const uint8_t byte = vh->q[i];
                    u128[i]       = (uint8_t)(byte & 3u);
                    u128[i + 64u] = (uint8_t)((byte >> 2u) & 3u);
                    w128[i]       = (uint8_t)((byte >> 4u) & 3u);
                    w128[i + 64u] = (uint8_t)((byte >> 6u) & 3u);
                }
                for (uint32_t i = 0u; i < 32u; ++i) {
                    const uint8_t hb = vh->q[64u + i];
                    u128[i +  0u] |= (uint8_t)(((hb >> 0u) & 1u) << 2u);
                    u128[i + 32u] |= (uint8_t)(((hb >> 1u) & 1u) << 2u);
                    u128[i + 64u] |= (uint8_t)(((hb >> 2u) & 1u) << 2u);
                    u128[i + 96u] |= (uint8_t)(((hb >> 3u) & 1u) << 2u);
                    w128[i +  0u] |= (uint8_t)(((hb >> 4u) & 1u) << 2u);
                    w128[i + 32u] |= (uint8_t)(((hb >> 5u) & 1u) << 2u);
                    w128[i + 64u] |= (uint8_t)(((hb >> 6u) & 1u) << 2u);
                    w128[i + 96u] |= (uint8_t)(((hb >> 7u) & 1u) << 2u);
                }
                for (uint32_t b = 0u; b < 4u; ++b) {
                    const float wsb = ws[b];
                    if (fabsf(wsb) < Q4_TQ_SUBNORMAL_FLOOR) continue;
                    float *od = o_had + (size_t)b * 64u;
                    for (uint32_t i = 0u; i < 32u; ++i) {
                        od[i]       += wsb * c3[u128[b * 32u + i] & 7u];
                        od[i + 32u] += wsb * c3[w128[b * 32u + i] & 7u];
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

        /* Partition 3 (v4.1 Card 2): Exact-Mean Post-RoPE Residual (Delta_D = 0, eta_g in [0,1]) */
        const float eta_g = eta_per_head_16_opt ? eta_per_head_16_opt[qh] : eta_default;
        if (res_regions && n_res_regions > 0u && eta_g > 0.0f) {
            /* Merge unfolded Partition 1 + Partition 2 in double precision */
            double m_u = -DBL_MAX;
            double l_u = 0.0;
            double o_u[Q4_FA_HEAD_DIM];
            memset(o_u, 0, sizeof(o_u));

            if (l_tq > 0.0f && l_fp > 0.0f) {
                m_u = ((double)m_tq > (double)m_fp) ? (double)m_tq : (double)m_fp;
                const double w_tq = exp((double)m_tq - m_u);
                const double w_fp = exp((double)m_fp - m_u);
                l_u = (double)l_tq * w_tq + (double)l_fp * w_fp;
                for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) {
                    o_u[d] = (double)o_tq[d] * w_tq + (double)o_fp[d] * w_fp;
                }
            } else if (l_tq > 0.0f) {
                m_u = (double)m_tq;
                l_u = (double)l_tq;
                for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) o_u[d] = (double)o_tq[d];
            } else if (l_fp > 0.0f) {
                m_u = (double)m_fp;
                l_u = (double)l_fp;
                for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) o_u[d] = (double)o_fp[d];
            }

            /* Accumulate exact residual mass |D| * exp(z_bar_gD) * v_bar_D (Delta_D = 0) */
            double m_r = -DBL_MAX;
            double l_r = 0.0;
            double o_r[Q4_FA_HEAD_DIM];
            memset(o_r, 0, sizeof(o_r));

            for (uint32_t ri = 0u; ri < n_res_regions; ++ri) {
                const q4_fa_res_moment_t *rm = &res_regions[ri];
                if (rm->count == 0u) continue;
                const double inv_cnt = 1.0 / (double)rm->count;
                const double *sk = rm->sum_k + (size_t)kh * Q4_FA_HEAD_DIM;
                const double *sv = rm->sum_v + (size_t)kh * Q4_FA_HEAD_DIM;
                double dot = 0.0;
                for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) {
                    if (fa_f64_nonfinite(sk[d]) || fa_f64_nonfinite(sv[d])) {
                        memset(out_16x256, 0, (size_t)(Q4_FA_Q_HEADS * Q4_FA_HEAD_DIM) * sizeof(float));
                        return Q4_FA_ERR_NONFINITE;
                    }
                    dot += (double)q_vec[d] * (sk[d] * inv_cnt);
                }
                const double z_bar = dot * (double)attn_scale;
                const double log_w = log((double)rm->count) + z_bar;
                if (fa_f64_nonfinite(log_w)) {
                    memset(out_16x256, 0, (size_t)(Q4_FA_Q_HEADS * Q4_FA_HEAD_DIM) * sizeof(float));
                    return Q4_FA_ERR_NONFINITE;
                }
                if (l_r == 0.0) {
                    m_r = log_w;
                    l_r = 1.0;
                    for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) {
                        o_r[d] = sv[d] * inv_cnt;
                    }
                } else if (log_w > m_r) {
                    const double ep = exp(m_r - log_w);
                    for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) {
                        o_r[d] = o_r[d] * ep + (sv[d] * inv_cnt);
                    }
                    l_r = l_r * ep + 1.0;
                    m_r = log_w;
                } else {
                    const double w = exp(log_w - m_r);
                    for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) {
                        o_r[d] += w * (sv[d] * inv_cnt);
                    }
                    l_r += w;
                }
            }

            if (l_u > 0.0 && l_r > 0.0) {
                const double m_r_eff = m_r + log((double)eta_g);
                const double m_all   = (m_u > m_r_eff) ? m_u : m_r_eff;
                const double w_u     = exp(m_u - m_all);
                const double w_r     = exp(m_r_eff - m_all);
                const double l_all   = l_u * w_u + l_r * w_r;
                const double inv     = (l_all > 0.0) ? (1.0 / l_all) : 0.0;
                for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) {
                    o_vec[d] = (float)((o_u[d] * w_u + o_r[d] * w_r) * inv);
                }
                if (out_res_mass_16_opt) {
                    out_res_mass_16_opt[qh] = (float)((l_r * w_r) * inv);
                }
            } else if (l_r > 0.0) {
                const double inv = 1.0 / l_r;
                for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) o_vec[d] = (float)(o_r[d] * inv);
                if (out_res_mass_16_opt) out_res_mass_16_opt[qh] = 1.0f;
            } else if (l_u > 0.0) {
                const double inv = 1.0 / l_u;
                for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) o_vec[d] = (float)(o_u[d] * inv);
            }
            continue;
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
 * 5B. v4.1 Card 3 Primal-Dual LRU Controller Primitives
 *     lambda_t = (beta + pi_t) * max(l_bar_t, ell_0)
 *     pi_{t+1} = [pi_t + eta * (|B_t \ R_t| - kappa)]_+
 *     R_{t+1}  = LRU_C(R_t U B_t)
 * ========================================================================= */

typedef struct fa_pd_node_s {
    uint32_t page_id;
    uint32_t prev;
    uint32_t next;
    uint8_t  in_use;
} fa_pd_node_t;

struct q4_fa_pd_lru {
    q4_fa_pd_lru_cfg_t cfg;
    uint32_t           ht_cap;
    uint32_t           ht_mask;
    fa_pd_node_t      *nodes;
    uint32_t          *ht_keys;
    uint32_t          *ht_nodes;
    uint32_t           free_head;
    uint32_t           lru_head;
    uint32_t           lru_tail;
    uint32_t           lru_used;
    float              pi;
    float              last_lambda;
    float              last_l_bar;
    uint32_t           last_misses;
    uint32_t           last_hits;
    uint64_t           steps;
    uint64_t           total_misses;
    uint64_t           total_hits;
};

static inline uint32_t fa_pd_hash_u32(uint32_t x) {
    x ^= x >> 16u;
    x *= 0x7FEB352Du;
    x ^= x >> 15u;
    x *= 0x846CA68Bu;
    x ^= x >> 16u;
    return x;
}

static uint32_t fa_pd_ht_find(const q4_fa_pd_lru_t *ctrl, uint32_t page_id) {
    if (!ctrl || !ctrl->ht_keys || ctrl->ht_cap == 0u || page_id == Q4_FA_INVALID_U32) {
        return Q4_FA_INVALID_U32;
    }
    uint32_t idx = fa_pd_hash_u32(page_id) & ctrl->ht_mask;
    for (uint32_t step = 0u; step < ctrl->ht_cap; ++step) {
        uint32_t k = ctrl->ht_keys[idx];
        if (k == page_id) return ctrl->ht_nodes[idx];
        if (k == Q4_FA_INVALID_U32) return Q4_FA_INVALID_U32;
        idx = (idx + 1u) & ctrl->ht_mask;
    }
    return Q4_FA_INVALID_U32;
}

static bool fa_pd_ht_insert(q4_fa_pd_lru_t *ctrl, uint32_t page_id, uint32_t node_idx) {
    uint32_t idx = fa_pd_hash_u32(page_id) & ctrl->ht_mask;
    for (uint32_t step = 0u; step < ctrl->ht_cap; ++step) {
        uint32_t k = ctrl->ht_keys[idx];
        if (k == Q4_FA_INVALID_U32 || k == page_id) {
            ctrl->ht_keys[idx]  = page_id;
            ctrl->ht_nodes[idx] = node_idx;
            return true;
        }
        idx = (idx + 1u) & ctrl->ht_mask;
    }
    return false;
}

static void fa_pd_ht_erase(q4_fa_pd_lru_t *ctrl, uint32_t page_id) {
    if (page_id == Q4_FA_INVALID_U32) return;
    uint32_t idx = fa_pd_hash_u32(page_id) & ctrl->ht_mask;
    uint32_t pos = Q4_FA_INVALID_U32;
    for (uint32_t step = 0u; step < ctrl->ht_cap; ++step) {
        uint32_t k = ctrl->ht_keys[idx];
        if (k == page_id) { pos = idx; break; }
        if (k == Q4_FA_INVALID_U32) return;
        idx = (idx + 1u) & ctrl->ht_mask;
    }
    if (pos == Q4_FA_INVALID_U32) return;

    uint32_t hole = pos;
    uint32_t cur  = (hole + 1u) & ctrl->ht_mask;
    for (;;) {
        uint32_t ck = ctrl->ht_keys[cur];
        if (ck == Q4_FA_INVALID_U32) break;
        uint32_t home      = fa_pd_hash_u32(ck) & ctrl->ht_mask;
        uint32_t dist_cur  = (cur - home) & ctrl->ht_mask;
        uint32_t dist_hole = (cur - hole) & ctrl->ht_mask;
        if (dist_cur >= dist_hole) {
            ctrl->ht_keys[hole]  = ck;
            ctrl->ht_nodes[hole] = ctrl->ht_nodes[cur];
            hole = cur;
        }
        cur = (cur + 1u) & ctrl->ht_mask;
    }
    ctrl->ht_keys[hole]  = Q4_FA_INVALID_U32;
    ctrl->ht_nodes[hole] = Q4_FA_INVALID_U32;
}

static void fa_pd_list_remove(q4_fa_pd_lru_t *ctrl, uint32_t n) {
    fa_pd_node_t *nd = &ctrl->nodes[n];
    if (nd->prev != Q4_FA_INVALID_U32) ctrl->nodes[nd->prev].next = nd->next;
    else ctrl->lru_head = nd->next;
    if (nd->next != Q4_FA_INVALID_U32) ctrl->nodes[nd->next].prev = nd->prev;
    else ctrl->lru_tail = nd->prev;
    nd->prev = Q4_FA_INVALID_U32;
    nd->next = Q4_FA_INVALID_U32;
}

static void fa_pd_list_push_front(q4_fa_pd_lru_t *ctrl, uint32_t n) {
    fa_pd_node_t *nd = &ctrl->nodes[n];
    nd->prev = Q4_FA_INVALID_U32;
    nd->next = ctrl->lru_head;
    if (ctrl->lru_head != Q4_FA_INVALID_U32) ctrl->nodes[ctrl->lru_head].prev = n;
    else ctrl->lru_tail = n;
    ctrl->lru_head = n;
}

static void fa_pd_lru_touch(q4_fa_pd_lru_t *ctrl, uint32_t page_id) {
    if (!ctrl || page_id == Q4_FA_INVALID_U32 || ctrl->cfg.lru_capacity_pages == 0u) return;
    uint32_t n = fa_pd_ht_find(ctrl, page_id);
    if (n != Q4_FA_INVALID_U32) {
        if (n != ctrl->lru_head) {
            fa_pd_list_remove(ctrl, n);
            fa_pd_list_push_front(ctrl, n);
        }
        return;
    }

    uint32_t slot = Q4_FA_INVALID_U32;
    if (ctrl->free_head != Q4_FA_INVALID_U32) {
        slot = ctrl->free_head;
        ctrl->free_head = ctrl->nodes[slot].next;
        ctrl->lru_used++;
    } else if (ctrl->lru_tail != Q4_FA_INVALID_U32) {
        slot = ctrl->lru_tail;
        fa_pd_list_remove(ctrl, slot);
        fa_pd_ht_erase(ctrl, ctrl->nodes[slot].page_id);
    } else {
        return;
    }

    ctrl->nodes[slot].page_id = page_id;
    ctrl->nodes[slot].in_use  = 1u;
    if (fa_pd_ht_insert(ctrl, page_id, slot)) {
        fa_pd_list_push_front(ctrl, slot);
    } else {
        ctrl->nodes[slot].page_id = Q4_FA_INVALID_U32;
        ctrl->nodes[slot].in_use  = 0u;
        ctrl->nodes[slot].next    = ctrl->free_head;
        ctrl->free_head           = slot;
        if (ctrl->lru_used > 0u) ctrl->lru_used--;
    }
}

void q4_fa_pd_lru_cfg_default(q4_fa_pd_lru_cfg_t *cfg) {
    if (!cfg) return;
    cfg->lru_capacity_pages = Q4_FA_PD_LRU_CAP_DEFAULT;
    cfg->kappa              = Q4_FA_PD_LRU_KAPPA_DEFAULT;
    cfg->beta               = Q4_FA_PD_LRU_BETA_DEFAULT;
    cfg->eta                = Q4_FA_PD_LRU_ETA_DEFAULT;
    cfg->ell0               = Q4_FA_PD_LRU_ELL0_DEFAULT;
}

int q4_fa_pd_lru_validate_cfg(const q4_fa_pd_lru_cfg_t *cfg) {
    if (!cfg) return Q4_FA_ERR_INVALID_ARG;
    if (cfg->lru_capacity_pages == 0u || cfg->lru_capacity_pages > Q4_FA_PD_LRU_MAX_CAP) {
        return Q4_FA_ERR_INVALID_ARG;
    }
    if (fa_f32_nonfinite(cfg->kappa) || cfg->kappa < 0.0f ||
        fa_f32_nonfinite(cfg->beta)  || cfg->beta  < 0.0f ||
        fa_f32_nonfinite(cfg->eta)   || cfg->eta   < 0.0f ||
        fa_f32_nonfinite(cfg->ell0)  || cfg->ell0  <= 0.0f) {
        return Q4_FA_ERR_INVALID_ARG;
    }
    return Q4_FA_OK;
}

q4_fa_pd_lru_t *q4_fa_pd_lru_create(const q4_fa_pd_lru_cfg_t *cfg) {
    q4_fa_pd_lru_cfg_t local_cfg;
    if (!cfg) {
        q4_fa_pd_lru_cfg_default(&local_cfg);
        cfg = &local_cfg;
    }
    if (q4_fa_pd_lru_validate_cfg(cfg) != Q4_FA_OK) return NULL;

    q4_fa_pd_lru_t *ctrl = (q4_fa_pd_lru_t *)calloc(1u, sizeof(*ctrl));
    if (!ctrl) return NULL;
    ctrl->cfg    = *cfg;
    ctrl->ht_cap = fa_next_pow2(cfg->lru_capacity_pages * 2u);
    if (ctrl->ht_cap < 8u) ctrl->ht_cap = 8u;
    ctrl->ht_mask = ctrl->ht_cap - 1u;

    size_t nb = 0u, hkb = 0u, hnb = 0u;
    if (!fa_mul_size((size_t)cfg->lru_capacity_pages, sizeof(fa_pd_node_t), &nb) ||
        !fa_mul_size((size_t)ctrl->ht_cap, sizeof(uint32_t), &hkb) ||
        !fa_mul_size((size_t)ctrl->ht_cap, sizeof(uint32_t), &hnb)) {
        free(ctrl);
        return NULL;
    }

    ctrl->nodes    = (fa_pd_node_t *)calloc(cfg->lru_capacity_pages, sizeof(fa_pd_node_t));
    ctrl->ht_keys  = (uint32_t *)malloc(hkb);
    ctrl->ht_nodes = (uint32_t *)malloc(hnb);
    if (!ctrl->nodes || !ctrl->ht_keys || !ctrl->ht_nodes) {
        q4_fa_pd_lru_destroy(ctrl);
        return NULL;
    }

    q4_fa_pd_lru_reset(ctrl);
    return ctrl;
}

void q4_fa_pd_lru_destroy(q4_fa_pd_lru_t *ctrl) {
    if (!ctrl) return;
    free(ctrl->nodes);
    free(ctrl->ht_keys);
    free(ctrl->ht_nodes);
    free(ctrl);
}

void q4_fa_pd_lru_reset(q4_fa_pd_lru_t *ctrl) {
    if (!ctrl) return;
    for (uint32_t i = 0u; i < ctrl->ht_cap; ++i) {
        ctrl->ht_keys[i]  = Q4_FA_INVALID_U32;
        ctrl->ht_nodes[i] = Q4_FA_INVALID_U32;
    }
    const uint32_t cap = ctrl->cfg.lru_capacity_pages;
    for (uint32_t i = 0u; i < cap; ++i) {
        ctrl->nodes[i].page_id = Q4_FA_INVALID_U32;
        ctrl->nodes[i].prev    = Q4_FA_INVALID_U32;
        ctrl->nodes[i].next    = (i + 1u < cap) ? (i + 1u) : Q4_FA_INVALID_U32;
        ctrl->nodes[i].in_use  = 0u;
    }
    ctrl->free_head    = (cap > 0u) ? 0u : Q4_FA_INVALID_U32;
    ctrl->lru_head     = Q4_FA_INVALID_U32;
    ctrl->lru_tail     = Q4_FA_INVALID_U32;
    ctrl->lru_used     = 0u;
    ctrl->pi           = 0.0f;
    ctrl->last_lambda  = 0.0f;
    ctrl->last_l_bar   = 0.0f;
    ctrl->last_misses  = 0u;
    ctrl->last_hits    = 0u;
    ctrl->steps        = 0ULL;
    ctrl->total_misses = 0ULL;
    ctrl->total_hits   = 0ULL;
}

bool q4_fa_pd_lru_contains(const q4_fa_pd_lru_t *ctrl, uint32_t page_id) {
    return (fa_pd_ht_find(ctrl, page_id) != Q4_FA_INVALID_U32);
}

void q4_fa_pd_lru_get_state(const q4_fa_pd_lru_t *ctrl, q4_fa_pd_lru_state_t *out_state) {
    if (!out_state) return;
    memset(out_state, 0, sizeof(*out_state));
    if (!ctrl) return;
    out_state->pi           = ctrl->pi;
    out_state->last_lambda  = ctrl->last_lambda;
    out_state->last_l_bar   = ctrl->last_l_bar;
    out_state->lru_capacity = ctrl->cfg.lru_capacity_pages;
    out_state->lru_used     = ctrl->lru_used;
    out_state->last_misses  = ctrl->last_misses;
    out_state->last_hits    = ctrl->last_hits;
    out_state->steps        = ctrl->steps;
    out_state->total_misses = ctrl->total_misses;
    out_state->total_hits   = ctrl->total_hits;
}

static inline float fa_raw_page_score_from_r4(const float *r4_scores,
                                              uint32_t n_r4_blocks,
                                              uint32_t p) {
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
    return (sc == -FLT_MAX) ? 0.0f : sc;
}

int q4_fa_select_topk_pages_from_r4_pdlru(const float *r4_scores,
                                          uint32_t n_r4_blocks,
                                          uint32_t n_kv_toks,
                                          uint32_t topk_pages,
                                          uint32_t overfetch_pct,
                                          q4_fa_pd_lru_t *ctrl_opt,
                                          bool commit_update,
                                          uint32_t *out_page_ids,
                                          float *out_page_scores_opt,
                                          uint32_t *out_n_pages,
                                          uint32_t *out_misses_opt) {
    if (out_misses_opt) *out_misses_opt = 0u;
    if (!ctrl_opt) {
        return q4_fa_select_topk_pages_from_r4(r4_scores, n_r4_blocks, n_kv_toks,
                                               topk_pages, overfetch_pct,
                                               out_page_ids, out_page_scores_opt, out_n_pages);
    }
    if (!out_page_ids || !out_n_pages) return Q4_FA_ERR_INVALID_ARG;
    *out_n_pages = 0u;
    if (topk_pages == 0u || overfetch_pct > Q4_FA_OVERFETCH_MAX_PCT) return Q4_FA_ERR_INVALID_ARG;
    if (n_kv_toks == 0u) return Q4_FA_OK;
    if (n_kv_toks > Q4_FA_MAX_CTX_TOKENS) return Q4_FA_ERR_CTX_OVERFLOW;
    if (n_r4_blocks > 0u && !r4_scores) return Q4_FA_ERR_INVALID_ARG;

    const uint32_t n_pages = ((n_kv_toks - 1u) / Q4_FA_TOKENS_PER_PAGE) + 1u;
    uint32_t k_base = (topk_pages <= Q4_FA_MAX_PREFETCH_PAGES) ? topk_pages : Q4_FA_MAX_PREFETCH_PAGES;
    if (k_base > n_pages) k_base = n_pages;

    uint64_t k_want_u64 = (uint64_t)topk_pages +
                          (((uint64_t)topk_pages * (uint64_t)overfetch_pct) / 100ULL);
    if (k_want_u64 > Q4_FA_MAX_PREFETCH_PAGES) k_want_u64 = Q4_FA_MAX_PREFETCH_PAGES;
    uint32_t k_cap = (uint32_t)k_want_u64;
    if (k_cap > n_pages) k_cap = n_pages;

    /* Pass 1: Compute raw top-k score spread l_bar_t = |s_(1) - s_(k)| on unboosted scores */
    fa_pscore_t raw_heap[Q4_FA_MAX_PREFETCH_PAGES];
    uint32_t raw_hsz = 0u;
    for (uint32_t p = 0u; p < n_pages; ++p) {
        fa_pscore_t cand = { fa_raw_page_score_from_r4(r4_scores, n_r4_blocks, p), p };
        fa_heap_push_or_replace(raw_heap, &raw_hsz, k_base, cand);
    }

    float l_bar = 0.0f;
    if (raw_hsz > 1u) {
        const float s_min = raw_heap[0].score;
        float s_max = s_min;
        for (uint32_t i = 1u; i < raw_hsz; ++i) {
            if (raw_heap[i].score > s_max) s_max = raw_heap[i].score;
        }
        l_bar = fabsf(s_max - s_min);
        if (fa_f32_nonfinite(l_bar)) l_bar = 0.0f;
    }

    const float scale_l = (l_bar > ctrl_opt->cfg.ell0) ? l_bar : ctrl_opt->cfg.ell0;
    float lam_t = (ctrl_opt->cfg.beta + ctrl_opt->pi) * scale_l;
    if (fa_f32_nonfinite(lam_t) || lam_t < 0.0f) lam_t = 0.0f;

    /* Pass 2: Select top-k pages under Primal-Dual bonus score + lambda_t * 1[p in R_t] */
    fa_pscore_t heap[Q4_FA_MAX_PREFETCH_PAGES];
    uint32_t hsz = 0u;
    const uint32_t tail_page = (n_kv_toks - 1u) / Q4_FA_TOKENS_PER_PAGE;
    const bool has_tail = ((n_kv_toks % Q4_FA_TOKENS_PER_PAGE) != 0u);
    const bool apply_bonus = (lam_t > 0.0f && ctrl_opt->lru_used > 0u);

    for (uint32_t p = 0u; p < n_pages; ++p) {
        float sc = fa_raw_page_score_from_r4(r4_scores, n_r4_blocks, p);
        if (apply_bonus && q4_fa_pd_lru_contains(ctrl_opt, p)) {
            sc += lam_t;
        }
        if (has_tail && p == tail_page) sc += 1.0e9f;
        fa_pscore_t cand = { sc, p };
        fa_heap_push_or_replace(heap, &hsz, k_cap, cand);
    }

    if (hsz > 1u) {
        qsort(heap, hsz, sizeof(fa_pscore_t), fa_cmp_pscore_desc);
    }

    uint32_t misses = 0u;
    uint32_t hits   = 0u;
    for (uint32_t i = 0u; i < hsz; ++i) {
        out_page_ids[i] = heap[i].page_id;
        if (out_page_scores_opt) out_page_scores_opt[i] = heap[i].score;
        if (q4_fa_pd_lru_contains(ctrl_opt, heap[i].page_id)) hits++;
        else misses++;
    }
    *out_n_pages = hsz;
    if (out_misses_opt) *out_misses_opt = misses;

    if (commit_update) {
        /* Skip dual price update on cold-start step 0 when R_0 is empty (Task V41-1 exact) */
        if (ctrl_opt->steps > 0ULL || ctrl_opt->lru_used > 0u) {
            float pi_next = ctrl_opt->pi + ctrl_opt->cfg.eta * ((float)misses - ctrl_opt->cfg.kappa);
            if (fa_f32_nonfinite(pi_next) || pi_next < 0.0f) pi_next = 0.0f;
            if (pi_next > Q4_FA_PD_LRU_PI_MAX) pi_next = Q4_FA_PD_LRU_PI_MAX;
            ctrl_opt->pi = pi_next;
        }
        /* Touch in reverse rank order so highest-scoring page lands at MRU head */
        for (uint32_t i = hsz; i > 0u; --i) {
            fa_pd_lru_touch(ctrl_opt, out_page_ids[i - 1u]);
        }
        ctrl_opt->last_lambda  = lam_t;
        ctrl_opt->last_l_bar   = l_bar;
        ctrl_opt->last_misses  = misses;
        ctrl_opt->last_hits    = hits;
        ctrl_opt->steps++;
        ctrl_opt->total_misses += (uint64_t)misses;
        ctrl_opt->total_hits   += (uint64_t)hits;
    }

    return Q4_FA_OK;
}

/* =========================================================================
 * 5C. v4.1 Card 2 Exact-Mean Post-RoPE Residual Monoid Primitives
 * ========================================================================= */

void q4_fa_res_moment_zero(q4_fa_res_moment_t *m) {
    if (!m) return;
    memset(m, 0, sizeof(*m));
}

int q4_fa_res_moment_add_token(q4_fa_res_moment_t *m,
                               const float *k_post_rope_512,
                               const float *v_512) {
    if (!m || !k_post_rope_512 || !v_512) return Q4_FA_ERR_INVALID_ARG;
    if (m->count == UINT32_MAX) return Q4_FA_ERR_OVERFLOW;
    const uint32_t n = Q4_FA_KV_HEADS * Q4_FA_HEAD_DIM;
    if (fa_buf_has_nonfinite(k_post_rope_512, n) || fa_buf_has_nonfinite(v_512, n)) {
        return Q4_FA_ERR_NONFINITE;
    }
    for (uint32_t i = 0u; i < n; ++i) {
        double sk = m->sum_k[i] + (double)k_post_rope_512[i];
        double sv = m->sum_v[i] + (double)v_512[i];
        if (fa_f64_nonfinite(sk) || fa_f64_nonfinite(sv)) return Q4_FA_ERR_NONFINITE;
        m->sum_k[i] = sk;
        m->sum_v[i] = sv;
    }
    m->count++;
    m->reserved = 0u;
    return Q4_FA_OK;
}

int q4_fa_res_moment_from_page4k(const q4_fa_ufs_page_t *page,
                                 uint32_t max_visible_tok,
                                 q4_fa_res_moment_t *out_m) {
    if (!page || !out_m) return Q4_FA_ERR_INVALID_ARG;
    memset(out_m, 0, sizeof(*out_m));
    if (page->hdr.valid_tokens > Q4_FA_TOKENS_PER_PAGE) return Q4_FA_ERR_INVALID_ARG;

    const uint64_t base_pos = (uint64_t)page->hdr.page_id * (uint64_t)Q4_FA_TOKENS_PER_PAGE;
    const uint32_t nv = page->hdr.valid_tokens;
    float k256[Q4_FA_HEAD_DIM];
    float v256[Q4_FA_HEAD_DIM];

    for (uint32_t t = 0u; t < nv; ++t) {
        if (base_pos + (uint64_t)t >= (uint64_t)max_visible_tok) continue;
        for (uint32_t kh = 0u; kh < Q4_FA_KV_HEADS; ++kh) {
            if (q4_tq_dequant_k4_head(&page->tokens[t].k[kh], k256) != Q4_TQ_OK ||
                q4_tq_dequant_v3_head(&page->tokens[t].v[kh], v256) != Q4_TQ_OK) {
                memset(out_m, 0, sizeof(*out_m));
                return Q4_FA_ERR_NONFINITE;
            }
            double *sk = out_m->sum_k + (size_t)kh * Q4_FA_HEAD_DIM;
            double *sv = out_m->sum_v + (size_t)kh * Q4_FA_HEAD_DIM;
            for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) {
                sk[d] += (double)k256[d];
                sv[d] += (double)v256[d];
            }
        }
        out_m->count++;
    }
    return Q4_FA_OK;
}

int q4_fa_res_moment_merge(q4_fa_res_moment_t *dst,
                           const q4_fa_res_moment_t *a,
                           const q4_fa_res_moment_t *b) {
    if (!dst || !a || !b) return Q4_FA_ERR_INVALID_ARG;
    if (a->count > UINT32_MAX - b->count) return Q4_FA_ERR_OVERFLOW;
    const uint32_t n = Q4_FA_KV_HEADS * Q4_FA_HEAD_DIM;
    if (fa_f64_buf_has_nonfinite(a->sum_k, n) || fa_f64_buf_has_nonfinite(a->sum_v, n) ||
        fa_f64_buf_has_nonfinite(b->sum_k, n) || fa_f64_buf_has_nonfinite(b->sum_v, n)) {
        return Q4_FA_ERR_NONFINITE;
    }
    const uint32_t sum_cnt = a->count + b->count;
    for (uint32_t i = 0u; i < n; ++i) {
        double sk = a->sum_k[i] + b->sum_k[i];
        double sv = a->sum_v[i] + b->sum_v[i];
        if (fa_f64_nonfinite(sk) || fa_f64_nonfinite(sv)) return Q4_FA_ERR_NONFINITE;
        dst->sum_k[i] = sk;
        dst->sum_v[i] = sv;
    }
    dst->count    = sum_cnt;
    dst->reserved = 0u;
    return Q4_FA_OK;
}

int q4_fa_res_moment_subtract(q4_fa_res_moment_t *dst,
                              const q4_fa_res_moment_t *parent,
                              const q4_fa_res_moment_t *unfolded) {
    if (!dst || !parent || !unfolded) return Q4_FA_ERR_INVALID_ARG;
    if (unfolded->count > parent->count) return Q4_FA_ERR_INVALID_ARG;
    const uint32_t n = Q4_FA_KV_HEADS * Q4_FA_HEAD_DIM;
    if (fa_f64_buf_has_nonfinite(parent->sum_k, n) || fa_f64_buf_has_nonfinite(parent->sum_v, n) ||
        fa_f64_buf_has_nonfinite(unfolded->sum_k, n) || fa_f64_buf_has_nonfinite(unfolded->sum_v, n)) {
        return Q4_FA_ERR_NONFINITE;
    }
    const uint32_t rem = parent->count - unfolded->count;
    if (rem == 0u) {
        memset(dst, 0, sizeof(*dst));
        return Q4_FA_OK;
    }
    for (uint32_t i = 0u; i < n; ++i) {
        double sk = parent->sum_k[i] - unfolded->sum_k[i];
        double sv = parent->sum_v[i] - unfolded->sum_v[i];
        if (fa_f64_nonfinite(sk) || fa_f64_nonfinite(sv)) return Q4_FA_ERR_NONFINITE;
        dst->sum_k[i] = sk;
        dst->sum_v[i] = sv;
    }
    dst->count    = rem;
    dst->reserved = 0u;
    return Q4_FA_OK;
}

int q4_fa_res_extract_partition(const q4_fa_res_moment_t *leaf_moments,
                                uint32_t n_leaf_pages,
                                uint32_t group_pages,
                                const uint32_t *unfolded_page_ids,
                                uint32_t n_unfolded,
                                q4_fa_res_moment_t *out_regions,
                                uint32_t out_regions_cap,
                                uint32_t *out_n_regions) {
    if (!out_n_regions) return Q4_FA_ERR_INVALID_ARG;
    *out_n_regions = 0u;
    if (group_pages == 0u || group_pages > Q4_FA_RES_MAX_GROUP_PAGES ||
        (group_pages & (group_pages - 1u)) != 0u) {
        return Q4_FA_ERR_INVALID_ARG;
    }
    if (n_leaf_pages == 0u) return Q4_FA_OK;
    if (!leaf_moments || !out_regions) return Q4_FA_ERR_INVALID_ARG;
    if (n_unfolded > 0u && !unfolded_page_ids) return Q4_FA_ERR_INVALID_ARG;

    const size_t bm_bytes = ((size_t)n_leaf_pages + 7u) >> 3u;
    uint8_t *unf_bm = (uint8_t *)calloc(bm_bytes, 1u);
    if (!unf_bm) return Q4_FA_ERR_OOM;

    for (uint32_t i = 0u; i < n_unfolded; ++i) {
        uint32_t pid = unfolded_page_ids[i];
        if (pid < n_leaf_pages) fa_bitmap_set(unf_bm, pid);
    }

    q4_fa_res_moment_t *parent_m = (q4_fa_res_moment_t *)malloc(sizeof(q4_fa_res_moment_t));
    q4_fa_res_moment_t *unf_m    = (q4_fa_res_moment_t *)malloc(sizeof(q4_fa_res_moment_t));
    if (!parent_m || !unf_m) {
        free(parent_m);
        free(unf_m);
        free(unf_bm);
        return Q4_FA_ERR_OOM;
    }

    uint32_t emitted = 0u;
    int rc = Q4_FA_OK;
    for (uint32_t base = 0u; base < n_leaf_pages; base += group_pages) {
        const uint32_t end = (n_leaf_pages - base < group_pages) ? n_leaf_pages : (base + group_pages);
        q4_fa_res_moment_zero(parent_m);
        q4_fa_res_moment_zero(unf_m);
        for (uint32_t p = base; p < end; ++p) {
            if (leaf_moments[p].count == 0u) continue;
            rc = q4_fa_res_moment_merge(parent_m, parent_m, &leaf_moments[p]);
            if (rc != Q4_FA_OK) break;
            if (fa_bitmap_get(unf_bm, p)) {
                rc = q4_fa_res_moment_merge(unf_m, unf_m, &leaf_moments[p]);
                if (rc != Q4_FA_OK) break;
            }
        }
        if (rc != Q4_FA_OK) break;
        if (parent_m->count == 0u) continue;

        /* Exact monoid-inverse subtraction mu(A \ U) = mu(A) - mu(U) */
        rc = q4_fa_res_moment_subtract(parent_m, parent_m, unf_m);
        if (rc != Q4_FA_OK) break;
        if (parent_m->count == 0u) continue;
        if (emitted >= out_regions_cap) {
            rc = Q4_FA_ERR_OVERFLOW;
            break;
        }
        out_regions[emitted++] = *parent_m;
    }

    free(parent_m);
    free(unf_m);
    free(unf_bm);
    if (rc == Q4_FA_OK) *out_n_regions = emitted;
    return rc;
}

/* =========================================================================
 * 5D. v4.1 Card 3 1-Bit XNOR+POPCNT Hadamard Sign Index Primitives
 * ========================================================================= */

/* Deterministic non-periodic Rademacher sign words for U = (I x H_64) diag(s). */
static const uint64_t k_fa_rademacher_256[4] = {
    0x9E3779B97F4A7C15ULL,
    0xBF58476D1CE4E5B9ULL,
    0x94D049BB133111EBULL,
    0xD6E8FEB86659FD93ULL
};

static inline float fa_rademacher_sign(uint32_t idx) {
    return (((k_fa_rademacher_256[idx >> 6u] >> (idx & 63u)) & 1ULL) != 0ULL) ? 1.0f : -1.0f;
}

int q4_fa_xnor128_quant(const float x_128[Q4_FA_IDX_DIM],
                        q4_fa_xnor128_blk_t *out_sig) {
    if (!x_128 || !out_sig) return Q4_FA_ERR_INVALID_ARG;
    memset(out_sig, 0, sizeof(*out_sig));
    if (fa_buf_has_nonfinite(x_128, Q4_FA_IDX_DIM)) return Q4_FA_ERR_NONFINITE;

    float sx[Q4_FA_IDX_DIM];
    float u[Q4_FA_IDX_DIM];
    for (uint32_t i = 0u; i < Q4_FA_IDX_DIM; ++i) {
        sx[i] = x_128[i] * fa_rademacher_sign(i);
    }
    if (q4_tq_fwht64_f32(u, sx, Q4_TQ_IDX_BLOCKS_PER_VEC) != Q4_TQ_OK) {
        return Q4_FA_ERR_NONFINITE;
    }

    uint64_t w0 = 0ULL;
    uint64_t w1 = 0ULL;
    for (uint32_t i = 0u; i < 64u; ++i) {
        if (u[i] >= 0.0f) w0 |= (1ULL << i);
        if (u[64u + i] >= 0.0f) w1 |= (1ULL << i);
    }
    out_sig->bits[0] = w0;
    out_sig->bits[1] = w1;
    return Q4_FA_OK;
}

int q4_fa_xnor256_quant(const float x_256[Q4_FA_HEAD_DIM],
                        const uint8_t *ir_mask_256_opt,
                        q4_fa_xnor256_head_t *out_sig) {
    if (!x_256 || !out_sig) return Q4_FA_ERR_INVALID_ARG;
    memset(out_sig, 0, sizeof(*out_sig));
    if (fa_buf_has_nonfinite(x_256, Q4_FA_HEAD_DIM)) return Q4_FA_ERR_NONFINITE;

    float sx[Q4_FA_HEAD_DIM];
    float u[Q4_FA_HEAD_DIM];
    for (uint32_t i = 0u; i < Q4_FA_HEAD_DIM; ++i) {
        if (ir_mask_256_opt && ir_mask_256_opt[i] == 0u) {
            sx[i] = 0.0f;
        } else {
            sx[i] = x_256[i] * fa_rademacher_sign(i);
        }
    }
    if (q4_tq_fwht64_f32(u, sx, Q4_TQ_BLOCKS_PER_HEAD) != Q4_TQ_OK) {
        return Q4_FA_ERR_NONFINITE;
    }

    for (uint32_t w = 0u; w < 4u; ++w) {
        uint64_t acc = 0ULL;
        const float *uw = u + (size_t)w * 64u;
        for (uint32_t i = 0u; i < 64u; ++i) {
            if (uw[i] >= 0.0f) acc |= (1ULL << i);
        }
        out_sig->bits[w] = acc;
    }
    return Q4_FA_OK;
}

int32_t q4_fa_xnor128_hamming_dot(const q4_fa_xnor128_blk_t *a,
                                  const q4_fa_xnor128_blk_t *b) {
    if (!a || !b) return 0;
    const uint32_t matches = fa_xnor128_popcnt_u64(a->bits, b->bits);
    return (int32_t)(2u * matches) - (int32_t)Q4_FA_IDX_DIM;
}

int32_t q4_fa_xnor256_hamming_dot(const q4_fa_xnor256_head_t *a,
                                  const q4_fa_xnor256_head_t *b) {
    if (!a || !b) return 0;
    const uint32_t matches = fa_xnor256_popcnt_u64(a->bits, b->bits);
    return (int32_t)(2u * matches) - (int32_t)Q4_FA_HEAD_DIM;
}

int q4_fa_score_xnor128_idx_4h(const float q_ix_512[Q4_FA_IDX_Q_FLOATS],
                               const q4_fa_xnor128_blk_t *blocks,
                               uint32_t n_r4_blocks,
                               float *out_r4_scores) {
    if (n_r4_blocks == 0u) return Q4_FA_OK;
    if (!q_ix_512 || !blocks || !out_r4_scores) return Q4_FA_ERR_INVALID_ARG;

    q4_fa_xnor128_blk_t q_sigs[Q4_FA_IDX_HEADS];
    for (uint32_t h = 0u; h < Q4_FA_IDX_HEADS; ++h) {
        int rc = q4_fa_xnor128_quant(q_ix_512 + (size_t)h * Q4_FA_IDX_DIM, &q_sigs[h]);
        if (rc != Q4_FA_OK) {
            memset(out_r4_scores, 0, (size_t)n_r4_blocks * sizeof(float));
            return rc;
        }
    }

    const float inv_d = 1.0f / (float)Q4_FA_IDX_DIM;
    for (uint32_t b = 0u; b < n_r4_blocks; ++b) {
        int32_t sum_pos = 0;
        for (uint32_t h = 0u; h < Q4_FA_IDX_HEADS; ++h) {
            int32_t d = q4_fa_xnor128_hamming_dot(&q_sigs[h], &blocks[b]);
            if (d > 0) sum_pos += d;
        }
        out_r4_scores[b] = (float)sum_pos * inv_d;
    }
    return Q4_FA_OK;
}

int q4_fa_score_xnor256_gqa8_pages(const float *q_pre_ir_16x256,
                                   const uint8_t *ir_mask_256_opt,
                                   const q4_fa_xnor256_head_t *page_sigs_nx2,
                                   uint32_t n_pages,
                                   float *out_scores_2xn) {
    if (n_pages == 0u) return Q4_FA_OK;
    if (!q_pre_ir_16x256 || !page_sigs_nx2 || !out_scores_2xn) return Q4_FA_ERR_INVALID_ARG;

    q4_fa_xnor256_head_t q_sigs[Q4_FA_Q_HEADS];
    for (uint32_t qh = 0u; qh < Q4_FA_Q_HEADS; ++qh) {
        int rc = q4_fa_xnor256_quant(q_pre_ir_16x256 + (size_t)qh * Q4_FA_HEAD_DIM,
                                     ir_mask_256_opt,
                                     &q_sigs[qh]);
        if (rc != Q4_FA_OK) {
            memset(out_scores_2xn, 0, (size_t)(Q4_FA_KV_HEADS * n_pages) * sizeof(float));
            return rc;
        }
    }

    const uint32_t gqa_g = Q4_FA_Q_HEADS / Q4_FA_KV_HEADS;
    const float inv_d = 1.0f / (float)Q4_FA_HEAD_DIM;
    for (uint32_t kh = 0u; kh < Q4_FA_KV_HEADS; ++kh) {
        const uint32_t q_base = kh * gqa_g;
        float *out_kh = out_scores_2xn + (size_t)kh * n_pages;
        for (uint32_t p = 0u; p < n_pages; ++p) {
            const q4_fa_xnor256_head_t *ps = &page_sigs_nx2[(size_t)p * Q4_FA_KV_HEADS + kh];
            int32_t best = -(int32_t)Q4_FA_HEAD_DIM;
            for (uint32_t g = 0u; g < gqa_g; ++g) {
                int32_t d = q4_fa_xnor256_hamming_dot(&q_sigs[q_base + g], ps);
                if (d > best) best = d;
            }
            out_kh[p] = (float)best * inv_d;
        }
    }
    return Q4_FA_OK;
}

uint64_t q4_fa_xnor_index_dram_bytes(uint32_t n_qsa_layers,
                                     uint32_t context_len_toks,
                                     uint32_t kv_heads,
                                     uint32_t block_tokens,
                                     uint32_t sig_dim) {
    if (n_qsa_layers == 0u || n_qsa_layers > Q4_FA_MAX_QSA_LAYERS ||
        context_len_toks == 0u || context_len_toks > Q4_FA_MAX_CTX_TOKENS ||
        kv_heads == 0u || kv_heads > Q4_FA_Q_HEADS ||
        block_tokens == 0u || sig_dim == 0u || (sig_dim % 8u) != 0u) {
        return 0ULL;
    }
    const uint64_t n_blocks = ((uint64_t)context_len_toks + (uint64_t)block_tokens - 1ULL)
                            / (uint64_t)block_tokens;
    const uint64_t bytes_per_sig = (uint64_t)(sig_dim / 8u);
    uint64_t t0 = 0ULL, t1 = 0ULL, total = 0ULL;
    if (!fa_mul_u64((uint64_t)n_qsa_layers, (uint64_t)kv_heads, &t0) ||
        !fa_mul_u64(t0, n_blocks, &t1) ||
        !fa_mul_u64(t1, bytes_per_sig, &total)) {
        return 0ULL;
    }
    return total;
}

/* =========================================================================
 * 5E. v4.1 Task V41-5 ashhart/HKV Proven Primitives (Zero-Alloc!)
 * ========================================================================= */

static int fa_cmp_u32_asc(const void *pa, const void *pb) {
    const uint32_t a = *(const uint32_t *)pa;
    const uint32_t b = *(const uint32_t *)pb;
    return (a < b) ? -1 : ((a > b) ? 1 : 0);
}

int q4_fa_expand_span_m1_p4(const uint32_t *seed_pages,
                            uint32_t n_seeds,
                            uint32_t n_total_pages,
                            uint32_t max_out_pages,
                            uint32_t *out_pages,
                            uint32_t *out_n_pages) {
    if (!out_pages || !out_n_pages) return Q4_FA_ERR_INVALID_ARG;
    *out_n_pages = 0u;
    if (max_out_pages == 0u || max_out_pages > Q4_FA_MAX_PREFETCH_PAGES) {
        return Q4_FA_ERR_INVALID_ARG;
    }
    if (n_seeds == 0u || n_total_pages == 0u) return Q4_FA_OK;
    if (!seed_pages) return Q4_FA_ERR_INVALID_ARG;

    uint32_t cap = max_out_pages;
    if (cap > n_total_pages) cap = n_total_pages;

    /* Zero-alloc stack open-addressed dedup set (1024 slots >= 2 * Q4_FA_MAX_PREFETCH_PAGES) */
    uint32_t seen_tab[1024];
    for (uint32_t i = 0u; i < 1024u; ++i) seen_tab[i] = Q4_FA_INVALID_U32;

    static const int32_t k_offsets[Q4_FA_HKV_SPAN_WIDTH] = { 0, -1, 1, 2, 3, 4 };
    uint32_t emitted = 0u;

    for (uint32_t s = 0u; s < n_seeds && emitted < cap; ++s) {
        const uint32_t base = seed_pages[s];
        if (base >= n_total_pages) continue;
        for (uint32_t oi = 0u; oi < Q4_FA_HKV_SPAN_WIDTH && emitted < cap; ++oi) {
            const int32_t d = k_offsets[oi];
            if (d < 0 && base < (uint32_t)(-d)) continue;
            uint32_t q = (d < 0) ? (base - (uint32_t)(-d)) : (base + (uint32_t)d);
            if (q >= n_total_pages) continue;

            uint32_t slot = fa_pd_hash_u32(q) & 1023u;
            bool dup = false;
            for (uint32_t probe = 0u; probe < 1024u; ++probe) {
                uint32_t cur = seen_tab[slot];
                if (cur == q) {
                    dup = true;
                    break;
                }
                if (cur == Q4_FA_INVALID_U32) {
                    seen_tab[slot] = q;
                    break;
                }
                slot = (slot + 1u) & 1023u;
            }
            if (!dup) {
                out_pages[emitted++] = q;
            }
        }
    }

    *out_n_pages = emitted;
    return Q4_FA_OK;
}

uint32_t q4_fa_count_contiguous_runs(const uint32_t *page_ids, uint32_t n_pages) {
    if (!page_ids || n_pages == 0u) return 0u;
    uint32_t stack_buf[Q4_FA_MAX_PREFETCH_PAGES];
    uint32_t *buf = stack_buf;
    if (n_pages > Q4_FA_MAX_PREFETCH_PAGES) {
        buf = (uint32_t *)malloc((size_t)n_pages * sizeof(uint32_t));
        if (!buf) return n_pages;
    }
    memcpy(buf, page_ids, (size_t)n_pages * sizeof(uint32_t));
    if (n_pages > 1u) {
        qsort(buf, n_pages, sizeof(uint32_t), fa_cmp_u32_asc);
    }
    uint32_t runs = 1u;
    uint32_t prev = buf[0];
    for (uint32_t i = 1u; i < n_pages; ++i) {
        uint32_t cur = buf[i];
        if (cur == prev) continue;
        if (cur != prev + 1u) runs++;
        prev = cur;
    }
    if (buf != stack_buf) free(buf);
    return runs;
}

float q4_fa_query_cosine_512(const float a[Q4_FA_IDX_Q_FLOATS],
                             const float b[Q4_FA_IDX_Q_FLOATS]) {
    if (!a || !b) return -1.0f;
    double dot = 0.0;
    double na  = 0.0;
    double nb  = 0.0;
    for (uint32_t i = 0u; i < Q4_FA_IDX_Q_FLOATS; ++i) {
        if (fa_f32_nonfinite(a[i]) || fa_f32_nonfinite(b[i])) return -1.0f;
        const double va = (double)a[i];
        const double vb = (double)b[i];
        dot += va * vb;
        na  += va * va;
        nb  += vb * vb;
    }
    if (na <= 1.0e-24 || nb <= 1.0e-24 || fa_f64_nonfinite(dot) ||
        fa_f64_nonfinite(na) || fa_f64_nonfinite(nb)) {
        return -1.0f;
    }
    double c = dot / (sqrt(na) * sqrt(nb));
    if (fa_f64_nonfinite(c)) return -1.0f;
    if (c > 1.0) c = 1.0;
    if (c < -1.0) c = -1.0;
    return (float)c;
}

int q4_fa_hkv_sanitize_refresh_policy_ex(uint32_t requested_r,
                                         float requested_drift_tau,
                                         bool has_drift_guard,
                                         bool allow_extended_ri16,
                                         uint32_t *out_r,
                                         float *out_drift_tau) {
    if (!out_r || !out_drift_tau) return Q4_FA_ERR_INVALID_ARG;
    *out_r         = Q4_FA_HKV_REFRESH_MIN;
    *out_drift_tau = Q4_FA_HKV_DRIFT_TAU_DEFAULT;

    const uint32_t max_r = allow_extended_ri16 ? Q4_FA_HKV_REFRESH_EXT_MAX : Q4_FA_HKV_REFRESH_MAX;
    const uint32_t eff_r = (requested_r == 0u) ? Q4_FA_HKV_REFRESH_MIN : requested_r;
    if (eff_r == Q4_FA_HKV_REFRESH_MIN) {
        *out_r         = Q4_FA_HKV_REFRESH_MIN;
        *out_drift_tau = (fa_f32_nonfinite(requested_drift_tau) ||
                          requested_drift_tau < Q4_FA_HKV_DRIFT_TAU_MIN ||
                          requested_drift_tau >= 1.0f)
                       ? Q4_FA_HKV_DRIFT_TAU_DEFAULT : requested_drift_tau;
        return Q4_FA_OK;
    }

    /* Fail-closed: NEVER allow unguarded working-set reuse or R > max_r! */
    if (!has_drift_guard) {
        *out_r         = Q4_FA_HKV_REFRESH_MIN;
        *out_drift_tau = Q4_FA_HKV_DRIFT_TAU_DEFAULT;
        return Q4_FA_ERR_INVALID_ARG;
    }
    if (fa_f32_nonfinite(requested_drift_tau) ||
        requested_drift_tau < Q4_FA_HKV_DRIFT_TAU_MIN ||
        requested_drift_tau >= 1.0f) {
        *out_r         = (eff_r > max_r) ? max_r : eff_r;
        *out_drift_tau = Q4_FA_HKV_DRIFT_TAU_DEFAULT;
        return Q4_FA_ERR_INVALID_ARG;
    }
    if (eff_r > max_r) {
        *out_r         = max_r;
        *out_drift_tau = requested_drift_tau;
        return Q4_FA_ERR_INVALID_ARG;
    }
    *out_r         = eff_r;
    *out_drift_tau = requested_drift_tau;
    return Q4_FA_OK;
}

int q4_fa_hkv_sanitize_refresh_policy(uint32_t requested_r,
                                      float requested_drift_tau,
                                      bool has_drift_guard,
                                      uint32_t *out_r,
                                      float *out_drift_tau) {
    return q4_fa_hkv_sanitize_refresh_policy_ex(requested_r, requested_drift_tau,
                                                has_drift_guard, false,
                                                out_r, out_drift_tau);
}

int q4_fa_select_topk_pages_from_r4_hkv(const float *r4_scores,
                                        uint32_t n_r4_blocks,
                                        uint32_t n_kv_toks,
                                        uint32_t topk_pages,
                                        uint32_t overfetch_pct,
                                        bool select_m1_p4,
                                        q4_fa_pd_lru_t *ctrl_opt,
                                        bool commit_update,
                                        uint32_t *out_page_ids,
                                        float *out_page_scores_opt,
                                        uint32_t *out_n_pages,
                                        uint32_t *out_misses_opt) {
    if (!select_m1_p4) {
        return q4_fa_select_topk_pages_from_r4_pdlru(r4_scores, n_r4_blocks, n_kv_toks,
                                                     topk_pages, overfetch_pct,
                                                     ctrl_opt, commit_update,
                                                     out_page_ids, out_page_scores_opt,
                                                     out_n_pages, out_misses_opt);
    }
    if (out_misses_opt) *out_misses_opt = 0u;
    if (!out_page_ids || !out_n_pages) return Q4_FA_ERR_INVALID_ARG;
    *out_n_pages = 0u;
    if (topk_pages == 0u || overfetch_pct > Q4_FA_OVERFETCH_MAX_PCT) return Q4_FA_ERR_INVALID_ARG;
    if (n_kv_toks == 0u) return Q4_FA_OK;
    if (n_kv_toks > Q4_FA_MAX_CTX_TOKENS) return Q4_FA_ERR_CTX_OVERFLOW;
    if (n_r4_blocks > 0u && !r4_scores) return Q4_FA_ERR_INVALID_ARG;

    const uint32_t n_pages = ((n_kv_toks - 1u) / Q4_FA_TOKENS_PER_PAGE) + 1u;
    uint32_t k_base = (topk_pages <= Q4_FA_MAX_PREFETCH_PAGES) ? topk_pages : Q4_FA_MAX_PREFETCH_PAGES;
    if (k_base > n_pages) k_base = n_pages;

    uint64_t k_want_u64 = (uint64_t)topk_pages +
                          (((uint64_t)topk_pages * (uint64_t)overfetch_pct) / 100ULL);
    if (k_want_u64 > Q4_FA_MAX_PREFETCH_PAGES) k_want_u64 = Q4_FA_MAX_PREFETCH_PAGES;
    uint32_t k_cap = (uint32_t)k_want_u64;
    if (k_cap > n_pages) k_cap = n_pages;

    float l_bar = 0.0f;
    float lam_t = 0.0f;
    bool apply_bonus = false;
    if (ctrl_opt) {
        fa_pscore_t raw_heap[Q4_FA_MAX_PREFETCH_PAGES];
        uint32_t raw_hsz = 0u;
        for (uint32_t p = 0u; p < n_pages; ++p) {
            fa_pscore_t cand = { fa_raw_page_score_from_r4(r4_scores, n_r4_blocks, p), p };
            fa_heap_push_or_replace(raw_heap, &raw_hsz, k_base, cand);
        }
        if (raw_hsz > 1u) {
            const float s_min = raw_heap[0].score;
            float s_max = s_min;
            for (uint32_t i = 1u; i < raw_hsz; ++i) {
                if (raw_heap[i].score > s_max) s_max = raw_heap[i].score;
            }
            l_bar = fabsf(s_max - s_min);
            if (fa_f32_nonfinite(l_bar)) l_bar = 0.0f;
        }
        const float scale_l = (l_bar > ctrl_opt->cfg.ell0) ? l_bar : ctrl_opt->cfg.ell0;
        lam_t = (ctrl_opt->cfg.beta + ctrl_opt->pi) * scale_l;
        if (fa_f32_nonfinite(lam_t) || lam_t < 0.0f) lam_t = 0.0f;
        apply_bonus = (lam_t > 0.0f && ctrl_opt->lru_used > 0u);
    }

    /* Select top priority seeds under adjusted scores, then expand [-1..+4] capped at k_cap
     * (strictly budget-neutral: 0 read amplification!). */
    fa_pscore_t seed_heap[Q4_FA_MAX_PREFETCH_PAGES];
    uint32_t seed_hsz = 0u;
    const uint32_t tail_page = (n_kv_toks - 1u) / Q4_FA_TOKENS_PER_PAGE;
    const bool has_tail = ((n_kv_toks % Q4_FA_TOKENS_PER_PAGE) != 0u);

    for (uint32_t p = 0u; p < n_pages; ++p) {
        float sc = fa_raw_page_score_from_r4(r4_scores, n_r4_blocks, p);
        if (apply_bonus && q4_fa_pd_lru_contains(ctrl_opt, p)) {
            sc += lam_t;
        }
        if (has_tail && p == tail_page) sc += 1.0e9f;
        fa_pscore_t cand = { sc, p };
        fa_heap_push_or_replace(seed_heap, &seed_hsz, k_cap, cand);
    }
    if (seed_hsz > 1u) {
        qsort(seed_heap, seed_hsz, sizeof(fa_pscore_t), fa_cmp_pscore_desc);
    }

    uint32_t seed_ids[Q4_FA_MAX_PREFETCH_PAGES];
    for (uint32_t i = 0u; i < seed_hsz; ++i) seed_ids[i] = seed_heap[i].page_id;

    uint32_t n_sel = 0u;
    int erc = q4_fa_expand_span_m1_p4(seed_ids, seed_hsz, n_pages, k_cap, out_page_ids, &n_sel);
    if (erc != Q4_FA_OK) return erc;

    if (out_page_scores_opt) {
        for (uint32_t i = 0u; i < n_sel; ++i) {
            const uint32_t p = out_page_ids[i];
            float sc = fa_raw_page_score_from_r4(r4_scores, n_r4_blocks, p);
            if (apply_bonus && q4_fa_pd_lru_contains(ctrl_opt, p)) sc += lam_t;
            if (has_tail && p == tail_page) sc += 1.0e9f;
            out_page_scores_opt[i] = sc;
        }
    }
    *out_n_pages = n_sel;

    if (ctrl_opt) {
        uint32_t misses = 0u;
        uint32_t hits   = 0u;
        for (uint32_t i = 0u; i < n_sel; ++i) {
            if (q4_fa_pd_lru_contains(ctrl_opt, out_page_ids[i])) hits++;
            else misses++;
        }
        if (out_misses_opt) *out_misses_opt = misses;
        if (commit_update) {
            if (ctrl_opt->steps > 0ULL || ctrl_opt->lru_used > 0u) {
                float pi_next = ctrl_opt->pi + ctrl_opt->cfg.eta * ((float)misses - ctrl_opt->cfg.kappa);
                if (fa_f32_nonfinite(pi_next) || pi_next < 0.0f) pi_next = 0.0f;
                if (pi_next > Q4_FA_PD_LRU_PI_MAX) pi_next = Q4_FA_PD_LRU_PI_MAX;
                ctrl_opt->pi = pi_next;
            }
            for (uint32_t i = n_sel; i > 0u; --i) {
                fa_pd_lru_touch(ctrl_opt, out_page_ids[i - 1u]);
            }
            ctrl_opt->last_lambda  = lam_t;
            ctrl_opt->last_l_bar   = l_bar;
            ctrl_opt->last_misses  = misses;
            ctrl_opt->last_hits    = hits;
            ctrl_opt->steps++;
            ctrl_opt->total_misses += (uint64_t)misses;
            ctrl_opt->total_hits   += (uint64_t)hits;
        }
    }
    return Q4_FA_OK;
}

/* =========================================================================
 * Harmony v5.0 (Track 5.0-0C): Millie-2 Eq. 4 Residency-Biased Attention (RBA)
 * & HKV #58 BrowSA / mnemo-kv page_frac=3/32 Adaptive Page Budget
 * ========================================================================= */

static bool fa_parse_v50_enable_env(const char *env_val, bool default_val) {
    if (!env_val || env_val[0] == '\0') return default_val;
    if (strcmp(env_val, "0") == 0 || strcasecmp(env_val, "off") == 0 ||
        strcasecmp(env_val, "false") == 0 || strcasecmp(env_val, "no") == 0 ||
        strcasecmp(env_val, "disable") == 0 || strcasecmp(env_val, "disabled") == 0) {
        return false;
    }
    return true;
}

bool q4_fa_parse_rba_enable_env(const char *env_val) {
    return fa_parse_v50_enable_env(env_val, true);
}

bool q4_fa_parse_browsa_enable_env(const char *env_val) {
    return fa_parse_v50_enable_env(env_val, true);
}

uint32_t q4_fa_browsa_adaptive_page_budget(const float *r4_scores,
                                           uint32_t n_r4_blocks,
                                           uint32_t n_kv_toks,
                                           uint32_t base_topk_pages,
                                           bool browsa_enabled,
                                           bool sacred_quran_mode,
                                           float *out_conc_opt) {
    if (out_conc_opt) *out_conc_opt = 1.0f;
    if (base_topk_pages == 0u || n_kv_toks == 0u) return base_topk_pages;
    /* Strict <= 16K 0-ULP native guarantee + 100% Sacred Quran full-budget bypass! */
    if (!browsa_enabled || sacred_quran_mode || n_kv_toks < Q4_FA_BROWSA_MIN_CTX_TOKENS) {
        return base_topk_pages;
    }
    const uint32_t n_pages = ((n_kv_toks - 1u) / Q4_FA_TOKENS_PER_PAGE) + 1u;
    if (n_pages <= base_topk_pages || !r4_scores || n_r4_blocks == 0u) {
        return base_topk_pages;
    }

    uint32_t k_base = (base_topk_pages <= Q4_FA_MAX_PREFETCH_PAGES)
                    ? base_topk_pages : Q4_FA_MAX_PREFETCH_PAGES;
    if (k_base > n_pages) k_base = n_pages;

    /* Extract top-k raw page scores to evaluate BrowSA block-level score concentration. */
    fa_pscore_t heap[Q4_FA_MAX_PREFETCH_PAGES];
    uint32_t hsz = 0u;
    for (uint32_t p = 0u; p < n_pages; ++p) {
        float sc = fa_raw_page_score_from_r4(r4_scores, n_r4_blocks, p);
        if (fa_f32_nonfinite(sc)) sc = 0.0f;
        fa_pscore_t cand = { sc, p };
        fa_heap_push_or_replace(heap, &hsz, k_base, cand);
    }
    if (hsz < 8u) return base_topk_pages;
    qsort(heap, hsz, sizeof(fa_pscore_t), fa_cmp_pscore_desc);

    const uint32_t q_cnt = hsz / 4u;
    double sum_top_q = 0.0;
    double sum_all   = 0.0;
    for (uint32_t i = 0u; i < hsz; ++i) {
        double v = (heap[i].score > 0.0f) ? (double)heap[i].score : 0.0;
        sum_all += v;
        if (i < q_cnt) sum_top_q += v;
    }
    const double mean_all   = sum_all / (double)hsz;
    const double mean_top_q = sum_top_q / (double)q_cnt;
    float conc = 1.0f;
    if (mean_all > 1e-8) {
        double r = mean_top_q / mean_all;
        if (r < 1.0) r = 1.0;
        if (r > 16.0) r = 16.0;
        conc = (float)r;
    }
    if (out_conc_opt) *out_conc_opt = conc;

    /* Diffuse / flat attention (conc <= 1.25): preserve FULL base_topk_pages (0 recall loss). */
    if (conc <= 1.25f) return base_topk_pages;

    /* mnemo-kv adaptive page_frac = 3/32 (9.375% of 4 KiB pages) blended with BrowSA concentration:
     *   - Sharp concentration (conc >= 2.0) trims toward min(b_frac, 50%..75% of base_topk_pages)
     *   - Always clamped strictly inside [Q4_FA_BROWSA_MIN_PAGES, base_topk_pages] & 4 KiB pages! */
    const uint64_t b_frac_u64 = ((uint64_t)n_pages * (uint64_t)Q4_FA_BROWSA_PAGE_FRAC_NUM +
                                 (uint64_t)(Q4_FA_BROWSA_PAGE_FRAC_DEN - 1u)) /
                                (uint64_t)Q4_FA_BROWSA_PAGE_FRAC_DEN;
    uint32_t b_frac = (b_frac_u64 > (uint64_t)base_topk_pages)
                    ? base_topk_pages : (uint32_t)b_frac_u64;

    float alpha = (conc - 1.25f) / 0.75f; /* 0.0 at conc=1.25 -> 1.0 at conc>=2.0 */
    if (alpha < 0.0f) alpha = 0.0f;
    if (alpha > 1.0f) alpha = 1.0f;

    uint32_t min_floor = Q4_FA_BROWSA_MIN_PAGES;
    if (min_floor > base_topk_pages) min_floor = base_topk_pages;
    uint32_t target_sharp = base_topk_pages / 2u;
    if (b_frac < target_sharp) target_sharp = b_frac;
    if (target_sharp < min_floor) target_sharp = min_floor;

    uint32_t eff = (uint32_t)((double)base_topk_pages -
                              (double)alpha * (double)(base_topk_pages - target_sharp) + 0.5);
    if (b_frac < eff) eff = b_frac;
    if (eff < min_floor) eff = min_floor;
    if (eff > base_topk_pages) eff = base_topk_pages;
    return eff;
}

float q4_fa_rba_compute_sigma_bonus(const float *r4_scores,
                                    uint32_t n_r4_blocks,
                                    uint32_t n_kv_toks,
                                    bool rba_enabled,
                                    bool sacred_quran_mode,
                                    float requested_sigma,
                                    uint32_t min_ctx_tokens,
                                    float *out_std_opt) {
    if (out_std_opt) *out_std_opt = 0.0f;
    if (!rba_enabled || sacred_quran_mode || !r4_scores || n_r4_blocks == 0u || n_kv_toks == 0u) {
        return 0.0f;
    }
    /* Hard >= 64K context floor (caller cannot lower below 65536 -> <= 16K stays 0-ULP native!). */
    const uint32_t eff_min_ctx = (min_ctx_tokens >= Q4_FA_RBA_MIN_CTX_TOKENS)
                               ? min_ctx_tokens : Q4_FA_RBA_MIN_CTX_TOKENS;
    if (n_kv_toks < eff_min_ctx) return 0.0f;

    /* Hard +0.5 sigma ceiling (prevents +1.0 sigma coding dip). */
    float eff_sigma = (!fa_f32_nonfinite(requested_sigma) && requested_sigma > 0.0f)
                    ? requested_sigma : Q4_FA_RBA_DEFAULT_SIGMA;
    if (eff_sigma > Q4_FA_RBA_MAX_SIGMA) eff_sigma = Q4_FA_RBA_MAX_SIGMA;

    const uint32_t n_pages = ((n_kv_toks - 1u) / Q4_FA_TOKENS_PER_PAGE) + 1u;
    if (n_pages < 2u) return 0.0f;

    /* Exact double-precision Welford population mean & std over finite raw page scores. */
    double mean = 0.0;
    double m2   = 0.0;
    uint32_t cnt = 0u;
    for (uint32_t p = 0u; p < n_pages; ++p) {
        const float raw = fa_raw_page_score_from_r4(r4_scores, n_r4_blocks, p);
        if (fa_f32_nonfinite(raw)) continue;
        cnt++;
        const double x = (double)raw;
        const double delta = x - mean;
        mean += delta / (double)cnt;
        m2   += delta * (x - mean);
    }
    if (cnt < 2u) return 0.0f;
    const double var = m2 / (double)cnt;
    if (!(var > 0.0) || !isfinite(var)) return 0.0f;
    const double std = sqrt(var);
    if (!(std > 1e-8) || !isfinite(std)) return 0.0f;

    if (out_std_opt) *out_std_opt = (float)std;
    const double bonus = (double)eff_sigma * std;
    if (!(bonus > 0.0) || !isfinite(bonus)) return 0.0f;
    return (float)bonus;
}

int q4_fa_select_topk_pages_from_r4_rba(const float *r4_scores,
                                        uint32_t n_r4_blocks,
                                        uint32_t n_kv_toks,
                                        uint32_t topk_pages,
                                        uint32_t overfetch_pct,
                                        bool select_m1_p4,
                                        q4_fa_pd_lru_t *ctrl_opt,
                                        bool commit_update,
                                        q4_fa_rba_is_resident_fn res_fn_opt,
                                        void *res_ctx_opt,
                                        bool rba_enabled,
                                        bool sacred_quran_mode,
                                        float rba_sigma_bonus,
                                        uint32_t rba_min_ctx_tokens,
                                        uint32_t *out_page_ids,
                                        float *out_page_scores_opt,
                                        uint32_t *out_n_pages,
                                        uint32_t *out_misses_opt,
                                        bool *out_rba_applied_opt,
                                        float *out_rba_bonus_opt) {
    if (out_rba_applied_opt) *out_rba_applied_opt = false;
    if (out_rba_bonus_opt)   *out_rba_bonus_opt   = 0.0f;

    const float rba_bonus = q4_fa_rba_compute_sigma_bonus(
        r4_scores, n_r4_blocks, n_kv_toks,
        rba_enabled, sacred_quran_mode,
        rba_sigma_bonus, rba_min_ctx_tokens, NULL);

    /* Exact 0-ULP native delegation when ctx < 64K (incl. <= 16K), Sacred Quran, or disabled! */
    if (!(rba_bonus > 0.0f) || (!ctrl_opt && !res_fn_opt)) {
        return q4_fa_select_topk_pages_from_r4_hkv(
            r4_scores, n_r4_blocks, n_kv_toks,
            topk_pages, overfetch_pct, select_m1_p4,
            ctrl_opt, commit_update,
            out_page_ids, out_page_scores_opt, out_n_pages, out_misses_opt);
    }

    if (out_misses_opt) *out_misses_opt = 0u;
    if (!out_page_ids || !out_n_pages) return Q4_FA_ERR_INVALID_ARG;
    *out_n_pages = 0u;
    if (topk_pages == 0u || overfetch_pct > Q4_FA_OVERFETCH_MAX_PCT) return Q4_FA_ERR_INVALID_ARG;
    if (n_kv_toks == 0u) return Q4_FA_OK;
    if (n_kv_toks > Q4_FA_MAX_CTX_TOKENS) return Q4_FA_ERR_CTX_OVERFLOW;
    if (n_r4_blocks > 0u && !r4_scores) return Q4_FA_ERR_INVALID_ARG;

    const uint32_t n_pages = ((n_kv_toks - 1u) / Q4_FA_TOKENS_PER_PAGE) + 1u;
    uint32_t k_base = (topk_pages <= Q4_FA_MAX_PREFETCH_PAGES) ? topk_pages : Q4_FA_MAX_PREFETCH_PAGES;
    if (k_base > n_pages) k_base = n_pages;

    uint64_t k_want_u64 = (uint64_t)topk_pages +
                          (((uint64_t)topk_pages * (uint64_t)overfetch_pct) / 100ULL);
    if (k_want_u64 > Q4_FA_MAX_PREFETCH_PAGES) k_want_u64 = Q4_FA_MAX_PREFETCH_PAGES;
    uint32_t k_cap = (uint32_t)k_want_u64;
    if (k_cap > n_pages) k_cap = n_pages;

    float l_bar = 0.0f;
    float lam_t = 0.0f;
    bool apply_pd_bonus = false;
    if (ctrl_opt) {
        fa_pscore_t raw_heap[Q4_FA_MAX_PREFETCH_PAGES];
        uint32_t raw_hsz = 0u;
        for (uint32_t p = 0u; p < n_pages; ++p) {
            fa_pscore_t cand = { fa_raw_page_score_from_r4(r4_scores, n_r4_blocks, p), p };
            fa_heap_push_or_replace(raw_heap, &raw_hsz, k_base, cand);
        }
        if (raw_hsz > 1u) {
            const float s_min = raw_heap[0].score;
            float s_max = s_min;
            for (uint32_t i = 1u; i < raw_hsz; ++i) {
                if (raw_heap[i].score > s_max) s_max = raw_heap[i].score;
            }
            l_bar = fabsf(s_max - s_min);
            if (fa_f32_nonfinite(l_bar)) l_bar = 0.0f;
        }
        const float scale_l = (l_bar > ctrl_opt->cfg.ell0) ? l_bar : ctrl_opt->cfg.ell0;
        lam_t = (ctrl_opt->cfg.beta + ctrl_opt->pi) * scale_l;
        if (fa_f32_nonfinite(lam_t) || lam_t < 0.0f) lam_t = 0.0f;
        apply_pd_bonus = (lam_t > 0.0f && ctrl_opt->lru_used > 0u);
    }

    fa_pscore_t heap[Q4_FA_MAX_PREFETCH_PAGES];
    uint32_t hsz = 0u;
    const uint32_t tail_page = (n_kv_toks - 1u) / Q4_FA_TOKENS_PER_PAGE;
    const bool has_tail = ((n_kv_toks % Q4_FA_TOKENS_PER_PAGE) != 0u);
    bool any_res_boosted = false;

    for (uint32_t p = 0u; p < n_pages; ++p) {
        float sc = fa_raw_page_score_from_r4(r4_scores, n_r4_blocks, p);
        const bool in_pd  = (ctrl_opt != NULL && q4_fa_pd_lru_contains(ctrl_opt, p));
        const bool in_res = in_pd || (res_fn_opt != NULL && res_fn_opt(res_ctx_opt, p));
        if (apply_pd_bonus && in_pd) sc += lam_t;
        if (in_res) {
            sc += rba_bonus;
            any_res_boosted = true;
        }
        if (has_tail && p == tail_page) sc += 1.0e9f;
        fa_pscore_t cand = { sc, p };
        fa_heap_push_or_replace(heap, &hsz, k_cap, cand);
    }
    if (hsz > 1u) {
        qsort(heap, hsz, sizeof(fa_pscore_t), fa_cmp_pscore_desc);
    }

    uint32_t n_sel = 0u;
    if (select_m1_p4) {
        uint32_t seed_ids[Q4_FA_MAX_PREFETCH_PAGES];
        for (uint32_t i = 0u; i < hsz; ++i) seed_ids[i] = heap[i].page_id;
        int erc = q4_fa_expand_span_m1_p4(seed_ids, hsz, n_pages, k_cap, out_page_ids, &n_sel);
        if (erc != Q4_FA_OK) return erc;
        if (out_page_scores_opt) {
            for (uint32_t i = 0u; i < n_sel; ++i) {
                const uint32_t p = out_page_ids[i];
                float sc = fa_raw_page_score_from_r4(r4_scores, n_r4_blocks, p);
                const bool in_pd  = (ctrl_opt != NULL && q4_fa_pd_lru_contains(ctrl_opt, p));
                const bool in_res = in_pd || (res_fn_opt != NULL && res_fn_opt(res_ctx_opt, p));
                if (apply_pd_bonus && in_pd) sc += lam_t;
                if (in_res) sc += rba_bonus;
                if (has_tail && p == tail_page) sc += 1.0e9f;
                out_page_scores_opt[i] = sc;
            }
        }
    } else {
        n_sel = hsz;
        for (uint32_t i = 0u; i < n_sel; ++i) {
            out_page_ids[i] = heap[i].page_id;
            if (out_page_scores_opt) out_page_scores_opt[i] = heap[i].score;
        }
    }
    *out_n_pages = n_sel;
    if (out_rba_applied_opt) *out_rba_applied_opt = any_res_boosted;
    if (out_rba_bonus_opt)   *out_rba_bonus_opt   = any_res_boosted ? rba_bonus : 0.0f;

    if (ctrl_opt) {
        uint32_t misses = 0u;
        uint32_t hits   = 0u;
        for (uint32_t i = 0u; i < n_sel; ++i) {
            if (q4_fa_pd_lru_contains(ctrl_opt, out_page_ids[i])) hits++;
            else misses++;
        }
        if (out_misses_opt) *out_misses_opt = misses;
        if (commit_update) {
            if (ctrl_opt->steps > 0ULL || ctrl_opt->lru_used > 0u) {
                float pi_next = ctrl_opt->pi + ctrl_opt->cfg.eta * ((float)misses - ctrl_opt->cfg.kappa);
                if (fa_f32_nonfinite(pi_next) || pi_next < 0.0f) pi_next = 0.0f;
                if (pi_next > Q4_FA_PD_LRU_PI_MAX) pi_next = Q4_FA_PD_LRU_PI_MAX;
                ctrl_opt->pi = pi_next;
            }
            for (uint32_t i = n_sel; i > 0u; --i) {
                fa_pd_lru_touch(ctrl_opt, out_page_ids[i - 1u]);
            }
            ctrl_opt->last_lambda  = lam_t;
            ctrl_opt->last_l_bar   = l_bar;
            ctrl_opt->last_misses  = misses;
            ctrl_opt->last_hits    = hits;
            ctrl_opt->steps++;
            ctrl_opt->total_misses += (uint64_t)misses;
            ctrl_opt->total_hits   += (uint64_t)hits;
        }
    }
    return Q4_FA_OK;
}

uint32_t q4_fa_recommended_residual_group_pages(uint32_t n_qsa_layers,
                                                uint32_t max_ctx_toks,
                                                uint64_t max_res_bytes) {
    if (n_qsa_layers == 0u) n_qsa_layers = 1u;
    if (max_ctx_toks < Q4_FA_TOKENS_PER_PAGE) max_ctx_toks = Q4_FA_TOKENS_PER_PAGE;
    if (max_res_bytes == 0ULL) max_res_bytes = Q4_FA_RES_DEFAULT_DRAM_CAP_B;
    const uint32_t pages_cap = ((max_ctx_toks - 1u) / Q4_FA_TOKENS_PER_PAGE) + 1u;
    const uint64_t per_layer_per_grp = (uint64_t)n_qsa_layers * (uint64_t)sizeof(q4_fa_res_moment_t);
    uint64_t max_grps = (per_layer_per_grp > 0ULL) ? (max_res_bytes / per_layer_per_grp) : 1ULL;
    if (max_grps == 0ULL) max_grps = 1ULL;
    uint32_t grp = 1u;
    while (grp < Q4_FA_RES_MAX_GROUP_PAGES) {
        const uint64_t n_grps = ((uint64_t)pages_cap + (uint64_t)grp - 1ULL) / (uint64_t)grp;
        if (n_grps <= max_grps) break;
        grp <<= 1u;
    }
    return grp;
}

int q4_fa_score_fp16_idx_4h(const float q_ix_512[Q4_FA_IDX_Q_FLOATS],
                            const uint16_t *bk_f16_nx128,
                            uint32_t n_r4_blocks,
                            float *out_r4_scores) {
    if (!q_ix_512 || (n_r4_blocks > 0u && (!bk_f16_nx128 || !out_r4_scores))) {
        return Q4_FA_ERR_INVALID_ARG;
    }
    if (fa_buf_has_nonfinite(q_ix_512, Q4_FA_IDX_Q_FLOATS)) return Q4_FA_ERR_NONFINITE;
    for (uint32_t b = 0u; b < n_r4_blocks; ++b) {
        const uint16_t *bk = bk_f16_nx128 + (size_t)b * (size_t)Q4_FA_IDX_DIM;
        float k_f32[Q4_FA_IDX_DIM];
        for (uint32_t d = 0u; d < Q4_FA_IDX_DIM; ++d) {
            k_f32[d] = q4_tq_f16_to_f32(bk[d]);
        }
        float total = 0.0f;
        for (uint32_t h = 0u; h < Q4_FA_IDX_HEADS; ++h) {
            const float *qh = q_ix_512 + (size_t)h * (size_t)Q4_FA_IDX_DIM;
            float dot = 0.0f;
            for (uint32_t d = 0u; d < Q4_FA_IDX_DIM; ++d) {
                dot += qh[d] * k_f32[d];
            }
            if (dot > 0.0f) total += dot;
        }
        out_r4_scores[b] = total;
    }
    return Q4_FA_OK;
}

int q4_fa_score_fp16_idx_4h_xnor_scale(const float q_ix_512[Q4_FA_IDX_Q_FLOATS],
                                       const uint16_t *bk_f16_nx128,
                                       uint32_t n_r4_blocks,
                                       float *out_r4_scores) {
    if (!q_ix_512 || (n_r4_blocks > 0u && (!bk_f16_nx128 || !out_r4_scores))) {
        return Q4_FA_ERR_INVALID_ARG;
    }
    if (fa_buf_has_nonfinite(q_ix_512, Q4_FA_IDX_Q_FLOATS)) return Q4_FA_ERR_NONFINITE;
    static const float TWO_OVER_PI = 0.63661977236758134308f;
    float q_inv_norm[Q4_FA_IDX_HEADS];
    for (uint32_t h = 0u; h < Q4_FA_IDX_HEADS; ++h) {
        const float *qh = q_ix_512 + (size_t)h * (size_t)Q4_FA_IDX_DIM;
        double qn2 = 0.0;
        for (uint32_t d = 0u; d < Q4_FA_IDX_DIM; ++d) {
            qn2 += (double)qh[d] * (double)qh[d];
        }
        q_inv_norm[h] = (qn2 > 1e-24) ? (float)(1.0 / sqrt(qn2)) : 0.0f;
    }
    for (uint32_t b = 0u; b < n_r4_blocks; ++b) {
        const uint16_t *bk = bk_f16_nx128 + (size_t)b * (size_t)Q4_FA_IDX_DIM;
        float k_f32[Q4_FA_IDX_DIM];
        double kn2 = 0.0;
        for (uint32_t d = 0u; d < Q4_FA_IDX_DIM; ++d) {
            float kv = q4_tq_f16_to_f32(bk[d]);
            k_f32[d] = kv;
            kn2 += (double)kv * (double)kv;
        }
        if (kn2 <= 1e-24) {
            out_r4_scores[b] = 0.0f;
            continue;
        }
        const float k_inv = (float)(1.0 / sqrt(kn2));
        float total = 0.0f;
        for (uint32_t h = 0u; h < Q4_FA_IDX_HEADS; ++h) {
            if (q_inv_norm[h] == 0.0f) continue;
            const float *qh = q_ix_512 + (size_t)h * (size_t)Q4_FA_IDX_DIM;
            double dot = 0.0;
            for (uint32_t d = 0u; d < Q4_FA_IDX_DIM; ++d) {
                dot += (double)qh[d] * (double)k_f32[d];
            }
            if (dot <= 0.0) continue;
            float c = (float)(dot * (double)q_inv_norm[h] * (double)k_inv);
            if (c > 1.0f) c = 1.0f;
            else if (c < -1.0f) c = -1.0f;
            float ang = TWO_OVER_PI * asinf(c);
            if (ang > 0.0f) total += ang;
        }
        out_r4_scores[b] = total;
    }
    return Q4_FA_OK;
}

int q4_fa_validate_idx_page4k(const q4_fa_idx_spill_page_t *page,
                              uint16_t expected_layer_slot,
                              uint32_t expected_cold_page_idx,
                              uint16_t expected_fmt) {
    if (!page) return Q4_FA_ERR_INVALID_ARG;
    if (page->hdr.magic != Q4_FA_IDX_PAGE_MAGIC ||
        page->hdr.version != Q4_FA_IDX_PAGE_VERSION ||
        page->tail_magic != Q4_FA_IDX_PAGE_TAIL_MAGIC) {
        return Q4_FA_ERR_TORN_PAGE;
    }
    if (page->tail_write_seq_lo != (uint32_t)(page->hdr.write_seq & 0xFFFFFFFFULL)) {
        return Q4_FA_ERR_TORN_PAGE;
    }
    uint32_t max_blks = Q4_FA_IDX_SPILL_TQ4B_PER_PAGE;
    if (expected_fmt == Q4_FA_IDX_SPILL_FMT_FP16) {
        max_blks = Q4_FA_IDX_SPILL_FP16_PER_PAGE;
    } else if (expected_fmt == (uint16_t)Q4_FA_IDX_MODE_XNOR1B) {
        max_blks = Q4_FA_IDX_SPILL_XNOR_PER_PAGE;
    }
    if (page->hdr.layer_slot != expected_layer_slot ||
        page->hdr.cold_page_idx != expected_cold_page_idx ||
        page->hdr.idx_mode != expected_fmt ||
        page->hdr.n_blocks == 0u || page->hdr.n_blocks > max_blks) {
        return Q4_FA_ERR_TORN_PAGE;
    }
    const uint32_t hcrc = q4_fa_crc32(&page->hdr, offsetof(q4_fa_idx_page_hdr_t, header_crc32));
    if (hcrc != page->hdr.header_crc32) return Q4_FA_ERR_TORN_PAGE;
    const uint32_t pcrc = q4_fa_crc32(page->payload, sizeof(page->payload));
    if (pcrc != page->hdr.payload_crc32) return Q4_FA_ERR_TORN_PAGE;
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

    /* Resident QSA Indexer: TQ-4b (68 B/blk) OR v4.1 1-bit XNOR (16 B/blk)
     * plus optional v4.1 Task V41-5 O_DIRECT cold indexer spill past idx_ram_cap! */
    uint32_t                idx_cap_blocks;
    uint32_t                idx_ram_cap;        /* <= idx_cap_blocks (bounded when enable_idx_spill) */
    q4_tq_idx_tq4b_blk_t   *idx_tq4b;           /* [idx_ram_cap] when idx_mode == TQ4B */
    q4_fa_xnor128_blk_t    *idx_xnor128;        /* [idx_ram_cap] when idx_mode == XNOR1B */
    uint32_t                idx_spill_pages_cap;
    uint64_t               *idx_spill_page_off; /* [idx_spill_pages_cap] UINT64_MAX = unwritten */
    q4_fa_idx_spill_page_t *idx_spill_open_pg;  /* 4 KiB-aligned staging page (NULL if !idx_spill) */
    uint32_t                idx_spill_open_id;
    uint16_t                idx_spill_open_n;
    float                   idx_tail_acc[Q4_FA_IDX_DIM];
    uint32_t                idx_tail_cnt;

    /* v4.1/v4.2 HKV Guarded Working-Set Reuse (R in [1..8] or guarded R<=16 + layer stagger) */
    uint32_t                hkv_cached_pages[Q4_FA_MAX_PREFETCH_PAGES];
    uint32_t                hkv_cached_n_pages;
    uint32_t                hkv_steps_since_refresh;
    uint32_t                hkv_cached_seq_len;
    float                   hkv_last_q_ix[Q4_FA_IDX_Q_FLOATS];
    bool                    hkv_working_set_valid;
    bool                    hkv_stagger_seeded;

    /* v4.1 Card 3 Primal-Dual LRU Controller (allocated only when enable_pd_lru) */
    q4_fa_pd_lru_t       *pd_lru;

    /* v4.1 Card 2 Exact-Mean Post-RoPE Residual Moments (allocated only when enable_residual_mean) */
    q4_fa_res_moment_t   *res_moments;         /* [res_n_groups] */
    uint8_t              *res_page_in_moments; /* [(pages_cap + 7) / 8] committed page bitmap */
    uint32_t              res_group_pages;
    uint32_t              res_n_groups;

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
    char               spill_dir[512];
    char               spill_path[512];
    bool               owns_spill_file;
    bool               unlinked_on_open;
    bool               archive_exported;
    int                spill_fd;
    bool               spill_o_direct;
    bool               io_uring_probed;
    bool               io_uring_avail;
    q4_fa_io_backend_t active_backend;
    uint64_t           next_disk_off;
    uint64_t           next_write_seq;
    uint64_t           next_ticket_id;
    uint64_t           spill_file_gen;
    uint64_t           idx_spill_file_gen;

    /* Reusable 4 KiB-aligned bounce buffers:
     *   sync_io_buf  : sync cold-miss pread under lock
     *   write_io_buf : HKV #54 deadlock-free unlocked pwrite buffer (serialized by write_in_progress) */
    q4_fa_ufs_page_t       *sync_io_buf;
    q4_fa_ufs_page_t       *write_io_buf;
    q4_fa_ufs_page_t       *write_plain_buf;
    bool                    write_in_progress;
    uint64_t                writing_key;

    /* HKV #62: Latched spill write error state */
    int32_t                 last_async_write_err;
    uint64_t                async_write_err_count;
    bool                    write_fault_latched;

    /* Optional v4.1 Task V41-5 O_DIRECT Cold QSAIndexer Spill File (256K-1M contexts) */
    char                    idx_spill_path[512];
    bool                    owns_idx_spill_file;
    bool                    idx_unlinked_on_open;
    int                     idx_spill_fd;
    bool                    idx_spill_o_direct;
    uint64_t                idx_next_disk_off;
    uint64_t                idx_next_write_seq;
    q4_fa_idx_spill_page_t *idx_sync_io_buf;

    /* Reusable residual moment scratch (allocated only when enable_residual_mean):
     *   res_scratch_a/b      : writer-only (protected across unlocked pwrite by write_in_progress)
     *   res_scratch_reader   : reader-only inside q4_fa_verify_and_attend_d0 under fa->mu */
    q4_fa_res_moment_t *res_scratch_a;
    q4_fa_res_moment_t *res_scratch_b;
    q4_fa_res_moment_t *res_scratch_reader;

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

    /* Optional zero-link-dep ephemeral AEAD hooks for 4 KiB UFS page encryption */
    q4_fa_aead_hooks_t aead_hooks;
    bool               has_aead_hooks;

    /* Telemetry */
    q4_fa_stats_t      stats;
};

static inline void fa_aead_hooks_snapshot_locked(const q4_flashadapter_kv_t *fa,
                                                 q4_fa_aead_hooks_t *out,
                                                 bool *out_has) {
    memset(out, 0, sizeof(*out));
    *out_has = false;
    if (fa && fa->has_aead_hooks) {
        *out     = fa->aead_hooks;
        *out_has = true;
        if (out->retain && out->ctx) out->retain(out->ctx);
    }
}

static inline void fa_aead_hooks_release_snap(q4_fa_aead_hooks_t *h, bool has) {
    if (has && h && h->release && h->ctx) {
        h->release(h->ctx);
    }
}

/* Seal page->tokens[8] (3,776 B) in-place with AES-256-GCM using hdr.reserved[0..7]
 * for (nonce[12], tag[16], epoch[4]) + Q4_FA_PAGE_FLAG_AEAD_GCM, then refresh CRCs. */
static int fa_aead_seal_page_inplace(const q4_fa_aead_hooks_t *hooks,
                                     bool has_hooks,
                                     q4_fa_ufs_page_t *page,
                                     bool *out_sealed) {
    if (out_sealed) *out_sealed = false;
    if (!has_hooks || !hooks || !hooks->is_active || !hooks->seal_buf || !page) {
        return Q4_FA_OK;
    }
    if (!hooks->is_active(hooks->ctx)) return Q4_FA_OK;

    uint16_t orig_flags = page->hdr.flags;
    page->hdr.flags = (uint16_t)(orig_flags | Q4_FA_PAGE_FLAG_AEAD_GCM);
    /* Bind immutable header fields [0..23] (magic, ver, layer_slot, page_id, valid_tokens, flags, write_seq) */
    uint8_t aad[24];
    memcpy(aad, &page->hdr, sizeof(aad));
    uint8_t nonce[12], tag[16];
    uint32_t epoch = 0u;
    int rc = hooks->seal_buf(hooks->ctx, aad, sizeof(aad),
                             (const uint8_t *)page->tokens, sizeof(page->tokens),
                             nonce, (uint8_t *)page->tokens, tag, &epoch);
    if (rc != 0) {
        page->hdr.flags = orig_flags;
        return Q4_FA_ERR_IO;
    }
    memcpy(&page->hdr.reserved[0], nonce, 12u);
    memcpy(&page->hdr.reserved[3], tag, 16u);
    page->hdr.reserved[7]   = epoch;
    page->hdr.payload_crc32 = q4_fa_crc32(page->tokens, sizeof(page->tokens));
    page->hdr.header_crc32  = q4_fa_crc32(&page->hdr, offsetof(q4_fa_page_hdr_t, header_crc32));
    if (out_sealed) *out_sealed = true;
    return Q4_FA_OK;
}

/* Authenticate & decrypt an AEAD-sealed 4 KiB page in-place back to plaintext TQ-K4V3. */
static int fa_aead_open_page_inplace(const q4_fa_aead_hooks_t *hooks,
                                     bool has_hooks,
                                     q4_fa_ufs_page_t *page,
                                     bool *out_opened,
                                     bool *out_auth_rejected) {
    if (out_opened) *out_opened = false;
    if (out_auth_rejected) *out_auth_rejected = false;
    if (!page) return Q4_FA_ERR_INVALID_ARG;
    if ((page->hdr.flags & Q4_FA_PAGE_FLAG_AEAD_GCM) == 0u) {
        if (has_hooks && hooks && hooks->is_active && hooks->is_active(hooks->ctx)) {
            memset(page->tokens, 0, sizeof(page->tokens));
            if (out_auth_rejected) *out_auth_rejected = true;
            return Q4_FA_ERR_TORN_PAGE;
        }
        return Q4_FA_OK;
    }
    if (!has_hooks || !hooks || !hooks->open_buf) {
        memset(page->tokens, 0, sizeof(page->tokens));
        if (out_auth_rejected) *out_auth_rejected = true;
        return Q4_FA_ERR_TORN_PAGE;
    }
    uint8_t aad[24];
    memcpy(aad, &page->hdr, sizeof(aad));
    uint8_t nonce[12], tag[16];
    memcpy(nonce, &page->hdr.reserved[0], 12u);
    memcpy(tag, &page->hdr.reserved[3], 16u);
    uint32_t epoch = page->hdr.reserved[7];
    int rc = hooks->open_buf(hooks->ctx, epoch, nonce, aad, sizeof(aad),
                             (const uint8_t *)page->tokens, sizeof(page->tokens),
                             tag, (uint8_t *)page->tokens);
    if (rc != 0) {
        memset(page->tokens, 0, sizeof(page->tokens));
        if (out_auth_rejected) *out_auth_rejected = true;
        return Q4_FA_ERR_TORN_PAGE;
    }
    page->hdr.flags = (uint16_t)(page->hdr.flags & (uint16_t)(~Q4_FA_PAGE_FLAG_AEAD_GCM));
    memset(page->hdr.reserved, 0, sizeof(page->hdr.reserved));
    page->hdr.payload_crc32 = q4_fa_crc32(page->tokens, sizeof(page->tokens));
    page->hdr.header_crc32  = q4_fa_crc32(&page->hdr, offsetof(q4_fa_page_hdr_t, header_crc32));
    if (out_opened) *out_opened = true;
    return Q4_FA_OK;
}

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
    /* Android Zygote seccomp raises SIGSYS on io_uring_setup instead of
     * returning -EPERM/-ENOSYS. Skip the probe in app processes. The live
     * FlashAdapter I/O path already uses the async pread worker pool. */
#if defined(__ANDROID__)
    return false;
#elif Q4_FA_HAS_IO_URING_HDR && defined(SYS_io_uring_setup)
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

static uint64_t fa_temp_entropy_u64(void) {
    uint64_t v = 0ULL;
#if defined(__linux__) && defined(SYS_getrandom)
    if (syscall(SYS_getrandom, &v, sizeof(v), 0u) != (long)sizeof(v)) {
        v = 0ULL;
    }
#elif defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
    arc4random_buf(&v, sizeof(v));
#endif
    static _Atomic uint64_t s_ctr = 0ULL;
    uint64_t seq = atomic_fetch_add_explicit(&s_ctr, 1ULL, memory_order_relaxed) + 1ULL;
    struct timespec ts = { 0, 0 };
    (void)clock_gettime(CLOCK_MONOTONIC, &ts);
    struct timespec tr = { 0, 0 };
    (void)clock_gettime(CLOCK_REALTIME, &tr);
    v ^= (((uint64_t)ts.tv_sec * 1000000000ULL) + (uint64_t)ts.tv_nsec)
       ^ (((uint64_t)tr.tv_sec * 1000000000ULL) + (uint64_t)tr.tv_nsec)
       ^ ((uint64_t)getpid() << 32u)
       ^ (seq * 0x9E3779B97F4A7C15ULL);
    v = (v ^ (v >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    v = (v ^ (v >> 27u)) * 0x94D049BB133111EBULL;
    v ^= (v >> 31u);
    return (v != 0ULL) ? v : 0xA0761D6478BD642FULL;
}

static const char *fa_resolve_temp_dir(void) {
    const char *d = getenv("HARMONY_CACHE_DIR");
    if (d && d[0]) return d;
    d = getenv("TMPDIR");
    if (d && d[0]) return d;
#if defined(__ANDROID__)
    return NULL;
#else
    return "/tmp";
#endif
}

static int fa_open_exclusive_nofollow(const char *path, bool want_o_direct, bool *out_o_direct) {
    if (out_o_direct) *out_o_direct = false;
    const int base_flags = O_CREAT | O_EXCL | O_RDWR | O_NOFOLLOW | O_CLOEXEC;
#if O_DIRECT != 0
    if (want_o_direct) {
        int fd = open(path, base_flags | O_DIRECT, 0600);
        if (fd >= 0) {
            if (out_o_direct) *out_o_direct = true;
            return fd;
        }
        if (errno == EEXIST || errno == ELOOP || errno == ENOENT || errno == EACCES) {
            return -1;
        }
    }
#else
    (void)want_o_direct;
#endif
    return open(path, base_flags, 0600);
}

static int fa_open_spill_path_secure(char *path_buf, size_t path_cap,
                                     const char *prefix, bool want_o_direct,
                                     bool *out_owns, int *out_fd, bool *out_o_direct) {
    int fd = -1;
    bool od = false;
    if (!path_buf[0]) {
        const char *tmp_dir = fa_resolve_temp_dir();
        if (!tmp_dir) return Q4_FA_ERR_IO;
        for (int attempt = 0; attempt < 32; attempt++) {
            uint64_t rnd = fa_temp_entropy_u64();
            int wr = snprintf(path_buf, path_cap, "%s/%s_%016llx.bin",
                              tmp_dir, prefix, (unsigned long long)rnd);
            if (wr <= 0 || (size_t)wr >= path_cap) {
                path_buf[0] = '\0';
                return Q4_FA_ERR_IO;
            }
            fd = fa_open_exclusive_nofollow(path_buf, want_o_direct, &od);
            if (fd >= 0) {
                *out_owns = true;
                break;
            }
            if (errno != EEXIST) {
                path_buf[0] = '\0';
                return Q4_FA_ERR_IO;
            }
        }
        if (fd < 0) {
            path_buf[0] = '\0';
            return Q4_FA_ERR_IO;
        }
    } else {
        struct stat st;
        if (lstat(path_buf, &st) == 0) {
            if (!S_ISREG(st.st_mode)) return Q4_FA_ERR_IO; /* Refuse symlinks / non-regular files */
            if (unlink(path_buf) != 0) return Q4_FA_ERR_IO;
        } else if (errno != ENOENT) {
            return Q4_FA_ERR_IO;
        }
        fd = fa_open_exclusive_nofollow(path_buf, want_o_direct, &od);
        if (fd < 0) return Q4_FA_ERR_IO;
    }
    *out_fd = fd;
    *out_o_direct = od;
    return Q4_FA_OK;
}

static int fa_ensure_spill_file_locked(q4_flashadapter_kv_t *fa) {
    if (fa->spill_fd >= 0) return Q4_FA_OK;
    if (!fa->cfg.enable_spill) return Q4_FA_ERR_IO;

    int fd = -1;
    bool od = false;
    int rc = fa_open_spill_path_secure(fa->spill_path, sizeof(fa->spill_path),
                                       "q4_fa_kv_spill", fa->cfg.use_o_direct,
                                       &fa->owns_spill_file, &fd, &od);
    if (rc != Q4_FA_OK) return rc;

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

/* Coalesced contiguous 4 KiB-aligned O_DIRECT pread() run (up to 16 pages = 64 KiB / 1 syscall!). */
static int fa_pread_pages4k_run(int fd, bool o_direct, uint64_t off,
                                q4_fa_ufs_page_t *out_pages, uint32_t n_pages) {
    if (fd < 0 || !out_pages || n_pages == 0u) return Q4_FA_ERR_INVALID_ARG;
    if ((off & (Q4_FA_PAGE_BYTES - 1ULL)) != 0ULL) return Q4_FA_ERR_ALIGN;
    if (o_direct && (((uintptr_t)out_pages & (Q4_FA_PAGE_BYTES - 1u)) != 0u)) {
        return Q4_FA_ERR_ALIGN;
    }
    size_t total = 0u;
    if (!fa_mul_size((size_t)n_pages, (size_t)Q4_FA_PAGE_BYTES, &total)) {
        return Q4_FA_ERR_OVERFLOW;
    }
    uint8_t *buf = (uint8_t *)out_pages;
    size_t done = 0u;
    while (done < total) {
        ssize_t r = pread(fd, buf + done, total - done, (off_t)(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return Q4_FA_ERR_IO;
        }
        if (r == 0) return Q4_FA_ERR_TORN_PAGE;
        done += (size_t)r;
    }
#if defined(POSIX_FADV_DONTNEED)
    if (!o_direct) {
        (void)posix_fadvise(fd, (off_t)off, (off_t)total, POSIX_FADV_DONTNEED);
    }
#endif
    return Q4_FA_OK;
}

/* ---- Optional O_DIRECT Cold QSAIndexer Exact-FP16 Spill Helpers (HKV v0.2.0, 256K-1M) ---- */

static inline uint32_t fa_idx_blks_per_spill_page(q4_fa_idx_mode_t mode) {
    (void)mode;
    return Q4_FA_IDX_SPILL_FP16_PER_PAGE; /* 15 x exact FP16[128] (256 B) = 3,840 B / 4 KiB page! */
}

static int fa_ensure_idx_spill_file_locked(q4_flashadapter_kv_t *fa) {
    if (fa->idx_spill_fd >= 0) return Q4_FA_OK;
    if (!fa->cfg.enable_idx_spill) return Q4_FA_ERR_IO;

    int fd = -1;
    bool od = false;
    int rc = fa_open_spill_path_secure(fa->idx_spill_path, sizeof(fa->idx_spill_path),
                                       "q4_fa_idx_spill", fa->cfg.use_o_direct,
                                       &fa->owns_idx_spill_file, &fd, &od);
    if (rc != Q4_FA_OK) return rc;

    fa->idx_spill_fd       = fd;
    fa->idx_spill_o_direct = od;
    if (fa->cfg.unlink_on_open && unlink(fa->idx_spill_path) == 0) {
        fa->idx_unlinked_on_open = true;
    }
    return Q4_FA_OK;
}

static int fa_pwrite_idx_page4k(int fd, bool o_direct, uint64_t off,
                                const q4_fa_idx_spill_page_t *page) {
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

static int fa_pread_idx_page4k(int fd, bool o_direct, uint64_t off,
                               q4_fa_idx_spill_page_t *out_page) {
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
        if (r == 0) return Q4_FA_ERR_TORN_PAGE;
        done += (size_t)r;
    }
#if defined(POSIX_FADV_DONTNEED)
    if (!o_direct) {
        (void)posix_fadvise(fd, (off_t)off, (off_t)Q4_FA_PAGE_BYTES, POSIX_FADV_DONTNEED);
    }
#endif
    return Q4_FA_OK;
}

static int fa_idx_flush_open_page_locked(q4_flashadapter_kv_t *fa, uint32_t qsa_slot) {
    fa_layer_state_t *ls = &fa->layers[qsa_slot];
    if (!ls->idx_spill_open_pg || ls->idx_spill_open_id == Q4_FA_INVALID_U32 ||
        ls->idx_spill_open_n == 0u) {
        return Q4_FA_OK;
    }
    const uint32_t cpg = ls->idx_spill_open_id;
    if (cpg >= ls->idx_spill_pages_cap || !ls->idx_spill_page_off) {
        return Q4_FA_ERR_CTX_OVERFLOW;
    }
    int rc = fa_ensure_idx_spill_file_locked(fa);
    if (rc != Q4_FA_OK) return rc;

    const uint32_t bpp = Q4_FA_IDX_SPILL_FP16_PER_PAGE;
    const uint64_t wseq = fa->idx_next_write_seq++;
    q4_fa_idx_spill_page_t *pg = ls->idx_spill_open_pg;
    memset(&pg->hdr, 0, sizeof(pg->hdr));
    pg->hdr.magic         = Q4_FA_IDX_PAGE_MAGIC;
    pg->hdr.version       = Q4_FA_IDX_PAGE_VERSION;
    pg->hdr.layer_slot    = (uint16_t)qsa_slot;
    pg->hdr.cold_page_idx = cpg;
    pg->hdr.base_r4_blk   = ls->idx_ram_cap + cpg * bpp;
    pg->hdr.n_blocks      = ls->idx_spill_open_n;
    pg->hdr.idx_mode      = Q4_FA_IDX_SPILL_FMT_FP16; /* HKV v0.2.0: exact FP16 bk (0 rank drift!) */
    pg->hdr.payload_crc32 = q4_fa_crc32(pg->payload, sizeof(pg->payload));
    pg->hdr.write_seq     = wseq;
    pg->hdr.header_crc32  = q4_fa_crc32(&pg->hdr, offsetof(q4_fa_idx_page_hdr_t, header_crc32));
    pg->tail_write_seq_lo = (uint32_t)(wseq & 0xFFFFFFFFULL);
    pg->tail_magic        = Q4_FA_IDX_PAGE_TAIL_MAGIC;

    uint64_t off = ls->idx_spill_page_off[cpg];
    const bool is_new = (off == UINT64_MAX);
    if (is_new) {
        uint64_t next_off = 0ULL;
        if (!fa_add_u64(fa->idx_next_disk_off, (uint64_t)Q4_FA_PAGE_BYTES, &next_off)) {
            return Q4_FA_ERR_OVERFLOW;
        }
        off = fa->idx_next_disk_off;
    }

    rc = fa_pwrite_idx_page4k(fa->idx_spill_fd, fa->idx_spill_o_direct, off, pg);
    if (rc != Q4_FA_OK) {
        fa->stats.io_errors++;
        fa->last_async_write_err  = (int32_t)rc;
        fa->async_write_err_count++;
        fa->write_fault_latched   = true;
        fa->stats.last_async_write_err  = fa->last_async_write_err;
        fa->stats.async_write_err_count = fa->async_write_err_count;
        fa->stats.write_fault_latched   = true;
        return rc;
    }
    if (is_new) {
        ls->idx_spill_page_off[cpg] = off;
        fa->idx_next_disk_off += (uint64_t)Q4_FA_PAGE_BYTES;
    }
    fa->stats.idx_pages_spilled++;
    fa->stats.idx_bytes_written += Q4_FA_PAGE_BYTES;
    ls->idx_spill_open_id = Q4_FA_INVALID_U32;
    ls->idx_spill_open_n  = 0u;
    return Q4_FA_OK;
}

static int fa_idx_store_cold_fp16_locked(q4_flashadapter_kv_t *fa,
                                         uint32_t qsa_slot,
                                         uint32_t r4_blk_id,
                                         const float vec_128[Q4_FA_IDX_DIM]) {
    fa_layer_state_t *ls = &fa->layers[qsa_slot];
    if (!fa->cfg.enable_idx_spill || !ls->idx_spill_open_pg || !ls->idx_spill_page_off) {
        return Q4_FA_ERR_CTX_OVERFLOW;
    }
    if (fa_buf_has_nonfinite(vec_128, Q4_FA_IDX_DIM)) return Q4_FA_ERR_NONFINITE;
    const uint32_t bpp      = Q4_FA_IDX_SPILL_FP16_PER_PAGE;
    const uint32_t cold_blk = r4_blk_id - ls->idx_ram_cap;
    const uint32_t cpg      = cold_blk / bpp;
    const uint32_t coff     = cold_blk % bpp;
    if (cpg >= ls->idx_spill_pages_cap) return Q4_FA_ERR_CTX_OVERFLOW;

    if (ls->idx_spill_open_id != cpg) {
        int frc = fa_idx_flush_open_page_locked(fa, qsa_slot);
        if (frc != Q4_FA_OK) return frc;
        if (ls->idx_spill_page_off[cpg] != UINT64_MAX && fa->idx_spill_fd >= 0) {
            int rrc = fa_pread_idx_page4k(fa->idx_spill_fd, fa->idx_spill_o_direct,
                                          ls->idx_spill_page_off[cpg], ls->idx_spill_open_pg);
            if (rrc == Q4_FA_OK) {
                rrc = q4_fa_validate_idx_page4k(ls->idx_spill_open_pg, (uint16_t)qsa_slot,
                                                cpg, Q4_FA_IDX_SPILL_FMT_FP16);
            }
            if (rrc != Q4_FA_OK) {
                if (rrc == Q4_FA_ERR_TORN_PAGE) fa->stats.torn_read_rejects++;
                else fa->stats.io_errors++;
                return rrc;
            }
            fa->stats.idx_bytes_read += Q4_FA_PAGE_BYTES;
            ls->idx_spill_open_n = ls->idx_spill_open_pg->hdr.n_blocks;
        } else {
            memset(ls->idx_spill_open_pg, 0, sizeof(q4_fa_idx_spill_page_t));
            ls->idx_spill_open_n = 0u;
        }
        ls->idx_spill_open_id = cpg;
    }

    uint16_t bk_f16[Q4_FA_IDX_DIM];
    for (uint32_t d = 0u; d < Q4_FA_IDX_DIM; ++d) {
        bk_f16[d] = q4_tq_f32_to_f16(vec_128[d]);
    }
    memcpy(ls->idx_spill_open_pg->payload + (size_t)coff * (size_t)Q4_FA_IDX_SPILL_FP16_BYTES,
           bk_f16, (size_t)Q4_FA_IDX_SPILL_FP16_BYTES);
    if ((uint16_t)(coff + 1u) > ls->idx_spill_open_n) {
        ls->idx_spill_open_n = (uint16_t)(coff + 1u);
    }
    if (coff + 1u == bpp) {
        return fa_idx_flush_open_page_locked(fa, qsa_slot);
    }
    return Q4_FA_OK;
}

static int fa_idx_score_payload_chunk(const float q_ix_512[Q4_FA_IDX_Q_FLOATS],
                                      uint16_t fmt,
                                      bool xnor_scale,
                                      const uint8_t *payload,
                                      uint32_t n_blks,
                                      float *out_scores) {
    if (n_blks == 0u) return Q4_FA_OK;
    if (fmt == Q4_FA_IDX_SPILL_FMT_FP16) {
        if (n_blks > Q4_FA_IDX_SPILL_FP16_PER_PAGE) return Q4_FA_ERR_INVALID_ARG;
        uint16_t tmp[Q4_FA_IDX_SPILL_FP16_PER_PAGE * Q4_FA_IDX_DIM];
        memcpy(tmp, payload, (size_t)n_blks * (size_t)Q4_FA_IDX_SPILL_FP16_BYTES);
        return xnor_scale
             ? q4_fa_score_fp16_idx_4h_xnor_scale(q_ix_512, tmp, n_blks, out_scores)
             : q4_fa_score_fp16_idx_4h(q_ix_512, tmp, n_blks, out_scores);
    }
    if (fmt == (uint16_t)Q4_FA_IDX_MODE_XNOR1B) {
        if (n_blks > Q4_FA_IDX_SPILL_XNOR_PER_PAGE) return Q4_FA_ERR_INVALID_ARG;
        q4_fa_xnor128_blk_t tmp[Q4_FA_IDX_SPILL_XNOR_PER_PAGE];
        memcpy(tmp, payload, (size_t)n_blks * sizeof(q4_fa_xnor128_blk_t));
        return q4_fa_score_xnor128_idx_4h(q_ix_512, tmp, n_blks, out_scores);
    }
    if (n_blks > Q4_FA_IDX_SPILL_TQ4B_PER_PAGE) return Q4_FA_ERR_INVALID_ARG;
    q4_tq_idx_tq4b_blk_t tmp[Q4_FA_IDX_SPILL_TQ4B_PER_PAGE];
    memcpy(tmp, payload, (size_t)n_blks * sizeof(q4_tq_idx_tq4b_blk_t));
    return q4_fa_score_tq4b_idx_4h(q_ix_512, tmp, n_blks, out_scores);
}

/* Score all n_r4 blocks for qsa_slot: hot RAM blocks [0..idx_ram_cap) + optional
 * O_DIRECT cold exact-FP16 spilled indexer pages [idx_ram_cap..n_r4). Caller holds fa->mu. */
static int fa_score_layer_idx_locked(q4_flashadapter_kv_t *fa,
                                     uint32_t qsa_slot,
                                     const float q_ix_512[Q4_FA_IDX_Q_FLOATS],
                                     uint32_t n_r4,
                                     float *out_r4_scores) {
    if (n_r4 == 0u) return Q4_FA_OK;
    fa_layer_state_t *ls = &fa->layers[qsa_slot];
    if (n_r4 > ls->idx_cap_blocks) {
        memset(out_r4_scores + ls->idx_cap_blocks, 0,
               (size_t)(n_r4 - ls->idx_cap_blocks) * sizeof(float));
        n_r4 = ls->idx_cap_blocks;
    }

    const uint32_t n_hot = (n_r4 < ls->idx_ram_cap) ? n_r4 : ls->idx_ram_cap;
    if (n_hot > 0u) {
        int hrc = Q4_FA_ERR_INVALID_ARG;
        if (fa->cfg.idx_mode == Q4_FA_IDX_MODE_XNOR1B && ls->idx_xnor128) {
            hrc = q4_fa_score_xnor128_idx_4h(q_ix_512, ls->idx_xnor128, n_hot, out_r4_scores);
        } else if (ls->idx_tq4b) {
            hrc = q4_fa_score_tq4b_idx_4h(q_ix_512, ls->idx_tq4b, n_hot, out_r4_scores);
        }
        if (hrc != Q4_FA_OK) return hrc;
    }

    if (n_r4 <= ls->idx_ram_cap) return Q4_FA_OK;
    if (!fa->cfg.enable_idx_spill || !ls->idx_spill_page_off || !fa->idx_sync_io_buf) {
        memset(out_r4_scores + n_hot, 0, (size_t)(n_r4 - n_hot) * sizeof(float));
        return Q4_FA_OK;
    }

    const uint32_t bpp       = Q4_FA_IDX_SPILL_FP16_PER_PAGE;
    const uint32_t n_cold    = n_r4 - ls->idx_ram_cap;
    const uint32_t n_cold_pg = (n_cold + bpp - 1u) / bpp;
    const bool     use_xnor_scale = (fa->cfg.idx_mode == Q4_FA_IDX_MODE_XNOR1B);

    for (uint32_t cpg = 0u; cpg < n_cold_pg; ++cpg) {
        const uint32_t base_blk = ls->idx_ram_cap + cpg * bpp;
        const uint32_t rem      = n_r4 - base_blk;
        const uint32_t want     = (rem < bpp) ? rem : bpp;

        if (ls->idx_spill_open_pg && ls->idx_spill_open_id == cpg && ls->idx_spill_open_n > 0u) {
            const uint32_t avail = (want < (uint32_t)ls->idx_spill_open_n)
                                 ? want : (uint32_t)ls->idx_spill_open_n;
            int crc = fa_idx_score_payload_chunk(q_ix_512, Q4_FA_IDX_SPILL_FMT_FP16,
                                                 use_xnor_scale,
                                                 ls->idx_spill_open_pg->payload,
                                                 avail, out_r4_scores + base_blk);
            if (crc != Q4_FA_OK) return crc;
            if (avail < want) {
                memset(out_r4_scores + base_blk + avail, 0, (size_t)(want - avail) * sizeof(float));
            }
        } else if (cpg < ls->idx_spill_pages_cap &&
                   ls->idx_spill_page_off[cpg] != UINT64_MAX &&
                   fa->idx_spill_fd >= 0) {
            int rrc = fa_pread_idx_page4k(fa->idx_spill_fd, fa->idx_spill_o_direct,
                                          ls->idx_spill_page_off[cpg], fa->idx_sync_io_buf);
            if (rrc == Q4_FA_OK) {
                rrc = q4_fa_validate_idx_page4k(fa->idx_sync_io_buf, (uint16_t)qsa_slot,
                                                cpg, Q4_FA_IDX_SPILL_FMT_FP16);
            }
            if (rrc != Q4_FA_OK) {
                if (rrc == Q4_FA_ERR_TORN_PAGE) fa->stats.torn_read_rejects++;
                else fa->stats.io_errors++;
                return rrc;
            }
            fa->stats.idx_bytes_read += Q4_FA_PAGE_BYTES;
            const uint32_t avail = (want < (uint32_t)fa->idx_sync_io_buf->hdr.n_blocks)
                                 ? want : (uint32_t)fa->idx_sync_io_buf->hdr.n_blocks;
            int crc = fa_idx_score_payload_chunk(q_ix_512, Q4_FA_IDX_SPILL_FMT_FP16,
                                                 use_xnor_scale,
                                                 fa->idx_sync_io_buf->payload,
                                                 avail, out_r4_scores + base_blk);
            if (crc != Q4_FA_OK) return crc;
            if (avail < want) {
                memset(out_r4_scores + base_blk + avail, 0, (size_t)(want - avail) * sizeof(float));
            }
        } else {
            memset(out_r4_scores + base_blk, 0, (size_t)want * sizeof(float));
        }
    }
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
        q4_fa_aead_hooks_t ah;
        bool has_ah = false;
        fa_aead_hooks_snapshot_locked(fa, &ah, &has_ah);
        pthread_mutex_unlock(&fa->mu);

        int rc = Q4_FA_ERR_OOM;
        bool aead_opened = false, aead_rej = false;
        if (bounce) {
            rc = fa_pread_page4k(fd, o_direct, job.disk_off, bounce);
            if (rc == Q4_FA_OK) {
                rc = q4_fa_validate_page4k(bounce, job.layer_slot, job.page_id);
            }
            if (rc == Q4_FA_OK) {
                rc = fa_aead_open_page_inplace(&ah, has_ah, bounce, &aead_opened, &aead_rej);
            }
        }
        fa_aead_hooks_release_snap(&ah, has_ah);

        pthread_mutex_lock(&fa->mu);
        if (aead_opened) fa->stats.aead_pages_opened++;
        if (aead_rej)    fa->stats.aead_auth_rejects++;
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
    cfg->enable_pd_lru        = false;
    cfg->pd_lru_capacity_pages = Q4_FA_PD_LRU_CAP_DEFAULT;
    cfg->pd_lru_kappa         = Q4_FA_PD_LRU_KAPPA_DEFAULT;
    cfg->pd_lru_beta          = Q4_FA_PD_LRU_BETA_DEFAULT;
    cfg->pd_lru_eta           = Q4_FA_PD_LRU_ETA_DEFAULT;
    cfg->pd_lru_ell0          = Q4_FA_PD_LRU_ELL0_DEFAULT;
    cfg->enable_residual_mean = false;
    cfg->residual_group_pages = 1u;
    cfg->residual_eta         = 1.0f;
    cfg->idx_mode             = Q4_FA_IDX_MODE_TQ4B;
    cfg->hkv_select_m1p4            = false;
    cfg->hkv_refresh_interval       = Q4_FA_HKV_REFRESH_MIN;
    cfg->hkv_drift_cos_tau          = Q4_FA_HKV_DRIFT_TAU_DEFAULT;
    cfg->hkv_allow_ri16             = false;
    cfg->hkv_stagger                = true;
    cfg->enable_idx_spill           = false;
    cfg->idx_ram_cap_blks_per_layer = 0u;
    cfg->idx_spill_path             = NULL;
    cfg->persistent_archive         = false;
    cfg->spill_dir                  = NULL;
    cfg->enable_rba                 = true;
    cfg->enable_browsa              = true;
    cfg->rba_sacred_quran_lock      = false;
    cfg->rba_sigma_bonus            = Q4_FA_RBA_DEFAULT_SIGMA;
    cfg->rba_min_ctx_tokens         = Q4_FA_RBA_MIN_CTX_TOKENS;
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
    if (cfg->idx_mode > Q4_FA_IDX_MODE_XNOR1B) return Q4_FA_ERR_INVALID_ARG;
    /* Task V41-5 / v4.2 HKV fail-closed guardrails: reject R > 8 (or > 16 iff hkv_allow_ri16)
     * or unguarded working-set reuse (tau < 0.55f)! */
    const uint32_t max_r = cfg->hkv_allow_ri16 ? Q4_FA_HKV_REFRESH_EXT_MAX : Q4_FA_HKV_REFRESH_MAX;
    if (cfg->hkv_refresh_interval > max_r) {
        return Q4_FA_ERR_INVALID_ARG;
    }
    if (cfg->hkv_refresh_interval > Q4_FA_HKV_REFRESH_MIN) {
        if (fa_f32_nonfinite(cfg->hkv_drift_cos_tau) ||
            cfg->hkv_drift_cos_tau < Q4_FA_HKV_DRIFT_TAU_MIN ||
            cfg->hkv_drift_cos_tau >= 1.0f) {
            return Q4_FA_ERR_INVALID_ARG;
        }
    }
    if (cfg->enable_pd_lru) {
        q4_fa_pd_lru_cfg_t pdc;
        pdc.lru_capacity_pages = (cfg->pd_lru_capacity_pages > 0u)
                               ? cfg->pd_lru_capacity_pages : Q4_FA_PD_LRU_CAP_DEFAULT;
        pdc.kappa = cfg->pd_lru_kappa;
        pdc.beta  = cfg->pd_lru_beta;
        pdc.eta   = cfg->pd_lru_eta;
        pdc.ell0  = cfg->pd_lru_ell0;
        if (q4_fa_pd_lru_validate_cfg(&pdc) != Q4_FA_OK) return Q4_FA_ERR_INVALID_ARG;
    }
    if (cfg->enable_residual_mean) {
        if (fa_f32_nonfinite(cfg->residual_eta) ||
            cfg->residual_eta < 0.0f || cfg->residual_eta > 1.0f) {
            return Q4_FA_ERR_INVALID_ARG;
        }
        if (cfg->residual_group_pages > 0u) {
            uint32_t g = cfg->residual_group_pages;
            if (g > Q4_FA_RES_MAX_GROUP_PAGES || (g & (g - 1u)) != 0u) {
                return Q4_FA_ERR_INVALID_ARG;
            }
        }
    }
    return Q4_FA_OK;
}

static void fa_layer_free(fa_layer_state_t *ls) {
    if (!ls) return;
    free(ls->page_disk_off);
    free(ls->idx_tq4b);
    free(ls->idx_xnor128);
    free(ls->idx_spill_page_off);
    free(ls->idx_spill_open_pg);
    q4_fa_pd_lru_destroy(ls->pd_lru);
    free(ls->res_moments);
    free(ls->res_page_in_moments);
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
    if (fa->cfg.hkv_refresh_interval == 0u) {
        fa->cfg.hkv_refresh_interval = Q4_FA_HKV_REFRESH_MIN;
    }
    if (fa->cfg.hkv_refresh_interval == Q4_FA_HKV_REFRESH_MIN &&
        (fa_f32_nonfinite(fa->cfg.hkv_drift_cos_tau) || fa->cfg.hkv_drift_cos_tau <= 0.0f)) {
        fa->cfg.hkv_drift_cos_tau = Q4_FA_HKV_DRIFT_TAU_DEFAULT;
    }
    fa->spill_fd           = -1;
    fa->idx_spill_fd       = -1;
    fa->next_write_seq     = 1ULL;
    fa->idx_next_write_seq = 1ULL;
    fa->next_ticket_id     = 1ULL;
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

    if (cfg->spill_dir && cfg->spill_dir[0]) {
        snprintf(fa->spill_dir, sizeof(fa->spill_dir), "%s", cfg->spill_dir);
    }
    if (cfg->spill_path && cfg->spill_path[0]) {
        snprintf(fa->spill_path, sizeof(fa->spill_path), "%s", cfg->spill_path);
        fa->owns_spill_file = !cfg->persistent_archive;
    }
    if (cfg->idx_spill_path && cfg->idx_spill_path[0]) {
        snprintf(fa->idx_spill_path, sizeof(fa->idx_spill_path), "%s", cfg->idx_spill_path);
        fa->owns_idx_spill_file = !cfg->persistent_archive;
    }
    if (cfg->persistent_archive) {
        fa->cfg.unlink_on_open = false;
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

    fa->cache_slab      = (q4_fa_ufs_page_t *)fa_alloc_aligned(Q4_FA_PAGE_BYTES, slab_bytes);
    fa->sync_io_buf     = (q4_fa_ufs_page_t *)fa_alloc_aligned(Q4_FA_PAGE_BYTES, sizeof(q4_fa_ufs_page_t));
    fa->write_io_buf    = (q4_fa_ufs_page_t *)fa_alloc_aligned(Q4_FA_PAGE_BYTES, sizeof(q4_fa_ufs_page_t));
    fa->write_plain_buf = (q4_fa_ufs_page_t *)fa_alloc_aligned(Q4_FA_PAGE_BYTES, sizeof(q4_fa_ufs_page_t));
    fa->slots           = (fa_cache_slot_t *)calloc(fa->cache_cap, sizeof(fa_cache_slot_t));
    fa->ht_keys         = (uint64_t *)malloc(htk_bytes);
    fa->ht_slots        = (uint32_t *)malloc(hts_bytes);
    fa->layers          = (fa_layer_state_t *)calloc(cfg->n_qsa_layers, sizeof(fa_layer_state_t));
    if (!fa->cache_slab || !fa->sync_io_buf || !fa->write_io_buf || !fa->write_plain_buf ||
        !fa->slots || !fa->ht_keys || !fa->ht_slots || !fa->layers) {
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
    const uint32_t res_grp_pgs = (cfg->residual_group_pages > 0u)
                               ? cfg->residual_group_pages
                               : q4_fa_recommended_residual_group_pages(cfg->n_qsa_layers,
                                                                        cfg->max_ctx_toks,
                                                                        Q4_FA_RES_DEFAULT_DRAM_CAP_B);
    fa->cfg.residual_group_pages = res_grp_pgs;

    uint32_t idx_ram_cap = idx_cap;
    if (cfg->enable_idx_spill) {
        uint32_t req_ram = cfg->idx_ram_cap_blks_per_layer
                         ? cfg->idx_ram_cap_blks_per_layer
                         : Q4_FA_IDX_SPILL_RAM_CAP_128K;
        if (req_ram < idx_ram_cap) idx_ram_cap = req_ram;
        fa->idx_sync_io_buf = (q4_fa_idx_spill_page_t *)fa_alloc_aligned(
            Q4_FA_PAGE_BYTES, sizeof(q4_fa_idx_spill_page_t));
        if (!fa->idx_sync_io_buf) {
            q4_fa_destroy(fa);
            return NULL;
        }
    }
    fa->cfg.idx_ram_cap_blks_per_layer = idx_ram_cap;
    const uint32_t idx_cold_blks = (idx_cap > idx_ram_cap) ? (idx_cap - idx_ram_cap) : 0u;
    const uint32_t idx_bpp       = fa_idx_blks_per_spill_page(cfg->idx_mode);
    const uint32_t idx_cold_pgs  = (idx_cold_blks > 0u) ? ((idx_cold_blks + idx_bpp - 1u) / idx_bpp) : 0u;
    uint64_t total_idx_ram_bytes = 0ULL;
    uint64_t total_res_ram_bytes = 0ULL;

    if (cfg->enable_residual_mean) {
        fa->res_scratch_a      = (q4_fa_res_moment_t *)calloc(1u, sizeof(q4_fa_res_moment_t));
        fa->res_scratch_b      = (q4_fa_res_moment_t *)calloc(1u, sizeof(q4_fa_res_moment_t));
        fa->res_scratch_reader = (q4_fa_res_moment_t *)calloc(1u, sizeof(q4_fa_res_moment_t));
        if (!fa->res_scratch_a || !fa->res_scratch_b || !fa->res_scratch_reader) {
            q4_fa_destroy(fa);
            return NULL;
        }
    }

    for (uint32_t l = 0u; l < cfg->n_qsa_layers; ++l) {
        fa_layer_state_t *ls = &fa->layers[l];
        ls->pages_cap         = pages_cap;
        ls->idx_cap_blocks    = idx_cap;
        ls->idx_ram_cap       = idx_ram_cap;
        ls->sidecar_cap       = sidecar_cap;
        ls->open_page_id      = Q4_FA_INVALID_U32;
        ls->idx_spill_open_id = Q4_FA_INVALID_U32;

        size_t off_b = 0u;
        if (!fa_mul_size((size_t)pages_cap, sizeof(uint64_t), &off_b)) {
            q4_fa_destroy(fa);
            return NULL;
        }
        ls->page_disk_off = (uint64_t *)malloc(off_b);
        if (!ls->page_disk_off) {
            q4_fa_destroy(fa);
            return NULL;
        }
        if (idx_ram_cap > 0u) {
            if (cfg->idx_mode == Q4_FA_IDX_MODE_XNOR1B) {
                size_t xnor_b = 0u;
                if (!fa_mul_size((size_t)idx_ram_cap, sizeof(q4_fa_xnor128_blk_t), &xnor_b)) {
                    q4_fa_destroy(fa);
                    return NULL;
                }
                ls->idx_xnor128 = (q4_fa_xnor128_blk_t *)calloc(idx_ram_cap, sizeof(q4_fa_xnor128_blk_t));
                if (!ls->idx_xnor128) {
                    q4_fa_destroy(fa);
                    return NULL;
                }
                total_idx_ram_bytes += (uint64_t)xnor_b;
            } else {
                size_t idx_b = 0u;
                if (!fa_mul_size((size_t)idx_ram_cap, sizeof(q4_tq_idx_tq4b_blk_t), &idx_b)) {
                    q4_fa_destroy(fa);
                    return NULL;
                }
                ls->idx_tq4b = (q4_tq_idx_tq4b_blk_t *)calloc(idx_ram_cap, sizeof(q4_tq_idx_tq4b_blk_t));
                if (!ls->idx_tq4b) {
                    q4_fa_destroy(fa);
                    return NULL;
                }
                total_idx_ram_bytes += (uint64_t)idx_b;
            }
        }
        if (cfg->enable_idx_spill && idx_cold_pgs > 0u) {
            size_t cpg_b = 0u;
            if (!fa_mul_size((size_t)idx_cold_pgs, sizeof(uint64_t), &cpg_b)) {
                q4_fa_destroy(fa);
                return NULL;
            }
            ls->idx_spill_page_off = (uint64_t *)malloc(cpg_b);
            ls->idx_spill_open_pg  = (q4_fa_idx_spill_page_t *)fa_alloc_aligned(
                Q4_FA_PAGE_BYTES, sizeof(q4_fa_idx_spill_page_t));
            if (!ls->idx_spill_page_off || !ls->idx_spill_open_pg) {
                q4_fa_destroy(fa);
                return NULL;
            }
            ls->idx_spill_pages_cap = idx_cold_pgs;
            for (uint32_t p = 0u; p < idx_cold_pgs; ++p) ls->idx_spill_page_off[p] = UINT64_MAX;
            total_idx_ram_bytes += (uint64_t)cpg_b + (uint64_t)sizeof(q4_fa_idx_spill_page_t);
        }

        if (cfg->enable_pd_lru) {
            q4_fa_pd_lru_cfg_t pdc;
            pdc.lru_capacity_pages = (cfg->pd_lru_capacity_pages > 0u)
                                   ? cfg->pd_lru_capacity_pages : Q4_FA_PD_LRU_CAP_DEFAULT;
            pdc.kappa = cfg->pd_lru_kappa;
            pdc.beta  = cfg->pd_lru_beta;
            pdc.eta   = cfg->pd_lru_eta;
            pdc.ell0  = cfg->pd_lru_ell0;
            ls->pd_lru = q4_fa_pd_lru_create(&pdc);
            if (!ls->pd_lru) {
                q4_fa_destroy(fa);
                return NULL;
            }
        }

        if (cfg->enable_residual_mean) {
            const uint32_t n_groups = (pages_cap + res_grp_pgs - 1u) / res_grp_pgs;
            const size_t bm_bytes = ((size_t)pages_cap + 7u) >> 3u;
            size_t rm_bytes = 0u;
            if (!fa_mul_size((size_t)n_groups, sizeof(q4_fa_res_moment_t), &rm_bytes)) {
                q4_fa_destroy(fa);
                return NULL;
            }
            ls->res_moments = (q4_fa_res_moment_t *)calloc(n_groups, sizeof(q4_fa_res_moment_t));
            ls->res_page_in_moments = (uint8_t *)calloc(bm_bytes ? bm_bytes : 1u, 1u);
            if (!ls->res_moments || !ls->res_page_in_moments) {
                q4_fa_destroy(fa);
                return NULL;
            }
            ls->res_group_pages = res_grp_pgs;
            ls->res_n_groups    = n_groups;
            total_res_ram_bytes += (uint64_t)rm_bytes + (uint64_t)(bm_bytes ? bm_bytes : 1u);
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

    fa->stats.idx_ram_bytes = total_idx_ram_bytes +
        (fa->idx_sync_io_buf ? (uint64_t)sizeof(q4_fa_idx_spill_page_t) : 0ULL);
    fa->stats.res_ram_bytes = total_res_ram_bytes +
        (fa->res_scratch_a ? (uint64_t)sizeof(q4_fa_res_moment_t) : 0ULL) +
        (fa->res_scratch_b ? (uint64_t)sizeof(q4_fa_res_moment_t) : 0ULL) +
        (fa->res_scratch_reader ? (uint64_t)sizeof(q4_fa_res_moment_t) : 0ULL);
    fa->stats.rba_enabled    = cfg->enable_rba;
    fa->stats.browsa_enabled = cfg->enable_browsa;
    fa->writing_key          = Q4_FA_EMPTY_KEY;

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
    while (fa->job_head != fa->job_tail || fa->jobs_inflight > 0u || fa->write_in_progress) {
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
    free(fa->write_io_buf);
    free(fa->write_plain_buf);
    free(fa->idx_sync_io_buf);
    free(fa->res_scratch_a);
    free(fa->res_scratch_b);
    free(fa->res_scratch_reader);
    free(fa->slots);
    free(fa->ht_keys);
    free(fa->ht_slots);
    if (fa->spill_fd >= 0) close(fa->spill_fd);
    if ((!fa->cfg.persistent_archive || !fa->archive_exported) &&
        fa->owns_spill_file && !fa->unlinked_on_open && fa->spill_path[0]) {
        (void)unlink(fa->spill_path);
    }
    if (fa->idx_spill_fd >= 0) close(fa->idx_spill_fd);
    if ((!fa->cfg.persistent_archive || !fa->archive_exported) &&
        fa->owns_idx_spill_file && !fa->idx_unlinked_on_open && fa->idx_spill_path[0]) {
        (void)unlink(fa->idx_spill_path);
    }
    if (fa->sync_init) {
        pthread_cond_destroy(&fa->cv_slot);
        pthread_cond_destroy(&fa->cv_work);
        pthread_mutex_destroy(&fa->mu);
    }
    if (fa->has_aead_hooks && fa->aead_hooks.release && fa->aead_hooks.ctx) {
        fa->aead_hooks.release(fa->aead_hooks.ctx);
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
    fa->used_pages        = 0u;
    fa->prob_count        = 0u;
    fa->prot_count        = 0u;
    /* [P1-3] Never clobber attached/persisted cold-session UFS archive files on reset ("New Chat"):
     * detach cleanly (without unlinking!) and bump spill_file_gen so the next session opens a
     * fresh backing file instead of overwriting persisted archive bytes from offset 0! */
    if (fa->spill_fd >= 0 && (fa->cfg.persistent_archive || !fa->owns_spill_file)) {
        close(fa->spill_fd);
        fa->spill_fd         = -1;
        fa->spill_o_direct   = false;
        if (fa->owns_spill_file && !fa->archive_exported && !fa->unlinked_on_open && fa->spill_path[0]) {
            (void)unlink(fa->spill_path);
        }
        fa->spill_path[0]    = '\0';
        fa->cfg.spill_path   = NULL;
        fa->owns_spill_file  = false;
        fa->unlinked_on_open = false;
        fa->spill_file_gen++;
    }
    if (fa->idx_spill_fd >= 0 && (fa->cfg.persistent_archive || !fa->owns_idx_spill_file)) {
        close(fa->idx_spill_fd);
        fa->idx_spill_fd         = -1;
        fa->idx_spill_o_direct   = false;
        if (fa->owns_idx_spill_file && !fa->archive_exported && !fa->idx_unlinked_on_open && fa->idx_spill_path[0]) {
            (void)unlink(fa->idx_spill_path);
        }
        fa->idx_spill_path[0]    = '\0';
        fa->cfg.idx_spill_path   = NULL;
        fa->owns_idx_spill_file  = false;
        fa->idx_unlinked_on_open = false;
        fa->idx_spill_file_gen++;
    }
    fa->archive_exported  = false;
    fa->next_disk_off     = 0ULL;
    fa->idx_next_disk_off = 0ULL;

    for (uint32_t l = 0u; l < fa->cfg.n_qsa_layers; ++l) {
        fa_layer_state_t *ls = &fa->layers[l];
        ls->seq_len                 = 0u;
        ls->idx_tail_cnt            = 0u;
        ls->open_page_id            = Q4_FA_INVALID_U32;
        ls->open_valid_toks         = 0u;
        ls->idx_spill_open_id       = Q4_FA_INVALID_U32;
        ls->idx_spill_open_n        = 0u;
        ls->hkv_cached_n_pages      = 0u;
        ls->hkv_steps_since_refresh = 0u;
        ls->hkv_cached_seq_len      = 0u;
        ls->hkv_working_set_valid   = false;
        ls->hkv_stagger_seeded      = false;
        memset(ls->idx_tail_acc, 0, sizeof(ls->idx_tail_acc));
        memset(ls->hkv_last_q_ix, 0, sizeof(ls->hkv_last_q_ix));
        if (ls->idx_tq4b && ls->idx_ram_cap > 0u) {
            memset(ls->idx_tq4b, 0, (size_t)ls->idx_ram_cap * sizeof(q4_tq_idx_tq4b_blk_t));
        }
        if (ls->idx_xnor128 && ls->idx_ram_cap > 0u) {
            memset(ls->idx_xnor128, 0, (size_t)ls->idx_ram_cap * sizeof(q4_fa_xnor128_blk_t));
        }
        if (ls->idx_spill_page_off && ls->idx_spill_pages_cap > 0u) {
            for (uint32_t p = 0u; p < ls->idx_spill_pages_cap; ++p) {
                ls->idx_spill_page_off[p] = UINT64_MAX;
            }
        }
        if (ls->idx_spill_open_pg) {
            memset(ls->idx_spill_open_pg, 0, sizeof(q4_fa_idx_spill_page_t));
        }
        if (ls->pd_lru) {
            q4_fa_pd_lru_reset(ls->pd_lru);
        }
        if (ls->res_moments && ls->res_n_groups > 0u) {
            memset(ls->res_moments, 0, (size_t)ls->res_n_groups * sizeof(q4_fa_res_moment_t));
        }
        if (ls->res_page_in_moments && ls->pages_cap > 0u) {
            memset(ls->res_page_in_moments, 0, ((size_t)ls->pages_cap + 7u) >> 3u);
        }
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

    /* HKV #54 deadlock-free DirectIOScheduler R/W locking discipline:
     * Wait for any prior write or active prefetch/reader pin on this page,
     * serialize write_io_buf via write_in_progress, then RELEASE fa->mu across
     * the blocking pwrite() syscall so async reader workers never deadlock! */
    const uint64_t key = fa_make_key(qsa_slot, page_id);
    for (;;) {
        uint32_t s = fa_ht_find(fa, key);
        bool busy = fa->write_in_progress ||
                    (s != Q4_FA_INVALID_U32 &&
                     (fa->slots[s].state == FA_SLOT_LOADING || fa->slots[s].pin_cnt > 0u));
        if (!busy) break;
        pthread_cond_wait(&fa->cv_slot, &fa->mu);
    }

    uint64_t off = ls->page_disk_off[page_id];
    const bool is_new = (off == UINT64_MAX);
    if (is_new) {
        if (!fa_add_u64(fa->next_disk_off, (uint64_t)Q4_FA_PAGE_BYTES, &off)) {
            return Q4_FA_ERR_OVERFLOW;
        }
        off = fa->next_disk_off;
    }

    q4_fa_ufs_page_t *wbuf  = fa->write_io_buf ? fa->write_io_buf : fa->sync_io_buf;
    q4_fa_ufs_page_t *pbuf  = fa->write_plain_buf;
    if (pbuf) {
        memcpy(pbuf, packed_page, sizeof(q4_fa_ufs_page_t));
    }
    memcpy(wbuf, packed_page, sizeof(q4_fa_ufs_page_t));
    bool page_sealed = false;
    int seal_rc = fa_aead_seal_page_inplace(&fa->aead_hooks, fa->has_aead_hooks,
                                            wbuf, &page_sealed);
    if (seal_rc != Q4_FA_OK) {
        fa->stats.io_errors++;
        fa->last_async_write_err  = (int32_t)seal_rc;
        fa->async_write_err_count++;
        fa->write_fault_latched   = true;
        fa->stats.last_async_write_err  = fa->last_async_write_err;
        fa->stats.async_write_err_count = fa->async_write_err_count;
        fa->stats.write_fault_latched   = true;
        return seal_rc;
    }

    /* Snapshot fd/o_direct and reserve disk offset if new while locked; unlock for pwrite!
     * Record writing_key so readers of THIS exact page serialize while all other pages read concurrently. */
    const int  spill_fd       = fa->spill_fd;
    const bool spill_o_direct = fa->spill_o_direct;
    fa->writing_key       = key;
    fa->write_in_progress = true;
    pthread_mutex_unlock(&fa->mu);

    int rc = fa_pwrite_page4k(spill_fd, spill_o_direct, off, wbuf);

    pthread_mutex_lock(&fa->mu);
    if (rc != Q4_FA_OK) {
        fa->writing_key       = Q4_FA_EMPTY_KEY;
        fa->write_in_progress = false;
        fa->stats.io_errors++;
        fa->last_async_write_err  = (int32_t)rc;
        fa->async_write_err_count++;
        fa->write_fault_latched   = true;
        fa->stats.last_async_write_err  = fa->last_async_write_err;
        fa->stats.async_write_err_count = fa->async_write_err_count;
        fa->stats.write_fault_latched   = true;
        pthread_cond_broadcast(&fa->cv_slot);
        return rc;
    }
    if (page_sealed) fa->stats.aead_pages_sealed++;
    if (is_new) {
        ls->page_disk_off[page_id] = off;
        if (off + (uint64_t)Q4_FA_PAGE_BYTES > fa->next_disk_off) {
            fa->next_disk_off = off + (uint64_t)Q4_FA_PAGE_BYTES;
        }
    }
    fa->stats.pages_spilled++;
    fa->stats.ufs_bytes_written += Q4_FA_PAGE_BYTES;

    /* Keep Hit-Priority LRU coherent if cached: wait for any pin/load to clear before
     * overwriting cache_slab[s], using our own write_plain_buf snapshot (never caller pointer
     * after unlock!). */
    uint32_t s = fa_ht_find(fa, key);
    while (s != Q4_FA_INVALID_U32 &&
           (fa->slots[s].state == FA_SLOT_LOADING || fa->slots[s].pin_cnt > 0u)) {
        pthread_cond_wait(&fa->cv_slot, &fa->mu);
        s = fa_ht_find(fa, key);
    }
    if (s != Q4_FA_INVALID_U32 &&
        (fa->slots[s].state == FA_SLOT_READY || fa->slots[s].state == FA_SLOT_ERROR)) {
        const q4_fa_ufs_page_t *plain_src = pbuf ? pbuf : packed_page;
        memcpy(&fa->cache_slab[s], plain_src, sizeof(q4_fa_ufs_page_t));
        fa->slots[s].state    = FA_SLOT_READY;
        fa->slots[s].last_err = Q4_FA_OK;
    }
    fa->writing_key       = Q4_FA_EMPTY_KEY;
    fa->write_in_progress = false;
    pthread_cond_broadcast(&fa->cv_slot);
    return Q4_FA_OK;
}

/* Flush all buffered in-RAM pages for qsa_slot to the 4 KiB UFS spill file once
 * seq_len crosses min_spill_ctx_toks, then release the in-RAM buffer! */
static int fa_promote_inram_to_spill_locked(q4_flashadapter_kv_t *fa, uint32_t qsa_slot) {
    fa_layer_state_t *ls = &fa->layers[qsa_slot];
    if (!ls->inram_pages || !ls->inram_valid) return Q4_FA_OK;
    q4_fa_ufs_page_t *promo_buf = (q4_fa_ufs_page_t *)malloc(sizeof(q4_fa_ufs_page_t));
    if (!promo_buf) return Q4_FA_ERR_OOM;
    for (uint32_t p = 0u; ls->inram_pages && ls->inram_valid && p < ls->inram_cap_pages; ++p) {
        while (fa->write_in_progress) {
            pthread_cond_wait(&fa->cv_slot, &fa->mu);
        }
        if (!ls->inram_pages || !ls->inram_valid || p >= ls->inram_cap_pages) break;
        if (!ls->inram_valid[p]) continue;
        if (ls->page_disk_off[p] != UINT64_MAX) continue;
        memcpy(promo_buf, &ls->inram_pages[p], sizeof(q4_fa_ufs_page_t));
        int rc = fa_flush_page_to_spill_locked(fa, qsa_slot, p, promo_buf);
        if (rc != Q4_FA_OK) {
            free(promo_buf);
            return rc;
        }
    }
    free(promo_buf);
    if (!ls->inram_pages || !ls->inram_valid) return Q4_FA_OK;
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

/* Atomically persist packed_page (spill or in-RAM) and commit exact residual moments:
 *   1. Promote prior in-RAM pages to spill if spill_mode.
 *   2. Wait for any active FA_SLOT_LOADING or reader pin_cnt > 0 on (qsa_slot, page_id)
 *      BEFORE reading mu_old, overwriting disk/cache, or mutating ls->res_moments!
 *   3. Holding fa->mu uninterrupted: capture mu_new & mu_old, persist page, and commit
 *      ls->res_moments[grp] + res_page_in_moments ONLY after persistence returns Q4_FA_OK. */
static int fa_persist_and_commit_page_locked(q4_flashadapter_kv_t *fa,
                                             uint32_t qsa_slot,
                                             uint32_t page_id,
                                             bool spill_mode,
                                             const q4_fa_ufs_page_t *packed_page) {
    fa_layer_state_t *ls = &fa->layers[qsa_slot];
    if (page_id >= ls->pages_cap) return Q4_FA_ERR_CTX_OVERFLOW;

    int rc = Q4_FA_OK;
    if (spill_mode && ls->inram_pages != NULL) {
        rc = fa_promote_inram_to_spill_locked(fa, qsa_slot);
        if (rc != Q4_FA_OK) return rc;
    }

    /* Wait for any active load or unlocked attention reader pin on this page BEFORE
     * touching scratch buffers, disk, cache, or residual moments. */
    const uint64_t key = fa_make_key(qsa_slot, page_id);
    for (;;) {
        uint32_t s = fa_ht_find(fa, key);
        bool busy = fa->write_in_progress ||
                    (s != Q4_FA_INVALID_U32 &&
                     (fa->slots[s].state == FA_SLOT_LOADING || fa->slots[s].pin_cnt > 0u));
        if (!busy) break;
        pthread_cond_wait(&fa->cv_slot, &fa->mu);
    }

    /* From here until return, fa->mu is held uninterrupted (no cond_wait!). */
    const bool track_res = (ls->res_moments != NULL && ls->res_page_in_moments != NULL &&
                            fa->res_scratch_a != NULL && fa->res_scratch_b != NULL &&
                            ls->res_group_pages > 0u && ls->res_n_groups > 0u);
    uint32_t res_grp = 0u;
    bool has_mu_old  = false;

    if (track_res) {
        res_grp = page_id / ls->res_group_pages;
        if (res_grp >= ls->res_n_groups) return Q4_FA_ERR_CTX_OVERFLOW;
        rc = q4_fa_res_moment_from_page4k(packed_page, UINT32_MAX, fa->res_scratch_a);
        if (rc != Q4_FA_OK) return rc;

        if (ls->res_group_pages > 1u && fa_bitmap_get(ls->res_page_in_moments, page_id)) {
            const q4_fa_ufs_page_t *old_pg = NULL;
            if (ls->inram_pages && ls->inram_valid &&
                page_id < ls->inram_cap_pages && ls->inram_valid[page_id]) {
                old_pg = &ls->inram_pages[page_id];
            } else {
                uint32_t cs = fa_ht_find(fa, key);
                if (cs != Q4_FA_INVALID_U32 && fa->slots[cs].state == FA_SLOT_READY) {
                    old_pg = &fa->cache_slab[cs];
                } else if (ls->page_disk_off[page_id] != UINT64_MAX && fa->spill_fd >= 0) {
                    bool aead_op = false, aead_rj = false;
                    if (fa_pread_page4k(fa->spill_fd, fa->spill_o_direct,
                                        ls->page_disk_off[page_id], fa->sync_io_buf) == Q4_FA_OK &&
                        q4_fa_validate_page4k(fa->sync_io_buf, (uint16_t)qsa_slot, page_id) == Q4_FA_OK &&
                        fa_aead_open_page_inplace(&fa->aead_hooks, fa->has_aead_hooks,
                                                  fa->sync_io_buf, &aead_op, &aead_rj) == Q4_FA_OK) {
                        if (aead_op) fa->stats.aead_pages_opened++;
                        old_pg = fa->sync_io_buf;
                    } else if (aead_rj) {
                        fa->stats.aead_auth_rejects++;
                    }
                }
            }
            if (old_pg && q4_fa_res_moment_from_page4k(old_pg, UINT32_MAX, fa->res_scratch_b) == Q4_FA_OK) {
                has_mu_old = true;
            }
        }
    }

    /* Persist page to spill or in-RAM storage BEFORE mutating ls->res_moments! */
    if (spill_mode) {
        rc = fa_flush_page_to_spill_locked(fa, qsa_slot, page_id, packed_page);
    } else {
        rc = fa_ensure_inram_cap_locked(ls, page_id + 1u);
        if (rc == Q4_FA_OK && page_id < ls->inram_cap_pages &&
            ls->inram_pages && ls->inram_valid) {
            memcpy(&ls->inram_pages[page_id], packed_page, sizeof(*packed_page));
            ls->inram_valid[page_id] = 1u;
        }
    }
    if (rc != Q4_FA_OK) return rc;

    /* Persistence succeeded: commit residual moments atomically! */
    if (track_res) {
        if (ls->res_group_pages == 1u) {
            ls->res_moments[res_grp] = *fa->res_scratch_a;
            fa_bitmap_set(ls->res_page_in_moments, page_id);
        } else {
            if (has_mu_old && fa->res_scratch_b->count <= ls->res_moments[res_grp].count) {
                (void)q4_fa_res_moment_subtract(&ls->res_moments[res_grp],
                                                &ls->res_moments[res_grp],
                                                fa->res_scratch_b);
            }
            rc = q4_fa_res_moment_merge(&ls->res_moments[res_grp],
                                        &ls->res_moments[res_grp],
                                        fa->res_scratch_a);
            if (rc == Q4_FA_OK) {
                fa_bitmap_set(ls->res_page_in_moments, page_id);
            }
        }
    }
    return rc;
}

int q4_fa_set_tq4b_idx_block(q4_flashadapter_kv_t *fa,
                             uint32_t qsa_slot,
                             uint32_t r4_blk_id,
                             const float pooled_128[Q4_FA_IDX_DIM]) {
    if (!fa || !pooled_128 || qsa_slot >= fa->cfg.n_qsa_layers) return Q4_FA_ERR_INVALID_ARG;
    pthread_mutex_lock(&fa->mu);
    fa_layer_state_t *ls = &fa->layers[qsa_slot];
    if (fa->cfg.idx_mode != Q4_FA_IDX_MODE_TQ4B ||
        (!ls->idx_tq4b && !fa->cfg.enable_idx_spill)) {
        pthread_mutex_unlock(&fa->mu);
        return Q4_FA_ERR_INVALID_ARG;
    }
    if (r4_blk_id >= ls->idx_cap_blocks) {
        pthread_mutex_unlock(&fa->mu);
        return Q4_FA_ERR_CTX_OVERFLOW;
    }
    int rc = Q4_FA_OK;
    if (r4_blk_id < ls->idx_ram_cap && ls->idx_tq4b) {
        int qrc = q4_tq_idx_quant_tq4b(pooled_128, &ls->idx_tq4b[r4_blk_id]);
        rc = (qrc == Q4_TQ_OK) ? Q4_FA_OK
           : ((qrc == Q4_TQ_ERR_NONFINITE) ? Q4_FA_ERR_NONFINITE : Q4_FA_ERR_INVALID_ARG);
    } else {
        /* HKV v0.2.0: exact FP16 bk on cold O_DIRECT QSAIndexer spill (0 rank drift @ 1M!) */
        rc = fa_idx_store_cold_fp16_locked(fa, qsa_slot, r4_blk_id, pooled_128);
    }
    pthread_mutex_unlock(&fa->mu);
    return rc;
}

int q4_fa_set_xnor128_idx_block(q4_flashadapter_kv_t *fa,
                                uint32_t qsa_slot,
                                uint32_t r4_blk_id,
                                const float pooled_128[Q4_FA_IDX_DIM]) {
    if (!fa || !pooled_128 || qsa_slot >= fa->cfg.n_qsa_layers) return Q4_FA_ERR_INVALID_ARG;
    pthread_mutex_lock(&fa->mu);
    fa_layer_state_t *ls = &fa->layers[qsa_slot];
    if (fa->cfg.idx_mode != Q4_FA_IDX_MODE_XNOR1B ||
        (!ls->idx_xnor128 && !fa->cfg.enable_idx_spill)) {
        pthread_mutex_unlock(&fa->mu);
        return Q4_FA_ERR_INVALID_ARG;
    }
    if (r4_blk_id >= ls->idx_cap_blocks) {
        pthread_mutex_unlock(&fa->mu);
        return Q4_FA_ERR_CTX_OVERFLOW;
    }
    int rc = Q4_FA_OK;
    if (r4_blk_id < ls->idx_ram_cap && ls->idx_xnor128) {
        rc = q4_fa_xnor128_quant(pooled_128, &ls->idx_xnor128[r4_blk_id]);
    } else {
        /* HKV v0.2.0: exact FP16 bk on cold O_DIRECT QSAIndexer spill (0 rank drift @ 1M!) */
        rc = fa_idx_store_cold_fp16_locked(fa, qsa_slot, r4_blk_id, pooled_128);
    }
    pthread_mutex_unlock(&fa->mu);
    return rc;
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

    /* Invalidate cached HKV working set on page rewrite or large context jump. */
    if (ls->hkv_working_set_valid &&
        (pos < ls->seq_len || (pos + 1u) > ls->hkv_cached_seq_len + Q4_FA_RECENT_TOKENS)) {
        ls->hkv_working_set_valid   = false;
        ls->hkv_steps_since_refresh = 0u;
    }

    /* 1. Maintain Allotrope 32+128 FP16 sink/recent sidecar */
    fa_sidecar_store_locked(fa, ls, pos, k_post_rope_512, v_512);

    /* 2. Pool R=4 indexer block into resident RAM (<= idx_ram_cap) or cold O_DIRECT spill */
    int rc = Q4_FA_OK;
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
            if (blk4 >= ls->idx_ram_cap && fa->cfg.enable_idx_spill) {
                /* HKV v0.2.0: Cold spilled QSAIndexer blocks ALWAYS use exact FP16 bk (0 rank drift!) */
                rc = fa_idx_store_cold_fp16_locked(fa, qsa_slot, blk4, mean128);
            } else if (fa->cfg.idx_mode == Q4_FA_IDX_MODE_XNOR1B) {
                if (blk4 < ls->idx_ram_cap && ls->idx_xnor128) {
                    rc = q4_fa_xnor128_quant(mean128, &ls->idx_xnor128[blk4]);
                }
            } else {
                if (blk4 < ls->idx_ram_cap && ls->idx_tq4b) {
                    int qrc = q4_tq_idx_quant_tq4b(mean128, &ls->idx_tq4b[blk4]);
                    if (qrc != Q4_TQ_OK) {
                        rc = (qrc == Q4_TQ_ERR_NONFINITE) ? Q4_FA_ERR_NONFINITE : Q4_FA_ERR_INVALID_ARG;
                    }
                }
            }
            ls->idx_tail_cnt = 0u;
        }
    }
    if (rc != Q4_FA_OK) {
        pthread_mutex_unlock(&fa->mu);
        return rc;
    }

    /* 3. Stage token into open 8-token page buffer; flush previous open page if page_id changed.
     * Keep already-spilled sessions (e.g. promoted/resumed sub-4K cold archives) on UFS spill! */
    const uint32_t new_seq_len = (pos + 1u > ls->seq_len) ? (pos + 1u) : ls->seq_len;
    const bool already_spilled = (fa->spill_fd >= 0 && fa->next_disk_off > 0ULL && ls->inram_pages == NULL);
    const bool spill_mode = fa->cfg.enable_spill &&
                            (new_seq_len >= fa->cfg.min_spill_ctx_toks || already_spilled);

    if (ls->open_page_id != Q4_FA_INVALID_U32 && ls->open_page_id != page_id && ls->open_valid_toks > 0u) {
        const uint32_t prev_pid = ls->open_page_id;
        q4_fa_ufs_page_t packed;
        rc = q4_fa_pack_page4k_tq_k4v3((uint16_t)qsa_slot, prev_pid,
                                       fa->next_write_seq++,
                                       ls->open_k, ls->open_v, ls->open_valid_toks,
                                       &packed);
        ls->open_page_id    = Q4_FA_INVALID_U32;
        ls->open_valid_toks = 0u;
        if (rc == Q4_FA_OK) {
            rc = fa_persist_and_commit_page_locked(fa, qsa_slot, prev_pid, spill_mode, &packed);
        }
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

    /* When an 8-token page completes (lane == 7), pack, persist & commit atomically.
     * Also promote any buffered in-RAM pages once spill_mode activates (including exact
     * multiples of Q4_FA_TOKENS_PER_PAGE such as 4096 tokens where lane == 7!). */
    if (lane == Q4_FA_TOKENS_PER_PAGE - 1u) {
        q4_fa_ufs_page_t packed;
        rc = q4_fa_pack_page4k_tq_k4v3((uint16_t)qsa_slot, page_id,
                                       fa->next_write_seq++,
                                       ls->open_k, ls->open_v, Q4_FA_TOKENS_PER_PAGE,
                                       &packed);
        ls->open_page_id    = Q4_FA_INVALID_U32;
        ls->open_valid_toks = 0u;
        if (rc == Q4_FA_OK) {
            rc = fa_persist_and_commit_page_locked(fa, qsa_slot, page_id, spill_mode, &packed);
        }
    }
    if (rc == Q4_FA_OK && spill_mode && ls->inram_pages != NULL) {
        rc = fa_promote_inram_to_spill_locked(fa, qsa_slot);
    }

    pthread_mutex_unlock(&fa->mu);
    return rc;
}

/* =========================================================================
 * 11. Async pre-MoE Prefetch Launch & Exact d=0 Verification + Attention
 * ========================================================================= */

static void fa_submit_prefetch_list_locked(q4_flashadapter_kv_t *fa,
                                           uint32_t qsa_slot,
                                           const uint32_t *page_ids,
                                           uint32_t n_pages,
                                           uint32_t *out_submitted,
                                           uint32_t *out_hits) {
    fa_layer_state_t *ls = &fa->layers[qsa_slot];
    if (fa->active_backend != Q4_FA_IO_PREAD_SYNC) {
        fa_ensure_pool_locked(fa);
    }

    uint32_t submitted = 0u;
    uint32_t hits      = 0u;
    for (uint32_t i = 0u; i < n_pages; ++i) {
        const uint32_t pid = page_ids[i];
        if (pid >= ls->pages_cap) continue;
        const uint64_t disk_off = ls->page_disk_off[pid];
        if (disk_off == UINT64_MAX) continue; /* Unspilled open tail page */

        const uint64_t key = fa_make_key(qsa_slot, pid);
        if (fa->write_in_progress && fa->writing_key == key) {
            continue; /* Skip speculative prefetch while exact page is mid-pwrite (HKV #54) */
        }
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
            q4_fa_aead_hooks_t ah;
            bool has_ah = false;
            fa_aead_hooks_snapshot_locked(fa, &ah, &has_ah);
            pthread_mutex_unlock(&fa->mu);
            q4_fa_ufs_page_t *tmp = (q4_fa_ufs_page_t *)fa_alloc_aligned(Q4_FA_PAGE_BYTES, sizeof(q4_fa_ufs_page_t));
            int rrc = tmp ? fa_pread_page4k(fd, od, disk_off, tmp) : Q4_FA_ERR_OOM;
            bool aead_op = false, aead_rj = false;
            if (rrc == Q4_FA_OK) rrc = q4_fa_validate_page4k(tmp, (uint16_t)qsa_slot, pid);
            if (rrc == Q4_FA_OK) rrc = fa_aead_open_page_inplace(&ah, has_ah, tmp, &aead_op, &aead_rj);
            fa_aead_hooks_release_snap(&ah, has_ah);
            pthread_mutex_lock(&fa->mu);
            if (aead_op) fa->stats.aead_pages_opened++;
            if (aead_rj) fa->stats.aead_auth_rejects++;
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
    if (out_submitted) *out_submitted = submitted;
    if (out_hits)      *out_hits      = hits;
}

int q4_fa_prefetch_page_ids(q4_flashadapter_kv_t *fa,
                            uint32_t qsa_slot,
                            const uint32_t *page_ids,
                            uint32_t n_pages,
                            uint32_t *out_submitted_opt) {
    if (out_submitted_opt) *out_submitted_opt = 0u;
    if (!fa || qsa_slot >= fa->cfg.n_qsa_layers) return Q4_FA_ERR_INVALID_ARG;
    if (n_pages > 0u && !page_ids) return Q4_FA_ERR_INVALID_ARG;
    if (n_pages == 0u) return Q4_FA_OK;
    if (n_pages > Q4_FA_MAX_PREFETCH_PAGES) n_pages = Q4_FA_MAX_PREFETCH_PAGES;

    pthread_mutex_lock(&fa->mu);
    fa_layer_state_t *ls = &fa->layers[qsa_slot];
    const bool has_spilled = (fa->spill_fd >= 0 && fa->next_disk_off > 0ULL && ls->inram_pages == NULL);
    if (!fa->cfg.enable_spill || (ls->seq_len < fa->cfg.min_spill_ctx_toks && !has_spilled)) {
        pthread_mutex_unlock(&fa->mu);
        return Q4_FA_OK;
    }
    if (ls->inram_pages != NULL) {
        int pr = fa_promote_inram_to_spill_locked(fa, qsa_slot);
        if (pr != Q4_FA_OK) {
            pthread_mutex_unlock(&fa->mu);
            return pr;
        }
    }
    uint32_t submitted = 0u;
    uint32_t hits = 0u;
    fa_submit_prefetch_list_locked(fa, qsa_slot, page_ids, n_pages, &submitted, &hits);
    pthread_mutex_unlock(&fa->mu);
    if (out_submitted_opt) *out_submitted_opt = submitted;
    return Q4_FA_OK;
}

int q4_fa_read_page4k_cached(q4_flashadapter_kv_t *fa,
                             uint32_t qsa_slot,
                             uint32_t page_id,
                             q4_fa_ufs_page_t *out_page) {
    if (!fa || !out_page || qsa_slot >= fa->cfg.n_qsa_layers) return Q4_FA_ERR_INVALID_ARG;

    pthread_mutex_lock(&fa->mu);
    fa_layer_state_t *ls = &fa->layers[qsa_slot];
    if (page_id >= ls->pages_cap) {
        pthread_mutex_unlock(&fa->mu);
        return Q4_FA_ERR_CTX_OVERFLOW;
    }

    if (ls->open_page_id == page_id && ls->open_valid_toks > 0u) {
        int prc = q4_fa_pack_page4k_tq_k4v3((uint16_t)qsa_slot, page_id,
                                            fa->next_write_seq,
                                            ls->open_k, ls->open_v, ls->open_valid_toks,
                                            out_page);
        pthread_mutex_unlock(&fa->mu);
        return prc;
    }
    if (ls->inram_pages && ls->inram_valid &&
        page_id < ls->inram_cap_pages && ls->inram_valid[page_id]) {
        memcpy(out_page, &ls->inram_pages[page_id], sizeof(*out_page));
        pthread_mutex_unlock(&fa->mu);
        return Q4_FA_OK;
    }

    const uint64_t key = fa_make_key(qsa_slot, page_id);
    uint32_t s = fa_ht_find(fa, key);
    while ((fa->write_in_progress && fa->writing_key == key) ||
           (s != Q4_FA_INVALID_U32 && fa->slots[s].state == FA_SLOT_LOADING)) {
        pthread_cond_wait(&fa->cv_slot, &fa->mu);
        s = fa_ht_find(fa, key);
    }
    if (s != Q4_FA_INVALID_U32 && fa->slots[s].state == FA_SLOT_READY) {
        fa_cache_promote_hit_locked(fa, s);
        memcpy(out_page, &fa->cache_slab[s], sizeof(*out_page));
        pthread_mutex_unlock(&fa->mu);
        return Q4_FA_OK;
    }
    if (s != Q4_FA_INVALID_U32 && fa->slots[s].state == FA_SLOT_ERROR) {
        int erc = fa->slots[s].last_err ? fa->slots[s].last_err : Q4_FA_ERR_IO;
        if (fa->slots[s].pin_cnt == 0u) fa_evict_slot_locked(fa, s);
        pthread_mutex_unlock(&fa->mu);
        return erc;
    }

    const uint64_t disk_off = ls->page_disk_off[page_id];
    if (disk_off == UINT64_MAX || fa->spill_fd < 0) {
        pthread_mutex_unlock(&fa->mu);
        return Q4_FA_ERR_NOT_FOUND;
    }

    uint32_t reserved_s = fa_cache_acquire_slot_locked(fa);
    if (reserved_s != Q4_FA_INVALID_U32) {
        if (fa_ht_insert(fa, key, reserved_s)) {
            fa->slots[reserved_s].key        = key;
            fa->slots[reserved_s].layer_slot = (uint16_t)qsa_slot;
            fa->slots[reserved_s].page_id    = page_id;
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

    const int  fd = fa->spill_fd;
    const bool od = fa->spill_o_direct;
    q4_fa_aead_hooks_t ah;
    bool has_ah = false;
    fa_aead_hooks_snapshot_locked(fa, &ah, &has_ah);
    pthread_mutex_unlock(&fa->mu);

    q4_fa_ufs_page_t *tmp = (q4_fa_ufs_page_t *)fa_alloc_aligned(
        Q4_FA_PAGE_BYTES, sizeof(q4_fa_ufs_page_t));
    int rrc = tmp ? fa_pread_page4k(fd, od, disk_off, tmp) : Q4_FA_ERR_OOM;
    bool aead_op = false, aead_rj = false;
    if (rrc == Q4_FA_OK) {
        rrc = q4_fa_validate_page4k(tmp, (uint16_t)qsa_slot, page_id);
    }
    if (rrc == Q4_FA_OK) {
        rrc = fa_aead_open_page_inplace(&ah, has_ah, tmp, &aead_op, &aead_rj);
    }
    fa_aead_hooks_release_snap(&ah, has_ah);

    pthread_mutex_lock(&fa->mu);
    if (aead_op) fa->stats.aead_pages_opened++;
    if (aead_rj) fa->stats.aead_auth_rejects++;
    if (rrc == Q4_FA_OK && tmp) {
        fa->stats.ufs_bytes_read_sync += Q4_FA_PAGE_BYTES;
        if (reserved_s != Q4_FA_INVALID_U32) {
            memcpy(&fa->cache_slab[reserved_s], tmp, sizeof(q4_fa_ufs_page_t));
            fa->slots[reserved_s].state    = FA_SLOT_READY;
            fa->slots[reserved_s].last_err = Q4_FA_OK;
            if (fa->slots[reserved_s].pin_cnt > 0u) fa->slots[reserved_s].pin_cnt--;
            pthread_cond_broadcast(&fa->cv_slot);
        }
        memcpy(out_page, tmp, sizeof(*out_page));
    } else {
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
    }
    pthread_mutex_unlock(&fa->mu);
    free(tmp);
    return rrc;
}

typedef struct fa_rba_live_res_ctx_s {
    const q4_flashadapter_kv_t *fa;
    uint32_t                    qsa_slot;
} fa_rba_live_res_ctx_t;

static bool fa_rba_live_is_resident_locked(void *user_ctx, uint32_t page_id) {
    const fa_rba_live_res_ctx_t *rc = (const fa_rba_live_res_ctx_t *)user_ctx;
    if (!rc || !rc->fa) return false;
    const uint32_t s = fa_ht_find(rc->fa, fa_make_key(rc->qsa_slot, page_id));
    return (s != Q4_FA_INVALID_U32 && rc->fa->slots[s].state == FA_SLOT_READY);
}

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

    /* Small context (< 4K, not yet spilled/attached) or spill disabled: bypass async UFS prefetch */
    const bool has_spilled = (fa->spill_fd >= 0 && fa->next_disk_off > 0ULL && ls->inram_pages == NULL);
    if (!fa->cfg.enable_spill || (n_kv < fa->cfg.min_spill_ctx_toks && !has_spilled)) {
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

    /* Task V41-5 Guarded Working-Set Reuse (R<=8 + cos>=0.55): skip redundant UFS prefetch
     * when working set is valid, within refresh period, and query has not drifted! */
    if (fa->cfg.hkv_refresh_interval > Q4_FA_HKV_REFRESH_MIN &&
        ls->hkv_working_set_valid && ls->hkv_cached_n_pages > 0u &&
        ls->hkv_steps_since_refresh < fa->cfg.hkv_refresh_interval &&
        n_kv <= ls->hkv_cached_seq_len + Q4_FA_RECENT_TOKENS) {
        float cos_pred = q4_fa_query_cosine_512(q_ix, ls->hkv_last_q_ix);
        if (cos_pred >= fa->cfg.hkv_drift_cos_tau) {
            uint32_t n_cached = ls->hkv_cached_n_pages;
            if (n_cached > Q4_FA_MAX_PREFETCH_PAGES) n_cached = Q4_FA_MAX_PREFETCH_PAGES;
            memcpy(out_ticket->predicted_pages, ls->hkv_cached_pages,
                   (size_t)n_cached * sizeof(uint32_t));
            out_ticket->n_predicted_pages      = n_cached;
            out_ticket->n_submitted_io         = 0u;
            out_ticket->n_cache_hits_at_submit = n_cached;
            out_ticket->active                 = true;
            fa->stats.prefetch_tickets_issued++;
            pthread_mutex_unlock(&fa->mu);
            return Q4_FA_OK;
        }
    }

    const uint32_t n_r4 = n_kv >> 2u;
    float *r4_sc = NULL;
    if (n_r4 > 0u) {
        r4_sc = (float *)calloc((size_t)n_r4, sizeof(float));
        if (!r4_sc) {
            pthread_mutex_unlock(&fa->mu);
            return Q4_FA_ERR_OOM;
        }
        int src = fa_score_layer_idx_locked(fa, qsa_slot, q_ix, n_r4, r4_sc);
        if (src != Q4_FA_OK) {
            free(r4_sc);
            pthread_mutex_unlock(&fa->mu);
            return src;
        }
    }

    uint32_t n_pred = 0u;
    const uint32_t eff_topk_pred = q4_fa_browsa_adaptive_page_budget(
        r4_sc, n_r4, n_kv, fa->topk_pages,
        fa->cfg.enable_browsa, fa->cfg.rba_sacred_quran_lock, NULL);
    fa_rba_live_res_ctx_t rba_ctx_pred = { fa, qsa_slot };
    int trc = q4_fa_select_topk_pages_from_r4_rba(r4_sc, n_r4, n_kv,
                                                  eff_topk_pred, fa->cfg.overfetch_pct,
                                                  fa->cfg.hkv_select_m1p4,
                                                  ls->pd_lru, false,
                                                  fa_rba_live_is_resident_locked, &rba_ctx_pred,
                                                  fa->cfg.enable_rba, fa->cfg.rba_sacred_quran_lock,
                                                  fa->cfg.rba_sigma_bonus, fa->cfg.rba_min_ctx_tokens,
                                                  out_ticket->predicted_pages, NULL,
                                                  &n_pred, NULL, NULL, NULL);
    free(r4_sc);
    if (trc != Q4_FA_OK) {
        pthread_mutex_unlock(&fa->mu);
        return trc;
    }

    out_ticket->n_predicted_pages = n_pred;
    out_ticket->active            = true;
    fa->stats.prefetch_tickets_issued++;

    uint32_t submitted = 0u;
    uint32_t hits      = 0u;
    fa_submit_prefetch_list_locked(fa, qsa_slot, out_ticket->predicted_pages, n_pred,
                                   &submitted, &hits);
    out_ticket->n_submitted_io         = submitted;
    out_ticket->n_cache_hits_at_submit = hits;

    pthread_mutex_unlock(&fa->mu);
    return Q4_FA_OK;
}

typedef struct fa_cold_miss_req_s {
    uint32_t orig_idx;
    uint32_t pid;
    uint64_t disk_off;
    uint32_t reserved_s;
    int      err;
} fa_cold_miss_req_t;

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

    /* Heap-allocate per-call verify scratch (~24 KiB) to keep host/Android worker pthread stacks < 2 KiB. */
    typedef struct fa_d0_verify_scratch {
        q4_fa_ufs_page_t        open_packed;
        uint32_t                exact_pages[Q4_FA_MAX_PREFETCH_PAGES];
        const q4_fa_ufs_page_t *page_ptrs[Q4_FA_MAX_PREFETCH_PAGES];
        uint32_t                pinned_slots[Q4_FA_MAX_PREFETCH_PAGES];
        fa_cold_miss_req_t      cold_reqs[Q4_FA_MAX_PREFETCH_PAGES];
    } fa_d0_verify_scratch_t;
    fa_d0_verify_scratch_t *d0_scr = (fa_d0_verify_scratch_t *)calloc(1u, sizeof(*d0_scr));
    if (!d0_scr) {
        free(temp_sync_pages);
        free(side_pos_snap);
        free(side_k_snap);
        free(side_v_snap);
        return Q4_FA_ERR_OOM;
    }

    pthread_mutex_lock(&fa->mu);
    fa_layer_state_t *ls = &fa->layers[qsa_slot];
    const uint32_t n_kv = ls->seq_len;
    if (n_kv == 0u) {
        memset(out_16x256, 0, (size_t)(Q4_FA_Q_HEADS * Q4_FA_HEAD_DIM) * sizeof(float));
        if (out_verify_opt) *out_verify_opt = vr;
        pthread_mutex_unlock(&fa->mu);
        free(d0_scr);
        free(temp_sync_pages);
        free(side_pos_snap);
        free(side_k_snap);
        free(side_v_snap);
        return Q4_FA_OK;
    }

    /* 1. Compute EXACT d=0 QSA top-k pages (or Guarded HKV Working-Set Reuse when R in [2..8]
     *    and query cosine >= drift_cos_tau >= 0.55!). */
    const uint32_t cur_n_pages_init = ((n_kv - 1u) / Q4_FA_TOKENS_PER_PAGE) + 1u;
    uint32_t *exact_pages = d0_scr->exact_pages;
    uint32_t n_exact   = 0u;
    uint32_t pd_misses = 0u;
    bool reused_ws = false;

    if (fa->cfg.hkv_refresh_interval > Q4_FA_HKV_REFRESH_MIN &&
        ls->hkv_working_set_valid && ls->hkv_cached_n_pages > 0u) {
        const float q_cos = q4_fa_query_cosine_512(exact_q_ix_512, ls->hkv_last_q_ix);
        vr.hkv_query_cos = q_cos;
        const bool drifted        = (q_cos < fa->cfg.hkv_drift_cos_tau);
        const bool seq_jumped     = (n_kv > ls->hkv_cached_seq_len + Q4_FA_RECENT_TOKENS);
        const bool period_expired = (ls->hkv_steps_since_refresh >= fa->cfg.hkv_refresh_interval);

        if (!drifted && !seq_jumped && !period_expired) {
            for (uint32_t i = 0u; i < ls->hkv_cached_n_pages && n_exact < fa->topk_pages; ++i) {
                uint32_t pid = ls->hkv_cached_pages[i];
                if (pid < cur_n_pages_init) exact_pages[n_exact++] = pid;
            }
            /* Ensure an active unspilled open tail page (in RAM -> 0 UFS I/O) is attended! */
            if (ls->open_page_id != Q4_FA_INVALID_U32 && ls->open_valid_toks > 0u &&
                ls->open_page_id < cur_n_pages_init) {
                const uint32_t open_pid = ls->open_page_id;
                bool has_open_pid = false;
                for (uint32_t i = 0u; i < n_exact; ++i) {
                    if (exact_pages[i] == open_pid) { has_open_pid = true; break; }
                }
                if (!has_open_pid && fa->topk_pages > 0u) {
                    if (n_exact < fa->topk_pages) exact_pages[n_exact++] = open_pid;
                    else exact_pages[n_exact - 1u] = open_pid;
                }
            }
            ls->hkv_steps_since_refresh++;
            fa->stats.hkv_working_set_reuses++;
            vr.hkv_reused_working_set = true;
            reused_ws = true;
            if (ls->pd_lru != NULL) {
                q4_fa_pd_lru_state_t pds;
                q4_fa_pd_lru_get_state(ls->pd_lru, &pds);
                vr.pd_lru_misses   = 0u;
                vr.pd_lru_pi_after = pds.pi;
                vr.pd_lru_lambda   = pds.last_lambda;
            }
        } else if (drifted) {
            vr.hkv_drift_invalidated = true;
            fa->stats.hkv_drift_invalidations++;
        }
    }

    if (!reused_ws) {
        const uint32_t n_r4 = n_kv >> 2u;
        float *r4_sc = NULL;
        if (n_r4 > 0u) {
            r4_sc = (float *)calloc((size_t)n_r4, sizeof(float));
            if (!r4_sc) {
                pthread_mutex_unlock(&fa->mu);
                free(d0_scr);
                free(temp_sync_pages);
                free(side_pos_snap);
                free(side_k_snap);
                free(side_v_snap);
                return Q4_FA_ERR_OOM;
            }
            int src = fa_score_layer_idx_locked(fa, qsa_slot, exact_q_ix_512, n_r4, r4_sc);
            if (src != Q4_FA_OK) {
                free(r4_sc);
                pthread_mutex_unlock(&fa->mu);
                free(d0_scr);
                free(temp_sync_pages);
                free(side_pos_snap);
                free(side_k_snap);
                free(side_v_snap);
                return src;
            }
        }

        const uint32_t eff_topk_d0 = q4_fa_browsa_adaptive_page_budget(
            r4_sc, n_r4, n_kv, fa->topk_pages,
            fa->cfg.enable_browsa, fa->cfg.rba_sacred_quran_lock, NULL);
        vr.browsa_eff_topk_pages = eff_topk_d0;
        if (eff_topk_d0 < fa->topk_pages) fa->stats.browsa_adaptations++;
        bool  rba_app = false;
        float rba_bon = 0.0f;
        fa_rba_live_res_ctx_t rba_ctx_d0 = { fa, qsa_slot };
        int trc = q4_fa_select_topk_pages_from_r4_rba(r4_sc, n_r4, n_kv,
                                                      eff_topk_d0, 0u,
                                                      fa->cfg.hkv_select_m1p4,
                                                      ls->pd_lru, (ls->pd_lru != NULL),
                                                      fa_rba_live_is_resident_locked, &rba_ctx_d0,
                                                      fa->cfg.enable_rba, fa->cfg.rba_sacred_quran_lock,
                                                      fa->cfg.rba_sigma_bonus, fa->cfg.rba_min_ctx_tokens,
                                                      exact_pages, NULL, &n_exact, &pd_misses,
                                                      &rba_app, &rba_bon);
        vr.rba_applied       = rba_app;
        vr.rba_sigma_applied = rba_bon;
        if (rba_app) fa->stats.rba_activations++;
        else if (fa->cfg.enable_rba && !fa->cfg.rba_sacred_quran_lock && n_kv < Q4_FA_RBA_MIN_CTX_TOKENS) {
            fa->stats.rba_bypassed_short_ctx++;
        }
        free(r4_sc);
        if (trc != Q4_FA_OK) {
            pthread_mutex_unlock(&fa->mu);
            free(d0_scr);
            free(temp_sync_pages);
            free(side_pos_snap);
            free(side_k_snap);
            free(side_v_snap);
            return trc;
        }
        fa->stats.hkv_refreshes++;
        if (fa->cfg.hkv_refresh_interval > Q4_FA_HKV_REFRESH_MIN) {
            uint32_t n_store = (n_exact <= Q4_FA_MAX_PREFETCH_PAGES) ? n_exact : Q4_FA_MAX_PREFETCH_PAGES;
            memcpy(ls->hkv_cached_pages, exact_pages, (size_t)n_store * sizeof(uint32_t));
            ls->hkv_cached_n_pages      = n_store;
            memcpy(ls->hkv_last_q_ix, exact_q_ix_512, sizeof(ls->hkv_last_q_ix));
            if (fa->cfg.hkv_stagger && !ls->hkv_stagger_seeded) {
                const uint32_t r_int = fa->cfg.hkv_refresh_interval;
                const uint32_t n_lay = fa->cfg.n_qsa_layers ? fa->cfg.n_qsa_layers : 1u;
                const uint32_t phase = (qsa_slot * r_int) / n_lay;
                ls->hkv_steps_since_refresh = (phase == 0u) ? 1u : (r_int - phase + 1u);
                ls->hkv_stagger_seeded      = true;
            } else {
                ls->hkv_steps_since_refresh = 1u;
            }
            ls->hkv_cached_seq_len      = n_kv;
            ls->hkv_working_set_valid   = (n_store > 0u);
        }
        if (ls->pd_lru != NULL) {
            q4_fa_pd_lru_state_t pds;
            q4_fa_pd_lru_get_state(ls->pd_lru, &pds);
            vr.pd_lru_misses   = pd_misses;
            vr.pd_lru_pi_after = pds.pi;
            vr.pd_lru_lambda   = pds.last_lambda;
            fa->stats.pd_lru_total_misses += (uint64_t)pds.last_misses;
            fa->stats.pd_lru_total_hits   += (uint64_t)pds.last_hits;
        }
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

    /* Pack currently open partial page if present and freeze its snapshotted page_id
     * across subsequent fa->mu unlocks (cv_slot wait / cold-miss pread). */
    q4_fa_ufs_page_t *open_packed_p = &d0_scr->open_packed;
    bool has_open = false;
    uint32_t open_pid_snap = Q4_FA_INVALID_U32;
    if (ls->open_page_id != Q4_FA_INVALID_U32 && ls->open_valid_toks > 0u) {
        if (q4_fa_pack_page4k_tq_k4v3((uint16_t)qsa_slot, ls->open_page_id,
                                      fa->next_write_seq,
                                      ls->open_k, ls->open_v, ls->open_valid_toks,
                                      open_packed_p) == Q4_FA_OK) {
            has_open      = true;
            open_pid_snap = open_packed_p->hdr.page_id;
        }
    }

    const bool has_spilled = (fa->spill_fd >= 0 && fa->next_disk_off > 0ULL && ls->inram_pages == NULL);
    const bool use_inram_fb = (!fa->cfg.enable_spill ||
                               (n_kv < fa->cfg.min_spill_ctx_toks && !has_spilled));
    const q4_fa_ufs_page_t **page_ptrs = d0_scr->page_ptrs;
    uint32_t *pinned_slots = d0_scr->pinned_slots;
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
            if (has_open && pid == open_pid_snap) {
                page_ptrs[n_ptrs++] = open_packed_p;
                vr.n_inram_fallback_tokens += open_packed_p->hdr.valid_tokens;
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
        /* Exact d=0 verification against Hit-Priority LRU + deadlock-free two-phase
         * coalesced contiguous sync cold-miss pread() runs (up to 64 KiB/syscall)! */
        fa->stats.d0_verifications++;
        if (!temp_sync_pages && n_exact > 0u) {
            rc = Q4_FA_ERR_OOM;
        }

        /* Phase 1a: Wait for any in-flight async prefetches or spill writes while holding ZERO pins &
         * ZERO FA_SLOT_LOADING reservations -> 100% ABBA deadlock-free under TSan! Repeat until a
         * full pass over exact_pages[0..n_exact-1] completes without unlocking fa->mu so Phase 1b
         * observes zero FA_SLOT_LOADING or active writing_key entries. */
        bool phase1a_waited = false;
        do {
            phase1a_waited = false;
            for (uint32_t i = 0u; rc == Q4_FA_OK && i < n_exact; ++i) {
                const uint32_t pid = exact_pages[i];
                if (has_open && pid == open_pid_snap) continue;
                if (pid >= ls->pages_cap) {
                    rc = Q4_FA_ERR_CTX_OVERFLOW;
                    break;
                }
                const uint64_t key = fa_make_key(qsa_slot, pid);
                uint32_t s = fa_ht_find(fa, key);
                while ((fa->write_in_progress && fa->writing_key == key) ||
                       (s != Q4_FA_INVALID_U32 && fa->slots[s].state == FA_SLOT_LOADING)) {
                    phase1a_waited = true;
                    pthread_cond_wait(&fa->cv_slot, &fa->mu);
                    s = fa_ht_find(fa, key);
                }
            }
        } while (rc == Q4_FA_OK && phase1a_waited);

        /* Phase 1b: Pin all ready cache hits & reserve single-flight FA_SLOT_LOADING
         * slots for cold misses WITHOUT ever calling pthread_cond_wait! */
        fa_cold_miss_req_t *cold_reqs = d0_scr->cold_reqs;
        uint32_t n_cold = 0u;

        for (uint32_t i = 0u; rc == Q4_FA_OK && i < n_exact; ++i) {
            const uint32_t pid = exact_pages[i];
            if (has_open && pid == open_pid_snap) {
                page_ptrs[i] = open_packed_p;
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

            if (s != Q4_FA_INVALID_U32 && fa->slots[s].state == FA_SLOT_READY) {
                fa_cache_promote_hit_locked(fa, s);
                fa->slots[s].pin_cnt++;
                pinned_slots[n_pinned++] = s;
                page_ptrs[i] = &fa->cache_slab[s];
                vr.n_prefetch_hits++;
                fa->stats.d0_prefetch_hits++;
                continue;
            }

            if (s != Q4_FA_INVALID_U32 && fa->slots[s].state == FA_SLOT_ERROR) {
                rc = fa->slots[s].last_err ? fa->slots[s].last_err : Q4_FA_ERR_IO;
                if (fa->slots[s].pin_cnt == 0u) {
                    fa_evict_slot_locked(fa, s);
                }
                break;
            }

            const uint64_t disk_off = ls->page_disk_off[pid];
            if (disk_off == UINT64_MAX) {
                rc = Q4_FA_ERR_NOT_FOUND;
                break;
            }

            uint32_t reserved_s = Q4_FA_INVALID_U32;
            if (s == Q4_FA_INVALID_U32) {
                reserved_s = fa_cache_acquire_slot_locked(fa);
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
            }

            if (!temp_sync_pages || n_cold >= fa->topk_pages) {
                if (reserved_s != Q4_FA_INVALID_U32) {
                    if (fa->slots[reserved_s].pin_cnt > 0u) fa->slots[reserved_s].pin_cnt--;
                    if (fa->slots[reserved_s].pin_cnt == 0u) fa_evict_slot_locked(fa, reserved_s);
                    pthread_cond_broadcast(&fa->cv_slot);
                }
                rc = Q4_FA_ERR_OOM;
                break;
            }

            cold_reqs[n_cold].orig_idx   = i;
            cold_reqs[n_cold].pid        = pid;
            cold_reqs[n_cold].disk_off   = disk_off;
            cold_reqs[n_cold].reserved_s = reserved_s;
            cold_reqs[n_cold].err        = Q4_FA_OK;
            n_cold++;
        }

        if (rc != Q4_FA_OK) {
            /* Roll back any FA_SLOT_LOADING reservations made before Phase 1b error */
            for (uint32_t j = 0u; j < n_cold; ++j) {
                uint32_t rs = cold_reqs[j].reserved_s;
                if (rs != Q4_FA_INVALID_U32) {
                    if (fa->slots[rs].pin_cnt > 0u) fa->slots[rs].pin_cnt--;
                    if (fa->slots[rs].pin_cnt == 0u) fa_evict_slot_locked(fa, rs);
                }
            }
            if (n_cold > 0u) pthread_cond_broadcast(&fa->cv_slot);
        } else if (n_cold > 0u) {
            /* Phase 2: Sort cold misses by disk_off & issue coalesced contiguous 4 KiB
             * pread() runs (up to 16 pages = 64 KiB / syscall) unlocked! */
            for (uint32_t a = 1u; a < n_cold; ++a) {
                fa_cold_miss_req_t tmp_req = cold_reqs[a];
                uint32_t b = a;
                while (b > 0u && cold_reqs[b - 1u].disk_off > tmp_req.disk_off) {
                    cold_reqs[b] = cold_reqs[b - 1u];
                    b--;
                }
                cold_reqs[b] = tmp_req;
            }

            const int  fd = fa->spill_fd;
            const bool od = fa->spill_o_direct;
            q4_fa_aead_hooks_t ah;
            bool has_ah = false;
            fa_aead_hooks_snapshot_locked(fa, &ah, &has_ah);
            pthread_mutex_unlock(&fa->mu);

            uint32_t sync_iops_runs = 0u;
            uint64_t cold_aead_opened = 0ULL, cold_aead_rej = 0ULL;
            int first_io_err = Q4_FA_OK;
            uint32_t r0 = 0u;
            while (r0 < n_cold) {
                uint32_t r1 = r0 + 1u;
                while (r1 < n_cold && (r1 - r0) < 16u &&
                       cold_reqs[r1].disk_off == cold_reqs[r1 - 1u].disk_off + (uint64_t)Q4_FA_PAGE_BYTES) {
                    r1++;
                }
                const uint32_t run_len = r1 - r0;
                int rrc = fa_pread_pages4k_run(fd, od, cold_reqs[r0].disk_off,
                                               &temp_sync_pages[r0], run_len);
                sync_iops_runs++;
                for (uint32_t j = r0; j < r1; ++j) {
                    int jrc = rrc;
                    if (jrc == Q4_FA_OK) {
                        jrc = q4_fa_validate_page4k(&temp_sync_pages[j],
                                                    (uint16_t)qsa_slot, cold_reqs[j].pid);
                    }
                    if (jrc == Q4_FA_OK) {
                        bool aop = false, arj = false;
                        jrc = fa_aead_open_page_inplace(&ah, has_ah, &temp_sync_pages[j], &aop, &arj);
                        if (aop) cold_aead_opened++;
                        if (arj) cold_aead_rej++;
                    }
                    cold_reqs[j].err = jrc;
                    if (jrc != Q4_FA_OK && first_io_err == Q4_FA_OK) first_io_err = jrc;
                }
                r0 = r1;
            }
            fa_aead_hooks_release_snap(&ah, has_ah);

            pthread_mutex_lock(&fa->mu);
            fa->stats.aead_pages_opened += cold_aead_opened;
            fa->stats.aead_auth_rejects += cold_aead_rej;
            vr.hkv_sync_iops_runs = sync_iops_runs;
            fa->stats.hkv_sync_iops_runs += (uint64_t)sync_iops_runs;

            for (uint32_t j = 0u; j < n_cold; ++j) {
                const uint32_t rs  = cold_reqs[j].reserved_s;
                const uint32_t pid = cold_reqs[j].pid;
                const uint64_t key = fa_make_key(qsa_slot, pid);
                const int      jrc = cold_reqs[j].err;
                if (jrc != Q4_FA_OK) {
                    if (jrc == Q4_FA_ERR_TORN_PAGE) fa->stats.torn_read_rejects++;
                    else fa->stats.io_errors++;
                    if (rs != Q4_FA_INVALID_U32) {
                        if (fa->slots[rs].pin_cnt > 0u) fa->slots[rs].pin_cnt--;
                        if (fa->slots[rs].pin_cnt == 0u) {
                            fa_evict_slot_locked(fa, rs);
                        } else {
                            fa->slots[rs].state    = FA_SLOT_ERROR;
                            fa->slots[rs].last_err = jrc;
                        }
                    }
                    continue;
                }

                fa->stats.ufs_bytes_read_sync += Q4_FA_PAGE_BYTES;
                fa->stats.d0_sync_cold_misses++;
                vr.n_sync_cold_misses++;

                if (rs != Q4_FA_INVALID_U32) {
                    memcpy(&fa->cache_slab[rs], &temp_sync_pages[j], sizeof(q4_fa_ufs_page_t));
                    fa->slots[rs].state    = FA_SLOT_READY;
                    fa->slots[rs].last_err = Q4_FA_OK;
                    /* Keep pin_cnt == 1u for upcoming unlocked GQA attention pass */
                    pinned_slots[n_pinned++] = rs;
                    page_ptrs[cold_reqs[j].orig_idx] = &fa->cache_slab[rs];
                } else {
                    /* Did NOT hold an FA_SLOT_LOADING reservation across the unlocked pread(),
                     * so a concurrent writer may have committed a newer page version on disk
                     * and updated residual moments in the meantime! NEVER insert this
                     * unreserved snapshot into the shared cache (prevents ABA stale-cache
                     * poisoning of residual-moment subtraction!). Prefer a fresh READY slot
                     * if one now exists; otherwise use temp_sync_pages[j] transiently. */
                    uint32_t ex = fa_ht_find(fa, key);
                    if (ex != Q4_FA_INVALID_U32 && fa->slots[ex].state == FA_SLOT_READY &&
                        n_pinned < Q4_FA_MAX_PREFETCH_PAGES) {
                        fa_cache_promote_hit_locked(fa, ex);
                        fa->slots[ex].pin_cnt++;
                        pinned_slots[n_pinned++] = ex;
                        page_ptrs[cold_reqs[j].orig_idx] = &fa->cache_slab[ex];
                    } else {
                        page_ptrs[cold_reqs[j].orig_idx] = &temp_sync_pages[j];
                    }
                }
            }
            pthread_cond_broadcast(&fa->cv_slot);
            if (first_io_err != Q4_FA_OK) rc = first_io_err;
        }
        if (rc == Q4_FA_OK) n_ptrs = n_exact;
    }

    /* Build thread-local exact-mean residual snapshot R = {A \ U} under fa->mu before unlocking! */
    q4_fa_res_moment_t *res_snap = NULL;
    uint32_t n_res_snap = 0u;
    if (rc == Q4_FA_OK && fa->cfg.enable_residual_mean &&
        ls->res_moments && ls->res_page_in_moments &&
        ls->res_group_pages > 0u && ls->res_n_groups > 0u) {
        const uint32_t cur_n_pages = ((n_kv - 1u) / Q4_FA_TOKENS_PER_PAGE) + 1u;
        const uint32_t grp_pgs     = ls->res_group_pages;
        uint32_t active_grps       = ((cur_n_pages - 1u) / grp_pgs) + 1u;
        if (active_grps > ls->res_n_groups) active_grps = ls->res_n_groups;
        const size_t   snap_cap    = (size_t)active_grps + 1u;
        const size_t   unf_bm_b    = ((size_t)cur_n_pages + 7u) >> 3u;
        uint8_t       *unf_bm      = (uint8_t *)calloc(unf_bm_b ? unf_bm_b : 1u, 1u);
        size_t         snap_bytes  = 0u;
        if (!unf_bm || !fa_mul_size(snap_cap, sizeof(q4_fa_res_moment_t), &snap_bytes)) {
            free(unf_bm);
            rc = Q4_FA_ERR_OOM;
        } else {
            res_snap = (q4_fa_res_moment_t *)malloc(snap_bytes);
            if (!res_snap) {
                free(unf_bm);
                rc = Q4_FA_ERR_OOM;
            } else {
                for (uint32_t i = 0u; i < n_ptrs; ++i) {
                    if (page_ptrs[i] && page_ptrs[i]->hdr.page_id < cur_n_pages) {
                        fa_bitmap_set(unf_bm, page_ptrs[i]->hdr.page_id);
                    }
                }
                for (uint32_t g = 0u; g < active_grps && (size_t)n_res_snap < snap_cap; ++g) {
                    if (ls->res_moments[g].count == 0u) continue;
                    if (grp_pgs == 1u) {
                        if (g < cur_n_pages && fa_bitmap_get(unf_bm, g)) continue;
                        res_snap[n_res_snap++] = ls->res_moments[g];
                    } else {
                        q4_fa_res_moment_t *dst = &res_snap[n_res_snap];
                        *dst = ls->res_moments[g];
                        for (uint32_t i = 0u; i < n_ptrs; ++i) {
                            const q4_fa_ufs_page_t *pg = page_ptrs[i];
                            if (!pg) continue;
                            const uint32_t pid = pg->hdr.page_id;
                            if (pid >= ls->pages_cap || (pid / grp_pgs) != g) continue;
                            if (!fa_bitmap_get(ls->res_page_in_moments, pid)) continue;
                            const q4_fa_ufs_page_t *sub_pg = pg;
                            if (pg == open_packed_p) {
                                /* Open partial page (mid-rewrite or concurrently flushed while
                                 * unlocked): subtract the exact committed page from moments! */
                                sub_pg = NULL;
                                if (ls->inram_pages && ls->inram_valid &&
                                    pid < ls->inram_cap_pages && ls->inram_valid[pid]) {
                                    sub_pg = &ls->inram_pages[pid];
                                } else {
                                    uint32_t cs = fa_ht_find(fa, fa_make_key(qsa_slot, pid));
                                    if (cs != Q4_FA_INVALID_U32 && fa->slots[cs].state == FA_SLOT_READY) {
                                        sub_pg = &fa->cache_slab[cs];
                                    } else if (ls->page_disk_off[pid] != UINT64_MAX && fa->spill_fd >= 0) {
                                        bool aop = false, arj = false;
                                        if (fa_pread_page4k(fa->spill_fd, fa->spill_o_direct,
                                                            ls->page_disk_off[pid], fa->sync_io_buf) == Q4_FA_OK &&
                                            q4_fa_validate_page4k(fa->sync_io_buf, (uint16_t)qsa_slot, pid) == Q4_FA_OK &&
                                            fa_aead_open_page_inplace(&fa->aead_hooks, fa->has_aead_hooks,
                                                                      fa->sync_io_buf, &aop, &arj) == Q4_FA_OK) {
                                            if (aop) fa->stats.aead_pages_opened++;
                                            sub_pg = fa->sync_io_buf;
                                        } else if (arj) {
                                            fa->stats.aead_auth_rejects++;
                                        }
                                    }
                                }
                            }
                            if (sub_pg && fa->res_scratch_reader) {
                                if (q4_fa_res_moment_from_page4k(sub_pg, UINT32_MAX, fa->res_scratch_reader) == Q4_FA_OK &&
                                    fa->res_scratch_reader->count <= dst->count) {
                                    (void)q4_fa_res_moment_subtract(dst, dst, fa->res_scratch_reader);
                                }
                            }
                        }
                        if (dst->count > 0u) n_res_snap++;
                    }
                }
                /* If an uncommitted open partial page was not selected, include it in residual! */
                if (has_open && open_pid_snap < cur_n_pages &&
                    !fa_bitmap_get(unf_bm, open_pid_snap) &&
                    !fa_bitmap_get(ls->res_page_in_moments, open_pid_snap) &&
                    (size_t)n_res_snap < snap_cap) {
                    if (q4_fa_res_moment_from_page4k(open_packed_p, n_kv, &res_snap[n_res_snap]) == Q4_FA_OK &&
                        res_snap[n_res_snap].count > 0u) {
                        n_res_snap++;
                    }
                }
                uint32_t res_toks = 0u;
                for (uint32_t ri = 0u; ri < n_res_snap; ++ri) res_toks += res_snap[ri].count;
                vr.n_residual_regions = n_res_snap;
                vr.n_residual_tokens  = res_toks;
                fa->stats.residual_evals++;
                free(unf_bm);
            }
        }
    }

    /* Unlock fa->mu BEFORE GQA 8:1 attention so async prefetch workers and
     * concurrent layers' pre-MoE lookaheads overlap with zero mutex stall! */
    pthread_mutex_unlock(&fa->mu);

    float res_mass_16[Q4_FA_Q_HEADS];
    memset(res_mass_16, 0, sizeof(res_mass_16));
    if (rc == Q4_FA_OK) {
        rc = q4_fa_attend_pages_gqa8_with_residual(
            q_post_rope_16x256,
            page_ptrs, n_ptrs,
            side_k_snap, side_v_snap, side_pos_snap, side_n,
            res_snap, n_res_snap,
            NULL, fa->cfg.enable_residual_mean ? fa->cfg.residual_eta : 0.0f,
            n_kv, attn_scale, out_16x256,
            fa->cfg.enable_residual_mean ? res_mass_16 : NULL);
        if (rc == Q4_FA_OK && fa->cfg.enable_residual_mean) {
            float mmax = 0.0f;
            for (uint32_t h = 0u; h < Q4_FA_Q_HEADS; ++h) {
                if (res_mass_16[h] > mmax) mmax = res_mass_16[h];
            }
            vr.max_residual_mass = mmax;
        }
    }
    free(res_snap);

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

    free(d0_scr);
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

int q4_fa_get_idx_spill_fd(const q4_flashadapter_kv_t *fa) {
    if (!fa) return -1;
    q4_flashadapter_kv_t *m = (q4_flashadapter_kv_t *)fa;
    pthread_mutex_lock(&m->mu);
    int fd = m->idx_spill_fd;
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
    out_stats->n_qsa_layers                = m->cfg.n_qsa_layers;
    out_stats->max_ctx_toks                = m->cfg.max_ctx_toks;
    out_stats->cache_capacity_pages        = m->cache_cap;
    out_stats->cache_used_pages            = m->used_pages;
    out_stats->cache_protected_pages       = m->prot_count;
    out_stats->cache_probation_pages       = m->prob_count;
    out_stats->extra_weight_bytes          = 0ULL;
    out_stats->o_direct_active             = m->spill_o_direct;
    out_stats->io_uring_active             = false; /* Async worker pread is the live I/O execution path */
    out_stats->spill_file_open             = (m->spill_fd >= 0);
    out_stats->unlinked_on_open            = m->unlinked_on_open;
    out_stats->active_backend              = m->active_backend;
    out_stats->active_idx_mode             = m->cfg.idx_mode;
    out_stats->pd_lru_enabled              = m->cfg.enable_pd_lru;
    out_stats->residual_mean_enabled       = m->cfg.enable_residual_mean;
    out_stats->hkv_select_m1p4_enabled     = m->cfg.hkv_select_m1p4;
    out_stats->hkv_refresh_interval        = m->cfg.hkv_refresh_interval;
    out_stats->hkv_drift_cos_tau           = m->cfg.hkv_drift_cos_tau;
    out_stats->hkv_allow_ri16              = m->cfg.hkv_allow_ri16;
    out_stats->hkv_stagger_enabled         = m->cfg.hkv_stagger;
    out_stats->idx_spill_enabled           = m->cfg.enable_idx_spill;
    out_stats->idx_spill_exact_fp16        = m->cfg.enable_idx_spill;
    out_stats->idx_spill_file_open         = (m->idx_spill_fd >= 0);
    out_stats->idx_spill_o_direct_active   = m->idx_spill_o_direct;
    out_stats->persistent_archive          = m->cfg.persistent_archive;
    out_stats->idx_ram_cap_blks_per_layer  = m->cfg.idx_ram_cap_blks_per_layer;
    pthread_mutex_unlock(&m->mu);
}

void q4_fa_set_aead_hooks(q4_flashadapter_kv_t *fa, const q4_fa_aead_hooks_t *hooks_opt) {
    if (!fa) return;
    q4_fa_aead_hooks_t old_hooks;
    bool had_old = false;
    memset(&old_hooks, 0, sizeof(old_hooks));

    q4_fa_aead_hooks_t new_hooks;
    bool has_new = (hooks_opt != NULL && hooks_opt->is_active != NULL &&
                    hooks_opt->seal_buf != NULL && hooks_opt->open_buf != NULL);
    memset(&new_hooks, 0, sizeof(new_hooks));
    if (has_new) {
        new_hooks = *hooks_opt;
        if (new_hooks.retain && new_hooks.ctx) new_hooks.retain(new_hooks.ctx);
    }

    pthread_mutex_lock(&fa->mu);
    had_old          = fa->has_aead_hooks;
    old_hooks        = fa->aead_hooks;
    fa->has_aead_hooks = has_new;
    fa->aead_hooks     = new_hooks;
    pthread_mutex_unlock(&fa->mu);

    if (had_old && old_hooks.release && old_hooks.ctx) {
        old_hooks.release(old_hooks.ctx);
    }
}

int q4_fa_set_hkv_policy(q4_flashadapter_kv_t *fa,
                         uint32_t refresh_interval,
                         bool stagger,
                         float drift_cos_tau,
                         bool allow_ri16) {
    if (!fa) return Q4_FA_ERR_INVALID_ARG;
    uint32_t san_r = Q4_FA_HKV_REFRESH_MIN;
    float    san_t = Q4_FA_HKV_DRIFT_TAU_DEFAULT;
    int rc = q4_fa_hkv_sanitize_refresh_policy_ex(refresh_interval, drift_cos_tau,
                                                  true, allow_ri16, &san_r, &san_t);
    if (rc != Q4_FA_OK) return rc;

    pthread_mutex_lock(&fa->mu);
    fa->cfg.hkv_refresh_interval = san_r;
    fa->cfg.hkv_stagger          = stagger;
    fa->cfg.hkv_drift_cos_tau    = san_t;
    fa->cfg.hkv_allow_ri16       = allow_ri16;
    if (fa->layers) {
        for (uint32_t l = 0u; l < fa->cfg.n_qsa_layers; ++l) {
            fa->layers[l].hkv_working_set_valid   = false;
            fa->layers[l].hkv_stagger_seeded      = false;
            fa->layers[l].hkv_steps_since_refresh = 0u;
        }
    }
    pthread_mutex_unlock(&fa->mu);
    return Q4_FA_OK;
}

void q4_fa_get_hkv_policy(const q4_flashadapter_kv_t *fa,
                          uint32_t *out_refresh_interval,
                          bool *out_stagger,
                          float *out_drift_cos_tau,
                          bool *out_allow_ri16) {
    if (!fa) {
        if (out_refresh_interval) *out_refresh_interval = Q4_FA_HKV_REFRESH_MIN;
        if (out_stagger)          *out_stagger          = false;
        if (out_drift_cos_tau)    *out_drift_cos_tau    = Q4_FA_HKV_DRIFT_TAU_DEFAULT;
        if (out_allow_ri16)       *out_allow_ri16       = false;
        return;
    }
    q4_flashadapter_kv_t *m = (q4_flashadapter_kv_t *)fa;
    pthread_mutex_lock(&m->mu);
    if (out_refresh_interval) *out_refresh_interval = m->cfg.hkv_refresh_interval;
    if (out_stagger)          *out_stagger          = m->cfg.hkv_stagger;
    if (out_drift_cos_tau)    *out_drift_cos_tau    = m->cfg.hkv_drift_cos_tau;
    if (out_allow_ri16)       *out_allow_ri16       = m->cfg.hkv_allow_ri16;
    pthread_mutex_unlock(&m->mu);
}

/* =========================================================================
 * 13. HKV v0.2.0 O(1) Prefill Scoring Chunking (q_chunk = 128)
 * ========================================================================= */

int q4_fa_select_topk_pages_prefill_chunked(q4_flashadapter_kv_t *fa,
                                            uint32_t qsa_slot,
                                            const float *q_ix_sx512,
                                            uint32_t n_queries,
                                            uint32_t q_chunk,
                                            uint32_t topk_pages,
                                            bool select_m1_p4,
                                            uint32_t *out_page_ids_sxstride,
                                            uint32_t out_stride_pages,
                                            uint32_t *out_n_pages_s,
                                            uint64_t *out_peak_scratch_bytes_opt) {
    if (out_peak_scratch_bytes_opt) *out_peak_scratch_bytes_opt = 0ULL;
    if (!fa || qsa_slot >= fa->cfg.n_qsa_layers || topk_pages == 0u ||
        topk_pages > Q4_FA_MAX_PREFETCH_PAGES || out_stride_pages < topk_pages) {
        return Q4_FA_ERR_INVALID_ARG;
    }
    if (n_queries == 0u) return Q4_FA_OK;
    if (!q_ix_sx512 || !out_page_ids_sxstride || !out_n_pages_s) {
        return Q4_FA_ERR_INVALID_ARG;
    }
    if (q_chunk == 0u || q_chunk > Q4_FA_QSA_Q_CHUNK_DEFAULT) {
        q_chunk = Q4_FA_QSA_Q_CHUNK_DEFAULT;
    }
    for (uint32_t q = 0u; q < n_queries; ++q) {
        if (fa_buf_has_nonfinite(q_ix_sx512 + (size_t)q * (size_t)Q4_FA_IDX_Q_FLOATS,
                                 Q4_FA_IDX_Q_FLOATS)) {
            return Q4_FA_ERR_NONFINITE;
        }
    }

    pthread_mutex_lock(&fa->mu);
    fa_layer_state_t *ls = &fa->layers[qsa_slot];
    const uint32_t n_kv = ls->seq_len;
    if (n_kv == 0u) {
        for (uint32_t q = 0u; q < n_queries; ++q) out_n_pages_s[q] = 0u;
        pthread_mutex_unlock(&fa->mu);
        return Q4_FA_OK;
    }

    const uint32_t n_pages   = ((n_kv - 1u) / Q4_FA_TOKENS_PER_PAGE) + 1u;
    const uint32_t n_r4      = n_kv >> 2u;
    const uint32_t k_cap     = (topk_pages < n_pages) ? topk_pages : n_pages;
    const uint32_t eff_chunk = (n_queries < q_chunk) ? n_queries : q_chunk;
    const uint32_t tail_page = (n_kv - 1u) / Q4_FA_TOKENS_PER_PAGE;
    const bool     has_tail  = ((n_kv % Q4_FA_TOKENS_PER_PAGE) != 0u);

    /* Strictly O(1) transient scratch independent of n_queries and n_r4 (128K-1M safe!) */
    size_t heaps_bytes = 0u, tile_bytes = 0u, hsz_bytes = 0u;
    if (!fa_mul_size((size_t)eff_chunk, (size_t)k_cap * sizeof(fa_pscore_t), &heaps_bytes) ||
        !fa_mul_size((size_t)eff_chunk, (size_t)Q4_FA_SCORE_BLK_TILE * sizeof(float), &tile_bytes) ||
        !fa_mul_size((size_t)eff_chunk, sizeof(uint32_t), &hsz_bytes)) {
        pthread_mutex_unlock(&fa->mu);
        return Q4_FA_ERR_OVERFLOW;
    }
    fa_pscore_t *heaps   = (fa_pscore_t *)calloc(1u, heaps_bytes);
    float       *tile_sc = (float *)calloc(1u, tile_bytes);
    uint32_t    *hsz     = (uint32_t *)calloc(1u, hsz_bytes);
    if (!heaps || !tile_sc || !hsz) {
        free(heaps);
        free(tile_sc);
        free(hsz);
        pthread_mutex_unlock(&fa->mu);
        return Q4_FA_ERR_OOM;
    }
    if (out_peak_scratch_bytes_opt) {
        *out_peak_scratch_bytes_opt = (uint64_t)heaps_bytes + (uint64_t)tile_bytes + (uint64_t)hsz_bytes;
    }

    int rc = Q4_FA_OK;
    const uint32_t bpp = Q4_FA_IDX_SPILL_FP16_PER_PAGE;

    for (uint32_t q0 = 0u; rc == Q4_FA_OK && q0 < n_queries; q0 += eff_chunk) {
        const uint32_t qc = ((n_queries - q0) < eff_chunk) ? (n_queries - q0) : eff_chunk;
        memset(hsz, 0, (size_t)qc * sizeof(uint32_t));

        /* Stream page-aligned 256-block (128-page) tiles so (2p, 2p+1) always share one tile! */
        for (uint32_t b0 = 0u; rc == Q4_FA_OK && b0 < n_r4; b0 += Q4_FA_SCORE_BLK_TILE) {
            const uint32_t b1 = (b0 + Q4_FA_SCORE_BLK_TILE < n_r4)
                              ? (b0 + Q4_FA_SCORE_BLK_TILE) : n_r4;
            const uint32_t nb = b1 - b0;
            memset(tile_sc, 0, (size_t)qc * (size_t)Q4_FA_SCORE_BLK_TILE * sizeof(float));

            /* 1. Hot RAM slice within [b0..b1) */
            if (b0 < ls->idx_ram_cap) {
                const uint32_t hot_end = (b1 < ls->idx_ram_cap) ? b1 : ls->idx_ram_cap;
                const uint32_t n_hot   = hot_end - b0;
                for (uint32_t qi = 0u; rc == Q4_FA_OK && qi < qc; ++qi) {
                    const float *qv = q_ix_sx512 + (size_t)(q0 + qi) * (size_t)Q4_FA_IDX_Q_FLOATS;
                    float *dst_sc   = tile_sc + (size_t)qi * (size_t)Q4_FA_SCORE_BLK_TILE;
                    if (fa->cfg.idx_mode == Q4_FA_IDX_MODE_XNOR1B && ls->idx_xnor128) {
                        rc = q4_fa_score_xnor128_idx_4h(qv, ls->idx_xnor128 + b0, n_hot, dst_sc);
                    } else if (ls->idx_tq4b) {
                        rc = q4_fa_score_tq4b_idx_4h(qv, ls->idx_tq4b + b0, n_hot, dst_sc);
                    }
                }
            }

            /* 2. Cold exact-FP16 O_DIRECT spilled slice within [b0..b1):
             * Each 4 KiB spill page is read ONCE and scored across all qc <= 128 queries! */
            if (rc == Q4_FA_OK && b1 > ls->idx_ram_cap &&
                fa->cfg.enable_idx_spill && ls->idx_spill_page_off && fa->idx_sync_io_buf) {
                const uint32_t c_start = (b0 > ls->idx_ram_cap) ? b0 : ls->idx_ram_cap;
                uint32_t cur_blk = c_start;
                while (rc == Q4_FA_OK && cur_blk < b1) {
                    const uint32_t cold_off = cur_blk - ls->idx_ram_cap;
                    const uint32_t cpg      = cold_off / bpp;
                    const uint32_t in_pg    = cold_off % bpp;
                    uint32_t take           = bpp - in_pg;
                    if (cur_blk + take > b1) take = b1 - cur_blk;

                    const uint8_t *pg_payload = NULL;
                    uint32_t pg_n_blks = 0u;
                    if (ls->idx_spill_open_pg && ls->idx_spill_open_id == cpg && ls->idx_spill_open_n > 0u) {
                        pg_payload = ls->idx_spill_open_pg->payload;
                        pg_n_blks  = ls->idx_spill_open_n;
                    } else if (cpg < ls->idx_spill_pages_cap &&
                               ls->idx_spill_page_off[cpg] != UINT64_MAX &&
                               fa->idx_spill_fd >= 0) {
                        int rrc = fa_pread_idx_page4k(fa->idx_spill_fd, fa->idx_spill_o_direct,
                                                      ls->idx_spill_page_off[cpg], fa->idx_sync_io_buf);
                        if (rrc == Q4_FA_OK) {
                            rrc = q4_fa_validate_idx_page4k(fa->idx_sync_io_buf, (uint16_t)qsa_slot,
                                                            cpg, Q4_FA_IDX_SPILL_FMT_FP16);
                        }
                        if (rrc != Q4_FA_OK) {
                            if (rrc == Q4_FA_ERR_TORN_PAGE) fa->stats.torn_read_rejects++;
                            else fa->stats.io_errors++;
                            rc = rrc;
                            break;
                        }
                        fa->stats.idx_bytes_read += Q4_FA_PAGE_BYTES;
                        pg_payload = fa->idx_sync_io_buf->payload;
                        pg_n_blks  = fa->idx_sync_io_buf->hdr.n_blocks;
                    }

                    if (pg_payload && in_pg < pg_n_blks) {
                        uint32_t avail = pg_n_blks - in_pg;
                        if (avail > take) avail = take;
                        uint16_t tmp_bk[Q4_FA_IDX_SPILL_FP16_PER_PAGE * Q4_FA_IDX_DIM];
                        memcpy(tmp_bk,
                               pg_payload + (size_t)in_pg * (size_t)Q4_FA_IDX_SPILL_FP16_BYTES,
                               (size_t)avail * (size_t)Q4_FA_IDX_SPILL_FP16_BYTES);
                        const bool use_xnor_scale = (fa->cfg.idx_mode == Q4_FA_IDX_MODE_XNOR1B);
                        for (uint32_t qi = 0u; rc == Q4_FA_OK && qi < qc; ++qi) {
                            const float *qv = q_ix_sx512 + (size_t)(q0 + qi) * (size_t)Q4_FA_IDX_Q_FLOATS;
                            float *dst_sc   = tile_sc + (size_t)qi * (size_t)Q4_FA_SCORE_BLK_TILE + (cur_blk - b0);
                            rc = use_xnor_scale
                               ? q4_fa_score_fp16_idx_4h_xnor_scale(qv, tmp_bk, avail, dst_sc)
                               : q4_fa_score_fp16_idx_4h(qv, tmp_bk, avail, dst_sc);
                        }
                    }
                    cur_blk += take;
                }
            }

            if (rc != Q4_FA_OK) break;

            /* 3. Fold R=4 pairs (2p, 2p+1) into 8-tok page scores & update per-query min-heaps */
            const uint32_t p_start = b0 >> 1u;
            const uint32_t p_cnt   = (nb + 1u) >> 1u;
            for (uint32_t qi = 0u; qi < qc; ++qi) {
                const float *q_sc = tile_sc + (size_t)qi * (size_t)Q4_FA_SCORE_BLK_TILE;
                fa_pscore_t *qh   = heaps + (size_t)qi * (size_t)k_cap;
                for (uint32_t dp = 0u; dp < p_cnt; ++dp) {
                    const uint32_t p  = p_start + dp;
                    if (p >= n_pages) break;
                    const uint32_t bi = dp * 2u;
                    float s0 = q_sc[bi];
                    float s1 = (bi + 1u < nb) ? q_sc[bi + 1u] : -FLT_MAX;
                    float psc = (s0 >= s1) ? s0 : s1;
                    if (has_tail && p == tail_page) psc += 1.0e9f;
                    fa_pscore_t cand = { psc, p };
                    fa_heap_push_or_replace(qh, &hsz[qi], k_cap, cand);
                }
            }
        }

        if (rc != Q4_FA_OK) break;

        /* Ensure an unfinished tail page past n_r4 (0..3 tokens) is always included */
        if (has_tail && (tail_page * 2u) >= n_r4) {
            for (uint32_t qi = 0u; qi < qc; ++qi) {
                fa_pscore_t *qh = heaps + (size_t)qi * (size_t)k_cap;
                fa_pscore_t cand = { 1.0e9f, tail_page };
                fa_heap_push_or_replace(qh, &hsz[qi], k_cap, cand);
            }
        }

        /* Emit deterministic top-k (optionally with budget-neutral SELECT_M1P4) per query */
        for (uint32_t qi = 0u; qi < qc; ++qi) {
            fa_pscore_t *qh = heaps + (size_t)qi * (size_t)k_cap;
            uint32_t hn = hsz[qi];
            if (hn > k_cap) hn = k_cap;
            if (hn > Q4_FA_MAX_PREFETCH_PAGES) hn = Q4_FA_MAX_PREFETCH_PAGES;
            if (hn > 1u) qsort(qh, hn, sizeof(fa_pscore_t), fa_cmp_pscore_desc);
            uint32_t *dst_row = out_page_ids_sxstride + (size_t)(q0 + qi) * (size_t)out_stride_pages;
            if (select_m1_p4) {
                uint32_t seeds[Q4_FA_MAX_PREFETCH_PAGES];
                for (uint32_t i = 0u; i < hn; ++i) seeds[i] = qh[i].page_id;
                uint32_t n_sel = 0u;
                rc = q4_fa_expand_span_m1_p4(seeds, hn, n_pages, k_cap, dst_row, &n_sel);
                if (rc != Q4_FA_OK) break;
                out_n_pages_s[q0 + qi] = n_sel;
            } else {
                for (uint32_t i = 0u; i < hn; ++i) dst_row[i] = qh[i].page_id;
                out_n_pages_s[q0 + qi] = hn;
            }
        }
    }

    free(heaps);
    free(tile_sc);
    free(hsz);
    pthread_mutex_unlock(&fa->mu);
    return rc;
}

/* =========================================================================
 * 14. HKV v0.2.0 Instant Persistent UFS Cold-Session Archive Manifest
 *     (0 Full KV Re-Copy — fsync + CRC32 + O_NOFOLLOW Size-Verified Attach!)
 * ========================================================================= */

typedef struct fa_archive_hdr_s {
    uint32_t magic;                  /* @0   Q4_FA_ARCHIVE_MAGIC ("FAAR") */
    uint32_t version;                /* @4   Q4_FA_ARCHIVE_VERSION (1) */
    uint32_t n_qsa_layers;           /* @8   */
    uint32_t max_ctx_toks;           /* @12  */
    uint32_t idx_mode;               /* @16  */
    uint32_t idx_ram_cap_blks;       /* @20  */
    uint32_t sidecar_cap;            /* @24  */
    uint32_t res_group_pages;        /* @28  */
    uint32_t flags;                  /* @32  bit0=enable_idx_spill, bit1=enable_residual_mean */
    uint32_t kv_path_len;            /* @36  */
    uint32_t idx_path_len;           /* @40  */
    uint32_t payload_crc32;          /* @44  */
    uint64_t next_disk_off;          /* @48  */
    uint64_t idx_next_disk_off;      /* @56  */
    uint64_t next_write_seq;         /* @64  */
    uint64_t idx_next_write_seq;     /* @72  */
    uint64_t payload_bytes;          /* @80  */
    uint32_t header_crc32;           /* @88  CRC32 over bytes [0..87] */
    uint32_t reserved[9];            /* @92..127 */
} fa_archive_hdr_t;
_Static_assert(sizeof(fa_archive_hdr_t) == 128u, "fa_archive_hdr_t must be 128 bytes");

typedef struct fa_archive_layer_hdr_s {
    uint32_t seq_len;
    uint32_t open_page_id;
    uint16_t open_valid_toks;
    uint16_t idx_tail_cnt;
    uint32_t n_pages_active;
    uint32_t n_idx_cold_pages;
    uint32_t n_hot_idx_blks;
    uint32_t n_res_groups_active;
} fa_archive_layer_hdr_t;
_Static_assert(sizeof(fa_archive_layer_hdr_t) == 28u, "fa_archive_layer_hdr_t must be 28 bytes");

static bool fa_path_has_dotdot(const char *path) {
    if (!path || !path[0]) return true;
    const char *p = path;
    while (*p) {
        while (*p == '/' || *p == '\\') p++;
        if (!*p) break;
        const char *seg = p;
        while (*p && *p != '/' && *p != '\\') p++;
        const size_t len = (size_t)(p - seg);
        if (len == 2u && seg[0] == '.' && seg[1] == '.') return true;
    }
    return false;
}

static bool fa_resolve_archive_root_dir(const q4_flashadapter_kv_t *fa,
                                        bool is_idx,
                                        char *out_dir,
                                        size_t out_cap) {
    if (!fa || !out_dir || out_cap < 2u) return false;
    const char *src_dir = NULL;
    char derived[512];
    derived[0] = '\0';
    if (fa->spill_dir[0]) {
        src_dir = fa->spill_dir;
    } else {
        const char *ref_path = (is_idx && fa->cfg.idx_spill_path && fa->cfg.idx_spill_path[0])
                             ? fa->cfg.idx_spill_path
                             : ((fa->cfg.spill_path && fa->cfg.spill_path[0])
                                ? fa->cfg.spill_path : NULL);
        if (ref_path) {
            const char *slash = strrchr(ref_path, '/');
            if (!slash) {
                src_dir = ".";
            } else if (slash == ref_path) {
                src_dir = "/";
            } else {
                size_t dlen = (size_t)(slash - ref_path);
                if (dlen >= sizeof(derived)) return false;
                memcpy(derived, ref_path, dlen);
                derived[dlen] = '\0';
                src_dir = derived;
            }
        } else {
            src_dir = fa_resolve_temp_dir();
        }
    }
    if (!src_dir || !src_dir[0]) return false;
    char resolved[PATH_MAX];
    if (!realpath(src_dir, resolved)) return false;
    size_t rlen = strlen(resolved);
    if (rlen == 0u || rlen >= out_cap) return false;
    memcpy(out_dir, resolved, rlen + 1u);
    return true;
}

static bool fa_dir_within_root(const char *dir_real, const char *root_real) {
    if (!dir_real || !root_real || !dir_real[0] || !root_real[0]) return false;
    size_t rlen = strlen(root_real);
    if (rlen == 1u && root_real[0] == '/') return false; /* Never treat filesystem root '/' as confinement dir */
    if (strncmp(dir_real, root_real, rlen) != 0) return false;
    return (dir_real[rlen] == '\0' || dir_real[rlen] == '/');
}

static int fa_open_existing_archive_fd(const q4_flashadapter_kv_t *fa,
                                       bool is_idx,
                                       const char *path,
                                       bool want_o_direct,
                                       uint64_t min_bytes,
                                       int *out_fd,
                                       bool *out_o_direct) {
    if (!fa || !path || !path[0] || !out_fd || !out_o_direct) return Q4_FA_ERR_INVALID_ARG;
    if (fa_path_has_dotdot(path) || strchr(path, '\\') != NULL) return Q4_FA_ERR_TORN_PAGE;

    char root_real[PATH_MAX];
    if (!fa_resolve_archive_root_dir(fa, is_idx, root_real, sizeof(root_real))) {
        return Q4_FA_ERR_TORN_PAGE;
    }

    char open_dir_real[PATH_MAX];
    const char *base_name = NULL;
    const char *last_slash = strrchr(path, '/');
    if (!last_slash) {
        /* Single basename: open strictly inside root_real via openat(). */
        base_name = path;
        snprintf(open_dir_real, sizeof(open_dir_real), "%s", root_real);
    } else {
        base_name = last_slash + 1;
        size_t plen = (size_t)(last_slash - path);
        char parent_raw[PATH_MAX];
        if (plen == 0u || plen >= sizeof(parent_raw)) return Q4_FA_ERR_TORN_PAGE;
        memcpy(parent_raw, path, plen);
        parent_raw[plen] = '\0';
        if (!realpath(parent_raw, open_dir_real)) return Q4_FA_ERR_TORN_PAGE;
        if (!fa_dir_within_root(open_dir_real, root_real)) return Q4_FA_ERR_TORN_PAGE;
    }

    if (!base_name || !base_name[0] ||
        strcmp(base_name, ".") == 0 || strcmp(base_name, "..") == 0 ||
        strchr(base_name, '/') != NULL) {
        return Q4_FA_ERR_TORN_PAGE;
    }

    int dir_fd = open(open_dir_real, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dir_fd < 0) return Q4_FA_ERR_IO;
    struct stat dst;
    if (fstat(dir_fd, &dst) != 0 || !S_ISDIR(dst.st_mode)) {
        close(dir_fd);
        return Q4_FA_ERR_TORN_PAGE;
    }

    int fd = -1;
    bool od = false;
#if O_DIRECT != 0
    if (want_o_direct) {
        fd = openat(dir_fd, base_name, O_RDWR | O_DIRECT | O_NOFOLLOW | O_CLOEXEC);
        if (fd >= 0) od = true;
    }
#else
    (void)want_o_direct;
#endif
    if (fd < 0) {
        fd = openat(dir_fd, base_name, O_RDWR | O_NOFOLLOW | O_CLOEXEC);
        if (fd < 0) {
            int saved_err = errno;
            close(dir_fd);
            return (saved_err == ELOOP) ? Q4_FA_ERR_TORN_PAGE : Q4_FA_ERR_IO;
        }
        od = false;
    }
    close(dir_fd);

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        (uint64_t)st.st_size < min_bytes) {
        close(fd);
        return Q4_FA_ERR_TORN_PAGE;
    }
    *out_fd       = fd;
    *out_o_direct = od;
    return Q4_FA_OK;
}

int q4_fa_export_archive_manifest(q4_flashadapter_kv_t *fa,
                                  uint8_t **out_blob,
                                  size_t *out_bytes) {
    if (out_blob)  *out_blob  = NULL;
    if (out_bytes) *out_bytes = 0u;
    if (!fa || !out_blob || !out_bytes) return Q4_FA_ERR_INVALID_ARG;

    q4_fa_drain_prefetch(fa);
    pthread_mutex_lock(&fa->mu);
    if (fa->write_fault_latched) {
        /* HKV #62: Fail closed on archive export after any latched spill write failure! */
        pthread_mutex_unlock(&fa->mu);
        return (fa->last_async_write_err != 0) ? fa->last_async_write_err : Q4_FA_ERR_IO;
    }
    if (!fa->cfg.persistent_archive || fa->unlinked_on_open || fa->idx_unlinked_on_open) {
        pthread_mutex_unlock(&fa->mu);
        return Q4_FA_ERR_INVALID_ARG;
    }

    /* Flush any buffered in-RAM KV pages & open cold exact-FP16 indexer pages to UFS (0 re-copy!) */
    int rc = Q4_FA_OK;
    for (uint32_t l = 0u; rc == Q4_FA_OK && l < fa->cfg.n_qsa_layers; ++l) {
        if (fa->layers[l].inram_pages != NULL) {
            rc = fa_promote_inram_to_spill_locked(fa, l);
        }
        if (rc == Q4_FA_OK && fa->cfg.enable_idx_spill) {
            rc = fa_idx_flush_open_page_locked(fa, l);
        }
    }
    if (rc != Q4_FA_OK) {
        pthread_mutex_unlock(&fa->mu);
        return rc;
    }
    if (fa->spill_fd >= 0 && fsync(fa->spill_fd) != 0) {
        pthread_mutex_unlock(&fa->mu);
        return Q4_FA_ERR_IO;
    }
    if (fa->idx_spill_fd >= 0 && fsync(fa->idx_spill_fd) != 0) {
        pthread_mutex_unlock(&fa->mu);
        return Q4_FA_ERR_IO;
    }

    const size_t kv_plen  = fa->spill_path[0] ? strlen(fa->spill_path) : 0u;
    const size_t idx_plen = fa->idx_spill_path[0] ? strlen(fa->idx_spill_path) : 0u;
    if (kv_plen >= Q4_FA_ARCHIVE_PATH_MAX || idx_plen >= Q4_FA_ARCHIVE_PATH_MAX) {
        pthread_mutex_unlock(&fa->mu);
        return Q4_FA_ERR_INVALID_ARG;
    }
    const size_t hot_blk_sz = (fa->cfg.idx_mode == Q4_FA_IDX_MODE_XNOR1B)
                            ? sizeof(q4_fa_xnor128_blk_t) : sizeof(q4_tq_idx_tq4b_blk_t);

    /* Compute exact manifest payload size with overflow-checked arithmetic (0 KV page bytes copied!) */
    size_t payload_sz = 0u;
    if (!fa_add_size(kv_plen, idx_plen, &payload_sz)) {
        pthread_mutex_unlock(&fa->mu);
        return Q4_FA_ERR_OVERFLOW;
    }
    for (uint32_t l = 0u; l < fa->cfg.n_qsa_layers; ++l) {
        const fa_layer_state_t *ls = &fa->layers[l];
        const uint32_t n_pg = (ls->seq_len > 0u)
                            ? (((ls->seq_len - 1u) / Q4_FA_TOKENS_PER_PAGE) + 1u) : 0u;
        const uint32_t n_r4 = ls->seq_len >> 2u;
        const uint32_t n_hot = (n_r4 < ls->idx_ram_cap) ? n_r4 : ls->idx_ram_cap;
        const uint32_t n_cpg = (fa->cfg.enable_idx_spill && ls->idx_spill_page_off && n_r4 > ls->idx_ram_cap)
                             ? (((n_r4 - ls->idx_ram_cap) + Q4_FA_IDX_SPILL_FP16_PER_PAGE - 1u)
                                / Q4_FA_IDX_SPILL_FP16_PER_PAGE)
                             : 0u;
        const uint32_t n_rg  = (fa->cfg.enable_residual_mean && ls->res_moments && n_pg > 0u && ls->res_group_pages > 0u)
                             ? (((n_pg - 1u) / ls->res_group_pages) + 1u) : 0u;
        const size_t bm_b    = (n_rg > 0u) ? (((size_t)n_pg + 7u) >> 3u) : 0u;
        size_t pg_b = 0u, cpg_b = 0u, hot_b = 0u, side_b = 0u, open_b = 0u, rg_b = 0u;
        const size_t tail_b  = (ls->idx_tail_cnt > 0u) ? (Q4_FA_IDX_DIM * sizeof(float)) : 0u;
        const size_t side_stride = sizeof(uint32_t) + 2u * 512u * sizeof(uint16_t);
        const size_t open_stride = 2u * (size_t)(Q4_FA_KV_HEADS * Q4_FA_HEAD_DIM) * sizeof(float);
        const uint16_t open_toks = (ls->open_page_id != Q4_FA_INVALID_U32) ? ls->open_valid_toks : 0u;
        if (!fa_mul_size((size_t)n_pg, sizeof(uint64_t), &pg_b) ||
            !fa_mul_size((size_t)n_cpg, sizeof(uint64_t), &cpg_b) ||
            !fa_mul_size((size_t)n_hot, hot_blk_sz, &hot_b) ||
            !fa_mul_size((size_t)ls->sidecar_cap, side_stride, &side_b) ||
            !fa_mul_size((size_t)open_toks, open_stride, &open_b) ||
            !fa_mul_size((size_t)n_rg, sizeof(q4_fa_res_moment_t), &rg_b) ||
            !fa_add_size(payload_sz, sizeof(fa_archive_layer_hdr_t), &payload_sz) ||
            !fa_add_size(payload_sz, pg_b, &payload_sz) ||
            !fa_add_size(payload_sz, cpg_b, &payload_sz) ||
            !fa_add_size(payload_sz, hot_b, &payload_sz) ||
            !fa_add_size(payload_sz, side_b, &payload_sz) ||
            !fa_add_size(payload_sz, open_b, &payload_sz) ||
            !fa_add_size(payload_sz, tail_b, &payload_sz) ||
            !fa_add_size(payload_sz, rg_b, &payload_sz) ||
            !fa_add_size(payload_sz, bm_b, &payload_sz)) {
            pthread_mutex_unlock(&fa->mu);
            return Q4_FA_ERR_OVERFLOW;
        }
    }

    size_t total_sz = 0u;
    if (!fa_add_size(sizeof(fa_archive_hdr_t), payload_sz, &total_sz)) {
        pthread_mutex_unlock(&fa->mu);
        return Q4_FA_ERR_OVERFLOW;
    }
    uint8_t *buf = (uint8_t *)malloc(total_sz);
    if (!buf) {
        pthread_mutex_unlock(&fa->mu);
        return Q4_FA_ERR_OOM;
    }

    uint8_t *p = buf + sizeof(fa_archive_hdr_t);
    if (kv_plen > 0u)  { memcpy(p, fa->spill_path, kv_plen); p += kv_plen; }
    if (idx_plen > 0u) { memcpy(p, fa->idx_spill_path, idx_plen); p += idx_plen; }

    for (uint32_t l = 0u; l < fa->cfg.n_qsa_layers; ++l) {
        const fa_layer_state_t *ls = &fa->layers[l];
        const uint32_t n_pg  = (ls->seq_len > 0u)
                             ? (((ls->seq_len - 1u) / Q4_FA_TOKENS_PER_PAGE) + 1u) : 0u;
        const uint32_t n_r4  = ls->seq_len >> 2u;
        const uint32_t n_hot = (n_r4 < ls->idx_ram_cap) ? n_r4 : ls->idx_ram_cap;
        const uint32_t n_cpg = (fa->cfg.enable_idx_spill && ls->idx_spill_page_off && n_r4 > ls->idx_ram_cap)
                             ? (((n_r4 - ls->idx_ram_cap) + Q4_FA_IDX_SPILL_FP16_PER_PAGE - 1u)
                                / Q4_FA_IDX_SPILL_FP16_PER_PAGE)
                             : 0u;
        const uint32_t n_rg  = (fa->cfg.enable_residual_mean && ls->res_moments && n_pg > 0u && ls->res_group_pages > 0u)
                             ? (((n_pg - 1u) / ls->res_group_pages) + 1u) : 0u;

        fa_archive_layer_hdr_t lh;
        memset(&lh, 0, sizeof(lh));
        lh.seq_len             = ls->seq_len;
        lh.open_page_id        = (ls->open_page_id != Q4_FA_INVALID_U32 && ls->open_valid_toks > 0u)
                               ? ls->open_page_id : Q4_FA_INVALID_U32;
        lh.open_valid_toks     = (lh.open_page_id != Q4_FA_INVALID_U32) ? ls->open_valid_toks : 0u;
        lh.idx_tail_cnt        = (uint16_t)ls->idx_tail_cnt;
        lh.n_pages_active      = n_pg;
        lh.n_idx_cold_pages    = n_cpg;
        lh.n_hot_idx_blks      = n_hot;
        lh.n_res_groups_active = n_rg;
        memcpy(p, &lh, sizeof(lh)); p += sizeof(lh);

        if (n_pg > 0u) {
            memcpy(p, ls->page_disk_off, (size_t)n_pg * sizeof(uint64_t));
            p += (size_t)n_pg * sizeof(uint64_t);
        }
        if (n_cpg > 0u) {
            memcpy(p, ls->idx_spill_page_off, (size_t)n_cpg * sizeof(uint64_t));
            p += (size_t)n_cpg * sizeof(uint64_t);
        }
        if (n_hot > 0u) {
            const void *src_idx = (fa->cfg.idx_mode == Q4_FA_IDX_MODE_XNOR1B)
                                ? (const void *)ls->idx_xnor128 : (const void *)ls->idx_tq4b;
            memcpy(p, src_idx, (size_t)n_hot * hot_blk_sz);
            p += (size_t)n_hot * hot_blk_sz;
        }
        if (ls->sidecar_cap > 0u) {
            memcpy(p, ls->sidecar_pos, (size_t)ls->sidecar_cap * sizeof(uint32_t));
            p += (size_t)ls->sidecar_cap * sizeof(uint32_t);
            memcpy(p, ls->sidecar_k_f16, (size_t)ls->sidecar_cap * 512u * sizeof(uint16_t));
            p += (size_t)ls->sidecar_cap * 512u * sizeof(uint16_t);
            memcpy(p, ls->sidecar_v_f16, (size_t)ls->sidecar_cap * 512u * sizeof(uint16_t));
            p += (size_t)ls->sidecar_cap * 512u * sizeof(uint16_t);
        }
        if (lh.open_valid_toks > 0u) {
            const size_t kb = (size_t)lh.open_valid_toks * (size_t)(Q4_FA_KV_HEADS * Q4_FA_HEAD_DIM) * sizeof(float);
            memcpy(p, ls->open_k, kb); p += kb;
            memcpy(p, ls->open_v, kb); p += kb;
        }
        if (lh.idx_tail_cnt > 0u) {
            memcpy(p, ls->idx_tail_acc, Q4_FA_IDX_DIM * sizeof(float));
            p += Q4_FA_IDX_DIM * sizeof(float);
        }
        if (n_rg > 0u) {
            memcpy(p, ls->res_moments, (size_t)n_rg * sizeof(q4_fa_res_moment_t));
            p += (size_t)n_rg * sizeof(q4_fa_res_moment_t);
            const size_t bm_b = ((size_t)n_pg + 7u) >> 3u;
            memcpy(p, ls->res_page_in_moments, bm_b);
            p += bm_b;
        }
    }

    fa_archive_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic              = Q4_FA_ARCHIVE_MAGIC;
    hdr.version            = Q4_FA_ARCHIVE_VERSION;
    hdr.n_qsa_layers       = fa->cfg.n_qsa_layers;
    hdr.max_ctx_toks       = fa->cfg.max_ctx_toks;
    hdr.idx_mode           = (uint32_t)fa->cfg.idx_mode;
    hdr.idx_ram_cap_blks   = fa->cfg.idx_ram_cap_blks_per_layer;
    hdr.sidecar_cap        = fa->cfg.sink_tokens + fa->cfg.recent_tokens;
    hdr.res_group_pages    = fa->cfg.enable_residual_mean ? fa->layers[0].res_group_pages : 0u;
    hdr.flags              = (fa->cfg.enable_idx_spill ? 1u : 0u) |
                             (fa->cfg.enable_residual_mean ? 2u : 0u);
    hdr.kv_path_len        = (uint32_t)kv_plen;
    hdr.idx_path_len       = (uint32_t)idx_plen;
    hdr.next_disk_off      = fa->next_disk_off;
    hdr.idx_next_disk_off  = fa->idx_next_disk_off;
    hdr.next_write_seq     = fa->next_write_seq;
    hdr.idx_next_write_seq = fa->idx_next_write_seq;
    hdr.payload_bytes      = (uint64_t)payload_sz;
    hdr.payload_crc32      = q4_fa_crc32(buf + sizeof(fa_archive_hdr_t), payload_sz);
    hdr.header_crc32       = q4_fa_crc32(&hdr, offsetof(fa_archive_hdr_t, header_crc32));
    memcpy(buf, &hdr, sizeof(hdr));

    fa->archive_exported = true;
    pthread_mutex_unlock(&fa->mu);
    *out_blob  = buf;
    *out_bytes = total_sz;
    return Q4_FA_OK;
}

int q4_fa_attach_archive_manifest(q4_flashadapter_kv_t *fa,
                                  const uint8_t *blob,
                                  size_t blob_bytes) {
    if (!fa || !blob || blob_bytes < sizeof(fa_archive_hdr_t)) return Q4_FA_ERR_INVALID_ARG;

    fa_archive_hdr_t hdr;
    memcpy(&hdr, blob, sizeof(hdr));
    if (hdr.magic != Q4_FA_ARCHIVE_MAGIC || hdr.version != Q4_FA_ARCHIVE_VERSION) {
        return Q4_FA_ERR_TORN_PAGE;
    }
    const uint32_t hcrc = q4_fa_crc32(&hdr, offsetof(fa_archive_hdr_t, header_crc32));
    if (hcrc != hdr.header_crc32) return Q4_FA_ERR_TORN_PAGE;
    if (hdr.payload_bytes != (uint64_t)(blob_bytes - sizeof(fa_archive_hdr_t))) {
        return Q4_FA_ERR_TORN_PAGE;
    }
    const uint32_t pcrc = q4_fa_crc32(blob + sizeof(fa_archive_hdr_t), (size_t)hdr.payload_bytes);
    if (pcrc != hdr.payload_crc32) return Q4_FA_ERR_TORN_PAGE;
    if (hdr.kv_path_len >= Q4_FA_ARCHIVE_PATH_MAX || hdr.idx_path_len >= Q4_FA_ARCHIVE_PATH_MAX) {
        return Q4_FA_ERR_TORN_PAGE;
    }
    if ((uint64_t)hdr.kv_path_len + (uint64_t)hdr.idx_path_len > hdr.payload_bytes) {
        return Q4_FA_ERR_TORN_PAGE;
    }
    if ((hdr.next_disk_off & ((uint64_t)Q4_FA_PAGE_BYTES - 1ULL)) != 0ULL ||
        (hdr.idx_next_disk_off & ((uint64_t)Q4_FA_PAGE_BYTES - 1ULL)) != 0ULL) {
        return Q4_FA_ERR_TORN_PAGE;
    }

    char kv_path[Q4_FA_ARCHIVE_PATH_MAX];
    char idx_path[Q4_FA_ARCHIVE_PATH_MAX];
    memset(kv_path, 0, sizeof(kv_path));
    memset(idx_path, 0, sizeof(idx_path));
    const uint8_t *p   = blob + sizeof(fa_archive_hdr_t);
    const uint8_t *end = blob + blob_bytes;
    if (hdr.kv_path_len > 0u)  {
        memcpy(kv_path,  p, hdr.kv_path_len);
        if (memchr(kv_path, '\0', hdr.kv_path_len) != NULL) return Q4_FA_ERR_TORN_PAGE;
        p += hdr.kv_path_len;
    }
    if (hdr.idx_path_len > 0u) {
        memcpy(idx_path, p, hdr.idx_path_len);
        if (memchr(idx_path, '\0', hdr.idx_path_len) != NULL) return Q4_FA_ERR_TORN_PAGE;
        p += hdr.idx_path_len;
    }

    /* Validate compatibility & open existing persistent UFS files BEFORE mutating fa (fail-closed!) */
    q4_fa_drain_prefetch(fa);
    pthread_mutex_lock(&fa->mu);
    const bool want_idx_spill = ((hdr.flags & 1u) != 0u);
    const bool want_res_mean  = ((hdr.flags & 2u) != 0u);
    if (hdr.n_qsa_layers != fa->cfg.n_qsa_layers ||
        hdr.max_ctx_toks > fa->cfg.max_ctx_toks ||
        hdr.idx_mode != (uint32_t)fa->cfg.idx_mode ||
        hdr.sidecar_cap != (fa->cfg.sink_tokens + fa->cfg.recent_tokens) ||
        want_idx_spill != fa->cfg.enable_idx_spill ||
        want_res_mean != fa->cfg.enable_residual_mean ||
        (want_idx_spill && hdr.idx_ram_cap_blks != fa->cfg.idx_ram_cap_blks_per_layer) ||
        (want_res_mean && hdr.res_group_pages != fa->layers[0].res_group_pages)) {
        pthread_mutex_unlock(&fa->mu);
        return Q4_FA_ERR_INVALID_ARG;
    }

    int  new_kv_fd = -1, new_idx_fd = -1;
    bool new_kv_od = false, new_idx_od = false;
    if (hdr.next_disk_off > 0ULL) {
        int orc = fa_open_existing_archive_fd(fa, false, kv_path, fa->cfg.use_o_direct,
                                              hdr.next_disk_off, &new_kv_fd, &new_kv_od);
        if (orc != Q4_FA_OK) {
            pthread_mutex_unlock(&fa->mu);
            return orc;
        }
    }
    if (hdr.idx_next_disk_off > 0ULL) {
        int orc = fa_open_existing_archive_fd(fa, true, idx_path, fa->cfg.use_o_direct,
                                              hdr.idx_next_disk_off, &new_idx_fd, &new_idx_od);
        if (orc != Q4_FA_OK) {
            if (new_kv_fd >= 0) close(new_kv_fd);
            pthread_mutex_unlock(&fa->mu);
            return orc;
        }
    }

    /* Dry-run validate ALL layer section bounds before mutating live state */
    const size_t hot_blk_sz = (fa->cfg.idx_mode == Q4_FA_IDX_MODE_XNOR1B)
                            ? sizeof(q4_fa_xnor128_blk_t) : sizeof(q4_tq_idx_tq4b_blk_t);
    const uint8_t *scan = p;
    for (uint32_t l = 0u; l < hdr.n_qsa_layers; ++l) {
        if ((size_t)(end - scan) < sizeof(fa_archive_layer_hdr_t)) {
            if (new_kv_fd >= 0) close(new_kv_fd);
            if (new_idx_fd >= 0) close(new_idx_fd);
            pthread_mutex_unlock(&fa->mu);
            return Q4_FA_ERR_TORN_PAGE;
        }
        fa_archive_layer_hdr_t lh;
        memcpy(&lh, scan, sizeof(lh));
        scan += sizeof(lh);
        const fa_layer_state_t *ls = &fa->layers[l];
        const uint32_t exp_n_pg  = (lh.seq_len > 0u)
                                 ? (((lh.seq_len - 1u) / Q4_FA_TOKENS_PER_PAGE) + 1u) : 0u;
        const uint32_t exp_n_r4  = lh.seq_len >> 2u;
        const uint32_t exp_n_hot = (exp_n_r4 < ls->idx_ram_cap) ? exp_n_r4 : ls->idx_ram_cap;
        const uint32_t exp_n_cpg = (fa->cfg.enable_idx_spill && ls->idx_spill_page_off &&
                                    exp_n_r4 > ls->idx_ram_cap)
                                 ? (((exp_n_r4 - ls->idx_ram_cap) + Q4_FA_IDX_SPILL_FP16_PER_PAGE - 1u)
                                    / Q4_FA_IDX_SPILL_FP16_PER_PAGE)
                                 : 0u;
        const uint32_t exp_n_rg  = (fa->cfg.enable_residual_mean && ls->res_moments &&
                                    exp_n_pg > 0u && ls->res_group_pages > 0u)
                                 ? (((exp_n_pg - 1u) / ls->res_group_pages) + 1u) : 0u;
        const bool open_ok = (lh.open_page_id == Q4_FA_INVALID_U32)
                           ? (lh.open_valid_toks == 0u)
                           : (lh.open_page_id < ls->pages_cap &&
                              lh.open_valid_toks > 0u &&
                              lh.open_valid_toks < Q4_FA_TOKENS_PER_PAGE);
        if (lh.seq_len > fa->cfg.max_ctx_toks ||
            lh.n_pages_active != exp_n_pg ||
            lh.n_pages_active > ls->pages_cap ||
            lh.n_idx_cold_pages != exp_n_cpg ||
            lh.n_idx_cold_pages > ls->idx_spill_pages_cap ||
            lh.n_hot_idx_blks != exp_n_hot ||
            lh.n_hot_idx_blks > ls->idx_ram_cap ||
            lh.n_res_groups_active != exp_n_rg ||
            lh.n_res_groups_active > ls->res_n_groups ||
            !open_ok ||
            lh.idx_tail_cnt >= Q4_FA_IDX_R_BLOCK) {
            if (new_kv_fd >= 0) close(new_kv_fd);
            if (new_idx_fd >= 0) close(new_idx_fd);
            pthread_mutex_unlock(&fa->mu);
            return Q4_FA_ERR_TORN_PAGE;
        }
        const size_t bm_b   = (lh.n_res_groups_active > 0u) ? (((size_t)lh.n_pages_active + 7u) >> 3u) : 0u;
        const size_t open_b = (lh.open_valid_toks > 0u)
                            ? ((size_t)lh.open_valid_toks * 2u * (size_t)(Q4_FA_KV_HEADS * Q4_FA_HEAD_DIM) * sizeof(float))
                            : 0u;
        const size_t tail_b = (lh.idx_tail_cnt > 0u) ? (Q4_FA_IDX_DIM * sizeof(float)) : 0u;
        const size_t side_b = (ls->sidecar_cap > 0u)
                            ? ((size_t)ls->sidecar_cap * (sizeof(uint32_t) + 2u * 512u * sizeof(uint16_t)))
                            : 0u;
        const size_t need = (size_t)lh.n_pages_active * sizeof(uint64_t)
                          + (size_t)lh.n_idx_cold_pages * sizeof(uint64_t)
                          + (size_t)lh.n_hot_idx_blks * hot_blk_sz
                          + side_b + open_b + tail_b
                          + (size_t)lh.n_res_groups_active * sizeof(q4_fa_res_moment_t) + bm_b;
        if ((size_t)(end - scan) < need) {
            if (new_kv_fd >= 0) close(new_kv_fd);
            if (new_idx_fd >= 0) close(new_idx_fd);
            pthread_mutex_unlock(&fa->mu);
            return Q4_FA_ERR_TORN_PAGE;
        }
        /* Validate every spilled KV/indexer offset is 4 KiB-aligned and inside archive bounds */
        for (uint32_t pi = 0u; pi < lh.n_pages_active; ++pi) {
            uint64_t off = UINT64_MAX;
            memcpy(&off, scan + (size_t)pi * sizeof(uint64_t), sizeof(off));
            if (off != UINT64_MAX) {
                if ((off & ((uint64_t)Q4_FA_PAGE_BYTES - 1ULL)) != 0ULL ||
                    hdr.next_disk_off < (uint64_t)Q4_FA_PAGE_BYTES ||
                    off > hdr.next_disk_off - (uint64_t)Q4_FA_PAGE_BYTES) {
                    if (new_kv_fd >= 0) close(new_kv_fd);
                    if (new_idx_fd >= 0) close(new_idx_fd);
                    pthread_mutex_unlock(&fa->mu);
                    return Q4_FA_ERR_TORN_PAGE;
                }
            }
        }
        const uint8_t *cpg_scan = scan + (size_t)lh.n_pages_active * sizeof(uint64_t);
        for (uint32_t ci = 0u; ci < lh.n_idx_cold_pages; ++ci) {
            uint64_t off = UINT64_MAX;
            memcpy(&off, cpg_scan + (size_t)ci * sizeof(uint64_t), sizeof(off));
            if (off != UINT64_MAX) {
                if ((off & ((uint64_t)Q4_FA_PAGE_BYTES - 1ULL)) != 0ULL ||
                    hdr.idx_next_disk_off < (uint64_t)Q4_FA_PAGE_BYTES ||
                    off > hdr.idx_next_disk_off - (uint64_t)Q4_FA_PAGE_BYTES) {
                    if (new_kv_fd >= 0) close(new_kv_fd);
                    if (new_idx_fd >= 0) close(new_idx_fd);
                    pthread_mutex_unlock(&fa->mu);
                    return Q4_FA_ERR_TORN_PAGE;
                }
            }
        }
        scan += need;
    }
    if (scan != end) {
        if (new_kv_fd >= 0) close(new_kv_fd);
        if (new_idx_fd >= 0) close(new_idx_fd);
        pthread_mutex_unlock(&fa->mu);
        return Q4_FA_ERR_TORN_PAGE;
    }
    pthread_mutex_unlock(&fa->mu);

    /* Reset volatile cache slots & swap in verified persistent archive FDs in-place! */
    q4_fa_reset(fa);
    pthread_mutex_lock(&fa->mu);

    if (fa->spill_fd >= 0) close(fa->spill_fd);
    if ((!fa->cfg.persistent_archive || !fa->archive_exported) &&
        fa->owns_spill_file && !fa->unlinked_on_open && fa->spill_path[0]) {
        (void)unlink(fa->spill_path);
    }
    if (fa->idx_spill_fd >= 0) close(fa->idx_spill_fd);
    if ((!fa->cfg.persistent_archive || !fa->archive_exported) &&
        fa->owns_idx_spill_file && !fa->idx_unlinked_on_open && fa->idx_spill_path[0]) {
        (void)unlink(fa->idx_spill_path);
    }

    fa->spill_fd               = new_kv_fd;
    fa->spill_o_direct         = new_kv_od;
    fa->idx_spill_fd           = new_idx_fd;
    fa->idx_spill_o_direct     = new_idx_od;
    fa->cfg.persistent_archive = true;
    fa->cfg.unlink_on_open     = false;
    fa->archive_exported       = true;
    fa->owns_spill_file        = false;
    fa->owns_idx_spill_file    = false;
    fa->unlinked_on_open       = false;
    fa->idx_unlinked_on_open   = false;
    snprintf(fa->spill_path, sizeof(fa->spill_path), "%s", kv_path);
    snprintf(fa->idx_spill_path, sizeof(fa->idx_spill_path), "%s", idx_path);
    fa->next_disk_off      = hdr.next_disk_off;
    fa->idx_next_disk_off  = hdr.idx_next_disk_off;
    fa->next_write_seq     = hdr.next_write_seq;
    fa->idx_next_write_seq = hdr.idx_next_write_seq;

    for (uint32_t l = 0u; l < hdr.n_qsa_layers; ++l) {
        fa_layer_state_t *ls = &fa->layers[l];
        if (hdr.next_disk_off > 0ULL && (ls->inram_pages || ls->inram_valid)) {
            free(ls->inram_pages);
            free(ls->inram_valid);
            ls->inram_pages     = NULL;
            ls->inram_valid     = NULL;
            ls->inram_cap_pages = 0u;
        }
        fa_archive_layer_hdr_t lh;
        memcpy(&lh, p, sizeof(lh)); p += sizeof(lh);

        ls->seq_len         = lh.seq_len;
        ls->open_page_id    = lh.open_page_id;
        ls->open_valid_toks = lh.open_valid_toks;
        ls->idx_tail_cnt    = lh.idx_tail_cnt;

        if (lh.n_pages_active > 0u) {
            memcpy(ls->page_disk_off, p, (size_t)lh.n_pages_active * sizeof(uint64_t));
            p += (size_t)lh.n_pages_active * sizeof(uint64_t);
        }
        if (lh.n_idx_cold_pages > 0u && ls->idx_spill_page_off) {
            memcpy(ls->idx_spill_page_off, p, (size_t)lh.n_idx_cold_pages * sizeof(uint64_t));
            p += (size_t)lh.n_idx_cold_pages * sizeof(uint64_t);
        }
        if (lh.n_hot_idx_blks > 0u) {
            void *dst_idx = (fa->cfg.idx_mode == Q4_FA_IDX_MODE_XNOR1B)
                          ? (void *)ls->idx_xnor128 : (void *)ls->idx_tq4b;
            memcpy(dst_idx, p, (size_t)lh.n_hot_idx_blks * hot_blk_sz);
            p += (size_t)lh.n_hot_idx_blks * hot_blk_sz;
        }
        if (ls->sidecar_cap > 0u) {
            memcpy(ls->sidecar_pos, p, (size_t)ls->sidecar_cap * sizeof(uint32_t));
            p += (size_t)ls->sidecar_cap * sizeof(uint32_t);
            memcpy(ls->sidecar_k_f16, p, (size_t)ls->sidecar_cap * 512u * sizeof(uint16_t));
            p += (size_t)ls->sidecar_cap * 512u * sizeof(uint16_t);
            memcpy(ls->sidecar_v_f16, p, (size_t)ls->sidecar_cap * 512u * sizeof(uint16_t));
            p += (size_t)ls->sidecar_cap * 512u * sizeof(uint16_t);
        }
        if (lh.open_valid_toks > 0u) {
            const size_t kb = (size_t)lh.open_valid_toks * (size_t)(Q4_FA_KV_HEADS * Q4_FA_HEAD_DIM) * sizeof(float);
            memcpy(ls->open_k, p, kb); p += kb;
            memcpy(ls->open_v, p, kb); p += kb;
        }
        if (lh.idx_tail_cnt > 0u) {
            memcpy(ls->idx_tail_acc, p, Q4_FA_IDX_DIM * sizeof(float));
            p += Q4_FA_IDX_DIM * sizeof(float);
        }
        if (lh.n_res_groups_active > 0u && ls->res_moments && ls->res_page_in_moments) {
            memcpy(ls->res_moments, p, (size_t)lh.n_res_groups_active * sizeof(q4_fa_res_moment_t));
            p += (size_t)lh.n_res_groups_active * sizeof(q4_fa_res_moment_t);
            const size_t bm_b = ((size_t)lh.n_pages_active + 7u) >> 3u;
            memcpy(ls->res_page_in_moments, p, bm_b);
            p += bm_b;
        }
    }

    pthread_mutex_unlock(&fa->mu);
    return Q4_FA_OK;
}

int q4_fa_get_async_io_error(const q4_flashadapter_kv_t *fa,
                             int32_t *out_last_err,
                             uint64_t *out_err_count) {
    if (!fa) return Q4_FA_ERR_INVALID_ARG;
    q4_flashadapter_kv_t *m = (q4_flashadapter_kv_t *)fa;
    pthread_mutex_lock(&m->mu);
    int32_t  le  = m->last_async_write_err;
    uint64_t cnt = m->async_write_err_count;
    bool     flt = m->write_fault_latched;
    pthread_mutex_unlock(&m->mu);
    if (out_last_err)  *out_last_err  = le;
    if (out_err_count) *out_err_count = cnt;
    return flt ? ((le != 0) ? le : Q4_FA_ERR_IO) : Q4_FA_OK;
}

void q4_fa_clear_async_io_error(q4_flashadapter_kv_t *fa) {
    if (!fa) return;
    pthread_mutex_lock(&fa->mu);
    fa->last_async_write_err         = Q4_FA_OK;
    fa->async_write_err_count        = 0ULL;
    fa->write_fault_latched          = false;
    fa->stats.last_async_write_err   = Q4_FA_OK;
    fa->stats.async_write_err_count  = 0ULL;
    fa->stats.write_fault_latched    = false;
    pthread_mutex_unlock(&fa->mu);
}

int q4_fa_get_pd_lru_state(const q4_flashadapter_kv_t *fa,
                           uint32_t qsa_slot,
                           q4_fa_pd_lru_state_t *out_state) {
    if (!fa || !out_state || qsa_slot >= fa->cfg.n_qsa_layers) return Q4_FA_ERR_INVALID_ARG;
    q4_flashadapter_kv_t *m = (q4_flashadapter_kv_t *)fa;
    pthread_mutex_lock(&m->mu);
    fa_layer_state_t *ls = &m->layers[qsa_slot];
    if (!ls->pd_lru) {
        memset(out_state, 0, sizeof(*out_state));
        pthread_mutex_unlock(&m->mu);
        return Q4_FA_ERR_NOT_FOUND;
    }
    q4_fa_pd_lru_get_state(ls->pd_lru, out_state);
    pthread_mutex_unlock(&m->mu);
    return Q4_FA_OK;
}

void q4_fa_set_rba_browsa_policy(q4_flashadapter_kv_t *fa,
                                 bool rba_enabled,
                                 bool browsa_enabled,
                                 bool sacred_quran_lock,
                                 float rba_sigma_bonus) {
    if (!fa) return;
    pthread_mutex_lock(&fa->mu);
    fa->cfg.enable_rba            = rba_enabled;
    fa->cfg.enable_browsa         = browsa_enabled;
    fa->cfg.rba_sacred_quran_lock = sacred_quran_lock;
    if (!fa_f32_nonfinite(rba_sigma_bonus) && rba_sigma_bonus > 0.0f) {
        fa->cfg.rba_sigma_bonus = (rba_sigma_bonus <= Q4_FA_RBA_MAX_SIGMA)
                                ? rba_sigma_bonus : Q4_FA_RBA_MAX_SIGMA;
    } else {
        fa->cfg.rba_sigma_bonus = Q4_FA_RBA_DEFAULT_SIGMA;
    }
    fa->stats.rba_enabled    = rba_enabled;
    fa->stats.browsa_enabled = browsa_enabled;
    pthread_mutex_unlock(&fa->mu);
}
