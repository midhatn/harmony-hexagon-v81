/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_taef2.c — Clean-Room Pure ISO C11 FLUX.2 Tiny Step-Preview Decoder
 *                  (madebyollin/taef2, MIT, Q4_IMG_ARCH_VAE_TAEF2 = 24).
 *
 * Zero ONNX Runtime or external library dependencies.
 * Matches madebyollin/taesd Decoder(latent_channels=32, use_midblock_gn=True,
 * image_channels=3) with FP32 accumulation, pre-packed [Co/4, K, 4] weights,
 * L1-resident bp=32 im2col tiles, persistent worker pool (0 per-layer pthread
 * spawns / 0 per-layer mallocs), base ARMv8.0-A 8x8 NEON GEMM, and strict
 * bounds/overflow checks.
 */

#define _GNU_SOURCE
#include "q4_img_taef2.h"

#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#define Q4_TAEF2_TENSOR_COUNT  79u
#define Q4_TAEF2_MAX_LAT_DIM   2048u
#define Q4_TAEF2_MAX_OUT_DIM   16384u
#define Q4_TAEF2_MAX_CH        512u
#define Q4_TAEF2_MAX_THREADS   8u
/* bp=32: K=576 -> 576*32*4 = 72 KiB col tile + 18 KiB 8-ch W panel = 90 KiB
 * (100% L1D-resident across all Co passes on Oryon/Cortex-X; divides 64..512 cleanly). */
#define Q4_TAEF2_COL_TILE_PIX  32u

/* =========================================================================
 * 1. Overflow-Safe Geometry & Scalar Dtype Helpers
 * ========================================================================= */

static bool taef2_f32_dims_ok(size_t a, size_t b, size_t c) {
    if (a == 0u || b == 0u || c == 0u) return false;
    if (a > SIZE_MAX / b) return false;
    const size_t ab = a * b;
    if (ab > SIZE_MAX / c) return false;
    return (ab * c) <= (SIZE_MAX / sizeof(float));
}

static inline float taef2_fp16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16u;
    const uint32_t exp  = (uint32_t)(h >> 10u) & 0x1Fu;
    const uint32_t frac = (uint32_t)(h & 0x03FFu);
    uint32_t fbits = 0u;
    if (exp == 0u) {
        if (frac == 0u) {
            fbits = sign;
        } else {
            float v = ldexpf((float)frac, -24);
            return sign ? -v : v;
        }
    } else if (exp == 31u) {
        fbits = sign | 0x7F800000u | (frac << 13u);
    } else {
        fbits = sign | ((exp + 112u) << 23u) | (frac << 13u);
    }
    float out = 0.0f;
    memcpy(&out, &fbits, sizeof(out));
    return out;
}

static uint32_t taef2_num_threads(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1L) return 1u;
    if (n > (long)Q4_TAEF2_MAX_THREADS) return Q4_TAEF2_MAX_THREADS;
    return (uint32_t)n;
}

static bool taef2_qtype_supported(uint16_t qtype) {
    return (qtype == (uint16_t)Q4_QT_BF16 ||
            qtype == (uint16_t)Q4_QT_F16 ||
            qtype == (uint16_t)Q4_QT_F32);
}

static uint64_t taef2_qtype_bpe(uint16_t qtype) {
    return (qtype == (uint16_t)Q4_QT_F32) ? 4ULL : 2ULL;
}

static bool taef2_td_is_1d(const q4_img_file_t *f, uint32_t idx, uint32_t len) {
    if (!f || idx >= f->tensor_count) return false;
    const q4_img_tensor_desc_t *td = &f->tensors[idx];
    if (td->role_id != (uint32_t)Q4_IMG_ROLE_VAE_GENERIC ||
        !taef2_qtype_supported(td->qtype)) {
        return false;
    }
    return (td->dims[0] == len && td->dims[1] == 0u &&
            td->dims[2] == 0u && td->dims[3] == 0u &&
            td->byte_size == (uint64_t)len * taef2_qtype_bpe(td->qtype));
}

static bool taef2_td_is_conv(const q4_img_file_t *f, uint32_t idx,
                             uint32_t co, uint32_t ci, uint32_t kh, uint32_t kw) {
    if (!f || idx >= f->tensor_count) return false;
    const q4_img_tensor_desc_t *td = &f->tensors[idx];
    if (td->role_id != (uint32_t)Q4_IMG_ROLE_VAE_GENERIC ||
        !taef2_qtype_supported(td->qtype)) {
        return false;
    }
    const uint64_t elems = (uint64_t)co * (uint64_t)ci * (uint64_t)kh * (uint64_t)kw;
    return (td->dims[0] == co && td->dims[1] == ci &&
            td->dims[2] == kh && td->dims[3] == kw &&
            td->byte_size == elems * taef2_qtype_bpe(td->qtype));
}

static bool taef2_check_block_descs(const q4_img_file_t *f, uint32_t base,
                                    uint32_t c_base, uint32_t c_gn, bool has_gn) {
    if (!taef2_td_is_conv(f, base + 0u, c_base, c_base, 3u, 3u) ||
        !taef2_td_is_1d  (f, base + 1u, c_base) ||
        !taef2_td_is_conv(f, base + 2u, c_base, c_base, 3u, 3u) ||
        !taef2_td_is_1d  (f, base + 3u, c_base) ||
        !taef2_td_is_conv(f, base + 4u, c_base, c_base, 3u, 3u) ||
        !taef2_td_is_1d  (f, base + 5u, c_base)) {
        return false;
    }
    if (has_gn) {
        if (!taef2_td_is_conv(f, base + 6u, c_gn,   c_base, 1u, 1u) ||
            !taef2_td_is_1d  (f, base + 7u, c_gn) ||
            !taef2_td_is_1d  (f, base + 8u, c_gn) ||
            !taef2_td_is_conv(f, base + 9u, c_base, c_gn,   1u, 1u)) {
            return false;
        }
    }
    return true;
}

bool q4_img_taef2_file_valid(const q4_img_file_t *f) {
    if (!f || !f->tensors || f->tensor_count != Q4_TAEF2_TENSOR_COUNT) return false;
    if (f->hdr.arch_id != (uint32_t)Q4_IMG_ARCH_VAE_TAEF2 ||
        f->hdr.component_kind != (uint32_t)Q4_IMG_COMP_VAE) {
        return false;
    }

    const uint32_t c_base = f->tensors[0].dims[0];
    const uint32_t c_lat  = f->tensors[0].dims[1];
    if (c_base < 4u || c_base > Q4_TAEF2_MAX_CH || (c_base % 4u) != 0u ||
        c_lat != 32u) {
        return false;
    }
    const uint32_t c_gn = c_base * 4u;

    /* [0..1] conv_in (32 -> c_base, 3x3) */
    if (!taef2_td_is_conv(f, 0u, c_base, c_lat, 3u, 3u) ||
        !taef2_td_is_1d  (f, 1u, c_base)) {
        return false;
    }
    /* [2..31] 3 midblocks with GroupNorm(4, 4*c_base) */
    for (uint32_t b = 0u; b < 3u; b++) {
        if (!taef2_check_block_descs(f, 2u + b * 10u, c_base, c_gn, true)) return false;
    }
    /* [32] up0 conv */
    if (!taef2_td_is_conv(f, 32u, c_base, c_base, 3u, 3u)) return false;
    /* [33..50] 3 stage-1 blocks */
    for (uint32_t b = 0u; b < 3u; b++) {
        if (!taef2_check_block_descs(f, 33u + b * 6u, c_base, c_gn, false)) return false;
    }
    /* [51] up1 conv */
    if (!taef2_td_is_conv(f, 51u, c_base, c_base, 3u, 3u)) return false;
    /* [52..69] 3 stage-2 blocks */
    for (uint32_t b = 0u; b < 3u; b++) {
        if (!taef2_check_block_descs(f, 52u + b * 6u, c_base, c_gn, false)) return false;
    }
    /* [70] up2 conv */
    if (!taef2_td_is_conv(f, 70u, c_base, c_base, 3u, 3u)) return false;
    /* [71..76] final block */
    if (!taef2_check_block_descs(f, 71u, c_base, c_gn, false)) return false;
    /* [77..78] conv_out (c_base -> 3 RGB, 3x3) */
    if (!taef2_td_is_conv(f, 77u, 3u, c_base, 3u, 3u) ||
        !taef2_td_is_1d  (f, 78u, 3u)) {
        return false;
    }
    return true;
}

/* =========================================================================
 * 2. Model Weight Loader & [Co/4, K, 4] Contiguous Panel Pre-Packer
 * ========================================================================= */

static int taef2_load_tensor_f32(const q4_img_file_t *f, uint32_t idx, float **out_f32) {
    *out_f32 = NULL;
    if (!f || idx >= f->tensor_count) return Q4_IMG_ERR_FORMAT;
    const q4_img_tensor_desc_t *td = &f->tensors[idx];
    const uint64_t bpe = taef2_qtype_bpe(td->qtype);
    if (td->byte_size == 0ULL || (td->byte_size % bpe) != 0ULL) return Q4_IMG_ERR_FORMAT;
    const uint64_t elems_u64 = td->byte_size / bpe;
    if (elems_u64 > (uint64_t)(SIZE_MAX / sizeof(float))) return Q4_IMG_ERR_OOM;
    const size_t elems = (size_t)elems_u64;

    float *dst = (float *)malloc(elems * sizeof(float));
    if (!dst) return Q4_IMG_ERR_OOM;

    if (td->qtype == (uint16_t)Q4_QT_F32) {
        int rc = q4_img_file_read_exact(f, td->file_offset, dst, elems * sizeof(float));
        if (rc != Q4_IMG_OK) { free(dst); return rc; }
    } else {
        uint16_t *raw = (uint16_t *)malloc(elems * sizeof(uint16_t));
        if (!raw) { free(dst); return Q4_IMG_ERR_OOM; }
        int rc = q4_img_file_read_exact(f, td->file_offset, raw, elems * sizeof(uint16_t));
        if (rc != Q4_IMG_OK) { free(raw); free(dst); return rc; }
        if (td->qtype == (uint16_t)Q4_QT_BF16) {
            for (size_t i = 0u; i < elems; i++) dst[i] = q4_img_bf16_to_f32(raw[i]);
        } else {
            for (size_t i = 0u; i < elems; i++) dst[i] = taef2_fp16_to_f32(raw[i]);
        }
        free(raw);
    }
    *out_f32 = dst;
    return Q4_IMG_OK;
}

/* Pack row-major W[c_out, K] -> W_pack[c_out_pad / 4, K, 4] (zero-padded to Co%4==0)
 * so every k-step loads 4 output channels via 1 contiguous 128-bit vector load. */
static int taef2_load_conv_packed_f32(const q4_img_file_t *f, uint32_t idx,
                                      uint32_t c_out, uint32_t K, float **out_pack) {
    *out_pack = NULL;
    float *raw = NULL;
    int rc = taef2_load_tensor_f32(f, idx, &raw);
    if (rc != Q4_IMG_OK) return rc;

    const uint32_t c_pad = (c_out + 3u) & ~3u;
    if (!taef2_f32_dims_ok(c_pad, K, 1u)) {
        free(raw);
        return Q4_IMG_ERR_OOM;
    }
    float *pack = (float *)malloc((size_t)c_pad * (size_t)K * sizeof(float));
    if (!pack) {
        free(raw);
        return Q4_IMG_ERR_OOM;
    }

    const uint32_t n_panels = c_pad >> 2u;
    for (uint32_t g = 0u; g < n_panels; g++) {
        float *dst = pack + (size_t)g * 4u * (size_t)K;
        const uint32_t co0 = g * 4u;
        for (uint32_t k = 0u; k < K; k++) {
            for (uint32_t j = 0u; j < 4u; j++) {
                const uint32_t oc = co0 + j;
                dst[(size_t)k * 4u + j] = (oc < c_out) ? raw[(size_t)oc * (size_t)K + k] : 0.0f;
            }
        }
    }
    free(raw);
    *out_pack = pack;
    return Q4_IMG_OK;
}

typedef struct taef2_block_w {
    float *c0_w, *c0_b;
    float *c2_w, *c2_b;
    float *c4_w, *c4_b;
    bool   has_gn;
    float *p0_w; /* packed [c_gn/4, c_base, 4] */
    float *p1_w; /* [c_gn] GN gamma */
    float *p1_b; /* [c_gn] GN beta  */
    float *p3_w; /* packed [c_base/4, c_gn, 4] */
} taef2_block_w_t;

typedef struct taef2_weights {
    uint32_t        c_base;
    uint32_t        c_lat;
    uint32_t        c_gn;
    float           gn_eps;
    float          *in_w, *in_b;
    taef2_block_w_t mid_b[3];
    float          *up0_w;
    taef2_block_w_t s1_b[3];
    float          *up1_w;
    taef2_block_w_t s2_b[3];
    float          *up2_w;
    taef2_block_w_t s3_b;
    float          *out_w, *out_b;
} taef2_weights_t;

static void taef2_block_free(taef2_block_w_t *b) {
    if (!b) return;
    free(b->c0_w); free(b->c0_b);
    free(b->c2_w); free(b->c2_b);
    free(b->c4_w); free(b->c4_b);
    free(b->p0_w); free(b->p1_w); free(b->p1_b); free(b->p3_w);
    memset(b, 0, sizeof(*b));
}

static void taef2_weights_free(taef2_weights_t *w) {
    if (!w) return;
    free(w->in_w); free(w->in_b);
    for (uint32_t i = 0u; i < 3u; i++) {
        taef2_block_free(&w->mid_b[i]);
        taef2_block_free(&w->s1_b[i]);
        taef2_block_free(&w->s2_b[i]);
    }
    free(w->up0_w); free(w->up1_w); free(w->up2_w);
    taef2_block_free(&w->s3_b);
    free(w->out_w); free(w->out_b);
    free(w);
}

static int taef2_load_block(const q4_img_file_t *f, uint32_t base,
                            uint32_t c_base, uint32_t c_gn, bool has_gn,
                            taef2_block_w_t *b) {
    memset(b, 0, sizeof(*b));
    b->has_gn = has_gn;
    const uint32_t k3 = c_base * 9u;
    int rc = Q4_IMG_OK;
    if ((rc = taef2_load_conv_packed_f32(f, base + 0u, c_base, k3, &b->c0_w)) != Q4_IMG_OK ||
        (rc = taef2_load_tensor_f32     (f, base + 1u, &b->c0_b))             != Q4_IMG_OK ||
        (rc = taef2_load_conv_packed_f32(f, base + 2u, c_base, k3, &b->c2_w)) != Q4_IMG_OK ||
        (rc = taef2_load_tensor_f32     (f, base + 3u, &b->c2_b))             != Q4_IMG_OK ||
        (rc = taef2_load_conv_packed_f32(f, base + 4u, c_base, k3, &b->c4_w)) != Q4_IMG_OK ||
        (rc = taef2_load_tensor_f32     (f, base + 5u, &b->c4_b))             != Q4_IMG_OK) {
        taef2_block_free(b);
        return rc;
    }
    if (has_gn) {
        if ((rc = taef2_load_conv_packed_f32(f, base + 6u, c_gn,   c_base, &b->p0_w)) != Q4_IMG_OK ||
            (rc = taef2_load_tensor_f32     (f, base + 7u, &b->p1_w))                 != Q4_IMG_OK ||
            (rc = taef2_load_tensor_f32     (f, base + 8u, &b->p1_b))                 != Q4_IMG_OK ||
            (rc = taef2_load_conv_packed_f32(f, base + 9u, c_base, c_gn,   &b->p3_w)) != Q4_IMG_OK) {
            taef2_block_free(b);
            return rc;
        }
    }
    return Q4_IMG_OK;
}

static int taef2_weights_load(const q4_img_file_t *f, taef2_weights_t **out_w) {
    *out_w = NULL;
    if (!q4_img_taef2_file_valid(f)) return Q4_IMG_ERR_FORMAT;

    taef2_weights_t *w = (taef2_weights_t *)calloc(1u, sizeof(*w));
    if (!w) return Q4_IMG_ERR_OOM;

    w->c_base = f->tensors[0].dims[0];
    w->c_lat  = f->tensors[0].dims[1];
    w->c_gn   = w->c_base * 4u;
    w->gn_eps = (f->hdr.norm_eps > 0.0f) ? f->hdr.norm_eps : 1e-5f;

    const uint32_t C  = w->c_base;
    const uint32_t k3 = C * 9u;
    int rc = Q4_IMG_OK;
    if ((rc = taef2_load_conv_packed_f32(f, 0u, C, w->c_lat * 9u, &w->in_w)) != Q4_IMG_OK) goto fail;
    if ((rc = taef2_load_tensor_f32     (f, 1u, &w->in_b))                   != Q4_IMG_OK) goto fail;
    for (uint32_t b = 0u; b < 3u; b++) {
        if ((rc = taef2_load_block(f, 2u + b * 10u, C, w->c_gn, true, &w->mid_b[b])) != Q4_IMG_OK) goto fail;
    }
    if ((rc = taef2_load_conv_packed_f32(f, 32u, C, k3, &w->up0_w)) != Q4_IMG_OK) goto fail;
    for (uint32_t b = 0u; b < 3u; b++) {
        if ((rc = taef2_load_block(f, 33u + b * 6u, C, w->c_gn, false, &w->s1_b[b])) != Q4_IMG_OK) goto fail;
    }
    if ((rc = taef2_load_conv_packed_f32(f, 51u, C, k3, &w->up1_w)) != Q4_IMG_OK) goto fail;
    for (uint32_t b = 0u; b < 3u; b++) {
        if ((rc = taef2_load_block(f, 52u + b * 6u, C, w->c_gn, false, &w->s2_b[b])) != Q4_IMG_OK) goto fail;
    }
    if ((rc = taef2_load_conv_packed_f32(f, 70u, C, k3, &w->up2_w)) != Q4_IMG_OK) goto fail;
    if ((rc = taef2_load_block(f, 71u, C, w->c_gn, false, &w->s3_b)) != Q4_IMG_OK) goto fail;
    if ((rc = taef2_load_conv_packed_f32(f, 77u, 3u, k3, &w->out_w)) != Q4_IMG_OK) goto fail;
    if ((rc = taef2_load_tensor_f32     (f, 78u, &w->out_b))         != Q4_IMG_OK) goto fail;

    *out_w = w;
    return Q4_IMG_OK;

fail:
    taef2_weights_free(w);
    return rc;
}

/* =========================================================================
 * 3. Pre-Packed 8x8 ARMv8.0-A NEON GEMM & Fast Branchless Interior im2col
 * ========================================================================= */

static void taef2_gemm_packed(const float *W_pack,
                              const float *col,
                              const float *bias,
                              const float *res_base,
                              float *out_base,
                              size_t out_ch_stride,
                              size_t pix_off,
                              uint32_t c_out,
                              uint32_t K,
                              uint32_t bp,
                              bool do_relu) {
    uint32_t co = 0u;
    const size_t panel_stride = (size_t)K * 4u;

#if defined(__aarch64__)
    const float32x4_t zv = vdupq_n_f32(0.0f);

    /* Fast 8x8 NEON microkernel: 16 accumulators, 4 vec loads -> 16 FMAs (128 FLOPs/k). */
    for (; co + 8u <= c_out; co += 8u) {
        const float *wpA = W_pack + (size_t)(co >> 2u) * panel_stride;
        const float *wpB = wpA + panel_stride;
        const float b0 = bias ? bias[co + 0u] : 0.0f;
        const float b1 = bias ? bias[co + 1u] : 0.0f;
        const float b2 = bias ? bias[co + 2u] : 0.0f;
        const float b3 = bias ? bias[co + 3u] : 0.0f;
        const float b4 = bias ? bias[co + 4u] : 0.0f;
        const float b5 = bias ? bias[co + 5u] : 0.0f;
        const float b6 = bias ? bias[co + 6u] : 0.0f;
        const float b7 = bias ? bias[co + 7u] : 0.0f;
        float *y0 = out_base + (size_t)(co + 0u) * out_ch_stride + pix_off;
        float *y1 = out_base + (size_t)(co + 1u) * out_ch_stride + pix_off;
        float *y2 = out_base + (size_t)(co + 2u) * out_ch_stride + pix_off;
        float *y3 = out_base + (size_t)(co + 3u) * out_ch_stride + pix_off;
        float *y4 = out_base + (size_t)(co + 4u) * out_ch_stride + pix_off;
        float *y5 = out_base + (size_t)(co + 5u) * out_ch_stride + pix_off;
        float *y6 = out_base + (size_t)(co + 6u) * out_ch_stride + pix_off;
        float *y7 = out_base + (size_t)(co + 7u) * out_ch_stride + pix_off;

        uint32_t p = 0u;
        for (; p + 8u <= bp; p += 8u) {
            float32x4_t a00 = vdupq_n_f32(b0), a01 = vdupq_n_f32(b0);
            float32x4_t a10 = vdupq_n_f32(b1), a11 = vdupq_n_f32(b1);
            float32x4_t a20 = vdupq_n_f32(b2), a21 = vdupq_n_f32(b2);
            float32x4_t a30 = vdupq_n_f32(b3), a31 = vdupq_n_f32(b3);
            float32x4_t a40 = vdupq_n_f32(b4), a41 = vdupq_n_f32(b4);
            float32x4_t a50 = vdupq_n_f32(b5), a51 = vdupq_n_f32(b5);
            float32x4_t a60 = vdupq_n_f32(b6), a61 = vdupq_n_f32(b6);
            float32x4_t a70 = vdupq_n_f32(b7), a71 = vdupq_n_f32(b7);

            const float *xp = col + p;
            const float *wA = wpA;
            const float *wB = wpB;
            for (uint32_t k = 0u; k < K; k++) {
                const float32x4_t xv0 = vld1q_f32(xp);
                const float32x4_t xv1 = vld1q_f32(xp + 4u);
                const float32x4_t wvA = vld1q_f32(wA);
                const float32x4_t wvB = vld1q_f32(wB);
                a00 = vfmaq_laneq_f32(a00, xv0, wvA, 0);
                a01 = vfmaq_laneq_f32(a01, xv1, wvA, 0);
                a10 = vfmaq_laneq_f32(a10, xv0, wvA, 1);
                a11 = vfmaq_laneq_f32(a11, xv1, wvA, 1);
                a20 = vfmaq_laneq_f32(a20, xv0, wvA, 2);
                a21 = vfmaq_laneq_f32(a21, xv1, wvA, 2);
                a30 = vfmaq_laneq_f32(a30, xv0, wvA, 3);
                a31 = vfmaq_laneq_f32(a31, xv1, wvA, 3);
                a40 = vfmaq_laneq_f32(a40, xv0, wvB, 0);
                a41 = vfmaq_laneq_f32(a41, xv1, wvB, 0);
                a50 = vfmaq_laneq_f32(a50, xv0, wvB, 1);
                a51 = vfmaq_laneq_f32(a51, xv1, wvB, 1);
                a60 = vfmaq_laneq_f32(a60, xv0, wvB, 2);
                a61 = vfmaq_laneq_f32(a61, xv1, wvB, 2);
                a70 = vfmaq_laneq_f32(a70, xv0, wvB, 3);
                a71 = vfmaq_laneq_f32(a71, xv1, wvB, 3);
                xp += bp;
                wA += 4u;
                wB += 4u;
            }
            if (res_base) {
                const float *r0 = res_base + (size_t)(co + 0u) * out_ch_stride + pix_off + p;
                const float *r1 = res_base + (size_t)(co + 1u) * out_ch_stride + pix_off + p;
                const float *r2 = res_base + (size_t)(co + 2u) * out_ch_stride + pix_off + p;
                const float *r3 = res_base + (size_t)(co + 3u) * out_ch_stride + pix_off + p;
                const float *r4 = res_base + (size_t)(co + 4u) * out_ch_stride + pix_off + p;
                const float *r5 = res_base + (size_t)(co + 5u) * out_ch_stride + pix_off + p;
                const float *r6 = res_base + (size_t)(co + 6u) * out_ch_stride + pix_off + p;
                const float *r7 = res_base + (size_t)(co + 7u) * out_ch_stride + pix_off + p;
                a00 = vaddq_f32(a00, vld1q_f32(r0)); a01 = vaddq_f32(a01, vld1q_f32(r0 + 4u));
                a10 = vaddq_f32(a10, vld1q_f32(r1)); a11 = vaddq_f32(a11, vld1q_f32(r1 + 4u));
                a20 = vaddq_f32(a20, vld1q_f32(r2)); a21 = vaddq_f32(a21, vld1q_f32(r2 + 4u));
                a30 = vaddq_f32(a30, vld1q_f32(r3)); a31 = vaddq_f32(a31, vld1q_f32(r3 + 4u));
                a40 = vaddq_f32(a40, vld1q_f32(r4)); a41 = vaddq_f32(a41, vld1q_f32(r4 + 4u));
                a50 = vaddq_f32(a50, vld1q_f32(r5)); a51 = vaddq_f32(a51, vld1q_f32(r5 + 4u));
                a60 = vaddq_f32(a60, vld1q_f32(r6)); a61 = vaddq_f32(a61, vld1q_f32(r6 + 4u));
                a70 = vaddq_f32(a70, vld1q_f32(r7)); a71 = vaddq_f32(a71, vld1q_f32(r7 + 4u));
            }
            if (do_relu) {
                a00 = vmaxq_f32(a00, zv); a01 = vmaxq_f32(a01, zv);
                a10 = vmaxq_f32(a10, zv); a11 = vmaxq_f32(a11, zv);
                a20 = vmaxq_f32(a20, zv); a21 = vmaxq_f32(a21, zv);
                a30 = vmaxq_f32(a30, zv); a31 = vmaxq_f32(a31, zv);
                a40 = vmaxq_f32(a40, zv); a41 = vmaxq_f32(a41, zv);
                a50 = vmaxq_f32(a50, zv); a51 = vmaxq_f32(a51, zv);
                a60 = vmaxq_f32(a60, zv); a61 = vmaxq_f32(a61, zv);
                a70 = vmaxq_f32(a70, zv); a71 = vmaxq_f32(a71, zv);
            }
            vst1q_f32(y0 + p, a00); vst1q_f32(y0 + p + 4u, a01);
            vst1q_f32(y1 + p, a10); vst1q_f32(y1 + p + 4u, a11);
            vst1q_f32(y2 + p, a20); vst1q_f32(y2 + p + 4u, a21);
            vst1q_f32(y3 + p, a30); vst1q_f32(y3 + p + 4u, a31);
            vst1q_f32(y4 + p, a40); vst1q_f32(y4 + p + 4u, a41);
            vst1q_f32(y5 + p, a50); vst1q_f32(y5 + p + 4u, a51);
            vst1q_f32(y6 + p, a60); vst1q_f32(y6 + p + 4u, a61);
            vst1q_f32(y7 + p, a70); vst1q_f32(y7 + p + 4u, a71);
        }
        for (; p + 4u <= bp; p += 4u) {
            float32x4_t a0 = vdupq_n_f32(b0), a1 = vdupq_n_f32(b1);
            float32x4_t a2 = vdupq_n_f32(b2), a3 = vdupq_n_f32(b3);
            float32x4_t a4 = vdupq_n_f32(b4), a5 = vdupq_n_f32(b5);
            float32x4_t a6 = vdupq_n_f32(b6), a7 = vdupq_n_f32(b7);
            const float *xp = col + p;
            const float *wA = wpA;
            const float *wB = wpB;
            for (uint32_t k = 0u; k < K; k++) {
                const float32x4_t xv  = vld1q_f32(xp);
                const float32x4_t wvA = vld1q_f32(wA);
                const float32x4_t wvB = vld1q_f32(wB);
                a0 = vfmaq_laneq_f32(a0, xv, wvA, 0);
                a1 = vfmaq_laneq_f32(a1, xv, wvA, 1);
                a2 = vfmaq_laneq_f32(a2, xv, wvA, 2);
                a3 = vfmaq_laneq_f32(a3, xv, wvA, 3);
                a4 = vfmaq_laneq_f32(a4, xv, wvB, 0);
                a5 = vfmaq_laneq_f32(a5, xv, wvB, 1);
                a6 = vfmaq_laneq_f32(a6, xv, wvB, 2);
                a7 = vfmaq_laneq_f32(a7, xv, wvB, 3);
                xp += bp;
                wA += 4u;
                wB += 4u;
            }
            if (res_base) {
                a0 = vaddq_f32(a0, vld1q_f32(res_base + (size_t)(co + 0u) * out_ch_stride + pix_off + p));
                a1 = vaddq_f32(a1, vld1q_f32(res_base + (size_t)(co + 1u) * out_ch_stride + pix_off + p));
                a2 = vaddq_f32(a2, vld1q_f32(res_base + (size_t)(co + 2u) * out_ch_stride + pix_off + p));
                a3 = vaddq_f32(a3, vld1q_f32(res_base + (size_t)(co + 3u) * out_ch_stride + pix_off + p));
                a4 = vaddq_f32(a4, vld1q_f32(res_base + (size_t)(co + 4u) * out_ch_stride + pix_off + p));
                a5 = vaddq_f32(a5, vld1q_f32(res_base + (size_t)(co + 5u) * out_ch_stride + pix_off + p));
                a6 = vaddq_f32(a6, vld1q_f32(res_base + (size_t)(co + 6u) * out_ch_stride + pix_off + p));
                a7 = vaddq_f32(a7, vld1q_f32(res_base + (size_t)(co + 7u) * out_ch_stride + pix_off + p));
            }
            if (do_relu) {
                a0 = vmaxq_f32(a0, zv); a1 = vmaxq_f32(a1, zv);
                a2 = vmaxq_f32(a2, zv); a3 = vmaxq_f32(a3, zv);
                a4 = vmaxq_f32(a4, zv); a5 = vmaxq_f32(a5, zv);
                a6 = vmaxq_f32(a6, zv); a7 = vmaxq_f32(a7, zv);
            }
            vst1q_f32(y0 + p, a0); vst1q_f32(y1 + p, a1);
            vst1q_f32(y2 + p, a2); vst1q_f32(y3 + p, a3);
            vst1q_f32(y4 + p, a4); vst1q_f32(y5 + p, a5);
            vst1q_f32(y6 + p, a6); vst1q_f32(y7 + p, a7);
        }
        for (; p < bp; p++) {
            float s[8] = { b0, b1, b2, b3, b4, b5, b6, b7 };
            for (uint32_t k = 0u; k < K; k++) {
                const float xv = col[(size_t)k * bp + p];
                const float *wA = wpA + (size_t)k * 4u;
                const float *wB = wpB + (size_t)k * 4u;
                s[0] += wA[0] * xv; s[1] += wA[1] * xv; s[2] += wA[2] * xv; s[3] += wA[3] * xv;
                s[4] += wB[0] * xv; s[5] += wB[1] * xv; s[6] += wB[2] * xv; s[7] += wB[3] * xv;
            }
            for (uint32_t j = 0u; j < 8u; j++) {
                if (res_base) s[j] += res_base[(size_t)(co + j) * out_ch_stride + pix_off + p];
                if (do_relu && s[j] < 0.0f) s[j] = 0.0f;
                out_base[(size_t)(co + j) * out_ch_stride + pix_off + p] = s[j];
            }
        }
    }

    /* 4-channel tail (covers c_out % 8 != 0 AND conv_out c_out == 3 in full NEON!). */
    for (; co < c_out; co += 4u) {
        const uint32_t rem_c = (c_out - co >= 4u) ? 4u : (c_out - co);
        const float *wp = W_pack + (size_t)(co >> 2u) * panel_stride;
        const float b0 = (bias && rem_c > 0u) ? bias[co + 0u] : 0.0f;
        const float b1 = (bias && rem_c > 1u) ? bias[co + 1u] : 0.0f;
        const float b2 = (bias && rem_c > 2u) ? bias[co + 2u] : 0.0f;
        const float b3 = (bias && rem_c > 3u) ? bias[co + 3u] : 0.0f;
        float *y0 = out_base + (size_t)(co + 0u) * out_ch_stride + pix_off;
        float *y1 = (rem_c > 1u) ? (out_base + (size_t)(co + 1u) * out_ch_stride + pix_off) : NULL;
        float *y2 = (rem_c > 2u) ? (out_base + (size_t)(co + 2u) * out_ch_stride + pix_off) : NULL;
        float *y3 = (rem_c > 3u) ? (out_base + (size_t)(co + 3u) * out_ch_stride + pix_off) : NULL;

        uint32_t p = 0u;
        for (; p + 8u <= bp; p += 8u) {
            float32x4_t a00 = vdupq_n_f32(b0), a01 = vdupq_n_f32(b0);
            float32x4_t a10 = vdupq_n_f32(b1), a11 = vdupq_n_f32(b1);
            float32x4_t a20 = vdupq_n_f32(b2), a21 = vdupq_n_f32(b2);
            float32x4_t a30 = vdupq_n_f32(b3), a31 = vdupq_n_f32(b3);
            const float *xp = col + p;
            const float *wk = wp;
            for (uint32_t k = 0u; k < K; k++) {
                const float32x4_t xv0 = vld1q_f32(xp);
                const float32x4_t xv1 = vld1q_f32(xp + 4u);
                const float32x4_t wv  = vld1q_f32(wk);
                a00 = vfmaq_laneq_f32(a00, xv0, wv, 0);
                a01 = vfmaq_laneq_f32(a01, xv1, wv, 0);
                a10 = vfmaq_laneq_f32(a10, xv0, wv, 1);
                a11 = vfmaq_laneq_f32(a11, xv1, wv, 1);
                a20 = vfmaq_laneq_f32(a20, xv0, wv, 2);
                a21 = vfmaq_laneq_f32(a21, xv1, wv, 2);
                a30 = vfmaq_laneq_f32(a30, xv0, wv, 3);
                a31 = vfmaq_laneq_f32(a31, xv1, wv, 3);
                xp += bp;
                wk += 4u;
            }
            if (res_base) {
                const float *r0 = res_base + (size_t)(co + 0u) * out_ch_stride + pix_off + p;
                a00 = vaddq_f32(a00, vld1q_f32(r0)); a01 = vaddq_f32(a01, vld1q_f32(r0 + 4u));
                if (rem_c > 1u) {
                    const float *r1 = res_base + (size_t)(co + 1u) * out_ch_stride + pix_off + p;
                    a10 = vaddq_f32(a10, vld1q_f32(r1)); a11 = vaddq_f32(a11, vld1q_f32(r1 + 4u));
                }
                if (rem_c > 2u) {
                    const float *r2 = res_base + (size_t)(co + 2u) * out_ch_stride + pix_off + p;
                    a20 = vaddq_f32(a20, vld1q_f32(r2)); a21 = vaddq_f32(a21, vld1q_f32(r2 + 4u));
                }
                if (rem_c > 3u) {
                    const float *r3 = res_base + (size_t)(co + 3u) * out_ch_stride + pix_off + p;
                    a30 = vaddq_f32(a30, vld1q_f32(r3)); a31 = vaddq_f32(a31, vld1q_f32(r3 + 4u));
                }
            }
            if (do_relu) {
                a00 = vmaxq_f32(a00, zv); a01 = vmaxq_f32(a01, zv);
                a10 = vmaxq_f32(a10, zv); a11 = vmaxq_f32(a11, zv);
                a20 = vmaxq_f32(a20, zv); a21 = vmaxq_f32(a21, zv);
                a30 = vmaxq_f32(a30, zv); a31 = vmaxq_f32(a31, zv);
            }
            vst1q_f32(y0 + p, a00); vst1q_f32(y0 + p + 4u, a01);
            if (y1) { vst1q_f32(y1 + p, a10); vst1q_f32(y1 + p + 4u, a11); }
            if (y2) { vst1q_f32(y2 + p, a20); vst1q_f32(y2 + p + 4u, a21); }
            if (y3) { vst1q_f32(y3 + p, a30); vst1q_f32(y3 + p + 4u, a31); }
        }
        for (; p + 4u <= bp; p += 4u) {
            float32x4_t a0 = vdupq_n_f32(b0), a1 = vdupq_n_f32(b1);
            float32x4_t a2 = vdupq_n_f32(b2), a3 = vdupq_n_f32(b3);
            const float *xp = col + p;
            const float *wk = wp;
            for (uint32_t k = 0u; k < K; k++) {
                const float32x4_t xv = vld1q_f32(xp);
                const float32x4_t wv = vld1q_f32(wk);
                a0 = vfmaq_laneq_f32(a0, xv, wv, 0);
                a1 = vfmaq_laneq_f32(a1, xv, wv, 1);
                a2 = vfmaq_laneq_f32(a2, xv, wv, 2);
                a3 = vfmaq_laneq_f32(a3, xv, wv, 3);
                xp += bp;
                wk += 4u;
            }
            if (res_base) {
                a0 = vaddq_f32(a0, vld1q_f32(res_base + (size_t)(co + 0u) * out_ch_stride + pix_off + p));
                if (rem_c > 1u) a1 = vaddq_f32(a1, vld1q_f32(res_base + (size_t)(co + 1u) * out_ch_stride + pix_off + p));
                if (rem_c > 2u) a2 = vaddq_f32(a2, vld1q_f32(res_base + (size_t)(co + 2u) * out_ch_stride + pix_off + p));
                if (rem_c > 3u) a3 = vaddq_f32(a3, vld1q_f32(res_base + (size_t)(co + 3u) * out_ch_stride + pix_off + p));
            }
            if (do_relu) {
                a0 = vmaxq_f32(a0, zv); a1 = vmaxq_f32(a1, zv);
                a2 = vmaxq_f32(a2, zv); a3 = vmaxq_f32(a3, zv);
            }
            vst1q_f32(y0 + p, a0);
            if (y1) vst1q_f32(y1 + p, a1);
            if (y2) vst1q_f32(y2 + p, a2);
            if (y3) vst1q_f32(y3 + p, a3);
        }
        for (; p < bp; p++) {
            float s[4] = { b0, b1, b2, b3 };
            for (uint32_t k = 0u; k < K; k++) {
                const float xv = col[(size_t)k * bp + p];
                const float *wk = wp + (size_t)k * 4u;
                s[0] += wk[0] * xv; s[1] += wk[1] * xv;
                s[2] += wk[2] * xv; s[3] += wk[3] * xv;
            }
            for (uint32_t j = 0u; j < rem_c; j++) {
                if (res_base) s[j] += res_base[(size_t)(co + j) * out_ch_stride + pix_off + p];
                if (do_relu && s[j] < 0.0f) s[j] = 0.0f;
                out_base[(size_t)(co + j) * out_ch_stride + pix_off + p] = s[j];
            }
        }
    }
#else
    /* Portable ISO C11 kernel exercising the exact same packed [Co/4, K, 4] layout. */
    for (; co < c_out; co += 4u) {
        const uint32_t rem_c = (c_out - co >= 4u) ? 4u : (c_out - co);
        const float *wp = W_pack + (size_t)(co >> 2u) * panel_stride;
        const float b0 = (bias && rem_c > 0u) ? bias[co + 0u] : 0.0f;
        const float b1 = (bias && rem_c > 1u) ? bias[co + 1u] : 0.0f;
        const float b2 = (bias && rem_c > 2u) ? bias[co + 2u] : 0.0f;
        const float b3 = (bias && rem_c > 3u) ? bias[co + 3u] : 0.0f;

        uint32_t p = 0u;
        for (; p + 8u <= bp; p += 8u) {
            float a0[8], a1[8], a2[8], a3[8];
            for (uint32_t j = 0u; j < 8u; j++) {
                a0[j] = b0; a1[j] = b1; a2[j] = b2; a3[j] = b3;
            }
            for (uint32_t k = 0u; k < K; k++) {
                const float *xk = col + (size_t)k * bp + p;
                const float *wk = wp + (size_t)k * 4u;
                const float f0 = wk[0], f1 = wk[1], f2 = wk[2], f3 = wk[3];
                for (uint32_t j = 0u; j < 8u; j++) {
                    const float xv = xk[j];
                    a0[j] += f0 * xv;
                    a1[j] += f1 * xv;
                    a2[j] += f2 * xv;
                    a3[j] += f3 * xv;
                }
            }
            float *rows[4] = { a0, a1, a2, a3 };
            for (uint32_t c = 0u; c < rem_c; c++) {
                float *yc = out_base + (size_t)(co + c) * out_ch_stride + pix_off + p;
                const float *rc = res_base
                    ? (res_base + (size_t)(co + c) * out_ch_stride + pix_off + p) : NULL;
                for (uint32_t j = 0u; j < 8u; j++) {
                    float v = rows[c][j] + (rc ? rc[j] : 0.0f);
                    if (do_relu && v < 0.0f) v = 0.0f;
                    yc[j] = v;
                }
            }
        }
        for (; p < bp; p++) {
            float s[4] = { b0, b1, b2, b3 };
            for (uint32_t k = 0u; k < K; k++) {
                const float xv = col[(size_t)k * bp + p];
                const float *wk = wp + (size_t)k * 4u;
                s[0] += wk[0] * xv; s[1] += wk[1] * xv;
                s[2] += wk[2] * xv; s[3] += wk[3] * xv;
            }
            for (uint32_t c = 0u; c < rem_c; c++) {
                if (res_base) s[c] += res_base[(size_t)(co + c) * out_ch_stride + pix_off + p];
                if (do_relu && s[c] < 0.0f) s[c] = 0.0f;
                out_base[(size_t)(co + c) * out_ch_stride + pix_off + p] = s[c];
            }
        }
    }
#endif
}

static void taef2_im2col_3x3_span(const float *x,
                                  uint32_t c_in,
                                  uint32_t H,
                                  uint32_t W,
                                  uint32_t y_row,
                                  uint32_t x0,
                                  uint32_t bp,
                                  float *col) {
    const size_t sp = (size_t)H * (size_t)W;
    /* Branchless compile-time-constant interior fast path (eliminates ~2M memcpy calls/step). */
    if (y_row > 0u && y_row + 1u < H && x0 > 0u && x0 + bp < W) {
        if (bp == Q4_TAEF2_COL_TILE_PIX) {
            const size_t nbytes = (size_t)Q4_TAEF2_COL_TILE_PIX * sizeof(float);
            const size_t r0_off = (size_t)(y_row - 1u) * (size_t)W + (size_t)x0;
            const size_t r1_off = r0_off + (size_t)W;
            const size_t r2_off = r1_off + (size_t)W;
            float *dst = col;
            for (uint32_t ci = 0u; ci < c_in; ci++) {
                const float *xc = x + (size_t)ci * sp;
                const float *p0 = xc + r0_off;
                const float *p1 = xc + r1_off;
                const float *p2 = xc + r2_off;
                memcpy(dst + 0u * Q4_TAEF2_COL_TILE_PIX, p0 - 1u, nbytes);
                memcpy(dst + 1u * Q4_TAEF2_COL_TILE_PIX, p0,      nbytes);
                memcpy(dst + 2u * Q4_TAEF2_COL_TILE_PIX, p0 + 1u, nbytes);
                memcpy(dst + 3u * Q4_TAEF2_COL_TILE_PIX, p1 - 1u, nbytes);
                memcpy(dst + 4u * Q4_TAEF2_COL_TILE_PIX, p1,      nbytes);
                memcpy(dst + 5u * Q4_TAEF2_COL_TILE_PIX, p1 + 1u, nbytes);
                memcpy(dst + 6u * Q4_TAEF2_COL_TILE_PIX, p2 - 1u, nbytes);
                memcpy(dst + 7u * Q4_TAEF2_COL_TILE_PIX, p2,      nbytes);
                memcpy(dst + 8u * Q4_TAEF2_COL_TILE_PIX, p2 + 1u, nbytes);
                dst += 9u * Q4_TAEF2_COL_TILE_PIX;
            }
            return;
        }
        const size_t nbytes = (size_t)bp * sizeof(float);
        const size_t r0_off = (size_t)(y_row - 1u) * (size_t)W + (size_t)x0;
        const size_t r1_off = r0_off + (size_t)W;
        const size_t r2_off = r1_off + (size_t)W;
        float *dst = col;
        for (uint32_t ci = 0u; ci < c_in; ci++) {
            const float *xc = x + (size_t)ci * sp;
            const float *p0 = xc + r0_off;
            const float *p1 = xc + r1_off;
            const float *p2 = xc + r2_off;
            memcpy(dst + 0u * (size_t)bp, p0 - 1u, nbytes);
            memcpy(dst + 1u * (size_t)bp, p0,      nbytes);
            memcpy(dst + 2u * (size_t)bp, p0 + 1u, nbytes);
            memcpy(dst + 3u * (size_t)bp, p1 - 1u, nbytes);
            memcpy(dst + 4u * (size_t)bp, p1,      nbytes);
            memcpy(dst + 5u * (size_t)bp, p1 + 1u, nbytes);
            memcpy(dst + 6u * (size_t)bp, p2 - 1u, nbytes);
            memcpy(dst + 7u * (size_t)bp, p2,      nbytes);
            memcpy(dst + 8u * (size_t)bp, p2 + 1u, nbytes);
            dst += 9u * (size_t)bp;
        }
        return;
    }

    /* Edge / boundary tile path (exact zero-padding for ky/kx out-of-bounds). */
    for (uint32_t ci = 0u; ci < c_in; ci++) {
        const float *xc = x + (size_t)ci * sp;
        for (uint32_t ky = 0u; ky < 3u; ky++) {
            const int32_t iy = (int32_t)y_row + (int32_t)ky - 1;
            const bool y_ok  = (iy >= 0 && (uint32_t)iy < H);
            const float *src_row = y_ok ? (xc + (size_t)iy * W) : NULL;
            for (uint32_t kx = 0u; kx < 3u; kx++) {
                float *dst = col + (size_t)((ci * 9u) + ky * 3u + kx) * bp;
                if (!y_ok) {
                    memset(dst, 0, (size_t)bp * sizeof(float));
                    continue;
                }
                const int32_t dx = (int32_t)kx - 1;
                if (dx == 0) {
                    memcpy(dst, src_row + x0, (size_t)bp * sizeof(float));
                } else if (dx == -1) {
                    if (x0 == 0u) {
                        dst[0] = 0.0f;
                        if (bp > 1u) memcpy(dst + 1u, src_row, (size_t)(bp - 1u) * sizeof(float));
                    } else {
                        memcpy(dst, src_row + (x0 - 1u), (size_t)bp * sizeof(float));
                    }
                } else {
                    if (x0 + bp == W) {
                        if (bp > 1u) memcpy(dst, src_row + (x0 + 1u), (size_t)(bp - 1u) * sizeof(float));
                        dst[bp - 1u] = 0.0f;
                    } else {
                        memcpy(dst, src_row + (x0 + 1u), (size_t)bp * sizeof(float));
                    }
                }
            }
        }
    }
}

/* =========================================================================
 * 4. Persistent Worker Pool (0 Per-Layer Thread Spawns / 0 Per-Layer Mallocs)
 * ========================================================================= */

typedef enum taef2_task_kind {
    TAEF2_TASK_NONE = 0,
    TAEF2_TASK_CONV3X3,
    TAEF2_TASK_CONV1X1,
    TAEF2_TASK_UP2X
} taef2_task_kind_t;

typedef struct taef2_job {
    taef2_task_kind_t kind;
    const float      *x;
    const float      *w_pack;
    const float      *bias;
    const float      *res;
    float            *y;
    uint32_t          c_in;
    uint32_t          c_out;
    uint32_t          H;
    uint32_t          W;
    bool              do_relu;
    uint32_t          active_threads;
} taef2_job_t;

typedef struct taef2_pool taef2_pool_t;

typedef struct taef2_worker_arg {
    taef2_pool_t *pool;
    uint32_t      tid;
} taef2_worker_arg_t;

struct taef2_pool {
    uint32_t           n_threads; /* total threads incl. caller tid=0 (1..8) */
    bool               mutex_init;
    bool               cv_work_init;
    bool               cv_done_init;
    pthread_mutex_t    mu;
    pthread_cond_t     cv_work;
    pthread_cond_t     cv_done;
    pthread_t          threads[Q4_TAEF2_MAX_THREADS];
    taef2_worker_arg_t wargs[Q4_TAEF2_MAX_THREADS];
    float             *col_bufs[Q4_TAEF2_MAX_THREADS];
    size_t             col_cap_floats;
    uint64_t           gen;
    uint32_t           done_workers;
    bool               shutdown;
    taef2_job_t        job;
};

static void taef2_exec_slice(const taef2_job_t *j, uint32_t tid, float *col) {
    const uint32_t nt = j->active_threads;
    if (tid >= nt) return;

    if (j->kind == TAEF2_TASK_CONV3X3) {
        const uint32_t r0 = (j->H * tid) / nt;
        const uint32_t r1 = (j->H * (tid + 1u)) / nt;
        if (r0 >= r1) return;
        const uint32_t K = j->c_in * 9u;
        const size_t sp = (size_t)j->H * (size_t)j->W;
        for (uint32_t row = r0; row < r1; row++) {
            for (uint32_t x0 = 0u; x0 < j->W; x0 += Q4_TAEF2_COL_TILE_PIX) {
                uint32_t bp = j->W - x0;
                if (bp > Q4_TAEF2_COL_TILE_PIX) bp = Q4_TAEF2_COL_TILE_PIX;
                taef2_im2col_3x3_span(j->x, j->c_in, j->H, j->W, row, x0, bp, col);
                const size_t pix_off = (size_t)row * (size_t)j->W + (size_t)x0;
                taef2_gemm_packed(j->w_pack, col, j->bias, j->res, j->y, sp, pix_off,
                                  j->c_out, K, bp, j->do_relu);
            }
        }
        return;
    }

    if (j->kind == TAEF2_TASK_CONV1X1) {
        const size_t sp = (size_t)j->H * (size_t)j->W;
        const size_t n_tiles = (sp + Q4_TAEF2_COL_TILE_PIX - 1u) / Q4_TAEF2_COL_TILE_PIX;
        const size_t t0 = (n_tiles * (size_t)tid) / (size_t)nt;
        const size_t t1 = (n_tiles * (size_t)(tid + 1u)) / (size_t)nt;
        for (size_t ti = t0; ti < t1; ti++) {
            const size_t p0  = ti * Q4_TAEF2_COL_TILE_PIX;
            const size_t rem = sp - p0;
            const uint32_t bp = (rem > Q4_TAEF2_COL_TILE_PIX) ? Q4_TAEF2_COL_TILE_PIX : (uint32_t)rem;
            for (uint32_t ci = 0u; ci < j->c_in; ci++) {
                memcpy(col + (size_t)ci * bp, j->x + (size_t)ci * sp + p0, (size_t)bp * sizeof(float));
            }
            taef2_gemm_packed(j->w_pack, col, j->bias, j->res, j->y, sp, p0,
                              j->c_out, j->c_in, bp, j->do_relu);
        }
        return;
    }

    if (j->kind == TAEF2_TASK_UP2X) {
        const uint32_t c0 = (j->c_in * tid) / nt;
        const uint32_t c1 = (j->c_in * (tid + 1u)) / nt;
        if (c0 >= c1) return;
        const uint32_t H = j->H, W = j->W;
        const uint32_t oh = H * 2u, ow = W * 2u;
        const size_t ssp = (size_t)H * (size_t)W;
        const size_t dsp = (size_t)oh * (size_t)ow;
        for (uint32_t c = c0; c < c1; c++) {
            const float *sc = j->x + (size_t)c * ssp;
            float       *dc = j->y + (size_t)c * dsp;
            for (uint32_t y = 0u; y < H; y++) {
                const float *sr  = sc + (size_t)y * W;
                float       *dr0 = dc + (size_t)(y * 2u) * ow;
                float       *dr1 = dr0 + ow;
                uint32_t x = 0u;
#if defined(__aarch64__)
                for (; x + 4u <= W; x += 4u) {
                    const float32x4_t v   = vld1q_f32(sr + x);
                    const float32x4_t lo  = vzip1q_f32(v, v);
                    const float32x4_t hi  = vzip2q_f32(v, v);
                    vst1q_f32(dr0 + x * 2u,      lo);
                    vst1q_f32(dr0 + x * 2u + 4u, hi);
                    vst1q_f32(dr1 + x * 2u,      lo);
                    vst1q_f32(dr1 + x * 2u + 4u, hi);
                }
#endif
                for (; x < W; x++) {
                    const float v = sr[x];
                    dr0[x * 2u + 0u] = v;
                    dr0[x * 2u + 1u] = v;
                    dr1[x * 2u + 0u] = v;
                    dr1[x * 2u + 1u] = v;
                }
            }
        }
    }
}

static void *taef2_pool_worker_main(void *arg_p) {
    taef2_worker_arg_t *wa = (taef2_worker_arg_t *)arg_p;
    taef2_pool_t *p = wa->pool;
    const uint32_t tid = wa->tid;
    uint64_t seen_gen = 0ULL;

    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (!p->shutdown && p->gen == seen_gen) {
            pthread_cond_wait(&p->cv_work, &p->mu);
        }
        if (p->shutdown) {
            pthread_mutex_unlock(&p->mu);
            break;
        }
        seen_gen = p->gen;
        const taef2_job_t job = p->job;
        pthread_mutex_unlock(&p->mu);

        taef2_exec_slice(&job, tid, p->col_bufs[tid]);

        pthread_mutex_lock(&p->mu);
        p->done_workers++;
        if (p->done_workers == p->n_threads - 1u) {
            pthread_cond_signal(&p->cv_done);
        }
        pthread_mutex_unlock(&p->mu);
    }
    return NULL;
}

static void taef2_pool_destroy(taef2_pool_t *p) {
    if (!p) return;
    if (p->n_threads > 1u && p->mutex_init && p->cv_work_init) {
        pthread_mutex_lock(&p->mu);
        p->shutdown = true;
        pthread_cond_broadcast(&p->cv_work);
        pthread_mutex_unlock(&p->mu);
        for (uint32_t t = 1u; t < p->n_threads; t++) {
            pthread_join(p->threads[t], NULL);
        }
    }
    for (uint32_t t = 0u; t < Q4_TAEF2_MAX_THREADS; t++) {
        free(p->col_bufs[t]);
        p->col_bufs[t] = NULL;
    }
    if (p->cv_done_init) pthread_cond_destroy(&p->cv_done);
    if (p->cv_work_init) pthread_cond_destroy(&p->cv_work);
    if (p->mutex_init)   pthread_mutex_destroy(&p->mu);
    memset(p, 0, sizeof(*p));
}

static int taef2_pool_init(taef2_pool_t *p, uint32_t max_K) {
    memset(p, 0, sizeof(*p));
    const uint32_t req_nt = taef2_num_threads();
    if (!taef2_f32_dims_ok(max_K, Q4_TAEF2_COL_TILE_PIX, 1u)) {
        return Q4_IMG_ERR_OOM;
    }
    p->col_cap_floats = (size_t)max_K * (size_t)Q4_TAEF2_COL_TILE_PIX;

    /* Allocate caller scratch buffer (tid=0) first. */
    p->col_bufs[0] = (float *)malloc(p->col_cap_floats * sizeof(float));
    if (!p->col_bufs[0]) return Q4_IMG_ERR_OOM;
    p->n_threads = 1u;

    if (req_nt <= 1u) return Q4_IMG_OK;

    if (pthread_mutex_init(&p->mu, NULL) != 0) return Q4_IMG_OK;
    p->mutex_init = true;
    if (pthread_cond_init(&p->cv_work, NULL) != 0) {
        taef2_pool_destroy(p);
        /* Fallback cleanly to single-thread with tid=0 scratch. */
        p->col_bufs[0] = (float *)malloc(p->col_cap_floats * sizeof(float));
        if (!p->col_bufs[0]) return Q4_IMG_ERR_OOM;
        p->n_threads = 1u;
        return Q4_IMG_OK;
    }
    p->cv_work_init = true;
    if (pthread_cond_init(&p->cv_done, NULL) != 0) {
        taef2_pool_destroy(p);
        p->col_bufs[0] = (float *)malloc(p->col_cap_floats * sizeof(float));
        if (!p->col_bufs[0]) return Q4_IMG_ERR_OOM;
        p->n_threads = 1u;
        return Q4_IMG_OK;
    }
    p->cv_done_init = true;

    for (uint32_t t = 1u; t < req_nt; t++) {
        p->col_bufs[t] = (float *)malloc(p->col_cap_floats * sizeof(float));
        if (!p->col_bufs[t]) break;
        p->wargs[t].pool = p;
        p->wargs[t].tid  = t;
        if (pthread_create(&p->threads[t], NULL, taef2_pool_worker_main, &p->wargs[t]) != 0) {
            free(p->col_bufs[t]);
            p->col_bufs[t] = NULL;
            break;
        }
        p->n_threads = t + 1u;
    }
    return Q4_IMG_OK;
}

static void taef2_pool_dispatch(taef2_pool_t *p, const taef2_job_t *job_in) {
    taef2_job_t job = *job_in;
    if (job.active_threads == 0u || job.active_threads > p->n_threads) {
        job.active_threads = p->n_threads;
    }
    if (job.active_threads <= 1u || p->n_threads <= 1u) {
        job.active_threads = 1u;
        taef2_exec_slice(&job, 0u, p->col_bufs[0]);
        return;
    }

    pthread_mutex_lock(&p->mu);
    p->job = job;
    p->done_workers = 0u;
    p->gen++;
    pthread_cond_broadcast(&p->cv_work);
    pthread_mutex_unlock(&p->mu);

    taef2_exec_slice(&job, 0u, p->col_bufs[0]);

    pthread_mutex_lock(&p->mu);
    while (p->done_workers < p->n_threads - 1u) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    pthread_mutex_unlock(&p->mu);
}

/* =========================================================================
 * 5. Layer Dispatchers & Reusable Context Lifecycle
 * ========================================================================= */

struct q4_img_taef2_ctx {
    taef2_weights_t *w;
    taef2_pool_t     pool;
};

static void taef2_conv3x3_pad1(taef2_pool_t *pool,
                               const float *x,
                               const float *w_pack,
                               const float *bias,
                               const float *res,
                               float *y,
                               uint32_t c_in,
                               uint32_t c_out,
                               uint32_t H,
                               uint32_t W,
                               bool do_relu) {
    uint32_t nt = pool->n_threads;
    if (H < nt) nt = H;
    if ((size_t)H * (size_t)W < 256u) nt = 1u;
    if (nt == 0u) nt = 1u;

    taef2_job_t job;
    memset(&job, 0, sizeof(job));
    job.kind           = TAEF2_TASK_CONV3X3;
    job.x              = x;
    job.w_pack         = w_pack;
    job.bias           = bias;
    job.res            = res;
    job.y              = y;
    job.c_in           = c_in;
    job.c_out          = c_out;
    job.H              = H;
    job.W              = W;
    job.do_relu        = do_relu;
    job.active_threads = nt;
    taef2_pool_dispatch(pool, &job);
}

static void taef2_conv1x1(taef2_pool_t *pool,
                          const float *x,
                          const float *w_pack,
                          const float *bias,
                          const float *res,
                          float *y,
                          uint32_t c_in,
                          uint32_t c_out,
                          uint32_t H,
                          uint32_t W,
                          bool do_relu) {
    const size_t sp = (size_t)H * (size_t)W;
    const size_t n_tiles = (sp + Q4_TAEF2_COL_TILE_PIX - 1u) / Q4_TAEF2_COL_TILE_PIX;
    uint32_t nt = pool->n_threads;
    if (n_tiles < (size_t)nt) nt = (uint32_t)n_tiles;
    if (sp < 256u) nt = 1u;
    if (nt == 0u) nt = 1u;

    taef2_job_t job;
    memset(&job, 0, sizeof(job));
    job.kind           = TAEF2_TASK_CONV1X1;
    job.x              = x;
    job.w_pack         = w_pack;
    job.bias           = bias;
    job.res            = res;
    job.y              = y;
    job.c_in           = c_in;
    job.c_out          = c_out;
    job.H              = H;
    job.W              = W;
    job.do_relu        = do_relu;
    job.active_threads = nt;
    taef2_pool_dispatch(pool, &job);
}

static void taef2_upsample_nearest_2x(taef2_pool_t *pool,
                                      const float *src,
                                      float *dst,
                                      uint32_t C,
                                      uint32_t H,
                                      uint32_t W) {
    uint32_t nt = pool->n_threads;
    if (C < nt) nt = C;
    if ((size_t)C * (size_t)H * (size_t)W < 8192u) nt = 1u;
    if (nt == 0u) nt = 1u;

    taef2_job_t job;
    memset(&job, 0, sizeof(job));
    job.kind           = TAEF2_TASK_UP2X;
    job.x              = src;
    job.y              = dst;
    job.c_in           = C;
    job.H              = H;
    job.W              = W;
    job.active_threads = nt;
    taef2_pool_dispatch(pool, &job);
}

static int taef2_run_block(taef2_pool_t *pool,
                           const taef2_block_w_t *b,
                           uint32_t c_base,
                           uint32_t c_gn,
                           float gn_eps,
                           float *x_io,
                           float *tmp_a,
                           float *tmp_b,
                           uint32_t H,
                           uint32_t W) {
    if (b->has_gn) {
        if (!taef2_f32_dims_ok(c_gn, H, W)) return Q4_IMG_ERR_OOM;
        const size_t gn_elems = (size_t)c_gn * (size_t)H * (size_t)W;
        float *p0 = (float *)malloc(gn_elems * sizeof(float));
        float *p1 = (float *)malloc(gn_elems * sizeof(float));
        if (!p0 || !p1) {
            free(p0); free(p1);
            return Q4_IMG_ERR_OOM;
        }
        /* x = x + pool.3(ReLU(GroupNorm(4, 4*C, pool.0(x)))) */
        taef2_conv1x1(pool, x_io, b->p0_w, NULL, NULL, p0, c_base, c_gn, H, W, false);
        int rc = q4_img_fp32_groupnorm(p0, p1, c_gn, H, W, 4u, b->p1_w, b->p1_b, gn_eps);
        free(p0);
        if (rc != Q4_IMG_OK) { free(p1); return rc; }
        for (size_t i = 0u; i < gn_elems; i++) {
            if (p1[i] < 0.0f) p1[i] = 0.0f;
        }
        taef2_conv1x1(pool, p1, b->p3_w, NULL, x_io, tmp_a, c_gn, c_base, H, W, false);
        free(p1);
        memcpy(x_io, tmp_a, (size_t)c_base * (size_t)H * (size_t)W * sizeof(float));
    }

    /* fuse(conv4(ReLU(conv2(ReLU(conv0(x))))) + x) */
    taef2_conv3x3_pad1(pool, x_io,  b->c0_w, b->c0_b, NULL, tmp_a, c_base, c_base, H, W, true);
    taef2_conv3x3_pad1(pool, tmp_a, b->c2_w, b->c2_b, NULL, tmp_b, c_base, c_base, H, W, true);
    taef2_conv3x3_pad1(pool, tmp_b, b->c4_w, b->c4_b, x_io, tmp_a, c_base, c_base, H, W, true);
    memcpy(x_io, tmp_a, (size_t)c_base * (size_t)H * (size_t)W * sizeof(float));
    return Q4_IMG_OK;
}

int q4_img_taef2_ctx_create(const q4_img_file_t *taef2_file,
                            q4_img_taef2_ctx_t **out_ctx) {
    if (out_ctx) *out_ctx = NULL;
    if (!taef2_file || !out_ctx) return Q4_IMG_ERR_ARG;

    taef2_weights_t *w = NULL;
    int rc = taef2_weights_load(taef2_file, &w);
    if (rc != Q4_IMG_OK) return rc;

    q4_img_taef2_ctx_t *ctx = (q4_img_taef2_ctx_t *)calloc(1u, sizeof(*ctx));
    if (!ctx) {
        taef2_weights_free(w);
        return Q4_IMG_ERR_OOM;
    }
    ctx->w = w;

    uint32_t max_K = w->c_base * 9u;
    if (w->c_lat * 9u > max_K) max_K = w->c_lat * 9u;
    if (w->c_gn > max_K)       max_K = w->c_gn;

    rc = taef2_pool_init(&ctx->pool, max_K);
    if (rc != Q4_IMG_OK) {
        taef2_weights_free(ctx->w);
        free(ctx);
        return rc;
    }
    *out_ctx = ctx;
    return Q4_IMG_OK;
}

void q4_img_taef2_ctx_destroy(q4_img_taef2_ctx_t *ctx) {
    if (!ctx) return;
    taef2_pool_destroy(&ctx->pool);
    taef2_weights_free(ctx->w);
    free(ctx);
}

/* =========================================================================
 * 6. Public TAEF2 Decode APIs (Reusable Context + Stateless Wrappers)
 * ========================================================================= */

int q4_img_taef2_ctx_decode_rgb_f32(q4_img_taef2_ctx_t *ctx,
                                    const float *lat32_chw,
                                    uint32_t h_lat,
                                    uint32_t w_lat,
                                    float *out_rgb_f32) {
    if (!ctx || !ctx->w || !lat32_chw || !out_rgb_f32 ||
        h_lat == 0u || w_lat == 0u ||
        h_lat > Q4_TAEF2_MAX_LAT_DIM || w_lat > Q4_TAEF2_MAX_LAT_DIM ||
        (uint64_t)h_lat * 8ULL > Q4_TAEF2_MAX_OUT_DIM ||
        (uint64_t)w_lat * 8ULL > Q4_TAEF2_MAX_OUT_DIM) {
        return Q4_IMG_ERR_ARG;
    }

    const taef2_weights_t *w = ctx->w;
    taef2_pool_t *pool = &ctx->pool;
    const uint32_t C = w->c_base;
    uint32_t H = h_lat, W = w_lat;
    const uint32_t final_H = h_lat * 8u;
    const uint32_t final_W = w_lat * 8u;
    if (!taef2_f32_dims_ok(w->c_lat, H, W) ||
        !taef2_f32_dims_ok(C, final_H, final_W)) {
        return Q4_IMG_ERR_OOM;
    }

    /* Step 0: Clamp(x) = tanh(x / 3.0f) * 3.0f */
    const size_t lat_elems = (size_t)w->c_lat * (size_t)H * (size_t)W;
    float *clamped = (float *)malloc(lat_elems * sizeof(float));
    if (!clamped) return Q4_IMG_ERR_OOM;
    for (size_t i = 0u; i < lat_elems; i++) {
        clamped[i] = tanhf(lat32_chw[i] * (1.0f / 3.0f)) * 3.0f;
    }

    /* Step 1: conv_in (32 -> C, 3x3) + ReLU */
    float *cur   = (float *)malloc((size_t)C * (size_t)H * (size_t)W * sizeof(float));
    float *tmp_a = (float *)malloc((size_t)C * (size_t)H * (size_t)W * sizeof(float));
    float *tmp_b = (float *)malloc((size_t)C * (size_t)H * (size_t)W * sizeof(float));
    if (!cur || !tmp_a || !tmp_b) {
        free(clamped); free(cur); free(tmp_a); free(tmp_b);
        return Q4_IMG_ERR_OOM;
    }

    int rc = Q4_IMG_OK;
    taef2_conv3x3_pad1(pool, clamped, w->in_w, w->in_b, NULL, cur, w->c_lat, C, H, W, true);
    free(clamped);
    clamped = NULL;

    /* Stage 0: 3 midblocks with GroupNorm(4, 4*C) */
    for (uint32_t b = 0u; b < 3u; b++) {
        rc = taef2_run_block(pool, &w->mid_b[b], C, w->c_gn, w->gn_eps, cur, tmp_a, tmp_b, H, W);
        if (rc != Q4_IMG_OK) goto cleanup;
    }

    /* 3 upsampling stages (2x each -> 8x total) */
    const float *up_ws[3] = { w->up0_w, w->up1_w, w->up2_w };
    const taef2_block_w_t *stage_bs[3] = { w->s1_b, w->s2_b, &w->s3_b };
    const uint32_t stage_n[3] = { 3u, 3u, 1u };

    for (uint32_t s = 0u; s < 3u; s++) {
        free(tmp_a); tmp_a = NULL;
        free(tmp_b); tmp_b = NULL;

        const uint32_t nH = H * 2u;
        const uint32_t nW = W * 2u;
        const size_t nbytes = (size_t)C * (size_t)nH * (size_t)nW * sizeof(float);
        float *up_buf = (float *)malloc(nbytes);
        if (!up_buf) { rc = Q4_IMG_ERR_OOM; goto cleanup; }
        taef2_upsample_nearest_2x(pool, cur, up_buf, C, H, W);
        free(cur); cur = NULL;

        cur = (float *)malloc(nbytes);
        if (!cur) { free(up_buf); rc = Q4_IMG_ERR_OOM; goto cleanup; }
        taef2_conv3x3_pad1(pool, up_buf, up_ws[s], NULL, NULL, cur, C, C, nH, nW, false);
        free(up_buf);

        H = nH;
        W = nW;
        tmp_a = (float *)malloc(nbytes);
        tmp_b = (float *)malloc(nbytes);
        if (!tmp_a || !tmp_b) { rc = Q4_IMG_ERR_OOM; goto cleanup; }

        for (uint32_t b = 0u; b < stage_n[s]; b++) {
            rc = taef2_run_block(pool, &stage_bs[s][b], C, w->c_gn, w->gn_eps, cur, tmp_a, tmp_b, H, W);
            if (rc != Q4_IMG_OK) goto cleanup;
        }
    }

    free(tmp_a); tmp_a = NULL;
    free(tmp_b); tmp_b = NULL;

    /* Final conv_out (C -> 3 RGB, 3x3, bias, no activation) */
    taef2_conv3x3_pad1(pool, cur, w->out_w, w->out_b, NULL, out_rgb_f32, C, 3u, H, W, false);

cleanup:
    free(cur);
    free(tmp_a);
    free(tmp_b);
    return rc;
}

int q4_img_taef2_decode_rgb_f32(const q4_img_file_t *taef2_file,
                                const float *lat32_chw,
                                uint32_t h_lat,
                                uint32_t w_lat,
                                float *out_rgb_f32) {
    if (!taef2_file || !lat32_chw || !out_rgb_f32 ||
        h_lat == 0u || w_lat == 0u ||
        h_lat > Q4_TAEF2_MAX_LAT_DIM || w_lat > Q4_TAEF2_MAX_LAT_DIM ||
        (uint64_t)h_lat * 8ULL > Q4_TAEF2_MAX_OUT_DIM ||
        (uint64_t)w_lat * 8ULL > Q4_TAEF2_MAX_OUT_DIM) {
        return Q4_IMG_ERR_ARG;
    }
    q4_img_taef2_ctx_t *ctx = NULL;
    int rc = q4_img_taef2_ctx_create(taef2_file, &ctx);
    if (rc != Q4_IMG_OK) return rc;
    rc = q4_img_taef2_ctx_decode_rgb_f32(ctx, lat32_chw, h_lat, w_lat, out_rgb_f32);
    q4_img_taef2_ctx_destroy(ctx);
    return rc;
}

static inline uint8_t taef2_f01_to_u8(float v) {
    if (!(v == v) || v <= 0.0f) return 0u;
    if (v >= 1.0f) return 255u;
    int iv = (int)(v * 255.0f + 0.5f);
    if (iv < 0) iv = 0;
    if (iv > 255) iv = 255;
    return (uint8_t)iv;
}

static void taef2_box_downscale_chw_to_hwc_u8(const float *rgb_chw,
                                              uint32_t src_w,
                                              uint32_t src_h,
                                              uint8_t *dst_hwc,
                                              uint32_t dst_w,
                                              uint32_t dst_h) {
    const size_t ssp = (size_t)src_w * (size_t)src_h;
    const float *sr = rgb_chw + 0u * ssp;
    const float *sg = rgb_chw + 1u * ssp;
    const float *sb = rgb_chw + 2u * ssp;
    const double sy_scale = (double)src_h / (double)dst_h;
    const double sx_scale = (double)src_w / (double)dst_w;

    for (uint32_t dy = 0u; dy < dst_h; dy++) {
        const double y0f = (double)dy * sy_scale;
        const double y1f = (double)(dy + 1u) * sy_scale;
        uint32_t iy0 = (uint32_t)floor(y0f);
        uint32_t iy1 = (uint32_t)ceil(y1f);
        if (iy1 > src_h) iy1 = src_h;
        if (iy1 <= iy0) iy1 = iy0 + 1u;

        for (uint32_t dx = 0u; dx < dst_w; dx++) {
            const double x0f = (double)dx * sx_scale;
            const double x1f = (double)(dx + 1u) * sx_scale;
            uint32_t ix0 = (uint32_t)floor(x0f);
            uint32_t ix1 = (uint32_t)ceil(x1f);
            if (ix1 > src_w) ix1 = src_w;
            if (ix1 <= ix0) ix1 = ix0 + 1u;

            double acc_r = 0.0, acc_g = 0.0, acc_b = 0.0, w_sum = 0.0;
            for (uint32_t sy = iy0; sy < iy1; sy++) {
                double wy = fmin((double)(sy + 1u), y1f) - fmax((double)sy, y0f);
                if (wy <= 0.0) continue;
                const size_t row_off = (size_t)sy * (size_t)src_w;
                for (uint32_t sx = ix0; sx < ix1; sx++) {
                    double wx = fmin((double)(sx + 1u), x1f) - fmax((double)sx, x0f);
                    if (wx <= 0.0) continue;
                    const double wt = wy * wx;
                    const size_t idx = row_off + (size_t)sx;
                    float rv = sr[idx], gv = sg[idx], bv = sb[idx];
                    if (!(rv == rv)) rv = 0.0f; else if (rv < 0.0f) rv = 0.0f; else if (rv > 1.0f) rv = 1.0f;
                    if (!(gv == gv)) gv = 0.0f; else if (gv < 0.0f) gv = 0.0f; else if (gv > 1.0f) gv = 1.0f;
                    if (!(bv == bv)) bv = 0.0f; else if (bv < 0.0f) bv = 0.0f; else if (bv > 1.0f) bv = 1.0f;
                    acc_r += (double)rv * wt;
                    acc_g += (double)gv * wt;
                    acc_b += (double)bv * wt;
                    w_sum += wt;
                }
            }
            const double inv = (w_sum > 1e-12) ? (1.0 / w_sum) : 1.0;
            const size_t oidx = ((size_t)dy * (size_t)dst_w + (size_t)dx) * 3u;
            dst_hwc[oidx + 0u] = taef2_f01_to_u8((float)(acc_r * inv));
            dst_hwc[oidx + 1u] = taef2_f01_to_u8((float)(acc_g * inv));
            dst_hwc[oidx + 2u] = taef2_f01_to_u8((float)(acc_b * inv));
        }
    }
}

static void taef2_unpatchify_2x2_identity(const float *x_128,
                                          uint32_t h,
                                          uint32_t w,
                                          float *out_32) {
    const size_t   in_sp  = (size_t)h * (size_t)w;
    const uint32_t oh     = h * 2u;
    const uint32_t ow     = w * 2u;
    const size_t   out_sp = (size_t)oh * (size_t)ow;
    for (uint32_t oc = 0u; oc < 32u; oc++) {
        float *dst = out_32 + (size_t)oc * out_sp;
        for (uint32_t py = 0u; py < 2u; py++) {
            for (uint32_t px = 0u; px < 2u; px++) {
                const uint32_t ic = oc * 4u + py * 2u + px;
                const float *src = x_128 + (size_t)ic * in_sp;
                for (uint32_t y = 0u; y < h; y++) {
                    for (uint32_t x = 0u; x < w; x++) {
                        dst[(size_t)(y * 2u + py) * ow + (size_t)(x * 2u + px)] = src[(size_t)y * w + x];
                    }
                }
            }
        }
    }
}

int q4_img_taef2_ctx_decode_flux2_latent_rgb_u8(q4_img_taef2_ctx_t *ctx,
                                                const q4_img_file_t *flux2_vae_bn_opt,
                                                const float *latents_chw,
                                                uint32_t h_lat,
                                                uint32_t w_lat,
                                                bool apply_bn_unpatchify,
                                                uint32_t max_side_px,
                                                uint8_t **out_rgb_u8,
                                                uint32_t *out_w,
                                                uint32_t *out_h) {
    if (out_rgb_u8) *out_rgb_u8 = NULL;
    if (out_w)      *out_w      = 0u;
    if (out_h)      *out_h      = 0u;
    if (!ctx || !ctx->w || !latents_chw || !out_rgb_u8 || !out_w || !out_h ||
        h_lat == 0u || w_lat == 0u) {
        return Q4_IMG_ERR_ARG;
    }

    const uint32_t max_in = apply_bn_unpatchify ? (Q4_TAEF2_MAX_OUT_DIM / 16u)
                                                : (Q4_TAEF2_MAX_OUT_DIM / 8u);
    if (h_lat > max_in || w_lat > max_in) return Q4_IMG_ERR_ARG;

    if (apply_bn_unpatchify && flux2_vae_bn_opt != NULL &&
        (flux2_vae_bn_opt->vae_bn_mean != NULL || flux2_vae_bn_opt->vae_bn_var != NULL) &&
        flux2_vae_bn_opt->hdr.vae_bn_channels < 128u) {
        return Q4_IMG_ERR_FORMAT;
    }

    const uint32_t dec_h = apply_bn_unpatchify ? (h_lat * 2u) : h_lat;
    const uint32_t dec_w = apply_bn_unpatchify ? (w_lat * 2u) : w_lat;
    const uint32_t raw_h = dec_h * 8u;
    const uint32_t raw_w = dec_w * 8u;

    if (!taef2_f32_dims_ok(32u, dec_h, dec_w) ||
        !taef2_f32_dims_ok(3u, raw_h, raw_w)) {
        return Q4_IMG_ERR_OOM;
    }

    const float *z32_ptr = latents_chw;
    float *z32_buf = NULL;
    if (apply_bn_unpatchify) {
        z32_buf = (float *)malloc((size_t)32u * (size_t)dec_h * (size_t)dec_w * sizeof(float));
        if (!z32_buf) return Q4_IMG_ERR_OOM;
        if (flux2_vae_bn_opt != NULL &&
            (flux2_vae_bn_opt->vae_bn_mean != NULL || flux2_vae_bn_opt->vae_bn_var != NULL)) {
            int brc = q4_img_flux2_bn_unpatchify(latents_chw,
                                                 flux2_vae_bn_opt->vae_bn_mean,
                                                 flux2_vae_bn_opt->vae_bn_var,
                                                 1e-4f, h_lat, w_lat, z32_buf);
            if (brc != Q4_IMG_OK) { free(z32_buf); return brc; }
        } else {
            /* Official madebyollin/taef2 DiffusersTAEF2Wrapper: identity BN (mean=0, var=1, eps=0) */
            taef2_unpatchify_2x2_identity(latents_chw, h_lat, w_lat, z32_buf);
        }
        z32_ptr = z32_buf;
    }

    const size_t raw_sp = (size_t)raw_h * (size_t)raw_w;
    float *rgb_f32 = (float *)malloc(3u * raw_sp * sizeof(float));
    if (!rgb_f32) {
        free(z32_buf);
        return Q4_IMG_ERR_OOM;
    }

    int rc = q4_img_taef2_ctx_decode_rgb_f32(ctx, z32_ptr, dec_h, dec_w, rgb_f32);
    free(z32_buf);
    if (rc != Q4_IMG_OK) {
        free(rgb_f32);
        return rc;
    }

    uint32_t dst_w = raw_w;
    uint32_t dst_h = raw_h;
    if (max_side_px > 0u && (raw_w > max_side_px || raw_h > max_side_px)) {
        if (raw_w >= raw_h) {
            dst_w = max_side_px;
            dst_h = (uint32_t)(((uint64_t)raw_h * (uint64_t)max_side_px + (uint64_t)(raw_w / 2u)) / (uint64_t)raw_w);
            if (dst_h == 0u) dst_h = 1u;
        } else {
            dst_h = max_side_px;
            dst_w = (uint32_t)(((uint64_t)raw_w * (uint64_t)max_side_px + (uint64_t)(raw_h / 2u)) / (uint64_t)raw_h);
            if (dst_w == 0u) dst_w = 1u;
        }
    }

    const size_t dst_npix = (size_t)dst_w * (size_t)dst_h;
    if (dst_npix > SIZE_MAX / 3u) {
        free(rgb_f32);
        return Q4_IMG_ERR_OOM;
    }
    uint8_t *rgb_u8 = (uint8_t *)malloc(dst_npix * 3u);
    if (!rgb_u8) {
        free(rgb_f32);
        return Q4_IMG_ERR_OOM;
    }

    if (dst_w == raw_w && dst_h == raw_h) {
        const float *sr = rgb_f32 + 0u * raw_sp;
        const float *sg = rgb_f32 + 1u * raw_sp;
        const float *sb = rgb_f32 + 2u * raw_sp;
        for (size_t i = 0u; i < raw_sp; i++) {
            rgb_u8[i * 3u + 0u] = taef2_f01_to_u8(sr[i]);
            rgb_u8[i * 3u + 1u] = taef2_f01_to_u8(sg[i]);
            rgb_u8[i * 3u + 2u] = taef2_f01_to_u8(sb[i]);
        }
    } else {
        taef2_box_downscale_chw_to_hwc_u8(rgb_f32, raw_w, raw_h, rgb_u8, dst_w, dst_h);
    }

    free(rgb_f32);
    *out_rgb_u8 = rgb_u8;
    *out_w      = dst_w;
    *out_h      = dst_h;
    return Q4_IMG_OK;
}

int q4_img_taef2_decode_flux2_latent_rgb_u8(const q4_img_file_t *taef2_file,
                                            const q4_img_file_t *flux2_vae_bn_opt,
                                            const float *latents_chw,
                                            uint32_t h_lat,
                                            uint32_t w_lat,
                                            bool apply_bn_unpatchify,
                                            uint32_t max_side_px,
                                            uint8_t **out_rgb_u8,
                                            uint32_t *out_w,
                                            uint32_t *out_h) {
    if (out_rgb_u8) *out_rgb_u8 = NULL;
    if (out_w)      *out_w      = 0u;
    if (out_h)      *out_h      = 0u;
    if (!taef2_file || !latents_chw || !out_rgb_u8 || !out_w || !out_h ||
        h_lat == 0u || w_lat == 0u) {
        return Q4_IMG_ERR_ARG;
    }
    if (!q4_img_taef2_file_valid(taef2_file)) return Q4_IMG_ERR_FORMAT;

    q4_img_taef2_ctx_t *ctx = NULL;
    int rc = q4_img_taef2_ctx_create(taef2_file, &ctx);
    if (rc != Q4_IMG_OK) return rc;
    rc = q4_img_taef2_ctx_decode_flux2_latent_rgb_u8(ctx, flux2_vae_bn_opt, latents_chw,
                                                     h_lat, w_lat, apply_bn_unpatchify,
                                                     max_side_px, out_rgb_u8, out_w, out_h);
    q4_img_taef2_ctx_destroy(ctx);
    return rc;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
