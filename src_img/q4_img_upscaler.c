/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_upscaler.c — Clean-Room Pure ISO C11 Super-Resolution Upscaler
 *                     with Host Feathered Tiling & Streaming Row-Strip Blend.
 *
 * Supports:
 *   - Q4_IMG_ARCH_SR_QUICKSRNET_L (30): Qualcomm AI Hub QuickSRNetLarge 4x (BSD-3-Clause, DIV2K)
 *
 * Zero external / ONNX Runtime dependencies. Base ARMv8.0-A NEON guard matches
 * src_img/q4_img_vae.c. All geometry, allocation, and tile bounds are overflow-checked.
 */

#define _GNU_SOURCE
#include "q4_img_upscaler.h"

#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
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

#define Q4_SR_MAX_PIXELS       64000000ULL
#define Q4_SR_MAX_CH           512u
#define Q4_SR_MAX_LAYERS       128u
#define Q4_SR_MAX_TILE_PX      1024u
#define Q4_SR_COL_TILE_PIX     256u

typedef enum sr_act_e {
    SR_ACT_NONE         = 0,
    SR_ACT_HARDTANH_0_1 = 1
} sr_act_t;

/* =========================================================================
 * 1. Overflow-Safe Geometry & Dtype Helpers
 * ========================================================================= */

static void sr_set_err(char *buf, size_t cap, const char *msg) {
    if (buf && cap > 0u) {
        snprintf(buf, cap, "%s", msg ? msg : "");
    }
}

static bool sr_f32_dims_ok(size_t a, size_t b, size_t c) {
    if (a == 0u || b == 0u || c == 0u) return false;
    if (a > SIZE_MAX / b) return false;
    const size_t ab = a * b;
    if (ab > SIZE_MAX / c) return false;
    return (ab * c) <= (SIZE_MAX / sizeof(float));
}

static inline float sr_fp16_to_f32(uint16_t h) {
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

static uint32_t sr_num_threads(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1L) return 1u;
    if (n > 8L) return 8u;
    return (uint32_t)n;
}

static bool sr_qtype_supported(uint16_t qtype) {
    return (qtype == (uint16_t)Q4_QT_BF16 ||
            qtype == (uint16_t)Q4_QT_F16 ||
            qtype == (uint16_t)Q4_QT_F32);
}

static uint64_t sr_qtype_bpe(uint16_t qtype) {
    return (qtype == (uint16_t)Q4_QT_F32) ? 4ULL : 2ULL;
}

static bool sr_td_is_1d(const q4_img_file_t *f, uint32_t idx, uint32_t len) {
    if (!f || idx >= f->tensor_count) return false;
    const q4_img_tensor_desc_t *td = &f->tensors[idx];
    if (td->role_id != (uint32_t)Q4_IMG_ROLE_SR_GENERIC ||
        !sr_qtype_supported(td->qtype)) {
        return false;
    }
    return (td->dims[0] == len && td->dims[1] == 0u &&
            td->dims[2] == 0u && td->dims[3] == 0u &&
            td->byte_size == (uint64_t)len * sr_qtype_bpe(td->qtype));
}

static bool sr_td_is_conv(const q4_img_file_t *f, uint32_t idx,
                          uint32_t co, uint32_t ci, uint32_t kh, uint32_t kw) {
    if (!f || idx >= f->tensor_count) return false;
    const q4_img_tensor_desc_t *td = &f->tensors[idx];
    if (td->role_id != (uint32_t)Q4_IMG_ROLE_SR_GENERIC ||
        !sr_qtype_supported(td->qtype)) {
        return false;
    }
    const uint64_t elems = (uint64_t)co * (uint64_t)ci * (uint64_t)kh * (uint64_t)kw;
    return (td->dims[0] == co && td->dims[1] == ci &&
            td->dims[2] == kh && td->dims[3] == kw &&
            td->byte_size == elems * sr_qtype_bpe(td->qtype));
}

/* =========================================================================
 * 2. Fail-Closed Structural Validation (QuickSRNetLarge)
 * ========================================================================= */

typedef struct sr_parsed_meta {
    uint32_t arch_id;
    uint32_t num_feat;
    uint32_t num_body_convs; /* excludes initial conv0 and final conv_last */
    uint32_t scale_factor;
    bool     has_anchor;
} sr_parsed_meta_t;

static bool sr_parse_meta(const q4_img_file_t *f, sr_parsed_meta_t *out) {
    if (!f || !f->tensors || f->tensor_count < 4u || !out) return false;
    memset(out, 0, sizeof(*out));
    if (f->hdr.component_kind != (uint32_t)Q4_IMG_COMP_UPSCALER) return false;

    const uint32_t arch = f->hdr.arch_id;
    const uint32_t feat = f->hdr.hidden_size;
    const uint32_t n_b  = f->hdr.n_single_layers;
    const uint32_t sf   = f->hdr.default_steps;
    if (feat == 0u || feat > Q4_SR_MAX_CH || n_b > Q4_SR_MAX_LAYERS || sf < 2u || sf > 8u) {
        return false;
    }
    const uint32_t out_ch = 3u * sf * sf;

    if (arch == (uint32_t)Q4_IMG_ARCH_SR_QUICKSRNET_L) {
        const bool has_anchor = (f->hdr.n_double_layers != 0u);
        const uint32_t expect = 2u * (1u + n_b) + 2u + (has_anchor ? 2u : 0u);
        if (f->tensor_count != expect) return false;

        if (!sr_td_is_conv(f, 0u, feat, 3u, 3u, 3u) || !sr_td_is_1d(f, 1u, feat)) return false;
        for (uint32_t i = 1u; i <= n_b; i++) {
            if (!sr_td_is_conv(f, 2u * i, feat, feat, 3u, 3u) ||
                !sr_td_is_1d  (f, 2u * i + 1u, feat)) {
                return false;
            }
        }
        const uint32_t last_idx = 2u * (1u + n_b);
        if (!sr_td_is_conv(f, last_idx, out_ch, feat, 3u, 3u) ||
            !sr_td_is_1d  (f, last_idx + 1u, out_ch)) {
            return false;
        }
        if (has_anchor) {
            if (!sr_td_is_conv(f, last_idx + 2u, out_ch, 3u, 1u, 1u) ||
                !sr_td_is_1d  (f, last_idx + 3u, out_ch)) {
                return false;
            }
        }
        out->arch_id        = arch;
        out->num_feat       = feat;
        out->num_body_convs = n_b;
        out->scale_factor   = sf;
        out->has_anchor     = has_anchor;
        return true;
    }

    return false;
}

bool q4_img_upscaler_file_valid(const q4_img_file_t *f) {
    sr_parsed_meta_t m;
    return sr_parse_meta(f, &m);
}

/* =========================================================================
 * 3. Weight Loader (BF16 / F16 / F32 -> FP32)
 * ========================================================================= */

static int sr_load_tensor_f32(const q4_img_file_t *f, uint32_t idx, float **out_f32) {
    *out_f32 = NULL;
    if (!f || idx >= f->tensor_count) return Q4_IMG_ERR_FORMAT;
    const q4_img_tensor_desc_t *td = &f->tensors[idx];
    const uint64_t bpe = sr_qtype_bpe(td->qtype);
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
            for (size_t i = 0u; i < elems; i++) dst[i] = sr_fp16_to_f32(raw[i]);
        }
        free(raw);
    }
    *out_f32 = dst;
    return Q4_IMG_OK;
}

typedef struct sr_layer_w {
    float *w;
    float *b;
} sr_layer_w_t;

typedef struct sr_model {
    sr_parsed_meta_t meta;
    uint32_t         n_trunk; /* 1 + num_body_convs */
    sr_layer_w_t    *trunk;
    float           *last_w;
    float           *last_b;
    float           *anc_w;
    float           *anc_b;
} sr_model_t;

static void sr_model_free(sr_model_t *m) {
    if (!m) return;
    if (m->trunk) {
        for (uint32_t i = 0u; i < m->n_trunk; i++) {
            free(m->trunk[i].w);
            free(m->trunk[i].b);
        }
        free(m->trunk);
    }
    free(m->last_w); free(m->last_b);
    free(m->anc_w);  free(m->anc_b);
    free(m);
}

static int sr_model_load(const q4_img_file_t *f, sr_model_t **out_m) {
    *out_m = NULL;
    sr_parsed_meta_t meta;
    if (!sr_parse_meta(f, &meta)) return Q4_IMG_ERR_FORMAT;

    sr_model_t *m = (sr_model_t *)calloc(1u, sizeof(*m));
    if (!m) return Q4_IMG_ERR_OOM;
    m->meta    = meta;
    m->n_trunk = 1u + meta.num_body_convs;
    m->trunk   = (sr_layer_w_t *)calloc((size_t)m->n_trunk, sizeof(sr_layer_w_t));
    if (!m->trunk) { sr_model_free(m); return Q4_IMG_ERR_OOM; }

    int rc = Q4_IMG_OK;
    for (uint32_t i = 0u; i < m->n_trunk; i++) {
        if ((rc = sr_load_tensor_f32(f, 2u * i + 0u, &m->trunk[i].w)) != Q4_IMG_OK ||
            (rc = sr_load_tensor_f32(f, 2u * i + 1u, &m->trunk[i].b)) != Q4_IMG_OK) {
            goto fail;
        }
    }
    const uint32_t last_idx = 2u * m->n_trunk;
    if ((rc = sr_load_tensor_f32(f, last_idx + 0u, &m->last_w)) != Q4_IMG_OK ||
        (rc = sr_load_tensor_f32(f, last_idx + 1u, &m->last_b)) != Q4_IMG_OK) {
        goto fail;
    }
    if (meta.has_anchor) {
        if ((rc = sr_load_tensor_f32(f, last_idx + 2u, &m->anc_w)) != Q4_IMG_OK ||
            (rc = sr_load_tensor_f32(f, last_idx + 3u, &m->anc_b)) != Q4_IMG_OK) {
            goto fail;
        }
    }

    *out_m = m;
    return Q4_IMG_OK;

fail:
    sr_model_free(m);
    return rc;
}

/* =========================================================================
 * 4. Multi-Threaded K-Major Blocked Conv2D (Hardtanh Fused)
 * ========================================================================= */

static inline float sr_apply_act(float v, sr_act_t act) {
    if (act == SR_ACT_HARDTANH_0_1) {
        if (v < 0.0f) return 0.0f;
        if (v > 1.0f) return 1.0f;
        return v;
    }
    return v;
}

static void sr_gemm_4x_k_major(const float *W,
                               const float *col,
                               const float *bias,
                               float *out_base,
                               size_t out_ch_stride,
                               size_t pix_off,
                               uint32_t c_out,
                               uint32_t K,
                               uint32_t bp,
                               sr_act_t act) {
    uint32_t co = 0u;
    for (; co + 4u <= c_out; co += 4u) {
        const float *w0 = W + (size_t)(co + 0u) * K;
        const float *w1 = W + (size_t)(co + 1u) * K;
        const float *w2 = W + (size_t)(co + 2u) * K;
        const float *w3 = W + (size_t)(co + 3u) * K;
        const float b0 = bias ? bias[co + 0u] : 0.0f;
        const float b1 = bias ? bias[co + 1u] : 0.0f;
        const float b2 = bias ? bias[co + 2u] : 0.0f;
        const float b3 = bias ? bias[co + 3u] : 0.0f;
        float *y0 = out_base + (size_t)(co + 0u) * out_ch_stride + pix_off;
        float *y1 = out_base + (size_t)(co + 1u) * out_ch_stride + pix_off;
        float *y2 = out_base + (size_t)(co + 2u) * out_ch_stride + pix_off;
        float *y3 = out_base + (size_t)(co + 3u) * out_ch_stride + pix_off;

        uint32_t p = 0u;
#if defined(__aarch64__)
        for (; p + 4u <= bp; p += 4u) {
            float32x4_t a0 = vdupq_n_f32(b0);
            float32x4_t a1 = vdupq_n_f32(b1);
            float32x4_t a2 = vdupq_n_f32(b2);
            float32x4_t a3 = vdupq_n_f32(b3);
            for (uint32_t k = 0u; k < K; k++) {
                float32x4_t xv = vld1q_f32(col + (size_t)k * bp + p);
                a0 = vmlaq_n_f32(a0, xv, w0[k]);
                a1 = vmlaq_n_f32(a1, xv, w1[k]);
                a2 = vmlaq_n_f32(a2, xv, w2[k]);
                a3 = vmlaq_n_f32(a3, xv, w3[k]);
            }
            if (act == SR_ACT_HARDTANH_0_1) {
                float32x4_t zv = vdupq_n_f32(0.0f);
                float32x4_t ov = vdupq_n_f32(1.0f);
                a0 = vminq_f32(vmaxq_f32(a0, zv), ov);
                a1 = vminq_f32(vmaxq_f32(a1, zv), ov);
                a2 = vminq_f32(vmaxq_f32(a2, zv), ov);
                a3 = vminq_f32(vmaxq_f32(a3, zv), ov);
            }
            vst1q_f32(y0 + p, a0);
            vst1q_f32(y1 + p, a1);
            vst1q_f32(y2 + p, a2);
            vst1q_f32(y3 + p, a3);
        }
#else
        for (; p + 8u <= bp; p += 8u) {
            float a0[8], a1[8], a2[8], a3[8];
            for (uint32_t j = 0u; j < 8u; j++) {
                a0[j] = b0; a1[j] = b1; a2[j] = b2; a3[j] = b3;
            }
            for (uint32_t k = 0u; k < K; k++) {
                const float *xk = col + (size_t)k * bp + p;
                const float f0 = w0[k], f1 = w1[k], f2 = w2[k], f3 = w3[k];
                for (uint32_t j = 0u; j < 8u; j++) {
                    const float xv = xk[j];
                    a0[j] += f0 * xv;
                    a1[j] += f1 * xv;
                    a2[j] += f2 * xv;
                    a3[j] += f3 * xv;
                }
            }
            if (act == SR_ACT_HARDTANH_0_1) {
                for (uint32_t j = 0u; j < 8u; j++) {
                    a0[j] = (a0[j] < 0.0f) ? 0.0f : ((a0[j] > 1.0f) ? 1.0f : a0[j]);
                    a1[j] = (a1[j] < 0.0f) ? 0.0f : ((a1[j] > 1.0f) ? 1.0f : a1[j]);
                    a2[j] = (a2[j] < 0.0f) ? 0.0f : ((a2[j] > 1.0f) ? 1.0f : a2[j]);
                    a3[j] = (a3[j] < 0.0f) ? 0.0f : ((a3[j] > 1.0f) ? 1.0f : a3[j]);
                }
            }
            memcpy(y0 + p, a0, 8u * sizeof(float));
            memcpy(y1 + p, a1, 8u * sizeof(float));
            memcpy(y2 + p, a2, 8u * sizeof(float));
            memcpy(y3 + p, a3, 8u * sizeof(float));
        }
#endif
        for (; p < bp; p++) {
            float v0 = b0, v1 = b1, v2 = b2, v3 = b3;
            for (uint32_t k = 0u; k < K; k++) {
                const float xv = col[(size_t)k * bp + p];
                v0 += w0[k] * xv;
                v1 += w1[k] * xv;
                v2 += w2[k] * xv;
                v3 += w3[k] * xv;
            }
            y0[p] = sr_apply_act(v0, act);
            y1[p] = sr_apply_act(v1, act);
            y2[p] = sr_apply_act(v2, act);
            y3[p] = sr_apply_act(v3, act);
        }
    }

    for (; co < c_out; co++) {
        const float *wk = W + (size_t)co * K;
        const float bv  = bias ? bias[co] : 0.0f;
        float *yo       = out_base + (size_t)co * out_ch_stride + pix_off;
        for (uint32_t p = 0u; p < bp; p++) {
            float v = bv;
            for (uint32_t k = 0u; k < K; k++) v += wk[k] * col[(size_t)k * bp + p];
            yo[p] = sr_apply_act(v, act);
        }
    }
}

typedef struct sr_conv3_job {
    const float *x;
    const float *w;
    const float *bias;
    float       *y;
    uint32_t     c_in;
    uint32_t     c_out;
    uint32_t     H;
    uint32_t     W;
    sr_act_t     act;
    uint32_t     n_threads;
} sr_conv3_job_t;

typedef struct sr_conv3_arg {
    const sr_conv3_job_t *job;
    uint32_t              tid;
    int                   rc;
} sr_conv3_arg_t;

static void sr_im2col_3x3_span(const float *x,
                               uint32_t c_in,
                               uint32_t H,
                               uint32_t W,
                               uint32_t y_row,
                               uint32_t x0,
                               uint32_t bp,
                               float *col) {
    const size_t sp = (size_t)H * (size_t)W;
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

static void *sr_conv3_worker(void *arg_p) {
    sr_conv3_arg_t *a = (sr_conv3_arg_t *)arg_p;
    const sr_conv3_job_t *j = a->job;
    const uint32_t r0 = (j->H * a->tid) / j->n_threads;
    const uint32_t r1 = (j->H * (a->tid + 1u)) / j->n_threads;
    a->rc = Q4_IMG_OK;
    if (r0 >= r1) return NULL;

    const uint32_t K = j->c_in * 9u;
    const uint32_t max_bp = (j->W < Q4_SR_COL_TILE_PIX) ? j->W : Q4_SR_COL_TILE_PIX;
    float *col = (float *)malloc((size_t)K * (size_t)max_bp * sizeof(float));
    if (!col) {
        a->rc = Q4_IMG_ERR_OOM;
        return NULL;
    }

    const size_t sp = (size_t)j->H * (size_t)j->W;
    for (uint32_t row = r0; row < r1; row++) {
        for (uint32_t x0 = 0u; x0 < j->W; x0 += Q4_SR_COL_TILE_PIX) {
            uint32_t bp = j->W - x0;
            if (bp > Q4_SR_COL_TILE_PIX) bp = Q4_SR_COL_TILE_PIX;
            sr_im2col_3x3_span(j->x, j->c_in, j->H, j->W, row, x0, bp, col);
            const size_t pix_off = (size_t)row * (size_t)j->W + (size_t)x0;
            sr_gemm_4x_k_major(j->w, col, j->bias, j->y, sp, pix_off,
                               j->c_out, K, bp, j->act);
        }
    }
    free(col);
    return NULL;
}

static int sr_conv3x3_pad1(const float *x,
                           const float *w,
                           const float *bias,
                           float *y,
                           uint32_t c_in,
                           uint32_t c_out,
                           uint32_t H,
                           uint32_t W,
                           sr_act_t act) {
    uint32_t nt = sr_num_threads();
    if (H < nt) nt = H;
    if ((size_t)H * (size_t)W < 256u) nt = 1u;
    if (nt == 0u) nt = 1u;

    sr_conv3_job_t job = { x, w, bias, y, c_in, c_out, H, W, act, nt };
    sr_conv3_arg_t args[8];
    pthread_t ths[8];
    bool spawned[8];
    memset(spawned, 0, sizeof(spawned));

    for (uint32_t t = 0u; t < nt; t++) {
        args[t].job = &job;
        args[t].tid = t;
        args[t].rc  = Q4_IMG_OK;
    }
    for (uint32_t t = 1u; t < nt; t++) {
        if (pthread_create(&ths[t], NULL, sr_conv3_worker, &args[t]) == 0) {
            spawned[t] = true;
        } else {
            sr_conv3_worker(&args[t]);
        }
    }
    sr_conv3_worker(&args[0]);
    for (uint32_t t = 1u; t < nt; t++) {
        if (spawned[t]) pthread_join(ths[t], NULL);
    }
    for (uint32_t t = 0u; t < nt; t++) {
        if (args[t].rc != Q4_IMG_OK) return args[t].rc;
    }
    return Q4_IMG_OK;
}

/* =========================================================================
 * 5. Per-Tile Forward Execution (QuickSRNetLarge)
 * ========================================================================= */

static int sr_run_tile_f32(const sr_model_t *m,
                           const float *tile_in_chw,   /* [3, th, tw] in [0, 1] */
                           uint32_t th,
                           uint32_t tw,
                           float *buf_a,               /* [feat, th, tw] */
                           float *buf_b,               /* [feat, th, tw] */
                           float *out_pre_ps,          /* [3*sf*sf, th, tw] */
                           float *tile_out_chw) {      /* [3, th*sf, tw*sf] */
    const uint32_t F      = m->meta.num_feat;
    const uint32_t sf     = m->meta.scale_factor;
    const uint32_t sf2    = sf * sf;
    const uint32_t out_ch = 3u * sf2;
    const size_t   sp     = (size_t)th * (size_t)tw;

    int rc = sr_conv3x3_pad1(tile_in_chw, m->trunk[0].w, m->trunk[0].b,
                             buf_a, 3u, F, th, tw, SR_ACT_HARDTANH_0_1);
    if (rc != Q4_IMG_OK) return rc;

    float *cur = buf_a;
    float *nxt = buf_b;
    for (uint32_t i = 1u; i < m->n_trunk; i++) {
        rc = sr_conv3x3_pad1(cur, m->trunk[i].w, m->trunk[i].b,
                             nxt, F, F, th, tw, SR_ACT_HARDTANH_0_1);
        if (rc != Q4_IMG_OK) return rc;
        float *sw = cur; cur = nxt; nxt = sw;
    }

    /* Final conv: [F, th, tw] -> [3*sf*sf, th, tw] */
    rc = sr_conv3x3_pad1(cur, m->last_w, m->last_b, out_pre_ps, F, out_ch, th, tw, SR_ACT_NONE);
    if (rc != Q4_IMG_OK) return rc;

    const uint32_t oh = th * sf;
    const uint32_t ow = tw * sf;
    const size_t osp  = (size_t)oh * (size_t)ow;

    /* Optional trainable 1x1 AnchorOp ITO skip: out_pre_ps += anchor(tile_in) */
    if (m->meta.has_anchor) {
        const float *in_r = tile_in_chw + 0u * sp;
        const float *in_g = tile_in_chw + 1u * sp;
        const float *in_b = tile_in_chw + 2u * sp;
        for (uint32_t co = 0u; co < out_ch; co++) {
            const float wr = m->anc_w[(size_t)co * 3u + 0u];
            const float wg = m->anc_w[(size_t)co * 3u + 1u];
            const float wb = m->anc_w[(size_t)co * 3u + 2u];
            const float bi = m->anc_b[co];
            float *dst = out_pre_ps + (size_t)co * sp;
            for (size_t p = 0u; p < sp; p++) {
                float v = dst[p] + wr * in_r[p] + wg * in_g[p] + wb * in_b[p] + bi;
                if (v < 0.0f) v = 0.0f;
                else if (v > 1.0f) v = 1.0f;
                dst[p] = v;
            }
        }
    } else {
        const size_t tot = (size_t)out_ch * sp;
        for (size_t i = 0u; i < tot; i++) {
            float v = out_pre_ps[i];
            if (v < 0.0f) v = 0.0f;
            else if (v > 1.0f) v = 1.0f;
            out_pre_ps[i] = v;
        }
    }

    /* PixelShuffle(sf) -> [3, th*sf, tw*sf] */
    for (uint32_t c = 0u; c < 3u; c++) {
        float *oc = tile_out_chw + (size_t)c * osp;
        for (uint32_t ry = 0u; ry < sf; ry++) {
            for (uint32_t rx = 0u; rx < sf; rx++) {
                const float *sc = out_pre_ps + (size_t)(c * sf2 + ry * sf + rx) * sp;
                for (uint32_t y = 0u; y < th; y++) {
                    float *orow = oc + (size_t)(y * sf + ry) * ow + rx;
                    const float *srow = sc + (size_t)y * tw;
                    for (uint32_t x = 0u; x < tw; x++) {
                        orow[(size_t)x * sf] = srow[x];
                    }
                }
            }
        }
    }
    return Q4_IMG_OK;
}

/* =========================================================================
 * 6. Host Feathered Tiling with Streaming Row-Strip Accumulator
 * ========================================================================= */

static inline uint8_t sr_f01_to_u8(float v) {
    if (!(v == v) || v <= 0.0f) return 0u;
    if (v >= 1.0f) return 255u;
    int iv = (int)(v * 255.0f + 0.5f);
    if (iv < 0) iv = 0;
    if (iv > 255) iv = 255;
    return (uint8_t)iv;
}

static float sr_feather_1d(uint32_t pos, uint32_t len, uint32_t ov, bool is_first, bool is_last) {
    float w = 1.0f;
    if (!is_first && ov > 0u && pos < ov) {
        float r = ((float)pos + 0.5f) / (float)ov;
        if (r < w) w = r;
    }
    if (!is_last && ov > 0u && pos + ov >= len) {
        uint32_t dist = len - 1u - pos;
        float r = ((float)dist + 0.5f) / (float)ov;
        if (r < w) w = r;
    }
    return (w > 1e-4f) ? w : 1e-4f;
}

static void sr_flush_strip_rows(const float *acc_rgb,
                                const float *acc_w,
                                uint32_t out_w,
                                uint32_t dst_y0,
                                uint32_t n_rows,
                                uint8_t *out_rgb) {
    for (uint32_t r = 0u; r < n_rows; r++) {
        const float *ar = acc_rgb + (size_t)r * (size_t)out_w * 3u;
        const float *aw = acc_w   + (size_t)r * (size_t)out_w;
        uint8_t     *dr = out_rgb + (size_t)(dst_y0 + r) * (size_t)out_w * 3u;
        for (uint32_t x = 0u; x < out_w; x++) {
            const float inv = (aw[x] > 1e-12f) ? (1.0f / aw[x]) : 1.0f;
            dr[(size_t)x * 3u + 0u] = sr_f01_to_u8(ar[(size_t)x * 3u + 0u] * inv);
            dr[(size_t)x * 3u + 1u] = sr_f01_to_u8(ar[(size_t)x * 3u + 1u] * inv);
            dr[(size_t)x * 3u + 2u] = sr_f01_to_u8(ar[(size_t)x * 3u + 2u] * inv);
        }
    }
}

int q4_img_upscale_rgb_u8(const q4_img_file_t *sr_file,
                          const uint8_t *in_rgb,
                          uint32_t in_w,
                          uint32_t in_h,
                          uint32_t scale_factor,
                          uint32_t tile_px,
                          uint32_t overlap_px,
                          uint8_t *out_rgb) {
    if (!sr_file || !in_rgb || !out_rgb ||
        in_w == 0u || in_h == 0u ||
        in_w > Q4_IMG_SR_MAX_IN_DIM || in_h > Q4_IMG_SR_MAX_IN_DIM) {
        return Q4_IMG_ERR_ARG;
    }

    sr_model_t *m = NULL;
    int rc = sr_model_load(sr_file, &m);
    if (rc != Q4_IMG_OK) return rc;

    const uint32_t sf = m->meta.scale_factor;
    if (scale_factor != 0u && scale_factor != sf) {
        sr_model_free(m);
        return Q4_IMG_ERR_ARG;
    }

    const uint64_t out_w64 = (uint64_t)in_w * (uint64_t)sf;
    const uint64_t out_h64 = (uint64_t)in_h * (uint64_t)sf;
    if (out_w64 > (uint64_t)Q4_IMG_SR_MAX_OUT_DIM ||
        out_h64 > (uint64_t)Q4_IMG_SR_MAX_OUT_DIM ||
        out_w64 * out_h64 > Q4_SR_MAX_PIXELS) {
        sr_model_free(m);
        return Q4_IMG_ERR_ARG;
    }
    const uint32_t out_w = (uint32_t)out_w64;
    const uint32_t out_h = (uint32_t)out_h64;

    uint32_t eff_tile = (tile_px > 0u) ? tile_px : Q4_IMG_SR_DEFAULT_TILE_PX;
    uint32_t eff_ov   = (tile_px == 0u && overlap_px == 0u) ? Q4_IMG_SR_DEFAULT_OVERLAP_PX : overlap_px;
    if (eff_tile > Q4_SR_MAX_TILE_PX) eff_tile = Q4_SR_MAX_TILE_PX;
    if (eff_ov >= eff_tile) eff_ov = (eff_tile > 1u) ? (eff_tile / 2u) : 0u;

    const uint32_t max_th = (in_h < eff_tile) ? in_h : eff_tile;
    const uint32_t max_tw = (in_w < eff_tile) ? in_w : eff_tile;
    const uint32_t feat   = m->meta.num_feat;
    const uint32_t out_ch = 3u * sf * sf;

    if (!sr_f32_dims_ok(feat, max_th, max_tw) ||
        !sr_f32_dims_ok(out_ch, max_th, max_tw) ||
        !sr_f32_dims_ok(3u, (size_t)max_th * sf, (size_t)max_tw * sf)) {
        sr_model_free(m);
        return Q4_IMG_ERR_OOM;
    }

    const size_t max_t_sp = (size_t)max_th * (size_t)max_tw;
    float *tile_in    = (float *)malloc(3u * max_t_sp * sizeof(float));
    float *buf_a      = (float *)malloc((size_t)feat * max_t_sp * sizeof(float));
    float *buf_b      = (float *)malloc((size_t)feat * max_t_sp * sizeof(float));
    float *out_pre_ps = (float *)malloc((size_t)out_ch * max_t_sp * sizeof(float));
    float *tile_out   = (float *)malloc(3u * (size_t)max_th * sf * (size_t)max_tw * sf * sizeof(float));
    if (!tile_in || !buf_a || !buf_b || !out_pre_ps || !tile_out) {
        free(tile_in); free(buf_a); free(buf_b); free(out_pre_ps); free(tile_out);
        sr_model_free(m);
        return Q4_IMG_ERR_OOM;
    }

    /* Fast untiled path when the entire image fits in one tile (zero feathering) */
    if (in_w <= eff_tile && in_h <= eff_tile) {
        const size_t sp_in = (size_t)in_h * (size_t)in_w;
        for (size_t i = 0u; i < sp_in; i++) {
            tile_in[0u * sp_in + i] = (float)in_rgb[i * 3u + 0u] * (1.0f / 255.0f);
            tile_in[1u * sp_in + i] = (float)in_rgb[i * 3u + 1u] * (1.0f / 255.0f);
            tile_in[2u * sp_in + i] = (float)in_rgb[i * 3u + 2u] * (1.0f / 255.0f);
        }
        rc = sr_run_tile_f32(m, tile_in, in_h, in_w, buf_a, buf_b, out_pre_ps, tile_out);
        if (rc == Q4_IMG_OK) {
            const size_t osp = (size_t)out_h * (size_t)out_w;
            const float *sr = tile_out + 0u * osp;
            const float *sg = tile_out + 1u * osp;
            const float *sb = tile_out + 2u * osp;
            for (size_t i = 0u; i < osp; i++) {
                out_rgb[i * 3u + 0u] = sr_f01_to_u8(sr[i]);
                out_rgb[i * 3u + 1u] = sr_f01_to_u8(sg[i]);
                out_rgb[i * 3u + 2u] = sr_f01_to_u8(sb[i]);
            }
        }
        free(tile_in); free(buf_a); free(buf_b); free(out_pre_ps); free(tile_out);
        sr_model_free(m);
        return rc;
    }

    /* Multi-tile host feathered tiling with streaming row-strip accumulator */
    const uint32_t stride  = (eff_tile > eff_ov) ? (eff_tile - eff_ov) : 1u;
    const uint32_t strip_h = max_th * sf;
    const uint32_t ov_px   = eff_ov * sf;

    if (!sr_f32_dims_ok(3u, strip_h, out_w)) {
        free(tile_in); free(buf_a); free(buf_b); free(out_pre_ps); free(tile_out);
        sr_model_free(m);
        return Q4_IMG_ERR_OOM;
    }
    const size_t strip_pix = (size_t)strip_h * (size_t)out_w;
    float *acc_rgb = (float *)calloc(strip_pix * 3u, sizeof(float));
    float *acc_w   = (float *)calloc(strip_pix, sizeof(float));
    if (!acc_rgb || !acc_w) {
        free(acc_rgb); free(acc_w);
        free(tile_in); free(buf_a); free(buf_b); free(out_pre_ps); free(tile_out);
        sr_model_free(m);
        return Q4_IMG_ERR_OOM;
    }

    uint32_t strip_y0 = 0u;
    for (uint32_t ty0 = 0u; ty0 < in_h && rc == Q4_IMG_OK; ) {
        uint32_t ty1 = ty0 + eff_tile;
        if (ty1 > in_h) {
            ty1 = in_h;
            ty0 = (in_h > eff_tile) ? (in_h - eff_tile) : 0u;
        }
        const uint32_t th = ty1 - ty0;
        const bool y_first = (ty0 == 0u);
        const bool y_last  = (ty1 == in_h);
        const uint32_t oy0 = ty0 * sf;
        const uint32_t oh  = th * sf;

        /* Advance row-strip window and flush completed output rows */
        if (oy0 > strip_y0) {
            uint32_t adv = oy0 - strip_y0;
            if (adv > strip_h) adv = strip_h;
            sr_flush_strip_rows(acc_rgb, acc_w, out_w, strip_y0, adv, out_rgb);
            const uint32_t keep = strip_h - adv;
            if (keep > 0u) {
                memmove(acc_rgb, acc_rgb + (size_t)adv * (size_t)out_w * 3u,
                        (size_t)keep * (size_t)out_w * 3u * sizeof(float));
                memmove(acc_w, acc_w + (size_t)adv * (size_t)out_w,
                        (size_t)keep * (size_t)out_w * sizeof(float));
            }
            memset(acc_rgb + (size_t)keep * (size_t)out_w * 3u, 0,
                   (size_t)adv * (size_t)out_w * 3u * sizeof(float));
            memset(acc_w + (size_t)keep * (size_t)out_w, 0,
                   (size_t)adv * (size_t)out_w * sizeof(float));
            strip_y0 = oy0;
        }

        for (uint32_t tx0 = 0u; tx0 < in_w && rc == Q4_IMG_OK; ) {
            uint32_t tx1 = tx0 + eff_tile;
            if (tx1 > in_w) {
                tx1 = in_w;
                tx0 = (in_w > eff_tile) ? (in_w - eff_tile) : 0u;
            }
            const uint32_t tw = tx1 - tx0;
            const bool x_first = (tx0 == 0u);
            const bool x_last  = (tx1 == in_w);

            const size_t tsp_in = (size_t)th * (size_t)tw;
            for (uint32_t r = 0u; r < th; r++) {
                const uint8_t *srow = in_rgb + ((size_t)(ty0 + r) * (size_t)in_w + tx0) * 3u;
                float *dr = tile_in + 0u * tsp_in + (size_t)r * tw;
                float *dg = tile_in + 1u * tsp_in + (size_t)r * tw;
                float *db = tile_in + 2u * tsp_in + (size_t)r * tw;
                for (uint32_t c = 0u; c < tw; c++) {
                    dr[c] = (float)srow[c * 3u + 0u] * (1.0f / 255.0f);
                    dg[c] = (float)srow[c * 3u + 1u] * (1.0f / 255.0f);
                    db[c] = (float)srow[c * 3u + 2u] * (1.0f / 255.0f);
                }
            }

            rc = sr_run_tile_f32(m, tile_in, th, tw, buf_a, buf_b, out_pre_ps, tile_out);
            if (rc != Q4_IMG_OK) break;

            const uint32_t ox0 = tx0 * sf;
            const uint32_t ow  = tw * sf;
            const size_t   osp = (size_t)oh * (size_t)ow;
            const float   *tr  = tile_out + 0u * osp;
            const float   *tg  = tile_out + 1u * osp;
            const float   *tb  = tile_out + 2u * osp;

            for (uint32_t dy = 0u; dy < oh; dy++) {
                const float wy = sr_feather_1d(dy, oh, ov_px, y_first, y_last);
                const uint32_t ly = (oy0 - strip_y0) + dy;
                float *arow = acc_rgb + ((size_t)ly * (size_t)out_w + ox0) * 3u;
                float *wrow = acc_w   + ((size_t)ly * (size_t)out_w + ox0);
                const size_t sbase = (size_t)dy * ow;
                for (uint32_t dx = 0u; dx < ow; dx++) {
                    const float wt = wy * sr_feather_1d(dx, ow, ov_px, x_first, x_last);
                    const size_t si = sbase + dx;
                    arow[dx * 3u + 0u] += tr[si] * wt;
                    arow[dx * 3u + 1u] += tg[si] * wt;
                    arow[dx * 3u + 2u] += tb[si] * wt;
                    wrow[dx] += wt;
                }
            }

            if (x_last) break;
            tx0 += stride;
        }
        if (y_last) break;
        ty0 += stride;
    }

    if (rc == Q4_IMG_OK && strip_y0 < out_h) {
        sr_flush_strip_rows(acc_rgb, acc_w, out_w, strip_y0, out_h - strip_y0, out_rgb);
    }

    free(acc_rgb); free(acc_w);
    free(tile_in); free(buf_a); free(buf_b); free(out_pre_ps); free(tile_out);
    sr_model_free(m);
    return rc;
}

/* =========================================================================
 * 7. End-to-End PNG Upscale Helper
 * ========================================================================= */

int q4_img_upscale_png_file(const char *sr_q4img_path,
                            const char *in_png_path,
                            const char *out_png_path,
                            uint32_t scale_factor,
                            char *err_buf,
                            size_t err_cap) {
    sr_set_err(err_buf, err_cap, "");
    if (!sr_q4img_path || !sr_q4img_path[0] ||
        !in_png_path   || !in_png_path[0]   ||
        !out_png_path  || !out_png_path[0]) {
        sr_set_err(err_buf, err_cap, "q4_img_upscale_png_file: invalid path argument");
        return Q4_IMG_ERR_ARG;
    }

    q4_img_file_t *sr_file = NULL;
    int rc = q4_img_file_open(sr_q4img_path, true, false, &sr_file, err_buf, err_cap);
    if (rc != Q4_IMG_OK) return rc;

    if (!q4_img_upscaler_file_valid(sr_file)) {
        sr_set_err(err_buf, err_cap, "q4_img_upscale_png_file: invalid upscaler .q4img layout");
        q4_img_file_close(sr_file);
        return Q4_IMG_ERR_FORMAT;
    }

    const uint32_t eff_scale = (scale_factor > 0u) ? scale_factor : sr_file->hdr.default_steps;
    if (eff_scale == 0u || eff_scale != sr_file->hdr.default_steps) {
        sr_set_err(err_buf, err_cap, "q4_img_upscale_png_file: scale_factor does not match pack");
        q4_img_file_close(sr_file);
        return Q4_IMG_ERR_ARG;
    }

    uint8_t *in_rgb = NULL;
    uint32_t in_w = 0u, in_h = 0u;
    rc = q4_img_read_png_rgb(in_png_path, &in_rgb, &in_w, &in_h);
    if (rc != Q4_IMG_OK) {
        sr_set_err(err_buf, err_cap, "q4_img_upscale_png_file: failed to read input PNG");
        q4_img_file_close(sr_file);
        return rc;
    }

    const uint64_t out_w64 = (uint64_t)in_w * (uint64_t)eff_scale;
    const uint64_t out_h64 = (uint64_t)in_h * (uint64_t)eff_scale;
    if (in_w > Q4_IMG_SR_MAX_IN_DIM || in_h > Q4_IMG_SR_MAX_IN_DIM ||
        out_w64 > (uint64_t)Q4_IMG_SR_MAX_OUT_DIM ||
        out_h64 > (uint64_t)Q4_IMG_SR_MAX_OUT_DIM ||
        out_w64 * out_h64 > Q4_SR_MAX_PIXELS) {
        sr_set_err(err_buf, err_cap, "q4_img_upscale_png_file: output dimensions exceed safety cap");
        free(in_rgb);
        q4_img_file_close(sr_file);
        return Q4_IMG_ERR_ARG;
    }

    const uint32_t out_w = (uint32_t)out_w64;
    const uint32_t out_h = (uint32_t)out_h64;
    uint8_t *out_rgb = (uint8_t *)malloc((size_t)out_w * (size_t)out_h * 3u);
    if (!out_rgb) {
        sr_set_err(err_buf, err_cap, "q4_img_upscale_png_file: out of memory allocating output RGB");
        free(in_rgb);
        q4_img_file_close(sr_file);
        return Q4_IMG_ERR_OOM;
    }

    rc = q4_img_upscale_rgb_u8(sr_file, in_rgb, in_w, in_h, eff_scale, 0u, 0u, out_rgb);
    free(in_rgb);
    if (rc != Q4_IMG_OK) {
        sr_set_err(err_buf, err_cap, "q4_img_upscale_png_file: upscale execution failed");
        free(out_rgb);
        q4_img_file_close(sr_file);
        return rc;
    }

    rc = q4_img_write_png_rgb(out_png_path, out_rgb, out_w, out_h, "QuickSRNetLarge-4x");
    free(out_rgb);
    q4_img_file_close(sr_file);
    if (rc != Q4_IMG_OK) {
        sr_set_err(err_buf, err_cap, "q4_img_upscale_png_file: failed to write output PNG");
    }
    return rc;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
