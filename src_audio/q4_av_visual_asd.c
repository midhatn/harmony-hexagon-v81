/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_av_visual_asd.c — Pure-C11 YuNet 5-Landmark Face Detector,
 *                      L1>28 Shot-Cut Guard & Cluster-Anchored Micro-Burst LR-ASD
 */

#define _GNU_SOURCE
#include "q4_av_visual_asd.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

/* =========================================================================
 * Common Helpers
 * ========================================================================= */

static void vasd_set_err(char *buf, size_t cap, const char *msg) {
    if (buf && cap > 0u) snprintf(buf, cap, "%s", msg ? msg : "visual_asd error");
}

#define AV_MAX_FRAME_DIM       8192u
#define AV_MAX_BURST_FRAMES    60000u
#define LRASD_MAX_TRACK_FRAMES 2048u
#define LRASD_MAX_MFCC_FRAMES  262144u
#define YUNET_MAX_CH           64u
#define LRASD_MAX_CH           512u
#define LRASD_MAX_GRU_HID      1024u

static bool av_mul_size_ok(size_t a, size_t b, size_t *out) {
#if defined(__GNUC__) || defined(__clang__)
    return !__builtin_mul_overflow(a, b, out);
#else
    if (a != 0u && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
#endif
}

static bool av_mul_size4_ok(size_t a, size_t b, size_t c, size_t d, size_t *out) {
    size_t t0 = 0u, t1 = 0u;
    return av_mul_size_ok(a, b, &t0) &&
           av_mul_size_ok(t0, c, &t1) &&
           av_mul_size_ok(t1, d, out);
}

static bool av_mul_u32_ok(uint32_t a, uint32_t b, uint32_t *out) {
#if defined(__GNUC__) || defined(__clang__)
    return !__builtin_mul_overflow(a, b, out);
#else
    if (a != 0u && b > UINT32_MAX / a) return false;
    *out = a * b;
    return true;
#endif
}

typedef struct av_conv_w_s {
    const q4_audio_tensor_entry_t *w;
    float                         *b;
    uint32_t                       co;
    uint32_t                       k_in;
} av_conv_w_t;

static bool av_load_f32(const q4_audio_file_t *f, const char *name,
                        size_t expected_n, float **out_p) {
    const q4_audio_tensor_entry_t *te = q4_aud_find_tensor(f, name);
    if (!te) return false;
    size_t n = 1u;
    for (uint32_t i = 0u; i < te->n_dims; i++) {
        if (te->dims[i] == 0u || n > SIZE_MAX / (size_t)te->dims[i]) return false;
        n *= (size_t)te->dims[i];
    }
    if (expected_n != 0u && n != expected_n) return false;
    float *buf = (float *)malloc(n * sizeof(float));
    if (!buf) return false;
    if (q4_aud_tensor_to_f32(f, te, buf, n) != Q4_AUD_OK) {
        free(buf);
        return false;
    }
    *out_p = buf;
    return true;
}

static bool av_load_conv(const q4_audio_file_t *f, const char *prefix, av_conv_w_t *out_c) {
    char nm[64];
    snprintf(nm, sizeof(nm), "%s.w", prefix);
    const q4_audio_tensor_entry_t *wte = q4_aud_find_tensor(f, nm);
    if (!wte || wte->n_dims != 2u || wte->dims[0] == 0u || wte->dims[1] == 0u ||
        !q4_aud_tensor_data(f, wte)) return false;
    out_c->w    = wte;
    out_c->co   = wte->dims[0];
    out_c->k_in = wte->dims[1];
    out_c->b    = NULL;
    snprintf(nm, sizeof(nm), "%s.b", prefix);
    if (!av_load_f32(f, nm, (size_t)out_c->co, &out_c->b)) return false;
    return true;
}

static void av_free_conv(av_conv_w_t *c) {
    if (!c) return;
    free(c->b);
    c->b = NULL;
}

static float av_sigmoidf(float z) {
    if (z < -60.0f) z = -60.0f;
    if (z > 60.0f)  z = 60.0f;
    return 1.0f / (1.0f + expf(-z));
}

/* =========================================================================
 * 1. YuNet Pure-C11 Face Detector (53 Convs, FPN, 3-Scale Decode + NMS)
 * ========================================================================= */

typedef struct yunet_sep_s {
    av_conv_w_t pw;
    float      *dw_w; /* [C, 9] dequantized F32 for fast 3x3 depthwise */
    float      *dw_b; /* [C] */
    uint32_t    c;
} yunet_sep_t;

struct q4_av_yunet_ctx_s {
    q4_audio_file_t *file;
    int              n_threads;

    uint32_t default_w;
    uint32_t default_h;
    uint32_t pad_mult;
    float    score_thr;
    float    nms_thr;
    uint32_t strides[3];

    float      *m0_c0_w; /* [16, 27] F32 */
    float      *m0_c0_b; /* [16] */
    uint32_t    m0_c0_co;
    yunet_sep_t m0_c2;
    yunet_sep_t m[5][2]; /* m1..m5, each c1 + c2 */
    yunet_sep_t n[3];    /* n0, n1, n2 */
    yunet_sep_t sh[3];   /* metrika-labs/FaceDetector-small shared head convs (sh.0..sh.2) */
    yunet_sep_t cls[3];
    yunet_sep_t bbox[3];
    yunet_sep_t obj[3];
    yunet_sep_t kps[3];
    bool        has_sh;
    bool        has_kps;
};

static bool yn_load_sep(const q4_audio_file_t *f, const char *prefix, yunet_sep_t *out_s) {
    char p[64];
    snprintf(p, sizeof(p), "%s.pw", prefix);
    if (!av_load_conv(f, p, &out_s->pw)) return false;
    out_s->c = out_s->pw.co;
    snprintf(p, sizeof(p), "%s.dw.w", prefix);
    if (!av_load_f32(f, p, (size_t)out_s->c * 9u, &out_s->dw_w)) {
        av_free_conv(&out_s->pw);
        return false;
    }
    snprintf(p, sizeof(p), "%s.dw.b", prefix);
    if (!av_load_f32(f, p, (size_t)out_s->c, &out_s->dw_b)) {
        av_free_conv(&out_s->pw);
        free(out_s->dw_w);
        out_s->dw_w = NULL;
        return false;
    }
    return true;
}

static void yn_free_sep(yunet_sep_t *s) {
    if (!s) return;
    av_free_conv(&s->pw);
    free(s->dw_w);
    free(s->dw_b);
    s->dw_w = NULL;
    s->dw_b = NULL;
}

void q4_av_yunet_close(q4_av_yunet_ctx_t *ctx) {
    if (!ctx) return;
    free(ctx->m0_c0_w);
    free(ctx->m0_c0_b);
    yn_free_sep(&ctx->m0_c2);
    for (int i = 0; i < 5; i++) {
        yn_free_sep(&ctx->m[i][0]);
        yn_free_sep(&ctx->m[i][1]);
    }
    for (int i = 0; i < 3; i++) {
        yn_free_sep(&ctx->n[i]);
        yn_free_sep(&ctx->sh[i]);
        yn_free_sep(&ctx->cls[i]);
        yn_free_sep(&ctx->bbox[i]);
        yn_free_sep(&ctx->obj[i]);
        yn_free_sep(&ctx->kps[i]);
    }
    if (ctx->file) q4_aud_file_close(ctx->file);
    free(ctx);
    q4_aud_scratch_release();
}

int q4_av_yunet_open(const char *q4aud_path,
                     bool verify_sha256,
                     int n_threads,
                     q4_av_yunet_ctx_t **out_ctx,
                     char *err_buf,
                     size_t err_cap) {
    if (out_ctx) *out_ctx = NULL;
    if (!q4aud_path || !q4aud_path[0] || !out_ctx) {
        vasd_set_err(err_buf, err_cap, "q4_av_yunet_open: invalid arguments");
        return Q4_AUD_ERR_ARG;
    }

    q4_audio_file_t *f = NULL;
    int rc = q4_aud_file_open(q4aud_path, verify_sha256, &f, err_buf, err_cap);
    if (rc != Q4_AUD_OK) return rc;
    if (f->hdr.model_kind != (uint32_t)Q4_AUD_MODEL_AV_FACEDET) {
        q4_aud_file_close(f);
        vasd_set_err(err_buf, err_cap, "q4_av_facedet_open: expected Apache-2.0 FaceDetector Q4AU (model_kind=10)");
        return Q4_AUD_ERR_FORMAT;
    }

    q4_av_yunet_ctx_t *ctx = (q4_av_yunet_ctx_t *)calloc(1u, sizeof(*ctx));
    if (!ctx) {
        q4_aud_file_close(f);
        vasd_set_err(err_buf, err_cap, "q4_av_facedet_open: OOM");
        return Q4_AUD_ERR_OOM;
    }
    ctx->file      = f;
    ctx->n_threads = (n_threads > 0) ? n_threads : 4;

    const char *mj = f->meta_json;
    ctx->default_w  = 320u;
    ctx->default_h  = 180u;
    ctx->pad_mult   = 32u;
    /* #4230 visual QA threshold floor for metrika-labs/FaceDetector-small (0 FPs on multi-face) */
    ctx->score_thr  = 0.65f;
    ctx->nms_thr    = 0.45f;
    ctx->strides[0] = 8u;
    ctx->strides[1] = 16u;
    ctx->strides[2] = 32u;
    uint32_t use_kps_u32 = 0u;
    (void)q4_aud_meta_get_u32(mj, "default_width", &ctx->default_w);
    (void)q4_aud_meta_get_u32(mj, "default_height", &ctx->default_h);
    (void)q4_aud_meta_get_u32(mj, "pad_multiple", &ctx->pad_mult);
    (void)q4_aud_meta_get_f32(mj, "score_threshold", &ctx->score_thr);
    (void)q4_aud_meta_get_f32(mj, "nms_threshold", &ctx->nms_thr);
    (void)q4_aud_meta_get_u32(mj, "stride0", &ctx->strides[0]);
    (void)q4_aud_meta_get_u32(mj, "stride1", &ctx->strides[1]);
    (void)q4_aud_meta_get_u32(mj, "stride2", &ctx->strides[2]);
    (void)q4_aud_meta_get_u32(mj, "use_kps", &use_kps_u32);
    ctx->has_kps = (use_kps_u32 != 0u) || (q4_aud_find_tensor(f, "kps.0.pw.w") != NULL);
    ctx->has_sh  = (q4_aud_find_tensor(f, "sh.0.pw.w") != NULL);
    if (ctx->pad_mult < 32u || ctx->pad_mult > 256u || (ctx->pad_mult % 32u) != 0u ||
        ctx->default_w == 0u || ctx->default_w > 4096u ||
        ctx->default_h == 0u || ctx->default_h > 4096u ||
        ctx->strides[0] == 0u || ctx->strides[1] == 0u || ctx->strides[2] == 0u ||
        !isfinite(ctx->score_thr) || !isfinite(ctx->nms_thr)) {
        vasd_set_err(err_buf, err_cap, "q4_av_facedet_open: invalid metadata dimensions");
        q4_av_yunet_close(ctx);
        return Q4_AUD_ERR_FORMAT;
    }

    const q4_audio_tensor_entry_t *c0w = q4_aud_find_tensor(f, "m0.c0.w");
    if (!c0w || c0w->n_dims != 2u || c0w->dims[0] == 0u || c0w->dims[0] > YUNET_MAX_CH || c0w->dims[1] != 27u) {
        vasd_set_err(err_buf, err_cap, "q4_av_facedet_open: missing or invalid stem m0.c0.w");
        q4_av_yunet_close(ctx);
        return Q4_AUD_ERR_FORMAT;
    }
    ctx->m0_c0_co = c0w->dims[0];
    bool ok = av_load_f32(f, "m0.c0.w", (size_t)ctx->m0_c0_co * 27u, &ctx->m0_c0_w) &&
              av_load_f32(f, "m0.c0.b", (size_t)ctx->m0_c0_co, &ctx->m0_c0_b) &&
              yn_load_sep(f, "m0.c2", &ctx->m0_c2);

    for (int i = 0; ok && i < 5; i++) {
        char p[32];
        snprintf(p, sizeof(p), "m%d.c1", i + 1);
        ok = yn_load_sep(f, p, &ctx->m[i][0]);
        snprintf(p, sizeof(p), "m%d.c2", i + 1);
        ok = ok && yn_load_sep(f, p, &ctx->m[i][1]);
    }
    for (int i = 0; ok && i < 3; i++) {
        char p[32];
        snprintf(p, sizeof(p), "n%d", i);
        ok = yn_load_sep(f, p, &ctx->n[i]);
        if (ok && ctx->has_sh) {
            snprintf(p, sizeof(p), "sh.%d", i);
            ok = yn_load_sep(f, p, &ctx->sh[i]);
        }
        snprintf(p, sizeof(p), "cls.%d", i);
        ok = ok && yn_load_sep(f, p, &ctx->cls[i]);
        snprintf(p, sizeof(p), "bbox.%d", i);
        ok = ok && yn_load_sep(f, p, &ctx->bbox[i]);
        snprintf(p, sizeof(p), "obj.%d", i);
        ok = ok && yn_load_sep(f, p, &ctx->obj[i]);
        if (ok && ctx->has_kps) {
            snprintf(p, sizeof(p), "kps.%d", i);
            ok = yn_load_sep(f, p, &ctx->kps[i]);
        }
    }
    if (!ok) {
        vasd_set_err(err_buf, err_cap, "q4_av_facedet_open: missing conv tensors");
        q4_av_yunet_close(ctx);
        return Q4_AUD_ERR_FORMAT;
    }

    /* Validate all intermediate channel capacities (<= 64) and exact FPN/head chaining */
    bool shape_ok = (ctx->m0_c2.pw.k_in == ctx->m0_c0_co) &&
                    (ctx->m0_c2.c > 0u && ctx->m0_c2.c <= YUNET_MAX_CH);
    uint32_t prev_c = ctx->m0_c2.c;
    for (int i = 0; shape_ok && i < 5; i++) {
        shape_ok = (ctx->m[i][0].pw.k_in == prev_c) &&
                   (ctx->m[i][0].c > 0u && ctx->m[i][0].c <= YUNET_MAX_CH) &&
                   (ctx->m[i][1].pw.k_in == ctx->m[i][0].c) &&
                   (ctx->m[i][1].c > 0u && ctx->m[i][1].c <= YUNET_MAX_CH);
        prev_c = ctx->m[i][1].c;
    }
    if (shape_ok) {
        shape_ok = (ctx->n[2].pw.k_in == ctx->m[4][1].c) &&
                   (ctx->n[2].c > 0u && ctx->n[2].c <= YUNET_MAX_CH) &&
                   (ctx->m[3][1].c == ctx->n[2].c) &&
                   (ctx->n[1].pw.k_in == ctx->n[2].c) &&
                   (ctx->n[1].c > 0u && ctx->n[1].c <= YUNET_MAX_CH) &&
                   (ctx->m[2][1].c == ctx->n[1].c) &&
                   (ctx->n[0].pw.k_in == ctx->n[1].c) &&
                   (ctx->n[0].c > 0u && ctx->n[0].c <= YUNET_MAX_CH);
    }
    for (int s = 0; shape_ok && s < 3; s++) {
        uint32_t hc = ctx->n[s].c;
        if (ctx->has_sh) {
            shape_ok = (ctx->sh[s].pw.k_in == hc) &&
                       (ctx->sh[s].c > 0u && ctx->sh[s].c <= YUNET_MAX_CH);
            hc = ctx->sh[s].c;
        }
        shape_ok = shape_ok &&
                   (ctx->cls[s].pw.k_in == hc && ctx->cls[s].c == 1u) &&
                   (ctx->obj[s].pw.k_in == hc && ctx->obj[s].c == 1u) &&
                   (ctx->bbox[s].pw.k_in == hc && ctx->bbox[s].c == 4u) &&
                   (!ctx->has_kps || (ctx->kps[s].pw.k_in == hc && ctx->kps[s].c == 10u));
    }
    if (!shape_ok) {
        vasd_set_err(err_buf, err_cap, "q4_av_yunet_open: inconsistent tensor channel topology");
        q4_av_yunet_close(ctx);
        return Q4_AUD_ERR_FORMAT;
    }

    *out_ctx = ctx;
    return Q4_AUD_OK;
}

/* YuNet feature map layout: [H, W, C] (pixel-major!) so 1x1 PW conv is ONE direct GEMM! */
static int yn_run_sep(const q4_av_yunet_ctx_t *ctx,
                      const yunet_sep_t *sep,
                      const float *in_hwc,
                      uint32_t H, uint32_t W, uint32_t Ci,
                      bool do_relu,
                      float *out_hwc) {
    if (sep->pw.k_in != Ci) return Q4_AUD_ERR_FORMAT;
    uint32_t M = 0u;
    const uint32_t Co = sep->c;
    size_t pw_elems = 0u, pw_bytes = 0u;
    const uint8_t *w_ptr = q4_aud_tensor_data(ctx->file, sep->pw.w);
    if (!w_ptr || H == 0u || W == 0u || Co == 0u ||
        !av_mul_u32_ok(H, W, &M) ||
        !av_mul_size_ok((size_t)M, (size_t)Co, &pw_elems) ||
        !av_mul_size_ok(pw_elems, sizeof(float), &pw_bytes) ||
        pw_bytes == 0u) {
        return Q4_AUD_ERR_FORMAT;
    }

    float *pw_out = (float *)malloc(pw_bytes);
    if (!pw_out) return Q4_AUD_ERR_OOM;

    q4_aud_gemm(w_ptr, sep->pw.w->qtype,
                M, Co, Ci, sep->pw.b, in_hwc, pw_out, ctx->n_threads);

    /* 3x3 depthwise conv (pad=1, stride=1) on [H, W, Co] */
    for (uint32_t y = 0u; y < H; y++) {
        for (uint32_t x = 0u; x < W; x++) {
            float *dst = out_hwc + ((size_t)y * (size_t)W + (size_t)x) * (size_t)Co;
            for (uint32_t c = 0u; c < Co; c++) dst[c] = sep->dw_b[c];
            for (int dy = -1; dy <= 1; dy++) {
                const int64_t iy = (int64_t)y + (int64_t)dy;
                if (iy < 0 || iy >= (int64_t)H) continue;
                for (int dx = -1; dx <= 1; dx++) {
                    const int64_t ix = (int64_t)x + (int64_t)dx;
                    if (ix < 0 || ix >= (int64_t)W) continue;
                    const uint32_t ki = (uint32_t)((dy + 1) * 3 + (dx + 1));
                    const float *src = pw_out + ((size_t)iy * (size_t)W + (size_t)ix) * (size_t)Co;
                    for (uint32_t c = 0u; c < Co; c++) {
                        dst[c] += src[c] * sep->dw_w[(size_t)c * 9u + (size_t)ki];
                    }
                }
            }
            if (do_relu) {
                for (uint32_t c = 0u; c < Co; c++) {
                    if (dst[c] < 0.0f) dst[c] = 0.0f;
                }
            }
        }
    }
    free(pw_out);
    return Q4_AUD_OK;
}

static void yn_maxpool2x2(const float *in_hwc, uint32_t H, uint32_t W, uint32_t C, float *out_hwc) {
    const uint32_t Ho = H / 2u;
    const uint32_t Wo = W / 2u;
    for (uint32_t y = 0u; y < Ho; y++) {
        for (uint32_t x = 0u; x < Wo; x++) {
            const float *p00 = in_hwc + ((size_t)(2u * y) * (size_t)W + (size_t)(2u * x)) * (size_t)C;
            const float *p01 = p00 + (size_t)C;
            const float *p10 = in_hwc + ((size_t)(2u * y + 1u) * (size_t)W + (size_t)(2u * x)) * (size_t)C;
            const float *p11 = p10 + (size_t)C;
            float *dst = out_hwc + ((size_t)y * (size_t)Wo + (size_t)x) * (size_t)C;
            for (uint32_t c = 0u; c < C; c++) {
                float m0 = (p00[c] > p01[c]) ? p00[c] : p01[c];
                float m1 = (p10[c] > p11[c]) ? p10[c] : p11[c];
                dst[c] = (m0 > m1) ? m0 : m1;
            }
        }
    }
}

static void yn_upsample2x_add(const float *lo_hwc, uint32_t Hlo, uint32_t Wlo,
                              const float *hi_hwc, uint32_t Hhi, uint32_t Whi,
                              uint32_t C, float *out_hwc) {
    for (uint32_t y = 0u; y < Hhi; y++) {
        uint32_t sy = y / 2u;
        if (sy >= Hlo) sy = Hlo - 1u;
        for (uint32_t x = 0u; x < Whi; x++) {
            uint32_t sx = x / 2u;
            if (sx >= Wlo) sx = Wlo - 1u;
            const float *a = hi_hwc + ((size_t)y * (size_t)Whi + (size_t)x) * (size_t)C;
            const float *b = lo_hwc + ((size_t)sy * (size_t)Wlo + (size_t)sx) * (size_t)C;
            float *dst = out_hwc + ((size_t)y * (size_t)Whi + (size_t)x) * (size_t)C;
            for (uint32_t c = 0u; c < C; c++) dst[c] = a[c] + b[c];
        }
    }
}

static int cmp_det_desc(const void *a, const void *b) {
    const q4_av_face_det_t *da = (const q4_av_face_det_t *)a;
    const q4_av_face_det_t *db = (const q4_av_face_det_t *)b;
    const bool na = isnan(da->score);
    const bool nb = isnan(db->score);
    if (na && nb) return 0;
    if (na) return 1;
    if (nb) return -1;
    return (da->score > db->score) ? -1 : ((da->score < db->score) ? 1 : 0);
}

static float det_iou(const q4_av_face_det_t *a, const q4_av_face_det_t *b) {
    const float ix1 = (a->x > b->x) ? a->x : b->x;
    const float iy1 = (a->y > b->y) ? a->y : b->y;
    const float ax2 = a->x + a->w, bx2 = b->x + b->w;
    const float ay2 = a->y + a->h, by2 = b->y + b->h;
    const float ix2 = (ax2 < bx2) ? ax2 : bx2;
    const float iy2 = (ay2 < by2) ? ay2 : by2;
    const float iw  = (ix2 > ix1) ? (ix2 - ix1) : 0.0f;
    const float ih  = (iy2 > iy1) ? (iy2 - iy1) : 0.0f;
    const float inter = iw * ih;
    const float un = a->w * a->h + b->w * b->h - inter;
    return (un > 1e-9f) ? (inter / un) : 0.0f;
}

/* Bilinear resize of interleaved 3-channel image [src_h, src_w, 3] -> BGR float [pad_h, pad_w, 3] */
static void resize_to_bgr_padded(const uint8_t *src, uint32_t src_w, uint32_t src_h, bool is_bgr,
                                 uint32_t dst_w, uint32_t dst_h, uint32_t pad_w, uint32_t pad_h,
                                 float *out_bgr) {
    memset(out_bgr, 0, (size_t)pad_h * (size_t)pad_w * 3u * sizeof(float));
    const float sx = (float)src_w / (float)dst_w;
    const float sy = (float)src_h / (float)dst_h;
    for (uint32_t y = 0u; y < dst_h; y++) {
        float fy = ((float)y + 0.5f) * sy - 0.5f;
        if (fy < 0.0f) fy = 0.0f;
        if (fy > (float)(src_h - 1u)) fy = (float)(src_h - 1u);
        const uint32_t y0 = (uint32_t)fy;
        const uint32_t y1 = (y0 + 1u < src_h) ? (y0 + 1u) : y0;
        const float wy = fy - (float)y0;
        for (uint32_t x = 0u; x < dst_w; x++) {
            float fx = ((float)x + 0.5f) * sx - 0.5f;
            if (fx < 0.0f) fx = 0.0f;
            if (fx > (float)(src_w - 1u)) fx = (float)(src_w - 1u);
            const uint32_t x0 = (uint32_t)fx;
            const uint32_t x1 = (x0 + 1u < src_w) ? (x0 + 1u) : x0;
            const float wx = fx - (float)x0;
            const uint8_t *p00 = src + ((size_t)y0 * (size_t)src_w + (size_t)x0) * 3u;
            const uint8_t *p01 = src + ((size_t)y0 * (size_t)src_w + (size_t)x1) * 3u;
            const uint8_t *p10 = src + ((size_t)y1 * (size_t)src_w + (size_t)x0) * 3u;
            const uint8_t *p11 = src + ((size_t)y1 * (size_t)src_w + (size_t)x1) * 3u;
            float *dst = out_bgr + ((size_t)y * (size_t)pad_w + (size_t)x) * 3u;
            for (int c = 0; c < 3; c++) {
                const int sc = is_bgr ? c : (2 - c);
                const float v0 = (1.0f - wx) * (float)p00[sc] + wx * (float)p01[sc];
                const float v1 = (1.0f - wx) * (float)p10[sc] + wx * (float)p11[sc];
                dst[c] = (1.0f - wy) * v0 + wy * v1;
            }
        }
    }
}

int q4_av_yunet_detect(const q4_av_yunet_ctx_t *ctx,
                       const uint8_t *img_hwc3,
                       uint32_t width,
                       uint32_t height,
                       bool is_bgr,
                       float score_thr_opt,
                       float nms_thr_opt,
                       q4_av_face_det_t *out_dets,
                       uint32_t max_dets,
                       uint32_t *out_n_dets) {
    if (out_n_dets) *out_n_dets = 0u;
    if (!ctx || !img_hwc3 || width == 0u || width > AV_MAX_FRAME_DIM ||
        height == 0u || height > AV_MAX_FRAME_DIM || !out_dets || max_dets == 0u || !out_n_dets) {
        return Q4_AUD_ERR_ARG;
    }

    const uint32_t in_w  = ctx->default_w;
    const uint32_t in_h  = ctx->default_h;
    const uint32_t pm    = ctx->pad_mult;
    const uint32_t pad_w = ((in_w + pm - 1u) / pm) * pm;
    const uint32_t pad_h = ((in_h + pm - 1u) / pm) * pm;
    const float score_thr = (score_thr_opt > 0.0f) ? score_thr_opt : ctx->score_thr;
    const float nms_thr   = (nms_thr_opt > 0.0f) ? nms_thr_opt : ctx->nms_thr;

    const uint32_t H2 = pad_h / 2u, W2 = pad_w / 2u;
    const uint32_t H4 = pad_h / 4u, W4 = pad_w / 4u;
    const uint32_t H8 = pad_h / 8u, W8 = pad_w / 8u;
    const uint32_t H16 = pad_h / 16u, W16 = pad_w / 16u;
    const uint32_t H32 = pad_h / 32u, W32 = pad_w / 32u;

    float *bgr = (float *)malloc((size_t)pad_h * (size_t)pad_w * 3u * sizeof(float));
    float *s2a = (float *)malloc((size_t)H2 * (size_t)W2 * (size_t)ctx->m0_c0_co * sizeof(float));
    float *s2b = (float *)malloc((size_t)H2 * (size_t)W2 * (size_t)ctx->m0_c2.c * sizeof(float));
    float *s4a = (float *)malloc((size_t)H4 * (size_t)W4 * 64u * sizeof(float));
    float *s4b = (float *)malloc((size_t)H4 * (size_t)W4 * 64u * sizeof(float));
    float *c3  = (float *)malloc((size_t)H8 * (size_t)W8 * 64u * sizeof(float));
    float *s8t = (float *)malloc((size_t)H8 * (size_t)W8 * 64u * sizeof(float));
    float *c4  = (float *)malloc((size_t)H16 * (size_t)W16 * 64u * sizeof(float));
    float *s16t = (float *)malloc((size_t)H16 * (size_t)W16 * 64u * sizeof(float));
    float *c5  = (float *)malloc((size_t)H32 * (size_t)W32 * 64u * sizeof(float));
    float *s32t = (float *)malloc((size_t)H32 * (size_t)W32 * 64u * sizeof(float));
    float *p5  = (float *)malloc((size_t)H32 * (size_t)W32 * 64u * sizeof(float));
    float *p4  = (float *)malloc((size_t)H16 * (size_t)W16 * 64u * sizeof(float));
    float *p3  = (float *)malloc((size_t)H8 * (size_t)W8 * 64u * sizeof(float));
    if (!bgr || !s2a || !s2b || !s4a || !s4b || !c3 || !s8t || !c4 || !s16t ||
        !c5 || !s32t || !p5 || !p4 || !p3) {
        free(bgr); free(s2a); free(s2b); free(s4a); free(s4b); free(c3); free(s8t);
        free(c4); free(s16t); free(c5); free(s32t); free(p5); free(p4); free(p3);
        return Q4_AUD_ERR_OOM;
    }

    resize_to_bgr_padded(img_hwc3, width, height, is_bgr, in_w, in_h, pad_w, pad_h, bgr);

    /* Stem Conv3x3 stride=2 pad=1 + ReLU (m0.c0): weight [Co, 3*3*3] in C*9 + ky*3 + kx */
    for (uint32_t oy = 0u; oy < H2; oy++) {
        for (uint32_t ox = 0u; ox < W2; ox++) {
            float *dst = s2a + ((size_t)oy * (size_t)W2 + (size_t)ox) * (size_t)ctx->m0_c0_co;
            for (uint32_t co = 0u; co < ctx->m0_c0_co; co++) {
                float acc = ctx->m0_c0_b[co];
                const float *wr = ctx->m0_c0_w + (size_t)co * 27u;
                for (int ky = 0; ky < 3; ky++) {
                    const int64_t iy = (int64_t)(oy * 2u) + (int64_t)ky - 1;
                    if (iy < 0 || iy >= (int64_t)pad_h) continue;
                    for (int kx = 0; kx < 3; kx++) {
                        const int64_t ix = (int64_t)(ox * 2u) + (int64_t)kx - 1;
                        if (ix < 0 || ix >= (int64_t)pad_w) continue;
                        const float *px = bgr + ((size_t)iy * (size_t)pad_w + (size_t)ix) * 3u;
                        const size_t kidx = (size_t)(ky * 3 + kx);
                        acc += px[0] * wr[0u + kidx] + px[1] * wr[9u + kidx] + px[2] * wr[18u + kidx];
                    }
                }
                dst[co] = (acc > 0.0f) ? acc : 0.0f;
            }
        }
    }
    free(bgr);

    int rc = yn_run_sep(ctx, &ctx->m0_c2, s2a, H2, W2, ctx->m0_c0_co, true, s2b);
    free(s2a);
    if (rc == Q4_AUD_OK) {
        yn_maxpool2x2(s2b, H2, W2, ctx->m0_c2.c, s4a);
    }
    free(s2b);

    /* m1 & m2 at stride 4 */
    if (rc == Q4_AUD_OK) rc = yn_run_sep(ctx, &ctx->m[0][0], s4a, H4, W4, ctx->m0_c2.c, true, s4b);
    if (rc == Q4_AUD_OK) rc = yn_run_sep(ctx, &ctx->m[0][1], s4b, H4, W4, ctx->m[0][0].c, true, s4a);
    if (rc == Q4_AUD_OK) rc = yn_run_sep(ctx, &ctx->m[1][0], s4a, H4, W4, ctx->m[0][1].c, true, s4b);
    if (rc == Q4_AUD_OK) rc = yn_run_sep(ctx, &ctx->m[1][1], s4b, H4, W4, ctx->m[1][0].c, true, s4a);

    /* m3 at stride 8 -> c3 */
    if (rc == Q4_AUD_OK) {
        yn_maxpool2x2(s4a, H4, W4, ctx->m[1][1].c, s8t);
        rc = yn_run_sep(ctx, &ctx->m[2][0], s8t, H8, W8, ctx->m[1][1].c, true, c3);
    }
    free(s4a); free(s4b);
    if (rc == Q4_AUD_OK) rc = yn_run_sep(ctx, &ctx->m[2][1], c3, H8, W8, ctx->m[2][0].c, true, s8t);
    /* swap so c3 holds m3 output */
    if (rc == Q4_AUD_OK) memcpy(c3, s8t, (size_t)H8 * (size_t)W8 * (size_t)ctx->m[2][1].c * sizeof(float));

    /* m4 at stride 16 -> c4 */
    if (rc == Q4_AUD_OK) {
        yn_maxpool2x2(c3, H8, W8, ctx->m[2][1].c, s16t);
        rc = yn_run_sep(ctx, &ctx->m[3][0], s16t, H16, W16, ctx->m[2][1].c, true, c4);
    }
    if (rc == Q4_AUD_OK) rc = yn_run_sep(ctx, &ctx->m[3][1], c4, H16, W16, ctx->m[3][0].c, true, s16t);
    if (rc == Q4_AUD_OK) memcpy(c4, s16t, (size_t)H16 * (size_t)W16 * (size_t)ctx->m[3][1].c * sizeof(float));

    /* m5 at stride 32 -> c5 */
    if (rc == Q4_AUD_OK) {
        yn_maxpool2x2(c4, H16, W16, ctx->m[3][1].c, s32t);
        rc = yn_run_sep(ctx, &ctx->m[4][0], s32t, H32, W32, ctx->m[3][1].c, true, c5);
    }
    if (rc == Q4_AUD_OK) rc = yn_run_sep(ctx, &ctx->m[4][1], c5, H32, W32, ctx->m[4][0].c, true, s32t);
    if (rc == Q4_AUD_OK) memcpy(c5, s32t, (size_t)H32 * (size_t)W32 * (size_t)ctx->m[4][1].c * sizeof(float));

    /* FPN Neck: p5 = n2(c5), p4 = n1(c4 + up(p5)), p3 = n0(c3 + up(p4)) */
    if (rc == Q4_AUD_OK) rc = yn_run_sep(ctx, &ctx->n[2], c5, H32, W32, ctx->m[4][1].c, true, p5);
    if (rc == Q4_AUD_OK) {
        yn_upsample2x_add(p5, H32, W32, c4, H16, W16, ctx->n[2].c, s16t);
        rc = yn_run_sep(ctx, &ctx->n[1], s16t, H16, W16, ctx->n[2].c, true, p4);
    }
    if (rc == Q4_AUD_OK) {
        yn_upsample2x_add(p4, H16, W16, c3, H8, W8, ctx->n[1].c, s8t);
        rc = yn_run_sep(ctx, &ctx->n[0], s8t, H8, W8, ctx->n[1].c, true, p3);
    }
    free(c3); free(s8t); free(c4); free(s16t); free(c5); free(s32t);
    if (rc != Q4_AUD_OK) {
        free(p5); free(p4); free(p3);
        return rc;
    }

    /* Multi-scale heads & anchor decode */
    const float *feats[3] = { p3, p4, p5 };
    const uint32_t Hs[3]  = { H8, H16, H32 };
    const uint32_t Ws[3]  = { W8, W16, W32 };
    const float scale_x   = (float)width / (float)in_w;
    const float scale_y   = (float)height / (float)in_h;

    q4_av_face_det_t *cands = NULL;
    uint32_t n_cands = 0u, cap_cands = 0u;

    for (int s = 0; s < 3; s++) {
        const uint32_t H = Hs[s], W = Ws[s], M = H * W;
        const uint32_t stride = ctx->strides[s];
        const uint32_t head_c = ctx->has_sh ? ctx->sh[s].c : ctx->n[s].c;
        float *o_sh   = ctx->has_sh ? (float *)malloc((size_t)M * (size_t)head_c * sizeof(float)) : NULL;
        float *o_cls  = (float *)malloc((size_t)M * 1u * sizeof(float));
        float *o_obj  = (float *)malloc((size_t)M * 1u * sizeof(float));
        float *o_bbox = (float *)malloc((size_t)M * 4u * sizeof(float));
        float *o_kps  = ctx->has_kps ? (float *)malloc((size_t)M * 10u * sizeof(float)) : NULL;
        if ((ctx->has_sh && !o_sh) || !o_cls || !o_obj || !o_bbox || (ctx->has_kps && !o_kps)) {
            free(o_sh); free(o_cls); free(o_obj); free(o_bbox); free(o_kps);
            free(p5); free(p4); free(p3); free(cands);
            return Q4_AUD_ERR_OOM;
        }
        const float *head_in = feats[s];
        if (ctx->has_sh) {
            rc = yn_run_sep(ctx, &ctx->sh[s], feats[s], H, W, ctx->n[s].c, true, o_sh);
            head_in = o_sh;
        } else {
            rc = Q4_AUD_OK;
        }
        if (rc == Q4_AUD_OK) rc = yn_run_sep(ctx, &ctx->cls[s], head_in, H, W, head_c, false, o_cls);
        if (rc == Q4_AUD_OK) rc = yn_run_sep(ctx, &ctx->obj[s], head_in, H, W, head_c, false, o_obj);
        if (rc == Q4_AUD_OK) rc = yn_run_sep(ctx, &ctx->bbox[s], head_in, H, W, head_c, false, o_bbox);
        if (rc == Q4_AUD_OK && ctx->has_kps) rc = yn_run_sep(ctx, &ctx->kps[s], head_in, H, W, head_c, false, o_kps);
        free(o_sh);
        o_sh = NULL;
        if (rc != Q4_AUD_OK) {
            free(o_cls); free(o_obj); free(o_bbox); free(o_kps);
            free(p5); free(p4); free(p3); free(cands);
            return rc;
        }

        for (uint32_t r = 0u; r < H; r++) {
            for (uint32_t c = 0u; c < W; c++) {
                const uint32_t idx = r * W + c;
                const float cs = av_sigmoidf(o_cls[idx]);
                const float os = av_sigmoidf(o_obj[idx]);
                const float sc = sqrtf(cs * os);
                if (!isfinite(sc) || sc < score_thr) continue;

                const float *bb = o_bbox + (size_t)idx * 4u;
                const float *kp = ctx->has_kps ? (o_kps + (size_t)idx * 10u) : NULL;
                if (!isfinite(bb[0]) || !isfinite(bb[1]) || !isfinite(bb[2]) || !isfinite(bb[3])) continue;
                float bw_log = bb[2];
                float bh_log = bb[3];
                if (bw_log < -20.0f) bw_log = -20.0f;
                if (bw_log >  20.0f) bw_log =  20.0f;
                if (bh_log < -20.0f) bh_log = -20.0f;
                if (bh_log >  20.0f) bh_log =  20.0f;
                const float cx  = ((float)c + bb[0]) * (float)stride;
                const float cy  = ((float)r + bb[1]) * (float)stride;
                const float bw  = expf(bw_log) * (float)stride;
                const float bh  = expf(bh_log) * (float)stride;
                if (!isfinite(cx) || !isfinite(cy) || !isfinite(bw) || !isfinite(bh)) continue;

                if (n_cands == cap_cands) {
                    uint32_t nc = 0u;
                    size_t cand_bytes = 0u;
                    if (cap_cands == 0u) {
                        nc = 32u;
                    } else if (!av_mul_u32_ok(cap_cands, 2u, &nc)) {
                        free(o_cls); free(o_obj); free(o_bbox); free(o_kps);
                        free(p5); free(p4); free(p3); free(cands);
                        return Q4_AUD_ERR_OOM;
                    }
                    if (!av_mul_size_ok((size_t)nc, sizeof(*cands), &cand_bytes)) {
                        free(o_cls); free(o_obj); free(o_bbox); free(o_kps);
                        free(p5); free(p4); free(p3); free(cands);
                        return Q4_AUD_ERR_OOM;
                    }
                    q4_av_face_det_t *tmp = (q4_av_face_det_t *)realloc(cands, cand_bytes);
                    if (!tmp) {
                        free(o_cls); free(o_obj); free(o_bbox); free(o_kps);
                        free(p5); free(p4); free(p3); free(cands);
                        return Q4_AUD_ERR_OOM;
                    }
                    cands = tmp;
                    cap_cands = nc;
                }
                q4_av_face_det_t *d = &cands[n_cands++];
                d->x     = (cx - bw * 0.5f) * scale_x;
                d->y     = (cy - bh * 0.5f) * scale_y;
                d->w     = bw * scale_x;
                d->h     = bh * scale_y;
                d->score = sc;
                if (kp) {
                    for (int k = 0; k < 5; k++) {
                        d->lm[2 * k + 0] = ((float)c + kp[2 * k + 0]) * (float)stride * scale_x;
                        d->lm[2 * k + 1] = ((float)r + kp[2 * k + 1]) * (float)stride * scale_y;
                    }
                } else {
                    memset(d->lm, 0, sizeof(d->lm));
                }
            }
        }
        free(o_cls); free(o_obj); free(o_bbox); free(o_kps);
    }
    free(p5); free(p4); free(p3);

    /* Greedy NMS */
    uint32_t n_kept = 0u;
    if (n_cands > 0u) {
        qsort(cands, (size_t)n_cands, sizeof(*cands), cmp_det_desc);
        for (uint32_t i = 0u; i < n_cands && n_kept < max_dets; i++) {
            bool sup = false;
            for (uint32_t j = 0u; j < n_kept; j++) {
                if (det_iou(&cands[i], &out_dets[j]) > nms_thr) { sup = true; break; }
            }
            if (!sup) out_dets[n_kept++] = cands[i];
        }
    }
    free(cands);
    *out_n_dets = n_kept;
    return Q4_AUD_OK;
}

/* =========================================================================
 * 2. LR-ASD Pure-C11 Active Speaker Scorer (Split 2D/3D Conv + 13-MFCC + BiGRU)
 * ========================================================================= */

typedef struct lrasd_blk_s {
    av_conv_w_t c1; /* m1 (5x1) or s1 (1x5x5) */
    av_conv_w_t c2; /* m2 (3x1) or s2 (1x3x3) */
    av_conv_w_t t1; /* 1x5 or 5x1x1 */
    av_conv_w_t t2; /* 1x3 or 3x1x1 */
} lrasd_blk_t;

typedef struct lrasd_gru_s {
    const q4_audio_tensor_entry_t *wih;
    const q4_audio_tensor_entry_t *whh;
    float                         *bih;
    float                         *bhh;
    uint32_t                       in_dim;
    uint32_t                       hid;
} lrasd_gru_t;

struct q4_av_lrasd_ctx_s {
    q4_audio_file_t *file;
    int              n_threads;

    uint32_t sample_rate;
    uint32_t fps;
    uint32_t mfcc_numcep;
    uint32_t mfcc_nfilt;
    uint32_t mfcc_winlen;
    uint32_t mfcc_hop;
    uint32_t mfcc_nfft;
    float    mfcc_preemph;
    uint32_t visual_size;
    float    visual_mean;
    float    visual_std;
    float    crop_scale;
    float    margin_thr;
    float    active_thr;

    float      *mfcc_fb;     /* [26, 257] */
    float      *mfcc_dct;    /* [13, 26] */
    float      *mfcc_lifter; /* [13] */

    lrasd_blk_t ae[3];
    lrasd_blk_t ve[3];
    av_conv_w_t fus;
    lrasd_gru_t gru_fw;
    lrasd_gru_t gru_bw;
    av_conv_w_t det_att;
    float      *fc_w; /* [2, 128] */
    float      *fc_b; /* [2] */
    uint32_t    fc_in;
};

static void lrasd_free_blk(lrasd_blk_t *b) {
    av_free_conv(&b->c1);
    av_free_conv(&b->c2);
    av_free_conv(&b->t1);
    av_free_conv(&b->t2);
}

static bool lrasd_load_gru(const q4_audio_file_t *f, const char *prefix, lrasd_gru_t *g) {
    char nm[64];
    snprintf(nm, sizeof(nm), "%s.wih", prefix);
    g->wih = q4_aud_find_tensor(f, nm);
    snprintf(nm, sizeof(nm), "%s.whh", prefix);
    g->whh = q4_aud_find_tensor(f, nm);
    if (!g->wih || !g->whh || !q4_aud_tensor_data(f, g->wih) || !q4_aud_tensor_data(f, g->whh) ||
        g->wih->n_dims != 2u || g->whh->n_dims != 2u ||
        g->wih->dims[0] == 0u || g->wih->dims[1] == 0u || g->whh->dims[1] == 0u ||
        g->whh->dims[1] > LRASD_MAX_GRU_HID ||
        g->wih->dims[0] != g->whh->dims[0] || (g->whh->dims[0] % 3u) != 0u ||
        g->whh->dims[0] != g->whh->dims[1] * 3u) {
        return false;
    }
    g->hid    = g->whh->dims[1];
    g->in_dim = g->wih->dims[1];
    snprintf(nm, sizeof(nm), "%s.bih", prefix);
    if (!av_load_f32(f, nm, (size_t)(3u * g->hid), &g->bih)) return false;
    snprintf(nm, sizeof(nm), "%s.bhh", prefix);
    if (!av_load_f32(f, nm, (size_t)(3u * g->hid), &g->bhh)) {
        free(g->bih); g->bih = NULL;
        return false;
    }
    return true;
}

void q4_av_lrasd_close(q4_av_lrasd_ctx_t *ctx) {
    if (!ctx) return;
    free(ctx->mfcc_fb);
    free(ctx->mfcc_dct);
    free(ctx->mfcc_lifter);
    for (int i = 0; i < 3; i++) {
        lrasd_free_blk(&ctx->ae[i]);
        lrasd_free_blk(&ctx->ve[i]);
    }
    av_free_conv(&ctx->fus);
    free(ctx->gru_fw.bih); free(ctx->gru_fw.bhh);
    free(ctx->gru_bw.bih); free(ctx->gru_bw.bhh);
    av_free_conv(&ctx->det_att);
    free(ctx->fc_w);
    free(ctx->fc_b);
    if (ctx->file) q4_aud_file_close(ctx->file);
    free(ctx);
    q4_aud_scratch_release();
}

int q4_av_lrasd_open(const char *q4aud_path,
                     bool verify_sha256,
                     int n_threads,
                     q4_av_lrasd_ctx_t **out_ctx,
                     char *err_buf,
                     size_t err_cap) {
    if (out_ctx) *out_ctx = NULL;
    if (!q4aud_path || !q4aud_path[0] || !out_ctx) {
        vasd_set_err(err_buf, err_cap, "q4_av_lrasd_open: invalid arguments");
        return Q4_AUD_ERR_ARG;
    }

    q4_audio_file_t *f = NULL;
    int rc = q4_aud_file_open(q4aud_path, verify_sha256, &f, err_buf, err_cap);
    if (rc != Q4_AUD_OK) return rc;
    if (f->hdr.model_kind != (uint32_t)Q4_AUD_MODEL_AV_LRASD) {
        q4_aud_file_close(f);
        vasd_set_err(err_buf, err_cap, "q4_av_lrasd_open: unexpected Q4AU model_kind");
        return Q4_AUD_ERR_FORMAT;
    }

    q4_av_lrasd_ctx_t *ctx = (q4_av_lrasd_ctx_t *)calloc(1u, sizeof(*ctx));
    if (!ctx) {
        q4_aud_file_close(f);
        vasd_set_err(err_buf, err_cap, "q4_av_lrasd_open: OOM");
        return Q4_AUD_ERR_OOM;
    }
    ctx->file      = f;
    ctx->n_threads = (n_threads > 0) ? n_threads : 4;

    const char *mj = f->meta_json;
    ctx->sample_rate  = (f->hdr.sample_rate > 0u) ? f->hdr.sample_rate : 16000u;
    ctx->fps          = 25u;
    ctx->mfcc_numcep  = 13u;
    ctx->mfcc_nfilt   = 26u;
    ctx->mfcc_winlen  = 400u;
    ctx->mfcc_hop     = 160u;
    ctx->mfcc_nfft    = 512u;
    ctx->mfcc_preemph = 0.97f;
    ctx->visual_size  = 112u;
    ctx->visual_mean  = 0.4161f;
    ctx->visual_std   = 0.1688f;
    ctx->crop_scale   = 0.40f;
    ctx->margin_thr   = 0.35f;
    ctx->active_thr   = 0.0f;
    (void)q4_aud_meta_get_u32(mj, "fps", &ctx->fps);
    (void)q4_aud_meta_get_u32(mj, "mfcc_numcep", &ctx->mfcc_numcep);
    (void)q4_aud_meta_get_u32(mj, "mfcc_nfilt", &ctx->mfcc_nfilt);
    (void)q4_aud_meta_get_u32(mj, "mfcc_winlen", &ctx->mfcc_winlen);
    (void)q4_aud_meta_get_u32(mj, "mfcc_hop", &ctx->mfcc_hop);
    (void)q4_aud_meta_get_u32(mj, "mfcc_nfft", &ctx->mfcc_nfft);
    (void)q4_aud_meta_get_f32(mj, "mfcc_preemph", &ctx->mfcc_preemph);
    (void)q4_aud_meta_get_u32(mj, "visual_size", &ctx->visual_size);
    (void)q4_aud_meta_get_f32(mj, "visual_mean", &ctx->visual_mean);
    (void)q4_aud_meta_get_f32(mj, "visual_std", &ctx->visual_std);
    (void)q4_aud_meta_get_f32(mj, "crop_scale", &ctx->crop_scale);
    (void)q4_aud_meta_get_f32(mj, "margin_threshold", &ctx->margin_thr);
    (void)q4_aud_meta_get_f32(mj, "active_threshold", &ctx->active_thr);

    if (ctx->sample_rate == 0u || ctx->sample_rate > 48000u ||
        ctx->fps == 0u || ctx->fps > 120u ||
        ctx->mfcc_nfft < 16u || ctx->mfcc_nfft > 4096u || (ctx->mfcc_nfft & (ctx->mfcc_nfft - 1u)) != 0u ||
        ctx->mfcc_winlen == 0u || ctx->mfcc_winlen > ctx->mfcc_nfft ||
        ctx->mfcc_hop == 0u || ctx->mfcc_nfilt == 0u || ctx->mfcc_nfilt > 128u ||
        ctx->mfcc_numcep == 0u || ctx->mfcc_numcep > 64u ||
        !isfinite(ctx->mfcc_preemph) ||
        ctx->visual_size != 112u || !isfinite(ctx->visual_mean) ||
        !isfinite(ctx->visual_std) || ctx->visual_std <= 0.0f ||
        !isfinite(ctx->crop_scale) || ctx->crop_scale < 0.0f || ctx->crop_scale > 4.0f ||
        !isfinite(ctx->margin_thr) || !isfinite(ctx->active_thr)) {
        vasd_set_err(err_buf, err_cap, "q4_av_lrasd_open: invalid metadata");
        q4_av_lrasd_close(ctx);
        return Q4_AUD_ERR_FORMAT;
    }

    const size_t n_freqs = (size_t)(ctx->mfcc_nfft / 2u + 1u);
    bool ok = av_load_f32(f, "mfcc.fb", (size_t)ctx->mfcc_nfilt * n_freqs, &ctx->mfcc_fb) &&
              av_load_f32(f, "mfcc.dct", (size_t)ctx->mfcc_numcep * (size_t)ctx->mfcc_nfilt, &ctx->mfcc_dct) &&
              av_load_f32(f, "mfcc.lifter", (size_t)ctx->mfcc_numcep, &ctx->mfcc_lifter) &&
              av_load_conv(f, "fus", &ctx->fus) &&
              lrasd_load_gru(f, "det.fw", &ctx->gru_fw) &&
              lrasd_load_gru(f, "det.bw", &ctx->gru_bw) &&
              av_load_conv(f, "det.att", &ctx->det_att);

    for (int i = 0; ok && i < 3; i++) {
        char p[32];
        snprintf(p, sizeof(p), "ae.b%d.m1", i + 1); ok = ok && av_load_conv(f, p, &ctx->ae[i].c1);
        snprintf(p, sizeof(p), "ae.b%d.m2", i + 1); ok = ok && av_load_conv(f, p, &ctx->ae[i].c2);
        snprintf(p, sizeof(p), "ae.b%d.t1", i + 1); ok = ok && av_load_conv(f, p, &ctx->ae[i].t1);
        snprintf(p, sizeof(p), "ae.b%d.t2", i + 1); ok = ok && av_load_conv(f, p, &ctx->ae[i].t2);
        snprintf(p, sizeof(p), "ve.b%d.s1", i + 1); ok = ok && av_load_conv(f, p, &ctx->ve[i].c1);
        snprintf(p, sizeof(p), "ve.b%d.s2", i + 1); ok = ok && av_load_conv(f, p, &ctx->ve[i].c2);
        snprintf(p, sizeof(p), "ve.b%d.t1", i + 1); ok = ok && av_load_conv(f, p, &ctx->ve[i].t1);
        snprintf(p, sizeof(p), "ve.b%d.t2", i + 1); ok = ok && av_load_conv(f, p, &ctx->ve[i].t2);
    }

    const q4_audio_tensor_entry_t *fcw = q4_aud_find_tensor(f, "fc.w");
    if (!ok || !fcw || fcw->n_dims != 2u || fcw->dims[0] != 2u || fcw->dims[1] == 0u) {
        vasd_set_err(err_buf, err_cap, "q4_av_lrasd_open: missing encoder/detector/fc tensors");
        q4_av_lrasd_close(ctx);
        return Q4_AUD_ERR_FORMAT;
    }
    ctx->fc_in = fcw->dims[1];

    /* Validate exact per-block audio/visual conv chaining, fusion, BiGRU, attention, and FC dims */
    uint32_t ca_ch = 1u, cv_ch = 1u;
    bool topo_ok = true;
    for (int i = 0; topo_ok && i < 3; i++) {
        const lrasd_blk_t *ab = &ctx->ae[i];
        const lrasd_blk_t *vb = &ctx->ve[i];
        topo_ok = (ab->c1.co > 0u && ab->c1.co <= LRASD_MAX_CH && ab->c1.k_in == ca_ch * 5u) &&
                  (ab->c2.co > 0u && ab->c2.co <= LRASD_MAX_CH && ab->c2.k_in == ab->c1.co * 3u) &&
                  (ab->t1.co > 0u && ab->t1.co <= LRASD_MAX_CH && ab->t1.k_in == ab->c2.co * 5u) &&
                  (ab->t2.co > 0u && ab->t2.co <= LRASD_MAX_CH && ab->t2.k_in == ab->t1.co * 3u) &&
                  (vb->c1.co > 0u && vb->c1.co <= LRASD_MAX_CH && vb->c1.k_in == cv_ch * 25u) &&
                  (vb->c2.co > 0u && vb->c2.co <= LRASD_MAX_CH && vb->c2.k_in == vb->c1.co * 9u) &&
                  (vb->t1.co > 0u && vb->t1.co <= LRASD_MAX_CH && vb->t1.k_in == vb->c2.co * 5u) &&
                  (vb->t2.co > 0u && vb->t2.co <= LRASD_MAX_CH && vb->t2.k_in == vb->t1.co * 3u);
        ca_ch = ab->t2.co;
        cv_ch = vb->t2.co;
    }
    if (topo_ok) {
        const uint32_t c_fus = ca_ch + cv_ch;
        const uint32_t ghid  = ctx->gru_fw.hid;
        topo_ok = (ca_ch == cv_ch) &&
                  (ctx->fus.co == c_fus && ctx->fus.k_in == c_fus) &&
                  (ghid > 0u && ghid <= LRASD_MAX_GRU_HID && ctx->gru_bw.hid == ghid) &&
                  (ctx->gru_fw.in_dim == c_fus && ctx->gru_bw.in_dim == c_fus) &&
                  (ctx->det_att.co == 2u * ghid && ctx->det_att.k_in == 2u * ghid) &&
                  (ctx->fc_in == 2u * ghid);
    }
    if (!topo_ok) {
        vasd_set_err(err_buf, err_cap, "q4_av_lrasd_open: inconsistent encoder/fusion/gru/fc dimensions");
        q4_av_lrasd_close(ctx);
        return Q4_AUD_ERR_FORMAT;
    }

    if (!av_load_f32(f, "fc.w", (size_t)(2u * ctx->fc_in), &ctx->fc_w) ||
        !av_load_f32(f, "fc.b", 2u, &ctx->fc_b)) {
        vasd_set_err(err_buf, err_cap, "q4_av_lrasd_open: failed loading fc head");
        q4_av_lrasd_close(ctx);
        return Q4_AUD_ERR_FORMAT;
    }

    *out_ctx = ctx;
    return Q4_AUD_OK;
}

int q4_av_lrasd_extract_mfcc(const q4_av_lrasd_ctx_t *ctx,
                             const float *pcm_16k,
                             size_t n_samples,
                             float **out_mfcc,
                             uint32_t *out_n_frames) {
    if (out_mfcc) *out_mfcc = NULL;
    if (out_n_frames) *out_n_frames = 0u;
    if (!ctx || !pcm_16k || n_samples == 0u || !out_mfcc || !out_n_frames) return Q4_AUD_ERR_ARG;

    const uint32_t flen  = ctx->mfcc_winlen;
    const uint32_t fstep = ctx->mfcc_hop;
    const uint32_t nfft  = ctx->mfcc_nfft;
    const uint32_t nfreq = nfft / 2u + 1u;
    const uint32_t nfilt = ctx->mfcc_nfilt;
    const uint32_t ncep  = ctx->mfcc_numcep;
    const double   pe_c  = (double)ctx->mfcc_preemph;

    uint64_t nframes64 = 1ULL;
    if (n_samples > (size_t)flen) {
        const uint64_t rem = (uint64_t)(n_samples - (size_t)flen);
        nframes64 = ((rem - 1ULL) / (uint64_t)fstep) + 2ULL;
    }
    if (nframes64 == 0ULL || nframes64 > (uint64_t)LRASD_MAX_MFCC_FRAMES) return Q4_AUD_ERR_ARG;
    const uint32_t nframes = (uint32_t)nframes64;
    size_t step_span = 0u, padlen = 0u, pe_bytes = 0u, out_elems = 0u, out_bytes = 0u;
    if (!av_mul_size_ok((size_t)(nframes - 1u), (size_t)fstep, &step_span) ||
        step_span > SIZE_MAX - (size_t)flen) {
        return Q4_AUD_ERR_OOM;
    }
    padlen = step_span + (size_t)flen;
    if (padlen < n_samples || nfft == 0u || nfreq == 0u || nfilt == 0u || ncep == 0u ||
        !av_mul_size_ok(padlen, sizeof(float), &pe_bytes) ||
        !av_mul_size_ok((size_t)nframes, (size_t)ncep, &out_elems) ||
        !av_mul_size_ok(out_elems, sizeof(float), &out_bytes) ||
        out_bytes == 0u) {
        return Q4_AUD_ERR_OOM;
    }

    float *pe    = (float *)calloc(padlen, sizeof(float));
    float *re    = (float *)malloc((size_t)nfft * sizeof(float));
    float *pwr   = (float *)malloc((size_t)nfreq * sizeof(float));
    float *pspec = (float *)malloc((size_t)nfreq * sizeof(float));
    float *lfe   = (float *)malloc((size_t)nfilt * sizeof(float));
    float *out   = (float *)malloc(out_bytes);
    q4_aud_fft_plan_t *fft_plan = q4_aud_fft_plan_create(nfft, false);
    if (!pe || !re || !pwr || !pspec || !lfe || !out || !fft_plan) {
        free(pe); free(re); free(pwr); free(pspec); free(lfe); free(out);
        q4_aud_fft_plan_destroy(fft_plan);
        return Q4_AUD_ERR_OOM;
    }

    /* Scale FP32 [-1,1] to int16 [-32768,32767] matching scipy.io.wavfile + python_speech_features! */
    const double s0 = isfinite(pcm_16k[0]) ? ((double)pcm_16k[0] * 32768.0) : 0.0;
    pe[0] = (float)s0;
    double prev = s0;
    for (size_t i = 1u; i < n_samples; i++) {
        const double cur = isfinite(pcm_16k[i]) ? ((double)pcm_16k[i] * 32768.0) : 0.0;
        pe[i] = (float)(cur - pe_c * prev);
        prev = cur;
    }

    const double inv_nfft = 1.0 / (double)nfft;
    const double eps = 2.2204460492503131e-16;
    for (uint32_t t = 0u; t < nframes; t++) {
        memset(re, 0, (size_t)nfft * sizeof(float));
        memcpy(re, pe + (size_t)t * (size_t)fstep, (size_t)flen * sizeof(float));
        int frc = q4_aud_fft_plan_r2c_power(fft_plan, re, pwr);
        if (frc != Q4_AUD_OK) {
            free(pe); free(re); free(pwr); free(pspec); free(lfe); free(out);
            q4_aud_fft_plan_destroy(fft_plan);
            return frc;
        }
        double energy = 0.0;
        for (uint32_t k = 0u; k < nfreq; k++) {
            const double p = (double)pwr[k] * inv_nfft;
            pspec[k] = (float)p;
            energy += p;
        }
        if (energy <= 0.0) energy = eps;
        for (uint32_t j = 0u; j < nfilt; j++) {
            const float *fb_row = ctx->mfcc_fb + (size_t)j * (size_t)nfreq;
            double acc = 0.0;
            for (uint32_t k = 0u; k < nfreq; k++) acc += (double)fb_row[k] * (double)pspec[k];
            if (acc <= 0.0) acc = eps;
            lfe[j] = (float)log(acc);
        }
        float *dst = out + (size_t)t * (size_t)ncep;
        for (uint32_t c = 0u; c < ncep; c++) {
            const float *dct_row = ctx->mfcc_dct + (size_t)c * (size_t)nfilt;
            double acc = 0.0;
            for (uint32_t j = 0u; j < nfilt; j++) acc += (double)dct_row[j] * (double)lfe[j];
            dst[c] = (float)(acc * (double)ctx->mfcc_lifter[c]);
        }
        dst[0] = (float)log(energy);
    }

    q4_aud_fft_plan_destroy(fft_plan);
    free(pe); free(re); free(pwr); free(pspec); free(lfe);
    *out_mfcc     = out;
    *out_n_frames = nframes;
    return Q4_AUD_OK;
}

typedef struct lrasd_conv2d_ws_s {
    float *col;
    size_t col_cap;
    float *ymc;
    size_t ymc_cap;
} lrasd_conv2d_ws_t;

static void lrasd_conv2d_ws_free(lrasd_conv2d_ws_t *ws) {
    if (!ws) return;
    free(ws->col);
    free(ws->ymc);
    ws->col = NULL; ws->col_cap = 0u;
    ws->ymc = NULL; ws->ymc_cap = 0u;
}

/* Generic 2D conv + ReLU on CHW [Ci, H, W] -> [Co, Ho, Wo], stride=(sh, sw), pad=(ph, pw) */
static int lrasd_conv2d_relu(const q4_audio_file_t *f, const av_conv_w_t *cv,
                             const float *in_chw, uint32_t ci, uint32_t H, uint32_t W,
                             uint32_t kh, uint32_t kw, uint32_t sh, uint32_t sw,
                             uint32_t ph, uint32_t pw, int n_threads, float *out_chw,
                             lrasd_conv2d_ws_t *ws) {
    if (sh == 0u || sw == 0u || kh == 0u || kw == 0u ||
        (uint64_t)H + 2ULL * (uint64_t)ph < (uint64_t)kh ||
        (uint64_t)W + 2ULL * (uint64_t)pw < (uint64_t)kw) {
        return Q4_AUD_ERR_FORMAT;
    }
    const uint64_t Ho64 = ((uint64_t)H + 2ULL * (uint64_t)ph - (uint64_t)kh) / (uint64_t)sh + 1ULL;
    const uint64_t Wo64 = ((uint64_t)W + 2ULL * (uint64_t)pw - (uint64_t)kw) / (uint64_t)sw + 1ULL;
    if (Ho64 == 0ULL || Ho64 > UINT32_MAX || Wo64 == 0ULL || Wo64 > UINT32_MAX) {
        return Q4_AUD_ERR_FORMAT;
    }
    const uint32_t Ho = (uint32_t)Ho64;
    const uint32_t Wo = (uint32_t)Wo64;
    uint32_t M = 0u, khw = 0u, K = 0u;
    size_t col_e = 0u, col_b = 0u, y_e = 0u, y_b = 0u;
    const uint8_t *w_ptr = q4_aud_tensor_data(f, cv->w);
    if (!w_ptr ||
        !av_mul_u32_ok(Ho, Wo, &M) ||
        !av_mul_u32_ok(kh, kw, &khw) ||
        !av_mul_u32_ok(ci, khw, &K) ||
        cv->k_in != K ||
        !av_mul_size_ok((size_t)M, (size_t)K, &col_e) ||
        !av_mul_size_ok(col_e, sizeof(float), &col_b) ||
        !av_mul_size_ok((size_t)M, (size_t)cv->co, &y_e) ||
        !av_mul_size_ok(y_e, sizeof(float), &y_b)) {
        return Q4_AUD_ERR_FORMAT;
    }

    float *col = NULL;
    float *ymc = NULL;
    if (ws) {
        if (col_e > ws->col_cap) {
            float *p = (float *)malloc(col_b);
            if (!p) return Q4_AUD_ERR_OOM;
            free(ws->col);
            ws->col = p; ws->col_cap = col_e;
        }
        if (y_e > ws->ymc_cap) {
            float *p = (float *)malloc(y_b);
            if (!p) return Q4_AUD_ERR_OOM;
            free(ws->ymc);
            ws->ymc = p; ws->ymc_cap = y_e;
        }
        col = ws->col;
        ymc = ws->ymc;
    } else {
        col = (float *)malloc(col_b);
        ymc = (float *)malloc(y_b);
        if (!col || !ymc) { free(col); free(ymc); return Q4_AUD_ERR_OOM; }
    }

    for (uint32_t oh = 0u; oh < Ho; oh++) {
        for (uint32_t ow = 0u; ow < Wo; ow++) {
            float *row = col + ((size_t)oh * (size_t)Wo + (size_t)ow) * (size_t)K;
            size_t p = 0u;
            for (uint32_t c = 0u; c < ci; c++) {
                const float *in_c = in_chw + (size_t)c * (size_t)H * (size_t)W;
                for (uint32_t r = 0u; r < kh; r++) {
                    const int64_t ih = (int64_t)(oh * sh) + (int64_t)r - (int64_t)ph;
                    for (uint32_t s = 0u; s < kw; s++) {
                        const int64_t iw = (int64_t)(ow * sw) + (int64_t)s - (int64_t)pw;
                        row[p++] = (ih >= 0 && ih < (int64_t)H && iw >= 0 && iw < (int64_t)W)
                                       ? in_c[(size_t)ih * (size_t)W + (size_t)iw]
                                       : 0.0f;
                    }
                }
            }
        }
    }

    q4_aud_gemm(q4_aud_tensor_data(f, cv->w), cv->w->qtype, M, cv->co, K, cv->b, col, ymc, n_threads);
    if (!ws) free(col);
    for (uint32_t m = 0u; m < M; m++) {
        const float *src = ymc + (size_t)m * (size_t)cv->co;
        for (uint32_t c = 0u; c < cv->co; c++) {
            const float v = src[c];
            out_chw[(size_t)c * (size_t)M + (size_t)m] = (v > 0.0f) ? v : 0.0f;
        }
    }
    if (!ws) free(ymc);
    return Q4_AUD_OK;
}

/* Temporal 1D conv (kt, 1, 1) + ReLU across [T, C, H, W] (frame-major!) */
static int lrasd_conv_temp_relu(const q4_audio_file_t *f, const av_conv_w_t *cv,
                                const float *in_tchw, uint32_t T, uint32_t C, uint32_t H, uint32_t W,
                                uint32_t kt, int n_threads, float *out_tchw) {
    const uint32_t pad = kt / 2u;
    uint32_t HW = 0u, K = 0u;
    size_t col_e = 0u, col_b = 0u, y_e = 0u, y_b = 0u;
    const uint8_t *w_ptr = q4_aud_tensor_data(f, cv->w);
    if (!w_ptr || T == 0u || C == 0u || H == 0u || W == 0u || kt == 0u || cv->co == 0u ||
        !av_mul_u32_ok(H, W, &HW) ||
        !av_mul_u32_ok(C, kt, &K) ||
        cv->k_in != K ||
        !av_mul_size_ok((size_t)HW, (size_t)K, &col_e) ||
        !av_mul_size_ok(col_e, sizeof(float), &col_b) ||
        !av_mul_size_ok((size_t)HW, (size_t)cv->co, &y_e) ||
        !av_mul_size_ok(y_e, sizeof(float), &y_b) ||
        col_b == 0u || y_b == 0u) {
        return Q4_AUD_ERR_FORMAT;
    }

    float *col = (float *)malloc(col_b);
    float *ymc = (float *)malloc(y_b);
    if (!col || !ymc) { free(col); free(ymc); return Q4_AUD_ERR_OOM; }

    for (uint32_t t = 0u; t < T; t++) {
        /* Weight order in PyTorch Conv3d [Co, Ci, kt, 1, 1] -> [Co, Ci * kt] (c outer, k inner) */
        for (uint32_t hw = 0u; hw < HW; hw++) {
            float *row = col + (size_t)hw * (size_t)K;
            for (uint32_t c = 0u; c < C; c++) {
                for (uint32_t k = 0u; k < kt; k++) {
                    const int64_t ti = (int64_t)t + (int64_t)k - (int64_t)pad;
                    row[(size_t)c * (size_t)kt + (size_t)k] =
                        (ti >= 0 && ti < (int64_t)T)
                            ? in_tchw[((size_t)ti * (size_t)C + (size_t)c) * (size_t)HW + (size_t)hw]
                            : 0.0f;
                }
            }
        }
        q4_aud_gemm(q4_aud_tensor_data(f, cv->w), cv->w->qtype, HW, cv->co, K, cv->b, col, ymc, n_threads);
        float *dst_t = out_tchw + (size_t)t * (size_t)cv->co * (size_t)HW;
        for (uint32_t hw = 0u; hw < HW; hw++) {
            const float *src = ymc + (size_t)hw * (size_t)cv->co;
            for (uint32_t c = 0u; c < cv->co; c++) {
                const float v = src[c];
                dst_t[(size_t)c * (size_t)HW + (size_t)hw] = (v > 0.0f) ? v : 0.0f;
            }
        }
    }
    free(col);
    free(ymc);
    return Q4_AUD_OK;
}

static int lrasd_run_fusion(const q4_audio_file_t *f, const av_conv_w_t *cv,
                            const float *x1, const float *x2, uint32_t T, uint32_t c_half,
                            int n_threads, float *out_tc) {
    uint32_t C = 0u;
    size_t tc_e = 0u, tc_b = 0u;
    if (T == 0u || c_half == 0u ||
        !av_mul_u32_ok(c_half, 2u, &C) || cv->co != C || cv->k_in != C ||
        !av_mul_size_ok((size_t)T, (size_t)C, &tc_e) ||
        !av_mul_size_ok(tc_e, sizeof(float), &tc_b) ||
        tc_b == 0u) {
        return Q4_AUD_ERR_FORMAT;
    }
    float *cat = (float *)malloc(tc_b);
    float *att = (float *)malloc(tc_b);
    if (!cat || !att) { free(cat); free(att); return Q4_AUD_ERR_OOM; }

    for (uint32_t t = 0u; t < T; t++) {
        memcpy(cat + (size_t)t * (size_t)C, x1 + (size_t)t * (size_t)c_half, (size_t)c_half * sizeof(float));
        memcpy(cat + (size_t)t * (size_t)C + (size_t)c_half, x2 + (size_t)t * (size_t)c_half, (size_t)c_half * sizeof(float));
    }
    q4_aud_gemm(q4_aud_tensor_data(f, cv->w), cv->w->qtype, T, C, C, cv->b, cat, att, n_threads);
    for (size_t i = 0u; i < (size_t)T * (size_t)C; i++) {
        out_tc[i] = cat[i] * av_sigmoidf(att[i]);
    }
    free(cat);
    free(att);
    return Q4_AUD_OK;
}

static void lrasd_gru_recurrence(const q4_audio_file_t *f, const lrasd_gru_t *g,
                                 const float *ih_all, uint32_t T, bool reverse,
                                 float *hh_cur, float *h_prev, float *out_th) {
    const uint32_t H = g->hid;
    memset(h_prev, 0, (size_t)H * sizeof(float));
    for (uint32_t step = 0u; step < T; step++) {
        const uint32_t t = reverse ? (T - 1u - step) : step;
        q4_aud_gemv(q4_aud_tensor_data(f, g->whh), g->whh->qtype,
                    3u * H, H, g->bhh, h_prev, hh_cur, 1);
        const float *ih = ih_all + (size_t)t * (size_t)(3u * H);
        float *ho = out_th + (size_t)t * (size_t)H;
        for (uint32_t j = 0u; j < H; j++) {
            const float r = av_sigmoidf(ih[j] + hh_cur[j]);
            const float z = av_sigmoidf(ih[H + j] + hh_cur[H + j]);
            const float n = tanhf(ih[2u * H + j] + r * hh_cur[2u * H + j]);
            const float hn = (1.0f - z) * n + z * h_prev[j];
            ho[j] = hn;
            h_prev[j] = hn;
        }
    }
}

typedef struct lrasd_bigru_par_s {
    const q4_audio_file_t *f;
    const lrasd_gru_t     *g[2];
    const float           *ih[2];
    float                 *hh_cur[2];
    float                 *h_prev[2];
    float                 *out_th[2];
    uint32_t               T;
} lrasd_bigru_par_t;

static void lrasd_bigru_rec_worker(void *arg, int tid, int nt) {
    const lrasd_bigru_par_t *p = (const lrasd_bigru_par_t *)arg;
    for (int d = tid; d < 2; d += nt) {
        lrasd_gru_recurrence(p->f, p->g[d], p->ih[d], p->T, (d == 1),
                             p->hh_cur[d], p->h_prev[d], p->out_th[d]);
    }
}

/* Parallel BiGRU: runs both wih GEMMs with full n_threads, then executes forward
 * and backward sequential T-step recurrences concurrently on 2 threads! */
static int lrasd_run_bigru(const q4_audio_file_t *f,
                           const lrasd_gru_t *g_fw,
                           const lrasd_gru_t *g_bw,
                           const float *in_tc,
                           uint32_t T,
                           int n_threads,
                           float *out_fw,
                           float *out_bw) {
    if (!g_fw || !g_bw || g_fw->hid == 0u || g_bw->hid != g_fw->hid || T == 0u) {
        return Q4_AUD_ERR_FORMAT;
    }
    const uint32_t H = g_fw->hid;
    uint32_t h3 = 0u;
    size_t ih_e = 0u, ih_b = 0u, hh_b = 0u;
    if (!av_mul_u32_ok(H, 3u, &h3) ||
        !av_mul_size_ok((size_t)T, (size_t)h3, &ih_e) ||
        !av_mul_size_ok(ih_e, sizeof(float), &ih_b) ||
        !av_mul_size_ok((size_t)h3, sizeof(float), &hh_b)) {
        return Q4_AUD_ERR_OOM;
    }
    float *ih_fw   = (float *)malloc(ih_b);
    float *ih_bw   = (float *)malloc(ih_b);
    float *hh_fw   = (float *)malloc(hh_b);
    float *hh_bw   = (float *)malloc(hh_b);
    float *hp_fw   = (float *)malloc((size_t)H * sizeof(float));
    float *hp_bw   = (float *)malloc((size_t)H * sizeof(float));
    if (!ih_fw || !ih_bw || !hh_fw || !hh_bw || !hp_fw || !hp_bw) {
        free(ih_fw); free(ih_bw); free(hh_fw); free(hh_bw); free(hp_fw); free(hp_bw);
        return Q4_AUD_ERR_OOM;
    }

    q4_aud_gemm(q4_aud_tensor_data(f, g_fw->wih), g_fw->wih->qtype,
                T, 3u * H, g_fw->in_dim, g_fw->bih, in_tc, ih_fw, n_threads);
    q4_aud_gemm(q4_aud_tensor_data(f, g_bw->wih), g_bw->wih->qtype,
                T, 3u * H, g_bw->in_dim, g_bw->bih, in_tc, ih_bw, n_threads);

    lrasd_bigru_par_t bp = {
        f, { g_fw, g_bw }, { ih_fw, ih_bw }, { hh_fw, hh_bw }, { hp_fw, hp_bw }, { out_fw, out_bw }, T
    };
    if (n_threads >= 2 && T >= 4u) {
        q4_aud_parallel_for(lrasd_bigru_rec_worker, &bp, 2);
    } else {
        lrasd_bigru_rec_worker(&bp, 0, 1);
    }

    free(ih_fw); free(ih_bw); free(hh_fw); free(hh_bw); free(hp_fw); free(hp_bw);
    return Q4_AUD_OK;
}

int q4_av_lrasd_score_track(const q4_av_lrasd_ctx_t *ctx,
                            const uint8_t *luma_112x112_seq,
                            uint32_t n_frames,
                            const float *pcm_16k,
                            size_t n_samples,
                            float *out_frame_scores_opt,
                            float *out_mean_score) {
    if (!ctx || !luma_112x112_seq || n_frames == 0u || n_frames > LRASD_MAX_TRACK_FRAMES ||
        !pcm_16k || n_samples == 0u || !out_mean_score) {
        return Q4_AUD_ERR_ARG;
    }

    /* 1. Extract 13-MFCC aligned to T_a = 4 * n_frames (100 fps vs 25 fps) */
    float *mfcc_raw = NULL;
    uint32_t mfcc_n = 0u;
    int rc = q4_av_lrasd_extract_mfcc(ctx, pcm_16k, n_samples, &mfcc_raw, &mfcc_n);
    if (rc != Q4_AUD_OK) return rc;

    const uint32_t ncep = ctx->mfcc_numcep;
    const uint32_t Ta   = n_frames * 4u;
    /* Audio input layout: [1, 13, Ta] (CHW with C=1, H=13, W=Ta) */
    float *xa = (float *)calloc((size_t)ncep * (size_t)Ta, sizeof(float));
    if (!xa) { free(mfcc_raw); return Q4_AUD_ERR_OOM; }
    for (uint32_t t = 0u; t < Ta; t++) {
        const uint32_t src_t = (t < mfcc_n) ? t : (mfcc_n - 1u);
        for (uint32_t c = 0u; c < ncep; c++) {
            xa[(size_t)c * (size_t)Ta + (size_t)t] = mfcc_raw[(size_t)src_t * (size_t)ncep + (size_t)c];
        }
    }
    free(mfcc_raw);

    /* 2. Audio Encoder: 3 Audio_Blocks + 2 temporal MaxPools (1x3, s=1x2, p=0x1) */
    lrasd_conv2d_ws_t c2d_ws;
    memset(&c2d_ws, 0, sizeof(c2d_ws));
    uint32_t ca = 1u, wa = Ta;
    for (int blk = 0; blk < 3; blk++) {
        const lrasd_blk_t *ab = &ctx->ae[blk];
        float *t1 = (float *)malloc((size_t)ab->c1.co * (size_t)ncep * (size_t)wa * sizeof(float));
        float *t2 = (float *)malloc((size_t)ab->c2.co * (size_t)ncep * (size_t)wa * sizeof(float));
        if (!t1 || !t2) { lrasd_conv2d_ws_free(&c2d_ws); free(xa); free(t1); free(t2); return Q4_AUD_ERR_OOM; }

        rc = lrasd_conv2d_relu(ctx->file, &ab->c1, xa, ca, ncep, wa, 5u, 1u, 1u, 1u, 2u, 0u, ctx->n_threads, t1, &c2d_ws);
        free(xa); xa = NULL;
        if (rc == Q4_AUD_OK) rc = lrasd_conv2d_relu(ctx->file, &ab->c2, t1, ab->c1.co, ncep, wa, 3u, 1u, 1u, 1u, 1u, 0u, ctx->n_threads, t2, &c2d_ws);
        free(t1);
        if (rc != Q4_AUD_OK) { lrasd_conv2d_ws_free(&c2d_ws); free(t2); return rc; }

        t1 = (float *)malloc((size_t)ab->t1.co * (size_t)ncep * (size_t)wa * sizeof(float));
        if (!t1) { lrasd_conv2d_ws_free(&c2d_ws); free(t2); return Q4_AUD_ERR_OOM; }
        rc = lrasd_conv2d_relu(ctx->file, &ab->t1, t2, ab->c2.co, ncep, wa, 1u, 5u, 1u, 1u, 0u, 2u, ctx->n_threads, t1, &c2d_ws);
        free(t2);
        if (rc != Q4_AUD_OK) { lrasd_conv2d_ws_free(&c2d_ws); free(t1); return rc; }

        t2 = (float *)malloc((size_t)ab->t2.co * (size_t)ncep * (size_t)wa * sizeof(float));
        if (!t2) { lrasd_conv2d_ws_free(&c2d_ws); free(t1); return Q4_AUD_ERR_OOM; }
        rc = lrasd_conv2d_relu(ctx->file, &ab->t2, t1, ab->t1.co, ncep, wa, 1u, 3u, 1u, 1u, 0u, 1u, ctx->n_threads, t2, &c2d_ws);
        free(t1);
        if (rc != Q4_AUD_OK) { lrasd_conv2d_ws_free(&c2d_ws); free(t2); return rc; }

        ca = ab->t2.co;
        if (blk < 2) {
            const uint32_t wn = (wa + 2u - 3u) / 2u + 1u;
            xa = (float *)malloc((size_t)ca * (size_t)ncep * (size_t)wn * sizeof(float));
            if (!xa) { lrasd_conv2d_ws_free(&c2d_ws); free(t2); return Q4_AUD_ERR_OOM; }
            for (uint32_t c = 0u; c < ca; c++) {
                for (uint32_t m = 0u; m < ncep; m++) {
                    const float *sr = t2 + ((size_t)c * (size_t)ncep + (size_t)m) * (size_t)wa;
                    float *dr = xa + ((size_t)c * (size_t)ncep + (size_t)m) * (size_t)wn;
                    for (uint32_t ow = 0u; ow < wn; ow++) {
                        float mx = -FLT_MAX;
                        for (int k = 0; k < 3; k++) {
                            const int64_t iw = (int64_t)(ow * 2u) + (int64_t)k - 1;
                            if (iw >= 0 && iw < (int64_t)wa && sr[iw] > mx) mx = sr[iw];
                        }
                        dr[ow] = mx;
                    }
                }
            }
            free(t2);
            wa = wn;
        } else {
            xa = t2;
        }
    }

    /* Mean over MFCC dim (13) -> emb_a [n_frames, ca] */
    float *emb_a = (float *)malloc((size_t)n_frames * (size_t)ca * sizeof(float));
    if (!emb_a) { lrasd_conv2d_ws_free(&c2d_ws); free(xa); return Q4_AUD_ERR_OOM; }
    const float inv_ncep = 1.0f / (float)ncep;
    for (uint32_t t = 0u; t < n_frames; t++) {
        const uint32_t wt = (t < wa) ? t : (wa - 1u);
        for (uint32_t c = 0u; c < ca; c++) {
            float sum = 0.0f;
            for (uint32_t m = 0u; m < ncep; m++) {
                sum += xa[((size_t)c * (size_t)ncep + (size_t)m) * (size_t)wa + (size_t)wt];
            }
            emb_a[(size_t)t * (size_t)ca + (size_t)c] = sum * inv_ncep;
        }
    }
    free(xa);

    /* 3. Visual Encoder: [T, 1, 112, 112] -> 3 Visual_Blocks + 2 spatial MaxPools -> AdaptiveMaxPool */
    uint32_t hv = ctx->visual_size, wv = ctx->visual_size, cv = 1u;
    float *xv = (float *)malloc((size_t)n_frames * (size_t)hv * (size_t)wv * sizeof(float));
    if (!xv) { lrasd_conv2d_ws_free(&c2d_ws); free(emb_a); return Q4_AUD_ERR_OOM; }
    const float inv255 = 1.0f / 255.0f;
    const float inv_std = 1.0f / ctx->visual_std;
    for (size_t i = 0u; i < (size_t)n_frames * (size_t)hv * (size_t)wv; i++) {
        xv[i] = ((float)luma_112x112_seq[i] * inv255 - ctx->visual_mean) * inv_std;
    }

    for (int blk = 0; blk < 3; blk++) {
        const lrasd_blk_t *vb = &ctx->ve[blk];
        const uint32_t st = (blk == 0) ? 2u : 1u;
        const uint32_t h1 = (hv + 4u - 5u) / st + 1u;
        const uint32_t w1 = (wv + 4u - 5u) / st + 1u;
        size_t b1_e = 0u, b1_b = 0u, b2_e = 0u, b2_b = 0u;
        if (!av_mul_size4_ok((size_t)n_frames, (size_t)vb->c1.co, (size_t)h1, (size_t)w1, &b1_e) ||
            !av_mul_size_ok(b1_e, sizeof(float), &b1_b) ||
            !av_mul_size4_ok((size_t)n_frames, (size_t)vb->c2.co, (size_t)h1, (size_t)w1, &b2_e) ||
            !av_mul_size_ok(b2_e, sizeof(float), &b2_b)) {
            lrasd_conv2d_ws_free(&c2d_ws); free(emb_a); free(xv);
            return Q4_AUD_ERR_OOM;
        }

        float *b1 = (float *)malloc(b1_b);
        float *b2 = (float *)malloc(b2_b);
        if (!b1 || !b2) { lrasd_conv2d_ws_free(&c2d_ws); free(emb_a); free(xv); free(b1); free(b2); return Q4_AUD_ERR_OOM; }

        for (uint32_t t = 0u; t < n_frames; t++) {
            rc = lrasd_conv2d_relu(ctx->file, &vb->c1,
                                   xv + (size_t)t * (size_t)cv * (size_t)hv * (size_t)wv,
                                   cv, hv, wv, 5u, 5u, st, st, 2u, 2u, ctx->n_threads,
                                   b1 + (size_t)t * (size_t)vb->c1.co * (size_t)h1 * (size_t)w1,
                                   &c2d_ws);
            if (rc != Q4_AUD_OK) break;
            rc = lrasd_conv2d_relu(ctx->file, &vb->c2,
                                   b1 + (size_t)t * (size_t)vb->c1.co * (size_t)h1 * (size_t)w1,
                                   vb->c1.co, h1, w1, 3u, 3u, 1u, 1u, 1u, 1u, ctx->n_threads,
                                   b2 + (size_t)t * (size_t)vb->c2.co * (size_t)h1 * (size_t)w1,
                                   &c2d_ws);
            if (rc != Q4_AUD_OK) break;
        }
        free(xv); xv = NULL;
        free(b1);
        if (rc != Q4_AUD_OK) { lrasd_conv2d_ws_free(&c2d_ws); free(emb_a); free(b2); return rc; }

        /* Temporal 5x1x1 and 3x1x1 */
        size_t t1_e = 0u, t1_b = 0u, t2_e = 0u, t2_b = 0u;
        if (!av_mul_size4_ok((size_t)n_frames, (size_t)vb->t1.co, (size_t)h1, (size_t)w1, &t1_e) ||
            !av_mul_size_ok(t1_e, sizeof(float), &t1_b) ||
            !av_mul_size4_ok((size_t)n_frames, (size_t)vb->t2.co, (size_t)h1, (size_t)w1, &t2_e) ||
            !av_mul_size_ok(t2_e, sizeof(float), &t2_b)) {
            lrasd_conv2d_ws_free(&c2d_ws); free(emb_a); free(b2);
            return Q4_AUD_ERR_OOM;
        }
        b1 = (float *)malloc(t1_b);
        if (!b1) { lrasd_conv2d_ws_free(&c2d_ws); free(emb_a); free(b2); return Q4_AUD_ERR_OOM; }
        rc = lrasd_conv_temp_relu(ctx->file, &vb->t1, b2, n_frames, vb->c2.co, h1, w1, 5u, ctx->n_threads, b1);
        free(b2);
        if (rc != Q4_AUD_OK) { lrasd_conv2d_ws_free(&c2d_ws); free(emb_a); free(b1); return rc; }

        b2 = (float *)malloc(t2_b);
        if (!b2) { lrasd_conv2d_ws_free(&c2d_ws); free(emb_a); free(b1); return Q4_AUD_ERR_OOM; }
        rc = lrasd_conv_temp_relu(ctx->file, &vb->t2, b1, n_frames, vb->t1.co, h1, w1, 3u, ctx->n_threads, b2);
        free(b1);
        if (rc != Q4_AUD_OK) { lrasd_conv2d_ws_free(&c2d_ws); free(emb_a); free(b2); return rc; }

        cv = vb->t2.co;
        hv = h1;
        wv = w1;
        if (blk < 2) {
            const uint32_t hn = (hv + 2u - 3u) / 2u + 1u;
            const uint32_t wn = (wv + 2u - 3u) / 2u + 1u;
            size_t xv_e = 0u, xv_b = 0u;
            if (!av_mul_size4_ok((size_t)n_frames, (size_t)cv, (size_t)hn, (size_t)wn, &xv_e) ||
                !av_mul_size_ok(xv_e, sizeof(float), &xv_b)) {
                lrasd_conv2d_ws_free(&c2d_ws); free(emb_a); free(b2);
                return Q4_AUD_ERR_OOM;
            }
            xv = (float *)malloc(xv_b);
            if (!xv) { lrasd_conv2d_ws_free(&c2d_ws); free(emb_a); free(b2); return Q4_AUD_ERR_OOM; }
            for (uint32_t t = 0u; t < n_frames; t++) {
                for (uint32_t c = 0u; c < cv; c++) {
                    const float *sp = b2 + ((size_t)t * (size_t)cv + (size_t)c) * (size_t)hv * (size_t)wv;
                    float *dp = xv + ((size_t)t * (size_t)cv + (size_t)c) * (size_t)hn * (size_t)wn;
                    for (uint32_t oh = 0u; oh < hn; oh++) {
                        for (uint32_t ow = 0u; ow < wn; ow++) {
                            float mx = -FLT_MAX;
                            for (int kh = 0; kh < 3; kh++) {
                                const int64_t ih = (int64_t)(oh * 2u) + (int64_t)kh - 1;
                                if (ih < 0 || ih >= (int64_t)hv) continue;
                                for (int kw = 0; kw < 3; kw++) {
                                    const int64_t iw = (int64_t)(ow * 2u) + (int64_t)kw - 1;
                                    if (iw < 0 || iw >= (int64_t)wv) continue;
                                    const float v = sp[(size_t)ih * (size_t)wv + (size_t)iw];
                                    if (v > mx) mx = v;
                                }
                            }
                            dp[(size_t)oh * (size_t)wn + (size_t)ow] = mx;
                        }
                    }
                }
            }
            free(b2);
            hv = hn;
            wv = wn;
        } else {
            xv = b2;
        }
    }
    lrasd_conv2d_ws_free(&c2d_ws);

    /* Spatial AdaptiveMaxPool2d((1,1)) -> emb_v [n_frames, cv] */
    const size_t hw = (size_t)hv * (size_t)wv;
    if (hw == 0u) { free(emb_a); free(xv); return Q4_AUD_ERR_FORMAT; }
    float *emb_v = (float *)malloc((size_t)n_frames * (size_t)cv * sizeof(float));
    if (!emb_v) { free(emb_a); free(xv); return Q4_AUD_ERR_OOM; }
    for (uint32_t t = 0u; t < n_frames; t++) {
        for (uint32_t c = 0u; c < cv; c++) {
            const float *sp = xv + ((size_t)t * (size_t)cv + (size_t)c) * hw;
            float mx = sp[0];
            for (size_t p = 1u; p < hw; p++) {
                if (sp[p] > mx) mx = sp[p];
            }
            emb_v[(size_t)t * (size_t)cv + (size_t)c] = mx;
        }
    }
    free(xv);

    /* 4. Audio-Visual Fusion(256) -> BiGRU(256->64 x2) -> Attention Fusion(128) -> FC(128->2) */
    const uint32_t c_fus = ca + cv;
    const uint32_t ghid  = ctx->gru_fw.hid;
    float *fused = (float *)malloc((size_t)n_frames * (size_t)c_fus * sizeof(float));
    float *g_fw  = (float *)malloc((size_t)n_frames * (size_t)ghid * sizeof(float));
    float *g_bw  = (float *)malloc((size_t)n_frames * (size_t)ghid * sizeof(float));
    float *det_o = (float *)malloc((size_t)n_frames * (size_t)(2u * ghid) * sizeof(float));
    if (!fused || !g_fw || !g_bw || !det_o) {
        free(emb_a); free(emb_v); free(fused); free(g_fw); free(g_bw); free(det_o);
        return Q4_AUD_ERR_OOM;
    }

    rc = lrasd_run_fusion(ctx->file, &ctx->fus, emb_a, emb_v, n_frames, ca, ctx->n_threads, fused);
    free(emb_a); free(emb_v);
    if (rc == Q4_AUD_OK) rc = lrasd_run_bigru(ctx->file, &ctx->gru_fw, &ctx->gru_bw, fused, n_frames, ctx->n_threads, g_fw, g_bw);
    free(fused);
    if (rc == Q4_AUD_OK) rc = lrasd_run_fusion(ctx->file, &ctx->det_att, g_fw, g_bw, n_frames, ghid, ctx->n_threads, det_o);
    free(g_fw); free(g_bw);
    if (rc != Q4_AUD_OK) { free(det_o); return rc; }

    /* Classifier head: active speaker logit = row 1 of FC(128->2) */
    const float *fc_r1 = ctx->fc_w + (size_t)ctx->fc_in;
    const float fc_b1  = ctx->fc_b[1];
    double sum_sc = 0.0;
    for (uint32_t t = 0u; t < n_frames; t++) {
        const float *row = det_o + (size_t)t * (size_t)ctx->fc_in;
        float sc = fc_b1;
        for (uint32_t d = 0u; d < ctx->fc_in; d++) sc += row[d] * fc_r1[d];
        if (out_frame_scores_opt) out_frame_scores_opt[t] = sc;
        sum_sc += (double)sc;
    }
    free(det_o);
    *out_mean_score = (float)(sum_sc / (double)n_frames);
    return Q4_AUD_OK;
}

/* =========================================================================
 * 3. L1 > 28 Shot-Cut Guard & Cluster-Anchored Micro-Burst Attribution
 * ========================================================================= */

static float frame_luma_l1_diff(const uint8_t *a, const uint8_t *b,
                                uint32_t width, uint32_t height, uint32_t channels,
                                bool is_bgr) {
    /* Subsample stride 2x2 for fast exact L1 shot-cut detection */
    double acc = 0.0;
    uint64_t cnt = 0ULL;
    for (uint32_t y = 0u; y < height; y += 2u) {
        for (uint32_t x = 0u; x < width; x += 2u) {
            const size_t idx = ((size_t)y * (size_t)width + (size_t)x) * (size_t)channels;
            float la, lb;
            if (channels == 1u) {
                la = (float)a[idx];
                lb = (float)b[idx];
            } else if (is_bgr) {
                la = 0.114f * (float)a[idx + 0u] + 0.587f * (float)a[idx + 1u] + 0.299f * (float)a[idx + 2u];
                lb = 0.114f * (float)b[idx + 0u] + 0.587f * (float)b[idx + 1u] + 0.299f * (float)b[idx + 2u];
            } else {
                la = 0.299f * (float)a[idx + 0u] + 0.587f * (float)a[idx + 1u] + 0.114f * (float)a[idx + 2u];
                lb = 0.299f * (float)b[idx + 0u] + 0.587f * (float)b[idx + 1u] + 0.114f * (float)b[idx + 2u];
            }
            acc += fabs((double)la - (double)lb);
            cnt++;
        }
    }
    return (cnt > 0ULL) ? (float)(acc / (double)cnt) : 0.0f;
}

int q4_av_find_longest_shot(const uint8_t *frames_seq,
                            uint32_t n_frames,
                            uint32_t width,
                            uint32_t height,
                            uint32_t channels,
                            bool is_bgr,
                            float l1_thr,
                            uint32_t *out_start,
                            uint32_t *out_end,
                            uint32_t *out_n_cuts) {
    if (!frames_seq || n_frames == 0u || n_frames > AV_MAX_BURST_FRAMES ||
        width == 0u || width > AV_MAX_FRAME_DIM || height == 0u || height > AV_MAX_FRAME_DIM ||
        (channels != 1u && channels != 3u) || !out_start || !out_end) {
        return Q4_AUD_ERR_ARG;
    }
    if (l1_thr <= 0.0f) l1_thr = 28.0f;

    size_t wh = 0u, fbytes = 0u, total_bytes = 0u;
    if (!av_mul_size_ok((size_t)width, (size_t)height, &wh) ||
        !av_mul_size_ok(wh, (size_t)channels, &fbytes) ||
        !av_mul_size_ok((size_t)n_frames, fbytes, &total_bytes)) {
        return Q4_AUD_ERR_ARG;
    }
    uint32_t best_s = 0u, best_e = 1u;
    uint32_t cur_s = 0u;
    uint32_t cuts = 0u;

    for (uint32_t f = 1u; f < n_frames; f++) {
        const float diff = frame_luma_l1_diff(frames_seq + (size_t)(f - 1u) * fbytes,
                                              frames_seq + (size_t)f * fbytes,
                                              width, height, channels, is_bgr);
        if (diff > l1_thr) {
            cuts++;
            if (f - cur_s > best_e - best_s) {
                best_s = cur_s;
                best_e = f;
            }
            cur_s = f;
        }
    }
    if (n_frames - cur_s > best_e - best_s) {
        best_s = cur_s;
        best_e = n_frames;
    }

    *out_start = best_s;
    *out_end   = best_e;
    if (out_n_cuts) *out_n_cuts = cuts;
    return Q4_AUD_OK;
}

/* Extract exact LR-ASD 112x112 grayscale lip crop from a single HxWxC frame using
 * Columbia_test.py crop formula: constant-110 pad, crop [my-bs : my+bs*(1+2*cs), mx-bs*(1+cs) : mx+bs*(1+cs)],
 * resize to 224x224, center-crop [56:168, 56:168]! */
static void extract_lrasd_crop_112(const uint8_t *frame, uint32_t W, uint32_t H,
                                   uint32_t channels, bool is_bgr,
                                   const q4_av_face_det_t *box, float cs,
                                   uint8_t out_112[112u * 112u]) {
    const float cx = box->x + box->w * 0.5f;
    const float cy = box->y + box->h * 0.5f;
    float bs = (box->w > box->h ? box->w : box->h) * 0.5f;
    if (bs < 4.0f) bs = 4.0f;

    /* Source crop region in unpadded frame coordinates */
    const float y0_224 = cy - bs;
    const float y1_224 = cy + bs * (1.0f + 2.0f * cs);
    const float x0_224 = cx - bs * (1.0f + cs);
    const float x1_224 = cx + bs * (1.0f + cs);
    const float crop_h = y1_224 - y0_224;
    const float crop_w = x1_224 - x0_224;

    /* Sampling center 112x112 [56..167] of the 224x224 resized crop directly via bilinear interpolation */
    for (uint32_t dy = 0u; dy < 112u; dy++) {
        const float fy = y0_224 + (((float)(dy + 56u) + 0.5f) / 224.0f) * crop_h - 0.5f;
        const int64_t iy0 = (int64_t)floorf(fy);
        const int64_t iy1 = iy0 + 1;
        const float wy = fy - (float)iy0;
        for (uint32_t dx = 0u; dx < 112u; dx++) {
            const float fx = x0_224 + (((float)(dx + 56u) + 0.5f) / 224.0f) * crop_w - 0.5f;
            const int64_t ix0 = (int64_t)floorf(fx);
            const int64_t ix1 = ix0 + 1;
            const float wx = fx - (float)ix0;

            float vals[4];
            const int64_t ys[2] = { iy0, iy1 };
            const int64_t xs[2] = { ix0, ix1 };
            for (int r = 0; r < 2; r++) {
                for (int c = 0; c < 2; c++) {
                    if (ys[r] < 0 || ys[r] >= (int64_t)H || xs[c] < 0 || xs[c] >= (int64_t)W) {
                        vals[r * 2 + c] = 110.0f;
                    } else {
                        const size_t idx = ((size_t)ys[r] * (size_t)W + (size_t)xs[c]) * (size_t)channels;
                        if (channels == 1u) {
                            vals[r * 2 + c] = (float)frame[idx];
                        } else if (is_bgr) {
                            vals[r * 2 + c] = 0.114f * (float)frame[idx + 0u] +
                                              0.587f * (float)frame[idx + 1u] +
                                              0.299f * (float)frame[idx + 2u];
                        } else {
                            vals[r * 2 + c] = 0.299f * (float)frame[idx + 0u] +
                                              0.587f * (float)frame[idx + 1u] +
                                              0.114f * (float)frame[idx + 2u];
                        }
                    }
                }
            }
            const float v0 = (1.0f - wx) * vals[0] + wx * vals[1];
            const float v1 = (1.0f - wx) * vals[2] + wx * vals[3];
            int px = (int)lrintf((1.0f - wy) * v0 + wy * v1);
            if (px < 0) px = 0;
            if (px > 255) px = 255;
            out_112[(size_t)dy * 112u + (size_t)dx] = (uint8_t)px;
        }
    }
}

static void assign_spatial_label(int32_t x_pct, uint32_t n_faces,
                                 uint32_t rank_left_to_right, char out[16]) {
    if (n_faces == 2u) {
        snprintf(out, 16u, "%s", (rank_left_to_right == 0u) ? "left" : "right");
    } else if (x_pct < 38) {
        snprintf(out, 16u, "left");
    } else if (x_pct > 62) {
        snprintf(out, 16u, "right");
    } else {
        snprintf(out, 16u, "center");
    }
}

static int cmp_burst_face_x_asc(const void *a, const void *b) {
    const q4_av_burst_face_t *fa = (const q4_av_burst_face_t *)a;
    const q4_av_burst_face_t *fb = (const q4_av_burst_face_t *)b;
    const float xa = fa->det.x + fa->det.w * 0.5f;
    const float xb = fb->det.x + fb->det.w * 0.5f;
    const bool na = isnan(xa);
    const bool nb = isnan(xb);
    if (na && nb) return 0;
    if (na) return 1;
    if (nb) return -1;
    return (xa < xb) ? -1 : ((xa > xb) ? 1 : 0);
}

int q4_av_attribute_burst(const q4_av_yunet_ctx_t *yunet,
                          const q4_av_lrasd_ctx_t *lrasd,
                          const uint8_t *frames_hwc,
                          uint32_t n_frames,
                          uint32_t width,
                          uint32_t height,
                          uint32_t channels,
                          bool is_bgr,
                          const float *pcm_16k,
                          size_t n_samples,
                          uint32_t speaker_id,
                          q4_av_burst_result_t *out_res) {
    if (!yunet || !lrasd || !frames_hwc || n_frames == 0u || n_frames > AV_MAX_BURST_FRAMES ||
        width == 0u || width > AV_MAX_FRAME_DIM || height == 0u || height > AV_MAX_FRAME_DIM ||
        (channels != 1u && channels != 3u) || !pcm_16k || n_samples == 0u || !out_res) {
        return Q4_AUD_ERR_ARG;
    }
    size_t wh = 0u, fbytes = 0u, total_bytes = 0u, rgb_bytes = 0u;
    if (!av_mul_size_ok((size_t)width, (size_t)height, &wh) ||
        !av_mul_size_ok(wh, (size_t)channels, &fbytes) ||
        !av_mul_size_ok((size_t)n_frames, fbytes, &total_bytes) ||
        !av_mul_size_ok(wh, 3u, &rgb_bytes)) {
        return Q4_AUD_ERR_ARG;
    }
    memset(out_res, 0, sizeof(*out_res));
    out_res->speaker_id      = speaker_id;
    out_res->active_face_idx = -1;
    out_res->abstained       = true;
    out_res->x_pct           = -1;

    /* 1. L1 > 28 shot-cut guard */
    uint32_t sh_s = 0u, sh_e = n_frames, n_cuts = 0u;
    int rc = q4_av_find_longest_shot(frames_hwc, n_frames, width, height, channels, is_bgr,
                                     28.0f, &sh_s, &sh_e, &n_cuts);
    if (rc != Q4_AUD_OK) return rc;
    out_res->shot_start_frame = sh_s;
    out_res->shot_end_frame   = sh_e;
    out_res->n_shot_cuts      = n_cuts;

    const uint32_t sh_len = (sh_e > sh_s) ? (sh_e - sh_s) : 1u;
    const uint32_t mid_f  = sh_s + sh_len / 2u;

    /* Prepare 3-channel image of midpoint frame for YuNet */
    const uint8_t *mid_ptr = frames_hwc + (size_t)mid_f * fbytes;
    uint8_t *mid_rgb_tmp = NULL;
    if (channels == 1u) {
        mid_rgb_tmp = (uint8_t *)malloc(rgb_bytes);
        if (!mid_rgb_tmp) return Q4_AUD_ERR_OOM;
        for (size_t p = 0u; p < wh; p++) {
            mid_rgb_tmp[p * 3u + 0u] = mid_ptr[p];
            mid_rgb_tmp[p * 3u + 1u] = mid_ptr[p];
            mid_rgb_tmp[p * 3u + 2u] = mid_ptr[p];
        }
        mid_ptr = mid_rgb_tmp;
    }

    q4_av_face_det_t dets[Q4_AV_MAX_BURST_FACES];
    uint32_t n_dets = 0u;
    rc = q4_av_yunet_detect(yunet, mid_ptr, width, height, (channels == 1u) ? true : is_bgr,
                            0.0f, 0.0f, dets, Q4_AV_MAX_BURST_FACES, &n_dets);
    free(mid_rgb_tmp);
    if (rc != Q4_AUD_OK) return rc;
    if (n_dets == 0u) return Q4_AUD_OK; /* abstained */

    out_res->n_faces = n_dets;
    for (uint32_t i = 0u; i < n_dets; i++) {
        out_res->faces[i].det = dets[i];
        const float pct_f = ((dets[i].x + dets[i].w * 0.5f) / (float)width) * 100.0f;
        int32_t xp = 50;
        if (isfinite(pct_f)) {
            if (pct_f <= 0.0f) xp = 0;
            else if (pct_f >= 100.0f) xp = 100;
            else xp = (int32_t)lrintf(pct_f);
        }
        out_res->faces[i].x_pct = xp;
    }
    qsort(out_res->faces, (size_t)n_dets, sizeof(out_res->faces[0]), cmp_burst_face_x_asc);
    for (uint32_t i = 0u; i < n_dets; i++) {
        assign_spatial_label(out_res->faces[i].x_pct, n_dets, i, out_res->faces[i].position);
    }

    /* Slice audio aligned to [sh_s, sh_e) @ fps */
    const uint32_t spf = (lrasd->fps > 0u) ? (lrasd->sample_rate / lrasd->fps) : 640u;
    const uint64_t a0_64 = (uint64_t)sh_s * (uint64_t)spf;
    const uint64_t a1_64 = (uint64_t)sh_e * (uint64_t)spf;
    size_t a0 = (a0_64 < (uint64_t)n_samples) ? (size_t)a0_64 : 0u;
    size_t a1 = (a1_64 < (uint64_t)n_samples) ? (size_t)a1_64 : n_samples;
    if (a1 <= a0) a1 = n_samples;

    size_t crop_bytes = 0u;
    if (sh_len > LRASD_MAX_TRACK_FRAMES ||
        !av_mul_size_ok((size_t)sh_len, 112u * 112u, &crop_bytes)) {
        return Q4_AUD_ERR_ARG;
    }
    uint8_t *crop_seq = (uint8_t *)malloc(crop_bytes);
    if (!crop_seq) return Q4_AUD_ERR_OOM;

    int32_t best_i = -1;
    float best_sc = -FLT_MAX;
    float second_sc = -FLT_MAX;

    for (uint32_t fi = 0u; fi < n_dets; fi++) {
        for (uint32_t t = 0u; t < sh_len; t++) {
            const uint8_t *fr = frames_hwc + (size_t)(sh_s + t) * fbytes;
            extract_lrasd_crop_112(fr, width, height, channels, is_bgr,
                                   &out_res->faces[fi].det, lrasd->crop_scale,
                                   crop_seq + (size_t)t * 112u * 112u);
        }
        float sc = 0.0f;
        rc = q4_av_lrasd_score_track(lrasd, crop_seq, sh_len,
                                     pcm_16k + a0, a1 - a0, NULL, &sc);
        if (rc != Q4_AUD_OK) {
            free(crop_seq);
            return rc;
        }
        out_res->faces[fi].asd_score = sc;
        if (sc > best_sc) {
            second_sc = best_sc;
            best_sc   = sc;
            best_i    = (int32_t)fi;
        } else if (sc > second_sc) {
            second_sc = sc;
        }
    }
    free(crop_seq);

    const float margin = (n_dets >= 2u) ? (best_sc - second_sc) : best_sc;
    out_res->active_score = best_sc;
    out_res->margin       = margin;

    /* Fail-closed abstention gate: active_score < 0.0 OR (multi-face && margin < 0.35) */
    if (best_i >= 0 && best_sc >= lrasd->active_thr &&
        (n_dets == 1u || margin >= lrasd->margin_thr)) {
        out_res->abstained       = false;
        out_res->active_face_idx = best_i;
        out_res->x_pct           = out_res->faces[best_i].x_pct;
        snprintf(out_res->position, sizeof(out_res->position), "%s", out_res->faces[best_i].position);
    } else {
        out_res->abstained       = true;
        out_res->active_face_idx = -1;
        out_res->x_pct           = -1;
        out_res->position[0]     = '\0';
    }
    return Q4_AUD_OK;
}

void q4_av_bind_turns_with_bursts(q4_av_turn_t *turns,
                                  uint32_t n_turns,
                                  const q4_av_burst_result_t *bursts,
                                  uint32_t n_bursts) {
    if (!turns || n_turns == 0u || !bursts || n_bursts == 0u) return;
    for (uint32_t ti = 0u; ti < n_turns; ti++) {
        const q4_av_burst_result_t *best_b = NULL;
        for (uint32_t bi = 0u; bi < n_bursts; bi++) {
            if (bursts[bi].speaker_id == turns[ti].speaker_id && !bursts[bi].abstained) {
                if (!best_b || bursts[bi].margin > best_b->margin) best_b = &bursts[bi];
            }
        }
        if (best_b) {
            snprintf(turns[ti].visual_pos, sizeof(turns[ti].visual_pos), "%s", best_b->position);
            turns[ti].visual_x_pct  = best_b->x_pct;
            turns[ti].visual_margin = best_b->margin;
        }
    }
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
