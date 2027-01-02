/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_av_campp.c — Pure-C11 3D-Speaker CAM++ Speaker Embedder (Q4AU v1, Apache-2.0)
 *
 * Exact Kaldi 80-Mel fbank + FCM 2D ResNet + TDNN + 3 Dense-TDNN CAM++ blocks
 * (with segment-level exact CAM pooling) + Statistics Pooling + BN-folded Dense.
 */

#define _GNU_SOURCE
#include "q4_av_campp.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

typedef struct cam_conv_s {
    const q4_audio_tensor_entry_t *w;
    float                         *b; /* optional */
    uint32_t                       co;
    uint32_t                       k_in;
} cam_conv_t;

typedef struct cam_bn_s {
    float   *s;
    float   *b;
    uint32_t c;
} cam_bn_t;

typedef struct cam_tdnnd_layer_s {
    cam_bn_t   bn;
    cam_conv_t l1;  /* [128, C_in] */
    cam_conv_t loc; /* [32, 128*3] */
    cam_conv_t c1;  /* [64, 128] */
    cam_conv_t c2;  /* [32, 64] */
} cam_tdnnd_layer_t;

typedef struct cam_block_s {
    uint32_t           depth;
    uint32_t           dilation;
    cam_tdnnd_layer_t *layers;
    cam_bn_t           tr_bn;
    cam_conv_t         tr;
} cam_block_t;

struct q4_av_campp_ctx_s {
    q4_audio_file_t *file;
    int              n_threads;

    uint32_t sample_rate;
    uint32_t n_mels;
    uint32_t n_fft;
    uint32_t win_length;
    uint32_t hop_length;
    float    preemphasis;
    uint32_t embed_dim;
    uint32_t fcm_ch;
    uint32_t tdnn_k;
    uint32_t tdnn_stride;
    uint32_t seg_pool_size;
    uint32_t growth_rate;

    float    *fbank_fb;  /* [n_mels, n_fft/2 + 1] */
    float    *fbank_win; /* [win_length] */
    uint32_t *mel_k_lo;  /* [n_mels] sparse nonzero Mel bin start */
    uint32_t *mel_k_hi;  /* [n_mels] sparse nonzero Mel bin end (exclusive) */

    /* FCM head */
    cam_conv_t head_c1;
    cam_conv_t head_l1_0_c1, head_l1_0_c2, head_l1_0_sc;
    cam_conv_t head_l1_1_c1, head_l1_1_c2;
    cam_conv_t head_l2_0_c1, head_l2_0_c2, head_l2_0_sc;
    cam_conv_t head_l2_1_c1, head_l2_1_c2;
    cam_conv_t head_c2;

    cam_conv_t  tdnn;
    cam_block_t blocks[3];
    cam_conv_t  dense;
};

#define CAM_MAX_CH     4096u
#define CAM_MAX_FRAMES 65536u

static bool cam_mul_size_ok(size_t a, size_t b, size_t *out) {
#if defined(__GNUC__) || defined(__clang__)
    return !__builtin_mul_overflow(a, b, out);
#else
    if (a != 0u && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
#endif
}

static bool cam_mul_u32_ok(uint32_t a, uint32_t b, uint32_t *out) {
#if defined(__GNUC__) || defined(__clang__)
    return !__builtin_mul_overflow(a, b, out);
#else
    if (a != 0u && b > UINT32_MAX / a) return false;
    *out = a * b;
    return true;
#endif
}

static void cam_set_err(char *buf, size_t cap, const char *msg) {
    if (buf && cap > 0u) snprintf(buf, cap, "%s", msg ? msg : "campp error");
}

static bool cam_load_f32(const q4_audio_file_t *f, const char *name,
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

static bool cam_load_conv(const q4_audio_file_t *f, const char *prefix,
                          bool bias_required, cam_conv_t *out_c) {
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
    if (q4_aud_find_tensor(f, nm)) {
        if (!cam_load_f32(f, nm, (size_t)out_c->co, &out_c->b)) return false;
    } else if (bias_required) {
        return false;
    }
    return true;
}

static bool cam_load_bn(const q4_audio_file_t *f, const char *prefix, cam_bn_t *out_bn) {
    char nm[64];
    snprintf(nm, sizeof(nm), "%s.s", prefix);
    const q4_audio_tensor_entry_t *ste = q4_aud_find_tensor(f, nm);
    if (!ste || ste->n_dims != 1u || ste->dims[0] == 0u) return false;
    out_bn->c = ste->dims[0];
    if (!cam_load_f32(f, nm, (size_t)out_bn->c, &out_bn->s)) return false;
    snprintf(nm, sizeof(nm), "%s.b", prefix);
    if (!cam_load_f32(f, nm, (size_t)out_bn->c, &out_bn->b)) {
        free(out_bn->s);
        out_bn->s = NULL;
        return false;
    }
    return true;
}

static void cam_free_conv(cam_conv_t *c) {
    if (!c) return;
    free(c->b);
    c->b = NULL;
}

static void cam_free_bn(cam_bn_t *bn) {
    if (!bn) return;
    free(bn->s);
    free(bn->b);
    bn->s = NULL;
    bn->b = NULL;
}

void q4_av_campp_close(q4_av_campp_ctx_t *ctx) {
    if (!ctx) return;
    free(ctx->fbank_fb);
    free(ctx->fbank_win);
    free(ctx->mel_k_lo);
    free(ctx->mel_k_hi);
    cam_free_conv(&ctx->head_c1);
    cam_free_conv(&ctx->head_l1_0_c1);
    cam_free_conv(&ctx->head_l1_0_c2);
    cam_free_conv(&ctx->head_l1_0_sc);
    cam_free_conv(&ctx->head_l1_1_c1);
    cam_free_conv(&ctx->head_l1_1_c2);
    cam_free_conv(&ctx->head_l2_0_c1);
    cam_free_conv(&ctx->head_l2_0_c2);
    cam_free_conv(&ctx->head_l2_0_sc);
    cam_free_conv(&ctx->head_l2_1_c1);
    cam_free_conv(&ctx->head_l2_1_c2);
    cam_free_conv(&ctx->head_c2);
    cam_free_conv(&ctx->tdnn);
    for (int b = 0; b < 3; b++) {
        if (ctx->blocks[b].layers) {
            for (uint32_t j = 0u; j < ctx->blocks[b].depth; j++) {
                cam_free_bn(&ctx->blocks[b].layers[j].bn);
                cam_free_conv(&ctx->blocks[b].layers[j].l1);
                cam_free_conv(&ctx->blocks[b].layers[j].loc);
                cam_free_conv(&ctx->blocks[b].layers[j].c1);
                cam_free_conv(&ctx->blocks[b].layers[j].c2);
            }
            free(ctx->blocks[b].layers);
        }
        cam_free_bn(&ctx->blocks[b].tr_bn);
        cam_free_conv(&ctx->blocks[b].tr);
    }
    cam_free_conv(&ctx->dense);
    if (ctx->file) q4_aud_file_close(ctx->file);
    free(ctx);
    q4_aud_scratch_release();
}

int q4_av_campp_open(const char *q4aud_path,
                     bool verify_sha256,
                     int n_threads,
                     q4_av_campp_ctx_t **out_ctx,
                     char *err_buf,
                     size_t err_cap) {
    if (out_ctx) *out_ctx = NULL;
    if (!q4aud_path || !q4aud_path[0] || !out_ctx) {
        cam_set_err(err_buf, err_cap, "q4_av_campp_open: invalid arguments");
        return Q4_AUD_ERR_ARG;
    }

    q4_audio_file_t *f = NULL;
    int rc = q4_aud_file_open(q4aud_path, verify_sha256, &f, err_buf, err_cap);
    if (rc != Q4_AUD_OK) return rc;
    if (f->hdr.model_kind != (uint32_t)Q4_AUD_MODEL_AV_CAMPP) {
        q4_aud_file_close(f);
        cam_set_err(err_buf, err_cap, "q4_av_campp_open: unexpected Q4AU model_kind");
        return Q4_AUD_ERR_FORMAT;
    }

    q4_av_campp_ctx_t *ctx = (q4_av_campp_ctx_t *)calloc(1u, sizeof(*ctx));
    if (!ctx) {
        q4_aud_file_close(f);
        cam_set_err(err_buf, err_cap, "q4_av_campp_open: OOM");
        return Q4_AUD_ERR_OOM;
    }
    ctx->file      = f;
    ctx->n_threads = (n_threads > 0) ? n_threads : 4;

    const char *mj = f->meta_json;
    ctx->sample_rate   = f->hdr.sample_rate;
    ctx->n_mels        = f->hdr.n_mel_bins;
    ctx->n_fft         = f->hdr.n_fft;
    ctx->hop_length    = f->hdr.hop_length;
    ctx->win_length    = 400u;
    ctx->preemphasis   = 0.97f;
    ctx->fcm_ch        = 32u;
    ctx->tdnn_k        = 5u;
    ctx->tdnn_stride   = 2u;
    ctx->seg_pool_size = 100u;
    ctx->growth_rate   = 32u;
    (void)q4_aud_meta_get_u32(mj, "win_length", &ctx->win_length);
    (void)q4_aud_meta_get_f32(mj, "preemphasis", &ctx->preemphasis);
    (void)q4_aud_meta_get_u32(mj, "fcm_channels", &ctx->fcm_ch);
    (void)q4_aud_meta_get_u32(mj, "tdnn_kernel", &ctx->tdnn_k);
    (void)q4_aud_meta_get_u32(mj, "tdnn_stride", &ctx->tdnn_stride);
    (void)q4_aud_meta_get_u32(mj, "seg_pool_size", &ctx->seg_pool_size);
    (void)q4_aud_meta_get_u32(mj, "growth_rate", &ctx->growth_rate);

    if (!q4_aud_meta_get_u32(mj, "embed_dim", &ctx->embed_dim) ||
        !q4_aud_meta_get_u32(mj, "block1_depth", &ctx->blocks[0].depth) ||
        !q4_aud_meta_get_u32(mj, "block2_depth", &ctx->blocks[1].depth) ||
        !q4_aud_meta_get_u32(mj, "block3_depth", &ctx->blocks[2].depth) ||
        !q4_aud_meta_get_u32(mj, "block1_dilation", &ctx->blocks[0].dilation) ||
        !q4_aud_meta_get_u32(mj, "block2_dilation", &ctx->blocks[1].dilation) ||
        !q4_aud_meta_get_u32(mj, "block3_dilation", &ctx->blocks[2].dilation)) {
        cam_set_err(err_buf, err_cap, "q4_av_campp_open: missing block metadata");
        q4_av_campp_close(ctx);
        return Q4_AUD_ERR_FORMAT;
    }

    if (ctx->sample_rate == 0u || ctx->n_mels < 8u || ctx->n_mels > 512u || (ctx->n_mels % 8u) != 0u ||
        ctx->n_fft < 16u || ctx->n_fft > 16384u || (ctx->n_fft & (ctx->n_fft - 1u)) != 0u ||
        ctx->win_length == 0u || ctx->win_length > ctx->n_fft ||
        ctx->hop_length == 0u || !isfinite(ctx->preemphasis) ||
        ctx->embed_dim == 0u || ctx->embed_dim > CAM_MAX_CH ||
        ctx->tdnn_k == 0u || ctx->tdnn_k > 63u || (ctx->tdnn_k & 1u) == 0u ||
        ctx->tdnn_stride == 0u || ctx->seg_pool_size == 0u) {
        cam_set_err(err_buf, err_cap, "q4_av_campp_open: invalid geometry");
        q4_av_campp_close(ctx);
        return Q4_AUD_ERR_FORMAT;
    }

    const size_t n_freqs = (size_t)(ctx->n_fft / 2u + 1u);
    bool ok = cam_load_f32(f, "fbank.fb", (size_t)ctx->n_mels * n_freqs, &ctx->fbank_fb) &&
              cam_load_f32(f, "fbank.window", (size_t)ctx->win_length, &ctx->fbank_win) &&
              cam_load_conv(f, "head.c1", false, &ctx->head_c1) &&
              cam_load_conv(f, "head.l1.0.c1", false, &ctx->head_l1_0_c1) &&
              cam_load_conv(f, "head.l1.0.c2", false, &ctx->head_l1_0_c2) &&
              cam_load_conv(f, "head.l1.0.sc", false, &ctx->head_l1_0_sc) &&
              cam_load_conv(f, "head.l1.1.c1", false, &ctx->head_l1_1_c1) &&
              cam_load_conv(f, "head.l1.1.c2", false, &ctx->head_l1_1_c2) &&
              cam_load_conv(f, "head.l2.0.c1", false, &ctx->head_l2_0_c1) &&
              cam_load_conv(f, "head.l2.0.c2", false, &ctx->head_l2_0_c2) &&
              cam_load_conv(f, "head.l2.0.sc", false, &ctx->head_l2_0_sc) &&
              cam_load_conv(f, "head.l2.1.c1", false, &ctx->head_l2_1_c1) &&
              cam_load_conv(f, "head.l2.1.c2", false, &ctx->head_l2_1_c2) &&
              cam_load_conv(f, "head.c2", false, &ctx->head_c2) &&
              cam_load_conv(f, "tdnn", false, &ctx->tdnn) &&
              cam_load_conv(f, "dense", true, &ctx->dense);
    uint32_t c0_k3 = 0u, fcm_flat = 0u, expect_tdnn_k = 0u;
    const uint32_t h3_exp = ctx->n_mels / 8u;
    if (!ok || ctx->dense.co != ctx->embed_dim ||
        ctx->head_c1.co == 0u || ctx->head_c1.co > 512u || ctx->head_c1.k_in != 9u ||
        !cam_mul_u32_ok(ctx->head_c1.co, 9u, &c0_k3) ||
        !cam_mul_u32_ok(ctx->head_c1.co, h3_exp, &fcm_flat) ||
        !cam_mul_u32_ok(fcm_flat, ctx->tdnn_k, &expect_tdnn_k) ||
        ctx->tdnn.co == 0u || ctx->tdnn.co > CAM_MAX_CH || ctx->tdnn.k_in != expect_tdnn_k ||
        ctx->head_l1_0_c1.co != ctx->head_c1.co || ctx->head_l1_0_c1.k_in != c0_k3 ||
        ctx->head_l1_0_c2.co != ctx->head_c1.co || ctx->head_l1_0_c2.k_in != c0_k3 ||
        ctx->head_l1_0_sc.co != ctx->head_c1.co || ctx->head_l1_0_sc.k_in != ctx->head_c1.co ||
        ctx->head_l1_1_c1.co != ctx->head_c1.co || ctx->head_l1_1_c1.k_in != c0_k3 ||
        ctx->head_l1_1_c2.co != ctx->head_c1.co || ctx->head_l1_1_c2.k_in != c0_k3 ||
        ctx->head_l2_0_c1.co != ctx->head_c1.co || ctx->head_l2_0_c1.k_in != c0_k3 ||
        ctx->head_l2_0_c2.co != ctx->head_c1.co || ctx->head_l2_0_c2.k_in != c0_k3 ||
        ctx->head_l2_0_sc.co != ctx->head_c1.co || ctx->head_l2_0_sc.k_in != ctx->head_c1.co ||
        ctx->head_l2_1_c1.co != ctx->head_c1.co || ctx->head_l2_1_c1.k_in != c0_k3 ||
        ctx->head_l2_1_c2.co != ctx->head_c1.co || ctx->head_l2_1_c2.k_in != c0_k3 ||
        ctx->head_c2.co != ctx->head_c1.co || ctx->head_c2.k_in != c0_k3) {
        cam_set_err(err_buf, err_cap, "q4_av_campp_open: missing or mismatched FCM/TDNN/dense tensors");
        q4_av_campp_close(ctx);
        return Q4_AUD_ERR_FORMAT;
    }
    ctx->fcm_ch = ctx->head_c1.co;

    uint32_t expect_c = ctx->tdnn.co;
    for (int b = 0; b < 3; b++) {
        cam_block_t *blk = &ctx->blocks[b];
        if (blk->depth == 0u || blk->depth > 64u || blk->dilation == 0u || blk->dilation > 16u) {
            cam_set_err(err_buf, err_cap, "q4_av_campp_open: invalid block depth/dilation");
            q4_av_campp_close(ctx);
            return Q4_AUD_ERR_FORMAT;
        }
        blk->layers = (cam_tdnnd_layer_t *)calloc((size_t)blk->depth, sizeof(cam_tdnnd_layer_t));
        if (!blk->layers) {
            cam_set_err(err_buf, err_cap, "q4_av_campp_open: OOM allocating block layers");
            q4_av_campp_close(ctx);
            return Q4_AUD_ERR_OOM;
        }
        uint32_t run_c = expect_c;
        for (uint32_t j = 0u; j < blk->depth; j++) {
            char p[64];
            cam_tdnnd_layer_t *ly = &blk->layers[j];
            snprintf(p, sizeof(p), "b%d.d%u.bn", b + 1, j + 1u);
            bool lok = cam_load_bn(f, p, &ly->bn);
            snprintf(p, sizeof(p), "b%d.d%u.l1", b + 1, j + 1u);
            lok = lok && cam_load_conv(f, p, false, &ly->l1);
            snprintf(p, sizeof(p), "b%d.d%u.loc", b + 1, j + 1u);
            lok = lok && cam_load_conv(f, p, false, &ly->loc);
            snprintf(p, sizeof(p), "b%d.d%u.c1", b + 1, j + 1u);
            lok = lok && cam_load_conv(f, p, false, &ly->c1);
            snprintf(p, sizeof(p), "b%d.d%u.c2", b + 1, j + 1u);
            lok = lok && cam_load_conv(f, p, false, &ly->c2);
            uint32_t l1_k3 = 0u;
            if (!lok || ly->bn.c != run_c || ly->l1.k_in != ly->bn.c ||
                ly->l1.co > CAM_MAX_CH || ly->loc.co > CAM_MAX_CH || ly->c1.co > CAM_MAX_CH ||
                !cam_mul_u32_ok(ly->l1.co, 3u, &l1_k3) ||
                ly->loc.k_in != l1_k3 || ly->c1.k_in != ly->l1.co ||
                ly->c2.k_in != ly->c1.co || ly->c2.co != ly->loc.co ||
                ly->loc.co > CAM_MAX_CH - run_c) {
                cam_set_err(err_buf, err_cap, "q4_av_campp_open: invalid CAM layer shapes");
                q4_av_campp_close(ctx);
                return Q4_AUD_ERR_FORMAT;
            }
            run_c += ly->loc.co;
        }
        char tp[64];
        snprintf(tp, sizeof(tp), "tr%d.bn", b + 1);
        if (!cam_load_bn(f, tp, &blk->tr_bn) || blk->tr_bn.c != run_c) {
            cam_set_err(err_buf, err_cap, "q4_av_campp_open: missing or mismatched transit BN");
            q4_av_campp_close(ctx);
            return Q4_AUD_ERR_FORMAT;
        }
        snprintf(tp, sizeof(tp), "tr%d", b + 1);
        if (!cam_load_conv(f, tp, false, &blk->tr) || blk->tr.k_in != blk->tr_bn.c ||
            blk->tr.co == 0u || blk->tr.co > CAM_MAX_CH) {
            cam_set_err(err_buf, err_cap, "q4_av_campp_open: missing transit conv");
            q4_av_campp_close(ctx);
            return Q4_AUD_ERR_FORMAT;
        }
        expect_c = blk->tr.co;
    }
    uint32_t dense_in_exp = 0u;
    if (!cam_mul_u32_ok(expect_c, 2u, &dense_in_exp) || ctx->dense.k_in != dense_in_exp) {
        cam_set_err(err_buf, err_cap, "q4_av_campp_open: mismatched dense input channels");
        q4_av_campp_close(ctx);
        return Q4_AUD_ERR_FORMAT;
    }

    ctx->mel_k_lo = (uint32_t *)calloc((size_t)ctx->n_mels, sizeof(uint32_t));
    ctx->mel_k_hi = (uint32_t *)calloc((size_t)ctx->n_mels, sizeof(uint32_t));
    if (!ctx->mel_k_lo || !ctx->mel_k_hi) {
        cam_set_err(err_buf, err_cap, "q4_av_campp_open: OOM allocating Mel sparse bounds");
        q4_av_campp_close(ctx);
        return Q4_AUD_ERR_OOM;
    }
    for (uint32_t m = 0u; m < ctx->n_mels; m++) {
        const float *row = ctx->fbank_fb + (size_t)m * n_freqs;
        uint32_t lo = (uint32_t)n_freqs, hi = 0u;
        for (uint32_t k = 0u; k < (uint32_t)n_freqs; k++) {
            if (row[k] != 0.0f) {
                if (lo == (uint32_t)n_freqs) lo = k;
                hi = k + 1u;
            }
        }
        ctx->mel_k_lo[m] = (lo < hi) ? lo : 0u;
        ctx->mel_k_hi[m] = (lo < hi) ? hi : 0u;
    }

    *out_ctx = ctx;
    return Q4_AUD_OK;
}

uint32_t q4_av_campp_embed_dim(const q4_av_campp_ctx_t *ctx) {
    return ctx ? ctx->embed_dim : 0u;
}

typedef struct cam_conv2d_ws_s {
    float *im2col;
    size_t im2col_cap;
    float *y_mc;
    size_t y_mc_cap;
} cam_conv2d_ws_t;

static void cam_conv2d_ws_free(cam_conv2d_ws_t *ws) {
    if (!ws) return;
    free(ws->im2col);
    free(ws->y_mc);
    ws->im2col     = NULL;
    ws->im2col_cap = 0u;
    ws->y_mc       = NULL;
    ws->y_mc_cap   = 0u;
}

/* 2D Conv on CHW layout [Ci, H, W] -> [Co, Ho, Wo], k=3x3 pad=1 or k=1x1 pad=0, stride=(sh, 1) */
static int cam_conv2d_chw(const q4_audio_file_t *f,
                          const cam_conv_t *cv,
                          const float *in_chw,
                          uint32_t ci, uint32_t H, uint32_t W,
                          uint32_t kh, uint32_t kw, uint32_t sh, uint32_t pad,
                          int n_threads,
                          float *out_chw,
                          size_t out_cap_elems,
                          cam_conv2d_ws_t *ws) {
    if (sh == 0u || kh == 0u || kw == 0u ||
        (uint64_t)H + 2ULL * (uint64_t)pad < (uint64_t)kh ||
        (uint64_t)W + 2ULL * (uint64_t)pad < (uint64_t)kw) {
        return Q4_AUD_ERR_FORMAT;
    }
    const uint64_t Ho64 = ((uint64_t)H + 2ULL * (uint64_t)pad - (uint64_t)kh) / (uint64_t)sh + 1ULL;
    const uint64_t Wo64 = (uint64_t)W + 2ULL * (uint64_t)pad - (uint64_t)kw + 1ULL;
    if (Ho64 == 0ULL || Ho64 > UINT32_MAX || Wo64 == 0ULL || Wo64 > UINT32_MAX) {
        return Q4_AUD_ERR_FORMAT;
    }
    const uint32_t Ho = (uint32_t)Ho64;
    const uint32_t Wo = (uint32_t)Wo64;
    uint32_t M = 0u, khw = 0u, K = 0u;
    size_t out_need = 0u, mk_elems = 0u, im2col_b = 0u, y_b = 0u;
    const uint8_t *w_ptr = q4_aud_tensor_data(f, cv->w);
    if (!w_ptr ||
        !cam_mul_u32_ok(Ho, Wo, &M) ||
        !cam_mul_u32_ok(kh, kw, &khw) ||
        !cam_mul_u32_ok(ci, khw, &K) ||
        cv->k_in != K ||
        !cam_mul_size_ok((size_t)cv->co, (size_t)M, &out_need) ||
        out_need > out_cap_elems ||
        !cam_mul_size_ok((size_t)M, (size_t)K, &mk_elems) ||
        !cam_mul_size_ok(mk_elems, sizeof(float), &im2col_b) ||
        !cam_mul_size_ok(out_need, sizeof(float), &y_b)) {
        return Q4_AUD_ERR_FORMAT;
    }

    float *im2col = NULL;
    float *y_mc   = NULL;
    if (ws) {
        if (mk_elems > ws->im2col_cap) {
            float *p = (float *)malloc(im2col_b);
            if (!p) return Q4_AUD_ERR_OOM;
            free(ws->im2col);
            ws->im2col     = p;
            ws->im2col_cap = mk_elems;
        }
        if (out_need > ws->y_mc_cap) {
            float *p = (float *)malloc(y_b);
            if (!p) return Q4_AUD_ERR_OOM;
            free(ws->y_mc);
            ws->y_mc     = p;
            ws->y_mc_cap = out_need;
        }
        im2col = ws->im2col;
        y_mc   = ws->y_mc;
    } else {
        im2col = (float *)malloc(im2col_b);
        y_mc   = (float *)malloc(y_b);
        if (!im2col || !y_mc) {
            free(im2col); free(y_mc);
            return Q4_AUD_ERR_OOM;
        }
    }

    for (uint32_t oh = 0u; oh < Ho; oh++) {
        for (uint32_t ow = 0u; ow < Wo; ow++) {
            float *row = im2col + ((size_t)oh * (size_t)Wo + (size_t)ow) * (size_t)K;
            size_t idx = 0u;
            for (uint32_t c = 0u; c < ci; c++) {
                const float *in_c = in_chw + (size_t)c * (size_t)H * (size_t)W;
                for (uint32_t r = 0u; r < kh; r++) {
                    const int64_t ih = (int64_t)oh * (int64_t)sh + (int64_t)r - (int64_t)pad;
                    for (uint32_t s = 0u; s < kw; s++) {
                        const int64_t iw = (int64_t)ow + (int64_t)s - (int64_t)pad;
                        if (ih >= 0 && ih < (int64_t)H && iw >= 0 && iw < (int64_t)W) {
                            row[idx++] = in_c[(size_t)ih * (size_t)W + (size_t)iw];
                        } else {
                            row[idx++] = 0.0f;
                        }
                    }
                }
            }
        }
    }

    q4_aud_gemm(q4_aud_tensor_data(f, cv->w), cv->w->qtype,
                M, cv->co, K, cv->b, im2col, y_mc, n_threads);
    if (!ws) free(im2col);

    /* Transpose [M, Co] -> [Co, M] */
    for (uint32_t m = 0u; m < M; m++) {
        const float *src = y_mc + (size_t)m * (size_t)cv->co;
        for (uint32_t c = 0u; c < cv->co; c++) {
            out_chw[(size_t)c * (size_t)M + (size_t)m] = src[c];
        }
    }
    if (!ws) free(y_mc);
    return Q4_AUD_OK;
}

static void relu_inplace(float *x, size_t n) {
    size_t i = 0u;
#if defined(__aarch64__)
    const float32x4_t zero = vdupq_n_f32(0.0f);
    for (; i + 16u <= n; i += 16u) {
        vst1q_f32(x + i +  0u, vmaxq_f32(vld1q_f32(x + i +  0u), zero));
        vst1q_f32(x + i +  4u, vmaxq_f32(vld1q_f32(x + i +  4u), zero));
        vst1q_f32(x + i +  8u, vmaxq_f32(vld1q_f32(x + i +  8u), zero));
        vst1q_f32(x + i + 12u, vmaxq_f32(vld1q_f32(x + i + 12u), zero));
    }
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(x + i, vmaxq_f32(vld1q_f32(x + i), zero));
    }
#endif
    for (; i < n; i++) {
        if (x[i] < 0.0f) x[i] = 0.0f;
    }
}

/* Exact FP32-activation GEMM against Q4AU tensor weights (used on the compact
 * transition, CAM-gating, and stats-to-dense projections so channel-wise
 * dynamic range outliers do not suffer INT8 activation quantization while keeping
 * all 52 heavy TDNN/local/FCM blocks on ARM64 SMMLA/SDOT q4_aud_gemm). */
static int cam_gemm_f32act(const q4_audio_file_t *f,
                           const cam_conv_t *cv,
                           uint32_t M,
                           const float *X,
                           size_t x_cap_elems,
                           float *Y,
                           size_t y_cap_elems) {
    const uint32_t N = cv->co;
    const uint32_t K = cv->k_in;
    size_t mk_elems = 0u, mn_elems = 0u;
    if (M == 0u || N == 0u || K == 0u ||
        !cam_mul_size_ok((size_t)M, (size_t)K, &mk_elems) || mk_elems > x_cap_elems ||
        !cam_mul_size_ok((size_t)M, (size_t)N, &mn_elems) || mn_elems > y_cap_elems) {
        return Q4_AUD_ERR_FORMAT;
    }
    float *w_row = (float *)malloc((size_t)K * sizeof(float));
    if (!w_row) return Q4_AUD_ERR_OOM;

    for (uint32_t n = 0u; n < N; n++) {
        if (q4_aud_tensor_row_to_f32(f, cv->w, n, w_row, K) != Q4_AUD_OK) {
            free(w_row);
            return Q4_AUD_ERR_FORMAT;
        }
        const float bias = cv->b ? cv->b[n] : 0.0f;
        for (uint32_t m = 0u; m < M; m++) {
            const size_t x_off = (size_t)m * (size_t)K;
            const size_t y_off = (size_t)m * (size_t)N + (size_t)n;
            if (x_off + (size_t)K > x_cap_elems || y_off >= y_cap_elems) {
                free(w_row);
                return Q4_AUD_ERR_FORMAT;
            }
            const float *xr = X + x_off;
            float acc = bias;
            for (uint32_t k = 0u; k < K; k++) acc += xr[k] * w_row[k];
            Y[y_off] = acc;
        }
    }
    free(w_row);
    return Q4_AUD_OK;
}

static void bn_relu_tc(const float *in_tc, const cam_bn_t *bn, uint32_t T,
                       uint32_t in_stride, float *out_tc) {
    const uint32_t C = bn->c;
#if defined(__aarch64__)
    const float32x4_t zero = vdupq_n_f32(0.0f);
#endif
    for (uint32_t t = 0u; t < T; t++) {
        const float *src = in_tc + (size_t)t * (size_t)in_stride;
        float *dst = out_tc + (size_t)t * (size_t)C;
        uint32_t c = 0u;
#if defined(__aarch64__)
        for (; c + 4u <= C; c += 4u) {
            float32x4_t v = vfmaq_f32(vld1q_f32(bn->b + c), vld1q_f32(src + c), vld1q_f32(bn->s + c));
            vst1q_f32(dst + c, vmaxq_f32(v, zero));
        }
#endif
        for (; c < C; c++) {
            float v = src[c] * bn->s[c] + bn->b[c];
            dst[c] = (v > 0.0f) ? v : 0.0f;
        }
    }
}

int q4_av_campp_embed(const q4_av_campp_ctx_t *ctx,
                      const float *pcm_16k,
                      size_t n_samples,
                      bool l2_normalize,
                      float *out_emb,
                      uint32_t embed_cap) {
    if (!ctx || !pcm_16k || n_samples == 0u || !out_emb || embed_cap < ctx->embed_dim) {
        return Q4_AUD_ERR_ARG;
    }

    const uint32_t win_len = ctx->win_length;
    const uint32_t hop     = ctx->hop_length;
    const uint32_t n_fft   = ctx->n_fft;
    const uint32_t n_mels  = ctx->n_mels;
    const uint32_t n_freqs = n_fft / 2u + 1u;

    /* 1. Exact Kaldi 80-Mel fbank (snip_edges=True; zero-pad short clips to >= win_len) */
    const uint64_t T64 = (n_samples >= (size_t)win_len)
                             ? ((uint64_t)(n_samples - (size_t)win_len) / (uint64_t)hop + 1ULL)
                             : 1ULL;
    if (T64 == 0ULL || T64 > (uint64_t)CAM_MAX_FRAMES) return Q4_AUD_ERR_ARG;
    const uint32_t T = (uint32_t)T64;

    size_t fbank_elems = 0u, fbank_bytes = 0u;
    if (!cam_mul_size_ok((size_t)n_mels, (size_t)T, &fbank_elems) ||
        !cam_mul_size_ok(fbank_elems, sizeof(float), &fbank_bytes)) {
        return Q4_AUD_ERR_OOM;
    }

    float *fbank_ft = (float *)malloc(fbank_bytes);
    float *re       = (float *)malloc((size_t)n_fft * sizeof(float));
    float *frame    = (float *)malloc((size_t)win_len * sizeof(float));
    float *pwr      = (float *)malloc((size_t)n_freqs * sizeof(float));
    q4_aud_fft_plan_t *fft_plan = q4_aud_fft_plan_create(n_fft, false);
    if (!fbank_ft || !re || !frame || !pwr || !fft_plan) {
        free(fbank_ft); free(re); free(frame); free(pwr);
        q4_aud_fft_plan_destroy(fft_plan);
        return Q4_AUD_ERR_OOM;
    }

    const float preemph = ctx->preemphasis;
    for (uint32_t t = 0u; t < T; t++) {
        const size_t base = (size_t)t * (size_t)hop;
        double mean = 0.0;
        for (uint32_t i = 0u; i < win_len; i++) {
            float v = (base + (size_t)i < n_samples) ? pcm_16k[base + (size_t)i] : 0.0f;
            if (!isfinite(v)) v = 0.0f;
            frame[i] = v;
            mean += (double)v;
        }
        const float fmean = (float)(mean / (double)win_len);
        for (uint32_t i = 0u; i < win_len; i++) frame[i] -= fmean;

        memset(re, 0, (size_t)n_fft * sizeof(float));
        re[0] = (frame[0] - preemph * frame[0]) * ctx->fbank_win[0];
        for (uint32_t i = 1u; i < win_len; i++) {
            re[i] = (frame[i] - preemph * frame[i - 1u]) * ctx->fbank_win[i];
        }
        int frc = q4_aud_fft_plan_r2c_power(fft_plan, re, pwr);
        if (frc != Q4_AUD_OK) {
            free(fbank_ft); free(re); free(frame); free(pwr);
            q4_aud_fft_plan_destroy(fft_plan);
            return frc;
        }
        for (uint32_t m = 0u; m < n_mels; m++) {
            const float   *row = ctx->fbank_fb + (size_t)m * (size_t)n_freqs;
            const uint32_t klo = ctx->mel_k_lo[m];
            const uint32_t khi = ctx->mel_k_hi[m];
            float acc = 0.0f;
            for (uint32_t k = klo; k < khi; k++) acc += row[k] * pwr[k];
            if (acc < FLT_EPSILON) acc = FLT_EPSILON;
            fbank_ft[(size_t)m * (size_t)T + (size_t)t] = logf(acc);
        }
    }
    q4_aud_fft_plan_destroy(fft_plan);
    free(re); free(frame); free(pwr);

    /* Per-utterance CMN (mean subtraction per Mel bin) */
    for (uint32_t m = 0u; m < n_mels; m++) {
        float *row = fbank_ft + (size_t)m * (size_t)T;
        double s = 0.0;
        for (uint32_t t = 0u; t < T; t++) s += (double)row[t];
        const float mu = (float)(s / (double)T);
        for (uint32_t t = 0u; t < T; t++) row[t] -= mu;
    }

    /* 2. FCM 2D ResNet Head: [1, 80, T] -> [32, 10, T] -> [T, 320] */
    const uint32_t C0 = ctx->fcm_ch;
    const uint32_t H0 = n_mels;
    const uint32_t H1 = (H0 + 1u) / 2u; /* 40 */
    const uint32_t H2 = (H1 + 1u) / 2u; /* 20 */
    const uint32_t H3 = (H2 + 1u) / 2u; /* 10 */

    size_t c0h0 = 0u, cap_b0 = 0u, b0_bytes = 0u;
    size_t c0h1 = 0u, cap_b1 = 0u, b1_bytes = 0u;
    if (!cam_mul_size_ok((size_t)C0, (size_t)H0, &c0h0) ||
        !cam_mul_size_ok(c0h0, (size_t)T, &cap_b0) ||
        !cam_mul_size_ok(cap_b0, sizeof(float), &b0_bytes) ||
        !cam_mul_size_ok((size_t)C0, (size_t)H1, &c0h1) ||
        !cam_mul_size_ok(c0h1, (size_t)T, &cap_b1) ||
        !cam_mul_size_ok(cap_b1, sizeof(float), &b1_bytes)) {
        free(fbank_ft);
        return Q4_AUD_ERR_OOM;
    }
    float *b0 = (float *)malloc(b0_bytes);
    float *b1 = (float *)malloc(b1_bytes);
    float *b2 = (float *)malloc(b1_bytes);
    float *b3 = (float *)malloc(b1_bytes);
    if (!b0 || !b1 || !b2 || !b3) {
        free(fbank_ft); free(b0); free(b1); free(b2); free(b3);
        return Q4_AUD_ERR_OOM;
    }

    cam_conv2d_ws_t c2d_ws;
    memset(&c2d_ws, 0, sizeof(c2d_ws));

    int rc = cam_conv2d_chw(ctx->file, &ctx->head_c1, fbank_ft, 1u, H0, T, 3u, 3u, 1u, 1u, ctx->n_threads, b0, cap_b0, &c2d_ws);
    free(fbank_ft);
    if (rc != Q4_AUD_OK) { cam_conv2d_ws_free(&c2d_ws); free(b0); free(b1); free(b2); free(b3); return rc; }
    relu_inplace(b0, cap_b0);

    /* layer1.0: stride=(2,1) + shortcut */
    rc = cam_conv2d_chw(ctx->file, &ctx->head_l1_0_c1, b0, C0, H0, T, 3u, 3u, 2u, 1u, ctx->n_threads, b1, cap_b1, &c2d_ws);
    if (rc == Q4_AUD_OK) {
        relu_inplace(b1, cap_b1);
        rc = cam_conv2d_chw(ctx->file, &ctx->head_l1_0_c2, b1, C0, H1, T, 3u, 3u, 1u, 1u, ctx->n_threads, b2, cap_b1, &c2d_ws);
    }
    if (rc == Q4_AUD_OK) {
        rc = cam_conv2d_chw(ctx->file, &ctx->head_l1_0_sc, b0, C0, H0, T, 1u, 1u, 2u, 0u, ctx->n_threads, b3, cap_b1, &c2d_ws);
    }
    free(b0);
    if (rc != Q4_AUD_OK) { cam_conv2d_ws_free(&c2d_ws); free(b1); free(b2); free(b3); return rc; }
    for (size_t i = 0u; i < cap_b1; i++) {
        float v = b2[i] + b3[i];
        b1[i] = (v > 0.0f) ? v : 0.0f;
    }

    /* layer1.1: stride=(1,1) identity */
    rc = cam_conv2d_chw(ctx->file, &ctx->head_l1_1_c1, b1, C0, H1, T, 3u, 3u, 1u, 1u, ctx->n_threads, b2, cap_b1, &c2d_ws);
    if (rc == Q4_AUD_OK) {
        relu_inplace(b2, cap_b1);
        rc = cam_conv2d_chw(ctx->file, &ctx->head_l1_1_c2, b2, C0, H1, T, 3u, 3u, 1u, 1u, ctx->n_threads, b3, cap_b1, &c2d_ws);
    }
    if (rc != Q4_AUD_OK) { cam_conv2d_ws_free(&c2d_ws); free(b1); free(b2); free(b3); return rc; }
    for (size_t i = 0u; i < cap_b1; i++) {
        float v = b1[i] + b3[i];
        b1[i] = (v > 0.0f) ? v : 0.0f;
    }

    /* layer2.0: stride=(2,1) + shortcut */
    rc = cam_conv2d_chw(ctx->file, &ctx->head_l2_0_c1, b1, C0, H1, T, 3u, 3u, 2u, 1u, ctx->n_threads, b2, cap_b1, &c2d_ws);
    if (rc == Q4_AUD_OK) {
        relu_inplace(b2, (size_t)C0 * (size_t)H2 * (size_t)T);
        rc = cam_conv2d_chw(ctx->file, &ctx->head_l2_0_c2, b2, C0, H2, T, 3u, 3u, 1u, 1u, ctx->n_threads, b3, cap_b1, &c2d_ws);
    }
    if (rc == Q4_AUD_OK) {
        /* reuse b2 for shortcut output */
        rc = cam_conv2d_chw(ctx->file, &ctx->head_l2_0_sc, b1, C0, H1, T, 1u, 1u, 2u, 0u, ctx->n_threads, b2, cap_b1, &c2d_ws);
    }
    if (rc != Q4_AUD_OK) { cam_conv2d_ws_free(&c2d_ws); free(b1); free(b2); free(b3); return rc; }
    for (size_t i = 0u; i < (size_t)C0 * (size_t)H2 * (size_t)T; i++) {
        float v = b3[i] + b2[i];
        b1[i] = (v > 0.0f) ? v : 0.0f;
    }

    /* layer2.1: stride=(1,1) identity */
    rc = cam_conv2d_chw(ctx->file, &ctx->head_l2_1_c1, b1, C0, H2, T, 3u, 3u, 1u, 1u, ctx->n_threads, b2, cap_b1, &c2d_ws);
    if (rc == Q4_AUD_OK) {
        relu_inplace(b2, (size_t)C0 * (size_t)H2 * (size_t)T);
        rc = cam_conv2d_chw(ctx->file, &ctx->head_l2_1_c2, b2, C0, H2, T, 3u, 3u, 1u, 1u, ctx->n_threads, b3, cap_b1, &c2d_ws);
    }
    if (rc != Q4_AUD_OK) { cam_conv2d_ws_free(&c2d_ws); free(b1); free(b2); free(b3); return rc; }
    for (size_t i = 0u; i < (size_t)C0 * (size_t)H2 * (size_t)T; i++) {
        float v = b1[i] + b3[i];
        b1[i] = (v > 0.0f) ? v : 0.0f;
    }

    /* head.conv2: stride=(2,1) -> [32, 10, T] -> flatten [320, T] */
    rc = cam_conv2d_chw(ctx->file, &ctx->head_c2, b1, C0, H2, T, 3u, 3u, 2u, 1u, ctx->n_threads, b2, cap_b1, &c2d_ws);
    cam_conv2d_ws_free(&c2d_ws);
    free(b1); free(b3);
    if (rc != Q4_AUD_OK) { free(b2); return rc; }
    const uint32_t C_fcm = C0 * H3; /* 320 */
    if ((size_t)C_fcm * (size_t)T > cap_b1) { free(b2); return Q4_AUD_ERR_FORMAT; }
    relu_inplace(b2, (size_t)C_fcm * (size_t)T);

    /* 3. TDNN Conv1D(C_fcm -> C_tdnn, k=tdnn_k, s=tdnn_stride, pad=tdnn_k/2) + ReLU -> [T2, C_tdnn] */
    const uint32_t tk   = ctx->tdnn_k;
    const uint32_t tpad = tk / 2u;
    const uint32_t ts   = ctx->tdnn_stride;
    if ((uint64_t)T + 2ULL * (uint64_t)tpad < (uint64_t)tk) { free(b2); return Q4_AUD_ERR_FORMAT; }
    const uint64_t T2_64 = ((uint64_t)T + 2ULL * (uint64_t)tpad - (uint64_t)tk) / (uint64_t)ts + 1ULL;
    uint32_t td_k = 0u;
    if (T2_64 == 0ULL || T2_64 > UINT32_MAX || !cam_mul_u32_ok(C_fcm, tk, &td_k) || ctx->tdnn.k_in != td_k) {
        free(b2);
        return Q4_AUD_ERR_FORMAT;
    }
    const uint32_t T2 = (uint32_t)T2_64;

    size_t td_col_e = 0u, td_col_b = 0u, cur_tc_e = 0u, cur_tc_b = 0u;
    if (!cam_mul_size_ok((size_t)T2, (size_t)td_k, &td_col_e) ||
        !cam_mul_size_ok(td_col_e, sizeof(float), &td_col_b) ||
        !cam_mul_size_ok((size_t)T2, (size_t)ctx->tdnn.co, &cur_tc_e) ||
        !cam_mul_size_ok(cur_tc_e, sizeof(float), &cur_tc_b)) {
        free(b2);
        return Q4_AUD_ERR_OOM;
    }
    float *td_col = (float *)malloc(td_col_b);
    float *cur_tc = (float *)malloc(cur_tc_b);
    if (!td_col || !cur_tc) {
        free(b2); free(td_col); free(cur_tc);
        return Q4_AUD_ERR_OOM;
    }
    for (uint32_t t = 0u; t < T2; t++) {
        float *row = td_col + (size_t)t * (size_t)td_k;
        for (uint32_t c = 0u; c < C_fcm; c++) {
            const size_t c_base = (size_t)c * (size_t)T;
            for (uint32_t k = 0u; k < tk; k++) {
                const int64_t ti = (int64_t)t * (int64_t)ts + (int64_t)k - (int64_t)tpad;
                float val = 0.0f;
                if (ti >= 0 && ti < (int64_t)T) {
                    const size_t src_idx = c_base + (size_t)ti;
                    if (src_idx < cap_b1) val = b2[src_idx];
                }
                row[(size_t)c * (size_t)tk + (size_t)k] = val;
            }
        }
    }
    free(b2);

    q4_aud_gemm(q4_aud_tensor_data(ctx->file, ctx->tdnn.w), ctx->tdnn.w->qtype,
                T2, ctx->tdnn.co, td_k, ctx->tdnn.b, td_col, cur_tc, ctx->n_threads);
    free(td_col);
    relu_inplace(cur_tc, (size_t)T2 * (size_t)ctx->tdnn.co);
    uint32_t cur_c = ctx->tdnn.co;

    /* 4. Three Dense-TDNN CAM++ blocks + Transitions (time-major [T2, C]) */
    const uint32_t seg_sz = ctx->seg_pool_size;
    const uint32_t n_segs = ((T2 - 1u) / seg_sz) + 1u;

    for (int bi = 0; bi < 3; bi++) {
        const cam_block_t *blk = &ctx->blocks[bi];
        const uint32_t c_final = blk->tr_bn.c;
        size_t dense_elems = 0u, dense_bytes = 0u;
        if (cur_c > c_final ||
            !cam_mul_size_ok((size_t)T2, (size_t)c_final, &dense_elems) ||
            !cam_mul_size_ok(dense_elems, sizeof(float), &dense_bytes)) {
            free(cur_tc);
            return Q4_AUD_ERR_FORMAT;
        }
        /* Allocate single dense growth buffer [T2, c_final] */
        float *dense_buf = (float *)calloc(dense_elems, sizeof(float));
        float *bn_tmp    = (float *)calloc(dense_elems, sizeof(float));
        if (!dense_buf || !bn_tmp) {
            free(cur_tc); free(dense_buf); free(bn_tmp);
            return Q4_AUD_ERR_OOM;
        }
        /* Copy initial channels [T2, cur_c] into [T2, c_final] */
        for (uint32_t t = 0u; t < T2; t++) {
            memcpy(dense_buf + (size_t)t * (size_t)c_final,
                   cur_tc + (size_t)t * (size_t)cur_c,
                   (size_t)cur_c * sizeof(float));
        }
        free(cur_tc);
        cur_tc = NULL;

        /* Hoist reusable per-block scratch across all blk->depth dense layers
         * (eliminates 7 * depth inner-loop malloc/calloc/free calls per block). */
        if (blk->depth > 0u) {
        uint32_t max_bn_c = 0u, max_out_c = 0u, max_mid_c = 0u;
        for (uint32_t j = 0u; j < blk->depth; j++) {
            if (blk->layers[j].l1.co  > max_bn_c)  max_bn_c  = blk->layers[j].l1.co;
            if (blk->layers[j].loc.co > max_out_c) max_out_c = blk->layers[j].loc.co;
            if (blk->layers[j].c1.co  > max_mid_c) max_mid_c = blk->layers[j].c1.co;
        }
        uint32_t max_bn_c3 = 0u;
        size_t max_z_e = 0u, max_z_b = 0u, max_col3_e = 0u, max_col3_b = 0u;
        size_t max_loc_e = 0u, max_loc_b = 0u, max_ctx_e = 0u, max_c1_e = 0u, max_mask_e = 0u;
        size_t max_ctx_b = 0u, max_c1_b = 0u, max_mask_b = 0u, max_gmean_b = 0u;
        if (max_bn_c == 0u || max_out_c == 0u || max_mid_c == 0u ||
            !cam_mul_u32_ok(max_bn_c, 3u, &max_bn_c3) ||
            !cam_mul_size_ok((size_t)T2, (size_t)max_bn_c, &max_z_e) ||
            !cam_mul_size_ok(max_z_e, sizeof(float), &max_z_b) ||
            !cam_mul_size_ok((size_t)T2, (size_t)max_bn_c3, &max_col3_e) ||
            !cam_mul_size_ok(max_col3_e, sizeof(float), &max_col3_b) ||
            !cam_mul_size_ok((size_t)T2, (size_t)max_out_c, &max_loc_e) ||
            !cam_mul_size_ok(max_loc_e, sizeof(float), &max_loc_b) ||
            !cam_mul_size_ok((size_t)n_segs, (size_t)max_bn_c, &max_ctx_e) ||
            !cam_mul_size_ok(max_ctx_e, sizeof(float), &max_ctx_b) ||
            !cam_mul_size_ok((size_t)n_segs, (size_t)max_mid_c, &max_c1_e) ||
            !cam_mul_size_ok(max_c1_e, sizeof(float), &max_c1_b) ||
            !cam_mul_size_ok((size_t)n_segs, (size_t)max_out_c, &max_mask_e) ||
            !cam_mul_size_ok(max_mask_e, sizeof(float), &max_mask_b) ||
            !cam_mul_size_ok((size_t)max_bn_c, sizeof(float), &max_gmean_b)) {
            free(dense_buf); free(bn_tmp);
            return Q4_AUD_ERR_OOM;
        }
        float *z_tc   = (float *)malloc(max_z_b);
        float *col3   = (float *)malloc(max_col3_b);
        float *loc_tc = (float *)malloc(max_loc_b);
        float *ctx_s  = (float *)malloc(max_ctx_b);
        float *c1_s   = (float *)malloc(max_c1_b);
        float *mask_s = (float *)malloc(max_mask_b);
        float *g_mean = (float *)malloc(max_gmean_b);
        if (!z_tc || !col3 || !loc_tc || !ctx_s || !c1_s || !mask_s || !g_mean) {
            free(dense_buf); free(bn_tmp); free(z_tc); free(col3);
            free(loc_tc); free(ctx_s); free(c1_s); free(mask_s); free(g_mean);
            return Q4_AUD_ERR_OOM;
        }

        uint32_t c_pos = cur_c;
        for (uint32_t j = 0u; j < blk->depth; j++) {
            const cam_tdnnd_layer_t *ly = &blk->layers[j];
            const uint32_t bn_c   = ly->l1.co;
            const uint32_t out_c  = ly->loc.co;
            const uint32_t mid_c  = ly->c1.co;
            const uint32_t dil    = blk->dilation;
            if (bn_c == 0u || bn_c > max_bn_c || out_c > max_out_c || mid_c > max_mid_c ||
                ly->bn.c > c_final || c_pos > c_final || out_c > c_final - c_pos) {
                free(dense_buf); free(bn_tmp); free(z_tc); free(col3);
                free(loc_tc); free(ctx_s); free(c1_s); free(mask_s); free(g_mean);
                return Q4_AUD_ERR_FORMAT;
            }
            memset(g_mean, 0, (size_t)bn_c * sizeof(float));

            /* BN + ReLU + 1x1 Conv1D + ReLU */
            bn_relu_tc(dense_buf, &ly->bn, T2, c_final, bn_tmp);
            q4_aud_gemm(q4_aud_tensor_data(ctx->file, ly->l1.w), ly->l1.w->qtype,
                        T2, bn_c, ly->l1.k_in, ly->l1.b, bn_tmp, z_tc, ctx->n_threads);
            relu_inplace(z_tc, (size_t)T2 * (size_t)bn_c);

            /* Local dilated 1D Conv(k=3, d=dil, pad=dil) */
            for (uint32_t t = 0u; t < T2; t++) {
                float *dst = col3 + (size_t)t * (size_t)(bn_c * 3u);
                const int64_t t0 = (int64_t)t - (int64_t)dil;
                const int64_t t1 = (int64_t)t;
                const int64_t t2 = (int64_t)t + (int64_t)dil;
                const float *r0 = (t0 >= 0 && t0 < (int64_t)T2) ? (z_tc + (size_t)t0 * (size_t)bn_c) : NULL;
                const float *r1 = z_tc + (size_t)t1 * (size_t)bn_c;
                const float *r2 = (t2 >= 0 && t2 < (int64_t)T2) ? (z_tc + (size_t)t2 * (size_t)bn_c) : NULL;
                for (uint32_t c = 0u; c < bn_c; c++) {
                    dst[(size_t)c * 3u + 0u] = r0 ? r0[c] : 0.0f;
                    dst[(size_t)c * 3u + 1u] = r1[c];
                    dst[(size_t)c * 3u + 2u] = r2 ? r2[c] : 0.0f;
                }
            }
            q4_aud_gemm(q4_aud_tensor_data(ctx->file, ly->loc.w), ly->loc.w->qtype,
                        T2, out_c, bn_c * 3u, ly->loc.b, col3, loc_tc, ctx->n_threads);

            /* Exact segment-level CAM pooling: global_mean + seg_mean[s] */
            const float inv_t2 = 1.0f / (float)T2;
            for (uint32_t t = 0u; t < T2; t++) {
                const float *zr = z_tc + (size_t)t * (size_t)bn_c;
                for (uint32_t c = 0u; c < bn_c; c++) g_mean[c] += zr[c];
            }
            for (uint32_t c = 0u; c < bn_c; c++) g_mean[c] *= inv_t2;

            for (uint32_t s = 0u; s < n_segs; s++) {
                const uint32_t ts0 = s * seg_sz;
                uint32_t ts1 = ts0 + seg_sz;
                if (ts1 > T2) ts1 = T2;
                const float inv_len = 1.0f / (float)(ts1 - ts0);
                float *dst = ctx_s + (size_t)s * (size_t)bn_c;
                memset(dst, 0, (size_t)bn_c * sizeof(float));
                for (uint32_t t = ts0; t < ts1; t++) {
                    const float *zr = z_tc + (size_t)t * (size_t)bn_c;
                    for (uint32_t c = 0u; c < bn_c; c++) dst[c] += zr[c];
                }
                for (uint32_t c = 0u; c < bn_c; c++) dst[c] = g_mean[c] + dst[c] * inv_len;
            }

            const size_t ctx_elems  = (size_t)n_segs * (size_t)bn_c;
            const size_t c1_elems   = (size_t)n_segs * (size_t)mid_c;
            const size_t mask_elems = (size_t)n_segs * (size_t)out_c;
            int crc = cam_gemm_f32act(ctx->file, &ly->c1, n_segs, ctx_s, ctx_elems, c1_s, c1_elems);
            if (crc == Q4_AUD_OK) {
                relu_inplace(c1_s, c1_elems);
                crc = cam_gemm_f32act(ctx->file, &ly->c2, n_segs, c1_s, c1_elems, mask_s, mask_elems);
            }
            if (crc != Q4_AUD_OK) {
                free(dense_buf); free(bn_tmp); free(z_tc); free(col3);
                free(loc_tc); free(ctx_s); free(c1_s); free(mask_s); free(g_mean);
                return crc;
            }
            for (size_t k = 0u; k < mask_elems; k++) {
                float v = mask_s[k];
                if (v < -60.0f) v = -60.0f;
                if (v > 60.0f)  v = 60.0f;
                mask_s[k] = 1.0f / (1.0f + expf(-v));
            }

            /* Multiply local * broadcast(mask) and append to dense_buf[t, c_pos..] */
            for (uint32_t t = 0u; t < T2; t++) {
                const size_t seg_idx = (size_t)(t / seg_sz);
                const size_t m_base  = seg_idx * (size_t)out_c;
                const size_t d_base  = (size_t)t * (size_t)c_final + (size_t)c_pos;
                if (m_base + (size_t)out_c > mask_elems || d_base + (size_t)out_c > dense_elems) {
                    free(dense_buf); free(bn_tmp); free(z_tc); free(col3);
                    free(loc_tc); free(ctx_s); free(c1_s); free(mask_s); free(g_mean);
                    return Q4_AUD_ERR_FORMAT;
                }
                const float *mr = mask_s + m_base;
                const float *lr = loc_tc + (size_t)t * (size_t)out_c;
                float *dr = dense_buf + d_base;
                for (uint32_t c = 0u; c < out_c; c++) dr[c] = lr[c] * mr[c];
            }
            c_pos += out_c;
        }
        free(z_tc); free(col3); free(loc_tc);
        free(ctx_s); free(c1_s); free(mask_s); free(g_mean);
        }

        /* Transition: BN + ReLU + 1x1 Conv1D (+ ReLU on block 3 out_nonlinear) */
        bn_relu_tc(dense_buf, &blk->tr_bn, T2, c_final, bn_tmp);
        free(dense_buf);

        cur_c  = blk->tr.co;
        size_t tr_elems = 0u, tr_bytes = 0u;
        if (!cam_mul_size_ok((size_t)T2, (size_t)cur_c, &tr_elems) ||
            !cam_mul_size_ok(tr_elems, sizeof(float), &tr_bytes)) {
            free(bn_tmp);
            return Q4_AUD_ERR_OOM;
        }
        cur_tc = (float *)malloc(tr_bytes);
        if (!cur_tc) {
            free(bn_tmp);
            return Q4_AUD_ERR_OOM;
        }
        int trc = cam_gemm_f32act(ctx->file, &blk->tr, T2, bn_tmp, dense_elems, cur_tc, tr_elems);
        free(bn_tmp);
        if (trc != Q4_AUD_OK) {
            free(cur_tc);
            return trc;
        }
        if (bi == 2) relu_inplace(cur_tc, tr_elems);
    }

    /* 5. Statistics Pooling: [mean(cur_c), unbiased_std(cur_c)] -> [2 * cur_c] */
    uint32_t stats_c = 0u;
    if (!cam_mul_u32_ok(cur_c, 2u, &stats_c) || ctx->dense.k_in != stats_c) {
        free(cur_tc);
        return Q4_AUD_ERR_FORMAT;
    }
    float *stats = (float *)calloc((size_t)stats_c, sizeof(float));
    if (!stats) {
        free(cur_tc);
        return Q4_AUD_ERR_OOM;
    }
    for (uint32_t c = 0u; c < cur_c; c++) {
        double sum = 0.0;
        for (uint32_t t = 0u; t < T2; t++) sum += (double)cur_tc[(size_t)t * (size_t)cur_c + (size_t)c];
        const double mu = sum / (double)T2;
        double var_sum = 0.0;
        for (uint32_t t = 0u; t < T2; t++) {
            const double d = (double)cur_tc[(size_t)t * (size_t)cur_c + (size_t)c] - mu;
            var_sum += d * d;
        }
        const double denom = (T2 > 1u) ? (double)(T2 - 1u) : 1.0;
        stats[c]         = (float)mu;
        stats[cur_c + c] = (float)sqrt(var_sum / denom);
    }
    free(cur_tc);

    /* 6. BN-folded Dense -> [embed_dim] (FP32 stats x dequant Q8_0) + optional L2 normalization */
    int drc = cam_gemm_f32act(ctx->file, &ctx->dense, 1u, stats, (size_t)(cur_c * 2u), out_emb, (size_t)embed_cap);
    free(stats);
    if (drc != Q4_AUD_OK) return drc;

    if (l2_normalize) {
        double n2 = 0.0;
        for (uint32_t i = 0u; i < ctx->embed_dim; i++) n2 += (double)out_emb[i] * (double)out_emb[i];
        const float inv = (n2 > 1e-24) ? (float)(1.0 / sqrt(n2)) : 0.0f;
        for (uint32_t i = 0u; i < ctx->embed_dim; i++) out_emb[i] *= inv;
    }
    return Q4_AUD_OK;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
