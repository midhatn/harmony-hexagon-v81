/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_av_ced_tiny.c — Pure-C11 Clean-Room CED-Tiny Audio Event Tagger &
 *                    Speech-VAD Gate (Q4AU v1, Apache-2.0 weights)
 *
 * 100% clean-room implementation reading all model dimensions, Mel filterbank,
 * folded init_bn affine params, class labels, and curated allowlist directly
 * from the SHA-256-verified Q4AU v1 container.
 */

#define _GNU_SOURCE
#include "q4_av_ced_tiny.h"

#include <ctype.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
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

typedef struct ced_blk_weights_s {
    float                         *n1_w;
    float                         *n1_b;
    const q4_audio_tensor_entry_t *qkv_w;
    float                         *qkv_b;
    const q4_audio_tensor_entry_t *proj_w;
    float                         *proj_b;
    float                         *n2_w;
    float                         *n2_b;
    const q4_audio_tensor_entry_t *fc1_w;
    float                         *fc1_b;
    const q4_audio_tensor_entry_t *fc2_w;
    float                         *fc2_b;
} ced_blk_weights_t;

struct q4_av_ced_ctx_s {
    q4_audio_file_t *file;
    int              n_threads;

    uint32_t sample_rate;
    uint32_t n_mels;
    uint32_t n_fft;
    uint32_t win_size;
    uint32_t hop_size;
    uint32_t embed_dim;
    uint32_t depth;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t mlp_dim;
    uint32_t patch_size;
    uint32_t patch_stride;
    uint32_t freq_patches;
    uint32_t max_time_patches;
    uint32_t n_classes;
    uint32_t speech_class_id;

    float speech_vad_threshold;
    float event_threshold;
    float alert_threshold;
    float ln_eps;
    float out_ln_eps;
    float log_clamp_min;

    /* Loaded FP32 small parameters */
    float    *mel_fb;        /* [n_mels, n_fft/2 + 1] */
    float    *mel_win;       /* [win_size] */
    uint32_t *mel_k_lo;      /* [n_mels] sparse nonzero Mel bin start */
    uint32_t *mel_k_hi;      /* [n_mels] sparse nonzero Mel bin end (exclusive) */
    float *init_bn_scale; /* [n_mels] */
    float *init_bn_bias;  /* [n_mels] */
    float *patch_bias;    /* [embed_dim] */
    float *freq_pe;       /* [freq_patches, embed_dim] */
    float *time_pe;       /* [max_time_patches, embed_dim] */
    float *norm_w;        /* [embed_dim] */
    float *norm_b;        /* [embed_dim] */
    float *out_n_w;       /* [embed_dim] */
    float *out_n_b;       /* [embed_dim] */
    float *out_b;         /* [n_classes] */

    /* Quantized weight descriptors (zero-copy mmap pointers in file) */
    const q4_audio_tensor_entry_t *patch_w;
    const q4_audio_tensor_entry_t *out_w;
    ced_blk_weights_t             *blocks;

    /* Dynamic class labels & allowlist bitmasks loaded from Q4AU */
    char    **labels;
    uint8_t  *allow_mask; /* [n_classes]: 1 if curated allowlisted */
    uint8_t  *alert_mask; /* [n_classes]: 1 if high-priority alert */

    /* Reusable per-context window scratch arena + cached FFT plan (TSan-clean via trylock) */
    pthread_mutex_t    ws_mu;
    bool               ws_mu_init;
    q4_aud_fft_plan_t *fft_plan;
    float             *ws_re;
    float             *ws_pwr;
    float             *ws_mel;
    size_t             ws_mel_cap;
    float             *ws_x_patch;
    size_t             ws_x_patch_cap;
    float             *ws_tokens;
    size_t             ws_tokens_cap;
    float             *ws_h_buf;
    size_t             ws_h_cap;
    float             *ws_attn_out;
    size_t             ws_attn_cap;
    float             *ws_proj_out;
    size_t             ws_proj_cap;
    float             *ws_qkv;
    size_t             ws_qkv_cap;
    float             *ws_mlp;
    size_t             ws_mlp_cap;
    float             *ws_scores;
    size_t             ws_scores_cap;
    float             *ws_pooled;
    float             *ws_logits;
};

static bool ced_ensure_f32(float **ptr, size_t *cap, size_t needed) {
    if (needed == 0u) return true;
    if (*ptr && *cap >= needed) return true;
    if (needed > SIZE_MAX / sizeof(float)) return false;
    float *nb = (float *)malloc(needed * sizeof(float));
    if (!nb) return false;
    free(*ptr);
    *ptr = nb;
    *cap = needed;
    return true;
}

#define CED_MAX_FRAMES  65536u
#define CED_MAX_WINDOWS 65536u

static bool ced_mul_size_ok(size_t a, size_t b, size_t *out) {
#if defined(__GNUC__) || defined(__clang__)
    return !__builtin_mul_overflow(a, b, out);
#else
    if (a != 0u && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
#endif
}

static bool ced_mul_u32_ok(uint32_t a, uint32_t b, uint32_t *out) {
#if defined(__GNUC__) || defined(__clang__)
    return !__builtin_mul_overflow(a, b, out);
#else
    if (a != 0u && b > UINT32_MAX / a) return false;
    *out = a * b;
    return true;
#endif
}

static void ced_set_err(char *buf, size_t cap, const char *msg) {
    if (buf && cap > 0u) snprintf(buf, cap, "%s", msg ? msg : "ced error");
}

static bool ced_load_f32(const q4_audio_file_t *f, const char *name,
                         size_t expected_elems, float **out_ptr) {
    const q4_audio_tensor_entry_t *te = q4_aud_find_tensor(f, name);
    if (!te || te->n_dims == 0u || expected_elems == 0u) return false;
    size_t n = 1u;
    for (uint32_t i = 0u; i < te->n_dims; i++) {
        if (te->dims[i] == 0u || n > SIZE_MAX / (size_t)te->dims[i]) return false;
        n *= (size_t)te->dims[i];
    }
    if (n != expected_elems) return false;
    float *buf = (float *)malloc(expected_elems * sizeof(float));
    if (!buf) return false;
    if (q4_aud_tensor_to_f32(f, te, buf, n) != Q4_AUD_OK) {
        free(buf);
        return false;
    }
    *out_ptr = buf;
    return true;
}

static bool ced_find_mat(const q4_audio_file_t *f, const char *name,
                         uint32_t rows, uint32_t cols,
                         const q4_audio_tensor_entry_t **out_te) {
    const q4_audio_tensor_entry_t *te = q4_aud_find_tensor(f, name);
    if (!te || te->n_dims != 2u || te->dims[0] != rows || te->dims[1] != cols ||
        !q4_aud_tensor_data(f, te)) return false;
    *out_te = te;
    return true;
}

/* Parse a JSON integer array field like "allowlist_ids":[8,11,14,...] from meta_json */
static void ced_parse_id_array(const char *json, const char *key,
                               uint8_t *mask, uint32_t n_classes) {
    if (!json || !key || !mask || n_classes == 0u) return;
    char pat[96];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return;
    p += strlen(pat);
    while (*p && *p != ':') p++;
    if (*p != ':') return;
    p++;
    while (*p && isspace((unsigned char)*p)) p++;
    if (*p != '[') return;
    p++;
    while (*p && *p != ']') {
        while (*p && (isspace((unsigned char)*p) || *p == ',')) p++;
        if (*p == ']' || !*p) break;
        if (!isdigit((unsigned char)*p)) break;
        char *endp = NULL;
        unsigned long v = strtoul(p, &endp, 10);
        if (endp == p) break;
        if (v < (unsigned long)n_classes) mask[v] = 1u;
        p = endp;
    }
}

static bool ced_parse_vocab_labels(const q4_audio_file_t *f,
                                   uint32_t n_classes,
                                   char ***out_labels) {
    char **arr = (char **)calloc((size_t)n_classes, sizeof(char *));
    if (!arr) return false;
    if (f->vocab_buf && f->vocab_len > 0u) {
        const char *p = (const char *)f->vocab_buf;
        const char *end = p + f->vocab_len;
        uint32_t idx = 0u;
        while (p < end && idx < n_classes) {
            const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
            size_t len = nl ? (size_t)(nl - p) : (size_t)(end - p);
            while (len > 0u && p[len - 1u] == '\r') len--;
            char *s = (char *)malloc(len + 1u);
            if (!s) {
                for (uint32_t j = 0u; j < idx; j++) free(arr[j]);
                free(arr);
                return false;
            }
            if (len > 0u) memcpy(s, p, len);
            s[len] = '\0';
            arr[idx++] = s;
            p = nl ? (nl + 1) : end;
        }
    }
    for (uint32_t i = 0u; i < n_classes; i++) {
        if (!arr[i]) {
            char tmp[32];
            snprintf(tmp, sizeof(tmp), "class_%u", i);
            size_t l = strlen(tmp);
            arr[i] = (char *)malloc(l + 1u);
            if (!arr[i]) {
                for (uint32_t j = 0u; j < i; j++) free(arr[j]);
                free(arr);
                return false;
            }
            memcpy(arr[i], tmp, l + 1u);
        }
    }
    *out_labels = arr;
    return true;
}

void q4_av_ced_close(q4_av_ced_ctx_t *ctx) {
    if (!ctx) return;
    free(ctx->mel_fb);
    free(ctx->mel_win);
    free(ctx->mel_k_lo);
    free(ctx->mel_k_hi);
    free(ctx->init_bn_scale);
    free(ctx->init_bn_bias);
    free(ctx->patch_bias);
    free(ctx->freq_pe);
    free(ctx->time_pe);
    free(ctx->norm_w);
    free(ctx->norm_b);
    free(ctx->out_n_w);
    free(ctx->out_n_b);
    free(ctx->out_b);
    if (ctx->blocks) {
        for (uint32_t i = 0u; i < ctx->depth; i++) {
            free(ctx->blocks[i].n1_w);
            free(ctx->blocks[i].n1_b);
            free(ctx->blocks[i].qkv_b);
            free(ctx->blocks[i].proj_b);
            free(ctx->blocks[i].n2_w);
            free(ctx->blocks[i].n2_b);
            free(ctx->blocks[i].fc1_b);
            free(ctx->blocks[i].fc2_b);
        }
        free(ctx->blocks);
    }
    if (ctx->labels) {
        for (uint32_t i = 0u; i < ctx->n_classes; i++) free(ctx->labels[i]);
        free(ctx->labels);
    }
    free(ctx->allow_mask);
    free(ctx->alert_mask);
    q4_aud_fft_plan_destroy(ctx->fft_plan);
    free(ctx->ws_re);
    free(ctx->ws_pwr);
    free(ctx->ws_mel);
    free(ctx->ws_x_patch);
    free(ctx->ws_tokens);
    free(ctx->ws_h_buf);
    free(ctx->ws_attn_out);
    free(ctx->ws_proj_out);
    free(ctx->ws_qkv);
    free(ctx->ws_mlp);
    free(ctx->ws_scores);
    free(ctx->ws_pooled);
    free(ctx->ws_logits);
    if (ctx->ws_mu_init) {
        pthread_mutex_destroy(&ctx->ws_mu);
        ctx->ws_mu_init = false;
    }
    if (ctx->file) q4_aud_file_close(ctx->file);
    free(ctx);
    q4_aud_scratch_release();
}

int q4_av_ced_open(const char *q4aud_path,
                   bool verify_sha256,
                   int n_threads,
                   q4_av_ced_ctx_t **out_ctx,
                   char *err_buf,
                   size_t err_cap) {
    if (out_ctx) *out_ctx = NULL;
    if (!q4aud_path || !q4aud_path[0] || !out_ctx) {
        ced_set_err(err_buf, err_cap, "q4_av_ced_open: invalid arguments");
        return Q4_AUD_ERR_ARG;
    }

    q4_audio_file_t *f = NULL;
    int rc = q4_aud_file_open(q4aud_path, verify_sha256, &f, err_buf, err_cap);
    if (rc != Q4_AUD_OK) return rc;
    if (f->hdr.model_kind != (uint32_t)Q4_AUD_MODEL_AV_CED_TINY) {
        q4_aud_file_close(f);
        ced_set_err(err_buf, err_cap, "q4_av_ced_open: unexpected Q4AU model_kind");
        return Q4_AUD_ERR_FORMAT;
    }

    q4_av_ced_ctx_t *ctx = (q4_av_ced_ctx_t *)calloc(1u, sizeof(*ctx));
    if (!ctx) {
        q4_aud_file_close(f);
        ced_set_err(err_buf, err_cap, "q4_av_ced_open: OOM");
        return Q4_AUD_ERR_OOM;
    }
    ctx->file      = f;
    ctx->n_threads = (n_threads > 0) ? n_threads : 4;
    if (pthread_mutex_init(&ctx->ws_mu, NULL) == 0) {
        ctx->ws_mu_init = true;
    }

    /* Read ALL model geometry dynamically from header + meta_json + tensor table */
    const char *mj = f->meta_json;
    ctx->sample_rate = f->hdr.sample_rate;
    ctx->n_mels      = f->hdr.n_mel_bins;
    ctx->n_fft       = f->hdr.n_fft;
    ctx->hop_size    = f->hdr.hop_length;
    ctx->win_size    = ctx->n_fft;
    (void)q4_aud_meta_get_u32(mj, "win_size", &ctx->win_size);
    if (!q4_aud_meta_get_u32(mj, "embed_dim", &ctx->embed_dim) ||
        !q4_aud_meta_get_u32(mj, "depth", &ctx->depth) ||
        !q4_aud_meta_get_u32(mj, "num_heads", &ctx->num_heads) ||
        !q4_aud_meta_get_u32(mj, "mlp_dim", &ctx->mlp_dim) ||
        !q4_aud_meta_get_u32(mj, "patch_size", &ctx->patch_size) ||
        !q4_aud_meta_get_u32(mj, "patch_stride", &ctx->patch_stride) ||
        !q4_aud_meta_get_u32(mj, "n_classes", &ctx->n_classes)) {
        ced_set_err(err_buf, err_cap, "q4_av_ced_open: missing geometry keys in meta_json");
        q4_av_ced_close(ctx);
        return Q4_AUD_ERR_FORMAT;
    }
    ctx->speech_class_id      = 0u;
    ctx->speech_vad_threshold = 0.25f;
    ctx->event_threshold      = 0.30f;
    ctx->alert_threshold      = 0.15f;
    ctx->ln_eps               = 1e-6f;
    ctx->out_ln_eps           = 1e-5f;
    ctx->log_clamp_min        = 1e-10f;
    (void)q4_aud_meta_get_u32(mj, "speech_class_id", &ctx->speech_class_id);
    (void)q4_aud_meta_get_f32(mj, "speech_vad_threshold", &ctx->speech_vad_threshold);
    (void)q4_aud_meta_get_f32(mj, "event_threshold", &ctx->event_threshold);
    (void)q4_aud_meta_get_f32(mj, "alert_threshold", &ctx->alert_threshold);
    (void)q4_aud_meta_get_f32(mj, "ln_eps", &ctx->ln_eps);
    (void)q4_aud_meta_get_f32(mj, "out_ln_eps", &ctx->out_ln_eps);
    (void)q4_aud_meta_get_f32(mj, "log_clamp_min", &ctx->log_clamp_min);

    const q4_audio_tensor_entry_t *fpe_te = q4_aud_find_tensor(f, "freq_pos_embed");
    const q4_audio_tensor_entry_t *tpe_te = q4_aud_find_tensor(f, "time_pos_embed");
    if (!fpe_te || fpe_te->n_dims != 2u || !tpe_te || tpe_te->n_dims != 2u ||
        fpe_te->dims[1] != ctx->embed_dim || tpe_te->dims[1] != ctx->embed_dim) {
        ced_set_err(err_buf, err_cap, "q4_av_ced_open: invalid positional embedding tensors");
        q4_av_ced_close(ctx);
        return Q4_AUD_ERR_FORMAT;
    }
    ctx->freq_patches     = fpe_te->dims[0];
    ctx->max_time_patches = tpe_te->dims[0];

    if (ctx->sample_rate == 0u || ctx->n_mels == 0u || ctx->n_mels > 512u ||
        ctx->n_fft < 16u || ctx->n_fft > 16384u || (ctx->n_fft & (ctx->n_fft - 1u)) != 0u ||
        ctx->win_size == 0u || ctx->win_size > ctx->n_fft || ctx->hop_size == 0u ||
        ctx->embed_dim == 0u || ctx->embed_dim > 4096u ||
        ctx->mlp_dim == 0u || ctx->mlp_dim > 16384u ||
        ctx->depth == 0u || ctx->depth > 64u ||
        ctx->num_heads == 0u || (ctx->embed_dim % ctx->num_heads) != 0u ||
        ctx->patch_size == 0u || ctx->patch_size > 256u || ctx->patch_stride == 0u ||
        ctx->freq_patches == 0u || ctx->freq_patches > 4096u ||
        ctx->max_time_patches == 0u || ctx->max_time_patches > 4096u ||
        ctx->n_mels / ctx->patch_size != ctx->freq_patches ||
        ctx->n_classes == 0u || ctx->n_classes > 8192u ||
        ctx->speech_class_id >= ctx->n_classes ||
        !isfinite(ctx->ln_eps) || ctx->ln_eps <= 0.0f ||
        !isfinite(ctx->out_ln_eps) || ctx->out_ln_eps <= 0.0f ||
        !isfinite(ctx->log_clamp_min) || ctx->log_clamp_min <= 0.0f ||
        !isfinite(ctx->speech_vad_threshold) ||
        !isfinite(ctx->event_threshold) ||
        !isfinite(ctx->alert_threshold)) {
        ced_set_err(err_buf, err_cap, "q4_av_ced_open: inconsistent geometry parameters");
        q4_av_ced_close(ctx);
        return Q4_AUD_ERR_FORMAT;
    }
    ctx->head_dim = ctx->embed_dim / ctx->num_heads;

    const size_t n_freqs = (size_t)(ctx->n_fft / 2u + 1u);
    uint32_t patch_k = 0u, qkv_rows = 0u;
    if (!ced_mul_u32_ok(ctx->patch_size, ctx->patch_size, &patch_k) ||
        !ced_mul_u32_ok(ctx->embed_dim, 3u, &qkv_rows)) {
        ced_set_err(err_buf, err_cap, "q4_av_ced_open: geometry multiplication overflow");
        q4_av_ced_close(ctx);
        return Q4_AUD_ERR_FORMAT;
    }
    if (!ced_load_f32(f, "mel.fb", (size_t)ctx->n_mels * n_freqs, &ctx->mel_fb) ||
        !ced_load_f32(f, "mel.window", (size_t)ctx->win_size, &ctx->mel_win) ||
        !ced_load_f32(f, "init_bn.scale", (size_t)ctx->n_mels, &ctx->init_bn_scale) ||
        !ced_load_f32(f, "init_bn.bias", (size_t)ctx->n_mels, &ctx->init_bn_bias) ||
        !ced_find_mat(f, "patch.weight", ctx->embed_dim, patch_k, &ctx->patch_w) ||
        !ced_load_f32(f, "patch.bias", (size_t)ctx->embed_dim, &ctx->patch_bias) ||
        !ced_load_f32(f, "freq_pos_embed", (size_t)ctx->freq_patches * ctx->embed_dim, &ctx->freq_pe) ||
        !ced_load_f32(f, "time_pos_embed", (size_t)ctx->max_time_patches * ctx->embed_dim, &ctx->time_pe) ||
        !ced_load_f32(f, "norm.w", (size_t)ctx->embed_dim, &ctx->norm_w) ||
        !ced_load_f32(f, "norm.b", (size_t)ctx->embed_dim, &ctx->norm_b) ||
        !ced_load_f32(f, "out.n.w", (size_t)ctx->embed_dim, &ctx->out_n_w) ||
        !ced_load_f32(f, "out.n.b", (size_t)ctx->embed_dim, &ctx->out_n_b) ||
        !ced_find_mat(f, "out.w", ctx->n_classes, ctx->embed_dim, &ctx->out_w) ||
        !ced_load_f32(f, "out.b", (size_t)ctx->n_classes, &ctx->out_b)) {
        ced_set_err(err_buf, err_cap, "q4_av_ced_open: missing required core tensors");
        q4_av_ced_close(ctx);
        return Q4_AUD_ERR_FORMAT;
    }

    ctx->blocks = (ced_blk_weights_t *)calloc((size_t)ctx->depth, sizeof(ced_blk_weights_t));
    if (!ctx->blocks) {
        ced_set_err(err_buf, err_cap, "q4_av_ced_open: OOM allocating blocks");
        q4_av_ced_close(ctx);
        return Q4_AUD_ERR_OOM;
    }
    for (uint32_t i = 0u; i < ctx->depth; i++) {
        char nm[64];
        ced_blk_weights_t *b = &ctx->blocks[i];
        snprintf(nm, sizeof(nm), "blk.%u.n1.w", i);
        bool ok = ced_load_f32(f, nm, ctx->embed_dim, &b->n1_w);
        snprintf(nm, sizeof(nm), "blk.%u.n1.b", i);
        ok = ok && ced_load_f32(f, nm, ctx->embed_dim, &b->n1_b);
        snprintf(nm, sizeof(nm), "blk.%u.qkv.w", i);
        ok = ok && ced_find_mat(f, nm, qkv_rows, ctx->embed_dim, &b->qkv_w);
        snprintf(nm, sizeof(nm), "blk.%u.qkv.b", i);
        ok = ok && ced_load_f32(f, nm, (size_t)qkv_rows, &b->qkv_b);
        snprintf(nm, sizeof(nm), "blk.%u.proj.w", i);
        ok = ok && ced_find_mat(f, nm, ctx->embed_dim, ctx->embed_dim, &b->proj_w);
        snprintf(nm, sizeof(nm), "blk.%u.proj.b", i);
        ok = ok && ced_load_f32(f, nm, ctx->embed_dim, &b->proj_b);
        snprintf(nm, sizeof(nm), "blk.%u.n2.w", i);
        ok = ok && ced_load_f32(f, nm, ctx->embed_dim, &b->n2_w);
        snprintf(nm, sizeof(nm), "blk.%u.n2.b", i);
        ok = ok && ced_load_f32(f, nm, ctx->embed_dim, &b->n2_b);
        snprintf(nm, sizeof(nm), "blk.%u.fc1.w", i);
        ok = ok && ced_find_mat(f, nm, ctx->mlp_dim, ctx->embed_dim, &b->fc1_w);
        snprintf(nm, sizeof(nm), "blk.%u.fc1.b", i);
        ok = ok && ced_load_f32(f, nm, ctx->mlp_dim, &b->fc1_b);
        snprintf(nm, sizeof(nm), "blk.%u.fc2.w", i);
        ok = ok && ced_find_mat(f, nm, ctx->embed_dim, ctx->mlp_dim, &b->fc2_w);
        snprintf(nm, sizeof(nm), "blk.%u.fc2.b", i);
        ok = ok && ced_load_f32(f, nm, ctx->embed_dim, &b->fc2_b);
        if (!ok) {
            ced_set_err(err_buf, err_cap, "q4_av_ced_open: missing ViT block tensor");
            q4_av_ced_close(ctx);
            return Q4_AUD_ERR_FORMAT;
        }
    }

    if (!ced_parse_vocab_labels(f, ctx->n_classes, &ctx->labels)) {
        ced_set_err(err_buf, err_cap, "q4_av_ced_open: OOM parsing labels");
        q4_av_ced_close(ctx);
        return Q4_AUD_ERR_OOM;
    }
    ctx->allow_mask = (uint8_t *)calloc((size_t)ctx->n_classes, 1u);
    ctx->alert_mask = (uint8_t *)calloc((size_t)ctx->n_classes, 1u);
    if (!ctx->allow_mask || !ctx->alert_mask) {
        ced_set_err(err_buf, err_cap, "q4_av_ced_open: OOM allocating masks");
        q4_av_ced_close(ctx);
        return Q4_AUD_ERR_OOM;
    }
    ced_parse_id_array(mj, "allowlist_ids", ctx->allow_mask, ctx->n_classes);
    ced_parse_id_array(mj, "alert_ids", ctx->alert_mask, ctx->n_classes);

    ctx->mel_k_lo = (uint32_t *)calloc((size_t)ctx->n_mels, sizeof(uint32_t));
    ctx->mel_k_hi = (uint32_t *)calloc((size_t)ctx->n_mels, sizeof(uint32_t));
    if (!ctx->mel_k_lo || !ctx->mel_k_hi) {
        ced_set_err(err_buf, err_cap, "q4_av_ced_open: OOM allocating Mel sparse bounds");
        q4_av_ced_close(ctx);
        return Q4_AUD_ERR_OOM;
    }
    for (uint32_t m = 0u; m < ctx->n_mels; m++) {
        const float *row = ctx->mel_fb + (size_t)m * n_freqs;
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

uint32_t q4_av_ced_num_classes(const q4_av_ced_ctx_t *ctx) {
    return ctx ? ctx->n_classes : 0u;
}

uint32_t q4_av_ced_speech_class_id(const q4_av_ced_ctx_t *ctx) {
    return ctx ? ctx->speech_class_id : 0u;
}

float q4_av_ced_speech_vad_threshold(const q4_av_ced_ctx_t *ctx) {
    return ctx ? ctx->speech_vad_threshold : 0.25f;
}

const char *q4_av_ced_label(const q4_av_ced_ctx_t *ctx, uint32_t class_id) {
    if (!ctx || !ctx->labels || class_id >= ctx->n_classes) return "";
    return ctx->labels[class_id] ? ctx->labels[class_id] : "";
}

bool q4_av_ced_is_allowlisted(const q4_av_ced_ctx_t *ctx, uint32_t class_id) {
    if (!ctx || !ctx->allow_mask || class_id >= ctx->n_classes) return false;
    return ctx->allow_mask[class_id] != 0u;
}

bool q4_av_ced_is_alert(const q4_av_ced_ctx_t *ctx, uint32_t class_id) {
    if (!ctx || !ctx->alert_mask || class_id >= ctx->n_classes) return false;
    return ctx->alert_mask[class_id] != 0u;
}

static size_t reflect_idx(int64_t idx, size_t n) {
    if (n <= 1u) return 0u;
    if (n > (size_t)(INT64_MAX / 2)) {
        if (idx < 0) return 0u;
        return ((size_t)idx < n) ? (size_t)idx : (n - 1u);
    }
    const int64_t m = (int64_t)n - 1;
    const int64_t period = 2 * m;
    int64_t r = idx % period;
    if (r < 0) r += period;
    if (r > m) r = period - r;
    return (size_t)r;
}

#if defined(__aarch64__)
static inline float32x4_t ced_exp_neg_f32x4(float32x4_t y) {
    const float32x4_t t  = vmulq_f32(y, vdupq_n_f32(1.4426950408889634f));
    const float32x4_t n  = vrndnq_f32(t);
    const float32x4_t f  = vsubq_f32(t, n);
    float32x4_t p = vdupq_n_f32(1.535336188319500e-3f);
    p = vfmaq_f32(vdupq_n_f32(9.678840891439972e-3f), p, f);
    p = vfmaq_f32(vdupq_n_f32(5.550410866482158e-2f), p, f);
    p = vfmaq_f32(vdupq_n_f32(2.402265069591007e-1f), p, f);
    p = vfmaq_f32(vdupq_n_f32(6.931471805599453e-1f), p, f);
    p = vfmaq_f32(vdupq_n_f32(1.0f),                  p, f);
    const int32x4_t ni = vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127));
    return vmulq_f32(p, vreinterpretq_f32_s32(vshlq_n_s32(ni, 23)));
}
#endif

static void gelu_exact_inplace(float *x, size_t n) {
    const float inv_sqrt2 = 0.70710678118654752440f;
    size_t i = 0u;
#if defined(__aarch64__)
    const float32x4_t v_isq2  = vdupq_n_f32(inv_sqrt2);
    const float32x4_t v_half  = vdupq_n_f32(0.5f);
    const float32x4_t v_one   = vdupq_n_f32(1.0f);
    const float32x4_t v_zero  = vdupq_n_f32(0.0f);
    const float32x4_t v_six   = vdupq_n_f32(6.0f);
    const float32x4_t v_p     = vdupq_n_f32(0.3275911f);
    const float32x4_t v_a1    = vdupq_n_f32(0.254829592f);
    const float32x4_t v_a2    = vdupq_n_f32(-0.284496736f);
    const float32x4_t v_a3    = vdupq_n_f32(1.421413741f);
    const float32x4_t v_a4    = vdupq_n_f32(-1.453152027f);
    const float32x4_t v_a5    = vdupq_n_f32(1.061405429f);
    const uint32x4_t  v_smask = vdupq_n_u32(0x80000000u);
    for (; i + 4u <= n; i += 4u) {
        const float32x4_t vx = vld1q_f32(x + i);
        const float32x4_t vz = vmulq_f32(vx, v_isq2);
        const float32x4_t az = vminq_f32(vabsq_f32(vz), v_six);
        const float32x4_t t  = vdivq_f32(v_one, vfmaq_f32(v_one, v_p, az));
        float32x4_t poly = vfmaq_f32(v_a4, v_a5, t);
        poly = vfmaq_f32(v_a3, poly, t);
        poly = vfmaq_f32(v_a2, poly, t);
        poly = vfmaq_f32(v_a1, poly, t);
        poly = vmulq_f32(poly, t);
        const float32x4_t e       = ced_exp_neg_f32x4(vnegq_f32(vmulq_f32(az, az)));
        const float32x4_t erf_abs = vmaxq_f32(v_zero, vsubq_f32(v_one, vmulq_f32(poly, e)));
        const uint32x4_t  sign    = vandq_u32(vreinterpretq_u32_f32(vz), v_smask);
        const float32x4_t erf_z   = vreinterpretq_f32_u32(vorrq_u32(sign, vreinterpretq_u32_f32(erf_abs)));
        vst1q_f32(x + i, vmulq_f32(vmulq_f32(v_half, vx), vaddq_f32(v_one, erf_z)));
    }
#endif
    for (; i < n; i++) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + erff(v * inv_sqrt2));
    }
}

static inline float ced_dot_f32(const float *a, const float *b, uint32_t n) {
    uint32_t d = 0u;
    float sum = 0.0f;
#if defined(__aarch64__)
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    for (; d + 8u <= n; d += 8u) {
        a0 = vfmaq_f32(a0, vld1q_f32(a + d),      vld1q_f32(b + d));
        a1 = vfmaq_f32(a1, vld1q_f32(a + d + 4u), vld1q_f32(b + d + 4u));
    }
    a0 = vaddq_f32(a0, a1);
    for (; d + 4u <= n; d += 4u) {
        a0 = vfmaq_f32(a0, vld1q_f32(a + d), vld1q_f32(b + d));
    }
    sum = vaddvq_f32(a0);
#endif
    for (; d < n; d++) sum += a[d] * b[d];
    return sum;
}

static inline void ced_axpy_f32(float *dst, const float *src, float w, uint32_t n) {
    uint32_t d = 0u;
#if defined(__aarch64__)
    const float32x4_t vw = vdupq_n_f32(w);
    for (; d + 8u <= n; d += 8u) {
        vst1q_f32(dst + d,      vfmaq_f32(vld1q_f32(dst + d),      vw, vld1q_f32(src + d)));
        vst1q_f32(dst + d + 4u, vfmaq_f32(vld1q_f32(dst + d + 4u), vw, vld1q_f32(src + d + 4u)));
    }
    for (; d + 4u <= n; d += 4u) {
        vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), vw, vld1q_f32(src + d)));
    }
#endif
    for (; d < n; d++) dst[d] += w * src[d];
}

static inline void ced_add_inplace_f32(float *dst, const float *src, size_t n) {
    size_t i = 0u;
#if defined(__aarch64__)
    for (; i + 16u <= n; i += 16u) {
        vst1q_f32(dst + i +  0u, vaddq_f32(vld1q_f32(dst + i +  0u), vld1q_f32(src + i +  0u)));
        vst1q_f32(dst + i +  4u, vaddq_f32(vld1q_f32(dst + i +  4u), vld1q_f32(src + i +  4u)));
        vst1q_f32(dst + i +  8u, vaddq_f32(vld1q_f32(dst + i +  8u), vld1q_f32(src + i +  8u)));
        vst1q_f32(dst + i + 12u, vaddq_f32(vld1q_f32(dst + i + 12u), vld1q_f32(src + i + 12u)));
    }
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    }
#endif
    for (; i < n; i++) dst[i] += src[i];
}

typedef struct ced_mhsa_par_s {
    const float *qkv_buf;
    float       *attn_out;
    float       *scores_base;
    size_t       qkv_elems;
    size_t       qkv_stride;
    uint32_t     n_tok;
    uint32_t     D;
    uint32_t     H;
    uint32_t     HD;
    float        inv_sqrt_hd;
} ced_mhsa_par_t;

static void ced_mhsa_head_worker(void *arg, int tid, int nt) {
    const ced_mhsa_par_t *p = (const ced_mhsa_par_t *)arg;
    for (uint32_t hd = (uint32_t)tid; hd < p->H; hd += (uint32_t)nt) {
        const size_t h_off = (size_t)hd * (size_t)p->HD;
        if (h_off + (size_t)p->HD > (size_t)p->D) continue;
        float *sc = p->scores_base + (size_t)hd * (size_t)p->n_tok;
        for (uint32_t qi = 0u; qi < p->n_tok; qi++) {
            const size_t q_base = (size_t)qi * p->qkv_stride + h_off;
            if (q_base + (size_t)p->HD > p->qkv_elems) break;
            const float *q = p->qkv_buf + q_base;
            for (uint32_t ki = 0u; ki < p->n_tok; ki++) {
                const size_t k_base = (size_t)ki * p->qkv_stride + (size_t)p->D + h_off;
                if (k_base + (size_t)p->HD > p->qkv_elems) {
                    sc[ki] = 0.0f;
                    continue;
                }
                sc[ki] = ced_dot_f32(q, p->qkv_buf + k_base, p->HD) * p->inv_sqrt_hd;
            }
            q4_aud_softmax_inplace(sc, p->n_tok);
            float *o = p->attn_out + (size_t)qi * (size_t)p->D + h_off;
            memset(o, 0, (size_t)p->HD * sizeof(float));
            for (uint32_t ki = 0u; ki < p->n_tok; ki++) {
                const size_t v_base = (size_t)ki * p->qkv_stride + 2u * (size_t)p->D + h_off;
                if (v_base + (size_t)p->HD > p->qkv_elems) continue;
                ced_axpy_f32(o, p->qkv_buf + v_base, sc[ki], p->HD);
            }
        }
    }
}

int q4_av_ced_infer_window(const q4_av_ced_ctx_t *ctx,
                           const float *pcm_16k,
                           size_t n_samples,
                           float *out_logits_opt,
                           float *out_probs_opt) {
    if (!ctx || !pcm_16k || n_samples == 0u || (!out_logits_opt && !out_probs_opt)) {
        return Q4_AUD_ERR_ARG;
    }

    /* CED #25 short-clip guard: zero-pad clips < 160 ms (2,560 samples @ 16 kHz)
     * so STFT + 16-frame ViT patch embedding never distort or collapse on ultra-short audio. */
    float pad_stack[4096];
    float *pad_heap = NULL;
    const size_t min_samples = (size_t)(((uint64_t)ctx->sample_rate * 160ULL + 999ULL) / 1000ULL);
    if (min_samples > 0u && n_samples < min_samples) {
        float *pbuf = NULL;
        if (min_samples <= 4096u) {
            pbuf = pad_stack;
            memset(pbuf, 0, min_samples * sizeof(float));
        } else {
            pad_heap = (float *)calloc(min_samples, sizeof(float));
            if (!pad_heap) return Q4_AUD_ERR_OOM;
            pbuf = pad_heap;
        }
        memcpy(pbuf, pcm_16k, n_samples * sizeof(float));
        pcm_16k   = pbuf;
        n_samples = min_samples;
    }

    const uint32_t n_fft    = ctx->n_fft;
    const uint32_t hop      = ctx->hop_size;
    const uint32_t win_sz   = ctx->win_size;
    const uint32_t n_mels   = ctx->n_mels;
    const uint32_t n_freqs  = n_fft / 2u + 1u;
    const uint32_t pad      = n_fft / 2u;
    const uint64_t n_frames64 = (uint64_t)(n_samples / (size_t)hop) + 1ULL;
    if (n_frames64 == 0ULL || n_frames64 > (uint64_t)CED_MAX_FRAMES) {
        free(pad_heap);
        return Q4_AUD_ERR_ARG;
    }
    const uint32_t n_frames = (uint32_t)n_frames64;
    const uint32_t ps       = ctx->patch_size;
    const uint32_t pst      = ctx->patch_stride;
    const uint32_t mel_t    = (n_frames < ps) ? ps : n_frames;

    size_t mel_elems = 0u, mel_bytes = 0u;
    if (!ced_mul_size_ok((size_t)n_mels, (size_t)mel_t, &mel_elems) ||
        !ced_mul_size_ok(mel_elems, sizeof(float), &mel_bytes)) {
        free(pad_heap);
        return Q4_AUD_ERR_OOM;
    }

    uint32_t t_patches = (mel_t >= ps) ? ((mel_t - ps) / pst + 1u) : 1u;
    if (t_patches > ctx->max_time_patches) t_patches = ctx->max_time_patches;
    const uint32_t f_patches = ctx->freq_patches;
    uint32_t n_tok = 0u, patch_k = 0u;
    const uint32_t D         = ctx->embed_dim;
    const uint32_t M_mlp     = ctx->mlp_dim;
    const uint32_t H         = ctx->num_heads;
    if (!ced_mul_u32_ok(f_patches, t_patches, &n_tok) ||
        !ced_mul_u32_ok(ps, ps, &patch_k) ||
        H == 0u || D == 0u || D > 4096u || (D % H) != 0u || n_tok == 0u || n_tok > 4096u) {
        free(pad_heap);
        return Q4_AUD_ERR_FORMAT;
    }
    const uint32_t HD        = D / H;
    const size_t qkv_stride  = 3u * (size_t)D;
    const size_t sc_elems    = (size_t)H * (size_t)n_tok;
    size_t x_patch_e = 0u, x_patch_b = 0u, tok_e = 0u, tok_b = 0u;
    size_t qkv_elems = 0u, qkv_b = 0u, mlp_e = 0u, mlp_b = 0u;
    if (!ced_mul_size_ok((size_t)n_tok, (size_t)patch_k, &x_patch_e) ||
        !ced_mul_size_ok(x_patch_e, sizeof(float), &x_patch_b) ||
        !ced_mul_size_ok((size_t)n_tok, (size_t)D, &tok_e) ||
        !ced_mul_size_ok(tok_e, sizeof(float), &tok_b) ||
        !ced_mul_size_ok((size_t)n_tok, qkv_stride, &qkv_elems) ||
        !ced_mul_size_ok(qkv_elems, sizeof(float), &qkv_b) ||
        !ced_mul_size_ok((size_t)n_tok, (size_t)M_mlp, &mlp_e) ||
        !ced_mul_size_ok(mlp_e, sizeof(float), &mlp_b)) {
        free(pad_heap);
        return Q4_AUD_ERR_OOM;
    }

    /* Borrow per-context reusable scratch arena + cached FFT plan via trylock (TSan-clean
     * with zero-contention heap fallback for concurrent infer_window() calls). */
    q4_av_ced_ctx_t *mctx = (q4_av_ced_ctx_t *)(uintptr_t)ctx;
    const bool borrowed = (mctx->ws_mu_init && pthread_mutex_trylock(&mctx->ws_mu) == 0);
    q4_aud_fft_plan_t *fft_plan = NULL;
    float *mel = NULL, *re = NULL, *pwr = NULL;
    float *x_patch = NULL, *tokens = NULL, *h_buf = NULL, *qkv_buf = NULL;
    float *attn_out = NULL, *proj_out = NULL, *mlp_buf = NULL;
    float *scores = NULL, *pooled = NULL, *logits = NULL;

    if (borrowed) {
        if (!mctx->fft_plan) mctx->fft_plan = q4_aud_fft_plan_create(n_fft, false);
        if (!mctx->ws_re)     mctx->ws_re     = (float *)malloc((size_t)n_fft * sizeof(float));
        if (!mctx->ws_pwr)    mctx->ws_pwr    = (float *)malloc((size_t)n_freqs * sizeof(float));
        if (!mctx->ws_pooled) mctx->ws_pooled = (float *)malloc((size_t)D * sizeof(float));
        if (!mctx->ws_logits) mctx->ws_logits = (float *)malloc((size_t)ctx->n_classes * sizeof(float));
        const bool ok_ws = mctx->fft_plan && mctx->ws_re && mctx->ws_pwr &&
                           mctx->ws_pooled && mctx->ws_logits &&
                           ced_ensure_f32(&mctx->ws_mel, &mctx->ws_mel_cap, mel_elems) &&
                           ced_ensure_f32(&mctx->ws_x_patch, &mctx->ws_x_patch_cap, x_patch_e) &&
                           ced_ensure_f32(&mctx->ws_tokens, &mctx->ws_tokens_cap, tok_e) &&
                           ced_ensure_f32(&mctx->ws_h_buf, &mctx->ws_h_cap, tok_e) &&
                           ced_ensure_f32(&mctx->ws_attn_out, &mctx->ws_attn_cap, tok_e) &&
                           ced_ensure_f32(&mctx->ws_proj_out, &mctx->ws_proj_cap, tok_e) &&
                           ced_ensure_f32(&mctx->ws_qkv, &mctx->ws_qkv_cap, qkv_elems) &&
                           ced_ensure_f32(&mctx->ws_mlp, &mctx->ws_mlp_cap, mlp_e) &&
                           ced_ensure_f32(&mctx->ws_scores, &mctx->ws_scores_cap, sc_elems);
        if (!ok_ws) {
            pthread_mutex_unlock(&mctx->ws_mu);
            free(pad_heap);
            return Q4_AUD_ERR_OOM;
        }
        fft_plan = mctx->fft_plan;
        re       = mctx->ws_re;
        pwr      = mctx->ws_pwr;
        mel      = mctx->ws_mel;
        x_patch  = mctx->ws_x_patch;
        tokens   = mctx->ws_tokens;
        h_buf    = mctx->ws_h_buf;
        qkv_buf  = mctx->ws_qkv;
        attn_out = mctx->ws_attn_out;
        proj_out = mctx->ws_proj_out;
        mlp_buf  = mctx->ws_mlp;
        scores   = mctx->ws_scores;
        pooled   = mctx->ws_pooled;
        logits   = mctx->ws_logits;
        memset(mel, 0, mel_bytes);
    } else {
        mel      = (float *)calloc(mel_elems, sizeof(float));
        re       = (float *)malloc((size_t)n_fft * sizeof(float));
        pwr      = (float *)malloc((size_t)n_freqs * sizeof(float));
        fft_plan = q4_aud_fft_plan_create(n_fft, false);
        x_patch  = (float *)malloc(x_patch_b);
        tokens   = (float *)malloc(tok_b);
        h_buf    = (float *)malloc(tok_b);
        qkv_buf  = (float *)malloc(qkv_b);
        attn_out = (float *)malloc(tok_b);
        proj_out = (float *)malloc(tok_b);
        mlp_buf  = (float *)malloc(mlp_b);
        scores   = (float *)malloc(sc_elems * sizeof(float));
        pooled   = (float *)malloc((size_t)D * sizeof(float));
        logits   = (float *)malloc((size_t)ctx->n_classes * sizeof(float));
        if (!mel || !re || !pwr || !fft_plan || !x_patch || !tokens || !h_buf ||
            !qkv_buf || !attn_out || !proj_out || !mlp_buf || !scores || !pooled || !logits) {
            q4_aud_fft_plan_destroy(fft_plan);
            free(mel); free(re); free(pwr); free(x_patch); free(tokens); free(h_buf);
            free(qkv_buf); free(attn_out); free(proj_out); free(mlp_buf);
            free(scores); free(pooled); free(logits);
            free(pad_heap);
            return Q4_AUD_ERR_OOM;
        }
    }

    const uint32_t win_off = (n_fft - win_sz) / 2u;
    const float clamp_min  = ctx->log_clamp_min;
    const float c_10_ln10  = 10.0f / 2.30258509299404568402f;

    for (uint32_t t = 0u; t < n_frames; t++) {
        memset(re, 0, (size_t)n_fft * sizeof(float));
        const int64_t frame_start = (int64_t)t * (int64_t)hop - (int64_t)pad;
        for (uint32_t k = 0u; k < win_sz; k++) {
            const size_t si = reflect_idx(frame_start + (int64_t)(win_off + k), n_samples);
            float v = pcm_16k[si];
            if (!isfinite(v)) v = 0.0f;
            re[win_off + k] = v * ctx->mel_win[k];
        }
        int frc = q4_aud_fft_plan_r2c_power(fft_plan, re, pwr);
        if (frc != Q4_AUD_OK) {
            if (borrowed) {
                pthread_mutex_unlock(&mctx->ws_mu);
            } else {
                q4_aud_fft_plan_destroy(fft_plan);
                free(mel); free(re); free(pwr); free(x_patch); free(tokens); free(h_buf);
                free(qkv_buf); free(attn_out); free(proj_out); free(mlp_buf);
                free(scores); free(pooled); free(logits);
            }
            free(pad_heap);
            return frc;
        }
        for (uint32_t m = 0u; m < n_mels; m++) {
            const float   *fb_row = ctx->mel_fb + (size_t)m * (size_t)n_freqs;
            const uint32_t klo    = ctx->mel_k_lo[m];
            const uint32_t khi    = ctx->mel_k_hi[m];
            float acc = 0.0f;
            for (uint32_t k = klo; k < khi; k++) acc += fb_row[k] * pwr[k];
            if (acc < clamp_min) acc = clamp_min;
            const float db = logf(acc) * c_10_ln10;
            mel[(size_t)m * (size_t)mel_t + (size_t)t] = db * ctx->init_bn_scale[m] + ctx->init_bn_bias[m];
        }
    }

    /* Extract non-overlapping 16x16 patches: token index = fp * t_patches + tp */
    for (uint32_t fp = 0u; fp < f_patches; fp++) {
        for (uint32_t tp = 0u; tp < t_patches; tp++) {
            float *dst = x_patch + ((size_t)fp * (size_t)t_patches + (size_t)tp) * (size_t)patch_k;
            for (uint32_t r = 0u; r < ps; r++) {
                const float *src_row = mel + ((size_t)(fp * ps + r)) * (size_t)mel_t + (size_t)(tp * pst);
                memcpy(dst + (size_t)r * (size_t)ps, src_row, (size_t)ps * sizeof(float));
            }
        }
    }

    /* Patch projection GEMM + separable freq & time positional embeddings */
    q4_aud_gemm(q4_aud_tensor_data(ctx->file, ctx->patch_w),
                ctx->patch_w->qtype, n_tok, D, patch_k,
                ctx->patch_bias, x_patch, tokens, ctx->n_threads);

    for (uint32_t fp = 0u; fp < f_patches; fp++) {
        const float *fpe = ctx->freq_pe + (size_t)fp * (size_t)D;
        for (uint32_t tp = 0u; tp < t_patches; tp++) {
            const float *tpe = ctx->time_pe + (size_t)tp * (size_t)D;
            float *tok = tokens + ((size_t)fp * (size_t)t_patches + (size_t)tp) * (size_t)D;
            for (uint32_t d = 0u; d < D; d++) tok[d] += fpe[d] + tpe[d];
        }
    }

    /* 12-layer ViT encoder */
    const float inv_sqrt_hd = 1.0f / sqrtf((float)HD);
    for (uint32_t li = 0u; li < ctx->depth; li++) {
        const ced_blk_weights_t *b = &ctx->blocks[li];
        q4_aud_layernorm(tokens, b->n1_w, b->n1_b, h_buf, n_tok, D, ctx->ln_eps);
        q4_aud_gemm(q4_aud_tensor_data(ctx->file, b->qkv_w),
                    b->qkv_w->qtype, n_tok, 3u * D, D,
                    b->qkv_b, h_buf, qkv_buf, ctx->n_threads);

        /* Parallel multi-head scaled dot-product self-attention with NEON dot/AXPY */
        ced_mhsa_par_t mp = {
            qkv_buf, attn_out, scores, qkv_elems, qkv_stride, n_tok, D, H, HD, inv_sqrt_hd
        };
        int nt_h = (ctx->n_threads > 1) ? ctx->n_threads : 1;
        if ((uint32_t)nt_h > H) nt_h = (int)H;
        if (nt_h > 1 && n_tok >= 16u) {
            q4_aud_parallel_for(ced_mhsa_head_worker, &mp, nt_h);
        } else {
            ced_mhsa_head_worker(&mp, 0, 1);
        }

        q4_aud_gemm(q4_aud_tensor_data(ctx->file, b->proj_w),
                    b->proj_w->qtype, n_tok, D, D,
                    b->proj_b, attn_out, proj_out, ctx->n_threads);
        ced_add_inplace_f32(tokens, proj_out, (size_t)n_tok * (size_t)D);

        q4_aud_layernorm(tokens, b->n2_w, b->n2_b, h_buf, n_tok, D, ctx->ln_eps);
        q4_aud_gemm(q4_aud_tensor_data(ctx->file, b->fc1_w),
                    b->fc1_w->qtype, n_tok, M_mlp, D,
                    b->fc1_b, h_buf, mlp_buf, ctx->n_threads);
        gelu_exact_inplace(mlp_buf, (size_t)n_tok * (size_t)M_mlp);
        q4_aud_gemm(q4_aud_tensor_data(ctx->file, b->fc2_w),
                    b->fc2_w->qtype, n_tok, D, M_mlp,
                    b->fc2_b, mlp_buf, proj_out, ctx->n_threads);
        ced_add_inplace_f32(tokens, proj_out, (size_t)n_tok * (size_t)D);
    }

    q4_aud_layernorm(tokens, ctx->norm_w, ctx->norm_b, tokens, n_tok, D, ctx->ln_eps);
    memset(pooled, 0, (size_t)D * sizeof(float));
    const float inv_ntok = 1.0f / (float)n_tok;
    for (uint32_t t = 0u; t < n_tok; t++) {
        const float *row = tokens + (size_t)t * (size_t)D;
        for (uint32_t d = 0u; d < D; d++) pooled[d] += row[d];
    }
    for (uint32_t d = 0u; d < D; d++) pooled[d] *= inv_ntok;

    q4_aud_layernorm(pooled, ctx->out_n_w, ctx->out_n_b, pooled, 1u, D, ctx->out_ln_eps);
    q4_aud_gemv(q4_aud_tensor_data(ctx->file, ctx->out_w),
                ctx->out_w->qtype, ctx->n_classes, D,
                ctx->out_b, pooled, logits, ctx->n_threads);

    if (out_logits_opt) memcpy(out_logits_opt, logits, (size_t)ctx->n_classes * sizeof(float));
    if (out_probs_opt) {
        for (uint32_t c = 0u; c < ctx->n_classes; c++) {
            float z = logits[c];
            if (z < -60.0f) z = -60.0f;
            if (z > 60.0f)  z = 60.0f;
            out_probs_opt[c] = 1.0f / (1.0f + expf(-z));
        }
    }

    if (borrowed) {
        pthread_mutex_unlock(&mctx->ws_mu);
    } else {
        q4_aud_fft_plan_destroy(fft_plan);
        free(mel); free(re); free(pwr); free(x_patch); free(tokens); free(h_buf);
        free(qkv_buf); free(attn_out); free(proj_out); free(mlp_buf);
        free(scores); free(pooled); free(logits);
    }
    free(pad_heap);
    return Q4_AUD_OK;
}

void q4_av_ced_scan_result_free(q4_av_ced_scan_result_t *res) {
    if (!res) return;
    free(res->windows);
    free(res->events);
    memset(res, 0, sizeof(*res));
}

int q4_av_ced_scan_audio(const q4_av_ced_ctx_t *ctx,
                         const float *pcm_16k,
                         size_t n_samples,
                         uint32_t window_ms,
                         uint32_t hop_ms,
                         q4_av_ced_scan_result_t *out_res) {
    if (!ctx || !pcm_16k || n_samples == 0u || !out_res) return Q4_AUD_ERR_ARG;
    memset(out_res, 0, sizeof(*out_res));

    if (window_ms == 0u) window_ms = 3000u;
    if (hop_ms == 0u)    hop_ms    = 1500u;
    const uint64_t win_samp64 = ((uint64_t)window_ms * (uint64_t)ctx->sample_rate) / 1000ULL;
    const uint64_t hop_samp64 = ((uint64_t)hop_ms * (uint64_t)ctx->sample_rate) / 1000ULL;
    if (win_samp64 == 0ULL || hop_samp64 == 0ULL ||
        win_samp64 > (uint64_t)SIZE_MAX || hop_samp64 > (uint64_t)SIZE_MAX) {
        return Q4_AUD_ERR_ARG;
    }
    const size_t win_samp = (size_t)win_samp64;
    const size_t hop_samp = (size_t)hop_samp64;
    const size_t min_tail_samp = (size_t)(((uint64_t)ctx->sample_rate * 2ULL) / 5ULL);

    uint64_t n_win64 = 1ULL;
    if (n_samples > win_samp) {
        const uint64_t rem = (uint64_t)(n_samples - win_samp);
        n_win64 = ((rem - 1ULL) / (uint64_t)hop_samp) + 2ULL;
    }
    if (n_win64 > (uint64_t)CED_MAX_WINDOWS) return Q4_AUD_ERR_ARG;
    uint32_t n_win = (uint32_t)n_win64;

    q4_av_ced_window_t *wins = (q4_av_ced_window_t *)calloc((size_t)n_win, sizeof(*wins));
    float *probs = (float *)malloc((size_t)ctx->n_classes * sizeof(float));
    if (!wins || !probs) {
        free(wins); free(probs);
        return Q4_AUD_ERR_OOM;
    }

    q4_av_event_span_t *events = NULL;
    uint32_t n_events = 0u;
    uint32_t cap_events = 0u;

    for (uint32_t wi = 0u; wi < n_win; wi++) {
        size_t s0 = (size_t)wi * hop_samp;
        if (s0 >= n_samples) {
            n_win = wi;
            break;
        }
        size_t s1 = (n_samples - s0 > win_samp) ? (s0 + win_samp) : n_samples;
        /* Avoid trailing micro-fragments shorter than 0.4 s if we already scanned earlier */
        if (wi > 0u && (s1 - s0) < min_tail_samp) {
            n_win = wi;
            break;
        }
        int rc = q4_av_ced_infer_window(ctx, pcm_16k + s0, s1 - s0, NULL, probs);
        if (rc != Q4_AUD_OK) {
            free(wins); free(probs); free(events);
            return rc;
        }
        const uint64_t t0_ms64 = ((uint64_t)s0 * 1000ULL) / (uint64_t)ctx->sample_rate;
        const uint64_t t1_ms64 = ((uint64_t)s1 * 1000ULL) / (uint64_t)ctx->sample_rate;
        const uint32_t t0_ms = (t0_ms64 > UINT32_MAX) ? UINT32_MAX : (uint32_t)t0_ms64;
        const uint32_t t1_ms = (t1_ms64 > UINT32_MAX) ? UINT32_MAX : (uint32_t)t1_ms64;
        const float sp_prob  = probs[ctx->speech_class_id];

        uint32_t best_id = UINT32_MAX;
        float best_sc = 0.0f;
        for (uint32_t c = 0u; c < ctx->n_classes; c++) {
            if (!ctx->allow_mask[c]) continue;
            const bool is_al = (ctx->alert_mask[c] != 0u);
            const float thr = (is_al && sp_prob >= ctx->speech_vad_threshold)
                                  ? ctx->alert_threshold
                                  : ctx->event_threshold;
            if (probs[c] >= thr) {
                if (probs[c] > best_sc) {
                    best_sc = probs[c];
                    best_id = c;
                }
                /* Merge contiguous/overlapping windows of the same event class */
                bool merged = false;
                for (uint32_t ei = n_events; ei > 0u; ei--) {
                    q4_av_event_span_t *ev = &events[ei - 1u];
                    if (ev->class_id == c &&
                        (t0_ms <= ev->end_ms || (t0_ms - ev->end_ms) <= hop_ms)) {
                        if (t1_ms > ev->end_ms) ev->end_ms = t1_ms;
                        if (probs[c] > ev->score) ev->score = probs[c];
                        merged = true;
                        break;
                    }
                }
                if (!merged) {
                    if (n_events == cap_events) {
                        uint32_t nc = 0u;
                        size_t ev_bytes = 0u;
                        if (cap_events == 0u) {
                            nc = 16u;
                        } else if (!ced_mul_u32_ok(cap_events, 2u, &nc)) {
                            free(wins); free(probs); free(events);
                            return Q4_AUD_ERR_OOM;
                        }
                        if (!ced_mul_size_ok((size_t)nc, sizeof(*events), &ev_bytes)) {
                            free(wins); free(probs); free(events);
                            return Q4_AUD_ERR_OOM;
                        }
                        q4_av_event_span_t *tmp = (q4_av_event_span_t *)realloc(events, ev_bytes);
                        if (!tmp) {
                            free(wins); free(probs); free(events);
                            return Q4_AUD_ERR_OOM;
                        }
                        events = tmp;
                        cap_events = nc;
                    }
                    q4_av_event_span_t *ev = &events[n_events++];
                    memset(ev, 0, sizeof(*ev));
                    ev->start_ms = t0_ms;
                    ev->end_ms   = t1_ms;
                    ev->class_id = c;
                    ev->score    = probs[c];
                    ev->is_alert = is_al;
                    snprintf(ev->label, sizeof(ev->label), "%s", q4_av_ced_label(ctx, c));
                }
            }
        }
        wins[wi].start_ms        = t0_ms;
        wins[wi].end_ms          = t1_ms;
        wins[wi].speech_prob     = sp_prob;
        wins[wi].top_event_id    = best_id;
        wins[wi].top_event_score = best_sc;
    }

    free(probs);
    out_res->windows   = wins;
    out_res->n_windows = n_win;
    out_res->events    = events;
    out_res->n_events  = n_events;
    return Q4_AUD_OK;
}

float q4_av_ced_speech_prob_in_span(const q4_av_ced_scan_result_t *scan,
                                    uint32_t start_ms,
                                    uint32_t end_ms) {
    if (!scan || !scan->windows || scan->n_windows == 0u || end_ms <= start_ms) return 0.0f;
    double wsum = 0.0;
    double psum = 0.0;
    for (uint32_t i = 0u; i < scan->n_windows; i++) {
        const uint32_t lo = (start_ms > scan->windows[i].start_ms) ? start_ms : scan->windows[i].start_ms;
        const uint32_t hi = (end_ms < scan->windows[i].end_ms) ? end_ms : scan->windows[i].end_ms;
        if (hi > lo) {
            const double ov = (double)(hi - lo);
            wsum += ov;
            psum += ov * (double)scan->windows[i].speech_prob;
        }
    }
    if (wsum <= 0.0) {
        const uint32_t mid = start_ms + (end_ms - start_ms) / 2u;
        uint32_t best_i = 0u;
        uint32_t best_d = UINT32_MAX;
        for (uint32_t i = 0u; i < scan->n_windows; i++) {
            const uint32_t wm = scan->windows[i].start_ms + (scan->windows[i].end_ms - scan->windows[i].start_ms) / 2u;
            const uint32_t d = (mid >= wm) ? (mid - wm) : (wm - mid);
            if (d < best_d) { best_d = d; best_i = i; }
        }
        return scan->windows[best_i].speech_prob;
    }
    return (float)(psum / wsum);
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
