/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_asr_tinyasr.c — Clean-Room Pure ISO C11 TelegramMessenger/TinyASR
 *                    (Zipformer2-TDT, 12 Arabic Dialects, Apache-2.0)
 *                    Q4AU v1 (model_kind = 11) Inference Runtime
 *
 * Exact architecture matching TelegramMessenger/TinyASR (dkaraush/tinyasr):
 *   1. 16 kHz mono -> digital silence guard -> <=30 s span-pipeline chunking
 *      -> 80-bin Kaldi Povey log-Mel fbank (snip_edges=false, dither=0,
 *      preemph=0.97, 20..7600 Hz, n_fft=512, win=400, hop=160, mel_floor=FLT_EPSILON)
 *   2. Front-end Conv2dSubsampling (conv.0/4/7 + SwooshR) + ConvNeXt (7x7 DW +
 *      PW1/SwooshL/PW2 + residual) + out + BiasNorm + 12-dialect lang_embed
 *   3. 6-stack Zipformer2 Encoder (downsampling [1,2,4,8,4,2], dims
 *      [192,256,384,512,384,256], CompactRelPositionalEncoding, shared
 *      self_attn_weights, nonlin_attention, self_attn1/2, causal+chunkwise
 *      edge-scaled conv_module1/2, feed_forward1/2/3, bypass_mid/bypass/BiasNorm,
 *      multi-stack channel concatenation + downsample_output -> 25 Hz x 512)
 *   4. Hybrid Stateless Conv(k=2, g=4) + LSTM(512) + lang_dec Decoder +
 *      TDT Joiner (1056 vocab + 5 durations 0..4) -> greedy TDT or
 *      Aho-Corasick context-biased TDT beam=4 (#208) + monotonic word timestamps.
 *
 * Safety & Performance Guarantees (#109/#118/#152/#164/#176/#189/#206/#208):
 *   - ZERO abort()/exit() on invalid inputs; strict overflow & shape validation.
 *   - Max single-chunk duration capped at 30 s; digital silence skipped; max
 *     symbols emitted per encoder frame capped at <= 3.
 *   - Zero per-frame heap allocations inside inner loops (preallocated scratch).
 *   - Reuses q4_audio_loader.c / q4_audio_dsp.c primitives cleanly.
 */

#define _GNU_SOURCE
#include "q4_asr_tinyasr.h"

#include <ctype.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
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

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* =========================================================================
 * 1. Constants, Safety Limits & Helpers
 * ========================================================================= */

#define TINYASR_SR                16000u
#define TINYASR_MEL_BINS          80u
#define TINYASR_WIN_LEN           400u
#define TINYASR_HOP_LEN           160u
#define TINYASR_FFT_LEN           512u
#define TINYASR_FFT_HALF          256u
#define TINYASR_PREEMPH           0.97f
#define TINYASR_LOW_FREQ          20.0
#define TINYASR_HIGH_FREQ         7600.0
#define TINYASR_FW                19u
#define TINYASR_C3                128u

#define TINYASR_MAX_STACKS        16u
#define TINYASR_MAX_LAYERS        32u
#define TINYASR_MAX_LANGS         64u
#define TINYASR_MAX_CONTEXT       16u
#define TINYASR_MAX_DS            64u
#define TINYASR_MAX_DUR           16u
#define TINYASR_MAX_VOCAB         65536u
#define TINYASR_MAX_AUDIO_SEC     (4u * 3600u)
#define TINYASR_MAX_CHUNK_SAMPLES (30u * TINYASR_SR) /* #189/#206: <= 30 s per chunk */
#define TINYASR_CHUNK_TARGET_S    24u
#define TINYASR_CHUNK_MIN_S       18u
#define TINYASR_CHUNK_MAX_S       26u
#define TINYASR_CHUNK_OVERLAP_S   2u
#define TINYASR_LEAD_PAD_SAMPLES  5120u  /* 0.32 s (LEAD_MIN = 8 * 640) */
#define TINYASR_TAIL_PAD_SAMPLES  12800u /* 0.80 s (TAIL = 12800) */
#define TINYASR_SILENCE_PEAK_THR  1e-6f  /* -120 dBFS digital silence gate */
#define TINYASR_MAX_SYM_PER_FRAME 3u     /* #189/#206: <= 3 symbols per 40 ms frame */

#define TINYASR_NO_TOKEN          UINT32_MAX

/* Aho-Corasick Hotword Graph (#208) */
#define TINYASR_AC_MAX_STATES     1024u
#define TINYASR_AC_MAX_EDGES      2048u
#define TINYASR_AC_MAX_PHRASES    64u
#define TINYASR_AC_MAX_PIECES     12u
#define TINYASR_AC_DEFAULT_BOOST  1.3f
#define TINYASR_AC_MAX_BOOST      10.0f
#define TINYASR_BEAM_WIDTH        4u

static void tinyasr_set_err(char *buf, size_t cap, const char *msg) {
    if (!buf || cap == 0u) return;
    snprintf(buf, cap, "%s", msg ? msg : "unknown error");
}

static bool tinyasr_mul_ok(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

static bool tinyasr_mul3_ok(size_t a, size_t b, size_t c, size_t *out) {
    size_t ab = 0u;
    if (!tinyasr_mul_ok(a, b, &ab)) return false;
    return tinyasr_mul_ok(ab, c, out);
}

static void *tinyasr_calloc_checked(size_t n, size_t elem_sz) {
    size_t tot = 0u;
    if (n == 0u || elem_sz == 0u) return NULL;
    if (!tinyasr_mul_ok(n, elem_sz, &tot)) return NULL;
    return calloc(1u, tot);
}

static inline float tinyasr_sigmoid(float x) {
    if (x < -60.0f) return 0.0f;
    if (x >  60.0f) return 1.0f;
    return 1.0f / (1.0f + expf(-x));
}

static inline float tinyasr_softplus(float x) {
    float ax = fabsf(x);
    float mx = (x > 0.0f) ? x : 0.0f;
    return mx + logf(1.0f + expf(-ax));
}

static inline void tinyasr_swoosh_inplace(float *x, size_t n, float shift, float c) {
    for (size_t i = 0u; i < n; i++) {
        float v = x[i];
        x[i] = tinyasr_softplus(v - shift) - 0.08f * v - c;
    }
}

static inline void tinyasr_swoosh_l(float *x, size_t n) {
    tinyasr_swoosh_inplace(x, n, 4.0f, 0.035f);
}

static inline void tinyasr_swoosh_r(float *x, size_t n) {
    tinyasr_swoosh_inplace(x, n, 1.0f, 0.3132617f);
}

static void tinyasr_softmax_inplace(float *x, uint32_t n) {
    if (!x || n == 0u) return;
    float mx = x[0];
    for (uint32_t i = 1u; i < n; i++) {
        if (x[i] > mx) mx = x[i];
    }
    double sum = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        float e = expf(x[i] - mx);
        x[i] = e;
        sum += (double)e;
    }
    if (sum > 0.0) {
        float inv = (float)(1.0 / sum);
        for (uint32_t i = 0u; i < n; i++) x[i] *= inv;
    }
}

static float tinyasr_log_sum_exp(const float *x, uint32_t n, float mx) {
    double s = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        s += (double)expf(x[i] - mx);
    }
    return mx + (float)log(s > 1e-30 ? s : 1e-30);
}

/* BiasNorm: x[r, c] *= exp(log_scale) / sqrt(mean((x[r] - bias)^2)) */
static void tinyasr_biasnorm_inplace(float *x, uint32_t rows, uint32_t dim,
                                     const float *bias, float scale) {
    if (!x || !bias || rows == 0u || dim == 0u) return;
    const float inv_d = 1.0f / (float)dim;
    for (uint32_t r = 0u; r < rows; r++) {
        float *row = x + (size_t)r * dim;
        float sum = 0.0f;
#if defined(__aarch64__)
        float32x4_t acc = vdupq_n_f32(0.0f);
        uint32_t c = 0u;
        for (; c + 4u <= dim; c += 4u) {
            float32x4_t diff = vsubq_f32(vld1q_f32(row + c), vld1q_f32(bias + c));
            acc = vmlaq_f32(acc, diff, diff);
        }
        sum = vaddvq_f32(acc);
        for (; c < dim; c++) {
            float d = row[c] - bias[c];
            sum += d * d;
        }
#else
        for (uint32_t c = 0u; c < dim; c++) {
            float d = row[c] - bias[c];
            sum += d * d;
        }
#endif
        float ms = sum * inv_d;
        float denom = (ms > 1e-24f) ? sqrtf(ms) : 1e-12f;
        float s = scale / denom;
#if defined(__aarch64__)
        float32x4_t vs = vdupq_n_f32(s);
        uint32_t k = 0u;
        for (; k + 4u <= dim; k += 4u) {
            vst1q_f32(row + k, vmulq_f32(vld1q_f32(row + k), vs));
        }
        for (; k < dim; k++) row[k] *= s;
#else
        for (uint32_t k = 0u; k < dim; k++) row[k] *= s;
#endif
    }
}

/* bypass: x = orig + (x - orig) * scale */
static void tinyasr_bypass_inplace(const float *orig, float *x,
                                   uint32_t rows, uint32_t dim, const float *scale) {
    for (uint32_t r = 0u; r < rows; r++) {
        const float *orow = orig + (size_t)r * dim;
        float       *xrow = x    + (size_t)r * dim;
#if defined(__aarch64__)
        uint32_t c = 0u;
        for (; c + 4u <= dim; c += 4u) {
            float32x4_t vo = vld1q_f32(orow + c);
            float32x4_t vx = vld1q_f32(xrow + c);
            float32x4_t vs = vld1q_f32(scale + c);
            vst1q_f32(xrow + c, vmlaq_f32(vo, vsubq_f32(vx, vo), vs));
        }
        for (; c < dim; c++) xrow[c] = orow[c] + (xrow[c] - orow[c]) * scale[c];
#else
        for (uint32_t c = 0u; c < dim; c++) {
            xrow[c] = orow[c] + (xrow[c] - orow[c]) * scale[c];
        }
#endif
    }
}

static inline void tinyasr_add_inplace(float *dst, const float *src, size_t n) {
#if defined(__aarch64__)
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    }
    for (; i < n; i++) dst[i] += src[i];
#else
    for (size_t i = 0u; i < n; i++) dst[i] += src[i];
#endif
}

static inline void tinyasr_axpy(float *dst, const float *w, const float *x, uint32_t d) {
#if defined(__aarch64__)
    uint32_t c = 0u;
    for (; c + 4u <= d; c += 4u) {
        float32x4_t vd = vld1q_f32(dst + c);
        vd = vmlaq_f32(vd, vld1q_f32(w + c), vld1q_f32(x + c));
        vst1q_f32(dst + c, vd);
    }
    for (; c < d; c++) dst[c] += w[c] * x[c];
#else
    for (uint32_t c = 0u; c < d; c++) dst[c] += w[c] * x[c];
#endif
}

/* =========================================================================
 * 2. Model Data Structures
 * ========================================================================= */

typedef struct tinyasr_lin_s {
    const q4_audio_tensor_entry_t *w_te;
    const uint8_t                 *w_data;
    const float                   *b;      /* NULL if no bias */
    uint32_t                       N;
    uint32_t                       K;
    uint32_t                       qtype;
} tinyasr_lin_t;

typedef struct tinyasr_conv_mod_s {
    tinyasr_lin_t in_proj;  /* [2*dim, dim] */
    tinyasr_lin_t out_proj; /* [dim, dim] */
    const float  *cw;       /* [half, dim] */
    const float  *cb;       /* [dim] */
    const float  *kw;       /* [kernel, dim] */
    const float  *kb;       /* [dim] */
    const float  *sc;       /* [2, kernel, dim] */
} tinyasr_conv_mod_t;

typedef struct tinyasr_layer_s {
    tinyasr_lin_t      aw_in;    /* [2*H*qd + H*pd, dim] */
    tinyasr_lin_t      aw_pos;   /* [H*pd, pos_dim] (no bias) */
    tinyasr_lin_t      ff1_in;
    tinyasr_lin_t      ff1_out;
    tinyasr_lin_t      ff2_in;
    tinyasr_lin_t      ff2_out;
    tinyasr_lin_t      ff3_in;
    tinyasr_lin_t      ff3_out;
    tinyasr_lin_t      nl_in;    /* [3*hid, dim] */
    tinyasr_lin_t      nl_out;   /* [dim, hid] */
    tinyasr_lin_t      sa1_in;   /* [H*vd, dim] */
    tinyasr_lin_t      sa1_out;  /* [dim, H*vd] */
    tinyasr_lin_t      sa2_in;
    tinyasr_lin_t      sa2_out;
    tinyasr_conv_mod_t c1;
    tinyasr_conv_mod_t c2;
    const float       *norm_b;   /* [dim] */
    float              norm_scale;
    const float       *byp;      /* [dim] */
    const float       *bypm;     /* [dim] */
    uint32_t           hid;
    uint32_t           sa1_vdim;
    uint32_t           sa2_vdim;
} tinyasr_layer_t;

typedef struct tinyasr_stack_s {
    uint32_t         n_layers;
    uint32_t         dim;
    uint32_t         ds;
    uint32_t         heads;
    uint32_t         qd;
    uint32_t         pd;
    uint32_t         kernel;
    uint32_t         half;
    float            down_w[TINYASR_MAX_DS];
    const float     *combine; /* [dim] when ds > 1 */
    tinyasr_layer_t *layers;
} tinyasr_stack_t;

typedef struct tinyasr_mel_bin_s {
    uint16_t first;
    uint16_t count;
    uint32_t w_off;
} tinyasr_mel_bin_t;

typedef struct tinyasr_fbank_s {
    float             win[TINYASR_WIN_LEN];
    float             tw_cos[TINYASR_FFT_HALF];
    float             tw_sin[TINYASR_FFT_HALF];
    tinyasr_mel_bin_t bins[TINYASR_MEL_BINS];
    float            *mel_w;
    uint32_t          mel_w_len;
} tinyasr_fbank_t;

typedef struct tinyasr_ac_edge_s {
    uint32_t tok_id;
    uint16_t next_state;
    uint32_t next_edge;
} tinyasr_ac_edge_t;

typedef struct tinyasr_ac_s {
    uint32_t          n_states;
    uint32_t          n_edges;
    float             boost;
    uint32_t          first_edge[TINYASR_AC_MAX_STATES];
    uint16_t          fail[TINYASR_AC_MAX_STATES];
    float             pending[TINYASR_AC_MAX_STATES];
    float             output[TINYASR_AC_MAX_STATES];
    uint8_t           is_end[TINYASR_AC_MAX_STATES];
    tinyasr_ac_edge_t edges[TINYASR_AC_MAX_EDGES];
    uint16_t         *root_lut; /* [vocab_size] */
    uint32_t          vocab_size;
} tinyasr_ac_t;

typedef struct tinyasr_f32_owned_s {
    float **ptrs;
    size_t  count;
    size_t  cap;
} tinyasr_f32_owned_t;

struct q4_asr_tinyasr_ctx_s {
    q4_audio_file_t    *file;
    int                 n_threads;

    /* Architecture geometry from meta_json */
    uint32_t            n_stacks;
    uint32_t            pos_dim;
    uint32_t            dec_dim;
    uint32_t            joiner_dim;
    uint32_t            vocab_size;
    uint32_t            context;
    uint32_t            blank_id;
    uint32_t            n_durations;
    bool                has_lstm;
    uint32_t            lstm_hidden;
    bool                has_lang_dec;
    uint32_t            n_langs;
    uint32_t            enc_out_dim;
    uint32_t            out_ds;
    float               out_down_w[TINYASR_MAX_DS];
    char                langs[TINYASR_MAX_LANGS][24];

    /* Precomputed Kaldi Povey filterbank */
    tinyasr_fbank_t     fbank;

    /* Front-end embed */
    tinyasr_lin_t       emb_c0;
    tinyasr_lin_t       emb_c1;
    tinyasr_lin_t       emb_c2;
    const float        *emb_cn_dw_w; /* [49, 128] */
    const float        *emb_cn_dw_b; /* [128] */
    tinyasr_lin_t       emb_cn_pw1;
    tinyasr_lin_t       emb_cn_pw2;
    tinyasr_lin_t       emb_out;
    const float        *emb_norm_b;
    float               emb_norm_scale;
    const float        *lang_enc_w;  /* [n_langs, d0] */

    /* Zipformer2 stacks */
    tinyasr_stack_t     stacks[TINYASR_MAX_STACKS];

    /* Decoder & Joiner */
    const q4_audio_tensor_entry_t *dec_emb_te;
    const float        *dec_conv_w;  /* [dec_dim, 4, context] */
    tinyasr_lin_t       lstm_ih;     /* [4*H, dec_dim], bias = b_ih + b_hh */
    tinyasr_lin_t       lstm_hh;     /* [4*H, H], no bias */
    tinyasr_lin_t       lstm_proj;   /* [dec_dim, H], no bias */
    float               lstm_gate;
    const float        *lang_dec_w;  /* [n_langs, dec_dim] */

    tinyasr_lin_t       join_enc;
    tinyasr_lin_t       join_dec;
    tinyasr_lin_t       join_out;
    tinyasr_lin_t       join_dur;

    /* Vocab pieces */
    char              **pieces;
    uint32_t            n_pieces;

    /* Persistent hotword automaton (#208) */
    pthread_mutex_t     hotword_mu;
    bool                hotword_mu_init;
    tinyasr_ac_t       *hotword_ac;

    /* Any heap-allocated F32 fallbacks freed on close */
    tinyasr_f32_owned_t owned_f32;
};

static inline void tinyasr_lin_run(const tinyasr_lin_t *lin, const float *X, float *Y,
                                   uint32_t M, int n_threads) {
    if (!lin || !lin->w_data || !X || !Y || M == 0u) return;
    q4_aud_gemm(lin->w_data, lin->qtype, M, lin->N, lin->K, lin->b, X, Y, n_threads);
}

/* =========================================================================
 * 3. JSON Vocab Array Parser & Tensor Load Helpers
 * ========================================================================= */

static int tinyasr_utf8_encode(uint32_t cp, char out[4]) {
    if (cp <= 0x7Fu) {
        out[0] = (char)cp;
        return 1;
    }
    if (cp <= 0x7FFu) {
        out[0] = (char)(0xC0u | (cp >> 6));
        out[1] = (char)(0x80u | (cp & 0x3Fu));
        return 2;
    }
    if (cp <= 0xFFFFu) {
        out[0] = (char)(0xE0u | (cp >> 12));
        out[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = (char)(0x80u | (cp & 0x3Fu));
        return 3;
    }
    if (cp <= 0x10FFFFu) {
        out[0] = (char)(0xF0u | (cp >> 18));
        out[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        out[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        out[3] = (char)(0x80u | (cp & 0x3Fu));
        return 4;
    }
    return 0;
}

static int tinyasr_hex4(const char *p, uint32_t *out) {
    uint32_t v = 0u;
    for (int i = 0; i < 4; i++) {
        unsigned char c = (unsigned char)p[i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
        else return -1;
    }
    *out = v;
    return 0;
}

static int tinyasr_parse_vocab_json(const uint8_t *buf, size_t len, uint32_t expected_n,
                                    char ***out_pieces, uint32_t *out_count) {
    if (!buf || len < 2u || expected_n == 0u || !out_pieces || !out_count) return Q4_AUD_ERR_FORMAT;
    char **pieces = (char **)tinyasr_calloc_checked(expected_n, sizeof(char *));
    if (!pieces) return Q4_AUD_ERR_OOM;

    const char *p = (const char *)buf;
    const char *end = p + len;
    while (p < end && isspace((unsigned char)*p)) p++;
    if (p >= end || *p != '[') {
        free(pieces);
        return Q4_AUD_ERR_FORMAT;
    }
    p++;

    uint32_t idx = 0u;
    while (p < end && idx < expected_n) {
        while (p < end && (isspace((unsigned char)*p) || *p == ',')) p++;
        if (p >= end || *p == ']') break;
        if (*p != '"') {
            for (uint32_t i = 0u; i < idx; i++) free(pieces[i]);
            free(pieces);
            return Q4_AUD_ERR_FORMAT;
        }
        p++;
        size_t cap = 32u;
        size_t slen = 0u;
        char *s = (char *)malloc(cap);
        if (!s) {
            for (uint32_t i = 0u; i < idx; i++) free(pieces[i]);
            free(pieces);
            return Q4_AUD_ERR_OOM;
        }
        bool closed = false;
        while (p < end) {
            char ch = *p++;
            if (ch == '"') {
                closed = true;
                break;
            }
            if (slen + 8u >= cap) {
                if (cap > (size_t)65536u) {
                    free(s);
                    for (uint32_t i = 0u; i < idx; i++) free(pieces[i]);
                    free(pieces);
                    return Q4_AUD_ERR_FORMAT;
                }
                cap *= 2u;
                char *ns = (char *)realloc(s, cap);
                if (!ns) {
                    free(s);
                    for (uint32_t i = 0u; i < idx; i++) free(pieces[i]);
                    free(pieces);
                    return Q4_AUD_ERR_OOM;
                }
                s = ns;
            }
            if (ch == '\\') {
                if (p >= end) break;
                char esc = *p++;
                switch (esc) {
                    case '"':  s[slen++] = '"';  break;
                    case '\\': s[slen++] = '\\'; break;
                    case '/':  s[slen++] = '/';  break;
                    case 'b':  s[slen++] = '\b'; break;
                    case 'f':  s[slen++] = '\f'; break;
                    case 'n':  s[slen++] = '\n'; break;
                    case 'r':  s[slen++] = '\r'; break;
                    case 't':  s[slen++] = '\t'; break;
                    case 'u': {
                        if (end - p < 4) { closed = false; p = end; break; }
                        uint32_t cp = 0u;
                        if (tinyasr_hex4(p, &cp) != 0) { closed = false; p = end; break; }
                        p += 4;
                        if (cp >= 0xD800u && cp <= 0xDBFFu && (end - p) >= 6 && p[0] == '\\' && p[1] == 'u') {
                            uint32_t lo = 0u;
                            if (tinyasr_hex4(p + 2, &lo) == 0 && lo >= 0xDC00u && lo <= 0xDFFFu) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                                p += 6;
                            }
                        }
                        char u8[4];
                        int n8 = tinyasr_utf8_encode(cp, u8);
                        for (int k = 0; k < n8; k++) s[slen++] = u8[k];
                        break;
                    }
                    default:
                        s[slen++] = esc;
                        break;
                }
            } else {
                s[slen++] = ch;
            }
        }
        if (!closed) {
            free(s);
            for (uint32_t i = 0u; i < idx; i++) free(pieces[i]);
            free(pieces);
            return Q4_AUD_ERR_FORMAT;
        }
        s[slen] = '\0';
        pieces[idx++] = s;
    }

    if (idx != expected_n) {
        for (uint32_t i = 0u; i < idx; i++) free(pieces[i]);
        free(pieces);
        return Q4_AUD_ERR_FORMAT;
    }
    *out_pieces = pieces;
    *out_count = idx;
    return Q4_AUD_OK;
}

static int tinyasr_track_f32(tinyasr_f32_owned_t *o, float *ptr) {
    if (o->count == o->cap) {
        size_t ncap = (o->cap == 0u) ? 64u : o->cap * 2u;
        float **np = (float **)realloc(o->ptrs, ncap * sizeof(float *));
        if (!np) return Q4_AUD_ERR_OOM;
        o->ptrs = np;
        o->cap = ncap;
    }
    o->ptrs[o->count++] = ptr;
    return Q4_AUD_OK;
}

static const float *tinyasr_get_f32(q4_asr_tinyasr_ctx_t *ctx, const char *name,
                                    size_t expected_elems, char *err_buf, size_t err_cap) {
    const q4_audio_tensor_entry_t *te = q4_aud_find_tensor(ctx->file, name);
    if (!te) {
        char msg[160];
        snprintf(msg, sizeof(msg), "tinyasr: missing tensor '%s'", name);
        tinyasr_set_err(err_buf, err_cap, msg);
        return NULL;
    }
    size_t elems = 1u;
    for (uint32_t i = 0u; i < te->n_dims; i++) {
        if (!tinyasr_mul_ok(elems, (size_t)te->dims[i], &elems)) return NULL;
    }
    if (elems != expected_elems) {
        char msg[192];
        snprintf(msg, sizeof(msg), "tinyasr: tensor '%s' elem mismatch (%zu != %zu)",
                 name, elems, expected_elems);
        tinyasr_set_err(err_buf, err_cap, msg);
        return NULL;
    }
    const uint8_t *raw = q4_aud_tensor_data(ctx->file, te);
    if (!raw) {
        tinyasr_set_err(err_buf, err_cap, "tinyasr: invalid tensor payload pointer");
        return NULL;
    }
    if (te->qtype == (uint32_t)Q4_AUD_QT_F32 && (((uintptr_t)raw) & (sizeof(float) - 1u)) == 0u) {
        return (const float *)raw;
    }
    float *copy = (float *)tinyasr_calloc_checked(elems, sizeof(float));
    if (!copy) {
        tinyasr_set_err(err_buf, err_cap, "tinyasr: OOM decoding F32 tensor");
        return NULL;
    }
    if (q4_aud_tensor_to_f32(ctx->file, te, copy, elems) != Q4_AUD_OK) {
        free(copy);
        tinyasr_set_err(err_buf, err_cap, "tinyasr: failed to decode tensor to F32");
        return NULL;
    }
    if (tinyasr_track_f32(&ctx->owned_f32, copy) != Q4_AUD_OK) {
        free(copy);
        tinyasr_set_err(err_buf, err_cap, "tinyasr: OOM tracking F32 tensor");
        return NULL;
    }
    return copy;
}

static int tinyasr_get_lin(q4_asr_tinyasr_ctx_t *ctx, const char *w_name, const char *b_name_opt,
                           uint32_t exp_N, uint32_t exp_K, tinyasr_lin_t *out,
                           char *err_buf, size_t err_cap) {
    memset(out, 0, sizeof(*out));
    const q4_audio_tensor_entry_t *w_te = q4_aud_find_tensor(ctx->file, w_name);
    if (!w_te || w_te->n_dims != 2u) {
        char msg[160];
        snprintf(msg, sizeof(msg), "tinyasr: missing/bad 2D tensor '%s'", w_name);
        tinyasr_set_err(err_buf, err_cap, msg);
        return Q4_AUD_ERR_FORMAT;
    }
    const uint32_t N = w_te->dims[0];
    const uint32_t K = w_te->dims[1];
    if (N == 0u || K == 0u || (exp_N != 0u && N != exp_N) || (exp_K != 0u && K != exp_K)) {
        char msg[192];
        snprintf(msg, sizeof(msg), "tinyasr: '%s' shape [%u,%u] != expected [%u,%u]",
                 w_name, N, K, exp_N, exp_K);
        tinyasr_set_err(err_buf, err_cap, msg);
        return Q4_AUD_ERR_FORMAT;
    }
    const uint8_t *w_data = q4_aud_tensor_data(ctx->file, w_te);
    if (!w_data) return Q4_AUD_ERR_FORMAT;

    const float *b_ptr = NULL;
    if (b_name_opt) {
        b_ptr = tinyasr_get_f32(ctx, b_name_opt, (size_t)N, err_buf, err_cap);
        if (!b_ptr) return Q4_AUD_ERR_FORMAT;
    }
    out->w_te   = w_te;
    out->w_data = w_data;
    out->b      = b_ptr;
    out->N      = N;
    out->K      = K;
    out->qtype  = w_te->qtype;
    return Q4_AUD_OK;
}

/* =========================================================================
 * 4. 80-Bin Kaldi Povey Log-Mel Filterbank (Exact fbank.rs Mirror)
 * ========================================================================= */

static double tinyasr_mel_scale(double f) {
    return 1127.0 * log(1.0 + f / 700.0);
}

static int tinyasr_fbank_init(tinyasr_fbank_t *fb) {
    memset(fb, 0, sizeof(*fb));
    for (uint32_t i = 0u; i < TINYASR_WIN_LEN; i++) {
        double v = 0.5 - 0.5 * cos(2.0 * M_PI * (double)i / (double)(TINYASR_WIN_LEN - 1u));
        fb->win[i] = (float)pow(v, 0.85);
    }
    for (uint32_t k = 0u; k < TINYASR_FFT_HALF; k++) {
        double a = -2.0 * M_PI * (double)k / (double)TINYASR_FFT_LEN;
        fb->tw_cos[k] = (float)cos(a);
        fb->tw_sin[k] = (float)sin(a);
    }

    const double lo = tinyasr_mel_scale(TINYASR_LOW_FREQ);
    const double hi = tinyasr_mel_scale(TINYASR_HIGH_FREQ);
    const double delta = (hi - lo) / (double)(TINYASR_MEL_BINS + 1u);

    uint32_t total_w = 0u;
    for (uint32_t b = 0u; b < TINYASR_MEL_BINS; b++) {
        const double l_m = lo + (double)b * delta;
        const double r_m = lo + (double)(b + 2u) * delta;
        for (uint32_t k = 0u; k < TINYASR_FFT_HALF; k++) {
            double m = tinyasr_mel_scale((double)k * (double)TINYASR_SR / (double)TINYASR_FFT_LEN);
            if (m > l_m && m < r_m) total_w++;
        }
    }
    fb->mel_w = (float *)tinyasr_calloc_checked(total_w ? total_w : 1u, sizeof(float));
    if (!fb->mel_w) return Q4_AUD_ERR_OOM;
    fb->mel_w_len = total_w;

    uint32_t off = 0u;
    for (uint32_t b = 0u; b < TINYASR_MEL_BINS; b++) {
        const double l_m = lo + (double)b * delta;
        const double c_m = lo + (double)(b + 1u) * delta;
        const double r_m = lo + (double)(b + 2u) * delta;
        uint16_t first = UINT16_MAX;
        uint16_t cnt = 0u;
        fb->bins[b].w_off = off;
        for (uint32_t k = 0u; k < TINYASR_FFT_HALF; k++) {
            double m = tinyasr_mel_scale((double)k * (double)TINYASR_SR / (double)TINYASR_FFT_LEN);
            if (m > l_m && m < r_m) {
                if (first == UINT16_MAX) first = (uint16_t)k;
                double w = (m <= c_m) ? ((m - l_m) / (c_m - l_m)) : ((r_m - m) / (r_m - c_m));
                fb->mel_w[off++] = (float)w;
                cnt++;
            }
        }
        fb->bins[b].first = (first == UINT16_MAX) ? 0u : first;
        fb->bins[b].count = cnt;
    }
    return Q4_AUD_OK;
}

static void tinyasr_fbank_free(tinyasr_fbank_t *fb) {
    if (!fb) return;
    free(fb->mel_w);
    fb->mel_w = NULL;
    fb->mel_w_len = 0u;
}

static void tinyasr_fft256(const tinyasr_fbank_t *fb, float re[TINYASR_FFT_HALF], float im[TINYASR_FFT_HALF]) {
    uint32_t j = 0u;
    for (uint32_t i = 1u; i < TINYASR_FFT_HALF; i++) {
        uint32_t bit = TINYASR_FFT_HALF >> 1;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (uint32_t len = 2u; len <= TINYASR_FFT_HALF; len <<= 1) {
        const uint32_t half = len >> 1;
        const uint32_t step = TINYASR_FFT_LEN / len;
        for (uint32_t s = 0u; s < TINYASR_FFT_HALF; s += len) {
            for (uint32_t k = 0u; k < half; k++) {
                const float c = fb->tw_cos[k * step];
                const float d = fb->tw_sin[k * step];
                const uint32_t a = s + k;
                const uint32_t b = s + k + half;
                const float xr = re[b] * c - im[b] * d;
                const float xi = re[b] * d + im[b] * c;
                re[b] = re[a] - xr;
                im[b] = im[a] - xi;
                re[a] += xr;
                im[a] += xi;
            }
        }
    }
}

static void tinyasr_fbank_frame(const tinyasr_fbank_t *fb, const float *pcm, size_t n_samples,
                                uint32_t frame_idx, float out[TINYASR_MEL_BINS]) {
    const int64_t n = (int64_t)n_samples;
    const int64_t start = (int64_t)frame_idx * (int64_t)TINYASR_HOP_LEN
                        + (int64_t)(TINYASR_HOP_LEN / 2u)
                        - (int64_t)(TINYASR_WIN_LEN / 2u);
    float w[TINYASR_WIN_LEN];
    if (start >= 0 && (size_t)(start + (int64_t)TINYASR_WIN_LEN) <= n_samples) {
        memcpy(w, pcm + (size_t)start, sizeof(w));
    } else {
        for (uint32_t j = 0u; j < TINYASR_WIN_LEN; j++) {
            int64_t s = start + (int64_t)j;
            while (s < 0 || s >= n) {
                s = (s < 0) ? (-s - 1) : (2 * n - 1 - s);
            }
            w[j] = pcm[(size_t)s];
        }
    }

    float sum = 0.0f;
    for (uint32_t j = 0u; j < TINYASR_WIN_LEN; j++) sum += w[j];
    const float mean = sum / (float)TINYASR_WIN_LEN;
    for (uint32_t j = 0u; j < TINYASR_WIN_LEN; j++) w[j] -= mean;

    for (uint32_t j = TINYASR_WIN_LEN - 1u; j >= 1u; j--) {
        w[j] -= TINYASR_PREEMPH * w[j - 1u];
    }
    w[0] -= TINYASR_PREEMPH * w[0];

    float re[TINYASR_FFT_HALF];
    float im[TINYASR_FFT_HALF];
    memset(re, 0, sizeof(re));
    memset(im, 0, sizeof(im));
    for (uint32_t k = 0u; k < TINYASR_WIN_LEN / 2u; k++) {
        re[k] = w[2u * k]      * fb->win[2u * k];
        im[k] = w[2u * k + 1u] * fb->win[2u * k + 1u];
    }
    tinyasr_fft256(fb, re, im);

    float pw[TINYASR_FFT_HALF];
    const float x0 = re[0] + im[0];
    pw[0] = x0 * x0;
    for (uint32_t k = 1u; k < TINYASR_FFT_HALF / 2u; k++) {
        const uint32_t nk = TINYASR_FFT_HALF - k;
        const float zr = re[k], zi = im[k];
        const float znr = re[nk], zni = im[nk];
        const float er = 0.5f * (zr + znr);
        const float ei = 0.5f * (zi - zni);
        const float or_ = 0.5f * (zi + zni);
        const float oi = 0.5f * (znr - zr);
        const float c = fb->tw_cos[k];
        const float s = fb->tw_sin[k];
        const float tr = or_ * c - oi * s;
        const float ti = or_ * s + oi * c;
        const float ar = er + tr, ai = ei + ti;
        const float br = er - tr, bi = ti - ei;
        pw[k]  = ar * ar + ai * ai;
        pw[nk] = br * br + bi * bi;
    }
    const uint32_t q = TINYASR_FFT_HALF / 2u;
    pw[q] = re[q] * re[q] + im[q] * im[q];

    for (uint32_t b = 0u; b < TINYASR_MEL_BINS; b++) {
        const tinyasr_mel_bin_t *mb = &fb->bins[b];
        const float *mw = fb->mel_w + mb->w_off;
        const float *ps = pw + mb->first;
        float e = 0.0f;
        for (uint16_t k = 0u; k < mb->count; k++) e += mw[k] * ps[k];
        out[b] = logf(e > FLT_EPSILON ? e : FLT_EPSILON);
    }
}

typedef struct fbank_par_ctx_s {
    const tinyasr_fbank_t *fb;
    const float           *pcm;
    size_t                 n_samples;
    uint32_t               n_frames;
    float                 *out;
} fbank_par_ctx_t;

static void tinyasr_fbank_worker(void *arg, int tid, int nt) {
    const fbank_par_ctx_t *p = (const fbank_par_ctx_t *)arg;
    const uint32_t f0 = (uint32_t)(((uint64_t)p->n_frames * (uint64_t)tid) / (uint64_t)nt);
    const uint32_t f1 = (uint32_t)(((uint64_t)p->n_frames * (uint64_t)(tid + 1)) / (uint64_t)nt);
    for (uint32_t i = f0; i < f1; i++) {
        tinyasr_fbank_frame(p->fb, p->pcm, p->n_samples, i, p->out + (size_t)i * TINYASR_MEL_BINS);
    }
}

/* =========================================================================
 * 5. Aho-Corasick Hotword Biasing Automaton (#208 — context.rs Semantics)
 * ========================================================================= */

static bool tinyasr_is_control_piece(const char *p) {
    if (!p || !p[0]) return true;
    size_t len = strlen(p);
    if (len >= 3u && p[0] == '<' && p[len - 1u] == '>') return true;
    return false;
}

static uint32_t tinyasr_ac_find_edge(const tinyasr_ac_t *ac, uint32_t state, uint32_t tok_id) {
    for (uint32_t ei = ac->first_edge[state]; ei != UINT32_MAX; ei = ac->edges[ei].next_edge) {
        if (ac->edges[ei].tok_id == tok_id) return ei;
    }
    return UINT32_MAX;
}

/* Optimal DP minimum-piece SentencePiece word encoder (matches context.rs BpeEncoder) */
static uint32_t tinyasr_bpe_encode_word(char *const *pieces, uint32_t vocab_size,
                                        const char *word, size_t wlen,
                                        uint32_t *out_ids, uint32_t max_out) {
    if (!pieces || vocab_size == 0u || !word || wlen == 0u || wlen > 120u || max_out == 0u) return 0u;
    /* Prepend UTF-8 U+2581 '▁' (\xE2\x96\x81) */
    char s[128];
    s[0] = (char)0xE2;
    s[1] = (char)0x96;
    s[2] = (char)0x81;
    memcpy(s + 3, word, wlen);
    const size_t n = wlen + 3u;
    s[n] = '\0';

    uint32_t dp_cnt[129];
    uint64_t dp_sum[129];
    uint16_t dp_prev[129];
    uint32_t dp_id[129];
    for (size_t i = 0u; i <= n; i++) {
        dp_cnt[i]  = UINT32_MAX;
        dp_sum[i]  = UINT64_MAX;
        dp_prev[i] = 0u;
        dp_id[i]   = 0u;
    }
    dp_cnt[0] = 0u;
    dp_sum[0] = 0u;

    for (size_t pos = 0u; pos < n; pos++) {
        if (dp_cnt[pos] == UINT32_MAX) continue;
        const size_t rem = n - pos;
        for (uint32_t id = 1u; id < vocab_size; id++) {
            const char *pc = pieces[id];
            if (tinyasr_is_control_piece(pc)) continue;
            const size_t plen = strlen(pc);
            if (plen == 0u || plen > rem) continue;
            if (memcmp(s + pos, pc, plen) != 0) continue;
            const size_t nxt = pos + plen;
            const uint32_t ncnt = dp_cnt[pos] + 1u;
            const uint64_t nsum = dp_sum[pos] + (uint64_t)id;
            if (ncnt < dp_cnt[nxt] || (ncnt == dp_cnt[nxt] && nsum < dp_sum[nxt])) {
                dp_cnt[nxt]  = ncnt;
                dp_sum[nxt]  = nsum;
                dp_prev[nxt] = (uint16_t)pos;
                dp_id[nxt]   = id;
            }
        }
    }

    if (dp_cnt[n] == UINT32_MAX || dp_cnt[n] > max_out) return 0u;
    const uint32_t out_n = dp_cnt[n];
    size_t cur = n;
    for (uint32_t k = out_n; k > 0u; k--) {
        out_ids[k - 1u] = dp_id[cur];
        if ((size_t)dp_prev[cur] >= cur) return 0u;
        cur = (size_t)dp_prev[cur];
    }
    return out_n;
}

static uint32_t tinyasr_bpe_encode_phrase(char *const *pieces, uint32_t vocab_size,
                                          const char *phrase, size_t plen,
                                          uint32_t out_ids[TINYASR_AC_MAX_PIECES]) {
    uint32_t total = 0u;
    size_t i = 0u;
    while (i < plen && total < TINYASR_AC_MAX_PIECES) {
        while (i < plen && (phrase[i] == ' ' || phrase[i] == '\t')) i++;
        if (i >= plen) break;
        size_t ws = i;
        while (i < plen && phrase[i] != ' ' && phrase[i] != '\t') i++;
        uint32_t got = tinyasr_bpe_encode_word(pieces, vocab_size,
                                               phrase + ws, i - ws,
                                               out_ids + total,
                                               TINYASR_AC_MAX_PIECES - total);
        if (got == 0u) return 0u;
        total += got;
    }
    return total;
}

static void tinyasr_ac_insert(tinyasr_ac_t *ac, const uint32_t *ids, uint32_t n_ids) {
    if (!ac || !ids || n_ids == 0u) return;
    uint32_t cur = 0u;
    for (uint32_t i = 0u; i < n_ids; i++) {
        const uint32_t tid = ids[i];
        uint32_t ei = tinyasr_ac_find_edge(ac, cur, tid);
        if (ei != UINT32_MAX) {
            cur = ac->edges[ei].next_state;
        } else {
            if (ac->n_states >= TINYASR_AC_MAX_STATES || ac->n_edges >= TINYASR_AC_MAX_EDGES) return;
            uint16_t ns = (uint16_t)ac->n_states++;
            ac->first_edge[ns] = UINT32_MAX;
            ac->fail[ns]       = 0u;
            ac->pending[ns]    = 0.0f;
            ac->output[ns]     = 0.0f;
            ac->is_end[ns]     = 0u;
            uint32_t ne = ac->n_edges++;
            ac->edges[ne].tok_id     = tid;
            ac->edges[ne].next_state = ns;
            ac->edges[ne].next_edge  = ac->first_edge[cur];
            ac->first_edge[cur]      = ne;
            cur = ns;
        }
    }
    ac->is_end[cur] = 1u;
}

static void tinyasr_ac_free(tinyasr_ac_t *ac) {
    if (!ac) return;
    free(ac->root_lut);
    free(ac);
}

static int tinyasr_ac_build(char *const *pieces, uint32_t vocab_size,
                            const char *hotwords_csv, float boost_score,
                            tinyasr_ac_t **out_ac) {
    if (!out_ac) return Q4_AUD_ERR_ARG;
    *out_ac = NULL;
    if (!hotwords_csv || !hotwords_csv[0]) return Q4_AUD_OK;
    if (!isfinite(boost_score) || boost_score <= 0.0f) boost_score = TINYASR_AC_DEFAULT_BOOST;
    if (boost_score > TINYASR_AC_MAX_BOOST) boost_score = TINYASR_AC_MAX_BOOST;

    tinyasr_ac_t *ac = (tinyasr_ac_t *)calloc(1u, sizeof(*ac));
    if (!ac) return Q4_AUD_ERR_OOM;
    ac->root_lut = (uint16_t *)tinyasr_calloc_checked(vocab_size ? vocab_size : 1u, sizeof(uint16_t));
    if (!ac->root_lut) {
        free(ac);
        return Q4_AUD_ERR_OOM;
    }
    ac->first_edge[0] = UINT32_MAX;
    ac->n_states      = 1u;
    ac->n_edges       = 0u;
    ac->boost         = boost_score;
    ac->vocab_size    = vocab_size;

    const char *p = hotwords_csv;
    uint32_t n_phrases = 0u;
    while (*p && n_phrases < TINYASR_AC_MAX_PHRASES) {
        while (*p == ' ' || *p == '\t' || *p == ',' || *p == '|' || *p == '\n' || *p == '\r') p++;
        if (!*p || *p == ';') break;
        const char *ws = p;
        while (*p && *p != ',' && *p != '|' && *p != '\n' && *p != '\r' && *p != ';') p++;
        const char *we = p;
        while (we > ws && (we[-1] == ' ' || we[-1] == '\t')) we--;
        const size_t wlen = (size_t)(we - ws);
        if (wlen >= 2u && wlen <= 120u) {
            uint32_t ids[TINYASR_AC_MAX_PIECES];
            uint32_t n_ids = tinyasr_bpe_encode_phrase(pieces, vocab_size, ws, wlen, ids);
            /* Allow multi-piece phrases (or single-piece >= 4 UTF-8 bytes like Arabic words) */
            if (n_ids >= 2u || (n_ids == 1u && wlen >= 4u)) {
                tinyasr_ac_insert(ac, ids, n_ids);
            }
            /* ASCII lowercase variant */
            char low[128];
            bool diff = false;
            for (size_t k = 0u; k < wlen; k++) {
                unsigned char c = (unsigned char)ws[k];
                if (c >= 'A' && c <= 'Z') { low[k] = (char)(c + 32); diff = true; }
                else low[k] = (char)c;
            }
            if (diff) {
                uint32_t lids[TINYASR_AC_MAX_PIECES];
                uint32_t nl = tinyasr_bpe_encode_phrase(pieces, vocab_size, low, wlen, lids);
                if (nl >= 2u || (nl == 1u && wlen >= 4u)) tinyasr_ac_insert(ac, lids, nl);
            }
            n_phrases++;
        }
    }

    if (ac->n_states <= 1u) {
        tinyasr_ac_free(ac);
        return Q4_AUD_OK;
    }

    /* BFS: compute pending/output scores and Aho-Corasick failure links (exact context.rs) */
    uint16_t queue[TINYASR_AC_MAX_STATES];
    uint32_t qh = 0u, qt = 0u;
    for (uint32_t ei = ac->first_edge[0]; ei != UINT32_MAX; ei = ac->edges[ei].next_edge) {
        uint16_t c = ac->edges[ei].next_state;
        uint32_t tok = ac->edges[ei].tok_id;
        ac->fail[c] = 0u;
        if (ac->is_end[c]) {
            ac->output[c]  = boost_score;
            ac->pending[c] = 0.0f;
        } else {
            ac->pending[c] = boost_score;
            ac->output[c]  = 0.0f;
        }
        if (tok < vocab_size) ac->root_lut[tok] = c;
        if (qt < TINYASR_AC_MAX_STATES) queue[qt++] = c;
    }
    while (qh < qt) {
        uint32_t u = queue[qh++];
        float u_pend = ac->pending[u];
        for (uint32_t ei = ac->first_edge[u]; ei != UINT32_MAX; ei = ac->edges[ei].next_edge) {
            uint16_t c = ac->edges[ei].next_state;
            uint32_t tok = ac->edges[ei].tok_id;
            if (ac->is_end[c]) {
                ac->output[c]  = u_pend + boost_score;
                ac->pending[c] = 0.0f;
            } else {
                ac->pending[c] = u_pend + boost_score;
                ac->output[c]  = 0.0f;
            }
            uint32_t f = ac->fail[u];
            while (f != 0u && tinyasr_ac_find_edge(ac, f, tok) == UINT32_MAX) {
                f = ac->fail[f];
            }
            uint32_t fe = tinyasr_ac_find_edge(ac, f, tok);
            ac->fail[c] = (fe != UINT32_MAX && ac->edges[fe].next_state != c)
                        ? ac->edges[fe].next_state
                        : 0u;
            if (qt < TINYASR_AC_MAX_STATES) queue[qt++] = c;
        }
    }

    *out_ac = ac;
    return Q4_AUD_OK;
}

static inline uint16_t tinyasr_ac_step(const tinyasr_ac_t *ac, uint16_t state,
                                       uint32_t tok_id, float *out_delta) {
    if (!ac || ac->n_states <= 1u || tok_id >= ac->vocab_size || state >= ac->n_states) {
        *out_delta = 0.0f;
        return 0u;
    }
    if (state == 0u) {
        uint16_t nxt = ac->root_lut[tok_id];
        if (nxt == 0u) {
            *out_delta = 0.0f;
            return 0u;
        }
        *out_delta = ac->pending[nxt] + ac->output[nxt];
        return nxt;
    }
    const float prev_pend = ac->pending[state];
    uint32_t cur = state;
    uint16_t nxt = 0u;
    for (;;) {
        uint32_t ei = tinyasr_ac_find_edge(ac, cur, tok_id);
        if (ei != UINT32_MAX) {
            nxt = ac->edges[ei].next_state;
            break;
        }
        if (cur == 0u) {
            nxt = 0u;
            break;
        }
        cur = ac->fail[cur];
        if (cur == 0u) {
            nxt = ac->root_lut[tok_id];
            break;
        }
    }
    *out_delta = ac->pending[nxt] + ac->output[nxt] - prev_pend;
    return nxt;
}

static inline float tinyasr_ac_finalize(const tinyasr_ac_t *ac, uint16_t state) {
    if (!ac || state >= ac->n_states) return 0.0f;
    return -ac->pending[state];
}

static bool tinyasr_extract_hint_hotwords(const char *lang_hint_opt,
                                          char *out_hw, size_t hw_cap, float *out_score) {
    if (out_hw && hw_cap > 0u) out_hw[0] = '\0';
    if (out_score) *out_score = TINYASR_AC_DEFAULT_BOOST;
    if (!lang_hint_opt || !out_hw || hw_cap == 0u) return false;
    const char *hw = strstr(lang_hint_opt, ";hotwords=");
    if (!hw) return false;
    hw += 10;
    const char *end = strchr(hw, ';');
    size_t len = end ? (size_t)(end - hw) : strlen(hw);
    if (len == 0u) return false;
    if (len >= hw_cap) {
        size_t cut = hw_cap - 1u;
        /* Never split mid UTF-8 multi-byte codepoint (e.g. 2-byte Arabic letters). */
        while (cut > 0u && (((uint8_t)hw[cut]) & 0xC0u) == 0x80u) {
            cut--;
        }
        /* Prefer trimming cleanly back to the last complete word delimiter if present. */
        size_t delim = cut;
        while (delim > 0u && hw[delim - 1u] != ',' && hw[delim - 1u] != '|') {
            delim--;
        }
        if (delim > 0u) {
            cut = delim - 1u;
        }
        len = cut;
        if (len == 0u) return false;
    }
    memcpy(out_hw, hw, len);
    out_hw[len] = '\0';

    const char *sc = strstr(lang_hint_opt, ";hw_score=");
    if (sc && out_score) {
        char *ep = NULL;
        float v = strtof(sc + 10, &ep);
        if (ep != sc + 10 && isfinite(v) && v > 0.0f) {
            if (v > TINYASR_AC_MAX_BOOST) v = TINYASR_AC_MAX_BOOST;
            *out_score = v;
        }
    }
    return true;
}

/* =========================================================================
 * 6. Dialect Routing & Relative Positional Encoding
 * ========================================================================= */

static bool tinyasr_lang_eq(const char *a, size_t alen, const char *b) {
    size_t blen = strlen(b);
    if (alen != blen) return false;
    for (size_t i = 0u; i < alen; i++) {
        unsigned char ca = (unsigned char)tolower((unsigned char)a[i]);
        unsigned char cb = (unsigned char)tolower((unsigned char)b[i]);
        if (ca == '_') ca = '-';
        if (cb == '_') cb = '-';
        if (ca != cb) return false;
    }
    return true;
}

static uint32_t tinyasr_resolve_lang(const q4_asr_tinyasr_ctx_t *ctx, const char *lang_hint_opt) {
    if (!ctx || ctx->n_langs == 0u || !lang_hint_opt || !lang_hint_opt[0]) return 0u;
    const char *s = lang_hint_opt;
    while (*s == ' ' || *s == '\t') s++;
    const char *e = s;
    while (*e && *e != ';' && *e != ',' && *e != ' ' && *e != '\t') e++;
    const size_t len = (size_t)(e - s);
    if (len == 0u || tinyasr_lang_eq(s, len, "auto")) return 0u;

    /* Strip optional "auto:" prefix */
    if (len > 5u && tinyasr_lang_eq(s, 5u, "auto:")) {
        s += 5;
    }
    const size_t nlen = (size_t)(e - s);

    /* 1. Exact match (case-insensitive, '_' == '-') */
    for (uint32_t k = 0u; k < ctx->n_langs; k++) {
        if (tinyasr_lang_eq(s, nlen, ctx->langs[k])) return k;
    }
    /* 2. Prefix base match (e.g. "ar-sa" -> "ar") */
    const char *dash = s;
    while (dash < e && *dash != '-' && *dash != '_') dash++;
    const size_t blen = (size_t)(dash - s);
    for (uint32_t k = 0u; k < ctx->n_langs; k++) {
        if (tinyasr_lang_eq(s, blen, ctx->langs[k])) return k;
    }
    return 0u;
}

static void tinyasr_rel_pe(uint32_t t, uint32_t pos_dim, float *pe) {
    const uint32_t np = 2u * t - 1u;
    const float cl = sqrtf((float)pos_dim);
    const float ln_cl = logf(cl);
    const float ls = (float)pos_dim / (2.0f * (float)M_PI);
    const uint32_t half = pos_dim / 2u;

    for (uint32_t n = 0u; n < np; n++) {
        float v = (float)n - (float)(t - 1u);
        float sign = (v < 0.0f) ? -1.0f : 1.0f;
        float xc = cl * sign * (logf(fabsf(v) + cl) - ln_cl);
        float a = atanf(xc / ls);
        float *row = pe + (size_t)n * pos_dim;
        for (uint32_t f = 0u; f < half; f++) {
            float ang = a * (float)(f + 1u);
            row[2u * f]      = cosf(ang);
            row[2u * f + 1u] = sinf(ang);
        }
        row[pos_dim - 1u] = 1.0f;
    }
}

/* =========================================================================
 * 7. Preallocated Chunk Workspace (Zero Per-Frame Heap Churn #152)
 * ========================================================================= */

typedef struct tinyasr_ws_s {
    float *cur;
    float *nxt;
    float *stack_orig;
    float *stack_y;
    float *layer_orig;
    float *pe;
    float *aw_y;
    float *aw_p;
    float *aw_wts;
    float *ff_h;
    float *mod_out;
    float *nl_z;
    float *nl_xs;
    float *nl_o;
    float *sa_v;
    float *sa_o;
    float *conv_z;
    float *conv_g; /* padded by max_lp zero rows at front */
    float *conv_y;
    float *outs[TINYASR_MAX_STACKS];
    float *full_enc;
} tinyasr_ws_t;

static void tinyasr_ws_free(tinyasr_ws_t *ws) {
    if (!ws) return;
    free(ws->cur);
    free(ws->nxt);
    free(ws->stack_orig);
    free(ws->stack_y);
    free(ws->layer_orig);
    free(ws->pe);
    free(ws->aw_y);
    free(ws->aw_p);
    free(ws->aw_wts);
    free(ws->ff_h);
    free(ws->mod_out);
    free(ws->nl_z);
    free(ws->nl_xs);
    free(ws->nl_o);
    free(ws->sa_v);
    free(ws->sa_o);
    free(ws->conv_z);
    free(ws->conv_g);
    free(ws->conv_y);
    for (uint32_t s = 0u; s < TINYASR_MAX_STACKS; s++) free(ws->outs[s]);
    free(ws->full_enc);
    memset(ws, 0, sizeof(*ws));
}

static int tinyasr_ws_alloc(const q4_asr_tinyasr_ctx_t *ctx, uint32_t tc, tinyasr_ws_t *ws) {
    memset(ws, 0, sizeof(*ws));
    uint32_t max_dim = ctx->enc_out_dim;
    size_t max_layer_td = 0u;
    size_t max_pe_elems = 0u;
    size_t max_aw_y     = 0u;
    size_t max_aw_p     = 0u;
    size_t max_aw_wts   = 0u;
    size_t max_ff_h     = 0u;
    size_t max_nl_z     = 0u;
    size_t max_nl_xs    = 0u;
    size_t max_sa_v     = 0u;
    size_t max_conv_z   = 0u;
    size_t max_conv_g   = 0u;

    for (uint32_t s = 0u; s < ctx->n_stacks; s++) {
        const tinyasr_stack_t *st = &ctx->stacks[s];
        if (st->dim > max_dim) max_dim = st->dim;
        const uint32_t dt = (tc + st->ds - 1u) / st->ds;
        const uint32_t np = 2u * dt - 1u;
        size_t v = 0u;

        if (!tinyasr_mul_ok(dt, st->dim, &v)) return Q4_AUD_ERR_OOM;
        if (v > max_layer_td) max_layer_td = v;

        if (!tinyasr_mul_ok(np, ctx->pos_dim, &v)) return Q4_AUD_ERR_OOM;
        if (v > max_pe_elems) max_pe_elems = v;

        if (!tinyasr_mul3_ok(st->heads, dt, dt, &v)) return Q4_AUD_ERR_OOM;
        if (v > max_aw_wts) max_aw_wts = v;

        if (!tinyasr_mul_ok(np, (size_t)st->heads * st->pd, &v)) return Q4_AUD_ERR_OOM;
        if (v > max_aw_p) max_aw_p = v;

        if (!tinyasr_mul_ok(dt, (size_t)st->dim * 2u, &v)) return Q4_AUD_ERR_OOM;
        if (v > max_conv_z) max_conv_z = v;

        if (!tinyasr_mul_ok((size_t)dt + (size_t)(st->kernel / 2u), st->dim, &v)) return Q4_AUD_ERR_OOM;
        if (v > max_conv_g) max_conv_g = v;

        for (uint32_t li = 0u; li < st->n_layers; li++) {
            const tinyasr_layer_t *L = &st->layers[li];
            if (!tinyasr_mul_ok(dt, L->aw_in.N, &v)) return Q4_AUD_ERR_OOM;
            if (v > max_aw_y) max_aw_y = v;

            uint32_t fh = L->ff1_in.N;
            if (L->ff2_in.N > fh) fh = L->ff2_in.N;
            if (L->ff3_in.N > fh) fh = L->ff3_in.N;
            if (!tinyasr_mul_ok(dt, fh, &v)) return Q4_AUD_ERR_OOM;
            if (v > max_ff_h) max_ff_h = v;

            if (!tinyasr_mul_ok(dt, L->nl_in.N, &v)) return Q4_AUD_ERR_OOM;
            if (v > max_nl_z) max_nl_z = v;
            if (!tinyasr_mul_ok(dt, L->hid, &v)) return Q4_AUD_ERR_OOM;
            if (v > max_nl_xs) max_nl_xs = v;

            uint32_t sv = (L->sa1_vdim > L->sa2_vdim) ? L->sa1_vdim : L->sa2_vdim;
            if (!tinyasr_mul_ok(dt, sv, &v)) return Q4_AUD_ERR_OOM;
            if (v > max_sa_v) max_sa_v = v;
        }

        ws->outs[s] = (float *)tinyasr_calloc_checked((size_t)tc * st->dim, sizeof(float));
        if (!ws->outs[s]) { tinyasr_ws_free(ws); return Q4_AUD_ERR_OOM; }
    }

    size_t tc_maxd = 0u;
    if (!tinyasr_mul_ok(tc, max_dim, &tc_maxd)) { tinyasr_ws_free(ws); return Q4_AUD_ERR_OOM; }

    ws->cur        = (float *)tinyasr_calloc_checked(tc_maxd, sizeof(float));
    ws->nxt        = (float *)tinyasr_calloc_checked(tc_maxd, sizeof(float));
    ws->stack_orig = (float *)tinyasr_calloc_checked(tc_maxd, sizeof(float));
    ws->stack_y    = (float *)tinyasr_calloc_checked(max_layer_td, sizeof(float));
    ws->layer_orig = (float *)tinyasr_calloc_checked(max_layer_td, sizeof(float));
    ws->pe         = (float *)tinyasr_calloc_checked(max_pe_elems, sizeof(float));
    ws->aw_y       = (float *)tinyasr_calloc_checked(max_aw_y, sizeof(float));
    ws->aw_p       = (float *)tinyasr_calloc_checked(max_aw_p, sizeof(float));
    ws->aw_wts     = (float *)tinyasr_calloc_checked(max_aw_wts, sizeof(float));
    ws->ff_h       = (float *)tinyasr_calloc_checked(max_ff_h, sizeof(float));
    ws->mod_out    = (float *)tinyasr_calloc_checked(max_layer_td, sizeof(float));
    ws->nl_z       = (float *)tinyasr_calloc_checked(max_nl_z, sizeof(float));
    ws->nl_xs      = (float *)tinyasr_calloc_checked(max_nl_xs, sizeof(float));
    ws->nl_o       = (float *)tinyasr_calloc_checked(max_nl_xs, sizeof(float));
    ws->sa_v       = (float *)tinyasr_calloc_checked(max_sa_v, sizeof(float));
    ws->sa_o       = (float *)tinyasr_calloc_checked(max_sa_v, sizeof(float));
    ws->conv_z     = (float *)tinyasr_calloc_checked(max_conv_z, sizeof(float));
    ws->conv_g     = (float *)tinyasr_calloc_checked(max_conv_g, sizeof(float));
    ws->conv_y     = (float *)tinyasr_calloc_checked(max_layer_td, sizeof(float));
    ws->full_enc   = (float *)tinyasr_calloc_checked((size_t)tc * ctx->enc_out_dim, sizeof(float));

    if (!ws->cur || !ws->nxt || !ws->stack_orig || !ws->stack_y || !ws->layer_orig ||
        !ws->pe || !ws->aw_y || !ws->aw_p || !ws->aw_wts || !ws->ff_h || !ws->mod_out ||
        !ws->nl_z || !ws->nl_xs || !ws->nl_o || !ws->sa_v || !ws->sa_o ||
        !ws->conv_z || !ws->conv_g || !ws->conv_y || !ws->full_enc) {
        tinyasr_ws_free(ws);
        return Q4_AUD_ERR_OOM;
    }
    return Q4_AUD_OK;
}

/* =========================================================================
 * 8. Front-End Embed & Zipformer2 Encoder Forward Pass
 * ========================================================================= */

static int tinyasr_conv3x3(const float *x, uint32_t t_in, uint32_t f_in, uint32_t cin,
                           const tinyasr_lin_t *lin, uint32_t st, uint32_t sf,
                           uint32_t pf, uint32_t pad_t, int n_threads,
                           float **out_y, uint32_t *out_to, uint32_t *out_fo) {
    if (t_in < 3u || f_in + 2u * pf < 3u) return Q4_AUD_ERR_FORMAT;
    const uint32_t to = (t_in - 3u) / st + 1u;
    const uint32_t fo = (f_in + 2u * pf - 3u) / sf + 1u;
    const uint32_t cout = lin->N;
    const uint32_t kk = 9u * cin;
    size_t y_elems = 0u;
    if (!tinyasr_mul3_ok((size_t)to + 2u * (size_t)pad_t, fo, cout, &y_elems)) return Q4_AUD_ERR_OOM;
    float *y = (float *)tinyasr_calloc_checked(y_elems, sizeof(float));
    if (!y) return Q4_AUD_ERR_OOM;

    /* Process in time blocks of ~64 rows so im2col buffer stays cache-resident */
    uint32_t tb = 64u;
    if (tb > to) tb = to;
    size_t col_elems = 0u;
    if (!tinyasr_mul3_ok(tb, fo, kk, &col_elems)) { free(y); return Q4_AUD_ERR_OOM; }
    float *col = (float *)tinyasr_calloc_checked(col_elems, sizeof(float));
    if (!col) { free(y); return Q4_AUD_ERR_OOM; }

    for (uint32_t i0 = 0u; i0 < to; i0 += tb) {
        const uint32_t nb = (to - i0 < tb) ? (to - i0) : tb;
        for (uint32_t bi = 0u; bi < nb; bi++) {
            const uint32_t i = i0 + bi;
            for (uint32_t j = 0u; j < fo; j++) {
                float *row = col + ((size_t)bi * fo + j) * kk;
                for (uint32_t a = 0u; a < 3u; a++) {
                    const uint32_t tt = i * st + a;
                    for (uint32_t b = 0u; b < 3u; b++) {
                        const int32_t ff = (int32_t)(j * sf + b) - (int32_t)pf;
                        float *dst = row + (size_t)(a * 3u + b) * cin;
                        if (ff >= 0 && (uint32_t)ff < f_in) {
                            memcpy(dst, x + ((size_t)tt * f_in + (uint32_t)ff) * cin,
                                   (size_t)cin * sizeof(float));
                        } else {
                            memset(dst, 0, (size_t)cin * sizeof(float));
                        }
                    }
                }
            }
        }
        float *yo = y + ((size_t)(pad_t + i0) * fo) * cout;
        tinyasr_lin_run(lin, col, yo, nb * fo, n_threads);
        tinyasr_swoosh_r(yo, (size_t)nb * fo * cout);
    }

    free(col);
    *out_y = y;
    *out_to = to;
    *out_fo = fo;
    return Q4_AUD_OK;
}

typedef struct cn_dw_ctx_s {
    const float *rows;
    const float *dw_w;
    const float *dw_b;
    float       *y;
    uint32_t     tc;
} cn_dw_ctx_t;

static void tinyasr_cn_dw_worker(void *arg, int tid, int nt) {
    const cn_dw_ctx_t *p = (const cn_dw_ctx_t *)arg;
    const uint32_t i0 = (uint32_t)(((uint64_t)p->tc * (uint64_t)tid) / (uint64_t)nt);
    const uint32_t i1 = (uint32_t)(((uint64_t)p->tc * (uint64_t)(tid + 1)) / (uint64_t)nt);
    const size_t row_stride = (size_t)TINYASR_FW * TINYASR_C3;
    for (uint32_t i = i0; i < i1; i++) {
        for (uint32_t f = 0u; f < TINYASR_FW; f++) {
            float *dst = p->y + (size_t)i * row_stride + (size_t)f * TINYASR_C3;
            memcpy(dst, p->dw_b, TINYASR_C3 * sizeof(float));
            const uint32_t f0 = (f < 3u) ? (3u - f) : 0u;
            const uint32_t f1 = (f + 4u <= TINYASR_FW) ? 7u : (TINYASR_FW + 3u - f);
            for (uint32_t dt = 0u; dt < 7u; dt++) {
                const float *r_t = p->rows + (size_t)(i + dt) * row_stride;
                for (uint32_t df = f0; df < f1; df++) {
                    const uint32_t ff = f + df - 3u;
                    const float *w = p->dw_w + (size_t)(dt * 7u + df) * TINYASR_C3;
                    tinyasr_axpy(dst, w, r_t + (size_t)ff * TINYASR_C3, TINYASR_C3);
                }
            }
        }
    }
}

static int tinyasr_run_embed(const q4_asr_tinyasr_ctx_t *ctx, const float *feats, uint32_t t_feat,
                             uint32_t lang_idx, float **out_e, uint32_t *out_tc) {
    float *x0 = NULL, *x1 = NULL, *rows = NULL;
    uint32_t t0 = 0u, f0 = 0u, t1 = 0u, f1 = 0u, tc = 0u, f2 = 0u;
    int rc = tinyasr_conv3x3(feats, t_feat, TINYASR_MEL_BINS, 1u, &ctx->emb_c0,
                             1u, 1u, 1u, 0u, ctx->n_threads, &x0, &t0, &f0);
    if (rc != Q4_AUD_OK) return rc;

    rc = tinyasr_conv3x3(x0, t0, f0, 8u, &ctx->emb_c1,
                         2u, 2u, 0u, 0u, ctx->n_threads, &x1, &t1, &f1);
    free(x0);
    if (rc != Q4_AUD_OK) return rc;

    rc = tinyasr_conv3x3(x1, t1, f1, 32u, &ctx->emb_c2,
                         1u, 2u, 0u, 3u, ctx->n_threads, &rows, &tc, &f2);
    free(x1);
    if (rc != Q4_AUD_OK) return rc;
    if (f2 != TINYASR_FW || tc == 0u) {
        free(rows);
        return Q4_AUD_ERR_FORMAT;
    }

    const size_t row_stride = (size_t)TINYASR_FW * TINYASR_C3;
    size_t cn_y_elems = 0u, cn_h_elems = 0u;
    if (!tinyasr_mul_ok(tc, row_stride, &cn_y_elems) ||
        !tinyasr_mul3_ok(tc, TINYASR_FW, ctx->emb_cn_pw1.N, &cn_h_elems)) {
        free(rows);
        return Q4_AUD_ERR_OOM;
    }
    float *cn_y = (float *)tinyasr_calloc_checked(cn_y_elems, sizeof(float));
    float *cn_h = (float *)tinyasr_calloc_checked(cn_h_elems, sizeof(float));
    float *cn_z = (float *)tinyasr_calloc_checked(cn_y_elems, sizeof(float));
    if (!cn_y || !cn_h || !cn_z) {
        free(rows); free(cn_y); free(cn_h); free(cn_z);
        return Q4_AUD_ERR_OOM;
    }

    cn_dw_ctx_t dwc = { rows, ctx->emb_cn_dw_w, ctx->emb_cn_dw_b, cn_y, tc };
    int nt = (ctx->n_threads > 1 && tc >= 8u) ? ctx->n_threads : 1;
    if (nt > 1) q4_aud_parallel_for(tinyasr_cn_dw_worker, &dwc, nt);
    else tinyasr_cn_dw_worker(&dwc, 0, 1);

    tinyasr_lin_run(&ctx->emb_cn_pw1, cn_y, cn_h, tc * TINYASR_FW, ctx->n_threads);
    tinyasr_swoosh_l(cn_h, cn_h_elems);
    tinyasr_lin_run(&ctx->emb_cn_pw2, cn_h, cn_z, tc * TINYASR_FW, ctx->n_threads);
    tinyasr_add_inplace(cn_z, rows + (size_t)3u * row_stride, cn_y_elems);

    free(rows);
    free(cn_y);
    free(cn_h);

    const uint32_t d0 = ctx->stacks[0].dim;
    size_t e_elems = 0u;
    if (!tinyasr_mul_ok(tc, d0, &e_elems)) { free(cn_z); return Q4_AUD_ERR_OOM; }
    float *e = (float *)tinyasr_calloc_checked(e_elems, sizeof(float));
    if (!e) { free(cn_z); return Q4_AUD_ERR_OOM; }

    tinyasr_lin_run(&ctx->emb_out, cn_z, e, tc, ctx->n_threads);
    free(cn_z);

    tinyasr_biasnorm_inplace(e, tc, d0, ctx->emb_norm_b, ctx->emb_norm_scale);
    const float *lv = ctx->lang_enc_w + (size_t)lang_idx * d0;
    for (uint32_t i = 0u; i < tc; i++) {
        tinyasr_add_inplace(e + (size_t)i * d0, lv, d0);
    }

    *out_e = e;
    *out_tc = tc;
    return Q4_AUD_OK;
}

/* Attention Weights parallel over heads */
typedef struct aw_par_ctx_s {
    const float *y;      /* [t, 2*H*qd + H*pd] */
    const float *p;      /* [2*t-1, H*pd] */
    float       *wts;    /* [H, t, t] */
    uint32_t     t;
    uint32_t     heads;
    uint32_t     qd;
    uint32_t     pd;
    uint32_t     y_stride;
} aw_par_ctx_t;

static void tinyasr_aw_head_worker(void *arg, int tid, int nt) {
    const aw_par_ctx_t *a = (const aw_par_ctx_t *)arg;
    const uint32_t h0 = (uint32_t)(((uint64_t)a->heads * (uint64_t)tid) / (uint64_t)nt);
    const uint32_t h1 = (uint32_t)(((uint64_t)a->heads * (uint64_t)(tid + 1)) / (uint64_t)nt);
    const uint32_t t = a->t;
    const uint32_t qd = a->qd;
    const uint32_t pd = a->pd;
    const uint32_t qdim = a->heads * qd;
    const uint32_t pdim = a->heads * pd;
    const uint32_t ws = a->y_stride;

    for (uint32_t hh = h0; hh < h1; hh++) {
        float *out_h = a->wts + (size_t)hh * t * t;
        for (uint32_t i = 0u; i < t; i++) {
            const float *qi  = a->y + (size_t)i * ws + (size_t)hh * qd;
            const float *pqi = a->y + (size_t)i * ws + (size_t)(2u * qdim) + (size_t)hh * pd;
            float *row = out_h + (size_t)i * t;
            const uint32_t n0 = t - 1u - i;
            for (uint32_t j = 0u; j < t; j++) {
                const float *kj = a->y + (size_t)j * ws + (size_t)qdim + (size_t)hh * qd;
                const float *pj = a->p + (size_t)(n0 + j) * pdim + (size_t)hh * pd;
                float s = 0.0f;
#if defined(__aarch64__)
                float32x4_t acc = vdupq_n_f32(0.0f);
                uint32_t c = 0u;
                for (; c + 4u <= qd; c += 4u) acc = vmlaq_f32(acc, vld1q_f32(qi + c), vld1q_f32(kj + c));
                s = vaddvq_f32(acc);
                for (; c < qd; c++) s += qi[c] * kj[c];
#else
                for (uint32_t c = 0u; c < qd; c++) s += qi[c] * kj[c];
#endif
                for (uint32_t c = 0u; c < pd; c++) s += pqi[c] * pj[c];
                row[j] = s;
            }
            tinyasr_softmax_inplace(row, t);
        }
    }
}

/* Weighted sum: out[t, heads*d] = wts[heads, t, t] @ v[t, heads*d] */
typedef struct wv_par_ctx_s {
    const float *wts;
    const float *v;
    float       *out;
    uint32_t     t;
    uint32_t     heads;
    uint32_t     d;
    uint32_t     v_stride;
} wv_par_ctx_t;

static void tinyasr_wv_worker(void *arg, int tid, int nt) {
    const wv_par_ctx_t *p = (const wv_par_ctx_t *)arg;
    const uint32_t t = p->t;
    const uint32_t d = p->d;
    const uint32_t vs = p->v_stride;
    const uint32_t total_rows = p->heads * t;
    const uint32_t r0 = (uint32_t)(((uint64_t)total_rows * (uint64_t)tid) / (uint64_t)nt);
    const uint32_t r1 = (uint32_t)(((uint64_t)total_rows * (uint64_t)(tid + 1)) / (uint64_t)nt);

    for (uint32_t r = r0; r < r1; r++) {
        const uint32_t hh = r / t;
        const uint32_t i  = r % t;
        const float *wrow = p->wts + ((size_t)hh * t + i) * t;
        float *dst = p->out + (size_t)i * vs + (size_t)hh * d;
        memset(dst, 0, (size_t)d * sizeof(float));
        for (uint32_t j = 0u; j < t; j++) {
            const float w = wrow[j];
            if (w == 0.0f) continue;
            const float *vj = p->v + (size_t)j * vs + (size_t)hh * d;
#if defined(__aarch64__)
            float32x4_t vw = vdupq_n_f32(w);
            uint32_t c = 0u;
            for (; c + 4u <= d; c += 4u) {
                vst1q_f32(dst + c, vmlaq_f32(vld1q_f32(dst + c), vw, vld1q_f32(vj + c)));
            }
            for (; c < d; c++) dst[c] += w * vj[c];
#else
            for (uint32_t c = 0u; c < d; c++) dst[c] += w * vj[c];
#endif
        }
    }
}

/* ConvModule depthwise causal + edge-scaled chunkwise parallel over time rows */
typedef struct conv_dw_par_ctx_s {
    const tinyasr_conv_mod_t *cm;
    const float              *g_pad; /* [lp + t, dim] */
    float                    *yo;    /* [t, dim] */
    uint32_t                  t;
    uint32_t                  dim;
    uint32_t                  kernel;
    uint32_t                  lp;
    uint32_t                  half;
} conv_dw_par_ctx_t;

static void tinyasr_conv_dw_worker(void *arg, int tid, int nt) {
    const conv_dw_par_ctx_t *p = (const conv_dw_par_ctx_t *)arg;
    const uint32_t i0 = (uint32_t)(((uint64_t)p->t * (uint64_t)tid) / (uint64_t)nt);
    const uint32_t i1 = (uint32_t)(((uint64_t)p->t * (uint64_t)(tid + 1)) / (uint64_t)nt);
    const uint32_t t = p->t;
    const uint32_t d = p->dim;
    const uint32_t k = p->kernel;
    const uint32_t lp = p->lp;
    const uint32_t half = p->half;
    const float *g = p->g_pad + (size_t)lp * d;
    const tinyasr_conv_mod_t *cm = p->cm;

    float b_tmp[4096]; /* d <= 4096 validated on open -> ZERO heap alloc */
    for (uint32_t i = i0; i < i1; i++) {
        float *a = p->yo + (size_t)i * d;
        memcpy(a, cm->cb, (size_t)d * sizeof(float));
        for (uint32_t u = 0u; u < half; u++) {
            tinyasr_axpy(a, cm->cw + (size_t)u * d, p->g_pad + (size_t)(i + u) * d, d);
        }

        memcpy(b_tmp, cm->kb, (size_t)d * sizeof(float));
        const uint32_t u0 = (lp > i) ? (lp - i) : 0u;
        const uint32_t u1 = (t + lp - i < k) ? (t + lp - i) : k;
        for (uint32_t u = u0; u < u1; u++) {
            tinyasr_axpy(b_tmp, cm->kw + (size_t)u * d, g + (size_t)(i + u - lp) * d, d);
        }

        const float *le = NULL;
        const float *re = NULL;
        if (t < k) {
            le = cm->sc + (size_t)i * d;
            re = cm->sc + (size_t)(k + (k - t + i)) * d;
        } else {
            if (i < k) le = cm->sc + (size_t)i * d;
            if (i >= t - k) re = cm->sc + (size_t)(k + (i - (t - k))) * d;
        }
        if (!le && !re) {
            tinyasr_add_inplace(a, b_tmp, d);
        } else if (le && !re) {
            for (uint32_t c = 0u; c < d; c++) a[c] += b_tmp[c] * (1.0f + le[c]);
        } else if (!le && re) {
            for (uint32_t c = 0u; c < d; c++) a[c] += b_tmp[c] * (1.0f + re[c]);
        } else {
            for (uint32_t c = 0u; c < d; c++) a[c] += b_tmp[c] * (1.0f + le[c] + re[c]);
        }
        tinyasr_swoosh_r(a, d);
    }
}

static void tinyasr_add_ff(const tinyasr_lin_t *in_l, const tinyasr_lin_t *out_l,
                           float *x, uint32_t t, uint32_t dim, tinyasr_ws_t *ws, int nt) {
    tinyasr_lin_run(in_l, x, ws->ff_h, t, nt);
    tinyasr_swoosh_l(ws->ff_h, (size_t)t * in_l->N);
    tinyasr_lin_run(out_l, ws->ff_h, ws->mod_out, t, nt);
    tinyasr_add_inplace(x, ws->mod_out, (size_t)t * dim);
}

static void tinyasr_add_sa(const tinyasr_lin_t *in_l, const tinyasr_lin_t *out_l,
                           float *x, uint32_t t, uint32_t dim, uint32_t heads,
                           const float *wts, tinyasr_ws_t *ws, int nt) {
    const uint32_t vtot = in_l->N;
    const uint32_t vd = vtot / heads;
    tinyasr_lin_run(in_l, x, ws->sa_v, t, nt);
    wv_par_ctx_t wvc = { wts, ws->sa_v, ws->sa_o, t, heads, vd, vtot };
    int wt = (nt > 1 && heads * t >= 16u) ? nt : 1;
    if (wt > 1) q4_aud_parallel_for(tinyasr_wv_worker, &wvc, wt);
    else tinyasr_wv_worker(&wvc, 0, 1);
    tinyasr_lin_run(out_l, ws->sa_o, ws->mod_out, t, nt);
    tinyasr_add_inplace(x, ws->mod_out, (size_t)t * dim);
}

static void tinyasr_add_conv(const tinyasr_conv_mod_t *cm, float *x,
                             uint32_t t, uint32_t dim, uint32_t kernel, uint32_t half,
                             tinyasr_ws_t *ws, int nt) {
    const uint32_t lp = kernel / 2u;
    tinyasr_lin_run(&cm->in_proj, x, ws->conv_z, t, nt);
    memset(ws->conv_g, 0, (size_t)lp * dim * sizeof(float));
    float *g = ws->conv_g + (size_t)lp * dim;
    for (uint32_t i = 0u; i < t; i++) {
        const float *zr = ws->conv_z + (size_t)i * (2u * dim);
        float *gr = g + (size_t)i * dim;
        for (uint32_t c = 0u; c < dim; c++) {
            gr[c] = zr[c] * tinyasr_sigmoid(zr[dim + c]);
        }
    }
    conv_dw_par_ctx_t dwc = { cm, ws->conv_g, ws->conv_y, t, dim, kernel, lp, half };
    int wt = (nt > 1 && t >= 16u) ? nt : 1;
    if (wt > 1) q4_aud_parallel_for(tinyasr_conv_dw_worker, &dwc, wt);
    else tinyasr_conv_dw_worker(&dwc, 0, 1);

    tinyasr_lin_run(&cm->out_proj, ws->conv_y, ws->mod_out, t, nt);
    tinyasr_add_inplace(x, ws->mod_out, (size_t)t * dim);
}

static void tinyasr_run_layer(const tinyasr_stack_t *st, const tinyasr_layer_t *L,
                              float *x, uint32_t t, tinyasr_ws_t *ws, int nt) {
    const uint32_t dim = st->dim;
    const uint32_t np = 2u * t - 1u;
    memcpy(ws->layer_orig, x, (size_t)t * dim * sizeof(float));

    /* 1. Shared attention weights */
    tinyasr_lin_run(&L->aw_in, x, ws->aw_y, t, nt);
    tinyasr_lin_run(&L->aw_pos, ws->pe, ws->aw_p, np, nt);
    aw_par_ctx_t awc = { ws->aw_y, ws->aw_p, ws->aw_wts, t, st->heads, st->qd, st->pd, L->aw_in.N };
    int wt_aw = (nt > 1 && st->heads >= 2u && t >= 8u) ? nt : 1;
    if (wt_aw > (int)st->heads) wt_aw = (int)st->heads;
    if (wt_aw > 1) q4_aud_parallel_for(tinyasr_aw_head_worker, &awc, wt_aw);
    else tinyasr_aw_head_worker(&awc, 0, 1);

    /* 2. FF1 */
    tinyasr_add_ff(&L->ff1_in, &L->ff1_out, x, t, dim, ws, nt);

    /* 3. NonlinAttention (uses head 0 of aw_wts) */
    {
        const uint32_t hid = L->hid;
        tinyasr_lin_run(&L->nl_in, x, ws->nl_z, t, nt);
        for (uint32_t i = 0u; i < t; i++) {
            const float *zr = ws->nl_z + (size_t)i * (3u * hid);
            float *xr = ws->nl_xs + (size_t)i * hid;
            for (uint32_t c = 0u; c < hid; c++) xr[c] = zr[hid + c] * tanhf(zr[c]);
        }
        wv_par_ctx_t wvc = { ws->aw_wts, ws->nl_xs, ws->nl_o, t, 1u, hid, hid };
        int wt = (nt > 1 && t >= 16u) ? nt : 1;
        if (wt > 1) q4_aud_parallel_for(tinyasr_wv_worker, &wvc, wt);
        else tinyasr_wv_worker(&wvc, 0, 1);
        for (uint32_t i = 0u; i < t; i++) {
            const float *zr = ws->nl_z + (size_t)i * (3u * hid) + 2u * hid;
            float *orow = ws->nl_o + (size_t)i * hid;
            for (uint32_t c = 0u; c < hid; c++) orow[c] *= zr[c];
        }
        tinyasr_lin_run(&L->nl_out, ws->nl_o, ws->mod_out, t, nt);
        tinyasr_add_inplace(x, ws->mod_out, (size_t)t * dim);
    }

    /* 4. SelfAttn1 + Conv1 + FF2 + bypass_mid */
    tinyasr_add_sa(&L->sa1_in, &L->sa1_out, x, t, dim, st->heads, ws->aw_wts, ws, nt);
    tinyasr_add_conv(&L->c1, x, t, dim, st->kernel, st->half, ws, nt);
    tinyasr_add_ff(&L->ff2_in, &L->ff2_out, x, t, dim, ws, nt);
    tinyasr_bypass_inplace(ws->layer_orig, x, t, dim, L->bypm);

    /* 5. SelfAttn2 + Conv2 + FF3 + BiasNorm + bypass */
    tinyasr_add_sa(&L->sa2_in, &L->sa2_out, x, t, dim, st->heads, ws->aw_wts, ws, nt);
    tinyasr_add_conv(&L->c2, x, t, dim, st->kernel, st->half, ws, nt);
    tinyasr_add_ff(&L->ff3_in, &L->ff3_out, x, t, dim, ws, nt);
    tinyasr_biasnorm_inplace(x, t, dim, L->norm_b, L->norm_scale);
    tinyasr_bypass_inplace(ws->layer_orig, x, t, dim, L->byp);
}

static uint32_t tinyasr_downsample(const float *x, uint32_t t, uint32_t dim,
                                   const float *w, uint32_t ds, float *out) {
    if (t == 0u || dim == 0u || ds == 0u) return 0u;
    const uint32_t dt = (t + ds - 1u) / ds;
    memset(out, 0, (size_t)dt * dim * sizeof(float));
    for (uint32_t i = 0u; i < dt; i++) {
        float *dst = out + (size_t)i * dim;
        for (uint32_t k = 0u; k < ds; k++) {
            uint32_t s = i * ds + k;
            if (s >= t) s = t - 1u;
            const float wk = w[k];
            const float *src = x + (size_t)s * dim;
            for (uint32_t c = 0u; c < dim; c++) dst[c] += wk * src[c];
        }
    }
    return dt;
}

static int tinyasr_encode_chunk(const q4_asr_tinyasr_ctx_t *ctx, const float *pcm_16k,
                                size_t n_samples, uint32_t lang_idx,
                                float **out_enc, uint32_t *out_te) {
    *out_enc = NULL;
    *out_te = 0u;
    if (n_samples == 0u) return Q4_AUD_OK;

    const uint32_t n_frames = (uint32_t)((n_samples + (size_t)(TINYASR_HOP_LEN / 2u)) / TINYASR_HOP_LEN);
    if (n_frames < 16u) return Q4_AUD_OK;

    float *feats = (float *)tinyasr_calloc_checked((size_t)n_frames * TINYASR_MEL_BINS, sizeof(float));
    if (!feats) return Q4_AUD_ERR_OOM;

    fbank_par_ctx_t fbc = { &ctx->fbank, pcm_16k, n_samples, n_frames, feats };
    int wt_fb = (ctx->n_threads > 1 && n_frames >= 64u) ? ctx->n_threads : 1;
    if (wt_fb > 1) q4_aud_parallel_for(tinyasr_fbank_worker, &fbc, wt_fb);
    else tinyasr_fbank_worker(&fbc, 0, 1);

    float *emb = NULL;
    uint32_t tc = 0u;
    int rc = tinyasr_run_embed(ctx, feats, n_frames, lang_idx, &emb, &tc);
    free(feats);
    if (rc != Q4_AUD_OK) return rc;

    if (ctx->n_stacks == 0u || ctx->n_stacks > TINYASR_MAX_STACKS) {
        free(emb);
        return Q4_AUD_ERR_FORMAT;
    }

    tinyasr_ws_t ws;
    rc = tinyasr_ws_alloc(ctx, tc, &ws);
    if (rc != Q4_AUD_OK) { free(emb); return rc; }

    uint32_t cd = ctx->stacks[0].dim;
    memcpy(ws.cur, emb, (size_t)tc * cd * sizeof(float));
    free(emb);

    for (uint32_t s = 0u; s < ctx->n_stacks; s++) {
        const tinyasr_stack_t *st = &ctx->stacks[s];
        if (st->dim != cd) {
            memset(ws.nxt, 0, (size_t)tc * st->dim * sizeof(float));
            const uint32_t m = (st->dim < cd) ? st->dim : cd;
            for (uint32_t i = 0u; i < tc; i++) {
                memcpy(ws.nxt + (size_t)i * st->dim, ws.cur + (size_t)i * cd, (size_t)m * sizeof(float));
            }
            float *tmp = ws.cur; ws.cur = ws.nxt; ws.nxt = tmp;
            cd = st->dim;
        }

        if (st->ds == 1u) {
            tinyasr_rel_pe(tc, ctx->pos_dim, ws.pe);
            for (uint32_t li = 0u; li < st->n_layers; li++) {
                tinyasr_run_layer(st, &st->layers[li], ws.cur, tc, &ws, ctx->n_threads);
            }
        } else {
            memcpy(ws.stack_orig, ws.cur, (size_t)tc * st->dim * sizeof(float));
            const uint32_t dt = tinyasr_downsample(ws.cur, tc, st->dim, st->down_w, st->ds, ws.stack_y);
            tinyasr_rel_pe(dt, ctx->pos_dim, ws.pe);
            for (uint32_t li = 0u; li < st->n_layers; li++) {
                tinyasr_run_layer(st, &st->layers[li], ws.stack_y, dt, &ws, ctx->n_threads);
            }
            for (uint32_t i = 0u; i < tc; i++) {
                memcpy(ws.cur + (size_t)i * st->dim,
                       ws.stack_y + (size_t)(i / st->ds) * st->dim,
                       (size_t)st->dim * sizeof(float));
            }
            tinyasr_bypass_inplace(ws.stack_orig, ws.cur, tc, st->dim, st->combine);
        }
        memcpy(ws.outs[s], ws.cur, (size_t)tc * st->dim * sizeof(float));
    }

    /* Full-dim output combination across stacks (exact model.rs lines 1834-1853) */
    uint32_t piece_s[TINYASR_MAX_STACKS];
    uint32_t piece_a[TINYASR_MAX_STACKS];
    uint32_t piece_b[TINYASR_MAX_STACKS];
    uint32_t n_p = 0u;
    const uint32_t last = ctx->n_stacks - 1u;
    piece_s[n_p] = last;
    piece_a[n_p] = 0u;
    piece_b[n_p] = ctx->stacks[last].dim;
    uint32_t od = ctx->stacks[last].dim;
    n_p++;
    for (int i = (int)last - 1; i >= 0; i--) {
        uint32_t d = ctx->stacks[i].dim;
        if (d > od) {
            piece_s[n_p] = (uint32_t)i;
            piece_a[n_p] = od;
            piece_b[n_p] = d;
            od = d;
            n_p++;
        }
    }
    for (uint32_t i = 0u; i < tc; i++) {
        uint32_t off = 0u;
        for (uint32_t k = 0u; k < n_p; k++) {
            const float *src_stack = ws.outs[piece_s[k]];
            if (!src_stack) {
                tinyasr_ws_free(&ws);
                return Q4_AUD_ERR_FORMAT;
            }
            const uint32_t sd = ctx->stacks[piece_s[k]].dim;
            const uint32_t w = piece_b[k] - piece_a[k];
            memcpy(ws.full_enc + (size_t)i * od + off,
                   src_stack + (size_t)i * sd + piece_a[k],
                   (size_t)w * sizeof(float));
            off += w;
        }
    }

    const uint32_t te = (tc + ctx->out_ds - 1u) / ctx->out_ds;
    float *enc_out = (float *)tinyasr_calloc_checked((size_t)te * od, sizeof(float));
    if (!enc_out) { tinyasr_ws_free(&ws); return Q4_AUD_ERR_OOM; }
    (void)tinyasr_downsample(ws.full_enc, tc, od, ctx->out_down_w, ctx->out_ds, enc_out);
    tinyasr_ws_free(&ws);

    *out_enc = enc_out;
    *out_te = te;
    return Q4_AUD_OK;
}

/* =========================================================================
 * 9. Hybrid Stateless Conv + LSTM Decoder & TDT Greedy / Beam Decoder
 * ========================================================================= */

typedef struct tinyasr_token_s {
    uint32_t id;
    uint32_t frame;
    float    logp;
} tinyasr_token_t;

typedef struct tinyasr_dec_scratch_s {
    float *emb_rows; /* [context * dec_dim] */
    float *emb_one;  /* [dec_dim] */
    float *y;        /* [dec_dim] */
    float *lstm_g;   /* [4 * lstm_hidden] */
    float *lstm_r;   /* [4 * lstm_hidden] */
    float *lstm_p;   /* [dec_dim] */
    float *j_h;      /* [joiner_dim] */
    float *j_logit;  /* [vocab_size] */
    float *j_dur;    /* [n_durations] */
} tinyasr_dec_scratch_t;

static void tinyasr_dec_scratch_free(tinyasr_dec_scratch_t *ds) {
    if (!ds) return;
    free(ds->emb_rows);
    free(ds->emb_one);
    free(ds->y);
    free(ds->lstm_g);
    free(ds->lstm_r);
    free(ds->lstm_p);
    free(ds->j_h);
    free(ds->j_logit);
    free(ds->j_dur);
    memset(ds, 0, sizeof(*ds));
}

static int tinyasr_dec_scratch_alloc(const q4_asr_tinyasr_ctx_t *ctx, tinyasr_dec_scratch_t *ds) {
    memset(ds, 0, sizeof(*ds));
    const uint32_t H = ctx->has_lstm ? ctx->lstm_hidden : 1u;
    const uint32_t D = ctx->n_durations ? ctx->n_durations : 1u;
    ds->emb_rows = (float *)tinyasr_calloc_checked((size_t)ctx->context * ctx->dec_dim, sizeof(float));
    ds->emb_one  = (float *)tinyasr_calloc_checked(ctx->dec_dim, sizeof(float));
    ds->y        = (float *)tinyasr_calloc_checked(ctx->dec_dim, sizeof(float));
    ds->lstm_g   = (float *)tinyasr_calloc_checked((size_t)4u * H, sizeof(float));
    ds->lstm_r   = (float *)tinyasr_calloc_checked((size_t)4u * H, sizeof(float));
    ds->lstm_p   = (float *)tinyasr_calloc_checked(ctx->dec_dim, sizeof(float));
    ds->j_h      = (float *)tinyasr_calloc_checked(ctx->joiner_dim, sizeof(float));
    ds->j_logit  = (float *)tinyasr_calloc_checked(ctx->vocab_size, sizeof(float));
    ds->j_dur    = (float *)tinyasr_calloc_checked(D, sizeof(float));
    if (!ds->emb_rows || !ds->emb_one || !ds->y || !ds->lstm_g || !ds->lstm_r ||
        !ds->lstm_p || !ds->j_h || !ds->j_logit || !ds->j_dur) {
        tinyasr_dec_scratch_free(ds);
        return Q4_AUD_ERR_OOM;
    }
    return Q4_AUD_OK;
}

typedef struct tinyasr_dec_state_s {
    uint32_t ctx_toks[TINYASR_MAX_CONTEXT];
    float   *h;   /* [lstm_hidden] */
    float   *c;   /* [lstm_hidden] */
    float   *out; /* [joiner_dim] */
} tinyasr_dec_state_t;

static void tinyasr_dec_state_free(tinyasr_dec_state_t *st) {
    if (!st) return;
    free(st->h);
    free(st->c);
    free(st->out);
    memset(st, 0, sizeof(*st));
}

static int tinyasr_dec_state_alloc(const q4_asr_tinyasr_ctx_t *ctx, tinyasr_dec_state_t *st) {
    memset(st, 0, sizeof(*st));
    const uint32_t H = ctx->has_lstm ? ctx->lstm_hidden : 1u;
    st->h   = (float *)tinyasr_calloc_checked(H, sizeof(float));
    st->c   = (float *)tinyasr_calloc_checked(H, sizeof(float));
    st->out = (float *)tinyasr_calloc_checked(ctx->joiner_dim, sizeof(float));
    if (!st->h || !st->c || !st->out) {
        tinyasr_dec_state_free(st);
        return Q4_AUD_ERR_OOM;
    }
    return Q4_AUD_OK;
}

static void tinyasr_emb_row(const q4_asr_tinyasr_ctx_t *ctx, uint32_t tok_id, float *dst) {
    if (tok_id == TINYASR_NO_TOKEN || tok_id >= ctx->vocab_size) {
        memset(dst, 0, (size_t)ctx->dec_dim * sizeof(float));
        return;
    }
    (void)q4_aud_tensor_row_to_f32(ctx->file, ctx->dec_emb_te, tok_id, dst, ctx->dec_dim);
}

static void tinyasr_lstm_step(const q4_asr_tinyasr_ctx_t *ctx, const float *x_emb,
                              float *h, float *c, tinyasr_dec_scratch_t *ds) {
    const uint32_t H = ctx->lstm_hidden;
    tinyasr_lin_run(&ctx->lstm_ih, x_emb, ds->lstm_g, 1u, 1);
    tinyasr_lin_run(&ctx->lstm_hh, h,     ds->lstm_r, 1u, 1);
    tinyasr_add_inplace(ds->lstm_g, ds->lstm_r, (size_t)4u * H);
    for (uint32_t j = 0u; j < H; j++) {
        const float ig = tinyasr_sigmoid(ds->lstm_g[j]);
        const float fg = tinyasr_sigmoid(ds->lstm_g[H + j]);
        const float gg = tanhf(ds->lstm_g[2u * H + j]);
        const float og = tinyasr_sigmoid(ds->lstm_g[3u * H + j]);
        c[j] = fg * c[j] + ig * gg;
        h[j] = og * tanhf(c[j]);
    }
}

static void tinyasr_decoder_compute_out(const q4_asr_tinyasr_ctx_t *ctx,
                                        tinyasr_dec_state_t *st,
                                        uint32_t lang_idx,
                                        tinyasr_dec_scratch_t *ds) {
    const uint32_t d = ctx->dec_dim;
    const uint32_t c_len = ctx->context;
    for (uint32_t k = 0u; k < c_len; k++) {
        tinyasr_emb_row(ctx, st->ctx_toks[k], ds->emb_rows + (size_t)k * d);
    }
    const float *cw = ctx->dec_conv_w;
    for (uint32_t o = 0u; o < d; o++) {
        const uint32_t g4 = (o / 4u) * 4u;
        float acc = 0.0f;
        for (uint32_t ch = 0u; ch < 4u; ch++) {
            const float *w_oc = cw + ((size_t)o * 4u + ch) * c_len;
            for (uint32_t k = 0u; k < c_len; k++) {
                acc += w_oc[k] * ds->emb_rows[(size_t)k * d + g4 + ch];
            }
        }
        ds->y[o] = (acc > 0.0f) ? acc : 0.0f;
    }
    if (ctx->has_lstm) {
        tinyasr_lin_run(&ctx->lstm_proj, st->h, ds->lstm_p, 1u, 1);
        const float gate = ctx->lstm_gate;
        for (uint32_t o = 0u; o < d; o++) ds->y[o] += gate * ds->lstm_p[o];
    }
    if (ctx->has_lang_dec && ctx->lang_dec_w) {
        tinyasr_add_inplace(ds->y, ctx->lang_dec_w + (size_t)lang_idx * d, d);
    }
    tinyasr_lin_run(&ctx->join_dec, ds->y, st->out, 1u, 1);
}

static void tinyasr_dec_init(const q4_asr_tinyasr_ctx_t *ctx, tinyasr_dec_state_t *st,
                             uint32_t lang_idx, tinyasr_dec_scratch_t *ds) {
    if (ctx->context == 0u || ctx->context > TINYASR_MAX_CONTEXT) return;
    for (uint32_t k = 0u; k < ctx->context; k++) st->ctx_toks[k] = TINYASR_NO_TOKEN;
    st->ctx_toks[ctx->context - 1u] = ctx->blank_id;
    if (ctx->has_lstm) {
        memset(st->h, 0, (size_t)ctx->lstm_hidden * sizeof(float));
        memset(st->c, 0, (size_t)ctx->lstm_hidden * sizeof(float));
        /* Training runs LSTM over [blank] + labels */
        tinyasr_emb_row(ctx, ctx->blank_id, ds->emb_one);
        tinyasr_lstm_step(ctx, ds->emb_one, st->h, st->c, ds);
    }
    tinyasr_decoder_compute_out(ctx, st, lang_idx, ds);
}

static void tinyasr_dec_advance(const q4_asr_tinyasr_ctx_t *ctx, tinyasr_dec_state_t *st,
                                uint32_t tok_id, uint32_t lang_idx, tinyasr_dec_scratch_t *ds) {
    if (ctx->context == 0u || ctx->context > TINYASR_MAX_CONTEXT) return;
    for (uint32_t k = 0u; k + 1u < ctx->context; k++) {
        st->ctx_toks[k] = st->ctx_toks[k + 1u];
    }
    st->ctx_toks[ctx->context - 1u] = tok_id;
    if (ctx->has_lstm) {
        tinyasr_emb_row(ctx, tok_id, ds->emb_one);
        tinyasr_lstm_step(ctx, ds->emb_one, st->h, st->c, ds);
    }
    tinyasr_decoder_compute_out(ctx, st, lang_idx, ds);
}

/* Greedy TDT decoding (zero per-frame heap allocations; max <= 3 symbols/frame) */
static int tinyasr_decode_greedy(const q4_asr_tinyasr_ctx_t *ctx,
                                 const float *ep, uint32_t te, uint32_t lang_idx,
                                 tinyasr_dec_scratch_t *ds,
                                 tinyasr_token_t **out_toks, uint32_t *out_n) {
    *out_toks = NULL;
    *out_n = 0u;
    if (te == 0u) return Q4_AUD_OK;

    const uint32_t max_toks = te * TINYASR_MAX_SYM_PER_FRAME;
    tinyasr_token_t *toks = (tinyasr_token_t *)tinyasr_calloc_checked(max_toks, sizeof(*toks));
    if (!toks) return Q4_AUD_ERR_OOM;

    tinyasr_dec_state_t st;
    int rc = tinyasr_dec_state_alloc(ctx, &st);
    if (rc != Q4_AUD_OK) { free(toks); return rc; }
    tinyasr_dec_init(ctx, &st, lang_idx, ds);

    const uint32_t jd = ctx->joiner_dim;
    const uint32_t V  = ctx->vocab_size;
    const uint32_t D  = ctx->n_durations;
    uint32_t n_toks = 0u;
    uint32_t i = 0u;
    uint32_t run = 0u;

    while (i < te) {
        const float *ei = ep + (size_t)i * jd;
        for (uint32_t j = 0u; j < jd; j++) ds->j_h[j] = tanhf(ei[j] + st.out[j]);
        tinyasr_lin_run(&ctx->join_out, ds->j_h, ds->j_logit, 1u, 1);

        uint32_t best = 0u;
        float mx = ds->j_logit[0];
        for (uint32_t v = 1u; v < V; v++) {
            if (ds->j_logit[v] > mx) { mx = ds->j_logit[v]; best = v; }
        }

        uint32_t d_step = 1u;
        if (D > 0u) {
            tinyasr_lin_run(&ctx->join_dur, ds->j_h, ds->j_dur, 1u, 1);
            if (best == ctx->blank_id) {
                if (D >= 2u) {
                    uint32_t bd = 1u;
                    float md = ds->j_dur[1];
                    for (uint32_t k = 2u; k < D; k++) {
                        if (ds->j_dur[k] > md) { md = ds->j_dur[k]; bd = k; }
                    }
                    d_step = bd;
                } else {
                    d_step = 1u;
                }
                run = 0u;
            } else {
                uint32_t bd = 0u;
                float md = ds->j_dur[0];
                for (uint32_t k = 1u; k < D; k++) {
                    if (ds->j_dur[k] > md) { md = ds->j_dur[k]; bd = k; }
                }
                d_step = bd;
                float lse = tinyasr_log_sum_exp(ds->j_logit, V, mx);
                if (n_toks < max_toks) {
                    toks[n_toks].id    = best;
                    toks[n_toks].frame = i;
                    toks[n_toks].logp  = mx - lse;
                    n_toks++;
                }
                tinyasr_dec_advance(ctx, &st, best, lang_idx, ds);
                run = (d_step == 0u) ? (run + 1u) : 0u;
                if (run >= TINYASR_MAX_SYM_PER_FRAME) {
                    d_step = 1u;
                    run = 0u;
                }
            }
        } else {
            /* Standard RNN-T fallback if model has no TDT duration head */
            if (best == ctx->blank_id) {
                d_step = 1u;
                run = 0u;
            } else {
                float lse = tinyasr_log_sum_exp(ds->j_logit, V, mx);
                if (n_toks < max_toks) {
                    toks[n_toks].id    = best;
                    toks[n_toks].frame = i;
                    toks[n_toks].logp  = mx - lse;
                    n_toks++;
                }
                tinyasr_dec_advance(ctx, &st, best, lang_idx, ds);
                run++;
                if (run >= TINYASR_MAX_SYM_PER_FRAME) {
                    d_step = 1u;
                    run = 0u;
                } else {
                    d_step = 0u;
                }
            }
        }
        i += d_step;
    }

    tinyasr_dec_state_free(&st);
    *out_toks = toks;
    *out_n = n_toks;
    return Q4_AUD_OK;
}

/* Compact TDT beam=4 search with Aho-Corasick context biasing (#208) */
typedef struct tinyasr_hyp_s {
    tinyasr_dec_state_t dec;
    float               logp;
    tinyasr_token_t    *toks;
    uint32_t            n_toks;
    uint32_t            cap_toks;
    uint16_t            ac_state;
    bool                pending;
} tinyasr_hyp_t;

static void tinyasr_hyp_free(tinyasr_hyp_t *h) {
    if (!h) return;
    tinyasr_dec_state_free(&h->dec);
    free(h->toks);
    memset(h, 0, sizeof(*h));
}

static int tinyasr_hyp_clone(const q4_asr_tinyasr_ctx_t *ctx, const tinyasr_hyp_t *src, tinyasr_hyp_t *dst) {
    memset(dst, 0, sizeof(*dst));
    int rc = tinyasr_dec_state_alloc(ctx, &dst->dec);
    if (rc != Q4_AUD_OK) return rc;
    memcpy(dst->dec.ctx_toks, src->dec.ctx_toks, sizeof(dst->dec.ctx_toks));
    const uint32_t H = ctx->has_lstm ? ctx->lstm_hidden : 1u;
    memcpy(dst->dec.h, src->dec.h, (size_t)H * sizeof(float));
    memcpy(dst->dec.c, src->dec.c, (size_t)H * sizeof(float));
    memcpy(dst->dec.out, src->dec.out, (size_t)ctx->joiner_dim * sizeof(float));
    dst->logp     = src->logp;
    dst->ac_state = src->ac_state;
    dst->pending  = src->pending;
    if (src->n_toks > 0u) {
        dst->cap_toks = src->n_toks + 8u;
        dst->toks = (tinyasr_token_t *)malloc((size_t)dst->cap_toks * sizeof(tinyasr_token_t));
        if (!dst->toks) { tinyasr_hyp_free(dst); return Q4_AUD_ERR_OOM; }
        memcpy(dst->toks, src->toks, (size_t)src->n_toks * sizeof(tinyasr_token_t));
        dst->n_toks = src->n_toks;
    }
    return Q4_AUD_OK;
}

static int tinyasr_hyp_push_tok(tinyasr_hyp_t *h, tinyasr_token_t tk) {
    if (h->n_toks == h->cap_toks) {
        uint32_t ncap = (h->cap_toks == 0u) ? 16u : h->cap_toks * 2u;
        tinyasr_token_t *nt = (tinyasr_token_t *)realloc(h->toks, (size_t)ncap * sizeof(tinyasr_token_t));
        if (!nt) return Q4_AUD_ERR_OOM;
        h->toks = nt;
        h->cap_toks = ncap;
    }
    h->toks[h->n_toks++] = tk;
    return Q4_AUD_OK;
}

static bool tinyasr_hyp_same(const tinyasr_hyp_t *a, const tinyasr_hyp_t *b) {
    if (a->n_toks != b->n_toks) return false;
    for (uint32_t i = 0u; i < a->n_toks; i++) {
        if (a->toks[i].id != b->toks[i].id) return false;
    }
    return true;
}

typedef struct tinyasr_hyp_list_s {
    tinyasr_hyp_t *items;
    uint32_t       count;
    uint32_t       cap;
} tinyasr_hyp_list_t;

static void tinyasr_hlist_free(tinyasr_hyp_list_t *hl) {
    if (!hl) return;
    for (uint32_t i = 0u; i < hl->count; i++) tinyasr_hyp_free(&hl->items[i]);
    free(hl->items);
    memset(hl, 0, sizeof(*hl));
}

static int tinyasr_hlist_push_merge(tinyasr_hyp_list_t *hl, tinyasr_hyp_t *hy) {
    for (uint32_t i = 0u; i < hl->count; i++) {
        if (tinyasr_hyp_same(&hl->items[i], hy)) {
            float a = (hl->items[i].logp > hy->logp) ? hl->items[i].logp : hy->logp;
            float b = (hl->items[i].logp < hy->logp) ? hl->items[i].logp : hy->logp;
            hl->items[i].logp = a + logf(1.0f + expf(b - a));
            tinyasr_hyp_free(hy);
            return Q4_AUD_OK;
        }
    }
    if (hl->count == hl->cap) {
        uint32_t ncap = (hl->cap == 0u) ? 8u : hl->cap * 2u;
        tinyasr_hyp_t *ni = (tinyasr_hyp_t *)realloc(hl->items, (size_t)ncap * sizeof(tinyasr_hyp_t));
        if (!ni) { tinyasr_hyp_free(hy); return Q4_AUD_ERR_OOM; }
        hl->items = ni;
        hl->cap = ncap;
    }
    hl->items[hl->count++] = *hy;
    memset(hy, 0, sizeof(*hy));
    return Q4_AUD_OK;
}

static void tinyasr_hlist_prune(tinyasr_hyp_list_t *hl, uint32_t beam) {
    if (hl->count <= beam) return;
    for (uint32_t j = 0u; j < beam; j++) {
        uint32_t best = j;
        for (uint32_t m = j + 1u; m < hl->count; m++) {
            if (hl->items[m].logp > hl->items[best].logp) best = m;
        }
        if (best != j) {
            tinyasr_hyp_t tmp = hl->items[j];
            hl->items[j] = hl->items[best];
            hl->items[best] = tmp;
        }
    }
    for (uint32_t j = beam; j < hl->count; j++) tinyasr_hyp_free(&hl->items[j]);
    hl->count = beam;
}

static int tinyasr_decode_beam_tdt(const q4_asr_tinyasr_ctx_t *ctx,
                                   const float *ep, uint32_t te, uint32_t lang_idx,
                                   const tinyasr_ac_t *ac, tinyasr_dec_scratch_t *ds,
                                   tinyasr_token_t **out_toks, uint32_t *out_n) {
    *out_toks = NULL;
    *out_n = 0u;
    if (te == 0u) return Q4_AUD_OK;
    if (ctx->n_durations < 2u) {
        return tinyasr_decode_greedy(ctx, ep, te, lang_idx, ds, out_toks, out_n);
    }

    const uint32_t beam = TINYASR_BEAM_WIDTH;
    const uint32_t jd = ctx->joiner_dim;
    const uint32_t V  = ctx->vocab_size;
    const uint32_t D  = ctx->n_durations;

    tinyasr_hyp_list_t *buckets = (tinyasr_hyp_list_t *)tinyasr_calloc_checked(te, sizeof(*buckets));
    float *lt = (float *)tinyasr_calloc_checked(V, sizeof(float));
    float *ld = (float *)tinyasr_calloc_checked(D, sizeof(float));
    if (!buckets || !lt || !ld) {
        free(buckets); free(lt); free(ld);
        return Q4_AUD_ERR_OOM;
    }
    tinyasr_hyp_list_t done = { NULL, 0u, 0u };

    tinyasr_hyp_t init_hy;
    memset(&init_hy, 0, sizeof(init_hy));
    int rc = tinyasr_dec_state_alloc(ctx, &init_hy.dec);
    if (rc != Q4_AUD_OK) goto cleanup;
    tinyasr_dec_init(ctx, &init_hy.dec, lang_idx, ds);
    rc = tinyasr_hlist_push_merge(&buckets[0], &init_hy);
    if (rc != Q4_AUD_OK) goto cleanup;

    for (uint32_t i = 0u; i < te; i++) {
        tinyasr_hyp_list_t cur = buckets[i];
        buckets[i].items = NULL;
        buckets[i].count = 0u;
        buckets[i].cap   = 0u;

        for (uint32_t round = 0u; round <= TINYASR_MAX_SYM_PER_FRAME; round++) {
            if (cur.count == 0u) break;
            tinyasr_hlist_prune(&cur, beam);

            for (uint32_t hi = 0u; hi < cur.count; hi++) {
                if (cur.items[hi].pending && cur.items[hi].n_toks > 0u) {
                    uint32_t tid = cur.items[hi].toks[cur.items[hi].n_toks - 1u].id;
                    tinyasr_dec_advance(ctx, &cur.items[hi].dec, tid, lang_idx, ds);
                    cur.items[hi].pending = false;
                }
            }

            tinyasr_hyp_list_t stay = { NULL, 0u, 0u };
            const float *ei = ep + (size_t)i * jd;

            for (uint32_t hi = 0u; hi < cur.count; hi++) {
                const tinyasr_hyp_t *hy = &cur.items[hi];
                for (uint32_t j = 0u; j < jd; j++) ds->j_h[j] = tanhf(ei[j] + hy->dec.out[j]);
                tinyasr_lin_run(&ctx->join_out, ds->j_h, ds->j_logit, 1u, 1);
                tinyasr_lin_run(&ctx->join_dur, ds->j_h, ds->j_dur, 1u, 1);

                float mt = ds->j_logit[0];
                for (uint32_t v = 1u; v < V; v++) if (ds->j_logit[v] > mt) mt = ds->j_logit[v];
                float lse_t = tinyasr_log_sum_exp(ds->j_logit, V, mt);
                for (uint32_t v = 0u; v < V; v++) lt[v] = ds->j_logit[v] - lse_t;

                float md = ds->j_dur[0];
                for (uint32_t k = 1u; k < D; k++) if (ds->j_dur[k] > md) md = ds->j_dur[k];
                float lse_d = tinyasr_log_sum_exp(ds->j_dur, D, md);
                for (uint32_t k = 0u; k < D; k++) ld[k] = ds->j_dur[k] - lse_d;

                /* Top `beam` biased tokens */
                float    top_sc[TINYASR_BEAM_WIDTH];
                uint32_t top_id[TINYASR_BEAM_WIDTH];
                uint32_t n_top = 0u;
                for (uint32_t v = 0u; v < V; v++) {
                    float biased = lt[v];
                    if (ac && v != ctx->blank_id) {
                        float delta = 0.0f;
                        (void)tinyasr_ac_step(ac, hy->ac_state, v, &delta);
                        biased += delta;
                    }
                    if (n_top < beam || biased > top_sc[n_top - 1u]) {
                        uint32_t pos = n_top;
                        while (pos > 0u && biased > top_sc[pos - 1u]) pos--;
                        if (n_top < beam) n_top++;
                        for (uint32_t s = n_top - 1u; s > pos; s--) {
                            top_sc[s] = top_sc[s - 1u];
                            top_id[s] = top_id[s - 1u];
                        }
                        top_sc[pos] = biased;
                        top_id[pos] = v;
                    }
                }

                /* Top `beam` (token, duration) pairs */
                float    cand_sc[TINYASR_BEAM_WIDTH];
                uint32_t cand_id[TINYASR_BEAM_WIDTH];
                uint32_t cand_du[TINYASR_BEAM_WIDTH];
                uint32_t n_cand = 0u;
                for (uint32_t ti = 0u; ti < n_top; ti++) {
                    const uint32_t v = top_id[ti];
                    for (uint32_t d = 0u; d < D; d++) {
                        if (v == ctx->blank_id && d == 0u) continue;
                        float sc = hy->logp + top_sc[ti] + ld[d];
                        if (n_cand < beam || sc > cand_sc[n_cand - 1u]) {
                            uint32_t pos = n_cand;
                            while (pos > 0u && sc > cand_sc[pos - 1u]) pos--;
                            if (n_cand < beam) n_cand++;
                            for (uint32_t s = n_cand - 1u; s > pos; s--) {
                                cand_sc[s] = cand_sc[s - 1u];
                                cand_id[s] = cand_id[s - 1u];
                                cand_du[s] = cand_du[s - 1u];
                            }
                            cand_sc[pos] = sc;
                            cand_id[pos] = v;
                            cand_du[pos] = d;
                        }
                    }
                }

                for (uint32_t ci = 0u; ci < n_cand; ci++) {
                    const uint32_t v = cand_id[ci];
                    const uint32_t d = cand_du[ci];
                    tinyasr_hyp_t nh;
                    rc = tinyasr_hyp_clone(ctx, hy, &nh);
                    if (rc != Q4_AUD_OK) { tinyasr_hlist_free(&stay); tinyasr_hlist_free(&cur); goto cleanup; }
                    nh.logp = cand_sc[ci];
                    if (v != ctx->blank_id) {
                        if (ac) {
                            float unused_delta = 0.0f;
                            nh.ac_state = tinyasr_ac_step(ac, nh.ac_state, v, &unused_delta);
                        }
                        tinyasr_token_t tk = { v, i, lt[v] };
                        rc = tinyasr_hyp_push_tok(&nh, tk);
                        if (rc != Q4_AUD_OK) {
                            tinyasr_hyp_free(&nh);
                            tinyasr_hlist_free(&stay);
                            tinyasr_hlist_free(&cur);
                            goto cleanup;
                        }
                        nh.pending = true;
                    }
                    tinyasr_hyp_list_t *target = (d == 0u) ? &stay : ((i + d >= te) ? &done : &buckets[i + d]);
                    rc = tinyasr_hlist_push_merge(target, &nh);
                    if (rc != Q4_AUD_OK) { tinyasr_hlist_free(&stay); tinyasr_hlist_free(&cur); goto cleanup; }
                }
            }
            tinyasr_hlist_free(&cur);
            cur = stay;
        }

        /* Force any surviving zero-duration hypotheses forward by 1 frame */
        for (uint32_t hi = 0u; hi < cur.count; hi++) {
            tinyasr_hyp_t nh = cur.items[hi];
            memset(&cur.items[hi], 0, sizeof(nh));
            if (nh.pending && nh.n_toks > 0u) {
                tinyasr_dec_advance(ctx, &nh.dec, nh.toks[nh.n_toks - 1u].id, lang_idx, ds);
                nh.pending = false;
            }
            tinyasr_hyp_list_t *target = (i + 1u >= te) ? &done : &buckets[i + 1u];
            rc = tinyasr_hlist_push_merge(target, &nh);
            if (rc != Q4_AUD_OK) { tinyasr_hlist_free(&cur); goto cleanup; }
        }
        tinyasr_hlist_free(&cur);
    }

    if (ac) {
        for (uint32_t i = 0u; i < done.count; i++) {
            done.items[i].logp += tinyasr_ac_finalize(ac, done.items[i].ac_state);
        }
    }

    uint32_t best_idx = 0u;
    for (uint32_t i = 1u; i < done.count; i++) {
        if (done.items[i].logp > done.items[best_idx].logp) best_idx = i;
    }

    tinyasr_token_t *beam_toks = NULL;
    uint32_t beam_n = 0u;
    if (done.count > 0u && done.items[best_idx].n_toks > 0u) {
        beam_n = done.items[best_idx].n_toks;
        beam_toks = done.items[best_idx].toks;
        done.items[best_idx].toks = NULL;
        done.items[best_idx].n_toks = 0u;
    }

    /* lost_text safety fallback matching model.rs: keep greedy if beam lost >50% tokens */
    tinyasr_token_t *g_toks = NULL;
    uint32_t g_n = 0u;
    rc = tinyasr_decode_greedy(ctx, ep, te, lang_idx, ds, &g_toks, &g_n);
    if (rc == Q4_AUD_OK && beam_n * 2u < g_n) {
        free(beam_toks);
        *out_toks = g_toks;
        *out_n    = g_n;
    } else {
        free(g_toks);
        *out_toks = beam_toks;
        *out_n    = beam_n;
        rc = Q4_AUD_OK;
    }

cleanup:
    for (uint32_t i = 0u; i < te; i++) tinyasr_hlist_free(&buckets[i]);
    free(buckets);
    tinyasr_hlist_free(&done);
    free(lt);
    free(ld);
    return rc;
}

/* =========================================================================
 * 10. Piece -> Word & Monotonic Timestamp Assembly + Span-Pipeline Chunking
 * ========================================================================= */

typedef struct tinyasr_word_s {
    char    *text;
    uint32_t start_ms;
    uint32_t end_ms;
    float    conf_sum;
    uint32_t conf_cnt;
} tinyasr_word_t;

static void tinyasr_words_free(tinyasr_word_t *ws, uint32_t n) {
    if (!ws) return;
    for (uint32_t i = 0u; i < n; i++) free(ws[i].text);
    free(ws);
}

static bool tinyasr_starts_with_sp(const char *s) {
    return s && (uint8_t)s[0] == 0xE2u && (uint8_t)s[1] == 0x96u && (uint8_t)s[2] == 0x81u;
}

static int tinyasr_tokens_to_words(const q4_asr_tinyasr_ctx_t *ctx,
                                   const tinyasr_token_t *toks, uint32_t n_toks,
                                   int64_t time_bias_ms, uint32_t dur_ms,
                                   tinyasr_word_t **out_ws, uint32_t *out_n) {
    *out_ws = NULL;
    *out_n = 0u;
    if (!toks || n_toks == 0u) return Q4_AUD_OK;

    tinyasr_word_t *ws = (tinyasr_word_t *)tinyasr_calloc_checked(n_toks, sizeof(*ws));
    if (!ws) return Q4_AUD_ERR_OOM;
    uint32_t nw = 0u;
    bool pending_space = false;

    for (uint32_t i = 0u; i < n_toks; i++) {
        const uint32_t tid = toks[i].id;
        if (tid >= ctx->n_pieces) continue;
        const char *pc = ctx->pieces[tid];
        if (tinyasr_is_control_piece(pc)) continue;

        const bool has_sp = tinyasr_starts_with_sp(pc);
        const char *clean = has_sp ? (pc + 3) : pc;
        const size_t clen = strlen(clean);
        if (clen == 0u) {
            if (has_sp) pending_space = true;
            continue;
        }
        const bool new_word = has_sp || pending_space;
        pending_space = false;

        int64_t raw_ms = (int64_t)toks[i].frame * 40 + time_bias_ms;
        if (raw_ms < 0) raw_ms = 0;
        if ((uint64_t)raw_ms > (uint64_t)dur_ms) raw_ms = (int64_t)dur_ms;
        const uint32_t t_ms = (uint32_t)raw_ms;
        const float prob = expf(toks[i].logp);

        if (!new_word && nw > 0u) {
            tinyasr_word_t *last = &ws[nw - 1u];
            const size_t old_len = strlen(last->text);
            char *joined = (char *)realloc(last->text, old_len + clen + 1u);
            if (!joined) { tinyasr_words_free(ws, nw); return Q4_AUD_ERR_OOM; }
            memcpy(joined + old_len, clean, clen + 1u);
            last->text = joined;
            if (t_ms > last->end_ms) last->end_ms = t_ms;
            last->conf_sum += prob;
            last->conf_cnt += 1u;
        } else {
            char *cp = (char *)malloc(clen + 1u);
            if (!cp) { tinyasr_words_free(ws, nw); return Q4_AUD_ERR_OOM; }
            memcpy(cp, clean, clen + 1u);
            ws[nw].text     = cp;
            ws[nw].start_ms = t_ms;
            ws[nw].end_ms   = t_ms;
            ws[nw].conf_sum = prob;
            ws[nw].conf_cnt = 1u;
            nw++;
        }
    }

    *out_ws = ws;
    *out_n = nw;
    return Q4_AUD_OK;
}

static int tinyasr_transcribe_one_chunk(const q4_asr_tinyasr_ctx_t *ctx,
                                        const float *pcm_16k, size_t n_samples,
                                        uint32_t lang_idx, const tinyasr_ac_t *ac_opt,
                                        uint32_t chunk_start_ms, uint32_t total_dur_ms,
                                        tinyasr_word_t **out_ws, uint32_t *out_nw,
                                        uint32_t *out_ntoks) {
    *out_ws = NULL;
    *out_nw = 0u;
    *out_ntoks = 0u;
    if (n_samples == 0u) return Q4_AUD_OK;

    /* #189/#206 Digital silence guard per chunk */
    float peak = 0.0f;
    for (size_t i = 0u; i < n_samples; i++) {
        float a = fabsf(pcm_16k[i]);
        if (a > peak) peak = a;
    }
    if (peak < TINYASR_SILENCE_PEAK_THR) return Q4_AUD_OK;

    /* Pad 0.32 s lead + 0.80 s tail silence (matching session.rs compress()) */
    const size_t pad_n = (size_t)TINYASR_LEAD_PAD_SAMPLES + n_samples + (size_t)TINYASR_TAIL_PAD_SAMPLES;
    float *padded = (float *)tinyasr_calloc_checked(pad_n, sizeof(float));
    if (!padded) return Q4_AUD_ERR_OOM;
    memcpy(padded + TINYASR_LEAD_PAD_SAMPLES, pcm_16k, n_samples * sizeof(float));

    float *enc = NULL;
    uint32_t te = 0u;
    int rc = tinyasr_encode_chunk(ctx, padded, pad_n, lang_idx, &enc, &te);
    free(padded);
    if (rc != Q4_AUD_OK || te == 0u) {
        free(enc);
        return rc;
    }

    float *ep = (float *)tinyasr_calloc_checked((size_t)te * ctx->joiner_dim, sizeof(float));
    if (!ep) { free(enc); return Q4_AUD_ERR_OOM; }
    tinyasr_lin_run(&ctx->join_enc, enc, ep, te, ctx->n_threads);
    free(enc);

    tinyasr_dec_scratch_t ds;
    rc = tinyasr_dec_scratch_alloc(ctx, &ds);
    if (rc != Q4_AUD_OK) { free(ep); return rc; }

    tinyasr_token_t *toks = NULL;
    uint32_t n_toks = 0u;
    if (ac_opt && ac_opt->n_states > 1u) {
        rc = tinyasr_decode_beam_tdt(ctx, ep, te, lang_idx, ac_opt, &ds, &toks, &n_toks);
    } else {
        rc = tinyasr_decode_greedy(ctx, ep, te, lang_idx, &ds, &toks, &n_toks);
    }
    tinyasr_dec_scratch_free(&ds);
    free(ep);
    if (rc != Q4_AUD_OK) { free(toks); return rc; }

    const int64_t lead_ms = (int64_t)((TINYASR_LEAD_PAD_SAMPLES * 1000u) / TINYASR_SR);
    const int64_t bias_ms = (int64_t)chunk_start_ms - lead_ms;
    rc = tinyasr_tokens_to_words(ctx, toks, n_toks, bias_ms, total_dur_ms, out_ws, out_nw);
    free(toks);
    *out_ntoks = n_toks;
    return rc;
}

/* Quietest 80 ms window split finder for >30 s span-pipeline chunking */
static size_t tinyasr_find_quiet_split(const float *pcm, size_t lo, size_t hi) {
    const size_t win = 1280u; /* 80 ms @ 16 kHz */
    if (hi <= lo + win) return (lo + hi) / 2u;
    size_t best_pos = (lo + hi) / 2u;
    double best_e = DBL_MAX;
    for (size_t p = lo; p + win <= hi; p += 320u) {
        double e = 0.0;
        for (size_t k = 0u; k < win; k++) {
            double v = (double)pcm[p + k];
            e += v * v;
        }
        if (e < best_e) {
            best_e = e;
            best_pos = p + win / 2u;
        }
    }
    return best_pos;
}

static int tinyasr_finalize_result(const tinyasr_word_t *ws, uint32_t nw,
                                   uint32_t n_tokens, uint32_t dur_ms,
                                   const char *lang_code, double audio_sec,
                                   uint64_t t0_ns, q4_asr_result_t *out_res) {
    size_t txt_len = 0u;
    for (uint32_t i = 0u; i < nw; i++) {
        txt_len += strlen(ws[i].text) + (i > 0u ? 1u : 0u);
    }
    char *text = (char *)malloc(txt_len + 1u);
    if (!text) return Q4_AUD_ERR_OOM;

    size_t pos = 0u;
    for (uint32_t i = 0u; i < nw; i++) {
        if (i > 0u) text[pos++] = ' ';
        size_t wl = strlen(ws[i].text);
        memcpy(text + pos, ws[i].text, wl);
        pos += wl;
    }
    text[pos] = '\0';

    q4_asr_segment_t *segs = NULL;
    if (nw > 0u) {
        segs = (q4_asr_segment_t *)tinyasr_calloc_checked(nw, sizeof(*segs));
        if (!segs) { free(text); return Q4_AUD_ERR_OOM; }
        uint32_t prev_end = 0u;
        for (uint32_t i = 0u; i < nw; i++) {
            size_t wl = strlen(ws[i].text);
            segs[i].text = (char *)malloc(wl + 1u);
            if (!segs[i].text) {
                for (uint32_t k = 0u; k < i; k++) free(segs[k].text);
                free(segs);
                free(text);
                return Q4_AUD_ERR_OOM;
            }
            memcpy(segs[i].text, ws[i].text, wl + 1u);

            uint32_t st = ws[i].start_ms;
            uint32_t en = ws[i].end_ms + 40u;
            if (st < prev_end) st = prev_end;
            if (st > dur_ms) st = dur_ms;
            if (en < st) en = st;
            if (en > dur_ms) en = dur_ms;
            if (i + 1u < nw && ws[i + 1u].start_ms > st && en > ws[i + 1u].start_ms) {
                en = ws[i + 1u].start_ms;
            }
            segs[i].start_ms = st;
            segs[i].end_ms   = en;
            prev_end         = en;

            float conf = (ws[i].conf_cnt > 0u) ? (ws[i].conf_sum / (float)ws[i].conf_cnt) : 0.0f;
            if (!isfinite(conf) || conf < 0.0f) conf = 0.0f;
            if (conf > 1.0f) conf = 1.0f;
            segs[i].conf = conf;
        }
    }

    const double elapsed_ms = (double)(q4_aud_now_ns() - t0_ns) * 1e-6;
    out_res->text       = text;
    out_res->audio_sec  = audio_sec;
    out_res->elapsed_ms = elapsed_ms;
    out_res->rtf        = (audio_sec > 1e-6) ? ((elapsed_ms * 1e-3) / audio_sec) : 0.0;
    out_res->n_tokens   = n_tokens;
    out_res->segments   = segs;
    out_res->n_segments = nw;
    snprintf(out_res->language, sizeof(out_res->language), "%s", lang_code ? lang_code : "ar");
    return Q4_AUD_OK;
}

/* =========================================================================
 * 11. Public C11 API
 * ========================================================================= */

int q4_asr_tinyasr_open_from_file(q4_audio_file_t *f,
                                  int n_threads,
                                  q4_asr_tinyasr_ctx_t **out_ctx,
                                  char *err_buf,
                                  size_t err_cap) {
    if (out_ctx) *out_ctx = NULL;
    if (!f || !out_ctx) {
        tinyasr_set_err(err_buf, err_cap, "q4_asr_tinyasr_open: invalid arguments");
        return Q4_AUD_ERR_ARG;
    }

    if (f->hdr.model_kind != (uint32_t)Q4_AUD_MODEL_TINYASR) {
        tinyasr_set_err(err_buf, err_cap, "q4_asr_tinyasr_open: expected Q4_AUD_MODEL_TINYASR (11)");
        return Q4_AUD_ERR_FORMAT;
    }
    if (f->hdr.sample_rate != TINYASR_SR || f->hdr.n_mel_bins != TINYASR_MEL_BINS ||
        f->hdr.n_fft != TINYASR_FFT_LEN || f->hdr.hop_length != TINYASR_HOP_LEN) {
        tinyasr_set_err(err_buf, err_cap, "q4_asr_tinyasr_open: unexpected front-end DSP parameters");
        return Q4_AUD_ERR_FORMAT;
    }
    if (!f->meta_json || !f->vocab_buf || f->vocab_len < 2u) {
        tinyasr_set_err(err_buf, err_cap, "q4_asr_tinyasr_open: missing metadata JSON or vocab");
        return Q4_AUD_ERR_FORMAT;
    }

    q4_asr_tinyasr_ctx_t *ctx = (q4_asr_tinyasr_ctx_t *)calloc(1u, sizeof(*ctx));
    if (!ctx) {
        return Q4_AUD_ERR_OOM;
    }
    ctx->file      = f;
    ctx->n_threads = (n_threads > 0) ? n_threads : 4;
    if (pthread_mutex_init(&ctx->hotword_mu, NULL) == 0) {
        ctx->hotword_mu_init = true;
    }

    /* Parse and strictly bounds-check meta_json */
    const char *mj = f->meta_json;
    uint32_t has_lstm_u = 0u, has_ld_u = 0u;
    if (!q4_aud_meta_get_u32(mj, "n_stacks",    &ctx->n_stacks)    ||
        !q4_aud_meta_get_u32(mj, "pos_dim",     &ctx->pos_dim)     ||
        !q4_aud_meta_get_u32(mj, "dec_dim",     &ctx->dec_dim)     ||
        !q4_aud_meta_get_u32(mj, "joiner_dim",  &ctx->joiner_dim)  ||
        !q4_aud_meta_get_u32(mj, "vocab_size",  &ctx->vocab_size)  ||
        !q4_aud_meta_get_u32(mj, "context",     &ctx->context)     ||
        !q4_aud_meta_get_u32(mj, "n_langs",     &ctx->n_langs)     ||
        !q4_aud_meta_get_u32(mj, "enc_out_dim", &ctx->enc_out_dim) ||
        !q4_aud_meta_get_u32(mj, "out_ds",      &ctx->out_ds)) {
        tinyasr_set_err(err_buf, err_cap, "q4_asr_tinyasr_open: missing required meta_json fields");
        ctx->file = NULL;
        q4_asr_tinyasr_close(ctx);
        return Q4_AUD_ERR_FORMAT;
    }
    (void)q4_aud_meta_get_u32(mj, "blank_id",     &ctx->blank_id);
    (void)q4_aud_meta_get_u32(mj, "n_durations",  &ctx->n_durations);
    (void)q4_aud_meta_get_u32(mj, "has_lstm",     &has_lstm_u);
    (void)q4_aud_meta_get_u32(mj, "lstm_hidden",  &ctx->lstm_hidden);
    (void)q4_aud_meta_get_u32(mj, "has_lang_dec", &has_ld_u);
    ctx->has_lstm     = (has_lstm_u != 0u);
    ctx->has_lang_dec = (has_ld_u != 0u);

    if (ctx->n_stacks == 0u || ctx->n_stacks > TINYASR_MAX_STACKS ||
        ctx->pos_dim < 2u || (ctx->pos_dim & 1u) != 0u || ctx->pos_dim > 1024u ||
        ctx->dec_dim < 4u || (ctx->dec_dim % 4u) != 0u || ctx->dec_dim > 4096u ||
        ctx->joiner_dim < 4u || ctx->joiner_dim > 4096u ||
        ctx->vocab_size < 4u || ctx->vocab_size > TINYASR_MAX_VOCAB ||
        ctx->blank_id >= ctx->vocab_size ||
        ctx->context == 0u || ctx->context > TINYASR_MAX_CONTEXT ||
        ctx->n_langs == 0u || ctx->n_langs > TINYASR_MAX_LANGS ||
        ctx->enc_out_dim < 4u || ctx->enc_out_dim > 4096u ||
        ctx->out_ds == 0u || ctx->out_ds > TINYASR_MAX_DS ||
        ctx->n_durations == 1u || ctx->n_durations > TINYASR_MAX_DUR ||
        (ctx->has_lstm && (ctx->lstm_hidden == 0u || ctx->lstm_hidden > 4096u))) {
        tinyasr_set_err(err_buf, err_cap, "q4_asr_tinyasr_open: out-of-range architecture dimensions");
        ctx->file = NULL;
        q4_asr_tinyasr_close(ctx);
        return Q4_AUD_ERR_FORMAT;
    }

    for (uint32_t k = 0u; k < ctx->n_langs; k++) {
        char lkey[32];
        snprintf(lkey, sizeof(lkey), "lang.%u", k);
        if (!q4_aud_meta_get_str(mj, lkey, ctx->langs[k], sizeof(ctx->langs[k]))) {
            snprintf(ctx->langs[k], sizeof(ctx->langs[k]), "ar");
        }
    }

    int rc = tinyasr_fbank_init(&ctx->fbank);
    if (rc != Q4_AUD_OK) {
        ctx->file = NULL;
        q4_asr_tinyasr_close(ctx);
        return rc;
    }

    rc = tinyasr_parse_vocab_json(f->vocab_buf, f->vocab_len, ctx->vocab_size,
                                  &ctx->pieces, &ctx->n_pieces);
    if (rc != Q4_AUD_OK) {
        tinyasr_set_err(err_buf, err_cap, "q4_asr_tinyasr_open: invalid vocab JSON");
        ctx->file = NULL;
        q4_asr_tinyasr_close(ctx);
        return rc;
    }

    /* Front-end embed tensors */
    uint32_t d0 = 0u;
    if (!q4_aud_meta_get_u32(mj, "s0.dim", &d0) || d0 < 4u || d0 > 4096u) {
        tinyasr_set_err(err_buf, err_cap, "q4_asr_tinyasr_open: invalid s0.dim");
        ctx->file = NULL;
        q4_asr_tinyasr_close(ctx);
        return Q4_AUD_ERR_FORMAT;
    }
    if (tinyasr_get_lin(ctx, "emb.c0.w", "emb.c0.b", 8u, 9u, &ctx->emb_c0, err_buf, err_cap) != Q4_AUD_OK ||
        tinyasr_get_lin(ctx, "emb.c1.w", "emb.c1.b", 32u, 72u, &ctx->emb_c1, err_buf, err_cap) != Q4_AUD_OK ||
        tinyasr_get_lin(ctx, "emb.c2.w", "emb.c2.b", TINYASR_C3, 288u, &ctx->emb_c2, err_buf, err_cap) != Q4_AUD_OK ||
        tinyasr_get_lin(ctx, "emb.cn.pw1.w", "emb.cn.pw1.b", 0u, TINYASR_C3, &ctx->emb_cn_pw1, err_buf, err_cap) != Q4_AUD_OK ||
        ctx->emb_cn_pw1.N == 0u || ctx->emb_cn_pw1.N > 16384u ||
        tinyasr_get_lin(ctx, "emb.cn.pw2.w", "emb.cn.pw2.b", TINYASR_C3, ctx->emb_cn_pw1.N, &ctx->emb_cn_pw2, err_buf, err_cap) != Q4_AUD_OK ||
        tinyasr_get_lin(ctx, "emb.out.w", "emb.out.b", d0, TINYASR_FW * TINYASR_C3, &ctx->emb_out, err_buf, err_cap) != Q4_AUD_OK) {
        ctx->file = NULL;
        q4_asr_tinyasr_close(ctx);
        return Q4_AUD_ERR_FORMAT;
    }
    ctx->emb_cn_dw_w = tinyasr_get_f32(ctx, "emb.cn.dw.w", (size_t)49u * TINYASR_C3, err_buf, err_cap);
    ctx->emb_cn_dw_b = tinyasr_get_f32(ctx, "emb.cn.dw.b", (size_t)TINYASR_C3, err_buf, err_cap);
    ctx->emb_norm_b  = tinyasr_get_f32(ctx, "emb.norm.b",  (size_t)d0, err_buf, err_cap);
    const float *emb_ls = tinyasr_get_f32(ctx, "emb.norm.ls", 1u, err_buf, err_cap);
    ctx->lang_enc_w  = tinyasr_get_f32(ctx, "lang.enc.w",  (size_t)ctx->n_langs * d0, err_buf, err_cap);
    if (!ctx->emb_cn_dw_w || !ctx->emb_cn_dw_b || !ctx->emb_norm_b || !emb_ls || !ctx->lang_enc_w) {
        ctx->file = NULL;
        q4_asr_tinyasr_close(ctx);
        return Q4_AUD_ERR_FORMAT;
    }
    ctx->emb_norm_scale = expf(emb_ls[0]);

    /* Zipformer2 stacks & layers */
    uint32_t max_stack_dim = 0u;
    for (uint32_t s = 0u; s < ctx->n_stacks; s++) {
        tinyasr_stack_t *st = &ctx->stacks[s];
        char kbuf[64];
        snprintf(kbuf, sizeof(kbuf), "s%u.layers", s); if (!q4_aud_meta_get_u32(mj, kbuf, &st->n_layers)) goto bad_cfg;
        snprintf(kbuf, sizeof(kbuf), "s%u.dim",    s); if (!q4_aud_meta_get_u32(mj, kbuf, &st->dim))      goto bad_cfg;
        snprintf(kbuf, sizeof(kbuf), "s%u.ds",     s); if (!q4_aud_meta_get_u32(mj, kbuf, &st->ds))       goto bad_cfg;
        snprintf(kbuf, sizeof(kbuf), "s%u.heads",  s); if (!q4_aud_meta_get_u32(mj, kbuf, &st->heads))    goto bad_cfg;
        snprintf(kbuf, sizeof(kbuf), "s%u.qd",     s); if (!q4_aud_meta_get_u32(mj, kbuf, &st->qd))       goto bad_cfg;
        snprintf(kbuf, sizeof(kbuf), "s%u.pd",     s); if (!q4_aud_meta_get_u32(mj, kbuf, &st->pd))       goto bad_cfg;
        snprintf(kbuf, sizeof(kbuf), "s%u.kernel", s); if (!q4_aud_meta_get_u32(mj, kbuf, &st->kernel))   goto bad_cfg;

        if (st->n_layers == 0u || st->n_layers > TINYASR_MAX_LAYERS ||
            st->dim < 4u || st->dim > 4096u ||
            st->ds == 0u || st->ds > TINYASR_MAX_DS ||
            st->heads == 0u || st->heads > 64u ||
            st->qd == 0u || st->qd > 512u ||
            st->pd == 0u || st->pd > 512u ||
            st->kernel == 0u || (st->kernel & 1u) == 0u || st->kernel > 255u) {
            goto bad_cfg;
        }
        st->half = st->kernel / 2u + 1u;
        if (st->dim > max_stack_dim) max_stack_dim = st->dim;

        if (st->ds > 1u) {
            snprintf(kbuf, sizeof(kbuf), "enc.s%u.down.b", s);
            const float *db = tinyasr_get_f32(ctx, kbuf, st->ds, err_buf, err_cap);
            if (!db) { ctx->file = NULL; q4_asr_tinyasr_close(ctx); return Q4_AUD_ERR_FORMAT; }
            memcpy(st->down_w, db, (size_t)st->ds * sizeof(float));
            tinyasr_softmax_inplace(st->down_w, st->ds);

            snprintf(kbuf, sizeof(kbuf), "enc.s%u.comb", s);
            st->combine = tinyasr_get_f32(ctx, kbuf, st->dim, err_buf, err_cap);
            if (!st->combine) { ctx->file = NULL; q4_asr_tinyasr_close(ctx); return Q4_AUD_ERR_FORMAT; }
        }

        st->layers = (tinyasr_layer_t *)tinyasr_calloc_checked(st->n_layers, sizeof(tinyasr_layer_t));
        if (!st->layers) { ctx->file = NULL; q4_asr_tinyasr_close(ctx); return Q4_AUD_ERR_OOM; }

        const uint32_t dim = st->dim;
        const uint32_t hid = (3u * dim) / 4u;
        const uint32_t aw_out = 2u * st->heads * st->qd + st->heads * st->pd;

        for (uint32_t li = 0u; li < st->n_layers; li++) {
            tinyasr_layer_t *L = &st->layers[li];
            L->hid = hid;
            char p[40], nw[64], nb[64];
            snprintf(p, sizeof(p), "enc.s%u.l%u", s, li);

            snprintf(nw, sizeof(nw), "%s.aw.in.w", p); snprintf(nb, sizeof(nb), "%s.aw.in.b", p);
            if (tinyasr_get_lin(ctx, nw, nb, aw_out, dim, &L->aw_in, err_buf, err_cap) != Q4_AUD_OK) goto bad_tensor;
            snprintf(nw, sizeof(nw), "%s.aw.pos.w", p);
            if (tinyasr_get_lin(ctx, nw, NULL, st->heads * st->pd, ctx->pos_dim, &L->aw_pos, err_buf, err_cap) != Q4_AUD_OK) goto bad_tensor;

            snprintf(nw, sizeof(nw), "%s.ff1.in.w", p); snprintf(nb, sizeof(nb), "%s.ff1.in.b", p);
            if (tinyasr_get_lin(ctx, nw, nb, 0u, dim, &L->ff1_in, err_buf, err_cap) != Q4_AUD_OK || L->ff1_in.N > 16384u) goto bad_tensor;
            snprintf(nw, sizeof(nw), "%s.ff1.out.w", p); snprintf(nb, sizeof(nb), "%s.ff1.out.b", p);
            if (tinyasr_get_lin(ctx, nw, nb, dim, L->ff1_in.N, &L->ff1_out, err_buf, err_cap) != Q4_AUD_OK) goto bad_tensor;

            snprintf(nw, sizeof(nw), "%s.ff2.in.w", p); snprintf(nb, sizeof(nb), "%s.ff2.in.b", p);
            if (tinyasr_get_lin(ctx, nw, nb, 0u, dim, &L->ff2_in, err_buf, err_cap) != Q4_AUD_OK || L->ff2_in.N > 16384u) goto bad_tensor;
            snprintf(nw, sizeof(nw), "%s.ff2.out.w", p); snprintf(nb, sizeof(nb), "%s.ff2.out.b", p);
            if (tinyasr_get_lin(ctx, nw, nb, dim, L->ff2_in.N, &L->ff2_out, err_buf, err_cap) != Q4_AUD_OK) goto bad_tensor;

            snprintf(nw, sizeof(nw), "%s.ff3.in.w", p); snprintf(nb, sizeof(nb), "%s.ff3.in.b", p);
            if (tinyasr_get_lin(ctx, nw, nb, 0u, dim, &L->ff3_in, err_buf, err_cap) != Q4_AUD_OK || L->ff3_in.N > 16384u) goto bad_tensor;
            snprintf(nw, sizeof(nw), "%s.ff3.out.w", p); snprintf(nb, sizeof(nb), "%s.ff3.out.b", p);
            if (tinyasr_get_lin(ctx, nw, nb, dim, L->ff3_in.N, &L->ff3_out, err_buf, err_cap) != Q4_AUD_OK) goto bad_tensor;

            snprintf(nw, sizeof(nw), "%s.nl.in.w", p); snprintf(nb, sizeof(nb), "%s.nl.in.b", p);
            if (tinyasr_get_lin(ctx, nw, nb, 3u * hid, dim, &L->nl_in, err_buf, err_cap) != Q4_AUD_OK) goto bad_tensor;
            snprintf(nw, sizeof(nw), "%s.nl.out.w", p); snprintf(nb, sizeof(nb), "%s.nl.out.b", p);
            if (tinyasr_get_lin(ctx, nw, nb, dim, hid, &L->nl_out, err_buf, err_cap) != Q4_AUD_OK) goto bad_tensor;

            snprintf(nw, sizeof(nw), "%s.sa1.in.w", p); snprintf(nb, sizeof(nb), "%s.sa1.in.b", p);
            if (tinyasr_get_lin(ctx, nw, nb, 0u, dim, &L->sa1_in, err_buf, err_cap) != Q4_AUD_OK || L->sa1_in.N > 16384u) goto bad_tensor;
            if ((L->sa1_in.N % st->heads) != 0u) goto bad_tensor;
            L->sa1_vdim = L->sa1_in.N;
            snprintf(nw, sizeof(nw), "%s.sa1.out.w", p); snprintf(nb, sizeof(nb), "%s.sa1.out.b", p);
            if (tinyasr_get_lin(ctx, nw, nb, dim, L->sa1_vdim, &L->sa1_out, err_buf, err_cap) != Q4_AUD_OK) goto bad_tensor;

            snprintf(nw, sizeof(nw), "%s.sa2.in.w", p); snprintf(nb, sizeof(nb), "%s.sa2.in.b", p);
            if (tinyasr_get_lin(ctx, nw, nb, 0u, dim, &L->sa2_in, err_buf, err_cap) != Q4_AUD_OK || L->sa2_in.N > 16384u) goto bad_tensor;
            if ((L->sa2_in.N % st->heads) != 0u) goto bad_tensor;
            L->sa2_vdim = L->sa2_in.N;
            snprintf(nw, sizeof(nw), "%s.sa2.out.w", p); snprintf(nb, sizeof(nb), "%s.sa2.out.b", p);
            if (tinyasr_get_lin(ctx, nw, nb, dim, L->sa2_vdim, &L->sa2_out, err_buf, err_cap) != Q4_AUD_OK) goto bad_tensor;

            for (int ci = 1; ci <= 2; ci++) {
                tinyasr_conv_mod_t *cm = (ci == 1) ? &L->c1 : &L->c2;
                snprintf(nw, sizeof(nw), "%s.c%d.in.w", p, ci); snprintf(nb, sizeof(nb), "%s.c%d.in.b", p, ci);
                if (tinyasr_get_lin(ctx, nw, nb, 2u * dim, dim, &cm->in_proj, err_buf, err_cap) != Q4_AUD_OK) goto bad_tensor;
                snprintf(nw, sizeof(nw), "%s.c%d.out.w", p, ci); snprintf(nb, sizeof(nb), "%s.c%d.out.b", p, ci);
                if (tinyasr_get_lin(ctx, nw, nb, dim, dim, &cm->out_proj, err_buf, err_cap) != Q4_AUD_OK) goto bad_tensor;
                snprintf(nw, sizeof(nw), "%s.c%d.cw", p, ci); cm->cw = tinyasr_get_f32(ctx, nw, (size_t)st->half * dim, err_buf, err_cap);
                snprintf(nw, sizeof(nw), "%s.c%d.cb", p, ci); cm->cb = tinyasr_get_f32(ctx, nw, dim, err_buf, err_cap);
                snprintf(nw, sizeof(nw), "%s.c%d.kw", p, ci); cm->kw = tinyasr_get_f32(ctx, nw, (size_t)st->kernel * dim, err_buf, err_cap);
                snprintf(nw, sizeof(nw), "%s.c%d.kb", p, ci); cm->kb = tinyasr_get_f32(ctx, nw, dim, err_buf, err_cap);
                snprintf(nw, sizeof(nw), "%s.c%d.sc", p, ci); cm->sc = tinyasr_get_f32(ctx, nw, (size_t)2u * st->kernel * dim, err_buf, err_cap);
                if (!cm->cw || !cm->cb || !cm->kw || !cm->kb || !cm->sc) goto bad_tensor;
            }

            snprintf(nw, sizeof(nw), "%s.norm.b", p);  L->norm_b = tinyasr_get_f32(ctx, nw, dim, err_buf, err_cap);
            snprintf(nw, sizeof(nw), "%s.norm.ls", p);
            const float *nls = tinyasr_get_f32(ctx, nw, 1u, err_buf, err_cap);
            snprintf(nw, sizeof(nw), "%s.byp", p);     L->byp    = tinyasr_get_f32(ctx, nw, dim, err_buf, err_cap);
            snprintf(nw, sizeof(nw), "%s.bypm", p);    L->bypm   = tinyasr_get_f32(ctx, nw, dim, err_buf, err_cap);
            if (!L->norm_b || !nls || !L->byp || !L->bypm) goto bad_tensor;
            L->norm_scale = expf(nls[0]);
        }
    }

    if (max_stack_dim != ctx->enc_out_dim) {
        tinyasr_set_err(err_buf, err_cap, "q4_asr_tinyasr_open: enc_out_dim mismatch with max stack dim");
        ctx->file = NULL;
        q4_asr_tinyasr_close(ctx);
        return Q4_AUD_ERR_FORMAT;
    }

    const float *out_db = tinyasr_get_f32(ctx, "enc.out_down.b", ctx->out_ds, err_buf, err_cap);
    if (!out_db) goto bad_tensor;
    memcpy(ctx->out_down_w, out_db, (size_t)ctx->out_ds * sizeof(float));
    tinyasr_softmax_inplace(ctx->out_down_w, ctx->out_ds);

    /* Decoder & Joiner */
    ctx->dec_emb_te = q4_aud_find_tensor(f, "dec.emb.w");
    if (!ctx->dec_emb_te || ctx->dec_emb_te->n_dims != 2u ||
        ctx->dec_emb_te->dims[0] != ctx->vocab_size || ctx->dec_emb_te->dims[1] != ctx->dec_dim) {
        tinyasr_set_err(err_buf, err_cap, "q4_asr_tinyasr_open: missing/bad dec.emb.w");
        ctx->file = NULL;
        q4_asr_tinyasr_close(ctx);
        return Q4_AUD_ERR_FORMAT;
    }
    ctx->dec_conv_w = tinyasr_get_f32(ctx, "dec.conv.w", (size_t)ctx->dec_dim * 4u * ctx->context, err_buf, err_cap);
    if (!ctx->dec_conv_w) goto bad_tensor;

    if (ctx->has_lstm) {
        if (tinyasr_get_lin(ctx, "dec.lstm.ih.w", "dec.lstm.b", 4u * ctx->lstm_hidden, ctx->dec_dim, &ctx->lstm_ih, err_buf, err_cap) != Q4_AUD_OK ||
            tinyasr_get_lin(ctx, "dec.lstm.hh.w", NULL, 4u * ctx->lstm_hidden, ctx->lstm_hidden, &ctx->lstm_hh, err_buf, err_cap) != Q4_AUD_OK ||
            tinyasr_get_lin(ctx, "dec.lstm.proj.w", NULL, ctx->dec_dim, ctx->lstm_hidden, &ctx->lstm_proj, err_buf, err_cap) != Q4_AUD_OK) {
            goto bad_tensor;
        }
        const float *lg = tinyasr_get_f32(ctx, "dec.lstm.gate", 1u, err_buf, err_cap);
        if (!lg) goto bad_tensor;
        ctx->lstm_gate = lg[0];
    }

    if (ctx->has_lang_dec) {
        ctx->lang_dec_w = tinyasr_get_f32(ctx, "lang.dec.w", (size_t)ctx->n_langs * ctx->dec_dim, err_buf, err_cap);
        if (!ctx->lang_dec_w) goto bad_tensor;
    }

    if (tinyasr_get_lin(ctx, "join.enc.w", "join.enc.b", ctx->joiner_dim, ctx->enc_out_dim, &ctx->join_enc, err_buf, err_cap) != Q4_AUD_OK ||
        tinyasr_get_lin(ctx, "join.dec.w", "join.dec.b", ctx->joiner_dim, ctx->dec_dim, &ctx->join_dec, err_buf, err_cap) != Q4_AUD_OK ||
        tinyasr_get_lin(ctx, "join.out.w", "join.out.b", ctx->vocab_size, ctx->joiner_dim, &ctx->join_out, err_buf, err_cap) != Q4_AUD_OK) {
        goto bad_tensor;
    }
    if (ctx->n_durations > 0u) {
        if (tinyasr_get_lin(ctx, "join.dur.w", "join.dur.b", ctx->n_durations, ctx->joiner_dim, &ctx->join_dur, err_buf, err_cap) != Q4_AUD_OK) {
            goto bad_tensor;
        }
    }

    *out_ctx = ctx;
    return Q4_AUD_OK;

bad_cfg:
    tinyasr_set_err(err_buf, err_cap, "q4_asr_tinyasr_open: invalid stack geometry in meta_json");
bad_tensor:
    ctx->file = NULL;
    q4_asr_tinyasr_close(ctx);
    return Q4_AUD_ERR_FORMAT;
}

int q4_asr_tinyasr_open(const char *q4aud_path,
                        bool verify_sha256,
                        int n_threads,
                        q4_asr_tinyasr_ctx_t **out_ctx,
                        char *err_buf,
                        size_t err_cap) {
    if (out_ctx) *out_ctx = NULL;
    if (!q4aud_path || !out_ctx) {
        tinyasr_set_err(err_buf, err_cap, "q4_asr_tinyasr_open: invalid arguments");
        return Q4_AUD_ERR_ARG;
    }

    q4_audio_file_t *f = NULL;
    int rc = q4_aud_file_open(q4aud_path, verify_sha256, &f, err_buf, err_cap);
    if (rc != Q4_AUD_OK) return rc;

    rc = q4_asr_tinyasr_open_from_file(f, n_threads, out_ctx, err_buf, err_cap);
    if (rc != Q4_AUD_OK) {
        q4_aud_file_close(f);
    }
    return rc;
}

void q4_asr_tinyasr_close(q4_asr_tinyasr_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->hotword_mu_init) {
        (void)pthread_mutex_lock(&ctx->hotword_mu);
        tinyasr_ac_free(ctx->hotword_ac);
        ctx->hotword_ac = NULL;
        (void)pthread_mutex_unlock(&ctx->hotword_mu);
        (void)pthread_mutex_destroy(&ctx->hotword_mu);
        ctx->hotword_mu_init = false;
    } else {
        tinyasr_ac_free(ctx->hotword_ac);
        ctx->hotword_ac = NULL;
    }
    tinyasr_fbank_free(&ctx->fbank);
    for (uint32_t s = 0u; s < TINYASR_MAX_STACKS; s++) {
        free(ctx->stacks[s].layers);
        ctx->stacks[s].layers = NULL;
    }
    if (ctx->pieces) {
        for (uint32_t i = 0u; i < ctx->n_pieces; i++) free(ctx->pieces[i]);
        free(ctx->pieces);
        ctx->pieces = NULL;
    }
    for (size_t i = 0u; i < ctx->owned_f32.count; i++) free(ctx->owned_f32.ptrs[i]);
    free(ctx->owned_f32.ptrs);
    if (ctx->file) {
        q4_aud_file_close(ctx->file);
        ctx->file = NULL;
    }
    free(ctx);
}

int q4_asr_tinyasr_set_hotwords(q4_asr_tinyasr_ctx_t *ctx,
                                const char *hotwords_csv_opt,
                                float boost_score) {
    if (!ctx) return Q4_AUD_ERR_ARG;
    tinyasr_ac_t *new_ac = NULL;
    if (hotwords_csv_opt && hotwords_csv_opt[0]) {
        int rc = tinyasr_ac_build(ctx->pieces, ctx->n_pieces, hotwords_csv_opt, boost_score, &new_ac);
        if (rc != Q4_AUD_OK) return rc;
    }
    if (ctx->hotword_mu_init) (void)pthread_mutex_lock(&ctx->hotword_mu);
    tinyasr_ac_t *old_ac = ctx->hotword_ac;
    ctx->hotword_ac = new_ac;
    if (ctx->hotword_mu_init) (void)pthread_mutex_unlock(&ctx->hotword_mu);
    tinyasr_ac_free(old_ac);
    return Q4_AUD_OK;
}

int q4_asr_tinyasr_transcribe_f32(q4_asr_tinyasr_ctx_t *ctx,
                                  const float *pcm,
                                  size_t n_samples,
                                  uint32_t sample_rate,
                                  const char *lang_hint_opt,
                                  q4_asr_result_t *out_res) {
    if (!ctx || !out_res) return Q4_AUD_ERR_ARG;
    memset(out_res, 0, sizeof(*out_res));
    if (sample_rate == 0u || sample_rate > 384000u) return Q4_AUD_ERR_ARG;
    if (n_samples > 0u && !pcm) return Q4_AUD_ERR_ARG;
    if ((uint64_t)n_samples > (uint64_t)TINYASR_MAX_AUDIO_SEC * (uint64_t)sample_rate) return Q4_AUD_ERR_ARG;

    const uint64_t t0_ns = q4_aud_now_ns();
    const uint32_t lang_idx = tinyasr_resolve_lang(ctx, lang_hint_opt);
    const char *lang_code = ctx->langs[lang_idx];

    if (n_samples == 0u) {
        return tinyasr_finalize_result(NULL, 0u, 0u, 0u, lang_code, 0.0, t0_ns, out_res);
    }

    /* Resample to 16 kHz if needed & sanitize non-finite samples */
    float *pcm_16k = NULL;
    size_t n_16k = 0u;
    int rc = q4_aud_resample_linear(pcm, n_samples, sample_rate, TINYASR_SR, &pcm_16k, &n_16k);
    if (rc != Q4_AUD_OK) return rc;

    float global_peak = 0.0f;
    for (size_t i = 0u; i < n_16k; i++) {
        float v = pcm_16k[i];
        if (!isfinite(v)) v = 0.0f;
        else if (v > 1.0f) v = 1.0f;
        else if (v < -1.0f) v = -1.0f;
        pcm_16k[i] = v;
        float av = fabsf(v);
        if (av > global_peak) global_peak = av;
    }

    const double audio_sec = (double)n_16k / (double)TINYASR_SR;
    const uint32_t dur_ms = (uint32_t)llround(audio_sec * 1000.0);

    if (global_peak < TINYASR_SILENCE_PEAK_THR) {
        free(pcm_16k);
        return tinyasr_finalize_result(NULL, 0u, 0u, dur_ms, lang_code, audio_sec, t0_ns, out_res);
    }

    /* Resolve active Aho-Corasick hotwords (inline hint overrides ctx hotwords) */
    tinyasr_ac_t *hint_ac = NULL;
    tinyasr_ac_t *ctx_ac_snap = NULL;
    const tinyasr_ac_t *active_ac = NULL;
    {
        char hw_buf[2048];
        float hw_score = TINYASR_AC_DEFAULT_BOOST;
        if (tinyasr_extract_hint_hotwords(lang_hint_opt, hw_buf, sizeof(hw_buf), &hw_score)) {
            if (tinyasr_ac_build(ctx->pieces, ctx->n_pieces, hw_buf, hw_score, &hint_ac) == Q4_AUD_OK && hint_ac) {
                active_ac = hint_ac;
            }
        } else if (ctx->hotword_mu_init) {
            (void)pthread_mutex_lock(&ctx->hotword_mu);
            if (ctx->hotword_ac && ctx->hotword_ac->n_states > 1u) {
                /* Shallow copy struct + root_lut snapshot so mutex isn't held during decode */
                ctx_ac_snap = (tinyasr_ac_t *)malloc(sizeof(*ctx_ac_snap));
                if (ctx_ac_snap) {
                    *ctx_ac_snap = *ctx->hotword_ac;
                    ctx_ac_snap->root_lut = (uint16_t *)malloc((size_t)ctx_ac_snap->vocab_size * sizeof(uint16_t));
                    if (ctx_ac_snap->root_lut) {
                        memcpy(ctx_ac_snap->root_lut, ctx->hotword_ac->root_lut,
                               (size_t)ctx_ac_snap->vocab_size * sizeof(uint16_t));
                        active_ac = ctx_ac_snap;
                    } else {
                        free(ctx_ac_snap);
                        ctx_ac_snap = NULL;
                    }
                }
            }
            (void)pthread_mutex_unlock(&ctx->hotword_mu);
        }
    }

    tinyasr_word_t *all_ws = NULL;
    uint32_t all_nw = 0u;
    uint32_t all_cap = 0u;
    uint32_t total_toks = 0u;

    if (n_16k <= TINYASR_MAX_CHUNK_SAMPLES) {
        rc = tinyasr_transcribe_one_chunk(ctx, pcm_16k, n_16k, lang_idx, active_ac,
                                          0u, dur_ms, &all_ws, &all_nw, &total_toks);
    } else {
        /* Span-pipeline chunking for > 30 s audio with 2 s overlap & quiet split stitching */
        const size_t min_step = (size_t)TINYASR_CHUNK_MIN_S * TINYASR_SR;
        const size_t max_step = (size_t)TINYASR_CHUNK_MAX_S * TINYASR_SR;
        const size_t overlap  = (size_t)TINYASR_CHUNK_OVERLAP_S * TINYASR_SR;
        size_t cut_pos = 0u;

        while (cut_pos < n_16k) {
            const size_t rem = n_16k - cut_pos;
            const size_t ctx_start = (cut_pos > overlap) ? (cut_pos - overlap) : 0u;
            size_t chunk_end = 0u;
            if (rem <= max_step) {
                chunk_end = n_16k;
            } else {
                chunk_end = tinyasr_find_quiet_split(pcm_16k, cut_pos + min_step, cut_pos + max_step);
            }
            if (chunk_end - ctx_start > TINYASR_MAX_CHUNK_SAMPLES) {
                chunk_end = ctx_start + TINYASR_MAX_CHUNK_SAMPLES;
            }
            const uint32_t ctx_start_ms = (uint32_t)(((uint64_t)ctx_start * 1000ULL) / TINYASR_SR);
            const uint32_t keep_from_ms = (cut_pos > 0u)
                                        ? (uint32_t)(((uint64_t)cut_pos * 1000ULL) / TINYASR_SR)
                                        : 0u;

            tinyasr_word_t *c_ws = NULL;
            uint32_t c_nw = 0u;
            uint32_t c_nt = 0u;
            rc = tinyasr_transcribe_one_chunk(ctx, pcm_16k + ctx_start, chunk_end - ctx_start,
                                              lang_idx, active_ac, ctx_start_ms, dur_ms,
                                              &c_ws, &c_nw, &c_nt);
            if (rc != Q4_AUD_OK) {
                tinyasr_words_free(c_ws, c_nw);
                break;
            }
            total_toks += c_nt;
            for (uint32_t wi = 0u; wi < c_nw; wi++) {
                /* Drop words belonging to the left overlap context (text.rs::since) */
                if (cut_pos > 0u && c_ws[wi].start_ms + 20u < keep_from_ms) {
                    free(c_ws[wi].text);
                    c_ws[wi].text = NULL;
                    continue;
                }
                if (all_nw == all_cap) {
                    if (all_cap > UINT32_MAX / 2u) {
                        for (uint32_t r = wi; r < c_nw; r++) free(c_ws[r].text);
                        rc = Q4_AUD_ERR_OOM;
                        break;
                    }
                    uint32_t ncap = (all_cap == 0u) ? 64u : all_cap * 2u;
                    tinyasr_word_t *nw_arr = (tinyasr_word_t *)realloc(all_ws, (size_t)ncap * sizeof(*nw_arr));
                    if (!nw_arr) {
                        for (uint32_t r = wi; r < c_nw; r++) free(c_ws[r].text);
                        rc = Q4_AUD_ERR_OOM;
                        break;
                    }
                    all_ws = nw_arr;
                    all_cap = ncap;
                }
                all_ws[all_nw++] = c_ws[wi];
                c_ws[wi].text = NULL;
            }
            free(c_ws);
            if (rc != Q4_AUD_OK) break;
            cut_pos = chunk_end;
        }
    }

    tinyasr_ac_free(hint_ac);
    tinyasr_ac_free(ctx_ac_snap);
    free(pcm_16k);

    if (rc != Q4_AUD_OK) {
        tinyasr_words_free(all_ws, all_nw);
        return rc;
    }

    rc = tinyasr_finalize_result(all_ws, all_nw, total_toks, dur_ms, lang_code, audio_sec, t0_ns, out_res);
    tinyasr_words_free(all_ws, all_nw);
    return rc;
}

int q4_asr_tinyasr_transcribe_pcm16(q4_asr_tinyasr_ctx_t *ctx,
                                    const int16_t *pcm16,
                                    size_t n_samples,
                                    uint32_t sample_rate,
                                    const char *lang_hint_opt,
                                    q4_asr_result_t *out_res) {
    if (!ctx || !out_res) return Q4_AUD_ERR_ARG;
    if (n_samples == 0u) {
        return q4_asr_tinyasr_transcribe_f32(ctx, NULL, 0u, sample_rate, lang_hint_opt, out_res);
    }
    if (!pcm16 || sample_rate == 0u || sample_rate > 384000u ||
        (uint64_t)n_samples > (uint64_t)TINYASR_MAX_AUDIO_SEC * (uint64_t)sample_rate) {
        return Q4_AUD_ERR_ARG;
    }
    float *f32 = (float *)tinyasr_calloc_checked(n_samples, sizeof(float));
    if (!f32) return Q4_AUD_ERR_OOM;
    const float inv = 1.0f / 32768.0f;
    for (size_t i = 0u; i < n_samples; i++) f32[i] = (float)pcm16[i] * inv;
    int rc = q4_asr_tinyasr_transcribe_f32(ctx, f32, n_samples, sample_rate, lang_hint_opt, out_res);
    free(f32);
    return rc;
}

int q4_asr_tinyasr_transcribe_wav(q4_asr_tinyasr_ctx_t *ctx,
                                  const char *wav_path,
                                  const char *lang_hint_opt,
                                  q4_asr_result_t *out_res) {
    if (!ctx || !wav_path || !out_res) return Q4_AUD_ERR_ARG;
    q4_aud_wav_t wav;
    memset(&wav, 0, sizeof(wav));
    int rc = q4_aud_wav_read_mono(wav_path, &wav);
    if (rc != Q4_AUD_OK) return rc;
    rc = q4_asr_tinyasr_transcribe_f32(ctx, wav.samples, wav.n_samples, wav.sample_rate,
                                       lang_hint_opt, out_res);
    free(wav.samples);
    return rc;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
