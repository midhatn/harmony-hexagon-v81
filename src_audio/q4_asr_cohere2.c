/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_asr_cohere2.c — Bare-Metal C11 + ARM64 I8MM/SDOT Cohere Transcribe 2.0
 *                    (Nano 456M & 2B 2.15B, Q4AU v1 model_kind = 3) Runtime
 *
 * Exact architecture matching HuggingFace CohereAsrV2ForConditionalGeneration:
 *   1. 16 kHz mono -> optional > 35s quiet-point auto-chunking -> pre-emphasis (0.97)
 *      -> zero-padded centered STFT (n_fft=512, win=400, hop=160)
 *      -> 128-bin log-Mel (baked featurizer.fb/window, guard 2^-24, per-feature z-score)
 *   2. NeMo dw_striding 8x Conv2D pre-encode (conv0/2/3/5/6 + SiLU + pre_encode.out)
 *   3. FastConformer Encoder (24L Nano / 48L 2B):
 *      - 0.5x SwiGLU ff1 -> MHSA (per-head QK-RMSNorm + NeoX RoPE)
 *      - Conformer Conv (pw1 -> GLU -> pack-time BN-folded DW Conv1D k=9 -> SiLU -> pw2)
 *      - 0.5x SwiGLU ff2 -> enc.final_norm
 *      (All 2D projections run via tiled 8x8 ARM64 SMMLA/SDOT Q4_0/Q8_0 GEMM!)
 *   4. Lightweight Transformer Decoder (4L Nano / 8L 2B, 16,384 SentencePiece vocab):
 *      - Encoder bridge + one-time per-utterance Cross-Attention K/V precompute (8 KV heads)
 *      - Exact 6-token prompt: [13764 "▁", <|startofcontext|>, <|startoftranscript|>,
 *        <|pnc|>, <|clean|>/<|verbatim|>, <|lang|>] with < 4.0s duration-aware LID routing
 *      - Causal GQA self-attn (4 KV heads, QK-RMSNorm + RoPE) + Cross-Attn (QK-RMSNorm)
 *        + SwiGLU FFN + tied dec.embed LM-head (ARM64 SDOT GEMV) + <|nospeech|> guard.
 */

#define _GNU_SOURCE
#include "q4_audio_format.h"

#include <ctype.h>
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

#define COH2_MAX_LANGS 24u

typedef struct coh2_lang_entry_s {
    char     code[8];
    uint32_t token_id;
} coh2_lang_entry_t;

typedef struct coh2_cfg_s {
    uint32_t sample_rate;
    uint32_t n_mel_bins;
    uint32_t n_fft;
    uint32_t win_length;
    uint32_t hop_length;
    float    preemphasis;
    float    max_audio_clip_s;
    float    overlap_chunk_second;
    /* Pre-encode + FastConformer Encoder */
    uint32_t subsampling_factor;
    uint32_t subsampling_conv_ch;
    uint32_t enc_layers;
    uint32_t enc_dim;
    uint32_t enc_heads;
    uint32_t enc_head_dim;
    uint32_t enc_ffn_dim;
    uint32_t enc_conv_kernel;
    float    enc_ff_scale;
    /* Transformer Decoder */
    uint32_t dec_layers;
    uint32_t dec_dim;
    uint32_t dec_heads;
    uint32_t dec_kv_heads;
    uint32_t dec_ca_kv_heads;
    uint32_t dec_head_dim;
    uint32_t dec_ffn_dim;
    uint32_t vocab_size;
    uint32_t max_length;
    float    rms_norm_eps;
    float    rope_theta;
    /* Special token IDs (verbatim from meta_json) */
    uint32_t nospeech_id;
    uint32_t pad_id;
    uint32_t eos_id;
    uint32_t bos_id;
    uint32_t startoftranscript_id;
    uint32_t pnc_id;
    uint32_t nopnc_id;
    uint32_t startofcontext_id;
    uint32_t unklang_id;
    uint32_t ar_id;
    uint32_t en_id;
    uint32_t verbatim_id;
    uint32_t clean_id;
    uint32_t decoder_start_id;
    /* Optional aux_ctc frame-level alignment metadata */
    uint32_t aux_ctc_blank_id;
    bool     has_aux_ctc_blank_id;
    bool     has_aux_ctc;
    /* 14-language token map */
    coh2_lang_entry_t langs[COH2_MAX_LANGS];
    uint32_t          n_langs;
} coh2_cfg_t;

typedef struct coh2_vocab_s {
    char   **pieces;
    uint32_t count;
} coh2_vocab_t;

typedef struct coh2_enc_layer_s {
    float                         *norm_ff1;
    float                         *norm_attn;
    float                         *norm_conv;
    float                         *norm_ff2;
    const q4_audio_tensor_entry_t *ff1_gate_w;
    const uint8_t                 *ff1_gate_data;
    float                         *ff1_gate_b;
    const q4_audio_tensor_entry_t *ff1_up_w;
    const uint8_t                 *ff1_up_data;
    float                         *ff1_up_b;
    const q4_audio_tensor_entry_t *ff1_down_w;
    const uint8_t                 *ff1_down_data;
    float                         *ff1_down_b;
    const q4_audio_tensor_entry_t *attn_q_w;
    const uint8_t                 *attn_q_data;
    const q4_audio_tensor_entry_t *attn_k_w;
    const uint8_t                 *attn_k_data;
    const q4_audio_tensor_entry_t *attn_v_w;
    const uint8_t                 *attn_v_data;
    const q4_audio_tensor_entry_t *attn_o_w;
    const uint8_t                 *attn_o_data;
    float                         *attn_o_b;
    float                         *attn_q_norm;
    float                         *attn_k_norm;
    bool                           attn_q_scale_folded;
    const q4_audio_tensor_entry_t *conv_pw1_w;
    const uint8_t                 *conv_pw1_data;
    float                         *conv_pw1_b;
    float                         *conv_dw_wt; /* transposed [K, D] for unit-stride NEON FMA */
    float                         *conv_dw_b;
    const q4_audio_tensor_entry_t *conv_pw2_w;
    const uint8_t                 *conv_pw2_data;
    float                         *conv_pw2_b;
    const q4_audio_tensor_entry_t *ff2_gate_w;
    const uint8_t                 *ff2_gate_data;
    float                         *ff2_gate_b;
    const q4_audio_tensor_entry_t *ff2_up_w;
    const uint8_t                 *ff2_up_data;
    float                         *ff2_up_b;
    const q4_audio_tensor_entry_t *ff2_down_w;
    const uint8_t                 *ff2_down_data;
    float                         *ff2_down_b;
} coh2_enc_layer_t;

typedef struct coh2_dec_layer_s {
    float                         *norm_sa;
    const q4_audio_tensor_entry_t *sa_q_w;
    const uint8_t                 *sa_q_data;
    const q4_audio_tensor_entry_t *sa_k_w;
    const uint8_t                 *sa_k_data;
    const q4_audio_tensor_entry_t *sa_v_w;
    const uint8_t                 *sa_v_data;
    float                         *sa_q_norm;
    float                         *sa_k_norm;
    bool                           sa_q_scale_folded;
    const q4_audio_tensor_entry_t *sa_o_w;
    const uint8_t                 *sa_o_data;
    float                         *norm_ca;
    const q4_audio_tensor_entry_t *ca_q_w;
    const uint8_t                 *ca_q_data;
    const q4_audio_tensor_entry_t *ca_k_w;
    const uint8_t                 *ca_k_data;
    const q4_audio_tensor_entry_t *ca_v_w;
    const uint8_t                 *ca_v_data;
    float                         *ca_q_norm;
    float                         *ca_k_norm;
    bool                           ca_q_scale_folded;
    const q4_audio_tensor_entry_t *ca_o_w;
    const uint8_t                 *ca_o_data;
    float                         *norm_ffn;
    const q4_audio_tensor_entry_t *ffn_gate_w;
    const uint8_t                 *ffn_gate_data;
    const q4_audio_tensor_entry_t *ffn_up_w;
    const uint8_t                 *ffn_up_data;
    const q4_audio_tensor_entry_t *ffn_down_w;
    const uint8_t                 *ffn_down_data;
} coh2_dec_layer_t;

typedef struct coh2_cache_s {
    float                         *pre_w0, *pre_w0_t, *pre_b0;
    float                         *pre_w2, *pre_w2_t, *pre_b2;
    float                         *pre_w3, *pre_b3;
    float                         *pre_w5, *pre_w5_t, *pre_b5;
    float                         *pre_w6, *pre_b6;
    const q4_audio_tensor_entry_t *pre_out_w;
    const uint8_t                 *pre_out_data;
    float                         *pre_out_b;
    coh2_enc_layer_t              *enc_layers;
    uint32_t                       n_enc_layers;
    float                         *enc_final_norm;
    const q4_audio_tensor_entry_t *dec_bridge_w;
    const uint8_t                 *dec_bridge_data;
    const q4_audio_tensor_entry_t *dec_embed_te;
    const q4_audio_tensor_entry_t *dec_lm_te;
    const uint8_t                 *dec_lm_data;
    float                         *dec_final_norm;
    coh2_dec_layer_t              *dec_layers;
    uint32_t                       n_dec_layers;
    /* Immutable precomputed NeoX RoPE cos/sin tables (read-only after open -> TSan-clean) */
    float                         *enc_rope_cos;
    float                         *enc_rope_sin;
    uint32_t                       enc_rope_max_pos;
    float                         *dec_rope_cos;
    float                         *dec_rope_sin;
    uint32_t                       dec_rope_max_pos;
    bool                           ready;
} coh2_cache_t;

/* Reusable per-ctx Encoder scratch arena (eliminates 11 per-chunk malloc/free pairs) */
typedef struct coh2_enc_scratch_s {
    float   *xn;
    float   *tmp_d;
    float   *q_buf;
    float   *k_buf;
    float   *v_buf;
    float   *ctx_b;
    float   *scores_all;
    float   *gate_b;
    float   *up_b;
    float   *pw1_b;
    float   *dw_b;
    uint32_t T_cap;
    int      nt_cap;
} coh2_enc_scratch_t;

/* Reusable per-ctx Decoder batch workspace (eliminates 9 per-batch malloc/free pairs) */
typedef struct coh2_dec_batch_ws_s {
    float   *xn;
    float   *q;
    float   *k;
    float   *v;
    float   *att;
    float   *proj;
    float   *scores;
    float   *gate;
    float   *up;
    uint32_t tok_cap;
    uint32_t sc_cap;
    int      nt_cap;
} coh2_dec_batch_ws_t;

/* Reusable per-ctx Decoder top-level arena (eliminates 15 per-chunk malloc/free pairs) */
typedef struct coh2_dec_arena_s {
    float              *sa_k;
    float              *sa_v;
    float              *ws_xn;
    float              *ws_q;
    float              *ws_k;
    float              *ws_v;
    float              *ws_att;
    float              *ws_proj;
    float              *ws_scores;
    float              *ws_gate;
    float              *ws_up;
    float              *h_cur;
    float              *h_norm;
    float              *h_batch;
    float              *logits;
    uint32_t           *gids;
    uint32_t            max_seq_cap;
    uint32_t            max_sc_cap;
    uint32_t            batch_rows_cap;
    int                 ws_nt_cap;
    coh2_dec_batch_ws_t bws;
} coh2_dec_arena_t;

/* < 24 KiB Model-Free Online Session Token-Map (Trigram -> up to 4 exact BPE tokens)
 * for lossless greedy-verified speculative decoding (0% WER / 0% Sacred Quran drift). */
#define COH2_SPEC_SLOTS 1024u
#define COH2_SPEC_MAX_K 4u

typedef struct coh2_spec_slot_s {
    uint64_t key;
    uint32_t cand[COH2_SPEC_MAX_K];
    uint8_t  len;
    uint8_t  conf;
    uint16_t pad;
} coh2_spec_slot_t;

typedef struct coh2_spec_table_s {
    coh2_spec_slot_t slots[COH2_SPEC_SLOTS];
} coh2_spec_table_t;

/* Piece-level Aho-Corasick Hotword Automaton (#1833 / #1841 + CrispASR #659 <2-alnum guard).
 * Bounded memory (< 32 KiB) and strictly zero overhead when no hotwords are configured. */
#define COH2_AC_MAX_STATES     512u
#define COH2_AC_MAX_EDGES     1024u
#define COH2_AC_MAX_WORDS       64u
#define COH2_AC_MAX_PIECES      16u
#define COH2_AC_MAX_BOOST     10.0f

typedef struct coh2_ac_edge_s {
    uint32_t tok_id;
    uint32_t next_state;
    uint32_t next_edge;   /* linked list index in ac->edges[] (UINT32_MAX = end) */
    bool     root_safe;   /* #659: true iff piece has >= 2 alnum/letter chars */
} coh2_ac_edge_t;

typedef struct coh2_ac_s {
    uint32_t       first_edge[COH2_AC_MAX_STATES];
    uint32_t       fail[COH2_AC_MAX_STATES];
    uint8_t        is_terminal[COH2_AC_MAX_STATES];
    coh2_ac_edge_t edges[COH2_AC_MAX_EDGES];
    uint32_t       n_states;
    uint32_t       n_edges;
    float          boost;
} coh2_ac_t;

struct q4_asr_cohere2_ctx_s {
    q4_audio_file_t   *file;
    coh2_cfg_t         cfg;
    coh2_vocab_t       vocab;
    coh2_cache_t       cache;
    float             *fb;     /* [n_mel_bins, n_fft/2 + 1] or NULL */
    float             *window; /* [win_length] or NULL */
    int                n_threads;
    pthread_mutex_t    enc_scratch_mu;
    bool               enc_scratch_mu_init;
    coh2_enc_scratch_t enc_scratch;
    pthread_mutex_t    dec_arena_mu;
    bool               dec_arena_mu_init;
    coh2_dec_arena_t   dec_arena;
    pthread_mutex_t    spec_mu;
    bool               spec_mu_init;
    coh2_spec_table_t  spec_tbl;
    pthread_mutex_t    hotword_mu;
    bool               hotword_mu_init;
    coh2_ac_t         *hotword_ac;
};

/* =========================================================================
 * 1. SentencePiece UTF-8 Vocab Loader & Special Token / Lang Helpers
 * ========================================================================= */

static void coh2_vocab_free(coh2_vocab_t *v) {
    if (!v) return;
    if (v->pieces) {
        for (uint32_t i = 0u; i < v->count; i++) free(v->pieces[i]);
        free(v->pieces);
    }
    v->pieces = NULL;
    v->count  = 0u;
}

static size_t coh2_parse_json_str(const char *p, const char *end, char *dst, size_t cap) {
    if (!p || p >= end || *p != '"') return 0u;
    const char *start = p;
    p++;
    size_t n = 0u;
    while (p < end && *p != '"') {
        if (*p == '\\' && p + 1 < end) {
            p++;
            char c = *p++;
            if (c == 'n') c = '\n';
            else if (c == 'r') c = '\r';
            else if (c == 't') c = '\t';
            else if (c == 'u' && p + 4 <= end) {
                unsigned int cp = 0u;
                for (int k = 0; k < 4; k++) {
                    char h = p[k];
                    cp <<= 4;
                    if (h >= '0' && h <= '9') cp |= (unsigned int)(h - '0');
                    else if (h >= 'a' && h <= 'f') cp |= (unsigned int)(h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') cp |= (unsigned int)(h - 'A' + 10);
                }
                p += 4;
                if (cp < 0x80u && n + 1u < cap) {
                    dst[n++] = (char)cp;
                } else if (cp < 0x800u && n + 2u < cap) {
                    dst[n++] = (char)(0xC0u | (cp >> 6));
                    dst[n++] = (char)(0x80u | (cp & 0x3Fu));
                } else if (n + 3u < cap) {
                    dst[n++] = (char)(0xE0u | (cp >> 12));
                    dst[n++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
                    dst[n++] = (char)(0x80u | (cp & 0x3Fu));
                }
                continue;
            }
            if (n + 1u < cap) dst[n++] = c;
        } else {
            if (n + 1u < cap) dst[n++] = *p;
            p++;
        }
    }
    if (p >= end || *p != '"') return 0u;
    dst[n] = '\0';
    return (size_t)((p + 1) - start);
}

static int coh2_hex_val(char c) {
    if (c >= '0' && c <= '9') return (int)(c - '0');
    if (c >= 'a' && c <= 'f') return (int)(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return (int)(c - 'A' + 10);
    return -1;
}

static char *coh2_decode_spm_piece(const char *src, size_t len) {
    char *out = (char *)malloc(len + 1u);
    if (!out) return NULL;
    size_t j = 0u;
    for (size_t i = 0u; i < len; ) {
        const uint8_t b0 = (uint8_t)src[i];
        /* SentencePiece byte-fallback <0xHH> (standalone 6-byte piece or embedded) */
        if (b0 == '<' && i + 6u <= len &&
            src[i + 1u] == '0' && src[i + 2u] == 'x' && src[i + 5u] == '>') {
            const int hi = coh2_hex_val(src[i + 3u]);
            const int lo = coh2_hex_val(src[i + 4u]);
            if (hi >= 0 && lo >= 0) {
                const uint8_t byte_v = (uint8_t)((hi << 4) | lo);
                if (byte_v != 0u) out[j++] = (char)byte_v; /* skip 0x00 NUL so C strings don't truncate */
                i += 6u;
                continue;
            }
        }
        /* SentencePiece U+2581 '▁' (0xE2 0x96 0x81) -> ASCII space */
        if (b0 == 0xE2u && i + 2u < len &&
            (uint8_t)src[i + 1u] == 0x96u && (uint8_t)src[i + 2u] == 0x81u) {
            out[j++] = ' ';
            i += 3u;
        } else if (b0 == 0xC4u && i + 1u < len && (uint8_t)src[i + 1u] == 0xA0u) {
            out[j++] = ' ';
            i += 2u;
        } else {
            out[j++] = src[i++];
        }
    }
    out[j] = '\0';
    return out;
}

static int coh2_vocab_load(const uint8_t *buf, size_t len, uint32_t vocab_size, coh2_vocab_t *out) {
    memset(out, 0, sizeof(*out));
    if (vocab_size > 1048576u) return Q4_AUD_ERR_FORMAT;
    if (!buf || len == 0u || vocab_size == 0u) return Q4_AUD_OK;

    out->pieces = (char **)calloc(vocab_size, sizeof(char *));
    if (!out->pieces) return Q4_AUD_ERR_OOM;
    out->count = vocab_size;

    const char *p = (const char *)buf;
    const char *end = p + len;
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;

    char tmp[512] = {0};
    if (p < end && *p == '[') {
        p++;
        uint32_t id = 0u;
        while (p < end && id < vocab_size) {
            while (p < end && *p != '"' && *p != ']') p++;
            if (p >= end || *p == ']') break;
            size_t adv = coh2_parse_json_str(p, end, tmp, sizeof(tmp));
            if (adv == 0u) break;
            p += adv;
            out->pieces[id] = coh2_decode_spm_piece(tmp, strlen(tmp));
            if (!out->pieces[id]) { coh2_vocab_free(out); return Q4_AUD_ERR_OOM; }
            id++;
        }
    } else {
        uint32_t id = 0u;
        while (p < end && id < vocab_size) {
            const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
            size_t slen = nl ? (size_t)(nl - p) : (size_t)(end - p);
            if (slen > 0u && p[slen - 1u] == '\r') slen--;
            out->pieces[id] = coh2_decode_spm_piece(p, slen);
            if (!out->pieces[id]) { coh2_vocab_free(out); return Q4_AUD_ERR_OOM; }
            id++;
            if (!nl) break;
            p = nl + 1;
        }
    }
    return Q4_AUD_OK;
}

static void coh2_set_lang(coh2_cfg_t *c, const char *code, uint32_t id) {
    if (!c || !code || !code[0]) return;
    for (uint32_t i = 0u; i < c->n_langs; i++) {
        if (strcmp(c->langs[i].code, code) == 0) {
            c->langs[i].token_id = id;
            return;
        }
    }
    if (c->n_langs < COH2_MAX_LANGS) {
        snprintf(c->langs[c->n_langs].code, sizeof(c->langs[c->n_langs].code), "%s", code);
        c->langs[c->n_langs].token_id = id;
        c->n_langs++;
    }
}

static void coh2_parse_lang_ids_json(const char *json, coh2_cfg_t *c) {
    if (!json || !c) return;
    const char *p = strstr(json, "\"lang_ids\"");
    if (!p) return;
    p = strchr(p, '{');
    if (!p) return;
    p++;
    while (*p && *p != '}') {
        while (*p && *p != '"' && *p != '}') p++;
        if (*p != '"') break;
        p++;
        char code[8];
        size_t n = 0u;
        while (*p && *p != '"' && n + 1u < sizeof(code)) code[n++] = *p++;
        code[n] = '\0';
        while (*p && *p != '"') p++;
        if (*p == '"') p++;
        while (*p && *p != ':' && *p != '}') p++;
        if (*p != ':') break;
        p++;
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (isdigit((unsigned char)*p)) {
            char *endp = NULL;
            unsigned long val = strtoul(p, &endp, 10);
            if (endp && endp != p && n > 0u) {
                coh2_set_lang(c, code, (uint32_t)val);
                p = endp;
            }
        }
    }
}

static bool coh2_lookup_lang(const coh2_cfg_t *c, const char *code, uint32_t *out_id) {
    if (!c || !code || !code[0] || !out_id) return false;
    for (uint32_t i = 0u; i < c->n_langs; i++) {
        if (strcmp(c->langs[i].code, code) == 0) {
            *out_id = c->langs[i].token_id;
            return true;
        }
    }
    return false;
}

static bool coh2_is_special_piece(const char *pc) {
    if (!pc || !pc[0]) return true;
    const size_t n = strlen(pc);
    if (n >= 4u && pc[0] == '<' && pc[1] == '|' && pc[n - 2u] == '|' && pc[n - 1u] == '>') return true;
    if (strcmp(pc, "<unk>") == 0 || strcmp(pc, "<pad>") == 0) return true;
    return false;
}

static bool coh2_is_latin_cohere_lang(const char *code) {
    static const char *const k_latin_langs[] = {
        "de", "en", "es", "fr", "it", "nl", "pl", "pt", "vi"
    };
    if (!code || !code[0]) return false;
    for (size_t i = 0u; i < sizeof(k_latin_langs) / sizeof(k_latin_langs[0]); i++) {
        if (strcmp(code, k_latin_langs[i]) == 0) return true;
    }
    return false;
}

static size_t coh2_sanitize_lang_copy(const char *src, char out[16], bool to_lower) {
    size_t n = 0u;
    if (src) {
        for (const char *p = src; *p && *p != ',' && n < 15u; p++) {
            const unsigned char ch = (unsigned char)*p;
            if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                (ch >= '0' && ch <= '9') || ch == '_' || ch == '-') {
                out[n++] = to_lower ? (char)tolower(ch) : (char)ch;
            } else {
                break;
            }
        }
    }
    out[n] = '\0';
    return n;
}

static void coh2_detect_lang_tag(const char *utf8,
                                 const char *hint,
                                 const char *prompt_lang_opt,
                                 char out_lang[16]) {
    size_t n_ar = 0u, n_el = 0u, n_ko = 0u, n_ja = 0u, n_cjk = 0u, n_lat = 0u;
    if (utf8 && utf8[0]) {
        const size_t ulen = strlen(utf8);
        const uint8_t *p = (const uint8_t *)utf8;
        size_t i = 0u;
        while (i < ulen) {
            const uint8_t b0 = p[i];
            uint32_t cp = 0u;
            if (b0 < 0x80u) {
                cp = b0;
                i += 1u;
            } else if ((b0 & 0xE0u) == 0xC0u && i + 1u < ulen && (p[i + 1u] & 0xC0u) == 0x80u) {
                cp = (((uint32_t)(b0 & 0x1Fu)) << 6) | (uint32_t)(p[i + 1u] & 0x3Fu);
                i += 2u;
            } else if ((b0 & 0xF0u) == 0xE0u && i + 2u < ulen &&
                       (p[i + 1u] & 0xC0u) == 0x80u && (p[i + 2u] & 0xC0u) == 0x80u) {
                cp = (((uint32_t)(b0 & 0x0Fu)) << 12) |
                     (((uint32_t)(p[i + 1u] & 0x3Fu)) << 6)  |
                     (uint32_t)(p[i + 2u] & 0x3Fu);
                i += 3u;
            } else if ((b0 & 0xF8u) == 0xF0u && i + 3u < ulen &&
                       (p[i + 1u] & 0xC0u) == 0x80u && (p[i + 2u] & 0xC0u) == 0x80u &&
                       (p[i + 3u] & 0xC0u) == 0x80u) {
                cp = (((uint32_t)(b0 & 0x07u)) << 18) |
                     (((uint32_t)(p[i + 1u] & 0x3Fu)) << 12) |
                     (((uint32_t)(p[i + 2u] & 0x3Fu)) << 6)  |
                     (uint32_t)(p[i + 3u] & 0x3Fu);
                i += 4u;
            } else {
                i += 1u;
                continue;
            }

            if ((cp >= 0x0600u && cp <= 0x06FFu) || (cp >= 0x0750u && cp <= 0x077Fu) ||
                (cp >= 0x08A0u && cp <= 0x08FFu) || (cp >= 0xFB50u && cp <= 0xFDFFu) ||
                (cp >= 0xFE70u && cp <= 0xFEFFu)) {
                n_ar++;
            } else if ((cp >= 0x0370u && cp <= 0x03FFu) || (cp >= 0x1F00u && cp <= 0x1FFFu)) {
                n_el++;
            } else if ((cp >= 0xAC00u && cp <= 0xD7A3u) || (cp >= 0x1100u && cp <= 0x11FFu) ||
                       (cp >= 0x3130u && cp <= 0x318Fu)) {
                n_ko++;
            } else if ((cp >= 0x3040u && cp <= 0x30FFu) || (cp >= 0xFF66u && cp <= 0xFF9Fu)) {
                n_ja++;
            } else if ((cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0x3400u && cp <= 0x4DBFu)) {
                n_cjk++;
            } else if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') ||
                       (cp >= 0x00C0u && cp <= 0x024Fu && cp != 0x00D7u && cp != 0x00F7u) ||
                       (cp >= 0x1E00u && cp <= 0x1EFFu)) {
                n_lat++;
            }
        }
    }

    char clean_hint[16];
    char clean_hint_lc[16];
    char clean_prompt_lc[16];
    (void)coh2_sanitize_lang_copy(hint, clean_hint, false);
    (void)coh2_sanitize_lang_copy(hint, clean_hint_lc, true);
    (void)coh2_sanitize_lang_copy(prompt_lang_opt, clean_prompt_lc, true);
    const bool is_auto = (clean_hint_lc[0] == '\0' || strcmp(clean_hint_lc, "auto") == 0);

    if (n_ar > 0u && n_lat > 0u) {
        snprintf(out_lang, 16u, "ar-en");
    } else if (n_ar > 0u) {
        snprintf(out_lang, 16u, "ar");
    } else if (n_el > 0u) {
        snprintf(out_lang, 16u, "el");
    } else if (n_ko > 0u) {
        snprintf(out_lang, 16u, "ko");
    } else if (n_ja > 0u) {
        snprintf(out_lang, 16u, "ja");
    } else if (n_cjk > 0u) {
        if (!is_auto && strcmp(clean_hint_lc, "ja") == 0) snprintf(out_lang, 16u, "ja");
        else if (strcmp(clean_prompt_lc, "ja") == 0)      snprintf(out_lang, 16u, "ja");
        else                                              snprintf(out_lang, 16u, "zh");
    } else if (n_lat > 0u) {
        if (!is_auto && coh2_is_latin_cohere_lang(clean_hint_lc)) {
            snprintf(out_lang, 16u, "%s", clean_hint_lc);
        } else if (coh2_is_latin_cohere_lang(clean_prompt_lc)) {
            snprintf(out_lang, 16u, "%s", clean_prompt_lc);
        } else {
            snprintf(out_lang, 16u, "en");
        }
    } else if (!is_auto) {
        snprintf(out_lang, 16u, "%s", clean_hint);
    } else {
        snprintf(out_lang, 16u, "auto");
    }
}

/* =========================================================================
 * 2. Tensor Loading & Neural Primitives (RMSNorm, Conv2D dw_striding, DW1D)
 * ========================================================================= */

static int coh2_load_vec_f32(const q4_audio_file_t *f, const char *name, uint32_t n, float **out) {
    *out = NULL;
    const q4_audio_tensor_entry_t *te = q4_aud_find_tensor(f, name);
    if (!te || te->n_dims == 0u || te->n_dims > 4u) return Q4_AUD_ERR_NOTFOUND;
    uint64_t total = 1ULL;
    for (uint32_t i = 0u; i < te->n_dims; i++) {
        if (te->dims[i] == 0u || total > (uint64_t)n / (uint64_t)te->dims[i]) {
            return Q4_AUD_ERR_FORMAT;
        }
        total *= (uint64_t)te->dims[i];
    }
    if (total != (uint64_t)n) return Q4_AUD_ERR_FORMAT;
    float *buf = (float *)calloc((size_t)n, sizeof(float));
    if (!buf) return Q4_AUD_ERR_OOM;
    int rc = q4_aud_tensor_to_f32(f, te, buf, n);
    if (rc != Q4_AUD_OK) { free(buf); return rc; }
    *out = buf;
    return Q4_AUD_OK;
}

static inline int coh2_linear_cached(const q4_audio_tensor_entry_t *w_te,
                                     const uint8_t *w_data,
                                     const float *bias_opt,
                                     uint32_t exp_out,
                                     uint32_t exp_in,
                                     const float *X,
                                     float *Y,
                                     uint32_t M,
                                     int n_threads) {
    if (!w_te || !w_data) return Q4_AUD_ERR_NOTFOUND;
    if (w_te->n_dims != 2u || w_te->dims[0] != exp_out || w_te->dims[1] != exp_in) {
        return Q4_AUD_ERR_FORMAT;
    }
    if (q4_aud_npu_dispatch_gemm(Q4_AUD_NPU_DOMAIN_ASR, w_data, w_te->qtype,
                                 M, exp_out, exp_in, bias_opt, X, Y, NULL) == Q4_AUD_NPU_OK) {
        return Q4_AUD_OK;
    }
    q4_aud_gemm(w_data, w_te->qtype, M, exp_out, exp_in, bias_opt, X, Y, n_threads);
    return Q4_AUD_OK;
}

static inline float coh2_dot_f32(const float *a, const float *b, uint32_t n) {
#if defined(__aarch64__)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    uint32_t d = 0u;
    for (; d + 16u <= n; d += 16u) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + d +  0u), vld1q_f32(b + d +  0u));
        s1 = vfmaq_f32(s1, vld1q_f32(a + d +  4u), vld1q_f32(b + d +  4u));
        s2 = vfmaq_f32(s2, vld1q_f32(a + d +  8u), vld1q_f32(b + d +  8u));
        s3 = vfmaq_f32(s3, vld1q_f32(a + d + 12u), vld1q_f32(b + d + 12u));
    }
    for (; d + 4u <= n; d += 4u) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + d), vld1q_f32(b + d));
    }
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; d < n; d++) sum += a[d] * b[d];
    return sum;
#else
    float sum = 0.0f;
    for (uint32_t d = 0u; d < n; d++) sum += a[d] * b[d];
    return sum;
#endif
}

static inline void coh2_axpy_f32(float *dst, const float *src, float a, uint32_t n) {
#if defined(__aarch64__)
    const float32x4_t av = vdupq_n_f32(a);
    uint32_t d = 0u;
    for (; d + 16u <= n; d += 16u) {
        vst1q_f32(dst + d +  0u, vfmaq_f32(vld1q_f32(dst + d +  0u), av, vld1q_f32(src + d +  0u)));
        vst1q_f32(dst + d +  4u, vfmaq_f32(vld1q_f32(dst + d +  4u), av, vld1q_f32(src + d +  4u)));
        vst1q_f32(dst + d +  8u, vfmaq_f32(vld1q_f32(dst + d +  8u), av, vld1q_f32(src + d +  8u)));
        vst1q_f32(dst + d + 12u, vfmaq_f32(vld1q_f32(dst + d + 12u), av, vld1q_f32(src + d + 12u)));
    }
    for (; d + 4u <= n; d += 4u) {
        vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), av, vld1q_f32(src + d)));
    }
    for (; d < n; d++) dst[d] += a * src[d];
#else
    for (uint32_t d = 0u; d < n; d++) dst[d] += a * src[d];
#endif
}

static inline void coh2_scale_inplace_f32(float *dst, size_t n, float scale) {
#if defined(__aarch64__)
    const float32x4_t sv = vdupq_n_f32(scale);
    size_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        vst1q_f32(dst + i +  0u, vmulq_f32(vld1q_f32(dst + i +  0u), sv));
        vst1q_f32(dst + i +  4u, vmulq_f32(vld1q_f32(dst + i +  4u), sv));
        vst1q_f32(dst + i +  8u, vmulq_f32(vld1q_f32(dst + i +  8u), sv));
        vst1q_f32(dst + i + 12u, vmulq_f32(vld1q_f32(dst + i + 12u), sv));
    }
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(dst + i, vmulq_f32(vld1q_f32(dst + i), sv));
    }
    for (; i < n; i++) dst[i] *= scale;
#else
    for (size_t i = 0u; i < n; i++) dst[i] *= scale;
#endif
}

static inline uint32_t coh2_argmax_f32(const float *logits, uint32_t n) {
    if (!logits || n == 0u) return 0u;
    uint32_t best = 0u;
    float best_v = logits[0];
    uint32_t v = 1u;
#if defined(__aarch64__)
    if (n >= 8u) {
        float32x4_t vmax_v = vld1q_f32(logits);
        static const uint32_t k_init_idx[4] = { 0u, 1u, 2u, 3u };
        uint32x4_t vidx_v = vld1q_u32(k_init_idx);
        const uint32x4_t vstep = vdupq_n_u32(4u);
        uint32x4_t vcur = vaddq_u32(vidx_v, vstep);
        v = 4u;
        for (; v + 4u <= n; v += 4u) {
            const float32x4_t lv = vld1q_f32(logits + v);
            const uint32x4_t gt = vcgtq_f32(lv, vmax_v);
            vmax_v = vbslq_f32(gt, lv, vmax_v);
            vidx_v = vbslq_u32(gt, vcur, vidx_v);
            vcur   = vaddq_u32(vcur, vstep);
        }
        float    mv[4];
        uint32_t iv[4];
        vst1q_f32(mv, vmax_v);
        vst1q_u32(iv, vidx_v);
        best   = iv[0];
        best_v = mv[0];
        for (int lane = 1; lane < 4; lane++) {
            if (mv[lane] > best_v || (mv[lane] == best_v && iv[lane] < best)) {
                best_v = mv[lane];
                best   = iv[lane];
            }
        }
    }
#endif
    for (; v < n; v++) {
        if (logits[v] > best_v) { best_v = logits[v]; best = v; }
    }
    return best;
}

static inline void coh2_add_inplace_f32(float *dst, const float *src, size_t n) {
#if defined(__aarch64__)
    size_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        vst1q_f32(dst + i +  0u, vaddq_f32(vld1q_f32(dst + i +  0u), vld1q_f32(src + i +  0u)));
        vst1q_f32(dst + i +  4u, vaddq_f32(vld1q_f32(dst + i +  4u), vld1q_f32(src + i +  4u)));
        vst1q_f32(dst + i +  8u, vaddq_f32(vld1q_f32(dst + i +  8u), vld1q_f32(src + i +  8u)));
        vst1q_f32(dst + i + 12u, vaddq_f32(vld1q_f32(dst + i + 12u), vld1q_f32(src + i + 12u)));
    }
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    }
    for (; i < n; i++) dst[i] += src[i];
#else
    for (size_t i = 0u; i < n; i++) dst[i] += src[i];
#endif
}

static inline void coh2_add_scaled_f32(float *dst, const float *src, float scale, size_t n) {
#if defined(__aarch64__)
    const float32x4_t sv = vdupq_n_f32(scale);
    size_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        vst1q_f32(dst + i +  0u, vfmaq_f32(vld1q_f32(dst + i +  0u), sv, vld1q_f32(src + i +  0u)));
        vst1q_f32(dst + i +  4u, vfmaq_f32(vld1q_f32(dst + i +  4u), sv, vld1q_f32(src + i +  4u)));
        vst1q_f32(dst + i +  8u, vfmaq_f32(vld1q_f32(dst + i +  8u), sv, vld1q_f32(src + i +  8u)));
        vst1q_f32(dst + i + 12u, vfmaq_f32(vld1q_f32(dst + i + 12u), sv, vld1q_f32(src + i + 12u)));
    }
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), sv, vld1q_f32(src + i)));
    }
    for (; i < n; i++) dst[i] += scale * src[i];
#else
    for (size_t i = 0u; i < n; i++) dst[i] += scale * src[i];
#endif
}

static inline void coh2_mul_add_vec_f32(float *dst, const float *a, const float *b, uint32_t n) {
#if defined(__aarch64__)
    uint32_t d = 0u;
    for (; d + 16u <= n; d += 16u) {
        vst1q_f32(dst + d +  0u, vfmaq_f32(vld1q_f32(dst + d +  0u), vld1q_f32(a + d +  0u), vld1q_f32(b + d +  0u)));
        vst1q_f32(dst + d +  4u, vfmaq_f32(vld1q_f32(dst + d +  4u), vld1q_f32(a + d +  4u), vld1q_f32(b + d +  4u)));
        vst1q_f32(dst + d +  8u, vfmaq_f32(vld1q_f32(dst + d +  8u), vld1q_f32(a + d +  8u), vld1q_f32(b + d +  8u)));
        vst1q_f32(dst + d + 12u, vfmaq_f32(vld1q_f32(dst + d + 12u), vld1q_f32(a + d + 12u), vld1q_f32(b + d + 12u)));
    }
    for (; d + 4u <= n; d += 4u) {
        vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), vld1q_f32(a + d), vld1q_f32(b + d)));
    }
    for (; d < n; d++) dst[d] += a[d] * b[d];
#else
    for (uint32_t d = 0u; d < n; d++) dst[d] += a[d] * b[d];
#endif
}

typedef struct coh2_add_par_ctx_s {
    float       *dst;
    const float *src;
    float        scale;
    size_t       n;
} coh2_add_par_ctx_t;

static void coh2_add_inplace_worker(void *vctx, int tid, int nt) {
    const coh2_add_par_ctx_t *p = (const coh2_add_par_ctx_t *)vctx;
    const size_t i0 = ((p->n * (size_t)tid) / (size_t)nt) & ~(size_t)3u;
    const size_t i1 = (tid + 1 == nt) ? p->n : (((p->n * (size_t)(tid + 1)) / (size_t)nt) & ~(size_t)3u);
    if (i0 < i1) coh2_add_inplace_f32(p->dst + i0, p->src + i0, i1 - i0);
}

static void coh2_add_scaled_worker(void *vctx, int tid, int nt) {
    const coh2_add_par_ctx_t *p = (const coh2_add_par_ctx_t *)vctx;
    const size_t i0 = ((p->n * (size_t)tid) / (size_t)nt) & ~(size_t)3u;
    const size_t i1 = (tid + 1 == nt) ? p->n : (((p->n * (size_t)(tid + 1)) / (size_t)nt) & ~(size_t)3u);
    if (i0 < i1) coh2_add_scaled_f32(p->dst + i0, p->src + i0, p->scale, i1 - i0);
}

static inline void coh2_add_inplace_par_f32(float *dst, const float *src, size_t n, int n_threads) {
    if (n_threads > 1 && n >= 32768u) {
        coh2_add_par_ctx_t pc = { dst, src, 1.0f, n };
        q4_aud_parallel_for(coh2_add_inplace_worker, &pc, n_threads);
        return;
    }
    coh2_add_inplace_f32(dst, src, n);
}

static inline void coh2_add_scaled_par_f32(float *dst, const float *src, float scale, size_t n, int n_threads) {
    if (n_threads > 1 && n >= 32768u) {
        coh2_add_par_ctx_t pc = { dst, src, scale, n };
        q4_aud_parallel_for(coh2_add_scaled_worker, &pc, n_threads);
        return;
    }
    coh2_add_scaled_f32(dst, src, scale, n);
}

static inline void coh2_apply_rope_cached(float *x, uint32_t n_tok, uint32_t pos_offset,
                                          uint32_t n_heads, uint32_t head_dim, float theta,
                                          const float *cos_tbl, const float *sin_tbl,
                                          uint32_t tbl_max_pos) {
    if (cos_tbl && sin_tbl && (uint64_t)pos_offset + (uint64_t)n_tok <= (uint64_t)tbl_max_pos) {
        q4_aud_apply_rope_neox_table(x, n_tok, pos_offset, n_heads, head_dim,
                                     cos_tbl, sin_tbl, tbl_max_pos);
        return;
    }
    q4_aud_apply_rope_neox(x, n_tok, pos_offset, n_heads, head_dim, theta);
}

static void coh2_rmsnorm_per_head(float *x,
                                  const float *gamma,
                                  uint32_t n_tok,
                                  uint32_t n_heads,
                                  uint32_t head_dim,
                                  float eps) {
    if (!x || !gamma || n_tok == 0u || n_heads == 0u || head_dim == 0u) return;
    const uint32_t rows = n_tok * n_heads;
    q4_aud_rmsnorm(x, gamma, x, rows, head_dim, eps);
}

/* NHWC Parallel 2D Conv (c_in==1 stem or depthwise C->C), k=3, s=2, p=1 + optional NEON SiLU.
 * Eliminates 4 intermediate NCHW<->NHWC transposes & 4 calloc/free pairs in pre_encode! */
typedef struct coh2_conv2d_nhwc_ctx_s {
    const float *in;    /* [H_in, W_in] (c_in=1) or [H_in, W_in, C] (depthwise) */
    const float *wt;    /* transposed [9, C] for unit-stride NEON FMA across C */
    const float *b;     /* [C] or NULL */
    float       *out;   /* [H_out, W_out, C] */
    uint32_t     h_in;
    uint32_t     w_in;
    uint32_t     C;
    uint32_t     h_out;
    uint32_t     w_out;
    bool         depthwise;
} coh2_conv2d_nhwc_ctx_t;

static void coh2_conv2d_nhwc_worker(void *vctx, int tid, int nt) {
    const coh2_conv2d_nhwc_ctx_t *p = (const coh2_conv2d_nhwc_ctx_t *)vctx;
    const uint32_t oh0 = (uint32_t)(((uint64_t)p->h_out * (uint64_t)tid) / (uint64_t)nt);
    const uint32_t oh1 = (uint32_t)(((uint64_t)p->h_out * (uint64_t)(tid + 1)) / (uint64_t)nt);
    const uint32_t C = p->C;
    for (uint32_t oh = oh0; oh < oh1; oh++) {
        const int ih0 = (int)oh * 2 - 1;
        for (uint32_t ow = 0u; ow < p->w_out; ow++) {
            const int iw0 = (int)ow * 2 - 1;
            float *dst = p->out + ((size_t)oh * p->w_out + ow) * C;
            if (p->b) memcpy(dst, p->b, (size_t)C * sizeof(float));
            else      memset(dst, 0,    (size_t)C * sizeof(float));
            for (int kh = 0; kh < 3; kh++) {
                const int ih = ih0 + kh;
                if (ih < 0 || ih >= (int)p->h_in) continue;
                for (int kw = 0; kw < 3; kw++) {
                    const int iw = iw0 + kw;
                    if (iw < 0 || iw >= (int)p->w_in) continue;
                    const float *wk = p->wt + (size_t)(kh * 3 + kw) * C;
                    if (p->depthwise) {
                        const float *src = p->in + ((size_t)ih * p->w_in + (size_t)iw) * C;
                        coh2_mul_add_vec_f32(dst, src, wk, C);
                    } else {
                        const float v = p->in[(size_t)ih * p->w_in + (size_t)iw];
                        coh2_axpy_f32(dst, wk, v, C);
                    }
                }
            }
        }
    }
}

static void coh2_conv2d_nhwc_k3s2p1(const float *in,
                                    uint32_t h_in, uint32_t w_in,
                                    const float *wt, const float *b,
                                    uint32_t C, bool depthwise, bool apply_silu,
                                    float *out, uint32_t h_out, uint32_t w_out,
                                    int n_threads) {
    coh2_conv2d_nhwc_ctx_t ctx = { in, wt, b, out, h_in, w_in, C, h_out, w_out, depthwise };
    if (n_threads > 1 && h_out >= 4u && (size_t)C * h_out * w_out >= 16384u) {
        q4_aud_parallel_for(coh2_conv2d_nhwc_worker, &ctx, n_threads);
    } else {
        coh2_conv2d_nhwc_worker(&ctx, 0, 1);
    }
    if (apply_silu) {
        q4_aud_silu_inplace(out, (size_t)C * h_out * w_out);
    }
}

/* =========================================================================
 * 3. Pre-Encode (2x/4x/8x NHWC dw_striding) + FastConformer Encoder
 * ========================================================================= */

static int coh2_run_pre_encode(const q4_asr_cohere2_ctx_t *ctx,
                               const float *mel_tm, /* [T_mel, n_mel_bins] */
                               uint32_t T_mel,
                               float **out_enc,     /* [T_out, enc_dim] */
                               uint32_t *out_T) {
    const coh2_cfg_t *c = &ctx->cfg;
    const coh2_cache_t *cc = &ctx->cache;
    const uint32_t F0 = c->n_mel_bins;
    const uint32_t C  = c->subsampling_conv_ch;

    /* Determine stride-2 stages from header-driven subsampling_factor (2 -> 1, 4 -> 2, 8 -> 3) */
    uint32_t n_stages = 3u;
    if (c->subsampling_factor <= 2u)      n_stages = 1u;
    else if (c->subsampling_factor <= 4u) n_stages = 2u;
    else                                  n_stages = 3u;

    if (!cc->pre_w0_t || !cc->pre_out_w || !cc->pre_out_data ||
        (n_stages >= 2u && (!cc->pre_w2_t || !cc->pre_w3)) ||
        (n_stages >= 3u && (!cc->pre_w5_t || !cc->pre_w6))) {
        return Q4_AUD_ERR_NOTFOUND;
    }

    const uint32_t min_T0 = (1u << n_stages);
    const uint32_t T0 = (T_mel < min_T0) ? min_T0 : T_mel;
    float *in0 = NULL;
    const float *in0_ptr = mel_tm;
    if (T0 != T_mel) {
        in0 = (float *)calloc((size_t)T0 * F0, sizeof(float));
        if (!in0) return Q4_AUD_ERR_OOM;
        memcpy(in0, mel_tm, (size_t)T_mel * F0 * sizeof(float));
        in0_ptr = in0;
    }

    const uint32_t T1 = (T0 + 2u - 3u) / 2u + 1u;
    const uint32_t F1 = (F0 + 2u - 3u) / 2u + 1u;
    const uint32_t T2 = (n_stages >= 2u) ? ((T1 + 2u - 3u) / 2u + 1u) : T1;
    const uint32_t F2 = (n_stages >= 2u) ? ((F1 + 2u - 3u) / 2u + 1u) : F1;
    const uint32_t T3 = (n_stages >= 3u) ? ((T2 + 2u - 3u) / 2u + 1u) : T2;
    const uint32_t F3 = (n_stages >= 3u) ? ((F2 + 2u - 3u) / 2u + 1u) : F2;

    /* Ping-pong NHWC [T, F, C] buffers: y1 -> y2a -> y2b -> y3a -> y3b (0 extra PW transposes!) */
    float *y1  = (float *)malloc((size_t)T1 * F1 * C * sizeof(float));
    float *y2a = (n_stages >= 2u) ? (float *)malloc((size_t)T2 * F2 * C * sizeof(float)) : NULL;
    float *y2b = (n_stages >= 2u) ? (float *)malloc((size_t)T2 * F2 * C * sizeof(float)) : NULL;
    float *y3a = (n_stages >= 3u) ? (float *)malloc((size_t)T3 * F3 * C * sizeof(float)) : NULL;
    float *y3b = (n_stages >= 3u) ? (float *)malloc((size_t)T3 * F3 * C * sizeof(float)) : NULL;
    float *flt = (float *)malloc((size_t)T3 * C * F3 * sizeof(float));
    float *enc = (float *)malloc((size_t)T3 * c->enc_dim * sizeof(float));

    int rc = Q4_AUD_OK;
    if (!y1 || !flt || !enc ||
        (n_stages >= 2u && (!y2a || !y2b)) ||
        (n_stages >= 3u && (!y3a || !y3b))) {
        rc = Q4_AUD_ERR_OOM;
    }

    if (rc == Q4_AUD_OK) {
        /* Stage 1 (2x): Conv2d(1, C, k=3, s=2, p=1) in NHWC [T1, F1, C] + parallel NEON SiLU */
        coh2_conv2d_nhwc_k3s2p1(in0_ptr, T0, F0, cc->pre_w0_t, cc->pre_b0, C, false, true, y1, T1, F1, ctx->n_threads);
        const float *final_y = y1;
        if (n_stages >= 2u) {
            /* Stage 2 (4x): NHWC DW Conv2d -> direct 0-transpose PW 1x1 F32 GEMM + SiLU */
            coh2_conv2d_nhwc_k3s2p1(y1, T1, F1, cc->pre_w2_t, cc->pre_b2, C, true, false, y2a, T2, F2, ctx->n_threads);
            q4_aud_gemm((const uint8_t *)cc->pre_w3, Q4_AUD_QT_F32, T2 * F2, C, C, cc->pre_b3, y2a, y2b, ctx->n_threads);
            q4_aud_silu_inplace(y2b, (size_t)T2 * F2 * C);
            final_y = y2b;
        }
        if (n_stages >= 3u) {
            /* Stage 3 (8x): NHWC DW Conv2d -> direct 0-transpose PW 1x1 F32 GEMM + SiLU */
            coh2_conv2d_nhwc_k3s2p1(y2b, T2, F2, cc->pre_w5_t, cc->pre_b5, C, true, false, y3a, T3, F3, ctx->n_threads);
            q4_aud_gemm((const uint8_t *)cc->pre_w6, Q4_AUD_QT_F32, T3 * F3, C, C, cc->pre_b6, y3a, y3b, ctx->n_threads);
            q4_aud_silu_inplace(y3b, (size_t)T3 * F3 * C);
            final_y = y3b;
        }

        /* Flatten NHWC [T3, F3, C] -> [T3, C * F3] (c outer, f inner) */
        const uint32_t cf = C * F3;
        for (uint32_t t = 0u; t < T3; t++) {
            const float *src_t = final_y + (size_t)t * F3 * C;
            float       *dst_t = flt     + (size_t)t * cf;
            for (uint32_t f = 0u; f < F3; f++) {
                const float *src_f = src_t + (size_t)f * C;
                for (uint32_t ch = 0u; ch < C; ch++) {
                    dst_t[(size_t)ch * F3 + f] = src_f[ch];
                }
            }
        }
        rc = coh2_linear_cached(cc->pre_out_w, cc->pre_out_data, cc->pre_out_b, c->enc_dim, cf, flt, enc, T3, ctx->n_threads);
    }

    free(in0);
    free(y1); free(y2a); free(y2b); free(y3a); free(y3b); free(flt);

    if (rc != Q4_AUD_OK) { free(enc); return rc; }
    *out_enc = enc;
    *out_T   = T3;
    return Q4_AUD_OK;
}

static int coh2_run_encoder_swiglu_cached(const q4_audio_tensor_entry_t *gate_w, const uint8_t *gate_data, const float *gate_b,
                                          const q4_audio_tensor_entry_t *up_w,   const uint8_t *up_data,   const float *up_b,
                                          const q4_audio_tensor_entry_t *down_w, const uint8_t *down_data, const float *down_b,
                                          const float *x_norm,
                                          float *gate_buf,
                                          float *up_buf,
                                          float *out_buf,
                                          uint32_t T,
                                          uint32_t D,
                                          uint32_t FFN,
                                          int n_threads) {
    if (!gate_w || !gate_data || !up_w || !up_data || !down_w || !down_data ||
        gate_w->n_dims < 2u || up_w->n_dims < 2u || down_w->n_dims < 2u) {
        return Q4_AUD_ERR_NOTFOUND;
    }
    if (gate_w->dims[0] != FFN || gate_w->dims[1] != D ||
        up_w->dims[0]   != FFN || up_w->dims[1]   != D ||
        down_w->dims[0] != D   || down_w->dims[1] != FFN) {
        return Q4_AUD_ERR_FORMAT;
    }
    bool npu_gu_done = false;
    if (q4_aud_npu_dispatch_available()) {
        if (q4_aud_npu_dispatch_gemm(Q4_AUD_NPU_DOMAIN_ASR, gate_data, gate_w->qtype,
                                     T, FFN, D, gate_b, x_norm, gate_buf, NULL) == Q4_AUD_NPU_OK &&
            q4_aud_npu_dispatch_gemm(Q4_AUD_NPU_DOMAIN_ASR, up_data, up_w->qtype,
                                     T, FFN, D, up_b, x_norm, up_buf, NULL) == Q4_AUD_NPU_OK) {
            npu_gu_done = true;
        }
    }
    if (!npu_gu_done) {
        const uint8_t *w_gu[2]  = { gate_data, up_data };
        const uint32_t qt_gu[2] = { gate_w->qtype, up_w->qtype };
        const uint32_t n_gu[2]  = { gate_w->dims[0], up_w->dims[0] };
        const float   *b_gu[2]  = { gate_b, up_b };
        float         *y_gu[2]  = { gate_buf, up_buf };
        q4_aud_gemm_multi(2u, w_gu, qt_gu, n_gu, b_gu, y_gu, T, D, x_norm, n_threads);
    }

    const size_t n_inter = (size_t)T * FFN;
    if (n_inter > (size_t)UINT32_MAX ||
        q4_aud_npu_dispatch_swiglu(Q4_AUD_NPU_DOMAIN_ASR, gate_buf, up_buf,
                                   (uint32_t)n_inter, gate_buf, NULL) != Q4_AUD_NPU_OK) {
        q4_aud_silu_inplace(gate_buf, n_inter);
#if defined(__aarch64__)
        size_t i = 0u;
        for (; i + 16u <= n_inter; i += 16u) {
            vst1q_f32(gate_buf + i +  0u, vmulq_f32(vld1q_f32(gate_buf + i +  0u), vld1q_f32(up_buf + i +  0u)));
            vst1q_f32(gate_buf + i +  4u, vmulq_f32(vld1q_f32(gate_buf + i +  4u), vld1q_f32(up_buf + i +  4u)));
            vst1q_f32(gate_buf + i +  8u, vmulq_f32(vld1q_f32(gate_buf + i +  8u), vld1q_f32(up_buf + i +  8u)));
            vst1q_f32(gate_buf + i + 12u, vmulq_f32(vld1q_f32(gate_buf + i + 12u), vld1q_f32(up_buf + i + 12u)));
        }
        for (; i + 4u <= n_inter; i += 4u) {
            vst1q_f32(gate_buf + i, vmulq_f32(vld1q_f32(gate_buf + i), vld1q_f32(up_buf + i)));
        }
        for (; i < n_inter; i++) gate_buf[i] *= up_buf[i];
#else
        for (size_t i = 0u; i < n_inter; i++) gate_buf[i] *= up_buf[i];
#endif
    }

    return coh2_linear_cached(down_w, down_data, down_b, D, FFN, gate_buf, out_buf, T, n_threads);
}

typedef struct coh2_enc_mhsa_ctx_s {
    const float *q_buf;
    const float *k_buf;
    const float *v_buf;
    float       *ctx_b;
    float       *scores_all;
    uint32_t     T;
    uint32_t     D;
    uint32_t     H;
    uint32_t     HD;
    size_t       td;
} coh2_enc_mhsa_ctx_t;

static void coh2_enc_mhsa_worker(void *vctx, int tid, int nt) {
    const coh2_enc_mhsa_ctx_t *s = (const coh2_enc_mhsa_ctx_t *)vctx;
    float *scores = s->scores_all + (size_t)tid * s->T;
    const uint32_t T  = s->T;
    const uint32_t D  = s->D;
    const uint32_t HD = s->HD;

    for (uint32_t h = (uint32_t)tid; h < s->H; h += (uint32_t)nt) {
        const uint32_t hoff = h * HD;
        for (uint32_t ti = 0u; ti < T; ti++) {
            const size_t q_off = (size_t)ti * D + hoff;
            if (q_off + HD > s->td) break;
            const float *qt = s->q_buf + q_off;
            /* q_buf already has 1/sqrt(HD) folded into attn_q_norm (whisper.cpp#4244) */
            for (uint32_t tj = 0u; tj < T; tj++) {
                const size_t k_off = (size_t)tj * D + hoff;
                if (k_off + HD > s->td) { scores[tj] = 0.0f; continue; }
                scores[tj] = coh2_dot_f32(qt, s->k_buf + k_off, HD);
            }
            q4_aud_softmax_inplace(scores, T);
            float *dst = s->ctx_b + q_off;
            memset(dst, 0, (size_t)HD * sizeof(float));
            for (uint32_t tj = 0u; tj < T; tj++) {
                const size_t v_off = (size_t)tj * D + hoff;
                if (v_off + HD > s->td) continue;
                coh2_axpy_f32(dst, s->v_buf + v_off, scores[tj], HD);
            }
        }
    }
}

typedef struct coh2_glu_ctx_s {
    const float *pw1_b;
    float       *out;
    uint32_t     T;
    uint32_t     D;
    size_t       td;
} coh2_glu_ctx_t;

#if defined(__aarch64__)
static inline float32x4_t coh2_exp_neg_f32x4(float32x4_t u) {
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t lim  = vdupq_n_f32(40.0f);
    u = vmaxq_f32(u, zero);
    const uint32x4_t under = vcgeq_f32(u, lim);
    u = vminq_f32(u, lim);
    const float32x4_t z = vmulq_f32(u, vdupq_n_f32(1.4426950408889634f));
    const int32x4_t   k = vcvtq_s32_f32(vaddq_f32(z, vdupq_n_f32(0.5f)));
    const float32x4_t r = vsubq_f32(vmulq_f32(vcvtq_f32_s32(k), vdupq_n_f32(0.6931471805599453f)), u);
    float32x4_t p = vfmaq_f32(vdupq_n_f32(0.04166667f), r, vdupq_n_f32(0.00833333f));
    p = vfmaq_f32(vdupq_n_f32(0.16666667f), r, p);
    p = vfmaq_f32(vdupq_n_f32(0.5f),        r, p);
    p = vfmaq_f32(vdupq_n_f32(1.0f),        r, p);
    p = vfmaq_f32(vdupq_n_f32(1.0f),        r, p);
    const float32x4_t scale = vreinterpretq_f32_s32(vshlq_n_s32(vsubq_s32(vdupq_n_s32(127), k), 23));
    return vbslq_f32(under, zero, vmulq_f32(p, scale));
}

static inline float32x4_t coh2_sigmoid_f32x4(float32x4_t x) {
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one  = vdupq_n_f32(1.0f);
    const float32x4_t e    = coh2_exp_neg_f32x4(vabsq_f32(x));
    const float32x4_t spos = vdivq_f32(one, vaddq_f32(one, e));
    const float32x4_t sneg = vmulq_f32(e, spos);
    return vbslq_f32(vcgeq_f32(x, zero), spos, sneg);
}
#endif

static void coh2_glu_worker(void *vctx, int tid, int nt) {
    const coh2_glu_ctx_t *g = (const coh2_glu_ctx_t *)vctx;
    const uint32_t t0 = (uint32_t)(((uint64_t)g->T * (uint64_t)tid) / (uint64_t)nt);
    const uint32_t t1 = (uint32_t)(((uint64_t)g->T * (uint64_t)(tid + 1)) / (uint64_t)nt);
    const uint32_t D  = g->D;
    for (uint32_t ti = t0; ti < t1; ti++) {
        const size_t t_off = (size_t)ti * D;
        if (t_off + D > g->td) break;
        const float *src = g->pw1_b + 2u * t_off;
        float *dst = g->out + t_off;
        uint32_t d = 0u;
#if defined(__aarch64__)
        for (; d + 4u <= D; d += 4u) {
            const float32x4_t a = vld1q_f32(src + d);
            const float32x4_t b = vld1q_f32(src + d + D);
            vst1q_f32(dst + d, vmulq_f32(a, coh2_sigmoid_f32x4(b)));
        }
#endif
        for (; d < D; d++) {
            dst[d] = src[d] / (1.0f + expf(-src[d + D]));
        }
    }
}

typedef struct coh2_dw1d_ctx_s {
    const float *in;    /* [T, D] */
    const float *dw_wt; /* transposed [K, D] */
    const float *dw_b;  /* [D] or NULL */
    float       *out;   /* [T, D] */
    uint32_t     T;
    uint32_t     D;
    uint32_t     K;
    int          pad_k;
    size_t       td;
} coh2_dw1d_ctx_t;

static void coh2_dw1d_worker(void *vctx, int tid, int nt) {
    const coh2_dw1d_ctx_t *p = (const coh2_dw1d_ctx_t *)vctx;
    const uint32_t t0 = (uint32_t)(((uint64_t)p->T * (uint64_t)tid) / (uint64_t)nt);
    const uint32_t t1 = (uint32_t)(((uint64_t)p->T * (uint64_t)(tid + 1)) / (uint64_t)nt);
    const uint32_t D  = p->D;
    const uint32_t K  = p->K;
    for (uint32_t ti = t0; ti < t1; ti++) {
        const size_t t_off = (size_t)ti * D;
        if (t_off + D > p->td) break;
        float *out_t = p->out + t_off;
        if (p->dw_b) memcpy(out_t, p->dw_b, (size_t)D * sizeof(float));
        else         memset(out_t, 0, (size_t)D * sizeof(float));
        for (uint32_t k = 0u; k < K; k++) {
            const int src_t = (int)ti + (int)k - p->pad_k;
            if (src_t >= 0 && src_t < (int)p->T) {
                const size_t s_off = (size_t)src_t * D;
                if (s_off + D <= p->td) {
                    coh2_mul_add_vec_f32(out_t, p->in + s_off, p->dw_wt + (size_t)k * D, D);
                }
            }
        }
    }
}

static void coh2_enc_scratch_free(coh2_enc_scratch_t *s) {
    if (!s) return;
    free(s->xn); free(s->tmp_d); free(s->q_buf); free(s->k_buf); free(s->v_buf);
    free(s->ctx_b); free(s->scores_all); free(s->gate_b); free(s->up_b);
    free(s->pw1_b); free(s->dw_b);
    memset(s, 0, sizeof(*s));
}

static bool coh2_enc_scratch_ensure(coh2_enc_scratch_t *s,
                                    uint32_t T,
                                    uint32_t D,
                                    uint32_t FFN,
                                    int nt_mhsa) {
    if (s->T_cap >= T && s->nt_cap >= nt_mhsa && s->xn) return true;
    uint32_t new_T  = (T > s->T_cap) ? T : s->T_cap;
    int      new_nt = (nt_mhsa > s->nt_cap) ? nt_mhsa : s->nt_cap;
    if (new_T < 64u) new_T = 64u;
    if (new_nt < 1)  new_nt = 1;
    const size_t td = (size_t)new_T * (size_t)D;
    coh2_enc_scratch_free(s);
    s->xn         = (float *)malloc(td * sizeof(float));
    s->tmp_d      = (float *)malloc(td * sizeof(float));
    s->q_buf      = (float *)malloc(td * sizeof(float));
    s->k_buf      = (float *)malloc(td * sizeof(float));
    s->v_buf      = (float *)malloc(td * sizeof(float));
    s->ctx_b      = (float *)malloc(td * sizeof(float));
    s->scores_all = (float *)malloc((size_t)new_nt * new_T * sizeof(float));
    s->gate_b     = (float *)malloc((size_t)new_T * FFN * sizeof(float));
    s->up_b       = (float *)malloc((size_t)new_T * FFN * sizeof(float));
    s->pw1_b      = (float *)malloc((2u * td) * sizeof(float));
    s->dw_b       = (float *)malloc(td * sizeof(float));
    if (!s->xn || !s->tmp_d || !s->q_buf || !s->k_buf || !s->v_buf || !s->ctx_b ||
        !s->scores_all || !s->gate_b || !s->up_b || !s->pw1_b || !s->dw_b) {
        coh2_enc_scratch_free(s);
        return false;
    }
    s->T_cap  = new_T;
    s->nt_cap = new_nt;
    return true;
}

static int coh2_run_encoder_ex(const q4_asr_cohere2_ctx_t *ctx,
                               const float *mel_tm,
                               uint32_t T_mel,
                               uint32_t enc_pos_offset,
                               float **out_enc,
                               uint32_t *out_T) {
    const coh2_cfg_t *c = &ctx->cfg;
    const coh2_cache_t *cc = &ctx->cache;
    if (!cc->ready || !cc->enc_final_norm ||
        (c->enc_layers > 0u && (!cc->enc_layers || cc->n_enc_layers < c->enc_layers))) {
        return Q4_AUD_ERR_NOTFOUND;
    }
    for (uint32_t l = 0u; l < c->enc_layers; l++) {
        const coh2_enc_layer_t *L = &cc->enc_layers[l];
        if (!L->norm_ff1 || !L->norm_attn || !L->norm_conv || !L->norm_ff2) {
            return Q4_AUD_ERR_NOTFOUND;
        }
    }

    float *x = NULL;
    uint32_t T = 0u;
    int rc = coh2_run_pre_encode(ctx, mel_tm, T_mel, &x, &T);
    if (rc != Q4_AUD_OK) return rc;

    const uint32_t D   = c->enc_dim;
    const uint32_t H   = c->enc_heads;
    const uint32_t HD  = c->enc_head_dim;
    const uint32_t FFN = c->enc_ffn_dim;
    const uint32_t K   = c->enc_conv_kernel;
    const float    eps = c->rms_norm_eps;
    const float    fsc = c->enc_ff_scale;

    if (T == 0u || T > (1u << 20) || D == 0u || D > (1u << 20) ||
        H == 0u || HD == 0u || FFN == 0u || K == 0u ||
        (uint64_t)H * (uint64_t)HD > (uint64_t)D) {
        free(x);
        return Q4_AUD_ERR_FORMAT;
    }
    const size_t td = (size_t)T * (size_t)D;

    int nt_mhsa = (ctx->n_threads > 8) ? 8 : ((ctx->n_threads < 1) ? 1 : ctx->n_threads);
    if ((uint32_t)nt_mhsa > H) nt_mhsa = (int)H;

    q4_asr_cohere2_ctx_t *mctx = (q4_asr_cohere2_ctx_t *)(uintptr_t)ctx;
    coh2_enc_scratch_t local_s;
    memset(&local_s, 0, sizeof(local_s));
    coh2_enc_scratch_t *es = &local_s;
    bool borrowed_arena = false;
    if (mctx->enc_scratch_mu_init && pthread_mutex_trylock(&mctx->enc_scratch_mu) == 0) {
        borrowed_arena = true;
        es = &mctx->enc_scratch;
    }

    if (!coh2_enc_scratch_ensure(es, T, D, FFN, nt_mhsa)) {
        if (borrowed_arena) (void)pthread_mutex_unlock(&mctx->enc_scratch_mu);
        else coh2_enc_scratch_free(&local_s);
        free(x);
        return Q4_AUD_ERR_OOM;
    }

    float *xn         = es->xn;
    float *tmp_d      = es->tmp_d;
    float *q_buf      = es->q_buf;
    float *k_buf      = es->k_buf;
    float *v_buf      = es->v_buf;
    float *ctx_b      = es->ctx_b;
    float *scores_all = es->scores_all;
    float *gate_b     = es->gate_b;
    float *up_b       = es->up_b;
    float *pw1_b      = es->pw1_b;
    float *dw_b       = es->dw_b;

    const float attn_scale = 1.0f / sqrtf((float)HD);
    const int   pad_k      = (int)(K / 2u);

    for (uint32_t l = 0u; l < c->enc_layers && rc == Q4_AUD_OK; l++) {
        const coh2_enc_layer_t *L = &cc->enc_layers[l];

        /* 1. Half-step SwiGLU ff1 (shared-A gate+up GEMM + parallel NEON scaled residual) */
        q4_aud_rmsnorm(x, L->norm_ff1, xn, T, D, eps);

        rc = coh2_run_encoder_swiglu_cached(
            L->ff1_gate_w, L->ff1_gate_data, L->ff1_gate_b,
            L->ff1_up_w,   L->ff1_up_data,   L->ff1_up_b,
            L->ff1_down_w, L->ff1_down_data, L->ff1_down_b,
            xn, gate_b, up_b, tmp_d, T, D, FFN, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;
        coh2_add_scaled_par_f32(x, tmp_d, fsc, td, ctx->n_threads);

        /* 2. Multi-Head Self-Attention (shared-A QKV GEMM + per-head QK-RMSNorm + cached RoPE + parallel SDPA) */
        q4_aud_rmsnorm(x, L->norm_attn, xn, T, D, eps);

        if (!L->attn_q_w || !L->attn_q_data || !L->attn_k_w || !L->attn_k_data ||
            !L->attn_v_w || !L->attn_v_data || L->attn_q_w->n_dims < 2u ||
            L->attn_k_w->n_dims < 2u || L->attn_v_w->n_dims < 2u) {
            rc = Q4_AUD_ERR_NOTFOUND;
            break;
        }
        if (L->attn_q_w->dims[0] != D || L->attn_q_w->dims[1] != D ||
            L->attn_k_w->dims[0] != D || L->attn_k_w->dims[1] != D ||
            L->attn_v_w->dims[0] != D || L->attn_v_w->dims[1] != D) {
            rc = Q4_AUD_ERR_FORMAT;
            break;
        }
        {
            bool npu_qkv_done = false;
            if (q4_aud_npu_dispatch_available()) {
                if (q4_aud_npu_dispatch_gemm(Q4_AUD_NPU_DOMAIN_ASR, L->attn_q_data, L->attn_q_w->qtype,
                                             T, D, D, NULL, xn, q_buf, NULL) == Q4_AUD_NPU_OK &&
                    q4_aud_npu_dispatch_gemm(Q4_AUD_NPU_DOMAIN_ASR, L->attn_k_data, L->attn_k_w->qtype,
                                             T, D, D, NULL, xn, k_buf, NULL) == Q4_AUD_NPU_OK &&
                    q4_aud_npu_dispatch_gemm(Q4_AUD_NPU_DOMAIN_ASR, L->attn_v_data, L->attn_v_w->qtype,
                                             T, D, D, NULL, xn, v_buf, NULL) == Q4_AUD_NPU_OK) {
                    npu_qkv_done = true;
                }
            }
            if (!npu_qkv_done) {
                const uint8_t *w_qkv[3]  = { L->attn_q_data, L->attn_k_data, L->attn_v_data };
                const uint32_t qt_qkv[3] = { L->attn_q_w->qtype, L->attn_k_w->qtype, L->attn_v_w->qtype };
                const uint32_t n_qkv[3]  = { L->attn_q_w->dims[0], L->attn_k_w->dims[0], L->attn_v_w->dims[0] };
                const float   *b_qkv[3]  = { NULL, NULL, NULL };
                float         *y_qkv[3]  = { q_buf, k_buf, v_buf };
                q4_aud_gemm_multi(3u, w_qkv, qt_qkv, n_qkv, b_qkv, y_qkv, T, D, xn, ctx->n_threads);
            }
        }

        if (L->attn_q_norm) coh2_rmsnorm_per_head(q_buf, L->attn_q_norm, T, H, HD, eps);
        if (!L->attn_q_scale_folded) coh2_scale_inplace_f32(q_buf, td, attn_scale);
        if (L->attn_k_norm) coh2_rmsnorm_per_head(k_buf, L->attn_k_norm, T, H, HD, eps);

        coh2_apply_rope_cached(q_buf, T, enc_pos_offset, H, HD, c->rope_theta,
                               cc->enc_rope_cos, cc->enc_rope_sin, cc->enc_rope_max_pos);
        coh2_apply_rope_cached(k_buf, T, enc_pos_offset, H, HD, c->rope_theta,
                               cc->enc_rope_cos, cc->enc_rope_sin, cc->enc_rope_max_pos);

        /* q_buf already has 1/sqrt(HD) folded -> pass scale=1.0f to NPU MHSA */
        if (H * HD != D ||
            q4_aud_npu_dispatch_mhsa(Q4_AUD_NPU_DOMAIN_ASR, q_buf, k_buf, v_buf,
                                     T, H, HD, 1.0f, false, NULL, NULL, ctx_b, NULL) != Q4_AUD_NPU_OK) {
            coh2_enc_mhsa_ctx_t mc = {
                q_buf, k_buf, v_buf, ctx_b, scores_all, T, D, H, HD, td
            };
            if (nt_mhsa > 1 && T >= 8u) {
                q4_aud_parallel_for(coh2_enc_mhsa_worker, &mc, nt_mhsa);
            } else {
                coh2_enc_mhsa_worker(&mc, 0, 1);
            }
        }

        rc = coh2_linear_cached(L->attn_o_w, L->attn_o_data, L->attn_o_b, D, D, ctx_b, tmp_d, T, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;
        coh2_add_inplace_par_f32(x, tmp_d, td, ctx->n_threads);

        /* 3. Conformer Conv Module: norm -> pw1 -> parallel NEON GLU -> parallel unit-stride NEON DW1D -> SiLU -> pw2 */
        q4_aud_rmsnorm(x, L->norm_conv, xn, T, D, eps);

        rc = coh2_linear_cached(L->conv_pw1_w, L->conv_pw1_data, L->conv_pw1_b, 2u * D, D, xn, pw1_b, T, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;

        coh2_glu_ctx_t gc = { pw1_b, tmp_d, T, D, td };
        if (ctx->n_threads > 1 && T >= 8u && td >= 8192u) {
            q4_aud_parallel_for(coh2_glu_worker, &gc, ctx->n_threads);
        } else {
            coh2_glu_worker(&gc, 0, 1);
        }

        if (!L->conv_dw_wt) { rc = Q4_AUD_ERR_NOTFOUND; break; }
        if (q4_aud_npu_dispatch_dwconv1d(Q4_AUD_NPU_DOMAIN_ASR, tmp_d, L->conv_dw_wt, L->conv_dw_b,
                                         T, D, K, 1u, false, false, dw_b, NULL) != Q4_AUD_NPU_OK) {
            coh2_dw1d_ctx_t dc_ctx = { tmp_d, L->conv_dw_wt, L->conv_dw_b, dw_b, T, D, K, pad_k, td };
            if (ctx->n_threads > 1 && T >= 8u && td >= 8192u) {
                q4_aud_parallel_for(coh2_dw1d_worker, &dc_ctx, ctx->n_threads);
            } else {
                coh2_dw1d_worker(&dc_ctx, 0, 1);
            }
        }
        q4_aud_silu_inplace(dw_b, td);

        rc = coh2_linear_cached(L->conv_pw2_w, L->conv_pw2_data, L->conv_pw2_b, D, D, dw_b, tmp_d, T, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;
        coh2_add_inplace_par_f32(x, tmp_d, td, ctx->n_threads);

        /* 4. Half-step SwiGLU ff2 */
        q4_aud_rmsnorm(x, L->norm_ff2, xn, T, D, eps);

        rc = coh2_run_encoder_swiglu_cached(
            L->ff2_gate_w, L->ff2_gate_data, L->ff2_gate_b,
            L->ff2_up_w,   L->ff2_up_data,   L->ff2_up_b,
            L->ff2_down_w, L->ff2_down_data, L->ff2_down_b,
            xn, gate_b, up_b, tmp_d, T, D, FFN, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;
        coh2_add_scaled_par_f32(x, tmp_d, fsc, td, ctx->n_threads);
    }

    if (rc == Q4_AUD_OK) {
        q4_aud_rmsnorm(x, cc->enc_final_norm, x, T, D, eps);
    }

    if (borrowed_arena) {
        (void)pthread_mutex_unlock(&mctx->enc_scratch_mu);
    } else {
        coh2_enc_scratch_free(&local_s);
    }

    if (rc != Q4_AUD_OK) { free(x); return rc; }
    *out_enc = x;
    *out_T   = T;
    return Q4_AUD_OK;
}

/* =========================================================================
 * 4. Transformer Decoder (GQA Self-Attn + Cached Cross-Attn + Tied LM-Head)
 * ========================================================================= */

typedef struct coh2_dec_caches_s {
    uint32_t n_layers;
    uint32_t max_seq;
    uint32_t sa_kv_dim;
    uint32_t T_enc;
    uint32_t ca_kv_dim;
    float   *sa_k; /* [n_layers, max_seq, sa_kv_dim] */
    float   *sa_v; /* [n_layers, max_seq, sa_kv_dim] */
    float   *ca_k; /* [n_layers, T_enc,   ca_kv_dim] (post per-head k_norm, no RoPE) */
    float   *ca_v; /* [n_layers, T_enc,   ca_kv_dim] */
} coh2_dec_caches_t;

typedef struct coh2_dec_ws_s {
    float   *xn;
    float   *q;
    float   *k;
    float   *v;
    float   *att;
    float   *proj;
    float   *scores; /* [nt_cap * 8 * max_sc] */
    float   *gate;
    float   *up;
    uint32_t max_sc;
    int      nt_cap;
} coh2_dec_ws_t;

static bool coh2_dec_ws_alloc(coh2_dec_ws_t *ws, const coh2_cfg_t *c, uint32_t max_sc, int n_threads) {
    memset(ws, 0, sizeof(*ws));
    if (!c || c->dec_dim == 0u || c->dec_heads == 0u || c->dec_heads > 256u ||
        c->dec_kv_heads == 0u || c->dec_kv_heads > 256u ||
        c->dec_head_dim == 0u || c->dec_head_dim > 1024u || c->dec_ffn_dim == 0u) {
        return false;
    }
    const size_t   D      = (size_t)c->dec_dim;
    const size_t   Q_DIM  = (size_t)c->dec_heads * (size_t)c->dec_head_dim;
    const size_t   SA_DIM = (size_t)c->dec_kv_heads * (size_t)c->dec_head_dim;
    const size_t   FFN    = (size_t)c->dec_ffn_dim;
    const uint32_t sc_len = (max_sc > 0u) ? max_sc : 1u;
    int nt = (n_threads > 8) ? 8 : ((n_threads < 1) ? 1 : n_threads);
    ws->xn     = (float *)malloc(D * sizeof(float));
    ws->q      = (float *)malloc(Q_DIM * sizeof(float));
    ws->k      = (float *)malloc(SA_DIM * sizeof(float));
    ws->v      = (float *)malloc(SA_DIM * sizeof(float));
    ws->att    = (float *)malloc(Q_DIM * sizeof(float));
    ws->proj   = (float *)malloc(D * sizeof(float));
    ws->scores = (float *)malloc((size_t)nt * 8u * sc_len * sizeof(float));
    ws->gate   = (float *)malloc(FFN * sizeof(float));
    ws->up     = (float *)malloc(FFN * sizeof(float));
    if (!ws->xn || !ws->q || !ws->k || !ws->v || !ws->att ||
        !ws->proj || !ws->scores || !ws->gate || !ws->up) {
        free(ws->xn); free(ws->q); free(ws->k); free(ws->v); free(ws->att);
        free(ws->proj); free(ws->scores); free(ws->gate); free(ws->up);
        memset(ws, 0, sizeof(*ws));
        return false;
    }
    ws->max_sc = sc_len;
    ws->nt_cap = nt;
    return true;
}

static void coh2_dec_ws_free(coh2_dec_ws_t *ws) {
    if (!ws) return;
    free(ws->xn); free(ws->q); free(ws->k); free(ws->v); free(ws->att);
    free(ws->proj); free(ws->scores); free(ws->gate); free(ws->up);
    memset(ws, 0, sizeof(*ws));
}

typedef struct coh2_gqa_par_ctx_s {
    const float *q;
    const float *k_base;
    const float *v_base;
    uint32_t     seq_len;
    uint32_t     H;
    uint32_t     KVH;
    uint32_t     HD;
    uint32_t     kv_dim;
    uint32_t     grp;
    uint32_t     sc_stride;
    float       *scores_all;
    float       *att;
} coh2_gqa_par_ctx_t;

static void coh2_gqa_par_worker(void *vctx, int tid, int nt) {
    const coh2_gqa_par_ctx_t *p = (const coh2_gqa_par_ctx_t *)vctx;
    const uint32_t seq_len = p->seq_len;
    const uint32_t HD      = p->HD;
    const uint32_t kv_dim  = p->kv_dim;
    const uint32_t grp     = p->grp;
    float *scores = p->scores_all + (size_t)tid * 8u * (size_t)p->sc_stride;

    for (uint32_t kvh = (uint32_t)tid; kvh < p->KVH; kvh += (uint32_t)nt) {
        const float *kh_base = p->k_base + (size_t)kvh * HD;
        const float *vh_base = p->v_base + (size_t)kvh * HD;
        const uint32_t h0 = kvh * grp;
        for (uint32_t g0 = 0u; g0 < grp; g0 += 8u) {
            uint32_t g_cnt = grp - g0;
            if (g_cnt > 8u) g_cnt = 8u;
            const float *qp[8];
            float       *ap[8];
            for (uint32_t gi = 0u; gi < g_cnt; gi++) {
                const uint32_t h = h0 + g0 + gi;
                qp[gi] = p->q   + (size_t)h * HD;
                ap[gi] = p->att + (size_t)h * HD;
                memset(ap[gi], 0, (size_t)HD * sizeof(float));
            }
            for (uint32_t t = 0u; t < seq_len; t++) {
                const float *kt = kh_base + (size_t)t * kv_dim;
                for (uint32_t gi = 0u; gi < g_cnt; gi++) {
                    scores[(size_t)gi * seq_len + t] = coh2_dot_f32(qp[gi], kt, HD);
                }
            }
            for (uint32_t gi = 0u; gi < g_cnt; gi++) {
                q4_aud_softmax_inplace(scores + (size_t)gi * seq_len, seq_len);
            }
            for (uint32_t t = 0u; t < seq_len; t++) {
                const float *vt = vh_base + (size_t)t * kv_dim;
                for (uint32_t gi = 0u; gi < g_cnt; gi++) {
                    coh2_axpy_f32(ap[gi], vt, scores[(size_t)gi * seq_len + t], HD);
                }
            }
        }
    }
}

static void coh2_dec_gqa_attend(const float *q,
                                const float *k_base,
                                const float *v_base,
                                uint32_t seq_len,
                                uint32_t H,
                                uint32_t KVH,
                                uint32_t HD,
                                uint32_t kv_dim,
                                float *scores,
                                uint32_t sc_stride,
                                float *att,
                                int n_threads) {
    if (seq_len == 0u || H == 0u || H > 256u || KVH == 0u || KVH > 256u ||
        HD == 0u || HD > 1024u || (size_t)KVH * HD > (size_t)kv_dim) {
        return;
    }
    if ((H % KVH) == 0u) {
        const uint32_t grp = H / KVH;
        coh2_gqa_par_ctx_t pc = {
            q, k_base, v_base, seq_len, H, KVH, HD, kv_dim, grp, sc_stride, scores, att
        };
        int nt = (n_threads > 8) ? 8 : ((n_threads < 1) ? 1 : n_threads);
        if ((uint32_t)nt > KVH) nt = (int)KVH;
        if (nt > 1 && KVH >= 4u && seq_len >= 32u) {
            q4_aud_parallel_for(coh2_gqa_par_worker, &pc, nt);
        } else {
            coh2_gqa_par_worker(&pc, 0, 1);
        }
    } else {
        for (uint32_t hd = 0u; hd < H; hd++) {
            const uint32_t kvh = (uint32_t)(((uint64_t)hd * (uint64_t)KVH) / (uint64_t)H);
            const float *qh = q + (size_t)hd * HD;
            for (uint32_t t = 0u; t < seq_len; t++) {
                scores[t] = coh2_dot_f32(qh, k_base + (size_t)t * kv_dim + (size_t)kvh * HD, HD);
            }
            q4_aud_softmax_inplace(scores, seq_len);
            float *dst = att + (size_t)hd * HD;
            memset(dst, 0, (size_t)HD * sizeof(float));
            for (uint32_t t = 0u; t < seq_len; t++) {
                coh2_axpy_f32(dst, v_base + (size_t)t * kv_dim + (size_t)kvh * HD, scores[t], HD);
            }
        }
    }
}

static void coh2_dec_batch_ws_free(coh2_dec_batch_ws_t *bws) {
    if (!bws) return;
    free(bws->xn);     bws->xn     = NULL;
    free(bws->q);      bws->q      = NULL;
    free(bws->k);      bws->k      = NULL;
    free(bws->v);      bws->v      = NULL;
    free(bws->att);    bws->att    = NULL;
    free(bws->proj);   bws->proj   = NULL;
    free(bws->scores); bws->scores = NULL;
    free(bws->gate);   bws->gate   = NULL;
    free(bws->up);     bws->up     = NULL;
    bws->tok_cap = 0u;
    bws->sc_cap  = 0u;
    bws->nt_cap  = 0;
}

static bool coh2_dec_batch_ws_ensure(coh2_dec_batch_ws_t *bws,
                                     const coh2_cfg_t *c,
                                     uint32_t n_tok,
                                     uint32_t max_sc,
                                     int n_threads) {
    int nt = (n_threads > 8) ? 8 : ((n_threads < 1) ? 1 : n_threads);
    const uint32_t sc_len = (max_sc > 0u) ? max_sc : 1u;
    if (bws->tok_cap >= n_tok && bws->sc_cap >= sc_len && bws->nt_cap >= nt && bws->xn) {
        return true;
    }
    uint32_t new_tok = (n_tok > bws->tok_cap) ? n_tok : bws->tok_cap;
    uint32_t new_sc  = (sc_len > bws->sc_cap) ? sc_len : bws->sc_cap;
    int      new_nt  = (nt > bws->nt_cap)     ? nt     : bws->nt_cap;
    if (new_tok < 8u) new_tok = 8u;
    if (!c || c->dec_dim == 0u || c->dec_heads == 0u || c->dec_heads > 256u ||
        c->dec_kv_heads == 0u || c->dec_kv_heads > 256u ||
        c->dec_head_dim == 0u || c->dec_head_dim > 1024u || c->dec_ffn_dim == 0u) {
        return false;
    }
    const size_t D      = (size_t)c->dec_dim;
    const size_t Q_DIM  = (size_t)c->dec_heads * (size_t)c->dec_head_dim;
    const size_t SA_DIM = (size_t)c->dec_kv_heads * (size_t)c->dec_head_dim;
    const size_t FFN    = (size_t)c->dec_ffn_dim;
    coh2_dec_batch_ws_free(bws);
    bws->xn     = (float *)malloc((size_t)new_tok * D * sizeof(float));
    bws->q      = (float *)malloc((size_t)new_tok * Q_DIM * sizeof(float));
    bws->k      = (float *)malloc((size_t)new_tok * SA_DIM * sizeof(float));
    bws->v      = (float *)malloc((size_t)new_tok * SA_DIM * sizeof(float));
    bws->att    = (float *)malloc((size_t)new_tok * Q_DIM * sizeof(float));
    bws->proj   = (float *)malloc((size_t)new_tok * D * sizeof(float));
    bws->scores = (float *)malloc((size_t)new_nt * 8u * new_sc * sizeof(float));
    bws->gate   = (float *)malloc((size_t)new_tok * FFN * sizeof(float));
    bws->up     = (float *)malloc((size_t)new_tok * FFN * sizeof(float));
    if (!bws->xn || !bws->q || !bws->k || !bws->v || !bws->att ||
        !bws->proj || !bws->scores || !bws->gate || !bws->up) {
        coh2_dec_batch_ws_free(bws);
        return false;
    }
    bws->tok_cap = new_tok;
    bws->sc_cap  = new_sc;
    bws->nt_cap  = new_nt;
    return true;
}

static void coh2_dec_arena_free(coh2_dec_arena_t *a) {
    if (!a) return;
    free(a->sa_k);      a->sa_k      = NULL;
    free(a->sa_v);      a->sa_v      = NULL;
    free(a->ws_xn);     a->ws_xn     = NULL;
    free(a->ws_q);      a->ws_q      = NULL;
    free(a->ws_k);      a->ws_k      = NULL;
    free(a->ws_v);      a->ws_v      = NULL;
    free(a->ws_att);    a->ws_att    = NULL;
    free(a->ws_proj);   a->ws_proj   = NULL;
    free(a->ws_scores); a->ws_scores = NULL;
    free(a->ws_gate);   a->ws_gate   = NULL;
    free(a->ws_up);     a->ws_up     = NULL;
    free(a->h_cur);     a->h_cur     = NULL;
    free(a->h_norm);    a->h_norm    = NULL;
    free(a->h_batch);   a->h_batch   = NULL;
    free(a->logits);    a->logits    = NULL;
    free(a->gids);      a->gids      = NULL;
    coh2_dec_batch_ws_free(&a->bws);
    a->max_seq_cap    = 0u;
    a->max_sc_cap     = 0u;
    a->batch_rows_cap = 0u;
    a->ws_nt_cap      = 0;
}

static bool coh2_dec_arena_ensure(coh2_dec_arena_t *a,
                                  const coh2_cfg_t *c,
                                  uint32_t max_seq,
                                  uint32_t max_sc,
                                  uint32_t batch_rows,
                                  int n_threads) {
    int nt = (n_threads > 8) ? 8 : ((n_threads < 1) ? 1 : n_threads);
    const uint32_t sc_len = (max_sc > 0u) ? max_sc : 1u;
    if (a->max_seq_cap >= max_seq && a->max_sc_cap >= sc_len &&
        a->batch_rows_cap >= batch_rows && a->ws_nt_cap >= nt && a->sa_k) {
        return coh2_dec_batch_ws_ensure(&a->bws, c, batch_rows, sc_len, nt);
    }
    const uint32_t new_seq  = (max_seq > a->max_seq_cap) ? max_seq : a->max_seq_cap;
    const uint32_t new_sc   = (sc_len > a->max_sc_cap)   ? sc_len  : a->max_sc_cap;
    const uint32_t new_rows = (batch_rows > a->batch_rows_cap) ? batch_rows : a->batch_rows_cap;
    const int      new_nt   = (nt > a->ws_nt_cap) ? nt : a->ws_nt_cap;
    if (!c || c->dec_dim == 0u || c->dec_heads == 0u || c->dec_heads > 256u ||
        c->dec_kv_heads == 0u || c->dec_kv_heads > 256u ||
        c->dec_head_dim == 0u || c->dec_head_dim > 1024u || c->dec_ffn_dim == 0u) {
        return false;
    }
    const size_t D        = (size_t)c->dec_dim;
    const size_t Q_DIM    = (size_t)c->dec_heads * (size_t)c->dec_head_dim;
    const size_t SA_DIM   = (size_t)c->dec_kv_heads * (size_t)c->dec_head_dim;
    const size_t FFN      = (size_t)c->dec_ffn_dim;
    const size_t V        = (size_t)c->vocab_size;

    coh2_dec_arena_free(a);
    a->sa_k      = (float *)malloc((size_t)c->dec_layers * new_seq * SA_DIM * sizeof(float));
    a->sa_v      = (float *)malloc((size_t)c->dec_layers * new_seq * SA_DIM * sizeof(float));
    a->ws_xn     = (float *)malloc(D * sizeof(float));
    a->ws_q      = (float *)malloc(Q_DIM * sizeof(float));
    a->ws_k      = (float *)malloc(SA_DIM * sizeof(float));
    a->ws_v      = (float *)malloc(SA_DIM * sizeof(float));
    a->ws_att    = (float *)malloc(Q_DIM * sizeof(float));
    a->ws_proj   = (float *)malloc(D * sizeof(float));
    a->ws_scores = (float *)malloc((size_t)new_nt * 8u * new_sc * sizeof(float));
    a->ws_gate   = (float *)malloc(FFN * sizeof(float));
    a->ws_up     = (float *)malloc(FFN * sizeof(float));
    a->h_cur     = (float *)malloc(D * sizeof(float));
    a->h_norm    = (float *)malloc((size_t)new_rows * D * sizeof(float));
    a->h_batch   = (float *)malloc((size_t)new_rows * D * sizeof(float));
    a->logits    = (float *)malloc((size_t)new_rows * V * sizeof(float));
    a->gids      = (uint32_t *)malloc((size_t)new_seq * sizeof(uint32_t));
    if (!a->sa_k || !a->sa_v || !a->ws_xn || !a->ws_q || !a->ws_k || !a->ws_v ||
        !a->ws_att || !a->ws_proj || !a->ws_scores || !a->ws_gate || !a->ws_up ||
        !a->h_cur || !a->h_norm || !a->h_batch || !a->logits || !a->gids ||
        !coh2_dec_batch_ws_ensure(&a->bws, c, new_rows, new_sc, new_nt)) {
        coh2_dec_arena_free(a);
        return false;
    }
    a->max_seq_cap    = new_seq;
    a->max_sc_cap     = new_sc;
    a->batch_rows_cap = new_rows;
    a->ws_nt_cap      = new_nt;
    return true;
}

static int coh2_dec_step(const q4_asr_cohere2_ctx_t *ctx,
                         coh2_dec_caches_t *dc,
                         coh2_dec_ws_t *ws,
                         float *h, /* [dec_dim], updated in-place */
                         uint32_t pos) {
    const coh2_cfg_t *c = &ctx->cfg;
    const coh2_cache_t *cc = &ctx->cache;
    if (!cc->ready || (c->dec_layers > 0u && (!cc->dec_layers || cc->n_dec_layers < c->dec_layers))) {
        return Q4_AUD_ERR_NOTFOUND;
    }
    const uint32_t D      = c->dec_dim;
    const uint32_t H      = c->dec_heads;
    const uint32_t KV_SA  = c->dec_kv_heads;
    const uint32_t KV_CA  = c->dec_ca_kv_heads;
    const uint32_t HD     = c->dec_head_dim;
    if (D == 0u || H == 0u || H > 256u || HD == 0u || HD > 1024u ||
        KV_SA == 0u || KV_SA > 256u || KV_CA == 0u || KV_CA > 256u) {
        return Q4_AUD_ERR_FORMAT;
    }
    const uint32_t Q_DIM  = H * HD;
    const uint32_t FFN    = c->dec_ffn_dim;
    const float    eps    = c->rms_norm_eps;
    const float    scale  = 1.0f / sqrtf((float)HD);

    float *xn     = ws->xn;
    float *q      = ws->q;
    float *k      = ws->k;
    float *v      = ws->v;
    float *att    = ws->att;
    float *proj   = ws->proj;
    float *scores = ws->scores;
    float *gate   = ws->gate;
    float *up     = ws->up;

    int rc = Q4_AUD_OK;
    for (uint32_t l = 0u; l < c->dec_layers && rc == Q4_AUD_OK; l++) {
        const coh2_dec_layer_t *L = &cc->dec_layers[l];
        if (!L->norm_sa || !L->norm_ca || !L->norm_ffn) {
            rc = Q4_AUD_ERR_NOTFOUND;
            break;
        }

        /* 1. Causal GQA Self-Attention (fused Q+K+V GEMV + per-head QK-RMSNorm -> NeoX RoPE) */
        q4_aud_rmsnorm(h, L->norm_sa, xn, 1u, D, eps);

        if (!L->sa_q_w || !L->sa_q_data || !L->sa_k_w || !L->sa_k_data ||
            !L->sa_v_w || !L->sa_v_data || L->sa_q_w->n_dims < 2u ||
            L->sa_k_w->n_dims < 2u || L->sa_v_w->n_dims < 2u) {
            rc = Q4_AUD_ERR_NOTFOUND;
            break;
        }
        if (L->sa_q_w->dims[0] != Q_DIM || L->sa_q_w->dims[1] != D ||
            L->sa_k_w->dims[0] != dc->sa_kv_dim || L->sa_k_w->dims[1] != D ||
            L->sa_v_w->dims[0] != dc->sa_kv_dim || L->sa_v_w->dims[1] != D) {
            rc = Q4_AUD_ERR_FORMAT;
            break;
        }
        {
            bool npu_dec_qkv = false;
            if (q4_aud_npu_dispatch_available()) {
                if (q4_aud_npu_dispatch_gemm(Q4_AUD_NPU_DOMAIN_ASR, L->sa_q_data, L->sa_q_w->qtype,
                                             1u, L->sa_q_w->dims[0], D, NULL, xn, q, NULL) == Q4_AUD_NPU_OK &&
                    q4_aud_npu_dispatch_gemm(Q4_AUD_NPU_DOMAIN_ASR, L->sa_k_data, L->sa_k_w->qtype,
                                             1u, L->sa_k_w->dims[0], D, NULL, xn, k, NULL) == Q4_AUD_NPU_OK &&
                    q4_aud_npu_dispatch_gemm(Q4_AUD_NPU_DOMAIN_ASR, L->sa_v_data, L->sa_v_w->qtype,
                                             1u, L->sa_v_w->dims[0], D, NULL, xn, v, NULL) == Q4_AUD_NPU_OK) {
                    npu_dec_qkv = true;
                }
            }
            if (!npu_dec_qkv) {
                q4_aud_gemv_multi3(L->sa_q_data, L->sa_q_w->qtype, L->sa_q_w->dims[0], NULL, q,
                                   L->sa_k_data, L->sa_k_w->qtype, L->sa_k_w->dims[0], NULL, k,
                                   L->sa_v_data, L->sa_v_w->qtype, L->sa_v_w->dims[0], NULL, v,
                                   D, xn, ctx->n_threads);
            }
        }

        if (L->sa_q_norm) coh2_rmsnorm_per_head(q, L->sa_q_norm, 1u, H, HD, eps);
        if (!L->sa_q_scale_folded) coh2_scale_inplace_f32(q, Q_DIM, scale);
        if (L->sa_k_norm) coh2_rmsnorm_per_head(k, L->sa_k_norm, 1u, KV_SA, HD, eps);

        coh2_apply_rope_cached(q, 1u, pos, H, HD, c->rope_theta,
                               cc->dec_rope_cos, cc->dec_rope_sin, cc->dec_rope_max_pos);
        coh2_apply_rope_cached(k, 1u, pos, KV_SA, HD, c->rope_theta,
                               cc->dec_rope_cos, cc->dec_rope_sin, cc->dec_rope_max_pos);

        float *lk_base = dc->sa_k + (size_t)l * dc->max_seq * dc->sa_kv_dim;
        float *lv_base = dc->sa_v + (size_t)l * dc->max_seq * dc->sa_kv_dim;
        memcpy(lk_base + (size_t)pos * dc->sa_kv_dim, k, (size_t)dc->sa_kv_dim * sizeof(float));
        memcpy(lv_base + (size_t)pos * dc->sa_kv_dim, v, (size_t)dc->sa_kv_dim * sizeof(float));

        coh2_dec_gqa_attend(q, lk_base, lv_base, pos + 1u, H, KV_SA, HD, dc->sa_kv_dim,
                            scores, ws->max_sc, att, ws->nt_cap);

        rc = coh2_linear_cached(L->sa_o_w, L->sa_o_data, NULL, D, Q_DIM, att, proj, 1u, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;
        coh2_add_inplace_f32(h, proj, D);

        /* 2. Cross-Attention over precomputed encoder K_ca/V_ca (per-head q_norm, no RoPE) */
        q4_aud_rmsnorm(h, L->norm_ca, xn, 1u, D, eps);

        rc = coh2_linear_cached(L->ca_q_w, L->ca_q_data, NULL, Q_DIM, D, xn, q, 1u, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;
        if (L->ca_q_norm) coh2_rmsnorm_per_head(q, L->ca_q_norm, 1u, H, HD, eps);
        if (!L->ca_q_scale_folded) coh2_scale_inplace_f32(q, Q_DIM, scale);

        const float *ck_base = dc->ca_k + (size_t)l * dc->T_enc * dc->ca_kv_dim;
        const float *cv_base = dc->ca_v + (size_t)l * dc->T_enc * dc->ca_kv_dim;
        coh2_dec_gqa_attend(q, ck_base, cv_base, dc->T_enc, H, KV_CA, HD, dc->ca_kv_dim,
                            scores, ws->max_sc, att, ws->nt_cap);

        rc = coh2_linear_cached(L->ca_o_w, L->ca_o_data, NULL, D, Q_DIM, att, proj, 1u, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;
        coh2_add_inplace_f32(h, proj, D);

        /* 3. Fused SwiGLU FFN GEMV (1 quant + 1 barrier + 0 up[] DRAM traffic!) */
        q4_aud_rmsnorm(h, L->norm_ffn, xn, 1u, D, eps);

        if (!L->ffn_gate_w || !L->ffn_gate_data || !L->ffn_up_w || !L->ffn_up_data ||
            L->ffn_gate_w->n_dims < 2u || L->ffn_up_w->n_dims < 2u) {
            rc = Q4_AUD_ERR_NOTFOUND;
            break;
        }
        if (L->ffn_gate_w->dims[0] == FFN && L->ffn_up_w->dims[0] == FFN &&
            L->ffn_gate_w->dims[1] == D   && L->ffn_up_w->dims[1] == D) {
            bool npu_ffn_done = false;
            if (q4_aud_npu_dispatch_available()) {
                if (q4_aud_npu_dispatch_gemm(Q4_AUD_NPU_DOMAIN_ASR, L->ffn_gate_data, L->ffn_gate_w->qtype,
                                             1u, FFN, D, NULL, xn, gate, NULL) == Q4_AUD_NPU_OK &&
                    q4_aud_npu_dispatch_gemm(Q4_AUD_NPU_DOMAIN_ASR, L->ffn_up_data, L->ffn_up_w->qtype,
                                             1u, FFN, D, NULL, xn, up, NULL) == Q4_AUD_NPU_OK) {
                    if (q4_aud_npu_dispatch_swiglu(Q4_AUD_NPU_DOMAIN_ASR, gate, up, FFN, gate, NULL) != Q4_AUD_NPU_OK) {
                        q4_aud_silu_inplace(gate, FFN);
                        for (uint32_t i = 0u; i < FFN; i++) gate[i] *= up[i];
                    }
                    npu_ffn_done = true;
                }
            }
            if (!npu_ffn_done) {
                q4_aud_gemv_swiglu(L->ffn_gate_data, L->ffn_gate_w->qtype, NULL,
                                   L->ffn_up_data,   L->ffn_up_w->qtype,   NULL,
                                   FFN, D, xn, gate, ctx->n_threads);
            }
        } else {
            rc = coh2_linear_cached(L->ffn_gate_w, L->ffn_gate_data, NULL, FFN, D, xn, gate, 1u, ctx->n_threads);
            if (rc != Q4_AUD_OK) break;
            rc = coh2_linear_cached(L->ffn_up_w, L->ffn_up_data, NULL, FFN, D, xn, up, 1u, ctx->n_threads);
            if (rc != Q4_AUD_OK) break;
            q4_aud_silu_inplace(gate, FFN);
            for (uint32_t i = 0u; i < FFN; i++) gate[i] *= up[i];
        }

        rc = coh2_linear_cached(L->ffn_down_w, L->ffn_down_data, NULL, D, FFN, gate, proj, 1u, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;
        coh2_add_inplace_f32(h, proj, D);
    }

    return rc;
}

/* Batched M-token causal decoder step (used for 6-token prompt prefill & batched draft verify).
 * Uses hoisted coh2_dec_batch_ws_t (0 mallocs per verify batch!) and reads all decoder
 * layer weights ONCE per batch via tiled GEMM instead of n_tok times. */
static int coh2_dec_step_batch(const q4_asr_cohere2_ctx_t *ctx,
                               coh2_dec_caches_t *dc,
                               coh2_dec_batch_ws_t *bws_opt,
                               float *h_batch, /* [n_tok, dec_dim], updated in-place */
                               uint32_t pos0,
                               uint32_t n_tok) {
    if (n_tok == 0u) return Q4_AUD_OK;
    const coh2_cfg_t *c = &ctx->cfg;
    const coh2_cache_t *cc = &ctx->cache;
    if (!cc->ready || (c->dec_layers > 0u && (!cc->dec_layers || cc->n_dec_layers < c->dec_layers))) {
        return Q4_AUD_ERR_NOTFOUND;
    }
    if (!h_batch || n_tok > dc->max_seq || pos0 > dc->max_seq - n_tok) {
        return Q4_AUD_ERR_ARG;
    }

    const uint32_t D      = c->dec_dim;
    const uint32_t H      = c->dec_heads;
    const uint32_t KV_SA  = c->dec_kv_heads;
    const uint32_t KV_CA  = c->dec_ca_kv_heads;
    const uint32_t HD     = c->dec_head_dim;
    if (D == 0u || H == 0u || H > 256u || HD == 0u || HD > 1024u ||
        KV_SA == 0u || KV_SA > 256u || KV_CA == 0u || KV_CA > 256u) {
        return Q4_AUD_ERR_FORMAT;
    }
    const uint32_t Q_DIM  = H * HD;
    const uint32_t SA_DIM = dc->sa_kv_dim;
    const uint32_t FFN    = c->dec_ffn_dim;
    const float    eps    = c->rms_norm_eps;
    const float    scale  = 1.0f / sqrtf((float)HD);
    const uint32_t seq_end = pos0 + n_tok;
    const uint32_t max_sc  = (seq_end > dc->T_enc) ? seq_end : ((dc->T_enc > 0u) ? dc->T_enc : 1u);

    coh2_dec_batch_ws_t local_bws;
    memset(&local_bws, 0, sizeof(local_bws));
    coh2_dec_batch_ws_t *bws = bws_opt ? bws_opt : &local_bws;
    if (!coh2_dec_batch_ws_ensure(bws, c, n_tok, max_sc, ctx->n_threads)) {
        if (!bws_opt) coh2_dec_batch_ws_free(&local_bws);
        return Q4_AUD_ERR_OOM;
    }

    float *xn     = bws->xn;
    float *q      = bws->q;
    float *k      = bws->k;
    float *v      = bws->v;
    float *att    = bws->att;
    float *proj   = bws->proj;
    float *scores = bws->scores;
    float *gate   = bws->gate;
    float *up     = bws->up;

    int rc = Q4_AUD_OK;
    for (uint32_t l = 0u; l < c->dec_layers && rc == Q4_AUD_OK; l++) {
        const coh2_dec_layer_t *L = &cc->dec_layers[l];
        if (!L->norm_sa || !L->norm_ca || !L->norm_ffn) {
            rc = Q4_AUD_ERR_NOTFOUND;
            break;
        }

        /* 1. Batched Causal GQA Self-Attention */
        q4_aud_rmsnorm(h_batch, L->norm_sa, xn, n_tok, D, eps);

        if (!L->sa_q_w || !L->sa_q_data || !L->sa_k_w || !L->sa_k_data ||
            !L->sa_v_w || !L->sa_v_data || L->sa_q_w->n_dims < 2u ||
            L->sa_k_w->n_dims < 2u || L->sa_v_w->n_dims < 2u) {
            rc = Q4_AUD_ERR_NOTFOUND;
            break;
        }
        if (L->sa_q_w->dims[0] != Q_DIM  || L->sa_q_w->dims[1] != D ||
            L->sa_k_w->dims[0] != SA_DIM || L->sa_k_w->dims[1] != D ||
            L->sa_v_w->dims[0] != SA_DIM || L->sa_v_w->dims[1] != D) {
            rc = Q4_AUD_ERR_FORMAT;
            break;
        }
        {
            const uint8_t *w_qkv[3]  = { L->sa_q_data, L->sa_k_data, L->sa_v_data };
            const uint32_t qt_qkv[3] = { L->sa_q_w->qtype, L->sa_k_w->qtype, L->sa_v_w->qtype };
            const uint32_t n_qkv[3]  = { Q_DIM, SA_DIM, SA_DIM };
            const float   *b_qkv[3]  = { NULL, NULL, NULL };
            float         *y_qkv[3]  = { q, k, v };
            q4_aud_gemm_multi(3u, w_qkv, qt_qkv, n_qkv, b_qkv, y_qkv, n_tok, D, xn, ctx->n_threads);
        }

        if (L->sa_q_norm) coh2_rmsnorm_per_head(q, L->sa_q_norm, n_tok, H, HD, eps);
        if (!L->sa_q_scale_folded) coh2_scale_inplace_f32(q, (size_t)n_tok * Q_DIM, scale);
        if (L->sa_k_norm) coh2_rmsnorm_per_head(k, L->sa_k_norm, n_tok, KV_SA, HD, eps);

        coh2_apply_rope_cached(q, n_tok, pos0, H, HD, c->rope_theta,
                               cc->dec_rope_cos, cc->dec_rope_sin, cc->dec_rope_max_pos);
        coh2_apply_rope_cached(k, n_tok, pos0, KV_SA, HD, c->rope_theta,
                               cc->dec_rope_cos, cc->dec_rope_sin, cc->dec_rope_max_pos);

        float *lk_base = dc->sa_k + (size_t)l * dc->max_seq * SA_DIM;
        float *lv_base = dc->sa_v + (size_t)l * dc->max_seq * SA_DIM;
        memcpy(lk_base + (size_t)pos0 * SA_DIM, k, (size_t)n_tok * SA_DIM * sizeof(float));
        memcpy(lv_base + (size_t)pos0 * SA_DIM, v, (size_t)n_tok * SA_DIM * sizeof(float));

        for (uint32_t t = 0u; t < n_tok; t++) {
            coh2_dec_gqa_attend(q + (size_t)t * Q_DIM, lk_base, lv_base,
                                pos0 + t + 1u, H, KV_SA, HD, SA_DIM,
                                scores, bws->sc_cap, att + (size_t)t * Q_DIM, bws->nt_cap);
        }

        rc = coh2_linear_cached(L->sa_o_w, L->sa_o_data, NULL, D, Q_DIM, att, proj, n_tok, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;
        coh2_add_inplace_f32(h_batch, proj, (size_t)n_tok * D);

        /* 2. Batched Cross-Attention over precomputed encoder K_ca/V_ca */
        q4_aud_rmsnorm(h_batch, L->norm_ca, xn, n_tok, D, eps);

        rc = coh2_linear_cached(L->ca_q_w, L->ca_q_data, NULL, Q_DIM, D, xn, q, n_tok, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;
        if (L->ca_q_norm) coh2_rmsnorm_per_head(q, L->ca_q_norm, n_tok, H, HD, eps);
        if (!L->ca_q_scale_folded) coh2_scale_inplace_f32(q, (size_t)n_tok * Q_DIM, scale);

        const float *ck_base = dc->ca_k + (size_t)l * dc->T_enc * dc->ca_kv_dim;
        const float *cv_base = dc->ca_v + (size_t)l * dc->T_enc * dc->ca_kv_dim;
        for (uint32_t t = 0u; t < n_tok; t++) {
            coh2_dec_gqa_attend(q + (size_t)t * Q_DIM, ck_base, cv_base,
                                dc->T_enc, H, KV_CA, HD, dc->ca_kv_dim,
                                scores, bws->sc_cap, att + (size_t)t * Q_DIM, bws->nt_cap);
        }

        rc = coh2_linear_cached(L->ca_o_w, L->ca_o_data, NULL, D, Q_DIM, att, proj, n_tok, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;
        coh2_add_inplace_f32(h_batch, proj, (size_t)n_tok * D);

        /* 3. Batched SwiGLU FFN */
        q4_aud_rmsnorm(h_batch, L->norm_ffn, xn, n_tok, D, eps);

        if (!L->ffn_gate_w || !L->ffn_gate_data || !L->ffn_up_w || !L->ffn_up_data ||
            L->ffn_gate_w->n_dims < 2u || L->ffn_up_w->n_dims < 2u) {
            rc = Q4_AUD_ERR_NOTFOUND;
            break;
        }
        if (L->ffn_gate_w->dims[0] != FFN || L->ffn_gate_w->dims[1] != D ||
            L->ffn_up_w->dims[0]   != FFN || L->ffn_up_w->dims[1]   != D) {
            rc = Q4_AUD_ERR_FORMAT;
            break;
        }
        {
            const uint8_t *w_gu[2]  = { L->ffn_gate_data, L->ffn_up_data };
            const uint32_t qt_gu[2] = { L->ffn_gate_w->qtype, L->ffn_up_w->qtype };
            const uint32_t n_gu[2]  = { FFN, FFN };
            const float   *b_gu[2]  = { NULL, NULL };
            float         *y_gu[2]  = { gate, up };
            q4_aud_gemm_multi(2u, w_gu, qt_gu, n_gu, b_gu, y_gu, n_tok, D, xn, ctx->n_threads);
        }
        const size_t n_inter = (size_t)n_tok * FFN;
        q4_aud_silu_inplace(gate, n_inter);
#if defined(__aarch64__)
        {
            size_t i = 0u;
            for (; i + 8u <= n_inter; i += 8u) {
                vst1q_f32(gate + i + 0u, vmulq_f32(vld1q_f32(gate + i + 0u), vld1q_f32(up + i + 0u)));
                vst1q_f32(gate + i + 4u, vmulq_f32(vld1q_f32(gate + i + 4u), vld1q_f32(up + i + 4u)));
            }
            for (; i < n_inter; i++) gate[i] *= up[i];
        }
#else
        for (size_t i = 0u; i < n_inter; i++) gate[i] *= up[i];
#endif

        rc = coh2_linear_cached(L->ffn_down_w, L->ffn_down_data, NULL, D, FFN, gate, proj, n_tok, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;
        coh2_add_inplace_f32(h_batch, proj, (size_t)n_tok * D);
    }

    if (!bws_opt) coh2_dec_batch_ws_free(&local_bws);
    return rc;
}

/* =========================================================================
 * 5. Duration-Aware Prompt Selection, Aho-Corasick Hotwords (#1833/#1841),
 *    Single-Chunk Decode & >35s Auto-Chunking
 * ========================================================================= */

/* Count alphanumeric / non-ASCII letter codepoints in a SentencePiece piece
 * (ignoring leading space / UTF-8 U+2581 '▁' and ASCII punctuation) for CrispASR #659. */
static uint32_t coh2_piece_alnum_count(const char *piece) {
    if (!piece) return 0u;
    const uint8_t *p = (const uint8_t *)piece;
    uint32_t cnt = 0u;
    while (*p) {
        if (p[0] < 0x80u) {
            if (isalnum((int)p[0])) cnt++;
            p++;
        } else if (p[0] == 0xE2u && p[1] == 0x96u && p[2] == 0x81u) {
            /* SentencePiece word-boundary marker U+2581 '▁' -> not alphanumeric */
            p += 3;
        } else {
            /* Multibyte UTF-8 letter (e.g. Arabic/CJK/Latin-ext): decode & skip Arabic marks/punct */
            uint32_t cp = 0u;
            size_t step = 1u;
            if ((p[0] & 0xE0u) == 0xC0u && p[1]) {
                cp = ((uint32_t)(p[0] & 0x1Fu) << 6) | (uint32_t)(p[1] & 0x3Fu);
                step = 2u;
            } else if ((p[0] & 0xF0u) == 0xE0u && p[1] && p[2]) {
                cp = ((uint32_t)(p[0] & 0x0Fu) << 12) | ((uint32_t)(p[1] & 0x3Fu) << 6) | (uint32_t)(p[2] & 0x3Fu);
                step = 3u;
            } else if ((p[0] & 0xF8u) == 0xF0u && p[1] && p[2] && p[3]) {
                cp = ((uint32_t)(p[0] & 0x07u) << 18) | ((uint32_t)(p[1] & 0x3Fu) << 12) |
                     ((uint32_t)(p[2] & 0x3Fu) << 6) | (uint32_t)(p[3] & 0x3Fu);
                step = 4u;
            }
            const bool is_ar_diacritic = (cp >= 0x064Bu && cp <= 0x065Fu) || cp == 0x0670u;
            const bool is_ar_punct     = (cp == 0x060Cu || cp == 0x061Bu || cp == 0x061Fu || cp == 0x0640u);
            if (!is_ar_diacritic && !is_ar_punct && cp >= 0x00C0u) {
                cnt++;
            }
            p += step;
        }
    }
    return cnt;
}

static bool coh2_piece_matches_prefix(const char *piece, const char *str, size_t rem_len, size_t *out_len) {
    if (!piece || !piece[0] || !str || rem_len == 0u) return false;
    if (coh2_is_special_piece(piece)) return false;
    const size_t plen = strlen(piece);
    if (plen == 0u || plen > rem_len) return false;
    for (size_t i = 0u; i < plen; i++) {
        const unsigned char a = (unsigned char)piece[i];
        const unsigned char b = (unsigned char)str[i];
        if (a < 0x80u && b < 0x80u) {
            if (tolower(a) != tolower(b)) return false;
        } else if (a != b) {
            return false;
        }
    }
    *out_len = plen;
    return true;
}

/* Greedy longest-match vocab piece tokenizer for hotwords (0 external deps). */
static uint32_t coh2_tokenize_hotword(const coh2_vocab_t *vocab,
                                      const char *phrase,
                                      size_t phrase_len,
                                      uint32_t out_ids[COH2_AC_MAX_PIECES]) {
    if (!vocab || !vocab->pieces || vocab->count == 0u || !phrase || phrase_len == 0u) return 0u;
    size_t pos = 0u;
    uint32_t n = 0u;
    while (pos < phrase_len && n < COH2_AC_MAX_PIECES) {
        size_t best_len = 0u;
        uint32_t best_id = UINT32_MAX;
        const size_t rem = phrase_len - pos;
        for (uint32_t id = 0u; id < vocab->count; id++) {
            size_t mlen = 0u;
            if (coh2_piece_matches_prefix(vocab->pieces[id], phrase + pos, rem, &mlen) && mlen > best_len) {
                best_len = mlen;
                best_id  = id;
            }
        }
        if (best_id == UINT32_MAX || best_len == 0u) return 0u;
        out_ids[n++] = best_id;
        pos += best_len;
    }
    return (pos == phrase_len) ? n : 0u;
}

static uint32_t coh2_ac_find_edge(const coh2_ac_t *ac, uint32_t state, uint32_t tok_id) {
    uint32_t ei = ac->first_edge[state];
    while (ei != UINT32_MAX) {
        if (ac->edges[ei].tok_id == tok_id) return ei;
        ei = ac->edges[ei].next_edge;
    }
    return UINT32_MAX;
}

static void coh2_ac_insert_seq(coh2_ac_t *ac,
                               const coh2_vocab_t *vocab,
                               const uint32_t *ids,
                               uint32_t n_ids) {
    if (!ac || !ids || n_ids == 0u) return;
    /* CrispASR #659: refuse single-token hotwords whose sole piece has < 2 alnum chars */
    if (n_ids == 1u &&
        (ids[0] >= vocab->count || coh2_piece_alnum_count(vocab->pieces[ids[0]]) < 2u)) {
        return;
    }
    uint32_t cur = 0u;
    for (uint32_t i = 0u; i < n_ids; i++) {
        const uint32_t tid = ids[i];
        uint32_t ei = coh2_ac_find_edge(ac, cur, tid);
        if (ei != UINT32_MAX) {
            cur = ac->edges[ei].next_state;
        } else {
            if (ac->n_states >= COH2_AC_MAX_STATES || ac->n_edges >= COH2_AC_MAX_EDGES) return;
            const uint32_t ns = ac->n_states++;
            const uint32_t ne = ac->n_edges++;
            ac->first_edge[ns] = UINT32_MAX;
            ac->fail[ns] = 0u;
            ac->is_terminal[ns] = 0u;
            ac->edges[ne].tok_id     = tid;
            ac->edges[ne].next_state = ns;
            ac->edges[ne].next_edge  = ac->first_edge[cur];
            ac->edges[ne].root_safe  = (tid < vocab->count) &&
                                       (coh2_piece_alnum_count(vocab->pieces[tid]) >= 2u);
            ac->first_edge[cur] = ne;
            cur = ns;
        }
    }
    ac->is_terminal[cur] = 1u;
}

static void coh2_ac_insert_variants(coh2_ac_t *ac,
                                    const coh2_vocab_t *vocab,
                                    const char *ws,
                                    size_t wlen) {
    if (!ac || !vocab || !ws || wlen < 2u || wlen >= 120u) return;
    char forms[3][120];
    uint32_t n_forms = 0u;

    /* 1. Exact form */
    memcpy(forms[0], ws, wlen);
    forms[0][wlen] = '\0';
    n_forms = 1u;

    /* 2. ASCII lowercase form */
    char lo[120];
    for (size_t i = 0u; i < wlen; i++) lo[i] = (char)tolower((unsigned char)ws[i]);
    lo[wlen] = '\0';
    if (strcmp(lo, forms[0]) != 0) {
        memcpy(forms[n_forms++], lo, wlen + 1u);
    }

    /* 3. ASCII capitalized form */
    char cap[120];
    memcpy(cap, lo, wlen + 1u);
    cap[0] = (char)toupper((unsigned char)cap[0]);
    bool dup_cap = false;
    for (uint32_t k = 0u; k < n_forms; k++) {
        if (strcmp(cap, forms[k]) == 0) { dup_cap = true; break; }
    }
    if (!dup_cap) memcpy(forms[n_forms++], cap, wlen + 1u);

    for (uint32_t f = 0u; f < n_forms; f++) {
        uint32_t ids[COH2_AC_MAX_PIECES];
        uint32_t n_ids = coh2_tokenize_hotword(vocab, forms[f], wlen, ids);
        if (n_ids > 0u) coh2_ac_insert_seq(ac, vocab, ids, n_ids);

        /* Also insert leading-space SentencePiece variant (" " + word) */
        char spaced[128];
        spaced[0] = ' ';
        memcpy(spaced + 1, forms[f], wlen);
        spaced[wlen + 1u] = '\0';
        uint32_t sids[COH2_AC_MAX_PIECES];
        uint32_t n_sids = coh2_tokenize_hotword(vocab, spaced, wlen + 1u, sids);
        if (n_sids > 0u) coh2_ac_insert_seq(ac, vocab, sids, n_sids);
    }
}

static int coh2_ac_build(const coh2_vocab_t *vocab,
                         const char *hotwords_csv,
                         float boost_score,
                         coh2_ac_t **out_ac) {
    if (!out_ac) return Q4_AUD_ERR_ARG;
    *out_ac = NULL;
    if (!hotwords_csv || !hotwords_csv[0]) return Q4_AUD_OK;
    if (!isfinite(boost_score) || boost_score <= 0.0f) return Q4_AUD_ERR_ARG;
    if (boost_score > COH2_AC_MAX_BOOST) boost_score = COH2_AC_MAX_BOOST;

    coh2_ac_t *ac = (coh2_ac_t *)calloc(1u, sizeof(*ac));
    if (!ac) return Q4_AUD_ERR_OOM;
    ac->first_edge[0] = UINT32_MAX;
    ac->n_states = 1u;
    ac->n_edges  = 0u;
    ac->boost    = boost_score;

    const char *p = hotwords_csv;
    uint32_t n_words = 0u;
    while (*p && n_words < COH2_AC_MAX_WORDS) {
        while (*p == ' ' || *p == '\t' || *p == ',' || *p == '|' || *p == '\n' || *p == '\r') p++;
        if (!*p || *p == ';') break;
        const char *ws = p;
        while (*p && *p != ',' && *p != '|' && *p != '\n' && *p != '\r' && *p != ';') p++;
        const char *we = p;
        while (we > ws && (we[-1] == ' ' || we[-1] == '\t')) we--;
        const size_t wlen = (size_t)(we - ws);
        if (wlen >= 2u && wlen < 120u) {
            coh2_ac_insert_variants(ac, vocab, ws, wlen);
            n_words++;
        }
    }

    if (ac->n_states <= 1u) {
        free(ac);
        return Q4_AUD_OK;
    }

    /* BFS failure link construction */
    uint32_t queue[COH2_AC_MAX_STATES];
    uint32_t qh = 0u, qt = 0u;
    for (uint32_t ei = ac->first_edge[0]; ei != UINT32_MAX; ei = ac->edges[ei].next_edge) {
        const uint32_t ns = ac->edges[ei].next_state;
        ac->fail[ns] = 0u;
        if (qt < COH2_AC_MAX_STATES) queue[qt++] = ns;
    }
    while (qh < qt) {
        const uint32_t u = queue[qh++];
        for (uint32_t ei = ac->first_edge[u]; ei != UINT32_MAX; ei = ac->edges[ei].next_edge) {
            const uint32_t v   = ac->edges[ei].next_state;
            const uint32_t tid = ac->edges[ei].tok_id;
            uint32_t f = ac->fail[u];
            while (f != 0u && coh2_ac_find_edge(ac, f, tid) == UINT32_MAX) {
                f = ac->fail[f];
            }
            const uint32_t fe = coh2_ac_find_edge(ac, f, tid);
            ac->fail[v] = (fe != UINT32_MAX && ac->edges[fe].next_state != v)
                        ? ac->edges[fe].next_state
                        : 0u;
            if (qt < COH2_AC_MAX_STATES) queue[qt++] = v;
        }
    }

    *out_ac = ac;
    return Q4_AUD_OK;
}

static uint32_t coh2_ac_step(const coh2_ac_t *ac, uint32_t state, uint32_t tok_id) {
    if (!ac || ac->n_states <= 1u) return 0u;
    uint32_t s = state;
    uint32_t guard = 0u;
    while (s != 0u && coh2_ac_find_edge(ac, s, tok_id) == UINT32_MAX && guard++ < COH2_AC_MAX_STATES) {
        const uint32_t f = ac->fail[s];
        if (f == s) { s = 0u; break; }
        s = f;
    }
    const uint32_t ei = coh2_ac_find_edge(ac, s, tok_id);
    if (ei == UINT32_MAX) return 0u;
    const uint32_t ns = ac->edges[ei].next_state;
    /* Suffix-overlap loop guard: if we completed a terminal leaf with no deeper extensions,
     * reset to root state 0 so suffix-overlapping tokens cannot loop indefinitely. */
    if (ac->is_terminal[ns] && ac->first_edge[ns] == UINT32_MAX) return 0u;
    return ns;
}

static void coh2_ac_apply_logits(const coh2_ac_t *ac, uint32_t state, float *logits, uint32_t V) {
    if (!ac || ac->n_states <= 1u || !logits) return;
    /* Track best bonus per token along the failure chain (start = +score, continuation = +2*score)
     * with explicit visited-state bitset & suffix-overlap loop guard (#1833 / #1841 / #659). */
    uint32_t seen_tok[128];
    float    seen_val[128];
    uint32_t n_seen = 0u;
    uint64_t visited[(COH2_AC_MAX_STATES + 63u) / 64u];
    memset(visited, 0, sizeof(visited));

    uint32_t s = state;
    for (uint32_t hops = 0u; hops < COH2_AC_MAX_STATES; hops++) {
        if (s >= ac->n_states) break;
        if ((visited[s >> 6] & (1ULL << (s & 63u))) != 0ULL) break;
        visited[s >> 6] |= (1ULL << (s & 63u));

        /* Continuation states (s > 0) receive +2x boost; root starts (s == 0) receive +1x boost */
        const float bonus = (s == 0u) ? ac->boost : (2.0f * ac->boost);
        for (uint32_t ei = ac->first_edge[s]; ei != UINT32_MAX; ei = ac->edges[ei].next_edge) {
            const coh2_ac_edge_t *e = &ac->edges[ei];
            /* CrispASR #659: never boost <2-alnum first pieces from root state 0 */
            if (s == 0u && !e->root_safe) continue;
            /* Suffix-overlap self-loop guard on terminal state */
            if (ac->is_terminal[state] && e->next_state == state) continue;
            if (e->tok_id >= V) continue;

            uint32_t slot = UINT32_MAX;
            for (uint32_t k = 0u; k < n_seen; k++) {
                if (seen_tok[k] == e->tok_id) { slot = k; break; }
            }
            if (slot != UINT32_MAX) {
                if (bonus > seen_val[slot]) seen_val[slot] = bonus;
            } else if (n_seen < 128u) {
                seen_tok[n_seen] = e->tok_id;
                seen_val[n_seen] = bonus;
                n_seen++;
            }
        }
        if (s == 0u) break;
        const uint32_t next_s = ac->fail[s];
        if (next_s == s) break;
        s = next_s;
    }

    for (uint32_t k = 0u; k < n_seen; k++) {
        logits[seen_tok[k]] += seen_val[k];
    }
}

/* Parse optional ";hotwords=w1|w2;hw_score=2.5" from lang_hint_opt cleanly without JNI ABI change. */
static bool coh2_extract_hint_hotwords(const char *lang_hint_opt,
                                       char *out_hw,
                                       size_t hw_cap,
                                       float *out_score) {
    if (out_hw && hw_cap > 0u) out_hw[0] = '\0';
    if (out_score) *out_score = 2.0f;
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
            if (v > COH2_AC_MAX_BOOST) v = COH2_AC_MAX_BOOST;
            *out_score = v;
        }
    }
    return true;
}

static void coh2_select_prompt_tokens(const coh2_cfg_t *c,
                                      const char *lang_hint_opt,
                                      double chunk_sec,
                                      uint32_t out_prompt[6],
                                      char out_prompt_lang_opt[16]) {
    /* Parse optional ",verbatim" / ",clean" suffix and base language hint (ignoring ";hotwords=...") */
    char base[32] = {0};
    bool use_verbatim = false;
    const char *resolved_lang = "auto";

    if (lang_hint_opt && lang_hint_opt[0]) {
        const char *semi  = strchr(lang_hint_opt, ';');
        const char *comma = strchr(lang_hint_opt, ',');
        if (semi && comma && comma > semi) comma = NULL;
        const char *stop = comma ? comma : semi;
        size_t blen = stop ? (size_t)(stop - lang_hint_opt) : strlen(lang_hint_opt);
        if (blen >= sizeof(base)) blen = sizeof(base) - 1u;
        for (size_t i = 0u; i < blen; i++) {
            base[i] = (char)tolower((unsigned char)lang_hint_opt[i]);
        }
        base[blen] = '\0';
        if (comma) {
            const char *suf = comma + 1;
            while (*suf == ' ') suf++;
            if (strncmp(suf, "verbatim", 8u) == 0 || strncmp(suf, "VERBATIM", 8u) == 0) {
                use_verbatim = true;
            }
        }
    }

    /* Duration-aware language token routing (#1563):
     *   - >= 4.0s auto -> <|unklang|> (-5.83 pp AR-EN code-switching & -2.30 pp dialectal AR!)
     *   - <  4.0s auto -> explicit fallback ("auto:ar" -> <|ar|>, "auto"/"auto:en" -> <|en|>)
     *                     avoiding the +2.29 pp Nano short-clip auto-LID error! */
    uint32_t lang_id = c->en_id;
    if (base[0] == '\0' || strcmp(base, "auto") == 0) {
        if (chunk_sec >= 4.0) {
            lang_id = c->unklang_id;
        } else {
            lang_id = c->en_id;
            resolved_lang = "en";
        }
    } else if (strncmp(base, "auto:", 5u) == 0) {
        if (chunk_sec >= 4.0) {
            lang_id = c->unklang_id;
        } else {
            const char *fb = base + 5;
            if (coh2_lookup_lang(c, fb, &lang_id)) {
                resolved_lang = fb;
            } else if (strcmp(fb, "ar") == 0) {
                lang_id = c->ar_id;
                resolved_lang = "ar";
            } else {
                lang_id = c->en_id;
                resolved_lang = "en";
            }
        }
    } else {
        if (coh2_lookup_lang(c, base, &lang_id)) {
            resolved_lang = base;
        } else if (strcmp(base, "ar") == 0) {
            lang_id = c->ar_id;
            resolved_lang = "ar";
        } else if (strcmp(base, "en") == 0) {
            lang_id = c->en_id;
            resolved_lang = "en";
        } else {
            lang_id = c->unklang_id;
        }
    }

    if (out_prompt_lang_opt) {
        (void)coh2_sanitize_lang_copy(resolved_lang, out_prompt_lang_opt, true);
    }

    const uint32_t mode_id = use_verbatim ? c->verbatim_id : c->clean_id;
    uint32_t raw[6] = {
        c->decoder_start_id,
        c->startofcontext_id,
        c->startoftranscript_id,
        c->pnc_id,
        mode_id,
        lang_id
    };
    for (int i = 0; i < 6; i++) {
        out_prompt[i] = (raw[i] < c->vocab_size) ? raw[i] : 0u;
    }
}

static void coh2_find_aux_ctc(const q4_audio_file_t *f,
                              const q4_audio_tensor_entry_t **out_w,
                              const q4_audio_tensor_entry_t **out_b) {
    static const char *const k_w_names[] = {
        "align.ctc.L8.w", "aux_ctc.proj.w", "aux_ctc.w", "aux_ctc.weight",
        "aux_ctc.decoder.w", "enc.aux_ctc.w", "aux_ctc.linear.w"
    };
    static const char *const k_b_names[] = {
        "align.ctc.L8.b", "aux_ctc.proj.b", "aux_ctc.b", "aux_ctc.bias",
        "aux_ctc.decoder.b", "enc.aux_ctc.b", "aux_ctc.linear.b"
    };
    if (out_w) *out_w = NULL;
    if (out_b) *out_b = NULL;
    if (!f) return;
    for (size_t i = 0u; i < sizeof(k_w_names) / sizeof(k_w_names[0]); i++) {
        const q4_audio_tensor_entry_t *tw = q4_aud_find_tensor(f, k_w_names[i]);
        if (tw) {
            if (out_w) *out_w = tw;
            break;
        }
    }
    for (size_t i = 0u; i < sizeof(k_b_names) / sizeof(k_b_names[0]); i++) {
        const q4_audio_tensor_entry_t *tb = q4_aud_find_tensor(f, k_b_names[i]);
        if (tb) {
            if (out_b) *out_b = tb;
            break;
        }
    }
}

typedef struct coh2_ctc_run_s {
    uint32_t token_id;
    uint32_t start_f;
    uint32_t end_f;   /* exclusive frame index */
    float    prob_sum;
    uint32_t n_frames;
} coh2_ctc_run_t;

typedef struct coh2_ctc_lsm_ctx_s {
    const float    *logits;
    float          *comp_lp;    /* [T_enc, n_cols] when compacted, else NULL */
    float          *full_lp;    /* in-place [T_enc, V] when full, else NULL */
    const uint32_t *col_ids;    /* [n_cols]: col 0 = blank, 1..U = unique transcript tokens */
    uint32_t        T_enc;
    uint32_t        V;
    uint32_t        n_cols;
} coh2_ctc_lsm_ctx_t;

static void coh2_ctc_lsm_worker(void *arg, int tid, int n_threads) {
    coh2_ctc_lsm_ctx_t *p = (coh2_ctc_lsm_ctx_t *)arg;
    const uint32_t T = p->T_enc;
    const uint32_t V = p->V;
    const uint32_t chunk = (T + (uint32_t)n_threads - 1u) / (uint32_t)n_threads;
    const uint32_t t0 = (uint32_t)tid * chunk;
    uint32_t t1 = t0 + chunk;
    if (t1 > T) t1 = T;
    for (uint32_t t = t0; t < t1; t++) {
        const float *row = p->logits + (size_t)t * V;
        float mx = row[0];
        for (uint32_t v = 1u; v < V; v++) {
            if (row[v] > mx) mx = row[v];
        }
        double s = 0.0;
        for (uint32_t v = 0u; v < V; v++) s += exp((double)(row[v] - mx));
        const float lse = mx + (float)log(s > 1e-30 ? s : 1e-30);
        if (p->comp_lp && p->col_ids) {
            float *dst = p->comp_lp + (size_t)t * p->n_cols;
            for (uint32_t c = 0u; c < p->n_cols; c++) {
                dst[c] = row[p->col_ids[c]] - lse;
            }
        } else if (p->full_lp) {
            float *dst = p->full_lp + (size_t)t * V;
            for (uint32_t v = 0u; v < V; v++) dst[v] = row[v] - lse;
        }
    }
}

/* #1594 10 ms Acoustic Boundary Refinement DP:
 * Refines coarse word start/end anchors onto an exact 10 ms (160-sample @ 16 kHz) frame grid
 * maximizing monotonic log-sigmoid onset/offset acoustic contrast with proximity penalty.
 * Zero extra weights required (+0 B on Nano pack), strictly monotonic, and O(W * window). */
static void coh2_refine_word_boundaries_10ms(const float *pcm_16k,
                                             size_t n_samples,
                                             uint32_t sample_rate,
                                             uint32_t chunk_dur_ms,
                                             uint32_t offset_ms,
                                             q4_asr_segment_t *segs,
                                             uint32_t n_segs) {
    if (!pcm_16k || n_samples == 0u || sample_rate < 1000u || !segs || n_segs == 0u) return;
    const uint32_t hop = sample_rate / 100u; /* exact 10 ms hop (160 samples @ 16 kHz) */
    if (hop == 0u || n_samples < hop) return;
    const uint32_t F = (uint32_t)(n_samples / (size_t)hop);
    if (F < 2u || F > 60000u) return;

    float *log_e = (float *)malloc((size_t)F * sizeof(float));
    float *bnd_logits = (float *)malloc((size_t)F * 2u * sizeof(float));
    if (!log_e || !bnd_logits) {
        free(log_e);
        free(bnd_logits);
        return;
    }

    float min_e = 1e30f, max_e = -1e30f;
    for (uint32_t f = 0u; f < F; f++) {
        const float *fp = pcm_16k + (size_t)f * hop;
        double sum_sq = 0.0;
        for (uint32_t j = 0u; j < hop; j++) {
            const float s = fp[j];
            if (isfinite(s)) sum_sq += (double)s * (double)s;
        }
        const float e = logf((float)(sum_sq / (double)hop) + 1e-10f);
        log_e[f] = e;
        if (e < min_e) min_e = e;
        if (e > max_e) max_e = e;
    }

    /* Compute 10 ms start (ch 0) and end (ch 1) acoustic boundary logits */
    const float span = (max_e - min_e > 1e-3f) ? (max_e - min_e) : 1.0f;
    const float mid  = min_e + 0.30f * span;
    for (uint32_t f = 0u; f < F; f++) {
        const float e_prev = (f > 0u) ? log_e[f - 1u] : min_e;
        const float e_cur  = log_e[f];
        const float e_next = (f + 1u < F) ? log_e[f + 1u] : min_e;
        /* Word onset: energy rises from f-1 -> f and frame f sits above noise floor */
        const float start_logit = 1.5f * ((e_cur - e_prev) / span) + 1.0f * ((e_cur - mid) / span);
        /* Word offset: energy falls from f-1 -> f (or f -> f+1) */
        const float end_logit   = 1.5f * ((e_prev - e_next) / span) + 0.5f * ((e_prev - mid) / span);
        bnd_logits[(size_t)f * 2u + 0u] = start_logit;
        bnd_logits[(size_t)f * 2u + 1u] = end_logit;
    }
    free(log_e);

    const int window       = 12;    /* +/- 120 ms search radius around CTC/VAD anchor */
    const int min_duration = 1;     /* >= 10 ms per word */
    const double penalty   = 0.08;  /* quadratic/linear anchor deviation penalty per 10 ms */
    const uint32_t B       = n_segs * 2u;
    const int stride       = 2 * window + 1;

    double *prev_dp = (double *)malloc((size_t)stride * sizeof(double));
    double *cur_dp  = (double *)malloc((size_t)stride * sizeof(double));
    double *run_max = (double *)malloc((size_t)stride * sizeof(double));
    int    *run_idx = (int *)malloc((size_t)stride * sizeof(int));
    int    *starts  = (int *)malloc((size_t)B * sizeof(int));
    int    *lens    = (int *)malloc((size_t)B * sizeof(int));
    int    *back    = (int *)malloc((size_t)B * (size_t)stride * sizeof(int));
    if (!prev_dp || !cur_dp || !run_max || !run_idx || !starts || !lens || !back) {
        free(bnd_logits); free(prev_dp); free(cur_dp); free(run_max);
        free(run_idx); free(starts); free(lens); free(back);
        return;
    }

    int prev_low = 0, prev_len = 0;
    bool feasible = true;
    for (uint32_t b = 0u; b < B; b++) {
        const q4_asr_segment_t *sg = &segs[b >> 1];
        const uint32_t rel_ms = ((b & 1u) ? sg->end_ms : sg->start_ms) >= offset_ms
                              ? (((b & 1u) ? sg->end_ms : sg->start_ms) - offset_ms)
                              : 0u;
        int anchor = (int)((rel_ms + 5u) / 10u);
        if (anchor < 0) anchor = 0;
        if (anchor > (int)F) anchor = (int)F;
        int low  = anchor - window; if (low < 0) low = 0;
        int high = anchor + window; if (high > (int)F) high = (int)F;
        const int len = high - low + 1;
        if (len <= 0 || len > stride) { feasible = false; break; }

        if (b > 0u) {
            for (int i = 0; i < prev_len; i++) {
                if (i == 0 || prev_dp[i] >= run_max[i - 1]) {
                    run_max[i] = prev_dp[i];
                    run_idx[i] = i;
                } else {
                    run_max[i] = run_max[i - 1];
                    run_idx[i] = run_idx[i - 1];
                }
            }
        }

        double best_row = -1e18;
        int *brow = back + (size_t)b * (size_t)stride;
        for (int idx = 0; idx < len; idx++) {
            const int pos = low + idx;
            const int fidx = (pos < (int)F) ? pos : ((int)F - 1);
            const float v = bnd_logits[(size_t)fidx * 2u + (b & 1u)];
            const float log_sig = -((v < 0.0f) ? -v : 0.0f) - log1pf(expf(-fabsf(v)));
            const double sc = (double)log_sig - penalty * (double)abs(pos - anchor);
            if (b == 0u) {
                cur_dp[idx] = sc;
                brow[idx]   = pos;
            } else {
                int latest = pos - ((b & 1u) ? min_duration : 0) - prev_low;
                if (latest >= prev_len) latest = prev_len - 1;
                if (latest >= 0 && run_max[latest] > -5e17) {
                    cur_dp[idx] = sc + run_max[latest];
                    brow[idx]   = prev_low + run_idx[latest];
                } else {
                    cur_dp[idx] = -1e18;
                    brow[idx]   = prev_low;
                }
            }
            if (cur_dp[idx] > best_row) best_row = cur_dp[idx];
        }
        if (best_row < -5e17) { feasible = false; break; }
        starts[b] = low;
        lens[b]   = len;
        memcpy(prev_dp, cur_dp, (size_t)len * sizeof(double));
        prev_low = low;
        prev_len = len;
    }

    if (feasible && prev_len > 0) {
        int best_i = 0;
        for (int i = 1; i < prev_len; i++) {
            if (prev_dp[i] > prev_dp[best_i]) best_i = i;
        }
        int pos = prev_low + best_i;
        for (uint32_t b = B; b-- > 0u;) {
            uint32_t ms = (uint32_t)pos * 10u;
            if (ms > chunk_dur_ms) ms = chunk_dur_ms;
            if (b & 1u) segs[b >> 1].end_ms   = offset_ms + ms;
            else        segs[b >> 1].start_ms = offset_ms + ms;
            if (b > 0u) {
                const int idx = pos - starts[b];
                if (idx >= 0 && idx < lens[b]) {
                    pos = back[(size_t)b * (size_t)stride + (size_t)idx];
                }
            }
        }
        /* Final monotonicity safety clamp */
        uint32_t prev_end = offset_ms;
        for (uint32_t i = 0u; i < n_segs; i++) {
            if (segs[i].start_ms < prev_end) segs[i].start_ms = prev_end;
            if (segs[i].end_ms < segs[i].start_ms) segs[i].end_ms = segs[i].start_ms;
            prev_end = segs[i].end_ms;
        }
    }

    free(bnd_logits); free(prev_dp); free(cur_dp); free(run_max);
    free(run_idx); free(starts); free(lens); free(back);
}

static int coh2_align_aux_ctc(const q4_asr_cohere2_ctx_t *ctx,
                              const float *enc_out,
                              uint32_t T_enc,
                              const uint32_t *gids,
                              uint32_t n_gen,
                              uint32_t chunk_dur_ms,
                              uint32_t offset_ms,
                              q4_asr_segment_t **out_segs,
                              uint32_t *out_n_segs) {
    *out_segs   = NULL;
    *out_n_segs = 0u;
    if (!ctx || !enc_out || T_enc == 0u) return Q4_AUD_OK;

    const coh2_cfg_t *c = &ctx->cfg;
    const q4_audio_file_t *f = ctx->file;
    const q4_audio_tensor_entry_t *ctc_w = NULL, *ctc_b = NULL;
    coh2_find_aux_ctc(f, &ctc_w, &ctc_b);
    if (!ctc_w || ctc_w->n_dims < 2u || ctc_w->dims[1] != c->enc_dim || ctc_w->dims[0] < 2u) {
        return Q4_AUD_OK; /* optional head absent -> caller uses VAD fallback */
    }

    const uint32_t V = ctc_w->dims[0];
    uint32_t blank_id = 0u;
    if (c->has_aux_ctc_blank_id && c->aux_ctc_blank_id < V) {
        blank_id = c->aux_ctc_blank_id;
    } else if (V == c->vocab_size + 1u) {
        blank_id = c->vocab_size;
    } else if (c->pad_id < V) {
        blank_id = c->pad_id;
    } else {
        blank_id = 0u;
    }

    float *lp = (float *)malloc((size_t)T_enc * V * sizeof(float));
    if (!lp) return Q4_AUD_ERR_OOM;
    int rc = q4_aud_linear_tensor(f, ctc_w, ctc_b, enc_out, lp, T_enc, ctx->n_threads);
    if (rc != Q4_AUD_OK) { free(lp); return rc; }

    /* Filter non-special decoded tokens for CTC Forced Viterbi Alignment */
    uint32_t *toks = (n_gen > 0u) ? (uint32_t *)malloc((size_t)n_gen * sizeof(uint32_t)) : NULL;
    uint32_t M = 0u;
    bool viterbi_ok = (toks != NULL && n_gen > 0u);
    if (viterbi_ok) {
        for (uint32_t i = 0u; i < n_gen; i++) {
            const uint32_t id = gids[i];
            if (!ctx->vocab.pieces || id >= ctx->vocab.count || !ctx->vocab.pieces[id]) continue;
            if (coh2_is_special_piece(ctx->vocab.pieces[id])) continue;
            if (id >= V || id == blank_id) { viterbi_ok = false; break; }
            toks[M++] = id;
        }
        if (M == 0u) viterbi_ok = false;
    }
    if (viterbi_ok) {
        uint32_t min_f = M;
        for (uint32_t k = 1u; k < M; k++) {
            if (toks[k] == toks[k - 1u]) min_f++;
        }
        if (T_enc < min_f) viterbi_ok = false;
    }

    coh2_ctc_run_t *runs = (coh2_ctc_run_t *)calloc((size_t)(T_enc + M + 1u), sizeof(*runs));
    uint32_t n_runs = 0u;
    if (!runs) { free(lp); free(toks); return Q4_AUD_ERR_OOM; }

    /* #1654 Optimization: when Viterbi is feasible, compact log-softmax to ONLY (U+1) columns
     * {blank_id} U {unique transcript token IDs} on ctx->n_threads instead of scanning all V! */
    if (viterbi_ok) {
        uint32_t *col_ids = (uint32_t *)malloc((size_t)(M + 1u) * sizeof(uint32_t));
        uint32_t *tok_col = (uint32_t *)malloc((size_t)M * sizeof(uint32_t));
        uint32_t n_cols = 0u;
        if (col_ids && tok_col) {
            col_ids[n_cols++] = blank_id;
            for (uint32_t k = 0u; k < M; k++) {
                uint32_t found = UINT32_MAX;
                for (uint32_t cidx = 1u; cidx < n_cols; cidx++) {
                    if (col_ids[cidx] == toks[k]) { found = cidx; break; }
                }
                if (found == UINT32_MAX) {
                    found = n_cols;
                    col_ids[n_cols++] = toks[k];
                }
                tok_col[k] = found;
            }
        }
        float *comp_lp = (col_ids && tok_col)
                       ? (float *)malloc((size_t)T_enc * n_cols * sizeof(float))
                       : NULL;
        if (comp_lp) {
            coh2_ctc_lsm_ctx_t lctx = { lp, comp_lp, NULL, col_ids, T_enc, V, n_cols };
            const int nt = (ctx->n_threads > 1 && T_enc >= 32u) ? ctx->n_threads : 1;
            if (nt > 1) q4_aud_parallel_for(coh2_ctc_lsm_worker, &lctx, nt);
            else        coh2_ctc_lsm_worker(&lctx, 0, 1);

            /* Exact CTC Forced Viterbi Alignment on compacted [0=blank, 1..U] columns */
            const uint32_t L = 2u * M + 1u;
            uint32_t *S       = (uint32_t *)malloc((size_t)L * sizeof(uint32_t));
            float    *dp_prev = (float *)malloc((size_t)L * sizeof(float));
            float    *dp_cur  = (float *)malloc((size_t)L * sizeof(float));
            uint32_t *bp      = (uint32_t *)malloc((size_t)T_enc * L * sizeof(uint32_t));
            uint32_t *path    = (uint32_t *)malloc((size_t)T_enc * sizeof(uint32_t));
            if (S && dp_prev && dp_cur && bp && path) {
                for (uint32_t s = 0u; s < L; s++) {
                    S[s] = ((s & 1u) == 0u) ? 0u : tok_col[s >> 1];
                    dp_prev[s] = -1e30f;
                }
                dp_prev[0] = comp_lp[S[0]];
                if (L > 1u) dp_prev[1] = comp_lp[S[1]];
                for (uint32_t s = 0u; s < L; s++) bp[s] = s;

                for (uint32_t t = 1u; t < T_enc; t++) {
                    const float *lrow = comp_lp + (size_t)t * n_cols;
                    uint32_t *bprow   = bp + (size_t)t * L;
                    for (uint32_t s = 0u; s < L; s++) {
                        float best_v = dp_prev[s];
                        uint32_t best_p = s;
                        if (s >= 1u && dp_prev[s - 1u] > best_v) {
                            best_v = dp_prev[s - 1u];
                            best_p = s - 1u;
                        }
                        if (s >= 2u && (s & 1u) != 0u && S[s] != S[s - 2u] && dp_prev[s - 2u] > best_v) {
                            best_v = dp_prev[s - 2u];
                            best_p = s - 2u;
                        }
                        dp_cur[s] = (best_v > -1e29f) ? (best_v + lrow[S[s]]) : -1e30f;
                        bprow[s]  = best_p;
                    }
                    memcpy(dp_prev, dp_cur, (size_t)L * sizeof(float));
                }

                uint32_t cur_s = (L >= 2u && dp_prev[L - 2u] > dp_prev[L - 1u]) ? (L - 2u) : (L - 1u);
                for (uint32_t t = T_enc; t > 0u; t--) {
                    path[t - 1u] = cur_s;
                    cur_s = bp[(size_t)(t - 1u) * L + cur_s];
                }

                for (uint32_t k = 0u; k < M; k++) {
                    const uint32_t target_s = 2u * k + 1u;
                    const uint32_t cidx = tok_col[k];
                    uint32_t f0 = T_enc, f1 = 0u, nf = 0u;
                    float psum = 0.0f;
                    for (uint32_t t = 0u; t < T_enc; t++) {
                        if (path[t] == target_s) {
                            if (f0 == T_enc) f0 = t;
                            f1 = t + 1u;
                            psum += expf(comp_lp[(size_t)t * n_cols + cidx]);
                            nf++;
                        }
                    }
                    if (nf > 0u) {
                        runs[n_runs].token_id = toks[k];
                        runs[n_runs].start_f  = f0;
                        runs[n_runs].end_f    = f1;
                        runs[n_runs].prob_sum = psum;
                        runs[n_runs].n_frames = nf;
                        n_runs++;
                    }
                }
            }
            free(S); free(dp_prev); free(dp_cur); free(bp); free(path);
        }
        free(comp_lp);
        free(col_ids);
        free(tok_col);
    }

    if (n_runs == 0u) {
        /* Fallback: threaded full log-softmax + CTC greedy frame collapse */
        coh2_ctc_lsm_ctx_t lctx = { lp, NULL, lp, NULL, T_enc, V, V };
        const int nt = (ctx->n_threads > 1 && T_enc >= 32u) ? ctx->n_threads : 1;
        if (nt > 1) q4_aud_parallel_for(coh2_ctc_lsm_worker, &lctx, nt);
        else        coh2_ctc_lsm_worker(&lctx, 0, 1);
        uint32_t prev_id = blank_id;
        for (uint32_t t = 0u; t < T_enc; t++) {
            const float *lrow = lp + (size_t)t * V;
            uint32_t best = 0u;
            float best_lp = lrow[0];
            for (uint32_t v = 1u; v < V; v++) {
                if (lrow[v] > best_lp) { best_lp = lrow[v]; best = v; }
            }
            const float p = expf(best_lp);
            if (best == blank_id) {
                prev_id = blank_id;
                continue;
            }
            if (best == prev_id && n_runs > 0u && runs[n_runs - 1u].token_id == best) {
                runs[n_runs - 1u].end_f = t + 1u;
                runs[n_runs - 1u].prob_sum += p;
                runs[n_runs - 1u].n_frames++;
            } else {
                prev_id = best;
                if (ctx->vocab.pieces && best < ctx->vocab.count && ctx->vocab.pieces[best] &&
                    !coh2_is_special_piece(ctx->vocab.pieces[best])) {
                    runs[n_runs].token_id = best;
                    runs[n_runs].start_f  = t;
                    runs[n_runs].end_f    = t + 1u;
                    runs[n_runs].prob_sum = p;
                    runs[n_runs].n_frames = 1u;
                    n_runs++;
                }
            }
        }
    }

    free(lp);
    free(toks);
    if (n_runs == 0u) { free(runs); return Q4_AUD_OK; }

    /* Group SentencePiece subword runs into word segments using encoder-stride resolution */
    const double frame_ms = 1000.0 * (double)c->hop_length * (double)c->subsampling_factor
                          / (double)c->sample_rate;
    q4_asr_segment_t *segs = (q4_asr_segment_t *)calloc(n_runs, sizeof(*segs));
    if (!segs) { free(runs); return Q4_AUD_ERR_OOM; }

    uint32_t n_segs = 0u;
    size_t wcap = 128u, wlen = 0u;
    char *wbuf = (char *)malloc(wcap);
    if (!wbuf) { free(segs); free(runs); return Q4_AUD_ERR_OOM; }
    uint32_t wf0 = 0u, wf1 = 0u, wnf = 0u, prev_end_ms = 0u;
    float wpsum = 0.0f;

    for (uint32_t r = 0u; r <= n_runs; r++) {
        const char *pc = NULL;
        bool starts_new = (r == n_runs);
        if (r < n_runs) {
            const uint32_t id = runs[r].token_id;
            pc = (ctx->vocab.pieces && id < ctx->vocab.count) ? ctx->vocab.pieces[id] : NULL;
            if (!pc || !pc[0]) continue;
            if (pc[0] == ' ' && wlen > 0u) starts_new = true;
        }
        if (starts_new && wlen > 0u) {
            while (wlen > 0u && wbuf[wlen - 1u] == ' ') wlen--;
            if (wlen > 0u) {
                char *wt = (char *)malloc(wlen + 1u);
                if (!wt) {
                    for (uint32_t i = 0u; i < n_segs; i++) free(segs[i].text);
                    free(segs); free(wbuf); free(runs);
                    return Q4_AUD_ERR_OOM;
                }
                memcpy(wt, wbuf, wlen);
                wt[wlen] = '\0';
                uint32_t s_ms = (uint32_t)llround((double)wf0 * frame_ms);
                uint32_t e_ms = (uint32_t)llround((double)wf1 * frame_ms);
                if (s_ms < prev_end_ms) s_ms = prev_end_ms;
                if (s_ms > chunk_dur_ms) s_ms = chunk_dur_ms;
                if (e_ms < s_ms) e_ms = s_ms;
                if (e_ms > chunk_dur_ms) e_ms = chunk_dur_ms;
                prev_end_ms = e_ms;
                float conf = (wnf > 0u) ? (wpsum / (float)wnf) : 0.0f;
                if (conf < 0.0f) conf = 0.0f;
                if (conf > 1.0f) conf = 1.0f;

                segs[n_segs].text     = wt;
                segs[n_segs].start_ms = offset_ms + s_ms;
                segs[n_segs].end_ms   = offset_ms + e_ms;
                segs[n_segs].conf     = conf;
                n_segs++;
            }
            wlen = 0u; wf0 = 0u; wf1 = 0u; wnf = 0u; wpsum = 0.0f;
        }
        if (r == n_runs) break;

        const char *add = pc;
        if (wlen == 0u) {
            while (*add == ' ') add++;
        }
        const size_t alen = strlen(add);
        if (alen == 0u) continue;
        if (wlen + alen + 1u > wcap) {
            size_t nc = wcap * 2u;
            while (nc < wlen + alen + 1u) nc *= 2u;
            char *nb = (char *)realloc(wbuf, nc);
            if (!nb) {
                for (uint32_t i = 0u; i < n_segs; i++) free(segs[i].text);
                free(segs); free(wbuf); free(runs);
                return Q4_AUD_ERR_OOM;
            }
            wbuf = nb;
            wcap = nc;
        }
        if (wlen == 0u) wf0 = runs[r].start_f;
        wf1 = runs[r].end_f;
        wpsum += runs[r].prob_sum;
        wnf   += runs[r].n_frames;
        memcpy(wbuf + wlen, add, alen);
        wlen += alen;
    }

    free(wbuf);
    free(runs);
    if (n_segs == 0u) { free(segs); return Q4_AUD_OK; }
    *out_segs   = segs;
    *out_n_segs = n_segs;
    return Q4_AUD_OK;
}

/* Project [T_slice, enc_dim] -> dec.bridge -> per-layer CA K (post k_norm) & V */
static int coh2_compute_ca_kv_slice(const q4_asr_cohere2_ctx_t *ctx,
                                    const float *enc_slice,
                                    uint32_t T_slice,
                                    float *ca_k_out, /* [dec_layers, T_slice, ca_kv_dim] */
                                    float *ca_v_out) {
    const coh2_cfg_t *c = &ctx->cfg;
    const coh2_cache_t *cc = &ctx->cache;
    if (!enc_slice || T_slice == 0u || !ca_k_out || !ca_v_out) return Q4_AUD_ERR_ARG;

    float *enc_proj = (float *)malloc((size_t)T_slice * c->dec_dim * sizeof(float));
    if (!enc_proj) return Q4_AUD_ERR_OOM;
    int rc = coh2_linear_cached(cc->dec_bridge_w, cc->dec_bridge_data, NULL,
                                c->dec_dim, c->enc_dim,
                                enc_slice, enc_proj, T_slice, ctx->n_threads);
    const uint32_t ca_kv_d = c->dec_ca_kv_heads * c->dec_head_dim;

    for (uint32_t l = 0u; l < c->dec_layers && rc == Q4_AUD_OK; l++) {
        const coh2_dec_layer_t *L = &cc->dec_layers[l];
        float *ck = ca_k_out + (size_t)l * T_slice * ca_kv_d;
        float *cv = ca_v_out + (size_t)l * T_slice * ca_kv_d;
        if (!L->ca_k_w || !L->ca_k_data || !L->ca_v_w || !L->ca_v_data ||
            L->ca_k_w->n_dims < 2u || L->ca_v_w->n_dims < 2u) {
            rc = Q4_AUD_ERR_NOTFOUND;
            break;
        }
        if (L->ca_k_w->dims[0] != ca_kv_d || L->ca_k_w->dims[1] != c->dec_dim ||
            L->ca_v_w->dims[0] != ca_kv_d || L->ca_v_w->dims[1] != c->dec_dim) {
            rc = Q4_AUD_ERR_FORMAT;
            break;
        }
        {
            bool npu_kv_done = false;
            if (q4_aud_npu_dispatch_available()) {
                if (q4_aud_npu_dispatch_gemm(Q4_AUD_NPU_DOMAIN_ASR, L->ca_k_data, L->ca_k_w->qtype,
                                             T_slice, L->ca_k_w->dims[0], c->dec_dim, NULL, enc_proj, ck, NULL) == Q4_AUD_NPU_OK &&
                    q4_aud_npu_dispatch_gemm(Q4_AUD_NPU_DOMAIN_ASR, L->ca_v_data, L->ca_v_w->qtype,
                                             T_slice, L->ca_v_w->dims[0], c->dec_dim, NULL, enc_proj, cv, NULL) == Q4_AUD_NPU_OK) {
                    npu_kv_done = true;
                }
            }
            if (!npu_kv_done) {
                const uint8_t *w_kv[2]  = { L->ca_k_data, L->ca_v_data };
                const uint32_t qt_kv[2] = { L->ca_k_w->qtype, L->ca_v_w->qtype };
                const uint32_t n_kv[2]  = { L->ca_k_w->dims[0], L->ca_v_w->dims[0] };
                const float   *b_kv[2]  = { NULL, NULL };
                float         *y_kv[2]  = { ck, cv };
                q4_aud_gemm_multi(2u, w_kv, qt_kv, n_kv, b_kv, y_kv, T_slice, c->dec_dim, enc_proj, ctx->n_threads);
            }
        }
        if (L->ca_k_norm) {
            coh2_rmsnorm_per_head(ck, L->ca_k_norm, T_slice, c->dec_ca_kv_heads, c->dec_head_dim, c->rms_norm_eps);
        }
    }
    free(enc_proj);
    return rc;
}

static inline uint32_t coh2_spec_hash(uint64_t key) {
    uint64_t x = key ^ (key >> 33);
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (uint32_t)(x & (uint64_t)(COH2_SPEC_SLOTS - 1u));
}

static inline uint64_t coh2_spec_make_key(uint32_t prev2, uint32_t prev1) {
    return (((uint64_t)prev2 + 1ULL) << 32) | ((uint64_t)prev1 + 1ULL);
}

static uint32_t coh2_spec_lookup(const coh2_spec_table_t *tbl,
                                 uint32_t prev2,
                                 uint32_t prev1,
                                 uint32_t vocab_size,
                                 uint32_t out_cand[COH2_SPEC_MAX_K],
                                 uint32_t max_k) {
    if (!tbl || max_k == 0u) return 0u;
    const uint64_t key = coh2_spec_make_key(prev2, prev1);
    const coh2_spec_slot_t *sl = &tbl->slots[coh2_spec_hash(key)];
    if (sl->key != key || sl->len == 0u || sl->conf == 0u) return 0u;
    uint32_t n = sl->len;
    if (n > COH2_SPEC_MAX_K) n = COH2_SPEC_MAX_K;
    if (n > max_k)           n = max_k;
    for (uint32_t i = 0u; i < n; i++) {
        if (sl->cand[i] >= vocab_size) return i;
        out_cand[i] = sl->cand[i];
    }
    return n;
}

static void coh2_spec_record(coh2_spec_table_t *tbl,
                             uint32_t prev2,
                             uint32_t prev1,
                             const uint32_t *next_toks,
                             uint32_t n_next) {
    if (!tbl || !next_toks || n_next == 0u) return;
    if (n_next > COH2_SPEC_MAX_K) n_next = COH2_SPEC_MAX_K;
    const uint64_t key = coh2_spec_make_key(prev2, prev1);
    coh2_spec_slot_t *sl = &tbl->slots[coh2_spec_hash(key)];
    if (sl->key == key && sl->len > 0u && sl->cand[0] == next_toks[0]) {
        if (sl->conf < 255u) sl->conf++;
        if (n_next >= sl->len) {
            for (uint32_t i = 0u; i < n_next; i++) sl->cand[i] = next_toks[i];
            sl->len = (uint8_t)n_next;
        }
    } else if (sl->key == key) {
        /* First-token continuation changed -> update entry with conf=0 (needs confirmation) */
        for (uint32_t i = 0u; i < n_next; i++) sl->cand[i] = next_toks[i];
        sl->len  = (uint8_t)n_next;
        sl->conf = 0u;
    } else {
        /* Brand new trigram -> ready to speculate on next occurrence */
        sl->key  = key;
        for (uint32_t i = 0u; i < n_next; i++) sl->cand[i] = next_toks[i];
        sl->len  = (uint8_t)n_next;
        sl->conf = 1u;
    }
}

/* Shared 4L/8L autoregressive decoder from precomputed Cross-Attention K/V caches.
 * Uses reusable per-ctx arena (0 per-chunk / 0 per-batch mallocs) + 24 KiB lossless
 * online Token-Map speculative drafting verified via exact greedy argmax (0% WER drift). */
static int coh2_decode_from_ca_kv(q4_asr_cohere2_ctx_t *ctx,
                                  const float *ca_k,      /* [dec_layers, T_enc, ca_kv_dim] */
                                  const float *ca_v,      /* [dec_layers, T_enc, ca_kv_dim] */
                                  uint32_t T_enc,
                                  const float *enc_out_opt,
                                  const float *pcm_opt,
                                  size_t n_samples,
                                  uint32_t chunk_offset_ms,
                                  const char *lang_hint_opt,
                                  bool commit_spec,
                                  char out_prompt_lang_opt[16],
                                  char **out_text,
                                  uint32_t *out_n_tokens,
                                  q4_asr_segment_t **out_segs,
                                  uint32_t *out_n_segs) {
    *out_text     = NULL;
    *out_n_tokens = 0u;
    if (out_segs)   *out_segs   = NULL;
    if (out_n_segs) *out_n_segs = 0u;

    const coh2_cfg_t *c = &ctx->cfg;
    const coh2_cache_t *cc = &ctx->cache;
    const q4_audio_file_t *f = ctx->file;
    const q4_audio_tensor_entry_t *emb_te = cc->dec_embed_te;
    const q4_audio_tensor_entry_t *lm_te  = cc->dec_lm_te;
    if (!emb_te || !lm_te || !cc->dec_lm_data || !cc->dec_final_norm) return Q4_AUD_ERR_NOTFOUND;
    if (emb_te->n_dims < 2u || emb_te->dims[0] != c->vocab_size || emb_te->dims[1] != c->dec_dim ||
        lm_te->n_dims  < 2u || lm_te->dims[0]  != c->vocab_size || lm_te->dims[1]  != c->dec_dim) {
        return Q4_AUD_ERR_FORMAT;
    }

    const uint32_t max_new    = (c->max_length > 0u && c->max_length <= 4096u) ? c->max_length : 512u;
    const uint32_t max_seq    = 6u + max_new;
    const uint32_t sa_kv_d    = c->dec_kv_heads * c->dec_head_dim;
    const uint32_t ca_kv_d    = c->dec_ca_kv_heads * c->dec_head_dim;
    const uint32_t D          = c->dec_dim;
    const uint32_t V          = c->vocab_size;
    const uint32_t max_sc     = (max_seq > T_enc) ? max_seq : ((T_enc > 0u) ? T_enc : 1u);
    const uint32_t batch_rows = 6u; /* covers 6-token prompt prefill & B = 1 + COH2_SPEC_MAX_K (5) */

    coh2_dec_arena_t local_arena;
    memset(&local_arena, 0, sizeof(local_arena));
    coh2_dec_arena_t *da = &local_arena;
    bool borrowed_arena = false;
    if (ctx->dec_arena_mu_init && pthread_mutex_trylock(&ctx->dec_arena_mu) == 0) {
        borrowed_arena = true;
        da = &ctx->dec_arena;
    }
    if (!coh2_dec_arena_ensure(da, c, max_seq, max_sc, batch_rows, ctx->n_threads)) {
        if (borrowed_arena) (void)pthread_mutex_unlock(&ctx->dec_arena_mu);
        else coh2_dec_arena_free(&local_arena);
        return Q4_AUD_ERR_OOM;
    }

    coh2_dec_caches_t dc;
    memset(&dc, 0, sizeof(dc));
    dc.n_layers  = c->dec_layers;
    dc.max_seq   = max_seq;
    dc.sa_kv_dim = sa_kv_d;
    dc.T_enc     = T_enc;
    dc.ca_kv_dim = ca_kv_d;
    dc.sa_k      = da->sa_k;
    dc.sa_v      = da->sa_v;
    dc.ca_k      = (float *)(uintptr_t)ca_k; /* borrowed read-only during decode */
    dc.ca_v      = (float *)(uintptr_t)ca_v;

    coh2_dec_ws_t dec_ws;
    dec_ws.xn     = da->ws_xn;
    dec_ws.q      = da->ws_q;
    dec_ws.k      = da->ws_k;
    dec_ws.v      = da->ws_v;
    dec_ws.att    = da->ws_att;
    dec_ws.proj   = da->ws_proj;
    dec_ws.scores = da->ws_scores;
    dec_ws.gate   = da->ws_gate;
    dec_ws.up     = da->ws_up;
    dec_ws.max_sc = da->max_sc_cap;
    dec_ws.nt_cap = da->ws_nt_cap;

    float    *h_cur   = da->h_cur;
    float    *h_norm  = da->h_norm;
    float    *h_batch = da->h_batch;
    float    *logits  = da->logits;
    uint32_t *gids    = da->gids;

    /* Snapshot 24 KiB session token-map once (zero lock contention during decode!) */
    coh2_spec_table_t local_spec;
    if (ctx->spec_mu_init) {
        (void)pthread_mutex_lock(&ctx->spec_mu);
        local_spec = ctx->spec_tbl;
        (void)pthread_mutex_unlock(&ctx->spec_mu);
    } else {
        memset(&local_spec, 0, sizeof(local_spec));
    }

    const double chunk_sec = (double)n_samples / (double)c->sample_rate;
    uint32_t prompt[6];
    coh2_select_prompt_tokens(c, lang_hint_opt, chunk_sec, prompt, out_prompt_lang_opt);

    int rc = Q4_AUD_OK;
    for (uint32_t i = 0u; i < 6u && rc == Q4_AUD_OK; i++) {
        rc = q4_aud_tensor_row_to_f32(f, emb_te, prompt[i], h_batch + (size_t)i * D, D);
    }
    if (rc == Q4_AUD_OK) {
        rc = coh2_dec_step_batch(ctx, &dc, &da->bws, h_batch, 0u, 6u);
    }
    uint32_t pos = 6u;
    if (rc == Q4_AUD_OK) {
        memcpy(h_cur, h_batch + (size_t)5u * D, (size_t)D * sizeof(float));
    }

    /* Snapshot optional Aho-Corasick hotword automaton (0 overhead when NULL!) */
    coh2_ac_t *hint_ac = NULL;
    coh2_ac_t  ctx_ac_copy;
    const coh2_ac_t *active_ac = NULL;
    {
        char hw_buf[2048];
        float hw_score = 3.0f;
        if (coh2_extract_hint_hotwords(lang_hint_opt, hw_buf, sizeof(hw_buf), &hw_score)) {
            if (coh2_ac_build(&ctx->vocab, hw_buf, hw_score, &hint_ac) == Q4_AUD_OK && hint_ac) {
                active_ac = hint_ac;
            }
        } else if (ctx->hotword_mu_init) {
            (void)pthread_mutex_lock(&ctx->hotword_mu);
            if (ctx->hotword_ac && ctx->hotword_ac->n_states > 1u) {
                ctx_ac_copy = *ctx->hotword_ac;
                active_ac = &ctx_ac_copy;
            }
            (void)pthread_mutex_unlock(&ctx->hotword_mu);
        }
        if (!active_ac) {
            const char *env_hw = getenv("HARMONY_ASR_HOTWORDS");
            if (env_hw && env_hw[0]) {
                float env_sc = 3.0f;
                const char *env_s = getenv("HARMONY_ASR_HOTWORDS_SCORE");
                if (env_s && env_s[0]) {
                    char *ep = NULL;
                    float sv = strtof(env_s, &ep);
                    if (ep != env_s && isfinite(sv) && sv > 0.0f) env_sc = sv;
                }
                if (coh2_ac_build(&ctx->vocab, env_hw, env_sc, &hint_ac) == Q4_AUD_OK && hint_ac) {
                    active_ac = hint_ac;
                }
            }
        }
    }
    uint32_t ac_state = 0u;

    uint32_t n_gen = 0u;
    bool hit_nospeech = false;
    bool done = false;

    /* First token from prompt[5] hidden state */
    if (rc == Q4_AUD_OK && max_new > 0u) {
        q4_aud_rmsnorm(h_cur, cc->dec_final_norm, h_norm, 1u, D, c->rms_norm_eps);
        if (q4_aud_npu_dispatch_gemm(Q4_AUD_NPU_DOMAIN_ASR, cc->dec_lm_data, lm_te->qtype,
                                     1u, lm_te->dims[0], lm_te->dims[1],
                                     NULL, h_norm, logits, NULL) != Q4_AUD_NPU_OK) {
            q4_aud_gemv(cc->dec_lm_data, lm_te->qtype, lm_te->dims[0], lm_te->dims[1],
                        NULL, h_norm, logits, ctx->n_threads);
        }
        if (active_ac) coh2_ac_apply_logits(active_ac, ac_state, logits, V);
        const uint32_t first_tok = coh2_argmax_f32(logits, V);
        if (first_tok == c->nospeech_id) {
            hit_nospeech = true;
            done = true;
        } else if (first_tok == c->eos_id) {
            done = true;
        } else {
            gids[n_gen++] = first_tok;
            if (active_ac) ac_state = coh2_ac_step(active_ac, ac_state, first_tok);
        }
    }

    /* Decode loop: zero-overhead 1-token GEMV on miss, lossless batched verify on Token-Map hit */
    const bool allow_spec = !q4_aud_npu_dispatch_available() && (active_ac == NULL);
    while (!done && n_gen < max_new && rc == Q4_AUD_OK) {
        const uint32_t cur_tok = gids[n_gen - 1u];
        const uint32_t prev2   = (n_gen >= 2u) ? gids[n_gen - 2u] : prompt[5];
        uint32_t cand[COH2_SPEC_MAX_K];
        uint32_t k = 0u;
        if (allow_spec && max_new - n_gen > 1u && pos + 2u <= max_seq) {
            uint32_t max_k = COH2_SPEC_MAX_K;
            if (max_k > max_new - n_gen - 1u) max_k = max_new - n_gen - 1u;
            if (pos + 1u + max_k > max_seq)   max_k = max_seq - pos - 1u;
            k = coh2_spec_lookup(&local_spec, prev2, cur_tok, V, cand, max_k);
        }

        if (k > 0u) {
            const uint32_t B = 1u + k;
            rc = q4_aud_tensor_row_to_f32(f, emb_te, cur_tok, h_batch, D);
            for (uint32_t j = 0u; j < k && rc == Q4_AUD_OK; j++) {
                rc = q4_aud_tensor_row_to_f32(f, emb_te, cand[j], h_batch + (size_t)(j + 1u) * D, D);
            }
            if (rc != Q4_AUD_OK) break;

            rc = coh2_dec_step_batch(ctx, &dc, &da->bws, h_batch, pos, B);
            if (rc != Q4_AUD_OK) break;

            q4_aud_rmsnorm(h_batch, cc->dec_final_norm, h_norm, B, D, c->rms_norm_eps);
            q4_aud_gemm(cc->dec_lm_data, lm_te->qtype, B, V, D, NULL, h_norm, logits, ctx->n_threads);

            const uint32_t n_before = n_gen;
            for (uint32_t j = 0u; j <= k; j++) {
                const uint32_t pred = coh2_argmax_f32(logits + (size_t)j * V, V);
                if (pred == c->nospeech_id || pred == c->eos_id) {
                    done = true;
                    break;
                }
                gids[n_gen++] = pred;
                if (n_gen >= max_new) {
                    done = true;
                    break;
                }
                if (j < k && pred != cand[j]) {
                    /* Exact KV rollback: slots [0 .. pos + j] remain valid */
                    pos = pos + j + 1u;
                    break;
                }
                if (j == k) {
                    pos = pos + k + 1u;
                }
            }
            /* Update intra-utterance token-map for newly committed tokens */
            for (uint32_t idx = (n_before >= 2u ? n_before - 2u : 0u); idx + 2u < n_gen; idx++) {
                const uint32_t avail = n_gen - (idx + 2u);
                coh2_spec_record(&local_spec, gids[idx], gids[idx + 1u], &gids[idx + 2u], avail);
            }
        } else {
            rc = q4_aud_tensor_row_to_f32(f, emb_te, cur_tok, h_cur, D);
            if (rc != Q4_AUD_OK) break;
            rc = coh2_dec_step(ctx, &dc, &dec_ws, h_cur, pos++);
            if (rc != Q4_AUD_OK) break;

            q4_aud_rmsnorm(h_cur, cc->dec_final_norm, h_norm, 1u, D, c->rms_norm_eps);
            if (q4_aud_npu_dispatch_gemm(Q4_AUD_NPU_DOMAIN_ASR, cc->dec_lm_data, lm_te->qtype,
                                         1u, lm_te->dims[0], lm_te->dims[1],
                                         NULL, h_norm, logits, NULL) != Q4_AUD_NPU_OK) {
                q4_aud_gemv(cc->dec_lm_data, lm_te->qtype, lm_te->dims[0], lm_te->dims[1],
                            NULL, h_norm, logits, ctx->n_threads);
            }
            if (active_ac) coh2_ac_apply_logits(active_ac, ac_state, logits, V);
            const uint32_t best = coh2_argmax_f32(logits, V);
            if (best == c->nospeech_id) {
                hit_nospeech = true;
                break;
            }
            if (best == c->eos_id) break;
            gids[n_gen++] = best;
            if (active_ac) ac_state = coh2_ac_step(active_ac, ac_state, best);
            if (n_gen >= 3u) {
                const uint32_t start = (n_gen >= 6u) ? (n_gen - 6u) : 0u;
                for (uint32_t idx = start; idx + 2u < n_gen; idx++) {
                    const uint32_t avail = n_gen - (idx + 2u);
                    coh2_spec_record(&local_spec, gids[idx], gids[idx + 1u], &gids[idx + 2u], avail);
                }
            }
        }
    }
    free(hint_ac);

    /* Persist learned n-grams into session table for multi-turn / multi-chunk reuse
     * (skipped on non-mutating streaming partial peeks!). */
    if (commit_spec && rc == Q4_AUD_OK && n_gen >= 3u && ctx->spec_mu_init) {
        (void)pthread_mutex_lock(&ctx->spec_mu);
        for (uint32_t idx = 0u; idx + 2u < n_gen; idx++) {
            const uint32_t avail = n_gen - (idx + 2u);
            coh2_spec_record(&ctx->spec_tbl, gids[idx], gids[idx + 1u], &gids[idx + 2u], avail);
        }
        (void)pthread_mutex_unlock(&ctx->spec_mu);
    }

    if (rc != Q4_AUD_OK) {
        if (borrowed_arena) (void)pthread_mutex_unlock(&ctx->dec_arena_mu);
        else coh2_dec_arena_free(&local_arena);
        return rc;
    }

    if (hit_nospeech && n_gen == 0u) {
        if (borrowed_arena) (void)pthread_mutex_unlock(&ctx->dec_arena_mu);
        else coh2_dec_arena_free(&local_arena);
        char *empty = (char *)calloc(1u, 1u);
        if (!empty) return Q4_AUD_ERR_OOM;
        *out_text     = empty;
        *out_n_tokens = 0u;
        return Q4_AUD_OK;
    }

    /* Detokenize SentencePiece UTF-8 pieces cleanly (skip control tokens, trim leading space) */
    size_t cap = 64u;
    for (uint32_t i = 0u; i < n_gen; i++) {
        const uint32_t id = gids[i];
        if (ctx->vocab.pieces && id < ctx->vocab.count && ctx->vocab.pieces[id]) {
            cap += strlen(ctx->vocab.pieces[id]);
        }
    }
    char *raw_txt = (char *)calloc(cap, 1u);
    if (!raw_txt) {
        if (borrowed_arena) (void)pthread_mutex_unlock(&ctx->dec_arena_mu);
        else coh2_dec_arena_free(&local_arena);
        return Q4_AUD_ERR_OOM;
    }
    size_t tpos = 0u;
    for (uint32_t i = 0u; i < n_gen; i++) {
        const uint32_t id = gids[i];
        if (ctx->vocab.pieces && id < ctx->vocab.count && ctx->vocab.pieces[id]) {
            const char *pc = ctx->vocab.pieces[id];
            if (coh2_is_special_piece(pc)) continue;
            const size_t pl = strlen(pc);
            if (tpos + pl < cap) { memcpy(raw_txt + tpos, pc, pl); tpos += pl; }
        }
    }
    raw_txt[tpos] = '\0';

    size_t s0 = 0u;
    while (raw_txt[s0] == ' ') s0++;
    size_t s1 = tpos;
    while (s1 > s0 && raw_txt[s1 - 1u] == ' ') s1--;
    const size_t flen = s1 - s0;
    if (s0 > 0u) memmove(raw_txt, raw_txt + s0, flen);
    raw_txt[flen] = '\0';

    /* Monotonic 10 ms Word Timestamp Alignment:
     *   1. Compacted-column threaded aux_ctc Forced Viterbi (#1654) when aux_ctc/align.ctc present
     *   2. VAD-energy word alignment fallback (+0 B on Nano pack)
     *   3. 10 ms acoustic boundary refinement DP (#1594): always applied on +0 B VAD fallback,
     *      and on aux_ctc when ";timestamps=1" / ";ts_10ms=1" is requested (preserving exact
     *      encoder-stride grid for legacy aux_ctc callers without explicit 10 ms refinement). */
    if (out_segs && out_n_segs && flen > 0u) {
        const uint32_t chunk_dur_ms = (uint32_t)llround(chunk_sec * 1000.0);
        q4_asr_segment_t *csegs = NULL;
        uint32_t cn = 0u;
        bool used_aux_ctc = false;
        if (enc_out_opt && c->has_aux_ctc) {
            (void)coh2_align_aux_ctc(ctx, enc_out_opt, T_enc, gids, n_gen,
                                     chunk_dur_ms, chunk_offset_ms, &csegs, &cn);
            used_aux_ctc = (cn > 0u);
        }
        if (cn == 0u && pcm_opt && n_samples > 0u) {
            (void)q4_asr_build_vad_segments(pcm_opt, n_samples, c->sample_rate,
                                            chunk_offset_ms, raw_txt, &csegs, &cn);
        }
        const bool want_10ms_refine = !used_aux_ctc ||
            (lang_hint_opt && (strstr(lang_hint_opt, ";timestamps=1") != NULL ||
                               strstr(lang_hint_opt, ";ts_10ms=1") != NULL));
        if (cn > 0u && want_10ms_refine && pcm_opt && n_samples > 0u) {
            coh2_refine_word_boundaries_10ms(pcm_opt, n_samples, c->sample_rate,
                                             chunk_dur_ms, chunk_offset_ms, csegs, cn);
        }
        *out_segs   = csegs;
        *out_n_segs = cn;
    }

    if (borrowed_arena) {
        (void)pthread_mutex_unlock(&ctx->dec_arena_mu);
    } else {
        coh2_dec_arena_free(&local_arena);
    }
    *out_text     = raw_txt;
    *out_n_tokens = n_gen;
    return Q4_AUD_OK;
}

static int coh2_transcribe_chunk(q4_asr_cohere2_ctx_t *ctx,
                                 const float *pcm_16k,
                                 size_t n_samples,
                                 uint32_t chunk_offset_ms,
                                 const char *lang_hint_opt,
                                 char out_prompt_lang_opt[16],
                                 char **out_text,
                                 uint32_t *out_n_tokens,
                                 q4_asr_segment_t **out_segs,
                                 uint32_t *out_n_segs) {
    *out_text     = NULL;
    *out_n_tokens = 0u;
    if (out_segs)   *out_segs   = NULL;
    if (out_n_segs) *out_n_segs = 0u;
    const coh2_cfg_t *c = &ctx->cfg;

    /* 0a. Ultra-short clip guard (< 80 ms = < 1280 samples @ 16 kHz = < 1 encoder frame) */
    size_t min_samples = (size_t)(((uint64_t)c->sample_rate * 80ULL) / 1000ULL);
    if (min_samples == 0u) min_samples = 1u;
    if (n_samples < min_samples) {
        char *empty = (char *)calloc(1u, 1u);
        if (!empty) return Q4_AUD_ERR_OOM;
        *out_text     = empty;
        *out_n_tokens = 0u;
        return Q4_AUD_OK;
    }

    /* 0b. Non-finite sample sanitization + digital silence gate (-80 dBFS: peak or RMS < 1e-4) */
    float peak = 0.0f;
    double sum_sq = 0.0;
    bool has_nonfinite = false;
    for (size_t i = 0u; i < n_samples; i++) {
        float v = pcm_16k[i];
        if (!isfinite(v)) {
            has_nonfinite = true;
            continue;
        }
        const float av = fabsf(v);
        if (av > peak) peak = av;
        sum_sq += (double)v * (double)v;
    }
    const float rms = (n_samples > 0u) ? (float)sqrt(sum_sq / (double)n_samples) : 0.0f;
    if (peak < 1e-4f || rms < 1e-4f) {
        char *empty = (char *)calloc(1u, 1u);
        if (!empty) return Q4_AUD_ERR_OOM;
        *out_text     = empty;
        *out_n_tokens = 0u;
        return Q4_AUD_OK;
    }

    float *clean_owned = NULL;
    const float *pcm_use = pcm_16k;
    if (has_nonfinite) {
        clean_owned = (float *)malloc(n_samples * sizeof(float));
        if (!clean_owned) return Q4_AUD_ERR_OOM;
        for (size_t i = 0u; i < n_samples; i++) {
            clean_owned[i] = isfinite(pcm_16k[i]) ? pcm_16k[i] : 0.0f;
        }
        pcm_use = clean_owned;
    }

    /* 1. 128-bin Cohere log-Mel spectrogram */
    float *mel_tm = NULL;
    uint32_t T_mel = 0u;
    int rc = q4_aud_mel_cohere_128(pcm_use, n_samples, c->sample_rate,
                                   c->n_fft, c->win_length, c->hop_length,
                                   c->n_mel_bins, c->preemphasis,
                                   ctx->fb, ctx->window, &mel_tm, &T_mel);
    if (rc != Q4_AUD_OK) { free(clean_owned); return rc; }

    /* 2. FastConformer Encoder -> [T_enc, enc_dim] */
    float *enc_out = NULL;
    uint32_t T_enc = 0u;
    rc = coh2_run_encoder_ex(ctx, mel_tm, T_mel, 0u, &enc_out, &T_enc);
    free(mel_tm);
    if (rc != Q4_AUD_OK) { free(clean_owned); return rc; }

    /* 3. Encoder bridge + Cross-Attention K/V precompute */
    const uint32_t ca_kv_d = c->dec_ca_kv_heads * c->dec_head_dim;
    float *ca_k = (float *)malloc((size_t)c->dec_layers * T_enc * ca_kv_d * sizeof(float));
    float *ca_v = (float *)malloc((size_t)c->dec_layers * T_enc * ca_kv_d * sizeof(float));
    if (!ca_k || !ca_v) {
        free(clean_owned); free(enc_out); free(ca_k); free(ca_v);
        return Q4_AUD_ERR_OOM;
    }
    rc = coh2_compute_ca_kv_slice(ctx, enc_out, T_enc, ca_k, ca_v);
    if (!c->has_aux_ctc) {
        free(enc_out);
        enc_out = NULL;
    }
    if (rc != Q4_AUD_OK) {
        free(clean_owned); free(enc_out); free(ca_k); free(ca_v);
        return rc;
    }

    /* 4. Shared 4L/8L Decoder + Detokenizer + Alignment */
    rc = coh2_decode_from_ca_kv(ctx, ca_k, ca_v, T_enc, enc_out, pcm_use, n_samples,
                                chunk_offset_ms, lang_hint_opt, true, out_prompt_lang_opt,
                                out_text, out_n_tokens, out_segs, out_n_segs);
    free(clean_owned);
    free(enc_out);
    free(ca_k);
    free(ca_v);
    return rc;
}

static size_t coh2_find_quiet_split(const float *pcm, size_t search_start, size_t search_end, uint32_t sr) {
    const size_t win = (size_t)(sr / 10u); /* 100 ms window = 1600 samples @ 16 kHz */
    if (search_end <= search_start + win) return (search_start + search_end) / 2u;

    double best_e = 1e30;
    size_t best_i = search_start;
    for (size_t i = search_start; i + win <= search_end; i += win) {
        double sum2 = 0.0;
        for (size_t k = 0u; k < win; k++) {
            const double v = (double)pcm[i + k];
            sum2 += v * v;
        }
        if (sum2 < best_e) {
            best_e = sum2;
            best_i = i + win / 2u;
        }
    }
    return best_i;
}

/* =========================================================================
 * 6. Pre-Resolved Tensor/Norm Cache & Lifecycle Entry Points
 * ========================================================================= */

static void coh2_cache_free(q4_asr_cohere2_ctx_t *ctx) {
    if (!ctx) return;
    coh2_cache_t *cc = &ctx->cache;
    free(cc->pre_w0); free(cc->pre_w0_t); free(cc->pre_b0);
    free(cc->pre_w2); free(cc->pre_w2_t); free(cc->pre_b2);
    free(cc->pre_w3); free(cc->pre_b3);
    free(cc->pre_w5); free(cc->pre_w5_t); free(cc->pre_b5);
    free(cc->pre_w6); free(cc->pre_b6);
    free(cc->pre_out_b);
    if (cc->enc_layers) {
        for (uint32_t l = 0u; l < cc->n_enc_layers; l++) {
            coh2_enc_layer_t *L = &cc->enc_layers[l];
            free(L->norm_ff1); free(L->norm_attn); free(L->norm_conv); free(L->norm_ff2);
            free(L->ff1_gate_b); free(L->ff1_up_b); free(L->ff1_down_b);
            free(L->attn_o_b); free(L->attn_q_norm); free(L->attn_k_norm);
            free(L->conv_pw1_b); free(L->conv_dw_wt); free(L->conv_dw_b); free(L->conv_pw2_b);
            free(L->ff2_gate_b); free(L->ff2_up_b); free(L->ff2_down_b);
        }
        free(cc->enc_layers);
    }
    free(cc->enc_final_norm);
    free(cc->dec_final_norm);
    free(cc->enc_rope_cos);
    free(cc->enc_rope_sin);
    free(cc->dec_rope_cos);
    free(cc->dec_rope_sin);
    if (cc->dec_layers) {
        for (uint32_t l = 0u; l < cc->n_dec_layers; l++) {
            coh2_dec_layer_t *L = &cc->dec_layers[l];
            free(L->norm_sa); free(L->sa_q_norm); free(L->sa_k_norm);
            free(L->norm_ca); free(L->ca_q_norm); free(L->ca_k_norm);
            free(L->norm_ffn);
        }
        free(cc->dec_layers);
    }
    memset(cc, 0, sizeof(*cc));
}

static float *coh2_transpose_c9(const float *w_c9, uint32_t C) {
    if (!w_c9 || C == 0u) return NULL;
    float *wt = (float *)malloc((size_t)9u * C * sizeof(float));
    if (!wt) return NULL;
    for (uint32_t oc = 0u; oc < C; oc++) {
        for (uint32_t k = 0u; k < 9u; k++) {
            wt[(size_t)k * C + oc] = w_c9[(size_t)oc * 9u + k];
        }
    }
    return wt;
}

static void coh2_build_rope_tables(uint32_t head_dim,
                                   float theta,
                                   uint32_t max_pos,
                                   float **out_cos,
                                   float **out_sin,
                                   uint32_t *out_max_pos) {
    *out_cos     = NULL;
    *out_sin     = NULL;
    *out_max_pos = 0u;
    if (head_dim < 2u || (head_dim & 1u) != 0u || max_pos == 0u) return;
    const uint32_t half = head_dim / 2u;
    float *ct = (float *)malloc((size_t)max_pos * half * sizeof(float));
    float *st = (float *)malloc((size_t)max_pos * half * sizeof(float));
    if (!ct || !st) { free(ct); free(st); return; }
    const double step = pow((double)theta, -2.0 / (double)head_dim);
    double inv_f[256];
    double cur = 1.0;
    for (uint32_t j = 0u; j < half && j < 256u; j++) {
        inv_f[j] = cur;
        cur *= step;
    }
    for (uint32_t p = 0u; p < max_pos; p++) {
        float *cr = ct + (size_t)p * half;
        float *sr = st + (size_t)p * half;
        for (uint32_t j = 0u; j < half; j++) {
            const double inv = (j < 256u) ? inv_f[j] : pow((double)theta, -(2.0 * (double)j) / (double)head_dim);
            const double ang = (double)p * inv;
            cr[j] = (float)cos(ang);
            sr[j] = (float)sin(ang);
        }
    }
    *out_cos     = ct;
    *out_sin     = st;
    *out_max_pos = max_pos;
}

static bool coh2_load_vec_opt_checked(const q4_audio_file_t *f, const char *name,
                                      uint32_t n, float **out) {
    int rc = coh2_load_vec_f32(f, name, n, out);
    return (rc == Q4_AUD_OK || rc == Q4_AUD_ERR_NOTFOUND);
}

static bool coh2_resolve_lin(const q4_audio_file_t *f, const char *w_name, const char *b_name_opt,
                             const q4_audio_tensor_entry_t **out_w, const uint8_t **out_data, float **out_b) {
    *out_w    = q4_aud_find_tensor(f, w_name);
    *out_data = (*out_w) ? q4_aud_tensor_data(f, *out_w) : NULL;
    if (out_b) {
        *out_b = NULL;
        if (b_name_opt && *out_w && (*out_w)->n_dims >= 2u) {
            if (!coh2_load_vec_opt_checked(f, b_name_opt, (*out_w)->dims[0], out_b)) {
                return false;
            }
        }
    }
    return true;
}

static bool coh2_cache_init(q4_asr_cohere2_ctx_t *ctx) {
    const q4_audio_file_t *f = ctx->file;
    const coh2_cfg_t *c = &ctx->cfg;
    coh2_cache_t *cc = &ctx->cache;
    memset(cc, 0, sizeof(*cc));

    const uint32_t C = c->subsampling_conv_ch;
    uint32_t n_stages = 3u;
    if (c->subsampling_factor <= 2u)      n_stages = 1u;
    else if (c->subsampling_factor <= 4u) n_stages = 2u;

    if (!coh2_load_vec_opt_checked(f, "enc.pre.conv0.w", C * 9u, &cc->pre_w0)) goto fail;
    if (cc->pre_w0) {
        cc->pre_w0_t = coh2_transpose_c9(cc->pre_w0, C);
        if (!cc->pre_w0_t) goto fail;
    }
    if (!coh2_load_vec_opt_checked(f, "enc.pre.conv0.b", C, &cc->pre_b0)) goto fail;
    if (n_stages >= 2u) {
        if (!coh2_load_vec_opt_checked(f, "enc.pre.conv2.w", C * 9u, &cc->pre_w2)) goto fail;
        if (cc->pre_w2) {
            cc->pre_w2_t = coh2_transpose_c9(cc->pre_w2, C);
            if (!cc->pre_w2_t) goto fail;
        }
        if (!coh2_load_vec_opt_checked(f, "enc.pre.conv2.b", C,     &cc->pre_b2) ||
            !coh2_load_vec_opt_checked(f, "enc.pre.conv3.w", C * C, &cc->pre_w3) ||
            !coh2_load_vec_opt_checked(f, "enc.pre.conv3.b", C,     &cc->pre_b3)) {
            goto fail;
        }
    }
    if (n_stages >= 3u) {
        if (!coh2_load_vec_opt_checked(f, "enc.pre.conv5.w", C * 9u, &cc->pre_w5)) goto fail;
        if (cc->pre_w5) {
            cc->pre_w5_t = coh2_transpose_c9(cc->pre_w5, C);
            if (!cc->pre_w5_t) goto fail;
        }
        if (!coh2_load_vec_opt_checked(f, "enc.pre.conv5.b", C,     &cc->pre_b5) ||
            !coh2_load_vec_opt_checked(f, "enc.pre.conv6.w", C * C, &cc->pre_w6) ||
            !coh2_load_vec_opt_checked(f, "enc.pre.conv6.b", C,     &cc->pre_b6)) {
            goto fail;
        }
    }
    if (!coh2_resolve_lin(f, "enc.pre.out.w", "enc.pre.out.b", &cc->pre_out_w, &cc->pre_out_data, &cc->pre_out_b)) {
        goto fail;
    }

    const uint32_t D   = c->enc_dim;
    const uint32_t HD  = c->enc_head_dim;
    const uint32_t K   = c->enc_conv_kernel;
    if (c->enc_layers > 0u) {
        cc->enc_layers = (coh2_enc_layer_t *)calloc(c->enc_layers, sizeof(coh2_enc_layer_t));
        if (!cc->enc_layers) goto fail;
        cc->n_enc_layers = c->enc_layers;
        for (uint32_t l = 0u; l < c->enc_layers; l++) {
            coh2_enc_layer_t *L = &cc->enc_layers[l];
            char nw[64], nb[64];

            snprintf(nw, sizeof(nw), "enc.L%u.norm_ff1",  l); if (!coh2_load_vec_opt_checked(f, nw, D, &L->norm_ff1))  goto fail;
            snprintf(nw, sizeof(nw), "enc.L%u.norm_attn", l); if (!coh2_load_vec_opt_checked(f, nw, D, &L->norm_attn)) goto fail;
            snprintf(nw, sizeof(nw), "enc.L%u.norm_conv", l); if (!coh2_load_vec_opt_checked(f, nw, D, &L->norm_conv)) goto fail;
            snprintf(nw, sizeof(nw), "enc.L%u.norm_ff2",  l); if (!coh2_load_vec_opt_checked(f, nw, D, &L->norm_ff2))  goto fail;

            snprintf(nw, sizeof(nw), "enc.L%u.ff1.gate.w", l); snprintf(nb, sizeof(nb), "enc.L%u.ff1.gate.b", l);
            if (!coh2_resolve_lin(f, nw, nb, &L->ff1_gate_w, &L->ff1_gate_data, &L->ff1_gate_b)) goto fail;
            snprintf(nw, sizeof(nw), "enc.L%u.ff1.up.w",   l); snprintf(nb, sizeof(nb), "enc.L%u.ff1.up.b",   l);
            if (!coh2_resolve_lin(f, nw, nb, &L->ff1_up_w,   &L->ff1_up_data,   &L->ff1_up_b))   goto fail;
            snprintf(nw, sizeof(nw), "enc.L%u.ff1.down.w", l); snprintf(nb, sizeof(nb), "enc.L%u.ff1.down.b", l);
            if (!coh2_resolve_lin(f, nw, nb, &L->ff1_down_w, &L->ff1_down_data, &L->ff1_down_b)) goto fail;

            snprintf(nw, sizeof(nw), "enc.L%u.attn.q.w", l); (void)coh2_resolve_lin(f, nw, NULL, &L->attn_q_w, &L->attn_q_data, NULL);
            snprintf(nw, sizeof(nw), "enc.L%u.attn.k.w", l); (void)coh2_resolve_lin(f, nw, NULL, &L->attn_k_w, &L->attn_k_data, NULL);
            snprintf(nw, sizeof(nw), "enc.L%u.attn.v.w", l); (void)coh2_resolve_lin(f, nw, NULL, &L->attn_v_w, &L->attn_v_data, NULL);
            snprintf(nw, sizeof(nw), "enc.L%u.attn.o.w", l); snprintf(nb, sizeof(nb), "enc.L%u.attn.o.b", l);
            if (!coh2_resolve_lin(f, nw, nb, &L->attn_o_w, &L->attn_o_data, &L->attn_o_b)) goto fail;
            snprintf(nw, sizeof(nw), "enc.L%u.attn.q_norm", l); if (!coh2_load_vec_opt_checked(f, nw, HD, &L->attn_q_norm)) goto fail;
            snprintf(nw, sizeof(nw), "enc.L%u.attn.k_norm", l); if (!coh2_load_vec_opt_checked(f, nw, HD, &L->attn_k_norm)) goto fail;
            if (L->attn_q_norm && HD > 0u) {
                /* Fold 1/sqrt(HD) into per-head q_norm once at load time (whisper.cpp#4244) */
                coh2_scale_inplace_f32(L->attn_q_norm, HD, 1.0f / sqrtf((float)HD));
                L->attn_q_scale_folded = true;
            }

            snprintf(nw, sizeof(nw), "enc.L%u.conv_pw1.w", l); snprintf(nb, sizeof(nb), "enc.L%u.conv_pw1.b", l);
            if (!coh2_resolve_lin(f, nw, nb, &L->conv_pw1_w, &L->conv_pw1_data, &L->conv_pw1_b)) goto fail;
            snprintf(nw, sizeof(nw), "enc.L%u.conv_pw2.w", l); snprintf(nb, sizeof(nb), "enc.L%u.conv_pw2.b", l);
            if (!coh2_resolve_lin(f, nw, nb, &L->conv_pw2_w, &L->conv_pw2_data, &L->conv_pw2_b)) goto fail;

            /* Pre-load & transpose conv_dw.w [D, K] -> conv_dw_wt [K, D] for unit-stride NEON FMA */
            float *dw_raw = NULL;
            snprintf(nw, sizeof(nw), "enc.L%u.conv_dw.w", l);
            if (!coh2_load_vec_opt_checked(f, nw, D * K, &dw_raw)) goto fail;
            if (dw_raw) {
                L->conv_dw_wt = (float *)malloc((size_t)K * D * sizeof(float));
                if (!L->conv_dw_wt) { free(dw_raw); goto fail; }
                for (uint32_t d = 0u; d < D; d++) {
                    for (uint32_t k = 0u; k < K; k++) {
                        L->conv_dw_wt[(size_t)k * D + d] = dw_raw[(size_t)d * K + k];
                    }
                }
                free(dw_raw);
            }
            snprintf(nw, sizeof(nw), "enc.L%u.conv_dw.b", l); if (!coh2_load_vec_opt_checked(f, nw, D, &L->conv_dw_b)) goto fail;

            snprintf(nw, sizeof(nw), "enc.L%u.ff2.gate.w", l); snprintf(nb, sizeof(nb), "enc.L%u.ff2.gate.b", l);
            if (!coh2_resolve_lin(f, nw, nb, &L->ff2_gate_w, &L->ff2_gate_data, &L->ff2_gate_b)) goto fail;
            snprintf(nw, sizeof(nw), "enc.L%u.ff2.up.w",   l); snprintf(nb, sizeof(nb), "enc.L%u.ff2.up.b",   l);
            if (!coh2_resolve_lin(f, nw, nb, &L->ff2_up_w,   &L->ff2_up_data,   &L->ff2_up_b))   goto fail;
            snprintf(nw, sizeof(nw), "enc.L%u.ff2.down.w", l); snprintf(nb, sizeof(nb), "enc.L%u.ff2.down.b", l);
            if (!coh2_resolve_lin(f, nw, nb, &L->ff2_down_w, &L->ff2_down_data, &L->ff2_down_b)) goto fail;
        }
    }
    if (!coh2_load_vec_opt_checked(f, "enc.final_norm", D, &cc->enc_final_norm)) goto fail;

    (void)coh2_resolve_lin(f, "dec.bridge", NULL, &cc->dec_bridge_w, &cc->dec_bridge_data, NULL);
    cc->dec_embed_te = q4_aud_find_tensor(f, "dec.embed");
    cc->dec_lm_te    = q4_aud_find_tensor(f, "dec.lm_head");
    if (!cc->dec_lm_te) cc->dec_lm_te = cc->dec_embed_te;
    cc->dec_lm_data  = cc->dec_lm_te ? q4_aud_tensor_data(f, cc->dec_lm_te) : NULL;
    if (!coh2_load_vec_opt_checked(f, "dec.final_norm", c->dec_dim, &cc->dec_final_norm)) goto fail;

    const uint32_t DD  = c->dec_dim;
    const uint32_t DHD = c->dec_head_dim;
    if (c->dec_layers > 0u) {
        cc->dec_layers = (coh2_dec_layer_t *)calloc(c->dec_layers, sizeof(coh2_dec_layer_t));
        if (!cc->dec_layers) goto fail;
        cc->n_dec_layers = c->dec_layers;
        for (uint32_t l = 0u; l < c->dec_layers; l++) {
            coh2_dec_layer_t *L = &cc->dec_layers[l];
            char nw[64];
            snprintf(nw, sizeof(nw), "dec.L%u.norm_sa",    l); if (!coh2_load_vec_opt_checked(f, nw, DD,  &L->norm_sa)) goto fail;
            snprintf(nw, sizeof(nw), "dec.L%u.sa.q.w",     l); (void)coh2_resolve_lin(f, nw, NULL, &L->sa_q_w, &L->sa_q_data, NULL);
            snprintf(nw, sizeof(nw), "dec.L%u.sa.k.w",     l); (void)coh2_resolve_lin(f, nw, NULL, &L->sa_k_w, &L->sa_k_data, NULL);
            snprintf(nw, sizeof(nw), "dec.L%u.sa.v.w",     l); (void)coh2_resolve_lin(f, nw, NULL, &L->sa_v_w, &L->sa_v_data, NULL);
            snprintf(nw, sizeof(nw), "dec.L%u.sa.q_norm",  l); if (!coh2_load_vec_opt_checked(f, nw, DHD, &L->sa_q_norm)) goto fail;
            snprintf(nw, sizeof(nw), "dec.L%u.sa.k_norm",  l); if (!coh2_load_vec_opt_checked(f, nw, DHD, &L->sa_k_norm)) goto fail;
            if (L->sa_q_norm && DHD > 0u) {
                coh2_scale_inplace_f32(L->sa_q_norm, DHD, 1.0f / sqrtf((float)DHD));
                L->sa_q_scale_folded = true;
            }
            snprintf(nw, sizeof(nw), "dec.L%u.sa.o.w",     l); (void)coh2_resolve_lin(f, nw, NULL, &L->sa_o_w, &L->sa_o_data, NULL);

            snprintf(nw, sizeof(nw), "dec.L%u.norm_ca",    l); if (!coh2_load_vec_opt_checked(f, nw, DD,  &L->norm_ca)) goto fail;
            snprintf(nw, sizeof(nw), "dec.L%u.ca.q.w",     l); (void)coh2_resolve_lin(f, nw, NULL, &L->ca_q_w, &L->ca_q_data, NULL);
            snprintf(nw, sizeof(nw), "dec.L%u.ca.k.w",     l); (void)coh2_resolve_lin(f, nw, NULL, &L->ca_k_w, &L->ca_k_data, NULL);
            snprintf(nw, sizeof(nw), "dec.L%u.ca.v.w",     l); (void)coh2_resolve_lin(f, nw, NULL, &L->ca_v_w, &L->ca_v_data, NULL);
            snprintf(nw, sizeof(nw), "dec.L%u.ca.q_norm",  l); if (!coh2_load_vec_opt_checked(f, nw, DHD, &L->ca_q_norm)) goto fail;
            snprintf(nw, sizeof(nw), "dec.L%u.ca.k_norm",  l); if (!coh2_load_vec_opt_checked(f, nw, DHD, &L->ca_k_norm)) goto fail;
            if (L->ca_q_norm && DHD > 0u) {
                coh2_scale_inplace_f32(L->ca_q_norm, DHD, 1.0f / sqrtf((float)DHD));
                L->ca_q_scale_folded = true;
            }
            snprintf(nw, sizeof(nw), "dec.L%u.ca.o.w",     l); (void)coh2_resolve_lin(f, nw, NULL, &L->ca_o_w, &L->ca_o_data, NULL);

            snprintf(nw, sizeof(nw), "dec.L%u.norm_ffn",   l); if (!coh2_load_vec_opt_checked(f, nw, DD,  &L->norm_ffn)) goto fail;
            snprintf(nw, sizeof(nw), "dec.L%u.ffn.gate.w", l); (void)coh2_resolve_lin(f, nw, NULL, &L->ffn_gate_w, &L->ffn_gate_data, NULL);
            snprintf(nw, sizeof(nw), "dec.L%u.ffn.up.w",   l); (void)coh2_resolve_lin(f, nw, NULL, &L->ffn_up_w,   &L->ffn_up_data,   NULL);
            snprintf(nw, sizeof(nw), "dec.L%u.ffn.down.w", l); (void)coh2_resolve_lin(f, nw, NULL, &L->ffn_down_w, &L->ffn_down_data, NULL);
        }
    }

    /* Precompute immutable NeoX RoPE cos/sin tables once at open (read-only -> TSan-clean) */
    uint32_t enc_rmax = 1024u;
    uint32_t dec_rmax = (c->max_length + 16u > 1024u) ? (c->max_length + 16u) : 1024u;
    if (dec_rmax > 4096u) dec_rmax = 4096u;
    coh2_build_rope_tables(c->enc_head_dim, c->rope_theta, enc_rmax,
                           &cc->enc_rope_cos, &cc->enc_rope_sin, &cc->enc_rope_max_pos);
    coh2_build_rope_tables(c->dec_head_dim, c->rope_theta, dec_rmax,
                           &cc->dec_rope_cos, &cc->dec_rope_sin, &cc->dec_rope_max_pos);
    if ((c->enc_head_dim >= 2u && (c->enc_head_dim & 1u) == 0u && (!cc->enc_rope_cos || !cc->enc_rope_sin)) ||
        (c->dec_head_dim >= 2u && (c->dec_head_dim & 1u) == 0u && (!cc->dec_rope_cos || !cc->dec_rope_sin))) {
        goto fail;
    }

    cc->ready = true;
    return true;

fail:
    coh2_cache_free(ctx);
    return false;
}

int q4_asr_cohere2_open_from_file(q4_audio_file_t *f,
                                  int n_threads,
                                  q4_asr_cohere2_ctx_t **out_ctx,
                                  char *err_buf,
                                  size_t err_cap) {
    if (out_ctx) *out_ctx = NULL;
    if (!f || !out_ctx) return Q4_AUD_ERR_ARG;

    q4_asr_cohere2_ctx_t *ctx = (q4_asr_cohere2_ctx_t *)calloc(1u, sizeof(*ctx));
    if (!ctx) return Q4_AUD_ERR_OOM;
    ctx->file      = f;
    ctx->n_threads = (n_threads > 0) ? n_threads : 4;

    /* Canonical Cohere Transcribe 2.0 Nano defaults (overridden by meta_json & tensor dims) */
    coh2_cfg_t *c = &ctx->cfg;
    c->sample_rate          = f->hdr.sample_rate ? f->hdr.sample_rate : 16000u;
    c->n_mel_bins           = f->hdr.n_mel_bins  ? f->hdr.n_mel_bins  : 128u;
    c->n_fft                = f->hdr.n_fft       ? f->hdr.n_fft       : 512u;
    c->hop_length           = f->hdr.hop_length  ? f->hdr.hop_length  : 160u;
    c->win_length           = 400u;
    c->preemphasis          = 0.97f;
    c->max_audio_clip_s     = 35.0f;
    c->overlap_chunk_second = 5.0f;
    c->subsampling_factor   = 8u;
    c->subsampling_conv_ch  = 256u;
    c->enc_layers           = 24u;
    c->enc_dim              = 768u;
    c->enc_heads            = 8u;
    c->enc_ffn_dim          = 2304u;
    c->enc_conv_kernel      = 9u;
    c->enc_ff_scale         = 0.5f;
    c->dec_layers           = 4u;
    c->dec_dim              = 1024u;
    c->dec_heads            = 8u;
    c->dec_kv_heads         = 4u;
    c->dec_ca_kv_heads      = 8u;
    c->dec_head_dim         = 128u;
    c->dec_ffn_dim          = 3072u;
    c->vocab_size           = 16384u;
    c->max_length           = 512u;
    c->rms_norm_eps         = 2.44140625e-10f;
    c->rope_theta           = 10000.0f;

    /* Verified Cohere Transcribe 2.0 special token IDs */
    c->nospeech_id          = 1u;
    c->pad_id               = 2u;
    c->eos_id               = 3u;
    c->bos_id               = 4u;
    c->startoftranscript_id = 4u;
    c->pnc_id               = 5u;
    c->nopnc_id             = 6u;
    c->startofcontext_id    = 7u;
    c->unklang_id           = 21u;
    c->ar_id                = 28u;
    c->en_id                = 62u;
    c->verbatim_id          = 221u;
    c->clean_id             = 222u;
    c->decoder_start_id     = 13764u;

    /* Built-in 14-language defaults (overridden verbatim by meta_json lang_ids) */
    coh2_set_lang(c, "ar", 28u);  coh2_set_lang(c, "de", 76u);  coh2_set_lang(c, "el", 77u);
    coh2_set_lang(c, "en", 62u);  coh2_set_lang(c, "es", 169u); coh2_set_lang(c, "fr", 69u);
    coh2_set_lang(c, "it", 97u);  coh2_set_lang(c, "ja", 98u);  coh2_set_lang(c, "ko", 110u);
    coh2_set_lang(c, "nl", 60u);  coh2_set_lang(c, "pl", 148u); coh2_set_lang(c, "pt", 149u);
    coh2_set_lang(c, "vi", 194u); coh2_set_lang(c, "zh", 50u);

    bool meta_has_enc_layers = false;
    bool meta_has_dec_layers = false;
    bool meta_has_sub_factor = false;

    if (f->meta_json) {
        /* Support both HuggingFace/packer aliases (n_layers, d_model, n_heads, ffn_dim, ...)
         * and canonical Q4AU keys (enc_layers, enc_dim, ...; canonical takes precedence). */
        (void)q4_aud_meta_get_u32(f->meta_json, "win_length",           &c->win_length);
        (void)q4_aud_meta_get_f32(f->meta_json, "preemphasis",          &c->preemphasis);
        (void)q4_aud_meta_get_f32(f->meta_json, "max_audio_clip_s",     &c->max_audio_clip_s);
        (void)q4_aud_meta_get_f32(f->meta_json, "overlap_chunk_second", &c->overlap_chunk_second);
        if (q4_aud_meta_get_u32(f->meta_json,   "subsampling_factor",   &c->subsampling_factor)) {
            meta_has_sub_factor = true;
        }
        (void)q4_aud_meta_get_u32(f->meta_json, "subsampling_conv_ch",  &c->subsampling_conv_ch);
        if (q4_aud_meta_get_u32(f->meta_json,   "n_layers",             &c->enc_layers)) meta_has_enc_layers = true;
        if (q4_aud_meta_get_u32(f->meta_json,   "encoder_layers",       &c->enc_layers)) meta_has_enc_layers = true;
        if (q4_aud_meta_get_u32(f->meta_json,   "enc_layers",           &c->enc_layers)) meta_has_enc_layers = true;
        (void)q4_aud_meta_get_u32(f->meta_json, "d_model",              &c->enc_dim);
        (void)q4_aud_meta_get_u32(f->meta_json, "enc_dim",              &c->enc_dim);
        (void)q4_aud_meta_get_u32(f->meta_json, "n_heads",              &c->enc_heads);
        (void)q4_aud_meta_get_u32(f->meta_json, "enc_heads",            &c->enc_heads);
        (void)q4_aud_meta_get_u32(f->meta_json, "ffn_dim",              &c->enc_ffn_dim);
        (void)q4_aud_meta_get_u32(f->meta_json, "enc_ffn_dim",          &c->enc_ffn_dim);
        (void)q4_aud_meta_get_u32(f->meta_json, "enc_conv_kernel",      &c->enc_conv_kernel);
        (void)q4_aud_meta_get_f32(f->meta_json, "enc_ff_scale",         &c->enc_ff_scale);
        if (q4_aud_meta_get_u32(f->meta_json,   "decoder_layers",       &c->dec_layers)) meta_has_dec_layers = true;
        if (q4_aud_meta_get_u32(f->meta_json,   "dec_layers",           &c->dec_layers)) meta_has_dec_layers = true;
        (void)q4_aud_meta_get_u32(f->meta_json, "decoder_d_model",      &c->dec_dim);
        (void)q4_aud_meta_get_u32(f->meta_json, "dec_dim",              &c->dec_dim);
        (void)q4_aud_meta_get_u32(f->meta_json, "decoder_heads",        &c->dec_heads);
        (void)q4_aud_meta_get_u32(f->meta_json, "dec_heads",            &c->dec_heads);
        (void)q4_aud_meta_get_u32(f->meta_json, "dec_kv_heads",         &c->dec_kv_heads);
        (void)q4_aud_meta_get_u32(f->meta_json, "dec_ca_kv_heads",      &c->dec_ca_kv_heads);
        (void)q4_aud_meta_get_u32(f->meta_json, "dec_head_dim",         &c->dec_head_dim);
        (void)q4_aud_meta_get_u32(f->meta_json, "decoder_ffn_dim",      &c->dec_ffn_dim);
        (void)q4_aud_meta_get_u32(f->meta_json, "dec_ffn_dim",          &c->dec_ffn_dim);
        (void)q4_aud_meta_get_u32(f->meta_json, "vocab_size",           &c->vocab_size);
        (void)q4_aud_meta_get_u32(f->meta_json, "max_length",           &c->max_length);
        (void)q4_aud_meta_get_f32(f->meta_json, "rms_norm_eps",         &c->rms_norm_eps);
        (void)q4_aud_meta_get_f32(f->meta_json, "rope_theta",           &c->rope_theta);
        (void)q4_aud_meta_get_u32(f->meta_json, "nospeech_id",          &c->nospeech_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "pad_id",               &c->pad_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "eos_id",               &c->eos_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "bos_id",               &c->bos_id);
        c->startoftranscript_id = c->bos_id;
        (void)q4_aud_meta_get_u32(f->meta_json, "startoftranscript_id", &c->startoftranscript_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "pnc_id",               &c->pnc_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "nopnc_id",             &c->nopnc_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "startofcontext_id",    &c->startofcontext_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "unklang_id",           &c->unklang_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "ar_id",                &c->ar_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "en_id",                &c->en_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "verbatim_id",          &c->verbatim_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "clean_id",             &c->clean_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "decoder_start_id",     &c->decoder_start_id);
        if (q4_aud_meta_get_u32(f->meta_json,   "aux_ctc_blank_id",     &c->aux_ctc_blank_id)) {
            c->has_aux_ctc_blank_id = true;
        }
        coh2_set_lang(c, "ar", c->ar_id);
        coh2_set_lang(c, "en", c->en_id);
        coh2_parse_lang_ids_json(f->meta_json, c);
    }

    /* Cross-check actual tensor shapes for Nano / 2B Pro Pack / synthetic mini packs */
    const q4_audio_tensor_entry_t *emb = q4_aud_find_tensor(f, "dec.embed");
    if (emb && emb->n_dims >= 2u) {
        c->vocab_size = emb->dims[0];
        c->dec_dim    = emb->dims[1];
    }
    const q4_audio_tensor_entry_t *br = q4_aud_find_tensor(f, "dec.bridge");
    if (br && br->n_dims >= 2u) {
        c->dec_dim = br->dims[0];
        c->enc_dim = br->dims[1];
    }
    const q4_audio_tensor_entry_t *c0 = q4_aud_find_tensor(f, "enc.pre.conv0.w");
    if (c0 && c0->n_dims >= 1u) {
        c->subsampling_conv_ch = c0->dims[0];
    }
    /* Auto-detect 2x/4x/8x subsampling from pre-encode conv tensors if omitted in meta_json */
    if (!meta_has_sub_factor) {
        if (q4_aud_find_tensor(f, "enc.pre.conv5.w"))      c->subsampling_factor = 8u;
        else if (q4_aud_find_tensor(f, "enc.pre.conv2.w")) c->subsampling_factor = 4u;
        else                                               c->subsampling_factor = 2u;
    } else {
        if (c->subsampling_factor != 2u && c->subsampling_factor != 4u && c->subsampling_factor != 8u) {
            c->subsampling_factor = 8u;
        }
    }
    /* Auto-count enc_layers / dec_layers from tensor table if omitted in meta_json */
    if (!meta_has_enc_layers) {
        uint32_t nl = 0u;
        for (uint32_t l = 0u; l < 128u; l++) {
            char nm[48];
            snprintf(nm, sizeof(nm), "enc.L%u.norm_ff1", l);
            if (!q4_aud_find_tensor(f, nm)) break;
            nl = l + 1u;
        }
        if (nl > 0u) c->enc_layers = nl;
    }
    if (!meta_has_dec_layers) {
        uint32_t nl = 0u;
        for (uint32_t l = 0u; l < 64u; l++) {
            char nm[48];
            snprintf(nm, sizeof(nm), "dec.L%u.norm_sa", l);
            if (!q4_aud_find_tensor(f, nm)) break;
            nl = l + 1u;
        }
        if (nl > 0u) c->dec_layers = nl;
    }
    const q4_audio_tensor_entry_t *efg = q4_aud_find_tensor(f, "enc.L0.ff1.gate.w");
    if (efg && efg->n_dims >= 2u) c->enc_ffn_dim = efg->dims[0];
    const q4_audio_tensor_entry_t *edw = q4_aud_find_tensor(f, "enc.L0.conv_dw.w");
    if (edw && edw->n_dims >= 2u && edw->dims[1] > 0u && (edw->dims[1] & 1u) != 0u) {
        c->enc_conv_kernel = edw->dims[1];
    }
    const q4_audio_tensor_entry_t *dfg = q4_aud_find_tensor(f, "dec.L0.ffn.gate.w");
    if (dfg && dfg->n_dims >= 2u) c->dec_ffn_dim = dfg->dims[0];
    if (c->enc_heads == 0u || (c->enc_dim % c->enc_heads) != 0u) c->enc_heads = 1u;
    c->enc_head_dim = c->enc_dim / c->enc_heads;
    if (c->dec_heads == 0u) c->dec_heads = 1u;
    const q4_audio_tensor_entry_t *saq = q4_aud_find_tensor(f, "dec.L0.sa.q.w");
    if (saq && saq->n_dims >= 2u && (saq->dims[0] % c->dec_heads) == 0u) {
        c->dec_head_dim = saq->dims[0] / c->dec_heads;
    }
    if (c->dec_head_dim == 0u) c->dec_head_dim = c->dec_dim / c->dec_heads;

    const q4_audio_tensor_entry_t *sak = q4_aud_find_tensor(f, "dec.L0.sa.k.w");
    if (sak && sak->n_dims >= 2u && c->dec_head_dim > 0u) {
        uint32_t kvh = sak->dims[0] / c->dec_head_dim;
        if (kvh > 0u && (c->dec_heads % kvh) == 0u) c->dec_kv_heads = kvh;
    }
    const q4_audio_tensor_entry_t *cak = q4_aud_find_tensor(f, "dec.L0.ca.k.w");
    if (cak && cak->n_dims >= 2u && c->dec_head_dim > 0u) {
        uint32_t kvh = cak->dims[0] / c->dec_head_dim;
        if (kvh > 0u && (c->dec_heads % kvh) == 0u) c->dec_ca_kv_heads = kvh;
    }
    if (c->dec_kv_heads == 0u || c->dec_kv_heads > c->dec_heads) c->dec_kv_heads = c->dec_heads;
    if (c->dec_ca_kv_heads == 0u || c->dec_ca_kv_heads > c->dec_heads) c->dec_ca_kv_heads = c->dec_heads;
    if (c->enc_conv_kernel == 0u || (c->enc_conv_kernel & 1u) == 0u) c->enc_conv_kernel = 9u;
    /* whisper.cpp#4283: reject NaN/Inf/negative/out-of-range float metadata fail-closed */
    if (!(c->max_audio_clip_s >= 1.0f) || !isfinite(c->max_audio_clip_s) || c->max_audio_clip_s > 600.0f) {
        c->max_audio_clip_s = 35.0f;
    }
    if (!(c->overlap_chunk_second >= 0.0f) || !isfinite(c->overlap_chunk_second)) {
        c->overlap_chunk_second = 5.0f;
    }
    if (c->overlap_chunk_second > c->max_audio_clip_s * 0.5f) {
        c->overlap_chunk_second = c->max_audio_clip_s * 0.5f;
    }
    if (!(c->preemphasis >= 0.0f) || c->preemphasis >= 1.0f || !isfinite(c->preemphasis)) {
        c->preemphasis = 0.97f;
    }
    if (!(c->rms_norm_eps > 0.0f) || c->rms_norm_eps > 1.0f || !isfinite(c->rms_norm_eps)) {
        c->rms_norm_eps = 2.44140625e-10f;
    }
    if (!(c->rope_theta > 0.0f) || !isfinite(c->rope_theta)) {
        c->rope_theta = 10000.0f;
    }
    if (!(c->enc_ff_scale > 0.0f) || !isfinite(c->enc_ff_scale)) {
        c->enc_ff_scale = 0.5f;
    }

    const q4_audio_tensor_entry_t *ctc_w = NULL;
    coh2_find_aux_ctc(f, &ctc_w, NULL);
    c->has_aux_ctc = (ctc_w != NULL && ctc_w->n_dims >= 2u &&
                      ctc_w->dims[1] == c->enc_dim && ctc_w->dims[0] >= 2u);

    /* Validate essential tensors exist */
    if (!emb || !br || !c0) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "q4_asr_cohere2_open: missing required dec.embed/dec.bridge/enc.pre.conv0.w");
        }
        free(ctx);
        return Q4_AUD_ERR_NOTFOUND;
    }

    if (c->vocab_size == 0u || c->vocab_size > 1048576u ||
        c->enc_layers > 256u || c->dec_layers > 256u ||
        c->enc_dim == 0u || c->enc_dim > 16384u ||
        c->dec_dim == 0u || c->dec_dim > 16384u ||
        c->enc_ffn_dim == 0u || c->enc_ffn_dim > 65536u ||
        c->dec_ffn_dim == 0u || c->dec_ffn_dim > 65536u ||
        c->subsampling_conv_ch == 0u || c->subsampling_conv_ch > 4096u ||
        c->enc_head_dim == 0u || c->enc_head_dim > 512u ||
        c->dec_head_dim == 0u || c->dec_head_dim > 512u ||
        (uint64_t)c->dec_heads * (uint64_t)c->dec_head_dim == 0ULL ||
        (uint64_t)c->dec_heads * (uint64_t)c->dec_head_dim > 65536ULL ||
        c->n_fft < 2u || c->n_fft > 65536u ||
        c->n_mel_bins < 8u || c->n_mel_bins > 4096u ||
        c->win_length > 65536u || c->hop_length == 0u || c->hop_length > 65536u) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "q4_asr_cohere2_open: invalid model dimensions");
        }
        free(ctx);
        return Q4_AUD_ERR_FORMAT;
    }

    /* Optional baked featurizer filterbank & Hann window (fail closed on corrupt/OOM if present) */
    const uint32_t n_bins = c->n_fft / 2u + 1u;
    if (!coh2_load_vec_opt_checked(f, "featurizer.fb", c->n_mel_bins * n_bins, &ctx->fb) ||
        !coh2_load_vec_opt_checked(f, "featurizer.window", c->win_length, &ctx->window)) {
        free(ctx->fb); free(ctx->window);
        free(ctx);
        return Q4_AUD_ERR_FORMAT;
    }

    int rc = coh2_vocab_load(f->vocab_buf, f->vocab_len, c->vocab_size, &ctx->vocab);
    if (rc != Q4_AUD_OK) {
        free(ctx->fb); free(ctx->window);
        coh2_vocab_free(&ctx->vocab);
        free(ctx);
        return rc;
    }

    if (!coh2_cache_init(ctx)) {
        free(ctx->fb); free(ctx->window);
        coh2_vocab_free(&ctx->vocab);
        free(ctx);
        return Q4_AUD_ERR_OOM;
    }

    if (pthread_mutex_init(&ctx->enc_scratch_mu, NULL) == 0) ctx->enc_scratch_mu_init = true;
    if (pthread_mutex_init(&ctx->dec_arena_mu, NULL) == 0)   ctx->dec_arena_mu_init   = true;
    if (pthread_mutex_init(&ctx->spec_mu, NULL) == 0)        ctx->spec_mu_init        = true;
    if (pthread_mutex_init(&ctx->hotword_mu, NULL) == 0)     ctx->hotword_mu_init     = true;

    *out_ctx = ctx;
    return Q4_AUD_OK;
}

int q4_asr_cohere2_set_hotwords(q4_asr_cohere2_ctx_t *ctx,
                                const char *hotwords_csv_opt,
                                float boost_score) {
    if (!ctx) return Q4_AUD_ERR_ARG;
    coh2_ac_t *new_ac = NULL;
    if (hotwords_csv_opt && hotwords_csv_opt[0]) {
        int rc = coh2_ac_build(&ctx->vocab, hotwords_csv_opt, boost_score, &new_ac);
        if (rc != Q4_AUD_OK) return rc;
    }
    if (ctx->hotword_mu_init) (void)pthread_mutex_lock(&ctx->hotword_mu);
    coh2_ac_t *old_ac = ctx->hotword_ac;
    ctx->hotword_ac = new_ac;
    if (ctx->hotword_mu_init) (void)pthread_mutex_unlock(&ctx->hotword_mu);
    free(old_ac);
    return Q4_AUD_OK;
}

void q4_asr_cohere2_close(q4_asr_cohere2_ctx_t *ctx) {
    if (!ctx) return;
    coh2_enc_scratch_free(&ctx->enc_scratch);
    coh2_dec_arena_free(&ctx->dec_arena);
    free(ctx->hotword_ac);
    ctx->hotword_ac = NULL;
    if (ctx->enc_scratch_mu_init) (void)pthread_mutex_destroy(&ctx->enc_scratch_mu);
    if (ctx->dec_arena_mu_init)   (void)pthread_mutex_destroy(&ctx->dec_arena_mu);
    if (ctx->spec_mu_init)        (void)pthread_mutex_destroy(&ctx->spec_mu);
    if (ctx->hotword_mu_init)     (void)pthread_mutex_destroy(&ctx->hotword_mu);
    coh2_cache_free(ctx);
    free(ctx->fb);
    free(ctx->window);
    coh2_vocab_free(&ctx->vocab);
    q4_aud_scratch_release();
    q4_aud_file_close(ctx->file); /* calls madvise(MADV_DONTNEED) before munmap */
    free(ctx);
}

const char *q4_asr_cohere2_model_name(const q4_asr_cohere2_ctx_t *ctx) {
    if (!ctx) return "Cohere-Transcribe-2.0-Nano";
    return (ctx->cfg.enc_layers > 24u || ctx->cfg.enc_dim >= 1024u)
         ? "Cohere-Transcribe-2.0-2B"
         : "Cohere-Transcribe-2.0-Nano";
}

bool q4_asr_cohere2_get_geom(const q4_asr_cohere2_ctx_t *ctx, q4_asr_cohere2_geom_t *out_geom) {
    if (!ctx || !out_geom) return false;
    const coh2_cfg_t *c = &ctx->cfg;
    out_geom->enc_layers         = c->enc_layers;
    out_geom->enc_dim            = c->enc_dim;
    out_geom->enc_heads          = c->enc_heads;
    out_geom->enc_ffn_dim        = c->enc_ffn_dim;
    out_geom->dec_layers         = c->dec_layers;
    out_geom->dec_dim            = c->dec_dim;
    out_geom->dec_heads          = c->dec_heads;
    out_geom->dec_kv_heads       = c->dec_kv_heads;
    out_geom->dec_ca_kv_heads    = c->dec_ca_kv_heads;
    out_geom->dec_head_dim       = c->dec_head_dim;
    out_geom->dec_ffn_dim        = c->dec_ffn_dim;
    out_geom->vocab_size         = c->vocab_size;
    out_geom->subsampling_factor = c->subsampling_factor;
    out_geom->has_aux_ctc        = c->has_aux_ctc;
    return true;
}

/* =========================================================================
 * 6b. Lossless Batched Draft-Verify Engine (IBM arXiv:2603.11243 Ready)
 *
 * NOTE: Cohere Transcribe 2.0 shipping .q4aud packs omit aux_ctc weights,
 * and upstream CohereLabs aux_ctc.heads.8 is a forced-alignment-only head
 * attached to early encoder layer 8 over a separate 14,965-token lowercase
 * alignment vocab (NOT the 16,384 decoder BPE vocab), while the 4L/8L
 * decoder accounts for only 7.1% (2B) / 14.7% (Nano) of end-to-end runtime.
 * Therefore live transcription keeps standard greedy decoding with batched
 * 6-token prompt prefill, while this lossless chunked draft-verify engine
 * stays ready and unit-tested for future packs with a full-vocab final-layer
 * aux_ctc.proj.{w,b} drafter head.
 * ========================================================================= */

static int coh2_decode_serial_ids(const q4_asr_cohere2_ctx_t *ctx,
                                  const float *ca_k,
                                  const float *ca_v,
                                  uint32_t T_enc,
                                  const uint32_t prompt[6],
                                  uint32_t *out_gids,
                                  uint32_t max_new,
                                  uint32_t *out_n_gen) {
    *out_n_gen = 0u;
    const coh2_cfg_t *c = &ctx->cfg;
    const coh2_cache_t *cc = &ctx->cache;
    const q4_audio_file_t *f = ctx->file;
    const q4_audio_tensor_entry_t *emb_te = cc->dec_embed_te;
    const q4_audio_tensor_entry_t *lm_te  = cc->dec_lm_te;
    if (!emb_te || !lm_te || !cc->dec_lm_data || !cc->dec_final_norm) return Q4_AUD_ERR_NOTFOUND;
    if (emb_te->n_dims < 2u || emb_te->dims[0] != c->vocab_size || emb_te->dims[1] != c->dec_dim ||
        lm_te->n_dims  < 2u || lm_te->dims[0]  != c->vocab_size || lm_te->dims[1]  != c->dec_dim) {
        return Q4_AUD_ERR_FORMAT;
    }

    const uint32_t max_seq = 6u + max_new;
    const uint32_t sa_kv_d = c->dec_kv_heads * c->dec_head_dim;
    const uint32_t ca_kv_d = c->dec_ca_kv_heads * c->dec_head_dim;

    coh2_dec_caches_t dc;
    memset(&dc, 0, sizeof(dc));
    dc.n_layers  = c->dec_layers;
    dc.max_seq   = max_seq;
    dc.sa_kv_dim = sa_kv_d;
    dc.T_enc     = T_enc;
    dc.ca_kv_dim = ca_kv_d;
    dc.sa_k = (float *)calloc((size_t)dc.n_layers * max_seq * sa_kv_d, sizeof(float));
    dc.sa_v = (float *)calloc((size_t)dc.n_layers * max_seq * sa_kv_d, sizeof(float));
    dc.ca_k = (float *)(uintptr_t)ca_k;
    dc.ca_v = (float *)(uintptr_t)ca_v;
    if (!dc.sa_k || !dc.sa_v) { free(dc.sa_k); free(dc.sa_v); return Q4_AUD_ERR_OOM; }

    coh2_dec_ws_t dec_ws;
    const uint32_t max_sc = (max_seq > T_enc) ? max_seq : T_enc;
    if (!coh2_dec_ws_alloc(&dec_ws, c, max_sc, ctx->n_threads)) {
        free(dc.sa_k); free(dc.sa_v);
        return Q4_AUD_ERR_OOM;
    }

    float *h_cur  = (float *)malloc((size_t)c->dec_dim * sizeof(float));
    float *h_norm = (float *)malloc((size_t)c->dec_dim * sizeof(float));
    float *logits = (float *)malloc((size_t)c->vocab_size * sizeof(float));
    if (!h_cur || !h_norm || !logits) {
        free(h_cur); free(h_norm); free(logits);
        coh2_dec_ws_free(&dec_ws);
        free(dc.sa_k); free(dc.sa_v);
        return Q4_AUD_ERR_OOM;
    }

    int rc = Q4_AUD_OK;
    uint32_t pos = 0u;
    for (int i = 0; i < 6 && rc == Q4_AUD_OK; i++) {
        rc = q4_aud_tensor_row_to_f32(f, emb_te, prompt[i], h_cur, c->dec_dim);
        if (rc != Q4_AUD_OK) break;
        rc = coh2_dec_step(ctx, &dc, &dec_ws, h_cur, pos++);
    }

    uint32_t n_gen = 0u;
    for (uint32_t step = 0u; step < max_new && rc == Q4_AUD_OK; step++) {
        q4_aud_rmsnorm(h_cur, cc->dec_final_norm, h_norm, 1u, c->dec_dim, c->rms_norm_eps);
        if (q4_aud_npu_dispatch_gemm(Q4_AUD_NPU_DOMAIN_ASR, cc->dec_lm_data, lm_te->qtype,
                                     1u, lm_te->dims[0], lm_te->dims[1],
                                     NULL, h_norm, logits, NULL) != Q4_AUD_NPU_OK) {
            q4_aud_gemv(cc->dec_lm_data, lm_te->qtype, lm_te->dims[0], lm_te->dims[1],
                        NULL, h_norm, logits, ctx->n_threads);
        }
        const uint32_t best = coh2_argmax_f32(logits, c->vocab_size);
        if (best == c->nospeech_id || best == c->eos_id) break;
        out_gids[n_gen++] = best;
        if (step + 1u >= max_new) break;
        rc = q4_aud_tensor_row_to_f32(f, emb_te, best, h_cur, c->dec_dim);
        if (rc != Q4_AUD_OK) break;
        rc = coh2_dec_step(ctx, &dc, &dec_ws, h_cur, pos++);
    }

    free(h_cur); free(h_norm); free(logits);
    coh2_dec_ws_free(&dec_ws);
    free(dc.sa_k); free(dc.sa_v);
    if (rc == Q4_AUD_OK) *out_n_gen = n_gen;
    return rc;
}

static int coh2_decode_with_draft(const q4_asr_cohere2_ctx_t *ctx,
                                  const float *ca_k,
                                  const float *ca_v,
                                  uint32_t T_enc,
                                  const uint32_t prompt[6],
                                  const uint32_t *draft_ids,
                                  uint32_t n_draft,
                                  uint32_t verify_chunk_k,
                                  uint32_t *out_gids,
                                  uint32_t max_new,
                                  uint32_t *out_n_gen,
                                  uint32_t *out_proposed,
                                  uint32_t *out_accepted,
                                  uint32_t *out_batches) {
    *out_n_gen    = 0u;
    *out_proposed = 0u;
    *out_accepted = 0u;
    *out_batches  = 0u;

    const coh2_cfg_t *c = &ctx->cfg;
    const coh2_cache_t *cc = &ctx->cache;
    const q4_audio_file_t *f = ctx->file;
    const q4_audio_tensor_entry_t *emb_te = cc->dec_embed_te;
    const q4_audio_tensor_entry_t *lm_te  = cc->dec_lm_te;
    if (!emb_te || !lm_te || !cc->dec_lm_data || !cc->dec_final_norm) return Q4_AUD_ERR_NOTFOUND;
    if (emb_te->n_dims < 2u || emb_te->dims[0] != c->vocab_size || emb_te->dims[1] != c->dec_dim ||
        lm_te->n_dims  < 2u || lm_te->dims[0]  != c->vocab_size || lm_te->dims[1]  != c->dec_dim) {
        return Q4_AUD_ERR_FORMAT;
    }
    if (max_new == 0u) return Q4_AUD_OK;

    uint32_t K_chk = (verify_chunk_k == 0u) ? 8u : verify_chunk_k;
    if (K_chk > 32u) K_chk = 32u;
    const uint32_t max_B   = K_chk + 1u;
    const uint32_t max_seq = 6u + max_new;
    const uint32_t sa_kv_d = c->dec_kv_heads * c->dec_head_dim;
    const uint32_t ca_kv_d = c->dec_ca_kv_heads * c->dec_head_dim;
    const uint32_t D       = c->dec_dim;
    const uint32_t V       = c->vocab_size;

    coh2_dec_caches_t dc;
    memset(&dc, 0, sizeof(dc));
    dc.n_layers  = c->dec_layers;
    dc.max_seq   = max_seq;
    dc.sa_kv_dim = sa_kv_d;
    dc.T_enc     = T_enc;
    dc.ca_kv_dim = ca_kv_d;
    dc.sa_k = (float *)calloc((size_t)dc.n_layers * max_seq * sa_kv_d, sizeof(float));
    dc.sa_v = (float *)calloc((size_t)dc.n_layers * max_seq * sa_kv_d, sizeof(float));
    dc.ca_k = (float *)(uintptr_t)ca_k;
    dc.ca_v = (float *)(uintptr_t)ca_v;

    const uint32_t h_rows = (max_B > 5u) ? max_B : 5u;
    float *h_batch = (float *)malloc((size_t)h_rows * D * sizeof(float));
    float *h_norm  = (float *)malloc((size_t)max_B  * D * sizeof(float));
    float *logits  = (float *)malloc((size_t)max_B  * V * sizeof(float));
    if (!dc.sa_k || !dc.sa_v || !h_batch || !h_norm || !logits) {
        free(dc.sa_k); free(dc.sa_v); free(h_batch); free(h_norm); free(logits);
        return Q4_AUD_ERR_OOM;
    }

    coh2_dec_batch_ws_t bws;
    memset(&bws, 0, sizeof(bws));
    const uint32_t max_sc_d = (max_seq > T_enc) ? max_seq : ((T_enc > 0u) ? T_enc : 1u);
    if (!coh2_dec_batch_ws_ensure(&bws, c, h_rows, max_sc_d, ctx->n_threads)) {
        free(dc.sa_k); free(dc.sa_v); free(h_batch); free(h_norm); free(logits);
        return Q4_AUD_ERR_OOM;
    }

    /* Prefill prompt[0..4] in one batch; prompt[5] becomes the initial anchor token */
    int rc = Q4_AUD_OK;
    for (uint32_t i = 0u; i < 5u && rc == Q4_AUD_OK; i++) {
        rc = q4_aud_tensor_row_to_f32(f, emb_te, prompt[i], h_batch + (size_t)i * D, D);
    }
    if (rc == Q4_AUD_OK) {
        rc = coh2_dec_step_batch(ctx, &dc, &bws, h_batch, 0u, 5u);
    }

    uint32_t pos        = 5u;
    uint32_t anchor_tok = prompt[5];
    uint32_t n_gen      = 0u;
    uint32_t d_idx      = 0u;
    uint32_t n_prop     = 0u;
    uint32_t n_acc      = 0u;
    uint32_t n_batches  = 0u;
    bool     done       = false;

    while (!done && n_gen < max_new && rc == Q4_AUD_OK) {
        uint32_t k = 0u;
        uint32_t cand[32];
        if (draft_ids && d_idx < n_draft && max_new - n_gen > 1u) {
            uint32_t k_lim = K_chk;
            if (k_lim > n_draft - d_idx)     k_lim = n_draft - d_idx;
            if (k_lim > max_new - n_gen - 1u) k_lim = max_new - n_gen - 1u;
            if (pos + 1u + k_lim > max_seq)  k_lim = (pos + 1u < max_seq) ? (max_seq - pos - 1u) : 0u;
            while (k < k_lim) {
                const uint32_t tid = draft_ids[d_idx + k];
                if (tid >= V) break;
                cand[k++] = tid;
            }
        }

        const uint32_t B = 1u + k;
        rc = q4_aud_tensor_row_to_f32(f, emb_te, anchor_tok, h_batch, D);
        for (uint32_t j = 0u; j < k && rc == Q4_AUD_OK; j++) {
            rc = q4_aud_tensor_row_to_f32(f, emb_te, cand[j], h_batch + (size_t)(j + 1u) * D, D);
        }
        if (rc != Q4_AUD_OK) break;

        rc = coh2_dec_step_batch(ctx, &dc, &bws, h_batch, pos, B);
        if (rc != Q4_AUD_OK) break;

        q4_aud_rmsnorm(h_batch, cc->dec_final_norm, h_norm, B, D, c->rms_norm_eps);
        q4_aud_gemm(cc->dec_lm_data, lm_te->qtype, B, V, D, NULL, h_norm, logits, ctx->n_threads);
        n_batches++;
        n_prop += k;

        for (uint32_t j = 0u; j <= k; j++) {
            const uint32_t pred = coh2_argmax_f32(logits + (size_t)j * V, V);
            if (pred == c->nospeech_id || pred == c->eos_id) {
                done = true;
                break;
            }
            out_gids[n_gen++] = pred;
            if (n_gen >= max_new) {
                done = true;
                break;
            }
            if (j < k) {
                if (pred == cand[j]) {
                    n_acc++;
                    d_idx++;
                } else {
                    /* Exact KV rollback: slots [pos .. pos + j] are valid; discard [pos + j + 1 .. pos + k] */
                    pos        = pos + j + 1u;
                    anchor_tok = pred;
                    d_idx++; /* advance past rejected draft slot */
                    break;
                }
            } else {
                /* Bonus token after all k drafts accepted */
                pos        = pos + k + 1u;
                anchor_tok = pred;
                if (draft_ids && d_idx < n_draft && draft_ids[d_idx] == pred) {
                    d_idx++;
                }
            }
        }
    }

    coh2_dec_batch_ws_free(&bws);
    free(dc.sa_k); free(dc.sa_v);
    free(h_batch); free(h_norm); free(logits);
    if (rc == Q4_AUD_OK) {
        *out_n_gen    = n_gen;
        *out_proposed = n_prop;
        *out_accepted = n_acc;
        *out_batches  = n_batches;
    }
    return rc;
}

int q4_asr_cohere2_verify_draft_test(const q4_asr_cohere2_ctx_t *ctx,
                                     const float *pcm_16k,
                                     size_t n_samples,
                                     const char *lang_hint_opt,
                                     const uint32_t *draft_ids,
                                     uint32_t n_draft,
                                     uint32_t verify_chunk_k,
                                     q4_asr_cohere2_spec_stats_t *out_stats) {
    if (!ctx || !pcm_16k || n_samples == 0u || !out_stats) return Q4_AUD_ERR_ARG;
    memset(out_stats, 0, sizeof(*out_stats));

    const coh2_cfg_t *c = &ctx->cfg;
    float *mel_tm = NULL;
    uint32_t T_mel = 0u;
    int rc = q4_aud_mel_cohere_128(pcm_16k, n_samples, c->sample_rate,
                                   c->n_fft, c->win_length, c->hop_length,
                                   c->n_mel_bins, c->preemphasis,
                                   ctx->fb, ctx->window, &mel_tm, &T_mel);
    if (rc != Q4_AUD_OK) return rc;

    float *enc_out = NULL;
    uint32_t T_enc = 0u;
    rc = coh2_run_encoder_ex(ctx, mel_tm, T_mel, 0u, &enc_out, &T_enc);
    free(mel_tm);
    if (rc != Q4_AUD_OK) return rc;

    const uint32_t ca_kv_d = c->dec_ca_kv_heads * c->dec_head_dim;
    float *ca_k = (float *)malloc((size_t)c->dec_layers * T_enc * ca_kv_d * sizeof(float));
    float *ca_v = (float *)malloc((size_t)c->dec_layers * T_enc * ca_kv_d * sizeof(float));
    if (!ca_k || !ca_v) {
        free(enc_out); free(ca_k); free(ca_v);
        return Q4_AUD_ERR_OOM;
    }
    rc = coh2_compute_ca_kv_slice(ctx, enc_out, T_enc, ca_k, ca_v);
    free(enc_out);
    if (rc != Q4_AUD_OK) { free(ca_k); free(ca_v); return rc; }

    const uint32_t max_new = (c->max_length > 0u && c->max_length <= 4096u) ? c->max_length : 512u;
    uint32_t *g_ser  = (uint32_t *)calloc(max_new, sizeof(uint32_t));
    uint32_t *g_spec = (uint32_t *)calloc(max_new, sizeof(uint32_t));
    if (!g_ser || !g_spec) {
        free(g_ser); free(g_spec); free(ca_k); free(ca_v);
        return Q4_AUD_ERR_OOM;
    }

    const double chunk_sec = (double)n_samples / (double)c->sample_rate;
    uint32_t prompt[6];
    coh2_select_prompt_tokens(c, lang_hint_opt, chunk_sec, prompt, NULL);

    uint32_t n_ser = 0u, n_spec = 0u, n_prop = 0u, n_acc = 0u, n_bat = 0u;
    rc = coh2_decode_serial_ids(ctx, ca_k, ca_v, T_enc, prompt, g_ser, max_new, &n_ser);
    if (rc == Q4_AUD_OK) {
        rc = coh2_decode_with_draft(ctx, ca_k, ca_v, T_enc, prompt,
                                    draft_ids, n_draft, verify_chunk_k,
                                    g_spec, max_new, &n_spec, &n_prop, &n_acc, &n_bat);
    }

    if (rc == Q4_AUD_OK) {
        uint32_t mism = 0u;
        const uint32_t lim = (n_ser > n_spec) ? n_ser : n_spec;
        for (uint32_t i = 0u; i < lim; i++) {
            if (i >= n_ser || i >= n_spec || g_ser[i] != g_spec[i]) mism++;
        }
        out_stats->n_serial_tokens  = n_ser;
        out_stats->n_spec_tokens    = n_spec;
        out_stats->n_draft_proposed = n_prop;
        out_stats->n_draft_accepted = n_acc;
        out_stats->n_verify_batches = n_bat;
        out_stats->token_mismatches = mism;
    }

    free(g_ser); free(g_spec); free(ca_k); free(ca_v);
    return rc;
}

int q4_asr_cohere2_transcribe_f32(q4_asr_cohere2_ctx_t *ctx,
                                  const float *pcm_16k,
                                  size_t n_samples,
                                  const char *lang_hint_opt,
                                  uint64_t t0_ns,
                                  q4_asr_result_t *out_res) {
    if (!ctx || !pcm_16k || n_samples == 0u || !out_res) return Q4_AUD_ERR_ARG;
    const coh2_cfg_t *c = &ctx->cfg;
    const double audio_sec = (double)n_samples / (double)c->sample_rate;
    const uint32_t total_dur_ms = (uint32_t)llround(audio_sec * 1000.0);

    /* Sanitize any non-finite (+/-Inf/NaN) input samples once before chunking & mel */
    bool has_nonfinite = false;
    for (size_t i = 0u; i < n_samples; i++) {
        if (!isfinite(pcm_16k[i])) { has_nonfinite = true; break; }
    }
    float *sanitized_owned = NULL;
    const float *pcm_use = pcm_16k;
    if (has_nonfinite) {
        sanitized_owned = (float *)malloc(n_samples * sizeof(float));
        if (!sanitized_owned) return Q4_AUD_ERR_OOM;
        for (size_t i = 0u; i < n_samples; i++) {
            sanitized_owned[i] = isfinite(pcm_16k[i]) ? pcm_16k[i] : 0.0f;
        }
        pcm_use = sanitized_owned;
    }

    const double clip_s = (isfinite(c->max_audio_clip_s) && c->max_audio_clip_s >= 1.0f &&
                           c->max_audio_clip_s <= 600.0f)
                        ? (double)c->max_audio_clip_s : 35.0;
    const double ov_s   = (isfinite(c->overlap_chunk_second) && c->overlap_chunk_second >= 0.0f)
                        ? (double)c->overlap_chunk_second : 5.0;
    const size_t max_clip = (size_t)llround(clip_s * (double)c->sample_rate);
    double search_s = (ov_s > 10.0) ? ov_s : 10.0;
    if (search_s > clip_s * 0.5) search_s = clip_s * 0.5;
    const size_t search_w = (size_t)llround(search_s * (double)c->sample_rate);

    size_t acc_cap = 256u;
    size_t acc_len = 0u;
    char *acc = (char *)calloc(acc_cap, 1u);
    if (!acc) { free(sanitized_owned); return Q4_AUD_ERR_OOM; }

    q4_asr_segment_t *all_segs = NULL;
    uint32_t n_all_segs = 0u, cap_all_segs = 0u;
    uint32_t prev_seg_end = 0u;
    char prompt_lang_used[16] = {0};

    uint32_t total_tokens = 0u;
    size_t idx = 0u;
    int rc = Q4_AUD_OK;

    while (idx < n_samples && rc == Q4_AUD_OK) {
        size_t end = n_samples;
        if (max_clip > 0u && n_samples - idx > max_clip) {
            const size_t s_end   = idx + max_clip;
            const size_t s_start = (s_end > idx + search_w) ? (s_end - search_w) : (idx + max_clip / 2u);
            end = coh2_find_quiet_split(pcm_use, s_start, s_end, c->sample_rate);
            if (end <= idx || end > s_end) end = s_end;
        }

        const uint32_t chunk_off_ms = (uint32_t)llround(((double)idx * 1000.0) / (double)c->sample_rate);
        char *chunk_txt = NULL;
        uint32_t chunk_toks = 0u;
        q4_asr_segment_t *csegs = NULL;
        uint32_t cn = 0u;
        char chunk_plang[16] = {0};
        rc = coh2_transcribe_chunk(ctx, pcm_use + idx, end - idx, chunk_off_ms, lang_hint_opt,
                                   chunk_plang, &chunk_txt, &chunk_toks, &csegs, &cn);
        if (rc != Q4_AUD_OK) {
            free(chunk_txt);
            for (uint32_t k = 0u; k < cn; k++) free(csegs[k].text);
            free(csegs);
            break;
        }
        if (prompt_lang_used[0] == '\0' && chunk_plang[0] != '\0') {
            snprintf(prompt_lang_used, sizeof(prompt_lang_used), "%s", chunk_plang);
        }
        total_tokens += chunk_toks;
        if (chunk_txt && chunk_txt[0]) {
            const size_t clen = strlen(chunk_txt);
            const size_t need = acc_len + (acc_len > 0u ? 1u : 0u) + clen + 1u;
            if (need > acc_cap) {
                size_t ncap = acc_cap * 2u;
                while (ncap < need) ncap *= 2u;
                char *nb = (char *)realloc(acc, ncap);
                if (!nb) {
                    free(chunk_txt);
                    for (uint32_t k = 0u; k < cn; k++) free(csegs[k].text);
                    free(csegs);
                    rc = Q4_AUD_ERR_OOM;
                    break;
                }
                acc = nb;
                acc_cap = ncap;
            }
            if (acc_len > 0u) acc[acc_len++] = ' ';
            memcpy(acc + acc_len, chunk_txt, clen);
            acc_len += clen;
            acc[acc_len] = '\0';
        }
        free(chunk_txt);

        if (cn > 0u && csegs) {
            if (n_all_segs + cn > cap_all_segs) {
                uint32_t nc = (cap_all_segs > 0u) ? (cap_all_segs * 2u) : 16u;
                while (nc < n_all_segs + cn) nc *= 2u;
                q4_asr_segment_t *ns = (q4_asr_segment_t *)realloc(all_segs, (size_t)nc * sizeof(*ns));
                if (!ns) {
                    for (uint32_t k = 0u; k < cn; k++) free(csegs[k].text);
                    free(csegs);
                    rc = Q4_AUD_ERR_OOM;
                    break;
                }
                all_segs     = ns;
                cap_all_segs = nc;
            }
            for (uint32_t k = 0u; k < cn; k++) {
                uint32_t s_ms = csegs[k].start_ms;
                uint32_t e_ms = csegs[k].end_ms;
                if (s_ms < prev_seg_end) s_ms = prev_seg_end;
                if (s_ms > total_dur_ms) s_ms = total_dur_ms;
                if (e_ms < s_ms)         e_ms = s_ms;
                if (e_ms > total_dur_ms) e_ms = total_dur_ms;
                prev_seg_end = e_ms;
                all_segs[n_all_segs].text     = csegs[k].text;
                all_segs[n_all_segs].start_ms = s_ms;
                all_segs[n_all_segs].end_ms   = e_ms;
                all_segs[n_all_segs].conf     = csegs[k].conf;
                n_all_segs++;
            }
            free(csegs);
        }
        idx = end;
    }

    free(sanitized_owned);
    if (rc != Q4_AUD_OK) {
        free(acc);
        for (uint32_t k = 0u; k < n_all_segs; k++) free(all_segs[k].text);
        free(all_segs);
        return rc;
    }

    const double elapsed_ms = (double)(q4_aud_now_ns() - t0_ns) * 1e-6;
    out_res->text       = acc;
    out_res->audio_sec  = audio_sec;
    out_res->elapsed_ms = elapsed_ms;
    out_res->rtf        = (audio_sec > 1e-6) ? ((elapsed_ms * 1e-3) / audio_sec) : 0.0;
    out_res->n_tokens   = total_tokens;
    out_res->segments   = all_segs;
    out_res->n_segments = n_all_segs;
    coh2_detect_lang_tag(acc, lang_hint_opt, prompt_lang_used, out_res->language);
    return Q4_AUD_OK;
}

/* =========================================================================
 * 7. Incremental Chunked Streaming ASR Encoder Session
 *    - Computes Mel + overlapped FastConformer + Decoder CA K/V while user speaks!
 *    - EXACT mode: 0-ULP bit-identical vs offline q4_asr_cohere2_transcribe_f32.
 *    - CHUNKED mode: online stride-aligned encoder + CA K/V -> ~20-50 ms post-VAD!
 * ========================================================================= */

struct q4_asr_cohere2_stream_s {
    q4_asr_cohere2_ctx_t        *ctx;
    q4_aud_mel_cohere_stream_t  *mel;
    q4_asr_stream_mode_t         mode;
    char                         lang_hint[2048];
    bool                         has_lang_hint;
    uint32_t                     chunk_enc;
    uint32_t                     left_enc;
    uint32_t                     right_enc;
    size_t                       max_clip_samples;

    /* #1623 opt-in non-mutating streaming partial cadence (0 = disabled -> 0 overhead) */
    uint32_t                     partial_interval_ms;
    uint32_t                     last_partial_ms;
    q4_asr_partial_cb_t          partial_cb;
    void                        *partial_user;

    /* Buffered sanitized 16 kHz PCM for VAD timestamps & >35s auto-chunk fallback */
    float                       *pcm_buf;
    size_t                       pcm_len;
    size_t                       pcm_cap;
    float                        peak_abs;
    double                       sum_sq;
    bool                         exceeded_clip_cap;

    /* Online precomputed per-layer Decoder Cross-Attention K/V caches (CHUNKED mode) */
    float                      **ca_k_layers; /* [dec_layers][enc_cap * ca_kv_dim] */
    float                      **ca_v_layers; /* [dec_layers][enc_cap * ca_kv_dim] */
    float                       *enc_out_acc; /* optional [enc_cap * enc_dim] if has_aux_ctc */
    uint32_t                     enc_emitted;
    uint32_t                     enc_cap;

    q4_asr_stream_stats_t        stats;
    bool                         finished;
};

static int coh2_stream_append_enc_core(q4_asr_cohere2_stream_t *st,
                                       const float *core_enc,
                                       uint32_t core_T) {
    if (core_T == 0u) return Q4_AUD_OK;
    const coh2_cfg_t *c = &st->ctx->cfg;
    const uint32_t ca_kv_d = c->dec_ca_kv_heads * c->dec_head_dim;

    if (st->enc_emitted + core_T > st->enc_cap) {
        uint32_t ncap = (st->enc_cap > 0u) ? (st->enc_cap * 2u) : 64u;
        while (ncap < st->enc_emitted + core_T) {
            if (ncap > UINT32_MAX / 2u) return Q4_AUD_ERR_OOM;
            ncap *= 2u;
        }
        for (uint32_t l = 0u; l < c->dec_layers; l++) {
            float *nk = (float *)realloc(st->ca_k_layers[l], (size_t)ncap * ca_kv_d * sizeof(float));
            if (!nk) return Q4_AUD_ERR_OOM;
            st->ca_k_layers[l] = nk;
            float *nv = (float *)realloc(st->ca_v_layers[l], (size_t)ncap * ca_kv_d * sizeof(float));
            if (!nv) return Q4_AUD_ERR_OOM;
            st->ca_v_layers[l] = nv;
        }
        if (c->has_aux_ctc) {
            float *ne = (float *)realloc(st->enc_out_acc, (size_t)ncap * c->enc_dim * sizeof(float));
            if (!ne) return Q4_AUD_ERR_OOM;
            st->enc_out_acc = ne;
        }
        st->enc_cap = ncap;
    }

    float *tmp_k = (float *)malloc((size_t)c->dec_layers * core_T * ca_kv_d * sizeof(float));
    float *tmp_v = (float *)malloc((size_t)c->dec_layers * core_T * ca_kv_d * sizeof(float));
    if (!tmp_k || !tmp_v) { free(tmp_k); free(tmp_v); return Q4_AUD_ERR_OOM; }

    int rc = coh2_compute_ca_kv_slice(st->ctx, core_enc, core_T, tmp_k, tmp_v);
    if (rc == Q4_AUD_OK) {
        const size_t slice_floats = (size_t)core_T * ca_kv_d;
        for (uint32_t l = 0u; l < c->dec_layers; l++) {
            memcpy(st->ca_k_layers[l] + (size_t)st->enc_emitted * ca_kv_d,
                   tmp_k + (size_t)l * slice_floats,
                   slice_floats * sizeof(float));
            memcpy(st->ca_v_layers[l] + (size_t)st->enc_emitted * ca_kv_d,
                   tmp_v + (size_t)l * slice_floats,
                   slice_floats * sizeof(float));
        }
        if (c->has_aux_ctc && st->enc_out_acc) {
            memcpy(st->enc_out_acc + (size_t)st->enc_emitted * c->enc_dim,
                   core_enc, (size_t)core_T * c->enc_dim * sizeof(float));
        }
        st->enc_emitted += core_T;
    }
    free(tmp_k);
    free(tmp_v);
    return rc;
}

static int coh2_stream_encode_window(q4_asr_cohere2_stream_t *st,
                                     uint32_t core_target_enc,
                                     bool is_final,
                                     uint32_t *out_added_enc) {
    *out_added_enc = 0u;
    const coh2_cfg_t *c = &st->ctx->cfg;
    const uint32_t S = c->subsampling_factor;
    uint32_t mel_total = 0u, n_mels = 0u;
    (void)q4_aud_mel_cohere_stream_raw_mel(st->mel, &mel_total, &n_mels);
    if (mel_total == 0u) return Q4_AUD_OK;

    const uint32_t win_e0    = (st->enc_emitted >= st->left_enc) ? (st->enc_emitted - st->left_enc) : 0u;
    const uint32_t drop_left = st->enc_emitted - win_e0;
    const uint32_t win_mel0  = win_e0 * S;
    uint32_t win_mel_len     = 0u;

    if (is_final) {
        if (mel_total <= win_mel0) return Q4_AUD_OK;
        win_mel_len = mel_total - win_mel0;
    } else {
        const uint32_t win_e1 = core_target_enc + st->right_enc;
        const uint32_t need_mel = win_e1 * S;
        if (mel_total < need_mel || win_e1 <= win_e0) return Q4_AUD_OK;
        win_mel_len = need_mel - win_mel0;
    }

    float *norm_slice = (float *)malloc((size_t)win_mel_len * c->n_mel_bins * sizeof(float));
    if (!norm_slice) return Q4_AUD_ERR_OOM;
    int rc = q4_aud_mel_cohere_stream_copy_norm_slice(st->mel, win_mel0, win_mel_len, norm_slice);
    if (rc != Q4_AUD_OK) { free(norm_slice); return rc; }

    float *win_enc = NULL;
    uint32_t win_T = 0u;
    rc = coh2_run_encoder_ex(st->ctx, norm_slice, win_mel_len, win_e0, &win_enc, &win_T);
    free(norm_slice);
    if (rc != Q4_AUD_OK) return rc;

    uint32_t add_T = 0u;
    if (is_final) {
        add_T = (win_T > drop_left) ? (win_T - drop_left) : 0u;
    } else {
        const uint32_t want_T = core_target_enc - st->enc_emitted;
        if (win_T > drop_left) {
            add_T = win_T - drop_left;
            if (add_T > want_T) add_T = want_T;
        }
    }

    if (add_T > 0u) {
        rc = coh2_stream_append_enc_core(st, win_enc + (size_t)drop_left * c->enc_dim, add_T);
    }
    free(win_enc);
    if (rc == Q4_AUD_OK) *out_added_enc = add_T;
    return rc;
}

int q4_asr_cohere2_stream_begin(q4_asr_cohere2_ctx_t *ctx,
                                const q4_asr_stream_cfg_t *cfg_opt,
                                q4_asr_cohere2_stream_t **out_stream) {
    if (out_stream) *out_stream = NULL;
    if (!ctx || !out_stream) return Q4_AUD_ERR_ARG;

    q4_asr_stream_cfg_t cfg;
    q4_asr_stream_cfg_default(&cfg);
    if (cfg_opt) {
        if (cfg_opt->mode == Q4_ASR_STREAM_MODE_EXACT || cfg_opt->mode == Q4_ASR_STREAM_MODE_CHUNKED) {
            cfg.mode = cfg_opt->mode;
        }
        if (cfg_opt->chunk_ms > 0u)     cfg.chunk_ms     = cfg_opt->chunk_ms;
        if (cfg_opt->left_ctx_ms > 0u)  cfg.left_ctx_ms  = cfg_opt->left_ctx_ms;
        if (cfg_opt->right_ctx_ms > 0u) cfg.right_ctx_ms = cfg_opt->right_ctx_ms;
        cfg.lang_hint_opt       = cfg_opt->lang_hint_opt;
        cfg.partial_interval_ms = cfg_opt->partial_interval_ms;
        cfg.partial_cb          = cfg_opt->partial_cb;
        cfg.partial_user        = cfg_opt->partial_user;
    }

    const coh2_cfg_t *c = &ctx->cfg;
    q4_asr_cohere2_stream_t *st = (q4_asr_cohere2_stream_t *)calloc(1u, sizeof(*st));
    if (!st) return Q4_AUD_ERR_OOM;

    st->ctx                 = ctx;
    st->mode                = cfg.mode;
    st->partial_interval_ms = cfg.partial_interval_ms;
    st->partial_cb          = cfg.partial_cb;
    st->partial_user        = cfg.partial_user;
    if (cfg.lang_hint_opt && cfg.lang_hint_opt[0]) {
        snprintf(st->lang_hint, sizeof(st->lang_hint), "%s", cfg.lang_hint_opt);
        st->has_lang_hint = true;
    }

    const uint32_t S = (c->subsampling_factor > 0u) ? c->subsampling_factor : 8u;
    const double enc_frame_ms = 1000.0 * (double)c->hop_length * (double)S / (double)c->sample_rate;
    const double ef_ms = (enc_frame_ms > 1.0) ? enc_frame_ms : 80.0;
    st->chunk_enc = (uint32_t)llround((double)cfg.chunk_ms / ef_ms);
    st->left_enc  = (uint32_t)llround((double)cfg.left_ctx_ms / ef_ms);
    st->right_enc = (uint32_t)llround((double)cfg.right_ctx_ms / ef_ms);
    if (st->chunk_enc == 0u) st->chunk_enc = 1u;
    st->max_clip_samples = (size_t)llround((double)c->max_audio_clip_s * (double)c->sample_rate);

    st->mel = q4_aud_mel_cohere_stream_create(c->sample_rate, c->n_fft, c->win_length,
                                              c->hop_length, c->n_mel_bins, c->preemphasis,
                                              ctx->fb, ctx->window);
    if (!st->mel) {
        q4_asr_cohere2_stream_destroy(st);
        return Q4_AUD_ERR_OOM;
    }

    if (st->mode == Q4_ASR_STREAM_MODE_CHUNKED && c->dec_layers > 0u) {
        st->ca_k_layers = (float **)calloc(c->dec_layers, sizeof(float *));
        st->ca_v_layers = (float **)calloc(c->dec_layers, sizeof(float *));
        if (!st->ca_k_layers || !st->ca_v_layers) {
            q4_asr_cohere2_stream_destroy(st);
            return Q4_AUD_ERR_OOM;
        }
    }

    *out_stream = st;
    return Q4_AUD_OK;
}

int q4_asr_cohere2_stream_feed_f32(q4_asr_cohere2_stream_t *st,
                                   const float *pcm_16k,
                                   size_t n_samples) {
    if (!st || st->finished) return Q4_AUD_ERR_ARG;
    if (n_samples == 0u) return Q4_AUD_OK;
    if (!pcm_16k) return Q4_AUD_ERR_ARG;

    const uint64_t t0 = q4_aud_now_ns();
    const size_t max_elems = (SIZE_MAX / 2u) / sizeof(float);
    if (n_samples > max_elems || st->pcm_len > max_elems - n_samples) {
        return Q4_AUD_ERR_OOM;
    }
    const size_t need = st->pcm_len + n_samples;
    if (need > st->pcm_cap) {
        size_t ncap = (st->pcm_cap > 0u) ? st->pcm_cap : 16384u;
        if (ncap > max_elems) ncap = max_elems;
        while (ncap < need) {
            ncap = (ncap <= max_elems / 2u) ? (ncap * 2u) : need;
        }
        float *nb = (float *)realloc(st->pcm_buf, ncap * sizeof(float));
        if (!nb) return Q4_AUD_ERR_OOM;
        st->pcm_buf = nb;
        st->pcm_cap = ncap;
    }

    float *dst = st->pcm_buf + st->pcm_len;
    for (size_t i = 0u; i < n_samples; i++) {
        const float v = isfinite(pcm_16k[i]) ? pcm_16k[i] : 0.0f;
        dst[i] = v;
        const float av = fabsf(v);
        if (av > st->peak_abs) st->peak_abs = av;
        st->sum_sq += (double)v * (double)v;
    }
    st->pcm_len = need;
    st->stats.samples_fed = st->pcm_len;

    if (st->max_clip_samples > 0u && st->pcm_len > st->max_clip_samples) {
        st->exceeded_clip_cap = true;
    }

    uint32_t mel_total = 0u;
    int rc = q4_aud_mel_cohere_stream_feed_f32(st->mel, dst, n_samples, &mel_total);
    if (rc != Q4_AUD_OK) return rc;
    st->stats.mel_frames_computed = mel_total;

    if (st->mode == Q4_ASR_STREAM_MODE_CHUNKED && !st->exceeded_clip_cap) {
        const uint32_t S = (st->ctx->cfg.subsampling_factor > 0u) ? st->ctx->cfg.subsampling_factor : 8u;
        for (;;) {
            const uint32_t target_enc = st->enc_emitted + st->chunk_enc;
            const uint32_t need_mel   = (target_enc + st->right_enc) * S;
            if (mel_total < need_mel) break;
            uint32_t added = 0u;
            rc = coh2_stream_encode_window(st, target_enc, false, &added);
            if (rc != Q4_AUD_OK) return rc;
            if (added == 0u) break;
            st->stats.chunks_encoded_online++;
            st->stats.enc_frames_online += added;
        }
    }

    if (st->partial_interval_ms > 0u && st->partial_cb != NULL && !st->exceeded_clip_cap) {
        const uint32_t sr = (st->ctx->cfg.sample_rate > 0u) ? st->ctx->cfg.sample_rate : 16000u;
        const uint64_t audio_ms64 = ((uint64_t)st->pcm_len * 1000ULL) / (uint64_t)sr;
        const uint32_t audio_ms = (audio_ms64 > UINT32_MAX) ? UINT32_MAX : (uint32_t)audio_ms64;
        if (audio_ms >= 240u && audio_ms >= st->last_partial_ms &&
            (audio_ms - st->last_partial_ms) >= st->partial_interval_ms) {
            char pbuf[1024];
            pbuf[0] = '\0';
            if (q4_asr_cohere2_stream_peek_partial(st, pbuf, sizeof(pbuf)) == Q4_AUD_OK) {
                st->last_partial_ms = audio_ms;
                st->partial_cb(pbuf, audio_ms, st->partial_user);
            }
        }
    }

    st->stats.feed_compute_ms += (double)(q4_aud_now_ns() - t0) * 1e-6;
    return Q4_AUD_OK;
}

/* #1623 Non-mutating streaming partial peek: snapshots current audio/encoder state
 * without mutating st->enc_emitted, st->mel, st->stats, or ctx->spec_tbl. */
int q4_asr_cohere2_stream_peek_partial(q4_asr_cohere2_stream_t *st,
                                       char *out_buf,
                                       size_t out_cap) {
    if (out_buf && out_cap > 0u) out_buf[0] = '\0';
    if (!st || !out_buf || out_cap == 0u || st->finished) return Q4_AUD_ERR_ARG;

    const coh2_cfg_t *c = &st->ctx->cfg;
    uint32_t mel_total = 0u, n_mels = 0u;
    (void)q4_aud_mel_cohere_stream_raw_mel(st->mel, &mel_total, &n_mels);
    if (mel_total == 0u || st->pcm_len == 0u || st->peak_abs < 1e-4f) {
        return Q4_AUD_OK;
    }

    const uint32_t S = (c->subsampling_factor > 0u) ? c->subsampling_factor : 8u;
    const uint32_t ca_kv_d = c->dec_ca_kv_heads * c->dec_head_dim;
    const char *lhint = st->has_lang_hint ? st->lang_hint : NULL;

    float *ca_k_flat = NULL;
    float *ca_v_flat = NULL;
    uint32_t T_enc = 0u;
    int rc = Q4_AUD_OK;

    if (st->mode == Q4_ASR_STREAM_MODE_CHUNKED && !st->exceeded_clip_cap) {
        /* Combine already-emitted CHUNKED CA K/V + temporary non-mutating tail window */
        const uint32_t base_T = st->enc_emitted;
        uint32_t tail_T = 0u;
        float *tail_k = NULL;
        float *tail_v = NULL;
        const uint32_t win_e0    = (base_T >= st->left_enc) ? (base_T - st->left_enc) : 0u;
        const uint32_t drop_left = base_T - win_e0;
        const uint32_t win_mel0  = win_e0 * S;
        if (mel_total > win_mel0) {
            const uint32_t win_mel_len = mel_total - win_mel0;
            float *norm_slice = (float *)malloc((size_t)win_mel_len * c->n_mel_bins * sizeof(float));
            if (!norm_slice) return Q4_AUD_ERR_OOM;
            rc = q4_aud_mel_cohere_stream_copy_norm_slice(st->mel, win_mel0, win_mel_len, norm_slice);
            float *win_enc = NULL;
            uint32_t win_T = 0u;
            if (rc == Q4_AUD_OK) {
                rc = coh2_run_encoder_ex(st->ctx, norm_slice, win_mel_len, win_e0, &win_enc, &win_T);
            }
            free(norm_slice);
            if (rc == Q4_AUD_OK && win_T > drop_left) {
                tail_T = win_T - drop_left;
                tail_k = (float *)malloc((size_t)c->dec_layers * tail_T * ca_kv_d * sizeof(float));
                tail_v = (float *)malloc((size_t)c->dec_layers * tail_T * ca_kv_d * sizeof(float));
                if (!tail_k || !tail_v) {
                    rc = Q4_AUD_ERR_OOM;
                } else {
                    rc = coh2_compute_ca_kv_slice(st->ctx,
                                                  win_enc + (size_t)drop_left * c->enc_dim,
                                                  tail_T, tail_k, tail_v);
                }
            }
            free(win_enc);
        }
        if (rc != Q4_AUD_OK) {
            free(tail_k); free(tail_v);
            return rc;
        }
        T_enc = base_T + tail_T;
        if (T_enc == 0u) {
            free(tail_k); free(tail_v);
            return Q4_AUD_OK;
        }
        ca_k_flat = (float *)malloc((size_t)c->dec_layers * T_enc * ca_kv_d * sizeof(float));
        ca_v_flat = (float *)malloc((size_t)c->dec_layers * T_enc * ca_kv_d * sizeof(float));
        if (!ca_k_flat || !ca_v_flat) {
            free(tail_k); free(tail_v); free(ca_k_flat); free(ca_v_flat);
            return Q4_AUD_ERR_OOM;
        }
        for (uint32_t l = 0u; l < c->dec_layers; l++) {
            float *dk = ca_k_flat + (size_t)l * T_enc * ca_kv_d;
            float *dv = ca_v_flat + (size_t)l * T_enc * ca_kv_d;
            if (base_T > 0u) {
                memcpy(dk, st->ca_k_layers[l], (size_t)base_T * ca_kv_d * sizeof(float));
                memcpy(dv, st->ca_v_layers[l], (size_t)base_T * ca_kv_d * sizeof(float));
            }
            if (tail_T > 0u && tail_k && tail_v) {
                memcpy(dk + (size_t)base_T * ca_kv_d,
                       tail_k + (size_t)l * tail_T * ca_kv_d,
                       (size_t)tail_T * ca_kv_d * sizeof(float));
                memcpy(dv + (size_t)base_T * ca_kv_d,
                       tail_v + (size_t)l * tail_T * ca_kv_d,
                       (size_t)tail_T * ca_kv_d * sizeof(float));
            }
        }
        free(tail_k);
        free(tail_v);
    } else {
        float *mel_norm = (float *)malloc((size_t)mel_total * c->n_mel_bins * sizeof(float));
        if (!mel_norm) return Q4_AUD_ERR_OOM;
        rc = q4_aud_mel_cohere_stream_copy_norm_slice(st->mel, 0u, mel_total, mel_norm);
        float *enc_tmp = NULL;
        if (rc == Q4_AUD_OK) {
            rc = coh2_run_encoder_ex(st->ctx, mel_norm, mel_total, 0u, &enc_tmp, &T_enc);
        }
        free(mel_norm);
        if (rc != Q4_AUD_OK || T_enc == 0u) {
            free(enc_tmp);
            return rc;
        }
        ca_k_flat = (float *)malloc((size_t)c->dec_layers * T_enc * ca_kv_d * sizeof(float));
        ca_v_flat = (float *)malloc((size_t)c->dec_layers * T_enc * ca_kv_d * sizeof(float));
        if (!ca_k_flat || !ca_v_flat) {
            free(enc_tmp); free(ca_k_flat); free(ca_v_flat);
            return Q4_AUD_ERR_OOM;
        }
        rc = coh2_compute_ca_kv_slice(st->ctx, enc_tmp, T_enc, ca_k_flat, ca_v_flat);
        free(enc_tmp);
        if (rc != Q4_AUD_OK) {
            free(ca_k_flat); free(ca_v_flat);
            return rc;
        }
    }

    char *text = NULL;
    uint32_t n_tokens = 0u;
    rc = coh2_decode_from_ca_kv(st->ctx, ca_k_flat, ca_v_flat, T_enc, NULL,
                                st->pcm_buf, st->pcm_len, 0u, lhint, false, NULL,
                                &text, &n_tokens, NULL, NULL);
    free(ca_k_flat);
    free(ca_v_flat);
    if (rc != Q4_AUD_OK) {
        free(text);
        return rc;
    }
    if (text) {
        snprintf(out_buf, out_cap, "%s", text);
        free(text);
    }
    return Q4_AUD_OK;
}

int q4_asr_cohere2_stream_finish(q4_asr_cohere2_stream_t *st,
                                 q4_asr_result_t *out_res,
                                 q4_asr_stream_stats_t *out_stats_opt) {
    if (!st || !out_res || st->finished) return Q4_AUD_ERR_ARG;
    st->finished = true;
    memset(out_res, 0, sizeof(*out_res));
    const uint64_t t_fin0 = q4_aud_now_ns();
    const coh2_cfg_t *c = &st->ctx->cfg;
    const char *lhint = st->has_lang_hint ? st->lang_hint : NULL;

    /* > max_audio_clip_s (>35s): reuse offline quiet-point auto-chunker seamlessly */
    if (st->exceeded_clip_cap && st->pcm_len > 0u) {
        int rc = q4_asr_cohere2_transcribe_f32(st->ctx, st->pcm_buf, st->pcm_len, lhint, t_fin0, out_res);
        st->stats.finish_latency_ms = (double)(q4_aud_now_ns() - t_fin0) * 1e-6;
        if (out_stats_opt) *out_stats_opt = st->stats;
        return rc;
    }

    uint32_t mel_total = 0u;
    int rc = q4_aud_mel_cohere_stream_finish(st->mel, &mel_total);
    if (rc != Q4_AUD_OK) return rc;
    st->stats.mel_frames_computed = mel_total;

    const double audio_sec = (c->sample_rate > 0u) ? ((double)st->pcm_len / (double)c->sample_rate) : 0.0;

    /* Ultra-short (< 80 ms) & digital silence (-80 dBFS) guards matching offline exactly */
    size_t min_samples = (size_t)(((uint64_t)c->sample_rate * 80ULL) / 1000ULL);
    if (min_samples == 0u) min_samples = 1u;
    const float rms = (st->pcm_len > 0u) ? (float)sqrt(st->sum_sq / (double)st->pcm_len) : 0.0f;
    if (st->pcm_len < min_samples || st->peak_abs < 1e-4f || rms < 1e-4f || mel_total == 0u) {
        char *empty = (char *)calloc(1u, 1u);
        if (!empty) return Q4_AUD_ERR_OOM;
        const double fin_ms = (double)(q4_aud_now_ns() - t_fin0) * 1e-6;
        st->stats.finish_latency_ms = fin_ms;
        out_res->text       = empty;
        out_res->audio_sec  = audio_sec;
        out_res->elapsed_ms = fin_ms;
        out_res->rtf        = (audio_sec > 1e-6) ? ((fin_ms * 1e-3) / audio_sec) : 0.0;
        out_res->n_tokens   = 0u;
        coh2_detect_lang_tag("", lhint, NULL, out_res->language);
        if (out_stats_opt) *out_stats_opt = st->stats;
        return Q4_AUD_OK;
    }

    const uint32_t ca_kv_d = c->dec_ca_kv_heads * c->dec_head_dim;
    float *ca_k_flat = NULL;
    float *ca_v_flat = NULL;
    float *enc_for_ctc = NULL;
    uint32_t T_enc = 0u;

    if (st->mode == Q4_ASR_STREAM_MODE_EXACT) {
        /* 0-ULP bit-exact path: use already-computed incremental Mel -> 1 full encoder pass */
        float *mel_norm = (float *)malloc((size_t)mel_total * c->n_mel_bins * sizeof(float));
        if (!mel_norm) return Q4_AUD_ERR_OOM;
        rc = q4_aud_mel_cohere_stream_copy_norm_slice(st->mel, 0u, mel_total, mel_norm);
        if (rc != Q4_AUD_OK) { free(mel_norm); return rc; }

        rc = coh2_run_encoder_ex(st->ctx, mel_norm, mel_total, 0u, &enc_for_ctc, &T_enc);
        free(mel_norm);
        if (rc != Q4_AUD_OK) return rc;
        st->stats.enc_frames_finish = T_enc;

        ca_k_flat = (float *)malloc((size_t)c->dec_layers * T_enc * ca_kv_d * sizeof(float));
        ca_v_flat = (float *)malloc((size_t)c->dec_layers * T_enc * ca_kv_d * sizeof(float));
        if (!ca_k_flat || !ca_v_flat) {
            free(enc_for_ctc); free(ca_k_flat); free(ca_v_flat);
            return Q4_AUD_ERR_OOM;
        }
        rc = coh2_compute_ca_kv_slice(st->ctx, enc_for_ctc, T_enc, ca_k_flat, ca_v_flat);
        if (!c->has_aux_ctc) { free(enc_for_ctc); enc_for_ctc = NULL; }
        if (rc != Q4_AUD_OK) { free(enc_for_ctc); free(ca_k_flat); free(ca_v_flat); return rc; }
    } else {
        /* CHUNKED mode: encode only the tiny remaining post-VAD tail window! */
        uint32_t tail_added = 0u;
        rc = coh2_stream_encode_window(st, 0u, true, &tail_added);
        if (rc != Q4_AUD_OK) return rc;
        st->stats.enc_frames_finish = tail_added;
        T_enc = st->enc_emitted;
        if (T_enc == 0u) return Q4_AUD_ERR_INTERNAL;

        ca_k_flat = (float *)malloc((size_t)c->dec_layers * T_enc * ca_kv_d * sizeof(float));
        ca_v_flat = (float *)malloc((size_t)c->dec_layers * T_enc * ca_kv_d * sizeof(float));
        if (!ca_k_flat || !ca_v_flat) { free(ca_k_flat); free(ca_v_flat); return Q4_AUD_ERR_OOM; }
        const size_t layer_floats = (size_t)T_enc * ca_kv_d;
        for (uint32_t l = 0u; l < c->dec_layers; l++) {
            memcpy(ca_k_flat + (size_t)l * layer_floats, st->ca_k_layers[l], layer_floats * sizeof(float));
            memcpy(ca_v_flat + (size_t)l * layer_floats, st->ca_v_layers[l], layer_floats * sizeof(float));
        }
        enc_for_ctc = c->has_aux_ctc ? st->enc_out_acc : NULL;
    }

    char *text = NULL;
    uint32_t n_tokens = 0u;
    q4_asr_segment_t *segs = NULL;
    uint32_t n_segs = 0u;
    char prompt_lang[16] = {0};

    rc = coh2_decode_from_ca_kv(st->ctx, ca_k_flat, ca_v_flat, T_enc, enc_for_ctc,
                                st->pcm_buf, st->pcm_len, 0u, lhint, true, prompt_lang,
                                &text, &n_tokens, &segs, &n_segs);
    free(ca_k_flat);
    free(ca_v_flat);
    if (st->mode == Q4_ASR_STREAM_MODE_EXACT) free(enc_for_ctc);
    if (rc != Q4_AUD_OK) return rc;

    const double fin_ms = (double)(q4_aud_now_ns() - t_fin0) * 1e-6;
    st->stats.finish_latency_ms = fin_ms;

    out_res->text       = text;
    out_res->audio_sec  = audio_sec;
    out_res->elapsed_ms = fin_ms;
    out_res->rtf        = (audio_sec > 1e-6) ? ((fin_ms * 1e-3) / audio_sec) : 0.0;
    out_res->n_tokens   = n_tokens;
    out_res->segments   = segs;
    out_res->n_segments = n_segs;
    coh2_detect_lang_tag(text, lhint, prompt_lang, out_res->language);

    if (out_stats_opt) *out_stats_opt = st->stats;
    return Q4_AUD_OK;
}

void q4_asr_cohere2_stream_destroy(q4_asr_cohere2_stream_t *st) {
    if (!st) return;
    if (st->mel) q4_aud_mel_cohere_stream_destroy(st->mel);
    free(st->pcm_buf);
    if (st->ca_k_layers) {
        for (uint32_t l = 0u; l < st->ctx->cfg.dec_layers; l++) free(st->ca_k_layers[l]);
        free(st->ca_k_layers);
    }
    if (st->ca_v_layers) {
        for (uint32_t l = 0u; l < st->ctx->cfg.dec_layers; l++) free(st->ca_v_layers[l]);
        free(st->ca_v_layers);
    }
    free(st->enc_out_acc);
    free(st);
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
