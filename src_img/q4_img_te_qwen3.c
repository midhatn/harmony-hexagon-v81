/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_te_qwen3.c — Stage 1 Qwen3-4B 27-Layer Text Encoder for FLUX.2-klein-4B
 *
 * Implements exact upstream Diffusers Flux2KleinPipeline + Qwen3Model text
 * conditioning over Q8_G64 + O_DIRECT BF16 .q4img packs (#1169/#1182):
 *   - Chat template:
 *       <|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
 *     Right-padded to max_length=512 with pad_token_id=151643 (<|endoftext|>).
 *   - 0-RAM O_DIRECT row lookup into embed_tokens [151936, 2560] (BF16 or Q8_G64).
 *   - 27 layers (0..26, H=2560, MLP=9728, 32Q/8KV, head_dim=128, Q/K RMSNorm
 *     eps=1e-6 direct w, 1D NeoX RoPE theta=1e6, 0 biases) streamed via 2-slab
 *     async O_DIRECT dma40 ping-pong (~99.3 MiB/layer).
 *   - Exact #1182 right-padding causal mask: and_masks(kv <= q, kv < n_valid)
 *     via att.n_q = n_tok, att.n_kv = n_valid, mode = Q4_IMG_ATTN_CAUSAL
 *     (packs Q4_IMG_TE_PACK_VALID_KV(n_valid) into fused q4_img_fastrpc_te_layer
 *     when available, with bit-exact HMX/CPU split fallback otherwise).
 *   - Taps post-layer 8, 17, 26 (hidden_states[9, 18, 27], NO final model.norm!)
 *     -> concat [h9 || h18 || h27] into [n_tok, 7680] FP32.
 */

#define _GNU_SOURCE
#include "q4_img_runtime.h"
#include "q4_hmx_crouton_v2.h"
#include "q4_img_flux2k_v8.h"

#include <ctype.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#define QWEN3_TE_DIM       2560u
#define QWEN3_TE_MLP_DIM   9728u
#define QWEN3_TE_HEADS     32u
#define QWEN3_TE_KV_HEADS  8u
#define QWEN3_TE_HEAD_DIM  128u
#define QWEN3_TE_Q_DIM     4096u
#define QWEN3_TE_KV_DIM    1024u
#define QWEN3_TE_VOCAB     151936u
#define QWEN3_TE_MAX_LAYERS 36u
#define QWEN3_TE_NORM_EPS  1e-6f
#define QWEN3_TE_ROPE_THETA 1000000.0f
#define QWEN3_TE_Q8_GROUPS    (QWEN3_TE_DIM / 64u)
#define QWEN3_TE_Q8_ROW_BYTES (QWEN3_TE_DIM + QWEN3_TE_Q8_GROUPS * (uint32_t)sizeof(uint16_t))

typedef struct qwen3_q8_embed_row {
    int8_t  q[QWEN3_TE_DIM];
    uint8_t s_le[QWEN3_TE_Q8_GROUPS * 2u];
} qwen3_q8_embed_row_t;

Q4_IMG_STATIC_ASSERT((QWEN3_TE_DIM % 64u) == 0u, "QWEN3_TE_DIM must be multiple of 64");
Q4_IMG_STATIC_ASSERT(sizeof(qwen3_q8_embed_row_t) == QWEN3_TE_Q8_ROW_BYTES,
                     "Q8_G64 embed_tokens row must be 2640 B packed");

/* =========================================================================
 * 2. Zero-Dependency HuggingFace Byte-Level BPE Tokenizer (tokenizer.json)
 * ========================================================================= */

static uint64_t fnv1a_bytes(const char *s, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0u; i < n; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

/* Compact bump-arena open-addressing hash map (1 malloc + 1 free instead of 313,526!) */
typedef struct str_u32_entry {
    uint32_t key_off; /* offset into arena (UINT32_MAX = empty slot) */
    uint32_t len;
    uint32_t val;
} str_u32_entry_t;

typedef struct str_u32_map {
    str_u32_entry_t *slots;
    size_t           cap; /* power of 2 */
    char            *arena;
    size_t           arena_used;
    size_t           arena_cap;
} str_u32_map_t;

static bool map_init(str_u32_map_t *m, size_t cap_pow2) {
    memset(m, 0, sizeof(*m));
    m->slots = (str_u32_entry_t *)malloc(cap_pow2 * sizeof(str_u32_entry_t));
    m->arena_cap = 8u * 1024u * 1024u;
    m->arena = (char *)malloc(m->arena_cap);
    if (!m->slots || !m->arena) {
        free(m->slots); free(m->arena);
        memset(m, 0, sizeof(*m));
        return false;
    }
    for (size_t i = 0u; i < cap_pow2; i++) m->slots[i].key_off = UINT32_MAX;
    m->cap = cap_pow2;
    return true;
}

static void map_free(str_u32_map_t *m) {
    if (!m) return;
    free(m->slots);
    free(m->arena);
    memset(m, 0, sizeof(*m));
}

static bool map_put(str_u32_map_t *m, const char *k, size_t len, uint32_t val) {
    if (!m->slots || m->cap == 0u) return false;
    const size_t mask = m->cap - 1u;
    size_t idx = (size_t)fnv1a_bytes(k, len) & mask;
    for (size_t probe = 0u; probe < m->cap; probe++) {
        str_u32_entry_t *e = &m->slots[idx];
        if (e->key_off == UINT32_MAX) {
            if (m->arena_used + len > m->arena_cap) {
                size_t nc = m->arena_cap * 2u;
                while (nc < m->arena_used + len) nc *= 2u;
                char *na = (char *)realloc(m->arena, nc);
                if (!na) return false;
                m->arena = na;
                m->arena_cap = nc;
            }
            const uint32_t off = (uint32_t)m->arena_used;
            memcpy(m->arena + off, k, len);
            m->arena_used += len;
            e->key_off = off;
            e->len     = (uint32_t)len;
            e->val     = val;
            return true;
        }
        if (e->len == len && memcmp(m->arena + e->key_off, k, len) == 0) {
            e->val = val;
            return true;
        }
        idx = (idx + 1u) & mask;
    }
    return false;
}

static bool map_get(const str_u32_map_t *m, const char *k, size_t len, uint32_t *out_val) {
    if (!m || !m->slots || m->cap == 0u) return false;
    const size_t mask = m->cap - 1u;
    size_t idx = (size_t)fnv1a_bytes(k, len) & mask;
    for (size_t probe = 0u; probe < m->cap; probe++) {
        const str_u32_entry_t *e = &m->slots[idx];
        if (e->key_off == UINT32_MAX) return false;
        if (e->len == len && memcmp(m->arena + e->key_off, k, len) == 0) {
            if (out_val) *out_val = e->val;
            return true;
        }
        idx = (idx + 1u) & mask;
    }
    return false;
}

static void encode_utf8_cp(uint32_t cp, char *dst, size_t *io_len) {
    if (cp < 0x80u) {
        dst[(*io_len)++] = (char)cp;
    } else if (cp < 0x800u) {
        dst[(*io_len)++] = (char)(0xC0u | (cp >> 6));
        dst[(*io_len)++] = (char)(0x80u | (cp & 0x3Fu));
    } else if (cp < 0x10000u) {
        dst[(*io_len)++] = (char)(0xE0u | (cp >> 12));
        dst[(*io_len)++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        dst[(*io_len)++] = (char)(0x80u | (cp & 0x3Fu));
    } else if (cp <= 0x10FFFFu) {
        dst[(*io_len)++] = (char)(0xF0u | (cp >> 18));
        dst[(*io_len)++] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        dst[(*io_len)++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        dst[(*io_len)++] = (char)(0x80u | (cp & 0x3Fu));
    }
}

static int hex_dig(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

/* Minimal JSON string parser reading into caller buffer */
static bool jtok_parse_str(const char **pp, const char *end, char *out, size_t cap, size_t *out_len) {
    const char *p = *pp;
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    if (p >= end || *p != '"') return false;
    p++;
    size_t n = 0u;
    while (p < end) {
        char c = *p++;
        if (c == '"') {
            if (n < cap) out[n] = '\0';
            *pp = p;
            *out_len = n;
            return true;
        }
        if (c == '\\' && p < end) {
            char e = *p++;
            if (e == 'u' && end - p >= 4) {
                uint32_t cp = 0u;
                for (int i = 0; i < 4; i++) {
                    int h = hex_dig(p[i]);
                    if (h < 0) return false;
                    cp = (cp << 4) | (uint32_t)h;
                }
                p += 4;
                if (cp >= 0xD800u && cp <= 0xDBFFu && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                    uint32_t lo = 0u;
                    bool ok = true;
                    for (int i = 0; i < 4; i++) {
                        int h = hex_dig(p[2 + i]);
                        if (h < 0) { ok = false; break; }
                        lo = (lo << 4) | (uint32_t)h;
                    }
                    if (ok && lo >= 0xDC00u && lo <= 0xDFFFu) {
                        p += 6;
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                    }
                }
                if (n + 4u < cap) encode_utf8_cp(cp, out, &n);
            } else {
                char dec = e;
                if (e == 'n') dec = '\n';
                else if (e == 'r') dec = '\r';
                else if (e == 't') dec = '\t';
                else if (e == 'b') dec = '\b';
                else if (e == 'f') dec = '\f';
                if (n + 1u < cap) out[n++] = dec;
            }
        } else {
            if (n + 1u < cap) out[n++] = c;
        }
    }
    return false;
}

static void gpt2_byte_to_utf8(uint8_t b, char out[4], size_t *out_len) {
    /* Standard GPT-2 ByteLevel BPE table */
    static uint32_t cp_tab[256];
    static bool ready = false;
    if (!ready) {
        bool direct[256];
        memset(direct, 0, sizeof(direct));
        for (int c = 33;  c <= 126; c++) direct[c] = true;
        for (int c = 161; c <= 172; c++) direct[c] = true;
        for (int c = 174; c <= 255; c++) direct[c] = true;
        uint32_t extra = 0u;
        for (int c = 0; c < 256; c++) {
            cp_tab[c] = direct[c] ? (uint32_t)c : (256u + extra++);
        }
        ready = true;
    }
    *out_len = 0u;
    encode_utf8_cp(cp_tab[b], out, out_len);
}

typedef struct added_tok {
    char     content[64];
    size_t   len;
    int32_t  id;
} added_tok_t;

typedef struct img_bpe_cache {
    pthread_mutex_t mu;
    bool            loaded;
    char            path[512];
    int64_t         file_size;
    int64_t         file_mtime;
    str_u32_map_t   vocab;
    str_u32_map_t   merges;
    added_tok_t    *added;
    uint32_t        n_added;
    uint8_t         added_first_byte[256];
} img_bpe_cache_t;

static img_bpe_cache_t g_bpe_cache = { .mu = PTHREAD_MUTEX_INITIALIZER };

static int img_bpe_ensure_loaded(const char *path) {
    struct stat st;
    if (stat(path, &st) != 0) return Q4_IMG_ERR_IO;
    if (g_bpe_cache.loaded &&
        strcmp(g_bpe_cache.path, path) == 0 &&
        g_bpe_cache.file_size == (int64_t)st.st_size &&
        g_bpe_cache.file_mtime == (int64_t)st.st_mtime) {
        return Q4_IMG_OK;
    }

    FILE *fp = fopen(path, "rb");
    if (!fp) return Q4_IMG_ERR_IO;
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (fsz <= 0L || fsz > 64L * 1024L * 1024L) { fclose(fp); return Q4_IMG_ERR_FORMAT; }
    char *jbuf = (char *)malloc((size_t)fsz + 1u);
    if (!jbuf) { fclose(fp); return Q4_IMG_ERR_OOM; }
    if (fread(jbuf, 1u, (size_t)fsz, fp) != (size_t)fsz) { free(jbuf); fclose(fp); return Q4_IMG_ERR_IO; }
    fclose(fp);
    jbuf[fsz] = '\0';
    const char *jend = jbuf + (size_t)fsz;

    str_u32_map_t vocab = {0}, merges = {0};
    if (!map_init(&vocab, 524288u) || !map_init(&merges, 524288u)) {
        map_free(&vocab); map_free(&merges); free(jbuf);
        return Q4_IMG_ERR_OOM;
    }

    /* Parse top-level "added_tokens": [ {"id": N, "content": "..."}, ... ] */
    added_tok_t *added = (added_tok_t *)calloc(512u, sizeof(added_tok_t));
    uint32_t n_added = 0u;
    const char *at = strstr(jbuf, "\"added_tokens\"");
    if (added && at) {
        const char *p = strchr(at + 14, '[');
        if (p) {
            p++;
            while (p < jend && n_added < 512u) {
                while (p < jend && *p != '{' && *p != ']') p++;
                if (p >= jend || *p == ']') break;
                const char *obj_end = strchr(p, '}');
                if (!obj_end) break;
                int32_t tid = -1;
                char cbuf[64];
                size_t clen = 0u;
                const char *idp = strstr(p, "\"id\"");
                if (idp && idp < obj_end) {
                    const char *cp = strchr(idp + 4, ':');
                    if (cp && cp < obj_end) tid = (int32_t)strtol(cp + 1, NULL, 10);
                }
                const char *ctp = strstr(p, "\"content\"");
                if (ctp && ctp < obj_end) {
                    const char *cp = strchr(ctp + 9, ':');
                    if (cp && cp < obj_end) {
                        cp++;
                        while (cp < obj_end && (*cp == ' ' || *cp == '\t' || *cp == '\r' || *cp == '\n')) cp++;
                        (void)jtok_parse_str(&cp, obj_end, cbuf, sizeof(cbuf), &clen);
                    }
                }
                if (tid >= 0 && clen > 0u && clen < sizeof(added[0].content)) {
                    memcpy(added[n_added].content, cbuf, clen + 1u);
                    added[n_added].len = clen;
                    added[n_added].id  = tid;
                    n_added++;
                }
                p = obj_end + 1;
            }
        }
    }

    /* Locate "vocab": { ... } inside "model" */
    const char *mv = strstr(jbuf, "\"vocab\"");
    if (mv) {
        const char *p = strchr(mv + 7, '{');
        if (p) {
            p++;
            char kbuf[512];
            while (p < jend) {
                while (p < jend && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',')) p++;
                if (p >= jend || *p == '}') break;
                size_t klen = 0u;
                if (!jtok_parse_str(&p, jend, kbuf, sizeof(kbuf), &klen)) break;
                while (p < jend && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ':')) p++;
                char *ep = NULL;
                unsigned long id = strtoul(p, &ep, 10);
                if (!ep || ep == p) break;
                p = ep;
                (void)map_put(&vocab, kbuf, klen, (uint32_t)id);
            }
        }
    }

    /* Locate "merges": [ ... ] supporting BOTH ["a", "b"] pairs and "a b" strings */
    const char *mm = strstr(mv ? mv : jbuf, "\"merges\"");
    if (mm) {
        const char *p = strchr(mm + 8, '[');
        if (p) {
            p++;
            uint32_t rank = 0u;
            char a_buf[256], b_buf[256], pair_buf[520];
            while (p < jend) {
                while (p < jend && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',')) p++;
                if (p >= jend || *p == ']') break;
                if (*p == '[') {
                    p++;
                    size_t al = 0u, bl = 0u;
                    if (!jtok_parse_str(&p, jend, a_buf, sizeof(a_buf), &al)) break;
                    while (p < jend && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',')) p++;
                    if (!jtok_parse_str(&p, jend, b_buf, sizeof(b_buf), &bl)) break;
                    while (p < jend && *p != ']') p++;
                    if (p < jend) p++;
                    if (al + bl + 1u < sizeof(pair_buf)) {
                        memcpy(pair_buf, a_buf, al);
                        pair_buf[al] = '\x01';
                        memcpy(pair_buf + al + 1u, b_buf, bl);
                        (void)map_put(&merges, pair_buf, al + bl + 1u, rank++);
                    }
                } else if (*p == '"') {
                    size_t sl = 0u;
                    if (!jtok_parse_str(&p, jend, pair_buf, sizeof(pair_buf), &sl)) break;
                    char *sp = (char *)memchr(pair_buf, ' ', sl);
                    if (sp) {
                        *sp = '\x01';
                        (void)map_put(&merges, pair_buf, sl, rank++);
                    }
                } else {
                    break;
                }
            }
        }
    }
    free(jbuf);

    if (g_bpe_cache.loaded) {
        free(g_bpe_cache.added);
        map_free(&g_bpe_cache.vocab);
        map_free(&g_bpe_cache.merges);
    }
    snprintf(g_bpe_cache.path, sizeof(g_bpe_cache.path), "%s", path);
    g_bpe_cache.file_size  = (int64_t)st.st_size;
    g_bpe_cache.file_mtime = (int64_t)st.st_mtime;
    g_bpe_cache.vocab      = vocab;
    g_bpe_cache.merges     = merges;
    g_bpe_cache.added      = added;
    g_bpe_cache.n_added    = n_added;
    memset(g_bpe_cache.added_first_byte, 0, sizeof(g_bpe_cache.added_first_byte));
    for (uint32_t a = 0u; a < n_added; a++) {
        if (added[a].len > 0u) {
            g_bpe_cache.added_first_byte[(uint8_t)added[a].content[0]] = 1u;
        }
    }
    g_bpe_cache.loaded     = true;
    return Q4_IMG_OK;
}

typedef enum bpe_cp_class_e {
    BPE_CP_PUNCT  = 0,
    BPE_CP_LETTER = 1,
    BPE_CP_DIGIT  = 2,
    BPE_CP_WS     = 3,
    BPE_CP_NL     = 4
} bpe_cp_class_t;

static size_t bpe_utf8_decode(const char *s, size_t pos, size_t plen, uint32_t *out_cp) {
    const uint8_t b0 = (uint8_t)s[pos];
    if (b0 < 0x80u) {
        *out_cp = (uint32_t)b0;
        return 1u;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 2u <= plen) {
        const uint8_t b1 = (uint8_t)s[pos + 1u];
        if ((b1 & 0xC0u) == 0x80u) {
            *out_cp = (((uint32_t)(b0 & 0x1Fu)) << 6) | (uint32_t)(b1 & 0x3Fu);
            return 2u;
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 3u <= plen) {
        const uint8_t b1 = (uint8_t)s[pos + 1u];
        const uint8_t b2 = (uint8_t)s[pos + 2u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            *out_cp = (((uint32_t)(b0 & 0x0Fu)) << 12) |
                      (((uint32_t)(b1 & 0x3Fu)) << 6) |
                      (uint32_t)(b2 & 0x3Fu);
            return 3u;
        }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 4u <= plen) {
        const uint8_t b1 = (uint8_t)s[pos + 1u];
        const uint8_t b2 = (uint8_t)s[pos + 2u];
        const uint8_t b3 = (uint8_t)s[pos + 3u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            *out_cp = (((uint32_t)(b0 & 0x07u)) << 18) |
                      (((uint32_t)(b1 & 0x3Fu)) << 12) |
                      (((uint32_t)(b2 & 0x3Fu)) << 6) |
                      (uint32_t)(b3 & 0x3Fu);
            return 4u;
        }
    }
    *out_cp = (uint32_t)b0;
    return 1u;
}

/* Exact Unicode space/number/mark/letter classification matching src/tokenizer.c (#102) */
static bool bpe_uc_is_space(uint32_t cp) {
    if (cp < 0x80u) return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f';
    if (cp == 0x0085u || cp == 0x00A0u || cp == 0x1680u || cp == 0x2028u || cp == 0x2029u ||
        cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u) return true;
    return (cp >= 0x2000u && cp <= 0x200Au);
}

static bool bpe_uc_is_number(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    if (cp < 0x80u) return false;
    return (cp == 0x00B2u || cp == 0x00B3u || cp == 0x00B9u ||
            (cp >= 0x00BCu && cp <= 0x00BEu) ||
            (cp >= 0x0660u && cp <= 0x0669u) || /* Arabic-Indic */
            (cp >= 0x06F0u && cp <= 0x06F9u) || /* Extended Arabic-Indic */
            (cp >= 0x0966u && cp <= 0x096Fu) || /* Devanagari */
            (cp >= 0x09E6u && cp <= 0x09EFu) || /* Bengali */
            (cp >= 0x0E50u && cp <= 0x0E59u) || /* Thai */
            (cp >= 0x2070u && cp <= 0x2079u) || /* Superscripts */
            (cp >= 0x2080u && cp <= 0x2089u) || /* Subscripts */
            (cp >= 0x2150u && cp <= 0x2188u) || /* Number Forms */
            (cp >= 0x2460u && cp <= 0x249Bu) || /* Enclosed */
            (cp >= 0xFF10u && cp <= 0xFF19u));  /* Fullwidth digits */
}

static bool bpe_uc_is_mark(uint32_t cp) {
    if (cp < 0x0300u) return false;
    return ((cp >= 0x0300u && cp <= 0x036Fu) || /* Combining Diacritical */
            (cp >= 0x0483u && cp <= 0x0489u) ||
            (cp >= 0x0591u && cp <= 0x05BDu) ||
            (cp >= 0x0610u && cp <= 0x061Au) ||
            (cp >= 0x064Bu && cp <= 0x065Fu) || /* Arabic Tashkeel */
            cp == 0x0670u ||                    /* Arabic Superscript Alef */
            (cp >= 0x0900u && cp <= 0x0903u) ||
            (cp >= 0x093Au && cp <= 0x094Fu) ||
            (cp >= 0x0951u && cp <= 0x0957u) ||
            (cp >= 0x0E31u && cp <= 0x0E3Au) ||
            (cp >= 0x0E47u && cp <= 0x0E4Eu) ||
            (cp >= 0x1AB0u && cp <= 0x1AFFu) ||
            (cp >= 0x1DC0u && cp <= 0x1DFFu) ||
            (cp >= 0x20D0u && cp <= 0x20FFu) ||
            (cp >= 0xFE00u && cp <= 0xFE0Fu) || /* Variation Selectors */
            (cp >= 0xFE20u && cp <= 0xFE2Fu) ||
            (cp >= 0xE0100u && cp <= 0xE01EFu));
}

static bool bpe_uc_is_letter(uint32_t cp) {
    if (cp < 0x80u) return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
    if (cp == 0x00AAu || cp == 0x00B5u || cp == 0x00BAu) return true;
    if (cp >= 0x00C0u && cp <= 0x00FFu) return (cp != 0x00D7u && cp != 0x00F7u);
    if (cp >= 0x0100u && cp <= 0x02C1u) return true;  /* Latin Ext A/B, IPA */
    if (cp >= 0x02C6u && cp <= 0x02D1u) return true;
    if (cp >= 0x02E0u && cp <= 0x02E4u) return true;
    if (cp >= 0x0370u && cp <= 0x052Fu) {             /* Greek, Coptic, Cyrillic */
        if (cp == 0x0374u || cp == 0x0375u || cp == 0x037Eu || cp == 0x0384u ||
            cp == 0x0385u || cp == 0x0387u || (cp >= 0x0482u && cp <= 0x0489u)) return false;
        return true;
    }
    if (cp >= 0x0531u && cp <= 0x0587u) return true;  /* Armenian */
    if (cp >= 0x05D0u && cp <= 0x05F2u) return true;  /* Hebrew */
    if (cp >= 0x0620u && cp <= 0x064Au) return true;  /* Arabic */
    if (cp >= 0x066Eu && cp <= 0x06D5u && cp != 0x0670u) return true;
    if (cp >= 0x0710u && cp <= 0x072Fu) return true;  /* Syriac */
    if (cp >= 0x0904u && cp <= 0x0939u) return true;  /* Devanagari */
    if (cp >= 0x0958u && cp <= 0x0961u) return true;
    if (cp >= 0x0985u && cp <= 0x09B9u) return true;  /* Bengali */
    if (cp >= 0x0E01u && cp <= 0x0E30u) return true;  /* Thai */
    if (cp >= 0x0E40u && cp <= 0x0E46u) return true;
    if (cp >= 0x10A0u && cp <= 0x10FFu) return true;  /* Georgian */
    if (cp >= 0x1100u && cp <= 0x11FFu) return true;  /* Hangul Jamo */
    if (cp >= 0x1E00u && cp <= 0x1EFFu) return true;  /* Latin Ext Additional */
    if (cp >= 0x1F00u && cp <= 0x1FFFu) return true;  /* Greek Extended */
    if (cp == 0x2102u || cp == 0x2107u || (cp >= 0x210Au && cp <= 0x2113u) ||
        cp == 0x2115u || (cp >= 0x2119u && cp <= 0x211Du) || cp == 0x2124u ||
        cp == 0x2126u || cp == 0x2128u || (cp >= 0x212Au && cp <= 0x212Du) ||
        (cp >= 0x212Fu && cp <= 0x2139u)) return true;
    if (cp == 0x3005u || cp == 0x3006u || (cp >= 0x3031u && cp <= 0x3035u) ||
        cp == 0x303Bu || cp == 0x303Cu) return true;
    if (cp >= 0x3041u && cp <= 0x3096u) return true;  /* Hiragana */
    if (cp >= 0x309Du && cp <= 0x309Fu) return true;
    if (cp >= 0x30A1u && cp <= 0x30FAu) return true;  /* Katakana */
    if (cp >= 0x30FCu && cp <= 0x30FFu) return true;
    if (cp >= 0x3105u && cp <= 0x312Fu) return true;  /* Bopomofo */
    if (cp >= 0x3131u && cp <= 0x318Eu) return true;  /* Hangul Compat */
    if (cp >= 0x3400u && cp <= 0x4DBFu) return true;  /* CJK Ext A */
    if (cp >= 0x4E00u && cp <= 0x9FFFu) return true;  /* CJK Unified */
    if (cp >= 0xAC00u && cp <= 0xD7A3u) return true;  /* Hangul Syllables */
    if (cp >= 0xF900u && cp <= 0xFAFFu) return true;  /* CJK Compat */
    if (cp >= 0xFF21u && cp <= 0xFF3Au) return true;  /* Fullwidth A-Z */
    if (cp >= 0xFF41u && cp <= 0xFF5Au) return true;  /* Fullwidth a-z */
    if (cp >= 0xFF66u && cp <= 0xFFDCu) return true;  /* Halfwidth Katakana/Hangul */
    if (cp >= 0x20000u && cp <= 0x323AFu) return true; /* CJK Ext B..H */
    return false;
}

static bpe_cp_class_t bpe_classify_cp(uint32_t cp) {
    if (cp == '\r' || cp == '\n') return BPE_CP_NL;
    if (bpe_uc_is_space(cp))      return BPE_CP_WS;
    if (bpe_uc_is_number(cp))     return BPE_CP_DIGIT;
    if (bpe_uc_is_mark(cp))       return BPE_CP_PUNCT;
    if (bpe_uc_is_letter(cp))     return BPE_CP_LETTER;
    return BPE_CP_PUNCT;
}

static bool bpe_match_added_at(const char *prompt, size_t pos, size_t plen,
                               const added_tok_t *added, uint32_t n_added,
                               const uint8_t first_byte[256],
                               int32_t *out_id, size_t *out_len) {
    if (!added || n_added == 0u || pos >= plen) return false;
    if (!first_byte[(uint8_t)prompt[pos]]) return false;
    int32_t best_id = -1;
    size_t  best_len = 0u;
    for (uint32_t a = 0u; a < n_added; a++) {
        const size_t al = added[a].len;
        if (al > best_len && pos + al <= plen &&
            memcmp(prompt + pos, added[a].content, al) == 0) {
            best_len = al;
            best_id  = added[a].id;
        }
    }
    if (best_len > 0u) {
        if (out_id)  *out_id  = best_id;
        if (out_len) *out_len = best_len;
        return true;
    }
    return false;
}

/* Exact Bailing / Qwen2 / GPT-4 pre-tokenizer regex:
 *   '(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+
 * (with \s*[\r\n]+ when qwen_ws_nl_regex=true so Qwen3 \n\n -> 271 is preserved!) */
static size_t bpe_next_segment_end(const char *prompt, size_t pos, size_t plen,
                                   bool qwen_ws_nl_regex,
                                   const added_tok_t *added, uint32_t n_added,
                                   const uint8_t first_byte[256]) {
    const size_t seg_limit = (pos + 480u < plen) ? (pos + 480u) : plen;

    /* 1. '(?i:[sdmt]|ll|ve|re) */
    if (prompt[pos] == '\'' && pos + 1u < plen) {
        char c1 = (char)tolower((unsigned char)prompt[pos + 1u]);
        char c2 = (pos + 2u < plen) ? (char)tolower((unsigned char)prompt[pos + 2u]) : '\0';
        if ((c1 == 'l' && c2 == 'l') || (c1 == 'v' && c2 == 'e') || (c1 == 'r' && c2 == 'e')) {
            return pos + 3u;
        }
        if (c1 == 's' || c1 == 'd' || c1 == 'm' || c1 == 't') {
            return pos + 2u;
        }
    }

    uint32_t cp0 = 0u;
    const size_t len0 = bpe_utf8_decode(prompt, pos, plen, &cp0);
    const bpe_cp_class_t cls0 = bpe_classify_cp(cp0);

    /* 2. [^\r\n\p{L}\p{N}]?+\p{L}+ */
    if (cls0 == BPE_CP_LETTER) {
        size_t p = pos + len0;
        while (p < seg_limit && !bpe_match_added_at(prompt, p, plen, added, n_added, first_byte, NULL, NULL)) {
            uint32_t cp = 0u;
            size_t cl = bpe_utf8_decode(prompt, p, plen, &cp);
            if (bpe_classify_cp(cp) != BPE_CP_LETTER) break;
            p += cl;
        }
        return p;
    }
    if (cls0 != BPE_CP_NL && cls0 != BPE_CP_DIGIT && pos + len0 < plen &&
        !bpe_match_added_at(prompt, pos + len0, plen, added, n_added, first_byte, NULL, NULL)) {
        uint32_t cp1 = 0u;
        size_t len1 = bpe_utf8_decode(prompt, pos + len0, plen, &cp1);
        if (bpe_classify_cp(cp1) == BPE_CP_LETTER) {
            size_t p = pos + len0 + len1;
            while (p < seg_limit && !bpe_match_added_at(prompt, p, plen, added, n_added, first_byte, NULL, NULL)) {
                uint32_t cp = 0u;
                size_t cl = bpe_utf8_decode(prompt, p, plen, &cp);
                if (bpe_classify_cp(cp) != BPE_CP_LETTER) break;
                p += cl;
            }
            return p;
        }
    }

    /* 3. \p{N} (single ASCII digit) */
    if (cls0 == BPE_CP_DIGIT) {
        return pos + len0;
    }

    /* 4.  ?[^\s\p{L}\p{N}]++[\r\n]* (punctuation/symbol run — crucial for Figma JSON!) */
    {
        size_t p_start = pos;
        bool is_punct_run = (cls0 == BPE_CP_PUNCT);
        if (!is_punct_run && prompt[pos] == ' ' && pos + 1u < plen &&
            !bpe_match_added_at(prompt, pos + 1u, plen, added, n_added, first_byte, NULL, NULL)) {
            uint32_t cp1 = 0u;
            (void)bpe_utf8_decode(prompt, pos + 1u, plen, &cp1);
            if (bpe_classify_cp(cp1) == BPE_CP_PUNCT) {
                is_punct_run = true;
                p_start = pos + 1u;
            }
        }
        if (is_punct_run) {
            uint32_t cpx = 0u;
            size_t p = p_start + bpe_utf8_decode(prompt, p_start, plen, &cpx);
            while (p < seg_limit && !bpe_match_added_at(prompt, p, plen, added, n_added, first_byte, NULL, NULL)) {
                uint32_t cp = 0u;
                size_t cl = bpe_utf8_decode(prompt, p, plen, &cp);
                if (bpe_classify_cp(cp) != BPE_CP_PUNCT) break;
                p += cl;
            }
            while (p < seg_limit && (prompt[p] == '\r' || prompt[p] == '\n') &&
                   !bpe_match_added_at(prompt, p, plen, added, n_added, first_byte, NULL, NULL)) {
                p++;
            }
            return p;
        }
    }

    /* 5. \s*[\r\n] (or \s*[\r\n]+ for Qwen2/Qwen3) */
    if (cls0 == BPE_CP_NL) {
        size_t p = pos + len0;
        if (qwen_ws_nl_regex) {
            while (p < seg_limit && (prompt[p] == '\r' || prompt[p] == '\n')) p++;
        }
        return p;
    }
    if (cls0 == BPE_CP_WS) {
        size_t p = pos + len0;
        while (p < seg_limit && !bpe_match_added_at(prompt, p, plen, added, n_added, first_byte, NULL, NULL)) {
            uint32_t cp = 0u;
            size_t cl = bpe_utf8_decode(prompt, p, plen, &cp);
            if (bpe_classify_cp(cp) != BPE_CP_WS) break;
            p += cl;
        }
        if (p < plen && (prompt[p] == '\r' || prompt[p] == '\n') &&
            !bpe_match_added_at(prompt, p, plen, added, n_added, first_byte, NULL, NULL)) {
            p++;
            if (qwen_ws_nl_regex) {
                while (p < seg_limit && (prompt[p] == '\r' || prompt[p] == '\n')) p++;
            }
            return p;
        }
        /* 6. \s+(?!\S) | \s+ : if >1 space before a non-ws char, keep last space for next token */
        if (p - pos > len0 && p < plen &&
            !bpe_match_added_at(prompt, p, plen, added, n_added, first_byte, NULL, NULL)) {
            /* Backtrack 1 ASCII space if the last ws char was a single-byte space */
            if (prompt[p - 1u] == ' ') p--;
        }
        return p;
    }

    return pos + len0;
}

static int bpe_encode_impl(const char *tokenizer_json_path,
                           const char *prompt,
                           bool qwen_ws_nl_regex,
                           bool allow_special,
                           bool emit_eos_if_empty,
                           int32_t *out_ids,
                           uint32_t max_ids,
                           uint32_t *out_count) {
    if (out_count) *out_count = 0u;
    if (!prompt || !out_count || (!out_ids && max_ids > 0u)) return Q4_IMG_ERR_ARG;
    if (max_ids == 0u && emit_eos_if_empty) return Q4_IMG_ERR_ARG;

    /* Fail closed when tokenizer.json path is missing (#100): never feed raw UTF-8 bytes */
    if (!tokenizer_json_path || !tokenizer_json_path[0]) {
        return Q4_IMG_ERR_ARG;
    }

    pthread_mutex_lock(&g_bpe_cache.mu);
    int lrc = img_bpe_ensure_loaded(tokenizer_json_path);
    if (lrc != Q4_IMG_OK) {
        pthread_mutex_unlock(&g_bpe_cache.mu);
        return lrc;
    }
    const str_u32_map_t *vocab_p    = &g_bpe_cache.vocab;
    const str_u32_map_t *merges_p   = &g_bpe_cache.merges;
    const added_tok_t   *added      = allow_special ? g_bpe_cache.added : NULL;
    const uint32_t       n_added    = allow_special ? g_bpe_cache.n_added : 0u;
    const uint8_t       *first_byte = g_bpe_cache.added_first_byte;

    /* Byte-level pre-split + optional special-token match + greedy lowest-rank BPE merge */
    const size_t plen = strlen(prompt);
    uint32_t out_n = 0u;
    size_t pos = 0u;
    while (pos < plen && out_n < max_ids) {
        /* 0. Check all added special tokens when allow_special is enabled */
        int32_t matched_special_id  = -1;
        size_t  matched_special_len = 0u;
        if (allow_special &&
            bpe_match_added_at(prompt, pos, plen, added, n_added, first_byte,
                               &matched_special_id, &matched_special_len)) {
            out_ids[out_n++] = matched_special_id;
            pos += matched_special_len;
            continue;
        }

        /* 1. Exact Bailing / Qwen2 / GPT-4 pre-split regex (groups punctuation runs!) */
        const size_t seg_start = pos;
        pos = bpe_next_segment_end(prompt, pos, plen, qwen_ws_nl_regex,
                                   added, n_added, first_byte);
        if (pos <= seg_start) pos = seg_start + 1u;

        const size_t seg_len = pos - seg_start;
        /* Convert bytes -> initial GPT-2 ByteLevel symbols */
        char *syms[512];
        size_t slens[512];
        size_t n_sym = 0u;
        for (size_t i = 0u; i < seg_len && n_sym < 512u; i++) {
            char u[4];
            size_t ul = 0u;
            gpt2_byte_to_utf8((uint8_t)prompt[seg_start + i], u, &ul);
            syms[n_sym] = (char *)malloc(ul + 1u);
            if (!syms[n_sym]) break;
            memcpy(syms[n_sym], u, ul);
            syms[n_sym][ul] = '\0';
            slens[n_sym] = ul;
            n_sym++;
        }

        /* Iteratively merge lowest-rank adjacent pair */
        char pair_buf[520];
        while (n_sym >= 2u) {
            uint32_t best_rank = UINT32_MAX;
            size_t   best_i    = SIZE_MAX;
            for (size_t i = 0u; i + 1u < n_sym; i++) {
                if (slens[i] + slens[i + 1u] + 1u >= sizeof(pair_buf)) continue;
                memcpy(pair_buf, syms[i], slens[i]);
                pair_buf[slens[i]] = '\x01';
                memcpy(pair_buf + slens[i] + 1u, syms[i + 1u], slens[i + 1u]);
                uint32_t r = 0u;
                if (map_get(merges_p, pair_buf, slens[i] + slens[i + 1u] + 1u, &r) && r < best_rank) {
                    best_rank = r;
                    best_i    = i;
                }
            }
            if (best_i == SIZE_MAX) break;
            size_t nl = slens[best_i] + slens[best_i + 1u];
            char *merged = (char *)malloc(nl + 1u);
            if (!merged) break;
            memcpy(merged, syms[best_i], slens[best_i]);
            memcpy(merged + slens[best_i], syms[best_i + 1u], slens[best_i + 1u]);
            merged[nl] = '\0';
            free(syms[best_i]);
            free(syms[best_i + 1u]);
            syms[best_i]  = merged;
            slens[best_i] = nl;
            for (size_t j = best_i + 1u; j + 1u < n_sym; j++) {
                syms[j]  = syms[j + 1u];
                slens[j] = slens[j + 1u];
            }
            n_sym--;
        }

        for (size_t i = 0u; i < n_sym; i++) {
            if (out_n < max_ids) {
                uint32_t tid = 0u;
                if (map_get(vocab_p, syms[i], slens[i], &tid)) {
                    out_ids[out_n++] = (int32_t)tid;
                }
            }
            free(syms[i]);
        }
    }

    pthread_mutex_unlock(&g_bpe_cache.mu);
    if (out_n == 0u && emit_eos_if_empty && max_ids > 0u) {
        out_ids[out_n++] = qwen_ws_nl_regex ? Q4_IMG_QWEN3_EOS_TOKEN_ID : 156895;
    }
    *out_count = out_n;
    return Q4_IMG_OK;
}

int q4_img_bpe_encode_segment(const char *tokenizer_json_path,
                              const char *text,
                              bool qwen_ws_nl_regex,
                              bool allow_special,
                              int32_t *out_ids,
                              uint32_t max_ids,
                              uint32_t *out_count) {
    return bpe_encode_impl(tokenizer_json_path, text, qwen_ws_nl_regex,
                           allow_special, false, out_ids, max_ids, out_count);
}

int q4_img_bpe_encode_ex(const char *tokenizer_json_path,
                         const char *prompt,
                         bool qwen_ws_nl_regex,
                         int32_t *out_ids,
                         uint32_t max_ids,
                         uint32_t *out_count) {
    return bpe_encode_impl(tokenizer_json_path, prompt, qwen_ws_nl_regex,
                           true, true, out_ids, max_ids, out_count);
}

/* =========================================================================
 * 1. Exact Qwen3 Chat Template Formatter & Right-Padded BPE Tokenizer
 * ========================================================================= */

int q4_img_qwen3_format_prompt(const char *prompt, char *out_buf, size_t out_cap) {
    if (!out_buf || out_cap == 0u) return Q4_IMG_ERR_ARG;
    const char *p = prompt ? prompt : "";
    int nw = snprintf(out_buf, out_cap,
                      "<|im_start|>user\n%s<|im_end|>\n"
                      "<|im_start|>assistant\n<think>\n\n</think>\n\n",
                      p);
    if (nw < 0 || (size_t)nw >= out_cap) return Q4_IMG_ERR_ARG;
    return Q4_IMG_OK;
}

int q4_img_qwen3_bpe_encode_padded(const char *tokenizer_json_path,
                                   const char *prompt,
                                   int32_t out_ids[Q4_IMG_QWEN3_MAX_SEQ_LEN],
                                   uint32_t *out_n_valid) {
    if (out_n_valid) *out_n_valid = 0u;
    if (!out_ids || !out_n_valid) return Q4_IMG_ERR_ARG;

    /* Encode prefix, raw user prompt, and suffix as 3 separate segments (#116):
     * - User prompt uses allow_special=false -> zero control-token injection
     * - No fixed 4096B stack buffer -> arbitrary UTF-8 prompt lengths succeed
     * - Truncates user tokens to preserve room for closing suffix within 512 tokens */
    static const char k_prefix[] = "<|im_start|>user\n";
    static const char k_suffix[] =
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

    int32_t  pref_ids[64];
    int32_t  suff_ids[64];
    uint32_t n_pref = 0u;
    uint32_t n_suff = 0u;

    int rc = q4_img_bpe_encode_segment(tokenizer_json_path, k_prefix, true, true,
                                       pref_ids, 64u, &n_pref);
    if (rc != Q4_IMG_OK) return rc;
    rc = q4_img_bpe_encode_segment(tokenizer_json_path, k_suffix, true, true,
                                   suff_ids, 64u, &n_suff);
    if (rc != Q4_IMG_OK) return rc;
    if (n_pref + n_suff > Q4_IMG_QWEN3_MAX_SEQ_LEN) return Q4_IMG_ERR_FORMAT;

    const uint32_t user_budget = Q4_IMG_QWEN3_MAX_SEQ_LEN - n_pref - n_suff;
    uint32_t n_user = 0u;
    const char *user_text = prompt ? prompt : "";
    if (user_text[0] != '\0' && user_budget > 0u) {
        rc = q4_img_bpe_encode_segment(tokenizer_json_path, user_text, true, false,
                                       out_ids + n_pref, user_budget, &n_user);
        if (rc != Q4_IMG_OK) return rc;
    }

    if (n_pref > 0u) {
        memcpy(out_ids, pref_ids, (size_t)n_pref * sizeof(int32_t));
    }
    if (n_suff > 0u) {
        memcpy(out_ids + n_pref + n_user, suff_ids, (size_t)n_suff * sizeof(int32_t));
    }

    uint32_t n_valid = n_pref + n_user + n_suff;
    if (n_valid == 0u) {
        out_ids[0] = Q4_IMG_QWEN3_EOS_TOKEN_ID;
        n_valid = 1u;
    }
    if (n_valid > Q4_IMG_QWEN3_MAX_SEQ_LEN) n_valid = Q4_IMG_QWEN3_MAX_SEQ_LEN;
    for (uint32_t i = n_valid; i < Q4_IMG_QWEN3_MAX_SEQ_LEN; i++) {
        out_ids[i] = Q4_IMG_QWEN3_PAD_TOKEN_ID;
    }
    *out_n_valid = n_valid;
    return Q4_IMG_OK;
}

/* =========================================================================
 * 2. Qwen3-4B Tensor Plan Validation & 2-Slab Async O_DIRECT Ping-Pong
 * ========================================================================= */

typedef struct qwen3_layer_idx {
    uint32_t in_norm;
    uint32_t q_proj;
    uint32_t k_proj;
    uint32_t v_proj;
    uint32_t o_proj;
    uint32_t q_norm;
    uint32_t k_norm;
    uint32_t post_norm;
    uint32_t gate_proj;
    uint32_t up_proj;
    uint32_t down_proj;
    bool     has_fused_gate_up;
    uint64_t span_off;
    size_t   span_bytes;
} qwen3_layer_idx_t;

typedef struct qwen3_te_plan {
    uint32_t          embed_idx;
    uint32_t          vocab_size;
    uint32_t          tap_layers[3]; /* 1-indexed hidden_states taps, default {9, 18, 27} */
    uint32_t          n_run_layers;  /* max(tap_layers), default 27 */
    size_t            max_span_bytes;
    qwen3_layer_idx_t layers[QWEN3_TE_MAX_LAYERS];
} qwen3_te_plan_t;

static bool qwen3_is_qlinear(const q4_img_tensor_desc_t *td, uint32_t rows, uint32_t cols) {
    if (td->dims[0] != rows || td->dims[1] != cols || td->byte_size == 0ULL) return false;
    if (td->layout_mode == (uint8_t)Q4_LAYOUT_HMX_CROTON_V2) {
        return (td->byte_size >= Q4_HMX_CV2_HDR_BYTES &&
                (td->qtype == (uint16_t)Q4_QT_HVX_Q8_G64 ||
                 td->qtype == (uint16_t)Q4_QT_HVX_W4_G64));
    }
    return (td->qtype == (uint16_t)Q4_QT_HVX_Q8_G64 ||
            td->qtype == (uint16_t)Q4_QT_HVX_W4_G64 ||
            td->qtype == (uint16_t)Q4_IMG_QT_FP8_E4M3 ||
            td->qtype == (uint16_t)Q4_QT_BF16);
}

static bool qwen3_is_bf16_1d(const q4_img_tensor_desc_t *td, uint32_t len) {
    return (td->qtype == (uint16_t)Q4_QT_BF16 && td->dims[0] == len &&
            td->byte_size == (uint64_t)len * sizeof(uint16_t));
}

static bool qwen3_embed_td_valid(const q4_img_file_t *f, const q4_img_tensor_desc_t *td) {
    if (!f || !td || td->dims[0] == 0u || td->dims[1] != QWEN3_TE_DIM ||
        td->dims[2] != 0u || td->dims[3] != 0u) {
        return false;
    }
    uint64_t expected_bytes = 0ULL;
    if (td->qtype == (uint16_t)Q4_QT_BF16) {
        expected_bytes = (uint64_t)td->dims[0] * (uint64_t)QWEN3_TE_DIM * (uint64_t)sizeof(uint16_t);
    } else if (td->qtype == (uint16_t)Q4_QT_HVX_Q8_G64) {
        if (td->layout_mode != (uint8_t)Q4_LAYOUT_ROW_MAJOR ||
            td->swizzle_id != (uint8_t)Q4_SWZ_NONE ||
            td->scale_exp_bias < -15 || td->scale_exp_bias > 15) {
            return false;
        }
        expected_bytes = (uint64_t)td->dims[0] * (uint64_t)QWEN3_TE_Q8_ROW_BYTES;
    } else {
        return false;
    }
    if (td->byte_size != expected_bytes) return false;
    if (f->file_size > 0ULL) {
        if (td->file_offset > f->file_size || td->byte_size > f->file_size - td->file_offset) {
            return false;
        }
    }
    return true;
}

static int build_qwen3_te_plan(const q4_img_file_t *f, qwen3_te_plan_t *p) {
    if (!f || !p) return Q4_IMG_ERR_ARG;
    memset(p, 0, sizeof(*p));
    if (f->hdr.arch_id != (uint32_t)Q4_IMG_ARCH_QWEN3_4B_TE ||
        f->hdr.hidden_size != QWEN3_TE_DIM ||
        f->hdr.mlp_dim != QWEN3_TE_MLP_DIM ||
        f->hdr.n_heads != QWEN3_TE_HEADS ||
        f->hdr.n_kv_heads != QWEN3_TE_KV_HEADS ||
        f->hdr.head_dim != QWEN3_TE_HEAD_DIM) {
        return Q4_IMG_ERR_FORMAT;
    }

    uint32_t t0 = f->hdr.te_tap_layers[0] ? f->hdr.te_tap_layers[0] : 9u;
    uint32_t t1 = f->hdr.te_tap_layers[1] ? f->hdr.te_tap_layers[1] : 18u;
    uint32_t t2 = f->hdr.te_tap_layers[2] ? f->hdr.te_tap_layers[2] : 27u;
    uint32_t max_tap = t0;
    if (t1 > max_tap) max_tap = t1;
    if (t2 > max_tap) max_tap = t2;
    if (max_tap == 0u || max_tap > QWEN3_TE_MAX_LAYERS) return Q4_IMG_ERR_FORMAT;
    p->tap_layers[0] = t0;
    p->tap_layers[1] = t1;
    p->tap_layers[2] = t2;
    p->n_run_layers  = max_tap;

    bool have_emb = false;
    for (uint32_t i = 0u; i < f->tensor_count; i++) {
        const q4_img_tensor_desc_t *td = &f->tensors[i];
        if (td->block_id == -1 && td->role_id == (uint32_t)Q4_IMG_ROLE_TE_EMBED_TOKENS) {
            if (!qwen3_embed_td_valid(f, td)) {
                return Q4_IMG_ERR_FORMAT;
            }
            p->embed_idx  = i;
            p->vocab_size = td->dims[0];
            have_emb      = true;
            break;
        }
    }
    if (!have_emb) return Q4_IMG_ERR_FORMAT;

    for (uint32_t l = 0u; l < max_tap; l++) {
        qwen3_layer_idx_t *ly = &p->layers[l];
        uint32_t found_mask = 0u;
        uint64_t min_off = UINT64_MAX;
        uint64_t max_end = 0ULL;

        for (uint32_t i = 0u; i < f->tensor_count; i++) {
            const q4_img_tensor_desc_t *td = &f->tensors[i];
            if (td->block_id != (int16_t)l) continue;
            uint32_t bit = 0u;
            switch (td->role_id) {
                case Q4_IMG_ROLE_TE_INPUT_NORM:
                    if (!qwen3_is_bf16_1d(td, QWEN3_TE_DIM)) return Q4_IMG_ERR_FORMAT;
                    ly->in_norm = i; bit = 1u << 0; break;
                case Q4_IMG_ROLE_TE_Q_PROJ:
                    if (!qwen3_is_qlinear(td, QWEN3_TE_Q_DIM, QWEN3_TE_DIM)) return Q4_IMG_ERR_FORMAT;
                    ly->q_proj = i; bit = 1u << 1; break;
                case Q4_IMG_ROLE_TE_K_PROJ:
                    if (!qwen3_is_qlinear(td, QWEN3_TE_KV_DIM, QWEN3_TE_DIM)) return Q4_IMG_ERR_FORMAT;
                    ly->k_proj = i; bit = 1u << 2; break;
                case Q4_IMG_ROLE_TE_V_PROJ:
                    if (!qwen3_is_qlinear(td, QWEN3_TE_KV_DIM, QWEN3_TE_DIM)) return Q4_IMG_ERR_FORMAT;
                    ly->v_proj = i; bit = 1u << 3; break;
                case Q4_IMG_ROLE_TE_O_PROJ:
                    if (!qwen3_is_qlinear(td, QWEN3_TE_DIM, QWEN3_TE_Q_DIM)) return Q4_IMG_ERR_FORMAT;
                    ly->o_proj = i; bit = 1u << 4; break;
                case Q4_IMG_ROLE_TE_Q_NORM:
                    if (!qwen3_is_bf16_1d(td, QWEN3_TE_HEAD_DIM)) return Q4_IMG_ERR_FORMAT;
                    ly->q_norm = i; bit = 1u << 5; break;
                case Q4_IMG_ROLE_TE_K_NORM:
                    if (!qwen3_is_bf16_1d(td, QWEN3_TE_HEAD_DIM)) return Q4_IMG_ERR_FORMAT;
                    ly->k_norm = i; bit = 1u << 6; break;
                case Q4_IMG_ROLE_TE_POST_NORM:
                    if (!qwen3_is_bf16_1d(td, QWEN3_TE_DIM)) return Q4_IMG_ERR_FORMAT;
                    ly->post_norm = i; bit = 1u << 7; break;
                case Q4_IMG_ROLE_TE_GATE_PROJ:
                    if (ly->has_fused_gate_up || (found_mask & (1u << 8)) != 0u) return Q4_IMG_ERR_FORMAT;
                    if (!qwen3_is_qlinear(td, QWEN3_TE_MLP_DIM, QWEN3_TE_DIM)) return Q4_IMG_ERR_FORMAT;
                    ly->gate_proj = i; bit = 1u << 8; break;
                case Q4_IMG_ROLE_TE_UP_PROJ:
                    if (ly->has_fused_gate_up || (found_mask & (1u << 9)) != 0u) return Q4_IMG_ERR_FORMAT;
                    if (!qwen3_is_qlinear(td, QWEN3_TE_MLP_DIM, QWEN3_TE_DIM)) return Q4_IMG_ERR_FORMAT;
                    ly->up_proj = i; bit = 1u << 9; break;
                case Q4_IMG_ROLE_TE_GATE_UP:
                    if ((found_mask & ((1u << 8) | (1u << 9))) != 0u) return Q4_IMG_ERR_FORMAT;
                    if (!qwen3_is_qlinear(td, 2u * QWEN3_TE_MLP_DIM, QWEN3_TE_DIM) ||
                        td->layout_mode != (uint8_t)Q4_LAYOUT_HMX_CROTON_V2 ||
                        (td->swizzle_id != (uint16_t)Q4_SWZ_HMX_CROTON_V2_S8_ETN2 &&
                         td->swizzle_id != (uint16_t)Q4_SWZ_HMX_CROTON_V2_W4_ETN2)) {
                        return Q4_IMG_ERR_FORMAT;
                    }
                    ly->gate_proj         = i;
                    ly->up_proj           = UINT32_MAX;
                    ly->has_fused_gate_up = true;
                    bit = (1u << 8) | (1u << 9);
                    break;
                case Q4_IMG_ROLE_TE_DOWN_PROJ:
                    if (!qwen3_is_qlinear(td, QWEN3_TE_DIM, QWEN3_TE_MLP_DIM)) return Q4_IMG_ERR_FORMAT;
                    ly->down_proj = i; bit = 1u << 10; break;
                default:
                    continue;
            }
            found_mask |= bit;
            if (td->file_offset < min_off) min_off = td->file_offset;
            const uint64_t end = td->file_offset + td->byte_size;
            if (end > max_end) max_end = end;
        }
        if (found_mask != ((1u << 11) - 1u) || min_off >= max_end || (min_off & 4095ULL) != 0ULL) {
            return Q4_IMG_ERR_FORMAT;
        }
        const uint64_t span = max_end - min_off;
        if (span > 192ULL * 1024ULL * 1024ULL) return Q4_IMG_ERR_FORMAT;
        ly->span_off   = min_off;
        ly->span_bytes = (size_t)span;
        if (ly->span_bytes > p->max_span_bytes) p->max_span_bytes = ly->span_bytes;
    }
    return Q4_IMG_OK;
}

bool q4_img_qwen3_te_file_valid(const q4_img_file_t *te_file) {
    qwen3_te_plan_t plan;
    return (build_qwen3_te_plan(te_file, &plan) == Q4_IMG_OK);
}

/* Dedicated 2-slab async O_DIRECT reader for 99.3 MiB contiguous Qwen3 layers */
typedef struct qwen3_slab {
    void    *host;
    int32_t  fd;
    uint64_t dsp_va;
    size_t   cap;
    bool     is_va40;
} qwen3_slab_t;

typedef struct qwen3_io {
    pthread_mutex_t      mu;
    pthread_cond_t       job_cv;
    pthread_cond_t       done_cv;
    pthread_t            th;
    bool                 running;
    bool                 stop;
    bool                 busy;
    bool                 has_job;
    const q4_img_file_t *file;
    uint64_t             off;
    size_t               bytes;
    void                *dst;
    int32_t              dst_fd;
    int                  last_rc;
} qwen3_io_t;

static void *qwen3_io_thread(void *arg) {
    qwen3_io_t *io = (qwen3_io_t *)arg;
    for (;;) {
        pthread_mutex_lock(&io->mu);
        while (!io->stop && !io->has_job) {
            pthread_cond_wait(&io->job_cv, &io->mu);
        }
        if (io->stop) {
            pthread_mutex_unlock(&io->mu);
            break;
        }
        const q4_img_file_t *f = io->file;
        uint64_t off    = io->off;
        size_t   bytes  = io->bytes;
        void    *dst    = io->dst;
        int32_t  dst_fd = io->dst_fd;
        io->has_job     = false;
        pthread_mutex_unlock(&io->mu);

        int rc = q4_img_file_read_direct(f, off, dst, bytes);
        if (rc == Q4_IMG_OK) q4_img_fastrpc_sync_dmabuf_write(dst_fd);

        pthread_mutex_lock(&io->mu);
        io->last_rc = rc;
        io->busy    = false;
        pthread_cond_broadcast(&io->done_cv);
        pthread_mutex_unlock(&io->mu);
    }
    return NULL;
}

static void qwen3_io_init(qwen3_io_t *io) {
    memset(io, 0, sizeof(*io));
    io->dst_fd = -1;
    pthread_mutex_init(&io->mu, NULL);
    pthread_cond_init(&io->job_cv, NULL);
    pthread_cond_init(&io->done_cv, NULL);
    if (pthread_create(&io->th, NULL, qwen3_io_thread, io) == 0) {
        io->running = true;
    }
}

static void qwen3_io_destroy(qwen3_io_t *io) {
    if (io->running) {
        pthread_mutex_lock(&io->mu);
        io->stop = true;
        pthread_cond_broadcast(&io->job_cv);
        pthread_mutex_unlock(&io->mu);
        pthread_join(io->th, NULL);
        io->running = false;
    }
    pthread_cond_destroy(&io->job_cv);
    pthread_cond_destroy(&io->done_cv);
    pthread_mutex_destroy(&io->mu);
}

static int qwen3_io_start(qwen3_io_t *io, const q4_img_file_t *f,
                          uint64_t off, size_t bytes, void *dst, int32_t dst_fd) {
    if (!io->running) {
        io->last_rc = q4_img_file_read_direct(f, off, dst, bytes);
        if (io->last_rc == Q4_IMG_OK) q4_img_fastrpc_sync_dmabuf_write(dst_fd);
        return io->last_rc;
    }
    pthread_mutex_lock(&io->mu);
    while (io->busy) pthread_cond_wait(&io->done_cv, &io->mu);
    io->file    = f;
    io->off     = off;
    io->bytes   = bytes;
    io->dst     = dst;
    io->dst_fd  = dst_fd;
    io->last_rc = Q4_IMG_OK;
    io->has_job = true;
    io->busy    = true;
    pthread_cond_signal(&io->job_cv);
    pthread_mutex_unlock(&io->mu);
    return Q4_IMG_OK;
}

static int qwen3_io_wait(qwen3_io_t *io) {
    if (!io->running) return io->last_rc;
    pthread_mutex_lock(&io->mu);
    while (io->busy) pthread_cond_wait(&io->done_cv, &io->mu);
    int rc = io->last_rc;
    pthread_mutex_unlock(&io->mu);
    return rc;
}

static size_t qwen3_align_up(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

static int qwen3_slab_alloc(q4_img_fastrpc_t *rpc, size_t bytes, qwen3_slab_t *s) {
    memset(s, 0, sizeof(*s));
    s->fd = -1;
    const size_t al = qwen3_align_up(bytes, 4096u);
    if (rpc) {
        int rc = q4_img_fastrpc_alloc_buf(rpc, al, true, &s->host, &s->fd, &s->dsp_va, &s->is_va40);
        if (rc != Q4_IMG_OK || !s->host) return (rc != Q4_IMG_OK) ? rc : Q4_IMG_ERR_OOM;
        s->cap = al;
        return Q4_IMG_OK;
    }
    if (posix_memalign(&s->host, 4096u, al) != 0 || !s->host) return Q4_IMG_ERR_OOM;
    s->cap = al;
    return Q4_IMG_OK;
}

static void qwen3_slab_free(q4_img_fastrpc_t *rpc, qwen3_slab_t *s) {
    if (!s || !s->host) return;
    if (rpc) q4_img_fastrpc_free_buf(rpc, s->host, s->fd, s->cap, s->is_va40);
    else free(s->host);
    memset(s, 0, sizeof(*s));
    s->fd = -1;
}

static void qwen3_fill_wref(const q4_img_tensor_desc_t *td, uint64_t base_va,
                            bool is_va40, q4_img_weight_ref_t *w) {
    memset(w, 0, sizeof(*w));
    w->base_va64      = base_va;
    w->bias_va64      = 0ULL;
    w->n_rows         = td->dims[0];
    w->k_cols         = td->dims[1];
    w->qtype          = td->qtype;
    w->layout_mode    = td->layout_mode;
    w->scale_exp_bias = td->scale_exp_bias;
    w->flags          = td->flags;
    w->fwht_seed      = td->fwht_seed;
    w->is_va40        = is_va40 ? 1u : 0u;
    if (td->layout_mode == (uint8_t)Q4_LAYOUT_HMX_CROTON_V2) {
        w->scale_group = (uint32_t)td->swizzle_id;
        w->reserved1   = (td->byte_size <= (uint64_t)UINT32_MAX) ? (uint32_t)td->byte_size : 0u;
    } else {
        w->scale_group = td->plane_off[2];
    }
}

static void qwen3_unpack_bf16_vec(const q4_img_file_t *f, const qwen3_layer_idx_t *ly,
                                  const uint8_t *slab_base, uint32_t tidx,
                                  uint32_t len, float *dst) {
    const q4_img_tensor_desc_t *td = &f->tensors[tidx];
    const uint16_t *src = (const uint16_t *)(slab_base + (size_t)(td->file_offset - ly->span_off));
    for (uint32_t i = 0u; i < len; i++) dst[i] = q4_img_bf16_to_f32(src[i]);
}

/* =========================================================================
 * 3. Full Stage 1 Forward: Qwen3-4B 27L -> Concat [h9 || h18 || h27] [T, 7680]
 * ========================================================================= */

int q4_img_qwen3_te_encode_ex(const q4_img_file_t *te_file,
                              q4_img_fastrpc_t *rpc,
                              const int32_t *token_ids,
                              uint32_t n_tok,
                              uint32_t n_valid,
                              float **out_prompt_embeds,
                              uint64_t *io_pcycles,
                              q4_img_te_timing_t *out_timing) {
    if (out_prompt_embeds) *out_prompt_embeds = NULL;
    if (out_timing)        memset(out_timing, 0, sizeof(*out_timing));
    if (!te_file || !token_ids || n_tok == 0u || n_tok > 2048u || !out_prompt_embeds) {
        return Q4_IMG_ERR_ARG;
    }
    if (n_valid == 0u || n_valid > n_tok) n_valid = n_tok;

    qwen3_te_plan_t plan;
    int rc = build_qwen3_te_plan(te_file, &plan);
    if (rc != Q4_IMG_OK) return rc;

    double te_io_ms  = 0.0;
    double te_cmp_ms = 0.0;

    const size_t x_elems = (size_t)n_tok * QWEN3_TE_DIM;
    float *X       = (float *)malloc(x_elems * sizeof(float));
    float *embeds  = (float *)calloc((size_t)n_tok * (3u * QWEN3_TE_DIM), sizeof(float));
    if (!X || !embeds) {
        free(X); free(embeds);
        return Q4_IMG_ERR_OOM;
    }

    /* 1. 0-RAM O_DIRECT / pread row lookup into embed_tokens [vocab, 2560] (BF16 or Q8_G64)
     *    Cache last decoded token row (kills ~492 duplicate PAD_TOKEN_ID pread syscalls, #1218!) */
    {
        const uint64_t t0 = q4_img_now_ns();
        const q4_img_tensor_desc_t *emb_td = &te_file->tensors[plan.embed_idx];
        const uint64_t emb_off = emb_td->file_offset;
        const bool emb_is_q8 = (emb_td->qtype == (uint16_t)Q4_QT_HVX_Q8_G64);
        const float emb_inv_sh = (emb_td->scale_exp_bias == 0)
                               ? 1.0f
                               : ldexpf(1.0f, -(int)emb_td->scale_exp_bias);
        union {
            uint16_t             bf16[QWEN3_TE_DIM];
            qwen3_q8_embed_row_t q8;
        } row_raw;
        float    cached_f32[QWEN3_TE_DIM];
        uint32_t cached_tid = UINT32_MAX;
        for (uint32_t t = 0u; t < n_tok; t++) {
            uint32_t tid = (token_ids[t] >= 0 && (uint32_t)token_ids[t] < plan.vocab_size)
                         ? (uint32_t)token_ids[t] : (uint32_t)Q4_IMG_QWEN3_PAD_TOKEN_ID;
            if (tid >= plan.vocab_size) tid = 0u;
            float *dst = X + (size_t)t * QWEN3_TE_DIM;
            if (tid == cached_tid) {
                memcpy(dst, cached_f32, sizeof(cached_f32));
                continue;
            }
            if (emb_is_q8) {
                rc = q4_img_file_read_exact(te_file,
                                            emb_off + (uint64_t)tid * (uint64_t)QWEN3_TE_Q8_ROW_BYTES,
                                            &row_raw.q8, sizeof(row_raw.q8));
                if (rc != Q4_IMG_OK) { free(X); free(embeds); return rc; }
                for (uint32_t g = 0u; g < QWEN3_TE_Q8_GROUPS; g++) {
                    const uint16_t s_u16 = (uint16_t)((uint16_t)row_raw.q8.s_le[g * 2u] |
                                                      ((uint16_t)row_raw.q8.s_le[g * 2u + 1u] << 8));
                    const float scale = q4_img_fp16_to_f32(s_u16) * emb_inv_sh;
                    if (!isfinite(scale)) { free(X); free(embeds); return Q4_IMG_ERR_FORMAT; }
                    const uint32_t base = g * 64u;
                    for (uint32_t j = 0u; j < 64u; j++) {
                        const float v = (float)row_raw.q8.q[base + j] * scale;
                        cached_f32[base + j] = v;
                        dst[base + j]        = v;
                    }
                }
            } else {
                rc = q4_img_file_read_exact(te_file,
                                            emb_off + (uint64_t)tid * (uint64_t)QWEN3_TE_DIM * sizeof(uint16_t),
                                            row_raw.bf16, sizeof(row_raw.bf16));
                if (rc != Q4_IMG_OK) { free(X); free(embeds); return rc; }
                for (uint32_t k = 0u; k < QWEN3_TE_DIM; k++) {
                    float v = q4_img_bf16_to_f32(row_raw.bf16[k]);
                    cached_f32[k] = v;
                    dst[k]        = v;
                }
            }
            cached_tid = tid;
        }
        te_io_ms += (double)(q4_img_now_ns() - t0) * 1e-6;
    }

    /* 2. Check DSP availability & whether fused q4_img_fastrpc_te_layer supports #1182 valid_kv */
    bool dsp_active = false;
    if (rpc) {
        q4_img_dsp_caps_t caps;
        q4_img_fastrpc_get_caps(rpc, &caps);
        dsp_active = caps.dsp_active;
    }
    bool can_fused_dsp = false;
#if defined(Q4_IMG_TE_PACK_VALID_KV)
    can_fused_dsp = dsp_active;
#else
    /* Before #1182 macro lands in include/q4_img_format.h, use fused 1-RPC only when unpadded! */
    can_fused_dsp = dsp_active && (n_valid == n_tok);
#endif

    /* Allocate 2 contiguous ping-pong weight slabs (~99.3 MiB each) */
    qwen3_slab_t slabs[2];
    memset(slabs, 0, sizeof(slabs));
    slabs[0].fd = -1; slabs[1].fd = -1;
    if ((rc = qwen3_slab_alloc(dsp_active ? rpc : NULL, plan.max_span_bytes, &slabs[0])) != Q4_IMG_OK ||
        (rc = qwen3_slab_alloc(dsp_active ? rpc : NULL, plan.max_span_bytes, &slabs[1])) != Q4_IMG_OK) {
        qwen3_slab_free(dsp_active ? rpc : NULL, &slabs[0]);
        qwen3_slab_free(dsp_active ? rpc : NULL, &slabs[1]);
        free(X); free(embeds);
        return rc;
    }

    /* Optional persistent 32-bit T1 activation + scratch workspace for fused DSP te_layer
     * and dedicated small DMA-BUF (32 KiB) for per-layer CPU-written norms. */
    void    *t1_buf    = NULL;
    int32_t  t1_fd     = -1;
    uint64_t t1_va     = 0ULL;
    size_t   t1_cap    = 0u;
    bool     t1_va40   = false;
    void    *norm_buf  = NULL;
    int32_t  norm_fd   = -1;
    uint64_t norm_va   = 0ULL;
    size_t   norm_cap  = 0u;
    bool     norm_va40 = false;
    size_t off_x = 0u, off_in_n = 0u, off_qn = 0u, off_kn = 0u, off_post = 0u;
    size_t off_cos = 0u, off_sin = 0u, off_scr = 0u, scr_bytes = 0u;

    if (can_fused_dsp) {
        const size_t x_b   = qwen3_align_up(x_elems * sizeof(float), 128u);
        const size_t n_b   = qwen3_align_up((size_t)QWEN3_TE_DIM * sizeof(float), 128u);
        const size_t qk_b  = qwen3_align_up((size_t)QWEN3_TE_HEAD_DIM * sizeof(float), 128u);
        const size_t cs_b  = qwen3_align_up((size_t)n_tok * 64u * sizeof(float), 128u);
        /* Match img_exec_te_layer arena: x_norm + q + k + v + o + gate + up + 128B pad each */
        scr_bytes = qwen3_align_up((size_t)n_tok * QWEN3_TE_DIM * sizeof(float), 128u) +
                    qwen3_align_up((size_t)n_tok * QWEN3_TE_Q_DIM * sizeof(float), 128u) +
                    qwen3_align_up((size_t)n_tok * QWEN3_TE_KV_DIM * sizeof(float), 128u) +
                    qwen3_align_up((size_t)n_tok * QWEN3_TE_KV_DIM * sizeof(float), 128u) +
                    qwen3_align_up((size_t)n_tok * QWEN3_TE_Q_DIM * sizeof(float), 128u) +
                    qwen3_align_up((size_t)n_tok * QWEN3_TE_MLP_DIM * sizeof(float), 128u) +
                    qwen3_align_up((size_t)n_tok * QWEN3_TE_MLP_DIM * sizeof(float), 128u) + 4096u;
        /* Keep per-layer CPU-written norms in a dedicated small DMA-BUF so per-layer
         * DMA_BUF_SYNC_WRITE never clobbers DSP-resident X in t1_buf. */
        off_in_n = 0u;
        off_qn   = off_in_n + n_b;
        off_kn   = off_qn   + qk_b;
        off_post = off_kn   + qk_b;
        const size_t norm_tot = qwen3_align_up(off_post + n_b, 4096u);
        off_x    = 0u;
        off_cos  = off_x    + x_b;
        off_sin  = off_cos  + cs_b;
        off_scr  = off_sin  + cs_b;
        const size_t tot = qwen3_align_up(off_scr + scr_bytes, 4096u);
        if (q4_img_fastrpc_alloc_buf(rpc, tot, false, &t1_buf, &t1_fd, &t1_va, &t1_va40) == Q4_IMG_OK &&
            t1_buf && t1_va != 0ULL && !t1_va40 &&
            q4_img_fastrpc_alloc_buf(rpc, norm_tot, false, &norm_buf, &norm_fd, &norm_va, &norm_va40) == Q4_IMG_OK &&
            norm_buf && norm_va != 0ULL && !norm_va40) {
            t1_cap   = tot;
            norm_cap = norm_tot;
            memcpy((uint8_t *)t1_buf + off_x, X, x_elems * sizeof(float));
            /* Precompute 1D NeoX RoPE cos/sin [n_tok, 64] with theta = 1e6 */
            const double theta = (te_file->hdr.rope_theta > 10.0f)
                               ? (double)te_file->hdr.rope_theta : (double)QWEN3_TE_ROPE_THETA;
            double inv_freq[64];
            for (uint32_t i = 0u; i < 64u; i++) {
                inv_freq[i] = 1.0 / pow(theta, (double)(2u * i) / (double)QWEN3_TE_HEAD_DIM);
            }
            float *ct = (float *)((uint8_t *)t1_buf + off_cos);
            float *st = (float *)((uint8_t *)t1_buf + off_sin);
            for (uint32_t t = 0u; t < n_tok; t++) {
                for (uint32_t i = 0u; i < 64u; i++) {
                    double ang = (double)t * inv_freq[i];
                    ct[(size_t)t * 64u + i] = (float)cos(ang);
                    st[(size_t)t * 64u + i] = (float)sin(ang);
                }
            }
            q4_img_fastrpc_sync_dmabuf_rw(t1_fd);
        } else {
            if (norm_buf) q4_img_fastrpc_free_buf(rpc, norm_buf, norm_fd, norm_tot, norm_va40);
            if (t1_buf)   q4_img_fastrpc_free_buf(rpc, t1_buf,   t1_fd,   tot,      t1_va40);
            norm_buf = NULL; norm_fd = -1; norm_va = 0ULL; norm_cap = 0u; norm_va40 = false;
            t1_buf   = NULL; t1_fd   = -1; t1_va   = 0ULL; t1_cap   = 0u; t1_va40   = false;
            can_fused_dsp = false;
        }
    }

    /* Scratch buffers for split-HMX / CPU fallback (allocated lazily only if needed!) */
    float *h_buf = NULL, *Q = NULL, *K = NULL, *V = NULL, *O = NULL, *G = NULL, *U = NULL;

    qwen3_io_t io;
    qwen3_io_init(&io);

    /* Kick off Layer 0 prefetch on slot 0 */
    rc = qwen3_io_start(&io, te_file, plan.layers[0].span_off, plan.layers[0].span_bytes,
                        slabs[0].host, slabs[0].fd);

    const float rope_theta = (te_file->hdr.rope_theta > 10.0f) ? te_file->hdr.rope_theta : QWEN3_TE_ROPE_THETA;
    const float norm_eps   = (te_file->hdr.norm_eps   > 0.0f)  ? te_file->hdr.norm_eps   : QWEN3_TE_NORM_EPS;

    bool x_lives_in_t1     = can_fused_dsp;
    bool x_dsp_resident    = false;
    bool rope_dsp_resident = false;

    for (uint32_t l = 0u; l < plan.n_run_layers && rc == Q4_IMG_OK; l++) {
        const uint32_t cur_slot = l & 1u;
        const uint32_t nxt_slot = cur_slot ^ 1u;
        const qwen3_layer_idx_t *ly = &plan.layers[l];

        const uint64_t tw0 = q4_img_now_ns();
        rc = qwen3_io_wait(&io);
        te_io_ms += (double)(q4_img_now_ns() - tw0) * 1e-6;
        if (rc != Q4_IMG_OK) break;

        /* Overlap Layer (l+1) O_DIRECT read behind Layer l compute! */
        if (l + 1u < plan.n_run_layers) {
            const qwen3_layer_idx_t *ln = &plan.layers[l + 1u];
            (void)qwen3_io_start(&io, te_file, ln->span_off, ln->span_bytes,
                                 slabs[nxt_slot].host, slabs[nxt_slot].fd);
        }

        const uint64_t tc0 = q4_img_now_ns();
        const uint8_t *s_host = (const uint8_t *)slabs[cur_slot].host;
        const uint64_t s_va   = slabs[cur_slot].dsp_va;
        const bool     s_va40 = slabs[cur_slot].is_va40;

        bool layer_done_dsp = false;
        if (can_fused_dsp && x_lives_in_t1 && t1_buf && norm_buf && s_va != 0ULL) {
            qwen3_unpack_bf16_vec(te_file, ly, s_host, ly->in_norm,   QWEN3_TE_DIM,      (float *)((uint8_t *)norm_buf + off_in_n));
            qwen3_unpack_bf16_vec(te_file, ly, s_host, ly->q_norm,    QWEN3_TE_HEAD_DIM, (float *)((uint8_t *)norm_buf + off_qn));
            qwen3_unpack_bf16_vec(te_file, ly, s_host, ly->k_norm,    QWEN3_TE_HEAD_DIM, (float *)((uint8_t *)norm_buf + off_kn));
            qwen3_unpack_bf16_vec(te_file, ly, s_host, ly->post_norm, QWEN3_TE_DIM,      (float *)((uint8_t *)norm_buf + off_post));
            q4_img_fastrpc_sync_dmabuf_write(norm_fd);

            q4_img_te_layer_params_t tp;
            memset(&tp, 0, sizeof(tp));
            tp.x_va          = t1_va + off_x;
            tp.in_norm_va    = norm_va + off_in_n;
            tp.q_norm_va     = norm_va + off_qn;
            tp.k_norm_va     = norm_va + off_kn;
            tp.post_norm_va  = norm_va + off_post;
            tp.cos_va        = t1_va + off_cos;
            tp.sin_va        = t1_va + off_sin;
            tp.scratch_va    = t1_va + off_scr;
            tp.scratch_bytes = (uint64_t)scr_bytes;
            tp.n_tok         = n_tok;
            tp.hidden_size   = QWEN3_TE_DIM;
            tp.mlp_dim       = QWEN3_TE_MLP_DIM;
            tp.n_heads       = QWEN3_TE_HEADS;
            tp.n_kv_heads    = QWEN3_TE_KV_HEADS;
            tp.head_dim      = QWEN3_TE_HEAD_DIM;
            tp.norm_eps      = norm_eps;
            const uint32_t hs_idx = l + 1u;
            const bool is_tap_layer = (hs_idx == plan.tap_layers[0] ||
                                       hs_idx == plan.tap_layers[1] ||
                                       hs_idx == plan.tap_layers[2]);
            const bool want_x_out_res = (!is_tap_layer &&
                                         l + 1u < plan.n_run_layers &&
                                         slabs[nxt_slot].dsp_va != 0ULL);
            tp.flags         = (x_dsp_resident    ? Q4_IMG_BLK_FLAG_X_IN_DSP_RESIDENT  : 0u) |
                               (want_x_out_res    ? Q4_IMG_BLK_FLAG_X_OUT_DSP_RESIDENT : 0u) |
                               (rope_dsp_resident ? Q4_IMG_BLK_FLAG_ROPE_DSP_RESIDENT  : 0u);
#if defined(Q4_IMG_TE_PACK_VALID_KV)
            if (n_valid < n_tok) tp.flags |= Q4_IMG_TE_PACK_VALID_KV(n_valid);
#endif

            qwen3_fill_wref(&te_file->tensors[ly->q_proj],    s_va + (te_file->tensors[ly->q_proj].file_offset    - ly->span_off), s_va40, &tp.w_q);
            qwen3_fill_wref(&te_file->tensors[ly->k_proj],    s_va + (te_file->tensors[ly->k_proj].file_offset    - ly->span_off), s_va40, &tp.w_k);
            qwen3_fill_wref(&te_file->tensors[ly->v_proj],    s_va + (te_file->tensors[ly->v_proj].file_offset    - ly->span_off), s_va40, &tp.w_v);
            qwen3_fill_wref(&te_file->tensors[ly->o_proj],    s_va + (te_file->tensors[ly->o_proj].file_offset    - ly->span_off), s_va40, &tp.w_o);
            qwen3_fill_wref(&te_file->tensors[ly->gate_proj], s_va + (te_file->tensors[ly->gate_proj].file_offset - ly->span_off), s_va40, &tp.w_gate);
            if (!ly->has_fused_gate_up) {
                qwen3_fill_wref(&te_file->tensors[ly->up_proj], s_va + (te_file->tensors[ly->up_proj].file_offset - ly->span_off), s_va40, &tp.w_up);
            }
            qwen3_fill_wref(&te_file->tensors[ly->down_proj], s_va + (te_file->tensors[ly->down_proj].file_offset - ly->span_off), s_va40, &tp.w_down);

            uint64_t pc = 0ULL;
            int trc = q4_img_fastrpc_te_layer(rpc, &tp, &pc);
            if (trc == Q4_IMG_OK) {
                if (io_pcycles) *io_pcycles += pc;
                x_dsp_resident    = want_x_out_res;
                rope_dsp_resident = true;
                layer_done_dsp    = true;
            } else if (trc == Q4_IMG_ERR_PREEMPTED || trc == Q4_IMG_ERR_YIELDED) {
                /* Leave x_dsp_resident intact for post-loop flush in case host short-circuited! */
                rc = trc;
                layer_done_dsp = true;
            } else {
                int32_t err_aee = 0, err_st = 0;
                q4_img_fastrpc_get_last_error(rpc, &err_aee, &err_st);
                fprintf(stderr,
                        "[q4-img][WARN] q4_img_fastrpc_te_layer failed: layer=%u rc=%d aee=%d dsp_status=%d "
                        "n_tok=%u n_valid=%u H=%u M=%u fused_etn2=%d va40=%d scr_bytes=%zu (falling back)\n",
                        l, trc, (int)err_aee, (int)err_st,
                        n_tok, n_valid, QWEN3_TE_DIM, QWEN3_TE_MLP_DIM,
                        ly->has_fused_gate_up ? 1 : 0, s_va40 ? 1 : 0, scr_bytes);
            }
        }

        if (!layer_done_dsp) {
            if (x_lives_in_t1 && t1_buf) {
                /* Drain any DSP-resident L2 lines before pulling X back to host CPU */
                if (x_dsp_resident) {
                    if (q4_img_fastrpc_flush_dsp_l2_f32(rpc, t1_va + off_x, n_tok, QWEN3_TE_DIM) != Q4_IMG_OK) {
                        x_dsp_resident = false;
                        rc = Q4_IMG_ERR_DSP;
                        te_cmp_ms += (double)(q4_img_now_ns() - tc0) * 1e-6;
                        break;
                    }
                    x_dsp_resident = false;
                }
                q4_img_fastrpc_sync_dmabuf_read(t1_fd);
                memcpy(X, (uint8_t *)t1_buf + off_x, x_elems * sizeof(float));
                can_fused_dsp     = false;
                x_lives_in_t1     = false;
                rope_dsp_resident = false;
            }
            if (!h_buf) {
                h_buf = (float *)malloc((size_t)n_tok   * QWEN3_TE_DIM     * sizeof(float));
                Q     = (float *)malloc((size_t)n_tok   * QWEN3_TE_Q_DIM   * sizeof(float));
                K     = (float *)malloc((size_t)n_valid * QWEN3_TE_KV_DIM  * sizeof(float));
                V     = (float *)malloc((size_t)n_valid * QWEN3_TE_KV_DIM  * sizeof(float));
                O     = (float *)malloc((size_t)n_tok   * QWEN3_TE_Q_DIM   * sizeof(float));
                G     = (float *)malloc((size_t)n_tok   * QWEN3_TE_MLP_DIM * sizeof(float));
                U     = (float *)malloc((size_t)n_tok   * QWEN3_TE_MLP_DIM * sizeof(float));
                if (!h_buf || !Q || !K || !V || !O || !G || !U) {
                    rc = Q4_IMG_ERR_OOM;
                    break;
                }
            }

            float in_n[QWEN3_TE_DIM], post_n[QWEN3_TE_DIM];
            float qn[QWEN3_TE_HEAD_DIM], kn[QWEN3_TE_HEAD_DIM];
            qwen3_unpack_bf16_vec(te_file, ly, s_host, ly->in_norm,   QWEN3_TE_DIM,      in_n);
            qwen3_unpack_bf16_vec(te_file, ly, s_host, ly->q_norm,    QWEN3_TE_HEAD_DIM, qn);
            qwen3_unpack_bf16_vec(te_file, ly, s_host, ly->k_norm,    QWEN3_TE_HEAD_DIM, kn);
            qwen3_unpack_bf16_vec(te_file, ly, s_host, ly->post_norm, QWEN3_TE_DIM,      post_n);

            q4_img_rmsnorm_rows(X, in_n, h_buf, n_tok, QWEN3_TE_DIM, norm_eps);

            const q4_img_tensor_desc_t *tq = &te_file->tensors[ly->q_proj];
            const q4_img_tensor_desc_t *tk = &te_file->tensors[ly->k_proj];
            const q4_img_tensor_desc_t *tv = &te_file->tensors[ly->v_proj];
            const q4_img_tensor_desc_t *to = &te_file->tensors[ly->o_proj];
            const q4_img_tensor_desc_t *tg = &te_file->tensors[ly->gate_proj];
            const q4_img_tensor_desc_t *tu = ly->has_fused_gate_up ? NULL : &te_file->tensors[ly->up_proj];
            const q4_img_tensor_desc_t *td = &te_file->tensors[ly->down_proj];

            const uint64_t off_q = tq->file_offset - ly->span_off;
            const uint64_t off_k = tk->file_offset - ly->span_off;
            const uint64_t off_v = tv->file_offset - ly->span_off;
            const uint64_t off_o = to->file_offset - ly->span_off;
            const uint64_t off_g = tg->file_offset - ly->span_off;
            const uint64_t off_u = tu ? (tu->file_offset - ly->span_off) : 0ULL;
            const uint64_t off_d = td->file_offset - ly->span_off;

            q4_img_fastrpc_t *lrpc = dsp_active ? rpc : NULL;
            rc = q4_img_linear_q(lrpc, tq, s_host + off_q, s_va ? (s_va + off_q) : 0ULL, s_va40,
                                 NULL, h_buf, Q, n_tok, QWEN3_TE_Q_DIM, false, io_pcycles);
            /* #1182 optimization: K & V only need n_valid rows (exact equivalence to right-pad mask!) */
            if (rc == Q4_IMG_OK) {
                rc = q4_img_linear_q(lrpc, tk, s_host + off_k, s_va ? (s_va + off_k) : 0ULL, s_va40,
                                     NULL, h_buf, K, n_valid, QWEN3_TE_KV_DIM, false, io_pcycles);
            }
            if (rc == Q4_IMG_OK) {
                rc = q4_img_linear_q(lrpc, tv, s_host + off_v, s_va ? (s_va + off_v) : 0ULL, s_va40,
                                     NULL, h_buf, V, n_valid, QWEN3_TE_KV_DIM, false, io_pcycles);
            }
            if (rc == Q4_IMG_OK) {
                q4_img_rmsnorm_rows(Q, qn, Q, n_tok   * QWEN3_TE_HEADS,    QWEN3_TE_HEAD_DIM, norm_eps);
                q4_img_rmsnorm_rows(K, kn, K, n_valid * QWEN3_TE_KV_HEADS, QWEN3_TE_HEAD_DIM, norm_eps);
                q4_img_apply_rope_neox_partial(Q, n_tok,   QWEN3_TE_HEADS,    QWEN3_TE_HEAD_DIM, QWEN3_TE_HEAD_DIM, rope_theta);
                q4_img_apply_rope_neox_partial(K, n_valid, QWEN3_TE_KV_HEADS, QWEN3_TE_HEAD_DIM, QWEN3_TE_HEAD_DIM, rope_theta);
                /* Exact #1182 causal+padding mask: n_q=n_tok, n_kv=n_valid, causal=true */
                rc = q4_img_gqa_attention(lrpc, Q, K, V, O, NULL,
                                          n_tok, n_valid, QWEN3_TE_HEADS, QWEN3_TE_KV_HEADS,
                                          QWEN3_TE_HEAD_DIM, true, false, io_pcycles);
            }
            if (rc == Q4_IMG_OK) {
                rc = q4_img_linear_q(lrpc, to, s_host + off_o, s_va ? (s_va + off_o) : 0ULL, s_va40,
                                     NULL, O, X, n_tok, QWEN3_TE_DIM, true, io_pcycles);
            }
            if (rc == Q4_IMG_OK) {
                q4_img_rmsnorm_rows(X, post_n, h_buf, n_tok, QWEN3_TE_DIM, norm_eps);
                if (ly->has_fused_gate_up) {
                    rc = q4_img_cv2_etn2_swiglu_f32(lrpc, tg, s_host + off_g,
                                                    s_va ? (s_va + off_g) : 0ULL, s_va40,
                                                    h_buf, G, n_tok, QWEN3_TE_MLP_DIM, io_pcycles);
                } else {
                    rc = q4_img_linear_q(lrpc, tg, s_host + off_g, s_va ? (s_va + off_g) : 0ULL, s_va40,
                                         NULL, h_buf, G, n_tok, QWEN3_TE_MLP_DIM, false, io_pcycles);
                    if (rc == Q4_IMG_OK) {
                        rc = q4_img_linear_q(lrpc, tu, s_host + off_u, s_va ? (s_va + off_u) : 0ULL, s_va40,
                                             NULL, h_buf, U, n_tok, QWEN3_TE_MLP_DIM, false, io_pcycles);
                    }
                    if (rc == Q4_IMG_OK) {
                        const size_t nel = (size_t)n_tok * QWEN3_TE_MLP_DIM;
                        q4_img_silu_inplace(G, nel);
                        for (size_t i = 0u; i < nel; i++) G[i] *= U[i];
                    }
                }
            }
            if (rc == Q4_IMG_OK) {
                rc = q4_img_linear_q(lrpc, td, s_host + off_d, s_va ? (s_va + off_d) : 0ULL, s_va40,
                                     NULL, G, X, n_tok, QWEN3_TE_DIM, true, io_pcycles);
            }
        }

        /* Tap post-layer hidden_states[9, 18, 27] (NO final model.norm!) -> [n_tok, 7680] */
        if (rc == Q4_IMG_OK) {
            const uint32_t hs_idx = l + 1u;
            bool synced_tap_read = false;
            for (uint32_t k = 0u; k < 3u; k++) {
                if (hs_idx == plan.tap_layers[k]) {
                    if (x_lives_in_t1 && !synced_tap_read) {
                        q4_img_fastrpc_sync_dmabuf_read(t1_fd);
                        synced_tap_read = true;
                    }
                    const float *src_x = x_lives_in_t1 ? (const float *)((uint8_t *)t1_buf + off_x) : X;
                    for (uint32_t t = 0u; t < n_tok; t++) {
                        memcpy(embeds + (size_t)t * (3u * QWEN3_TE_DIM) + (size_t)k * QWEN3_TE_DIM,
                               src_x + (size_t)t * QWEN3_TE_DIM,
                               (size_t)QWEN3_TE_DIM * sizeof(float));
                    }
                }
            }
        }
        te_cmp_ms += (double)(q4_img_now_ns() - tc0) * 1e-6;
    }

    (void)qwen3_io_wait(&io);
    qwen3_io_destroy(&io);
    /* Drain any DSP-resident L2 lines left by an early break (IO error, preempt, yield)
     * before freeing t1_buf (NG-QURT-DCINVA-FLUSH). */
    if (x_dsp_resident && t1_buf) {
        if (q4_img_fastrpc_flush_dsp_l2_f32(rpc, t1_va + off_x, n_tok, QWEN3_TE_DIM) != Q4_IMG_OK &&
            rc == Q4_IMG_OK) {
            rc = Q4_IMG_ERR_DSP;
        }
    }
    free(h_buf); free(Q); free(K); free(V); free(O); free(G); free(U);
    if (norm_buf) q4_img_fastrpc_free_buf(rpc, norm_buf, norm_fd, norm_cap, norm_va40);
    if (t1_buf) q4_img_fastrpc_free_buf(rpc, t1_buf, t1_fd, t1_cap, t1_va40);
    qwen3_slab_free(dsp_active ? rpc : NULL, &slabs[0]);
    qwen3_slab_free(dsp_active ? rpc : NULL, &slabs[1]);
    q4_img_fastrpc_release_scratch(rpc);
    free(X);

    if (out_timing) {
        out_timing->io_ms      = te_io_ms;
        out_timing->compute_ms = te_cmp_ms;
    }
    if (rc != Q4_IMG_OK) {
        free(embeds);
        return rc;
    }
    *out_prompt_embeds = embeds;
    return Q4_IMG_OK;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
