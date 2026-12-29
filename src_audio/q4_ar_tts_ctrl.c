/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_ar_tts_ctrl.c — Clean-Room Ordered 3-Axis Arabic Expressive TTS Control-Token
 *                    Parser, Auto-Number Detector & Sacred Quran Bypass Guard
 *
 * Zero external dependencies, zero heap allocations, strict ISO C11.
 */

#include "q4_ar_tts_ctrl.h"

#include <ctype.h>
#include <stdio.h>
#include <string.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

/* =========================================================================
 * 1. Canonical Axis Tables
 * ========================================================================= */

static const char *const k_dialect_names[Q4_AR_DIALECT_COUNT] = {
    "msa",
    "gulf",
    "uae",
    "ksa",
    "najdi",
    "hijazi",
    "khaliji",
    "lev",
    "leb",
    "syr",
    "pal",
    "egy",
    "yem",
    "mag"
};

static const char *const k_emotion_names[Q4_AR_EMOTION_COUNT] = {
    "neutral",
    "elation",
    "anger",
    "sadness",
    "surprise",
    "affection",
    "awe",
    "contentment"
};

static bool ctrl_ascii_ieq(const char *a, size_t a_len, const char *b) {
    if (!a || !b) return false;
    size_t i = 0u;
    for (; i < a_len && b[i] != '\0'; ++i) {
        if (tolower((unsigned char)a[i]) != tolower((unsigned char)b[i])) return false;
    }
    return (i == a_len && b[i] == '\0');
}

const char *q4_ar_dialect_name(q4_ar_dialect_t d) {
    if ((unsigned)d >= (unsigned)Q4_AR_DIALECT_COUNT) return "msa";
    return k_dialect_names[(unsigned)d];
}

const char *q4_ar_emotion_name(q4_ar_emotion_t e) {
    if ((unsigned)e >= (unsigned)Q4_AR_EMOTION_COUNT) return "neutral";
    return k_emotion_names[(unsigned)e];
}

bool q4_ar_dialect_from_str(const char *s, size_t len, q4_ar_dialect_t *out) {
    if (!s || len == 0u || !out) return false;
    for (unsigned i = 0u; i < (unsigned)Q4_AR_DIALECT_COUNT; ++i) {
        if (ctrl_ascii_ieq(s, len, k_dialect_names[i])) {
            *out = (q4_ar_dialect_t)i;
            return true;
        }
    }
    return false;
}

bool q4_ar_emotion_from_str(const char *s, size_t len, q4_ar_emotion_t *out) {
    if (!s || len == 0u || !out) return false;
    for (unsigned i = 0u; i < (unsigned)Q4_AR_EMOTION_COUNT; ++i) {
        if (ctrl_ascii_ieq(s, len, k_emotion_names[i])) {
            *out = (q4_ar_emotion_t)i;
            return true;
        }
    }
    return false;
}

/* =========================================================================
 * 2. Minimal Safe UTF-8 Decoder & Arabic Normalization Helpers
 * ========================================================================= */

static size_t ctrl_utf8_decode(const char *s, size_t len, uint32_t *out_cp) {
    if (!s || len == 0u) return 0u;
    const uint8_t b0 = (uint8_t)s[0];
    if (b0 < 0x80u) {
        *out_cp = b0;
        return 1u;
    }
    if ((b0 & 0xE0u) == 0xC0u && len >= 2u) {
        const uint8_t b1 = (uint8_t)s[1];
        if ((b1 & 0xC0u) == 0x80u) {
            const uint32_t cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(b1 & 0x3Fu);
            if (cp >= 0x80u) {
                *out_cp = cp;
                return 2u;
            }
        }
    } else if ((b0 & 0xF0u) == 0xE0u && len >= 3u) {
        const uint8_t b1 = (uint8_t)s[1];
        const uint8_t b2 = (uint8_t)s[2];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            const uint32_t cp = ((uint32_t)(b0 & 0x0Fu) << 12) |
                                ((uint32_t)(b1 & 0x3Fu) << 6)  |
                                (uint32_t)(b2 & 0x3Fu);
            if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                *out_cp = cp;
                return 3u;
            }
        }
    } else if ((b0 & 0xF8u) == 0xF0u && len >= 4u) {
        const uint8_t b1 = (uint8_t)s[1];
        const uint8_t b2 = (uint8_t)s[2];
        const uint8_t b3 = (uint8_t)s[3];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            const uint32_t cp = ((uint32_t)(b0 & 0x07u) << 18) |
                                ((uint32_t)(b1 & 0x3Fu) << 12) |
                                ((uint32_t)(b2 & 0x3Fu) << 6)  |
                                (uint32_t)(b3 & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                *out_cp = cp;
                return 4u;
            }
        }
    }
    *out_cp = 0xFFFDu;
    return 1u;
}

static size_t ctrl_utf8_encode(uint32_t cp, char out[4]) {
    if (cp < 0x80u) {
        out[0] = (char)cp;
        return 1u;
    }
    if (cp < 0x800u) {
        out[0] = (char)(0xC0u | (cp >> 6));
        out[1] = (char)(0x80u | (cp & 0x3Fu));
        return 2u;
    }
    if (cp < 0x10000u) {
        out[0] = (char)(0xE0u | (cp >> 12));
        out[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = (char)(0x80u | (cp & 0x3Fu));
        return 3u;
    }
    out[0] = (char)(0xF0u | (cp >> 18));
    out[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
    out[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
    out[3] = (char)(0x80u | (cp & 0x3Fu));
    return 4u;
}

static bool ctrl_is_ar_diacritic_or_tatweel(uint32_t cp) {
    return (cp >= 0x064Bu && cp <= 0x0652u) || cp == 0x0670u || cp == 0x0640u;
}

static uint32_t ctrl_norm_ar_cp(uint32_t cp) {
    if (cp == 0x0623u || cp == 0x0625u || cp == 0x0622u || cp == 0x0671u) return 0x0627u; /* Alef */
    if (cp == 0x0649u || cp == 0x0626u) return 0x064Au; /* Ya */
    if (cp == 0x0629u) return 0x0647u; /* Ta Marbuta -> Ha */
    if (cp == 0x0624u) return 0x0648u; /* Waw-Hamza -> Waw */
    return cp;
}

static bool ctrl_is_utf8_word_sep(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' ||
           cp == '.' || cp == ',' || cp == '!' || cp == '?' ||
           cp == ':' || cp == ';' || cp == '(' || cp == ')' ||
           cp == '[' || cp == ']' || cp == '"' || cp == '\'' ||
           cp == 0x060Cu || cp == 0x061Bu || cp == 0x061Fu ||
           cp == 0x00ABu || cp == 0x00BBu || cp == 0xFD3Eu || cp == 0xFD3Fu;
}

/* Check if normalized text contains needle as a standalone token or phrase */
static bool ctrl_contains_word_utf8(const char *hay, size_t hay_len, const char *needle) {
    const size_t nlen = strlen(needle);
    if (nlen == 0u || nlen > hay_len) return false;
    size_t pos = 0u;
    while (pos + nlen <= hay_len) {
        const char *hit = strstr(hay + pos, needle);
        if (!hit) return false;
        const size_t off = (size_t)(hit - hay);
        const bool left_ok = (off == 0u) || (hay[off - 1u] == ' ');
        const bool right_ok = (off + nlen == hay_len) || (hay[off + nlen] == ' ');
        if (left_ok && right_ok) return true;
        pos = off + 1u;
    }
    return false;
}

/* =========================================================================
 * 3. Mandatory Sacred Quran & Uthmani Guardrail (100% Bypass)
 * ========================================================================= */

static bool ctrl_quran_check_window(const char *norm_buf, size_t n_pos,
                                    const char *strip_buf, size_t s_pos) {
    /* Pass 2: Canonical Sacred Quran phrases (aligned with Harmony ArabicAsrItn guard) */
    static const char *const k_quran_phrases[] = {
        "\xD8\xA8\xD8\xB3\xD9\x85 \xD8\xA7\xD9\x84\xD9\x84\xD9\x87 \xD8\xA7\xD9\x84\xD8\xB1\xD8\xAD\xD9\x85\xD9\x86 \xD8\xA7\xD9\x84\xD8\xB1\xD8\xAD\xD9\x8A\xD9\x85", /* بسم الله الرحمن الرحيم */
        "\xD8\xA7\xD8\xB9\xD9\x88\xD8\xB0 \xD8\xA8\xD8\xA7\xD9\x84\xD9\x84\xD9\x87 \xD9\x85\xD9\x86 \xD8\xA7\xD9\x84\xD8\xB4\xD9\x8A\xD8\xB7\xD8\xA7\xD9\x86 \xD8\xA7\xD9\x84\xD8\xB1\xD8\xAC\xD9\x8A\xD9\x85", /* اعوذ بالله من الشيطان الرجيم */
        "\xD8\xB5\xD8\xAF\xD9\x82 \xD8\xA7\xD9\x84\xD9\x84\xD9\x87 \xD8\xA7\xD9\x84\xD8\xB9\xD8\xB8\xD9\x8A\xD9\x85", /* صدق الله العظيم */
        "\xD9\x82\xD8\xA7\xD9\x84 \xD8\xAA\xD8\xB9\xD8\xA7\xD9\x84\xD9\x8A", /* قال تعالي */
        "\xD9\x82\xD9\x88\xD9\x84\xD9\x87 \xD8\xAA\xD8\xB9\xD8\xA7\xD9\x84\xD9\x8A", /* قوله تعالي */
        "\xD9\x82\xD8\xA7\xD9\x84 \xD8\xA7\xD9\x84\xD9\x84\xD9\x87 \xD8\xAA\xD8\xB9\xD8\xA7\xD9\x84\xD9\x8A", /* قال الله تعالي */
        "\xD8\xA7\xD9\x84\xD9\x82\xD8\xB1\xD8\xA7\xD9\x86 \xD8\xA7\xD9\x84\xD9\x83\xD8\xB1\xD9\x8A\xD9\x85", /* القران الكريم */
        "\xD9\x82\xD9\x84 \xD9\x87\xD9\x88 \xD8\xA7\xD9\x84\xD9\x84\xD9\x87 \xD8\xA7\xD8\xAD\xD8\xAF", /* قل هو الله احد */
        "\xD8\xA7\xD9\x84\xD8\xAD\xD9\x85\xD8\xAF \xD9\x84\xD9\x84\xD9\x87 \xD8\xB1\xD8\xA8 \xD8\xA7\xD9\x84\xD8\xB9\xD8\xA7\xD9\x84\xD9\x85\xD9\x8A\xD9\x86", /* الحمد لله رب العالمين */
        "\xD8\xA7\xD9\x84\xD9\x84\xD9\x87 \xD9\x84\xD8\xA7 \xD8\xA7\xD9\x84\xD9\x87 \xD8\xA7\xD9\x84\xD8\xA7 \xD9\x87\xD9\x88 \xD8\xA7\xD9\x84\xD8\xAD\xD9\x8A \xD8\xA7\xD9\x84\xD9\x82\xD9\x8A\xD9\x88\xD9\x85" /* الله لا اله الا هو الحي القيوم */
    };
    if (n_pos > 0u) {
        for (size_t i = 0u; i < sizeof(k_quran_phrases) / sizeof(k_quran_phrases[0]); ++i) {
            if (strstr(norm_buf, k_quran_phrases[i]) != NULL) return true;
        }
    }

    /* Pass 3: Sacred Quran context words (checked on un-folded strip_buf so "آية"
     * never collides with spoken Egyptian "إيه") */
    static const char *const k_quran_words[] = {
        "\xD8\xB3\xD9\x88\xD8\xB1\xD8\xA9", /* سورة */
        "\xD8\xA7\xD9\x84\xD8\xB3\xD9\x88\xD8\xB1\xD8\xA9", /* السورة */
        "\xD8\xA2\xD9\x8A\xD8\xA9", /* آية */
        "\xD8\xA7\xD9\x84\xD8\xA2\xD9\x8A\xD8\xA9", /* الآية */
        "\xD8\xA2\xD9\x8A\xD8\xA7\xD8\xAA", /* آيات */
        "\xD8\xA7\xD9\x84\xD8\xA2\xD9\x8A\xD8\xA7\xD8\xAA", /* الآيات */
        "\xD8\xA7\xD9\x84\xD9\x82\xD8\xB1\xD8\xA2\xD9\x86", /* القرآن */
        "\xD8\xA7\xD9\x84\xD9\x85\xD8\xB5\xD8\xAD\xD9\x81"  /* المصحف */
    };
    if (s_pos > 0u) {
        for (size_t i = 0u; i < sizeof(k_quran_words) / sizeof(k_quran_words[0]); ++i) {
            if (ctrl_contains_word_utf8(strip_buf, s_pos, k_quran_words[i])) return true;
        }
    }
    return false;
}

static size_t ctrl_slide_window(char *buf, size_t len, size_t keep_max) {
    if (len <= keep_max) return len;
    size_t cut = len - keep_max;
    /* Advance to the next word boundary so overlap never splits a UTF-8 char or word */
    while (cut < len && buf[cut] != ' ') cut++;
    if (cut < len && buf[cut] == ' ') cut++;
    if (cut >= len) return 0u;
    const size_t rem = len - cut;
    memmove(buf, buf + cut, rem);
    return rem;
}

bool q4_ar_tts_is_sacred_quran(const char *utf8_text, size_t len) {
    if (!utf8_text || len == 0u) return false;

    /* Zero-alloc sliding-window full-length scan: Pass 1 checks every codepoint directly;
     * Pass 2/3 flush with 128 B word-aligned overlap whenever norm_buf/strip_buf fills so
     * arbitrarily long plain-script inputs (> 1023 B) never miss Quranic phrases/words. */
    char norm_buf[1024];
    char strip_buf[1024];
    size_t n_pos = 0u;
    size_t s_pos = 0u;
    bool prev_space_n = true;
    bool prev_space_s = true;

    size_t pos = 0u;
    while (pos < len) {
        uint32_t cp = 0u;
        const size_t adv = ctrl_utf8_decode(utf8_text + pos, len - pos, &cp);
        if (adv == 0u) break;
        pos += adv;

        /* Uthmani marks: dagger alef (0670), alef wasla (0671), maddah above (0653),
         * Quranic annotation/pause marks (06D6..06ED), ornate parentheses (FD3E..FD3F),
         * Quranic presentation ligatures (FDF0..FDFD). */
        if (cp == 0x0670u || cp == 0x0671u || cp == 0x0653u ||
            (cp >= 0x06D6u && cp <= 0x06EDu) ||
            cp == 0xFD3Eu || cp == 0xFD3Fu ||
            (cp >= 0xFDF0u && cp <= 0xFDFDu)) {
            return true;
        }

        if (ctrl_is_ar_diacritic_or_tatweel(cp)) continue;

        if (ctrl_is_utf8_word_sep(cp)) {
            if (n_pos >= sizeof(norm_buf) - 64u || s_pos >= sizeof(strip_buf) - 64u) {
                while (n_pos > 0u && norm_buf[n_pos - 1u] == ' ') n_pos--;
                while (s_pos > 0u && strip_buf[s_pos - 1u] == ' ') s_pos--;
                norm_buf[n_pos]  = '\0';
                strip_buf[s_pos] = '\0';
                if (ctrl_quran_check_window(norm_buf, n_pos, strip_buf, s_pos)) return true;
                n_pos = ctrl_slide_window(norm_buf, n_pos, 128u);
                s_pos = ctrl_slide_window(strip_buf, s_pos, 128u);
                prev_space_n = (n_pos == 0u);
                prev_space_s = (s_pos == 0u);
            }
            if (!prev_space_n && n_pos + 1u < sizeof(norm_buf)) {
                norm_buf[n_pos++] = ' ';
                prev_space_n = true;
            }
            if (!prev_space_s && s_pos + 1u < sizeof(strip_buf)) {
                strip_buf[s_pos++] = ' ';
                prev_space_s = true;
            }
            continue;
        }

        char enc[4];
        const size_t sb = ctrl_utf8_encode(cp, enc);
        if (s_pos + sb + 1u >= sizeof(strip_buf)) {
            while (n_pos > 0u && norm_buf[n_pos - 1u] == ' ') n_pos--;
            while (s_pos > 0u && strip_buf[s_pos - 1u] == ' ') s_pos--;
            norm_buf[n_pos]  = '\0';
            strip_buf[s_pos] = '\0';
            if (ctrl_quran_check_window(norm_buf, n_pos, strip_buf, s_pos)) return true;
            n_pos = ctrl_slide_window(norm_buf, n_pos, 128u);
            s_pos = ctrl_slide_window(strip_buf, s_pos, 128u);
            prev_space_n = (n_pos == 0u);
            prev_space_s = (s_pos == 0u);
        }
        if (s_pos + sb < sizeof(strip_buf)) {
            memcpy(strip_buf + s_pos, enc, sb);
            s_pos += sb;
            prev_space_s = false;
        }

        const uint32_t ncp = ctrl_norm_ar_cp(cp);
        const size_t nb = ctrl_utf8_encode(ncp, enc);
        if (n_pos + nb + 1u >= sizeof(norm_buf)) {
            while (n_pos > 0u && norm_buf[n_pos - 1u] == ' ') n_pos--;
            while (s_pos > 0u && strip_buf[s_pos - 1u] == ' ') s_pos--;
            norm_buf[n_pos]  = '\0';
            strip_buf[s_pos] = '\0';
            if (ctrl_quran_check_window(norm_buf, n_pos, strip_buf, s_pos)) return true;
            n_pos = ctrl_slide_window(norm_buf, n_pos, 128u);
            s_pos = ctrl_slide_window(strip_buf, s_pos, 128u);
            prev_space_n = (n_pos == 0u);
            prev_space_s = (s_pos == 0u);
        }
        if (n_pos + nb < sizeof(norm_buf)) {
            memcpy(norm_buf + n_pos, enc, nb);
            n_pos += nb;
            prev_space_n = false;
        }
    }
    while (n_pos > 0u && norm_buf[n_pos - 1u] == ' ') n_pos--;
    while (s_pos > 0u && strip_buf[s_pos - 1u] == ' ') s_pos--;
    norm_buf[n_pos]  = '\0';
    strip_buf[s_pos] = '\0';

    return ctrl_quran_check_window(norm_buf, n_pos, strip_buf, s_pos);
}

/* =========================================================================
 * 4. Careful-Number 8-Category Span Detector (Aligned with ArabicAsrItn)
 * ========================================================================= */

static int ctrl_digit_val(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return (int)(cp - '0');
    if (cp >= 0x0660u && cp <= 0x0669u) return (int)(cp - 0x0660u); /* Arabic-Indic */
    if (cp >= 0x06F0u && cp <= 0x06F9u) return (int)(cp - 0x06F0u); /* Extended Arabic-Indic */
    return -1;
}

static bool ctrl_has_currency_context(const char *s, size_t len) {
    static const char *const k_curr[] = {
        "SAR", "AED", "EGP", "USD", "EUR", "KWD", "QAR", "BHD", "OMR", "JOD",
        "$", "\xE2\x82\xAC", "\xC2\xA3",
        "\xD8\xB1\xD9\x8A\xD8\xA7\xD9\x84",         /* ريال */
        "\xD8\xAF\xD8\xB1\xD9\x87\xD9\x85",         /* درهم */
        "\xD8\xAC\xD9\x86\xD9\x8A\xD9\x87",         /* جنيه */
        "\xD8\xAF\xD9\x88\xD9\x84\xD8\xA7\xD8\xB1", /* دولار */
        "\xD8\xAF\xD9\x8A\xD9\x86\xD8\xA7\xD8\xB1", /* دينار */
        "\xD9\x87\xD9\x84\xD9\x84",                 /* هلل / هللة */
        "\xD9\x81\xD9\x84\xD8\xB3",                 /* فلس */
        "\xD9\x82\xD8\xB1\xD8\xB4"                  /* قرش */
    };
    for (size_t i = 0u; i < sizeof(k_curr) / sizeof(k_curr[0]); ++i) {
        const size_t clen = strlen(k_curr[i]);
        if (clen > len) continue;
        if (strstr(s, k_curr[i]) != NULL) return true;
    }
    return false;
}

static bool ctrl_has_otp_context(const char *s) {
    static const char *const k_otp[] = {
        "OTP", "otp", "PIN", "pin",
        "\xD8\xB1\xD9\x85\xD8\xB2",                 /* رمز */
        "\xD8\xA7\xD9\x84\xD8\xAA\xD8\xAD\xD9\x82\xD9\x82", /* التحقق */
        "\xD9\x83\xD9\x88\xD8\xAF"                  /* كود */
    };
    for (size_t i = 0u; i < sizeof(k_otp) / sizeof(k_otp[0]); ++i) {
        if (strstr(s, k_otp[i]) != NULL) return true;
    }
    return false;
}

uint32_t q4_ar_tts_detect_num_spans(const char *utf8_text, size_t len) {
    if (!utf8_text || len == 0u) return Q4_AR_NUM_SPAN_NONE;
    if (q4_ar_tts_is_sacred_quran(utf8_text, len)) return Q4_AR_NUM_SPAN_NONE;

    /* Fold Arabic-Indic / Extended digits -> ASCII into a bounded working copy for fast token scan */
    char folded[2048];
    size_t flen = 0u;
    size_t pos = 0u;
    while (pos < len && flen + 4u < sizeof(folded)) {
        uint32_t cp = 0u;
        const size_t adv = ctrl_utf8_decode(utf8_text + pos, len - pos, &cp);
        if (adv == 0u) break;
        pos += adv;
        const int dv = ctrl_digit_val(cp);
        if (dv >= 0) {
            folded[flen++] = (char)('0' + dv);
        } else if (cp == 0x066Bu) {
            folded[flen++] = '.';
        } else {
            const size_t nb = ctrl_utf8_encode(cp, folded + flen);
            flen += nb;
        }
    }
    folded[flen] = '\0';

    uint32_t mask = Q4_AR_NUM_SPAN_NONE;
    const bool has_curr = ctrl_has_currency_context(folded, flen);
    const bool has_otp  = ctrl_has_otp_context(folded);

    /* Scan whitespace-delimited tokens */
    size_t i = 0u;
    while (i < flen) {
        while (i < flen && (folded[i] == ' ' || folded[i] == '\t' || folded[i] == '\n' || folded[i] == '\r')) {
            i++;
        }
        if (i >= flen) break;
        size_t t0 = i;
        while (i < flen && folded[i] != ' ' && folded[i] != '\t' && folded[i] != '\n' && folded[i] != '\r') {
            i++;
        }
        size_t t1 = i;
        /* Trim outer punctuation (keep leading '+' for E.164 phone and internal '.', ':', '/', '-', '@') */
        while (t0 < t1 && (folded[t0] == '(' || folded[t0] == '[' || folded[t0] == '"' ||
                           folded[t0] == '\'' || folded[t0] == '<')) {
            t0++;
        }
        while (t1 > t0 && (folded[t1 - 1u] == '.' || folded[t1 - 1u] == ',' || folded[t1 - 1u] == '!' ||
                           folded[t1 - 1u] == '?' || folded[t1 - 1u] == ')' || folded[t1 - 1u] == ']' ||
                           folded[t1 - 1u] == '"' || folded[t1 - 1u] == '\'' || folded[t1 - 1u] == ';' ||
                           folded[t1 - 1u] == ':')) {
            t1--;
        }
        if (t0 >= t1) continue;
        const char *tok = folded + t0;
        const size_t tlen = t1 - t0;

        /* Skip inline expressive tags like <laugh> or [laughs] */
        if ((tok[0] == '<' && tok[tlen - 1u] == '>') || (tok[0] == '[' && tok[tlen - 1u] == ']')) {
            continue;
        }

        /* 1. Email: local@domain.tld */
        const char *at = (const char *)memchr(tok, '@', tlen);
        if (at && at > tok && (size_t)(at - tok) + 3u < tlen) {
            const char *dot = (const char *)memchr(at + 1, '.', tlen - (size_t)(at - tok) - 1u);
            if (dot && dot > at + 1 && (size_t)(dot - tok) + 2u < tlen) {
                mask |= Q4_AR_NUM_SPAN_EMAIL;
                continue;
            }
        }

        /* Count digits, ASCII letters, and structural separators */
        uint32_t n_dig = 0u, n_alpha = 0u, n_colon = 0u, n_slash = 0u, n_dash = 0u, n_dot = 0u;
        bool has_plus = (tok[0] == '+');
        char digs[32];
        size_t dpos = 0u;
        for (size_t k = 0u; k < tlen; ++k) {
            const unsigned char c = (unsigned char)tok[k];
            if (isdigit(c)) {
                n_dig++;
                if (dpos + 1u < sizeof(digs)) digs[dpos++] = (char)c;
            } else if (isalpha(c)) {
                n_alpha++;
            } else if (c == ':') {
                n_colon++;
            } else if (c == '/') {
                n_slash++;
            } else if (c == '-') {
                n_dash++;
            } else if (c == '.') {
                n_dot++;
            }
        }
        digs[dpos] = '\0';
        if (n_dig == 0u) continue;

        /* 2. Time: HH:MM or HH:MM:SS */
        if ((n_colon == 1u || n_colon == 2u) && n_alpha == 0u && n_dig >= 3u && n_dig <= 6u) {
            mask |= Q4_AR_NUM_SPAN_TIME;
            continue;
        }

        /* 3. Date: YYYY-MM-DD, DD/MM/YYYY, YYYY/MM/DD */
        if (((n_dash == 2u || n_slash == 2u) && n_alpha == 0u && n_dig >= 6u && n_dig <= 8u)) {
            mask |= Q4_AR_NUM_SPAN_DATE;
            continue;
        }

        /* 4. Order ID: alphanumeric code mixing ASCII letters + >=2 digits (e.g. ORD-94A2, INV2048) */
        if (n_alpha >= 1u && n_dig >= 2u && !has_plus) {
            mask |= Q4_AR_NUM_SPAN_ORDER_ID;
            continue;
        }

        /* 5. Phone: E.164 (+966/+971/+20/+962/+965/+974/+973/+968) or local 9-12 digit mobile/landline */
        if (n_alpha == 0u &&
            ((has_plus && n_dig >= 10u && n_dig <= 15u) ||
             (!has_plus && n_dot == 0u && n_dig >= 9u && n_dig <= 12u &&
              (strncmp(digs, "05", 2) == 0 || strncmp(digs, "01", 2) == 0 ||
               strncmp(digs, "02", 2) == 0 || strncmp(digs, "03", 2) == 0 ||
               strncmp(digs, "07", 2) == 0 || strncmp(digs, "966", 3) == 0 ||
               strncmp(digs, "971", 3) == 0 || strncmp(digs, "201", 3) == 0)))) {
            mask |= Q4_AR_NUM_SPAN_PHONE;
            continue;
        }

        /* 6. Digits / OTP: 4-8 digits in OTP/code context or dash-grouped digits like 482-910 */
        if (n_alpha == 0u && n_dot == 0u &&
            ((has_otp && n_dig >= 4u && n_dig <= 8u) ||
             (n_dash >= 1u && n_dig >= 4u && n_dig <= 8u))) {
            mask |= Q4_AR_NUM_SPAN_DIGITS;
            continue;
        }

        /* 7. Money: numeric token when currency symbol/unit is present */
        if (has_curr && n_alpha == 0u) {
            mask |= Q4_AR_NUM_SPAN_MONEY;
        }

        /* 8. General numeric value (cardinal / decimal / percentage) */
        if (n_alpha == 0u) {
            mask |= Q4_AR_NUM_SPAN_NUMBER;
        }
    }

    return mask;
}

/* =========================================================================
 * 5. Ordered 3-Axis Control-Token Parser & Canonical Formatter
 * ========================================================================= */

int q4_ar_tts_ctrl_parse(const char *utf8_in,
                         bool auto_detect_num,
                         q4_ar_tts_ctrl_t *out_ctrl,
                         char *out_body,
                         size_t body_cap,
                         size_t *out_body_len) {
    if (!utf8_in || !out_ctrl) return Q4_AR_CTRL_ERR_ARG;

    memset(out_ctrl, 0, sizeof(*out_ctrl));
    out_ctrl->dialect = Q4_AR_DIALECT_MSA;
    out_ctrl->emotion = Q4_AR_EMOTION_NEUTRAL;

    const char *p = utf8_in;
    /* Strip leading whitespace only before inspecting control tokens; preserve body verbatim! */
    const char *scan = p;
    while (*scan == ' ' || *scan == '\t') scan++;

    /* Parse up to 8 leading `<|ar_*|>` tokens (rejecting malformed or non-ar tags like `<laugh>`). */
    while (strncmp(scan, "<|ar_", 5) == 0) {
        const char *end = strstr(scan + 5, "|>");
        if (!end || (size_t)(end - scan) > 32u) break;

        const char *tag = scan + 2; /* starts at "ar_..." */
        const size_t tlen = (size_t)(end - tag);

        if (tlen > 5u && strncmp(tag, "ar_d:", 5) == 0) {
            q4_ar_dialect_t d = Q4_AR_DIALECT_MSA;
            if (q4_ar_dialect_from_str(tag + 5, tlen - 5u, &d)) {
                out_ctrl->dialect = d;
                out_ctrl->explicit_dialect = true;
            }
            out_ctrl->stripped_token_count++;
            scan = end + 2;
            while (*scan == ' ' || *scan == '\t') scan++;
            continue;
        }
        if (tlen == 8u && ctrl_ascii_ieq(tag, tlen, "ar_s:num")) {
            out_ctrl->careful_num = true;
            out_ctrl->explicit_num = true;
            out_ctrl->stripped_token_count++;
            scan = end + 2;
            while (*scan == ' ' || *scan == '\t') scan++;
            continue;
        }
        if (tlen > 5u && strncmp(tag, "ar_e:", 5) == 0) {
            q4_ar_emotion_t e = Q4_AR_EMOTION_NEUTRAL;
            if (q4_ar_emotion_from_str(tag + 5, tlen - 5u, &e)) {
                out_ctrl->emotion = e;
                out_ctrl->explicit_emotion = true;
            }
            out_ctrl->stripped_token_count++;
            scan = end + 2;
            while (*scan == ' ' || *scan == '\t') scan++;
            continue;
        }
        /* Unknown `<|ar_*|>` token: stop parsing so we don't corrupt unknown markup */
        break;
    }

    const char *body = (out_ctrl->stripped_token_count > 0u) ? scan : utf8_in;
    const size_t blen = strlen(body);

    /* Mandatory Sacred Quran Hard Bypass: suppress ALL control tokens unconditionally */
    if (q4_ar_tts_is_sacred_quran(body, blen)) {
        out_ctrl->sacred_quran_bypass = true;
        out_ctrl->dialect             = Q4_AR_DIALECT_MSA;
        out_ctrl->emotion             = Q4_AR_EMOTION_NEUTRAL;
        out_ctrl->careful_num         = false;
        out_ctrl->detected_num_mask   = Q4_AR_NUM_SPAN_NONE;
    } else {
        out_ctrl->detected_num_mask = q4_ar_tts_detect_num_spans(body, blen);
        if (auto_detect_num && out_ctrl->detected_num_mask != Q4_AR_NUM_SPAN_NONE) {
            out_ctrl->careful_num = true;
        }
    }

    if (out_body_len) *out_body_len = blen;
    if (out_body) {
        if (body_cap <= blen) return Q4_AR_CTRL_ERR_SMALL;
        memcpy(out_body, body, blen + 1u);
    }
    return Q4_AR_CTRL_OK;
}

int q4_ar_tts_ctrl_format(const q4_ar_tts_ctrl_t *ctrl,
                          const char *body_utf8,
                          bool emit_defaults,
                          char *out_buf,
                          size_t out_cap,
                          size_t *out_len) {
    if (!ctrl || !body_utf8 || !out_buf || out_cap == 0u) return Q4_AR_CTRL_ERR_ARG;

    const size_t blen = strlen(body_utf8);
    /* Double-enforce Sacred Quran bypass even if caller forgot to call parse() first */
    const bool bypass = ctrl->sacred_quran_bypass || q4_ar_tts_is_sacred_quran(body_utf8, blen);

    size_t pos = 0u;
    if (!bypass) {
        /* Axis 1: Dialect */
        if (emit_defaults || ctrl->dialect != Q4_AR_DIALECT_MSA) {
            const int n = snprintf(out_buf + pos, out_cap - pos, "<|ar_d:%s|>",
                                   q4_ar_dialect_name(ctrl->dialect));
            if (n < 0 || (size_t)n >= out_cap - pos) return Q4_AR_CTRL_ERR_SMALL;
            pos += (size_t)n;
        }
        /* Axis 2: Careful-Number Style */
        if (ctrl->careful_num) {
            const int n = snprintf(out_buf + pos, out_cap - pos, "<|ar_s:num|>");
            if (n < 0 || (size_t)n >= out_cap - pos) return Q4_AR_CTRL_ERR_SMALL;
            pos += (size_t)n;
        }
        /* Axis 3: Emotion */
        if (emit_defaults || ctrl->emotion != Q4_AR_EMOTION_NEUTRAL) {
            const int n = snprintf(out_buf + pos, out_cap - pos, "<|ar_e:%s|>",
                                   q4_ar_emotion_name(ctrl->emotion));
            if (n < 0 || (size_t)n >= out_cap - pos) return Q4_AR_CTRL_ERR_SMALL;
            pos += (size_t)n;
        }
    }

    if (pos + blen >= out_cap) return Q4_AR_CTRL_ERR_SMALL;
    memcpy(out_buf + pos, body_utf8, blen + 1u);
    pos += blen;
    if (out_len) *out_len = pos;
    return Q4_AR_CTRL_OK;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
