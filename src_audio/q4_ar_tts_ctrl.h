/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_ar_tts_ctrl.h — Clean-Room Ordered 3-Axis Arabic Expressive TTS Control-Token
 *                    Parser, Auto-Number Detector & Sacred Quran Bypass Guard
 *
 * Implements Harmony's canonical commercial-safe (Apache-2.0) 3-axis control-token
 * wire format for multi-dialect expressive Arabic TTS backends:
 *
 *     utterance   := sacred_quran_text                 (* HARD BYPASS: 0 control tokens *)
 *                  | [dialect_tok] [num_tok] [emotion_tok] body_text ;
 *     dialect_tok := "<|ar_d:" ("msa"|"gulf"|"uae"|"ksa"|"najdi"|"hijazi"|"khaliji"
 *                              |"lev"|"leb"|"syr"|"pal"|"egy"|"yem"|"mag") "|>" ;
 *     num_tok     := "<|ar_s:num|>" ;
 *     emotion_tok := "<|ar_e:" ("neutral"|"elation"|"anger"|"sadness"|"surprise"
 *                              |"affection"|"awe"|"contentment") "|>" ;
 *
 * Invariants:
 *   1. Pure ISO C11, zero external dependencies, zero dynamic allocations.
 *   2. 100% Sacred Quran Guardrail: any Uthmani/Quranic verse or Surah/Ayah citation
 *      unconditionally strips ALL `<|ar_*|>` tokens and preserves UTF-8 body verbatim.
 *   3. Strictly disjoint from Supertonic-3 `<laugh>`/`<sigh>` and Audar `[laughs]`
 *      inline vocalization tags (never strips or alters them).
 *   4. Careful-number auto-trigger (`<|ar_s:num|>`) aligns with all 8 Arabic ITN span
 *      categories (`number`, `digits`, `phone`, `money`, `time`, `date`, `email`, `order_id`).
 */

#ifndef Q4_AR_TTS_CTRL_H
#define Q4_AR_TTS_CTRL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes */
#define Q4_AR_CTRL_OK           0
#define Q4_AR_CTRL_ERR_ARG     -1
#define Q4_AR_CTRL_ERR_SMALL   -2

/* Axis 1: Arabic dialect (13 regional dialects + MSA default = 14) */
typedef enum q4_ar_dialect_e {
    Q4_AR_DIALECT_MSA     = 0,  /* Modern Standard Arabic (default) */
    Q4_AR_DIALECT_GULF    = 1,  /* Macro Gulf / Khaleeji */
    Q4_AR_DIALECT_UAE     = 2,  /* Emirati */
    Q4_AR_DIALECT_KSA     = 3,  /* Saudi general */
    Q4_AR_DIALECT_NAJDI   = 4,  /* Saudi Najdi */
    Q4_AR_DIALECT_HIJAZI  = 5,  /* Saudi Hijazi */
    Q4_AR_DIALECT_KHALIJI = 6,  /* Khaliji / Kuwaiti / Bahraini / Qatari */
    Q4_AR_DIALECT_LEV     = 7,  /* Macro Levantine */
    Q4_AR_DIALECT_LEB     = 8,  /* Lebanese */
    Q4_AR_DIALECT_SYR     = 9,  /* Syrian */
    Q4_AR_DIALECT_PAL     = 10, /* Palestinian / Jordanian */
    Q4_AR_DIALECT_EGY     = 11, /* Egyptian */
    Q4_AR_DIALECT_YEM     = 12, /* Yemeni */
    Q4_AR_DIALECT_MAG     = 13, /* Maghrebi */
    Q4_AR_DIALECT_COUNT   = 14
} q4_ar_dialect_t;

/* Axis 2: Careful-number span category bitmask (8 ITN categories) */
#define Q4_AR_NUM_SPAN_NONE     0u
#define Q4_AR_NUM_SPAN_NUMBER   (1u << 0) /* Cardinals, decimals, percentages */
#define Q4_AR_NUM_SPAN_DIGITS   (1u << 1) /* Digit runs / OTP verification codes */
#define Q4_AR_NUM_SPAN_PHONE    (1u << 2) /* SA/AE/EG/JO local or E.164 +966/+971/+20/+962 */
#define Q4_AR_NUM_SPAN_MONEY    (1u << 3) /* SAR/AED/EGP/USD + Arabic currency units */
#define Q4_AR_NUM_SPAN_TIME     (1u << 4) /* HH:MM / Arabic clock expressions */
#define Q4_AR_NUM_SPAN_DATE     (1u << 5) /* YYYY-MM-DD / DD/MM/YYYY / Hijri AH */
#define Q4_AR_NUM_SPAN_EMAIL    (1u << 6) /* user@domain.tld */
#define Q4_AR_NUM_SPAN_ORDER_ID (1u << 7) /* Alphanumeric order/reference codes (e.g. ORD-94A2) */

/* Axis 3: Expressive emotion (7 emotions + neutral default = 8) */
typedef enum q4_ar_emotion_e {
    Q4_AR_EMOTION_NEUTRAL     = 0,
    Q4_AR_EMOTION_ELATION     = 1,
    Q4_AR_EMOTION_ANGER       = 2,
    Q4_AR_EMOTION_SADNESS     = 3,
    Q4_AR_EMOTION_SURPRISE    = 4,
    Q4_AR_EMOTION_AFFECTION   = 5,
    Q4_AR_EMOTION_AWE         = 6, /* Non-Quranic literary/nature awe only */
    Q4_AR_EMOTION_CONTENTMENT = 7,
    Q4_AR_EMOTION_COUNT       = 8
} q4_ar_emotion_t;

typedef struct q4_ar_tts_ctrl_s {
    q4_ar_dialect_t dialect;
    q4_ar_emotion_t emotion;
    bool            careful_num;          /* Axis 2 active (explicit or auto-detected) */
    bool            explicit_dialect;     /* Input had an explicit <|ar_d:*|> prefix */
    bool            explicit_num;         /* Input had an explicit <|ar_s:num|> prefix */
    bool            explicit_emotion;     /* Input had an explicit <|ar_e:*|> prefix */
    bool            sacred_quran_bypass;  /* True -> ALL control tokens stripped & suppressed */
    uint32_t        detected_num_mask;    /* Bitmask of Q4_AR_NUM_SPAN_* categories found in body */
    uint32_t        stripped_token_count; /* Number of leading <|ar_*|> tokens parsed/stripped */
} q4_ar_tts_ctrl_t;

/* Lookup helpers (case-insensitive ASCII matching; unknown -> false). */
const char *q4_ar_dialect_name(q4_ar_dialect_t d);
const char *q4_ar_emotion_name(q4_ar_emotion_t e);
bool        q4_ar_dialect_from_str(const char *s, size_t len, q4_ar_dialect_t *out);
bool        q4_ar_emotion_from_str(const char *s, size_t len, q4_ar_emotion_t *out);

/* Sacred Quran & Uthmani text detector (100% hard bypass guard).
 * Returns true for Uthmani codepoints (U+0670/U+0671/U+0653/U+06D6..U+06ED/
 * U+FD3E..U+FD3F/U+FDF0..U+FDFD), Quranic citation phrases, or Surah/Ayah context. */
bool        q4_ar_tts_is_sacred_quran(const char *utf8_text, size_t len);

/* Detect which of the 8 ArabicAsrItn careful-number span categories occur in utf8_text.
 * Returns bitmask of Q4_AR_NUM_SPAN_* (0 if none or if Sacred Quran bypass triggers). */
uint32_t    q4_ar_tts_detect_num_spans(const char *utf8_text, size_t len);

/* Parse leading `<|ar_d:*|>`, `<|ar_s:num|>`, `<|ar_e:*|>` tokens (tolerant of
 * out-of-order inputs, deduplicating safely), run Sacred Quran bypass + optional
 * auto-number detection (`auto_detect_num`), and copy clean UTF-8 body into `out_body`.
 * Inline vocalizations like `<laugh>` or `[laughs]` inside body are preserved verbatim. */
int         q4_ar_tts_ctrl_parse(const char *utf8_in,
                                 bool auto_detect_num,
                                 q4_ar_tts_ctrl_t *out_ctrl,
                                 char *out_body,
                                 size_t body_cap,
                                 size_t *out_body_len);

/* Format canonical ordered 3-axis utterance `<|ar_d:D|>[<|ar_s:num|>]<|ar_e:E|>body`
 * into `out_buf`.
 *   - If `q4_ar_tts_is_sacred_quran(body)` is true (or `ctrl->sacred_quran_bypass` is set),
 *     emits ZERO control tokens and copies `body` 100% verbatim!
 *   - If `emit_defaults` is false, omits `<|ar_d:msa|>` and `<|ar_e:neutral|>` when default.
 *   - Always enforces strict canonical ordering: Axis 1 (dialect) -> Axis 2 (num) -> Axis 3 (emotion). */
int         q4_ar_tts_ctrl_format(const q4_ar_tts_ctrl_t *ctrl,
                                  const char *body_utf8,
                                  bool emit_defaults,
                                  char *out_buf,
                                  size_t out_cap,
                                  size_t *out_len);

#ifdef __cplusplus
}
#endif

#endif /* Q4_AR_TTS_CTRL_H */
