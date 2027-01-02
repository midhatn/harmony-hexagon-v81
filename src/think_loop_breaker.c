/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * think_loop_breaker.c - Qwen4 <think>...</think> Reasoning Loop-Breaker
 */
#include "think_loop_breaker.h"

#include <string.h>

void q4_tlb_init(q4_think_loop_breaker_t *lb,
                 int32_t think_end_id,
                 bool start_in_think,
                 bool enabled) {
    if (!lb) return;
    memset(lb, 0, sizeof(*lb));
    lb->think_end_id = think_end_id;
    lb->enabled      = enabled;
    lb->in_think     = start_in_think;
}

void q4_tlb_reset(q4_think_loop_breaker_t *lb, bool start_in_think) {
    if (!lb) return;
    int32_t te = lb->think_end_id;
    bool    en = lb->enabled;
    q4_tlb_init(lb, te, start_in_think, en);
}

static bool tlb_check_periodic_cycle(const int32_t *w, uint32_t n, uint32_t *out_period) {
    if (n < Q4_TLB_MIN_PERIOD * Q4_TLB_MIN_CYCLES) return false;
    uint32_t max_p = n / Q4_TLB_MIN_CYCLES;
    if (max_p > Q4_TLB_MAX_PERIOD) max_p = Q4_TLB_MAX_PERIOD;
    for (uint32_t p = Q4_TLB_MIN_PERIOD; p <= max_p; p++) {
        const int32_t *c0 = w + (n - p);
        bool all_match = true;
        for (uint32_t k = 1u; k < Q4_TLB_MIN_CYCLES; k++) {
            const int32_t *ck = w + (n - (k + 1u) * p);
            if (ck[0] != c0[0] || ck[p - 1u] != c0[p - 1u] ||
                memcmp(ck, c0, (size_t)p * sizeof(int32_t)) != 0) {
                all_match = false;
                break;
            }
        }
        if (all_match) {
            if (out_period) *out_period = p;
            return true;
        }
    }
    return false;
}

static bool tlb_check_gram_stagnation(const int32_t *w, uint32_t n) {
    const uint32_t gram = Q4_TLB_STAGNATION_GRAM;
    if (n < Q4_TLB_STAGNATION_MIN_TOK || n < 3u * gram) return false;
    const uint32_t win_start = (n > 384u) ? (n - 384u) : 0u;
    const int32_t *tail      = w + (n - gram);
    /* Count non-overlapping prior occurrences of the trailing 32-gram (need >= 2 prior => >= 3 total). */
    uint32_t prior_hits = 0u;
    const uint32_t limit = n - 2u * gram;
    uint32_t j = win_start;
    while (j <= limit) {
        if (w[j] == tail[0] && w[j + gram - 1u] == tail[gram - 1u] &&
            memcmp(w + j, tail, (size_t)gram * sizeof(int32_t)) == 0) {
            prior_hits++;
            if (prior_hits >= 2u) return true;
            j += gram; /* Non-overlapping step */
        } else {
            j++;
        }
    }
    return false;
}

static bool tlb_check_vocab_collapse(const int32_t *w, uint32_t n) {
    if (n < Q4_TLB_COLLAPSE_WINDOW) return false;
    const int32_t *tail = w + (n - Q4_TLB_COLLAPSE_WINDOW);
    int32_t uniq[Q4_TLB_COLLAPSE_MAX_UNIQ + 1u];
    uint32_t n_uniq = 0u;
    for (uint32_t i = 0u; i < Q4_TLB_COLLAPSE_WINDOW; i++) {
        const int32_t t = tail[i];
        bool seen = false;
        for (uint32_t u = 0u; u < n_uniq; u++) {
            if (uniq[u] == t) { seen = true; break; }
        }
        if (!seen) {
            if (n_uniq >= Q4_TLB_COLLAPSE_MAX_UNIQ) return false;
            uniq[n_uniq++] = t;
        }
    }
    return true;
}

bool q4_tlb_push_token(q4_think_loop_breaker_t *lb, int32_t token_id, int stream_kind) {
    if (!lb || !lb->enabled) return false;

    /* Exit <think> immediately on </think> or visible final-answer emission */
    if ((lb->think_end_id >= 0 && token_id == lb->think_end_id) || stream_kind == 2) {
        lb->in_think = false;
        return false;
    }
    /* Strictly ignore tokens outside <think> (never trips on final-answer lists/tables!) */
    if (!lb->in_think) return false;
    /* Only record reasoning content tokens (skip control delimiters when stream_kind == 0) */
    if (stream_kind != 1) return lb->triggered && !lb->broken;

    if (lb->win_len >= Q4_TLB_WINDOW_CAP) {
        /* Shift half-window out in O(1) amortized memcpy */
        const uint32_t keep = Q4_TLB_WINDOW_CAP - 128u;
        memmove(lb->win, lb->win + (Q4_TLB_WINDOW_CAP - keep), (size_t)keep * sizeof(int32_t));
        lb->win_len = keep;
    }
    lb->win[lb->win_len++] = token_id;
    lb->total_think_toks++;

    if (lb->triggered) return !lb->broken;

    uint32_t per = 0u;
    if (tlb_check_periodic_cycle(lb->win, lb->win_len, &per)) {
        lb->triggered       = true;
        lb->reason          = Q4_TLB_PERIODIC_CYCLE;
        lb->detected_period = per;
        return true;
    }
    if (tlb_check_gram_stagnation(lb->win, lb->win_len)) {
        lb->triggered = true;
        lb->reason    = Q4_TLB_GRAM_STAGNATION;
        return true;
    }
    if (tlb_check_vocab_collapse(lb->win, lb->win_len)) {
        lb->triggered = true;
        lb->reason    = Q4_TLB_VOCAB_COLLAPSE;
        return true;
    }
    return false;
}

bool q4_tlb_should_inject_close(const q4_think_loop_breaker_t *lb) {
    if (!lb || !lb->enabled) return false;
    return lb->in_think && lb->triggered && !lb->broken && lb->think_end_id >= 0;
}

void q4_tlb_mark_injected(q4_think_loop_breaker_t *lb) {
    if (!lb) return;
    lb->broken   = true;
    lb->in_think = false;
}

const char *q4_tlb_reason_name(q4_tlb_reason_t r) {
    switch (r) {
        case Q4_TLB_PERIODIC_CYCLE:  return "periodic_cycle";
        case Q4_TLB_GRAM_STAGNATION: return "gram_stagnation";
        case Q4_TLB_VOCAB_COLLAPSE:  return "vocab_collapse";
        case Q4_TLB_WRAP_LOOP_300W:  return "wrap_loop_300w";
        case Q4_TLB_NONE:
        default:                     return "none";
    }
}

static bool tlb_check_wrap_span(const int32_t *w, uint32_t n) {
    const uint32_t span = Q4_TLB_WRAP_SPAN_LEN;
    if (n < 2u * span) return false;
    const int32_t *tail = w + (n - span);
    const uint32_t limit = n - 2u * span;
    for (uint32_t j = 0u; j <= limit; ++j) {
        if (w[j] == tail[0] && w[j + span - 1u] == tail[span - 1u] &&
            memcmp(w + j, tail, (size_t)span * sizeof(int32_t)) == 0) {
            return true;
        }
    }
    return false;
}

bool q4_tlb_push_piece(q4_think_loop_breaker_t *lb,
                       int32_t token_id,
                       const char *piece_utf8,
                       size_t piece_len,
                       int stream_kind,
                       bool sacred_quran_mode) {
    if (!lb || !lb->enabled) return false;
    if (sacred_quran_mode) return false; /* 100% Sacred Quran verbatim isolation */

    bool base_hit = q4_tlb_push_token(lb, token_id, stream_kind);
    if (base_hit) return true;

    if (stream_kind != 1 && stream_kind != 2) return lb->wrap_triggered;

    /* Count UTF-8 whitespace-delimited words for Edge0 #237 300-word wrap threshold.
     * Zero-length pieces (piece_utf8 != NULL && piece_len == 0, e.g. incomplete multi-byte
     * Arabic/CJK UTF-8 BPE chunks) must NOT falsely inflate wrap_words_seen! */
    if (piece_utf8) {
        for (size_t i = 0u; i < piece_len; ++i) {
            unsigned char c = (unsigned char)piece_utf8[i];
            bool is_ws = (c == ' ' || c == '\t' || c == '\n' || c == '\r');
            if (!is_ws && !lb->wrap_prev_in_word) {
                lb->wrap_words_seen++;
                lb->wrap_prev_in_word = true;
            } else if (is_ws) {
                lb->wrap_prev_in_word = false;
            }
        }
    } else {
        lb->wrap_words_seen++;
    }

    if (lb->wrap_ring_len >= Q4_TLB_WINDOW_CAP) {
        const uint32_t keep = Q4_TLB_WINDOW_CAP - 128u;
        memmove(lb->wrap_ring, lb->wrap_ring + (Q4_TLB_WINDOW_CAP - keep),
                (size_t)keep * sizeof(int32_t));
        lb->wrap_ring_len = keep;
    }
    lb->wrap_ring[lb->wrap_ring_len++] = token_id;

    if (!lb->wrap_triggered && lb->wrap_words_seen >= Q4_TLB_WRAP_WORD_THRESH) {
        if (tlb_check_wrap_span(lb->wrap_ring, lb->wrap_ring_len)) {
            lb->wrap_triggered = true;
            lb->triggered      = true;
            lb->reason         = Q4_TLB_WRAP_LOOP_300W;
            return true;
        }
    }
    return lb->wrap_triggered && !lb->broken;
}

bool q4_tlb_wrap_recovery_triggered(const q4_think_loop_breaker_t *lb) {
    return (lb != NULL) && lb->enabled && lb->wrap_triggered;
}
