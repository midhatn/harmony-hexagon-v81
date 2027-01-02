/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * sampler.c - Zero-dependency deterministic sampler & exact speculative
 *             rejection sampling for Qwen4-35B-A3B (vocab = 248,320).
 *
 * Uses O(V + K log K) min-heap partial top-k selection instead of sorting
 * 248,320 logits on every token (~<0.3 ms on ARM64 vs ~20 ms full qsort).
 */
#define _GNU_SOURCE
#include "q4_runtime.h"
#include "sampler_neon.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>

/* ---- xoshiro256** + splitmix64 PRNG ---- */
static inline uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

void q4_sample_params_default(q4_sample_params_t *p) {
    if (!p) return;
    p->temperature        = 1.0f;
    p->top_p              = 0.95f;
    p->top_k              = 20;
    p->min_p              = 0.0f;
    p->repetition_penalty = 1.0f;
    p->presence_penalty   = 0.0f;
    p->frequency_penalty  = 0.0f;
    p->rep_window         = 64;
    p->seed               = 0;
}

void q4_rng_seed(q4_rng_t *rng, uint64_t seed) {
    uint64_t x = seed ? seed : (q4_now_ns() ^ 0xA0761D6478BD642FULL);
    if (x == 0) x = 1;
    rng->s[0] = splitmix64(&x);
    rng->s[1] = splitmix64(&x);
    rng->s[2] = splitmix64(&x);
    rng->s[3] = splitmix64(&x);
}

uint64_t q4_rng_next_u64(q4_rng_t *rng) {
    const uint64_t result = rotl64(rng->s[1] * 5ULL, 7) * 9ULL;
    const uint64_t t = rng->s[1] << 17;
    rng->s[2] ^= rng->s[0];
    rng->s[3] ^= rng->s[1];
    rng->s[1] ^= rng->s[2];
    rng->s[0] ^= rng->s[3];
    rng->s[2] ^= t;
    rng->s[3] = rotl64(rng->s[3], 45);
    return result;
}

float q4_rng_next_f32(q4_rng_t *rng) {
    /* Top 24 bits -> exact uniform float in [0, 1) */
    return (float)(q4_rng_next_u64(rng) >> 40) * (1.0f / 16777216.0f);
}

/* ---- C fallbacks for non-AArch64 builds ---- */
#if !defined(__aarch64__) || defined(Q4_NO_ASM)
void q4_bf16_to_fp32(const uint16_t *src, float *dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        uint32_t u = (uint32_t)src[i] << 16;
        memcpy(&dst[i], &u, sizeof(float));
    }
}

void q4_bf16_to_fp16(const uint16_t *src, uint16_t *dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        uint32_t u = (uint32_t)src[i] << 16;
        uint32_t sign = (u >> 16) & 0x8000u;
        int32_t  exp  = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
        uint32_t mant = (u >> 13) & 0x03FFu;
        if (exp <= 0) {
            if (exp < -10) {
                dst[i] = (uint16_t)sign;
            } else {
                uint32_t m = ((u & 0x7FFFFFu) | 0x800000u) >> (14 - exp);
                dst[i] = (uint16_t)(sign | m);
            }
        } else if (exp >= 31) {
            dst[i] = (uint16_t)(sign | 0x7C00u | (((u & 0x7FFFFFu) && ((u >> 23) & 0xFFu) == 0xFFu) ? 0x0200u : 0u));
        } else {
            dst[i] = (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
        }
    }
}

int32_t q4_fp32_argmax_simd(const float *src, size_t n) {
    if (!src || n == 0) return 0;
    float best = -FLT_MAX;
    size_t best_i = 0;
    for (size_t i = 0; i < n; i++) {
        float v = src[i];
        if (v > best) {
            best = v;
            best_i = i;
        }
    }
    return (int32_t)best_i;
}
#endif

int32_t q4_argmax_f32(const float *logits, size_t n) {
    if (!logits || n == 0) return 0;
    return q4_sampler_neon_argmax(logits, n);
}

void q4_apply_rep_penalty(float *logits, size_t vocab,
                          const int32_t *recent, size_t n_recent,
                          float penalty) {
    if (!logits || !recent || n_recent == 0 || penalty == 1.0f || penalty <= 0.0f) return;
    /* Deduplicate small repetition window without heap allocations */
    int32_t seen_stack[256];
    int32_t *seen = seen_stack;
    if (n_recent > 256u) {
        seen = (int32_t *)malloc(n_recent * sizeof(int32_t));
        if (!seen) return;
    }
    size_t n_seen = 0;
    for (size_t i = 0; i < n_recent; i++) {
        int32_t id = recent[i];
        if (id < 0 || (size_t)id >= vocab) continue;
        bool dup = false;
        for (size_t j = 0; j < n_seen; j++) {
            if (seen[j] == id) { dup = true; break; }
        }
        if (dup) continue;
        seen[n_seen++] = id;
        float v = logits[id];
        logits[id] = (v > 0.0f) ? (v / penalty) : (v * penalty);
    }
    if (seen != seen_stack) free(seen);
}

/* ---- Min-heap for fast top-k selection ---- */
typedef struct cand {
    float   val;
    int32_t id;
} cand_t;

static inline bool cand_worse(cand_t a, cand_t b) {
    /* MNN#5339 NaN-last: min-heap puts NaN (then smallest val, then largest id) at root */
    const bool a_nan = isnan(a.val);
    const bool b_nan = isnan(b.val);
    if (a_nan != b_nan) return a_nan;
    if (a_nan) return a.id > b.id;
    return (a.val < b.val) || (a.val == b.val && a.id > b.id);
}

static inline bool cand_better_val(float val, int32_t id, cand_t cur) {
    const bool v_nan = isnan(val);
    const bool c_nan = isnan(cur.val);
    if (v_nan != c_nan) return !v_nan;
    if (v_nan) return id < cur.id;
    return (val > cur.val) || (val == cur.val && id < cur.id);
}

static inline void heap_sift_down(cand_t *h, size_t n, size_t i) {
    for (;;) {
        size_t l = 2 * i + 1;
        size_t r = l + 1;
        size_t sm = i;
        if (l < n && cand_worse(h[l], h[sm])) sm = l;
        if (r < n && cand_worse(h[r], h[sm])) sm = r;
        if (sm == i) break;
        cand_t tmp = h[i];
        h[i] = h[sm];
        h[sm] = tmp;
        i = sm;
    }
}

static int cmp_cand_desc(const void *pa, const void *pb) {
    const cand_t *a = (const cand_t *)pa;
    const cand_t *b = (const cand_t *)pb;
    const bool a_nan = isnan(a->val);
    const bool b_nan = isnan(b->val);
    if (a_nan != b_nan) return a_nan ? 1 : -1;
    if (!a_nan) {
        if (a->val > b->val) return -1;
        if (a->val < b->val) return 1;
    }
    return (a->id < b->id) ? -1 : (a->id > b->id ? 1 : 0);
}

static int cmp_cand_id_asc(const void *pa, const void *pb) {
    const cand_t *a = (const cand_t *)pa;
    const cand_t *b = (const cand_t *)pb;
    return (a->id < b->id) ? -1 : (a->id > b->id ? 1 : 0);
}

static inline uint32_t pen_bloom_hash(int32_t id) {
    uint32_t x = (uint32_t)id;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return x & 511u;
}

static inline float penalized_logit_bloom(const float *logits, int32_t id,
                                          const int32_t *uniq_rec, const uint32_t *uniq_cnt,
                                          const uint64_t bloom[8], size_t n_uniq,
                                          float penalty, float presence_penalty,
                                          float frequency_penalty) {
    float v = logits[id];
    if (n_uniq == 0u) return v;
    const uint32_t b = pen_bloom_hash(id);
    if (((bloom[b >> 6u] >> (b & 63u)) & 1ULL) == 0ULL) return v;
    for (size_t j = 0u; j < n_uniq; j++) {
        if (uniq_rec[j] == id) {
            if (isnan(v)) return NAN;
            if (penalty != 1.0f && penalty > 0.0f) {
                v = (v > 0.0f) ? (v / penalty) : (v * penalty);
            }
            if (presence_penalty != 0.0f) {
                v -= presence_penalty;
            }
            if (frequency_penalty != 0.0f) {
                v -= frequency_penalty * (float)uniq_cnt[j];
            }
            return v;
        }
    }
    return v;
}

static size_t dedup_recent_bloom(const int32_t *recent, size_t n_recent,
                                 int32_t rep_window, size_t vocab,
                                 int32_t *out, uint32_t *out_cnt,
                                 uint64_t out_bloom[8], size_t cap) {
    memset(out_bloom, 0, 8u * sizeof(uint64_t));
    if (!recent || n_recent == 0u) return 0u;
    size_t start = 0u;
    if (rep_window > 0 && n_recent > (size_t)rep_window) {
        start = n_recent - (size_t)rep_window;
    }
    size_t n = 0u;
    /* Iterate newest-to-oldest so the cap always retains the most recent unique tokens */
    for (size_t i = n_recent; i-- > start; ) {
        int32_t id = recent[i];
        if (id < 0 || (size_t)id >= vocab) continue;
        bool dup = false;
        for (size_t j = 0u; j < n; j++) {
            if (out[j] == id) {
                out_cnt[j]++;
                dup = true;
                break;
            }
        }
        if (!dup && n < cap) {
            out[n]     = id;
            out_cnt[n] = 1u;
            const uint32_t b = pen_bloom_hash(id);
            out_bloom[b >> 6u] |= (1ULL << (b & 63u));
            n++;
        }
    }
    return n;
}

static inline float eval_single_penalized_logit(const float *logits, size_t vocab, int32_t id,
                                                const q4_neon_penalty_cfg_t *pcfg,
                                                const int32_t *recent, size_t n_recent,
                                                bool use_pen) {
    if (id < 0 || (size_t)id >= vocab) return NAN;
    if (!use_pen || !pcfg || !recent || n_recent == 0u) return logits[id];
    /* Match dedup_recent's 256-unique newest-first cap when counting occurrences of `id` */
    int32_t  uniq_rec[256];
    uint32_t uniq_cnt[256];
    uint64_t bloom[8];
    size_t n_uniq = dedup_recent_bloom(recent, n_recent, pcfg->rep_window, vocab,
                                       uniq_rec, uniq_cnt, bloom, 256u);
    return penalized_logit_bloom(logits, id, uniq_rec, uniq_cnt, bloom, n_uniq,
                                 pcfg->repetition_penalty, pcfg->presence_penalty,
                                 pcfg->frequency_penalty);
}

static inline bool mask_allows(const uint64_t *mask, size_t id) {
    return !mask || ((mask[id >> 6u] >> (id & 63u)) & 1ULL) != 0ULL;
}

/* Finalize sorted descending candidates (val DESC, id ASC) into normalized probabilities.
 * When ext_z_sum > 0.0 (ik#3277 full-vocab Z_full), normalizes against the exact full-vocab
 * partition sum BEFORE applying min_p and top_p so pre-dropped tail tokens cannot shift top_p! */
static size_t finalize_sorted_cands(cand_t *cands, size_t k,
                                    float temp, float top_p, float min_p,
                                    double ext_z_sum) {
    if (k == 0u) return 0u;
    const float max_l = cands[0].val;
    if (!isfinite(max_l)) {
        cands[0].val = 1.0f;
        return 1u;
    }

    const float inv_t = 1.0f / temp;
    double sum = 0.0;
    for (size_t i = 0u; i < k; i++) {
        const float v = cands[i].val;
        if (isnan(v)) {
            cands[i].val = 0.0f;
            continue;
        }
        float z = (v - max_l) * inv_t;
        float e = (z > -88.0f) ? expf(z) : 0.0f;
        cands[i].val = e;
        sum += (double)e;
    }
    const double norm_z = (ext_z_sum > 0.0) ? ext_z_sum : sum;
    if (!(norm_z > 0.0)) {
        cands[0].val = 1.0f;
        return 1u;
    }
    const float inv_sum = (float)(1.0 / norm_z);
    for (size_t i = 0u; i < k; i++) cands[i].val *= inv_sum;

    /* Optional min-p filter (relative to max probability cands[0].val) */
    size_t kept = k;
    if (min_p > 0.0f && min_p < 1.0f) {
        float cutoff = cands[0].val * min_p;
        kept = 1u;
        while (kept < k && cands[kept].val >= cutoff) kept++;
    }

    /* Nucleus top-p truncation (keep minimum prefix whose cumulative prob >= top_p) */
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        size_t n_p = 0u;
        for (size_t i = 0u; i < kept; i++) {
            cum += (double)cands[i].val;
            n_p = i + 1u;
            if (cum >= (double)top_p) break;
        }
        kept = (n_p > 0u) ? n_p : 1u;
    }

    /* Renormalize kept probabilities in double precision */
    double kept_sum = 0.0;
    for (size_t i = 0u; i < kept; i++) kept_sum += (double)cands[i].val;
    if (kept_sum > 0.0) {
        float inv_k = (float)(1.0 / kept_sum);
        for (size_t i = 0u; i < kept; i++) cands[i].val *= inv_k;
    } else {
        cands[0].val = 1.0f;
        kept = 1u;
    }
    return kept;
}

/* Select and softmax filtered candidates into sorted array (descending prob).
 * Optional `allowed_mask` (1-bit-per-token bitset of ceil(vocab/64) words) zeroes
 * disallowed tokens with zero extra heap allocations (W4B-2 grammar FSM).
 * Returns count of active candidates >= 1. */
static size_t filter_candidates(const float *logits, size_t vocab,
                                const uint64_t *allowed_mask,
                                const q4_sample_params_t *params,
                                const int32_t *recent, size_t n_recent,
                                cand_t **out_cands, cand_t *stack_buf, size_t stack_cap) {
    if (!stack_buf || stack_cap == 0u || !out_cands) return 0u;
    float temp = params ? params->temperature : 1.0f;
    float top_p = params ? params->top_p : 0.95f;
    int32_t top_k = params ? params->top_k : 20;
    float min_p = params ? params->min_p : 0.0f;
    float pen = params ? params->repetition_penalty : 1.0f;
    float pres = params ? params->presence_penalty : 0.0f;
    float freq = params ? params->frequency_penalty : 0.0f;
    int32_t win = (params && params->rep_window > 0) ? params->rep_window : 64;

    bool use_pen = (recent && n_recent > 0 && ((pen != 1.0f && pen > 0.0f) || pres != 0.0f || freq != 0.0f));
    q4_neon_penalty_cfg_t pcfg = {
        .repetition_penalty = pen,
        .presence_penalty   = pres,
        .frequency_penalty  = freq,
        .rep_window         = win
    };

    if (temp <= 0.0f || top_k == 1) {
        int32_t best_id = 0;
        if (!allowed_mask) {
            best_id = use_pen
                    ? q4_sampler_neon_argmax_penalized(logits, vocab, &pcfg, recent, n_recent)
                    : q4_sampler_neon_argmax(logits, vocab);
        } else {
            int32_t  uniq_rec[256];
            uint32_t uniq_cnt[256];
            uint64_t bloom[8];
            size_t n_uniq = use_pen ? dedup_recent_bloom(recent, n_recent, win, vocab, uniq_rec, uniq_cnt, bloom, 256u) : 0u;
            cand_t best = { NAN, 0 };
            bool found = false;
            const size_t n_words = (vocab + 63u) >> 6u;
            for (size_t wi = 0u; wi < n_words; wi++) {
                uint64_t w = allowed_mask[wi];
                while (w != 0ULL) {
                    const uint32_t bit = (uint32_t)__builtin_ctzll(w);
                    w &= (w - 1ULL);
                    const size_t id = (wi << 6u) | (size_t)bit;
                    if (id >= vocab) break;
                    float v = use_pen
                            ? penalized_logit_bloom(logits, (int32_t)id, uniq_rec, uniq_cnt, bloom, n_uniq, pen, pres, freq)
                            : logits[id];
                    if (!found || cand_better_val(v, (int32_t)id, best)) {
                        best.val = v;
                        best.id  = (int32_t)id;
                        found    = true;
                    }
                }
            }
            best_id = found ? best.id : q4_argmax_f32(logits, vocab);
        }
        stack_buf[0].id = best_id;
        stack_buf[0].val = 1.0f;
        *out_cands = stack_buf;
        return 1;
    }

    size_t k = (top_k > 0 && (size_t)top_k < vocab) ? (size_t)top_k : vocab;
    cand_t *cands = NULL;
    size_t n_filled = 0u;
    double ext_z_sum = 0.0;

    if (!allowed_mask && k == vocab) {
        /* v4.2 (ik#3277): Exact top_k=0 pre-drop avoiding 248K malloc + qsort!
         *   - min_p > 0: exact margin = -T * log(min_p) (+ small ULP guard)
         *   - top_p < 1: compute exact full-vocab Z in FP64; any token with
         *     p_i < (1 - top_p) / (2 * V) has total dropped mass < (1 - top_p) / 2
         *     so 0% chance of entering the top_p nucleus -> exact margin =
         *     -T * log(Z * (1 - top_p) / (2 * V))! */
        const int32_t max_id = use_pen
                             ? q4_sampler_neon_argmax_penalized(logits, vocab, &pcfg, recent, n_recent)
                             : q4_sampler_neon_argmax(logits, vocab);
        const float max_l = eval_single_penalized_logit(logits, vocab, max_id, &pcfg, recent, n_recent, use_pen);
        if (!isfinite(max_l)) {
            stack_buf[0].id  = max_id;
            stack_buf[0].val = 1.0f;
            *out_cands = stack_buf;
            return 1u;
        }

        const bool has_top_p = (top_p > 0.0f && top_p < 1.0f);
        const bool has_min_p = (min_p > 0.0f && min_p < 1.0f);
        float margin = 88.0f * temp + 1e-3f;

        if (has_top_p) {
            ext_z_sum = q4_sampler_neon_softmax_sum_f64(logits, vocab, max_l, temp,
                                                        use_pen ? &pcfg : NULL, recent, n_recent);
            if (!(ext_z_sum > 0.0)) {
                stack_buf[0].id  = max_id;
                stack_buf[0].val = 1.0f;
                *out_cands = stack_buf;
                return 1u;
            }
            const double eps  = 0.5 * (1.0 - (double)top_p) / (double)vocab;
            const double prod = ext_z_sum * eps;
            if (prod > 0.0 && prod < 1.0) {
                float m_tp = (float)(-(double)temp * log(prod)) + 1e-4f * temp + 1e-5f;
                if (m_tp < margin) margin = m_tp;
            }
        }
        if (has_min_p) {
            float m_mp = (float)(-(double)temp * log((double)min_p)) + 1e-4f * temp + 1e-5f;
            if (m_mp < margin) margin = m_mp;
        }

        /* Try zero-malloc 1024-entry stack buffer first, then 8192 heap before full-vocab fallback */
        q4_neon_cand_t pre_stack[1024];
        size_t got = q4_sampler_neon_filter_above_with_max(logits, vocab, max_l, max_id, margin,
                                                           use_pen ? &pcfg : NULL, recent, n_recent,
                                                           pre_stack, 1024u);
        if (got != (size_t)-1 && got > 0u) {
            cands = (got <= stack_cap) ? stack_buf : (cand_t *)malloc(got * sizeof(cand_t));
            if (cands != NULL) {
                _Static_assert(sizeof(cand_t) == sizeof(q4_neon_cand_t), "cand_t layout mismatch");
                memcpy(cands, pre_stack, got * sizeof(cand_t));
                n_filled = got;
            }
        } else if (got == (size_t)-1 && vocab > 1024u) {
            const size_t pre_cap = (vocab < 8192u) ? vocab : 8192u;
            q4_neon_cand_t *pre = (q4_neon_cand_t *)malloc(pre_cap * sizeof(q4_neon_cand_t));
            if (pre) {
                got = q4_sampler_neon_filter_above_with_max(logits, vocab, max_l, max_id, margin,
                                                            use_pen ? &pcfg : NULL, recent, n_recent,
                                                            pre, pre_cap);
                if (got != (size_t)-1 && got > 0u) {
                    if (got <= stack_cap) {
                        cands = stack_buf;
                    } else {
                        cands = (cand_t *)malloc(got * sizeof(cand_t));
                    }
                    if (cands != NULL) {
                        memcpy(cands, pre, got * sizeof(cand_t));
                        n_filled = got;
                    }
                }
                free(pre);
            }
        }
    }

    if (n_filled == 0u) {
        ext_z_sum = 0.0; /* Full-vocab or masked path computes exact sum directly */
        if (k <= stack_cap) {
            cands = stack_buf;
        } else {
            cands = (cand_t *)malloc(k * sizeof(cand_t));
            if (!cands) {
                stack_buf[0].id = q4_argmax_f32(logits, vocab);
                stack_buf[0].val = 1.0f;
                *out_cands = stack_buf;
                return 1;
            }
        }
        if (allowed_mask) {
            /* Fast bitset-skipping scan with O(1) L1 bloom penalty check + NaN-last min-heap */
            int32_t  uniq_rec[256];
            uint32_t uniq_cnt[256];
            uint64_t bloom[8];
            size_t n_uniq = use_pen ? dedup_recent_bloom(recent, n_recent, win, vocab, uniq_rec, uniq_cnt, bloom, 256u) : 0u;
            const size_t n_words = (vocab + 63u) >> 6u;
            size_t fill = 0u;
            bool heapified = false;
            for (size_t wi = 0u; wi < n_words; wi++) {
                uint64_t w = allowed_mask[wi];
                while (w != 0ULL) {
                    const uint32_t bit = (uint32_t)__builtin_ctzll(w);
                    w &= (w - 1ULL);
                    const size_t id = (wi << 6u) | (size_t)bit;
                    if (id >= vocab) break;
                    float v = use_pen
                            ? penalized_logit_bloom(logits, (int32_t)id, uniq_rec, uniq_cnt, bloom, n_uniq, pen, pres, freq)
                            : logits[id];
                    if (fill < k) {
                        cands[fill].val = v;
                        cands[fill].id  = (int32_t)id;
                        fill++;
                        if (fill == k && k < vocab) {
                            for (size_t hi = k / 2u; hi > 0u; hi--) heap_sift_down(cands, k, hi - 1u);
                            heapified = true;
                        }
                    } else if (heapified && cand_better_val(v, (int32_t)id, cands[0])) {
                        cands[0].val = v;
                        cands[0].id  = (int32_t)id;
                        heap_sift_down(cands, k, 0u);
                    }
                }
            }
            if (fill == 0u) {
                /* Degenerate empty mask fail-safe */
                cands[0].id  = q4_argmax_f32(logits, vocab);
                cands[0].val = 1.0f;
                *out_cands = cands;
                return 1;
            }
            n_filled = fill;
            qsort(cands, n_filled, sizeof(cand_t), cmp_cand_desc);
        } else {
            /* Single-pass ARM64 NEON direct-logits Top-K + fused O(1) penalties */
            _Static_assert(sizeof(cand_t) == sizeof(q4_neon_cand_t), "cand_t layout mismatch");
            n_filled = q4_sampler_neon_topk_fused(logits, vocab, k,
                                                  use_pen ? &pcfg : NULL, recent, n_recent,
                                                  (q4_neon_cand_t *)cands);
        }
    }

    size_t kept = finalize_sorted_cands(cands, n_filled, temp, top_p, min_p, ext_z_sum);
    *out_cands = cands;
    return kept;
}

/* v4.2 (ik#3116): Grammar-FSM descending-logit early-stop candidate selector.
 * Pulls top-M penalized logits via 32-wide NEON without calling q4_grammar_fsm_build_mask(),
 * validates in descending logit order with q4_grammar_fsm_token_allowed(), and stops as soon
 * as k (or 1 for greedy) legal tokens are collected. Falls back cleanly to build_mask() ONLY
 * when fewer than k legal tokens exist in top-M (100% bit-exact parity across all FSM states!). */
static size_t filter_candidates_fsm(q4_grammar_fsm_t *fsm,
                                    const float *logits, size_t vocab,
                                    const q4_sample_params_t *params,
                                    const int32_t *recent, size_t n_recent,
                                    cand_t **out_cands, cand_t *stack_buf, size_t stack_cap) {
    if (!stack_buf || stack_cap == 0u || !out_cands) return 0u;
    if (!fsm) {
        return filter_candidates(logits, vocab, NULL, params, recent, n_recent,
                                 out_cands, stack_buf, stack_cap);
    }

    float   temp  = params ? params->temperature : 1.0f;
    float   top_p = params ? params->top_p : 0.95f;
    int32_t top_k = params ? params->top_k : 20;
    float   min_p = params ? params->min_p : 0.0f;
    float   pen   = params ? params->repetition_penalty : 1.0f;
    float   pres  = params ? params->presence_penalty : 0.0f;
    float   freq  = params ? params->frequency_penalty : 0.0f;
    int32_t win   = (params && params->rep_window > 0) ? params->rep_window : 64;

    bool use_pen = (recent && n_recent > 0 && ((pen != 1.0f && pen > 0.0f) || pres != 0.0f || freq != 0.0f));
    q4_neon_penalty_cfg_t pcfg = {
        .repetition_penalty = pen,
        .presence_penalty   = pres,
        .frequency_penalty  = freq,
        .rep_window         = win
    };

    /* Budget-exhausted state only allows ~2 stop tokens -> build_mask is O(1) */
    if (q4_grammar_fsm_remaining_tokens(fsm) > 0u) {
        if (temp <= 0.0f || top_k == 1) {
            const size_t probe_m = (vocab < 64u) ? vocab : 64u;
            q4_neon_cand_t top_m[64];
            size_t got = q4_sampler_neon_topk_fused(logits, vocab, probe_m,
                                                    use_pen ? &pcfg : NULL, recent, n_recent,
                                                    top_m);
            for (size_t j = 0u; j < got; j++) {
                if (q4_grammar_fsm_token_allowed(fsm, top_m[j].id)) {
                    stack_buf[0].id  = top_m[j].id;
                    stack_buf[0].val = 1.0f;
                    *out_cands = stack_buf;
                    return 1u;
                }
            }
        } else if (top_k > 0 && (size_t)top_k < vocab && (size_t)top_k <= 128u) {
            const size_t k = (size_t)top_k;
            size_t probe_m = (k <= 64u) ? (k * 4u) : (k * 2u);
            if (probe_m < 64u)   probe_m = 64u;
            if (probe_m > 256u)  probe_m = 256u;
            if (probe_m > vocab) probe_m = vocab;

            q4_neon_cand_t top_m[256];
            size_t got = q4_sampler_neon_topk_fused(logits, vocab, probe_m,
                                                    use_pen ? &pcfg : NULL, recent, n_recent,
                                                    top_m);
            cand_t *cands = (k <= stack_cap) ? stack_buf : (cand_t *)malloc(k * sizeof(cand_t));
            if (cands) {
                size_t n_valid = 0u;
                for (size_t j = 0u; j < got; j++) {
                    if (q4_grammar_fsm_token_allowed(fsm, top_m[j].id)) {
                        cands[n_valid].val = top_m[j].val;
                        cands[n_valid].id  = top_m[j].id;
                        n_valid++;
                        if (n_valid == k) break;
                    }
                }
                if (n_valid == k || (got == vocab && n_valid > 0u)) {
                    size_t kept = finalize_sorted_cands(cands, n_valid, temp, top_p, min_p, 0.0);
                    *out_cands = cands;
                    return kept;
                }
                if (cands != stack_buf) free(cands);
            }
        } else if (top_k <= 0 && min_p > 0.0f && min_p < 1.0f && (top_p <= 0.0f || top_p >= 1.0f)) {
            const size_t probe_m = (vocab < 128u) ? vocab : 128u;
            q4_neon_cand_t top_m[128];
            size_t got = q4_sampler_neon_topk_fused(logits, vocab, probe_m,
                                                    use_pen ? &pcfg : NULL, recent, n_recent,
                                                    top_m);
            const float margin_minp = (float)(-(double)temp * log((double)min_p)) + 1e-4f * temp + 1e-5f;
            cand_t *cands = (probe_m <= stack_cap) ? stack_buf : (cand_t *)malloc(probe_m * sizeof(cand_t));
            if (cands) {
                size_t n_valid = 0u;
                bool early_closed = false;
                for (size_t j = 0u; j < got; j++) {
                    if (n_valid > 0u && isfinite(cands[0].val) &&
                        !isnan(top_m[j].val) && top_m[j].val < cands[0].val - margin_minp) {
                        early_closed = true;
                        break;
                    }
                    if (q4_grammar_fsm_token_allowed(fsm, top_m[j].id)) {
                        cands[n_valid].val = top_m[j].val;
                        cands[n_valid].id  = top_m[j].id;
                        n_valid++;
                    }
                }
                if (n_valid > 0u && (early_closed || got == vocab)) {
                    size_t kept = finalize_sorted_cands(cands, n_valid, temp, top_p, min_p, 0.0);
                    *out_cands = cands;
                    return kept;
                }
                if (cands != stack_buf) free(cands);
            }
        }
    }

    /* Sparse-state or full-vocab fallback: build exact grammar bitmask once */
    uint32_t n_allowed = 0u;
    int32_t  single_tok = -1;
    const uint64_t *mask = q4_grammar_fsm_build_mask(fsm, &n_allowed, &single_tok);
    if (single_tok >= 0 && (size_t)single_tok < vocab) {
        stack_buf[0].id  = single_tok;
        stack_buf[0].val = 1.0f;
        *out_cands = stack_buf;
        return 1u;
    }
    return filter_candidates(logits, vocab, mask, params, recent, n_recent,
                             out_cands, stack_buf, stack_cap);
}

static inline bool is_pure_temp_nosort(const uint64_t *allowed_mask,
                                       const q4_sample_params_t *params) {
    if (allowed_mask != NULL || !params) return false;
    return (params->temperature > 0.0f &&
            params->top_k <= 0 &&
            params->min_p <= 0.0f &&
            (params->top_p <= 0.0f || params->top_p >= 1.0f));
}

static inline int32_t draw_from_cands(const cand_t *cands, size_t kept, q4_rng_t *rng) {
    if (!cands || kept == 0u) return 0;
    int32_t picked = cands[0].id;
    if (kept > 1u && rng) {
        float r = q4_rng_next_f32(rng);
        double cum = 0.0;
        int32_t last_nz = cands[0].id;
        bool matched = false;
        for (size_t i = 0u; i < kept; i++) {
            if (cands[i].val > 0.0f) {
                last_nz = cands[i].id;
                cum += (double)cands[i].val;
                if ((double)r < cum) {
                    picked = cands[i].id;
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) picked = last_nz;
    }
    return picked;
}

int32_t q4_sample_token_masked(const float *logits, size_t vocab,
                               const uint64_t *allowed_mask,
                               const q4_sample_params_t *params,
                               const int32_t *recent, size_t n_recent,
                               q4_rng_t *rng) {
    if (!logits || vocab == 0) return 0;

    /* v4.2 (ik#3277): Zero-sort, zero-malloc pure-temperature fast path (top_k<=0, min_p<=0, top_p>=1) */
    if (is_pure_temp_nosort(allowed_mask, params)) {
        float pen  = params->repetition_penalty;
        float pres = params->presence_penalty;
        float freq = params->frequency_penalty;
        int32_t win = (params->rep_window > 0) ? params->rep_window : 64;
        bool use_pen = (recent && n_recent > 0u && ((pen != 1.0f && pen > 0.0f) || pres != 0.0f || freq != 0.0f));
        q4_neon_penalty_cfg_t pcfg = { pen, pres, freq, win };
        int32_t max_id = use_pen
                       ? q4_sampler_neon_argmax_penalized(logits, vocab, &pcfg, recent, n_recent)
                       : q4_sampler_neon_argmax(logits, vocab);
        if (!rng) return max_id;
        float max_l = eval_single_penalized_logit(logits, vocab, max_id, &pcfg, recent, n_recent, use_pen);
        if (!isfinite(max_l)) return max_id;
        double z_sum = q4_sampler_neon_softmax_sum_f64(logits, vocab, max_l, params->temperature,
                                                       use_pen ? &pcfg : NULL, recent, n_recent);
        if (!(z_sum > 0.0)) return max_id;
        float u = q4_rng_next_f32(rng);
        return q4_sampler_neon_sample_nosort(logits, vocab, max_l, params->temperature,
                                             z_sum, u, use_pen ? &pcfg : NULL, recent, n_recent);
    }

    cand_t stack_buf[128];
    cand_t *cands = NULL;
    size_t kept = filter_candidates(logits, vocab, allowed_mask, params, recent, n_recent,
                                    &cands, stack_buf, 128);
    int32_t picked = draw_from_cands(cands, kept, rng);
    if (cands != stack_buf) free(cands);
    return picked;
}

int32_t q4_sample_token(const float *logits, size_t vocab,
                        const q4_sample_params_t *params,
                        const int32_t *recent, size_t n_recent,
                        q4_rng_t *rng) {
    return q4_sample_token_masked(logits, vocab, NULL, params, recent, n_recent, rng);
}

int32_t q4_sample_token_fsm(q4_grammar_fsm_t *fsm,
                            const float *logits, size_t vocab,
                            const q4_sample_params_t *params,
                            const int32_t *recent, size_t n_recent,
                            q4_rng_t *rng) {
    if (!logits || vocab == 0u) return 0;
    if (!fsm) return q4_sample_token_masked(logits, vocab, NULL, params, recent, n_recent, rng);
    cand_t stack_buf[128];
    cand_t *cands = NULL;
    size_t kept = filter_candidates_fsm(fsm, logits, vocab, params, recent, n_recent,
                                        &cands, stack_buf, 128u);
    int32_t picked = draw_from_cands(cands, kept, rng);
    if (cands != stack_buf) free(cands);
    return picked;
}

void q4_build_probs_masked(const float *logits, size_t vocab,
                           const uint64_t *allowed_mask,
                           const q4_sample_params_t *params,
                           const int32_t *recent, size_t n_recent,
                           float *out_probs) {
    if (!logits || !out_probs || vocab == 0) return;
    memset(out_probs, 0, vocab * sizeof(float));

    /* v4.2 (ik#3277): Zero-sort, zero-malloc pure-temperature probability vector builder */
    if (is_pure_temp_nosort(allowed_mask, params)) {
        float pen  = params->repetition_penalty;
        float pres = params->presence_penalty;
        float freq = params->frequency_penalty;
        int32_t win = (params->rep_window > 0) ? params->rep_window : 64;
        bool use_pen = (recent && n_recent > 0u && ((pen != 1.0f && pen > 0.0f) || pres != 0.0f || freq != 0.0f));
        q4_neon_penalty_cfg_t pcfg = { pen, pres, freq, win };
        int32_t max_id = use_pen
                       ? q4_sampler_neon_argmax_penalized(logits, vocab, &pcfg, recent, n_recent)
                       : q4_sampler_neon_argmax(logits, vocab);
        float max_l = eval_single_penalized_logit(logits, vocab, max_id, &pcfg, recent, n_recent, use_pen);
        if (!isfinite(max_l)) {
            out_probs[max_id] = 1.0f;
            return;
        }
        double z_sum = q4_sampler_neon_softmax_sum_f64(logits, vocab, max_l, params->temperature,
                                                       use_pen ? &pcfg : NULL, recent, n_recent);
        if (!(z_sum > 0.0)) {
            out_probs[max_id] = 1.0f;
            return;
        }
        q4_sampler_neon_build_probs_nosort(logits, vocab, max_l, params->temperature, z_sum,
                                           use_pen ? &pcfg : NULL, recent, n_recent, out_probs);
        return;
    }

    cand_t stack_buf[128];
    cand_t *cands = NULL;
    size_t kept = filter_candidates(logits, vocab, allowed_mask, params, recent, n_recent,
                                    &cands, stack_buf, 128);
    if (cands) {
        for (size_t i = 0; i < kept; i++) {
            out_probs[cands[i].id] = cands[i].val;
        }
        if (cands != stack_buf) free(cands);
    }
}

void q4_build_probs(const float *logits, size_t vocab,
                    const q4_sample_params_t *params,
                    const int32_t *recent, size_t n_recent,
                    float *out_probs) {
    q4_build_probs_masked(logits, vocab, NULL, params, recent, n_recent, out_probs);
}

bool q4_spec_reject_sample(const float *p_target_probs,
                           const float *q_draft_probs,
                           size_t vocab,
                           int32_t draft_tok,
                           q4_rng_t *rng,
                           int32_t *out_tok) {
    if (!p_target_probs || vocab == 0 || !out_tok) return false;
    if (draft_tok < 0 || (size_t)draft_tok >= vocab) {
        *out_tok = q4_argmax_f32(p_target_probs, vocab);
        return false;
    }

    float p = p_target_probs[draft_tok];
    float q = q_draft_probs ? q_draft_probs[draft_tok] : 1.0f;

    /* Accept with exact probability min(1, p / q) (FP64 u*q < p is exact for 24-bit floats) */
    if (p > 0.0f && (q <= 0.0f || p >= q)) {
        *out_tok = draft_tok;
        return true;
    }
    if (p > 0.0f && q > 0.0f && rng) {
        float u = q4_rng_next_f32(rng);
        if ((double)u * (double)q < (double)p) {
            *out_tok = draft_tok;
            return true;
        }
    }

    /* Rejected: exact residual distribution norm(max(0, p(x) - q(x))) */
    double res_sum = 0.0;
    for (size_t i = 0; i < vocab; i++) {
        float qi = q_draft_probs ? q_draft_probs[i] : ((int32_t)i == draft_tok ? 1.0f : 0.0f);
        float d = p_target_probs[i] - qi;
        if (d > 0.0f) res_sum += (double)d;
    }

    if (res_sum <= 1e-12) {
        /* Degenerate numerical tie: sample directly from p */
        float u = rng ? q4_rng_next_f32(rng) : 0.0f;
        double cum = 0.0;
        int32_t last_nz = 0;
        for (size_t i = 0; i < vocab; i++) {
            if (p_target_probs[i] > 0.0f) {
                last_nz = (int32_t)i;
                cum += (double)p_target_probs[i];
                if ((double)u < cum) { *out_tok = (int32_t)i; return false; }
            }
        }
        *out_tok = last_nz;
        return false;
    }

    double target_u = (rng ? (double)q4_rng_next_f32(rng) : 0.0) * res_sum;
    double cum = 0.0;
    int32_t last_pos = 0;
    for (size_t i = 0; i < vocab; i++) {
        float qi = q_draft_probs ? q_draft_probs[i] : ((int32_t)i == draft_tok ? 1.0f : 0.0f);
        float d = p_target_probs[i] - qi;
        if (d > 0.0f) {
            last_pos = (int32_t)i;
            cum += (double)d;
            if (target_u < cum) {
                *out_tok = (int32_t)i;
                return false;
            }
        }
    }
    *out_tok = last_pos;
    return false;
}

/* ============================================================================
 * #1689 D6b (tqLLM v3.3.0): Exact Zero-Bias Coupled Speculative Sampling (T>0)
 *
 * Uses exact Exponential-Race / Gumbel-Max coupling:
 *   For each token id i with prob p_i > 0, draw deterministic i.i.d. E_i ~ Exp(1)
 *   from (step_seed, i) via 53-bit uniform u_i in (0, 1): E_i = -log(u_i).
 *   Selecting argmin_i (E_i / p_i) == argmax_i (log p_i - log E_i) yields:
 *     1. EXACT 0-bias marginal P(Y = k) == p_k for all k in [0..V-1].
 *     2. High T>0 coupling acceptance P(X == Y) >= (1 - TV(p,q)) / (1 + TV(p,q))
 *        (100% when p == q, vs sum p_i q_i under independent sampling!) in O(top_k)
 *        without storing a 248K q_probs vector.
 *   When full q_draft_probs IS supplied, q4_spec_coupled_sample() applies exact
 *   maximal coupling achieving the theoretical upper bound sum_i min(p_i, q_i)
 *   = 1 - TV(p, q) with exact 0-bias target marginal p.
 * ============================================================================ */
static inline double coupled_exp1_for_token(uint64_t step_seed, int32_t token_id) {
    uint64_t h = step_seed ^ ((uint64_t)(uint32_t)token_id * 0x9E3779B97F4A7C15ULL);
    h = splitmix64(&h);
    /* Strictly in (0, 1) with 53-bit precision -> -log(u) is strictly in (0, 37.5), never 0 or Inf */
    const double u = ((double)(h >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return -log(u);
}

static int32_t coupled_pick_from_cands(const cand_t *cands, size_t kept, uint64_t step_seed) {
    if (!cands || kept == 0u) return 0;
    int32_t best_id = cands[0].id;
    if (kept > 1u) {
        double best_key = DBL_MAX;
        bool found = false;
        for (size_t i = 0u; i < kept; i++) {
            const float p = cands[i].val;
            if (!(p > 0.0f) || !isfinite(p)) continue;
            const double key = coupled_exp1_for_token(step_seed, cands[i].id) / (double)p;
            if (!found || key < best_key || (key == best_key && cands[i].id < best_id)) {
                best_key = key;
                best_id  = cands[i].id;
                found    = true;
            }
        }
    }
    return best_id;
}

int32_t q4_sample_token_coupled(const float *logits, size_t vocab,
                                const uint64_t *allowed_mask,
                                const q4_sample_params_t *params,
                                const int32_t *recent, size_t n_recent,
                                uint64_t step_seed) {
    if (!logits || vocab == 0u) return 0;

    /* v4.2 (ik#3277): Zero-sort, zero-malloc coupled Exponential-Race fast path */
    if (is_pure_temp_nosort(allowed_mask, params)) {
        float pen  = params->repetition_penalty;
        float pres = params->presence_penalty;
        float freq = params->frequency_penalty;
        int32_t win = (params->rep_window > 0) ? params->rep_window : 64;
        bool use_pen = (recent && n_recent > 0u && ((pen != 1.0f && pen > 0.0f) || pres != 0.0f || freq != 0.0f));
        q4_neon_penalty_cfg_t pcfg = { pen, pres, freq, win };
        int32_t max_id = use_pen
                       ? q4_sampler_neon_argmax_penalized(logits, vocab, &pcfg, recent, n_recent)
                       : q4_sampler_neon_argmax(logits, vocab);
        float max_l = eval_single_penalized_logit(logits, vocab, max_id, &pcfg, recent, n_recent, use_pen);
        if (!isfinite(max_l)) return max_id;
        return q4_sampler_neon_sample_coupled_nosort(logits, vocab, max_l, params->temperature,
                                                     step_seed, use_pen ? &pcfg : NULL, recent, n_recent);
    }

    cand_t stack_buf[128];
    cand_t *cands = NULL;
    size_t kept = filter_candidates(logits, vocab, allowed_mask, params, recent, n_recent,
                                    &cands, stack_buf, 128u);
    int32_t best_id = coupled_pick_from_cands(cands, kept, step_seed);
    if (cands != stack_buf) free(cands);
    return best_id;
}

int32_t q4_sample_token_coupled_fsm(q4_grammar_fsm_t *fsm,
                                    const float *logits, size_t vocab,
                                    const q4_sample_params_t *params,
                                    const int32_t *recent, size_t n_recent,
                                    uint64_t step_seed) {
    if (!logits || vocab == 0u) return 0;
    if (!fsm) {
        return q4_sample_token_coupled(logits, vocab, NULL, params, recent, n_recent, step_seed);
    }
    cand_t stack_buf[128];
    cand_t *cands = NULL;
    size_t kept = filter_candidates_fsm(fsm, logits, vocab, params, recent, n_recent,
                                        &cands, stack_buf, 128u);
    int32_t best_id = coupled_pick_from_cands(cands, kept, step_seed);
    if (cands != stack_buf) free(cands);
    return best_id;
}

static float sparse_lookup_prob(const cand_t *cands, size_t n, int32_t tok_id) {
    for (size_t i = 0u; i < n; i++) {
        if (cands[i].id == tok_id) return cands[i].val;
    }
    return 0.0f;
}

/* v4.2 (ik#3116): Sparse O(p_kept + q_kept) speculative verify with grammar-FSM
 * descending-logit early-stop. Eliminates per-position build_mask() + 2x 1 MiB memset +
 * 4 MiB full-vocab rejection scan on DFlash-2/DFly2 T>0 while preserving 100% bit-exact
 * token & RNG parity with q4_build_probs_masked() + q4_spec_reject_sample()! */
bool q4_spec_verify_logits_fsm(q4_grammar_fsm_t *fsm,
                               const float *target_logits,
                               const float *draft_logits_opt,
                               size_t vocab,
                               const q4_sample_params_t *target_params,
                               const q4_sample_params_t *draft_params_opt,
                               const int32_t *recent, size_t n_recent,
                               int32_t draft_tok,
                               bool coupled_sampling,
                               uint64_t step_seed,
                               q4_rng_t *rng,
                               int32_t *out_tok) {
    if (!target_logits || vocab == 0u || !out_tok) return false;

    cand_t p_stack[128];
    cand_t *p_cands = NULL;
    size_t p_kept = filter_candidates_fsm(fsm, target_logits, vocab, target_params,
                                          recent, n_recent, &p_cands, p_stack, 128u);
    if (!p_cands || p_kept == 0u) {
        *out_tok = 0;
        return false;
    }

    if (coupled_sampling && draft_logits_opt == NULL && step_seed != 0ULL) {
        const int32_t y = coupled_pick_from_cands(p_cands, p_kept, step_seed);
        if (p_cands != p_stack) free(p_cands);
        *out_tok = y;
        return (y == draft_tok);
    }

    cand_t q_stack[128];
    cand_t *q_cands = NULL;
    size_t q_kept = 0u;
    if (draft_logits_opt != NULL) {
        const q4_sample_params_t *dp = draft_params_opt ? draft_params_opt : target_params;
        q_kept = filter_candidates_fsm(fsm, draft_logits_opt, vocab, dp,
                                       recent, n_recent, &q_cands, q_stack, 128u);
    }

    bool accepted = false;
    int32_t chosen;

    if (draft_tok < 0 || (size_t)draft_tok >= vocab) {
        chosen = p_cands[0].id;
        goto finish;
    }

    q4_rng_t local_rng;
    q4_rng_t *use_rng = rng;
    if (coupled_sampling && draft_logits_opt != NULL && !use_rng) {
        q4_rng_seed(&local_rng, step_seed ? step_seed : 1ULL);
        use_rng = &local_rng;
    }

    const float p = sparse_lookup_prob(p_cands, p_kept, draft_tok);
    const float q = (draft_logits_opt != NULL)
                  ? sparse_lookup_prob(q_cands, q_kept, draft_tok)
                  : 1.0f;

    if (p > 0.0f && (q <= 0.0f || p >= q)) {
        chosen   = draft_tok;
        accepted = true;
        goto finish;
    }
    if (p > 0.0f && q > 0.0f && use_rng) {
        float u = q4_rng_next_f32(use_rng);
        if ((double)u * (double)q < (double)p) {
            chosen   = draft_tok;
            accepted = true;
            goto finish;
        }
    }

    /* Rejected: sort compact sparse lists by id ASC so two-pointer merge over
     * max(0, p(i) - q(i)) matches q4_spec_reject_sample()'s exact id-order RNG draw! */
    if (p_kept > 1u) qsort(p_cands, p_kept, sizeof(cand_t), cmp_cand_id_asc);
    if (q_kept > 1u) qsort(q_cands, q_kept, sizeof(cand_t), cmp_cand_id_asc);

    double res_sum = 0.0;
    if (draft_logits_opt == NULL) {
        for (size_t i = 0u; i < p_kept; i++) {
            float qi = (p_cands[i].id == draft_tok) ? 1.0f : 0.0f;
            float d  = p_cands[i].val - qi;
            if (d > 0.0f) res_sum += (double)d;
        }
    } else {
        size_t qi_idx = 0u;
        for (size_t pi = 0u; pi < p_kept; pi++) {
            const int32_t pid = p_cands[pi].id;
            while (qi_idx < q_kept && q_cands[qi_idx].id < pid) qi_idx++;
            float qv = (qi_idx < q_kept && q_cands[qi_idx].id == pid) ? q_cands[qi_idx].val : 0.0f;
            float d  = p_cands[pi].val - qv;
            if (d > 0.0f) res_sum += (double)d;
        }
    }

    if (res_sum <= 1e-12) {
        float u = use_rng ? q4_rng_next_f32(use_rng) : 0.0f;
        double cum = 0.0;
        int32_t last_nz = p_cands[0].id;
        for (size_t i = 0u; i < p_kept; i++) {
            if (p_cands[i].val > 0.0f) {
                last_nz = p_cands[i].id;
                cum += (double)p_cands[i].val;
                if ((double)u < cum) {
                    chosen = p_cands[i].id;
                    goto finish;
                }
            }
        }
        chosen = last_nz;
        goto finish;
    }

    double target_u = (use_rng ? (double)q4_rng_next_f32(use_rng) : 0.0) * res_sum;
    double cum = 0.0;
    int32_t last_pos = p_cands[0].id;
    if (draft_logits_opt == NULL) {
        for (size_t i = 0u; i < p_kept; i++) {
            float qi = (p_cands[i].id == draft_tok) ? 1.0f : 0.0f;
            float d  = p_cands[i].val - qi;
            if (d > 0.0f) {
                last_pos = p_cands[i].id;
                cum += (double)d;
                if (target_u < cum) {
                    chosen = p_cands[i].id;
                    goto finish;
                }
            }
        }
    } else {
        size_t qi_idx = 0u;
        for (size_t pi = 0u; pi < p_kept; pi++) {
            const int32_t pid = p_cands[pi].id;
            while (qi_idx < q_kept && q_cands[qi_idx].id < pid) qi_idx++;
            float qv = (qi_idx < q_kept && q_cands[qi_idx].id == pid) ? q_cands[qi_idx].val : 0.0f;
            float d  = p_cands[pi].val - qv;
            if (d > 0.0f) {
                last_pos = pid;
                cum += (double)d;
                if (target_u < cum) {
                    chosen = pid;
                    goto finish;
                }
            }
        }
    }
    chosen = last_pos;

finish:
    if (q_cands && q_cands != q_stack) free(q_cands);
    if (p_cands && p_cands != p_stack) free(p_cands);
    *out_tok = chosen;
    return accepted;
}

int32_t q4_spec_coupled_draw_probs(const float *probs, size_t vocab, uint64_t step_seed) {
    if (!probs || vocab == 0u) return 0;
    int32_t best_id  = 0;
    double  best_key = DBL_MAX;
    bool    found    = false;
    for (size_t i = 0u; i < vocab; i++) {
        const float p = probs[i];
        if (!(p > 0.0f) || !isfinite(p)) continue;
        const double key = coupled_exp1_for_token(step_seed, (int32_t)i) / (double)p;
        if (!found || key < best_key) {
            best_key = key;
            best_id  = (int32_t)i;
            found    = true;
        }
    }
    return best_id;
}

bool q4_spec_coupled_verify_logits(const float *target_logits, size_t vocab,
                                   const uint64_t *allowed_mask,
                                   const q4_sample_params_t *params,
                                   const int32_t *recent, size_t n_recent,
                                   int32_t draft_tok,
                                   uint64_t step_seed,
                                   int32_t *out_tok) {
    if (!target_logits || vocab == 0u || !out_tok) return false;
    const int32_t y = q4_sample_token_coupled(target_logits, vocab, allowed_mask,
                                              params, recent, n_recent, step_seed);
    *out_tok = y;
    return (y == draft_tok);
}

bool q4_spec_coupled_sample(const float *p_target_probs,
                            const float *q_draft_probs,
                            size_t vocab,
                            int32_t draft_tok,
                            uint64_t step_seed,
                            q4_rng_t *rng,
                            int32_t *out_tok) {
    if (!p_target_probs || vocab == 0u || !out_tok) return false;
    if (q_draft_probs != NULL) {
        /* Exact maximal coupling: P(accept) = sum_i min(p_i, q_i) = 1 - TV(p, q), 0-bias target p */
        q4_rng_t local_rng;
        q4_rng_t *use_rng = rng;
        if (!use_rng) {
            q4_rng_seed(&local_rng, step_seed ? step_seed : 1ULL);
            use_rng = &local_rng;
        }
        return q4_spec_reject_sample(p_target_probs, q_draft_probs, vocab, draft_tok, use_rng, out_tok);
    }
    if (step_seed != 0ULL) {
        /* Exact shared-seed Exponential-Race / Gumbel-Max coupling (0 q_probs RAM, exact marginal p!) */
        const int32_t y = q4_spec_coupled_draw_probs(p_target_probs, vocab, step_seed);
        *out_tok = y;
        return (y == draft_tok);
    }
    return q4_spec_reject_sample(p_target_probs, NULL, vocab, draft_tok, rng, out_tok);
}

void q4_compute_tok_logprob(const float *logits, uint32_t vocab,
                            int32_t chosen_id, uint8_t top_k,
                            q4_tok_logprob_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->token_id = chosen_id;
    if (!logits || vocab == 0u) return;
    if (top_k > Q4_MAX_TOP_LOGPROBS) top_k = Q4_MAX_TOP_LOGPROBS;

    float   max_l = -INFINITY;
    int32_t top_ids[Q4_MAX_TOP_LOGPROBS];
    float   top_val[Q4_MAX_TOP_LOGPROBS];
    uint8_t nt = 0u;

    for (uint32_t i = 0u; i < vocab; i++) {
        float v = logits[i];
        if (!isfinite(v)) continue;
        if (v > max_l) max_l = v;
        if (top_k > 0u) {
            if (nt < top_k || v > top_val[nt - 1u]) {
                uint8_t pos = nt;
                if (pos < top_k) nt++;
                else pos = (uint8_t)(top_k - 1u);
                while (pos > 0u && v > top_val[pos - 1u]) {
                    top_val[pos] = top_val[pos - 1u];
                    top_ids[pos] = top_ids[pos - 1u];
                    pos--;
                }
                top_val[pos] = v;
                top_ids[pos] = (int32_t)i;
            }
        }
    }
    if (!isfinite(max_l)) {
        out->logprob = -100.0f;
        return;
    }

    double sum_e = 0.0;
    for (uint32_t i = 0u; i < vocab; i++) {
        float v = logits[i];
        if (!isfinite(v)) continue;
        double d = (double)v - (double)max_l;
        if (d > -700.0) sum_e += exp(d);
    }
    double lse = (double)max_l + log(sum_e > 0.0 ? sum_e : 1.0);

    if (chosen_id >= 0 && (uint32_t)chosen_id < vocab && isfinite(logits[chosen_id])) {
        double lp = (double)logits[chosen_id] - lse;
        if (lp > 0.0) lp = 0.0;
        out->logprob = (float)lp;
    } else {
        out->logprob = -100.0f;
    }

    out->n_top = nt;
    for (uint8_t j = 0u; j < nt; j++) {
        double lp = (double)top_val[j] - lse;
        if (lp > 0.0) lp = 0.0;
        out->top[j].token_id = top_ids[j];
        out->top[j].logprob  = (float)lp;
    }
}

/* ============================================================================
 * #1693 (Strata#7148/#10013): Soft Thinking-Budget Landing & think_eos_ban
 *   - q4_sampler_apply_think_eos_ban(): while inside <think>...</think> with
 *     think_eos_ban=true, masks EOS / <|im_end|> so reasoning never exits
 *     without emitting an answer.
 *   - q4_sampler_think_soft_landing_bias(): smooth convex closure ramp over
 *     the final <= 32 tokens of --max-think-tokens / --thinking-budget with
 *     extra sentence-boundary closure bonus to avoid abrupt mid-sentence cuts.
 * ============================================================================ */
void q4_sampler_apply_think_eos_ban(float *logits, size_t vocab,
                                    bool in_think, bool think_eos_ban,
                                    const int32_t *eos_ids, size_t n_eos) {
    if (!logits || vocab == 0u || !in_think || !think_eos_ban || !eos_ids || n_eos == 0u) {
        return;
    }
    for (size_t i = 0u; i < n_eos; i++) {
        int32_t id = eos_ids[i];
        if (id >= 0 && (size_t)id < vocab) {
            logits[(size_t)id] = -1e30f;
        }
    }
}

float q4_sampler_think_soft_landing_bias(uint32_t think_toks,
                                         uint32_t thinking_budget,
                                         uint32_t window,
                                         bool at_sentence_end) {
    if (thinking_budget == 0u) return 0.0f;
    if (think_toks >= thinking_budget) return 64.0f;

    uint32_t w = (window > 0u) ? window : Q4_THINK_SOFT_LANDING_WINDOW;
    if (w > thinking_budget) w = thinking_budget;

    const uint32_t rem = thinking_budget - think_toks;
    if (rem > w) return 0.0f;

    /* Smooth convex ramp t in (0, 1] as rem goes from w down to 1 */
    const float t = (float)(w - rem + 1u) / (float)w;
    float bias = 1.5f + 16.5f * (t * t);
    if (at_sentence_end) {
        bias += 4.0f + 6.0f * t;
    }
    return bias;
}

float q4_sampler_apply_think_soft_landing(float *logits, size_t vocab,
                                          int32_t tok_think_close,
                                          uint32_t think_toks,
                                          uint32_t thinking_budget,
                                          uint32_t window,
                                          bool at_sentence_end) {
    const float bias = q4_sampler_think_soft_landing_bias(
        think_toks, thinking_budget, window, at_sentence_end);
    if (bias > 0.0f && logits && tok_think_close >= 0 && (size_t)tok_think_close < vocab) {
        if (isfinite(logits[(size_t)tok_think_close])) {
            logits[(size_t)tok_think_close] += bias;
        }
    }
    return bias;
}

/* ============================================================================
 * Harmony v5.0: Host-only CJK Soft/Hard Logit Suppression
 *   - 0% DSP overhead (DSP skeletons untouched, FR-Spec band pruning preserved)
 *   - Soft default (-6.0f) kills stray CJK leakage while still allowing high-margin
 *     deliberate translations; AUTO turns off completely when prompt has Han chars
 *     or Chinese/Japanese intent keywords.
 * ============================================================================ */
const char *q4_cjk_suppress_mode_to_str(q4_cjk_suppress_mode_t m) {
    switch (m) {
        case Q4_CJK_SUPPRESS_AUTO: return "auto";
        case Q4_CJK_SUPPRESS_SOFT: return "soft";
        case Q4_CJK_SUPPRESS_HARD: return "hard";
        case Q4_CJK_SUPPRESS_OFF:  return "off";
        default:                   return "auto";
    }
}

bool q4_cjk_suppress_mode_from_str(const char *s, q4_cjk_suppress_mode_t *out) {
    if (!s || !out) return false;
    if (strcmp(s, "auto") == 0) { *out = Q4_CJK_SUPPRESS_AUTO; return true; }
    if (strcmp(s, "soft") == 0) { *out = Q4_CJK_SUPPRESS_SOFT; return true; }
    if (strcmp(s, "hard") == 0) { *out = Q4_CJK_SUPPRESS_HARD; return true; }
    if (strcmp(s, "off")  == 0) { *out = Q4_CJK_SUPPRESS_OFF;  return true; }
    return false;
}

float q4_cjk_resolve_bias(q4_cjk_suppress_mode_t mode,
                          const q4_tokenizer_t *tok,
                          const int32_t *prompt_ids,
                          size_t n_prompt) {
    if (mode == Q4_CJK_SUPPRESS_OFF) return 0.0f;
    uint32_t cjk_cnt = 0u;
    if (!tok || !q4_tok_cjk_mask(tok, &cjk_cnt) || cjk_cnt == 0u) return 0.0f;
    if (mode == Q4_CJK_SUPPRESS_HARD) return -INFINITY;
    if (mode == Q4_CJK_SUPPRESS_SOFT) return Q4_CJK_SOFT_PENALTY_DEFAULT;
    /* Q4_CJK_SUPPRESS_AUTO */
    if (q4_cjk_prompt_wants_cjk(tok, prompt_ids, n_prompt)) return 0.0f;
    return Q4_CJK_SOFT_PENALTY_DEFAULT;
}

void q4_sampler_apply_cjk_bias(float *logits,
                               size_t vocab,
                               const uint64_t *cjk_mask,
                               float bias) {
    if (!logits || vocab == 0u || !cjk_mask || isnan(bias) || bias >= 0.0f) return;
    const bool hard_ban     = (isinf(bias) && bias < 0.0f) || (bias <= -1e20f);
    const size_t full_words = vocab >> 6u;
    const uint32_t tail_bits = (uint32_t)(vocab & 63u);

    if (hard_ban) {
        for (size_t wi = 0u; wi < full_words; wi++) {
            uint64_t w = cjk_mask[wi];
            if (!w) continue;
            float * restrict row = logits + (wi << 6u);
            do {
                row[(uint32_t)__builtin_ctzll(w)] = -1e30f;
                w &= (w - 1ULL);
            } while (w != 0ULL);
        }
        if (tail_bits != 0u) {
            uint64_t w = cjk_mask[full_words] & ((1ULL << tail_bits) - 1ULL);
            float * restrict row = logits + (full_words << 6u);
            while (w != 0ULL) {
                row[(uint32_t)__builtin_ctzll(w)] = -1e30f;
                w &= (w - 1ULL);
            }
        }
    } else {
        /* IEEE-754 finite bias preserves -INF, +INF, and NaN naturally with zero inner branches. */
        for (size_t wi = 0u; wi < full_words; wi++) {
            uint64_t w = cjk_mask[wi];
            if (!w) continue;
            float * restrict row = logits + (wi << 6u);
            do {
                row[(uint32_t)__builtin_ctzll(w)] += bias;
                w &= (w - 1ULL);
            } while (w != 0ULL);
        }
        if (tail_bits != 0u) {
            uint64_t w = cjk_mask[full_words] & ((1ULL << tail_bits) - 1ULL);
            float * restrict row = logits + (full_words << 6u);
            while (w != 0ULL) {
                row[(uint32_t)__builtin_ctzll(w)] += bias;
                w &= (w - 1ULL);
            }
        }
    }
}
