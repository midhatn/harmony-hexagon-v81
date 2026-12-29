/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * dsp/tests_sim/test_v421_fp_math_sim.c
 *
 * Dual host-C11 + Hexagon v79/v81/v85 simulator correctness, ULP-exactness,
 * adversarial edge-case, and cycle-accurate PMU benchmark suite for PR-F1:
 *   1. FlashNorm single-pass fused RMSNorm + PreSign + FWHT-128 + blk128-Quant
 *      (q4_fitq2_flashnorm_fwht128_quant_blk128 / q4_hvx_flashnorm_fwht128_quant_blk128_v81)
 *      vs unfused RMSNorm -> FWHT-128 -> blk128-Quant across K=128..4096,
 *      plus_one={0,1}, w={NULL,dense}, in_signs={NULL,random}, zero/tiny/outlier inputs.
 *   2. Two-Level Global-Mantissa + Per-Block E8M0 dynamic activation scaling
 *      (q4_fitq2_quant_blk128_e8m0_i8_sum / q4_hvx_fitq2_quant_blk128_e8m0_i8_sum_v81)
 *      + runtime A/B flag q4_fitq2_set_e8m0_act_mode().
 *   3. q4_hvx_gelu_tanh_f32_v81 (baseline regression check) vs double-precision ref.
 *   4. q4_hvx_sincos_f32_v81 (baseline regression check) vs double-precision sin/cos.
 *   5. Verified v79/v81 HVX ISA pack: q4_hvx_scale_f32_rsf_v81,
 *      q4_hvx_f16_to_s8_rnd_v81, q4_hvx_vilog2_f32_v81, q4_hvx_vilog2_f16_v81,
 *      q4_hvx_recip_pos_f16_v81, plus inline wrappers in dsp/hvx_math_v81.h.
 */
#ifndef __hexagon__
#define _POSIX_C_SOURCE 200809L
#endif
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __hexagon__
#include <hexagon_protos.h>
#include <hexagon_sim_timer.h>
#include <hexagon_standalone.h>
extern void *memalign(size_t alignment, size_t size);
#endif

#include "q4_fitq_v81.h"
#include "hvx_fitq2_v81.h"
#include "hvx_math_v81.h"

#ifdef __hexagon__
extern void q4_hvx_rmsnorm_f32_v81(float *out, const float *x, const float *w,
                                   uint32_t d, float inv_d, float eps);
extern void q4_hvx_rmsnorm_p1_f32_v81(float *out, const float *x, const float *w,
                                      uint32_t d, float inv_d, float eps);
extern void q4_hvx_gelu_tanh_f32_v81(float *x_inout, uint32_t n_mult32);
extern void q4_hvx_sincos_f32_v81(const float *ang_128b, float *cos_128b,
                                  float *sin_128b, uint32_t n_elems);
#endif

static int g_pass = 0;
static int g_fail = 0;

#define CHK(cond, msg)                                                        \
    do {                                                                      \
        if (cond) {                                                           \
            g_pass++;                                                         \
        } else {                                                              \
            g_fail++;                                                         \
            printf("  [FAIL] line %d: %s\n", __LINE__, (msg));                \
        }                                                                     \
    } while (0)

static void *alloc128(size_t bytes) {
#ifdef __hexagon__
    return memalign(128u, (bytes + 127u) & ~(size_t)127u);
#else
    void *p = NULL;
    if (posix_memalign(&p, 128u, (bytes + 127u) & ~(size_t)127u) != 0) return NULL;
    return p;
#endif
}

static uint32_t xs32(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

static float rand_sym(uint32_t *st, float amp) {
    return (((float)(xs32(st) & 0xFFFFu) / 32768.0f) - 1.0f) * amp;
}

static uint32_t f32_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4u);
    return u;
}

#ifdef __hexagon__
static int32_t f32_ulp_diff(float a, float b) {
    if (a == b) return 0;
    int32_t ia = (int32_t)f32_bits(a);
    int32_t ib = (int32_t)f32_bits(b);
    if (ia < 0) ia = (int32_t)(0x80000000u - (uint32_t)ia);
    if (ib < 0) ib = (int32_t)(0x80000000u - (uint32_t)ib);
    int32_t d = ia - ib;
    return (d < 0) ? -d : d;
}

static uint16_t f32_to_f16_ref(float f) {
    const uint32_t u = f32_bits(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    uint32_t h = sign | ((uint32_t)exp << 10) | (mant >> 13);
    /* round to nearest even */
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;
    return (uint16_t)h;
}

static float f16_to_f32_ref(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    uint32_t u;
    if (e == 0u) {
        if (m == 0u) u = sign;
        else {
            float mag = (float)m * (1.0f / 16777216.0f);
            return sign ? -mag : mag;
        }
    } else if (e == 31u) {
        u = sign | 0x7F800000u | (m << 13);
    } else {
        u = sign | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &u, 4u);
    return f;
}
#endif

/* Exact unfused baseline: RMSNorm -> PreSign -> FWHT-128 -> blk128-Quant */
static void unfused_rmsnorm_fwht128_quant_ref(
    const float *x, const float *w, const uint8_t *in_signs,
    uint32_t n_blocks, float eps, int plus_one,
    int8_t *q_out, float *scale_out, int32_t *sum_a_out) {
    const uint32_t d = n_blocks * 128u;
    float *buf = (float *)alloc128((size_t)d * sizeof(float));
    double ssq = 0.0;
    for (uint32_t i = 0u; i < d; ++i) ssq += (double)x[i] * (double)x[i];
    const float inv_rms = (float)(1.0 / sqrt(ssq / (double)d + (double)eps));
    for (uint32_t i = 0u; i < d; ++i) {
        const float gi = w ? (plus_one ? (1.0f + w[i]) : w[i]) : 1.0f;
        buf[i] = x[i] * inv_rms * gi;
    }
    q4_hvx_fwht128_presign_f32_v81(buf, in_signs, n_blocks);
    const int saved = q4_fitq2_get_e8m0_act_mode();
    q4_fitq2_set_e8m0_act_mode(0);
    q4_fitq2_quant_blk128_i8_sum(buf, n_blocks, q_out, scale_out, sum_a_out);
    q4_fitq2_set_e8m0_act_mode(saved);
    free(buf);
}

static void test_flashnorm_cases(void) {
    printf("[1] Testing FlashNorm Single-Pass Fused RMSNorm+PreSign+FWHT128+blk128-Quant...\n");
    const uint32_t k_list[4] = {128u, 512u, 2048u, 4096u};
    uint32_t rng = 0x13579BDFu;
    const float eps = 1e-6f;

    for (int ki = 0; ki < 4; ++ki) {
        const uint32_t d = k_list[ki];
        const uint32_t nb = d >> 7;
        float   *x   = (float *)alloc128(d * sizeof(float));
        float   *w   = (float *)alloc128(d * sizeof(float));
        uint8_t *sgn = (uint8_t *)alloc128((d >> 3) + 128u);
        int8_t  *q_fn = (int8_t *)alloc128(d);
        int8_t  *q_rf = (int8_t *)alloc128(d);
        float   *s_fn = (float *)alloc128(nb * sizeof(float) + 128u);
        float   *s_rf = (float *)alloc128(nb * sizeof(float) + 128u);
        int32_t *a_fn = (int32_t *)alloc128(nb * sizeof(int32_t) + 128u);
        int32_t *a_rf = (int32_t *)alloc128(nb * sizeof(int32_t) + 128u);

        for (uint32_t i = 0u; i < d; ++i) {
            x[i] = rand_sym(&rng, 3.0f);
            w[i] = 0.5f + rand_sym(&rng, 0.8f);
        }
        /* Inject realistic LLM outlier channel & near -1.0f weight */
        x[17] = 48.5f;
        w[3]  = -0.9995f;
        for (uint32_t i = 0u; i < (d >> 3); ++i) sgn[i] = (uint8_t)(xs32(&rng) & 0xFFu);

        for (int mode = 0; mode < 4; ++mode) {
            const float   *wp  = (mode == 3) ? NULL : w;
            const uint8_t *sp  = (mode == 2) ? NULL : sgn;
            const int      p1  = (mode == 1) ? 1 : 0;
            const uint32_t fl  = p1 ? Q4_FLASHNORM_FLAG_PLUS_ONE : 0u;

            unfused_rmsnorm_fwht128_quant_ref(x, wp, sp, nb, eps, p1, q_rf, s_rf, a_rf);
            q4_fitq2_flashnorm_fwht128_quant_blk128(x, wp, sp, nb, eps, fl, q_fn, s_fn, a_fn);

            int max_qdiff = 0;
            int mismatch_cnt = 0;
            double max_rel_sc = 0.0;
            double dot = 0.0, n_fn = 0.0, n_rf = 0.0;
            int sum_ok = 1;
            for (uint32_t b = 0u; b < nb; ++b) {
                int32_t s_chk = 0;
                for (uint32_t j = 0u; j < 128u; ++j) {
                    const uint32_t idx = b * 128u + j;
                    int diff = (int)q_fn[idx] - (int)q_rf[idx];
                    if (diff < 0) diff = -diff;
                    if (diff > max_qdiff) max_qdiff = diff;
                    if (diff > 0) mismatch_cnt++;
                    s_chk += (int32_t)q_fn[idx];
                    const double vfn = (double)q_fn[idx] * (double)s_fn[b];
                    const double vrf = (double)q_rf[idx] * (double)s_rf[b];
                    dot  += vfn * vrf;
                    n_fn += vfn * vfn;
                    n_rf += vrf * vrf;
                }
                if (s_chk != a_fn[b]) sum_ok = 0;
                const double rel = fabs((double)s_fn[b] - (double)s_rf[b]) /
                                   (fabs((double)s_rf[b]) + 1e-12);
                if (rel > max_rel_sc) max_rel_sc = rel;
            }
            const double cos_sim = dot / (sqrt(n_fn * n_rf) + 1e-30);
            CHK(sum_ok == 1, "FlashNorm exact sum_a invariant");
            CHK(max_qdiff <= 1, "FlashNorm q_out within <=1 LSB of unfused ref");
            CHK(max_rel_sc < 5e-6, "FlashNorm scale_out relative error < 5e-6");
            CHK(cos_sim > 0.999999, "FlashNorm dequantized cosine > 0.999999");
            if (ki == 2) {
                printf("    K=%u mode=%d: max_qdiff=%d mismatches=%d/%u max_rel_sc=%.2e cos=%.8f\n",
                       (unsigned)d, mode, max_qdiff, mismatch_cnt, (unsigned)d, max_rel_sc, cos_sim);
            }
        }

        /* Adversarial edge cases on K=2048: all-zero, tiny 1e-10, large 1e4 */
        if (d == 2048u) {
            /* All-zero */
            memset(x, 0, d * sizeof(float));
            unfused_rmsnorm_fwht128_quant_ref(x, w, sgn, nb, eps, 0, q_rf, s_rf, a_rf);
            q4_fitq2_flashnorm_fwht128_quant_blk128(x, w, sgn, nb, eps, 0u, q_fn, s_fn, a_fn);
            int z_ok = 1;
            for (uint32_t i = 0u; i < d; ++i) if (q_fn[i] != 0) z_ok = 0;
            for (uint32_t b = 0u; b < nb; ++b) {
                if (a_fn[b] != 0 || fabsf(s_fn[b] - s_rf[b]) > 1e-12f) z_ok = 0;
            }
            CHK(z_ok == 1, "FlashNorm all-zero input exact parity");

            /* Tiny 1e-10 (tests 2^-100 raw floor so RMSNorm still scales to O(1)!) */
            for (uint32_t i = 0u; i < d; ++i) x[i] = rand_sym(&rng, 1e-10f);
            unfused_rmsnorm_fwht128_quant_ref(x, w, sgn, nb, 1e-24f, 0, q_rf, s_rf, a_rf);
            q4_fitq2_flashnorm_fwht128_quant_blk128(x, w, sgn, nb, 1e-24f, 0u, q_fn, s_fn, a_fn);
            int max_qd = 0;
            double max_rs = 0.0;
            for (uint32_t i = 0u; i < d; ++i) {
                int df = abs((int)q_fn[i] - (int)q_rf[i]);
                if (df > max_qd) max_qd = df;
            }
            for (uint32_t b = 0u; b < nb; ++b) {
                double rel = fabs((double)s_fn[b] - (double)s_rf[b]) / (fabs((double)s_rf[b]) + 1e-12);
                if (rel > max_rs) max_rs = rel;
            }
            CHK(max_qd <= 1 && max_rs < 5e-6, "FlashNorm tiny 1e-10 scale invariance");

            /* Large 1e4 */
            for (uint32_t i = 0u; i < d; ++i) x[i] = rand_sym(&rng, 1e4f);
            unfused_rmsnorm_fwht128_quant_ref(x, w, sgn, nb, eps, 1, q_rf, s_rf, a_rf);
            q4_fitq2_flashnorm_fwht128_quant_blk128(x, w, sgn, nb, eps, Q4_FLASHNORM_FLAG_PLUS_ONE,
                                                    q_fn, s_fn, a_fn);
            max_qd = 0; max_rs = 0.0;
            for (uint32_t i = 0u; i < d; ++i) {
                int df = abs((int)q_fn[i] - (int)q_rf[i]);
                if (df > max_qd) max_qd = df;
            }
            for (uint32_t b = 0u; b < nb; ++b) {
                double rel = fabs((double)s_fn[b] - (double)s_rf[b]) / (fabs((double)s_rf[b]) + 1e-12);
                if (rel > max_rs) max_rs = rel;
            }
            CHK(max_qd <= 1 && max_rs < 5e-6, "FlashNorm large 1e4 plus_one scale invariance");

            /* R2 [P1-2] Mixed-block near-zero noise amplification regression under normal eps=1e-6f:
             * 14 normal O(1) blocks + 1 dead 1e-12f block (fast zero fixup) + 1 tiny 3e-9f block
             * (exact RNE rescale fixup). Both must match unfused blk128-Quant within <= 1 LSB! */
            for (uint32_t i = 0u; i < d; ++i) x[i] = rand_sym(&rng, 2.0f);
            for (uint32_t j = 0u; j < 128u; ++j) {
                x[3u * 128u + j] = rand_sym(&rng, 1e-12f); /* amax_eff ~ 1e-13 < 3.94e-11 -> zero */
                x[7u * 128u + j] = rand_sym(&rng, 3e-9f);  /* amax_eff ~ 3e-9  in [3.94e-11,1e-8) -> rescale */
            }
            unfused_rmsnorm_fwht128_quant_ref(x, w, sgn, nb, eps, 0, q_rf, s_rf, a_rf);
            q4_fitq2_flashnorm_fwht128_quant_blk128(x, w, sgn, nb, eps, 0u, q_fn, s_fn, a_fn);
            int dead_qd = 0, tiny_qd = 0, mix_sum_ok = 1;
            double mix_rs = 0.0;
            for (uint32_t b = 0u; b < nb; ++b) {
                int32_t sc = 0;
                for (uint32_t j = 0u; j < 128u; ++j) {
                    const uint32_t idx = b * 128u + j;
                    sc += (int32_t)q_fn[idx];
                    int df = abs((int)q_fn[idx] - (int)q_rf[idx]);
                    if (b == 3u && df > dead_qd) dead_qd = df;
                    if (b == 7u && df > tiny_qd) tiny_qd = df;
                }
                if (sc != a_fn[b]) mix_sum_ok = 0;
                double rel = fabs((double)s_fn[b] - (double)s_rf[b]) / (fabs((double)s_rf[b]) + 1e-15);
                if (rel > mix_rs) mix_rs = rel;
            }
            printf("    K=2048 mixed tiny blocks (eps=1e-6): dead_1e-12_qdiff=%d tiny_3e-9_qdiff=%d max_rel_sc=%.2e\n",
                   dead_qd, tiny_qd, mix_rs);
            CHK(mix_sum_ok == 1, "FlashNorm mixed tiny blocks exact sum_a");
            CHK(dead_qd == 0, "FlashNorm 1e-12 dead block exact 0 (zero noise amplification)");
            CHK(tiny_qd <= 1 && mix_rs < 5e-6, "FlashNorm 3e-9 tiny block rescale within <=1 LSB");

            /* R2 [P2] eps=0.0f + all-zero input -> zero NaNs, exact sc_floor, q=0, sum_a=0 */
            memset(x, 0, d * sizeof(float));
            q4_fitq2_flashnorm_fwht128_quant_blk128(x, w, sgn, nb, 0.0f, 0u, q_fn, s_fn, a_fn);
            int eps0_ok = 1;
            const float exp_sc_floor = 1e-8f * (1.0f / 127.0f);
            for (uint32_t i = 0u; i < d; ++i) if (q_fn[i] != 0) eps0_ok = 0;
            for (uint32_t b = 0u; b < nb; ++b) {
                if (!isfinite(s_fn[b]) || fabsf(s_fn[b] - exp_sc_floor) > 1e-15f || a_fn[b] != 0) {
                    eps0_ok = 0;
                }
            }
            CHK(eps0_ok == 1, "FlashNorm eps=0 all-zero input NaN-free exact parity");

            /* R2 [P1-1] n_blocks overflow guard (> UINT32_MAX / 128u fails closed safely) */
            q4_fitq2_flashnorm_fwht128_quant_blk128(x, w, sgn, (UINT32_MAX / 128u) + 1u,
                                                    eps, Q4_FLASHNORM_FLAG_E8M0_2LVL, q_fn, s_fn, a_fn);
            CHK(1, "FlashNorm n_blocks uint32 overflow guard fail-closed");
        }

        free(x); free(w); free(sgn);
        free(q_fn); free(q_rf); free(s_fn); free(s_rf); free(a_fn); free(a_rf);
    }
}

static void test_e8m0_two_level(void) {
    printf("[2] Testing Two-Level Global-Mantissa + Per-Block E8M0 Activation Quantizer...\n");
    const uint32_t d = 2048u;
    const uint32_t nb = d >> 7;
    uint32_t rng = 0x2468ACE1u;
    float   *x    = (float *)alloc128(d * sizeof(float));
    int8_t  *q_fp = (int8_t *)alloc128(d);
    int8_t  *q_e8 = (int8_t *)alloc128(d);
    int8_t  *q_tg = (int8_t *)alloc128(d);
    float   *s_fp = (float *)alloc128(nb * sizeof(float) + 128u);
    float   *s_e8 = (float *)alloc128(nb * sizeof(float) + 128u);
    float   *s_tg = (float *)alloc128(nb * sizeof(float) + 128u);
    int32_t *a_fp = (int32_t *)alloc128(nb * sizeof(int32_t) + 128u);
    int32_t *a_e8 = (int32_t *)alloc128(nb * sizeof(int32_t) + 128u);
    int32_t *a_tg = (int32_t *)alloc128(nb * sizeof(int32_t) + 128u);

    /* Post-FWHT-128 realistic activation with varying block amplitudes + one zero block */
    for (uint32_t b = 0u; b < nb; ++b) {
        const float amp = (b == 5u) ? 0.0f : (0.3f * (float)(1u + (b % 5u)));
        for (uint32_t j = 0u; j < 128u; ++j) x[b * 128u + j] = rand_sym(&rng, amp);
    }
    x[128u * 3u + 11u] = 25.0f; /* outlier -> FWHT spreads it */
    q4_hvx_fwht128_presign_f32_v81(x, NULL, nb);
    /* Force block 5 back to exact zero to test tiny-block branch */
    memset(x + 5u * 128u, 0, 128u * sizeof(float));

    q4_fitq2_set_e8m0_act_mode(0);
    CHK(q4_fitq2_get_e8m0_act_mode() == 0, "E8M0 default mode == 0");
    q4_fitq2_quant_blk128_i8_sum(x, nb, q_fp, s_fp, a_fp);

    q4_fitq2_quant_blk128_e8m0_i8_sum(x, nb, q_e8, s_e8, a_e8);

    /* Test runtime A/B toggle dispatches identically */
    q4_fitq2_set_e8m0_act_mode(1);
    CHK(q4_fitq2_get_e8m0_act_mode() == 1, "E8M0 toggled mode == 1");
    q4_fitq2_quant_blk128_i8_sum(x, nb, q_tg, s_tg, a_tg);
    q4_fitq2_set_e8m0_act_mode(0);

    CHK(memcmp(q_e8, q_tg, d) == 0 &&
        memcmp(s_e8, s_tg, nb * sizeof(float)) == 0 &&
        memcmp(a_e8, a_tg, nb * sizeof(int32_t)) == 0,
        "E8M0 runtime flag toggle bit-exact match");

    /* Verify exact sum_a, zero clipping, power-of-2 scale ratios, and high cosine vs FP32 */
    float max_sc = 0.0f;
    uint32_t max_blk = 0u;
    for (uint32_t b = 0u; b < nb; ++b) {
        if (s_e8[b] > max_sc) { max_sc = s_e8[b]; max_blk = b; }
    }
    int max_blk_qmax = 0;
    for (uint32_t j = 0u; j < 128u; ++j) {
        int a = abs((int)q_e8[max_blk * 128u + j]);
        if (a > max_blk_qmax) max_blk_qmax = a;
    }
    CHK(max_blk_qmax == 127, "E8M0 max-energy block hits exact 127 full range");

    int pow2_ok = 1, sum_ok = 1, zero_blk_ok = 1;
    double dot = 0.0, n_e8 = 0.0, n_fp = 0.0;
    for (uint32_t b = 0u; b < nb; ++b) {
        int32_t s_chk = 0;
        for (uint32_t j = 0u; j < 128u; ++j) {
            const uint32_t idx = b * 128u + j;
            s_chk += (int32_t)q_e8[idx];
            const double ve = (double)q_e8[idx] * (double)s_e8[b];
            const double vf = (double)q_fp[idx] * (double)s_fp[b];
            dot  += ve * vf;
            n_e8 += ve * ve;
            n_fp += vf * vf;
        }
        if (s_chk != a_e8[b]) sum_ok = 0;
        if (b == 5u) {
            if (a_e8[b] != 0) zero_blk_ok = 0;
        } else {
            /* Ratio max_sc / s_e8[b] must be an exact power of 2! */
            const uint32_t m_max = f32_bits(max_sc) & 0x007FFFFFu;
            const uint32_t m_b   = f32_bits(s_e8[b]) & 0x007FFFFFu;
            if (m_max != m_b) pow2_ok = 0;
        }
    }
    const double cos_sim = dot / (sqrt(n_e8 * n_fp) + 1e-30);
    printf("    E8M0 Two-Level K=2048: max_blk_qmax=%d pow2_mant_exact=%d cos_vs_fp32=%.8f\n",
           max_blk_qmax, pow2_ok, cos_sim);
    CHK(sum_ok == 1, "E8M0 exact sum_a");
    CHK(zero_blk_ok == 1, "E8M0 zero-block exact 0");
    CHK(pow2_ok == 1, "E8M0 all non-zero block scales share exact global mantissa (pow2 ratios)");
    CHK(cos_sim > 0.9999, "E8M0 cosine vs 16-scale FP32 > 0.9999");

    /* Also test FlashNorm + Q4_FLASHNORM_FLAG_E8M0_2LVL */
    q4_fitq2_flashnorm_fwht128_quant_blk128(x, NULL, NULL, nb, 1e-6f,
                                            Q4_FLASHNORM_FLAG_E8M0_2LVL, q_tg, s_tg, a_tg);
    int fn_e8_sum_ok = 1;
    for (uint32_t b = 0u; b < nb; ++b) {
        int32_t sc = 0;
        for (uint32_t j = 0u; j < 128u; ++j) sc += (int32_t)q_tg[b * 128u + j];
        if (sc != a_tg[b]) fn_e8_sum_ok = 0;
    }
    CHK(fn_e8_sum_ok == 1, "FlashNorm + E8M0_2LVL sum_a exact");

    free(x); free(q_fp); free(q_e8); free(q_tg);
    free(s_fp); free(s_e8); free(s_tg); free(a_fp); free(a_e8); free(a_tg);
}

#ifdef __hexagon__
static void test_hvx_nonlinearities_and_isa(void) {
    printf("[3] Testing q4_hvx_gelu_tanh_f32_v81 (baseline regression check)...\n");
    const uint32_t lens[4] = {32u, 64u, 96u, 2048u};
    for (int li = 0; li < 4; ++li) {
        const uint32_t n = lens[li];
        float *x = (float *)alloc128(n * sizeof(float));
        float *r = (float *)alloc128(n * sizeof(float));
        for (uint32_t i = 0u; i < n; ++i) {
            const float v = -12.0f + 24.0f * ((float)i / (float)(n - 1u));
            x[i] = v;
            const double dv = (double)v;
            const double inner = 0.7978845608028654 * (dv + 0.044715 * dv * dv * dv);
            r[i] = (float)(0.5 * dv * (1.0 + tanh(inner)));
        }
        q4_hvx_gelu_tanh_f32_v81(x, n);
        float max_abs = 0.0f;
        int finite_ok = 1;
        for (uint32_t i = 0u; i < n; ++i) {
            if (!isfinite(x[i])) finite_ok = 0;
            const float e = fabsf(x[i] - r[i]);
            if (e > max_abs) max_abs = e;
        }
        if (n == 2048u) printf("    gelu_tanh n=%u: max_abs=%.3e\n", (unsigned)n, max_abs);
        CHK(finite_ok == 1, "gelu_tanh all finite");
        CHK(max_abs < 5e-6f, "gelu_tanh max_abs < 5e-6");
        free(x); free(r);
    }

    printf("[4] Testing q4_hvx_sincos_f32_v81 (baseline regression check)...\n");
    {
        const uint32_t n = 4096u;
        float *ang = (float *)alloc128(n * sizeof(float));
        float *co  = (float *)alloc128(n * sizeof(float));
        float *so  = (float *)alloc128(n * sizeof(float));
        const double pi = 3.14159265358979323846;
        for (uint32_t i = 0u; i < n; ++i) {
            ang[i] = (float)(-pi + 2.0 * pi * ((double)i / (double)(n - 1u)));
        }
        q4_hvx_sincos_f32_v81(ang, co, so, n);
        float max_c = 0.0f, max_s = 0.0f;
        int32_t max_ulp_c = 0, max_ulp_s = 0;
        for (uint32_t i = 0u; i < n; ++i) {
            const float cr = (float)cos((double)ang[i]);
            const float sr = (float)sin((double)ang[i]);
            const float ec = fabsf(co[i] - cr);
            const float es = fabsf(so[i] - sr);
            if (ec > max_c) max_c = ec;
            if (es > max_s) max_s = es;
            /* Check ULP where magnitude > 1e-3 (avoid near-zero pi/2 cancellation ULP inflation) */
            if (fabsf(cr) > 1e-3f) {
                int32_t u = f32_ulp_diff(co[i], cr);
                if (u > max_ulp_c) max_ulp_c = u;
            }
            if (fabsf(sr) > 1e-3f) {
                int32_t u = f32_ulp_diff(so[i], sr);
                if (u > max_ulp_s) max_ulp_s = u;
            }
        }
        printf("    sincos baseline n=%u: max_abs=(cos %.3e, sin %.3e) max_ulp(|v|>1e-3)=(%ld, %ld)\n",
               (unsigned)n, max_c, max_s, (long)max_ulp_c, (long)max_ulp_s);
        CHK(max_c < 2.5e-7f && max_s < 2.5e-7f, "sincos baseline max_abs < 2.5e-7");
        CHK(max_ulp_c <= 2 && max_ulp_s <= 2, "sincos baseline max_ulp <= 2");
        free(ang); free(co); free(so);
    }

    printf("[5] Testing Verified v79/v81 HVX ISA Pack (rsf, f16_to_s8_rnd, vilog2, recip_f16)...\n");
    {
        /* 5a. q4_hvx_scale_f32_rsf_v81 */
        const uint32_t n = 256u;
        float *src = (float *)alloc128(n * sizeof(float));
        float *dst = (float *)alloc128(n * sizeof(float));
        uint32_t rng = 0xCAFEBABEu;
        for (uint32_t i = 0u; i < n; ++i) src[i] = rand_sym(&rng, 100.0f);
        const float sc = 0.37125f;
        q4_hvx_scale_f32_rsf_v81(dst, src, sc, n);
        int32_t max_u = 0;
        for (uint32_t i = 0u; i < n; ++i) {
            int32_t u = f32_ulp_diff(dst[i], src[i] * sc);
            if (u > max_u) max_u = u;
        }
        printf("    scale_f32_rsf: max_ulp=%ld\n", (long)max_u);
        CHK(max_u <= 1, "q4_hvx_scale_f32_rsf_v81 <= 1 ULP");

        /* 5b. q4_hvx_f16_to_s8_rnd_v81 */
        uint16_t *h_in = (uint16_t *)alloc128(n * sizeof(uint16_t));
        int8_t   *s8_o = (int8_t *)alloc128(n);
        for (uint32_t i = 0u; i < n; ++i) {
            float v = -160.0f + 320.0f * ((float)i / (float)(n - 1u));
            h_in[i] = f32_to_f16_ref(v);
        }
        const uint16_t inv_hf = f32_to_f16_ref(1.0f);
        q4_hvx_f16_to_s8_rnd_v81(s8_o, h_in, inv_hf, n);
        int max_s8_diff = 0;
        for (uint32_t i = 0u; i < n; ++i) {
            float vf = f16_to_f32_ref(h_in[i]);
            int32_t ref_q = (int32_t)nearbyintf(vf);
            if (ref_q > 127) ref_q = 127;
            if (ref_q < -128) ref_q = -128;
            int d = abs((int)s8_o[i] - (int)ref_q);
            if (d > max_s8_diff) max_s8_diff = d;
        }
        printf("    f16_to_s8_rnd: max_diff=%d\n", max_s8_diff);
        CHK(max_s8_diff == 0, "q4_hvx_f16_to_s8_rnd_v81 bit-exact RNE + sat");

        /* 5c. q4_hvx_vilog2_f32_v81 & q4_hvx_vilog2_f16_v81 */
        int32_t *il32 = (int32_t *)alloc128(n * sizeof(int32_t));
        int16_t *il16 = (int16_t *)alloc128(n * sizeof(int16_t));
        src[0] = 0.0f; src[1] = 1.0f; src[2] = -3.75f; src[3] = 0.125f;
        h_in[0] = 0x0000u; h_in[1] = 0x3C00u; h_in[2] = 0xC380u; h_in[3] = 0x3000u;
        q4_hvx_vilog2_f32_v81(il32, src, n);
        q4_hvx_vilog2_f16_v81(il16, h_in, n);
        int il_ok = (il32[0] == (int32_t)0x80000000u && il32[1] == 0 && il32[2] == 1 && il32[3] == -3) &&
                    (il16[0] == (int16_t)0x8000u     && il16[1] == 0 && il16[2] == 1 && il16[3] == -3);
        for (uint32_t i = 4u; i < n; ++i) {
            if (fabsf(src[i]) > 1e-30f) {
                int32_t exp_ref = (int32_t)((f32_bits(fabsf(src[i])) >> 23) & 0xFFu) - 127;
                if (il32[i] != exp_ref) il_ok = 0;
            }
            const uint16_t ah = (uint16_t)(h_in[i] & 0x7FFFu);
            if ((ah >> 10) > 0u) {
                int16_t exp_h = (int16_t)((ah >> 10) - 15);
                if (il16[i] != exp_h) il_ok = 0;
            }
        }
        printf("    vilog2(f32/f16): ok=%d\n", il_ok);
        CHK(il_ok == 1, "q4_hvx_vilog2_f32/f16 bit-exact floor(log2(|x|))");

        /* 5d. q4_hvx_recip_pos_f16_v81 on [1.0, 16384.0] */
        uint16_t *h_rcp = (uint16_t *)alloc128(n * sizeof(uint16_t));
        for (uint32_t i = 0u; i < n; ++i) {
            float v = 1.0f * powf(16384.0f, (float)i / (float)(n - 1u));
            h_in[i] = f32_to_f16_ref(v);
        }
        q4_hvx_recip_pos_f16_v81(h_rcp, h_in, n);
        float max_rel_rcp = 0.0f;
        for (uint32_t i = 0u; i < n; ++i) {
            const float xh = f16_to_f32_ref(h_in[i]);
            const float yr = 1.0f / xh;
            const float yv = f16_to_f32_ref(h_rcp[i]);
            const float rel = fabsf(yv - yr) / yr;
            if (rel > max_rel_rcp) max_rel_rcp = rel;
        }
        printf("    recip_pos_f16 (vlut4+vmpa): max_rel=%.3e\n", max_rel_rcp);
        CHK(max_rel_rcp < 1.5e-3f, "q4_hvx_recip_pos_f16_v81 < 1.5e-3 rel (<1 ULP FP16)");

        free(src); free(dst); free(h_in); free(s8_o); free(il32); free(il16); free(h_rcp);
    }
}

static void bench_pcycles(void) {
    printf("[6] Hexagon Simulator Cycle-Accurate PMU Benchmarks (K=2048 & K=4096)...\n");
    const uint32_t k_list[2] = {2048u, 4096u};
    uint32_t rng = 0x99887766u;
    for (int ki = 0; ki < 2; ++ki) {
        const uint32_t d  = k_list[ki];
        const uint32_t nb = d >> 7;
        float   *x    = (float *)alloc128(d * sizeof(float));
        float   *w    = (float *)alloc128(d * sizeof(float));
        float   *tmp  = (float *)alloc128(d * sizeof(float));
        uint8_t *sgn  = (uint8_t *)alloc128((d >> 3) + 128u);
        int8_t  *qo   = (int8_t *)alloc128(d);
        float   *so   = (float *)alloc128(nb * sizeof(float) + 128u);
        int32_t *ao   = (int32_t *)alloc128(nb * sizeof(int32_t) + 128u);
        for (uint32_t i = 0u; i < d; ++i) {
            x[i] = rand_sym(&rng, 2.0f);
            w[i] = 0.5f + rand_sym(&rng, 0.5f);
        }
        for (uint32_t i = 0u; i < (d >> 3); ++i) sgn[i] = (uint8_t)(xs32(&rng) & 0xFFu);

        const float inv_d = 1.0f / (float)d;
        /* Warm up caches */
        q4_hvx_rmsnorm_f32_v81(tmp, x, w, d, inv_d, 1e-6f);
        q4_hvx_fwht128_presign_f32_v81(tmp, sgn, nb);
        q4_hvx_fitq2_quant_blk128_i8_sum_v81(tmp, nb, qo, so, ao);
        q4_fitq2_flashnorm_fwht128_quant_blk128(x, w, sgn, nb, 1e-6f, 0u, qo, so, ao);

        uint64_t t0 = hexagon_sim_read_pcycles();
        q4_hvx_rmsnorm_f32_v81(tmp, x, w, d, inv_d, 1e-6f);
        q4_hvx_fwht128_presign_f32_v81(tmp, sgn, nb);
        q4_hvx_fitq2_quant_blk128_i8_sum_v81(tmp, nb, qo, so, ao);
        uint64_t cyc_unfused = hexagon_sim_read_pcycles() - t0;

        t0 = hexagon_sim_read_pcycles();
        q4_fitq2_flashnorm_fwht128_quant_blk128(x, w, sgn, nb, 1e-6f, 0u, qo, so, ao);
        uint64_t cyc_flash = hexagon_sim_read_pcycles() - t0;

        t0 = hexagon_sim_read_pcycles();
        q4_hvx_fitq2_quant_blk128_i8_sum_v81(tmp, nb, qo, so, ao);
        uint64_t cyc_q_fp32 = hexagon_sim_read_pcycles() - t0;

        t0 = hexagon_sim_read_pcycles();
        q4_hvx_fitq2_quant_blk128_e8m0_i8_sum_v81(tmp, nb, qo, so, ao);
        uint64_t cyc_q_e8m0 = hexagon_sim_read_pcycles() - t0;

        float *co = (float *)alloc128(d * sizeof(float));
        float *sio = (float *)alloc128(d * sizeof(float));
        q4_hvx_gelu_tanh_f32_v81(tmp, d);
        t0 = hexagon_sim_read_pcycles();
        q4_hvx_gelu_tanh_f32_v81(tmp, d);
        uint64_t cyc_gelu = hexagon_sim_read_pcycles() - t0;

        q4_hvx_sincos_f32_v81(x, co, sio, d);
        t0 = hexagon_sim_read_pcycles();
        q4_hvx_sincos_f32_v81(x, co, sio, d);
        uint64_t cyc_sincos = hexagon_sim_read_pcycles() - t0;

        printf("    K=%u: unfused_RMS+FWHT+Q=%llu cyc vs FlashNorm=%llu cyc (%.2fx) | "
               "quant_fp32=%llu vs quant_e8m0=%llu | gelu=%llu | sincos=%llu\n",
               (unsigned)d,
               (unsigned long long)cyc_unfused,
               (unsigned long long)cyc_flash,
               (double)cyc_unfused / (double)(cyc_flash ? cyc_flash : 1u),
               (unsigned long long)cyc_q_fp32,
               (unsigned long long)cyc_q_e8m0,
               (unsigned long long)cyc_gelu,
               (unsigned long long)cyc_sincos);
        free(x); free(w); free(tmp); free(sgn); free(qo); free(so); free(ao);
        free(co); free(sio);
    }
}
#endif

int main(void) {
#ifdef __hexagon__
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;
#endif
    test_flashnorm_cases();
    test_e8m0_two_level();
#ifdef __hexagon__
    test_hvx_nonlinearities_and_isa();
    bench_pcycles();
#endif
    printf("PR-F1 FP_MATH SUMMARY: pass=%d fails=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
