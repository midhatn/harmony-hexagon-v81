/* SPDX-License-Identifier: Apache-2.0 */
/* dsp/tests_sim/test_v41_tq_softmax_sim.c — Dual-target Hexagon v81/v79/v85
 * parity + pcycle harness for HVX vectorized tiled online softmax
 * (dsp/q4_turboquant_kv.c). Compares the HVX exp polynomial softmax against
 * exact scalar expf tile results over synthetic score tiles, and measures
 * scalar-vs-HVX tile pcycles. Synthetic inputs are for unit parity/pcycles only;
 * live SM8850 silicon is NOT verified offline. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#ifdef __hexagon__
#include <hexagon_sim_timer.h>
#include <hexagon_standalone.h>
static inline uint64_t read_pcyc(void) { return hexagon_sim_read_pcycles(); }
#else
static inline uint64_t read_pcyc(void) { return 0ULL; }
#endif
#define Q4_HEXAGON_SIM 1
#include "../q4_turboquant_kv.c"

static float g_scores[Q4_TQ_ATTN_TILE] __attribute__((aligned(128)));
static float g_ref_p[Q4_TQ_ATTN_TILE] __attribute__((aligned(128)));
static float g_hvx_p[Q4_TQ_ATTN_TILE] __attribute__((aligned(128)));
static uint32_t g_rng = 0xC0FFEE01u;
static uint32_t rng_next(void) { g_rng = g_rng * 1664525u + 1013904223u; return g_rng; }
static float rng_sym(float amp) { return (((float)(rng_next() >> 8)) * (1.0f / 8388608.0f) - 1.0f) * amp; }

static void scalar_softmax_ref(const float *scores, uint32_t cnt, float *m_run, float *l_run, float *out_alpha, float *out_p) {
    float tile_max = scores[0];
    for (uint32_t i = 1u; i < cnt; ++i) if (scores[i] > tile_max) tile_max = scores[i];
    const float m_old = *m_run;
    float m_new = (tile_max > m_old) ? tile_max : m_old;
    float alpha = 0.0f;
    if (*l_run > 0.0f) { float d = m_old - m_new; alpha = (d < -88.0f) ? 0.0f : expf(d); }
    float l_tile = 0.0f;
    for (uint32_t i = 0u; i < cnt; ++i) { float d = scores[i] - m_new; float p = (d < -88.0f) ? 0.0f : expf(d); out_p[i] = p; l_tile += p; }
    *m_run = m_new; *l_run = (*l_run) * alpha + l_tile; *out_alpha = alpha;
}

int main(void) {
    int pass = 0, fail = 0;
#ifdef __hexagon__
    SIM_ACQUIRE_HVX; SIM_SET_HVX_DOUBLE_MODE;
#endif
    double worst_cos = 1.0, worst_abs = 0.0, worst_rel = 0.0;
    uint64_t hvx_tile = 0ULL, scal_tile = 0ULL;
    for (int trial = 0; trial < 16; ++trial) {
        for (uint32_t i = 0u; i < Q4_TQ_ATTN_TILE; ++i) g_scores[i] = rng_sym(6.0f);
        float mr_s = -FLT_MAX, lr_s = 0.0f, a_s = 0.0f;
        memset(g_ref_p, 0, sizeof(g_ref_p));
        uint64_t s0 = read_pcyc();
        scalar_softmax_ref(g_scores, Q4_TQ_ATTN_TILE, &mr_s, &lr_s, &a_s, g_ref_p);
        uint64_t s1 = read_pcyc(); scal_tile += (s1 - s0);
        float mr_h_old = -FLT_MAX, lr_h_old = 0.0f;
        float a_h = 0.0f;
        memset(g_hvx_p, 0, sizeof(g_hvx_p));
        uint64_t h0 = read_pcyc();
        tq_online_softmax_tile(g_scores, Q4_TQ_ATTN_TILE, &mr_h_old, &lr_h_old, &a_h, g_hvx_p);
        uint64_t h1 = read_pcyc(); hvx_tile += (h1 - h0);
        double dot = 0.0, nr = 0.0, nh = 0.0;
        for (uint32_t i = 0u; i < Q4_TQ_ATTN_TILE; ++i) {
            double r = g_ref_p[i], h = g_hvx_p[i];
            double d = fabs(r - h); if (d > worst_abs) worst_abs = d;
            double rel = d / (r > 1e-30 ? r : 1e-30); if (rel > worst_rel) worst_rel = rel;
            dot += r * h; nr += r * r; nh += h * h;
        }
        double c = (nr > 0 && nh > 0) ? dot / (sqrt(nr) * sqrt(nh)) : 1.0;
        if (c < worst_cos) worst_cos = c;
        if (!(mr_h_old == mr_s)) fail++; else pass++;
        /* l_run compare with tolerance */
        if (fabs(lr_h_old - lr_s) > 1e-4 * (1.0 + lr_s)) fail++; else pass++;
    }
    printf("HVX softmax: worst_cos=%.12f worst_abs=%.3e worst_rel=%.3e | scalar_tile_pcyc=%llu hvx_tile_pcyc=%llu",
           worst_cos, worst_abs, worst_rel, (unsigned long long)scal_tile, (unsigned long long)hvx_tile);
    if (scal_tile > 0ULL && hvx_tile > 0ULL) printf(" | tile_speedup=%.3fx", (double)scal_tile / (double)hvx_tile);
    printf("\n");
    if (worst_cos < 0.9999999 || worst_abs > 1e-5) fail++; else pass++;
    /* Adversarial NaN / +Inf / -Inf / negative-y clamp regression (#294) */
    {
        for (uint32_t i = 0u; i < Q4_TQ_ATTN_TILE; ++i) g_scores[i] = (float)i * 0.25f - 4.0f;
        g_scores[0] = NAN;
        g_scores[1] = INFINITY;
        g_scores[2] = -INFINITY;
        g_scores[3] = 100.0f;
        float mr_adv = 10.0f, lr_adv = 1.0f, a_adv = 0.0f;
        memset(g_hvx_p, 0, sizeof(g_hvx_p));
        tq_online_softmax_tile(g_scores, Q4_TQ_ATTN_TILE, &mr_adv, &lr_adv, &a_adv, g_hvx_p);
        int adv_ok = isfinite(lr_adv) && lr_adv >= 0.0f;
        for (uint32_t i = 0u; i < Q4_TQ_ATTN_TILE; ++i) {
            if (!isfinite(g_hvx_p[i]) || g_hvx_p[i] < 0.0f || g_hvx_p[i] > 1.0001f) adv_ok = 0;
        }
        /* NaN lane (idx 0) must clamp to y=88 -> exp(-88) ~ 0, not wrap exponent bits */
        if (g_hvx_p[0] > 1e-30f) adv_ok = 0;
        if (!adv_ok) fail++; else pass++;
    }
    /* Negative y = m_new - score < 0 (when scores[0] is NaN and m_run=-FLT_MAX) */
    {
        for (uint32_t i = 0u; i < Q4_TQ_ATTN_TILE; ++i) g_scores[i] = 1.0f;
        g_scores[0] = NAN;
        float mr_adv = -FLT_MAX, lr_adv = 0.0f, a_adv = 0.0f;
        memset(g_hvx_p, 0, sizeof(g_hvx_p));
        tq_online_softmax_tile(g_scores, Q4_TQ_ATTN_TILE, &mr_adv, &lr_adv, &a_adv, g_hvx_p);
        int adv_ok = isfinite(lr_adv) && lr_adv >= 0.0f;
        for (uint32_t i = 0u; i < Q4_TQ_ATTN_TILE; ++i) {
            if (!isfinite(g_hvx_p[i]) || g_hvx_p[i] < 0.0f || g_hvx_p[i] > 1.0001f) adv_ok = 0;
        }
        if (g_hvx_p[0] > 1e-30f) adv_ok = 0;
        if (!adv_ok) fail++; else pass++;
    }
    printf("TQ SOFTMAX SIM SUMMARY: pass=%d fail=%d\n", pass, fail);
    return fail == 0 ? 0 : 1;
}
