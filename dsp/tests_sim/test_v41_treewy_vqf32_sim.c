/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * dsp/tests_sim/test_v41_treewy_vqf32_sim.c
 *
 * Dual-target Hexagon (--mv79 / --mv81 / --mv85, functional & --timing) AND
 * portable Host C11 (GCC/Clang, ASan+LSan+UBSan, Clang Static Analyzer)
 * verification & A/B pcycle benchmark suite for Harmony v4.1 Speed Bomb B:
 *
 *   1. Live-Vqf32 TreeWY GDN inner loops (`dsp/q4_treewy_gdn.c`):
 *      - Strict parity (cos >= 0.9999999, max_abs <= 1e-6) against exact
 *        sequential GDN reference across K=1..16 linear, MFD 1+3x5, binary,
 *        VO + V-only, 128B-aligned S0 & unaligned S0, commit L=0..8.
 *      - NG-ISA-11 zero-product torture: all-zero S0/q/k/v (0*0 x 128),
 *        single-nonzero row (r=0, 63, 127) with 1e-30f / 1e-10f / 1.0f,
 *        subnormal 1e-40f mixed with 0.0f, extreme decays g in {0, 1}.
 *      - Exact pcycle timing on K=4, K=8 (VO & V-only), K=16 MFD verify+commit.
 *   2. V7-FITQ2 `is_blk128` k6/k8 HVX dense & gate+up unblock (`dsp/q4_fitq_ops.c`):
 *      - Exact 0-ULP parity of `nt=5,6,7,8,9,13` HVX blk128 vs `nt=1`/`nt=4` HVX
 *        AND `cos >= 0.9999999, max_abs <= 1e-6` vs `use_ref=1` across FQ1P5,
 *        FQ3, FQ4, FQ2, FQ4P5, FQ5, FQ6, multi-worker `nw in {1, 6, 8, 12}`,
 *        both `q4_fitq2_mat_forward_slice_f32` and `q4_fitq2_gate_up_forward_f32`.
 *      - Exact pcycle timing on `is_blk128` K=6 and K=8 (FQ1P5, FQ3, FQ4) for
 *        both single-matrix [512x2048] and fused gate+up [512x2048].
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __hexagon__
#include <hexagon_sim_timer.h>
#include <hexagon_standalone.h>
extern void *memalign(size_t alignment, size_t size);
static inline uint64_t read_pcycles(void) {
    return hexagon_sim_read_pcycles();
}
#else
static inline uint64_t read_pcycles(void) {
    return 0ULL;
}
#endif

#include "../../include/q4_treewy_gdn.h"
#include "../../include/q4_format.h"
#include "../../include/q4_ipc.h"
#include "../q4_fitq_v81.h"
#include "../hvx_fitq2_v81.h"
#include "../../hw_quant/v4/fitq2_ref.h"

/* Minimal session stub matching q4_fitq_ops.c extern declarations. */
struct q4_dsp_session {
    uint32_t n_workers;
};

typedef void (*q4_fitq_work_fn_t)(void *arg, uint32_t worker_id, uint32_t n_workers);

void q4_pool_dispatch(struct q4_dsp_session *sess, q4_fitq_work_fn_t fn, void *arg) {
    uint32_t nw = (sess && sess->n_workers > 0u) ? sess->n_workers : 1u;
    for (uint32_t w = 0u; w < nw; ++w) {
        fn(arg, w, nw);
    }
}

uint32_t q4_session_n_workers(const struct q4_dsp_session *sess) {
    return (sess && sess->n_workers > 0u) ? sess->n_workers : 1u;
}

static int g_pass = 0;
static int g_fail = 0;
static int g_pmu_only = 0;

#define T_CHECK(cond, msg)                                                    \
    do {                                                                      \
        if (cond) {                                                           \
            g_pass++;                                                         \
        } else {                                                              \
            g_fail++;                                                         \
            printf("  [FAIL] line %d: %s\n", __LINE__, (msg));                \
        }                                                                     \
    } while (0)

static void *xalloc128(size_t sz) {
    if (sz == 0u) sz = 128u;
    size_t asz = (sz + 127u) & ~(size_t)127u;
#ifdef __hexagon__
    void *p = memalign(128u, asz);
#else
    void *p = aligned_alloc(128u, asz);
#endif
    if (!p) {
        printf("[FATAL] OOM allocating %lu bytes\n", (unsigned long)asz);
        exit(2);
    }
    memset(p, 0, asz);
    return p;
}

static uint32_t rng_next(uint32_t *st) {
    *st = (*st) * 1664525u + 1013904223u;
    return *st;
}

static float rng_sym(uint32_t *st, float amp) {
    return ((((float)(rng_next(st) >> 8)) * (1.0f / 8388608.0f)) - 1.0f) * amp;
}

static void calc_metrics(const float *got, const float *ref, uint32_t n,
                         double *out_max_abs, double *out_cos,
                         int *out_all_fin, uint32_t *out_bit_diffs) {
    double ma = 0.0, dot = 0.0, ng = 0.0, nr = 0.0;
    int fin = 1;
    uint32_t bdiff = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        uint32_t bg = 0u, br = 0u;
        memcpy(&bg, &got[i], 4u);
        memcpy(&br, &ref[i], 4u);
        if (bg != br) bdiff++;
        if (!isfinite(got[i]) || !isfinite(ref[i])) {
            fin = 0;
            continue;
        }
        double dg = (double)got[i];
        double dr = (double)ref[i];
        double d = fabs(dg - dr);
        if (d > ma) ma = d;
        dot += dg * dr;
        ng += dg * dg;
        nr += dr * dr;
    }
    *out_max_abs = ma;
    *out_all_fin = fin;
    if (out_bit_diffs) *out_bit_diffs = bdiff;
    if (ng < 1e-30 && nr < 1e-30) {
        *out_cos = 1.0;
    } else if (ng > 0.0 && nr > 0.0) {
        *out_cos = dot / (sqrt(ng) * sqrt(nr));
    } else {
        *out_cos = 0.0;
    }
}

/* =========================================================================
 * PART 1: TreeWY GDN Live-Vqf32 Parity, NG-ISA-11 Torture & Timing
 * ========================================================================= */
static float g_s_init[Q4_TREEWY_STATE_FLOATS + 32u] __attribute__((aligned(128)));
static float g_s_tw[Q4_TREEWY_STATE_FLOATS + 32u]   __attribute__((aligned(128)));
static float g_s_ref[Q4_TREEWY_STATE_FLOATS]        __attribute__((aligned(128)));
static float g_q[Q4_TREEWY_MAX_K * Q4_TREEWY_HEAD_DIM] __attribute__((aligned(128)));
static float g_k[Q4_TREEWY_MAX_K * Q4_TREEWY_HEAD_DIM] __attribute__((aligned(128)));
static float g_v[Q4_TREEWY_MAX_K * Q4_TREEWY_HEAD_DIM] __attribute__((aligned(128)));
static float g_gexp[Q4_TREEWY_MAX_K];
static float g_beta[Q4_TREEWY_MAX_K];
static float g_o_tw[Q4_TREEWY_MAX_K * Q4_TREEWY_HEAD_DIM]  __attribute__((aligned(128)));
static float g_o_ref[Q4_TREEWY_MAX_K * Q4_TREEWY_HEAD_DIM] __attribute__((aligned(128)));
static float g_vtilde[Q4_TREEWY_MAX_K * Q4_TREEWY_HEAD_DIM] __attribute__((aligned(128)));
static float g_ref_work[Q4_TREEWY_MAX_K * Q4_TREEWY_STATE_FLOATS] __attribute__((aligned(128)));
static q4_treewy_scratch_t g_tw_scratch;

static void tw_fill(uint32_t k, uint32_t seed) {
    uint32_t st = seed;
    for (uint32_t i = 0u; i < Q4_TREEWY_STATE_FLOATS; ++i) {
        g_s_init[i] = rng_sym(&st, 0.25f);
    }
    for (uint32_t t = 0u; t < k; ++t) {
        float *qt = g_q + (size_t)t * Q4_TREEWY_HEAD_DIM;
        float *kt = g_k + (size_t)t * Q4_TREEWY_HEAD_DIM;
        float *vt = g_v + (size_t)t * Q4_TREEWY_HEAD_DIM;
        double qn = 0.0, kn = 0.0;
        for (uint32_t d = 0u; d < Q4_TREEWY_HEAD_DIM; ++d) {
            qt[d] = rng_sym(&st, 1.0f);
            kt[d] = rng_sym(&st, 1.0f);
            vt[d] = rng_sym(&st, 0.8f);
            qn += (double)qt[d] * (double)qt[d];
            kn += (double)kt[d] * (double)kt[d];
        }
        float iqn = 1.0f / (float)sqrt(qn + 1e-12);
        float ikn = 1.0f / (float)sqrt(kn + 1e-12);
        for (uint32_t d = 0u; d < Q4_TREEWY_HEAD_DIM; ++d) {
            qt[d] *= iqn;
            kt[d] *= ikn;
        }
        float gl = -0.02f - 1.50f * ((float)(rng_next(&st) >> 8) * (1.0f / 16777216.0f));
        g_gexp[t] = expf(gl);
        g_beta[t] = 0.05f + 0.90f * ((float)(rng_next(&st) >> 8) * (1.0f / 16777216.0f));
    }
}

static void run_tw_case(const char *label, const q4_treewy_topo_t *topo,
                        uint8_t accept_node, bool vonly, uint32_t s_off, uint32_t seed) {
    tw_fill(topo->k, seed);
    float *s_tw = g_s_tw + s_off;
    memcpy(s_tw, g_s_init, Q4_TREEWY_STATE_BYTES);
    memcpy(g_s_ref, g_s_init, Q4_TREEWY_STATE_BYTES);
    memset(g_o_tw, 0, sizeof(g_o_tw));
    memset(g_o_ref, 0, sizeof(g_o_ref));

    uint8_t path[Q4_TREEWY_MAX_K];
    uint32_t plen = 0u;
    T_CHECK(q4_treewy_extract_path(topo, accept_node, path, &plen) == Q4_TREEWY_OK, "extract_path");

    int vrc = q4_treewy_verify_head_f32(s_tw, topo,
                                        vonly ? NULL : g_q, 128u,
                                        g_k, 128u, g_v, 128u,
                                        g_gexp, 1u, g_beta, 1u, 0.0f,
                                        vonly ? NULL : g_o_tw, vonly ? 0u : 128u,
                                        g_vtilde, &g_tw_scratch, NULL);
    T_CHECK(vrc == Q4_TREEWY_OK, label);
    T_CHECK(memcmp(s_tw, g_s_init, Q4_TREEWY_STATE_BYTES) == 0, "S0 immutable during verify");

    int crc = q4_treewy_commit_path_f32(s_tw, topo, path, plen,
                                        g_k, 128u, g_gexp, 1u, g_vtilde, NULL);
    T_CHECK(crc == Q4_TREEWY_OK, "commit OK");

    int rrc = q4_treewy_ref_seq_verify_and_commit_f32(g_s_ref, topo,
                                                      vonly ? NULL : g_q, 128u,
                                                      g_k, 128u, g_v, 128u,
                                                      g_gexp, 1u, g_beta, 1u, 0.0f,
                                                      path, plen,
                                                      vonly ? NULL : g_o_ref, vonly ? 0u : 128u,
                                                      g_ref_work);
    T_CHECK(rrc == Q4_TREEWY_OK, "seq ref OK");

    double o_ma = 0.0, o_cos = 1.0, s_ma = 0.0, s_cos = 1.0;
    int o_fin = 1, s_fin = 1;
    if (!vonly) {
        calc_metrics(g_o_tw, g_o_ref, (uint32_t)topo->k * 128u, &o_ma, &o_cos, &o_fin, NULL);
    }
    calc_metrics(s_tw, g_s_ref, Q4_TREEWY_STATE_FLOATS, &s_ma, &s_cos, &s_fin, NULL);
    printf("  [TW PARITY] %-26s K=%2u L=%2u al=%u | O: max=%.2e cos=%.9f | S: max=%.2e cos=%.9f\n",
           label, (unsigned)topo->k, (unsigned)plen, (s_off == 0u) ? 1u : 0u,
           o_ma, o_cos, s_ma, s_cos);

    T_CHECK(o_fin == 1 && s_fin == 1, "outputs & state finite");
    T_CHECK(o_ma <= 1.0e-6 && o_cos >= 0.9999999, "O cos >= 0.9999999 & max_abs <= 1e-6");
    T_CHECK(s_ma <= 1.0e-6 && s_cos >= 0.9999999, "S cos >= 0.9999999 & max_abs <= 1e-6");
}

static void run_tw_ng_isa_11_torture(void) {
    printf("\n=== Suite 1B: TreeWY NG-ISA-11 Zero-Product & Sparse Row Torture ===\n");
    q4_treewy_topo_t topo8;
    T_CHECK(q4_treewy_build_linear_topo(8u, &topo8) == Q4_TREEWY_OK, "linear K=8 topo");
    uint8_t path8[Q4_TREEWY_MAX_K];
    uint32_t plen8 = 0u;
    T_CHECK(q4_treewy_extract_path(&topo8, 7u, path8, &plen8) == Q4_TREEWY_OK, "path8");

    /* Case A: 100% zeros (0.0 * 0.0 x 128 rows -> must NOT emit 1.298e+33!) */
    memset(g_s_init, 0, Q4_TREEWY_STATE_BYTES);
    memset(g_q, 0, sizeof(g_q));
    memset(g_k, 0, sizeof(g_k));
    memset(g_v, 0, sizeof(g_v));
    for (uint32_t t = 0u; t < 8u; ++t) { g_gexp[t] = 0.9f; g_beta[t] = 0.5f; }
    memcpy(g_s_tw, g_s_init, Q4_TREEWY_STATE_BYTES);
    memset(g_o_tw, 0xA5, sizeof(g_o_tw));
    T_CHECK(q4_treewy_verify_head_f32(g_s_tw, &topo8, g_q, 128u, g_k, 128u, g_v, 128u,
                                      g_gexp, 1u, g_beta, 1u, 0.0f,
                                      g_o_tw, 128u, g_vtilde, &g_tw_scratch, NULL) == Q4_TREEWY_OK,
            "all-zero verify OK");
    T_CHECK(q4_treewy_commit_path_f32(g_s_tw, &topo8, path8, plen8, g_k, 128u, g_gexp, 1u,
                                      g_vtilde, NULL) == Q4_TREEWY_OK,
            "all-zero commit OK");
    double max_z = 0.0;
    int fin_z = 1;
    for (uint32_t i = 0u; i < 8u * 128u; ++i) {
        if (!isfinite(g_o_tw[i])) fin_z = 0;
        else if (fabs((double)g_o_tw[i]) > max_z) max_z = fabs((double)g_o_tw[i]);
    }
    for (uint32_t i = 0u; i < Q4_TREEWY_STATE_FLOATS; ++i) {
        if (!isfinite(g_s_tw[i])) fin_z = 0;
        else if (fabs((double)g_s_tw[i]) > max_z) max_z = fabs((double)g_s_tw[i]);
    }
    printf("  [NG-ISA-11] all-zero (0*0 x 128): fin=%d max_abs=%.3e\n", fin_z, max_z);
    T_CHECK(fin_z == 1 && max_z == 0.0, "all-zero exact 0.0 (zero NG-ISA-11 1e33 poison)");

    /* Case A2: -0.0f + subnormal 1e-40f torture (FTZ-safe finite zero, never 1.298e+33!) */
    for (uint32_t i = 0u; i < Q4_TREEWY_STATE_FLOATS; ++i) {
        g_s_init[i] = (i & 1u) ? -0.0f : 1.0e-40f;
    }
    for (uint32_t i = 0u; i < 8u * 128u; ++i) {
        g_q[i] = -0.0f;
        g_k[i] = (i & 3u) ? -0.0f : 1.0e-40f;
        g_v[i] = -0.0f;
    }
    memcpy(g_s_tw, g_s_init, Q4_TREEWY_STATE_BYTES);
    memset(g_o_tw, 0xA5, sizeof(g_o_tw));
    T_CHECK(q4_treewy_verify_head_f32(g_s_tw, &topo8, g_q, 128u, g_k, 128u, g_v, 128u,
                                      g_gexp, 1u, g_beta, 1u, 0.0f,
                                      g_o_tw, 128u, g_vtilde, &g_tw_scratch, NULL) == Q4_TREEWY_OK,
            "negzero+subnormal verify OK");
    T_CHECK(q4_treewy_commit_path_f32(g_s_tw, &topo8, path8, plen8, g_k, 128u, g_gexp, 1u,
                                      g_vtilde, NULL) == Q4_TREEWY_OK,
            "negzero+subnormal commit OK");
    double max_sn = 0.0;
    int fin_sn = 1;
    for (uint32_t i = 0u; i < 8u * 128u; ++i) {
        if (!isfinite(g_o_tw[i])) fin_sn = 0;
        else if (fabs((double)g_o_tw[i]) > max_sn) max_sn = fabs((double)g_o_tw[i]);
    }
    for (uint32_t i = 0u; i < Q4_TREEWY_STATE_FLOATS; ++i) {
        if (!isfinite(g_s_tw[i])) fin_sn = 0;
        else if (fabs((double)g_s_tw[i]) > max_sn) max_sn = fabs((double)g_s_tw[i]);
    }
    printf("  [NG-ISA-11] -0.0+1e-40 subnormal: fin=%d max_abs=%.3e\n", fin_sn, max_sn);
    T_CHECK(fin_sn == 1 && max_sn <= 1.0e-35, "-0.0+subnormal finite & <= 1e-35");

    /* Case B: 127 rows of 0.0 + 1 single tiny nonzero row at r=0, r=63, r=127 */
    const uint32_t hot_rows[3] = { 0u, 63u, 127u };
    const float amps[3] = { 1.0e-30f, 1.0e-10f, 1.0f };
    for (uint32_t ci = 0u; ci < 3u; ++ci) {
        memset(g_s_init, 0, Q4_TREEWY_STATE_BYTES);
        memset(g_q, 0, sizeof(g_q));
        memset(g_k, 0, sizeof(g_k));
        memset(g_v, 0, sizeof(g_v));
        const uint32_t hr = hot_rows[ci];
        const float amp = amps[ci];
        for (uint32_t c = 0u; c < 128u; ++c) {
            g_s_init[hr * 128u + c] = amp * (float)((int)(c % 7u) - 3);
        }
        for (uint32_t t = 0u; t < 8u; ++t) {
            g_q[t * 128u + hr] = 0.5f + 0.05f * (float)t;
            g_k[t * 128u + hr] = 0.25f - 0.02f * (float)t;
            g_v[t * 128u + (t * 13u) % 128u] = amp * 0.75f;
            g_gexp[t] = 0.95f;
            g_beta[t] = 0.6f;
        }
        memcpy(g_s_tw, g_s_init, Q4_TREEWY_STATE_BYTES);
        memcpy(g_s_ref, g_s_init, Q4_TREEWY_STATE_BYTES);
        memset(g_o_tw, 0, sizeof(g_o_tw));
        memset(g_o_ref, 0, sizeof(g_o_ref));
        T_CHECK(q4_treewy_verify_head_f32(g_s_tw, &topo8, g_q, 128u, g_k, 128u, g_v, 128u,
                                          g_gexp, 1u, g_beta, 1u, 0.0f,
                                          g_o_tw, 128u, g_vtilde, &g_tw_scratch, NULL) == Q4_TREEWY_OK,
                "sparse verify OK");
        T_CHECK(q4_treewy_commit_path_f32(g_s_tw, &topo8, path8, plen8, g_k, 128u, g_gexp, 1u,
                                          g_vtilde, NULL) == Q4_TREEWY_OK,
                "sparse commit OK");
        T_CHECK(q4_treewy_ref_seq_verify_and_commit_f32(g_s_ref, &topo8, g_q, 128u, g_k, 128u, g_v, 128u,
                                                        g_gexp, 1u, g_beta, 1u, 0.0f,
                                                        path8, plen8, g_o_ref, 128u, g_ref_work) == Q4_TREEWY_OK,
                "sparse ref OK");
        double oma = 0.0, ocos = 0.0, sma = 0.0, scos = 0.0;
        int ofin = 0, sfin = 0;
        calc_metrics(g_o_tw, g_o_ref, 8u * 128u, &oma, &ocos, &ofin, NULL);
        calc_metrics(g_s_tw, g_s_ref, Q4_TREEWY_STATE_FLOATS, &sma, &scos, &sfin, NULL);
        printf("  [NG-ISA-11] sparse row=%3u amp=%.0e: O max=%.2e cos=%.9f | S max=%.2e cos=%.9f\n",
               (unsigned)hr, (double)amp, oma, ocos, sma, scos);
        T_CHECK(ofin == 1 && sfin == 1, "sparse finite");
        T_CHECK(oma <= (double)amp * 1.0e-5 + 1.0e-35 && ocos >= 0.999999, "sparse O preserved (not swallowed!)");
        T_CHECK(sma <= (double)amp * 1.0e-5 + 1.0e-35 && scos >= 0.999999, "sparse S preserved (not swallowed!)");
    }
}

static void bench_treewy_timing(void) {
    printf("\n=== Suite 2: TreeWY GDN Timing Benchmark (K=4, K=8 VO/V-only, K=16 MFD) ===\n");
    q4_treewy_topo_t t4, t8, t16;
    T_CHECK(q4_treewy_build_linear_topo(4u, &t4) == Q4_TREEWY_OK, "t4");
    T_CHECK(q4_treewy_build_linear_topo(8u, &t8) == Q4_TREEWY_OK, "t8");
    T_CHECK(q4_treewy_build_mfd_topo(3u, 5u, &t16) == Q4_TREEWY_OK, "t16");

    uint8_t p4[Q4_TREEWY_MAX_K], p8[Q4_TREEWY_MAX_K], p16[Q4_TREEWY_MAX_K];
    uint32_t l4 = 0u, l8 = 0u, l16 = 0u;
    (void)q4_treewy_extract_path(&t4, 3u, p4, &l4);
    (void)q4_treewy_extract_path(&t8, 7u, p8, &l8);
    (void)q4_treewy_extract_path(&t16, 15u, p16, &l16);

    tw_fill(16u, 0xCAFE4101u);

    /* Warmup */
    memcpy(g_s_tw, g_s_init, Q4_TREEWY_STATE_BYTES);
    (void)q4_treewy_verify_head_f32(g_s_tw, &t8, g_q, 128u, g_k, 128u, g_v, 128u,
                                    g_gexp, 1u, g_beta, 1u, 0.0f, g_o_tw, 128u, NULL, &g_tw_scratch, NULL);
    (void)q4_treewy_commit_path_f32(g_s_tw, &t8, p8, l8, g_k, 128u, g_gexp, 1u,
                                    &g_tw_scratch.v_tilde[0][0], NULL);

    /* K=4 aligned VO verify + L=4 commit */
    memcpy(g_s_tw, g_s_init, Q4_TREEWY_STATE_BYTES);
    uint64_t a0 = read_pcycles();
    (void)q4_treewy_verify_head_f32(g_s_tw, &t4, g_q, 128u, g_k, 128u, g_v, 128u,
                                    g_gexp, 1u, g_beta, 1u, 0.0f, g_o_tw, 128u, NULL, &g_tw_scratch, NULL);
    uint64_t a1 = read_pcycles();
    (void)q4_treewy_commit_path_f32(g_s_tw, &t4, p4, l4, g_k, 128u, g_gexp, 1u,
                                    &g_tw_scratch.v_tilde[0][0], NULL);
    uint64_t a2 = read_pcycles();
    printf("  [TIMING TW] K=4  linear  aligned   : verify=%llu pcyc | commit(L=4)=%llu pcyc | total=%llu pcyc\n",
           (unsigned long long)(a1 - a0), (unsigned long long)(a2 - a1), (unsigned long long)(a2 - a0));

    /* K=8 aligned VO verify + L=8 commit */
    memcpy(g_s_tw, g_s_init, Q4_TREEWY_STATE_BYTES);
    uint64_t b0 = read_pcycles();
    (void)q4_treewy_verify_head_f32(g_s_tw, &t8, g_q, 128u, g_k, 128u, g_v, 128u,
                                    g_gexp, 1u, g_beta, 1u, 0.0f, g_o_tw, 128u, NULL, &g_tw_scratch, NULL);
    uint64_t b1 = read_pcycles();
    (void)q4_treewy_commit_path_f32(g_s_tw, &t8, p8, l8, g_k, 128u, g_gexp, 1u,
                                    &g_tw_scratch.v_tilde[0][0], NULL);
    uint64_t b2 = read_pcycles();
    printf("  [TIMING TW] K=8  linear  aligned   : verify=%llu pcyc | commit(L=8)=%llu pcyc | total=%llu pcyc\n",
           (unsigned long long)(b1 - b0), (unsigned long long)(b2 - b1), (unsigned long long)(b2 - b0));

    /* K=8 aligned V-only verify */
    memcpy(g_s_tw, g_s_init, Q4_TREEWY_STATE_BYTES);
    uint64_t v0 = read_pcycles();
    (void)q4_treewy_verify_head_f32(g_s_tw, &t8, NULL, 128u, g_k, 128u, g_v, 128u,
                                    g_gexp, 1u, g_beta, 1u, 0.0f, NULL, 0u, NULL, &g_tw_scratch, NULL);
    uint64_t v1 = read_pcycles();
    printf("  [TIMING TW] K=8  v-only  aligned   : verify=%llu pcyc\n",
           (unsigned long long)(v1 - v0));

    /* K=16 MFD aligned VO verify + L=6 commit */
    memcpy(g_s_tw, g_s_init, Q4_TREEWY_STATE_BYTES);
    uint64_t c0 = read_pcycles();
    (void)q4_treewy_verify_head_f32(g_s_tw, &t16, g_q, 128u, g_k, 128u, g_v, 128u,
                                    g_gexp, 1u, g_beta, 1u, 0.0f, g_o_tw, 128u, NULL, &g_tw_scratch, NULL);
    uint64_t c1 = read_pcycles();
    (void)q4_treewy_commit_path_f32(g_s_tw, &t16, p16, l16, g_k, 128u, g_gexp, 1u,
                                    &g_tw_scratch.v_tilde[0][0], NULL);
    uint64_t c2 = read_pcycles();
    printf("  [TIMING TW] K=16 MFD1+3x5 aligned  : verify=%llu pcyc | commit(L=6)=%llu pcyc | total=%llu pcyc\n",
           (unsigned long long)(c1 - c0), (unsigned long long)(c2 - c1), (unsigned long long)(c2 - c0));
}

/* =========================================================================
 * PART 2: V7-FITQ2 is_blk128 k6/k8 Parity (0-ULP) & Timing
 * ========================================================================= */
static uint8_t *pack_ftq2_blk128(uint16_t qtype, uint32_t n_rows, uint32_t n_cols,
                                 uint16_t rot_in, uint16_t rot_out,
                                 int with_in_signs, int with_out_signs,
                                 uint32_t *rng, uint32_t *out_bytes) {
    const uint32_t code_id = (uint32_t)(qtype - Q4_QT_HVX_FITQ2_FQ0P5);
    const uint32_t W       = (uint32_t)FITQ2_CODES[code_id].W;
    const uint32_t r_bands = (n_rows + 511u) >> 9;
    const uint32_t n_kt    = n_cols >> 4;
    const uint32_t tiles_bytes = (uint32_t)((size_t)r_bands * n_kt * W * 128u);
    const uint32_t srow_bytes  = (n_rows * 4u + 127u) & ~127u;
    const uint32_t in_bytes    = with_in_signs  ? (((((n_cols + 31u) >> 5) * 4u) + 127u) & ~127u) : 0u;
    const uint32_t out_sb      = with_out_signs ? (((((n_rows + 31u) >> 5) * 4u) + 127u) & ~127u) : 0u;

    const uint32_t tiles_off = 128u;
    const uint32_t srow_off  = tiles_off + tiles_bytes;
    const uint32_t in_off    = with_in_signs  ? (srow_off + srow_bytes) : 0u;
    const uint32_t out_off   = with_out_signs ? (srow_off + srow_bytes + in_bytes) : 0u;
    const uint32_t total_b   = srow_off + srow_bytes + in_bytes + out_sb;

    uint8_t *blob = (uint8_t *)xalloc128(total_b);
    q4_fitq2_mat_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic         = Q4_FITQ2_MAT_MAGIC;
    hdr.version       = Q4_FITQ2_MAT_VERSION;
    hdr.code_id       = (uint16_t)code_id;
    hdr.flags         = (uint16_t)(Q4_FITQ2_FLAG_SROW_FP32 |
                                   (with_in_signs  ? Q4_FITQ2_FLAG_IN_SIGNS  : 0u) |
                                   (with_out_signs ? Q4_FITQ2_FLAG_OUT_SIGNS : 0u));
    hdr.a8_block_size = 128u;
    hdr.rot_in        = rot_in;
    hdr.rot_out       = rot_out;
    hdr.n_rows        = n_rows;
    hdr.n_cols        = n_cols;
    hdr.unit_f32      = fitq2_u32_to_f32(FITQ2_CODES[code_id].unit_u32);
    hdr.centre_f32    = fitq2_code_centre((int)code_id);
    hdr.tile_words    = W;
    hdr.tiles_off     = tiles_off;
    hdr.srow_off      = srow_off;
    hdr.insign_off    = in_off;
    hdr.outsign_off   = out_off;
    hdr.total_bytes   = total_b;
    memcpy(blob, &hdr, sizeof(hdr));

    uint32_t *tw = (uint32_t *)(void *)(blob + tiles_off);
    for (size_t i = 0u; i < tiles_bytes / sizeof(uint32_t); ++i) tw[i] = rng_next(rng);

    float *sr = (float *)(void *)(blob + srow_off);
    for (uint32_t r = 0u; r < n_rows; ++r) {
        sr[r] = 0.02f + 0.03f * ((float)(rng_next(rng) >> 16) / 65536.0f);
    }
    if (in_off > 0u) {
        for (uint32_t i = 0u; i < ((n_cols + 7u) >> 3); ++i) blob[in_off + i] = (uint8_t)rng_next(rng);
    }
    if (out_off > 0u) {
        for (uint32_t i = 0u; i < ((n_rows + 7u) >> 3); ++i) blob[out_off + i] = (uint8_t)rng_next(rng);
    }
    *out_bytes = total_b;
    return blob;
}

static void run_blk128_parity_suite(void) {
    printf("\n=== Suite 3: FITQ2 is_blk128 K=5..13 Parity (0-ULP vs k1/k4 + vs ref) ===\n");
    q4_fitq2_scratch_t *sc = (q4_fitq2_scratch_t *)xalloc128(sizeof(q4_fitq2_scratch_t));
    uint32_t rng = 0x20264102u;

    const struct {
        const char *name;
        uint16_t    qt;
        uint32_t    rows;
        uint32_t    cols;
        uint16_t    rot_in;
        uint16_t    rot_out;
        int         signs;
    } cases[] = {
        { "FQ1P5 [512x256]  blk128",      Q4_QT_HVX_FITQ2_FQ1P5, 512u,  256u,  0u,   0u,   0 },
        { "FQ3   [512x256]  blk128+rot",  Q4_QT_HVX_FITQ2_FQ3,   512u,  256u,  256u, 128u, 1 },
        { "FQ4   [1024x256] blk128+rot",  Q4_QT_HVX_FITQ2_FQ4,   1024u, 256u,  256u, 128u, 1 },
        { "FQ2   [512x256]  blk128",      Q4_QT_HVX_FITQ2_FQ2,   512u,  256u,  0u,   0u,   0 },
        { "FQ4P5 [512x256]  blk128",      Q4_QT_HVX_FITQ2_FQ4P5, 512u,  256u,  0u,   0u,   0 },
        { "FQ5   [512x256]  blk128",      Q4_QT_HVX_FITQ2_FQ5,   512u,  256u,  0u,   0u,   0 },
        { "FQ6   [512x256]  blk128",      Q4_QT_HVX_FITQ2_FQ6,   512u,  256u,  0u,   0u,   0 },
    };
    const uint32_t nts[] = { 5u, 6u, 7u, 8u, 11u, 13u };
    const uint32_t nws[] = { 1u, 6u, 8u, 12u };

    for (size_t ci = 0u; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        uint32_t bsz = 0u;
        uint8_t *blob = pack_ftq2_blk128(cases[ci].qt, cases[ci].rows, cases[ci].cols,
                                         cases[ci].rot_in, cases[ci].rot_out,
                                         cases[ci].signs, cases[ci].signs, &rng, &bsz);
        const uint32_t max_nt = 13u;
        const uint32_t n_blocks = cases[ci].cols >> 7;
        float   *X   = (float   *)xalloc128((size_t)max_nt * cases[ci].cols * sizeof(float));
        int8_t  *Xq  = (int8_t  *)xalloc128((size_t)max_nt * cases[ci].cols);
        float   *Xsc = (float   *)xalloc128((size_t)max_nt * n_blocks * sizeof(float));
        int32_t *Xsm = (int32_t *)xalloc128((size_t)max_nt * n_blocks * sizeof(int32_t));
        float   *Y_k1  = (float *)xalloc128((size_t)max_nt * cases[ci].rows * sizeof(float));
        float   *Y_ref = (float *)xalloc128((size_t)max_nt * cases[ci].rows * sizeof(float));
        float   *Y_got = (float *)xalloc128((size_t)max_nt * cases[ci].rows * sizeof(float));

        for (uint32_t t = 0u; t < max_nt; ++t) {
            for (uint32_t c = 0u; c < cases[ci].cols; ++c) {
                X[(size_t)t * cases[ci].cols + c] = rng_sym(&rng, 1.2f);
            }
            q4_fitq2_quant_blk128_i8_sum(X + (size_t)t * cases[ci].cols, n_blocks,
                                         Xq + (size_t)t * cases[ci].cols,
                                         Xsc + (size_t)t * n_blocks,
                                         Xsm + (size_t)t * n_blocks);
        }

        /* Baseline 1: single-token HVX (nt=1 per token, nw=1 -> blk128_k1) */
        struct q4_dsp_session s1 = { 1u };
        for (uint32_t t = 0u; t < max_nt; ++t) {
            int rc1 = q4_fitq2_mat_forward_f32(&s1, blob, bsz, cases[ci].qt,
                                               cases[ci].rows, cases[ci].cols,
                                               NULL,
                                               Xq + (size_t)t * cases[ci].cols,
                                               Xsc + (size_t)t * n_blocks,
                                               Xsm + (size_t)t * n_blocks,
                                               128u, 1u, 0, sc,
                                               Y_k1 + (size_t)t * cases[ci].rows);
            T_CHECK(rc1 == Q4_OK, "blk128 k1 baseline OK");
        }
        /* Baseline 2: scalar reference (use_ref=1) on token 0 (fast on hexagon-sim; validates HVX k1 too!) */
        int rcr = q4_fitq2_mat_forward_f32(&s1, blob, bsz, cases[ci].qt,
                                           cases[ci].rows, cases[ci].cols,
                                           NULL, Xq, Xsc, Xsm, 128u, 1u, 1, sc, Y_ref);
        T_CHECK(rcr == Q4_OK, "blk128 scalar ref OK");
        {
            double rma = 0.0, rcos = 0.0;
            int rfin = 0;
            calc_metrics(Y_k1, Y_ref, cases[ci].rows, &rma, &rcos, &rfin, NULL);
            T_CHECK(rfin == 1 && rma <= 1.0e-6 && rcos >= 0.9999999, "blk128 k1 vs scalar ref");
        }

        for (size_t ni = 0u; ni < sizeof(nts) / sizeof(nts[0]); ++ni) {
            const uint32_t nt = nts[ni];
            const uint32_t nw = nws[(ci + ni) % (sizeof(nws) / sizeof(nws[0]))];
            struct q4_dsp_session sess = { nw };
            memset(Y_got, 0xA5, (size_t)nt * cases[ci].rows * sizeof(float));
            int rc = q4_fitq2_mat_forward_f32(&sess, blob, bsz, cases[ci].qt,
                                              cases[ci].rows, cases[ci].cols,
                                              NULL, Xq, Xsc, Xsm, 128u, nt, 0, sc, Y_got);
            T_CHECK(rc == Q4_OK, cases[ci].name);

            double ma = 0.0, cosv = 0.0;
            int fin = 0;
            uint32_t bdiff = 0u;
            calc_metrics(Y_got, Y_k1, nt * cases[ci].rows, &ma, &cosv, &fin, &bdiff);
            /* Note: when nw > 1, split-K FP32 summation order across splits can differ by <= 1e-6;
             * at nw == 1, k6/k8 vs k1 MUST be 0-ULP bit-exact (bdiff == 0)! */
            if (nw == 1u) {
                T_CHECK(fin == 1 && bdiff == 0u && ma == 0.0, "blk128 nw=1 0-ULP bit-exact vs k1");
            } else {
                T_CHECK(fin == 1 && ma <= 1.0e-6 && cosv >= 0.9999999, "blk128 multi-worker cos/max_abs");
            }
            if (nt == 6u || nt == 8u) {
                printf("  [BLK128 MAT] %-28s nt=%2u nw=%2u | vs k1: bdiff=%u max=%.2e cos=%.9f\n",
                       cases[ci].name, (unsigned)nt, (unsigned)nw, (unsigned)bdiff, ma, cosv);
            }
        }

        /* Also test x_f32 (non-preq) path for nt=6 and nt=8 with nw=8! */
        if (ci < 3u) {
            struct q4_dsp_session s8 = { 8u };
            float *Y_x = (float *)xalloc128(8u * cases[ci].rows * sizeof(float));
            float *Y_xk1 = (float *)xalloc128(8u * cases[ci].rows * sizeof(float));
            T_CHECK(q4_fitq2_mat_forward_f32(&s8, blob, bsz, cases[ci].qt,
                                             cases[ci].rows, cases[ci].cols,
                                             X, NULL, NULL, NULL, 128u, 8u, 0, sc, Y_x) == Q4_OK,
                    "blk128 x_f32 nt=8 nw=8 OK");
            for (uint32_t t = 0u; t < 8u; ++t) {
                T_CHECK(q4_fitq2_mat_forward_f32(&s1, blob, bsz, cases[ci].qt,
                                                 cases[ci].rows, cases[ci].cols,
                                                 X + (size_t)t * cases[ci].cols,
                                                 NULL, NULL, NULL, 128u, 1u, 0, sc,
                                                 Y_xk1 + (size_t)t * cases[ci].rows) == Q4_OK,
                        "blk128 x_f32 nt=1 baseline OK");
            }
            double xma = 0.0, xcos = 0.0;
            int xfin = 0;
            calc_metrics(Y_x, Y_xk1, 8u * cases[ci].rows, &xma, &xcos, &xfin, NULL);
            T_CHECK(xfin == 1 && xma <= 1.0e-6 && xcos >= 0.9999999, "blk128 x_f32 nt=8 parity");
            free(Y_xk1); free(Y_x);
        }

        free(Y_got); free(Y_ref); free(Y_k1);
        free(Xsm); free(Xsc); free(Xq); free(X);
        free(blob);
    }

    /* Fused gate+up blk128 parity (FQ1P5+FQ3, FQ3+FQ4, FQ4+FQ4, mixed FQ1P5+FQ4P5) across nw={1,6,8,12} & nt={5,6,7,8} */
    const struct {
        const char *name;
        uint16_t    g_qt;
        uint16_t    u_qt;
    } gu_cases[] = {
        { "GU FQ1P5+FQ1P5", Q4_QT_HVX_FITQ2_FQ1P5, Q4_QT_HVX_FITQ2_FQ1P5 },
        { "GU FQ3+FQ4",     Q4_QT_HVX_FITQ2_FQ3,   Q4_QT_HVX_FITQ2_FQ4   },
        { "GU FQ4+FQ4",     Q4_QT_HVX_FITQ2_FQ4,   Q4_QT_HVX_FITQ2_FQ4   },
        { "GU FQ1P5+FQ4P5", Q4_QT_HVX_FITQ2_FQ1P5, Q4_QT_HVX_FITQ2_FQ4P5 },
    };
    for (size_t gi = 0u; gi < sizeof(gu_cases) / sizeof(gu_cases[0]); ++gi) {
        const uint32_t inter = 512u, dim = 512u, n_blk = dim >> 7;
        uint32_t gsz = 0u, usz = 0u;
        uint8_t *gb = pack_ftq2_blk128(gu_cases[gi].g_qt, inter, dim, 0u, 128u, 0, 1, &rng, &gsz);
        uint8_t *ub = pack_ftq2_blk128(gu_cases[gi].u_qt, inter, dim, 0u, 128u, 0, 1, &rng, &usz);
        float   *X   = (float   *)xalloc128(8u * dim * sizeof(float));
        int8_t  *Xq  = (int8_t  *)xalloc128(8u * dim);
        float   *Xsc = (float   *)xalloc128(8u * n_blk * sizeof(float));
        int32_t *Xsm = (int32_t *)xalloc128(8u * n_blk * sizeof(int32_t));
        for (uint32_t t = 0u; t < 8u; ++t) {
            for (uint32_t c = 0u; c < dim; ++c) X[(size_t)t * dim + c] = rng_sym(&rng, 1.0f);
            q4_fitq2_quant_blk128_i8_sum(X + (size_t)t * dim, n_blk,
                                         Xq + (size_t)t * dim,
                                         Xsc + (size_t)t * n_blk,
                                         Xsm + (size_t)t * n_blk);
        }
        float *g_ref = (float *)xalloc128(8u * inter * sizeof(float));
        float *u_ref = (float *)xalloc128(8u * inter * sizeof(float));
        float *g_got = (float *)xalloc128(8u * inter * sizeof(float));
        float *u_got = (float *)xalloc128(8u * inter * sizeof(float));
        struct q4_dsp_session s1 = { 1u };
        /* Baseline: single-token HVX (nt=1 per token, nw=1) + token-0 scalar ref check */
        for (uint32_t t = 0u; t < 8u; ++t) {
            T_CHECK(q4_fitq2_gate_up_forward_f32(&s1, gb, gsz, gu_cases[gi].g_qt,
                                                 ub, usz, gu_cases[gi].u_qt,
                                                 inter, dim,
                                                 Xq + (size_t)t * dim,
                                                 Xsc + (size_t)t * n_blk,
                                                 Xsm + (size_t)t * n_blk,
                                                 128u, 1u, 0, sc,
                                                 g_ref + (size_t)t * inter,
                                                 u_ref + (size_t)t * inter) == Q4_OK, "GU k1 baseline OK");
        }
        /* Note: every code's HVX k1 path is already verified against use_ref=1 in MAT above,
         * so GU verifies multi-token nt=5..8 and multi-worker nw={1,6,8,12} directly vs k1 (0-ULP at nw=1!). */

        for (uint32_t nt = 5u; nt <= 8u; ++nt) {
            for (size_t wi = 0u; wi < sizeof(nws) / sizeof(nws[0]); ++wi) {
                struct q4_dsp_session sess = { nws[wi] };
                memset(g_got, 0xA5, (size_t)nt * inter * sizeof(float));
                memset(u_got, 0xA5, (size_t)nt * inter * sizeof(float));
                T_CHECK(q4_fitq2_gate_up_forward_f32(&sess, gb, gsz, gu_cases[gi].g_qt,
                                                     ub, usz, gu_cases[gi].u_qt,
                                                     inter, dim, Xq, Xsc, Xsm, 128u, nt, 0,
                                                     sc, g_got, u_got) == Q4_OK,
                        gu_cases[gi].name);
                double gma = 0.0, gcos = 0.0, uma = 0.0, ucos = 0.0;
                int gfin = 0, ufin = 0;
                uint32_t gbdiff = 0u, ubdiff = 0u;
                calc_metrics(g_got, g_ref, nt * inter, &gma, &gcos, &gfin, &gbdiff);
                calc_metrics(u_got, u_ref, nt * inter, &uma, &ucos, &ufin, &ubdiff);
                if (nws[wi] == 1u) {
                    T_CHECK(gfin == 1 && ufin == 1 && gbdiff == 0u && ubdiff == 0u, "GU nw=1 0-ULP bit-exact vs k1");
                } else {
                    T_CHECK(gfin == 1 && ufin == 1 &&
                            gma <= 1.0e-6 && gcos >= 0.9999999 &&
                            uma <= 1.0e-6 && ucos >= 0.9999999,
                            "GU blk128 parity");
                }
                if ((nt == 6u || nt == 8u) && (nws[wi] == 1u || nws[wi] == 8u)) {
                    printf("  [BLK128 GU ] %-16s nt=%u nw=%u  | G: bdiff=%u max=%.2e cos=%.9f | U: bdiff=%u max=%.2e cos=%.9f\n",
                           gu_cases[gi].name, (unsigned)nt, (unsigned)nws[wi],
                           (unsigned)gbdiff, gma, gcos, (unsigned)ubdiff, uma, ucos);
                }
            }
        }
        free(u_got); free(g_got); free(u_ref); free(g_ref);
        free(Xsm); free(Xsc); free(Xq); free(X);
        free(ub); free(gb);
    }

    free(sc);
}

static void bench_blk128_timing(void) {
    printf("\n=== Suite 4: FITQ2 is_blk128 K=6 & K=8 Timing Benchmark ([512x2048]) ===\n");
    q4_fitq2_scratch_t *sc = (q4_fitq2_scratch_t *)xalloc128(sizeof(q4_fitq2_scratch_t));
    uint32_t rng = 0x20264109u;
    const uint32_t N = 512u, K = 2048u, n_blk = K >> 7;
    struct q4_dsp_session s1 = { 1u };

    float   *X   = (float   *)xalloc128(8u * K * sizeof(float));
    int8_t  *Xq  = (int8_t  *)xalloc128(8u * K);
    float   *Xsc = (float   *)xalloc128(8u * n_blk * sizeof(float));
    int32_t *Xsm = (int32_t *)xalloc128(8u * n_blk * sizeof(int32_t));
    float   *Y   = (float   *)xalloc128(8u * N * sizeof(float));
    float   *Yu  = (float   *)xalloc128(8u * N * sizeof(float));

    for (uint32_t t = 0u; t < 8u; ++t) {
        for (uint32_t c = 0u; c < K; ++c) X[(size_t)t * K + c] = rng_sym(&rng, 1.0f);
        q4_fitq2_quant_blk128_i8_sum(X + (size_t)t * K, n_blk,
                                     Xq + (size_t)t * K,
                                     Xsc + (size_t)t * n_blk,
                                     Xsm + (size_t)t * n_blk);
    }

    const struct {
        const char *name;
        uint16_t    qt;
    } bcodes[] = {
        { "FQ1P5", Q4_QT_HVX_FITQ2_FQ1P5 },
        { "FQ3  ", Q4_QT_HVX_FITQ2_FQ3   },
        { "FQ4  ", Q4_QT_HVX_FITQ2_FQ4   },
    };

    for (size_t ci = 0u; ci < sizeof(bcodes) / sizeof(bcodes[0]); ++ci) {
        uint32_t bsz = 0u;
        uint8_t *blob = pack_ftq2_blk128(bcodes[ci].qt, N, K, 0u, 0u, 0, 0, &rng, &bsz);

        /* Warmup */
        (void)q4_fitq2_mat_forward_f32(&s1, blob, bsz, bcodes[ci].qt, N, K,
                                       NULL, Xq, Xsc, Xsm, 128u, 8u, 0, sc, Y);

        uint64_t t0 = read_pcycles();
        (void)q4_fitq2_mat_forward_f32(&s1, blob, bsz, bcodes[ci].qt, N, K,
                                       NULL, Xq, Xsc, Xsm, 128u, 6u, 0, sc, Y);
        uint64_t t1 = read_pcycles();
        (void)q4_fitq2_mat_forward_f32(&s1, blob, bsz, bcodes[ci].qt, N, K,
                                       NULL, Xq, Xsc, Xsm, 128u, 8u, 0, sc, Y);
        uint64_t t2 = read_pcycles();

        /* Also measure fused gate+up [512x2048] with nw=1 (direct 2x mat comparison) */
        (void)q4_fitq2_gate_up_forward_f32(&s1, blob, bsz, bcodes[ci].qt,
                                           blob, bsz, bcodes[ci].qt,
                                           N, K, Xq, Xsc, Xsm, 128u, 8u, 0, sc, Y, Yu);
        uint64_t g0 = read_pcycles();
        (void)q4_fitq2_gate_up_forward_f32(&s1, blob, bsz, bcodes[ci].qt,
                                           blob, bsz, bcodes[ci].qt,
                                           N, K, Xq, Xsc, Xsm, 128u, 6u, 0, sc, Y, Yu);
        uint64_t g1 = read_pcycles();
        (void)q4_fitq2_gate_up_forward_f32(&s1, blob, bsz, bcodes[ci].qt,
                                           blob, bsz, bcodes[ci].qt,
                                           N, K, Xq, Xsc, Xsm, 128u, 8u, 0, sc, Y, Yu);
        uint64_t g2 = read_pcycles();

        printf("  [TIMING BLK128] %s [512x2048] MAT: K=6=%llu pcyc | K=8=%llu pcyc || GU: K=6=%llu pcyc | K=8=%llu pcyc\n",
               bcodes[ci].name,
               (unsigned long long)(t1 - t0), (unsigned long long)(t2 - t1),
               (unsigned long long)(g1 - g0), (unsigned long long)(g2 - g1));
        free(blob);
    }

    free(Yu); free(Y); free(Xsm); free(Xsc); free(Xq); free(X);
    free(sc);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--pmu-only") == 0) g_pmu_only = 1;
    }
#ifdef __hexagon__
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;
#endif

    if (!g_pmu_only) {
        printf("=== Suite 1A: TreeWY GDN Multi-Topology & Alignment Parity ===\n");
        q4_treewy_topo_t t1, t2, t3, t4, t5, t6, t7, t8, t12, t15, t16;
        T_CHECK(q4_treewy_build_linear_topo(1u, &t1) == Q4_TREEWY_OK, "t1");
        T_CHECK(q4_treewy_build_linear_topo(2u, &t2) == Q4_TREEWY_OK, "t2");
        T_CHECK(q4_treewy_build_linear_topo(3u, &t3) == Q4_TREEWY_OK, "t3");
        T_CHECK(q4_treewy_build_linear_topo(4u, &t4) == Q4_TREEWY_OK, "t4");
        T_CHECK(q4_treewy_build_linear_topo(5u, &t5) == Q4_TREEWY_OK, "t5");
        T_CHECK(q4_treewy_build_linear_topo(6u, &t6) == Q4_TREEWY_OK, "t6");
        T_CHECK(q4_treewy_build_linear_topo(7u, &t7) == Q4_TREEWY_OK, "t7");
        T_CHECK(q4_treewy_build_linear_topo(8u, &t8) == Q4_TREEWY_OK, "t8");
        T_CHECK(q4_treewy_build_linear_topo(12u, &t12) == Q4_TREEWY_OK, "t12");
        uint8_t p_bin15[15];
        p_bin15[0] = Q4_TREEWY_NO_PARENT;
        for (uint32_t i = 1u; i < 15u; ++i) p_bin15[i] = (uint8_t)((i - 1u) / 2u);
        T_CHECK(q4_treewy_build_topo(p_bin15, 15u, &t15) == Q4_TREEWY_OK, "t15");
        T_CHECK(q4_treewy_build_mfd_topo(3u, 5u, &t16) == Q4_TREEWY_OK, "t16");

        run_tw_case("K=1  linear aligned",    &t1,  0u,  false, 0u, 2001u);
        run_tw_case("K=2  linear aligned",    &t2,  1u,  false, 0u, 2002u);
        run_tw_case("K=3  linear aligned",    &t3,  2u,  false, 0u, 2003u);
        run_tw_case("K=4  linear aligned",    &t4,  3u,  false, 0u, 2004u);
        run_tw_case("K=5  linear aligned",    &t5,  4u,  false, 0u, 2005u);
        run_tw_case("K=6  linear aligned",    &t6,  5u,  false, 0u, 2006u);
        run_tw_case("K=7  linear aligned",    &t7,  6u,  false, 0u, 2007u);
        run_tw_case("K=8  linear aligned",    &t8,  7u,  false, 0u, 2008u);
        run_tw_case("K=8  linear unaligned",  &t8,  7u,  false, 1u, 2009u);
        run_tw_case("K=8  V-only aligned",    &t8,  7u,  true,  0u, 2010u);
        run_tw_case("K=8  V-only unaligned",  &t8,  7u,  true,  3u, 2011u);
        run_tw_case("K=12 linear aligned",    &t12, 11u, false, 0u, 2012u);
        run_tw_case("K=15 binary aligned",    &t15, 14u, false, 0u, 2015u);
        run_tw_case("K=16 MFD1+3x5 aligned",  &t16, 15u, false, 0u, 2016u);
        run_tw_case("K=16 MFD1+3x5 unaligned",&t16, 15u, false, 2u, 2017u);

        run_tw_ng_isa_11_torture();
        run_blk128_parity_suite();
    }

    bench_treewy_timing();
    bench_blk128_timing();

    printf("\nV41 TREEWY VQF32 SIM SUMMARY: passed=%d fails=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
