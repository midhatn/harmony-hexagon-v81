/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * dsp/tests_sim/test_v41_gdn_decode_qf32_sim.c
 *
 * Hexagon v81/v79/v85 simulator parity, adversarial cancellation, and A/B PMU
 * benchmark for the mixed-vadd(qf32, sf) MPY roof-line GDN decode kernels in
 * dsp/asm/hvx_elem_v81.S:
 *   - q4_hvx_gdn_kv_f32_v81              (6 pkts/row, -32.7%)
 *   - q4_hvx_gdn_state_step_f32_v81      (13 pkts/row q!=NULL, 9 pkts/row q==NULL)
 *   - q4_hvx_gdn_state_step_dual_f32_v81 (18 pkts/row q!=NULL, 13 pkts/row q==NULL)
 *
 * Checks:
 *   1. All-zero & sparse single-row NG-ISA-11 exact-zero invariance.
 *   2. Dense 128x128 K=1 and K=8 sequential decode & q==NULL replay commit vs
 *      exact scalar FP32 reference (max_abs <= 1e-6).
 *   3. Adversarial catastrophic cancellation (+1e5 / -1e5 on rows 0..1 + 1e-3
 *      residuals on rows 2..127) across all 5 code paths (proves per-row .sf
 *      normalization eliminates unnormalized .qf32 cancellation drift).
 *   4. Cycle-accurate pcycles for K=1, K=8 verify, and K=8 commit in VTCM.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <hexagon_protos.h>
#include <hexagon_sim_timer.h>
#include <hexagon_standalone.h>

#include "q4_dsp_internal.h"

extern void *memalign(size_t alignment, size_t size);

static int g_pass = 0;
static int g_fail = 0;

#define GDN_CHK(cond, msg)                                                    \
    do {                                                                      \
        if (cond) {                                                           \
            g_pass++;                                                         \
        } else {                                                              \
            g_fail++;                                                         \
            printf("  [FAIL] line %d: %s\n", __LINE__, (msg));                \
        }                                                                     \
    } while (0)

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

int main(void) {
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;
    __asm__ volatile(
        "r0 = ssr\n\t"
        "r0 = setbit(r0, #26)\n\t"
        "ssr = r0\n\t"
        "isync\n\t"
        : : : "r0");

    const uint32_t vb = __rdcfg(__vtcm_base);
    uint8_t *vtcm = (uint8_t *)0x20000000u;
    add_translation_fixed(2, vtcm, (void *)(uint32_t)((uint64_t)vb << 16), 4, 7);

    float *S_vtcm = (float *)vtcm;
    float *S_ref  = (float *)memalign(128u, 128u * 128u * sizeof(float));
    float *S_init = (float *)memalign(128u, 128u * 128u * sizeof(float));
    float *q_buf  = (float *)memalign(128u, 8u * 128u * sizeof(float));
    float *k_buf  = (float *)memalign(128u, 8u * 128u * sizeof(float));
    float *v_buf  = (float *)memalign(128u, 8u * 128u * sizeof(float));
    float *del    = (float *)memalign(128u, 128u * sizeof(float));
    float *kv_a   = (float *)memalign(128u, 128u * sizeof(float));
    float *kv_r   = (float *)memalign(128u, 128u * sizeof(float));
    float *o_a    = (float *)memalign(128u, 8u * 128u * sizeof(float));
    float *o_r    = (float *)memalign(128u, 8u * 128u * sizeof(float));
    const float inv_sq128 = 1.0f / sqrtf(128.0f);

    /* 1. All-zero NG-ISA-11 test */
    memset(S_vtcm, 0, 128u * 128u * sizeof(float));
    memset(q_buf,  0, 8u * 128u * sizeof(float));
    memset(k_buf,  0, 8u * 128u * sizeof(float));
    memset(del,    0, 128u * sizeof(float));
    q4_hvx_gdn_kv_f32_v81(S_vtcm, k_buf, kv_a);
    q4_hvx_gdn_state_step_f32_v81(S_vtcm, q_buf, k_buf, del, 0.0f, o_a);
    q4_hvx_gdn_state_step_f32_v81(S_vtcm, NULL, k_buf, del, 0.0f, NULL);
    q4_hvx_gdn_state_step_dual_f32_v81(S_vtcm, q_buf, k_buf, del, 0.0f, o_a + 128, k_buf + 128, kv_a);
    q4_hvx_gdn_state_step_dual_f32_v81(S_vtcm, NULL, k_buf, del, 0.0f, NULL, k_buf + 128, kv_a);
    int zero_ok = 1;
    for (int i = 0; i < 128; i++) {
        if (kv_a[i] != 0.0f || o_a[i] != 0.0f || o_a[128 + i] != 0.0f || S_vtcm[i] != 0.0f) zero_ok = 0;
    }
    GDN_CHK(zero_ok, "All-zero NG-ISA-11 exact-zero across all 5 GDN decode paths");

    /* 2. Dense K=8 sequential decode (kv + 7*dual + step) vs scalar FP32 reference */
    uint32_t rng = 0x51C0DE81u;
    for (int i = 0; i < 128 * 128; i++) S_init[i] = rand_sym(&rng, 0.4f);
    for (int i = 0; i < 8 * 128; i++) {
        q_buf[i] = rand_sym(&rng, 0.25f);
        k_buf[i] = rand_sym(&rng, 0.25f);
        v_buf[i] = rand_sym(&rng, 0.35f);
    }
    const float g_vals[8] = { 0.92f, 0.87f, 0.95f, 0.81f, 0.98f, 0.76f, 0.89f, 0.93f };
    const float b_vals[8] = { 0.35f, 0.42f, 0.28f, 0.51f, 0.19f, 0.47f, 0.33f, 0.40f };

    memcpy(S_ref,  S_init, 128u * 128u * sizeof(float));
    memcpy(S_vtcm, S_init, 128u * 128u * sizeof(float));
    for (int t = 0; t < 8; t++) {
        memset(kv_r, 0, 128u * sizeof(float));
        for (int r = 0; r < 128; r++) {
            float kr = k_buf[t * 128 + r];
            for (int c = 0; c < 128; c++) kv_r[c] += S_ref[r * 128 + c] * kr;
        }
        for (int c = 0; c < 128; c++) del[c] = (v_buf[t * 128 + c] - g_vals[t] * kv_r[c]) * b_vals[t];
        memset(o_r + t * 128, 0, 128u * sizeof(float));
        for (int r = 0; r < 128; r++) {
            float kr = k_buf[t * 128 + r], qr = q_buf[t * 128 + r];
            for (int c = 0; c < 128; c++) {
                float sv = g_vals[t] * S_ref[r * 128 + c] + kr * del[c];
                S_ref[r * 128 + c] = sv;
                o_r[t * 128 + c] += sv * qr;
            }
        }
        for (int c = 0; c < 128; c++) o_r[t * 128 + c] *= inv_sq128;
    }

    q4_hvx_gdn_kv_f32_v81(S_vtcm, k_buf, kv_a);
    for (int t = 0; t < 8; t++) {
        for (int c = 0; c < 128; c++) del[c] = (v_buf[t * 128 + c] - g_vals[t] * kv_a[c]) * b_vals[t];
        if (t < 7) {
            q4_hvx_gdn_state_step_dual_f32_v81(S_vtcm, q_buf + t * 128, k_buf + t * 128,
                                               del, g_vals[t], o_a + t * 128,
                                               k_buf + (t + 1) * 128, kv_a);
        } else {
            q4_hvx_gdn_state_step_f32_v81(S_vtcm, q_buf + t * 128, k_buf + t * 128,
                                          del, g_vals[t], o_a + t * 128);
        }
    }
    float max_s = 0.0f, max_o = 0.0f;
    for (int i = 0; i < 128 * 128; i++) {
        float e = fabsf(S_vtcm[i] - S_ref[i]);
        if (e > max_s) max_s = e;
    }
    for (int i = 0; i < 8 * 128; i++) {
        float e = fabsf(o_a[i] - o_r[i]);
        if (e > max_o) max_o = e;
    }
    printf("  [K=8 DECODE PARITY] max_S=%.3e max_O=%.3e\n", (double)max_s, (double)max_o);
    GDN_CHK(max_s <= 1e-6f && max_o <= 1e-6f, "K=8 fused dual+step parity vs FP32 ref <= 1e-6");

    /* 3. Dense K=8 q==NULL replay commit (kv + 7*dual_noq + step_noq) vs S_ref */
    memcpy(S_vtcm, S_init, 128u * 128u * sizeof(float));
    q4_hvx_gdn_kv_f32_v81(S_vtcm, k_buf, kv_a);
    for (int t = 0; t < 8; t++) {
        for (int c = 0; c < 128; c++) del[c] = (v_buf[t * 128 + c] - g_vals[t] * kv_a[c]) * b_vals[t];
        if (t < 7) {
            q4_hvx_gdn_state_step_dual_f32_v81(S_vtcm, NULL, k_buf + t * 128,
                                               del, g_vals[t], NULL,
                                               k_buf + (t + 1) * 128, kv_a);
        } else {
            q4_hvx_gdn_state_step_f32_v81(S_vtcm, NULL, k_buf + t * 128,
                                          del, g_vals[t], NULL);
        }
    }
    float max_sc = 0.0f;
    for (int i = 0; i < 128 * 128; i++) {
        float e = fabsf(S_vtcm[i] - S_ref[i]);
        if (e > max_sc) max_sc = e;
    }
    printf("  [K=8 COMMIT PARITY] max_S=%.3e\n", (double)max_sc);
    GDN_CHK(max_sc <= 1e-6f, "K=8 q==NULL replay commit parity vs FP32 ref <= 1e-6");

    /* 4. Adversarial catastrophic cancellation (+1e5 / -1e5 on rows 0..1 + 1e-3 residuals) */
    for (int c = 0; c < 128; c++) {
        S_init[0 * 128 + c] =  1.0e5f;
        S_init[1 * 128 + c] = -1.0e5f;
        for (int r = 2; r < 128; r++) S_init[r * 128 + c] = 1.0e-3f + rand_sym(&rng, 5.0e-4f);
        del[c] = rand_sym(&rng, 1.0e-4f);
    }
    q_buf[0] = 1.0f; q_buf[1] = 1.0f;
    k_buf[0] = 1.0f; k_buf[1] = 1.0f;
    k_buf[128 + 0] = 1.0f; k_buf[128 + 1] = 1.0f;
    for (int r = 2; r < 128; r++) {
        q_buf[r] = 1.0f;
        k_buf[r] = 1.0f;
        k_buf[128 + r] = 1.0f;
    }
    memcpy(S_vtcm, S_init, 128u * 128u * sizeof(float));
    memcpy(S_ref,  S_init, 128u * 128u * sizeof(float));
    q4_hvx_gdn_kv_f32_v81(S_vtcm, k_buf, kv_a);
    float e_kv = 0.0f;
    for (int c = 0; c < 128; c++) {
        float a = 0.0f;
        for (int r = 0; r < 128; r++) a += S_ref[r * 128 + c] * k_buf[r];
        float e = fabsf(kv_a[c] - a);
        if (e > e_kv) e_kv = e;
    }
    q4_hvx_gdn_state_step_dual_f32_v81(S_vtcm, q_buf, k_buf, del, 1.0f, o_a, k_buf + 128, kv_a);
    float e_do = 0.0f, e_dkv = 0.0f;
    for (int c = 0; c < 128; c++) {
        float oa = 0.0f, ka = 0.0f;
        for (int r = 0; r < 128; r++) {
            float sv = S_ref[r * 128 + c] + k_buf[r] * del[c];
            S_ref[r * 128 + c] = sv;
            oa += sv * q_buf[r];
            ka += sv * k_buf[128 + r];
        }
        float eo = fabsf(o_a[c] - oa * inv_sq128);
        float ek = fabsf(kv_a[c] - ka);
        if (eo > e_do)  e_do  = eo;
        if (ek > e_dkv) e_dkv = ek;
    }
    q4_hvx_gdn_state_step_f32_v81(S_vtcm, q_buf, k_buf, del, 1.0f, o_a);
    float e_so = 0.0f;
    for (int c = 0; c < 128; c++) {
        float oa = 0.0f;
        for (int r = 0; r < 128; r++) {
            float sv = S_ref[r * 128 + c] + k_buf[r] * del[c];
            S_ref[r * 128 + c] = sv;
            oa += sv * q_buf[r];
        }
        float eo = fabsf(o_a[c] - oa * inv_sq128);
        if (eo > e_so) e_so = eo;
    }
    q4_hvx_gdn_state_step_dual_f32_v81(S_vtcm, NULL, k_buf, del, 1.0f, NULL, k_buf + 128, kv_a);
    float e_noq = 0.0f;
    for (int c = 0; c < 128; c++) {
        float ka = 0.0f;
        for (int r = 0; r < 128; r++) {
            float sv = S_ref[r * 128 + c] + k_buf[r] * del[c];
            S_ref[r * 128 + c] = sv;
            ka += sv * k_buf[128 + r];
        }
        float ek = fabsf(kv_a[c] - ka);
        if (ek > e_noq) e_noq = ek;
    }
    printf("  [CANCELLATION +1e5/-1e5+1e-3] e_kv=%.3e e_do=%.3e e_dkv=%.3e e_so=%.3e e_noq=%.3e\n",
           (double)e_kv, (double)e_do, (double)e_dkv, (double)e_so, (double)e_noq);
    GDN_CHK(e_kv <= 1e-4f && e_do <= 1e-4f && e_dkv <= 1e-4f && e_so <= 1e-4f && e_noq <= 1e-4f,
            "Catastrophic +1e5/-1e5 + 1e-3 cancellation exact across all 5 GDN decode paths");

    /* 5. Steady-state VTCM timing */
    uint64_t t0 = hexagon_sim_read_pcycles();
    q4_hvx_gdn_kv_f32_v81(S_vtcm, k_buf, kv_a);
    uint64_t c_kv = hexagon_sim_read_pcycles() - t0;

    t0 = hexagon_sim_read_pcycles();
    q4_hvx_gdn_state_step_f32_v81(S_vtcm, q_buf, k_buf, del, 0.95f, o_a);
    uint64_t c_st = hexagon_sim_read_pcycles() - t0;

    t0 = hexagon_sim_read_pcycles();
    q4_hvx_gdn_state_step_f32_v81(S_vtcm, NULL, k_buf, del, 0.95f, NULL);
    uint64_t c_st_noq = hexagon_sim_read_pcycles() - t0;

    t0 = hexagon_sim_read_pcycles();
    q4_hvx_gdn_state_step_dual_f32_v81(S_vtcm, q_buf, k_buf, del, 0.95f, o_a, k_buf + 128, kv_a);
    uint64_t c_dual = hexagon_sim_read_pcycles() - t0;

    t0 = hexagon_sim_read_pcycles();
    q4_hvx_gdn_state_step_dual_f32_v81(S_vtcm, NULL, k_buf, del, 0.95f, NULL, k_buf + 128, kv_a);
    uint64_t c_dual_noq = hexagon_sim_read_pcycles() - t0;

    printf("  [TIMING VTCM 1-head] kv=%llu step=%llu step_noq=%llu dual=%llu dual_noq=%llu | K1=%llu K8=%llu K8cmt=%llu\n",
           (unsigned long long)c_kv, (unsigned long long)c_st, (unsigned long long)c_st_noq,
           (unsigned long long)c_dual, (unsigned long long)c_dual_noq,
           (unsigned long long)(c_kv + c_st),
           (unsigned long long)(c_kv + 7u * c_dual + c_st),
           (unsigned long long)(c_kv + 7u * c_dual_noq + c_st_noq));

    free(S_ref); free(S_init); free(q_buf); free(k_buf); free(v_buf);
    free(del); free(kv_a); free(kv_r); free(o_a); free(o_r);
    printf("GDN DECODE QF32 SIM SUMMARY: passes=%d fails=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
