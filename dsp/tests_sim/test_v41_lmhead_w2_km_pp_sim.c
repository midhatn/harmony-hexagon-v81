/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * dsp/tests_sim/test_v41_lmhead_w2_km_pp_sim.c
 *
 * Exhaustive Hexagon v81/v79/v85 simulator parity, OOB-canary, and cycle-accurate
 * A/B timing suite for the v4.1 zero-stall ping-pong roof-line W2 LM-head batched
 * shortlist kernel `q4_hvx_lmhead_w2_tile128_km_v81` (dsp/asm/hvx_lmhead_w2_v81.S):
 *   1. Exact 0-ULP bit-for-bit int32 parity vs `q4_hvx_lmhead_w2_tile128_k1_v81`
 *      across ALL M in {1, 2, 3, 4, 5, 6, 7, 8} and K in {128, 512, 640, 2048}
 *      (covering 1-group r8==0 edge, exact 32-group chunk boundary, multi-chunk
 *      odd tail, and production K=2048 4-chunk Qwen4-35B-A3B lm_head shape!).
 *   2. Exact 0-ULP OOB canary protection immediately past `acc_out[M*128]` and
 *      unmapped/sentinel verification for odd M in {3, 5, 7}.
 *   3. Cycle-accurate VTCM timing sweep for M = 1, 2, 4, 6, 8 at K = 2048.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <hexagon_protos.h>
#include <hexagon_sim_timer.h>
#include <hexagon_standalone.h>

extern void *memalign(size_t alignment, size_t size);
extern void q4_hvx_lmhead_w2_tile128_k1_v81(const uint8_t *tile_w2,
                                            const uint8_t *lut_u8,
                                            uint32_t K,
                                            int32_t *acc_out_128);
extern void q4_hvx_lmhead_w2_tile128_km_v81(const uint8_t *tile_w2,
                                            const uint8_t *lut_base,
                                            uint32_t lut_stride,
                                            uint32_t M,
                                            uint32_t K,
                                            int32_t *acc_out_m128);

static int g_pass = 0;
static int g_fail = 0;

#define LM_CHK(cond, msg)                                                     \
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

    const uint32_t MAX_K   = 2048u;
    const uint32_t MAX_STR = (MAX_K / 16u) * 128u;
    uint8_t *tile = vtcm;
    uint8_t *luts = (uint8_t *)memalign(128u, 8u * MAX_STR);
    int32_t *acc_km  = (int32_t *)memalign(128u, 9u * 128u * sizeof(int32_t));
    int32_t *acc_ref = (int32_t *)memalign(128u, 8u * 128u * sizeof(int32_t));

    uint32_t rng = 0x51A2B3C4u;
    for (uint32_t i = 0u; i < 128u * (MAX_K / 4u); ++i) tile[i] = (uint8_t)(xs32(&rng) & 0xFFu);
    for (uint32_t i = 0u; i < 8u * MAX_STR; ++i)        luts[i] = (uint8_t)(xs32(&rng) & 0xFFu);

    /* 1. Exhaustive 0-ULP parity across ALL M=1..8 x K={128, 512, 640, 2048} + OOB canary */
    const uint32_t k_list[4] = { 128u, 512u, 640u, 2048u };
    const int32_t  CANARY    = (int32_t)0x5A3C1E79u;

    for (uint32_t ki = 0u; ki < 4u; ++ki) {
        const uint32_t K = k_list[ki];
        const uint32_t lut_str = (K / 16u) * 128u;
        for (uint32_t t = 0u; t < 8u; ++t) {
            q4_hvx_lmhead_w2_tile128_k1_v81(tile, luts + (size_t)t * lut_str, K, acc_ref + t * 128u);
        }
        for (uint32_t M = 1u; M <= 8u; ++M) {
            for (uint32_t j = 0u; j < 9u * 128u; ++j) acc_km[j] = CANARY;
            q4_hvx_lmhead_w2_tile128_km_v81(tile, luts, lut_str, M, K, acc_km);

            int mism = 0;
            for (uint32_t j = 0u; j < M * 128u; ++j) {
                if (acc_km[j] != acc_ref[j]) {
                    mism++;
                    if (mism == 1) {
                        printf("  [MISM] K=%u M=%u idx=%u got=%ld ref=%ld\n",
                               (unsigned)K, (unsigned)M, (unsigned)j,
                               (long)acc_km[j], (long)acc_ref[j]);
                    }
                }
            }
            int oob = 0;
            for (uint32_t j = M * 128u; j < (M + 1u) * 128u; ++j) {
                if (acc_km[j] != CANARY) oob++;
            }
            LM_CHK(mism == 0 && oob == 0, "km exact 0-ULP parity vs k1 & OOB canary intact");
        }
    }

    /* 2. Steady-state VTCM timing at K = 2048 across M = 1, 2, 4, 6, 8 */
    const uint32_t ms[5] = { 1u, 2u, 4u, 6u, 8u };
    const uint32_t lut_str = (MAX_K / 16u) * 128u;
    for (uint32_t i = 0u; i < 5u; ++i) {
        const uint32_t M = ms[i];
        q4_hvx_lmhead_w2_tile128_km_v81(tile, luts, lut_str, M, MAX_K, acc_km);
        uint64_t t0 = hexagon_sim_read_pcycles();
        q4_hvx_lmhead_w2_tile128_km_v81(tile, luts, lut_str, M, MAX_K, acc_km);
        uint64_t cyc = hexagon_sim_read_pcycles() - t0;
        printf("  [LMHEAD W2 K=2048 M=%u] pcyc=%6llu (%5llu/tok)\n",
               (unsigned)M, (unsigned long long)cyc, (unsigned long long)(cyc / M));
    }

    free(luts); free(acc_km); free(acc_ref);
    printf("LMHEAD W2 KM PP SIM SUMMARY: passes=%d fails=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
