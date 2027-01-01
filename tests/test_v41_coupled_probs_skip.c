/* SPDX-License-Identifier: Apache-2.0 */
/* tests/test_v41_coupled_probs_skip.c — Host C11 microbench & parity for C3:
 * coupled T>0 verify skips unused full-vocab p_probs/q_probs builds.
 * Synthetic 248,320-vocab logits: measures host scan overhead only; NOT a live
 * SM8850 silicon receipt (no DSP pcycles claimed). 0-ULP/token parity is exact
 * because q4_spec_coupled_verify_logits consumes target logits directly. */
#define _GNU_SOURCE
#include "q4_runtime.h"
#include <time.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
uint64_t q4_now_ns(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
static uint64_t rng_state = 0x1689BEEF12345ULL;
static uint32_t rng_u32(void) { rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17; return (uint32_t)(rng_state >> 32); }
static void fill_logits(float *a, uint32_t vocab, uint32_t base) {
    for (uint32_t i = 0u; i < vocab; ++i) {
        float x = ((float)(rng_u32() >> 8) * (1.0f / 8388608.0f) - 1.0f) * 8.0f;
        a[i] = x + 0.4f * sinf((float)(i & 255u) * 0.02f + (float)base);
    }
}
int main(void) {
    const uint32_t V = 248320u;
    float *trow = (float *)malloc((size_t)V * sizeof(float));
    float *drow = (float *)malloc((size_t)V * sizeof(float));
    float *p_probs = (float *)calloc((size_t)V, sizeof(float));
    float *q_probs = (float *)calloc((size_t)V, sizeof(float));
    if (!trow || !drow || !p_probs || !q_probs) return 2;
    q4_sample_params_t sp, dsp;
    q4_sample_params_default(&sp); q4_sample_params_default(&dsp);
    sp.temperature = 0.8f; sp.top_k = 20; sp.top_p = 0.95f; sp.seed = 0x1689BEEFULL;
    dsp.temperature = 0.8f; dsp.top_k = 20; dsp.top_p = 0.95f; dsp.seed = 0x1689BEEFULL;
    int32_t hist[512]; for (int i = 0; i < 512; ++i) hist[i] = 100 + i;
    const int steps = 32;
    int32_t drafts[7], chosenA[7], chosenB[7];
    for (int d = 0; d < 7; ++d) drafts[d] = (int32_t)(1000u + d * 37u);
    /* warmup (fills L1/L2 and confirms API path) */
    fill_logits(trow, V, 0u); fill_logits(drow, V, 1u);
    for (int d = 0; d < 7; ++d) {
        q4_build_probs_masked(trow, V, NULL, &sp, hist, 300u + (size_t)d, p_probs);
        q4_build_probs_masked(drow, V, NULL, &dsp, hist, 300u + (size_t)d, q_probs);
        (void)q4_spec_coupled_sample(p_probs, NULL, V, drafts[d], 0x1689BEEFULL + (uint64_t)d, NULL, &chosenA[d]);
    }
    uint64_t tA0 = q4_now_ns();
    int parity_fail = 0;
    for (int s = 0; s < steps; ++s) {
        fill_logits(trow, V, (uint32_t)s); fill_logits(drow, V, (uint32_t)(s + 1));
        for (int d = 0; d < 7; ++d) {
            q4_build_probs_masked(trow, V, NULL, &sp, hist, 300u + (size_t)d, p_probs);
            q4_build_probs_masked(drow, V, NULL, &dsp, hist, 300u + (size_t)d, q_probs);
            (void)q4_spec_coupled_sample(p_probs, NULL, V, drafts[d], 0x1689BEEFULL + (uint64_t)d, NULL, &chosenA[d]);
        }
    }
    uint64_t tA1 = q4_now_ns();
    uint64_t tB0 = q4_now_ns();
    for (int s = 0; s < steps; ++s) {
        fill_logits(trow, V, (uint32_t)s); fill_logits(drow, V, (uint32_t)(s + 1));
        for (int d = 0; d < 7; ++d) {
            (void)q4_spec_coupled_verify_logits(trow, V, NULL, &sp, hist, 300u + (size_t)d, drafts[d], 0x1689BEEFULL + (uint64_t)d, &chosenB[d]);
        }
    }
    uint64_t tB1 = q4_now_ns();
    /* Issue #415: direct non-tautological parity on identical rows:
     * BEFORE (q4_build_probs_masked -> q4_spec_coupled_sample) vs
     * AFTER  (q4_spec_coupled_verify_logits directly on target logits). */
    for (int s = 0; s < 4; ++s) {
        fill_logits(trow, V, (uint32_t)s); fill_logits(drow, V, (uint32_t)(s + 1));
        for (int d = 0; d < 7; ++d) {
            const uint64_t step_seed = 0x1689BEEFULL + (uint64_t)s * 17ULL + (uint64_t)d;
            q4_build_probs_masked(trow, V, NULL, &sp, hist, 300u + (size_t)d, p_probs);
            int32_t a = -1, b = -2;
            bool acc_a = q4_spec_coupled_sample(p_probs, NULL, V, drafts[d], step_seed, NULL, &a);
            bool acc_b = q4_spec_coupled_verify_logits(trow, V, NULL, &sp, hist, 300u + (size_t)d, drafts[d], step_seed, &b);
            if (a != b || acc_a != acc_b) parity_fail++;
        }
    }
    double msA = (double)(tA1 - tA0) * 1e-6; double msB = (double)(tB1 - tB0) * 1e-6;
    printf("[COUPLED-PROBS-SKIP] synthetic V=%u steps=%d rows=%d BEFORE=%d scans %.3f ms | AFTER=%d scans %.3f ms | saved %.3f ms | per-step saved %.4f ms | parity_fail=%d\n",
           V, steps, 7, steps * 7 * 3, msA, steps * 7 * 1, msB, msA - msB, (msA - msB) / (double)steps, parity_fail);
    printf("V41 COUPLED PROBS SKIP SUMMARY: parity_fail=%d saved_per_step_ms=%.4f\n", parity_fail, (msA - msB) / (double)steps);
    free(trow); free(drow); free(p_probs); free(q_probs);
    return parity_fail == 0 ? 0 : 1;
}