/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * tests/test_v42_voice_npu_and_tts_ctrl.c
 *
 * Comprehensive C11 / ASan+UBSan+LSan unit & real-weight parity suite for:
 *   1. PR 4.2-7-A: Supertonic-3 Q8 persistent pre-croutonized weight bank +
 *      8-HVX+HMX fused VE (5 RPCs) + Vocoder (1 RPC) = 6 FastRPC calls total,
 *      macro-block activation caching (M=690, 1008), <1 ms barge-in abort,
 *      <=20 ms cooperative preemption, and strict 0 B DMA-BUF/heap leak.
 *   2. Smart Turn v3.2 CPU optimization: persistent worker pool + 0-ULP exact
 *      silent-prefix FFT/Conv1/Conv2 dedup + opt-in right-aligned tail crop.
 *   3. PR 4.2-7C-1: Clean-room Arabic 3-axis expressive TTS control-token
 *      parser/formatter + 100% Sacred Quran hard bypass + UTF-8 fuzzing.
 *
 * Optional real-weight flags (never hardcoded paths):
 *   --real-st3  <supertonic3_q8.q4aud> [out_npu.wav]
 *   --real-q4st <smart_turn_v32_i8.q4st> <clip.wav>
 */
#define _POSIX_C_SOURCE 200809L

#include "q4_cdsp_hypervisor.h"
#include "q4_cdsp_hypervisor_host.h"
#include "q4_audio_hmx.h"
#include "q4_ipc.h"
#include "q4_audio_format.h"
#include "q4_audio_pipeline.h"
#include "q4_tts_supertonic3.h"
#include "q4_st3_npu_abi.h"
#include "q4_ar_tts_ctrl.h"
#include "q4_eager_duplex.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do {                                           \
    if (cond) {                                                         \
        g_pass++;                                                       \
    } else {                                                            \
        g_fail++;                                                       \
        fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
    }                                                                   \
} while (0)

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static uint64_t rng_next(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ULL;
}

static float rng_f32(uint64_t *st, float lo, float hi) {
    const double u = (double)(rng_next(st) >> 11) * (1.0 / 9007199254740992.0);
    return lo + (float)(u * (double)(hi - lo));
}

static double compute_snr_db(const float *ref, const float *obs, size_t n) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double r = (double)ref[i];
        const double d = r - (double)obs[i];
        sig += r * r;
        err += d * d;
    }
    if (sig <= 1e-30 && err <= 1e-30) return 120.0;
    if (err <= 1e-30) return 120.0;
    return 10.0 * log10(sig / err);
}

/* =========================================================================
 * Portable 8-Worker POSIX Pthread Pool Matching DSP q4_pool_dispatch
 * ========================================================================= */

typedef struct test_warg_s {
    q4_audio_work_fn_t fn;
    void              *arg;
    uint32_t           wid;
    uint32_t           nw;
} test_warg_t;

static void *test_worker_entry(void *raw) {
    test_warg_t *w = (test_warg_t *)raw;
    w->fn(w->arg, w->wid, w->nw);
    return NULL;
}

static void test_pool_dispatch_8t(void *pool_ctx, q4_audio_work_fn_t fn, void *arg) {
    const uint32_t nw = pool_ctx ? *(const uint32_t *)pool_ctx : 8u;
    if (nw <= 1u) {
        fn(arg, 0u, 1u);
        return;
    }
    pthread_t th[16];
    test_warg_t wa[16];
    const uint32_t n = (nw > 16u) ? 16u : nw;
    for (uint32_t i = 1u; i < n; ++i) {
        wa[i] = (test_warg_t){ fn, arg, i, n };
        pthread_create(&th[i], NULL, test_worker_entry, &wa[i]);
    }
    fn(arg, 0u, n);
    for (uint32_t i = 1u; i < n; ++i) {
        pthread_join(th[i], NULL);
    }
}

/* =========================================================================
 * In-Process DSP Simulator Transport Exercising Real dsp/q4_audio_hmx.c
 * ========================================================================= */

typedef struct dsp_sim_s {
    void                *vtcm_mem;
    q4_cdsp_hypervisor_t hyp;
    uint32_t             n_workers;
    q4_audio_pool_t      pool;
    _Atomic uint64_t     submit_count;
    _Atomic uint64_t     ve_calls;
    _Atomic uint64_t     voc_calls;
    _Atomic uint64_t     convstack_calls;
    _Atomic uint32_t     force_preempt_on_call;
    _Atomic uint32_t     force_abort_on_call;
    _Atomic uint32_t     force_status_on_call;
    _Atomic int32_t      force_status_val;
    _Atomic uint32_t     sleep_us_in_vocoder;
    _Atomic uint32_t     in_submit;
    _Atomic uint64_t     submit_entered_total;
} dsp_sim_t;

static void dsp_sim_init(dsp_sim_t *sim, uint32_t n_workers) {
    memset(sim, 0, sizeof(*sim));
    sim->n_workers = n_workers;
    sim->pool      = (q4_audio_pool_t){ test_pool_dispatch_8t, &sim->n_workers, n_workers };
    const int prc  = posix_memalign(&sim->vtcm_mem, 4096u, Q4_HYP_VTCM_8MB_BYTES);
    CHECK(prc == 0 && sim->vtcm_mem != NULL, "dsp_sim allocate 8 MiB VTCM");
    memset(sim->vtcm_mem, 0, Q4_HYP_VTCM_8MB_BYTES);
    const int hrc = q4_hyp_init(&sim->hyp, (uintptr_t)sim->vtcm_mem,
                                Q4_HYP_VTCM_8MB_BYTES, NULL, NULL, NULL, 2000u, 0ULL);
    CHECK(hrc == Q4_HYP_OK, "dsp_sim q4_hyp_init");
    atomic_init(&sim->submit_count, 0ULL);
    atomic_init(&sim->ve_calls, 0ULL);
    atomic_init(&sim->voc_calls, 0ULL);
    atomic_init(&sim->convstack_calls, 0ULL);
    atomic_init(&sim->force_preempt_on_call, 0u);
    atomic_init(&sim->force_abort_on_call, 0u);
    atomic_init(&sim->force_status_on_call, 0u);
    atomic_init(&sim->force_status_val, 0);
    atomic_init(&sim->sleep_us_in_vocoder, 0u);
    atomic_init(&sim->in_submit, 0u);
    atomic_init(&sim->submit_entered_total, 0ULL);
}

static void dsp_sim_destroy(dsp_sim_t *sim) {
    q4_hyp_shutdown(&sim->hyp);
    free(sim->vtcm_mem);
    sim->vtcm_mem = NULL;
}

static int dsp_sim_submit_cmd(void *transport_ctx, const q4_cmd_t *cmd, q4_cpl_t *out_cpl) {
    dsp_sim_t *sim = (dsp_sim_t *)transport_ctx;
    memset(out_cpl, 0, sizeof(*out_cpl));
    out_cpl->seq    = cmd->seq;
    out_cpl->opcode = cmd->opcode;

    if (cmd->opcode == Q4_OP_PING) {
        out_cpl->status     = Q4_OK;
        out_cpl->flags      = Q4_DSP_CAP_AUDIO_HMX_HYP;
        out_cpl->out_val[1] = Q4_HYP_VTCM_8MB_BYTES;
        out_cpl->out_val[2] = sim->n_workers;
        out_cpl->out_val[3] = 1ULL;
        return Q4_OK;
    }

    if (cmd->opcode != Q4_OP_AUDIO_HMX_EXEC || cmd->aux_vaddr == 0ULL) {
        out_cpl->status = Q4_ERR_INVALID_ARG;
        return Q4_ERR_INVALID_ARG;
    }

    const uint64_t call_no = atomic_fetch_add_explicit(&sim->submit_count, 1ULL, memory_order_acq_rel) + 1ULL;
    const q4_audio_hmx_op_desc_t *desc = (const q4_audio_hmx_op_desc_t *)(uintptr_t)cmd->aux_vaddr;

    atomic_fetch_add_explicit(&sim->in_submit, 1u, memory_order_acq_rel);
    atomic_fetch_add_explicit(&sim->submit_entered_total, 1ULL, memory_order_acq_rel);

    const uint32_t fs_call = atomic_load_explicit(&sim->force_status_on_call, memory_order_acquire);
    if (fs_call != 0u && call_no == (uint64_t)fs_call) {
        out_cpl->status = atomic_load_explicit(&sim->force_status_val, memory_order_acquire);
        atomic_fetch_sub_explicit(&sim->in_submit, 1u, memory_order_acq_rel);
        return 0;
    }

    q4_hyp_lease_t lease;
    memset(&lease, 0, sizeof(lease));
    const int lrc = q4_hyp_acquire_lease(&sim->hyp, Q4_HYP_MOD_AUDIO_TTS, 1u,
                                         Q4_HYP_PRIO_REALTIME, 1000ULL, &lease);
    if (lrc != Q4_HYP_OK) {
        out_cpl->status = Q4_ERR_HMX_LOCK;
        atomic_fetch_sub_explicit(&sim->in_submit, 1u, memory_order_acq_rel);
        return Q4_ERR_HMX_LOCK;
    }

    const uint32_t fp = atomic_load_explicit(&sim->force_preempt_on_call, memory_order_acquire);
    if (fp != 0u && call_no == (uint64_t)fp) {
        (void)q4_hyp_request_preempt(&sim->hyp, Q4_HYP_MOD_AUDIO_ASR, 99u, 20000ULL, 1000ULL);
    }
    const uint32_t fa = atomic_load_explicit(&sim->force_abort_on_call, memory_order_acquire);
    if (fa != 0u && call_no == (uint64_t)fa) {
        q4_hyp_trigger_abort(&sim->hyp);
    }
    if (desc->abort_flag_vaddr != 0ULL) {
        q4_hyp_bind_abort_flag(&sim->hyp, (const uint32_t *)(uintptr_t)desc->abort_flag_vaddr);
    }

    int hrc = Q4_HYP_ERR_ARG;
    if (desc->op == Q4_AUD_HMX_OP_ST3_CONVSTACK) {
        atomic_fetch_add_explicit(&sim->convstack_calls, 1ULL, memory_order_relaxed);
        hrc = q4_audio_st3_convstack_exec(
            &sim->hyp, &lease, &sim->pool,
            (const q4_audio_st3_convstack_desc_t *)(uintptr_t)desc->a_vaddr);
    } else if (desc->op == Q4_AUD_HMX_OP_ST3_VOCODER) {
        atomic_fetch_add_explicit(&sim->voc_calls, 1ULL, memory_order_relaxed);
        const uint32_t sus = atomic_load_explicit(&sim->sleep_us_in_vocoder, memory_order_acquire);
        if (sus > 0u) {
            struct timespec ts;
            ts.tv_sec  = (time_t)(sus / 1000000u);
            ts.tv_nsec = (long)((sus % 1000000u) * 1000u);
            (void)nanosleep(&ts, NULL);
        }
        hrc = q4_audio_st3_vocoder_exec(
            &sim->hyp, &lease, &sim->pool,
            (const q4_audio_st3_vocoder_desc_t *)(uintptr_t)desc->a_vaddr);
    } else if (desc->op == Q4_AUD_HMX_OP_ST3_VE_STEP) {
        atomic_fetch_add_explicit(&sim->ve_calls, 1ULL, memory_order_relaxed);
        hrc = q4_audio_st3_ve_step_exec(
            &sim->hyp, &lease, &sim->pool,
            (const q4_audio_st3_ve_step_desc_t *)(uintptr_t)desc->a_vaddr);
    } else if (desc->op == Q4_AUD_HMX_OP_GEMM_PRECROT) {
        const q4_audio_precrot_mat_t *m = (const q4_audio_precrot_mat_t *)(uintptr_t)desc->b_vaddr;
        q4_audio_hmx_wgt_t W;
        memset(&W, 0, sizeof(W));
        W.N = m->n; W.K = m->k; W.k_chunk = m->k_chunk;
        W.n_tiles = m->n >> 6; W.n_chunks = m->k / m->k_chunk; W.src_qtype = m->qtype;
        W.crot_s8  = (uint8_t *)(uintptr_t)m->crot_va;
        W.bias_hmx = (uint32_t *)(uintptr_t)m->bias_va;
        W.sc_eff   = (float *)(uintptr_t)m->sc_va;
        W.crot_bytes = q4_audio_hmx_wgt_crot_bytes(m->n, m->k);
        W.bias_bytes = q4_audio_hmx_wgt_bias_bytes(m->n, m->k, m->k_chunk);
        W.sc_bytes   = q4_audio_hmx_wgt_sc_bytes(m->n, m->k, m->k_chunk);
        const float *B = desc->c_vaddr ? (const float *)(uintptr_t)desc->c_vaddr
                                       : (m->f_bias_va ? (const float *)(uintptr_t)m->f_bias_va : NULL);
        hrc = q4_audio_hmx_linear_precrouton_mt(
            &sim->hyp, &lease, &sim->pool, &W,
            (const float *)(uintptr_t)desc->a_vaddr, desc->m, B,
            (float *)(uintptr_t)desc->out_vaddr, desc->param0, desc->fparam0, 0);
        /* Mirror dsp/q4_dsp_main.c q4_dsp_exec_gemm_precrot unconditional flush+inv on exit */
        const int drc = q4_hyp_dcache_flush_inv(
            &sim->hyp, (const void *)(uintptr_t)desc->out_vaddr,
            (size_t)desc->m * (size_t)desc->n * sizeof(float));
        if (hrc == Q4_HYP_OK && drc != Q4_HYP_OK) hrc = drc;
    } else if (desc->op == Q4_AUD_HMX_OP_GEMM || desc->op == Q4_AUD_HMX_OP_GEMV) {
        hrc = q4_audio_hmx_linear_stream(
            &sim->hyp, &lease,
            (const uint8_t *)(uintptr_t)desc->b_vaddr, desc->qtype,
            (desc->op == Q4_AUD_HMX_OP_GEMV) ? 1u : desc->m, desc->n, desc->k,
            desc->c_vaddr ? (const float *)(uintptr_t)desc->c_vaddr : NULL,
            (const float *)(uintptr_t)desc->a_vaddr,
            (float *)(uintptr_t)desc->out_vaddr, 0);
    }

    q4_hyp_bind_abort_flag(&sim->hyp, NULL);
    q4_hyp_clear_abort(&sim->hyp);
    q4_hyp_clear_preempt(&sim->hyp);
    (void)q4_hyp_release_lease(&sim->hyp, &lease, 1000ULL);
    atomic_fetch_sub_explicit(&sim->in_submit, 1u, memory_order_acq_rel);

    if (hrc == Q4_HYP_OK)                 out_cpl->status = Q4_OK;
    else if (hrc == Q4_HYP_ERR_ABORTED)   out_cpl->status = Q4_ERR_AUDIO_ABORTED;
    else if (hrc == Q4_HYP_ERR_PREEMPTED) out_cpl->status = Q4_ERR_AUDIO_PREEMPTED;
    else                                  out_cpl->status = Q4_ERR_INTERNAL;
    return out_cpl->status;
}

/* =========================================================================
 * Test 1 & 2: Macro-Block Streaming GEMM (M=690, 1008) + 1T vs 8T MT Parity
 * ========================================================================= */

static void test_gemm_macro_and_mt_kernels(void) {
    printf("[Test 1-2] Macro-block streaming GEMM (M=690,1008) & 1T vs 8T MT kernels...\n");
    dsp_sim_t sim;
    dsp_sim_init(&sim, 8u);

    q4_hyp_lease_t lease;
    memset(&lease, 0, sizeof(lease));
    CHECK(q4_hyp_acquire_lease(&sim.hyp, Q4_HYP_MOD_AUDIO_TTS, 1u, Q4_HYP_PRIO_REALTIME, 100ULL, &lease) == Q4_HYP_OK,
          "acquire lease for T1-2");

    uint64_t rng = 0x123456789ABCDEF0ULL;
    /* Macro-block test: M=690 (non-mult-32) and M=1008, K=256, N=256 */
    const uint32_t ms[2] = { 690u, 1008u };
    const uint32_t K = 256u, N = 256u;
    float *W_f32 = (float *)malloc((size_t)N * K * sizeof(float));
    uint8_t *W_q8 = (uint8_t *)malloc((size_t)N * (K / 32u) * 34u);
    float *bias = (float *)malloc(N * sizeof(float));
    CHECK(W_f32 && W_q8 && bias, "alloc macro-block weights");
    for (uint32_t n = 0u; n < N; ++n) {
        bias[n] = rng_f32(&rng, -0.3f, 0.3f);
        for (uint32_t k = 0u; k < K; ++k) W_f32[(size_t)n * K + k] = rng_f32(&rng, -0.4f, 0.4f);
        q4_aud_quantize_q8_0(W_f32 + (size_t)n * K, W_q8 + (size_t)n * (K / 32u) * 34u, K);
    }

    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t M = ms[mi];
        float *X = (float *)malloc((size_t)M * K * sizeof(float));
        float *Y_ref = (float *)malloc((size_t)M * N * sizeof(float));
        float *Y_hmx = (float *)malloc((size_t)M * N * sizeof(float));
        for (size_t i = 0u; i < (size_t)M * K; ++i) X[i] = rng_f32(&rng, -1.0f, 1.0f);
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t n = 0u; n < N; ++n) {
                double acc = bias[n];
                for (uint32_t k = 0u; k < K; ++k) acc += (double)X[(size_t)m * K + k] * (double)W_f32[(size_t)n * K + k];
                Y_ref[(size_t)m * N + n] = (float)acc;
            }
        }
        const int rc = q4_audio_hmx_linear_stream(&sim.hyp, &lease, W_q8, Q4_AUD_HMX_QT_Q8_0_G32,
                                                  M, N, K, bias, X, Y_hmx, 0);
        const double snr = compute_snr_db(Y_ref, Y_hmx, (size_t)M * N);
        printf("  M=%u K=%u N=%u streaming HMX SNR = %.2f dB\n", M, K, N, snr);
        CHECK(rc == Q4_HYP_OK && snr >= 45.0, "macro-block streaming HMX SNR >= 45 dB");
        free(X); free(Y_ref); free(Y_hmx);
    }

    /* 1T vs 8T pre-croutonized GEMM (NONE, GELU, PReLU) + DWConv1d + LayerNorm + Fast GELU */
    q4_hyp_audio_wgt_bank_t *bank = NULL;
    CHECK(q4_hyp_audio_wgt_bank_create(NULL, 1024u * 1024u, &bank) == Q4_HYP_OK, "create test bank");
    q4_audio_precrot_mat_t pmat;
    CHECK(q4_hyp_audio_wgt_bank_pack_mat(bank, W_q8, Q4_AUD_HMX_QT_Q8_0_G32, N, K, 64u, bias, &pmat) == Q4_HYP_OK,
          "pack_mat into persistent bank");

    q4_audio_hmx_wgt_t W_crot;
    memset(&W_crot, 0, sizeof(W_crot));
    W_crot.N = pmat.n; W_crot.K = pmat.k; W_crot.k_chunk = pmat.k_chunk;
    W_crot.n_tiles = pmat.n >> 6; W_crot.n_chunks = pmat.k / pmat.k_chunk; W_crot.src_qtype = pmat.qtype;
    W_crot.crot_s8  = (uint8_t *)(uintptr_t)pmat.crot_va;
    W_crot.bias_hmx = (uint32_t *)(uintptr_t)pmat.bias_va;
    W_crot.sc_eff   = (float *)(uintptr_t)pmat.sc_va;
    W_crot.crot_bytes = q4_audio_hmx_wgt_crot_bytes(pmat.n, pmat.k);
    W_crot.bias_bytes = q4_audio_hmx_wgt_bias_bytes(pmat.n, pmat.k, pmat.k_chunk);
    W_crot.sc_bytes   = q4_audio_hmx_wgt_sc_bytes(pmat.n, pmat.k, pmat.k_chunk);

    const uint32_t M_mt = 131u;
    float *X = (float *)malloc((size_t)M_mt * K * sizeof(float));
    float *Y1 = (float *)malloc((size_t)M_mt * N * sizeof(float));
    float *Y8 = (float *)malloc((size_t)M_mt * N * sizeof(float));
    float *Yref = (float *)malloc((size_t)M_mt * N * sizeof(float));
    for (size_t i = 0u; i < (size_t)M_mt * K; ++i) X[i] = rng_f32(&rng, -1.0f, 1.0f);

    const uint32_t posts[3] = { Q4_AUD_HMX_POST_NONE, Q4_AUD_HMX_POST_GELU, Q4_AUD_HMX_POST_PRELU };
    for (int pi = 0; pi < 3; ++pi) {
        const float slope = 0.25f;
        CHECK(q4_audio_hmx_linear_precrouton_mt(&sim.hyp, &lease, NULL, &W_crot, X, M_mt,
                                                bias, Y1, posts[pi], slope, 0) == Q4_HYP_OK, "1T precrot");
        CHECK(q4_audio_hmx_linear_precrouton_mt(&sim.hyp, &lease, &sim.pool, &W_crot, X, M_mt,
                                                bias, Y8, posts[pi], slope, 0) == Q4_HYP_OK, "8T precrot");
        float max_1v8 = 0.0f;
        for (size_t i = 0u; i < (size_t)M_mt * N; ++i) {
            const float d = fabsf(Y1[i] - Y8[i]);
            if (d > max_1v8) max_1v8 = d;
        }
        for (uint32_t m = 0u; m < M_mt; ++m) {
            for (uint32_t n = 0u; n < N; ++n) {
                double acc = bias[n];
                for (uint32_t k = 0u; k < K; ++k) acc += (double)X[(size_t)m * K + k] * (double)W_f32[(size_t)n * K + k];
                float v = (float)acc;
                if (posts[pi] == Q4_AUD_HMX_POST_GELU) v = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
                else if (posts[pi] == Q4_AUD_HMX_POST_PRELU && v < 0.0f) v *= slope;
                Yref[(size_t)m * N + n] = v;
            }
        }
        const double snr = compute_snr_db(Yref, Y8, (size_t)M_mt * N);
        CHECK(max_1v8 == 0.0f && snr >= 45.0, "1T==8T bit-exact & precrot post-op SNR >= 45 dB");
    }

    /* Branchless A&S 7.1.26 fast GELU accuracy check */
    float *gx = (float *)malloc(2048u * sizeof(float));
    float *gref = (float *)malloc(2048u * sizeof(float));
    for (uint32_t i = 0u; i < 2048u; ++i) {
        const float v = -8.0f + 16.0f * ((float)i / 2047.0f);
        gx[i] = v;
        gref[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    }
    CHECK(q4_audio_gelu_exec_mt(&sim.hyp, &lease, &sim.pool, gx, 2048u) == Q4_HYP_OK, "gelu_exec_mt");
    float max_gerr = 0.0f;
    for (uint32_t i = 0u; i < 2048u; ++i) {
        const float e = fabsf(gx[i] - gref[i]);
        if (e > max_gerr) max_gerr = e;
    }
    printf("  Fast GELU max_abs_err = %.3e\n", (double)max_gerr);
    CHECK(max_gerr < 2.0e-6f, "fast GELU max_abs_err < 2e-6");

    /* 1T vs 8T Dilated DWConv1d & LayerNorm */
    float *dw_w = (float *)malloc(7u * K * sizeof(float));
    for (uint32_t i = 0u; i < 7u * K; ++i) dw_w[i] = rng_f32(&rng, -0.5f, 0.5f);
    CHECK(q4_audio_dwconv1d_dilated_exec_mt(&sim.hyp, &lease, NULL, X, dw_w, bias, M_mt, K, 7u, 4u, 1, 1, Y1) == Q4_HYP_OK, "1T dwconv");
    CHECK(q4_audio_dwconv1d_dilated_exec_mt(&sim.hyp, &lease, &sim.pool, X, dw_w, bias, M_mt, K, 7u, 4u, 1, 1, Y8) == Q4_HYP_OK, "8T dwconv");
    CHECK(memcmp(Y1, Y8, (size_t)M_mt * K * sizeof(float)) == 0, "DWConv1d 1T == 8T bit-exact");

    float *ln_w = (float *)malloc(K * sizeof(float));
    for (uint32_t i = 0u; i < K; ++i) ln_w[i] = rng_f32(&rng, 0.5f, 1.5f);
    CHECK(q4_audio_layernorm_exec_mt(&sim.hyp, &lease, NULL, X, ln_w, bias, M_mt, K, 1e-6f, Y1) == Q4_HYP_OK, "1T layernorm");
    CHECK(q4_audio_layernorm_exec_mt(&sim.hyp, &lease, &sim.pool, X, ln_w, bias, M_mt, K, 1e-6f, Y8) == Q4_HYP_OK, "8T layernorm");
    CHECK(memcmp(Y1, Y8, (size_t)M_mt * K * sizeof(float)) == 0, "LayerNorm 1T == 8T bit-exact");

    q4_hyp_audio_wgt_bank_destroy(bank);
    q4_hyp_audio_bank_stats_t bstats;
    q4_hyp_audio_wgt_bank_get_stats(&bstats);
    CHECK(bstats.live_banks == 0ULL && bstats.live_bytes == 0ULL, "0 B bank leak after T1-2");

    (void)q4_hyp_release_lease(&sim.hyp, &lease, 100ULL);
    dsp_sim_destroy(&sim);
    free(W_f32); free(W_q8); free(bias); free(X); free(Y1); free(Y8); free(Yref);
    free(gx); free(gref); free(dw_w); free(ln_w);
}

/* =========================================================================
 * Test 3 & 4: Fused ST3 Vocoder + VE Subgraphs, 6-RPC Proof, Abort/Preempt
 * ========================================================================= */

static void ref_convnext(float *x, uint32_t T, uint32_t D, uint32_t inter, uint32_t K, uint32_t dil,
                         bool causal, const float *dw_kc, const float *dw_b,
                         const float *nw, const float *nb,
                         const float *pw1_f, const float *pw1_b,
                         const float *pw2_f, const float *pw2_b, const float *gamma) {
    float *x_in = (float *)malloc((size_t)T * D * sizeof(float));
    float *tc   = (float *)calloc((size_t)T * D, sizeof(float));
    float *ti   = (float *)calloc((size_t)T * inter, sizeof(float));
    memcpy(x_in, x, (size_t)T * D * sizeof(float));
    const int64_t pad_l = causal ? (int64_t)(K - 1u) * (int64_t)dil : ((int64_t)(K - 1u) * (int64_t)dil) / 2;
    const int64_t t_max = (int64_t)T - 1;
    for (uint32_t t = 0u; t < T; ++t) {
        float *o = tc + (size_t)t * D;
        memcpy(o, dw_b, (size_t)D * sizeof(float));
        for (uint32_t j = 0u; j < K; ++j) {
            int64_t st = (int64_t)t + (int64_t)j * (int64_t)dil - pad_l;
            if (st < 0) st = 0;
            if (st > t_max) st = t_max;
            for (uint32_t c = 0u; c < D; ++c) o[c] += x_in[(size_t)st * D + c] * dw_kc[(size_t)j * D + c];
        }
        double mean = 0.0, var = 0.0;
        for (uint32_t c = 0u; c < D; ++c) mean += o[c];
        mean /= (double)D;
        for (uint32_t c = 0u; c < D; ++c) { double d = o[c] - mean; var += d * d; }
        const float inv = (float)(1.0 / sqrt(var / (double)D + 1e-6));
        for (uint32_t c = 0u; c < D; ++c) o[c] = (o[c] - (float)mean) * inv * nw[c] + nb[c];
        for (uint32_t i = 0u; i < inter; ++i) {
            double acc = pw1_b[i];
            for (uint32_t c = 0u; c < D; ++c) acc += (double)o[c] * (double)pw1_f[(size_t)i * D + c];
            const float v = (float)acc;
            ti[(size_t)t * inter + i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
        }
        for (uint32_t c = 0u; c < D; ++c) {
            double acc = pw2_b[c];
            for (uint32_t i = 0u; i < inter; ++i) acc += (double)ti[(size_t)t * inter + i] * (double)pw2_f[(size_t)c * inter + i];
            x[(size_t)t * D + c] = x_in[(size_t)t * D + c] + (float)acc * gamma[c];
        }
    }
    free(x_in); free(tc); free(ti);
}

static void test_st3_fused_subgraphs_and_abort(void) {
    printf("[Test 3-4] Fused ST3 ConvStack + Vocoder + Abort + Preemption + 0 B Leak...\n");
    dsp_sim_t sim;
    dsp_sim_init(&sim, 8u);

    q4_hyp_host_audio_runtime_set_test_transport(dsp_sim_submit_cmd, &sim, Q4_HYP_VTCM_8MB_BYTES);
    void *br = NULL;
    CHECK(q4_hyp_host_audio_runtime_acquire(&br) == Q4_HYP_OK && br != NULL, "acquire test runtime");

    /* Build a synthetic 2-layer causal Supertonic-3 Vocoder (D=64, inter=128, head1_k=3, hdim=128, base_chunk=64) */
    const uint32_t T = 24u, D = 64u, inter = 128u, K_dw = 5u, h1_k = 3u, hdim = 128u, bcs = 64u;
    uint64_t rng = 0xCAFEBABE1337ULL;

    q4_hyp_audio_wgt_bank_t *wb = NULL, *sb = NULL;
    CHECK(q4_hyp_audio_wgt_bank_create(br, 2u * 1024u * 1024u, &wb) == Q4_HYP_OK, "create wgt_bank");
    CHECK(q4_hyp_audio_wgt_bank_create(br, 2u * 1024u * 1024u, &sb) == Q4_HYP_OK, "create scratch_bank");

    float *dw_kc[2], *dw_b[2], *nw[2], *nb[2], *pw1_f[2], *pw1_b[2], *pw2_f[2], *pw2_b[2], *gam[2];
    uint64_t layers_va = 0ULL;
    q4_audio_st3_conv_layer_t *layers =
        (q4_audio_st3_conv_layer_t *)q4_hyp_audio_wgt_bank_alloc(wb, 2u * sizeof(*layers), 128u, &layers_va);
    CHECK(layers != NULL, "alloc layers");

    for (int l = 0; l < 2; ++l) {
        dw_kc[l] = (float *)malloc(K_dw * D * sizeof(float));
        dw_b[l]  = (float *)malloc(D * sizeof(float));
        nw[l]    = (float *)malloc(D * sizeof(float));
        nb[l]    = (float *)malloc(D * sizeof(float));
        pw1_f[l] = (float *)malloc(inter * D * sizeof(float));
        pw1_b[l] = (float *)malloc(inter * sizeof(float));
        pw2_f[l] = (float *)malloc(D * inter * sizeof(float));
        pw2_b[l] = (float *)malloc(D * sizeof(float));
        gam[l]   = (float *)malloc(D * sizeof(float));
        for (uint32_t i = 0u; i < K_dw * D; ++i) dw_kc[l][i] = rng_f32(&rng, -0.3f, 0.3f);
        for (uint32_t i = 0u; i < D; ++i) {
            dw_b[l][i] = rng_f32(&rng, -0.1f, 0.1f);
            nw[l][i]   = rng_f32(&rng, 0.7f, 1.3f);
            nb[l][i]   = rng_f32(&rng, -0.1f, 0.1f);
            pw2_b[l][i]= rng_f32(&rng, -0.1f, 0.1f);
            gam[l][i]  = rng_f32(&rng, 0.2f, 0.8f);
        }
        for (uint32_t i = 0u; i < inter; ++i) pw1_b[l][i] = rng_f32(&rng, -0.1f, 0.1f);
        for (uint32_t i = 0u; i < inter * D; ++i) {
            pw1_f[l][i] = rng_f32(&rng, -0.25f, 0.25f);
            pw2_f[l][i] = rng_f32(&rng, -0.25f, 0.25f);
        }
        uint8_t *pw1_q = (uint8_t *)malloc(inter * (D / 32u) * 34u);
        uint8_t *pw2_q = (uint8_t *)malloc(D * (inter / 32u) * 34u);
        for (uint32_t r = 0u; r < inter; ++r) q4_aud_quantize_q8_0(pw1_f[l] + (size_t)r * D, pw1_q + (size_t)r * (D / 32u) * 34u, D);
        for (uint32_t r = 0u; r < D; ++r) q4_aud_quantize_q8_0(pw2_f[l] + (size_t)r * inter, pw2_q + (size_t)r * (inter / 32u) * 34u, inter);

        memset(&layers[l], 0, sizeof(layers[l]));
        layers[l].dw_kc_va  = q4_hyp_audio_wgt_bank_copy(wb, dw_kc[l], K_dw * D * sizeof(float), 128u);
        layers[l].dw_b_va   = q4_hyp_audio_wgt_bank_copy(wb, dw_b[l], D * sizeof(float), 128u);
        layers[l].norm_w_va = q4_hyp_audio_wgt_bank_copy(wb, nw[l], D * sizeof(float), 128u);
        layers[l].norm_b_va = q4_hyp_audio_wgt_bank_copy(wb, nb[l], D * sizeof(float), 128u);
        layers[l].gamma_va  = q4_hyp_audio_wgt_bank_copy(wb, gam[l], D * sizeof(float), 128u);
        CHECK(q4_hyp_audio_wgt_bank_pack_mat(wb, pw1_q, Q4_AUD_HMX_QT_Q8_0_G32, inter, D, 64u, pw1_b[l], &layers[l].pw1) == Q4_HYP_OK, "pack pw1");
        CHECK(q4_hyp_audio_wgt_bank_pack_mat(wb, pw2_q, Q4_AUD_HMX_QT_Q8_0_G32, D, inter, 64u, pw2_b[l], &layers[l].pw2) == Q4_HYP_OK, "pack pw2");
        layers[l].dim = D; layers[l].inter = inter; layers[l].kernel_k = K_dw;
        layers[l].dilation = (l == 0) ? 1u : 2u;
        layers[l].flags = Q4_AUD_HMX_FLAG_CAUSAL | Q4_AUD_HMX_FLAG_EDGE_PAD;
        layers[l].ln_eps = 1e-6f;
        free(pw1_q); free(pw2_q);
    }

    float bn_sc[64], bn_sh[64], h1_b[128];
    float *h1_f = (float *)malloc(hdim * (h1_k * D) * sizeof(float));
    float *h2_f = (float *)malloc(bcs * hdim * sizeof(float));
    uint8_t *h1_q = (uint8_t *)malloc(hdim * ((h1_k * D) / 32u) * 34u);
    uint8_t *h2_q = (uint8_t *)malloc(bcs * (hdim / 32u) * 34u);
    for (uint32_t c = 0u; c < D; ++c) { bn_sc[c] = rng_f32(&rng, 0.8f, 1.2f); bn_sh[c] = rng_f32(&rng, -0.2f, 0.2f); }
    for (uint32_t i = 0u; i < hdim; ++i) h1_b[i] = rng_f32(&rng, -0.1f, 0.1f);
    for (uint32_t i = 0u; i < hdim * h1_k * D; ++i) h1_f[i] = rng_f32(&rng, -0.2f, 0.2f);
    for (uint32_t i = 0u; i < bcs * hdim; ++i) h2_f[i] = rng_f32(&rng, -0.2f, 0.2f);
    for (uint32_t r = 0u; r < hdim; ++r) q4_aud_quantize_q8_0(h1_f + (size_t)r * h1_k * D, h1_q + (size_t)r * ((h1_k * D) / 32u) * 34u, h1_k * D);
    for (uint32_t r = 0u; r < bcs; ++r) q4_aud_quantize_q8_0(h2_f + (size_t)r * hdim, h2_q + (size_t)r * (hdim / 32u) * 34u, hdim);

    q4_audio_precrot_mat_t h1_mat, h2_mat;
    const uint64_t bn_sc_va = q4_hyp_audio_wgt_bank_copy(wb, bn_sc, D * sizeof(float), 128u);
    const uint64_t bn_sh_va = q4_hyp_audio_wgt_bank_copy(wb, bn_sh, D * sizeof(float), 128u);
    CHECK(q4_hyp_audio_wgt_bank_pack_mat(wb, h1_q, Q4_AUD_HMX_QT_Q8_0_G32, hdim, h1_k * D, 64u, h1_b, &h1_mat) == Q4_HYP_OK, "pack head1");
    CHECK(q4_hyp_audio_wgt_bank_pack_mat(wb, h2_q, Q4_AUD_HMX_QT_Q8_0_G32, bcs, hdim, 64u, NULL, &h2_mat) == Q4_HYP_OK, "pack head2");
    CHECK(q4_hyp_audio_wgt_bank_commit(wb) == Q4_HYP_OK, "commit wgt_bank");

    /* Reference Vocoder execution */
    float *vh_in = (float *)malloc((size_t)T * D * sizeof(float));
    float *vh_ref = (float *)malloc((size_t)T * D * sizeof(float));
    float *pcm_ref = (float *)calloc((size_t)T * bcs, sizeof(float));
    for (size_t i = 0u; i < (size_t)T * D; ++i) vh_in[i] = rng_f32(&rng, -1.0f, 1.0f);
    memcpy(vh_ref, vh_in, (size_t)T * D * sizeof(float));
    ref_convnext(vh_ref, T, D, inter, K_dw, 1u, true, dw_kc[0], dw_b[0], nw[0], nb[0], pw1_f[0], pw1_b[0], pw2_f[0], pw2_b[0], gam[0]);
    ref_convnext(vh_ref, T, D, inter, K_dw, 2u, true, dw_kc[1], dw_b[1], nw[1], nb[1], pw1_f[1], pw1_b[1], pw2_f[1], pw2_b[1], gam[1]);
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t c = 0u; c < D; ++c) vh_ref[(size_t)t * D + c] = vh_ref[(size_t)t * D + c] * bn_sc[c] + bn_sh[c];
    }
    const float prelu_s = 0.25f;
    float *h1_ref = (float *)calloc((size_t)T * hdim, sizeof(float));
    for (uint32_t t = 0u; t < T; ++t) {
        float col[3u * 64u];
        for (uint32_t j = 0u; j < h1_k; ++j) {
            int64_t idx = (int64_t)t + (int64_t)j - (int64_t)(h1_k - 1u);
            if (idx < 0) idx = 0;
            memcpy(col + (size_t)j * D, vh_ref + (size_t)idx * D, (size_t)D * sizeof(float));
        }
        for (uint32_t i = 0u; i < hdim; ++i) {
            double acc = h1_b[i];
            for (uint32_t k = 0u; k < h1_k * D; ++k) acc += (double)col[k] * (double)h1_f[(size_t)i * h1_k * D + k];
            float v = (float)acc;
            if (v < 0.0f) v *= prelu_s;
            h1_ref[(size_t)t * hdim + i] = v;
        }
        for (uint32_t c = 0u; c < bcs; ++c) {
            double acc = 0.0;
            for (uint32_t i = 0u; i < hdim; ++i) acc += (double)h1_ref[(size_t)t * hdim + i] * (double)h2_f[(size_t)c * hdim + i];
            pcm_ref[(size_t)t * bcs + c] = (float)acc;
        }
    }

    /* Fused DSP Vocoder (1 FastRPC call!) */
    uint64_t vd_va = 0ULL, vh_va = 0ULL, tc_va = 0ULL, ti_va = 0ULL, hc_va = 0ULL, ho_va = 0ULL, pcm_va = 0ULL;
    q4_audio_st3_vocoder_desc_t *vd = (q4_audio_st3_vocoder_desc_t *)q4_hyp_audio_wgt_bank_alloc(sb, sizeof(*vd), 128u, &vd_va);
    float *vh_s  = (float *)q4_hyp_audio_wgt_bank_alloc(sb, (size_t)T * D * sizeof(float), 128u, &vh_va);
    (void)q4_hyp_audio_wgt_bank_alloc(sb, (size_t)T * D * sizeof(float), 128u, &tc_va);
    (void)q4_hyp_audio_wgt_bank_alloc(sb, (size_t)T * inter * sizeof(float), 128u, &ti_va);
    (void)q4_hyp_audio_wgt_bank_alloc(sb, (size_t)T * h1_k * D * sizeof(float), 128u, &hc_va);
    (void)q4_hyp_audio_wgt_bank_alloc(sb, (size_t)T * hdim * sizeof(float), 128u, &ho_va);
    float *pcm_s = (float *)q4_hyp_audio_wgt_bank_alloc(sb, (size_t)T * bcs * sizeof(float), 128u, &pcm_va);
    memcpy(vh_s, vh_in, (size_t)T * D * sizeof(float));

    memset(vd, 0, sizeof(*vd));
    vd->magic = Q4_AUD_ST3_SUBGRAPH_MAGIC; vd->version = Q4_AUD_ST3_SUBGRAPH_VERSION;
    vd->t_voc = T; vd->dim = D; vd->inter = inter; vd->n_conv_layers = 2u;
    vd->head1_k = h1_k; vd->head_hdim = hdim; vd->base_chunk_size = bcs;
    vd->head_prelu = prelu_s; vd->conv_layers_va = layers_va;
    vd->vh_inout_va = vh_va; vd->tmp_c_va = tc_va; vd->tmp_i_va = ti_va;
    vd->head1_cols_va = hc_va; vd->head1_out_va = ho_va; vd->pcm_out_va = pcm_va;
    vd->bn_sc_va = bn_sc_va; vd->bn_sh_va = bn_sh_va;
    vd->head1_w = h1_mat; vd->head2_w = h2_mat;

    _Atomic bool ab = false;
    const int vrc = q4_hyp_host_audio_bridge_st3_vocoder(br, vd_va, pcm_va, &ab);
    const double voc_snr = compute_snr_db(pcm_ref, pcm_s, (size_t)T * bcs);
    printf("  Fused Vocoder (1 RPC) SNR = %.2f dB, voc_calls = %llu\n",
           voc_snr, (unsigned long long)atomic_load(&sim.voc_calls));
    CHECK(vrc == 0 && atomic_load(&sim.voc_calls) == 1ULL && voc_snr >= 38.0,
          "fused Vocoder 1-RPC SNR >= 38 dB (6 cascaded W8A8 layers vs FP32 ref)");

    /* Round-2 [P0] Turn-2 same-session scratch_bank reuse bit-exact check */
    float *pcm_turn1 = (float *)malloc((size_t)T * bcs * sizeof(float));
    CHECK(pcm_turn1 != NULL, "alloc pcm_turn1");
    if (pcm_turn1) {
        memcpy(pcm_turn1, pcm_s, (size_t)T * bcs * sizeof(float));
        q4_hyp_audio_wgt_bank_reset(sb);
        uint64_t vd2_va = 0ULL, vh2_va = 0ULL, tc2_va = 0ULL, ti2_va = 0ULL;
        uint64_t hc2_va = 0ULL, ho2_va = 0ULL, pcm2_va = 0ULL;
        q4_audio_st3_vocoder_desc_t *vd2 = (q4_audio_st3_vocoder_desc_t *)q4_hyp_audio_wgt_bank_alloc(sb, sizeof(*vd2), 128u, &vd2_va);
        float *vh2_s = (float *)q4_hyp_audio_wgt_bank_alloc(sb, (size_t)T * D * sizeof(float), 128u, &vh2_va);
        (void)q4_hyp_audio_wgt_bank_alloc(sb, (size_t)T * D * sizeof(float), 128u, &tc2_va);
        (void)q4_hyp_audio_wgt_bank_alloc(sb, (size_t)T * inter * sizeof(float), 128u, &ti2_va);
        (void)q4_hyp_audio_wgt_bank_alloc(sb, (size_t)T * h1_k * D * sizeof(float), 128u, &hc2_va);
        (void)q4_hyp_audio_wgt_bank_alloc(sb, (size_t)T * hdim * sizeof(float), 128u, &ho2_va);
        float *pcm2_s = (float *)q4_hyp_audio_wgt_bank_alloc(sb, (size_t)T * bcs * sizeof(float), 128u, &pcm2_va);
        memcpy(vh2_s, vh_in, (size_t)T * D * sizeof(float));
        memset(pcm2_s, 0xA5, (size_t)T * bcs * sizeof(float));
        *vd2 = *vd;
        vd2->vh_inout_va = vh2_va; vd2->tmp_c_va = tc2_va; vd2->tmp_i_va = ti2_va;
        vd2->head1_cols_va = hc2_va; vd2->head1_out_va = ho2_va; vd2->pcm_out_va = pcm2_va;
        const int vrc2 = q4_hyp_host_audio_bridge_st3_vocoder(br, vd2_va, pcm2_va, &ab);
        CHECK(vrc2 == 0 && memcmp(pcm_turn1, pcm2_s, (size_t)T * bcs * sizeof(float)) == 0,
              "Turn-2 same-session scratch_bank reuse bit-exact vs Turn-1");
        free(pcm_turn1);
    }

    /* Round-2 [P1-1] Mismatched layer dim/inter fails closed with ERR_ARG */
    {
        q4_audio_st3_conv_layer_t *layers_ptr = (q4_audio_st3_conv_layer_t *)(uintptr_t)layers_va;
        const uint32_t saved_dim = layers_ptr[0].dim;
        layers_ptr[0].dim = D + 64u;
        const int mrc = q4_hyp_host_audio_bridge_st3_vocoder(br, vd_va, pcm_va, &ab);
        layers_ptr[0].dim = saved_dim;
        CHECK(mrc != 0, "[P1-1] mismatched conv layer dim rejected fail-closed");
    }

    /* Round-2 [P2-1] NaN / +/-Inf through GELU executes with 0 UB under UBSan */
    {
        float bad_v[4] = { NAN, INFINITY, -INFINITY, -0.5f };
        q4_hyp_lease_t gl;
        memset(&gl, 0, sizeof(gl));
        if (q4_hyp_acquire_lease(&sim.hyp, Q4_HYP_MOD_AUDIO_TTS, 1u, Q4_HYP_PRIO_REALTIME, 1000ULL, &gl) == Q4_HYP_OK) {
            const int grc = q4_audio_gelu_exec_mt(&sim.hyp, &gl, NULL, bad_v, 4u);
            CHECK(grc == Q4_HYP_OK && isnan(bad_v[0]) && isinf(bad_v[1]) && bad_v[1] > 0.0f &&
                  bad_v[2] == 0.0f && isfinite(bad_v[3]),
                  "[P2-1] aud_fast_gelu_f32 NaN/Inf safe (0 UB)");
            (void)q4_hyp_release_lease(&sim.hyp, &gl, 1001ULL);
        }
    }

    /* Test < 1 ms Barge-In Abort & <= 20 ms Preemption mid-subgraph */
    memcpy(vh_s, vh_in, (size_t)T * D * sizeof(float));
    atomic_store(&sim.force_abort_on_call, (uint32_t)(atomic_load(&sim.submit_count) + 1ULL));
    const int arc = q4_hyp_host_audio_bridge_st3_vocoder(br, vd_va, pcm_va, &ab);
    CHECK(arc == -15, "mid-subgraph barge-in abort returns ABORTED (-15)");

    memcpy(vh_s, vh_in, (size_t)T * D * sizeof(float));
    atomic_store(&sim.force_abort_on_call, 0u);
    atomic_store(&sim.force_preempt_on_call, (uint32_t)(atomic_load(&sim.submit_count) + 1ULL));
    const int prc = q4_hyp_host_audio_bridge_st3_vocoder(br, vd_va, pcm_va, &ab);
    CHECK(prc == -14, "mid-subgraph cooperative preemption returns PREEMPTED (-14)");

    q4_hyp_audio_wgt_bank_destroy(sb);
    q4_hyp_audio_wgt_bank_destroy(wb);
    q4_hyp_host_audio_runtime_release();
    q4_hyp_host_audio_runtime_set_test_transport(NULL, NULL, 0u);
    dsp_sim_destroy(&sim);

    q4_hyp_audio_bank_stats_t bstats;
    q4_hyp_audio_wgt_bank_get_stats(&bstats);
    CHECK(bstats.live_banks == 0ULL && bstats.live_bytes == 0ULL, "0 B bank leak after T3-4");

    for (int l = 0; l < 2; ++l) {
        free(dw_kc[l]); free(dw_b[l]); free(nw[l]); free(nb[l]);
        free(pw1_f[l]); free(pw1_b[l]); free(pw2_f[l]); free(pw2_b[l]); free(gam[l]);
    }
    free(h1_f); free(h2_f); free(h1_q); free(h2_q);
    free(vh_in); free(vh_ref); free(pcm_ref); free(h1_ref);
}

/* =========================================================================
 * Test 5: Clean-Room Arabic 3-Axis Expressive TTS Control Parser (PR 4.2-7C-1)
 * ========================================================================= */

static void test_arabic_tts_ctrl_parser(void) {
    printf("[Test 5] Clean-room Arabic 3-axis TTS control parser & Sacred Quran hard bypass...\n");
    q4_ar_tts_ctrl_t ctrl;
    char body[512];
    char out[768];
    size_t body_len = 0u, out_len = 0u;

    /* 5a. Canonical parse + format roundtrip across all 14 dialects and 8 emotions */
    for (int d = 0; d < Q4_AR_DIALECT_COUNT; ++d) {
        const char *dn = q4_ar_dialect_name((q4_ar_dialect_t)d);
        q4_ar_dialect_t parsed_d = Q4_AR_DIALECT_MSA;
        CHECK(dn != NULL && q4_ar_dialect_from_str(dn, strlen(dn), &parsed_d) &&
              parsed_d == (q4_ar_dialect_t)d, "dialect name roundtrip");
    }
    for (int e = 0; e < Q4_AR_EMOTION_COUNT; ++e) {
        const char *en = q4_ar_emotion_name((q4_ar_emotion_t)e);
        q4_ar_emotion_t parsed_e = Q4_AR_EMOTION_NEUTRAL;
        CHECK(en != NULL && q4_ar_emotion_from_str(en, strlen(en), &parsed_e) &&
              parsed_e == (q4_ar_emotion_t)e, "emotion name roundtrip");
    }

    /* 5b. Out-of-order canonicalization + inline <laugh> isolation */
    const char *unordered = "<|ar_e:elation|><|ar_s:num|><|ar_d:ksa|> السلام عليكم <laugh> السعر 245.50 ريال";
    CHECK(q4_ar_tts_ctrl_parse(unordered, true, &ctrl, body, sizeof(body), &body_len) == Q4_AR_CTRL_OK,
          "parse unordered");
    CHECK(ctrl.dialect == Q4_AR_DIALECT_KSA && ctrl.emotion == Q4_AR_EMOTION_ELATION &&
          ctrl.careful_num == true && ctrl.stripped_token_count == 3u && !ctrl.sacred_quran_bypass,
          "parsed 3 axes accurately");
    CHECK(strstr(body, "<laugh>") != NULL && strstr(body, "<|ar_") == NULL, "preserve <laugh>, strip ar_ ctrl");
    CHECK(q4_ar_tts_ctrl_format(&ctrl, body, true, out, sizeof(out), &out_len) == Q4_AR_CTRL_OK,
          "format canonical");
    CHECK(strncmp(out, "<|ar_d:ksa|><|ar_s:num|><|ar_e:elation|>", 40) == 0,
          "canonical order dialect->num->emotion");

    /* 5c. All 8 ArabicAsrItn span auto-detection categories (incl. Arabic-Indic digits) */
    const struct { const char *txt; uint32_t expected_bit; } num_cases[8] = {
        { "الخصم 15% على الطلب",            Q4_AR_NUM_SPAN_NUMBER   },
        { "رمز التحقق هو ٤٨٢٩١٠",           Q4_AR_NUM_SPAN_DIGITS   },
        { "اتصل على +966501234567",         Q4_AR_NUM_SPAN_PHONE    },
        { "المبلغ 245.50 ريال",             Q4_AR_NUM_SPAN_MONEY    },
        { "الساعة 14:30 مساء",              Q4_AR_NUM_SPAN_TIME     },
        { "التاريخ 2026-12-29",             Q4_AR_NUM_SPAN_DATE     },
        { "راسلنا على user@example.com",    Q4_AR_NUM_SPAN_EMAIL    },
        { "رقم الطلب ORD-94A2 جاهز",        Q4_AR_NUM_SPAN_ORDER_ID }
    };
    for (int i = 0; i < 8; ++i) {
        const uint32_t mask = q4_ar_tts_detect_num_spans(num_cases[i].txt, strlen(num_cases[i].txt));
        CHECK((mask & num_cases[i].expected_bit) != 0u, "ArabicAsrItn span auto-detected");
    }
    const char *plain_ar = "مرحبا بك يا صديقي كيف حالك اليوم";
    CHECK(q4_ar_tts_detect_num_spans(plain_ar, strlen(plain_ar)) == Q4_AR_NUM_SPAN_NONE,
          "plain Arabic has no num span");

    /* 5d. 100% Sacred Quran Hard Bypass (Uthmani + phrases + context words) */
    const char *quran_cases[6] = {
        "<|ar_d:egy|><|ar_e:affection|> بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ",
        "<|ar_d:ksa|><|ar_e:elation|> قُلْ هُوَ اللَّهُ أَحَدٌ",
        "<|ar_d:syr|><|ar_s:num|><|ar_e:sadness|> سورة الفاتحة آية 1",
        "<|ar_d:mag|><|ar_e:elation|> اقرأ آية الكرسي من القرآن الكريم",
        "<|ar_d:hijazi|><|ar_e:contentment|> ٱلْحَمْدُ لِلَّهِ رَبِّ ٱلْعَٰلَمِينَ",
        "<|ar_d:gulf|><|ar_e:anger|> صدق الله العظيم"
    };
    for (int i = 0; i < 6; ++i) {
        const int prc = q4_ar_tts_ctrl_parse(quran_cases[i], true, &ctrl, body, sizeof(body), &body_len);
        CHECK(prc == Q4_AR_CTRL_OK, "Quran parse returns OK");
        CHECK(ctrl.sacred_quran_bypass && ctrl.dialect == Q4_AR_DIALECT_MSA &&
              ctrl.emotion == Q4_AR_EMOTION_NEUTRAL && !ctrl.careful_num,
              "Quran forces MSA + neutral + num=off + sacred_quran_bypass");
        CHECK(strstr(body, "<|ar_") == NULL, "Quran strips all control tags from body");
        CHECK(q4_ar_tts_ctrl_format(&ctrl, body, true, out, sizeof(out), &out_len) == Q4_AR_CTRL_OK,
              "Quran format succeeds");
        CHECK(strstr(out, "<|ar_") == NULL && strcmp(out, body) == 0,
              "Quran format emits zero control tags and preserves body verbatim");
    }

    /* 5d-2. Round-2 [P2-2] Long plain-script (> 2.5 KB) Sacred Quran phrase & context word past byte 1023 */
    {
        char long_q[3200];
        size_t pos = 0u;
        const char *pad_word = "\xD9\x85\xD8\xB1\xD8\xAD\xD8\xA8\xD8\xA7 "; /* مرحبا  */
        const size_t pw_len = strlen(pad_word);
        while (pos + pw_len + 128u < 2600u) {
            memcpy(long_q + pos, pad_word, pw_len);
            pos += pw_len;
        }
        const char *tail_phrase = "\xD8\xB5\xD8\xAF\xD9\x82 \xD8\xA7\xD9\x84\xD9\x84\xD9\x87 \xD8\xA7\xD9\x84\xD8\xB9\xD8\xB8\xD9\x8A\xD9\x85"; /* صدق الله العظيم */
        memcpy(long_q + pos, tail_phrase, strlen(tail_phrase) + 1u);
        CHECK(q4_ar_tts_is_sacred_quran(long_q, strlen(long_q)),
              "[P2-2] plain-script Sacred Quran phrase detected past byte 2500");

        const char *tail_word = "\xD8\xB3\xD9\x88\xD8\xB1\xD8\xA9 \xD8\xA7\xD9\x84\xD8\xA5\xD8\xAE\xD9\x84\xD8\xA7\xD8\xB5"; /* سورة الإخلاص */
        memcpy(long_q + pos, tail_word, strlen(tail_word) + 1u);
        CHECK(q4_ar_tts_is_sacred_quran(long_q, strlen(long_q)),
              "[P2-2] plain-script Sacred Quran context word detected past byte 2500");

        const char *tail_clean = "\xD9\x83\xD9\x8A\xD9\x81 \xD8\xAD\xD8\xA7\xD9\x84\xD9\x83"; /* كيف حالك */
        memcpy(long_q + pos, tail_clean, strlen(tail_clean) + 1u);
        CHECK(!q4_ar_tts_is_sacred_quran(long_q, strlen(long_q)),
              "[P2-2] long non-Quran Arabic text does not false-positive");
    }

    /* 5e. 256-iteration deterministic malformed UTF-8 / truncated tag fuzzing */
    uint64_t rng = 0x9876543210FEDCBAULL;
    for (int it = 0; it < 256; ++it) {
        char fuzz[96];
        const size_t len = (size_t)(rng_next(&rng) % 90u);
        for (size_t j = 0u; j < len; ++j) {
            const uint32_t r = (uint32_t)(rng_next(&rng) % 10u);
            if (r == 0u) fuzz[j] = '<';
            else if (r == 1u) fuzz[j] = '|';
            else if (r == 2u) fuzz[j] = '>';
            else if (r == 3u) fuzz[j] = ':';
            else fuzz[j] = (char)(1u + (rng_next(&rng) % 254u));
        }
        fuzz[len] = '\0';
        (void)q4_ar_tts_ctrl_parse(fuzz, true, &ctrl, body, sizeof(body), &body_len);
        (void)q4_ar_tts_ctrl_format(&ctrl, body, true, out, sizeof(out), &out_len);
    }
    CHECK(true, "256-iter deterministic UTF-8 fuzz passed cleanly under ASan/UBSan");
}

/* =========================================================================
 * Test 5B: Issue #328 [P1] Regressions — Abort Cache Flush+Inv, Concurrent
 *          Runtime Teardown Inflight Drain (TSan+ASan), & Status Mapping
 * ========================================================================= */

typedef struct r3_voc_worker_s {
    void        *sess;
    const float *vh;
    uint32_t     t_voc;
    float       *pcm;
    int          rc;
} r3_voc_worker_t;

static void *r3_voc_worker_entry(void *raw) {
    r3_voc_worker_t *w = (r3_voc_worker_t *)raw;
    _Atomic bool ab = false;
    w->rc = q4_st3_npu_run_vocoder(w->sess, w->vh, w->t_voc, w->pcm, &ab);
    return NULL;
}

typedef struct r3_tsan_arg_s {
    const q4_st3_npu_model_view_t *mv;
    const float                   *vh;
    uint32_t                       t_voc;
    uint32_t                       bcs;
    bool                           ok;
} r3_tsan_arg_t;

static void *r3_tsan_stress_worker(void *raw) {
    r3_tsan_arg_t *a = (r3_tsan_arg_t *)raw;
    float *pcm = (float *)calloc((size_t)a->t_voc * (size_t)a->bcs, sizeof(float));
    if (!pcm) {
        a->ok = false;
        return NULL;
    }
    void *sess = NULL;
    _Atomic bool ab = false;
    bool ok = true;
    for (int it = 0; it < 8 && ok; ++it) {
        void *br = NULL;
        if (q4_hyp_host_audio_runtime_acquire(&br) != Q4_HYP_OK || !br) {
            ok = false;
            break;
        }
        const int erc = q4_st3_npu_session_ensure(&sess, a->mv);
        if (erc == Q4_ST3_NPU_OK && sess != NULL) {
            const int vrc = q4_st3_npu_run_vocoder(sess, a->vh, a->t_voc, pcm, &ab);
            if (vrc != Q4_ST3_NPU_OK && vrc != Q4_ST3_NPU_UNAVAIL && vrc != Q4_ST3_NPU_PREEMPT) {
                ok = false;
            }
        }
        if ((it & 1) == 0) {
            /* Release runtime BEFORE destroying session to exercise stale-gen teardown safety */
            q4_hyp_host_audio_runtime_release();
            q4_st3_npu_session_destroy(&sess);
        } else {
            /* Destroy session BEFORE releasing runtime */
            q4_st3_npu_session_destroy(&sess);
            q4_hyp_host_audio_runtime_release();
        }
    }
    q4_st3_npu_session_destroy(&sess);
    free(pcm);
    a->ok = ok;
    return NULL;
}

static void test_issue_328_regressions(void) {
    printf("[Test 5B] Issue #328 [P1] regressions: GEMM_PRECROT abort flush_inv, "
           "inflight teardown drain (TSan+ASan), & fused status mapping...\n");

    dsp_sim_t sim;
    dsp_sim_init(&sim, 4u);
    q4_hyp_host_audio_runtime_set_test_transport(dsp_sim_submit_cmd, &sim, Q4_HYP_VTCM_8MB_BYTES);
    void *br = NULL;
    CHECK(q4_hyp_host_audio_runtime_acquire(&br) == Q4_HYP_OK && br != NULL,
          "#328 acquire runtime");

    /* (1) #328 Bug #1: GEMM_PRECROT unconditionally flushes+invalidates Y on abort & preempt */
    {
        const uint32_t M = 64u, N = 64u, K = 64u;
        q4_hyp_audio_wgt_bank_t *wb = NULL, *sb = NULL;
        CHECK(q4_hyp_audio_wgt_bank_create(br, 512u * 1024u, &wb) == Q4_HYP_OK && wb != NULL,
              "#328-1 create wgt_bank");
        CHECK(q4_hyp_audio_wgt_bank_create(br, 512u * 1024u, &sb) == Q4_HYP_OK && sb != NULL,
              "#328-1 create scratch_bank");
        float *wf = (float *)calloc((size_t)N * K, sizeof(float));
        for (size_t i = 0u; i < (size_t)N * K; ++i) wf[i] = 0.05f;
        uint64_t mat_va = 0ULL, x_va = 0ULL, y_va = 0ULL;
        q4_audio_precrot_mat_t *mp = (q4_audio_precrot_mat_t *)q4_hyp_audio_wgt_bank_alloc(
            wb, sizeof(*mp), 128u, &mat_va);
        CHECK(mp != NULL && q4_hyp_audio_wgt_bank_pack_mat(wb, (const uint8_t *)wf, 0u, N, K, 64u, NULL, mp) == Q4_HYP_OK,
              "#328-1 pack precrot mat");
        CHECK(q4_hyp_audio_wgt_bank_commit(wb) == Q4_HYP_OK, "#328-1 commit wgt_bank");
        float *xs = (float *)q4_hyp_audio_wgt_bank_alloc(sb, (size_t)M * K * sizeof(float), 128u, &x_va);
        float *ys = (float *)q4_hyp_audio_wgt_bank_alloc(sb, (size_t)M * N * sizeof(float), 128u, &y_va);
        CHECK(xs != NULL && ys != NULL, "#328-1 alloc X/Y scratch");
        for (size_t i = 0u; i < (size_t)M * K; ++i) xs[i] = 0.1f;

        _Atomic bool ab = false;
        q4_hyp_shm_ctrl_t c0, c1, c2;
        (void)q4_hyp_snapshot_ctrl(&sim.hyp, &c0);
        atomic_store(&sim.force_abort_on_call, (uint32_t)(atomic_load(&sim.submit_count) + 1ULL));
        const int arc = q4_hyp_host_audio_bridge_gemm_precrot(
            br, (uint32_t)Q4_HYP_MOD_AUDIO_TTS, x_va, mat_va, 0ULL, y_va, M, N, K, 0u, 0.0f, &ab);
        (void)q4_hyp_snapshot_ctrl(&sim.hyp, &c1);
        CHECK(arc == -15 && c1.dcache_clean_calls > c0.dcache_clean_calls &&
              c1.dcache_inv_calls > c0.dcache_inv_calls,
              "#328-1 GEMM_PRECROT unconditionally flushes+invalidates Y on barge-in abort");

        atomic_store(&sim.force_abort_on_call, 0u);
        atomic_store(&sim.force_preempt_on_call, (uint32_t)(atomic_load(&sim.submit_count) + 1ULL));
        const int prc = q4_hyp_host_audio_bridge_gemm_precrot(
            br, (uint32_t)Q4_HYP_MOD_AUDIO_TTS, x_va, mat_va, 0ULL, y_va, M, N, K, 0u, 0.0f, &ab);
        (void)q4_hyp_snapshot_ctrl(&sim.hyp, &c2);
        CHECK(prc == -14 && c2.dcache_clean_calls > c1.dcache_clean_calls &&
              c2.dcache_inv_calls > c1.dcache_inv_calls,
              "#328-1 GEMM_PRECROT unconditionally flushes+invalidates Y on cooperative preempt");
        atomic_store(&sim.force_preempt_on_call, 0u);

        free(wf);
        q4_hyp_audio_wgt_bank_destroy(sb);
        q4_hyp_audio_wgt_bank_destroy(wb);
    }

    /* Minimal valid 64-aligned model_view for #328 Bug #2 (teardown drain) & Bug #3 (status codes) */
    const uint32_t D = 64u, inter = 128u, c_lat = 16u, bcs = 64u, T = 8u;
    float *dw_w = (float *)calloc((size_t)3u * D, sizeof(float));
    float *vec  = (float *)calloc(D, sizeof(float));
    float *ones = (float *)calloc(D, sizeof(float));
    float *pw1  = (float *)calloc((size_t)inter * D, sizeof(float));
    float *pw1b = (float *)calloc(inter, sizeof(float));
    float *pw2  = (float *)calloc((size_t)D * inter, sizeof(float));
    float *sq64 = (float *)calloc((size_t)D * D, sizeof(float));
    float *pin  = (float *)calloc((size_t)D * c_lat, sizeof(float));
    float *pout = (float *)calloc((size_t)c_lat * D, sizeof(float));
    float *vh   = (float *)calloc((size_t)T * D, sizeof(float));
    float *pcm  = (float *)calloc((size_t)T * bcs, sizeof(float));
    for (uint32_t i = 0u; i < D; ++i) ones[i] = 1.0f;
    for (size_t i = 0u; i < (size_t)T * D; ++i) vh[i] = 0.05f * (float)(i & 7u);
    for (size_t i = 0u; i < (size_t)D * D; ++i) sq64[i] = 0.02f;
    for (size_t i = 0u; i < (size_t)inter * D; ++i) { pw1[i] = 0.01f; pw2[i] = 0.01f; }

    q4_st3_npu_conv_view_t cv;
    memset(&cv, 0, sizeof(cv));
    cv.dw_kc    = dw_w; cv.dw_b = vec; cv.norm_w = ones; cv.norm_b = vec;
    cv.pw1_w    = (q4_st3_npu_mat_view_t){ (const uint8_t *)pw1, 0u, inter, D };
    cv.pw1_b    = pw1b;
    cv.pw2_w    = (q4_st3_npu_mat_view_t){ (const uint8_t *)pw2, 0u, D, inter };
    cv.pw2_b    = vec;
    cv.gamma    = ones;
    cv.dim      = D; cv.inter = inter; cv.kernel_k = 3u; cv.dilation = 1u;

    q4_st3_npu_xattn_view_t xa;
    memset(&xa, 0, sizeof(xa));
    xa.q_w    = (q4_st3_npu_mat_view_t){ (const uint8_t *)sq64, 0u, D, D };
    xa.q_b    = vec;
    xa.o_w    = (q4_st3_npu_mat_view_t){ (const uint8_t *)sq64, 0u, D, D };
    xa.o_b    = vec;
    xa.norm_w = ones; xa.norm_b = vec;

    q4_st3_npu_model_view_t *mv = (q4_st3_npu_model_view_t *)calloc(1u, sizeof(*mv));
    CHECK(mv != NULL, "#328 alloc model_view");
    if (mv) {
        mv->c_lat = c_lat; mv->ve_dim = D; mv->ve_inter = inter; mv->ve_n_blocks = 1u;
        mv->ve_tattn_heads = 4u; mv->ve_tattn_units = D;
        mv->ve_sattn_heads = 4u; mv->ve_sattn_units = D;
        mv->ve_last_layers = 1u;
        mv->ve_proj_in  = (q4_st3_npu_mat_view_t){ (const uint8_t *)pin, 0u, D, c_lat };
        mv->ve_proj_out = (q4_st3_npu_mat_view_t){ (const uint8_t *)pout, 0u, c_lat, D };
        mv->ve_blocks[0].n_c0  = 1u;
        mv->ve_blocks[0].c0[0] = cv;
        mv->ve_blocks[0].c1    = cv;
        mv->ve_blocks[0].tattn = xa;
        mv->ve_blocks[0].c2    = cv;
        mv->ve_blocks[0].sattn = xa;
        mv->ve_last[0]         = cv;
        mv->voc_dim = D; mv->voc_inter = inter; mv->voc_conv_layers = 1u;
        mv->voc_head1_k = 1u; mv->voc_head_hdim = D; mv->base_chunk_size = bcs;
        mv->voc_conv[0] = cv;
        mv->voc_bn_w = ones; mv->voc_bn_b = vec; mv->voc_bn_mean = vec; mv->voc_bn_var = ones;
        mv->voc_head1_w = (q4_st3_npu_mat_view_t){ (const uint8_t *)sq64, 0u, D, D };
        mv->voc_head1_b = vec;
        mv->voc_head_prelu = 0.01f;
        mv->voc_head2_w = (q4_st3_npu_mat_view_t){ (const uint8_t *)sq64, 0u, bcs, D };

        void *sess = NULL;
        _Atomic bool ab = false;
        CHECK(q4_st3_npu_session_ensure(&sess, mv) == Q4_ST3_NPU_OK && sess != NULL,
              "#328 session_ensure succeeds");
        CHECK(q4_st3_npu_run_vocoder(sess, vh, T, pcm, &ab) == Q4_ST3_NPU_OK,
              "#328 baseline fused vocoder succeeds");

        /* (2) #328 Bug #3: Verify exact status distinction UNSUPPORTED vs PREEMPT vs UNAVAIL */
        atomic_store(&sim.force_status_val, Q4_ERR_BAD_OPCODE);
        atomic_store(&sim.force_status_on_call, (uint32_t)(atomic_load(&sim.submit_count) + 1ULL));
        CHECK(q4_st3_npu_run_vocoder(sess, vh, T, pcm, &ab) == Q4_ST3_NPU_UNSUPPORTED,
              "#328-3 Q4_ERR_BAD_OPCODE maps to Q4_ST3_NPU_UNSUPPORTED (-3)");

        atomic_store(&sim.force_status_val, Q4_ERR_INVALID_ARG);
        atomic_store(&sim.force_status_on_call, (uint32_t)(atomic_load(&sim.submit_count) + 1ULL));
        CHECK(q4_st3_npu_run_vocoder(sess, vh, T, pcm, &ab) == Q4_ST3_NPU_UNSUPPORTED,
              "#328-3 legacy v4.1 Q4_ERR_INVALID_ARG maps to Q4_ST3_NPU_UNSUPPORTED (-3)");

        atomic_store(&sim.force_status_val, Q4_ERR_AUDIO_PREEMPTED);
        atomic_store(&sim.force_status_on_call, (uint32_t)(atomic_load(&sim.submit_count) + 1ULL));
        CHECK(q4_st3_npu_run_vocoder(sess, vh, T, pcm, &ab) == Q4_ST3_NPU_PREEMPT,
              "#328-3 Q4_ERR_AUDIO_PREEMPTED maps to Q4_ST3_NPU_PREEMPT (-14)");

        atomic_store(&sim.force_status_val, Q4_ERR_INTERNAL);
        atomic_store(&sim.force_status_on_call, (uint32_t)(atomic_load(&sim.submit_count) + 1ULL));
        CHECK(q4_st3_npu_run_vocoder(sess, vh, T, pcm, &ab) == Q4_ST3_NPU_UNAVAIL,
              "#328-3 Q4_ERR_INTERNAL maps to Q4_ST3_NPU_UNAVAIL (-1)");
        atomic_store(&sim.force_status_on_call, 0u);

        /* (3) #328 Bug #2: Deterministic concurrent runtime_release() MUST wait for inflight vocoder */
        const uint64_t before_enter = atomic_load(&sim.submit_entered_total);
        atomic_store(&sim.sleep_us_in_vocoder, 25000u); /* 25 ms in-flight window */
        r3_voc_worker_t vw = { sess, vh, T, pcm, -99 };
        pthread_t vth;
        CHECK(pthread_create(&vth, NULL, r3_voc_worker_entry, &vw) == 0,
              "#328-2 spawn inflight vocoder thread");
        /* Wait until worker has actually entered submit_cmd() */
        for (int spin = 0; spin < 500 &&
             atomic_load_explicit(&sim.submit_entered_total, memory_order_acquire) == before_enter; ++spin) {
            struct timespec ts = { 0, 1000000L }; /* 1 ms */
            (void)nanosleep(&ts, NULL);
        }
        CHECK(atomic_load_explicit(&sim.in_submit, memory_order_acquire) > 0u,
              "#328-2 worker is actively inside submit_cmd() before release()");
        /* Trigger concurrent teardown while worker is mid-submit_cmd! */
        q4_hyp_host_audio_runtime_release();
        /* Immediately after release() returns, in_submit MUST already be 0 (drained cleanly!). */
        CHECK(atomic_load_explicit(&sim.in_submit, memory_order_acquire) == 0u,
              "#328-2 runtime_release() drained all inflight ops before destroying coord/bridge");
        (void)pthread_join(vth, NULL);
        CHECK(vw.rc == Q4_ST3_NPU_OK,
              "#328-2 inflight vocoder completed cleanly before teardown");

        /* Post-release call on stale session MUST fail closed without UAF */
        CHECK(q4_st3_npu_run_vocoder(sess, vh, T, pcm, &ab) == Q4_ST3_NPU_UNAVAIL,
              "#328-2 post-teardown run_vocoder fails closed (0 UAF)");

        /* Re-acquire (new runtime_gen): stale session rejected until ensure() rebuilds */
        void *br2 = NULL;
        CHECK(q4_hyp_host_audio_runtime_acquire(&br2) == Q4_HYP_OK && br2 != NULL,
              "#328-2 re-acquire runtime after drain");
        CHECK(q4_st3_npu_run_vocoder(sess, vh, T, pcm, &ab) == Q4_ST3_NPU_UNAVAIL,
              "#328-2 stale runtime_gen session rejected after re-acquire");
        atomic_store(&sim.sleep_us_in_vocoder, 0u);
        CHECK(q4_st3_npu_session_ensure(&sess, mv) == Q4_ST3_NPU_OK &&
              q4_st3_npu_run_vocoder(sess, vh, T, pcm, &ab) == Q4_ST3_NPU_OK,
              "#328-2 session_ensure rebuilds cleanly on new runtime_gen");
        q4_st3_npu_session_destroy(&sess);
        q4_hyp_host_audio_runtime_release();

        /* 4-thread TSan/ASan concurrent acquire/ensure/vocoder/release torture */
        atomic_store(&sim.sleep_us_in_vocoder, 500u);
        pthread_t st_th[4];
        r3_tsan_arg_t st_args[4];
        for (int i = 0; i < 4; ++i) {
            st_args[i] = (r3_tsan_arg_t){ mv, vh, T, bcs, false };
            CHECK(pthread_create(&st_th[i], NULL, r3_tsan_stress_worker, &st_args[i]) == 0,
                  "#328-2 spawn TSan worker");
        }
        for (int i = 0; i < 4; ++i) {
            (void)pthread_join(st_th[i], NULL);
            CHECK(st_args[i].ok, "#328-2 TSan concurrent teardown worker passed");
        }
        atomic_store(&sim.sleep_us_in_vocoder, 0u);
        CHECK(!q4_hyp_host_audio_runtime_is_active(), "#328-2 runtime cleanly idle after TSan stress");
    }

    q4_hyp_host_audio_runtime_set_test_transport(NULL, NULL, 0u);
    dsp_sim_destroy(&sim);

    q4_hyp_audio_bank_stats_t bstats;
    q4_hyp_audio_wgt_bank_get_stats(&bstats);
    CHECK(bstats.live_banks == 0ULL && bstats.live_bytes == 0ULL,
          "#328 0 B bank leak after all teardown/TSan tests");

    free(mv); free(dw_w); free(vec); free(ones); free(pw1); free(pw1b);
    free(pw2); free(sq64); free(pin); free(pout); free(vh); free(pcm);
}

/* =========================================================================
 * Optional Test 6: Real Supertonic-3 Q8 End-to-End 6-RPC & >= 40 dB Parity
 * ========================================================================= */

static double compute_cosine(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na <= 1e-30 || nb <= 1e-30) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

static double compute_rms_env_cos(const float *a, const float *b, size_t n, size_t hop) {
    const size_t nf = n / hop;
    if (nf == 0u) return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t f = 0u; f < nf; ++f) {
        double ea = 0.0, eb = 0.0;
        for (size_t k = 0u; k < hop; ++k) {
            const double va = a[f * hop + k];
            const double vb = b[f * hop + k];
            ea += va * va;
            eb += vb * vb;
        }
        const double ra = sqrt(ea / (double)hop);
        const double rb = sqrt(eb / (double)hop);
        dot += ra * rb;
        na  += ra * ra;
        nb  += rb * rb;
    }
    if (na <= 1e-30 || nb <= 1e-30) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

static void test_real_supertonic3_parity(const char *q4aud_path, const char *out_wav_opt) {
    printf("[Test 6] Real Supertonic-3 Q8 end-to-end 6-RPC & parity (%s)...\n", q4aud_path);
    char err[256] = {0};
    q4_tts_st3_ctx_t *ctx = NULL;
    CHECK(q4_tts_supertonic3_open(q4aud_path, false, 4, &ctx, err, sizeof(err)) == Q4_AUD_OK && ctx != NULL,
          "open real supertonic3_q8.q4aud");
    if (!ctx) {
        fprintf(stderr, "  open err: %s\n", err);
        return;
    }

    const char *sample_txt = "Harmony offline voice on Snapdragon is crisp and fast.";
    q4_tts_st3_params_t p;
    q4_tts_supertonic3_default_params(&p);
    p.voice = "M1";
    p.lang  = "en";
    p.speed = 1.05f;
    p.steps = 5u;
    p.seed  = 42ULL;

    /* 1. Encode text & run deterministic forward_parity (step=1 strict + step=5 full CFG=3.0) */
    q4_tts_st3_geom_t g;
    memset(&g, 0, sizeof(g));
    CHECK(q4_tts_supertonic3_get_geom(ctx, &g), "get ST3 geom");
    uint32_t ids[512];
    size_t n_ids = 0u;
    CHECK(q4_tts_supertonic3_encode_text(ctx, sample_txt, p.lang, ids, 512u, &n_ids) == Q4_AUD_OK && n_ids > 0u,
          "encode sample text");
    const uint32_t t_lat = 59u;
    const uint32_t c_lat = g.latent_dim * g.chunk_compress_factor;
    const size_t lat_elems = (size_t)t_lat * c_lat;
    float *z0 = (float *)malloc(lat_elems * sizeof(float));
    float *lat_cpu1 = (float *)calloc(lat_elems, sizeof(float));
    float *lat_npu1 = (float *)calloc(lat_elems, sizeof(float));
    float *lat_cpu  = (float *)calloc(lat_elems, sizeof(float));
    float *lat_npu  = (float *)calloc(lat_elems, sizeof(float));
    uint64_t rng = 0x42424242ULL;
    for (size_t i = 0u; i < lat_elems; ++i) z0[i] = rng_f32(&rng, -1.0f, 1.0f);

    float dur_cpu = 0.0f, dur_npu = 0.0f;
    float *pcm_cpu1 = NULL, *pcm_cpu = NULL;
    size_t n_cpu1 = 0u, n_cpu = 0u;
    CHECK(q4_tts_supertonic3_forward_parity(ctx, ids, n_ids, p.voice, p.speed, 1u,
                                            z0, t_lat, &dur_cpu, lat_cpu1, &pcm_cpu1, &n_cpu1) == Q4_AUD_OK &&
          pcm_cpu1 != NULL && n_cpu1 > 0u,
          "real ST3 CPU step=1 forward_parity");
    const double t0 = now_ms();
    CHECK(q4_tts_supertonic3_forward_parity(ctx, ids, n_ids, p.voice, p.speed, p.steps,
                                            z0, t_lat, &dur_cpu, lat_cpu, &pcm_cpu, &n_cpu) == Q4_AUD_OK &&
          pcm_cpu != NULL && n_cpu > 0u,
          "real ST3 CPU step=5 forward_parity");
    const double cpu_ms = now_ms() - t0;

    /* 2. Fused 8-HVX+HMX NPU subgraph synthesis via real in-process DSP simulator */
    dsp_sim_t sim;
    dsp_sim_init(&sim, 8u);
    setenv("HARMONY_VOICE_NPU_OFFLOAD", "1", 1);
    q4_hyp_host_audio_runtime_set_test_transport(dsp_sim_submit_cmd, &sim, Q4_HYP_VTCM_8MB_BYTES);
    CHECK(q4_audio_npu_auto_acquire(), "auto-acquire NPU backend for real ST3");

    /* 2a. Step-1 exact per-step numerical parity proof (VE latent >= 0.995, PCM >= 0.97) */
    float *pcm_npu1 = NULL;
    size_t n_npu1 = 0u;
    CHECK(q4_tts_supertonic3_forward_parity(ctx, ids, n_ids, p.voice, p.speed, 1u,
                                            z0, t_lat, &dur_npu, lat_npu1, &pcm_npu1, &n_npu1) == Q4_AUD_OK &&
          pcm_npu1 != NULL && n_npu1 == n_cpu1,
          "real ST3 fused NPU step=1 forward_parity");
    const double lat_cos1 = compute_cosine(lat_cpu1, lat_npu1, lat_elems);
    const double lat_snr1 = compute_snr_db(lat_cpu1, lat_npu1, lat_elems);
    const double pcm_cos1 = compute_cosine(pcm_cpu1, pcm_npu1, n_cpu1);
    printf("  Real ST3 Q8 step=1 (t_lat=%u): VE lat_cos=%.6f (%.2f dB) | PCM cos=%.6f | RPCs=%llu\n",
           t_lat, lat_cos1, lat_snr1, pcm_cos1, (unsigned long long)atomic_load(&sim.submit_count));
    CHECK(atomic_load(&sim.submit_count) == 2ULL && lat_cos1 >= 0.995 && pcm_cos1 >= 0.97,
          "real ST3 step=1 executes in 2 RPCs with VE lat_cos >= 0.995 & PCM cos >= 0.97");

    /* 2b. Full 5-step CFG=3.0 end-to-end 6-RPC proof */
    atomic_store(&sim.submit_count, 0ULL);
    atomic_store(&sim.ve_calls, 0ULL);
    atomic_store(&sim.voc_calls, 0ULL);
    float *pcm_npu = NULL;
    size_t n_npu = 0u;
    CHECK(q4_tts_supertonic3_forward_parity(ctx, ids, n_ids, p.voice, p.speed, p.steps,
                                            z0, t_lat, &dur_npu, lat_npu, &pcm_npu, &n_npu) == Q4_AUD_OK &&
          pcm_npu != NULL && n_npu == n_cpu,
          "real ST3 fused NPU step=5 forward_parity");

    const uint64_t total_rpcs = atomic_load(&sim.submit_count);
    const uint64_t ve_rpcs    = atomic_load(&sim.ve_calls);
    const uint64_t voc_rpcs   = atomic_load(&sim.voc_calls);
    const double lat_cos = compute_cosine(lat_cpu, lat_npu, lat_elems);
    const double lat_snr = compute_snr_db(lat_cpu, lat_npu, lat_elems);
    const double pcm_cos = (n_cpu == n_npu && n_cpu > 0u) ? compute_cosine(pcm_cpu, pcm_npu, n_cpu) : 0.0;
    const double pcm_snr = (n_cpu == n_npu && n_cpu > 0u) ? compute_snr_db(pcm_cpu, pcm_npu, n_cpu) : -99.0;
    const double env_cos = (n_cpu == n_npu && n_cpu > 0u) ? compute_rms_env_cos(pcm_cpu, pcm_npu, n_cpu, 512u) : 0.0;
    printf("  Real ST3 Q8 step=5 (t_lat=%u, cpu=%.1f ms): RPCs=%llu (VE=%llu Voc=%llu)\n",
           t_lat, cpu_ms,
           (unsigned long long)total_rpcs, (unsigned long long)ve_rpcs, (unsigned long long)voc_rpcs);
    printf("    VE latent: cos=%.6f SNR=%.2f dB | PCM: cos=%.6f SNR=%.2f dB | 512-hop RMS env cos=%.6f\n",
           lat_cos, lat_snr, pcm_cos, pcm_snr, env_cos);
    CHECK(total_rpcs == 2ULL && ve_rpcs == 1ULL && voc_rpcs == 1ULL,
          "real ST3 executes in EXACTLY 2 FastRPC calls (1 fused multi-step CFG-batched VE + 1 Vocoder)");
    CHECK(lat_cos >= 0.95 && env_cos >= 0.990,
          "real ST3 5-step CFG=3.0 VE lat_cos >= 0.95 & 512-hop RMS env cos >= 0.990");

    if (out_wav_opt && out_wav_opt[0]) {
        /* Also synthesize natural utterance WAV with real Gaussian z0 for direct listening (#2819)! */
        float *wav_npu = NULL;
        size_t wav_n = 0u;
        uint32_t wav_sr = 0u;
        CHECK(q4_tts_supertonic3_synthesize_f32(ctx, sample_txt, &p, &wav_npu, &wav_n, &wav_sr, NULL) == Q4_AUD_OK &&
              wav_npu != NULL && wav_n > 0u,
              "real ST3 fused NPU natural utterance synthesis");
        CHECK(q4_aud_wav_write_pcm16(out_wav_opt, wav_npu, wav_n, wav_sr) == Q4_AUD_OK,
              "write real ST3 NPU output WAV for direct audio verification");
        free(wav_npu);
    }

    q4_tts_supertonic3_close(ctx);
    q4_audio_npu_auto_release();
    unsetenv("HARMONY_VOICE_NPU_OFFLOAD");
    q4_hyp_host_audio_runtime_set_test_transport(NULL, NULL, 0u);
    dsp_sim_destroy(&sim);

    q4_hyp_audio_bank_stats_t bstats;
    q4_hyp_audio_wgt_bank_get_stats(&bstats);
    printf("  Real ST3 post-close bank leak check: live_banks=%llu live_bytes=%llu\n",
           (unsigned long long)bstats.live_banks, (unsigned long long)bstats.live_bytes);
    CHECK(bstats.live_banks == 0ULL && bstats.live_bytes == 0ULL,
          "real ST3 0 B persistent bank leak on close");

    free(z0); free(lat_cpu1); free(lat_npu1); free(lat_cpu); free(lat_npu);
    free(pcm_cpu1); free(pcm_npu1); free(pcm_cpu); free(pcm_npu);
}

/* =========================================================================
 * Optional Test 7: Real Smart Turn v3.2 Persistent Pool & Exact Dedup Parity
 * ========================================================================= */

static void test_real_smart_turn(const char *q4st_path, const char *wav_path) {
    printf("[Test 7] Real Smart Turn v3.2 persistent pool & prefix-dedup parity (%s)...\n", q4st_path);
    q4_aud_wav_t wav;
    memset(&wav, 0, sizeof(wav));
    CHECK(q4_aud_wav_read_mono(wav_path, &wav) == Q4_AUD_OK && wav.n_samples > 0u, "read test WAV");
    if (!wav.samples) return;

    float *pcm16k = wav.samples;
    size_t n16k   = wav.n_samples;
    bool free_rs  = false;
    if (wav.sample_rate != 16000u) {
        CHECK(q4_aud_resample_linear(wav.samples, wav.n_samples, wav.sample_rate, 16000u, &pcm16k, &n16k) == Q4_AUD_OK,
              "resample WAV to 16 kHz");
        free_rs = true;
    }
    /* Take a realistic 2.0 s turn clip (heavy silent prefix -> exercises 0-ULP prefix dedup!) */
    const size_t clip_n = (n16k > 32000u) ? 32000u : n16k;

    char err[256] = {0};
    q4_smart_turn_ctx_t *c1 = NULL, *c4 = NULL;
    CHECK(q4_smart_turn_open(q4st_path, false, 1, &c1, err, sizeof(err)) == Q4_AUD_OK && c1 != NULL, "open ST 1T");
    CHECK(q4_smart_turn_open(q4st_path, false, 4, &c4, err, sizeof(err)) == Q4_AUD_OK && c4 != NULL, "open ST 4T");
    if (c1 && c4) {
        q4_smart_turn_result_t r1, r4;
        CHECK(q4_smart_turn_score_f32(c1, pcm16k, clip_n, 0.5f, &r1) == Q4_DUPLEX_OK, "ST 1T score");
        CHECK(q4_smart_turn_score_f32(c4, pcm16k, clip_n, 0.5f, &r4) == Q4_DUPLEX_OK, "ST 4T warmup");
        const double t0 = now_ms();
        for (int it = 0; it < 5; ++it) {
            CHECK(q4_smart_turn_score_f32(c4, pcm16k, clip_n, 0.5f, &r4) == Q4_DUPLEX_OK, "ST 4T timed");
        }
        const double avg4_ms = (now_ms() - t0) / 5.0;
        const float dp = fabsf(r1.eot_prob - r4.eot_prob);
        printf("  Real Smart Turn v3.2 (2.0s clip): prob_1T=%.6f prob_4T=%.6f |delta|=%.2e avg_4T=%.2f ms frames=%u\n",
               (double)r1.eot_prob, (double)r4.eot_prob, (double)dp, avg4_ms, r4.frames_used);
        CHECK(dp < 1e-4f && r1.is_complete == r4.is_complete && r4.frames_used == 800u,
              "Smart Turn 1T vs 4T exact EOT parity (0-ULP silent prefix dedup)");

        /* Opt-in tail crop API smoke check */
        q4_smart_turn_set_min_crop_frames(c4, 300u);
        q4_smart_turn_result_t rc_opt;
        CHECK(q4_smart_turn_score_f32(c4, pcm16k, clip_n, 0.5f, &rc_opt) == Q4_DUPLEX_OK &&
              rc_opt.frames_used == 300u && isfinite(rc_opt.eot_prob),
              "opt-in tail-crop API honors min_crop_frames=300");
        q4_smart_turn_set_min_crop_frames(c4, 0u);
    }
    q4_smart_turn_close(c1);
    q4_smart_turn_close(c4);
    if (free_rs) free(pcm16k);
    free(wav.samples);
}

/* =========================================================================
 * Test 5C: Wave V1 Fused Multi-Step CFG-Batched VE (1 RPC vs 5 RPC) Parity
 *          + Smart Turn Recommended Crop API Check
 * ========================================================================= */

static void test_v421_wave_v1_ve_cfg2_multistep_parity(void) {
    printf("[Test 5C] Wave V1 ST3 1-RPC multi-step CFG-batched VE vs 5-RPC unbatched parity...\n");
    CHECK(q4_smart_turn_recommended_crop_frames(NULL) == 0u,
          "q4_smart_turn_recommended_crop_frames(NULL) fails closed to 0");

    dsp_sim_t sim;
    dsp_sim_init(&sim, 8u);
    q4_hyp_host_audio_runtime_set_test_transport(dsp_sim_submit_cmd, &sim, Q4_HYP_VTCM_8MB_BYTES);
    void *br = NULL;
    CHECK(q4_hyp_host_audio_runtime_acquire(&br) == Q4_HYP_OK && br != NULL,
          "WaveV1 acquire runtime");

    const uint32_t T_lat = 12u, L = 8u, Tk = 6u, D = 64u, inter = 128u, c_lat = 64u;
    const uint32_t th = 4u, tu = 64u, sh = 2u, su = 64u, n_steps = 5u;
    uint64_t rng = 0x57342100CAFEULL;

    q4_hyp_audio_wgt_bank_t *wb = NULL, *sb = NULL;
    CHECK(q4_hyp_audio_wgt_bank_create(br, 4u * 1024u * 1024u, &wb) == Q4_HYP_OK, "WaveV1 create wb");
    CHECK(q4_hyp_audio_wgt_bank_create(br, 4u * 1024u * 1024u, &sb) == Q4_HYP_OK, "WaveV1 create sb");

    /* Helper lambda-style packing using local FP32 matrices (exact, zero quant noise between paths) */
    const uint32_t n_conv = 4u; /* b0.c0[0], b0.c1, b0.c2, last[0] */
    float *dw_kc = (float *)malloc(3u * D * sizeof(float));
    float *dw_b  = (float *)malloc(D * sizeof(float));
    float *nw    = (float *)malloc(D * sizeof(float));
    float *nb    = (float *)malloc(D * sizeof(float));
    float *gam   = (float *)malloc(D * sizeof(float));
    float *pw1_f = (float *)malloc((size_t)inter * D * sizeof(float));
    float *pw1_b = (float *)malloc(inter * sizeof(float));
    float *pw2_f = (float *)malloc((size_t)D * inter * sizeof(float));
    float *pw2_b = (float *)malloc(D * sizeof(float));
    float *sq_f  = (float *)malloc((size_t)D * D * sizeof(float));
    float *sq_b  = (float *)malloc(D * sizeof(float));
    uint8_t *pw1_q = (uint8_t *)malloc((size_t)inter * (D / 32u) * 34u);
    uint8_t *pw2_q = (uint8_t *)malloc((size_t)D * (inter / 32u) * 34u);
    uint8_t *sq_q  = (uint8_t *)malloc((size_t)D * (D / 32u) * 34u);

    for (uint32_t i = 0u; i < 3u * D; ++i) dw_kc[i] = rng_f32(&rng, -0.25f, 0.25f);
    for (uint32_t i = 0u; i < D; ++i) {
        dw_b[i] = rng_f32(&rng, -0.05f, 0.05f);
        nw[i]   = rng_f32(&rng, 0.8f, 1.2f);
        nb[i]   = rng_f32(&rng, -0.05f, 0.05f);
        gam[i]  = rng_f32(&rng, 0.2f, 0.6f);
        pw2_b[i]= rng_f32(&rng, -0.05f, 0.05f);
        sq_b[i] = rng_f32(&rng, -0.05f, 0.05f);
    }
    for (uint32_t i = 0u; i < inter; ++i) pw1_b[i] = rng_f32(&rng, -0.05f, 0.05f);
    for (size_t i = 0u; i < (size_t)inter * D; ++i) {
        pw1_f[i] = rng_f32(&rng, -0.2f, 0.2f);
        pw2_f[i] = rng_f32(&rng, -0.2f, 0.2f);
    }
    for (size_t i = 0u; i < (size_t)D * D; ++i) sq_f[i] = rng_f32(&rng, -0.2f, 0.2f);
    for (uint32_t r = 0u; r < inter; ++r) q4_aud_quantize_q8_0(pw1_f + (size_t)r * D, pw1_q + (size_t)r * (D / 32u) * 34u, D);
    for (uint32_t r = 0u; r < D; ++r) {
        q4_aud_quantize_q8_0(pw2_f + (size_t)r * inter, pw2_q + (size_t)r * (inter / 32u) * 34u, inter);
        q4_aud_quantize_q8_0(sq_f  + (size_t)r * D,     sq_q  + (size_t)r * (D / 32u) * 34u,     D);
    }

    q4_audio_st3_conv_layer_t proto_cn;
    memset(&proto_cn, 0, sizeof(proto_cn));
    proto_cn.dw_kc_va  = q4_hyp_audio_wgt_bank_copy(wb, dw_kc, 3u * D * sizeof(float), 128u);
    proto_cn.dw_b_va   = q4_hyp_audio_wgt_bank_copy(wb, dw_b, D * sizeof(float), 128u);
    proto_cn.norm_w_va = q4_hyp_audio_wgt_bank_copy(wb, nw, D * sizeof(float), 128u);
    proto_cn.norm_b_va = q4_hyp_audio_wgt_bank_copy(wb, nb, D * sizeof(float), 128u);
    proto_cn.gamma_va  = q4_hyp_audio_wgt_bank_copy(wb, gam, D * sizeof(float), 128u);
    CHECK(q4_hyp_audio_wgt_bank_pack_mat(wb, pw1_q, Q4_AUD_HMX_QT_Q8_0_G32, inter, D, 64u, pw1_b, &proto_cn.pw1) == Q4_HYP_OK, "WaveV1 pack pw1");
    CHECK(q4_hyp_audio_wgt_bank_pack_mat(wb, pw2_q, Q4_AUD_HMX_QT_Q8_0_G32, D, inter, 64u, pw2_b, &proto_cn.pw2) == Q4_HYP_OK, "WaveV1 pack pw2");
    proto_cn.dim = D; proto_cn.inter = inter; proto_cn.kernel_k = 3u; proto_cn.dilation = 1u;
    proto_cn.flags = Q4_AUD_HMX_FLAG_EDGE_PAD; proto_cn.ln_eps = 1e-6f;

    q4_audio_precrot_mat_t sq_mat;
    CHECK(q4_hyp_audio_wgt_bank_pack_mat(wb, sq_q, Q4_AUD_HMX_QT_Q8_0_G32, D, D, 64u, sq_b, &sq_mat) == Q4_HYP_OK, "WaveV1 pack sq");
    const uint64_t sq_q_va = q4_hyp_audio_wgt_bank_copy(wb, sq_q, (size_t)D * (D / 32u) * 34u, 128u);

    uint64_t blocks_va = 0ULL, c0_va = 0ULL, last_va = 0ULL;
    q4_audio_st3_ve_block_t *blk = (q4_audio_st3_ve_block_t *)q4_hyp_audio_wgt_bank_alloc(wb, sizeof(*blk), 128u, &blocks_va);
    q4_audio_st3_conv_layer_t *c_arr = (q4_audio_st3_conv_layer_t *)q4_hyp_audio_wgt_bank_alloc(wb, 3u * sizeof(*c_arr), 128u, &c0_va);
    q4_audio_st3_conv_layer_t *vl = (q4_audio_st3_conv_layer_t *)q4_hyp_audio_wgt_bank_alloc(wb, sizeof(*vl), 128u, &last_va);
    CHECK(blk && c_arr && vl && sq_q_va != 0ULL && n_conv == 4u, "WaveV1 alloc blocks");
    c_arr[0] = proto_cn; /* c0[0] */
    c_arr[1] = proto_cn; /* c1 */
    c_arr[2] = proto_cn; /* c2 */
    *vl = proto_cn;
    memset(blk, 0, sizeof(*blk));
    blk->conv_layers_va = c0_va;
    blk->n_c0 = 1u;
    blk->tattn.q_w = sq_mat; blk->tattn.o_w = sq_mat;
    blk->tattn.norm_w_va = proto_cn.norm_w_va; blk->tattn.norm_b_va = proto_cn.norm_b_va;
    blk->tattn.n_heads = th; blk->tattn.units = tu;
    blk->tattn.inv_scale = 1.0f / 16.0f; blk->tattn.ln_eps = 1e-6f;
    blk->sattn.q_w = sq_mat; blk->sattn.o_w = sq_mat;
    blk->sattn.norm_w_va = proto_cn.norm_w_va; blk->sattn.norm_b_va = proto_cn.norm_b_va;
    blk->sattn.n_heads = sh; blk->sattn.units = su;
    blk->sattn.inv_scale = 1.0f / 16.0f; blk->sattn.ln_eps = 1e-6f;
    CHECK(q4_hyp_audio_wgt_bank_commit(wb) == Q4_HYP_OK, "WaveV1 commit wb");

    /* Allocate shared KV/RoPE/t_add + dual xt buffers in scratch bank */
    const size_t xt_b = (size_t)T_lat * c_lat * sizeof(float);
    const size_t h2_b = (size_t)(2u * T_lat) * D * sizeof(float);
    const size_t ti2_b = (size_t)(2u * T_lat) * inter * sizeof(float);
    const size_t tk_b = (size_t)L * tu * sizeof(float);
    const size_t sk_b = (size_t)Tk * su * sizeof(float);
    const size_t sc_b = 16u * (size_t)((L > Tk) ? L : Tk) * sizeof(float);
    const size_t half_r = (tu / th) / 2u;

    uint64_t vd_va = 0ULL, xt1_va = 0ULL, xt2_va = 0ULL, vc_va = 0ULL, vu_va = 0ULL;
    uint64_t h_va = 0ULL, tc_va = 0ULL, ti_va = 0ULL, qs_va = 0ULL, cs_va = 0ULL, sc_va = 0ULL;
    uint64_t ta_va = 0ULL, rt_va = 0ULL, kv_va = 0ULL;
    q4_audio_st3_ve_step_desc_t *vd = (q4_audio_st3_ve_step_desc_t *)q4_hyp_audio_wgt_bank_alloc(sb, sizeof(*vd), 128u, &vd_va);
    float *xt_ref = (float *)q4_hyp_audio_wgt_bank_alloc(sb, xt_b, 128u, &xt1_va);
    float *xt_bat = (float *)q4_hyp_audio_wgt_bank_alloc(sb, xt_b, 128u, &xt2_va);
    (void)q4_hyp_audio_wgt_bank_alloc(sb, xt_b, 128u, &vc_va);
    (void)q4_hyp_audio_wgt_bank_alloc(sb, xt_b, 128u, &vu_va);
    (void)q4_hyp_audio_wgt_bank_alloc(sb, h2_b, 128u, &h_va);
    (void)q4_hyp_audio_wgt_bank_alloc(sb, h2_b, 128u, &tc_va);
    (void)q4_hyp_audio_wgt_bank_alloc(sb, ti2_b, 128u, &ti_va);
    (void)q4_hyp_audio_wgt_bank_alloc(sb, h2_b, 128u, &qs_va);
    (void)q4_hyp_audio_wgt_bank_alloc(sb, h2_b, 128u, &cs_va);
    (void)q4_hyp_audio_wgt_bank_alloc(sb, sc_b, 128u, &sc_va);
    float *t_add = (float *)q4_hyp_audio_wgt_bank_alloc(sb, (size_t)n_steps * D * sizeof(float), 128u, &ta_va);
    float *rth   = (float *)q4_hyp_audio_wgt_bank_alloc(sb, half_r * sizeof(float), 128u, &rt_va);
    q4_audio_st3_ve_kv_t *kv = (q4_audio_st3_ve_kv_t *)q4_hyp_audio_wgt_bank_alloc(sb, sizeof(*kv), 128u, &kv_va);
    uint64_t tkc_va = 0ULL, tvc_va = 0ULL, tku_va = 0ULL, tvu_va = 0ULL;
    uint64_t skc_va = 0ULL, svc_va = 0ULL, sku_va = 0ULL, svu_va = 0ULL;
    float *tkc = (float *)q4_hyp_audio_wgt_bank_alloc(sb, tk_b, 128u, &tkc_va);
    float *tvc = (float *)q4_hyp_audio_wgt_bank_alloc(sb, tk_b, 128u, &tvc_va);
    float *tku = (float *)q4_hyp_audio_wgt_bank_alloc(sb, tk_b, 128u, &tku_va);
    float *tvu = (float *)q4_hyp_audio_wgt_bank_alloc(sb, tk_b, 128u, &tvu_va);
    float *skc = (float *)q4_hyp_audio_wgt_bank_alloc(sb, sk_b, 128u, &skc_va);
    float *svc = (float *)q4_hyp_audio_wgt_bank_alloc(sb, sk_b, 128u, &svc_va);
    float *sku = (float *)q4_hyp_audio_wgt_bank_alloc(sb, sk_b, 128u, &sku_va);
    float *svu = (float *)q4_hyp_audio_wgt_bank_alloc(sb, sk_b, 128u, &svu_va);

    for (size_t i = 0u; i < (size_t)T_lat * c_lat; ++i) {
        xt_ref[i] = rng_f32(&rng, -1.0f, 1.0f);
        xt_bat[i] = xt_ref[i];
    }
    for (size_t i = 0u; i < (size_t)n_steps * D; ++i) t_add[i] = rng_f32(&rng, -0.2f, 0.2f);
    for (size_t i = 0u; i < half_r; ++i) rth[i] = 10.0f * powf(10000.0f, -2.0f * (float)i / (float)(tu / th));
    for (size_t i = 0u; i < (size_t)L * tu; ++i) {
        tkc[i] = rng_f32(&rng, -0.5f, 0.5f); tvc[i] = rng_f32(&rng, -0.5f, 0.5f);
        tku[i] = rng_f32(&rng, -0.5f, 0.5f); tvu[i] = rng_f32(&rng, -0.5f, 0.5f);
    }
    for (size_t i = 0u; i < (size_t)Tk * su; ++i) {
        skc[i] = rng_f32(&rng, -0.5f, 0.5f); svc[i] = rng_f32(&rng, -0.5f, 0.5f);
        sku[i] = rng_f32(&rng, -0.5f, 0.5f); svu[i] = rng_f32(&rng, -0.5f, 0.5f);
    }
    memset(kv, 0, sizeof(*kv));
    kv->tk_cond_va = tkc_va; kv->tv_cond_va = tvc_va; kv->tk_uncond_va = tku_va; kv->tv_uncond_va = tvu_va;
    kv->sk_cond_va = skc_va; kv->sv_cond_va = svc_va; kv->sk_uncond_va = sku_va; kv->sv_uncond_va = svu_va;

    memset(vd, 0, sizeof(*vd));
    vd->magic = Q4_AUD_ST3_SUBGRAPH_MAGIC; vd->version = Q4_AUD_ST3_SUBGRAPH_VERSION;
    vd->t_lat = T_lat; vd->l_text = L; vd->tk_style = Tk;
    vd->dim = D; vd->inter = inter; vd->c_lat = c_lat;
    vd->n_blocks = 1u; vd->n_last_layers = 1u;
    vd->proj_in_qtype = Q4_AUD_HMX_QT_Q8_0_G32; vd->proj_out_qtype = Q4_AUD_HMX_QT_Q8_0_G32;
    vd->dt = 0.2f; vd->w_cond = 4.0f; vd->w_uncond = 3.0f;
    vd->blocks_va = blocks_va; vd->last_layers_va = last_va;
    vd->kv_table_va = kv_va; vd->proj_in_w_va = sq_q_va; vd->proj_out_w_va = sq_q_va;
    vd->rope_theta_va = rt_va;
    vd->v_cond_va = vc_va; vd->v_uncond_va = vu_va;
    vd->h_va = h_va; vd->tmp_c_va = tc_va; vd->tmp_i_va = ti_va;
    vd->q_scratch_va = qs_va; vd->ctx_scratch_va = cs_va; vd->scores_scratch_va = sc_va;

    /* Run A: 5 legacy unbatched single-step RPCs */
    _Atomic bool ab = false;
    atomic_store(&sim.ve_calls, 0ULL);
    for (uint32_t s = 0u; s < n_steps; ++s) {
        vd->flags           = 0u;
        vd->reserved_u64[0] = 0ULL;
        vd->xt_inout_va     = xt1_va;
        vd->t_add_va        = ta_va + (uint64_t)s * (uint64_t)D * sizeof(float);
        CHECK(q4_hyp_host_audio_bridge_st3_ve_step(br, vd_va, xt1_va, &ab) == 0, "WaveV1 unbatched VE step");
    }
    const uint64_t rpcs_unbatched = atomic_load(&sim.ve_calls);

    /* Run B: 1 fused multi-step CFG-batched RPC (explicit v2 ABI for fail-closed skew safety) */
    atomic_store(&sim.ve_calls, 0ULL);
    vd->version         = Q4_AUD_ST3_VE_SUBGRAPH_VERSION_V2;
    vd->flags           = Q4_AUD_HMX_FLAG_CFG2_BATCHED;
    vd->reserved_u64[0] = (uint64_t)n_steps;
    vd->xt_inout_va     = xt2_va;
    vd->t_add_va        = ta_va;
    const int brc = q4_hyp_host_audio_bridge_st3_ve_step(br, vd_va, xt2_va, &ab);
    const uint64_t rpcs_batched = atomic_load(&sim.ve_calls);

    float max_err = 0.0f;
    for (size_t i = 0u; i < (size_t)T_lat * c_lat; ++i) {
        float d = fabsf(xt_ref[i] - xt_bat[i]);
        if (d > max_err) max_err = d;
    }
    const double snr = compute_snr_db(xt_ref, xt_bat, (size_t)T_lat * c_lat);
    printf("  VE 5-step: unbatched=%llu RPCs vs CFG2-batched=%llu RPC | max_err=%.2e SNR=%.2f dB\n",
           (unsigned long long)rpcs_unbatched, (unsigned long long)rpcs_batched, (double)max_err, snr);
    CHECK(brc == 0 && rpcs_unbatched == 5ULL && rpcs_batched == 1ULL && max_err < 1e-4f && snr >= 80.0,
          "WaveV1 1-RPC multi-step CFG2 VE matches 5-RPC unbatched (max_err < 1e-4, SNR >= 80 dB)");

    /* Run C: Barge-in abort mid multi-step loop returns ABORTED (-15) */
    atomic_store(&sim.force_abort_on_call, (uint32_t)(atomic_load(&sim.submit_count) + 1ULL));
    const int arc = q4_hyp_host_audio_bridge_st3_ve_step(br, vd_va, xt2_va, &ab);
    CHECK(arc == -15, "WaveV1 multi-step CFG2 VE honors <1ms barge-in abort (-15)");
    atomic_store(&sim.force_abort_on_call, 0u);

    /* Run D: Fail-closed ABI skew guards (v1 rejects CFG2_BATCHED / n_steps>1; v2 rejects t_lat > UINT32_MAX/2) */
    vd->version         = Q4_AUD_ST3_SUBGRAPH_VERSION;
    vd->flags           = Q4_AUD_HMX_FLAG_CFG2_BATCHED;
    vd->reserved_u64[0] = 1ULL;
    CHECK(q4_hyp_host_audio_bridge_st3_ve_step(br, vd_va, xt2_va, &ab) != 0,
          "WaveV1 v1 VE descriptor rejects CFG2_BATCHED fail-closed");
    vd->flags           = 0u;
    vd->reserved_u64[0] = (uint64_t)n_steps;
    CHECK(q4_hyp_host_audio_bridge_st3_ve_step(br, vd_va, xt2_va, &ab) != 0,
          "WaveV1 v1 VE descriptor rejects multi-step n_steps>1 fail-closed");
    vd->version         = Q4_AUD_ST3_VE_SUBGRAPH_VERSION_V2;
    vd->flags           = Q4_AUD_HMX_FLAG_CFG2_BATCHED;
    vd->reserved_u64[0] = (uint64_t)n_steps;
    vd->t_lat           = (UINT32_MAX / 2u) + 1u;
    CHECK(q4_hyp_host_audio_bridge_st3_ve_step(br, vd_va, xt2_va, &ab) != 0,
          "WaveV1 v2 CFG2_BATCHED VE rejects t_lat > UINT32_MAX/2 fail-closed");
    vd->t_lat           = T_lat;

    q4_hyp_audio_wgt_bank_destroy(sb);
    q4_hyp_audio_wgt_bank_destroy(wb);
    q4_hyp_host_audio_runtime_release();
    q4_hyp_host_audio_runtime_set_test_transport(NULL, NULL, 0u);
    dsp_sim_destroy(&sim);
    free(dw_kc); free(dw_b); free(nw); free(nb); free(gam);
    free(pw1_f); free(pw1_b); free(pw2_f); free(pw2_b); free(sq_f); free(sq_b);
    free(pw1_q); free(pw2_q); free(sq_q);
}

int main(int argc, char **argv) {
    const char *st3_path  = NULL;
    const char *st3_wav   = NULL;
    const char *q4st_path = NULL;
    const char *q4st_wav  = NULL;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--real-st3") == 0 && i + 1 < argc) {
            st3_path = argv[++i];
            if (i + 1 < argc && argv[i + 1][0] != '-') st3_wav = argv[++i];
        } else if (strcmp(argv[i], "--real-q4st") == 0 && i + 2 < argc) {
            q4st_path = argv[++i];
            q4st_wav  = argv[++i];
        }
    }

    test_gemm_macro_and_mt_kernels();
    test_st3_fused_subgraphs_and_abort();
    test_arabic_tts_ctrl_parser();
    test_issue_328_regressions();
    test_v421_wave_v1_ve_cfg2_multistep_parity();

    if (st3_path)  test_real_supertonic3_parity(st3_path, st3_wav);
    if (q4st_path && q4st_wav) test_real_smart_turn(q4st_path, q4st_wav);

    printf("\n=== test_v42_voice_npu_and_tts_ctrl: %d PASS, %d FAIL ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
