/* SPDX-License-Identifier: Apache-2.0 */
/*
 * test_v41_dflash_w2_l2f_sim.c — Dedicated Hexagon v81 simulator parity &
 * isolated PMU A/B benchmark suite for Harmony v4.1 DSP/Spec Tail Optimizations:
 *   1. Elimination of final 6 NG-HW-08 l2fetch instructions across
 *      dsp/asm/hmx_gemm_v81.S (fitq t4/t2/t2p5/t3 unpack_crot),
 *      dsp/asm/hvx_dequant_iq.S (stream_read), and
 *      dsp/asm/hvx_elem_v81.S (layernorm_f32_4row) — 0-ULP bit-exact parity.
 *   2. Gate A.4 DFlash2 ET_N/2=64 column-interleaved W_gate|W_up + direct
 *      FWHT-64 + Q8_G64 (N=6144, K=2048, fwht=64, M=8..16, W4_G64 + Q8_G64,
 *      zero mg/mu DDR touches verified via canary, 100% backward-compatible).
 *   3. Adaptive Greedy Verify W2 Stage-2 (top_m: 1024 -> 256) in dsp/q4_engine.c:
 *      peaked fast-path acceptance, exact-tie / close-runner-up / rank-300+ winner
 *      lossless fallback to 1024 (strictly 0 token divergence), T>0 bypass, and
 *      pos0_only grammar-mask compaction safety.
 *
 * Modes (argv[1]):
 *   (none | "all")    Full parity + canary + edge-case verification suite.
 *   "iso_t4" | "iso_t2" | "iso_t2p5" | "iso_t3" | "iso_stream" | "iso_ln4"
 *                     Isolated 4x steady-state timing/PMU microbenchmarks for
 *                     exact BEFORE vs AFTER `hexagon-sim --mv81 --timing` A/B.
 *   "iso_df_std_m8"  | "iso_df_il64_m8" | "iso_df_std_m16" | "iso_df_il64_m16"
 *                     Isolated full-scale N=6144, K=2048, fwht=64 W4_G64 DFlash2
 *                     layer BEFORE (non-interleaved) vs AFTER (ET_N/2=64) A/B.
 *   "iso_w2_1024" | "iso_w2_256"
 *                     Isolated K=8 V=2048 W6_G64+W2 greedy verify Stage-2 A/B
 *                     (top_m=1024 baseline vs adaptive top_m=256 fast path).
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#ifdef __hexagon__
#include <hexagon_sim_timer.h>
#endif

#include "q4_dsp_internal.h"
#include "q4_fitq_v81.h"
#include "q4_act_l1d.h"
#include "q4_lmhead_w2.h"
#ifdef __hexagon__
#include "../../hw_quant/v4/fitq_ref.h"
#endif

#ifndef Q4_DF_FLAG_GATE_UP_INTERLEAVED_64
#define Q4_DF_FLAG_GATE_UP_INTERLEAVED_64   (1u << 8)
#endif
#ifndef Q4_TFLAG_GATE_UP_INTERLEAVED_64
#define Q4_TFLAG_GATE_UP_INTERLEAVED_64     (1u << 12)
#endif
#ifndef Q4_DF2_ARG7_SHRINK_B
#define Q4_DF2_ARG7_SHRINK_B                (1ULL << 3)
#endif

#ifdef __hexagon__
extern void *memalign(size_t alignment, size_t size);
static inline unsigned long long read_sim_pcycles(void) {
    return hexagon_sim_read_pcycles();
}
#else
static inline unsigned long long read_sim_pcycles(void) {
    return 0ULL;
}
#endif

static void *xmemalign(size_t align, size_t sz) {
    if (sz == 0u) {
        fprintf(stderr, "[FAIL] zero-size xmemalign\n");
        exit(3);
    }
    const size_t asz = (sz + align - 1u) & ~(align - 1u);
    void *p = NULL;
#ifdef __hexagon__
    p = memalign(align, asz);
#else
    if (posix_memalign(&p, align, asz) != 0) p = NULL;
#endif
    if (!p) {
        fprintf(stderr, "[FAIL] OOM xmemalign(%lu, %lu)\n",
                (unsigned long)align, (unsigned long)sz);
        exit(2);
    }
    return p;
}

static uint32_t g_rng = 0x41D2F201u;
static uint32_t xs32(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}
static float rand_f(float amp) {
    return (((float)(xs32() & 0xFFFFu) / 32768.0f) - 1.0f) * amp;
}

/* ---- Standalone Hexagon-sim runtime stubs (host uses libq4_host_ref pthread shim!) ---- */
static uint32_t g_udma_calls = 0u;
static uint32_t g_udma_align_errs = 0u;

#ifdef __hexagon__
struct q4_dsp_session {
    q4_vtcm_arena_t vtcm;
    q4_dma_ctx_t    dma;
    uint32_t        n_workers;
    int             hmx_avail;
    uint32_t        flags;
};

const uint16_t q4_fnt_bmask_64[64] __attribute__((aligned(128))) = {
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u
};

void q4_hmx_fill_bias_scale(uint32_t *dst_256b, uint16_t scale_fp16, uint16_t bias_fp16) {
    uint32_t packed = ((uint32_t)bias_fp16 << 16) | (uint32_t)scale_fp16;
    for (uint32_t c = 0u; c < 32u; c++) dst_256b[c] = packed;
    for (uint32_t c = 32u; c < 64u; c++) dst_256b[c] = 0u;
}
void q4_hmx_fill_bias_per_ch(uint32_t *dst_256b, const uint16_t *scale_32, const uint16_t *bias_32) {
    for (uint32_t c = 0u; c < 32u; c++) {
        uint16_t s = scale_32 ? scale_32[c] : 0x3C00u;
        uint16_t b = bias_32  ? bias_32[c]  : 0x0000u;
        dst_256b[c] = ((uint32_t)b << 16) | (uint32_t)s;
    }
    for (uint32_t c = 32u; c < 64u; c++) dst_256b[c] = 0u;
}
void q4_dcache_invalidate(const void *p, size_t n) { (void)p; (void)n; }
void q4_dcache_clean(const void *p, size_t n)      { (void)p; (void)n; }
void q4_dcache_flush_inv(const void *p, size_t n)  { (void)p; (void)n; }
void q4_dma_l2fetch_1d(const void *p, uint32_t n)  { (void)p; (void)n; }
void q4_dma_l2fetch_2d(const void *p, uint32_t w, uint32_t h, uint32_t s) {
    (void)p; (void)w; (void)h; (void)s;
}
int q4_dma_copy_async_1d(q4_dma_ctx_t *d, uint32_t s, void *dst, const void *src, uint32_t n, int sb) {
    (void)d; (void)s; (void)sb;
    if (((uintptr_t)dst & 127u) != 0u) g_udma_align_errs++;
    g_udma_calls++;
    memcpy(dst, src, n);
    return Q4_OK;
}
int q4_dma_link_1d(q4_dma_ctx_t *d, uint32_t p, uint32_t n, void *dst, const void *src, uint32_t bytes, int sb) {
    (void)p;
    return q4_dma_copy_async_1d(d, n, dst, src, bytes, sb);
}
int q4_dma_copy_async_1d_va64(q4_dma_ctx_t *d, uint32_t s, void *dst, uint64_t src, uint32_t n, int sb) {
    return q4_dma_copy_async_1d(d, s, dst, (const void *)(uintptr_t)src, n, sb);
}
int q4_dma_link_1d_va64(q4_dma_ctx_t *d, uint32_t p, uint32_t s, void *dst, uint64_t src, uint32_t n, int sb) {
    (void)p;
    return q4_dma_copy_async_1d(d, s, dst, (const void *)(uintptr_t)src, n, sb);
}
int q4_dma_store_async_1d_va64(q4_dma_ctx_t *d, uint32_t s, uint64_t dst, const void *src, uint32_t n, int sb) {
    (void)d; (void)s; (void)sb;
    g_udma_calls++;
    memcpy((void *)(uintptr_t)dst, src, n);
    return Q4_OK;
}
int q4_dma_copy_async_2d_va64(q4_dma_ctx_t *d, uint32_t s, void *dst, uint64_t src,
                              uint32_t w, uint32_t h, uint32_t ss, uint32_t ds, int sb) {
    (void)d; (void)s; (void)sb;
    const uint8_t *sp = (const uint8_t *)(uintptr_t)src;
    uint8_t *dp = (uint8_t *)dst;
    g_udma_calls++;
    for (uint32_t r = 0u; r < h; ++r) memcpy(dp + (size_t)r * ds, sp + (size_t)r * ss, w);
    return Q4_OK;
}
uint32_t q4_dma_wait_slot(q4_dma_ctx_t *d, uint32_t slot) { (void)d; (void)slot; return 0u; }
uint32_t q4_dma_wait_all(q4_dma_ctx_t *d) { (void)d; return 0u; }
void q4_pool_dispatch(q4_dsp_session_t *sess, q4_work_fn_t fn, void *arg) {
    uint32_t nw = sess ? sess->n_workers : 1u;
    if (nw == 0u) nw = 1u;
    for (uint32_t w = 0u; w < nw; ++w) fn(arg, w, nw);
}
uint32_t q4_session_n_workers(const q4_dsp_session_t *s) { return s ? s->n_workers : 1u; }
uint32_t q4_session_flags(const q4_dsp_session_t *s)     { return s ? s->flags : 0u; }
uint64_t q4_session_watchdog_limit(const q4_dsp_session_t *s) { (void)s; return 0ULL; }
q4_vtcm_arena_t *q4_session_vtcm(q4_dsp_session_t *s) { return s ? &s->vtcm : NULL; }
q4_dma_ctx_t    *q4_session_dma(q4_dsp_session_t *s)  { return s ? &s->dma  : NULL; }
int  q4_session_lock_hmx(q4_dsp_session_t *s) { return (s && s->hmx_avail) ? Q4_OK : Q4_ERR_HMX_LOCK; }
void q4_session_unlock_hmx(q4_dsp_session_t *s) { (void)s; }
int  q4_session_hmx_available(const q4_dsp_session_t *s) { return (s && s->hmx_avail) ? 1 : 0; }
int  q4_session_hmx_submit(q4_dsp_session_t *s, q4_hmx_job_fn_t fn, void *arg) {
    (void)s; (void)fn; (void)arg;
    return Q4_ERR_HMX_LOCK;
}
int  q4_session_hmx_wait(q4_dsp_session_t *s) { (void)s; return Q4_OK; }
int  q4_session_abort_requested(const q4_dsp_session_t *s) { (void)s; return 0; }
void q4_session_set_diag_stage(q4_dsp_session_t *s, uint32_t st) { (void)s; (void)st; }

static void init_sim_vtcm(q4_dsp_session_t *sess, uint8_t **raw_out) {
    const size_t pin_b  = 8u * 8192u;
    const size_t slot_b = 2240u * 1024u;
    const size_t tot_b  = pin_b + 2u * slot_b;
    uint8_t *raw = (uint8_t *)xmemalign(4096u, tot_b);
    memset(raw, 0, tot_b);
    sess->vtcm.base                 = raw;
    sess->vtcm.usable_size          = (uint32_t)tot_b;
    sess->vtcm.pinned_scratch       = raw;
    sess->vtcm.pinned_stride        = 8192u;
    sess->vtcm.moe.expert_buf[0]    = raw + pin_b;
    sess->vtcm.moe.expert_buf[1]    = raw + pin_b + slot_b;
    sess->vtcm.moe.expert_buf_bytes = (uint32_t)slot_b;
    *raw_out = raw;
}
#endif /* __hexagon__ */

static double vec_cosine(const float *a, const float *b, size_t n, float *max_abs_out, int *nan_out) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    float ma = 0.0f;
    int nn = 0;
    for (size_t i = 0u; i < n; ++i) {
        if (!isfinite(a[i]) || !isfinite(b[i])) { nn++; continue; }
        float d = fabsf(a[i] - b[i]);
        if (d > ma) ma = d;
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (max_abs_out) *max_abs_out = ma;
    if (nan_out) *nan_out = nn;
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

static uint32_t fnv1a_bytes(const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    uint32_t h = 2166136261u;
    for (size_t i = 0u; i < n; ++i) h = (h ^ b[i]) * 16777619u;
    return h;
}

#ifdef __hexagon__
/* =========================================================================
 * PART 1: Final 6 NG-HW-08 l2fetch Removal — Parity & Isolated A/B
 * ========================================================================= */

static int run_iso_fitq_unpack(const char *tag, int cid) {
    /* N_KT=32 x 4 reps (128 kt iters; avoids 65536B power-of-2 L1/L2 set-thrash in --timing). */
    const uint32_t N_KT = 32u;
    const uint32_t REPS = 4u;
    const uint32_t nw = fitq_tile_words(cid);
    const size_t tbytes = (size_t)N_KT * nw * 128u;
    const size_t wbytes = (size_t)N_KT * 16u * 512u; /* 262,144 B */
    uint32_t *tiles = (uint32_t *)xmemalign(128u, tbytes);
    uint8_t  *wgt   = (uint8_t  *)xmemalign(128u, wbytes);
    int32_t  *sw    = (int32_t  *)xmemalign(128u, 512u * sizeof(int32_t));
    uint32_t *l2    = (uint32_t *)xmemalign(128u, 512u * sizeof(uint32_t));

    g_rng = 0x5100u + (uint32_t)cid * 37u;
    for (size_t i = 0u; i < tbytes / 4u; ++i) tiles[i] = xs32();
    memset(wgt, 0, wbytes);

    unsigned long long c0 = hexagon_sim_read_pcycles();
    for (uint32_t r = 0u; r < REPS; ++r) {
        if (cid == FITQ_CODE_T4)        q4_hvx_fitq_t4_unpack_crot_sym_v81(tiles, wgt, N_KT, sw, l2);
        else if (cid == FITQ_CODE_T2)   q4_hvx_fitq_t2_unpack_crot_s8_v81(tiles, wgt, N_KT, sw, l2);
        else if (cid == FITQ_CODE_T2P5) q4_hvx_fitq_t2p5_unpack_crot_s8_v81(tiles, wgt, N_KT, sw, l2);
        else                            q4_hvx_fitq_t3_unpack_crot_s8_v81(tiles, wgt, N_KT, sw, l2);
    }
    unsigned long long tot = hexagon_sim_read_pcycles() - c0;
    uint32_t cs = fnv1a_bytes(wgt, wbytes) ^ fnv1a_bytes(sw, 512u * 4u) ^ fnv1a_bytes(l2, 512u * 4u);
    printf("ISO %-12s (4x 512x512): total=%llu avg=%llu csum=0x%08lx\n",
           tag, tot, tot / REPS, (unsigned long)cs);

    free(tiles); free(wgt); free(sw); free(l2);
    return 0;
}

static int run_iso_stream_read(void) {
    const uint32_t NB = 65536u;
    const uint32_t REPS = 7u; /* odd count so XOR checksum stays non-zero */
    uint8_t *buf = (uint8_t *)xmemalign(128u, NB);
    g_rng = 0x77119933u;
    for (uint32_t i = 0u; i < NB; ++i) buf[i] = (uint8_t)(xs32() >> 24);

    uint32_t acc = 0u;
    unsigned long long c0 = hexagon_sim_read_pcycles();
    for (uint32_t r = 0u; r < REPS; ++r) {
        acc ^= q4_hvx_stream_read_v81(buf, NB);
    }
    unsigned long long tot = hexagon_sim_read_pcycles() - c0;
    printf("ISO %-12s (7x 64KiB): total=%llu avg=%llu csum=0x%08lx\n",
           "stream_read", tot, tot / REPS, (unsigned long)acc);
    free(buf);
    return 0;
}

static int run_iso_layernorm4(void) {
    const uint32_t D = 1152u;
    const uint32_t REPS = 16u;
    float *x = (float *)xmemalign(128u, 4u * D * sizeof(float));
    float *y = (float *)xmemalign(128u, 4u * D * sizeof(float));
    float *w = (float *)xmemalign(128u, D * sizeof(float));
    float *b = (float *)xmemalign(128u, D * sizeof(float));
    g_rng = 0x88442211u;
    for (uint32_t i = 0u; i < 4u * D; ++i) x[i] = rand_f(2.0f);
    for (uint32_t i = 0u; i < D; ++i) { w[i] = 0.5f + rand_f(0.4f); b[i] = rand_f(0.2f); }

    unsigned long long c0 = hexagon_sim_read_pcycles();
    for (uint32_t r = 0u; r < REPS; ++r) {
        q4_hvx_layernorm_f32_4row_v81(y, x, w, b, D, 1e-6f);
    }
    unsigned long long tot = hexagon_sim_read_pcycles() - c0;
    uint32_t cs = fnv1a_bytes(y, 4u * D * sizeof(float));
    printf("ISO %-12s (16x 4x1152): total=%llu avg=%llu csum=0x%08lx\n",
           "layernorm4", tot, tot / REPS, (unsigned long)cs);
    free(x); free(y); free(w); free(b);
    return 0;
}

static int test_part1_zero_l2fetch_parity(void) {
    int fails = 0;
    printf("\n=== PART 1: Final 6 NG-HW-08 l2fetch Removal (0-ULP Parity & Edge Cases) ===\n");

    /* 1A. fitq_{t4,t2,t2p5,t3}_unpack_crot across kt={0,1,2,32} + 6-way/8-way K-split */
    {
        const int codes[4] = { FITQ_CODE_T4, FITQ_CODE_T2, FITQ_CODE_T2P5, FITQ_CODE_T3 };
        const char *names[4] = { "t4_sym", "t2_s8", "t2p5_s8", "t3_s8" };
        const int32_t biases[4] = { 29, 128, 128, 128 };
        const uint32_t kts[4] = { 0u, 1u, 2u, 32u };
        const uint32_t MAX_KT = 32u;

        uint32_t *tiles = (uint32_t *)xmemalign(128u, (size_t)MAX_KT * 32u * 128u);
        uint8_t  *wgt1  = (uint8_t  *)xmemalign(128u, (size_t)MAX_KT * 16u * 512u);
        uint8_t  *wgtK  = (uint8_t  *)xmemalign(128u, (size_t)MAX_KT * 16u * 512u);
        int32_t  *sw1   = (int32_t  *)xmemalign(128u, 512u * sizeof(int32_t));
        uint32_t *l21   = (uint32_t *)xmemalign(128u, 512u * sizeof(uint32_t));
        int32_t  *swp   = (int32_t  *)xmemalign(128u, 512u * sizeof(int32_t));
        uint32_t *l2p   = (uint32_t *)xmemalign(128u, 512u * sizeof(uint32_t));
        int32_t  *swref = (int32_t  *)xmemalign(128u, 512u * sizeof(int32_t));
        uint32_t *l2ref = (uint32_t *)xmemalign(128u, 512u * sizeof(uint32_t));
        uint8_t   dec_u8[256];

        for (int ci = 0; ci < 4; ++ci) {
            const int cid = codes[ci];
            const uint32_t nw = fitq_tile_words(cid);
            const uint32_t kt_u32 = nw * 32u;
            g_rng = 0x1010u + (uint32_t)ci * 131u;
            for (size_t i = 0u; i < (size_t)MAX_KT * kt_u32; ++i) tiles[i] = xs32();

            int cf = 0;
            for (int ki = 0; ki < 4; ++ki) {
                const uint32_t nk = kts[ki];
                memset(wgt1, 0xA5, (size_t)MAX_KT * 16u * 512u);
                memset(sw1,  0x5A, 512u * sizeof(int32_t));
                memset(l21,  0x5A, 512u * sizeof(uint32_t));

                if (cid == FITQ_CODE_T4)        q4_hvx_fitq_t4_unpack_crot_sym_v81(tiles, wgt1, nk, sw1, l21);
                else if (cid == FITQ_CODE_T2)   q4_hvx_fitq_t2_unpack_crot_s8_v81(tiles, wgt1, nk, sw1, l21);
                else if (cid == FITQ_CODE_T2P5) q4_hvx_fitq_t2p5_unpack_crot_s8_v81(tiles, wgt1, nk, sw1, l21);
                else                            q4_hvx_fitq_t3_unpack_crot_s8_v81(tiles, wgt1, nk, sw1, l21);

                if (nk == 0u) {
                    /* Early-return guard: outputs must be untouched! */
                    if (wgt1[0] != 0xA5u || sw1[0] != 0x5A5A5A5A) cf++;
                    continue;
                }
                memset(swref, 0, 512u * sizeof(int32_t));
                memset(l2ref, 0, 512u * sizeof(uint32_t));
                uint32_t wm = 0u, swm = 0u, l2m = 0u;
                for (uint32_t kt = 0u; kt < nk; ++kt) {
                    const uint32_t *tk = tiles + (size_t)kt * kt_u32;
                    for (uint32_t lane = 0u; lane < 32u; ++lane) {
                        fitq_decode_tile32_lane(tk, lane, cid, dec_u8, NULL);
                        for (uint32_t r = 0u; r < 16u; ++r) {
                            const int8_t *gb = (const int8_t *)(wgt1 + (size_t)r * (nk * 512u) + (size_t)kt * 512u);
                            for (uint32_t c = 0u; c < 16u; ++c) {
                                int32_t exp_s8 = (int32_t)dec_u8[r * 16u + c] - biases[ci];
                                int32_t got_s8 = (int32_t)gb[(c >> 2) * 128u + lane * 4u + (c & 3u)];
                                if (got_s8 != exp_s8) wm++;
                                swref[r * 32u + lane] += exp_s8;
                                l2ref[r * 32u + lane] += (uint32_t)(exp_s8 * exp_s8);
                            }
                        }
                    }
                }
                for (uint32_t i = 0u; i < 512u; ++i) {
                    if (sw1[i] != swref[i]) swm++;
                    if (l21[i] != l2ref[i]) l2m++;
                }
                if (wm || swm || l2m) cf++;

                if (nk == MAX_KT) {
                    /* 6-way & 8-way K-split bit-exactness vs 1-way */
                    const uint32_t splits[2] = { 6u, 8u };
                    for (int si = 0; si < 2; ++si) {
                        const uint32_t nw_sp = splits[si];
                        memset(wgtK, 0xCC, (size_t)nk * 16u * 512u);
                        memset(swref, 0, 512u * sizeof(int32_t));
                        memset(l2ref, 0, 512u * sizeof(uint32_t));
                        for (uint32_t w = 0u; w < nw_sp; ++w) {
                            const uint32_t k0 = (nk * w) / nw_sp;
                            const uint32_t k1 = (nk * (w + 1u)) / nw_sp;
                            const uint32_t nkp = (k1 - k0) | (nk << 16);
                            const uint32_t *tsl = tiles + (size_t)k0 * kt_u32;
                            uint8_t *wsl = wgtK + (size_t)k0 * 512u;
                            if (cid == FITQ_CODE_T4)        q4_hvx_fitq_t4_unpack_crot_sym_v81(tsl, wsl, nkp, swp, l2p);
                            else if (cid == FITQ_CODE_T2)   q4_hvx_fitq_t2_unpack_crot_s8_v81(tsl, wsl, nkp, swp, l2p);
                            else if (cid == FITQ_CODE_T2P5) q4_hvx_fitq_t2p5_unpack_crot_s8_v81(tsl, wsl, nkp, swp, l2p);
                            else                            q4_hvx_fitq_t3_unpack_crot_s8_v81(tsl, wsl, nkp, swp, l2p);
                            for (uint32_t i = 0u; i < 512u; ++i) {
                                swref[i] += swp[i];
                                l2ref[i] += l2p[i];
                            }
                        }
                        if (memcmp(wgt1, wgtK, (size_t)nk * 16u * 512u) != 0 ||
                            memcmp(sw1, swref, 512u * sizeof(int32_t)) != 0 ||
                            memcmp(l21, l2ref, 512u * sizeof(uint32_t)) != 0) {
                            cf++;
                        }
                    }
                }
            }
            printf("  [%s] fitq_%-8s unpack_crot (kt=0,1,2,32 + 6w/8w K-split): fails=%d\n",
                   cf == 0 ? "PASS" : "FAIL", names[ci], cf);
            fails += cf;
        }
        free(tiles); free(wgt1); free(wgtK); free(sw1); free(l21);
        free(swp); free(l2p); free(swref); free(l2ref);
    }

    /* 1B. q4_hvx_stream_read_v81 bit-exact XOR across n_bytes={0,256,512,1024,4096,65536} */
    {
        const uint32_t sizes[6] = { 0u, 256u, 512u, 1024u, 4096u, 65536u };
        uint8_t *buf = (uint8_t *)xmemalign(128u, 65536u);
        g_rng = 0x33445566u;
        for (uint32_t i = 0u; i < 65536u; ++i) buf[i] = (uint8_t)(xs32() >> 24);
        int sf = 0;
        for (int si = 0; si < 6; ++si) {
            const uint32_t nb = sizes[si];
            uint32_t got = q4_hvx_stream_read_v81(buf, nb);
            uint32_t exp = 0u;
            if (nb >= 512u) {
                const uint32_t nblk = nb >> 9;
                for (uint32_t b = 0u; b < nblk; ++b) {
                    const uint32_t *p = (const uint32_t *)(buf + (size_t)b * 512u);
                    exp ^= p[0] ^ p[32] ^ p[64] ^ p[96];
                }
            }
            uint32_t got_nt = q4_hvx_stream_read_nt_v81(buf, nb);
            if (got != exp || got != got_nt) sf++;
        }
        printf("  [%s] q4_hvx_stream_read_v81 (0..64KiB vs ref & nt): fails=%d\n",
               sf == 0 ? "PASS" : "FAIL", sf);
        fails += sf;
        free(buf);
    }

    /* 1C. q4_hvx_layernorm_f32_4row_v81 across d={32,128,1152} + in-place + d<32 guard */
    {
        const uint32_t dims[3] = { 32u, 128u, 1152u };
        int lf = 0;
        float worst_abs = 0.0f;
        for (int di = 0; di < 3; ++di) {
            const uint32_t D = dims[di];
            float *x   = (float *)xmemalign(128u, 4u * D * sizeof(float));
            float *y   = (float *)xmemalign(128u, 4u * D * sizeof(float));
            float *yip = (float *)xmemalign(128u, 4u * D * sizeof(float));
            float *ref = (float *)xmemalign(128u, 4u * D * sizeof(float));
            float *w   = (float *)xmemalign(128u, D * sizeof(float));
            float *b   = (float *)xmemalign(128u, D * sizeof(float));
            g_rng = 0x9911u + D;
            for (uint32_t i = 0u; i < 4u * D; ++i) x[i] = rand_f(3.0f);
            for (uint32_t i = 0u; i < D; ++i) { w[i] = 0.7f + rand_f(0.5f); b[i] = rand_f(0.3f); }
            memcpy(yip, x, 4u * D * sizeof(float));

            for (uint32_t r = 0u; r < 4u; ++r) {
                const float *xr = x + (size_t)r * D;
                double mean = 0.0;
                for (uint32_t i = 0u; i < D; ++i) mean += (double)xr[i];
                mean /= (double)D;
                double var = 0.0;
                for (uint32_t i = 0u; i < D; ++i) {
                    double d = (double)xr[i] - mean;
                    var += d * d;
                }
                var /= (double)D;
                double inv_std = 1.0 / sqrt(var + 1e-6);
                for (uint32_t i = 0u; i < D; ++i) {
                    ref[r * D + i] = (float)(((double)xr[i] - mean) * inv_std * (double)w[i] + (double)b[i]);
                }
            }
            q4_hvx_layernorm_f32_4row_v81(y,   x,   w, b, D, 1e-6f);
            q4_hvx_layernorm_f32_4row_v81(yip, yip, w, b, D, 1e-6f);
            float ma = 0.0f; int nn = 0;
            double cs = vec_cosine(y, ref, 4u * D, &ma, &nn);
            if (ma > worst_abs) worst_abs = ma;
            if (nn != 0 || cs < 0.999999 || ma > 1e-4f || memcmp(y, yip, 4u * D * sizeof(float)) != 0) lf++;
            free(x); free(y); free(yip); free(ref); free(w); free(b);
        }
        /* d < 32 early return check */
        float guard_y[32] __attribute__((aligned(128)));
        float guard_x[32] __attribute__((aligned(128)));
        for (int i = 0; i < 32; ++i) { guard_y[i] = 42.0f; guard_x[i] = 1.0f; }
        q4_hvx_layernorm_f32_4row_v81(guard_y, guard_x, guard_x, guard_x, 16u, 1e-6f);
        if (guard_y[0] != 42.0f) lf++;
        printf("  [%s] q4_hvx_layernorm_f32_4row_v81 (d=32,128,1152 + in-place + d<32): worst_abs=%.3e fails=%d\n",
               lf == 0 ? "PASS" : "FAIL", worst_abs, lf);
        fails += lf;
    }

    return fails;
}
#endif /* __hexagon__ */

/* =========================================================================
 * PART 2: Gate A.4 DFlash2 ET_N/2=64 Interleaved W_gate|W_up + Direct FWHT-64+Q8
 * ========================================================================= */

static void fill_t32_fast_pattern(uint8_t *buf, uint16_t qtype, uint32_t N, uint32_t K, float sc_amp) {
    const size_t tbytes  = q4_tile32_bytes(qtype, K);
    const uint32_t nt    = N >> 5;
    const uint32_t ng    = K >> 6;
    const size_t q_bytes = (qtype == Q4_QT_HVX_Q8_G64) ? (32u * (size_t)K) : (16u * (size_t)K);
    const uint32_t u_nt  = (nt > 8u) ? 8u : nt;
    for (uint32_t ti = 0u; ti < u_nt; ++ti) {
        uint8_t *t = buf + (size_t)ti * tbytes;
        if (qtype == Q4_QT_HVX_Q8_G64) {
            int8_t *q = (int8_t *)t;
            for (size_t i = 0u; i < q_bytes; ++i) q[i] = (int8_t)((int)(xs32() % 251u) - 125);
        } else {
            for (size_t i = 0u; i < q_bytes; ++i) t[i] = (uint8_t)(xs32() & 0xFFu);
        }
        uint16_t *s = (uint16_t *)(t + q_bytes);
        for (uint32_t i = 0u; i < 32u * ng; ++i) {
            s[i] = q4_w2_f32_to_f16_bits(sc_amp * (0.25f + 0.75f * fabsf(rand_f(1.0f))));
        }
    }
    for (uint32_t ti = u_nt; ti < nt; ++ti) {
        uint8_t *dst = buf + (size_t)ti * tbytes;
        memcpy(dst, buf + (size_t)(ti & 7u) * tbytes, tbytes);
        uint16_t *s = (uint16_t *)(dst + q_bytes);
        s[ti & 31u] = q4_w2_f32_to_f16_bits(sc_amp * (0.30f + 0.70f * fabsf(rand_f(1.0f))));
    }
}

/* Pack non-interleaved W_gate[inter,2048] + W_up[inter,2048] into exact Gate A.4 ET_N/2=64
 * block-interleaved [2*inter, 2048]: 2 tiles (64 rows) Gate, then 2 tiles (64 rows) Up! */
static void interleave_t32_gate_up_64(uint8_t *dst, const uint8_t *wg, const uint8_t *wu,
                                      uint16_t qtype, uint32_t inter) {
    const size_t tbytes  = q4_tile32_bytes(qtype, Q4_HIDDEN_SIZE);
    const size_t blk2    = 2u * tbytes;
    const uint32_t n_blk = inter >> 6;
    for (uint32_t g = 0u; g < n_blk; ++g) {
        memcpy(dst + (size_t)(2u * g + 0u) * blk2, wg + (size_t)g * blk2, blk2);
        memcpy(dst + (size_t)(2u * g + 1u) * blk2, wu + (size_t)g * blk2, blk2);
    }
}

typedef struct {
#ifdef __hexagon__
    q4_dsp_session_t    sess;
#endif
    uint8_t            *vtcm_raw;
    q4_rm_header_t      rm_hdr;
    q4_dflash2_header_t df_hdr;
    q4_state_desc_t     state;
    q4_engine_ctx_t     ctx;
    uint16_t           *df_kv_ring;
    q4_tensor_desc_t    td[18];
    uint8_t            *w_fc;
    uint8_t            *w_2k2k;
    uint8_t            *w_256;
    uint8_t            *w_512;
    uint8_t            *w_gate;
    uint8_t            *w_up;
    uint8_t            *w_gu_il;
    uint8_t            *w_dn;
    float              *w_n2k;
    float              *w_n128;
    float              *w_cb;
    uint32_t            inter;
    uint16_t            gu_qtype;
    uint16_t            fwht_blk;
} df_gu64_fixture_t;

static void df_fixture_init(df_gu64_fixture_t *f, uint32_t inter, uint16_t gu_qtype,
                            uint16_t fwht_blk, int use_udma) {
    memset(f, 0, sizeof(*f));
    f->inter    = inter;
    f->gu_qtype = gu_qtype;
    f->fwht_blk = fwht_blk;
#ifdef __hexagon__
    init_sim_vtcm(&f->sess, &f->vtcm_raw);
    f->sess.n_workers        = 1u;
    f->sess.dma.udma_enabled = use_udma;
    f->sess.dma.backend      = use_udma ? Q4_DMA_BACKEND_UDMA : Q4_DMA_BACKEND_L2FETCH;
    q4_dsp_session_t *sess_p = &f->sess;
#else
    (void)use_udma;
    q4_dsp_session_t *sess_p = NULL;
#endif

    f->rm_hdr.magic             = Q4_MAGIC_RM;
    f->rm_hdr.version           = 1u;
    f->rm_hdr.n_layers          = 1u;
    f->rm_hdr.hidden_size       = Q4_HIDDEN_SIZE;
    f->rm_hdr.vocab_size        = 256u;
    f->rm_hdr.rms_norm_eps      = 1e-6f;
    f->rm_hdr.n_experts         = 8u;
    f->rm_hdr.n_experts_used    = 2u;
    f->rm_hdr.expert_inter_size = 512u;
    f->rm_hdr.shared_inter_size = 512u;

    f->df_hdr.magic             = Q4_MAGIC_DFLASH2;
    f->df_hdr.version           = 1u;
    f->df_hdr.n_layers          = 1u;
    f->df_hdr.hidden_size       = Q4_HIDDEN_SIZE;
    f->df_hdr.intermediate_size = inter;
    f->df_hdr.n_heads_q         = Q4_DF_HEADS_Q;
    f->df_hdr.n_heads_kv        = Q4_DF_HEADS_KV;
    f->df_hdr.head_dim          = Q4_DF_HEAD_DIM;
    f->df_hdr.rotary_dim        = Q4_DF_ROTARY_DIM;
    f->df_hdr.sliding_window    = Q4_DF_SLIDING_WINDOW;
    f->df_hdr.ring_capacity     = Q4_DF_RING_SIZE;
    f->df_hdr.block_size        = Q4_DF_BLOCK_SIZE;
    f->df_hdr.n_draft_tokens    = Q4_DF_MAX_DRAFT;
    f->df_hdr.rope_theta        = 1000000.0f;
    f->df_hdr.rms_norm_eps      = 1e-6f;
    f->df_hdr.attn_scale        = 0.08838834764831845f;
    f->df_hdr.output_multiplier = 1.0f;

    /* 1-layer ring KV: 1 * 2 * 2064 * 2 * 128 u16 = 2.11 MiB */
    f->df_kv_ring = (uint16_t *)xmemalign(128u, (size_t)2u * Q4_DF_RING_SIZE * Q4_DF_HEADS_KV * Q4_DF_HEAD_DIM * sizeof(uint16_t));
    memset(f->df_kv_ring, 0, (size_t)2u * Q4_DF_RING_SIZE * Q4_DF_HEADS_KV * Q4_DF_HEAD_DIM * sizeof(uint16_t));
    f->state.rm_header_vaddr  = (uint64_t)(uintptr_t)&f->rm_hdr;
    f->state.df_header_vaddr  = (uint64_t)(uintptr_t)&f->df_hdr;
    f->state.df_kv_ring_vaddr = (uint64_t)(uintptr_t)f->df_kv_ring;
    f->state.df_epoch         = 1u;
    f->state.max_ctx_len      = 64u;

    if (q4_engine_init(&f->ctx, sess_p, NULL, &f->state, NULL, 16u) != Q4_OK) {
        fprintf(stderr, "FATAL: q4_engine_init failed\n");
        exit(4);
    }

    const size_t gu_bytes = (size_t)(inter >> 5) * q4_tile32_bytes(gu_qtype, Q4_HIDDEN_SIZE);
    const size_t dn_bytes = (size_t)(2048u >> 5) * q4_tile32_bytes(Q4_QT_HVX_W4_G64, inter);
    f->w_2k2k  = (uint8_t *)xmemalign(128u, (2048u >> 5) * q4_tile32_bytes(Q4_QT_HVX_W4_G64, 2048u));
    f->w_256   = (uint8_t *)xmemalign(128u, (256u  >> 5) * q4_tile32_bytes(Q4_QT_HVX_W4_G64, 2048u));
    f->w_512   = (uint8_t *)xmemalign(128u, (512u  >> 5) * q4_tile32_bytes(Q4_QT_HVX_W4_G64, 2048u));
    f->w_gate  = (uint8_t *)xmemalign(128u, gu_bytes);
    f->w_up    = (uint8_t *)xmemalign(128u, gu_bytes);
    f->w_gu_il = (uint8_t *)xmemalign(128u, 2u * gu_bytes);
    f->w_dn    = (uint8_t *)xmemalign(128u, dn_bytes);
    f->w_n2k   = (float   *)xmemalign(128u, 2048u * sizeof(float));
    f->w_n128  = (float   *)xmemalign(128u, 128u  * sizeof(float));
    f->w_cb    = (float   *)xmemalign(128u, 8192u * sizeof(float));

    g_rng = 0x20260410u ^ inter ^ ((uint32_t)gu_qtype << 8);
    /* Realistic DFlash2 W4/Q8_G64 scales with scale_exp_bias=7 (true s = sc_amp / 128). */
    const float gu_sc = (gu_qtype == Q4_QT_HVX_Q8_G64) ? 0.06f : 0.45f;
    fill_t32_fast_pattern(f->w_2k2k, Q4_QT_HVX_W4_G64, 2048u, 2048u, 0.45f);
    fill_t32_fast_pattern(f->w_256,  Q4_QT_HVX_W4_G64, 256u,  2048u, 0.45f);
    fill_t32_fast_pattern(f->w_512,  Q4_QT_HVX_W4_G64, 512u,  2048u, 0.45f);
    fill_t32_fast_pattern(f->w_gate, gu_qtype,         inter, 2048u, gu_sc);
    fill_t32_fast_pattern(f->w_up,   gu_qtype,         inter, 2048u, gu_sc);
    interleave_t32_gate_up_64(f->w_gu_il, f->w_gate, f->w_up, gu_qtype, inter);
    fill_t32_fast_pattern(f->w_dn,   Q4_QT_HVX_W4_G64, 2048u, inter, 0.45f);

    for (uint32_t i = 0u; i < 2048u; ++i) f->w_n2k[i] = 0.85f + rand_f(0.15f);
    for (uint32_t i = 0u; i < 128u;  ++i) f->w_n128[i] = 0.90f;
    for (uint32_t i = 0u; i < 8192u; ++i) f->w_cb[i] = rand_f(0.08f);

    f->td[1].n_dims  = 1; f->td[1].dims[0]  = 2048u;
    f->td[2].n_dims  = 1; f->td[2].dims[0]  = 2048u;
    f->td[3].n_dims  = 1; f->td[3].dims[0]  = 2048u;
    f->td[4].n_dims  = 1; f->td[4].dims[0]  = 2048u;
    f->td[9].n_dims  = 1; f->td[9].dims[0]  = 128u;
    f->td[10].n_dims = 1; f->td[10].dims[0] = 128u;
    f->td[14].n_dims = 1; f->td[14].dims[0] = 8192u;
    f->td[16].n_dims = 1; f->td[16].dims[0] = 8192u;

    const uint32_t fw_flags = fwht_blk ? Q4_TFLAG_FWHT_SIGNS : 0u;
    const uint32_t fw_seed  = fwht_blk ? Q4_FWHT_SEED_CANONICAL : 0u;
    f->ctx.df_global_t[Q4_TID_DF_HIDDEN_NORM - 100u]      = (q4_tensor_view_t){ .data = (const uint8_t *)f->w_n2k,  .desc = &f->td[1],  .k_cols = 1u,    .n_rows = 2048u, .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
    f->ctx.df_global_t[Q4_TID_DF_NORM - 100u]             = (q4_tensor_view_t){ .data = (const uint8_t *)f->w_n2k,  .desc = &f->td[2],  .k_cols = 1u,    .n_rows = 2048u, .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
    f->ctx.df_layer_t[0][Q4_TID_DF_INPUT_LN - 100u]       = (q4_tensor_view_t){ .data = (const uint8_t *)f->w_n2k,  .desc = &f->td[3],  .k_cols = 1u,    .n_rows = 2048u, .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
    f->ctx.df_layer_t[0][Q4_TID_DF_POST_ATTN_LN - 100u]   = (q4_tensor_view_t){ .data = (const uint8_t *)f->w_n2k,  .desc = &f->td[4],  .k_cols = 1u,    .n_rows = 2048u, .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
    f->ctx.df_layer_t[0][Q4_TID_DF_Q_PROJ - 100u]         = (q4_tensor_view_t){ .data = f->w_2k2k,                  .desc = &f->td[5],  .k_cols = 2048u, .n_rows = 2048u, .flags = fw_flags, .fwht_seed = fw_seed, .qtype = Q4_QT_HVX_W4_G64, .fwht_block_size = fwht_blk, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = 7 };
    f->ctx.df_layer_t[0][Q4_TID_DF_K_PROJ - 100u]         = (q4_tensor_view_t){ .data = f->w_256,                   .desc = &f->td[6],  .k_cols = 2048u, .n_rows = 256u,  .flags = fw_flags, .fwht_seed = fw_seed, .qtype = Q4_QT_HVX_W4_G64, .fwht_block_size = fwht_blk, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = 7 };
    f->ctx.df_layer_t[0][Q4_TID_DF_V_PROJ - 100u]         = (q4_tensor_view_t){ .data = f->w_256,                   .desc = &f->td[7],  .k_cols = 2048u, .n_rows = 256u,  .flags = fw_flags, .fwht_seed = fw_seed, .qtype = Q4_QT_HVX_W4_G64, .fwht_block_size = fwht_blk, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = 7 };
    f->ctx.df_layer_t[0][Q4_TID_DF_O_PROJ - 100u]         = (q4_tensor_view_t){ .data = f->w_2k2k,                  .desc = &f->td[8],  .k_cols = 2048u, .n_rows = 2048u, .flags = fw_flags, .fwht_seed = fw_seed, .qtype = Q4_QT_HVX_W4_G64, .fwht_block_size = fwht_blk, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = 7 };
    f->ctx.df_layer_t[0][Q4_TID_DF_Q_NORM - 100u]         = (q4_tensor_view_t){ .data = (const uint8_t *)f->w_n128, .desc = &f->td[9],  .k_cols = 1u,    .n_rows = 128u,  .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
    f->ctx.df_layer_t[0][Q4_TID_DF_K_NORM - 100u]         = (q4_tensor_view_t){ .data = (const uint8_t *)f->w_n128, .desc = &f->td[10], .k_cols = 1u,    .n_rows = 128u,  .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
    f->ctx.df_layer_t[0][Q4_TID_DF_GATE_PROJ - 100u]      = (q4_tensor_view_t){ .data = f->w_gate,                  .desc = &f->td[11], .k_cols = 2048u, .n_rows = inter, .flags = fw_flags, .fwht_seed = fw_seed, .qtype = gu_qtype,         .fwht_block_size = fwht_blk, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = 7 };
    f->ctx.df_layer_t[0][Q4_TID_DF_UP_PROJ - 100u]        = (q4_tensor_view_t){ .data = f->w_up,                    .desc = &f->td[12], .k_cols = 2048u, .n_rows = inter, .flags = fw_flags, .fwht_seed = fw_seed, .qtype = gu_qtype,         .fwht_block_size = fwht_blk, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = 7 };
    f->ctx.df_layer_t[0][Q4_TID_DF_DOWN_PROJ - 100u]      = (q4_tensor_view_t){ .data = f->w_dn,                    .desc = &f->td[13], .k_cols = inter, .n_rows = 2048u, .flags = fw_flags, .fwht_seed = fw_seed, .qtype = Q4_QT_HVX_W4_G64, .fwht_block_size = fwht_blk, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = 7 };
    f->ctx.df_layer_t[0][Q4_TID_DF_ATTN_CONV_BASE - 100u] = (q4_tensor_view_t){ .data = (const uint8_t *)f->w_cb,   .desc = &f->td[14], .k_cols = 1u,    .n_rows = 8192u, .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
    f->ctx.df_layer_t[0][Q4_TID_DF_ATTN_CONV_PROJ - 100u] = (q4_tensor_view_t){ .data = f->w_512,                   .desc = &f->td[15], .k_cols = 2048u, .n_rows = 512u,  .qtype = Q4_QT_HVX_W4_G64, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = 7 };
    f->ctx.df_layer_t[0][Q4_TID_DF_MLP_CONV_BASE - 100u]  = (q4_tensor_view_t){ .data = (const uint8_t *)f->w_cb,   .desc = &f->td[16], .k_cols = 1u,    .n_rows = 8192u, .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
    f->ctx.df_layer_t[0][Q4_TID_DF_MLP_CONV_PROJ - 100u]  = (q4_tensor_view_t){ .data = f->w_512,                   .desc = &f->td[17], .k_cols = 2048u, .n_rows = 512u,  .qtype = Q4_QT_HVX_W4_G64, .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = 7 };
}

static void df_fixture_set_mode(df_gu64_fixture_t *f, int interleaved) {
    const uint32_t fw_flags = f->fwht_blk ? Q4_TFLAG_FWHT_SIGNS : 0u;
    const uint32_t fw_seed  = f->fwht_blk ? Q4_FWHT_SEED_CANONICAL : 0u;
    if (interleaved) {
        f->df_hdr.flags |= Q4_DF_FLAG_GATE_UP_INTERLEAVED_64;
        f->ctx.df_layer_t[0][Q4_TID_DF_GATE_PROJ - 100u] = (q4_tensor_view_t){
            .data = f->w_gu_il, .desc = &f->td[11], .k_cols = 2048u, .n_rows = 2u * f->inter,
            .flags = fw_flags | Q4_TFLAG_GATE_UP_INTERLEAVED_64, .fwht_seed = fw_seed,
            .qtype = f->gu_qtype, .fwht_block_size = f->fwht_blk,
            .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = 7
        };
        /* Omit separate up_proj completely to prove zero dependency on it! */
        memset(&f->ctx.df_layer_t[0][Q4_TID_DF_UP_PROJ - 100u], 0, sizeof(q4_tensor_view_t));
    } else {
        f->df_hdr.flags &= ~Q4_DF_FLAG_GATE_UP_INTERLEAVED_64;
        f->ctx.df_layer_t[0][Q4_TID_DF_GATE_PROJ - 100u] = (q4_tensor_view_t){
            .data = f->w_gate, .desc = &f->td[11], .k_cols = 2048u, .n_rows = f->inter,
            .flags = fw_flags, .fwht_seed = fw_seed,
            .qtype = f->gu_qtype, .fwht_block_size = f->fwht_blk,
            .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = 7
        };
        f->ctx.df_layer_t[0][Q4_TID_DF_UP_PROJ - 100u] = (q4_tensor_view_t){
            .data = f->w_up, .desc = &f->td[12], .k_cols = 2048u, .n_rows = f->inter,
            .flags = fw_flags, .fwht_seed = fw_seed,
            .qtype = f->gu_qtype, .fwht_block_size = f->fwht_blk,
            .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = 7
        };
    }
}

static void df_fixture_destroy(df_gu64_fixture_t *f) {
    q4_engine_destroy(&f->ctx);
    free(f->df_kv_ring);
    free(f->w_2k2k); free(f->w_256); free(f->w_512);
    free(f->w_gate); free(f->w_up);  free(f->w_gu_il); free(f->w_dn);
    free(f->w_n2k);  free(f->w_n128); free(f->w_cb);
    free(f->vtcm_raw);
}

static int run_iso_dflash2(const char *tag, uint32_t B, int interleaved) {
    df_gu64_fixture_t fx;
    df_fixture_init(&fx, 6144u, Q4_QT_HVX_W4_G64, 64u, 1);
    df_fixture_set_mode(&fx, interleaved);

    float *blk_e  = (float *)xmemalign(128u, (size_t)B * 2048u * sizeof(float));
    float *fn_out = (float *)xmemalign(128u, (size_t)B * 2048u * sizeof(float));
    g_rng = 0x55AA1234u + B;
    for (size_t i = 0u; i < (size_t)B * 2048u; ++i) blk_e[i] = rand_f(0.6f);

    const uint32_t ndraft = (B <= 8u) ? 7u : (B - 1u);
    /* Warm arena once so steady-state pcycles exclude initial malloc */
    if (q4_spec_dflash2_block_ref_ex2(&fx.ctx, blk_e, 0u, 1u, ndraft, 0u,
                                      fn_out, NULL, NULL, NULL, NULL, NULL) != Q4_OK) {
        fprintf(stderr, "FATAL: warmup failed in %s\n", tag);
        exit(5);
    }
    g_udma_calls = 0u;
    unsigned long long c0 = read_sim_pcycles();
    int rc = q4_spec_dflash2_block_ref_ex2(&fx.ctx, blk_e, 0u, 1u, ndraft, 0u,
                                           fn_out, NULL, NULL, NULL, NULL, NULL);
    unsigned long long pcyc = read_sim_pcycles() - c0;
    uint32_t cs = fnv1a_bytes(fn_out, (size_t)B * 2048u * sizeof(float));
    printf("ISO %-16s (N=6144 K=2048 fwht=64 B=%u il64=%d): rc=%d pcyc=%llu udma=%lu csum=0x%08lx\n",
           tag, (unsigned)B, interleaved, rc, pcyc, (unsigned long)g_udma_calls, (unsigned long)cs);

    free(blk_e); free(fn_out);
    df_fixture_destroy(&fx);
    return (rc == Q4_OK) ? 0 : 1;
}

static int test_part2_dflash2_etn2_parity(void) {
    int fails = 0;
    printf("\n=== PART 2: Gate A.4 DFlash2 ET_N/2=64 Interleaved W_gate|W_up + Direct FWHT-64+Q8 ===\n");

    struct {
        const char *label;
        uint32_t    inter;
        uint32_t    B;
        uint16_t    qtype;
        uint16_t    fwht;
        int         udma;
    } cases[] = {
        { "W4_G64 N=6144 fwht=64 M=8  uDMA=1", 6144u,  8u, Q4_QT_HVX_W4_G64, 64u, 1 },
        { "W4_G64 N=6144 fwht=64 M=16 uDMA=1", 6144u, 16u, Q4_QT_HVX_W4_G64, 64u, 1 },
        { "W4_G64 N=6144 fwht=64 M=8  uDMA=0", 6144u,  8u, Q4_QT_HVX_W4_G64, 64u, 0 },
        { "Q8_G64 N=512  fwht=64 M=8  uDMA=1",  512u,  8u, Q4_QT_HVX_Q8_G64, 64u, 1 },
        { "W4_G64 N=512  fwht=0  M=11 uDMA=1",  512u, 11u, Q4_QT_HVX_W4_G64,  0u, 1 },
    };

    for (size_t ci = 0u; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const uint32_t inter  = cases[ci].inter;
        const uint32_t B      = cases[ci].B;
        const uint32_t ndraft = (B <= 8u) ? 7u : (B - 1u);
        df_gu64_fixture_t fx;
        df_fixture_init(&fx, inter, cases[ci].qtype, cases[ci].fwht, cases[ci].udma);

        float *blk_e  = (float *)xmemalign(128u, (size_t)B * 2048u * sizeof(float));
        float *fn_std = (float *)xmemalign(128u, (size_t)B * 2048u * sizeof(float));
        float *fn_il  = (float *)xmemalign(128u, (size_t)B * 2048u * sizeof(float));
        float *fn_ref = (float *)xmemalign(128u, (size_t)B * 2048u * sizeof(float));
        g_rng = 0x99887700u + (uint32_t)ci * 17u;
        for (size_t i = 0u; i < (size_t)B * 2048u; ++i) blk_e[i] = rand_f(0.6f);

        /* 1. Legacy non-interleaved baseline (100% backward-compat check) */
        df_fixture_set_mode(&fx, 0);
        g_udma_calls = 0u;
        unsigned long long c0 = read_sim_pcycles();
        int rc_std = q4_spec_dflash2_block_ref_ex2(&fx.ctx, blk_e, 0u, 1u, ndraft, 0u,
                                                   fn_std, NULL, NULL, NULL, NULL, NULL);
        unsigned long long cyc_std = read_sim_pcycles() - c0;

        /* 2. Poison mg & mu slices inside buf_df_arena to PROVE 0 bytes written to mg/mu on Hexagon HVX! */
        const size_t n_b2k  = (size_t)B * 2048u;
        const size_t n_b512 = (size_t)B * 512u;
        const size_t n_b256 = (size_t)B * 256u;
        const size_t n_bint = ((size_t)B * inter + 31u) & ~(size_t)31u;
        const size_t mg_off = 6u * n_b2k + n_b512 + 2u * n_b256;
        uint32_t *mg_u32 = (uint32_t *)(fx.ctx.buf_df_arena + mg_off);
        for (size_t i = 0u; i < 2u * n_bint; ++i) mg_u32[i] = 0xA5A5A5A5u;

        /* 3. New ET_N/2=64 interleaved path */
        df_fixture_set_mode(&fx, 1);
        g_udma_calls = 0u;
        g_udma_align_errs = 0u;
        c0 = read_sim_pcycles();
        int rc_il = q4_spec_dflash2_block_ref_ex2(&fx.ctx, blk_e, 0u, 1u, ndraft, 0u,
                                                  fn_il, NULL, NULL, NULL, NULL, NULL);
        unsigned long long cyc_il = read_sim_pcycles() - c0;
        const uint32_t il_udma = g_udma_calls;

        size_t mg_mu_touched = 0u;
        for (size_t i = 0u; i < 2u * n_bint; ++i) {
            if (mg_u32[i] != 0xA5A5A5A5u) mg_mu_touched++;
        }

        /* 4. Portable C11 REF_C fallback check on host (fast native CPU; avoids 3m sim scalar C). */
        int rc_ref = Q4_OK;
        double cos_ref = 1.0;
#ifndef __hexagon__
        if (inter <= 512u) {
            rc_ref = q4_spec_dflash2_block_ref_ex2(&fx.ctx, blk_e, 0u, 1u, ndraft, Q4_STEP_FLAG_REF_C_KERNELS,
                                                   fn_ref, NULL, NULL, NULL, NULL, NULL);
            int nn_r = 0; float ma_r = 0.0f;
            cos_ref = vec_cosine(fn_il, fn_ref, (size_t)B * 2048u, &ma_r, &nn_r);
            if (nn_r != 0) cos_ref = 0.0;
        }
#endif

        float ma = 0.0f; int nn = 0;
        double cs = vec_cosine(fn_il, fn_std, (size_t)B * 2048u, &ma, &nn);
        int ok = (rc_std == Q4_OK && rc_il == Q4_OK && rc_ref == Q4_OK &&
                  nn == 0 && cs >= 0.99999 && ma <= 1e-3f &&
                  g_udma_align_errs == 0u && cos_ref >= 0.9999);
#ifdef __hexagon__
        if (mg_mu_touched != 0u) ok = 0;
        if (cases[ci].udma && il_udma == 0u) ok = 0;
#endif
        if (!ok) fails++;
        printf("  [%s] %s: cos=%.7f max_abs=%.3e mg_mu_touched=%lu udma=%lu ref_cos=%.6f std=%llu il64=%llu\n",
               ok ? "PASS" : "FAIL", cases[ci].label, cs, ma,
               (unsigned long)mg_mu_touched, (unsigned long)il_udma, cos_ref, cyc_std, cyc_il);

        free(blk_e); free(fn_std); free(fn_il); free(fn_ref);
        df_fixture_destroy(&fx);
    }

    return fails;
}

/* =========================================================================
 * PART 3: Adaptive Greedy Verify W2 Stage-2 (top_m: 1024 -> 256)
 * ========================================================================= */

static void pack_w2_single_row(const float *w_row, uint32_t K,
                               uint8_t *w2_tiles, uint16_t *alpha_f16, uint32_t vid) {
    float row_rot[Q4_HIDDEN_SIZE];
    memcpy(row_rot, w_row, (size_t)K * sizeof(float));
    q4_w2_lmhead_fwht128_f32(row_rot, K);
    double sq = 0.0;
    for (uint32_t k = 0u; k < K; ++k) sq += (double)row_rot[k] * (double)row_rot[k];
    double mean_sq = sq / (double)K;
    if (mean_sq < 1e-12) mean_sq = 1e-12;
    const uint16_t h_sig = q4_w2_f32_to_f16_bits((float)sqrt(mean_sq));
    alpha_f16[vid] = h_sig;
    const float thresh = Q4_W2_LM_THRESH * q4_w2_f16_to_f32_bits(h_sig);
    uint8_t *tile = w2_tiles + (size_t)(vid >> 7) * q4_w2_lmhead_tile_bytes(K);
    const uint32_t lane = vid & 127u;
    const uint32_t n_jb = K >> 2;
    for (uint32_t jb = 0u; jb < n_jb; ++jb) {
        uint8_t packed = 0u;
        for (uint32_t c = 0u; c < 4u; ++c) {
            const float w = row_rot[4u * jb + c];
            uint8_t q;
            if (w < -thresh)     q = 0u;
            else if (w < 0.0f)   q = 1u;
            else if (w < thresh) q = 2u;
            else                 q = 3u;
            packed |= (uint8_t)(q << (2u * c));
        }
        tile[(size_t)jb * Q4_W2_TILE_ROWS + lane] = packed;
    }
}

typedef struct {
#ifdef __hexagon__
    q4_dsp_session_t sess;
#endif
    uint8_t         *vtcm_raw;
    q4_rm_header_t   rm_hdr;
    q4_state_desc_t  state;
    q4_engine_ctx_t  ctx;
    uint8_t         *w_full_buf;
    uint8_t         *w2_buf;
    uint32_t         V;
    uint32_t         K;
} w2_adapt_fixture_t;

static void w2_fixture_init(w2_adapt_fixture_t *f, uint32_t V, int use_udma) {
    memset(f, 0, sizeof(*f));
    f->V = V;
    f->K = Q4_HIDDEN_SIZE;
#ifdef __hexagon__
    init_sim_vtcm(&f->sess, &f->vtcm_raw);
    f->sess.n_workers        = 1u;
    f->sess.dma.udma_enabled = use_udma;
    f->sess.dma.backend      = use_udma ? Q4_DMA_BACKEND_UDMA : Q4_DMA_BACKEND_L2FETCH;
    q4_dsp_session_t *sess_p = &f->sess;
#else
    (void)use_udma;
    q4_dsp_session_t *sess_p = NULL;
#endif

    f->rm_hdr.magic             = Q4_MAGIC_RM;
    f->rm_hdr.version           = 1u;
    f->rm_hdr.n_layers          = 1u;
    f->rm_hdr.hidden_size       = f->K;
    f->rm_hdr.vocab_size        = V;
    f->rm_hdr.rms_norm_eps      = 1e-6f;
    f->rm_hdr.n_experts         = 8u;
    f->rm_hdr.n_experts_used    = 2u;
    f->rm_hdr.expert_inter_size = 512u;
    f->rm_hdr.shared_inter_size = 512u;
    f->state.rm_header_vaddr    = (uint64_t)(uintptr_t)&f->rm_hdr;
    f->state.max_ctx_len        = 64u;
    if (q4_engine_init(&f->ctx, sess_p, NULL, &f->state, NULL, 8u) != Q4_OK) {
        fprintf(stderr, "FATAL: w2_fixture q4_engine_init failed\n");
        exit(6);
    }

    const size_t t32_b = q4_tile32_bytes(Q4_QT_HVX_W6_G64, f->K);
    const size_t wf_b  = (size_t)(V >> 5) * t32_b;
    const size_t w2_b  = q4_w2_lmhead_payload_bytes(V, f->K);
    f->w_full_buf = (uint8_t *)xmemalign(128u, wf_b);
    f->w2_buf     = (uint8_t *)xmemalign(128u, w2_b);

    /* Fast deterministic W6_G64 + bit-exact paired W2_LMHEAD build:
     * populate 2 unique 128-row tiles (256 rows) completely, replicate across tiles 2..(V/128-1)
     * with distinct tile-scale jitter, and install 10 unique high-norm target/adversarial rows. */
    g_rng = 0x71429901u;
    const uint32_t base_rows = 256u;
    const size_t q6_b = 24u * (size_t)f->K;
    const uint32_t ng = f->K >> 6;
    for (uint32_t ti = 0u; ti < (base_rows >> 5); ++ti) {
        uint8_t *t = f->w_full_buf + (size_t)ti * t32_b;
        for (size_t i = 0u; i < q6_b; ++i) t[i] = (uint8_t)(xs32() & 0xFFu);
        uint16_t *s = (uint16_t *)(t + q6_b);
        for (uint32_t i = 0u; i < 32u * ng; ++i) {
            /* Realistic Qwen4 W6_G64 scale with scale_exp_bias=7 (true s ~ 0.002 -> RMS(w) ~ 0.036). */
            s[i] = q4_w2_f32_to_f16_bits(0.25f * (0.5f + 0.5f * fabsf(rand_f(1.0f))));
        }
    }
    uint16_t *alpha_f16 = (uint16_t *)(f->w2_buf + q4_w2_lmhead_scales_off(V, f->K));
    float *row_tmp = (float *)xmemalign(128u, (size_t)f->K * sizeof(float));
    for (uint32_t r = 0u; r < base_rows; ++r) {
        q4_dequant_row_ref(Q4_QT_HVX_W6_G64, Q4_LAYOUT_HVX_TILE32, 0u, 7,
                           f->w_full_buf, NULL, r, f->K, row_tmp);
        pack_w2_single_row(row_tmp, f->K, f->w2_buf, alpha_f16, r);
    }
    const size_t w2_tb = q4_w2_lmhead_tile_bytes(f->K);
    for (uint32_t t128 = 2u; t128 < (V >> 7); ++t128) {
        const uint32_t src_t128 = t128 & 1u;
        memcpy(f->w_full_buf + (size_t)(t128 * 4u) * t32_b,
               f->w_full_buf + (size_t)(src_t128 * 4u) * t32_b,
               4u * t32_b);
        memcpy(f->w2_buf + (size_t)t128 * w2_tb,
               f->w2_buf + (size_t)src_t128 * w2_tb,
               w2_tb);
        memcpy(alpha_f16 + (size_t)t128 * 128u,
               alpha_f16 + (size_t)src_t128 * 128u,
               128u * sizeof(uint16_t));
    }

    /* Inject 10 distinct random rows at specific IDs across the full [0..V-1] range so
     * every test target has a strictly unique vector (no replica collisions!). */
    static const uint32_t uniq_ids[10] = {
        19u, 37u, 277u, 533u, 791u, 1049u, 1307u, 1500u, 1777u, 1993u
    };
    for (uint32_t ui = 0u; ui < 10u; ++ui) {
        const uint32_t vid = uniq_ids[ui];
        if (vid >= V) continue;
        const uint32_t ti32 = vid >> 5;
        const uint32_t tr   = vid & 31u;
        uint8_t *t = f->w_full_buf + (size_t)ti32 * t32_b;
        /* Customize this row's W6_G64 nibbles & hi2 bits uniquely */
        uint8_t *l4_row = t + (size_t)tr * (f->K >> 1);
        for (uint32_t j = 0u; j < (f->K >> 1); ++j) l4_row[j] = (uint8_t)(xs32() & 0xFFu);
        uint8_t *h2_row = t + (size_t)16u * f->K + (size_t)tr * (f->K >> 2);
        for (uint32_t j = 0u; j < (f->K >> 2); ++j) h2_row[j] = (uint8_t)(xs32() & 0xFFu);
        uint16_t *sr = (uint16_t *)(t + q6_b) + (size_t)tr * ng;
        for (uint32_t g = 0u; g < ng; ++g) {
            sr[g] = q4_w2_f32_to_f16_bits(0.30f * (0.7f + 0.3f * fabsf(rand_f(1.0f))));
        }
        q4_dequant_row_ref(Q4_QT_HVX_W6_G64, Q4_LAYOUT_HVX_TILE32, 0u, 7,
                           f->w_full_buf, NULL, vid, f->K, row_tmp);
        pack_w2_single_row(row_tmp, f->K, f->w2_buf, alpha_f16, vid);
    }
    free(row_tmp);

    f->ctx.global_t[Q4_TID_OUTPUT_LM_HEAD] = (q4_tensor_view_t){
        .data = f->w_full_buf, .desc = NULL, .plane_off = {0},
        .k_cols = f->K, .n_rows = V, .flags = 0u, .fwht_seed = 0u,
        .qtype = Q4_QT_HVX_W6_G64, .fwht_block_size = 0u,
        .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = 7
    };
    f->ctx.global_t[Q4_TID_LM_HEAD_2BIT] = (q4_tensor_view_t){
        .data = f->w2_buf, .desc = NULL,
        .plane_off = {0u, (uint32_t)q4_w2_lmhead_scales_off(V, f->K)},
        .k_cols = f->K, .n_rows = V, .flags = 0u, .fwht_seed = 0u,
        .qtype = Q4_QT_HVX_W2_LMHEAD, .fwht_block_size = Q4_W2_FWHT_BLK,
        .layout_mode = Q4_LAYOUT_HVX_TILE128_W2, .scale_exp_bias = 0
    };
}

static void w2_fixture_destroy(w2_adapt_fixture_t *f) {
    q4_engine_destroy(&f->ctx);
    free(f->w_full_buf);
    free(f->w2_buf);
    free(f->vtcm_raw);
}

static int run_iso_w2_verify(const char *tag, int use_adaptive_256) {
    w2_adapt_fixture_t fx;
    w2_fixture_init(&fx, 2048u, 0);
    const uint32_t M = 8u;
    static const uint32_t targets[8] = { 19u, 277u, 533u, 791u, 1049u, 1307u, 1500u, 1993u };
    float *X = (float *)xmemalign(128u, (size_t)M * fx.K * sizeof(float));
    float *row_tmp = (float *)xmemalign(128u, (size_t)fx.K * sizeof(float));
    g_rng = 0xAA112233u;
    for (uint32_t r = 0u; r < M; ++r) {
        q4_dequant_row_ref(Q4_QT_HVX_W6_G64, Q4_LAYOUT_HVX_TILE32, 0u, 7,
                           fx.w_full_buf, NULL, targets[r], fx.K, row_tmp);
        for (uint32_t k = 0u; k < fx.K; ++k) X[(size_t)r * fx.K + k] = row_tmp[k] * 12.0f + rand_f(0.01f);
    }
    free(row_tmp);

    const uint32_t flags = Q4_STEP_FLAG_GREEDY_ARGMAX |
                           (use_adaptive_256 ? Q4_STEP_FLAG_VERIFY_NOMUT : 0u);
    uint32_t am[8] = {0};
    float    av[8] = {0};
    /* Warm shortlist workspace once */
    if (q4_engine_lm_head_ex2(&fx.ctx, X, M, flags, NULL, am, av, NULL, NULL, NULL, 0) != Q4_OK) {
        fprintf(stderr, "FATAL: warmup failed in %s\n", tag);
        exit(7);
    }
    unsigned long long c0 = read_sim_pcycles();
    int rc = q4_engine_lm_head_ex2(&fx.ctx, X, M, flags, NULL, am, av, NULL, NULL, NULL, 0);
    unsigned long long pcyc = read_sim_pcycles() - c0;
    uint32_t cs = fnv1a_bytes(am, sizeof(am));
    printf("ISO %-16s (K=8 V=2048 W6+W2 adapt=%d): rc=%d pcyc=%llu csum=0x%08lx\n",
           tag, use_adaptive_256, rc, pcyc, (unsigned long)cs);
    free(X);
    w2_fixture_destroy(&fx);
    return (rc == Q4_OK) ? 0 : 1;
}

static int test_part3_adaptive_w2_verify(void) {
    int fails = 0;
    printf("\n=== PART 3: Adaptive Greedy Verify W2 Stage-2 (top_m: 1024 -> 256) ===\n");

    w2_adapt_fixture_t fx;
    w2_fixture_init(&fx, 2048u, 1);
    const uint32_t V = fx.V;
    const uint32_t K = fx.K;
    const uint32_t M = 8u;
    float *X       = (float *)xmemalign(128u, (size_t)M * K * sizeof(float));
    float *row_a   = (float *)xmemalign(128u, (size_t)K * sizeof(float));
    float *row_b   = (float *)xmemalign(128u, (size_t)K * sizeof(float));

    /* 3A. Peaked greedy verify (K=8, V=2048): ALL 8 rows accept top_m=256 (0 fallback, 0 div, faster!) */
    {
        static const uint32_t targets[8] = { 19u, 277u, 533u, 791u, 1049u, 1307u, 1500u, 1993u };
        g_rng = 0x3A001122u;
        for (uint32_t r = 0u; r < M; ++r) {
            q4_dequant_row_ref(Q4_QT_HVX_W6_G64, Q4_LAYOUT_HVX_TILE32, 0u, 7,
                               fx.w_full_buf, NULL, targets[r], K, row_a);
            for (uint32_t k = 0u; k < K; ++k) X[(size_t)r * K + k] = row_a[k] * 12.0f + rand_f(0.01f);
        }
        uint32_t am_1024[8] = {0}, am_256[8] = {0};
        float    av_1024[8] = {0}, av_256[8] = {0};

        g_udma_calls = 0u;
        unsigned long long c0 = read_sim_pcycles();
        int rc1 = q4_engine_lm_head_ex2(&fx.ctx, X, M, Q4_STEP_FLAG_GREEDY_ARGMAX,
                                        NULL, am_1024, av_1024, NULL, NULL, NULL, 0);
        unsigned long long cyc_1024 = read_sim_pcycles() - c0;
        uint32_t udma_1024 = g_udma_calls;

        g_udma_calls = 0u;
        c0 = read_sim_pcycles();
        int rc2 = q4_engine_lm_head_ex2(&fx.ctx, X, M,
                                        Q4_STEP_FLAG_GREEDY_ARGMAX | Q4_STEP_FLAG_VERIFY_NOMUT,
                                        NULL, am_256, av_256, NULL, NULL, NULL, 0);
        unsigned long long cyc_256 = read_sim_pcycles() - c0;
        uint32_t udma_256 = g_udma_calls;

        int div = 0;
        for (uint32_t r = 0u; r < M; ++r) {
            if (am_256[r] != am_1024[r] || am_256[r] != targets[r] || av_256[r] != av_1024[r]) div++;
        }
        /* Zero fallback => exact same 1x W2 scan uDMA count as 1024, AND strictly fewer pcycles on Hexagon! */
        int ok = (rc1 == Q4_OK && rc2 == Q4_OK && div == 0);
#ifdef __hexagon__
        if (udma_256 != udma_1024 || udma_256 == 0u || !(cyc_256 < cyc_1024)) ok = 0;
#endif
        if (!ok) fails++;
        printf("  [%s] 3A Peaked Greedy Verify K=8 V=2048: div=%d udma_1024=%lu udma_256=%lu pcyc_1024=%llu pcyc_256=%llu (%.2fx)\n",
               ok ? "PASS" : "FAIL", div, (unsigned long)udma_1024, (unsigned long)udma_256,
               cyc_1024, cyc_256, (double)cyc_1024 / (double)(cyc_256 ? cyc_256 : 1u));
    }

    /* 3B. Exact tie + close runner-up rows -> MUST trigger 1024 fallback, 0 divergence! */
    {
        q4_dequant_row_ref(Q4_QT_HVX_W6_G64, Q4_LAYOUT_HVX_TILE32, 0u, 7,
                           fx.w_full_buf, NULL, 277u, K, row_a);
        q4_dequant_row_ref(Q4_QT_HVX_W6_G64, Q4_LAYOUT_HVX_TILE32, 0u, 7,
                           fx.w_full_buf, NULL, 533u, K, row_b);
        /* Row 0: close runner-up between 277 and 533 (gap12 < 0.25) */
        for (uint32_t k = 0u; k < K; ++k) X[0u * K + k] = 6.01f * row_a[k] + 6.00f * row_b[k];
        /* Row 1: exact tie (zeros -> gap12 == 0) */
        memset(X + 1u * K, 0, (size_t)K * sizeof(float));
        /* Row 2: peaked row (fast-path accepted!) */
        q4_dequant_row_ref(Q4_QT_HVX_W6_G64, Q4_LAYOUT_HVX_TILE32, 0u, 7,
                           fx.w_full_buf, NULL, 1049u, K, row_a);
        for (uint32_t k = 0u; k < K; ++k) X[2u * K + k] = 12.0f * row_a[k];

        uint32_t am_1024[3] = {0}, am_ad[3] = {0};
        float    av_1024[3] = {0}, av_ad[3] = {0};
        g_udma_calls = 0u;
        int rc1 = q4_engine_lm_head_ex2(&fx.ctx, X, 3u, Q4_STEP_FLAG_GREEDY_ARGMAX,
                                        NULL, am_1024, av_1024, NULL, NULL, NULL, 0);
        uint32_t u1 = g_udma_calls;
        g_udma_calls = 0u;
        int rc2 = q4_engine_lm_head_ex2(&fx.ctx, X, 3u,
                                        Q4_STEP_FLAG_GREEDY_ARGMAX | Q4_STEP_FLAG_VERIFY_NOMUT,
                                        NULL, am_ad, av_ad, NULL, NULL, NULL, 0);
        uint32_t u2 = g_udma_calls;
        int div = 0;
        for (uint32_t r = 0u; r < 3u; ++r) {
            if (am_ad[r] != am_1024[r] || av_ad[r] != av_1024[r]) div++;
        }
        int ok = (rc1 == Q4_OK && rc2 == Q4_OK && div == 0);
#ifdef __hexagon__
        if (!(u2 > u1)) ok = 0;
#endif
        if (!ok) fails++;
        printf("  [%s] 3B Close Runner-Up + Exact Tie Fallback: div=%d udma_base=%lu udma_adapt_with_fb=%lu\n",
               ok ? "PASS" : "FAIL", div, (unsigned long)u1, (unsigned long)u2);
    }

    /* 3C. Adversarial rank-outside-256 winner (s_w2(u_star) suppressed into rank ~300..900,
     *     while exact W_full score of u_star wins; raw top_m=256 misses it, adaptive catches & recovers!) */
    {
        const uint32_t u_star = 1777u;
        q4_dequant_row_ref(Q4_QT_HVX_W6_G64, Q4_LAYOUT_HVX_TILE32, 0u, 7,
                           fx.w_full_buf, NULL, u_star, K, row_a);
        /* Query aligned with u_star: exact W_full logit wins clearly; suppressing W2 scale moves u_star into S_1024\S_256. */
        g_rng = 0x3C3C3C3Cu;
        for (uint32_t k = 0u; k < K; ++k) X[k] = 2.0f * row_a[k] + rand_f(0.05f);

        /* Sweep W2 alpha_f16[u_star] suppression factor until u_star genuinely sits in S_1024 \ S_256. */
        static const float suppress_facs[] = { 0.03f, 0.02f, 0.015f, 0.01f, 0.005f, 0.002f };
        uint16_t *alpha_f16 = (uint16_t *)(fx.w2_buf + q4_w2_lmhead_scales_off(V, K));
        const uint16_t saved_a = alpha_f16[u_star];
        const float    orig_a  = q4_w2_f16_to_f32_bits(saved_a);

        uint32_t am_raw256 = 0u, am_1024 = 0u, am_adapt = 0u;
        float    av_1024 = 0.0f, av_adapt = 0.0f;
        float    used_fac = 0.0f;
        int      rc0 = Q4_OK, rc1 = Q4_OK, rc2 = Q4_OK;
        for (size_t fi = 0u; fi < sizeof(suppress_facs) / sizeof(suppress_facs[0]); ++fi) {
            used_fac = suppress_facs[fi];
            alpha_f16[u_star] = q4_w2_f32_to_f16_bits(orig_a * used_fac);
            rc0 = q4_lm_head_shortlist_w2_batch_f32_v(&fx.ctx,
                      &fx.ctx.global_t[Q4_TID_OUTPUT_LM_HEAD],
                      &fx.ctx.global_t[Q4_TID_LM_HEAD_2BIT],
                      X, 1u, Q4_STEP_FLAG_GREEDY_ARGMAX, 256u,
                      NULL, NULL, NULL, &am_raw256, NULL, 0u, 0u, NULL, 0u);
            rc1 = q4_engine_lm_head_ex2(&fx.ctx, X, 1u, Q4_STEP_FLAG_GREEDY_ARGMAX,
                                        NULL, &am_1024, &av_1024, NULL, NULL, NULL, 0);
            if (rc0 == Q4_OK && rc1 == Q4_OK && am_raw256 != u_star && am_1024 == u_star) {
                break;
            }
        }
        rc2 = q4_engine_lm_head_ex2(&fx.ctx, X, 1u,
                                    Q4_STEP_FLAG_GREEDY_ARGMAX | Q4_STEP_FLAG_VERIFY_NOMUT,
                                    NULL, &am_adapt, &av_adapt, NULL, NULL, NULL, 0);
        alpha_f16[u_star] = saved_a;

        int ok = (rc0 == Q4_OK && rc1 == Q4_OK && rc2 == Q4_OK &&
                  am_1024 == u_star && am_raw256 != u_star &&
                  am_adapt == am_1024 && av_adapt == av_1024);
        if (!ok) fails++;
        printf("  [%s] 3C Adversarial Rank>256 Winner Recovery (fac=%.3f): raw256=%lu 1024=%lu adapt=%lu (expected=%lu)\n",
               ok ? "PASS" : "FAIL", used_fac, (unsigned long)am_raw256, (unsigned long)am_1024,
               (unsigned long)am_adapt, (unsigned long)u_star);
    }

    /* 3D. Non-greedy T>0 (GREEDY_ARGMAX unset, logits_out != NULL) + top16_ids_out != NULL bypass */
    {
        q4_dequant_row_ref(Q4_QT_HVX_W6_G64, Q4_LAYOUT_HVX_TILE32, 0u, 7,
                           fx.w_full_buf, NULL, 19u, K, row_a);
        for (uint32_t k = 0u; k < K; ++k) X[k] = 10.0f * row_a[k];
        float *logits = (float *)xmemalign(128u, (size_t)V * sizeof(float));
        uint32_t am_tpos = 0u, am_t16 = 0u, t16i[16] = {0};
        float    t16v[16] = {0};
        /* T > 0 stochastic verify: VERIFY_NOMUT set, GREEDY_ARGMAX unset, logits_out != NULL */
        int rc_tpos = q4_engine_lm_head_ex2(&fx.ctx, X, 1u, Q4_STEP_FLAG_VERIFY_NOMUT,
                                            logits, &am_tpos, NULL, NULL, NULL, NULL, 0);
        /* top16_ids_out != NULL must also bypass adaptive 256 and fill all 16 valid entries */
        int rc_t16  = q4_engine_lm_head_ex2(&fx.ctx, X, 1u,
                                            Q4_STEP_FLAG_GREEDY_ARGMAX | Q4_STEP_FLAG_VERIFY_NOMUT,
                                            NULL, &am_t16, NULL, t16i, t16v, NULL, 0);
        int ok = (rc_tpos == Q4_OK && rc_t16 == Q4_OK &&
                  am_tpos == 19u && am_t16 == 19u && t16i[0] == 19u && isfinite(logits[19]));
        if (!ok) fails++;
        printf("  [%s] 3D Non-Greedy T>0 & Top-16 Bypass: am_tpos=%lu am_t16=%lu t16[0]=%lu\n",
               ok ? "PASS" : "FAIL", (unsigned long)am_tpos, (unsigned long)am_t16, (unsigned long)t16i[0]);
        free(logits);
    }

    /* 3E. Grammar Mask pos0_only=1 + Compacted Fallback Safety (row 0 accepts 256, row 1 falls back!) */
    {
        uint64_t gmask[32]; /* 32 * 64 = 2048 tokens */
        memset(gmask, 0, sizeof(gmask));
        gmask[0] = ~0ULL; /* Only tokens [0..63] allowed on pos 0! */

        /* Row 0: peaked at 37 (inside [0..63]) -> accepts top_m=256 */
        q4_dequant_row_ref(Q4_QT_HVX_W6_G64, Q4_LAYOUT_HVX_TILE32, 0u, 7,
                           fx.w_full_buf, NULL, 37u, K, row_a);
        for (uint32_t k = 0u; k < K; ++k) X[0u * K + k] = 12.0f * row_a[k];

        /* Row 1: close runner-up between 1500 & 1993 (both OUTSIDE [0..63]!) -> triggers fallback! */
        q4_dequant_row_ref(Q4_QT_HVX_W6_G64, Q4_LAYOUT_HVX_TILE32, 0u, 7,
                           fx.w_full_buf, NULL, 1500u, K, row_a);
        q4_dequant_row_ref(Q4_QT_HVX_W6_G64, Q4_LAYOUT_HVX_TILE32, 0u, 7,
                           fx.w_full_buf, NULL, 1993u, K, row_b);
        for (uint32_t k = 0u; k < K; ++k) X[1u * K + k] = 6.02f * row_a[k] + 6.00f * row_b[k];

        fx.ctx.active_grammar_mask           = gmask;
        fx.ctx.active_grammar_mask_pos0_only = 1u;
        uint32_t am_1024[2] = {0}, am_ad[2] = {0};
        int rc1 = q4_engine_lm_head_ex2(&fx.ctx, X, 2u, Q4_STEP_FLAG_GREEDY_ARGMAX,
                                        NULL, am_1024, NULL, NULL, NULL, NULL, 0);
        int rc2 = q4_engine_lm_head_ex2(&fx.ctx, X, 2u,
                                        Q4_STEP_FLAG_GREEDY_ARGMAX | Q4_STEP_FLAG_VERIFY_NOMUT,
                                        NULL, am_ad, NULL, NULL, NULL, NULL, 0);
        fx.ctx.active_grammar_mask           = NULL;
        fx.ctx.active_grammar_mask_pos0_only = 0u;

        int ok = (rc1 == Q4_OK && rc2 == Q4_OK &&
                  am_ad[0] == 37u && am_ad[0] == am_1024[0] &&
                  am_ad[1] == am_1024[1] && am_ad[1] >= 64u);
        if (!ok) fails++;
        printf("  [%s] 3E Grammar pos0_only Compacted Fallback: row0=%lu (exp=37) row1=%lu (1024=%lu)\n",
               ok ? "PASS" : "FAIL", (unsigned long)am_ad[0], (unsigned long)am_ad[1], (unsigned long)am_1024[1]);
    }

    free(X); free(row_a); free(row_b);
    w2_fixture_destroy(&fx);
    return fails;
}

static int run_iso_dflash2_shrink(const char *tag, uint32_t ndraft) {
    df_gu64_fixture_t fx;
    df_fixture_init(&fx, 6144u, Q4_QT_HVX_W4_G64, 64u, 1);
    df_fixture_set_mode(&fx, 1);

    const uint32_t B = ndraft + 1u;
    float *blk_e  = (float *)xmemalign(128u, (size_t)B * 2048u * sizeof(float));
    float *fn_out = (float *)xmemalign(128u, (size_t)B * 2048u * sizeof(float));
    g_rng = 0x55AA1234u + B;
    for (size_t i = 0u; i < (size_t)B * 2048u; ++i) blk_e[i] = rand_f(0.6f);

    q4_cmd_t cmd;
    q4_cpl_t cpl;
    memset(&cmd, 0, sizeof(cmd));
    memset(&cpl, 0, sizeof(cpl));
    cmd.draft_steps      = ndraft;
    cmd.anchor_token_id  = 1u;
    cmd.flags            = Q4_STEP_FLAG_HAS_EMBD_IN;
    cmd.accel_mask       = Q4_ACCEL_GPU_LM_HEAD;
    cmd.embd_in_vaddr    = (uint64_t)(uintptr_t)blk_e;
    cmd.hidden_out_vaddr = (uint64_t)(uintptr_t)fn_out;
    cmd.arg[7]           = Q4_DF2_ARG7_SHRINK_B;

    if (q4_spec_dflash2_draft(&fx.ctx, &cmd, &cpl) != Q4_OK) {
        fprintf(stderr, "FATAL: warmup failed in %s\n", tag);
        exit(5);
    }
    g_udma_calls = 0u;
    memset(&cpl, 0, sizeof(cpl));
    unsigned long long c0 = read_sim_pcycles();
    int rc = q4_spec_dflash2_draft(&fx.ctx, &cmd, &cpl);
    unsigned long long pcyc = read_sim_pcycles() - c0;
    uint32_t cs = fnv1a_bytes(fn_out, (size_t)B * 2048u * sizeof(float));
    printf("ISO %-16s (N=6144 K=2048 fwht=64 B=%u shrink_b=1): rc=%d pcyc=%llu udma=%lu csum=0x%08lx\n",
           tag, (unsigned)B, rc, pcyc, (unsigned long)g_udma_calls, (unsigned long)cs);

    free(blk_e); free(fn_out);
    df_fixture_destroy(&fx);
    return (rc == Q4_OK) ? 0 : 1;
}

static int test_part4_df2_opt_and_prof_split(void) {
    int fails = 0;
    printf("\n=== PART 4: DFlash2 Ingest Zero-Alloc + SHRINK_B + Commit/Draft Profiler Split ===\n");

    df_gu64_fixture_t fx;
    df_fixture_init(&fx, 512u, Q4_QT_HVX_W4_G64, 64u, 1);
    df_fixture_set_mode(&fx, 1);

    /* Attach DF_FC [2048 x 10240] W4_G64 TILE32 (fwht=64) for ingest testing */
    const size_t fc_bytes = (size_t)(2048u >> 5) * q4_tile32_bytes(Q4_QT_HVX_W4_G64, 10240u);
    fx.w_fc = (uint8_t *)xmemalign(128u, fc_bytes);
    g_rng = 0x4A112233u;
    fill_t32_fast_pattern(fx.w_fc, Q4_QT_HVX_W4_G64, 2048u, 10240u, 0.35f);
    fx.ctx.df_global_t[Q4_TID_DF_FC - 100u] = (q4_tensor_view_t){
        .data = fx.w_fc, .desc = &fx.td[0], .k_cols = 10240u, .n_rows = 2048u,
        .flags = Q4_TFLAG_FWHT_SIGNS, .fwht_seed = Q4_FWHT_SEED_CANONICAL,
        .qtype = Q4_QT_HVX_W4_G64, .fwht_block_size = 64u,
        .layout_mode = Q4_LAYOUT_HVX_TILE32, .scale_exp_bias = 7
    };

    /* 4A. Ingest zero-alloc arena reuse + hoisted RoPE + parallel KV store + dup-slot guard */
    {
#ifdef __hexagon__
        const uint32_t n_toks = 2u;
#else
        const uint32_t n_toks = 4u;
#endif
        const uint32_t pos_a[4] = { 10u, 11u, 12u, 13u };
        float *taps = (float *)xmemalign(128u, (size_t)n_toks * 10240u * sizeof(float));
        g_rng = 0x4A998877u;
        for (size_t i = 0u; i < (size_t)n_toks * 10240u; ++i) taps[i] = rand_f(0.5f);

        const size_t ring_elems = (size_t)2u * Q4_DF_RING_SIZE * Q4_DF_HEADS_KV * Q4_DF_HEAD_DIM;
        uint16_t *ring_ref = (uint16_t *)xmemalign(128u, ring_elems * sizeof(uint16_t));
        memset(fx.df_kv_ring, 0, ring_elems * sizeof(uint16_t));
        int rc_ref = q4_spec_dflash2_ingest_ref(&fx.ctx, taps, pos_a, n_toks, Q4_STEP_FLAG_REF_C_KERNELS);
        memcpy(ring_ref, fx.df_kv_ring, ring_elems * sizeof(uint16_t));
        float *arena_p1 = fx.ctx.buf_df_arena;

        memset(fx.df_kv_ring, 0, ring_elems * sizeof(uint16_t));
        fx.state.df_ctx_len = 0u;
        int rc_opt = q4_spec_dflash2_ingest_ref(&fx.ctx, taps, pos_a, n_toks, 0u);
        float *arena_p2 = fx.ctx.buf_df_arena;

        float *v_ref = (float *)xmemalign(128u, (size_t)n_toks * 512u * sizeof(float));
        float *v_opt = (float *)xmemalign(128u, (size_t)n_toks * 512u * sizeof(float));
        size_t oidx = 0u;
        for (uint32_t r = 0u; r < n_toks; ++r) {
            const uint32_t slot = pos_a[r] % Q4_DF_RING_SIZE;
            for (uint32_t kv = 0u; kv < 2u; ++kv) {
                for (uint32_t kh = 0u; kh < Q4_DF_HEADS_KV; ++kh) {
                    const size_t off = (((size_t)kv * Q4_DF_RING_SIZE + slot) * Q4_DF_HEADS_KV + kh) * 128u;
                    for (uint32_t d = 0u; d < 128u; ++d) {
                        v_ref[oidx] = q4_f16_to_f32_bits(ring_ref[off + d]);
                        v_opt[oidx] = q4_f16_to_f32_bits(fx.df_kv_ring[off + d]);
                        oidx++;
                    }
                }
            }
        }
        float ma = 0.0f; int nn = 0;
        double cs = vec_cosine(v_opt, v_ref, oidx, &ma, &nn);

        /* Duplicate ring-slot race-guard check (pos 20 & 20 + Q4_DF_RING_SIZE map to slot 20). */
        const uint32_t pos_dup[2] = { 20u, 20u + Q4_DF_RING_SIZE };
        int rc_dup = q4_spec_dflash2_ingest_ref(&fx.ctx, taps, pos_dup, 2u, 0u);
        const uint64_t exp_dup_tag = ((uint64_t)fx.state.df_epoch << 32) | (uint64_t)(20u + Q4_DF_RING_SIZE);
        int ok = (rc_ref == Q4_OK && rc_opt == Q4_OK && rc_dup == Q4_OK &&
                  arena_p1 != NULL && arena_p2 == arena_p1 &&
                  nn == 0 && cs >= 0.9999 &&
                  fx.ctx.df_ring_tags[20u] == exp_dup_tag &&
                  fx.state.df_ctx_len == (20u + Q4_DF_RING_SIZE + 1u));
#ifndef __hexagon__
        if (ma != 0.0f) ok = 0;
#endif
        if (!ok) fails++;
        printf("  [%s] 4A Ingest Zero-Alloc+HoistedRoPE+DupSlot: cos=%.7f max_abs=%.3e arena_reused=%d dup_tag_ok=%d\n",
               ok ? "PASS" : "FAIL", cs, ma,
               (arena_p1 != NULL && arena_p2 == arena_p1) ? 1 : 0,
               (fx.ctx.df_ring_tags[20u] == exp_dup_tag) ? 1 : 0);
        free(taps); free(ring_ref); free(v_ref); free(v_opt);
    }

    /* 4B. Q4_DF2_ARG7_SHRINK_B: default OFF bit-exact B=8; opt-in B=4 (ndraft=3) & B=2 (ndraft=1) parity */
    {
        float *blk8  = (float *)xmemalign(128u, 8u * 2048u * sizeof(float));
        float *fn_a  = (float *)xmemalign(128u, 8u * 2048u * sizeof(float));
        float *fn_b  = (float *)xmemalign(128u, 8u * 2048u * sizeof(float));
        float *fn_r  = (float *)xmemalign(128u, 8u * 2048u * sizeof(float));
        g_rng = 0x4B556677u;
        for (size_t i = 0u; i < 8u * 2048u; ++i) blk8[i] = rand_f(0.5f);

        /* Default OFF (arg[7] = 0): ndraft=3 must keep exact B=8 bit-for-bit! */
        q4_cmd_t cmd;
        q4_cpl_t cpl;
        memset(&cmd, 0, sizeof(cmd));
        memset(&cpl, 0, sizeof(cpl));
        cmd.draft_steps      = 3u;
        cmd.anchor_token_id  = 1u;
        cmd.flags            = Q4_STEP_FLAG_HAS_EMBD_IN;
        cmd.accel_mask       = Q4_ACCEL_GPU_LM_HEAD;
        cmd.embd_in_vaddr    = (uint64_t)(uintptr_t)blk8;
        cmd.hidden_out_vaddr = (uint64_t)(uintptr_t)fn_a;
        int rc0 = q4_spec_dflash2_draft(&fx.ctx, &cmd, &cpl);
        int rc1 = q4_spec_dflash2_block_ref_ex2(&fx.ctx, blk8, 0u, 1u, 3u, Q4_STEP_FLAG_HAS_EMBD_IN,
                                                fn_b, NULL, NULL, NULL, NULL, NULL);
        const int def_exact = (rc0 == Q4_OK && rc1 == Q4_OK &&
                               memcmp(fn_a, fn_b, 8u * 2048u * sizeof(float)) == 0);

        /* Opt-in SHRINK_B: ndraft=3 -> B=4, ndraft=1 -> B=2 */
        int sh_ok = 1;
        const uint32_t test_nd[2] = { 3u, 1u };
        double sh_cos[2] = { 0.0, 0.0 };
        for (int ti = 0; ti < 2; ++ti) {
            const uint32_t nd = test_nd[ti];
            const uint32_t B  = nd + 1u;
            memset(&cmd, 0, sizeof(cmd));
            memset(&cpl, 0, sizeof(cpl));
            cmd.draft_steps      = nd;
            cmd.anchor_token_id  = 1u;
            cmd.flags            = Q4_STEP_FLAG_HAS_EMBD_IN;
            cmd.accel_mask       = Q4_ACCEL_GPU_LM_HEAD;
            cmd.embd_in_vaddr    = (uint64_t)(uintptr_t)blk8;
            cmd.hidden_out_vaddr = (uint64_t)(uintptr_t)fn_a;
            cmd.arg[7]           = Q4_DF2_ARG7_SHRINK_B;
            int rch = q4_spec_dflash2_draft(&fx.ctx, &cmd, &cpl);

            cmd.flags           |= Q4_STEP_FLAG_REF_C_KERNELS;
            cmd.hidden_out_vaddr = (uint64_t)(uintptr_t)fn_r;
            int rcr = q4_spec_dflash2_draft(&fx.ctx, &cmd, &cpl);

            float ma = 0.0f; int nn = 0;
            sh_cos[ti] = vec_cosine(fn_a, fn_r, (size_t)B * 2048u, &ma, &nn);
            if (rch != Q4_OK || rcr != Q4_OK || nn != 0 || sh_cos[ti] < 0.9999) sh_ok = 0;
        }
        int ok = (def_exact && sh_ok);
        if (!ok) fails++;
        printf("  [%s] 4B SHRINK_B DefaultB8Exact=%d B4_cos=%.6f B2_cos=%.6f\n",
               ok ? "PASS" : "FAIL", def_exact, sh_cos[0], sh_cos[1]);
        free(blk8); free(fn_a); free(fn_b); free(fn_r);
    }

    /* 4C. q4_engine_spec_commit_and_draft profiler split (commit -> gdn_pcycles, draft -> dflash2_pcycles) */
    {
        float *emb_a  = (float *)xmemalign(128u, 2048u * sizeof(float));
        float *emb_m  = (float *)xmemalign(128u, 2048u * sizeof(float));
        float *fn_out = (float *)xmemalign(128u, 4u * 2048u * sizeof(float));
        g_rng = 0x4C113355u;
        for (uint32_t i = 0u; i < 2048u; ++i) {
            emb_a[i] = rand_f(0.4f);
            emb_m[i] = rand_f(0.4f);
        }

        /* Case 1: draft_steps=0 (commit-only exit) */
        fx.ctx.shadow.active    = 1;
        fx.ctx.shadow.batch_k   = 4u;
        fx.ctx.shadow.pos_start = 0u;
        fx.ctx.shadow.is_tree   = 0;
        q4_cmd_t cmd;
        q4_cpl_t cpl0, cpl1;
        memset(&cmd, 0, sizeof(cmd));
        memset(&cpl0, 0, sizeof(cpl0));
        cmd.n_keep      = 0u;
        cmd.draft_steps = 0u;
        int rc_c0 = q4_engine_spec_commit_and_draft(&fx.ctx, &cmd, &cpl0);

        /* Case 2: commit + SHRINK_B B=4 draft exit */
        fx.ctx.shadow.active    = 1;
        fx.ctx.shadow.batch_k   = 4u;
        fx.ctx.shadow.pos_start = 0u;
        fx.ctx.shadow.is_tree   = 0;
        memset(&cmd, 0, sizeof(cmd));
        memset(&cpl1, 0, sizeof(cpl1));
        cmd.n_keep           = 0u;
        cmd.draft_steps      = 3u;
        cmd.anchor_token_id  = 1u;
        cmd.accel_mask       = Q4_ACCEL_GPU_LM_HEAD;
        cmd.embd_in_vaddr    = (uint64_t)(uintptr_t)emb_a;
        cmd.arg[1]           = (uint64_t)(uintptr_t)emb_m;
        cmd.hidden_out_vaddr = (uint64_t)(uintptr_t)fn_out;
        cmd.arg[7]           = Q4_DF2_ARG7_SHRINK_B;
        const uint64_t upc_before = q4_read_pcycles();
        int rc_c1 = q4_engine_spec_commit_and_draft(&fx.ctx, &cmd, &cpl1);
        const uint64_t upc_after  = q4_read_pcycles();

        int ok = (rc_c0 == Q4_OK && rc_c1 == Q4_OK && cpl1.n_out == 3u);
        if (upc_after > upc_before) {
            if (cpl0.prof.gdn_rec_pcycles == 0ULL || cpl1.prof.gdn_rec_pcycles == 0ULL ||
                cpl1.prof.dflash2_pcycles == 0ULL ||
                !(cpl1.prof.dflash2_pcycles > cpl0.prof.dflash2_pcycles)) {
                ok = 0;
            }
        }
        if (!ok) fails++;
        printf("  [%s] 4C Commit+Draft ProfSplit: rc=(%d,%d) upc_live=%d c0(gdn=%llu df2=%llu) c1(gdn=%llu df2=%llu)\n",
               ok ? "PASS" : "FAIL", rc_c0, rc_c1, (upc_after > upc_before) ? 1 : 0,
               (unsigned long long)cpl0.prof.gdn_rec_pcycles, (unsigned long long)cpl0.prof.dflash2_pcycles,
               (unsigned long long)cpl1.prof.gdn_rec_pcycles, (unsigned long long)cpl1.prof.dflash2_pcycles);
        free(emb_a); free(emb_m); free(fn_out);
    }

    free(fx.w_fc);
    df_fixture_destroy(&fx);
    return fails;
}

int main(int argc, char **argv) {
    const char *mode = (argc >= 2 && argv[1]) ? argv[1] : "all";
#ifdef __hexagon__
    if (strcmp(mode, "iso_t4") == 0)          return run_iso_fitq_unpack("fitq_t4_crot", FITQ_CODE_T4);
    if (strcmp(mode, "iso_t2") == 0)          return run_iso_fitq_unpack("fitq_t2_crot", FITQ_CODE_T2);
    if (strcmp(mode, "iso_t2p5") == 0)        return run_iso_fitq_unpack("fitq_t2p5_cr", FITQ_CODE_T2P5);
    if (strcmp(mode, "iso_t3") == 0)          return run_iso_fitq_unpack("fitq_t3_crot", FITQ_CODE_T3);
    if (strcmp(mode, "iso_stream") == 0)      return run_iso_stream_read();
    if (strcmp(mode, "iso_ln4") == 0)         return run_iso_layernorm4();
#endif
    if (strcmp(mode, "iso_df_std_m8") == 0)   return run_iso_dflash2("df_std_m8",   8u, 0);
    if (strcmp(mode, "iso_df_il64_m8") == 0)  return run_iso_dflash2("df_il64_m8",  8u, 1);
    if (strcmp(mode, "iso_df_il64_m4") == 0)  return run_iso_dflash2_shrink("df_il64_m4", 3u);
    if (strcmp(mode, "iso_df_il64_m2") == 0)  return run_iso_dflash2_shrink("df_il64_m2", 1u);
    if (strcmp(mode, "iso_df_std_m16") == 0)  return run_iso_dflash2("df_std_m16", 16u, 0);
    if (strcmp(mode, "iso_df_il64_m16") == 0) return run_iso_dflash2("df_il64_m16", 16u, 1);
    if (strcmp(mode, "iso_w2_1024") == 0)     return run_iso_w2_verify("w2_top1024", 0);
    if (strcmp(mode, "iso_w2_256") == 0)      return run_iso_w2_verify("w2_adapt256", 1);

    int fails = 0;
#ifdef __hexagon__
    fails += test_part1_zero_l2fetch_parity();
#endif
    fails += test_part2_dflash2_etn2_parity();
    fails += test_part3_adaptive_w2_verify();
    fails += test_part4_df2_opt_and_prof_split();
    printf("\n=== TEST_V41_DFLASH_W2_L2F_SIM SUMMARY: fails=%d (%s) ===\n",
           fails, fails == 0 ? "ALL_PASS" : "FAIL");
    return (fails == 0) ? 0 : 1;
}
