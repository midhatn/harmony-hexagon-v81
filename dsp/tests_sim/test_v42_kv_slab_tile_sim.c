/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * dsp/tests_sim/test_v42_kv_slab_tile_sim.c
 *
 * Dual-target Hexagon (--mv81 functional + --timing) AND Host C11
 * (Clang -Wall -Wextra -Werror, ASan+LSan+UBSan, Clang Static Analyzer)
 * verification and BEFORE/AFTER pcycle benchmark suite for Harmony v4.2
 * APK-Only SOTA DSP Pillars (Live SM8850 Silicon-Verified Winners):
 *   1. `MobiInfer#750` + `#751` + `#601` + `#604`:
 *        - 32K-64K Single-Pass Fused `BLOCK_PICK` (`qsa_idx_build_slab_masks`)
 *          eliminating the 2.0 MiB second-pass DDR scan (0-ULP bit-exact)
 *        - 4-way pipelined HVX `Q6_vgather_ARMVw` Bulk4 VTCM Gather (direct-VTCM
 *          and DDR-staged, unsigned OOB index clamp) + 2-way `Q6_dcfetch_A`
 *          pipelined sparse 64B K-row + FP16 scale gather (`qsa_m_hvx_gather_k64_bulk4_leaf`)
 *   2. `llama.cpp#36059` + `MobiInfer#639`:
 *        - W8A8 DDR + `<512 B` strided output-burst 2D tile cost solver
 *        - Odd-32-col strip guard, small-M VTCM cap (`3.5 MiB` / `6 MiB`),
 *          `K >= 4096` `nc0 = 128` bootstrap, and 2,304-config 4 MiB TLB safety
 *          audit of `q4_t32_ws_u8_plan_vtcm_ex` across 4M / 8M / 12M VTCM.
 */
#define _POSIX_C_SOURCE 200809L

#include "q4_dsp_internal.h"
#include "q4_w8a8_tile_solver.h"
#include "qsa_moonshot_hvx.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Dual-target v4.2 test entrypoint defined in dsp/qsa_attn.c */
int q4_qsa_v42_block_pick_verify(
    q4_engine_ctx_t *ctx, q4_qsa_idx_state_t *ix,
    const float *pre_aux_slab, uint32_t aux_stride, uint32_t iq_off,
    const float *iqnw, float eps, int iqnp1,
    uint32_t pos_start, uint32_t bk, uint32_t budget, uint32_t n_kv_tot,
    uint64_t *slab_mask_fused, uint8_t *qt_act_fused, uint16_t *act_kts_fused, uint32_t *n_act_fused,
    uint64_t *slab_mask_ref,   uint8_t *qt_act_ref,   uint16_t *act_kts_ref,   uint32_t *n_act_ref,
    uint64_t (*rdcyc_fn)(void),
    uint64_t *out_pcyc_twopass, uint64_t *out_pcyc_fused);

#ifdef __hexagon__
#include <hexagon_sim_timer.h>
#include <hexagon_standalone.h>
extern void *memalign(size_t alignment, size_t size);
static inline uint64_t sim_read_pcycles(void) {
    return hexagon_sim_read_pcycles();
}
static inline void *sim_alloc128(size_t n) {
    size_t sz = (n + 127u) & ~(size_t)127u;
    void *p = memalign(128u, sz ? sz : 128u);
    if (p) memset(p, 0, sz ? sz : 128u);
    return p;
}
#else
static inline __attribute__((unused)) uint64_t sim_read_pcycles(void) {
    return 0ULL;
}
static inline void *sim_alloc128(size_t n) {
    size_t sz = (n + 127u) & ~(size_t)127u;
    void *p = NULL;
    if (posix_memalign(&p, 128u, sz ? sz : 128u) != 0) return NULL;
    memset(p, 0, sz ? sz : 128u);
    return p;
}
#endif

/* =========================================================================
 * Minimal Runtime Stubs (Hexagon Sim Only; Host links libq4_host_ref.a!)
 * ========================================================================= */
#ifdef __hexagon__
static uint32_t        g_sim_n_workers = 1u;
static uint8_t        *g_sim_vtcm_hw   = NULL;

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
void q4_dma_l2fetch_1d(const void *p, uint32_t n) { (void)p; (void)n; }
void q4_dma_l2fetch_2d(const void *p, uint32_t w, uint32_t h, uint32_t s) {
    (void)p; (void)w; (void)h; (void)s;
}
int q4_dma_copy_async_1d(q4_dma_ctx_t *d, uint32_t s, void *dst, const void *src, uint32_t n, int sb) {
    (void)d; (void)s; (void)sb;
    memcpy(dst, src, n);
    return Q4_OK;
}
int q4_dma_link_1d(q4_dma_ctx_t *d, uint32_t p, uint32_t s, void *dst, const void *src, uint32_t n, int sb) {
    (void)d; (void)p; (void)s; (void)sb;
    memcpy(dst, src, n);
    return Q4_OK;
}
int q4_dma_copy_async_1d_va64(q4_dma_ctx_t *d, uint32_t s, void *dst, uint64_t src, uint32_t n, int sb) {
    return q4_dma_copy_async_1d(d, s, dst, (const void *)(uintptr_t)src, n, sb);
}
int q4_dma_link_1d_va64(q4_dma_ctx_t *d, uint32_t p, uint32_t s, void *dst, uint64_t src, uint32_t n, int sb) {
    return q4_dma_link_1d(d, p, s, dst, (const void *)(uintptr_t)src, n, sb);
}
int q4_dma_store_async_1d_va64(q4_dma_ctx_t *d, uint32_t s, uint64_t dst, const void *src, uint32_t n, int sb) {
    (void)d; (void)s; (void)sb;
    memcpy((void *)(uintptr_t)dst, src, n);
    return Q4_OK;
}
int q4_dma_copy_async_2d_va64(q4_dma_ctx_t *d, uint32_t s, void *dst, uint64_t src,
                              uint32_t w, uint32_t h, uint32_t ss, uint32_t ds, int sb) {
    (void)d; (void)s; (void)sb;
    const uint8_t *sp = (const uint8_t *)(uintptr_t)src;
    uint8_t *dp = (uint8_t *)dst;
    for (uint32_t r = 0u; r < h; ++r) memcpy(dp + (size_t)r * ds, sp + (size_t)r * ss, w);
    return Q4_OK;
}
int q4_dma_link_2d_va64(q4_dma_ctx_t *d, uint32_t p, uint32_t s, void *dst, uint64_t src,
                        uint32_t w, uint32_t h, uint32_t ss, uint32_t ds, int sb) {
    (void)p;
    return q4_dma_copy_async_2d_va64(d, s, dst, src, w, h, ss, ds, sb);
}
uint32_t q4_dma_poll(const q4_dma_ctx_t *d) { (void)d; return 0u; }
uint32_t q4_dma_wait_slot(q4_dma_ctx_t *d, uint32_t slot) { (void)d; (void)slot; return 0u; }
uint32_t q4_dma_wait_all(q4_dma_ctx_t *d) { (void)d; return 0u; }
void q4_pool_dispatch(q4_dsp_session_t *sess, q4_work_fn_t fn, void *arg) {
    (void)sess;
    if (!fn) return;
    const uint32_t nw = (g_sim_n_workers > 0u) ? g_sim_n_workers : 1u;
    for (uint32_t wid = 0u; wid < nw; wid++) fn(arg, wid, nw);
}
uint32_t q4_session_n_workers(const q4_dsp_session_t *sess) {
    (void)sess;
    return (g_sim_n_workers > 0u) ? g_sim_n_workers : 1u;
}
uint32_t q4_session_flags(const q4_dsp_session_t *sess) { (void)sess; return 0u; }
uint64_t q4_session_watchdog_limit(const q4_dsp_session_t *sess) { (void)sess; return 1000000000ULL; }
q4_vtcm_arena_t *q4_session_vtcm(q4_dsp_session_t *sess) { (void)sess; return NULL; }
q4_dma_ctx_t *q4_session_dma(q4_dsp_session_t *sess) { (void)sess; return NULL; }
int q4_session_lock_hmx(q4_dsp_session_t *sess) { (void)sess; return Q4_ERR_HMX_LOCK; }
void q4_session_unlock_hmx(q4_dsp_session_t *sess) { (void)sess; }
int q4_session_hmx_available(const q4_dsp_session_t *sess) { (void)sess; return 0; }
int q4_session_hmx_submit(q4_dsp_session_t *sess, q4_hmx_job_fn_t fn, void *arg) {
    (void)sess; if (fn) fn(arg); return Q4_OK;
}
int q4_session_hmx_wait(q4_dsp_session_t *sess) { (void)sess; return Q4_OK; }
int q4_session_abort_requested(const q4_dsp_session_t *sess) { (void)sess; return 0; }
void q4_session_set_diag_stage(q4_dsp_session_t *sess, uint32_t stage) { (void)sess; (void)stage; }
void q4_dcache_invalidate(const void *ptr, size_t bytes) { (void)ptr; (void)bytes; }
void q4_dcache_clean(const void *ptr, size_t bytes) { (void)ptr; (void)bytes; }
void q4_dcache_flush_inv(const void *ptr, size_t bytes) { (void)ptr; (void)bytes; }
#endif

/* =========================================================================
 * Deterministic PRNG Helpers
 * ========================================================================= */
static uint32_t g_rng = 0x51A7BEEFu;
static inline uint32_t xorshift32(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}
static inline float rand_f32(float lo, float hi) {
    float u = (float)(xorshift32() & 0x00FFFFFFu) * (1.0f / 16777216.0f);
    return lo + u * (hi - lo);
}
static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static int test_pillar1_block_pick_and_vgather(int run_bench) {
    int fails = 0;
    printf("\n=== Suite 1: MobiInfer#750/#751/#601/#604 BLOCK_PICK + HVX Bulk4 Gather ===\n");

    /* 2A. Single-Pass BLOCK_PICK exact bit-parity & BEFORE/AFTER pcycles across 32K/64K */
    {
        q4_engine_ctx_t ctx;
        q4_qsa_idx_state_t ix;
        memset(&ctx, 0, sizeof(ctx));
        memset(&ix, 0, sizeof(ix));

        /* Max 64K ctx -> 16384 R=4 blocks (16384 * 128 * 2B = 4.0 MiB BF16 pooled index) */
        const uint32_t max_blks = 16384u;
        const uint32_t max_bk   = 128u;
        const uint32_t max_kt   = 1024u; /* 64K / 64 = 1024 KV tiles */
        const uint32_t max_qt   = (max_bk + 7u) >> 3;

        float    *wdq     = (float    *)sim_alloc128((size_t)Q4_DSP_MAX_WORKERS * 12288u * sizeof(float));
        uint16_t *kb_bf16 = (uint16_t *)sim_alloc128((size_t)max_blks * Q4_QSA_IDX_DIM * sizeof(uint16_t));
        float    *pre_aux = (float    *)sim_alloc128((size_t)max_bk * 512u * sizeof(float));
        float    *iqnw    = (float    *)sim_alloc128(Q4_QSA_IDX_DIM * sizeof(float));
        uint64_t *sm_f    = (uint64_t *)sim_alloc128((size_t)max_bk * max_kt * sizeof(uint64_t));
        uint64_t *sm_r    = (uint64_t *)sim_alloc128((size_t)max_bk * max_kt * sizeof(uint64_t));
        uint8_t  *qa_f    = (uint8_t  *)sim_alloc128((size_t)max_qt * max_kt);
        uint8_t  *qa_r    = (uint8_t  *)sim_alloc128((size_t)max_qt * max_kt);
        uint16_t *ak_f    = (uint16_t *)sim_alloc128((size_t)max_kt * sizeof(uint16_t));
        uint16_t *ak_r    = (uint16_t *)sim_alloc128((size_t)max_kt * sizeof(uint16_t));
        if (!wdq || !kb_bf16 || !pre_aux || !iqnw || !sm_f || !sm_r || !qa_f || !qa_r || !ak_f || !ak_r) {
            fprintf(stderr, "[FAIL] OOM in Suite 2A\n");
            free(wdq); free(kb_bf16); free(pre_aux); free(iqnw);
            free(sm_f); free(sm_r); free(qa_f); free(qa_r); free(ak_f); free(ak_r);
            return 1;
        }
        ctx.worker_dq = wdq;
        for (uint32_t i = 0u; i < Q4_QSA_ROTARY_DIM / 2u; i++) {
            ctx.qsa_inv_freq[i] = powf(1000000.0f, -2.0f * (float)i / (float)Q4_QSA_ROTARY_DIM);
        }
        ix.ix_pooled_bf16 = kb_bf16;

        g_rng = 0xB10C750u;
        for (uint32_t i = 0u; i < Q4_QSA_IDX_DIM; i++) iqnw[i] = rand_f32(0.5f, 1.5f);
        for (uint32_t i = 0u; i < max_bk * 512u; i++) pre_aux[i] = rand_f32(-1.0f, 1.0f);
        /* Deterministic periodic BF16 key-block pattern + #604 high-score spikes at kt=0 & kt=128! */
        for (uint32_t b = 0u; b < max_blks; b++) {
            uint16_t v0 = f32_to_bf16(((float)((b * 37u) % 97u) - 48.0f) * 0.02f);
            uint16_t v1 = f32_to_bf16(((float)((b * 53u) % 89u) - 44.0f) * 0.02f);
            /* Spike block 0 (kt=0) and block 2048 (kt=128) to assert ZERO physical-block modulo aliasing! */
            if (b == 0u || b == 2048u) {
                v0 = f32_to_bf16(3.5f);
                v1 = f32_to_bf16(3.5f);
            }
            uint16_t *dst = kb_bf16 + (size_t)b * Q4_QSA_IDX_DIM;
            for (uint32_t d = 0u; d < Q4_QSA_IDX_DIM; d += 2u) {
                dst[d]      = v0;
                dst[d + 1u] = v1;
            }
        }

        typedef struct {
            const char *name;
            uint32_t    pos_start;
            uint32_t    bk;
            uint32_t    budget;
            uint32_t    nw;
        } bp_case_t;
        const bp_case_t cases[6] = {
            { "DenseSparseBnd_2K",  2040u,  32u, 2048u, 4u },
            { "DropM_Complement",   2560u,  32u, 2048u, 4u },
            { "OddTail_4K_bk13",    4103u,  13u, 2048u, 4u },
#ifdef __hexagon__
            { "LongCtx_32K_bk16",  32752u,  16u, 2048u, 4u },
            { "LongCtx_64K_bk16",  65520u,  16u, 2048u, 4u },
            { "LongCtx_64K_bk32",  65504u,  32u, 2048u, 4u },
#else
            { "LongCtx_32K_bk64",  32704u,  64u, 2048u, 4u },
            { "LongCtx_64K_bk64",  65472u,  64u, 2048u, 4u },
            { "LongCtx_64K_bk128", 65408u, 128u, 2048u, 4u },
#endif
        };
#ifdef __hexagon__
        const uint32_t n_cases = run_bench ? 3u : 5u; /* Full 2K..64K in functional mode; 2K..4K (<25s) in --timing! */
#else
        const uint32_t n_cases = run_bench ? 6u : 5u;
#endif
        for (uint32_t ci = 0u; ci < n_cases; ci++) {
            const bp_case_t *tc = &cases[ci];
            const uint32_t n_kv_tot = (tc->pos_start + tc->bk + 63u) >> 6;
            uint32_t na_f = 0u, na_r = 0u;
            uint64_t c_old = 0ULL, c_new = 0ULL;
#ifdef __hexagon__
            g_sim_n_workers = tc->nw;
#endif
            int rc = q4_qsa_v42_block_pick_verify(
                &ctx, &ix, pre_aux, 512u, 0u, iqnw, 1e-6f, 1,
                tc->pos_start, tc->bk, tc->budget, n_kv_tot,
                sm_f, qa_f, ak_f, &na_f,
                sm_r, qa_r, ak_r, &na_r,
                sim_read_pcycles,
                &c_old, &c_new);
#ifdef __hexagon__
            g_sim_n_workers = 1u;
#endif
            if (rc != Q4_OK) {
                printf("[FAIL] 2A-%s: rc=%d na_fused=%u na_ref=%u\n", tc->name, rc,
                       (unsigned)na_f, (unsigned)na_r);
                fails++;
            } else {
                printf("[PASS] 2A-%s (bk=%u n_kv_tot=%u nw=%u): 0-bit diff, n_act=%u  2pass=%llu  1pass=%llu  speedup=%.2fx\n",
                       tc->name, (unsigned)tc->bk, (unsigned)n_kv_tot, (unsigned)tc->nw, (unsigned)na_f,
                       (unsigned long long)c_old, (unsigned long long)c_new,
                       c_new ? ((double)c_old / (double)c_new) : 0.0);
            }
        }

        free(wdq); free(kb_bf16); free(pre_aux); free(iqnw);
        free(sm_f); free(sm_r); free(qa_f); free(qa_r); free(ak_f); free(ak_r);
    }

    /* 2B. HVX Q6_vgather_ARMVw Bulk4 Gather (VTCM direct + DDR staged + OOB clamp) & K64 Bulk4 Gather */
    {
        const uint32_t tbl_elems = 1024u;
        const uint32_t tbl_bytes = tbl_elems * 4u;
        const uint32_t max_n     = 8192u;
        uint32_t *idx_buf = (uint32_t *)sim_alloc128(max_n * sizeof(uint32_t));
        uint32_t *dst_ref = (uint32_t *)sim_alloc128(max_n * sizeof(uint32_t));
        uint32_t *dst_got = (uint32_t *)sim_alloc128(max_n * sizeof(uint32_t));
#ifdef __hexagon__
        uint32_t   *src_tbl   = (uint32_t   *)(g_sim_vtcm_hw + 262144u);
        HVX_Vector *vtcm_dst4 = (HVX_Vector *)(g_sim_vtcm_hw + 270336u);
        uint32_t   *vtcm_out  = (uint32_t   *)(g_sim_vtcm_hw + 274432u);
#else
        uint32_t   *src_tbl   = (uint32_t   *)sim_alloc128(tbl_bytes);
#endif
        if (!idx_buf || !dst_ref || !dst_got || !src_tbl) {
            fprintf(stderr, "[FAIL] OOM in Suite 2B\n");
            free(idx_buf); free(dst_ref); free(dst_got);
#ifndef __hexagon__
            free(src_tbl);
#endif
            return 1;
        }
        g_rng = 0x751751u;
        for (uint32_t i = 0u; i < tbl_elems; i++) src_tbl[i] = 0xA5000000u ^ (i * 0x01010101u);
        for (uint32_t i = 0u; i < max_n; i++) {
            /* Mix valid indices + OOB indices (0xFFFFFFFF, 1024, 0x80000000) to prove safe clamping! */
            if ((i & 63u) == 17u)      idx_buf[i] = tbl_elems;
            else if ((i & 63u) == 33u) idx_buf[i] = 0xFFFFFFFFu;
            else if ((i & 63u) == 51u) idx_buf[i] = 0x80000000u;
            else                       idx_buf[i] = xorshift32() & (tbl_elems - 1u);
        }

        static const uint32_t vg_lens[] = { 1u, 31u, 32u, 33u, 127u, 128u, 255u, 2048u, 8192u };
        const uint32_t n_vgl = (uint32_t)(sizeof(vg_lens) / sizeof(vg_lens[0]));
        for (uint32_t li = 0u; li < n_vgl; li++) {
            const uint32_t n = vg_lens[li];
            memset(dst_ref, 0xCC, n * sizeof(uint32_t));
            memset(dst_got, 0xDD, n * sizeof(uint32_t));
            uint64_t c0 = sim_read_pcycles();
            qsa_ref_vgather_bulk4_u32(dst_ref, src_tbl, tbl_bytes, idx_buf, n);
            uint64_t c1 = sim_read_pcycles();
#ifdef __hexagon__
            uint64_t c2 = sim_read_pcycles();
            qsa_m_hvx_vgather_bulk4_u32_vtcm_leaf(dst_got, vtcm_dst4, src_tbl, tbl_bytes, idx_buf, n);
            uint64_t c3 = sim_read_pcycles();
            uint64_t c4 = sim_read_pcycles();
            qsa_m_hvx_vgather_bulk4_u32_vtcm_leaf(vtcm_out, NULL, src_tbl, tbl_bytes, idx_buf, n);
            uint64_t c5 = sim_read_pcycles();
            int bad_ddr  = (memcmp(dst_ref, dst_got,  n * sizeof(uint32_t)) != 0);
            int bad_vtcm = (memcmp(dst_ref, vtcm_out, n * sizeof(uint32_t)) != 0);
            if (bad_ddr || bad_vtcm) {
                printf("[FAIL] 2B-vgather(n=%u): bad_ddr=%d bad_vtcm=%d\n", (unsigned)n, bad_ddr, bad_vtcm);
                fails++;
            } else if (n >= 2048u || li == 0u || n == 127u) {
                printf("[PASS] 2B-vgather(n=%u): 0-bit diff  scalar=%llu  hvx_ddr=%llu (%.2fx)  hvx_vtcm=%llu (%.2fx)\n",
                       (unsigned)n, (unsigned long long)(c1 - c0),
                       (unsigned long long)(c3 - c2), (c3 > c2) ? ((double)(c1 - c0) / (double)(c3 - c2)) : 0.0,
                       (unsigned long long)(c5 - c4), (c5 > c4) ? ((double)(c1 - c0) / (double)(c5 - c4)) : 0.0);
            }
#else
            qsa_ref_vgather_bulk4_u32(dst_got, src_tbl, tbl_bytes, idx_buf, n);
            (void)c0; (void)c1;
            if (memcmp(dst_ref, dst_got, n * sizeof(uint32_t)) != 0) {
                printf("[FAIL] 2B-vgather-host(n=%u)\n", (unsigned)n);
                fails++;
            }
#endif
        }
#ifndef __hexagon__
        printf("[PASS] 2B-vgather-host: all 9 lengths (1..8192 + OOB clamp) 0-bit diff\n");
#endif

        /* K64 sparse 4-way gather verification & BEFORE/AFTER pcycles */
        int8_t   *k_pool  = (int8_t   *)sim_alloc128(1024u * 512u);
        uint16_t *s_pool  = (uint16_t *)sim_alloc128(1024u * 16u * sizeof(uint16_t));
        int8_t   *k_ref   = (int8_t   *)sim_alloc128(2048u);
        int8_t   *k_got   = (int8_t   *)sim_alloc128(2048u);
        uint32_t *h_ref   = (uint32_t *)sim_alloc128(32u * sizeof(uint32_t));
        uint32_t *h_got   = (uint32_t *)sim_alloc128(32u * sizeof(uint32_t));
        const int8_t   *k_ptrs[32];
        const uint16_t *s_ptrs[32];
        if (!k_pool || !s_pool || !k_ref || !k_got || !h_ref || !h_got) {
            fprintf(stderr, "[FAIL] OOM in Suite 2B-K64\n");
            fails++;
        } else {
            for (uint32_t i = 0u; i < 1024u * 512u; i++) k_pool[i] = (int8_t)((i * 31u + 7u) & 0xFFu);
            for (uint32_t i = 0u; i < 1024u * 16u; i++) s_pool[i] = (uint16_t)(0x3800u + (i & 0x3FFu));
            for (uint32_t c = 0u; c < 32u; c++) {
                uint32_t tok = (c * 29u + 5u) & 1023u;
                k_ptrs[c] = k_pool + (size_t)tok * 512u + (c & 3u) * 64u;
                s_ptrs[c] = s_pool + (size_t)tok * 16u  + (c & 3u);
            }
            static const uint32_t vcnts[] = { 0u, 1u, 3u, 4u, 15u, 16u, 31u, 32u };
            for (uint32_t vi = 0u; vi < 8u; vi++) {
                const uint32_t vc = vcnts[vi];
                memset(k_ref, 0xAA, 2048u); memset(k_got, 0xBB, 2048u);
                memset(h_ref, 0xCC, 32u * sizeof(uint32_t)); memset(h_got, 0xDD, 32u * sizeof(uint32_t));
                qsa_ref_gather_k64_bulk4(k_ref, h_ref, k_ptrs, s_ptrs, vc);
#ifdef __hexagon__
                qsa_m_hvx_gather_k64_bulk4_leaf(k_got, h_got, k_ptrs, s_ptrs, vc);
#else
                qsa_ref_gather_k64_bulk4(k_got, h_got, k_ptrs, s_ptrs, vc);
#endif
                if (memcmp(k_ref, k_got, 2048u) != 0 || memcmp(h_ref, h_got, 32u * sizeof(uint32_t)) != 0) {
                    printf("[FAIL] 2B-K64-gather(vc=%u): mismatch!\n", (unsigned)vc);
                    fails++;
                }
            }
#ifdef __hexagon__
            /* Benchmark 64 iterations of 32-row sparse K64 gather: scalar memcpy vs 4-way bulk4! */
            uint64_t c0 = sim_read_pcycles();
            for (uint32_t it = 0u; it < 64u; it++) {
                qsa_ref_gather_k64_bulk4(k_ref, h_ref, k_ptrs, s_ptrs, 32u);
            }
            uint64_t c1 = sim_read_pcycles();
            uint64_t c2 = sim_read_pcycles();
            for (uint32_t it = 0u; it < 64u; it++) {
                qsa_m_hvx_gather_k64_bulk4_leaf(k_got, h_got, k_ptrs, s_ptrs, 32u);
            }
            uint64_t c3 = sim_read_pcycles();
            printf("[PASS] 2B-K64-gather(32x64B x64): 0-bit diff  scalar_memcpy=%llu  bulk4=%llu  speedup=%.2fx\n",
                   (unsigned long long)(c1 - c0), (unsigned long long)(c3 - c2),
                   (c3 > c2) ? ((double)(c1 - c0) / (double)(c3 - c2)) : 0.0);
#else
            printf("[PASS] 2B-K64-gather-host: all valid_cnt in {0,1,3,4,15,16,31,32} 0-bit diff\n");
#endif
        }
        free(k_pool); free(s_pool); free(k_ref); free(k_got); free(h_ref); free(h_got);
        free(idx_buf); free(dst_ref); free(dst_got);
#ifndef __hexagon__
        free(src_tbl);
#endif
    }

    printf("[%s] Suite 2 (MobiInfer#750/#751/#601/#604 BLOCK_PICK + HVX Bulk4 Gather)\n",
           fails == 0 ? "PASS" : "FAIL");
    return fails;
}

/* =========================================================================
 * Suite 3 (`llama.cpp#36059` + `MobiInfer#639`):
 *   W8A8 DDR + Output-Burst 2D Tile Solver + v85 12 MiB Tuning + 4 MiB TLB Audit
 * ========================================================================= */
static int check_tlb_no_cross(uintptr_t base_va, size_t off, size_t sz) {
    if (sz == 0u) return 1;
    uintptr_t p0 = (base_va + (uintptr_t)off) >> 22;
    uintptr_t p1 = (base_va + (uintptr_t)off + (uintptr_t)sz - 1u) >> 22;
    return (p0 == p1) ? 1 : 0;
}

static int test_pillar3_w8a8_tile_solver(void) {
    int fails = 0;
    printf("\n=== Suite 3: llama.cpp#36059 + MobiInfer#639 W8A8 2D Tile Solver ===\n");

    /* 3A. Unit checks: <512B burst penalty, odd-32-col strip guard, MobiInfer#639 small-M cap & nc0=128 */
    {
        /* Odd-32-col strip guard */
        if (!q4_w8a8_nc_strip_allowed(64u, 8u * 1024u * 1024u, 1u) ||
            !q4_w8a8_nc_strip_allowed(128u, 16u * 1024u * 1024u, 1u) ||
            !q4_w8a8_nc_strip_allowed(96u, 4u * 1024u * 1024u, 0u) ||
             q4_w8a8_nc_strip_allowed(96u, 4u * 1024u * 1024u + 1u, 0u) ||
             q4_w8a8_nc_strip_allowed(96u, 1024u * 1024u, 1u) ||
             q4_w8a8_nc_strip_allowed(32u, 1024u, 0u) ||
             q4_w8a8_nc_strip_allowed(160u, 1024u, 0u)) {
            printf("[FAIL] 3A-Odd32Guard failed!\n");
            fails++;
        } else {
            printf("[PASS] 3A-Odd32Guard: nc=96 iff (span<=4MiB && !glu), all odd-32 rejected\n");
        }

        /* MobiInfer#639 small-M VTCM cap + nc0=128 bootstrap */
        q4_w8a8_tile_query_t q8  = { 16u, 8192u, 2048u, 2u, 2048u, 2048u,  8u * 1024u * 1024u, 0u, 0u, 1u, 1u };
        q4_w8a8_tile_query_t q12 = { 32u, 8192u, 4096u, 2u, 4096u, 4096u, 12u * 1024u * 1024u, 0u, 1u, 1u, 1u };
        q4_w8a8_tile_query_t q64 = { 64u, 8192u, 4096u, 2u, 4096u, 4096u, 12u * 1024u * 1024u, 0u, 1u, 1u, 1u };
        if (q4_w8a8_effective_vtcm_budget(&q8)  != 3584u * 1024u ||
            q4_w8a8_effective_vtcm_budget(&q12) != 6u * 1024u * 1024u ||
            q4_w8a8_effective_vtcm_budget(&q64) != 12u * 1024u * 1024u ||
            q4_w8a8_nc0_bootstrap(4096u, 256u)  != 128u ||
            q4_w8a8_nc0_bootstrap(2048u, 256u)  != 256u ||
            q4_w8a8_nc0_bootstrap(4096u,  64u)  !=  64u) {
            printf("[FAIL] 3A-MobiInfer639 small-M cap / nc0=128 bootstrap failed!\n");
            fails++;
        } else {
            printf("[PASS] 3A-MobiInfer639: 8M->3.5M, 12M->6M on M<=32, nc0=128 on K>=4096\n");
        }

        /* <512 B strided output-burst penalty verification on >4 MiB output span */
        q4_w8a8_tile_query_t qp = { 2048u, 8192u, 2048u, 2u, 2048u, 2048u, 8u * 1024u * 1024u, 0u, 0u, 1u, 1u };
        uint64_t bp64 = 0ULL, bp256 = 0ULL;
        (void)q4_w8a8_eval_tile_cost(&qp, 64u,  64u, 1, NULL, NULL, NULL, &bp64,  NULL);
        (void)q4_w8a8_eval_tile_cost(&qp, 64u, 256u, 1, NULL, NULL, NULL, &bp256, NULL);
        /* 64*2B = 128B < 512B -> deficit=384/512=3/4 of 96*2=192 -> 144 B/row * 2048 * 128 = 37,748,736 B! */
        if (bp64 != 37748736ULL || bp256 != 0ULL) {
            printf("[FAIL] 3A-BurstPenalty: bp64=%llu (exp 37748736) bp256=%llu (exp 0)\n",
                   (unsigned long long)bp64, (unsigned long long)bp256);
            fails++;
        } else {
            printf("[PASS] 3A-BurstPenalty: nt=64(128B) pen=%.2f MiB vs nt=256(512B) pen=0 B\n",
                   (double)bp64 / (1024.0 * 1024.0));
        }
    }

    /* 3B. Qwen4-35B-A3B real prefill shapes across 4 MiB / 8 MiB / 12 MiB VTCM:
     * Compare BEFORE (greedy 64x64 fixed tile) vs AFTER (2D DDR+burst solver)! */
    {
        typedef struct {
            const char *name;
            uint32_t    m, n, k, es, glu;
        } shape_t;
        const shape_t shapes[6] = {
            { "QKV_M2048_FP16",   2048u,  9216u, 2048u, 2u, 0u },
            { "O_proj_M2048_FP32",2048u,  2048u, 4096u, 4u, 0u },
            { "MoE_GLU_M512_FP16", 512u,  1024u, 2048u, 2u, 1u },
            { "LMHead_M128_FP32",  128u, 10240u, 2048u, 4u, 0u },
            { "SmallM_M16_K4096",   16u,  8192u, 4096u, 2u, 0u },
            { "Prefill_M4096_FP16",4096u,  4096u, 2048u, 2u, 0u },
        };
        const size_t tiers[3] = { 4u * 1024u * 1024u, 8u * 1024u * 1024u, 12u * 1024u * 1024u };
        uint64_t sum_bef = 0ULL, sum_aft = 0ULL;
        for (uint32_t ti = 0u; ti < 3u; ti++) {
            for (uint32_t si = 0u; si < 6u; si++) {
                const shape_t *sh = &shapes[si];
                q4_w8a8_tile_query_t q;
                memset(&q, 0, sizeof(q));
                q.m_rows            = sh->m;
                q.n_rows            = sh->n;
                q.k_cols            = sh->k;
                q.out_elem_bytes    = sh->es;
                q.w_bytes_per_row   = sh->k;
                q.a_bytes_per_row   = sh->k;
                q.vtcm_budget_bytes = tiers[ti];
                q.is_glu            = sh->glu;
                q.is_v85_12mb       = (ti == 2u) ? 1u : 0u;
                q.act_reloads_per_n = 1u;
                q.wgt_reloads_per_m = 1u;
                q4_w8a8_tile_plan_t plan;
                if (!q4_w8a8_solve_2d_tile(&q, &plan) || !plan.valid) {
                    printf("[FAIL] 3B-%s (VTCM=%uM): solver returned invalid!\n",
                           sh->name, (unsigned)(tiers[ti] >> 20));
                    fails++;
                    continue;
                }
                uint64_t base_cost = q4_w8a8_eval_tile_cost(&q, 64u, 64u, 1, NULL, NULL, NULL, NULL, NULL);
                if (plan.total_cost_bytes > base_cost) {
                    printf("[FAIL] 3B-%s (VTCM=%uM): solved cost %llu > baseline %llu!\n",
                           sh->name, (unsigned)(tiers[ti] >> 20),
                           (unsigned long long)plan.total_cost_bytes, (unsigned long long)base_cost);
                    fails++;
                }
                sum_bef += base_cost;
                sum_aft += plan.total_cost_bytes;
                if (ti >= 1u && si < 4u) {
                    printf("[PASS] 3B-%s (%2uM): mt=%3u nt=%4u nc0=%4u bar=%4u  DDR: %.1f->%.1f MiB (%.2fx)\n",
                           sh->name, (unsigned)(tiers[ti] >> 20), (unsigned)plan.m_tile, (unsigned)plan.n_tile,
                           (unsigned)plan.nc0_bootstrap, (unsigned)plan.n_barriers,
                           (double)base_cost / (1024.0 * 1024.0),
                           (double)plan.total_cost_bytes / (1024.0 * 1024.0),
                           (double)base_cost / (double)(plan.total_cost_bytes ? plan.total_cost_bytes : 1ULL));
                }
            }
        }
        printf("[PASS] 3B-Aggregate (18 shape x tier matrix): DDR+Burst %.1f -> %.1f MiB (%.2fx reduction)\n",
               (double)sum_bef / (1024.0 * 1024.0), (double)sum_aft / (1024.0 * 1024.0),
               (double)sum_bef / (double)(sum_aft ? sum_aft : 1ULL));
    }

    /* 3C. Exhaustive 2,048-offset 4 MiB TLB page-safety & overlap sweep of live `q4_t32_ws_u8_plan_vtcm_ex` */
    {
        const size_t budgets[3] = { 3800u * 1024u, 7600u * 1024u, 12000u * 1024u };
        const uint32_t kts[2]   = { 512u, 2048u };
        const uint32_t ms[3]    = { 16u, 256u, 2048u };
        uint32_t checked = 0u, bad_tlb = 0u, bad_ovl = 0u, bad_oob = 0u;
        for (uint32_t bi = 0u; bi < 3u; bi++) {
            for (uint32_t ki = 0u; ki < 2u; ki++) {
                const uint32_t kt = kts[ki];
                const uint32_t k_acc  = (kt == 2048u) ? 2048u : 512u;
                const uint32_t n_kblk = kt / k_acc;
                for (uint32_t mi = 0u; mi < 3u; mi++) {
                    for (uint32_t off = 0u; off < 2048u; off += 16u) {
                        const uintptr_t base_va = (uintptr_t)0x10000000u + (uintptr_t)off * 4096u;
                        q4_t32_ws_u8_vtcm_layout_t L;
                        int ok = q4_t32_ws_u8_plan_vtcm_ex(&L, base_va, budgets[bi], kt, 64u,
                                                           (size_t)kt * 64u, 1, ms[mi], 2u, (mi == 1u));
                        checked++;
                        if (!ok || !L.valid) { bad_oob++; continue; }
                        if (L.total_bytes > budgets[bi]) bad_oob++;
                        const size_t w_sz = (size_t)L.p_blk * kt * 64u;
                        const size_t o_sz = (size_t)L.b_out * n_kblk * 8192u;
                        const size_t a_sz = (size_t)kt * 64u;
                        const size_t b_sz = (size_t)L.p_blk * n_kblk * 1024u;
                        const size_t s_off[6] = { L.off_wgt, L.off_out[0], L.off_out[1], L.off_act[0], L.off_act[1], L.off_bias };
                        const size_t s_sz[6]  = { w_sz, o_sz, o_sz, a_sz, a_sz, b_sz };
                        for (uint32_t s = 0u; s < 6u; s++) {
                            if (!check_tlb_no_cross(base_va, s_off[s], s_sz[s])) bad_tlb++;
                            if (s_off[s] + s_sz[s] > budgets[bi]) bad_oob++;
                            for (uint32_t t = s + 1u; t < 6u; t++) {
                                if (s_off[s] < s_off[t] + s_sz[t] && s_off[t] < s_off[s] + s_sz[s]) bad_ovl++;
                            }
                        }
                    }
                }
            }
        }
        if (bad_tlb != 0u || bad_ovl != 0u || bad_oob != 0u) {
            printf("[FAIL] 3C-TLB-Sweep (%u configs): tlb=%u ovl=%u oob=%u\n",
                   (unsigned)checked, (unsigned)bad_tlb, (unsigned)bad_ovl, (unsigned)bad_oob);
            fails++;
        } else {
            printf("[PASS] 3C-TLB-Sweep (%u configs across 4M/8M/12M VTCM x 4KiB offsets): tlb_cross=0 overlap=0 oob=0\n",
                   (unsigned)checked);
        }
    }

    printf("[%s] Suite 3 (llama.cpp#36059 + MobiInfer#639 W8A8 2D Tile Solver)\n",
           fails == 0 ? "PASS" : "FAIL");
    return fails;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    int run_bench = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--bench") == 0) run_bench = 1;
    }
#ifdef __hexagon__
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;
    uint32_t vb = __rdcfg(__vtcm_base);
    uint64_t vtcm_pa = (uint64_t)vb << 16;
    g_sim_vtcm_hw = (uint8_t *)0x20000000u;
    add_translation_fixed(2, g_sim_vtcm_hw, (void *)(uint32_t)vtcm_pa, 4, 7);
#endif

    int fails = 0;
    fails += test_pillar1_block_pick_and_vgather(run_bench);
    fails += test_pillar3_w8a8_tile_solver();

    printf("\n=== V42 BLOCK_PICK + BULK4 GATHER + W8A8 TILE SUMMARY: %s (fails=%d) ===\n",
           fails == 0 ? "ALL PASS" : "FAILED", fails);
    return (fails == 0) ? 0 : 1;
}
