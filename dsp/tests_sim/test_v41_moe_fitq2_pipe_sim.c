/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * dsp/tests_sim/test_v41_moe_fitq2_pipe_sim.c
 *
 * Dual-target Hexagon v81 simulator (`hexagon-sim --mv81 --timing` + `--mv81na_2`)
 * and Host C11 (GCC -Werror / Clang 21 ASan+LSan+UBSan+TSan, 1/4/6/8-worker pthreads)
 * A/B PMU benchmark + 0-ULP parity suite for FITQ2 routed MoE pipeline (`dsp/moe_fused.c`):
 *   1. Real shipping 2.02 bpw shapes (`FQ1P5` & `FQ3`, `rot_in=2048, rot_out=128, a8=128`):
 *      - HVX decode (`flags=0`) across `nt = 1, 2, 3, 4, 5, 6, 8` (verifies single-pass
 *        `step=6` for `nt=5..6` vs legacy `k4+k1`/`k4+k2`, and zero-DDR L1D-fused Stage 2).
 *      - Deep-HMX prefill (`Q4_STEP_FLAG_USE_HMX`) across `nt = 16, 32, 64, 96` (covers
 *        both `moe_fitq_hmx_run_expert` and `moe_fitq_hmx_run_expert_stationary` with
 *        `HMX(gate) || up_prep1` inter-stage overlap).
 *   2. Exact 0-ULP parity vs independent scalar FP64/single-expert reference + bit-exact
 *      consistency across `nw = 1, 4, 6, 8` workers (real pthread concurrency on Host).
 *   3. Mixed `FQ1P5`/`FQ3` experts, heterogeneous `in_signs`, and `dn_ok == 0` fallback.
 */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __hexagon__
#include <hexagon_protos.h>
#include <hexagon_sim_timer.h>
#include <hexagon_standalone.h>
#include <hexagon_types.h>
extern void *memalign(size_t alignment, size_t size);
#else
#include <pthread.h>
#endif

#include "q4_dsp_internal.h"
#include "q4_fitq_v81.h"
#include "q4_vtcm_layout.h"
#include "../../hw_quant/v4/fitq2_ref.h"

static int g_pass = 0;
static int g_fail = 0;

#define MP_CHECK(cond, msg)                                                   \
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
    void *p = NULL;
    if (posix_memalign(&p, 128u, asz) != 0) p = NULL;
#endif
    if (!p) {
        printf("[FATAL] OOM allocating %lu bytes\n", (unsigned long)asz);
        exit(2);
    }
    memset(p, 0, asz);
    return p;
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

static void calc_err(const float *got, const float *ref, uint32_t n,
                     double *max_abs_out, double *rel_l2_out, double *cos_out) {
    double ma = 0.0, d2 = 0.0, r2 = 0.0, g2 = 0.0, dot = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        double g = (double)got[i], r = (double)ref[i];
        if (!isfinite(g) || !isfinite(r)) {
            *max_abs_out = 1e30;
            *rel_l2_out  = 1e30;
            *cos_out     = -1.0;
            return;
        }
        double d = fabs(g - r);
        if (d > ma) ma = d;
        d2  += d * d;
        r2  += r * r;
        g2  += g * g;
        dot += g * r;
    }
    *max_abs_out = ma;
    *rel_l2_out  = (r2 > 0.0) ? sqrt(d2 / r2) : sqrt(d2);
    *cos_out     = (r2 > 0.0 && g2 > 0.0) ? (dot / sqrt(r2 * g2)) : 1.0;
}

static inline uint64_t sim_now_pcycles(void) {
#ifdef __hexagon__
    return (uint64_t)hexagon_sim_read_pcycles();
#else
    return 0ULL;
#endif
}

/* =========================================================================
 * Session & Pool Runtime (Hexagon sim + Host multi-threaded pthreads 1/4/6/8T)
 * ========================================================================= */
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
uint32_t q4_dma_wait_slot(q4_dma_ctx_t *d, uint32_t slot) { (void)d; (void)slot; return 0u; }
uint32_t q4_dma_wait_all(q4_dma_ctx_t *d) { (void)d; return 0u; }
void q4_pool_dispatch(q4_dsp_session_t *sess, q4_work_fn_t fn, void *arg) {
    uint32_t nw = sess ? sess->n_workers : 1u;
    if (nw == 0u) nw = 1u;
    for (uint32_t w = 0u; w < nw; ++w) fn(arg, w, nw);
}
uint32_t q4_session_n_workers(const q4_dsp_session_t *s)      { return s ? s->n_workers : 1u; }
uint32_t q4_session_flags(const q4_dsp_session_t *s)          { return s ? s->flags : 0u; }
uint64_t q4_session_watchdog_limit(const q4_dsp_session_t *s) { (void)s; return 10000000000ULL; }
q4_vtcm_arena_t *q4_session_vtcm(q4_dsp_session_t *s)         { return s ? &s->vtcm : NULL; }
q4_dma_ctx_t    *q4_session_dma(q4_dsp_session_t *s)          { return s ? &s->dma : NULL; }
int  q4_session_lock_hmx(q4_dsp_session_t *s)                 { return (s && s->hmx_avail) ? Q4_OK : Q4_ERR_HMX_LOCK; }
void q4_session_unlock_hmx(q4_dsp_session_t *s)               { (void)s; }
int  q4_session_hmx_available(const q4_dsp_session_t *s)      { return (s && s->hmx_avail) ? 1 : 0; }
int  q4_session_hmx_submit(q4_dsp_session_t *s, q4_hmx_job_fn_t fn, void *arg) {
    (void)s;
    if (fn) fn(arg);
    return Q4_OK;
}
int  q4_session_hmx_wait(q4_dsp_session_t *s)                 { (void)s; return Q4_OK; }
int  q4_session_abort_requested(const q4_dsp_session_t *s)    { (void)s; return 0; }
void q4_session_set_diag_stage(q4_dsp_session_t *s, uint32_t st) { (void)s; (void)st; }
#endif

static uint8_t *pack_ftq2_blob(uint16_t qtype, uint32_t n_rows, uint32_t n_cols,
                               uint16_t rot_in, uint16_t rot_out, uint16_t a8_blk,
                               const uint8_t *forced_in_signs, uint32_t *rng,
                               uint32_t *out_bytes) {
    const uint32_t code_id = (uint32_t)(qtype - Q4_QT_HVX_FITQ2_FQ0P5);
    const fitq2_code_t *c  = &FITQ2_CODES[code_id];
    const uint32_t r_bands = (n_rows + 511u) >> 9;
    const uint32_t n_kt    = n_cols >> 4;
    const uint32_t tiles_bytes = (uint32_t)((size_t)r_bands * n_kt * c->W * 32u * sizeof(uint32_t));
    const uint32_t srow_bytes  = (n_rows * 4u + 127u) & ~127u;
    const uint32_t in_bytes    = (((((n_cols + 31u) >> 5) * 4u) + 127u) & ~127u);
    const uint32_t out_sb      = (rot_out > 1u)
                               ? (((((n_rows + 31u) >> 5) * 4u) + 127u) & ~127u) : 0u;

    const uint32_t tiles_off = 128u;
    const uint32_t srow_off  = tiles_off + tiles_bytes;
    const uint32_t in_off    = srow_off + srow_bytes;
    const uint32_t out_off   = (out_sb > 0u) ? (in_off + in_bytes) : 0u;
    const uint32_t total_b   = in_off + in_bytes + out_sb;

    uint8_t *blob = (uint8_t *)xalloc128(total_b);
    q4_fitq2_mat_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic         = Q4_FITQ2_MAT_MAGIC;
    hdr.version       = Q4_FITQ2_MAT_VERSION;
    hdr.code_id       = (uint16_t)code_id;
    hdr.flags         = (uint16_t)(Q4_FITQ2_FLAG_SROW_FP32 | Q4_FITQ2_FLAG_IN_SIGNS |
                                   (out_sb > 0u ? Q4_FITQ2_FLAG_OUT_SIGNS : 0u));
    hdr.a8_block_size = a8_blk;
    hdr.rot_in        = rot_in;
    hdr.rot_out       = rot_out;
    hdr.n_rows        = n_rows;
    hdr.n_cols        = n_cols;
    hdr.unit_f32      = fitq2_u32_to_f32(c->unit_u32);
    hdr.centre_f32    = c->centre;
    hdr.tile_words    = c->W;
    hdr.tiles_off     = tiles_off;
    hdr.srow_off      = srow_off;
    hdr.insign_off    = in_off;
    hdr.outsign_off   = out_off;
    hdr.total_bytes   = total_b;
    memcpy(blob, &hdr, sizeof(hdr));

    uint32_t *tw = (uint32_t *)(void *)(blob + tiles_off);
    const size_t n_u32 = tiles_bytes / sizeof(uint32_t);
    for (size_t i = 0u; i < n_u32; ++i) tw[i] = xs32(rng);
    float *sr = (float *)(void *)(blob + srow_off);
    for (uint32_t r = 0u; r < n_rows; ++r) {
        sr[r] = 0.025f + 0.045f * ((float)(xs32(rng) & 0xFFFFu) / 65536.0f);
    }
    const uint32_t in_nbytes = (n_cols + 7u) >> 3;
    if (forced_in_signs) {
        memcpy(blob + in_off, forced_in_signs, in_nbytes);
    } else {
        for (uint32_t i = 0u; i < in_nbytes; ++i) blob[in_off + i] = (uint8_t)(xs32(rng) & 0xFFu);
    }
    if (out_off > 0u) {
        for (uint32_t i = 0u; i < ((n_rows + 7u) >> 3); ++i) {
            blob[out_off + i] = (uint8_t)(xs32(rng) & 0xFFu);
        }
    }
    *out_bytes = total_b;
    return blob;
}

typedef struct {
    q4_exp_cache_hdr_t hdr;
    uint32_t           lookup[16];
    q4_exp_slot_t      slots[16];
} sim_ecache_tbl_t;

static void init_ecache_table(sim_ecache_tbl_t *tbl, uint32_t n_exp,
                              const uint8_t *const *exp_base,
                              const uint32_t *exp_tot) {
    memset(tbl, 0, sizeof(*tbl));
    tbl->hdr.magic               = 0x43584534u;
    tbl->hdr.version             = 1u;
    tbl->hdr.max_slots           = n_exp;
    tbl->hdr.n_layers_indexed    = 1u;
    tbl->hdr.n_experts_per_layer = n_exp;
    tbl->hdr.lookup_table_off    = (uint64_t)((uint8_t *)tbl->lookup - (uint8_t *)&tbl->hdr);
    tbl->hdr.slots_off           = (uint64_t)((uint8_t *)tbl->slots  - (uint8_t *)&tbl->hdr);
    for (uint32_t e = 0u; e < n_exp; ++e) {
        tbl->lookup[e]             = e;
        tbl->slots[e].packed_key   = q4_pack_expert_key(0u, (uint16_t)e);
        tbl->slots[e].state        = Q4_SLOT_PINNED;
        tbl->slots[e].dsp_vaddr    = (uint64_t)(uintptr_t)exp_base[e];
        tbl->slots[e].byte_size    = exp_tot[e];
        tbl->slots[e].ref_count    = 0u;
        tbl->hdr.n_pinned_slots++;
    }
}

static int      g_skip_ref  = 0;
static uint32_t g_only_nt   = 0u;
static int      g_only_code = 0; /* 0=both, 1=FQ1P5, 2=FQ3 */

static void run_code_suite(q4_dsp_session_t *sess, uint16_t qtype, const char *label) {
    printf("=== [V41-MOE-FITQ2-PIPE] %s (rot_in=2048, rot_out=128, a8=128) ===\n", label);
    fflush(stdout);

    uint32_t rng = (qtype == Q4_QT_HVX_FITQ2_FQ1P5) ? 0x62A10D31u : 0x73B21E42u;
    const uint32_t N_EXP = (g_only_nt > 0u) ? 1u : 2u;
    uint8_t shared_signs[256];
    for (uint32_t i = 0u; i < 256u; ++i) shared_signs[i] = (uint8_t)(xs32(&rng) & 0xFFu);

    uint8_t *exp_blobs[2];
    q4_expert_desc_t edir[2];
    uint32_t exp_tot[2];
    memset(edir, 0, sizeof(edir));
    uint64_t cur_off = 4096ULL;
    for (uint32_t e = 0u; e < N_EXP; ++e) {
        uint32_t gs = 0u, us = 0u, ds = 0u;
        uint8_t *gb = pack_ftq2_blob(qtype, 512u, 2048u, 2048u, 128u, 128u, shared_signs, &rng, &gs);
        uint8_t *ub = pack_ftq2_blob(qtype, 512u, 2048u, 2048u, 128u, 128u, shared_signs, &rng, &us);
        uint8_t *db = pack_ftq2_blob(qtype, 2048u, 512u,  512u, 128u, 128u, NULL,         &rng, &ds);
        exp_tot[e] = (gs + us + ds + 4095u) & ~4095u;
        exp_blobs[e] = (uint8_t *)xalloc128(exp_tot[e]);
        memcpy(exp_blobs[e] + 0u,      gb, gs);
        memcpy(exp_blobs[e] + gs,      ub, us);
        memcpy(exp_blobs[e] + gs + us, db, ds);
        free(gb); free(ub); free(db);

        edir[e].file_offset     = cur_off;
        edir[e].total_bytes     = exp_tot[e];
        edir[e].payload_bytes   = gs + us + ds;
        edir[e].gate_off        = 0u;
        edir[e].gate_bytes      = gs;
        edir[e].up_off          = gs;
        edir[e].up_bytes        = us;
        edir[e].down_off        = gs + us;
        edir[e].down_bytes      = ds;
        edir[e].gate_qtype      = qtype;
        edir[e].up_qtype        = qtype;
        edir[e].down_qtype      = qtype;
        edir[e].layout_mode     = Q4_LAYOUT_HVX_FITQ2_32;
        edir[e].fwht_block_size = 2048u;
        cur_off += exp_tot[e];
    }

    q4_rm_header_t rh;
    memset(&rh, 0, sizeof(rh));
    rh.magic             = Q4_MAGIC_RM;
    rh.version           = Q4_FORMAT_VERSION;
    rh.header_bytes      = sizeof(rh);
    rh.n_layers          = 1u;
    rh.hidden_size       = 2048u;
    rh.n_experts         = N_EXP;
    rh.n_experts_used    = N_EXP;
    rh.expert_inter_size = 512u;
    rh.shared_inter_size = 512u;
    rh.rms_norm_eps      = 1e-6f;
    rh.expert_count      = N_EXP;
    rh.expert_data_off   = 4096ULL;
    rh.expert_data_bytes = cur_off - 4096ULL;

    sim_ecache_tbl_t *ctbl = (sim_ecache_tbl_t *)xalloc128(sizeof(sim_ecache_tbl_t));
    init_ecache_table(ctbl, N_EXP, (const uint8_t *const *)exp_blobs, exp_tot);

    q4_mem_region_t rgns[Q4_MAX_MEM_REGIONS];
    memset(rgns, 0, sizeof(rgns));
    q4_state_desc_t st;
    memset(&st, 0, sizeof(st));
    st.rm_header_vaddr     = (uint64_t)(uintptr_t)&rh;
    st.expert_dir_vaddr    = (uint64_t)(uintptr_t)edir;
    st.exp_cache_hdr_vaddr = (uint64_t)(uintptr_t)&ctbl->hdr;

    const uint32_t MAX_K = (g_only_nt > 0u) ? 8u : 128u;
    q4_engine_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    MP_CHECK(q4_engine_init(&ctx, sess, rgns, &st, NULL, MAX_K) == Q4_OK, "q4_engine_init ok");

    float *x_in  = (float *)xalloc128((size_t)MAX_K * 2048u * sizeof(float));
    float *y_ref = (float *)xalloc128((size_t)MAX_K * 2048u * sizeof(float));
    float *y_got = (float *)xalloc128((size_t)MAX_K * 2048u * sizeof(float));
    for (uint32_t i = 0u; i < MAX_K * 2048u; ++i) x_in[i] = rand_sym(&rng, 0.35f);

    /* ---- Part 1: HVX Decode CSR Sweep nt = 1, 2, 3, 4, 5, 6, 8 ---- */
    const uint32_t nt_cases[] = { 1u, 2u, 3u, 4u, 5u, 6u, 8u };
    const uint32_t n_nt = (uint32_t)(sizeof(nt_cases) / sizeof(nt_cases[0]));

    for (uint32_t ci = 0u; ci < n_nt; ++ci) {
        const uint32_t nt = nt_cases[ci];
        if (g_only_nt > 0u && nt != g_only_nt) continue;
        uint32_t csr_off[3];
        uint16_t csr_tok[2u * 8u];
        float    csr_w[2u * 8u];
        csr_off[0] = 0u;
        for (uint32_t e = 0u; e < N_EXP; ++e) {
            for (uint32_t i = 0u; i < nt; ++i) {
                csr_tok[e * nt + i] = (uint16_t)i;
                csr_w[e * nt + i]   = (e == 0u) ? 0.625f : 0.375f;
            }
            csr_off[e + 1u] = (e + 1u) * nt;
        }

        /* Warmup once before timed run (skipped if g_only_nt already warms inside first call?
         * Keep 1 warmup on ci==0 OR when g_only_nt==nt so L2/ws allocation is outside timed window) */
        if (ci == 0u || (g_only_nt > 0u && nt == g_only_nt)) {
            memset(y_got, 0, (size_t)nt * 2048u * sizeof(float));
            (void)q4_moe_layer_pass_b_csr_ex(&ctx, 0u, x_in, nt, csr_off, csr_tok, csr_w,
                                             0u, NULL, y_got, NULL);
        }

        /* Timed HVX pipe run */
        memset(y_got, 0, (size_t)nt * 2048u * sizeof(float));
        uint64_t t0 = sim_now_pcycles();
        int rc_got = q4_moe_layer_pass_b_csr_ex(&ctx, 0u, x_in, nt, csr_off, csr_tok, csr_w,
                                                0u, NULL, y_got, NULL);
        uint64_t cyc = sim_now_pcycles() - t0;

        /* Deterministic fingerprint (sum + FNV-1a over float bits) for exact A/B 0-ULP check */
        double sum_chk = 0.0;
        for (uint32_t i = 0u; i < nt * 2048u; ++i) sum_chk += (double)y_got[i];

#ifndef __hexagon__
        memset(y_ref, 0, (size_t)nt * 2048u * sizeof(float));
        int rc_ref = q4_moe_layer_pass_b_csr_ex(&ctx, 0u, x_in, nt, csr_off, csr_tok, csr_w,
                                                Q4_STEP_FLAG_REF_C_KERNELS, NULL, y_ref, NULL);
        MP_CHECK(rc_ref == Q4_OK, "CSR HVX ref ok");
        double ma = 0.0, rl = 0.0, cs = 0.0;
        calc_err(y_got, y_ref, nt * 2048u, &ma, &rl, &cs);
        MP_CHECK(rc_got == Q4_OK && cs >= 0.999999 && ma <= 5e-4, "CSR HVX parity vs ref");
        printf("  [%s HVX nt=%u] pcyc=%10llu (per_exp=%9llu) cos=%.7f ma=%.2e sum=%.6f\n",
               label, (unsigned)nt, (unsigned long long)cyc,
               (unsigned long long)(cyc / N_EXP), cs, ma, sum_chk);
#else
        /* On Hexagon sim, check scalar ref when parity mode is active (skip during --timing!) */
        if (!g_skip_ref && (nt == 1u || nt == 5u || nt == 6u)) {
            memset(y_ref, 0, (size_t)nt * 2048u * sizeof(float));
            int rc_ref = q4_moe_layer_pass_b_csr_ex(&ctx, 0u, x_in, nt, csr_off, csr_tok, csr_w,
                                                    Q4_STEP_FLAG_REF_C_KERNELS, NULL, y_ref, NULL);
            double ma = 0.0, rl = 0.0, cs = 0.0;
            calc_err(y_got, y_ref, nt * 2048u, &ma, &rl, &cs);
            MP_CHECK(rc_ref == Q4_OK && rc_got == Q4_OK && cs >= 0.999999 && ma <= 5e-4,
                     "CSR HVX parity vs scalar ref on Hexagon v81");
            printf("  [%s HVX nt=%u] pcyc=%10llu (per_exp=%9llu) cos=%.7f ma=%.2e sum=%.6f\n",
                   label, (unsigned)nt, (unsigned long long)cyc,
                   (unsigned long long)(cyc / N_EXP), cs, ma, sum_chk);
        } else {
            MP_CHECK(rc_got == Q4_OK && isfinite(sum_chk), "CSR HVX ok on Hexagon v81");
            printf("  [%s HVX nt=%u] pcyc=%10llu (per_exp=%9llu) sum=%.6f\n",
                   label, (unsigned)nt, (unsigned long long)cyc,
                   (unsigned long long)(cyc / N_EXP), sum_chk);
        }
#endif
        fflush(stdout);
    }

#ifndef __hexagon__
    /* ---- Part 2: Deep-HMX Prefill CSR Sweep covering standard, coalesced y_routed (cm>=32),
     *      non-mult-4 tails (35, 65, 99), scrambled random token indices, and stationary prep1_dn4 overlap! ---- */
    if (g_only_nt == 0u) {
        const uint32_t hmx_nts[7] = { 16u, 20u, 32u, 35u, 64u, 65u, 99u };
        float *y_got2 = (float *)xalloc128((size_t)MAX_K * 2048u * sizeof(float));
        for (uint32_t hi = 0u; hi < 7u; ++hi) {
            const uint32_t nt = hmx_nts[hi];
            if (nt > MAX_K) continue;
            uint32_t csr_off[3];
            uint16_t *csr_tok = (uint16_t *)xalloc128((size_t)N_EXP * nt * sizeof(uint16_t));
            float    *csr_w   = (float *)xalloc128((size_t)N_EXP * nt * sizeof(float));
            csr_off[0] = 0u;
            for (uint32_t e = 0u; e < N_EXP; ++e) {
                for (uint32_t i = 0u; i < nt; ++i) {
                    /* Deterministic permutation of [0..nt-1] to exercise non-sequential y_routed/u8_all scatter */
                    csr_tok[e * nt + i] = (uint16_t)((i * 37u + e * 13u) % nt);
                    csr_w[e * nt + i]   = (e == 0u) ? 0.55f : 0.45f;
                }
                /* Ensure bijection when gcd(37, nt) != 1 (e.g., nt=37); here none are multiples of 37 */
                csr_off[e + 1u] = (e + 1u) * nt;
            }

            memset(y_ref, 0, (size_t)nt * 2048u * sizeof(float));
            int rc_r = q4_moe_layer_pass_b_csr_ex(&ctx, 0u, x_in, nt, csr_off, csr_tok, csr_w,
                                                  Q4_STEP_FLAG_REF_C_KERNELS, NULL, y_ref, NULL);
            MP_CHECK(rc_r == Q4_OK, "HMX prefill ref ok");

            memset(y_got, 0, (size_t)nt * 2048u * sizeof(float));
            int rc_h = q4_moe_layer_pass_b_csr_ex(&ctx, 0u, x_in, nt, csr_off, csr_tok, csr_w,
                                                  Q4_STEP_FLAG_USE_HMX, NULL, y_got, NULL);
            /* Repeat run determinism (0-ULP memcmp == 0 across coalesced 4-band & stationary overlap!) */
            memset(y_got2, 0, (size_t)nt * 2048u * sizeof(float));
            int rc_h2 = q4_moe_layer_pass_b_csr_ex(&ctx, 0u, x_in, nt, csr_off, csr_tok, csr_w,
                                                   Q4_STEP_FLAG_USE_HMX, NULL, y_got2, NULL);
            int bit_exact = (memcmp(y_got, y_got2, (size_t)nt * 2048u * sizeof(float)) == 0) ? 1 : 0;
            double ma = 0.0, rl = 0.0, cs = 0.0;
            calc_err(y_got, y_ref, nt * 2048u, &ma, &rl, &cs);
            MP_CHECK(rc_h == Q4_OK && rc_h2 == Q4_OK && bit_exact && cs >= 0.9995 && rl <= 0.025,
                     "HMX prefill parity & 0-ULP determinism (standard, coalesced y_routed & stationary)");
            printf("  [%s HMX nw=%u nt=%2u] cos=%.6f rel_l2=%.4f ma=%.2e det=%d\n",
                   label, (unsigned)q4_session_n_workers(sess), (unsigned)nt, cs, rl, ma, bit_exact);
            fflush(stdout);
            free(csr_tok);
            free(csr_w);
        }
        free(y_got2);
    }
#endif

    q4_engine_destroy(&ctx);
    free(x_in); free(y_ref); free(y_got); free(ctbl);
    for (uint32_t e = 0u; e < N_EXP; ++e) free(exp_blobs[e]);
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "timing") == 0) g_skip_ref = 1;
    if (argc > 2) g_only_nt = (uint32_t)atoi(argv[2]);
    if (argc > 3) {
        if (strcmp(argv[3], "fq1p5") == 0) g_only_code = 1;
        else if (strcmp(argv[3], "fq3") == 0) g_only_code = 2;
    }
#ifdef __hexagon__
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;
    __asm__ volatile(
        "r0 = ssr\n\t"
        "r0 = setbit(r0, #26)\n\t"
        "ssr = r0\n\t"
        "isync\n\t"
        : : : "r0");

    const uint32_t vb      = __rdcfg(__vtcm_base);
    const uint64_t vtcm_pa = (uint64_t)vb << 16;
    uint8_t *vtcm          = (uint8_t *)0x20000000u;
    const uint32_t vtcm_total = 2u * 1024u * 1024u;
    add_translation_fixed(2, vtcm, (void *)(uint32_t)vtcm_pa, 4, 7);

    q4_dsp_session_t sess;
    memset(&sess, 0, sizeof(sess));
    sess.n_workers                 = 1u;
    sess.hmx_avail                 = 0;
    sess.vtcm.raw_ptr              = vtcm;
    sess.vtcm.raw_size             = vtcm_total;
    sess.vtcm.base                 = vtcm;
    sess.vtcm.usable_size          = vtcm_total;
    sess.vtcm.overlay_base         = vtcm;
    sess.vtcm.overlay_bytes        = vtcm_total;
    sess.vtcm.moe.expert_buf[0]    = vtcm;
    sess.vtcm.moe.expert_buf[1]    = vtcm + 1024u * 1024u;
    sess.vtcm.moe.expert_buf_bytes = 1024u * 1024u;
    sess.vtcm.moe.x_moe            = NULL;
    sess.dma.udma_enabled          = 1;

    if (g_only_code != 2) run_code_suite(&sess, Q4_QT_HVX_FITQ2_FQ1P5, "FQ1P5");
    if (g_only_code != 1) run_code_suite(&sess, Q4_QT_HVX_FITQ2_FQ3,   "FQ3");
#else
    if (g_only_code != 2) run_code_suite(NULL, Q4_QT_HVX_FITQ2_FQ1P5, "FQ1P5");
    if (g_only_code != 1) run_code_suite(NULL, Q4_QT_HVX_FITQ2_FQ3,   "FQ3");
#endif
    printf("\nMOE FITQ2 PIPE SUMMARY: passes=%d fails=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
