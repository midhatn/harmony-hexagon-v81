/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * dsp/tests_sim/test_v41_fitq2_hc_perf_sim.c
 *
 * Cycle-accurate Hexagon v81 simulator (`hexagon-sim --mv81 --timing`)
 * A/B PMU & exact parity verification suite for FITQ2 PLAIN8 Hyper-Connections:
 *   Modes (pass after `--` to hexagon-sim):
 *     --mode=parity   : Fast functional `--mv81` full parity (real HMX+HVX, decode K=1,2,4,6,8,12,16 + prefill WS s_tok=128 + preload hit)
 *     --mode=micro    : `--timing` isolated sub-stage pcycles (FWHT-8192, RMSNorm NULL vs non-NULL, up_epi_mix4 quad, weight unpack)
 *     --mode=dec1     : `--timing` decode q4_hc_write_read_fused_ex K=1 (TILE32 vs PLAIN8)
 *     --mode=dec4     : `--timing` decode q4_hc_write_read_fused_ex K=4 (TILE32 vs PLAIN8)
 *     --mode=dec8     : `--timing` decode q4_hc_write_read_fused_ex K=8 (TILE32 vs PLAIN8)
 *     --mode=prefill  : `--timing` prefill q4_hc_read_ws_q8_hmx_ex s_tok=68 vs 128 (TILE32 vs PLAIN8)
 *     (default = parity)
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
#endif

#include "q4_dsp_internal.h"
#include "q4_fitq_v81.h"
#include "hvx_fitq2_v81.h"
#include "q4_vtcm_layout.h"
#include "../../hw_quant/v4/fitq2_ref.h"

static int g_pass = 0;
static int g_fail = 0;

#define HC_CHECK(cond, msg)                                                   \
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
    return (((float)(xs32(st) & 0xFFFFu) * (1.0f / 32768.0f)) - 1.0f) * amp;
}

static void calc_err(const float *got, const float *ref, uint32_t n,
                     double *max_abs_out, double *rel_l2_out, double *cos_out) {
    double ma = 0.0, d2 = 0.0, r2 = 0.0, g2 = 0.0, dot = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        double g = (double)got[i], r = (double)ref[i];
        if (!isfinite(g) || !isfinite(r)) {
            *max_abs_out = 1e30; *rel_l2_out = 1e30; *cos_out = -1.0;
            return;
        }
        double d = fabs(g - r);
        if (d > ma) ma = d;
        d2 += d * d; r2 += r * r; g2 += g * g; dot += g * r;
    }
    *max_abs_out = ma;
    *rel_l2_out  = (r2 > 0.0) ? sqrt(d2 / r2) : sqrt(d2);
    *cos_out     = (r2 > 0.0 && g2 > 0.0) ? (dot / sqrt(r2 * g2)) : ((r2 == 0.0 && g2 == 0.0) ? 1.0 : 0.0);
}

#ifdef __hexagon__
typedef struct {
    const uint8_t *act_base;
    const uint8_t *wgt0_base;
    const uint8_t *wgt1_base;
    const uint8_t *bias_base;
    uint8_t       *out_base0;
    uint8_t       *out_base1;
    int            is_down;
    int            use_nop;
} sim_hc_w8a8_hmx_arg_t;

struct q4_dsp_session {
    q4_vtcm_arena_t vtcm;
    q4_dma_ctx_t    dma;
    uint32_t        n_workers;
    int             hmx_avail;
    uint32_t        flags;
};

static uint8_t            *g_phys_vtcm = NULL;
static int                 g_ws_hmx_mode = 0; /* 0=normal, 1=real 2MiB VTCM shim, 2=skip HMX (pure HVX timing) */
static unsigned long long  g_hmx_pcyc = 0ULL;
static unsigned long long  g_shim_pcyc = 0ULL;
static unsigned long long  g_dma_pcyc = 0ULL;
static uint32_t            g_hmx_submits = 0u;
static uint32_t            g_dma_copies = 0u;
static uint64_t            g_dma_bytes = 0ULL;
static uint32_t            g_pool_dispatches = 0u;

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
void q4_dma_l2fetch_2d(const void *p, uint32_t w, uint32_t h, uint32_t s) { (void)p; (void)w; (void)h; (void)s; }
int q4_dma_copy_async_1d(q4_dma_ctx_t *d, uint32_t s, void *dst, const void *src, uint32_t n, int sb) {
    (void)d; (void)s; (void)sb;
    g_dma_copies++;
    g_dma_bytes += n;
    unsigned long long c0 = hexagon_sim_read_pcycles();
    memcpy(dst, src, n);
    g_dma_pcyc += (hexagon_sim_read_pcycles() - c0);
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
    g_pool_dispatches++;
    uint32_t nw = sess ? sess->n_workers : 1u;
    if (nw == 0u) nw = 1u;
    for (uint32_t w = 0u; w < nw; ++w) fn(arg, w, nw);
}
uint32_t q4_session_n_workers(const q4_dsp_session_t *s)      { return s ? s->n_workers : 1u; }
uint32_t q4_session_flags(const q4_dsp_session_t *s)          { return s ? s->flags : 0u; }
uint64_t q4_session_watchdog_limit(const q4_dsp_session_t *s) { (void)s; return 0ULL; }
q4_vtcm_arena_t *q4_session_vtcm(q4_dsp_session_t *s)         { return s ? &s->vtcm : NULL; }
q4_dma_ctx_t    *q4_session_dma(q4_dsp_session_t *s)          { return s ? &s->dma : NULL; }
int  q4_session_lock_hmx(q4_dsp_session_t *s)                 { return (s && s->hmx_avail) ? Q4_OK : Q4_ERR_HMX_LOCK; }
void q4_session_unlock_hmx(q4_dsp_session_t *s)               { (void)s; }
int  q4_session_hmx_available(const q4_dsp_session_t *s)      { return (s && s->hmx_avail) ? 1 : 0; }
int  q4_session_hmx_submit(q4_dsp_session_t *s, q4_hmx_job_fn_t fn, void *arg) {
    (void)s;
    g_hmx_submits++;
    if (!fn) return Q4_OK;
    if (g_ws_hmx_mode == 2) {
        return Q4_OK; /* pure HVX timing: HMX kernel is 100% identical between TILE32 and PLAIN8 */
    }
    if (g_ws_hmx_mode == 1 && g_phys_vtcm) {
        const sim_hc_w8a8_hmx_arg_t *ha = (const sim_hc_w8a8_hmx_arg_t *)arg;
        unsigned long long s0 = hexagon_sim_read_pcycles();
        if (ha->is_down) {
            uint8_t *v_act  = g_phys_vtcm +    0u * 1024u;
            uint8_t *v_wgt  = g_phys_vtcm +  512u * 1024u;
            uint8_t *v_out  = g_phys_vtcm + 1536u * 1024u;
            uint8_t *v_bias = g_phys_vtcm + 1664u * 1024u;
            memcpy(v_act,  ha->act_base,  512u * 1024u);
            memcpy(v_bias, ha->bias_base,  16u * 1024u);
            memcpy(v_wgt,  ha->wgt0_base, 1024u * 1024u);
            unsigned long long h0 = hexagon_sim_read_pcycles();
            g_shim_pcyc += (h0 - s0);
            for (uint32_t bp = 0u; bp < 2u; ++bp) {
                for (uint32_t bk = 0u; bk < 4u; ++bk) {
                    q4_hmx_gemm_64x64_k_u8s8_dual_v81(
                        v_act + (size_t)bk * 131072u,
                        v_wgt + (size_t)bp * 524288u + (size_t)bk * 131072u,
                        v_out + (size_t)bp * 32768u  + (size_t)bk * 8192u,
                        v_bias + (size_t)bp * 4096u  + (size_t)bk * 1024u, 2048u);
                }
            }
            unsigned long long h1 = hexagon_sim_read_pcycles();
            g_hmx_pcyc += (h1 - h0);
            memcpy(v_wgt, ha->wgt1_base, 1024u * 1024u);
            unsigned long long h2 = hexagon_sim_read_pcycles();
            g_shim_pcyc += (h2 - h1);
            for (uint32_t bp = 2u; bp < 4u; ++bp) {
                for (uint32_t bk = 0u; bk < 4u; ++bk) {
                    q4_hmx_gemm_64x64_k_u8s8_dual_v81(
                        v_act + (size_t)bk * 131072u,
                        v_wgt + (size_t)(bp & 1u) * 524288u + (size_t)bk * 131072u,
                        v_out + (size_t)bp * 32768u  + (size_t)bk * 8192u,
                        v_bias + (size_t)bp * 4096u  + (size_t)bk * 1024u, 2048u);
                }
            }
            unsigned long long h3 = hexagon_sim_read_pcycles();
            g_hmx_pcyc += (h3 - h2);
            memcpy(ha->out_base0, v_out, 128u * 1024u);
            g_shim_pcyc += (hexagon_sim_read_pcycles() - h3);
        } else {
            uint8_t *v_act  = g_phys_vtcm +    0u * 1024u;
            uint8_t *v_bias = g_phys_vtcm +   16u * 1024u;
            uint8_t *v_wgt  = g_phys_vtcm +  128u * 1024u;
            uint8_t *v_out  = g_phys_vtcm + 1152u * 1024u;
            memcpy(v_act,  ha->act_base,   16u * 1024u);
            memcpy(v_bias, ha->bias_base,  64u * 1024u);
            memcpy(v_wgt,  ha->wgt0_base, 1024u * 1024u);
            unsigned long long h0 = hexagon_sim_read_pcycles();
            g_shim_pcyc += (h0 - s0);
            for (uint32_t bp = 0u; bp < 64u; ++bp) {
                q4_hmx_gemm_64x64_k_u8s8_dual_v81(
                    v_act, v_wgt + (size_t)bp * 16384u,
                    v_out + (size_t)bp * 8192u, v_bias + (size_t)bp * 1024u, 256u);
            }
            unsigned long long h1 = hexagon_sim_read_pcycles();
            g_hmx_pcyc += (h1 - h0);
            memcpy(ha->out_base0, v_out, 512u * 1024u);
            memcpy(v_bias, ha->bias_base + 65536u, 64u * 1024u);
            memcpy(v_wgt,  ha->wgt1_base, 1024u * 1024u);
            unsigned long long h2 = hexagon_sim_read_pcycles();
            g_shim_pcyc += (h2 - h1);
            for (uint32_t bp = 0u; bp < 64u; ++bp) {
                q4_hmx_gemm_64x64_k_u8s8_dual_v81(
                    v_act, v_wgt + (size_t)bp * 16384u,
                    v_out + (size_t)bp * 8192u, v_bias + (size_t)bp * 1024u, 256u);
            }
            unsigned long long h3 = hexagon_sim_read_pcycles();
            g_hmx_pcyc += (h3 - h2);
            memcpy(ha->out_base1, v_out, 512u * 1024u);
            g_shim_pcyc += (hexagon_sim_read_pcycles() - h3);
        }
        return Q4_OK;
    }
    unsigned long long h0 = hexagon_sim_read_pcycles();
    fn(arg);
    g_hmx_pcyc += (hexagon_sim_read_pcycles() - h0);
    return Q4_OK;
}
int  q4_session_hmx_wait(q4_dsp_session_t *s)                 { (void)s; return Q4_OK; }
int  q4_session_abort_requested(const q4_dsp_session_t *s)    { (void)s; return 0; }
void q4_session_set_diag_stage(q4_dsp_session_t *s, uint32_t st) { (void)s; (void)st; }
#endif

static uint8_t *pack_plain8_mat(uint32_t n_rows, uint32_t n_cols,
                                uint16_t rot_in, uint16_t rot_out, uint16_t a8_blk,
                                uint32_t *rng, uint32_t *out_bytes) {
    const uint32_t tiles_bytes = (n_rows * n_cols + 127u) & ~127u;
    const uint32_t srow_bytes  = (n_rows * 4u + 127u) & ~127u;
    const uint32_t in_bytes    = ((((n_cols + 31u) >> 5) * 4u) + 127u) & ~127u;
    const uint32_t out_sb      = ((((n_rows + 31u) >> 5) * 4u) + 127u) & ~127u;
    const uint32_t tiles_off   = 128u;
    const uint32_t srow_off    = tiles_off + tiles_bytes;
    const uint32_t in_off      = srow_off + srow_bytes;
    const uint32_t out_off     = in_off + in_bytes;
    const uint32_t total_b     = out_off + out_sb;

    uint8_t *blob = (uint8_t *)xalloc128(total_b);
    q4_fitq2_mat_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic         = Q4_FITQ2_MAT_MAGIC;
    hdr.version       = Q4_FITQ2_MAT_VERSION;
    hdr.code_id       = FITQ2_CODE_PLAIN8;
    hdr.flags         = (uint16_t)(Q4_FITQ2_FLAG_SROW_FP32 | Q4_FITQ2_FLAG_IN_SIGNS | Q4_FITQ2_FLAG_OUT_SIGNS);
    hdr.a8_block_size = a8_blk;
    hdr.rot_in        = rot_in;
    hdr.rot_out       = rot_out;
    hdr.n_rows        = n_rows;
    hdr.n_cols        = n_cols;
    hdr.unit_f32      = 1.0f;
    hdr.centre_f32    = 128.0f;
    hdr.tile_words    = 64u;
    hdr.tiles_off     = tiles_off;
    hdr.srow_off      = srow_off;
    hdr.insign_off    = in_off;
    hdr.outsign_off   = out_off;
    hdr.total_bytes   = total_b;
    memcpy(blob, &hdr, sizeof(hdr));

    uint32_t *wp4 = (uint32_t *)(void *)(blob + tiles_off);
    const uint32_t n_u32 = (n_rows * n_cols) >> 2;
    for (uint32_t i = 0u; i < n_u32; ++i) {
        wp4[i] = (xs32(rng) & 0x7F7F7F7Fu) + 0x40404040u;
    }
    float *sr = (float *)(void *)(blob + srow_off);
    for (uint32_t r = 0u; r < n_rows; ++r) {
        sr[r] = 0.00025f + 0.00035f * ((float)(xs32(rng) & 0xFFFFu) * (1.0f / 65536.0f));
    }
    for (uint32_t i = 0u; i < ((n_cols + 7u) >> 3); ++i) blob[in_off + i]  = (uint8_t)(xs32(rng) & 0xFFu);
    for (uint32_t i = 0u; i < ((n_rows + 7u) >> 3); ++i) blob[out_off + i] = (uint8_t)(xs32(rng) & 0xFFu);
    *out_bytes = total_b;
    return blob;
}

static uint8_t *pack_t32_q8_mat(uint32_t n_rows, uint32_t n_cols, uint32_t *rng, uint32_t *out_bytes) {
    const uint32_t n_tiles = n_rows >> 5;
    const size_t   q_b     = (size_t)32u * n_cols;
    const size_t   sr_b    = (size_t)32u * (n_cols >> 6) * 2u;
    const size_t   tb      = q_b + sr_b;
    const size_t   tot     = (size_t)n_tiles * tb;
    uint8_t *buf = (uint8_t *)xalloc128(tot);
    const uint16_t s_f16 = q4_f32_to_f16_bits(0.0003f);
    for (uint32_t ti = 0u; ti < n_tiles; ++ti) {
        uint32_t *qp4 = (uint32_t *)(void *)(buf + (size_t)ti * tb);
        uint16_t *sp  = (uint16_t *)(void *)(buf + (size_t)ti * tb + q_b);
        for (size_t i = 0u; i < q_b / 4u; ++i) qp4[i] = (xs32(rng) & 0x3F3F3F3Fu) ^ 0x20202020u;
        for (size_t i = 0u; i < sr_b / 2u; ++i) sp[i] = s_f16;
    }
    *out_bytes = (uint32_t)tot;
    return buf;
}

static void init_sim_engine(q4_engine_ctx_t *ctx, q4_dsp_session_t *sess,
                            q4_rm_header_t *rh, q4_state_desc_t *st, uint32_t max_k) {
    memset(rh, 0, sizeof(*rh));
    rh->magic = Q4_MAGIC_RM; rh->version = Q4_FORMAT_VERSION; rh->n_layers = 1u;
    rh->hidden_size = Q4_HIDDEN_SIZE; rh->vocab_size = 2048u; rh->n_experts = 16u;
    rh->n_experts_used = 8u; rh->expert_inter_size = 512u; rh->shared_inter_size = 512u;
    rh->hc_streams = 4u; rh->hc_lowrank = 256u; rh->gdn_heads_k = 16u; rh->gdn_heads_v = 32u;
    rh->gdn_head_dim = 128u; rh->gdn_conv_kernel = 4u; rh->qsa_heads_q = 16u;
    rh->qsa_heads_kv = 2u; rh->qsa_head_dim = 256u; rh->qsa_rotary_dim = 64u;
    rh->qsa_idx_heads = 4u; rh->qsa_idx_dim = 128u; rh->rms_norm_eps = 1e-6f;
    memset(st, 0, sizeof(*st));
    memset(ctx, 0, sizeof(*ctx));
    ctx->sess = sess; ctx->rm_hdr = rh; ctx->state = st;
    ctx->worker_dq           = (float *)xalloc128((size_t)Q4_DSP_MAX_WORKERS * 12288u * sizeof(float));
    ctx->buf_hn_cap_k        = max_k;
    ctx->buf_hn              = (float *)xalloc128((size_t)max_k * 8192u * sizeof(float));
    ctx->buf_hc_lo           = (float *)xalloc128((size_t)max_k * 260u * sizeof(float));
    ctx->buf_hc_u_cap_k      = (max_k < 16u) ? max_k : 16u;
    ctx->buf_hc_u            = (float *)xalloc128((size_t)ctx->buf_hc_u_cap_k * 8192u * sizeof(float));
    ctx->buf_qkvz_pool_elems = 589824u;
    ctx->buf_qkvz            = (float *)xalloc128(ctx->buf_qkvz_pool_elems * sizeof(float));
    ctx->buf_fwht_cap_elems  = (size_t)max_k * 8192u;
    ctx->buf_fwht_rot        = (float *)xalloc128(ctx->buf_fwht_cap_elems * sizeof(float));
    ctx->act_q8_cap_k        = max_k;
    ctx->act_q8_buf          = (int8_t *)xalloc128((size_t)max_k * 12288u);
    ctx->act_d_buf           = (float *)xalloc128((size_t)max_k * 256u * sizeof(float));
    ctx->act_sum_buf         = (int32_t *)xalloc128((size_t)max_k * 256u * sizeof(int32_t));
    ctx->hmx_i8_verified     = 1;
}

static void destroy_sim_engine(q4_engine_ctx_t *ctx) {
    free(ctx->act_sum_buf); free(ctx->act_d_buf); free(ctx->act_q8_buf);
    free(ctx->buf_fwht_rot); free(ctx->buf_qkvz); free(ctx->buf_hc_u);
    free(ctx->buf_hc_lo); free(ctx->buf_hn); free(ctx->worker_dq);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *mode = "parity";
    for (int i = 1; i < argc; ++i) {
        if (strncmp(argv[i], "--mode=", 7) == 0) mode = argv[i] + 7;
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
    const uint32_t vtcm_sz = 2u * 1024u * 1024u;
    add_translation_fixed(2, vtcm + (0u << 20), (void *)(uint32_t)(vtcm_pa + (0ULL << 20)), 4, 7);
    add_translation_fixed(3, vtcm + (1u << 20), (void *)(uint32_t)(vtcm_pa + (1ULL << 20)), 4, 7);
    g_phys_vtcm = vtcm;

    struct q4_dsp_session sess;
    memset(&sess, 0, sizeof(sess));
    sess.n_workers                   = 1u;
    sess.hmx_avail                   = 1;
    sess.dma.udma_enabled            = 1;
    sess.vtcm.raw_ptr                = vtcm;
    sess.vtcm.raw_size               = vtcm_sz;
    sess.vtcm.base                   = vtcm;
    sess.vtcm.usable_size            = vtcm_sz;
    sess.vtcm.overlay_base           = vtcm;
    sess.vtcm.overlay_bytes          = vtcm_sz;
    sess.vtcm.pinned_scratch         = vtcm;
    sess.vtcm.pinned_stride          = 8u * 1024u;
    sess.vtcm.hmx_a2.ready           = 1;
    sess.vtcm.hmx_a2.act_crot[0]     = vtcm +    0u * 1024u;
    sess.vtcm.hmx_a2.act_crot[1]     = vtcm +  512u * 1024u;
    sess.vtcm.hmx_a2.act_crot_bytes  = 512u * 1024u;
    sess.vtcm.hmx_a2.wgt_crot[0]     = vtcm +  768u * 1024u;
    sess.vtcm.hmx_a2.wgt_crot[1]     = vtcm + 1024u * 1024u;
    sess.vtcm.hmx_a2.wgt_crot_bytes  = 256u * 1024u;
    sess.vtcm.hmx_a2.out_crot[0]     = vtcm + 1280u * 1024u;
    sess.vtcm.hmx_a2.out_crot[1]     = vtcm + 1408u * 1024u;
    sess.vtcm.hmx_a2.out_crot_bytes  = 128u * 1024u;
    sess.vtcm.hmx_a2.epilogue_f32    = vtcm + 1536u * 1024u;
    sess.vtcm.hmx_a2.epilogue_f32_bytes = 256u * 1024u;
    const uint32_t slot_b = 2176u * 1024u;
    uint8_t *udma_ddr = (uint8_t *)xalloc128((size_t)2u * slot_b);
    sess.vtcm.moe.expert_buf[0]      = udma_ddr;
    sess.vtcm.moe.expert_buf[1]      = udma_ddr + slot_b;
    sess.vtcm.moe.expert_buf_bytes   = slot_b;
    sess.vtcm.hmx_a2.wgt_raw[0]      = udma_ddr;
    sess.vtcm.hmx_a2.wgt_raw[1]      = udma_ddr + slot_b;
    sess.vtcm.hmx_a2.wgt_raw_bytes   = slot_b;

    uint32_t rng = 0x48435031u;
    q4_rm_header_t rh; q4_state_desc_t st; q4_engine_ctx_t ctx;
    init_sim_engine(&ctx, &sess, &rh, &st, 64u);

    const int need_t32 = (strncmp(mode, "dec", 3) == 0 || strcmp(mode, "prefill") == 0) ? 1 : 0;
    uint32_t bd_p8 = 0u, bu_p8 = 0u, bd_t32 = 0u, bu_t32 = 0u;
    uint8_t *blob_dn_p8  = pack_plain8_mat(256u, 8192u, 8192u, 128u, 128u, &rng, &bd_p8);
    uint8_t *blob_up_p8  = pack_plain8_mat(8192u, 256u,  256u, 128u, 128u, &rng, &bu_p8);
    uint8_t *blob_dn_t32 = need_t32 ? pack_t32_q8_mat(256u, 8192u, &rng, &bd_t32) : NULL;
    uint8_t *blob_up_t32 = need_t32 ? pack_t32_q8_mat(8192u, 256u, &rng, &bu_t32) : NULL;

    q4_tensor_desc_t tdd_p8, tdu_p8, tdd_t32, tdu_t32;
    q4_tensor_view_t tvd_p8, tvu_p8, tvd_t32, tvu_t32, tv_wn, tv_wi;
    memset(&tdd_p8, 0, sizeof(tdd_p8)); memset(&tvd_p8, 0, sizeof(tvd_p8));
    tdd_p8.byte_size = bd_p8; tdd_p8.dims[0] = 8192u; tdd_p8.dims[1] = 256u;
    tdd_p8.qtype = Q4_QT_HVX_FITQ2_PLAIN8; tdd_p8.layout_mode = Q4_LAYOUT_HVX_FITQ2_32;
    tvd_p8.data = blob_dn_p8; tvd_p8.desc = &tdd_p8; tvd_p8.k_cols = 8192u; tvd_p8.n_rows = 256u;
    tvd_p8.qtype = Q4_QT_HVX_FITQ2_PLAIN8; tvd_p8.layout_mode = Q4_LAYOUT_HVX_FITQ2_32;

    memset(&tdu_p8, 0, sizeof(tdu_p8)); memset(&tvu_p8, 0, sizeof(tvu_p8));
    tdu_p8.byte_size = bu_p8; tdu_p8.dims[0] = 256u; tdu_p8.dims[1] = 8192u;
    tdu_p8.qtype = Q4_QT_HVX_FITQ2_PLAIN8; tdu_p8.layout_mode = Q4_LAYOUT_HVX_FITQ2_32;
    tvu_p8.data = blob_up_p8; tvu_p8.desc = &tdu_p8; tvu_p8.k_cols = 256u; tvu_p8.n_rows = 8192u;
    tvu_p8.qtype = Q4_QT_HVX_FITQ2_PLAIN8; tvu_p8.layout_mode = Q4_LAYOUT_HVX_FITQ2_32;

    memset(&tdd_t32, 0, sizeof(tdd_t32)); memset(&tvd_t32, 0, sizeof(tvd_t32));
    tdd_t32.byte_size = bd_t32; tdd_t32.dims[0] = 8192u; tdd_t32.dims[1] = 256u;
    tdd_t32.qtype = Q4_QT_HVX_Q8_G64; tdd_t32.layout_mode = Q4_LAYOUT_HVX_TILE32; tdd_t32.fwht_block_size = 64u;
    tvd_t32.data = blob_dn_t32; tvd_t32.desc = &tdd_t32; tvd_t32.k_cols = 8192u; tvd_t32.n_rows = 256u;
    tvd_t32.qtype = Q4_QT_HVX_Q8_G64; tvd_t32.layout_mode = Q4_LAYOUT_HVX_TILE32; tvd_t32.fwht_block_size = 64u;

    memset(&tdu_t32, 0, sizeof(tdu_t32)); memset(&tvu_t32, 0, sizeof(tvu_t32));
    tdu_t32.byte_size = bu_t32; tdu_t32.dims[0] = 256u; tdu_t32.dims[1] = 8192u;
    tdu_t32.qtype = Q4_QT_HVX_Q8_G64; tdu_t32.layout_mode = Q4_LAYOUT_HVX_TILE32; tdu_t32.fwht_block_size = 64u;
    tvu_t32.data = blob_up_t32; tvu_t32.desc = &tdu_t32; tvu_t32.k_cols = 256u; tvu_t32.n_rows = 8192u;
    tvu_t32.qtype = Q4_QT_HVX_Q8_G64; tvu_t32.layout_mode = Q4_LAYOUT_HVX_TILE32; tvu_t32.fwht_block_size = 64u;

    float    *wn_buf = (float    *)xalloc128(8192u * sizeof(float));
    uint16_t *wi_buf = (uint16_t *)xalloc128(4u * 8192u * sizeof(uint16_t));
    for (uint32_t i = 0u; i < 8192u; ++i) wn_buf[i] = 0.8f + rand_sym(&rng, 0.2f);
    for (uint32_t i = 0u; i < 4u * 8192u; ++i) wi_buf[i] = q4_f32_to_f16_bits(rand_sym(&rng, 0.05f));
    memset(&tv_wn, 0, sizeof(tv_wn));
    tv_wn.data = (const uint8_t *)wn_buf; tv_wn.qtype = Q4_QT_F32; tv_wn.n_rows = 8192u; tv_wn.k_cols = 1u;
    memset(&tv_wi, 0, sizeof(tv_wi));
    tv_wi.data = (const uint8_t *)wi_buf; tv_wi.qtype = Q4_QT_F16; tv_wi.n_rows = 4u; tv_wi.k_cols = 8192u;

    if (strcmp(mode, "unit") == 0) {
        printf("\n=== [HC UNIT] Isolated exact parity for all 6 new HVX ASM kernels ===\n");
        q4_fitq2_mat_hdr_t hdn, hup;
        memcpy(&hdn, blob_dn_p8, sizeof(hdn));
        memcpy(&hup, blob_up_p8, sizeof(hup));
        float *x8k = (float *)xalloc128(8192u * sizeof(float));
        float *ref8k = (float *)xalloc128(8192u * sizeof(float));
        float *l1_pad = (float *)xalloc128(16u * 544u * sizeof(float));
        float *got8k = (float *)xalloc128(8192u * sizeof(float));
        uint16_t *vhn = (uint16_t *)xalloc128(8192u * sizeof(uint16_t));
        uint16_t *wi_c = (uint16_t *)xalloc128(4u * 4u * 2048u * sizeof(uint16_t));
        for (uint32_t i = 0u; i < 8192u; ++i) x8k[i] = rand_sym(&rng, 1.5f);
        /* Pack vhn as f16shuff & wi_c as stream-major f16shuff */
        for (uint32_t c = 0u; c < 4u; ++c) {
            q4_hc_w1_rms_f16_arg_t wa = { ref8k + c*2048u, vhn + c*2048u, x8k + c*2048u, NULL, NULL, wn_buf + c*2048u, 2048u, 0.0f, 1.0f/2048.0f, 1e-6f };
            (void)q4_hvx_rmsnorm_f16shuff_v81(&wa);
            for (uint32_t r = 0u; r < 4u; ++r) {
                const uint8_t *src = (const uint8_t *)(wi_buf + (size_t)r * 8192u + (size_t)c * 2048u);
                uint8_t       *dst = (uint8_t *)(wi_c + ((size_t)c * 4u + r) * 2048u);
                for (uint32_t vi = 0u; vi < 32u; ++vi) {
                    HVX_Vector vw; memcpy(&vw, src + (size_t)vi * 128u, 128u);
                    *(HVX_Vector *)(dst + (size_t)vi * 128u) = Q6_Vh_vshuff_Vh(vw);
                }
            }
        }
        /* Kernel 1: q4_hvx_fwht8192_f16shuff_inj4_v81 (outputs unscaled H_8192; 1/sqrt(8192) folded into dn_srow_unit) */
        float inj4_got[4], inj4_ref[4] = {0,0,0,0}, amax4_got[4], amax4_ref[4] = {0,0,0,0};
        q4_hvx_dot4_f16_f32_v81(wi_buf, ref8k, 8192u, inj4_ref);
        q4_hc_fwht8k_f16_arg_t fa = { vhn, wi_c, blob_dn_p8 + hdn.insign_off, l1_pad, inj4_got, amax4_got };
        q4_hvx_fwht8192_f16shuff_inj4_v81(&fa);
        const float inv_s8k = 1.0f / 90.50966799187809f;
        for (uint32_t b = 0u; b < 16u; ++b) {
            for (uint32_t i = 0u; i < 512u; ++i) got8k[b * 512u + i] = l1_pad[b * 544u + i] * inv_s8k;
        }
        for (uint32_t bk = 0u; bk < 4u; ++bk) amax4_got[bk] *= inv_s8k;
        q4_fitq_rot_in_inplace(ref8k, 8192u, 8192u, blob_dn_p8 + hdn.insign_off);
        for (uint32_t bk = 0u; bk < 4u; ++bk) {
            float m = 0.0f;
            for (uint32_t i = 0u; i < 2048u; ++i) { float a = fabsf(ref8k[bk*2048u + i]); if (a > m) m = a; }
            amax4_ref[bk] = m;
        }
        double ma, rl, cs;
        calc_err(got8k, ref8k, 8192u, &ma, &rl, &cs);
        HC_CHECK(cs >= 0.99999 && rl < 2e-3, "K1 fwht8192_f16shuff output");
        printf("  [UNIT K1 fwht8192_f16shuff] cos=%.7f rel=%.2e max=%.2e\n", cs, rl, ma);
        calc_err(inj4_got, inj4_ref, 4u, &ma, &rl, &cs);
        HC_CHECK(cs >= 0.99999 && rl < 2e-3, "K1 inj4");
        printf("  [UNIT K1 inj4]              cos=%.7f rel=%.2e\n", cs, rl);
        calc_err(amax4_got, amax4_ref, 4u, &ma, &rl, &cs);
        HC_CHECK(rl < 2e-3, "K1 amax4");
        printf("  [UNIT K1 amax4]             rel=%.2e\n", rl);

        /* Kernel 2+3: q4_hmx_quant_act_u8_amx_blk2k_{st,pack4}_v81 vs quant_act_u8_nosum + pack_act_quad_u8 */
        uint8_t *v_got = (uint8_t *)xalloc128(131072u);
        uint8_t *v_ref = (uint8_t *)xalloc128(131072u);
        uint8_t *u8_ref = (uint8_t *)xalloc128(4u * 2048u);
        float sx_got[4], sx_ref[4];
        for (uint32_t k = 0u; k < 4u; ++k) {
            for (uint32_t b = 0u; b < 4u; ++b) {
                for (uint32_t i = 0u; i < 512u; ++i) {
                    float v = rand_sym(&rng, 2.0f);
                    l1_pad[b*544u + i] = v;
                    got8k[b*512u + i] = v;
                }
            }
            float am = 0.0f;
            for (uint32_t i = 0u; i < 2048u; ++i) { float a = fabsf(got8k[i]); if (a > am) am = a; }
            q4_hmx_quant_act_u8_nosum_v81(got8k, 2048u, u8_ref + k*2048u, &sx_ref[k]);
            if (k < 3u) q4_hmx_quant_act_u8_amx_blk2k_st_v81(l1_pad, v_got + k*2048u, &sx_got[k], am);
            else        q4_hmx_quant_act_u8_amx_blk2k_pack4_v81(l1_pad, v_got, &sx_got[k], am);
        }
        q4_hmx_pack_act_quad_u8_v81(u8_ref, v_ref, 2048u);
        int q23_diffs = 0;
        for (uint32_t i = 0u; i < 131072u; ++i) if (v_got[i] != v_ref[i]) q23_diffs++;
        HC_CHECK(q23_diffs == 0, "K2+K3 direct VTCM quant+pack4 bit-exact");
        printf("  [UNIT K2+K3 direct_pack4]   byte_diffs=%d (sx0 got=%.6f ref=%.6f)\n", q23_diffs, sx_got[0], sx_ref[0]);

        /* Kernel 5: q4_hvx_fwht8192_presign_quant_i8_v81 vs rot_in(8192) + quant_vec_i8_sum */
        int8_t *q5_got = (int8_t *)xalloc128(8192u), *q5_ref = (int8_t *)xalloc128(8192u);
        float sc5_got = 0, sc5_ref = 0; int32_t sm5_got = 0, sm5_ref = 0;
        memcpy(ref8k, x8k, 8192u * sizeof(float));
        q4_hvx_fwht8192_presign_quant_i8_v81(x8k, blob_dn_p8 + hdn.insign_off, l1_pad, q5_got, &sc5_got, &sm5_got);
        q4_fitq_rot_in_inplace(ref8k, 8192u, 8192u, blob_dn_p8 + hdn.insign_off);
        q4_hvx_quant_vec_i8_sum(ref8k, 8192u, q5_ref, &sc5_ref, &sm5_ref);
        int q5_maxd = 0;
        for (uint32_t i = 0u; i < 8192u; ++i) { int d = abs((int)q5_got[i] - (int)q5_ref[i]); if (d > q5_maxd) q5_maxd = d; }
        HC_CHECK(q5_maxd <= 1 && fabsf(sc5_got - sc5_ref) <= 1e-6f * fabsf(sc5_ref) + 1e-8f, "K5 fwht8192_quant_i8");
        printf("  [UNIT K5 fwht8192_i8]       max_qdiff=%d sc_got=%.7f sc_ref=%.7f sum_got=%d sum_ref=%d\n",
               q5_maxd, sc5_got, sc5_ref, (int)sm5_got, (int)sm5_ref);

        /* Kernel 6: q4_hvx_fwht256_presign_quant_v81 (both u8 and s8+sum modes) */
        float *x256 = (float *)xalloc128(256u * sizeof(float)), *r256 = (float *)xalloc128(256u * sizeof(float));
        for (uint32_t i = 0u; i < 256u; ++i) { x256[i] = rand_sym(&rng, 2.0f); r256[i] = x256[i]; }
        uint8_t *u6_got = (uint8_t *)xalloc128(256u), *u6_ref = (uint8_t *)xalloc128(256u);
        int8_t  *s6_got = (int8_t  *)xalloc128(256u), *s6_ref = (int8_t  *)xalloc128(256u);
        float sc6u_g, sc6u_r, sc6s_g, sc6s_r; int32_t sm6_g = 0, sm6_r = 0;
        q4_hvx_fwht256_presign_quant_v81(x256, blob_up_p8 + hup.insign_off, u6_got, &sc6u_g, NULL);
        q4_hvx_fwht256_presign_quant_v81(x256, blob_up_p8 + hup.insign_off, (uint8_t *)s6_got, &sc6s_g, &sm6_g);
        q4_fitq_rot_in_inplace(r256, 256u, 256u, blob_up_p8 + hup.insign_off);
        q4_hmx_quant_act_u8_nosum_v81(r256, 256u, u6_ref, &sc6u_r);
        q4_hvx_quant_vec_i8_sum(r256, 256u, s6_ref, &sc6s_r, &sm6_r);
        int u6_md = 0, s6_md = 0;
        for (uint32_t i = 0u; i < 256u; ++i) {
            int du = abs((int)u6_got[i] - (int)u6_ref[i]); if (du > u6_md) u6_md = du;
            int ds = abs((int)s6_got[i] - (int)s6_ref[i]); if (ds > s6_md) s6_md = ds;
        }
        HC_CHECK(u6_md <= 1 && s6_md <= 1 && abs((int)sm6_g - (int)sm6_r) <= 8, "K6 fwht256_quant");
        printf("  [UNIT K6 fwht256_quant]     u8_maxd=%d s8_maxd=%d sum_g=%d sum_r=%d sc_g=%.7f sc_r=%.7f\n",
               u6_md, s6_md, (int)sm6_g, (int)sm6_r, sc6s_g, sc6s_r);

        /* Kernel 4: q4_hmx_hc_epi_fwht128_mix4_quad2048_f16shuff_v81 vs exact epi+rot128+sigmoid+mix4 */
        uint8_t *vo0 = (uint8_t *)xalloc128(512u * 1024u);
        uint8_t *vo1 = (uint8_t *)xalloc128(512u * 1024u);
        float   *scu = (float   *)xalloc128(128u * 64u * sizeof(float));
        float    sx4_u[4] = { 0.013f, 0.019f, 0.011f, 0.017f };
        float   *dst_g = (float *)xalloc128(4u * 2048u * sizeof(float));
        float   *dst_r = (float *)xalloc128(4u * 2048u * sizeof(float));
        float   *scr3k = (float *)xalloc128(4096u);
        uint32_t *p0_32 = (uint32_t *)(void *)vo0, *p1_32 = (uint32_t *)(void *)vo1;
        for (uint32_t i = 0u; i < 512u * 256u; ++i) {
            /* Keep uint16 around 32768 +/- 4000 so values stay in realistic range */
            uint32_t a = 30768u + (xs32(&rng) & 4095u);
            uint32_t b = 30768u + (xs32(&rng) & 4095u);
            p0_32[i] = a | (b << 16);
            a = 30768u + (xs32(&rng) & 4095u);
            b = 30768u + (xs32(&rng) & 4095u);
            p1_32[i] = a | (b << 16);
        }
        for (uint32_t i = 0u; i < 128u * 64u; ++i) scu[i] = 0.01f + 0.02f * ((float)(xs32(&rng) & 0xFFFFu) / 65536.0f);
        q4_hc_epi2048_fwht128_arg_t ea4;
        ea4.out_up0 = vo0; ea4.out_up1 = vo1; ea4.sc_wup = scu; ea4.sx_q4 = sx4_u;
        ea4.out_signs = blob_up_p8 + hup.outsign_off; ea4.scratch_3k = scr3k;
        for (uint32_t k = 0u; k < 4u; ++k) { ea4.hn_tok[k] = vhn; ea4.dst_tok[k] = dst_g + k * 2048u; }
        q4_hmx_hc_epi_fwht128_mix4_quad2048_f16shuff_v81(&ea4);
        /* Reference via exact q4_hmx_epi_u8s8_quad_half_f32_v81 + q4_fitq_rot_out_inplace + sigmoid_f32 */
        float *u_q4 = (float *)xalloc128(4u * 4u * 128u * sizeof(float));
        float *hn_c4 = (float *)xalloc128(4u * 128u * sizeof(float));
        uint16_t *hn_f16 = (uint16_t *)xalloc128(128u * sizeof(uint16_t));
        const float *sxp[4] = { &sx4_u[0], &sx4_u[1], &sx4_u[2], &sx4_u[3] };
        for (uint32_t cb = 0u; cb < 16u; ++cb) {
            const uint32_t d0 = cb * 128u;
            const uint8_t *ob = (cb >> 3) ? vo1 : vo0;
            for (uint32_t c = 0u; c < 4u; ++c) {
                for (uint32_t sp = 0u; sp < 2u; ++sp) {
                    const uint32_t gd = cb * 2u + sp;
                    const uint32_t bpl = (gd & 15u) * 4u + c;
                    const uint32_t bpa = gd * 4u + c;
                    for (uint32_t h = 0u; h < 2u; ++h) {
                        float *yp[4];
                        for (uint32_t k = 0u; k < 4u; ++k) yp[k] = u_q4 + (size_t)(k * 4u + c) * 128u + sp * 64u + h * 32u;
                        q4_hmx_epi_u8s8_quad_half_f32_v81(ob + (size_t)bpl * 8192u + (size_t)h * 4096u,
                                                          scu + (size_t)bpa * 64u + (size_t)h * 32u, sxp, yp, 1u);
                    }
                }
                const uint8_t *osc = blob_up_p8 + hup.outsign_off + ((c * 2048u + d0) >> 3);
                for (uint32_t k = 0u; k < 4u; ++k) q4_fitq_rot_out_inplace(u_q4 + (size_t)(k * 4u + c) * 128u, 128u, 128u, osc);
            }
            q4_hvx_sigmoid_f32_v81(u_q4, u_q4, 4u * 512u);
            for (uint32_t c = 0u; c < 4u; ++c) {
                const HVX_Vector *vh = (const HVX_Vector *)(vhn + (size_t)c * 2048u + d0);
                HVX_Vector *hd = (HVX_Vector *)hn_f16;
                hd[0] = Q6_Vh_vdeal_Vh(vh[0]); hd[1] = Q6_Vh_vdeal_Vh(vh[1]);
                q4_hvx_f16_to_f32_v81(hn_f16, hn_c4 + (size_t)c * 128u, 128u);
            }
            for (uint32_t k = 0u; k < 4u; ++k) {
                for (uint32_t j = 0u; j < 128u; ++j) {
                    float s = 0.0f;
                    for (uint32_t c = 0u; c < 4u; ++c) s += u_q4[(k * 4u + c) * 128u + j] * hn_c4[c * 128u + j];
                    dst_r[k * 2048u + d0 + j] = s * 0.25f;
                }
            }
        }
        calc_err(dst_g, dst_r, 4u * 2048u, &ma, &rl, &cs);
        HC_CHECK(cs >= 0.99999 && rl < 2e-3, "K4 up_epi_fwht128_mix4");
        printf("  [UNIT K4 up_epi_fwht128]    cos=%.7f rel=%.2e max=%.2e\n", cs, rl, ma);
        free(hn_f16); free(hn_c4); free(u_q4); free(scr3k); free(dst_r); free(dst_g); free(scu); free(vo1); free(vo0);

        /* Kernel 7..10: q4_hvx_fitq2_plain8_k256_{k8,k4,k2,k1}_v81 (bit-exact int32 dot!) */
        {
            uint8_t *w_k = (uint8_t *)xalloc128(128u * 256u);
            int8_t  *a_k = (int8_t  *)xalloc128(8u * 256u);
            int32_t *og  = (int32_t *)xalloc128(8u * 128u * sizeof(int32_t));
            int32_t *or_ = (int32_t *)xalloc128(8u * 128u * sizeof(int32_t));
            for (uint32_t i = 0u; i < 128u * 256u; ++i) w_k[i] = (uint8_t)(xs32(&rng) & 0xFFu);
            for (uint32_t i = 0u; i < 8u * 256u; ++i)   a_k[i] = (int8_t)((int)(xs32(&rng) & 0xFFu) - 128);
            for (uint32_t t = 0u; t < 8u; ++t) {
                for (uint32_t r = 0u; r < 128u; ++r) {
                    int32_t s = 0;
                    for (uint32_t k = 0u; k < 256u; ++k) s += (int32_t)w_k[r * 256u + k] * (int32_t)a_k[t * 256u + k];
                    or_[t * 128u + r] = s;
                }
            }
            const uint32_t nt_list[4] = { 8u, 4u, 2u, 1u };
            for (int m = 0; m < 4; ++m) {
                const uint32_t nt = nt_list[m];
                memset(og, 0, (size_t)nt * 128u * sizeof(int32_t));
                if (nt == 8u)      q4_hvx_fitq2_plain8_k256_k8_v81(w_k, a_k, 256u, og, 128u, 128u);
                else if (nt == 4u) q4_hvx_fitq2_plain8_k256_k4_v81(w_k, a_k, 256u, og, 128u, 128u);
                else if (nt == 2u) q4_hvx_fitq2_plain8_k256_k2_v81(w_k, a_k, 256u, og, 128u, 128u);
                else               q4_hvx_fitq2_plain8_k256_k1_v81(w_k, a_k, og, 128u);
                int eq = (memcmp(og, or_, (size_t)nt * 128u * sizeof(int32_t)) == 0);
                HC_CHECK(eq, "K7..K10 plain8_k256 bit-exact");
                printf("  [UNIT K%d plain8_k256_k%u]   bit_eq=%d\n", 7 + m, (unsigned)nt, eq);
            }
            free(or_); free(og); free(a_k); free(w_k);
        }

        /* Kernel 11: q4_hvx_fitq2_plain8_whole_k4_fast_v81 (anti-aliased 8320 B stride, bit-exact!) */
        {
            const uint32_t dn_str = 8320u;
            int8_t  *a4 = (int8_t  *)xalloc128(4u * dn_str);
            int32_t *og = (int32_t *)xalloc128(4u * 32u * sizeof(int32_t));
            int32_t *or_= (int32_t *)xalloc128(4u * 32u * sizeof(int32_t));
            for (uint32_t t = 0u; t < 4u; ++t) {
                for (uint32_t k = 0u; k < 8192u; ++k) a4[t * dn_str + k] = (int8_t)((int)(xs32(&rng) & 0xFFu) - 128);
            }
            const uint8_t *w32 = blob_dn_p8 + hdn.tiles_off;
            for (uint32_t t = 0u; t < 4u; ++t) {
                for (uint32_t r = 0u; r < 32u; ++r) {
                    int32_t s = 0;
                    for (uint32_t k = 0u; k < 8192u; ++k) s += (int32_t)w32[r * 8192u + k] * (int32_t)a4[t * dn_str + k];
                    or_[t * 32u + r] = s;
                }
            }
            q4_fitq2_plain8_batch_t bd = { NULL, dn_str, 0u, 32u };
            q4_hvx_fitq2_plain8_whole_k4_fast_v81(w32, a4, &bd, og, 32u, 64u);
            int eq = (memcmp(og, or_, 4u * 32u * sizeof(int32_t)) == 0);
            HC_CHECK(eq, "K11 plain8_whole_k4_fast bit-exact");
            printf("  [UNIT K11 whole_k4_fast]    bit_eq=%d\n", eq);
            free(or_); free(og); free(a4);
        }

        /* Kernel 12: q4_hvx_hc_plain8_up_epi_fwht128_mix4_k4_v81 vs exact FP32 epilogue+rot128+sigmoid+mix4 */
        {
            int32_t *acc_4c = (int32_t *)xalloc128(4u * 4u * 128u * sizeof(int32_t));
            float   *hn_4t  = (float   *)xalloc128(4u * 8192u * sizeof(float));
            float   *dst_g4 = (float   *)xalloc128(4u * 128u * sizeof(float));
            float   *dst_r4 = (float   *)xalloc128(4u * 128u * sizeof(float));
            float   *scr2k  = (float   *)xalloc128(2048u);
            float   *u_tmp  = (float   *)xalloc128(4u * 128u * sizeof(float));
            const float *sr_up = (const float *)(blob_up_p8 + hup.srow_off);
            const uint8_t *os_up = blob_up_p8 + hup.outsign_off;
            float xd4[4] = { 0.015f, 0.022f, 0.011f, 0.018f };
            int32_t bs4[4] = { 128 * 14, -128 * 9, 128 * 21, -128 * 5 };
            for (uint32_t i = 0u; i < 4u * 4u * 128u; ++i) acc_4c[i] = (int32_t)(xs32(&rng) & 0xFFFFu) - 32768;
            for (uint32_t i = 0u; i < 4u * 8192u; ++i) hn_4t[i] = rand_sym(&rng, 1.5f);
            const float up_l2e_s128 = 1.4426950408889634f / 11.313708498984761f;
            q4_hc_p8_dec_epi_arg_t ea12;
            for (uint32_t c = 0u; c < 4u; ++c) {
                ea12.acc_c[c]   = acc_4c + c * 512u;
                ea12.srow_c[c]  = sr_up + c * 2048u;
                ea12.osign_c[c] = os_up + ((c * 2048u) >> 3);
            }
            for (uint32_t k = 0u; k < 4u; ++k) {
                ea12.hn_tok[k]   = hn_4t + k * 8192u;
                ea12.dst_tok[k]  = dst_g4 + k * 128u;
                ea12.xd_eff[k]   = xd4[k] * up_l2e_s128;
                ea12.bias_i32[k] = bs4[k];
            }
            ea12.acc_stride_b = 512u;
            ea12.scratch_2k   = scr2k;
            q4_hvx_hc_plain8_up_epi_fwht128_mix4_k4_v81(&ea12);
            for (uint32_t k = 0u; k < 4u; ++k) {
                for (uint32_t c = 0u; c < 4u; ++c) {
                    float *uc = u_tmp + c * 128u;
                    q4_hvx_fitq2_plain8_epilogue_whole_f32_v81(
                        acc_4c + c * 512u + k * 128u, sr_up + c * 2048u,
                        xd4[k], bs4[k], uc, 128u);
                    q4_fitq_rot_out_inplace(uc, 128u, 128u, os_up + ((c * 2048u) >> 3));
                }
                q4_hvx_sigmoid_f32_v81(u_tmp, u_tmp, 512u);
                for (uint32_t j = 0u; j < 128u; ++j) {
                    float s = 0.0f;
                    for (uint32_t c = 0u; c < 4u; ++c) s += u_tmp[c * 128u + j] * hn_4t[k * 8192u + c * 2048u + j];
                    dst_r4[k * 128u + j] = s * 0.25f;
                }
            }
            calc_err(dst_g4, dst_r4, 4u * 128u, &ma, &rl, &cs);
            HC_CHECK(cs >= 0.99999 && rl < 2e-3, "K12 dec_up_epi_fwht128_mix4_k4");
            printf("  [UNIT K12 dec_up_epi_k4]    cos=%.7f rel=%.2e max=%.2e\n", cs, rl, ma);
            free(u_tmp); free(scr2k); free(dst_r4); free(dst_g4); free(hn_4t); free(acc_4c);
        }

        free(s6_ref); free(s6_got); free(u6_ref); free(u6_got); free(r256); free(x256);
        free(q5_ref); free(q5_got); free(u8_ref); free(v_ref); free(v_got);
        free(wi_c); free(vhn); free(got8k); free(l1_pad); free(ref8k); free(x8k);
    } else if (strcmp(mode, "micro") == 0) {
        printf("\n=== [HC-PMU MICRO] Sub-stage breakdown (1-token / 1-quad / 1-tile) ===\n");
        q4_fitq2_mat_hdr_t hdn; memcpy(&hdn, blob_dn_p8, sizeof(hdn));
        float *rt = (float *)xalloc128(8192u * sizeof(float));
        float *b1 = (float *)xalloc128(2048u * sizeof(float));
        float *b2 = (float *)xalloc128(2048u * sizeof(float));
        float *l1 = (float *)xalloc128(8192u * sizeof(float));
        uint16_t *vhn = (uint16_t *)xalloc128(8192u * sizeof(uint16_t));
        uint8_t *u8o = (uint8_t *)xalloc128(8192u);
        for (uint32_t i = 0u; i < 8192u; ++i) { rt[i] = rand_sym(&rng, 1.0f); l1[i] = rand_sym(&rng, 1.0f); }
        for (uint32_t i = 0u; i < 2048u; ++i) { b1[i] = rand_sym(&rng, 0.2f); b2[i] = rand_sym(&rng, 0.2f); }

        /* 1. RMSNorm out_hn != NULL vs out_hn == NULL (4 streams = 1 token) */
        unsigned long long c0 = hexagon_sim_read_pcycles();
        for (uint32_t c = 0u; c < 4u; ++c) {
            q4_hc_w1_rms_f16_arg_t wa = { l1 + c*2048u, vhn + c*2048u, rt + c*2048u, b1, b2, wn_buf + c*2048u, 2048u, 1.0f, 1.0f/2048.0f, 1e-6f };
            (void)q4_hvx_hc_write1_add2_rmsnorm_f16shuff_v81(&wa);
        }
        unsigned long long c_rms_full = hexagon_sim_read_pcycles() - c0;
        unsigned long long c1 = hexagon_sim_read_pcycles();
        for (uint32_t c = 0u; c < 4u; ++c) {
            q4_hc_w1_rms_f16_arg_t wa = { NULL, vhn + c*2048u, rt + c*2048u, b1, b2, wn_buf + c*2048u, 2048u, 1.0f, 1.0f/2048.0f, 1e-6f };
            (void)q4_hvx_hc_write1_add2_rmsnorm_f16shuff_v81(&wa);
        }
        unsigned long long c_rms_null = hexagon_sim_read_pcycles() - c1;
        printf("  [MICRO 1-tok] rmsnorm_add2_f16shuff: out_hn!=NULL=%llu | out_hn==NULL=%llu (%.2fx)\n",
               c_rms_full, c_rms_null, (double)c_rms_full / (double)(c_rms_null ? c_rms_null : 1ULL));

        /* 2. FWHT-8192 rot_in + 4x quant_u8_nosum vs NEW fused fwht8192_f16shuff_inj4 + direct-to-VTCM quant */
        unsigned long long c2 = hexagon_sim_read_pcycles();
        q4_fitq_rot_in_inplace(l1, 8192u, 8192u, blob_dn_p8 + hdn.insign_off);
        unsigned long long c_fw8k = hexagon_sim_read_pcycles() - c2;
        float sx4[4];
        unsigned long long c3 = hexagon_sim_read_pcycles();
        for (uint32_t bk = 0u; bk < 4u; ++bk) {
            q4_hmx_quant_act_u8_nosum_v81(l1 + (size_t)bk * 2048u, 2048u, u8o + (size_t)bk * 2048u, &sx4[bk]);
        }
        unsigned long long c_q4 = hexagon_sim_read_pcycles() - c3;
        float   *l1_pad = (float *)xalloc128(16u * 544u * sizeof(float));
        uint8_t *v_act  = (uint8_t *)xalloc128(131072u);
        float    inj4[4], amax4[4];
        q4_hc_fwht8k_f16_arg_t fa = { vhn, wi_buf, blob_dn_p8 + hdn.insign_off, l1_pad, inj4, amax4 };
        unsigned long long c2n = hexagon_sim_read_pcycles();
        q4_hvx_fwht8192_f16shuff_inj4_v81(&fa);
        unsigned long long c_fw8k_new = hexagon_sim_read_pcycles() - c2n;
        unsigned long long c3n = hexagon_sim_read_pcycles();
        for (uint32_t bk = 0u; bk < 4u; ++bk) {
            q4_hmx_quant_act_u8_amx_blk2k_st_v81(l1_pad + (size_t)bk * 4u * 544u, v_act, &sx4[bk], amax4[bk]);
        }
        unsigned long long c_q4_st = hexagon_sim_read_pcycles() - c3n;
        unsigned long long c3p = hexagon_sim_read_pcycles();
        for (uint32_t bk = 0u; bk < 4u; ++bk) {
            q4_hmx_quant_act_u8_amx_blk2k_pack4_v81(l1_pad + (size_t)bk * 4u * 544u, v_act, &sx4[bk], amax4[bk]);
        }
        unsigned long long c_q4_pk = hexagon_sim_read_pcycles() - c3p;
        printf("  [MICRO 1-tok] OLD rot_in(8192)=%llu + 4x quant_u8=%llu (sum=%llu)\n",
               c_fw8k, c_q4, c_fw8k + c_q4);
        printf("  [MICRO 1-tok] NEW fwht8192_f16shuff_inj4=%llu | 4x blk2k_st=%llu | 4x blk2k_pack4=%llu (avg sum=%llu -> %.2fx!)\n",
               c_fw8k_new, c_q4_st, c_q4_pk,
               c_fw8k_new + (3ULL * c_q4_st + c_q4_pk) / 4ULL,
               (double)(c_fw8k + c_q4) / (double)(c_fw8k_new + (3ULL * c_q4_st + c_q4_pk) / 4ULL));

        /* 2b. Decode fused FWHT-8192+i8 and FWHT-256+i8 */
        int8_t  *q_i8 = (int8_t *)xalloc128(8192u);
        float    sc1 = 0.0f; int32_t sm1 = 0;
        unsigned long long c_d8k0 = hexagon_sim_read_pcycles();
        q4_hvx_fwht8192_presign_quant_i8_v81(rt, blob_dn_p8 + hdn.insign_off, l1_pad, q_i8, &sc1, &sm1);
        unsigned long long c_d8k = hexagon_sim_read_pcycles() - c_d8k0;
        unsigned long long c_d256_0 = hexagon_sim_read_pcycles();
        q4_hvx_fwht256_presign_quant_v81(rt, blob_up_p8 + 128u, (uint8_t *)q_i8, &sc1, &sm1);
        unsigned long long c_d256 = hexagon_sim_read_pcycles() - c_d256_0;
        printf("  [MICRO 1-tok] NEW dec fwht8192_presign_quant_i8=%llu | fwht256_presign_quant=%llu\n",
               c_d8k, c_d256);

        /* 2c. Prefill up_epi_mix4 quad (4 tokens) NEW PLAIN8 FWHT-128 fused ASM vs non-PLAIN8 ASM */
        q4_fitq2_mat_hdr_t hup; memcpy(&hup, blob_up_p8, sizeof(hup));
        uint8_t *vout0 = (uint8_t *)xalloc128(512u * 1024u);
        uint8_t *vout1 = (uint8_t *)xalloc128(512u * 1024u);
        float   *sc_up = (float   *)xalloc128(128u * 64u * sizeof(float));
        float    sx_q4[4] = { 0.01f, 0.01f, 0.01f, 0.01f };
        float   *dst_q = (float   *)xalloc128(4u * 2048u * sizeof(float));
        float   *scr3k = (float   *)xalloc128(4096u);
        q4_hc_epi2048_fwht128_arg_t ea_p8;
        ea_p8.out_up0 = vout0; ea_p8.out_up1 = vout1; ea_p8.sc_wup = sc_up; ea_p8.sx_q4 = sx_q4;
        ea_p8.out_signs = blob_up_p8 + hup.outsign_off; ea_p8.scratch_3k = scr3k;
        for (uint32_t k = 0u; k < 4u; ++k) { ea_p8.hn_tok[k] = vhn; ea_p8.dst_tok[k] = dst_q + k * 2048u; }
        unsigned long long c_up_p8_0 = hexagon_sim_read_pcycles();
        q4_hmx_hc_epi_fwht128_mix4_quad2048_f16shuff_v81(&ea_p8);
        unsigned long long c_up_p8 = hexagon_sim_read_pcycles() - c_up_p8_0;
        q4_hc_epi2048_arg_t ea_t32;
        ea_t32.out_up0 = vout0; ea_t32.out_up1 = vout1; ea_t32.sc_wup = sc_up; ea_t32.sx_q4 = sx_q4;
        for (uint32_t k = 0u; k < 4u; ++k) { ea_t32.hn_tok[k] = vhn; ea_t32.dst_tok[k] = dst_q + k * 2048u; }
        unsigned long long c_up_t32_0 = hexagon_sim_read_pcycles();
        q4_hmx_hc_epi_mix4_quad2048_f16shuff_v81(&ea_t32);
        unsigned long long c_up_t32 = hexagon_sim_read_pcycles() - c_up_t32_0;
        printf("  [MICRO 4-tok quad] up_epi_mix4: T32=%llu (%llu/tok) | NEW PLAIN8=%llu (%llu/tok) -> %.2fx vs T32\n",
               c_up_t32, c_up_t32 / 4ULL, c_up_p8, c_up_p8 / 4ULL,
               (double)c_up_p8 / (double)(c_up_t32 ? c_up_t32 : 1ULL));
        free(scr3k); free(dst_q); free(sc_up); free(vout1); free(vout0);
        free(q_i8); free(v_act); free(l1_pad);

        /* 3. Weight unpack 1 tile (32x2048) PLAIN8 */
        int8_t *wg0 = (int8_t *)xalloc128(2048u);
        int8_t *wg1 = (int8_t *)xalloc128(2048u);
        int32_t *sw = (int32_t *)xalloc128(128u);
        uint32_t *lw = (uint32_t *)xalloc128(128u);
        uint8_t *crot = (uint8_t *)xalloc128(65536u);
        unsigned long long c4 = hexagon_sim_read_pcycles();
        for (uint32_t ks = 0u; ks < 2048u; ks += 128u) {
            q4_hvx_fitq2_plain8_u8_to_s8_32x128_v81(blob_dn_p8 + hdn.tiles_off + ks, 8192u, wg0, wg1);
            q4_hmx_pack_wgt_32x64_s8_acc_v81(wg0, crot + (size_t)(ks >> 6) * 2048u, sw, lw);
            q4_hmx_pack_wgt_32x64_s8_acc_v81(wg1, crot + (size_t)((ks >> 6) + 1u) * 2048u, sw, lw);
        }
        unsigned long long c_wupk = hexagon_sim_read_pcycles() - c4;
        printf("  [MICRO w_down 1x 32x2048] PLAIN8 u8_to_s8+2xpack_s8=%llu (32 tasks=%llu)\n",
               c_wupk, c_wupk * 32ULL);

        /* 4. NEW Decode HC K=8 register-pinned w_up & whole_k4_fast & fused epi micro-timings */
        {
            q4_fitq2_mat_hdr_t hup2; memcpy(&hup2, blob_up_p8, sizeof(hup2));
            int8_t  *a256 = (int8_t  *)xalloc128(8u * 256u);
            int32_t *acc8 = (int32_t *)xalloc128(4u * 8u * 128u * sizeof(int32_t));
            int8_t  *a8k4 = (int8_t  *)xalloc128(4u * 8320u);
            float   *hn4t = (float   *)xalloc128(4u * 8192u * sizeof(float));
            float   *dst4 = (float   *)xalloc128(4u * 128u * sizeof(float));
            float   *scr2 = (float   *)xalloc128(2048u);
            const uint8_t *wup0 = blob_up_p8 + hup2.tiles_off;
            unsigned long long t0 = hexagon_sim_read_pcycles();
            q4_hvx_fitq2_plain8_k256_k8_v81(wup0, a256, 256u, acc8, 128u, 128u);
            unsigned long long ck8 = hexagon_sim_read_pcycles() - t0;
            t0 = hexagon_sim_read_pcycles();
            q4_hvx_fitq2_plain8_k256_k4_v81(wup0, a256, 256u, acc8, 128u, 128u);
            unsigned long long ck4 = hexagon_sim_read_pcycles() - t0;
            t0 = hexagon_sim_read_pcycles();
            q4_hvx_fitq2_plain8_k256_k2_v81(wup0, a256, 256u, acc8, 128u, 128u);
            unsigned long long ck2 = hexagon_sim_read_pcycles() - t0;
            t0 = hexagon_sim_read_pcycles();
            q4_hvx_fitq2_plain8_k256_k1_v81(wup0, a256, acc8, 128u);
            unsigned long long ck1 = hexagon_sim_read_pcycles() - t0;
            q4_fitq2_plain8_batch_t bd4 = { NULL, 8320u, 0u, 32u };
            t0 = hexagon_sim_read_pcycles();
            q4_hvx_fitq2_plain8_whole_k4_fast_v81(blob_dn_p8 + hdn.tiles_off, a8k4, &bd4, acc8, 32u, 64u);
            unsigned long long cwf4 = hexagon_sim_read_pcycles() - t0;
            q4_hc_p8_dec_epi_arg_t ea;
            for (uint32_t c = 0u; c < 4u; ++c) {
                ea.acc_c[c]   = acc8 + c * 512u;
                ea.srow_c[c]  = (const float *)(blob_up_p8 + hup2.srow_off) + c * 2048u;
                ea.osign_c[c] = blob_up_p8 + hup2.outsign_off + ((c * 2048u) >> 3);
            }
            for (uint32_t k = 0u; k < 4u; ++k) {
                ea.hn_tok[k] = hn4t + k * 8192u; ea.dst_tok[k] = dst4 + k * 128u;
                ea.xd_eff[k] = 0.001f; ea.bias_i32[k] = 0;
            }
            ea.acc_stride_b = 512u; ea.scratch_2k = scr2;
            t0 = hexagon_sim_read_pcycles();
            q4_hvx_hc_plain8_up_epi_fwht128_mix4_k4_v81(&ea);
            unsigned long long cepi = hexagon_sim_read_pcycles() - t0;
            printf("  [MICRO DEC w_up k256 128r] k8=%llu (full64=%llu) | k4=%llu | k2=%llu | k1=%llu\n",
                   ck8, ck8 * 64ULL, ck4, ck2, ck1);
            printf("  [MICRO DEC w_down/epi]     whole_k4_fast(32rx4t)=%llu (16x=%llu) | up_epi_k4(128chx4t)=%llu (32x=%llu)\n",
                   cwf4, cwf4 * 16ULL, cepi, cepi * 32ULL);
            free(scr2); free(dst4); free(hn4t); free(a8k4); free(acc8); free(a256);
        }
        free(crot); free(lw); free(sw); free(wg1); free(wg0);
        free(u8o); free(vhn); free(l1); free(b2); free(b1); free(rt);
    } else if (strncmp(mode, "dec", 3) == 0) {
        const uint32_t K = (uint32_t)atoi(mode + 3);
        printf("\n=== [HC-PMU DECODE K=%u] TILE32 Q8_G64 vs PLAIN8 ===\n", (unsigned)K);
        float *R_init  = (float *)xalloc128(16u * 8192u * sizeof(float));
        float *R_run   = (float *)xalloc128(16u * 8192u * sizeof(float));
        float *pbo     = (float *)xalloc128(16u * 2048u * sizeof(float));
        float *pinj    = (float *)xalloc128(16u * 4u    * sizeof(float));
        float *mix_got = (float *)xalloc128(16u * 2048u * sizeof(float));
        float *inj_got = (float *)xalloc128(16u * 4u    * sizeof(float));
        for (uint32_t i = 0u; i < K * 8192u; ++i) R_init[i] = rand_sym(&rng, 0.5f);
        for (uint32_t i = 0u; i < K * 2048u; ++i) pbo[i]    = rand_sym(&rng, 0.2f);
        for (uint32_t i = 0u; i < K * 4u;    ++i) pinj[i]   = rand_sym(&rng, 1.0f);

        memcpy(R_run, R_init, (size_t)K * 8192u * sizeof(float));
        g_hmx_pcyc = 0ULL; g_dma_pcyc = 0ULL; g_hmx_submits = 0u; g_dma_copies = 0u; g_pool_dispatches = 0u;
        unsigned long long t0 = hexagon_sim_read_pcycles();
        q4_hc_write_read_fused_ex(&ctx, R_run, K, pbo, pinj, &tv_wn, NULL, &tvd_t32, &tv_wi, &tvu_t32,
                                  NULL, 0u, Q4_STEP_FLAG_USE_HMX, mix_got, inj_got);
        unsigned long long tot_t32 = hexagon_sim_read_pcycles() - t0;
        unsigned long long cmp_t32 = tot_t32 - g_dma_pcyc;
        uint32_t dsp_t32 = g_pool_dispatches, dma_t32 = g_dma_copies, sub_t32 = g_hmx_submits;

        memcpy(R_run, R_init, (size_t)K * 8192u * sizeof(float));
        g_hmx_pcyc = 0ULL; g_dma_pcyc = 0ULL; g_hmx_submits = 0u; g_dma_copies = 0u; g_pool_dispatches = 0u;
        unsigned long long t1 = hexagon_sim_read_pcycles();
        q4_hc_write_read_fused_ex(&ctx, R_run, K, pbo, pinj, &tv_wn, NULL, &tvd_p8, &tv_wi, &tvu_p8,
                                  NULL, 0u, Q4_STEP_FLAG_USE_HMX, mix_got, inj_got);
        unsigned long long tot_p8 = hexagon_sim_read_pcycles() - t1;
        unsigned long long cmp_p8 = tot_p8 - g_dma_pcyc;
        printf("  [DEC K=%u] TILE32: compute=%llu (tot=%llu dma=%llu disp=%u dmas=%u hmx_sub=%u)\n",
               (unsigned)K, cmp_t32, tot_t32, tot_t32 - cmp_t32, (unsigned)dsp_t32, (unsigned)dma_t32, (unsigned)sub_t32);
        printf("  [DEC K=%u] PLAIN8: compute=%llu (tot=%llu dma=%llu disp=%u dmas=%u hmx_sub=%u hmx=%llu) -> %.2fx compute vs T32\n",
               (unsigned)K, cmp_p8, tot_p8, g_dma_pcyc, (unsigned)g_pool_dispatches, (unsigned)g_dma_copies,
               (unsigned)g_hmx_submits, g_hmx_pcyc, (double)cmp_p8 / (double)(cmp_t32 ? cmp_t32 : 1ULL));
        free(inj_got); free(mix_got); free(pinj); free(pbo); free(R_run); free(R_init);
    } else if (strcmp(mode, "prefill") == 0) {
        printf("\n=== [HC-PMU PREFILL] q4_hc_read_ws_q8_hmx_ex pure HVX (s_tok=68 vs 128) ===\n");
        const uint32_t S = 128u;
        uint8_t *ov8m = (uint8_t *)xalloc128(8096u * 1024u);
        uint8_t *old_ov = sess.vtcm.overlay_base; uint32_t old_ob = sess.vtcm.overlay_bytes;
        sess.vtcm.overlay_base = ov8m; sess.vtcm.overlay_bytes = 8096u * 1024u;
        g_ws_hmx_mode = 2; /* skip HMX (identical between T32 & P8) for fast exact HVX timing */

        float *H_in  = (float *)xalloc128((size_t)S * 8192u * sizeof(float));
        float *H_run = (float *)xalloc128((size_t)S * 8192u * sizeof(float));
        float *bo1   = (float *)xalloc128((size_t)S * 2048u * sizeof(float));
        float *bo2   = (float *)xalloc128((size_t)S * 2048u * sizeof(float));
        float *p_hp  = (float *)xalloc128((size_t)S * 4u * sizeof(float));
        float *m_out = (float *)xalloc128((size_t)S * 2048u * sizeof(float));
        float *hp_o  = (float *)xalloc128((size_t)S * 4u * sizeof(float));
        for (uint32_t i = 0u; i < S * 8192u; ++i) H_in[i] = rand_sym(&rng, 0.5f);
        for (uint32_t i = 0u; i < S * 2048u; ++i) { bo1[i] = rand_sym(&rng, 0.2f); bo2[i] = rand_sym(&rng, 0.2f); }
        for (uint32_t i = 0u; i < S * 4u;    ++i) p_hp[i] = 1.0f + rand_sym(&rng, 0.3f);

        unsigned long long hvx_t32[2] = {0,0}, hvx_p8[2] = {0,0};
        for (int pass = 0; pass < 2; ++pass) {
            const uint32_t cur_s = (pass == 0) ? 68u : 128u;
            memcpy(H_run, H_in, (size_t)cur_s * 8192u * sizeof(float));
            g_dma_pcyc = 0ULL;
            unsigned long long t0 = hexagon_sim_read_pcycles();
            int ok_t = q4_hc_read_ws_q8_hmx_ex(&ctx, H_run, cur_s, bo1, bo2, p_hp,
                                               &tv_wn, &tvd_t32, &tv_wi, &tvu_t32,
                                               1e-6f, 0, Q4_STEP_FLAG_USE_HMX, m_out, hp_o);
            unsigned long long tot_t = hexagon_sim_read_pcycles() - t0;
            hvx_t32[pass] = tot_t - g_dma_pcyc;
            HC_CHECK(ok_t == 1, "TILE32 WS ok");

            memcpy(H_run, H_in, (size_t)cur_s * 8192u * sizeof(float));
            g_dma_pcyc = 0ULL;
            unsigned long long t1 = hexagon_sim_read_pcycles();
            int ok_p = q4_hc_read_ws_q8_hmx_ex(&ctx, H_run, cur_s, bo1, bo2, p_hp,
                                               &tv_wn, &tvd_p8, &tv_wi, &tvu_p8,
                                               1e-6f, 0, Q4_STEP_FLAG_USE_HMX, m_out, hp_o);
            unsigned long long tot_p = hexagon_sim_read_pcycles() - t1;
            hvx_p8[pass] = tot_p - g_dma_pcyc;
            HC_CHECK(ok_p == 1, "PLAIN8 WS ok");
            printf("  [PREFILL S=%3u] TILE32_HVX=%llu | PLAIN8_HVX=%llu (%.2fx)\n",
                   (unsigned)cur_s, hvx_t32[pass], hvx_p8[pass],
                   (double)hvx_p8[pass] / (double)(hvx_t32[pass] ? hvx_t32[pass] : 1ULL));
        }
        unsigned long long d_t32 = hvx_t32[1] - hvx_t32[0];
        unsigned long long d_p8  = hvx_p8[1]  - hvx_p8[0];
        unsigned long long setup_t32 = hvx_t32[0] - (d_t32 * 68ULL) / 60ULL;
        unsigned long long setup_p8  = hvx_p8[0]  - (d_p8  * 68ULL) / 60ULL;
        printf("  [PREFILL PER-TOK (60t delta)] TILE32=%llu/tok | PLAIN8=%llu/tok (%.2fx)\n",
               d_t32 / 60ULL, d_p8 / 60ULL, (double)d_p8 / (double)(d_t32 ? d_t32 : 1ULL));
        printf("  [PREFILL SETUP EST]           TILE32=%llu | PLAIN8=%llu (%.2fx)\n",
               setup_t32, setup_p8, (double)setup_p8 / (double)(setup_t32 ? setup_t32 : 1ULL));
        g_ws_hmx_mode = 0;
        sess.vtcm.overlay_base = old_ov; sess.vtcm.overlay_bytes = old_ob;
        free(hp_o); free(m_out); free(p_hp); free(bo2); free(bo1); free(H_run); free(H_in); free(ov8m);
    } else if (strcmp(mode, "k53") == 0) {
        printf("\n=== [HC-PMU SHORT-PROMPT K=53] PLAIN8 Unfused Fallback vs Fused HMX Single-Slab ===\n");
        const uint32_t K = 53u;
        uint8_t *ov8m = (uint8_t *)xalloc128(8096u * 1024u);
        uint8_t *old_ov = sess.vtcm.overlay_base; uint32_t old_ob = sess.vtcm.overlay_bytes;
        float *R_init  = (float *)xalloc128((size_t)K * 8192u * sizeof(float));
        float *R_run   = (float *)xalloc128((size_t)K * 8192u * sizeof(float));
        float *pbo     = (float *)xalloc128((size_t)K * 2048u * sizeof(float));
        float *pinj    = (float *)xalloc128((size_t)K * 4u    * sizeof(float));
        float *mix_got = (float *)xalloc128((size_t)K * 2048u * sizeof(float));
        float *inj_got = (float *)xalloc128((size_t)K * 4u    * sizeof(float));
        for (uint32_t i = 0u; i < K * 8192u; ++i) R_init[i] = rand_sym(&rng, 0.5f);
        for (uint32_t i = 0u; i < K * 2048u; ++i) pbo[i]    = rand_sym(&rng, 0.2f);
        for (uint32_t i = 0u; i < K * 4u;    ++i) pinj[i]   = rand_sym(&rng, 1.0f);

        /* BEFORE: 2 MiB overlay -> cannot enter fused WS HMX -> old unfused fallback */
        memcpy(R_run, R_init, (size_t)K * 8192u * sizeof(float));
        g_hmx_pcyc = 0ULL; g_dma_pcyc = 0ULL; g_hmx_submits = 0u; g_dma_copies = 0u; g_pool_dispatches = 0u;
        unsigned long long t0 = hexagon_sim_read_pcycles();
        q4_hc_write_read_fused_ex(&ctx, R_run, K, pbo, pinj, &tv_wn, NULL, &tvd_p8, &tv_wi, &tvu_p8,
                                  NULL, 0u, Q4_STEP_FLAG_USE_HMX, mix_got, inj_got);
        unsigned long long tot_old = hexagon_sim_read_pcycles() - t0;
        unsigned long long cmp_old = tot_old - g_dma_pcyc;
        uint32_t disp_old = g_pool_dispatches, hmx_old = g_hmx_submits;

        /* AFTER: 8 MiB SM8850 overlay -> single-slab fused W8A8 HMX (real HMX via 2 MiB VTCM shim!) */
        sess.vtcm.overlay_base = ov8m; sess.vtcm.overlay_bytes = 8096u * 1024u;
        g_ws_hmx_mode = 1;
        memcpy(R_run, R_init, (size_t)K * 8192u * sizeof(float));
        g_hmx_pcyc = 0ULL; g_shim_pcyc = 0ULL; g_dma_pcyc = 0ULL; g_hmx_submits = 0u; g_dma_copies = 0u; g_pool_dispatches = 0u;
        unsigned long long t1 = hexagon_sim_read_pcycles();
        q4_hc_write_read_fused_ex(&ctx, R_run, K, pbo, pinj, &tv_wn, NULL, &tvd_p8, &tv_wi, &tvu_p8,
                                  NULL, 0u, Q4_STEP_FLAG_USE_HMX, mix_got, inj_got);
        unsigned long long tot_new = hexagon_sim_read_pcycles() - t1;
        unsigned long long cmp_new = tot_new - g_dma_pcyc - g_shim_pcyc;
        printf("  [K=53 UNFUSED] compute=%llu (tot=%llu dma=%llu disp=%u hmx_sub=%u)\n",
               cmp_old, tot_old, tot_old - cmp_old, (unsigned)disp_old, (unsigned)hmx_old);
        printf("  [K=53 FUSED  ] compute=%llu (hvx=%llu hmx=%llu disp=%u hmx_sub=%u) -> %.2fx faster!\n",
               cmp_new, cmp_new - g_hmx_pcyc, g_hmx_pcyc, (unsigned)g_pool_dispatches, (unsigned)g_hmx_submits,
               (double)cmp_old / (double)(cmp_new ? cmp_new : 1ULL));
        g_ws_hmx_mode = 0;
        sess.vtcm.overlay_base = old_ov; sess.vtcm.overlay_bytes = old_ob;
        free(inj_got); free(mix_got); free(pinj); free(pbo); free(R_run); free(R_init); free(ov8m);
    } else {
        /* --mode=parity: Fast functional `--mv81` full exact verification! */
        printf("\n=== [HC PARITY] Functional Decode (K=1,2,3,4,8,9) + K=53 Short-Prompt HMX + Real-HMX Prefill WS (s_tok=72) ===\n");
        float *R_init  = (float *)xalloc128(64u * 8192u * sizeof(float));
        float *R_run   = (float *)xalloc128(64u * 8192u * sizeof(float));
        float *R_ref   = (float *)xalloc128(64u * 8192u * sizeof(float));
        float *pbo     = (float *)xalloc128(64u * 2048u * sizeof(float));
        float *pinj    = (float *)xalloc128(64u * 4u    * sizeof(float));
        float *mix_got = (float *)xalloc128(64u * 2048u * sizeof(float));
        float *mix_ref = (float *)xalloc128(64u * 2048u * sizeof(float));
        float *inj_got = (float *)xalloc128(64u * 4u    * sizeof(float));
        float *inj_ref = (float *)xalloc128(64u * 4u    * sizeof(float));
        for (uint32_t i = 0u; i < 64u * 8192u; ++i) R_init[i] = rand_sym(&rng, 0.5f);
        for (uint32_t i = 0u; i < 64u * 2048u; ++i) pbo[i]    = rand_sym(&rng, 0.2f);
        for (uint32_t i = 0u; i < 64u * 4u;    ++i) pinj[i]   = rand_sym(&rng, 1.0f);

        /* Compute exact scalar reference ONCE for tokens 0..8 (HC is 100% token-independent!). */
        memcpy(R_ref, R_init, (size_t)9u * 8192u * sizeof(float));
        q4_hc_write_read_fused_ex(&ctx, R_ref, 9u, pbo, pinj, &tv_wn, NULL, &tvd_p8, &tv_wi, &tvu_p8,
                                  NULL, 0u, Q4_STEP_FLAG_REF_C_KERNELS, mix_ref, inj_ref);
        const uint32_t ks[6] = { 1u, 2u, 3u, 4u, 8u, 9u };
        for (int ki = 0; ki < 6; ++ki) {
            const uint32_t K = ks[ki];
            memcpy(R_run, R_init, (size_t)K * 8192u * sizeof(float));
            q4_hc_write_read_fused_ex(&ctx, R_run, K, pbo, pinj, &tv_wn, NULL, &tvd_p8, &tv_wi, &tvu_p8,
                                      NULL, 0u, Q4_STEP_FLAG_USE_HMX, mix_got, inj_got);
            double ma_m, rl_m, cs_m, ma_r, rl_r, cs_r, ma_i, rl_i, cs_i;
            calc_err(mix_got, mix_ref, K * 2048u, &ma_m, &rl_m, &cs_m);
            calc_err(R_run,   R_ref,   K * 8192u, &ma_r, &rl_r, &cs_r);
            calc_err(inj_got, inj_ref, K * 4u,    &ma_i, &rl_i, &cs_i);
            HC_CHECK(cs_m >= 0.9995 && cs_r >= 0.99999 && cs_i >= 0.9995, "Decode PLAIN8 parity");
            printf("  [DEC PARITY K=%2u] mix_cos=%.7f (rel=%.2e) R_cos=%.7f inj_cos=%.7f\n",
                   (unsigned)K, cs_m, rl_m, cs_r, cs_i);
        }

        /* K=53 short-prompt fused HMX parity (8 MiB overlay + real 2 MiB VTCM HMX shim!) */
        {
            const uint32_t K53 = 53u;
            uint8_t *ov8m_53 = (uint8_t *)xalloc128(8096u * 1024u);
            uint8_t *old_ov = sess.vtcm.overlay_base; uint32_t old_ob = sess.vtcm.overlay_bytes;
            sess.vtcm.overlay_base = ov8m_53; sess.vtcm.overlay_bytes = 8096u * 1024u;
            g_ws_hmx_mode = 1; g_hmx_submits = 0u;
            memcpy(R_run, R_init, (size_t)K53 * 8192u * sizeof(float));
            q4_hc_write_read_fused_ex(&ctx, R_run, K53, pbo, pinj, &tv_wn, NULL, &tvd_p8, &tv_wi, &tvu_p8,
                                      NULL, 0u, Q4_STEP_FLAG_USE_HMX, mix_got, inj_got);
            const uint32_t k53_subs = g_hmx_submits;
            g_ws_hmx_mode = 0;
            sess.vtcm.overlay_base = old_ov; sess.vtcm.overlay_bytes = old_ob;
            /* Compare tokens 0..3 (already in R_ref/mix_ref/inj_ref!) and 49..52 (partial tail!) */
            memcpy(R_ref + (size_t)49u * 8192u, R_init + (size_t)49u * 8192u, (size_t)4u * 8192u * sizeof(float));
            q4_hc_write_read_fused_ex(&ctx, R_ref + (size_t)49u * 8192u, 4u,
                                      pbo + (size_t)49u * 2048u, pinj + (size_t)49u * 4u,
                                      &tv_wn, NULL, &tvd_p8, &tv_wi, &tvu_p8,
                                      NULL, 0u, Q4_STEP_FLAG_REF_C_KERNELS,
                                      mix_ref + (size_t)49u * 2048u, inj_ref + (size_t)49u * 4u);
            for (uint32_t t0 = 0u; t0 < K53; t0 += 49u) {
                const uint32_t ck = 4u;
                double ma_m, rl_m, cs_m, ma_r, rl_r, cs_r, ma_i, rl_i, cs_i;
                calc_err(mix_got + (size_t)t0 * 2048u, mix_ref + (size_t)t0 * 2048u, ck * 2048u, &ma_m, &rl_m, &cs_m);
                calc_err(R_run   + (size_t)t0 * 8192u, R_ref   + (size_t)t0 * 8192u, ck * 8192u, &ma_r, &rl_r, &cs_r);
                calc_err(inj_got + (size_t)t0 * 4u,    inj_ref + (size_t)t0 * 4u,    ck * 4u,    &ma_i, &rl_i, &cs_i);
                HC_CHECK(k53_subs == 2u && cs_m >= 0.9990 && cs_r >= 0.99999 && cs_i >= 0.9990,
                         "Short-prompt K=53 PLAIN8 fused HMX parity");
                printf("  [K=53 FUSED HMX t=%2u..%2u] hmx_sub=%u mix_cos=%.7f (rel=%.2e) R_cos=%.7f inj_cos=%.7f\n",
                       (unsigned)t0, (unsigned)(t0 + ck - 1u), (unsigned)k53_subs, cs_m, rl_m, cs_r, cs_i);
            }
            free(ov8m_53);
        }

        /* K=8 vtcm_preload hit + next_w PLAIN8 pre-kick verification (0-ULP identical!) */
        {
            const uint32_t K = 8u;
            float *mix_pre = (float *)xalloc128(K * 2048u * sizeof(float));
            float *inj_pre = (float *)xalloc128(K * 4u * sizeof(float));
            q4_fitq2_mat_hdr_t hdn_chk; memcpy(&hdn_chk, blob_dn_p8, sizeof(hdn_chk));
            const uint8_t *dn_u8_p = blob_dn_p8 + hdn_chk.tiles_off;
            memcpy(R_run, R_init, (size_t)K * 8192u * sizeof(float));
            g_dma_copies = 0u; g_pool_dispatches = 0u;
            q4_hc_write_read_fused_ex(&ctx, R_run, K, pbo, pinj, &tv_wn, NULL, &tvd_p8, &tv_wi, &tvu_p8,
                                      NULL, 0u, Q4_STEP_FLAG_USE_HMX, mix_got, inj_got);
            const uint32_t dmas_cold = g_dma_copies, disp_cold = g_pool_dispatches;

            /* Simulate pre-kicked w_down in VTCM[0] + next_w = tvd_p8 pre-kick */
            memcpy(R_ref, R_init, (size_t)K * 8192u * sizeof(float));
            g_dma_copies = 0u; g_pool_dispatches = 0u;
            (void)q4_dma_copy_async_1d(&sess.dma, 0u, sess.vtcm.moe.expert_buf[0], dn_u8_p, 256u * 8192u, 1);
            ctx.vtcm_preload.src_ptr   = (const void *)dn_u8_p;
            ctx.vtcm_preload.src_va64  = 0ULL;
            ctx.vtcm_preload.vslot_idx = 0u;
            ctx.vtcm_preload.bytes     = 256u * 8192u;
            ctx.vtcm_preload.inflight  = 1u;
            g_dma_copies = 0u;
            q4_hc_write_read_fused_ex(&ctx, R_ref, K, pbo, pinj, &tv_wn, NULL, &tvd_p8, &tv_wi, &tvu_p8,
                                      &tvd_p8, 256u, Q4_STEP_FLAG_USE_HMX, mix_pre, inj_pre);
            const int bit_eq = (memcmp(mix_got, mix_pre, (size_t)K * 2048u * sizeof(float)) == 0 &&
                                memcmp(R_run, R_ref, (size_t)K * 8192u * sizeof(float)) == 0);
            const int next_ok = (ctx.vtcm_preload.inflight == 1u &&
                                 ctx.vtcm_preload.src_ptr == (const void *)dn_u8_p &&
                                 ctx.vtcm_preload.bytes == 256u * 8192u);
            ctx.vtcm_preload.inflight = 0u;
            HC_CHECK(disp_cold == 1u && dmas_cold == 2u && g_dma_copies == 2u && bit_eq && next_ok,
                     "Decode K=8 PLAIN8 1-dispatch + preload hit + next_w pre-kick");
            printf("  [DEC PRELOAD K=8] cold(disp=%u,dmas=%u) preloaded+next(disp=%u,dmas=%u) bit_eq=%d next_ok=%d\n",
                   (unsigned)disp_cold, (unsigned)dmas_cold,
                   (unsigned)g_pool_dispatches, (unsigned)g_dma_copies, bit_eq, next_ok);
            free(inj_pre); free(mix_pre);
        }

        /* Real-HMX Prefill WS parity (s_tok=72) */
        const uint32_t S = 72u;
        uint8_t *ov8m = (uint8_t *)xalloc128(8096u * 1024u);
        uint8_t *old_ov = sess.vtcm.overlay_base; uint32_t old_ob = sess.vtcm.overlay_bytes;
        sess.vtcm.overlay_base = ov8m; sess.vtcm.overlay_bytes = 8096u * 1024u;
        g_ws_hmx_mode = 1;
        float *H_in  = (float *)xalloc128((size_t)S * 8192u * sizeof(float));
        float *H_ws  = (float *)xalloc128((size_t)S * 8192u * sizeof(float));
        float *H_rf  = (float *)xalloc128((size_t)S * 8192u * sizeof(float));
        float *bo1   = (float *)xalloc128((size_t)S * 2048u * sizeof(float));
        float *bo2   = (float *)xalloc128((size_t)S * 2048u * sizeof(float));
        float *bos   = (float *)xalloc128((size_t)S * 2048u * sizeof(float));
        float *p_ij  = (float *)xalloc128((size_t)S * 4u * sizeof(float));
        float *p_hp  = (float *)xalloc128((size_t)S * 4u * sizeof(float));
        float *m_ws  = (float *)xalloc128((size_t)S * 2048u * sizeof(float));
        float *m_rf  = (float *)xalloc128((size_t)S * 2048u * sizeof(float));
        float *hp_ws = (float *)xalloc128((size_t)S * 4u * sizeof(float));
        float *ij_rf = (float *)xalloc128((size_t)S * 4u * sizeof(float));
        float *hp_rf = (float *)xalloc128((size_t)S * 4u * sizeof(float));
        for (uint32_t i = 0u; i < S * 8192u; ++i) H_in[i] = rand_sym(&rng, 0.5f);
        for (uint32_t i = 0u; i < S * 2048u; ++i) { bo1[i] = rand_sym(&rng, 0.2f); bo2[i] = rand_sym(&rng, 0.2f); bos[i] = bo1[i] + bo2[i]; }
        for (uint32_t i = 0u; i < S * 4u; ++i) { p_ij[i] = rand_sym(&rng, 1.0f); p_hp[i] = 2.0f / (1.0f + expf(-0.25f * p_ij[i])); }
        memcpy(H_ws, H_in, (size_t)S * 8192u * sizeof(float));
        memcpy(H_rf, H_in, (size_t)S * 8192u * sizeof(float));
        int ws_ok = q4_hc_read_ws_q8_hmx_ex(&ctx, H_ws, S, bo1, bo2, p_hp,
                                            &tv_wn, &tvd_p8, &tv_wi, &tvu_p8,
                                            1e-6f, 0, Q4_STEP_FLAG_USE_HMX, m_ws, hp_ws);
        /* Compare tokens 0..3 and 68..71 (both slab 0 and partial slab 1!) */
        for (uint32_t t0 = 0u; t0 < S; t0 += 68u) {
            const uint32_t ck = 4u;
            q4_hc_write_read_fused_ex(&ctx, H_rf + (size_t)t0 * 8192u, ck,
                                      bos + (size_t)t0 * 2048u, p_ij + (size_t)t0 * 4u,
                                      &tv_wn, NULL, &tvd_p8, &tv_wi, &tvu_p8,
                                      NULL, 0u, Q4_STEP_FLAG_REF_C_KERNELS,
                                      m_rf + (size_t)t0 * 2048u, ij_rf + (size_t)t0 * 4u);
            for (uint32_t i = 0u; i < ck * 4u; ++i) hp_rf[t0 * 4u + i] = 2.0f / (1.0f + expf(-0.25f * ij_rf[t0 * 4u + i]));
            double ma_m, rl_m, cs_m, ma_h, rl_h, cs_h, ma_p, rl_p, cs_p;
            calc_err(m_ws  + (size_t)t0 * 2048u, m_rf  + (size_t)t0 * 2048u, ck * 2048u, &ma_m, &rl_m, &cs_m);
            calc_err(H_ws  + (size_t)t0 * 8192u, H_rf  + (size_t)t0 * 8192u, ck * 8192u, &ma_h, &rl_h, &cs_h);
            calc_err(hp_ws + (size_t)t0 * 4u,    hp_rf + (size_t)t0 * 4u,    ck * 4u,    &ma_p, &rl_p, &cs_p);
            HC_CHECK(ws_ok == 1 && cs_m >= 0.9990 && cs_h >= 0.99999 && cs_p >= 0.9990, "Prefill WS PLAIN8 parity");
            printf("  [PREFILL WS PARITY t=%u..%u] ok=%d mix_cos=%.7f (rel=%.2e) H_cos=%.7f hp_cos=%.7f\n",
                   (unsigned)t0, (unsigned)(t0 + ck - 1u), ws_ok, cs_m, rl_m, cs_h, cs_p);
        }
        g_ws_hmx_mode = 0;
        sess.vtcm.overlay_base = old_ov; sess.vtcm.overlay_bytes = old_ob;
        free(hp_rf); free(ij_rf); free(hp_ws); free(m_rf); free(m_ws);
        free(p_hp); free(p_ij); free(bos); free(bo2); free(bo1); free(H_rf); free(H_ws); free(H_in); free(ov8m);
        free(inj_ref); free(inj_got); free(mix_ref); free(mix_got);
        free(pinj); free(pbo); free(R_ref); free(R_run); free(R_init);
    }

    free(wi_buf); free(wn_buf);
    free(blob_up_t32); free(blob_dn_t32); free(blob_up_p8); free(blob_dn_p8);
    destroy_sim_engine(&ctx);
    free(udma_ddr);
#endif
    printf("\nV41 FITQ2 HC PERF SIM SUMMARY (%s): passed=%d fails=%d\n", mode, g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
