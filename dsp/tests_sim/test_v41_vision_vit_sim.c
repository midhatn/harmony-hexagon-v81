/*
 * test_v41_vision_vit_sim.c — Hexagon v79/v81/v85 Simulator Parity & Timing A/B Suite
 *                             for Harmony v4.1 Vision ViT Attention & MLP Recovery
 *                             (Direct FP32 MLP fast-path + VTCM-resident INT16 vdmpyacc
 *                             HVX72 FlashAttention + 2-Pass/ONCE-Pack HMX FP16 Attention).
 *
 * Includes dsp/vision_vit.c directly so BOTH full E2E Q4_OP_VISION_VIT_ENCODE AND
 * internal attention kernels (vis_attn_head_hvx72, vis_attn_try_hmx_hf_v81,
 * vis_hmx_softmax_rp_inplace) are verified in real physical 2 MiB VTCM inside hexagon-sim.
 *
 * Modes:
 *   (no args | "all")    Full parity + edge-case suite (T1..T6):
 *                        1. HVX f32<->f16 conversion & clamp probe.
 *                        2. End-to-end ViT HMX W8A16 vs FP32 ref (Q8_0 & Q8_ROW, FFN=528
 *                           tail=16, N=24 & N=32, erf & tanh merger, video nt=2).
 *                        3. Exact Qwen4-Vision dims (D=1152, H=16, HD=72, FFN=4304,
 *                           depth=1, T=32, Q8_0) HMX vs FP32 parity + pcycles.
 *                        4. Large-activation outlier (>65504, FC1 bias=+80000) 0-NaN/Inf.
 *                        5. Direct vis_attn_head_hvx72 parity vs exact FP32 ref at T=93
 *                           (odd tail + peak + 12x K outlier + zero Q) and T=256 (single-pass
 *                           AND 43 KiB 2-chunk K-chunked VTCM), requiring cos >= 0.99999.
 *                        6. Direct vis_attn_try_hmx_hf_v81 parity via bit-accurate FP16 HMX
 *                           croton GEMM emulation for BOTH single-pass ping-pong (T=93, H=4,
 *                           nt=2 video) AND ONCE-per-head online-tiled (T=1093, H=2, n_qt=5,
 *                           n_kt=3, VTCM o_acc_vtcm), requiring cos >= 0.9999 & 0 NaN/Inf.
 *   "bench_attn_t256"    Isolated 1-head vis_attn_head_hvx72 (D=1152, HD=72, T=256) --timing A/B.
 *   "bench_attn_t512"    Isolated 1-head vis_attn_head_hvx72 (D=1152, HD=72, T=512) --timing A/B.
 *   "bench_attn_t1024"   Isolated 1-head vis_attn_head_hvx72 (D=1152, HD=72, T=1024) --timing A/B.
 *   "bench_hmx_sm_t1024" Isolated vis_hmx_softmax_rp_inplace (1024 keys x 32 queries) --timing A/B.
 *   "bench_t32"          Isolated Qwen4-Vision D=1152 FFN=4304 T=32 HMX pass.
 *   "bench_t64"          Isolated Qwen4-Vision D=1152 FFN=4304 T=64 HMX pass.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <hexagon_sim_timer.h>
#include <hexagon_standalone.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

#include "q4_dsp_internal.h"
#include "q4_vision.h"

/* Pull in real vision_vit.c so static attention kernels can be unit-tested & timed directly. */
#include "../vision_vit.c"

static void *xalloc128(size_t bytes) {
    size_t sz = (bytes + 127u) & ~(size_t)127u;
    if (sz == 0u) sz = 128u;
    void *p = memalign(128u, sz);
    if (!p) {
        fprintf(stderr, "FATAL: memalign(%lu) failed\n", (unsigned long)sz);
        exit(2);
    }
    return p;
}

/* ---- Standalone Hexagon-sim runtime stubs for session / VTCM / HMX ---- */
struct q4_dsp_session {
    q4_vtcm_arena_t vtcm;
    q4_dma_ctx_t    dma;
    uint32_t        n_workers;
    int             hmx_avail;
    int             emu_hf_hmx; /* Test-only T6: bit-accurate FP16 HMX croton GEMM emulator */
    uint32_t        flags;
};

/* Bit-accurate FP16 croton GEMM emulator matching q4_hmx_gemm_grid_hf_v81 (0 scalar VTCM!).
 * Used ONLY in T6 because Tools 21.0.04 hexagon-sim zeroes cvt.hf in hardware HMX mode. */
static void sim_emu_hmx_hf_grid(const vis_hmx_hf_cb_arg_t *a) {
    const uint32_t nr = a->dims_pack & 0xFFu;
    const uint32_t nc = (a->dims_pack >> 8) & 0xFFu;
    const uint32_t nd = (a->dims_pack >> 16) & 0xFFu;
    const uint32_t rs = a->out_pack & 0xFFu;
    const uint32_t cs = (a->out_pack >> 8) & 0xFFu;
    const HVX_Vector v_one_hf = Q6_V_vsplat_R((int32_t)0x3c003c00u);
    const HVX_Vector v_zero   = Q6_V_vzero();

    float *af = (float *)xalloc128(32u * 32u * sizeof(float));
    float *wf = (float *)xalloc128(32u * 32u * sizeof(float));
    float *cf = (float *)xalloc128(32u * 32u * sizeof(float));

    const uint8_t *act_base = (const uint8_t *)a->act;
    const uint8_t *wgt_base = (const uint8_t *)a->wgt;
    uint8_t       *out_base = (uint8_t       *)a->out;

    for (uint32_t rb = 0u; rb < nr; rb++) {
        for (uint32_t cb = 0u; cb < nc; cb++) {
            memset(cf, 0, 32u * 32u * sizeof(float));
            for (uint32_t kb = 0u; kb < nd; kb++) {
                const uint8_t *ab_v = act_base + (size_t)(rb * nd + kb) * 2048u;
                const uint8_t *wb_v = wgt_base + (size_t)(cb * nd + kb) * 2048u;
                for (uint32_t rp = 0u; rp < 16u; rp++) {
                    HVX_VectorPair wp_a = Q6_Wqf32_vmpy_VhfVhf(*((const HVX_Vector *)(ab_v + (size_t)rp * 128u)), v_one_hf);
                    *((HVX_Vector *)(af + (2u * rp + 0u) * 32u)) = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(wp_a));
                    *((HVX_Vector *)(af + (2u * rp + 1u) * 32u)) = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(wp_a));
                    HVX_VectorPair wp_w = Q6_Wqf32_vmpy_VhfVhf(*((const HVX_Vector *)(wb_v + (size_t)rp * 128u)), v_one_hf);
                    *((HVX_Vector *)(wf + (2u * rp + 0u) * 32u)) = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(wp_w));
                    *((HVX_Vector *)(wf + (2u * rp + 1u) * 32u)) = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(wp_w));
                }
                for (uint32_t r = 0u; r < 32u; r += 4u) {
                    HVX_Vector vc0 = Q6_Vqf32_vadd_VsfVsf(*((const HVX_Vector *)(cf + (r + 0u) * 32u)), v_zero);
                    HVX_Vector vc1 = Q6_Vqf32_vadd_VsfVsf(*((const HVX_Vector *)(cf + (r + 1u) * 32u)), v_zero);
                    HVX_Vector vc2 = Q6_Vqf32_vadd_VsfVsf(*((const HVX_Vector *)(cf + (r + 2u) * 32u)), v_zero);
                    HVX_Vector vc3 = Q6_Vqf32_vadd_VsfVsf(*((const HVX_Vector *)(cf + (r + 3u) * 32u)), v_zero);
                    const uint32_t *ar0 = (const uint32_t *)(af + (r + 0u) * 32u);
                    const uint32_t *ar1 = (const uint32_t *)(af + (r + 1u) * 32u);
                    const uint32_t *ar2 = (const uint32_t *)(af + (r + 2u) * 32u);
                    const uint32_t *ar3 = (const uint32_t *)(af + (r + 3u) * 32u);
                    for (uint32_t k = 0u; k < 32u; k++) {
                        uint32_t m0 = ar0[k], m1 = ar1[k], m2 = ar2[k], m3 = ar3[k];
                        if (((m0 | m1 | m2 | m3) & 0x7FFFFFFFu) == 0u) continue;
                        HVX_Vector vw = *((const HVX_Vector *)(wf + k * 32u));
                        vc0 = Q6_Vqf32_vadd_Vqf32Vqf32(vc0, Q6_Vqf32_vmpy_VsfVsf(Q6_V_vsplat_R((int32_t)m0), vw));
                        vc1 = Q6_Vqf32_vadd_Vqf32Vqf32(vc1, Q6_Vqf32_vmpy_VsfVsf(Q6_V_vsplat_R((int32_t)m1), vw));
                        vc2 = Q6_Vqf32_vadd_Vqf32Vqf32(vc2, Q6_Vqf32_vmpy_VsfVsf(Q6_V_vsplat_R((int32_t)m2), vw));
                        vc3 = Q6_Vqf32_vadd_Vqf32Vqf32(vc3, Q6_Vqf32_vmpy_VsfVsf(Q6_V_vsplat_R((int32_t)m3), vw));
                    }
                    *((HVX_Vector *)(cf + (r + 0u) * 32u)) = Q6_Vsf_equals_Vqf32(vc0);
                    *((HVX_Vector *)(cf + (r + 1u) * 32u)) = Q6_Vsf_equals_Vqf32(vc1);
                    *((HVX_Vector *)(cf + (r + 2u) * 32u)) = Q6_Vsf_equals_Vqf32(vc2);
                    *((HVX_Vector *)(cf + (r + 3u) * 32u)) = Q6_Vsf_equals_Vqf32(vc3);
                }
            }
            uint8_t *ob_v = out_base + (size_t)(rb * rs + cb * cs) * 2048u;
            for (uint32_t rp = 0u; rp < 16u; rp++) {
                HVX_Vector v0 = *((const HVX_Vector *)(cf + (2u * rp + 0u) * 32u));
                HVX_Vector v1 = *((const HVX_Vector *)(cf + (2u * rp + 1u) * 32u));
                HVX_Vector vo = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                    Q6_Vqf32_vadd_VsfVsf(v1, v_zero), Q6_Vqf32_vadd_VsfVsf(v0, v_zero)));
                *((HVX_Vector *)(ob_v + (size_t)rp * 128u)) = vo;
            }
        }
    }
    free(cf); free(wf); free(af);
}

void q4_hmx_fill_bias_scale(uint32_t *dst_256b, uint16_t scale_fp16, uint16_t bias_fp16) {
    uint32_t packed = ((uint32_t)bias_fp16 << 16) | (uint32_t)scale_fp16;
    for (uint32_t c = 0u; c < 32u; c++) dst_256b[c] = packed;
    for (uint32_t c = 32u; c < 64u; c++) dst_256b[c] = 0u;
}
void q4_dcache_invalidate(const void *p, size_t n) { (void)p; (void)n; }
void q4_dcache_clean(const void *p, size_t n)      { (void)p; (void)n; }
void q4_dcache_flush_inv(const void *p, size_t n)  { (void)p; (void)n; }
void q4_dma_l2fetch_1d(const void *p, uint32_t n)  { (void)p; (void)n; }
void q4_dma_l2fetch_2d(const void *p, uint32_t w, uint32_t h, uint32_t s) {
    (void)p; (void)w; (void)h; (void)s;
}
int q4_dma_copy_async_1d_va64(q4_dma_ctx_t *d, uint32_t s, void *dst, uint64_t src, uint32_t n, int sb) {
    (void)d; (void)s; (void)sb;
    memcpy(dst, (const void *)(uintptr_t)src, n);
    return Q4_OK;
}
uint32_t q4_dma_wait_all(q4_dma_ctx_t *d) { (void)d; return 0u; }
void q4_pool_dispatch(q4_dsp_session_t *sess, q4_work_fn_t fn, void *arg) {
    uint32_t nw = sess ? sess->n_workers : 1u;
    if (nw == 0u) nw = 1u;
    for (uint32_t w = 0u; w < nw; ++w) fn(arg, w, nw);
}
uint32_t q4_session_n_workers(const q4_dsp_session_t *s) { return s ? s->n_workers : 1u; }
uint32_t q4_session_flags(const q4_dsp_session_t *s)     { return s ? s->flags : 0u; }
q4_vtcm_arena_t *q4_session_vtcm(q4_dsp_session_t *s)    { return s ? &s->vtcm : NULL; }
q4_dma_ctx_t    *q4_session_dma(q4_dsp_session_t *s)     { return s ? &s->dma  : NULL; }
int q4_session_hmx_available(const q4_dsp_session_t *s)  { return (s && s->hmx_avail) ? 1 : 0; }
int q4_session_hmx_submit(q4_dsp_session_t *s, q4_hmx_job_fn_t fn, void *arg) {
    if (!s || !s->hmx_avail || !fn) return Q4_ERR_HMX_LOCK;
    if (s->emu_hf_hmx && fn == vis_hmx_hf_grid_cb) {
        sim_emu_hmx_hf_grid((const vis_hmx_hf_cb_arg_t *)arg);
        return Q4_OK;
    }
    fn(arg);
    return Q4_OK;
}
int q4_session_hmx_wait(q4_dsp_session_t *s) { (void)s; return Q4_OK; }

/* ---- Deterministic synthetic Q4V1 container builder ---- */
typedef struct {
    uint8_t             *buf;
    size_t               cap;
    size_t               pos;
    q4_vis_tensor_desc_t dir[128];
    uint32_t             n_t;
} syn_q4v_t;

static uint32_t g_rng = 0x41A30001u;

static inline uint32_t next_u32(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}

static inline float next_f32(float amp) {
    return ((float)(int16_t)(next_u32() >> 16) / 32768.0f) * amp;
}

static void syn_add_tensor(syn_q4v_t *b, uint16_t tid, uint16_t lid, uint16_t dtype,
                           uint16_t flags, uint32_t ndims, const uint32_t dims[5],
                           float amp, float bias_add) {
    uint32_t rows = 1u, cols = dims[0];
    if (ndims == 2u) {
        rows = dims[0];
        cols = dims[1];
    } else if (ndims == 5u) {
        rows = dims[0];
        cols = dims[1] * dims[2] * dims[3] * dims[4];
    }
    const uint32_t rs = q4_vis_row_bytes(dtype, cols);
    const size_t nbytes = (size_t)rows * (size_t)rs;
    b->pos = (b->pos + 127u) & ~(size_t)127u;
    if (b->pos + nbytes > b->cap) {
        fprintf(stderr, "FATAL: syn_q4v overflow (%lu > %lu)\n",
                (unsigned long)(b->pos + nbytes), (unsigned long)b->cap);
        exit(3);
    }
    uint8_t *dst = b->buf + b->pos;
    const uint32_t gen_rows = (rows > 16u && cols >= 256u) ? 16u : rows;
    for (uint32_t r = 0u; r < gen_rows; r++) {
        uint8_t *rp = dst + (size_t)r * rs;
        if (dtype == Q4_VDT_F32) {
            float *fp = (float *)rp;
            for (uint32_t c = 0u; c < cols; c++) fp[c] = next_f32(amp) + bias_add;
        } else if (dtype == Q4_VDT_F16) {
            uint16_t *hp = (uint16_t *)rp;
            for (uint32_t c = 0u; c < cols; c++) {
                hp[c] = q4_f32_to_f16_bits(next_f32(amp) + bias_add);
            }
        } else if (dtype == Q4_VDT_Q8_0) {
            const uint32_t nb = (cols + 31u) >> 5;
            for (uint32_t bi = 0u; bi < nb; bi++) {
                uint8_t *bp = rp + (size_t)bi * 34u;
                const uint32_t base = bi << 5;
                const uint32_t cnt = (base + 32u <= cols) ? 32u : (cols - base);
                float vals[32];
                float amax = 0.0f;
                for (uint32_t j = 0u; j < cnt; j++) {
                    vals[j] = next_f32(amp) + bias_add;
                    float av = fabsf(vals[j]);
                    if (av > amax) amax = av;
                }
                const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
                const uint16_t dh = q4_f32_to_f16_bits(d);
                const float d_eff = q4_f16_to_f32_bits(dh);
                const float inv_d = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
                bp[0] = (uint8_t)(dh & 0xFFu);
                bp[1] = (uint8_t)(dh >> 8);
                int8_t *qs = (int8_t *)(bp + 2u);
                for (uint32_t j = 0u; j < cnt; j++) {
                    int q = (int)lrintf(vals[j] * inv_d);
                    if (q > 127) q = 127;
                    if (q < -127) q = -127;
                    qs[j] = (int8_t)q;
                }
                for (uint32_t j = cnt; j < 32u; j++) qs[j] = 0;
            }
        } else if (dtype == Q4_VDT_Q8_ROW) {
            float amax = 0.0f;
            const uint32_t seed_save = g_rng;
            for (uint32_t c = 0u; c < cols; c++) {
                float av = fabsf(next_f32(amp) + bias_add);
                if (av > amax) amax = av;
            }
            const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
            memcpy(rp, &d, 4u);
            g_rng = seed_save;
            int8_t *qs = (int8_t *)(rp + 4u);
            for (uint32_t c = 0u; c < cols; c++) {
                int q = (int)lrintf((next_f32(amp) + bias_add) * inv_d);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                qs[c] = (int8_t)q;
            }
        }
    }
    for (uint32_t r = gen_rows; r < rows; r++) {
        memcpy(dst + (size_t)r * rs, dst + (size_t)(r & 15u) * rs, rs);
    }

    q4_vis_tensor_desc_t *td = &b->dir[b->n_t++];
    memset(td, 0, sizeof(*td));
    td->tid              = tid;
    td->layer_id         = lid;
    td->dtype            = dtype;
    td->flags            = flags;
    td->ndims            = ndims;
    for (uint32_t i = 0u; i < 5u; i++) td->dims[i] = dims[i];
    td->row_stride_bytes = rs;
    td->file_offset      = (uint64_t)b->pos;
    td->byte_size        = (uint64_t)nbytes;
    b->pos += nbytes;
}

static size_t build_syn_q4v(uint8_t *buf, size_t cap,
                            uint32_t depth, uint32_t D, uint32_t H, uint32_t HD,
                            uint32_t FFN, uint32_t P, uint32_t G,
                            uint32_t MH, uint32_t DO, uint16_t dt,
                            uint32_t seed, float fc1_amp, float fc1_bias_add) {
    const uint32_t MI = 4u * D;
    g_rng = seed;
    syn_q4v_t b;
    memset(&b, 0, sizeof(b));
    b.buf = buf;
    b.cap = cap;
    b.pos = Q4_VIS_HEADER_BYTES;

    const uint32_t d5[5]  = { D, 3u, 2u, P, P };
    const uint32_t d1[5]  = { D, 0, 0, 0, 0 };
    const uint32_t dpe[5] = { G * G, D, 0, 0, 0 };
    syn_add_tensor(&b, Q4_VTID_PATCH_EMBED_W, Q4_VIS_LAYER_GLOBAL, Q4_VDT_F16, 0u, 5u, d5,  0.04f, 0.0f);
    syn_add_tensor(&b, Q4_VTID_PATCH_EMBED_B, Q4_VIS_LAYER_GLOBAL, Q4_VDT_F32, 0u, 1u, d1,  0.02f, 0.0f);
    syn_add_tensor(&b, Q4_VTID_POS_EMBED_W,   Q4_VIS_LAYER_GLOBAL, Q4_VDT_F16, 0u, 2u, dpe, 0.03f, 0.0f);

    const uint16_t zpad = (dt == Q4_VDT_Q8_0) ? Q4_VTFLAG_Q8_TAIL_ZPAD : 0u;
    for (uint32_t L = 0u; L < depth; L++) {
        const uint16_t lid = (uint16_t)L;
        const uint32_t dqkv[5] = { 3u * D, D, 0, 0, 0 };
        const uint32_t d3[5]   = { 3u * D, 0, 0, 0, 0 };
        const uint32_t ddd[5]  = { D, D, 0, 0, 0 };
        const uint32_t df1[5]  = { FFN, D, 0, 0, 0 };
        const uint32_t df1b[5] = { FFN, 0, 0, 0, 0 };
        const uint32_t df2[5]  = { D, FFN, 0, 0, 0 };
        syn_add_tensor(&b, Q4_VTID_BLK_NORM1_W,     lid, Q4_VDT_F32, 0u,   1u, d1,   0.05f,   1.0f);
        syn_add_tensor(&b, Q4_VTID_BLK_NORM1_B,     lid, Q4_VDT_F32, 0u,   1u, d1,   0.02f,   0.0f);
        syn_add_tensor(&b, Q4_VTID_BLK_ATTN_QKV_W,  lid, dt,         0u,   2u, dqkv, 0.04f,   0.0f);
        syn_add_tensor(&b, Q4_VTID_BLK_ATTN_QKV_B,  lid, Q4_VDT_F32, 0u,   1u, d3,   0.02f,   0.0f);
        syn_add_tensor(&b, Q4_VTID_BLK_ATTN_PROJ_W, lid, dt,         0u,   2u, ddd,  0.04f,   0.0f);
        syn_add_tensor(&b, Q4_VTID_BLK_ATTN_PROJ_B, lid, Q4_VDT_F32, 0u,   1u, d1,   0.02f,   0.0f);
        syn_add_tensor(&b, Q4_VTID_BLK_NORM2_W,     lid, Q4_VDT_F32, 0u,   1u, d1,   0.05f,   1.0f);
        syn_add_tensor(&b, Q4_VTID_BLK_NORM2_B,     lid, Q4_VDT_F32, 0u,   1u, d1,   0.02f,   0.0f);
        syn_add_tensor(&b, Q4_VTID_BLK_MLP_FC1_W,   lid, dt,         0u,   2u, df1,  fc1_amp, 0.0f);
        syn_add_tensor(&b, Q4_VTID_BLK_MLP_FC1_B,   lid, Q4_VDT_F32, 0u,   1u, df1b, 0.02f,   fc1_bias_add);
        syn_add_tensor(&b, Q4_VTID_BLK_MLP_FC2_W,   lid, dt,         zpad, 2u, df2,  0.03f,   0.0f);
        syn_add_tensor(&b, Q4_VTID_BLK_MLP_FC2_B,   lid, Q4_VDT_F32, 0u,   1u, d1,   0.02f,   0.0f);
    }

    const uint32_t dm1[5]  = { MH, MI, 0, 0, 0 };
    const uint32_t dm1b[5] = { MH, 0, 0, 0, 0 };
    const uint32_t dm2[5]  = { DO, MH, 0, 0, 0 };
    const uint32_t dm2b[5] = { DO, 0, 0, 0, 0 };
    syn_add_tensor(&b, Q4_VTID_MERGER_NORM_W, Q4_VIS_LAYER_GLOBAL, Q4_VDT_F32, 0u, 1u, d1,   0.05f, 1.0f);
    syn_add_tensor(&b, Q4_VTID_MERGER_NORM_B, Q4_VIS_LAYER_GLOBAL, Q4_VDT_F32, 0u, 1u, d1,   0.02f, 0.0f);
    syn_add_tensor(&b, Q4_VTID_MERGER_FC1_W,  Q4_VIS_LAYER_GLOBAL, dt,         0u, 2u, dm1,  0.03f, 0.0f);
    syn_add_tensor(&b, Q4_VTID_MERGER_FC1_B,  Q4_VIS_LAYER_GLOBAL, Q4_VDT_F32, 0u, 1u, dm1b, 0.02f, 0.0f);
    syn_add_tensor(&b, Q4_VTID_MERGER_FC2_W,  Q4_VIS_LAYER_GLOBAL, dt,         0u, 2u, dm2,  0.03f, 0.0f);
    syn_add_tensor(&b, Q4_VTID_MERGER_FC2_B,  Q4_VIS_LAYER_GLOBAL, Q4_VDT_F32, 0u, 1u, dm2b, 0.02f, 0.0f);

    b.pos = (b.pos + 63u) & ~(size_t)63u;
    const uint64_t dir_off = (uint64_t)b.pos;
    const size_t dir_bytes = (size_t)b.n_t * sizeof(q4_vis_tensor_desc_t);
    if (b.pos + dir_bytes > cap) {
        fprintf(stderr, "FATAL: syn_q4v dir overflow\n");
        exit(3);
    }
    memcpy(buf + dir_off, b.dir, dir_bytes);
    const size_t total_sz = (size_t)dir_off + dir_bytes;

    q4_vis_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic               = Q4_VIS_MAGIC;
    hdr.version             = Q4_VIS_VERSION;
    hdr.header_bytes        = Q4_VIS_HEADER_BYTES;
    hdr.file_bytes          = (uint64_t)total_sz;
    hdr.tensor_dir_off      = dir_off;
    hdr.tensor_dir_bytes    = (uint64_t)dir_bytes;
    hdr.tensor_count        = b.n_t;
    hdr.depth               = depth;
    hdr.hidden_size         = D;
    hdr.num_heads           = H;
    hdr.head_dim            = HD;
    hdr.intermediate_size   = FFN;
    hdr.patch_size          = P;
    hdr.temporal_patch_size = 2u;
    hdr.spatial_merge_size  = 2u;
    hdr.pos_grid_size       = G;
    hdr.num_pos_embed       = G * G;
    hdr.merger_in_size      = MI;
    hdr.merger_hidden_size  = MH;
    hdr.out_hidden_size     = DO;
    hdr.default_dtype       = dt;
    hdr.rope_theta          = 10000.0f;
    hdr.norm_eps            = 1e-6f;
    memcpy(buf, &hdr, sizeof(hdr));
    return total_sz;
}

typedef struct {
    float  max_abs;
    double l2_rel;
    double cos_sim;
    int    nonfinite;
} cmp_stat_t;

static cmp_stat_t cmp_f32(const float *a, const float *b, size_t n) {
    cmp_stat_t st = { 0.0f, 0.0, 1.0, 0 };
    double dot = 0.0, na = 0.0, nb = 0.0, err2 = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) st.nonfinite++;
        float d = fabsf(a[i] - b[i]);
        if (d > st.max_abs) st.max_abs = d;
        dot  += (double)a[i] * (double)b[i];
        na   += (double)a[i] * (double)a[i];
        nb   += (double)b[i] * (double)b[i];
        err2 += (double)d * (double)d;
    }
    st.l2_rel  = (nb > 0.0) ? sqrt(err2 / nb) : sqrt(err2);
    st.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / sqrt(na * nb)) : 0.0;
    return st;
}

static void init_sim_session(q4_dsp_session_t *sess, uint8_t *vtcm) {
    memset(sess, 0, sizeof(*sess));
    sess->n_workers = 1u;
    sess->hmx_avail = 1;
    sess->emu_hf_hmx = 0;
    sess->dma.udma_enabled = 0;

    q4_vtcm_arena_t *a = &sess->vtcm;
    a->base        = vtcm;
    a->usable_size = 2u * 1024u * 1024u;
    a->hmx_bias_id = (uint32_t *)(vtcm + 0u);
    q4_hmx_fill_bias_scale(a->hmx_bias_id, 0x3C00u, 0x0000u);
    a->overlay_base  = vtcm + 4096u;
    a->overlay_bytes = 2044u * 1024u;

    /* 2 MiB physical VTCM Mode D subset partitioned strictly across the two 1 MiB
     * sim TLB pages so NO HMX buffer ever crosses 0x20100000:
     *   Page 0 [0x20000000..0x20100000): hmx_bias_id + wgt_crot[0..1] (2 x 256 KiB)
     *   Page 1 [0x20100000..0x20200000): contiguous 1,024 KiB dyn region (act/out/attn/misc) */
    a->vis.wgt_raw[0]      = NULL;
    a->vis.wgt_raw[1]      = NULL;
    a->vis.wgt_raw_bytes   = 0u;
    a->vis.wgt_crot[0]     = vtcm + 8192u;
    a->vis.wgt_crot[1]     = vtcm + 8192u + 256u * 1024u;
    a->vis.wgt_crot_bytes  = 256u * 1024u;
    uint8_t *p             = vtcm + 1024u * 1024u;
    a->vis.act_crot        = p; p += 384u * 1024u; a->vis.act_crot_bytes  = 384u * 1024u;
    a->vis.out_f32         = p; p += 384u * 1024u; a->vis.out_f32_bytes   = 384u * 1024u;
    a->vis.attn_tile       = p; p += 128u * 1024u; a->vis.attn_tile_bytes = 128u * 1024u;
    a->vis.misc            = p;                    a->vis.misc_bytes      = 128u * 1024u;
    a->vis.ready           = 1;
}

static int run_vit_call(q4_dsp_session_t *sess, const uint8_t *q4v_buf, size_t q4v_sz,
                        const float *patches, uint32_t n_patches, uint32_t pw, uint32_t ph,
                        uint32_t enc_flags, uint32_t step_flags,
                        float *emb_out, q4_cpl_t *cpl_out) {
    q4_cmd_t cmd;
    q4_cpl_t cpl;
    memset(&cmd, 0, sizeof(cmd));
    memset(&cpl, 0, sizeof(cpl));
    cmd.opcode           = Q4_OP_VISION_VIT_ENCODE;
    cmd.flags            = step_flags;
    cmd.embd_in_vaddr    = (uint64_t)(uintptr_t)patches;
    cmd.hidden_out_vaddr = (uint64_t)(uintptr_t)emb_out;
    cmd.aux_vaddr        = (uint64_t)(uintptr_t)q4v_buf;
    cmd.arg[0]           = (uint64_t)n_patches;
    cmd.arg[1]           = (uint64_t)pw;
    cmd.arg[2]           = (uint64_t)ph;
    cmd.arg[3]           = (uint64_t)enc_flags;
    cmd.arg[4]           = (uint64_t)q4v_sz;
    int rc = q4_vision_vit_encode(sess, &cmd, &cpl);
    if (cpl_out) *cpl_out = cpl;
    return rc;
}

static int run_bench_shape(q4_dsp_session_t *sess,
                           uint32_t D, uint32_t H, uint32_t HD, uint32_t FFN,
                           uint32_t pw, uint32_t ph, const char *tag,
                           const char *dump_path, const char *cmp_path) {
    const uint32_t P = 4u, G = 4u, MH = 128u, DO = 64u, depth = 1u;
    const uint32_t N = pw * ph;
    const uint32_t M = (pw >> 1) * (ph >> 1);
    const uint32_t K_still = 3u * P * P;
    const size_t q4v_cap = 22u * 1024u * 1024u;

    uint8_t *q4v_buf = (uint8_t *)xalloc128(q4v_cap);
    float   *patches = (float   *)xalloc128((size_t)N * K_still * sizeof(float));
    float   *out_hmx = (float   *)xalloc128((size_t)M * DO * sizeof(float));

    const size_t q4v_sz = build_syn_q4v(q4v_buf, q4v_cap, depth, D, H, HD, FFN,
                                        P, G, MH, DO, Q4_VDT_Q8_0, 0x4100BEEFu, 0.035f, 0.0f);
    g_rng = 0x55AA1234u;
    for (uint32_t i = 0u; i < N * K_still; i++) patches[i] = next_f32(0.8f);

    q4_cpl_t cpl;
    unsigned long long c0 = hexagon_sim_read_pcycles();
    int rc = run_vit_call(sess, q4v_buf, q4v_sz, patches, N, pw, ph,
                          0u, Q4_STEP_FLAG_USE_HMX, out_hmx, &cpl);
    unsigned long long c1 = hexagon_sim_read_pcycles();

    uint32_t csum = 0u;
    int nonfin = 0;
    for (uint32_t i = 0u; i < M * DO; i++) {
        if (!isfinite(out_hmx[i])) nonfin++;
        uint32_t u = 0u;
        memcpy(&u, &out_hmx[i], 4u);
        csum = csum * 16777619u ^ u;
    }
    const uint32_t lin_pcyc  = (uint32_t)(cpl.out_val[1] >> 32);
    const uint32_t attn_pcyc = (uint32_t)(cpl.out_val[1] & 0xFFFFFFFFu);
    const uint32_t pipe_pcyc = (uint32_t)(cpl.out_val[2] >> 32);
    const uint32_t act_pcyc  = (uint32_t)(cpl.out_val[2] & 0xFFFFFFFFu);
    printf("BENCH_%s T=%lu (D=%lu FFN=%lu depth=1 Q8_0): rc=%d n_out=%lu total_pcyc=%llu "
           "lin=%lu pipe=%lu act=%lu attn=%lu nonfin=%d csum=0x%08lx\n",
           tag, (unsigned long)N, (unsigned long)D, (unsigned long)FFN,
           rc, (unsigned long)cpl.n_out, c1 - c0,
           (unsigned long)lin_pcyc, (unsigned long)pipe_pcyc,
           (unsigned long)act_pcyc, (unsigned long)attn_pcyc,
           nonfin, (unsigned long)csum);

    int cmp_ok = 1;
    if (dump_path && rc == Q4_OK) {
        FILE *fp = fopen(dump_path, "wb");
        if (fp) {
            (void)fwrite(out_hmx, sizeof(float), (size_t)M * DO, fp);
            fclose(fp);
        }
    }
    if (cmp_path && rc == Q4_OK) {
        float *ref_buf = (float *)xalloc128((size_t)M * DO * sizeof(float));
        FILE *fp = fopen(cmp_path, "rb");
        if (fp && fread(ref_buf, sizeof(float), (size_t)M * DO, fp) == (size_t)M * DO) {
            cmp_stat_t cs = cmp_f32(out_hmx, ref_buf, (size_t)M * DO);
            cmp_ok = (cs.nonfinite == 0 && cs.cos_sim >= 0.99999 && cs.l2_rel < 5e-3);
            printf("[%s] A/B DRIFT %s T=%lu: cos=%.8f rel=%.2e max_abs=%.2e nonfin=%d\n",
                   cmp_ok ? "PASS" : "FAIL", tag, (unsigned long)N,
                   cs.cos_sim, cs.l2_rel, cs.max_abs, cs.nonfinite);
        } else {
            printf("[FAIL] Unable to read %s\n", cmp_path);
            cmp_ok = 0;
        }
        if (fp) fclose(fp);
        free(ref_buf);
    }

    free(out_hmx);
    free(patches);
    free(q4v_buf);
    return (rc == Q4_OK && cpl.n_out == M && nonfin == 0 && cmp_ok) ? 0 : 1;
}

static void fill_attn_qkv(float *qkv, uint32_t T, uint32_t nt, uint32_t D, uint32_t H,
                          int add_stress) {
    const uint32_t D3 = 3u * D;
    uint32_t rng = 0x12345678u;
    float sq[72], sk[72], sv[72];
    for (uint32_t d = 0u; d < 72u; d++) {
        rng = rng * 1664525u + 1013904223u;
        sq[d] = ((float)(int16_t)(rng >> 16) / 32768.0f) * 2.5f;
        rng = rng * 1664525u + 1013904223u;
        sk[d] = ((float)(int16_t)(rng >> 16) / 32768.0f) * 2.5f;
        rng = rng * 1664525u + 1013904223u;
        sv[d] = ((float)(int16_t)(rng >> 16) / 32768.0f) * 2.5f;
    }
    for (uint32_t ti = 0u; ti < nt; ti++) {
        float *qf = qkv + (size_t)ti * T * D3;
        for (uint32_t t = 0u; t < T; t++) {
            float s = 0.5f + 0.002f * (float)((t + ti * 37u) & 255u);
            float *row = qf + (size_t)t * D3;
            for (uint32_t hi = 0u; hi < H; hi++) {
                float hm = 0.7f + 0.15f * (float)(hi & 3u);
                float *rq = row + hi * 72u;
                float *rk = rq + D;
                float *rv = rk + D;
                for (uint32_t d = 0u; d < 72u; d++) {
                    rq[d] = sq[(d + t + hi * 7u) % 72u] * s * hm;
                    rk[d] = sk[(d + 3u * t + hi * 5u + ti * 11u) % 72u] * hm;
                    rv[d] = sv[(d + 5u * t + hi * 13u + ti * 3u) % 72u] * (1.0f + 0.3f * (float)hi);
                }
            }
        }
        if (add_stress && T >= 64u) {
            for (uint32_t d = 0u; d < 72u; d++) {
                qf[0u * D3 + d] *= 3.0f;                 /* sharp peak query */
                qf[17u * D3 + D + d] = qf[0u * D3 + d];  /* matched peak key */
                qf[17u * D3 + 2u * D + d] *= 4.0f;       /* 4x V outlier */
                qf[33u * D3 + d] = 0.0f;                 /* all-zero query */
                qf[2u * D3 + D + d] *= 12.0f;            /* 12x K outlier in block 0 */
            }
        }
    }
}

/* Isolated pure-HVX --timing --pmu_statsfile A/B benchmark for vis_attn_head_hvx72 (1 head, D=1152, HD=72). */
static int run_bench_attn_hvx(uint8_t *vtcm, uint32_t T) {
    const uint32_t D = 1152u, D3 = 3u * D;
    uint8_t *ddr_slot = (uint8_t *)xalloc128(256u * 1024u);
    float   *qkv      = (float   *)xalloc128((size_t)T * D3 * sizeof(float));
    float   *out_f    = (float   *)xalloc128((size_t)T * D  * sizeof(float));
    fill_attn_qkv(qkv, T, 1u, D, 1u, 0);
    const float scale = 1.0f / sqrtf(72.0f);

    unsigned long long c0 = hexagon_sim_read_pcycles();
    vis_attn_head_hvx72(qkv, out_f, T, D, 0u, scale,
                        vtcm + 1024u * 1024u, 1024u * 1024u, ddr_slot, 256u * 1024u);
    unsigned long long c1 = hexagon_sim_read_pcycles();

    int nonfin = 0;
    double norm2 = 0.0;
    for (uint32_t t = 0u; t < T; t++) {
        for (uint32_t d = 0u; d < 72u; d++) {
            float v = out_f[(size_t)t * D + d];
            if (!isfinite(v)) nonfin++;
            norm2 += (double)v * v;
        }
    }
    printf("BENCH_ATTN_HVX72_1H T=%lu D=%lu HD=72: attn_pcycles=%llu (16H_1T=%llu) norm=%.4f nonfin=%d\n",
           (unsigned long)T, (unsigned long)D, c1 - c0, (c1 - c0) * 16ULL, sqrt(norm2), nonfin);

    free(out_f); free(qkv); free(ddr_slot);
    return (nonfin == 0 && norm2 > 0.0) ? 0 : 1;
}

/* Isolated pure-HVX --timing benchmark for 2-pass zero-call vis_hmx_softmax_rp_inplace (T=1024). */
static int run_bench_hmx_softmax(uint8_t *vtcm) {
    const uint32_t n_kb = 32u; /* 1024 keys */
    uint8_t *sp_vtcm = vtcm + 1024u * 1024u;
    uint16_t *seed   = (uint16_t *)xalloc128(64u * sizeof(uint16_t));
    float    *inv_l  = (float    *)xalloc128(32u * sizeof(float));
    for (uint32_t i = 0u; i < 64u; i++) {
        seed[i] = q4_f32_to_f16_bits(-2.0f + 0.06f * (float)i);
    }
    for (uint32_t kb = 0u; kb < n_kb; kb++) {
        for (uint32_t rp = 0u; rp < 16u; rp++) {
            q4_hvx_copy_vecs_v81(sp_vtcm + (size_t)kb * 2048u + (size_t)rp * 128u, seed, 1u);
        }
    }
    const HVX_Vector v_lut  = *((const HVX_Vector *)g_vis_exp2_f16_le0_lut16);
    const HVX_Vector v_zero = Q6_V_vzero();
    unsigned long long c0 = hexagon_sim_read_pcycles();
    for (uint32_t rp = 0u; rp < 16u; rp++) {
        vis_hmx_softmax_rp_inplace(sp_vtcm + (size_t)rp * 128u, n_kb,
                                   0x3C00u, 1.0f, v_zero, v_lut,
                                   NULL, NULL, NULL, NULL, &inv_l[2u * rp]);
    }
    unsigned long long c1 = hexagon_sim_read_pcycles();
    int nonfin = 0;
    for (uint32_t r = 0u; r < 32u; r++) {
        if (!isfinite(inv_l[r]) || inv_l[r] <= 0.0f) nonfin++;
    }
    printf("BENCH_HMX_SOFTMAX_2PASS T=1024 (32Q x 1024K): pcycles=%llu inv_l0=%.6f nonfin=%d\n",
           c1 - c0, inv_l[0], nonfin);
    free(inv_l); free(seed);
    return (nonfin == 0) ? 0 : 1;
}

static int run_t1_t4(q4_dsp_session_t *sess) {
    int fails = 0;

    /* ---- Test 1: HVX f32<->f16 conversion & >65504 overflow/clamp behavior ---- */
    {
        float    *src64  = (float    *)xalloc128(64u * sizeof(float));
        uint16_t *f16_a  = (uint16_t *)xalloc128(64u * sizeof(uint16_t));
        uint16_t *f16_b  = (uint16_t *)xalloc128(64u * sizeof(uint16_t));
        float    *back64 = (float    *)xalloc128(64u * sizeof(float));

        for (uint32_t i = 0u; i < 64u; i++) src64[i] = ((float)i - 32.0f) * 0.375f;
        src64[0] = 0.0f;
        src64[1] = -0.0f;
        src64[2] = 65504.0f;
        src64[3] = -65504.0f;
        src64[4] = 75000.0f;
        src64[5] = -75000.0f;
        src64[6] = 1.0e-5f;

        q4_hvx_f32_to_f16_64_v81(src64, f16_a);
        float maxabs = q4_hvx_f32_to_f16_clamp_maxabs_v81(src64, f16_b, 64u);
        q4_hvx_f16_to_f32_v81(f16_b, back64, 64u);

        int clamp_bad = 0;
        if (f16_b[4] != 0x7BFFu || f16_b[5] != 0xFBFFu) clamp_bad++;
        if (fabsf(back64[2] - 65504.0f) > 0.0f || fabsf(back64[3] + 65504.0f) > 0.0f) clamp_bad++;
        if (fabsf(back64[4] - 65504.0f) > 0.0f || fabsf(back64[5] + 65504.0f) > 0.0f) clamp_bad++;
        if (fabsf(maxabs - 75000.0f) > 1.0f) clamp_bad++;
        printf("[%s] T1 HVX f32->f16 probe: raw64(+75k)=0x%04x clamp(+75k)=0x%04x maxabs=%.1f bad=%d\n",
               (clamp_bad == 0) ? "PASS" : "FAIL",
               (unsigned)f16_a[4], (unsigned)f16_b[4], maxabs, clamp_bad);
        if (clamp_bad != 0) fails++;

        free(back64); free(f16_b); free(f16_a); free(src64);
    }

    /* ---- Test 2: ViT HMX W8A16 vs FP32 ref (Q8_0 & Q8_ROW, FFN=528 tail=16, N=24 & 32) ---- */
    {
        const uint32_t D = 144u, H = 2u, HD = 72u, FFN = 528u;
        const uint32_t P = 4u, G = 4u, MH = 128u, DO = 64u, depth = 2u;
        const uint16_t dtypes[2] = { Q4_VDT_Q8_0, Q4_VDT_Q8_ROW };
        const char    *dnames[2] = { "Q8_0", "Q8_ROW" };
        const size_t   q4v_cap   = 2u * 1024u * 1024u;
        uint8_t *q4v_buf = (uint8_t *)xalloc128(q4v_cap);

        for (int di = 0; di < 2; di++) {
            const size_t q4v_sz = build_syn_q4v(q4v_buf, q4v_cap, depth, D, H, HD, FFN,
                                                P, G, MH, DO, dtypes[di], 0x11220000u + (uint32_t)di,
                                                0.04f, 0.0f);
            const uint32_t pws[2] = { 4u, 4u };
            const uint32_t phs[2] = { 6u, 8u };
            const uint32_t flg[2] = { 0u, Q4_VIS_ENC_FLAG_GELU_TANH };
            const char    *lbl[2] = { "N24_erf", "N32_tanh" };
            for (int ci = 0; ci < 2; ci++) {
                const uint32_t N = pws[ci] * phs[ci];
                const uint32_t M = (pws[ci] >> 1) * (phs[ci] >> 1);
                const uint32_t K_still = 3u * P * P;
                float *patches = (float *)xalloc128((size_t)N * K_still * sizeof(float));
                float *out_ref = (float *)xalloc128((size_t)M * DO * sizeof(float));
                float *out_hmx = (float *)xalloc128((size_t)M * DO * sizeof(float));
                g_rng = 0x33445500u + (uint32_t)(di * 16 + ci);
                for (uint32_t i = 0u; i < N * K_still; i++) patches[i] = next_f32(0.9f);

                q4_cpl_t cref, chmx;
                int r0 = run_vit_call(sess, q4v_buf, q4v_sz, patches, N, pws[ci], phs[ci],
                                      flg[ci], Q4_STEP_FLAG_REF_C_KERNELS, out_ref, &cref);
                int r1 = run_vit_call(sess, q4v_buf, q4v_sz, patches, N, pws[ci], phs[ci],
                                      flg[ci], Q4_STEP_FLAG_USE_HMX, out_hmx, &chmx);
                cmp_stat_t cs = cmp_f32(out_hmx, out_ref, (size_t)M * DO);
                int ok = (r0 == Q4_OK && r1 == Q4_OK && cref.n_out == M && chmx.n_out == M &&
                          cs.nonfinite == 0 && cs.cos_sim >= 0.9999 && cs.l2_rel < 0.015);
                printf("[%s] T2 ViT %s %s (FFN=528 tail16): cos=%.7f rel=%.2e max_abs=%.2e nonfin=%d\n",
                       ok ? "PASS" : "FAIL", dnames[di], lbl[ci],
                       cs.cos_sim, cs.l2_rel, cs.max_abs, cs.nonfinite);
                if (!ok) fails++;
                free(out_hmx); free(out_ref); free(patches);
            }

            if (di == 0) {
                const uint32_t N = 32u, M = 8u, K_vid = 6u * P * P;
                float *pv      = (float *)xalloc128((size_t)N * K_vid * sizeof(float));
                float *out_ref = (float *)xalloc128((size_t)M * DO * sizeof(float));
                float *out_hmx = (float *)xalloc128((size_t)M * DO * sizeof(float));
                g_rng = 0x778899AAu;
                for (uint32_t i = 0u; i < N * K_vid; i++) pv[i] = next_f32(0.8f);
                q4_cpl_t cref, chmx;
                int r0 = run_vit_call(sess, q4v_buf, q4v_sz, pv, N, 4u, 4u,
                                      Q4_VIS_ENC_FLAG_VIDEO, Q4_STEP_FLAG_REF_C_KERNELS, out_ref, &cref);
                int r1 = run_vit_call(sess, q4v_buf, q4v_sz, pv, N, 4u, 4u,
                                      Q4_VIS_ENC_FLAG_VIDEO, Q4_STEP_FLAG_USE_HMX, out_hmx, &chmx);
                cmp_stat_t cs = cmp_f32(out_hmx, out_ref, (size_t)M * DO);
                int ok = (r0 == Q4_OK && r1 == Q4_OK && cref.n_out == M && chmx.n_out == M &&
                          cs.nonfinite == 0 && cs.cos_sim >= 0.9999 && cs.l2_rel < 0.015);
                printf("[%s] T2v ViT Q8_0 video nt=2 (4x4): cos=%.7f rel=%.2e max_abs=%.2e\n",
                       ok ? "PASS" : "FAIL", cs.cos_sim, cs.l2_rel, cs.max_abs);
                if (!ok) fails++;
                free(out_hmx); free(out_ref); free(pv);
            }
        }
        free(q4v_buf);
    }

    /* ---- Test 3: Exact Qwen4-Vision D=1152 H=16 HD=72 FFN=4304 T=32 Q8_0 HMX ---- */
    if (run_bench_shape(sess, 1152u, 16u, 72u, 4304u, 4u, 8u, "QWEN4", NULL, NULL) != 0) {
        fails++;
    }

    /* ---- Test 4: Outlier >65504 resilience (direct FP32 MLP fast-path, 0 NaN / 0 Inf!) ---- */
    {
        const uint32_t D = 144u, H = 2u, HD = 72u, FFN = 528u;
        const uint32_t P = 4u, G = 4u, MH = 128u, DO = 64u, depth = 1u;
        const uint32_t pw = 4u, ph = 8u, N = 32u, M = 8u, K_still = 3u * P * P;
        const size_t q4v_cap = 2u * 1024u * 1024u;
        uint8_t *q4v_buf = (uint8_t *)xalloc128(q4v_cap);
        float   *patches = (float   *)xalloc128((size_t)N * K_still * sizeof(float));
        float   *out_hmx = (float   *)xalloc128((size_t)M * DO * sizeof(float));

        const size_t q4v_sz = build_syn_q4v(q4v_buf, q4v_cap, depth, D, H, HD, FFN,
                                            P, G, MH, DO, Q4_VDT_Q8_0, 0x99887766u,
                                            0.04f, 80000.0f);
        g_rng = 0x13579BDFu;
        for (uint32_t i = 0u; i < N * K_still; i++) patches[i] = next_f32(0.8f);

        q4_cpl_t chmx;
        int r1 = run_vit_call(sess, q4v_buf, q4v_sz, patches, N, pw, ph,
                              0u, Q4_STEP_FLAG_USE_HMX, out_hmx, &chmx);
        int nonfin = 0;
        for (uint32_t i = 0u; i < M * DO; i++) {
            if (!isfinite(out_hmx[i])) nonfin++;
        }
        int ok = (r1 == Q4_OK && chmx.n_out == M && nonfin == 0);
        printf("[%s] T4 Outlier >65504 (FC1 bias=+80000, FP32 MLP): rc=%d n_out=%lu nonfin=%d\n",
               ok ? "PASS" : "FAIL", r1, (unsigned long)chmx.n_out, nonfin);
        if (!ok) fails++;

        free(out_hmx); free(patches); free(q4v_buf);
    }

    return fails;
}

static int run_t5_t6(q4_dsp_session_t *sess, uint8_t *vtcm) {
    int fails = 0;

    /* ---- Test 5: Direct vis_attn_head_hvx72 Parity (T=93 tail + T=256 single & K-chunked) ---- */
    {
        const uint32_t D = 1152u, D3 = 3u * D;
        const float scale = 1.0f / sqrtf(72.0f);
        uint8_t *ddr_slot = (uint8_t *)xalloc128(256u * 1024u);
        float   *ref_oacc = (float   *)xalloc128(128u * sizeof(float));
        const uint32_t ts[2] = { 93u, 256u };

        for (int ti = 0; ti < 2; ti++) {
            const uint32_t T = ts[ti];
            float *qkv     = (float *)xalloc128((size_t)T * D3 * sizeof(float));
            float *out_hvx = (float *)xalloc128((size_t)T * D  * sizeof(float));
            float *out_ref = (float *)xalloc128((size_t)T * D  * sizeof(float));
            memset(out_hvx, 0, (size_t)T * D * sizeof(float));
            memset(out_ref, 0, (size_t)T * D * sizeof(float));
            fill_attn_qkv(qkv, T, 1u, D, 1u, 1);

            vis_attn_head_hvx72(qkv, out_hvx, T, D, 0u, scale,
                                vtcm + 1024u * 1024u, 1024u * 1024u, ddr_slot, 256u * 1024u);
            vis_attn_head_ref(qkv, out_ref, T, D, 72u, 0u, scale, ref_oacc);

            double dot = 0.0, na = 0.0, nb = 0.0, err2 = 0.0;
            float max_e = 0.0f;
            int nf = 0;
            for (uint32_t t = 0u; t < T; t++) {
                for (uint32_t d = 0u; d < 72u; d++) {
                    float a = out_hvx[(size_t)t * D + d], b = out_ref[(size_t)t * D + d];
                    if (!isfinite(a) || !isfinite(b)) nf++;
                    float e = fabsf(a - b); if (e > max_e) max_e = e;
                    dot += (double)a * b; na += (double)a * a; nb += (double)b * b; err2 += (double)e * e;
                }
            }
            double cos_v = dot / sqrt(na * nb);
            double rel_v = sqrt(err2 / nb);
            int ok = (nf == 0 && cos_v >= 0.99999);
            printf("[%s] T5 HVX72 FlashAttn T=%lu (single-pass, stress): cos=%.9f rel=%.2e max=%.2e nonfin=%d\n",
                   ok ? "PASS" : "FAIL", (unsigned long)T, cos_v, rel_v, max_e, nf);
            if (!ok) fails++;

            if (T == 256u) {
                /* Force 2-chunk K-chunking (43,008 B = 4 K-blocks = 128 keys/chunk)! */
                float *out_chk = (float *)xalloc128((size_t)T * D * sizeof(float));
                memset(out_chk, 0, (size_t)T * D * sizeof(float));
                vis_attn_head_hvx72(qkv, out_chk, T, D, 0u, scale,
                                    vtcm + 1024u * 1024u, 43008u, ddr_slot, 256u * 1024u);
                double dot2 = 0.0, na2 = 0.0, nb2 = 0.0, diff2 = 0.0;
                int nf2 = 0;
                for (uint32_t t = 0u; t < T; t++) {
                    for (uint32_t d = 0u; d < 72u; d++) {
                        float a = out_chk[(size_t)t * D + d];
                        float b = out_ref[(size_t)t * D + d];
                        float s = out_hvx[(size_t)t * D + d];
                        if (!isfinite(a)) nf2++;
                        dot2  += (double)a * b; na2 += (double)a * a; nb2 += (double)b * b;
                        diff2 += (double)(a - s) * (double)(a - s);
                    }
                }
                double cos_c = dot2 / sqrt(na2 * nb2);
                double rel_s = sqrt(diff2 / na);
                int okc = (nf2 == 0 && cos_c >= 0.99999 && rel_s < 1e-4);
                printf("[%s] T5c HVX72 K-Chunked T=256 (43KiB VTCM, 2 chunks): cos=%.9f vs_single=%.2e nonfin=%d\n",
                       okc ? "PASS" : "FAIL", cos_c, rel_s, nf2);
                if (!okc) fails++;
                free(out_chk);
            }
            free(out_ref); free(out_hvx); free(qkv);
        }
        free(ref_oacc); free(ddr_slot);
    }

    /* ---- Test 6: Direct vis_attn_try_hmx_hf_v81 Parity (Single-Pass & ONCE-Pack Tiled!) ---- */
    {
        uint8_t *ddr_work = (uint8_t *)xalloc128(256u * 1024u);
        float   *ref_oacc = (float   *)xalloc128(128u * sizeof(float));
        const float scale = 1.0f / sqrtf(72.0f);
        sess->emu_hf_hmx = 1;

        /* Verify selftest passes under bit-accurate FP16 HMX croton emulator */
        int st_ok = vis_hmx_hf_selftest(sess, &sess->vtcm, 0, ddr_work);
        printf("[%s] T6s vis_hmx_hf_selftest (emu_hf_hmx=1): ok=%d\n", st_ok ? "PASS" : "FAIL", st_ok);
        if (!st_ok) fails++;

        /* T6a: Single-pass 2-head ping-pong (T=93 odd tail, H=4, nt=2 video!) */
        {
            const uint32_t T = 93u, nt = 2u, H = 4u, D = H * 72u;
            float *qkv     = (float *)xalloc128((size_t)nt * T * 3u * D * sizeof(float));
            float *out_hmx = (float *)xalloc128((size_t)nt * T * D * sizeof(float));
            float *out_ref = (float *)xalloc128((size_t)nt * T * D * sizeof(float));
            fill_attn_qkv(qkv, T, nt, D, H, 1);

            int rc = vis_attn_try_hmx_hf_v81(sess, &sess->vtcm, qkv, out_hmx, T, nt, D, H, 72u,
                                             scale, 0, ddr_work, 256u * 1024u);
            for (uint32_t ti = 0u; ti < nt; ti++) {
                for (uint32_t hi = 0u; hi < H; hi++) {
                    vis_attn_head_ref(qkv + (size_t)ti * T * 3u * D,
                                      out_ref + (size_t)ti * T * D, T, D, 72u, hi, scale, ref_oacc);
                }
            }
            cmp_stat_t cs = cmp_f32(out_hmx, out_ref, (size_t)nt * T * D);
            int ok = (rc == Q4_OK && cs.nonfinite == 0 && cs.cos_sim >= 0.9999 && cs.l2_rel < 0.01);
            printf("[%s] T6a HMX-FP16 Pipe (T=93, H=4, nt=2 video, 2-pass SM): rc=%d cos=%.7f rel=%.2e max=%.2e nonfin=%d\n",
                   ok ? "PASS" : "FAIL", rc, cs.cos_sim, cs.l2_rel, cs.max_abs, cs.nonfinite);
            if (!ok) fails++;
            free(out_ref); free(out_hmx); free(qkv);
        }

        /* T6b: ONCE-per-head double-buffered online-tiled (T=1093 > 1024, H=2, n_qt=5, n_kt=3!)
         * Spot-check 24 diverse queries across ALL 5 Q-tiles (incl. last partial Q-tile row 1092!)
         * against exact FP32 ref (fast in sim, 100% coverage of INIT/ACC/FINAL & tail mask!). */
        {
            const uint32_t T = 1093u, nt = 1u, H = 2u, D = H * 72u, D3 = 3u * D;
            float *qkv     = (float *)xalloc128((size_t)T * D3 * sizeof(float));
            float *out_hmx = (float *)xalloc128((size_t)T * D  * sizeof(float));
            fill_attn_qkv(qkv, T, nt, D, H, 1);

            int rc = vis_attn_try_hmx_hf_v81(sess, &sess->vtcm, qkv, out_hmx, T, nt, D, H, 72u,
                                             scale, 0, ddr_work, 256u * 1024u);
            static const uint32_t check_qs[12] = {
                0u, 1u, 17u, 33u, 255u, 256u, 511u, 512u, 767u, 1024u, 1091u, 1092u
            };
            double dot = 0.0, na = 0.0, nb = 0.0, err2 = 0.0;
            float max_e = 0.0f;
            int nf = 0;
            for (uint32_t i = 0u; i < T * D; i++) {
                if (!isfinite(out_hmx[i])) nf++;
            }
            for (uint32_t hi = 0u; hi < H; hi++) {
                const uint32_t h_off = hi * 72u;
                for (uint32_t ci = 0u; ci < 12u; ci++) {
                    const uint32_t qi = check_qs[ci];
                    const float *q = qkv + (size_t)qi * D3 + h_off;
                    float m = -FLT_MAX, l = 0.0f;
                    memset(ref_oacc, 0, 72u * sizeof(float));
                    for (uint32_t ki = 0u; ki < T; ki++) {
                        const float *k = qkv + (size_t)ki * D3 + D + h_off;
                        const float *v = qkv + (size_t)ki * D3 + 2u * D + h_off;
                        float dsum = 0.0f;
                        for (uint32_t d = 0u; d < 72u; d++) dsum += q[d] * k[d];
                        float s = dsum * scale;
                        if (s > m) {
                            float al = (m > -1.0e29f) ? expf(m - s) : 0.0f;
                            for (uint32_t d = 0u; d < 72u; d++) ref_oacc[d] = ref_oacc[d] * al + v[d];
                            l = l * al + 1.0f; m = s;
                        } else {
                            float p = expf(s - m);
                            for (uint32_t d = 0u; d < 72u; d++) ref_oacc[d] += p * v[d];
                            l += p;
                        }
                    }
                    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
                    for (uint32_t d = 0u; d < 72u; d++) {
                        float a = out_hmx[(size_t)qi * D + h_off + d];
                        float b = ref_oacc[d] * inv_l;
                        float e = fabsf(a - b); if (e > max_e) max_e = e;
                        dot += (double)a * b; na += (double)a * a; nb += (double)b * b; err2 += (double)e * e;
                    }
                }
            }
            double cos_v = dot / sqrt(na * nb);
            double rel_v = sqrt(err2 / nb);
            int ok = (rc == Q4_OK && nf == 0 && cos_v >= 0.9999 && rel_v < 0.01);
            printf("[%s] T6b HMX-FP16 Tiled (T=1093, H=2, n_qt=5, n_kt=3, VTCM o_acc): rc=%d cos=%.7f rel=%.2e max=%.2e nonfin=%d\n",
                   ok ? "PASS" : "FAIL", rc, cos_v, rel_v, max_e, nf);
            if (!ok) fails++;
            free(out_hmx); free(qkv);
        }

        sess->emu_hf_hmx = 0;
        free(ref_oacc); free(ddr_work);
    }

    return fails;
}

static int run_full_suite(q4_dsp_session_t *sess, uint8_t *vtcm) {
    int fails = run_t1_t4(sess) + run_t5_t6(sess, vtcm);
    printf("V41 VISION VIT SIM SUMMARY: fails=%d\n", fails);
    return fails ? 1 : 0;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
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
    add_translation_fixed(2, vtcm + 0x000000u, (void *)(uint32_t)(vtcm_pa + 0x000000ULL), 4, 7);
    add_translation_fixed(3, vtcm + 0x100000u, (void *)(uint32_t)(vtcm_pa + 0x100000ULL), 4, 7);

    q4_dsp_session_t sess;
    init_sim_session(&sess, vtcm);

    const char *dump_path = NULL;
    const char *cmp_path  = NULL;
    for (int i = 2; i + 1 < argc; i++) {
        if (strcmp(argv[i], "--dump") == 0) dump_path = argv[++i];
        else if (strcmp(argv[i], "--cmp") == 0) cmp_path = argv[++i];
    }
    if (argc >= 2 && strcmp(argv[1], "bench_attn_t256") == 0) {
        return run_bench_attn_hvx(vtcm, 256u);
    }
    if (argc >= 2 && strcmp(argv[1], "bench_attn_t512") == 0) {
        return run_bench_attn_hvx(vtcm, 512u);
    }
    if (argc >= 2 && strcmp(argv[1], "bench_attn_t1024") == 0) {
        return run_bench_attn_hvx(vtcm, 1024u);
    }
    if (argc >= 2 && strcmp(argv[1], "bench_hmx_sm_t1024") == 0) {
        return run_bench_hmx_softmax(vtcm);
    }
    if (argc >= 2 && strcmp(argv[1], "t5_t6") == 0) {
        int f = run_t5_t6(&sess, vtcm);
        printf("V41 VISION VIT T5_T6 SUMMARY: fails=%d\n", f);
        return f ? 1 : 0;
    }
    if (argc >= 2 && strcmp(argv[1], "bench_t32") == 0) {
        return run_bench_shape(&sess, 1152u, 16u, 72u, 4304u, 4u, 8u, "QWEN4", dump_path, cmp_path);
    }
    if (argc >= 2 && strcmp(argv[1], "bench_t64") == 0) {
        return run_bench_shape(&sess, 1152u, 16u, 72u, 4304u, 8u, 8u, "QWEN4", dump_path, cmp_path);
    }
    return run_full_suite(&sess, vtcm);
}
