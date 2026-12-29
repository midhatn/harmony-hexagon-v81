/* SPDX-License-Identifier: Apache-2.0
 *
 * test_v42_vmpyacc_qsa_hc_sim.c — Focused Hexagon v79/v81/v85 simulator parity
 *                                 & A/B cycle gate for llama.cpp#34660 Item #5:
 *   1. qsa_f32_to_bf16_128 HVX vs scalar (0-ULP bit-exact incl. NaN/Inf/RNE ties!)
 *   2. qsa_idx_rmsnorm_4h_128_hvx vs 4x scalar q4_rms_norm_f32 (plus_one=0 & 1)
 *   3. qsa_tq_hvx_sidecar_gqa2_leaf (v79+ shuffled-lane Q6_Wsf_vmpyacc_WsfVhfVhf)
 *      vs baseline f16_to_f32 + dot + axpby (incl. causal filter + NaN/Inf guard!)
 *   4. q4_hc_plain8_mix4_128_hvx (fused .qf32 scale) vs scalar FP32 reference!
 */

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>

#include "q4_dsp_internal.h"
#include "qsa_moonshot_hvx.h"
#include "q4_turboquant_kv.h"
#include "q4_flashadapter_kv.h"

extern int q4_qsa_tq_k4v3_attend_pages_gqa8(
    const float *q_post_rope_16x256,
    const q4_fa_ufs_page_t *const *pages,
    uint32_t n_pages,
    const uint16_t *sidecar_k_f16,
    const uint16_t *sidecar_v_f16,
    const uint32_t *sidecar_pos,
    uint32_t n_sidecar_toks,
    uint32_t max_visible_tok,
    float attn_scale,
    float *out_16x256);

#ifdef __hexagon__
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
void q4_dma_l2fetch_2d(const void *p, uint32_t w, uint32_t h, uint32_t s) { (void)p; (void)w; (void)h; (void)s; }
int q4_dma_copy_async_1d(q4_dma_ctx_t *d, uint32_t s, void *dst, const void *src, uint32_t n, int sb) { (void)d; (void)s; (void)sb; memcpy(dst, src, n); return Q4_OK; }
int q4_dma_link_1d(q4_dma_ctx_t *d, uint32_t p, uint32_t n, void *dst, const void *src, uint32_t bytes, int sb) { (void)p; return q4_dma_copy_async_1d(d, n, dst, src, bytes, sb); }
int q4_dma_copy_async_1d_va64(q4_dma_ctx_t *d, uint32_t s, void *dst, uint64_t src, uint32_t n, int sb) { return q4_dma_copy_async_1d(d, s, dst, (const void *)(uintptr_t)src, n, sb); }
int q4_dma_link_1d_va64(q4_dma_ctx_t *d, uint32_t p, uint32_t s, void *dst, uint64_t src, uint32_t n, int sb) { (void)p; return q4_dma_copy_async_1d(d, s, dst, (const void *)(uintptr_t)src, n, sb); }
int q4_dma_store_async_1d_va64(q4_dma_ctx_t *d, uint32_t s, uint64_t dst, const void *src, uint32_t n, int sb) { (void)d; (void)s; (void)sb; memcpy((void *)(uintptr_t)dst, src, n); return Q4_OK; }
int q4_dma_copy_async_2d_va64(q4_dma_ctx_t *d, uint32_t s, void *dst, uint64_t src, uint32_t w, uint32_t h, uint32_t ss, uint32_t ds, int sb) {
    (void)d; (void)s; (void)sb;
    const uint8_t *sp = (const uint8_t *)(uintptr_t)src;
    uint8_t *dp = (uint8_t *)dst;
    for (uint32_t r = 0u; r < h; ++r) memcpy(dp + (size_t)r * ds, sp + (size_t)r * ss, w);
    return Q4_OK;
}
uint32_t q4_dma_wait_slot(q4_dma_ctx_t *d, uint32_t slot) { (void)d; (void)slot; return 0u; }
uint32_t q4_dma_wait_all(q4_dma_ctx_t *d) { (void)d; return 0u; }
void q4_pool_dispatch(q4_dsp_session_t *sess, q4_work_fn_t fn, void *arg) { (void)sess; if (fn) fn(arg, 0u, 1u); }
uint32_t q4_session_n_workers(const q4_dsp_session_t *sess) { (void)sess; return 1u; }
uint32_t q4_session_flags(const q4_dsp_session_t *sess) { (void)sess; return 0u; }
uint64_t q4_session_watchdog_limit(const q4_dsp_session_t *sess) { (void)sess; return 1000000000ULL; }
q4_vtcm_arena_t *q4_session_vtcm(q4_dsp_session_t *sess) { (void)sess; return NULL; }
q4_dma_ctx_t *q4_session_dma(q4_dsp_session_t *sess) { (void)sess; return NULL; }
int q4_session_lock_hmx(q4_dsp_session_t *sess) { (void)sess; return Q4_ERR_HMX_LOCK; }
void q4_session_unlock_hmx(q4_dsp_session_t *sess) { (void)sess; }
int q4_session_hmx_available(const q4_dsp_session_t *sess) { (void)sess; return 0; }
int q4_session_hmx_submit(q4_dsp_session_t *sess, q4_hmx_job_fn_t fn, void *arg) { (void)sess; if (fn) fn(arg); return Q4_OK; }
int q4_session_hmx_wait(q4_dsp_session_t *sess) { (void)sess; return Q4_OK; }
int q4_session_abort_requested(const q4_dsp_session_t *sess) { (void)sess; return 0; }
void q4_session_set_diag_stage(q4_dsp_session_t *sess, uint32_t stage) { (void)sess; (void)stage; }
void q4_dcache_invalidate(const void *ptr, size_t bytes) { (void)ptr; (void)bytes; }
void q4_dcache_clean(const void *ptr, size_t bytes) { (void)ptr; (void)bytes; }
void q4_dcache_flush_inv(const void *ptr, size_t bytes) { (void)ptr; (void)bytes; }
#endif

static uint32_t g_rng = 0x51A7BEEFu;
static inline float rng_f32(float lo, float hi) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return lo + ((float)((g_rng >> 8) & 0xFFFFFFu) / 16777216.0f) * (hi - lo);
}

/* Include exact inline/static implementations under test via clean local wrappers */
static inline HVX_Vector t_hvx_f32x2_to_bf16_rne(HVX_Vector u0, HVX_Vector u1) {
    const HVX_Vector v_abs  = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_inf  = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector v_7fff = Q6_V_vsplat_R(0x00007FFF);
    const HVX_Vector v_one  = Q6_V_vsplat_R(1);
    const HVX_Vector v_qnan = Q6_V_vsplat_R(0x00400000);
    const HVX_VectorPred q0 = Q6_Q_vcmp_gt_VuwVuw(Q6_V_vand_VV(u0, v_abs), v_inf);
    const HVX_VectorPred q1 = Q6_Q_vcmp_gt_VuwVuw(Q6_V_vand_VV(u1, v_abs), v_inf);
    const HVX_Vector lsb0   = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(u0, 16), v_one);
    const HVX_Vector lsb1   = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(u1, 16), v_one);
    HVX_Vector r0 = Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(u0, v_7fff), lsb0);
    HVX_Vector r1 = Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(u1, v_7fff), lsb1);
    r0 = Q6_V_vmux_QVV(q0, Q6_V_vor_VV(u0, v_qnan), r0);
    r1 = Q6_V_vmux_QVV(q1, Q6_V_vor_VV(u1, v_qnan), r1);
    return Q6_Vh_vpacko_VwVw(r1, r0);
}

static __attribute__((noinline)) void t_f32_to_bf16_128_hvx(uint16_t *dst, const float *src) {
    HVX_Vector u0 = *(const qsa_m_hvx_u_t *)(src +  0u);
    HVX_Vector u1 = *(const qsa_m_hvx_u_t *)(src + 32u);
    HVX_Vector u2 = *(const qsa_m_hvx_u_t *)(src + 64u);
    HVX_Vector u3 = *(const qsa_m_hvx_u_t *)(src + 96u);
    *(qsa_m_hvx_u_t *)(dst +  0u) = t_hvx_f32x2_to_bf16_rne(u0, u1);
    *(qsa_m_hvx_u_t *)(dst + 64u) = t_hvx_f32x2_to_bf16_rne(u2, u3);
}

static __attribute__((noinline)) void t_f32_to_bf16_128_scalar(uint16_t *dst, const float *src) {
    for (uint32_t d = 0u; d < 128u; d++) dst[d] = q4_f32_to_bf16_bits(src[d]);
}

static __attribute__((noinline)) void t_rmsnorm_4h_128_hvx(
        float *dst, const float *src, const float *w, float eps, int plus_one) {
    const HVX_Vector v_one = qsa_m_vsplat_f32(1.0f);
    HVX_Vector w0 = v_one, w1 = v_one, w2 = v_one, w3 = v_one;
    if (w != NULL) {
        w0 = *(const qsa_m_hvx_u_t *)(w +  0u);
        w1 = *(const qsa_m_hvx_u_t *)(w + 32u);
        w2 = *(const qsa_m_hvx_u_t *)(w + 64u);
        w3 = *(const qsa_m_hvx_u_t *)(w + 96u);
        if (plus_one) {
            w0 = qsa_m_vadd_sf(w0, v_one);
            w1 = qsa_m_vadd_sf(w1, v_one);
            w2 = qsa_m_vadd_sf(w2, v_one);
            w3 = qsa_m_vadd_sf(w3, v_one);
        }
    }
    HVX_Vector s[4];
    #pragma unroll
    for (uint32_t ih = 0u; ih < 4u; ih++) {
        const float *xh = src + (size_t)ih * 128u;
        HVX_Vector x0 = *(const qsa_m_hvx_u_t *)(xh +  0u);
        HVX_Vector x1 = *(const qsa_m_hvx_u_t *)(xh + 32u);
        HVX_Vector x2 = *(const qsa_m_hvx_u_t *)(xh + 64u);
        HVX_Vector x3 = *(const qsa_m_hvx_u_t *)(xh + 96u);
        HVX_Vector q01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, x0),
                                                 Q6_Vqf32_vmpy_VsfVsf(x1, x1));
        HVX_Vector q23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x2, x2),
                                                 Q6_Vqf32_vmpy_VsfVsf(x3, x3));
        s[ih] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(q01, q23));
    }
    qsa_m_hsum_4x_sf(&s[0], &s[1], &s[2], &s[3]);
    const float inv_n = 1.0f / 128.0f;
    float ir[4];
    for (uint32_t ih = 0u; ih < 4u; ih++) ir[ih] = 1.0f / sqrtf(qsa_m_vextract_f32(s[ih], 0) * inv_n + eps);
    #pragma clang loop unroll(disable)
    for (uint32_t ih = 0u; ih < 4u; ih++) {
        const float *xh = src + (size_t)ih * 128u;
        float       *dh = dst + (size_t)ih * 128u;
        const HVX_Vector vr = qsa_m_vsplat_f32(ir[ih]);
        *(qsa_m_hvx_u_t *)(dh +  0u) = qsa_m_vmpy_sf(qsa_m_vmpy_sf(*(const qsa_m_hvx_u_t *)(xh +  0u), vr), w0);
        *(qsa_m_hvx_u_t *)(dh + 32u) = qsa_m_vmpy_sf(qsa_m_vmpy_sf(*(const qsa_m_hvx_u_t *)(xh + 32u), vr), w1);
        *(qsa_m_hvx_u_t *)(dh + 64u) = qsa_m_vmpy_sf(qsa_m_vmpy_sf(*(const qsa_m_hvx_u_t *)(xh + 64u), vr), w2);
        *(qsa_m_hvx_u_t *)(dh + 96u) = qsa_m_vmpy_sf(qsa_m_vmpy_sf(*(const qsa_m_hvx_u_t *)(xh + 96u), vr), w3);
    }
}

static __attribute__((noinline)) void t_rmsnorm_4h_128_scalar(
        float *dst, const float *src, const float *w, float eps, int plus_one) {
    for (uint32_t ih = 0u; ih < 4u; ih++) {
        const float *xh = src + (size_t)ih * 128u;
        float       *dh = dst + (size_t)ih * 128u;
        float ss = 0.0f;
        for (uint32_t d = 0u; d < 128u; d++) ss += xh[d] * xh[d];
        float ir = 1.0f / sqrtf(ss / 128.0f + eps);
        for (uint32_t d = 0u; d < 128u; d++) {
            float wd = w ? (plus_one ? (w[d] + 1.0f) : w[d]) : 1.0f;
            dh[d] = (xh[d] * ir) * wd;
        }
    }
}

static __attribute__((noinline)) void t_hc_mix4_128_hvx(
        float * restrict dst128, const float * restrict hn_t_d0, const float * restrict sig4x128) {
    const HVX_Vector *s0 = (const HVX_Vector *)(sig4x128 +   0u);
    const HVX_Vector *s1 = (const HVX_Vector *)(sig4x128 + 128u);
    const HVX_Vector *s2 = (const HVX_Vector *)(sig4x128 + 256u);
    const HVX_Vector *s3 = (const HVX_Vector *)(sig4x128 + 384u);
    const HVX_Vector *h0 = (const HVX_Vector *)(hn_t_d0  +    0u);
    const HVX_Vector *h1 = (const HVX_Vector *)(hn_t_d0  + 2048u);
    const HVX_Vector *h2 = (const HVX_Vector *)(hn_t_d0  + 4096u);
    const HVX_Vector *h3 = (const HVX_Vector *)(hn_t_d0  + 6144u);
    HVX_Vector       *dv = (HVX_Vector *)dst128;
    const HVX_Vector  vq    = Q6_V_vsplat_R((int32_t)0x3E800000u);
    const HVX_Vector  vq_qf = Q6_Vqf32_vadd_VsfVsf(vq, Q6_V_vzero());
    #pragma unroll
    for (uint32_t V = 0u; V < 4u; V++) {
        HVX_Vector p01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0[V], h0[V]),
                                                 Q6_Vqf32_vmpy_VsfVsf(s1[V], h1[V]));
        HVX_Vector p23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s2[V], h2[V]),
                                                 Q6_Vqf32_vmpy_VsfVsf(s3[V], h3[V]));
        HVX_Vector sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(p01, p23);
        dv[V] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(sum_qf, vq_qf));
    }
}

/* Pre-v4.2 baseline sidecar helper (f16_to_f32 + dot256 + axpby256) for Rule-1 A/B cycles */
static __attribute__((noinline)) void t_sidecar_baseline_f16_to_f32_gqa8(
        const float *q_16x256, const uint16_t *sc_k, const uint16_t *sc_v,
        const uint32_t *sc_pos, uint32_t n_sc, uint32_t max_vis, float scale, float *out_16x256) {
    float k_f32[256] __attribute__((aligned(128)));
    float v_f32[256] __attribute__((aligned(128)));
    memset(out_16x256, 0, (size_t)(16u * 256u) * sizeof(float));
    for (uint32_t grp = 0u; grp < 8u; grp++) {
        const uint32_t qh0 = grp * 2u;
        const uint32_t kh  = grp >> 2u;
        const float *q0 = q_16x256 + (size_t)qh0 * 256u;
        const float *q1 = q0 + 256u;
        float *o0 = out_16x256 + (size_t)qh0 * 256u;
        float *o1 = o0 + 256u;
        float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;
        for (uint32_t si = 0u; si < n_sc; si++) {
            if (sc_pos[si] >= max_vis) continue;
            const uint16_t *ks = sc_k + ((size_t)si * 2u + kh) * 256u;
            const uint16_t *vs = sc_v + ((size_t)si * 2u + kh) * 256u;
            int bad_k = 0;
            for (uint32_t d = 0u; d < 256u; d++) if ((ks[d] & 0x7C00u) == 0x7C00u) { bad_k = 1; break; }
            if (bad_k) {
                for (uint32_t d = 0u; d < 256u; d++) k_f32[d] = q4_f16_to_f32_bits(ks[d]);
            } else {
                q4_hvx_f16_to_f32_v81(ks, k_f32, 256u);
            }
            HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero();
            for (uint32_t off = 0u; off < 256u; off += 32u) {
                HVX_Vector kv = *(const qsa_m_hvx_u_t *)(k_f32 + off);
                a0 = qsa_m_vfma_sf(a0, *(const qsa_m_hvx_u_t *)(q0 + off), kv);
                a1 = qsa_m_vfma_sf(a1, *(const qsa_m_hvx_u_t *)(q1 + off), kv);
            }
            float s0 = qsa_m_vextract_f32(qsa_m_hsum_sf(a0), 0) * scale;
            float s1 = qsa_m_vextract_f32(qsa_m_hsum_sf(a1), 0) * scale;
            if (!isfinite(s0) && !isfinite(s1)) continue;
            q4_hvx_f16_to_f32_v81(vs, v_f32, 256u);
            for (uint32_t h = 0u; h < 2u; h++) {
                float s = (h == 0u) ? s0 : s1;
                if (!isfinite(s)) continue;
                float *pm = (h == 0u) ? &m0 : &m1;
                float *pl = (h == 0u) ? &l0 : &l1;
                float *oh = (h == 0u) ? o0 : o1;
                float ep = 1.0f, w = 1.0f;
                if (s > *pm) { ep = (*pl > 0.0f) ? expf(*pm - s) : 0.0f; *pl = (*pl) * ep + 1.0f; *pm = s; }
                else { w = expf(s - *pm); *pl += w; }
                HVX_Vector vep = qsa_m_vsplat_f32(ep), vw = qsa_m_vsplat_f32(w);
                for (uint32_t off = 0u; off < 256u; off += 32u) {
                    HVX_Vector ov = qsa_m_vmpy_sf(*(const qsa_m_hvx_u_t *)(oh + off), vep);
                    *(qsa_m_hvx_u_t *)(oh + off) = qsa_m_vfma_sf(ov, *(const qsa_m_hvx_u_t *)(v_f32 + off), vw);
                }
            }
        }
        if (l0 > 0.0f) { float inv = 1.0f / l0; for (uint32_t d = 0u; d < 256u; d++) o0[d] *= inv; }
        if (l1 > 0.0f) { float inv = 1.0f / l1; for (uint32_t d = 0u; d < 256u; d++) o1[d] *= inv; }
    }
}

/* Baseline vs v79+ Q6_Wsf_vmpyacc_WsfVhfVhf sidecar attention A/B */
static int test_sidecar_vmpyacc_ab(void) {
    const uint32_t N_SC = 32u;
    float    q_16x256[16u * 256u] __attribute__((aligned(128)));
    uint16_t sc_k[32u * 2u * 256u] __attribute__((aligned(128)));
    uint16_t sc_v[32u * 2u * 256u] __attribute__((aligned(128)));
    uint32_t sc_pos[32u];
    float    out_hvx[16u * 256u] __attribute__((aligned(128)));
    float    out_base[16u * 256u] __attribute__((aligned(128)));
    float    out_ref[16u * 256u] __attribute__((aligned(128)));

    for (uint32_t i = 0u; i < 16u * 256u; i++) q_16x256[i] = rng_f32(-1.2f, 1.2f);
    for (uint32_t i = 0u; i < N_SC * 2u * 256u; i++) {
        sc_k[i] = q4_f32_to_f16_bits(rng_f32(-1.2f, 1.2f));
        sc_v[i] = q4_f32_to_f16_bits(rng_f32(-1.2f, 1.2f));
    }
    for (uint32_t si = 0u; si < N_SC; si++) sc_pos[si] = si * 3u;
    /* Inject non-finite poison on sidecar token 5 (kh=0) & masked future tokens (>= 80) */
    sc_k[(5u * 2u + 0u) * 256u + 7u] = 0x7E00u; /* qNaN -> head skipped cleanly */
    const uint32_t max_vis = 80u;
    const float scale = 0.0625f;

    /* Scalar FP32 reference for sidecar-only attention (n_pages=0!) */
    memset(out_ref, 0, sizeof(out_ref));
    for (uint32_t h = 0u; h < 16u; h++) {
        const uint32_t kh = h >> 3;
        const float *qh = q_16x256 + (size_t)h * 256u;
        float m = -FLT_MAX, l = 0.0f;
        float o[256]; memset(o, 0, sizeof(o));
        for (uint32_t si = 0u; si < N_SC; si++) {
            if (sc_pos[si] >= max_vis) continue;
            const uint16_t *ks = sc_k + ((size_t)si * 2u + kh) * 256u;
            const uint16_t *vs = sc_v + ((size_t)si * 2u + kh) * 256u;
            float d = 0.0f;
            for (uint32_t k = 0u; k < 256u; k++) d += qh[k] * q4_f16_to_f32_bits(ks[k]);
            float s = d * scale;
            if (!isfinite(s)) continue;
            if (s > m) {
                float ep = (l > 0.0f) ? expf(m - s) : 0.0f;
                for (uint32_t k = 0u; k < 256u; k++) o[k] = o[k] * ep + q4_f16_to_f32_bits(vs[k]);
                l = l * ep + 1.0f; m = s;
            } else {
                float w = expf(s - m);
                for (uint32_t k = 0u; k < 256u; k++) o[k] += q4_f16_to_f32_bits(vs[k]) * w;
                l += w;
            }
        }
        if (l > 0.0f) for (uint32_t k = 0u; k < 256u; k++) out_ref[h * 256u + k] = o[k] / l;
    }

    /* Warmup + A/B baseline vs live production q4_qsa_tq_k4v3_attend_pages_gqa8 */
    t_sidecar_baseline_f16_to_f32_gqa8(q_16x256, sc_k, sc_v, sc_pos, N_SC, max_vis, scale, out_base);
    unsigned long long c0 = hexagon_sim_read_pcycles();
    t_sidecar_baseline_f16_to_f32_gqa8(q_16x256, sc_k, sc_v, sc_pos, N_SC, max_vis, scale, out_base);
    unsigned long long cyc_base = hexagon_sim_read_pcycles() - c0;

    (void)q4_qsa_tq_k4v3_attend_pages_gqa8(q_16x256, NULL, 0u, sc_k, sc_v, sc_pos, N_SC, max_vis, scale, out_hvx);
    c0 = hexagon_sim_read_pcycles();
    int rc = q4_qsa_tq_k4v3_attend_pages_gqa8(q_16x256, NULL, 0u, sc_k, sc_v, sc_pos, N_SC, max_vis, scale, out_hvx);
    unsigned long long cyc_new = hexagon_sim_read_pcycles() - c0;

    float merr = 0.0f; int nans = 0;
    for (uint32_t i = 0u; i < 16u * 256u; i++) {
        if (!isfinite(out_hvx[i]) || !isfinite(out_ref[i])) { nans++; continue; }
        float e = fabsf(out_hvx[i] - out_ref[i]);
        if (e > merr) merr = e;
    }
    int ok = (rc == Q4_OK && nans == 0 && merr <= 2.0e-5f);
    printf("[T3-VMPYACC] qsa_tq_hvx_sidecar_gqa2 (v79+ Q6_Wsf_vmpyacc_WsfVhfVhf): max_err=%.2e nan=%d base=%llu new=%llu (%.2fx) %s\n",
           merr, nans, cyc_base, cyc_new, (double)cyc_base / (double)(cyc_new ? cyc_new : 1u), ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;
    printf("=== v4.2 llama.cpp#34660 Item #5 HVX Parity & Cycle Gate (arch=v%d) ===\n", (int)__HEXAGON_ARCH__);
    int fails = 0;

    /* T1: qsa_f32_to_bf16_128 0-ULP bit-exact + cycles */
    {
        float src[128] __attribute__((aligned(128)));
        uint16_t dh[128] __attribute__((aligned(128))), ds[128] __attribute__((aligned(128)));
        for (uint32_t i = 0u; i < 128u; i++) src[i] = rng_f32(-100.0f, 100.0f);
        /* Edge cases: +0, -0, +Inf, -Inf, qNaN, sNaN, RNE tie even, RNE tie odd */
        const uint32_t edges[8] = {
            0x00000000u, 0x80000000u, 0x7F800000u, 0xFF800000u,
            0x7FC00001u, 0x7F800001u, 0x3F808000u, 0x3F818000u
        };
        for (uint32_t i = 0u; i < 8u; i++) memcpy(&src[i], &edges[i], 4u);

        unsigned long long c0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < 32; it++) t_f32_to_bf16_128_scalar(ds, src);
        unsigned long long cyc_s = (hexagon_sim_read_pcycles() - c0) / 32ULL;

        c0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < 32; it++) t_f32_to_bf16_128_hvx(dh, src);
        unsigned long long cyc_h = (hexagon_sim_read_pcycles() - c0) / 32ULL;

        int diffs = 0;
        for (uint32_t i = 0u; i < 128u; i++) if (dh[i] != ds[i]) diffs++;
        int ok = (diffs == 0 && cyc_h < cyc_s);
        printf("[T1-BF16]   qsa_f32_to_bf16_128: bit_diffs=%d/128 scalar=%llu HVX=%llu (%.2fx) %s\n",
               diffs, cyc_s, cyc_h, (double)cyc_s / (double)(cyc_h ? cyc_h : 1ULL), ok ? "PASS" : "FAIL");
        if (!ok) fails++;
    }

    /* T2: qsa_idx_rmsnorm_4h_128_hvx vs 4x scalar */
    for (int p1 = 0; p1 <= 1; p1++) {
        float src[512] __attribute__((aligned(128))), w[128] __attribute__((aligned(128)));
        float dh[512] __attribute__((aligned(128))), ds[512] __attribute__((aligned(128)));
        for (uint32_t i = 0u; i < 512u; i++) src[i] = rng_f32(-3.0f, 3.0f);
        for (uint32_t i = 0u; i < 128u; i++) w[i]   = rng_f32(-0.5f, 1.5f);

        unsigned long long c0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < 16; it++) t_rmsnorm_4h_128_scalar(ds, src, w, 1e-6f, p1);
        unsigned long long cyc_s = (hexagon_sim_read_pcycles() - c0) / 16ULL;

        c0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < 16; it++) t_rmsnorm_4h_128_hvx(dh, src, w, 1e-6f, p1);
        unsigned long long cyc_h = (hexagon_sim_read_pcycles() - c0) / 16ULL;

        float merr = 0.0f;
        for (uint32_t i = 0u; i < 512u; i++) {
            float e = fabsf(dh[i] - ds[i]);
            if (e > merr) merr = e;
        }
        int ok = (merr <= 3.0e-6f && cyc_h < cyc_s);
        printf("[T2-RMS4H]  qsa_idx_rmsnorm_4h (p1=%d): max_err=%.2e scalar=%llu HVX=%llu (%.2fx) %s\n",
               p1, merr, cyc_s, cyc_h, (double)cyc_s / (double)(cyc_h ? cyc_h : 1ULL), ok ? "PASS" : "FAIL");
        if (!ok) fails++;
    }

    /* T3: Live qsa_tq_hvx_sidecar_gqa2_leaf (Q6_Wsf_vmpyacc_WsfVhfVhf) */
    fails += test_sidecar_vmpyacc_ab();

    /* T4: q4_hc_plain8_mix4_128_hvx parity */
    {
        static float hn[8192] __attribute__((aligned(128)));
        float sig[512] __attribute__((aligned(128)));
        float dh[128] __attribute__((aligned(128))), dr[128] __attribute__((aligned(128)));
        for (uint32_t i = 0u; i < 8192u; i++) hn[i] = rng_f32(-2.0f, 2.0f);
        for (uint32_t i = 0u; i < 512u; i++) sig[i] = rng_f32(0.0f, 1.0f);
        for (uint32_t d = 0u; d < 128u; d++) {
            dr[d] = 0.25f * (sig[d] * hn[d] + sig[128u + d] * hn[2048u + d] +
                             sig[256u + d] * hn[4096u + d] + sig[384u + d] * hn[6144u + d]);
        }
        unsigned long long c0 = hexagon_sim_read_pcycles();
        for (int it = 0; it < 32; it++) t_hc_mix4_128_hvx(dh, hn, sig);
        unsigned long long cyc = (hexagon_sim_read_pcycles() - c0) / 32ULL;
        float merr = 0.0f;
        for (uint32_t d = 0u; d < 128u; d++) { float e = fabsf(dh[d] - dr[d]); if (e > merr) merr = e; }
        int ok = (merr <= 1.0e-6f);
        printf("[T4-HCMIX4] q4_hc_plain8_mix4_128_hvx: max_err=%.2e cyc=%llu %s\n", merr, cyc, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
    }

    printf("=== V42 VMPYACC QSA/HC SUMMARY: fails=%d (%s) ===\n", fails, fails ? "FAILED" : "ALL_PASS");
    return fails ? 1 : 0;
}
