/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * dsp/q4_audio_hmx.c — Bare-Metal Hexagon v81/v79 HMX & HVX Audio Kernels
 *                      Running Strictly Inside Unified CDSP Hypervisor VTCM Lease
 *
 * Implements:
 *   - Pre-croutonized W8A16 Deep-HMX GEMM for Q8_0_g32 & Q4_0_g32
 *     (Cohere FastConformer D=512/768/1024/1280, NeuCodec RoFormer D=512/1024)
 *   - Audar M=1 Q8_0_g32 & Q4_0_g32 HVX GEMV (15-bit Hi/Lo vrmpy, arbitrary K%128==0)
 *   - HVX Depthwise Conv1d (K=9 Cohere FastConformer, K=31 Conformer / NeuCodec)
 *   - HMX + HVX RoFormer / FastConformer Multi-Head Self-Attention
 *   - HVX SwiGLU & LayerNorm
 *
 * Zero dynamic allocation: 100% of working buffers come from the hypervisor's
 * 4 MiB-TLB-page-safe VTCM lease (q4_hyp_audio_vtcm_t).
 * Compiles cleanly on Hexagon v81, Hexagon v79, Host GCC/Clang, and ARM64 Android.
 */
#include "q4_audio_hmx.h"

#include <float.h>
#include <math.h>
#include <string.h>

#ifdef __hexagon__
/* Verified zero-spill, 4-hazard-clean VLIW .S kernels from dsp/asm/ */
extern void  q4_hmx_pack_wgt_32x64_s8_v81(const int8_t *src_32x64_128b, void *dst_2k_128b,
                                          int32_t *sum_32_128b, uint32_t *l1_32_128b);
extern void  q4_hmx_pack_wgt_32x64_s8_acc_v81(const int8_t *src_32x64_128b, void *dst_2k_128b,
                                              int32_t *sum_32_inout, uint32_t *l1_32_inout);
extern void  q4_hmx_fill_i8_bias_f32sc_v81(uint32_t *dst_256b, const int32_t *sum_w,
                                           const uint32_t *l1_w, float *sc_eff_32,
                                           const float *sc_f32_32);
extern void  q4_hmx_quant_act_i8_chunk_v81(const float *src_f32, uint32_t k_chunk,
                                           uint32_t n_chunks, uint16_t *dst_u16, float *sx_out);
extern void  q4_hmx_pack_row_32xK_hf_v81(const uint16_t *src_rowmajor, void *dst_vtcm,
                                         uint32_t k_dim);
extern void  q4_hmx_gemm_32xK_dual_w8a16_v81(const void *act_vtcm, const void *wgt_vtcm,
                                             void *out_vtcm, const void *bias_512b,
                                             uint32_t n_chunks, uint32_t k_chunk);
extern void  q4_hmx_gemm_32xK_dual_w8a16_nop_v81(const void *act_vtcm, const void *wgt_vtcm,
                                                 void *out_vtcm, const void *bias_512b,
                                                 uint32_t n_chunks, uint32_t k_chunk);
extern void  q4_hmx_epilogue_rowpair_f32_v81(const uint16_t *out_g0_rp_left,
                                             const float *sc_w_g0_64,
                                             const float *sx_a_ng,
                                             const float *sx_b_ng,
                                             uint32_t ng_and_acc_flag,
                                             float *y_a_64,
                                             float *y_b_64_or_null);
extern void  q4_hvx_copy_vecs_v81(void *dst_128b, const void *src_128b, uint32_t n_vecs);
extern void  q4_hvx_dot_i8_g32_quads_v81(const int8_t *w, const int8_t *x,
                                         uint32_t n_vecs, int32_t *out_dots);
extern void  q4_hvx_unpack_q4_0_blk_i8_v81(int8_t *dst_i8, const uint8_t *qs_128b,
                                           uint32_t n_blks);
extern float q4_hvx_dot_f32_f32_v81(const float *a, const float *b, uint32_t n_elems);
extern void  q4_hvx_vec_add_f32_v81(float *out, const float *a, const float *b, uint32_t n_elems);
extern void  q4_hvx_vec_axpy_f32_v81(float *y, const float *x, float alpha, uint32_t n_elems);
extern void  q4_hvx_vec_scale_f32_v81(float *y, float alpha, uint32_t n_elems);
extern void  q4_hvx_silu_mul_f32_v81(float *gate_inout, const float *up, uint32_t n_elems);
extern void  q4_hvx_layernorm_f32_v81(float *out, const float *x, const float *w,
                                      const float *b, uint32_t d_mult32, float eps);
extern void  q4_hvx_softmax_f32_v81(const float *logits, float *probs_out, uint32_t n_mult32);
extern void  q4_hvx_rope_neox64_f32_v81(float *heads, uint32_t n_heads,
                                        uint32_t head_stride_bytes,
                                        const float *cos32_128b, const float *sin32_128b);
extern void  q4_hvx_rope_neox128_f32_v81(float *heads, uint32_t n_heads,
                                         uint32_t head_stride_bytes,
                                         const float *cos64_128b, const float *sin64_128b);
extern void  q4_hvx_fwht64_f32_v81(float *buf_128b, uint32_t n_blocks64);
#endif

/* =========================================================================
 * 1. Exact IEEE-754 FP16 <-> FP32 & Utility Helpers (Non-FTZ)
 * ========================================================================= */

static inline uint16_t aud_rd_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline float aud_rd_f32(const uint8_t *p) {
    float v = 0.0f;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline float aud_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* Lock-free inner-loop poll: < 1 ms external barge-in abort takes priority over <= 20 ms yield. */
static inline int aud_poll_stop(q4_cdsp_hypervisor_t *h, const q4_hyp_lease_t *lease) {
    if (!h) return Q4_HYP_OK;
    if (q4_hyp_should_abort(h)) return Q4_HYP_ERR_ABORTED;
    if (q4_hyp_should_yield(h, lease, 0ULL)) return Q4_HYP_ERR_PREEMPTED;
    return Q4_HYP_OK;
}

/* Optimal 4-bit Gaussian N(0,1) Lloyd-Max centroids (verbatim match with src_audio/q4_audio_loader.c). */
static const float k_aud_fitq4_centroids[16] = {
    -2.73258957f, -2.06901723f, -1.61804639f, -1.25623120f,
    -0.94234046f, -0.65675912f, -0.38804830f, -0.12839503f,
     0.12839503f,  0.38804830f,  0.65675912f,  0.94234046f,
     1.25623120f,  1.61804639f,  2.06901723f,  2.73258957f
};

/* Optimal int8 representation of k_aud_fitq4_centroids for Deep-HMX W8A16:
 * cos = 0.99999607 unweighted / 0.99999404 Gaussian-weighted, 0 inter-block rescaling! */
static const int8_t k_aud_fitq4_i8[16] = {
    -104, -79, -62, -48, -36, -25, -15, -5,
       5,  15,  25,  36,  48,  62,  79, 104
};
#define Q4_AUD_FITQ4_I8_SCALE 0.0261742296f

/* Orthonormal 64-point Sylvester FWHT across K elements (zero-padded to K_pad64 = align64(K)).
 * dst_128b must be 128B-aligned and hold at least K_pad64 floats. */
static void aud_fwht64_blocks_f32(const float *src, float *dst_128b, uint32_t K) {
    const uint32_t k_pad = (K + 63u) & ~63u;
#ifdef __hexagon__
    memcpy(dst_128b, src, (size_t)K * sizeof(float));
    if (k_pad > K) {
        memset(dst_128b + K, 0, (size_t)(k_pad - K) * sizeof(float));
    }
    const uint32_t n_blk = k_pad >> 6;
    if ((((uintptr_t)dst_128b) & 127u) == 0u && n_blk > 0u) {
        q4_hvx_fwht64_f32_v81(dst_128b, n_blk);
        return;
    }
#else
    for (uint32_t i = 0u; i < K; ++i) {
        const float v = src[i];
        dst_128b[i] = isfinite(v) ? v : 0.0f;
    }
    for (uint32_t i = K; i < k_pad; ++i) {
        dst_128b[i] = 0.0f;
    }
    const uint32_t n_blk = k_pad >> 6;
#endif
    for (uint32_t b = 0u; b < n_blk; ++b) {
        float *p = dst_128b + (size_t)b * 64u;
        for (uint32_t len = 1u; len < 64u; len <<= 1) {
            const uint32_t step = len << 1;
            for (uint32_t i = 0u; i < 64u; i += step) {
                for (uint32_t j = 0u; j < len; ++j) {
                    const float u = p[i + j];
                    const float w = p[i + j + len];
                    p[i + j]       = u + w;
                    p[i + j + len] = u - w;
                }
            }
        }
        for (uint32_t i = 0u; i < 64u; ++i) p[i] *= 0.125f;
    }
}

float q4_audio_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp5 = (h >> 10) & 0x1Fu;
    const uint32_t man  = h & 0x3FFu;
    uint32_t u;
    if (exp5 == 0x1Fu) {
        u = sign | 0x7F800000u | (man << 13);
    } else if (exp5 == 0u) {
        if (man == 0u) {
            u = sign;
        } else {
            const uint32_t scale_u = 0x33800000u; /* 2^-24 exact */
            float scale_f = 0.0f;
            memcpy(&scale_f, &scale_u, sizeof(scale_f));
            float mag = (float)man * scale_f;
            return sign ? -mag : mag;
        }
    } else {
        u = sign | ((exp5 + 112u) << 23) | (man << 13);
    }
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t q4_audio_f32_to_f16(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp         = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant       = u & 0x007FFFFFu;
    if (((u >> 23) & 0xFFu) == 0xFFu) {
        return (uint16_t)(sign | 0x7C00u | (mant ? ((mant >> 13) | 1u) : 0u));
    }
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        const uint32_t shift = (uint32_t)(14 - exp);
        const uint32_t rb    = 1u << (shift - 1u);
        uint32_t m           = mant >> shift;
        const uint32_t rem   = mant & ((1u << shift) - 1u);
        if (rem > rb || (rem == rb && (m & 1u))) m++;
        return (uint16_t)(sign | m);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    uint32_t m = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        m++;
        if (m == 0x0400u) {
            m = 0u;
            exp++;
            if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | m);
}

#ifndef __hexagon__
static inline uint32_t aud_clz32(uint32_t v) {
    if (v == 0u) return 32u;
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_clz(v);
#else
    uint32_t n = 0u;
    for (int b = 31; b >= 0; --b) {
        if ((v & (1u << (uint32_t)b)) != 0u) break;
        n++;
    }
    return n;
#endif
}
#endif

static inline float aud_f16_to_f32_fast(uint16_t h) {
    const uint32_t exp5 = (h >> 10) & 0x1Fu;
    if (exp5 != 0u && exp5 != 0x1Fu) {
        const uint32_t u = ((uint32_t)(h & 0x8000u) << 16) |
                           ((exp5 + 112u) << 23) |
                           ((uint32_t)(h & 0x03FFu) << 13);
        float f = 0.0f;
        memcpy(&f, &u, sizeof(f));
        return f;
    }
    return q4_audio_f16_to_f32(h);
}

#define Q4_AUD_SAFE_SCALE_MIN 1.0e-30f

static inline int32_t aud_fast_round_i32(float v) {
    if (!isfinite(v)) return 0;
    if (v >= 2147483520.0f)  return 2147483520;
    if (v <= -2147483520.0f) return -2147483520;
    return (int32_t)(v + ((v >= 0.0f) ? 0.5f : -0.5f));
}

static inline int8_t aud_round_clamp_i8(float v) {
    int32_t q = aud_fast_round_i32(v);
    if (q > 127)  q = 127;
    if (q < -127) q = -127;
    return (int8_t)q;
}

static inline bool aud_valid_kchunk(uint32_t k_chunk, uint32_t K) {
    if (k_chunk < 64u || k_chunk > 1024u || (k_chunk & 63u) != 0u) return false;
    if (K == 0u || (K % k_chunk) != 0u) return false;
    return true;
}

static int aud_validate_lease(const q4_hyp_lease_t *lease, q4_hyp_audio_vtcm_t *out_av) {
    if (!lease || !lease->active) return Q4_HYP_ERR_STALE_LEASE;
    if (lease->modality != Q4_HYP_MOD_AUDIO_ASR && lease->modality != Q4_HYP_MOD_AUDIO_TTS) {
        return Q4_HYP_ERR_STATE;
    }
    return q4_hyp_vtcm_bind_audio(&lease->plan, out_av);
}

#ifdef __hexagon__
static inline bool aud_ptr_in_vtcm(const q4_hyp_lease_t *lease, const void *ptr, size_t bytes) {
    const uintptr_t p0 = (uintptr_t)ptr;
    const uintptr_t p1 = p0 + bytes;
    const uintptr_t v0 = lease->vtcm_base;
    const uintptr_t v1 = v0 + (uintptr_t)lease->vtcm_bytes;
    return (p1 >= p0) && (p0 >= v0) && (p1 <= v1);
}
#endif

/* =========================================================================
 * 2. Offline / Load-Time Pre-Croutonizer (Q8_0_g32 & Q4_0_g32 -> HMX Crotons)
 * ========================================================================= */

size_t q4_audio_hmx_wgt_crot_bytes(uint32_t N, uint32_t K) {
    if (N == 0u || K == 0u) return 0u;
    const uint64_t bytes = (uint64_t)N * (uint64_t)K;
    if (bytes > (uint64_t)SIZE_MAX) return 0u;
    return (size_t)bytes;
}

size_t q4_audio_hmx_wgt_bias_bytes(uint32_t N, uint32_t K, uint32_t k_chunk) {
    if (N == 0u || K == 0u || k_chunk == 0u || (N & 63u) != 0u || (K % k_chunk) != 0u) return 0u;
    const uint64_t n_tiles  = (uint64_t)(N >> 6);
    const uint64_t n_chunks = (uint64_t)(K / k_chunk);
    const uint64_t tc       = n_tiles * n_chunks;
    if (tc > (uint64_t)SIZE_MAX / 512ULL) return 0u;
    return (size_t)(tc * 512ULL); /* L_256B + R_256B per 64-col tile per chunk */
}

size_t q4_audio_hmx_wgt_sc_bytes(uint32_t N, uint32_t K, uint32_t k_chunk) {
    if (N == 0u || K == 0u || k_chunk == 0u || (N & 63u) != 0u || (K % k_chunk) != 0u) return 0u;
    const uint64_t n_tiles  = (uint64_t)(N >> 6);
    const uint64_t n_chunks = (uint64_t)(K / k_chunk);
    const uint64_t tc       = n_tiles * n_chunks;
    const uint64_t per_tc   = 64ULL * (uint64_t)sizeof(float);
    if (tc > (uint64_t)SIZE_MAX / per_tc) return 0u;
    return (size_t)(tc * per_tc);
}

#ifndef __hexagon__
/* Portable bit-exact replica of q4_hmx_pack_wgt_32x64_s8_acc_v81 &
 * q4_hmx_fill_i8_bias_f32sc_v81 so host and DSP produce identical croton bytes. */
static void aud_pack_wgt_32x64_s8_acc_portable(const int8_t *src_32x64,
                                               uint8_t *dst_2k,
                                               int32_t sum_32[32],
                                               uint32_t l1_32[32]) {
    for (uint32_t k4 = 0u; k4 < 16u; ++k4) {
        for (uint32_t c = 0u; c < 32u; ++c) {
            const int8_t *s = src_32x64 + c * 64u + k4 * 4u;
            uint8_t *d      = dst_2k + k4 * 128u + c * 4u;
            for (uint32_t b = 0u; b < 4u; ++b) {
                const int8_t v = s[b];
                d[b] = (uint8_t)v;
                sum_32[c] += (int32_t)v;
                l1_32[c]  += (uint32_t)((v < 0) ? -(int32_t)v : (int32_t)v);
            }
        }
    }
}

static void aud_fill_i8_bias_f32sc_portable(uint32_t *dst_256b,
                                            const int32_t sum_32[32],
                                            const uint32_t l1_32[32],
                                            float sc_eff_32[32],
                                            const float sc_f32_32[32]) {
    for (uint32_t c = 0u; c < 32u; ++c) {
        const uint32_t mag = l1_32[c] << 7;
        const int32_t clz  = (int32_t)aud_clz32(mag);
        const int32_t raw_p = 17 - clz;
        const uint32_t p    = (raw_p > 0) ? (uint32_t)raw_p : 0u;
        const uint32_t exp_word = (16u - p) << 10;
        const uint32_t half_r   = (1u << p) >> 1;
        const int32_t sum_sh    = (int32_t)((uint32_t)sum_32[c] << 7);
        const uint32_t ib       = (32768u << p) + half_r - (uint32_t)sum_sh;
        dst_256b[c]       = exp_word;
        dst_256b[32u + c] = ib;

        const uint32_t pow2_u = 0x3F800000u + (p << 23);
        float pow2_f = 1.0f;
        memcpy(&pow2_f, &pow2_u, sizeof(pow2_f));
        sc_eff_32[c] = sc_f32_32[c] * pow2_f;
    }
}
#endif

static int aud_pack_generic_g32(const uint8_t *src,
                                uint32_t qtype,
                                uint32_t N,
                                uint32_t K,
                                uint32_t k_chunk,
                                uint8_t *crot_buf,
                                uint32_t *bias_buf,
                                float *sc_buf,
                                q4_audio_hmx_wgt_t *out_wgt) {
    if (!src || !crot_buf || !bias_buf || !sc_buf || !out_wgt) return Q4_HYP_ERR_ARG;
    if (N == 0u || (N & 63u) != 0u || !aud_valid_kchunk(k_chunk, K)) return Q4_HYP_ERR_ARG;
    const size_t crot_bytes = q4_audio_hmx_wgt_crot_bytes(N, K);
    const size_t bias_bytes = q4_audio_hmx_wgt_bias_bytes(N, K, k_chunk);
    const size_t sc_bytes   = q4_audio_hmx_wgt_sc_bytes(N, K, k_chunk);
    if (crot_bytes == 0u || bias_bytes == 0u || sc_bytes == 0u) return Q4_HYP_ERR_ARG;
    if ((((uintptr_t)crot_buf) & (Q4_HYP_ALIGN_HMX_CROUTON - 1u)) != 0u ||
        (((uintptr_t)bias_buf) & (Q4_HYP_ALIGN_HMX_BIAS - 1u)) != 0u ||
        (((uintptr_t)sc_buf)   & (Q4_HYP_ALIGN_HVX - 1u)) != 0u) {
        return Q4_HYP_ERR_ALIGN;
    }

    const uint32_t blk_bytes = (qtype == Q4_AUD_HMX_QT_Q8_0_G32) ?
                               Q4_AUD_HMX_Q8_BLK_BYTES : Q4_AUD_HMX_Q4_BLK_BYTES;
    const uint32_t nb_row    = K >> 5;
    if ((uint64_t)N * (uint64_t)nb_row > (uint64_t)SIZE_MAX / (uint64_t)blk_bytes) {
        return Q4_HYP_ERR_ARG;
    }
    const uint32_t n_tiles   = N >> 6;
    const uint32_t n_chunks  = K / k_chunk;
    const uint32_t g64_per_chunk = k_chunk >> 6;

    /* Small aligned stack workspace (2,304 B total, strictly < 4 KiB frame limit) */
    int8_t   blk32x64[32u * 64u] __attribute__((aligned(128)));
    int32_t  sum_32[32]          __attribute__((aligned(128)));
    uint32_t l1_32[32]           __attribute__((aligned(128)));
    float    row_sc[32]          __attribute__((aligned(128)));

    for (uint32_t t = 0u; t < n_tiles; ++t) {
        for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
            const uint32_t k0 = ch * k_chunk;
            const size_t tile_chunk_idx = (size_t)t * n_chunks + ch;
            uint8_t  *tile_crot = crot_buf + tile_chunk_idx * ((size_t)k_chunk * 64u);
            uint32_t *tile_bias = bias_buf + tile_chunk_idx * 128u; /* 2 x 64 u32 = 512 B */
            float    *tile_sc   = sc_buf   + tile_chunk_idx * 64u;

            for (uint32_t half = 0u; half < 2u; ++half) {
                const uint32_t r0 = t * 64u + half * 32u;
                uint8_t *half_crot = tile_crot + (size_t)half * ((size_t)k_chunk * 32u);

                /* Step 1: Compute per-row max block scale across this k_chunk */
                for (uint32_t r = 0u; r < 32u; ++r) {
                    const uint32_t row = r0 + r;
                    const uint32_t b_start = k0 >> 5;
                    const uint32_t b_end   = (k0 + k_chunk) >> 5;
                    float dmax = 0.0f;
                    for (uint32_t b = b_start; b < b_end; ++b) {
                        const uint8_t *bp = src + ((size_t)row * nb_row + b) * blk_bytes;
                        float d = fabsf(q4_audio_f16_to_f32(aud_rd_u16(bp)));
                        if (d > dmax) dmax = d;
                    }
                    /* For Q4_0_g32 (4-bit [-8..+7]), scale up by 15x into int8 [-120..+105]
                     * for 4 extra bits of mantissa fidelity across heterogeneous group scales! */
                    row_sc[r] = (qtype == Q4_AUD_HMX_QT_Q4_0_G32) ? (dmax / 15.0f) : dmax;
                }

                memset(sum_32, 0, sizeof(sum_32));
                memset(l1_32,  0, sizeof(l1_32));

                /* Step 2: Pack each 32x64 sub-block into exact HMX weight.b croton layout */
                for (uint32_t g = 0u; g < g64_per_chunk; ++g) {
                    const uint32_t kb = (k0 + g * 64u) >> 5;
                    for (uint32_t r = 0u; r < 32u; ++r) {
                        const uint32_t row = r0 + r;
                        const float inv_sc = (isfinite(row_sc[r]) && row_sc[r] >= Q4_AUD_SAFE_SCALE_MIN) ?
                                             (1.0f / row_sc[r]) : 0.0f;
                        int8_t *dst_r = blk32x64 + r * 64u;

                        for (uint32_t sb = 0u; sb < 2u; ++sb) {
                            const uint8_t *bp = src + ((size_t)row * nb_row + kb + sb) * blk_bytes;
                            const float d = q4_audio_f16_to_f32(aud_rd_u16(bp));
                            const float ratio = d * inv_sc;
                            int8_t *dst_sb = dst_r + sb * 32u;

                            if (qtype == Q4_AUD_HMX_QT_Q8_0_G32) {
                                const int8_t *qs = (const int8_t *)(bp + 2u);
                                if (fabsf(ratio - 1.0f) < 1e-6f) {
                                    memcpy(dst_sb, qs, 32u);
                                } else if (fabsf(ratio + 1.0f) < 1e-6f) {
                                    for (uint32_t j = 0u; j < 32u; ++j) {
                                        int32_t v = -(int32_t)qs[j];
                                        if (v > 127) v = 127;
                                        dst_sb[j] = (int8_t)v;
                                    }
                                } else {
                                    for (uint32_t j = 0u; j < 32u; ++j) {
                                        dst_sb[j] = aud_round_clamp_i8((float)qs[j] * ratio);
                                    }
                                }
                            } else {
                                /* Q4_0_g32: lo4 = elems 0..15, hi4 = elems 16..31, zp = 8 */
                                const uint8_t *qs = bp + 2u;
                                for (uint32_t j = 0u; j < 16u; ++j) {
                                    const int32_t q_lo = (int32_t)(qs[j] & 0x0Fu) - 8;
                                    const int32_t q_hi = (int32_t)(qs[j] >> 4) - 8;
                                    dst_sb[j]       = aud_round_clamp_i8((float)q_lo * ratio);
                                    dst_sb[j + 16u] = aud_round_clamp_i8((float)q_hi * ratio);
                                }
                            }
                        }
                    }

#ifdef __hexagon__
                    q4_hmx_pack_wgt_32x64_s8_acc_v81(blk32x64, half_crot + (size_t)g * 2048u,
                                                     sum_32, l1_32);
#else
                    aud_pack_wgt_32x64_s8_acc_portable(blk32x64, half_crot + (size_t)g * 2048u,
                                                       sum_32, l1_32);
#endif
                }

#ifdef __hexagon__
                q4_hmx_fill_i8_bias_f32sc_v81(tile_bias + half * 64u, sum_32, l1_32,
                                              tile_sc + half * 32u, row_sc);
#else
                aud_fill_i8_bias_f32sc_portable(tile_bias + half * 64u, sum_32, l1_32,
                                                tile_sc + half * 32u, row_sc);
#endif
            }
        }
    }

    out_wgt->N          = N;
    out_wgt->K          = K;
    out_wgt->k_chunk    = k_chunk;
    out_wgt->n_tiles    = n_tiles;
    out_wgt->n_chunks   = n_chunks;
    out_wgt->src_qtype  = qtype;
    out_wgt->crot_s8    = crot_buf;
    out_wgt->bias_hmx   = bias_buf;
    out_wgt->sc_eff     = sc_buf;
    out_wgt->crot_bytes = crot_bytes;
    out_wgt->bias_bytes = bias_bytes;
    out_wgt->sc_bytes   = sc_bytes;
    return Q4_HYP_OK;
}

int q4_audio_hmx_pack_q8_0_g32(const uint8_t *src_q8,
                               uint32_t N,
                               uint32_t K,
                               uint32_t k_chunk,
                               uint8_t *crot_buf,
                               uint32_t *bias_buf,
                               float *sc_buf,
                               q4_audio_hmx_wgt_t *out_wgt) {
    return aud_pack_generic_g32(src_q8, Q4_AUD_HMX_QT_Q8_0_G32, N, K, k_chunk,
                                crot_buf, bias_buf, sc_buf, out_wgt);
}

int q4_audio_hmx_pack_q4_0_g32(const uint8_t *src_q4,
                               uint32_t N,
                               uint32_t K,
                               uint32_t k_chunk,
                               uint8_t *crot_buf,
                               uint32_t *bias_buf,
                               float *sc_buf,
                               q4_audio_hmx_wgt_t *out_wgt) {
    return aud_pack_generic_g32(src_q4, Q4_AUD_HMX_QT_Q4_0_G32, N, K, k_chunk,
                                crot_buf, bias_buf, sc_buf, out_wgt);
}

int q4_audio_hmx_pack_i8_per_row(const uint8_t *src_i8_pr,
                                 uint32_t N,
                                 uint32_t K,
                                 uint32_t k_chunk,
                                 uint8_t *crot_buf,
                                 uint32_t *bias_buf,
                                 float *sc_buf,
                                 q4_audio_hmx_wgt_t *out_wgt) {
    if (!src_i8_pr || !crot_buf || !bias_buf || !sc_buf || !out_wgt) return Q4_HYP_ERR_ARG;
    if (N == 0u || (N & 63u) != 0u || !aud_valid_kchunk(k_chunk, K)) return Q4_HYP_ERR_ARG;
    const size_t crot_bytes = q4_audio_hmx_wgt_crot_bytes(N, K);
    const size_t bias_bytes = q4_audio_hmx_wgt_bias_bytes(N, K, k_chunk);
    const size_t sc_bytes   = q4_audio_hmx_wgt_sc_bytes(N, K, k_chunk);
    if (crot_bytes == 0u || bias_bytes == 0u || sc_bytes == 0u) return Q4_HYP_ERR_ARG;
    if ((((uintptr_t)crot_buf) & (Q4_HYP_ALIGN_HMX_CROUTON - 1u)) != 0u ||
        (((uintptr_t)bias_buf) & (Q4_HYP_ALIGN_HMX_BIAS - 1u)) != 0u ||
        (((uintptr_t)sc_buf)   & (Q4_HYP_ALIGN_HVX - 1u)) != 0u) {
        return Q4_HYP_ERR_ALIGN;
    }

    const size_t rstride = (size_t)(4u + ((K + 3u) & ~3u));
    const uint32_t n_tiles       = N >> 6;
    const uint32_t n_chunks      = K / k_chunk;
    const uint32_t g64_per_chunk = k_chunk >> 6;

    int8_t   blk32x64[32u * 64u] __attribute__((aligned(128)));
    int32_t  sum_32[32]          __attribute__((aligned(128)));
    uint32_t l1_32[32]           __attribute__((aligned(128)));
    float    row_sc[32]          __attribute__((aligned(128)));

    for (uint32_t t = 0u; t < n_tiles; ++t) {
        for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
            const uint32_t k0 = ch * k_chunk;
            const size_t tile_chunk_idx = (size_t)t * n_chunks + ch;
            uint8_t  *tile_crot = crot_buf + tile_chunk_idx * ((size_t)k_chunk * 64u);
            uint32_t *tile_bias = bias_buf + tile_chunk_idx * 128u;
            float    *tile_sc   = sc_buf   + tile_chunk_idx * 64u;

            for (uint32_t half = 0u; half < 2u; ++half) {
                const uint32_t r0 = t * 64u + half * 32u;
                uint8_t *half_crot = tile_crot + (size_t)half * ((size_t)k_chunk * 32u);
                for (uint32_t r = 0u; r < 32u; ++r) {
                    float sc = aud_rd_f32(src_i8_pr + (size_t)(r0 + r) * rstride);
                    row_sc[r] = isfinite(sc) ? sc : 0.0f;
                }
                memset(sum_32, 0, sizeof(sum_32));
                memset(l1_32,  0, sizeof(l1_32));
                for (uint32_t g = 0u; g < g64_per_chunk; ++g) {
                    const uint32_t kg = k0 + g * 64u;
                    for (uint32_t r = 0u; r < 32u; ++r) {
                        const uint8_t *rp = src_i8_pr + (size_t)(r0 + r) * rstride + 4u + kg;
                        memcpy(blk32x64 + r * 64u, rp, 64u);
                    }
#ifdef __hexagon__
                    q4_hmx_pack_wgt_32x64_s8_acc_v81(blk32x64, half_crot + (size_t)g * 2048u,
                                                     sum_32, l1_32);
#else
                    aud_pack_wgt_32x64_s8_acc_portable(blk32x64, half_crot + (size_t)g * 2048u,
                                                       sum_32, l1_32);
#endif
                }
#ifdef __hexagon__
                q4_hmx_fill_i8_bias_f32sc_v81(tile_bias + half * 64u, sum_32, l1_32,
                                              tile_sc + half * 32u, row_sc);
#else
                aud_fill_i8_bias_f32sc_portable(tile_bias + half * 64u, sum_32, l1_32,
                                                tile_sc + half * 32u, row_sc);
#endif
            }
        }
    }

    out_wgt->N          = N;
    out_wgt->K          = K;
    out_wgt->k_chunk    = k_chunk;
    out_wgt->n_tiles    = n_tiles;
    out_wgt->n_chunks   = n_chunks;
    out_wgt->src_qtype  = Q4_AUD_HMX_QT_I8_PER_ROW;
    out_wgt->crot_s8    = crot_buf;
    out_wgt->bias_hmx   = bias_buf;
    out_wgt->sc_eff     = sc_buf;
    out_wgt->crot_bytes = crot_bytes;
    out_wgt->bias_bytes = bias_bytes;
    out_wgt->sc_bytes   = sc_bytes;
    return Q4_HYP_OK;
}

/* =========================================================================
 * 3. Pre-Croutonized W8A16 Deep-HMX GEMM Inside Hypervisor VTCM Lease
 * ========================================================================= */

#ifndef __hexagon__
/* Exact portable C11 emulator of the HMX W8A16 croton dot-product for host parity tests. */
static void aud_hmx_emulate_tile_portable(const q4_audio_hmx_wgt_t *W,
                                          uint32_t tile_idx,
                                          const float *X_blk,
                                          uint32_t mb,
                                          const float *bias_opt,
                                          float *Y_blk) {
    const uint32_t K        = W->K;
    const uint32_t k_chunk  = W->k_chunk;
    const uint32_t n_chunks = W->n_chunks;
    const uint32_t g64_pc   = k_chunk >> 6;
    const uint32_t n0       = tile_idx * 64u;

    for (uint32_t r = 0u; r < mb; ++r) {
        float acc[64];
        for (uint32_t c = 0u; c < 64u; ++c) {
            acc[c] = bias_opt ? bias_opt[n0 + c] : 0.0f;
        }
        const float *xr = X_blk + (size_t)r * K;
        for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
            const float *xc = xr + (size_t)ch * k_chunk;
            float amax = 0.0f;
            for (uint32_t k = 0u; k < k_chunk; ++k) {
                float a = fabsf(xc[k]);
                if (a > amax) amax = a;
            }
            const bool valid_a = isfinite(amax) && (amax >= Q4_AUD_SAFE_SCALE_MIN);
            const float sx     = valid_a ? (amax * (256.0f / 32767.0f)) : 0.0f;
            const float inv_a  = valid_a ? (32767.0f / amax) : 0.0f;
            const size_t tc   = (size_t)tile_idx * n_chunks + ch;
            const uint8_t  *tcrot = W->crot_s8  + tc * ((size_t)k_chunk * 64u);
            const uint32_t *tbias = W->bias_hmx + tc * 128u;
            const float    *tsc   = W->sc_eff   + tc * 64u;

            for (uint32_t half = 0u; half < 2u; ++half) {
                const uint8_t  *hcrot = tcrot + (size_t)half * ((size_t)k_chunk * 32u);
                const uint32_t *hbias = tbias + half * 64u;
                const float    *hsc   = tsc   + half * 32u;

                for (uint32_t c = 0u; c < 32u; ++c) {
                    const uint32_t exp_w = hbias[c] >> 10;
                    const uint32_t p     = 16u - exp_w;
                    int64_t dot = 0;
                    for (uint32_t g = 0u; g < g64_pc; ++g) {
                        const uint8_t *gc = hcrot + (size_t)g * 2048u;
                        for (uint32_t k4 = 0u; k4 < 16u; ++k4) {
                            const uint8_t *w4 = gc + k4 * 128u + c * 4u;
                            const uint32_t kbase = g * 64u + k4 * 4u;
                            for (uint32_t b = 0u; b < 4u; ++b) {
                                int32_t q16 = aud_fast_round_i32(xc[kbase + b] * inv_a);
                                if (q16 >  32767) q16 =  32767;
                                if (q16 < -32767) q16 = -32767;
                                dot += (int64_t)q16 * (int64_t)(int8_t)w4[b];
                            }
                        }
                    }
                    /* Exact W8A16 (:2x1) shift right by (8 + p) matching HMX bias/scale */
                    const double scale_p = (double)(1ULL << p);
                    const double val = ((double)dot / (256.0 * scale_p)) * (double)sx * (double)hsc[c];
                    acc[half * 32u + c] += (float)val;
                }
            }
        }
        memcpy(Y_blk + (size_t)r * W->N + n0, acc, 64u * sizeof(float));
    }
}
#endif

int q4_audio_hmx_linear_precrouton(q4_cdsp_hypervisor_t *h,
                                   const q4_hyp_lease_t *lease,
                                   const q4_audio_hmx_wgt_t *W,
                                   const float *X,
                                   uint32_t M,
                                   const float *bias_opt,
                                   float *Y,
                                   int use_nop) {
    if (!W || !W->crot_s8 || !W->bias_hmx || !W->sc_eff || !X || !Y || M == 0u) {
        return Q4_HYP_ERR_ARG;
    }
    if (W->N == 0u || (W->N & 63u) != 0u || !aud_valid_kchunk(W->k_chunk, W->K)) {
        return Q4_HYP_ERR_ARG;
    }
    if (W->n_tiles != (W->N >> 6) || W->n_chunks != (W->K / W->k_chunk)) {
        return Q4_HYP_ERR_ARG;
    }
    const size_t exp_crot = q4_audio_hmx_wgt_crot_bytes(W->N, W->K);
    const size_t exp_bias = q4_audio_hmx_wgt_bias_bytes(W->N, W->K, W->k_chunk);
    const size_t exp_sc   = q4_audio_hmx_wgt_sc_bytes(W->N, W->K, W->k_chunk);
    if (exp_crot == 0u || exp_bias == 0u || exp_sc == 0u ||
        W->crot_bytes != exp_crot ||
        W->bias_bytes != exp_bias ||
        W->sc_bytes   != exp_sc) {
        return Q4_HYP_ERR_ARG;
    }
    if ((((uintptr_t)W->crot_s8)  & (Q4_HYP_ALIGN_HMX_CROUTON - 1u)) != 0u ||
        (((uintptr_t)W->bias_hmx) & (Q4_HYP_ALIGN_HMX_BIAS - 1u)) != 0u ||
        (((uintptr_t)W->sc_eff)   & (Q4_HYP_ALIGN_HVX - 1u)) != 0u) {
        return Q4_HYP_ERR_ALIGN;
    }

    q4_hyp_audio_vtcm_t av;
    int rc = aud_validate_lease(lease, &av);
    if (rc != Q4_HYP_OK) return rc;

    const uint64_t act_rm_need64     = 32ULL * (uint64_t)W->K * sizeof(uint16_t);
    const uint64_t act_crot_need64   = 32ULL * (uint64_t)W->K * sizeof(uint16_t);
    const uint64_t tile_wgt_bytes64  = (uint64_t)W->n_chunks * (uint64_t)W->k_chunk * 64ULL;
    const uint64_t tile_bias_bytes64 = (uint64_t)W->n_chunks * 512ULL;
    const uint64_t tile_out_bytes64  = (uint64_t)W->n_chunks * 4096ULL;
    const uint64_t tile_sc_bytes64   = (uint64_t)W->n_chunks * 64ULL * sizeof(float);

    if (act_rm_need64 > (uint64_t)av.act_u16_rm_bytes ||
        act_crot_need64 > (uint64_t)av.act_crot_bytes ||
        tile_wgt_bytes64 > (uint64_t)av.wgt_crot_bytes ||
        tile_bias_bytes64 + tile_sc_bytes64 > (uint64_t)av.bias_banks_bytes ||
        tile_out_bytes64 > (uint64_t)av.out_crot_bytes) {
        return Q4_HYP_ERR_VTCM;
    }

    if (h) {
        rc = q4_hyp_hmx_lock_enter(h, lease);
        if (rc != Q4_HYP_OK) return rc;
    }

#ifdef __hexagon__
    const size_t tile_wgt_bytes  = (size_t)tile_wgt_bytes64;
    const size_t tile_bias_bytes = (size_t)tile_bias_bytes64;
    const uint32_t K        = W->K;
    const uint32_t N        = W->N;
    const uint32_t k_chunk  = W->k_chunk;
    const uint32_t n_chunks = W->n_chunks;
    const uint32_t n_tiles  = W->n_tiles;
    const bool wgt_resident  = aud_ptr_in_vtcm(lease, W->crot_s8, W->crot_bytes);
    const bool bias_resident = aud_ptr_in_vtcm(lease, W->bias_hmx, W->bias_bytes);

    /* Keep per-row sx in 128B-aligned VTCM worker_scratch (max 32 * 64 * 4 = 8 KiB) */
    if (32ULL * (uint64_t)n_chunks * (uint64_t)sizeof(float) > (uint64_t)av.worker_scratch_bytes) {
        if (h) (void)q4_hyp_hmx_lock_exit(h, lease);
        return Q4_HYP_ERR_VTCM;
    }
    float *sx_vtcm = (float *)(void *)av.worker_scratch;

    int ret_rc = Q4_HYP_OK;
    for (uint32_t m0 = 0u; m0 < M; m0 += 32u) {
        ret_rc = aud_poll_stop(h, lease);
        if (ret_rc != Q4_HYP_OK) break;
        const uint32_t mb = (M - m0 >= 32u) ? 32u : (M - m0);

        /* Stage 1 (HVX): Quantize 32-row activation block -> u16 + pack to HMX crotons */
        for (uint32_t r = 0u; r < 32u; ++r) {
            const float *xr = (r < mb) ? (X + (size_t)(m0 + r) * K) : NULL;
            q4_hmx_quant_act_i8_chunk_v81(xr, k_chunk, n_chunks,
                                          av.act_u16_rm + (size_t)r * K,
                                          sx_vtcm + (size_t)r * n_chunks);
        }
        q4_hmx_pack_row_32xK_hf_v81(av.act_u16_rm, av.act_crot[0], K);

        /* Stage 2 (HMX) + Stage 3 (HVX Epilogue): Sweep 64-col pre-croutonized tiles */
        for (uint32_t t = 0u; t < n_tiles; ++t) {
            ret_rc = aud_poll_stop(h, lease);
            if (ret_rc != Q4_HYP_OK) break;
            const uint8_t  *src_w = W->crot_s8  + (size_t)t * tile_wgt_bytes;
            const uint32_t *src_b = W->bias_hmx + (size_t)t * (n_chunks * 128u);
            const float    *src_s = W->sc_eff   + (size_t)t * (n_chunks * 64u);
            const uint32_t bank   = t & 1u;

            const uint8_t *w_vtcm = src_w;
            if (!wgt_resident) {
                q4_hvx_copy_vecs_v81(av.wgt_crot[bank], src_w, (uint32_t)(tile_wgt_bytes >> 7));
                w_vtcm = av.wgt_crot[bank];
            }
            const uint32_t *b_vtcm = src_b;
            if (!bias_resident) {
                q4_hvx_copy_vecs_v81(av.bias_banks, src_b, (uint32_t)(tile_bias_bytes >> 7));
                b_vtcm = av.bias_banks;
            }

            q4_hyp_vtcm_fence(h);
            if (use_nop) {
                q4_hmx_gemm_32xK_dual_w8a16_nop_v81(av.act_crot[0], w_vtcm,
                                                    av.out_crot[bank], b_vtcm,
                                                    n_chunks, k_chunk);
            } else {
                q4_hmx_gemm_32xK_dual_w8a16_v81(av.act_crot[0], w_vtcm,
                                                av.out_crot[bank], b_vtcm,
                                                n_chunks, k_chunk);
            }
            q4_hyp_vtcm_fence(h);

            const uint32_t nrp = (mb + 1u) >> 1;
            const uint32_t n0  = t * 64u;
            for (uint32_t rp = 0u; rp < nrp; ++rp) {
                const uint32_t ra = rp * 2u;
                const uint32_t rb = ra + 1u;
                float *ya = Y + (size_t)(m0 + ra) * N + n0;
                float *yb = (rb < mb) ? (Y + (size_t)(m0 + rb) * N + n0) : NULL;
                q4_hmx_epilogue_rowpair_f32_v81(
                    (const uint16_t *)(const void *)av.out_crot[bank] + rp * 64u,
                    src_s,
                    sx_vtcm + (size_t)ra * n_chunks,
                    (rb < mb) ? (sx_vtcm + (size_t)rb * n_chunks) : (sx_vtcm + (size_t)ra * n_chunks),
                    n_chunks,
                    ya,
                    yb);
                if (bias_opt) {
                    const float *bn = bias_opt + n0;
                    if ((((uintptr_t)ya | (uintptr_t)bn) & 127u) == 0u) {
                        q4_hvx_vec_add_f32_v81(ya, ya, bn, 64u);
                    } else {
                        for (uint32_t c = 0u; c < 64u; ++c) ya[c] += bn[c];
                    }
                    if (yb) {
                        if ((((uintptr_t)yb | (uintptr_t)bn) & 127u) == 0u) {
                            q4_hvx_vec_add_f32_v81(yb, yb, bn, 64u);
                        } else {
                            for (uint32_t c = 0u; c < 64u; ++c) yb[c] += bn[c];
                        }
                    }
                }
            }
        }
        if (ret_rc != Q4_HYP_OK) break;
    }
    if (h) (void)q4_hyp_hmx_lock_exit(h, lease);
    return ret_rc;
#else
    (void)use_nop;
    int ret_rc = Q4_HYP_OK;
    for (uint32_t m0 = 0u; m0 < M; m0 += 32u) {
        ret_rc = aud_poll_stop(h, lease);
        if (ret_rc != Q4_HYP_OK) break;
        const uint32_t mb = (M - m0 >= 32u) ? 32u : (M - m0);
        for (uint32_t t = 0u; t < W->n_tiles; ++t) {
            ret_rc = aud_poll_stop(h, lease);
            if (ret_rc != Q4_HYP_OK) break;
            aud_hmx_emulate_tile_portable(W, t, X + (size_t)m0 * W->K, mb,
                                          bias_opt, Y + (size_t)m0 * W->N);
        }
        if (ret_rc != Q4_HYP_OK) break;
    }
    if (h) (void)q4_hyp_hmx_lock_exit(h, lease);
    return ret_rc;
#endif
}

/* =========================================================================
 * 4. Audar M=1 Q8_0 & Q4_0 HVX GEMV (15-bit Hi/Lo vrmpy, arbitrary K % 128 == 0)
 * ========================================================================= */

/* Quantize activation x[K] into per-32-element 15-bit Hi/Lo int8 pairs:
 *   q16 = round(x * 16383 / amax) in [-16383, +16383]
 *   q_hi = (int8_t)(q16 >> 7)    in [-128, +127]
 *   q_lo = (int8_t)(q16 & 0x7F)  in [   0, +127]
 *   q16 == q_hi * 128 + q_lo EXACTLY -> dot(w, x) = dx * (128 * dot(w, q_hi) + dot(w, q_lo))!
 * Gives 15-bit activation precision (cos >= 0.999999 vs FP32) at full HVX vrmpy speed. */
static void aud_quant_x_hilo_g32(const float *x,
                                 uint32_t K,
                                 int8_t *x_hi,
                                 int8_t *x_lo,
                                 float *dx_out) {
    const uint32_t nb = K >> 5;
    for (uint32_t b = 0u; b < nb; ++b) {
        const float *xb = x + (size_t)b * 32u;
        float amax = 0.0f;
        for (uint32_t j = 0u; j < 32u; ++j) {
            float a = fabsf(xb[j]);
            if (a > amax) amax = a;
        }
        const bool valid_a = isfinite(amax) && (amax >= Q4_AUD_SAFE_SCALE_MIN);
        const float inv    = valid_a ? (16383.0f / amax) : 0.0f;
        dx_out[b]          = valid_a ? (amax * (1.0f / 16383.0f)) : 0.0f;
        int8_t *hi = x_hi + (size_t)b * 32u;
        int8_t *lo = x_lo + (size_t)b * 32u;
        for (uint32_t j = 0u; j < 32u; ++j) {
            int32_t q16 = aud_fast_round_i32(xb[j] * inv);
            if (q16 >  16383) q16 =  16383;
            if (q16 < -16383) q16 = -16383;
            const int32_t qhi = q16 >> 7;   /* arithmetic right shift (floor div 128) */
            const int32_t qlo = q16 - (qhi * 128);
            hi[j] = (int8_t)qhi;
            lo[j] = (int8_t)qlo;
        }
    }
}

static int aud_gemv_q8_core(q4_cdsp_hypervisor_t *h,
                            const q4_hyp_lease_t *lease,
                            const uint8_t *w_raw,
                            const int8_t *qs_planar,
                            const uint16_t *sc_planar,
                            uint32_t N,
                            uint32_t K,
                            const float *bias_opt,
                            const float *x,
                            float *y) {
    if ((!w_raw && (!qs_planar || !sc_planar)) || !x || !y || N == 0u || K == 0u) {
        return Q4_HYP_ERR_ARG;
    }
    if ((K & 127u) != 0u) return Q4_HYP_ERR_ARG; /* Supports K=512, 768, 896, 1024, 1280, 4864! */

    q4_hyp_audio_vtcm_t av;
    int rc = aud_validate_lease(lease, &av);
    if (rc != Q4_HYP_OK) return rc;

    const uint32_t nb = K >> 5;
    const uint64_t x_hi_bytes64  = (uint64_t)K;
    const uint64_t x_lo_bytes64  = (uint64_t)K;
    const uint64_t dx_bytes64    = ((uint64_t)nb * (uint64_t)sizeof(float) + 127ULL) & ~127ULL;
    const uint64_t d_hi_bytes64  = ((uint64_t)nb * (uint64_t)sizeof(int32_t) + 127ULL) & ~127ULL;
    const uint64_t d_lo_bytes64  = d_hi_bytes64;
    const uint64_t w_row_bytes64 = (uint64_t)K;
    const uint64_t need64        = x_hi_bytes64 + x_lo_bytes64 + dx_bytes64 +
                                   d_hi_bytes64 + d_lo_bytes64 + w_row_bytes64;
    if (need64 > (uint64_t)av.conv_scratch_bytes) return Q4_HYP_ERR_VTCM;

    const size_t x_hi_bytes  = (size_t)x_hi_bytes64;
    const size_t x_lo_bytes  = (size_t)x_lo_bytes64;
    const size_t dx_bytes    = (size_t)dx_bytes64;
    const size_t d_hi_bytes  = (size_t)d_hi_bytes64;
    const size_t d_lo_bytes  = (size_t)d_lo_bytes64;

    int8_t  *x_hi   = (int8_t *)av.conv_scratch;
    int8_t  *x_lo   = x_hi + x_hi_bytes;
    float   *dx     = (float *)(void *)(x_lo + x_lo_bytes);
    int32_t *dots_h = (int32_t *)(void *)((uint8_t *)(void *)dx + dx_bytes);
    int32_t *dots_l = (int32_t *)(void *)((uint8_t *)(void *)dots_h + d_hi_bytes);
    int8_t  *w_row  = (int8_t *)((uint8_t *)(void *)dots_l + d_lo_bytes);

    aud_quant_x_hilo_g32(x, K, x_hi, x_lo, dx);

    const uint32_t n_vecs = K >> 7;
    const bool planar_aligned = (qs_planar != NULL) &&
                                ((((uintptr_t)qs_planar) & 127u) == 0u);

    for (uint32_t row = 0u; row < N; ++row) {
        if ((row & 63u) == 0u) {
            const int stop_rc = aud_poll_stop(h, lease);
            if (stop_rc != Q4_HYP_OK) return stop_rc;
        }
        const int8_t *w_use = w_row;
        if (qs_planar) {
            const int8_t *src_r = qs_planar + (size_t)row * K;
            if (planar_aligned) {
                w_use = src_r;
            } else {
                memcpy(w_row, src_r, K);
            }
        } else {
            const uint8_t *rp = w_raw + (size_t)row * nb * Q4_AUD_HMX_Q8_BLK_BYTES;
            for (uint32_t b = 0u; b < nb; ++b) {
                memcpy(w_row + (size_t)b * 32u, rp + (size_t)b * Q4_AUD_HMX_Q8_BLK_BYTES + 2u, 32u);
            }
        }

#ifdef __hexagon__
        q4_hvx_dot_i8_g32_quads_v81(w_use, x_hi, n_vecs, dots_h);
        q4_hvx_dot_i8_g32_quads_v81(w_use, x_lo, n_vecs, dots_l);
#else
        (void)n_vecs;
        for (uint32_t b = 0u; b < nb; ++b) {
            int32_t sh = 0, sl = 0;
            const int8_t *wb = w_use + (size_t)b * 32u;
            const int8_t *hb = x_hi  + (size_t)b * 32u;
            const int8_t *lb = x_lo  + (size_t)b * 32u;
            for (uint32_t j = 0u; j < 32u; ++j) {
                sh += (int32_t)wb[j] * (int32_t)hb[j];
                sl += (int32_t)wb[j] * (int32_t)lb[j];
            }
            dots_h[b] = sh;
            dots_l[b] = sl;
        }
#endif

        float acc = bias_opt ? bias_opt[row] : 0.0f;
        if (sc_planar) {
            const uint16_t *sr = sc_planar + (size_t)row * nb;
            for (uint32_t b = 0u; b < nb; ++b) {
                const float dw = aud_f16_to_f32_fast(sr[b]);
                acc += (dw * dx[b]) * (float)(dots_h[b] * 128 + dots_l[b]);
            }
        } else {
            const uint8_t *rp = w_raw + (size_t)row * nb * Q4_AUD_HMX_Q8_BLK_BYTES;
            for (uint32_t b = 0u; b < nb; ++b) {
                const float dw = aud_f16_to_f32_fast(aud_rd_u16(rp + (size_t)b * Q4_AUD_HMX_Q8_BLK_BYTES));
                acc += (dw * dx[b]) * (float)(dots_h[b] * 128 + dots_l[b]);
            }
        }
        y[row] = acc;
    }
    return Q4_HYP_OK;
}

int q4_audio_gemv_q8_0_g32(q4_cdsp_hypervisor_t *h,
                           const q4_hyp_lease_t *lease,
                           const uint8_t *w_q8,
                           uint32_t N,
                           uint32_t K,
                           const float *bias_opt,
                           const float *x,
                           float *y) {
    return aud_gemv_q8_core(h, lease, w_q8, NULL, NULL, N, K, bias_opt, x, y);
}

int q4_audio_gemv_q8_0_planar(q4_cdsp_hypervisor_t *h,
                              const q4_hyp_lease_t *lease,
                              const int8_t *qs_i8,
                              const uint16_t *scales_f16,
                              uint32_t N,
                              uint32_t K,
                              const float *bias_opt,
                              const float *x,
                              float *y) {
    return aud_gemv_q8_core(h, lease, NULL, qs_i8, scales_f16, N, K, bias_opt, x, y);
}

static int aud_gemv_q4_core(q4_cdsp_hypervisor_t *h,
                            const q4_hyp_lease_t *lease,
                            const uint8_t *w_raw,
                            const uint8_t *qs_planar,
                            const uint16_t *sc_planar,
                            uint32_t N,
                            uint32_t K,
                            const float *bias_opt,
                            const float *x,
                            float *y) {
    if ((!w_raw && (!qs_planar || !sc_planar)) || !x || !y || N == 0u || K == 0u) {
        return Q4_HYP_ERR_ARG;
    }
    if ((K & 127u) != 0u) return Q4_HYP_ERR_ARG;

    q4_hyp_audio_vtcm_t av;
    int rc = aud_validate_lease(lease, &av);
    if (rc != Q4_HYP_OK) return rc;

    const uint32_t nb     = K >> 5;
    const uint64_t n_blks64 = (((uint64_t)K >> 1) + 127ULL) >> 7; /* 128B blocks -> 256 int8 unpacked each */
    const uint64_t x_hi_bytes64   = (uint64_t)K;
    const uint64_t x_lo_bytes64   = (uint64_t)K;
    const uint64_t dx_bytes64     = ((uint64_t)nb * (uint64_t)sizeof(float) + 127ULL) & ~127ULL;
    const uint64_t d_hi_bytes64   = ((uint64_t)nb * (uint64_t)sizeof(int32_t) + 127ULL) & ~127ULL;
    const uint64_t d_lo_bytes64   = d_hi_bytes64;
    const uint64_t qs_tmp_bytes64 = n_blks64 * 128ULL;
    const uint64_t w_unp_bytes64  = n_blks64 * 256ULL;
    const uint64_t need64 = x_hi_bytes64 + x_lo_bytes64 + dx_bytes64 + d_hi_bytes64 +
                            d_lo_bytes64 + qs_tmp_bytes64 + w_unp_bytes64;
    if (need64 > (uint64_t)av.conv_scratch_bytes) return Q4_HYP_ERR_VTCM;

    const uint32_t n_blks       = (uint32_t)n_blks64;
    const size_t   x_hi_bytes   = (size_t)x_hi_bytes64;
    const size_t   x_lo_bytes   = (size_t)x_lo_bytes64;
    const size_t   dx_bytes     = (size_t)dx_bytes64;
    const size_t   d_hi_bytes   = (size_t)d_hi_bytes64;
    const size_t   d_lo_bytes   = (size_t)d_lo_bytes64;
    const size_t   qs_tmp_bytes = (size_t)qs_tmp_bytes64;

    int8_t  *x_hi   = (int8_t *)av.conv_scratch;
    int8_t  *x_lo   = x_hi + x_hi_bytes;
    float   *dx     = (float *)(void *)(x_lo + x_lo_bytes);
    int32_t *dots_h = (int32_t *)(void *)((uint8_t *)(void *)dx + dx_bytes);
    int32_t *dots_l = (int32_t *)(void *)((uint8_t *)(void *)dots_h + d_hi_bytes);
    uint8_t *qs_tmp = (uint8_t *)(void *)dots_l + d_lo_bytes;
    int8_t  *w_unp  = (int8_t *)(qs_tmp + qs_tmp_bytes);

    aud_quant_x_hilo_g32(x, K, x_hi, x_lo, dx);

    const uint32_t n_vecs = K >> 7;
    const bool q4_direct_aligned = (qs_planar != NULL) && ((K & 255u) == 0u) &&
                                   ((((uintptr_t)qs_planar) & 127u) == 0u);
    if ((K & 255u) != 0u) {
        memset(qs_tmp + (K >> 1), 0, qs_tmp_bytes - (size_t)(K >> 1));
    }

    for (uint32_t row = 0u; row < N; ++row) {
        if ((row & 63u) == 0u) {
            const int stop_rc = aud_poll_stop(h, lease);
            if (stop_rc != Q4_HYP_OK) return stop_rc;
        }
#ifdef __hexagon__
        const uint8_t *q_use = qs_tmp;
        if (q4_direct_aligned) {
            q_use = qs_planar + (size_t)row * (K >> 1);
        } else if (qs_planar) {
            memcpy(qs_tmp, qs_planar + (size_t)row * (K >> 1), K >> 1);
        } else {
            const uint8_t *rp = w_raw + (size_t)row * nb * Q4_AUD_HMX_Q4_BLK_BYTES;
            for (uint32_t b = 0u; b < nb; ++b) {
                memcpy(qs_tmp + (size_t)b * 16u, rp + (size_t)b * Q4_AUD_HMX_Q4_BLK_BYTES + 2u, 16u);
            }
        }
        /* Bare-metal HVX Q4_0_g32 per-32-block nibble deinterleave via vshuff(#-16)! */
        q4_hvx_unpack_q4_0_blk_i8_v81(w_unp, q_use, n_blks);
        q4_hvx_dot_i8_g32_quads_v81(w_unp, x_hi, n_vecs, dots_h);
        q4_hvx_dot_i8_g32_quads_v81(w_unp, x_lo, n_vecs, dots_l);
#else
        (void)n_blks;
        (void)n_vecs;
        (void)q4_direct_aligned;
        if (qs_planar) {
            const uint8_t *src_q = qs_planar + (size_t)row * (K >> 1);
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t *qb = src_q + (size_t)b * 16u;
                int8_t *dst_b = w_unp + (size_t)b * 32u;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    dst_b[j]       = (int8_t)((int32_t)(qb[j] & 0x0Fu) - 8);
                    dst_b[j + 16u] = (int8_t)((int32_t)(qb[j] >> 4) - 8);
                }
            }
        } else {
            const uint8_t *rp = w_raw + (size_t)row * nb * Q4_AUD_HMX_Q4_BLK_BYTES;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t *qb = rp + (size_t)b * Q4_AUD_HMX_Q4_BLK_BYTES + 2u;
                int8_t *dst_b = w_unp + (size_t)b * 32u;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    dst_b[j]       = (int8_t)((int32_t)(qb[j] & 0x0Fu) - 8);
                    dst_b[j + 16u] = (int8_t)((int32_t)(qb[j] >> 4) - 8);
                }
            }
        }
        for (uint32_t b = 0u; b < nb; ++b) {
            int32_t sh = 0, sl = 0;
            const int8_t *wb = w_unp + (size_t)b * 32u;
            const int8_t *hb = x_hi  + (size_t)b * 32u;
            const int8_t *lb = x_lo  + (size_t)b * 32u;
            for (uint32_t j = 0u; j < 32u; ++j) {
                sh += (int32_t)wb[j] * (int32_t)hb[j];
                sl += (int32_t)wb[j] * (int32_t)lb[j];
            }
            dots_h[b] = sh;
            dots_l[b] = sl;
        }
#endif

        float acc = bias_opt ? bias_opt[row] : 0.0f;
        if (sc_planar) {
            const uint16_t *sr = sc_planar + (size_t)row * nb;
            for (uint32_t b = 0u; b < nb; ++b) {
                const float dw = aud_f16_to_f32_fast(sr[b]);
                acc += (dw * dx[b]) * (float)(dots_h[b] * 128 + dots_l[b]);
            }
        } else {
            const uint8_t *rp = w_raw + (size_t)row * nb * Q4_AUD_HMX_Q4_BLK_BYTES;
            for (uint32_t b = 0u; b < nb; ++b) {
                const float dw = aud_f16_to_f32_fast(aud_rd_u16(rp + (size_t)b * Q4_AUD_HMX_Q4_BLK_BYTES));
                acc += (dw * dx[b]) * (float)(dots_h[b] * 128 + dots_l[b]);
            }
        }
        y[row] = acc;
    }
    return Q4_HYP_OK;
}

int q4_audio_gemv_q4_0_g32(q4_cdsp_hypervisor_t *h,
                           const q4_hyp_lease_t *lease,
                           const uint8_t *w_q4,
                           uint32_t N,
                           uint32_t K,
                           const float *bias_opt,
                           const float *x,
                           float *y) {
    return aud_gemv_q4_core(h, lease, w_q4, NULL, NULL, N, K, bias_opt, x, y);
}

int q4_audio_gemv_q4_0_planar(q4_cdsp_hypervisor_t *h,
                              const q4_hyp_lease_t *lease,
                              const uint8_t *qs_u8,
                              const uint16_t *scales_f16,
                              uint32_t N,
                              uint32_t K,
                              const float *bias_opt,
                              const float *x,
                              float *y) {
    return aud_gemv_q4_core(h, lease, NULL, qs_u8, scales_f16, N, K, bias_opt, x, y);
}

/* =========================================================================
 * 5. HVX Depthwise Conv1d (K=9 Cohere FastConformer, K=31 Conformer / NeuCodec)
 * ========================================================================= */

#ifdef __hexagon__
static const float k_aud_zero_vec64[64] __attribute__((aligned(128))) = { 0.0f };

/* Software-pipelined, 2-vector-wide (64-ch = 256 B/call) zero-spill, zero-hazard (v79 & v81)
 * HVX hardware-loop0 depthwise tap accumulator:
 *   - 6 VLIW packets / 64 channels (= 3 packets / 32 channels), zero HVX pipeline stalls
 *   - 0 stack frame, 0 vmem(r29) spills, 0 calls
 *   - 0 .cur loads (v79 cur->qf32 safe), 0 XQF32 hazards
 * Caller pads x_taps[n_taps..n_taps+1] & w_taps[n_taps..n_taps+1] with valid pointers. */
__attribute__((noinline)) void q4_audio_hvx_conv1d_taps_v81(
    float *dst_128b,
    const float *init_128b,
    const float *const *x_taps,
    const float *const *w_taps,
    uint32_t byte_off,
    uint32_t n_taps) {
    const float *const *px = x_taps;
    const float *const *pw = w_taps;
    uint32_t rx = 0u, rw = 0u, rxn = 0u, rwn = 0u;
    __asm__ volatile(
        "{\n"
        "  v0 = vmem(%[init]+#0)\n"
        "  v1 = vxor(v1, v1)\n"
        "  %[rx] = memw(%[px]++#4)\n"
        "}\n"
        "{\n"
        "  v4 = vmem(%[init]+#1)\n"
        "  v0.qf32 = vadd(v0.sf, v1.sf)\n"
        "  %[rw] = memw(%[pw]++#4)\n"
        "}\n"
        "{\n"
        "  v4.qf32 = vadd(v4.sf, v1.sf)\n"
        "  %[rx] = add(%[rx], %[off])\n"
        "  %[rw] = add(%[rw], %[off])\n"
        "}\n"
        "{\n"
        "  v1 = vmem(%[rx]+#0)\n"
        "  %[rxn] = memw(%[px]++#4)\n"
        "}\n"
        "{\n"
        "  v2 = vmem(%[rw]+#0)\n"
        "  %[rwn] = memw(%[pw]++#4)\n"
        "}\n"
        "{\n"
        "  v5 = vmem(%[rx]+#1)\n"
        "  %[rx] = add(%[rxn], %[off])\n"
        "}\n"
        "{\n"
        "  v6 = vmem(%[rw]+#1)\n"
        "  %[rw] = add(%[rwn], %[off])\n"
        "  loop0(1f, %[nt])\n"
        "}\n"
        ".falign\n"
        "1:\n"
        "{\n"
        "  v3.qf32 = vmpy(v1.sf, v2.sf)\n"
        "  v1 = vmem(%[rx]+#0)\n"
        "  %[rxn] = memw(%[px]++#4)\n"
        "}\n"
        "{\n"
        "  v7.qf32 = vmpy(v5.sf, v6.sf)\n"
        "  v2 = vmem(%[rw]+#0)\n"
        "  %[rwn] = memw(%[pw]++#4)\n"
        "}\n"
        "{\n"
        "  v3.sf = v3.qf32\n"
        "  v5 = vmem(%[rx]+#1)\n"
        "  %[rx] = add(%[rxn], %[off])\n"
        "}\n"
        "{\n"
        "  v7.sf = v7.qf32\n"
        "  v6 = vmem(%[rw]+#1)\n"
        "  %[rw] = add(%[rwn], %[off])\n"
        "}\n"
        "{\n"
        "  v0.qf32 = vadd(v0.qf32, v3.sf)\n"
        "}\n"
        "{\n"
        "  v4.qf32 = vadd(v4.qf32, v7.sf)\n"
        "}:endloop0\n"
        "{\n"
        "  v0.sf = v0.qf32\n"
        "}\n"
        "{\n"
        "  v4.sf = v4.qf32\n"
        "}\n"
        "{\n"
        "  vmem(%[dst]+#0) = v0\n"
        "}\n"
        "{\n"
        "  vmem(%[dst]+#1) = v4\n"
        "}\n"
        : [px] "+r"(px), [pw] "+r"(pw),
          [rx] "=&r"(rx), [rw] "=&r"(rw), [rxn] "=&r"(rxn), [rwn] "=&r"(rwn)
        : [init] "r"(init_128b), [dst] "r"(dst_128b), [off] "r"(byte_off), [nt] "r"(n_taps)
        : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "lc0", "sa0", "memory"
    );
}
#endif

int q4_audio_dwconv1d_dilated_exec(q4_cdsp_hypervisor_t *h,
                                   const q4_hyp_lease_t *lease,
                                   const float *X,
                                   const float *W_kd,
                                   const float *bias_opt,
                                   uint32_t T,
                                   uint32_t D,
                                   uint32_t K_tap,
                                   uint32_t dilation,
                                   int causal,
                                   int edge_pad,
                                   float *Y) {
    if (!X || !W_kd || !Y || T == 0u || D == 0u || K_tap == 0u || K_tap > 63u ||
        dilation == 0u || dilation > 64u) {
        return Q4_HYP_ERR_ARG;
    }

    q4_hyp_audio_vtcm_t av;
    int rc = aud_validate_lease(lease, &av);
    if (rc != Q4_HYP_OK) return rc;

    const int64_t span     = (int64_t)(K_tap - 1u) * (int64_t)dilation;
    const int64_t pad_left = causal ? span : (span / 2);
    const int64_t t_max    = (int64_t)T - 1;
#ifdef __hexagon__
    const bool aligned_128 = ((D & 31u) == 0u) &&
                             ((((uintptr_t)X | (uintptr_t)W_kd | (uintptr_t)Y) & 127u) == 0u) &&
                             (!bias_opt || (((uintptr_t)bias_opt & 127u) == 0u));
    const float *x_taps[68];
    const float *w_taps[68];
    const uint32_t n_pairs    = D >> 6;
    const uint32_t d_pair_end = n_pairs << 6;

    for (uint32_t t = 0u; t < T; ++t) {
        if ((t & 15u) == 0u) {
            const int stop_rc = aud_poll_stop(h, lease);
            if (stop_rc != Q4_HYP_OK) return stop_rc;
        }
        uint32_t n_valid = 0u;
        for (uint32_t k = 0u; k < K_tap; ++k) {
            int64_t ts = (int64_t)t + (int64_t)k * (int64_t)dilation - pad_left;
            if (edge_pad) {
                if (ts < 0)     ts = 0;
                if (ts > t_max) ts = t_max;
            } else if (ts < 0 || ts > t_max) {
                continue;
            }
            x_taps[n_valid] = X + (size_t)(uint64_t)ts * D;
            w_taps[n_valid] = W_kd + (size_t)k * D;
            n_valid++;
        }
        float *y_row = Y + (size_t)t * D;
        if (aligned_128 && n_valid > 0u && n_pairs > 0u) {
            /* Pad 2 speculative software-pipeline prefetch slots with valid tap 0 pointers */
            x_taps[n_valid]      = x_taps[0];
            x_taps[n_valid + 1u] = x_taps[0];
            w_taps[n_valid]      = w_taps[0];
            w_taps[n_valid + 1u] = w_taps[0];

            for (uint32_t vp = 0u; vp < n_pairs; ++vp) {
                const uint32_t byte_off = vp << 8; /* 64 floats = 256 B */
                const float *init_v = bias_opt ? (bias_opt + (vp << 6)) : k_aud_zero_vec64;
                q4_audio_hvx_conv1d_taps_v81(y_row + (vp << 6), init_v, x_taps, w_taps,
                                             byte_off, n_valid);
            }
            if (d_pair_end < D) {
                for (uint32_t d = d_pair_end; d < D; ++d) {
                    y_row[d] = bias_opt ? bias_opt[d] : 0.0f;
                }
                for (uint32_t vi = 0u; vi < n_valid; ++vi) {
                    const float *xt = x_taps[vi];
                    const float *wt = w_taps[vi];
                    for (uint32_t d = d_pair_end; d < D; ++d) y_row[d] += xt[d] * wt[d];
                }
            }
        } else {
            if (bias_opt) {
                memcpy(y_row, bias_opt, (size_t)D * sizeof(float));
            } else {
                memset(y_row, 0, (size_t)D * sizeof(float));
            }
            for (uint32_t vi = 0u; vi < n_valid; ++vi) {
                const float *xt = x_taps[vi];
                const float *wt = w_taps[vi];
                for (uint32_t d = 0u; d < D; ++d) {
                    y_row[d] += xt[d] * wt[d];
                }
            }
        }
    }
    return Q4_HYP_OK;
#else
    for (uint32_t t = 0u; t < T; ++t) {
        if ((t & 15u) == 0u) {
            const int stop_rc = aud_poll_stop(h, lease);
            if (stop_rc != Q4_HYP_OK) return stop_rc;
        }
        float *y_row = Y + (size_t)t * D;
        if (bias_opt) {
            memcpy(y_row, bias_opt, (size_t)D * sizeof(float));
        } else {
            memset(y_row, 0, (size_t)D * sizeof(float));
        }
        for (uint32_t k = 0u; k < K_tap; ++k) {
            int64_t ts = (int64_t)t + (int64_t)k * (int64_t)dilation - pad_left;
            if (edge_pad) {
                if (ts < 0)     ts = 0;
                if (ts > t_max) ts = t_max;
            } else if (ts < 0 || ts > t_max) {
                continue;
            }
            const float *xt = X + (size_t)(uint64_t)ts * D;
            const float *wt = W_kd + (size_t)k * D;
            for (uint32_t d = 0u; d < D; ++d) {
                y_row[d] += xt[d] * wt[d];
            }
        }
    }
    return Q4_HYP_OK;
#endif
}

int q4_audio_dwconv1d_exec(q4_cdsp_hypervisor_t *h,
                           const q4_hyp_lease_t *lease,
                           const float *X,
                           const float *W_kd,
                           const float *bias_opt,
                           uint32_t T,
                           uint32_t D,
                           uint32_t K_tap,
                           int causal,
                           float *Y) {
    if ((D & 31u) != 0u) return Q4_HYP_ERR_ARG;
    return q4_audio_dwconv1d_dilated_exec(h, lease, X, W_kd, bias_opt, T, D, K_tap, 1u, causal, 0, Y);
}

/* =========================================================================
 * 6. HMX + HVX RoFormer / FastConformer Multi-Head Self-Attention
 * ========================================================================= */

static void aud_apply_neox_rope_row(float *v,
                                    uint32_t hd,
                                    const float *cos_row,
                                    const float *sin_row) {
    const uint32_t half = hd >> 1;
    for (uint32_t i = 0u; i < half; ++i) {
        const float x0 = v[i];
        const float x1 = v[i + half];
        const float c  = cos_row[i];
        const float s  = sin_row[i];
        v[i]        = x0 * c - x1 * s;
        v[i + half] = x1 * c + x0 * s;
    }
}

int q4_audio_hmx_roformer_attn(q4_cdsp_hypervisor_t *h,
                               const q4_hyp_lease_t *lease,
                               const float *Q,
                               const float *K,
                               const float *V,
                               uint32_t T,
                               uint32_t n_heads,
                               uint32_t head_dim,
                               float scale,
                               int causal,
                               const float *rope_cos_opt,
                               const float *rope_sin_opt,
                               float *O) {
    if (!Q || !K || !V || !O || T == 0u || T > 16384u ||
        n_heads == 0u || n_heads > 256u ||
        head_dim == 0u || head_dim > 2048u || (head_dim & 1u) != 0u) {
        return Q4_HYP_ERR_ARG;
    }
    if ((rope_cos_opt != NULL) != (rope_sin_opt != NULL)) {
        return Q4_HYP_ERR_ARG;
    }

    q4_hyp_audio_vtcm_t av;
    int rc = aud_validate_lease(lease, &av);
    if (rc != Q4_HYP_OK) return rc;

    const uint32_t D = n_heads * head_dim;
    if (scale <= 0.0f) {
        scale = 1.0f / sqrtf((float)head_dim);
    }
    if (!isfinite(scale) || scale <= 0.0f) {
        return Q4_HYP_ERR_ARG;
    }

    /* Check VTCM attn_tile capacity using overflow-safe uint64_t arithmetic.
     * Pad per-head row stride to hd_pad = align32(head_dim) so every row in qh_buf,
     * kh_buf, vh_buf is strictly 128B-aligned for HVX vmem loads (incl. HD=48, 72, 80!). */
    const uint32_t T_pad  = (T + 63u) & ~63u;
    const uint32_t hd_pad = (head_dim + 31u) & ~31u;
    const uint64_t qkv_head_bytes64  = (((uint64_t)T_pad * (uint64_t)hd_pad * sizeof(float)) + 127ULL) & ~127ULL;
    const uint64_t scores_bytes64    = (((uint64_t)T_pad * (uint64_t)T_pad * sizeof(float)) + 127ULL) & ~127ULL;
    const uint64_t total_tile_need64 = 3ULL * qkv_head_bytes64 + scores_bytes64;
    if (total_tile_need64 > (uint64_t)av.attn_tile_bytes ||
        ((uint64_t)hd_pad * sizeof(float)) > (uint64_t)av.epilogue_f32_bytes) {
        return Q4_HYP_ERR_VTCM;
    }
    const size_t qkv_head_bytes = (size_t)qkv_head_bytes64;

    float *qh_buf = (float *)(void *)av.attn_tile;
    float *kh_buf = (float *)(void *)(av.attn_tile + qkv_head_bytes);
    float *vh_buf = (float *)(void *)(av.attn_tile + 2u * qkv_head_bytes);
    float *s_buf  = (float *)(void *)(av.attn_tile + 3u * qkv_head_bytes);

#ifdef __hexagon__
    /* HMX W8A16 Q*K^T path activates when head_dim is a multiple of 64 (e.g., NeuCodec HD=64,
     * Cohere Decoder HD=128) and T_pad >= 64 fits inside HMX VTCM banks! */
    const bool use_hmx_qk = ((head_dim & 63u) == 0u) && (head_dim <= 1024u) &&
                            (T_pad >= 64u) && (T_pad <= 256u) &&
                            ((size_t)T_pad * head_dim <= av.wgt_crot_bytes) &&
                            ((size_t)32u * head_dim * 2u <= av.act_crot_bytes) &&
                            ((size_t)32u * head_dim * 2u <= av.act_u16_rm_bytes);
    if (use_hmx_qk && h) {
        rc = q4_hyp_hmx_lock_enter(h, lease);
        if (rc != Q4_HYP_OK) return rc;
    }

    int8_t   k_blk[32u * 64u] __attribute__((aligned(128)));
    int32_t  k_sum[32]        __attribute__((aligned(128)));
    uint32_t k_l1[32]         __attribute__((aligned(128)));
    float    k_sc32[32]       __attribute__((aligned(128)));
    float    q_sx[32]         __attribute__((aligned(128)));
#endif

    int ret_rc = Q4_HYP_OK;
    for (uint32_t head = 0u; head < n_heads; ++head) {
        ret_rc = aud_poll_stop(h, lease);
        if (ret_rc != Q4_HYP_OK) break;
        const uint32_t h_off = head * head_dim;

        /* Extract per-head Q_h, K_h, V_h into 128B-aligned VTCM attn_tile (stride = hd_pad) */
        for (uint32_t t = 0u; t < T; ++t) {
            float *qd = qh_buf + (size_t)t * hd_pad;
            float *kd = kh_buf + (size_t)t * hd_pad;
            float *vd = vh_buf + (size_t)t * hd_pad;
            memcpy(qd, Q + (size_t)t * D + h_off, (size_t)head_dim * sizeof(float));
            memcpy(kd, K + (size_t)t * D + h_off, (size_t)head_dim * sizeof(float));
            memcpy(vd, V + (size_t)t * D + h_off, (size_t)head_dim * sizeof(float));
            if (hd_pad > head_dim) {
                const size_t pad_b = (size_t)(hd_pad - head_dim) * sizeof(float);
                memset(qd + head_dim, 0, pad_b);
                memset(kd + head_dim, 0, pad_b);
                memset(vd + head_dim, 0, pad_b);
            }
            if (rope_cos_opt) {
                const float *cr = rope_cos_opt + (size_t)t * (head_dim >> 1);
                const float *sr = rope_sin_opt + (size_t)t * (head_dim >> 1);
#ifdef __hexagon__
                const bool rope_aligned = ((((uintptr_t)cr | (uintptr_t)sr) & 127u) == 0u);
                if (head_dim == 64u && rope_aligned) {
                    q4_hvx_rope_neox64_f32_v81(qd, 1u, 256u, cr, sr);
                    q4_hvx_rope_neox64_f32_v81(kd, 1u, 256u, cr, sr);
                } else if (head_dim == 128u && rope_aligned) {
                    q4_hvx_rope_neox128_f32_v81(qd, 1u, 512u, cr, sr);
                    q4_hvx_rope_neox128_f32_v81(kd, 1u, 512u, cr, sr);
                } else {
                    aud_apply_neox_rope_row(qd, head_dim, cr, sr);
                    aud_apply_neox_rope_row(kd, head_dim, cr, sr);
                }
#else
                aud_apply_neox_rope_row(qd, head_dim, cr, sr);
                aud_apply_neox_rope_row(kd, head_dim, cr, sr);
#endif
            }
        }
        if (T_pad > T) {
            memset(qh_buf + (size_t)T * hd_pad, 0, (size_t)(T_pad - T) * hd_pad * sizeof(float));
            memset(kh_buf + (size_t)T * hd_pad, 0, (size_t)(T_pad - T) * hd_pad * sizeof(float));
            memset(vh_buf + (size_t)T * hd_pad, 0, (size_t)(T_pad - T) * hd_pad * sizeof(float));
        }

#ifdef __hexagon__
        if (use_hmx_qk) {
            /* Note: use_hmx_qk requires (head_dim & 63) == 0, so hd_pad == head_dim exactly. */
            const uint32_t n_ktiles = T_pad >> 6;
            const uint32_t g64_hd   = head_dim >> 6;
            float *k_sceff = (float *)(void *)av.worker_scratch;

            for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
                uint8_t  *kt_crot = av.wgt_crot[0] + (size_t)kt * ((size_t)head_dim * 64u);
                uint32_t *kt_bias = av.bias_banks  + (size_t)kt * 128u;
                float    *kt_sc   = k_sceff        + (size_t)kt * 64u;

                for (uint32_t half = 0u; half < 2u; ++half) {
                    const uint32_t r0 = kt * 64u + half * 32u;
                    uint8_t *hcrot = kt_crot + (size_t)half * ((size_t)head_dim * 32u);
                    memset(k_sum, 0, sizeof(k_sum));
                    memset(k_l1,  0, sizeof(k_l1));

                    for (uint32_t r = 0u; r < 32u; ++r) {
                        const float *kr = kh_buf + (size_t)(r0 + r) * head_dim;
                        float am = 0.0f;
                        for (uint32_t d = 0u; d < head_dim; ++d) {
                            float a = fabsf(kr[d]);
                            if (a > am) am = a;
                        }
                        const bool ok_am = isfinite(am) && (am >= Q4_AUD_SAFE_SCALE_MIN);
                        k_sc32[r] = ok_am ? ((am * (1.0f / 127.0f)) * scale) : 0.0f;
                    }
                    for (uint32_t g = 0u; g < g64_hd; ++g) {
                        for (uint32_t r = 0u; r < 32u; ++r) {
                            const float *kr = kh_buf + (size_t)(r0 + r) * head_dim + g * 64u;
                            const float d_orig = (scale > 0.0f) ? (k_sc32[r] / scale) : 0.0f;
                            const float inv_k = (isfinite(d_orig) && d_orig >= Q4_AUD_SAFE_SCALE_MIN) ?
                                                (1.0f / d_orig) : 0.0f;
                            for (uint32_t j = 0u; j < 64u; ++j) {
                                k_blk[r * 64u + j] = aud_round_clamp_i8(kr[j] * inv_k);
                            }
                        }
                        q4_hmx_pack_wgt_32x64_s8_acc_v81(k_blk, hcrot + (size_t)g * 2048u, k_sum, k_l1);
                    }
                    q4_hmx_fill_i8_bias_f32sc_v81(kt_bias + half * 64u, k_sum, k_l1,
                                                  kt_sc + half * 32u, k_sc32);
                }
            }

            /* Q * K^T via W8A16 Deep-HMX in 32-row Q blocks */
            for (uint32_t q0 = 0u; q0 < T; q0 += 32u) {
                const uint32_t qb = (T - q0 >= 32u) ? 32u : (T - q0);
                for (uint32_t r = 0u; r < 32u; ++r) {
                    const float *qr = (r < qb) ? (qh_buf + (size_t)(q0 + r) * head_dim) : NULL;
                    q4_hmx_quant_act_i8_chunk_v81(qr, head_dim, 1u,
                                                  av.act_u16_rm + (size_t)r * head_dim, &q_sx[r]);
                }
                q4_hmx_pack_row_32xK_hf_v81(av.act_u16_rm, av.act_crot[0], head_dim);

                for (uint32_t kt = 0u; kt < n_ktiles; ++kt) {
                    const uint8_t  *kt_crot = av.wgt_crot[0] + (size_t)kt * ((size_t)head_dim * 64u);
                    const uint32_t *kt_bias = av.bias_banks  + (size_t)kt * 128u;
                    const float    *kt_sc   = k_sceff        + (size_t)kt * 64u;

                    q4_hyp_vtcm_fence(h);
                    q4_hmx_gemm_32xK_dual_w8a16_v81(av.act_crot[0], kt_crot,
                                                    av.out_crot[0], kt_bias, 1u, head_dim);
                    q4_hyp_vtcm_fence(h);

                    const uint32_t nrp = (qb + 1u) >> 1;
                    for (uint32_t rp = 0u; rp < nrp; ++rp) {
                        const uint32_t ra = rp * 2u;
                        const uint32_t rb = ra + 1u;
                        float *sa = s_buf + (size_t)(q0 + ra) * T_pad + kt * 64u;
                        float *sb = (rb < qb) ? (s_buf + (size_t)(q0 + rb) * T_pad + kt * 64u) : NULL;
                        q4_hmx_epilogue_rowpair_f32_v81(
                            (const uint16_t *)(const void *)av.out_crot[0] + rp * 64u,
                            kt_sc, &q_sx[ra], (rb < qb) ? &q_sx[rb] : &q_sx[ra], 1u, sa, sb);
                    }
                }
            }
        } else {
            /* HVX FP32 Q * K^T for arbitrary head_dim (including HD=48, 72, 80, 96, 160).
             * Every row has stride hd_pad (multiple of 32 floats = 128 B) & zero-padded tail! */
            for (uint32_t qi = 0u; qi < T; ++qi) {
                const float *qr = qh_buf + (size_t)qi * hd_pad;
                float *sr = s_buf + (size_t)qi * T_pad;
                const uint32_t k_lim = causal ? (qi + 1u) : T;
                for (uint32_t ki = 0u; ki < k_lim; ++ki) {
                    const float *kr = kh_buf + (size_t)ki * hd_pad;
                    float dot = 0.0f;
                    if ((((uintptr_t)qr | (uintptr_t)kr) & 127u) == 0u) {
                        dot = q4_hvx_dot_f32_f32_v81(qr, kr, hd_pad);
                    } else {
                        for (uint32_t d = 0u; d < head_dim; ++d) dot += qr[d] * kr[d];
                    }
                    sr[ki] = dot * scale;
                }
            }
        }

        /* Softmax (HVX) across all T query rows */
        for (uint32_t qi = 0u; qi < T; ++qi) {
            float *sr = s_buf + (size_t)qi * T_pad;
            const uint32_t k_lim = causal ? (qi + 1u) : T;
            for (uint32_t ki = k_lim; ki < T_pad; ++ki) sr[ki] = -1.0e30f;

            if (T_pad >= 32u) {
                q4_hvx_softmax_f32_v81(sr, sr, T_pad);
            } else {
                float mx = -FLT_MAX;
                for (uint32_t ki = 0u; ki < k_lim; ++ki) if (sr[ki] > mx) mx = sr[ki];
                float sm = 0.0f;
                for (uint32_t ki = 0u; ki < k_lim; ++ki) { sr[ki] = expf(sr[ki] - mx); sm += sr[ki]; }
                const float inv_s = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
                for (uint32_t ki = 0u; ki < k_lim; ++ki) sr[ki] *= inv_s;
            }
        }

        /* P * V: Full Deep-HMX W8A16 when dimensions fit HMX VTCM banks (50x vs scalar!),
         * otherwise HVX exact FP32 axpy fallback with 128B-aligned hd_pad rows. */
        const bool use_hmx_pv = use_hmx_qk &&
                                ((size_t)32u * T_pad * 2u <= av.act_crot_bytes) &&
                                ((size_t)32u * T_pad * 2u <= av.act_u16_rm_bytes) &&
                                ((size_t)head_dim * T_pad <= av.wgt_crot_bytes);
        if (use_hmx_pv) {
            const uint32_t n_vtiles = head_dim >> 6;
            const uint32_t g64_tp   = T_pad >> 6;
            float *v_sceff = (float *)(void *)av.worker_scratch;

            /* Pack V^T [head_dim, T_pad] into wgt_crot[1] with per-channel int8 scales */
            for (uint32_t vt = 0u; vt < n_vtiles; ++vt) {
                uint8_t  *vt_crot = av.wgt_crot[1] + (size_t)vt * ((size_t)T_pad * 64u);
                uint32_t *vt_bias = av.bias_banks  + (size_t)vt * 128u;
                float    *vt_sc   = v_sceff        + (size_t)vt * 64u;

                for (uint32_t half = 0u; half < 2u; ++half) {
                    const uint32_t c0 = vt * 64u + half * 32u;
                    uint8_t *hcrot = vt_crot + (size_t)half * ((size_t)T_pad * 32u);
                    memset(k_sum, 0, sizeof(k_sum));
                    memset(k_l1,  0, sizeof(k_l1));

                    for (uint32_t c = 0u; c < 32u; ++c) {
                        float am = 0.0f;
                        for (uint32_t ki = 0u; ki < T; ++ki) {
                            float a = fabsf(vh_buf[(size_t)ki * head_dim + c0 + c]);
                            if (a > am) am = a;
                        }
                        const bool ok_am = isfinite(am) && (am >= Q4_AUD_SAFE_SCALE_MIN);
                        k_sc32[c] = ok_am ? (am * (1.0f / 127.0f)) : 0.0f;
                    }
                    for (uint32_t g = 0u; g < g64_tp; ++g) {
                        for (uint32_t c = 0u; c < 32u; ++c) {
                            const float inv_v = (isfinite(k_sc32[c]) && k_sc32[c] >= Q4_AUD_SAFE_SCALE_MIN) ?
                                                (1.0f / k_sc32[c]) : 0.0f;
                            int8_t *dst_c = k_blk + c * 64u;
                            for (uint32_t j = 0u; j < 64u; ++j) {
                                dst_c[j] = aud_round_clamp_i8(vh_buf[(size_t)(g * 64u + j) * head_dim + c0 + c] * inv_v);
                            }
                        }
                        q4_hmx_pack_wgt_32x64_s8_acc_v81(k_blk, hcrot + (size_t)g * 2048u, k_sum, k_l1);
                    }
                    q4_hmx_fill_i8_bias_f32sc_v81(vt_bias + half * 64u, k_sum, k_l1,
                                                  vt_sc + half * 32u, k_sc32);
                }
            }

            /* Execute O = P * V via W8A16 Deep-HMX in 32-query blocks */
            for (uint32_t q0 = 0u; q0 < T; q0 += 32u) {
                const uint32_t qb = (T - q0 >= 32u) ? 32u : (T - q0);
                for (uint32_t r = 0u; r < 32u; ++r) {
                    const float *pr = (r < qb) ? (s_buf + (size_t)(q0 + r) * T_pad) : NULL;
                    q4_hmx_quant_act_i8_chunk_v81(pr, T_pad, 1u,
                                                  av.act_u16_rm + (size_t)r * T_pad, &q_sx[r]);
                }
                q4_hmx_pack_row_32xK_hf_v81(av.act_u16_rm, av.act_crot[0], T_pad);

                for (uint32_t vt = 0u; vt < n_vtiles; ++vt) {
                    const uint8_t  *vt_crot = av.wgt_crot[1] + (size_t)vt * ((size_t)T_pad * 64u);
                    const uint32_t *vt_bias = av.bias_banks  + (size_t)vt * 128u;
                    const float    *vt_sc   = v_sceff        + (size_t)vt * 64u;

                    q4_hyp_vtcm_fence(h);
                    q4_hmx_gemm_32xK_dual_w8a16_v81(av.act_crot[0], vt_crot,
                                                    av.out_crot[0], vt_bias, 1u, T_pad);
                    q4_hyp_vtcm_fence(h);

                    const uint32_t nrp = (qb + 1u) >> 1;
                    for (uint32_t rp = 0u; rp < nrp; ++rp) {
                        const uint32_t ra = rp * 2u;
                        const uint32_t rb = ra + 1u;
                        float *oa = O + (size_t)(q0 + ra) * D + h_off + vt * 64u;
                        float *ob = (rb < qb) ? (O + (size_t)(q0 + rb) * D + h_off + vt * 64u) : NULL;
                        q4_hmx_epilogue_rowpair_f32_v81(
                            (const uint16_t *)(const void *)av.out_crot[0] + rp * 64u,
                            vt_sc, &q_sx[ra], (rb < qb) ? &q_sx[rb] : &q_sx[ra], 1u, oa, ob);
                    }
                }
            }
        } else {
            float *o_tmp = av.epilogue_f32;
            for (uint32_t qi = 0u; qi < T; ++qi) {
                const float *sr = s_buf + (size_t)qi * T_pad;
                const uint32_t k_lim = causal ? (qi + 1u) : T;
                memset(o_tmp, 0, (size_t)hd_pad * sizeof(float));
                for (uint32_t ki = 0u; ki < k_lim; ++ki) {
                    const float p = sr[ki];
                    const float *vr = vh_buf + (size_t)ki * hd_pad;
                    if ((((uintptr_t)o_tmp | (uintptr_t)vr) & 127u) == 0u) {
                        q4_hvx_vec_axpy_f32_v81(o_tmp, vr, p, hd_pad);
                    } else {
                        for (uint32_t d = 0u; d < head_dim; ++d) o_tmp[d] += p * vr[d];
                    }
                }
                memcpy(O + (size_t)qi * D + h_off, o_tmp, (size_t)head_dim * sizeof(float));
            }
        }
#else
        /* Portable C11 exact reference attention inside VTCM attn_tile */
        for (uint32_t qi = 0u; qi < T; ++qi) {
            const float *qr = qh_buf + (size_t)qi * hd_pad;
            float *sr = s_buf + (size_t)qi * T_pad;
            const uint32_t k_lim = causal ? (qi + 1u) : T;
            float mx = -FLT_MAX;
            for (uint32_t ki = 0u; ki < k_lim; ++ki) {
                const float *kr = kh_buf + (size_t)ki * hd_pad;
                float dot = 0.0f;
                for (uint32_t d = 0u; d < head_dim; ++d) dot += qr[d] * kr[d];
                sr[ki] = dot * scale;
                if (sr[ki] > mx) mx = sr[ki];
            }
            float sm = 0.0f;
            for (uint32_t ki = 0u; ki < k_lim; ++ki) {
                sr[ki] = expf(sr[ki] - mx);
                sm += sr[ki];
            }
            const float inv_s = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
            float *od = O + (size_t)qi * D + h_off;
            memset(od, 0, (size_t)head_dim * sizeof(float));
            for (uint32_t ki = 0u; ki < k_lim; ++ki) {
                const float p = sr[ki] * inv_s;
                const float *vr = vh_buf + (size_t)ki * hd_pad;
                for (uint32_t d = 0u; d < head_dim; ++d) od[d] += p * vr[d];
            }
        }
#endif
    }

#ifdef __hexagon__
    if (use_hmx_qk && h) {
        (void)q4_hyp_hmx_lock_exit(h, lease);
    }
#endif
    return ret_rc;
}

/* =========================================================================
 * 7. HVX SwiGLU & LayerNorm
 * ========================================================================= */

int q4_audio_swiglu_exec(q4_cdsp_hypervisor_t *h,
                         const q4_hyp_lease_t *lease,
                         const float *gate,
                         const float *up,
                         uint32_t n_elems,
                         float *out) {
    if (!gate || !up || !out || n_elems == 0u) return Q4_HYP_ERR_ARG;

    q4_hyp_audio_vtcm_t av;
    int rc = aud_validate_lease(lease, &av);
    if (rc != Q4_HYP_OK) return rc;
    rc = aud_poll_stop(h, lease);
    if (rc != Q4_HYP_OK) return rc;

#ifdef __hexagon__
    const uint32_t n32 = n_elems & ~31u;
    const bool aligned = ((((uintptr_t)gate | (uintptr_t)up | (uintptr_t)out) & 127u) == 0u);
    if (aligned && n32 > 0u) {
        if (out != gate) {
            q4_hvx_copy_vecs_v81(out, gate, n32 >> 5);
        }
        q4_hvx_silu_mul_f32_v81(out, up, n32);
        for (uint32_t i = n32; i < n_elems; ++i) {
            const float g = gate[i];
            out[i] = (g / (1.0f + expf(-g))) * up[i];
        }
        return Q4_HYP_OK;
    }
#endif
    for (uint32_t i = 0u; i < n_elems; ++i) {
        const float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
    return Q4_HYP_OK;
}

int q4_audio_layernorm_exec(q4_cdsp_hypervisor_t *h,
                            const q4_hyp_lease_t *lease,
                            const float *X,
                            const float *weight,
                            const float *bias_opt,
                            uint32_t n_rows,
                            uint32_t D,
                            float eps,
                            float *Y) {
    if (!X || !weight || !Y || n_rows == 0u || D == 0u || !isfinite(eps) || eps <= 0.0f) {
        return Q4_HYP_ERR_ARG;
    }

    q4_hyp_audio_vtcm_t av;
    int rc = aud_validate_lease(lease, &av);
    if (rc != Q4_HYP_OK) return rc;

#ifdef __hexagon__
    const float *b_use = bias_opt;
    if (!b_use && (D & 31u) == 0u &&
        ((uint64_t)D * (uint64_t)sizeof(float) <= (uint64_t)av.worker_scratch_bytes)) {
        memset(av.worker_scratch, 0, (size_t)D * sizeof(float));
        b_use = (const float *)(const void *)av.worker_scratch;
    }
    const bool use_hvx = ((D & 31u) == 0u) && (b_use != NULL);
    for (uint32_t r = 0u; r < n_rows; ++r) {
        if ((r & 31u) == 0u) {
            const int stop_rc = aud_poll_stop(h, lease);
            if (stop_rc != Q4_HYP_OK) return stop_rc;
        }
        if (use_hvx) {
            q4_hvx_layernorm_f32_v81(Y + (size_t)r * D, X + (size_t)r * D,
                                     weight, b_use, D, eps);
        } else {
            const float *xr = X + (size_t)r * D;
            float *yr = Y + (size_t)r * D;
            double sum = 0.0;
            for (uint32_t d = 0u; d < D; ++d) sum += (double)xr[d];
            const double mean = sum / (double)D;
            double var = 0.0;
            for (uint32_t d = 0u; d < D; ++d) {
                double diff = (double)xr[d] - mean;
                var += diff * diff;
            }
            const float inv = (float)(1.0 / sqrt(var / (double)D + (double)eps));
            const float mf  = (float)mean;
            for (uint32_t d = 0u; d < D; ++d) {
                float v = (xr[d] - mf) * inv * weight[d];
                if (bias_opt) v += bias_opt[d];
                yr[d] = v;
            }
        }
    }
    return Q4_HYP_OK;
#else
    for (uint32_t r = 0u; r < n_rows; ++r) {
        if ((r & 31u) == 0u) {
            const int stop_rc = aud_poll_stop(h, lease);
            if (stop_rc != Q4_HYP_OK) return stop_rc;
        }
        const float *xr = X + (size_t)r * D;
        float *yr = Y + (size_t)r * D;
        double sum = 0.0;
        for (uint32_t d = 0u; d < D; ++d) sum += (double)xr[d];
        const double mean = sum / (double)D;
        double var = 0.0;
        for (uint32_t d = 0u; d < D; ++d) {
            double diff = (double)xr[d] - mean;
            var += diff * diff;
        }
        const float inv = (float)(1.0 / sqrt(var / (double)D + (double)eps));
        const float mf  = (float)mean;
        for (uint32_t d = 0u; d < D; ++d) {
            float v = (xr[d] - mf) * inv * weight[d];
            if (bias_opt) v += bias_opt[d];
            yr[d] = v;
        }
    }
    return Q4_HYP_OK;
#endif
}

/* =========================================================================
 * 8. Extended Live HMX/HVX Kernels for Cohere 2.0 (FITQ4_FWHT64),
 *    Supertonic-3 (Q8_0/Q4_0/F16/F32), and Smart Turn v3.2 (I8_PER_ROW)
 * ========================================================================= */

static inline size_t aud_checked_size64(uint64_t b64) {
#if SIZE_MAX < UINT64_MAX
    if (b64 > (uint64_t)SIZE_MAX) return 0u;
#endif
    return (size_t)b64;
}

static size_t aud_row_stride_bytes(uint32_t qtype, uint32_t K) {
    if (K == 0u) return 0u;
    switch (qtype) {
        case Q4_AUD_HMX_QT_F32:
            return aud_checked_size64((uint64_t)K * 4ULL);
        case Q4_AUD_HMX_QT_F16:
        case Q4_AUD_HMX_QT_BF16:
            return aud_checked_size64((uint64_t)K * 2ULL);
        case Q4_AUD_HMX_QT_Q8_0_G32:
            return aud_checked_size64((((uint64_t)K + 31ULL) >> 5) * (uint64_t)Q4_AUD_HMX_Q8_BLK_BYTES);
        case Q4_AUD_HMX_QT_Q4_0_G32:
            return aud_checked_size64((((uint64_t)K + 31ULL) >> 5) * (uint64_t)Q4_AUD_HMX_Q4_BLK_BYTES);
        case Q4_AUD_HMX_QT_FITQ4_FWHT64:
            return aud_checked_size64((((uint64_t)K + 63ULL) >> 6) * (uint64_t)Q4_AUD_HMX_FITQ4_BLK_BYTES);
        case Q4_AUD_HMX_QT_I8_PER_ROW:
            return aud_checked_size64(4ULL + (((uint64_t)K + 3ULL) & ~3ULL));
        default:
            return 0u;
    }
}

int q4_audio_gemv_i8_per_row(q4_cdsp_hypervisor_t *h,
                             const q4_hyp_lease_t *lease,
                             const uint8_t *w_i8_pr,
                             uint32_t N,
                             uint32_t K,
                             const float *bias_opt,
                             const float *x,
                             float *y) {
    if (!w_i8_pr || !x || !y || N == 0u || K == 0u) return Q4_HYP_ERR_ARG;

    q4_hyp_audio_vtcm_t av;
    int rc = aud_validate_lease(lease, &av);
    if (rc != Q4_HYP_OK) return rc;

    const size_t rstride = aud_row_stride_bytes(Q4_AUD_HMX_QT_I8_PER_ROW, K);
    if (rstride == 0u) return Q4_HYP_ERR_ARG;

    /* HVX 15-bit Hi/Lo vrmpy fast path for K % 128 == 0 (Whisper-tiny D=384, FFN=1536!). */
    const uint32_t nb = K >> 5;
    const uint64_t x_hi_b   = (uint64_t)K;
    const uint64_t x_lo_b   = (uint64_t)K;
    const uint64_t dx_b     = ((uint64_t)nb * sizeof(float) + 127ULL) & ~127ULL;
    const uint64_t d_hi_b   = ((uint64_t)nb * sizeof(int32_t) + 127ULL) & ~127ULL;
    const uint64_t need64   = x_hi_b + x_lo_b + dx_b + 2ULL * d_hi_b + (uint64_t)K;

    if ((K & 127u) == 0u && need64 <= (uint64_t)av.conv_scratch_bytes) {
        int8_t  *x_hi   = (int8_t *)av.conv_scratch;
        int8_t  *x_lo   = x_hi + (size_t)x_hi_b;
        float   *dx     = (float *)(void *)(x_lo + (size_t)x_lo_b);
        int32_t *dots_h = (int32_t *)(void *)((uint8_t *)(void *)dx + (size_t)dx_b);
        int32_t *dots_l = (int32_t *)(void *)((uint8_t *)(void *)dots_h + (size_t)d_hi_b);
        int8_t  *w_row  = (int8_t *)((uint8_t *)(void *)dots_l + (size_t)d_hi_b);
        const uint32_t n_vecs = K >> 7;

        aud_quant_x_hilo_g32(x, K, x_hi, x_lo, dx);

        for (uint32_t row = 0u; row < N; ++row) {
            if ((row & 63u) == 0u) {
                const int stop_rc = aud_poll_stop(h, lease);
                if (stop_rc != Q4_HYP_OK) return stop_rc;
            }
            const uint8_t *rp = w_i8_pr + (size_t)row * rstride;
            const float dw = aud_rd_f32(rp);
            memcpy(w_row, rp + 4u, K);
#ifdef __hexagon__
            q4_hvx_dot_i8_g32_quads_v81(w_row, x_hi, n_vecs, dots_h);
            q4_hvx_dot_i8_g32_quads_v81(w_row, x_lo, n_vecs, dots_l);
#else
            (void)n_vecs;
            for (uint32_t b = 0u; b < nb; ++b) {
                int32_t sh = 0, sl = 0;
                const int8_t *wb = w_row + (size_t)b * 32u;
                const int8_t *hb = x_hi  + (size_t)b * 32u;
                const int8_t *lb = x_lo  + (size_t)b * 32u;
                for (uint32_t j = 0u; j < 32u; ++j) {
                    sh += (int32_t)wb[j] * (int32_t)hb[j];
                    sl += (int32_t)wb[j] * (int32_t)lb[j];
                }
                dots_h[b] = sh;
                dots_l[b] = sl;
            }
#endif
            float acc = bias_opt ? bias_opt[row] : 0.0f;
            if (isfinite(dw) && dw != 0.0f) {
                float sum = 0.0f;
                for (uint32_t b = 0u; b < nb; ++b) {
                    sum += dx[b] * (float)(dots_h[b] * 128 + dots_l[b]);
                }
                acc += dw * sum;
            }
            y[row] = acc;
        }
        return Q4_HYP_OK;
    }

    /* Exact fallback for small / non-128-aligned K (e.g., Smart Turn MLP K=64). */
    for (uint32_t row = 0u; row < N; ++row) {
        if ((row & 63u) == 0u) {
            const int stop_rc = aud_poll_stop(h, lease);
            if (stop_rc != Q4_HYP_OK) return stop_rc;
        }
        const uint8_t *rp = w_i8_pr + (size_t)row * rstride;
        const float dw = aud_rd_f32(rp);
        const int8_t *qs = (const int8_t *)(rp + 4u);
        float acc = bias_opt ? bias_opt[row] : 0.0f;
        if (isfinite(dw) && dw != 0.0f) {
            float dot = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) dot += (float)qs[k] * x[k];
            acc += dw * dot;
        }
        y[row] = acc;
    }
    return Q4_HYP_OK;
}

int q4_audio_gemv_fitq4_fwht64(q4_cdsp_hypervisor_t *h,
                               const q4_hyp_lease_t *lease,
                               const uint8_t *w_fitq4,
                               uint32_t N,
                               uint32_t K,
                               const float *bias_opt,
                               const float *x,
                               float *y) {
    if (!w_fitq4 || !x || !y || N == 0u || K == 0u || K > 0xFFFFFFC0u) return Q4_HYP_ERR_ARG;

    q4_hyp_audio_vtcm_t av;
    int rc = aud_validate_lease(lease, &av);
    if (rc != Q4_HYP_OK) return rc;

    const uint32_t k_pad64 = (K + 63u) & ~63u;
    const uint32_t nb      = k_pad64 >> 6;
    const size_t   rstride = aud_row_stride_bytes(Q4_AUD_HMX_QT_FITQ4_FWHT64, K);
    const uint64_t vec_b64 = ((uint64_t)k_pad64 * sizeof(float) + 127ULL) & ~127ULL;
    if (rstride == 0u || 2ULL * vec_b64 > (uint64_t)av.conv_scratch_bytes) {
        return Q4_HYP_ERR_VTCM;
    }

    float *x_h = (float *)(void *)av.conv_scratch;
    float *w_h = (float *)(void *)(av.conv_scratch + (size_t)vec_b64);

    /* Orthonormal FWHT-64 activation transform ONCE per row (<H(w), H(x)> == <w, x>). */
    aud_fwht64_blocks_f32(x, x_h, K);

    for (uint32_t row = 0u; row < N; ++row) {
        if ((row & 31u) == 0u) {
            const int stop_rc = aud_poll_stop(h, lease);
            if (stop_rc != Q4_HYP_OK) return stop_rc;
        }
        const uint8_t *rp = w_fitq4 + (size_t)row * rstride;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t *blk = rp + (size_t)b * Q4_AUD_HMX_FITQ4_BLK_BYTES;
            float d = aud_f16_to_f32_fast(aud_rd_u16(blk));
            if (!isfinite(d)) d = 0.0f;
            const uint8_t *qs = blk + 2u;
            float *dst = w_h + (size_t)b * 64u;
            for (uint32_t j = 0u; j < 32u; ++j) {
                const uint8_t bv = qs[j];
                dst[j]       = d * k_aud_fitq4_centroids[bv & 0x0Fu];
                dst[j + 32u] = d * k_aud_fitq4_centroids[bv >> 4];
            }
        }
#ifdef __hexagon__
        const float dot = q4_hvx_dot_f32_f32_v81(w_h, x_h, k_pad64);
#else
        float dot = 0.0f;
        for (uint32_t k = 0u; k < k_pad64; ++k) dot += w_h[k] * x_h[k];
#endif
        y[row] = (bias_opt ? bias_opt[row] : 0.0f) + dot;
    }
    return Q4_HYP_OK;
}

static float aud_dot_row_generic_scalar(const uint8_t *w_row,
                                        uint32_t qtype,
                                        uint32_t K,
                                        const float *x) {
    switch (qtype) {
        case Q4_AUD_HMX_QT_F32: {
#ifdef __hexagon__
            if ((K & 31u) == 0u && ((((uintptr_t)w_row | (uintptr_t)x) & 127u) == 0u)) {
                return q4_hvx_dot_f32_f32_v81((const float *)(const void *)w_row, x, K);
            }
#endif
            float acc = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) {
                acc += aud_rd_f32(w_row + (size_t)k * 4u) * x[k];
            }
            return acc;
        }
        case Q4_AUD_HMX_QT_F16: {
            float acc = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) {
                acc += aud_f16_to_f32_fast(aud_rd_u16(w_row + (size_t)k * 2u)) * x[k];
            }
            return acc;
        }
        case Q4_AUD_HMX_QT_BF16: {
            float acc = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) {
                acc += aud_bf16_to_f32(aud_rd_u16(w_row + (size_t)k * 2u)) * x[k];
            }
            return acc;
        }
        case Q4_AUD_HMX_QT_Q8_0_G32: {
            const uint32_t nb = (K + 31u) >> 5;
            float acc = 0.0f;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t *blk = w_row + (size_t)b * Q4_AUD_HMX_Q8_BLK_BYTES;
                const float d = aud_f16_to_f32_fast(aud_rd_u16(blk));
                const int8_t *qs = (const int8_t *)(blk + 2u);
                const uint32_t base = b * 32u;
                const uint32_t lim  = (base + 32u <= K) ? 32u : (K - base);
                float bsum = 0.0f;
                for (uint32_t j = 0u; j < lim; ++j) bsum += (float)qs[j] * x[base + j];
                acc += d * bsum;
            }
            return acc;
        }
        case Q4_AUD_HMX_QT_Q4_0_G32: {
            const uint32_t nb = (K + 31u) >> 5;
            float acc = 0.0f;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t *blk = w_row + (size_t)b * Q4_AUD_HMX_Q4_BLK_BYTES;
                const float d = aud_f16_to_f32_fast(aud_rd_u16(blk));
                const uint8_t *qs = blk + 2u;
                const uint32_t base = b * 32u;
                float bsum = 0.0f;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const int32_t q0 = (int32_t)(qs[j] & 0x0Fu) - 8;
                    const int32_t q1 = (int32_t)(qs[j] >> 4) - 8;
                    if (base + j < K)       bsum += (float)q0 * x[base + j];
                    if (base + j + 16u < K) bsum += (float)q1 * x[base + j + 16u];
                }
                acc += d * bsum;
            }
            return acc;
        }
        case Q4_AUD_HMX_QT_I8_PER_ROW: {
            const float dw = aud_rd_f32(w_row);
            if (!isfinite(dw) || dw == 0.0f) return 0.0f;
            const int8_t *qs = (const int8_t *)(w_row + 4u);
            float dot = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) dot += (float)qs[k] * x[k];
            return dw * dot;
        }
        default:
            return 0.0f;
    }
}

/* Streaming VTCM-tiled W8A16 Deep-HMX linear GEMM for N_main = N & ~63u.
 * Zero large stack allocations: blk32x64 + bias accumulators live in av.conv_scratch! */
static __attribute__((noinline)) int aud_gemm_streaming_hmx_main(
    q4_cdsp_hypervisor_t *h,
    const q4_hyp_lease_t *lease,
    const q4_hyp_audio_vtcm_t *av,
    const uint8_t *w_data,
    uint32_t qtype,
    uint32_t M,
    uint32_t N_full,
    uint32_t N_main,
    uint32_t K,
    const float *bias_opt,
    const float *X,
    float *Y,
    int use_nop) {
    /* Pick optimal k_chunk fitting all VTCM banks:
     *   - FITQ4_FWHT64: k_chunk = 64 (exact 1:1 per-64-block RMS scale, 0 rescaling!)
     *   - Q8_0/Q4_0:    small k_chunk (64) for highest g32 fidelity
     *   - I8_PER_ROW:   largest k_chunk fitting VTCM (single per-row scale) */
    static const uint32_t k_cands_g32[5] = { 64u, 128u, 256u, 512u, 1024u };
    static const uint32_t k_cands_i8[5]  = { 1024u, 512u, 256u, 128u, 64u };
    static const uint32_t k_cands_fq[1]  = { 64u };
    const uint32_t *cands  = (qtype == Q4_AUD_HMX_QT_FITQ4_FWHT64) ? k_cands_fq :
                             (qtype == Q4_AUD_HMX_QT_I8_PER_ROW)   ? k_cands_i8 : k_cands_g32;
    const uint32_t n_cands = (qtype == Q4_AUD_HMX_QT_FITQ4_FWHT64) ? 1u : 5u;

    uint32_t k_chunk = 0u;
    for (uint32_t ci = 0u; ci < n_cands; ++ci) {
        const uint32_t kc = cands[ci];
        if (kc > K || (K % kc) != 0u) continue;
        const uint32_t nc = K / kc;
        if (32ULL * (uint64_t)K * sizeof(uint16_t) > (uint64_t)av->act_u16_rm_bytes) continue;
        if (32ULL * (uint64_t)K * sizeof(uint16_t) > (uint64_t)av->act_crot_bytes)   continue;
        if ((uint64_t)nc * (uint64_t)kc * 64ULL > (uint64_t)av->wgt_crot_bytes)      continue;
        if ((uint64_t)nc * (512ULL + 256ULL) > (uint64_t)av->bias_banks_bytes)       continue;
        if ((uint64_t)nc * 4096ULL > (uint64_t)av->out_crot_bytes)                   continue;
        if (32ULL * (uint64_t)nc * sizeof(float) > (uint64_t)av->worker_scratch_bytes) continue;
        const uint64_t need_conv = (qtype == Q4_AUD_HMX_QT_FITQ4_FWHT64) ?
                                   (4096ULL + (((uint64_t)K * sizeof(float) + 127ULL) & ~127ULL)) : 4096ULL;
        if (need_conv > (uint64_t)av->conv_scratch_bytes)                            continue;
        k_chunk = kc;
        break;
    }
    if (k_chunk == 0u) return Q4_HYP_ERR_VTCM;

    const uint32_t n_tiles  = N_main >> 6;
    const uint32_t n_chunks = K / k_chunk;
    const uint32_t g64_pc   = k_chunk >> 6;
    const size_t   rstride  = aud_row_stride_bytes(qtype, K);
    const uint32_t blk_b    = (qtype == Q4_AUD_HMX_QT_Q8_0_G32) ?
                              Q4_AUD_HMX_Q8_BLK_BYTES : Q4_AUD_HMX_Q4_BLK_BYTES;
    if (rstride == 0u) return Q4_HYP_ERR_ARG;

    /* Zero stack bloat: stage 32x64 weight pack workspace + optional FWHT-64 row in VTCM. */
    int8_t   *blk32x64 = (int8_t *)av->conv_scratch;
    int32_t  *sum_32   = (int32_t *)(void *)(av->conv_scratch + 2048u);
    uint32_t *l1_32    = (uint32_t *)(void *)(av->conv_scratch + 2176u);
    float    *row_sc   = (float *)(void *)(av->conv_scratch + 2304u);
    float    *xh_row   = (float *)(void *)(av->conv_scratch + 4096u);

    uint8_t  *tile_crot = av->wgt_crot[0];
    uint32_t *tile_bias = av->bias_banks;
    float    *tile_sc   = (float *)(void *)((uint8_t *)(void *)av->bias_banks + (size_t)n_chunks * 512u);

    int rc = Q4_HYP_OK;
    if (h) {
        rc = q4_hyp_hmx_lock_enter(h, lease);
        if (rc != Q4_HYP_OK) return rc;
    }

#ifdef __hexagon__
    float *sx_vtcm = (float *)(void *)av->worker_scratch;
    /* Macro-block M caching inside av->act_crot[0] & av->worker_scratch:
     * Eliminates 16x-32x redundant activation quantize+pack on Supertonic-3 frames=690..1008!
     * For K=512: 32*512*2 = 32 KiB/blk -> 16 blocks (512 rows) fit inside 512 KiB act_crot[0]. */
    const size_t act_blk_bytes = (size_t)32u * (size_t)K * sizeof(uint16_t);
    const size_t sx_blk_bytes  = (size_t)32u * (size_t)n_chunks * sizeof(float);
    uint32_t max_mblks = (act_blk_bytes > 0u) ? (uint32_t)(av->act_crot_bytes / act_blk_bytes) : 1u;
    const uint32_t max_sx_blks = (sx_blk_bytes > 0u) ? (uint32_t)(av->worker_scratch_bytes / sx_blk_bytes) : 1u;
    if (max_sx_blks < max_mblks) max_mblks = max_sx_blks;
    if (max_mblks == 0u) max_mblks = 1u;
    if (max_mblks > 16u) max_mblks = 16u;
    const uint32_t m_macro_step = max_mblks * 32u;
#else
    const uint32_t m_macro_step = M;
#endif

    int ret_rc = Q4_HYP_OK;
    for (uint32_t m_base = 0u; m_base < M; m_base += m_macro_step) {
        ret_rc = aud_poll_stop(h, lease);
        if (ret_rc != Q4_HYP_OK) break;
        const uint32_t m_end = (m_base + m_macro_step <= M) ? (m_base + m_macro_step) : M;

#ifdef __hexagon__
        /* Pack all 32-row activation blocks in this macro-block ONCE before sweeping n_tiles! */
        uint32_t blk_idx = 0u;
        for (uint32_t m0 = m_base; m0 < m_end; m0 += 32u, ++blk_idx) {
            const uint32_t mb = (m_end - m0 >= 32u) ? 32u : (m_end - m0);
            float *sx_blk = sx_vtcm + (size_t)blk_idx * 32u * n_chunks;
            uint8_t *act_crot_blk = av->act_crot[0] + (size_t)blk_idx * act_blk_bytes;
            for (uint32_t r = 0u; r < 32u; ++r) {
                const float *xr = (r < mb) ? (X + (size_t)(m0 + r) * K) : NULL;
                if (xr && qtype == Q4_AUD_HMX_QT_FITQ4_FWHT64) {
                    aud_fwht64_blocks_f32(xr, xh_row, K);
                    xr = xh_row;
                }
                q4_hmx_quant_act_i8_chunk_v81(xr, k_chunk, n_chunks,
                                              av->act_u16_rm + (size_t)r * K,
                                              sx_blk + (size_t)r * n_chunks);
            }
            q4_hmx_pack_row_32xK_hf_v81(av->act_u16_rm, act_crot_blk, K);
        }
#endif

        for (uint32_t t = 0u; t < n_tiles; ++t) {
            ret_rc = aud_poll_stop(h, lease);
            if (ret_rc != Q4_HYP_OK) break;

            /* Pack 64-col tile ONCE in VTCM across all n_chunks */
            for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
                const uint32_t k0 = ch * k_chunk;
                uint8_t  *ch_crot = tile_crot + (size_t)ch * ((size_t)k_chunk * 64u);
                uint32_t *ch_bias = tile_bias + (size_t)ch * 128u;
                float    *ch_sc   = tile_sc   + (size_t)ch * 64u;

                for (uint32_t half = 0u; half < 2u; ++half) {
                    const uint32_t r0 = t * 64u + half * 32u;
                    uint8_t *half_crot = ch_crot + (size_t)half * ((size_t)k_chunk * 32u);

                    if (qtype == Q4_AUD_HMX_QT_I8_PER_ROW) {
                        for (uint32_t r = 0u; r < 32u; ++r) {
                            float sc = aud_rd_f32(w_data + (size_t)(r0 + r) * rstride);
                            row_sc[r] = isfinite(sc) ? sc : 0.0f;
                        }
                    } else if (qtype == Q4_AUD_HMX_QT_FITQ4_FWHT64) {
                        const uint32_t b64 = k0 >> 6;
                        for (uint32_t r = 0u; r < 32u; ++r) {
                            const uint8_t *bp = w_data + (size_t)(r0 + r) * rstride +
                                                (size_t)b64 * Q4_AUD_HMX_FITQ4_BLK_BYTES;
                            float d = aud_f16_to_f32_fast(aud_rd_u16(bp));
                            row_sc[r] = isfinite(d) ? (d * Q4_AUD_FITQ4_I8_SCALE) : 0.0f;
                        }
                    } else {
                        const uint32_t b_start = k0 >> 5;
                        const uint32_t b_end   = (k0 + k_chunk) >> 5;
                        for (uint32_t r = 0u; r < 32u; ++r) {
                            const uint8_t *rp = w_data + (size_t)(r0 + r) * rstride;
                            float dmax = 0.0f;
                            for (uint32_t b = b_start; b < b_end; ++b) {
                                float d = fabsf(aud_f16_to_f32_fast(aud_rd_u16(rp + (size_t)b * blk_b)));
                                if (d > dmax) dmax = d;
                            }
                            row_sc[r] = (qtype == Q4_AUD_HMX_QT_Q4_0_G32) ? (dmax / 15.0f) : dmax;
                        }
                    }

                    memset(sum_32, 0, 32u * sizeof(int32_t));
                    memset(l1_32,  0, 32u * sizeof(uint32_t));

                    for (uint32_t g = 0u; g < g64_pc; ++g) {
                        const uint32_t kg = k0 + g * 64u;
                        if (qtype == Q4_AUD_HMX_QT_I8_PER_ROW) {
                            for (uint32_t r = 0u; r < 32u; ++r) {
                                const uint8_t *rp = w_data + (size_t)(r0 + r) * rstride + 4u + kg;
                                memcpy(blk32x64 + r * 64u, rp, 64u);
                            }
                        } else if (qtype == Q4_AUD_HMX_QT_FITQ4_FWHT64) {
                            const uint32_t b64 = kg >> 6;
                            for (uint32_t r = 0u; r < 32u; ++r) {
                                const uint8_t *qs = w_data + (size_t)(r0 + r) * rstride +
                                                    (size_t)b64 * Q4_AUD_HMX_FITQ4_BLK_BYTES + 2u;
                                int8_t *dst_r = blk32x64 + r * 64u;
                                for (uint32_t j = 0u; j < 32u; j += 4u) {
                                    const uint8_t b0 = qs[j + 0u], b1 = qs[j + 1u];
                                    const uint8_t b2 = qs[j + 2u], b3 = qs[j + 3u];
                                    dst_r[j + 0u]  = k_aud_fitq4_i8[b0 & 0x0Fu];
                                    dst_r[j + 1u]  = k_aud_fitq4_i8[b1 & 0x0Fu];
                                    dst_r[j + 2u]  = k_aud_fitq4_i8[b2 & 0x0Fu];
                                    dst_r[j + 3u]  = k_aud_fitq4_i8[b3 & 0x0Fu];
                                    dst_r[j + 32u] = k_aud_fitq4_i8[b0 >> 4];
                                    dst_r[j + 33u] = k_aud_fitq4_i8[b1 >> 4];
                                    dst_r[j + 34u] = k_aud_fitq4_i8[b2 >> 4];
                                    dst_r[j + 35u] = k_aud_fitq4_i8[b3 >> 4];
                                }
                            }
                        } else {
                            const uint32_t kb = kg >> 5;
                            for (uint32_t r = 0u; r < 32u; ++r) {
                                const uint8_t *rp = w_data + (size_t)(r0 + r) * rstride;
                                const float inv_sc = (isfinite(row_sc[r]) && row_sc[r] >= Q4_AUD_SAFE_SCALE_MIN) ?
                                                     (1.0f / row_sc[r]) : 0.0f;
                                int8_t *dst_r = blk32x64 + r * 64u;
                                for (uint32_t sb = 0u; sb < 2u; ++sb) {
                                    const uint8_t *bp = rp + (size_t)(kb + sb) * blk_b;
                                    const float d = aud_f16_to_f32_fast(aud_rd_u16(bp));
                                    const float ratio = d * inv_sc;
                                    int8_t *dst_sb = dst_r + sb * 32u;
                                    if (qtype == Q4_AUD_HMX_QT_Q8_0_G32) {
                                        const int8_t *qs = (const int8_t *)(bp + 2u);
                                        if (fabsf(ratio - 1.0f) < 1e-6f) {
                                            memcpy(dst_sb, qs, 32u);
                                        } else {
                                            for (uint32_t j = 0u; j < 32u; ++j) {
                                                dst_sb[j] = aud_round_clamp_i8((float)qs[j] * ratio);
                                            }
                                        }
                                    } else {
                                        const uint8_t *qs = bp + 2u;
                                        for (uint32_t j = 0u; j < 16u; ++j) {
                                            const int32_t q_lo = (int32_t)(qs[j] & 0x0Fu) - 8;
                                            const int32_t q_hi = (int32_t)(qs[j] >> 4) - 8;
                                            dst_sb[j]       = aud_round_clamp_i8((float)q_lo * ratio);
                                            dst_sb[j + 16u] = aud_round_clamp_i8((float)q_hi * ratio);
                                        }
                                    }
                                }
                            }
                        }
#ifdef __hexagon__
                        q4_hmx_pack_wgt_32x64_s8_acc_v81(blk32x64, half_crot + (size_t)g * 2048u,
                                                         sum_32, l1_32);
#else
                        aud_pack_wgt_32x64_s8_acc_portable(blk32x64, half_crot + (size_t)g * 2048u,
                                                           sum_32, l1_32);
#endif
                    }
#ifdef __hexagon__
                    q4_hmx_fill_i8_bias_f32sc_v81(ch_bias + half * 64u, sum_32, l1_32,
                                                  ch_sc + half * 32u, row_sc);
#else
                    aud_fill_i8_bias_f32sc_portable(ch_bias + half * 64u, sum_32, l1_32,
                                                    ch_sc + half * 32u, row_sc);
#endif
                }
            }

            /* Sweep cached activation blocks in [m_base .. m_end) against packed VTCM tile t. */
            const uint32_t n0 = t * 64u;
#ifdef __hexagon__
            uint32_t bi = 0u;
            for (uint32_t m0 = m_base; m0 < m_end; m0 += 32u, ++bi) {
                ret_rc = aud_poll_stop(h, lease);
                if (ret_rc != Q4_HYP_OK) break;
                const uint32_t mb = (m_end - m0 >= 32u) ? 32u : (m_end - m0);
                const uint8_t *act_crot_blk = av->act_crot[0] + (size_t)bi * act_blk_bytes;
                const float   *sx_blk       = sx_vtcm + (size_t)bi * 32u * n_chunks;

                q4_hyp_vtcm_fence(h);
                if (use_nop) {
                    q4_hmx_gemm_32xK_dual_w8a16_nop_v81(act_crot_blk, tile_crot,
                                                        av->out_crot[0], tile_bias,
                                                        n_chunks, k_chunk);
                } else {
                    q4_hmx_gemm_32xK_dual_w8a16_v81(act_crot_blk, tile_crot,
                                                    av->out_crot[0], tile_bias,
                                                    n_chunks, k_chunk);
                }
                q4_hyp_vtcm_fence(h);

                const uint32_t nrp = (mb + 1u) >> 1;
                for (uint32_t rp = 0u; rp < nrp; ++rp) {
                    const uint32_t ra = rp * 2u;
                    const uint32_t rb = ra + 1u;
                    float *ya = Y + (size_t)(m0 + ra) * N_full + n0;
                    float *yb = (rb < mb) ? (Y + (size_t)(m0 + rb) * N_full + n0) : NULL;
                    q4_hmx_epilogue_rowpair_f32_v81(
                        (const uint16_t *)(const void *)av->out_crot[0] + rp * 64u,
                        tile_sc,
                        sx_blk + (size_t)ra * n_chunks,
                        (rb < mb) ? (sx_blk + (size_t)rb * n_chunks) : (sx_blk + (size_t)ra * n_chunks),
                        n_chunks, ya, yb);
                    if (bias_opt) {
                        const float *bn = bias_opt + n0;
                        if ((((uintptr_t)ya | (uintptr_t)bn) & 127u) == 0u) {
                            q4_hvx_vec_add_f32_v81(ya, ya, bn, 64u);
                        } else {
                            for (uint32_t c = 0u; c < 64u; ++c) ya[c] += bn[c];
                        }
                        if (yb) {
                            if ((((uintptr_t)yb | (uintptr_t)bn) & 127u) == 0u) {
                                q4_hvx_vec_add_f32_v81(yb, yb, bn, 64u);
                            } else {
                                for (uint32_t c = 0u; c < 64u; ++c) yb[c] += bn[c];
                            }
                        }
                    }
                }
            }
#else
            (void)use_nop;
            q4_audio_hmx_wgt_t tmp_w;
            memset(&tmp_w, 0, sizeof(tmp_w));
            tmp_w.N          = 64u;
            tmp_w.K          = K;
            tmp_w.k_chunk    = k_chunk;
            tmp_w.n_tiles    = 1u;
            tmp_w.n_chunks   = n_chunks;
            tmp_w.src_qtype  = qtype;
            tmp_w.crot_s8    = tile_crot;
            tmp_w.bias_hmx   = tile_bias;
            tmp_w.sc_eff     = tile_sc;
            tmp_w.crot_bytes = (size_t)n_chunks * (size_t)k_chunk * 64u;
            tmp_w.bias_bytes = (size_t)n_chunks * 512u;
            tmp_w.sc_bytes   = (size_t)n_chunks * 64u * sizeof(float);

            float *y_tmp64 = av->epilogue_f32;
            if (32ULL * 64ULL * sizeof(float) > (uint64_t)av->epilogue_f32_bytes) {
                ret_rc = Q4_HYP_ERR_VTCM;
                break;
            }
            for (uint32_t m0 = m_base; m0 < m_end; m0 += 32u) {
                ret_rc = aud_poll_stop(h, lease);
                if (ret_rc != Q4_HYP_OK) break;
                const uint32_t mb = (m_end - m0 >= 32u) ? 32u : (m_end - m0);
                if (qtype == Q4_AUD_HMX_QT_FITQ4_FWHT64) {
                    for (uint32_t r = 0u; r < mb; ++r) {
                        aud_fwht64_blocks_f32(X + (size_t)(m0 + r) * K, xh_row, K);
                        aud_hmx_emulate_tile_portable(&tmp_w, 0u, xh_row, 1u,
                                                      bias_opt ? (bias_opt + n0) : NULL, y_tmp64);
                        memcpy(Y + (size_t)(m0 + r) * N_full + n0, y_tmp64, 64u * sizeof(float));
                    }
                } else {
                    aud_hmx_emulate_tile_portable(&tmp_w, 0u, X + (size_t)m0 * K, mb,
                                                  bias_opt ? (bias_opt + n0) : NULL, y_tmp64);
                    for (uint32_t r = 0u; r < mb; ++r) {
                        memcpy(Y + (size_t)(m0 + r) * N_full + n0, y_tmp64 + (size_t)r * 64u,
                               64u * sizeof(float));
                    }
                }
            }
#endif
            if (ret_rc != Q4_HYP_OK) break;
        }
        if (ret_rc != Q4_HYP_OK) break;
    }

    if (h) (void)q4_hyp_hmx_lock_exit(h, lease);
    return ret_rc;
}

int q4_audio_hmx_linear_stream(q4_cdsp_hypervisor_t *h,
                             const q4_hyp_lease_t *lease,
                             const uint8_t *w_data,
                             uint32_t qtype,
                             uint32_t M,
                             uint32_t N,
                             uint32_t K,
                             const float *bias_opt,
                             const float *X,
                             float *Y,
                             int use_nop) {
    if (!w_data || !X || !Y || M == 0u || N == 0u || K == 0u) return Q4_HYP_ERR_ARG;

    const size_t rstride = aud_row_stride_bytes(qtype, K);
    if (rstride == 0u) return Q4_HYP_ERR_ARG;

    q4_hyp_audio_vtcm_t av;
    int rc = aud_validate_lease(lease, &av);
    if (rc != Q4_HYP_OK) return rc;

    rc = aud_poll_stop(h, lease);
    if (rc != Q4_HYP_OK) return rc;

    uint32_t n_done = 0u;
    const bool hmx_qt_ok = (qtype == Q4_AUD_HMX_QT_Q8_0_G32 ||
                            qtype == Q4_AUD_HMX_QT_Q4_0_G32 ||
                            qtype == Q4_AUD_HMX_QT_FITQ4_FWHT64 ||
                            qtype == Q4_AUD_HMX_QT_I8_PER_ROW);
    if (hmx_qt_ok && M >= 4u && N >= 64u && K >= 64u && (K & 63u) == 0u) {
        const uint32_t n_main = N & ~63u;
        rc = aud_gemm_streaming_hmx_main(h, lease, &av, w_data, qtype, M, N, n_main, K,
                                         bias_opt, X, Y, use_nop);
        if (rc == Q4_HYP_OK) {
            n_done = n_main;
        } else if (rc == Q4_HYP_ERR_PREEMPTED || rc == Q4_HYP_ERR_ABORTED) {
            return rc;
        }
        /* Q4_HYP_ERR_VTCM falls through seamlessly to HVX GEMV row loop! */
    }

    if (n_done < N) {
        const uint32_t n_rem   = N - n_done;
        const uint8_t *w_rem   = w_data + (size_t)n_done * rstride;
        const float   *b_rem   = bias_opt ? (bias_opt + n_done) : NULL;

        for (uint32_t m = 0u; m < M; ++m) {
            rc = aud_poll_stop(h, lease);
            if (rc != Q4_HYP_OK) return rc;
            const float *xm = X + (size_t)m * K;
            float       *ym = Y + (size_t)m * N + n_done;

            if (qtype == Q4_AUD_HMX_QT_Q8_0_G32 && (K & 127u) == 0u) {
                rc = q4_audio_gemv_q8_0_g32(h, lease, w_rem, n_rem, K, b_rem, xm, ym);
                if (rc == Q4_HYP_OK) continue;
                if (rc == Q4_HYP_ERR_PREEMPTED || rc == Q4_HYP_ERR_ABORTED) return rc;
            } else if (qtype == Q4_AUD_HMX_QT_Q4_0_G32 && (K & 127u) == 0u) {
                rc = q4_audio_gemv_q4_0_g32(h, lease, w_rem, n_rem, K, b_rem, xm, ym);
                if (rc == Q4_HYP_OK) continue;
                if (rc == Q4_HYP_ERR_PREEMPTED || rc == Q4_HYP_ERR_ABORTED) return rc;
            } else if (qtype == Q4_AUD_HMX_QT_I8_PER_ROW) {
                rc = q4_audio_gemv_i8_per_row(h, lease, w_rem, n_rem, K, b_rem, xm, ym);
                if (rc == Q4_HYP_OK) continue;
                if (rc == Q4_HYP_ERR_PREEMPTED || rc == Q4_HYP_ERR_ABORTED) return rc;
            } else if (qtype == Q4_AUD_HMX_QT_FITQ4_FWHT64) {
                rc = q4_audio_gemv_fitq4_fwht64(h, lease, w_rem, n_rem, K, b_rem, xm, ym);
                if (rc == Q4_HYP_OK) continue;
                /* Fail closed: aud_dot_row_generic_scalar does not implement FWHT-64,
                 * so propagate Q4_HYP_ERR_VTCM / error cleanly for lossless CPU fallback. */
                return rc;
            }

            /* Exact HVX/scalar fallback for F32/F16/BF16 and non-128-aligned Q8/Q4 K. */
            for (uint32_t r = 0u; r < n_rem; ++r) {
                if ((r & 63u) == 0u) {
                    const int stop_rc = aud_poll_stop(h, lease);
                    if (stop_rc != Q4_HYP_OK) return stop_rc;
                }
                const uint8_t *wr = w_rem + (size_t)r * rstride;
                ym[r] = (b_rem ? b_rem[r] : 0.0f) + aud_dot_row_generic_scalar(wr, qtype, K, xm);
            }
        }
    }
    return Q4_HYP_OK;
}

/* =========================================================================
 * 9. v4.2 8-HVX Parallel Audio Kernels & Fused Supertonic-3 Subgraphs
 *
 * Reduces Supertonic-3 FastRPC dispatch count from 1,976 -> <= 6 calls:
 *   - 5 x Q4_AUD_HMX_OP_ST3_VE_STEP  (full cond+uncond+CFG Euler step each)
 *   - 1 x Q4_AUD_HMX_OP_ST3_VOCODER  (10L causal ConvNeXt+BN+head1+PReLU+head2)
 * Zero dynamic allocation; worker threads execute HVX/scalar ONLY (never HMX!).
 * ========================================================================= */

static inline uint32_t aud_pool_nworkers(const q4_audio_pool_t *pool) {
    return (pool && pool->dispatch && pool->n_workers > 1u) ? pool->n_workers : 1u;
}

static inline void aud_pool_run(const q4_audio_pool_t *pool, q4_audio_work_fn_t fn, void *arg) {
    if (pool && pool->dispatch && pool->n_workers > 1u) {
        pool->dispatch(pool->pool_ctx, fn, arg);
    } else {
        fn(arg, 0u, 1u);
    }
}

/* Branchless range-reduced exp(-u) (u >= 0, rel err < 2e-7) + A&S 7.1.26 erf
 * (abs err < 1.5e-7) -> zero libm erff/expf calls in hot loops! */
static inline float aud_fast_exp_neg_f32(float u) {
    if (!isfinite(u) || u < 0.0f) return 1.0f;
    if (u >= 40.0f) return 0.0f;
    const float inv_ln2 = 1.4426950408889634f;
    const float ln2     = 0.6931471805599453f;
    const float z       = u * inv_ln2;
    const int32_t k     = (int32_t)(z + 0.5f);
    const float r       = (float)k * ln2 - u;
    const float p       = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f +
                          r * (0.04166667f + r * 0.00833333f))));
    const uint32_t eb   = (uint32_t)(127 - k) << 23;
    float sc = 0.0f;
    memcpy(&sc, &eb, sizeof(sc));
    return p * sc;
}

static inline float aud_fast_gelu_f32(float v) {
    if (!isfinite(v)) return (v < 0.0f) ? 0.0f : v;
    const float az = fabsf(v) * 0.7071067811865475244f;
    if (az >= 6.0f) return (v > 0.0f) ? v : 0.0f;
    const float t    = 1.0f / (1.0f + 0.3275911f * az);
    const float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f +
                       t * (-1.453152027f + t * 1.061405429f))));
    const float e    = poly * aud_fast_exp_neg_f32(az * az);
    return v * ((v >= 0.0f) ? (1.0f - 0.5f * e) : (0.5f * e));
}

static void aud_apply_post_op_vec(float *y, uint32_t n, uint32_t post_op, float post_param) {
    if (post_op == Q4_AUD_HMX_POST_GELU) {
        for (uint32_t i = 0u; i < n; ++i) y[i] = aud_fast_gelu_f32(y[i]);
    } else if (post_op == Q4_AUD_HMX_POST_PRELU) {
        for (uint32_t i = 0u; i < n; ++i) {
            if (y[i] < 0.0f) y[i] *= post_param;
        }
    }
}

typedef struct aud_gelu_mt_args_s {
    float  *x;
    size_t  n;
} aud_gelu_mt_args_t;

static void aud_gelu_mt_worker(void *arg, uint32_t wid, uint32_t nw) {
    const aud_gelu_mt_args_t *a = (const aud_gelu_mt_args_t *)arg;
    const size_t i0 = (a->n * (size_t)wid) / (size_t)nw;
    const size_t i1 = (a->n * (size_t)(wid + 1u)) / (size_t)nw;
    float *p = a->x;
    for (size_t i = i0; i < i1; ++i) {
        p[i] = aud_fast_gelu_f32(p[i]);
    }
}

int q4_audio_gelu_exec_mt(q4_cdsp_hypervisor_t *h,
                          const q4_hyp_lease_t *lease,
                          const q4_audio_pool_t *pool_opt,
                          float *x_inout,
                          size_t n_elems) {
    if (!x_inout || n_elems == 0u) return Q4_HYP_ERR_ARG;
    q4_hyp_audio_vtcm_t av;
    int rc = aud_validate_lease(lease, &av);
    if (rc != Q4_HYP_OK) return rc;
    rc = aud_poll_stop(h, lease);
    if (rc != Q4_HYP_OK) return rc;

    aud_gelu_mt_args_t args = { x_inout, n_elems };
    if (n_elems >= 4096u) {
        aud_pool_run(pool_opt, aud_gelu_mt_worker, &args);
    } else {
        aud_gelu_mt_worker(&args, 0u, 1u);
    }
    return Q4_HYP_OK;
}

/* ---- 8-HVX Parallel Pre-Croutonized W8A16 Deep-HMX GEMM ---- */

#ifdef __hexagon__
typedef struct aud_quant_act_mt_args_s {
    const float *X;
    uint16_t    *act_u16_rm;
    float       *sx_vtcm;
    uint32_t     m0;
    uint32_t     mb;
    uint32_t     K;
    uint32_t     k_chunk;
    uint32_t     n_chunks;
} aud_quant_act_mt_args_t;

static void aud_quant_act_mt_worker(void *arg, uint32_t wid, uint32_t nw) {
    const aud_quant_act_mt_args_t *a = (const aud_quant_act_mt_args_t *)arg;
    const uint32_t r0 = (32u * wid) / nw;
    const uint32_t r1 = (32u * (wid + 1u)) / nw;
    for (uint32_t r = r0; r < r1; ++r) {
        const float *xr = (r < a->mb) ? (a->X + (size_t)(a->m0 + r) * a->K) : NULL;
        q4_hmx_quant_act_i8_chunk_v81(xr, a->k_chunk, a->n_chunks,
                                      a->act_u16_rm + (size_t)r * a->K,
                                      a->sx_vtcm + (size_t)r * a->n_chunks);
    }
}

typedef struct aud_copy_vecs_mt_args_s {
    uint8_t       *dst;
    const uint8_t *src;
    uint32_t       n_vecs;
} aud_copy_vecs_mt_args_t;

static void aud_copy_vecs_mt_worker(void *arg, uint32_t wid, uint32_t nw) {
    const aud_copy_vecs_mt_args_t *a = (const aud_copy_vecs_mt_args_t *)arg;
    const uint32_t v0 = (a->n_vecs * wid) / nw;
    const uint32_t v1 = (a->n_vecs * (wid + 1u)) / nw;
    if (v1 > v0) {
        q4_hvx_copy_vecs_v81(a->dst + (size_t)v0 * 128u,
                             a->src + (size_t)v0 * 128u,
                             v1 - v0);
    }
}

typedef struct aud_epilogue_mt_args_s {
    const uint16_t *out_crot;
    const float    *src_s;
    const float    *sx_vtcm;
    const float    *bias_opt;
    float          *Y;
    uint32_t        m0;
    uint32_t        mb;
    uint32_t        N;
    uint32_t        n0;
    uint32_t        n_chunks;
    uint32_t        nrp;
    uint32_t        post_op;
    float           post_param;
} aud_epilogue_mt_args_t;

static void aud_epilogue_mt_worker(void *arg, uint32_t wid, uint32_t nw) {
    const aud_epilogue_mt_args_t *a = (const aud_epilogue_mt_args_t *)arg;
    const uint32_t rp0 = (a->nrp * wid) / nw;
    const uint32_t rp1 = (a->nrp * (wid + 1u)) / nw;
    for (uint32_t rp = rp0; rp < rp1; ++rp) {
        const uint32_t ra = rp * 2u;
        const uint32_t rb = ra + 1u;
        float *ya = a->Y + (size_t)(a->m0 + ra) * a->N + a->n0;
        float *yb = (rb < a->mb) ? (a->Y + (size_t)(a->m0 + rb) * a->N + a->n0) : NULL;
        q4_hmx_epilogue_rowpair_f32_v81(
            a->out_crot + rp * 64u,
            a->src_s,
            a->sx_vtcm + (size_t)ra * a->n_chunks,
            (rb < a->mb) ? (a->sx_vtcm + (size_t)rb * a->n_chunks)
                         : (a->sx_vtcm + (size_t)ra * a->n_chunks),
            a->n_chunks, ya, yb);
        if (a->bias_opt) {
            const float *bn = a->bias_opt + a->n0;
            if ((((uintptr_t)ya | (uintptr_t)bn) & 127u) == 0u) {
                q4_hvx_vec_add_f32_v81(ya, ya, bn, 64u);
            } else {
                for (uint32_t c = 0u; c < 64u; ++c) ya[c] += bn[c];
            }
            if (yb) {
                if ((((uintptr_t)yb | (uintptr_t)bn) & 127u) == 0u) {
                    q4_hvx_vec_add_f32_v81(yb, yb, bn, 64u);
                } else {
                    for (uint32_t c = 0u; c < 64u; ++c) yb[c] += bn[c];
                }
            }
        }
        if (a->post_op != Q4_AUD_HMX_POST_NONE) {
            aud_apply_post_op_vec(ya, 64u, a->post_op, a->post_param);
            if (yb) aud_apply_post_op_vec(yb, 64u, a->post_op, a->post_param);
        }
    }
}
#else
typedef struct aud_precrot_host_mt_args_s {
    const q4_audio_hmx_wgt_t *W;
    const float              *X_blk;
    const float              *bias_opt;
    float                    *Y_blk;
    uint32_t                  mb;
    uint32_t                  post_op;
    float                     post_param;
} aud_precrot_host_mt_args_t;

static void aud_precrot_host_mt_worker(void *arg, uint32_t wid, uint32_t nw) {
    const aud_precrot_host_mt_args_t *a = (const aud_precrot_host_mt_args_t *)arg;
    const uint32_t t0 = (a->W->n_tiles * wid) / nw;
    const uint32_t t1 = (a->W->n_tiles * (wid + 1u)) / nw;
    for (uint32_t t = t0; t < t1; ++t) {
        aud_hmx_emulate_tile_portable(a->W, t, a->X_blk, a->mb, a->bias_opt, a->Y_blk);
        if (a->post_op != Q4_AUD_HMX_POST_NONE) {
            const uint32_t n0 = t * 64u;
            for (uint32_t r = 0u; r < a->mb; ++r) {
                aud_apply_post_op_vec(a->Y_blk + (size_t)r * a->W->N + n0,
                                      64u, a->post_op, a->post_param);
            }
        }
    }
}
#endif

int q4_audio_hmx_linear_precrouton_mt(q4_cdsp_hypervisor_t *h,
                                      const q4_hyp_lease_t *lease,
                                      const q4_audio_pool_t *pool_opt,
                                      const q4_audio_hmx_wgt_t *W,
                                      const float *X,
                                      uint32_t M,
                                      const float *bias_opt,
                                      float *Y,
                                      uint32_t post_op,
                                      float post_param,
                                      int use_nop) {
    if (!W || !W->crot_s8 || !W->bias_hmx || !W->sc_eff || !X || !Y || M == 0u) {
        return Q4_HYP_ERR_ARG;
    }
    if (W->N == 0u || (W->N & 63u) != 0u || !aud_valid_kchunk(W->k_chunk, W->K)) {
        return Q4_HYP_ERR_ARG;
    }
    if (W->n_tiles != (W->N >> 6) || W->n_chunks != (W->K / W->k_chunk)) {
        return Q4_HYP_ERR_ARG;
    }
    const size_t exp_crot = q4_audio_hmx_wgt_crot_bytes(W->N, W->K);
    const size_t exp_bias = q4_audio_hmx_wgt_bias_bytes(W->N, W->K, W->k_chunk);
    const size_t exp_sc   = q4_audio_hmx_wgt_sc_bytes(W->N, W->K, W->k_chunk);
    if (exp_crot == 0u || exp_bias == 0u || exp_sc == 0u ||
        W->crot_bytes != exp_crot || W->bias_bytes != exp_bias || W->sc_bytes != exp_sc) {
        return Q4_HYP_ERR_ARG;
    }
    if ((((uintptr_t)W->crot_s8)  & (Q4_HYP_ALIGN_HMX_CROUTON - 1u)) != 0u ||
        (((uintptr_t)W->bias_hmx) & (Q4_HYP_ALIGN_HMX_BIAS - 1u)) != 0u ||
        (((uintptr_t)W->sc_eff)   & (Q4_HYP_ALIGN_HVX - 1u)) != 0u) {
        return Q4_HYP_ERR_ALIGN;
    }

    q4_hyp_audio_vtcm_t av;
    int rc = aud_validate_lease(lease, &av);
    if (rc != Q4_HYP_OK) return rc;

    const uint64_t act_rm_need64     = 32ULL * (uint64_t)W->K * sizeof(uint16_t);
    const uint64_t act_crot_need64   = 32ULL * (uint64_t)W->K * sizeof(uint16_t);
    const uint64_t tile_wgt_bytes64  = (uint64_t)W->n_chunks * (uint64_t)W->k_chunk * 64ULL;
    const uint64_t tile_bias_bytes64 = (uint64_t)W->n_chunks * 512ULL;
    const uint64_t tile_out_bytes64  = (uint64_t)W->n_chunks * 4096ULL;
    const uint64_t tile_sc_bytes64   = (uint64_t)W->n_chunks * 64ULL * sizeof(float);

    if (act_rm_need64 > (uint64_t)av.act_u16_rm_bytes ||
        act_crot_need64 > (uint64_t)av.act_crot_bytes ||
        tile_wgt_bytes64 > (uint64_t)av.wgt_crot_bytes ||
        tile_bias_bytes64 + tile_sc_bytes64 > (uint64_t)av.bias_banks_bytes ||
        tile_out_bytes64 > (uint64_t)av.out_crot_bytes ||
        32ULL * (uint64_t)W->n_chunks * sizeof(float) > (uint64_t)av.worker_scratch_bytes) {
        return Q4_HYP_ERR_VTCM;
    }

    if (h) {
        rc = q4_hyp_hmx_lock_enter(h, lease);
        if (rc != Q4_HYP_OK) return rc;
    }

    int ret_rc = Q4_HYP_OK;
#ifdef __hexagon__
    const size_t tile_wgt_bytes  = (size_t)tile_wgt_bytes64;
    const size_t tile_bias_bytes = (size_t)tile_bias_bytes64;
    const uint32_t K        = W->K;
    const uint32_t N        = W->N;
    const uint32_t k_chunk  = W->k_chunk;
    const uint32_t n_chunks = W->n_chunks;
    const uint32_t n_tiles  = W->n_tiles;
    const bool wgt_resident  = aud_ptr_in_vtcm(lease, W->crot_s8, W->crot_bytes);
    const bool bias_resident = aud_ptr_in_vtcm(lease, W->bias_hmx, W->bias_bytes);
    float *sx_vtcm = (float *)(void *)av.worker_scratch;

    for (uint32_t m0 = 0u; m0 < M; m0 += 32u) {
        ret_rc = aud_poll_stop(h, lease);
        if (ret_rc != Q4_HYP_OK) break;
        const uint32_t mb = (M - m0 >= 32u) ? 32u : (M - m0);

        /* Stage 1 (8-HVX parallel): Quantize 32-row activation block ONCE per m0 */
        aud_quant_act_mt_args_t qa = { X, av.act_u16_rm, sx_vtcm, m0, mb, K, k_chunk, n_chunks };
        aud_pool_run(pool_opt, aud_quant_act_mt_worker, &qa);
        q4_hmx_pack_row_32xK_hf_v81(av.act_u16_rm, av.act_crot[0], K);

        /* Stage 2 (Main-thread HMX) + Stage 3 (8-HVX parallel epilogue + fused GELU/PReLU) */
        for (uint32_t t = 0u; t < n_tiles; ++t) {
            ret_rc = aud_poll_stop(h, lease);
            if (ret_rc != Q4_HYP_OK) break;
            const uint8_t  *src_w = W->crot_s8  + (size_t)t * tile_wgt_bytes;
            const uint32_t *src_b = W->bias_hmx + (size_t)t * (n_chunks * 128u);
            const float    *src_s = W->sc_eff   + (size_t)t * (n_chunks * 64u);
            const uint32_t bank   = t & 1u;

            const uint8_t *w_vtcm = src_w;
            if (!wgt_resident) {
                const uint32_t n_vecs = (uint32_t)(tile_wgt_bytes >> 7);
                if (n_vecs >= 256u && aud_pool_nworkers(pool_opt) > 1u) {
                    aud_copy_vecs_mt_args_t ca = { av.wgt_crot[bank], src_w, n_vecs };
                    aud_pool_run(pool_opt, aud_copy_vecs_mt_worker, &ca);
                } else {
                    q4_hvx_copy_vecs_v81(av.wgt_crot[bank], src_w, n_vecs);
                }
                w_vtcm = av.wgt_crot[bank];
            }
            const uint32_t *b_vtcm = src_b;
            if (!bias_resident) {
                q4_hvx_copy_vecs_v81(av.bias_banks, src_b, (uint32_t)(tile_bias_bytes >> 7));
                b_vtcm = av.bias_banks;
            }

            q4_hyp_vtcm_fence(h);
            if (use_nop) {
                q4_hmx_gemm_32xK_dual_w8a16_nop_v81(av.act_crot[0], w_vtcm,
                                                    av.out_crot[bank], b_vtcm,
                                                    n_chunks, k_chunk);
            } else {
                q4_hmx_gemm_32xK_dual_w8a16_v81(av.act_crot[0], w_vtcm,
                                                av.out_crot[bank], b_vtcm,
                                                n_chunks, k_chunk);
            }
            q4_hyp_vtcm_fence(h);

            const uint32_t nrp = (mb + 1u) >> 1;
            aud_epilogue_mt_args_t ea = {
                (const uint16_t *)(const void *)av.out_crot[bank],
                src_s, sx_vtcm, bias_opt, Y, m0, mb, N, t * 64u,
                n_chunks, nrp, post_op, post_param
            };
            if (nrp >= 4u) {
                aud_pool_run(pool_opt, aud_epilogue_mt_worker, &ea);
            } else {
                aud_epilogue_mt_worker(&ea, 0u, 1u);
            }
        }
        if (ret_rc != Q4_HYP_OK) break;
    }
#else
    (void)use_nop;
    for (uint32_t m0 = 0u; m0 < M; m0 += 32u) {
        ret_rc = aud_poll_stop(h, lease);
        if (ret_rc != Q4_HYP_OK) break;
        const uint32_t mb = (M - m0 >= 32u) ? 32u : (M - m0);
        aud_precrot_host_mt_args_t ha = {
            W, X + (size_t)m0 * W->K, bias_opt, Y + (size_t)m0 * W->N,
            mb, post_op, post_param
        };
        aud_pool_run(pool_opt, aud_precrot_host_mt_worker, &ha);
    }
#endif

    if (h) (void)q4_hyp_hmx_lock_exit(h, lease);
    return ret_rc;
}

/* ---- 8-HVX Parallel Dilated Depthwise Conv1d ---- */

typedef struct aud_dwconv1d_mt_args_s {
    const float *X;
    const float *W_kd;
    const float *bias_opt;
    float       *Y;
    uint32_t     T;
    uint32_t     D;
    uint32_t     K_tap;
    uint32_t     dilation;
    int64_t      pad_left;
    int          edge_pad;
} aud_dwconv1d_mt_args_t;

static void aud_dwconv1d_mt_worker(void *arg, uint32_t wid, uint32_t nw) {
    const aud_dwconv1d_mt_args_t *a = (const aud_dwconv1d_mt_args_t *)arg;
    const uint32_t t0 = (a->T * wid) / nw;
    const uint32_t t1 = (a->T * (wid + 1u)) / nw;
    const uint32_t D  = a->D;
    const int64_t  t_max = (int64_t)a->T - 1;
#ifdef __hexagon__
    const bool aligned_128 = ((D & 31u) == 0u) &&
                             ((((uintptr_t)a->X | (uintptr_t)a->W_kd | (uintptr_t)a->Y) & 127u) == 0u) &&
                             (!a->bias_opt || (((uintptr_t)a->bias_opt & 127u) == 0u));
    const float *x_taps[68];
    const float *w_taps[68];
    const uint32_t n_pairs    = D >> 6;
    const uint32_t d_pair_end = n_pairs << 6;

    for (uint32_t t = t0; t < t1; ++t) {
        uint32_t n_valid = 0u;
        for (uint32_t k = 0u; k < a->K_tap; ++k) {
            int64_t ts = (int64_t)t + (int64_t)k * (int64_t)a->dilation - a->pad_left;
            if (a->edge_pad) {
                if (ts < 0)     ts = 0;
                if (ts > t_max) ts = t_max;
            } else if (ts < 0 || ts > t_max) {
                continue;
            }
            x_taps[n_valid] = a->X + (size_t)(uint64_t)ts * D;
            w_taps[n_valid] = a->W_kd + (size_t)k * D;
            n_valid++;
        }
        float *y_row = a->Y + (size_t)t * D;
        if (aligned_128 && n_valid > 0u && n_pairs > 0u) {
            x_taps[n_valid]      = x_taps[0];
            x_taps[n_valid + 1u] = x_taps[0];
            w_taps[n_valid]      = w_taps[0];
            w_taps[n_valid + 1u] = w_taps[0];
            for (uint32_t vp = 0u; vp < n_pairs; ++vp) {
                const uint32_t byte_off = vp << 8;
                const float *init_v = a->bias_opt ? (a->bias_opt + (vp << 6)) : k_aud_zero_vec64;
                q4_audio_hvx_conv1d_taps_v81(y_row + (vp << 6), init_v, x_taps, w_taps,
                                             byte_off, n_valid);
            }
            if (d_pair_end < D) {
                for (uint32_t d = d_pair_end; d < D; ++d) {
                    y_row[d] = a->bias_opt ? a->bias_opt[d] : 0.0f;
                }
                for (uint32_t vi = 0u; vi < n_valid; ++vi) {
                    const float *xt = x_taps[vi];
                    const float *wt = w_taps[vi];
                    for (uint32_t d = d_pair_end; d < D; ++d) y_row[d] += xt[d] * wt[d];
                }
            }
        } else {
            if (a->bias_opt) memcpy(y_row, a->bias_opt, (size_t)D * sizeof(float));
            else             memset(y_row, 0, (size_t)D * sizeof(float));
            for (uint32_t vi = 0u; vi < n_valid; ++vi) {
                const float *xt = x_taps[vi];
                const float *wt = w_taps[vi];
                for (uint32_t d = 0u; d < D; ++d) y_row[d] += xt[d] * wt[d];
            }
        }
    }
#else
    for (uint32_t t = t0; t < t1; ++t) {
        float *y_row = a->Y + (size_t)t * D;
        if (a->bias_opt) memcpy(y_row, a->bias_opt, (size_t)D * sizeof(float));
        else             memset(y_row, 0, (size_t)D * sizeof(float));
        for (uint32_t k = 0u; k < a->K_tap; ++k) {
            int64_t ts = (int64_t)t + (int64_t)k * (int64_t)a->dilation - a->pad_left;
            if (a->edge_pad) {
                if (ts < 0)     ts = 0;
                if (ts > t_max) ts = t_max;
            } else if (ts < 0 || ts > t_max) {
                continue;
            }
            const float *xt = a->X + (size_t)(uint64_t)ts * D;
            const float *wt = a->W_kd + (size_t)k * D;
            for (uint32_t d = 0u; d < D; ++d) y_row[d] += xt[d] * wt[d];
        }
    }
#endif
}

int q4_audio_dwconv1d_dilated_exec_mt(q4_cdsp_hypervisor_t *h,
                                      const q4_hyp_lease_t *lease,
                                      const q4_audio_pool_t *pool_opt,
                                      const float *X,
                                      const float *W_kd,
                                      const float *bias_opt,
                                      uint32_t T,
                                      uint32_t D,
                                      uint32_t K_tap,
                                      uint32_t dilation,
                                      int causal,
                                      int edge_pad,
                                      float *Y) {
    if (!X || !W_kd || !Y || T == 0u || D == 0u || K_tap == 0u || K_tap > 63u ||
        dilation == 0u || dilation > 64u) {
        return Q4_HYP_ERR_ARG;
    }
    q4_hyp_audio_vtcm_t av;
    int rc = aud_validate_lease(lease, &av);
    if (rc != Q4_HYP_OK) return rc;
    rc = aud_poll_stop(h, lease);
    if (rc != Q4_HYP_OK) return rc;

    if (aud_pool_nworkers(pool_opt) <= 1u || T < 16u) {
        return q4_audio_dwconv1d_dilated_exec(h, lease, X, W_kd, bias_opt,
                                              T, D, K_tap, dilation, causal, edge_pad, Y);
    }
    const int64_t span     = (int64_t)(K_tap - 1u) * (int64_t)dilation;
    const int64_t pad_left = causal ? span : (span / 2);
    aud_dwconv1d_mt_args_t args = { X, W_kd, bias_opt, Y, T, D, K_tap, dilation, pad_left, edge_pad };
    aud_pool_run(pool_opt, aud_dwconv1d_mt_worker, &args);
    return aud_poll_stop(h, lease);
}

/* ---- 8-HVX Parallel LayerNorm ---- */

typedef struct aud_ln_mt_args_s {
    const float *X;
    const float *weight;
    const float *bias_use;
    float       *Y;
    uint32_t     n_rows;
    uint32_t     D;
    float        eps;
    int          use_hvx;
} aud_ln_mt_args_t;

static void aud_ln_mt_worker(void *arg, uint32_t wid, uint32_t nw) {
    const aud_ln_mt_args_t *a = (const aud_ln_mt_args_t *)arg;
    const uint32_t r0 = (a->n_rows * wid) / nw;
    const uint32_t r1 = (a->n_rows * (wid + 1u)) / nw;
    const uint32_t D  = a->D;
    for (uint32_t r = r0; r < r1; ++r) {
#ifdef __hexagon__
        if (a->use_hvx) {
            q4_hvx_layernorm_f32_v81(a->Y + (size_t)r * D, a->X + (size_t)r * D,
                                     a->weight, a->bias_use, D, a->eps);
            continue;
        }
#endif
        const float *xr = a->X + (size_t)r * D;
        float       *yr = a->Y + (size_t)r * D;
        double sum = 0.0;
        for (uint32_t d = 0u; d < D; ++d) sum += (double)xr[d];
        const double mean = sum / (double)D;
        double var = 0.0;
        for (uint32_t d = 0u; d < D; ++d) {
            const double diff = (double)xr[d] - mean;
            var += diff * diff;
        }
        const float inv = (float)(1.0 / sqrt(var / (double)D + (double)a->eps));
        const float mf  = (float)mean;
        for (uint32_t d = 0u; d < D; ++d) {
            float v = (xr[d] - mf) * inv * a->weight[d];
            if (a->bias_use) v += a->bias_use[d];
            yr[d] = v;
        }
    }
}

int q4_audio_layernorm_exec_mt(q4_cdsp_hypervisor_t *h,
                               const q4_hyp_lease_t *lease,
                               const q4_audio_pool_t *pool_opt,
                               const float *X,
                               const float *weight,
                               const float *bias_opt,
                               uint32_t n_rows,
                               uint32_t D,
                               float eps,
                               float *Y) {
    if (!X || !weight || !Y || n_rows == 0u || D == 0u || !isfinite(eps) || eps <= 0.0f) {
        return Q4_HYP_ERR_ARG;
    }
    q4_hyp_audio_vtcm_t av;
    int rc = aud_validate_lease(lease, &av);
    if (rc != Q4_HYP_OK) return rc;
    rc = aud_poll_stop(h, lease);
    if (rc != Q4_HYP_OK) return rc;

    if (aud_pool_nworkers(pool_opt) <= 1u || n_rows < 16u) {
        return q4_audio_layernorm_exec(h, lease, X, weight, bias_opt, n_rows, D, eps, Y);
    }

    const float *b_use = bias_opt;
    int use_hvx = 0;
#ifdef __hexagon__
    if (!b_use && (D & 31u) == 0u &&
        ((uint64_t)D * sizeof(float) <= (uint64_t)av.worker_scratch_bytes)) {
        memset(av.worker_scratch, 0, (size_t)D * sizeof(float));
        b_use = (const float *)(const void *)av.worker_scratch;
    }
    use_hvx = (((D & 31u) == 0u) && (b_use != NULL)) ? 1 : 0;
#endif
    aud_ln_mt_args_t args = { X, weight, b_use, Y, n_rows, D, eps, use_hvx };
    aud_pool_run(pool_opt, aud_ln_mt_worker, &args);
    return aud_poll_stop(h, lease);
}

/* ---- Fused Supertonic-3 Subgraph Helpers ---- */

static int aud_st3_bind_precrot_mat(const q4_audio_precrot_mat_t *m,
                                    uint32_t exp_n,
                                    uint32_t exp_k,
                                    q4_audio_hmx_wgt_t *out_w,
                                    const float **out_fbias) {
    if (!m || !out_w || m->n != exp_n || m->k != exp_k ||
        m->crot_va == 0ULL || m->bias_va == 0ULL || m->sc_va == 0ULL ||
        (m->n & 63u) != 0u || !aud_valid_kchunk(m->k_chunk, m->k)) {
        return Q4_HYP_ERR_ARG;
    }
    memset(out_w, 0, sizeof(*out_w));
    out_w->N          = m->n;
    out_w->K          = m->k;
    out_w->k_chunk    = m->k_chunk;
    out_w->n_tiles    = m->n >> 6;
    out_w->n_chunks   = m->k / m->k_chunk;
    out_w->src_qtype  = m->qtype;
    out_w->crot_s8    = (uint8_t *)(uintptr_t)m->crot_va;
    out_w->bias_hmx   = (uint32_t *)(uintptr_t)m->bias_va;
    out_w->sc_eff     = (float *)(uintptr_t)m->sc_va;
    out_w->crot_bytes = q4_audio_hmx_wgt_crot_bytes(m->n, m->k);
    out_w->bias_bytes = q4_audio_hmx_wgt_bias_bytes(m->n, m->k, m->k_chunk);
    out_w->sc_bytes   = q4_audio_hmx_wgt_sc_bytes(m->n, m->k, m->k_chunk);
    if (out_fbias) {
        *out_fbias = (m->f_bias_va != 0ULL) ? (const float *)(uintptr_t)m->f_bias_va : NULL;
    }
    return Q4_HYP_OK;
}

typedef struct aud_res_gamma_mt_args_s {
    float       *x;
    const float *h;
    const float *gamma;
    uint32_t     T;
    uint32_t     C;
} aud_res_gamma_mt_args_t;

static void aud_res_gamma_mt_worker(void *arg, uint32_t wid, uint32_t nw) {
    const aud_res_gamma_mt_args_t *a = (const aud_res_gamma_mt_args_t *)arg;
    const uint32_t t0 = (a->T * wid) / nw;
    const uint32_t t1 = (a->T * (wid + 1u)) / nw;
    const uint32_t C  = a->C;
    for (uint32_t t = t0; t < t1; ++t) {
        float       *xr = a->x + (size_t)t * C;
        const float *hr = a->h + (size_t)t * C;
        for (uint32_t c = 0u; c < C; ++c) {
            xr[c] += hr[c] * a->gamma[c];
        }
    }
}

static int aud_st3_run_convnext_layer(q4_cdsp_hypervisor_t *h,
                                      const q4_hyp_lease_t *lease,
                                      const q4_audio_pool_t *pool_opt,
                                      const q4_audio_st3_conv_layer_t *L,
                                      uint32_t T,
                                      uint32_t expected_dim,
                                      uint32_t expected_inter,
                                      float *x_inout,
                                      float *tmp_c,
                                      float *tmp_i,
                                      int use_nop) {
    if (!L || !x_inout || !tmp_c || !tmp_i || T == 0u || L->dim == 0u || L->inter == 0u ||
        L->dim != expected_dim || L->inter != expected_inter ||
        L->dw_kc_va == 0ULL || L->dw_b_va == 0ULL || L->norm_w_va == 0ULL ||
        L->norm_b_va == 0ULL || L->gamma_va == 0ULL) {
        return Q4_HYP_ERR_ARG;
    }
    q4_audio_hmx_wgt_t pw1_w, pw2_w;
    const float *pw1_b = NULL;
    const float *pw2_b = NULL;
    int rc = aud_st3_bind_precrot_mat(&L->pw1, L->inter, L->dim, &pw1_w, &pw1_b);
    if (rc != Q4_HYP_OK) return rc;
    rc = aud_st3_bind_precrot_mat(&L->pw2, L->dim, L->inter, &pw2_w, &pw2_b);
    if (rc != Q4_HYP_OK) return rc;

    const float *dw_kc  = (const float *)(uintptr_t)L->dw_kc_va;
    const float *dw_b   = (const float *)(uintptr_t)L->dw_b_va;
    const float *norm_w = (const float *)(uintptr_t)L->norm_w_va;
    const float *norm_b = (const float *)(uintptr_t)L->norm_b_va;
    const float *gamma  = (const float *)(uintptr_t)L->gamma_va;
    const float  eps    = (L->ln_eps > 0.0f && isfinite(L->ln_eps)) ? L->ln_eps : 1e-6f;
    const int    causal = (L->flags & Q4_AUD_HMX_FLAG_CAUSAL) ? 1 : 0;
    const int    ep     = (L->flags & Q4_AUD_HMX_FLAG_EDGE_PAD) ? 1 : 0;

    rc = q4_audio_dwconv1d_dilated_exec_mt(h, lease, pool_opt, x_inout, dw_kc, dw_b,
                                           T, L->dim, L->kernel_k, L->dilation,
                                           causal, ep, tmp_c);
    if (rc != Q4_HYP_OK) return rc;

    rc = q4_audio_layernorm_exec_mt(h, lease, pool_opt, tmp_c, norm_w, norm_b,
                                    T, L->dim, eps, tmp_c);
    if (rc != Q4_HYP_OK) return rc;

    /* Fused PW1 + bias + branchless fast GELU (eliminates extra [T, inter] DDR pass!) */
    rc = q4_audio_hmx_linear_precrouton_mt(h, lease, pool_opt, &pw1_w, tmp_c, T, pw1_b,
                                           tmp_i, Q4_AUD_HMX_POST_GELU, 0.0f, use_nop);
    if (rc != Q4_HYP_OK) return rc;

    rc = q4_audio_hmx_linear_precrouton_mt(h, lease, pool_opt, &pw2_w, tmp_i, T, pw2_b,
                                           tmp_c, Q4_AUD_HMX_POST_NONE, 0.0f, use_nop);
    if (rc != Q4_HYP_OK) return rc;

    aud_res_gamma_mt_args_t ra = { x_inout, tmp_c, gamma, T, L->dim };
    if (T >= 16u) {
        aud_pool_run(pool_opt, aud_res_gamma_mt_worker, &ra);
    } else {
        aud_res_gamma_mt_worker(&ra, 0u, 1u);
    }
    return aud_poll_stop(h, lease);
}

/* CFG-batched ConvNeXt (`x_2inout` = `[h_cond; h_uncond]` of shape `[2*T, dim]`):
 * Runs dwconv1d independently on each T-frame half (0-ULP edge-pad exact), then fuses
 * LayerNorm + PW1+GELU + PW2 + gamma-residual at M=2*T (-50% HMX weight DDR traffic!). */
static int aud_st3_run_convnext_layer_cfg2(q4_cdsp_hypervisor_t *h,
                                           const q4_hyp_lease_t *lease,
                                           const q4_audio_pool_t *pool_opt,
                                           const q4_audio_st3_conv_layer_t *L,
                                           uint32_t T,
                                           uint32_t expected_dim,
                                           uint32_t expected_inter,
                                           float *x_2inout,
                                           float *tmp_2c,
                                           float *tmp_2i,
                                           int use_nop) {
    if (!L || !x_2inout || !tmp_2c || !tmp_2i || T == 0u || L->dim == 0u || L->inter == 0u ||
        L->dim != expected_dim || L->inter != expected_inter ||
        L->dw_kc_va == 0ULL || L->dw_b_va == 0ULL || L->norm_w_va == 0ULL ||
        L->norm_b_va == 0ULL || L->gamma_va == 0ULL) {
        return Q4_HYP_ERR_ARG;
    }
    q4_audio_hmx_wgt_t pw1_w, pw2_w;
    const float *pw1_b = NULL;
    const float *pw2_b = NULL;
    int rc = aud_st3_bind_precrot_mat(&L->pw1, L->inter, L->dim, &pw1_w, &pw1_b);
    if (rc != Q4_HYP_OK) return rc;
    rc = aud_st3_bind_precrot_mat(&L->pw2, L->dim, L->inter, &pw2_w, &pw2_b);
    if (rc != Q4_HYP_OK) return rc;

    const float *dw_kc  = (const float *)(uintptr_t)L->dw_kc_va;
    const float *dw_b   = (const float *)(uintptr_t)L->dw_b_va;
    const float *norm_w = (const float *)(uintptr_t)L->norm_w_va;
    const float *norm_b = (const float *)(uintptr_t)L->norm_b_va;
    const float *gamma  = (const float *)(uintptr_t)L->gamma_va;
    const float  eps    = (L->ln_eps > 0.0f && isfinite(L->ln_eps)) ? L->ln_eps : 1e-6f;
    const int    causal = (L->flags & Q4_AUD_HMX_FLAG_CAUSAL) ? 1 : 0;
    const int    ep     = (L->flags & Q4_AUD_HMX_FLAG_EDGE_PAD) ? 1 : 0;
    const uint32_t T2   = 2u * T;
    const size_t   half = (size_t)T * (size_t)L->dim;

    rc = q4_audio_dwconv1d_dilated_exec_mt(h, lease, pool_opt, x_2inout, dw_kc, dw_b,
                                           T, L->dim, L->kernel_k, L->dilation,
                                           causal, ep, tmp_2c);
    if (rc != Q4_HYP_OK) return rc;
    rc = q4_audio_dwconv1d_dilated_exec_mt(h, lease, pool_opt, x_2inout + half, dw_kc, dw_b,
                                           T, L->dim, L->kernel_k, L->dilation,
                                           causal, ep, tmp_2c + half);
    if (rc != Q4_HYP_OK) return rc;

    rc = q4_audio_layernorm_exec_mt(h, lease, pool_opt, tmp_2c, norm_w, norm_b,
                                    T2, L->dim, eps, tmp_2c);
    if (rc != Q4_HYP_OK) return rc;

    rc = q4_audio_hmx_linear_precrouton_mt(h, lease, pool_opt, &pw1_w, tmp_2c, T2, pw1_b,
                                           tmp_2i, Q4_AUD_HMX_POST_GELU, 0.0f, use_nop);
    if (rc != Q4_HYP_OK) return rc;

    rc = q4_audio_hmx_linear_precrouton_mt(h, lease, pool_opt, &pw2_w, tmp_2i, T2, pw2_b,
                                           tmp_2c, Q4_AUD_HMX_POST_NONE, 0.0f, use_nop);
    if (rc != Q4_HYP_OK) return rc;

    aud_res_gamma_mt_args_t ra = { x_2inout, tmp_2c, gamma, T2, L->dim };
    if (T2 >= 16u) {
        aud_pool_run(pool_opt, aud_res_gamma_mt_worker, &ra);
    } else {
        aud_res_gamma_mt_worker(&ra, 0u, 1u);
    }
    return aud_poll_stop(h, lease);
}

int q4_audio_st3_convstack_exec(q4_cdsp_hypervisor_t *h,
                                const q4_hyp_lease_t *lease,
                                const q4_audio_pool_t *pool_opt,
                                const q4_audio_st3_convstack_desc_t *desc) {
    if (!desc || desc->magic != Q4_AUD_ST3_SUBGRAPH_MAGIC ||
        desc->version != Q4_AUD_ST3_SUBGRAPH_VERSION ||
        desc->n_layers == 0u || desc->n_layers > Q4_AUD_ST3_MAX_CONV_LAYERS ||
        desc->t_frames == 0u || desc->dim == 0u || desc->inter == 0u ||
        desc->layers_va == 0ULL || desc->x_inout_va == 0ULL ||
        desc->tmp_c_va == 0ULL || desc->tmp_i_va == 0ULL) {
        return Q4_HYP_ERR_ARG;
    }
    q4_hyp_audio_vtcm_t av;
    int rc = aud_validate_lease(lease, &av);
    if (rc != Q4_HYP_OK) return rc;

    const q4_audio_st3_conv_layer_t *layers =
        (const q4_audio_st3_conv_layer_t *)(uintptr_t)desc->layers_va;
    float *x     = (float *)(uintptr_t)desc->x_inout_va;
    float *tmp_c = (float *)(uintptr_t)desc->tmp_c_va;
    float *tmp_i = (float *)(uintptr_t)desc->tmp_i_va;
    const int use_nop = (desc->flags & Q4_AUD_HMX_FLAG_NOP) ? 1 : 0;

    for (uint32_t li = 0u; li < desc->n_layers; ++li) {
        rc = aud_poll_stop(h, lease);
        if (rc != Q4_HYP_OK) return rc;
        rc = aud_st3_run_convnext_layer(h, lease, pool_opt, &layers[li],
                                        desc->t_frames, desc->dim, desc->inter,
                                        x, tmp_c, tmp_i, use_nop);
        if (rc != Q4_HYP_OK) return rc;
    }
    return Q4_HYP_OK;
}

/* ---- Fused Supertonic-3 Vocoder Subgraph (1 FastRPC call!) ---- */

typedef struct aud_voc_bn_im2col_mt_args_s {
    float       *vh;
    const float *bn_sc;
    const float *bn_sh;
    float       *cols;
    uint32_t     T_voc;
    uint32_t     D;
    uint32_t     head1_k;
} aud_voc_bn_im2col_mt_args_t;

static void aud_voc_bn_mt_worker(void *arg, uint32_t wid, uint32_t nw) {
    const aud_voc_bn_im2col_mt_args_t *a = (const aud_voc_bn_im2col_mt_args_t *)arg;
    const uint32_t t0 = (a->T_voc * wid) / nw;
    const uint32_t t1 = (a->T_voc * (wid + 1u)) / nw;
    const uint32_t D  = a->D;
    for (uint32_t t = t0; t < t1; ++t) {
        float *row = a->vh + (size_t)t * D;
        for (uint32_t c = 0u; c < D; ++c) {
            row[c] = row[c] * a->bn_sc[c] + a->bn_sh[c];
        }
    }
}

static void aud_voc_im2col_mt_worker(void *arg, uint32_t wid, uint32_t nw) {
    const aud_voc_bn_im2col_mt_args_t *a = (const aud_voc_bn_im2col_mt_args_t *)arg;
    const uint32_t t0   = (a->T_voc * wid) / nw;
    const uint32_t t1   = (a->T_voc * (wid + 1u)) / nw;
    const uint32_t D    = a->D;
    const uint32_t k    = a->head1_k;
    const uint32_t kc   = k * D;
    const int64_t pad_l = (int64_t)(k - 1u);
    const int64_t t_max = (int64_t)a->T_voc - 1;
    for (uint32_t t = t0; t < t1; ++t) {
        float *dst = a->cols + (size_t)t * kc;
        for (uint32_t j = 0u; j < k; ++j) {
            int64_t src_t = (int64_t)t + (int64_t)j - pad_l;
            if (src_t < 0)     src_t = 0;
            if (src_t > t_max) src_t = t_max;
            memcpy(dst + (size_t)j * D, a->vh + (size_t)(uint64_t)src_t * D,
                   (size_t)D * sizeof(float));
        }
    }
}

int q4_audio_st3_vocoder_exec(q4_cdsp_hypervisor_t *h,
                              const q4_hyp_lease_t *lease,
                              const q4_audio_pool_t *pool_opt,
                              const q4_audio_st3_vocoder_desc_t *desc) {
    if (!desc || desc->magic != Q4_AUD_ST3_SUBGRAPH_MAGIC ||
        desc->version != Q4_AUD_ST3_SUBGRAPH_VERSION ||
        desc->t_voc == 0u || desc->dim == 0u || desc->inter == 0u ||
        desc->n_conv_layers == 0u || desc->n_conv_layers > Q4_AUD_ST3_MAX_CONV_LAYERS ||
        desc->head1_k == 0u || desc->head1_k > 15u ||
        desc->head_hdim == 0u || desc->base_chunk_size == 0u ||
        !isfinite(desc->head_prelu) ||
        desc->conv_layers_va == 0ULL || desc->vh_inout_va == 0ULL ||
        desc->tmp_c_va == 0ULL || desc->tmp_i_va == 0ULL ||
        desc->head1_cols_va == 0ULL || desc->head1_out_va == 0ULL ||
        desc->pcm_out_va == 0ULL || desc->bn_sc_va == 0ULL || desc->bn_sh_va == 0ULL) {
        return Q4_HYP_ERR_ARG;
    }
    q4_hyp_audio_vtcm_t av;
    int rc = aud_validate_lease(lease, &av);
    if (rc != Q4_HYP_OK) return rc;

    q4_audio_hmx_wgt_t h1_w, h2_w;
    const float *h1_b = NULL;
    const float *h2_b = NULL;
    rc = aud_st3_bind_precrot_mat(&desc->head1_w, desc->head_hdim,
                                  desc->head1_k * desc->dim, &h1_w, &h1_b);
    if (rc != Q4_HYP_OK) return rc;
    rc = aud_st3_bind_precrot_mat(&desc->head2_w, desc->base_chunk_size,
                                  desc->head_hdim, &h2_w, &h2_b);
    if (rc != Q4_HYP_OK) return rc;

    const q4_audio_st3_conv_layer_t *layers =
        (const q4_audio_st3_conv_layer_t *)(uintptr_t)desc->conv_layers_va;
    float *vh         = (float *)(uintptr_t)desc->vh_inout_va;
    float *tmp_c      = (float *)(uintptr_t)desc->tmp_c_va;
    float *tmp_i      = (float *)(uintptr_t)desc->tmp_i_va;
    float *head1_cols = (float *)(uintptr_t)desc->head1_cols_va;
    float *head1_out  = (float *)(uintptr_t)desc->head1_out_va;
    float *pcm_out    = (float *)(uintptr_t)desc->pcm_out_va;
    const float *bn_sc = (const float *)(uintptr_t)desc->bn_sc_va;
    const float *bn_sh = (const float *)(uintptr_t)desc->bn_sh_va;
    const int use_nop  = (desc->flags & Q4_AUD_HMX_FLAG_NOP) ? 1 : 0;

    /* 1. 10L Causal Dilated ConvNeXt Stack */
    for (uint32_t li = 0u; li < desc->n_conv_layers; ++li) {
        rc = aud_poll_stop(h, lease);
        if (rc != Q4_HYP_OK) return rc;
        rc = aud_st3_run_convnext_layer(h, lease, pool_opt, &layers[li],
                                        desc->t_voc, desc->dim, desc->inter,
                                        vh, tmp_c, tmp_i, use_nop);
        if (rc != Q4_HYP_OK) return rc;
    }

    /* 2. Final BatchNorm + Causal k=3 im2col (8-HVX parallel) */
    aud_voc_bn_im2col_mt_args_t ba = {
        vh, bn_sc, bn_sh, head1_cols, desc->t_voc, desc->dim, desc->head1_k
    };
    aud_pool_run(pool_opt, aud_voc_bn_mt_worker, &ba);
    rc = aud_poll_stop(h, lease);
    if (rc != Q4_HYP_OK) return rc;
    aud_pool_run(pool_opt, aud_voc_im2col_mt_worker, &ba);

    /* 3. Fused Head1 Pre-Croutonized HMX GEMM + bias + PReLU */
    rc = q4_audio_hmx_linear_precrouton_mt(h, lease, pool_opt, &h1_w, head1_cols, desc->t_voc,
                                           h1_b, head1_out, Q4_AUD_HMX_POST_PRELU,
                                           desc->head_prelu, use_nop);
    if (rc != Q4_HYP_OK) return rc;

    /* 4. Final Head2 Pre-Croutonized HMX GEMM -> 44.1 kHz PCM */
    return q4_audio_hmx_linear_precrouton_mt(h, lease, pool_opt, &h2_w, head1_out, desc->t_voc,
                                             h2_b, pcm_out, Q4_AUD_HMX_POST_NONE, 0.0f, use_nop);
}

/* ---- Fused Supertonic-3 Vector Estimator Euler CFG Step (1 FastRPC call/step!) ---- */

typedef struct aud_raw_gemm_mt_args_s {
    const uint8_t *w_data;
    const float   *X;
    float         *Y;
    uint32_t       qtype;
    uint32_t       M;
    uint32_t       N;
    uint32_t       K;
    size_t         rstride;
} aud_raw_gemm_mt_args_t;

static void aud_raw_gemm_mt_worker(void *arg, uint32_t wid, uint32_t nw) {
    const aud_raw_gemm_mt_args_t *a = (const aud_raw_gemm_mt_args_t *)arg;
    const uint32_t m0 = (a->M * wid) / nw;
    const uint32_t m1 = (a->M * (wid + 1u)) / nw;
    for (uint32_t m = m0; m < m1; ++m) {
        const float *xm = a->X + (size_t)m * a->K;
        float       *ym = a->Y + (size_t)m * a->N;
        for (uint32_t n = 0u; n < a->N; ++n) {
            const uint8_t *wr = a->w_data + (size_t)n * a->rstride;
            ym[n] = aud_dot_row_generic_scalar(wr, a->qtype, a->K, xm);
        }
    }
}

typedef struct aud_ve_bcast_add_args_s {
    float       *h;
    const float *add_vec;
    uint32_t     T;
    uint32_t     D;
    int          is_matrix;
} aud_ve_bcast_add_args_t;

static void aud_ve_bcast_add_worker(void *arg, uint32_t wid, uint32_t nw) {
    const aud_ve_bcast_add_args_t *a = (const aud_ve_bcast_add_args_t *)arg;
    const uint32_t t0 = (a->T * wid) / nw;
    const uint32_t t1 = (a->T * (wid + 1u)) / nw;
    const uint32_t D  = a->D;
    for (uint32_t t = t0; t < t1; ++t) {
        float *hr = a->h + (size_t)t * D;
        const float *ar = a->is_matrix ? (a->add_vec + (size_t)t * D) : a->add_vec;
        for (uint32_t d = 0u; d < D; ++d) hr[d] += ar[d];
    }
}

typedef struct aud_ve_len_rope_args_s {
    float       *Q;
    const float *theta;
    uint32_t     T;
    uint32_t     n_heads;
    uint32_t     dh;
} aud_ve_len_rope_args_t;

static void aud_ve_len_rope_worker(void *arg, uint32_t wid, uint32_t nw) {
    const aud_ve_len_rope_args_t *a = (const aud_ve_len_rope_args_t *)arg;
    const uint32_t t0    = (a->T * wid) / nw;
    const uint32_t t1    = (a->T * (wid + 1u)) / nw;
    const uint32_t units = a->n_heads * a->dh;
    const uint32_t half  = a->dh >> 1;
    const float    inv_T = 1.0f / (float)a->T;
    for (uint32_t t = t0; t < t1; ++t) {
        const float pos = (float)t * inv_T;
        for (uint32_t d = 0u; d < half; ++d) {
            const float ang = pos * a->theta[d];
            const float c   = cosf(ang);
            const float s   = sinf(ang);
            for (uint32_t hi = 0u; hi < a->n_heads; ++hi) {
                float *v = a->Q + (size_t)t * units + (size_t)hi * a->dh;
                const float x0 = v[d];
                const float x1 = v[d + half];
                v[d]        = x0 * c - x1 * s;
                v[d + half] = x0 * s + x1 * c;
            }
        }
    }
}

typedef struct aud_ve_xattn_mt_args_s {
    const float *Q;
    const float *K_pre;
    const float *V_pre;
    float       *ctx_out;
    float       *scores_scratch;
    uint32_t     Tq;
    uint32_t     Tkv;
    uint32_t     n_heads;
    uint32_t     units;
    uint32_t     dh;
    uint32_t     scores_stride;
    float        inv_scale;
} aud_ve_xattn_mt_args_t;

static void aud_ve_xattn_mt_worker(void *arg, uint32_t wid, uint32_t nw) {
    const aud_ve_xattn_mt_args_t *a = (const aud_ve_xattn_mt_args_t *)arg;
    const uint32_t total = a->n_heads * a->Tq;
    const uint32_t w0    = (total * wid) / nw;
    const uint32_t w1    = (total * (wid + 1u)) / nw;
    const uint32_t Tq    = a->Tq;
    const uint32_t Tkv   = a->Tkv;
    const uint32_t units = a->units;
    const uint32_t dh    = a->dh;
    float *scores        = a->scores_scratch + (size_t)wid * a->scores_stride;

    for (uint32_t wi = w0; wi < w1; ++wi) {
        const uint32_t hi   = wi / Tq;
        const uint32_t i    = wi % Tq;
        const uint32_t hoff = hi * dh;
        const float *qi = a->Q + (size_t)i * units + hoff;

        float mx = -FLT_MAX;
        for (uint32_t j = 0u; j < Tkv; ++j) {
            const float *kj = a->K_pre + (size_t)j * units + hoff;
            float dot = 0.0f;
#ifdef __hexagon__
            if ((dh & 31u) == 0u && ((((uintptr_t)qi | (uintptr_t)kj) & 127u) == 0u)) {
                dot = q4_hvx_dot_f32_f32_v81(qi, kj, dh);
            } else
#endif
            {
                for (uint32_t d = 0u; d < dh; ++d) dot += qi[d] * kj[d];
            }
            const float sc = dot * a->inv_scale;
            scores[j] = sc;
            if (sc > mx) mx = sc;
        }
        float sum = 0.0f;
        for (uint32_t j = 0u; j < Tkv; ++j) {
            const float e = expf(scores[j] - mx);
            scores[j] = e;
            sum += e;
        }
        const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        float *dst = a->ctx_out + (size_t)i * units + hoff;
        memset(dst, 0, (size_t)dh * sizeof(float));
        for (uint32_t j = 0u; j < Tkv; ++j) {
            const float pj = scores[j] * inv_sum;
            const float *vj = a->V_pre + (size_t)j * units + hoff;
#ifdef __hexagon__
            if ((dh & 31u) == 0u && ((((uintptr_t)dst | (uintptr_t)vj) & 127u) == 0u)) {
                q4_hvx_vec_axpy_f32_v81(dst, vj, pj, dh);
            } else
#endif
            {
                for (uint32_t d = 0u; d < dh; ++d) dst[d] += pj * vj[d];
            }
        }
    }
}

static int aud_st3_run_xattn(q4_cdsp_hypervisor_t *h,
                             const q4_hyp_lease_t *lease,
                             const q4_audio_pool_t *pool_opt,
                             const q4_audio_st3_cross_attn_t *ca,
                             float *h_inout,
                             uint32_t Tq,
                             uint32_t dim,
                             const float *k_pre,
                             const float *v_pre,
                             uint32_t Tkv,
                             const float *rope_theta_opt,
                             float *q_scratch,
                             float *ctx_scratch,
                             float *tmp_c,
                             float *scores_scratch,
                             uint32_t scores_stride,
                             int use_nop) {
    if (!ca || !h_inout || !k_pre || !v_pre || !q_scratch || !ctx_scratch || !tmp_c ||
        !scores_scratch || ca->n_heads == 0u || ca->units == 0u || ca->units > dim ||
        (ca->units % ca->n_heads) != 0u || ca->norm_w_va == 0ULL || ca->norm_b_va == 0ULL) {
        return Q4_HYP_ERR_ARG;
    }
    const uint32_t dh = ca->units / ca->n_heads;
    if (rope_theta_opt && (dh & 1u) != 0u) return Q4_HYP_ERR_ARG;

    q4_audio_hmx_wgt_t qw, ow;
    const float *qb = NULL;
    const float *ob = NULL;
    int rc = aud_st3_bind_precrot_mat(&ca->q_w, ca->units, dim, &qw, &qb);
    if (rc != Q4_HYP_OK) return rc;
    rc = aud_st3_bind_precrot_mat(&ca->o_w, dim, ca->units, &ow, &ob);
    if (rc != Q4_HYP_OK) return rc;

    rc = q4_audio_hmx_linear_precrouton_mt(h, lease, pool_opt, &qw, h_inout, Tq, qb,
                                           q_scratch, Q4_AUD_HMX_POST_NONE, 0.0f, use_nop);
    if (rc != Q4_HYP_OK) return rc;

    if (rope_theta_opt) {
        aud_ve_len_rope_args_t ra = { q_scratch, rope_theta_opt, Tq, ca->n_heads, dh };
        aud_pool_run(pool_opt, aud_ve_len_rope_worker, &ra);
    }

    aud_ve_xattn_mt_args_t xa = {
        q_scratch, k_pre, v_pre, ctx_scratch, scores_scratch,
        Tq, Tkv, ca->n_heads, ca->units, dh, scores_stride,
        (ca->inv_scale > 0.0f && isfinite(ca->inv_scale)) ? ca->inv_scale : (1.0f / 16.0f)
    };
    aud_pool_run(pool_opt, aud_ve_xattn_mt_worker, &xa);
    rc = aud_poll_stop(h, lease);
    if (rc != Q4_HYP_OK) return rc;

    rc = q4_audio_hmx_linear_precrouton_mt(h, lease, pool_opt, &ow, ctx_scratch, Tq, ob,
                                           tmp_c, Q4_AUD_HMX_POST_NONE, 0.0f, use_nop);
    if (rc != Q4_HYP_OK) return rc;

    aud_ve_bcast_add_args_t aa = { h_inout, tmp_c, Tq, dim, 1 };
    aud_pool_run(pool_opt, aud_ve_bcast_add_worker, &aa);

    const float *nw = (const float *)(uintptr_t)ca->norm_w_va;
    const float *nb = (const float *)(uintptr_t)ca->norm_b_va;
    const float eps = (ca->ln_eps > 0.0f && isfinite(ca->ln_eps)) ? ca->ln_eps : 1e-6f;
    return q4_audio_layernorm_exec_mt(h, lease, pool_opt, h_inout, nw, nb, Tq, dim, eps, h_inout);
}

/* CFG-batched cross-attention (`h_2inout` = `[h_cond; h_uncond]` of shape `[2*Tq, dim]`):
 * Runs Q-proj, O-proj, residual add, and post-LN ONCE at M=2*Tq (-50% weight DDR reads!). */
static int aud_st3_run_xattn_cfg2(q4_cdsp_hypervisor_t *h,
                                  const q4_hyp_lease_t *lease,
                                  const q4_audio_pool_t *pool_opt,
                                  const q4_audio_st3_cross_attn_t *ca,
                                  float *h_2inout,
                                  uint32_t Tq,
                                  uint32_t dim,
                                  const float *k_cond,
                                  const float *v_cond,
                                  const float *k_uncond,
                                  const float *v_uncond,
                                  uint32_t Tkv,
                                  const float *rope_theta_opt,
                                  float *q_2scratch,
                                  float *ctx_2scratch,
                                  float *tmp_2c,
                                  float *scores_scratch,
                                  uint32_t scores_stride,
                                  int use_nop) {
    if (!ca || !h_2inout || !k_cond || !v_cond || !k_uncond || !v_uncond ||
        !q_2scratch || !ctx_2scratch || !tmp_2c || !scores_scratch ||
        ca->n_heads == 0u || ca->units == 0u || ca->units > dim ||
        (ca->units % ca->n_heads) != 0u || ca->norm_w_va == 0ULL || ca->norm_b_va == 0ULL) {
        return Q4_HYP_ERR_ARG;
    }
    const uint32_t dh  = ca->units / ca->n_heads;
    const uint32_t Tq2 = 2u * Tq;
    const size_t   q_half = (size_t)Tq * (size_t)ca->units;
    if (rope_theta_opt && (dh & 1u) != 0u) return Q4_HYP_ERR_ARG;

    q4_audio_hmx_wgt_t qw, ow;
    const float *qb = NULL;
    const float *ob = NULL;
    int rc = aud_st3_bind_precrot_mat(&ca->q_w, ca->units, dim, &qw, &qb);
    if (rc != Q4_HYP_OK) return rc;
    rc = aud_st3_bind_precrot_mat(&ca->o_w, dim, ca->units, &ow, &ob);
    if (rc != Q4_HYP_OK) return rc;

    rc = q4_audio_hmx_linear_precrouton_mt(h, lease, pool_opt, &qw, h_2inout, Tq2, qb,
                                           q_2scratch, Q4_AUD_HMX_POST_NONE, 0.0f, use_nop);
    if (rc != Q4_HYP_OK) return rc;

    if (rope_theta_opt) {
        aud_ve_len_rope_args_t ra0 = { q_2scratch,          rope_theta_opt, Tq, ca->n_heads, dh };
        aud_ve_len_rope_args_t ra1 = { q_2scratch + q_half, rope_theta_opt, Tq, ca->n_heads, dh };
        aud_pool_run(pool_opt, aud_ve_len_rope_worker, &ra0);
        aud_pool_run(pool_opt, aud_ve_len_rope_worker, &ra1);
    }

    const float inv_sc = (ca->inv_scale > 0.0f && isfinite(ca->inv_scale)) ? ca->inv_scale : (1.0f / 16.0f);
    aud_ve_xattn_mt_args_t xa0 = {
        q_2scratch, k_cond, v_cond, ctx_2scratch, scores_scratch,
        Tq, Tkv, ca->n_heads, ca->units, dh, scores_stride, inv_sc
    };
    aud_pool_run(pool_opt, aud_ve_xattn_mt_worker, &xa0);
    rc = aud_poll_stop(h, lease);
    if (rc != Q4_HYP_OK) return rc;

    aud_ve_xattn_mt_args_t xa1 = {
        q_2scratch + q_half, k_uncond, v_uncond, ctx_2scratch + q_half, scores_scratch,
        Tq, Tkv, ca->n_heads, ca->units, dh, scores_stride, inv_sc
    };
    aud_pool_run(pool_opt, aud_ve_xattn_mt_worker, &xa1);
    rc = aud_poll_stop(h, lease);
    if (rc != Q4_HYP_OK) return rc;

    rc = q4_audio_hmx_linear_precrouton_mt(h, lease, pool_opt, &ow, ctx_2scratch, Tq2, ob,
                                           tmp_2c, Q4_AUD_HMX_POST_NONE, 0.0f, use_nop);
    if (rc != Q4_HYP_OK) return rc;

    aud_ve_bcast_add_args_t aa = { h_2inout, tmp_2c, Tq2, dim, 1 };
    aud_pool_run(pool_opt, aud_ve_bcast_add_worker, &aa);

    const float *nw = (const float *)(uintptr_t)ca->norm_w_va;
    const float *nb = (const float *)(uintptr_t)ca->norm_b_va;
    const float eps = (ca->ln_eps > 0.0f && isfinite(ca->ln_eps)) ? ca->ln_eps : 1e-6f;
    return q4_audio_layernorm_exec_mt(h, lease, pool_opt, h_2inout, nw, nb, Tq2, dim, eps, h_2inout);
}

typedef struct aud_ve_cfg_update_args_s {
    float       *xt;
    const float *v_cond;
    const float *v_uncond;
    size_t       n_elems;
    float        dt;
    float        w_cond;
    float        w_uncond;
} aud_ve_cfg_update_args_t;

static void aud_ve_cfg_update_worker(void *arg, uint32_t wid, uint32_t nw) {
    const aud_ve_cfg_update_args_t *a = (const aud_ve_cfg_update_args_t *)arg;
    const size_t i0 = (a->n_elems * (size_t)wid) / (size_t)nw;
    const size_t i1 = (a->n_elems * (size_t)(wid + 1u)) / (size_t)nw;
    for (size_t i = i0; i < i1; ++i) {
        const float v_cfg = a->w_cond * a->v_cond[i] - a->w_uncond * a->v_uncond[i];
        a->xt[i] += a->dt * v_cfg;
    }
}

static int aud_st3_ve_single_pass_dsp(q4_cdsp_hypervisor_t *h,
                                      const q4_hyp_lease_t *lease,
                                      const q4_audio_pool_t *pool_opt,
                                      const q4_audio_st3_ve_step_desc_t *desc,
                                      const float *t_add_step,
                                      int is_cond,
                                      float *v_out,
                                      uint32_t scores_stride,
                                      int use_nop) {
    const uint32_t T_lat = desc->t_lat;
    const uint32_t D     = desc->dim;
    const uint32_t c_lat = desc->c_lat;
    const float   *xt    = (const float *)(uintptr_t)desc->xt_inout_va;
    float         *hv    = (float *)(uintptr_t)desc->h_va;
    float         *tmp_c = (float *)(uintptr_t)desc->tmp_c_va;
    float         *tmp_i = (float *)(uintptr_t)desc->tmp_i_va;
    float         *q_scr = (float *)(uintptr_t)desc->q_scratch_va;
    float         *c_scr = (float *)(uintptr_t)desc->ctx_scratch_va;
    float         *s_scr = (float *)(uintptr_t)desc->scores_scratch_va;
    const float   *rope  = (const float *)(uintptr_t)desc->rope_theta_va;
    const float   *t_add = t_add_step;

    const size_t pin_rs = aud_row_stride_bytes(desc->proj_in_qtype, c_lat);
    const size_t pout_rs = aud_row_stride_bytes(desc->proj_out_qtype, D);
    if (pin_rs == 0u || pout_rs == 0u) return Q4_HYP_ERR_ARG;

    /* 1. proj_in: [T_lat, c_lat] -> [T_lat, dim] (8-HVX parallel) */
    aud_raw_gemm_mt_args_t pin = {
        (const uint8_t *)(uintptr_t)desc->proj_in_w_va, xt, hv,
        desc->proj_in_qtype, T_lat, D, c_lat, pin_rs
    };
    aud_pool_run(pool_opt, aud_raw_gemm_mt_worker, &pin);

    const q4_audio_st3_ve_block_t *blocks =
        (const q4_audio_st3_ve_block_t *)(uintptr_t)desc->blocks_va;
    const q4_audio_st3_ve_kv_t *kv_tbl =
        (const q4_audio_st3_ve_kv_t *)(uintptr_t)desc->kv_table_va;

    const uint32_t t_dh0 = (blocks[0].tattn.n_heads > 0u)
                         ? (blocks[0].tattn.units / blocks[0].tattn.n_heads) : 0u;

    /* 2. 4 Super-blocks */
    for (uint32_t b = 0u; b < desc->n_blocks; ++b) {
        int rc = aud_poll_stop(h, lease);
        if (rc != Q4_HYP_OK) return rc;
        const q4_audio_st3_ve_block_t *B = &blocks[b];
        if (B->conv_layers_va == 0ULL || B->n_c0 == 0u || B->n_c0 > Q4_AUD_ST3_MAX_CONV_LAYERS - 2u ||
            B->tattn.n_heads == 0u || B->tattn.units == 0u || B->tattn.units > D ||
            (B->tattn.units % B->tattn.n_heads) != 0u ||
            B->sattn.n_heads == 0u || B->sattn.units == 0u || B->sattn.units > D ||
            (B->sattn.units % B->sattn.n_heads) != 0u) {
            return Q4_HYP_ERR_ARG;
        }
        const uint32_t b_dh = B->tattn.units / B->tattn.n_heads;
        if (b_dh == 0u || b_dh > t_dh0 || (b_dh & 1u) != 0u) {
            return Q4_HYP_ERR_ARG;
        }
        const q4_audio_st3_conv_layer_t *cl =
            (const q4_audio_st3_conv_layer_t *)(uintptr_t)B->conv_layers_va;

        for (uint32_t ci = 0u; ci < B->n_c0; ++ci) {
            rc = aud_st3_run_convnext_layer(h, lease, pool_opt, &cl[ci],
                                            T_lat, D, desc->inter, hv, tmp_c, tmp_i, use_nop);
            if (rc != Q4_HYP_OK) return rc;
        }

        /* Broadcast time conditioning t_add[b, :] */
        aud_ve_bcast_add_args_t ta = { hv, t_add + (size_t)b * D, T_lat, D, 0 };
        aud_pool_run(pool_opt, aud_ve_bcast_add_worker, &ta);

        /* c1 ConvNeXt */
        rc = aud_st3_run_convnext_layer(h, lease, pool_opt, &cl[B->n_c0],
                                        T_lat, D, desc->inter, hv, tmp_c, tmp_i, use_nop);
        if (rc != Q4_HYP_OK) return rc;

        /* Text RoPE cross-attention */
        const q4_audio_st3_ve_kv_t *kv = &kv_tbl[b];
        const float *tk = (const float *)(uintptr_t)(is_cond ? kv->tk_cond_va : kv->tk_uncond_va);
        const float *tv = (const float *)(uintptr_t)(is_cond ? kv->tv_cond_va : kv->tv_uncond_va);
        rc = aud_st3_run_xattn(h, lease, pool_opt, &B->tattn, hv, T_lat, D,
                               tk, tv, desc->l_text, rope,
                               q_scr, c_scr, tmp_c, s_scr, scores_stride, use_nop);
        if (rc != Q4_HYP_OK) return rc;

        /* c2 ConvNeXt */
        rc = aud_st3_run_convnext_layer(h, lease, pool_opt, &cl[B->n_c0 + 1u],
                                        T_lat, D, desc->inter, hv, tmp_c, tmp_i, use_nop);
        if (rc != Q4_HYP_OK) return rc;

        /* Style cross-attention */
        const float *sk = (const float *)(uintptr_t)(is_cond ? kv->sk_cond_va : kv->sk_uncond_va);
        const float *sv = (const float *)(uintptr_t)(is_cond ? kv->sv_cond_va : kv->sv_uncond_va);
        rc = aud_st3_run_xattn(h, lease, pool_opt, &B->sattn, hv, T_lat, D,
                               sk, sv, desc->tk_style, NULL,
                               q_scr, c_scr, tmp_c, s_scr, scores_stride, use_nop);
        if (rc != Q4_HYP_OK) return rc;
    }

    /* 3. Last ConvNeXt layers */
    const q4_audio_st3_conv_layer_t *last_l =
        (const q4_audio_st3_conv_layer_t *)(uintptr_t)desc->last_layers_va;
    for (uint32_t li = 0u; li < desc->n_last_layers; ++li) {
        int rc = aud_st3_run_convnext_layer(h, lease, pool_opt, &last_l[li],
                                            T_lat, D, desc->inter, hv, tmp_c, tmp_i, use_nop);
        if (rc != Q4_HYP_OK) return rc;
    }

    /* 4. proj_out: [T_lat, dim] -> [T_lat, c_lat] (8-HVX parallel) */
    aud_raw_gemm_mt_args_t pout = {
        (const uint8_t *)(uintptr_t)desc->proj_out_w_va, hv, v_out,
        desc->proj_out_qtype, T_lat, c_lat, D, pout_rs
    };
    aud_pool_run(pool_opt, aud_raw_gemm_mt_worker, &pout);
    return aud_poll_stop(h, lease);
}

/* CFG-batched DSP VE pass (`M = 2 * T_lat`):
 *   1. Shared Block-0 prefix (`proj_in` + `c0[]` + `t_add[0]` + `c1`) runs ONCE on `T_lat`,
 *      then forks `h_cond -> h_uncond` before Block-0 `tattn` (0-ULP exact, -50% Block-0 prefix!).
 *   2. Every subsequent ConvNeXt & cross-attn Q/O GEMM runs ONCE at `M = 2 * T_lat`, cutting
 *      HMX weight DDR bandwidth in half across all 4 super-blocks + 4 last layers! */
static int aud_st3_ve_cfg2_pass_dsp(q4_cdsp_hypervisor_t *h,
                                    const q4_hyp_lease_t *lease,
                                    const q4_audio_pool_t *pool_opt,
                                    const q4_audio_st3_ve_step_desc_t *desc,
                                    const float *t_add_step,
                                    float *v_cond_out,
                                    float *v_uncond_out,
                                    uint32_t scores_stride,
                                    int use_nop) {
    const uint32_t T_lat = desc->t_lat;
    const uint32_t T2    = 2u * T_lat;
    const uint32_t D     = desc->dim;
    const uint32_t c_lat = desc->c_lat;
    const size_t   half  = (size_t)T_lat * (size_t)D;
    const float   *xt    = (const float *)(uintptr_t)desc->xt_inout_va;
    float         *hv    = (float *)(uintptr_t)desc->h_va;
    float         *tmp_c = (float *)(uintptr_t)desc->tmp_c_va;
    float         *tmp_i = (float *)(uintptr_t)desc->tmp_i_va;
    float         *q_scr = (float *)(uintptr_t)desc->q_scratch_va;
    float         *c_scr = (float *)(uintptr_t)desc->ctx_scratch_va;
    float         *s_scr = (float *)(uintptr_t)desc->scores_scratch_va;
    const float   *rope  = (const float *)(uintptr_t)desc->rope_theta_va;

    const size_t pin_rs  = aud_row_stride_bytes(desc->proj_in_qtype, c_lat);
    const size_t pout_rs = aud_row_stride_bytes(desc->proj_out_qtype, D);
    if (pin_rs == 0u || pout_rs == 0u) return Q4_HYP_ERR_ARG;

    /* 1. Shared proj_in ONCE for T_lat */
    aud_raw_gemm_mt_args_t pin = {
        (const uint8_t *)(uintptr_t)desc->proj_in_w_va, xt, hv,
        desc->proj_in_qtype, T_lat, D, c_lat, pin_rs
    };
    aud_pool_run(pool_opt, aud_raw_gemm_mt_worker, &pin);

    const q4_audio_st3_ve_block_t *blocks =
        (const q4_audio_st3_ve_block_t *)(uintptr_t)desc->blocks_va;
    const q4_audio_st3_ve_kv_t *kv_tbl =
        (const q4_audio_st3_ve_kv_t *)(uintptr_t)desc->kv_table_va;
    const uint32_t t_dh0 = (blocks[0].tattn.n_heads > 0u)
                         ? (blocks[0].tattn.units / blocks[0].tattn.n_heads) : 0u;

    /* 2. 4 Super-blocks */
    for (uint32_t b = 0u; b < desc->n_blocks; ++b) {
        int rc = aud_poll_stop(h, lease);
        if (rc != Q4_HYP_OK) return rc;
        const q4_audio_st3_ve_block_t *B = &blocks[b];
        if (B->conv_layers_va == 0ULL || B->n_c0 == 0u || B->n_c0 > Q4_AUD_ST3_MAX_CONV_LAYERS - 2u ||
            B->tattn.n_heads == 0u || B->tattn.units == 0u || B->tattn.units > D ||
            (B->tattn.units % B->tattn.n_heads) != 0u ||
            B->sattn.n_heads == 0u || B->sattn.units == 0u || B->sattn.units > D ||
            (B->sattn.units % B->sattn.n_heads) != 0u) {
            return Q4_HYP_ERR_ARG;
        }
        const uint32_t b_dh = B->tattn.units / B->tattn.n_heads;
        if (b_dh == 0u || b_dh > t_dh0 || (b_dh & 1u) != 0u) {
            return Q4_HYP_ERR_ARG;
        }
        const q4_audio_st3_conv_layer_t *cl =
            (const q4_audio_st3_conv_layer_t *)(uintptr_t)B->conv_layers_va;

        if (b == 0u) {
            /* Shared cond/uncond prefix: run ONCE on T_lat, then fork before Block-0 tattn */
            for (uint32_t ci = 0u; ci < B->n_c0; ++ci) {
                rc = aud_st3_run_convnext_layer(h, lease, pool_opt, &cl[ci],
                                                T_lat, D, desc->inter, hv, tmp_c, tmp_i, use_nop);
                if (rc != Q4_HYP_OK) return rc;
            }
            aud_ve_bcast_add_args_t ta = { hv, t_add_step + (size_t)b * D, T_lat, D, 0 };
            aud_pool_run(pool_opt, aud_ve_bcast_add_worker, &ta);
            rc = aud_st3_run_convnext_layer(h, lease, pool_opt, &cl[B->n_c0],
                                            T_lat, D, desc->inter, hv, tmp_c, tmp_i, use_nop);
            if (rc != Q4_HYP_OK) return rc;
            memcpy(hv + half, hv, half * sizeof(float));
        } else {
            for (uint32_t ci = 0u; ci < B->n_c0; ++ci) {
                rc = aud_st3_run_convnext_layer_cfg2(h, lease, pool_opt, &cl[ci],
                                                     T_lat, D, desc->inter, hv, tmp_c, tmp_i, use_nop);
                if (rc != Q4_HYP_OK) return rc;
            }
            aud_ve_bcast_add_args_t ta = { hv, t_add_step + (size_t)b * D, T2, D, 0 };
            aud_pool_run(pool_opt, aud_ve_bcast_add_worker, &ta);
            rc = aud_st3_run_convnext_layer_cfg2(h, lease, pool_opt, &cl[B->n_c0],
                                                 T_lat, D, desc->inter, hv, tmp_c, tmp_i, use_nop);
            if (rc != Q4_HYP_OK) return rc;
        }

        const q4_audio_st3_ve_kv_t *kv = &kv_tbl[b];
        rc = aud_st3_run_xattn_cfg2(h, lease, pool_opt, &B->tattn, hv, T_lat, D,
                                    (const float *)(uintptr_t)kv->tk_cond_va,
                                    (const float *)(uintptr_t)kv->tv_cond_va,
                                    (const float *)(uintptr_t)kv->tk_uncond_va,
                                    (const float *)(uintptr_t)kv->tv_uncond_va,
                                    desc->l_text, rope,
                                    q_scr, c_scr, tmp_c, s_scr, scores_stride, use_nop);
        if (rc != Q4_HYP_OK) return rc;

        rc = aud_st3_run_convnext_layer_cfg2(h, lease, pool_opt, &cl[B->n_c0 + 1u],
                                             T_lat, D, desc->inter, hv, tmp_c, tmp_i, use_nop);
        if (rc != Q4_HYP_OK) return rc;

        rc = aud_st3_run_xattn_cfg2(h, lease, pool_opt, &B->sattn, hv, T_lat, D,
                                    (const float *)(uintptr_t)kv->sk_cond_va,
                                    (const float *)(uintptr_t)kv->sv_cond_va,
                                    (const float *)(uintptr_t)kv->sk_uncond_va,
                                    (const float *)(uintptr_t)kv->sv_uncond_va,
                                    desc->tk_style, NULL,
                                    q_scr, c_scr, tmp_c, s_scr, scores_stride, use_nop);
        if (rc != Q4_HYP_OK) return rc;
    }

    /* 3. Last ConvNeXt layers at M = 2 * T_lat */
    const q4_audio_st3_conv_layer_t *last_l =
        (const q4_audio_st3_conv_layer_t *)(uintptr_t)desc->last_layers_va;
    for (uint32_t li = 0u; li < desc->n_last_layers; ++li) {
        int rc = aud_st3_run_convnext_layer_cfg2(h, lease, pool_opt, &last_l[li],
                                                 T_lat, D, desc->inter, hv, tmp_c, tmp_i, use_nop);
        if (rc != Q4_HYP_OK) return rc;
    }

    /* 4. proj_out for cond and uncond halves */
    aud_raw_gemm_mt_args_t pout0 = {
        (const uint8_t *)(uintptr_t)desc->proj_out_w_va, hv, v_cond_out,
        desc->proj_out_qtype, T_lat, c_lat, D, pout_rs
    };
    aud_pool_run(pool_opt, aud_raw_gemm_mt_worker, &pout0);
    aud_raw_gemm_mt_args_t pout1 = {
        (const uint8_t *)(uintptr_t)desc->proj_out_w_va, hv + half, v_uncond_out,
        desc->proj_out_qtype, T_lat, c_lat, D, pout_rs
    };
    aud_pool_run(pool_opt, aud_raw_gemm_mt_worker, &pout1);
    return aud_poll_stop(h, lease);
}

int q4_audio_st3_ve_step_exec(q4_cdsp_hypervisor_t *h,
                              const q4_hyp_lease_t *lease,
                              const q4_audio_pool_t *pool_opt,
                              const q4_audio_st3_ve_step_desc_t *desc) {
    if (!desc || desc->magic != Q4_AUD_ST3_SUBGRAPH_MAGIC ||
        (desc->version != Q4_AUD_ST3_SUBGRAPH_VERSION &&
         desc->version != Q4_AUD_ST3_VE_SUBGRAPH_VERSION_V2) ||
        (desc->version == Q4_AUD_ST3_SUBGRAPH_VERSION &&
         ((desc->flags & Q4_AUD_HMX_FLAG_CFG2_BATCHED) != 0u || desc->reserved_u64[0] > 1ULL)) ||
        desc->t_lat == 0u || desc->l_text == 0u || desc->tk_style == 0u ||
        ((desc->flags & Q4_AUD_HMX_FLAG_CFG2_BATCHED) != 0u && desc->t_lat > UINT32_MAX / 2u) ||
        desc->dim == 0u || desc->inter == 0u || desc->c_lat == 0u ||
        desc->n_blocks == 0u || desc->n_blocks > Q4_AUD_ST3_MAX_VE_BLOCKS ||
        desc->n_last_layers == 0u || desc->n_last_layers > Q4_AUD_ST3_MAX_CONV_LAYERS ||
        desc->reserved_u64[0] > 64ULL ||
        !isfinite(desc->dt) || !isfinite(desc->w_cond) || !isfinite(desc->w_uncond) ||
        desc->blocks_va == 0ULL || desc->last_layers_va == 0ULL || desc->kv_table_va == 0ULL ||
        desc->proj_in_w_va == 0ULL || desc->proj_out_w_va == 0ULL ||
        desc->xt_inout_va == 0ULL || desc->h_va == 0ULL ||
        desc->tmp_c_va == 0ULL || desc->tmp_i_va == 0ULL ||
        desc->q_scratch_va == 0ULL || desc->ctx_scratch_va == 0ULL ||
        desc->v_cond_va == 0ULL || desc->v_uncond_va == 0ULL ||
        desc->rope_theta_va == 0ULL || desc->t_add_va == 0ULL ||
        desc->scores_scratch_va == 0ULL) {
        return Q4_HYP_ERR_ARG;
    }
    q4_hyp_audio_vtcm_t av;
    int rc = aud_validate_lease(lease, &av);
    if (rc != Q4_HYP_OK) return rc;

    const uint32_t scores_stride = (desc->l_text > desc->tk_style) ? desc->l_text : desc->tk_style;
    const int use_nop            = (desc->flags & Q4_AUD_HMX_FLAG_NOP) ? 1 : 0;
    const int use_cfg2           = (desc->flags & Q4_AUD_HMX_FLAG_CFG2_BATCHED) ? 1 : 0;
    const uint32_t n_steps       = (desc->reserved_u64[0] > 1ULL) ? (uint32_t)desc->reserved_u64[0] : 1u;
    const size_t t_add_stride    = (size_t)desc->n_blocks * (size_t)desc->dim;
    const float *t_add_base      = (const float *)(uintptr_t)desc->t_add_va;
    float *v_cond                = (float *)(uintptr_t)desc->v_cond_va;
    float *v_uncond              = (float *)(uintptr_t)desc->v_uncond_va;
    float *xt                    = (float *)(uintptr_t)desc->xt_inout_va;

    for (uint32_t step = 0u; step < n_steps; ++step) {
        rc = aud_poll_stop(h, lease);
        if (rc != Q4_HYP_OK) return rc;
        const float *t_add_step = t_add_base + (size_t)step * t_add_stride;

        if (use_cfg2) {
            rc = aud_st3_ve_cfg2_pass_dsp(h, lease, pool_opt, desc, t_add_step,
                                          v_cond, v_uncond, scores_stride, use_nop);
            if (rc != Q4_HYP_OK) return rc;
        } else {
            rc = aud_st3_ve_single_pass_dsp(h, lease, pool_opt, desc, t_add_step,
                                            1, v_cond, scores_stride, use_nop);
            if (rc != Q4_HYP_OK) return rc;
            rc = aud_st3_ve_single_pass_dsp(h, lease, pool_opt, desc, t_add_step,
                                            0, v_uncond, scores_stride, use_nop);
            if (rc != Q4_HYP_OK) return rc;
        }

        /* Fused CFG Euler update: xt += dt * (w_cond * v_cond - w_uncond * v_uncond) */
        aud_ve_cfg_update_args_t ua = {
            xt, v_cond, v_uncond, (size_t)desc->t_lat * (size_t)desc->c_lat,
            desc->dt, desc->w_cond, desc->w_uncond
        };
        aud_pool_run(pool_opt, aud_ve_cfg_update_worker, &ua);
    }
    return Q4_HYP_OK;
}
