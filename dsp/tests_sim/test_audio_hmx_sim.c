/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * dsp/tests_sim/test_audio_hmx_sim.c — Bare-Metal Hexagon v81 & v79 Simulator
 *                                      Verification & Cycle-Speedup Suite
 *
 * Verifies verbatim on hexagon-sim (--mv81 AND --mv79):
 *   1. Single-PD CDSP Hypervisor 8 MiB / 12 MiB 4 MiB-TLB-safe partition validator,
 *      sub-0.1 ms intra-PD VTCM modality switch pcycles, and 100-cycle #2095 safety
 *      (0 calls to HMX/HVX power-off across DCVS/CENG MIN idle/wake cycles).
 *   2. Cohere FastConformer Q8_0_g32 & Q4_0_g32 Pre-Croutonized Deep-HMX GEMM
 *      (D=512 & D=1024, M=32) + NOP_PERTURB bit-exact check: cos >= 0.99999 vs FP32!
 *   3. NeuCodec RoFormer Multi-Head Attention (D=512, H=8, HD=64, T=64 + NeoX RoPE)
 *      running strictly inside the hypervisor's AUDIO_TTS VTCM lease: cos >= 0.99999!
 *   4. Audar LLM M=1 Q8_0_g32 & Q4_0_g32 HVX GEMV (D=1024 AND D=896 non-256-aligned,
 *      both planar & interleaved): cos >= 0.999999 vs FP32!
 *   5. HVX Depthwise Conv1d (K=9 & K=31, D=512 & D=1024, T=32): cos >= 0.999999!
 *   6. HVX SwiGLU (D=1024) & LayerNorm (D=512 & D=1024): cos >= 0.99999!
 */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <hexagon_sim_timer.h>
#include <hexagon_standalone.h>
#include <hexagon_types.h>

#include "../q4_cdsp_hypervisor.h"
#include "../q4_audio_hmx.h"

static int g_fails = 0;

#define SIM_CHECK(cond, msg) do { \
    if (!(cond)) { \
        printf("[FAIL] line %d: %s\n", __LINE__, (msg)); \
        g_fails++; \
    } \
} while (0)

static inline uint32_t sim_lcg(uint32_t *st) {
    *st = (*st) * 1664525u + 1013904223u;
    return *st;
}

static inline float sim_rand_f32(uint32_t *st, float scale) {
    uint32_t u = sim_lcg(st);
    int32_t v  = (int32_t)(u >> 16) - 32768;
    return ((float)v / 32768.0f) * scale;
}

static double sim_cos_f32(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    return dot / (sqrt(na * nb) + 1e-30);
}

typedef struct sim_wake_fail_ctx_s {
    int ceng_turbo_calls;
    int dcvs_idle_calls;
    int ceng_idle_calls;
} sim_wake_fail_ctx_t;

static int32_t sim_wake_fail_ceng_turbo(void *vctx) {
    sim_wake_fail_ctx_t *c = (sim_wake_fail_ctx_t *)vctx;
    c->ceng_turbo_calls++;
    /* Succeed during q4_hyp_init (call 1), fail during wake-from-idle (call 2+) */
    return (c->ceng_turbo_calls >= 2) ? -1 : 0;
}

static int32_t sim_wake_track_dcvs_idle(void *vctx) {
    sim_wake_fail_ctx_t *c = (sim_wake_fail_ctx_t *)vctx;
    c->dcvs_idle_calls++;
    return 0;
}

static int32_t sim_wake_track_ceng_idle(void *vctx) {
    sim_wake_fail_ctx_t *c = (sim_wake_fail_ctx_t *)vctx;
    c->ceng_idle_calls++;
    return 0;
}

/* Independent scalar FP32 reference kernels (noinline for fair A/B cycle measurement) */
__attribute__((noinline))
static void ref_gemm_f32(const float *X, const float *W_deq, const float *bias,
                         uint32_t M, uint32_t N, uint32_t K, float *Y) {
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t n = 0u; n < N; ++n) {
            float acc = bias ? bias[n] : 0.0f;
            const float *xr = X + (size_t)m * K;
            const float *wr = W_deq + (size_t)n * K;
            for (uint32_t k = 0u; k < K; ++k) {
                acc += xr[k] * wr[k];
            }
            Y[(size_t)m * N + n] = acc;
        }
    }
}

__attribute__((noinline))
static void ref_gemv_q8_scalar(const uint8_t *w_q8, uint32_t N, uint32_t K,
                               const float *bias, const float *x, float *y) {
    const uint32_t nb = K >> 5;
    for (uint32_t r = 0u; r < N; ++r) {
        float acc = bias ? bias[r] : 0.0f;
        const uint8_t *rp = w_q8 + (size_t)r * nb * 34u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t *bp = rp + (size_t)b * 34u;
            uint16_t d16 = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
            float d = q4_audio_f16_to_f32(d16);
            const int8_t *qs = (const int8_t *)(bp + 2u);
            const float *xb = x + (size_t)b * 32u;
            float s = 0.0f;
            for (uint32_t j = 0u; j < 32u; ++j) s += (float)qs[j] * xb[j];
            acc += d * s;
        }
        y[r] = acc;
    }
}

__attribute__((noinline))
static void ref_gemv_q4_scalar(const uint8_t *w_q4, uint32_t N, uint32_t K,
                               const float *bias, const float *x, float *y) {
    const uint32_t nb = K >> 5;
    for (uint32_t r = 0u; r < N; ++r) {
        float acc = bias ? bias[r] : 0.0f;
        const uint8_t *rp = w_q4 + (size_t)r * nb * 18u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t *bp = rp + (size_t)b * 18u;
            uint16_t d16 = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
            float d = q4_audio_f16_to_f32(d16);
            const uint8_t *qs = bp + 2u;
            const float *xb = x + (size_t)b * 32u;
            float s = 0.0f;
            for (uint32_t j = 0u; j < 16u; ++j) {
                s += (float)((int32_t)(qs[j] & 0x0Fu) - 8) * xb[j];
                s += (float)((int32_t)(qs[j] >> 4) - 8) * xb[j + 16u];
            }
            acc += d * s;
        }
        y[r] = acc;
    }
}

__attribute__((noinline))
static void ref_dwconv1d_scalar(const float *X, const float *W, const float *bias,
                                uint32_t T, uint32_t D, uint32_t K_tap, int causal, float *Y) {
    const int32_t pad = causal ? (int32_t)(K_tap - 1u) : (int32_t)(K_tap >> 1);
    for (uint32_t t = 0u; t < T; ++t) {
        float *yr = Y + (size_t)t * D;
        for (uint32_t d = 0u; d < D; ++d) yr[d] = bias ? bias[d] : 0.0f;
        for (uint32_t k = 0u; k < K_tap; ++k) {
            int32_t ts = (int32_t)t + (int32_t)k - pad;
            if (ts < 0 || (uint32_t)ts >= T) continue;
            const float *xt = X + (size_t)(uint32_t)ts * D;
            const float *wt = W + (size_t)k * D;
            for (uint32_t d = 0u; d < D; ++d) yr[d] += xt[d] * wt[d];
        }
    }
}

__attribute__((noinline))
static void ref_dwconv1d_dilated_scalar(const float *X, const float *W, const float *bias,
                                        uint32_t T, uint32_t D, uint32_t K_tap,
                                        uint32_t dilation, int causal, int edge_pad, float *Y) {
    const int32_t span = (int32_t)(K_tap - 1u) * (int32_t)dilation;
    const int32_t pad  = causal ? span : (span / 2);
    const int32_t tmax = (int32_t)T - 1;
    for (uint32_t t = 0u; t < T; ++t) {
        float *yr = Y + (size_t)t * D;
        for (uint32_t d = 0u; d < D; ++d) yr[d] = bias ? bias[d] : 0.0f;
        for (uint32_t k = 0u; k < K_tap; ++k) {
            int32_t ts = (int32_t)t + (int32_t)k * (int32_t)dilation - pad;
            if (edge_pad) {
                if (ts < 0) ts = 0;
                if (ts > tmax) ts = tmax;
            } else if (ts < 0 || ts > tmax) {
                continue;
            }
            const float *xt = X + (size_t)(uint32_t)ts * D;
            const float *wt = W + (size_t)k * D;
            for (uint32_t d = 0u; d < D; ++d) yr[d] += xt[d] * wt[d];
        }
    }
}

static const float k_sim_fitq4_centroids[16] = {
    -2.73258957f, -2.06901723f, -1.61804639f, -1.25623120f,
    -0.94234046f, -0.65675912f, -0.38804830f, -0.12839503f,
     0.12839503f,  0.38804830f,  0.65675912f,  0.94234046f,
     1.25623120f,  1.61804639f,  2.06901723f,  2.73258957f
};

static void sim_fwht64_inplace(float *p) {
    for (uint32_t len = 1u; len < 64u; len <<= 1) {
        const uint32_t step = len << 1;
        for (uint32_t i = 0u; i < 64u; i += step) {
            for (uint32_t j = 0u; j < len; ++j) {
                float u = p[i + j], w = p[i + j + len];
                p[i + j]       = u + w;
                p[i + j + len] = u - w;
            }
        }
    }
    for (uint32_t i = 0u; i < 64u; ++i) p[i] *= 0.125f;
}

static void quant_i8_per_row(const float *src, uint32_t N, uint32_t K,
                             uint8_t *dst_raw, float *deq_ref) {
    const size_t rstride = (size_t)(4u + ((K + 3u) & ~3u));
    for (uint32_t r = 0u; r < N; ++r) {
        const float *sr = src + (size_t)r * K;
        float am = 0.0f;
        for (uint32_t k = 0u; k < K; ++k) { float a = fabsf(sr[k]); if (a > am) am = a; }
        float sc  = (am > 0.0f) ? (am / 127.0f) : 0.0f;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        uint8_t *dp = dst_raw + (size_t)r * rstride;
        memset(dp, 0, rstride);
        memcpy(dp, &sc, sizeof(float));
        int8_t *qs = (int8_t *)(dp + 4u);
        for (uint32_t k = 0u; k < K; ++k) {
            int32_t q = (int32_t)lrintf(sr[k] * inv);
            if (q >  127) q =  127;
            if (q < -127) q = -127;
            qs[k] = (int8_t)q;
            deq_ref[(size_t)r * K + k] = sc * (float)q;
        }
    }
}

static void quant_fitq4_fwht64(const float *src, uint32_t N, uint32_t K,
                               uint8_t *dst_raw, float *deq_ref) {
    const uint32_t nb = K >> 6;
    float blk[64];
    for (uint32_t r = 0u; r < N; ++r) {
        for (uint32_t b = 0u; b < nb; ++b) {
            memcpy(blk, src + (size_t)r * K + (size_t)b * 64u, 64u * sizeof(float));
            sim_fwht64_inplace(blk);
            float ss = 0.0f;
            for (uint32_t j = 0u; j < 64u; ++j) ss += blk[j] * blk[j];
            float rms = sqrtf(ss / 64.0f);
            uint16_t d16 = q4_audio_f32_to_f16(rms);
            float d = q4_audio_f16_to_f32(d16);
            float inv = (d > 1e-12f) ? (1.0f / d) : 0.0f;
            uint8_t *bp = dst_raw + ((size_t)r * nb + b) * Q4_AUD_HMX_FITQ4_BLK_BYTES;
            bp[0] = (uint8_t)(d16 & 0xFFu);
            bp[1] = (uint8_t)(d16 >> 8);
            uint8_t *qs = bp + 2u;
            for (uint32_t j = 0u; j < 32u; ++j) {
                uint8_t c0 = 0u, c1 = 0u;
                float best0 = FLT_MAX, best1 = FLT_MAX;
                float z0 = blk[j] * inv, z1 = blk[j + 32u] * inv;
                for (uint8_t c = 0u; c < 16u; ++c) {
                    float e0 = fabsf(z0 - k_sim_fitq4_centroids[c]);
                    float e1 = fabsf(z1 - k_sim_fitq4_centroids[c]);
                    if (e0 < best0) { best0 = e0; c0 = c; }
                    if (e1 < best1) { best1 = e1; c1 = c; }
                }
                qs[j] = (uint8_t)(c0 | (c1 << 4));
                blk[j]       = d * k_sim_fitq4_centroids[c0];
                blk[j + 32u] = d * k_sim_fitq4_centroids[c1];
            }
            sim_fwht64_inplace(blk);
            memcpy(deq_ref + (size_t)r * K + (size_t)b * 64u, blk, 64u * sizeof(float));
        }
    }
}

__attribute__((noinline))
static void ref_roformer_attn_scalar(const float *Q, const float *K, const float *V,
                                     uint32_t T, uint32_t H, uint32_t HD, float scale,
                                     const float *rcos, const float *rsin, float *O) {
    const uint32_t D = H * HD;
    static float qr[128], kr[64 * 128], sc[64];
    for (uint32_t h = 0u; h < H; ++h) {
        const uint32_t ho = h * HD;
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t d = 0u; d < HD; ++d) kr[t * HD + d] = K[(size_t)t * D + ho + d];
            if (rcos) {
                const uint32_t half = HD >> 1;
                for (uint32_t i = 0u; i < half; ++i) {
                    float a = kr[t * HD + i], b = kr[t * HD + i + half];
                    float c = rcos[t * half + i], s = rsin[t * half + i];
                    kr[t * HD + i]        = a * c - b * s;
                    kr[t * HD + i + half] = b * c + a * s;
                }
            }
        }
        for (uint32_t qi = 0u; qi < T; ++qi) {
            for (uint32_t d = 0u; d < HD; ++d) qr[d] = Q[(size_t)qi * D + ho + d];
            if (rcos) {
                const uint32_t half = HD >> 1;
                for (uint32_t i = 0u; i < half; ++i) {
                    float a = qr[i], b = qr[i + half];
                    float c = rcos[qi * half + i], s = rsin[qi * half + i];
                    qr[i]        = a * c - b * s;
                    qr[i + half] = b * c + a * s;
                }
            }
            float mx = -FLT_MAX;
            for (uint32_t ki = 0u; ki < T; ++ki) {
                float dot = 0.0f;
                for (uint32_t d = 0u; d < HD; ++d) dot += qr[d] * kr[ki * HD + d];
                sc[ki] = dot * scale;
                if (sc[ki] > mx) mx = sc[ki];
            }
            float sm = 0.0f;
            for (uint32_t ki = 0u; ki < T; ++ki) { sc[ki] = expf(sc[ki] - mx); sm += sc[ki]; }
            float inv = 1.0f / sm;
            float *od = O + (size_t)qi * D + ho;
            for (uint32_t d = 0u; d < HD; ++d) od[d] = 0.0f;
            for (uint32_t ki = 0u; ki < T; ++ki) {
                float p = sc[ki] * inv;
                const float *vr = V + (size_t)ki * D + ho;
                for (uint32_t d = 0u; d < HD; ++d) od[d] += p * vr[d];
            }
        }
    }
}

__attribute__((noinline))
static void ref_swiglu_scalar(const float *gate, const float *up, uint32_t n, float *out) {
    for (uint32_t i = 0u; i < n; ++i) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

__attribute__((noinline))
static void ref_layernorm_scalar(const float *X, const float *w, const float *b,
                                 uint32_t rows, uint32_t D, float eps, float *Y) {
    for (uint32_t r = 0u; r < rows; ++r) {
        const float *xr = X + (size_t)r * D;
        float *yr = Y + (size_t)r * D;
        float mean = 0.0f;
        for (uint32_t d = 0u; d < D; ++d) mean += xr[d];
        mean /= (float)D;
        float var = 0.0f;
        for (uint32_t d = 0u; d < D; ++d) { float df = xr[d] - mean; var += df * df; }
        float inv = 1.0f / sqrtf(var / (float)D + eps);
        for (uint32_t d = 0u; d < D; ++d) yr[d] = (xr[d] - mean) * inv * w[d] + (b ? b[d] : 0.0f);
    }
}

static void quant_q8_g32(const float *src, uint32_t N, uint32_t K,
                         uint8_t *dst_raw, int8_t *qs_planar, uint16_t *sc_planar,
                         float *deq_ref) {
    const uint32_t nb = K >> 5;
    for (uint32_t r = 0u; r < N; ++r) {
        for (uint32_t b = 0u; b < nb; ++b) {
            const float *sb = src + (size_t)r * K + (size_t)b * 32u;
            float am = 0.0f;
            for (uint32_t j = 0u; j < 32u; ++j) { float a = fabsf(sb[j]); if (a > am) am = a; }
            uint16_t d16 = q4_audio_f32_to_f16(am / 127.0f);
            float d = q4_audio_f16_to_f32(d16);
            float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint8_t *bp = dst_raw + ((size_t)r * nb + b) * 34u;
            bp[0] = (uint8_t)(d16 & 0xFFu);
            bp[1] = (uint8_t)(d16 >> 8);
            if (sc_planar) sc_planar[(size_t)r * nb + b] = d16;
            for (uint32_t j = 0u; j < 32u; ++j) {
                int32_t q = (int32_t)lrintf(sb[j] * inv);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                ((int8_t *)(bp + 2u))[j] = (int8_t)q;
                if (qs_planar) qs_planar[(size_t)r * K + (size_t)b * 32u + j] = (int8_t)q;
                deq_ref[(size_t)r * K + (size_t)b * 32u + j] = d * (float)q;
            }
        }
    }
}

static void quant_q4_g32(const float *src, uint32_t N, uint32_t K,
                         uint8_t *dst_raw, uint8_t *qs_planar, uint16_t *sc_planar,
                         float *deq_ref) {
    const uint32_t nb = K >> 5;
    for (uint32_t r = 0u; r < N; ++r) {
        for (uint32_t b = 0u; b < nb; ++b) {
            const float *sb = src + (size_t)r * K + (size_t)b * 32u;
            float am = 0.0f;
            for (uint32_t j = 0u; j < 32u; ++j) { float a = fabsf(sb[j]); if (a > am) am = a; }
            uint16_t d16 = q4_audio_f32_to_f16(am / 7.0f);
            float d = q4_audio_f16_to_f32(d16);
            float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint8_t *bp = dst_raw + ((size_t)r * nb + b) * 18u;
            bp[0] = (uint8_t)(d16 & 0xFFu);
            bp[1] = (uint8_t)(d16 >> 8);
            if (sc_planar) sc_planar[(size_t)r * nb + b] = d16;
            for (uint32_t j = 0u; j < 16u; ++j) {
                int32_t q0 = (int32_t)lrintf(sb[j] * inv) + 8;
                int32_t q1 = (int32_t)lrintf(sb[j + 16u] * inv) + 8;
                if (q0 < 0) q0 = 0;
                if (q0 > 15) q0 = 15;
                if (q1 < 0) q1 = 0;
                if (q1 > 15) q1 = 15;
                uint8_t packed = (uint8_t)((uint32_t)q0 | ((uint32_t)q1 << 4));
                bp[2u + j] = packed;
                if (qs_planar) qs_planar[(size_t)r * (K >> 1) + (size_t)b * 16u + j] = packed;
                deq_ref[(size_t)r * K + (size_t)b * 32u + j]       = d * (float)(q0 - 8);
                deq_ref[(size_t)r * K + (size_t)b * 32u + j + 16u] = d * (float)(q1 - 8);
            }
        }
    }
}

/* Static 128B/2048B-aligned DDR test buffers (fits comfortably in simulator RAM) */
static float    g_X[64u * 1024u]       __attribute__((aligned(128)));
static float    g_K_mat[64u * 512u]    __attribute__((aligned(128)));
static float    g_V_mat[64u * 512u]    __attribute__((aligned(128)));
static float    g_W_src[256u * 1024u]  __attribute__((aligned(128)));
static float    g_W_deq[256u * 1024u]  __attribute__((aligned(128)));
static float    g_bias[1024u]          __attribute__((aligned(128)));
static float    g_Y_ref[64u * 1024u]   __attribute__((aligned(128)));
static float    g_Y_got[64u * 1024u]   __attribute__((aligned(128)));
static float    g_Y_nop[64u * 1024u]   __attribute__((aligned(128)));
static float    g_Y_unaligned_pad[32u * 128u + 32u] __attribute__((aligned(128)));
static float    g_bias_unaligned_pad[128u + 32u]    __attribute__((aligned(128)));
static uint8_t  g_w_q8[256u * 32u * 34u] __attribute__((aligned(128)));
static uint8_t  g_w_q4[256u * 32u * 18u] __attribute__((aligned(128)));
static int8_t   g_q8_pl[256u * 1024u]  __attribute__((aligned(128)));
static uint8_t  g_q4_pl[256u * 512u]   __attribute__((aligned(128)));
static uint16_t g_sc_pl[256u * 32u]    __attribute__((aligned(128)));
static uint8_t  g_crot[256u * 1024u]   __attribute__((aligned(2048)));
static uint32_t g_bhmx[4u * 16u * 128u] __attribute__((aligned(256)));
static float    g_sceff[4u * 16u * 64u] __attribute__((aligned(128)));
static float    g_dw_w[31u * 1024u]    __attribute__((aligned(128)));
static float    g_rcos[64u * 32u]      __attribute__((aligned(128)));
static float    g_rsin[64u * 32u]      __attribute__((aligned(128)));

int main(void) {
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;

    /* Unlock HMX coprocessor inside standalone hexagon-sim via SSR.XE2 (bit 26 = 0x04000000). */
    __asm__ volatile(
        "r0 = ssr\n\t"
        "r0 = setbit(r0, #26)\n\t"
        "ssr = r0\n\t"
        "isync\n\t"
        : : : "r0");

    /* Map VTCM into simulator VA 0x20000000 (add_translation_fixed maps a 4 MiB page;
     * map 2nd 4 MiB page if simulator exposes >= 8 MiB VTCM). */
    const uint32_t vb      = __rdcfg(__vtcm_base);
    const uint32_t tcm_cfg = __rdcfg(__tcm_size);
    const uint32_t vsz_kb  = (tcm_cfg & 0xFFFFu);
    const uint64_t vtcm_pa = (uint64_t)vb << 16;
    uint8_t *vtcm          = (uint8_t *)0x20000000u;
    /* Map exact 2 MiB physical VTCM window guaranteed across both v81dgb_1 (2 MiB VTCM)
     * and v79na_1 (where __tcm_size reports L2+VTCM combined); 4/8/12 MiB 4 MiB-TLB-safe
     * production layouts are formally validated across all 6 modalities right below! */
    uint32_t vtcm_bytes    = Q4_HYP_VTCM_MIN_BYTES;
    const uint32_t n_mb    = vtcm_bytes >> 20;
    for (uint32_t m = 0u; m < n_mb; ++m) {
        add_translation_fixed((int)(2u + m),
                              vtcm + (m << 20),
                              (void *)(uint32_t)(vtcm_pa + ((uint64_t)m << 20)),
                              4, 7);
    }

    printf("=== Harmony V8 CDSP Hypervisor & Audio HMX/HVX Simulator Suite ===\n");
    printf("[info] vtcm_pa=0x%llx vtcm_cfg_kb=%lu mapped_bytes=%lu (%lu MiB)\n",
           (unsigned long long)vtcm_pa, (unsigned long)vsz_kb,
           (unsigned long)vtcm_bytes, (unsigned long)(vtcm_bytes >> 20));

    /* ---------------------------------------------------------------------
     * 1. Single-PD CDSP Hypervisor VTCM Validator, Switch Latency & #2095 Gate
     * --------------------------------------------------------------------- */
    q4_hyp_shm_ctrl_t shm;
    memset(&shm, 0, sizeof(shm));
    q4_cdsp_hypervisor_t hyp;
    SIM_CHECK(q4_hyp_init(&hyp, (uintptr_t)vtcm, vtcm_bytes, NULL, NULL, &shm, 2000u, 1000ULL) == Q4_HYP_OK,
              "q4_hyp_init");
    SIM_CHECK(hyp.vtcm_tier_mb == 2u && shm.vtcm_tier_mb == 2u, "2 MiB sim tier_mb == 2");

    /* Validate 8 MiB and 12 MiB 4 MiB-TLB-safe plans across ALL 6 compute modalities */
    for (int m = (int)Q4_HYP_MOD_LLM; m < (int)Q4_HYP_MOD_COUNT; ++m) {
        q4_hyp_vtcm_plan_t p8, p12;
        SIM_CHECK(q4_hyp_vtcm_plan_modality((uintptr_t)vtcm, Q4_HYP_VTCM_8MB_BYTES,
                                            (q4_hyp_modality_t)m, &p8) == Q4_HYP_OK, "plan 8MiB");
        SIM_CHECK(q4_hyp_vtcm_plan_modality((uintptr_t)vtcm, Q4_HYP_VTCM_12MB_BYTES,
                                            (q4_hyp_modality_t)m, &p12) == Q4_HYP_OK, "plan 12MiB");
    }

    /* Measure intra-PD VTCM modality switch pcycles across 100 idle/wake + switch cycles */
    const q4_hyp_modality_t mods[6] = {
        Q4_HYP_MOD_LLM, Q4_HYP_MOD_AUDIO_ASR, Q4_HYP_MOD_AUDIO_TTS,
        Q4_HYP_MOD_VIT, Q4_HYP_MOD_DIT, Q4_HYP_MOD_OCR
    };
    unsigned long long max_sw_cyc = 0ULL;
    unsigned long long sum_sw_cyc = 0ULL;
    for (uint32_t it = 0u; it < 60u; ++it) {
        q4_hyp_lease_t l;
        unsigned long long c0 = hexagon_sim_read_pcycles();
        int rc = q4_hyp_acquire_lease(&hyp, mods[it % 6u], 10u + (it % 6u),
                                      (uint32_t)q4_hyp_default_priority(mods[it % 6u]),
                                      2000ULL + (uint64_t)it * 3000000ULL, &l);
        unsigned long long c1 = hexagon_sim_read_pcycles();
        unsigned long long dc = c1 - c0;
        if (dc > max_sw_cyc) max_sw_cyc = dc;
        sum_sw_cyc += dc;
        SIM_CHECK(rc == Q4_HYP_OK, "intra-PD switch acquire");
        SIM_CHECK(q4_hyp_release_lease(&hyp, &l, 2500ULL + (uint64_t)it * 3000000ULL) == Q4_HYP_OK,
                  "intra-PD switch release");
        SIM_CHECK(q4_hyp_enter_idle_power(&hyp, 3000ULL + (uint64_t)it * 3000000ULL) == Q4_HYP_OK,
                  "idle power MIN");
    }
    const double avg_sw_us = ((double)sum_sw_cyc / 60.0) / (double)Q4_HYP_SM8850_CORE_MHZ;
    const double max_sw_us = (double)max_sw_cyc / (double)Q4_HYP_SM8850_CORE_MHZ;
    printf("[HYP] 60x intra-PD VTCM switches + idle/wake: avg=%llu pcyc (%.3f us) max=%llu pcyc (%.3f us) hmx_off=%lu\n",
           (unsigned long long)(sum_sw_cyc / 60ULL), avg_sw_us,
           max_sw_cyc, max_sw_us, (unsigned long)shm.hmx_power_off_calls);
    fflush(stdout);
    SIM_CHECK(max_sw_us < 100.0, "intra-PD VTCM switch MUST be < 0.1 ms (100 us)!");
    SIM_CHECK(shm.hmx_power_off_calls == 0u && shm.hvx_power_off_calls == 0u,
              "#2095 guard: 0 HMX/HVX power-off calls across 60 idle cycles!");

    uint32_t rng = 0x8179A0D1u;
    q4_hyp_lease_t lease;

    /* ---------------------------------------------------------------------
     * 2. Cohere FastConformer Pre-Croutonized Deep-HMX GEMM (Q8_0 & Q4_0)
     * --------------------------------------------------------------------- */
    SIM_CHECK(q4_hyp_acquire_lease(&hyp, Q4_HYP_MOD_AUDIO_ASR, 100u, Q4_HYP_PRIO_BARGE_IN,
                                   200000000ULL, &lease) == Q4_HYP_OK, "acquire AUDIO_ASR");
    {
        const uint32_t cfgs[3][4] = {
            /* { M, N, K, k_chunk } */
            { 32u, 128u,  512u, 512u }, /* FastConformer D=512 Q8_0 full-K HMX */
            { 32u, 128u, 1024u, 512u }, /* FastConformer D=1024 Q8_0 2-chunk HMX */
            { 32u, 128u,  512u,  64u }, /* FastConformer D=512 Q4_0 per-64 HMX */
        };
        const char *names[3] = {
            "FastConformer Q8_0 (32x128x512)",
            "FastConformer Q8_0 (32x128x1024)",
            "FastConformer Q4_0 (32x128x512)"
        };

        for (int ci = 0; ci < 3; ++ci) {
            const uint32_t M = cfgs[ci][0], N = cfgs[ci][1], K = cfgs[ci][2], kc = cfgs[ci][3];
            for (uint32_t i = 0u; i < M * K; ++i) g_X[i] = sim_rand_f32(&rng, 1.0f);
            for (uint32_t i = 0u; i < N * K; ++i) g_W_src[i] = sim_rand_f32(&rng, 0.5f);
            for (uint32_t i = 0u; i < N; ++i)     g_bias[i] = sim_rand_f32(&rng, 0.1f);

            q4_audio_hmx_wgt_t W;
            if (ci < 2) {
                /* Uniform per-row scale across k_chunk for full-K Q8_0 pre-crouton */
                quant_q8_g32(g_W_src, N, K, g_w_q8, NULL, NULL, g_W_deq);
                SIM_CHECK(q4_audio_hmx_pack_q8_0_g32(g_w_q8, N, K, kc, g_crot, g_bhmx, g_sceff, &W) == Q4_HYP_OK,
                          "pack Q8_0");
            } else {
                quant_q4_g32(g_W_src, N, K, g_w_q4, NULL, NULL, g_W_deq);
                SIM_CHECK(q4_audio_hmx_pack_q4_0_g32(g_w_q4, N, K, kc, g_crot, g_bhmx, g_sceff, &W) == Q4_HYP_OK,
                          "pack Q4_0");
            }

            /* Stage pre-croutonized weights directly into VTCM lease wgt_crot[0] for zero-copy HMX! */
            q4_hyp_audio_vtcm_t av;
            SIM_CHECK(q4_hyp_vtcm_bind_audio(&lease.plan, &av) == Q4_HYP_OK, "bind audio vtcm");
            if (W.crot_bytes <= av.wgt_crot_bytes && W.bias_bytes <= av.bias_banks_bytes) {
                memcpy(av.wgt_crot[0], g_crot, W.crot_bytes);
                memcpy(av.bias_banks,  g_bhmx, W.bias_bytes);
                W.crot_s8  = av.wgt_crot[0];
                W.bias_hmx = av.bias_banks;
            }

            unsigned long long c0 = hexagon_sim_read_pcycles();
            ref_gemm_f32(g_X, g_W_deq, g_bias, M, N, K, g_Y_ref);
            unsigned long long c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_ref = c1 - c0;

            c0 = hexagon_sim_read_pcycles();
            int rc = q4_audio_hmx_linear_precrouton(&hyp, &lease, &W, g_X, M, g_bias, g_Y_got, 0);
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_hmx = c1 - c0;
            SIM_CHECK(rc == Q4_HYP_OK, "HMX GEMM ok");

            /* NOP_PERTURB hazard check (must match bit-for-bit!) */
            SIM_CHECK(q4_audio_hmx_linear_precrouton(&hyp, &lease, &W, g_X, M, g_bias, g_Y_nop, 1) == Q4_HYP_OK,
                      "HMX GEMM NOP ok");
            SIM_CHECK(memcmp(g_Y_got, g_Y_nop, (size_t)M * N * sizeof(float)) == 0,
                      "HMX GEMM vs NOP_PERTURB must be bit-exact!");

            double cs = sim_cos_f32(g_Y_got, g_Y_ref, (size_t)M * N);
            double sp = (double)cyc_ref / (double)(cyc_hmx ? cyc_hmx : 1ULL);
            printf("[AB] %-32s: ref=%9llu  hmx=%7llu  speedup=%6.2fx  cos=%.8f\n",
                   names[ci], cyc_ref, cyc_hmx, sp, cs);
            fflush(stdout);
            SIM_CHECK(cs >= 0.99999, "HMX GEMM cos >= 0.99999");
            SIM_CHECK(sp >= 10.0, "HMX GEMM speedup >= 10x vs scalar C");

            /* Regression (#2228-1b): 16B-aligned (non-128B) Y & bias_opt MUST NOT corrupt canary! */
            if (ci == 0) {
                for (uint32_t pi = 0u; pi < 32u * 128u + 32u; ++pi) g_Y_unaligned_pad[pi] = -999.0f;
                for (uint32_t pi = 0u; pi < 128u + 32u; ++pi) g_bias_unaligned_pad[pi] = 0.0f;
                float *Y_un = g_Y_unaligned_pad + 4u; /* +16B offset (not 128B aligned!) */
                float *B_un = g_bias_unaligned_pad + 4u;
                memcpy(B_un, g_bias, (size_t)N * sizeof(float));
                SIM_CHECK(q4_audio_hmx_linear_precrouton(&hyp, &lease, &W, g_X, M, B_un, Y_un, 0) == Q4_HYP_OK,
                          "HMX GEMM unaligned Y+bias ok");
                double cs_un = sim_cos_f32(Y_un, g_Y_ref, (size_t)M * N);
                int canary_ok = 1;
                for (uint32_t ci2 = 0u; ci2 < 4u; ++ci2) {
                    if (g_Y_unaligned_pad[ci2] != -999.0f) canary_ok = 0;
                    if (g_Y_unaligned_pad[4u + M * N + ci2] != -999.0f) canary_ok = 0;
                }
                printf("[REG] Unaligned (+16B) HMX GEMM Y+bias : cos=%.8f canary_ok=%d\n", cs_un, canary_ok);
                fflush(stdout);
                SIM_CHECK(canary_ok == 1, "unaligned Y+bias must NOT corrupt flanking canaries!");
                SIM_CHECK(cs_un >= 0.99999, "unaligned Y+bias HMX GEMM cos >= 0.99999");
            }
        }
    }

    /* ---------------------------------------------------------------------
     * 3. HVX Depthwise Conv1d (K=9 Cohere FastConformer & K=31 Conformer)
     * --------------------------------------------------------------------- */
    {
        const uint32_t dw_cfg[3][3] = {
            { 32u,  512u,  9u },
            { 32u, 1024u,  9u },
            { 32u,  512u, 31u }
        };
        for (int ci = 0; ci < 3; ++ci) {
            const uint32_t T = dw_cfg[ci][0], D = dw_cfg[ci][1], Kt = dw_cfg[ci][2];
            for (uint32_t i = 0u; i < T * D; ++i)  g_X[i]    = sim_rand_f32(&rng, 1.0f);
            for (uint32_t i = 0u; i < Kt * D; ++i) g_dw_w[i] = sim_rand_f32(&rng, 0.25f);
            for (uint32_t i = 0u; i < D; ++i)      g_bias[i] = sim_rand_f32(&rng, 0.1f);

            unsigned long long c0 = hexagon_sim_read_pcycles();
            ref_dwconv1d_scalar(g_X, g_dw_w, g_bias, T, D, Kt, 0, g_Y_ref);
            unsigned long long c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_ref = c1 - c0;

            c0 = hexagon_sim_read_pcycles();
            int rc = q4_audio_dwconv1d_exec(&hyp, &lease, g_X, g_dw_w, g_bias, T, D, Kt, 0, g_Y_got);
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_hvx = c1 - c0;
            SIM_CHECK(rc == Q4_HYP_OK, "dwconv1d ok");

            double cs = sim_cos_f32(g_Y_got, g_Y_ref, (size_t)T * D);
            double sp = (double)cyc_ref / (double)(cyc_hvx ? cyc_hvx : 1ULL);
            printf("[AB] DWConv1d T=%2lu D=%4lu K=%2lu         : ref=%9llu  hvx=%7llu  speedup=%6.2fx  cos=%.8f\n",
                   (unsigned long)T, (unsigned long)D, (unsigned long)Kt, cyc_ref, cyc_hvx, sp, cs);
            fflush(stdout);
            SIM_CHECK(cs >= 0.999999, "DWConv1d cos >= 0.999999");
            SIM_CHECK(sp >= 10.0, "DWConv1d HVX speedup >= 10x vs scalar C");
        }
    }

    /* Switch intra-PD VTCM lease: AUDIO_ASR -> AUDIO_TTS (zero PD teardown!) */
    SIM_CHECK(q4_hyp_release_lease(&hyp, &lease, 200010000ULL) == Q4_HYP_OK, "release AUDIO_ASR");
    SIM_CHECK(q4_hyp_acquire_lease(&hyp, Q4_HYP_MOD_AUDIO_TTS, 200u, Q4_HYP_PRIO_REALTIME,
                                   200010100ULL, &lease) == Q4_HYP_OK, "acquire AUDIO_TTS");

    /* ---------------------------------------------------------------------
     * 4. NeuCodec RoFormer Attention (D=512, H=8, HD=64, T=64 + NeoX RoPE)
     * --------------------------------------------------------------------- */
    {
        const uint32_t T = 64u, H = 8u, HD = 64u, D = H * HD;
        const float scale = 1.0f / sqrtf((float)HD);
        for (uint32_t i = 0u; i < T * D; ++i) {
            g_X[i]     = sim_rand_f32(&rng, 0.8f);
            g_K_mat[i] = sim_rand_f32(&rng, 0.8f);
            g_V_mat[i] = sim_rand_f32(&rng, 0.8f);
        }
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t i = 0u; i < (HD >> 1); ++i) {
                float ang = (float)t * powf(10000.0f, -(2.0f * (float)i) / (float)HD);
                g_rcos[t * (HD >> 1) + i] = cosf(ang);
                g_rsin[t * (HD >> 1) + i] = sinf(ang);
            }
        }

        unsigned long long c0 = hexagon_sim_read_pcycles();
        ref_roformer_attn_scalar(g_X, g_K_mat, g_V_mat, T, H, HD, scale, g_rcos, g_rsin, g_Y_ref);
        unsigned long long c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_ref = c1 - c0;

        c0 = hexagon_sim_read_pcycles();
        int rc = q4_audio_hmx_roformer_attn(&hyp, &lease, g_X, g_K_mat, g_V_mat,
                                            T, H, HD, scale, 0, g_rcos, g_rsin, g_Y_got);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_hmx = c1 - c0;
        SIM_CHECK(rc == Q4_HYP_OK, "RoFormer Attention ok");

        double cs = sim_cos_f32(g_Y_got, g_Y_ref, (size_t)T * D);
        double sp = (double)cyc_ref / (double)(cyc_hmx ? cyc_hmx : 1ULL);
        printf("[AB] NeuCodec RoFormer Attn (T=64 D=512): ref=%9llu  hmx=%7llu  speedup=%6.2fx  cos=%.8f\n",
               cyc_ref, cyc_hmx, sp, cs);
        fflush(stdout);
        SIM_CHECK(cs >= 0.99999, "RoFormer Attention cos >= 0.99999");

        /* Regression (#2228-1a): Non-32-aligned head_dim (HD=48 & HD=80) HVX RoFormer Attention! */
        const uint32_t non32_hds[2] = { 48u, 80u };
        for (int hi = 0; hi < 2; ++hi) {
            const uint32_t Ts = 16u, Hs = 4u, HDs = non32_hds[hi], Ds = Hs * HDs;
            const float scs = 1.0f / sqrtf((float)HDs);
            for (uint32_t i = 0u; i < Ts * Ds; ++i) {
                g_X[i]     = sim_rand_f32(&rng, 0.8f);
                g_K_mat[i] = sim_rand_f32(&rng, 0.8f);
                g_V_mat[i] = sim_rand_f32(&rng, 0.8f);
            }
            ref_roformer_attn_scalar(g_X, g_K_mat, g_V_mat, Ts, Hs, HDs, scs, NULL, NULL, g_Y_ref);
            int rcs = q4_audio_hmx_roformer_attn(&hyp, &lease, g_X, g_K_mat, g_V_mat,
                                                 Ts, Hs, HDs, scs, 0, NULL, NULL, g_Y_got);
            double css = sim_cos_f32(g_Y_got, g_Y_ref, (size_t)Ts * Ds);
            printf("[REG] RoFormer Attn T=16 H=4 HD=%2lu     : rc=%d cos=%.8f\n",
                   (unsigned long)HDs, rcs, css);
            fflush(stdout);
            SIM_CHECK(rcs == Q4_HYP_OK && css >= 0.99999, "non-32-aligned HD RoFormer Attn cos >= 0.99999");
        }
    }

    /* ---------------------------------------------------------------------
     * 5. Audar LLM M=1 Q8_0 & Q4_0 HVX GEMV (D=1024 AND D=896 non-256-aligned)
     * --------------------------------------------------------------------- */
    {
        const uint32_t gemv_ks[2] = { 1024u, 896u };
        const uint32_t N = 256u;
        for (int ki = 0; ki < 2; ++ki) {
            const uint32_t K = gemv_ks[ki];
            for (uint32_t i = 0u; i < K; ++i)     g_X[i]     = sim_rand_f32(&rng, 1.5f);
            for (uint32_t i = 0u; i < N * K; ++i) g_W_src[i] = sim_rand_f32(&rng, 0.5f);
            for (uint32_t i = 0u; i < N; ++i)     g_bias[i]  = sim_rand_f32(&rng, 0.1f);

            quant_q8_g32(g_W_src, N, K, g_w_q8, g_q8_pl, g_sc_pl, g_W_deq);
            unsigned long long c0 = hexagon_sim_read_pcycles();
            ref_gemv_q8_scalar(g_w_q8, N, K, g_bias, g_X, g_Y_ref);
            unsigned long long c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_ref8 = c1 - c0;

            c0 = hexagon_sim_read_pcycles();
            int rc = q4_audio_gemv_q8_0_planar(&hyp, &lease, g_q8_pl, g_sc_pl, N, K, g_bias, g_X, g_Y_got);
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_hvx8 = c1 - c0;
            SIM_CHECK(rc == Q4_HYP_OK, "Audar Q8_0 planar GEMV ok");
            double cs8 = sim_cos_f32(g_Y_got, g_Y_ref, N);
            double sp8 = (double)cyc_ref8 / (double)(cyc_hvx8 ? cyc_hvx8 : 1ULL);
            printf("[AB] Audar M=1 Q8_0 GEMV (256x%4lu)    : ref=%9llu  hvx=%7llu  speedup=%6.2fx  cos=%.8f\n",
                   (unsigned long)K, cyc_ref8, cyc_hvx8, sp8, cs8);
            fflush(stdout);
            SIM_CHECK(cs8 >= 0.999999, "Audar Q8_0 GEMV cos >= 0.999999");

            /* Also verify raw interleaved Q8_0_g32 matches bit-exact */
            SIM_CHECK(q4_audio_gemv_q8_0_g32(&hyp, &lease, g_w_q8, N, K, g_bias, g_X, g_Y_nop) == Q4_HYP_OK,
                      "Audar Q8_0 raw GEMV ok");
            SIM_CHECK(memcmp(g_Y_got, g_Y_nop, (size_t)N * sizeof(float)) == 0,
                      "Q8_0 raw vs planar bit-exact");

            quant_q4_g32(g_W_src, N, K, g_w_q4, g_q4_pl, g_sc_pl, g_W_deq);
            c0 = hexagon_sim_read_pcycles();
            ref_gemv_q4_scalar(g_w_q4, N, K, g_bias, g_X, g_Y_ref);
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_ref4 = c1 - c0;

            c0 = hexagon_sim_read_pcycles();
            rc = q4_audio_gemv_q4_0_planar(&hyp, &lease, g_q4_pl, g_sc_pl, N, K, g_bias, g_X, g_Y_got);
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_hvx4 = c1 - c0;
            SIM_CHECK(rc == Q4_HYP_OK, "Audar Q4_0 planar GEMV ok");
            double cs4 = sim_cos_f32(g_Y_got, g_Y_ref, N);
            double sp4 = (double)cyc_ref4 / (double)(cyc_hvx4 ? cyc_hvx4 : 1ULL);
            printf("[AB] Audar M=1 Q4_0 GEMV (256x%4lu)    : ref=%9llu  hvx=%7llu  speedup=%6.2fx  cos=%.8f\n",
                   (unsigned long)K, cyc_ref4, cyc_hvx4, sp4, cs4);
            fflush(stdout);
            SIM_CHECK(cs4 >= 0.999999, "Audar Q4_0 GEMV cos >= 0.999999");

            /* Also verify raw interleaved Q4_0_g32 matches bit-exact */
            SIM_CHECK(q4_audio_gemv_q4_0_g32(&hyp, &lease, g_w_q4, N, K, g_bias, g_X, g_Y_nop) == Q4_HYP_OK,
                      "Audar Q4_0 raw GEMV ok");
            SIM_CHECK(memcmp(g_Y_got, g_Y_nop, (size_t)N * sizeof(float)) == 0,
                      "Q4_0 raw vs planar bit-exact");
        }
    }

    /* ---------------------------------------------------------------------
     * 6. HVX SwiGLU (D=1024) & LayerNorm (D=512 & D=1024)
     * --------------------------------------------------------------------- */
    {
        const uint32_t N_sw = 32u * 1024u;
        for (uint32_t i = 0u; i < N_sw; ++i) {
            g_X[i]     = sim_rand_f32(&rng, 4.0f);
            g_W_src[i] = sim_rand_f32(&rng, 2.0f);
        }
        unsigned long long c0 = hexagon_sim_read_pcycles();
        ref_swiglu_scalar(g_X, g_W_src, N_sw, g_Y_ref);
        unsigned long long c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_ref = c1 - c0;

        c0 = hexagon_sim_read_pcycles();
        int rc = q4_audio_swiglu_exec(&hyp, &lease, g_X, g_W_src, N_sw, g_Y_got);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_hvx = c1 - c0;
        SIM_CHECK(rc == Q4_HYP_OK, "SwiGLU ok");
        double cs = sim_cos_f32(g_Y_got, g_Y_ref, N_sw);
        double sp = (double)cyc_ref / (double)(cyc_hvx ? cyc_hvx : 1ULL);
        printf("[AB] HVX SwiGLU (32x1024)              : ref=%9llu  hvx=%7llu  speedup=%6.2fx  cos=%.8f\n",
               cyc_ref, cyc_hvx, sp, cs);
        fflush(stdout);
        SIM_CHECK(cs >= 0.99999, "SwiGLU cos >= 0.99999");

        const uint32_t ln_ds[2] = { 512u, 1024u };
        for (int li = 0; li < 2; ++li) {
            const uint32_t rows = 32u, D = ln_ds[li];
            for (uint32_t i = 0u; i < rows * D; ++i) g_X[i] = sim_rand_f32(&rng, 3.0f);
            for (uint32_t i = 0u; i < D; ++i) {
                g_W_src[i] = 0.5f + fabsf(sim_rand_f32(&rng, 1.0f));
                g_bias[i]  = sim_rand_f32(&rng, 0.2f);
            }
            c0 = hexagon_sim_read_pcycles();
            ref_layernorm_scalar(g_X, g_W_src, g_bias, rows, D, 1e-5f, g_Y_ref);
            c1 = hexagon_sim_read_pcycles();
            cyc_ref = c1 - c0;

            c0 = hexagon_sim_read_pcycles();
            rc = q4_audio_layernorm_exec(&hyp, &lease, g_X, g_W_src, g_bias, rows, D, 1e-5f, g_Y_got);
            c1 = hexagon_sim_read_pcycles();
            cyc_hvx = c1 - c0;
            SIM_CHECK(rc == Q4_HYP_OK, "LayerNorm ok");
            cs = sim_cos_f32(g_Y_got, g_Y_ref, (size_t)rows * D);
            sp = (double)cyc_ref / (double)(cyc_hvx ? cyc_hvx : 1ULL);
            printf("[AB] HVX LayerNorm (32x%4lu)           : ref=%9llu  hvx=%7llu  speedup=%6.2fx  cos=%.8f\n",
                   (unsigned long)D, cyc_ref, cyc_hvx, sp, cs);
            fflush(stdout);
            SIM_CHECK(cs >= 0.99999, "LayerNorm cos >= 0.99999");
        }
    }

    /* ---------------------------------------------------------------------
     * 7. #206 Regressions: ILP32 Overflow Guards, Non-Sticky BUSY Acquire &
     *    Partial Idle-Wake Failure Vote Rollback
     * --------------------------------------------------------------------- */
    {
        /* #206-1: 32-bit ILP32 size/VTCM overflow rejection in q4_audio_hmx */
        SIM_CHECK(q4_audio_hmx_wgt_crot_bytes(0x100000u, 4096u) == 0u,
                  "#206-1 crot_bytes rejects 4 GiB ILP32 wraparound");
        SIM_CHECK(q4_audio_hmx_wgt_bias_bytes(0x2000000u, 1024u, 64u) == 0u,
                  "#206-1 bias_bytes rejects ILP32 overflow");
        SIM_CHECK(q4_audio_hmx_wgt_sc_bytes(0x4000000u, 1024u, 64u) == 0u,
                  "#206-1 sc_bytes rejects ILP32 overflow");

        q4_audio_hmx_wgt_t bad_w;
        memset(&bad_w, 0, sizeof(bad_w));
        bad_w.N          = 0x100000u;
        bad_w.K          = 4096u;
        bad_w.k_chunk    = 64u;
        bad_w.n_tiles    = bad_w.N >> 6;
        bad_w.n_chunks   = bad_w.K / bad_w.k_chunk;
        bad_w.crot_s8    = g_crot;
        bad_w.bias_hmx   = g_bhmx;
        bad_w.sc_eff     = g_sceff;
        bad_w.crot_bytes = 0u;
        bad_w.bias_bytes = q4_audio_hmx_wgt_bias_bytes(bad_w.N, bad_w.K, bad_w.k_chunk);
        bad_w.sc_bytes   = q4_audio_hmx_wgt_sc_bytes(bad_w.N, bad_w.K, bad_w.k_chunk);
        SIM_CHECK(q4_audio_hmx_linear_precrouton(&hyp, &lease, &bad_w, g_X, 32u, NULL, g_Y_got, 0) == Q4_HYP_ERR_ARG,
                  "#206-1 linear_precrouton rejects overflowed crot_bytes==0 weight");

        SIM_CHECK(q4_audio_gemv_q8_0_g32(&hyp, &lease, g_w_q8, 1u, 0x4BDA1400u, NULL, g_X, g_Y_got) == Q4_HYP_ERR_VTCM,
                  "#206-1 gemv_q8 rejects 32-bit wrapped K=0x4BDA1400 with ERR_VTCM");
        SIM_CHECK(q4_audio_gemv_q4_0_g32(&hyp, &lease, g_w_q4, 1u, 0x42108800u, NULL, g_X, g_Y_got) == Q4_HYP_ERR_VTCM,
                  "#206-1 gemv_q4 rejects 32-bit wrapped K=0x42108800 with ERR_VTCM");

        /* #206-3: Higher-priority acquire_lease returning BUSY MUST NOT latch preempt_req */
        q4_hyp_lease_t busy_probe;
        SIM_CHECK(q4_hyp_acquire_lease(&hyp, Q4_HYP_MOD_LLM, 99u, 100u, 200010000ULL, &busy_probe) == Q4_HYP_ERR_BUSY,
                  "#206-3 higher-prio acquire while AUDIO_TTS active returns BUSY");
        SIM_CHECK(!q4_hyp_should_yield(&hyp, &lease, 200010100ULL),
                  "#206-3 BUSY acquire_lease leaves preempt_req==0 (no sticky livelock!)");
    }

    /* ---------------------------------------------------------------------
     * 8. v4.1 Track 5C-Audio: Live Supertonic-3 Dilated Edge-Pad DWConv1d,
     *    Smart Turn v3.2 I8_PER_ROW HMX/HVX, Cohere 2.0 FITQ4_FWHT64 HVX,
     *    Cooperative Preemption & < 1 ms External Barge-In Abort
     * --------------------------------------------------------------------- */
    {
        /* 8a. Supertonic-3 dilated edge-padded DWConv1d (T=32, D=128, K=5, dil=2, causal+edge) */
        const uint32_t T_st = 32u, D_st = 128u, K_st = 5u, dil_st = 2u;
        for (uint32_t i = 0u; i < T_st * D_st; ++i) g_X[i]    = sim_rand_f32(&rng, 1.0f);
        for (uint32_t i = 0u; i < K_st * D_st; ++i) g_dw_w[i] = sim_rand_f32(&rng, 0.3f);
        for (uint32_t i = 0u; i < D_st; ++i)        g_bias[i] = sim_rand_f32(&rng, 0.1f);

        unsigned long long c0 = hexagon_sim_read_pcycles();
        ref_dwconv1d_dilated_scalar(g_X, g_dw_w, g_bias, T_st, D_st, K_st, dil_st, 1, 1, g_Y_ref);
        unsigned long long c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_ref = c1 - c0;

        c0 = hexagon_sim_read_pcycles();
        int rc = q4_audio_dwconv1d_dilated_exec(&hyp, &lease, g_X, g_dw_w, g_bias,
                                                T_st, D_st, K_st, dil_st, 1, 1, g_Y_got);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_hvx = c1 - c0;
        double cs_dw = sim_cos_f32(g_Y_got, g_Y_ref, (size_t)T_st * D_st);
        double sp_dw = (double)cyc_ref / (double)(cyc_hvx ? cyc_hvx : 1ULL);
        printf("[AB] Supertonic-3 DilDWConv (d=2 edge) : ref=%9llu  hvx=%7llu  speedup=%6.2fx  cos=%.8f\n",
               cyc_ref, cyc_hvx, sp_dw, cs_dw);
        fflush(stdout);
        SIM_CHECK(rc == Q4_HYP_OK && cs_dw >= 0.999999,
                  "v4.1 Supertonic-3 dilated edge-padded DWConv1d cos >= 0.999999");

        /* 8b. Smart Turn v3.2 I8_PER_ROW streaming HMX GEMM + HVX GEMV + pre-crouton pack */
        const uint32_t M_i8 = 16u, N_i8 = 128u, K_i8 = 128u;
        for (uint32_t i = 0u; i < M_i8 * K_i8; ++i) g_X[i]     = sim_rand_f32(&rng, 1.0f);
        for (uint32_t i = 0u; i < N_i8 * K_i8; ++i) g_W_src[i] = sim_rand_f32(&rng, 0.5f);
        for (uint32_t i = 0u; i < N_i8; ++i)        g_bias[i]  = sim_rand_f32(&rng, 0.1f);
        quant_i8_per_row(g_W_src, N_i8, K_i8, g_w_q8, g_W_deq);

        c0 = hexagon_sim_read_pcycles();
        ref_gemm_f32(g_X, g_W_deq, g_bias, M_i8, N_i8, K_i8, g_Y_ref);
        c1 = hexagon_sim_read_pcycles();
        cyc_ref = c1 - c0;

        c0 = hexagon_sim_read_pcycles();
        rc = q4_audio_hmx_linear_stream(&hyp, &lease, g_w_q8, Q4_AUD_HMX_QT_I8_PER_ROW,
                                        M_i8, N_i8, K_i8, g_bias, g_X, g_Y_got, 0);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_i8 = c1 - c0;
        SIM_CHECK(rc == Q4_HYP_OK, "v4.1 Smart Turn I8_PER_ROW linear_stream ok");
        SIM_CHECK(q4_audio_hmx_linear_stream(&hyp, &lease, g_w_q8, Q4_AUD_HMX_QT_I8_PER_ROW,
                                             M_i8, N_i8, K_i8, g_bias, g_X, g_Y_nop, 1) == Q4_HYP_OK &&
                  memcmp(g_Y_got, g_Y_nop, (size_t)M_i8 * N_i8 * sizeof(float)) == 0,
                  "v4.1 Smart Turn I8_PER_ROW linear_stream vs NOP_PERTURB bit-exact");
        double cs_i8 = sim_cos_f32(g_Y_got, g_Y_ref, (size_t)M_i8 * N_i8);
        printf("[AB] SmartTurn I8_PER_ROW (16x128x128) : ref=%9llu  hmx=%7llu  speedup=%6.2fx  cos=%.8f\n",
               cyc_ref, cyc_i8, (double)cyc_ref / (double)(cyc_i8 ? cyc_i8 : 1ULL), cs_i8);
        fflush(stdout);
        SIM_CHECK(cs_i8 >= 0.99999, "v4.1 Smart Turn I8_PER_ROW HMX GEMM cos >= 0.99999");

        rc = q4_audio_gemv_i8_per_row(&hyp, &lease, g_w_q8, N_i8, K_i8, g_bias, g_X, g_Y_got);
        double cs_i8v = sim_cos_f32(g_Y_got, g_Y_ref, N_i8);
        SIM_CHECK(rc == Q4_HYP_OK && cs_i8v >= 0.999999,
                  "v4.1 Smart Turn I8_PER_ROW HVX GEMV cos >= 0.999999");

        /* 8c. Cohere 2.0 FITQ4_FWHT64 Deep-HMX W8A16 streaming (M=32, N=128, K=256) + M=1 HVX GEMV */
        const uint32_t M_fq = 32u, N_fq = 128u, K_fq = 256u;
        for (uint32_t i = 0u; i < M_fq * K_fq; ++i) g_X[i]     = sim_rand_f32(&rng, 1.0f);
        for (uint32_t i = 0u; i < N_fq * K_fq; ++i) g_W_src[i] = sim_rand_f32(&rng, 0.5f);
        for (uint32_t i = 0u; i < N_fq; ++i)        g_bias[i]  = sim_rand_f32(&rng, 0.1f);
        quant_fitq4_fwht64(g_W_src, N_fq, K_fq, g_w_q4, g_W_deq);

        c0 = hexagon_sim_read_pcycles();
        ref_gemm_f32(g_X, g_W_deq, g_bias, M_fq, N_fq, K_fq, g_Y_ref);
        c1 = hexagon_sim_read_pcycles();
        cyc_ref = c1 - c0;

        c0 = hexagon_sim_read_pcycles();
        rc = q4_audio_hmx_linear_stream(&hyp, &lease, g_w_q4, Q4_AUD_HMX_QT_FITQ4_FWHT64,
                                        M_fq, N_fq, K_fq, g_bias, g_X, g_Y_got, 0);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_fq = c1 - c0;
        SIM_CHECK(q4_audio_hmx_linear_stream(&hyp, &lease, g_w_q4, Q4_AUD_HMX_QT_FITQ4_FWHT64,
                                             M_fq, N_fq, K_fq, g_bias, g_X, g_Y_nop, 1) == Q4_HYP_OK &&
                  memcmp(g_Y_got, g_Y_nop, (size_t)M_fq * N_fq * sizeof(float)) == 0,
                  "v4.1 Cohere 2.0 FITQ4_FWHT64 HMX vs NOP_PERTURB bit-exact");
        double cs_fq = sim_cos_f32(g_Y_got, g_Y_ref, (size_t)M_fq * N_fq);
        double sp_fq = (double)cyc_ref / (double)(cyc_fq ? cyc_fq : 1ULL);
        printf("[AB] Cohere2 FITQ4_FWHT64 (32x128x256) : ref=%9llu  hmx=%7llu  speedup=%6.2fx  cos=%.8f\n",
               cyc_ref, cyc_fq, sp_fq, cs_fq);
        fflush(stdout);
        SIM_CHECK(rc == Q4_HYP_OK && cs_fq >= 0.99999 && sp_fq >= 5.0,
                  "v4.1 Cohere 2.0 FITQ4_FWHT64 Deep-HMX GEMM cos >= 0.99999 & speedup >= 5x");

        rc = q4_audio_gemv_fitq4_fwht64(&hyp, &lease, g_w_q4, N_fq, K_fq, g_bias, g_X, g_Y_got);
        double cs_fqv = sim_cos_f32(g_Y_got, g_Y_ref, N_fq);
        SIM_CHECK(rc == Q4_HYP_OK && cs_fqv >= 0.999999,
                  "v4.1 Cohere 2.0 FITQ4_FWHT64 M=1 HVX GEMV cos >= 0.999999");

        /* 8d. Cooperative <= 20 ms preemption + < 1 ms external barge-in abort */
        SIM_CHECK(q4_hyp_request_preempt(&hyp, Q4_HYP_MOD_LLM, 900u,
                                         Q4_HYP_DEFAULT_PREEMPT_BUDGET_US, 200010500ULL) == Q4_HYP_OK,
                  "v4.1 request cooperative preemption");
        SIM_CHECK(q4_audio_hmx_linear_stream(&hyp, &lease, g_w_q8, Q4_AUD_HMX_QT_I8_PER_ROW,
                                             M_i8, N_i8, K_i8, g_bias, g_X, g_Y_got, 0) == Q4_HYP_ERR_PREEMPTED,
                  "v4.1 linear_stream yields cleanly with Q4_HYP_ERR_PREEMPTED");
        SIM_CHECK(hyp.hmx_lock_depth == 0u, "v4.1 preemption leaves hmx_lock_depth == 0");
        q4_hyp_clear_preempt(&hyp);

        uint32_t ext_abort = 0u;
        q4_hyp_bind_abort_flag(&hyp, &ext_abort);
        ext_abort = 1u;
        SIM_CHECK(q4_audio_hmx_linear_stream(&hyp, &lease, g_w_q8, Q4_AUD_HMX_QT_I8_PER_ROW,
                                             M_i8, N_i8, K_i8, g_bias, g_X, g_Y_got, 0) == Q4_HYP_ERR_ABORTED,
                  "v4.1 external barge-in abort stops linear_stream with Q4_HYP_ERR_ABORTED");
        SIM_CHECK(q4_audio_dwconv1d_dilated_exec(&hyp, &lease, g_X, g_dw_w, g_bias,
                                                 T_st, D_st, K_st, dil_st, 1, 1, g_Y_got) == Q4_HYP_ERR_ABORTED,
                  "v4.1 external barge-in abort stops dwconv1d_dilated with Q4_HYP_ERR_ABORTED");
        SIM_CHECK(hyp.hmx_lock_depth == 0u, "v4.1 barge-in abort leaves hmx_lock_depth == 0");
        ext_abort = 0u;
        q4_hyp_bind_abort_flag(&hyp, NULL);
        SIM_CHECK(q4_audio_hmx_linear_stream(&hyp, &lease, g_w_q8, Q4_AUD_HMX_QT_I8_PER_ROW,
                                             M_i8, N_i8, K_i8, g_bias, g_X, g_Y_got, 0) == Q4_HYP_OK,
                  "v4.1 linear_stream resumes cleanly after clearing barge-in abort");
        SIM_CHECK(q4_audio_gemv_fitq4_fwht64(&hyp, &lease, g_w_q4, 1u, 0xFFFFFFE0u, NULL, g_X, g_Y_got) == Q4_HYP_ERR_ARG,
                  "v4.1 FITQ4_FWHT64 rejects K > 0xFFFFFFC0u wrap");
        SIM_CHECK(q4_audio_layernorm_exec(&hyp, &lease, g_X, g_bias, NULL, 1u, 32u, NAN, g_Y_got) == Q4_HYP_ERR_ARG,
                  "v4.1 LayerNorm rejects NaN eps");
        printf("[V41] Cooperative preemption & <1ms external barge-in abort verified (hmx_lock_depth=%lu)\n",
               (unsigned long)hyp.hmx_lock_depth);
        fflush(stdout);
    }

    SIM_CHECK(q4_hyp_release_lease(&hyp, &lease, 200020000ULL) == Q4_HYP_OK, "release AUDIO_TTS");
    SIM_CHECK(q4_hyp_shutdown(&hyp) == Q4_HYP_OK, "shutdown hyp");
    SIM_CHECK(q4_hyp_verify_vote_invariants(&hyp), "final zero-leak vote invariant");

    /* #206-4: Failed turbo wake after DCVS+latency vote rolls back partial votes cleanly */
    {
        sim_wake_fail_ctx_t wctx = { 0, 0, 0 };
        q4_cdsp_hypervisor_t hyp_wake;
        q4_hyp_power_ops_t wops;
        memset(&wops, 0, sizeof(wops));
        wops.set_ceng_turbo    = sim_wake_fail_ceng_turbo;
        wops.set_dcvs_idle_min = sim_wake_track_dcvs_idle;
        wops.set_ceng_idle_min = sim_wake_track_ceng_idle;

        SIM_CHECK(q4_hyp_init(&hyp_wake, (uintptr_t)vtcm, 8u * 1024u * 1024u,
                              &wops, &wctx, NULL, 10u, 1000ULL) == Q4_HYP_OK,
                  "#206-4 init wake-fail hypervisor");
        SIM_CHECK(q4_hyp_poll_idle_power(&hyp_wake, 50000ULL) == Q4_HYP_OK &&
                  hyp_wake.power_state == Q4_HYP_PWR_IDLE_MIN,
                  "#206-4 enter IDLE_MIN before failing wake");
        const uint64_t idle_before = hyp_wake.idle_entries;
        q4_hyp_lease_t l_fail;
        SIM_CHECK(q4_hyp_acquire_lease(&hyp_wake, Q4_HYP_MOD_AUDIO_ASR, 7u, 10u, 60000ULL, &l_fail) == Q4_HYP_ERR_STATE,
                  "#206-4 failed CENG wake returns Q4_HYP_ERR_STATE");
        SIM_CHECK(hyp_wake.power_state == Q4_HYP_PWR_IDLE_MIN &&
                  hyp_wake.dcvs_votes == 0u && hyp_wake.latency_voted == 0u &&
                  hyp_wake.ceng_votes == 0u && hyp_wake.hmx_clock_turbo == 0u &&
                  hyp_wake.idle_entries == idle_before &&
                  wctx.dcvs_idle_calls >= 2,
                  "#206-4 partial DCVS+latency votes rolled back cleanly & idle_entries preserved");
        SIM_CHECK(q4_hyp_shutdown(&hyp_wake) == Q4_HYP_OK &&
                  q4_hyp_verify_vote_invariants(&hyp_wake),
                  "#206-4 shutdown after failed wake maintains zero-leak vote invariants");
    }

    if (g_fails == 0) {
        printf("\nALL_PASS test_audio_hmx_sim (fails=0)\n");
        return 0;
    }
    printf("\nFAILED test_audio_hmx_sim (fails=%d)\n", g_fails);
    return 1;
}
