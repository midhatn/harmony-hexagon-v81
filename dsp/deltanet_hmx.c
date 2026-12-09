/* deltanet_hmx.c - Exact Gated DeltaNet (30 linear-attention layers, 32x128x128 state):
 *   - 8-thread parallel exact FP32 recurrent step (decode K=1 & verify K=2..8)
 *   - Chunk-parallel WY formulation (BT=32) for prefill (batch_k >= 16, USE_HMX)
 *     with FP32 inter-chunk S_mat accumulation (zero long-context decay drift!)
 *   - Non-mutating verify replay (Q4_STEP_FLAG_VERIFY_NOMUT + q4_deltanet_commit)
 *   - Exact 0-byte-diff state checkpoint/restore & FNV-1a 64-bit state hash
 *
 * Math invariants (docs/QWEN4_MATH_SPEC.md Section 5):
 *   - ssm_beta_alpha[2048, 64]: rows [0:32] = beta, rows [32:64] = alpha
 *   - ssm_a is pre-negated when Q4_MODEL_FLAG_SSM_A_NEGATED is set (GGUF default)
 *   - Head pairing: grouped (vh >> 1) if Q4_MODEL_FLAG_GDN_PAIR_GROUPED, else tiled (vh & 15)
 *   - q and k get L2 norm (eps=1e-6); v is NOT normalized
 *   - Output o = (S_updated^T q) * rsqrt(128), then rms_norm(o, ssm_norm, 128, 1e-6) * sigmoid(z)
 *   - conv_hist is stored time-major [30, 3, 8192] FP32 (slot 0 oldest t-3, slot 2 newest t-1)
 */
#include "q4_dsp_internal.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

static inline float dn_sigmoid(float x) {
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    float e = expf(x);
    return e / (1.0f + e);
}

static inline float dn_silu(float x) {
    return x * dn_sigmoid(x);
}

static inline float dn_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

/* =========================================================================
 * Checkpoint Save / Restore / FNV-1a 64-bit Hash (0-byte-diff rollback!)
 * ========================================================================= */

static size_t q4_gdn_ssm_bytes(const q4_state_desc_t *st) {
    size_t el = (st && st->gdn_state_dtype == 1u) ? 2u : 4u;
    return (size_t)Q4_GDN_LAYERS * Q4_GDN_HEADS_V * Q4_GDN_HEAD_DIM * Q4_GDN_HEAD_DIM * el;
}

static size_t q4_gdn_conv_bytes(void) {
    return (size_t)Q4_GDN_LAYERS * (Q4_GDN_CONV_KERNEL - 1u) * Q4_GDN_QKV_DIM * sizeof(float);
}

static size_t q4_ple_conv_bytes(void) {
    return (size_t)Q4_PLE_CONV_HIST * Q4_GDN_QKV_DIM * sizeof(float);
}

int q4_deltanet_state_save(const q4_state_desc_t *st, void *ckpt_dst) {
    if (!st || !ckpt_dst) return Q4_ERR_INVALID_ARG;
    uint8_t *dst = (uint8_t *)ckpt_dst;
    size_t ssm_b  = q4_gdn_ssm_bytes(st);
    size_t conv_b = q4_gdn_conv_bytes();
    size_t ple_b  = q4_ple_conv_bytes();
    if (st->gdn_s_vaddr) {
        memcpy(dst, (const void *)(uintptr_t)st->gdn_s_vaddr, ssm_b);
        dst += ssm_b;
    }
    if (st->gdn_conv_vaddr) {
        memcpy(dst, (const void *)(uintptr_t)st->gdn_conv_vaddr, conv_b);
        dst += conv_b;
    }
    if (st->ple_conv_hist_vaddr) {
        memcpy(dst, (const void *)(uintptr_t)st->ple_conv_hist_vaddr, ple_b);
        dst += ple_b;
    }
    memcpy(dst, &st->seq_len, sizeof(uint32_t));
    return Q4_OK;
}

int q4_deltanet_state_restore(q4_state_desc_t *st, const void *ckpt_src) {
    if (!st || !ckpt_src) return Q4_ERR_INVALID_ARG;
    const uint8_t *src = (const uint8_t *)ckpt_src;
    size_t ssm_b  = q4_gdn_ssm_bytes(st);
    size_t conv_b = q4_gdn_conv_bytes();
    size_t ple_b  = q4_ple_conv_bytes();
    if (st->gdn_s_vaddr) {
        memcpy((void *)(uintptr_t)st->gdn_s_vaddr, src, ssm_b);
        src += ssm_b;
    }
    if (st->gdn_conv_vaddr) {
        memcpy((void *)(uintptr_t)st->gdn_conv_vaddr, src, conv_b);
        src += conv_b;
    }
    if (st->ple_conv_hist_vaddr) {
        memcpy((void *)(uintptr_t)st->ple_conv_hist_vaddr, src, ple_b);
        src += ple_b;
    }
    memcpy(&st->seq_len, src, sizeof(uint32_t));
    st->pending_verify_k = 0u;
    return Q4_OK;
}

static uint64_t fnv1a_update(uint64_t h, const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t q4_deltanet_state_hash(const q4_state_desc_t *st) {
    uint64_t h = 14695981039346656037ULL;
    if (!st) return h;
    if (st->gdn_s_vaddr) {
        h = fnv1a_update(h, (const uint8_t *)(uintptr_t)st->gdn_s_vaddr, q4_gdn_ssm_bytes(st));
    }
    if (st->gdn_conv_vaddr) {
        h = fnv1a_update(h, (const uint8_t *)(uintptr_t)st->gdn_conv_vaddr, q4_gdn_conv_bytes());
    }
    if (st->ple_conv_hist_vaddr) {
        h = fnv1a_update(h, (const uint8_t *)(uintptr_t)st->ple_conv_hist_vaddr, q4_ple_conv_bytes());
    }
    return h;
}

/* =========================================================================
 * Helper: load/store head state S[128, 128] (supports F32 default & F16)
 * ========================================================================= */
static void dn_load_head_s(const q4_state_desc_t *st, uint32_t gslot, uint32_t vh, float *dst) {
    const size_t head_elems = 128u * 128u;
    const size_t idx = ((size_t)gslot * Q4_GDN_HEADS_V + vh) * head_elems;
    if (st->gdn_state_dtype == 1u) {
        const uint16_t *p = (const uint16_t *)(uintptr_t)st->gdn_s_vaddr + idx;
        for (size_t i = 0; i < head_elems; i++) dst[i] = q4_f16_to_f32_bits(p[i]);
    } else {
        const float *p = (const float *)(uintptr_t)st->gdn_s_vaddr + idx;
        memcpy(dst, p, head_elems * sizeof(float));
    }
}

static void dn_store_head_s(const q4_state_desc_t *st, uint32_t gslot, uint32_t vh, const float *src) {
    const size_t head_elems = 128u * 128u;
    const size_t idx = ((size_t)gslot * Q4_GDN_HEADS_V + vh) * head_elems;
    if (st->gdn_state_dtype == 1u) {
        uint16_t *p = (uint16_t *)(uintptr_t)st->gdn_s_vaddr + idx;
        for (size_t i = 0; i < head_elems; i++) p[i] = q4_f32_to_f16_bits(src[i]);
    } else {
        float *p = (float *)(uintptr_t)st->gdn_s_vaddr + idx;
        memcpy(p, src, head_elems * sizeof(float));
    }
}

static void dn_commit_conv_hist(float *chist, const float *qkv, uint32_t n_keep) {
    const uint32_t C = Q4_GDN_QKV_DIM; /* 8192 */
    if (!chist || !qkv || n_keep == 0u) return;
    if (n_keep >= 3u) {
        memcpy(chist, qkv + (size_t)(n_keep - 3u) * C, (size_t)3u * C * sizeof(float));
    } else {
        uint32_t keep = 3u - n_keep;
        memmove(chist, chist + (size_t)n_keep * C, (size_t)keep * C * sizeof(float));
        memcpy(chist + (size_t)keep * C, qkv, (size_t)n_keep * C * sizeof(float));
    }
}

/* =========================================================================
 * Parallel Per-Head Recurrence (Exact) & WY Chunk-Parallel Solver (BT=32)
 * ========================================================================= */

typedef struct {
    q4_engine_ctx_t *ctx;
    uint32_t         gslot;
    uint32_t         batch_k;
    const float     *h_norm;   /* [K, 8192]: q[0:2048], k[2048:4096], v[4096:8192] */
    const float     *gate_log; /* [K, 32] log decay (<= 0) */
    const float     *g_exp;    /* [K, 32] exp(gate_log) */
    const float     *beta;     /* [K, 32] sigmoid(b) */
    float           *o_out;    /* [K, 4096] unnormalized output */
    int              grouped;
    int              nomut;
    int              use_wy;
    int              use_ref;
    float           *s_tmp_pool; /* [nw, 128*128] scratch for nomut / f16 state */
    float           *wy_pool;    /* [nw, 14336] heap scratch for WY chunk solver (56 KiB/worker) */
} dn_rec_job_t;

static void dn_head_step_f32(float *S, const float *q, const float *k, const float *v,
                             float g, float beta, float *o, int use_ref) {
    const float scale = 0.08838834764831845f; /* 1 / sqrt(128) */
    float kv[128] __attribute__((aligned(128)));
    float delta[128] __attribute__((aligned(128)));
#ifdef __hexagon__
    if (!use_ref && ((uintptr_t)S & 127u) == 0u &&
        (o == NULL || ((uintptr_t)o & 127u) == 0u)) {
        /* 0-ULP C-exact resident-HVX pass 1 + pass 2 (exact FP32 state #113!). */
        q4_hvx_gdn_kv_f32_v81(S, k, kv);
        for (uint32_t c = 0u; c < 128u; c++) {
            delta[c] = (v[c] - g * kv[c]) * beta;
        }
        q4_hvx_gdn_state_step_f32_v81(S, q, k, delta, g, o);
        return;
    }
#endif
    float o_acc[128] __attribute__((aligned(128)));
    memset(kv, 0, sizeof(kv));

    /* kv[col] = sum_r S[r, col] * k[r] */
    for (uint32_t r = 0u; r < 128u; r++) {
        float kr = k[r];
        const float *sr = S + (size_t)r * 128u;
        for (uint32_t c = 0u; c < 128u; c++) kv[c] += sr[c] * kr;
    }

    for (uint32_t c = 0u; c < 128u; c++) {
        delta[c] = (v[c] - g * kv[c]) * beta;
        o_acc[c] = 0.0f;
    }

    /* S[r, col] = g * S[r, col] + k[r] * delta[col]; o[col] += S[r, col] * q[r] */
    for (uint32_t r = 0u; r < 128u; r++) {
        float kr = k[r];
        float qr = q ? q[r] : 0.0f;
        float *sr = S + (size_t)r * 128u;
        for (uint32_t c = 0u; c < 128u; c++) {
            float sv = g * sr[c] + kr * delta[c];
            sr[c] = sv;
            o_acc[c] += sv * qr;
        }
    }
    if (o) {
        for (uint32_t c = 0u; c < 128u; c++) o[c] = o_acc[c] * scale;
    }
    (void)use_ref;
}

/* Exact algebraic WY chunked DeltaNet (BT <= 32) keeping S in FP32 across chunks!
 * Uses caller-supplied 14,336-float heap scratch (A+T+W+U+Vnew) to avoid 56 KiB worker stack! */
#define Q4_DN_WY_SCRATCH_FLOATS (32u * 32u * 2u + 32u * 128u * 3u)
static void dn_head_wy_chunk_f32(float *S, const float *h_norm,
                                 const float *gate_log, const float *beta,
                                 uint32_t t0, uint32_t bt, uint32_t qh, uint32_t vh,
                                 float *o_out, float *wy_scratch, int use_ref) {
    const float scale = 0.08838834764831845f;
    float G[32];
    float b_vec[32];
    float (*A)[32]     = (float (*)[32])wy_scratch;
    float (*T)[32]     = (float (*)[32])(wy_scratch + 32u * 32u);
    float (*W)[128]    = (float (*)[128])(wy_scratch + 32u * 32u * 2u);
    float (*U)[128]    = (float (*)[128])(wy_scratch + 32u * 32u * 2u + 32u * 128u);
    float (*Vnew)[128] = (float (*)[128])(wy_scratch + 32u * 32u * 2u + 32u * 128u * 2u);
#ifdef __hexagon__
    const int use_hvx = (!use_ref &&
                         ((((uintptr_t)S | (uintptr_t)h_norm | (uintptr_t)o_out |
                            (uintptr_t)wy_scratch) & 127u) == 0u));
    float tmp_128[128] __attribute__((aligned(128)));
#else
    (void)use_ref;
#endif

    float gsum = 0.0f;
    for (uint32_t i = 0u; i < bt; i++) {
        gsum += gate_log[(size_t)(t0 + i) * 32u + vh];
        G[i]     = gsum;
        b_vec[i] = beta[(size_t)(t0 + i) * 32u + vh];
    }

    /* Strict lower triangular A[i, j] = beta[i] * exp(G[i] - G[j]) * (k[i] . k[j]) */
    for (uint32_t i = 0u; i < bt; i++) {
        const float *ki = h_norm + (size_t)(t0 + i) * 8192u + 2048u + (size_t)qh * 128u;
        for (uint32_t j = 0u; j < bt; j++) {
            if (i > j) {
                const float *kj = h_norm + (size_t)(t0 + j) * 8192u + 2048u + (size_t)qh * 128u;
                float d = 0.0f;
#ifdef __hexagon__
                if (use_hvx) {
                    d = q4_hvx_dot_f32_f32_v81(ki, kj, 128u);
                } else
#endif
                {
                    for (uint32_t r = 0u; r < 128u; r++) d += ki[r] * kj[r];
                }
                A[i][j] = b_vec[i] * expf(G[i] - G[j]) * d;
            } else {
                A[i][j] = 0.0f;
            }
        }
    }

    /* Forward substitution: T = (I + A)^-1 (unit lower triangular) */
    for (uint32_t i = 0u; i < bt; i++) {
        for (uint32_t j = 0u; j < bt; j++) T[i][j] = (i == j) ? 1.0f : 0.0f;
        for (uint32_t j = 0u; j < i; j++) {
            float sum = 0.0f;
            for (uint32_t m = j; m < i; m++) sum += A[i][m] * T[m][j];
            T[i][j] = -sum;
        }
    }

    /* W = T @ (diag(beta * exp(G)) @ K), U = T @ (diag(beta) @ V) */
    for (uint32_t i = 0u; i < bt; i++) {
        memset(W[i], 0, 128u * sizeof(float));
        memset(U[i], 0, 128u * sizeof(float));
        for (uint32_t j = 0u; j <= i; j++) {
            float tij = T[i][j];
            float sw  = tij * b_vec[j] * expf(G[j]);
            float su  = tij * b_vec[j];
            const float *kj = h_norm + (size_t)(t0 + j) * 8192u + 2048u + (size_t)qh * 128u;
            const float *vj = h_norm + (size_t)(t0 + j) * 8192u + 4096u + (size_t)vh * 128u;
#ifdef __hexagon__
            if (use_hvx) {
                q4_hvx_vec_axpy_f32_v81(W[i], kj, sw, 128u);
                q4_hvx_vec_axpy_f32_v81(U[i], vj, su, 128u);
            } else
#endif
            {
                for (uint32_t d = 0u; d < 128u; d++) {
                    W[i][d] += sw * kj[d];
                    U[i][d] += su * vj[d];
                }
            }
        }
    }

    /* Vnew = U - W @ S_prev */
    for (uint32_t i = 0u; i < bt; i++) {
#ifdef __hexagon__
        if (use_hvx) {
            memcpy(Vnew[i], U[i], 128u * sizeof(float));
            q4_hvx_gdn_kv_f32_v81(S, W[i], tmp_128);
            q4_hvx_vec_axpy_f32_v81(Vnew[i], tmp_128, -1.0f, 128u);
        } else
#endif
        {
            for (uint32_t c = 0u; c < 128u; c++) Vnew[i][c] = U[i][c];
            for (uint32_t r = 0u; r < 128u; r++) {
                float wir = W[i][r];
                const float *sr = S + (size_t)r * 128u;
                for (uint32_t c = 0u; c < 128u; c++) Vnew[i][c] -= wir * sr[c];
            }
        }
    }

    /* O = ((diag(exp(G)) @ Q) @ S_prev + ((Q @ K^T) * M_causal_decay) @ Vnew) * rsqrt(128) */
    for (uint32_t i = 0u; i < bt; i++) {
        const float *qi = h_norm + (size_t)(t0 + i) * 8192u + (size_t)qh * 128u;
        float *oi = o_out + (size_t)(t0 + i) * 4096u + (size_t)vh * 128u;
        float egi = expf(G[i]);
#ifdef __hexagon__
        if (use_hvx) {
            q4_hvx_gdn_kv_f32_v81(S, qi, oi);
            const float eg_sc = egi * scale;
            for (uint32_t c = 0u; c < 128u; c++) oi[c] *= eg_sc;
            for (uint32_t j = 0u; j <= i; j++) {
                const float *kj = h_norm + (size_t)(t0 + j) * 8192u + 2048u + (size_t)qh * 128u;
                float qk = q4_hvx_dot_f32_f32_v81(qi, kj, 128u);
                float w = qk * expf(G[i] - G[j]) * scale;
                q4_hvx_vec_axpy_f32_v81(oi, Vnew[j], w, 128u);
            }
        } else
#endif
        {
            for (uint32_t c = 0u; c < 128u; c++) oi[c] = 0.0f;
            for (uint32_t r = 0u; r < 128u; r++) {
                float qsc = egi * qi[r];
                const float *sr = S + (size_t)r * 128u;
                for (uint32_t c = 0u; c < 128u; c++) oi[c] += qsc * sr[c];
            }
            for (uint32_t j = 0u; j <= i; j++) {
                const float *kj = h_norm + (size_t)(t0 + j) * 8192u + 2048u + (size_t)qh * 128u;
                float qk = 0.0f;
                for (uint32_t r = 0u; r < 128u; r++) qk += qi[r] * kj[r];
                float w = qk * expf(G[i] - G[j]);
                for (uint32_t c = 0u; c < 128u; c++) oi[c] += w * Vnew[j][c];
            }
            for (uint32_t c = 0u; c < 128u; c++) oi[c] *= scale;
        }
    }

    /* S_next = exp(G[bt-1]) * S_prev + (diag(exp(G[bt-1] - G)) @ K)^T @ Vnew */
    float g_end = G[bt - 1u];
    float decay_end = expf(g_end);
#ifdef __hexagon__
    if (use_hvx) {
        /* Step j=0 decays S and adds outer product in 1 pass; j=1..bt-1 adds with g=1.0f! */
        for (uint32_t j = 0u; j < bt; j++) {
            float wj = expf(g_end - G[j]);
            const float *kj = h_norm + (size_t)(t0 + j) * 8192u + 2048u + (size_t)qh * 128u;
            for (uint32_t c = 0u; c < 128u; c++) tmp_128[c] = wj * Vnew[j][c];
            q4_hvx_gdn_state_step_f32_v81(S, NULL, kj, tmp_128, (j == 0u) ? decay_end : 1.0f, NULL);
        }
    } else
#endif
    {
        for (size_t idx = 0; idx < 128u * 128u; idx++) S[idx] *= decay_end;
        for (uint32_t j = 0u; j < bt; j++) {
            float wj = expf(g_end - G[j]);
            const float *kj = h_norm + (size_t)(t0 + j) * 8192u + 2048u + (size_t)qh * 128u;
            for (uint32_t r = 0u; r < 128u; r++) {
                float kr = wj * kj[r];
                float *sr = S + (size_t)r * 128u;
                for (uint32_t c = 0u; c < 128u; c++) sr[c] += kr * Vnew[j][c];
            }
        }
    }
}

static void dn_rec_worker(void *arg, uint32_t wid, uint32_t nw) {
    const dn_rec_job_t *j = (const dn_rec_job_t *)arg;
    const uint32_t per = (Q4_GDN_HEADS_V + nw - 1u) / nw;
    const uint32_t h0 = wid * per;
    if (h0 >= Q4_GDN_HEADS_V) return;
    const uint32_t h1 = (h0 + per < Q4_GDN_HEADS_V) ? (h0 + per) : Q4_GDN_HEADS_V;
    const q4_state_desc_t *st = j->ctx->state;
    const int in_place = (!j->nomut && st->gdn_state_dtype == 0u);
    float *s_local = j->s_tmp_pool ? (j->s_tmp_pool + (size_t)wid * 128u * 128u) : NULL;

    for (uint32_t vh = h0; vh < h1; vh++) {
        uint32_t qh = j->grouped ? (vh >> 1) : (vh & 15u);
        float *S = NULL;
        if (in_place) {
            S = (float *)(uintptr_t)st->gdn_s_vaddr
                + ((size_t)j->gslot * Q4_GDN_HEADS_V + vh) * (128u * 128u);
#ifdef __hexagon__
            if (!j->use_ref && vh + 1u < h1) {
                q4_dma_l2fetch_1d(S + 128u * 128u, 65536u);
            }
#endif
        } else {
            S = s_local;
            dn_load_head_s(st, j->gslot, vh, S);
        }

        if (j->use_wy && j->wy_pool && j->batch_k >= 16u) {
            float *wy_s = j->wy_pool + (size_t)wid * Q4_DN_WY_SCRATCH_FLOATS;
            for (uint32_t t0 = 0u; t0 < j->batch_k; t0 += 32u) {
                uint32_t bt = (j->batch_k - t0 > 32u) ? 32u : (j->batch_k - t0);
                dn_head_wy_chunk_f32(S, j->h_norm, j->gate_log, j->beta,
                                     t0, bt, qh, vh, j->o_out, wy_s, j->use_ref);
            }
        } else {
            for (uint32_t t = 0u; t < j->batch_k; t++) {
                const float *ht = j->h_norm + (size_t)t * 8192u;
                const float *q  = ht + (size_t)qh * 128u;
                const float *k  = ht + 2048u + (size_t)qh * 128u;
                const float *v  = ht + 4096u + (size_t)vh * 128u;
                float *ot = j->o_out + (size_t)t * 4096u + (size_t)vh * 128u;
                dn_head_step_f32(S, q, k, v,
                                 j->g_exp[(size_t)t * 32u + vh],
                                 j->beta[(size_t)t * 32u + vh],
                                 ot, j->use_ref);
            }
        }

        if (!in_place && !j->nomut) {
            dn_store_head_s(st, j->gslot, vh, S);
        }
    }
}

#ifdef __hexagon__
/* 8-thread parallel VTCM wave worker (8 heads = 512 KiB resident in vtcm->gdn.s_tile!). */
typedef struct {
    float       *s_wave_vtcm; /* [8, 128, 128] 128B-aligned VTCM slot (512 KiB) */
    uint32_t     h_base;      /* 0, 8, 16, or 24 */
    uint32_t     batch_k;
    const float *h_norm;
    const float *g_exp;
    const float *beta;
    float       *o_out;
    int          grouped;
} dn_wave_job_t;

static void dn_rec_wave_worker(void *arg, uint32_t wid, uint32_t nw) {
    const dn_wave_job_t *j = (const dn_wave_job_t *)arg;
    for (uint32_t hi = wid; hi < 8u; hi += nw) {
        const uint32_t vh = j->h_base + hi;
        const uint32_t qh = j->grouped ? (vh >> 1) : (vh & 15u);
        float *S = j->s_wave_vtcm + (size_t)hi * (128u * 128u);
        for (uint32_t t = 0u; t < j->batch_k; t++) {
            const float *ht = j->h_norm + (size_t)t * 8192u;
            const float *q  = ht + (size_t)qh * 128u;
            const float *k  = ht + 2048u + (size_t)qh * 128u;
            const float *v  = ht + 4096u + (size_t)vh * 128u;
            float *ot       = j->o_out + (size_t)t * 4096u + (size_t)vh * 128u;
            dn_head_step_f32(S, q, k, v,
                             j->g_exp[(size_t)t * 32u + vh],
                             j->beta[(size_t)t * 32u + vh],
                             ot, 0);
        }
    }
}

/* 8-thread bit-exact parallel depthwise causal conv1d + SiLU (8192 channels). */
typedef struct {
    const float *chist;
    const float *qkv;
    const float *cw;
    float       *h;
    uint32_t     batch_k;
} dn_conv_job_t;

static void dn_conv_worker(void *arg, uint32_t wid, uint32_t nw) {
    const dn_conv_job_t *j = (const dn_conv_job_t *)arg;
    const uint32_t cpw = (8192u + nw - 1u) / nw;
    const uint32_t c0  = wid * cpw;
    if (c0 >= 8192u) return;
    const uint32_t c1  = (c0 + cpw < 8192u) ? (c0 + cpw) : 8192u;
    for (uint32_t t = 0u; t < j->batch_k; t++) {
        const float *t0 = (t >= 3u) ? (j->qkv + (size_t)(t - 3u) * 8192u) : (j->chist + (size_t)t * 8192u);
        const float *t1 = (t >= 2u) ? (j->qkv + (size_t)(t - 2u) * 8192u) : (j->chist + (size_t)(t + 1u) * 8192u);
        const float *t2 = (t >= 1u) ? (j->qkv + (size_t)(t - 1u) * 8192u) : (j->chist + (size_t)(t + 2u) * 8192u);
        const float *t3 = j->qkv + (size_t)t * 8192u;
        float *ht       = j->h   + (size_t)t * 8192u;
        for (uint32_t c = c0; c < c1; c++) {
            const float *wc = j->cw + (size_t)c * 4u;
            float sum = wc[0] * t0[c] + wc[1] * t1[c] + wc[2] * t2[c] + wc[3] * t3[c];
            ht[c] = dn_silu(sum);
        }
    }
}

/* 8-thread bit-exact parallel per-head gated RMSNorm (32 heads x 128). */
typedef struct {
    float       *o_buf;
    const float *z;
    const float *ssm_nw;
    uint32_t     batch_k;
    float        eps;
    int          np1;
    int          use_ref;
} dn_gnorm_job_t;

static void dn_gnorm_worker(void *arg, uint32_t wid, uint32_t nw) {
    const dn_gnorm_job_t *j = (const dn_gnorm_job_t *)arg;
    const uint32_t hpw = (32u + nw - 1u) / nw;
    const uint32_t h0  = wid * hpw;
    if (h0 >= 32u) return;
    const uint32_t h1  = (h0 + hpw < 32u) ? (h0 + hpw) : 32u;
    for (uint32_t t = 0u; t < j->batch_k; t++) {
        for (uint32_t vh = h0; vh < h1; vh++) {
            float *oh       = j->o_buf + (size_t)t * 4096u + (size_t)vh * 128u;
            const float *zh = j->z     + (size_t)t * 4096u + (size_t)vh * 128u;
            q4_rms_norm_f32(oh, oh, j->ssm_nw, 128u, j->eps, j->np1, j->use_ref);
            for (uint32_t d = 0u; d < 128u; d++) oh[d] *= dn_sigmoid(zh[d]);
        }
    }
}
#endif

/* =========================================================================
 * Gated DeltaNet Layer Forward
 * ========================================================================= */

int q4_deltanet_layer_forward(q4_engine_ctx_t *ctx, uint32_t layer_id,
                              const float *x_in, uint32_t batch_k,
                              uint32_t step_flags, float *y_out, q4_prof_t *prof) {
    if (!ctx || !ctx->state || layer_id >= Q4_TRUNK_LAYERS) return Q4_ERR_INVALID_ARG;
    int8_t gslot_i = ctx->gdn_slot[layer_id];
    if (gslot_i < 0) return Q4_ERR_INVALID_ARG;
    const uint32_t gslot = (uint32_t)gslot_i;
    if (!ctx->state->gdn_s_vaddr || !ctx->state->gdn_conv_vaddr) return Q4_ERR_NOT_INIT;

    const q4_tensor_view_t *w_qkvz = &ctx->layer_t[layer_id][Q4_TID_ATTN_QKV_GATE];
    const q4_tensor_view_t *w_qkv  = &ctx->layer_t[layer_id][Q4_TID_GDN_QKV];
    const q4_tensor_view_t *w_gate = &ctx->layer_t[layer_id][Q4_TID_GDN_GATE];
    const q4_tensor_view_t *w_ba   = &ctx->layer_t[layer_id][Q4_TID_SSM_BETA_ALPHA];
    const q4_tensor_view_t *w_beta = &ctx->layer_t[layer_id][Q4_TID_SSM_BETA];
    const q4_tensor_view_t *w_alp  = &ctx->layer_t[layer_id][Q4_TID_SSM_ALPHA];
    const q4_tensor_view_t *w_a    = &ctx->layer_t[layer_id][Q4_TID_SSM_A];
    const q4_tensor_view_t *w_dt   = &ctx->layer_t[layer_id][Q4_TID_SSM_DT_BIAS];
    const q4_tensor_view_t *w_conv = &ctx->layer_t[layer_id][Q4_TID_SSM_CONV1D];
    const q4_tensor_view_t *w_norm = &ctx->layer_t[layer_id][Q4_TID_SSM_NORM];
    const q4_tensor_view_t *w_out  = &ctx->layer_t[layer_id][Q4_TID_SSM_OUT];

    q4_dbg_emit(ctx, 0u, layer_id, "deltanet_in",
                x_in + (size_t)(batch_k - 1u) * Q4_HIDDEN_SIZE,
                Q4_HIDDEN_SIZE * sizeof(float));

    const int use_ref = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    const int nomut   = (step_flags & Q4_STEP_FLAG_VERIFY_NOMUT) ? 1 : 0;
    const float eps   = ctx->rm_hdr ? ctx->rm_hdr->rms_norm_eps : 1e-6f;
    const int a_neg   = (!ctx->rm_hdr || (ctx->rm_hdr->flags & Q4_MODEL_FLAG_SSM_A_NEGATED)) ? 1 : 0;
    const int grouped = (ctx->rm_hdr && (ctx->rm_hdr->flags & Q4_MODEL_FLAG_GDN_PAIR_GROUPED)) ? 1 : 0;

    /* 1. Input projections: qkv[K, 8192], z[K, 4096], ba[K, 64] */
    uint64_t c0 = q4_read_pcycles();
    float *qkv = ctx->buf_tmp_a; /* [K, 8192] */
    float *z   = ctx->buf_tmp_c; /* [K, 4096] */
    if (w_qkv->data && w_gate->data) {
        /* Arm 6: Share FWHT-64 rotation of x_in across GDN_QKV & GDN_GATE (30x fewer FWHT/tok!). */
        q4_linear_pair_shared_x(ctx, w_qkv, 8192u, qkv, 8192u,
                                w_gate, 4096u, z, 4096u, x_in, batch_k, step_flags);
    } else if (w_qkvz->data) {
        float *qkvz = ctx->buf_qkvz; /* [K, 12288] */
        q4_linear_f32(ctx, w_qkvz, x_in, batch_k, 0u, 12288u, step_flags, qkvz, 12288u);
        for (uint32_t t = 0u; t < batch_k; t++) {
            const float *src = qkvz + (size_t)t * 12288u;
            memcpy(qkv + (size_t)t * 8192u, src,         8192u * sizeof(float));
            memcpy(z   + (size_t)t * 4096u, src + 8192u, 4096u * sizeof(float));
        }
    } else {
        return Q4_ERR_NOT_INIT;
    }

    /* Reuse pre-allocated ctx->buf_gdn_gb (zero per-layer malloc/free on hot decode path!). */
    int gb_owned = 0;
    float *gb_alloc = (ctx->buf_gdn_gb && batch_k <= ctx->max_batch_k)
                    ? ctx->buf_gdn_gb : NULL;
    if (!gb_alloc) {
        gb_alloc = (float *)malloc((size_t)batch_k * 160u * sizeof(float));
        if (!gb_alloc) return Q4_ERR_INTERNAL;
        gb_owned = 1;
    }
    float *ba_buf   = gb_alloc;
    float *gate_log = ba_buf   + (size_t)batch_k * 64u;
    float *g_exp    = gate_log + (size_t)batch_k * 32u;
    float *beta_v   = g_exp    + (size_t)batch_k * 32u;
    if (w_beta->data && w_alp->data) {
        q4_linear_f32(ctx, w_beta, x_in, batch_k, 0u, 32u, step_flags, ba_buf, 64u);
        q4_linear_f32(ctx, w_alp,  x_in, batch_k, 0u, 32u, step_flags, ba_buf + 32u, 64u);
    } else if (w_ba->data) {
        q4_linear_f32(ctx, w_ba, x_in, batch_k, 0u, 64u, step_flags, ba_buf, 64u);
    } else {
        if (gb_owned) free(gb_alloc);
        return Q4_ERR_NOT_INIT;
    }
    if (prof) prof->gdn_proj_pcycles += q4_read_pcycles() - c0;

    /* 2. Decay gate & step size (rows [0:32] beta, rows [32:64] alpha!) */
    float ssm_a_v[32], ssm_dt_v[32];
    q4_tensor_load_f32(w_a,  ssm_a_v,  32u);
    q4_tensor_load_f32(w_dt, ssm_dt_v, 32u);
    for (uint32_t vh = 0u; vh < 32u; vh++) {
        if (!a_neg) ssm_a_v[vh] = -expf(ssm_a_v[vh]);
    }
    for (uint32_t t = 0u; t < batch_k; t++) {
        const float *bt = ba_buf + (size_t)t * 64u;
        const float *at = bt + 32u;
        for (uint32_t vh = 0u; vh < 32u; vh++) {
            float gl = ssm_a_v[vh] * dn_softplus(at[vh] + ssm_dt_v[vh]);
            gate_log[(size_t)t * 32u + vh] = gl;
            g_exp[(size_t)t * 32u + vh]    = expf(gl);
            beta_v[(size_t)t * 32u + vh]   = dn_sigmoid(bt[vh]);
        }
    }
    q4_dbg_emit(ctx, 0u, layer_id, "deltanet_beta",
                beta_v + (size_t)(batch_k - 1u) * 32u, 32u * sizeof(float));
    q4_dbg_emit(ctx, 0u, layer_id, "deltanet_gate",
                gate_log + (size_t)(batch_k - 1u) * 32u, 32u * sizeof(float));

    /* Arm 6: Pre-kick GDN state S wave 0 (512 KiB) uDMA so it overlaps conv1d + silu + L2 norm! */
    const int want_wy_early = (!use_ref && (step_flags & Q4_STEP_FLAG_USE_HMX) && batch_k >= 16u) ? 1 : 0;
    const uint32_t gbit_early = (gslot < 32u) ? (1u << gslot) : 0u;
    const size_t layer_s_bytes = (size_t)Q4_GDN_HEADS_V * 128u * 128u * sizeof(float); /* 2 MiB */
    uint8_t *layer_s_ptr = (uint8_t *)(uintptr_t)ctx->state->gdn_s_vaddr + (size_t)gslot * layer_s_bytes;
    int s_wave0_primed = 0;
#ifdef __hexagon__
    if (!use_ref && !want_wy_early && ctx->state->gdn_state_dtype == 0u) {
        q4_vtcm_arena_t *vtcm_e = q4_session_vtcm(ctx->sess);
        q4_dma_ctx_t    *dma_e  = q4_session_dma(ctx->sess);
        const uint32_t wb_e = 8u * 128u * 128u * (uint32_t)sizeof(float);
        if (vtcm_e && dma_e && dma_e->udma_enabled && vtcm_e->gdn.s_tile &&
            vtcm_e->gdn.s_tile_bytes >= 3u * wb_e &&
            ((uintptr_t)vtcm_e->gdn.s_tile & 127u) == 0u &&
            ((uintptr_t)layer_s_ptr & 63u) == 0u) {
            if (ctx->gdn_s_l2_dirty & gbit_early) {
                q4_dcache_flush_inv(layer_s_ptr, layer_s_bytes);
                ctx->gdn_s_l2_dirty &= ~gbit_early;
            }
            if (q4_dma_copy_async_1d(dma_e, 0u, vtcm_e->gdn.s_tile, layer_s_ptr, wb_e, 1) == Q4_OK) {
                s_wave0_primed = 1;
            }
        }
    }
#endif

    /* 3. Depthwise causal conv1d (kernel=4, dilation=1) + SiLU */
    c0 = q4_read_pcycles();
    float *chist = (float *)(uintptr_t)ctx->state->gdn_conv_vaddr
                   + (size_t)gslot * 3u * Q4_GDN_QKV_DIM;
    const float *cw = (w_conv->data && w_conv->qtype == Q4_QT_F32)
                    ? (const float *)w_conv->data : NULL;
    float *cw_alloc = NULL;
    if (!cw && w_conv->data) {
        cw_alloc = (float *)malloc(4u * Q4_GDN_QKV_DIM * sizeof(float));
        if (cw_alloc) {
            q4_tensor_load_f32(w_conv, cw_alloc, 4u * Q4_GDN_QKV_DIM);
            cw = cw_alloc;
        }
    }
    float *h = ctx->buf_tmp_b; /* [K, 8192] */
#ifdef __hexagon__
    if (!use_ref && cw && q4_session_n_workers(ctx->sess) > 1u) {
        dn_conv_job_t cj = { chist, qkv, cw, h, batch_k };
        q4_pool_dispatch(ctx->sess, dn_conv_worker, &cj);
    } else
#endif
    {
        for (uint32_t t = 0u; t < batch_k; t++) {
            const float *t0 = (t >= 3u) ? (qkv + (size_t)(t - 3u) * 8192u) : (chist + (size_t)t * 8192u);
            const float *t1 = (t >= 2u) ? (qkv + (size_t)(t - 2u) * 8192u) : (chist + (size_t)(t + 1u) * 8192u);
            const float *t2 = (t >= 1u) ? (qkv + (size_t)(t - 1u) * 8192u) : (chist + (size_t)(t + 2u) * 8192u);
            const float *t3 = qkv + (size_t)t * 8192u;
            float *ht = h + (size_t)t * 8192u;
            for (uint32_t c = 0u; c < 8192u; c++) {
                const float *wc = cw + (size_t)c * 4u;
                float sum = wc[0] * t0[c] + wc[1] * t1[c] + wc[2] * t2[c] + wc[3] * t3[c];
                ht[c] = dn_silu(sum);
            }
        }
    }
    free(cw_alloc);
    if (prof) prof->gdn_conv_pcycles += q4_read_pcycles() - c0;

    /* 4. Per-head L2 norm on q[0:2048] and k[2048:4096] ONLY (v is NOT normalized!) */
    c0 = q4_read_pcycles();
    for (uint32_t t = 0u; t < batch_k; t++) {
        float *ht = h + (size_t)t * 8192u;
        for (uint32_t qh = 0u; qh < 16u; qh++) {
            q4_l2_norm_f32(ht + (size_t)qh * 128u,         ht + (size_t)qh * 128u,         128u, eps);
            q4_l2_norm_f32(ht + 2048u + (size_t)qh * 128u, ht + 2048u + (size_t)qh * 128u, 128u, eps);
        }
    }
    if (prof) prof->gdn_norm_gate_pcycles += q4_read_pcycles() - c0;

    /* Save minimal shadow inputs if non-mutating verify! */
    if (nomut && ctx->shadow.gdn_qkv) {
        size_t qkv_off = (size_t)gslot * ctx->shadow.max_k * 8192u;
        size_t kv_off  = (size_t)gslot * ctx->shadow.max_k * 6144u;
        size_t gb_off  = (size_t)gslot * ctx->shadow.max_k * 64u;
        memcpy(ctx->shadow.gdn_qkv + qkv_off, qkv, (size_t)batch_k * 8192u * sizeof(float));
        for (uint32_t t = 0u; t < batch_k; t++) {
            memcpy(ctx->shadow.gdn_kv_norm + kv_off + (size_t)t * 6144u,
                   h + (size_t)t * 8192u + 2048u, 6144u * sizeof(float));
            memcpy(ctx->shadow.gdn_gb + gb_off + (size_t)t * 64u,
                   g_exp + (size_t)t * 32u, 32u * sizeof(float));
            memcpy(ctx->shadow.gdn_gb + gb_off + (size_t)t * 64u + 32u,
                   beta_v + (size_t)t * 32u, 32u * sizeof(float));
        }
    } else {
        dn_commit_conv_hist(chist, qkv, batch_k);
    }

    /* 5. Delta-rule recurrence across 32 value heads (parallel!) */
    c0 = q4_read_pcycles();
    float *o_buf = ctx->buf_qkvz; /* [K, 4096] (reuse buf_qkvz) */
    const uint32_t nw = q4_session_n_workers(ctx->sess);
    const int want_wy = want_wy_early;
    const uint32_t gbit = gbit_early;
    int did_vtcm_dma = 0;

#ifdef __hexagon__
    if (!use_ref && !want_wy && ctx->state->gdn_state_dtype == 0u) {
        q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
        q4_dma_ctx_t    *dma  = q4_session_dma(ctx->sess);
        const uint32_t wave_bytes = 8u * 128u * 128u * (uint32_t)sizeof(float); /* 512 KiB */
        if (vtcm && dma && dma->udma_enabled && vtcm->gdn.s_tile &&
            vtcm->gdn.s_tile_bytes >= 3u * wave_bytes &&
            ((uintptr_t)vtcm->gdn.s_tile & 127u) == 0u &&
            ((uintptr_t)layer_s_ptr & 63u) == 0u) {
            uint8_t *vslot[3] = {
                vtcm->gdn.s_tile,
                vtcm->gdn.s_tile + wave_bytes,
                vtcm->gdn.s_tile + 2u * wave_bytes
            };
            if (!s_wave0_primed) {
                if (ctx->gdn_s_l2_dirty & gbit) {
                    q4_dcache_flush_inv(layer_s_ptr, layer_s_bytes);
                    ctx->gdn_s_l2_dirty &= ~gbit;
                }
                (void)q4_dma_copy_async_1d(dma, 0u, vslot[0], layer_s_ptr, wave_bytes, 1);
            }
            for (uint32_t w = 0u; w < 4u; w++) {
                uint64_t dw0 = q4_read_pcycles();
                (void)q4_dma_wait_all(dma);
                if (prof) prof->dma_wait_pcycles += q4_read_pcycles() - dw0;

                const int do_wr = (w > 0u && !nomut);
                const int do_rd = (w + 1u < 4u);
                if (do_wr && do_rd) {
                    (void)q4_dma_copy_async_1d(dma, 0u,
                                               layer_s_ptr + (size_t)(w - 1u) * wave_bytes,
                                               vslot[(w - 1u) % 3u], wave_bytes, 1);
                    (void)q4_dma_link_1d(dma, 0u, 1u,
                                         vslot[(w + 1u) % 3u],
                                         layer_s_ptr + (size_t)(w + 1u) * wave_bytes,
                                         wave_bytes, 1);
                } else if (do_wr) {
                    (void)q4_dma_copy_async_1d(dma, 0u,
                                               layer_s_ptr + (size_t)(w - 1u) * wave_bytes,
                                               vslot[(w - 1u) % 3u], wave_bytes, 1);
                } else if (do_rd) {
                    (void)q4_dma_copy_async_1d(dma, 1u,
                                         vslot[(w + 1u) % 3u],
                                         layer_s_ptr + (size_t)(w + 1u) * wave_bytes,
                                         wave_bytes, 1);
                }

                dn_wave_job_t wj;
                wj.s_wave_vtcm = (float *)vslot[w % 3u];
                wj.h_base      = w * 8u;
                wj.batch_k     = batch_k;
                wj.h_norm      = h;
                wj.g_exp       = g_exp;
                wj.beta        = beta_v;
                wj.o_out       = o_buf;
                wj.grouped     = grouped;
                q4_pool_dispatch(ctx->sess, dn_rec_wave_worker, &wj);
            }
            if (!nomut) {
                uint64_t dw0 = q4_read_pcycles();
                (void)q4_dma_wait_all(dma);
                (void)q4_dma_copy_async_1d(dma, 0u,
                                           layer_s_ptr + 3u * (size_t)wave_bytes,
                                           vslot[3u % 3u], wave_bytes, 1);
                (void)q4_dma_wait_all(dma);
                if (prof) prof->dma_wait_pcycles += q4_read_pcycles() - dw0;
                ctx->gdn_s_dma_written |= gbit;
            }
            did_vtcm_dma = 1;
        }
    }
#endif

    if (!did_vtcm_dma) {
        if (ctx->state->gdn_state_dtype == 0u && (ctx->gdn_s_dma_written & gbit)) {
            q4_dcache_invalidate(layer_s_ptr, layer_s_bytes);
            ctx->gdn_s_dma_written &= ~gbit;
        }
        float *s_tmp_pool = NULL;
        float *wy_pool    = NULL;
        if (nomut || ctx->state->gdn_state_dtype == 1u) {
#ifdef __hexagon__
            s_tmp_pool = (float *)memalign(128u, (size_t)nw * 128u * 128u * sizeof(float));
#else
            s_tmp_pool = (float *)malloc((size_t)nw * 128u * 128u * sizeof(float));
#endif
            if (!s_tmp_pool) { if (gb_owned) free(gb_alloc); return Q4_ERR_INTERNAL; }
        }
        if (want_wy) {
#ifdef __hexagon__
            wy_pool = (float *)memalign(128u, (size_t)nw * Q4_DN_WY_SCRATCH_FLOATS * sizeof(float));
#else
            wy_pool = (float *)malloc((size_t)nw * Q4_DN_WY_SCRATCH_FLOATS * sizeof(float));
#endif
            /* If OOM on WY scratch, gracefully fall back to exact step recurrence. */
        }

        dn_rec_job_t rjob;
        rjob.ctx        = ctx;
        rjob.gslot      = gslot;
        rjob.batch_k    = batch_k;
        rjob.h_norm     = h;
        rjob.gate_log   = gate_log;
        rjob.g_exp      = g_exp;
        rjob.beta       = beta_v;
        rjob.o_out      = o_buf;
        rjob.grouped    = grouped;
        rjob.nomut      = nomut;
        rjob.use_wy     = (want_wy && wy_pool != NULL) ? 1 : 0;
        rjob.use_ref    = use_ref;
        rjob.s_tmp_pool = s_tmp_pool;
        rjob.wy_pool    = wy_pool;
        q4_pool_dispatch(ctx->sess, dn_rec_worker, &rjob);
        free(wy_pool);
        free(s_tmp_pool);
        if (!nomut && ctx->state->gdn_state_dtype == 0u) {
            ctx->gdn_s_l2_dirty |= gbit;
        }
    }
    if (gb_owned) free(gb_alloc);
    (void)s_wave0_primed;
    if (prof) prof->gdn_rec_pcycles += q4_read_pcycles() - c0;

    q4_dbg_emit(ctx, 0u, layer_id, "deltanet_o",
                o_buf + (size_t)(batch_k - 1u) * 4096u, 4096u * sizeof(float));
    if (!nomut && ctx->state->gdn_state_dtype == 0u) {
        q4_dbg_emit(ctx, 0u, layer_id, "deltanet_conv_state", chist, 3u * 8192u * sizeof(float));
        if (ctx->dbg.on_tensor || ctx->dbg.buf) {
            if (ctx->gdn_s_dma_written & gbit) {
                q4_dcache_invalidate(layer_s_ptr, 128u * 128u * sizeof(float));
            }
            q4_dbg_emit(ctx, 0u, layer_id, "deltanet_state_h0",
                        layer_s_ptr, 128u * 128u * sizeof(float));
        }
    }

    /* 6. Gated per-head RMSNorm (SIGMOID(z), NOT SiLU!) */
    c0 = q4_read_pcycles();
    float ssm_nw[128] __attribute__((aligned(128)));
    q4_tensor_load_f32(w_norm, ssm_nw, 128u);
    int np1 = ((w_norm->flags & Q4_TFLAG_NORM_PLUS_ONE) ||
               (ctx->rm_hdr && (ctx->rm_hdr->flags & Q4_MODEL_FLAG_NORM_PLUS_ONE))) ? 1 : 0;
#ifdef __hexagon__
    if (!use_ref && nw > 1u) {
        dn_gnorm_job_t gj = { o_buf, z, ssm_nw, batch_k, eps, np1, use_ref };
        q4_pool_dispatch(ctx->sess, dn_gnorm_worker, &gj);
    } else
#endif
    {
        for (uint32_t t = 0u; t < batch_k; t++) {
            for (uint32_t vh = 0u; vh < 32u; vh++) {
                float *oh = o_buf + (size_t)t * 4096u + (size_t)vh * 128u;
                const float *zh = z + (size_t)t * 4096u + (size_t)vh * 128u;
                q4_rms_norm_f32(oh, oh, ssm_nw, 128u, eps, np1, use_ref);
                for (uint32_t d = 0u; d < 128u; d++) oh[d] *= dn_sigmoid(zh[d]);
            }
        }
    }
    if (prof) prof->gdn_norm_gate_pcycles += q4_read_pcycles() - c0;

    /* 7. Output projection: y_out[K, 2048] = ssm_out @ y_norm */
    c0 = q4_read_pcycles();
    q4_linear_f32(ctx, w_out, o_buf, batch_k, 0u, Q4_HIDDEN_SIZE, step_flags, y_out, Q4_HIDDEN_SIZE);
    if (prof) prof->gdn_proj_pcycles += q4_read_pcycles() - c0;

    q4_dbg_emit(ctx, Q4_DBG_POST_GDN, layer_id, "deltanet_out",
                y_out + (size_t)(batch_k - 1u) * Q4_HIDDEN_SIZE,
                Q4_HIDDEN_SIZE * sizeof(float));
    return Q4_OK;
}

/* =========================================================================
 * Exact Replay Commit for Non-Mutating Speculative Verification
 * ========================================================================= */

typedef struct {
    q4_engine_ctx_t *ctx;
    uint32_t         gslot;
    uint32_t         n_keep;
    int              grouped;
    float           *s_tmp_pool; /* [nw, 128*128] only when gdn_state_dtype == 1 (FP16) */
} dn_commit_job_t;

static void dn_commit_worker(void *arg, uint32_t wid, uint32_t nw) {
    const dn_commit_job_t *j = (const dn_commit_job_t *)arg;
    const uint32_t per = (Q4_GDN_HEADS_V + nw - 1u) / nw;
    const uint32_t h0 = wid * per;
    if (h0 >= Q4_GDN_HEADS_V) return;
    const uint32_t h1 = (h0 + per < Q4_GDN_HEADS_V) ? (h0 + per) : Q4_GDN_HEADS_V;
    const q4_state_desc_t *st = j->ctx->state;
    const size_t kv_base = (size_t)j->gslot * j->ctx->shadow.max_k * 6144u;
    const size_t gb_base = (size_t)j->gslot * j->ctx->shadow.max_k * 64u;
    float *s_loc = j->s_tmp_pool ? (j->s_tmp_pool + (size_t)wid * 128u * 128u) : NULL;

    for (uint32_t vh = h0; vh < h1; vh++) {
        uint32_t qh = j->grouped ? (vh >> 1) : (vh & 15u);
        float *S = (st->gdn_state_dtype == 0u)
                 ? ((float *)(uintptr_t)st->gdn_s_vaddr
                    + ((size_t)j->gslot * Q4_GDN_HEADS_V + vh) * (128u * 128u))
                 : s_loc;
        if (!S) return;
        if (st->gdn_state_dtype == 1u) dn_load_head_s(st, j->gslot, vh, S);
        for (uint32_t t = 0u; t < j->n_keep; t++) {
            const float *kvt = j->ctx->shadow.gdn_kv_norm + kv_base + (size_t)t * 6144u;
            const float *gbt = j->ctx->shadow.gdn_gb + gb_base + (size_t)t * 64u;
            dn_head_step_f32(S, NULL,
                             kvt + (size_t)qh * 128u,
                             kvt + 2048u + (size_t)vh * 128u,
                             gbt[vh], gbt[32u + vh], NULL, 1);
        }
        if (st->gdn_state_dtype == 1u) dn_store_head_s(st, j->gslot, vh, S);
    }
}

int q4_deltanet_commit(q4_engine_ctx_t *ctx, uint32_t n_keep) {
    if (!ctx || !ctx->state || !ctx->shadow.active || n_keep > ctx->shadow.batch_k) {
        return Q4_ERR_INVALID_ARG;
    }
    const int grouped = (ctx->rm_hdr && (ctx->rm_hdr->flags & Q4_MODEL_FLAG_GDN_PAIR_GROUPED)) ? 1 : 0;
    float *s_tmp_pool = NULL;
    if (ctx->state->gdn_state_dtype == 1u) {
        uint32_t nw = q4_session_n_workers(ctx->sess);
        s_tmp_pool = (float *)malloc((size_t)nw * 128u * 128u * sizeof(float));
        if (!s_tmp_pool) return Q4_ERR_INTERNAL;
    }
    const size_t layer_s_bytes = (size_t)Q4_GDN_HEADS_V * 128u * 128u * sizeof(float);
    for (uint32_t gslot = 0u; gslot < Q4_GDN_LAYERS; gslot++) {
        const uint32_t gbit = 1u << gslot;
        if (ctx->state->gdn_state_dtype == 0u && (ctx->gdn_s_dma_written & gbit)) {
            uint8_t *lp = (uint8_t *)(uintptr_t)ctx->state->gdn_s_vaddr + (size_t)gslot * layer_s_bytes;
            q4_dcache_invalidate(lp, layer_s_bytes);
            ctx->gdn_s_dma_written &= ~gbit;
        }
        float *chist = (float *)(uintptr_t)ctx->state->gdn_conv_vaddr
                       + (size_t)gslot * 3u * Q4_GDN_QKV_DIM;
        const float *qkv = ctx->shadow.gdn_qkv + (size_t)gslot * ctx->shadow.max_k * 8192u;
        dn_commit_conv_hist(chist, qkv, n_keep);

        dn_commit_job_t cj = { ctx, gslot, n_keep, grouped, s_tmp_pool };
        q4_pool_dispatch(ctx->sess, dn_commit_worker, &cj);
        if (ctx->state->gdn_state_dtype == 0u && n_keep > 0u) {
            ctx->gdn_s_l2_dirty |= gbit;
        }
    }
    free(s_tmp_pool);
    return Q4_OK;
}
