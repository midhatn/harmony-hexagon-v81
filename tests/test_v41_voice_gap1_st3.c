/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * tests/test_v41_voice_gap1_st3.c — Comprehensive Regression Suite for:
 *   - GAP-1: Production Hexagon NPU HMX Auto-Wiring, HARMONY_VOICE_NPU_OFFLOAD
 *            Control, Graceful CPU NEON Fallback, Refcounted Lifecycle Teardown,
 *            and Portable 32-bit CDSP VA Staging Pack/Unpack against REAL
 *            dsp/q4_cdsp_hypervisor.c + dsp/q4_audio_hmx.c.
 *   - [P1-1]: Supertonic-3 Fast 24-Tap Polyphase Windowed-Sinc Resampler
 *             (44.1 -> 24 kHz / 16 kHz + Native 44.1 kHz Zero-Copy Bypass),
 *             Stateful Causal Chunked Vocoder Streaming (0-ULP Parity vs Batch),
 *             Mid-Vocoder Barge-In Abort (Q4_AUD_ERR_ABORT), Persistent Worker
 *             Pool Reuse + MADV_DONTNEED Recovery, and TSan Multi-Thread Safety.
 */

#define _GNU_SOURCE

#include "q4_audio_format.h"
#include "q4_audio_pipeline.h"
#include "q4_tts_supertonic3.h"
#include "q4_ipc.h"
#include "q4_cdsp_hypervisor_host.h"
#include "../dsp/q4_cdsp_hypervisor.h"
#include "../dsp/q4_audio_hmx.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg, ...)                                                    \
    do {                                                                         \
        if (cond) {                                                              \
            g_pass++;                                                            \
        } else {                                                                 \
            g_fail++;                                                            \
            fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __func__, __LINE__,       \
                    ##__VA_ARGS__);                                              \
        }                                                                        \
    } while (0)

static uint64_t rng_next(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ULL;
}

static float rng_sym(uint64_t *st, float scale) {
    float u = (float)((rng_next(st) >> 40) & 0xFFFFFFu) / 16777216.0f;
    return (u * 2.0f - 1.0f) * scale;
}

static size_t align64(size_t x) {
    return (x + 63u) & ~(size_t)63u;
}

static bool write_file_bytes(const char *path, const uint8_t *buf, size_t len) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return false;
    bool ok = (fwrite(buf, 1u, len, fp) == len);
    if (fclose(fp) != 0) ok = false;
    return ok;
}

static double cosine_f32(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    return dot / (sqrt(na * nb) + 1e-30);
}

static double snr_db_f32(const float *ref, const float *est, size_t n) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const double d = (double)est[i] - (double)ref[i];
        sig += (double)ref[i] * (double)ref[i];
        err += d * d;
    }
    if (err <= 1e-30) return 120.0;
    return 10.0 * log10((sig + 1e-30) / err);
}

/* =========================================================================
 * 1. Real In-Process Single-PD CDSP Transport (dsp/q4_cdsp_hypervisor.c
 *    + dsp/q4_audio_hmx.c)
 * ========================================================================= */

typedef struct inproc_cdsp_s {
    pthread_mutex_t      mu;
    uint8_t             *vtcm_buf;
    uint32_t             vtcm_bytes;
    q4_hyp_shm_ctrl_t    shm;
    q4_cdsp_hypervisor_t hyp;
    _Atomic uint64_t     exec_ops;
    _Atomic uint64_t     ping_ops;
    _Atomic int32_t      fused_override_status; /* 0 = legacy v4.1 ERR_INVALID_ARG on fused ops */
} inproc_cdsp_t;

static int inproc_cdsp_init(inproc_cdsp_t *cdsp) {
    memset(cdsp, 0, sizeof(*cdsp));
    if (pthread_mutex_init(&cdsp->mu, NULL) != 0) return -1;
    cdsp->vtcm_bytes = Q4_HYP_VTCM_8MB_BYTES;
    void *ptr = NULL;
    if (posix_memalign(&ptr, 4096u, cdsp->vtcm_bytes) != 0 || !ptr) {
        pthread_mutex_destroy(&cdsp->mu);
        return -1;
    }
    memset(ptr, 0, cdsp->vtcm_bytes);
    cdsp->vtcm_buf = (uint8_t *)ptr;
    int rc = q4_hyp_init(&cdsp->hyp, (uintptr_t)cdsp->vtcm_buf, cdsp->vtcm_bytes,
                         NULL, NULL, &cdsp->shm, 2000u, q4_hyp_host_monotonic_us());
    if (rc != Q4_HYP_OK) {
        free(cdsp->vtcm_buf);
        cdsp->vtcm_buf = NULL;
        pthread_mutex_destroy(&cdsp->mu);
        return rc;
    }
    return 0;
}

static void inproc_cdsp_destroy(inproc_cdsp_t *cdsp) {
    if (!cdsp) return;
    pthread_mutex_lock(&cdsp->mu);
    (void)q4_hyp_shutdown(&cdsp->hyp);
    free(cdsp->vtcm_buf);
    cdsp->vtcm_buf = NULL;
    pthread_mutex_unlock(&cdsp->mu);
    pthread_mutex_destroy(&cdsp->mu);
}

static int inproc_cdsp_exec_desc(inproc_cdsp_t *cdsp,
                                 const q4_audio_hmx_op_desc_t *desc,
                                 uint64_t now_us) {
    if (!cdsp || !desc) return Q4_HYP_ERR_ARG;
    if (desc->magic != Q4_AUD_HMX_DESC_MAGIC || desc->version != Q4_AUD_HMX_DESC_VERSION) {
        return Q4_HYP_ERR_ARG;
    }

    const uint32_t *ext_abort = (desc->abort_flag_vaddr != 0ULL)
        ? (const uint32_t *)(uintptr_t)desc->abort_flag_vaddr
        : NULL;
    q4_hyp_bind_abort_flag(&cdsp->hyp, ext_abort);

    q4_hyp_lease_t lease;
    memset(&lease, 0, sizeof(lease));
    q4_hyp_modality_t mod = (q4_hyp_modality_t)desc->modality;
    if (mod != Q4_HYP_MOD_AUDIO_ASR && mod != Q4_HYP_MOD_AUDIO_TTS) {
        mod = Q4_HYP_MOD_AUDIO_TTS;
    }
    const uint32_t owner_id = (uint32_t)(desc->lease_token & 0xFFFFFFFFULL);
    const uint32_t prio = desc->priority ? desc->priority : (uint32_t)q4_hyp_default_priority(mod);
    int arc = q4_hyp_acquire_lease(&cdsp->hyp, mod, owner_id ? owner_id : 700u,
                                   prio, now_us, &lease);
    if (arc != Q4_HYP_OK) {
        q4_hyp_bind_abort_flag(&cdsp->hyp, NULL);
        return arc;
    }

    const int use_nop  = ((desc->flags & Q4_AUD_HMX_FLAG_NOP) != 0u) ? 1 : 0;
    const int causal   = ((desc->flags & Q4_AUD_HMX_FLAG_CAUSAL) != 0u) ? 1 : 0;
    const int edge_pad = ((desc->flags & Q4_AUD_HMX_FLAG_EDGE_PAD) != 0u) ? 1 : 0;

    int krc = Q4_HYP_ERR_ARG;
    switch (desc->op) {
        case Q4_AUD_HMX_OP_GEMM:
        case Q4_AUD_HMX_OP_GEMV:
            krc = q4_audio_hmx_linear_stream(
                &cdsp->hyp, &lease,
                (const uint8_t *)(uintptr_t)desc->b_vaddr,
                desc->qtype,
                (desc->op == Q4_AUD_HMX_OP_GEMV) ? 1u : desc->m,
                desc->n, desc->k,
                desc->c_vaddr ? (const float *)(uintptr_t)desc->c_vaddr : NULL,
                (const float *)(uintptr_t)desc->a_vaddr,
                (float *)(uintptr_t)desc->out_vaddr,
                use_nop);
            break;
        case Q4_AUD_HMX_OP_DWCONV1D:
            krc = q4_audio_dwconv1d_dilated_exec(
                &cdsp->hyp, &lease,
                (const float *)(uintptr_t)desc->a_vaddr,
                (const float *)(uintptr_t)desc->b_vaddr,
                desc->c_vaddr ? (const float *)(uintptr_t)desc->c_vaddr : NULL,
                desc->m, desc->n, desc->k,
                desc->param0 ? desc->param0 : 1u,
                causal, edge_pad,
                (float *)(uintptr_t)desc->out_vaddr);
            break;
        case Q4_AUD_HMX_OP_MHSA: {
            const float *rcos = NULL;
            const float *rsin = NULL;
            const uint64_t ext_va = ((uint64_t)desc->extra_vaddr_hi << 32) |
                                    (uint64_t)desc->extra_vaddr_lo;
            if ((desc->flags & Q4_AUD_HMX_FLAG_ROPE_NEOX) != 0u && ext_va != 0ULL) {
                const size_t half_b = (size_t)desc->m * (size_t)(desc->k >> 1) * sizeof(float);
                rcos = (const float *)(uintptr_t)ext_va;
                rsin = (const float *)(uintptr_t)(ext_va + (uint64_t)half_b);
            }
            krc = q4_audio_hmx_roformer_attn(
                &cdsp->hyp, &lease,
                (const float *)(uintptr_t)desc->a_vaddr,
                (const float *)(uintptr_t)desc->b_vaddr,
                (const float *)(uintptr_t)desc->c_vaddr,
                desc->m, desc->n, desc->k,
                desc->fparam0, causal, rcos, rsin,
                (float *)(uintptr_t)desc->out_vaddr);
            break;
        }
        case Q4_AUD_HMX_OP_SWIGLU:
            krc = q4_audio_swiglu_exec(
                &cdsp->hyp, &lease,
                (const float *)(uintptr_t)desc->a_vaddr,
                (const float *)(uintptr_t)desc->b_vaddr,
                desc->m,
                (float *)(uintptr_t)desc->out_vaddr);
            break;
        case Q4_AUD_HMX_OP_LAYERNORM:
            krc = q4_audio_layernorm_exec(
                &cdsp->hyp, &lease,
                (const float *)(uintptr_t)desc->a_vaddr,
                (const float *)(uintptr_t)desc->b_vaddr,
                desc->c_vaddr ? (const float *)(uintptr_t)desc->c_vaddr : NULL,
                desc->m, desc->n, desc->fparam0,
                (float *)(uintptr_t)desc->out_vaddr);
            break;
        default:
            krc = Q4_HYP_ERR_ARG;
            break;
    }

    (void)q4_hyp_release_lease(&cdsp->hyp, &lease, q4_hyp_host_monotonic_us());
    q4_hyp_bind_abort_flag(&cdsp->hyp, NULL);
    return krc;
}

static int inproc_cdsp_submit_cmd(void *transport_ctx,
                                  const q4_cmd_t *cmd,
                                  q4_cpl_t *out_cpl) {
    inproc_cdsp_t *cdsp = (inproc_cdsp_t *)transport_ctx;
    if (!cdsp || !cmd || !out_cpl) return Q4_ERR_INVALID_ARG;

    memset(out_cpl, 0, sizeof(*out_cpl));
    out_cpl->seq    = cmd->seq;
    out_cpl->opcode = cmd->opcode;

    pthread_mutex_lock(&cdsp->mu);
    const uint64_t now_us = q4_hyp_host_monotonic_us();
    if (cmd->opcode == Q4_OP_PING) {
        atomic_fetch_add_explicit(&cdsp->ping_ops, 1ULL, memory_order_relaxed);
        out_cpl->status = Q4_OK;
        out_cpl->flags  = Q4_DSP_CAP_AUDIO_HMX_HYP;
        out_cpl->out_val[0] = cdsp->vtcm_bytes;
        pthread_mutex_unlock(&cdsp->mu);
        return Q4_OK;
    }
    if (cmd->opcode != Q4_OP_AUDIO_HMX_EXEC || cmd->aux_vaddr == 0ULL) {
        out_cpl->status = Q4_ERR_INVALID_ARG;
        pthread_mutex_unlock(&cdsp->mu);
        return Q4_ERR_INVALID_ARG;
    }

    atomic_fetch_add_explicit(&cdsp->exec_ops, 1ULL, memory_order_relaxed);
    const q4_audio_hmx_op_desc_t *desc =
        (const q4_audio_hmx_op_desc_t *)(uintptr_t)cmd->aux_vaddr;
    const int32_t fov = atomic_load_explicit(&cdsp->fused_override_status, memory_order_acquire);
    if (fov != 0 && desc->op >= Q4_AUD_HMX_OP_GEMM_PRECROT) {
        out_cpl->status = fov;
        out_cpl->out_val[0] = 500ULL;
        out_cpl->prof.total_pcycles = 500ULL;
        pthread_mutex_unlock(&cdsp->mu);
        return 0;
    }
    const int krc = inproc_cdsp_exec_desc(cdsp, desc, now_us);

    if (krc == Q4_HYP_OK) {
        out_cpl->status = Q4_OK;
    } else if (krc == Q4_HYP_ERR_PREEMPTED || krc == Q4_HYP_ERR_BUSY) {
        out_cpl->status = Q4_ERR_AUDIO_PREEMPTED;
    } else if (krc == Q4_HYP_ERR_ABORTED) {
        out_cpl->status = Q4_ERR_AUDIO_ABORTED;
    } else {
        out_cpl->status = Q4_ERR_INVALID_ARG;
    }
    out_cpl->out_val[0] = 500ULL;
    out_cpl->prof.total_pcycles = 500ULL;
    pthread_mutex_unlock(&cdsp->mu);
    return 0;
}

/* =========================================================================
 * 2. Synthetic Supertonic-3 Pack Builder (Produces T_voc >= 100 Frames so
 *    Chunked Causal Vocoder Runs Multiple Chunks: 16 + 32 + 32 + ...)
 * ========================================================================= */

typedef struct t_tensor_s {
    char     name[64];
    uint32_t qtype;
    uint32_t n_dims;
    uint32_t dims[4];
    uint8_t *data;
    size_t   byte_size;
} t_tensor_t;

typedef struct t_pack_s {
    t_tensor_t *items;
    uint32_t    count;
    uint32_t    cap;
} t_pack_t;

static void t_pack_free(t_pack_t *p) {
    if (!p) return;
    for (uint32_t i = 0u; i < p->count; ++i) free(p->items[i].data);
    free(p->items);
    memset(p, 0, sizeof(*p));
}

static t_tensor_t *t_pack_push(t_pack_t *p, const char *name, uint32_t qtype,
                               uint32_t n_dims, uint32_t d0, uint32_t d1,
                               uint32_t d2, uint32_t d3, size_t byte_size) {
    if (p->count == p->cap) {
        uint32_t ncap = (p->cap == 0u) ? 256u : p->cap * 2u;
        t_tensor_t *ni = (t_tensor_t *)realloc(p->items, (size_t)ncap * sizeof(*ni));
        if (!ni) return NULL;
        p->items = ni;
        p->cap = ncap;
    }
    t_tensor_t *t = &p->items[p->count++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->qtype     = qtype;
    t->n_dims    = n_dims;
    t->dims[0]   = d0;
    t->dims[1]   = d1;
    t->dims[2]   = d2;
    t->dims[3]   = d3;
    t->byte_size = byte_size;
    t->data      = (uint8_t *)calloc(1u, byte_size);
    if (!t->data) { p->count--; return NULL; }
    return t;
}

static bool t_add_f32(t_pack_t *p, const char *name,
                      uint32_t n_dims, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3,
                      const float *vals_opt, uint64_t *seed, float scale, float offset) {
    size_t n = (size_t)d0;
    if (n_dims >= 2u) n *= (size_t)d1;
    if (n_dims >= 3u) n *= (size_t)d2;
    if (n_dims >= 4u) n *= (size_t)d3;
    t_tensor_t *t = t_pack_push(p, name, Q4_AUD_QT_F32, n_dims, d0, d1, d2, d3, n * sizeof(float));
    if (!t) return false;
    float *fp = (float *)(void *)t->data;
    if (vals_opt) {
        memcpy(fp, vals_opt, n * sizeof(float));
    } else {
        for (size_t i = 0u; i < n; ++i) fp[i] = offset + rng_sym(seed, scale);
    }
    return true;
}

static bool t_add_q8(t_pack_t *p, const char *name, uint32_t rows, uint32_t cols,
                     const float *vals_opt, uint64_t *seed, float scale) {
    const size_t nb = ((size_t)cols + 31u) >> 5;
    const size_t rstride = nb * Q4_AUD_Q8_BLOCK_BYTES;
    t_tensor_t *t = t_pack_push(p, name, Q4_AUD_QT_Q8_0_G32, 2u, rows, cols, 0u, 0u,
                                (size_t)rows * rstride);
    if (!t) return false;
    float *row_f = (float *)malloc((size_t)cols * sizeof(float));
    if (!row_f) return false;
    for (uint32_t r = 0u; r < rows; ++r) {
        if (vals_opt) {
            memcpy(row_f, vals_opt + (size_t)r * cols, (size_t)cols * sizeof(float));
        } else {
            for (uint32_t c = 0u; c < cols; ++c) row_f[c] = rng_sym(seed, scale);
        }
        q4_aud_quantize_q8_0(row_f, t->data + (size_t)r * rstride, cols);
    }
    free(row_f);
    return true;
}

static bool t_add_st3_convnext(t_pack_t *p, const char *pfx,
                               uint32_t dim, uint32_t inter, uint32_t k, uint64_t *seed) {
    char nm[96];
    bool ok = true;
    snprintf(nm, sizeof(nm), "%s.dw.w", pfx);   ok &= t_add_f32(p, nm, 2u, dim, k, 0u, 0u, NULL, seed, 0.08f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.dw.b", pfx);   ok &= t_add_f32(p, nm, 1u, dim, 0u, 0u, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.norm.w", pfx); ok &= t_add_f32(p, nm, 1u, dim, 0u, 0u, 0u, NULL, seed, 0.05f, 1.0f);
    snprintf(nm, sizeof(nm), "%s.norm.b", pfx); ok &= t_add_f32(p, nm, 1u, dim, 0u, 0u, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.pw1.w", pfx);  ok &= t_add_q8 (p, nm, inter, dim, NULL, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.pw1.b", pfx);  ok &= t_add_f32(p, nm, 1u, inter, 0u, 0u, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.pw2.w", pfx);  ok &= t_add_q8 (p, nm, dim, inter, NULL, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.pw2.b", pfx);  ok &= t_add_f32(p, nm, 1u, dim, 0u, 0u, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.gamma", pfx);  ok &= t_add_f32(p, nm, 1u, dim, 0u, 0u, 0u, NULL, seed, 0.05f, 0.5f);
    return ok;
}

static bool t_add_st3_rel_attn(t_pack_t *p, const char *pfx,
                               uint32_t dim, uint32_t heads, uint32_t ffn, uint32_t win, uint64_t *seed) {
    char nm[96];
    const uint32_t dh = dim / heads;
    bool ok = true;
    snprintf(nm, sizeof(nm), "%s.rel_k", pfx); ok &= t_add_f32(p, nm, 2u, 2u * win + 1u, dh, 0u, 0u, NULL, seed, 0.05f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.rel_v", pfx); ok &= t_add_f32(p, nm, 2u, 2u * win + 1u, dh, 0u, 0u, NULL, seed, 0.05f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.q.w", pfx);   ok &= t_add_q8 (p, nm, dim, dim, NULL, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.q.b", pfx);   ok &= t_add_f32(p, nm, 1u, dim, 0u, 0u, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.k.w", pfx);   ok &= t_add_q8 (p, nm, dim, dim, NULL, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.k.b", pfx);   ok &= t_add_f32(p, nm, 1u, dim, 0u, 0u, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.v.w", pfx);   ok &= t_add_q8 (p, nm, dim, dim, NULL, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.v.b", pfx);   ok &= t_add_f32(p, nm, 1u, dim, 0u, 0u, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.o.w", pfx);   ok &= t_add_q8 (p, nm, dim, dim, NULL, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.o.b", pfx);   ok &= t_add_f32(p, nm, 1u, dim, 0u, 0u, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.n1.w", pfx);  ok &= t_add_f32(p, nm, 1u, dim, 0u, 0u, 0u, NULL, seed, 0.05f, 1.0f);
    snprintf(nm, sizeof(nm), "%s.n1.b", pfx);  ok &= t_add_f32(p, nm, 1u, dim, 0u, 0u, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.ff1.w", pfx); ok &= t_add_q8 (p, nm, ffn, dim, NULL, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.ff1.b", pfx); ok &= t_add_f32(p, nm, 1u, ffn, 0u, 0u, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.ff2.w", pfx); ok &= t_add_q8 (p, nm, dim, ffn, NULL, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.ff2.b", pfx); ok &= t_add_f32(p, nm, 1u, dim, 0u, 0u, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.n2.w", pfx);  ok &= t_add_f32(p, nm, 1u, dim, 0u, 0u, 0u, NULL, seed, 0.05f, 1.0f);
    snprintf(nm, sizeof(nm), "%s.n2.b", pfx);  ok &= t_add_f32(p, nm, 1u, dim, 0u, 0u, 0u, NULL, seed, 0.01f, 0.0f);
    return ok;
}

static bool t_add_st3_xattn(t_pack_t *p, const char *pfx,
                            uint32_t q_d, uint32_t kv_d, uint32_t units, bool has_norm, uint64_t *seed) {
    char nm[96];
    bool ok = true;
    snprintf(nm, sizeof(nm), "%s.q.w", pfx); ok &= t_add_q8 (p, nm, units, q_d,  NULL, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.q.b", pfx); ok &= t_add_f32(p, nm, 1u, units, 0u, 0u, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.k.w", pfx); ok &= t_add_q8 (p, nm, units, kv_d, NULL, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.k.b", pfx); ok &= t_add_f32(p, nm, 1u, units, 0u, 0u, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.v.w", pfx); ok &= t_add_q8 (p, nm, units, kv_d, NULL, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.v.b", pfx); ok &= t_add_f32(p, nm, 1u, units, 0u, 0u, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.o.w", pfx); ok &= t_add_q8 (p, nm, q_d, units,  NULL, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.o.b", pfx); ok &= t_add_f32(p, nm, 1u, q_d,   0u, 0u, 0u, NULL, seed, 0.01f, 0.0f);
    if (has_norm) {
        snprintf(nm, sizeof(nm), "%s.norm.w", pfx); ok &= t_add_f32(p, nm, 1u, q_d, 0u, 0u, 0u, NULL, seed, 0.05f, 1.0f);
        snprintf(nm, sizeof(nm), "%s.norm.b", pfx); ok &= t_add_f32(p, nm, 1u, q_d, 0u, 0u, 0u, NULL, seed, 0.01f, 0.0f);
    }
    return ok;
}

static bool t_write_q4aud(const char *path, uint32_t model_kind, uint32_t flags,
                          uint32_t sr, const char *meta_json,
                          const uint8_t *vocab_bytes, size_t vocab_len,
                          t_pack_t *p) {
    const uint32_t nt = p->count;
    const size_t meta_len = meta_json ? strlen(meta_json) : 0u;
    size_t cursor = Q4_AUD_HEADER_BYTES;
    const size_t meta_off = meta_len ? cursor : 0u;
    if (meta_len) cursor = align64(cursor + meta_len);
    const size_t vocab_off = vocab_len ? cursor : 0u;
    if (vocab_len) cursor = align64(cursor + vocab_len);
    const size_t tbl_off = cursor;
    cursor = align64(cursor + (size_t)nt * Q4_AUD_TENSOR_ENTRY_SIZE);
    size_t *offs = (size_t *)calloc(nt, sizeof(size_t));
    if (!offs) return false;
    for (uint32_t i = 0u; i < nt; ++i) {
        offs[i] = align64(cursor);
        cursor  = align64(offs[i] + p->items[i].byte_size);
    }
    uint8_t *buf = (uint8_t *)calloc(1u, cursor);
    if (!buf) { free(offs); return false; }
    if (meta_len)  memcpy(buf + meta_off, meta_json, meta_len);
    if (vocab_len) memcpy(buf + vocab_off, vocab_bytes, vocab_len);

    q4_audio_tensor_entry_t *tbl = (q4_audio_tensor_entry_t *)(void *)(buf + tbl_off);
    for (uint32_t i = 0u; i < nt; ++i) {
        memcpy(tbl[i].name, p->items[i].name, sizeof(tbl[i].name));
        tbl[i].name[63]  = '\0';
        tbl[i].qtype     = p->items[i].qtype;
        tbl[i].n_dims    = p->items[i].n_dims;
        for (int d = 0; d < 4; ++d) tbl[i].dims[d] = p->items[i].dims[d];
        tbl[i].data_off  = (uint64_t)offs[i];
        tbl[i].byte_size = (uint64_t)p->items[i].byte_size;
        memcpy(buf + offs[i], p->items[i].data, p->items[i].byte_size);
    }
    free(offs);

    q4_audio_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic[0] = Q4_AUD_MAGIC_0; hdr.magic[1] = Q4_AUD_MAGIC_1;
    hdr.magic[2] = Q4_AUD_MAGIC_2; hdr.magic[3] = Q4_AUD_MAGIC_3;
    hdr.version          = Q4_AUD_FORMAT_VERSION;
    hdr.model_kind       = model_kind;
    hdr.flags            = flags | Q4_AUD_FLAG_HAS_SHA256;
    hdr.n_tensors        = nt;
    hdr.sample_rate      = sr;
    hdr.meta_json_off    = (uint64_t)meta_off;
    hdr.meta_json_len    = (uint64_t)meta_len;
    hdr.vocab_off        = (uint64_t)vocab_off;
    hdr.vocab_len        = (uint64_t)vocab_len;
    hdr.tensor_table_off = (uint64_t)tbl_off;
    q4_aud_sha256(buf + Q4_AUD_HEADER_BYTES, cursor - Q4_AUD_HEADER_BYTES, hdr.sha256);
    memcpy(buf, &hdr, sizeof(hdr));

    bool ok = write_file_bytes(path, buf, cursor);
    free(buf);
    return ok;
}

static bool build_st3_test_pack_ex(const char *path,
                                   uint32_t base_chunk,
                                   uint32_t voc_hh,
                                   float dp_bias) {
    uint64_t seed = 0x57312026ULL;
    t_pack_t p;
    memset(&p, 0, sizeof(p));

    const uint32_t V = 256u, dp_d = 64u, te_d = 64u, ve_d = 64u, voc_d = 64u;
    const uint32_t ldim = 8u, cf = 2u, c_lat = ldim * cf;
    const uint32_t n_st = 4u, st_d = 64u, n_dp = 2u, dp_st_d = 8u;
    const uint32_t dp_pred_h = 64u, ve_td = 32u, ve_th = 64u;
    const float prelu_dp[1] = { 0.21f }, dp_fc1_b[1] = { dp_bias }, prelu_voc[1] = { 0.002f };

    bool ok = true;
    ok &= t_add_f32(&p, "dp.sentence_token", 1u, dp_d, 0u, 0u, 0u, NULL, &seed, 0.1f, 0.0f);
    ok &= t_add_f32(&p, "dp.char_emb.weight", 2u, V, dp_d, 0u, 0u, NULL, &seed, 0.1f, 0.0f);
    ok &= t_add_st3_convnext(&p, "dp.conv.0", dp_d, 128u, 5u, &seed);
    ok &= t_add_st3_rel_attn(&p, "dp.attn.0", dp_d, 4u, 128u, 4u, &seed);
    ok &= t_add_q8 (&p, "dp.proj_out.w", dp_d, dp_d, NULL, &seed, 0.08f);
    ok &= t_add_q8 (&p, "dp.pred.fc0.w", dp_pred_h, dp_d + n_dp * dp_st_d, NULL, &seed, 0.05f);
    ok &= t_add_f32(&p, "dp.pred.fc0.b", 1u, dp_pred_h, 0u, 0u, 0u, NULL, &seed, 0.02f, 0.0f);
    ok &= t_add_f32(&p, "dp.pred.prelu", 1u, 1u, 0u, 0u, 0u, prelu_dp, &seed, 0.0f, 0.0f);
    ok &= t_add_q8 (&p, "dp.pred.fc1.w", 1u, dp_pred_h, NULL, &seed, 0.02f);
    ok &= t_add_f32(&p, "dp.pred.fc1.b", 1u, 1u, 0u, 0u, 0u, dp_fc1_b, &seed, 0.0f, 0.0f);

    ok &= t_add_f32(&p, "te.char_emb.weight", 2u, V, te_d, 0u, 0u, NULL, &seed, 0.1f, 0.0f);
    ok &= t_add_st3_convnext(&p, "te.conv.0", te_d, 128u, 5u, &seed);
    ok &= t_add_st3_rel_attn(&p, "te.attn.0", te_d, 4u, 128u, 4u, &seed);
    ok &= t_add_f32(&p, "te.style_key", 2u, n_st, st_d, 0u, 0u, NULL, &seed, 0.1f, 0.0f);
    ok &= t_add_st3_xattn(&p, "te.spte.a1", te_d, st_d, te_d, false, &seed);
    ok &= t_add_st3_xattn(&p, "te.spte.a2", te_d, st_d, te_d, false, &seed);
    ok &= t_add_f32(&p, "te.spte.norm.w", 1u, te_d, 0u, 0u, 0u, NULL, &seed, 0.05f, 1.0f);
    ok &= t_add_f32(&p, "te.spte.norm.b", 1u, te_d, 0u, 0u, 0u, NULL, &seed, 0.01f, 0.0f);

    ok &= t_add_f32(&p, "ve.uncond.text", 1u, te_d, 0u, 0u, 0u, NULL, &seed, 0.1f, 0.0f);
    ok &= t_add_f32(&p, "ve.uncond.skey", 2u, n_st, st_d, 0u, 0u, NULL, &seed, 0.1f, 0.0f);
    ok &= t_add_f32(&p, "ve.uncond.sval", 2u, n_st, st_d, 0u, 0u, NULL, &seed, 0.1f, 0.0f);
    ok &= t_add_q8 (&p, "ve.proj_in.w", ve_d, c_lat, NULL, &seed, 0.08f);
    ok &= t_add_q8 (&p, "ve.time.fc0.w", ve_th, ve_td, NULL, &seed, 0.08f);
    ok &= t_add_f32(&p, "ve.time.fc0.b", 1u, ve_th, 0u, 0u, 0u, NULL, &seed, 0.01f, 0.0f);
    ok &= t_add_q8 (&p, "ve.time.fc2.w", ve_td, ve_th, NULL, &seed, 0.08f);
    ok &= t_add_f32(&p, "ve.time.fc2.b", 1u, ve_td, 0u, 0u, 0u, NULL, &seed, 0.01f, 0.0f);
    ok &= t_add_st3_convnext(&p, "ve.b0.c0.0", ve_d, 128u, 5u, &seed);
    ok &= t_add_q8 (&p, "ve.b0.time.w", ve_d, ve_td, NULL, &seed, 0.08f);
    ok &= t_add_f32(&p, "ve.b0.time.b", 1u, ve_d, 0u, 0u, 0u, NULL, &seed, 0.01f, 0.0f);
    ok &= t_add_st3_convnext(&p, "ve.b0.c1", ve_d, 128u, 5u, &seed);
    ok &= t_add_st3_xattn(&p, "ve.b0.tattn", ve_d, te_d, 64u, true, &seed);
    ok &= t_add_st3_convnext(&p, "ve.b0.c2", ve_d, 128u, 5u, &seed);
    ok &= t_add_st3_xattn(&p, "ve.b0.sattn", ve_d, st_d, 64u, true, &seed);
    ok &= t_add_st3_convnext(&p, "ve.last.0", ve_d, 128u, 5u, &seed);
    ok &= t_add_q8 (&p, "ve.proj_out.w", c_lat, ve_d, NULL, &seed, 0.08f);

    /* 2 dilated causal ConvNeXt vocoder layers (dilations [1, 4]) to exercise deep causal history! */
    ok &= t_add_f32(&p, "voc.latent_mean", 1u, ldim, 0u, 0u, 0u, NULL, &seed, 0.05f, 0.0f);
    ok &= t_add_f32(&p, "voc.latent_std",  1u, ldim, 0u, 0u, 0u, NULL, &seed, 0.1f,  1.0f);
    ok &= t_add_q8 (&p, "voc.embed.w", voc_d, 5u * ldim, NULL, &seed, 0.08f);
    ok &= t_add_f32(&p, "voc.embed.b", 1u, voc_d, 0u, 0u, 0u, NULL, &seed, 0.01f, 0.0f);
    ok &= t_add_st3_convnext(&p, "voc.conv.0", voc_d, 128u, 5u, &seed);
    ok &= t_add_st3_convnext(&p, "voc.conv.1", voc_d, 128u, 5u, &seed);
    ok &= t_add_f32(&p, "voc.bn.w",    1u, voc_d, 0u, 0u, 0u, NULL, &seed, 0.05f, 1.0f);
    ok &= t_add_f32(&p, "voc.bn.b",    1u, voc_d, 0u, 0u, 0u, NULL, &seed, 0.01f, 0.0f);
    ok &= t_add_f32(&p, "voc.bn.mean", 1u, voc_d, 0u, 0u, 0u, NULL, &seed, 0.02f, 0.0f);
    ok &= t_add_f32(&p, "voc.bn.var",  1u, voc_d, 0u, 0u, 0u, NULL, &seed, 0.1f,  1.0f);
    ok &= t_add_q8 (&p, "voc.head1.w", voc_hh, 3u * voc_d, NULL, &seed, 0.06f);
    ok &= t_add_f32(&p, "voc.head1.b", 1u, voc_hh, 0u, 0u, 0u, NULL, &seed, 0.01f, 0.0f);
    ok &= t_add_f32(&p, "voc.head_prelu", 1u, 1u, 0u, 0u, 0u, prelu_voc, &seed, 0.0f, 0.0f);
    ok &= t_add_q8 (&p, "voc.head2.w", base_chunk, voc_hh, NULL, &seed, 0.12f);

    static const char *const k_voices[10] = { "M1","M2","M3","M4","M5","F1","F2","F3","F4","F5" };
    for (int vi = 0; vi < 10; ++vi) {
        uint64_t vs = seed + (uint64_t)(vi + 1) * 7919ULL;
        char nm[64];
        snprintf(nm, sizeof(nm), "style.%s.ttl", k_voices[vi]);
        ok &= t_add_f32(&p, nm, 2u, n_st, st_d, 0u, 0u, NULL, &vs, 0.25f, 0.0f);
        snprintf(nm, sizeof(nm), "style.%s.dp", k_voices[vi]);
        ok &= t_add_f32(&p, nm, 2u, n_dp, dp_st_d, 0u, 0u, NULL, &vs, 0.25f, 0.0f);
    }

    int16_t *indexer = (int16_t *)malloc(65536u * sizeof(int16_t));
    if (!indexer) { t_pack_free(&p); return false; }
    for (size_t i = 0u; i < 65536u; ++i) indexer[i] = -1;
    int16_t nid = 1;
    for (uint32_t cp = 0x20u; cp <= 0x7Eu; ++cp) indexer[cp] = nid++;
    for (uint32_t cp = 0x0621u; cp <= 0x064Au; ++cp) indexer[cp] = nid++;
    for (uint32_t cp = 0x064Bu; cp <= 0x0655u; ++cp) indexer[cp] = nid++;

    char meta[2048];
    snprintf(meta, sizeof(meta),
        "{\"model_id\":\"supertone-oss-archive/supertonic-3-gap1-stream-test\","
        "\"license\":\"BigScience-Open-RAIL-M\","
        "\"open_rail_m_notice\":\"Supertone/supertonic-3 governed by BigScience Open RAIL-M Attachment A.\","
        "\"sample_rate\":44100,\"base_chunk_size\":%u,\"chunk_compress_factor\":2,"
        "\"latent_dim\":8,\"normalizer_scale\":0.25,\"cfg_scale\":3.0,"
        "\"default_steps\":3,\"default_speed\":1.05,\"vocab_size\":256,"
        "\"n_style_ttl\":4,\"style_ttl_dim\":64,\"n_style_dp\":2,\"style_dp_dim\":8,"
        "\"dp_dim\":64,\"dp_conv_layers\":1,\"dp_conv_k\":5,\"dp_conv_inter\":128,\"dp_conv_dilations\":[2],"
        "\"dp_attn_layers\":1,\"dp_attn_heads\":4,\"dp_attn_ffn\":128,\"dp_attn_rel_window\":4,\"dp_pred_hdim\":64,"
        "\"te_dim\":64,\"te_conv_layers\":1,\"te_conv_k\":5,\"te_conv_inter\":128,\"te_conv_dilations\":[2],"
        "\"te_attn_layers\":1,\"te_attn_heads\":4,\"te_attn_ffn\":128,\"te_attn_rel_window\":4,"
        "\"te_spte_heads\":4,\"te_spte_units\":64,"
        "\"ve_dim\":64,\"ve_time_dim\":32,\"ve_time_hdim\":64,\"ve_n_blocks\":1,"
        "\"ve_c0_layers\":1,\"ve_c0_dilations\":[2],\"ve_conv_k\":5,\"ve_conv_inter\":128,"
        "\"ve_tattn_heads\":4,\"ve_tattn_units\":64,\"ve_tattn_rotary_base\":10000.0,\"ve_tattn_rotary_scale\":10.0,"
        "\"ve_sattn_heads\":4,\"ve_sattn_units\":64,\"ve_last_layers\":1,\"ve_last_dilations\":[2],"
        "\"voc_dim\":64,\"voc_embed_k\":5,\"voc_conv_layers\":2,\"voc_conv_k\":5,\"voc_conv_inter\":128,"
        "\"voc_conv_dilations\":[1,4],\"voc_head1_k\":3,\"voc_head_hdim\":%u}",
        base_chunk, voc_hh);

    bool wr = ok && t_write_q4aud(path, Q4_AUD_MODEL_SUPERTONIC3, Q4_AUD_FLAG_BILINGUAL_AR_EN,
                                  44100u, meta, (const uint8_t *)indexer,
                                  65536u * sizeof(int16_t), &p);
    free(indexer);
    t_pack_free(&p);
    return wr;
}

static bool build_st3_test_pack(const char *path) {
    /* dp_bias = -1.2f => dur ~ 0.30s => wav ~ 13200 => t_lat ~ 104 => T_voc ~ 208 frames (chunk0=1024>=882) */
    return build_st3_test_pack_ex(path, 64u, 64u, -1.2f);
}

/* =========================================================================
 * 3. Streaming Capture Callback Helpers
 * ========================================================================= */

typedef struct stream_cap_s {
    int16_t         *pcm;
    size_t           len;
    size_t           cap;
    uint32_t         sr;
    uint32_t         cb_count;
    uint32_t         final_count;
    uint32_t         abort_after_cb;      /* 0 = don't abort via callback */
    q4_tts_st3_ctx_t *atomic_abort_ctx;   /* if non-NULL, call request_abort on cb 1 */
} stream_cap_t;

static bool stream_cap_cb(const int16_t *pcm16, size_t n_samples,
                          uint32_t sample_rate, bool is_final, void *user) {
    stream_cap_t *sc = (stream_cap_t *)user;
    sc->cb_count++;
    sc->sr = sample_rate;
    if (is_final) sc->final_count++;
    if (sc->len + n_samples > sc->cap) {
        size_t ncap = (sc->cap == 0u) ? 4096u : sc->cap * 2u;
        while (ncap < sc->len + n_samples) ncap *= 2u;
        int16_t *np = (int16_t *)realloc(sc->pcm, ncap * sizeof(int16_t));
        if (!np) return false;
        sc->pcm = np;
        sc->cap = ncap;
    }
    if (n_samples > 0u) {
        memcpy(sc->pcm + sc->len, pcm16, n_samples * sizeof(int16_t));
        sc->len += n_samples;
    }
    if (sc->atomic_abort_ctx && sc->cb_count == 1u) {
        q4_tts_supertonic3_request_abort(sc->atomic_abort_ctx);
    }
    if (sc->abort_after_cb > 0u && sc->cb_count >= sc->abort_after_cb) {
        return false;
    }
    return true;
}

/* =========================================================================
 * 4. Individual Test Sections
 * ========================================================================= */

static void test_gap1_env_parsing(void) {
    const char *orig = getenv("HARMONY_VOICE_NPU_OFFLOAD");
    char saved[64] = {0};
    const bool had_orig = (orig != NULL);
    if (had_orig) snprintf(saved, sizeof(saved), "%s", orig);

    unsetenv("HARMONY_VOICE_NPU_OFFLOAD");
    CHECK(q4_audio_npu_env_enabled() == false, "env unset => disabled (opt-in production default)");

    const char *enable_vals[] = {
        "1", " 1 ", "on", "ON", "On", "true", "TRUE", "True", "yes", "YES", " yes\t"
    };
    for (size_t i = 0u; i < sizeof(enable_vals) / sizeof(enable_vals[0]); ++i) {
        setenv("HARMONY_VOICE_NPU_OFFLOAD", enable_vals[i], 1);
        CHECK(q4_audio_npu_env_enabled() == true, "env='%s' => enabled (opt-in)", enable_vals[i]);
    }

    const char *disable_vals[] = {
        "", "   ", "\t\n", "0", "off", "OFF", "false", "FALSE",
        "no", "NO", "disabled", "cpu", "auto", "AUTO", "2", "10", "true1", "unknown_mode"
    };
    for (size_t i = 0u; i < sizeof(disable_vals) / sizeof(disable_vals[0]); ++i) {
        setenv("HARMONY_VOICE_NPU_OFFLOAD", disable_vals[i], 1);
        CHECK(q4_audio_npu_env_enabled() == false, "env='%s' => disabled", disable_vals[i]);
    }

    if (had_orig) setenv("HARMONY_VOICE_NPU_OFFLOAD", saved, 1);
    else unsetenv("HARMONY_VOICE_NPU_OFFLOAD");
}

static void test_gap1_graceful_fallback_and_autowire(const char *st3_path) {
    q4_hyp_host_audio_runtime_set_test_transport(NULL, NULL, 0u);
    q4_audio_npu_unregister_backend();

    /* 1a. Opted-in HARMONY_VOICE_NPU_OFFLOAD=1 with absent CDSP => graceful CPU fallback, ZERO crash */
    setenv("HARMONY_VOICE_NPU_OFFLOAD", "1", 1);
    CHECK(q4_audio_npu_auto_acquire() == false, "Opt-in + absent CDSP => auto_acquire returns false");
    CHECK(q4_audio_npu_is_available() == false, "Opt-in + absent CDSP => npu_audio_hmx == false");
    CHECK(q4_hyp_host_audio_runtime_is_active() == false, "Opt-in + absent CDSP => runtime inactive");
    q4_audio_npu_auto_release();

    /* 1b. Production default (unset env) with absent CDSP => fast CPU NEON, ZERO crash */
    unsetenv("HARMONY_VOICE_NPU_OFFLOAD");
    CHECK(q4_audio_npu_auto_acquire() == false, "Unset env + absent CDSP => auto_acquire returns false");
    CHECK(q4_audio_npu_is_available() == false, "Unset env + absent CDSP => npu_audio_hmx == false");
    CHECK(q4_hyp_host_audio_runtime_is_active() == false, "Unset env + absent CDSP => runtime inactive");

    char err[256] = {0};
    q4_tts_st3_ctx_t *st3 = NULL;
    CHECK(q4_tts_supertonic3_open(st3_path, true, 2, &st3, err, sizeof(err)) == Q4_AUD_OK && st3 != NULL,
          "Open Supertonic-3 pack under CPU fallback: %s", err);

    q4_tts_st3_params_t prm;
    q4_tts_supertonic3_default_params(&prm);
    prm.voice = "M1";
    prm.lang  = "en";
    prm.seed  = 4242ULL;
    float *cpu_f32 = NULL;
    size_t cpu_n = 0u;
    uint32_t cpu_sr = 0u;
    CHECK(st3 && q4_tts_supertonic3_synthesize_f32(st3, "Harmony fallback test.", &prm,
                                                   &cpu_f32, &cpu_n, &cpu_sr, NULL) == Q4_AUD_OK &&
          cpu_f32 != NULL && cpu_n > 0u && cpu_sr == 44100u,
          "CPU fallback synthesis succeeds cleanly");

    q4_audio_npu_auto_release();
    q4_audio_npu_auto_release(); /* extra release must be harmless no-op */
    CHECK(q4_audio_npu_is_available() == false, "Post-release still cleanly false");

    /* 2. Live Single-PD CDSP transport wired via runtime_set_test_transport */
    inproc_cdsp_t cdsp;
    CHECK(inproc_cdsp_init(&cdsp) == 0, "Init real in-process Single-PD CDSP");
    q4_hyp_host_audio_runtime_set_test_transport(inproc_cdsp_submit_cmd, &cdsp,
                                                 Q4_HYP_VTCM_8MB_BYTES);

    /* 2a. Production default (HARMONY_VOICE_NPU_OFFLOAD unset or "auto") stays on fast CPU NEON
     *     even when live CDSP transport is present (zero CDSP probes, npu_audio_hmx == false). */
    unsetenv("HARMONY_VOICE_NPU_OFFLOAD");
    CHECK(q4_audio_npu_auto_acquire() == false, "Production default (unset) stays on CPU NEON");
    CHECK(q4_audio_npu_is_available() == false, "Production default (unset) => npu_audio_hmx == false");
    CHECK(q4_hyp_host_audio_runtime_is_active() == false, "Production default (unset) => CDSP runtime not opened");
    CHECK(atomic_load(&cdsp.ping_ops) == 0ULL, "Production default (unset) => zero CDSP ping probes");
    q4_audio_npu_auto_release();

    setenv("HARMONY_VOICE_NPU_OFFLOAD", "auto", 1);
    CHECK(q4_audio_npu_auto_acquire() == false, "OFFLOAD=auto stays on CPU NEON (opt-in only)");
    CHECK(q4_audio_npu_is_available() == false, "OFFLOAD=auto => npu_audio_hmx == false");
    CHECK(atomic_load(&cdsp.ping_ops) == 0ULL, "OFFLOAD=auto => zero CDSP ping probes");
    q4_audio_npu_auto_release();

    /* 2b. Explicit opt-out HARMONY_VOICE_NPU_OFFLOAD=0 keeps npu_audio_hmx == false,
     *     AND flipping to OFFLOAD=1 on a subsequent handle while ref==1 wires live cleanly ([P2-1])! */
    setenv("HARMONY_VOICE_NPU_OFFLOAD", "0", 1);
    CHECK(q4_audio_npu_auto_acquire() == false, "OFFLOAD=0 => auto_acquire returns false");
    CHECK(q4_audio_npu_is_available() == false, "OFFLOAD=0 => npu_audio_hmx == false");
    CHECK(q4_hyp_host_audio_runtime_is_active() == false, "OFFLOAD=0 => CDSP runtime not opened");
    setenv("HARMONY_VOICE_NPU_OFFLOAD", "1", 1);
    CHECK(q4_audio_npu_auto_acquire() == true, "Runtime flip OFFLOAD 0->1 on handle #2 wires NPU live");
    CHECK(q4_audio_npu_is_available() == true, "Runtime flip => npu_audio_hmx == true");
    q4_audio_npu_auto_release();
    CHECK(q4_audio_npu_is_available() == true, "Release 2->1 after runtime flip stays live");
    q4_audio_npu_auto_release();
    CHECK(q4_audio_npu_is_available() == false, "Final release 1->0 after runtime flip tears down cleanly");
    CHECK(q4_hyp_host_audio_runtime_is_active() == false, "Final release 1->0 closes CDSP runtime");

    /* 2c. Explicit opt-in values ("true", "on", "yes", "1") enable live CDSP HMX + refcounted lifecycle */
    const char *optin_modes[] = { "true", "on", "yes" };
    for (size_t i = 0u; i < sizeof(optin_modes) / sizeof(optin_modes[0]); ++i) {
        setenv("HARMONY_VOICE_NPU_OFFLOAD", optin_modes[i], 1);
        CHECK(q4_audio_npu_auto_acquire() == true, "OFFLOAD=%s => auto_acquire returns true", optin_modes[i]);
        CHECK(q4_audio_npu_is_available() == true, "OFFLOAD=%s => npu_audio_hmx == true", optin_modes[i]);
        CHECK(q4_hyp_host_audio_runtime_is_active() == true, "OFFLOAD=%s => CDSP runtime active", optin_modes[i]);
        q4_audio_npu_auto_release();
        CHECK(q4_audio_npu_is_available() == false, "OFFLOAD=%s release => npu_audio_hmx == false", optin_modes[i]);
    }

    setenv("HARMONY_VOICE_NPU_OFFLOAD", "1", 1);
    CHECK(q4_audio_npu_auto_acquire() == true, "OFFLOAD=1 => auto_acquire returns true");
    CHECK(q4_audio_npu_is_available() == true, "OFFLOAD=1 => npu_audio_hmx == true");
    CHECK(q4_hyp_host_audio_runtime_is_active() == true, "OFFLOAD=1 => CDSP runtime active");
    CHECK(atomic_load(&cdsp.ping_ops) >= 1ULL, "Runtime probed CDSP via Q4_OP_PING");

    /* Nested refcount = 2 */
    CHECK(q4_audio_npu_auto_acquire() == true, "Nested auto_acquire (ref=2) stays true");

    q4_audio_npu_reset_stats();
    float *npu_f32 = NULL;
    size_t npu_n = 0u;
    uint32_t npu_sr = 0u;
    CHECK(st3 && q4_tts_supertonic3_synthesize_f32(st3, "Harmony fallback test.", &prm,
                                                   &npu_f32, &npu_n, &npu_sr, NULL) == Q4_AUD_OK &&
          npu_f32 != NULL && npu_n == cpu_n && npu_sr == 44100u,
          "Live auto-wired CDSP HMX synthesis succeeds");

    q4_audio_npu_stats_t st;
    q4_audio_npu_get_stats(&st);
    const double cos_sim = (cpu_f32 && npu_f32 && npu_n == cpu_n)
                         ? cosine_f32(cpu_f32, npu_f32, cpu_n) : 0.0;
    CHECK(st.npu_calls_ok > 0ULL && st.gemm_ok > 0ULL &&
          st.dwconv_ok > 0ULL && st.layernorm_ok > 0ULL,
          "Live auto-wired HMX executed ops (ok=%llu gemm=%llu dw=%llu ln=%llu)",
          (unsigned long long)st.npu_calls_ok, (unsigned long long)st.gemm_ok,
          (unsigned long long)st.dwconv_ok, (unsigned long long)st.layernorm_ok);
    CHECK(atomic_load(&cdsp.exec_ops) > 0ULL, "Real CDSP exec_ops=%llu > 0",
          (unsigned long long)atomic_load(&cdsp.exec_ops));
    CHECK(cos_sim >= 0.9999, "Auto-wired HMX vs CPU cosine=%.6f >= 0.9999", cos_sim);

    /* Release ref 2 -> 1: MUST remain live! */
    q4_audio_npu_auto_release();
    CHECK(q4_audio_npu_is_available() == true, "After release 2->1, NPU backend still live");
    CHECK(q4_hyp_host_audio_runtime_is_active() == true, "After release 2->1, CDSP runtime still live");

    /* Release ref 1 -> 0: MUST unregister cleanly & tear down runtime! */
    q4_audio_npu_auto_release();
    CHECK(q4_audio_npu_is_available() == false, "After final release 1->0, npu_audio_hmx == false");
    CHECK(q4_hyp_host_audio_runtime_is_active() == false, "After final release 1->0, CDSP runtime closed");

    /* Re-acquire cycle with explicit opt-in proves clean re-init with zero stale state */
    setenv("HARMONY_VOICE_NPU_OFFLOAD", "1", 1);
    CHECK(q4_audio_npu_auto_acquire() == true, "Re-acquire with OFFLOAD=1 succeeds");
    q4_audio_npu_auto_release();
    CHECK(q4_audio_npu_is_available() == false, "Second teardown leaves npu_audio_hmx == false");

    /* Unsetting env returns cleanly to CPU-only default */
    unsetenv("HARMONY_VOICE_NPU_OFFLOAD");
    CHECK(q4_audio_npu_auto_acquire() == false, "Re-acquire after unsetenv stays on CPU NEON");
    CHECK(q4_audio_npu_is_available() == false, "Unset env keeps npu_audio_hmx == false");
    q4_audio_npu_auto_release();

    /* Fail-closed explicit register_backend(NULL) */
    CHECK(q4_audio_npu_register_backend(NULL) == Q4_AUD_ERR_ARG,
          "q4_audio_npu_register_backend(NULL) fails closed");

    q4_hyp_host_audio_runtime_set_test_transport(NULL, NULL, 0u);
    inproc_cdsp_destroy(&cdsp);
    free(cpu_f32);
    free(npu_f32);
    q4_tts_supertonic3_close(st3);
}

static _Atomic uint32_t g_barge_cb_val = 0u;
static _Atomic uint32_t g_barge_cb_cnt = 0u;
static void test_on_barge_in_cb(void *transport_ctx, uint32_t abort_flag) {
    (void)transport_ctx;
    atomic_store_explicit(&g_barge_cb_val, abort_flag, memory_order_release);
    atomic_fetch_add_explicit(&g_barge_cb_cnt, 1u, memory_order_acq_rel);
}

/* Simulate Hexagon CDSP 32-bit SMMU VA -> host slab pointer translation for
 * verifying q4_hyp_host_audio_stage_pack() 32-bit descriptors against real kernels. */
static bool translate_cdsp32_to_slab(const q4_audio_hmx_op_desc_t *dsp32,
                                     uint64_t slab_dsp_va,
                                     size_t slab_cap,
                                     uint8_t *slab_host,
                                     q4_audio_hmx_op_desc_t *out_host) {
    *out_host = *dsp32;
    uint64_t *ptrs[4] = { &out_host->a_vaddr, &out_host->b_vaddr,
                          &out_host->c_vaddr, &out_host->out_vaddr };
    for (int i = 0; i < 4; ++i) {
        if (*ptrs[i] != 0ULL) {
            if (*ptrs[i] < slab_dsp_va || *ptrs[i] >= slab_dsp_va + (uint64_t)slab_cap) {
                return false;
            }
            *ptrs[i] = (uint64_t)(uintptr_t)(slab_host + (*ptrs[i] - slab_dsp_va));
        }
    }
    const uint64_t eva = ((uint64_t)out_host->extra_vaddr_hi << 32) |
                         (uint64_t)out_host->extra_vaddr_lo;
    if (eva != 0ULL) {
        if (eva < slab_dsp_va || eva >= slab_dsp_va + (uint64_t)slab_cap) return false;
        const uint64_t hva = (uint64_t)(uintptr_t)(slab_host + (eva - slab_dsp_va));
        out_host->extra_vaddr_lo = (uint32_t)(hva & 0xFFFFFFFFULL);
        out_host->extra_vaddr_hi = (uint32_t)(hva >> 32);
    }
    out_host->abort_flag_vaddr = 0ULL;
    return true;
}

static void test_gap1_stage_pack_unpack_and_barge_mirror(void) {
    inproc_cdsp_t cdsp;
    CHECK(inproc_cdsp_init(&cdsp) == 0, "Init CDSP for 32-bit VA staging round-trip");

    const size_t slab_cap = 2u * 1024u * 1024u;
    const uint64_t k_dsp_va = 0x40000000ULL;
    void *slab_mem = NULL;
    CHECK(posix_memalign(&slab_mem, 4096u, slab_cap) == 0 && slab_mem != NULL,
          "Allocate 2 MiB staging slab");
    uint8_t *slab = (uint8_t *)slab_mem;
    uint64_t seed = 0x57A6E2026ULL;

    /* (A) GEMM Q8_0_G32 + bias */
    {
        const uint32_t M = 12u, N = 64u, K = 64u;
        const size_t w_stride = ((size_t)K >> 5) * Q4_AUD_Q8_BLOCK_BYTES;
        uint8_t *W = (uint8_t *)calloc(N, w_stride);
        float *X = (float *)malloc((size_t)M * K * sizeof(float));
        float *B = (float *)malloc(N * sizeof(float));
        float *Y_dir = (float *)calloc((size_t)M * N, sizeof(float));
        float *Y_stg = (float *)calloc((size_t)M * N, sizeof(float));
        float row_f[64];
        for (uint32_t r = 0u; r < N; ++r) {
            for (uint32_t c = 0u; c < K; ++c) row_f[c] = rng_sym(&seed, 0.25f);
            q4_aud_quantize_q8_0(row_f, W + (size_t)r * w_stride, K);
            B[r] = rng_sym(&seed, 0.1f);
        }
        for (size_t i = 0u; i < (size_t)M * K; ++i) X[i] = rng_sym(&seed, 0.5f);

        uint32_t dummy_abort = 0u;
        q4_audio_hmx_op_desc_t hdesc;
        memset(&hdesc, 0, sizeof(hdesc));
        hdesc.magic     = Q4_AUD_HMX_DESC_MAGIC;
        hdesc.version   = Q4_AUD_HMX_DESC_VERSION;
        hdesc.op        = Q4_AUD_HMX_OP_GEMM;
        hdesc.modality  = Q4_HYP_MOD_AUDIO_TTS;
        hdesc.flags     = Q4_AUD_HMX_FLAG_AUTO_LEASE;
        hdesc.qtype     = Q4_AUD_QT_Q8_0_G32;
        hdesc.m         = M;
        hdesc.n         = N;
        hdesc.k         = K;
        hdesc.a_vaddr   = (uint64_t)(uintptr_t)X;
        hdesc.b_vaddr   = (uint64_t)(uintptr_t)W;
        hdesc.c_vaddr   = (uint64_t)(uintptr_t)B;
        hdesc.out_vaddr = (uint64_t)(uintptr_t)Y_dir;
        hdesc.abort_flag_vaddr = (uint64_t)(uintptr_t)&dummy_abort;

        CHECK(inproc_cdsp_exec_desc(&cdsp, &hdesc, q4_hyp_host_monotonic_us()) == Q4_HYP_OK,
              "Direct GEMM Q8_0 executes on real CDSP kernel");

        hdesc.out_vaddr = (uint64_t)(uintptr_t)Y_stg;
        q4_hyp_audio_stage_plan_t plan;
        CHECK(q4_hyp_host_audio_stage_plan(&hdesc, &plan) == Q4_HYP_OK && plan.total_bytes <= slab_cap,
              "Stage plan GEMM Q8_0 succeeds (%zu bytes)", plan.total_bytes);

        /* Verify 32-bit VA packing invariant + overflow rejection */
        q4_audio_hmx_op_desc_t va32_desc, exec_desc;
        CHECK(q4_hyp_host_audio_stage_pack(&hdesc, &plan, slab, k_dsp_va, 0x40000080ULL,
                                           &va32_desc) == Q4_HYP_OK &&
              va32_desc.a_vaddr >= k_dsp_va && va32_desc.out_vaddr < k_dsp_va + (uint64_t)slab_cap &&
              va32_desc.abort_flag_vaddr == 0x40000080ULL,
              "32-bit CDSP VA pack places all tensors strictly inside 32-bit VA slab");
        CHECK(q4_hyp_host_audio_stage_pack(&hdesc, &plan, slab, 0xFFFFFF00ULL, 0x40000080ULL,
                                           &exec_desc) == Q4_HYP_ERR_ARG,
              "32-bit CDSP VA wraparound overflow rejected cleanly");

        /* Translate 32-bit CDSP VA descriptor via simulated SMMU & execute on real CDSP kernel! */
        CHECK(translate_cdsp32_to_slab(&va32_desc, k_dsp_va, slab_cap, slab, &exec_desc),
              "Translate 32-bit CDSP VA descriptor to host slab");
        CHECK(inproc_cdsp_exec_desc(&cdsp, &exec_desc, q4_hyp_host_monotonic_us()) == Q4_HYP_OK,
              "Staged GEMM Q8_0 executes cleanly on real CDSP kernel");
        q4_hyp_host_audio_stage_unpack(&hdesc, &plan, slab);
        CHECK(memcmp(Y_dir, Y_stg, (size_t)M * N * sizeof(float)) == 0,
              "Staged GEMM Q8_0 is 0-ULP bit-identical to direct host execution");

        free(W); free(X); free(B); free(Y_dir); free(Y_stg);
    }

    /* (B) GEMM FITQ4_FWHT64 & DWCONV1D + MHSA+RoPE + SWIGLU + LAYERNORM */
    {
        /* FITQ4_FWHT64 GEMM */
        const uint32_t M = 4u, N = 32u, K = 64u;
        const size_t rstride = Q4_AUD_FITQ4_BLOCK_BYTES;
        uint8_t *W = (uint8_t *)calloc(N, rstride);
        float *X = (float *)malloc((size_t)M * K * sizeof(float));
        float *Y_dir = (float *)calloc((size_t)M * N, sizeof(float));
        float *Y_stg = (float *)calloc((size_t)M * N, sizeof(float));
        float row_f[64];
        for (uint32_t r = 0u; r < N; ++r) {
            for (uint32_t c = 0u; c < K; ++c) row_f[c] = rng_sym(&seed, 0.25f);
            q4_aud_quantize_fitq4_fwht64(row_f, W + (size_t)r * rstride, K);
        }
        for (size_t i = 0u; i < (size_t)M * K; ++i) X[i] = rng_sym(&seed, 0.4f);

        q4_audio_hmx_op_desc_t hdesc;
        memset(&hdesc, 0, sizeof(hdesc));
        hdesc.magic = Q4_AUD_HMX_DESC_MAGIC; hdesc.version = Q4_AUD_HMX_DESC_VERSION;
        hdesc.op = Q4_AUD_HMX_OP_GEMM; hdesc.modality = Q4_HYP_MOD_AUDIO_ASR;
        hdesc.flags = Q4_AUD_HMX_FLAG_AUTO_LEASE; hdesc.qtype = Q4_AUD_QT_FITQ4_FWHT64;
        hdesc.m = M; hdesc.n = N; hdesc.k = K;
        hdesc.a_vaddr = (uint64_t)(uintptr_t)X; hdesc.b_vaddr = (uint64_t)(uintptr_t)W;
        hdesc.out_vaddr = (uint64_t)(uintptr_t)Y_dir;
        CHECK(inproc_cdsp_exec_desc(&cdsp, &hdesc, q4_hyp_host_monotonic_us()) == Q4_HYP_OK,
              "Direct FITQ4_FWHT64 GEMM ok");
        hdesc.out_vaddr = (uint64_t)(uintptr_t)Y_stg;
        q4_hyp_audio_stage_plan_t plan;
        q4_audio_hmx_op_desc_t va32_desc, exec_desc;
        CHECK(q4_hyp_host_audio_stage_plan(&hdesc, &plan) == Q4_HYP_OK &&
              q4_hyp_host_audio_stage_pack(&hdesc, &plan, slab, k_dsp_va, 0ULL, &va32_desc) == Q4_HYP_OK &&
              translate_cdsp32_to_slab(&va32_desc, k_dsp_va, slab_cap, slab, &exec_desc) &&
              inproc_cdsp_exec_desc(&cdsp, &exec_desc, q4_hyp_host_monotonic_us()) == Q4_HYP_OK,
              "Staged FITQ4_FWHT64 GEMM ok");
        q4_hyp_host_audio_stage_unpack(&hdesc, &plan, slab);
        CHECK(memcmp(Y_dir, Y_stg, (size_t)M * N * sizeof(float)) == 0,
              "Staged FITQ4_FWHT64 GEMM 0-ULP identical");
        free(W); free(X); free(Y_dir); free(Y_stg);
    }

    {
        /* MHSA + NeoX RoPE staging (tests extra_vaddr_lo/hi cos+sin contiguous pack!) */
        const uint32_t T = 8u, H = 4u, Dh = 16u, D = H * Dh;
        const size_t qkv_n = (size_t)T * D;
        const size_t half_n = (size_t)T * (Dh >> 1);
        float *Q = (float *)malloc(qkv_n * sizeof(float));
        float *K = (float *)malloc(qkv_n * sizeof(float));
        float *V = (float *)malloc(qkv_n * sizeof(float));
        float *rope = (float *)malloc(2u * half_n * sizeof(float));
        float *O_dir = (float *)calloc(qkv_n, sizeof(float));
        float *O_stg = (float *)calloc(qkv_n, sizeof(float));
        for (size_t i = 0u; i < qkv_n; ++i) {
            Q[i] = rng_sym(&seed, 0.5f);
            K[i] = rng_sym(&seed, 0.5f);
            V[i] = rng_sym(&seed, 0.5f);
        }
        for (size_t i = 0u; i < half_n; ++i) {
            const float ang = (float)i * 0.07f;
            rope[i] = cosf(ang);
            rope[half_n + i] = sinf(ang);
        }

        q4_audio_hmx_op_desc_t hdesc;
        memset(&hdesc, 0, sizeof(hdesc));
        hdesc.magic = Q4_AUD_HMX_DESC_MAGIC; hdesc.version = Q4_AUD_HMX_DESC_VERSION;
        hdesc.op = Q4_AUD_HMX_OP_MHSA; hdesc.modality = Q4_HYP_MOD_AUDIO_ASR;
        hdesc.flags = Q4_AUD_HMX_FLAG_AUTO_LEASE | Q4_AUD_HMX_FLAG_CAUSAL | Q4_AUD_HMX_FLAG_ROPE_NEOX;
        hdesc.m = T; hdesc.n = H; hdesc.k = Dh;
        hdesc.fparam0 = 1.0f / sqrtf((float)Dh);
        hdesc.a_vaddr = (uint64_t)(uintptr_t)Q;
        hdesc.b_vaddr = (uint64_t)(uintptr_t)K;
        hdesc.c_vaddr = (uint64_t)(uintptr_t)V;
        hdesc.extra_vaddr_lo = (uint32_t)((uint64_t)(uintptr_t)rope & 0xFFFFFFFFULL);
        hdesc.extra_vaddr_hi = (uint32_t)((uint64_t)(uintptr_t)rope >> 32);
        hdesc.out_vaddr = (uint64_t)(uintptr_t)O_dir;
        CHECK(inproc_cdsp_exec_desc(&cdsp, &hdesc, q4_hyp_host_monotonic_us()) == Q4_HYP_OK,
              "Direct MHSA+RoPE ok");
        hdesc.out_vaddr = (uint64_t)(uintptr_t)O_stg;
        q4_hyp_audio_stage_plan_t plan;
        q4_audio_hmx_op_desc_t va32_desc, exec_desc;
        CHECK(q4_hyp_host_audio_stage_plan(&hdesc, &plan) == Q4_HYP_OK &&
              plan.extra_bytes == 2u * half_n * sizeof(float) &&
              q4_hyp_host_audio_stage_pack(&hdesc, &plan, slab, k_dsp_va, 0ULL, &va32_desc) == Q4_HYP_OK &&
              translate_cdsp32_to_slab(&va32_desc, k_dsp_va, slab_cap, slab, &exec_desc) &&
              inproc_cdsp_exec_desc(&cdsp, &exec_desc, q4_hyp_host_monotonic_us()) == Q4_HYP_OK,
              "Staged MHSA+RoPE ok");
        q4_hyp_host_audio_stage_unpack(&hdesc, &plan, slab);
        CHECK(memcmp(O_dir, O_stg, qkv_n * sizeof(float)) == 0,
              "Staged MHSA+RoPE 0-ULP identical");
        free(Q); free(K); free(V); free(rope); free(O_dir); free(O_stg);
    }

    {
        /* DWCONV1D + SWIGLU + LAYERNORM staging round-trips */
        const uint32_t T = 16u, D = 32u, Kt = 5u;
        float *X = (float *)malloc((size_t)T * D * sizeof(float));
        float *W = (float *)malloc((size_t)Kt * D * sizeof(float));
        float *B = (float *)malloc(D * sizeof(float));
        float *Y_dir = (float *)calloc((size_t)T * D, sizeof(float));
        float *Y_stg = (float *)calloc((size_t)T * D, sizeof(float));
        for (size_t i = 0u; i < (size_t)T * D; ++i) X[i] = rng_sym(&seed, 0.5f);
        for (size_t i = 0u; i < (size_t)Kt * D; ++i) W[i] = rng_sym(&seed, 0.2f);
        for (size_t i = 0u; i < D; ++i) B[i] = rng_sym(&seed, 0.05f);

        q4_audio_hmx_op_desc_t d;
        memset(&d, 0, sizeof(d));
        d.magic = Q4_AUD_HMX_DESC_MAGIC; d.version = Q4_AUD_HMX_DESC_VERSION;
        d.op = Q4_AUD_HMX_OP_DWCONV1D; d.modality = Q4_HYP_MOD_AUDIO_TTS;
        d.flags = Q4_AUD_HMX_FLAG_AUTO_LEASE | Q4_AUD_HMX_FLAG_CAUSAL | Q4_AUD_HMX_FLAG_EDGE_PAD;
        d.m = T; d.n = D; d.k = Kt; d.param0 = 2u;
        d.a_vaddr = (uint64_t)(uintptr_t)X; d.b_vaddr = (uint64_t)(uintptr_t)W;
        d.c_vaddr = (uint64_t)(uintptr_t)B; d.out_vaddr = (uint64_t)(uintptr_t)Y_dir;
        CHECK(inproc_cdsp_exec_desc(&cdsp, &d, q4_hyp_host_monotonic_us()) == Q4_HYP_OK, "Direct DWCONV1D ok");
        d.out_vaddr = (uint64_t)(uintptr_t)Y_stg;
        q4_hyp_audio_stage_plan_t plan;
        q4_audio_hmx_op_desc_t va32_d, ed;
        CHECK(q4_hyp_host_audio_stage_plan(&d, &plan) == Q4_HYP_OK &&
              q4_hyp_host_audio_stage_pack(&d, &plan, slab, k_dsp_va, 0ULL, &va32_d) == Q4_HYP_OK &&
              translate_cdsp32_to_slab(&va32_d, k_dsp_va, slab_cap, slab, &ed) &&
              inproc_cdsp_exec_desc(&cdsp, &ed, q4_hyp_host_monotonic_us()) == Q4_HYP_OK, "Staged DWCONV1D ok");
        q4_hyp_host_audio_stage_unpack(&d, &plan, slab);
        CHECK(memcmp(Y_dir, Y_stg, (size_t)T * D * sizeof(float)) == 0, "Staged DWCONV1D 0-ULP identical");

        /* SWIGLU */
        memset(&d, 0, sizeof(d));
        d.magic = Q4_AUD_HMX_DESC_MAGIC; d.version = Q4_AUD_HMX_DESC_VERSION;
        d.op = Q4_AUD_HMX_OP_SWIGLU; d.modality = Q4_HYP_MOD_AUDIO_ASR;
        d.flags = Q4_AUD_HMX_FLAG_AUTO_LEASE; d.m = T * D;
        d.a_vaddr = (uint64_t)(uintptr_t)X; d.b_vaddr = (uint64_t)(uintptr_t)Y_dir;
        float *S_dir = (float *)calloc((size_t)T * D, sizeof(float));
        d.out_vaddr = (uint64_t)(uintptr_t)S_dir;
        CHECK(inproc_cdsp_exec_desc(&cdsp, &d, q4_hyp_host_monotonic_us()) == Q4_HYP_OK, "Direct SWIGLU ok");
        d.out_vaddr = (uint64_t)(uintptr_t)Y_stg;
        CHECK(q4_hyp_host_audio_stage_plan(&d, &plan) == Q4_HYP_OK &&
              q4_hyp_host_audio_stage_pack(&d, &plan, slab, k_dsp_va, 0ULL, &va32_d) == Q4_HYP_OK &&
              translate_cdsp32_to_slab(&va32_d, k_dsp_va, slab_cap, slab, &ed) &&
              inproc_cdsp_exec_desc(&cdsp, &ed, q4_hyp_host_monotonic_us()) == Q4_HYP_OK, "Staged SWIGLU ok");
        q4_hyp_host_audio_stage_unpack(&d, &plan, slab);
        CHECK(memcmp(S_dir, Y_stg, (size_t)T * D * sizeof(float)) == 0, "Staged SWIGLU 0-ULP identical");

        /* LAYERNORM */
        memset(&d, 0, sizeof(d));
        d.magic = Q4_AUD_HMX_DESC_MAGIC; d.version = Q4_AUD_HMX_DESC_VERSION;
        d.op = Q4_AUD_HMX_OP_LAYERNORM; d.modality = Q4_HYP_MOD_AUDIO_TTS;
        d.flags = Q4_AUD_HMX_FLAG_AUTO_LEASE; d.m = T; d.n = D; d.fparam0 = 1e-6f;
        d.a_vaddr = (uint64_t)(uintptr_t)X; d.b_vaddr = (uint64_t)(uintptr_t)W;
        d.c_vaddr = (uint64_t)(uintptr_t)B; d.out_vaddr = (uint64_t)(uintptr_t)S_dir;
        CHECK(inproc_cdsp_exec_desc(&cdsp, &d, q4_hyp_host_monotonic_us()) == Q4_HYP_OK, "Direct LAYERNORM ok");
        d.out_vaddr = (uint64_t)(uintptr_t)Y_stg;
        CHECK(q4_hyp_host_audio_stage_plan(&d, &plan) == Q4_HYP_OK &&
              q4_hyp_host_audio_stage_pack(&d, &plan, slab, k_dsp_va, 0ULL, &va32_d) == Q4_HYP_OK &&
              translate_cdsp32_to_slab(&va32_d, k_dsp_va, slab_cap, slab, &ed) &&
              inproc_cdsp_exec_desc(&cdsp, &ed, q4_hyp_host_monotonic_us()) == Q4_HYP_OK, "Staged LAYERNORM ok");
        q4_hyp_host_audio_stage_unpack(&d, &plan, slab);
        CHECK(memcmp(S_dir, Y_stg, (size_t)T * D * sizeof(float)) == 0, "Staged LAYERNORM 0-ULP identical");

        free(X); free(W); free(B); free(Y_dir); free(Y_stg); free(S_dir);
    }

    /* (C) Verify < 1 ms on_barge_in_cb mirror callback on bridge */
    {
        q4_hyp_host_coord_t coord;
        CHECK(q4_hyp_host_init(&coord, (uintptr_t)cdsp.vtcm_buf, cdsp.vtcm_bytes,
                               NULL, NULL, NULL, 2000u) == Q4_HYP_OK, "Init coord for barge-in mirror");
        q4_hyp_host_audio_bridge_t br;
        CHECK(q4_hyp_host_audio_bridge_init(&br, &coord, inproc_cdsp_submit_cmd,
                                            &cdsp, 710u, 25u) == Q4_HYP_OK, "Init bridge for barge-in mirror");
        atomic_store(&g_barge_cb_val, 0u);
        atomic_store(&g_barge_cb_cnt, 0u);
        br.on_barge_in_cb = test_on_barge_in_cb;
        q4_hyp_host_audio_bridge_signal_barge_in(&br);
        CHECK(atomic_load(&g_barge_cb_val) == 1u && atomic_load(&g_barge_cb_cnt) == 1u,
              "signal_barge_in mirrors 1u to CDSP transport callback");
        q4_hyp_host_audio_bridge_clear_barge_in(&br);
        CHECK(atomic_load(&g_barge_cb_val) == 0u && atomic_load(&g_barge_cb_cnt) == 2u,
              "clear_barge_in mirrors 0u to CDSP transport callback");
        (void)q4_hyp_host_destroy(&coord);
    }

    free(slab);
    inproc_cdsp_destroy(&cdsp);
}

static void test_p1_1_polyphase_resampler(void) {
    /* Fail-closed arg validation */
    float dummy[8] = { 0.0f };
    float *out = NULL;
    size_t n_out = 0u;
    CHECK(q4_tts_supertonic3_resample_f32(NULL, 8u, 44100u, 24000u, &out, &n_out) == Q4_AUD_ERR_ARG,
          "resample(NULL) fails closed");
    CHECK(q4_tts_supertonic3_resample_f32(dummy, 0u, 44100u, 24000u, &out, &n_out) == Q4_AUD_ERR_ARG,
          "resample(n=0) fails closed");
    CHECK(q4_tts_supertonic3_resample_f32(dummy, 8u, 0u, 24000u, &out, &n_out) == Q4_AUD_ERR_ARG,
          "resample(sr_in=0) fails closed");

    /* 1. Native 44.1 kHz exact 0-ULP bypass */
    const size_t n_in = 22050u; /* 0.5 s @ 44.1 kHz */
    float *sig = (float *)malloc(n_in * sizeof(float));
    CHECK(sig != NULL, "Alloc 0.5 s speech-band test tone");
    for (size_t i = 0u; i < n_in; ++i) {
        const double t = (double)i / 44100.0;
        sig[i] = (float)(0.45 * sin(2.0 * M_PI * 300.0 * t) +
                         0.35 * sin(2.0 * M_PI * 1100.0 * t) +
                         0.20 * sin(2.0 * M_PI * 3400.0 * t));
    }

    CHECK(q4_tts_supertonic3_resample_f32(sig, n_in, 44100u, 44100u, &out, &n_out) == Q4_AUD_OK &&
          out != NULL && n_out == n_in && memcmp(out, sig, n_in * sizeof(float)) == 0,
          "Native 44.1 kHz bypass is 0-ULP exact (n=%zu)", n_out);
    free(out); out = NULL;

    /* 2. Passband fidelity: 44.1k -> 24k, 44.1k -> 16k, and general 44.1k -> 22050 */
    const uint32_t target_srs[3] = { 24000u, 16000u, 22050u };
    for (size_t ti = 0u; ti < 3u; ++ti) {
        const uint32_t sr = target_srs[ti];
        CHECK(q4_tts_supertonic3_resample_f32(sig, n_in, 44100u, sr, &out, &n_out) == Q4_AUD_OK &&
              out != NULL && n_out > 1000u,
              "Resample 44.1k -> %u Hz succeeds (n_out=%zu)", sr, n_out);

        float *ref = (float *)malloc(n_out * sizeof(float));
        for (size_t i = 0u; i < n_out; ++i) {
            const double t = (double)i / (double)sr;
            ref[i] = (float)(0.45 * sin(2.0 * M_PI * 300.0 * t) +
                             0.35 * sin(2.0 * M_PI * 1100.0 * t) +
                             0.20 * sin(2.0 * M_PI * 3400.0 * t));
        }
        /* Evaluate steady-state interior (skip 32-sample edge transient) */
        const size_t margin = 32u;
        const size_t eval_n = n_out - 2u * margin;
        const double cos_v = cosine_f32(ref + margin, out + margin, eval_n);
        const double snr_v = snr_db_f32(ref + margin, out + margin, eval_n);
        CHECK(cos_v >= 0.9999 && snr_v >= 55.0,
              "Polyphase 44.1k -> %u Hz fidelity: cos=%.6f (>=0.9999), SNR=%.2f dB (>=55 dB)",
              sr, cos_v, snr_v);
        free(ref);
        free(out); out = NULL;
    }

    /* 3. Stopband anti-aliasing rejection (15 kHz -> 24 kHz & 11 kHz -> 16 kHz) */
    const struct { double freq; uint32_t sr; } alias_cases[2] = {
        { 15000.0, 24000u },
        { 11000.0, 16000u }
    };
    for (size_t ai = 0u; ai < 2u; ++ai) {
        for (size_t i = 0u; i < n_in; ++i) {
            sig[i] = (float)sin(2.0 * M_PI * alias_cases[ai].freq * ((double)i / 44100.0));
        }
        CHECK(q4_tts_supertonic3_resample_f32(sig, n_in, 44100u, alias_cases[ai].sr,
                                              &out, &n_out) == Q4_AUD_OK && out != NULL,
              "Stopband resample %.0f Hz -> %u Hz succeeds", alias_cases[ai].freq, alias_cases[ai].sr);
        const size_t margin = 32u;
        double e_in = 0.0, e_out = 0.0;
        for (size_t i = margin; i + margin < n_in; ++i) e_in += (double)sig[i] * (double)sig[i];
        for (size_t i = margin; i + margin < n_out; ++i) e_out += (double)out[i] * (double)out[i];
        const double rms_in  = sqrt(e_in / (double)(n_in - 2u * margin));
        const double rms_out = sqrt(e_out / (double)(n_out - 2u * margin));
        const double rej_db  = 20.0 * log10((rms_in + 1e-12) / (rms_out + 1e-12));
        CHECK(rej_db >= 45.0,
              "Stopband alias rejection (%.0f Hz -> %u Hz): %.2f dB (>= 45 dB)",
              alias_cases[ai].freq, alias_cases[ai].sr, rej_db);
        free(out); out = NULL;
    }

    /* 4. Unity DC gain check */
    for (size_t i = 0u; i < 4096u; ++i) sig[i] = 1.0f;
    CHECK(q4_tts_supertonic3_resample_f32(sig, 4096u, 44100u, 24000u, &out, &n_out) == Q4_AUD_OK,
          "DC gain resample succeeds");
    double max_dc_err = 0.0;
    for (size_t i = 32u; i + 32u < n_out; ++i) {
        const double e = fabs((double)out[i] - 1.0);
        if (e > max_dc_err) max_dc_err = e;
    }
    CHECK(max_dc_err < 1e-5, "Unity DC gain max_err=%.2e (< 1e-5)", max_dc_err);
    free(out);
    free(sig);
}

static void test_p1_1_chunked_vocoder_streaming_and_bargein(const char *st3_path) {
    q4_audio_npu_unregister_backend();

    char err[256] = {0};
    q4_tts_st3_ctx_t *st3 = NULL;
    CHECK(q4_tts_supertonic3_open(st3_path, true, 2, &st3, err, sizeof(err)) == Q4_AUD_OK && st3 != NULL,
          "Open Supertonic-3 pack for chunked vocoder test: %s", err);

    const uint32_t test_srs[3] = { 44100u, 24000u, 16000u };
    uint32_t full_voc_chunks_44k = 0u;

    for (size_t si = 0u; si < 3u; ++si) {
        const uint32_t sr = test_srs[si];
        q4_tts_st3_params_t prm;
        q4_tts_supertonic3_default_params(&prm);
        prm.voice = "F1";
        prm.lang  = "en";
        prm.seed  = 9090ULL;
        prm.target_sample_rate = sr;

        int16_t *batch_pcm = NULL;
        size_t batch_n = 0u;
        uint32_t batch_sr = 0u;
        q4_tts_stats_t bstats;
        CHECK(q4_tts_supertonic3_synthesize_pcm16(st3, "Chunked causal vocoder streaming test.",
                                                  &prm, &batch_pcm, &batch_n, &batch_sr, &bstats) == Q4_AUD_OK &&
              batch_pcm != NULL && batch_n > 0u && batch_sr == sr,
              "Batch synthesize_pcm16 @ %u Hz succeeds (n=%zu)", sr, batch_n);

        stream_cap_t cap;
        memset(&cap, 0, sizeof(cap));
        q4_tts_stats_t sstats;
        CHECK(q4_tts_supertonic3_synthesize_stream(st3, "Chunked causal vocoder streaming test.",
                                                   &prm, stream_cap_cb, &cap, &sstats) == Q4_AUD_OK,
              "Chunked synthesize_stream @ %u Hz succeeds", sr);

        CHECK(cap.sr == sr && cap.len == batch_n && cap.final_count == 1u &&
              cap.pcm != NULL && batch_pcm != NULL &&
              memcmp(cap.pcm, batch_pcm, batch_n * sizeof(int16_t)) == 0,
              "Chunked stream @ %u Hz is 0-ULP bit-identical to batch (n=%zu, cbs=%u, final=%u)",
              sr, cap.len, cap.cb_count, cap.final_count);

        double ttfa_ms = 0.0;
        uint32_t voc_chunks = 0u;
        bool native_bypass = false;
        CHECK(q4_tts_supertonic3_get_last_stream_stats(st3, &ttfa_ms, &voc_chunks, &native_bypass) == true,
              "get_last_stream_stats returns true @ %u Hz", sr);
        CHECK(voc_chunks >= 2u, "Chunked vocoder emitted multiple chunks (%u >= 2) @ %u Hz",
              voc_chunks, sr);
        CHECK(ttfa_ms > 0.0 && ttfa_ms <= sstats.elapsed_ms + 0.5,
              "TTFA=%.2f ms <= total=%.2f ms @ %u Hz", ttfa_ms, sstats.elapsed_ms, sr);
        CHECK(native_bypass == (sr == 44100u),
              "native_44k_bypass=%d matches target_sr=%u", (int)native_bypass, sr);
        if (sr == 44100u) full_voc_chunks_44k = voc_chunks;

        free(cap.pcm);
        free(batch_pcm);
    }

    /* Barge-in abort Case A: callback returns false on 1st 20 ms callback */
    {
        q4_tts_st3_params_t prm;
        q4_tts_supertonic3_default_params(&prm);
        prm.voice = "F1"; prm.lang = "en"; prm.seed = 9090ULL; prm.target_sample_rate = 44100u;

        stream_cap_t cap;
        memset(&cap, 0, sizeof(cap));
        cap.abort_after_cb = 1u;
        int rc = q4_tts_supertonic3_synthesize_stream(st3, "Chunked causal vocoder streaming test.",
                                                      &prm, stream_cap_cb, &cap, NULL);
        double ttfa_ms = 0.0;
        uint32_t abort_chunks = 0u;
        bool nb = false;
        (void)q4_tts_supertonic3_get_last_stream_stats(st3, &ttfa_ms, &abort_chunks, &nb);
        CHECK(rc == Q4_AUD_ERR_ABORT && cap.cb_count == 1u &&
              abort_chunks == 1u && abort_chunks < full_voc_chunks_44k,
              "Callback barge-in stops vocoder at chunk 1 (%u < %u full chunks)",
              abort_chunks, full_voc_chunks_44k);
        free(cap.pcm);
    }

    /* Barge-in abort Case B: atomic q4_tts_supertonic3_request_abort during callback 1 */
    {
        q4_tts_st3_params_t prm;
        q4_tts_supertonic3_default_params(&prm);
        prm.voice = "M2"; prm.lang = "en"; prm.seed = 9090ULL; prm.target_sample_rate = 24000u;

        stream_cap_t cap;
        memset(&cap, 0, sizeof(cap));
        cap.atomic_abort_ctx = st3;
        int rc = q4_tts_supertonic3_synthesize_stream(st3, "Chunked causal vocoder streaming test.",
                                                      &prm, stream_cap_cb, &cap, NULL);
        double ttfa_ms = 0.0;
        uint32_t abort_chunks = 0u;
        bool nb = false;
        (void)q4_tts_supertonic3_get_last_stream_stats(st3, &ttfa_ms, &abort_chunks, &nb);
        CHECK(rc == Q4_AUD_ERR_ABORT && abort_chunks < full_voc_chunks_44k,
              "Atomic barge-in stops 24 kHz streaming vocoder early (%u < %u chunks)",
              abort_chunks, full_voc_chunks_44k);
        free(cap.pcm);
    }

    /* Verify MADV_DONTNEED trims scratch & persistent pool still works cleanly afterwards */
    q4_tts_supertonic3_advise_dontneed(st3);
    {
        q4_tts_st3_params_t prm;
        q4_tts_supertonic3_default_params(&prm);
        prm.voice = "M1"; prm.lang = "ar"; prm.seed = 777ULL; prm.target_sample_rate = 24000u;
        stream_cap_t cap;
        memset(&cap, 0, sizeof(cap));
        int rc = q4_tts_supertonic3_synthesize_stream(
            st3, "\xd9\x85\xd9\x8e\xd8\xb1\xd9\x92\xd8\xad\xd9\x8e\xd8\xa8\xd9\x8b\xd8\xa7",
            &prm, stream_cap_cb, &cap, NULL);
        CHECK(rc == Q4_AUD_OK && cap.len > 0u && cap.final_count == 1u,
              "Post-advise_dontneed Arabic Tashkeel streaming succeeds (n=%zu)", cap.len);
        free(cap.pcm);
    }

    q4_tts_supertonic3_close(st3);
}

/* =========================================================================
 * 5. Multi-Threaded TSan Torture (Auto-Wire + Persistent Pool + Resampler)
 * ========================================================================= */

typedef struct tsan_arg_s {
    const char *st3_path;
    uint32_t    tid;
    bool        ok;
} tsan_arg_t;

static void *tsan_worker(void *arg) {
    tsan_arg_t *a = (tsan_arg_t *)arg;
    char err[256] = {0};
    q4_tts_st3_ctx_t *ctx = NULL;
    if (q4_tts_supertonic3_open(a->st3_path, true, 2, &ctx, err, sizeof(err)) != Q4_AUD_OK || !ctx) {
        a->ok = false;
        return NULL;
    }
    bool ok = true;
    for (int it = 0; it < 3 && ok; ++it) {
        (void)q4_audio_npu_auto_acquire();
        q4_tts_st3_params_t prm;
        q4_tts_supertonic3_default_params(&prm);
        prm.voice = (a->tid & 1u) ? "F2" : "M3";
        prm.lang  = "en";
        prm.seed  = 1000ULL + (uint64_t)a->tid * 37ULL + (uint64_t)it;
        prm.target_sample_rate = (it == 0) ? 44100u : ((it == 1) ? 24000u : 16000u);

        stream_cap_t cap;
        memset(&cap, 0, sizeof(cap));
        int rc = q4_tts_supertonic3_synthesize_stream(ctx, "Concurrent TSan streaming.", &prm,
                                                      stream_cap_cb, &cap, NULL);
        ok &= (rc == Q4_AUD_OK && cap.len > 0u && cap.final_count == 1u);
        free(cap.pcm);
        q4_audio_npu_auto_release();
    }
    q4_tts_supertonic3_close(ctx);
    a->ok = ok;
    return NULL;
}

static void test_tsan_concurrent_autowire_and_streaming(const char *st3_path) {
    inproc_cdsp_t cdsp;
    CHECK(inproc_cdsp_init(&cdsp) == 0, "Init CDSP for TSan stress");
    setenv("HARMONY_VOICE_NPU_OFFLOAD", "1", 1);
    q4_hyp_host_audio_runtime_set_test_transport(inproc_cdsp_submit_cmd, &cdsp,
                                                 Q4_HYP_VTCM_8MB_BYTES);

    pthread_t th[4];
    tsan_arg_t args[4];
    for (uint32_t i = 0u; i < 4u; ++i) {
        args[i].st3_path = st3_path;
        args[i].tid      = i;
        args[i].ok       = false;
        CHECK(pthread_create(&th[i], NULL, tsan_worker, &args[i]) == 0,
              "Spawn TSan worker %u", i);
    }
    for (uint32_t i = 0u; i < 4u; ++i) {
        (void)pthread_join(th[i], NULL);
        CHECK(args[i].ok == true, "TSan worker %u completed cleanly", i);
    }

    CHECK(atomic_load(&cdsp.exec_ops) > 0ULL,
          "TSan stress exercised live CDSP ops (exec_ops=%llu > 0)",
          (unsigned long long)atomic_load(&cdsp.exec_ops));
    CHECK(q4_audio_npu_is_available() == false, "Post-TSan NPU backend cleanly unregistered");
    CHECK(q4_hyp_host_audio_runtime_is_active() == false, "Post-TSan CDSP runtime cleanly closed");

    unsetenv("HARMONY_VOICE_NPU_OFFLOAD");
    q4_hyp_host_audio_runtime_set_test_transport(NULL, NULL, 0u);
    inproc_cdsp_destroy(&cdsp);
}

/* Regression for [P0-1]: Q8_0_G32 GEMM across varying clamped worker counts
 * (e.g., N=128 -> nt=4 -> want_workers=3, followed by voc.head2 N=2, K=128,
 * M>=1100 -> M*N*K >= 281600 -> nt=2 -> want_workers=1, then back to nt=4!).
 * Must NEVER tear down xq_buf/xs_buf scratch while st3_gemm holds live Xq/Xs
 * pointers, and must match 1-thread output 0-ULP! */
static void test_p0_1_pool_varying_nt_uaf_guard(void) {
    char narrow_path[256];
    snprintf(narrow_path, sizeof(narrow_path), "/tmp/harmony_v41_gap1_narrow_%ld.q4aud", (long)getpid());
    /* base_chunk=2, voc_hh=128, dp_bias=-2.8f => dur~0.06s => t_lat~660 => T_voc~1320
     * => voc.head2 M*N*K = 1320 * 2 * 128 = 337,920 >= 262,144 with N=2 (< n_threads=4)! */
    CHECK(build_st3_test_pack_ex(narrow_path, 2u, 128u, -2.8f),
          "Build narrow-head Supertonic-3 pack (N=2, K=128, T_voc>=1100)");

    q4_audio_npu_unregister_backend();
    char err[256] = {0};
    q4_tts_st3_ctx_t *ctx4 = NULL;
    q4_tts_st3_ctx_t *ctx1 = NULL;
    CHECK(q4_tts_supertonic3_open(narrow_path, true, 4, &ctx4, err, sizeof(err)) == Q4_AUD_OK && ctx4 != NULL,
          "Open narrow-head pack with 4T: %s", err);
    CHECK(q4_tts_supertonic3_open(narrow_path, true, 1, &ctx1, err, sizeof(err)) == Q4_AUD_OK && ctx1 != NULL,
          "Open narrow-head pack with 1T: %s", err);

    q4_tts_st3_params_t prm;
    q4_tts_supertonic3_default_params(&prm);
    prm.voice = "M1";
    prm.lang  = "en";
    prm.steps = 1u;
    prm.seed  = 7777ULL;
    prm.target_sample_rate = 44100u;

    float *f1 = NULL, *f4_a = NULL, *f4_b = NULL;
    size_t n1 = 0u, n4_a = 0u, n4_b = 0u;
    uint32_t sr1 = 0u, sr4_a = 0u, sr4_b = 0u;
    CHECK(ctx1 && q4_tts_supertonic3_synthesize_f32(ctx1, "Varying nt pool guard.", &prm,
                                                    &f1, &n1, &sr1, NULL) == Q4_AUD_OK &&
          f1 != NULL && n1 >= 2048u,
          "1T reference synthesis succeeds (n=%zu)", n1);
    /* Run 4T TWICE back-to-back to exercise 4 -> 2 -> 4 -> 2 worker reuse with live Q8 scratch! */
    CHECK(ctx4 && q4_tts_supertonic3_synthesize_f32(ctx4, "Varying nt pool guard.", &prm,
                                                    &f4_a, &n4_a, &sr4_a, NULL) == Q4_AUD_OK &&
          f1 != NULL && f4_a != NULL && n4_a == n1 && memcmp(f4_a, f1, n1 * sizeof(float)) == 0,
          "4T pass #1 (nt 4->2) is 0-ULP identical to 1T with zero UAF (n=%zu)", n4_a);
    CHECK(ctx4 && q4_tts_supertonic3_synthesize_f32(ctx4, "Varying nt pool guard.", &prm,
                                                    &f4_b, &n4_b, &sr4_b, NULL) == Q4_AUD_OK &&
          f1 != NULL && f4_b != NULL && n4_b == n1 && memcmp(f4_b, f1, n1 * sizeof(float)) == 0,
          "4T pass #2 (nt 2->4->2) is 0-ULP identical to 1T with zero UAF (n=%zu)", n4_b);

    free(f1);
    free(f4_a);
    free(f4_b);
    q4_tts_supertonic3_close(ctx4);
    q4_tts_supertonic3_close(ctx1);
    (void)unlink(narrow_path);
}

/* Regression for Issue #328 Bullet #3 [P1]: when Supertonic-3 fused NPU subgraph
 * is preempted (Q4_ERR_AUDIO_PREEMPTED) or transiently unavailable (Q4_ERR_INTERNAL),
 * fallback MUST execute directly on fast ARM64/CPU with ZERO legacy per-op NPU calls
 * (eliminating the ~1,750-1,976 x 20 ms = ~35 s stall!), while legacy v4.1 CDSP
 * returning Q4_ERR_INVALID_ARG still falls back cleanly to legacy per-op NPU. */
static void test_v42_issue328_preempt_no_per_op_stall(const char *st3_path) {
    q4_audio_npu_unregister_backend();
    char err[256] = {0};
    q4_tts_st3_ctx_t *st3 = NULL;
    CHECK(q4_tts_supertonic3_open(st3_path, true, 2, &st3, err, sizeof(err)) == Q4_AUD_OK && st3 != NULL,
          "#328-3 open Supertonic-3 pack: %s", err);

    q4_tts_st3_params_t prm;
    q4_tts_supertonic3_default_params(&prm);
    prm.voice = "M1";
    prm.lang  = "en";
    prm.seed  = 3280ULL;

    float *cpu_f32 = NULL;
    size_t cpu_n = 0u;
    uint32_t cpu_sr = 0u;
    CHECK(st3 && q4_tts_supertonic3_synthesize_f32(st3, "Preempt zero stall check.", &prm,
                                                   &cpu_f32, &cpu_n, &cpu_sr, NULL) == Q4_AUD_OK &&
          cpu_f32 != NULL && cpu_n > 0u,
          "#328-3 CPU reference synthesis succeeds");

    inproc_cdsp_t cdsp;
    CHECK(inproc_cdsp_init(&cdsp) == 0, "#328-3 init inproc CDSP");
    setenv("HARMONY_VOICE_NPU_OFFLOAD", "1", 1);
    q4_hyp_host_audio_runtime_set_test_transport(inproc_cdsp_submit_cmd, &cdsp, Q4_HYP_VTCM_8MB_BYTES);
    CHECK(q4_audio_npu_auto_acquire() == true, "#328-3 auto_acquire live CDSP");

    /* Case A: Fused VE preempted -> straight to CPU with ZERO per-op NPU calls! */
    atomic_store(&cdsp.fused_override_status, Q4_ERR_AUDIO_PREEMPTED);
    atomic_store(&cdsp.exec_ops, 0ULL);
    q4_audio_npu_reset_stats();
    float *pcm_p = NULL;
    size_t n_p = 0u;
    uint32_t sr_p = 0u;
    CHECK(st3 && q4_tts_supertonic3_synthesize_f32(st3, "Preempt zero stall check.", &prm,
                                                   &pcm_p, &n_p, &sr_p, NULL) == Q4_AUD_OK &&
          pcm_p != NULL && n_p == cpu_n && memcmp(pcm_p, cpu_f32, cpu_n * sizeof(float)) == 0,
          "#328-3 PREEMPT fallback produces 0-ULP bit-identical CPU audio");
    q4_audio_npu_stats_t st;
    q4_audio_npu_get_stats(&st);
    CHECK(st.npu_calls_ok == 0ULL && st.cpu_fallbacks == 0ULL && st.preempt_fallbacks == 0ULL &&
          st.gemm_ok == 0ULL && st.dwconv_ok == 0ULL && st.layernorm_ok == 0ULL &&
          atomic_load(&cdsp.exec_ops) == 1ULL,
          "#328-3 PREEMPT fallback emits 0 legacy per-op NPU calls (exec_ops=%llu, ok=%llu, fb=%llu, pf=%llu)",
          (unsigned long long)atomic_load(&cdsp.exec_ops),
          (unsigned long long)st.npu_calls_ok,
          (unsigned long long)st.cpu_fallbacks,
          (unsigned long long)st.preempt_fallbacks);
    free(pcm_p);

    /* Case B: Fused VE transient UNAVAIL -> straight to CPU with ZERO per-op NPU calls! */
    atomic_store(&cdsp.fused_override_status, Q4_ERR_INTERNAL);
    atomic_store(&cdsp.exec_ops, 0ULL);
    q4_audio_npu_reset_stats();
    float *pcm_u = NULL;
    size_t n_u = 0u;
    uint32_t sr_u = 0u;
    CHECK(st3 && q4_tts_supertonic3_synthesize_f32(st3, "Preempt zero stall check.", &prm,
                                                   &pcm_u, &n_u, &sr_u, NULL) == Q4_AUD_OK &&
          pcm_u != NULL && n_u == cpu_n && memcmp(pcm_u, cpu_f32, cpu_n * sizeof(float)) == 0,
          "#328-3 UNAVAIL fallback produces 0-ULP bit-identical CPU audio");
    q4_audio_npu_get_stats(&st);
    CHECK(st.npu_calls_ok == 0ULL && st.cpu_fallbacks == 0ULL && st.preempt_fallbacks == 0ULL &&
          atomic_load(&cdsp.exec_ops) == 1ULL,
          "#328-3 UNAVAIL fallback emits 0 legacy per-op NPU calls (exec_ops=%llu, ok=%llu, fb=%llu, pf=%llu)",
          (unsigned long long)atomic_load(&cdsp.exec_ops),
          (unsigned long long)st.npu_calls_ok,
          (unsigned long long)st.cpu_fallbacks,
          (unsigned long long)st.preempt_fallbacks);
    free(pcm_u);

    /* Case C: Legacy v4.1 CDSP (Q4_ERR_INVALID_ARG) still falls back cleanly to per-op NPU */
    atomic_store(&cdsp.fused_override_status, 0);
    atomic_store(&cdsp.exec_ops, 0ULL);
    q4_audio_npu_reset_stats();
    float *pcm_l = NULL;
    size_t n_l = 0u;
    uint32_t sr_l = 0u;
    CHECK(st3 && q4_tts_supertonic3_synthesize_f32(st3, "Preempt zero stall check.", &prm,
                                                   &pcm_l, &n_l, &sr_l, NULL) == Q4_AUD_OK &&
          pcm_l != NULL && n_l == cpu_n,
          "#328-3 Legacy v4.1 UNSUPPORTED fallback succeeds");
    q4_audio_npu_get_stats(&st);
    CHECK(st.npu_calls_ok > 0ULL && st.gemm_ok > 0ULL && st.dwconv_ok > 0ULL && st.layernorm_ok > 0ULL,
          "#328-3 Legacy v4.1 UNSUPPORTED cleanly uses per-op NPU (ok=%llu)",
          (unsigned long long)st.npu_calls_ok);
    free(pcm_l);

    q4_tts_supertonic3_close(st3);
    q4_audio_npu_auto_release();
    unsetenv("HARMONY_VOICE_NPU_OFFLOAD");
    q4_hyp_host_audio_runtime_set_test_transport(NULL, NULL, 0u);
    inproc_cdsp_destroy(&cdsp);
    free(cpu_f32);
}

int main(void) {
    char st3_path[256];
    snprintf(st3_path, sizeof(st3_path), "/tmp/harmony_v41_gap1_st3_%ld.q4aud", (long)getpid());
    CHECK(build_st3_test_pack(st3_path), "Build synthetic multi-chunk Supertonic-3 .q4aud pack");

    test_gap1_env_parsing();
    test_gap1_graceful_fallback_and_autowire(st3_path);
    test_gap1_stage_pack_unpack_and_barge_mirror();
    test_p1_1_polyphase_resampler();
    test_p1_1_chunked_vocoder_streaming_and_bargein(st3_path);
    test_p0_1_pool_varying_nt_uaf_guard();
    test_v42_issue328_preempt_no_per_op_stall(st3_path);
    test_tsan_concurrent_autowire_and_streaming(st3_path);

    (void)unlink(st3_path);

    printf("test_v41_voice_gap1_st3: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
