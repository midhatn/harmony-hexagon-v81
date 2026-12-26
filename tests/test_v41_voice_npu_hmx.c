/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * tests/test_v41_voice_npu_hmx.c — End-to-End Verification for Harmony v4.1
 *                                  Track 5C-Audio: Live Hexagon NPU Audio Offload
 *                                  (dsp/q4_audio_hmx.c + Single-PD CDSP Hypervisor)
 *
 * Proves verbatim end-to-end across all 3 voice superstack models via an
 * in-process Single-PD CDSP transport wired to the REAL dsp/q4_cdsp_hypervisor.c
 * + dsp/q4_audio_hmx.c kernels and src/q4_cdsp_hypervisor_host.c bridge:
 *   1. Cohere Transcribe 2.0 (FITQ4_FWHT64 + Q8_0_G32 + DWConv1d K=9 + MHSA + SwiGLU):
 *      0 token/text diff vs CPU golden, NPU GEMM/DWConv/MHSA/SwiGLU offload active!
 *   2. Supertonic-3 (model_kind=5, dilated edge-padded DWConv1d + Q8_0 Flow-Matching +
 *      LayerNorm): stacked Q8_0 W8A16 vs CPU W8A8 cos >= 0.9999, per-layer F32
 *      cos >= 0.999999 & Q8_0 cos >= 0.999985, PLUS < 1 ms external barge-in abort!
 *   3. Smart Turn v3.2 (Q4ST v1, I8_PER_ROW Whisper encoder + MHSA + LayerNorm):
 *      |eot_npu - eot_cpu| < 1e-4 vs CPU golden, HMX streaming tile offload active!
 *   4. Lossless automatic CPU fallback under:
 *      (a) disabled NPU bridge, (b) active high-priority LLM lease contention,
 *      (c) live DSP cooperative <= 20 ms preemption (Q4_ERR_AUDIO_PREEMPTED).
 *   5. #2095 zero HMX/HVX power-off invariant across 20 DCVS/CENG MIN idle cycles,
 *      plus VAD speech-onset barge-in (q4_vad_step_ex) & pipeline HEXAGON_HTP abort.
 *   6. 4-thread concurrent TSan + ASan/LSan/UBSan stress across Cohere 2.0,
 *      Supertonic-3, Smart Turn v3.2, and live LLM lease preemption!
 */

#define _GNU_SOURCE

#include "q4_audio_format.h"
#include "q4_audio_pipeline.h"
#include "q4_tts_supertonic3.h"
#include "q4_eager_duplex.h"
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

static double cosine_i16(const int16_t *a, const int16_t *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    return dot / (sqrt(na * nb) + 1e-30);
}

static void gen_speech_pcm16(int16_t *dst, size_t n, uint64_t offset, float amp) {
    for (size_t i = 0u; i < n; ++i) {
        const double t = (double)(offset + i) / 16000.0;
        const double v = (double)amp * (0.50 * sin(2.0 * M_PI * 310.0 * t)
                                      + 0.30 * sin(2.0 * M_PI * 770.0 * t)
                                      + 0.15 * sin(2.0 * M_PI * 1490.0 * t)
                                      + 0.05 * sin(2.0 * M_PI * 2410.0 * t));
        long q = lrint(v * 32767.0);
        if (q >  32767L) q =  32767L;
        if (q < -32768L) q = -32768L;
        dst[i] = (int16_t)q;
    }
}

/* =========================================================================
 * 1. In-Process Single-PD CDSP Transport Harness (Real dsp/q4_cdsp_hypervisor.c
 *    + Real dsp/q4_audio_hmx.c Kernels + #2095 Vote Accounting)
 * ========================================================================= */

typedef struct inproc_cdsp_s {
    pthread_mutex_t      mu;
    uint8_t             *vtcm_buf;
    uint32_t             vtcm_bytes;
    q4_hyp_shm_ctrl_t    shm;
    q4_cdsp_hypervisor_t hyp;
    q4_hyp_lease_t       active_lease;
    bool                 lease_held;
    _Atomic int          inject_preempt_mode;
    _Atomic uint64_t     exec_ops;
    _Atomic uint64_t     ctrl_ops;
    _Atomic uint64_t     preempt_returns;
    _Atomic uint64_t     abort_returns;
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
    if (cdsp->lease_held) {
        (void)q4_hyp_release_lease(&cdsp->hyp, &cdsp->active_lease, q4_hyp_host_monotonic_us());
        cdsp->lease_held = false;
    }
    (void)q4_hyp_shutdown(&cdsp->hyp);
    free(cdsp->vtcm_buf);
    cdsp->vtcm_buf = NULL;
    pthread_mutex_unlock(&cdsp->mu);
    pthread_mutex_destroy(&cdsp->mu);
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
        out_cpl->status = Q4_OK;
        out_cpl->flags  = Q4_DSP_CAP_AUDIO_HMX_HYP;
        out_cpl->out_val[0] = cdsp->vtcm_bytes;
        pthread_mutex_unlock(&cdsp->mu);
        return Q4_OK;
    }

    if (cmd->opcode == Q4_OP_AUDIO_HYP_CTRL) {
        atomic_fetch_add_explicit(&cdsp->ctrl_ops, 1ULL, memory_order_relaxed);
        const uint32_t action = (uint32_t)cmd->arg[0];
        int hrc = Q4_HYP_OK;
        switch (action) {
            case Q4_AUD_HYP_ACT_STATUS:
                out_cpl->out_val[0] = (uint64_t)cdsp->hyp.active_mod;
                out_cpl->out_val[1] = (uint64_t)cdsp->hyp.power_state;
                out_cpl->out_val[2] = (uint64_t)cdsp->hyp.lease_gen;
                out_cpl->out_val[3] = ((uint64_t)cdsp->shm.hmx_power_off_calls << 32) |
                                      (uint64_t)cdsp->shm.hvx_power_off_calls;
                break;
            case Q4_AUD_HYP_ACT_ACQUIRE: {
                q4_hyp_lease_t l;
                hrc = q4_hyp_acquire_lease(&cdsp->hyp,
                                           (q4_hyp_modality_t)(uint32_t)cmd->arg[1],
                                           (uint32_t)cmd->arg[2],
                                           (uint32_t)cmd->arg[3],
                                           now_us, &l);
                if (hrc == Q4_HYP_OK) {
                    cdsp->active_lease = l;
                    cdsp->lease_held   = true;
                    out_cpl->out_val[0] = ((uint64_t)l.lease_gen << 32) | (uint64_t)l.owner_id;
                }
                break;
            }
            case Q4_AUD_HYP_ACT_RELEASE:
                if (cdsp->lease_held) {
                    hrc = q4_hyp_release_lease(&cdsp->hyp, &cdsp->active_lease, now_us);
                    if (hrc == Q4_HYP_OK) cdsp->lease_held = false;
                }
                break;
            case Q4_AUD_HYP_ACT_REQUEST_PREEMPT:
                hrc = q4_hyp_request_preempt(&cdsp->hyp,
                                             (q4_hyp_modality_t)(uint32_t)cmd->arg[1],
                                             (uint32_t)cmd->arg[2],
                                             cmd->arg[4] ? cmd->arg[4] : Q4_HYP_DEFAULT_PREEMPT_BUDGET_US,
                                             now_us);
                break;
            case Q4_AUD_HYP_ACT_CLEAR_PREEMPT:
                q4_hyp_clear_preempt(&cdsp->hyp);
                break;
            case Q4_AUD_HYP_ACT_IDLE_MIN:
                hrc = q4_hyp_enter_idle_power(&cdsp->hyp, now_us);
                break;
            case Q4_AUD_HYP_ACT_TRIGGER_ABORT:
                q4_hyp_trigger_abort(&cdsp->hyp);
                break;
            case Q4_AUD_HYP_ACT_CLEAR_ABORT:
                q4_hyp_clear_abort(&cdsp->hyp);
                break;
            default:
                hrc = Q4_HYP_ERR_ARG;
                break;
        }
        out_cpl->status = (hrc == Q4_HYP_OK) ? Q4_OK : Q4_ERR_INVALID_ARG;
        pthread_mutex_unlock(&cdsp->mu);
        return out_cpl->status;
    }

    if (cmd->opcode != Q4_OP_AUDIO_HMX_EXEC || cmd->aux_vaddr == 0ULL) {
        out_cpl->status = Q4_ERR_INVALID_ARG;
        pthread_mutex_unlock(&cdsp->mu);
        return Q4_ERR_INVALID_ARG;
    }

    atomic_fetch_add_explicit(&cdsp->exec_ops, 1ULL, memory_order_relaxed);
    const q4_audio_hmx_op_desc_t *desc =
        (const q4_audio_hmx_op_desc_t *)(uintptr_t)cmd->aux_vaddr;
    if (desc->magic != Q4_AUD_HMX_DESC_MAGIC || desc->version != Q4_AUD_HMX_DESC_VERSION) {
        out_cpl->status = Q4_ERR_INVALID_ARG;
        pthread_mutex_unlock(&cdsp->mu);
        return Q4_ERR_INVALID_ARG;
    }

    /* Bind optional < 1 ms external barge-in abort flag into DSP hypervisor */
    const uint32_t *ext_abort = (desc->abort_flag_vaddr != 0ULL)
        ? (const uint32_t *)(uintptr_t)desc->abort_flag_vaddr
        : NULL;
    q4_hyp_bind_abort_flag(&cdsp->hyp, ext_abort);

    q4_hyp_lease_t auto_lease;
    memset(&auto_lease, 0, sizeof(auto_lease));
    const bool use_auto = ((desc->flags & Q4_AUD_HMX_FLAG_AUTO_LEASE) != 0u);
    q4_hyp_lease_t *lease_use = NULL;

    if (use_auto) {
        q4_hyp_modality_t mod = (q4_hyp_modality_t)desc->modality;
        if (mod != Q4_HYP_MOD_AUDIO_ASR && mod != Q4_HYP_MOD_AUDIO_TTS) {
            mod = Q4_HYP_MOD_AUDIO_ASR;
        }
        const uint32_t owner_id = (uint32_t)(desc->lease_token & 0xFFFFFFFFULL);
        const uint32_t prio     = desc->priority ? desc->priority :
                                  (uint32_t)q4_hyp_default_priority(mod);
        int arc = q4_hyp_acquire_lease(&cdsp->hyp, mod, owner_id ? owner_id : 700u,
                                       prio, now_us, &auto_lease);
        if (arc != Q4_HYP_OK) {
            q4_hyp_bind_abort_flag(&cdsp->hyp, NULL);
            out_cpl->status = (arc == Q4_HYP_ERR_BUSY) ? Q4_ERR_AUDIO_PREEMPTED : Q4_ERR_INVALID_ARG;
            pthread_mutex_unlock(&cdsp->mu);
            return out_cpl->status;
        }
        lease_use = &auto_lease;
    } else if (cdsp->lease_held) {
        lease_use = &cdsp->active_lease;
    } else {
        q4_hyp_bind_abort_flag(&cdsp->hyp, NULL);
        out_cpl->status = Q4_ERR_NOT_INIT;
        pthread_mutex_unlock(&cdsp->mu);
        return 0;
    }

    /* Optional cooperative preemption injection to verify live DSP yield path */
    if (atomic_load_explicit(&cdsp->inject_preempt_mode, memory_order_acquire) != 0) {
        (void)q4_hyp_request_preempt(&cdsp->hyp, Q4_HYP_MOD_LLM, 999u,
                                     Q4_HYP_DEFAULT_PREEMPT_BUDGET_US, now_us);
    }

    const int use_nop  = ((desc->flags & Q4_AUD_HMX_FLAG_NOP) != 0u) ? 1 : 0;
    const int causal   = ((desc->flags & Q4_AUD_HMX_FLAG_CAUSAL) != 0u) ? 1 : 0;
    const int edge_pad = ((desc->flags & Q4_AUD_HMX_FLAG_EDGE_PAD) != 0u) ? 1 : 0;

    int krc = Q4_HYP_ERR_ARG;
    switch (desc->op) {
        case Q4_AUD_HMX_OP_GEMM:
        case Q4_AUD_HMX_OP_GEMV:
            krc = q4_audio_hmx_linear_stream(
                &cdsp->hyp, lease_use,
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
                &cdsp->hyp, lease_use,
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
                &cdsp->hyp, lease_use,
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
                &cdsp->hyp, lease_use,
                (const float *)(uintptr_t)desc->a_vaddr,
                (const float *)(uintptr_t)desc->b_vaddr,
                desc->m,
                (float *)(uintptr_t)desc->out_vaddr);
            break;
        case Q4_AUD_HMX_OP_LAYERNORM:
            krc = q4_audio_layernorm_exec(
                &cdsp->hyp, lease_use,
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

    if (atomic_load_explicit(&cdsp->inject_preempt_mode, memory_order_acquire) != 0) {
        q4_hyp_clear_preempt(&cdsp->hyp);
    }
    if (use_auto) {
        (void)q4_hyp_release_lease(&cdsp->hyp, &auto_lease, q4_hyp_host_monotonic_us());
    }
    q4_hyp_bind_abort_flag(&cdsp->hyp, NULL);

    if (krc == Q4_HYP_OK) {
        out_cpl->status = Q4_OK;
    } else if (krc == Q4_HYP_ERR_PREEMPTED) {
        atomic_fetch_add_explicit(&cdsp->preempt_returns, 1ULL, memory_order_relaxed);
        out_cpl->status = Q4_ERR_AUDIO_PREEMPTED;
    } else if (krc == Q4_HYP_ERR_ABORTED) {
        atomic_fetch_add_explicit(&cdsp->abort_returns, 1ULL, memory_order_relaxed);
        out_cpl->status = Q4_ERR_AUDIO_ABORTED;
    } else {
        out_cpl->status = Q4_ERR_INVALID_ARG;
    }
    out_cpl->out_val[0] = 1000ULL;
    out_cpl->prof.total_pcycles = 1000ULL;
    pthread_mutex_unlock(&cdsp->mu);
    return 0;
}

/* =========================================================================
 * 2. Synthetic Model Builders (Cohere 2.0 FITQ4_FWHT64, Supertonic-3 Dilated,
 *    Smart Turn v3.2 I8_PER_ROW with d_model=64 for Full Streaming HMX Tiles!)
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

static bool t_add_fitq4(t_pack_t *p, const char *name, uint32_t rows, uint32_t cols,
                        const float *vals_opt, uint64_t *seed, float scale) {
    const size_t nb = ((size_t)cols + 63u) >> 6;
    const size_t rstride = nb * Q4_AUD_FITQ4_BLOCK_BYTES;
    t_tensor_t *t = t_pack_push(p, name, Q4_AUD_QT_FITQ4_FWHT64, 2u, rows, cols, 0u, 0u,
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
        q4_aud_quantize_fitq4_fwht64(row_f, t->data + (size_t)r * rstride, cols);
    }
    free(row_f);
    return true;
}

static bool t_write_q4aud(const char *path, uint32_t model_kind, uint32_t flags,
                          uint32_t sr, uint32_t n_mel, uint32_t n_fft, uint32_t hop,
                          const char *meta_json, const uint8_t *vocab_bytes, size_t vocab_len,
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
    hdr.n_mel_bins       = n_mel;
    hdr.n_fft            = n_fft;
    hdr.hop_length       = hop;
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

/* 2a. Cohere Transcribe 2.0 (FITQ4_FWHT64 + Q8_0_G32 + DWConv1d K=9 + MHSA + SwiGLU) */
static bool build_cohere2_fitq4_pack(const char *path) {
    uint64_t seed = 0xC04E2026ULL;
    t_pack_t p;
    memset(&p, 0, sizeof(p));

    const char *meta =
        "{\"arch\":\"cohere_asr_v2\",\"quant\":\"fitq4_fwht64\","
        "\"subsampling_factor\":8,\"subsampling_conv_ch\":8,"
        "\"enc_layers\":2,\"enc_dim\":64,\"enc_heads\":4,\"enc_ffn_dim\":128,\"enc_conv_kernel\":9,"
        "\"dec_layers\":2,\"dec_dim\":64,\"dec_heads\":4,\"dec_kv_heads\":2,\"dec_ca_kv_heads\":4,"
        "\"dec_head_dim\":16,\"dec_ffn_dim\":128,\"vocab_size\":16,\"max_length\":16,"
        "\"win_length\":400,\"preemphasis\":0.97,\"rms_norm_eps\":1e-6,\"rope_theta\":10000.0,"
        "\"nospeech_id\":1,\"pad_id\":2,\"eos_id\":3,\"bos_id\":4,\"startoftranscript_id\":4,"
        "\"pnc_id\":5,\"nopnc_id\":6,\"startofcontext_id\":7,\"unklang_id\":8,\"ar_id\":9,\"en_id\":10,"
        "\"verbatim_id\":12,\"clean_id\":13,\"decoder_start_id\":0,"
        "\"lang_ids\":{\"ar\":9,\"en\":10,\"fr\":11}}";
    const char *vocab =
        "[\"\xe2\x96\x81\",\"<|nospeech|>\",\"<pad>\",\"<|endoftext|>\",\"<|startoftranscript|>\","
        "\"<|pnc|>\",\"<|nopnc|>\",\"<|startofcontext|>\",\"<|unklang|>\",\"<|ar|>\",\"<|en|>\","
        "\"<|fr|>\",\"\xe2\x96\x81" "Hello\",\"\xe2\x96\x81" "from\",\"\xe2\x96\x81" "NPU\",\"\xe2\x96\x81" "HMX!\"]";

    bool ok = true;
    float win[400];
    for (int i = 0; i < 400; ++i) win[i] = 0.5f - 0.5f * cosf((float)(2.0 * M_PI * i / 399.0));
    ok &= t_add_f32(&p, "featurizer.window", 1u, 400u, 0u, 0u, 0u, win, &seed, 0.0f, 0.0f);
    ok &= t_add_f32(&p, "featurizer.fb",     2u, 128u, 257u, 0u, 0u, NULL, &seed, 0.01f, 0.02f);

    ok &= t_add_f32(&p, "enc.pre.conv0.w", 4u, 8u, 1u, 3u, 3u, NULL, &seed, 0.05f, 0.0f);
    ok &= t_add_f32(&p, "enc.pre.conv0.b", 1u, 8u, 0u, 0u, 0u, NULL, &seed, 0.01f, 0.0f);
    ok &= t_add_f32(&p, "enc.pre.conv2.w", 4u, 8u, 1u, 3u, 3u, NULL, &seed, 0.05f, 0.0f);
    ok &= t_add_f32(&p, "enc.pre.conv2.b", 1u, 8u, 0u, 0u, 0u, NULL, &seed, 0.01f, 0.0f);
    ok &= t_add_f32(&p, "enc.pre.conv3.w", 4u, 8u, 8u, 1u, 1u, NULL, &seed, 0.05f, 0.0f);
    ok &= t_add_f32(&p, "enc.pre.conv3.b", 1u, 8u, 0u, 0u, 0u, NULL, &seed, 0.01f, 0.0f);
    ok &= t_add_f32(&p, "enc.pre.conv5.w", 4u, 8u, 1u, 3u, 3u, NULL, &seed, 0.05f, 0.0f);
    ok &= t_add_f32(&p, "enc.pre.conv5.b", 1u, 8u, 0u, 0u, 0u, NULL, &seed, 0.01f, 0.0f);
    ok &= t_add_f32(&p, "enc.pre.conv6.w", 4u, 8u, 8u, 1u, 1u, NULL, &seed, 0.05f, 0.0f);
    ok &= t_add_f32(&p, "enc.pre.conv6.b", 1u, 8u, 0u, 0u, 0u, NULL, &seed, 0.01f, 0.0f);
    ok &= t_add_fitq4(&p, "enc.pre.out.w", 64u, 128u, NULL, &seed, 0.05f);
    ok &= t_add_f32(&p, "enc.pre.out.b",   1u, 64u, 0u, 0u, 0u, NULL, &seed, 0.01f, 0.0f);

    for (uint32_t l = 0u; l < 2u && ok; ++l) {
        char nm[64];
        snprintf(nm, sizeof(nm), "enc.L%u.norm_ff1", l);   ok &= t_add_f32(&p, nm, 1u, 64u, 0u, 0u, 0u, NULL, &seed, 0.0f, 1.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff1.gate.w", l); ok &= t_add_fitq4(&p, nm, 128u, 64u, NULL, &seed, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff1.gate.b", l); ok &= t_add_f32(&p, nm, 1u, 128u, 0u, 0u, 0u, NULL, &seed, 0.01f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff1.up.w", l);   ok &= t_add_fitq4(&p, nm, 128u, 64u, NULL, &seed, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff1.up.b", l);   ok &= t_add_f32(&p, nm, 1u, 128u, 0u, 0u, 0u, NULL, &seed, 0.01f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff1.down.w", l); ok &= t_add_fitq4(&p, nm, 64u, 128u, NULL, &seed, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff1.down.b", l); ok &= t_add_f32(&p, nm, 1u, 64u, 0u, 0u, 0u, NULL, &seed, 0.01f, 0.0f);

        snprintf(nm, sizeof(nm), "enc.L%u.norm_attn", l);   ok &= t_add_f32(&p, nm, 1u, 64u, 0u, 0u, 0u, NULL, &seed, 0.0f, 1.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.attn.q.w", l);    ok &= t_add_fitq4(&p, nm, 64u, 64u, NULL, &seed, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.attn.k.w", l);    ok &= t_add_fitq4(&p, nm, 64u, 64u, NULL, &seed, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.attn.v.w", l);    ok &= t_add_fitq4(&p, nm, 64u, 64u, NULL, &seed, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.attn.q_norm", l); ok &= t_add_f32(&p, nm, 1u, 16u, 0u, 0u, 0u, NULL, &seed, 0.0f, 1.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.attn.k_norm", l); ok &= t_add_f32(&p, nm, 1u, 16u, 0u, 0u, 0u, NULL, &seed, 0.0f, 1.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.attn.o.w", l);    ok &= t_add_fitq4(&p, nm, 64u, 64u, NULL, &seed, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.attn.o.b", l);    ok &= t_add_f32(&p, nm, 1u, 64u, 0u, 0u, 0u, NULL, &seed, 0.01f, 0.0f);

        snprintf(nm, sizeof(nm), "enc.L%u.norm_conv", l);   ok &= t_add_f32(&p, nm, 1u, 64u, 0u, 0u, 0u, NULL, &seed, 0.0f, 1.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.conv_pw1.w", l);  ok &= t_add_fitq4(&p, nm, 128u, 64u, NULL, &seed, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.conv_pw1.b", l);  ok &= t_add_f32(&p, nm, 1u, 128u, 0u, 0u, 0u, NULL, &seed, 0.01f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.conv_dw.w", l);   ok &= t_add_f32(&p, nm, 2u, 64u, 9u, 0u, 0u, NULL, &seed, 0.02f, 0.05f);
        snprintf(nm, sizeof(nm), "enc.L%u.conv_dw.b", l);   ok &= t_add_f32(&p, nm, 1u, 64u, 0u, 0u, 0u, NULL, &seed, 0.01f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.conv_pw2.w", l);  ok &= t_add_fitq4(&p, nm, 64u, 64u, NULL, &seed, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.conv_pw2.b", l);  ok &= t_add_f32(&p, nm, 1u, 64u, 0u, 0u, 0u, NULL, &seed, 0.01f, 0.0f);

        snprintf(nm, sizeof(nm), "enc.L%u.norm_ff2", l);    ok &= t_add_f32(&p, nm, 1u, 64u, 0u, 0u, 0u, NULL, &seed, 0.0f, 1.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff2.gate.w", l);  ok &= t_add_fitq4(&p, nm, 128u, 64u, NULL, &seed, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff2.gate.b", l);  ok &= t_add_f32(&p, nm, 1u, 128u, 0u, 0u, 0u, NULL, &seed, 0.01f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff2.up.w", l);    ok &= t_add_fitq4(&p, nm, 128u, 64u, NULL, &seed, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff2.up.b", l);    ok &= t_add_f32(&p, nm, 1u, 128u, 0u, 0u, 0u, NULL, &seed, 0.01f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff2.down.w", l);  ok &= t_add_fitq4(&p, nm, 64u, 128u, NULL, &seed, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff2.down.b", l);  ok &= t_add_f32(&p, nm, 1u, 64u, 0u, 0u, 0u, NULL, &seed, 0.01f, 0.0f);
    }
    ok &= t_add_f32(&p, "enc.final_norm", 1u, 64u, 0u, 0u, 0u, NULL, &seed, 0.0f, 1.0f);
    ok &= t_add_fitq4(&p, "dec.bridge", 64u, 64u, NULL, &seed, 0.01f);
    ok &= t_add_f32(&p, "dec.final_norm", 1u, 64u, 0u, 0u, 0u, NULL, &seed, 0.0f, 1.0f);

    float emb[16u * 64u];
    memset(emb, 0, sizeof(emb));
    for (uint32_t v = 0u; v < 16u; ++v) {
        for (uint32_t k = 0u; k < 4u; ++k) emb[v * 64u + v * 4u + k] = 1.0f;
    }
    ok &= t_add_q8(&p, "dec.embed", 16u, 64u, emb, &seed, 0.0f);

    const uint32_t next_tok[16] = {
        3u, 3u, 3u, 3u, 3u, 3u, 3u, 3u,
        12u, 12u, 12u, 1u, 13u, 14u, 15u, 3u
    };
    float ffn_g[128u * 64u], ffn_u[128u * 64u], ffn_d[64u * 128u];
    memset(ffn_g, 0, sizeof(ffn_g));
    memset(ffn_u, 0, sizeof(ffn_u));
    memset(ffn_d, 0, sizeof(ffn_d));
    for (uint32_t src = 0u; src < 16u; ++src) {
        const uint32_t dst = next_tok[src];
        for (uint32_t k = 0u; k < 4u; ++k) {
            ffn_g[src * 64u + src * 4u + k] = 1.5f;
            ffn_u[src * 64u + src * 4u + k] = 1.5f;
            ffn_d[(dst * 4u + k) * 128u + src] = 6.0f;
        }
    }

    for (uint32_t l = 0u; l < 2u && ok; ++l) {
        char nm[64];
        snprintf(nm, sizeof(nm), "dec.L%u.norm_sa", l);   ok &= t_add_f32(&p, nm, 1u, 64u, 0u, 0u, 0u, NULL, &seed, 0.0f, 1.0f);
        snprintf(nm, sizeof(nm), "dec.L%u.sa.q.w", l);    ok &= t_add_fitq4(&p, nm, 64u, 64u, NULL, &seed, 0.002f);
        snprintf(nm, sizeof(nm), "dec.L%u.sa.k.w", l);    ok &= t_add_fitq4(&p, nm, 32u, 64u, NULL, &seed, 0.002f);
        snprintf(nm, sizeof(nm), "dec.L%u.sa.v.w", l);    ok &= t_add_fitq4(&p, nm, 32u, 64u, NULL, &seed, 0.002f);
        snprintf(nm, sizeof(nm), "dec.L%u.sa.q_norm", l); ok &= t_add_f32(&p, nm, 1u, 16u, 0u, 0u, 0u, NULL, &seed, 0.0f, 1.0f);
        snprintf(nm, sizeof(nm), "dec.L%u.sa.k_norm", l); ok &= t_add_f32(&p, nm, 1u, 16u, 0u, 0u, 0u, NULL, &seed, 0.0f, 1.0f);
        snprintf(nm, sizeof(nm), "dec.L%u.sa.o.w", l);    ok &= t_add_fitq4(&p, nm, 64u, 64u, NULL, &seed, 0.001f);

        snprintf(nm, sizeof(nm), "dec.L%u.norm_ca", l);   ok &= t_add_f32(&p, nm, 1u, 64u, 0u, 0u, 0u, NULL, &seed, 0.0f, 1.0f);
        snprintf(nm, sizeof(nm), "dec.L%u.ca.q.w", l);    ok &= t_add_fitq4(&p, nm, 64u, 64u, NULL, &seed, 0.002f);
        snprintf(nm, sizeof(nm), "dec.L%u.ca.k.w", l);    ok &= t_add_fitq4(&p, nm, 64u, 64u, NULL, &seed, 0.002f);
        snprintf(nm, sizeof(nm), "dec.L%u.ca.v.w", l);    ok &= t_add_fitq4(&p, nm, 64u, 64u, NULL, &seed, 0.002f);
        snprintf(nm, sizeof(nm), "dec.L%u.ca.q_norm", l); ok &= t_add_f32(&p, nm, 1u, 16u, 0u, 0u, 0u, NULL, &seed, 0.0f, 1.0f);
        snprintf(nm, sizeof(nm), "dec.L%u.ca.k_norm", l); ok &= t_add_f32(&p, nm, 1u, 16u, 0u, 0u, 0u, NULL, &seed, 0.0f, 1.0f);
        snprintf(nm, sizeof(nm), "dec.L%u.ca.o.w", l);    ok &= t_add_fitq4(&p, nm, 64u, 64u, NULL, &seed, 0.001f);

        snprintf(nm, sizeof(nm), "dec.L%u.norm_ffn", l);  ok &= t_add_f32(&p, nm, 1u, 64u, 0u, 0u, 0u, NULL, &seed, 0.0f, 1.0f);
        if (l == 0u) {
            snprintf(nm, sizeof(nm), "dec.L%u.ffn.gate.w", l); ok &= t_add_fitq4(&p, nm, 128u, 64u, ffn_g, &seed, 0.0f);
            snprintf(nm, sizeof(nm), "dec.L%u.ffn.up.w", l);   ok &= t_add_fitq4(&p, nm, 128u, 64u, ffn_u, &seed, 0.0f);
            snprintf(nm, sizeof(nm), "dec.L%u.ffn.down.w", l); ok &= t_add_fitq4(&p, nm, 64u, 128u, ffn_d, &seed, 0.0f);
        } else {
            snprintf(nm, sizeof(nm), "dec.L%u.ffn.gate.w", l); ok &= t_add_fitq4(&p, nm, 128u, 64u, NULL, &seed, 0.001f);
            snprintf(nm, sizeof(nm), "dec.L%u.ffn.up.w", l);   ok &= t_add_fitq4(&p, nm, 128u, 64u, NULL, &seed, 0.001f);
            snprintf(nm, sizeof(nm), "dec.L%u.ffn.down.w", l); ok &= t_add_fitq4(&p, nm, 64u, 128u, NULL, &seed, 0.001f);
        }
    }

    bool wr = ok && t_write_q4aud(path, Q4_AUD_MODEL_COHERE_ASR2, Q4_AUD_FLAG_BILINGUAL_AR_EN,
                                  16000u, 128u, 512u, 160u, meta,
                                  (const uint8_t *)vocab, strlen(vocab), &p);
    t_pack_free(&p);
    return wr;
}

/* 2b. Supertonic-3 (model_kind=5, dilated edge-padded DWConv1d + Q8_0_G32 + LayerNorm) */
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

static bool build_supertonic3_pack(const char *path) {
    uint64_t seed = 0x57302026ULL;
    t_pack_t p;
    memset(&p, 0, sizeof(p));

    const uint32_t V = 256u, dp_d = 64u, te_d = 64u, ve_d = 64u, voc_d = 64u;
    const uint32_t ldim = 8u, cf = 2u, c_lat = ldim * cf, base_chunk = 32u;
    const uint32_t n_st = 4u, st_d = 64u, n_dp = 2u, dp_st_d = 8u;
    const uint32_t dp_pred_h = 64u, ve_td = 32u, ve_th = 64u, voc_hh = 64u;
    const float prelu_dp[1] = { 0.21f }, dp_fc1_b[1] = { -2.2f }, prelu_voc[1] = { 0.002f };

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

    ok &= t_add_f32(&p, "voc.latent_mean", 1u, ldim, 0u, 0u, 0u, NULL, &seed, 0.05f, 0.0f);
    ok &= t_add_f32(&p, "voc.latent_std",  1u, ldim, 0u, 0u, 0u, NULL, &seed, 0.1f,  1.0f);
    ok &= t_add_q8 (&p, "voc.embed.w", voc_d, 5u * ldim, NULL, &seed, 0.08f);
    ok &= t_add_f32(&p, "voc.embed.b", 1u, voc_d, 0u, 0u, 0u, NULL, &seed, 0.01f, 0.0f);
    ok &= t_add_st3_convnext(&p, "voc.conv.0", voc_d, 128u, 5u, &seed);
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

    const char *meta =
        "{\"model_id\":\"supertone-oss-archive/supertonic-3-npu-hmx-test\","
        "\"license\":\"BigScience-Open-RAIL-M\","
        "\"open_rail_m_notice\":\"Supertone/supertonic-3 governed by BigScience Open RAIL-M Attachment A.\","
        "\"sample_rate\":44100,\"base_chunk_size\":32,\"chunk_compress_factor\":2,"
        "\"latent_dim\":8,\"normalizer_scale\":0.25,\"cfg_scale\":3.0,"
        "\"default_steps\":5,\"default_speed\":1.05,\"vocab_size\":256,"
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
        "\"voc_dim\":64,\"voc_embed_k\":5,\"voc_conv_layers\":1,\"voc_conv_k\":5,\"voc_conv_inter\":128,"
        "\"voc_conv_dilations\":[2],\"voc_head1_k\":3,\"voc_head_hdim\":64}";

    bool wr = ok && t_write_q4aud(path, Q4_AUD_MODEL_SUPERTONIC3, Q4_AUD_FLAG_BILINGUAL_AR_EN,
                                  44100u, 0u, 0u, 0u, meta,
                                  (const uint8_t *)indexer, 65536u * sizeof(int16_t), &p);
    free(indexer);
    t_pack_free(&p);
    return wr;
}

/* 2c. Smart Turn v3.2 (Q4ST v1, d_model=64, ffn=128 -> hits full streaming HMX tile path!) */
static bool t_add_st_i8(t_pack_t *p, const char *name, uint32_t n_dims,
                        uint32_t d0, uint32_t d1, uint32_t d2, uint64_t *seed, float scale) {
    const uint32_t rows = d0;
    const uint32_t k    = (n_dims >= 3u) ? (d1 * d2) : d1;
    const size_t rstride = (size_t)(4u + ((k + 3u) & ~3u));
    t_tensor_t *t = t_pack_push(p, name, Q4_ST_QT_I8_PER_ROW, n_dims, d0, d1, d2, 0u,
                                (size_t)rows * rstride);
    if (!t) return false;
    for (uint32_t r = 0u; r < rows; ++r) {
        uint8_t *row = t->data + (size_t)r * rstride;
        float sc = scale / 127.0f;
        memcpy(row, &sc, 4u);
        int8_t *qs = (int8_t *)(row + 4u);
        for (uint32_t j = 0u; j < k; ++j) {
            int q = (int)lrintf(rng_sym(seed, 100.0f));
            if (q < -127) q = -127;
            if (q >  127) q =  127;
            qs[j] = (int8_t)q;
        }
    }
    return true;
}

static bool build_smart_turn_pack(const char *path, float final_bias) {
    uint64_t seed = 0x57322026ULL;
    t_pack_t p;
    memset(&p, 0, sizeof(p));

    const uint32_t d_model = 64u, n_heads = 4u, ffn = 128u, n_mels = 80u;
    const uint32_t max_pos = 50u, pool_h = 64u, cls_h1 = 64u, cls_h2 = 32u;
    float ones[128], zeros[128];
    for (int i = 0; i < 128; ++i) { ones[i] = 1.0f; zeros[i] = 0.0f; }

    bool ok = true;
    ok &= t_add_st_i8(&p, "enc.conv1.w",   3u, d_model, n_mels, 3u, &seed, 0.04f);
    ok &= t_add_f32  (&p, "enc.conv1.b",   1u, d_model, 0u, 0u, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= t_add_st_i8(&p, "enc.conv2.w",   3u, d_model, d_model, 3u, &seed, 0.04f);
    ok &= t_add_f32  (&p, "enc.conv2.b",   1u, d_model, 0u, 0u, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= t_add_f32  (&p, "enc.pos_embed", 2u, max_pos, d_model, 0u, 0u, NULL, &seed, 0.05f, 0.0f);
    ok &= t_add_f32  (&p, "enc.L0.sa_ln.w",1u, d_model, 0u, 0u, 0u, ones,  &seed, 0.0f, 0.0f);
    ok &= t_add_f32  (&p, "enc.L0.sa_ln.b",1u, d_model, 0u, 0u, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= t_add_st_i8(&p, "enc.L0.q.w",    2u, d_model, d_model, 0u, &seed, 0.05f);
    ok &= t_add_f32  (&p, "enc.L0.q.b",    1u, d_model, 0u, 0u, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= t_add_st_i8(&p, "enc.L0.k.w",    2u, d_model, d_model, 0u, &seed, 0.05f);
    ok &= t_add_st_i8(&p, "enc.L0.v.w",    2u, d_model, d_model, 0u, &seed, 0.05f);
    ok &= t_add_f32  (&p, "enc.L0.v.b",    1u, d_model, 0u, 0u, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= t_add_st_i8(&p, "enc.L0.o.w",    2u, d_model, d_model, 0u, &seed, 0.05f);
    ok &= t_add_f32  (&p, "enc.L0.o.b",    1u, d_model, 0u, 0u, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= t_add_f32  (&p, "enc.L0.ff_ln.w",1u, d_model, 0u, 0u, 0u, ones,  &seed, 0.0f, 0.0f);
    ok &= t_add_f32  (&p, "enc.L0.ff_ln.b",1u, d_model, 0u, 0u, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= t_add_st_i8(&p, "enc.L0.fc1.w",  2u, ffn, d_model, 0u, &seed, 0.05f);
    ok &= t_add_f32  (&p, "enc.L0.fc1.b",  1u, ffn, 0u, 0u, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= t_add_st_i8(&p, "enc.L0.fc2.w",  2u, d_model, ffn, 0u, &seed, 0.05f);
    ok &= t_add_f32  (&p, "enc.L0.fc2.b",  1u, d_model, 0u, 0u, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= t_add_f32  (&p, "enc.ln.w",      1u, d_model, 0u, 0u, 0u, ones,  &seed, 0.0f, 0.0f);
    ok &= t_add_f32  (&p, "enc.ln.b",      1u, d_model, 0u, 0u, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= t_add_st_i8(&p, "pool.fc1.w",    2u, pool_h, d_model, 0u, &seed, 0.05f);
    ok &= t_add_f32  (&p, "pool.fc1.b",    1u, pool_h, 0u, 0u, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= t_add_st_i8(&p, "pool.fc2.w",    2u, 1u, pool_h, 0u, &seed, 0.05f);
    ok &= t_add_f32  (&p, "pool.fc2.b",    1u, 1u, 0u, 0u, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= t_add_st_i8(&p, "cls.fc1.w",     2u, cls_h1, d_model, 0u, &seed, 0.05f);
    ok &= t_add_f32  (&p, "cls.fc1.b",     1u, cls_h1, 0u, 0u, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= t_add_f32  (&p, "cls.ln.w",      1u, cls_h1, 0u, 0u, 0u, ones,  &seed, 0.0f, 0.0f);
    ok &= t_add_f32  (&p, "cls.ln.b",      1u, cls_h1, 0u, 0u, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= t_add_st_i8(&p, "cls.fc2.w",     2u, cls_h2, cls_h1, 0u, &seed, 0.05f);
    ok &= t_add_f32  (&p, "cls.fc2.b",     1u, cls_h2, 0u, 0u, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= t_add_st_i8(&p, "cls.fc3.w",     2u, 1u, cls_h2, 0u, &seed, 0.02f);
    ok &= t_add_f32  (&p, "cls.fc3.b",     1u, 1u, 0u, 0u, 0u, &final_bias, &seed, 0.0f, 0.0f);
    if (!ok) { t_pack_free(&p); return false; }

    char meta[512];
    int mlen = snprintf(meta, sizeof(meta),
        "{\"model_type\":\"smart_turn_v3\",\"license\":\"BSD-2-Clause\","
        "\"n_layers\":1,\"d_model\":%u,\"n_heads\":%u,\"ffn_dim\":%u,"
        "\"max_source_pos\":%u,\"pool_hidden\":%u,\"cls_h1\":%u,\"cls_h2\":%u,"
        "\"layer_norm_eps\":1e-5}",
        d_model, n_heads, ffn, max_pos, pool_h, cls_h1, cls_h2);

    const uint32_t nt = p.count;
    size_t cursor = Q4_ST_HEADER_BYTES;
    const size_t meta_off = cursor;
    cursor = align64(cursor + (size_t)mlen);
    const size_t tbl_off = cursor;
    cursor = align64(cursor + (size_t)nt * Q4_ST_TENSOR_ENTRY_SIZE);
    size_t *offs = (size_t *)calloc(nt, sizeof(size_t));
    if (!offs) { t_pack_free(&p); return false; }
    for (uint32_t i = 0u; i < nt; ++i) {
        offs[i] = align64(cursor);
        cursor  = align64(offs[i] + p.items[i].byte_size);
    }
    uint8_t *buf = (uint8_t *)calloc(1u, cursor);
    if (!buf) { free(offs); t_pack_free(&p); return false; }
    memcpy(buf + meta_off, meta, (size_t)mlen);

    q4_st_tensor_entry_t *tbl = (q4_st_tensor_entry_t *)(void *)(buf + tbl_off);
    for (uint32_t i = 0u; i < nt; ++i) {
        memcpy(tbl[i].name, p.items[i].name, sizeof(tbl[i].name));
        tbl[i].name[63]  = '\0';
        tbl[i].qtype     = p.items[i].qtype;
        tbl[i].n_dims    = p.items[i].n_dims;
        for (int d = 0; d < 4; ++d) tbl[i].dims[d] = p.items[i].dims[d];
        tbl[i].data_off  = (uint64_t)offs[i];
        tbl[i].byte_size = (uint64_t)p.items[i].byte_size;
        memcpy(buf + offs[i], p.items[i].data, p.items[i].byte_size);
    }
    free(offs);
    t_pack_free(&p);

    q4_st_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic[0] = Q4_ST_MAGIC_0; hdr.magic[1] = Q4_ST_MAGIC_1;
    hdr.magic[2] = Q4_ST_MAGIC_2; hdr.magic[3] = Q4_ST_MAGIC_3;
    hdr.version          = Q4_ST_FORMAT_VERSION;
    hdr.model_kind       = Q4_ST_MODEL_SMART_TURN_V3;
    hdr.flags            = Q4_ST_FLAG_HAS_SHA256 | Q4_ST_FLAG_COMMERCIAL_OK | Q4_ST_FLAG_MULTILINGUAL_23;
    hdr.n_tensors        = nt;
    hdr.sample_rate      = 16000u;
    hdr.n_mel_bins       = n_mels;
    hdr.n_fft            = 400u;
    hdr.hop_length       = 160u;
    hdr.max_audio_sec    = 1u;
    hdr.meta_json_off    = (uint64_t)meta_off;
    hdr.meta_json_len    = (uint64_t)mlen;
    hdr.tensor_table_off = (uint64_t)tbl_off;
    q4_aud_sha256(buf + Q4_ST_HEADER_BYTES, cursor - Q4_ST_HEADER_BYTES, hdr.sha256);
    memcpy(buf, &hdr, sizeof(hdr));

    bool wr = write_file_bytes(path, buf, cursor);
    free(buf);
    return wr;
}

/* =========================================================================
 * 3. Multi-Threaded TSan Torture Workers (Voice NPU HMX + LLM Lease Contention)
 * ========================================================================= */

typedef struct tsan_ctx_s {
    const char          *coh_path;
    const char          *st3_path;
    q4_smart_turn_ctx_t *st_ctx;
    q4_hyp_host_coord_t *coord;
    _Atomic int          stop_llm;
    bool                 ok[4];
} tsan_ctx_t;

static void *worker_cohere2(void *arg) {
    tsan_ctx_t *tc = (tsan_ctx_t *)arg;
    char err[256] = {0};
    q4_asr_ctx_t *asr = NULL;
    if (q4_asr_open(tc->coh_path, true, 1, &asr, err, sizeof(err)) != Q4_AUD_OK || !asr) {
        tc->ok[0] = false;
        return NULL;
    }
    int16_t pcm[4800];
    gen_speech_pcm16(pcm, 4800u, 0u, 0.35f);
    bool ok = true;
    for (int it = 0; it < 3; ++it) {
        q4_asr_result_t res;
        int rc = q4_asr_transcribe_pcm16(asr, pcm, 4800u, 16000u, "en", &res);
        ok &= (rc == Q4_AUD_OK && res.text && strcmp(res.text, "Hello from NPU HMX!") == 0);
        q4_asr_result_free(&res);
    }
    q4_asr_close(asr);
    tc->ok[0] = ok;
    return NULL;
}

static void *worker_supertonic3(void *arg) {
    tsan_ctx_t *tc = (tsan_ctx_t *)arg;
    char err[256] = {0};
    q4_tts_st3_ctx_t *st3 = NULL;
    if (q4_tts_supertonic3_open(tc->st3_path, true, 1, &st3, err, sizeof(err)) != Q4_AUD_OK || !st3) {
        tc->ok[1] = false;
        return NULL;
    }
    bool ok = true;
    q4_tts_st3_params_t prm;
    q4_tts_supertonic3_default_params(&prm);
    prm.voice = "M1";
    prm.lang  = "en";
    prm.seed  = 12345ULL;
    for (int it = 0; it < 3; ++it) {
        int16_t *pcm = NULL;
        size_t n = 0u;
        uint32_t sr = 0u;
        int rc = q4_tts_supertonic3_synthesize_pcm16(st3, "Hello NPU.", &prm, &pcm, &n, &sr, NULL);
        ok &= (rc == Q4_AUD_OK && pcm != NULL && n > 0u && sr == 44100u);
        free(pcm);
    }
    q4_tts_supertonic3_close(st3);
    tc->ok[1] = ok;
    return NULL;
}

static void *worker_smart_turn(void *arg) {
    tsan_ctx_t *tc = (tsan_ctx_t *)arg;
    int16_t pcm[3200];
    gen_speech_pcm16(pcm, 3200u, 160u, 0.32f);
    bool ok = true;
    for (int it = 0; it < 6; ++it) {
        q4_smart_turn_result_t res;
        int rc = q4_smart_turn_score_pcm16(tc->st_ctx, pcm, 3200u, 0.50f, &res);
        ok &= (rc == Q4_DUPLEX_OK && isfinite(res.eot_prob) &&
               res.eot_prob >= 0.0f && res.eot_prob <= 1.0f);
    }
    tc->ok[2] = ok;
    return NULL;
}

static int pipe_noop_decode(const uint32_t *codes, uint32_t n_codes,
                            uint32_t ctx_left, uint32_t ctx_right,
                            const _Atomic bool *abort_flag,
                            float **out_pcm_f32, size_t *out_n_pcm, void *user) {
    (void)codes; (void)n_codes; (void)ctx_left; (void)ctx_right;
    (void)abort_flag; (void)user;
    *out_pcm_f32 = NULL;
    *out_n_pcm   = 0u;
    return Q4_AUD_OK;
}

static bool pipe_noop_pcm_cb(const int16_t *pcm16, size_t n_samples,
                             uint32_t sample_rate, bool is_final, void *user) {
    (void)pcm16; (void)n_samples; (void)sample_rate; (void)is_final; (void)user;
    return true;
}

static void *worker_llm_contender(void *arg) {
    tsan_ctx_t *tc = (tsan_ctx_t *)arg;
    bool ok = true;
    uint32_t it = 0u;
    while (!atomic_load_explicit(&tc->stop_llm, memory_order_acquire) && it < 40u) {
        q4_hyp_lease_t l;
        int rc = q4_hyp_host_acquire_lease(tc->coord, Q4_HYP_MOD_LLM, 500u + it,
                                           Q4_HYP_PRIO_NORMAL, 5u, &l);
        if (rc == Q4_HYP_OK) {
            struct timespec ts = { 0, 200000L }; /* 0.2 ms simulated LLM layer */
            nanosleep(&ts, NULL);
            if (q4_hyp_host_release_lease(tc->coord, &l) != Q4_HYP_OK) ok = false;
        }
        it++;
    }
    tc->ok[3] = ok;
    return NULL;
}

/* Round-2 [P1-2] wrapper backend that injects Q4_AUD_NPU_ABORTED on the Nth
 * layernorm or dwconv1d call WITHOUT setting ctx->abort_requested. */
typedef struct r2_abort_wrap_s {
    q4_audio_npu_backend_t inner;
    _Atomic uint32_t       ln_calls;
    _Atomic uint32_t       dw_calls;
    uint32_t               abort_on_ln; /* 1-based; 0 = disabled */
    uint32_t               abort_on_dw; /* 1-based; 0 = disabled */
} r2_abort_wrap_t;

static int r2_wrap_gemm(void *ctx, q4_audio_npu_domain_t dom, const uint8_t *w, uint32_t qt,
                        uint32_t M, uint32_t N, uint32_t K, const float *b, const float *X,
                        float *Y, const _Atomic bool *ab) {
    r2_abort_wrap_t *rw = (r2_abort_wrap_t *)ctx;
    return rw->inner.gemm(rw->inner.ctx, dom, w, qt, M, N, K, b, X, Y, ab);
}

static int r2_wrap_dwconv1d(void *ctx, q4_audio_npu_domain_t dom, const float *X, const float *W,
                            const float *b, uint32_t T, uint32_t D, uint32_t Kt, uint32_t dil,
                            bool causal, bool edge_pad, float *Y, const _Atomic bool *ab) {
    r2_abort_wrap_t *rw = (r2_abort_wrap_t *)ctx;
    const uint32_t c = atomic_fetch_add_explicit(&rw->dw_calls, 1u, memory_order_acq_rel) + 1u;
    if (rw->abort_on_dw > 0u && c == rw->abort_on_dw) return Q4_AUD_NPU_ABORTED;
    return rw->inner.dwconv1d(rw->inner.ctx, dom, X, W, b, T, D, Kt, dil, causal, edge_pad, Y, ab);
}

static int r2_wrap_layernorm(void *ctx, q4_audio_npu_domain_t dom, const float *X, const float *W,
                             const float *b, uint32_t R, uint32_t D, float eps, float *Y,
                             const _Atomic bool *ab) {
    r2_abort_wrap_t *rw = (r2_abort_wrap_t *)ctx;
    const uint32_t c = atomic_fetch_add_explicit(&rw->ln_calls, 1u, memory_order_acq_rel) + 1u;
    if (rw->abort_on_ln > 0u && c == rw->abort_on_ln) return Q4_AUD_NPU_ABORTED;
    return rw->inner.layernorm(rw->inner.ctx, dom, X, W, b, R, D, eps, Y, ab);
}

static void r2_wrap_sig_barge(void *ctx) {
    r2_abort_wrap_t *rw = (r2_abort_wrap_t *)ctx;
    if (rw->inner.signal_barge_in) rw->inner.signal_barge_in(rw->inner.ctx);
}

static void r2_wrap_clr_barge(void *ctx) {
    r2_abort_wrap_t *rw = (r2_abort_wrap_t *)ctx;
    if (rw->inner.clear_barge_in) rw->inner.clear_barge_in(rw->inner.ctx);
}

/* Round-2 [P2-1] concurrent multi-drainer worker for q4_audio_npu_set_backend */
typedef struct r2_drain_ctx_s {
    const q4_audio_npu_backend_t *be;
    _Atomic uint32_t              done_count;
} r2_drain_ctx_t;

static void *worker_drain_toggle(void *arg) {
    r2_drain_ctx_t *dc = (r2_drain_ctx_t *)arg;
    for (int i = 0; i < 40; ++i) {
        (void)q4_audio_npu_set_backend((i & 1) ? dc->be : NULL);
        (void)q4_audio_npu_is_available();
    }
    atomic_fetch_add_explicit(&dc->done_count, 1u, memory_order_release);
    return NULL;
}

/* =========================================================================
 * 4. Main Verification Suite
 * ========================================================================= */

int main(void) {
    char coh_path[256], st3_path[256], q4st_path[256];
    const long pid = (long)getpid();
    snprintf(coh_path,  sizeof(coh_path),  "/tmp/harmony_v41_coh2_%ld.q4aud", pid);
    snprintf(st3_path,  sizeof(st3_path),  "/tmp/harmony_v41_st3_%ld.q4aud",  pid);
    snprintf(q4st_path, sizeof(q4st_path), "/tmp/harmony_v41_st_%ld.q4st",    pid);

    CHECK(build_cohere2_fitq4_pack(coh_path), "Build mini Cohere 2.0 FITQ4_FWHT64 .q4aud");
    CHECK(build_supertonic3_pack(st3_path),   "Build mini Supertonic-3 dilated .q4aud");
    CHECK(build_smart_turn_pack(q4st_path, +2.5f), "Build mini Smart Turn v3.2 .q4st (d=64)");

    /* Initialize Single-PD in-process CDSP + Host Hypervisor Coordinator + Audio Bridge */
    inproc_cdsp_t cdsp;
    CHECK(inproc_cdsp_init(&cdsp) == 0, "Initialize in-process 8 MiB VTCM Single-PD CDSP");

    /* Verify Q4_OP_PING advertises Q4_DSP_CAP_AUDIO_HMX_HYP */
    {
        q4_cmd_t pcmd;
        q4_cpl_t pcpl;
        memset(&pcmd, 0, sizeof(pcmd));
        pcmd.seq    = 1ULL;
        pcmd.opcode = Q4_OP_PING;
        CHECK(inproc_cdsp_submit_cmd(&cdsp, &pcmd, &pcpl) == Q4_OK &&
              (pcpl.flags & Q4_DSP_CAP_AUDIO_HMX_HYP) != 0u,
              "Q4_OP_PING advertises Q4_DSP_CAP_AUDIO_HMX_HYP");
    }

    q4_hyp_host_coord_t coord;
    CHECK(q4_hyp_host_init(&coord, (uintptr_t)cdsp.vtcm_buf, cdsp.vtcm_bytes,
                           NULL, NULL, NULL, 2000u) == Q4_HYP_OK,
          "Initialize host Single-PD CDSP lease coordinator");

    q4_hyp_host_audio_bridge_t bridge;
    CHECK(q4_hyp_host_audio_bridge_init(&bridge, &coord, inproc_cdsp_submit_cmd,
                                        &cdsp, 700u, 25u) == Q4_HYP_OK,
          "Initialize host->cDSP audio HMX bridge");

    q4_audio_npu_backend_t npu_be;
    q4_hyp_host_audio_bind_backend(&bridge, &npu_be);

    /* Open all 3 voice models */
    char err[256] = {0};
    q4_asr_ctx_t *asr = NULL;
    q4_tts_st3_ctx_t *st3 = NULL;
    q4_smart_turn_ctx_t *st_ctx = NULL;
    CHECK(q4_asr_open(coh_path, true, 2, &asr, err, sizeof(err)) == Q4_AUD_OK && asr != NULL,
          "Open Cohere 2.0 FITQ4_FWHT64 model: %s", err);
    CHECK(q4_tts_supertonic3_open(st3_path, true, 2, &st3, err, sizeof(err)) == Q4_AUD_OK && st3 != NULL,
          "Open Supertonic-3 dilated model: %s", err);
    CHECK(q4_smart_turn_open(q4st_path, true, 2, &st_ctx, err, sizeof(err)) == Q4_DUPLEX_OK && st_ctx != NULL,
          "Open Smart Turn v3.2 model: %s", err);

    int16_t pcm16_in[4800];
    gen_speech_pcm16(pcm16_in, 4800u, 0u, 0.35f);

    /* ---------------------------------------------------------------------
     * Capture CPU-only golden references across all 3 models
     * --------------------------------------------------------------------- */
    q4_audio_npu_set_backend(NULL);
    q4_audio_npu_reset_stats();

    q4_asr_result_t coh_cpu;
    memset(&coh_cpu, 0, sizeof(coh_cpu));
    CHECK(asr && q4_asr_transcribe_pcm16(asr, pcm16_in, 4800u, 16000u, "en", &coh_cpu) == Q4_AUD_OK &&
          coh_cpu.text && strcmp(coh_cpu.text, "Hello from NPU HMX!") == 0,
          "CPU golden Cohere 2.0 produces exact transcript '%s'",
          coh_cpu.text ? coh_cpu.text : "(null)");

    q4_tts_st3_params_t st3_prm;
    q4_tts_supertonic3_default_params(&st3_prm);
    st3_prm.voice = "M1";
    st3_prm.lang  = "en";
    st3_prm.seed  = 2026ULL;
    float *st3_f32_cpu = NULL;
    size_t st3_n_cpu = 0u;
    uint32_t st3_sr_cpu = 0u;
    int16_t *st3_i16_cpu = NULL;
    size_t st3_i16_n_cpu = 0u;
    uint32_t st3_i16_sr_cpu = 0u;
    CHECK(st3 &&
          q4_tts_supertonic3_synthesize_f32(st3, "Harmony voice engine.", &st3_prm,
                                            &st3_f32_cpu, &st3_n_cpu, &st3_sr_cpu, NULL) == Q4_AUD_OK &&
          st3_f32_cpu != NULL && st3_n_cpu > 0u && st3_sr_cpu == 44100u &&
          q4_tts_supertonic3_synthesize_pcm16(st3, "Harmony voice engine.", &st3_prm,
                                              &st3_i16_cpu, &st3_i16_n_cpu, &st3_i16_sr_cpu, NULL) == Q4_AUD_OK,
          "CPU golden Supertonic-3 synthesizes 44.1 kHz audio (n=%zu)", st3_n_cpu);

    q4_smart_turn_result_t st_cpu;
    memset(&st_cpu, 0, sizeof(st_cpu));
    CHECK(st_ctx && q4_smart_turn_score_pcm16(st_ctx, pcm16_in, 3200u, 0.50f, &st_cpu) == Q4_DUPLEX_OK &&
          isfinite(st_cpu.eot_prob) && st_cpu.eot_prob > 0.60f,
          "CPU golden Smart Turn v3.2 scores eot=%.6f", st_cpu.eot_prob);

    /* ---------------------------------------------------------------------
     * Activate Live NPU HMX Backend & Verify Zero-Loss Parity Across ALL 3 Models
     * --------------------------------------------------------------------- */
    CHECK(q4_audio_npu_set_backend(&npu_be) == Q4_AUD_OK && q4_audio_npu_is_available(),
          "Bind live Single-PD CDSP Hypervisor NPU HMX backend into src_audio/");

    /* Test 1: Cohere Transcribe 2.0 on Live NPU HMX */
    {
        q4_audio_npu_reset_stats();
        q4_asr_result_t coh_npu;
        memset(&coh_npu, 0, sizeof(coh_npu));
        int rc = asr ? q4_asr_transcribe_pcm16(asr, pcm16_in, 4800u, 16000u, "en", &coh_npu) : -1;
        q4_audio_npu_stats_t nst;
        q4_audio_npu_get_stats(&nst);
        CHECK(rc == Q4_AUD_OK && coh_npu.text && coh_cpu.text &&
              strcmp(coh_npu.text, coh_cpu.text) == 0 &&
              coh_npu.n_tokens == coh_cpu.n_tokens &&
              nst.gemm_ok > 0u && nst.dwconv_ok > 0u && nst.mhsa_ok > 0u && nst.swiglu_ok > 0u,
              "Test 1 [Cohere 2.0 NPU HMX]: 0-diff '%s' (toks=%u, gemm=%llu dw=%llu mhsa=%llu swiglu=%llu)",
              coh_npu.text ? coh_npu.text : "(null)", coh_npu.n_tokens,
              (unsigned long long)nst.gemm_ok, (unsigned long long)nst.dwconv_ok,
              (unsigned long long)nst.mhsa_ok, (unsigned long long)nst.swiglu_ok);
        q4_asr_result_free(&coh_npu);
    }

    /* Test 2: Supertonic-3 on Live NPU HMX + < 1 ms External Barge-In Abort */
    {
        q4_audio_npu_reset_stats();
        float *st3_f32_npu = NULL;
        size_t st3_n_npu = 0u;
        uint32_t st3_sr_npu = 0u;
        int16_t *st3_i16_npu = NULL;
        size_t st3_i16_n_npu = 0u;
        uint32_t st3_i16_sr_npu = 0u;
        int rc1 = st3 ? q4_tts_supertonic3_synthesize_f32(
                      st3, "Harmony voice engine.", &st3_prm,
                      &st3_f32_npu, &st3_n_npu, &st3_sr_npu, NULL) : -1;
        int rc2 = st3 ? q4_tts_supertonic3_synthesize_pcm16(
                      st3, "Harmony voice engine.", &st3_prm,
                      &st3_i16_npu, &st3_i16_n_npu, &st3_i16_sr_npu, NULL) : -1;
        double cos_f32 = (st3_f32_cpu && st3_f32_npu && st3_n_cpu == st3_n_npu)
            ? cosine_f32(st3_f32_cpu, st3_f32_npu, st3_n_cpu) : 0.0;
        double cos_i16 = (st3_i16_cpu && st3_i16_npu && st3_i16_n_cpu == st3_i16_n_npu)
            ? cosine_i16(st3_i16_cpu, st3_i16_npu, st3_i16_n_cpu) : 0.0;
        q4_audio_npu_stats_t nst;
        q4_audio_npu_get_stats(&nst);
        /* Note: Supertonic-3 CPU Q8_0_G32 uses 8-bit activation quantization (W8A8) while
         * Hexagon HMX uses 16-bit activation quantization (W8A16), so across 400 stacked
         * CFG=3.0 ODE + Vocoder GEMMs cos_f32(NPU_W8A16, CPU_W8A8) >= 0.9999 (>40 dB SNR).
         * We also verify exact 0-loss cos >= 0.999999 on F32 weights right below! */
        CHECK(rc1 == Q4_AUD_OK && rc2 == Q4_AUD_OK &&
              st3_n_npu == st3_n_cpu && cos_f32 >= 0.9999 && cos_i16 >= 0.9999 &&
              nst.gemm_ok > 0u && nst.dwconv_ok > 0u && nst.layernorm_ok > 0u,
              "Test 2a [Supertonic-3 Q8_0 NPU W8A16 vs CPU W8A8]: cos_f32=%.8f cos_i16=%.8f (gemm=%llu dw=%llu ln=%llu)",
              cos_f32, cos_i16, (unsigned long long)nst.gemm_ok,
              (unsigned long long)nst.dwconv_ok, (unsigned long long)nst.layernorm_ok);
        free(st3_f32_npu);
        free(st3_i16_npu);

        /* Verify per-layer exact parity on Supertonic-3 F32 (cos >= 0.999999) AND
         * Q8_0_G32 HMX W8A16 (16x256x256, matching Supertonic-3 ConvNeXt dim=256)! */
        {
            const uint32_t lm = 16u, ln = 256u, lk = 256u;
            float *w_f32 = (float *)malloc((size_t)ln * lk * sizeof(float));
            float *x_f32 = (float *)malloc((size_t)lm * lk * sizeof(float));
            float *b_f32 = (float *)malloc((size_t)ln * sizeof(float));
            float *y_ref = (float *)malloc((size_t)lm * ln * sizeof(float));
            float *y_npu = (float *)malloc((size_t)lm * ln * sizeof(float));
            const size_t q8_rstride = (size_t)(lk >> 5) * Q4_AUD_Q8_BLOCK_BYTES;
            uint8_t *w_q8 = (uint8_t *)malloc((size_t)ln * q8_rstride);
            CHECK(w_f32 && x_f32 && b_f32 && y_ref && y_npu && w_q8, "Test 2a-layer alloc");
            if (w_f32 && x_f32 && b_f32 && y_ref && y_npu && w_q8) {
                uint64_t lseed = 0x57312026ULL;
                for (uint32_t i = 0u; i < ln * lk; ++i) w_f32[i] = rng_sym(&lseed, 0.5f);
                for (uint32_t i = 0u; i < lm * lk; ++i) x_f32[i] = rng_sym(&lseed, 1.0f);
                for (uint32_t i = 0u; i < ln;      ++i) b_f32[i] = rng_sym(&lseed, 0.1f);
                q4_aud_gemm((const uint8_t *)w_f32, Q4_AUD_QT_F32, lm, ln, lk, b_f32, x_f32, y_ref, 1);
                int frc = q4_audio_npu_try_gemm(Q4_AUD_NPU_DOMAIN_TTS, (const uint8_t *)w_f32,
                                                Q4_AUD_QT_F32, lm, ln, lk, b_f32, x_f32, y_npu, NULL);
                const double f32_cos = cosine_f32(y_ref, y_npu, (size_t)lm * ln);
                CHECK(frc == Q4_AUD_NPU_OK && f32_cos >= 0.999999,
                      "Test 2a-layer [Supertonic-3 F32 NPU vs CPU]: cos=%.8f (>= 0.999999)", f32_cos);

                for (uint32_t r = 0u; r < ln; ++r) {
                    q4_aud_quantize_q8_0(w_f32 + (size_t)r * lk, w_q8 + (size_t)r * q8_rstride, lk);
                }
                q4_aud_gemm(w_q8, Q4_AUD_QT_Q8_0_G32, lm, ln, lk, b_f32, x_f32, y_ref, 1);
                int qrc = q4_audio_npu_try_gemm(Q4_AUD_NPU_DOMAIN_TTS, w_q8, Q4_AUD_QT_Q8_0_G32,
                                                lm, ln, lk, b_f32, x_f32, y_npu, NULL);
                const double q8_cos = cosine_f32(y_ref, y_npu, (size_t)lm * ln);
                CHECK(qrc == Q4_AUD_NPU_OK && q8_cos >= 0.999985,
                      "Test 2a-layer [Supertonic-3 Q8_0 16x256x256 HMX W8A16 vs FP32]: cos=%.8f (>= 0.999985)",
                      q8_cos);
            }
            free(w_f32); free(x_f32); free(b_f32); free(y_ref); free(y_npu); free(w_q8);
        }

        /* 2b: < 1 ms external barge-in abort directly via DSP external abort flag */
        q4_audio_npu_signal_barge_in();
        const uint64_t t0_us = q4_hyp_host_monotonic_us();
        float dummy_x[64], dummy_w[64 * 64], dummy_y[64];
        memset(dummy_x, 0, sizeof(dummy_x));
        memset(dummy_w, 0, sizeof(dummy_w));
        int ab_rc = q4_audio_npu_try_gemm(Q4_AUD_NPU_DOMAIN_TTS, (const uint8_t *)dummy_w,
                                          Q4_AUD_QT_F32, 1u, 64u, 64u, NULL, dummy_x, dummy_y, NULL);
        const uint64_t dt_us = q4_hyp_host_monotonic_us() - t0_us;
        CHECK(ab_rc == Q4_AUD_NPU_ABORTED && dt_us < 1000ULL &&
              __atomic_load_n(&bridge.dsp_abort_flag, __ATOMIC_ACQUIRE) == 1u,
              "Test 2b [<1ms Barge-In Abort]: ab_rc=%d elapsed=%llu us (< 1000 us)",
              ab_rc, (unsigned long long)dt_us);
        q4_audio_npu_clear_barge_in();
        CHECK(__atomic_load_n(&bridge.dsp_abort_flag, __ATOMIC_ACQUIRE) == 0u,
              "Test 2b: clear_barge_in resets dsp_abort_flag cleanly");
    }

    /* Test 3: Smart Turn v3.2 on Live NPU HMX (d_model=64 exercises streaming HMX tiles!) */
    {
        q4_audio_npu_reset_stats();
        q4_smart_turn_result_t st_npu;
        memset(&st_npu, 0, sizeof(st_npu));
        int rc = st_ctx ? q4_smart_turn_score_pcm16(st_ctx, pcm16_in, 3200u, 0.50f, &st_npu) : -1;
        q4_audio_npu_stats_t nst;
        q4_audio_npu_get_stats(&nst);
        const float diff = fabsf(st_npu.eot_prob - st_cpu.eot_prob);
        CHECK(rc == Q4_DUPLEX_OK && diff < 1e-4f && st_npu.is_complete == st_cpu.is_complete &&
              nst.gemm_ok > 0u && nst.mhsa_ok > 0u && nst.layernorm_ok > 0u,
              "Test 3 [Smart Turn v3.2 NPU HMX]: eot_npu=%.6f vs cpu=%.6f (|diff|=%.6f, gemm=%llu mhsa=%llu ln=%llu)",
              st_npu.eot_prob, st_cpu.eot_prob, diff,
              (unsigned long long)nst.gemm_ok, (unsigned long long)nst.mhsa_ok,
              (unsigned long long)nst.layernorm_ok);
    }

    /* ---------------------------------------------------------------------
     * Test 4: Automatic Lossless CPU Fallback (Disabled / LLM Lease / DSP Preempt)
     * --------------------------------------------------------------------- */
    {
        /* 4a: Disabled bridge -> 100% lossless CPU fallback across all 3 models */
        q4_hyp_host_audio_bridge_set_enabled(&bridge, false);
        q4_audio_npu_reset_stats();
        q4_asr_result_t c_dis;
        int16_t *s_dis = NULL; size_t sn_dis = 0u; uint32_t ssr_dis = 0u;
        q4_smart_turn_result_t t_dis;
        CHECK(q4_asr_transcribe_pcm16(asr, pcm16_in, 4800u, 16000u, "en", &c_dis) == Q4_AUD_OK &&
              strcmp(c_dis.text, coh_cpu.text) == 0 &&
              q4_tts_supertonic3_synthesize_pcm16(st3, "Harmony voice engine.", &st3_prm,
                                                  &s_dis, &sn_dis, &ssr_dis, NULL) == Q4_AUD_OK &&
              sn_dis == st3_i16_n_cpu && memcmp(s_dis, st3_i16_cpu, sn_dis * sizeof(int16_t)) == 0 &&
              q4_smart_turn_score_pcm16(st_ctx, pcm16_in, 3200u, 0.50f, &t_dis) == Q4_DUPLEX_OK &&
              t_dis.eot_prob == st_cpu.eot_prob,
              "Test 4a [Disabled Bridge Fallback]: all 3 models match CPU golden bit-for-bit");
        q4_asr_result_free(&c_dis);
        free(s_dis);
        q4_hyp_host_audio_bridge_set_enabled(&bridge, true);

        /* 4b: High-priority LLM lease contention -> bridge returns PREEMPTED -> lossless CPU fallback */
        bridge.acquire_timeout_ms = 1u;
        q4_hyp_lease_t llm_lease;
        CHECK(q4_hyp_host_acquire_lease(&coord, Q4_HYP_MOD_LLM, 888u,
                                        Q4_HYP_PRIO_BARGE_IN + 10u, 10u, &llm_lease) == Q4_HYP_OK,
              "Test 4b: acquire high-priority LLM lease to test contention fallback");
        q4_audio_npu_reset_stats();
        q4_smart_turn_result_t t_busy;
        CHECK(q4_smart_turn_score_pcm16(st_ctx, pcm16_in, 3200u, 0.50f, &t_busy) == Q4_DUPLEX_OK &&
              t_busy.eot_prob == st_cpu.eot_prob,
              "Test 4b [LLM Contention Fallback]: Smart Turn v3.2 matches CPU golden bit-exact");
        q4_audio_npu_stats_t nst_busy;
        q4_audio_npu_get_stats(&nst_busy);
        CHECK(nst_busy.preempt_fallbacks > 0u,
              "Test 4b: LLM contention increments preempt_fallbacks=%llu",
              (unsigned long long)nst_busy.preempt_fallbacks);
        CHECK(q4_hyp_host_release_lease(&coord, &llm_lease) == Q4_HYP_OK,
              "Test 4b: release LLM lease");
        bridge.acquire_timeout_ms = 25u;

        /* 4c: Live DSP cooperative preemption (Q4_ERR_AUDIO_PREEMPTED) -> lossless CPU fallback */
        atomic_store_explicit(&cdsp.inject_preempt_mode, 1, memory_order_release);
        q4_audio_npu_reset_stats();
        q4_asr_result_t c_pr;
        int16_t *s_pr = NULL; size_t sn_pr = 0u; uint32_t ssr_pr = 0u;
        CHECK(q4_asr_transcribe_pcm16(asr, pcm16_in, 4800u, 16000u, "en", &c_pr) == Q4_AUD_OK &&
              strcmp(c_pr.text, coh_cpu.text) == 0 &&
              q4_tts_supertonic3_synthesize_pcm16(st3, "Harmony voice engine.", &st3_prm,
                                                  &s_pr, &sn_pr, &ssr_pr, NULL) == Q4_AUD_OK &&
              sn_pr == st3_i16_n_cpu && memcmp(s_pr, st3_i16_cpu, sn_pr * sizeof(int16_t)) == 0,
              "Test 4c [DSP Cooperative Preempt Fallback]: Cohere 2.0 + Supertonic-3 match CPU golden bit-exact");
        q4_audio_npu_stats_t nst_pr;
        q4_audio_npu_get_stats(&nst_pr);
        CHECK(nst_pr.preempt_fallbacks > 0u &&
              atomic_load_explicit(&cdsp.preempt_returns, memory_order_acquire) > 0u &&
              cdsp.hyp.hmx_lock_depth == 0u,
              "Test 4c: DSP preemption yields cleanly (preempt_returns=%llu, hmx_lock_depth=%u)",
              (unsigned long long)atomic_load_explicit(&cdsp.preempt_returns, memory_order_acquire),
              cdsp.hyp.hmx_lock_depth);
        q4_asr_result_free(&c_pr);
        free(s_pr);
        atomic_store_explicit(&cdsp.inject_preempt_mode, 0, memory_order_release);
    }

    /* ---------------------------------------------------------------------
     * Test 5: #2095 Zero HMX Power-Off Cycles + VAD Onset & Pipeline Barge-In
     * --------------------------------------------------------------------- */
    {
        for (int cy = 0; cy < 20; ++cy) {
            q4_cmd_t icmd;
            q4_cpl_t icpl;
            memset(&icmd, 0, sizeof(icmd));
            icmd.seq    = 1000ULL + (uint64_t)cy;
            icmd.opcode = Q4_OP_AUDIO_HYP_CTRL;
            icmd.arg[0] = Q4_AUD_HYP_ACT_IDLE_MIN;
            (void)inproc_cdsp_submit_cmd(&cdsp, &icmd, &icpl);
            (void)q4_hyp_host_force_idle_power(&coord);
        }
        q4_hyp_host_stats_t hst;
        q4_hyp_host_get_stats(&coord, &hst);
        CHECK(cdsp.shm.hmx_power_off_calls == 0u && cdsp.shm.hvx_power_off_calls == 0u &&
              hst.hmx_power_off_calls == 0u && hst.hvx_power_off_calls == 0u,
              "Test 5a [#2095 Invariant]: 0 HMX/HVX power-off calls across 20 idle cycles");

        /* 5b: q4_vad_step_ex fires atomic barge-in flag + NPU barge-in on speech onset */
        q4_audio_npu_clear_barge_in();
        q4_aud_vad_state_t vst;
        q4_vad_init(&vst);
        _Atomic bool vad_flag = false;
        int16_t sil10[160], sp10[160];
        memset(sil10, 0, sizeof(sil10));
        for (int f = 0; f < 10; ++f) {
            (void)q4_vad_step_ex(&vst, sil10, 160u, 16000u, &vad_flag, true);
        }
        CHECK(!atomic_load(&vad_flag) &&
              __atomic_load_n(&bridge.dsp_abort_flag, __ATOMIC_ACQUIRE) == 0u,
              "Test 5b: silence does not trip VAD barge-in flag");
        for (int f = 0; f < 40 && !atomic_load(&vad_flag); ++f) {
            gen_speech_pcm16(sp10, 160u, (uint64_t)f * 160u, 0.45f);
            (void)q4_vad_step_ex(&vst, sp10, 160u, 16000u, &vad_flag, true);
        }
        CHECK(atomic_load(&vad_flag) &&
              __atomic_load_n(&bridge.dsp_abort_flag, __ATOMIC_ACQUIRE) == 1u,
              "Test 5b: q4_vad_step_ex fires <1ms barge-in flag & NPU abort on speech onset");
        q4_audio_npu_clear_barge_in();

        /* 5c: q4_audio_pipeline with Q4_AUD_PIPE_BACKEND_HEXAGON_HTP signals NPU barge-in */
        q4_aud_pipe_cfg_t pcfg;
        q4_aud_pipe_cfg_default(&pcfg);
        pcfg.exec_mode = Q4_AUD_PIPE_MODE_SYNC;
        pcfg.backend   = Q4_AUD_PIPE_BACKEND_HEXAGON_HTP;
        pcfg.decode_fn = pipe_noop_decode;
        pcfg.pcm16_cb  = pipe_noop_pcm_cb;
        q4_audio_pipeline_t *pipe = NULL;
        CHECK(q4_aud_pipe_create(&pcfg, &pipe) == Q4_AUD_OK && pipe != NULL,
              "Test 5c: create q4_audio_pipeline with Q4_AUD_PIPE_BACKEND_HEXAGON_HTP");
        if (pipe) {
            q4_aud_pipe_request_abort(pipe);
            CHECK(q4_aud_pipe_is_aborted(pipe) &&
                  __atomic_load_n(&bridge.dsp_abort_flag, __ATOMIC_ACQUIRE) == 1u,
                  "Test 5c: pipeline barge-in abort signals Hexagon NPU abort flag");
            q4_aud_pipe_destroy(pipe);
        }
        q4_audio_npu_clear_barge_in();
    }

    /* ---------------------------------------------------------------------
     * Test 6: 4-Thread Concurrent TSan Torture (Cohere 2.0 + Supertonic-3 +
     *         Smart Turn v3.2 + Live LLM Lease Contention)
     * --------------------------------------------------------------------- */
    {
        tsan_ctx_t tc;
        memset(&tc, 0, sizeof(tc));
        tc.coh_path = coh_path;
        tc.st3_path = st3_path;
        tc.st_ctx   = st_ctx;
        tc.coord    = &coord;
        atomic_init(&tc.stop_llm, 0);

        pthread_t th[4];
        bool cr[4];
        cr[0] = (pthread_create(&th[0], NULL, worker_cohere2,       &tc) == 0);
        cr[1] = (pthread_create(&th[1], NULL, worker_supertonic3,   &tc) == 0);
        cr[2] = (pthread_create(&th[2], NULL, worker_smart_turn,    &tc) == 0);
        cr[3] = (pthread_create(&th[3], NULL, worker_llm_contender, &tc) == 0);

        for (int i = 0; i < 3; ++i) {
            if (cr[i]) pthread_join(th[i], NULL);
        }
        atomic_store_explicit(&tc.stop_llm, 1, memory_order_release);
        if (cr[3]) pthread_join(th[3], NULL);

        q4_hyp_host_audio_bridge_stats_t bst;
        q4_hyp_host_audio_bridge_get_stats(&bridge, &bst);
        CHECK(cr[0] && cr[1] && cr[2] && cr[3] &&
              tc.ok[0] && tc.ok[1] && tc.ok[2] && tc.ok[3] &&
              bst.ops_ok > 0u && cdsp.shm.hmx_power_off_calls == 0u,
              "Test 6 [4-Thread Concurrent TSan]: coh=%d st3=%d st=%d llm=%d (ops_ok=%llu preempt=%llu)",
              (int)tc.ok[0], (int)tc.ok[1], (int)tc.ok[2], (int)tc.ok[3],
              (unsigned long long)bst.ops_ok, (unsigned long long)bst.ops_preempted);
    }

    /* ---------------------------------------------------------------------
     * Test 7: Round-2 Adversarial Regressions ([P1-1], [P1-2], [P1-3], [P2-1])
     * --------------------------------------------------------------------- */
    {
        /* 7a [P1-1]: Post-barge-in ASR & SmartTurn stay LIVE on NPU, and next
         * Supertonic-3 turn auto-clears TTS barge-in & succeeds with ZERO manual clear! */
        q4_audio_npu_set_backend(&npu_be);
        q4_audio_npu_clear_barge_in();
        int16_t *t1_pcm = NULL; size_t t1_n = 0u; uint32_t t1_sr = 0u;
        int rc_t1 = q4_tts_supertonic3_synthesize_pcm16(st3, "Turn one speech.", &st3_prm,
                                                        &t1_pcm, &t1_n, &t1_sr, NULL);
        free(t1_pcm);

        /* Trigger TTS barge-in via production API (NO manual clear_barge_in!) */
        q4_tts_supertonic3_request_abort(st3);
        CHECK(rc_t1 == Q4_AUD_OK &&
              __atomic_load_n(&bridge.dsp_abort_flag, __ATOMIC_ACQUIRE) == 1u &&
              !q4_hyp_host_is_aborted(&coord),
              "Test 7a [P1-1]: TTS barge-in sets dsp_abort_flag=1 without tripping global coord abort");

        /* Immediately run Cohere 2.0 ASR + Smart Turn v3.2 during user barge-in speech */
        q4_audio_npu_reset_stats();
        q4_asr_result_t post_barge_asr;
        memset(&post_barge_asr, 0, sizeof(post_barge_asr));
        int rc_asr_pb = q4_asr_transcribe_pcm16(asr, pcm16_in, 4800u, 16000u, "en", &post_barge_asr);
        q4_smart_turn_result_t post_barge_st;
        memset(&post_barge_st, 0, sizeof(post_barge_st));
        int rc_st_pb = q4_smart_turn_score_pcm16(st_ctx, pcm16_in, 3200u, 0.50f, &post_barge_st);
        q4_audio_npu_stats_t pb_nst;
        q4_audio_npu_get_stats(&pb_nst);
        CHECK(rc_asr_pb == Q4_AUD_OK && post_barge_asr.text &&
              strcmp(post_barge_asr.text, coh_cpu.text) == 0 &&
              rc_st_pb == Q4_DUPLEX_OK && fabsf(post_barge_st.eot_prob - st_cpu.eot_prob) < 1e-4f &&
              pb_nst.npu_calls_ok > 0u && pb_nst.barge_in_aborts == 0u,
              "Test 7a [P1-1]: Post-barge ASR+SmartTurn stay on NPU (npu_ok=%llu aborts=%llu)",
              (unsigned long long)pb_nst.npu_calls_ok, (unsigned long long)pb_nst.barge_in_aborts);
        q4_asr_result_free(&post_barge_asr);

        /* Now run Turn 2 Supertonic-3 WITHOUT any manual clear_barge_in() */
        q4_audio_npu_reset_stats();
        int16_t *t2_pcm = NULL; size_t t2_n = 0u; uint32_t t2_sr = 0u;
        int rc_t2 = q4_tts_supertonic3_synthesize_pcm16(st3, "Harmony voice engine.", &st3_prm,
                                                        &t2_pcm, &t2_n, &t2_sr, NULL);
        q4_audio_npu_stats_t t2_nst;
        q4_audio_npu_get_stats(&t2_nst);
        CHECK(rc_t2 == Q4_AUD_OK && t2_pcm != NULL && t2_n == st3_i16_n_cpu &&
              t2_nst.gemm_ok > 0u && t2_nst.barge_in_aborts == 0u &&
              __atomic_load_n(&bridge.dsp_abort_flag, __ATOMIC_ACQUIRE) == 0u,
              "Test 7a [P1-1]: Turn2 Supertonic-3 auto-clears barge-in & succeeds on NPU (rc=%d n=%zu gemm=%llu)",
              rc_t2, t2_n, (unsigned long long)t2_nst.gemm_ok);
        free(t2_pcm);

        /* 7b [P1-2]: st3_layernorm & st3_dwconv1d_edge propagate Q4_AUD_NPU_ABORTED -> Q4_AUD_ERR_ABORT */
        r2_abort_wrap_t rw;
        memset(&rw, 0, sizeof(rw));
        rw.inner       = npu_be;
        rw.abort_on_ln = 2u;
        rw.abort_on_dw = 0u;
        atomic_init(&rw.ln_calls, 0u);
        atomic_init(&rw.dw_calls, 0u);
        q4_audio_npu_backend_t wrap_be;
        memset(&wrap_be, 0, sizeof(wrap_be));
        wrap_be.ctx             = &rw;
        wrap_be.gemm            = r2_wrap_gemm;
        wrap_be.dwconv1d        = r2_wrap_dwconv1d;
        wrap_be.layernorm       = r2_wrap_layernorm;
        wrap_be.signal_barge_in = r2_wrap_sig_barge;
        wrap_be.clear_barge_in  = r2_wrap_clr_barge;
        q4_audio_npu_set_backend(&wrap_be);

        float *ab_pcm = NULL; size_t ab_n = 0u; uint32_t ab_sr = 0u;
        int rc_ln_ab = q4_tts_supertonic3_synthesize_f32(st3, "Harmony voice engine.", &st3_prm,
                                                         &ab_pcm, &ab_n, &ab_sr, NULL);
        CHECK(rc_ln_ab == Q4_AUD_ERR_ABORT && ab_pcm == NULL && ab_n == 0u,
              "Test 7b [P1-2]: st3_layernorm NPU abort propagates Q4_AUD_ERR_ABORT (rc=%d)", rc_ln_ab);
        free(ab_pcm);

        rw.abort_on_ln = 0u;
        rw.abort_on_dw = 1u;
        atomic_store_explicit(&rw.ln_calls, 0u, memory_order_release);
        atomic_store_explicit(&rw.dw_calls, 0u, memory_order_release);
        ab_pcm = NULL; ab_n = 0u; ab_sr = 0u;
        int rc_dw_ab = q4_tts_supertonic3_synthesize_f32(st3, "Harmony voice engine.", &st3_prm,
                                                         &ab_pcm, &ab_n, &ab_sr, NULL);
        CHECK(rc_dw_ab == Q4_AUD_ERR_ABORT && ab_pcm == NULL && ab_n == 0u,
              "Test 7b [P1-2]: st3_dwconv1d_edge NPU abort propagates Q4_AUD_ERR_ABORT (rc=%d)", rc_dw_ab);
        free(ab_pcm);
        q4_audio_npu_set_backend(&npu_be);

        /* 7c [P1-3]: FITQ4_FWHT64 fails closed on insufficient VTCM (never returns Q4_HYP_OK w/ zeros!),
         * rejects K > 0xFFFFFFC0u u32 wrap, and LayerNorm rejects non-finite eps. */
        {
            const uint32_t tiny_vtcm_b = Q4_HYP_VTCM_MIN_BYTES; /* 4 MiB minimum tier */
            void *tiny_mem = NULL;
            CHECK(posix_memalign(&tiny_mem, Q4_HYP_ALIGN_HMX_CROUTON, tiny_vtcm_b) == 0 && tiny_mem != NULL,
                  "Test 7c: alloc 4 MiB VTCM for FITQ4_FWHT64 overflow fallback check");
            if (tiny_mem) {
                memset(tiny_mem, 0, tiny_vtcm_b);
                q4_cdsp_hypervisor_t thyp;
                q4_hyp_lease_t tlease;
                memset(&thyp, 0, sizeof(thyp));
                memset(&tlease, 0, sizeof(tlease));
                CHECK(q4_hyp_init(&thyp, (uintptr_t)tiny_mem, tiny_vtcm_b, NULL, NULL, NULL, 1000u, 100ULL) == Q4_HYP_OK &&
                      q4_hyp_acquire_lease(&thyp, Q4_HYP_MOD_AUDIO_ASR, 42u,
                                           (uint32_t)q4_hyp_default_priority(Q4_HYP_MOD_AUDIO_ASR),
                                           100ULL, &tlease) == Q4_HYP_OK,
                      "Test 7c: init & lease 4 MiB VTCM hypervisor");
                /* Pick K large enough that 2 * align128(align64(K) * 4) > av.conv_scratch_bytes */
                q4_hyp_audio_vtcm_t tav;
                int av_rc = q4_hyp_vtcm_bind_audio(&tlease.plan, &tav);
                const uint32_t k_big = (av_rc == Q4_HYP_OK)
                    ? (((tav.conv_scratch_bytes / 8u) + 128u) & ~63u)
                    : 65536u;
                const size_t nb64 = (size_t)(k_big >> 6);
                uint8_t *w_big = (uint8_t *)calloc(4u * nb64, Q4_AUD_HMX_FITQ4_BLK_BYTES);
                float   *x_big = (float *)calloc(k_big, sizeof(float));
                float    y_big[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
                CHECK(w_big != NULL && x_big != NULL, "Test 7c: alloc FITQ4_FWHT64 scratch");
                if (w_big && x_big) {
                    int frc = q4_audio_hmx_linear_stream(&thyp, &tlease, w_big,
                                                         Q4_AUD_HMX_QT_FITQ4_FWHT64,
                                                         1u, 4u, k_big, NULL, x_big, y_big, 0);
                    CHECK(frc == Q4_HYP_ERR_VTCM,
                          "Test 7c [P1-3]: FITQ4_FWHT64 oversized K=%u fails closed with Q4_HYP_ERR_VTCM (rc=%d)",
                          k_big, frc);
                    int wrc = q4_audio_gemv_fitq4_fwht64(&thyp, &tlease, w_big,
                                                         1u, 0xFFFFFFE0u, NULL, x_big, y_big);
                    CHECK(wrc == Q4_HYP_ERR_ARG,
                          "Test 7c [P1-3]: FITQ4_FWHT64 K=0xFFFFFFE0u wrap rejected (rc=%d)", wrc);
                    float ln_x[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
                    float ln_w[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
                    float ln_y[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                    int nrc1 = q4_audio_layernorm_exec(&thyp, &tlease, ln_x, ln_w, NULL, 1u, 4u, NAN, ln_y);
                    int nrc2 = q4_audio_layernorm_exec(&thyp, &tlease, ln_x, ln_w, NULL, 1u, 4u, INFINITY, ln_y);
                    CHECK(nrc1 == Q4_HYP_ERR_ARG && nrc2 == Q4_HYP_ERR_ARG,
                          "Test 7c [P1-3]: LayerNorm rejects NaN/Inf eps (rc=%d,%d)", nrc1, nrc2);
                }
                free(w_big);
                free(x_big);
                (void)q4_hyp_release_lease(&thyp, &tlease, 200ULL);
                (void)q4_hyp_shutdown(&thyp);
                free(tiny_mem);
            }
        }

        /* 7d [P2-1]: Multi-drainer concurrent q4_audio_npu_set_backend stress (0 deadlocks, 0 races) */
        {
            r2_drain_ctx_t dc;
            dc.be = &npu_be;
            atomic_init(&dc.done_count, 0u);
            pthread_t dt[4];
            bool dcr[4];
            for (int i = 0; i < 4; ++i) {
                dcr[i] = (pthread_create(&dt[i], NULL, worker_drain_toggle, &dc) == 0);
            }
            for (int i = 0; i < 4; ++i) {
                if (dcr[i]) pthread_join(dt[i], NULL);
            }
            CHECK(dcr[0] && dcr[1] && dcr[2] && dcr[3] &&
                  atomic_load_explicit(&dc.done_count, memory_order_acquire) == 4u,
                  "Test 7d [P2-1]: 4-thread concurrent set_backend drain_waiters completes deadlock-free");
            q4_audio_npu_set_backend(&npu_be);
        }
    }

    /* Clean teardown */
    q4_audio_npu_set_backend(NULL);
    q4_asr_result_free(&coh_cpu);
    free(st3_f32_cpu);
    free(st3_i16_cpu);
    q4_asr_close(asr);
    q4_tts_supertonic3_close(st3);
    q4_smart_turn_close(st_ctx);
    CHECK(q4_hyp_host_destroy(&coord) == Q4_HYP_OK, "Destroy host CDSP coordinator cleanly");
    inproc_cdsp_destroy(&cdsp);
    unlink(coh_path);
    unlink(st3_path);
    unlink(q4st_path);

    printf("\n=== Harmony v4.1 Track 5C-Audio Live NPU HMX E2E Summary: %d passed, %d failed ===\n",
           g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
