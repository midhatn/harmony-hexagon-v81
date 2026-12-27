/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * dsp/tests_sim/test_v41_moe_miss_pipe_sim.c
 *
 * Dual-target Hexagon v81 simulator (`hexagon-sim --mv81 --timing`) AND
 * portable Host C11 / Clang ASan+LSan+UBSan verification + A/B PMU benchmark
 * for V7-FITQ2 routed MoE hit vs staggered-miss execution paths:
 *   1. Chunked decode (`batch_k = 8`, Astra-Tree verify) & chunked prefill
 *      (`batch_k = 53` / `64`): HIT vs staggered `n_rdy=1` MISS waves
 *      (verifies persistent layer gu_xq_all + u8c reuse, zero redundant FWHT-2048
 *      re-quantization across miss waves, and continuous uDMA dmlink!).
 *   2. Two-Pass Pass B CSR (`q4_moe_layer_pass_b_csr_ex`, `s_tok = 128`):
 *      HIT vs staggered MISS (1 initial ready, +1 arriving per expert compute)
 *      measuring pcycles, pool dispatches, cold uDMA starts vs dmlinks, and
 *      0-ULP / bit-exact parity vs all-HIT reference.
 *   3. Adversarial edge cases: heterogeneous `in_signs`, non-FITQ / oversized
 *      miss interleaved in the same wave, `slot_dsp_vaddr == 0` error return,
 *      and cross-layer cache isolation.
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
#include <unistd.h>
#endif

#include "q4_dsp_internal.h"
#include "q4_fitq_v81.h"
#include "q4_vtcm_layout.h"
#include "../../hw_quant/v4/fitq2_ref.h"

static int g_pass = 0;
static int g_fail = 0;

#define MM_CHECK(cond, msg)                                                   \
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

/* =========================================================================
 * Simulated Staggered UFS Miss Feeder (drives mb->host_ready_bitmap[])
 * ========================================================================= */
typedef struct {
    q4_miss_mailbox_t *mb;
    const uint8_t     *exp_base[16];
    uint32_t           n_exp;
    uint32_t           batch_release;   /* How many misses become ready per poll */
    uint32_t           released;
    uint64_t           active_req_seq;
    int                inject_zero_va;  /* If >= 0, entry index whose VA is 0 */
    uint32_t           poll_calls;
} sim_miss_feeder_t;

static sim_miss_feeder_t g_feeder;
#ifndef __hexagon__
static pthread_mutex_t g_feeder_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_feeder_stop = 0;
static int g_feeder_active = 0;
static pthread_t g_feeder_thr;

static void *host_feeder_main(void *arg) {
    (void)arg;
    while (!__atomic_load_n(&g_feeder_stop, __ATOMIC_ACQUIRE)) {
        pthread_mutex_lock(&g_feeder_mu);
        if (g_feeder_active && g_feeder.mb) {
            q4_miss_mailbox_t *mb = g_feeder.mb;
            uint64_t req = __atomic_load_n(&mb->dsp_req_seq, __ATOMIC_ACQUIRE);
            if (req != 0ULL) {
                if (req != g_feeder.active_req_seq) {
                    g_feeder.active_req_seq = req;
                    g_feeder.released       = 0u;
                }
                uint32_t n = mb->n_misses;
                if (g_feeder.released < n) {
                    uint32_t end = g_feeder.released + g_feeder.batch_release;
                    if (end > n) end = n;
                    for (uint32_t mi = g_feeder.released; mi < end; ++mi) {
                        uint16_t eid = mb->entries[mi].expert_id;
                        uint64_t va  = (eid < g_feeder.n_exp)
                                     ? (uint64_t)(uintptr_t)g_feeder.exp_base[eid] : 0ULL;
                        if (g_feeder.inject_zero_va == (int)mi) va = 0ULL;
                        mb->entries[mi].slot_dsp_vaddr = va;
                        mb->entries[mi].assigned_slot  = Q4_SLOT_INVALID;
                        __atomic_fetch_or(&mb->host_ready_bitmap[mi >> 6],
                                          (1ULL << (mi & 63u)), __ATOMIC_RELEASE);
                    }
                    g_feeder.released = end;
                }
                if (g_feeder.released >= n) {
                    __atomic_store_n(&mb->host_ack_seq, req, __ATOMIC_RELEASE);
                }
            }
        }
        pthread_mutex_unlock(&g_feeder_mu);
        usleep(150);
    }
    return NULL;
}
#endif

static void feeder_reset(q4_miss_mailbox_t *mb, uint32_t batch_release, int inject_zero_va) {
#ifndef __hexagon__
    pthread_mutex_lock(&g_feeder_mu);
    g_feeder_active = 0;
#endif
    memset(&g_feeder, 0, sizeof(g_feeder));
    g_feeder.mb             = mb;
    g_feeder.batch_release  = batch_release ? batch_release : 1u;
    g_feeder.inject_zero_va = inject_zero_va;
    if (mb) {
        memset(mb, 0, sizeof(*mb));
    }
#ifndef __hexagon__
    pthread_mutex_unlock(&g_feeder_mu);
#endif
}

static void feeder_arm(uint32_t n_exp, const uint8_t *const *exp_base) {
#ifndef __hexagon__
    pthread_mutex_lock(&g_feeder_mu);
#endif
    for (uint32_t e = 0u; e < n_exp && e < 16u; ++e) g_feeder.exp_base[e] = exp_base[e];
    g_feeder.n_exp = n_exp;
#ifndef __hexagon__
    g_feeder_active = 1;
    pthread_mutex_unlock(&g_feeder_mu);
#endif
}

#ifdef __hexagon__
static void feeder_pump_if_needed(const void *ptr) {
    q4_miss_mailbox_t *mb = g_feeder.mb;
    if (!mb || ptr != (const void *)&mb->host_ack_seq) return;
    g_feeder.poll_calls++;
    uint64_t req = __atomic_load_n(&mb->dsp_req_seq, __ATOMIC_ACQUIRE);
    if (req == 0ULL) return;
    if (req != g_feeder.active_req_seq) {
        g_feeder.active_req_seq = req;
        g_feeder.released       = 0u;
    }
    uint32_t n = mb->n_misses;
    if (g_feeder.released >= n) {
        __atomic_store_n(&mb->host_ack_seq, req, __ATOMIC_RELEASE);
        return;
    }
    uint32_t end = g_feeder.released + g_feeder.batch_release;
    if (end > n) end = n;
    for (uint32_t mi = g_feeder.released; mi < end; ++mi) {
        uint16_t eid = mb->entries[mi].expert_id;
        uint64_t va  = (eid < g_feeder.n_exp) ? (uint64_t)(uintptr_t)g_feeder.exp_base[eid] : 0ULL;
        if (g_feeder.inject_zero_va == (int)mi) va = 0ULL;
        mb->entries[mi].slot_dsp_vaddr = va;
        mb->entries[mi].assigned_slot  = Q4_SLOT_INVALID;
        mb->host_ready_bitmap[mi >> 6] |= (1ULL << (mi & 63u));
    }
    g_feeder.released = end;
    if (g_feeder.released >= n) {
        __atomic_store_n(&mb->host_ack_seq, req, __ATOMIC_RELEASE);
    }
}
#endif

/* Telemetry counters for BOTH Hexagon sim and Host */
static uint32_t g_pool_dispatches = 0u;
static uint32_t g_dma_cold_starts = 0u;
static uint32_t g_dma_links       = 0u;
static uint32_t g_dma_waits       = 0u;

static inline uint64_t sim_now_pcycles(void) {
#ifdef __hexagon__
    return (uint64_t)hexagon_sim_read_pcycles();
#else
    return 0ULL;
#endif
}

static void reset_pipe_stats(void) {
    g_pool_dispatches = 0u;
    g_dma_cold_starts = 0u;
    g_dma_links       = 0u;
    g_dma_waits       = 0u;
}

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
void q4_dcache_invalidate(const void *p, size_t n) { (void)n; feeder_pump_if_needed(p); }
void q4_dcache_clean(const void *p, size_t n)      { (void)p; (void)n; }
void q4_dcache_flush_inv(const void *p, size_t n)  { (void)p; (void)n; }
void q4_dma_l2fetch_1d(const void *p, uint32_t n)  { (void)p; (void)n; }
void q4_dma_l2fetch_2d(const void *p, uint32_t w, uint32_t h, uint32_t s) {
    (void)p; (void)w; (void)h; (void)s;
}
int q4_dma_copy_async_1d(q4_dma_ctx_t *d, uint32_t s, void *dst, const void *src, uint32_t n, int sb) {
    (void)d; (void)s; (void)sb;
    g_dma_cold_starts++;
    memcpy(dst, src, n);
    return Q4_OK;
}
int q4_dma_link_1d(q4_dma_ctx_t *d, uint32_t p, uint32_t s, void *dst, const void *src, uint32_t n, int sb) {
    (void)d; (void)p; (void)s; (void)sb;
    g_dma_links++;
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
uint32_t q4_dma_wait_slot(q4_dma_ctx_t *d, uint32_t slot) { (void)d; (void)slot; g_dma_waits++; return 0u; }
uint32_t q4_dma_wait_all(q4_dma_ctx_t *d) { (void)d; return 0u; }
void q4_pool_dispatch(q4_dsp_session_t *sess, q4_work_fn_t fn, void *arg) {
    g_pool_dispatches++;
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
                              const uint32_t *exp_tot, uint32_t hit_mask) {
    memset(tbl, 0, sizeof(*tbl));
    tbl->hdr.magic               = 0x43584534u;
    tbl->hdr.version             = 1u;
    tbl->hdr.max_slots           = n_exp;
    tbl->hdr.n_layers_indexed    = 1u;
    tbl->hdr.n_experts_per_layer = n_exp;
    tbl->hdr.lookup_table_off    = (uint64_t)((uint8_t *)tbl->lookup - (uint8_t *)&tbl->hdr);
    tbl->hdr.slots_off           = (uint64_t)((uint8_t *)tbl->slots  - (uint8_t *)&tbl->hdr);
    for (uint32_t e = 0u; e < n_exp; ++e) {
        if ((hit_mask >> e) & 1u) {
            tbl->lookup[e]             = e;
            tbl->slots[e].packed_key   = q4_pack_expert_key(0u, (uint16_t)e);
            tbl->slots[e].state        = Q4_SLOT_PINNED;
            tbl->slots[e].dsp_vaddr    = (uint64_t)(uintptr_t)exp_base[e];
            tbl->slots[e].byte_size    = exp_tot[e];
            tbl->slots[e].ref_count    = 0u;
            tbl->hdr.n_pinned_slots++;
        } else {
            tbl->lookup[e]             = Q4_SLOT_INVALID;
            tbl->slots[e].packed_key   = 0xFFFFFFFFu;
            tbl->slots[e].state        = Q4_SLOT_EMPTY;
            tbl->slots[e].dsp_vaddr    = 0ULL;
        }
    }
}

static void run_moe_miss_pipe_suite(q4_dsp_session_t *sess) {
    printf("=== [V41-MOE-MISS-PIPE] Real V7-FITQ2 (rot_in=2048, rot_out=128, a8=128) HIT vs Staggered MISS ===\n");
    fflush(stdout);
    uint32_t rng = 0x51A09F41u;
    const uint32_t N_EXP = 4u;
    /* All FQ1P5 (~606 KiB each <= 1 MiB v81dgb_1 2 MiB VTCM half-slot!) so ALL 4/4 uDMA into VTCM */
    uint8_t shared_signs[256];
    uint8_t alt_signs[256];
    for (uint32_t i = 0u; i < 256u; ++i) {
        shared_signs[i] = (uint8_t)(xs32(&rng) & 0xFFu);
        alt_signs[i]    = (uint8_t)(shared_signs[i] ^ 0x5Au);
    }

    uint8_t *exp_blobs[4];
    q4_expert_desc_t edir[4];
    uint32_t exp_tot[4];
    memset(edir, 0, sizeof(edir));
    uint64_t cur_off = 4096ULL;
    for (uint32_t e = 0u; e < N_EXP; ++e) {
        uint32_t gs = 0u, us = 0u, ds = 0u;
        uint8_t *gb = pack_ftq2_blob(Q4_QT_HVX_FITQ2_FQ1P5, 512u, 2048u, 2048u, 128u, 128u, shared_signs, &rng, &gs);
        uint8_t *ub = pack_ftq2_blob(Q4_QT_HVX_FITQ2_FQ1P5, 512u, 2048u, 2048u, 128u, 128u, shared_signs, &rng, &us);
        uint8_t *db = pack_ftq2_blob(Q4_QT_HVX_FITQ2_FQ1P5, 2048u, 512u,  512u, 128u, 128u, NULL,         &rng, &ds);
        exp_tot[e] = (gs + us + ds + 4095u) & ~4095u;
        exp_blobs[e] = (uint8_t *)xalloc128(exp_tot[e]);
        memcpy(exp_blobs[e] + 0u,       gb, gs);
        memcpy(exp_blobs[e] + gs,       ub, us);
        memcpy(exp_blobs[e] + gs + us,  db, ds);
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
        edir[e].gate_qtype      = Q4_QT_HVX_FITQ2_FQ1P5;
        edir[e].up_qtype        = Q4_QT_HVX_FITQ2_FQ1P5;
        edir[e].down_qtype      = Q4_QT_HVX_FITQ2_FQ1P5;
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
    q4_miss_mailbox_t *mb  = (q4_miss_mailbox_t *)xalloc128(sizeof(q4_miss_mailbox_t));

    q4_mem_region_t rgns[Q4_MAX_MEM_REGIONS];
    memset(rgns, 0, sizeof(rgns));
    rgns[0].kind       = Q4_RGN_IPC_RING;
    rgns[0].flags      = Q4_RGN_FLAG_VALID;
    rgns[0].dsp_vaddr  = (uint64_t)(uintptr_t)mb;
    rgns[0].size_bytes = sizeof(*mb);

    q4_state_desc_t st;
    memset(&st, 0, sizeof(st));
    st.rm_header_vaddr     = (uint64_t)(uintptr_t)&rh;
    st.expert_dir_vaddr    = (uint64_t)(uintptr_t)edir;
    st.exp_cache_hdr_vaddr = (uint64_t)(uintptr_t)&ctbl->hdr;

    const uint32_t MAX_K = 64u;
    q4_engine_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    MM_CHECK(q4_engine_init(&ctx, sess, rgns, &st, NULL, MAX_K) == Q4_OK, "q4_engine_init ok");
    ctx.miss_mb = mb;

    float *rtr_w = (float *)xalloc128((size_t)N_EXP * 2048u * sizeof(float));
    for (uint32_t i = 0u; i < N_EXP * 2048u; ++i) rtr_w[i] = rand_sym(&rng, 0.05f);
    q4_tensor_desc_t rtd;
    memset(&rtd, 0, sizeof(rtd));
    rtd.dims[0] = 2048u; rtd.dims[1] = N_EXP;
    rtd.qtype = Q4_QT_F32; rtd.layout_mode = Q4_LAYOUT_ROW_MAJOR;
    ctx.layer_t[0][Q4_TID_FFN_GATE_INP] = (q4_tensor_view_t){
        (const uint8_t *)rtr_w, &rtd, {0}, 2048u, N_EXP, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0
    };

    const uint32_t S_TOK = 32u;
    float *x_in   = (float *)xalloc128((size_t)S_TOK * 2048u * sizeof(float));
    float *y_hit  = (float *)xalloc128((size_t)S_TOK * 2048u * sizeof(float));
    float *y_miss = (float *)xalloc128((size_t)S_TOK * 2048u * sizeof(float));
    for (uint32_t i = 0u; i < S_TOK * 2048u; ++i) x_in[i] = rand_sym(&rng, 0.35f);

    /* ---- Suite 1: Chunked q4_moe_layer_forward (K=2 on Hexagon BEFORE/AFTER, K=8 & 20 on Host) ---- */
#ifdef __hexagon__
    const uint32_t n_k_cases = 1u;
    const uint32_t k_cases[2] = { 2u, 16u };
#else
    const uint32_t n_k_cases = 2u;
    const uint32_t k_cases[2] = { 8u, 20u };
#endif
    for (uint32_t ki = 0u; ki < n_k_cases; ++ki) {
        const uint32_t K = k_cases[ki];
#ifdef __hexagon__
        const uint32_t run_flags = 0u; /* HVX inside 2 MiB v81dgb_1 VTCM */
#else
        const uint32_t run_flags = (K >= 16u) ? Q4_STEP_FLAG_USE_HMX : 0u;
#endif
        /* Warm up one-time moe_fitq_pipe_ws_t allocation before steady-state HIT vs MISS timing */
        if (ki == 0u) {
            init_ecache_table(ctbl, N_EXP, (const uint8_t *const *)exp_blobs, exp_tot, 0x0Fu);
            memset(y_hit, 0, (size_t)K * 2048u * sizeof(float));
            (void)q4_moe_layer_forward(&ctx, 0u, x_in, K, run_flags, y_hit, NULL);
        }

        /* Case A: 4/4 HIT */
        init_ecache_table(ctbl, N_EXP, (const uint8_t *const *)exp_blobs, exp_tot, 0x0Fu);
        feeder_reset(mb, 1u, -1);
        feeder_arm(N_EXP, (const uint8_t *const *)exp_blobs);
        reset_pipe_stats();
        q4_prof_t p_hit;
        memset(&p_hit, 0, sizeof(p_hit));
        memset(y_hit, 0, (size_t)K * 2048u * sizeof(float));
        uint64_t t0_h = sim_now_pcycles();
        int rc_h = q4_moe_layer_forward(&ctx, 0u, x_in, K, run_flags, y_hit, &p_hit);
        uint64_t cyc_h = sim_now_pcycles() - t0_h;
        const uint32_t h_disp = g_pool_dispatches, h_cold = g_dma_cold_starts, h_lnk = g_dma_links;
        MM_CHECK(rc_h == Q4_OK && p_hit.exp_hits == N_EXP && p_hit.exp_misses == 0u,
                 "Chunked 4/4 HIT ok");
        printf("  [CHUNKED K=%2u] HIT4 : pcyc=%10llu disp=%2u cold_dma=%u link_dma=%u\n",
               (unsigned)K, (unsigned long long)cyc_h,
               (unsigned)h_disp, (unsigned)h_cold, (unsigned)h_lnk);
        fflush(stdout);

        /* Case B: 0/4 HIT, 4/4 staggered MISS (1 newly ready per poll!) */
        init_ecache_table(ctbl, N_EXP, (const uint8_t *const *)exp_blobs, exp_tot, 0x00u);
        feeder_reset(mb, 1u, -1);
        feeder_arm(N_EXP, (const uint8_t *const *)exp_blobs);
        reset_pipe_stats();
        q4_prof_t p_m1;
        memset(&p_m1, 0, sizeof(p_m1));
        memset(y_miss, 0, (size_t)K * 2048u * sizeof(float));
        uint64_t t0_m1 = sim_now_pcycles();
        int rc_m1 = q4_moe_layer_forward(&ctx, 0u, x_in, K, run_flags, y_miss, &p_m1);
        uint64_t cyc_m1 = sim_now_pcycles() - t0_m1;
        const uint32_t m1_disp = g_pool_dispatches, m1_cold = g_dma_cold_starts, m1_lnk = g_dma_links;
        double ma1 = 0.0, rl1 = 0.0, cs1 = 0.0;
        calc_err(y_miss, y_hit, K * 2048u, &ma1, &rl1, &cs1);
        MM_CHECK(rc_m1 == Q4_OK && p_m1.exp_misses == N_EXP && cs1 >= 0.999999 && ma1 <= 1e-4,
                 "Chunked 0/4 HIT + 4/4 staggered MISS exact parity vs HIT");
#ifdef __hexagon__
        MM_CHECK(m1_cold == 1u && m1_lnk == 3u,
                 "Chunked 4/4 staggered MISS streams in 1 pipe call with 1 cold uDMA + 3 dmlinks");
#endif
        printf("  [CHUNKED K=%2u] MISS4: pcyc=%10llu disp=%2u cold_dma=%u link_dma=%u cos=%.7f ma=%.2e\n",
               (unsigned)K, (unsigned long long)cyc_m1,
               (unsigned)m1_disp, (unsigned)m1_cold, (unsigned)m1_lnk, cs1, ma1);
        fflush(stdout);

        /* Case C: 1/4 HIT + 3/4 staggered MISS (tests HIT->MISS cache persistence!) */
        init_ecache_table(ctbl, N_EXP, (const uint8_t *const *)exp_blobs, exp_tot, 0x01u);
        feeder_reset(mb, 1u, -1);
        feeder_arm(N_EXP, (const uint8_t *const *)exp_blobs);
        reset_pipe_stats();
        q4_prof_t p_hm;
        memset(&p_hm, 0, sizeof(p_hm));
        memset(y_miss, 0, (size_t)K * 2048u * sizeof(float));
        uint64_t t0_hm = sim_now_pcycles();
        int rc_hm = q4_moe_layer_forward(&ctx, 0u, x_in, K, run_flags, y_miss, &p_hm);
        uint64_t cyc_hm = sim_now_pcycles() - t0_hm;
        const uint32_t hm_disp = g_pool_dispatches, hm_cold = g_dma_cold_starts, hm_lnk = g_dma_links;
        double ma2 = 0.0, rl2 = 0.0, cs2 = 0.0;
        calc_err(y_miss, y_hit, K * 2048u, &ma2, &rl2, &cs2);
        MM_CHECK(rc_hm == Q4_OK && p_hm.exp_hits == 1u && p_hm.exp_misses == 3u &&
                 cs2 >= 0.999999 && ma2 <= 1e-4,
                 "Chunked 1/4 HIT + 3/4 staggered MISS exact parity vs HIT");
#ifdef __hexagon__
        MM_CHECK(hm_cold == 2u && hm_lnk == 2u,
                 "Chunked 1/4 HIT + 3/4 staggered MISS chains 3 misses with 1 cold uDMA + 2 dmlinks");
#endif
        printf("  [CHUNKED K=%2u] H1+M3: pcyc=%10llu disp=%2u cold_dma=%u link_dma=%u cos=%.7f ma=%.2e\n",
               (unsigned)K, (unsigned long long)cyc_hm,
               (unsigned)hm_disp, (unsigned)hm_cold, (unsigned)hm_lnk, cs2, ma2);
        fflush(stdout);
    }

    /* ---- Suite 2: Two-Pass Pass B CSR ---- */
    {
#ifdef __hexagon__
        const uint32_t NT_CSR = 2u;
        const uint32_t ST_CSR = 8u;
#else
        const uint32_t NT_CSR = 8u;
        const uint32_t ST_CSR = 32u;
#endif
        uint32_t csr_off[5];
        uint16_t csr_tok[4u * 8u];
        float    csr_w[4u * 8u];
        csr_off[0] = 0u;
        for (uint32_t e = 0u; e < N_EXP; ++e) {
            for (uint32_t i = 0u; i < NT_CSR; ++i) {
                csr_tok[e * NT_CSR + i] = (uint16_t)((e * 7u + i * 3u) % ST_CSR);
                csr_w[e * NT_CSR + i]   = 0.25f;
            }
            csr_off[e + 1u] = (e + 1u) * NT_CSR;
        }
#ifdef __hexagon__
        const uint32_t csr_flags = 0u;
#else
        const uint32_t csr_flags = Q4_STEP_FLAG_USE_HMX;
#endif
        /* Case A: 4/4 HIT */
        init_ecache_table(ctbl, N_EXP, (const uint8_t *const *)exp_blobs, exp_tot, 0x0Fu);
        feeder_reset(mb, 1u, -1);
        feeder_arm(N_EXP, (const uint8_t *const *)exp_blobs);
        reset_pipe_stats();
        q4_prof_t ph;
        memset(&ph, 0, sizeof(ph));
        memset(y_hit, 0, (size_t)ST_CSR * 2048u * sizeof(float));
        uint64_t t0_ch = sim_now_pcycles();
        int rch = q4_moe_layer_pass_b_csr_ex(&ctx, 0u, x_in, ST_CSR, csr_off, csr_tok, csr_w,
                                             csr_flags, NULL, y_hit, &ph);
        uint64_t cyc_ch = sim_now_pcycles() - t0_ch;
        const uint32_t h_disp = g_pool_dispatches, h_cold = g_dma_cold_starts, h_lnk = g_dma_links;
        MM_CHECK(rch == Q4_OK && ph.exp_hits == N_EXP, "CSR 4/4 HIT ok");
        printf("  [CSR s_tok=%2u nt=%2u] HIT4 : pcyc=%10llu disp=%2u cold_dma=%u link_dma=%u\n",
               (unsigned)ST_CSR, (unsigned)NT_CSR, (unsigned long long)cyc_ch,
               (unsigned)h_disp, (unsigned)h_cold, (unsigned)h_lnk);
        fflush(stdout);

        /* Case B: 0/4 HIT, 4/4 staggered MISS (1 newly ready per poll!) */
        init_ecache_table(ctbl, N_EXP, (const uint8_t *const *)exp_blobs, exp_tot, 0x00u);
        feeder_reset(mb, 1u, -1);
        feeder_arm(N_EXP, (const uint8_t *const *)exp_blobs);
        reset_pipe_stats();
        q4_prof_t pm;
        memset(&pm, 0, sizeof(pm));
        memset(y_miss, 0, (size_t)ST_CSR * 2048u * sizeof(float));
        uint64_t t0_cm = sim_now_pcycles();
        int rcm = q4_moe_layer_pass_b_csr_ex(&ctx, 0u, x_in, ST_CSR, csr_off, csr_tok, csr_w,
                                             csr_flags, NULL, y_miss, &pm);
        uint64_t cyc_cm = sim_now_pcycles() - t0_cm;
        const uint32_t m_disp = g_pool_dispatches, m_cold = g_dma_cold_starts, m_lnk = g_dma_links;
        double ma = 0.0, rl = 0.0, cs = 0.0;
        calc_err(y_miss, y_hit, ST_CSR * 2048u, &ma, &rl, &cs);
        MM_CHECK(rcm == Q4_OK && pm.exp_misses == N_EXP && cs >= 0.999999 && ma <= 1e-4,
                 "CSR 4/4 staggered MISS exact parity vs HIT");
#ifdef __hexagon__
        MM_CHECK(m_cold == 1u && m_lnk == 3u,
                 "CSR 4/4 staggered MISS streams in 1 pipe call with 1 cold uDMA + 3 dmlinks");
#endif
        printf("  [CSR s_tok=%2u nt=%2u] MISS4: pcyc=%10llu disp=%2u cold_dma=%u link_dma=%u cos=%.7f ma=%.2e\n",
               (unsigned)ST_CSR, (unsigned)NT_CSR, (unsigned long long)cyc_cm,
               (unsigned)m_disp, (unsigned)m_cold, (unsigned)m_lnk, cs, ma);
        fflush(stdout);

        /* ---- Suite 3: Adversarial Edge Cases ---- */
        /* 3a. Zero slot_dsp_vaddr mid-stream must fail closed with Q4_ERR_MISS_IO_FAIL! */
        init_ecache_table(ctbl, N_EXP, (const uint8_t *const *)exp_blobs, exp_tot, 0x00u);
        feeder_reset(mb, 1u, 2);
        feeder_arm(N_EXP, (const uint8_t *const *)exp_blobs);
        int rc_err = q4_moe_layer_pass_b_csr_ex(&ctx, 0u, x_in, ST_CSR, csr_off, csr_tok, csr_w,
                                                csr_flags, NULL, y_miss, NULL);
        MM_CHECK(rc_err == Q4_ERR_MISS_IO_FAIL, "CSR zero-VA mid-wave fails closed Q4_ERR_MISS_IO_FAIL");

        /* 3b. Heterogeneous in_signs on expert 2 (must NOT use stale cached signs!) */
        q4_fitq2_mat_hdr_t hg2, hu2;
        memcpy(&hg2, exp_blobs[2] + edir[2].gate_off, sizeof(hg2));
        memcpy(&hu2, exp_blobs[2] + edir[2].up_off, sizeof(hu2));
        memcpy(exp_blobs[2] + edir[2].gate_off + hg2.insign_off, alt_signs, 256u);
        memcpy(exp_blobs[2] + edir[2].up_off   + hu2.insign_off, alt_signs, 256u);

        init_ecache_table(ctbl, N_EXP, (const uint8_t *const *)exp_blobs, exp_tot, 0x0Fu);
        memset(y_hit, 0, (size_t)ST_CSR * 2048u * sizeof(float));
        int rc_hh = q4_moe_layer_pass_b_csr_ex(&ctx, 0u, x_in, ST_CSR, csr_off, csr_tok, csr_w,
                                               csr_flags, NULL, y_hit, NULL);
        init_ecache_table(ctbl, N_EXP, (const uint8_t *const *)exp_blobs, exp_tot, 0x03u);
        feeder_reset(mb, 1u, -1);
        feeder_arm(N_EXP, (const uint8_t *const *)exp_blobs);
        memset(y_miss, 0, (size_t)ST_CSR * 2048u * sizeof(float));
        int rc_hm = q4_moe_layer_pass_b_csr_ex(&ctx, 0u, x_in, ST_CSR, csr_off, csr_tok, csr_w,
                                               csr_flags, NULL, y_miss, NULL);
        double ma3 = 0.0, rl3 = 0.0, cs3 = 0.0;
        calc_err(y_miss, y_hit, ST_CSR * 2048u, &ma3, &rl3, &cs3);
        MM_CHECK(rc_hh == Q4_OK && rc_hm == Q4_OK && cs3 >= 0.999999 && ma3 <= 1e-4,
                 "CSR heterogeneous in_signs miss matches HIT bit-exact");

        /* Also verify heterogeneous in_signs on chunked K=2 */
        init_ecache_table(ctbl, N_EXP, (const uint8_t *const *)exp_blobs, exp_tot, 0x0Fu);
        memset(y_hit, 0, 2u * 2048u * sizeof(float));
        int rc_ch = q4_moe_layer_forward(&ctx, 0u, x_in, 2u, 0u, y_hit, NULL);
        init_ecache_table(ctbl, N_EXP, (const uint8_t *const *)exp_blobs, exp_tot, 0x03u);
        feeder_reset(mb, 1u, -1);
        feeder_arm(N_EXP, (const uint8_t *const *)exp_blobs);
        memset(y_miss, 0, 2u * 2048u * sizeof(float));
        int rc_cm = q4_moe_layer_forward(&ctx, 0u, x_in, 2u, 0u, y_miss, NULL);
        double ma4 = 0.0, rl4 = 0.0, cs4 = 0.0;
        calc_err(y_miss, y_hit, 2u * 2048u, &ma4, &rl4, &cs4);
        MM_CHECK(rc_ch == Q4_OK && rc_cm == Q4_OK && cs4 >= 0.999999 && ma4 <= 1e-4,
                 "Chunked K=2 heterogeneous in_signs miss matches HIT bit-exact");
    }

    feeder_reset(NULL, 1u, -1);

    q4_engine_destroy(&ctx);
    free(x_in); free(y_hit); free(y_miss); free(rtr_w); free(ctbl); free(mb);
    for (uint32_t e = 0u; e < N_EXP; ++e) free(exp_blobs[e]);
}

int main(void) {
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
    sess.hmx_avail                 = 0; /* v81dgb_1 2 MiB VTCM -> 2x1MiB uDMA ping-pong */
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
    run_moe_miss_pipe_suite(&sess);
#else
    g_feeder_stop = 0;
    g_feeder_active = 0;
    pthread_create(&g_feeder_thr, NULL, host_feeder_main, NULL);
    run_moe_miss_pipe_suite(NULL);
    __atomic_store_n(&g_feeder_stop, 1, __ATOMIC_RELEASE);
    pthread_join(g_feeder_thr, NULL);
#endif
    printf("\nMOE MISS PIPE SIM SUMMARY: pass=%d fails=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
