/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_dit_flux2.c — Real 25-Block FLUX.2-klein-4B DiT Forward Pass
 *
 * Implements exact upstream Apache-2.0 black-forest-labs/FLUX.2-klein-4B
 * (Flux2Transformer2DModel) over Q8_G64+FWHT64 & pinned BF16 .q4img packs (#1169):
 *   - Timestep embedding: t_in = sigma * 1000.0 (NO 1-sigma!), sinusoidal
 *     [cos || sin] (flip_sin_to_cos=True), linear_2(SiLU(linear_1(t_proj))), 0 biases.
 *   - Global shared modulations: Flux2Modulation applies SiLU(temb) BEFORE linear:
 *       mod_img [18432], mod_txt [18432], mod_sgl [9216], final_adaln [6144].
 *   - 4D interleaved mRoPE: axes=[32,32,32,32], theta=2000.0, is_neox=0,
 *     joint sequence order [txt || img (|| ref_0 || ref_1 ...)] with
 *     txt=(0,0,0,l), img=(0,h,w,0), ref_i=(10+10*i,h,w,0).
 *   - 5 double-stream blocks (q4_img_fastrpc_double_block + chunked HMX/CPU fallback).
 *   - 20 single-stream blocks (q4_img_fastrpc_single_block + chunked HMX/CPU fallback).
 *   - Slice target image tokens [n_txt .. n_txt + n_img - 1] -> AdaLayerNormContinuous
 *     with scale = emb[0:3072], shift = emb[3072:6144] (scale FIRST!) -> proj_out.
 *   - Dedicated 2-slab dma40 async O_DIRECT ping-pong + lmkd-safe anonymous mmap
 *     RAM cache (>= 2.00 GiB MemAvailable floor; <= 600 MiB peak on 12 GB phones).
 *   - FBCache strictly OFF (4-step distilled schedule).
 */

#define _GNU_SOURCE
#include "q4_img_runtime.h"
#include "q4_hmx_crouton_v2.h"
#include "q4_img_flux2k_v8.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#define FLUX2_DIT_DIM           3072u
#define FLUX2_DIT_MLP_DIM       9216u
#define FLUX2_DIT_HEADS         24u
#define FLUX2_DIT_HEAD_DIM      128u
#define FLUX2_DIT_IN_CH         128u
#define FLUX2_DIT_TXT_DIM       7680u
#define FLUX2_DIT_T_DIM         256u
#define FLUX2_DIT_N_DOUBLE      5u
#define FLUX2_DIT_N_SINGLE      20u
#define FLUX2_DIT_CACHE_SLOTS   (FLUX2_DIT_N_DOUBLE + FLUX2_DIT_N_SINGLE) /* 25 */
#define FLUX2_DIT_MOD_FLOATS    (17u * FLUX2_DIT_DIM) /* 6H+6H+3H+2H = 52,224 */
#define FLUX2_DIT_MAX_PRE_STEPS 64u
#define FLUX2_DIT_NORM_EPS      1e-6f
#define FLUX2_DIT_ROPE_THETA    2000.0
#define FLUX2_DIT_OS_RESERVE    (2000ULL * 1024ULL * 1024ULL) /* 2.00 GiB lmkd floor */
#define FLUX2_DIT_SVD_MAX_RANK  256u
#define FLUX2_DIT_SVD_TFLAGS    (Q4_IMG_TFLAG_HAS_SVD_LOWRANK | Q4_IMG_TFLAG_SVD_FACTOR_A | Q4_IMG_TFLAG_SVD_FACTOR_B)
#define FLUX2_DIT_MAX_ARENAS    4u
#define FLUX2_DIT_ARENA_MAX_B   (512ULL * 1024ULL * 1024ULL)  /* Verified SM8850 Q4_MAX_SINGLE_SLAB_B */
#define FLUX2_DIT_ARENA_NC_MAX_B (256ULL * 1024ULL * 1024ULL) /* Smaller arena cap when non-coherent */

typedef struct flux2_lin_ref {
    uint32_t idx;       /* Main quantized weight descriptor index */
    uint32_t svd_a_idx; /* Companion A [N, r] descriptor index (valid iff has_svd) */
    uint32_t svd_b_idx; /* Companion B [r, K] descriptor index (valid iff has_svd) */
    uint32_t svd_rank;  /* Low-rank r (0 when !has_svd) */
    uint16_t svd_qtype; /* Q4_QT_F16 or Q4_QT_BF16 (0 when !has_svd) */
    bool     has_svd;
} flux2_lin_ref_t;

typedef struct flux2_dbl_idx {
    int32_t         cache_id; /* 0..4 */
    flux2_lin_ref_t img_qkv, img_proj, img_mlp_up, img_mlp_down;
    flux2_lin_ref_t txt_qkv, txt_proj, txt_mlp_up, txt_mlp_down;
    uint32_t        img_q_norm, img_k_norm, txt_q_norm, txt_k_norm;
    bool            has_any_svd;
    uint64_t        span_off;
    size_t          span_bytes;
} flux2_dbl_idx_t;

typedef struct flux2_sgl_idx {
    int32_t         cache_id; /* 5..24 */
    flux2_lin_ref_t linear1, linear2;
    uint32_t        q_norm, k_norm;
    bool            has_any_svd;
    uint64_t        span_off;
    size_t          span_bytes;
} flux2_sgl_idx_t;

typedef struct flux2_slab {
    void    *host;
    int32_t  fd;
    uint64_t dsp_va;
    size_t   cap;
    bool     is_va40;
    bool     mapped;
    bool     is_arena_view; /* non-owning sub-slice inside a persistent pre-mapped dma40 arena */
} flux2_slab_t;

typedef struct f2_dma_arena {
    void    *host;
    int32_t  fd;
    uint64_t dsp_va;
    size_t   cap;
    size_t   used;
    bool     is_va40;
    bool     mapped;
} f2_dma_arena_t;

struct q4_img_flux2_arena_pool {
    char           dit_path[512];
    uint64_t       dit_file_size;
    uint8_t        dit_sha8[8];
    uint32_t       n_arenas;
    f2_dma_arena_t arenas[FLUX2_DIT_MAX_ARENAS];
    int8_t         blk_arena[FLUX2_DIT_CACHE_SLOTS];
    size_t         blk_off[FLUX2_DIT_CACHE_SLOTS];
    size_t         blk_size[FLUX2_DIT_CACHE_SLOTS];
    bool           blk_loaded[FLUX2_DIT_CACHE_SLOTS];
    uint64_t       total_bytes;
    bool           planned;
};

typedef struct flux2_ram_slot {
    void  *ptr;
    size_t cap;
    bool   loaded;
} flux2_ram_slot_t;

typedef struct flux2_io {
    pthread_mutex_t      mu;
    pthread_cond_t       job_cv;
    pthread_cond_t       done_cv;
    pthread_t            th;
    bool                 initialized;
    bool                 running;
    bool                 stop;
    bool                 busy;
    bool                 has_job;
    const q4_img_file_t *job_file;
    q4_img_fastrpc_t    *job_rpc;
    const void          *job_ram_src;
    void                *job_ram_fill;
    uint64_t             job_off;
    size_t               job_bytes;
    void                *job_dst;
    int32_t              job_dst_fd;
    bool                 job_alloc_dmabuf;
    /* Result of background alloc_host_dmabuf + O_DIRECT read (mapped on main thread!) */
    q4_img_fastrpc_t    *out_alloc_rpc;
    void                *out_alloc_ptr;
    int32_t              out_alloc_fd;
    size_t               out_alloc_cap;
    bool                 out_alloc_failed;
    int                  last_rc;
    uint64_t             bytes_read;
} flux2_io_t;

typedef struct flux2_ref_item {
    float   *tokens; /* [h*w, 3072] projected via img_in */
    uint32_t h;
    uint32_t w;
} flux2_ref_item_t;

typedef struct f2_svd_scratch {
    float *z_buf;
    size_t z_cap;
    float *b_pack;
    size_t b_cap;
    float *a_pack;
    size_t a_cap;
} f2_svd_scratch_t;

typedef struct f2_cpu_arena {
    void  *buf;
    size_t cap;
} f2_cpu_arena_t;

typedef int (*f2_ovl_fn_t)(void *arg);

typedef struct flux2_cpu_ovl {
    pthread_mutex_t mu;
    pthread_cond_t  job_cv;
    pthread_cond_t  done_cv;
    pthread_t       th;
    bool            initialized;
    bool            running;
    bool            stop;
    bool            busy;
    bool            has_job;
    f2_ovl_fn_t     job_fn;
    void           *job_arg;
    int             last_rc;
} flux2_cpu_ovl_t;

struct q4_img_flux2_dit {
    const q4_img_file_t *file;
    q4_img_fastrpc_t    *rpc;

    /* Global tensor indices (block_id == -1) */
    uint32_t idx_img_in;
    uint32_t idx_txt_in;
    uint32_t idx_time0;
    uint32_t idx_time1;
    uint32_t idx_mod_img;
    uint32_t idx_mod_txt;
    uint32_t idx_mod_sgl;
    uint32_t idx_final_adaln;
    uint32_t idx_final_lin;

    /* Minimal pinned globals: img_in (1.5 MiB) + final_lin (1.5 MiB) eager;
     * time0/time1 BF16 (19.5 MiB) lazy-loaded only when pre_mods misses! */
    float    *img_in_w;    /* [3072, 128]  1.5 MiB */
    float    *final_lin_w; /* [128, 3072]  1.5 MiB */
    uint16_t *time0_bf16;  /* [3072, 256]  1.5 MiB (lazy) */
    uint16_t *time1_bf16;  /* [3072, 3072] 18.0 MiB (lazy) */

    /* Precomputed per-step modulation table (~816 KiB for 4 steps; 0 MiB steady mod weights!) */
    float    pre_sigmas[FLUX2_DIT_MAX_PRE_STEPS];
    uint32_t pre_n_steps;
    float   *pre_mods; /* [pre_n_steps, FLUX2_DIT_MOD_FLOATS] */

    /* Cached 4D mRoPE tables (recomputed/uploaded ONCE across all denoising steps!) */
    float   *rope_cos;
    float   *rope_sin;
    uint32_t rope_n_txt;
    uint32_t rope_h_lat;
    uint32_t rope_w_lat;
    uint32_t rope_n_refs;
    uint32_t rope_n_tot;
    bool     rope_t1_synced;

    flux2_dbl_idx_t dbl[FLUX2_DIT_N_DOUBLE];
    flux2_sgl_idx_t sgl[FLUX2_DIT_N_SINGLE];
    size_t          max_span_bytes;
    bool            has_any_svd_blocks;

    /* Reusable SVD/CPU-fallback scratch + lazy CPU-overlap worker (0 per-block malloc!) */
    f2_svd_scratch_t svd_scr;
    f2_cpu_arena_t   cpu_arena;
    flux2_cpu_ovl_t  ovl;

    /* Cached projected text tokens [n_txt, 3072] */
    float   *txt_proj;
    uint32_t n_txt;

    /* Optional multi-reference photo-edit tokens (mRoPE axis0 = 10 + 10*i) */
    flux2_ref_item_t *refs;
    uint32_t          n_refs;

    /* Direct dma40 per-block cache + persistent pre-mapped 2-4 dma40 arena pool +
     * lazy 2-slab dma40 ping-pong + anonymous mmap fallback for 12 GB / CPU-ref! */
    flux2_io_t                 io;
    q4_img_flux2_arena_pool_t *arena_pool;       /* optional engine-owned persistent pool */
    q4_img_flux2_arena_pool_t *local_arena_pool; /* fallback per-dit pool if none attached */
    flux2_slab_t               dma_cache[FLUX2_DIT_CACHE_SLOTS];
    bool                       dma_cache_loaded[FLUX2_DIT_CACHE_SLOTS];
    bool                       dma_cache_exhausted;
    flux2_slab_t               ping[2];
    flux2_ram_slot_t           ram_cache[FLUX2_DIT_CACHE_SLOTS];
    int32_t                    cache_budget_mb; /* 0: auto lmkd-safe, <0: off, >0: explicit MiB cap */
    uint64_t                   cache_bytes_used;
    uint32_t                   cached_blocks;
    bool                       cache_exhausted;

    /* Split 32-bit T1 activation IO buffer (~20 MiB: x, mods, cos/sin) vs DSP-only scratch
     * buffer (~228 MiB: scratch_va) -> 12.3x less cache-sync on non-coherent paths, +0 B RAM! */
    void    *dsp_t1_io_buf;
    int32_t  dsp_t1_io_fd;
    uint64_t dsp_t1_io_va;
    size_t   dsp_t1_io_cap;
    bool     dsp_t1_io_va40;

    void    *dsp_t1_scr_buf;
    int32_t  dsp_t1_scr_fd;
    uint64_t dsp_t1_scr_va;
    size_t   dsp_t1_scr_cap;
    bool     dsp_t1_scr_va40;

    bool     dsp_t1_failed;
    bool     dsp_t1_dirty_poison;

    /* Dedicated small DMA-BUF (32 KiB) for per-block CPU-written QK-norm vectors
     * so per-block DMA_BUF_SYNC_WRITE never clobbers DSP-resident X in dsp_t1_buf. */
    void    *dsp_norm_buf;
    int32_t  dsp_norm_fd;
    uint64_t dsp_norm_va;
    size_t   dsp_norm_cap;
    bool     dsp_norm_va40;

    /* Telemetry & init RAM snapshot for <10 GB auto Path-A-strict budgeting (#2020) */
    uint64_t init_mem_total_bytes;
    uint64_t init_mem_avail_bytes;
    double   io_ms;
    double   dsp_ms;
    double   glue_ms;
    uint64_t peak_staging_bytes;
    bool     dma40_active;
};

/* =========================================================================
 * 1. Public Math Helper: AdaLayerNormContinuous (scale FIRST, shift SECOND!)
 * ========================================================================= */

typedef struct f2_adaln_ss_job {
    float       *y;
    const float *scale;
    const float *shift;
    uint32_t     n_tok;
    uint32_t     dim;
} f2_adaln_ss_job_t;

static void f2_adaln_ss_worker(void *arg, uint32_t tid, uint32_t nt) {
    const f2_adaln_ss_job_t *j = (const f2_adaln_ss_job_t *)arg;
    const uint32_t t0 = (uint32_t)(((uint64_t)j->n_tok * tid) / nt);
    const uint32_t t1 = (uint32_t)(((uint64_t)j->n_tok * (tid + 1u)) / nt);
    const uint32_t dim = j->dim;
    const float *scale = j->scale;
    const float *shift = j->shift;
#if defined(__aarch64__)
    const float32x4_t v_one = vdupq_n_f32(1.0f);
#endif
    for (uint32_t t = t0; t < t1; t++) {
        float *yr = j->y + (size_t)t * dim;
        uint32_t d = 0u;
#if defined(__aarch64__)
        for (; d + 4u <= dim; d += 4u) {
            float32x4_t vy = vld1q_f32(yr + d);
            float32x4_t vs = vaddq_f32(v_one, vld1q_f32(scale + d));
            float32x4_t vb = vld1q_f32(shift + d);
            vst1q_f32(yr + d, vfmaq_f32(vb, vy, vs));
        }
#endif
        for (; d < dim; d++) {
            yr[d] = yr[d] * (1.0f + scale[d]) + shift[d];
        }
    }
}

void q4_img_flux2_adaln_continuous_f32(const float *x,
                                       const float *emb_2d,
                                       float *y,
                                       uint32_t n_tok,
                                       uint32_t dim,
                                       float eps) {
    if (!x || !emb_2d || !y || n_tok == 0u || dim == 0u) return;
    if (eps <= 0.0f) eps = FLUX2_DIT_NORM_EPS;
    /* #1169 §1.3: AdaLayerNormContinuous splits [scale, shift] = emb.chunk(2, dim=-1)! */
    const float *scale = emb_2d;
    const float *shift = emb_2d + dim;
    q4_img_layernorm_noaffine_rows(x, y, n_tok, dim, eps);
    f2_adaln_ss_job_t job = { y, scale, shift, n_tok, dim };
    q4_img_parallel_run((n_tok >= 32u) ? 8u : 1u, f2_adaln_ss_worker, &job);
}

/* =========================================================================
 * 2. Slab, Direct DMA-BUF Cache, mmap Fallback & Async O_DIRECT Helpers
 * ========================================================================= */

static size_t f2_align_up(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

static void f2_slab_init(flux2_slab_t *s) {
    memset(s, 0, sizeof(*s));
    s->fd = -1;
}

static void f2_slab_free(q4_img_flux2_dit_t *d, flux2_slab_t *s) {
    if (!s || !s->host) return;
    if (!s->is_arena_view) {
        if (d->rpc) {
            if (s->mapped) {
                q4_img_fastrpc_free_buf(d->rpc, s->host, s->fd, s->cap, s->is_va40);
            } else {
                q4_img_fastrpc_free_host_dmabuf(d->rpc, s->host, s->fd);
            }
        } else {
            free(s->host);
        }
    }
    f2_slab_init(s);
}

static void f2_arena_pool_reset_meta(q4_img_flux2_arena_pool_t *p) {
    if (!p) return;
    p->dit_path[0]   = '\0';
    p->dit_file_size = 0ULL;
    memset(p->dit_sha8, 0, sizeof(p->dit_sha8));
    p->n_arenas    = 0u;
    p->total_bytes = 0ULL;
    p->planned     = false;
    for (uint32_t i = 0u; i < FLUX2_DIT_MAX_ARENAS; i++) {
        memset(&p->arenas[i], 0, sizeof(p->arenas[i]));
        p->arenas[i].fd = -1;
    }
    for (uint32_t i = 0u; i < FLUX2_DIT_CACHE_SLOTS; i++) {
        p->blk_arena[i]  = -1;
        p->blk_off[i]    = 0u;
        p->blk_size[i]   = 0u;
        p->blk_loaded[i] = false;
    }
}

q4_img_flux2_arena_pool_t *q4_img_flux2_arena_pool_create(void) {
    q4_img_flux2_arena_pool_t *p = (q4_img_flux2_arena_pool_t *)calloc(1u, sizeof(*p));
    if (!p) return NULL;
    f2_arena_pool_reset_meta(p);
    return p;
}

void q4_img_flux2_arena_pool_trim(q4_img_flux2_arena_pool_t *pool, q4_img_fastrpc_t *rpc) {
    if (!pool) return;
    for (uint32_t i = 0u; i < pool->n_arenas && i < FLUX2_DIT_MAX_ARENAS; i++) {
        f2_dma_arena_t *a = &pool->arenas[i];
        if (a->host) {
            if (rpc) {
                if (a->mapped) {
                    q4_img_fastrpc_free_buf(rpc, a->host, a->fd, a->cap, a->is_va40);
                } else {
                    q4_img_fastrpc_free_host_dmabuf(rpc, a->host, a->fd);
                }
            } else {
                free(a->host);
            }
        }
    }
    f2_arena_pool_reset_meta(pool);
}

void q4_img_flux2_arena_pool_destroy(q4_img_flux2_arena_pool_t *pool, q4_img_fastrpc_t *rpc) {
    if (!pool) return;
    q4_img_flux2_arena_pool_trim(pool, rpc);
    free(pool);
}

void q4_img_flux2_arena_pool_get_stats(const q4_img_flux2_arena_pool_t *pool,
                                       uint32_t *out_n_arenas,
                                       uint32_t *out_n_loaded_blocks,
                                       uint64_t *out_total_bytes) {
    if (out_n_arenas)        *out_n_arenas        = pool ? pool->n_arenas : 0u;
    if (out_total_bytes)     *out_total_bytes     = pool ? pool->total_bytes : 0ULL;
    if (out_n_loaded_blocks) {
        uint32_t cnt = 0u;
        if (pool) {
            for (uint32_t i = 0u; i < FLUX2_DIT_CACHE_SLOTS; i++) {
                if (pool->blk_arena[i] >= 0 && pool->blk_loaded[i]) cnt++;
            }
        }
        *out_n_loaded_blocks = cnt;
    }
}

static bool f2_arena_pool_matches_file(const q4_img_flux2_arena_pool_t *p, const q4_img_file_t *f) {
    return (p && f && p->planned &&
            p->dit_file_size == f->file_size &&
            strncmp(p->dit_path, f->path, sizeof(p->dit_path)) == 0 &&
            memcmp(p->dit_sha8, f->hdr.payload_sha256, 8u) == 0);
}

static void f2_bind_arena_views(q4_img_flux2_dit_t *d, q4_img_flux2_arena_pool_t *p) {
    if (!d || !p || !p->planned) return;
    for (uint32_t cid = 0u; cid < FLUX2_DIT_CACHE_SLOTS; cid++) {
        const int8_t ai = p->blk_arena[cid];
        if (ai < 0 || (uint32_t)ai >= p->n_arenas) continue;
        const f2_dma_arena_t *a = &p->arenas[ai];
        if (!a->host || !a->mapped || a->dsp_va == 0ULL) continue;
        if (d->dma_cache[cid].host && !d->dma_cache[cid].is_arena_view) {
            f2_slab_free(d, &d->dma_cache[cid]);
        }
        flux2_slab_t *ds = &d->dma_cache[cid];
        ds->host          = (uint8_t *)a->host + p->blk_off[cid];
        ds->fd            = a->fd;
        ds->dsp_va        = a->dsp_va + (uint64_t)p->blk_off[cid];
        ds->cap           = p->blk_size[cid];
        ds->is_va40       = a->is_va40;
        ds->mapped        = true;
        ds->is_arena_view = true;
        if (a->is_va40) d->dma40_active = true;
        if (p->blk_loaded[cid]) {
            if (!d->dma_cache_loaded[cid]) d->cached_blocks++;
            d->dma_cache_loaded[cid] = true;
        }
    }
    if (p->total_bytes > d->cache_bytes_used) {
        d->cache_bytes_used = p->total_bytes;
    }
}

static void f2_unbind_arena_views(q4_img_flux2_dit_t *d) {
    if (!d) return;
    for (uint32_t cid = 0u; cid < FLUX2_DIT_CACHE_SLOTS; cid++) {
        if (d->dma_cache[cid].is_arena_view) {
            if (d->dma_cache_loaded[cid] && d->cached_blocks > 0u) d->cached_blocks--;
            d->dma_cache_loaded[cid] = false;
            f2_slab_init(&d->dma_cache[cid]);
        }
    }
}

static void f2_update_peak_staging(q4_img_flux2_dit_t *d);

/* Pre-map 2-4 large dma40 arenas (<=512 MiB each) ONCE before Step 0 instead of 25 separate
 * main-thread fastrpc_mmap + map_fd_va stalls! Reused across generations when attached to engine. */
static void f2_ensure_premapped_arenas(q4_img_flux2_dit_t *d, bool can_dma_cache) {
    if (!d) return;
    q4_img_flux2_arena_pool_t *existing_p = d->arena_pool ? d->arena_pool : d->local_arena_pool;
    const bool strict_path_a = q4_img_should_auto_path_a_strict(d->init_mem_total_bytes,
                                                                d->init_mem_avail_bytes,
                                                                d->cache_budget_mb);
    /* Restrict multi-block shared arena packing strictly to IO-coherent nosync devices:
     * on non-coherent devices, async prefetch of block idx+1 issues DMA_BUF_IOCTL_SYNC on
     * the shared arena FD concurrently while CDSP reads block idx from the same FD. */
    const bool iocoh_nosync = q4_img_fastrpc_is_iocoherent_nosync(d->rpc);
    if (!can_dma_cache || d->cache_budget_mb < 0 || strict_path_a || !iocoh_nosync) {
        if (existing_p && existing_p->n_arenas > 0u) {
            f2_unbind_arena_views(d);
            q4_img_flux2_arena_pool_trim(existing_p, d->rpc);
        }
        return;
    }
    if (d->dma_cache_exhausted) return;

    q4_img_flux2_arena_pool_t *p = d->arena_pool;
    if (!p) {
        if (!d->local_arena_pool) d->local_arena_pool = q4_img_flux2_arena_pool_create();
        p = d->local_arena_pool;
    }
    if (!p) return;

    const uint64_t explicit_cap = (d->cache_budget_mb > 0)
                                ? ((uint64_t)d->cache_budget_mb * 1024ULL * 1024ULL)
                                : UINT64_MAX;
    if (f2_arena_pool_matches_file(p, d->file) && p->total_bytes <= explicit_cap) {
        f2_bind_arena_views(d, p);
        f2_update_peak_staging(d);
        return;
    }

    f2_unbind_arena_views(d);
    q4_img_flux2_arena_pool_trim(p, d->rpc);

    const uint64_t single_cap = FLUX2_DIT_ARENA_MAX_B;
    uint64_t budget_cap = explicit_cap;
    const uint64_t avail = q4_img_mem_available_bytes();
    const uint64_t t1_res = (d->dsp_t1_io_buf && d->dsp_t1_scr_buf) ? 0ULL : (280ULL * 1024ULL * 1024ULL);
    if (avail > 0ULL) {
        if (avail <= FLUX2_DIT_OS_RESERVE + t1_res) return;
        const uint64_t os_headroom = avail - FLUX2_DIT_OS_RESERVE - t1_res;
        if (os_headroom < budget_cap) budget_cap = os_headroom;
    }

    /* Greedy bin-packing of blocks 0..24 into up to 4 arenas (<=512 MiB each). */
    size_t   arena_sz[FLUX2_DIT_MAX_ARENAS] = { 0u, 0u, 0u, 0u };
    int8_t   plan_ar[FLUX2_DIT_CACHE_SLOTS];
    size_t   plan_off[FLUX2_DIT_CACHE_SLOTS];
    size_t   plan_sz[FLUX2_DIT_CACHE_SLOTS];
    memset(plan_ar, -1, sizeof(plan_ar));
    memset(plan_off, 0, sizeof(plan_off));
    memset(plan_sz, 0, sizeof(plan_sz));
    uint32_t n_ar = 0u;
    uint64_t tot_plan = 0ULL;

    for (uint32_t cid = 0u; cid < FLUX2_DIT_CACHE_SLOTS; cid++) {
        plan_ar[cid]  = -1;
        plan_off[cid] = 0u;
        const size_t raw_b = (cid < FLUX2_DIT_N_DOUBLE)
                           ? d->dbl[cid].span_bytes
                           : d->sgl[cid - FLUX2_DIT_N_DOUBLE].span_bytes;
        const size_t al_b  = f2_align_up(raw_b, 4096u);
        plan_sz[cid] = al_b;
        if (al_b == 0u || (uint64_t)al_b > single_cap) continue;
        if (tot_plan + (uint64_t)al_b > budget_cap) break;

        if (n_ar == 0u || (uint64_t)arena_sz[n_ar - 1u] + (uint64_t)al_b > single_cap) {
            if (n_ar >= FLUX2_DIT_MAX_ARENAS) break;
            n_ar++;
        }
        const uint32_t ai = n_ar - 1u;
        plan_ar[cid]  = (int8_t)ai;
        plan_off[cid] = arena_sz[ai];
        arena_sz[ai] += al_b;
        tot_plan     += (uint64_t)al_b;
    }

    if (n_ar == 0u) return;

    uint32_t mapped_arenas = 0u;
    uint64_t mapped_bytes  = 0ULL;
    for (uint32_t ai = 0u; ai < n_ar; ai++) {
        f2_dma_arena_t *a = &p->arenas[ai];
        void    *hp   = NULL;
        int32_t  fd   = -1;
        uint64_t dva  = 0ULL;
        bool     va40 = false;
        if (q4_img_fastrpc_alloc_buf(d->rpc, arena_sz[ai], true, &hp, &fd, &dva, &va40) == Q4_IMG_OK &&
            hp && fd >= 0 && dva != 0ULL && va40) {
            a->host    = hp;
            a->fd      = fd;
            a->dsp_va  = dva;
            a->cap     = arena_sz[ai];
            a->used    = arena_sz[ai];
            a->is_va40 = true;
            a->mapped  = true;
            mapped_arenas++;
            mapped_bytes += (uint64_t)arena_sz[ai];
        } else {
            if (hp) q4_img_fastrpc_free_buf(d->rpc, hp, fd, arena_sz[ai], va40);
            break; /* Stop cleanly at ION/VA40 ceiling; remaining blocks use ping slabs */
        }
    }

    if (mapped_arenas == 0u) return;

    p->n_arenas      = mapped_arenas;
    p->total_bytes   = mapped_bytes;
    p->dit_file_size = d->file->file_size;
    snprintf(p->dit_path, sizeof(p->dit_path), "%s", d->file->path);
    memcpy(p->dit_sha8, d->file->hdr.payload_sha256, 8u);
    for (uint32_t cid = 0u; cid < FLUX2_DIT_CACHE_SLOTS; cid++) {
        if (plan_ar[cid] >= 0 && (uint32_t)plan_ar[cid] < mapped_arenas) {
            p->blk_arena[cid]  = plan_ar[cid];
            p->blk_off[cid]    = plan_off[cid];
            p->blk_size[cid]   = plan_sz[cid];
            p->blk_loaded[cid] = false;
        }
    }
    p->planned = true;

    f2_bind_arena_views(d, p);
    f2_update_peak_staging(d);
    fprintf(stderr,
            "[q4-img] FLUX.2 pre-mapped %u persistent dma40 arenas (%.1f MiB, 0 per-block fastrpc_mmap)\n",
            mapped_arenas, (double)mapped_bytes / (1024.0 * 1024.0));
}

static int f2_slab_ensure(q4_img_flux2_dit_t *d, flux2_slab_t *s, size_t need_bytes) {
    const size_t al = f2_align_up(need_bytes, 4096u);
    if (s->host && s->cap >= al) return Q4_IMG_OK;
    if (s->host) f2_slab_free(d, s);
    if (d->rpc) {
        int rc = q4_img_fastrpc_alloc_buf(d->rpc, al, true, &s->host, &s->fd, &s->dsp_va, &s->is_va40);
        if (rc != Q4_IMG_OK || !s->host) return (rc != Q4_IMG_OK) ? rc : Q4_IMG_ERR_OOM;
        s->cap    = al;
        s->mapped = true;
        if (s->is_va40) d->dma40_active = true;
    } else {
        if (posix_memalign(&s->host, 4096u, al) != 0 || !s->host) return Q4_IMG_ERR_OOM;
        s->cap    = al;
        s->mapped = false;
    }
    return Q4_IMG_OK;
}

static void f2_update_peak_staging(q4_img_flux2_dit_t *d) {
    const uint64_t live = d->cache_bytes_used + (uint64_t)d->ping[0].cap + (uint64_t)d->ping[1].cap;
    if (live > d->peak_staging_bytes) d->peak_staging_bytes = live;
}

static void f2_ram_free(flux2_ram_slot_t *rs) {
    if (!rs || !rs->ptr) return;
    (void)munmap(rs->ptr, rs->cap);
    rs->ptr    = NULL;
    rs->cap    = 0u;
    rs->loaded = false;
}

static bool f2_ram_alloc(flux2_ram_slot_t *rs, size_t need_bytes) {
    const size_t al = f2_align_up(need_bytes, 4096u);
    if (rs->ptr && rs->cap >= al) return true;
    f2_ram_free(rs);
    void *p = mmap(NULL, al, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED || !p) return false;
#if defined(MADV_HUGEPAGE)
    (void)madvise(p, al, MADV_HUGEPAGE);
#endif
    rs->ptr    = p;
    rs->cap    = al;
    rs->loaded = false;
    return true;
}

typedef struct f2_mcpy_job {
    uint8_t       *dst;
    const uint8_t *src;
    size_t         len;
} f2_mcpy_job_t;

static void f2_mcpy_par_worker(void *arg, uint32_t tid, uint32_t nt) {
    const f2_mcpy_job_t *j = (const f2_mcpy_job_t *)arg;
    const size_t chunk = (j->len / nt) & ~(size_t)4095u;
    const size_t off   = (size_t)tid * chunk;
    const size_t len   = (tid + 1u == nt) ? (j->len - off) : chunk;
    if (len > 0u) memcpy(j->dst + off, j->src + off, len);
}

static void f2_parallel_memcpy(void *dst, const void *src, size_t n) {
    if (n < 16u * 1024u * 1024u) {
        memcpy(dst, src, n);
        return;
    }
    f2_mcpy_job_t job = { (uint8_t *)dst, (const uint8_t *)src, n };
    q4_img_parallel_run(4u, f2_mcpy_par_worker, &job);
}

static void f2_io_exec_job(const q4_img_file_t *f,
                           q4_img_fastrpc_t *rpc,
                           const void *rsrc,
                           void *rfill,
                           uint64_t off,
                           size_t bytes,
                           void *dst,
                           int32_t dst_fd,
                           bool alloc_dmabuf,
                           void **out_ptr,
                           int32_t *out_fd,
                           size_t *out_cap,
                           bool *out_alloc_failed,
                           uint64_t *out_ufs_bytes,
                           int *out_rc) {
    *out_ptr          = NULL;
    *out_fd           = -1;
    *out_cap          = 0u;
    *out_alloc_failed = false;
    *out_ufs_bytes    = 0ULL;
    int rc            = Q4_IMG_OK;

    if (alloc_dmabuf) {
        const size_t al = f2_align_up(bytes, 4096u);
        void   *ap  = NULL;
        int32_t afd = -1;
        if (q4_img_fastrpc_alloc_host_dmabuf(rpc, al, &ap, &afd) == Q4_IMG_OK && ap && afd >= 0) {
            rc = q4_img_file_read_direct(f, off, ap, bytes);
            if (rc == Q4_IMG_OK) {
                q4_img_fastrpc_sync_dmabuf_write(afd);
                *out_ptr       = ap;
                *out_fd        = afd;
                *out_cap       = al;
                *out_ufs_bytes = (uint64_t)bytes;
            } else {
                q4_img_fastrpc_free_host_dmabuf(rpc, ap, afd);
            }
        } else {
            /* Graceful OOM/ION-cap signal: main thread falls back to ping slab! */
            *out_alloc_failed = true;
            rc = Q4_IMG_OK;
        }
    } else if (rsrc) {
        f2_parallel_memcpy(dst, rsrc, bytes);
        q4_img_fastrpc_sync_dmabuf_write(dst_fd);
    } else if (rfill) {
        /* Anonymous mmap rfill is NOT VM_PFNMAP -> direct 0-bounce O_DIRECT! */
        rc = q4_img_file_read_direct(f, off, rfill, bytes);
        if (rc == Q4_IMG_OK) {
            *out_ufs_bytes = (uint64_t)bytes;
            f2_parallel_memcpy(dst, rfill, bytes);
            q4_img_fastrpc_sync_dmabuf_write(dst_fd);
        }
    } else {
        rc = q4_img_file_read_direct(f, off, dst, bytes);
        if (rc == Q4_IMG_OK) {
            *out_ufs_bytes = (uint64_t)bytes;
            q4_img_fastrpc_sync_dmabuf_write(dst_fd);
        }
    }
    *out_rc = rc;
}

static void *f2_io_thread(void *arg) {
    flux2_io_t *io = (flux2_io_t *)arg;
    for (;;) {
        pthread_mutex_lock(&io->mu);
        while (!io->stop && !io->has_job) pthread_cond_wait(&io->job_cv, &io->mu);
        if (io->stop) { pthread_mutex_unlock(&io->mu); break; }
        const q4_img_file_t *f            = io->job_file;
        q4_img_fastrpc_t    *rpc          = io->job_rpc;
        const void          *rsrc         = io->job_ram_src;
        void                *rfill        = io->job_ram_fill;
        uint64_t             off          = io->job_off;
        size_t               bytes        = io->job_bytes;
        void                *dst          = io->job_dst;
        int32_t              dst_fd       = io->job_dst_fd;
        bool                 alloc_dmabuf = io->job_alloc_dmabuf;
        io->has_job = false;
        pthread_mutex_unlock(&io->mu);

        void    *ap = NULL;
        int32_t  afd = -1;
        size_t   acap = 0u;
        bool     afail = false;
        uint64_t ufs_b = 0ULL;
        int      rc = Q4_IMG_OK;
        f2_io_exec_job(f, rpc, rsrc, rfill, off, bytes, dst, dst_fd, alloc_dmabuf,
                       &ap, &afd, &acap, &afail, &ufs_b, &rc);

        pthread_mutex_lock(&io->mu);
        io->bytes_read       += ufs_b;
        io->out_alloc_rpc     = rpc;
        io->out_alloc_ptr     = ap;
        io->out_alloc_fd      = afd;
        io->out_alloc_cap     = acap;
        io->out_alloc_failed  = afail;
        io->last_rc           = rc;
        io->busy              = false;
        pthread_cond_broadcast(&io->done_cv);
        pthread_mutex_unlock(&io->mu);
    }
    return NULL;
}

static void f2_io_init(flux2_io_t *io) {
    memset(io, 0, sizeof(*io));
    io->job_dst_fd   = -1;
    io->out_alloc_fd = -1;
    if (pthread_mutex_init(&io->mu, NULL) != 0) return;
    if (pthread_cond_init(&io->job_cv, NULL) != 0) {
        pthread_mutex_destroy(&io->mu);
        return;
    }
    if (pthread_cond_init(&io->done_cv, NULL) != 0) {
        pthread_cond_destroy(&io->job_cv);
        pthread_mutex_destroy(&io->mu);
        return;
    }
    io->initialized = true;
    if (pthread_create(&io->th, NULL, f2_io_thread, io) == 0) io->running = true;
}

static void f2_io_destroy(flux2_io_t *io) {
    if (!io) return;
    if (io->initialized && io->running) {
        pthread_mutex_lock(&io->mu);
        io->stop = true;
        pthread_cond_broadcast(&io->job_cv);
        pthread_mutex_unlock(&io->mu);
        pthread_join(io->th, NULL);
        io->running = false;
    }
    if (io->out_alloc_ptr) {
        q4_img_fastrpc_free_host_dmabuf(io->out_alloc_rpc, io->out_alloc_ptr, io->out_alloc_fd);
        io->out_alloc_ptr = NULL;
        io->out_alloc_fd  = -1;
        io->out_alloc_cap = 0u;
    }
    if (io->initialized) {
        pthread_cond_destroy(&io->job_cv);
        pthread_cond_destroy(&io->done_cv);
        pthread_mutex_destroy(&io->mu);
        io->initialized = false;
    }
}

static int f2_io_wait_ex(flux2_io_t *io, void **out_ptr, int32_t *out_fd,
                         size_t *out_cap, bool *out_alloc_failed) {
    if (out_ptr)          *out_ptr          = NULL;
    if (out_fd)           *out_fd           = -1;
    if (out_cap)          *out_cap          = 0u;
    if (out_alloc_failed) *out_alloc_failed = false;

    if (io->running) {
        pthread_mutex_lock(&io->mu);
        while (io->busy) pthread_cond_wait(&io->done_cv, &io->mu);
    }
    int rc = io->last_rc;
    if (io->out_alloc_ptr) {
        if (out_ptr) {
            *out_ptr = io->out_alloc_ptr;
            if (out_fd)  *out_fd  = io->out_alloc_fd;
            if (out_cap) *out_cap = io->out_alloc_cap;
        } else {
            /* Caller discarded unconsumed alloc (e.g. error/abort): release cleanly! */
            q4_img_fastrpc_free_host_dmabuf(io->out_alloc_rpc, io->out_alloc_ptr, io->out_alloc_fd);
        }
        io->out_alloc_ptr = NULL;
        io->out_alloc_fd  = -1;
        io->out_alloc_cap = 0u;
    }
    if (out_alloc_failed) *out_alloc_failed = io->out_alloc_failed;
    io->out_alloc_failed = false;
    if (io->running) pthread_mutex_unlock(&io->mu);
    return rc;
}

static int f2_io_start(flux2_io_t *io, const q4_img_file_t *f,
                       uint64_t off, size_t bytes, void *dst, int32_t dst_fd,
                       const void *ram_src, void *ram_fill) {
    if (!io->running) {
        void *ap = NULL; int32_t afd = -1; size_t acap = 0u; bool afail = false;
        uint64_t ufs_b = 0ULL; int rc = Q4_IMG_OK;
        f2_io_exec_job(f, NULL, ram_src, ram_fill, off, bytes, dst, dst_fd, false,
                       &ap, &afd, &acap, &afail, &ufs_b, &rc);
        io->bytes_read       += ufs_b;
        io->out_alloc_ptr     = NULL;
        io->out_alloc_fd      = -1;
        io->out_alloc_cap     = 0u;
        io->out_alloc_failed  = false;
        io->last_rc           = rc;
        return rc;
    }
    pthread_mutex_lock(&io->mu);
    while (io->busy) pthread_cond_wait(&io->done_cv, &io->mu);
    io->job_file         = f;
    io->job_rpc          = NULL;
    io->job_ram_src      = ram_src;
    io->job_ram_fill     = ram_fill;
    io->job_off          = off;
    io->job_bytes        = bytes;
    io->job_dst          = dst;
    io->job_dst_fd       = dst_fd;
    io->job_alloc_dmabuf = false;
    io->out_alloc_failed = false;
    io->last_rc          = Q4_IMG_OK;
    io->has_job          = true;
    io->busy             = true;
    pthread_cond_signal(&io->job_cv);
    pthread_mutex_unlock(&io->mu);
    return Q4_IMG_OK;
}

static int f2_io_start_alloc_dmabuf(flux2_io_t *io, q4_img_fastrpc_t *rpc,
                                    const q4_img_file_t *f, uint64_t off, size_t bytes) {
    if (!io->running) {
        void *ap = NULL; int32_t afd = -1; size_t acap = 0u; bool afail = false;
        uint64_t ufs_b = 0ULL; int rc = Q4_IMG_OK;
        f2_io_exec_job(f, rpc, NULL, NULL, off, bytes, NULL, -1, true,
                       &ap, &afd, &acap, &afail, &ufs_b, &rc);
        io->bytes_read       += ufs_b;
        io->out_alloc_rpc     = rpc;
        io->out_alloc_ptr     = ap;
        io->out_alloc_fd      = afd;
        io->out_alloc_cap     = acap;
        io->out_alloc_failed  = afail;
        io->last_rc           = rc;
        return rc;
    }
    pthread_mutex_lock(&io->mu);
    while (io->busy) pthread_cond_wait(&io->done_cv, &io->mu);
    io->job_file         = f;
    io->job_rpc          = rpc;
    io->job_ram_src      = NULL;
    io->job_ram_fill     = NULL;
    io->job_off          = off;
    io->job_bytes        = bytes;
    io->job_dst          = NULL;
    io->job_dst_fd       = -1;
    io->job_alloc_dmabuf = true;
    io->out_alloc_failed = false;
    io->last_rc          = Q4_IMG_OK;
    io->has_job          = true;
    io->busy             = true;
    pthread_cond_signal(&io->job_cv);
    pthread_mutex_unlock(&io->mu);
    return Q4_IMG_OK;
}

static bool f2_can_alloc_dma_slot(q4_img_flux2_dit_t *d, int32_t cid, size_t need_bytes) {
    if (cid < 0 || cid >= (int32_t)FLUX2_DIT_CACHE_SLOTS) return false;
    if (d->cache_budget_mb < 0 || d->dma_cache_exhausted) return false;
    if (q4_img_should_auto_path_a_strict(d->init_mem_total_bytes, d->init_mem_avail_bytes,
                                         d->cache_budget_mb)) {
        return false;
    }
    if (d->dma_cache[cid].host) return false;

    const size_t al = f2_align_up(need_bytes, 4096u);
    if (d->cache_budget_mb > 0) {
        const uint64_t cap = (uint64_t)d->cache_budget_mb * 1024ULL * 1024ULL;
        if (d->cache_bytes_used + al > cap) {
            d->dma_cache_exhausted = true;
            return false;
        }
    }
    const uint64_t avail = q4_img_mem_available_bytes();
    const uint64_t t1_res = (d->dsp_t1_io_buf && d->dsp_t1_scr_buf) ? 0ULL : (280ULL * 1024ULL * 1024ULL);
    if (avail > 0ULL && avail < FLUX2_DIT_OS_RESERVE + t1_res + al) {
        d->dma_cache_exhausted = true;
        return false;
    }
    return true;
}

static void f2_maybe_alloc_ram_cache(q4_img_flux2_dit_t *d, int32_t cid, size_t need_bytes) {
    if (cid < 0 || cid >= (int32_t)FLUX2_DIT_CACHE_SLOTS) return;
    if (d->cache_budget_mb < 0 || d->cache_exhausted) return;
    if (q4_img_should_auto_path_a_strict(d->init_mem_total_bytes, d->init_mem_avail_bytes,
                                         d->cache_budget_mb)) {
        return;
    }
    if (d->ram_cache[cid].ptr || d->dma_cache[cid].host) return;

    const size_t al = f2_align_up(need_bytes, 4096u);
    if (d->cache_budget_mb > 0) {
        const uint64_t cap = (uint64_t)d->cache_budget_mb * 1024ULL * 1024ULL;
        if (d->cache_bytes_used + al > cap) { d->cache_exhausted = true; return; }
    }
    const uint64_t avail = q4_img_mem_available_bytes();
    if (avail > 0ULL && avail < FLUX2_DIT_OS_RESERVE + al) {
        d->cache_exhausted = true;
        return;
    }
    if (!f2_ram_alloc(&d->ram_cache[cid], al)) {
        d->cache_exhausted = true;
        return;
    }
    d->cache_bytes_used += al;
    d->cached_blocks++;
    f2_update_peak_staging(d);
}

/* =========================================================================
 * 3. Validation, Binding & Streaming BF16 MatVec (0-RAM Tight Mode!)
 * ========================================================================= */

static bool f2_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0ULL && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

static bool f2_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

static bool f2_td_span_valid(const q4_img_file_t *f, const q4_img_tensor_desc_t *td,
                             uint64_t *out_end) {
    if (!f || !td || td->byte_size == 0ULL) return false;
    if ((td->file_offset & 4095ULL) != 0ULL) return false;
    if (td->file_offset > UINT64_MAX - td->byte_size) return false;
    const uint64_t end = td->file_offset + td->byte_size;
    if (f->hdr.data_off > 0ULL && td->file_offset < f->hdr.data_off) return false;
    if (f->hdr.total_file_bytes > 0ULL && end > f->hdr.total_file_bytes) return false;
    if (f->file_size > 0ULL && end > f->file_size) return false;
    if (out_end) *out_end = end;
    return true;
}

static bool f2_is_bf16_1d(const q4_img_tensor_desc_t *td, uint32_t len) {
    return (td->qtype == (uint16_t)Q4_QT_BF16 && td->dims[0] == len &&
            td->dims[1] == 0u && td->dims[2] == 0u && td->dims[3] == 0u &&
            td->byte_size == (uint64_t)len * sizeof(uint16_t));
}

static bool f2_is_bf16_2d(const q4_img_tensor_desc_t *td, uint32_t rows, uint32_t cols) {
    uint64_t elems = 0ULL, exp_b = 0ULL;
    if (!f2_mul_u64((uint64_t)rows, (uint64_t)cols, &elems) ||
        !f2_mul_u64(elems, sizeof(uint16_t), &exp_b)) {
        return false;
    }
    return (td->qtype == (uint16_t)Q4_QT_BF16 &&
            td->dims[0] == rows && td->dims[1] == cols &&
            td->dims[2] == 0u && td->dims[3] == 0u &&
            td->byte_size == exp_b);
}

static bool f2_is_qlinear(const q4_img_tensor_desc_t *td, uint32_t rows, uint32_t cols) {
    if (td->dims[0] != rows || td->dims[1] != cols ||
        td->dims[2] != 0u || td->dims[3] != 0u || td->byte_size == 0ULL) {
        return false;
    }
    if (td->layout_mode == (uint8_t)Q4_LAYOUT_HMX_CROTON_V2) {
        return (td->byte_size >= Q4_HMX_CV2_HDR_BYTES &&
                (td->qtype == (uint16_t)Q4_QT_HVX_Q8_G64 ||
                 td->qtype == (uint16_t)Q4_QT_HVX_W4_G64));
    }
    return (td->qtype == (uint16_t)Q4_QT_HVX_Q8_G64 ||
            td->qtype == (uint16_t)Q4_QT_HVX_W4_G64 ||
            td->qtype == (uint16_t)Q4_IMG_QT_FP8_E4M3 ||
            td->qtype == (uint16_t)Q4_QT_BF16);
}

typedef struct f2_lin_slot_state {
    flux2_lin_ref_t *ref;
    uint32_t         rows;
    uint32_t         cols;
    bool             seen_main;
    bool             seen_a;
    bool             seen_b;
} f2_lin_slot_state_t;

static int f2_bind_lin_slot(const q4_img_file_t *f, uint32_t tidx,
                            f2_lin_slot_state_t *st, uint64_t *io_min_off,
                            uint64_t *io_max_end) {
    const q4_img_tensor_desc_t *td = &f->tensors[tidx];
    const uint8_t svd_bits = (uint8_t)(td->flags & FLUX2_DIT_SVD_TFLAGS);
    uint64_t end = 0ULL;

    if (svd_bits == (uint8_t)Q4_IMG_TFLAG_SVD_FACTOR_A) {
        if (st->seen_a || (td->flags & Q4_IMG_TFLAG_FWHT64) != 0u) return Q4_IMG_ERR_FORMAT;
        if (td->qtype != (uint16_t)Q4_QT_F16 && td->qtype != (uint16_t)Q4_QT_BF16) return Q4_IMG_ERR_FORMAT;
        if (td->layout_mode != (uint8_t)Q4_LAYOUT_ROW_MAJOR) return Q4_IMG_ERR_FORMAT;
        if (td->dims[0] != st->rows || td->dims[1] == 0u ||
            td->dims[1] > FLUX2_DIT_SVD_MAX_RANK ||
            td->dims[1] > st->rows || td->dims[1] > st->cols ||
            td->dims[2] != 0u || td->dims[3] != 0u) {
            return Q4_IMG_ERR_FORMAT;
        }
        uint64_t nr64 = 0ULL, exp_b = 0ULL;
        if (!f2_mul_u64((uint64_t)td->dims[0], (uint64_t)td->dims[1], &nr64) ||
            !f2_mul_u64(nr64, sizeof(uint16_t), &exp_b) ||
            exp_b == 0ULL || exp_b > (uint64_t)SIZE_MAX ||
            td->byte_size != exp_b) {
            return Q4_IMG_ERR_FORMAT;
        }
        if (!f2_td_span_valid(f, td, &end)) return Q4_IMG_ERR_FORMAT;
        st->ref->svd_a_idx = tidx;
        st->seen_a = true;
    } else if (svd_bits == (uint8_t)Q4_IMG_TFLAG_SVD_FACTOR_B) {
        if (st->seen_b || (td->flags & Q4_IMG_TFLAG_FWHT64) != 0u) return Q4_IMG_ERR_FORMAT;
        if (td->qtype != (uint16_t)Q4_QT_F16 && td->qtype != (uint16_t)Q4_QT_BF16) return Q4_IMG_ERR_FORMAT;
        if (td->layout_mode != (uint8_t)Q4_LAYOUT_ROW_MAJOR) return Q4_IMG_ERR_FORMAT;
        if (td->dims[0] == 0u || td->dims[0] > FLUX2_DIT_SVD_MAX_RANK ||
            td->dims[0] > st->rows || td->dims[0] > st->cols ||
            td->dims[1] != st->cols || td->dims[2] != 0u || td->dims[3] != 0u) {
            return Q4_IMG_ERR_FORMAT;
        }
        uint64_t rk64 = 0ULL, exp_b = 0ULL;
        if (!f2_mul_u64((uint64_t)td->dims[0], (uint64_t)td->dims[1], &rk64) ||
            !f2_mul_u64(rk64, sizeof(uint16_t), &exp_b) ||
            exp_b == 0ULL || exp_b > (uint64_t)SIZE_MAX ||
            td->byte_size != exp_b) {
            return Q4_IMG_ERR_FORMAT;
        }
        if (!f2_td_span_valid(f, td, &end)) return Q4_IMG_ERR_FORMAT;
        st->ref->svd_b_idx = tidx;
        st->seen_b = true;
    } else if (svd_bits == 0u || svd_bits == (uint8_t)Q4_IMG_TFLAG_HAS_SVD_LOWRANK) {
        if (st->seen_main) return Q4_IMG_ERR_FORMAT;
        if (!f2_is_qlinear(td, st->rows, st->cols)) return Q4_IMG_ERR_FORMAT;
        if (!f2_td_span_valid(f, td, &end)) return Q4_IMG_ERR_FORMAT;
        st->ref->idx     = tidx;
        /* Q4_LAYOUT_HMX_CROTON_V2 embeds SVD factors inside its self-contained Q4C2 blob
         * (no separate external _svd_a / _svd_b descriptors); keeping has_svd=false lets
         * f2_finalize_lin_slot accept valid V8 packs while still rejecting orphan external A/B. */
        st->ref->has_svd = (svd_bits == (uint8_t)Q4_IMG_TFLAG_HAS_SVD_LOWRANK &&
                            td->layout_mode != (uint8_t)Q4_LAYOUT_HMX_CROTON_V2);
        st->seen_main    = true;
    } else {
        return Q4_IMG_ERR_FORMAT;
    }

    if (td->file_offset < *io_min_off) *io_min_off = td->file_offset;
    if (end > *io_max_end)             *io_max_end = end;
    return Q4_IMG_OK;
}

static int f2_finalize_lin_slot(const q4_img_file_t *f, const f2_lin_slot_state_t *st,
                                uint64_t span_off, uint64_t span_bytes,
                                bool *io_blk_has_svd) {
    if (!st->seen_main) return Q4_IMG_ERR_FORMAT;
    const q4_img_tensor_desc_t *tm = &f->tensors[st->ref->idx];
    if (tm->file_offset < span_off ||
        tm->file_offset - span_off > span_bytes ||
        tm->byte_size > span_bytes - (tm->file_offset - span_off)) {
        return Q4_IMG_ERR_FORMAT;
    }
    if (!st->ref->has_svd) {
        if (st->seen_a || st->seen_b) return Q4_IMG_ERR_FORMAT;
        st->ref->svd_a_idx = 0u;
        st->ref->svd_b_idx = 0u;
        st->ref->svd_rank  = 0u;
        st->ref->svd_qtype = 0u;
        return Q4_IMG_OK;
    }
    if (!st->seen_a || !st->seen_b) return Q4_IMG_ERR_FORMAT;
    const q4_img_tensor_desc_t *ta = &f->tensors[st->ref->svd_a_idx];
    const q4_img_tensor_desc_t *tb = &f->tensors[st->ref->svd_b_idx];
    if (ta->qtype != tb->qtype) return Q4_IMG_ERR_FORMAT;
    const uint32_t rank = ta->dims[1];
    if (rank == 0u || rank > FLUX2_DIT_SVD_MAX_RANK || tb->dims[0] != rank) {
        return Q4_IMG_ERR_FORMAT;
    }
    if (tm->plane_off[3] != 0u && tm->plane_off[3] != rank) return Q4_IMG_ERR_FORMAT;
    if (ta->file_offset < span_off ||
        ta->file_offset - span_off > span_bytes ||
        ta->byte_size > span_bytes - (ta->file_offset - span_off) ||
        tb->file_offset < span_off ||
        tb->file_offset - span_off > span_bytes ||
        tb->byte_size > span_bytes - (tb->file_offset - span_off)) {
        return Q4_IMG_ERR_FORMAT;
    }
    st->ref->svd_rank  = rank;
    st->ref->svd_qtype = ta->qtype;
    if (io_blk_has_svd) *io_blk_has_svd = true;
    return Q4_IMG_OK;
}

static int f2_load_bf16_raw_aligned(const q4_img_file_t *f, uint32_t idx,
                                    uint32_t rows, uint32_t cols, uint16_t **out) {
    *out = NULL;
    if (!f || idx >= f->tensor_count) return Q4_IMG_ERR_FORMAT;
    const q4_img_tensor_desc_t *td = &f->tensors[idx];
    const size_t n_el = (size_t)rows * (size_t)cols;
    const size_t bytes = n_el * sizeof(uint16_t);
    if (td->qtype != (uint16_t)Q4_QT_BF16 || td->dims[0] != rows || td->dims[1] != cols ||
        td->byte_size != (uint64_t)bytes) {
        return Q4_IMG_ERR_FORMAT;
    }
    void *raw = NULL;
    if (posix_memalign(&raw, 4096u, f2_align_up(bytes, 4096u)) != 0 || !raw) return Q4_IMG_ERR_OOM;
    int rc = q4_img_file_read_direct(f, td->file_offset, raw, bytes);
    if (rc != Q4_IMG_OK) { free(raw); return rc; }
    *out = (uint16_t *)raw;
    return Q4_IMG_OK;
}

static int f2_load_bf16_f32(const q4_img_file_t *f, uint32_t idx,
                            uint32_t rows, uint32_t cols, float **out) {
    *out = NULL;
    uint16_t *raw = NULL;
    int rc = f2_load_bf16_raw_aligned(f, idx, rows, cols, &raw);
    if (rc != Q4_IMG_OK) return rc;
    const size_t n_el = (size_t)rows * (size_t)cols;
    float *dst = (float *)malloc(n_el * sizeof(float));
    if (!dst) { free(raw); return Q4_IMG_ERR_OOM; }
    for (size_t i = 0u; i < n_el; i++) dst[i] = q4_img_bf16_to_f32(raw[i]);
    free(raw);
    *out = dst;
    return Q4_IMG_OK;
}

typedef struct f2_bf16_matvec_job {
    const uint16_t *w_bf16; /* [n_rows, K] */
    const float    *x;      /* [K] */
    float          *y;      /* [n_rows] */
    uint32_t        n_rows;
    uint32_t        K;
} f2_bf16_matvec_job_t;

static void f2_bf16_matvec_worker(void *arg, uint32_t tid, uint32_t nt) {
    const f2_bf16_matvec_job_t *j = (const f2_bf16_matvec_job_t *)arg;
    const uint32_t r0 = (uint32_t)(((uint64_t)j->n_rows * tid) / nt);
    const uint32_t r1 = (uint32_t)(((uint64_t)j->n_rows * (tid + 1u)) / nt);
    if (r0 >= r1) return;
    q4_arm64_bf16_matvec_f32(j->w_bf16 + (size_t)r0 * j->K,
                             j->x, NULL, j->y + r0,
                             r1 - r0, j->K, 0u);
}

static void f2_bf16_matvec_buf(const uint16_t *w_bf16, uint32_t N, uint32_t K,
                               const float *x, float *y) {
    f2_bf16_matvec_job_t job = { w_bf16, x, y, N, K };
    q4_img_parallel_run((N >= 64u) ? 8u : 1u, f2_bf16_matvec_worker, &job);
}

typedef struct f2_bf16_matvec_multi_job {
    const uint16_t *w_bf16;     /* [n_rows, K] */
    const float    *x_steps;    /* [n_steps, K] */
    float          *y_steps;    /* [n_steps, y_stride] */
    uint32_t        n_steps;
    uint32_t        y_stride;
    uint32_t        y_row_off;  /* base offset within each step row */
    uint32_t        n_rows;
    uint32_t        K;
} f2_bf16_matvec_multi_job_t;

static void f2_bf16_matvec_multi_worker(void *arg, uint32_t tid, uint32_t nt) {
    const f2_bf16_matvec_multi_job_t *j = (const f2_bf16_matvec_multi_job_t *)arg;
    const uint32_t r0 = (uint32_t)(((uint64_t)j->n_rows * tid) / nt);
    const uint32_t r1 = (uint32_t)(((uint64_t)j->n_rows * (tid + 1u)) / nt);
    if (r0 >= r1) return;
    const uint16_t *w_sub = j->w_bf16 + (size_t)r0 * j->K;
    const uint32_t  nr    = r1 - r0;
    for (uint32_t s = 0u; s < j->n_steps; s++) {
        q4_arm64_bf16_matvec_f32(w_sub,
                                 j->x_steps + (size_t)s * j->K,
                                 NULL,
                                 j->y_steps + (size_t)s * j->y_stride + j->y_row_off + r0,
                                 nr, j->K, 0u);
    }
}

/* Stream a BF16 modulation weight ONCE in 6 MiB O_DIRECT chunks across all n_steps! */
static int f2_stream_mod_multi(const q4_img_file_t *f, uint32_t tidx,
                               const float *temb_silu_steps, uint32_t n_steps,
                               float *pre_mods, uint32_t dst_row_off,
                               uint16_t *chunk_buf, uint32_t chunk_rows) {
    const q4_img_tensor_desc_t *td = &f->tensors[tidx];
    const uint32_t N = td->dims[0], K = td->dims[1];
    for (uint32_t r0 = 0u; r0 < N; r0 += chunk_rows) {
        const uint32_t nr = (r0 + chunk_rows <= N) ? chunk_rows : (N - r0);
        int rc = q4_img_file_read_direct(f, td->file_offset + (uint64_t)r0 * K * sizeof(uint16_t),
                                         chunk_buf, (size_t)nr * K * sizeof(uint16_t));
        if (rc != Q4_IMG_OK) return rc;
        f2_bf16_matvec_multi_job_t job = {
            chunk_buf, temb_silu_steps, pre_mods,
            n_steps, FLUX2_DIT_MOD_FLOATS, dst_row_off + r0, nr, K
        };
        q4_img_parallel_run((nr >= 64u) ? 8u : 1u, f2_bf16_matvec_multi_worker, &job);
    }
    return Q4_IMG_OK;
}

/* Fallback 0-RAM chunked O_DIRECT BF16 matvec for standalone step_vpred calls */
static int f2_bf16_matvec_stream(const q4_img_file_t *f, uint32_t tidx,
                                 const float *x, float *y) {
    const q4_img_tensor_desc_t *td = &f->tensors[tidx];
    const uint32_t N = td->dims[0], K = td->dims[1];
    const uint32_t chunk_rows = 1024u;
    void *raw = NULL;
    if (posix_memalign(&raw, 4096u, f2_align_up((size_t)chunk_rows * K * sizeof(uint16_t), 4096u)) != 0 || !raw) {
        return Q4_IMG_ERR_OOM;
    }
    uint16_t *buf = (uint16_t *)raw;
    for (uint32_t r0 = 0u; r0 < N; r0 += chunk_rows) {
        const uint32_t nr = (r0 + chunk_rows <= N) ? chunk_rows : (N - r0);
        int rc = q4_img_file_read_direct(f, td->file_offset + (uint64_t)r0 * K * sizeof(uint16_t),
                                         buf, (size_t)nr * K * sizeof(uint16_t));
        if (rc != Q4_IMG_OK) { free(buf); return rc; }
        f2_bf16_matvec_buf(buf, nr, K, x, y + r0);
    }
    free(buf);
    return Q4_IMG_OK;
}

static int f2_ensure_time_weights(q4_img_flux2_dit_t *d) {
    if (!d->time0_bf16) {
        int rc = f2_load_bf16_raw_aligned(d->file, d->idx_time0,
                                          FLUX2_DIT_DIM, FLUX2_DIT_T_DIM, &d->time0_bf16);
        if (rc != Q4_IMG_OK) return rc;
    }
    if (!d->time1_bf16) {
        int rc = f2_load_bf16_raw_aligned(d->file, d->idx_time1,
                                          FLUX2_DIT_DIM, FLUX2_DIT_DIM, &d->time1_bf16);
        if (rc != Q4_IMG_OK) return rc;
    }
    return Q4_IMG_OK;
}

static int f2_compute_temb_silu(q4_img_flux2_dit_t *d, float sigma,
                                float temb_silu[FLUX2_DIT_DIM]) {
    int rc = f2_ensure_time_weights(d);
    if (rc != Q4_IMG_OK) return rc;

    float t_proj[FLUX2_DIT_T_DIM];
    const double   t_in    = (double)sigma * 1000.0;
    const uint32_t half_t  = FLUX2_DIT_T_DIM / 2u;
    const double   log_max = log(10000.0);
    for (uint32_t i = 0u; i < half_t; i++) {
        const double freq = exp(-log_max * (double)i / (double)half_t);
        const double ang  = t_in * freq;
        t_proj[i]          = (float)cos(ang); /* flip_sin_to_cos = True */
        t_proj[half_t + i] = (float)sin(ang);
    }
    float t_hid[FLUX2_DIT_DIM];
    f2_bf16_matvec_buf(d->time0_bf16, FLUX2_DIT_DIM, FLUX2_DIT_T_DIM, t_proj, t_hid);
    q4_arm64_silu_f32(t_hid, FLUX2_DIT_DIM);
    f2_bf16_matvec_buf(d->time1_bf16, FLUX2_DIT_DIM, FLUX2_DIT_DIM, t_hid, temb_silu);
    q4_arm64_silu_f32(temb_silu, FLUX2_DIT_DIM);
    return Q4_IMG_OK;
}

static int f2_bind_all(const q4_img_file_t *f, q4_img_flux2_dit_t *d) {
    if (!f || !f->tensors || f->tensor_count == 0u ||
        f->hdr.arch_id != (uint32_t)Q4_IMG_ARCH_FLUX2_KLEIN_4B ||
        f->hdr.hidden_size != FLUX2_DIT_DIM ||
        f->hdr.mlp_dim != FLUX2_DIT_MLP_DIM ||
        f->hdr.in_channels != FLUX2_DIT_IN_CH ||
        f->hdr.n_heads != FLUX2_DIT_HEADS ||
        f->hdr.head_dim != FLUX2_DIT_HEAD_DIM) {
        return Q4_IMG_ERR_FORMAT;
    }

    /* Fail closed on any orphan/dangling SVD flags outside valid double/single linear roles */
    for (uint32_t i = 0u; i < f->tensor_count; i++) {
        const q4_img_tensor_desc_t *td = &f->tensors[i];
        if ((td->flags & FLUX2_DIT_SVD_TFLAGS) == 0u) continue;
        const bool valid_dbl = (td->block_id >= 0 && td->block_id < (int16_t)FLUX2_DIT_N_DOUBLE &&
                                (td->role_id == Q4_IMG_ROLE_DBL_IMG_QKV ||
                                 td->role_id == Q4_IMG_ROLE_DBL_IMG_PROJ ||
                                 td->role_id == Q4_IMG_ROLE_DBL_IMG_MLP_UP ||
                                 td->role_id == Q4_IMG_ROLE_DBL_IMG_MLP_DOWN ||
                                 td->role_id == Q4_IMG_ROLE_DBL_TXT_QKV ||
                                 td->role_id == Q4_IMG_ROLE_DBL_TXT_PROJ ||
                                 td->role_id == Q4_IMG_ROLE_DBL_TXT_MLP_UP ||
                                 td->role_id == Q4_IMG_ROLE_DBL_TXT_MLP_DOWN));
        const bool valid_sgl = (td->block_id >= 0 && td->block_id < (int16_t)FLUX2_DIT_N_SINGLE &&
                                (td->role_id == Q4_IMG_ROLE_SGL_LINEAR1 ||
                                 td->role_id == Q4_IMG_ROLE_SGL_LINEAR2));
        if (!valid_dbl && !valid_sgl) return Q4_IMG_ERR_FORMAT;
    }

    /* 9 Global tensors at block_id == -1 */
    uint32_t gmask = 0u;
    for (uint32_t i = 0u; i < f->tensor_count; i++) {
        const q4_img_tensor_desc_t *td = &f->tensors[i];
        if (td->block_id != -1) continue;
        if ((td->flags & FLUX2_DIT_SVD_TFLAGS) != 0u) return Q4_IMG_ERR_FORMAT;
        uint32_t gbit = 0u;
        switch (td->role_id) {
            case Q4_IMG_ROLE_IMG_IN:
                if (!f2_is_bf16_2d(td, FLUX2_DIT_DIM, FLUX2_DIT_IN_CH)) return Q4_IMG_ERR_FORMAT;
                d->idx_img_in = i; gbit = 1u << 0; break;
            case Q4_IMG_ROLE_TXT_IN:
                if (!f2_is_bf16_2d(td, FLUX2_DIT_DIM, FLUX2_DIT_TXT_DIM)) return Q4_IMG_ERR_FORMAT;
                d->idx_txt_in = i; gbit = 1u << 1; break;
            case Q4_IMG_ROLE_TIME_IN_0:
                if (!f2_is_bf16_2d(td, FLUX2_DIT_DIM, FLUX2_DIT_T_DIM)) return Q4_IMG_ERR_FORMAT;
                d->idx_time0 = i; gbit = 1u << 2; break;
            case Q4_IMG_ROLE_TIME_IN_1:
                if (!f2_is_bf16_2d(td, FLUX2_DIT_DIM, FLUX2_DIT_DIM)) return Q4_IMG_ERR_FORMAT;
                d->idx_time1 = i; gbit = 1u << 3; break;
            case Q4_IMG_ROLE_MOD_DOUBLE_IMG:
                if (!f2_is_bf16_2d(td, 6u * FLUX2_DIT_DIM, FLUX2_DIT_DIM)) return Q4_IMG_ERR_FORMAT;
                d->idx_mod_img = i; gbit = 1u << 4; break;
            case Q4_IMG_ROLE_MOD_DOUBLE_TXT:
                if (!f2_is_bf16_2d(td, 6u * FLUX2_DIT_DIM, FLUX2_DIT_DIM)) return Q4_IMG_ERR_FORMAT;
                d->idx_mod_txt = i; gbit = 1u << 5; break;
            case Q4_IMG_ROLE_MOD_SINGLE:
                if (!f2_is_bf16_2d(td, 3u * FLUX2_DIT_DIM, FLUX2_DIT_DIM)) return Q4_IMG_ERR_FORMAT;
                d->idx_mod_sgl = i; gbit = 1u << 6; break;
            case Q4_IMG_ROLE_FINAL_ADALN:
                if (!f2_is_bf16_2d(td, 2u * FLUX2_DIT_DIM, FLUX2_DIT_DIM)) return Q4_IMG_ERR_FORMAT;
                d->idx_final_adaln = i; gbit = 1u << 7; break;
            case Q4_IMG_ROLE_FINAL_LINEAR:
                if (!f2_is_bf16_2d(td, FLUX2_DIT_IN_CH, FLUX2_DIT_DIM)) return Q4_IMG_ERR_FORMAT;
                d->idx_final_lin = i; gbit = 1u << 8; break;
            default:
                continue;
        }
        if ((gmask & gbit) != 0u || !f2_td_span_valid(f, td, NULL)) return Q4_IMG_ERR_FORMAT;
        gmask |= gbit;
    }
    if (gmask != ((1u << 9) - 1u)) return Q4_IMG_ERR_FORMAT;

    /* 5 Double blocks (block_id = 0..4, roles 20..35 + optional SVD A/B companions contiguous!) */
    for (uint32_t b = 0u; b < FLUX2_DIT_N_DOUBLE; b++) {
        flux2_dbl_idx_t *db = &d->dbl[b];
        memset(db, 0, sizeof(*db));
        db->cache_id = (int32_t)b;

        f2_lin_slot_state_t slots[8] = {
            { &db->img_qkv,      3u * FLUX2_DIT_DIM,     FLUX2_DIT_DIM,     false, false, false },
            { &db->img_proj,     FLUX2_DIT_DIM,          FLUX2_DIT_DIM,     false, false, false },
            { &db->img_mlp_up,   2u * FLUX2_DIT_MLP_DIM, FLUX2_DIT_DIM,     false, false, false },
            { &db->img_mlp_down, FLUX2_DIT_DIM,          FLUX2_DIT_MLP_DIM, false, false, false },
            { &db->txt_qkv,      3u * FLUX2_DIT_DIM,     FLUX2_DIT_DIM,     false, false, false },
            { &db->txt_proj,     FLUX2_DIT_DIM,          FLUX2_DIT_DIM,     false, false, false },
            { &db->txt_mlp_up,   2u * FLUX2_DIT_MLP_DIM, FLUX2_DIT_DIM,     false, false, false },
            { &db->txt_mlp_down, FLUX2_DIT_DIM,          FLUX2_DIT_MLP_DIM, false, false, false }
        };
        uint32_t norm_mask = 0u;
        uint64_t min_off = UINT64_MAX, max_end = 0ULL;
        for (uint32_t i = 0u; i < f->tensor_count; i++) {
            const q4_img_tensor_desc_t *td = &f->tensors[i];
            if (td->block_id != (int16_t)b) continue;
            int sidx = -1;
            uint32_t nbit = 0u;
            switch (td->role_id) {
                case Q4_IMG_ROLE_DBL_IMG_QKV:      sidx = 0; break;
                case Q4_IMG_ROLE_DBL_IMG_PROJ:     sidx = 1; break;
                case Q4_IMG_ROLE_DBL_IMG_MLP_UP:   sidx = 2; break;
                case Q4_IMG_ROLE_DBL_IMG_MLP_DOWN: sidx = 3; break;
                case Q4_IMG_ROLE_DBL_TXT_QKV:      sidx = 4; break;
                case Q4_IMG_ROLE_DBL_TXT_PROJ:     sidx = 5; break;
                case Q4_IMG_ROLE_DBL_TXT_MLP_UP:   sidx = 6; break;
                case Q4_IMG_ROLE_DBL_TXT_MLP_DOWN: sidx = 7; break;
                case Q4_IMG_ROLE_DBL_IMG_Q_NORM:
                    if ((td->flags & FLUX2_DIT_SVD_TFLAGS) != 0u || !f2_is_bf16_1d(td, FLUX2_DIT_HEAD_DIM)) return Q4_IMG_ERR_FORMAT;
                    db->img_q_norm = i; nbit = 1u << 0; break;
                case Q4_IMG_ROLE_DBL_IMG_K_NORM:
                    if ((td->flags & FLUX2_DIT_SVD_TFLAGS) != 0u || !f2_is_bf16_1d(td, FLUX2_DIT_HEAD_DIM)) return Q4_IMG_ERR_FORMAT;
                    db->img_k_norm = i; nbit = 1u << 1; break;
                case Q4_IMG_ROLE_DBL_TXT_Q_NORM:
                    if ((td->flags & FLUX2_DIT_SVD_TFLAGS) != 0u || !f2_is_bf16_1d(td, FLUX2_DIT_HEAD_DIM)) return Q4_IMG_ERR_FORMAT;
                    db->txt_q_norm = i; nbit = 1u << 2; break;
                case Q4_IMG_ROLE_DBL_TXT_K_NORM:
                    if ((td->flags & FLUX2_DIT_SVD_TFLAGS) != 0u || !f2_is_bf16_1d(td, FLUX2_DIT_HEAD_DIM)) return Q4_IMG_ERR_FORMAT;
                    db->txt_k_norm = i; nbit = 1u << 3; break;
                default:
                    continue;
            }
            if (sidx >= 0) {
                int brc = f2_bind_lin_slot(f, i, &slots[sidx], &min_off, &max_end);
                if (brc != Q4_IMG_OK) return brc;
            } else {
                uint64_t end = 0ULL;
                if ((norm_mask & nbit) != 0u || !f2_td_span_valid(f, td, &end)) return Q4_IMG_ERR_FORMAT;
                norm_mask |= nbit;
                if (td->file_offset < min_off) min_off = td->file_offset;
                if (end > max_end) max_end = end;
            }
        }
        if (norm_mask != ((1u << 4) - 1u) || min_off >= max_end || (min_off & 4095ULL) != 0ULL) {
            return Q4_IMG_ERR_FORMAT;
        }
        const uint64_t span = max_end - min_off;
        if (span > 512ULL * 1024ULL * 1024ULL || span > (uint64_t)SIZE_MAX) return Q4_IMG_ERR_FORMAT;
        for (uint32_t s = 0u; s < 8u; s++) {
            int frc = f2_finalize_lin_slot(f, &slots[s], min_off, span, &db->has_any_svd);
            if (frc != Q4_IMG_OK) return frc;
        }
        db->span_off   = min_off;
        db->span_bytes = (size_t)span;
        if (db->has_any_svd) d->has_any_svd_blocks = true;
        if (db->span_bytes > d->max_span_bytes) d->max_span_bytes = db->span_bytes;
    }

    /* 20 Single blocks (block_id = 0..19, roles 40..43 + optional SVD A/B companions contiguous!) */
    for (uint32_t b = 0u; b < FLUX2_DIT_N_SINGLE; b++) {
        flux2_sgl_idx_t *sb = &d->sgl[b];
        memset(sb, 0, sizeof(*sb));
        sb->cache_id = (int32_t)(FLUX2_DIT_N_DOUBLE + b);

        f2_lin_slot_state_t slots[2] = {
            { &sb->linear1, 3u * FLUX2_DIT_DIM + 2u * FLUX2_DIT_MLP_DIM, FLUX2_DIT_DIM,                     false, false, false },
            { &sb->linear2, FLUX2_DIT_DIM,                               FLUX2_DIT_DIM + FLUX2_DIT_MLP_DIM, false, false, false }
        };
        uint32_t norm_mask = 0u;
        uint64_t min_off = UINT64_MAX, max_end = 0ULL;
        for (uint32_t i = 0u; i < f->tensor_count; i++) {
            const q4_img_tensor_desc_t *td = &f->tensors[i];
            if (td->block_id != (int16_t)b) continue;
            int sidx = -1;
            uint32_t nbit = 0u;
            switch (td->role_id) {
                case Q4_IMG_ROLE_SGL_LINEAR1: sidx = 0; break;
                case Q4_IMG_ROLE_SGL_LINEAR2: sidx = 1; break;
                case Q4_IMG_ROLE_SGL_Q_NORM:
                    if ((td->flags & FLUX2_DIT_SVD_TFLAGS) != 0u || !f2_is_bf16_1d(td, FLUX2_DIT_HEAD_DIM)) return Q4_IMG_ERR_FORMAT;
                    sb->q_norm = i; nbit = 1u << 0; break;
                case Q4_IMG_ROLE_SGL_K_NORM:
                    if ((td->flags & FLUX2_DIT_SVD_TFLAGS) != 0u || !f2_is_bf16_1d(td, FLUX2_DIT_HEAD_DIM)) return Q4_IMG_ERR_FORMAT;
                    sb->k_norm = i; nbit = 1u << 1; break;
                default:
                    continue;
            }
            if (sidx >= 0) {
                int brc = f2_bind_lin_slot(f, i, &slots[sidx], &min_off, &max_end);
                if (brc != Q4_IMG_OK) return brc;
            } else {
                uint64_t end = 0ULL;
                if ((norm_mask & nbit) != 0u || !f2_td_span_valid(f, td, &end)) return Q4_IMG_ERR_FORMAT;
                norm_mask |= nbit;
                if (td->file_offset < min_off) min_off = td->file_offset;
                if (end > max_end) max_end = end;
            }
        }
        if (norm_mask != ((1u << 2) - 1u) || min_off >= max_end || (min_off & 4095ULL) != 0ULL) {
            return Q4_IMG_ERR_FORMAT;
        }
        const uint64_t span = max_end - min_off;
        if (span > 320ULL * 1024ULL * 1024ULL || span > (uint64_t)SIZE_MAX) return Q4_IMG_ERR_FORMAT;
        for (uint32_t s = 0u; s < 2u; s++) {
            int frc = f2_finalize_lin_slot(f, &slots[s], min_off, span, &sb->has_any_svd);
            if (frc != Q4_IMG_OK) return frc;
        }
        sb->span_off   = min_off;
        sb->span_bytes = (size_t)span;
        if (sb->has_any_svd) d->has_any_svd_blocks = true;
        if (sb->span_bytes > d->max_span_bytes) d->max_span_bytes = sb->span_bytes;
    }

    return Q4_IMG_OK;
}

bool q4_img_flux2_dit_file_valid(const q4_img_file_t *dit_file) {
    if (!dit_file || dit_file->hdr.arch_id != (uint32_t)Q4_IMG_ARCH_FLUX2_KLEIN_4B) return false;
    q4_img_flux2_dit_t tmp;
    memset(&tmp, 0, sizeof(tmp));
    return (f2_bind_all(dit_file, &tmp) == Q4_IMG_OK);
}

int q4_img_flux2_dit_create(const q4_img_file_t *dit_file,
                            q4_img_fastrpc_t *rpc,
                            q4_img_flux2_dit_t **out_dit) {
    if (out_dit) *out_dit = NULL;
    if (!dit_file || !out_dit) return Q4_IMG_ERR_ARG;

    q4_img_flux2_dit_t *d = (q4_img_flux2_dit_t *)calloc(1u, sizeof(*d));
    if (!d) return Q4_IMG_ERR_OOM;
    d->file          = dit_file;
    d->rpc           = rpc;
    d->dsp_t1_io_fd  = -1;
    d->dsp_t1_scr_fd = -1;
    d->dsp_norm_fd   = -1;
    f2_slab_init(&d->ping[0]);
    f2_slab_init(&d->ping[1]);
    for (uint32_t i = 0u; i < FLUX2_DIT_CACHE_SLOTS; i++) f2_slab_init(&d->dma_cache[i]);
    d->init_mem_total_bytes = q4_img_mem_total_bytes();
    d->init_mem_avail_bytes = q4_img_mem_available_bytes();

    int rc = f2_bind_all(dit_file, d);
    if (rc != Q4_IMG_OK) goto fail;

    /* Load only 3.0 MiB (img_in + final_lin) eagerly; time0/time1 lazy, mods streamed/cached! */
    if ((rc = f2_load_bf16_f32(dit_file, d->idx_img_in,    FLUX2_DIT_DIM,   FLUX2_DIT_IN_CH, &d->img_in_w))    != Q4_IMG_OK ||
        (rc = f2_load_bf16_f32(dit_file, d->idx_final_lin, FLUX2_DIT_IN_CH, FLUX2_DIT_DIM,   &d->final_lin_w)) != Q4_IMG_OK) {
        goto fail;
    }

    f2_io_init(&d->io);
    *out_dit = d;
    return Q4_IMG_OK;

fail:
    q4_img_flux2_dit_destroy(d);
    return rc;
}

void q4_img_flux2_dit_attach_arena_pool(q4_img_flux2_dit_t *d,
                                        q4_img_flux2_arena_pool_t *pool) {
    if (!d) return;
    d->arena_pool = pool;
}

static void f2_clear_refs(q4_img_flux2_dit_t *d) {
    if (!d || !d->refs) return;
    for (uint32_t i = 0u; i < d->n_refs; i++) free(d->refs[i].tokens);
    free(d->refs);
    d->refs          = NULL;
    d->n_refs        = 0u;
    d->rope_n_tot    = 0u;
    d->rope_t1_synced = false;
}

static void f2_ovl_destroy(flux2_cpu_ovl_t *ovl) {
    if (!ovl) return;
    if (ovl->initialized && ovl->running) {
        pthread_mutex_lock(&ovl->mu);
        ovl->stop = true;
        pthread_cond_broadcast(&ovl->job_cv);
        pthread_mutex_unlock(&ovl->mu);
        pthread_join(ovl->th, NULL);
        ovl->running = false;
    }
    if (ovl->initialized) {
        pthread_cond_destroy(&ovl->job_cv);
        pthread_cond_destroy(&ovl->done_cv);
        pthread_mutex_destroy(&ovl->mu);
        ovl->initialized = false;
    }
}

void q4_img_flux2_dit_destroy(q4_img_flux2_dit_t *d) {
    if (!d) return;
    f2_ovl_destroy(&d->ovl);
    f2_io_destroy(&d->io);
    free(d->svd_scr.z_buf);
    free(d->svd_scr.b_pack);
    free(d->svd_scr.a_pack);
    free(d->cpu_arena.buf);
    for (uint32_t i = 0u; i < FLUX2_DIT_CACHE_SLOTS; i++) {
        f2_ram_free(&d->ram_cache[i]);
        f2_slab_free(d, &d->dma_cache[i]);
    }
    if (d->local_arena_pool) {
        q4_img_flux2_arena_pool_destroy(d->local_arena_pool, d->rpc);
        d->local_arena_pool = NULL;
    }
    f2_slab_free(d, &d->ping[0]);
    f2_slab_free(d, &d->ping[1]);
    if (d->dsp_norm_buf) {
        q4_img_fastrpc_free_buf(d->rpc, d->dsp_norm_buf, d->dsp_norm_fd, d->dsp_norm_cap, d->dsp_norm_va40);
        d->dsp_norm_buf = NULL;
        d->dsp_norm_fd  = -1;
        d->dsp_norm_va  = 0ULL;
        d->dsp_norm_cap = 0u;
    }
    if (d->dsp_t1_io_buf) {
        q4_img_fastrpc_free_buf(d->rpc, d->dsp_t1_io_buf, d->dsp_t1_io_fd, d->dsp_t1_io_cap, d->dsp_t1_io_va40);
        d->dsp_t1_io_buf = NULL;
        d->dsp_t1_io_fd  = -1;
        d->dsp_t1_io_va  = 0ULL;
        d->dsp_t1_io_cap = 0u;
    }
    if (d->dsp_t1_scr_buf) {
        q4_img_fastrpc_free_buf(d->rpc, d->dsp_t1_scr_buf, d->dsp_t1_scr_fd, d->dsp_t1_scr_cap, d->dsp_t1_scr_va40);
        d->dsp_t1_scr_buf = NULL;
        d->dsp_t1_scr_fd  = -1;
        d->dsp_t1_scr_va  = 0ULL;
        d->dsp_t1_scr_cap = 0u;
    }
    q4_img_fastrpc_release_scratch(d->rpc);
    f2_clear_refs(d);
    free(d->txt_proj);
    free(d->img_in_w);
    free(d->final_lin_w);
    free(d->time0_bf16);
    free(d->time1_bf16);
    free(d->pre_mods);
    free(d->rope_cos);
    free(d->rope_sin);
    free(d);
}

void q4_img_flux2_dit_set_cache_budget_mb(q4_img_flux2_dit_t *d, int32_t budget_mb) {
    if (!d) return;
    d->cache_budget_mb = budget_mb;
    if (budget_mb < 0) {
        d->dma_cache_exhausted = true;
        d->cache_exhausted     = true;
        for (uint32_t i = 0u; i < FLUX2_DIT_CACHE_SLOTS; i++) {
            if (d->dma_cache[i].host) {
                f2_slab_free(d, &d->dma_cache[i]);
                d->dma_cache_loaded[i] = false;
            }
        }
        if (d->local_arena_pool) {
            q4_img_flux2_arena_pool_trim(d->local_arena_pool, d->rpc);
        }
        d->cache_bytes_used = 0ULL;
        d->cached_blocks    = 0u;
    }
}

void q4_img_flux2_dit_get_timing(const q4_img_flux2_dit_t *d, q4_img_dit_timing_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!d) return;
    out->io_ms         = d->io_ms;
    out->dsp_ms        = d->dsp_ms;
    out->glue_ms       = d->glue_ms;
    out->cached_blocks = d->cached_blocks;
    out->fbcache_hits  = 0u; /* FBCache strictly OFF for 4-step FLUX.2-klein-4B */
}

void q4_img_flux2_dit_get_stream_stats(const q4_img_flux2_dit_t *d,
                                       q4_img_stream_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!d) return;
    out->bytes_read         = d->io.bytes_read;
    out->peak_staging_bytes = d->peak_staging_bytes;
    out->odirect_active     = d->file ? d->file->odirect_ok : false;
    out->dma40_active       = d->dma40_active;
}

/* =========================================================================
 * 4. Caption Projection (Hexagon HMX BF16!), Precomputed Modulations & Refs
 * ========================================================================= */

int q4_img_flux2_dit_prepare_caption(q4_img_flux2_dit_t *d,
                                     const float *prompt_embeds,
                                     uint32_t n_txt,
                                     uint64_t *io_pcycles) {
    if (!d || !prompt_embeds || n_txt == 0u || n_txt > 2048u) return Q4_IMG_ERR_ARG;

    const uint64_t t0 = q4_img_now_ns();
    float *proj = (float *)malloc((size_t)n_txt * FLUX2_DIT_DIM * sizeof(float));
    if (!proj) return Q4_IMG_ERR_OOM;

    bool done_dsp = false;
    if (d->rpc) {
        q4_img_dsp_caps_t caps;
        q4_img_fastrpc_get_caps(d->rpc, &caps);
        if (caps.dsp_active) {
            const q4_img_tensor_desc_t *td = &d->file->tensors[d->idx_txt_in];
            const size_t txt_bytes = (size_t)td->byte_size;
            flux2_slab_t *slab = NULL;
            /* Reuse dma_cache[0] ONLY if not already holding a valid persistent loaded arena block! */
            const uint64_t explicit_cap = (d->cache_budget_mb > 0)
                                        ? ((uint64_t)d->cache_budget_mb * 1024ULL * 1024ULL)
                                        : UINT64_MAX;
            const bool arena0_warm = (d->arena_pool &&
                                      d->cache_budget_mb >= 0 &&
                                      q4_img_fastrpc_is_iocoherent_nosync(d->rpc) &&
                                      !q4_img_should_auto_path_a_strict(d->init_mem_total_bytes,
                                                                        d->init_mem_avail_bytes,
                                                                        d->cache_budget_mb) &&
                                      f2_arena_pool_matches_file(d->arena_pool, d->file) &&
                                      d->arena_pool->total_bytes <= explicit_cap &&
                                      d->arena_pool->blk_arena[0] >= 0 &&
                                      d->arena_pool->blk_loaded[0]);
            if (!arena0_warm && caps.dma40_supported && !d->dma_cache_exhausted) {
                f2_ensure_premapped_arenas(d, d->cache_budget_mb >= 0);
                const size_t need0 = (d->dbl[0].span_bytes > txt_bytes) ? d->dbl[0].span_bytes : txt_bytes;
                if (d->cache_budget_mb >= 0 &&
                    d->dma_cache[0].host && d->dma_cache[0].mapped && d->dma_cache[0].cap >= need0 &&
                    !d->dma_cache_loaded[0]) {
                    slab = &d->dma_cache[0];
                    d->dma_cache_loaded[0] = false;
                } else if (d->cache_budget_mb >= 0 && !d->dma_cache[0].host && f2_can_alloc_dma_slot(d, 0, need0)) {
                    if (f2_slab_ensure(d, &d->dma_cache[0], need0) == Q4_IMG_OK &&
                        d->dma_cache[0].host && d->dma_cache[0].is_va40) {
                        d->cache_bytes_used += (uint64_t)d->dma_cache[0].cap;
                        f2_update_peak_staging(d);
                        d->dma_cache_loaded[0] = false;
                        slab = &d->dma_cache[0];
                    } else {
                        f2_slab_free(d, &d->dma_cache[0]);
                    }
                }
            }
            if (!slab) {
                const size_t need_p = arena0_warm
                                    ? txt_bytes
                                    : ((d->max_span_bytes > txt_bytes) ? d->max_span_bytes : txt_bytes);
                if (f2_slab_ensure(d, &d->ping[0], need_p) == Q4_IMG_OK && d->ping[0].host) {
                    f2_update_peak_staging(d);
                    slab = &d->ping[0];
                }
            }
            if (slab && slab->dsp_va != 0ULL) {
                if (q4_img_file_read_direct(d->file, td->file_offset, slab->host, txt_bytes) == Q4_IMG_OK) {
                    q4_img_fastrpc_sync_dmabuf_write(slab->fd);
                    if (q4_img_linear_q(d->rpc, td, (const uint8_t *)slab->host,
                                        slab->dsp_va, slab->is_va40, NULL,
                                        prompt_embeds, proj, n_txt, FLUX2_DIT_DIM,
                                        false, io_pcycles) == Q4_IMG_OK) {
                        done_dsp = true;
                    }
                }
                /* Release 21 MiB activation scratch immediately before Stage 2 Step 0! */
                q4_img_fastrpc_release_scratch(d->rpc);
            }
        }
    }

    if (!done_dsp) {
        float *txt_w = NULL;
        int rc = f2_load_bf16_f32(d->file, d->idx_txt_in, FLUX2_DIT_DIM, FLUX2_DIT_TXT_DIM, &txt_w);
        if (rc != Q4_IMG_OK) { free(proj); return rc; }
        q4_img_gemm_f32_mt(prompt_embeds, txt_w, NULL, proj,
                           n_txt, FLUX2_DIT_DIM, FLUX2_DIT_TXT_DIM, FLUX2_DIT_DIM, false);
        free(txt_w); /* Immediately freed -> 0 MB steady-state RAM! */
    }

    free(d->txt_proj);
    d->txt_proj = proj;
    d->n_txt    = n_txt;
    d->glue_ms += (double)(q4_img_now_ns() - t0) * 1e-6;
    return Q4_IMG_OK;
}

int q4_img_flux2_dit_precompute_mods(q4_img_flux2_dit_t *d,
                                     const float *sigmas,
                                     uint32_t n_steps) {
    if (!d || !sigmas || n_steps == 0u || n_steps > FLUX2_DIT_MAX_PRE_STEPS) {
        return Q4_IMG_ERR_ARG;
    }
    const uint64_t t0 = q4_img_now_ns();
    const uint32_t H  = FLUX2_DIT_DIM;

    float *temb_all = (float *)malloc((size_t)n_steps * H * sizeof(float));
    float *mods_all = (float *)malloc((size_t)n_steps * FLUX2_DIT_MOD_FLOATS * sizeof(float));
    void  *raw_chk  = NULL;
    const uint32_t chunk_rows = 1024u;
    const size_t   chunk_b    = (size_t)chunk_rows * H * sizeof(uint16_t);
    if (!temb_all || !mods_all || posix_memalign(&raw_chk, 4096u, f2_align_up(chunk_b, 4096u)) != 0 || !raw_chk) {
        free(temb_all); free(mods_all); free(raw_chk);
        return Q4_IMG_ERR_OOM;
    }

    int rc = Q4_IMG_OK;
    for (uint32_t s = 0u; s < n_steps && rc == Q4_IMG_OK; s++) {
        rc = f2_compute_temb_silu(d, sigmas[s], temb_all + (size_t)s * H);
    }
    uint16_t *cbuf = (uint16_t *)raw_chk;
    if (rc == Q4_IMG_OK) rc = f2_stream_mod_multi(d->file, d->idx_mod_img,     temb_all, n_steps, mods_all,  0u * H, cbuf, chunk_rows);
    if (rc == Q4_IMG_OK) rc = f2_stream_mod_multi(d->file, d->idx_mod_txt,     temb_all, n_steps, mods_all,  6u * H, cbuf, chunk_rows);
    if (rc == Q4_IMG_OK) rc = f2_stream_mod_multi(d->file, d->idx_mod_sgl,     temb_all, n_steps, mods_all, 12u * H, cbuf, chunk_rows);
    if (rc == Q4_IMG_OK) rc = f2_stream_mod_multi(d->file, d->idx_final_adaln, temb_all, n_steps, mods_all, 15u * H, cbuf, chunk_rows);

    free(cbuf);
    free(temb_all);
    if (rc != Q4_IMG_OK) {
        free(mods_all);
        return rc;
    }

    free(d->pre_mods);
    d->pre_mods    = mods_all;
    d->pre_n_steps = n_steps;
    for (uint32_t s = 0u; s < n_steps; s++) d->pre_sigmas[s] = sigmas[s];
    d->glue_ms += (double)(q4_img_now_ns() - t0) * 1e-6;
    return Q4_IMG_OK;
}

int q4_img_flux2_dit_export_pre_mods(const q4_img_flux2_dit_t *d,
                                     float **out_buf,
                                     size_t *out_floats) {
    if (out_buf)    *out_buf    = NULL;
    if (out_floats) *out_floats = 0u;
    if (!d || !out_buf || !out_floats || !d->pre_mods || d->pre_n_steps == 0u) {
        return Q4_IMG_ERR_ARG;
    }
    const size_t nf = (size_t)d->pre_n_steps * FLUX2_DIT_MOD_FLOATS;
    float *copy = (float *)malloc(nf * sizeof(float));
    if (!copy) return Q4_IMG_ERR_OOM;
    memcpy(copy, d->pre_mods, nf * sizeof(float));
    *out_buf    = copy;
    *out_floats = nf;
    return Q4_IMG_OK;
}

int q4_img_flux2_dit_import_pre_mods(q4_img_flux2_dit_t *d,
                                     const float *sigmas,
                                     uint32_t n_steps,
                                     const float *buf,
                                     size_t n_floats) {
    if (!d || !sigmas || !buf || n_steps == 0u || n_steps > FLUX2_DIT_MAX_PRE_STEPS) {
        return Q4_IMG_ERR_ARG;
    }
    const size_t expected = (size_t)n_steps * FLUX2_DIT_MOD_FLOATS;
    if (n_floats != expected) return Q4_IMG_ERR_ARG;
    float *copy = (float *)malloc(expected * sizeof(float));
    if (!copy) return Q4_IMG_ERR_OOM;
    memcpy(copy, buf, expected * sizeof(float));
    free(d->pre_mods);
    d->pre_mods    = copy;
    d->pre_n_steps = n_steps;
    for (uint32_t s = 0u; s < n_steps; s++) d->pre_sigmas[s] = sigmas[s];
    return Q4_IMG_OK;
}

int q4_img_flux2_dit_set_ref_latents(q4_img_flux2_dit_t *d,
                                     const float *const *ref_128_chw_list,
                                     const uint32_t *ref_h_list,
                                     const uint32_t *ref_w_list,
                                     uint32_t n_refs) {
    if (!d) return Q4_IMG_ERR_ARG;
    f2_clear_refs(d);
    if (n_refs == 0u || !ref_128_chw_list || !ref_h_list || !ref_w_list) return Q4_IMG_OK;
    if (n_refs > 8u) return Q4_IMG_ERR_ARG;

    d->refs = (flux2_ref_item_t *)calloc(n_refs, sizeof(flux2_ref_item_t));
    if (!d->refs) return Q4_IMG_ERR_OOM;

    for (uint32_t r = 0u; r < n_refs; r++) {
        const uint32_t rh = ref_h_list[r], rw = ref_w_list[r];
        if (!ref_128_chw_list[r] || rh == 0u || rw == 0u) { f2_clear_refs(d); return Q4_IMG_ERR_ARG; }
        const uint32_t n_tok = rh * rw;
        float *hwc = (float *)malloc((size_t)n_tok * FLUX2_DIT_IN_CH * sizeof(float));
        float *tok = (float *)malloc((size_t)n_tok * FLUX2_DIT_DIM * sizeof(float));
        if (!hwc || !tok) { free(hwc); free(tok); f2_clear_refs(d); return Q4_IMG_ERR_OOM; }
        for (uint32_t p = 0u; p < n_tok; p++) {
            for (uint32_t c = 0u; c < FLUX2_DIT_IN_CH; c++) {
                hwc[(size_t)p * FLUX2_DIT_IN_CH + c] = ref_128_chw_list[r][(size_t)c * n_tok + p];
            }
        }
        q4_img_gemm_f32_mt(hwc, d->img_in_w, NULL, tok,
                           n_tok, FLUX2_DIT_DIM, FLUX2_DIT_IN_CH, FLUX2_DIT_DIM, false);
        free(hwc);
        d->refs[r].tokens = tok;
        d->refs[r].h      = rh;
        d->refs[r].w      = rw;
        d->n_refs         = r + 1u;
    }
    return Q4_IMG_OK;
}

/* =========================================================================
 * 5. Exact 4D Interleaved mRoPE Builder & Timestep/Modulation Helpers
 * ========================================================================= */

static void f2_build_4d_mrope(uint32_t n_txt, uint32_t h_lat, uint32_t w_lat,
                              const flux2_ref_item_t *refs, uint32_t n_refs,
                              double theta, float *cos_tab, float *sin_tab) {
    /* axes_dims = [32, 32, 32, 32] -> 16 pairs per axis, total 64 pairs/token */
    double inv_freq[16];
    for (uint32_t j = 0u; j < 16u; j++) {
        inv_freq[j] = 1.0 / pow(theta, (double)(2u * j) / 32.0);
    }

    uint32_t idx = 0u;
    /* 1. Text tokens [0 .. n_txt - 1]: pos = (0, 0, 0, l) */
    for (uint32_t l = 0u; l < n_txt; l++, idx++) {
        float *ct = cos_tab + (size_t)idx * 64u;
        float *st = sin_tab + (size_t)idx * 64u;
        for (uint32_t p = 0u; p < 48u; p++) { ct[p] = 1.0f; st[p] = 0.0f; }
        for (uint32_t j = 0u; j < 16u; j++) {
            double ang = (double)l * inv_freq[j];
            ct[48u + j] = (float)cos(ang);
            st[48u + j] = (float)sin(ang);
        }
    }
    /* 2. Target image tokens [n_txt .. n_txt + h*w - 1]: pos = (0, y, x, 0) */
    for (uint32_t y = 0u; y < h_lat; y++) {
        float cy[16], sy[16];
        for (uint32_t j = 0u; j < 16u; j++) {
            double ang = (double)y * inv_freq[j];
            cy[j] = (float)cos(ang);
            sy[j] = (float)sin(ang);
        }
        for (uint32_t x = 0u; x < w_lat; x++, idx++) {
            float *ct = cos_tab + (size_t)idx * 64u;
            float *st = sin_tab + (size_t)idx * 64u;
            for (uint32_t j = 0u; j < 16u; j++) { ct[j] = 1.0f; st[j] = 0.0f; }
            for (uint32_t j = 0u; j < 16u; j++) { ct[16u + j] = cy[j]; st[16u + j] = sy[j]; }
            for (uint32_t j = 0u; j < 16u; j++) {
                double ang = (double)x * inv_freq[j];
                ct[32u + j] = (float)cos(ang);
                st[32u + j] = (float)sin(ang);
            }
            for (uint32_t j = 0u; j < 16u; j++) { ct[48u + j] = 1.0f; st[48u + j] = 0.0f; }
        }
    }
    /* 3. Optional multi-ref edit tokens: pos = (10 + 10*r, y, x, 0) */
    for (uint32_t r = 0u; r < n_refs; r++) {
        const double t_id = (double)(10u + 10u * r);
        float c0[16], s0[16];
        for (uint32_t j = 0u; j < 16u; j++) {
            double ang = t_id * inv_freq[j];
            c0[j] = (float)cos(ang);
            s0[j] = (float)sin(ang);
        }
        for (uint32_t y = 0u; y < refs[r].h; y++) {
            float cy[16], sy[16];
            for (uint32_t j = 0u; j < 16u; j++) {
                double ang = (double)y * inv_freq[j];
                cy[j] = (float)cos(ang);
                sy[j] = (float)sin(ang);
            }
            for (uint32_t x = 0u; x < refs[r].w; x++, idx++) {
                float *ct = cos_tab + (size_t)idx * 64u;
                float *st = sin_tab + (size_t)idx * 64u;
                for (uint32_t j = 0u; j < 16u; j++) { ct[0u + j]  = c0[j]; st[0u + j]  = s0[j]; }
                for (uint32_t j = 0u; j < 16u; j++) { ct[16u + j] = cy[j]; st[16u + j] = sy[j]; }
                for (uint32_t j = 0u; j < 16u; j++) {
                    double ang = (double)x * inv_freq[j];
                    ct[32u + j] = (float)cos(ang);
                    st[32u + j] = (float)sin(ang);
                }
                for (uint32_t j = 0u; j < 16u; j++) { ct[48u + j] = 1.0f; st[48u + j] = 0.0f; }
            }
        }
    }
}

static void f2_fill_wref(const q4_img_tensor_desc_t *td, uint64_t base_va,
                         bool is_va40, q4_img_weight_ref_t *w) {
    memset(w, 0, sizeof(*w));
    w->base_va64      = base_va;
    w->bias_va64      = 0ULL;
    w->n_rows         = td->dims[0];
    w->k_cols         = td->dims[1];
    w->qtype          = td->qtype;
    w->layout_mode    = td->layout_mode;
    w->scale_exp_bias = td->scale_exp_bias;
    w->flags          = td->flags;
    w->fwht_seed      = td->fwht_seed;
    w->is_va40        = is_va40 ? 1u : 0u;
    if (td->layout_mode == (uint8_t)Q4_LAYOUT_HMX_CROTON_V2) {
        w->scale_group = (uint32_t)td->swizzle_id;
        w->reserved1   = (td->byte_size <= (uint64_t)UINT32_MAX) ? (uint32_t)td->byte_size : 0u;
    } else {
        w->scale_group = td->plane_off[2];
    }
}

static inline bool f2_td_is_cv2_etn2(const q4_img_tensor_desc_t *td, uint32_t m_mlp) {
    return (td && td->layout_mode == (uint8_t)Q4_LAYOUT_HMX_CROTON_V2 &&
            (td->swizzle_id == (uint16_t)Q4_SWZ_HMX_CROTON_V2_S8_ETN2 ||
             td->swizzle_id == (uint16_t)Q4_SWZ_HMX_CROTON_V2_W4_ETN2) &&
            td->dims[0] == 2u * m_mlp && (m_mlp & 127u) == 0u);
}

static void f2_unpack_norm(const q4_img_file_t *f, uint64_t span_off,
                           const uint8_t *slab_host, uint32_t tidx, float *dst128) {
    const q4_img_tensor_desc_t *td = &f->tensors[tidx];
    const uint16_t *src = (const uint16_t *)(slab_host + (size_t)(td->file_offset - span_off));
    for (uint32_t i = 0u; i < FLUX2_DIT_HEAD_DIM; i++) dst128[i] = q4_img_bf16_to_f32(src[i]);
}

static inline float f2_f16_bits_to_f32_fast(uint16_t h) {
    const uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
    if (__builtin_expect(exp != 0u && exp != 31u, 1)) {
        const uint32_t fbits = ((uint32_t)(h & 0x8000u) << 16) |
                               ((exp + 112u) << 23) |
                               ((uint32_t)(h & 0x03FFu) << 13);
        float out = 0.0f;
        memcpy(&out, &fbits, sizeof(out));
        return out;
    }
    if ((h & 0x7FFFu) == 0u) {
        const uint32_t fbits = (uint32_t)(h & 0x8000u) << 16;
        float out = 0.0f;
        memcpy(&out, &fbits, sizeof(out));
        return out;
    }
    return q4_img_fp16_to_f32(h);
}

static inline float f2_read_svd_u16(const uint8_t *p, uint16_t svd_qtype) {
    uint16_t bits = 0u;
    memcpy(&bits, p, sizeof(bits));
    return (svd_qtype == (uint16_t)Q4_QT_BF16)
         ? q4_img_bf16_to_f32(bits)
         : f2_f16_bits_to_f32_fast(bits);
}

#if defined(__aarch64__)
static inline float32x4_t f2_load4_svd_f32(const uint8_t *p, uint16_t svd_qtype) {
    uint16_t tmp[4];
    memcpy(tmp, p, sizeof(tmp));
    const uint16x4_t u = vld1_u16(tmp);
    if (svd_qtype == (uint16_t)Q4_QT_BF16) {
        return vreinterpretq_f32_u32(vshll_n_u16(u, 16));
    }
    return vcvt_f32_f16(vreinterpret_f16_u16(u));
}
#endif

static int f2_ensure_f32_buf(float **buf, size_t *cap_floats, size_t need_floats) {
    if (*buf && *cap_floats >= need_floats) return Q4_IMG_OK;
    if (need_floats > SIZE_MAX / sizeof(float)) return Q4_IMG_ERR_OOM;
    const size_t al_bytes = f2_align_up(need_floats * sizeof(float), 4096u);
    void *mem = NULL;
    if (posix_memalign(&mem, 4096u, al_bytes) != 0 || !mem) return Q4_IMG_ERR_OOM;
    free(*buf);
    *buf        = (float *)mem;
    *cap_floats = al_bytes / sizeof(float);
    return Q4_IMG_OK;
}

static int f2_ensure_cpu_arena(f2_cpu_arena_t *ar, size_t need_bytes) {
    const size_t al = f2_align_up(need_bytes, 4096u);
    if (ar->buf && ar->cap >= al) return Q4_IMG_OK;
    void *mem = NULL;
    if (posix_memalign(&mem, 4096u, al) != 0 || !mem) return Q4_IMG_ERR_OOM;
    free(ar->buf);
    ar->buf = mem;
    ar->cap = al;
    return Q4_IMG_OK;
}

/* =========================================================================
 * 5a. Cache-Tiled, Vectorized SVDQuant (r<=256) Kernels (1.0x X Read, 0 TLB Thrash)
 * ========================================================================= */

typedef struct f2_svd_pack_b_job {
    const uint8_t *B_raw;     /* [R, K] F16/BF16 */
    float         *B_T;       /* [K, R_pad] FP32 */
    uint32_t       K;
    uint32_t       R;
    uint32_t       R_pad;
    uint16_t       svd_qtype;
} f2_svd_pack_b_job_t;

static void f2_svd_pack_b_worker(void *arg, uint32_t tid, uint32_t nt) {
    const f2_svd_pack_b_job_t *j = (const f2_svd_pack_b_job_t *)arg;
    const uint32_t K = j->K, R = j->R, Rp = j->R_pad;
    const uint32_t k0 = (uint32_t)(((uint64_t)K * tid) / nt);
    const uint32_t k1 = (uint32_t)(((uint64_t)K * (tid + 1u)) / nt);
    if (k0 >= k1) return;

    uint32_t k = k0;
    for (; k + 4u <= k1; k += 4u) {
        float *d0 = j->B_T + (size_t)(k + 0u) * Rp;
        float *d1 = j->B_T + (size_t)(k + 1u) * Rp;
        float *d2 = j->B_T + (size_t)(k + 2u) * Rp;
        float *d3 = j->B_T + (size_t)(k + 3u) * Rp;
        for (uint32_t ri = 0u; ri < R; ri++) {
            const uint8_t *bp = j->B_raw + ((size_t)ri * K + k) * sizeof(uint16_t);
#if defined(__aarch64__)
            float tmp[4];
            vst1q_f32(tmp, f2_load4_svd_f32(bp, j->svd_qtype));
            d0[ri] = tmp[0]; d1[ri] = tmp[1]; d2[ri] = tmp[2]; d3[ri] = tmp[3];
#else
            d0[ri] = f2_read_svd_u16(bp + 0u, j->svd_qtype);
            d1[ri] = f2_read_svd_u16(bp + 2u, j->svd_qtype);
            d2[ri] = f2_read_svd_u16(bp + 4u, j->svd_qtype);
            d3[ri] = f2_read_svd_u16(bp + 6u, j->svd_qtype);
#endif
        }
        for (uint32_t ri = R; ri < Rp; ri++) {
            d0[ri] = 0.0f; d1[ri] = 0.0f; d2[ri] = 0.0f; d3[ri] = 0.0f;
        }
    }
    for (; k < k1; k++) {
        float *dk = j->B_T + (size_t)k * Rp;
        for (uint32_t ri = 0u; ri < R; ri++) {
            dk[ri] = f2_read_svd_u16(j->B_raw + ((size_t)ri * K + k) * sizeof(uint16_t), j->svd_qtype);
        }
        for (uint32_t ri = R; ri < Rp; ri++) dk[ri] = 0.0f;
    }
}

typedef struct f2_svd_b_tiny_job {
    const float   *X;         /* [M, K] */
    const uint8_t *B_raw;     /* [R, K] F16/BF16 */
    float         *Z;         /* [M, R] */
    uint32_t       M;
    uint32_t       K;
    uint32_t       R;
    uint16_t       svd_qtype;
} f2_svd_b_tiny_job_t;

static void f2_svd_b_tiny_worker(void *arg, uint32_t tid, uint32_t nt) {
    const f2_svd_b_tiny_job_t *j = (const f2_svd_b_tiny_job_t *)arg;
    const uint32_t r0 = (uint32_t)(((uint64_t)j->R * tid) / nt);
    const uint32_t r1 = (uint32_t)(((uint64_t)j->R * (tid + 1u)) / nt);
    const uint32_t M = j->M, K = j->K, R = j->R;
    for (uint32_t ri = r0; ri < r1; ri++) {
        const uint8_t *bp = j->B_raw + ((size_t)ri * K) * sizeof(uint16_t);
        for (uint32_t m = 0u; m < M; m++) {
            const float *xm = j->X + (size_t)m * K;
            float acc = 0.0f;
            uint32_t k = 0u;
#if defined(__aarch64__)
            float32x4_t v = vdupq_n_f32(0.0f);
            for (; k + 4u <= K; k += 4u) {
                v = vfmaq_f32(v, vld1q_f32(xm + k), f2_load4_svd_f32(bp + (size_t)k * 2u, j->svd_qtype));
            }
            acc += vaddvq_f32(v);
#endif
            for (; k < K; k++) acc += xm[k] * f2_read_svd_u16(bp + (size_t)k * 2u, j->svd_qtype);
            j->Z[(size_t)m * R + ri] = acc;
        }
    }
}

typedef struct f2_svd_proj_b_job {
    const float *X;           /* [M, K] */
    const float *B_T;         /* [K, R_pad] */
    float       *Z;           /* [M, R] */
    uint32_t     M;
    uint32_t     K;
    uint32_t     R;
    uint32_t     R_pad;
} f2_svd_proj_b_job_t;

/* M-parallel KB=256 L1-blocked 4x8 outer-product GEMM: reads X exactly 1.0x from DRAM! */
static void f2_svd_proj_b_tiled_worker(void *arg, uint32_t tid, uint32_t nt) {
    const f2_svd_proj_b_job_t *j = (const f2_svd_proj_b_job_t *)arg;
    const uint32_t M = j->M, K = j->K, R = j->R, Rp = j->R_pad;
    const uint32_t m_start = (uint32_t)(((uint64_t)M * tid) / nt);
    const uint32_t m_end   = (uint32_t)(((uint64_t)M * (tid + 1u)) / nt);
    if (m_start >= m_end) return;

    const uint32_t KB = 256u;
    float z_acc[4u * FLUX2_DIT_SVD_MAX_RANK];

    uint32_t m = m_start;
    for (; m + 4u <= m_end; m += 4u) {
        const float *x0 = j->X + (size_t)(m + 0u) * K;
        const float *x1 = j->X + (size_t)(m + 1u) * K;
        const float *x2 = j->X + (size_t)(m + 2u) * K;
        const float *x3 = j->X + (size_t)(m + 3u) * K;
        memset(z_acc, 0, (size_t)4u * Rp * sizeof(float));

        for (uint32_t k0 = 0u; k0 < K; k0 += KB) {
            const uint32_t k1 = (k0 + KB <= K) ? (k0 + KB) : K;
            for (uint32_t r0 = 0u; r0 < Rp; r0 += 8u) {
                float *za0 = z_acc + (size_t)0u * Rp + r0;
                float *za1 = z_acc + (size_t)1u * Rp + r0;
                float *za2 = z_acc + (size_t)2u * Rp + r0;
                float *za3 = z_acc + (size_t)3u * Rp + r0;
#if defined(__aarch64__)
                float32x4_t c0a = vld1q_f32(za0), c0b = vld1q_f32(za0 + 4u);
                float32x4_t c1a = vld1q_f32(za1), c1b = vld1q_f32(za1 + 4u);
                float32x4_t c2a = vld1q_f32(za2), c2b = vld1q_f32(za2 + 4u);
                float32x4_t c3a = vld1q_f32(za3), c3b = vld1q_f32(za3 + 4u);
                uint32_t k = k0;
                for (; k + 4u <= k1; k += 4u) {
                    const float32x4_t vx0 = vld1q_f32(x0 + k);
                    const float32x4_t vx1 = vld1q_f32(x1 + k);
                    const float32x4_t vx2 = vld1q_f32(x2 + k);
                    const float32x4_t vx3 = vld1q_f32(x3 + k);
                    const float *bp0 = j->B_T + (size_t)(k + 0u) * Rp + r0;
                    const float *bp1 = j->B_T + (size_t)(k + 1u) * Rp + r0;
                    const float *bp2 = j->B_T + (size_t)(k + 2u) * Rp + r0;
                    const float *bp3 = j->B_T + (size_t)(k + 3u) * Rp + r0;

                    float32x4_t b0 = vld1q_f32(bp0), b1 = vld1q_f32(bp0 + 4u);
                    c0a = vfmaq_laneq_f32(c0a, b0, vx0, 0); c0b = vfmaq_laneq_f32(c0b, b1, vx0, 0);
                    c1a = vfmaq_laneq_f32(c1a, b0, vx1, 0); c1b = vfmaq_laneq_f32(c1b, b1, vx1, 0);
                    c2a = vfmaq_laneq_f32(c2a, b0, vx2, 0); c2b = vfmaq_laneq_f32(c2b, b1, vx2, 0);
                    c3a = vfmaq_laneq_f32(c3a, b0, vx3, 0); c3b = vfmaq_laneq_f32(c3b, b1, vx3, 0);

                    b0 = vld1q_f32(bp1); b1 = vld1q_f32(bp1 + 4u);
                    c0a = vfmaq_laneq_f32(c0a, b0, vx0, 1); c0b = vfmaq_laneq_f32(c0b, b1, vx0, 1);
                    c1a = vfmaq_laneq_f32(c1a, b0, vx1, 1); c1b = vfmaq_laneq_f32(c1b, b1, vx1, 1);
                    c2a = vfmaq_laneq_f32(c2a, b0, vx2, 1); c2b = vfmaq_laneq_f32(c2b, b1, vx2, 1);
                    c3a = vfmaq_laneq_f32(c3a, b0, vx3, 1); c3b = vfmaq_laneq_f32(c3b, b1, vx3, 1);

                    b0 = vld1q_f32(bp2); b1 = vld1q_f32(bp2 + 4u);
                    c0a = vfmaq_laneq_f32(c0a, b0, vx0, 2); c0b = vfmaq_laneq_f32(c0b, b1, vx0, 2);
                    c1a = vfmaq_laneq_f32(c1a, b0, vx1, 2); c1b = vfmaq_laneq_f32(c1b, b1, vx1, 2);
                    c2a = vfmaq_laneq_f32(c2a, b0, vx2, 2); c2b = vfmaq_laneq_f32(c2b, b1, vx2, 2);
                    c3a = vfmaq_laneq_f32(c3a, b0, vx3, 2); c3b = vfmaq_laneq_f32(c3b, b1, vx3, 2);

                    b0 = vld1q_f32(bp3); b1 = vld1q_f32(bp3 + 4u);
                    c0a = vfmaq_laneq_f32(c0a, b0, vx0, 3); c0b = vfmaq_laneq_f32(c0b, b1, vx0, 3);
                    c1a = vfmaq_laneq_f32(c1a, b0, vx1, 3); c1b = vfmaq_laneq_f32(c1b, b1, vx1, 3);
                    c2a = vfmaq_laneq_f32(c2a, b0, vx2, 3); c2b = vfmaq_laneq_f32(c2b, b1, vx2, 3);
                    c3a = vfmaq_laneq_f32(c3a, b0, vx3, 3); c3b = vfmaq_laneq_f32(c3b, b1, vx3, 3);
                }
                for (; k < k1; k++) {
                    const float *bp = j->B_T + (size_t)k * Rp + r0;
                    const float32x4_t b0 = vld1q_f32(bp), b1 = vld1q_f32(bp + 4u);
                    c0a = vfmaq_n_f32(c0a, b0, x0[k]); c0b = vfmaq_n_f32(c0b, b1, x0[k]);
                    c1a = vfmaq_n_f32(c1a, b0, x1[k]); c1b = vfmaq_n_f32(c1b, b1, x1[k]);
                    c2a = vfmaq_n_f32(c2a, b0, x2[k]); c2b = vfmaq_n_f32(c2b, b1, x2[k]);
                    c3a = vfmaq_n_f32(c3a, b0, x3[k]); c3b = vfmaq_n_f32(c3b, b1, x3[k]);
                }
                vst1q_f32(za0, c0a); vst1q_f32(za0 + 4u, c0b);
                vst1q_f32(za1, c1a); vst1q_f32(za1 + 4u, c1b);
                vst1q_f32(za2, c2a); vst1q_f32(za2 + 4u, c2b);
                vst1q_f32(za3, c3a); vst1q_f32(za3 + 4u, c3b);
#else
                float c0[8], c1[8], c2[8], c3[8];
                for (uint32_t t = 0u; t < 8u; t++) {
                    c0[t] = za0[t]; c1[t] = za1[t]; c2[t] = za2[t]; c3[t] = za3[t];
                }
                for (uint32_t k = k0; k < k1; k++) {
                    const float *bp = j->B_T + (size_t)k * Rp + r0;
                    const float xv0 = x0[k], xv1 = x1[k], xv2 = x2[k], xv3 = x3[k];
                    for (uint32_t t = 0u; t < 8u; t++) {
                        const float bv = bp[t];
                        c0[t] += xv0 * bv;
                        c1[t] += xv1 * bv;
                        c2[t] += xv2 * bv;
                        c3[t] += xv3 * bv;
                    }
                }
                for (uint32_t t = 0u; t < 8u; t++) {
                    za0[t] = c0[t]; za1[t] = c1[t]; za2[t] = c2[t]; za3[t] = c3[t];
                }
#endif
            }
        }
        memcpy(j->Z + (size_t)(m + 0u) * R, z_acc + (size_t)0u * Rp, (size_t)R * sizeof(float));
        memcpy(j->Z + (size_t)(m + 1u) * R, z_acc + (size_t)1u * Rp, (size_t)R * sizeof(float));
        memcpy(j->Z + (size_t)(m + 2u) * R, z_acc + (size_t)2u * Rp, (size_t)R * sizeof(float));
        memcpy(j->Z + (size_t)(m + 3u) * R, z_acc + (size_t)3u * Rp, (size_t)R * sizeof(float));
    }

    for (; m < m_end; m++) {
        const float *xm = j->X + (size_t)m * K;
        memset(z_acc, 0, (size_t)Rp * sizeof(float));
        for (uint32_t k0 = 0u; k0 < K; k0 += KB) {
            const uint32_t k1 = (k0 + KB <= K) ? (k0 + KB) : K;
            for (uint32_t r0 = 0u; r0 < Rp; r0 += 8u) {
                float *za = z_acc + r0;
#if defined(__aarch64__)
                float32x4_t ca = vld1q_f32(za), cb = vld1q_f32(za + 4u);
                for (uint32_t k = k0; k < k1; k++) {
                    const float *bp = j->B_T + (size_t)k * Rp + r0;
                    ca = vfmaq_n_f32(ca, vld1q_f32(bp), xm[k]);
                    cb = vfmaq_n_f32(cb, vld1q_f32(bp + 4u), xm[k]);
                }
                vst1q_f32(za, ca); vst1q_f32(za + 4u, cb);
#else
                float c0[8];
                for (uint32_t t = 0u; t < 8u; t++) c0[t] = za[t];
                for (uint32_t k = k0; k < k1; k++) {
                    const float *bp = j->B_T + (size_t)k * Rp + r0;
                    const float xv = xm[k];
                    for (uint32_t t = 0u; t < 8u; t++) c0[t] += xv * bp[t];
                }
                for (uint32_t t = 0u; t < 8u; t++) za[t] = c0[t];
#endif
            }
        }
        memcpy(j->Z + (size_t)m * R, z_acc, (size_t)R * sizeof(float));
    }
}

static int f2_svd_proj_b_f32(const float *X,
                             const uint8_t *B_raw,
                             float *Z,
                             float *b_pack_opt,
                             uint32_t M,
                             uint32_t K,
                             uint32_t R,
                             uint16_t svd_qtype) {
    if (M <= 4u) {
        f2_svd_b_tiny_job_t tjob = { X, B_raw, Z, M, K, R, svd_qtype };
        q4_img_parallel_run(R, f2_svd_b_tiny_worker, &tjob);
        return Q4_IMG_OK;
    }

    const uint32_t R_pad = (R + 7u) & ~7u;
    size_t bt_el = 0u, bt_b = 0u;
    if (!f2_mul_size((size_t)K, (size_t)R_pad, &bt_el) ||
        !f2_mul_size(bt_el, sizeof(float), &bt_b)) {
        return Q4_IMG_ERR_ARG;
    }

    float *bt_heap = NULL;
    float *B_T     = b_pack_opt;
    if (!B_T) {
        bt_heap = (float *)malloc(bt_b);
        if (!bt_heap) return Q4_IMG_ERR_OOM;
        B_T = bt_heap;
    }

    f2_svd_pack_b_job_t pjob = { B_raw, B_T, K, R, R_pad, svd_qtype };
    q4_img_parallel_run((K >= 128u) ? 8u : 1u, f2_svd_pack_b_worker, &pjob);

    f2_svd_proj_b_job_t job = { X, B_T, Z, M, K, R, R_pad };
    const uint32_t m_work = (M >= 16u) ? (M / 4u) : M;
    q4_img_parallel_run(m_work, f2_svd_proj_b_tiled_worker, &job);

    free(bt_heap);
    return Q4_IMG_OK;
}

typedef struct f2_svd_pack_a_job {
    const uint8_t *A_raw;     /* [N, R] F16/BF16 */
    float         *A_pack;    /* [n_panels, R, 8] FP32 */
    uint32_t       N;
    uint32_t       R;
    uint32_t       n_panels;
    uint16_t       svd_qtype;
} f2_svd_pack_a_job_t;

static void f2_svd_pack_a_worker(void *arg, uint32_t tid, uint32_t nt) {
    const f2_svd_pack_a_job_t *j = (const f2_svd_pack_a_job_t *)arg;
    const uint32_t N = j->N, R = j->R;
    const uint32_t p0 = (uint32_t)(((uint64_t)j->n_panels * tid) / nt);
    const uint32_t p1 = (uint32_t)(((uint64_t)j->n_panels * (tid + 1u)) / nt);
    for (uint32_t p = p0; p < p1; p++) {
        const uint32_t n0   = p * 8u;
        const uint32_t ncnt = (n0 + 8u <= N) ? 8u : (N - n0);
        float *dst = j->A_pack + (size_t)p * R * 8u;
        if (ncnt < 8u) {
            memset(dst, 0, (size_t)R * 8u * sizeof(float));
        }
        /* Read each row of A_raw sequentially (4 F16/BF16 at a time on ARM64 NEON)
         * and scatter into L1d-hot 1 KiB [R, 8] panel. */
        for (uint32_t t = 0u; t < ncnt; t++) {
            const uint8_t *row_p = j->A_raw + ((size_t)(n0 + t) * R) * sizeof(uint16_t);
            uint32_t ri = 0u;
#if defined(__aarch64__)
            for (; ri + 4u <= R; ri += 4u) {
                float tmp[4];
                vst1q_f32(tmp, f2_load4_svd_f32(row_p + (size_t)ri * sizeof(uint16_t), j->svd_qtype));
                dst[(size_t)(ri + 0u) * 8u + t] = tmp[0];
                dst[(size_t)(ri + 1u) * 8u + t] = tmp[1];
                dst[(size_t)(ri + 2u) * 8u + t] = tmp[2];
                dst[(size_t)(ri + 3u) * 8u + t] = tmp[3];
            }
#endif
            for (; ri < R; ri++) {
                dst[(size_t)ri * 8u + t] = f2_read_svd_u16(row_p + (size_t)ri * sizeof(uint16_t), j->svd_qtype);
            }
        }
    }
}

typedef struct f2_svd_accum_a_job {
    const float *Z;           /* [M, R] */
    const float *A_pack;      /* [n_panels, R, 8] */
    float       *Y;           /* [M, y_stride] (in/out when gate==NULL, read-only Y_base when gate!=NULL) */
    const float *gate;        /* optional [N] for fused X_res += gate * (Y_base + Z @ A^T) */
    float       *X_res;       /* optional [M, x_stride] */
    uint32_t     M;
    uint32_t     N;
    uint32_t     R;
    uint32_t     n_panels;
    uint32_t     y_stride;
    uint32_t     x_stride;
} f2_svd_accum_a_job_t;

/* M-parallel MB=16 / NB=256 (32 KiB L1d A-tile) sequential 4x8 outer-product accumulation:
 * 1.0x sequential Y RMW, <=16 active TLB entries, 0 horizontal adds! */
static void f2_svd_accum_a_tiled_worker(void *arg, uint32_t tid, uint32_t nt) {
    const f2_svd_accum_a_job_t *j = (const f2_svd_accum_a_job_t *)arg;
    const uint32_t M = j->M, N = j->N, R = j->R, ys = j->y_stride, xs = j->x_stride;
    const uint32_t np = j->n_panels;
    const uint32_t m_start = (uint32_t)(((uint64_t)M * tid) / nt);
    const uint32_t m_end   = (uint32_t)(((uint64_t)M * (tid + 1u)) / nt);
    if (m_start >= m_end) return;

    const bool fused_gate = (j->gate != NULL && j->X_res != NULL);
    const uint32_t MB = 16u;
    const uint32_t PB = 32u; /* 32 panels * 8 cols = 256 cols -> 32 KiB @ R=32 */

    for (uint32_t mb = m_start; mb < m_end; mb += MB) {
        const uint32_t m_lim = (mb + MB <= m_end) ? (mb + MB) : m_end;
        for (uint32_t pb = 0u; pb < np; pb += PB) {
            const uint32_t p_lim = (pb + PB <= np) ? (pb + PB) : np;

            uint32_t m = mb;
            for (; m + 4u <= m_lim; m += 4u) {
                const float *z0 = j->Z + (size_t)(m + 0u) * R;
                const float *z1 = j->Z + (size_t)(m + 1u) * R;
                const float *z2 = j->Z + (size_t)(m + 2u) * R;
                const float *z3 = j->Z + (size_t)(m + 3u) * R;
                float *y0_row = j->Y + (size_t)(m + 0u) * ys;
                float *y1_row = j->Y + (size_t)(m + 1u) * ys;
                float *y2_row = j->Y + (size_t)(m + 2u) * ys;
                float *y3_row = j->Y + (size_t)(m + 3u) * ys;
                float *x0_row = fused_gate ? (j->X_res + (size_t)(m + 0u) * xs) : NULL;
                float *x1_row = fused_gate ? (j->X_res + (size_t)(m + 1u) * xs) : NULL;
                float *x2_row = fused_gate ? (j->X_res + (size_t)(m + 2u) * xs) : NULL;
                float *x3_row = fused_gate ? (j->X_res + (size_t)(m + 3u) * xs) : NULL;

                for (uint32_t p = pb; p < p_lim; p++) {
                    const uint32_t n0 = p * 8u;
                    const float *ap = j->A_pack + (size_t)p * R * 8u;
#if defined(__aarch64__)
                    float32x4_t c0a = vdupq_n_f32(0.0f), c0b = c0a;
                    float32x4_t c1a = c0a, c1b = c0a;
                    float32x4_t c2a = c0a, c2b = c0a;
                    float32x4_t c3a = c0a, c3b = c0a;
                    uint32_t ri = 0u;
                    for (; ri + 4u <= R; ri += 4u) {
                        const float32x4_t vz0 = vld1q_f32(z0 + ri);
                        const float32x4_t vz1 = vld1q_f32(z1 + ri);
                        const float32x4_t vz2 = vld1q_f32(z2 + ri);
                        const float32x4_t vz3 = vld1q_f32(z3 + ri);
                        const float *ar = ap + (size_t)ri * 8u;

                        float32x4_t a0 = vld1q_f32(ar +  0u), a1 = vld1q_f32(ar +  4u);
                        c0a = vfmaq_laneq_f32(c0a, a0, vz0, 0); c0b = vfmaq_laneq_f32(c0b, a1, vz0, 0);
                        c1a = vfmaq_laneq_f32(c1a, a0, vz1, 0); c1b = vfmaq_laneq_f32(c1b, a1, vz1, 0);
                        c2a = vfmaq_laneq_f32(c2a, a0, vz2, 0); c2b = vfmaq_laneq_f32(c2b, a1, vz2, 0);
                        c3a = vfmaq_laneq_f32(c3a, a0, vz3, 0); c3b = vfmaq_laneq_f32(c3b, a1, vz3, 0);

                        a0 = vld1q_f32(ar +  8u); a1 = vld1q_f32(ar + 12u);
                        c0a = vfmaq_laneq_f32(c0a, a0, vz0, 1); c0b = vfmaq_laneq_f32(c0b, a1, vz0, 1);
                        c1a = vfmaq_laneq_f32(c1a, a0, vz1, 1); c1b = vfmaq_laneq_f32(c1b, a1, vz1, 1);
                        c2a = vfmaq_laneq_f32(c2a, a0, vz2, 1); c2b = vfmaq_laneq_f32(c2b, a1, vz2, 1);
                        c3a = vfmaq_laneq_f32(c3a, a0, vz3, 1); c3b = vfmaq_laneq_f32(c3b, a1, vz3, 1);

                        a0 = vld1q_f32(ar + 16u); a1 = vld1q_f32(ar + 20u);
                        c0a = vfmaq_laneq_f32(c0a, a0, vz0, 2); c0b = vfmaq_laneq_f32(c0b, a1, vz0, 2);
                        c1a = vfmaq_laneq_f32(c1a, a0, vz1, 2); c1b = vfmaq_laneq_f32(c1b, a1, vz1, 2);
                        c2a = vfmaq_laneq_f32(c2a, a0, vz2, 2); c2b = vfmaq_laneq_f32(c2b, a1, vz2, 2);
                        c3a = vfmaq_laneq_f32(c3a, a0, vz3, 2); c3b = vfmaq_laneq_f32(c3b, a1, vz3, 2);

                        a0 = vld1q_f32(ar + 24u); a1 = vld1q_f32(ar + 28u);
                        c0a = vfmaq_laneq_f32(c0a, a0, vz0, 3); c0b = vfmaq_laneq_f32(c0b, a1, vz0, 3);
                        c1a = vfmaq_laneq_f32(c1a, a0, vz1, 3); c1b = vfmaq_laneq_f32(c1b, a1, vz1, 3);
                        c2a = vfmaq_laneq_f32(c2a, a0, vz2, 3); c2b = vfmaq_laneq_f32(c2b, a1, vz2, 3);
                        c3a = vfmaq_laneq_f32(c3a, a0, vz3, 3); c3b = vfmaq_laneq_f32(c3b, a1, vz3, 3);
                    }
                    for (; ri < R; ri++) {
                        const float *ar = ap + (size_t)ri * 8u;
                        const float32x4_t a0 = vld1q_f32(ar), a1 = vld1q_f32(ar + 4u);
                        c0a = vfmaq_n_f32(c0a, a0, z0[ri]); c0b = vfmaq_n_f32(c0b, a1, z0[ri]);
                        c1a = vfmaq_n_f32(c1a, a0, z1[ri]); c1b = vfmaq_n_f32(c1b, a1, z1[ri]);
                        c2a = vfmaq_n_f32(c2a, a0, z2[ri]); c2b = vfmaq_n_f32(c2b, a1, z2[ri]);
                        c3a = vfmaq_n_f32(c3a, a0, z3[ri]); c3b = vfmaq_n_f32(c3b, a1, z3[ri]);
                    }
                    if (n0 + 8u <= N) {
                        if (fused_gate) {
                            const float32x4_t ga = vld1q_f32(j->gate + n0);
                            const float32x4_t gb = vld1q_f32(j->gate + n0 + 4u);
                            vst1q_f32(x0_row + n0,      vfmaq_f32(vld1q_f32(x0_row + n0),      ga, vaddq_f32(vld1q_f32(y0_row + n0),      c0a)));
                            vst1q_f32(x0_row + n0 + 4u, vfmaq_f32(vld1q_f32(x0_row + n0 + 4u), gb, vaddq_f32(vld1q_f32(y0_row + n0 + 4u), c0b)));
                            vst1q_f32(x1_row + n0,      vfmaq_f32(vld1q_f32(x1_row + n0),      ga, vaddq_f32(vld1q_f32(y1_row + n0),      c1a)));
                            vst1q_f32(x1_row + n0 + 4u, vfmaq_f32(vld1q_f32(x1_row + n0 + 4u), gb, vaddq_f32(vld1q_f32(y1_row + n0 + 4u), c1b)));
                            vst1q_f32(x2_row + n0,      vfmaq_f32(vld1q_f32(x2_row + n0),      ga, vaddq_f32(vld1q_f32(y2_row + n0),      c2a)));
                            vst1q_f32(x2_row + n0 + 4u, vfmaq_f32(vld1q_f32(x2_row + n0 + 4u), gb, vaddq_f32(vld1q_f32(y2_row + n0 + 4u), c2b)));
                            vst1q_f32(x3_row + n0,      vfmaq_f32(vld1q_f32(x3_row + n0),      ga, vaddq_f32(vld1q_f32(y3_row + n0),      c3a)));
                            vst1q_f32(x3_row + n0 + 4u, vfmaq_f32(vld1q_f32(x3_row + n0 + 4u), gb, vaddq_f32(vld1q_f32(y3_row + n0 + 4u), c3b)));
                        } else {
                            vst1q_f32(y0_row + n0,      vaddq_f32(vld1q_f32(y0_row + n0),      c0a));
                            vst1q_f32(y0_row + n0 + 4u, vaddq_f32(vld1q_f32(y0_row + n0 + 4u), c0b));
                            vst1q_f32(y1_row + n0,      vaddq_f32(vld1q_f32(y1_row + n0),      c1a));
                            vst1q_f32(y1_row + n0 + 4u, vaddq_f32(vld1q_f32(y1_row + n0 + 4u), c1b));
                            vst1q_f32(y2_row + n0,      vaddq_f32(vld1q_f32(y2_row + n0),      c2a));
                            vst1q_f32(y2_row + n0 + 4u, vaddq_f32(vld1q_f32(y2_row + n0 + 4u), c2b));
                            vst1q_f32(y3_row + n0,      vaddq_f32(vld1q_f32(y3_row + n0),      c3a));
                            vst1q_f32(y3_row + n0 + 4u, vaddq_f32(vld1q_f32(y3_row + n0 + 4u), c3b));
                        }
                    } else {
                        float t0[8], t1[8], t2[8], t3[8];
                        vst1q_f32(t0, c0a); vst1q_f32(t0 + 4u, c0b);
                        vst1q_f32(t1, c1a); vst1q_f32(t1 + 4u, c1b);
                        vst1q_f32(t2, c2a); vst1q_f32(t2 + 4u, c2b);
                        vst1q_f32(t3, c3a); vst1q_f32(t3 + 4u, c3b);
                        const uint32_t rem = N - n0;
                        if (fused_gate) {
                            for (uint32_t t = 0u; t < rem; t++) {
                                const float g = j->gate[n0 + t];
                                x0_row[n0 + t] += g * (y0_row[n0 + t] + t0[t]);
                                x1_row[n0 + t] += g * (y1_row[n0 + t] + t1[t]);
                                x2_row[n0 + t] += g * (y2_row[n0 + t] + t2[t]);
                                x3_row[n0 + t] += g * (y3_row[n0 + t] + t3[t]);
                            }
                        } else {
                            for (uint32_t t = 0u; t < rem; t++) {
                                y0_row[n0 + t] += t0[t];
                                y1_row[n0 + t] += t1[t];
                                y2_row[n0 + t] += t2[t];
                                y3_row[n0 + t] += t3[t];
                            }
                        }
                    }
#else
                    float c0[8] = {0}, c1[8] = {0}, c2[8] = {0}, c3[8] = {0};
                    for (uint32_t ri = 0u; ri < R; ri++) {
                        const float *ar = ap + (size_t)ri * 8u;
                        const float zv0 = z0[ri], zv1 = z1[ri], zv2 = z2[ri], zv3 = z3[ri];
                        for (uint32_t t = 0u; t < 8u; t++) {
                            const float av = ar[t];
                            c0[t] += zv0 * av;
                            c1[t] += zv1 * av;
                            c2[t] += zv2 * av;
                            c3[t] += zv3 * av;
                        }
                    }
                    const uint32_t rem = (n0 + 8u <= N) ? 8u : (N - n0);
                    if (fused_gate) {
                        for (uint32_t t = 0u; t < rem; t++) {
                            const float g = j->gate[n0 + t];
                            x0_row[n0 + t] += g * (y0_row[n0 + t] + c0[t]);
                            x1_row[n0 + t] += g * (y1_row[n0 + t] + c1[t]);
                            x2_row[n0 + t] += g * (y2_row[n0 + t] + c2[t]);
                            x3_row[n0 + t] += g * (y3_row[n0 + t] + c3[t]);
                        }
                    } else {
                        for (uint32_t t = 0u; t < rem; t++) {
                            y0_row[n0 + t] += c0[t];
                            y1_row[n0 + t] += c1[t];
                            y2_row[n0 + t] += c2[t];
                            y3_row[n0 + t] += c3[t];
                        }
                    }
#endif
                }
            }

            for (; m < m_lim; m++) {
                const float *zm = j->Z + (size_t)m * R;
                float *ym_row   = j->Y + (size_t)m * ys;
                float *xm_row   = fused_gate ? (j->X_res + (size_t)m * xs) : NULL;
                for (uint32_t p = pb; p < p_lim; p++) {
                    const uint32_t n0 = p * 8u;
                    const float *ap = j->A_pack + (size_t)p * R * 8u;
                    float c0[8] = {0};
#if defined(__aarch64__)
                    float32x4_t ca = vdupq_n_f32(0.0f), cb = ca;
                    for (uint32_t ri = 0u; ri < R; ri++) {
                        const float *ar = ap + (size_t)ri * 8u;
                        ca = vfmaq_n_f32(ca, vld1q_f32(ar),      zm[ri]);
                        cb = vfmaq_n_f32(cb, vld1q_f32(ar + 4u), zm[ri]);
                    }
                    vst1q_f32(c0, ca); vst1q_f32(c0 + 4u, cb);
#else
                    for (uint32_t ri = 0u; ri < R; ri++) {
                        const float *ar = ap + (size_t)ri * 8u;
                        const float zv  = zm[ri];
                        for (uint32_t t = 0u; t < 8u; t++) c0[t] += zv * ar[t];
                    }
#endif
                    const uint32_t rem = (n0 + 8u <= N) ? 8u : (N - n0);
                    if (fused_gate) {
                        for (uint32_t t = 0u; t < rem; t++) {
                            xm_row[n0 + t] += j->gate[n0 + t] * (ym_row[n0 + t] + c0[t]);
                        }
                    } else {
                        for (uint32_t t = 0u; t < rem; t++) {
                            ym_row[n0 + t] += c0[t];
                        }
                    }
                }
            }
        }
    }
}

static int f2_svd_accum_a_ex(const float *Z,
                             const uint8_t *A_raw,
                             float *Y,
                             const float *gate_opt,
                             float *X_res_opt,
                             float *a_pack_opt,
                             uint32_t M,
                             uint32_t N,
                             uint32_t R,
                             uint32_t y_stride,
                             uint32_t x_stride,
                             uint16_t svd_qtype) {
    const uint32_t n_panels = (N + 7u) >> 3;
    size_t ap_el = 0u, ap_b = 0u;
    if (!f2_mul_size((size_t)n_panels * 8u, (size_t)R, &ap_el) ||
        !f2_mul_size(ap_el, sizeof(float), &ap_b)) {
        return Q4_IMG_ERR_ARG;
    }

    float *ap_heap = NULL;
    float *A_pack  = a_pack_opt;
    if (!A_pack) {
        ap_heap = (float *)malloc(ap_b);
        if (!ap_heap) return Q4_IMG_ERR_OOM;
        A_pack = ap_heap;
    }

    f2_svd_pack_a_job_t pjob = { A_raw, A_pack, N, R, n_panels, svd_qtype };
    q4_img_parallel_run((n_panels >= 8u) ? 8u : n_panels, f2_svd_pack_a_worker, &pjob);

    f2_svd_accum_a_job_t ajob = {
        Z, A_pack, Y, gate_opt, X_res_opt,
        M, N, R, n_panels, y_stride, x_stride
    };
    const uint32_t m_work = (M >= 16u) ? (M / 4u) : M;
    q4_img_parallel_run(m_work, f2_svd_accum_a_tiled_worker, &ajob);

    free(ap_heap);
    return Q4_IMG_OK;
}

static int f2_svd_proj_b_with_scr(f2_svd_scratch_t *scr,
                                  const float *X,
                                  const uint8_t *B_raw,
                                  uint32_t M,
                                  uint32_t K,
                                  uint32_t R,
                                  uint16_t svd_qtype) {
    const uint32_t R_pad = (R + 7u) & ~7u;
    int rc = f2_ensure_f32_buf(&scr->z_buf, &scr->z_cap, (size_t)M * R);
    if (rc != Q4_IMG_OK) return rc;
    float *b_pack = NULL;
    if (M > 4u) {
        rc = f2_ensure_f32_buf(&scr->b_pack, &scr->b_cap, (size_t)K * R_pad);
        if (rc != Q4_IMG_OK) return rc;
        b_pack = scr->b_pack;
    }
    return f2_svd_proj_b_f32(X, B_raw, scr->z_buf, b_pack, M, K, R, svd_qtype);
}

static int f2_svd_accum_a_with_scr(f2_svd_scratch_t *scr,
                                   const uint8_t *A_raw,
                                   float *Y,
                                   const float *gate_opt,
                                   float *X_res_opt,
                                   uint32_t M,
                                   uint32_t N,
                                   uint32_t R,
                                   uint32_t y_stride,
                                   uint32_t x_stride,
                                   uint16_t svd_qtype) {
    const uint32_t n_panels = (N + 7u) >> 3;
    int rc = f2_ensure_f32_buf(&scr->a_pack, &scr->a_cap, (size_t)n_panels * 8u * R);
    if (rc != Q4_IMG_OK) return rc;
    return f2_svd_accum_a_ex(scr->z_buf, A_raw, Y, gate_opt, X_res_opt, scr->a_pack,
                             M, N, R, y_stride, x_stride, svd_qtype);
}

int q4_img_flux2_svd_add_f32(const float *X,
                             const uint8_t *svd_a_raw,
                             const uint8_t *svd_b_raw,
                             float *Y,
                             uint32_t M,
                             uint32_t N,
                             uint32_t K,
                             uint32_t y_stride,
                             uint32_t svd_rank,
                             uint16_t svd_qtype) {
    if (!X || !svd_a_raw || !svd_b_raw || !Y ||
        M == 0u || N == 0u || K == 0u || svd_rank == 0u ||
        svd_rank > FLUX2_DIT_SVD_MAX_RANK || y_stride < N) {
        return Q4_IMG_ERR_ARG;
    }
    if (svd_qtype != (uint16_t)Q4_QT_F16 && svd_qtype != (uint16_t)Q4_QT_BF16) {
        return Q4_IMG_ERR_ARG;
    }

    size_t x_el = 0u, x_b = 0u, y_el = 0u, y_b = 0u;
    size_t z_el = 0u, z_b = 0u, a_el = 0u, a_b = 0u, b_el = 0u, b_b = 0u;
    if (!f2_mul_size((size_t)M, (size_t)K, &x_el) || !f2_mul_size(x_el, sizeof(float), &x_b) ||
        !f2_mul_size((size_t)M, (size_t)y_stride, &y_el) || !f2_mul_size(y_el, sizeof(float), &y_b) ||
        !f2_mul_size((size_t)M, (size_t)svd_rank, &z_el) || !f2_mul_size(z_el, sizeof(float), &z_b) ||
        !f2_mul_size((size_t)N, (size_t)svd_rank, &a_el) || !f2_mul_size(a_el, sizeof(uint16_t), &a_b) ||
        !f2_mul_size((size_t)svd_rank, (size_t)K, &b_el) || !f2_mul_size(b_el, sizeof(uint16_t), &b_b)) {
        return Q4_IMG_ERR_ARG;
    }

    float *Z = (float *)malloc(z_b);
    if (!Z) return Q4_IMG_ERR_OOM;

    int rc = f2_svd_proj_b_f32(X, svd_b_raw, Z, NULL, M, K, svd_rank, svd_qtype);
    if (rc == Q4_IMG_OK) {
        rc = f2_svd_accum_a_ex(Z, svd_a_raw, Y, NULL, NULL, NULL,
                               M, N, svd_rank, y_stride, 0u, svd_qtype);
    }
    free(Z);
    return rc;
}

/* =========================================================================
 * 5b. 8-Thread Parallel NEON Glue Kernels & TILE32 Output-Row Slicing
 * ========================================================================= */

typedef struct f2_adaln_mt_job {
    const float *x;
    const float *shift;
    const float *scale;
    float       *y;
    uint32_t     n_tok;
    uint32_t     H;
    float        eps;
    double       inv_h;
} f2_adaln_mt_job_t;

static void f2_adaln_mt_worker(void *arg, uint32_t tid, uint32_t nt) {
    const f2_adaln_mt_job_t *j = (const f2_adaln_mt_job_t *)arg;
    const uint32_t t0 = (uint32_t)(((uint64_t)j->n_tok * tid) / nt);
    const uint32_t t1 = (uint32_t)(((uint64_t)j->n_tok * (tid + 1u)) / nt);
    const uint32_t H  = j->H;
    const float *shift = j->shift;
    const float *scale = j->scale;
#if defined(__aarch64__)
    const float32x4_t v_one = vdupq_n_f32(1.0f);
#endif
    for (uint32_t t = t0; t < t1; t++) {
        const float *xr = j->x + (size_t)t * H;
        float       *yr = j->y + (size_t)t * H;
        /* Chan-shifted FP64 mean/var prevents catastrophic cancellation at +-1e5! */
        const double x_ref = (double)xr[0];
        double sum_d = 0.0;
        for (uint32_t d = 0u; d < H; d++) sum_d += (double)xr[d] - x_ref;
        const double mean = x_ref + sum_d * j->inv_h;
        double var = 0.0;
        for (uint32_t d = 0u; d < H; d++) {
            const double diff = (double)xr[d] - mean;
            var += diff * diff;
        }
        const double inv = 1.0 / sqrt(var * j->inv_h + (double)j->eps);
        uint32_t d = 0u;
#if defined(__aarch64__)
        if (fabs(mean) < 1.0e4) {
            const float32x4_t vm = vdupq_n_f32((float)mean);
            const float32x4_t vi = vdupq_n_f32((float)inv);
            for (; d + 4u <= H; d += 4u) {
                const float32x4_t xn = vmulq_f32(vsubq_f32(vld1q_f32(xr + d), vm), vi);
                const float32x4_t sc = vaddq_f32(v_one, vld1q_f32(scale + d));
                vst1q_f32(yr + d, vfmaq_f32(vld1q_f32(shift + d), xn, sc));
            }
        }
#endif
        for (; d < H; d++) {
            const float xn = (float)(((double)xr[d] - mean) * inv);
            yr[d] = xn * (1.0f + scale[d]) + shift[d];
        }
    }
}

static void f2_adaln_mod_mt(const float *x, const float *shift, const float *scale,
                            float *y, uint32_t n_tok, uint32_t H, float eps) {
    f2_adaln_mt_job_t job = { x, shift, scale, y, n_tok, H, eps, 1.0 / (double)H };
    q4_img_parallel_run((n_tok >= 16u) ? 8u : n_tok, f2_adaln_mt_worker, &job);
}

typedef struct f2_gate_res_job {
    float       *x;
    const float *y;
    const float *gate;
    uint32_t     n_tok;
    uint32_t     H;
} f2_gate_res_job_t;

static void f2_gate_res_worker(void *arg, uint32_t tid, uint32_t nt) {
    const f2_gate_res_job_t *j = (const f2_gate_res_job_t *)arg;
    const uint32_t t0 = (uint32_t)(((uint64_t)j->n_tok * tid) / nt);
    const uint32_t t1 = (uint32_t)(((uint64_t)j->n_tok * (tid + 1u)) / nt);
    const uint32_t H  = j->H;
    const float *gate = j->gate;
    for (uint32_t t = t0; t < t1; t++) {
        float       *xr = j->x + (size_t)t * H;
        const float *yr = j->y + (size_t)t * H;
        uint32_t d = 0u;
#if defined(__aarch64__)
        for (; d + 4u <= H; d += 4u) {
            vst1q_f32(xr + d, vfmaq_f32(vld1q_f32(xr + d), vld1q_f32(gate + d), vld1q_f32(yr + d)));
        }
#endif
        for (; d < H; d++) xr[d] += gate[d] * yr[d];
    }
}

static void f2_gate_res_add_mt(float *x, const float *y, const float *gate,
                               uint32_t n_tok, uint32_t H) {
    f2_gate_res_job_t job = { x, y, gate, n_tok, H };
    q4_img_parallel_run((n_tok >= 16u) ? 8u : n_tok, f2_gate_res_worker, &job);
}

typedef struct f2_swiglu_job {
    const float *gate;
    const float *up;
    float       *out;
    uint32_t     n_tok;
    uint32_t     mlp_dim;
    uint32_t     gate_stride;
    uint32_t     up_stride;
    uint32_t     out_stride;
} f2_swiglu_job_t;

static void f2_swiglu_worker(void *arg, uint32_t tid, uint32_t nt) {
    const f2_swiglu_job_t *j = (const f2_swiglu_job_t *)arg;
    const uint32_t t0 = (uint32_t)(((uint64_t)j->n_tok * tid) / nt);
    const uint32_t t1 = (uint32_t)(((uint64_t)j->n_tok * (tid + 1u)) / nt);
    const uint32_t M  = j->mlp_dim;
    for (uint32_t t = t0; t < t1; t++) {
        const float *gr = j->gate + (size_t)t * j->gate_stride;
        const float *ur = j->up   + (size_t)t * j->up_stride;
        float       *orow = j->out + (size_t)t * j->out_stride;
        if (orow != gr) memcpy(orow, gr, (size_t)M * sizeof(float));
        q4_arm64_silu_f32(orow, M);
        uint32_t i = 0u;
#if defined(__aarch64__)
        for (; i + 4u <= M; i += 4u) {
            vst1q_f32(orow + i, vmulq_f32(vld1q_f32(orow + i), vld1q_f32(ur + i)));
        }
#endif
        for (; i < M; i++) orow[i] *= ur[i];
    }
}

static void f2_swiglu_mt(const float *gate, const float *up, float *out,
                         uint32_t n_tok, uint32_t mlp_dim,
                         uint32_t gate_stride, uint32_t up_stride, uint32_t out_stride) {
    f2_swiglu_job_t job = { gate, up, out, n_tok, mlp_dim, gate_stride, up_stride, out_stride };
    q4_img_parallel_run((n_tok >= 8u) ? 8u : n_tok, f2_swiglu_worker, &job);
}

typedef struct f2_copy_rows_job {
    float       *dst;
    const float *src;
    uint32_t     dst_stride;
    uint32_t     src_stride;
    uint32_t     n_rows;
    uint32_t     cols;
} f2_copy_rows_job_t;

static void f2_copy_rows_worker(void *arg, uint32_t tid, uint32_t nt) {
    const f2_copy_rows_job_t *j = (const f2_copy_rows_job_t *)arg;
    const uint32_t r0 = (uint32_t)(((uint64_t)j->n_rows * tid) / nt);
    const uint32_t r1 = (uint32_t)(((uint64_t)j->n_rows * (tid + 1u)) / nt);
    const size_t row_b = (size_t)j->cols * sizeof(float);
    for (uint32_t r = r0; r < r1; r++) {
        memcpy(j->dst + (size_t)r * j->dst_stride,
               j->src + (size_t)r * j->src_stride,
               row_b);
    }
}

static void f2_copy_rows_mt(float *dst, uint32_t dst_stride,
                            const float *src, uint32_t src_stride,
                            uint32_t n_rows, uint32_t cols) {
    f2_copy_rows_job_t job = { dst, src, dst_stride, src_stride, n_rows, cols };
    q4_img_parallel_run((n_rows >= 32u) ? 8u : 1u, f2_copy_rows_worker, &job);
}

/* TILE32 / BF16 exact output-row slicing: avoids 2-3x weight re-reads & 170 MiB lin1 temp! */
static bool f2_make_rowslice_td(const q4_img_tensor_desc_t *td,
                                uint32_t row_off,
                                uint32_t n_slice,
                                q4_img_tensor_desc_t *out_td,
                                uint64_t *out_byte_off) {
    if (!td || !out_td || !out_byte_off || n_slice == 0u ||
        row_off > td->dims[0] || n_slice > td->dims[0] - row_off) {
        return false;
    }
    const uint32_t K = td->dims[1];
    uint64_t off_b = 0ULL, sz_b = 0ULL;
    if (td->qtype == (uint16_t)Q4_QT_HVX_W4_G64 && td->layout_mode == (uint8_t)Q4_LAYOUT_HVX_TILE32) {
        if ((row_off & 31u) != 0u || (n_slice & 31u) != 0u || (K & 63u) != 0u) return false;
        off_b = (uint64_t)(row_off >> 5) * 17ULL * (uint64_t)K;
        sz_b  = (uint64_t)(n_slice >> 5) * 17ULL * (uint64_t)K;
    } else if (td->qtype == (uint16_t)Q4_QT_HVX_Q8_G64 && td->layout_mode == (uint8_t)Q4_LAYOUT_HVX_TILE32) {
        if ((row_off & 31u) != 0u || (n_slice & 31u) != 0u || (K & 63u) != 0u) return false;
        off_b = (uint64_t)(row_off >> 5) * 33ULL * (uint64_t)K;
        sz_b  = (uint64_t)(n_slice >> 5) * 33ULL * (uint64_t)K;
    } else if (td->qtype == (uint16_t)Q4_QT_BF16 && td->layout_mode == (uint8_t)Q4_LAYOUT_ROW_MAJOR) {
        off_b = (uint64_t)row_off * (uint64_t)K * 2ULL;
        sz_b  = (uint64_t)n_slice * (uint64_t)K * 2ULL;
    } else {
        return false;
    }
    if (off_b > td->byte_size || sz_b > td->byte_size - off_b) return false;

    *out_td           = *td;
    out_td->dims[0]   = n_slice;
    out_td->byte_size = sz_b;
    out_td->flags    &= (uint8_t)~Q4_IMG_TFLAG_HAS_SVD_LOWRANK;
    *out_byte_off     = off_b;
    return true;
}

/* =========================================================================
 * 5c. Lightweight Persistent CPU-Overlap Worker (Concurrent With DSP FastRPC)
 * ========================================================================= */

static void *f2_ovl_thread(void *arg) {
    flux2_cpu_ovl_t *ovl = (flux2_cpu_ovl_t *)arg;
    for (;;) {
        pthread_mutex_lock(&ovl->mu);
        while (!ovl->stop && !ovl->has_job) pthread_cond_wait(&ovl->job_cv, &ovl->mu);
        if (ovl->stop) { pthread_mutex_unlock(&ovl->mu); break; }
        f2_ovl_fn_t fn = ovl->job_fn;
        void       *ja = ovl->job_arg;
        ovl->has_job   = false;
        pthread_mutex_unlock(&ovl->mu);

        int rc = fn ? fn(ja) : Q4_IMG_OK;

        pthread_mutex_lock(&ovl->mu);
        ovl->last_rc = rc;
        ovl->busy    = false;
        pthread_cond_broadcast(&ovl->done_cv);
        pthread_mutex_unlock(&ovl->mu);
    }
    return NULL;
}

static void f2_ovl_ensure(flux2_cpu_ovl_t *ovl) {
    if (!ovl || ovl->initialized) return;
    memset(ovl, 0, sizeof(*ovl));
    if (pthread_mutex_init(&ovl->mu, NULL) != 0) return;
    if (pthread_cond_init(&ovl->job_cv, NULL) != 0) {
        pthread_mutex_destroy(&ovl->mu);
        return;
    }
    if (pthread_cond_init(&ovl->done_cv, NULL) != 0) {
        pthread_cond_destroy(&ovl->job_cv);
        pthread_mutex_destroy(&ovl->mu);
        return;
    }
    ovl->initialized = true;
    if (pthread_create(&ovl->th, NULL, f2_ovl_thread, ovl) == 0) {
        ovl->running = true;
    }
}

static void f2_ovl_start(flux2_cpu_ovl_t *ovl, f2_ovl_fn_t fn, void *arg) {
    if (!ovl || !ovl->running) {
        int rc = fn ? fn(arg) : Q4_IMG_OK;
        if (ovl) ovl->last_rc = rc;
        return;
    }
    pthread_mutex_lock(&ovl->mu);
    while (ovl->busy) pthread_cond_wait(&ovl->done_cv, &ovl->mu);
    ovl->job_fn  = fn;
    ovl->job_arg = arg;
    ovl->last_rc = Q4_IMG_OK;
    ovl->has_job = true;
    ovl->busy    = true;
    pthread_cond_signal(&ovl->job_cv);
    pthread_mutex_unlock(&ovl->mu);
}

static int f2_ovl_wait(flux2_cpu_ovl_t *ovl) {
    if (!ovl) return Q4_IMG_OK;
    if (!ovl->running) {
        int rc = ovl->last_rc;
        ovl->last_rc = Q4_IMG_OK;
        return rc;
    }
    pthread_mutex_lock(&ovl->mu);
    while (ovl->busy) pthread_cond_wait(&ovl->done_cv, &ovl->mu);
    int rc = ovl->last_rc;
    ovl->last_rc = Q4_IMG_OK;
    pthread_mutex_unlock(&ovl->mu);
    return rc;
}

typedef struct f2_ovl_proj_b_args {
    f2_svd_scratch_t *scr;
    const float      *X;
    const uint8_t    *B_raw;
    uint32_t          M;
    uint32_t          K;
    uint32_t          R;
    uint16_t          svd_qtype;
} f2_ovl_proj_b_args_t;

static int f2_ovl_proj_b_fn(void *p) {
    const f2_ovl_proj_b_args_t *a = (const f2_ovl_proj_b_args_t *)p;
    return f2_svd_proj_b_with_scr(a->scr, a->X, a->B_raw, a->M, a->K, a->R, a->svd_qtype);
}

typedef struct f2_ovl_acc_a_args {
    f2_svd_scratch_t *scr;
    const uint8_t    *A_raw;
    float            *Y;
    uint32_t          M;
    uint32_t          N;
    uint32_t          R;
    uint32_t          y_stride;
    uint16_t          svd_qtype;
} f2_ovl_acc_a_args_t;

static int f2_ovl_acc_a_fn(void *p) {
    const f2_ovl_acc_a_args_t *a = (const f2_ovl_acc_a_args_t *)p;
    return f2_svd_accum_a_with_scr(a->scr, a->A_raw, a->Y, NULL, NULL,
                                   a->M, a->N, a->R, a->y_stride, 0u, a->svd_qtype);
}

typedef struct f2_ovl_qk_post_args {
    f2_svd_scratch_t *scr;
    const uint8_t    *A_raw;      /* NULL if !has_svd */
    float            *qk_buf;
    const float      *norm_w;
    const float      *cos_tab;
    const float      *sin_tab;
    uint32_t          M;
    uint32_t          H;
    uint32_t          R;
    uint16_t          svd_qtype;
    float             eps;
} f2_ovl_qk_post_args_t;

static int f2_ovl_qk_post_fn(void *p) {
    const f2_ovl_qk_post_args_t *a = (const f2_ovl_qk_post_args_t *)p;
    if (a->A_raw) {
        int rc = f2_svd_accum_a_with_scr(a->scr, a->A_raw, a->qk_buf, NULL, NULL,
                                         a->M, a->H, a->R, a->H, 0u, a->svd_qtype);
        if (rc != Q4_IMG_OK) return rc;
    }
    q4_img_rmsnorm_rows(a->qk_buf, a->norm_w, a->qk_buf,
                        a->M * FLUX2_DIT_HEADS, FLUX2_DIT_HEAD_DIM, a->eps);
    q4_img_apply_rope_interleaved(a->qk_buf, a->cos_tab, a->sin_tab,
                                  a->M, FLUX2_DIT_HEADS, FLUX2_DIT_HEAD_DIM);
    return Q4_IMG_OK;
}

typedef struct f2_ovl_up_swiglu_args {
    f2_svd_scratch_t *scr;
    const uint8_t    *A_up_raw;   /* NULL if !has_svd */
    float            *mlp_u;
    float            *gate_io;    /* in/out: SwiGLU(gate_io, mlp_u) -> gate_io */
    uint32_t          M;
    uint32_t          mlp_dim;
    uint32_t          gate_stride;
    uint32_t          R;
    uint16_t          svd_qtype;
} f2_ovl_up_swiglu_args_t;

static int f2_ovl_up_swiglu_fn(void *p) {
    const f2_ovl_up_swiglu_args_t *a = (const f2_ovl_up_swiglu_args_t *)p;
    if (a->A_up_raw) {
        int rc = f2_svd_accum_a_with_scr(a->scr, a->A_up_raw, a->mlp_u, NULL, NULL,
                                         a->M, a->mlp_dim, a->R, a->mlp_dim, 0u, a->svd_qtype);
        if (rc != Q4_IMG_OK) return rc;
    }
    f2_swiglu_mt(a->gate_io, a->mlp_u, a->gate_io,
                 a->M, a->mlp_dim, a->gate_stride, a->mlp_dim, a->gate_stride);
    return Q4_IMG_OK;
}

/* Direct T1-resident DSP GEMM (has_svd=0 -> full 54.8 TOPS W4A8/Q8A8 HMX, 0 memcpy!) */
static int f2_t1_gemm_dispatch(q4_img_flux2_dit_t *d,
                               const q4_img_tensor_desc_t *td,
                               const uint8_t *w_host,
                               uint64_t w_va,
                               bool w_va40,
                               const float *x_host,
                               uint64_t x_va,
                               float *y_host,
                               uint64_t y_va,
                               uint32_t M,
                               uint32_t y_stride,
                               uint64_t *io_pc) {
    const uint32_t N = td->dims[0], K = td->dims[1];
    const bool k_ok = (td->qtype == (uint16_t)Q4_QT_BF16) ? ((K & 31u) == 0u) : ((K & 63u) == 0u);
    bool fp8_dsp_ok = (td->qtype != (uint16_t)Q4_IMG_QT_FP8_E4M3);
    if (!fp8_dsp_ok && d->rpc != NULL) {
        q4_img_dsp_caps_t caps;
        q4_img_fastrpc_get_caps(d->rpc, &caps);
        fp8_dsp_ok = q4_img_dsp_arch_allows_fp8_hvx(caps.arch_rev);
    }
    const bool qt_ok = (td->qtype == (uint16_t)Q4_QT_HVX_W4_G64 ||
                        td->qtype == (uint16_t)Q4_QT_HVX_Q8_G64 ||
                        (td->qtype == (uint16_t)Q4_IMG_QT_FP8_E4M3 && fp8_dsp_ok) ||
                        td->qtype == (uint16_t)Q4_QT_BF16);
    if (d->rpc && w_va != 0ULL && x_va != 0ULL && y_va != 0ULL && qt_ok && k_ok && (N & 31u) == 0u) {
        q4_img_gemm_params_t gp;
        memset(&gp, 0, sizeof(gp));
        f2_fill_wref(td, w_va, w_va40, &gp.w);
        gp.w.flags  &= (uint8_t)~Q4_IMG_TFLAG_HAS_SVD_LOWRANK;
        gp.x_va      = x_va;
        gp.y_va      = y_va;
        gp.m_tokens  = M;
        gp.y_stride  = y_stride;
        gp.flags     = 0u;
        uint64_t pc  = 0ULL;
        int drc = q4_img_fastrpc_gemm(d->rpc, &gp, &pc);
        if (drc == Q4_IMG_OK) {
            if (io_pc) *io_pc += pc;
            return Q4_IMG_OK;
        }
        if (drc == Q4_IMG_ERR_PREEMPTED || drc == Q4_IMG_ERR_YIELDED) return drc;
    }
    return q4_img_linear_q(NULL, td, w_host, 0ULL, false, NULL,
                           x_host, y_host, M, y_stride, false, NULL);
}

/* Direct T1-resident DSP SageAttention INT8 (IMG_ATTN_FLAG_SAGE_INT8_QK, 0 memcpy!) */
static int f2_t1_attn_dispatch(q4_img_flux2_dit_t *d,
                               const float *q_h, uint64_t q_va,
                               const float *k_h, uint64_t k_va,
                               const float *v_h, uint64_t v_va,
                               float *o_h, uint64_t o_va,
                               uint32_t n_tot,
                               uint64_t *io_pc) {
    if (d->rpc && q_va != 0ULL && k_va != 0ULL && v_va != 0ULL && o_va != 0ULL) {
        q4_img_attn_params_t ap;
        memset(&ap, 0, sizeof(ap));
        ap.q_va       = q_va;
        ap.k_va       = k_va;
        ap.v_va       = v_va;
        ap.o_va       = o_va;
        ap.n_q        = n_tot;
        ap.n_kv       = n_tot;
        ap.n_heads    = FLUX2_DIT_HEADS;
        ap.n_kv_heads = FLUX2_DIT_HEADS;
        ap.head_dim   = FLUX2_DIT_HEAD_DIM;
        ap.mode       = (uint32_t)Q4_IMG_ATTN_FULL;
        ap.attn_scale = 1.0f / sqrtf((float)FLUX2_DIT_HEAD_DIM);
        ap.flags      = IMG_ATTN_FLAG_SAGE_INT8_QK;
        uint64_t pc   = 0ULL;
        int arc = q4_img_fastrpc_attn(d->rpc, &ap, &pc);
        if (arc == Q4_IMG_OK) {
            if (io_pc) *io_pc += pc;
            return Q4_IMG_OK;
        }
        if (arc == Q4_IMG_ERR_PREEMPTED || arc == Q4_IMG_ERR_YIELDED) return arc;
    }
    return q4_img_gqa_attention(NULL, q_h, k_h, v_h, o_h, NULL,
                                n_tot, n_tot, FLUX2_DIT_HEADS, FLUX2_DIT_HEADS,
                                FLUX2_DIT_HEAD_DIM, false, true, NULL);
}

/* =========================================================================
 * 5d. T1-Resident Overlapped SVD Double & Single Blocks (0 malloc, 1.0x Weight DMA)
 * ========================================================================= */

static int f2_run_double_block_t1_svd(q4_img_flux2_dit_t *d, const flux2_dbl_idx_t *db,
                                      const uint8_t *s_host, uint64_t s_va, bool s_va40,
                                      uint8_t *io_base, size_t off_x,
                                      uint8_t *scr_base, uint64_t scr_va, int32_t scr_fd,
                                      uint32_t n_txt, uint32_t n_img,
                                      const float *mod_txt, const float *mod_img,
                                      const float *cos_tab, const float *sin_tab,
                                      float norm_eps, uint64_t *io_pc) {
    const uint32_t H = FLUX2_DIT_DIM, M = FLUX2_DIT_MLP_DIM;
    const uint32_t n_tot = n_txt + n_img;
    const uint32_t max_t = (n_img > n_txt) ? n_img : n_txt;

    /* Disjoint 4096B-aligned T1 sub-buffers inside scr_base (156 MiB @ 512^2 <= 228 MiB) */
    const size_t sz_nh = f2_align_up((size_t)n_tot * H * sizeof(float), 4096u);
    const size_t sz_mh = f2_align_up((size_t)max_t * H * sizeof(float), 4096u);
    const size_t sz_mm = f2_align_up((size_t)max_t * M * sizeof(float), 4096u);

    const size_t o_q    = 0u;
    const size_t o_k    = o_q    + sz_nh;
    const size_t o_v    = o_k    + sz_nh;
    const size_t o_o    = o_v    + sz_nh;
    const size_t o_modb = o_o    + sz_nh;
    const size_t o_mlpg = o_modb + sz_mh;
    const size_t o_mlpu = o_mlpg + sz_mm;

    float *txt    = (float *)(io_base + off_x);
    float *img    = txt + (size_t)n_txt * H;
    float *q_all  = (float *)(scr_base + o_q);
    float *k_all  = (float *)(scr_base + o_k);
    float *v_all  = (float *)(scr_base + o_v);
    float *o_all  = (float *)(scr_base + o_o);
    float *mod_b  = (float *)(scr_base + o_modb);
    float *mlp_g  = (float *)(scr_base + o_mlpg);
    float *mlp_u  = (float *)(scr_base + o_mlpu);

    const uint64_t va_q    = scr_va + o_q;
    const uint64_t va_k    = scr_va + o_k;
    const uint64_t va_v    = scr_va + o_v;
    const uint64_t va_o    = scr_va + o_o;
    const uint64_t va_modb = scr_va + o_modb;
    const uint64_t va_mlpg = scr_va + o_mlpg;
    const uint64_t va_mlpu = scr_va + o_mlpu;

    float tqn[128], tkn[128], iqn[128], ikn[128];
    f2_unpack_norm(d->file, db->span_off, s_host, db->txt_q_norm, tqn);
    f2_unpack_norm(d->file, db->span_off, s_host, db->txt_k_norm, tkn);
    f2_unpack_norm(d->file, db->span_off, s_host, db->img_q_norm, iqn);
    f2_unpack_norm(d->file, db->span_off, s_host, db->img_k_norm, ikn);

    f2_ovl_ensure(&d->ovl);
    int rc = Q4_IMG_OK;

    /* Helper loop over stream 0=txt (tok_off=0, cnt=n_txt) and stream 1=img (tok_off=n_txt, cnt=n_img) */
    for (int st = 0; st < 2 && rc == Q4_IMG_OK; st++) {
        const uint32_t tok_off = (st == 0) ? 0u : n_txt;
        const uint32_t cnt     = (st == 0) ? n_txt : n_img;
        const float   *x_in    = (st == 0) ? txt : img;
        const float   *mod_s   = (st == 0) ? mod_txt : mod_img;
        const float   *qn_w    = (st == 0) ? tqn : iqn;
        const float   *kn_w    = (st == 0) ? tkn : ikn;
        const flux2_lin_ref_t *qkv_lr = (st == 0) ? &db->txt_qkv : &db->img_qkv;
        const q4_img_tensor_desc_t *td = &d->file->tensors[qkv_lr->idx];
        const uint64_t rel_w  = td->file_offset - db->span_off;
        const uint8_t *w_h    = s_host + (size_t)rel_w;
        const uint64_t w_va   = s_va + rel_w;
        const bool     has_svd = qkv_lr->has_svd;
        const uint8_t *a_h     = has_svd ? (s_host + (size_t)(d->file->tensors[qkv_lr->svd_a_idx].file_offset - db->span_off)) : NULL;
        const uint8_t *b_h     = has_svd ? (s_host + (size_t)(d->file->tensors[qkv_lr->svd_b_idx].file_offset - db->span_off)) : NULL;

        float *qs = q_all + (size_t)tok_off * H;
        float *ks = k_all + (size_t)tok_off * H;
        float *vs = v_all + (size_t)tok_off * H;
        const uint64_t va_qs = va_q + (uint64_t)((size_t)tok_off * H * sizeof(float));
        const uint64_t va_ks = va_k + (uint64_t)((size_t)tok_off * H * sizeof(float));
        const uint64_t va_vs = va_v + (uint64_t)((size_t)tok_off * H * sizeof(float));
        const float *ct_s = cos_tab + (size_t)tok_off * 64u;
        const float *st_s = sin_tab + (size_t)tok_off * 64u;

        f2_adaln_mod_mt(x_in, mod_s + 0u * H, mod_s + 1u * H, mod_b, cnt, H, norm_eps);
        q4_img_fastrpc_sync_dmabuf_write(scr_fd);

        q4_img_tensor_desc_t td_q, td_k, td_v;
        uint64_t off_q = 0ULL, off_k = 0ULL, off_v = 0ULL;
        if (f2_make_rowslice_td(td, 0u * H, H, &td_q, &off_q) &&
            f2_make_rowslice_td(td, 1u * H, H, &td_k, &off_k) &&
            f2_make_rowslice_td(td, 2u * H, H, &td_v, &off_v)) {
            const size_t a_row_b = (size_t)H * qkv_lr->svd_rank * sizeof(uint16_t);
            /* Q GEMM || Z = mod_b @ B^T (if SVD) */
            f2_ovl_proj_b_args_t pb = { &d->svd_scr, mod_b, b_h, cnt, H, qkv_lr->svd_rank, qkv_lr->svd_qtype };
            if (has_svd && b_h) f2_ovl_start(&d->ovl, f2_ovl_proj_b_fn, &pb);
            rc = f2_t1_gemm_dispatch(d, &td_q, w_h + (size_t)off_q, w_va + off_q, s_va40,
                                     mod_b, va_modb, qs, va_qs, cnt, H, io_pc);
            int orc = (has_svd && b_h) ? f2_ovl_wait(&d->ovl) : Q4_IMG_OK;
            if (rc == Q4_IMG_OK) rc = orc;
            if (rc != Q4_IMG_OK) break;

            /* K GEMM || Q post (SVD A_q + QK-RMSNorm + mRoPE) */
            f2_ovl_qk_post_args_t qp = {
                &d->svd_scr, (has_svd && a_h) ? a_h : NULL, qs, qn_w, ct_s, st_s,
                cnt, H, qkv_lr->svd_rank, qkv_lr->svd_qtype, norm_eps
            };
            f2_ovl_start(&d->ovl, f2_ovl_qk_post_fn, &qp);
            rc = f2_t1_gemm_dispatch(d, &td_k, w_h + (size_t)off_k, w_va + off_k, s_va40,
                                     mod_b, va_modb, ks, va_ks, cnt, H, io_pc);
            orc = f2_ovl_wait(&d->ovl);
            if (rc == Q4_IMG_OK) rc = orc;
            if (rc != Q4_IMG_OK) break;

            /* V GEMM || K post (SVD A_k + QK-RMSNorm + mRoPE) */
            f2_ovl_qk_post_args_t kp = {
                &d->svd_scr, (has_svd && a_h) ? (a_h + a_row_b) : NULL, ks, kn_w, ct_s, st_s,
                cnt, H, qkv_lr->svd_rank, qkv_lr->svd_qtype, norm_eps
            };
            f2_ovl_start(&d->ovl, f2_ovl_qk_post_fn, &kp);
            rc = f2_t1_gemm_dispatch(d, &td_v, w_h + (size_t)off_v, w_va + off_v, s_va40,
                                     mod_b, va_modb, vs, va_vs, cnt, H, io_pc);
            orc = f2_ovl_wait(&d->ovl);
            if (rc == Q4_IMG_OK) rc = orc;
            if (rc != Q4_IMG_OK) break;

            if (has_svd && a_h) {
                rc = f2_svd_accum_a_with_scr(&d->svd_scr, a_h + 2u * a_row_b, vs, NULL, NULL,
                                             cnt, H, qkv_lr->svd_rank, H, 0u, qkv_lr->svd_qtype);
            }
        } else {
            /* Non-row-sliceable fallback into mlp_g (max_t * 3H <= max_t * M = 36 MiB!) */
            q4_img_tensor_desc_t btd = *td;
            btd.flags &= (uint8_t)~Q4_IMG_TFLAG_HAS_SVD_LOWRANK;
            rc = f2_t1_gemm_dispatch(d, &btd, w_h, w_va, s_va40,
                                     mod_b, va_modb, mlp_g, va_mlpg, cnt, 3u * H, io_pc);
            if (rc == Q4_IMG_OK && has_svd && a_h && b_h) {
                rc = f2_svd_proj_b_with_scr(&d->svd_scr, mod_b, b_h, cnt, H, qkv_lr->svd_rank, qkv_lr->svd_qtype);
                if (rc == Q4_IMG_OK) {
                    rc = f2_svd_accum_a_with_scr(&d->svd_scr, a_h, mlp_g, NULL, NULL,
                                                 cnt, 3u * H, qkv_lr->svd_rank, 3u * H, 0u, qkv_lr->svd_qtype);
                }
            }
            if (rc == Q4_IMG_OK) {
                f2_copy_rows_mt(qs, H, mlp_g + 0u * H, 3u * H, cnt, H);
                f2_copy_rows_mt(ks, H, mlp_g + 1u * H, 3u * H, cnt, H);
                f2_copy_rows_mt(vs, H, mlp_g + 2u * H, 3u * H, cnt, H);
                q4_img_rmsnorm_rows(qs, qn_w, qs, cnt * FLUX2_DIT_HEADS, FLUX2_DIT_HEAD_DIM, norm_eps);
                q4_img_rmsnorm_rows(ks, kn_w, ks, cnt * FLUX2_DIT_HEADS, FLUX2_DIT_HEAD_DIM, norm_eps);
                q4_img_apply_rope_interleaved(qs, ct_s, st_s, cnt, FLUX2_DIT_HEADS, FLUX2_DIT_HEAD_DIM);
                q4_img_apply_rope_interleaved(ks, ct_s, st_s, cnt, FLUX2_DIT_HEADS, FLUX2_DIT_HEAD_DIM);
            }
        }
    }

    /* Joint Bidirectional SageAttention INT8 directly in T1 (0 memcpy!) */
    if (rc == Q4_IMG_OK) {
        q4_img_fastrpc_sync_dmabuf_write(scr_fd);
        rc = f2_t1_attn_dispatch(d, q_all, va_q, k_all, va_k, v_all, va_v, o_all, va_o, n_tot, io_pc);
    }

    /* Output proj + gate1 + SwiGLU MLP + gate2 for txt (st=0) & img (st=1) */
    for (int st = 0; st < 2 && rc == Q4_IMG_OK; st++) {
        const uint32_t tok_off = (st == 0) ? 0u : n_txt;
        const uint32_t cnt     = (st == 0) ? n_txt : n_img;
        float       *x_io      = (st == 0) ? txt : img;
        const float *mod_s     = (st == 0) ? mod_txt : mod_img;
        const float *o_s       = o_all + (size_t)tok_off * H;
        const uint64_t va_os   = va_o + (uint64_t)((size_t)tok_off * H * sizeof(float));

        const flux2_lin_ref_t *proj_lr = (st == 0) ? &db->txt_proj     : &db->img_proj;
        const flux2_lin_ref_t *up_lr   = (st == 0) ? &db->txt_mlp_up   : &db->img_mlp_up;
        const flux2_lin_ref_t *dn_lr   = (st == 0) ? &db->txt_mlp_down : &db->img_mlp_down;

        /* 1. Output projection: mod_b = W_proj @ o_s (+ SVD), x_io += gate1 * mod_b */
        {
            const q4_img_tensor_desc_t *td = &d->file->tensors[proj_lr->idx];
            q4_img_tensor_desc_t btd = *td;
            btd.flags &= (uint8_t)~Q4_IMG_TFLAG_HAS_SVD_LOWRANK;
            const uint64_t rel_w = td->file_offset - db->span_off;
            const bool     has_svd = proj_lr->has_svd;
            const uint8_t *a_h   = has_svd ? (s_host + (size_t)(d->file->tensors[proj_lr->svd_a_idx].file_offset - db->span_off)) : NULL;
            const uint8_t *b_h   = has_svd ? (s_host + (size_t)(d->file->tensors[proj_lr->svd_b_idx].file_offset - db->span_off)) : NULL;
            f2_ovl_proj_b_args_t pb = { &d->svd_scr, o_s, b_h, cnt, H, proj_lr->svd_rank, proj_lr->svd_qtype };
            if (has_svd && b_h) f2_ovl_start(&d->ovl, f2_ovl_proj_b_fn, &pb);
            rc = f2_t1_gemm_dispatch(d, &btd, s_host + (size_t)rel_w, s_va + rel_w, s_va40,
                                     o_s, va_os, mod_b, va_modb, cnt, H, io_pc);
            int orc = (has_svd && b_h) ? f2_ovl_wait(&d->ovl) : Q4_IMG_OK;
            if (rc == Q4_IMG_OK) rc = orc;
            if (rc != Q4_IMG_OK) break;

            if (has_svd && a_h) {
                rc = f2_svd_accum_a_with_scr(&d->svd_scr, a_h, mod_b, mod_s + 2u * H, x_io,
                                             cnt, H, proj_lr->svd_rank, H, H, proj_lr->svd_qtype);
            } else {
                f2_gate_res_add_mt(x_io, mod_b, mod_s + 2u * H, cnt, H);
            }
            if (rc != Q4_IMG_OK) break;
        }

        /* 2. MLP AdaLN + row-sliced gate/up GEMM overlapped with SVD + SwiGLU */
        f2_adaln_mod_mt(x_io, mod_s + 3u * H, mod_s + 4u * H, mod_b, cnt, H, norm_eps);
        q4_img_fastrpc_sync_dmabuf_write(scr_fd);

        {
            const q4_img_tensor_desc_t *td = &d->file->tensors[up_lr->idx];
            const uint64_t rel_w = td->file_offset - db->span_off;
            const uint8_t *w_h   = s_host + (size_t)rel_w;
            const uint64_t w_va  = s_va + rel_w;
            const bool     has_svd = up_lr->has_svd;
            const uint8_t *a_h   = has_svd ? (s_host + (size_t)(d->file->tensors[up_lr->svd_a_idx].file_offset - db->span_off)) : NULL;
            const uint8_t *b_h   = has_svd ? (s_host + (size_t)(d->file->tensors[up_lr->svd_b_idx].file_offset - db->span_off)) : NULL;
            q4_img_tensor_desc_t td_g, td_u;
            uint64_t off_g = 0ULL, off_u = 0ULL;
            if (f2_td_is_cv2_etn2(td, M)) {
                /* Fused ET_N/2=32 Q4C2 SwiGLU: DSP direct into mlp_g (y_stride=M) or CPU ref fallback */
                if (has_svd) {
                    rc = Q4_IMG_ERR_FORMAT;
                    break;
                }
                bool done_dsp = false;
                if (d->rpc && w_va != 0ULL && va_modb != 0ULL && va_mlpg != 0ULL) {
                    q4_img_gemm_params_t gp;
                    memset(&gp, 0, sizeof(gp));
                    f2_fill_wref(td, w_va, s_va40, &gp.w);
                    gp.x_va     = va_modb;
                    gp.y_va     = va_mlpg;
                    gp.m_tokens = cnt;
                    gp.y_stride = M;
                    gp.flags    = Q4_IMG_OP_FLAG_ETN2_SWIGLU_F32;
                    uint64_t pc = 0ULL;
                    int drc = q4_img_fastrpc_gemm(d->rpc, &gp, &pc);
                    if (drc == Q4_IMG_OK) {
                        if (io_pc) *io_pc += pc;
                        done_dsp = true;
                    } else if (drc == Q4_IMG_ERR_PREEMPTED || drc == Q4_IMG_ERR_YIELDED) {
                        rc = drc;
                        break;
                    } else {
                        int32_t err_aee = 0, err_st = 0;
                        q4_img_fastrpc_get_last_error(d->rpc, &err_aee, &err_st);
                        fprintf(stderr,
                                "[q4-img][WARN] f2_t1_svd ETN2 FastRPC failed: rc=%d aee=%d dsp_status=%d "
                                "M=%u N=%u K=%u va40=%d (streaming CPU fallback)\n",
                                drc, (int)err_aee, (int)err_st, cnt, td->dims[0], td->dims[1], s_va40 ? 1 : 0);
                    }
                }
                if (!done_dsp) {
                    rc = q4_img_cv2_etn2_swiglu_f32(NULL, td, w_h, 0ULL, false,
                                                    mod_b, mlp_g, cnt, M, io_pc);
                    if (rc != Q4_IMG_OK) break;
                }
            } else if (f2_make_rowslice_td(td, 0u, M, &td_g, &off_g) &&
                f2_make_rowslice_td(td, M,  M, &td_u, &off_u)) {
                const size_t a_half_b = (size_t)M * up_lr->svd_rank * sizeof(uint16_t);
                /* DSP gate || CPU Z = mod_b @ B_up^T */
                f2_ovl_proj_b_args_t pb = { &d->svd_scr, mod_b, b_h, cnt, H, up_lr->svd_rank, up_lr->svd_qtype };
                if (has_svd && b_h) f2_ovl_start(&d->ovl, f2_ovl_proj_b_fn, &pb);
                rc = f2_t1_gemm_dispatch(d, &td_g, w_h + (size_t)off_g, w_va + off_g, s_va40,
                                         mod_b, va_modb, mlp_g, va_mlpg, cnt, M, io_pc);
                int orc = (has_svd && b_h) ? f2_ovl_wait(&d->ovl) : Q4_IMG_OK;
                if (rc == Q4_IMG_OK) rc = orc;
                if (rc != Q4_IMG_OK) break;

                /* DSP up || CPU mlp_g += Z @ A_gate^T */
                f2_ovl_acc_a_args_t aa = {
                    &d->svd_scr, a_h, mlp_g, cnt, M, up_lr->svd_rank, M, up_lr->svd_qtype
                };
                if (has_svd && a_h) f2_ovl_start(&d->ovl, f2_ovl_acc_a_fn, &aa);
                rc = f2_t1_gemm_dispatch(d, &td_u, w_h + (size_t)off_u, w_va + off_u, s_va40,
                                         mod_b, va_modb, mlp_u, va_mlpu, cnt, M, io_pc);
                orc = (has_svd && a_h) ? f2_ovl_wait(&d->ovl) : Q4_IMG_OK;
                if (rc == Q4_IMG_OK) rc = orc;
                if (rc != Q4_IMG_OK) break;

                if (has_svd && a_h) {
                    rc = f2_svd_accum_a_with_scr(&d->svd_scr, a_h + a_half_b, mlp_u, NULL, NULL,
                                                 cnt, M, up_lr->svd_rank, M, 0u, up_lr->svd_qtype);
                    if (rc != Q4_IMG_OK) break;
                }
                f2_swiglu_mt(mlp_g, mlp_u, mlp_g, cnt, M, M, M, M);
            } else {
                /* Non-row-sliceable fallback: mlp_g + mlp_u form contiguous [cnt, 2M] */
                q4_img_tensor_desc_t btd = *td;
                btd.flags &= (uint8_t)~Q4_IMG_TFLAG_HAS_SVD_LOWRANK;
                rc = f2_t1_gemm_dispatch(d, &btd, w_h, w_va, s_va40,
                                         mod_b, va_modb, mlp_g, va_mlpg, cnt, 2u * M, io_pc);
                if (rc == Q4_IMG_OK && has_svd && a_h && b_h) {
                    rc = f2_svd_proj_b_with_scr(&d->svd_scr, mod_b, b_h, cnt, H, up_lr->svd_rank, up_lr->svd_qtype);
                    if (rc == Q4_IMG_OK) {
                        rc = f2_svd_accum_a_with_scr(&d->svd_scr, a_h, mlp_g, NULL, NULL,
                                                     cnt, 2u * M, up_lr->svd_rank, 2u * M, 0u, up_lr->svd_qtype);
                    }
                }
                if (rc != Q4_IMG_OK) break;
                /* Use q_all (free after attention!) or sequential non-overlapping SwiGLU into mlp_g:
                 * Since row t's output [t*M .. (t+1)*M) precedes row t's input [t*2M .. (t+1)*2M) for t>=1,
                 * run 1T sequential in-place or write via q_all? q_all is 18 MiB < 36 MiB; write
                 * sequentially across t (non-row-sliceable is rare fallback only!). */
                for (uint32_t t = 0u; t < cnt; t++) {
                    const float *gr = mlp_g + (size_t)t * 2u * M;
                    const float *ur = gr + M;
                    float       *orow = mlp_g + (size_t)t * M;
                    if (orow != gr) memmove(orow, gr, (size_t)M * sizeof(float));
                    q4_arm64_silu_f32(orow, M);
                    for (uint32_t i = 0u; i < M; i++) orow[i] *= ur[i];
                }
            }
        }

        /* 3. MLP down GEMM || Z = mlp_g @ B_dn^T, then fused x_io += gate2 * (mod_b + Z @ A_dn^T) */
        q4_img_fastrpc_sync_dmabuf_write(scr_fd);
        {
            const q4_img_tensor_desc_t *td = &d->file->tensors[dn_lr->idx];
            q4_img_tensor_desc_t btd = *td;
            btd.flags &= (uint8_t)~Q4_IMG_TFLAG_HAS_SVD_LOWRANK;
            const uint64_t rel_w = td->file_offset - db->span_off;
            const bool     has_svd = dn_lr->has_svd;
            const uint8_t *a_h   = has_svd ? (s_host + (size_t)(d->file->tensors[dn_lr->svd_a_idx].file_offset - db->span_off)) : NULL;
            const uint8_t *b_h   = has_svd ? (s_host + (size_t)(d->file->tensors[dn_lr->svd_b_idx].file_offset - db->span_off)) : NULL;
            f2_ovl_proj_b_args_t pb = { &d->svd_scr, mlp_g, b_h, cnt, M, dn_lr->svd_rank, dn_lr->svd_qtype };
            if (has_svd && b_h) f2_ovl_start(&d->ovl, f2_ovl_proj_b_fn, &pb);
            rc = f2_t1_gemm_dispatch(d, &btd, s_host + (size_t)rel_w, s_va + rel_w, s_va40,
                                     mlp_g, va_mlpg, mod_b, va_modb, cnt, H, io_pc);
            int orc = (has_svd && b_h) ? f2_ovl_wait(&d->ovl) : Q4_IMG_OK;
            if (rc == Q4_IMG_OK) rc = orc;
            if (rc != Q4_IMG_OK) break;

            if (has_svd && a_h) {
                rc = f2_svd_accum_a_with_scr(&d->svd_scr, a_h, mod_b, mod_s + 5u * H, x_io,
                                             cnt, H, dn_lr->svd_rank, H, H, dn_lr->svd_qtype);
            } else {
                f2_gate_res_add_mt(x_io, mod_b, mod_s + 5u * H, cnt, H);
            }
        }
    }

    return rc;
}

static int f2_run_single_block_t1_svd(q4_img_flux2_dit_t *d, const flux2_sgl_idx_t *sb,
                                      const uint8_t *s_host, uint64_t s_va, bool s_va40,
                                      uint8_t *io_base, size_t off_x,
                                      uint8_t *scr_base, uint64_t scr_va, int32_t scr_fd,
                                      uint32_t n_tot,
                                      const float *mod_sgl,
                                      const float *cos_tab, const float *sin_tab,
                                      float norm_eps, uint64_t *io_pc) {
    const uint32_t H = FLUX2_DIT_DIM, M = FLUX2_DIT_MLP_DIM;
    const uint32_t lin2_k = H + M;

    const q4_img_tensor_desc_t *td1 = &d->file->tensors[sb->linear1.idx];
    const q4_img_tensor_desc_t *td2 = &d->file->tensors[sb->linear2.idx];
    q4_img_tensor_desc_t td_q, td_k, td_v, td_g, td_u;
    uint64_t off_q = 0ULL, off_k = 0ULL, off_v = 0ULL, off_g = 0ULL, off_u = 0ULL;
    if (!f2_make_rowslice_td(td1, 0u * H,           H, &td_q, &off_q) ||
        !f2_make_rowslice_td(td1, 1u * H,           H, &td_k, &off_k) ||
        !f2_make_rowslice_td(td1, 2u * H,           H, &td_v, &off_v) ||
        !f2_make_rowslice_td(td1, 3u * H,           M, &td_g, &off_g) ||
        !f2_make_rowslice_td(td1, 3u * H + M,       M, &td_u, &off_u)) {
        return Q4_IMG_ERR_DSP; /* caller routes to host fallback */
    }

    /* Disjoint 4096B-aligned T1 sub-buffers inside scr_base (198.02 MiB @ 512^2 <= 228 MiB):
     *   cat_in carries +H float tail pad so DSP clean(cat_in+H, n_tot*lin2_k*4) stays in bounds! */
    const size_t sz_nh   = f2_align_up((size_t)n_tot * H * sizeof(float), 4096u);
    const size_t sz_cat  = f2_align_up(((size_t)n_tot * lin2_k + H) * sizeof(float), 4096u);
    const size_t o_q     = 0u;
    const size_t o_k     = o_q   + sz_nh;
    const size_t o_v     = o_k   + sz_nh;
    const size_t o_o     = o_v   + sz_nh; /* holds x_mod (Steps 0..5), o_buf (Step 6..7), lin2_out (Step 8) */
    const size_t o_cat   = o_o   + sz_nh;
    const size_t o_mlpu  = o_cat + sz_cat;

    float *x_all  = (float *)(io_base + off_x);
    float *q_buf  = (float *)(scr_base + o_q);
    float *k_buf  = (float *)(scr_base + o_k);
    float *v_buf  = (float *)(scr_base + o_v);
    float *o_buf  = (float *)(scr_base + o_o);
    float *cat_in = (float *)(scr_base + o_cat);
    float *mlp_u  = (float *)(scr_base + o_mlpu);

    const uint64_t va_q    = scr_va + o_q;
    const uint64_t va_k    = scr_va + o_k;
    const uint64_t va_v    = scr_va + o_v;
    const uint64_t va_o    = scr_va + o_o;
    const uint64_t va_cat  = scr_va + o_cat;
    const uint64_t va_gate = va_cat + (uint64_t)((size_t)H * sizeof(float));
    const uint64_t va_mlpu = scr_va + o_mlpu;

    float qn[128], kn[128];
    f2_unpack_norm(d->file, sb->span_off, s_host, sb->q_norm, qn);
    f2_unpack_norm(d->file, sb->span_off, s_host, sb->k_norm, kn);

    const uint64_t rel_w1 = td1->file_offset - sb->span_off;
    const uint8_t *w1_h   = s_host + (size_t)rel_w1;
    const uint64_t w1_va  = s_va + rel_w1;
    const bool     has_svd1 = sb->linear1.has_svd;
    const uint8_t *a1_h     = has_svd1 ? (s_host + (size_t)(d->file->tensors[sb->linear1.svd_a_idx].file_offset - sb->span_off)) : NULL;
    const uint8_t *b1_h     = has_svd1 ? (s_host + (size_t)(d->file->tensors[sb->linear1.svd_b_idx].file_offset - sb->span_off)) : NULL;
    const uint32_t r1       = sb->linear1.svd_rank;
    const uint16_t qt1      = sb->linear1.svd_qtype;
    const size_t   a1_hb    = (size_t)H * r1 * sizeof(uint16_t);
    const size_t   a1_mb    = (size_t)M * r1 * sizeof(uint16_t);

    f2_ovl_ensure(&d->ovl);

    /* Step 0: 8T NEON AdaLN into o_buf (x_mod), sync T1 scr write */
    f2_adaln_mod_mt(x_all, mod_sgl + 0u * H, mod_sgl + 1u * H, o_buf, n_tot, H, norm_eps);
    q4_img_fastrpc_sync_dmabuf_write(scr_fd);

    /* Step 1: DSP q_buf = W_q @ x_mod || CPU Z1 = x_mod @ B_lin1^T */
    f2_ovl_proj_b_args_t pb1 = { &d->svd_scr, o_buf, b1_h, n_tot, H, r1, qt1 };
    if (has_svd1 && b1_h) f2_ovl_start(&d->ovl, f2_ovl_proj_b_fn, &pb1);
    int rc = f2_t1_gemm_dispatch(d, &td_q, w1_h + (size_t)off_q, w1_va + off_q, s_va40,
                                 o_buf, va_o, q_buf, va_q, n_tot, H, io_pc);
    int orc = (has_svd1 && b1_h) ? f2_ovl_wait(&d->ovl) : Q4_IMG_OK;
    if (rc == Q4_IMG_OK) rc = orc;
    if (rc != Q4_IMG_OK) return rc;

    /* Step 2: DSP k_buf = W_k @ x_mod || CPU q_buf += Z1 @ A_q^T + QK-RMSNorm + mRoPE */
    f2_ovl_qk_post_args_t qp = {
        &d->svd_scr, (has_svd1 && a1_h) ? a1_h : NULL, q_buf, qn, cos_tab, sin_tab,
        n_tot, H, r1, qt1, norm_eps
    };
    f2_ovl_start(&d->ovl, f2_ovl_qk_post_fn, &qp);
    rc = f2_t1_gemm_dispatch(d, &td_k, w1_h + (size_t)off_k, w1_va + off_k, s_va40,
                             o_buf, va_o, k_buf, va_k, n_tot, H, io_pc);
    orc = f2_ovl_wait(&d->ovl);
    if (rc == Q4_IMG_OK) rc = orc;
    if (rc != Q4_IMG_OK) return rc;

    /* Step 3: DSP v_buf = W_v @ x_mod || CPU k_buf += Z1 @ A_k^T + QK-RMSNorm + mRoPE */
    f2_ovl_qk_post_args_t kp = {
        &d->svd_scr, (has_svd1 && a1_h) ? (a1_h + a1_hb) : NULL, k_buf, kn, cos_tab, sin_tab,
        n_tot, H, r1, qt1, norm_eps
    };
    f2_ovl_start(&d->ovl, f2_ovl_qk_post_fn, &kp);
    rc = f2_t1_gemm_dispatch(d, &td_v, w1_h + (size_t)off_v, w1_va + off_v, s_va40,
                             o_buf, va_o, v_buf, va_v, n_tot, H, io_pc);
    orc = f2_ovl_wait(&d->ovl);
    if (rc == Q4_IMG_OK) rc = orc;
    if (rc != Q4_IMG_OK) return rc;

    /* Step 4: DSP cat_in[:, H:] = W_gate @ x_mod (y_stride=H+M) || CPU v_buf += Z1 @ A_v^T */
    f2_ovl_acc_a_args_t av = {
        &d->svd_scr, (has_svd1 && a1_h) ? (a1_h + 2u * a1_hb) : NULL, v_buf, n_tot, H, r1, H, qt1
    };
    if (has_svd1 && a1_h) f2_ovl_start(&d->ovl, f2_ovl_acc_a_fn, &av);
    rc = f2_t1_gemm_dispatch(d, &td_g, w1_h + (size_t)off_g, w1_va + off_g, s_va40,
                             o_buf, va_o, cat_in + H, va_gate, n_tot, lin2_k, io_pc);
    orc = (has_svd1 && a1_h) ? f2_ovl_wait(&d->ovl) : Q4_IMG_OK;
    if (rc == Q4_IMG_OK) rc = orc;
    if (rc != Q4_IMG_OK) return rc;

    /* Step 5: DSP mlp_u = W_up @ x_mod || CPU cat_in[:, H:] += Z1 @ A_gate^T */
    f2_ovl_acc_a_args_t ag = {
        &d->svd_scr, (has_svd1 && a1_h) ? (a1_h + 3u * a1_hb) : NULL, cat_in + H, n_tot, M, r1, lin2_k, qt1
    };
    if (has_svd1 && a1_h) f2_ovl_start(&d->ovl, f2_ovl_acc_a_fn, &ag);
    rc = f2_t1_gemm_dispatch(d, &td_u, w1_h + (size_t)off_u, w1_va + off_u, s_va40,
                             o_buf, va_o, mlp_u, va_mlpu, n_tot, M, io_pc);
    orc = (has_svd1 && a1_h) ? f2_ovl_wait(&d->ovl) : Q4_IMG_OK;
    if (rc == Q4_IMG_OK) rc = orc;
    if (rc != Q4_IMG_OK) return rc;

    /* Quiet barrier: flush CPU-updated q_buf, k_buf, v_buf before DSP Attention */
    q4_img_fastrpc_sync_dmabuf_write(scr_fd);

    /* Step 6: DSP o_buf = SageInt8Attn(q, k, v) || CPU (mlp_u += Z1 @ A_up^T) + SwiGLU(cat_in[:, H:], mlp_u) */
    f2_ovl_up_swiglu_args_t us = {
        &d->svd_scr, (has_svd1 && a1_h) ? (a1_h + 3u * a1_hb + a1_mb) : NULL, mlp_u, cat_in + H,
        n_tot, M, lin2_k, r1, qt1
    };
    f2_ovl_start(&d->ovl, f2_ovl_up_swiglu_fn, &us);
    rc = f2_t1_attn_dispatch(d, q_buf, va_q, k_buf, va_k, v_buf, va_v, o_buf, va_o, n_tot, io_pc);
    orc = f2_ovl_wait(&d->ovl);
    if (rc == Q4_IMG_OK) rc = orc;
    if (rc != Q4_IMG_OK) return rc;

    /* Step 7: 8T copy o_buf -> cat_in[:, 0:H], sync T1 scr write */
    f2_copy_rows_mt(cat_in, lin2_k, o_buf, H, n_tot, H);
    q4_img_fastrpc_sync_dmabuf_write(scr_fd);

    /* Step 8: DSP o_buf = W_lin2 @ cat_in (full M=n_tot, 1.0x weight read!) || CPU Z2 = cat_in @ B_lin2^T */
    q4_img_tensor_desc_t btd2 = *td2;
    btd2.flags &= (uint8_t)~Q4_IMG_TFLAG_HAS_SVD_LOWRANK;
    const uint64_t rel_w2   = td2->file_offset - sb->span_off;
    const bool     has_svd2 = sb->linear2.has_svd;
    const uint8_t *a2_h     = has_svd2 ? (s_host + (size_t)(d->file->tensors[sb->linear2.svd_a_idx].file_offset - sb->span_off)) : NULL;
    const uint8_t *b2_h     = has_svd2 ? (s_host + (size_t)(d->file->tensors[sb->linear2.svd_b_idx].file_offset - sb->span_off)) : NULL;
    f2_ovl_proj_b_args_t pb2 = { &d->svd_scr, cat_in, b2_h, n_tot, lin2_k, sb->linear2.svd_rank, sb->linear2.svd_qtype };
    if (has_svd2 && b2_h) f2_ovl_start(&d->ovl, f2_ovl_proj_b_fn, &pb2);
    rc = f2_t1_gemm_dispatch(d, &btd2, s_host + (size_t)rel_w2, s_va + rel_w2, s_va40,
                             cat_in, va_cat, o_buf, va_o, n_tot, H, io_pc);
    orc = (has_svd2 && b2_h) ? f2_ovl_wait(&d->ovl) : Q4_IMG_OK;
    if (rc == Q4_IMG_OK) rc = orc;
    if (rc != Q4_IMG_OK) return rc;

    /* Step 9: Fused single-pass x_all += gate * (o_buf + Z2 @ A_lin2^T) (-37.7 MiB DRAM!) */
    if (has_svd2 && a2_h) {
        rc = f2_svd_accum_a_with_scr(&d->svd_scr, a2_h, o_buf, mod_sgl + 2u * H, x_all,
                                     n_tot, H, sb->linear2.svd_rank, H, H, sb->linear2.svd_qtype);
    } else {
        f2_gate_res_add_mt(x_all, o_buf, mod_sgl + 2u * H, n_tot, H);
    }
    return rc;
}

/* =========================================================================
 * 5e. Host/CPU-Fallback Blocks (Persistent Arena, Row-Sliced, 8T NEON, Sage INT8)
 * ========================================================================= */

static int f2_linear_chunked(q4_img_flux2_dit_t *d,
                             const flux2_lin_ref_t *lr,
                             uint64_t span_off,
                             const uint8_t *s_host,
                             uint64_t s_va,
                             bool s_va40,
                             const float *X,
                             float *Y,
                             uint32_t M,
                             uint32_t y_stride,
                             uint64_t *io_pc) {
    const q4_img_tensor_desc_t *td = &d->file->tensors[lr->idx];
    const uint64_t rel_w  = td->file_offset - span_off;
    const uint8_t *w_host = s_host + (size_t)rel_w;
    const uint64_t w_va   = s_va ? (s_va + rel_w) : 0ULL;
    const uint32_t N = td->dims[0], K = td->dims[1];
    const uint32_t chunk = (d->rpc && w_va != 0ULL) ? ((N >= 18432u) ? 512u : 1024u) : M;

    q4_img_tensor_desc_t base_td = *td;
    const uint8_t *a_host = NULL;
    const uint8_t *b_host = NULL;
    if (lr->has_svd) {
        base_td.flags &= (uint8_t)~Q4_IMG_TFLAG_HAS_SVD_LOWRANK;
        const q4_img_tensor_desc_t *ta = &d->file->tensors[lr->svd_a_idx];
        const q4_img_tensor_desc_t *tb = &d->file->tensors[lr->svd_b_idx];
        a_host = s_host + (size_t)(ta->file_offset - span_off);
        b_host = s_host + (size_t)(tb->file_offset - span_off);
    }

    for (uint32_t m0 = 0u; m0 < M; m0 += chunk) {
        const uint32_t mc = (m0 + chunk <= M) ? chunk : (M - m0);
        const float *xc = X + (size_t)m0 * K;
        float       *yc = Y + (size_t)m0 * y_stride;
        int rc = q4_img_linear_q(d->rpc, &base_td, w_host, w_va, s_va40, NULL,
                                 xc, yc, mc, y_stride, false, io_pc);
        if (rc != Q4_IMG_OK) return rc;
        if (lr->has_svd) {
            rc = f2_svd_proj_b_with_scr(&d->svd_scr, xc, b_host, mc, K, lr->svd_rank, lr->svd_qtype);
            if (rc == Q4_IMG_OK) {
                rc = f2_svd_accum_a_with_scr(&d->svd_scr, a_host, yc, NULL, NULL,
                                             mc, N, lr->svd_rank, y_stride, 0u, lr->svd_qtype);
            }
            if (rc != Q4_IMG_OK) return rc;
        }
    }
    return Q4_IMG_OK;
}

static int f2_run_double_block_fallback(q4_img_flux2_dit_t *d, const flux2_dbl_idx_t *db,
                                        const uint8_t *s_host, uint64_t s_va, bool s_va40,
                                        float *txt, uint32_t n_txt,
                                        float *img, uint32_t n_img,
                                        const float *mod_txt, const float *mod_img,
                                        const float *cos_tab, const float *sin_tab,
                                        float norm_eps, uint64_t *io_pc) {
    const uint32_t H = FLUX2_DIT_DIM, M = FLUX2_DIT_MLP_DIM;
    const uint32_t n_tot = n_txt + n_img;
    const uint32_t max_t = (n_img > n_txt) ? n_img : n_txt;

    const size_t sz_nh = f2_align_up((size_t)n_tot * H * sizeof(float), 4096u);
    const size_t sz_mh = f2_align_up((size_t)max_t * H * sizeof(float), 4096u);
    const size_t sz_mm = f2_align_up((size_t)max_t * M * sizeof(float), 4096u);
    const size_t need  = 4u * sz_nh + sz_mh + 3u * sz_mm; /* q,k,v,o + mod_b + mlp_up(2M) + mlp_act(M) */
    int rc = f2_ensure_cpu_arena(&d->cpu_arena, need);
    if (rc != Q4_IMG_OK) return rc;

    uint8_t *ab    = (uint8_t *)d->cpu_arena.buf;
    float *q_all   = (float *)(ab + 0u * sz_nh);
    float *k_all   = (float *)(ab + 1u * sz_nh);
    float *v_all   = (float *)(ab + 2u * sz_nh);
    float *o_all   = (float *)(ab + 3u * sz_nh);
    float *mod_buf = (float *)(ab + 4u * sz_nh);
    float *mlp_up  = (float *)(ab + 4u * sz_nh + sz_mh); /* also reused as qkv_tmp (3H <= 2M)! */
    float *mlp_act = (float *)(ab + 4u * sz_nh + sz_mh + 2u * sz_mm);

    float tqn[128], tkn[128], iqn[128], ikn[128];
    f2_unpack_norm(d->file, db->span_off, s_host, db->txt_q_norm, tqn);
    f2_unpack_norm(d->file, db->span_off, s_host, db->txt_k_norm, tkn);
    f2_unpack_norm(d->file, db->span_off, s_host, db->img_q_norm, iqn);
    f2_unpack_norm(d->file, db->span_off, s_host, db->img_k_norm, ikn);

    /* 1. Text stream QKV -> [0..n_txt-1] */
    f2_adaln_mod_mt(txt, mod_txt + 0u * H, mod_txt + 1u * H, mod_buf, n_txt, H, norm_eps);
    rc = f2_linear_chunked(d, &db->txt_qkv, db->span_off, s_host, s_va, s_va40,
                           mod_buf, mlp_up, n_txt, 3u * H, io_pc);
    if (rc == Q4_IMG_OK) {
        f2_copy_rows_mt(q_all, H, mlp_up + 0u * H, 3u * H, n_txt, H);
        f2_copy_rows_mt(k_all, H, mlp_up + 1u * H, 3u * H, n_txt, H);
        f2_copy_rows_mt(v_all, H, mlp_up + 2u * H, 3u * H, n_txt, H);
        q4_img_rmsnorm_rows(q_all, tqn, q_all, n_txt * FLUX2_DIT_HEADS, FLUX2_DIT_HEAD_DIM, norm_eps);
        q4_img_rmsnorm_rows(k_all, tkn, k_all, n_txt * FLUX2_DIT_HEADS, FLUX2_DIT_HEAD_DIM, norm_eps);
    }

    /* 2. Image stream QKV -> [n_txt..n_tot-1] */
    if (rc == Q4_IMG_OK) {
        f2_adaln_mod_mt(img, mod_img + 0u * H, mod_img + 1u * H, mod_buf, n_img, H, norm_eps);
        rc = f2_linear_chunked(d, &db->img_qkv, db->span_off, s_host, s_va, s_va40,
                               mod_buf, mlp_up, n_img, 3u * H, io_pc);
    }
    if (rc == Q4_IMG_OK) {
        float *qi = q_all + (size_t)n_txt * H;
        float *ki = k_all + (size_t)n_txt * H;
        float *vi = v_all + (size_t)n_txt * H;
        f2_copy_rows_mt(qi, H, mlp_up + 0u * H, 3u * H, n_img, H);
        f2_copy_rows_mt(ki, H, mlp_up + 1u * H, 3u * H, n_img, H);
        f2_copy_rows_mt(vi, H, mlp_up + 2u * H, 3u * H, n_img, H);
        q4_img_rmsnorm_rows(qi, iqn, qi, n_img * FLUX2_DIT_HEADS, FLUX2_DIT_HEAD_DIM, norm_eps);
        q4_img_rmsnorm_rows(ki, ikn, ki, n_img * FLUX2_DIT_HEADS, FLUX2_DIT_HEAD_DIM, norm_eps);

        /* 3. Joint 4D interleaved mRoPE (8T NEON) + Joint Bidirectional Sage INT8 Attention */
        q4_img_apply_rope_interleaved(q_all, cos_tab, sin_tab, n_tot, FLUX2_DIT_HEADS, FLUX2_DIT_HEAD_DIM);
        q4_img_apply_rope_interleaved(k_all, cos_tab, sin_tab, n_tot, FLUX2_DIT_HEADS, FLUX2_DIT_HEAD_DIM);
        rc = q4_img_gqa_attention(d->rpc, q_all, k_all, v_all, o_all, NULL,
                                  n_tot, n_tot, FLUX2_DIT_HEADS, FLUX2_DIT_HEADS,
                                  FLUX2_DIT_HEAD_DIM, false, true, io_pc);
    }

    /* 4. Text output proj + gate1 + SwiGLU MLP + gate2 */
    if (rc == Q4_IMG_OK) {
        rc = f2_linear_chunked(d, &db->txt_proj, db->span_off, s_host, s_va, s_va40,
                               o_all, mod_buf, n_txt, H, io_pc);
    }
    if (rc == Q4_IMG_OK) {
        f2_gate_res_add_mt(txt, mod_buf, mod_txt + 2u * H, n_txt, H);
        f2_adaln_mod_mt(txt, mod_txt + 3u * H, mod_txt + 4u * H, mod_buf, n_txt, H, norm_eps);
        const q4_img_tensor_desc_t *td_tu = &d->file->tensors[db->txt_mlp_up.idx];
        if (f2_td_is_cv2_etn2(td_tu, M)) {
            const uint64_t rel_tu = td_tu->file_offset - db->span_off;
            rc = q4_img_cv2_etn2_swiglu_f32(d->rpc, td_tu, s_host + (size_t)rel_tu,
                                            s_va ? (s_va + rel_tu) : 0ULL, s_va40,
                                            mod_buf, mlp_act, n_txt, M, io_pc);
        } else {
            rc = f2_linear_chunked(d, &db->txt_mlp_up, db->span_off, s_host, s_va, s_va40,
                                   mod_buf, mlp_up, n_txt, 2u * M, io_pc);
            if (rc == Q4_IMG_OK) {
                f2_swiglu_mt(mlp_up, mlp_up + M, mlp_act, n_txt, M, 2u * M, 2u * M, M);
            }
        }
    }
    if (rc == Q4_IMG_OK) {
        rc = f2_linear_chunked(d, &db->txt_mlp_down, db->span_off, s_host, s_va, s_va40,
                               mlp_act, mod_buf, n_txt, H, io_pc);
    }
    if (rc == Q4_IMG_OK) {
        f2_gate_res_add_mt(txt, mod_buf, mod_txt + 5u * H, n_txt, H);
    }

    /* 5. Image output proj + gate1 + SwiGLU MLP + gate2 */
    if (rc == Q4_IMG_OK) {
        rc = f2_linear_chunked(d, &db->img_proj, db->span_off, s_host, s_va, s_va40,
                               o_all + (size_t)n_txt * H, mod_buf, n_img, H, io_pc);
    }
    if (rc == Q4_IMG_OK) {
        f2_gate_res_add_mt(img, mod_buf, mod_img + 2u * H, n_img, H);
        f2_adaln_mod_mt(img, mod_img + 3u * H, mod_img + 4u * H, mod_buf, n_img, H, norm_eps);
        const q4_img_tensor_desc_t *td_iu = &d->file->tensors[db->img_mlp_up.idx];
        if (f2_td_is_cv2_etn2(td_iu, M)) {
            const uint64_t rel_iu = td_iu->file_offset - db->span_off;
            rc = q4_img_cv2_etn2_swiglu_f32(d->rpc, td_iu, s_host + (size_t)rel_iu,
                                            s_va ? (s_va + rel_iu) : 0ULL, s_va40,
                                            mod_buf, mlp_act, n_img, M, io_pc);
        } else {
            rc = f2_linear_chunked(d, &db->img_mlp_up, db->span_off, s_host, s_va, s_va40,
                                   mod_buf, mlp_up, n_img, 2u * M, io_pc);
            if (rc == Q4_IMG_OK) {
                f2_swiglu_mt(mlp_up, mlp_up + M, mlp_act, n_img, M, 2u * M, 2u * M, M);
            }
        }
    }
    if (rc == Q4_IMG_OK) {
        rc = f2_linear_chunked(d, &db->img_mlp_down, db->span_off, s_host, s_va, s_va40,
                               mlp_act, mod_buf, n_img, H, io_pc);
    }
    if (rc == Q4_IMG_OK) {
        f2_gate_res_add_mt(img, mod_buf, mod_img + 5u * H, n_img, H);
    }

    return rc;
}

static int f2_run_single_block_fallback(q4_img_flux2_dit_t *d, const flux2_sgl_idx_t *sb,
                                        const uint8_t *s_host, uint64_t s_va, bool s_va40,
                                        float *x_all, uint32_t n_tot,
                                        const float *mod_sgl,
                                        const float *cos_tab, const float *sin_tab,
                                        float norm_eps, uint64_t *io_pc) {
    const uint32_t H = FLUX2_DIT_DIM, M = FLUX2_DIT_MLP_DIM;
    const uint32_t lin1_n = 3u * H + 2u * M;
    const uint32_t lin2_k = H + M;

    const q4_img_tensor_desc_t *td1 = &d->file->tensors[sb->linear1.idx];
    q4_img_tensor_desc_t td_q, td_k, td_v, td_g, td_u;
    uint64_t off_q = 0ULL, off_k = 0ULL, off_v = 0ULL, off_g = 0ULL, off_u = 0ULL;
    const bool can_slice = f2_make_rowslice_td(td1, 0u * H,     H, &td_q, &off_q) &&
                           f2_make_rowslice_td(td1, 1u * H,     H, &td_k, &off_k) &&
                           f2_make_rowslice_td(td1, 2u * H,     H, &td_v, &off_v) &&
                           f2_make_rowslice_td(td1, 3u * H,     M, &td_g, &off_g) &&
                           f2_make_rowslice_td(td1, 3u * H + M, M, &td_u, &off_u);

    const size_t sz_nh   = f2_align_up((size_t)n_tot * H * sizeof(float), 4096u);
    const size_t sz_cat  = f2_align_up((size_t)n_tot * lin2_k * sizeof(float), 4096u);
    const size_t sz_last = can_slice
                         ? f2_align_up((size_t)n_tot * M * sizeof(float), 4096u)
                         : f2_align_up((size_t)n_tot * lin1_n * sizeof(float), 4096u);
    const size_t need    = 4u * sz_nh + sz_cat + sz_last;
    int rc = f2_ensure_cpu_arena(&d->cpu_arena, need);
    if (rc != Q4_IMG_OK) return rc;

    uint8_t *ab   = (uint8_t *)d->cpu_arena.buf;
    float *q_buf  = (float *)(ab + 0u * sz_nh);
    float *k_buf  = (float *)(ab + 1u * sz_nh);
    float *v_buf  = (float *)(ab + 2u * sz_nh);
    float *o_buf  = (float *)(ab + 3u * sz_nh); /* holds x_mod, then attn o, then lin2_out */
    float *cat_in = (float *)(ab + 4u * sz_nh);
    float *aux    = (float *)(ab + 4u * sz_nh + sz_cat);

    float qn[128], kn[128];
    f2_unpack_norm(d->file, sb->span_off, s_host, sb->q_norm, qn);
    f2_unpack_norm(d->file, sb->span_off, s_host, sb->k_norm, kn);

    f2_adaln_mod_mt(x_all, mod_sgl + 0u * H, mod_sgl + 1u * H, o_buf, n_tot, H, norm_eps);

    if (can_slice) {
        const uint64_t rel_w1 = td1->file_offset - sb->span_off;
        const uint8_t *w1_h   = s_host + (size_t)rel_w1;
        const uint64_t w1_va  = s_va ? (s_va + rel_w1) : 0ULL;
        const bool     has_svd1 = sb->linear1.has_svd;
        const uint8_t *a1_h     = has_svd1 ? (s_host + (size_t)(d->file->tensors[sb->linear1.svd_a_idx].file_offset - sb->span_off)) : NULL;
        const uint8_t *b1_h     = has_svd1 ? (s_host + (size_t)(d->file->tensors[sb->linear1.svd_b_idx].file_offset - sb->span_off)) : NULL;
        const uint32_t r1       = sb->linear1.svd_rank;
        const uint16_t qt1      = sb->linear1.svd_qtype;
        const size_t   a1_hb    = (size_t)H * r1 * sizeof(uint16_t);
        const size_t   a1_mb    = (size_t)M * r1 * sizeof(uint16_t);

        if (has_svd1 && b1_h) {
            rc = f2_svd_proj_b_with_scr(&d->svd_scr, o_buf, b1_h, n_tot, H, r1, qt1);
        }
        if (rc == Q4_IMG_OK) {
            rc = q4_img_linear_q(d->rpc, &td_q, w1_h + (size_t)off_q, w1_va ? (w1_va + off_q) : 0ULL, s_va40,
                                 NULL, o_buf, q_buf, n_tot, H, false, io_pc);
            if (rc == Q4_IMG_OK && has_svd1 && a1_h) {
                rc = f2_svd_accum_a_with_scr(&d->svd_scr, a1_h, q_buf, NULL, NULL,
                                             n_tot, H, r1, H, 0u, qt1);
            }
        }
        if (rc == Q4_IMG_OK) {
            rc = q4_img_linear_q(d->rpc, &td_k, w1_h + (size_t)off_k, w1_va ? (w1_va + off_k) : 0ULL, s_va40,
                                 NULL, o_buf, k_buf, n_tot, H, false, io_pc);
            if (rc == Q4_IMG_OK && has_svd1 && a1_h) {
                rc = f2_svd_accum_a_with_scr(&d->svd_scr, a1_h + a1_hb, k_buf, NULL, NULL,
                                             n_tot, H, r1, H, 0u, qt1);
            }
        }
        if (rc == Q4_IMG_OK) {
            rc = q4_img_linear_q(d->rpc, &td_v, w1_h + (size_t)off_v, w1_va ? (w1_va + off_v) : 0ULL, s_va40,
                                 NULL, o_buf, v_buf, n_tot, H, false, io_pc);
            if (rc == Q4_IMG_OK && has_svd1 && a1_h) {
                rc = f2_svd_accum_a_with_scr(&d->svd_scr, a1_h + 2u * a1_hb, v_buf, NULL, NULL,
                                             n_tot, H, r1, H, 0u, qt1);
            }
        }
        if (rc == Q4_IMG_OK) {
            rc = q4_img_linear_q(d->rpc, &td_g, w1_h + (size_t)off_g, w1_va ? (w1_va + off_g) : 0ULL, s_va40,
                                 NULL, o_buf, cat_in + H, n_tot, lin2_k, false, io_pc);
            if (rc == Q4_IMG_OK && has_svd1 && a1_h) {
                rc = f2_svd_accum_a_with_scr(&d->svd_scr, a1_h + 3u * a1_hb, cat_in + H, NULL, NULL,
                                             n_tot, M, r1, lin2_k, 0u, qt1);
            }
        }
        if (rc == Q4_IMG_OK) {
            rc = q4_img_linear_q(d->rpc, &td_u, w1_h + (size_t)off_u, w1_va ? (w1_va + off_u) : 0ULL, s_va40,
                                 NULL, o_buf, aux, n_tot, M, false, io_pc);
            if (rc == Q4_IMG_OK && has_svd1 && a1_h) {
                rc = f2_svd_accum_a_with_scr(&d->svd_scr, a1_h + 3u * a1_hb + a1_mb, aux, NULL, NULL,
                                             n_tot, M, r1, M, 0u, qt1);
            }
        }
        if (rc == Q4_IMG_OK) {
            f2_swiglu_mt(cat_in + H, aux, cat_in + H, n_tot, M, lin2_k, M, lin2_k);
        }
    } else {
        rc = f2_linear_chunked(d, &sb->linear1, sb->span_off, s_host, s_va, s_va40,
                               o_buf, aux, n_tot, lin1_n, io_pc);
        if (rc == Q4_IMG_OK) {
            f2_copy_rows_mt(q_buf, H, aux + 0u * H, lin1_n, n_tot, H);
            f2_copy_rows_mt(k_buf, H, aux + 1u * H, lin1_n, n_tot, H);
            f2_copy_rows_mt(v_buf, H, aux + 2u * H, lin1_n, n_tot, H);
            f2_swiglu_mt(aux + 3u * H, aux + 3u * H + M, cat_in + H, n_tot, M, lin1_n, lin1_n, lin2_k);
        }
    }

    if (rc == Q4_IMG_OK) {
        q4_img_rmsnorm_rows(q_buf, qn, q_buf, n_tot * FLUX2_DIT_HEADS, FLUX2_DIT_HEAD_DIM, norm_eps);
        q4_img_rmsnorm_rows(k_buf, kn, k_buf, n_tot * FLUX2_DIT_HEADS, FLUX2_DIT_HEAD_DIM, norm_eps);
        q4_img_apply_rope_interleaved(q_buf, cos_tab, sin_tab, n_tot, FLUX2_DIT_HEADS, FLUX2_DIT_HEAD_DIM);
        q4_img_apply_rope_interleaved(k_buf, cos_tab, sin_tab, n_tot, FLUX2_DIT_HEADS, FLUX2_DIT_HEAD_DIM);
        rc = q4_img_gqa_attention(d->rpc, q_buf, k_buf, v_buf, o_buf, NULL,
                                  n_tot, n_tot, FLUX2_DIT_HEADS, FLUX2_DIT_HEADS,
                                  FLUX2_DIT_HEAD_DIM, false, true, io_pc);
    }
    if (rc == Q4_IMG_OK) {
        f2_copy_rows_mt(cat_in, lin2_k, o_buf, H, n_tot, H);
        if (sb->linear2.has_svd) {
            const q4_img_tensor_desc_t *td2 = &d->file->tensors[sb->linear2.idx];
            q4_img_tensor_desc_t btd2 = *td2;
            btd2.flags &= (uint8_t)~Q4_IMG_TFLAG_HAS_SVD_LOWRANK;
            const uint64_t rel_w2 = td2->file_offset - sb->span_off;
            const uint8_t *a2_h = s_host + (size_t)(d->file->tensors[sb->linear2.svd_a_idx].file_offset - sb->span_off);
            const uint8_t *b2_h = s_host + (size_t)(d->file->tensors[sb->linear2.svd_b_idx].file_offset - sb->span_off);
            rc = q4_img_linear_q(d->rpc, &btd2, s_host + (size_t)rel_w2,
                                 s_va ? (s_va + rel_w2) : 0ULL, s_va40,
                                 NULL, cat_in, o_buf, n_tot, H, false, io_pc);
            if (rc == Q4_IMG_OK) {
                rc = f2_svd_proj_b_with_scr(&d->svd_scr, cat_in, b2_h, n_tot, lin2_k,
                                            sb->linear2.svd_rank, sb->linear2.svd_qtype);
            }
            if (rc == Q4_IMG_OK) {
                rc = f2_svd_accum_a_with_scr(&d->svd_scr, a2_h, o_buf, mod_sgl + 2u * H, x_all,
                                             n_tot, H, sb->linear2.svd_rank, H, H, sb->linear2.svd_qtype);
            }
        } else {
            rc = f2_linear_chunked(d, &sb->linear2, sb->span_off, s_host, s_va, s_va40,
                                   cat_in, o_buf, n_tot, H, io_pc);
            if (rc == Q4_IMG_OK) {
                f2_gate_res_add_mt(x_all, o_buf, mod_sgl + 2u * H, n_tot, H);
            }
        }
    }

    return rc;
}

/* =========================================================================
 * 6. Full Single Denoising Step v_pred (5 Double + 20 Single + Final Head)
 * ========================================================================= */

typedef enum f2_blk_io_mode {
    F2_IO_NONE = 0,
    F2_IO_DMA_EXISTING, /* Reading into already-mapped dma_cache[cid] (e.g. Block 0!) */
    F2_IO_DMA_ALLOC,    /* Background alloc_host_dmabuf + O_DIRECT; main thread maps! */
    F2_IO_PING          /* Reading/copying into ping[slot] */
} f2_blk_io_mode_t;

static int f2_start_block_prefetch(q4_img_flux2_dit_t *d,
                                   uint32_t blk_idx,
                                   uint32_t ping_slot,
                                   bool can_dma_cache,
                                   bool allow_bg_alloc,
                                   f2_blk_io_mode_t *out_mode) {
    *out_mode = F2_IO_NONE;
    const bool     is_dbl = (blk_idx < FLUX2_DIT_N_DOUBLE);
    const uint64_t off    = is_dbl ? d->dbl[blk_idx].span_off   : d->sgl[blk_idx - FLUX2_DIT_N_DOUBLE].span_off;
    const size_t   bytes  = is_dbl ? d->dbl[blk_idx].span_bytes : d->sgl[blk_idx - FLUX2_DIT_N_DOUBLE].span_bytes;
    const int32_t  cid    = is_dbl ? d->dbl[blk_idx].cache_id   : d->sgl[blk_idx - FLUX2_DIT_N_DOUBLE].cache_id;

    /* Fast path (Steps 1..3): already resident & mapped in dma_cache[cid] -> 0.000 ms IO! */
    if (d->dma_cache_loaded[cid] && d->dma_cache[cid].host && d->dma_cache[cid].mapped) {
        return Q4_IMG_OK;
    }

    /* Already-mapped dma_cache[cid] (e.g. dma_cache[0] pre-allocated by prepare_caption) */
    if (d->dma_cache[cid].host && d->dma_cache[cid].mapped && d->dma_cache[cid].cap >= bytes) {
        int rc = f2_io_start(&d->io, d->file, off, bytes,
                             d->dma_cache[cid].host, d->dma_cache[cid].fd, NULL, NULL);
        if (rc == Q4_IMG_OK) *out_mode = F2_IO_DMA_EXISTING;
        return rc;
    }

    /* Direct dma40 background alloc + O_DIRECT (100% overlapped behind DSP compute!) */
    if (can_dma_cache && allow_bg_alloc && f2_can_alloc_dma_slot(d, cid, bytes)) {
        int rc = f2_io_start_alloc_dmabuf(&d->io, d->rpc, d->file, off, bytes);
        if (rc == Q4_IMG_OK) *out_mode = F2_IO_DMA_ALLOC;
        return rc;
    }

    /* Fallback: lazy ping[slot] + optional anonymous mmap RAM cache */
    int rc = f2_slab_ensure(d, &d->ping[ping_slot], d->max_span_bytes);
    if (rc != Q4_IMG_OK) return rc;
    f2_maybe_alloc_ram_cache(d, cid, bytes);
    f2_update_peak_staging(d);
    flux2_ram_slot_t *rs = &d->ram_cache[cid];
    const void *rsrc  = rs->loaded ? rs->ptr : NULL;
    void       *rfill = (!rs->loaded && rs->ptr) ? rs->ptr : NULL;
    rc = f2_io_start(&d->io, d->file, off, bytes,
                     d->ping[ping_slot].host, d->ping[ping_slot].fd, rsrc, rfill);
    if (rc == Q4_IMG_OK) *out_mode = F2_IO_PING;
    return rc;
}

int q4_img_flux2_dit_step_vpred(q4_img_flux2_dit_t *d,
                                const float *latents_128_chw,
                                uint32_t h_lat,
                                uint32_t w_lat,
                                float sigma,
                                float *out_vpred_128_chw,
                                uint64_t *io_pcycles) {
    if (!d || !latents_128_chw || !out_vpred_128_chw || h_lat == 0u || w_lat == 0u || !d->txt_proj) {
        return Q4_IMG_ERR_ARG;
    }

    const uint64_t tg0 = q4_img_now_ns();
    const uint32_t H = FLUX2_DIT_DIM, M = FLUX2_DIT_MLP_DIM;
    const uint32_t n_txt        = d->n_txt;
    const uint32_t n_img_target = h_lat * w_lat;
    uint32_t n_img_all = n_img_target;
    for (uint32_t r = 0u; r < d->n_refs; r++) n_img_all += d->refs[r].h * d->refs[r].w;
    const uint32_t n_tot = n_txt + n_img_all;

    q4_img_dsp_caps_t caps;
    memset(&caps, 0, sizeof(caps));
    if (d->rpc) q4_img_fastrpc_get_caps(d->rpc, &caps);
    const bool can_dma_cache = (d->rpc && caps.dsp_active && caps.dma40_supported && d->cache_budget_mb >= 0);

    /* Pre-map 2-4 persistent dma40 arenas ONCE before Step 0 (eliminates 25 per-block
     * main-thread fastrpc_mmap + map_fd_va stalls; 0.000 ms UFS IO on warm gen #2+!). */
    f2_ensure_premapped_arenas(d, can_dma_cache);

    /* Step 0 Mega-Overlap: if dma_cache[0] was pre-mapped by prepare_caption or arena pool,
     * kick off Block 0 O_DIRECT read RIGHT NOW so it overlaps behind T1 alloc + img_in! */
    f2_blk_io_mode_t cur_io_mode = F2_IO_NONE;
    bool blk0_started = false;
    int  rc = Q4_IMG_OK;
    if (d->dma_cache_loaded[0] && d->dma_cache[0].host && d->dma_cache[0].mapped) {
        blk0_started = true;
        cur_io_mode  = F2_IO_NONE;
    } else if (d->dma_cache[0].host && d->dma_cache[0].mapped &&
               d->dma_cache[0].cap >= d->dbl[0].span_bytes) {
        rc = f2_start_block_prefetch(d, 0u, 0u, can_dma_cache, false, &cur_io_mode);
        if (rc != Q4_IMG_OK) return rc;
        blk0_started = true;
    }

    /* 1. Lookup precomputed global modulations (0.000 ms!) or stream fallback */
    float *mod_tmp = NULL;
    const float *mod_img = NULL, *mod_txt = NULL, *mod_sgl = NULL, *mod_out = NULL;
    for (uint32_t s = 0u; s < d->pre_n_steps; s++) {
        if (fabsf(d->pre_sigmas[s] - sigma) <= 1e-6f) {
            const float *base = d->pre_mods + (size_t)s * FLUX2_DIT_MOD_FLOATS;
            mod_img = base +  0u * H;
            mod_txt = base +  6u * H;
            mod_sgl = base + 12u * H;
            mod_out = base + 15u * H;
            break;
        }
    }
    if (!mod_img) {
        float temb_silu[FLUX2_DIT_DIM];
        rc = f2_compute_temb_silu(d, sigma, temb_silu);
        if (rc == Q4_IMG_OK) {
            mod_tmp = (float *)malloc((size_t)FLUX2_DIT_MOD_FLOATS * sizeof(float));
            if (!mod_tmp) rc = Q4_IMG_ERR_OOM;
        }
        if (rc == Q4_IMG_OK) rc = f2_bf16_matvec_stream(d->file, d->idx_mod_img,     temb_silu, mod_tmp +  0u * H);
        if (rc == Q4_IMG_OK) rc = f2_bf16_matvec_stream(d->file, d->idx_mod_txt,     temb_silu, mod_tmp +  6u * H);
        if (rc == Q4_IMG_OK) rc = f2_bf16_matvec_stream(d->file, d->idx_mod_sgl,     temb_silu, mod_tmp + 12u * H);
        if (rc == Q4_IMG_OK) rc = f2_bf16_matvec_stream(d->file, d->idx_final_adaln, temb_silu, mod_tmp + 15u * H);
        if (rc != Q4_IMG_OK) {
            if (cur_io_mode != F2_IO_NONE) (void)f2_io_wait_ex(&d->io, NULL, NULL, NULL, NULL);
            free(mod_tmp);
            return rc;
        }
        mod_img = mod_tmp +  0u * H;
        mod_txt = mod_tmp +  6u * H;
        mod_sgl = mod_tmp + 12u * H;
        mod_out = mod_tmp + 15u * H;
    }

    /* 2. Cached 4D interleaved mRoPE table (built ONCE per resolution/refs!) */
    const double theta = (d->file->hdr.rope_theta > 10.0f) ? (double)d->file->hdr.rope_theta : FLUX2_DIT_ROPE_THETA;
    const float  eps   = (d->file->hdr.norm_eps   > 0.0f)  ? d->file->hdr.norm_eps           : FLUX2_DIT_NORM_EPS;
    if (!d->rope_cos || !d->rope_sin ||
        d->rope_n_txt != n_txt || d->rope_h_lat != h_lat || d->rope_w_lat != w_lat ||
        d->rope_n_refs != d->n_refs || d->rope_n_tot != n_tot) {
        float *nc = (float *)malloc((size_t)n_tot * 64u * sizeof(float));
        float *ns = (float *)malloc((size_t)n_tot * 64u * sizeof(float));
        if (!nc || !ns) {
            free(nc); free(ns); free(mod_tmp);
            if (cur_io_mode != F2_IO_NONE) (void)f2_io_wait_ex(&d->io, NULL, NULL, NULL, NULL);
            return Q4_IMG_ERR_OOM;
        }
        f2_build_4d_mrope(n_txt, h_lat, w_lat, d->refs, d->n_refs, theta, nc, ns);
        free(d->rope_cos); free(d->rope_sin);
        d->rope_cos       = nc;
        d->rope_sin       = ns;
        d->rope_n_txt     = n_txt;
        d->rope_h_lat     = h_lat;
        d->rope_w_lat     = w_lat;
        d->rope_n_refs    = d->n_refs;
        d->rope_n_tot     = n_tot;
        d->rope_t1_synced = false;
    }
    const float *cos_tab = d->rope_cos;
    const float *sin_tab = d->rope_sin;

    /* 3. Split 32-bit T1 workspaces: dsp_t1_io_buf (~20 MiB, CPU<->DSP IO) vs
     *    dsp_t1_scr_buf (~228 MiB, DSP-private scratch, ZERO host DMA-BUF sync!).
     *    Cuts host cache-sync span by 12.3x even on non-coherent devices (0-ULP)! */
    bool use_fused_dsp = false;
    size_t off_x = 0u, off_mi = 0u, off_mt = 0u, off_ms = 0u;
    size_t off_cos = 0u, off_sin = 0u;
    size_t off_iqn = 0u, off_ikn = 0u, off_tqn = 0u, off_tkn = 0u;
    size_t scr_bytes = 0u;

    if (d->rpc && !d->dsp_t1_failed && caps.dsp_active) {
        const uint32_t max_t = (n_img_all > n_txt) ? n_img_all : n_txt;
        const size_t dbl_scr = 4u * f2_align_up((size_t)n_tot * H * sizeof(float), 128u) +
                               f2_align_up((size_t)max_t * H * sizeof(float), 128u) +
                               f2_align_up((size_t)max_t * 3u * H * sizeof(float), 128u) +
                               f2_align_up((size_t)max_t * 2u * M * sizeof(float), 128u) +
                               f2_align_up((size_t)max_t * M * sizeof(float), 128u) + 4096u;
        /* Match zero-lin1_tmp row-split single-block arena (~152 MiB @ 1536 vs old 379 MiB!) */
        const size_t sgl_scr = 4u * f2_align_up((size_t)n_tot * H * sizeof(float), 128u) +
                               f2_align_up((size_t)n_tot * (H + M) * sizeof(float), 128u) +
                               f2_align_up((size_t)64u * (4u * H + 2u * M) * sizeof(float), 128u) + 4096u;
        /* T1-resident overlapped SVD single/double arenas (4096B-aligned disjoint sub-buffers;
         * @ 512^2: svd_sgl=198.02 MiB <= dbl_scr=228.00 MiB -> +0 B extra DMA-BUF!). */
        const size_t svd_sgl_scr = 4u * f2_align_up((size_t)n_tot * H * sizeof(float), 4096u) +
                                   f2_align_up(((size_t)n_tot * (H + M) + H) * sizeof(float), 4096u) +
                                   f2_align_up((size_t)n_tot * M * sizeof(float), 4096u);
        const size_t svd_dbl_scr = 4u * f2_align_up((size_t)n_tot * H * sizeof(float), 4096u) +
                                   f2_align_up((size_t)max_t * H * sizeof(float), 4096u) +
                                   2u * f2_align_up((size_t)max_t * M * sizeof(float), 4096u);
        scr_bytes = (sgl_scr > dbl_scr) ? sgl_scr : dbl_scr;
        if (d->has_any_svd_blocks) {
            if (svd_sgl_scr > scr_bytes) scr_bytes = svd_sgl_scr;
            if (svd_dbl_scr > scr_bytes) scr_bytes = svd_dbl_scr;
        }

        off_iqn = 0u;
        off_ikn = off_iqn + f2_align_up(128u * sizeof(float), 128u);
        off_tqn = off_ikn + f2_align_up(128u * sizeof(float), 128u);
        off_tkn = off_tqn + f2_align_up(128u * sizeof(float), 128u);
        const size_t need_norm = 32768u;

        off_x   = 0u;
        off_mi  = off_x   + f2_align_up((size_t)n_tot * H * sizeof(float), 128u);
        off_mt  = off_mi  + f2_align_up((size_t)6u * H * sizeof(float), 128u);
        off_ms  = off_mt  + f2_align_up((size_t)6u * H * sizeof(float), 128u);
        off_cos = off_ms  + f2_align_up((size_t)3u * H * sizeof(float), 128u);
        off_sin = off_cos + f2_align_up((size_t)n_tot * 64u * sizeof(float), 128u);
        const size_t need_io  = f2_align_up(off_sin + f2_align_up((size_t)n_tot * 64u * sizeof(float), 128u), 4096u);
        const size_t need_scr = f2_align_up(scr_bytes, 4096u);

        if (need_io + need_scr <= 512u * 1024u * 1024u) {
            if (d->dsp_t1_io_buf && (d->dsp_t1_io_cap < need_io || d->dsp_t1_dirty_poison)) {
                q4_img_fastrpc_free_buf(d->rpc, d->dsp_t1_io_buf, d->dsp_t1_io_fd, d->dsp_t1_io_cap, d->dsp_t1_io_va40);
                d->dsp_t1_io_buf       = NULL;
                d->dsp_t1_io_fd        = -1;
                d->dsp_t1_io_va        = 0ULL;
                d->dsp_t1_io_cap       = 0u;
                d->dsp_t1_io_va40      = false;
                d->dsp_t1_dirty_poison = false;
                d->rope_t1_synced      = false;
            }
            if (!d->dsp_t1_io_buf) {
                if (q4_img_fastrpc_alloc_buf(d->rpc, need_io, false,
                                             &d->dsp_t1_io_buf, &d->dsp_t1_io_fd,
                                             &d->dsp_t1_io_va, &d->dsp_t1_io_va40) == Q4_IMG_OK &&
                    d->dsp_t1_io_buf && d->dsp_t1_io_va != 0ULL && !d->dsp_t1_io_va40) {
                    d->dsp_t1_io_cap  = need_io;
                    d->rope_t1_synced = false;
                } else {
                    if (d->dsp_t1_io_buf) {
                        q4_img_fastrpc_free_buf(d->rpc, d->dsp_t1_io_buf, d->dsp_t1_io_fd, need_io, d->dsp_t1_io_va40);
                        d->dsp_t1_io_buf = NULL;
                        d->dsp_t1_io_fd  = -1;
                    }
                    d->dsp_t1_failed = true;
                }
            }
            if (d->dsp_t1_io_buf && d->dsp_t1_scr_buf && d->dsp_t1_scr_cap < need_scr) {
                q4_img_fastrpc_free_buf(d->rpc, d->dsp_t1_scr_buf, d->dsp_t1_scr_fd, d->dsp_t1_scr_cap, d->dsp_t1_scr_va40);
                d->dsp_t1_scr_buf  = NULL;
                d->dsp_t1_scr_fd   = -1;
                d->dsp_t1_scr_va   = 0ULL;
                d->dsp_t1_scr_cap  = 0u;
                d->dsp_t1_scr_va40 = false;
            }
            if (d->dsp_t1_io_buf && !d->dsp_t1_scr_buf) {
                if (q4_img_fastrpc_alloc_buf(d->rpc, need_scr, false,
                                             &d->dsp_t1_scr_buf, &d->dsp_t1_scr_fd,
                                             &d->dsp_t1_scr_va, &d->dsp_t1_scr_va40) == Q4_IMG_OK &&
                    d->dsp_t1_scr_buf && d->dsp_t1_scr_va != 0ULL && !d->dsp_t1_scr_va40) {
                    d->dsp_t1_scr_cap = need_scr;
                } else {
                    if (d->dsp_t1_scr_buf) {
                        q4_img_fastrpc_free_buf(d->rpc, d->dsp_t1_scr_buf, d->dsp_t1_scr_fd, need_scr, d->dsp_t1_scr_va40);
                        d->dsp_t1_scr_buf = NULL;
                        d->dsp_t1_scr_fd  = -1;
                    }
                    d->dsp_t1_failed = true;
                }
            }
            if (d->dsp_t1_io_buf && d->dsp_t1_scr_buf && !d->dsp_norm_buf) {
                if (q4_img_fastrpc_alloc_buf(d->rpc, need_norm, false,
                                             &d->dsp_norm_buf, &d->dsp_norm_fd,
                                             &d->dsp_norm_va, &d->dsp_norm_va40) == Q4_IMG_OK &&
                    d->dsp_norm_buf && d->dsp_norm_va != 0ULL && !d->dsp_norm_va40) {
                    d->dsp_norm_cap = need_norm;
                } else {
                    if (d->dsp_norm_buf) {
                        q4_img_fastrpc_free_buf(d->rpc, d->dsp_norm_buf, d->dsp_norm_fd, need_norm, d->dsp_norm_va40);
                        d->dsp_norm_buf = NULL;
                        d->dsp_norm_fd  = -1;
                        d->dsp_norm_va  = 0ULL;
                        d->dsp_norm_cap = 0u;
                    }
                    d->dsp_t1_failed = true;
                }
            }
            if (d->dsp_t1_io_buf && d->dsp_t1_scr_buf && d->dsp_norm_buf) {
                uint8_t *t1 = (uint8_t *)d->dsp_t1_io_buf;
                memcpy(t1 + off_mi, mod_img, (size_t)6u * H * sizeof(float));
                memcpy(t1 + off_mt, mod_txt, (size_t)6u * H * sizeof(float));
                memcpy(t1 + off_ms, mod_sgl, (size_t)3u * H * sizeof(float));
                if (!d->rope_t1_synced) {
                    memcpy(t1 + off_cos, cos_tab, (size_t)n_tot * 64u * sizeof(float));
                    memcpy(t1 + off_sin, sin_tab, (size_t)n_tot * 64u * sizeof(float));
                    d->rope_t1_synced = true;
                }
                use_fused_dsp = true;
            }
        }
    }

    /* 4. Assemble joint [txt || img (|| refs)] directly into dsp_t1_io_buf (0 extra 18 MiB copy!) */
    float *x_all = NULL;
    float *x_dst = NULL;
    if (use_fused_dsp) {
        x_dst = (float *)((uint8_t *)d->dsp_t1_io_buf + off_x);
    } else {
        x_all = (float *)malloc((size_t)n_tot * H * sizeof(float));
        if (!x_all) {
            if (cur_io_mode != F2_IO_NONE) (void)f2_io_wait_ex(&d->io, NULL, NULL, NULL, NULL);
            free(mod_tmp);
            return Q4_IMG_ERR_OOM;
        }
        x_dst = x_all;
    }

    memcpy(x_dst, d->txt_proj, (size_t)n_txt * H * sizeof(float));
    {
        float *lat_hwc = (float *)malloc((size_t)n_img_target * FLUX2_DIT_IN_CH * sizeof(float));
        if (!lat_hwc) {
            if (cur_io_mode != F2_IO_NONE) (void)f2_io_wait_ex(&d->io, NULL, NULL, NULL, NULL);
            free(mod_tmp); free(x_all);
            return Q4_IMG_ERR_OOM;
        }
        for (uint32_t p = 0u; p < n_img_target; p++) {
            for (uint32_t c = 0u; c < FLUX2_DIT_IN_CH; c++) {
                lat_hwc[(size_t)p * FLUX2_DIT_IN_CH + c] = latents_128_chw[(size_t)c * n_img_target + p];
            }
        }
        q4_img_gemm_f32_mt(lat_hwc, d->img_in_w, NULL, x_dst + (size_t)n_txt * H,
                           n_img_target, H, FLUX2_DIT_IN_CH, H, false);
        free(lat_hwc);

        uint32_t off_r = n_txt + n_img_target;
        for (uint32_t r = 0u; r < d->n_refs; r++) {
            const uint32_t rt = d->refs[r].h * d->refs[r].w;
            memcpy(x_dst + (size_t)off_r * H, d->refs[r].tokens, (size_t)rt * H * sizeof(float));
            off_r += rt;
        }
    }
    d->glue_ms += (double)(q4_img_now_ns() - tg0) * 1e-6;

    /* 5. Stream & execute all 25 transformer blocks (Direct dma40 cache + ping-pong fallback!) */
    const uint32_t total_blks = FLUX2_DIT_N_DOUBLE + FLUX2_DIT_N_SINGLE;
    bool dsp_fused_ok      = use_fused_dsp;
    bool x_in_t1           = use_fused_dsp;
    bool x_t1_cpu_dirty    = use_fused_dsp;
    bool x_dsp_resident    = false;
    bool rope_dsp_resident = false;

    if (!blk0_started) {
        rc = f2_start_block_prefetch(d, 0u, 0u, can_dma_cache, true, &cur_io_mode);
        if (rc != Q4_IMG_OK) {
            free(mod_tmp); free(x_all);
            return rc;
        }
    }

    for (uint32_t idx = 0u; idx < total_blks && rc == Q4_IMG_OK; idx++) {
        const uint32_t cur_slot = idx & 1u;
        const uint32_t nxt_slot = cur_slot ^ 1u;
        const bool     is_dbl   = (idx < FLUX2_DIT_N_DOUBLE);
        const uint64_t cur_off  = is_dbl ? d->dbl[idx].span_off   : d->sgl[idx - FLUX2_DIT_N_DOUBLE].span_off;
        const size_t   cur_b    = is_dbl ? d->dbl[idx].span_bytes : d->sgl[idx - FLUX2_DIT_N_DOUBLE].span_bytes;
        const int32_t  cur_cid  = is_dbl ? d->dbl[idx].cache_id   : d->sgl[idx - FLUX2_DIT_N_DOUBLE].cache_id;

        const flux2_slab_t *cur_slab = NULL;

        if (cur_io_mode == F2_IO_NONE) {
            /* Zero-copy cache hit in direct dma_cache[cur_cid] (Steps 1..3: 0.000 ms IO!) */
            cur_slab = &d->dma_cache[cur_cid];
        } else {
            const uint64_t tw0 = q4_img_now_ns();
            void   *ap = NULL;
            int32_t afd = -1;
            size_t  acap = 0u;
            bool    afail = false;
            const f2_blk_io_mode_t done_io_mode = cur_io_mode;
            rc = f2_io_wait_ex(&d->io, &ap, &afd, &acap, &afail);
            cur_io_mode = F2_IO_NONE;

            if (rc == Q4_IMG_OK) {
                if (done_io_mode == F2_IO_DMA_EXISTING) {
                    if (!d->dma_cache_loaded[cur_cid]) {
                        d->dma_cache_loaded[cur_cid] = true;
                        d->cached_blocks++;
                    }
                    q4_img_flux2_arena_pool_t *apool = d->arena_pool ? d->arena_pool : d->local_arena_pool;
                    if (apool && d->dma_cache[cur_cid].is_arena_view &&
                        cur_cid >= 0 && cur_cid < (int32_t)FLUX2_DIT_CACHE_SLOTS &&
                        apool->blk_arena[cur_cid] >= 0) {
                        apool->blk_loaded[cur_cid] = true;
                    }
                    cur_slab = &d->dma_cache[cur_cid];
                } else if (done_io_mode == F2_IO_DMA_ALLOC) {
                    if (!afail && ap && afd >= 0) {
                        /* DSP is idle right now: safe single-threaded map into cDSP ext_maps[]! */
                        uint64_t dva = 0ULL;
                        bool     d40 = false;
                        if (q4_img_fastrpc_map_dmabuf(d->rpc, ap, afd, acap, true, &dva, &d40) == Q4_IMG_OK &&
                            dva != 0ULL && d40) {
                            flux2_slab_t *ds = &d->dma_cache[cur_cid];
                            ds->host    = ap;
                            ds->fd      = afd;
                            ds->dsp_va  = dva;
                            ds->cap     = acap;
                            ds->is_va40 = true;
                            ds->mapped  = true;
                            d->dma40_active = true;
                            d->dma_cache_loaded[cur_cid] = true;
                            d->cache_bytes_used += (uint64_t)acap;
                            d->cached_blocks++;
                            f2_update_peak_staging(d);
                            cur_slab = ds;
                        } else {
                            /* VA40 map exhausted: copy already-read bytes into ping[cur_slot] (0 re-read!) */
                            if (dva != 0ULL) q4_img_fastrpc_free_buf(d->rpc, ap, afd, acap, d40);
                            d->dma_cache_exhausted = true;
                            rc = f2_slab_ensure(d, &d->ping[cur_slot], d->max_span_bytes);
                            if (rc == Q4_IMG_OK) {
                                if (dva == 0ULL) {
                                    f2_parallel_memcpy(d->ping[cur_slot].host, ap, cur_b);
                                    q4_img_fastrpc_sync_dmabuf_write(d->ping[cur_slot].fd);
                                    q4_img_fastrpc_free_host_dmabuf(d->rpc, ap, afd);
                                } else {
                                    rc = q4_img_file_read_direct(d->file, cur_off, d->ping[cur_slot].host, cur_b);
                                    if (rc == Q4_IMG_OK) q4_img_fastrpc_sync_dmabuf_write(d->ping[cur_slot].fd);
                                }
                                f2_update_peak_staging(d);
                                cur_slab = &d->ping[cur_slot];
                            } else if (dva == 0ULL) {
                                q4_img_fastrpc_free_host_dmabuf(d->rpc, ap, afd);
                            }
                        }
                    } else {
                        /* Background rpcmem_alloc2 hit ION limit: seamless fallback to ping[cur_slot]! */
                        d->dma_cache_exhausted = true;
                        rc = f2_slab_ensure(d, &d->ping[cur_slot], d->max_span_bytes);
                        if (rc == Q4_IMG_OK) {
                            f2_maybe_alloc_ram_cache(d, cur_cid, cur_b);
                            f2_update_peak_staging(d);
                            flux2_ram_slot_t *rs = &d->ram_cache[cur_cid];
                            if (rs->ptr) {
                                rc = q4_img_file_read_direct(d->file, cur_off, rs->ptr, cur_b);
                                if (rc == Q4_IMG_OK) {
                                    f2_parallel_memcpy(d->ping[cur_slot].host, rs->ptr, cur_b);
                                    q4_img_fastrpc_sync_dmabuf_write(d->ping[cur_slot].fd);
                                    rs->loaded = true;
                                }
                            } else {
                                rc = q4_img_file_read_direct(d->file, cur_off, d->ping[cur_slot].host, cur_b);
                                if (rc == Q4_IMG_OK) q4_img_fastrpc_sync_dmabuf_write(d->ping[cur_slot].fd);
                            }
                            cur_slab = &d->ping[cur_slot];
                        }
                    }
                } else {
                    if (d->ram_cache[cur_cid].ptr && !d->ram_cache[cur_cid].loaded) {
                        d->ram_cache[cur_cid].loaded = true;
                    }
                    cur_slab = &d->ping[cur_slot];
                }
            }
            d->io_ms += (double)(q4_img_now_ns() - tw0) * 1e-6;
            if (rc != Q4_IMG_OK || !cur_slab) break;
        }

        /* Overlap next block (alloc + O_DIRECT + sync) behind current block Hexagon compute!
         * Track launched mode in cur_io_mode immediately so ANY error/OOM break drains it (#120). */
        bool nxt_has_dsp_va = false;
        bool nxt_has_svd    = false;
        if (idx + 1u < total_blks) {
            f2_blk_io_mode_t nxt_io_mode = F2_IO_NONE;
            int prc = f2_start_block_prefetch(d, idx + 1u, nxt_slot, can_dma_cache, true, &nxt_io_mode);
            if (prc != Q4_IMG_OK) { rc = prc; break; }
            cur_io_mode = nxt_io_mode;
            const bool    nxt_is_dbl = ((idx + 1u) < FLUX2_DIT_N_DOUBLE);
            const int32_t nxt_cid    = nxt_is_dbl ? d->dbl[idx + 1u].cache_id
                                                  : d->sgl[idx + 1u - FLUX2_DIT_N_DOUBLE].cache_id;
            nxt_has_svd = nxt_is_dbl ? d->dbl[idx + 1u].has_any_svd
                                     : d->sgl[idx + 1u - FLUX2_DIT_N_DOUBLE].has_any_svd;
            if ((cur_io_mode == F2_IO_NONE || cur_io_mode == F2_IO_DMA_EXISTING) &&
                nxt_cid >= 0 && d->dma_cache[nxt_cid].dsp_va != 0ULL) {
                nxt_has_dsp_va = true;
            } else if (cur_io_mode == F2_IO_PING && d->ping[nxt_slot].dsp_va != 0ULL) {
                nxt_has_dsp_va = true;
            }
        }
        const bool want_x_out_res = (idx + 1u < total_blks && nxt_has_dsp_va && !nxt_has_svd);

        const uint64_t tc0    = q4_img_now_ns();
        const uint8_t *s_host = (const uint8_t *)cur_slab->host;
        const uint64_t s_va   = cur_slab->dsp_va;
        const bool     s_va40 = cur_slab->is_va40;

        bool blk_done_fused = false;
        if (is_dbl) {
            const flux2_dbl_idx_t *db = &d->dbl[idx];
            if (dsp_fused_ok && !db->has_any_svd && d->dsp_t1_io_buf && d->dsp_t1_scr_buf && d->dsp_norm_buf && s_va != 0ULL) {
                uint8_t *t1 = (uint8_t *)d->dsp_t1_io_buf;
                uint8_t *nb = (uint8_t *)d->dsp_norm_buf;
                if (!x_in_t1 && x_all) {
                    memcpy(t1 + off_x, x_all, (size_t)n_tot * H * sizeof(float));
                    x_in_t1           = true;
                    x_t1_cpu_dirty    = true;
                    x_dsp_resident    = false;
                    rope_dsp_resident = false;
                }
                f2_unpack_norm(d->file, db->span_off, s_host, db->img_q_norm, (float *)(nb + off_iqn));
                f2_unpack_norm(d->file, db->span_off, s_host, db->img_k_norm, (float *)(nb + off_ikn));
                f2_unpack_norm(d->file, db->span_off, s_host, db->txt_q_norm, (float *)(nb + off_tqn));
                f2_unpack_norm(d->file, db->span_off, s_host, db->txt_k_norm, (float *)(nb + off_tkn));
                q4_img_fastrpc_sync_dmabuf_write(d->dsp_norm_fd);
                if (x_t1_cpu_dirty && !x_dsp_resident) {
                    q4_img_fastrpc_sync_dmabuf_rw(d->dsp_t1_io_fd);
                    x_t1_cpu_dirty = false;
                }

                q4_img_double_block_params_t dp;
                memset(&dp, 0, sizeof(dp));
                dp.txt_va        = d->dsp_t1_io_va + off_x;
                dp.img_va        = d->dsp_t1_io_va + off_x + (uint64_t)((size_t)n_txt * H * sizeof(float));
                dp.mod_img_va    = d->dsp_t1_io_va + off_mi;
                dp.mod_txt_va    = d->dsp_t1_io_va + off_mt;
                dp.cos_va        = d->dsp_t1_io_va + off_cos;
                dp.sin_va        = d->dsp_t1_io_va + off_sin;
                dp.img_q_norm_va = d->dsp_norm_va + off_iqn;
                dp.img_k_norm_va = d->dsp_norm_va + off_ikn;
                dp.txt_q_norm_va = d->dsp_norm_va + off_tqn;
                dp.txt_k_norm_va = d->dsp_norm_va + off_tkn;
                dp.scratch_va    = d->dsp_t1_scr_va;
                dp.scratch_bytes = (uint64_t)scr_bytes;
                dp.n_img         = n_img_all;
                dp.n_txt         = n_txt;
                dp.hidden_size   = H;
                dp.mlp_dim       = M;
                dp.n_heads       = FLUX2_DIT_HEADS;
                dp.head_dim      = FLUX2_DIT_HEAD_DIM;
                dp.norm_eps      = eps;
                dp.flags         = IMG_ATTN_FLAG_SAGE_INT8_QK |
                                   (x_dsp_resident    ? Q4_IMG_BLK_FLAG_X_IN_DSP_RESIDENT  : 0u) |
                                   (want_x_out_res    ? Q4_IMG_BLK_FLAG_X_OUT_DSP_RESIDENT : 0u) |
                                   (rope_dsp_resident ? Q4_IMG_BLK_FLAG_ROPE_DSP_RESIDENT  : 0u);

                f2_fill_wref(&d->file->tensors[db->img_qkv.idx],      s_va + (d->file->tensors[db->img_qkv.idx].file_offset      - db->span_off), s_va40, &dp.w_img_qkv);
                f2_fill_wref(&d->file->tensors[db->img_proj.idx],     s_va + (d->file->tensors[db->img_proj.idx].file_offset     - db->span_off), s_va40, &dp.w_img_proj);
                f2_fill_wref(&d->file->tensors[db->img_mlp_up.idx],   s_va + (d->file->tensors[db->img_mlp_up.idx].file_offset   - db->span_off), s_va40, &dp.w_img_mlp_up);
                f2_fill_wref(&d->file->tensors[db->img_mlp_down.idx], s_va + (d->file->tensors[db->img_mlp_down.idx].file_offset - db->span_off), s_va40, &dp.w_img_mlp_down);
                f2_fill_wref(&d->file->tensors[db->txt_qkv.idx],      s_va + (d->file->tensors[db->txt_qkv.idx].file_offset      - db->span_off), s_va40, &dp.w_txt_qkv);
                f2_fill_wref(&d->file->tensors[db->txt_proj.idx],     s_va + (d->file->tensors[db->txt_proj.idx].file_offset     - db->span_off), s_va40, &dp.w_txt_proj);
                f2_fill_wref(&d->file->tensors[db->txt_mlp_up.idx],   s_va + (d->file->tensors[db->txt_mlp_up.idx].file_offset   - db->span_off), s_va40, &dp.w_txt_mlp_up);
                f2_fill_wref(&d->file->tensors[db->txt_mlp_down.idx], s_va + (d->file->tensors[db->txt_mlp_down.idx].file_offset - db->span_off), s_va40, &dp.w_txt_mlp_down);

                uint64_t pc = 0ULL;
                int drc = q4_img_fastrpc_double_block(d->rpc, &dp, &pc);
                if (drc == Q4_IMG_OK) {
                    if (io_pcycles) *io_pcycles += pc;
                    x_dsp_resident    = want_x_out_res;
                    rope_dsp_resident = true;
                    blk_done_fused    = true;
                } else if (drc == Q4_IMG_ERR_PREEMPTED || drc == Q4_IMG_ERR_YIELDED) {
                    /* Leave x_dsp_resident intact for post-loop flush in case host short-circuited! */
                    rc = drc;
                    blk_done_fused = true;
                } else {
                    int32_t err_aee = 0, err_st = 0;
                    q4_img_fastrpc_get_last_error(d->rpc, &err_aee, &err_st);
                    fprintf(stderr,
                            "[q4-img][WARN] q4_img_fastrpc_double_block failed: blk=%u rc=%d aee=%d dsp_status=%d "
                            "n_txt=%u n_img=%u H=%u M=%u va40=%d scr_bytes=%zu (falling back)\n",
                            idx, drc, (int)err_aee, (int)err_st,
                            n_txt, n_img_all, H, M, s_va40 ? 1 : 0, scr_bytes);
                    dsp_fused_ok      = false;
                    rope_dsp_resident = false;
                }
            } else if (dsp_fused_ok && db->has_any_svd && d->dsp_t1_io_buf && d->dsp_t1_scr_buf && s_va != 0ULL) {
                /* T1-resident row-sliced + overlapped Hexagon HMX + ARM64 NEON SVD double block! */
                uint8_t *t1 = (uint8_t *)d->dsp_t1_io_buf;
                if (x_in_t1 && x_dsp_resident) {
                    if (q4_img_fastrpc_flush_dsp_l2_f32(d->rpc, d->dsp_t1_io_va + off_x, n_tot, H) != Q4_IMG_OK) {
                        d->dsp_t1_dirty_poison = true;
                        x_dsp_resident = false;
                        rc = Q4_IMG_ERR_DSP;
                        d->dsp_ms += (double)(q4_img_now_ns() - tc0) * 1e-6;
                        break;
                    }
                    q4_img_fastrpc_sync_dmabuf_read(d->dsp_t1_io_fd);
                } else if (x_in_t1 && !x_t1_cpu_dirty) {
                    q4_img_fastrpc_sync_dmabuf_read(d->dsp_t1_io_fd);
                } else if (!x_in_t1 && x_all) {
                    memcpy(t1 + off_x, x_all, (size_t)n_tot * H * sizeof(float));
                    x_in_t1 = true;
                }
                int trc = f2_run_double_block_t1_svd(d, db, s_host, s_va, s_va40,
                                                     t1, off_x,
                                                     (uint8_t *)d->dsp_t1_scr_buf, d->dsp_t1_scr_va, d->dsp_t1_scr_fd,
                                                     n_txt, n_img_all, mod_txt, mod_img,
                                                     cos_tab, sin_tab, eps, io_pcycles);
                x_t1_cpu_dirty    = true;
                x_dsp_resident    = false;
                rope_dsp_resident = false;
                rc                = trc;
                blk_done_fused    = true;
            }
            if (!blk_done_fused) {
                if (x_in_t1) {
                    if (x_dsp_resident) {
                        if (q4_img_fastrpc_flush_dsp_l2_f32(d->rpc, d->dsp_t1_io_va + off_x, n_tot, H) != Q4_IMG_OK) {
                            d->dsp_t1_dirty_poison = true;
                            x_dsp_resident = false;
                            rc = Q4_IMG_ERR_DSP;
                            d->dsp_ms += (double)(q4_img_now_ns() - tc0) * 1e-6;
                            break;
                        }
                        x_dsp_resident = false;
                    }
                    if (!x_all) x_all = (float *)malloc((size_t)n_tot * H * sizeof(float));
                    if (!x_all) { rc = Q4_IMG_ERR_OOM; break; }
                    if (!x_t1_cpu_dirty) q4_img_fastrpc_sync_dmabuf_read(d->dsp_t1_io_fd);
                    memcpy(x_all, (const uint8_t *)d->dsp_t1_io_buf + off_x, (size_t)n_tot * H * sizeof(float));
                    x_in_t1           = false;
                    x_t1_cpu_dirty    = false;
                    rope_dsp_resident = false;
                }
                rc = f2_run_double_block_fallback(d, db, s_host, s_va, s_va40,
                                                  x_all, n_txt,
                                                  x_all + (size_t)n_txt * H, n_img_all,
                                                  mod_txt, mod_img, cos_tab, sin_tab, eps, io_pcycles);
            }
        } else {
            const flux2_sgl_idx_t *sb = &d->sgl[idx - FLUX2_DIT_N_DOUBLE];
            if (dsp_fused_ok && !sb->has_any_svd && d->dsp_t1_io_buf && d->dsp_t1_scr_buf && d->dsp_norm_buf && s_va != 0ULL) {
                uint8_t *t1 = (uint8_t *)d->dsp_t1_io_buf;
                uint8_t *nb = (uint8_t *)d->dsp_norm_buf;
                if (!x_in_t1 && x_all) {
                    memcpy(t1 + off_x, x_all, (size_t)n_tot * H * sizeof(float));
                    x_in_t1           = true;
                    x_t1_cpu_dirty    = true;
                    x_dsp_resident    = false;
                    rope_dsp_resident = false;
                }
                f2_unpack_norm(d->file, sb->span_off, s_host, sb->q_norm, (float *)(nb + off_iqn));
                f2_unpack_norm(d->file, sb->span_off, s_host, sb->k_norm, (float *)(nb + off_ikn));
                q4_img_fastrpc_sync_dmabuf_write(d->dsp_norm_fd);
                if (x_t1_cpu_dirty && !x_dsp_resident) {
                    q4_img_fastrpc_sync_dmabuf_rw(d->dsp_t1_io_fd);
                    x_t1_cpu_dirty = false;
                }

                q4_img_single_block_params_t sp;
                memset(&sp, 0, sizeof(sp));
                sp.x_va          = d->dsp_t1_io_va + off_x;
                sp.mod_va        = d->dsp_t1_io_va + off_ms;
                sp.cos_va        = d->dsp_t1_io_va + off_cos;
                sp.sin_va        = d->dsp_t1_io_va + off_sin;
                sp.q_norm_va     = d->dsp_norm_va + off_iqn;
                sp.k_norm_va     = d->dsp_norm_va + off_ikn;
                sp.scratch_va    = d->dsp_t1_scr_va;
                sp.scratch_bytes = (uint64_t)scr_bytes;
                sp.n_tot         = n_tot;
                sp.hidden_size   = H;
                sp.mlp_dim       = M;
                sp.n_heads       = FLUX2_DIT_HEADS;
                sp.head_dim      = FLUX2_DIT_HEAD_DIM;
                sp.attn_mode     = Q4_IMG_ATTN_FULL;
                sp.norm_eps      = eps;
                sp.flags         = IMG_ATTN_FLAG_SAGE_INT8_QK |
                                   (x_dsp_resident    ? Q4_IMG_BLK_FLAG_X_IN_DSP_RESIDENT  : 0u) |
                                   (want_x_out_res    ? Q4_IMG_BLK_FLAG_X_OUT_DSP_RESIDENT : 0u) |
                                   (rope_dsp_resident ? Q4_IMG_BLK_FLAG_ROPE_DSP_RESIDENT  : 0u);

                f2_fill_wref(&d->file->tensors[sb->linear1.idx], s_va + (d->file->tensors[sb->linear1.idx].file_offset - sb->span_off), s_va40, &sp.w_linear1);
                f2_fill_wref(&d->file->tensors[sb->linear2.idx], s_va + (d->file->tensors[sb->linear2.idx].file_offset - sb->span_off), s_va40, &sp.w_linear2);

                uint64_t pc = 0ULL;
                int src_rc = q4_img_fastrpc_single_block(d->rpc, &sp, &pc);
                if (src_rc == Q4_IMG_OK) {
                    if (io_pcycles) *io_pcycles += pc;
                    x_dsp_resident    = want_x_out_res;
                    rope_dsp_resident = true;
                    blk_done_fused    = true;
                } else if (src_rc == Q4_IMG_ERR_PREEMPTED || src_rc == Q4_IMG_ERR_YIELDED) {
                    /* Leave x_dsp_resident intact for post-loop flush in case host short-circuited! */
                    rc = src_rc;
                    blk_done_fused = true;
                } else {
                    int32_t err_aee = 0, err_st = 0;
                    q4_img_fastrpc_get_last_error(d->rpc, &err_aee, &err_st);
                    fprintf(stderr,
                            "[q4-img][WARN] q4_img_fastrpc_single_block failed: sgl_blk=%u rc=%d aee=%d dsp_status=%d "
                            "n_tot=%u H=%u M=%u va40=%d scr_bytes=%zu (falling back)\n",
                            idx - FLUX2_DIT_N_DOUBLE, src_rc, (int)err_aee, (int)err_st,
                            n_tot, H, M, s_va40 ? 1 : 0, scr_bytes);
                    dsp_fused_ok      = false;
                    rope_dsp_resident = false;
                }
            } else if (dsp_fused_ok && sb->has_any_svd && d->dsp_t1_io_buf && d->dsp_t1_scr_buf && s_va != 0ULL) {
                /* T1-resident row-sliced + overlapped Hexagon HMX + ARM64 NEON SVD single block! */
                uint8_t *t1 = (uint8_t *)d->dsp_t1_io_buf;
                if (x_in_t1 && x_dsp_resident) {
                    if (q4_img_fastrpc_flush_dsp_l2_f32(d->rpc, d->dsp_t1_io_va + off_x, n_tot, H) != Q4_IMG_OK) {
                        d->dsp_t1_dirty_poison = true;
                        x_dsp_resident = false;
                        rc = Q4_IMG_ERR_DSP;
                        d->dsp_ms += (double)(q4_img_now_ns() - tc0) * 1e-6;
                        break;
                    }
                    q4_img_fastrpc_sync_dmabuf_read(d->dsp_t1_io_fd);
                } else if (x_in_t1 && !x_t1_cpu_dirty) {
                    q4_img_fastrpc_sync_dmabuf_read(d->dsp_t1_io_fd);
                } else if (!x_in_t1 && x_all) {
                    memcpy(t1 + off_x, x_all, (size_t)n_tot * H * sizeof(float));
                    x_in_t1 = true;
                }
                int trc = f2_run_single_block_t1_svd(d, sb, s_host, s_va, s_va40,
                                                     t1, off_x,
                                                     (uint8_t *)d->dsp_t1_scr_buf, d->dsp_t1_scr_va, d->dsp_t1_scr_fd,
                                                     n_tot, mod_sgl, cos_tab, sin_tab, eps, io_pcycles);
                x_dsp_resident = false;
                if (trc == Q4_IMG_OK || trc == Q4_IMG_ERR_PREEMPTED || trc == Q4_IMG_ERR_YIELDED) {
                    x_t1_cpu_dirty    = true;
                    rope_dsp_resident = false;
                    rc                = trc;
                    blk_done_fused    = true;
                }
                /* If trc == Q4_IMG_ERR_DSP (e.g. non-row-sliceable layout), fall through to host fallback! */
            }
            if (!blk_done_fused) {
                if (x_in_t1) {
                    if (x_dsp_resident) {
                        if (q4_img_fastrpc_flush_dsp_l2_f32(d->rpc, d->dsp_t1_io_va + off_x, n_tot, H) != Q4_IMG_OK) {
                            d->dsp_t1_dirty_poison = true;
                            x_dsp_resident = false;
                            rc = Q4_IMG_ERR_DSP;
                            d->dsp_ms += (double)(q4_img_now_ns() - tc0) * 1e-6;
                            break;
                        }
                        x_dsp_resident = false;
                    }
                    if (!x_all) x_all = (float *)malloc((size_t)n_tot * H * sizeof(float));
                    if (!x_all) { rc = Q4_IMG_ERR_OOM; break; }
                    if (!x_t1_cpu_dirty) q4_img_fastrpc_sync_dmabuf_read(d->dsp_t1_io_fd);
                    memcpy(x_all, (const uint8_t *)d->dsp_t1_io_buf + off_x, (size_t)n_tot * H * sizeof(float));
                    x_in_t1           = false;
                    x_t1_cpu_dirty    = false;
                    rope_dsp_resident = false;
                }
                rc = f2_run_single_block_fallback(d, sb, s_host, s_va, s_va40,
                                                  x_all, n_tot, mod_sgl, cos_tab, sin_tab, eps, io_pcycles);
            }
        }
        d->dsp_ms += (double)(q4_img_now_ns() - tc0) * 1e-6;
    }

    if (cur_io_mode != F2_IO_NONE) {
        (void)f2_io_wait_ex(&d->io, NULL, NULL, NULL, NULL);
        cur_io_mode = F2_IO_NONE;
    }

    /* Drain any DSP-resident L2 lines left by an early break (IO/prefetch error, OOM, preempt,
     * yield) before persistent dsp_t1_io_buf can be reused on the next step (NG-QURT-DCINVA-FLUSH). */
    if (x_dsp_resident && d->dsp_t1_io_buf) {
        if (q4_img_fastrpc_flush_dsp_l2_f32(d->rpc, d->dsp_t1_io_va + off_x, n_tot, H) != Q4_IMG_OK) {
            d->dsp_t1_dirty_poison = true;
            if (rc == Q4_IMG_OK) rc = Q4_IMG_ERR_DSP;
        }
    }
    if (d->dsp_t1_dirty_poison && d->dsp_t1_io_buf) {
        q4_img_fastrpc_free_buf(d->rpc, d->dsp_t1_io_buf, d->dsp_t1_io_fd, d->dsp_t1_io_cap, d->dsp_t1_io_va40);
        d->dsp_t1_io_buf       = NULL;
        d->dsp_t1_io_fd        = -1;
        d->dsp_t1_io_va        = 0ULL;
        d->dsp_t1_io_cap       = 0u;
        d->dsp_t1_io_va40      = false;
        d->dsp_t1_dirty_poison = false;
        d->rope_t1_synced      = false;
    }

    /* 6. Pull target image tokens [n_txt .. n_txt + n_img_target - 1] -> AdaLNContinuous -> proj_out */
    if (rc == Q4_IMG_OK) {
        const uint64_t tf0 = q4_img_now_ns();
        if (x_in_t1 && !x_t1_cpu_dirty) {
            q4_img_fastrpc_sync_dmabuf_read(d->dsp_t1_io_fd);
        }
        const float *h_img = x_in_t1
                           ? ((const float *)((const uint8_t *)d->dsp_t1_io_buf + off_x) + (size_t)n_txt * H)
                           : (x_all + (size_t)n_txt * H);
        float *h_norm = (float *)malloc((size_t)n_img_target * H * sizeof(float));
        float *v_hwc  = (float *)malloc((size_t)n_img_target * FLUX2_DIT_IN_CH * sizeof(float));
        if (!h_norm || !v_hwc) {
            free(h_norm); free(v_hwc);
            rc = Q4_IMG_ERR_OOM;
        } else {
            q4_img_flux2_adaln_continuous_f32(h_img, mod_out, h_norm, n_img_target, H, eps);
            q4_img_gemm_f32_mt(h_norm, d->final_lin_w, NULL, v_hwc,
                               n_img_target, FLUX2_DIT_IN_CH, H, FLUX2_DIT_IN_CH, false);
            for (uint32_t p = 0u; p < n_img_target; p++) {
                for (uint32_t c = 0u; c < FLUX2_DIT_IN_CH; c++) {
                    out_vpred_128_chw[(size_t)c * n_img_target + p] = v_hwc[(size_t)p * FLUX2_DIT_IN_CH + c];
                }
            }
            free(h_norm);
            free(v_hwc);
        }
        d->glue_ms += (double)(q4_img_now_ns() - tf0) * 1e-6;
    }

    free(mod_tmp);
    free(x_all);
    return rc;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
