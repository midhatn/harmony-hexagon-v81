/*
 * test_v41_vision_vit_sim.c — Hexagon v81 Simulator Parity & Timing A/B Suite
 *                             for Harmony v4.1 Vision ViT Gate A.3
 *                             (Inline Fused f32_to_f16 in vis_hmx_drain_row64).
 *
 * Links the real compiled Hexagon DSP objects (vision_vit.o, hmx_gemm_v81.o,
 * hvx_elem_v81.o, hvx_dequant_iq.o, q4_iq_tables.o, q4_dequant_ref.o) with
 * real physical 2 MiB VTCM mapping + HMX SSR.XE2 unlock inside hexagon-sim.
 *
 * Modes:
 *   (no args | "all")  Full parity + edge-case suite:
 *                      1. HVX f32<->f16 conversion & >65504 overflow/clamp behavior.
 *                      2. End-to-end ViT HMX W8A16 vs FP32 ref across Q8_0 & Q8_ROW,
 *                         partial 64-col FFN tail (FFN=528 = 8*64+16), partial 32-row
 *                         N=24 & full N=32, erf & tanh merger, and video nt=2.
 *                      3. Exact Qwen4-Vision dimensions (D=1152, H=16, HD=72, FFN=4304,
 *                         depth=1, T=32, Q8_0) HMX vs FP32 ref parity + pcycles.
 *                      4. Large-activation outlier (>65504) 0-NaN / 0-Inf resilience.
 *   "bench_t32"        Isolated Qwen4-Vision D=1152 FFN=4304 T=32 HMX pass for clean
 *                      `hexagon-sim --mv81 --timing --pmu_statsfile=...` A/B.
 *   "bench_t64"        Isolated Qwen4-Vision D=1152 FFN=4304 T=64 HMX pass for clean
 *                      `hexagon-sim --mv81 --timing --pmu_statsfile=...` A/B.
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

extern void *memalign(size_t alignment, size_t size);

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
    uint32_t        flags;
};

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
    fn(arg);
    return Q4_OK;
}
int q4_session_hmx_wait(q4_dsp_session_t *s) { (void)s; return Q4_OK; }

uint64_t HAP_perf_get_time_us(void) {
    return (uint64_t)hexagon_sim_read_pcycles();
}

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
            /* Fast deterministic Q8_ROW without large temp buffer */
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
    hdr.magic              = Q4_VIS_MAGIC;
    hdr.version            = Q4_VIS_VERSION;
    hdr.header_bytes       = Q4_VIS_HEADER_BYTES;
    hdr.file_bytes         = (uint64_t)total_sz;
    hdr.tensor_dir_off     = dir_off;
    hdr.tensor_dir_bytes   = (uint64_t)dir_bytes;
    hdr.tensor_count       = b.n_t;
    hdr.depth              = depth;
    hdr.hidden_size        = D;
    hdr.num_heads          = H;
    hdr.head_dim           = HD;
    hdr.intermediate_size  = FFN;
    hdr.patch_size         = P;
    hdr.temporal_patch_size = 2u;
    hdr.spatial_merge_size = 2u;
    hdr.pos_grid_size      = G;
    hdr.num_pos_embed      = G * G;
    hdr.merger_in_size     = MI;
    hdr.merger_hidden_size = MH;
    hdr.out_hidden_size    = DO;
    hdr.default_dtype      = dt;
    hdr.rope_theta         = 10000.0f;
    hdr.norm_eps           = 1e-6f;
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
    cmd.opcode          = Q4_OP_VISION_VIT_ENCODE;
    cmd.flags           = step_flags;
    cmd.embd_in_vaddr   = (uint64_t)(uintptr_t)patches;
    cmd.hidden_out_vaddr = (uint64_t)(uintptr_t)emb_out;
    cmd.aux_vaddr       = (uint64_t)(uintptr_t)q4v_buf;
    cmd.arg[0]          = (uint64_t)n_patches;
    cmd.arg[1]          = (uint64_t)pw;
    cmd.arg[2]          = (uint64_t)ph;
    cmd.arg[3]          = (uint64_t)enc_flags;
    cmd.arg[4]          = (uint64_t)q4v_sz;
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
            printf("[%s] A/B DRIFT %s T=%lu (AFTER vs BEFORE FP32 ffn_buf): cos=%.8f rel=%.2e max_abs=%.2e nonfin=%d\n",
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

/* Isolated cycle-accurate HVX+L2/DDR A/B benchmark for Gate A.3 (T=256, FFN=4304,
 * 68x64 cols, tail=16, 9 FC2 k_chunks: 4.20 MiB FP32 vs 2.13 MiB FP16 ffn_buf,
 * exceeding L2 cache to measure real --timing pcycles & PMU L2 loads/stores/misses!). */
static int run_bench_gate_a3_pmu(int use_f16) {
    const uint32_t T = 256u;
    const uint32_t FFN = 4304u;
    const uint32_t ffn_stride_h = (FFN + 63u) & ~63u; /* 4352 */
    const uint32_t n_pairs = (FFN + 63u) >> 6;        /* 68 */
    const uint32_t base_kc = 512u;
    const uint32_t n_kc = (FFN + base_kc - 1u) / base_kc; /* 9 */

    float    *yt_seed = (float    *)xalloc128(64u * sizeof(float));
    float    *yt      = (float    *)xalloc128(64u * sizeof(float));
    float    *pad     = (float    *)xalloc128(1024u * sizeof(float));
    uint16_t *rm_dst  = (uint16_t *)xalloc128(512u * sizeof(uint16_t));
    size_t    buf_b   = use_f16 ? ((size_t)T * ffn_stride_h * sizeof(uint16_t))
                                : ((size_t)T * FFN * sizeof(float));
    uint8_t  *ffn_buf = (uint8_t  *)xalloc128(buf_b);
    float    *f32_buf = (float    *)ffn_buf;
    uint16_t *f16_buf = (uint16_t *)ffn_buf;

    g_rng = 0x41A3BEEFu;
    for (uint32_t i = 0u; i < 64u; i++) yt_seed[i] = next_f32(3.5f);

    typedef HVX_Vector __attribute__((aligned(1))) sim_hvx_u_t;
    unsigned long long c0 = hexagon_sim_read_pcycles();
    /* Pass 1: FC1 drain (gelu_pytorch_tanh + write ffn_buf[T, 4304], matching vis_hmx_drain_row64!) */
    for (uint32_t t = 0u; t < T; t++) {
        for (uint32_t p = 0u; p < n_pairs; p++) {
            const uint32_t col_base = p * 64u;
            const uint32_t valid_c  = (col_base + 64u <= FFN) ? 64u : (FFN - col_base);
            *((HVX_Vector *)(yt + 0u))  = *((const HVX_Vector *)(yt_seed + 0u));
            *((HVX_Vector *)(yt + 32u)) = *((const HVX_Vector *)(yt_seed + 32u));
            q4_hvx_gelu_tanh_f32_v81(yt, 64u);
            if (use_f16) {
                if (valid_c < 64u) memset(yt + valid_c, 0, (size_t)(64u - valid_c) * sizeof(float));
                const HVX_Vector v_hi = Q6_V_vsplat_R((int32_t)0x477FE000u);
                const HVX_Vector v_lo = Q6_V_vsplat_R((int32_t)0xC77FE000u);
                HVX_Vector v0 = *((const HVX_Vector *)(yt + 0u));
                HVX_Vector v1 = *((const HVX_Vector *)(yt + 32u));
                v0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(v0, v_hi), v_hi, v0);
                v0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(v_lo, v0), v_lo, v0);
                v1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(v1, v_hi), v_hi, v1);
                v1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(v_lo, v1), v_lo, v1);
                *((HVX_Vector *)(yt + 0u))  = v0;
                *((HVX_Vector *)(yt + 32u)) = v1;
                q4_hvx_f32_to_f16_64_v81(yt, f16_buf + (size_t)t * ffn_stride_h + col_base);
            } else {
                float *dst = f32_buf + (size_t)t * FFN + col_base;
                if (valid_c == 64u) {
                    *((sim_hvx_u_t *)(dst + 0u))  = *((const HVX_Vector *)(yt + 0u));
                    *((sim_hvx_u_t *)(dst + 32u)) = *((const HVX_Vector *)(yt + 32u));
                } else {
                    memcpy(dst, yt, (size_t)valid_c * sizeof(float));
                }
            }
        }
    }
    unsigned long long c1 = hexagon_sim_read_pcycles();
    /* Pass 2: FC2 act_pack (read ffn_buf[T, 4304] -> q4_hmx_quant_act_i8_chunk_v81) */
    float sx_acc = 0.0f;
    for (uint32_t ki = 0u; ki < n_kc; ki++) {
        const uint32_t k0 = ki * base_kc;
        const uint32_t kv = (k0 + base_kc <= FFN) ? base_kc : (FFN - k0);
        const uint32_t kc = (kv + 63u) & ~63u;
        for (uint32_t t = 0u; t < T; t++) {
            const float *src;
            if (use_f16) {
                q4_hvx_f16_to_f32_v81(f16_buf + (size_t)t * ffn_stride_h + k0, pad, kc);
                if (kv < kc) memset(pad + kv, 0, (size_t)(kc - kv) * sizeof(float));
                src = pad;
            } else {
                const float *xr = f32_buf + (size_t)t * FFN + k0;
                if (kv == kc) {
                    src = xr;
                } else {
                    memcpy(pad, xr, (size_t)kv * sizeof(float));
                    memset(pad + kv, 0, (size_t)(kc - kv) * sizeof(float));
                    src = pad;
                }
            }
            float sx = 0.0f;
            q4_hmx_quant_act_i8_chunk_v81(src, kc, 1u, rm_dst, &sx);
            sx_acc += sx;
        }
    }
    unsigned long long c2 = hexagon_sim_read_pcycles();

    printf("BENCH_GATE_A3_%s T=%lu FFN=%lu buf_bytes=%lu (w+r=%lu B): "
           "drain_pcyc=%llu pack_pcyc=%llu total_pcyc=%llu sx_acc=%.4f\n",
           use_f16 ? "AFTER_F16" : "BEFORE_F32",
           (unsigned long)T, (unsigned long)FFN,
           (unsigned long)buf_b, (unsigned long)(buf_b * 2u),
           c1 - c0, c2 - c1, c2 - c0, sx_acc);

    free(ffn_buf); free(rm_dst); free(pad); free(yt); free(yt_seed);
    return isfinite(sx_acc) ? 0 : 1;
}

static int run_full_suite(q4_dsp_session_t *sess) {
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
        src64[6] = 1.0e-5f; /* subnormal in FP16 */

        q4_hvx_f32_to_f16_64_v81(src64, f16_a);
        float maxabs = q4_hvx_f32_to_f16_clamp_maxabs_v81(src64, f16_b, 64u);
        q4_hvx_f16_to_f32_v81(f16_b, back64, 64u);

        int clamp_bad = 0;
        if (f16_b[4] != 0x7BFFu || f16_b[5] != 0xFBFFu) clamp_bad++;
        if (fabsf(back64[2] - 65504.0f) > 0.0f || fabsf(back64[3] + 65504.0f) > 0.0f) clamp_bad++;
        if (fabsf(back64[4] - 65504.0f) > 0.0f || fabsf(back64[5] + 65504.0f) > 0.0f) clamp_bad++;
        if (fabsf(maxabs - 75000.0f) > 1.0f) clamp_bad++;
        printf("[%s] T1 HVX f32->f16 probe: raw64(+75k)=0x%04x raw64(-75k)=0x%04x "
               "clamp(+75k)=0x%04x clamp(-75k)=0x%04x maxabs=%.1f bad=%d\n",
               (clamp_bad == 0) ? "PASS" : "FAIL",
               (unsigned)f16_a[4], (unsigned)f16_a[5],
               (unsigned)f16_b[4], (unsigned)f16_b[5],
               maxabs, clamp_bad);
        if (clamp_bad != 0) fails++;

        free(back64); free(f16_b); free(f16_a); free(src64);
    }

    /* ---- Test 2: ViT HMX W8A16 vs FP32 ref (Q8_0 & Q8_ROW, FFN=528 tail=16, N=24 & 32) ---- */
    {
        const uint32_t D = 144u, H = 2u, HD = 72u, FFN = 528u; /* 528 = 8*64 + 16 tail! */
        const uint32_t P = 4u, G = 4u, MH = 128u, DO = 64u, depth = 2u;
        const uint16_t dtypes[2] = { Q4_VDT_Q8_0, Q4_VDT_Q8_ROW };
        const char    *dnames[2] = { "Q8_0", "Q8_ROW" };
        const size_t   q4v_cap   = 2u * 1024u * 1024u;
        uint8_t *q4v_buf = (uint8_t *)xalloc128(q4v_cap);

        for (int di = 0; di < 2; di++) {
            const size_t q4v_sz = build_syn_q4v(q4v_buf, q4v_cap, depth, D, H, HD, FFN,
                                                P, G, MH, DO, dtypes[di], 0x11220000u + (uint32_t)di,
                                                0.04f, 0.0f);
            /* Test N=24 (4x6 partial 32-row HMX tile, erf) & N=32 (4x8 full 32-row, tanh merger) */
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
                /* Video mode nt=2, 4x4 -> N=32, M=8 */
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

    /* ---- Test 4: Outlier >65504 activation clamp resilience (0 NaN / 0 Inf!) ---- */
    {
        const uint32_t D = 144u, H = 2u, HD = 72u, FFN = 528u;
        const uint32_t P = 4u, G = 4u, MH = 128u, DO = 64u, depth = 1u;
        const uint32_t pw = 4u, ph = 8u, N = 32u, M = 8u, K_still = 3u * P * P;
        const size_t q4v_cap = 2u * 1024u * 1024u;
        uint8_t *q4v_buf = (uint8_t *)xalloc128(q4v_cap);
        float   *patches = (float   *)xalloc128((size_t)N * K_still * sizeof(float));
        float   *out_hmx = (float   *)xalloc128((size_t)M * DO * sizeof(float));

        /* FC1 bias = +80000.0f forces post-GELU ffn_buf > 65504.0f (FP16 max)! */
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
        printf("[%s] T4 Outlier >65504 (FC1 bias=+80000): rc=%d n_out=%lu nonfin=%d\n",
               ok ? "PASS" : "FAIL", r1, (unsigned long)chmx.n_out, nonfin);
        if (!ok) fails++;

        free(out_hmx); free(patches); free(q4v_buf);
    }

    printf("V41 VISION VIT SIM SUMMARY: fails=%d\n", fails);
    return fails ? 1 : 0;
}

int main(int argc, char **argv) {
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
    if (argc >= 2 && strcmp(argv[1], "bench_gate_a3_before") == 0) {
        return run_bench_gate_a3_pmu(0);
    }
    if (argc >= 2 && strcmp(argv[1], "bench_gate_a3_after") == 0) {
        return run_bench_gate_a3_pmu(1);
    }
    if (argc >= 2 && strcmp(argv[1], "bench_t32") == 0) {
        return run_bench_shape(&sess, 1152u, 16u, 72u, 4304u, 4u, 8u, "QWEN4", dump_path, cmp_path);
    }
    if (argc >= 2 && strcmp(argv[1], "bench_mlp_t32") == 0) {
        /* Fast cycle-accurate --timing ViT benchmark (FFN=528 tail=16, exact mod-64 tail!) */
        return run_bench_shape(&sess, 144u, 2u, 72u, 528u, 4u, 8u, "MLP528", dump_path, cmp_path);
    }
    if (argc >= 2 && strcmp(argv[1], "bench_ffn4304") == 0) {
        /* Exact Qwen4 FFN=4304 (tail=16, 9 k_chunks) MLP-dominated cycle-accurate timing probe */
        return run_bench_shape(&sess, 144u, 2u, 72u, 4304u, 4u, 8u, "FFN4304", dump_path, cmp_path);
    }
    if (argc >= 2 && strcmp(argv[1], "bench_t64") == 0) {
        return run_bench_shape(&sess, 1152u, 16u, 72u, 4304u, 8u, 8u, "QWEN4", dump_path, cmp_path);
    }
    return run_full_suite(&sess);
}
