/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * dsp/tests_sim/test_v41_fitq2_rr_sim.c
 *
 * Real-data harness for the V7-FITQ2 W2_LMHEAD + FQ4P5 exact shortlist rerank
 * (rr_ftq2: q4_rr_ftq2_batch_run / q4_fitq2_dot_row_batch_fast).
 *
 * This translation unit #includes ../q4_matmul.c so it can drive the static
 * rr_ftq2 internals directly; link it against every DSP object EXCEPT
 * q4_matmul.o. No weights are embedded: all data is read from files given on
 * the command line (real FQ4P5 lm_head blob, real W2 sidecar, real hidden
 * states).
 *
 * Modes:
 *   quality <lm_head_ftq2.bin> <w2.q4sc> <hid.f32> <n_tok> <cands_out.bin> <n_dump_groups> [n_full_groups]
 *       Host (x86) mode. Runs q4_lm_head_shortlist_w2_batch_f32_v on groups of
 *       8 consecutive real hidden states with top_m = 1024, derives the
 *       shortlists for top_m in {64,128,256,512} (top-k by W2 score, minheap
 *       tie order), and reports whether argmax / top-16 (ids + values) stay
 *       identical to the default top_m = 512 and to top_m = 1024. Direct calls
 *       at 128/256/512 cross-check the derivation. Optionally compares against
 *       the full-vocab exact FQ4P5 argmax (q4_linear_f32) for n_full_groups.
 *       Dumps the real W2 shortlists (heap order) for the first n_dump_groups
 *       groups at top_m in {128,256,512} to cands_out.bin for the sim mode.
 *
 *   pmu <lm_head_ftq2.bin> <hid.f32> <cands.bin> <n_groups>
 *       hexagon-sim --mv81 --timing mode. For M in {1,4,8} x top_m in
 *       {128,256,512}: quantizes the real activations, then times
 *       q4_rr_ftq2_batch_run (cold caches, 8-worker partition executed
 *       sequentially by the stub pool) and reports total pcycles, serial
 *       (sort/dedupe) pcycles, and the max-worker critical path. Every rerank
 *       value is compared bit-for-bit against a frozen verbatim copy of the
 *       original scalar SWAR row kernel, and an FNV-1a hash of all values is
 *       printed for cross-build (before/after) comparison.
 */
#include "../q4_matmul.c"

#include <stdio.h>

#ifdef __hexagon__
#include <fcntl.h>
#include <unistd.h>
#include <hexagon_sim_timer.h>
#include <hexagon_standalone.h>
#endif

static int g_pass = 0;
static int g_fail = 0;

#define RR_CHECK(cond, msg)                                                   \
    do {                                                                      \
        if (cond) {                                                           \
            g_pass++;                                                         \
        } else {                                                              \
            g_fail++;                                                         \
            printf("  [FAIL] line %d: %s\n", __LINE__, (msg));                \
        }                                                                     \
    } while (0)

static void *rr_alloc128_raw(size_t sz) {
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
    return p;
}

#ifdef __hexagon__
static void *rr_alloc128(size_t sz) {
    void *p = rr_alloc128_raw(sz);
    size_t asz = (sz == 0u) ? 128u : ((sz + 127u) & ~(size_t)127u);
    memset(p, 0, asz);
    return p;
}
#endif

static uint8_t *rr_load_file(const char *path, size_t *size_out) {
#ifdef __hexagon__
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        printf("[FATAL] cannot open %s\n", path);
        exit(2);
    }
    off_t sz = lseek(fd, 0, SEEK_END);
    lseek(fd, 0, SEEK_SET);
    if (sz <= 0) {
        printf("[FATAL] empty file %s\n", path);
        exit(2);
    }
    uint8_t *buf = (uint8_t *)rr_alloc128_raw((size_t)sz);
    size_t got = 0u;
    while (got < (size_t)sz) {
        ssize_t n = read(fd, buf + got, (size_t)sz - got);
        if (n <= 0) break;
        got += (size_t)n;
    }
    close(fd);
    if (got != (size_t)sz) {
        printf("[FATAL] short read %s (%lu of %ld)\n", path, (unsigned long)got, (long)sz);
        exit(2);
    }
    *size_out = (size_t)sz;
    return buf;
#else
    FILE *f = fopen(path, "rb");
    if (!f) {
        printf("[FATAL] cannot open %s\n", path);
        exit(2);
    }
    setvbuf(f, NULL, _IONBF, 0);
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); exit(2); }
    long sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        printf("[FATAL] empty file %s\n", path);
        exit(2);
    }
    uint8_t *buf = (uint8_t *)rr_alloc128_raw((size_t)sz);
    size_t got = fread(buf, 1u, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) {
        printf("[FATAL] short read %s (%lu of %ld)\n", path, (unsigned long)got, sz);
        exit(2);
    }
    *size_out = (size_t)sz;
    return buf;
#endif
}

#ifdef __hexagon__
static uint64_t rr_fnv1a(uint64_t h, const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0u; i < n; ++i) {
        h ^= b[i];
        h *= 0x100000001B3ULL;
    }
    return h;
}

/* ---- Frozen verbatim copy of the ORIGINAL (62f3490) trellis row kernel ----
 * Parity oracle only (never timed). PLAIN8 branch omitted (lm_head is FQ4P5). */
static void rr_ref_dot_row_orig(const uint8_t *mat_base, const q4_fitq2_mat_hdr_t *hdr,
                                uint32_t vid, uint32_t r, const int8_t *xq_all,
                                const float *xsc_all, const int32_t *xsum_all,
                                uint32_t b_a8, uint32_t n_blocks, float *val_out) {
    if (vid >= hdr->n_rows) { *val_out = -FLT_MAX; return; }
    float s_row = 0.0f;
    memcpy(&s_row, mat_base + hdr->srow_off + (size_t)vid * 4u, 4u);
    if (!isfinite(s_row)) { *val_out = 0.0f; return; }
    const uint32_t K          = hdr->n_cols;
    const uint32_t kt_per_blk = b_a8 >> 4;
    const int32_t  c256       = q4_fitq2_code_c256(hdr->code_id);
    const int8_t  *xq_p   = xq_all   + (size_t)r * K;
    const float   *xsc_p  = xsc_all  + (size_t)r * n_blocks;
    const int32_t *xsum_p = xsum_all + (size_t)r * n_blocks;
    float y_acc = 0.0f;
    const fitq2_code_t *code = fitq2_code_by_id((int)hdr->code_id);
    if (!code) { *val_out = 0.0f; return; }
    const uint32_t n_kt     = K >> 4;
    const uint32_t r_bands  = (hdr->n_rows + 511u) >> 9;
    const uint32_t band     = vid >> 9;
    const uint32_t lane     = (vid >> 4) & 31u;
    const uint32_t r_tile   = vid & 15u;
    const uint32_t W        = (uint32_t)code->W;
    const uint32_t kS_c     = (uint32_t)code->kS_c;
    const uint32_t L        = (uint32_t)code->L;
    const uint32_t B        = 64u * kS_c;
    const uint32_t wc       = B >> 5;
    const uint32_t f_bits   = (uint32_t)code->f_bits;
    const uint32_t mode_id  = (uint32_t)code->mode_id;
    const uint32_t sc       = (uint32_t)code->sc;
    const uint32_t delta    = (uint32_t)code->delta;
    const int      in_major = (hdr->flags & Q4_FITQ2_FLAG_TILE_INMAJOR) ? 1 : 0;
    const uint8_t  *tiles_base    = mat_base + hdr->tiles_off;
    const size_t    st_stride_b   = (size_t)W * 128u;
    const size_t    kt_stride_u32 = (in_major ? (size_t)r_bands : (size_t)1u) * (size_t)W * 32u;
    const uint32_t *st_base = (const uint32_t *)(tiles_base +
        (in_major ? (size_t)band : (size_t)band * n_kt) * st_stride_b) + lane;
    uint32_t cw0_off[4], cw1_off[4], csh[4];
    for (uint32_t ph = 0u; ph < 4u; ++ph) {
        const uint32_t t         = (r_tile << 2) + ph;
        const uint32_t end_bit   = (t + 1u) * kS_c;
        const uint32_t start_bit = (end_bit + B - L) % B;
        const uint32_t w0        = start_bit >> 5;
        const uint32_t w1        = (w0 + 1u == wc) ? 0u : (w0 + 1u);
        cw0_off[ph] = w0 << 5;
        cw1_off[ph] = w1 << 5;
        csh[ph]     = start_bit & 31u;
    }
    uint32_t fo0 = 0u, fo1 = 0u, fo2 = 0u, fsh1 = 0u;
    if (f_bits == 1u) {
        fo0  = (wc + (r_tile >> 1)) << 5;
        fsh1 = (r_tile & 1u) << 2;
    } else if (f_bits == 2u) {
        fo0  = (wc + r_tile) << 5;
    } else if (f_bits == 3u) {
        const uint32_t g = r_tile >> 1;
        fo0 = (wc + 3u * g) << 5;
        fo1 = fo0 + 32u;
        fo2 = fo0 + 64u;
    } else if (f_bits == 4u) {
        fo0 = (wc + (r_tile << 1)) << 5;
        fo1 = fo0 + 32u;
    }
    for (uint32_t blk = 0u; blk < n_blocks; ++blk) {
        int64_t acc = 0LL;
        const uint32_t kt0 = blk * kt_per_blk;
        for (uint32_t kb = 0u; kb < kt_per_blk; ++kb) {
            const uint32_t  kt     = kt0 + kb;
            const uint32_t *st_u32 = st_base + (size_t)kt * kt_stride_u32;
            uint32_t fw[4] = { 0u, 0u, 0u, 0u };
            if (f_bits == 2u) {
                const uint32_t u = st_u32[fo0];
                fw[0] = (u >> 0) & 0x03030303u;
                fw[1] = (u >> 2) & 0x03030303u;
                fw[2] = (u >> 4) & 0x03030303u;
                fw[3] = (u >> 6) & 0x03030303u;
            } else if (f_bits == 1u) {
                const uint32_t u = st_u32[fo0] >> fsh1;
                fw[0] = (u >> 0) & 0x01010101u;
                fw[1] = (u >> 1) & 0x01010101u;
                fw[2] = (u >> 2) & 0x01010101u;
                fw[3] = (u >> 3) & 0x01010101u;
            } else if (f_bits == 3u) {
                const uint32_t u0 = st_u32[fo0];
                const uint32_t u1 = st_u32[fo1];
                if ((r_tile & 1u) == 0u) {
                    fw[0] = u0 & 0x07070707u;
                    fw[1] = (u0 >> 3) & 0x07070707u;
                    fw[2] = u1 & 0x07070707u;
                    fw[3] = (u1 >> 3) & 0x07070707u;
                } else {
                    const uint32_t u2 = st_u32[fo2];
                    fw[0] = u2 & 0x07070707u;
                    fw[1] = (u2 >> 3) & 0x07070707u;
                    fw[2] = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                    fw[3] = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
                }
            } else if (f_bits == 4u) {
                const uint32_t u0 = st_u32[fo0];
                const uint32_t u1 = st_u32[fo1];
                fw[0] = u0 & 0x0F0F0F0Fu;
                fw[1] = (u0 >> 4) & 0x0F0F0F0Fu;
                fw[2] = u1 & 0x0F0F0F0Fu;
                fw[3] = (u1 >> 4) & 0x0F0F0F0Fu;
            }
            uint32_t qw[4];
            for (uint32_t ph = 0u; ph < 4u; ++ph) {
                uint32_t st = st_u32[cw0_off[ph]];
                if (csh[ph] != 0u) {
                    st = (st << csh[ph]) | (st_u32[cw1_off[ph]] >> (32u - csh[ph]));
                }
                if (L == 24u) st >>= 8u;
                const uint32_t A  = st * FITQ2_K0[ph];
                const uint32_t Bw = st * FITQ2_K1[ph];
                uint32_t cw;
                if (mode_id == FITQ2_MODE_Q3) {
                    cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu);
                } else if (mode_id == FITQ2_MODE_Q2) {
                    cw = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
                } else {
                    cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) +
                         (Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu));
                }
                qw[ph] = sc * cw + delta * fw[ph];
            }
            const uint64_t q01  = (uint64_t)qw[0] | ((uint64_t)qw[1] << 32);
            const uint64_t q23  = (uint64_t)qw[2] | ((uint64_t)qw[3] << 32);
            const uint32_t koff = kt << 4;
            uint64_t a01, a23;
            memcpy(&a01, xq_p + koff,      8u);
            memcpy(&a23, xq_p + koff + 8u, 8u);
#ifdef __hexagon__
            acc = Q6_P_vrmpybsuacc_PP(acc, (int64_t)a01, (int64_t)q01);
            acc = Q6_P_vrmpybsuacc_PP(acc, (int64_t)a23, (int64_t)q23);
#else
            acc = q4_vrmpybsuacc_host(acc, a01, q01);
            acc = q4_vrmpybsuacc_host(acc, a23, q23);
#endif
        }
        const int32_t dot      = (int32_t)(uint32_t)((uint64_t)acc & 0xFFFFFFFFULL) +
                                 (int32_t)(uint32_t)((uint64_t)acc >> 32);
        const int64_t bias256  = (int64_t)xsum_p[blk] * (int64_t)c256;
        const int32_t bias_r_i = (int32_t)(bias256 & 255LL);
        const int32_t bias_q   = (int32_t)((bias256 - (int64_t)bias_r_i) >> 8);
        const float   bias_r   = (float)bias_r_i * (1.0f / 256.0f);
        y_acc += ((float)(dot - bias_q) - bias_r) * xsc_p[blk];
    }
    *val_out = (y_acc * hdr->unit_f32) * s_row;
}
#endif /* __hexagon__ */

static void rr_init_tv_lm(q4_tensor_view_t *tv, q4_tensor_desc_t *td, uint8_t *blob, size_t bsz) {
    q4_fitq2_mat_hdr_t h;
    memcpy(&h, blob, sizeof(h));
    memset(td, 0, sizeof(*td));
    td->byte_size       = bsz;
    td->dims[0]         = h.n_cols;
    td->dims[1]         = h.n_rows;
    td->qtype           = (uint16_t)(Q4_QT_HVX_FITQ2_FQ0P5 + h.code_id);
    td->layout_mode     = Q4_LAYOUT_HVX_FITQ2_32;
    td->fwht_block_size = (h.rot_in > 1u) ? h.rot_in : 0u;
    memset(tv, 0, sizeof(*tv));
    tv->data            = blob;
    tv->desc            = td;
    tv->k_cols          = h.n_cols;
    tv->n_rows          = h.n_rows;
    tv->qtype           = td->qtype;
    tv->layout_mode     = Q4_LAYOUT_HVX_FITQ2_32;
    tv->fwht_block_size = td->fwht_block_size;
}

#define RR_CAND_MAGIC 0x31435252u /* "RRC1" */
#define RR_GROUP_M    8u
#ifndef __hexagon__
static const uint32_t k_dump_tm[3] = { 128u, 256u, 512u };
#endif

/* ========================================================================= */
#ifndef __hexagon__
/* Host quality mode: real top_m losslessness evidence + real shortlist dump. */

/* Minheap tie order used by minheap_push: keep higher score; on equal score keep lower id. */
static int rr_better(float sa, uint32_t ia, float sb, uint32_t ib) {
    return (sa > sb) || (sa == sb && ia < ib);
}

typedef struct { float s; uint32_t id; float v; } rr_c3_t;

static int rr_cmp_w2_desc(const void *a, const void *b) {
    const rr_c3_t *x = (const rr_c3_t *)a, *y = (const rr_c3_t *)b;
    if (rr_better(x->s, x->id, y->s, y->id)) return -1;
    if (rr_better(y->s, y->id, x->s, x->id)) return 1;
    return 0;
}

/* Replicates the entrypoint epilogue: argmax (NaN-skip, tie -> lower id) + top16 minheap. */
static void rr_epilogue(const rr_c3_t *c, uint32_t n, uint32_t *am, float *amv,
                        uint32_t *t16i, float *t16v) {
    float best_v = -1e30f;
    uint32_t best_id = 0u;
    q4_cand_t t16[16];
    uint32_t t16_sz = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        const float val = c[i].v;
        const uint32_t vid = c[i].id;
        if (!isnan(val) && (val > best_v || (val == best_v && vid < best_id))) { best_v = val; best_id = vid; }
        minheap_push(t16, &t16_sz, 16u, val, vid);
    }
    for (uint32_t i = 0u; i < t16_sz; ++i) {
        for (uint32_t k = i + 1u; k < t16_sz; ++k) {
            if (t16[k].score > t16[i].score || (t16[k].score == t16[i].score && t16[k].id < t16[i].id)) {
                q4_cand_t s = t16[i]; t16[i] = t16[k]; t16[k] = s;
            }
        }
        t16i[i] = t16[i].id;
        t16v[i] = t16[i].score;
    }
    for (uint32_t i = t16_sz; i < 16u; ++i) { t16i[i] = 0xFFFFFFFFu; t16v[i] = 0.0f; }
    *am = best_id;
    *amv = best_v;
}

static int run_quality(int argc, char **argv) {
    if (argc < 8) {
        printf("usage: quality <lm_head.bin> <w2.q4sc> <hid.f32> <n_tok> <cands_out.bin> <n_dump_groups> [n_full_groups]\n");
        return 2;
    }
    size_t lm_b = 0u, w2_b = 0u, hid_b = 0u;
    uint8_t *lm  = rr_load_file(argv[2], &lm_b);
    uint8_t *w2  = rr_load_file(argv[3], &w2_b);
    float   *hid = (float *)(void *)rr_load_file(argv[4], &hid_b);
    const uint32_t n_tok_req = (uint32_t)atoi(argv[5]);
    const char *cands_out = argv[6];
    const uint32_t n_dump = (uint32_t)atoi(argv[7]);
    const uint32_t n_full = (argc > 8) ? (uint32_t)atoi(argv[8]) : 0u;

    q4_tensor_desc_t td_lm; q4_tensor_view_t tv_lm;
    rr_init_tv_lm(&tv_lm, &td_lm, lm, lm_b);
    const uint32_t V = tv_lm.n_rows, K = tv_lm.k_cols;
    const uint32_t n_tok_have = (uint32_t)(hid_b / ((size_t)K * sizeof(float)));
    const uint32_t n_tok = (n_tok_req < n_tok_have ? n_tok_req : n_tok_have) & ~(RR_GROUP_M - 1u);
    const uint32_t n_groups = n_tok / RR_GROUP_M;

    q4_tensor_view_t tv_w2;
    memset(&tv_w2, 0, sizeof(tv_w2));
    tv_w2.data         = w2;
    tv_w2.n_rows       = V;
    tv_w2.k_cols       = K;
    tv_w2.qtype        = Q4_QT_HVX_W2_LMHEAD;
    tv_w2.layout_mode  = Q4_LAYOUT_HVX_TILE128_W2;
    tv_w2.plane_off[0] = 0u;
    tv_w2.plane_off[1] = (uint32_t)q4_w2_lmhead_scales_off(V, K);
    RR_CHECK((size_t)tv_w2.plane_off[1] + (size_t)V * 2u <= w2_b, "W2 sidecar size covers tiles+alpha");

    q4_rm_header_t rh; q4_state_desc_t st; q4_engine_ctx_t ctx;
    memset(&rh, 0, sizeof(rh));
    rh.magic = Q4_MAGIC_RM; rh.version = Q4_FORMAT_VERSION; rh.header_bytes = sizeof(rh);
    rh.n_layers = 1u; rh.hidden_size = K; rh.vocab_size = 2048u; rh.n_experts = 4u;
    rh.n_experts_used = 2u; rh.expert_inter_size = 512u; rh.shared_inter_size = 512u;
    rh.rms_norm_eps = 1e-6f; rh.rope_theta = 10000000.0;
    memset(&st, 0, sizeof(st));
    st.rm_header_vaddr = (uint64_t)(uintptr_t)&rh;
    memset(&ctx, 0, sizeof(ctx));
    int rc = q4_engine_init(&ctx, NULL, NULL, &st, NULL, 16u);
    RR_CHECK(rc == Q4_OK, "q4_engine_init");
    if (rc != Q4_OK) return 1;

    printf("=== [QUALITY] real FQ4P5 lm_head V=%u K=%u code=%u, W2 sidecar %lu B, %u real tokens (%u groups x M=8)\n",
           V, K, (unsigned)(tv_lm.qtype - Q4_QT_HVX_FITQ2_FQ0P5), (unsigned long)w2_b, n_tok, n_groups);

    enum { NK = 5 };
    static const uint32_t ks[NK] = { 64u, 128u, 256u, 512u, 1024u };
    const uint32_t TM_MAX = 1024u;
    uint32_t am_eq512[NK] = {0}, t16_eq512[NK] = {0}, t16ids_eq512[NK] = {0};
    uint32_t am_eq1024[NK] = {0}, t16_eq1024[NK] = {0};
    uint32_t direct_ok = 0u, direct_n = 0u;
    uint32_t full_am_ok[NK] = {0}, full_n = 0u;
    uint32_t pos512_hist[6] = {0}; /* position (W2 rank) of exact argmax within 1024 list: <64,<128,<256,<512,<1024 */

    FILE *fo = fopen(cands_out, "wb");
    if (!fo) { printf("[FATAL] cannot create %s\n", cands_out); return 2; }
    const uint32_t ndump = (n_dump < n_groups) ? n_dump : n_groups;
    uint32_t hdrw[6] = { RR_CAND_MAGIC, ndump, RR_GROUP_M, 3u, V, K };
    fwrite(hdrw, sizeof(uint32_t), 6u, fo);
    fwrite(k_dump_tm, sizeof(uint32_t), 3u, fo);

    rr_c3_t *cl = (rr_c3_t *)malloc((size_t)TM_MAX * sizeof(rr_c3_t));
    float *y_full = (n_full > 0u) ? (float *)malloc((size_t)RR_GROUP_M * V * sizeof(float)) : NULL;
    for (uint32_t g = 0u; g < n_groups; ++g) {
        const float *X = hid + (size_t)g * RR_GROUP_M * K;
        uint32_t am[RR_GROUP_M], t16i[RR_GROUP_M * 16u];
        float amv[RR_GROUP_M], t16v[RR_GROUP_M * 16u];
        rc = q4_lm_head_shortlist_w2_batch_f32_v(&ctx, &tv_lm, &tv_w2, X, RR_GROUP_M, 0u, TM_MAX,
                                                 NULL, t16i, t16v, am, amv, 0u, 0u, NULL, 0u);
        RR_CHECK(rc == Q4_OK, "shortlist top_m=1024");
        /* Recover heaps + exact rerank values from the reusable shortlist workspace. */
        const size_t wheaps_b = ((size_t)Q4_DSP_MAX_WORKERS * RR_GROUP_M * TM_MAX * sizeof(q4_cand_t) + 127u) & ~(size_t)127u;
        const size_t heaps_b  = ((size_t)RR_GROUP_M * TM_MAX * sizeof(q4_cand_t) + 127u) & ~(size_t)127u;
        const q4_cand_t *heaps = (const q4_cand_t *)((const uint8_t *)ctx.buf_shortlist_ws + wheaps_b);
        const float     *vals  = (const float *)((const uint8_t *)ctx.buf_shortlist_ws + wheaps_b + heaps_b);
        if (y_full && g < n_full) {
            q4_linear_f32(&ctx, &tv_lm, X, RR_GROUP_M, 0u, V, 0u, y_full, V);
        }
        static uint32_t der_am[NK][RR_GROUP_M], der_t16i[NK][RR_GROUP_M][16];
        static float    der_t16v[NK][RR_GROUP_M][16];
        for (uint32_t r = 0u; r < RR_GROUP_M; ++r) {
            for (uint32_t i = 0u; i < TM_MAX; ++i) {
                cl[i].s  = heaps[(size_t)r * TM_MAX + i].score;
                cl[i].id = heaps[(size_t)r * TM_MAX + i].id;
                cl[i].v  = vals[(size_t)r * TM_MAX + i];
            }
            qsort(cl, TM_MAX, sizeof(rr_c3_t), rr_cmp_w2_desc);
            uint32_t k_am[NK], k_t16i[NK][16];
            float k_amv[NK], k_t16v[NK][16];
            for (uint32_t ki = 0u; ki < NK; ++ki) {
                rr_epilogue(cl, ks[ki], &k_am[ki], &k_amv[ki], k_t16i[ki], k_t16v[ki]);
                der_am[ki][r] = k_am[ki];
                memcpy(der_t16i[ki][r], k_t16i[ki], 64u);
                memcpy(der_t16v[ki][r], k_t16v[ki], 64u);
            }
            /* Sanity: k=1024 derivation equals the entrypoint outputs. */
            RR_CHECK(k_am[NK - 1] == am[r] && memcmp(k_t16i[NK - 1], t16i + r * 16u, 64u) == 0 &&
                     memcmp(k_t16v[NK - 1], t16v + r * 16u, 64u) == 0,
                     "derived top_m=1024 epilogue == entrypoint epilogue");
            for (uint32_t ki = 0u; ki < NK; ++ki) {
                const int ids_eq = memcmp(k_t16i[ki], k_t16i[3], 64u) == 0;
                const int all_eq = ids_eq && memcmp(k_t16v[ki], k_t16v[3], 64u) == 0;
                am_eq512[ki]     += (k_am[ki] == k_am[3]);
                t16_eq512[ki]    += all_eq;
                t16ids_eq512[ki] += ids_eq;
                am_eq1024[ki]    += (k_am[ki] == k_am[NK - 1]);
                t16_eq1024[ki]   += (memcmp(k_t16i[ki], k_t16i[NK - 1], 64u) == 0 &&
                                     memcmp(k_t16v[ki], k_t16v[NK - 1], 64u) == 0);
            }
            {
                uint32_t pos = TM_MAX;
                for (uint32_t i = 0u; i < TM_MAX; ++i) if (cl[i].id == k_am[NK - 1]) { pos = i; break; }
                uint32_t b = (pos < 64u) ? 0u : (pos < 128u) ? 1u : (pos < 256u) ? 2u : (pos < 512u) ? 3u : (pos < 1024u) ? 4u : 5u;
                pos512_hist[b]++;
            }
            if (y_full && g < n_full) {
                const float *yr = y_full + (size_t)r * V;
                float bv = -FLT_MAX; uint32_t bi = 0u;
                for (uint32_t v = 0u; v < V; ++v) if (yr[v] > bv) { bv = yr[v]; bi = v; }
                for (uint32_t ki = 0u; ki < NK; ++ki) full_am_ok[ki] += (k_am[ki] == bi);
                full_n++;
            }
        }
        /* Direct-call cross-check + shortlist dump. */
        if (g < ndump || g < 4u) {
            for (uint32_t ti = 0u; ti < 3u; ++ti) {
                const uint32_t tm = k_dump_tm[ti];
                uint32_t am2[RR_GROUP_M], t16i2[RR_GROUP_M * 16u];
                float amv2[RR_GROUP_M], t16v2[RR_GROUP_M * 16u];
                rc = q4_lm_head_shortlist_w2_batch_f32_v(&ctx, &tv_lm, &tv_w2, X, RR_GROUP_M, 0u, tm,
                                                         NULL, t16i2, t16v2, am2, amv2, 0u, 0u, NULL, 0u);
                RR_CHECK(rc == Q4_OK, "direct shortlist call");
                const size_t wb = ((size_t)Q4_DSP_MAX_WORKERS * RR_GROUP_M * tm * sizeof(q4_cand_t) + 127u) & ~(size_t)127u;
                const q4_cand_t *hp = (const q4_cand_t *)((const uint8_t *)ctx.buf_shortlist_ws + wb);
                /* Direct call at top_m=tm must reproduce the top-k derivation of the 1024 run exactly. */
                const uint32_t kd = ti + 1u; /* ks[1..3] == 128/256/512 */
                for (uint32_t r = 0u; r < RR_GROUP_M; ++r) {
                    const int ok = (am2[r] == der_am[kd][r]) &&
                                   memcmp(t16i2 + r * 16u, der_t16i[kd][r], 64u) == 0 &&
                                   memcmp(t16v2 + r * 16u, der_t16v[kd][r], 64u) == 0;
                    direct_ok += ok;
                    direct_n++;
                }
                if (g < ndump) {
                    for (uint32_t r = 0u; r < RR_GROUP_M; ++r) {
                        const uint32_t hs = tm;
                        fwrite(&hs, sizeof(uint32_t), 1u, fo);
                        for (uint32_t i = 0u; i < tm; ++i) fwrite(&hp[(size_t)r * tm + i].id, sizeof(uint32_t), 1u, fo);
                    }
                }
                (void)amv2;
            }
        }
        if ((g + 1u) % 32u == 0u) printf("  ... %u/%u groups\n", g + 1u, n_groups);
    }
    fclose(fo);
    RR_CHECK(direct_ok == direct_n, "direct top_m=128/256/512 calls == top-k derivation from the 1024 run");
    printf("  direct-call cross-check (top_m=128/256/512 vs derivation): %u/%u rows identical\n", direct_ok, direct_n);

    const uint32_t nr = n_groups * RR_GROUP_M;
    printf("\n  top_m | argmax==@512 | top16(ids+vals)==@512 | top16 ids==@512 | argmax==@1024 | top16==@1024\n");
    for (uint32_t ki = 0u; ki < NK; ++ki) {
        printf("  %5u | %5u/%-5u  | %5u/%-5u           | %5u/%-5u     | %5u/%-5u   | %5u/%-5u\n",
               ks[ki], am_eq512[ki], nr, t16_eq512[ki], nr, t16ids_eq512[ki], nr,
               am_eq1024[ki], nr, t16_eq1024[ki], nr);
    }
    printf("  W2-rank of exact(@1024) argmax: <64:%u  64-127:%u  128-255:%u  256-511:%u  512-1023:%u  (n=%u)\n",
           pos512_hist[0], pos512_hist[1], pos512_hist[2], pos512_hist[3], pos512_hist[4], nr);
    if (full_n) {
        printf("  vs FULL-VOCAB exact FQ4P5 argmax (q4_linear_f32, %u rows):", full_n);
        for (uint32_t ki = 0u; ki < NK; ++ki) printf(" @%u=%u", ks[ki], full_am_ok[ki]);
        printf("\n");
    }
    free(cl); free(y_full);
    q4_engine_destroy(&ctx);
    free(hid); free(w2); free(lm);
    return 0;
}
#endif /* !__hexagon__ */

/* ========================================================================= */
#ifdef __hexagon__
/* ---- Standalone Hexagon-sim runtime stubs (8-worker partition, timed) ---- */
struct q4_dsp_session {
    q4_vtcm_arena_t vtcm;
    q4_dma_ctx_t    dma;
    uint32_t        n_workers;
    int             hmx_avail;
    uint32_t        flags;
};

static int                g_track = 0;
static unsigned long long g_disp_sum  = 0ULL; /* sum of all worker pcycles inside dispatches */
static unsigned long long g_disp_crit = 0ULL; /* sum over dispatches of max-worker pcycles */
static unsigned long long g_disp_min  = 0ULL; /* sum over dispatches of min-worker pcycles */
static unsigned long long g_disp_wall = 0ULL; /* pcycles spent inside dispatch calls */

void q4_dcache_invalidate(const void *p, size_t n) { (void)p; (void)n; }
void q4_dcache_clean(const void *p, size_t n)      { (void)p; (void)n; }
void q4_dcache_flush_inv(const void *p, size_t n)  { (void)p; (void)n; }
void q4_dma_l2fetch_1d(const void *p, uint32_t n)  { (void)p; (void)n; }
void q4_dma_l2fetch_2d(const void *p, uint32_t w, uint32_t h, uint32_t s) {
    (void)p; (void)w; (void)h; (void)s;
}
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
const uint16_t q4_fnt_bmask_64[64] __attribute__((aligned(128))) = {
    1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128,
    1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128
};
int q4_dma_copy_async_1d(q4_dma_ctx_t *d, uint32_t s, void *dst, const void *src, uint32_t n, int sb) {
    (void)d; (void)s; (void)sb;
    memcpy(dst, src, n);
    return Q4_OK;
}
int q4_dma_link_1d(q4_dma_ctx_t *d, uint32_t p, uint32_t n, void *dst, const void *src, uint32_t bytes, int sb) {
    (void)p;
    return q4_dma_copy_async_1d(d, n, dst, src, bytes, sb);
}
int q4_dma_copy_async_1d_va64(q4_dma_ctx_t *d, uint32_t s, void *dst, uint64_t src, uint32_t n, int sb) {
    return q4_dma_copy_async_1d(d, s, dst, (const void *)(uintptr_t)src, n, sb);
}
int q4_dma_link_1d_va64(q4_dma_ctx_t *d, uint32_t p, uint32_t s, void *dst, uint64_t src, uint32_t n, int sb) {
    (void)p;
    return q4_dma_copy_async_1d(d, s, dst, (const void *)(uintptr_t)src, n, sb);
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
uint32_t q4_dma_wait_slot(q4_dma_ctx_t *d, uint32_t slot) { (void)d; (void)slot; return 0u; }
uint32_t q4_dma_wait_all(q4_dma_ctx_t *d) { (void)d; return 0u; }
void q4_pool_dispatch(q4_dsp_session_t *sess, q4_work_fn_t fn, void *arg) {
    uint32_t nw = sess ? sess->n_workers : 1u;
    if (nw == 0u) nw = 1u;
    unsigned long long d0 = hexagon_sim_read_pcycles();
    unsigned long long mx = 0ULL, mn = ~0ULL;
    for (uint32_t w = 0u; w < nw; ++w) {
        unsigned long long c0 = hexagon_sim_read_pcycles();
        fn(arg, w, nw);
        unsigned long long c = hexagon_sim_read_pcycles() - c0;
        if (g_track) g_disp_sum += c;
        if (c > mx) mx = c;
        if (c < mn) mn = c;
    }
    if (g_track) {
        g_disp_crit += mx;
        g_disp_min  += (mn == ~0ULL) ? 0ULL : mn;
        g_disp_wall += hexagon_sim_read_pcycles() - d0;
    }
}
uint32_t q4_session_n_workers(const q4_dsp_session_t *s)      { return s ? s->n_workers : 1u; }
uint32_t q4_session_flags(const q4_dsp_session_t *s)          { return s ? s->flags : 0u; }
uint64_t q4_session_watchdog_limit(const q4_dsp_session_t *s) { (void)s; return 0ULL; }
q4_vtcm_arena_t *q4_session_vtcm(q4_dsp_session_t *s)         { return s ? &s->vtcm : NULL; }
q4_dma_ctx_t    *q4_session_dma(q4_dsp_session_t *s)          { return s ? &s->dma : NULL; }
int  q4_session_lock_hmx(q4_dsp_session_t *s)                 { (void)s; return Q4_ERR_HMX_LOCK; }
void q4_session_unlock_hmx(q4_dsp_session_t *s)               { (void)s; }
int  q4_session_hmx_available(const q4_dsp_session_t *s)      { (void)s; return 0; }
int  q4_session_hmx_submit(q4_dsp_session_t *s, q4_hmx_job_fn_t fn, void *arg) {
    (void)s;
    if (fn) fn(arg);
    return Q4_OK;
}
int  q4_session_hmx_wait(q4_dsp_session_t *s)                 { (void)s; return Q4_OK; }
int  q4_session_abort_requested(const q4_dsp_session_t *s)    { (void)s; return 0; }
void q4_session_set_diag_stage(q4_dsp_session_t *s, uint32_t st) { (void)s; (void)st; }

static volatile uint32_t g_evict_sink = 0u;
static void rr_evict_caches(const uint8_t *buf, size_t n) {
    uint32_t s = 0u;
    for (size_t i = 0u; i < n; i += 64u) s += buf[i];
    g_evict_sink += s;
}

static int run_pmu(int argc, char **argv) {
    if (argc < 6) {
        printf("usage: pmu <lm_head.bin> <hid.f32> <cands.bin> <n_groups> [--no-ref]\n");
        return 2;
    }
    int do_ref = 1, micro_only = 0;
    for (int a = 6; a < argc; ++a) {
        if (strcmp(argv[a], "--no-ref") == 0) do_ref = 0;
        if (strcmp(argv[a], "--micro") == 0)  micro_only = 1;
    }
    size_t lm_b = 0u, hid_b = 0u, cd_b = 0u;
    uint8_t *lm  = rr_load_file(argv[2], &lm_b);
    float   *hid = (float *)(void *)rr_load_file(argv[3], &hid_b);
    uint32_t *cd = (uint32_t *)(void *)rr_load_file(argv[4], &cd_b);
    uint32_t n_groups = (uint32_t)atoi(argv[5]);

    q4_tensor_desc_t td_lm; q4_tensor_view_t tv_lm;
    rr_init_tv_lm(&tv_lm, &td_lm, lm, lm_b);
    const uint32_t V = tv_lm.n_rows, K = tv_lm.k_cols;
    RR_CHECK(cd[0] == RR_CAND_MAGIC && cd[2] == RR_GROUP_M && cd[3] == 3u && cd[4] == V && cd[5] == K,
             "cands header matches lm_head");
    if (n_groups > cd[1]) n_groups = cd[1];
    const uint32_t *tm_list = cd + 6;
    const uint32_t *cbody   = cd + 9;
    size_t grp_words = 0u;
    for (uint32_t ti = 0u; ti < 3u; ++ti) grp_words += (size_t)RR_GROUP_M * (1u + tm_list[ti]);

    q4_fitq2_mat_hdr_t hdr __attribute__((aligned(128)));
    uint32_t b_a8 = 0u, n_blk = 0u;
    const int can = q4_fitq2_can_fast_rerank(&tv_lm, &hdr, &b_a8, &n_blk);
    RR_CHECK(can == 1, "q4_fitq2_can_fast_rerank(real lm_head)");
    if (!can) return 1;
    printf("=== [PMU] real FQ4P5 lm_head V=%u K=%u code=%u W=%u flags=0x%x a8=%u rot_in=%u, %u groups, 8-worker partition (sequential sim)\n",
           (unsigned)V, (unsigned)K, (unsigned)hdr.code_id, (unsigned)hdr.tile_words, (unsigned)hdr.flags,
           (unsigned)b_a8, (unsigned)hdr.rot_in, (unsigned)n_groups);

    struct q4_dsp_session sess;
    memset(&sess, 0, sizeof(sess));
    sess.n_workers = 8u;
    q4_engine_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.sess          = &sess;
    ctx.max_batch_k   = 8u;
    ctx.buf_tmp_a     = (float *)rr_alloc128((size_t)8u * 8192u * sizeof(float));
    ctx.worker_dq     = (float *)rr_alloc128((size_t)8u * 12288u * sizeof(float));
    ctx.act_q8_buf    = (int8_t *)rr_alloc128((size_t)8u * 12288u);
    ctx.act_d_buf     = (float *)rr_alloc128((size_t)8u * 384u * sizeof(float));
    ctx.act_sum_buf   = (int32_t *)rr_alloc128((size_t)8u * 384u * sizeof(int32_t));
    ctx.act_q8_cap_k  = 8u;
    float *xrot = (float *)rr_alloc128((size_t)12288u * sizeof(float));
    const size_t ev_b = (size_t)2u << 20;
    uint8_t *evict = (uint8_t *)rr_alloc128_raw(ev_b);
    for (size_t i = 0u; i < ev_b; i += 64u) evict[i] = (uint8_t)i;

    q4_cand_t *heaps = (q4_cand_t *)rr_alloc128((size_t)RR_GROUP_M * 512u * sizeof(q4_cand_t));
    float *vals = (float *)rr_alloc128((size_t)RR_GROUP_M * 512u * sizeof(float));
    float *vref = (float *)rr_alloc128((size_t)RR_GROUP_M * 512u * sizeof(float));
    const uint8_t *in_signs = (hdr.flags & Q4_FITQ2_FLAG_IN_SIGNS) ? (lm + hdr.insign_off) : NULL;

    /* Pre-quantize group 0 (used by [1-ROW] and group 0 of all M x top_m configs). */
    uint32_t last_q_g = 0xFFFFFFFFu;
    for (uint32_t r = 0u; r < RR_GROUP_M; ++r) {
        q4_fitq2_quant_act_row(hid + (size_t)r * K, K, b_a8, hdr.rot_in, in_signs, 1, xrot,
                               ctx.act_q8_buf + (size_t)r * K,
                               ctx.act_d_buf + (size_t)r * n_blk,
                               ctx.act_sum_buf + (size_t)r * n_blk);
    }
    last_q_g = 0u;
    /* Isolated single-row micro-check: cold vs L1/L2-warm pcycles for nr=1 and nr=8 */
    {
        const uint8_t r8[8] = {0,1,2,3,4,5,6,7};
        float o1[8];
        const uint32_t probe_vid = cbody[1];
        rr_evict_caches(evict, ev_b);
        unsigned long long c0 = hexagon_sim_read_pcycles();
        q4_fitq2_dot_row_batch_fast(lm, &hdr, probe_vid, 1u, r8, ctx.act_q8_buf, ctx.act_d_buf, ctx.act_sum_buf, b_a8, n_blk, o1);
        unsigned long long cold1 = hexagon_sim_read_pcycles() - c0;
        c0 = hexagon_sim_read_pcycles();
        q4_fitq2_dot_row_batch_fast(lm, &hdr, probe_vid, 1u, r8, ctx.act_q8_buf, ctx.act_d_buf, ctx.act_sum_buf, b_a8, n_blk, o1);
        unsigned long long warm1 = hexagon_sim_read_pcycles() - c0;
        rr_evict_caches(evict, ev_b);
        c0 = hexagon_sim_read_pcycles();
        q4_fitq2_dot_row_batch_fast(lm, &hdr, probe_vid, 8u, r8, ctx.act_q8_buf, ctx.act_d_buf, ctx.act_sum_buf, b_a8, n_blk, o1);
        unsigned long long cold8 = hexagon_sim_read_pcycles() - c0;
        c0 = hexagon_sim_read_pcycles();
        q4_fitq2_dot_row_batch_fast(lm, &hdr, probe_vid, 8u, r8, ctx.act_q8_buf, ctx.act_d_buf, ctx.act_sum_buf, b_a8, n_blk, o1);
        unsigned long long warm8 = hexagon_sim_read_pcycles() - c0;
        printf("  [1-ROW] vid=%u: nr=1 cold=%llu warm=%llu (%.1f cyc/kt) | nr=8 cold=%llu warm=%llu (%.1f cyc/kt)\n",
               (unsigned)probe_vid, cold1, warm1, (double)warm1 / 128.0, cold8, warm8, (double)warm8 / 128.0);
    }

    static const uint32_t Ms[3] = { 1u, 4u, 8u };
    const uint32_t n_ti = micro_only ? 1u : 3u;
    const uint32_t tm_cap = micro_only ? 16u : 512u;
    printf("\n   M top_m | tasks uniq | total_pcyc/grp  serial(sort+dedupe)  disp_sum   min_w      max_w(crit)  8T-est | pcyc/uniq | parity  hash\n");
    for (uint32_t mi = 0u; mi < 3u; ++mi) {
        for (uint32_t ti = 0u; ti < n_ti; ++ti) {
            const uint32_t M = Ms[mi], tm_src = tm_list[ti];
            const uint32_t tm = (tm_src > tm_cap) ? tm_cap : tm_src;
            unsigned long long tot = 0ULL, dsum = 0ULL, dcrit = 0ULL, dmin = 0ULL, dwall = 0ULL;
            uint64_t h = 0xCBF29CE484222325ULL;
            uint32_t mism = 0u, n_tasks = 0u, n_uniq_tot = 0u;
            for (uint32_t g = 0u; g < n_groups; ++g) {
                const uint32_t *gb = cbody + (size_t)g * grp_words;
                for (uint32_t tj = 0u; tj < ti; ++tj) gb += (size_t)RR_GROUP_M * (1u + tm_list[tj]);
                q4_rr_ftq2_batch_job_t frj;
                memset(&frj, 0, sizeof(frj));
                uint32_t total = 0u;
                for (uint32_t r = 0u; r < M; ++r) {
                    const uint32_t *rb = gb + (size_t)r * (1u + tm_src);
                    const uint32_t hs = (rb[0] > tm) ? tm : rb[0];
                    for (uint32_t i = 0u; i < hs; ++i) {
                        heaps[(size_t)r * tm + i].id = rb[1 + i];
                        heaps[(size_t)r * tm + i].score = 0.0f;
                    }
                    frj.hsz[r] = hs;
                    frj.off[r] = total;
                    total += hs;
                }
                /* Count unique vids (dedupe ratio) */
                {
                    uint32_t nu = 0u;
                    for (uint32_t r = 0u; r < M; ++r) {
                        for (uint32_t i = 0u; i < frj.hsz[r]; ++i) {
                            const uint32_t v = heaps[(size_t)r * tm + i].id;
                            int dup = 0;
                            for (uint32_t r2 = 0u; r2 < r && !dup; ++r2) {
                                for (uint32_t i2 = 0u; i2 < frj.hsz[r2]; ++i2) {
                                    if (heaps[(size_t)r2 * tm + i2].id == v) { dup = 1; break; }
                                }
                            }
                            nu += !dup;
                        }
                    }
                    n_uniq_tot += nu;
                }
                if (g != last_q_g) {
                    for (uint32_t r = 0u; r < RR_GROUP_M; ++r) {
                        const uint32_t tok = g * RR_GROUP_M + r;
                        q4_fitq2_quant_act_row(hid + (size_t)tok * K, K, b_a8, hdr.rot_in, in_signs, 1, xrot,
                                               ctx.act_q8_buf + (size_t)r * K,
                                               ctx.act_d_buf + (size_t)r * n_blk,
                                               ctx.act_sum_buf + (size_t)r * n_blk);
                    }
                    last_q_g = g;
                }
                frj.mat_base    = lm;
                frj.hdr         = hdr;
                frj.heaps       = heaps;
                frj.n_rows      = M;
                frj.top_m       = tm;
                frj.total_tasks = total;
                frj.b_a8        = b_a8;
                frj.n_blocks    = n_blk;
                frj.xq_all      = ctx.act_q8_buf;
                frj.xsc_all     = ctx.act_d_buf;
                frj.xsum_all    = ctx.act_sum_buf;
                frj.logits_out  = NULL;
                frj.V           = V;
                frj.vals_out    = vals;
                memset(vals, 0, (size_t)RR_GROUP_M * 512u * sizeof(float));
                rr_evict_caches(evict, ev_b);
                g_disp_sum = g_disp_crit = g_disp_min = g_disp_wall = 0ULL;
                g_track = 1;
                unsigned long long c0 = hexagon_sim_read_pcycles();
                q4_rr_ftq2_batch_run(&ctx, &frj);
                unsigned long long c1 = hexagon_sim_read_pcycles() - c0;
                g_track = 0;
                tot += c1; dsum += g_disp_sum; dcrit += g_disp_crit; dmin += g_disp_min; dwall += g_disp_wall;
                n_tasks += total;
                for (uint32_t r = 0u; r < M; ++r) {
                    if (do_ref) {
                        for (uint32_t i = 0u; i < frj.hsz[r]; ++i) {
                            rr_ref_dot_row_orig(lm, &hdr, heaps[(size_t)r * tm + i].id, r,
                                                ctx.act_q8_buf, ctx.act_d_buf, ctx.act_sum_buf,
                                                b_a8, n_blk, &vref[(size_t)r * tm + i]);
                            const float a = vals[(size_t)r * tm + i], b = vref[(size_t)r * tm + i];
                            if (memcmp(&a, &b, 4u) != 0) mism++;
                        }
                    }
                    h = rr_fnv1a(h, vals + (size_t)r * tm, (size_t)frj.hsz[r] * sizeof(float));
                }
            }
            const unsigned long long serial = (tot > dwall) ? (tot - dwall) : 0ULL;
            const unsigned long long est8   = serial + dcrit;
            printf("  %2u %5u | %5u %4u | %12llu  %12llu  %12llu  %9llu  %10llu  %10llu | %9.0f | %s %016llx\n",
                   (unsigned)M, (unsigned)tm, (unsigned)(n_tasks / n_groups), (unsigned)(n_uniq_tot / n_groups),
                   tot / n_groups, serial / n_groups,
                   dsum / n_groups, dmin / n_groups, dcrit / n_groups, est8 / n_groups,
                   (double)dsum / (double)(n_uniq_tot ? n_uniq_tot : 1u),
                   !do_ref ? "HASHONLY" : (mism == 0u ? "BITEXACT" : "MISMATCH"), (unsigned long long)h);
            if (do_ref) RR_CHECK(mism == 0u, "rr_ftq2 values bit-identical to frozen original kernel");
        }
    }
    free(vref); free(vals); free(heaps); free(evict); free(xrot);
    free(ctx.act_sum_buf); free(ctx.act_d_buf); free(ctx.act_q8_buf); free(ctx.worker_dq); free(ctx.buf_tmp_a);
    free(cd); free(hid); free(lm);
    return 0;
}
#endif /* __hexagon__ */

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    int rc = 2;
    if (argc < 2) {
        printf("usage: %s quality|pmu ...\n", argv[0]);
        return 2;
    }
#ifdef __hexagon__
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;
    if (strcmp(argv[1], "pmu") == 0) rc = run_pmu(argc, argv);
#else
    if (strcmp(argv[1], "quality") == 0) rc = run_quality(argc, argv);
#endif
    printf("\nRR_FTQ2 SIM SUMMARY: passed=%d fails=%d\n", g_pass, g_fail);
    return (rc == 0 && g_fail == 0) ? 0 : 1;
}
