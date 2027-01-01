/* SPDX-License-Identifier: Apache-2.0
 *
 * img_hmx_crouton_v2.c — Bare-Metal Hexagon v81/v79 Direct uDMA -> VTCM wgt_crot
 *                        HMX GEMM Engine for Q4_HMX_CROTON_V2 (Q4C2) Weights.
 *
 * Key properties:
 *   - S8_CHAINED & S8_G64: Direct 1D uDMA (srcbypass=1) straight into VTCM
 *     wgt_crot[hslot] & bias_buf[hslot] — ZERO vbuf staging, ZERO online
 *     vlut32, ZERO 4-stage vdeal transpose, ZERO sum_w/l1_w reduction!
 *   - Eliminating vbuf frees up to 2 MiB VTCM, doubling resident M-tile
 *     (64 -> 128+) under identical VTCM budgets with strict #894 4 MiB TLB
 *     page-crossing protection (+8 KiB tail guard on every HMX operand).
 *   - W4_G64_CROT (+ optional SVD-r32/64/128): Zero-transpose HVX nibble
 *     unpack directly into VTCM wgt_crot + compact (p, sum_w) bias rebuild +
 *     fused FP32 low-rank branch Y += (X @ B^T) @ A^T.
 *   - Zero scalar VTCM accesses; zero HVX instructions inside Thread-9 HMX
 *     callback (img_crouton_v2_hmx_cb); zero l2fetch; stack frames <= 512 B.
 */

#include "img_hmx_crouton_v2.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__GNUC__) || defined(__clang__)
#define CV2_NOINLINE __attribute__((noinline))
#else
#define CV2_NOINLINE
#endif

#ifdef __hexagon__
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#ifndef Q4_IMG_SIM_BUILD
#include <hexagon_protos.h>
#include <qurt_memory.h>
#endif
extern void *memalign(size_t alignment, size_t size);
#endif

static void *cv2_alloc_aligned(size_t align, size_t bytes) {
    if (align == 0u || (align & (align - 1u)) != 0u) return NULL;
    if (bytes == 0u) bytes = align;
    size_t sz = 0u;
    if (!q4_img_align_size(bytes, align, &sz)) return NULL;
#ifdef __hexagon__
    void *p = memalign(align, sz);
    if (p) memset(p, 0, sz);
    return p;
#else
    void *p = aligned_alloc(align, sz);
    if (p) memset(p, 0, sz);
    return p;
#endif
}

static inline float cv2_exp2_neg_bias(int8_t bias) {
    if (bias == 0) return 1.0f;
    int32_t e = 127 - (int32_t)bias;
    if (e < 1) e = 1;
    if (e > 254) e = 254;
    uint32_t u = (uint32_t)e << 23;
    float f;
    memcpy(&f, &u, 4u);
    return f;
}

static inline float cv2_f16_to_f32(uint16_t h) {
    return q4_f16_to_f32_bits(h);
}

static inline float cv2_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4u);
    return f;
}

static inline float cv2_read_svd_elem(const uint16_t *p, uint16_t svd_qtype) {
    return (svd_qtype == (uint16_t)Q4_QT_BF16) ? cv2_bf16_to_f32(*p) : cv2_f16_to_f32(*p);
}

/* =========================================================================
 * 1. #894 4 MiB VTCM TLB Page-Safe Direct-uDMA Zero-vbuf Planner
 * ========================================================================= */

int q4_img_cv2_plan_vtcm_etn2(q4_img_cv2_vtcm_layout_t *L,
                              uintptr_t base_va, size_t budget_bytes,
                              uint32_t fmt, uint32_t k_tile,
                              uint32_t n_m64_slots, uint32_t n_k_tiles,
                              uint32_t out_tiles_per_slot) {
    if (!L) return 0;
    memset(L, 0, sizeof(*L));

    const int is_g64 = (fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_G64 ||
                        fmt == (uint32_t)Q4_HMX_CV2_FMT_W4_G64_CROT) ? 1 : 0;
    const int is_w4  = (fmt == (uint32_t)Q4_HMX_CV2_FMT_W4_G64_CROT) ? 1 : 0;

    if (fmt != (uint32_t)Q4_HMX_CV2_FMT_S8_CHAINED && !is_g64) return 0;
    if (out_tiles_per_slot != 1u && (out_tiles_per_slot != 4u || is_g64)) return 0;
    const uint32_t kt_mask = is_g64 ? 255u : 127u;
    const uint32_t kt_cap  = is_g64 ? 1024u : 6144u;
    if (k_tile == 0u || (k_tile & kt_mask) != 0u || k_tile > kt_cap ||
        n_m64_slots == 0u || n_m64_slots > Q4_IMG_GEMM_MAX_M_SLOTS ||
        n_k_tiles == 0u || n_k_tiles > Q4_IMG_GEMM_MAX_K_TILES ||
        (size_t)n_m64_slots * (size_t)n_k_tiles > Q4_IMG_GEMM_MAX_ACT_SLOTS) {
        return 0;
    }

    const size_t   guard = Q4_IMG_VTCM_HMX_GUARD_BYTES;
    const uint32_t ng    = k_tile >> 6;

    L->n_m64_slots        = n_m64_slots;
    L->n_k_tiles          = n_k_tiles;
    L->k_tile             = k_tile;
    L->out_tiles_per_slot = out_tiles_per_slot;
    L->act_slot_bytes     = (size_t)k_tile * 64u;
    if (is_g64) {
        L->wgt_slot_bytes  = (size_t)ng * 4096u;
        L->out_slot_bytes  = (size_t)n_m64_slots * (size_t)ng * 8192u;
        L->bias_slot_bytes = ((size_t)ng * 1024u + 2047u) & ~(size_t)2047u;
    } else {
        L->wgt_slot_bytes  = (size_t)k_tile * 64u;
        L->out_slot_bytes  = (size_t)out_tiles_per_slot * (size_t)n_m64_slots * 8192u;
        L->bias_slot_bytes = 2048u;
    }
    L->w4_raw_slot_bytes = is_w4 ? ((size_t)ng * 2048u) : 0u;
    L->sc_raw_slot_bytes = is_g64 ? ((size_t)ng * 256u) : 256u;

    /* #894 4 MiB TLB guard: no single HMX section (+8 KiB tail guard) may exceed 4 MiB */
    if (L->act_slot_bytes  + guard > Q4_IMG_VTCM_PAGE_BYTES ||
        L->wgt_slot_bytes  + guard > Q4_IMG_VTCM_PAGE_BYTES ||
        L->out_slot_bytes  + guard > Q4_IMG_VTCM_PAGE_BYTES ||
        L->bias_slot_bytes + guard > Q4_IMG_VTCM_PAGE_BYTES) {
        memset(L, 0, sizeof(*L));
        return 0;
    }

    size_t off = 0u;
    const uint32_t n_act = n_m64_slots * n_k_tiles;
    for (uint32_t i = 0u; i < n_act; i++) {
        off = q4_img_vtcm_sec_off(off, L->act_slot_bytes, 4096u, guard, base_va);
        L->off_act[i] = off;
        off += L->act_slot_bytes;
    }
    for (uint32_t i = 0u; i < 2u; i++) {
        off = q4_img_vtcm_sec_off(off, L->wgt_slot_bytes, 4096u, guard, base_va);
        L->off_wgt[i] = off;
        off += L->wgt_slot_bytes;
    }
    for (uint32_t i = 0u; i < 2u; i++) {
        off = q4_img_vtcm_sec_off(off, L->out_slot_bytes, 2048u, guard, base_va);
        L->off_out[i] = off;
        off += L->out_slot_bytes;
    }
    for (uint32_t i = 0u; i < 2u; i++) {
        off = q4_img_vtcm_sec_off(off, L->bias_slot_bytes, 2048u, guard, base_va);
        L->off_bias[i] = off;
        off += L->bias_slot_bytes;
    }

    L->hmx_end = off + guard;
    if (L->hmx_end > budget_bytes) {
        memset(L, 0, sizeof(*L));
        return 0;
    }

    L->total_bytes = L->hmx_end;
    size_t tail_off = q4_img_vtcm_align_va(L->hmx_end, 128u, base_va);
    if (is_w4) {
        /* Tiny W4 nibble ping-pong buffer (half of S8, e.g. 32 KiB for K_tile=1024!) */
        size_t w4_al = (L->w4_raw_slot_bytes + 127u) & ~(size_t)127u;
        if (tail_off + 2u * w4_al > budget_bytes) {
            memset(L, 0, sizeof(*L));
            return 0;
        }
        L->off_w4_raw[0] = tail_off;
        L->off_w4_raw[1] = tail_off + w4_al;
        tail_off        += 2u * w4_al;
        L->zero_vbuf     = 0;
    } else {
        /* ZERO vbuf: uDMA writes directly into off_wgt[0..1] & off_bias[0..1]! */
        L->zero_vbuf = 1;
    }
    /* Tiny ping-pong sidecar slots (256 B..4 KiB each) eliminate multi-MiB CDSP heap mallocs on va40! */
    {
        size_t sc_al = (L->sc_raw_slot_bytes + 127u) & ~(size_t)127u;
        if (tail_off + 2u * sc_al > budget_bytes) {
            memset(L, 0, sizeof(*L));
            return 0;
        }
        L->off_sc_raw[0] = tail_off;
        L->off_sc_raw[1] = tail_off + sc_al;
        L->total_bytes   = tail_off + 2u * sc_al;
    }

    L->valid = 1;
    return 1;
}

int q4_img_cv2_plan_vtcm(q4_img_cv2_vtcm_layout_t *L,
                         uintptr_t base_va, size_t budget_bytes,
                         uint32_t fmt, uint32_t k_tile,
                         uint32_t n_m64_slots, uint32_t n_k_tiles) {
    return q4_img_cv2_plan_vtcm_etn2(L, base_va, budget_bytes, fmt, k_tile,
                                     n_m64_slots, n_k_tiles, 1u);
}

int q4_img_cv2_select_plan_etn2(q4_img_cv2_vtcm_layout_t *L,
                                uintptr_t base_va, size_t budget_bytes,
                                uint32_t fmt, uint32_t M, uint32_t K, uint32_t hdr_k_tile,
                                uint32_t out_tiles_per_slot) {
    if (!L || M == 0u || K == 0u || M > (UINT32_MAX - 63u)) return 0;
    const uint32_t m64_tiles = (uint32_t)(((uint64_t)M + 63ULL) >> 6);
    static const uint32_t nm_cands[14] = {
        48u, 36u, 32u, 24u, 20u, 16u, 12u, 10u, 8u, 6u, 4u, 3u, 2u, 1u
    };

    if (fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_CHAINED) {
        if (hdr_k_tile == 0u || (hdr_k_tile & 127u) != 0u ||
            hdr_k_tile > 6144u || (K % hdr_k_tile) != 0u) {
            return 0;
        }
        const uint32_t kt = hdr_k_tile;
        const uint32_t n_kt_full = K / kt;
        const uint32_t n_kt_hi   = (n_kt_full <= Q4_IMG_GEMM_MAX_K_TILES)
                                 ? n_kt_full : Q4_IMG_GEMM_MAX_K_TILES;
        const uint32_t nkt_opts[2] = { (out_tiles_per_slot == 4u) ? 1u : n_kt_hi, 1u };
        const int      n_opts      = (out_tiles_per_slot == 1u && n_kt_hi > 1u) ? 2 : 1;

        /* Maximize resident M-tile (n_m64_slots) first to minimize weight DDR reads! */
        for (int nmi = 0; nmi < 14; nmi++) {
            uint32_t nm = nm_cands[nmi];
            if (nm > m64_tiles) nm = m64_tiles;
            if (nm == 0u) continue;
            for (int nki = 0; nki < n_opts; nki++) {
                if (q4_img_cv2_plan_vtcm_etn2(L, base_va, budget_bytes, fmt, kt, nm,
                                              nkt_opts[nki], out_tiles_per_slot)) {
                    return 1;
                }
            }
        }
        return 0;
    }

    /* S8_G64 / W4_G64_CROT: choose largest resident M-tile, then largest k_tile in {1024,512,256} */
    if (fmt != (uint32_t)Q4_HMX_CV2_FMT_S8_G64 &&
        fmt != (uint32_t)Q4_HMX_CV2_FMT_W4_G64_CROT) {
        return 0;
    }
    if ((K & 255u) != 0u || out_tiles_per_slot != 1u) return 0;
    static const uint32_t kt_g64_cands[3] = { 1024u, 512u, 256u };
    for (int nmi = 0; nmi < 14; nmi++) {
        uint32_t nm = nm_cands[nmi];
        if (nm > m64_tiles) nm = m64_tiles;
        if (nm == 0u) continue;
        for (int ki = 0; ki < 3; ki++) {
            uint32_t kt = kt_g64_cands[ki];
            if (kt > K) kt = K;
            if ((kt & 255u) != 0u) continue;
            if (q4_img_cv2_plan_vtcm_etn2(L, base_va, budget_bytes, fmt, kt, nm, 1u, 1u)) {
                return 1;
            }
        }
    }
    return 0;
}

int q4_img_cv2_select_plan(q4_img_cv2_vtcm_layout_t *L,
                           uintptr_t base_va, size_t budget_bytes,
                           uint32_t fmt, uint32_t M, uint32_t K, uint32_t hdr_k_tile) {
    return q4_img_cv2_select_plan_etn2(L, base_va, budget_bytes, fmt, M, K, hdr_k_tile, 1u);
}

/* =========================================================================
 * 2. Exact Portable C11 Reference Path (OP_FLAG_REF_C & Non-Hexagon Fallback)
 * ========================================================================= */

static void cv2_fwht64_apply_row(float *dst, const float *src, uint32_t K, uint32_t seed) {
    const uint64_t sign_lo = (seed == Q4_FWHT_SEED_CANONICAL) ? Q4_FWHT_SIGN_LO : 0ULL;
    for (uint32_t k0 = 0u; k0 < K; k0 += 64u) {
        float buf[64];
        for (uint32_t i = 0u; i < 64u; i++) {
            float v = src[k0 + i];
            if ((sign_lo >> i) & 1ULL) v = -v;
            buf[i] = v;
        }
        for (uint32_t step = 1u; step < 64u; step <<= 1) {
            for (uint32_t base = 0u; base < 64u; base += (step << 1)) {
                for (uint32_t j = 0u; j < step; j++) {
                    float a = buf[base + j];
                    float b = buf[base + j + step];
                    buf[base + j]        = a + b;
                    buf[base + j + step] = a - b;
                }
            }
        }
        for (uint32_t i = 0u; i < 64u; i++) dst[k0 + i] = buf[i] * 0.125f;
    }
}

static int cv2_gemm_ref_c(const q4_hmx_cv2_hdr_t *h, const uint8_t *blob,
                          const float *X, float *Y, const float *bias_ddr,
                          uint32_t M, uint32_t y_stride, int accum, float epi_mul) {
    const uint32_t N = h->n_rows;
    const uint32_t K = h->k_cols;
    const int use_fwht = ((h->flags & Q4_HMX_CV2_FLAG_FWHT64) != 0u) ? 1 : 0;
    const float inv_sh = cv2_exp2_neg_bias(h->scale_exp_bias);

    /* #205 [PR192-1]: Overflow-checked ILP32 byte counts before allocation or indexing. */
    size_t k_bytes = 0u, x_bytes = 0u, y_bytes = 0u, svd_z_bytes = 0u;
    if (!q4_img_f32_bytes(1u, (size_t)K, &k_bytes) ||
        !q4_img_f32_bytes((size_t)M, (size_t)K, &x_bytes) ||
        !q4_img_f32_bytes((size_t)M, (size_t)y_stride, &y_bytes)) {
        return Q4_ERR_INVALID_ARG;
    }
    if (h->svd_rank > 0u && !q4_img_f32_bytes((size_t)M, (size_t)h->svd_rank, &svd_z_bytes)) {
        return Q4_ERR_INVALID_ARG;
    }
    (void)x_bytes;
    (void)y_bytes;

    float *x_rot = (float *)cv2_alloc_aligned(128u, k_bytes);
    float *w_row = (float *)cv2_alloc_aligned(128u, k_bytes);
    float *svd_z = (h->svd_rank > 0u)
                 ? (float *)cv2_alloc_aligned(128u, svd_z_bytes)
                 : NULL;
    if (!x_rot || !w_row || (h->svd_rank > 0u && !svd_z)) {
        free(svd_z); free(w_row); free(x_rot);
        return Q4_ERR_INTERNAL;
    }

    if (h->svd_rank > 0u) {
        const uint16_t *b_ptr = (const uint16_t *)(blob + h->svd_b_off);
        for (uint32_t m = 0u; m < M; m++) {
            const float *xm = X + (size_t)m * K;
            for (uint32_t r = 0u; r < h->svd_rank; r++) {
                float acc = 0.0f;
                const uint16_t *br = b_ptr + (size_t)r * K;
                for (uint32_t k = 0u; k < K; k++) {
                    acc += xm[k] * cv2_read_svd_elem(&br[k], h->svd_qtype);
                }
                svd_z[(size_t)m * h->svd_rank + r] = acc;
            }
        }
    }

    const uint16_t *a_ptr = (h->svd_rank > 0u)
                          ? (const uint16_t *)(blob + h->svd_a_off) : NULL;

    for (uint32_t b = 0u; b < h->n_blk64; b++) {
        for (uint32_t local_c = 0u; local_c < 64u; local_c++) {
            const uint32_t row  = b * 64u + local_c;
            const uint32_t half = local_c >> 5;
            const uint32_t c32  = local_c & 31u;

            if (h->fmt == (uint16_t)Q4_HMX_CV2_FMT_S8_CHAINED) {
                const uint32_t kt   = h->k_tile;
                const uint32_t n_g  = kt >> 6;
                const size_t   half_b = (size_t)32u * kt;
                for (uint32_t ki = 0u; ki < h->n_k_chunks; ki++) {
                    const uint32_t unit = b * h->n_k_chunks + ki;
                    const int8_t  *w_crot = (const int8_t *)(blob + h->wgt_off +
                                            (size_t)unit * h->blk_wgt_stride + (size_t)half * half_b);
                    float s_row = 1.0f;
                    if ((h->flags & Q4_HMX_CV2_FLAG_HAS_RAW_STATS) != 0u) {
                        const float *sr = (const float *)(blob + h->stats_off +
                                          (size_t)unit * Q4_HMX_CV2_STATS_BYTES + 512u);
                        s_row = sr[local_c];
                    } else if ((h->flags & Q4_HMX_CV2_FLAG_HAS_SC_EFF) != 0u &&
                               (h->flags & Q4_HMX_CV2_FLAG_HAS_BIAS_HILO) != 0u) {
                        const float    *sc = (const float *)(blob + h->sceff_off +
                                             (size_t)unit * Q4_HMX_CV2_SCEFF_BYTES);
                        const uint32_t *bh = (const uint32_t *)(blob + h->bias_off +
                                             (size_t)unit * Q4_HMX_CV2_BIAS_HILO_BYTES +
                                             (size_t)half * 512u);
                        uint32_t e_hi = bh[c32] >> 10;
                        uint32_t p_sh = (e_hi <= 16u) ? (16u - e_hi) : 0u;
                        s_row = sc[local_c] * ldexpf(1.0f, -(int)p_sh);
                    }
                    for (uint32_t g = 0u; g < n_g; g++) {
                        const int8_t *cg = w_crot + (size_t)g * 2048u;
                        for (uint32_t k = 0u; k < 64u; k++) {
                            int8_t q = cg[q4_hmx_cv2_s8_crot_idx(c32, k)];
                            w_row[ki * kt + g * 64u + k] = (float)q * s_row;
                        }
                    }
                }
            } else if (h->fmt == (uint16_t)Q4_HMX_CV2_FMT_S8_G64) {
                for (uint32_t g = 0u; g < h->n_k_chunks; g++) {
                    const uint32_t unit = b * h->n_k_chunks + g;
                    const int8_t  *cg   = (const int8_t *)(blob + h->wgt_off +
                                          (size_t)unit * 4096u + (size_t)half * 2048u);
                    float s_g = 1.0f;
                    if ((h->flags & Q4_HMX_CV2_FLAG_HAS_RAW_STATS) != 0u) {
                        const float *sr = (const float *)(blob + h->stats_off +
                                          (size_t)unit * Q4_HMX_CV2_STATS_BYTES + 512u);
                        s_g = sr[local_c];
                    } else {
                        const float    *sc = (const float *)(blob + h->sceff_off +
                                             (size_t)unit * Q4_HMX_CV2_SCEFF_BYTES);
                        const uint32_t *bh = (const uint32_t *)(blob + h->bias_off +
                                             (size_t)unit * Q4_HMX_CV2_BIAS_HILO_BYTES +
                                             (size_t)half * 512u);
                        uint32_t e_hi = bh[c32] >> 10;
                        uint32_t p_sh = (e_hi <= 16u) ? (16u - e_hi) : 0u;
                        s_g = sc[local_c] * ldexpf(1.0f, -(int)p_sh);
                    }
                    for (uint32_t k = 0u; k < 64u; k++) {
                        int8_t q = cg[q4_hmx_cv2_s8_crot_idx(c32, k)];
                        w_row[g * 64u + k] = (float)q * s_g;
                    }
                }
            } else { /* Q4_HMX_CV2_FMT_W4_G64_CROT */
                for (uint32_t g = 0u; g < h->n_k_chunks; g++) {
                    const uint32_t unit   = b * h->n_k_chunks + g;
                    const uint8_t *w4_h   = blob + h->wgt_off + (size_t)unit * 2048u + (size_t)half * 1024u;
                    const uint16_t *s_f16 = (const uint16_t *)(blob + h->sceff_off +
                                            (size_t)unit * Q4_HMX_CV2_W4_META_BYTES);
                    float s_g = cv2_f16_to_f32(s_f16[local_c]) * inv_sh;
                    for (uint32_t k = 0u; k < 64u; k++) {
                        uint32_t idx  = q4_hmx_cv2_s8_crot_idx(c32, k);
                        uint32_t k4   = idx >> 7;
                        uint32_t lane = idx & 127u;
                        uint8_t  pk   = w4_h[(size_t)(k4 >> 1) * 128u + lane];
                        uint32_t q4   = (k4 & 1u) ? ((uint32_t)pk >> 4) : ((uint32_t)pk & 0x0Fu);
                        int32_t  s8   = (int32_t)(q4 * 2u) - 15;
                        w_row[g * 64u + k] = (float)s8 * s_g;
                    }
                }
            }

            const float bval = bias_ddr ? bias_ddr[row] : 0.0f;
            for (uint32_t m = 0u; m < M; m++) {
                const float *xm = X + (size_t)m * K;
                const float *xp = xm;
                if (use_fwht) {
                    cv2_fwht64_apply_row(x_rot, xm, K, h->fwht_seed);
                    xp = x_rot;
                }
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                uint32_t k = 0u;
                for (; k + 4u <= K; k += 4u) {
                    s0 += xp[k + 0u] * w_row[k + 0u];
                    s1 += xp[k + 1u] * w_row[k + 1u];
                    s2 += xp[k + 2u] * w_row[k + 2u];
                    s3 += xp[k + 3u] * w_row[k + 3u];
                }
                float acc = (s0 + s1) + (s2 + s3);
                for (; k < K; k++) acc += xp[k] * w_row[k];
                if (h->svd_rank > 0u) {
                    const uint16_t *ar = a_ptr + (size_t)row * h->svd_rank;
                    const float    *zm = svd_z + (size_t)m * h->svd_rank;
                    for (uint32_t r = 0u; r < h->svd_rank; r++) {
                        acc += zm[r] * cv2_read_svd_elem(&ar[r], h->svd_qtype);
                    }
                }
                float val = acc * epi_mul + bval;
                float *dst = &Y[(size_t)m * y_stride + row];
                *dst = accum ? (*dst + val) : val;
            }
        }
    }

    (void)N;
    free(svd_z);
    free(w_row);
    free(x_rot);
    return Q4_OK;
}

/* =========================================================================
 * 3. Hexagon v81/v79 Direct uDMA -> VTCM wgt_crot HMX Execution Engine
 * ========================================================================= */

#ifdef __hexagon__

typedef struct cv2_act_job_s {
    q4_img_session_t *sess;
    const float      *X;
    float            *sx_all;
    uint8_t          *act_crot[Q4_IMG_GEMM_MAX_ACT_SLOTS];
    uint32_t          m_base;
    uint32_t          n_m64;
    uint32_t          mb[Q4_IMG_GEMM_MAX_M_SLOTS];
    uint32_t          k_cols;
    uint32_t          n_kt_pass;
    uint32_t          k0_arr[Q4_IMG_GEMM_MAX_K_TILES];
    uint32_t          kt_arr[Q4_IMG_GEMM_MAX_K_TILES];
    uint32_t          sx_row_stride;
    int               is_g64;
    int               use_fwht;
    uint32_t          fwht_seed;
    uint32_t          fwht_sign_masks[64] __attribute__((aligned(128)));
} cv2_act_job_t;

static void cv2_build_fwht_masks(uint32_t seed, uint32_t masks[64]) {
    const uint64_t lo = (seed == Q4_FWHT_SEED_CANONICAL) ? Q4_FWHT_SIGN_LO : 0ULL;
    for (uint32_t i = 0u; i < 64u; i++) {
        masks[i] = ((lo >> i) & 1ULL) ? 0x80000000u : 0u;
    }
}

static void cv2_act_pack_worker(void *arg, uint32_t wid, uint32_t nw) {
    const cv2_act_job_t *j = (const cv2_act_job_t *)arg;
    const uint32_t n_m64   = j->n_m64;
    const uint32_t n_slots = j->n_kt_pass * n_m64;
    const uint32_t n_tasks = n_slots * 16u;
    uint8_t *scr     = q4_img_session_worker_scr(j->sess, wid);
    float   *l1_f32  = (float   *)(scr +     0u);
    uint8_t *quad_u8 =            (scr + 24576u);
    const uint32_t *sm_ptr = (j->use_fwht && j->fwht_seed != 0u) ? j->fwht_sign_masks : NULL;

    for (uint32_t tid = wid; tid < n_tasks; tid += nw) {
        const uint32_t q    = tid & 15u;
        const uint32_t slot = tid >> 4;
        const uint32_t ki   = (j->n_kt_pass == 1u) ? 0u : (slot / n_m64);
        const uint32_t mi   = (j->n_kt_pass == 1u) ? slot : (slot - ki * n_m64);
        const uint32_t k0   = j->k0_arr[ki];
        const uint32_t kt   = j->kt_arr[ki];
        const uint32_t ng   = kt >> 6;
        const uint32_t m0   = j->m_base + mi * 64u;
        const uint32_t mb   = j->mb[mi];
        float *sx_slot      = j->sx_all + (size_t)slot * 64u * (size_t)j->sx_row_stride;

        for (uint32_t sub = 0u; sub < 4u; sub++) {
            const uint32_t r = q * 4u + sub;
            uint8_t *dst_u8  = quad_u8 + (size_t)sub * kt;
            float   *sx_r    = sx_slot + (size_t)r * j->sx_row_stride;
            if (r < mb) {
                const float *src = j->X + (size_t)(m0 + r) * j->k_cols + k0;
                if (j->use_fwht) {
                    if (j->is_g64) {
                        q4_img_hvx_fwht64_sign_f32_v81(l1_f32, src, sm_ptr, ng);
                        q4_hmx_quant_act_u8_row_v81(l1_f32, ng, dst_u8, sx_r);
                    } else {
                        *sx_r = q4_img_hvx_fwht64_sign_quant_u8_v81(src, dst_u8, l1_f32, sm_ptr, kt);
                    }
                } else if (j->is_g64) {
                    if ((((uintptr_t)src) & 127u) != 0u) {
                        memcpy(l1_f32, src, (size_t)kt * sizeof(float));
                        src = l1_f32;
                    }
                    q4_hmx_quant_act_u8_row_v81(src, ng, dst_u8, sx_r);
                } else {
                    *sx_r = q4_img_hvx_quant_act_u8_tile_v81(src, dst_u8, kt);
                }
            } else {
                memset(dst_u8, 0x80, (size_t)kt);
                if (j->is_g64) memset(sx_r, 0, (size_t)ng * sizeof(float));
                else           *sx_r = 0.0f;
            }
        }
        q4_img_hmx_pack_act_64xK_u8_quad_v81(quad_u8,
                                             j->act_crot[slot] + (size_t)q * 128u,
                                             kt);
    }
}

typedef struct cv2_pipe_s cv2_pipe_t;
typedef struct {
    const cv2_pipe_t *p;
    uint32_t          hslot;
    uint32_t          ki;
    uint32_t          out_bank;
    uint32_t          out_tile_off;
} cv2_hmx_arg_t;

struct __attribute__((aligned(64))) cv2_pipe_s {
    q4_img_session_t *sess;
    q4_dma_ctx_t     *dma;
    uint64_t          blob_va64;
    uint32_t          fmt;
    uint32_t          wgt_off;
    uint32_t          bias_off;
    uint32_t          sceff_off;
    uint32_t          blk_wgt_stride;
    int               is_va40;
    int               use_udma;
    uint8_t          *act_crot[Q4_IMG_GEMM_MAX_ACT_SLOTS];
    uint8_t          *wgt_crot[2];
    uint8_t          *out_crot[2];
    uint32_t         *bias_buf[2];
    uint8_t          *w4_raw[2];
    uint8_t          *sc_vtcm[2];    /* ping-pong VTCM sidecar staging for va40 (0 heap!) */
    float            *sx_all;
    float            *sc_eff_ddr;    /* [n_blk64 * n_k_chunks * 64] or NULL */
    float            *sc_scratch[3]; /* DDR [3][ng_max * 64] for scaled epilogue / W4 */
    const uint8_t    *w4_meta_ddr;   /* DDR W4 compact meta [n_blk64 * n_k_chunks * 256] */
    float            *Y_mbase;
    float            *y_acc_blk;
    const float      *bias_ddr;
    int               is_last_k_pass;
    uint32_t          k_pass;
    uint32_t          n_k_chunks;
    uint32_t          y_stride;
    uint32_t          n_kt_pass;
    uint32_t          k0_arr[Q4_IMG_GEMM_MAX_K_TILES];
    uint32_t          kt_arr[Q4_IMG_GEMM_MAX_K_TILES];
    uint32_t          g_base;        /* starting G64 group index for G64/W4 k_pass */
    uint32_t          ng_pass;       /* groups in current k_pass for G64/W4 */
    uint32_t          sx_row_stride; /* G64: kt_max>>6, S8_CHAINED: 1 */
    uint32_t          b_start;       /* starting blk64 index in Q4C2 blob (0 for full GEMM) */
    uint32_t          n_blk64;       /* number of blk64 tiles to run in this dispatch */
    uint32_t          n_m64;
    uint32_t          mb[Q4_IMG_GEMM_MAX_M_SLOTS];
    uint32_t          orig_accum;
    float             inv_sh;
    float             epi_mul;
    uint32_t          dma_transfers;
    int               hmx_err;
    /* v4.2.1 PR-D1A [F1+F3+F4]: Full-K L2-hot multi-destination split + fused SVD-r32 state */
    uint32_t          split_mode;    /* 0=direct GEMM, 1=split3 QKV, 2=linear1 QKV+SwiGLU */
    uint32_t          b_qkv;         /* qkv_dim >> 6 */
    uint32_t          b_mlp;         /* mlp_dim >> 6 */
    uint32_t          n_tiles;       /* total logical blk64 tiles in full-K schedule */
    float            *y_q_mbase;
    float            *y_k_mbase;
    float            *y_v_mbase;
    float            *y_mlp_mbase;
    uint32_t          y_qkv_stride;
    uint32_t          y_mlp_stride;
    float            *y_blk_a;       /* L2-hot [m_cur, 64] FP32 tile accumulator */
    float            *y_blk_gate;    /* L2-hot [m_cur, 64] FP32 SwiGLU gate hold */
    uint32_t          svd_a_off;
    uint16_t          svd_rank;
    uint16_t          svd_qtype;
    uint8_t          *svd_a_vtcm[2]; /* ping-pong VTCM staging for 64*R*2B va40 A tile */
    const float      *svd_z;         /* [m_cur, R] FP32 (precomputed once per m_base) */
    float            *svd_a_pack[3]; /* [3][R, 64] FP32 rotating in lockstep w/ sc_scratch[3] */
    cv2_hmx_arg_t     hmx_args[2];
    q4_submk_barrier_t bar;
    uint32_t          dma_done_seq __attribute__((aligned(64))); /* F2: DMA-ready release flag */
};

/* Pure-HMX Thread-9 callback (ZERO HVX instructions — audited by build_img_dsp.sh!). */
static __attribute__((noinline)) void img_crouton_v2_hmx_cb(void *arg) {
    const cv2_hmx_arg_t *ha = (const cv2_hmx_arg_t *)arg;
    const cv2_pipe_t    *p  = ha->p;
    const uint32_t hslot    = ha->hslot;
    const uint32_t ki       = ha->ki;
    const uint8_t  *wc      = p->wgt_crot[hslot];
    const uint32_t *bc      = p->bias_buf[hslot];
    uint8_t        *ob      = p->out_crot[ha->out_bank] + (size_t)ha->out_tile_off;

    if (p->fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_CHAINED) {
        const uint32_t kt       = p->kt_arr[ki];
        const uint32_t act_base = ki * p->n_m64;
        for (uint32_t mi = 0u; mi < p->n_m64; mi++) {
            q4_img_hmx_gemm_64x64_k_u8s8_dual_v81(p->act_crot[act_base + mi], wc,
                                                  ob + (size_t)mi * 8192u, bc, kt);
        }
    } else {
        const uint32_t ng       = p->kt_arr[ki] >> 6;
        const uint32_t act_base = ki * p->n_m64;
        const size_t   out_m_b  = (size_t)ng * 8192u;
        for (uint32_t mi = 0u; mi < p->n_m64; mi++) {
            q4_hmx_gemm_64x64_g64_u8s8_dual_v81(p->act_crot[act_base + mi], wc,
                                                ob + (size_t)mi * out_m_b, bc, ng);
        }
    }
}

/* Direct 1D uDMA (srcbypass=1) straight into VTCM wgt_crot[hslot] + bias_buf[hslot]
 * + tiny per-unit sidecar sc_vtcm[hslot] (when va40, eliminating multi-MiB CDSP heap mallocs!). */
static inline int cv2_dma_kick_unit(cv2_pipe_t *p, uint32_t hslot, uint32_t b, uint32_t ki) {
    const uint32_t b_abs  = p->b_start + b;
    const uint32_t slot_w = hslot * 3u;
    const uint32_t slot_b = hslot * 3u + 1u;
    const uint32_t slot_s = hslot * 3u + 2u;

    if (p->fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_CHAINED) {
        const uint32_t unit   = b_abs * p->n_k_chunks + (p->k_pass / p->kt_arr[0] + ki);
        const uint64_t w_va   = p->blob_va64 + (uint64_t)p->wgt_off  + (uint64_t)unit * p->blk_wgt_stride;
        const uint64_t b_va   = p->blob_va64 + (uint64_t)p->bias_off + (uint64_t)unit * Q4_HMX_CV2_BIAS_HILO_BYTES;
        const uint32_t w_len  = p->blk_wgt_stride;
        p->dma_transfers += 2u;
        if (p->use_udma) {
            int rc = p->is_va40
                   ? q4_dma_copy_async_1d_va64(p->dma, slot_w, p->wgt_crot[hslot], w_va, w_len, 1)
                   : q4_dma_copy_async_1d(p->dma, slot_w, p->wgt_crot[hslot], (const void *)(uintptr_t)w_va, w_len, 1);
            if (rc != Q4_OK) return rc;
            rc = p->is_va40
               ? q4_dma_copy_async_1d_va64(p->dma, slot_b, p->bias_buf[hslot], b_va, Q4_HMX_CV2_BIAS_HILO_BYTES, 1)
               : q4_dma_copy_async_1d(p->dma, slot_b, p->bias_buf[hslot], (const void *)(uintptr_t)b_va, Q4_HMX_CV2_BIAS_HILO_BYTES, 1);
            if (rc != Q4_OK) return rc;
            if (p->is_va40 && p->sc_vtcm[hslot]) {
                const uint64_t sc_va = p->blob_va64 + (uint64_t)p->sceff_off + (uint64_t)unit * Q4_HMX_CV2_SCEFF_BYTES;
                p->dma_transfers += 1u;
                return q4_dma_copy_async_1d_va64(p->dma, slot_s, p->sc_vtcm[hslot], sc_va, Q4_HMX_CV2_SCEFF_BYTES, 1);
            }
            return Q4_OK;
        }
        q4_hvx_copy_vecs_v81(p->wgt_crot[hslot], (const void *)(uintptr_t)w_va, w_len >> 7);
        q4_hvx_copy_vecs_v81(p->bias_buf[hslot], (const void *)(uintptr_t)b_va, Q4_HMX_CV2_BIAS_HILO_BYTES >> 7);
        return Q4_OK;
    }

    if (p->fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_G64) {
        const uint32_t u0    = b_abs * p->n_k_chunks + p->g_base;
        const uint64_t w_va  = p->blob_va64 + (uint64_t)p->wgt_off  + (uint64_t)u0 * 4096u;
        const uint64_t b_va  = p->blob_va64 + (uint64_t)p->bias_off + (uint64_t)u0 * 1024u;
        const uint32_t w_len = p->ng_pass * 4096u;
        const uint32_t b_len = p->ng_pass * 1024u;
        p->dma_transfers += 2u;
        if (p->use_udma) {
            int rc = p->is_va40
                   ? q4_dma_copy_async_1d_va64(p->dma, slot_w, p->wgt_crot[hslot], w_va, w_len, 1)
                   : q4_dma_copy_async_1d(p->dma, slot_w, p->wgt_crot[hslot], (const void *)(uintptr_t)w_va, w_len, 1);
            if (rc != Q4_OK) return rc;
            rc = p->is_va40
               ? q4_dma_copy_async_1d_va64(p->dma, slot_b, p->bias_buf[hslot], b_va, b_len, 1)
               : q4_dma_copy_async_1d(p->dma, slot_b, p->bias_buf[hslot], (const void *)(uintptr_t)b_va, b_len, 1);
            if (rc != Q4_OK) return rc;
            if (p->is_va40 && p->sc_vtcm[hslot]) {
                const uint64_t sc_va  = p->blob_va64 + (uint64_t)p->sceff_off + (uint64_t)u0 * Q4_HMX_CV2_SCEFF_BYTES;
                const uint32_t sc_len = p->ng_pass * Q4_HMX_CV2_SCEFF_BYTES;
                p->dma_transfers += 1u;
                return q4_dma_copy_async_1d_va64(p->dma, slot_s, p->sc_vtcm[hslot], sc_va, sc_len, 1);
            }
            return Q4_OK;
        }
        q4_hvx_copy_vecs_v81(p->wgt_crot[hslot], (const void *)(uintptr_t)w_va, w_len >> 7);
        q4_hvx_copy_vecs_v81(p->bias_buf[hslot], (const void *)(uintptr_t)b_va, b_len >> 7);
        return Q4_OK;
    }

    /* Q4_HMX_CV2_FMT_W4_G64_CROT: uDMA compact 2048 B/group pre-croutonized nibbles + 256 B/group meta */
    const uint32_t u0    = b_abs * p->n_k_chunks + p->g_base;
    const uint64_t w_va  = p->blob_va64 + (uint64_t)p->wgt_off + (uint64_t)u0 * 2048u;
    const uint32_t w_len = p->ng_pass * 2048u;
    p->dma_transfers += 1u;
    if (p->use_udma) {
        int rc = p->is_va40
               ? q4_dma_copy_async_1d_va64(p->dma, slot_w, p->w4_raw[hslot], w_va, w_len, 1)
               : q4_dma_copy_async_1d(p->dma, slot_w, p->w4_raw[hslot], (const void *)(uintptr_t)w_va, w_len, 1);
        if (rc != Q4_OK) return rc;
        if (p->is_va40 && p->sc_vtcm[hslot]) {
            const uint64_t sc_va  = p->blob_va64 + (uint64_t)p->sceff_off + (uint64_t)u0 * Q4_HMX_CV2_W4_META_BYTES;
            const uint32_t sc_len = p->ng_pass * Q4_HMX_CV2_W4_META_BYTES;
            p->dma_transfers += 1u;
            return q4_dma_copy_async_1d_va64(p->dma, slot_s, p->sc_vtcm[hslot], sc_va, sc_len, 1);
        }
        return Q4_OK;
    }
    q4_hvx_copy_vecs_v81(p->w4_raw[hslot], (const void *)(uintptr_t)w_va, w_len >> 7);
    return Q4_OK;
}

/* Zero-transpose HVX nibble expand for pre-croutonized W4_G64_CROT:
 * Expands 8 packed 128B nibble vectors -> 16 exact HMX weight.b S8 vectors (2*q - 15)
 * straight into VTCM wgt_crot (ZERO 4-stage vdeal transpose, ZERO sum_w/l1_w!). */
static inline void cv2_w4_expand_crot_1k_to_2k_hvx(const uint8_t *src_1k_vtcm,
                                                   uint8_t *dst_2k_vtcm) {
    const HVX_Vector mask_lo = Q6_V_vsplat_R(0x0F0F0F0Fu);
    const HVX_Vector bias_15 = Q6_V_vsplat_R(0x0F0F0F0Fu);
    const HVX_Vector *sv = (const HVX_Vector *)src_1k_vtcm;
    HVX_Vector       *dv = (HVX_Vector       *)dst_2k_vtcm;
    #pragma clang loop unroll(disable)
    for (uint32_t i = 0u; i < 8u; i++) {
        HVX_Vector pk = sv[i];
        HVX_Vector lo = Q6_V_vand_VV(pk, mask_lo);
        HVX_Vector hi = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(pk, 4), mask_lo);
        HVX_Vector sl = Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(lo, lo), bias_15);
        HVX_Vector sh = Q6_Vb_vsub_VbVb(Q6_Vb_vadd_VbVb(hi, hi), bias_15);
        dv[2u * i + 0u] = sl;
        dv[2u * i + 1u] = sh;
    }
}

/* v4.2.1 PR-D1A [F2]: Vectorized W4_G64_CROT weights + bias_hilo + sc_eff
 * (ZERO transpose, ZERO scalar loop, ZERO VTCM->DDR meta/bias staging copies!). */
static CV2_NOINLINE void cv2_w4_prep_groups_ki(const cv2_pipe_t *p, uint32_t b_abs,
                                               uint32_t g_base, uint32_t ng,
                                               uint32_t hslot, uint32_t sc_slot,
                                               uint32_t wid, uint32_t nw) {
    const float scale_base = p->inv_sh * p->epi_mul;

    if (ng >= nw) {
        /* 1 group (both 32-col halves + 64-ch meta/bias) per task -> 100% balanced on 8T for ng=8/16! */
        for (uint32_t gl = wid; gl < ng; gl += nw) {
            const uint32_t unit   = b_abs * p->n_k_chunks + g_base + gl;
            const uint8_t *src_w4 = p->w4_raw[hslot]   + (size_t)gl * 2048u;
            uint8_t       *dst_s8 = p->wgt_crot[hslot] + (size_t)gl * 4096u;
            cv2_w4_expand_crot_1k_to_2k_hvx(src_w4 +    0u, dst_s8 +    0u);
            cv2_w4_expand_crot_1k_to_2k_hvx(src_w4 + 1024u, dst_s8 + 2048u);

            const void *meta_ptr = (p->is_va40 && p->sc_vtcm[hslot])
                                 ? (const void *)(p->sc_vtcm[hslot] + (size_t)gl * Q4_HMX_CV2_W4_META_BYTES)
                                 : (const void *)(p->w4_meta_ddr    + (size_t)unit * Q4_HMX_CV2_W4_META_BYTES);
            uint32_t   *dst_bias = p->bias_buf[hslot]      + (size_t)gl * 256u;
            float      *dst_sc   = p->sc_scratch[sc_slot]  + (size_t)gl * 64u;
            q4_img_hvx_cv2_w4_prep_meta64_v81(meta_ptr, dst_bias, dst_sc, scale_base);
        }
        return;
    }

    /* Small ng (e.g. ng=4 on 8T): split half0/half1 across workers; half==0 runs 64-ch HVX meta! */
    const uint32_t n_tasks = ng * 2u;
    for (uint32_t tid = wid; tid < n_tasks; tid += nw) {
        const uint32_t half   = tid & 1u;
        const uint32_t gl     = tid >> 1;
        const uint8_t *src_w4 = p->w4_raw[hslot]   + (size_t)gl * 2048u + (size_t)half * 1024u;
        uint8_t       *dst_s8 = p->wgt_crot[hslot] + (size_t)gl * 4096u + (size_t)half * 2048u;
        cv2_w4_expand_crot_1k_to_2k_hvx(src_w4, dst_s8);

        if (half == 0u) {
            const uint32_t unit  = b_abs * p->n_k_chunks + g_base + gl;
            const void *meta_ptr = (p->is_va40 && p->sc_vtcm[hslot])
                                 ? (const void *)(p->sc_vtcm[hslot] + (size_t)gl * Q4_HMX_CV2_W4_META_BYTES)
                                 : (const void *)(p->w4_meta_ddr    + (size_t)unit * Q4_HMX_CV2_W4_META_BYTES);
            uint32_t   *dst_bias = p->bias_buf[hslot]     + (size_t)gl * 256u;
            float      *dst_sc   = p->sc_scratch[sc_slot] + (size_t)gl * 64u;
            q4_img_hvx_cv2_w4_prep_meta64_v81(meta_ptr, dst_bias, dst_sc, scale_base);
        }
    }
}

static inline void cv2_w4_prep_groups(const cv2_pipe_t *p, uint32_t b,
                                      uint32_t hslot, uint32_t sc_slot,
                                      uint32_t wid, uint32_t nw) {
    cv2_w4_prep_groups_ki(p, p->b_start + b, p->g_base, p->ng_pass, hslot, sc_slot, wid, nw);
}

static inline const float *cv2_get_sc_chained(const cv2_pipe_t *p, uint32_t b, uint32_t ki,
                                              uint32_t hslot, uint32_t sc_slot) {
    if (p->is_va40 && p->sc_vtcm[hslot]) {
        float *dst = p->sc_scratch[sc_slot];
        q4_hvx_copy_vecs_v81(dst, p->sc_vtcm[hslot], Q4_HMX_CV2_SCEFF_BYTES >> 7);
        if (p->epi_mul != 1.0f) {
            q4_hvx_vec_scale_copy_f32_v81(dst, dst, p->epi_mul, 64u);
        }
        return dst;
    }
    const uint32_t unit = (p->b_start + b) * p->n_k_chunks + (p->k_pass / p->kt_arr[0] + ki);
    const float   *base = p->sc_eff_ddr + (size_t)unit * 64u;
    if (p->epi_mul == 1.0f) return base;
    float *dst = p->sc_scratch[sc_slot];
    q4_hvx_vec_scale_copy_f32_v81(dst, base, p->epi_mul, 64u);
    return dst;
}

static inline const float *cv2_get_sc_g64(const cv2_pipe_t *p, uint32_t b,
                                          uint32_t hslot, uint32_t sc_slot) {
    const uint32_t n_floats = p->ng_pass * 64u;
    if (p->is_va40 && p->sc_vtcm[hslot]) {
        float *dst = p->sc_scratch[sc_slot];
        q4_hvx_copy_vecs_v81(dst, p->sc_vtcm[hslot], (p->ng_pass * Q4_HMX_CV2_SCEFF_BYTES) >> 7);
        if (p->epi_mul != 1.0f) {
            q4_hvx_vec_scale_copy_f32_v81(dst, dst, p->epi_mul, n_floats);
        }
        return dst;
    }
    const uint32_t u0   = (p->b_start + b) * p->n_k_chunks + p->g_base;
    const float   *base = p->sc_eff_ddr + (size_t)u0 * 64u;
    if (p->epi_mul == 1.0f) return base;
    float *dst = p->sc_scratch[sc_slot];
    q4_hvx_vec_scale_copy_f32_v81(dst, base, p->epi_mul, n_floats);
    return dst;
}

static CV2_NOINLINE void cv2_epi_chained_rows(const cv2_pipe_t *p, uint32_t b,
                                              uint32_t hslot, const float *sc_w, uint32_t ki,
                                              uint32_t wid, uint32_t nw) {
    const float   *sx_ki     = p->sx_all + (size_t)(ki * p->n_m64) * 64u;
    const uint8_t *out_base  = p->out_crot[hslot];
    const int      use_l2    = (p->n_kt_pass > 1u && p->y_acc_blk != NULL) ? 1 : 0;
    const int      is_end_ki = (ki + 1u == p->n_kt_pass) ? 1 : 0;
    const int      do_acc_y  = (p->k_pass > 0u || p->orig_accum) ? 1 : 0;
    const uint32_t n0        = b << 6;
    const float   *bias_n0   = (is_end_ki && p->is_last_k_pass && p->bias_ddr)
                             ? (p->bias_ddr + n0) : NULL;
    float         *Y_n0      = p->Y_mbase + n0;
    const uint32_t y_str     = p->y_stride;
    const uint32_t y_str_b   = y_str * (uint32_t)sizeof(float);
    const uint32_t dir_flag  = do_acc_y ? 0x40000000u : 0u;
    const uint32_t l2_flag   = (ki > 0u) ? 0x40000000u : 0u;
    const uint32_t n_tasks   = p->n_m64 * 16u;

    for (uint32_t tid = wid; tid < n_tasks; tid += nw) {
        const uint32_t mi = tid >> 4;
        const uint32_t q  = tid & 15u;
        const uint32_t mb = p->mb[mi];
        const uint32_t r0 = q * 4u;
        if (r0 >= mb) continue;

        const uint32_t n_rows = (mb - r0 >= 4u) ? 4u : (mb - r0);
        const float   *sx_m   = sx_ki + (size_t)mi * 64u;
        const uint8_t *om     = out_base + (size_t)mi * 8192u + (size_t)q * 128u;
        float         *y_r0   = Y_n0 + (size_t)(mi * 64u + r0) * y_str;

        if (!use_l2) {
            q4_img_hmx_epi_u8s8_quad64_f32_nt_v81(om, sc_w, sx_m + r0, y_r0,
                                                  y_str_b, n_rows | dir_flag, bias_n0);
            continue;
        }
        float *acc0 = p->y_acc_blk + (size_t)(mi * 64u + r0) * 64u;
        q4_img_hmx_epi_u8s8_quad64_f32_nt_v81(om, sc_w, sx_m + r0, acc0,
                                              64u * (uint32_t)sizeof(float), n_rows | l2_flag, NULL);
        if (is_end_ki) {
            for (uint32_t s = 0u; s < n_rows; s++) {
                float       *dst = y_r0 + (size_t)s * y_str;
                const float *src = acc0 + (size_t)s * 64u;
                for (uint32_t c = 0u; c < 64u; c++) {
                    float v = src[c] + (bias_n0 ? bias_n0[c] : 0.0f);
                    dst[c]  = do_acc_y ? (dst[c] + v) : v;
                }
            }
        }
    }
}

static CV2_NOINLINE void cv2_epi_g64_rows(const cv2_pipe_t *p, uint32_t b,
                                          uint32_t hslot, const float *sc_w,
                                          uint32_t wid, uint32_t nw) {
    const uint32_t ng       = p->ng_pass;
    const uint8_t *out_base = p->out_crot[hslot];
    const size_t   out_m_b  = (size_t)ng * 8192u;
    const int      do_acc_y = (p->k_pass > 0u || p->orig_accum) ? 1 : 0;
    const uint32_t n0       = b << 6;
    const float   *bias_n0  = (p->is_last_k_pass && p->bias_ddr) ? (p->bias_ddr + n0) : NULL;
    float         *Y_n0     = p->Y_mbase + n0;
    const uint32_t y_str    = p->y_stride;
    const uint32_t ng_word  = ng | (do_acc_y ? 0x80000000u : 0u);
    const uint32_t n_tasks  = p->n_m64 * 16u;

    for (uint32_t tid = wid; tid < n_tasks; tid += nw) {
        const uint32_t mi = tid >> 4;
        const uint32_t q  = tid & 15u;
        const uint32_t mb = p->mb[mi];
        const uint32_t r0 = q * 4u;
        if (r0 >= mb) continue;

        const float   *sx_m = p->sx_all + (size_t)mi * 64u * ng;
        const uint8_t *om   = out_base + (size_t)mi * out_m_b + (size_t)q * 128u;
        const float   *sx_ptrs[4];
        float         *y0_ptrs[4];
        float         *y1_ptrs[4];
        for (uint32_t s = 0u; s < 4u; s++) {
            uint32_t r = r0 + s;
            sx_ptrs[s] = (r < mb) ? (sx_m + (size_t)r * ng) : sx_m;
            if (r >= mb) {
                y0_ptrs[s] = NULL;
                y1_ptrs[s] = NULL;
            } else {
                float *yr  = Y_n0 + (size_t)(mi * 64u + r) * y_str;
                y0_ptrs[s] = yr;
                y1_ptrs[s] = yr + 32u;
            }
        }
        q4_hmx_epi_u8s8_quad_half_f32_v81(om,         sc_w,       sx_ptrs, y0_ptrs, ng_word);
        q4_hmx_epi_u8s8_quad_half_f32_v81(om + 4096u, sc_w + 32u, sx_ptrs, y1_ptrs, ng_word);
        if (bias_n0) {
            for (uint32_t s = 0u; s < 4u && (r0 + s) < mb; s++) {
                float *yr = Y_n0 + (size_t)(mi * 64u + r0 + s) * y_str;
                for (uint32_t c = 0u; c < 64u; c++) yr[c] += bias_n0[c];
            }
        }
    }
}

/* Overlapped Direct-uDMA + HMX + HVX Epilogue Worker (ZERO online weight-pack!) */
static inline void cv2_pipe_record_err(cv2_pipe_t *p, int err) {
    if (err == Q4_OK) return;
    int expected = Q4_OK;
    (void)__atomic_compare_exchange_n(&p->hmx_err, &expected, err, 0,
                                      __ATOMIC_RELEASE, __ATOMIC_RELAXED);
}

static inline int cv2_pipe_collect_err(const cv2_pipe_t *p) {
    int err = __atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE);
    if (err == Q4_OK) {
        int berr = (int)__atomic_load_n(&p->bar.err_code, __ATOMIC_ACQUIRE);
        if (berr != Q4_OK) err = berr;
    }
    return err;
}

static void cv2_pipe_worker(void *arg, uint32_t wid, uint32_t nw) {
    cv2_pipe_t    *p       = (cv2_pipe_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    const uint32_t n_kt    = (p->fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_CHAINED) ? p->n_kt_pass : 1u;
    const uint32_t total   = p->n_blk64 * n_kt;
    const int      is_w4   = (p->fmt == (uint32_t)Q4_HMX_CV2_FMT_W4_G64_CROT) ? 1 : 0;
    uint32_t seq = 0u;

    /* Single-thread fast path (hexagon-sim 1T or 1-worker session) */
    if (n_other == 0u) {
        uint32_t b = 0u, ki = 0u;
        for (uint32_t st = 0u; st < total; st++) {
            const uint32_t cur = st & 1u;
            const uint32_t nxt = cur ^ 1u;
            uint32_t b_n = b, ki_n = ki + 1u;
            if (ki_n == n_kt) { ki_n = 0u; b_n++; }

            if (p->use_udma) (void)q4_dma_wait_all(p->dma);
            const float *sc_cur = NULL;
            if (is_w4) {
                cv2_w4_prep_groups(p, b, cur, 0u, 0u, 1u);
                sc_cur = p->sc_scratch[0];
            } else if (p->fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_CHAINED) {
                sc_cur = cv2_get_sc_chained(p, b, ki, cur, 0u);
            } else {
                sc_cur = cv2_get_sc_g64(p, b, cur, 0u);
            }
            if (st + 1u < total) {
                int drc = cv2_dma_kick_unit(p, nxt, b_n, ki_n);
                if (drc != Q4_OK) { p->hmx_err = drc; break; }
            }
            p->hmx_args[cur].ki           = ki;
            p->hmx_args[cur].out_bank     = cur;
            p->hmx_args[cur].out_tile_off = 0u;
            int hrc = q4_img_session_hmx_submit(p->sess, img_crouton_v2_hmx_cb, (void *)&p->hmx_args[cur]);
            if (hrc == Q4_OK) hrc = q4_img_session_hmx_wait(p->sess);
            if (hrc != Q4_OK) { p->hmx_err = hrc; break; }

            if (p->fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_CHAINED) {
                cv2_epi_chained_rows(p, b, cur, sc_cur, ki, 0u, 1u);
            } else {
                cv2_epi_g64_rows(p, b, cur, sc_cur, 0u, 1u);
            }
            b = b_n; ki = ki_n;
        }
        return;
    }

    /* Multi-worker overlapped pipeline: uDMA(st+1) || HMX(st) || HVX_Epi(st-1)! */
    if (wid == 0u && p->use_udma) (void)q4_dma_wait_all(p->dma);
    {
        int brc = q4_submk_barrier(&p->bar, wid, n_other, &seq);
        if (brc != Q4_OK) { cv2_pipe_record_err(p, brc); return; }
    }
    if (is_w4) {
        cv2_w4_prep_groups(p, 0u, 0u, 0u, wid, nw);
        int brc = q4_submk_barrier(&p->bar, wid, n_other, &seq);
        if (brc != Q4_OK) { cv2_pipe_record_err(p, brc); return; }
    }

    uint32_t b = 0u, ki = 0u;
    uint32_t b_p = 0u, ki_p = 0u;
    uint32_t sc_cur_idx = 0u, sc_next_idx = 1u;
    uint32_t st_done = 0u;
    const float *sc_prev_ptr = NULL;

    for (uint32_t st = 0u; st < total; st++) {
        const uint32_t cur = st & 1u;
        const uint32_t nxt = cur ^ 1u;
        uint32_t b_n = b, ki_n = ki + 1u;
        if (ki_n == n_kt) { ki_n = 0u; b_n++; }

        const int need_sc_stage = (!is_w4 && ((p->is_va40 && p->sc_vtcm[cur]) || p->epi_mul != 1.0f)) ? 1 : 0;
        const float *sc_cur_ptr = NULL;
        if (is_w4 || need_sc_stage) {
            sc_cur_ptr = p->sc_scratch[sc_cur_idx];
        } else if (p->fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_CHAINED) {
            const uint32_t unit = (p->b_start + b) * p->n_k_chunks + (p->k_pass / p->kt_arr[0] + ki);
            sc_cur_ptr = p->sc_eff_ddr + (size_t)unit * 64u;
        } else {
            const uint32_t u0 = (p->b_start + b) * p->n_k_chunks + p->g_base;
            sc_cur_ptr = p->sc_eff_ddr + (size_t)u0 * 64u;
        }

        int sub_rc = Q4_OK;
        if (wid == 0u) {
            if (need_sc_stage) {
                if (p->fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_CHAINED) {
                    (void)cv2_get_sc_chained(p, b, ki, cur, sc_cur_idx);
                } else {
                    (void)cv2_get_sc_g64(p, b, cur, sc_cur_idx);
                }
            }
            if (st + 1u < total) {
                int drc = cv2_dma_kick_unit(p, nxt, b_n, ki_n);
                if (drc != Q4_OK) cv2_pipe_record_err(p, drc);
            }
            p->hmx_args[cur].ki           = ki;
            p->hmx_args[cur].out_bank     = cur;
            p->hmx_args[cur].out_tile_off = 0u;
            sub_rc = q4_img_session_hmx_submit(p->sess, img_crouton_v2_hmx_cb, (void *)&p->hmx_args[cur]);
        }

        if (st > 0u) {
            if (p->fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_CHAINED) {
                cv2_epi_chained_rows(p, b_p, nxt, sc_prev_ptr, ki_p, wid, nw);
            } else {
                cv2_epi_g64_rows(p, b_p, nxt, sc_prev_ptr, wid, nw);
            }
        }

        /* v4.2.1 PR-D1A [F2]: Overlap W4_G64_CROT prep(st+1) BEHIND HMX(st)!
         * uDMA(st+1) (~18-36 KiB) writes w4_raw[nxt]/sc_vtcm[nxt], and w4_prep(st+1)
         * writes wgt_crot[nxt]/bias_buf[nxt]/sc_scratch[sc_next_idx] — 100% disjoint from
         * both HMX(st) (bank cur) and epi(st-1) (out_crot[nxt], sc_prev_ptr)!
         * Cuts w4_prep AND 1 full barrier off the HMX critical path! */
        if (is_w4 && st + 1u < total) {
            const uint32_t target_seq = st + 1u;
            int timed_out = 0;
            if (wid == 0u) {
                if (p->use_udma) (void)q4_dma_wait_all(p->dma);
                __atomic_store_n(&p->dma_done_seq, target_seq, __ATOMIC_RELEASE);
            } else {
                uint32_t spins = 0u;
                while (__atomic_load_n(&p->dma_done_seq, __ATOMIC_ACQUIRE) < target_seq) {
                    if (++spins > 50000000u) {
                        timed_out = 1;
                        cv2_pipe_record_err(p, Q4_ERR_WATCHDOG);
                        q4_submk_barrier_set_err(&p->bar, Q4_ERR_WATCHDOG);
                        break;
                    }
                    __asm__ volatile("pause(#4)" ::: "memory");
                }
            }
            if (!timed_out && __atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) == Q4_OK) {
                cv2_w4_prep_groups(p, b_n, nxt, sc_next_idx, wid, nw);
            }
        }

        if (wid == 0u) {
            int wrc = (sub_rc == Q4_OK) ? q4_img_session_hmx_wait(p->sess) : sub_rc;
            if (wrc != Q4_OK) cv2_pipe_record_err(p, wrc);
            if (!is_w4 && p->use_udma && st + 1u < total) (void)q4_dma_wait_all(p->dma);
        }
        {
            int brc = q4_submk_barrier(&p->bar, wid, n_other, &seq);
            if (brc != Q4_OK) { cv2_pipe_record_err(p, brc); break; }
        }
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;

        sc_prev_ptr = sc_cur_ptr;
        b_p = b; ki_p = ki;
        b = b_n; ki = ki_n;
        sc_cur_idx  = sc_next_idx;
        sc_next_idx = (sc_next_idx == 2u) ? 0u : (sc_next_idx + 1u);
        st_done = st + 1u;
    }

    if (st_done == total && total > 0u && sc_prev_ptr != NULL &&
        __atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) == Q4_OK) {
        if (p->fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_CHAINED) {
            cv2_epi_chained_rows(p, b_p, (total - 1u) & 1u, sc_prev_ptr, ki_p, wid, nw);
        } else {
            cv2_epi_g64_rows(p, b_p, (total - 1u) & 1u, sc_prev_ptr, wid, nw);
        }
    }
}

_Static_assert(offsetof(q4_img_svd_proj_b_4x4_arg_t, k_chunk) == 24u,
               "q4_img_svd_proj_b_4x4_arg_t k_chunk offset mismatch");
_Static_assert(offsetof(q4_img_svd_proj_b_4x4_arg_t, epi_mul) == 32u,
               "q4_img_svd_proj_b_4x4_arg_t epi_mul offset mismatch");
_Static_assert(offsetof(q4_img_svd_accum_a_4x64_arg_t, rank) == 20u,
               "q4_img_svd_accum_a_4x64_arg_t rank offset mismatch");
_Static_assert(offsetof(q4_img_svd_accum_a_4x64_arg_t, n_rows) == 24u,
               "q4_img_svd_accum_a_4x64_arg_t n_rows offset mismatch");

static int cv2_read_hdr_safe(q4_img_session_t *sess, uint64_t va64, int is_va40,
                             q4_hmx_cv2_hdr_t *out_hdr) {
    if (!is_va40) {
        memcpy(out_hdr, (const void *)(uintptr_t)va64, sizeof(*out_hdr));
        return Q4_OK;
    }
    q4_vtcm_arena_t *vtcm = q4_img_session_vtcm(sess);
    q4_dma_ctx_t    *dma  = q4_img_session_dma(sess);
    if (!vtcm || !vtcm->overlay_base || !dma || !dma->udma_enabled) return Q4_ERR_DMA_FAULT;
    int rc = q4_dma_copy_async_1d_va64(dma, 0u, vtcm->overlay_base, va64, Q4_HMX_CV2_HDR_BYTES, 1);
    if (rc != Q4_OK) return rc;
    (void)q4_dma_wait_all(dma);
    /* NG-HW-VTCM-SCALAR: 128B HVX copy from VTCM -> DDR before scalar header reads! */
    q4_hvx_copy_vecs_v81(out_hdr, vtcm->overlay_base, 1u);
    return Q4_OK;
}

/* Stream small va40 tile (<= 16 KiB) through a dead VTCM staging window -> DDR (0 large heap!). */
static int cv2_stage_chunk_va40(q4_img_session_t *sess, uint64_t src_va64,
                                void *dst_ddr, uint32_t bytes,
                                uint8_t *vtcm_buf, uint32_t vtcm_cap) {
    q4_dma_ctx_t *dma = q4_img_session_dma(sess);
    if (!vtcm_buf || !dma || !dma->udma_enabled) return Q4_ERR_DMA_FAULT;
    const uint32_t chunk_cap = vtcm_cap & ~127u;
    if (chunk_cap < 128u) return Q4_ERR_OOM_VTCM;
    uint32_t done = 0u;
    while (done < bytes) {
        uint32_t n = bytes - done;
        if (n > chunk_cap) n = chunk_cap;
        const uint32_t n_al = (n + 127u) & ~127u;
        int rc = q4_dma_copy_async_1d_va64(dma, 0u, vtcm_buf, src_va64 + (uint64_t)done, n_al, 1);
        if (rc != Q4_OK) return rc;
        (void)q4_dma_wait_all(dma);
        q4_hvx_copy_vecs_v81((uint8_t *)dst_ddr + done, vtcm_buf, n_al >> 7);
        done += n;
    }
    return Q4_OK;
}

/* =========================================================================
 * Multi-Threaded Bare-Metal HVX Tiled Streaming SVD Low-Rank Engine
 *   - Phase 1: Z[m_cur, R] = epi_mul * (X[m_base..m_base+m_cur, K] @ B[R, K]^T)
 *     via 4x4 HVX q4_img_hvx_svd_proj_b_4x4_v81 across all QuRT workers!
 *   - Phase 2: Y[m_cur, n_cols] += Z[m_cur, R] @ A[n_start..n_start+n_cols, R]^T
 *     via parallel [64, R] -> [R, 64] FP32 pack + 4x64 HVX outer-product FMA!
 *   - Peak CDSP heap: <= 128 KiB (vs 1.88 MiB full-SVD malloc + scalar C!).
 * ========================================================================= */

typedef struct cv2_svd_proj_b_job_s {
    const float    *X_k0;
    uint32_t        x_stride_b;
    const uint16_t *B_r0;
    uint32_t        b_stride_b;
    float          *Z_r0;
    uint32_t        z_stride_b;
    uint32_t        m_cur;
    uint32_t        k_chunk;
    uint32_t        flags_hi; /* Q4_IMG_SVD_PROJB_FLAG_* (bits 3..5) */
    float           epi_mul;
} cv2_svd_proj_b_job_t;

static void cv2_svd_proj_b_worker(void *arg, uint32_t wid, uint32_t nw) {
    const cv2_svd_proj_b_job_t *j = (const cv2_svd_proj_b_job_t *)arg;
    const uint32_t n_quads = (j->m_cur + 3u) >> 2;
    for (uint32_t q = wid; q < n_quads; q += nw) {
        const uint32_t r0 = q * 4u;
        const uint32_t nr = (j->m_cur - r0 >= 4u) ? 4u : (j->m_cur - r0);
        q4_img_svd_proj_b_4x4_arg_t ka;
        ka.x_r0       = (const float *)((const uint8_t *)j->X_k0 + (size_t)r0 * j->x_stride_b);
        ka.x_stride_b = j->x_stride_b;
        ka.b_r0       = j->B_r0;
        ka.b_stride_b = j->b_stride_b;
        ka.z_r0       = (float *)((uint8_t *)j->Z_r0 + (size_t)r0 * j->z_stride_b);
        ka.z_stride_b = j->z_stride_b;
        ka.k_chunk    = j->k_chunk;
        ka.flags      = nr | j->flags_hi;
        ka.epi_mul    = j->epi_mul;
        q4_img_hvx_svd_proj_b_4x4_v81(&ka);
    }
}

static CV2_NOINLINE int cv2_svd_proj_b_mt(q4_img_session_t *sess,
                                          const float *X, uint32_t m_base, uint32_t m_cur,
                                          uint32_t K, uint64_t blob_va64, uint32_t svd_b_off,
                                          int is_va40, uint32_t R, uint16_t svd_qtype,
                                          float epi_mul, float *Z_out,
                                          uint8_t *vtcm_stage, uint32_t vtcm_cap) {
    if (R == 0u || m_cur == 0u) return Q4_OK;
    if ((R & 3u) != 0u || (K & 63u) != 0u) return Q4_ERR_INVALID_ARG;

    uint32_t k_tile = 2048u;
    if (k_tile > K) k_tile = K;
    uint8_t *b_stage_ddr = NULL;
    if (is_va40) {
        /* Keep b_stage_ddr <= 16 KiB (4 rows x 2048 x 2 B) and aligned to 128 B! */
        uint32_t max_k_vtcm = (vtcm_cap >= 1024u) ? ((vtcm_cap >> 3) & ~63u) : 64u;
        if (max_k_vtcm < 64u) max_k_vtcm = 64u;
        if (k_tile > max_k_vtcm) k_tile = max_k_vtcm;
        b_stage_ddr = (uint8_t *)cv2_alloc_aligned(128u, (size_t)4u * k_tile * sizeof(uint16_t));
        if (!b_stage_ddr) return Q4_ERR_INTERNAL;
    }

    const uint32_t bf16_flag = (svd_qtype == (uint16_t)Q4_QT_BF16)
                             ? Q4_IMG_SVD_PROJB_FLAG_IS_BF16 : 0u;
    const uint32_t x_str_b   = K * (uint32_t)sizeof(float);
    const uint32_t z_str_b   = R * (uint32_t)sizeof(float);
    const float   *X_mbase   = X + (size_t)m_base * K;
    q4_dma_ctx_t  *dma       = q4_img_session_dma(sess);
    int rc = Q4_OK;

    for (uint32_t r0 = 0u; r0 < R && rc == Q4_OK; r0 += 4u) {
        for (uint32_t k0 = 0u; k0 < K && rc == Q4_OK; k0 += k_tile) {
            const uint32_t kc = (k0 + k_tile <= K) ? k_tile : (K - k0);
            const uint16_t *b_ptr = NULL;
            uint32_t b_str_b = 0u;

            if (is_va40) {
                const uint32_t row_b = kc * (uint32_t)sizeof(uint16_t);
                if (!vtcm_stage || !dma || !dma->udma_enabled) {
                    rc = Q4_ERR_DMA_FAULT;
                    break;
                }
                if (4u * row_b <= vtcm_cap) {
                    for (uint32_t ri = 0u; ri < 4u; ri++) {
                        const uint64_t row_va = blob_va64 + (uint64_t)svd_b_off +
                            ((uint64_t)(r0 + ri) * (uint64_t)K + (uint64_t)k0) * 2ULL;
                        rc = q4_dma_copy_async_1d_va64(dma, ri, vtcm_stage + (size_t)ri * row_b,
                                                       row_va, row_b, 1);
                        if (rc != Q4_OK) break;
                    }
                    if (rc != Q4_OK) {
                        /* Drain any earlier hardware uDMA slots launched in this 4-row batch. */
                        (void)q4_dma_wait_all(dma);
                        break;
                    }
                    (void)q4_dma_wait_all(dma);
                    q4_hvx_copy_vecs_v81(b_stage_ddr, vtcm_stage, (4u * row_b) >> 7);
                } else {
                    for (uint32_t ri = 0u; ri < 4u && rc == Q4_OK; ri++) {
                        const uint64_t row_va = blob_va64 + (uint64_t)svd_b_off +
                            ((uint64_t)(r0 + ri) * (uint64_t)K + (uint64_t)k0) * 2ULL;
                        rc = cv2_stage_chunk_va40(sess, row_va, b_stage_ddr + (size_t)ri * row_b,
                                                  row_b, vtcm_stage, vtcm_cap);
                    }
                    if (rc != Q4_OK) break;
                }
                b_ptr   = (const uint16_t *)b_stage_ddr;
                b_str_b = row_b;
            } else {
                b_ptr   = (const uint16_t *)(uintptr_t)(blob_va64 + svd_b_off) +
                          (size_t)r0 * K + k0;
                b_str_b = K * (uint32_t)sizeof(uint16_t);
            }

            cv2_svd_proj_b_job_t job;
            job.X_k0       = X_mbase + k0;
            job.x_stride_b = x_str_b;
            job.B_r0       = b_ptr;
            job.b_stride_b = b_str_b;
            job.Z_r0       = Z_out + r0;
            job.z_stride_b = z_str_b;
            job.m_cur      = m_cur;
            job.k_chunk    = kc;
            job.flags_hi   = bf16_flag |
                             ((k0 > 0u) ? Q4_IMG_SVD_PROJB_FLAG_ACCUM : 0u) |
                             ((k0 + kc >= K && epi_mul != 1.0f) ? Q4_IMG_SVD_PROJB_FLAG_APPLY_EPI : 0u);
            job.epi_mul    = epi_mul;
            q4_img_pool_dispatch(sess, cv2_svd_proj_b_worker, &job);
        }
    }

    free(b_stage_ddr);
    return rc;
}

typedef struct cv2_svd_pack_a_job_s {
    q4_img_session_t *sess;
    const uint16_t   *a_src;      /* [n_cols, R] F16 or BF16 */
    float            *a_pack;     /* [n_cols/64][R, 64] FP32 (128B aligned) */
    uint32_t          n_cols;     /* multiple of 64 */
    uint32_t          rank;
    uint16_t          svd_qtype;
} cv2_svd_pack_a_job_t;

static void cv2_svd_pack_a_worker(void *arg, uint32_t wid, uint32_t nw) {
    const cv2_svd_pack_a_job_t *j = (const cv2_svd_pack_a_job_t *)arg;
    const uint32_t R = j->rank;
    const int is_bf16 = (j->svd_qtype == (uint16_t)Q4_QT_BF16) ? 1 : 0;
    const uint32_t n_strips = j->n_cols >> 4; /* 16-col strips; 16*R is mult 64 whenever (R&3)==0 */
    const uint32_t strip_elems = 16u * R;
    const uint32_t strip_bytes = strip_elems * (uint32_t)sizeof(float);
    uint8_t       *wscr = j->sess ? q4_img_session_worker_scr(j->sess, wid) : NULL;
    const uint32_t wcap = j->sess ? q4_img_session_worker_scr_bytes(j->sess) : 0u;
    float         *tmp_f32 = (!is_bf16 && wscr && wcap >= strip_bytes && (strip_elems & 63u) == 0u)
                           ? (float *)wscr : NULL;

    for (uint32_t s = wid; s < n_strips; s += nw) {
        const uint32_t  n0  = s << 4;
        const uint32_t  nb  = n0 >> 6;
        const uint32_t  c64 = n0 & 63u;
        const uint16_t *as  = j->a_src + (size_t)n0 * R;
        float          *dst = j->a_pack + (size_t)nb * R * 64u + c64;
        if (tmp_f32) {
            /* HVX 0-ULP FP16 -> FP32 unpack into L1D scratch, then contiguous 16-wide store! */
            q4_hvx_f16_to_f32_v81(as, tmp_f32, strip_elems);
            for (uint32_t r = 0u; r < R; r++) {
                float       *dr = dst + (size_t)r * 64u;
                const float *tr = tmp_f32 + r;
                for (uint32_t c = 0u; c < 16u; c++) {
                    dr[c] = tr[(size_t)c * R];
                }
            }
        } else if (is_bf16) {
            for (uint32_t r = 0u; r < R; r++) {
                float          *dr = dst + (size_t)r * 64u;
                const uint16_t *ar = as + r;
                for (uint32_t c = 0u; c < 16u; c++) {
                    dr[c] = cv2_bf16_to_f32(ar[(size_t)c * R]);
                }
            }
        } else {
            for (uint32_t r = 0u; r < R; r++) {
                float          *dr = dst + (size_t)r * 64u;
                const uint16_t *ar = as + r;
                for (uint32_t c = 0u; c < 16u; c++) {
                    dr[c] = cv2_f16_to_f32(ar[(size_t)c * R]);
                }
            }
        }
    }
}

typedef struct cv2_svd_accum_a_job_s {
    const float *Z;          /* [m_cur, R] FP32 */
    const float *a_pack;     /* [n_blk64][R, 64] FP32 (128B aligned) */
    float       *Y_n0;       /* [m_cur, y_stride] FP32 at nl */
    uint32_t     m_cur;
    uint32_t     n_blk64;
    uint32_t     rank;
    uint32_t     z_stride_b;
    uint32_t     y_stride_b;
} cv2_svd_accum_a_job_t;

static void cv2_svd_accum_a_worker(void *arg, uint32_t wid, uint32_t nw) {
    const cv2_svd_accum_a_job_t *j = (const cv2_svd_accum_a_job_t *)arg;
    const uint32_t n_quads = (j->m_cur + 3u) >> 2;
    const uint32_t n_tasks = n_quads * j->n_blk64;
    for (uint32_t tid = wid; tid < n_tasks; tid += nw) {
        const uint32_t q  = tid / j->n_blk64;
        const uint32_t nb = tid - q * j->n_blk64;
        const uint32_t r0 = q * 4u;
        const uint32_t nr = (j->m_cur - r0 >= 4u) ? 4u : (j->m_cur - r0);
        q4_img_svd_accum_a_4x64_arg_t ka;
        ka.z_r0       = (const float *)((const uint8_t *)j->Z + (size_t)r0 * j->z_stride_b);
        ka.z_stride_b = j->z_stride_b;
        ka.a_pack     = j->a_pack + (size_t)nb * j->rank * 64u;
        ka.y_r0       = (float *)((uint8_t *)j->Y_n0 + (size_t)r0 * j->y_stride_b) + (size_t)nb * 64u;
        ka.y_stride_b = j->y_stride_b;
        ka.rank       = j->rank;
        ka.n_rows     = nr;
        q4_img_hvx_svd_accum_a_4x64_v81(&ka);
    }
}

static CV2_NOINLINE int cv2_svd_accum_a_mt(q4_img_session_t *sess,
                                           const float *Z, uint32_t m_cur,
                                           float *Y_mbase, uint32_t y_stride,
                                           uint64_t blob_va64, uint32_t svd_a_off,
                                           uint32_t n_start, uint32_t n_cols,
                                           int is_va40, uint32_t R, uint16_t svd_qtype,
                                           uint8_t *vtcm_stage, uint32_t vtcm_cap,
                                           uint8_t *a_raw_buf, float *a_pack_buf,
                                           uint32_t n_tile_cap) {
    if (R == 0u || m_cur == 0u || n_cols == 0u) return Q4_OK;
    if ((n_cols & 63u) != 0u || n_tile_cap < 64u || (n_tile_cap & 63u) != 0u) {
        return Q4_ERR_INVALID_ARG;
    }

    const uint32_t z_str_b = R * (uint32_t)sizeof(float);
    const uint32_t y_str_b = y_stride * (uint32_t)sizeof(float);

    for (uint32_t nl = 0u; nl < n_cols; nl += n_tile_cap) {
        const uint32_t nc = (nl + n_tile_cap <= n_cols) ? n_tile_cap : (n_cols - nl);
        const uint16_t *a_src = NULL;
        if (is_va40) {
            const uint32_t bytes = nc * R * (uint32_t)sizeof(uint16_t);
            const uint64_t a_va  = blob_va64 + (uint64_t)svd_a_off +
                                   (uint64_t)(n_start + nl) * (uint64_t)R * 2ULL;
            int rc = cv2_stage_chunk_va40(sess, a_va, a_raw_buf, bytes, vtcm_stage, vtcm_cap);
            if (rc != Q4_OK) return rc;
            a_src = (const uint16_t *)a_raw_buf;
        } else {
            a_src = (const uint16_t *)(uintptr_t)(blob_va64 + svd_a_off) +
                    (size_t)(n_start + nl) * R;
        }

        cv2_svd_pack_a_job_t pj = { sess, a_src, a_pack_buf, nc, R, svd_qtype };
        q4_img_pool_dispatch(sess, cv2_svd_pack_a_worker, &pj);

        cv2_svd_accum_a_job_t aj;
        aj.Z          = Z;
        aj.a_pack     = a_pack_buf;
        aj.Y_n0       = Y_mbase + nl;
        aj.m_cur      = m_cur;
        aj.n_blk64    = nc >> 6;
        aj.rank       = R;
        aj.z_stride_b = z_str_b;
        aj.y_stride_b = y_str_b;
        q4_img_pool_dispatch(sess, cv2_svd_accum_a_worker, &aj);
    }
    return Q4_OK;
}

int q4_img_crouton_v2_svd_branch_run(q4_img_session_t *sess,
                                     const q4_hmx_cv2_hdr_t *h,
                                     uint64_t blob_va64,
                                     int is_va40,
                                     const float *X,
                                     float *Y,
                                     uint32_t M,
                                     uint32_t y_stride,
                                     float epi_mul) {
    if (!h || h->svd_rank == 0u) return Q4_OK;
    if (!sess || !X || !Y || M == 0u || y_stride < h->n_rows) return Q4_ERR_INVALID_ARG;
    const uint32_t R = h->svd_rank;
    const uint32_t N = h->n_rows;
    const uint32_t K = h->k_cols;
    if ((R & 3u) != 0u || (N & 63u) != 0u || (K & 63u) != 0u) return Q4_ERR_INVALID_ARG;

    q4_vtcm_arena_t *vtcm = q4_img_session_vtcm(sess);
    uint8_t *vtcm_stage   = (vtcm && vtcm->overlay_base) ? vtcm->overlay_base : NULL;
    uint32_t vtcm_cap     = (vtcm && vtcm->overlay_bytes > 0u)
                          ? ((vtcm->overlay_bytes > 65536u) ? 65536u : (uint32_t)(vtcm->overlay_bytes & ~127u))
                          : 0u;
    if (is_va40 && (!vtcm_stage || vtcm_cap < 128u)) return Q4_ERR_DMA_FAULT;

    /* v4.2.1 PR-D1A [F3]: Fit full FLUX.2 M=1536 in ONE pass (Z <= 256 KiB for R<=32),
     * cutting redundant B & A va40 uDMA/transpose by 3x and pool dispatches by 6x! */
    const uint32_t n_tile  = (R <= 32u) ? 512u  : ((R <= 64u) ? 256u  : 128u);
    uint32_t       m_chunk = (R <= 32u) ? 2048u : ((R <= 64u) ? 1024u : 512u);
    if (m_chunk > M) m_chunk = M;

    float   *Z      = (float   *)cv2_alloc_aligned(128u, (size_t)m_chunk * R * sizeof(float));
    uint8_t *a_raw  = is_va40
                    ? (uint8_t *)cv2_alloc_aligned(128u, (size_t)n_tile * R * sizeof(uint16_t))
                    : NULL;
    float   *a_pack = (float   *)cv2_alloc_aligned(128u, (size_t)n_tile * R * sizeof(float));
    if (!Z || (is_va40 && !a_raw) || !a_pack) {
        free(a_pack); free(a_raw); free(Z);
        return Q4_ERR_INTERNAL;
    }

    const float mul = (epi_mul != 0.0f) ? epi_mul : 1.0f;
    int rc = Q4_OK;
    for (uint32_t m0 = 0u; m0 < M && rc == Q4_OK; m0 += m_chunk) {
        const uint32_t mc = (m0 + m_chunk <= M) ? m_chunk : (M - m0);
        rc = cv2_svd_proj_b_mt(sess, X, m0, mc, K, blob_va64, h->svd_b_off,
                               is_va40, R, h->svd_qtype, mul, Z, vtcm_stage, vtcm_cap);
        if (rc == Q4_OK) {
            rc = cv2_svd_accum_a_mt(sess, Z, mc, Y + (size_t)m0 * y_stride, y_stride,
                                    blob_va64, h->svd_a_off, 0u, N, is_va40, R, h->svd_qtype,
                                    vtcm_stage, vtcm_cap, a_raw, a_pack, n_tile);
        }
    }

    free(a_pack);
    free(a_raw);
    free(Z);
    return rc;
}

/* =========================================================================
 * 4b. v4.2.1 PR-D1A [F1+F3+F4]: Unified Full-K L2-Hot Fused-SVD + Row-Split
 *     & Paired SwiGLU Pipeline (0 Y K-accum DDR, 0 SVD Y RMW DDR, 0 lin1_tmp!)
 * ========================================================================= */

#define CV2_TILE_DIRECT      0u
#define CV2_TILE_SWIGLU_GATE 1u
#define CV2_TILE_SWIGLU_UP   2u

static inline void cv2_fullk_tile_map(const cv2_pipe_t *p, uint32_t tile_idx,
                                      uint32_t *out_b_abs, uint32_t *out_role,
                                      float **out_dst_base, uint32_t *out_dst_stride) {
    if (p->split_mode == 0u) {
        *out_b_abs      = p->b_start + tile_idx;
        *out_role       = CV2_TILE_DIRECT;
        *out_dst_base   = p->Y_mbase + (size_t)tile_idx * 64u;
        *out_dst_stride = p->y_stride;
        return;
    }
    const uint32_t bq = p->b_qkv;
    if (tile_idx < 3u * bq) {
        *out_b_abs = tile_idx;
        *out_role  = CV2_TILE_DIRECT;
        if (tile_idx < bq) {
            *out_dst_base = p->y_q_mbase + (size_t)tile_idx * 64u;
        } else if (tile_idx < 2u * bq) {
            *out_dst_base = p->y_k_mbase + (size_t)(tile_idx - bq) * 64u;
        } else {
            *out_dst_base = p->y_v_mbase + (size_t)(tile_idx - 2u * bq) * 64u;
        }
        *out_dst_stride = p->y_qkv_stride;
        return;
    }
    const uint32_t u = tile_idx - 3u * bq;
    const uint32_t g = u >> 1;
    if ((u & 1u) == 0u) {
        *out_b_abs      = 3u * bq + g;
        *out_role       = CV2_TILE_SWIGLU_GATE;
        *out_dst_base   = NULL;
        *out_dst_stride = 0u;
    } else {
        *out_b_abs      = 3u * bq + p->b_mlp + g;
        *out_role       = CV2_TILE_SWIGLU_UP;
        *out_dst_base   = p->y_mlp_mbase + (size_t)g * 64u;
        *out_dst_stride = p->y_mlp_stride;
    }
}

static inline int cv2_fullk_dma_kick(cv2_pipe_t *p, uint32_t hslot,
                                     uint32_t tile_idx, uint32_t ki) {
    uint32_t b_abs = 0u, role = 0u, dst_str = 0u;
    float   *dst_p = NULL;
    cv2_fullk_tile_map(p, tile_idx, &b_abs, &role, &dst_p, &dst_str);

    const uint32_t slot_w = hslot * 4u + 0u;
    const uint32_t slot_b = hslot * 4u + 1u;
    const uint32_t slot_s = hslot * 4u + 2u;
    const uint32_t slot_a = hslot * 4u + 3u;
    int rc = Q4_OK;

    if (p->fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_CHAINED) {
        const uint32_t unit  = b_abs * p->n_k_chunks + ki;
        const uint64_t w_va  = p->blob_va64 + (uint64_t)p->wgt_off  + (uint64_t)unit * p->blk_wgt_stride;
        const uint64_t b_va  = p->blob_va64 + (uint64_t)p->bias_off + (uint64_t)unit * Q4_HMX_CV2_BIAS_HILO_BYTES;
        const uint32_t w_len = p->blk_wgt_stride;
        p->dma_transfers += 2u;
        if (p->use_udma) {
            rc = p->is_va40
               ? q4_dma_copy_async_1d_va64(p->dma, slot_w, p->wgt_crot[hslot], w_va, w_len, 1)
               : q4_dma_copy_async_1d(p->dma, slot_w, p->wgt_crot[hslot], (const void *)(uintptr_t)w_va, w_len, 1);
            if (rc != Q4_OK) return rc;
            rc = p->is_va40
               ? q4_dma_copy_async_1d_va64(p->dma, slot_b, p->bias_buf[hslot], b_va, Q4_HMX_CV2_BIAS_HILO_BYTES, 1)
               : q4_dma_copy_async_1d(p->dma, slot_b, p->bias_buf[hslot], (const void *)(uintptr_t)b_va, Q4_HMX_CV2_BIAS_HILO_BYTES, 1);
            if (rc != Q4_OK) return rc;
            if (p->is_va40 && p->sc_vtcm[hslot]) {
                const uint64_t sc_va = p->blob_va64 + (uint64_t)p->sceff_off + (uint64_t)unit * Q4_HMX_CV2_SCEFF_BYTES;
                p->dma_transfers += 1u;
                rc = q4_dma_copy_async_1d_va64(p->dma, slot_s, p->sc_vtcm[hslot], sc_va, Q4_HMX_CV2_SCEFF_BYTES, 1);
                if (rc != Q4_OK) return rc;
            }
        } else {
            q4_hvx_copy_vecs_v81(p->wgt_crot[hslot], (const void *)(uintptr_t)w_va, w_len >> 7);
            q4_hvx_copy_vecs_v81(p->bias_buf[hslot], (const void *)(uintptr_t)b_va, Q4_HMX_CV2_BIAS_HILO_BYTES >> 7);
        }
    } else if (p->fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_G64) {
        const uint32_t g_base = p->k0_arr[ki] >> 6;
        const uint32_t ng     = p->kt_arr[ki] >> 6;
        const uint32_t u0     = b_abs * p->n_k_chunks + g_base;
        const uint64_t w_va   = p->blob_va64 + (uint64_t)p->wgt_off  + (uint64_t)u0 * 4096u;
        const uint64_t b_va   = p->blob_va64 + (uint64_t)p->bias_off + (uint64_t)u0 * 1024u;
        const uint32_t w_len  = ng * 4096u;
        const uint32_t b_len  = ng * 1024u;
        p->dma_transfers += 2u;
        if (p->use_udma) {
            rc = p->is_va40
               ? q4_dma_copy_async_1d_va64(p->dma, slot_w, p->wgt_crot[hslot], w_va, w_len, 1)
               : q4_dma_copy_async_1d(p->dma, slot_w, p->wgt_crot[hslot], (const void *)(uintptr_t)w_va, w_len, 1);
            if (rc != Q4_OK) return rc;
            rc = p->is_va40
               ? q4_dma_copy_async_1d_va64(p->dma, slot_b, p->bias_buf[hslot], b_va, b_len, 1)
               : q4_dma_copy_async_1d(p->dma, slot_b, p->bias_buf[hslot], (const void *)(uintptr_t)b_va, b_len, 1);
            if (rc != Q4_OK) return rc;
            if (p->is_va40 && p->sc_vtcm[hslot]) {
                const uint64_t sc_va  = p->blob_va64 + (uint64_t)p->sceff_off + (uint64_t)u0 * Q4_HMX_CV2_SCEFF_BYTES;
                const uint32_t sc_len = ng * Q4_HMX_CV2_SCEFF_BYTES;
                p->dma_transfers += 1u;
                rc = q4_dma_copy_async_1d_va64(p->dma, slot_s, p->sc_vtcm[hslot], sc_va, sc_len, 1);
                if (rc != Q4_OK) return rc;
            }
        } else {
            q4_hvx_copy_vecs_v81(p->wgt_crot[hslot], (const void *)(uintptr_t)w_va, w_len >> 7);
            q4_hvx_copy_vecs_v81(p->bias_buf[hslot], (const void *)(uintptr_t)b_va, b_len >> 7);
        }
    } else {
        /* Q4_HMX_CV2_FMT_W4_G64_CROT */
        const uint32_t g_base = p->k0_arr[ki] >> 6;
        const uint32_t ng     = p->kt_arr[ki] >> 6;
        const uint32_t u0     = b_abs * p->n_k_chunks + g_base;
        const uint64_t w_va   = p->blob_va64 + (uint64_t)p->wgt_off + (uint64_t)u0 * 2048u;
        const uint32_t w_len  = ng * 2048u;
        p->dma_transfers += 1u;
        if (p->use_udma) {
            rc = p->is_va40
               ? q4_dma_copy_async_1d_va64(p->dma, slot_w, p->w4_raw[hslot], w_va, w_len, 1)
               : q4_dma_copy_async_1d(p->dma, slot_w, p->w4_raw[hslot], (const void *)(uintptr_t)w_va, w_len, 1);
            if (rc != Q4_OK) return rc;
            if (p->is_va40 && p->sc_vtcm[hslot]) {
                const uint64_t sc_va  = p->blob_va64 + (uint64_t)p->sceff_off + (uint64_t)u0 * Q4_HMX_CV2_W4_META_BYTES;
                const uint32_t sc_len = ng * Q4_HMX_CV2_W4_META_BYTES;
                p->dma_transfers += 1u;
                rc = q4_dma_copy_async_1d_va64(p->dma, slot_s, p->sc_vtcm[hslot], sc_va, sc_len, 1);
                if (rc != Q4_OK) return rc;
            }
        } else {
            q4_hvx_copy_vecs_v81(p->w4_raw[hslot], (const void *)(uintptr_t)w_va, w_len >> 7);
        }
    }

    /* Kick tiny 4..16 KiB SVD A[64, R] tile overlapped with the final ki of this blk64! */
    if (p->svd_rank > 0u && ki + 1u == p->n_kt_pass && p->is_va40 && p->svd_a_vtcm[hslot]) {
        const uint32_t a_len = 64u * (uint32_t)p->svd_rank * (uint32_t)sizeof(uint16_t);
        const uint64_t a_va  = p->blob_va64 + (uint64_t)p->svd_a_off +
                               (uint64_t)b_abs * (uint64_t)a_len;
        p->dma_transfers += 1u;
        rc = q4_dma_copy_async_1d_va64(p->dma, slot_a, p->svd_a_vtcm[hslot], a_va, a_len, 1);
    }
    return rc;
}

/* Overlapped unit prep behind HMX: W4 expand+meta64, optional S8 scale stage, and SVD A[64,R] pack! */
static CV2_NOINLINE void cv2_fullk_prep_unit(const cv2_pipe_t *p, uint32_t tile_idx, uint32_t ki,
                                             uint32_t hslot, uint32_t sc_slot, uint32_t ap_slot,
                                             uint32_t wid, uint32_t nw) {
    uint32_t b_abs = 0u, role = 0u, dst_str = 0u;
    float   *dst_p = NULL;
    cv2_fullk_tile_map(p, tile_idx, &b_abs, &role, &dst_p, &dst_str);

    if (p->fmt == (uint32_t)Q4_HMX_CV2_FMT_W4_G64_CROT) {
        cv2_w4_prep_groups_ki(p, b_abs, p->k0_arr[ki] >> 6, p->kt_arr[ki] >> 6,
                              hslot, sc_slot, wid, nw);
    } else if (wid == 0u) {
        const int need_sc = ((p->is_va40 && p->sc_vtcm[hslot]) || p->epi_mul != 1.0f) ? 1 : 0;
        if (need_sc) {
            float *dst = p->sc_scratch[sc_slot];
            if (p->fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_CHAINED) {
                if (p->is_va40 && p->sc_vtcm[hslot]) {
                    q4_hvx_copy_vecs_v81(dst, p->sc_vtcm[hslot], Q4_HMX_CV2_SCEFF_BYTES >> 7);
                    if (p->epi_mul != 1.0f) q4_hvx_vec_scale_copy_f32_v81(dst, dst, p->epi_mul, 64u);
                } else {
                    const uint32_t unit = b_abs * p->n_k_chunks + ki;
                    q4_hvx_vec_scale_copy_f32_v81(dst, p->sc_eff_ddr + (size_t)unit * 64u, p->epi_mul, 64u);
                }
            } else {
                const uint32_t ng       = p->kt_arr[ki] >> 6;
                const uint32_t n_floats = ng * 64u;
                if (p->is_va40 && p->sc_vtcm[hslot]) {
                    q4_hvx_copy_vecs_v81(dst, p->sc_vtcm[hslot], (ng * Q4_HMX_CV2_SCEFF_BYTES) >> 7);
                    if (p->epi_mul != 1.0f) q4_hvx_vec_scale_copy_f32_v81(dst, dst, p->epi_mul, n_floats);
                } else {
                    const uint32_t u0 = b_abs * p->n_k_chunks + (p->k0_arr[ki] >> 6);
                    q4_hvx_vec_scale_copy_f32_v81(dst, p->sc_eff_ddr + (size_t)u0 * 64u, p->epi_mul, n_floats);
                }
            }
        }
    }

    /* Unpack 64 x R SVD A tile in 4 parallel 16-col strips (0 scalar VTCM, 0 extra barrier!) */
    if (p->svd_rank > 0u && ki + 1u == p->n_kt_pass) {
        const uint32_t R           = (uint32_t)p->svd_rank;
        const int      is_bf16     = (p->svd_qtype == (uint16_t)Q4_QT_BF16) ? 1 : 0;
        const uint32_t strip_elems = 16u * R;
        const uint32_t strip_raw_b = strip_elems * (uint32_t)sizeof(uint16_t);
        const uint32_t strip_f32_b = strip_elems * (uint32_t)sizeof(float);
        uint8_t       *wscr        = q4_img_session_worker_scr(p->sess, wid);
        const uint32_t wcap        = q4_img_session_worker_scr_bytes(p->sess);
        uint16_t      *raw_tmp     = (wscr && wcap >= strip_raw_b) ? (uint16_t *)wscr : NULL;
        float         *tmp_f32     = (!is_bf16 && wscr && wcap >= (strip_raw_b + strip_f32_b) &&
                                      (strip_elems & 63u) == 0u)
                                   ? (float *)(wscr + strip_raw_b) : NULL;
        float         *a_pack      = p->svd_a_pack[ap_slot];

        for (uint32_t s = wid; s < 4u; s += nw) {
            const uint16_t *as = NULL;
            if (p->is_va40) {
                if (!p->svd_a_vtcm[hslot] || !raw_tmp) {
                    cv2_pipe_record_err((cv2_pipe_t *)p, Q4_ERR_DMA_FAULT);
                    return;
                }
                /* NG-HW-VTCM-SCALAR: 128B HVX copy of this worker's 16-row strip VTCM -> L1D! */
                q4_hvx_copy_vecs_v81(raw_tmp,
                                     p->svd_a_vtcm[hslot] + (size_t)s * strip_raw_b,
                                     strip_raw_b >> 7);
                as = raw_tmp;
            } else {
                as = (const uint16_t *)(uintptr_t)(p->blob_va64 + p->svd_a_off) +
                     (size_t)(b_abs * 64u + s * 16u) * R;
            }
            float *dst = a_pack + (size_t)s * 16u;
            if (tmp_f32) {
                q4_hvx_f16_to_f32_v81(as, tmp_f32, strip_elems);
                for (uint32_t r = 0u; r < R; r++) {
                    float       *dr = dst + (size_t)r * 64u;
                    const float *tr = tmp_f32 + r;
                    for (uint32_t c = 0u; c < 16u; c++) dr[c] = tr[(size_t)c * R];
                }
            } else if (is_bf16) {
                for (uint32_t r = 0u; r < R; r++) {
                    float          *dr = dst + (size_t)r * 64u;
                    const uint16_t *ar = as + r;
                    for (uint32_t c = 0u; c < 16u; c++) dr[c] = cv2_bf16_to_f32(ar[(size_t)c * R]);
                }
            } else {
                for (uint32_t r = 0u; r < R; r++) {
                    float          *dr = dst + (size_t)r * 64u;
                    const uint16_t *ar = as + r;
                    for (uint32_t c = 0u; c < 16u; c++) dr[c] = cv2_f16_to_f32(ar[(size_t)c * R]);
                }
            }
        }
    }
}

static inline const float *cv2_fullk_sc_ptr(const cv2_pipe_t *p, uint32_t tile_idx,
                                            uint32_t ki, uint32_t hslot, uint32_t sc_slot) {
    if (p->fmt == (uint32_t)Q4_HMX_CV2_FMT_W4_G64_CROT ||
        (p->is_va40 && p->sc_vtcm[hslot]) || p->epi_mul != 1.0f) {
        return p->sc_scratch[sc_slot];
    }
    uint32_t b_abs = 0u, role = 0u, dst_str = 0u;
    float   *dst_p = NULL;
    cv2_fullk_tile_map(p, tile_idx, &b_abs, &role, &dst_p, &dst_str);
    if (p->fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_CHAINED) {
        return p->sc_eff_ddr + (size_t)(b_abs * p->n_k_chunks + ki) * 64u;
    }
    return p->sc_eff_ddr + (size_t)(b_abs * p->n_k_chunks + (p->k0_arr[ki] >> 6)) * 64u;
}

static CV2_NOINLINE void cv2_fullk_epi_step(const cv2_pipe_t *p, uint32_t tile_idx, uint32_t ki,
                                            uint32_t hslot, const float *sc_w, const float *a_pack,
                                            uint32_t wid, uint32_t nw) {
    uint32_t b_abs = 0u, role = 0u, dst_str = 0u;
    float   *dst_base = NULL;
    cv2_fullk_tile_map(p, tile_idx, &b_abs, &role, &dst_base, &dst_str);

    float         *y_blk     = (role == CV2_TILE_SWIGLU_GATE) ? p->y_blk_gate : p->y_blk_a;
    const int      is_last   = (ki + 1u == p->n_kt_pass) ? 1 : 0;
    const int      do_acc    = (ki > 0u) ? 1 : 0;
    const uint8_t *out_base  = p->out_crot[hslot];
    const float   *bias_n0   = (is_last && p->bias_ddr) ? (p->bias_ddr + (size_t)b_abs * 64u) : NULL;
    const int      is_chain  = (p->fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_CHAINED) ? 1 : 0;
    const uint32_t ng        = is_chain ? 1u : (p->kt_arr[ki] >> 6);
    const size_t   out_m_b   = (size_t)ng * 8192u;
    const uint32_t ng_word   = ng | (do_acc ? 0x80000000u : 0u);
    const uint32_t ch_flag   = do_acc ? 0x40000000u : 0u;
    const uint32_t z_str_b   = (uint32_t)p->svd_rank * (uint32_t)sizeof(float);
    const uint32_t n_tasks   = p->n_m64 * 16u;

    for (uint32_t tid = wid; tid < n_tasks; tid += nw) {
        const uint32_t mi = tid >> 4;
        const uint32_t q  = tid & 15u;
        const uint32_t mb = p->mb[mi];
        const uint32_t r0 = q * 4u;
        if (r0 >= mb) continue;

        const uint32_t n_rows  = (mb - r0 >= 4u) ? 4u : (mb - r0);
        const uint32_t row_off = mi * 64u + r0;
        float         *yb_r0   = y_blk + (size_t)row_off * 64u;

        /* 1. Accumulate HMX output into L2-hot contiguous y_blk [m_cur, 64] (stride 256 B!) */
        if (is_chain) {
            const float   *sx_m = p->sx_all + (size_t)(ki * p->n_m64 + mi) * 64u;
            const uint8_t *om   = out_base + (size_t)mi * 8192u + (size_t)q * 128u;
            q4_img_hmx_epi_u8s8_quad64_f32_nt_v81(om, sc_w, sx_m + r0, yb_r0,
                                                  256u, n_rows | ch_flag, NULL);
        } else {
            const float   *sx_m = p->sx_all + (size_t)(ki * p->n_m64 + mi) * 64u * p->sx_row_stride;
            const uint8_t *om   = out_base + (size_t)mi * out_m_b + (size_t)q * 128u;
            const float   *sx_ptrs[4];
            float         *y0_ptrs[4];
            float         *y1_ptrs[4];
            for (uint32_t s = 0u; s < 4u; s++) {
                uint32_t r = r0 + s;
                sx_ptrs[s] = (r < mb) ? (sx_m + (size_t)r * p->sx_row_stride) : sx_m;
                if (r >= mb) {
                    y0_ptrs[s] = NULL;
                    y1_ptrs[s] = NULL;
                } else {
                    float *yr  = yb_r0 + (size_t)s * 64u;
                    y0_ptrs[s] = yr;
                    y1_ptrs[s] = yr + 32u;
                }
            }
            q4_hmx_epi_u8s8_quad_half_f32_v81(om,         sc_w,       sx_ptrs, y0_ptrs, ng_word);
            q4_hmx_epi_u8s8_quad_half_f32_v81(om + 4096u, sc_w + 32u, sx_ptrs, y1_ptrs, ng_word);
        }

        if (!is_last) continue;

        /* 2. Final K slice: fuse L1D/L2-hot SVD-r32 accum + optional bias + SwiGLU + :nt flush! */
        if (p->svd_rank > 0u && a_pack && p->svd_z) {
            q4_img_svd_accum_a_4x64_arg_t ka;
            ka.z_r0       = p->svd_z + (size_t)row_off * (uint32_t)p->svd_rank;
            ka.z_stride_b = z_str_b;
            ka.a_pack     = a_pack;
            ka.y_r0       = yb_r0;
            ka.y_stride_b = 256u;
            ka.rank       = (uint32_t)p->svd_rank;
            ka.n_rows     = n_rows;
            q4_img_hvx_svd_accum_a_4x64_v81(&ka);
        }

        if (bias_n0) {
            const int b_al = ((((uintptr_t)bias_n0) & 127u) == 0u) ? 1 : 0;
            for (uint32_t s = 0u; s < n_rows; s++) {
                float *yr = yb_r0 + (size_t)s * 64u;
                if (b_al) q4_hvx_vec_add_f32_v81(yr, yr, bias_n0, 64u);
                else      for (uint32_t c = 0u; c < 64u; c++) yr[c] += bias_n0[c];
            }
        }

        if (role == CV2_TILE_SWIGLU_GATE) {
            continue; /* Hold exact Gate+SVD+bias in L2-hot y_blk_gate for paired Up tile! */
        }

        const float *flush_src = yb_r0;
        if (role == CV2_TILE_SWIGLU_UP) {
            float *yg_r0 = p->y_blk_gate + (size_t)row_off * 64u;
            q4_img_hvx_silu_mul_quad64_v81(yg_r0, 256u, yb_r0, NULL, n_rows);
            flush_src = yg_r0;
        }

        float *d_r0 = dst_base + (size_t)row_off * dst_str;
        const int d_al = (((((uintptr_t)d_r0) | ((uintptr_t)dst_str * sizeof(float))) & 127u) == 0u) ? 1 : 0;
        if (p->orig_accum && role == CV2_TILE_DIRECT) {
            for (uint32_t s = 0u; s < n_rows; s++) {
                float       *dr = d_r0      + (size_t)s * dst_str;
                const float *sr = flush_src + (size_t)s * 64u;
                if (d_al) q4_hvx_vec_add_f32_v81(dr, dr, sr, 64u);
                else      for (uint32_t c = 0u; c < 64u; c++) dr[c] += sr[c];
            }
        } else {
            for (uint32_t s = 0u; s < n_rows; s++) {
                float       *dr = d_r0      + (size_t)s * dst_str;
                const float *sr = flush_src + (size_t)s * 64u;
                if (d_al) q4_img_hvx_copy_row64_nt_v81(dr, sr);
                else      memcpy(dr, sr, 64u * sizeof(float));
            }
        }
    }
}

static void cv2_pipe_fullk_worker(void *arg, uint32_t wid, uint32_t nw) {
    cv2_pipe_t    *p       = (cv2_pipe_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    const uint32_t n_kt    = p->n_kt_pass;
    const uint32_t total   = p->n_tiles * n_kt;
    uint32_t seq = 0u;

    /* Single-thread path (1T hexagon-sim) */
    if (n_other == 0u) {
        uint32_t tile = 0u, ki = 0u;
        for (uint32_t st = 0u; st < total; st++) {
            const uint32_t cur = st & 1u;
            const uint32_t nxt = cur ^ 1u;
            uint32_t tile_n = tile, ki_n = ki + 1u;
            if (ki_n == n_kt) { ki_n = 0u; tile_n++; }

            if (p->use_udma) (void)q4_dma_wait_all(p->dma);
            cv2_fullk_prep_unit(p, tile, ki, cur, 0u, 0u, 0u, 1u);
            const float *sc_cur = cv2_fullk_sc_ptr(p, tile, ki, cur, 0u);
            const float *ap_cur = (p->svd_rank > 0u && ki + 1u == n_kt) ? p->svd_a_pack[0] : NULL;

            if (st + 1u < total) {
                int drc = cv2_fullk_dma_kick(p, nxt, tile_n, ki_n);
                if (drc != Q4_OK) { p->hmx_err = drc; break; }
            }
            p->hmx_args[cur].ki           = ki;
            p->hmx_args[cur].out_bank     = cur;
            p->hmx_args[cur].out_tile_off = 0u;
            int hrc = q4_img_session_hmx_submit(p->sess, img_crouton_v2_hmx_cb, (void *)&p->hmx_args[cur]);
            if (hrc == Q4_OK) hrc = q4_img_session_hmx_wait(p->sess);
            if (hrc != Q4_OK) { p->hmx_err = hrc; break; }

            cv2_fullk_epi_step(p, tile, ki, cur, sc_cur, ap_cur, 0u, 1u);
            tile = tile_n; ki = ki_n;
        }
        return;
    }

    /* Multi-worker overlapped pipeline: uDMA(st+1) || HMX(st) || (epi(st-1) + prep(st+1))! */
    if (wid == 0u && p->use_udma) (void)q4_dma_wait_all(p->dma);
    {
        int brc = q4_submk_barrier(&p->bar, wid, n_other, &seq);
        if (brc != Q4_OK) { cv2_pipe_record_err(p, brc); return; }
    }
    cv2_fullk_prep_unit(p, 0u, 0u, 0u, 0u, 0u, wid, nw);
    {
        int brc = q4_submk_barrier(&p->bar, wid, n_other, &seq);
        if (brc != Q4_OK) { cv2_pipe_record_err(p, brc); return; }
    }
    if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;

    uint32_t tile = 0u, ki = 0u;
    uint32_t tile_p = 0u, ki_p = 0u;
    uint32_t sc_cur_idx = 0u, sc_next_idx = 1u;
    uint32_t st_done = 0u;
    const float *sc_prev_ptr = NULL;
    const float *ap_prev_ptr = NULL;

    for (uint32_t st = 0u; st < total; st++) {
        const uint32_t cur = st & 1u;
        const uint32_t nxt = cur ^ 1u;
        uint32_t tile_n = tile, ki_n = ki + 1u;
        if (ki_n == n_kt) { ki_n = 0u; tile_n++; }

        const float *sc_cur_ptr = cv2_fullk_sc_ptr(p, tile, ki, cur, sc_cur_idx);
        const float *ap_cur_ptr = (p->svd_rank > 0u && ki + 1u == n_kt) ? p->svd_a_pack[sc_cur_idx] : NULL;

        int sub_rc = Q4_OK;
        if (wid == 0u) {
            if (st + 1u < total) {
                int drc = cv2_fullk_dma_kick(p, nxt, tile_n, ki_n);
                if (drc != Q4_OK) cv2_pipe_record_err(p, drc);
            }
            p->hmx_args[cur].ki           = ki;
            p->hmx_args[cur].out_bank     = cur;
            p->hmx_args[cur].out_tile_off = 0u;
            sub_rc = q4_img_session_hmx_submit(p->sess, img_crouton_v2_hmx_cb, (void *)&p->hmx_args[cur]);
        }

        if (st > 0u) {
            cv2_fullk_epi_step(p, tile_p, ki_p, nxt, sc_prev_ptr, ap_prev_ptr, wid, nw);
        }

        if (st + 1u < total) {
            const uint32_t target_seq = st + 1u;
            int timed_out = 0;
            if (wid == 0u) {
                if (p->use_udma) (void)q4_dma_wait_all(p->dma);
                __atomic_store_n(&p->dma_done_seq, target_seq, __ATOMIC_RELEASE);
            } else {
                uint32_t spins = 0u;
                while (__atomic_load_n(&p->dma_done_seq, __ATOMIC_ACQUIRE) < target_seq) {
                    if (++spins > 50000000u) {
                        timed_out = 1;
                        cv2_pipe_record_err(p, Q4_ERR_WATCHDOG);
                        q4_submk_barrier_set_err(&p->bar, Q4_ERR_WATCHDOG);
                        break;
                    }
                    __asm__ volatile("pause(#4)" ::: "memory");
                }
            }
            if (!timed_out && __atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) == Q4_OK) {
                cv2_fullk_prep_unit(p, tile_n, ki_n, nxt, sc_next_idx, sc_next_idx, wid, nw);
            }
        }

        if (wid == 0u) {
            int wrc = (sub_rc == Q4_OK) ? q4_img_session_hmx_wait(p->sess) : sub_rc;
            if (wrc != Q4_OK) cv2_pipe_record_err(p, wrc);
        }
        {
            int brc = q4_submk_barrier(&p->bar, wid, n_other, &seq);
            if (brc != Q4_OK) { cv2_pipe_record_err(p, brc); break; }
        }
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) break;

        sc_prev_ptr = sc_cur_ptr;
        ap_prev_ptr = ap_cur_ptr;
        tile_p = tile; ki_p = ki;
        tile = tile_n; ki = ki_n;
        sc_cur_idx  = sc_next_idx;
        sc_next_idx = (sc_next_idx == 2u) ? 0u : (sc_next_idx + 1u);
        st_done = st + 1u;
    }

    if (st_done == total && total > 0u && sc_prev_ptr != NULL &&
        __atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) == Q4_OK) {
        cv2_fullk_epi_step(p, tile_p, ki_p, (total - 1u) & 1u, sc_prev_ptr, ap_prev_ptr, wid, nw);
    }
}

/* Select full-K VTCM plan minimizing (n_mpasses, -kt, y_blk_bytes) with optional svd_a tail slots. */
static CV2_NOINLINE int cv2_select_fullk_plan(q4_img_cv2_vtcm_layout_t *L,
                                              size_t out_svd_a_off[2],
                                              uintptr_t base_va, size_t budget_bytes,
                                              uint32_t fmt, uint32_t M, uint32_t K,
                                              uint32_t hdr_k_tile, uint32_t svd_rank,
                                              int is_va40, uint32_t max_nm_cap) {
    out_svd_a_off[0] = 0u;
    out_svd_a_off[1] = 0u;
    if (!L || M == 0u || K == 0u || max_nm_cap == 0u) return 0;

    const size_t svd_a_al = (is_va40 && svd_rank > 0u)
                          ? (((size_t)64u * (size_t)svd_rank * 2u + 127u) & ~(size_t)127u) : 0u;
    const size_t svd_res  = (svd_a_al > 0u) ? (2u * svd_a_al + 128u) : 0u;
    if (budget_bytes <= svd_res) return 0;
    const size_t eff_budget = budget_bytes - svd_res;

    const uint32_t m64_tiles = (uint32_t)(((uint64_t)M + 63ULL) >> 6);
    static const uint32_t nm_cands[10] = { 16u, 12u, 10u, 8u, 6u, 4u, 3u, 2u, 1u, 0u };
    static const uint32_t kt_cands[3]  = { 1024u, 512u, 256u };

    int      found        = 0;
    uint32_t best_mpasses = UINT32_MAX;
    uint32_t best_kt      = 0u;
    uint32_t best_nm      = 0u;
    q4_img_cv2_vtcm_layout_t best_L;
    memset(&best_L, 0, sizeof(best_L));

    for (uint32_t ni = 0u; nm_cands[ni] != 0u; ni++) {
        uint32_t nm = nm_cands[ni];
        if (nm > max_nm_cap) nm = max_nm_cap;
        if (nm > m64_tiles)  nm = m64_tiles;
        if (nm == 0u) continue;
        const uint32_t mpasses = (m64_tiles + nm - 1u) / nm;
        if (found && mpasses > best_mpasses) continue;

        if (fmt == (uint32_t)Q4_HMX_CV2_FMT_S8_CHAINED) {
            if (hdr_k_tile == 0u || (K % hdr_k_tile) != 0u) continue;
            const uint32_t nkt = K / hdr_k_tile;
            if (nkt == 0u || nkt > Q4_IMG_GEMM_MAX_K_TILES) continue;
            q4_img_cv2_vtcm_layout_t cand;
            if (q4_img_cv2_plan_vtcm_etn2(&cand, base_va, eff_budget, fmt, hdr_k_tile, nm, nkt, 1u)) {
                if (!found || mpasses < best_mpasses ||
                    (mpasses == best_mpasses && nm < best_nm)) {
                    found = 1; best_mpasses = mpasses; best_kt = hdr_k_tile; best_nm = nm; best_L = cand;
                }
            }
        } else {
            for (uint32_t ki = 0u; ki < 3u; ki++) {
                uint32_t kt = kt_cands[ki];
                if (kt > K || (K % kt) != 0u) continue;
                const uint32_t nkt = K / kt;
                if (nkt == 0u || nkt > Q4_IMG_GEMM_MAX_K_TILES) continue;
                q4_img_cv2_vtcm_layout_t cand;
                if (q4_img_cv2_plan_vtcm_etn2(&cand, base_va, eff_budget, fmt, kt, nm, nkt, 1u)) {
                    if (!found || mpasses < best_mpasses ||
                        (mpasses == best_mpasses && (kt > best_kt || (kt == best_kt && nm < best_nm)))) {
                        found = 1; best_mpasses = mpasses; best_kt = kt; best_nm = nm; best_L = cand;
                    }
                    break; /* largest kt for this nm found */
                }
            }
        }
    }

    if (!found) return 0;
    *L = best_L;
    if (svd_a_al > 0u) {
        const size_t a_off = q4_img_vtcm_align_va(L->total_bytes, 128u, base_va);
        if (a_off + 2u * svd_a_al > budget_bytes) return 0;
        out_svd_a_off[0] = a_off;
        out_svd_a_off[1] = a_off + svd_a_al;
        L->total_bytes   = a_off + 2u * svd_a_al;
    }
    return 1;
}

/* Unified Full-K L2-hot execution engine (used by both gemm_run_split & gemm_run!) */
static CV2_NOINLINE int cv2_run_fullk_pipeline(q4_img_session_t *sess,
                                               const q4_hmx_cv2_hdr_t *hdr,
                                               const q4_img_cv2_vtcm_layout_t *vlay,
                                               const size_t svd_a_off[2],
                                               uint64_t blob_va64, int is_va40,
                                               const float *X, const float *bias_ddr,
                                               uint32_t M, uint32_t split_mode,
                                               float *Y_direct, uint32_t y_stride, int accum,
                                               float *y_q, float *y_k, float *y_v, uint32_t y_qkv_stride,
                                               uint32_t qkv_dim, float *y_mlp, uint32_t y_mlp_stride,
                                               uint32_t mlp_dim, float epi_mul,
                                               q4_img_cv2_stats_t *out_stats) {
    q4_vtcm_arena_t *vtcm = q4_img_session_vtcm(sess);
    q4_dma_ctx_t    *dma  = q4_img_session_dma(sess);
    const int use_udma    = (dma && dma->udma_enabled) ? 1 : 0;
    const int is_g64      = (hdr->fmt != (uint16_t)Q4_HMX_CV2_FMT_S8_CHAINED) ? 1 : 0;
    const int is_w4       = (hdr->fmt == (uint16_t)Q4_HMX_CV2_FMT_W4_G64_CROT) ? 1 : 0;
    const int use_fwht    = ((hdr->flags & Q4_HMX_CV2_FLAG_FWHT64) != 0u) ? 1 : 0;
    const uint32_t K        = hdr->k_cols;
    const uint32_t R        = hdr->svd_rank;
    const uint32_t kt_max   = vlay->k_tile;
    const uint32_t nm64_max = vlay->n_m64_slots;
    const uint32_t nkt_max  = vlay->n_k_tiles;
    const uint32_t ng_max   = is_g64 ? (kt_max >> 6) : 1u;
    const uint32_t m_step   = nm64_max * 64u;
    const uint32_t b_qkv    = qkv_dim >> 6;
    const uint32_t b_mlp    = mlp_dim >> 6;
    const uint32_t n_tiles  = (split_mode == 0u) ? hdr->n_blk64
                            : ((split_mode == 1u) ? (3u * b_qkv) : (3u * b_qkv + 2u * b_mlp));
    const uint8_t *sidecar_ptr = (!is_va40)
                               ? (const uint8_t *)(uintptr_t)(blob_va64 + hdr->sceff_off) : NULL;

    if (is_va40 && R > 0u) {
        const uint32_t need_scr = 16u * R * (uint32_t)sizeof(uint16_t);
        const uint32_t nw_chk   = q4_img_session_n_workers(sess);
        if (svd_a_off[0] == 0u || svd_a_off[1] == 0u ||
            q4_img_session_worker_scr_bytes(sess) < need_scr) {
            return Q4_ERR_DMA_FAULT;
        }
        for (uint32_t wi = 0u; wi < (nw_chk ? nw_chk : 1u); wi++) {
            if (!q4_img_session_worker_scr(sess, wi)) return Q4_ERR_DMA_FAULT;
        }
    }

    float *sx_all     = (float *)cv2_alloc_aligned(128u, (size_t)nkt_max * nm64_max * 64u * ng_max * sizeof(float));
    float *sc_scr     = (float *)cv2_alloc_aligned(128u, (size_t)3u * ng_max * 64u * sizeof(float));
    float *y_blk_a    = (float *)cv2_alloc_aligned(128u, (size_t)m_step * 64u * sizeof(float));
    float *y_blk_gate = (split_mode == 2u)
                      ? (float *)cv2_alloc_aligned(128u, (size_t)m_step * 64u * sizeof(float)) : NULL;
    float *svd_z      = (R > 0u)
                      ? (float *)cv2_alloc_aligned(128u, (size_t)m_step * R * sizeof(float)) : NULL;
    float *svd_ap_buf = (R > 0u)
                      ? (float *)cv2_alloc_aligned(128u, (size_t)3u * R * 64u * sizeof(float)) : NULL;
    cv2_act_job_t *apj  = (cv2_act_job_t *)cv2_alloc_aligned(128u, sizeof(*apj));
    cv2_pipe_t    *pipe = (cv2_pipe_t    *)cv2_alloc_aligned(64u, sizeof(*pipe));

    if (!sx_all || !sc_scr || !y_blk_a || (split_mode == 2u && !y_blk_gate) ||
        (R > 0u && (!svd_z || !svd_ap_buf)) || !apj || !pipe) {
        free(pipe); free(apj); free(svd_ap_buf); free(svd_z);
        free(y_blk_gate); free(y_blk_a); free(sc_scr); free(sx_all);
        return Q4_ERR_INTERNAL;
    }

    uint32_t total_dmas = 0u;
    int      rc         = Q4_OK;
    const uint32_t vtcm_svd_cap = (vtcm->overlay_bytes > 65536u)
                                ? 65536u : (uint32_t)(vtcm->overlay_bytes & ~127u);

    for (uint32_t m_base = 0u; m_base < M && rc == Q4_OK; ) {
        const uint32_t rem_m = M - m_base;
        uint32_t n_m64 = (uint32_t)(((uint64_t)rem_m + 63ULL) >> 6);
        if (n_m64 > nm64_max) n_m64 = nm64_max;
        const uint32_t m_cur = (rem_m < n_m64 * 64u) ? rem_m : (n_m64 * 64u);

        /* 1. Compute Z = (X @ B^T) * epi_mul ONCE per m_base while VTCM overlay is free! */
        if (R > 0u) {
            rc = cv2_svd_proj_b_mt(sess, X, m_base, m_cur, K, blob_va64, hdr->svd_b_off,
                                   is_va40, R, hdr->svd_qtype, epi_mul, svd_z,
                                   vtcm->overlay_base, vtcm_svd_cap);
            if (rc != Q4_OK) break;
        }

        /* 2. Pack ALL K tiles of X[m_base..m_base+m_cur) into VTCM act_crot ONCE! */
        memset(apj, 0, sizeof(*apj));
        apj->sess      = sess;
        apj->X         = X;
        apj->sx_all    = sx_all;
        apj->m_base    = m_base;
        apj->n_m64     = n_m64;
        apj->k_cols    = K;
        apj->is_g64    = is_g64;
        apj->use_fwht  = use_fwht;
        apj->fwht_seed = hdr->fwht_seed;
        if (use_fwht && hdr->fwht_seed != 0u) cv2_build_fwht_masks(hdr->fwht_seed, apj->fwht_sign_masks);
        for (uint32_t mi = 0u; mi < n_m64; mi++) {
            uint32_t rl = rem_m - mi * 64u;
            apj->mb[mi] = (rl >= 64u) ? 64u : rl;
        }
        uint32_t n_kt_pass = 0u;
        for (uint32_t k0 = 0u; k0 < K && n_kt_pass < nkt_max; k0 += kt_max) {
            uint32_t kt = (k0 + kt_max <= K) ? kt_max : (K - k0);
            apj->k0_arr[n_kt_pass] = k0;
            apj->kt_arr[n_kt_pass] = kt;
            for (uint32_t mi = 0u; mi < n_m64; mi++) {
                apj->act_crot[n_kt_pass * n_m64 + mi] =
                    vtcm->overlay_base + vlay->off_act[n_kt_pass * nm64_max + mi];
            }
            n_kt_pass++;
        }
        apj->n_kt_pass     = n_kt_pass;
        apj->sx_row_stride = ng_max;
        q4_img_pool_dispatch(sess, cv2_act_pack_worker, apj);

        /* 3. Single continuous overlapped Full-K HMX + HVX Epi + SVD-A + SwiGLU pass! */
        memset(pipe, 0, sizeof(*pipe));
        pipe->sess           = sess;
        pipe->dma            = dma;
        pipe->blob_va64      = blob_va64;
        pipe->fmt            = hdr->fmt;
        pipe->wgt_off        = hdr->wgt_off;
        pipe->bias_off       = hdr->bias_off;
        pipe->sceff_off      = hdr->sceff_off;
        pipe->blk_wgt_stride = hdr->blk_wgt_stride;
        pipe->is_va40        = is_va40;
        pipe->use_udma       = use_udma;
        for (uint32_t ki = 0u; ki < n_kt_pass; ki++) {
            pipe->k0_arr[ki] = apj->k0_arr[ki];
            pipe->kt_arr[ki] = apj->kt_arr[ki];
            for (uint32_t mi = 0u; mi < n_m64; mi++) {
                pipe->act_crot[ki * n_m64 + mi] = apj->act_crot[ki * n_m64 + mi];
            }
        }
        pipe->wgt_crot[0] = vtcm->overlay_base + vlay->off_wgt[0];
        pipe->wgt_crot[1] = vtcm->overlay_base + vlay->off_wgt[1];
        pipe->out_crot[0] = vtcm->overlay_base + vlay->off_out[0];
        pipe->out_crot[1] = vtcm->overlay_base + vlay->off_out[1];
        pipe->bias_buf[0] = (uint32_t *)(vtcm->overlay_base + vlay->off_bias[0]);
        pipe->bias_buf[1] = (uint32_t *)(vtcm->overlay_base + vlay->off_bias[1]);
        pipe->sc_vtcm[0]  = vtcm->overlay_base + vlay->off_sc_raw[0];
        pipe->sc_vtcm[1]  = vtcm->overlay_base + vlay->off_sc_raw[1];
        if (is_w4) {
            pipe->w4_raw[0]   = vtcm->overlay_base + vlay->off_w4_raw[0];
            pipe->w4_raw[1]   = vtcm->overlay_base + vlay->off_w4_raw[1];
            pipe->w4_meta_ddr = sidecar_ptr;
        } else {
            pipe->sc_eff_ddr  = (float *)(uintptr_t)sidecar_ptr;
        }
        pipe->sx_all         = sx_all;
        pipe->sc_scratch[0]  = sc_scr + (size_t)0u * ng_max * 64u;
        pipe->sc_scratch[1]  = sc_scr + (size_t)1u * ng_max * 64u;
        pipe->sc_scratch[2]  = sc_scr + (size_t)2u * ng_max * 64u;
        pipe->Y_mbase        = Y_direct ? (Y_direct + (size_t)m_base * y_stride) : NULL;
        pipe->bias_ddr       = bias_ddr;
        pipe->is_last_k_pass = 1;
        pipe->k_pass         = 0u;
        pipe->n_k_chunks     = hdr->n_k_chunks;
        pipe->y_stride       = y_stride;
        pipe->n_kt_pass      = n_kt_pass;
        pipe->g_base         = 0u;
        pipe->ng_pass        = ng_max;
        pipe->sx_row_stride  = ng_max;
        pipe->b_start        = 0u;
        pipe->n_blk64        = hdr->n_blk64;
        pipe->n_m64          = n_m64;
        for (uint32_t mi = 0u; mi < n_m64; mi++) pipe->mb[mi] = apj->mb[mi];
        pipe->orig_accum     = (uint32_t)accum;
        pipe->inv_sh         = cv2_exp2_neg_bias(hdr->scale_exp_bias);
        pipe->epi_mul        = epi_mul;
        pipe->hmx_err        = Q4_OK;
        pipe->split_mode     = split_mode;
        pipe->b_qkv          = b_qkv;
        pipe->b_mlp          = b_mlp;
        pipe->n_tiles        = n_tiles;
        pipe->y_q_mbase      = y_q   ? (y_q   + (size_t)m_base * y_qkv_stride) : NULL;
        pipe->y_k_mbase      = y_k   ? (y_k   + (size_t)m_base * y_qkv_stride) : NULL;
        pipe->y_v_mbase      = y_v   ? (y_v   + (size_t)m_base * y_qkv_stride) : NULL;
        pipe->y_mlp_mbase    = y_mlp ? (y_mlp + (size_t)m_base * y_mlp_stride) : NULL;
        pipe->y_qkv_stride   = y_qkv_stride;
        pipe->y_mlp_stride   = y_mlp_stride;
        pipe->y_blk_a        = y_blk_a;
        pipe->y_blk_gate     = y_blk_gate;
        pipe->svd_a_off      = hdr->svd_a_off;
        pipe->svd_rank       = hdr->svd_rank;
        pipe->svd_qtype      = hdr->svd_qtype;
        if (R > 0u) {
            pipe->svd_z         = svd_z;
            pipe->svd_a_pack[0] = svd_ap_buf + (size_t)0u * R * 64u;
            pipe->svd_a_pack[1] = svd_ap_buf + (size_t)1u * R * 64u;
            pipe->svd_a_pack[2] = svd_ap_buf + (size_t)2u * R * 64u;
            if (is_va40 && svd_a_off[0] != 0u) {
                pipe->svd_a_vtcm[0] = vtcm->overlay_base + svd_a_off[0];
                pipe->svd_a_vtcm[1] = vtcm->overlay_base + svd_a_off[1];
            }
        }
        pipe->hmx_args[0].p     = pipe;
        pipe->hmx_args[0].hslot = 0u;
        pipe->hmx_args[1].p     = pipe;
        pipe->hmx_args[1].hslot = 1u;
        q4_submk_barrier_init(&pipe->bar);

        rc = cv2_fullk_dma_kick(pipe, 0u, 0u, 0u);
        if (rc != Q4_OK) {
            /* Drain any earlier hardware uDMA slots already launched by cv2_fullk_dma_kick
             * before returning/freeing pipe or unlocking VTCM. */
            if (use_udma) (void)q4_dma_wait_all(dma);
            break;
        }

        q4_img_pool_dispatch(sess, cv2_pipe_fullk_worker, pipe);
        if (use_udma) (void)q4_dma_wait_all(dma);
        total_dmas += pipe->dma_transfers;
        {
            int perr = cv2_pipe_collect_err(pipe);
            if (perr != Q4_OK) rc = perr;
        }

        if (M - m_base <= m_step) break;
        m_base += m_step;
    }

    if (out_stats && rc == Q4_OK) {
        out_stats->m_tile_rows     = nm64_max * 64u;
        out_stats->k_tile_cols     = kt_max;
        out_stats->vbuf_bytes      = is_w4 ? (uint32_t)(2u * vlay->w4_raw_slot_bytes) : 0u;
        out_stats->vtcm_used_bytes = (uint32_t)vlay->total_bytes;
        out_stats->dma_transfers   = total_dmas;
        out_stats->used_direct_dma = (uint32_t)(vlay->zero_vbuf && use_udma);
    }

    free(pipe);
    free(apj);
    free(svd_ap_buf);
    free(svd_z);
    free(y_blk_gate);
    free(y_blk_a);
    free(sc_scr);
    free(sx_all);
    return rc;
}

#else

int q4_img_crouton_v2_svd_branch_run(q4_img_session_t *sess,
                                     const q4_hmx_cv2_hdr_t *h,
                                     uint64_t blob_va64,
                                     int is_va40,
                                     const float *X,
                                     float *Y,
                                     uint32_t M,
                                     uint32_t y_stride,
                                     float epi_mul) {
    (void)sess;
    if (!h || h->svd_rank == 0u) return Q4_OK;
    if (is_va40) return Q4_ERR_DMA_FAULT;
    if (!X || !Y || M == 0u || y_stride < h->n_rows) return Q4_ERR_INVALID_ARG;
    const uint32_t r = h->svd_rank;
    const uint32_t N = h->n_rows;
    const uint32_t K = h->k_cols;
    const uint8_t *blob = (const uint8_t *)(uintptr_t)blob_va64;
    const uint16_t *b_ptr = (const uint16_t *)(blob + h->svd_b_off);
    const uint16_t *a_ptr = (const uint16_t *)(blob + h->svd_a_off);
    const float mul = (epi_mul != 0.0f) ? epi_mul : 1.0f;
    float *Z = (float *)cv2_alloc_aligned(128u, (size_t)M * r * sizeof(float));
    if (!Z) return Q4_ERR_INTERNAL;
    for (uint32_t m = 0u; m < M; m++) {
        const float *xm = X + (size_t)m * K;
        for (uint32_t j = 0u; j < r; j++) {
            float acc = 0.0f;
            const uint16_t *bj = b_ptr + (size_t)j * K;
            for (uint32_t k = 0u; k < K; k++) acc += xm[k] * cv2_read_svd_elem(&bj[k], h->svd_qtype);
            Z[(size_t)m * r + j] = acc * mul;
        }
    }
    for (uint32_t m = 0u; m < M; m++) {
        const float *zm = Z + (size_t)m * r;
        float       *ym = Y + (size_t)m * y_stride;
        for (uint32_t n = 0u; n < N; n++) {
            const uint16_t *an = a_ptr + (size_t)n * r;
            float acc = 0.0f;
            for (uint32_t j = 0u; j < r; j++) acc += zm[j] * cv2_read_svd_elem(&an[j], h->svd_qtype);
            ym[n] += acc;
        }
    }
    free(Z);
    return Q4_OK;
}

#endif /* __hexagon__ */

/* =========================================================================
 * 4. Public Entry Point: q4_img_crouton_v2_gemm_run()
 * ========================================================================= */

static CV2_NOINLINE int cv2_gemm_delegate_etn2(q4_img_session_t *sess,
                                               const q4_img_cv2_gemm_params_t *p,
                                               q4_img_cv2_stats_t *out_stats) {
    if ((p->op_flags & Q4_IMG_OP_FLAG_ACCUM_Y) != 0u || p->bias_ddr_va64 != 0ULL) {
        return Q4_ERR_INVALID_ARG;
    }
    q4_img_cv2_swiglu_params_t sp;
    memset(&sp, 0, sizeof(sp));
    sp.blob_va64    = p->blob_va64;
    sp.blob_bytes   = p->blob_bytes;
    sp.x_va         = p->x_va;
    sp.y_va         = p->y_va;
    sp.m_tokens     = p->m_tokens;
    sp.y_stride     = p->y_stride;
    sp.is_va40      = p->is_va40;
    sp.out_mode     = (uint32_t)Q4_IMG_CV2_SWIGLU_OUT_F32;
    sp.op_flags     = p->op_flags & Q4_IMG_OP_FLAG_REF_C;
    sp.epilogue_mul = p->epilogue_mul;
    return q4_img_crouton_v2_swiglu_run(sess, &sp, out_stats);
}

int q4_img_crouton_v2_gemm_run(q4_img_session_t *sess,
                               const q4_img_cv2_gemm_params_t *p,
                               q4_img_cv2_stats_t *out_stats) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!p || p->blob_va64 == 0ULL || (p->blob_va64 & 127ULL) != 0ULL ||
        p->blob_bytes < Q4_HMX_CV2_HDR_BYTES ||
        p->x_va == 0ULL || p->y_va == 0ULL || p->m_tokens == 0u) {
        return Q4_ERR_INVALID_ARG;
    }

    if ((p->op_flags & Q4_IMG_OP_FLAG_ETN2_SWIGLU_F32) != 0u) {
        return cv2_gemm_delegate_etn2(sess, p, out_stats);
    }

    q4_hmx_cv2_hdr_t *hdr = (q4_hmx_cv2_hdr_t *)cv2_alloc_aligned(128u, sizeof(*hdr));
    if (!hdr) return Q4_ERR_INTERNAL;

#ifdef __hexagon__
    int hrc = cv2_read_hdr_safe(sess, p->blob_va64, (int)(p->is_va40 != 0u), hdr);
    if (hrc != Q4_OK) { free(hdr); return hrc; }
#else
    if (p->is_va40) { free(hdr); return Q4_ERR_DMA_FAULT; }
    memcpy(hdr, (const void *)(uintptr_t)p->blob_va64, sizeof(*hdr));
#endif

    if (q4_hmx_cv2_validate_hdr(hdr, p->blob_bytes) != 0) {
        free(hdr);
        return Q4_ERR_INVALID_ARG;
    }

    const uint32_t M        = p->m_tokens;
    const uint32_t N        = hdr->n_rows;
    const uint32_t y_stride = (p->y_stride != 0u) ? p->y_stride : N;
    if (y_stride < N) { free(hdr); return Q4_ERR_INVALID_ARG; }

    /* #205 [PR192-1]: Explicit M ceiling + ILP32 size_t overflow checks for X, Y, and SVD Z
     * before any allocation or tiled M loop (eliminates 32-bit size_t wrap & m_base wrap). */
    {
        size_t x_chk = 0u, y_chk = 0u, z_chk = 0u;
        if (M > (UINT32_MAX - (Q4_IMG_GEMM_MAX_M_SLOTS * 64u)) ||
            !q4_img_f32_bytes((size_t)M, (size_t)hdr->k_cols, &x_chk) ||
            !q4_img_f32_bytes((size_t)M, (size_t)y_stride, &y_chk) ||
            (hdr->svd_rank > 0u && !q4_img_f32_bytes((size_t)M, (size_t)hdr->svd_rank, &z_chk))) {
            free(hdr);
            return Q4_ERR_INVALID_ARG;
        }
        (void)x_chk;
        (void)y_chk;
        (void)z_chk;
    }

    const float *X        = (const float *)(uintptr_t)p->x_va;
    float       *Y        = (float       *)(uintptr_t)p->y_va;
    const float *bias_ddr = (p->bias_ddr_va64 != 0ULL)
                          ? (const float *)(uintptr_t)p->bias_ddr_va64 : NULL;
    const int    accum    = ((p->op_flags & Q4_IMG_OP_FLAG_ACCUM_Y) != 0u) ? 1 : 0;
    const float  epi_mul  = (p->epilogue_mul != 0.0f) ? p->epilogue_mul : 1.0f;

    if ((p->op_flags & Q4_IMG_OP_FLAG_REF_C) != 0u) {
        if (p->is_va40) { free(hdr); return Q4_ERR_DMA_FAULT; }
        int rc = cv2_gemm_ref_c(hdr, (const uint8_t *)(uintptr_t)p->blob_va64,
                                X, Y, bias_ddr, M, y_stride, accum, epi_mul);
        free(hdr);
        return rc;
    }

#ifndef __hexagon__
    (void)sess;
    int rc = cv2_gemm_ref_c(hdr, (const uint8_t *)(uintptr_t)p->blob_va64,
                            X, Y, bias_ddr, M, y_stride, accum, epi_mul);
    free(hdr);
    return rc;
#else
    const uint32_t K        = hdr->k_cols;
    q4_vtcm_arena_t *vtcm = q4_img_session_vtcm(sess);
    q4_dma_ctx_t    *dma  = q4_img_session_dma(sess);
    if (!vtcm || !vtcm->overlay_base || !q4_img_session_hmx_available(sess)) {
        free(hdr);
        return Q4_ERR_HMX_LOCK;
    }
    const int use_udma = (dma && dma->udma_enabled) ? 1 : 0;
    if (p->is_va40 && !use_udma) { free(hdr); return Q4_ERR_DMA_FAULT; }

    /* Require precomputed bias_hilo + sc_eff for S8 modes, compact meta for W4 mode */
    if (hdr->fmt == (uint16_t)Q4_HMX_CV2_FMT_W4_G64_CROT) {
        if ((hdr->flags & Q4_HMX_CV2_FLAG_HAS_W4_COMPACT) == 0u) {
            free(hdr);
            return Q4_ERR_INVALID_ARG;
        }
    } else {
        if ((hdr->flags & (Q4_HMX_CV2_FLAG_HAS_BIAS_HILO | Q4_HMX_CV2_FLAG_HAS_SC_EFF)) !=
            (Q4_HMX_CV2_FLAG_HAS_BIAS_HILO | Q4_HMX_CV2_FLAG_HAS_SC_EFF)) {
            free(hdr);
            return Q4_ERR_INVALID_ARG;
        }
    }

    q4_img_cv2_vtcm_layout_t *vlay =
        (q4_img_cv2_vtcm_layout_t *)cv2_alloc_aligned(64u, sizeof(*vlay));
    if (!vlay) { free(hdr); return Q4_ERR_INTERNAL; }

    const int is_g64 = (hdr->fmt != (uint16_t)Q4_HMX_CV2_FMT_S8_CHAINED) ? 1 : 0;

    /* v4.2.1 PR-D1A [F1+F3]: Prefer Full-K L2-hot pipeline whenever G64/W4 has multiple
     * K tiles or embedded SVD-r32 (eliminates multi-K Y DDR RMW + post-GEMM SVD Y RMW!). */
    if (is_g64 && (K > 1024u || hdr->svd_rank > 0u)) {
        size_t svd_a_off[2] = { 0u, 0u };
        const uint32_t m64_tot = (uint32_t)(((uint64_t)M + 63ULL) >> 6);
        const uint32_t min_nm  = (m64_tot < 6u) ? m64_tot
                               : ((vtcm->overlay_bytes < (size_t)2u * 1024u * 1024u) ? 1u : 6u);
        if (cv2_select_fullk_plan(vlay, svd_a_off, (uintptr_t)vtcm->overlay_base,
                                  vtcm->overlay_bytes, hdr->fmt, M, K, hdr->k_tile,
                                  hdr->svd_rank, (int)(p->is_va40 != 0u), 16u) &&
            vlay->n_m64_slots >= min_nm) {
            int frc = cv2_run_fullk_pipeline(sess, hdr, vlay, svd_a_off,
                                             p->blob_va64, (int)(p->is_va40 != 0u),
                                             X, bias_ddr, M, 0u,
                                             Y, y_stride, accum,
                                             NULL, NULL, NULL, 0u, 0u,
                                             NULL, 0u, 0u,
                                             epi_mul, out_stats);
            free(vlay);
            free(hdr);
            return frc;
        }
    }

    if (!q4_img_cv2_select_plan(vlay, (uintptr_t)vtcm->overlay_base, vtcm->overlay_bytes,
                                hdr->fmt, M, K, hdr->k_tile)) {
        free(vlay);
        free(hdr);
        return Q4_ERR_OOM_VTCM;
    }

    const int      is_w4    = (hdr->fmt == (uint16_t)Q4_HMX_CV2_FMT_W4_G64_CROT) ? 1 : 0;
    const uint32_t kt_max   = vlay->k_tile;
    const uint32_t nm64_max = vlay->n_m64_slots;
    const uint32_t nkt_max  = vlay->n_k_tiles;
    const uint32_t ng_max   = is_g64 ? (kt_max >> 6) : 1u;

    /* Zero-heap sidecar access: 32-bit T1 reads DDR directly; 40-bit dma40 streams
     * per-unit sidecar (256 B..4 KiB) directly through VTCM ping-pong sc_vtcm[0..1]! */
    const uint8_t *sidecar_ptr = (!p->is_va40)
                               ? (const uint8_t *)(uintptr_t)(p->blob_va64 + hdr->sceff_off)
                               : NULL;

    float *sx_all = (float *)cv2_alloc_aligned(128u, (size_t)nkt_max * nm64_max * 64u * ng_max * sizeof(float));
    float *sc_scr = (float *)cv2_alloc_aligned(128u, (size_t)3u * ng_max * 64u * sizeof(float));
    float *y_acc  = (!is_g64 && nkt_max > 1u)
                  ? (float *)cv2_alloc_aligned(128u, (size_t)nm64_max * 64u * 64u * sizeof(float))
                  : NULL;
    cv2_act_job_t *apj  = (cv2_act_job_t *)cv2_alloc_aligned(128u, sizeof(*apj));
    cv2_pipe_t    *pipe = (cv2_pipe_t    *)cv2_alloc_aligned(64u, sizeof(*pipe));
    if (!sx_all || !sc_scr || !apj || !pipe || (!is_g64 && nkt_max > 1u && !y_acc)) {
        free(pipe); free(apj); free(y_acc); free(sc_scr); free(sx_all);
        free(vlay); free(hdr);
        return Q4_ERR_INTERNAL;
    }

    const uint32_t k_pass_span = nkt_max * kt_max;
    const int      use_fwht    = ((hdr->flags & Q4_HMX_CV2_FLAG_FWHT64) != 0u) ? 1 : 0;
    uint32_t       total_dmas  = 0u;
    int            rc          = Q4_OK;

    const uint32_t m_step = nm64_max * 64u;
    for (uint32_t m_base = 0u; m_base < M && rc == Q4_OK; ) {
        uint32_t rem_m = M - m_base;
        uint32_t n_m64 = (uint32_t)(((uint64_t)rem_m + 63ULL) >> 6);
        if (n_m64 > nm64_max) n_m64 = nm64_max;

        for (uint32_t k_pass = 0u; k_pass < K && rc == Q4_OK; k_pass += k_pass_span) {
            const int is_last_kp = (k_pass + k_pass_span >= K) ? 1 : 0;

            /* 1. Pack activations ONCE into VTCM act_crot (shared across all N/64 blocks!) */
            memset(apj, 0, sizeof(*apj));
            apj->sess          = sess;
            apj->X             = X;
            apj->sx_all        = sx_all;
            apj->m_base        = m_base;
            apj->n_m64         = n_m64;
            apj->k_cols        = K;
            apj->is_g64        = is_g64;
            apj->use_fwht      = use_fwht;
            apj->fwht_seed     = hdr->fwht_seed;
            if (use_fwht && hdr->fwht_seed != 0u) cv2_build_fwht_masks(hdr->fwht_seed, apj->fwht_sign_masks);
            for (uint32_t mi = 0u; mi < n_m64; mi++) {
                uint32_t r_left = rem_m - mi * 64u;
                apj->mb[mi] = (r_left >= 64u) ? 64u : r_left;
            }
            uint32_t n_kt_pass = 0u;
            for (uint32_t k0 = k_pass; k0 < K && n_kt_pass < nkt_max; k0 += kt_max) {
                uint32_t kt = (k0 + kt_max <= K) ? kt_max : (K - k0);
                apj->k0_arr[n_kt_pass] = k0;
                apj->kt_arr[n_kt_pass] = kt;
                for (uint32_t mi = 0u; mi < n_m64; mi++) {
                    apj->act_crot[n_kt_pass * n_m64 + mi] =
                        vtcm->overlay_base + vlay->off_act[n_kt_pass * nm64_max + mi];
                }
                n_kt_pass++;
            }
            apj->n_kt_pass     = n_kt_pass;
            apj->sx_row_stride = is_g64 ? (apj->kt_arr[0] >> 6) : 1u;
            q4_img_pool_dispatch(sess, cv2_act_pack_worker, apj);

            /* 2. Direct uDMA -> wgt_crot + HMX + HVX Epilogue pipeline (0 weight-pack!) */
            memset(pipe, 0, sizeof(*pipe));
            pipe->sess           = sess;
            pipe->dma            = dma;
            pipe->blob_va64      = p->blob_va64;
            pipe->fmt            = hdr->fmt;
            pipe->wgt_off        = hdr->wgt_off;
            pipe->bias_off       = hdr->bias_off;
            pipe->sceff_off      = hdr->sceff_off;
            pipe->blk_wgt_stride = hdr->blk_wgt_stride;
            pipe->is_va40        = (int)(p->is_va40 != 0u);
            pipe->use_udma       = use_udma;
            for (uint32_t ki = 0u; ki < n_kt_pass; ki++) {
                pipe->k0_arr[ki] = apj->k0_arr[ki];
                pipe->kt_arr[ki] = apj->kt_arr[ki];
                for (uint32_t mi = 0u; mi < n_m64; mi++) {
                    pipe->act_crot[ki * n_m64 + mi] = apj->act_crot[ki * n_m64 + mi];
                }
            }
            pipe->wgt_crot[0]    = vtcm->overlay_base + vlay->off_wgt[0];
            pipe->wgt_crot[1]    = vtcm->overlay_base + vlay->off_wgt[1];
            pipe->out_crot[0]    = vtcm->overlay_base + vlay->off_out[0];
            pipe->out_crot[1]    = vtcm->overlay_base + vlay->off_out[1];
            pipe->bias_buf[0]    = (uint32_t *)(vtcm->overlay_base + vlay->off_bias[0]);
            pipe->bias_buf[1]    = (uint32_t *)(vtcm->overlay_base + vlay->off_bias[1]);
            pipe->sc_vtcm[0]     = vtcm->overlay_base + vlay->off_sc_raw[0];
            pipe->sc_vtcm[1]     = vtcm->overlay_base + vlay->off_sc_raw[1];
            if (is_w4) {
                pipe->w4_raw[0]  = vtcm->overlay_base + vlay->off_w4_raw[0];
                pipe->w4_raw[1]  = vtcm->overlay_base + vlay->off_w4_raw[1];
                pipe->w4_meta_ddr = sidecar_ptr;
            } else {
                pipe->sc_eff_ddr = (float *)(uintptr_t)sidecar_ptr;
            }
            pipe->sx_all         = sx_all;
            pipe->sc_scratch[0]  = sc_scr + (size_t)0u * ng_max * 64u;
            pipe->sc_scratch[1]  = sc_scr + (size_t)1u * ng_max * 64u;
            pipe->sc_scratch[2]  = sc_scr + (size_t)2u * ng_max * 64u;
            pipe->Y_mbase        = Y + (size_t)m_base * y_stride;
            pipe->y_acc_blk      = (!is_g64 && n_kt_pass > 1u) ? y_acc : NULL;
            pipe->bias_ddr       = bias_ddr;
            pipe->is_last_k_pass = is_last_kp;
            pipe->k_pass         = k_pass;
            pipe->n_k_chunks     = hdr->n_k_chunks;
            pipe->y_stride       = y_stride;
            pipe->n_kt_pass      = n_kt_pass;
            pipe->g_base         = k_pass >> 6;
            pipe->ng_pass        = apj->kt_arr[0] >> 6;
            pipe->n_blk64        = hdr->n_blk64;
            pipe->n_m64          = n_m64;
            for (uint32_t mi = 0u; mi < n_m64; mi++) pipe->mb[mi] = apj->mb[mi];
            pipe->orig_accum     = (uint32_t)accum;
            pipe->inv_sh         = cv2_exp2_neg_bias(hdr->scale_exp_bias);
            pipe->epi_mul        = epi_mul;
            pipe->hmx_err        = Q4_OK;
            pipe->hmx_args[0].p     = pipe;
            pipe->hmx_args[0].hslot = 0u;
            pipe->hmx_args[1].p     = pipe;
            pipe->hmx_args[1].hslot = 1u;
            q4_submk_barrier_init(&pipe->bar);

            /* Kick initial direct uDMA straight into wgt_crot[0] + bias_buf[0]! */
            rc = cv2_dma_kick_unit(pipe, 0u, 0u, 0u);
            if (rc != Q4_OK) {
                if (use_udma) (void)q4_dma_wait_all(dma);
                break;
            }

            q4_img_pool_dispatch(sess, cv2_pipe_worker, pipe);
            if (use_udma) (void)q4_dma_wait_all(dma);
            total_dmas += pipe->dma_transfers;
            {
                int perr = cv2_pipe_collect_err(pipe);
                if (perr != Q4_OK) rc = perr;
            }
        }
        if (M - m_base <= m_step) break;
        m_base += m_step;
    }

    const uint32_t st_m_tile    = nm64_max * 64u;
    const uint32_t st_k_tile    = kt_max;
    const uint32_t st_vbuf_b    = is_w4 ? (uint32_t)(2u * vlay->w4_raw_slot_bytes) : 0u;
    const uint32_t st_vtcm_b    = (uint32_t)vlay->total_bytes;
    const uint32_t st_dir_dma   = (uint32_t)(vlay->zero_vbuf && use_udma);

    /* Free all GEMM scratch BEFORE SVD so peak CDSP heap stays <= ~128 KiB and VTCM is free! */
    free(pipe);
    free(apj);
    free(y_acc);
    free(sc_scr);
    free(sx_all);
    free(vlay);

    /* Optional fused SVDQuant low-rank residual add: multi-threaded HVX tiled streaming! */
    if (rc == Q4_OK && hdr->svd_rank > 0u) {
        rc = q4_img_crouton_v2_svd_branch_run(sess, hdr, p->blob_va64, (int)(p->is_va40 != 0u),
                                              X, Y, M, y_stride, epi_mul);
    }

    if (out_stats && rc == Q4_OK) {
        out_stats->m_tile_rows     = st_m_tile;
        out_stats->k_tile_cols     = st_k_tile;
        out_stats->vbuf_bytes      = st_vbuf_b;
        out_stats->vtcm_used_bytes = st_vtcm_b;
        out_stats->dma_transfers   = total_dmas;
        out_stats->used_direct_dma = st_dir_dma;
    }

    free(hdr);
    return rc;
#endif /* __hexagon__ */
}

/* =========================================================================
 * 5. Harmony v4.1 Track 5B-FLUX2: ET_N/2=32 Fused SwiGLU + blk128 Quantizer
 * ========================================================================= */

static void cv2_ref_unpack_w_row(const q4_hmx_cv2_hdr_t *h, const uint8_t *blob,
                                 uint32_t b, uint32_t local_c, float inv_sh,
                                 float *w_row) {
    const uint32_t half = local_c >> 5;
    const uint32_t c32  = local_c & 31u;

    if (h->fmt == (uint16_t)Q4_HMX_CV2_FMT_S8_CHAINED) {
        const uint32_t kt     = h->k_tile;
        const uint32_t n_g    = kt >> 6;
        const size_t   half_b = (size_t)32u * kt;
        for (uint32_t ki = 0u; ki < h->n_k_chunks; ki++) {
            const uint32_t unit = b * h->n_k_chunks + ki;
            const int8_t  *w_crot = (const int8_t *)(blob + h->wgt_off +
                                    (size_t)unit * h->blk_wgt_stride + (size_t)half * half_b);
            float s_row = 1.0f;
            if ((h->flags & Q4_HMX_CV2_FLAG_HAS_RAW_STATS) != 0u) {
                const float *sr = (const float *)(blob + h->stats_off +
                                  (size_t)unit * Q4_HMX_CV2_STATS_BYTES + 512u);
                s_row = sr[local_c];
            } else if ((h->flags & Q4_HMX_CV2_FLAG_HAS_SC_EFF) != 0u &&
                       (h->flags & Q4_HMX_CV2_FLAG_HAS_BIAS_HILO) != 0u) {
                const float    *sc = (const float *)(blob + h->sceff_off +
                                     (size_t)unit * Q4_HMX_CV2_SCEFF_BYTES);
                const uint32_t *bh = (const uint32_t *)(blob + h->bias_off +
                                     (size_t)unit * Q4_HMX_CV2_BIAS_HILO_BYTES +
                                     (size_t)half * 512u);
                uint32_t e_hi = bh[c32] >> 10;
                uint32_t p_sh = (e_hi <= 16u) ? (16u - e_hi) : 0u;
                s_row = sc[local_c] * ldexpf(1.0f, -(int)p_sh);
            }
            for (uint32_t g = 0u; g < n_g; g++) {
                const int8_t *cg = w_crot + (size_t)g * 2048u;
                for (uint32_t k = 0u; k < 64u; k++) {
                    int8_t q = cg[q4_hmx_cv2_s8_crot_idx(c32, k)];
                    w_row[ki * kt + g * 64u + k] = (float)q * s_row;
                }
            }
        }
    } else if (h->fmt == (uint16_t)Q4_HMX_CV2_FMT_S8_G64) {
        for (uint32_t g = 0u; g < h->n_k_chunks; g++) {
            const uint32_t unit = b * h->n_k_chunks + g;
            const int8_t  *cg   = (const int8_t *)(blob + h->wgt_off +
                                  (size_t)unit * 4096u + (size_t)half * 2048u);
            float s_g = 1.0f;
            if ((h->flags & Q4_HMX_CV2_FLAG_HAS_RAW_STATS) != 0u) {
                const float *sr = (const float *)(blob + h->stats_off +
                                  (size_t)unit * Q4_HMX_CV2_STATS_BYTES + 512u);
                s_g = sr[local_c];
            } else {
                const float    *sc = (const float *)(blob + h->sceff_off +
                                     (size_t)unit * Q4_HMX_CV2_SCEFF_BYTES);
                const uint32_t *bh = (const uint32_t *)(blob + h->bias_off +
                                     (size_t)unit * Q4_HMX_CV2_BIAS_HILO_BYTES +
                                     (size_t)half * 512u);
                uint32_t e_hi = bh[c32] >> 10;
                uint32_t p_sh = (e_hi <= 16u) ? (16u - e_hi) : 0u;
                s_g = sc[local_c] * ldexpf(1.0f, -(int)p_sh);
            }
            for (uint32_t k = 0u; k < 64u; k++) {
                int8_t q = cg[q4_hmx_cv2_s8_crot_idx(c32, k)];
                w_row[g * 64u + k] = (float)q * s_g;
            }
        }
    } else {
        for (uint32_t g = 0u; g < h->n_k_chunks; g++) {
            const uint32_t  unit  = b * h->n_k_chunks + g;
            const uint8_t  *w4_h  = blob + h->wgt_off + (size_t)unit * 2048u + (size_t)half * 1024u;
            const uint16_t *s_f16 = (const uint16_t *)(blob + h->sceff_off +
                                    (size_t)unit * Q4_HMX_CV2_W4_META_BYTES);
            float s_g = cv2_f16_to_f32(s_f16[local_c]) * inv_sh;
            for (uint32_t k = 0u; k < 64u; k++) {
                uint32_t idx  = q4_hmx_cv2_s8_crot_idx(c32, k);
                uint32_t k4   = idx >> 7;
                uint32_t lane = idx & 127u;
                uint8_t  pk   = w4_h[(size_t)(k4 >> 1) * 128u + lane];
                uint32_t q4   = (k4 & 1u) ? ((uint32_t)pk >> 4) : ((uint32_t)pk & 0x0Fu);
                int32_t  s8   = (int32_t)(q4 * 2u) - 15;
                w_row[g * 64u + k] = (float)s8 * s_g;
            }
        }
    }
}

static inline int8_t cv2_quant_sym127(float v, float inv_sc) {
    float qf = v * inv_sc;
    if (qf > 127.0f) qf = 127.0f;
    if (qf < -127.0f) qf = -127.0f;
    long qi = lrintf(qf);
    if (qi > 127L) qi = 127L;
    if (qi < -127L) qi = -127L;
    return (int8_t)qi;
}

static void cv2_quant_blk128_ref(const float *sw128, uint32_t out_mode,
                                 void *y_dst, float *sc_dst, int32_t *sum_dst) {
    if (out_mode == (uint32_t)Q4_IMG_CV2_SWIGLU_OUT_F32) {
        memcpy(y_dst, sw128, 128u * sizeof(float));
        return;
    }
    if (out_mode == (uint32_t)Q4_IMG_CV2_SWIGLU_OUT_U8_G64) {
        uint8_t *u8 = (uint8_t *)y_dst;
        for (uint32_t h = 0u; h < 2u; h++) {
            const float *src = sw128 + h * 64u;
            float amax = 0.0f;
            for (uint32_t i = 0u; i < 64u; i++) {
                float a = fabsf(src[i]);
                if (a > amax) amax = a;
            }
            const float sc     = amax * (1.0f / 127.0f);
            const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            sc_dst[h] = sc;
            for (uint32_t i = 0u; i < 64u; i++) {
                int8_t q = cv2_quant_sym127(src[i], inv_sc);
                u8[h * 64u + i] = (uint8_t)((uint8_t)q ^ 0x80u);
            }
        }
        return;
    }
    float amax = 0.0f;
    for (uint32_t i = 0u; i < 128u; i++) {
        float a = fabsf(sw128[i]);
        if (a > amax) amax = a;
    }
    const float sc     = amax * (1.0f / 127.0f);
    const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    *sc_dst = sc;
    if (out_mode == (uint32_t)Q4_IMG_CV2_SWIGLU_OUT_A8_BLK128) {
        int8_t *i8 = (int8_t *)y_dst;
        int32_t sum_a = 0;
        for (uint32_t i = 0u; i < 128u; i++) {
            int8_t q = cv2_quant_sym127(sw128[i], inv_sc);
            i8[i]  = q;
            sum_a += (int32_t)q;
        }
        *sum_dst = sum_a;
    } else {
        uint8_t *u8 = (uint8_t *)y_dst;
        for (uint32_t i = 0u; i < 128u; i++) {
            int8_t q = cv2_quant_sym127(sw128[i], inv_sc);
            u8[i] = (uint8_t)((uint8_t)q ^ 0x80u);
        }
    }
}

static int cv2_swiglu_ref_c(const q4_hmx_cv2_hdr_t *h, const uint8_t *blob,
                            const float *X, void *Y, float *sc_out, int32_t *sum_out,
                            uint32_t M, uint32_t y_stride, uint32_t sc_stride,
                            uint32_t sum_stride, uint32_t out_mode, float epi_mul) {
    const uint32_t K        = h->k_cols;
    const uint32_t n_blk128 = h->n_rows >> 8;
    const int      use_fwht = ((h->flags & Q4_HMX_CV2_FLAG_FWHT64) != 0u) ? 1 : 0;
    const float    inv_sh   = cv2_exp2_neg_bias(h->scale_exp_bias);
    const uint32_t m_chunk  = (M < 64u) ? M : 64u;

    size_t k_bytes = 0u, blk_bytes = 0u, svd_z_bytes = 0u;
    if (!q4_img_f32_bytes(1u, (size_t)K, &k_bytes) ||
        !q4_img_f32_bytes((size_t)m_chunk, 256u, &blk_bytes) ||
        (h->svd_rank > 0u && !q4_img_f32_bytes((size_t)m_chunk, (size_t)h->svd_rank, &svd_z_bytes))) {
        return Q4_ERR_INVALID_ARG;
    }

    float *x_rot   = (float *)cv2_alloc_aligned(128u, k_bytes);
    float *w_row   = (float *)cv2_alloc_aligned(128u, k_bytes);
    float *blk_f32 = (float *)cv2_alloc_aligned(128u, blk_bytes);
    float *sw128   = (float *)cv2_alloc_aligned(128u, 128u * sizeof(float));
    float *svd_z   = (h->svd_rank > 0u)
                   ? (float *)cv2_alloc_aligned(128u, svd_z_bytes) : NULL;
    if (!x_rot || !w_row || !blk_f32 || !sw128 || (h->svd_rank > 0u && !svd_z)) {
        free(svd_z); free(sw128); free(blk_f32); free(w_row); free(x_rot);
        return Q4_ERR_INTERNAL;
    }

    const uint16_t *a_ptr = (h->svd_rank > 0u) ? (const uint16_t *)(blob + h->svd_a_off) : NULL;
    const uint16_t *b_ptr = (h->svd_rank > 0u) ? (const uint16_t *)(blob + h->svd_b_off) : NULL;

    for (uint32_t m0 = 0u; m0 < M; m0 += m_chunk) {
        const uint32_t mc = (m0 + m_chunk <= M) ? m_chunk : (M - m0);
        if (h->svd_rank > 0u) {
            for (uint32_t mi = 0u; mi < mc; mi++) {
                const float *xm = X + (size_t)(m0 + mi) * K;
                for (uint32_t r = 0u; r < h->svd_rank; r++) {
                    float acc = 0.0f;
                    const uint16_t *br = b_ptr + (size_t)r * K;
                    for (uint32_t k = 0u; k < K; k++) {
                        acc += xm[k] * cv2_read_svd_elem(&br[k], h->svd_qtype);
                    }
                    svd_z[(size_t)mi * h->svd_rank + r] = acc;
                }
            }
        }

        for (uint32_t b128 = 0u; b128 < n_blk128; b128++) {
            for (uint32_t t = 0u; t < 4u; t++) {
                const uint32_t b64 = b128 * 4u + t;
                for (uint32_t lc = 0u; lc < 64u; lc++) {
                    const uint32_t row = b64 * 64u + lc;
                    cv2_ref_unpack_w_row(h, blob, b64, lc, inv_sh, w_row);
                    for (uint32_t mi = 0u; mi < mc; mi++) {
                        const float *xm = X + (size_t)(m0 + mi) * K;
                        const float *xp = xm;
                        if (use_fwht) {
                            cv2_fwht64_apply_row(x_rot, xm, K, h->fwht_seed);
                            xp = x_rot;
                        }
                        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                        uint32_t k = 0u;
                        for (; k + 4u <= K; k += 4u) {
                            s0 += xp[k + 0u] * w_row[k + 0u];
                            s1 += xp[k + 1u] * w_row[k + 1u];
                            s2 += xp[k + 2u] * w_row[k + 2u];
                            s3 += xp[k + 3u] * w_row[k + 3u];
                        }
                        float acc = (s0 + s1) + (s2 + s3);
                        for (; k < K; k++) acc += xp[k] * w_row[k];
                        if (h->svd_rank > 0u) {
                            const uint16_t *ar = a_ptr + (size_t)row * h->svd_rank;
                            const float    *zm = svd_z + (size_t)mi * h->svd_rank;
                            for (uint32_t r = 0u; r < h->svd_rank; r++) {
                                acc += zm[r] * cv2_read_svd_elem(&ar[r], h->svd_qtype);
                            }
                        }
                        blk_f32[(size_t)mi * 256u + t * 64u + lc] = acc * epi_mul;
                    }
                }
            }

            for (uint32_t mi = 0u; mi < mc; mi++) {
                const float *in_row = blk_f32 + (size_t)mi * 256u;
                for (uint32_t t = 0u; t < 4u; t++) {
                    const float *gp = in_row + t * 64u;
                    const float *up = gp + 32u;
                    for (uint32_t c = 0u; c < 32u; c++) {
                        float g = gp[c];
                        sw128[t * 32u + c] = (g / (1.0f + expf(-g))) * up[c];
                    }
                }
                const size_t row_idx = (size_t)(m0 + mi);
                void *y_dst = NULL;
                if (out_mode == (uint32_t)Q4_IMG_CV2_SWIGLU_OUT_F32) {
                    y_dst = (float *)Y + row_idx * y_stride + (size_t)b128 * 128u;
                } else {
                    y_dst = (uint8_t *)Y + row_idx * y_stride + (size_t)b128 * 128u;
                }
                float *sc_dst = NULL;
                if (out_mode == (uint32_t)Q4_IMG_CV2_SWIGLU_OUT_U8_G64) {
                    sc_dst = sc_out + row_idx * sc_stride + (size_t)b128 * 2u;
                } else if (out_mode != (uint32_t)Q4_IMG_CV2_SWIGLU_OUT_F32) {
                    sc_dst = sc_out + row_idx * sc_stride + (size_t)b128;
                }
                int32_t *sum_dst = (out_mode == (uint32_t)Q4_IMG_CV2_SWIGLU_OUT_A8_BLK128)
                                 ? (sum_out + row_idx * sum_stride + (size_t)b128) : NULL;
                cv2_quant_blk128_ref(sw128, out_mode, y_dst, sc_dst, sum_dst);
            }
        }
    }

    free(svd_z);
    free(sw128);
    free(blk_f32);
    free(w_row);
    free(x_rot);
    return Q4_OK;
}

#ifdef __hexagon__

static inline uint32_t cv2_out_mode_to_hvx_bits(uint32_t out_mode) {
    switch (out_mode) {
        case (uint32_t)Q4_IMG_CV2_SWIGLU_OUT_A8_BLK128: return Q4_IMG_ETN2_MODE_A8_BLK128;
        case (uint32_t)Q4_IMG_CV2_SWIGLU_OUT_U8_BLK128: return Q4_IMG_ETN2_MODE_U8_BLK128;
        case (uint32_t)Q4_IMG_CV2_SWIGLU_OUT_U8_G64:    return Q4_IMG_ETN2_MODE_U8_G64;
        default:                                        return Q4_IMG_ETN2_MODE_F32;
    }
}

typedef struct __attribute__((aligned(64))) cv2_etn2_direct_ctx_s {
    cv2_pipe_t *pipe;
    uint8_t    *y_mbase;
    float      *sc_mbase;
    int32_t    *sum_mbase;
    float      *sc_scaled[2];     /* [2][256] DDR buffers when epi_mul != 1.0f */
    uint32_t    q_stride_b;
    uint32_t    q_blk_stride_b;   /* 128 for A8/U8, 512 for F32 */
    uint32_t    sc_stride_b;
    uint32_t    sc_blk_stride;    /* 1 for blk128, 2 for G64, 0 for F32 */
    uint32_t    sum_stride_b;
    uint32_t    n_blk128;
    uint32_t    mode_bits;        /* Q4_IMG_ETN2_MODE_* */
    uint32_t    epi_next_tid[2];  /* atomic work-stealing counter per out_bank */
} cv2_etn2_direct_ctx_t;

static inline void cv2_etn2_run_direct_quad(const cv2_etn2_direct_ctx_t *ctx,
                                            uint32_t b128, uint32_t bank, uint32_t tid) {
    const cv2_pipe_t *p  = ctx->pipe;
    const uint32_t    mi = tid >> 4;
    const uint32_t    q  = tid & 15u;
    const uint32_t    mb = p->mb[mi];
    const uint32_t    r0 = q * 4u;
    if (r0 >= mb) return;

    const uint32_t n_rows  = (mb - r0 >= 4u) ? 4u : (mb - r0);
    const uint32_t row_off = mi * 64u + r0;
    const float   *sc_w    = (ctx->sc_scaled[bank] != NULL)
                           ? ctx->sc_scaled[bank]
                           : (p->sc_eff_ddr + (size_t)b128 * 256u);
    uint8_t *q_ptr = ctx->y_mbase + (size_t)row_off * ctx->q_stride_b +
                     (size_t)b128 * ctx->q_blk_stride_b;
    uint32_t nt_flag = ((((uintptr_t)q_ptr | (uintptr_t)ctx->q_stride_b) & 127u) == 0u)
                     ? Q4_IMG_ETN2_FLAG_NT_STORE : 0u;

    q4_img_etn2_quad128_arg_t arg;
    arg.om_base       = p->out_crot[bank] + (size_t)mi * 8192u + (size_t)q * 128u;
    arg.om_tile_str_b = p->n_m64 * 8192u;
    arg.om_blk_str_b  = 0u;
    arg.sc_w_base     = sc_w;
    arg.sx_4          = p->sx_all + (size_t)mi * 64u + r0;
    arg.q_r0          = q_ptr;
    arg.q_stride_b    = ctx->q_stride_b;
    arg.sc_r0         = ctx->sc_mbase
                      ? (float *)((uint8_t *)ctx->sc_mbase + (size_t)row_off * ctx->sc_stride_b +
                                  (size_t)b128 * ctx->sc_blk_stride * sizeof(float))
                      : NULL;
    arg.sc_stride_b   = ctx->sc_stride_b;
    arg.sum_r0        = ctx->sum_mbase
                      ? (int32_t *)((uint8_t *)ctx->sum_mbase + (size_t)row_off * ctx->sum_stride_b +
                                    (size_t)b128 * sizeof(int32_t))
                      : NULL;
    arg.sum_stride_b  = ctx->sum_stride_b;
    arg.n_blk128      = 1u;
    arg.n_rows_flags  = n_rows | ctx->mode_bits | nt_flag;
    q4_img_hmx_epi_etn2_swiglu_quad128_v81(&arg);
}

/* Overlapped Direct VTCM 4-tile HMX + Fused HVX ET_N/2=32 SwiGLU + Quantizer worker.
 * ZERO intermediate DDR traffic: out_crot[0..1] stay 100% VTCM-resident! */
static void cv2_etn2_direct_worker(void *arg, uint32_t wid, uint32_t nw) {
    cv2_etn2_direct_ctx_t *ctx = (cv2_etn2_direct_ctx_t *)arg;
    cv2_pipe_t            *p   = ctx->pipe;
    const uint32_t n_other     = (nw > 1u) ? (nw - 1u) : 0u;
    const uint32_t n_blk128    = ctx->n_blk128;
    const uint32_t n_tiles_tot = n_blk128 * 4u;
    const uint32_t n_tasks     = p->n_m64 * 16u;
    const uint32_t tile_str_b  = p->n_m64 * 8192u;
    uint32_t seq = 0u;

    /* Single-thread fast path */
    if (n_other == 0u) {
        for (uint32_t b128 = 0u; b128 < n_blk128; b128++) {
            if (!p->is_va40 && p->epi_mul != 1.0f) {
                q4_hvx_vec_scale_copy_f32_v81(ctx->sc_scaled[0],
                                              p->sc_eff_ddr + (size_t)b128 * 256u,
                                              p->epi_mul, 256u);
            }
            for (uint32_t t = 0u; t < 4u; t++) {
                const uint32_t tile_idx = b128 * 4u + t;
                const uint32_t w_cur    = tile_idx & 1u;
                const uint32_t w_nxt    = w_cur ^ 1u;
                if (p->use_udma) (void)q4_dma_wait_all(p->dma);
                if (p->is_va40 && p->sc_vtcm[w_cur] && ctx->sc_scaled[0]) {
                    float *sc_dst = ctx->sc_scaled[0] + (size_t)t * 64u;
                    q4_hvx_copy_vecs_v81(sc_dst, p->sc_vtcm[w_cur], Q4_HMX_CV2_SCEFF_BYTES >> 7);
                    if (p->epi_mul != 1.0f) {
                        q4_hvx_vec_scale_copy_f32_v81(sc_dst, sc_dst, p->epi_mul, 64u);
                    }
                }
                if (tile_idx + 1u < n_tiles_tot) {
                    int drc = cv2_dma_kick_unit(p, w_nxt, tile_idx + 1u, 0u);
                    if (drc != Q4_OK) { p->hmx_err = drc; return; }
                }
                p->hmx_args[w_cur].ki           = 0u;
                p->hmx_args[w_cur].out_bank     = 0u;
                p->hmx_args[w_cur].out_tile_off = t * tile_str_b;
                int hrc = q4_img_session_hmx_submit(p->sess, img_crouton_v2_hmx_cb,
                                                    (void *)&p->hmx_args[w_cur]);
                if (hrc == Q4_OK) hrc = q4_img_session_hmx_wait(p->sess);
                if (hrc != Q4_OK) { p->hmx_err = hrc; return; }
            }
            for (uint32_t tid = 0u; tid < n_tasks; tid++) {
                cv2_etn2_run_direct_quad(ctx, b128, 0u, tid);
            }
        }
        return;
    }

    /* Multi-worker overlapped pipeline:
     *   wid == 0: streams 4 tiles of b128 via direct uDMA + pure-HMX into out_crot[bank],
     *             then joins work-stealing HVX epilogue of b128 - 1!
     *   wid >  0: runs HVX fused SwiGLU+quantizer on out_crot[prev_bank] for b128 - 1! */
    if (wid == 0u && p->use_udma) (void)q4_dma_wait_all(p->dma);
    if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;

    for (uint32_t b128 = 0u; b128 < n_blk128; b128++) {
        const uint32_t bank      = b128 & 1u;
        const uint32_t prev_bank = bank ^ 1u;

        if (wid == 0u) {
            __atomic_store_n(&ctx->epi_next_tid[bank], 0u, __ATOMIC_RELAXED);
            if (!p->is_va40 && p->epi_mul != 1.0f) {
                q4_hvx_vec_scale_copy_f32_v81(ctx->sc_scaled[bank],
                                              p->sc_eff_ddr + (size_t)b128 * 256u,
                                              p->epi_mul, 256u);
            }
            for (uint32_t t = 0u; t < 4u; t++) {
                const uint32_t tile_idx = b128 * 4u + t;
                const uint32_t w_cur    = tile_idx & 1u;
                const uint32_t w_nxt    = w_cur ^ 1u;
                if (p->is_va40 && p->sc_vtcm[w_cur] && ctx->sc_scaled[bank]) {
                    float *sc_dst = ctx->sc_scaled[bank] + (size_t)t * 64u;
                    q4_hvx_copy_vecs_v81(sc_dst, p->sc_vtcm[w_cur], Q4_HMX_CV2_SCEFF_BYTES >> 7);
                    if (p->epi_mul != 1.0f) {
                        q4_hvx_vec_scale_copy_f32_v81(sc_dst, sc_dst, p->epi_mul, 64u);
                    }
                }
                int kicked_next = 0;
                if (tile_idx + 1u < n_tiles_tot) {
                    int drc = cv2_dma_kick_unit(p, w_nxt, tile_idx + 1u, 0u);
                    if (drc != Q4_OK) {
                        __atomic_store_n(&p->hmx_err, drc, __ATOMIC_RELEASE);
                        break;
                    }
                    kicked_next = 1;
                }
                p->hmx_args[w_cur].ki           = 0u;
                p->hmx_args[w_cur].out_bank     = bank;
                p->hmx_args[w_cur].out_tile_off = t * tile_str_b;
                int hrc = q4_img_session_hmx_submit(p->sess, img_crouton_v2_hmx_cb,
                                                    (void *)&p->hmx_args[w_cur]);
                if (hrc == Q4_OK) hrc = q4_img_session_hmx_wait(p->sess);
                if (kicked_next && p->use_udma) (void)q4_dma_wait_all(p->dma);
                if (hrc != Q4_OK) {
                    __atomic_store_n(&p->hmx_err, hrc, __ATOMIC_RELEASE);
                    break;
                }
            }
            if (b128 > 0u && __atomic_load_n(&p->hmx_err, __ATOMIC_RELAXED) == Q4_OK) {
                for (;;) {
                    uint32_t tid = __atomic_fetch_add(&ctx->epi_next_tid[prev_bank], 1u, __ATOMIC_RELAXED);
                    if (tid >= n_tasks) break;
                    cv2_etn2_run_direct_quad(ctx, b128 - 1u, prev_bank, tid);
                }
            }
        } else if (b128 > 0u) {
            for (;;) {
                uint32_t tid = __atomic_fetch_add(&ctx->epi_next_tid[prev_bank], 1u, __ATOMIC_RELAXED);
                if (tid >= n_tasks) break;
                cv2_etn2_run_direct_quad(ctx, b128 - 1u, prev_bank, tid);
            }
        }

        if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
    }

    if (n_blk128 > 0u) {
        const uint32_t last_bank = (n_blk128 - 1u) & 1u;
        for (;;) {
            uint32_t tid = __atomic_fetch_add(&ctx->epi_next_tid[last_bank], 1u, __ATOMIC_RELAXED);
            if (tid >= n_tasks) break;
            cv2_etn2_run_direct_quad(ctx, n_blk128 - 1u, last_bank, tid);
        }
    }
}

typedef struct cv2_etn2_f32_job_s {
    const float *in_base;       /* [m_cur, in_stride_f] interleaved FP32 */
    uint8_t     *y_dst;         /* row 0 dst at b128_off */
    float       *sc_dst;        /* row 0 scale dst at b128_off (or NULL) */
    int32_t     *sum_dst;       /* row 0 sum dst at b128_off (or NULL) */
    uint32_t     m_cur;
    uint32_t     in_stride_b;
    uint32_t     q_stride_b;
    uint32_t     sc_stride_b;
    uint32_t     sum_stride_b;
    uint32_t     n_blk128;
    uint32_t     mode_bits;
} cv2_etn2_f32_job_t;

static void cv2_etn2_f32_worker(void *arg, uint32_t wid, uint32_t nw) {
    const cv2_etn2_f32_job_t *j = (const cv2_etn2_f32_job_t *)arg;
    const uint32_t n_quads = (j->m_cur + 3u) >> 2;
    for (uint32_t q = wid; q < n_quads; q += nw) {
        const uint32_t r0     = q * 4u;
        const uint32_t n_rows = (j->m_cur - r0 >= 4u) ? 4u : (j->m_cur - r0);
        uint8_t *q_ptr = j->y_dst + (size_t)r0 * j->q_stride_b;
        uint32_t nt_flag = ((((uintptr_t)q_ptr | (uintptr_t)j->q_stride_b) & 127u) == 0u)
                         ? Q4_IMG_ETN2_FLAG_NT_STORE : 0u;
        q4_img_etn2_f32_quad128_arg_t ka;
        ka.in_r0        = (const float *)((const uint8_t *)j->in_base + (size_t)r0 * j->in_stride_b);
        ka.in_stride_b  = j->in_stride_b;
        ka.q_r0         = q_ptr;
        ka.q_stride_b   = j->q_stride_b;
        ka.sc_r0        = j->sc_dst
                        ? (float *)((uint8_t *)j->sc_dst + (size_t)r0 * j->sc_stride_b) : NULL;
        ka.sc_stride_b  = j->sc_stride_b;
        ka.sum_r0       = j->sum_dst
                        ? (int32_t *)((uint8_t *)j->sum_dst + (size_t)r0 * j->sum_stride_b) : NULL;
        ka.sum_stride_b = j->sum_stride_b;
        ka.n_blk128     = j->n_blk128;
        ka.n_rows_flags = n_rows | j->mode_bits | nt_flag;
        q4_img_hvx_etn2_f32_swiglu_quad128_v81(&ka);
    }
}

typedef struct cv2_swiglu_exec_s {
    q4_img_session_t                 *sess;
    const q4_img_cv2_swiglu_params_t *p;
    const q4_hmx_cv2_hdr_t           *hdr;
    const q4_img_cv2_vtcm_layout_t   *vlay;
    q4_vtcm_arena_t                  *vtcm;
    q4_dma_ctx_t                     *dma;
    const uint8_t                    *sidecar_ptr;
    const float                      *X;
    void                             *Y;
    float                            *sc_out;
    int32_t                          *sum_out;
    float                            *sx_all;
    cv2_act_job_t                    *apj;
    cv2_pipe_t                       *pipe;
    uint32_t                          q_str_b;
    uint32_t                          sc_str_b;
    uint32_t                          sum_str_b;
    uint32_t                          mode_bits;
    uint32_t                          q_blk_b;
    uint32_t                          sc_blk_st;
    uint32_t                          n_blk128;
    float                             epi_mul;
    int                               use_udma;
    int                               is_g64;
    int                               is_w4;
    int                               use_fwht;
} cv2_swiglu_exec_t;

typedef struct cv2_swiglu_l2_bufs_s {
    float              *sc_scr;
    float              *y_acc;
    float              *blk_f32;
    float              *svd_z;
    uint8_t            *svd_a_raw;
    float              *svd_a_pack;
    uint32_t            svd_n_tile;
    cv2_etn2_f32_job_t *f32j;
} cv2_swiglu_l2_bufs_t;

static CV2_NOINLINE int cv2_swiglu_run_direct_vtcm(const cv2_swiglu_exec_t *e,
                                                   uint32_t *total_dmas_io) {
    const q4_img_cv2_swiglu_params_t *p    = e->p;
    const q4_hmx_cv2_hdr_t           *hdr  = e->hdr;
    const q4_img_cv2_vtcm_layout_t   *vlay = e->vlay;
    cv2_act_job_t                    *apj  = e->apj;
    cv2_pipe_t                       *pipe = e->pipe;
    const uint32_t M        = p->m_tokens;
    const uint32_t K        = hdr->k_cols;
    const uint32_t nm64_max = vlay->n_m64_slots;
    const uint32_t m_step   = nm64_max * 64u;

    const int need_sc_pair = (e->epi_mul != 1.0f || p->is_va40 != 0u) ? 1 : 0;
    cv2_etn2_direct_ctx_t *dctx =
        (cv2_etn2_direct_ctx_t *)cv2_alloc_aligned(64u, sizeof(*dctx));
    float *sc_pair = need_sc_pair
                   ? (float *)cv2_alloc_aligned(128u, 512u * sizeof(float)) : NULL;
    if (!dctx || (need_sc_pair && !sc_pair)) {
        free(sc_pair);
        free(dctx);
        return Q4_ERR_INTERNAL;
    }

    int rc = Q4_OK;
    for (uint32_t m_base = 0u; m_base < M && rc == Q4_OK; ) {
        const uint32_t rem_m = M - m_base;
        uint32_t n_m64 = (uint32_t)(((uint64_t)rem_m + 63ULL) >> 6);
        if (n_m64 > nm64_max) n_m64 = nm64_max;

        memset(apj, 0, sizeof(*apj));
        apj->sess          = e->sess;
        apj->X             = e->X;
        apj->sx_all        = e->sx_all;
        apj->sx_row_stride = 1u;
        apj->m_base        = m_base;
        apj->n_m64         = n_m64;
        apj->k_cols        = K;
        apj->n_kt_pass     = 1u;
        apj->is_g64        = 0;
        apj->use_fwht      = e->use_fwht;
        apj->fwht_seed     = hdr->fwht_seed;
        apj->k0_arr[0]     = 0u;
        apj->kt_arr[0]     = K;
        if (e->use_fwht && hdr->fwht_seed != 0u) cv2_build_fwht_masks(hdr->fwht_seed, apj->fwht_sign_masks);
        for (uint32_t mi = 0u; mi < n_m64; mi++) {
            uint32_t rl = rem_m - mi * 64u;
            apj->mb[mi]       = (rl >= 64u) ? 64u : rl;
            apj->act_crot[mi] = e->vtcm->overlay_base + vlay->off_act[mi];
        }
        q4_img_pool_dispatch(e->sess, cv2_act_pack_worker, apj);

        memset(pipe, 0, sizeof(*pipe));
        pipe->sess           = e->sess;
        pipe->dma            = e->dma;
        pipe->blob_va64      = p->blob_va64;
        pipe->fmt            = hdr->fmt;
        pipe->wgt_off        = hdr->wgt_off;
        pipe->bias_off       = hdr->bias_off;
        pipe->sceff_off      = hdr->sceff_off;
        pipe->blk_wgt_stride = hdr->blk_wgt_stride;
        pipe->is_va40        = (int)(p->is_va40 != 0u);
        pipe->use_udma       = e->use_udma;
        pipe->k0_arr[0]      = 0u;
        pipe->kt_arr[0]      = K;
        for (uint32_t mi = 0u; mi < n_m64; mi++) {
            pipe->act_crot[mi] = e->vtcm->overlay_base + vlay->off_act[mi];
            pipe->mb[mi]       = apj->mb[mi];
        }
        pipe->wgt_crot[0] = e->vtcm->overlay_base + vlay->off_wgt[0];
        pipe->wgt_crot[1] = e->vtcm->overlay_base + vlay->off_wgt[1];
        pipe->out_crot[0] = e->vtcm->overlay_base + vlay->off_out[0];
        pipe->out_crot[1] = e->vtcm->overlay_base + vlay->off_out[1];
        pipe->bias_buf[0] = (uint32_t *)(e->vtcm->overlay_base + vlay->off_bias[0]);
        pipe->bias_buf[1] = (uint32_t *)(e->vtcm->overlay_base + vlay->off_bias[1]);
        pipe->sc_vtcm[0]  = e->vtcm->overlay_base + vlay->off_sc_raw[0];
        pipe->sc_vtcm[1]  = e->vtcm->overlay_base + vlay->off_sc_raw[1];
        pipe->sx_all      = e->sx_all;
        pipe->sc_eff_ddr  = (float *)(uintptr_t)e->sidecar_ptr;
        pipe->n_k_chunks  = 1u;
        pipe->n_kt_pass   = 1u;
        pipe->b_start     = 0u;
        pipe->n_blk64     = hdr->n_blk64;
        pipe->n_m64       = n_m64;
        pipe->epi_mul     = e->epi_mul;
        pipe->hmx_err     = Q4_OK;
        pipe->hmx_args[0].p     = pipe;
        pipe->hmx_args[0].hslot = 0u;
        pipe->hmx_args[1].p     = pipe;
        pipe->hmx_args[1].hslot = 1u;
        q4_submk_barrier_init(&pipe->bar);

        memset(dctx, 0, sizeof(*dctx));
        dctx->pipe           = pipe;
        dctx->y_mbase        = (uint8_t *)e->Y + (size_t)m_base * e->q_str_b;
        dctx->sc_mbase       = e->sc_out  ? (float   *)((uint8_t *)e->sc_out  + (size_t)m_base * e->sc_str_b)  : NULL;
        dctx->sum_mbase      = e->sum_out ? (int32_t *)((uint8_t *)e->sum_out + (size_t)m_base * e->sum_str_b) : NULL;
        dctx->sc_scaled[0]   = sc_pair ? (sc_pair +   0u) : NULL;
        dctx->sc_scaled[1]   = sc_pair ? (sc_pair + 256u) : NULL;
        dctx->q_stride_b     = e->q_str_b;
        dctx->q_blk_stride_b = e->q_blk_b;
        dctx->sc_stride_b    = e->sc_str_b;
        dctx->sc_blk_stride  = e->sc_blk_st;
        dctx->sum_stride_b   = e->sum_str_b;
        dctx->n_blk128       = e->n_blk128;
        dctx->mode_bits      = e->mode_bits;

        rc = cv2_dma_kick_unit(pipe, 0u, 0u, 0u);
        if (rc != Q4_OK) {
            if (e->use_udma) (void)q4_dma_wait_all(e->dma);
            break;
        }
        q4_img_pool_dispatch(e->sess, cv2_etn2_direct_worker, dctx);
        if (e->use_udma) (void)q4_dma_wait_all(e->dma);
        *total_dmas_io += pipe->dma_transfers;
        if (pipe->hmx_err != Q4_OK) rc = pipe->hmx_err;

        if (M - m_base <= m_step) break;
        m_base += m_step;
    }

    free(sc_pair);
    free(dctx);
    return rc;
}

static CV2_NOINLINE int cv2_swiglu_l2_stream_m(const cv2_swiglu_exec_t *e,
                                               const cv2_swiglu_l2_bufs_t *b,
                                               uint32_t m_base, uint32_t n_m64,
                                               uint32_t m_cur, uint32_t *total_dmas_io) {
    const q4_img_cv2_swiglu_params_t *p    = e->p;
    const q4_hmx_cv2_hdr_t           *hdr  = e->hdr;
    const q4_img_cv2_vtcm_layout_t   *vlay = e->vlay;
    cv2_act_job_t                    *apj  = e->apj;
    cv2_pipe_t                       *pipe = e->pipe;
    const uint32_t K        = hdr->k_cols;
    const uint32_t rem_m    = p->m_tokens - m_base;
    const uint32_t kt_max   = vlay->k_tile;
    const uint32_t nm64_max = vlay->n_m64_slots;
    const uint32_t nkt_max  = vlay->n_k_tiles;
    const uint32_t ng_max   = e->is_g64 ? (kt_max >> 6) : 1u;

    memset(apj, 0, sizeof(*apj));
    apj->sess          = e->sess;
    apj->X             = e->X;
    apj->sx_all        = e->sx_all;
    apj->sx_row_stride = e->is_g64 ? (kt_max >> 6) : 1u;
    apj->m_base        = m_base;
    apj->n_m64         = n_m64;
    apj->k_cols        = K;
    apj->is_g64        = e->is_g64;
    apj->use_fwht      = e->use_fwht;
    apj->fwht_seed     = hdr->fwht_seed;
    if (e->use_fwht && hdr->fwht_seed != 0u) cv2_build_fwht_masks(hdr->fwht_seed, apj->fwht_sign_masks);
    for (uint32_t mi = 0u; mi < n_m64; mi++) {
        uint32_t rl = rem_m - mi * 64u;
        apj->mb[mi] = (rl >= 64u) ? 64u : rl;
    }
    uint32_t n_kt_all = 0u;
    for (uint32_t k0 = 0u; k0 < K && n_kt_all < nkt_max; k0 += kt_max) {
        uint32_t kt = (k0 + kt_max <= K) ? kt_max : (K - k0);
        apj->k0_arr[n_kt_all] = k0;
        apj->kt_arr[n_kt_all] = kt;
        for (uint32_t mi = 0u; mi < n_m64; mi++) {
            apj->act_crot[n_kt_all * n_m64 + mi] =
                e->vtcm->overlay_base + vlay->off_act[n_kt_all * nm64_max + mi];
        }
        n_kt_all++;
    }
    apj->n_kt_pass = n_kt_all;
    q4_img_pool_dispatch(e->sess, cv2_act_pack_worker, apj);

    int rc = Q4_OK;
    for (uint32_t b128 = 0u; b128 < e->n_blk128 && rc == Q4_OK; b128++) {
        const uint32_t n_passes = e->is_g64 ? n_kt_all : 1u;
        for (uint32_t kp_i = 0u; kp_i < n_passes && rc == Q4_OK; kp_i++) {
            memset(pipe, 0, sizeof(*pipe));
            pipe->sess           = e->sess;
            pipe->dma            = e->dma;
            pipe->blob_va64      = p->blob_va64;
            pipe->fmt            = hdr->fmt;
            pipe->wgt_off        = hdr->wgt_off;
            pipe->bias_off       = hdr->bias_off;
            pipe->sceff_off      = hdr->sceff_off;
            pipe->blk_wgt_stride = hdr->blk_wgt_stride;
            pipe->is_va40        = (int)(p->is_va40 != 0u);
            pipe->use_udma       = e->use_udma;
            if (e->is_g64) {
                pipe->k0_arr[0] = apj->k0_arr[kp_i];
                pipe->kt_arr[0] = apj->kt_arr[kp_i];
                pipe->n_kt_pass = 1u;
                pipe->k_pass    = apj->k0_arr[kp_i];
                pipe->g_base    = apj->k0_arr[kp_i] >> 6;
                pipe->ng_pass   = apj->kt_arr[kp_i] >> 6;
                pipe->sx_all    = e->sx_all + (size_t)kp_i * n_m64 * 64u * ng_max;
                for (uint32_t mi = 0u; mi < n_m64; mi++) {
                    pipe->act_crot[mi] = apj->act_crot[kp_i * n_m64 + mi];
                }
            } else {
                pipe->n_kt_pass = n_kt_all;
                pipe->k_pass    = 0u;
                pipe->sx_all    = e->sx_all;
                for (uint32_t ki = 0u; ki < n_kt_all; ki++) {
                    pipe->k0_arr[ki] = apj->k0_arr[ki];
                    pipe->kt_arr[ki] = apj->kt_arr[ki];
                    for (uint32_t mi = 0u; mi < n_m64; mi++) {
                        pipe->act_crot[ki * n_m64 + mi] = apj->act_crot[ki * n_m64 + mi];
                    }
                }
            }
            pipe->wgt_crot[0] = e->vtcm->overlay_base + vlay->off_wgt[0];
            pipe->wgt_crot[1] = e->vtcm->overlay_base + vlay->off_wgt[1];
            pipe->out_crot[0] = e->vtcm->overlay_base + vlay->off_out[0];
            pipe->out_crot[1] = e->vtcm->overlay_base + vlay->off_out[1];
            pipe->bias_buf[0] = (uint32_t *)(e->vtcm->overlay_base + vlay->off_bias[0]);
            pipe->bias_buf[1] = (uint32_t *)(e->vtcm->overlay_base + vlay->off_bias[1]);
            pipe->sc_vtcm[0]  = e->vtcm->overlay_base + vlay->off_sc_raw[0];
            pipe->sc_vtcm[1]  = e->vtcm->overlay_base + vlay->off_sc_raw[1];
            if (e->is_w4) {
                pipe->w4_raw[0]   = e->vtcm->overlay_base + vlay->off_w4_raw[0];
                pipe->w4_raw[1]   = e->vtcm->overlay_base + vlay->off_w4_raw[1];
                pipe->w4_meta_ddr = e->sidecar_ptr;
            } else {
                pipe->sc_eff_ddr  = (float *)(uintptr_t)e->sidecar_ptr;
            }
            pipe->sc_scratch[0]  = b->sc_scr + (size_t)0u * ng_max * 64u;
            pipe->sc_scratch[1]  = b->sc_scr + (size_t)1u * ng_max * 64u;
            pipe->sc_scratch[2]  = b->sc_scr + (size_t)2u * ng_max * 64u;
            pipe->Y_mbase        = b->blk_f32;
            pipe->y_acc_blk      = (!e->is_g64 && n_kt_all > 1u) ? b->y_acc : NULL;
            pipe->is_last_k_pass = (kp_i + 1u == n_passes) ? 1 : 0;
            pipe->n_k_chunks     = hdr->n_k_chunks;
            pipe->y_stride       = 256u;
            pipe->b_start        = b128 * 4u;
            pipe->n_blk64        = 4u;
            pipe->n_m64          = n_m64;
            for (uint32_t mi = 0u; mi < n_m64; mi++) pipe->mb[mi] = apj->mb[mi];
            pipe->orig_accum     = (kp_i > 0u) ? 1u : 0u;
            pipe->inv_sh         = cv2_exp2_neg_bias(hdr->scale_exp_bias);
            pipe->epi_mul        = e->epi_mul;
            pipe->hmx_err        = Q4_OK;
            pipe->hmx_args[0].p     = pipe;
            pipe->hmx_args[0].hslot = 0u;
            pipe->hmx_args[1].p     = pipe;
            pipe->hmx_args[1].hslot = 1u;
            q4_submk_barrier_init(&pipe->bar);

            rc = cv2_dma_kick_unit(pipe, 0u, 0u, 0u);
            if (rc != Q4_OK) {
                if (e->use_udma) (void)q4_dma_wait_all(e->dma);
                break;
            }
            q4_img_pool_dispatch(e->sess, cv2_pipe_worker, pipe);
            if (e->use_udma) (void)q4_dma_wait_all(e->dma);
            *total_dmas_io += pipe->dma_transfers;
            {
                int perr = cv2_pipe_collect_err(pipe);
                if (perr != Q4_OK) rc = perr;
            }
        }
        if (rc != Q4_OK) break;

        if (hdr->svd_rank > 0u) {
            /* Dead VTCM out_crot[0] (>= 8..32 KiB) stages va40 A tile without disturbing act_crot! */
            uint8_t       *vtcm_st = e->vtcm->overlay_base + vlay->off_out[0];
            const uint32_t vtcm_cp = (uint32_t)vlay->out_slot_bytes;
            rc = cv2_svd_accum_a_mt(e->sess, b->svd_z, m_cur, b->blk_f32, 256u,
                                    p->blob_va64, hdr->svd_a_off, b128 * 256u, 256u,
                                    (int)(p->is_va40 != 0u), hdr->svd_rank, hdr->svd_qtype,
                                    vtcm_st, vtcm_cp, b->svd_a_raw, b->svd_a_pack, b->svd_n_tile);
            if (rc != Q4_OK) break;
        }

        b->f32j->in_base      = b->blk_f32;
        b->f32j->y_dst        = (uint8_t *)e->Y + (size_t)m_base * e->q_str_b + (size_t)b128 * e->q_blk_b;
        b->f32j->sc_dst       = e->sc_out
                              ? (float *)((uint8_t *)e->sc_out + (size_t)m_base * e->sc_str_b +
                                          (size_t)b128 * e->sc_blk_st * sizeof(float)) : NULL;
        b->f32j->sum_dst      = e->sum_out
                              ? (int32_t *)((uint8_t *)e->sum_out + (size_t)m_base * e->sum_str_b +
                                            (size_t)b128 * sizeof(int32_t)) : NULL;
        b->f32j->m_cur        = m_cur;
        b->f32j->in_stride_b  = 256u * (uint32_t)sizeof(float);
        b->f32j->q_stride_b   = e->q_str_b;
        b->f32j->sc_stride_b  = e->sc_str_b;
        b->f32j->sum_stride_b = e->sum_str_b;
        b->f32j->n_blk128     = 1u;
        b->f32j->mode_bits    = e->mode_bits;
        q4_img_pool_dispatch(e->sess, cv2_etn2_f32_worker, b->f32j);
    }
    return rc;
}

static CV2_NOINLINE int cv2_swiglu_l2_fallback_m(const cv2_swiglu_exec_t *e,
                                                 const cv2_swiglu_l2_bufs_t *b,
                                                 uint32_t m_base, uint32_t n_m64,
                                                 uint32_t m_cur, uint32_t *total_dmas_io) {
    const q4_img_cv2_swiglu_params_t *p    = e->p;
    const q4_hmx_cv2_hdr_t           *hdr  = e->hdr;
    const q4_img_cv2_vtcm_layout_t   *vlay = e->vlay;
    cv2_act_job_t                    *apj  = e->apj;
    cv2_pipe_t                       *pipe = e->pipe;
    const uint32_t K           = hdr->k_cols;
    const uint32_t rem_m       = p->m_tokens - m_base;
    const uint32_t kt_max      = vlay->k_tile;
    const uint32_t nm64_max    = vlay->n_m64_slots;
    const uint32_t nkt_max     = vlay->n_k_tiles;
    const uint32_t ng_max      = e->is_g64 ? (kt_max >> 6) : 1u;
    const uint32_t k_pass_span = nkt_max * kt_max;

    /* Always stream 1 b128 (256 cols -> <= 512 KiB blk_f32, NEVER m_step*N*4 = 36 MiB!). */
    int rc = Q4_OK;
    for (uint32_t b128 = 0u; b128 < e->n_blk128 && rc == Q4_OK; b128++) {
        for (uint32_t k_pass = 0u; k_pass < K && rc == Q4_OK; k_pass += k_pass_span) {
            memset(apj, 0, sizeof(*apj));
            apj->sess          = e->sess;
            apj->X             = e->X;
            apj->sx_all        = e->sx_all;
            apj->m_base        = m_base;
            apj->n_m64         = n_m64;
            apj->k_cols        = K;
            apj->is_g64        = e->is_g64;
            apj->use_fwht      = e->use_fwht;
            apj->fwht_seed     = hdr->fwht_seed;
            if (e->use_fwht && hdr->fwht_seed != 0u) cv2_build_fwht_masks(hdr->fwht_seed, apj->fwht_sign_masks);
            for (uint32_t mi = 0u; mi < n_m64; mi++) {
                uint32_t rl = rem_m - mi * 64u;
                apj->mb[mi] = (rl >= 64u) ? 64u : rl;
            }
            uint32_t n_kt_pass = 0u;
            for (uint32_t k0 = k_pass; k0 < K && n_kt_pass < nkt_max; k0 += kt_max) {
                uint32_t kt = (k0 + kt_max <= K) ? kt_max : (K - k0);
                apj->k0_arr[n_kt_pass] = k0;
                apj->kt_arr[n_kt_pass] = kt;
                for (uint32_t mi = 0u; mi < n_m64; mi++) {
                    apj->act_crot[n_kt_pass * n_m64 + mi] =
                        e->vtcm->overlay_base + vlay->off_act[n_kt_pass * nm64_max + mi];
                }
                n_kt_pass++;
            }
            apj->n_kt_pass     = n_kt_pass;
            apj->sx_row_stride = e->is_g64 ? (apj->kt_arr[0] >> 6) : 1u;
            q4_img_pool_dispatch(e->sess, cv2_act_pack_worker, apj);

            memset(pipe, 0, sizeof(*pipe));
            pipe->sess           = e->sess;
            pipe->dma            = e->dma;
            pipe->blob_va64      = p->blob_va64;
            pipe->fmt            = hdr->fmt;
            pipe->wgt_off        = hdr->wgt_off;
            pipe->bias_off       = hdr->bias_off;
            pipe->sceff_off      = hdr->sceff_off;
            pipe->blk_wgt_stride = hdr->blk_wgt_stride;
            pipe->is_va40        = (int)(p->is_va40 != 0u);
            pipe->use_udma       = e->use_udma;
            for (uint32_t ki = 0u; ki < n_kt_pass; ki++) {
                pipe->k0_arr[ki] = apj->k0_arr[ki];
                pipe->kt_arr[ki] = apj->kt_arr[ki];
                for (uint32_t mi = 0u; mi < n_m64; mi++) {
                    pipe->act_crot[ki * n_m64 + mi] = apj->act_crot[ki * n_m64 + mi];
                }
            }
            pipe->wgt_crot[0] = e->vtcm->overlay_base + vlay->off_wgt[0];
            pipe->wgt_crot[1] = e->vtcm->overlay_base + vlay->off_wgt[1];
            pipe->out_crot[0] = e->vtcm->overlay_base + vlay->off_out[0];
            pipe->out_crot[1] = e->vtcm->overlay_base + vlay->off_out[1];
            pipe->bias_buf[0] = (uint32_t *)(e->vtcm->overlay_base + vlay->off_bias[0]);
            pipe->bias_buf[1] = (uint32_t *)(e->vtcm->overlay_base + vlay->off_bias[1]);
            pipe->sc_vtcm[0]  = e->vtcm->overlay_base + vlay->off_sc_raw[0];
            pipe->sc_vtcm[1]  = e->vtcm->overlay_base + vlay->off_sc_raw[1];
            if (e->is_w4) {
                pipe->w4_raw[0]   = e->vtcm->overlay_base + vlay->off_w4_raw[0];
                pipe->w4_raw[1]   = e->vtcm->overlay_base + vlay->off_w4_raw[1];
                pipe->w4_meta_ddr = e->sidecar_ptr;
            } else {
                pipe->sc_eff_ddr  = (float *)(uintptr_t)e->sidecar_ptr;
            }
            pipe->sx_all         = e->sx_all;
            pipe->sc_scratch[0]  = b->sc_scr + (size_t)0u * ng_max * 64u;
            pipe->sc_scratch[1]  = b->sc_scr + (size_t)1u * ng_max * 64u;
            pipe->sc_scratch[2]  = b->sc_scr + (size_t)2u * ng_max * 64u;
            pipe->Y_mbase        = b->blk_f32;
            pipe->y_acc_blk      = (!e->is_g64 && n_kt_pass > 1u) ? b->y_acc : NULL;
            pipe->is_last_k_pass = (k_pass + k_pass_span >= K) ? 1 : 0;
            pipe->k_pass         = k_pass;
            pipe->n_k_chunks     = hdr->n_k_chunks;
            pipe->y_stride       = 256u;
            pipe->n_kt_pass      = n_kt_pass;
            pipe->g_base         = k_pass >> 6;
            pipe->ng_pass        = apj->kt_arr[0] >> 6;
            pipe->b_start        = b128 * 4u;
            pipe->n_blk64        = 4u;
            pipe->n_m64          = n_m64;
            for (uint32_t mi = 0u; mi < n_m64; mi++) pipe->mb[mi] = apj->mb[mi];
            pipe->orig_accum     = 0u;
            pipe->inv_sh         = cv2_exp2_neg_bias(hdr->scale_exp_bias);
            pipe->epi_mul        = e->epi_mul;
            pipe->hmx_err        = Q4_OK;
            pipe->hmx_args[0].p     = pipe;
            pipe->hmx_args[0].hslot = 0u;
            pipe->hmx_args[1].p     = pipe;
            pipe->hmx_args[1].hslot = 1u;
            q4_submk_barrier_init(&pipe->bar);

            rc = cv2_dma_kick_unit(pipe, 0u, 0u, 0u);
            if (rc != Q4_OK) {
                if (e->use_udma) (void)q4_dma_wait_all(e->dma);
                break;
            }
            q4_img_pool_dispatch(e->sess, cv2_pipe_worker, pipe);
            if (e->use_udma) (void)q4_dma_wait_all(e->dma);
            *total_dmas_io += pipe->dma_transfers;
            {
                int perr = cv2_pipe_collect_err(pipe);
                if (perr != Q4_OK) rc = perr;
            }
        }
        if (rc != Q4_OK) break;

        if (hdr->svd_rank > 0u) {
            uint8_t       *vtcm_st = e->vtcm->overlay_base + vlay->off_out[0];
            const uint32_t vtcm_cp = (uint32_t)vlay->out_slot_bytes;
            rc = cv2_svd_accum_a_mt(e->sess, b->svd_z, m_cur, b->blk_f32, 256u,
                                    p->blob_va64, hdr->svd_a_off, b128 * 256u, 256u,
                                    (int)(p->is_va40 != 0u), hdr->svd_rank, hdr->svd_qtype,
                                    vtcm_st, vtcm_cp, b->svd_a_raw, b->svd_a_pack, b->svd_n_tile);
            if (rc != Q4_OK) break;
        }

        b->f32j->in_base      = b->blk_f32;
        b->f32j->y_dst        = (uint8_t *)e->Y + (size_t)m_base * e->q_str_b + (size_t)b128 * e->q_blk_b;
        b->f32j->sc_dst       = e->sc_out
                              ? (float *)((uint8_t *)e->sc_out + (size_t)m_base * e->sc_str_b +
                                          (size_t)b128 * e->sc_blk_st * sizeof(float)) : NULL;
        b->f32j->sum_dst      = e->sum_out
                              ? (int32_t *)((uint8_t *)e->sum_out + (size_t)m_base * e->sum_str_b +
                                            (size_t)b128 * sizeof(int32_t)) : NULL;
        b->f32j->m_cur        = m_cur;
        b->f32j->in_stride_b  = 256u * (uint32_t)sizeof(float);
        b->f32j->q_stride_b   = e->q_str_b;
        b->f32j->sc_stride_b  = e->sc_str_b;
        b->f32j->sum_stride_b = e->sum_str_b;
        b->f32j->n_blk128     = 1u;
        b->f32j->mode_bits    = e->mode_bits;
        q4_img_pool_dispatch(e->sess, cv2_etn2_f32_worker, b->f32j);
    }
    return rc;
}

static CV2_NOINLINE int cv2_swiglu_run_l2_path(const cv2_swiglu_exec_t *e,
                                               int single_k_pass_stream,
                                               uint32_t *total_dmas_io) {
    const q4_img_cv2_swiglu_params_t *p    = e->p;
    const q4_hmx_cv2_hdr_t           *hdr  = e->hdr;
    const q4_img_cv2_vtcm_layout_t   *vlay = e->vlay;
    const uint32_t M        = p->m_tokens;
    const uint32_t K        = hdr->k_cols;
    const uint32_t kt_max   = vlay->k_tile;
    const uint32_t nm64_max = vlay->n_m64_slots;
    const uint32_t nkt_max  = vlay->n_k_tiles;
    const uint32_t ng_max   = e->is_g64 ? (kt_max >> 6) : 1u;
    const uint32_t m_step   = nm64_max * 64u;
    const uint32_t buf_cols = 256u; /* Always <= 512 KiB L2-hot blk_f32! */

    size_t blk_f32_b = 0u, svd_z_b = 0u;
    if (!q4_img_f32_bytes((size_t)m_step, (size_t)buf_cols, &blk_f32_b) ||
        (hdr->svd_rank > 0u && !q4_img_f32_bytes((size_t)m_step, (size_t)hdr->svd_rank, &svd_z_b))) {
        return Q4_ERR_INVALID_ARG;
    }

    const uint32_t R          = hdr->svd_rank;
    const uint32_t svd_n_tile = (R <= 32u) ? 256u : ((R <= 64u) ? 128u : 64u);

    cv2_swiglu_l2_bufs_t b;
    memset(&b, 0, sizeof(b));
    b.sc_scr     = (float *)cv2_alloc_aligned(128u, (size_t)3u * ng_max * 64u * sizeof(float));
    b.y_acc      = (!e->is_g64 && nkt_max > 1u)
                 ? (float *)cv2_alloc_aligned(128u, (size_t)m_step * 64u * sizeof(float)) : NULL;
    b.blk_f32    = (float *)cv2_alloc_aligned(128u, blk_f32_b);
    b.svd_z      = (R > 0u) ? (float *)cv2_alloc_aligned(128u, svd_z_b) : NULL;
    b.svd_a_raw  = (R > 0u && p->is_va40)
                 ? (uint8_t *)cv2_alloc_aligned(128u, (size_t)svd_n_tile * R * sizeof(uint16_t)) : NULL;
    b.svd_a_pack = (R > 0u)
                 ? (float *)cv2_alloc_aligned(128u, (size_t)svd_n_tile * R * sizeof(float)) : NULL;
    b.svd_n_tile = svd_n_tile;
    b.f32j       = (cv2_etn2_f32_job_t *)cv2_alloc_aligned(64u, sizeof(*b.f32j));

    int rc = Q4_OK;
    if (!b.sc_scr || (!e->is_g64 && nkt_max > 1u && !b.y_acc) || !b.blk_f32 || !b.f32j ||
        (R > 0u && (!b.svd_z || !b.svd_a_pack || (p->is_va40 && !b.svd_a_raw)))) {
        rc = Q4_ERR_INTERNAL;
    }

    for (uint32_t m_base = 0u; m_base < M && rc == Q4_OK; ) {
        const uint32_t rem_m = M - m_base;
        uint32_t n_m64 = (uint32_t)(((uint64_t)rem_m + 63ULL) >> 6);
        if (n_m64 > nm64_max) n_m64 = nm64_max;
        const uint32_t m_cur = (rem_m < n_m64 * 64u) ? rem_m : (n_m64 * 64u);

        if (R > 0u) {
            /* Compute svd_z = (X @ B^T) * epi_mul via multi-threaded HVX BEFORE act_pack! */
            uint8_t       *vtcm_st = e->vtcm->overlay_base + vlay->off_out[0];
            const uint32_t vtcm_cp = (uint32_t)vlay->out_slot_bytes;
            rc = cv2_svd_proj_b_mt(e->sess, e->X, m_base, m_cur, K, p->blob_va64, hdr->svd_b_off,
                                   (int)(p->is_va40 != 0u), R, hdr->svd_qtype, e->epi_mul,
                                   b.svd_z, vtcm_st, vtcm_cp);
            if (rc != Q4_OK) break;
        }

        if (single_k_pass_stream) {
            rc = cv2_swiglu_l2_stream_m(e, &b, m_base, n_m64, m_cur, total_dmas_io);
        } else {
            rc = cv2_swiglu_l2_fallback_m(e, &b, m_base, n_m64, m_cur, total_dmas_io);
        }

        if (M - m_base <= m_step) break;
        m_base += m_step;
    }

    free(b.f32j);
    free(b.svd_a_pack);
    free(b.svd_a_raw);
    free(b.svd_z);
    free(b.blk_f32);
    free(b.y_acc);
    free(b.sc_scr);
    return rc;
}

#endif /* __hexagon__ */

int q4_img_crouton_v2_swiglu_run(q4_img_session_t *sess,
                                 const q4_img_cv2_swiglu_params_t *p,
                                 q4_img_cv2_stats_t *out_stats) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!p || p->blob_va64 == 0ULL || (p->blob_va64 & 127ULL) != 0ULL ||
        p->blob_bytes < Q4_HMX_CV2_HDR_BYTES ||
        p->x_va == 0ULL || p->y_va == 0ULL || p->m_tokens == 0u ||
        p->out_mode > (uint32_t)Q4_IMG_CV2_SWIGLU_OUT_U8_G64) {
        return Q4_ERR_INVALID_ARG;
    }

    q4_hmx_cv2_hdr_t *hdr = (q4_hmx_cv2_hdr_t *)cv2_alloc_aligned(128u, sizeof(*hdr));
    if (!hdr) return Q4_ERR_INTERNAL;

#ifdef __hexagon__
    int hrc = cv2_read_hdr_safe(sess, p->blob_va64, (int)(p->is_va40 != 0u), hdr);
    if (hrc != Q4_OK) { free(hdr); return hrc; }
#else
    if (p->is_va40) { free(hdr); return Q4_ERR_DMA_FAULT; }
    memcpy(hdr, (const void *)(uintptr_t)p->blob_va64, sizeof(*hdr));
#endif

    if (q4_hmx_cv2_validate_hdr(hdr, p->blob_bytes) != 0 ||
        (hdr->flags & Q4_HMX_CV2_FLAG_ETN2_SWIGLU) == 0u ||
        !q4_hmx_cv2_etn2_dims_valid(hdr->n_rows)) {
        free(hdr);
        return Q4_ERR_INVALID_ARG;
    }

    const uint32_t M        = p->m_tokens;
    const uint32_t N        = hdr->n_rows;
    const uint32_t K        = hdr->k_cols;
    const uint32_t N_out    = N >> 1;
    const uint32_t n_blk128 = N_out >> 7;
    const uint32_t out_mode = p->out_mode;
    const uint32_t y_stride = p->y_stride ? p->y_stride : N_out;
    const uint32_t elem_b   = (out_mode == (uint32_t)Q4_IMG_CV2_SWIGLU_OUT_F32) ? 4u : 1u;
    const uint32_t sc_min   = (out_mode == (uint32_t)Q4_IMG_CV2_SWIGLU_OUT_F32) ? 0u
                            : ((out_mode == (uint32_t)Q4_IMG_CV2_SWIGLU_OUT_U8_G64) ? (n_blk128 * 2u) : n_blk128);
    const uint32_t sc_str   = (sc_min > 0u) ? (p->sc_stride ? p->sc_stride : sc_min) : 0u;
    const uint32_t sum_str  = (out_mode == (uint32_t)Q4_IMG_CV2_SWIGLU_OUT_A8_BLK128)
                            ? (p->sum_stride ? p->sum_stride : n_blk128) : 0u;

    if (y_stride < N_out ||
        (sc_min > 0u && (p->sc_out_va == 0ULL || sc_str < sc_min)) ||
        (out_mode == (uint32_t)Q4_IMG_CV2_SWIGLU_OUT_A8_BLK128 &&
         (p->sum_out_va == 0ULL || sum_str < n_blk128))) {
        free(hdr);
        return Q4_ERR_INVALID_ARG;
    }

    {
        size_t x_chk = 0u, y_el = 0u, y_chk = 0u, sc_chk = 0u, sum_chk = 0u, z_chk = 0u;
        if (M > (UINT32_MAX - (Q4_IMG_GEMM_MAX_M_SLOTS * 64u)) ||
            y_stride > (UINT32_MAX / elem_b) ||
            sc_str > (UINT32_MAX / 4u) ||
            sum_str > (UINT32_MAX / 4u) ||
            !q4_img_f32_bytes((size_t)M, (size_t)K, &x_chk) ||
            !q4_img_mul_size((size_t)M, (size_t)y_stride, &y_el) ||
            !q4_img_mul_size(y_el, (size_t)elem_b, &y_chk) ||
            (sc_str > 0u && !q4_img_f32_bytes((size_t)M, (size_t)sc_str, &sc_chk)) ||
            (sum_str > 0u && !q4_img_f32_bytes((size_t)M, (size_t)sum_str, &sum_chk)) ||
            (hdr->svd_rank > 0u && !q4_img_f32_bytes((size_t)M, (size_t)hdr->svd_rank, &z_chk))) {
            free(hdr);
            return Q4_ERR_INVALID_ARG;
        }
        (void)x_chk; (void)y_chk; (void)sc_chk; (void)sum_chk; (void)z_chk;
    }

    const float *X       = (const float *)(uintptr_t)p->x_va;
    void        *Y       = (void        *)(uintptr_t)p->y_va;
    float       *sc_out  = (sc_str > 0u)  ? (float   *)(uintptr_t)p->sc_out_va  : NULL;
    int32_t     *sum_out = (sum_str > 0u) ? (int32_t *)(uintptr_t)p->sum_out_va : NULL;
    const float  epi_mul = (p->epilogue_mul != 0.0f) ? p->epilogue_mul : 1.0f;

    if ((p->op_flags & Q4_IMG_OP_FLAG_REF_C) != 0u) {
        if (p->is_va40) { free(hdr); return Q4_ERR_DMA_FAULT; }
        int rc = cv2_swiglu_ref_c(hdr, (const uint8_t *)(uintptr_t)p->blob_va64,
                                  X, Y, sc_out, sum_out, M, y_stride, sc_str, sum_str,
                                  out_mode, epi_mul);
        free(hdr);
        return rc;
    }

#ifndef __hexagon__
    (void)sess;
    int rc = cv2_swiglu_ref_c(hdr, (const uint8_t *)(uintptr_t)p->blob_va64,
                              X, Y, sc_out, sum_out, M, y_stride, sc_str, sum_str,
                              out_mode, epi_mul);
    free(hdr);
    return rc;
#else
    q4_vtcm_arena_t *vtcm = q4_img_session_vtcm(sess);
    q4_dma_ctx_t    *dma  = q4_img_session_dma(sess);
    if (!vtcm || !vtcm->overlay_base || !q4_img_session_hmx_available(sess)) {
        free(hdr);
        return Q4_ERR_HMX_LOCK;
    }
    const int use_udma = (dma && dma->udma_enabled) ? 1 : 0;
    if (p->is_va40 && !use_udma) { free(hdr); return Q4_ERR_DMA_FAULT; }

    if (hdr->fmt == (uint16_t)Q4_HMX_CV2_FMT_W4_G64_CROT) {
        if ((hdr->flags & Q4_HMX_CV2_FLAG_HAS_W4_COMPACT) == 0u) {
            free(hdr);
            return Q4_ERR_INVALID_ARG;
        }
    } else {
        if ((hdr->flags & (Q4_HMX_CV2_FLAG_HAS_BIAS_HILO | Q4_HMX_CV2_FLAG_HAS_SC_EFF)) !=
            (Q4_HMX_CV2_FLAG_HAS_BIAS_HILO | Q4_HMX_CV2_FLAG_HAS_SC_EFF)) {
            free(hdr);
            return Q4_ERR_INVALID_ARG;
        }
    }

    q4_img_cv2_vtcm_layout_t *vlay =
        (q4_img_cv2_vtcm_layout_t *)cv2_alloc_aligned(64u, sizeof(*vlay));
    if (!vlay) { free(hdr); return Q4_ERR_INTERNAL; }

    const int is_g64    = (hdr->fmt != (uint16_t)Q4_HMX_CV2_FMT_S8_CHAINED) ? 1 : 0;
    const int is_w4     = (hdr->fmt == (uint16_t)Q4_HMX_CV2_FMT_W4_G64_CROT) ? 1 : 0;
    const int use_fwht  = ((hdr->flags & Q4_HMX_CV2_FLAG_FWHT64) != 0u) ? 1 : 0;
    const uint32_t q_str_b    = y_stride * elem_b;
    const uint32_t sc_str_b   = sc_str * (uint32_t)sizeof(float);
    const uint32_t sum_str_b  = sum_str * (uint32_t)sizeof(int32_t);
    const uint32_t mode_bits  = cv2_out_mode_to_hvx_bits(out_mode);
    const uint32_t q_blk_b    = 128u * elem_b;
    const uint32_t sc_blk_st  = (out_mode == (uint32_t)Q4_IMG_CV2_SWIGLU_OUT_U8_G64) ? 2u
                              : ((sc_min > 0u) ? 1u : 0u);

    /* Path A: Direct VTCM 4-tile Zero-DDR Path for single-K S8_CHAINED (svd_rank == 0) */
    int use_direct_vtcm = 0;
    if (hdr->fmt == (uint16_t)Q4_HMX_CV2_FMT_S8_CHAINED &&
        hdr->n_k_chunks == 1u && hdr->svd_rank == 0u) {
        if (q4_img_cv2_select_plan_etn2(vlay, (uintptr_t)vtcm->overlay_base, vtcm->overlay_bytes,
                                        hdr->fmt, M, K, hdr->k_tile, 4u)) {
            use_direct_vtcm = 1;
        }
    }

    /* Path B: L2-hot blk128 tile-streaming (preferred) or chunked fallback */
    int single_k_pass_stream = 0;
    if (!use_direct_vtcm) {
        const uint32_t m64_tot = (uint32_t)(((uint64_t)M + 63ULL) >> 6);
        if (is_g64 && (K & 255u) == 0u) {
            static const uint32_t kt_cands[3] = { 1024u, 512u, 256u };
            static const uint32_t nm_l2[6]    = { 8u, 6u, 4u, 3u, 2u, 1u };
            for (int ki = 0; ki < 3 && !single_k_pass_stream; ki++) {
                uint32_t kt = kt_cands[ki];
                if (kt > K || (K % kt) != 0u) continue;
                uint32_t nkt = K / kt;
                if (nkt == 0u || nkt > Q4_IMG_GEMM_MAX_K_TILES) continue;
                for (int nmi = 0; nmi < 6; nmi++) {
                    uint32_t nm = nm_l2[nmi];
                    if (nm > m64_tot) nm = m64_tot;
                    if (nm == 0u) continue;
                    if (q4_img_cv2_plan_vtcm_etn2(vlay, (uintptr_t)vtcm->overlay_base,
                                                  vtcm->overlay_bytes, hdr->fmt, kt, nm, nkt, 1u)) {
                        single_k_pass_stream = 1;
                        break;
                    }
                }
            }
        }
        if (!single_k_pass_stream) {
            if (!q4_img_cv2_select_plan(vlay, (uintptr_t)vtcm->overlay_base, vtcm->overlay_bytes,
                                        hdr->fmt, M, K, hdr->k_tile)) {
                free(vlay);
                free(hdr);
                return Q4_ERR_OOM_VTCM;
            }
            if ((uint64_t)vlay->n_k_tiles * (uint64_t)vlay->k_tile >= (uint64_t)K) {
                single_k_pass_stream = 1;
            }
        }
    }

    /* Zero-heap sidecar access: 32-bit T1 reads DDR directly; 40-bit dma40 streams
     * per-unit sidecar through VTCM sc_vtcm[0..1] (0 B CDSP heap!). */
    const uint8_t *sidecar_ptr = (!p->is_va40)
                               ? (const uint8_t *)(uintptr_t)(p->blob_va64 + hdr->sceff_off)
                               : NULL;

    const uint32_t kt_max   = vlay->k_tile;
    const uint32_t nm64_max = vlay->n_m64_slots;
    const uint32_t nkt_max  = vlay->n_k_tiles;
    const uint32_t ng_max   = is_g64 ? (kt_max >> 6) : 1u;

    float *sx_all = (float *)cv2_alloc_aligned(128u, (size_t)nkt_max * nm64_max * 64u * ng_max * sizeof(float));
    cv2_act_job_t *apj  = (cv2_act_job_t *)cv2_alloc_aligned(128u, sizeof(*apj));
    cv2_pipe_t    *pipe = (cv2_pipe_t    *)cv2_alloc_aligned(64u, sizeof(*pipe));
    cv2_swiglu_exec_t *ex = (cv2_swiglu_exec_t *)cv2_alloc_aligned(64u, sizeof(*ex));
    if (!sx_all || !apj || !pipe || !ex) {
        free(ex); free(pipe); free(apj); free(sx_all); free(vlay); free(hdr);
        return Q4_ERR_INTERNAL;
    }

    ex->sess        = sess;
    ex->p           = p;
    ex->hdr         = hdr;
    ex->vlay        = vlay;
    ex->vtcm        = vtcm;
    ex->dma         = dma;
    ex->sidecar_ptr = sidecar_ptr;
    ex->X           = X;
    ex->Y           = Y;
    ex->sc_out      = sc_out;
    ex->sum_out     = sum_out;
    ex->sx_all      = sx_all;
    ex->apj         = apj;
    ex->pipe        = pipe;
    ex->q_str_b     = q_str_b;
    ex->sc_str_b    = sc_str_b;
    ex->sum_str_b   = sum_str_b;
    ex->mode_bits   = mode_bits;
    ex->q_blk_b     = q_blk_b;
    ex->sc_blk_st   = sc_blk_st;
    ex->n_blk128    = n_blk128;
    ex->epi_mul     = epi_mul;
    ex->use_udma    = use_udma;
    ex->is_g64      = is_g64;
    ex->is_w4       = is_w4;
    ex->use_fwht    = use_fwht;

    uint32_t total_dmas = 0u;
    int      rc         = use_direct_vtcm
                        ? cv2_swiglu_run_direct_vtcm(ex, &total_dmas)
                        : cv2_swiglu_run_l2_path(ex, single_k_pass_stream, &total_dmas);

    if (out_stats && rc == Q4_OK) {
        out_stats->m_tile_rows     = nm64_max * 64u;
        out_stats->k_tile_cols     = kt_max;
        out_stats->vbuf_bytes      = is_w4 ? (uint32_t)(2u * vlay->w4_raw_slot_bytes) : 0u;
        out_stats->vtcm_used_bytes = (uint32_t)vlay->total_bytes;
        out_stats->dma_transfers   = total_dmas;
        out_stats->used_direct_dma = (uint32_t)(vlay->zero_vbuf && use_udma);
    }

    free(ex);
    free(pipe);
    free(apj);
    free(sx_all);
    free(vlay);
    free(hdr);
    return rc;
#endif /* __hexagon__ */
}

/* =========================================================================
 * 6. v4.2.1 PR-D1A [F1+F4]: q4_img_crouton_v2_gemm_run_split()
 *    Native Q4C2 Row-Split (split3 QKV & single_block linear1 QKV + SwiGLU)
 * ========================================================================= */

static int cv2_split_ref_c(const q4_hmx_cv2_hdr_t *h, const uint8_t *blob,
                           const float *X, const float *bias_ddr,
                           float *y_q, float *y_k, float *y_v, uint32_t y_qkv_stride,
                           uint32_t qkv_dim, float *y_mlp, uint32_t y_mlp_stride,
                           uint32_t mlp_dim, uint32_t M, float epi_mul) {
    const uint32_t N = h->n_rows;
    size_t y_bytes = 0u;
    if (!q4_img_f32_bytes((size_t)M, (size_t)N, &y_bytes)) return Q4_ERR_INVALID_ARG;
    float *full = (float *)cv2_alloc_aligned(128u, y_bytes);
    if (!full) return Q4_ERR_INTERNAL;

    int rc = cv2_gemm_ref_c(h, blob, X, full, bias_ddr, M, N, 0, epi_mul);
    if (rc == Q4_OK) {
        for (uint32_t m = 0u; m < M; m++) {
            const float *src = full + (size_t)m * N;
            memcpy(y_q + (size_t)m * y_qkv_stride, src + 0u * qkv_dim, (size_t)qkv_dim * sizeof(float));
            memcpy(y_k + (size_t)m * y_qkv_stride, src + 1u * qkv_dim, (size_t)qkv_dim * sizeof(float));
            memcpy(y_v + (size_t)m * y_qkv_stride, src + 2u * qkv_dim, (size_t)qkv_dim * sizeof(float));
            if (mlp_dim > 0u && y_mlp) {
                const float *gp = src + 3u * qkv_dim;
                const float *up = gp  + mlp_dim;
                float       *mp = y_mlp + (size_t)m * y_mlp_stride;
                for (uint32_t c = 0u; c < mlp_dim; c++) {
                    float g = gp[c];
                    mp[c] = (g / (1.0f + expf(-g))) * up[c];
                }
            }
        }
    }
    free(full);
    return rc;
}

int q4_img_crouton_v2_gemm_run_split(q4_img_session_t *sess,
                                     const q4_img_cv2_split_params_t *p,
                                     q4_img_cv2_stats_t *out_stats) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!p || p->blob_va64 == 0ULL || (p->blob_va64 & 127ULL) != 0ULL ||
        p->blob_bytes < Q4_HMX_CV2_HDR_BYTES ||
        p->x_va == 0ULL || p->y_q_va == 0ULL || p->y_k_va == 0ULL || p->y_v_va == 0ULL ||
        p->m_tokens == 0u || p->qkv_dim == 0u || (p->qkv_dim & 63u) != 0u ||
        (p->mlp_dim & 63u) != 0u || (p->mlp_dim > 0u && p->y_mlp_va == 0ULL)) {
        return Q4_ERR_INVALID_ARG;
    }
    if (p->is_va40 == 0u && (p->blob_va64 >> 32) != 0ULL) {
        return Q4_ERR_INVALID_ARG;
    }
#if UINTPTR_MAX == 0xFFFFFFFFu
    if ((p->bias_ddr_va64 >> 32) != 0ULL || (p->x_va >> 32) != 0ULL ||
        (p->y_q_va >> 32) != 0ULL || (p->y_k_va >> 32) != 0ULL || (p->y_v_va >> 32) != 0ULL ||
        (p->mlp_dim > 0u && (p->y_mlp_va >> 32) != 0ULL)) {
        return Q4_ERR_INVALID_ARG;
    }
#endif

    const uint32_t qkv_dim      = p->qkv_dim;
    const uint32_t mlp_dim      = p->mlp_dim;
    const uint32_t y_qkv_stride = p->y_qkv_stride ? p->y_qkv_stride : qkv_dim;
    const uint32_t y_mlp_stride = (mlp_dim > 0u) ? (p->y_mlp_stride ? p->y_mlp_stride : mlp_dim) : 0u;
    if (y_qkv_stride < qkv_dim || (mlp_dim > 0u && y_mlp_stride < mlp_dim)) {
        return Q4_ERR_INVALID_ARG;
    }

    const uint64_t exp_n64 = 3ULL * (uint64_t)qkv_dim + 2ULL * (uint64_t)mlp_dim;
    if (exp_n64 > (uint64_t)UINT32_MAX) return Q4_ERR_INVALID_ARG;

    q4_hmx_cv2_hdr_t *hdr = (q4_hmx_cv2_hdr_t *)cv2_alloc_aligned(128u, sizeof(*hdr));
    if (!hdr) return Q4_ERR_INTERNAL;

#ifdef __hexagon__
    int hrc = cv2_read_hdr_safe(sess, p->blob_va64, (int)(p->is_va40 != 0u), hdr);
    if (hrc != Q4_OK) { free(hdr); return hrc; }
#else
    if (p->is_va40) { free(hdr); return Q4_ERR_DMA_FAULT; }
    memcpy(hdr, (const void *)(uintptr_t)p->blob_va64, sizeof(*hdr));
#endif

    if (q4_hmx_cv2_validate_hdr(hdr, p->blob_bytes) != 0 ||
        hdr->n_rows != (uint32_t)exp_n64 ||
        (p->expected_k_cols != 0u && hdr->k_cols != p->expected_k_cols) ||
        (hdr->flags & Q4_HMX_CV2_FLAG_ETN2_SWIGLU) != 0u) {
        free(hdr);
        return Q4_ERR_INVALID_ARG;
    }

    const uint32_t M        = p->m_tokens;
    const uint32_t K        = hdr->k_cols;
    const float   *X        = (const float *)(uintptr_t)p->x_va;
    const float   *bias_ddr = (p->bias_ddr_va64 != 0ULL)
                            ? (const float *)(uintptr_t)p->bias_ddr_va64 : NULL;
    float         *y_q      = (float *)(uintptr_t)p->y_q_va;
    float         *y_k      = (float *)(uintptr_t)p->y_k_va;
    float         *y_v      = (float *)(uintptr_t)p->y_v_va;
    float         *y_mlp    = (mlp_dim > 0u) ? (float *)(uintptr_t)p->y_mlp_va : NULL;
    const float    epi_mul  = (p->epilogue_mul != 0.0f) ? p->epilogue_mul : 1.0f;

    {
        size_t x_chk = 0u, qkv_chk = 0u, mlp_chk = 0u, z_chk = 0u;
        if (M > (UINT32_MAX - (Q4_IMG_GEMM_MAX_M_SLOTS * 64u)) ||
            !q4_img_f32_bytes((size_t)M, (size_t)K, &x_chk) ||
            !q4_img_f32_bytes((size_t)M, (size_t)y_qkv_stride, &qkv_chk) ||
            (mlp_dim > 0u && !q4_img_f32_bytes((size_t)M, (size_t)y_mlp_stride, &mlp_chk)) ||
            (hdr->svd_rank > 0u && !q4_img_f32_bytes((size_t)M, (size_t)hdr->svd_rank, &z_chk))) {
            free(hdr);
            return Q4_ERR_INVALID_ARG;
        }
        (void)x_chk; (void)qkv_chk; (void)mlp_chk; (void)z_chk;
    }

    if ((p->op_flags & Q4_IMG_OP_FLAG_REF_C) != 0u) {
        if (p->is_va40) { free(hdr); return Q4_ERR_DMA_FAULT; }
        int rc = cv2_split_ref_c(hdr, (const uint8_t *)(uintptr_t)p->blob_va64,
                                 X, bias_ddr, y_q, y_k, y_v, y_qkv_stride, qkv_dim,
                                 y_mlp, y_mlp_stride, mlp_dim, M, epi_mul);
        free(hdr);
        return rc;
    }

#ifndef __hexagon__
    (void)sess;
    int rc = cv2_split_ref_c(hdr, (const uint8_t *)(uintptr_t)p->blob_va64,
                             X, bias_ddr, y_q, y_k, y_v, y_qkv_stride, qkv_dim,
                             y_mlp, y_mlp_stride, mlp_dim, M, epi_mul);
    free(hdr);
    return rc;
#else
    q4_vtcm_arena_t *vtcm = q4_img_session_vtcm(sess);
    q4_dma_ctx_t    *dma  = q4_img_session_dma(sess);
    if (!vtcm || !vtcm->overlay_base || !q4_img_session_hmx_available(sess)) {
        free(hdr);
        return Q4_ERR_HMX_LOCK;
    }
    if (p->is_va40 && (!dma || !dma->udma_enabled)) {
        free(hdr);
        return Q4_ERR_DMA_FAULT;
    }
    if (hdr->fmt == (uint16_t)Q4_HMX_CV2_FMT_W4_G64_CROT) {
        if ((hdr->flags & Q4_HMX_CV2_FLAG_HAS_W4_COMPACT) == 0u) {
            free(hdr);
            return Q4_ERR_INVALID_ARG;
        }
    } else {
        if ((hdr->flags & (Q4_HMX_CV2_FLAG_HAS_BIAS_HILO | Q4_HMX_CV2_FLAG_HAS_SC_EFF)) !=
            (Q4_HMX_CV2_FLAG_HAS_BIAS_HILO | Q4_HMX_CV2_FLAG_HAS_SC_EFF)) {
            free(hdr);
            return Q4_ERR_INVALID_ARG;
        }
    }

    q4_img_cv2_vtcm_layout_t *vlay =
        (q4_img_cv2_vtcm_layout_t *)cv2_alloc_aligned(64u, sizeof(*vlay));
    if (!vlay) { free(hdr); return Q4_ERR_INTERNAL; }

    size_t svd_a_off[2] = { 0u, 0u };
    const uint32_t max_nm = (mlp_dim > 0u) ? 12u : 16u;
    if (!cv2_select_fullk_plan(vlay, svd_a_off, (uintptr_t)vtcm->overlay_base,
                               vtcm->overlay_bytes, hdr->fmt, M, K, hdr->k_tile,
                               hdr->svd_rank, (int)(p->is_va40 != 0u), max_nm)) {
        free(vlay);
        free(hdr);
        return Q4_ERR_OOM_VTCM;
    }

    const uint32_t split_mode = (mlp_dim > 0u) ? 2u : 1u;
    int rc = cv2_run_fullk_pipeline(sess, hdr, vlay, svd_a_off,
                                    p->blob_va64, (int)(p->is_va40 != 0u),
                                    X, bias_ddr, M, split_mode,
                                    NULL, 0u, 0,
                                    y_q, y_k, y_v, y_qkv_stride, qkv_dim,
                                    y_mlp, y_mlp_stride, mlp_dim,
                                    epi_mul, out_stats);
    free(vlay);
    free(hdr);
    return rc;
#endif /* __hexagon__ */
}
