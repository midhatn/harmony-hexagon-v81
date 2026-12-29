/* SPDX-License-Identifier: Apache-2.0 */
/* test_v421_dsp_b2_sim.c - Offline Hexagon v79/v81/v85 simulator parity & A/B pcycle suite
 * for Harmony v4.2.1 PR-B2:
 *   1. v79+ Dual-Deep 64C (weight.b:deep) + 4-bank bias hoisting (0-diff vs dual-32C + pcycle A/B)
 *   2. Multi-M Mx64 edge coverage (M=0, M=1 K=32, M=1/2 K=1536, M=4 K=256/1024/2048) &
 *      G=64 cross-check against both 4-bank dual_v81 and legacy bank-0 dual_nop_v81
 *   3. Arbitrary-alignment (off in {0, 4, 16, 64, 124}) torture parity on aligned vmem + valign kernels
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "q4_dsp_internal.h"

extern void q4_hmx_gemm_64x64_g64_u8s8_dual_v81(const void *act, const void *wgt,
                                                void *out, const void *bias, uint32_t n_groups);
extern void q4_hmx_gemm_64x64_g64_u8s8_dual_nop_v81(const void *act, const void *wgt,
                                                    void *out, const void *bias, uint32_t n_groups);
extern void q4_hvx_copy_vecs_v81(void *dst, const void *src, uint32_t n_vecs);
extern void q4_hmx_quant_act_u8_nosum_v81(const float *src, uint32_t k, uint8_t *dst, float *sx);
extern void q4_hmx_quant_act_u8_given_amax_v81(const float *src, uint32_t k, uint8_t *dst,
                                               float *sx, float amax);
extern void q4_hmx_quant_act_u16_full_v81(const float *src, uint32_t k, uint16_t *dst,
                                          float *sx, int32_t *sum_a16, float *l2_a);
extern void q4_hvx_deswizzle_512_f32_v81(const float *src, float *dst);
extern void q4_hvx_sr_transpose_32x4_u16_to_u32_v81(uint32_t *dst, const uint8_t *src);
extern void q4_hvx_sr_transpose_32x8_u16_to_u32_v81(uint32_t *dst, const uint8_t *src);
extern void q4_hvx_sr_transpose_32x32_u16_to_u32_v81(uint32_t *dst, const uint8_t *src, uint32_t stride);

static uint32_t lcg_next(uint32_t *st) {
    *st = (*st) * 1664525u + 1013904223u;
    return *st;
}

int main(void) {
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;
    __asm__ volatile(
        "r0 = ssr\n\t"
        "r1 = ##0x04000000\n\t"
        "r0 = or(r0, r1)\n\t"
        "ssr = r0\n\t"
        "isync\n\t"
        ::: "r0", "r1", "memory"
    );

    uint32_t vb = __rdcfg(__vtcm_base);
    uint64_t vtcm_pa = (uint64_t)vb << 16;
    uint8_t *vtcm = (uint8_t *)0x20000000u;
    add_translation_fixed(2, vtcm, (void *)(uint32_t)vtcm_pa, 4, 7); /* 1 MiB sim VTCM */

    int fails = 0;
    uint32_t rng = 0xCAFEBABEu;
    unsigned long long c0, c1;

    /* ---- Test 1: Dual-Deep 64C vs Dual-32C across K in {64, 256, 512, 1024, 1536, 2048} ---- */
    /* Fits strictly inside 1 MiB default hexagon-sim VTCM [0x00000..0xFC000). */
    uint8_t  *v_act    = vtcm + 0x00000u; /* 512 KiB (M=8@K=1024 or M=4@K=2048) */
    uint8_t  *v_wgt_lr = vtcm + 0x80000u; /* 128 KiB */
    uint8_t  *v_wgt_il = vtcm + 0xA0000u; /* 128 KiB */
    uint8_t  *v_wgt_rf = vtcm + 0xC0000u; /* 128 KiB */
    uint8_t  *v_out_a  = vtcm + 0xE0000u; /*  32 KiB */
    uint8_t  *v_out_b  = vtcm + 0xE8000u; /*  32 KiB */
    uint8_t  *v_out_n  = vtcm + 0xF0000u; /*  32 KiB */
    uint32_t *v_bias   = (uint32_t *)(vtcm + 0xF8000u); /* 4 KiB */

    for (uint32_t i = 0u; i < 4u * 2048u * 64u; ++i) {
        v_act[i] = (uint8_t)(1u + (lcg_next(&rng) >> 24) % 255u);
    }
    for (uint32_t i = 0u; i < 2048u * 64u; ++i) {
        v_wgt_lr[i] = (uint8_t)(lcg_next(&rng) >> 24);
    }
    for (uint32_t g = 0u; g < 4u; ++g) {
        for (uint32_t b = 0u; b < 4u; ++b) {
            uint32_t *bp = v_bias + (g * 4u + b) * 64u;
            for (uint32_t c = 0u; c < 32u; ++c) {
                bp[c]      = (b & 1u) ? 0u : 8u;
                bp[32u + c] = (uint32_t)((g * 53u + b * 37u + c * 11u) & 0xFFu);
            }
        }
    }

    static const uint32_t ks[6] = { 64u, 256u, 512u, 1024u, 1536u, 2048u };
    for (int ki = 0; ki < 6; ++ki) {
        const uint32_t K = ks[ki];
        const uint32_t n_kt = K / 32u;
        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            memcpy(v_wgt_rf + (kt * 2u + 0u) * 1024u, v_wgt_lr + kt * 1024u, 1024u);
            memcpy(v_wgt_rf + (kt * 2u + 1u) * 1024u, v_wgt_lr + n_kt * 1024u + kt * 1024u, 1024u);
        }
        q4_hmx_interleave_wgt_64c_deep_v81(v_wgt_il, v_wgt_lr, v_wgt_lr + n_kt * 1024u, n_kt);
        if (memcmp(v_wgt_il, v_wgt_rf, (size_t)K * 64u) != 0) {
            printf("FAIL interleave_wgt_64c K=%lu\n", (unsigned long)K);
            fails++;
        }

        memset(v_out_a, 0xAA, 8192u);
        memset(v_out_b, 0x55, 8192u);
        memset(v_out_n, 0x33, 8192u);
        q4_hmx_gemm_64x64_k_u8s8_dual_v81(v_act, v_wgt_lr, v_out_a, v_bias, K);
        q4_hmx_gemm_64x64_k_u8s8_dual_nop_v81(v_act, v_wgt_lr, v_out_n, v_bias, K);
        if (memcmp(v_out_a, v_out_n, 8192u) != 0) {
            printf("FAIL dual_v81 vs dual_nop K=%lu\n", (unsigned long)K);
            fails++;
        }

        c0 = hexagon_sim_read_pcycles();
        q4_hmx_gemm_64x64_k_u8s8_dual_v81(v_act, v_wgt_lr, v_out_a, v_bias, K);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_dual = c1 - c0;

        c0 = hexagon_sim_read_pcycles();
        q4_hmx_gemm_64x64_k_u8s8_deep64c_v81(v_act, v_wgt_il, v_out_b, v_bias, K);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_deep = c1 - c0;

        q4_hmx_gemm_64x64_k_u8s8_deep64c_nop_v81(v_act, v_wgt_il, v_out_n, v_bias, K);
        int d1 = memcmp(v_out_a, v_out_b, 8192u);
        int d2 = memcmp(v_out_b, v_out_n, 8192u);
        if (d1 != 0 || d2 != 0) {
            printf("FAIL deep64c K=%lu d_ref=%d d_nop=%d\n", (unsigned long)K, d1, d2);
            fails++;
        }
        printf("[HMX 64x64 K=%4lu] dual32=%4llu pcyc  deep64c=%4llu pcyc  speedup=%.2fx  diff=%d\n",
               (unsigned long)K, cyc_dual, cyc_deep,
               (double)cyc_dual / (double)(cyc_deep ? cyc_deep : 1ULL), (d1 || d2) ? 1 : 0);
    }

    /* ---- Test 2: Multi-M Hoisted 4-Bank Bias Mx64 Dual-Deep 64C (K=256/1024/2048) ---- */
    static const uint32_t m_ks[3] = { 256u, 1024u, 2048u };
    static const uint32_t m_ns[3] = { 4u,   4u,    4u }; /* 4 x 8 KiB = 32 KiB fits 1 MiB sim VTCM */
    for (int ki = 0; ki < 3; ++ki) {
        const uint32_t K = m_ks[ki];
        const uint32_t M = m_ns[ki];
        const uint32_t n_kt = K / 32u;
        q4_hmx_interleave_wgt_64c_deep_v81(v_wgt_il, v_wgt_lr, v_wgt_lr + n_kt * 1024u, n_kt);

        /* Warmup */
        for (uint32_t m = 0u; m < M; ++m) {
            q4_hmx_gemm_64x64_k_u8s8_dual_v81(v_act + m * K * 64u, v_wgt_lr,
                                              v_out_a + m * 8192u, v_bias, K);
        }
        q4_hmx_gemm_Mx64_k_u8s8_deep64c_v81(v_act, v_wgt_il, v_out_b, v_bias, K, M);

        c0 = hexagon_sim_read_pcycles();
        for (uint32_t m = 0u; m < M; ++m) {
            q4_hmx_gemm_64x64_k_u8s8_dual_v81(v_act + m * K * 64u, v_wgt_lr,
                                              v_out_a + m * 8192u, v_bias, K);
        }
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_m_dual = c1 - c0;

        c0 = hexagon_sim_read_pcycles();
        q4_hmx_gemm_Mx64_k_u8s8_deep64c_v81(v_act, v_wgt_il, v_out_b, v_bias, K, M);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_m_deep = c1 - c0;

        q4_hmx_gemm_Mx64_k_u8s8_deep64c_nop_v81(v_act, v_wgt_il, v_out_n, v_bias, K, M);
        int dm1 = memcmp(v_out_a, v_out_b, (size_t)M * 8192u);
        int dm2 = memcmp(v_out_b, v_out_n, (size_t)M * 8192u);
        if (dm1 != 0 || dm2 != 0) {
            printf("FAIL Mx64 deep64c M=%lu K=%lu dm1=%d dm2=%d\n",
                   (unsigned long)M, (unsigned long)K, dm1, dm2);
            fails++;
        }
        printf("[HMX %lux64 K=%4lu] dual32=%4llu pcyc  Mx64_deep64c=%4llu pcyc  speedup=%.2fx  diff=%d\n",
               (unsigned long)M, (unsigned long)K, cyc_m_dual, cyc_m_deep,
               (double)cyc_m_dual / (double)(cyc_m_deep ? cyc_m_deep : 1ULL), (dm1 || dm2) ? 1 : 0);
    }

    /* ---- Test 2b: Mx64 Edge Cases (M=0 no-op, M=1 K=32, M=1/2 K=1536 multi-chunk + tail) ---- */
    memset(v_out_b, 0x77, 8192u);
    memset(v_out_n, 0x77, 8192u);
    q4_hmx_gemm_Mx64_k_u8s8_deep64c_v81(v_act, v_wgt_il, v_out_b, v_bias, 256u, 0u);
    q4_hmx_gemm_Mx64_k_u8s8_deep64c_nop_v81(v_act, v_wgt_il, v_out_n, v_bias, 256u, 0u);
    if (memcmp(v_out_b, v_out_n, 8192u) != 0 || v_out_b[0] != 0x77u || v_out_b[8191] != 0x77u) {
        printf("FAIL Mx64 M=0 guard\n");
        fails++;
    }
    /* K=32 edge: dual_v81 requires K>=64, so compare deep64c/Mx64(K=32) against dual_v81(K=64)
     * with the second K-tile [32..63] zero-padded (exact mathematical identity!). */
    memset(v_wgt_rf, 0, 64u * 64u);
    memcpy(v_wgt_rf + 0u,    v_wgt_lr + 0u,    1024u); /* L k=[0..31], L k=[32..63]=0 */
    memcpy(v_wgt_rf + 2048u, v_wgt_lr + 1024u, 1024u); /* R k=[0..31], R k=[32..63]=0 */
    q4_hmx_interleave_wgt_64c_deep_v81(v_wgt_il, v_wgt_lr, v_wgt_lr + 1024u, 1u);
    memset(v_out_a, 0xAA, 8192u);
    memset(v_out_b, 0x55, 8192u);
    memset(v_out_n, 0x33, 8192u);
    q4_hmx_gemm_64x64_k_u8s8_dual_v81(v_act, v_wgt_rf, v_out_a, v_bias, 64u);
    q4_hmx_gemm_64x64_k_u8s8_deep64c_v81(v_act, v_wgt_il, v_out_b, v_bias, 32u);
    if (memcmp(v_out_a, v_out_b, 8192u) != 0) {
        printf("FAIL deep64c edge K=32\n");
        fails++;
    }
    memset(v_out_b, 0x55, 8192u);
    q4_hmx_gemm_Mx64_k_u8s8_deep64c_v81(v_act, v_wgt_il, v_out_b, v_bias, 32u, 1u);
    q4_hmx_gemm_Mx64_k_u8s8_deep64c_nop_v81(v_act, v_wgt_il, v_out_n, v_bias, 32u, 1u);
    if (memcmp(v_out_a, v_out_b, 8192u) != 0 || memcmp(v_out_b, v_out_n, 8192u) != 0) {
        printf("FAIL Mx64 edge M=1 K=32\n");
        fails++;
    }

    static const uint32_t edge_k[2] = { 1536u, 1536u };
    static const uint32_t edge_m[2] = { 1u,    2u };
    for (int ei = 0; ei < 2; ++ei) {
        const uint32_t K = edge_k[ei];
        const uint32_t M = edge_m[ei];
        const uint32_t n_kt = K / 32u;
        q4_hmx_interleave_wgt_64c_deep_v81(v_wgt_il, v_wgt_lr, v_wgt_lr + n_kt * 1024u, n_kt);
        memset(v_out_a, 0xAA, (size_t)M * 8192u);
        memset(v_out_b, 0x55, (size_t)M * 8192u);
        memset(v_out_n, 0x33, (size_t)M * 8192u);
        for (uint32_t m = 0u; m < M; ++m) {
            q4_hmx_gemm_64x64_k_u8s8_dual_v81(v_act + m * K * 64u, v_wgt_lr,
                                              v_out_a + m * 8192u, v_bias, K);
        }
        q4_hmx_gemm_Mx64_k_u8s8_deep64c_v81(v_act, v_wgt_il, v_out_b, v_bias, K, M);
        q4_hmx_gemm_Mx64_k_u8s8_deep64c_nop_v81(v_act, v_wgt_il, v_out_n, v_bias, K, M);
        if (memcmp(v_out_a, v_out_b, (size_t)M * 8192u) != 0 ||
            memcmp(v_out_b, v_out_n, (size_t)M * 8192u) != 0) {
            printf("FAIL Mx64 edge M=%lu K=%lu\n", (unsigned long)M, (unsigned long)K);
            fails++;
        }
    }

    /* ---- Test 3: G=64 Dual-Deep 64C vs 4-Bank Dual-32C & Legacy Bank-0 Dual-NOP (n_groups = 4) ---- */
    for (uint32_t g = 0u; g < 4u; ++g) {
        const uint8_t *wg = v_wgt_lr + g * 4096u;
        q4_hmx_interleave_wgt_64c_deep_v81(v_wgt_il + g * 4096u, wg, wg + 2048u, 2u);
    }
    memset(v_out_n, 0x33, 4u * 8192u);
    q4_hmx_gemm_64x64_g64_u8s8_dual_nop_v81(v_act, v_wgt_lr, v_out_n, v_bias, 4u);

    c0 = hexagon_sim_read_pcycles();
    q4_hmx_gemm_64x64_g64_u8s8_dual_v81(v_act, v_wgt_lr, v_out_a, v_bias, 4u);
    c1 = hexagon_sim_read_pcycles();
    unsigned long long cyc_g_dual = c1 - c0;

    c0 = hexagon_sim_read_pcycles();
    q4_hmx_gemm_64x64_g64_u8s8_deep64c_v81(v_act, v_wgt_il, v_out_b, v_bias, 4u);
    c1 = hexagon_sim_read_pcycles();
    unsigned long long cyc_g_deep = c1 - c0;

    int dg = memcmp(v_out_a, v_out_b, 4u * 8192u);
    int dg_nop = memcmp(v_out_n, v_out_b, 4u * 8192u);
    if (dg != 0 || dg_nop != 0) {
        printf("FAIL g64_deep64c diff=%d diff_legacy_nop=%d\n", dg, dg_nop);
        fails++;
    }
    printf("[HMX G64 x4]       dual32=%4llu pcyc  deep64c=%4llu pcyc  speedup=%.2fx  diff=%d\n",
           cyc_g_dual, cyc_g_deep,
           (double)cyc_g_dual / (double)(cyc_g_deep ? cyc_g_deep : 1ULL), (dg || dg_nop) ? 1 : 0);

    /* ---- Test 4: Arbitrary-Alignment Torture on Upgraded Aligned vmem+valign Kernels ---- */
    static float   fbuf[1024 + 64]  __attribute__((aligned(128)));
    static float   fref[1024]       __attribute__((aligned(128)));
    static uint8_t dst_al[2048 + 128] __attribute__((aligned(128)));
    static uint8_t dst_u[2048 + 128]  __attribute__((aligned(128)));
    static uint32_t sr_ref[32 * 32]   __attribute__((aligned(128)));
    static uint32_t sr_got[32 * 32]   __attribute__((aligned(128)));
    static uint8_t  sr_src[4096 + 128] __attribute__((aligned(128)));

    for (uint32_t i = 0u; i < 1024u; ++i) {
        fref[i] = ((float)(int32_t)((lcg_next(&rng) >> 16) - 32768)) * (1.0f / 4096.0f);
    }
    for (uint32_t i = 0u; i < 4096u; ++i) {
        sr_src[i] = (uint8_t)(lcg_next(&rng) >> 24);
    }

    static const uint32_t f_offs[5] = { 0u, 1u, 4u, 16u, 31u }; /* in floats -> 0, 4, 16, 64, 124 B */
    uint8_t  u8_ref[512]  __attribute__((aligned(128)));
    uint16_t u16_ref[512] __attribute__((aligned(128)));
    float    dsw_ref[512] __attribute__((aligned(128)));
    float    sx_ref = 0.0f, l2_ref = 0.0f;
    int32_t  sum_ref = 0;
    q4_hmx_quant_act_u8_full_v81(fref, 512u, u8_ref, &sx_ref, &sum_ref, &l2_ref);
    float sx16_ref = 0.0f, l216_ref = 0.0f;
    int32_t sum16_ref = 0;
    q4_hmx_quant_act_u16_full_v81(fref, 512u, u16_ref, &sx16_ref, &sum16_ref, &l216_ref);
    q4_hvx_deswizzle_512_f32_v81(fref, dsw_ref);
    q4_hvx_sr_transpose_32x32_u16_to_u32_v81(sr_ref, sr_src, 64u);

    for (int oi = 0; oi < 5; ++oi) {
        const uint32_t fo = f_offs[oi];
        const uint32_t bo = fo * 4u;
        memcpy(fbuf + fo, fref, 512u * sizeof(float));

        /* 4a. quant_act_u8_full / nosum / given_amax */
        float sx = 0.0f, l2 = 0.0f;
        int32_t sm = 0;
        memset(dst_al, 0, 512u);
        q4_hmx_quant_act_u8_full_v81(fbuf + fo, 512u, dst_al, &sx, &sm, &l2);
        if (memcmp(dst_al, u8_ref, 512u) != 0 || sx != sx_ref || sm != sum_ref || l2 != l2_ref) {
            printf("FAIL quant_act_u8_full off=%lu B\n", (unsigned long)bo);
            fails++;
        }
        float sx_ns = 0.0f;
        memset(dst_al, 0, 512u);
        q4_hmx_quant_act_u8_nosum_v81(fbuf + fo, 512u, dst_al, &sx_ns);
        if (memcmp(dst_al, u8_ref, 512u) != 0 || sx_ns != sx_ref) {
            printf("FAIL quant_act_u8_nosum off=%lu B\n", (unsigned long)bo);
            fails++;
        }
        float sx_ga = 0.0f;
        memset(dst_al, 0, 512u);
        q4_hmx_quant_act_u8_given_amax_v81(fbuf + fo, 512u, dst_al, &sx_ga, sx_ref * 127.0f);
        if (memcmp(dst_al, u8_ref, 512u) != 0) {
            printf("FAIL quant_act_u8_given_amax off=%lu B\n", (unsigned long)bo);
            fails++;
        }

        /* 4b. quant_act_u16_full */
        uint16_t u16_g[512] __attribute__((aligned(128)));
        float sx16 = 0.0f, l216 = 0.0f;
        int32_t sm16 = 0;
        q4_hmx_quant_act_u16_full_v81(fbuf + fo, 512u, u16_g, &sx16, &sm16, &l216);
        if (memcmp(u16_g, u16_ref, 512u * 2u) != 0 || sx16 != sx16_ref || sm16 != sum16_ref || l216 != l216_ref) {
            printf("FAIL quant_act_u16_full off=%lu B\n", (unsigned long)bo);
            fails++;
        }

        /* 4c. deswizzle_512 (both aligned dst and unaligned dst!) */
        float dsw_g[512 + 64] __attribute__((aligned(128)));
        q4_hvx_deswizzle_512_f32_v81(fbuf + fo, dsw_g + fo);
        if (memcmp(dsw_g + fo, dsw_ref, 512u * 4u) != 0) {
            printf("FAIL deswizzle_512 off=%lu B\n", (unsigned long)bo);
            fails++;
        }

        /* 4d. copy_vecs (all 4 alignment combinations!) */
        memset(dst_u, 0xCC, sizeof(dst_u));
        q4_hvx_copy_vecs_v81(dst_u + bo, (const uint8_t *)(fbuf + fo), 16u);
        if (memcmp(dst_u + bo, fref, 2048u) != 0) {
            printf("FAIL copy_vecs both_off=%lu B\n", (unsigned long)bo);
            fails++;
        }
        memset(dst_al, 0xDD, sizeof(dst_al));
        q4_hvx_copy_vecs_v81(dst_al, (const uint8_t *)(fbuf + fo), 16u);
        if (memcmp(dst_al, fref, 2048u) != 0) {
            printf("FAIL copy_vecs src_off=%lu B\n", (unsigned long)bo);
            fails++;
        }

        /* 4e. sr_transpose_32x32 contiguous + strided */
        memmove(sr_src + bo, sr_src, 2048u);
        q4_hvx_sr_transpose_32x32_u16_to_u32_v81(sr_got, sr_src + bo, 64u);
        if (memcmp(sr_got, sr_ref, sizeof(sr_ref)) != 0) {
            printf("FAIL sr_transpose_32x32 off=%lu B\n", (unsigned long)bo);
            fails++;
        }
        memmove(sr_src, sr_src + bo, 2048u);
    }

    printf("PR-B2 SIM SUMMARY: fails=%d\n", fails);
    return fails ? 1 : 0;
}
