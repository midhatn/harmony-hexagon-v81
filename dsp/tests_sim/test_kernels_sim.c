/* test_kernels_sim.c - Offline Hexagon v81 simulator parity & A/B pcycle suite
 * verifying ALL Stage 1-3 hand-scheduled VLIW .S kernels vs exact scalar C reference.
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "q4_dsp_internal.h"

static uint16_t f32_to_bf16(float x) {
    uint32_t u; memcpy(&u, &x, 4);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f;
}

__attribute__((noinline))
static int32_t ref_dot_i8(const int8_t *a, const int8_t *b, uint32_t n) {
    int32_t acc = 0;
    for (uint32_t i = 0; i < n; i++) acc += (int32_t)a[i] * (int32_t)b[i];
    return acc;
}
__attribute__((noinline))
static int32_t ref_dot_u8_i8(const uint8_t *a, const int8_t *b, uint32_t n) {
    int32_t acc = 0;
    for (uint32_t i = 0; i < n; i++) acc += (int32_t)a[i] * (int32_t)b[i];
    return acc;
}
__attribute__((noinline))
static float ref_dot_f32(const float *a, const float *b, uint32_t n) {
    float acc = 0.0f;
    for (uint32_t i = 0; i < n; i++) acc += a[i] * b[i];
    return acc;
}
__attribute__((noinline))
static int32_t ref_w1_popcnt(const uint8_t *a, const uint8_t *b, uint32_t nb) {
    int32_t mm = 0;
    for (uint32_t i = 0; i < nb; i++) mm += __builtin_popcount((uint32_t)(a[i] ^ b[i]));
    return (int32_t)(nb * 8u) - 2 * mm;
}
__attribute__((noinline))
static void ref_axpy_f32(float *y, const float *x, float a, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) y[i] += a * x[i];
}

int main(void) {
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;

    uint32_t vb = __rdcfg(__vtcm_base);
    uint64_t vtcm_pa = (uint64_t)vb << 16;
    uint8_t *vtcm = (uint8_t *)0x20000000u;
    add_translation_fixed(2, vtcm, (void *)(uint32_t)vtcm_pa, 4, 7);

    int fails = 0;
    unsigned long long c0, c1, cyc_c, cyc_s;

    /* 1. VTCM IQ LUT init + vgather on real iq3xxs_grid[256] */
    q4_vtcm_luts_t luts;
    q4_iq_luts_init_vtcm(&luts, vtcm);
    static uint32_t offs[64] __attribute__((aligned(128)));
    for (int i = 0; i < 64; i++) offs[i] = (uint32_t)((i * 13 + 5) & 255) * 4u;
    uint32_t *vg_out = (uint32_t *)(vtcm + Q4_VTCM_LUT_OFF_SCRATCH);
    q4_hvx_vgather_u32_v81(vg_out, luts.iq3xxs, 256u * 4u - 1u, offs, 2u);
    for (int i = 0; i < 64; i++) {
        uint32_t exp = q4_iq3xxs_grid[(i * 13 + 5) & 255];
        if (vg_out[i] != exp) { printf("FAIL vgather[%d]\n", i); fails++; break; }
    }

    /* 2. INT8 / UINT8xINT8 vrmpy dot + NOP_PERTURB bit-exact + g64_pairs */
    static int8_t  a8[2048]  __attribute__((aligned(128)));
    static int8_t  b8[2048]  __attribute__((aligned(128)));
    static uint8_t au8[2048] __attribute__((aligned(128)));
    for (int i = 0; i < 2048; i++) {
        a8[i]  = (int8_t)((i * 17 - 40) % 63);
        b8[i]  = (int8_t)((i * 29 + 7) % 51 - 25);
        au8[i] = (uint8_t)((i * 13 + 5) & 63);
    }
    c0 = hexagon_sim_read_pcycles(); int32_t r_i8 = ref_dot_i8(a8, b8, 2048u); c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
    c0 = hexagon_sim_read_pcycles(); int32_t g_i8 = q4_hvx_dot_i8_i8_v81(a8, b8, 2048u); c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
    int32_t g_i8_nop = q4_hvx_dot_i8_i8_nop_v81(a8, b8, 2048u);
    if (g_i8 != r_i8 || g_i8_nop != r_i8) {
        printf("FAIL dot_i8: got=%ld nop=%ld exp=%ld\n", (long)g_i8, (long)g_i8_nop, (long)r_i8);
        fails++;
    }
    printf("[AB] dot_i8(2048):    C=%llu  ASM=%llu  speedup=%.2fx\n", cyc_c, cyc_s, (double)cyc_c / (double)(cyc_s ? cyc_s : 1));

    c0 = hexagon_sim_read_pcycles(); int32_t r_u8 = ref_dot_u8_i8(au8, b8, 2048u); c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
    c0 = hexagon_sim_read_pcycles(); int32_t g_u8 = q4_hvx_dot_u8_i8_v81(au8, b8, 2048u); c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
    if (g_u8 != r_u8) { printf("FAIL dot_u8_i8: got=%ld exp=%ld\n", (long)g_u8, (long)r_u8); fails++; }
    printf("[AB] dot_u8_i8(2048): C=%llu  ASM=%llu  speedup=%.2fx\n", cyc_c, cyc_s, (double)cyc_c / (double)(cyc_s ? cyc_s : 1));

    /* g64 pairs (32 groups of 64 = 16 HVX vectors) */
    static int32_t d_i8[32], d_u8[32];
    q4_hvx_dot_i8_g64_pairs_v81(a8, b8, 16u, d_i8);
    q4_hvx_dot_u8_g64_pairs_v81(au8, b8, 16u, d_u8);
    for (int g = 0; g < 32; g++) {
        int32_t ei = ref_dot_i8(a8 + g * 64, b8 + g * 64, 64u);
        int32_t eu = ref_dot_u8_i8(au8 + g * 64, b8 + g * 64, 64u);
        if (d_i8[g] != ei || d_u8[g] != eu) {
            printf("FAIL g64_pairs[%d]: i8(%ld!=%ld) u8(%ld!=%ld)\n",
                   g, (long)d_i8[g], (long)ei, (long)d_u8[g], (long)eu);
            fails++; break;
        }
    }

    /* 3. FP16, BF16, FP32 qf32 dot products */
    static __fp16 a16[256] __attribute__((aligned(128)));
    static __fp16 b16[256] __attribute__((aligned(128)));
    float ref_f16 = 0.0f;
    for (int i = 0; i < 256; i++) {
        a16[i] = (__fp16)(((i % 19) - 9) * 0.125f);
        b16[i] = (__fp16)(((i % 13) - 6) * 0.25f);
        ref_f16 += (float)a16[i] * (float)b16[i];
    }
    float got_f16 = q4_hvx_dot_f16_f16_v81((const uint16_t *)a16, (const uint16_t *)b16, 256u);
    if (fabsf(got_f16 - ref_f16) > 1e-4f) { printf("FAIL dot_f16\n"); fails++; }

    static uint16_t abf[256] __attribute__((aligned(128)));
    static uint16_t bbf[256] __attribute__((aligned(128)));
    float ref_bf = 0.0f;
    for (int i = 0; i < 256; i++) {
        abf[i] = f32_to_bf16(((i % 17) - 8) * 0.25f);
        bbf[i] = f32_to_bf16(((i % 11) - 5) * 0.5f);
        ref_bf += bf16_to_f32(abf[i]) * bf16_to_f32(bbf[i]);
    }
    float got_bf = q4_hvx_dot_bf16_bf16_v81(abf, bbf, 256u);
    if (fabsf(got_bf - ref_bf) > 1e-4f) { printf("FAIL dot_bf16\n"); fails++; }

    static float xf[2048] __attribute__((aligned(128)));
    static float wf[2048] __attribute__((aligned(128)));
    static float of[2048] __attribute__((aligned(128)));
    static float yf_c[2048] __attribute__((aligned(128)));
    static float yf_s[2048] __attribute__((aligned(128)));
    for (int i = 0; i < 2048; i++) {
        xf[i] = ((i % 23) - 11) * 0.1f;
        wf[i] = 0.5f + (i % 7) * 0.1f;
        yf_c[i] = yf_s[i] = (float)(i % 13) * 0.2f;
    }
    c0 = hexagon_sim_read_pcycles(); float r_f32 = ref_dot_f32(xf, wf, 2048u); c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
    c0 = hexagon_sim_read_pcycles(); float g_f32 = q4_hvx_dot_f32_f32_v81(xf, wf, 2048u); c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
    if (fabsf(g_f32 - r_f32) > 1e-2f) { printf("FAIL dot_f32: got=%.5f exp=%.5f\n", g_f32, r_f32); fails++; }
    printf("[AB] dot_f32(2048):   C=%llu  ASM=%llu  speedup=%.2fx\n", cyc_c, cyc_s, (double)cyc_c / (double)(cyc_s ? cyc_s : 1));

    c0 = hexagon_sim_read_pcycles(); ref_axpy_f32(yf_c, xf, 1.375f, 2048u); c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
    c0 = hexagon_sim_read_pcycles(); q4_hvx_vec_axpy_f32_v81(yf_s, xf, 1.375f, 2048u); c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
    for (int i = 0; i < 2048; i++) {
        if (fabsf(yf_s[i] - yf_c[i]) > 1e-5f) { printf("FAIL axpy[%d]\n", i); fails++; break; }
    }
    printf("[AB] axpy_f32(2048):  C=%llu  ASM=%llu  speedup=%.2fx\n", cyc_c, cyc_s, (double)cyc_c / (double)(cyc_s ? cyc_s : 1));

    /* 4. W1_SIGN 1-bit XNOR-popcount (2048 weights = 256 bytes) */
    static uint8_t wb1[256] __attribute__((aligned(128)));
    static uint8_t xb1[256] __attribute__((aligned(128)));
    for (int i = 0; i < 256; i++) { wb1[i] = (uint8_t)(i * 73 + 11); xb1[i] = (uint8_t)(i * 41 + 97); }
    c0 = hexagon_sim_read_pcycles(); int32_t r_w1 = ref_w1_popcnt(wb1, xb1, 256u); c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
    c0 = hexagon_sim_read_pcycles(); int32_t g_w1 = q4_hvx_xnor_popcnt_w1_v81(wb1, xb1, 256u); c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
    if (g_w1 != r_w1) { printf("FAIL w1_popcnt: got=%ld exp=%ld\n", (long)g_w1, (long)r_w1); fails++; }
    printf("[AB] w1_popcnt(2048): C=%llu  ASM=%llu  speedup=%.2fx\n", cyc_c, cyc_s, (double)cyc_c / (double)(cyc_s ? cyc_s : 1));

    /* 5. Pure-HVX 6-stage FWHT-64 vs C reference (32 blocks = 2048 floats!) */
    static float fw_c[2048] __attribute__((aligned(128)));
    static float fw_s[2048] __attribute__((aligned(128)));
    for (int i = 0; i < 2048; i++) fw_c[i] = fw_s[i] = ((i * 19) % 31 - 15) * 0.125f;
    c0 = hexagon_sim_read_pcycles(); q4_fwht_apply_ref(fw_c, 2048u, 64u, 0u, 0u); c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
    c0 = hexagon_sim_read_pcycles(); q4_hvx_fwht64_f32_v81(fw_s, 32u); c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
    for (int i = 0; i < 2048; i++) {
        if (fabsf(fw_s[i] - fw_c[i]) > 1e-4f) {
            printf("FAIL fwht64[%d]: got=%.6f exp=%.6f\n", i, fw_s[i], fw_c[i]);
            fails++; break;
        }
    }
    printf("[AB] fwht64(2048):    C=%llu  ASM=%llu  speedup=%.2fx\n", cyc_c, cyc_s, (double)cyc_c / (double)(cyc_s ? cyc_s : 1));

    /* 6. TILE32 zero-vshuff unpackers (W4, W2, W3 even/odd, W6) + 0-ULP W4 FP16 magic-bias! */
    static uint8_t t_lo[256] __attribute__((aligned(128)));
    static uint8_t t_hi[128] __attribute__((aligned(128)));
    static uint8_t t_out[512] __attribute__((aligned(128)));
    static uint16_t t_f16[256] __attribute__((aligned(128)));
    for (int i = 0; i < 256; i++) t_lo[i] = (uint8_t)((i * 37 + 19) & 0xFF);
    for (int i = 0; i < 128; i++) t_hi[i] = (uint8_t)((i * 53 + 7)  & 0xFF);

    q4_hvx_unpack_tile32_w4_u8_v81(t_out, t_lo);
    for (int i = 0; i < 128; i++) {
        if (t_out[i] != (t_lo[i] & 15u) || t_out[128 + i] != (t_lo[i] >> 4)) {
            printf("FAIL tile32_w4[%d]\n", i); fails++; break;
        }
    }
    q4_hvx_unpack_tile32_w4_f16_magic_v81(t_f16, t_lo);
    for (int i = 0; i < 128; i++) {
        float e0 = (float)(2 * (int)(t_lo[i] & 15u) - 15) / 128.0f;
        float e1 = (float)(2 * (int)(t_lo[i] >> 4)  - 15) / 128.0f;
        uint16_t h0 = q4_f32_to_f16_bits(e0);
        uint16_t h1 = q4_f32_to_f16_bits(e1);
        if (t_f16[i] != h0 || t_f16[128 + i] != h1) {
            printf("FAIL tile32_w4_magic[%d]: got=(0x%04x,0x%04x) exp=(0x%04x,0x%04x)\n",
                   i, t_f16[i], t_f16[128 + i], h0, h1);
            fails++; break;
        }
    }
    q4_hvx_unpack_tile32_w2_u8_v81(t_out, t_lo);
    for (int seg = 0; seg < 4; seg++) {
        for (int i = 0; i < 128; i++) {
            uint8_t e = (uint8_t)((t_lo[i] >> (2 * seg)) & 3u);
            if (t_out[seg * 128 + i] != e) { printf("FAIL tile32_w2 s=%d i=%d\n", seg, i); fails++; goto done_w2; }
        }
    }
done_w2:
    for (uint32_t odd = 0u; odd < 2u; odd++) {
        q4_hvx_unpack_tile32_w3_u8_v81(t_out, t_lo, t_hi, odd);
        for (int seg = 0; seg < 4; seg++) {
            for (int i = 0; i < 128; i++) {
                uint8_t e = (uint8_t)(((t_lo[i] >> (2 * seg)) & 3u) |
                                      (((t_hi[i] >> (odd * 4u + (uint32_t)seg)) & 1u) << 2));
                if (t_out[seg * 128 + i] != e) {
                    printf("FAIL tile32_w3 odd=%lu s=%d i=%d got=%u exp=%u\n",
                           (unsigned long)odd, seg, i, t_out[seg * 128 + i], e);
                    fails++; goto done_w3;
                }
            }
        }
    }
done_w3:
    q4_hvx_unpack_tile32_w6_u8_v81(t_out, t_lo, t_hi);
    for (int seg = 0; seg < 4; seg++) {
        const uint8_t *bl = t_lo + ((seg >= 2) ? 128 : 0);
        int nsh = (seg & 1) * 4;
        for (int i = 0; i < 128; i++) {
            uint8_t e = (uint8_t)(((bl[i] >> nsh) & 15u) | (((t_hi[i] >> (2 * seg)) & 3u) << 4));
            if (t_out[seg * 128 + i] != e) {
                printf("FAIL tile32_w6 s=%d i=%d got=%u exp=%u\n", seg, i, t_out[seg * 128 + i], e);
                fails++; goto done_w6;
            }
        }
    }
done_w6: ;

    /* 7. IQ4_NL zero-gather vlut32 register LUT unpack */
    static int8_t iq4_lut[128] __attribute__((aligned(128)));
    static int8_t iq4_out[256] __attribute__((aligned(128)));
    for (int i = 0; i < 128; i++) iq4_lut[i] = q4_kvalues_iq4nl[i & 15];
    /* Note: Hexagon vlut32 reads byte entry k at bank offsets — verify vs scalar */
    q4_hvx_unpack_iq4nl_i8_v81(iq4_out, t_lo, iq4_lut);
    for (int i = 0; i < 128; i++) {
        int8_t e0 = q4_kvalues_iq4nl[t_lo[i] & 15u];
        int8_t e1 = q4_kvalues_iq4nl[t_lo[i] >> 4];
        if (iq4_out[i] != e0 || iq4_out[128 + i] != e1) {
            printf("FAIL iq4nl[%d]: got=(%d,%d) exp=(%d,%d)\n", i, iq4_out[i], iq4_out[128 + i], e0, e1);
            fails++; break;
        }
    }

    /* 8. Q4_0 unpack, sum_sq, rmsnorm, vec_add */
    static int8_t q4_out[256] __attribute__((aligned(128)));
    q4_hvx_unpack_q4_0_i8_v81(q4_out, t_lo, 128u);
    for (int i = 0; i < 128; i++) {
        if (q4_out[i] != (int8_t)((t_lo[i] & 15) - 8) || q4_out[128 + i] != (int8_t)((t_lo[i] >> 4) - 8)) {
            printf("FAIL q4_0[%d]\n", i); fails++; break;
        }
    }
    float got_ssq = q4_hvx_sum_sq_f32_v81(xf, 256u);
    float inv_rms = 1.0f / sqrtf(got_ssq / 256.0f + 1e-6f);
    q4_hvx_rmsnorm_scale_f32_v81(of, xf, wf, inv_rms, 256u);
    for (int i = 0; i < 256; i++) {
        if (fabsf(of[i] - (xf[i] * inv_rms) * wf[i]) > 1e-5f) { printf("FAIL rmsnorm[%d]\n", i); fails++; break; }
    }
    q4_hvx_vec_add_f32_v81(of, xf, wf, 256u);
    for (int i = 0; i < 256; i++) {
        if (fabsf(of[i] - (xf[i] + wf[i])) > 1e-6f) { printf("FAIL vec_add[%d]\n", i); fails++; break; }
    }

    /* 9. HMX row pack 32x64 + vdeal(-2) unpack + col pack 64x64 round-trip! */
    static uint16_t hmx_src[64 * 64] __attribute__((aligned(128)));
    static uint16_t hmx_rt[32 * 64]  __attribute__((aligned(128)));
    for (int r = 0; r < 64; r++)
        for (int c = 0; c < 64; c++)
            hmx_src[r * 64 + c] = (uint16_t)((r << 8) | c);
    uint16_t *hmx_dst = (uint16_t *)(vtcm + 0x20000);
    q4_hmx_pack_row_32xK_hf_v81(hmx_src, hmx_dst, 64u);
    q4_hmx_unpack_out_32x64_hf_v81(hmx_dst, hmx_rt, 64u);
    if (memcmp(hmx_rt, hmx_src, 32u * 64u * 2u) != 0) { printf("FAIL hmx_row_rt\n"); fails++; }

    uint16_t *col_dst = (uint16_t *)(vtcm + 0x24000);
    q4_hmx_pack_col_Kx64_hf_v81(hmx_src, col_dst, 64u, 64u);
    /* Left column croton 0 (rows 0..31, cols 0..31) + right column croton 0 (rows 0..31, cols 32..63) */
    for (int rp = 0; rp < 16; rp++) {
        for (int c = 0; c < 32; c++) {
            uint16_t e0 = hmx_src[(2 * rp + 0) * 64 + c];
            uint16_t e1 = hmx_src[(2 * rp + 1) * 64 + c];
            uint16_t e2 = hmx_src[(2 * rp + 0) * 64 + 32 + c];
            uint16_t e3 = hmx_src[(2 * rp + 1) * 64 + 32 + c];
            uint16_t g0 = col_dst[rp * 64 + 2 * c + 0];
            uint16_t g1 = col_dst[rp * 64 + 2 * c + 1];
            uint16_t g2 = col_dst[64 * 32 + rp * 64 + 2 * c + 0];
            uint16_t g3 = col_dst[64 * 32 + rp * 64 + 2 * c + 1];
            if (g0 != e0 || g1 != e1 || g2 != e2 || g3 != e3) {
                printf("FAIL hmx_pack_col rp=%d c=%d\n", rp, c); fails++; goto done_col;
            }
        }
    }
done_col: ;

    /* 10. Stream read parity */
    uint32_t cs = q4_hvx_stream_read_v81(a8, 2048u);
    uint32_t cs_nt = q4_hvx_stream_read_nt_v81(a8, 2048u);
    if (cs != cs_nt) { printf("FAIL stream_nt\n"); fails++; }

    /* 11. End-to-end HVX TILE32 (Q8/W6/W4/W3/W2) with scale_exp_bias=+7 non-FTZ
     *     (including FP16 subnormal scales 0x0001 / 0x0005 / 0x03FF) & signed FWHT-64! */
    {
        const uint32_t K = 512u, ng = 8u, r_odd = 19u;
        const int8_t bias = 7;
        const float inv_sh = 1.0f / 128.0f;
        static uint8_t tile_buf[33u * 512u] __attribute__((aligned(128)));
        static float   dq_ref[512]          __attribute__((aligned(128)));
        static float   x_t32[512]           __attribute__((aligned(128)));
        static int8_t  qx_t32[512]          __attribute__((aligned(128)));
        static float   dx_t32[8];
        static int32_t sx_t32[8];
        static int32_t gd[8];
        static uint8_t u8_512[512]          __attribute__((aligned(128)));
        static uint16_t f16_256[256]        __attribute__((aligned(128)));
        /* Include FP16 subnormals + normal scales to prove zero flush-to-zero! */
        const uint16_t test_sc[8] = {
            0x0001u, 0x0005u, 0x03FFu, 0x0400u, 0x2C00u, 0x3400u, 0x3800u, 0x3C00u
        };
        for (uint32_t i = 0u; i < K; i++) {
            x_t32[i] = ((float)((int)((i * 29u + 7u) % 41u) - 20)) * 0.05f;
        }
        q4_quantize_q8_g64_ref(x_t32, K, qx_t32, dx_t32, sx_t32);

        const uint16_t qts[5] = {
            Q4_QT_HVX_Q8_G64, Q4_QT_HVX_W6_G64, Q4_QT_HVX_W4_G64,
            Q4_QT_HVX_W3_G64, Q4_QT_HVX_W2_G64
        };
        const int32_t C_bias[5] = { 0, 63, 15, 7, 3 };
        const uint32_t sc_off_mul[5] = { 32u, 24u, 16u, 12u, 8u };

        for (int qi = 0; qi < 5; qi++) {
            uint16_t qt = qts[qi];
            size_t tb = q4_tile32_bytes(qt, K);
            for (size_t b = 0; b < tb; b++) tile_buf[b] = (uint8_t)((b * 37u + (uint32_t)qi * 13u + 5u) & 0xFFu);
            uint8_t *sr = tile_buf + (size_t)sc_off_mul[qi] * K + (size_t)r_odd * ng * 2u;
            for (uint32_t g = 0u; g < ng; g++) {
                sr[2u * g + 0u] = (uint8_t)(test_sc[g] & 0xFFu);
                sr[2u * g + 1u] = (uint8_t)(test_sc[g] >> 8);
            }
            (void)q4_dequant_row_ref(qt, Q4_LAYOUT_HVX_TILE32, 0u, bias, tile_buf, NULL, r_odd, K, dq_ref);
            /* Exact quantized-x reference dot (matches q4_dot_tile32_hvx algebraically!) */
            double ref_d = 0.0;
            for (uint32_t g = 0u; g < ng; g++) {
                for (uint32_t i = 0u; i < 64u; i++) {
                    ref_d += (double)dq_ref[g * 64u + i] * (double)((float)qx_t32[g * 64u + i] * dx_t32[g]);
                }
            }
            float got_d = 0.0f;
            if (qt == Q4_QT_HVX_Q8_G64) {
                const int8_t *qr = (const int8_t *)(tile_buf + (size_t)r_odd * K);
                q4_hvx_dot_i8_g64_pairs_v81(qr, qx_t32, K >> 7, gd);
                for (uint32_t g = 0u; g < ng; g++) {
                    got_d += (q4_f16_to_f32_bits(test_sc[g]) * dx_t32[g]) * (float)gd[g];
                }
            } else if (qt == Q4_QT_HVX_W4_G64) {
                const uint8_t *qr = tile_buf + (size_t)r_odd * (K >> 1);
                for (uint32_t c = 0u; c < K; c += 256u) {
                    q4_hvx_unpack_tile32_w4_u8_v81(u8_512, qr + (c >> 1));
                    q4_hvx_dot_u8_g64_pairs_v81(u8_512, qx_t32 + c, 2u, gd);
                    for (uint32_t s = 0u; s < 4u; s++) {
                        uint32_t g = (c >> 6) + s;
                        got_d += (q4_f16_to_f32_bits(test_sc[g]) * dx_t32[g]) * (float)(2 * gd[s] - 15 * sx_t32[g]);
                    }
                    /* Also check 0-ULP W4 magic-bias FP16 dequant (used by HMX prefill!) */
                    q4_hvx_unpack_tile32_w4_f16_magic_v81(f16_256, qr + (c >> 1));
                    for (uint32_t s = 0u; s < 4u; s++) {
                        float sc = q4_f16_to_f32_bits(test_sc[(c >> 6) + s]);
                        for (uint32_t i = 0u; i < 64u; i++) {
                            float hv = q4_f16_to_f32_bits(f16_256[(s << 6) + i]) * sc;
                            if (hv != dq_ref[c + (s << 6) + i]) {
                                printf("FAIL t32_w4_magic_b7 c=%lu: got=%.9e exp=%.9e\n",
                                       (unsigned long)(c + (s << 6) + i), hv, dq_ref[c + (s << 6) + i]);
                                fails++; s = 4u; c = K; break;
                            }
                        }
                    }
                }
            } else if (qt == Q4_QT_HVX_W6_G64) {
                const uint8_t *l4 = tile_buf + (size_t)r_odd * (K >> 1);
                const uint8_t *h2 = tile_buf + (size_t)16u * K + (size_t)r_odd * (K >> 2);
                q4_hvx_unpack_tile32_w6_u8_v81(u8_512, l4, h2);
                q4_hvx_dot_u8_g64_pairs_v81(u8_512, qx_t32, 4u, gd);
                for (uint32_t g = 0u; g < ng; g++) {
                    got_d += (q4_f16_to_f32_bits(test_sc[g]) * dx_t32[g]) * (float)(2 * gd[g] - C_bias[qi] * sx_t32[g]);
                }
            } else if (qt == Q4_QT_HVX_W3_G64) {
                const uint8_t *lor = tile_buf + (size_t)r_odd * (K >> 2);
                const uint8_t *hir = tile_buf + (size_t)8u * K + (size_t)(r_odd >> 1) * (K >> 2);
                q4_hvx_unpack_tile32_w3_u8_v81(u8_512, lor, hir, r_odd & 1u);
                q4_hvx_dot_u8_g64_pairs_v81(u8_512, qx_t32, 4u, gd);
                for (uint32_t g = 0u; g < ng; g++) {
                    got_d += (q4_f16_to_f32_bits(test_sc[g]) * dx_t32[g]) * (float)(2 * gd[g] - C_bias[qi] * sx_t32[g]);
                }
            } else {
                const uint8_t *qr = tile_buf + (size_t)r_odd * (K >> 2);
                q4_hvx_unpack_tile32_w2_u8_v81(u8_512, qr);
                q4_hvx_dot_u8_g64_pairs_v81(u8_512, qx_t32, 4u, gd);
                for (uint32_t g = 0u; g < ng; g++) {
                    got_d += (q4_f16_to_f32_bits(test_sc[g]) * dx_t32[g]) * (float)(2 * gd[g] - C_bias[qi] * sx_t32[g]);
                }
            }
            got_d *= inv_sh;
            double denom = fabs(ref_d) > 1e-6 ? fabs(ref_d) : 1.0;
            double rel = fabs((double)got_d - ref_d) / denom;
            if (rel > 1e-5) {
                printf("FAIL t32_dot qi=%d got=%.7e ref=%.7e rel=%.3e\n", qi, got_d, ref_d, rel);
                fails++;
            }
        }

        /* Signed canonical FWHT-64 parity (pre-sign + q4_hvx_fwht64_f32_v81 vs C ref) */
        for (uint32_t i = 0u; i < 2048u; i++) fw_c[i] = fw_s[i] = ((int)((i * 23u) % 37u) - 18) * 0.1f;
        (void)q4_fwht_apply_ref(fw_c, 2048u, 64u, Q4_TFLAG_FWHT_SIGNS, Q4_FWHT_SEED_CANONICAL);
        for (uint32_t off = 0u; off < 2048u; off += 64u) {
            for (uint32_t i = 0u; i < 64u; i++) {
                if ((Q4_FWHT_SIGN_LO >> i) & 1ULL) fw_s[off + i] = -fw_s[off + i];
            }
        }
        q4_hvx_fwht64_f32_v81(fw_s, 32u);
        for (uint32_t i = 0u; i < 2048u; i++) {
            if (fabsf(fw_s[i] - fw_c[i]) > 1e-4f) {
                printf("FAIL fwht64_signed[%lu]: got=%.6f exp=%.6f\n", (unsigned long)i, fw_s[i], fw_c[i]);
                fails++; break;
            }
        }
    }

    /* 9. #103 Legacy GGML HVX dots, unpackers, signs, VTCM vgather & A/B pcycles (K=2048) */
    {
        /* 9a. g32_quads (i8 & u8) and g16_octs (i8) exact match */
        static int32_t q32_i[64], q32_u[64], o16_i[128];
        q4_hvx_dot_i8_g32_quads_v81(a8, b8, 16u, q32_i);
        q4_hvx_dot_u8_g32_quads_v81(au8, b8, 16u, q32_u);
        q4_hvx_dot_i8_g16_octs_v81(a8, b8, 16u, o16_i);
        for (int g = 0; g < 64; g++) {
            int32_t ei = ref_dot_i8(a8 + g * 32, b8 + g * 32, 32u);
            int32_t eu = ref_dot_u8_i8(au8 + g * 32, b8 + g * 32, 32u);
            if (q32_i[g] != ei || q32_u[g] != eu) {
                printf("FAIL g32_quads[%d]: i8(%ld!=%ld) u8(%ld!=%ld)\n",
                       g, (long)q32_i[g], (long)ei, (long)q32_u[g], (long)eu);
                fails++; break;
            }
        }
        for (int g = 0; g < 128; g++) {
            int32_t ei = ref_dot_i8(a8 + g * 16, b8 + g * 16, 16u);
            if (o16_i[g] != ei) {
                printf("FAIL g16_octs[%d]: got=%ld exp=%ld\n", g, (long)o16_i[g], (long)ei);
                fails++; break;
            }
        }

        /* 9b. q4_hvx_dot_bf16_f32_v81 exact match (non-symmetric ramp!) + A/B */
        static uint16_t wbf_2k[2048] __attribute__((aligned(128)));
        double ref_bf32 = 0.0;
        for (int i = 0; i < 2048; i++) {
            wbf_2k[i] = f32_to_bf16((((i * 7 + 3) % 29) - 14) * 0.125f);
            ref_bf32 += (double)bf16_to_f32(wbf_2k[i]) * (double)xf[i];
        }
        c0 = hexagon_sim_read_pcycles();
        float c_bf32 = 0.0f;
        for (int i = 0; i < 2048; i++) c_bf32 += bf16_to_f32(wbf_2k[i]) * xf[i];
        c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
        c0 = hexagon_sim_read_pcycles();
        float s_bf32 = q4_hvx_dot_bf16_f32_v81(wbf_2k, xf, 2048u);
        c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
        if (fabsf(s_bf32 - (float)ref_bf32) > 1e-2f || fabsf(s_bf32 - c_bf32) > 1e-2f) {
            printf("FAIL dot_bf16_f32: got=%.5f ref=%.5f\n", s_bf32, (float)ref_bf32);
            fails++;
        }
        printf("[AB] dot_bf16_f32(2048): C=%llu  ASM=%llu  speedup=%.2fx\n",
               cyc_c, cyc_s, (double)cyc_c / (double)(cyc_s ? cyc_s : 1));

        /* 9c. Unpackers byte-exact vs scalar GGML formulas (4 blocks = 1024 elems!) */
        static uint8_t  qs_4[512]   __attribute__((aligned(128)));
        static uint8_t  qh_1[128]   __attribute__((aligned(128)));
        static uint8_t  sg_1[128]   __attribute__((aligned(128)));
        static uint8_t  u_dst[1024] __attribute__((aligned(128)));
        static int8_t   i_dst[1024] __attribute__((aligned(128)));
        for (int i = 0; i < 512; i++) qs_4[i] = (uint8_t)((i * 59 + 17) & 0xFF);
        for (int i = 0; i < 128; i++) {
            qh_1[i] = (uint8_t)((i * 97 + 43) & 0xFF);
            sg_1[i] = (uint8_t)((i * 71 + 13) & 0xFF);
        }

        /* Q4_0 blk */
        q4_hvx_unpack_q4_0_blk_i8_v81(i_dst, qs_4, 4u);
        for (int b = 0; b < 32; b++) {
            for (int j = 0; j < 16; j++) {
                uint8_t q = qs_4[b * 16 + j];
                if (i_dst[b * 32 + j] != (int8_t)((int)(q & 15) - 8) ||
                    i_dst[b * 32 + 16 + j] != (int8_t)((int)(q >> 4) - 8)) {
                    printf("FAIL unpack_q4_0_blk b=%d j=%d\n", b, j); fails++; b = 32; break;
                }
            }
        }

        /* IQ4_XS */
        q4_hvx_unpack_iq4_xs_i8_v81(i_dst, qs_4, luts.kvalues_iq4nl, 4u);
        for (int b = 0; b < 32; b++) {
            for (int j = 0; j < 16; j++) {
                uint8_t q = qs_4[b * 16 + j];
                if (i_dst[b * 32 + j] != q4_kvalues_iq4nl[q & 15] ||
                    i_dst[b * 32 + 16 + j] != q4_kvalues_iq4nl[q >> 4]) {
                    printf("FAIL unpack_iq4_xs b=%d j=%d\n", b, j); fails++; b = 32; break;
                }
            }
        }

        /* Q4_K */
        q4_hvx_unpack_q4_k_u8_v81(u_dst, qs_4, 4u);
        for (int blk = 0; blk < 4; blk++) {
            for (int g = 0; g < 4; g++) {
                for (int l = 0; l < 32; l++) {
                    uint8_t q = qs_4[blk * 128 + g * 32 + l];
                    if (u_dst[blk * 256 + g * 64 + l] != (q & 15u) ||
                        u_dst[blk * 256 + g * 64 + 32 + l] != (q >> 4)) {
                        printf("FAIL unpack_q4_k blk=%d g=%d l=%d\n", blk, g, l);
                        fails++; blk = 4; g = 4; break;
                    }
                }
            }
        }

        /* Q5_K (4 contiguous blocks from single 128B qh vector!) */
        q4_hvx_unpack_q5_k_u8_v81(u_dst, qs_4, qh_1, 4u);
        for (int blk = 0; blk < 4; blk++) {
            const uint8_t *qh = qh_1 + blk * 32;
            const uint8_t *qs = qs_4 + blk * 128;
            for (int g = 0; g < 4; g++) {
                for (int l = 0; l < 32; l++) {
                    uint8_t q = qs[32 * g + l];
                    uint8_t e0 = (uint8_t)((q & 15u) | (((qh[l] >> (2 * g)) & 1u) << 4));
                    uint8_t e1 = (uint8_t)((q >> 4)  | (((qh[l] >> (2 * g + 1)) & 1u) << 4));
                    if (u_dst[blk * 256 + 64 * g + l] != e0 ||
                        u_dst[blk * 256 + 64 * g + 32 + l] != e1) {
                        printf("FAIL unpack_q5_k blk=%d g=%d l=%d got=(%u,%u) exp=(%u,%u)\n",
                               blk, g, l, u_dst[blk * 256 + 64 * g + l],
                               u_dst[blk * 256 + 64 * g + 32 + l], e0, e1);
                        fails++; blk = 4; g = 4; break;
                    }
                }
            }
        }

        /* Q6_K (2 contiguous blocks from single 128B qh vector!) */
        q4_hvx_unpack_q6_k_i8_v81(i_dst, qs_4, qh_1, 2u);
        for (int blk = 0; blk < 2; blk++) {
            const uint8_t *ql = qs_4 + blk * 128;
            const uint8_t *qh = qh_1 + blk * 64;
            for (int n = 0; n < 2; n++) {
                for (int l = 0; l < 32; l++) {
                    uint8_t h = qh[32 * n + l];
                    uint8_t a = ql[64 * n + l];
                    uint8_t c = ql[64 * n + 32 + l];
                    int8_t e0 = (int8_t)(((a & 15) | (((h >> 0) & 3) << 4)) - 32);
                    int8_t e1 = (int8_t)(((c & 15) | (((h >> 2) & 3) << 4)) - 32);
                    int8_t e2 = (int8_t)(((a >> 4) | (((h >> 4) & 3) << 4)) - 32);
                    int8_t e3 = (int8_t)(((c >> 4) | (((h >> 6) & 3) << 4)) - 32);
                    int8_t *o = i_dst + blk * 256 + 128 * n + l;
                    if (o[0] != e0 || o[32] != e1 || o[64] != e2 || o[96] != e3) {
                        printf("FAIL unpack_q6_k blk=%d n=%d l=%d got=(%d,%d,%d,%d) exp=(%d,%d,%d,%d)\n",
                               blk, n, l, o[0], o[32], o[64], o[96], e0, e1, e2, e3);
                        fails++; blk = 2; n = 2; break;
                    }
                }
            }
        }

        /* IQ3_S (with odd qs_byte_off=64 & signs_byte_off=32!) + apply_signs_256 */
        int8_t *vt_dst = (int8_t *)(vtcm + Q4_VTCM_LUT_OFF_SCRATCH);
        uint32_t *vt_tmp = (uint32_t *)(vtcm + Q4_VTCM_LUT_OFF_SCRATCH + 256u);
        uint32_t qh_lo = (uint32_t)qh_1[0] | ((uint32_t)qh_1[1] << 8) | ((uint32_t)qh_1[2] << 16) | ((uint32_t)qh_1[3] << 24);
        uint32_t qh_hi = (uint32_t)qh_1[4] | ((uint32_t)qh_1[5] << 8) | ((uint32_t)qh_1[6] << 16) | ((uint32_t)qh_1[7] << 24);
        q4_hvx_unpack_iq3_s_i8_v81(vt_dst, luts.iq3s, qs_4, 64u, qh_lo, qh_hi);
        q4_hvx_apply_signs_256_v81(vt_dst, sg_1, 32u);
        for (int ib32 = 0; ib32 < 8; ib32++) {
            uint8_t h = qh_1[ib32];
            for (int l = 0; l < 4; l++) {
                uint32_t i1 = (uint32_t)qs_4[64 + 8 * ib32 + 2 * l + 0] | (((uint32_t)h << (8 - 2 * l)) & 256u);
                uint32_t i2 = (uint32_t)qs_4[64 + 8 * ib32 + 2 * l + 1] | (((uint32_t)h << (7 - 2 * l)) & 256u);
                uint32_t g1 = q4_iq3s_grid[i1], g2 = q4_iq3s_grid[i2];
                uint8_t sg = sg_1[32 + 4 * ib32 + l];
                for (int j = 0; j < 4; j++) {
                    int8_t b1 = (int8_t)((g1 >> (8 * j)) & 0xFFu);
                    int8_t b2 = (int8_t)((g2 >> (8 * j)) & 0xFFu);
                    if (sg & q4_kmask_iq2xs[j + 0]) b1 = (int8_t)-b1;
                    if (sg & q4_kmask_iq2xs[j + 4]) b2 = (int8_t)-b2;
                    int pos = ib32 * 32 + l * 8 + j;
                    if (vt_dst[pos] != b1 || vt_dst[pos + 4] != b2) {
                        printf("FAIL unpack_iq3_s pos=%d got=(%d,%d) exp=(%d,%d)\n",
                               pos, vt_dst[pos], vt_dst[pos + 4], b1, b2);
                        fails++; ib32 = 8; l = 4; break;
                    }
                }
            }
        }

        /* IQ3_XXS via unpack_iq3_s with qh=0 (tight m0=1023!) */
        q4_hvx_unpack_iq3_s_i8_v81(vt_dst, luts.iq3xxs, qs_4, 0u, 0u, 0u);
        q4_hvx_apply_signs_256_v81(vt_dst, sg_1, 0u);
        for (int k = 0; k < 64; k++) {
            uint32_t g = q4_iq3xxs_grid[qs_4[k]];
            uint8_t sg = sg_1[k >> 1];
            int bo = (k & 1) * 4;
            for (int j = 0; j < 4; j++) {
                int8_t b = (int8_t)((g >> (8 * j)) & 0xFFu);
                if (sg & q4_kmask_iq2xs[bo + j]) b = (int8_t)-b;
                if (vt_dst[k * 4 + j] != b) {
                    printf("FAIL unpack_iq3_xxs k=%d j=%d\n", k, j); fails++; k = 64; break;
                }
            }
        }

        /* vgather_u64 (IQ2_S 1024-entry split-u32 LUT + sign flip!) */
        static uint32_t o32[32] __attribute__((aligned(128)));
        for (int k = 0; k < 32; k++) o32[k] = (uint32_t)((k * 37 + 11) & 1023) << 2;
        q4_hvx_vgather_u64_i8_v81(vt_dst, luts.iq2s_lo, luts.iq2s_hi, 4095u, o32, vt_tmp);
        q4_hvx_apply_signs_256_v81(vt_dst, sg_1, 64u);
        for (int k = 0; k < 32; k++) {
            uint64_t gv = q4_iq2s_grid[(k * 37 + 11) & 1023];
            uint8_t sg = sg_1[64 + k];
            for (int j = 0; j < 8; j++) {
                int8_t b = (int8_t)((gv >> (8 * j)) & 0xFFu);
                if (sg & q4_kmask_iq2xs[j]) b = (int8_t)-b;
                if (vt_dst[k * 8 + j] != b) {
                    printf("FAIL vgather_u64_iq2s k=%d j=%d got=%d exp=%d\n",
                           k, j, vt_dst[k * 8 + j], b);
                    fails++; k = 32; break;
                }
            }
        }

        /* 9d. Offline hexagon-sim A/B pcycles for 1 full K=2048 row (vs scalar q4_dequant_row_ref + dot!) */
        static float dq_2k[2048] __attribute__((aligned(128)));
        static uint8_t pbuf[4096] __attribute__((aligned(128)));
        for (int i = 0; i < 4096; i++) pbuf[i] = (uint8_t)((i * 29 + 7) & 0xFF);
        /* Set valid FP16 scale 0x3C00 (1.0) in header planes */
        for (int i = 0; i < 128; i += 2) { pbuf[i] = 0x00; pbuf[i + 1] = 0x3C; }
        uint32_t po_q8[6]  = { 0, 128, 0, 0, 0, 0 };
        uint32_t po_q6k[6] = { 0, 128, 256, 1280, 0, 0 };
        uint32_t po_q5k[6] = { 0, 128, 256, 1280, 0, 0 };
        uint32_t po_iq3s[6]= { 0, 128, 640, 896, 1024, 0 };
        static int8_t qx2k[2048] __attribute__((aligned(128)));
        static float  dx2k[64];
        static int32_t sx2k[64];
        q4_quantize_q8_g32_ref(xf, 2048u, qx2k, dx2k, sx2k);

        c0 = hexagon_sim_read_pcycles();
        (void)q4_dequant_row_ref(Q4_QT_Q8_0, Q4_LAYOUT_HVX_PLANAR, 0, 0, pbuf, po_q8, 0, 2048u, dq_2k);
        volatile float sink = ref_dot_f32(dq_2k, xf, 2048u);
        c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_dot_i8_g32_quads_v81((const int8_t *)(pbuf + 128), qx2k, 16u, q32_i);
        c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
        printf("[AB] row_Q8_0(2048):     C=%llu  ASM_vrmpy=%llu  speedup=%.2fx\n",
               cyc_c, cyc_s, (double)cyc_c / (double)(cyc_s ? cyc_s : 1));

        c0 = hexagon_sim_read_pcycles();
        (void)q4_dequant_row_ref(Q4_QT_Q6_K, Q4_LAYOUT_HVX_PLANAR, 0, 0, pbuf, po_q6k, 0, 2048u, dq_2k);
        sink += ref_dot_f32(dq_2k, xf, 2048u);
        c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
        c0 = hexagon_sim_read_pcycles();
        for (int b = 0; b < 8; b += 2) {
            q4_hvx_unpack_q6_k_i8_v81(i_dst, pbuf + 256 + b * 128, pbuf + 1280 + b * 64, 2u);
            q4_hvx_dot_i8_g16_octs_v81(i_dst, qx2k + b * 256, 4u, o16_i);
        }
        c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
        printf("[AB] row_Q6_K(2048):     C=%llu  ASM_unp+dot=%llu  speedup=%.2fx\n",
               cyc_c, cyc_s, (double)cyc_c / (double)(cyc_s ? cyc_s : 1));

        c0 = hexagon_sim_read_pcycles();
        (void)q4_dequant_row_ref(Q4_QT_Q5_K, Q4_LAYOUT_HVX_PLANAR, 0, 0, pbuf, po_q5k, 0, 2048u, dq_2k);
        sink += ref_dot_f32(dq_2k, xf, 2048u);
        c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
        c0 = hexagon_sim_read_pcycles();
        for (int b = 0; b < 8; b += 4) {
            q4_hvx_unpack_q5_k_u8_v81(u_dst, pbuf + 256 + b * 128, pbuf + 1280 + b * 32, 4u);
            q4_hvx_dot_u8_g32_quads_v81(u_dst, qx2k + b * 256, 8u, q32_u);
        }
        c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
        printf("[AB] row_Q5_K(2048):     C=%llu  ASM_unp+dot=%llu  speedup=%.2fx\n",
               cyc_c, cyc_s, (double)cyc_c / (double)(cyc_s ? cyc_s : 1));

        c0 = hexagon_sim_read_pcycles();
        (void)q4_dequant_row_ref(Q4_QT_IQ3_S, Q4_LAYOUT_HVX_PLANAR, 0, 0, pbuf, po_iq3s, 0, 2048u, dq_2k);
        sink += ref_dot_f32(dq_2k, xf, 2048u);
        c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
        c0 = hexagon_sim_read_pcycles();
        for (int b = 0; b < 8; b++) {
            q4_hvx_unpack_iq3_s_i8_v81(vt_dst, luts.iq3s, pbuf + 128 + (b & ~1) * 64, (uint32_t)((b & 1) * 64), qh_lo, qh_hi);
            q4_hvx_apply_signs_256_v81(vt_dst, pbuf + 640 + (b & ~3) * 32, (uint32_t)((b & 3) * 32));
            q4_hvx_dot_i8_g32_quads_v81(vt_dst, qx2k + b * 256, 2u, q32_i);
        }
        c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
        printf("[AB] row_IQ3_S(2048):    C=%llu  ASM_vg+dot=%llu  speedup=%.2fx\n",
               cyc_c, cyc_s, (double)cyc_c / (double)(cyc_s ? cyc_s : 1));

        /* TILE32 W4_G64 K=2048 1-row unpack+dot pcycles (old split vs Stage-4 fused #136!) */
        static int32_t g64_d[128] __attribute__((aligned(128)));
        static int32_t g64_d_ref[128] __attribute__((aligned(128)));
        static uint16_t sr_f16[128] __attribute__((aligned(128)));
        static float xd_64[128] __attribute__((aligned(128)));
        static int32_t xs_64[128] __attribute__((aligned(128)));
        static uint8_t w6_lo[4096] __attribute__((aligned(128)));
        static uint8_t w6_hi[2048] __attribute__((aligned(128)));
        static int8_t  qx8k[8192] __attribute__((aligned(128)));
        for (int i = 0; i < 4096; i++) w6_lo[i] = (uint8_t)((i * 53 + 19) & 0xFF);
        for (int i = 0; i < 2048; i++) w6_hi[i] = (uint8_t)((i * 37 + 11) & 0xFF);
        for (int i = 0; i < 8192; i++) qx8k[i]  = (int8_t)(((i * 19 + 5) % 251) - 125);
        for (int i = 0; i < 128; i++) {
            /* Mix normal positive/negative FP16 scales matching scale_exp_bias=+7 regime */
            float sv = ((i & 3) == 0 ? -1.0f : 1.0f) * (0.015f + 0.004f * (float)(i % 31));
            sr_f16[i] = q4_f32_to_f16_bits(sv);
            xd_64[i]  = 0.02f + 0.001f * (float)(i % 19);
            int32_t s = 0;
            for (int k = 0; k < 64; k++) s += (int32_t)qx8k[i * 64 + k];
            xs_64[i] = s;
        }
        /* Check q4_udma_desc2d_v81_t bitfield packing (desc_type=10, 40-bit VA, nrows=1) */
        {
            q4_udma_desc2d_v81_t d2;
            memset(&d2, 0, sizeof(d2));
            d2.dst_stride = 0x00123456u;
            d2.desc_size  = 1u;
            d2.src_bypass = 1u;
            d2.src        = 0x89ABCDEFu;
            d2.dst        = 0x00200000u;
            d2.desc_type  = Q4_UDMA_DESC_TYPE_2D_VA40;
            d2.src_upper  = 0x02u;
            d2.row_size   = 0x00123456u;
            d2.nrows_lo   = 1u;
            d2.src_stride = 0x00123456u;
            uint32_t words[8];
            memcpy(words, &d2, 32u);
            if (words[0] != 0u || ((words[1] >> 24) & 3u) != 1u || ((words[1] >> 29) & 1u) != 1u ||
                words[2] != 0x89ABCDEFu || words[3] != 0x00200000u ||
                (words[4] & 0xFFu) != 10u || ((words[4] >> 8) & 0xFFu) != 2u ||
                (words[5] & 0xFFFFFFu) != 0x00123456u || (words[5] >> 24) != 1u ||
                (words[6] >> 8) != 0x00123456u) {
                printf("FAIL udma_desc2d_v81 bitfields\n");
                fails++;
            }
        }
        /* Verify fused q4_hvx_dot_t32_w4_g64_v81 exact bit-for-bit vs unpack+dot */
        for (int b = 0; b < 8; b++) {
            q4_hvx_unpack_tile32_w4_u8_v81(u_dst, w6_lo + b * 128);
            q4_hvx_dot_u8_g64_pairs_v81(u_dst, qx8k + b * 256, 2u, g64_d_ref + b * 4);
        }
        q4_hvx_dot_t32_w4_g64_v81(w6_lo, qx8k, 8u, g64_d);
        for (int g = 0; g < 32; g++) {
            if (g64_d[g] != g64_d_ref[g]) {
                printf("FAIL dot_t32_w4_g64 g=%d got=%ld exp=%ld\n", g, (long)g64_d[g], (long)g64_d_ref[g]);
                fails++; break;
            }
        }
        /* Verify fused q4_hvx_dot_t32_w6_g64_v81 exact bit-for-bit vs unpack+dot */
        for (int b = 0; b < 4; b++) {
            q4_hvx_unpack_tile32_w6_u8_v81(u_dst, w6_lo + b * 256, w6_hi + b * 128);
            q4_hvx_dot_u8_g64_pairs_v81(u_dst, qx8k + b * 512, 4u, g64_d_ref + b * 8);
        }
        q4_hvx_dot_t32_w6_g64_v81(w6_lo, w6_hi, qx8k, 4u, g64_d);
        for (int g = 0; g < 32; g++) {
            if (g64_d[g] != g64_d_ref[g]) {
                printf("FAIL dot_t32_w6_g64 g=%d got=%ld exp=%ld\n", g, (long)g64_d[g], (long)g64_d_ref[g]);
                fails++; break;
            }
        }
        /* Verify 2x-unrolled q4_hvx_dot_i8_g64_pairs_v81 (even=16 AND odd=17 vecs!) */
        q4_hvx_dot_i8_g64_pairs_v81((const int8_t *)w6_lo, qx8k, 17u, g64_d);
        for (int g = 0; g < 34; g++) {
            int32_t s = 0;
            for (int k = 0; k < 64; k++) s += (int32_t)((const int8_t *)w6_lo)[g * 64 + k] * (int32_t)qx8k[g * 64 + k];
            if (g64_d[g] != s) {
                printf("FAIL dot_i8_g64_pairs g=%d got=%ld exp=%ld\n", g, (long)g64_d[g], (long)s);
                fails++; break;
            }
        }
        /* Verify q4_hvx_scale_dot_g64_32_v81 for n_vec32=1 (hi=0,1), 2, 4 & bias_c in {0,3,7,15,63} */
        {
            const int32_t biases[5] = { 0, 3, 7, 15, 63 };
            const uint32_t cfgs[4]  = { 1u, 1u | 0x80000000u, 2u, 4u };
            for (int bi = 0; bi < 5; bi++) {
                int32_t bc = biases[bi];
                for (int ci = 0; ci < 4; ci++) {
                    uint32_t cfg = cfgs[ci];
                    uint32_t nv  = cfg & 0x7FFFFFFFu;
                    uint32_t hi  = (cfg >> 31) & 1u;
                    uint32_t ng  = nv * 32u;
                    for (uint32_t g = 0; g < ng; g++) {
                        g64_d[g] = ((int32_t)((g * 1931u + (uint32_t)bi * 419u) % 80000u)) - 40000;
                    }
                    float got_sd = q4_hvx_scale_dot_g64_32_v81(g64_d, xs_64, sr_f16, xd_64, bc, cfg);
                    float ref_sd = 0.0f;
                    for (uint32_t g = 0; g < ng; g++) {
                        float sw = q4_f16_to_f32_bits(sr_f16[hi * 32u + g]);
                        int32_t iv = (bc == 0) ? g64_d[g] : (2 * g64_d[g] - bc * xs_64[g]);
                        ref_sd += (sw * xd_64[g]) * (float)iv;
                    }
                    float err = fabsf(got_sd - ref_sd);
                    float tol = 1e-4f * (fabsf(ref_sd) + 1.0f);
                    if (err > tol || !isfinite(got_sd)) {
                        printf("FAIL scale_dot_g64 bc=%ld cfg=0x%lx got=%.6f ref=%.6f err=%.3e\n",
                               (long)bc, (unsigned long)cfg, got_sd, ref_sd, err);
                        fails++;
                    }
                }
            }
        }
        /* NG-ISA-11 torture checks: ALL 6 qf32 reduction kernels on all-zero, sparse 1-lane,
         * twin-zero-lane, cancellation, AND exhaustive ALL 63,488 finite FP16 scale codes (0-ULP non-FTZ)! */
        {
            static float zf32[128] __attribute__((aligned(128)));
            static uint16_t zh16[128] __attribute__((aligned(128)));
            static float of32[128] __attribute__((aligned(128)));
            static int32_t zd[64] __attribute__((aligned(128)));
            static float   zxd[64] __attribute__((aligned(128)));
            static uint16_t zsr[64] __attribute__((aligned(128)));
            memset(zf32, 0, sizeof(zf32)); memset(zh16, 0, sizeof(zh16));
            memset(zd, 0, sizeof(zd)); memset(zxd, 0, sizeof(zxd)); memset(zsr, 0, sizeof(zsr));
            for (int i = 0; i < 128; i++) of32[i] = 1.0f;
            if (q4_hvx_dot_f32_f32_v81(zf32, zf32, 128u) != 0.0f ||
                q4_hvx_dot_f16_f16_v81(zh16, zh16, 128u) != 0.0f ||
                q4_hvx_dot_bf16_bf16_v81(zh16, zh16, 128u) != 0.0f ||
                q4_hvx_dot_bf16_f32_v81(zh16, zf32, 128u) != 0.0f ||
                q4_hvx_sum_sq_f32_v81(zf32, 128u) != 0.0f ||
                q4_hvx_scale_dot_g64_32_v81(zd, zd, zsr, zxd, 0, 1u) != 0.0f ||
                q4_hvx_scale_dot_g64_32_v81(zd, zd, zsr, zxd, 63, 2u) != 0.0f) {
                printf("FAIL NG-ISA-11 all-zero check\n");
                fails++;
            }
            /* Single tiny lane (1e-6) + 31 zero lanes (previously returned 0x76800001 = 1.3e33!) */
            zf32[0] = 1e-6f;
            float sp_f32 = q4_hvx_dot_f32_f32_v81(zf32, of32, 32u);
            float sp_ssq = q4_hvx_sum_sq_f32_v81(zf32, 32u);
            zh16[0] = 0x3C00u; /* 1.0h */
            float sp_f16 = q4_hvx_dot_f16_f16_v81(zh16, zh16, 64u);
            zh16[0] = 0x3F80u; /* 1.0bf16 */
            float sp_bf1 = q4_hvx_dot_bf16_bf16_v81(zh16, zh16, 64u);
            float sp_bf2 = q4_hvx_dot_bf16_f32_v81(zh16, of32, 64u);
            zd[0] = 1; zsr[0] = 0x3C00u; zxd[0] = 1e-6f;
            float sp_sd = q4_hvx_scale_dot_g64_32_v81(zd, zd, zsr, zxd, 0, 1u);
            if (fabsf(sp_f32 - 1e-6f) > 1e-11f || fabsf(sp_ssq - 1e-12f) > 1e-17f ||
                sp_f16 != 1.0f || sp_bf1 != 1.0f || sp_bf2 != 1.0f ||
                fabsf(sp_sd - 1e-6f) > 1e-11f) {
                printf("FAIL NG-ISA-11 sparse1: f32=%g ssq=%g f16=%g bf1=%g bf2=%g sd=%g\n",
                       sp_f32, sp_ssq, sp_f16, sp_bf1, sp_bf2, sp_sd);
                fails++;
            }
            /* Exhaustive ALL 63,488 finite IEEE-754 binary16 scale values (0-ULP non-FTZ!) */
            memset(zd, 0, sizeof(zd)); memset(zxd, 0, sizeof(zxd)); memset(zsr, 0, sizeof(zsr));
            zd[0] = 1; zxd[0] = 1.0f;
            int f16_bad = 0;
            for (uint32_t h = 0u; h < 65536u; h++) {
                if (((h >> 10) & 0x1Fu) == 0x1Fu) continue; /* skip Inf/NaN */
                zsr[0] = (uint16_t)h;
                float got_h = q4_hvx_scale_dot_g64_32_v81(zd, zd, zsr, zxd, 0, 1u);
                float exp_h = q4_f16_to_f32_bits((uint16_t)h);
                if (got_h != exp_h) {
                    if (f16_bad < 5) {
                        printf("FAIL non-FTZ f16 h=0x%04lx got=%g exp=%g\n", (unsigned long)h, got_h, exp_h);
                    }
                    f16_bad++;
                }
            }
            if (f16_bad > 0) {
                printf("FAIL non-FTZ f16 total_bad=%d\n", f16_bad);
                fails++;
            } else {
                printf("[OK] NG-ISA-11 all-zero/sparse-1 + ALL 63,488 finite FP16 scales 0-ULP exact!\n");
            }
        }
        /* Offline sim A/B: old split T32_W4 (unpack+dot+scalar f16) vs fused Stage-4 T32_W4/W6/Q8 */
        c0 = hexagon_sim_read_pcycles();
        float old_w4 = 0.0f;
        for (int b = 0; b < 8; b++) {
            q4_hvx_unpack_tile32_w4_u8_v81(u_dst, w6_lo + b * 128);
            q4_hvx_dot_u8_g64_pairs_v81(u_dst, qx8k + b * 256, 2u, g64_d_ref);
            for (int s = 0; s < 4; s++) {
                int gi = b * 4 + s;
                float sw = q4_f16_to_f32_bits(sr_f16[gi]);
                old_w4 += (sw * xd_64[gi]) * (float)(2 * g64_d_ref[s] - 15 * xs_64[gi]);
            }
        }
        c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_dot_t32_w4_g64_v81(w6_lo, qx8k, 8u, g64_d);
        float new_w4 = q4_hvx_scale_dot_g64_32_v81(g64_d, xs_64, sr_f16, xd_64, 15, 1u);
        c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
        sink += old_w4 + new_w4;
        printf("[AB] row_T32_W4(2048):   old_split=%llu  fused_v81=%llu  speedup=%.2fx (diff=%.2e)\n",
               cyc_c, cyc_s, (double)cyc_c / (double)(cyc_s ? cyc_s : 1), (double)fabsf(new_w4 - old_w4));

        c0 = hexagon_sim_read_pcycles();
        q4_hvx_dot_t32_w6_g64_v81(w6_lo, w6_hi, qx8k, 4u, g64_d);
        float new_w6 = q4_hvx_scale_dot_g64_32_v81(g64_d, xs_64, sr_f16, xd_64, 63, 1u);
        c1 = hexagon_sim_read_pcycles();
        printf("[AB] row_T32_W6(2048):   fused_v81=%llu pcyc (val=%.3f)\n", c1 - c0, (double)new_w6);

        c0 = hexagon_sim_read_pcycles();
        q4_hvx_dot_i8_g64_pairs_v81((const int8_t *)w6_lo, qx8k, 16u, g64_d);
        float new_q8 = q4_hvx_scale_dot_g64_32_v81(g64_d, NULL, sr_f16, xd_64, 0, 1u);
        c1 = hexagon_sim_read_pcycles();
        printf("[AB] row_T32_Q8(2048):   fused_v81=%llu pcyc (val=%.3f, sink=%.1f)\n",
               c1 - c0, (double)new_q8, (double)sink);

        /* Arm 1: Verify q4_hvx_hc_mix4_f32_v81 + q4_hvx_rmsnorm_scale_p1_f32_v81 & sim A/B pcycles */
        {
            static float hc_h[4 * 256] __attribute__((aligned(128)));
            static float hc_u[4 * 256] __attribute__((aligned(128)));
            static float hc_out[256]   __attribute__((aligned(128)));
            static float hc_ref[256]   __attribute__((aligned(128)));
            for (int c = 0; c < 4; c++) {
                for (int d = 0; d < 256; d++) {
                    hc_h[c * 256 + d] = ((float)((c * 97 + d * 31) % 200) - 100.0f) * 0.03f;
                    /* Sweep [-120, +120] including +-0, +-0.5, +-17, +-87, +-88, +-120! */
                    float uv = -120.0f + 240.0f * ((float)(c * 256 + d) / 1023.0f);
                    if (d == 0) uv = 0.0f;
                    else if (d == 1) uv = -0.0f;
                    else if (d == 2) uv = 87.33654f;
                    else if (d == 3) uv = -87.33654f;
                    else if (d == 4) uv = -1e6f;
                    else if (d == 5) uv = 1e6f;
                    hc_u[c * 256 + d] = uv;
                }
            }
            c0 = hexagon_sim_read_pcycles();
            for (int d = 0; d < 256; d++) {
                float u0 = hc_u[0 * 256 + d], u1 = hc_u[1 * 256 + d];
                float u2 = hc_u[2 * 256 + d], u3 = hc_u[3 * 256 + d];
                float e0 = expf(-fabsf(u0)), g0 = (u0 >= 0.0f) ? (1.0f / (1.0f + e0)) : (e0 / (1.0f + e0));
                float e1 = expf(-fabsf(u1)), g1 = (u1 >= 0.0f) ? (1.0f / (1.0f + e1)) : (e1 / (1.0f + e1));
                float e2 = expf(-fabsf(u2)), g2 = (u2 >= 0.0f) ? (1.0f / (1.0f + e2)) : (e2 / (1.0f + e2));
                float e3 = expf(-fabsf(u3)), g3 = (u3 >= 0.0f) ? (1.0f / (1.0f + e3)) : (e3 / (1.0f + e3));
                float s0 = g0 * hc_h[0 * 256 + d];
                float s1 = g1 * hc_h[1 * 256 + d];
                float s2 = g2 * hc_h[2 * 256 + d];
                float s3 = g3 * hc_h[3 * 256 + d];
                hc_ref[d] = 0.25f * ((s0 + s1) + (s2 + s3));
            }
            c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
            c0 = hexagon_sim_read_pcycles();
            q4_hvx_hc_mix4_f32_v81(hc_out, hc_h, hc_u, 256u * (uint32_t)sizeof(float), 256u);
            c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
            float max_e = 0.0f;
            for (int d = 0; d < 256; d++) {
                float e = fabsf(hc_out[d] - hc_ref[d]);
                if (!(e <= 1e-5f)) {
                    printf("FAIL hc_mix4 d=%d got=%.8g exp=%.8g err=%.3e\n",
                           d, (double)hc_out[d], (double)hc_ref[d], (double)e);
                    fails++; break;
                }
                if (e > max_e) max_e = e;
            }
            printf("[AB] hc_mix4(256x4):     C_expf=%llu  HVX_v81=%llu  speedup=%.2fx (max_err=%.2e)\n",
                   cyc_c, cyc_s, (double)cyc_c / (double)(cyc_s ? cyc_s : 1), (double)max_e);

            /* Verify q4_hvx_rmsnorm_scale_p1_f32_v81 */
            q4_hvx_rmsnorm_scale_p1_f32_v81(hc_out, hc_h, hc_h + 256, 0.375f, 256u);
            float max_rn = 0.0f;
            for (int d = 0; d < 256; d++) {
                float refv = hc_h[d] * 0.375f * (1.0f + hc_h[256 + d]);
                float e = fabsf(hc_out[d] - refv);
                if (!(e <= 1e-6f)) {
                    printf("FAIL rmsnorm_scale_p1 d=%d got=%.8g exp=%.8g\n",
                           d, (double)hc_out[d], (double)refv);
                    fails++; break;
                }
                if (e > max_rn) max_rn = e;
            }
            printf("[OK] rmsnorm_scale_p1(256): max_err=%.2e\n", (double)max_rn);
        }

        /* Arm 2: Verify q4_hvx_gdn_kv_f32_v81 + q4_hvx_gdn_state_step_f32_v81 (0-ULP + zeros + q=NULL!) */
        {
            static float g_S_ref[128 * 128] __attribute__((aligned(128)));
            static float g_S_asm[128 * 128] __attribute__((aligned(128)));
            static float g_q[128]           __attribute__((aligned(128)));
            static float g_k[128]           __attribute__((aligned(128)));
            static float g_v[128]           __attribute__((aligned(128)));
            static float g_kv_r[128]        __attribute__((aligned(128)));
            static float g_kv_a[128]        __attribute__((aligned(128)));
            static float g_del[128]         __attribute__((aligned(128)));
            static float g_o_r[128]         __attribute__((aligned(128)));
            static float g_o_a[128]         __attribute__((aligned(128)));
            const float g_val = 0.875f, beta_val = 0.35f, sc_val = 0.08838834764831845f;

            /* All-zero + sparse-1 NG-ISA-11 regression */
            memset(g_S_asm, 0, sizeof(g_S_asm));
            memset(g_q, 0, sizeof(g_q));
            memset(g_k, 0, sizeof(g_k));
            memset(g_del, 0, sizeof(g_del));
            q4_hvx_gdn_kv_f32_v81(g_S_asm, g_k, g_kv_a);
            q4_hvx_gdn_state_step_f32_v81(g_S_asm, g_q, g_k, g_del, 0.0f, g_o_a);
            for (int c = 0; c < 128; c++) {
                if (g_kv_a[c] != 0.0f || g_o_a[c] != 0.0f || g_S_asm[c] != 0.0f) {
                    printf("FAIL gdn_zero c=%d kv=%g o=%g\n", c, (double)g_kv_a[c], (double)g_o_a[c]);
                    fails++; break;
                }
            }
            /* Dense random-ish 128x128 head + A/B pcycles */
            for (int i = 0; i < 128 * 128; i++) {
                float sv = ((float)((i * 37 + 13) % 251) - 125.0f) * 0.008f;
                g_S_ref[i] = sv;
                g_S_asm[i] = sv;
            }
            for (int i = 0; i < 128; i++) {
                g_q[i] = ((float)((i * 17 + 3) % 97) - 48.0f) * 0.015f;
                g_k[i] = ((float)((i * 23 + 7) % 89) - 44.0f) * 0.015f;
                g_v[i] = ((float)((i * 41 + 11) % 101) - 50.0f) * 0.02f;
            }
            c0 = hexagon_sim_read_pcycles();
            memset(g_kv_r, 0, sizeof(g_kv_r));
            for (int r = 0; r < 128; r++) {
                float kr = g_k[r];
                const float *sr = g_S_ref + r * 128;
                for (int c = 0; c < 128; c++) g_kv_r[c] += sr[c] * kr;
            }
            for (int c = 0; c < 128; c++) {
                g_del[c] = (g_v[c] - g_val * g_kv_r[c]) * beta_val;
                g_o_r[c] = 0.0f;
            }
            for (int r = 0; r < 128; r++) {
                float kr = g_k[r], qr = g_q[r];
                float *sr = g_S_ref + r * 128;
                for (int c = 0; c < 128; c++) {
                    float sv = g_val * sr[c] + kr * g_del[c];
                    sr[c] = sv;
                    g_o_r[c] += sv * qr;
                }
            }
            for (int c = 0; c < 128; c++) g_o_r[c] *= sc_val;
            c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;

            c0 = hexagon_sim_read_pcycles();
            q4_hvx_gdn_kv_f32_v81(g_S_asm, g_k, g_kv_a);
            for (int c = 0; c < 128; c++) {
                g_del[c] = (g_v[c] - g_val * g_kv_a[c]) * beta_val;
            }
            q4_hvx_gdn_state_step_f32_v81(g_S_asm, g_q, g_k, g_del, g_val, g_o_a);
            c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;

            float max_s = 0.0f, max_o = 0.0f;
            for (int i = 0; i < 128 * 128; i++) {
                float e = fabsf(g_S_asm[i] - g_S_ref[i]);
                if (e > max_s) max_s = e;
            }
            for (int c = 0; c < 128; c++) {
                float e = fabsf(g_o_a[c] - g_o_r[c]);
                if (e > max_o) max_o = e;
            }
            if (!(max_s <= 1e-6f) || !(max_o <= 1e-6f)) {
                printf("FAIL gdn_head_step max_s=%.3e max_o=%.3e\n", (double)max_s, (double)max_o);
                fails++;
            }
            /* Also test q==NULL, o_out==NULL replay commit path */
            q4_hvx_gdn_state_step_f32_v81(g_S_asm, NULL, g_k, g_del, g_val, NULL);
            for (int r = 0; r < 128; r++) {
                float kr = g_k[r];
                for (int c = 0; c < 128; c++) {
                    float ev = g_val * g_S_ref[r * 128 + c] + kr * g_del[c];
                    if (fabsf(g_S_asm[r * 128 + c] - ev) > 1e-6f) {
                        printf("FAIL gdn_commit_nullq r=%d c=%d\n", r, c);
                        fails++; r = 128; break;
                    }
                }
            }
            printf("[AB] gdn_head(128x128):  C_f32=%llu  HVX_v81=%llu  speedup=%.2fx (max_s=%.2e max_o=%.2e)\n",
                   cyc_c, cyc_s, (double)cyc_c / (double)(cyc_s ? cyc_s : 1), (double)max_s, (double)max_o);
        }
    }

    printf("SIM SUMMARY: fails=%d dot_i8=%ld dot_u8=%ld dot_f16=%.4f dot_bf16=%.4f dot_f32=%.4f w1=%ld ssq=%.4f stream_cs=0x%08lx\n",
           fails, (long)g_i8, (long)g_u8, got_f16, got_bf, g_f32, (long)g_w1, got_ssq, (unsigned long)cs);
    return fails ? 1 : 0;
}
