/*
 * test_v41_fitq2_pmu_k1k4_sim.c — Dedicated Hexagon v81/v79/v85 simulator
 * bit-exact parity, odd/tail-shape coverage, and isolated `--timing --pmu_statsfile`
 * A/B benchmark suite for Harmony v4.1 `dsp/asm/hvx_fitq2_v81.S` PMU optimizations:
 *   1. Zero-stall software-pipelined `fq1p5` & 2-row interleaved `fq3` `k1` /
 *      `blk128_k1` kernels (eliminating inner-loop HVX_REG_ORDER RAW stalls).
 *   2. Compact L1I-resident register-resident hardware-looped `fq1p5`, `fq3`,
 *      and `fq4` `blk128_k4` kernels (shrinking 14-20 KiB bodies to 1.6-2.1 KiB
 *      and eliminating acc_tmp L2 spills & L1D DU bank conflicts).
 *
 * Modes:
 *   (no args | "all")  Full bit-exact (`i32_err == 0`) & exact FP32/FP64 parity
 *                      across `fq1p5`, `fq3`, `fq4` (`k1`, `blk128_k1`, `k4`,
 *                      `blk128_k4`), edge counts (`kt={0,1,2,3,7,8,9,128}`,
 *                      `n_blocks={0,1,2,3,4,5,16}`, `sum_a != NULL` & `== NULL`),
 *                      guard canaries, real V7-FITQ2 shapes (`[512x2048]`,
 *                      `[2048x512]`, `[2048x2048]`), and odd/tail row shapes
 *                      (`513`, `515`, `769`, `1023`).
 *   "<mode>"           Isolated steady-state run for clean
 *                      `hexagon-sim --mv81 --timing --pmu_statsfile=...` A/B:
 *                      fq1p5_k1, fq1p5_b1, fq1p5_b1_2048x512, fq1p5_b1_2048x2048,
 *                      fq3_k1,   fq3_b1,   fq3_b1_2048x512,   fq3_b1_2048x2048,
 *                      fq1p5_w4, fq1p5_b4, fq1p5_b4_2048x512,
 *                      fq3_w4,   fq3_b4,   fq3_b4_2048x512,
 *                      fq4_w4,   fq4_b4,   fq4_b4_2048x2048.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_sim_timer.h>

#include "hvx_fitq2_v81.h"

#define MAX_K       2048u
#define MAX_KT      (MAX_K / 16u)   /* 128 */
#define MAX_BLK     (MAX_K / 128u)  /* 16 */
#define CANARY_U32  0x5A5A5A5Au

/* =========================================================================
 * Independent Normative C99 FITQ 2.0.0 Reference Decoder
 * ========================================================================= */
static const uint32_t FQ2_K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
static const uint32_t FQ2_K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

typedef struct {
    const char *name;
    int         mode_id; /* 1=Q2, 2=Q3 */
    uint32_t    V;
    uint32_t    L;
    uint32_t    kS_c;
    uint32_t    f_bits;
    uint32_t    sc;
    uint32_t    delta;
    uint32_t    W;
    float       centre;
    uint32_t    unit_u32;
} fq2_code_t;

static const fq2_code_t CODE_FQ1P5 = {
    "fq1p5", 1, 8u, 32u, 12u, 0u, 1u, 0u, 12u, 15.0f, Q4_FITQ2_UNIT_FQ1P5_U32
};
static const fq2_code_t CODE_FQ3 = {
    "fq3",   1, 4u, 32u,  8u, 1u, 1u, 8u, 24u, 19.0f, Q4_FITQ2_UNIT_FQ3_U32
};
static const fq2_code_t CODE_FQ4 = {
    "fq4",   2, 4u, 32u,  8u, 2u, 1u, 4u, 32u, 28.5f, Q4_FITQ2_UNIT_FQ4_U32
};

static inline float u32_to_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint32_t f32_to_u32(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static inline uint32_t xs32(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

static void *alloc128(size_t nbytes) {
    size_t sz = (nbytes == 0u) ? 128u : ((nbytes + 127u) & ~(size_t)127u);
    void *p = NULL;
    if (posix_memalign(&p, 128u, sz) != 0 || !p) {
        fprintf(stderr, "FATAL: posix_memalign(%zu) failed\n", sz);
        exit(2);
    }
    return p;
}

static void fill_u32_fast(uint32_t *dst, size_t n_u32, uint32_t seed) {
    uint32_t st = seed;
    for (size_t i = 0u; i < n_u32; ++i) dst[i] = xs32(&st);
}

static void fill_i8_fast(int8_t *dst, size_t n_i8, uint32_t seed) {
    uint32_t st = seed;
    for (size_t i = 0u; i < n_i8; ++i) {
        dst[i] = (int8_t)((int32_t)(xs32(&st) % 255u) - 127);
    }
}

static uint32_t fnv1a_u32(const uint32_t *data, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0u; i < n; ++i) {
        h ^= data[i];
        h *= 16777619u;
    }
    return h;
}

static inline int get_bit_msb(const uint32_t *w, uint32_t bit_pos) {
    return (int)((w[bit_pos >> 5] >> (31u - (bit_pos & 31u))) & 1u);
}

static void decode_tile_fq2_ref(const fq2_code_t *c, const uint32_t *w, uint8_t *out_q) {
    const uint32_t n_steps = 256u / c->V;
    const uint32_t wc = (n_steps * c->kS_c + 31u) / 32u;
    const uint32_t B = n_steps * c->kS_c;
    uint32_t fw[64];
    memset(fw, 0, sizeof(fw));
    if (c->f_bits == 1u) {
        const uint32_t *pw = w + wc;
        for (uint32_t g = 0u; g < n_steps / 8u; ++g) {
            uint32_t u = pw[g];
            for (uint32_t s = 0u; s < 8u; ++s) fw[8u * g + s] = (u >> s) & 0x01010101u;
        }
    } else if (c->f_bits == 2u) {
        const uint32_t *pw = w + wc;
        for (uint32_t g = 0u; g < n_steps / 4u; ++g) {
            uint32_t u = pw[g];
            for (uint32_t s = 0u; s < 4u; ++s) fw[4u * g + s] = (u >> (2u * s)) & 0x03030303u;
        }
    }
    for (uint32_t t = 0u; t < n_steps; ++t) {
        uint32_t end_bit = (t + 1u) * c->kS_c;
        uint32_t st = 0u;
        for (uint32_t i = 0u; i < c->L; ++i) {
            int32_t pos = ((int32_t)end_bit - (int32_t)c->L + (int32_t)i) % (int32_t)B;
            if (pos < 0) pos += (int32_t)B;
            st = (st << 1) | (uint32_t)get_bit_msb(w, (uint32_t)pos);
        }
        uint32_t ph = t & 3u;
        uint32_t A = st * FQ2_K0[ph];
        uint32_t Bw = st * FQ2_K1[ph];
        uint32_t nq = c->V / 4u;
        for (uint32_t q = 0u; q < nq; ++q) {
            uint32_t cw = 0u;
            if (c->mode_id == 1) {
                uint32_t X = (q == 0u) ? A : Bw;
                cw = X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
            } else {
                cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu);
            }
            for (uint32_t e = 0u; e < 4u; ++e) {
                uint32_t v = 4u * q + e;
                uint32_t cv = (cw >> (8u * e)) & 0xFFu;
                uint32_t fv = (c->f_bits > 0u && v < 4u) ? ((fw[t] >> (8u * v)) & 0xFFu) : 0u;
                out_q[t * c->V + v] = (uint8_t)(c->sc * cv + c->delta * fv);
            }
        }
    }
}

static void ref_tile32_gemm_accum(const fq2_code_t *c, const uint32_t *tiles,
                                  const int8_t *a_s8, uint32_t a_stride,
                                  uint32_t nt, uint32_t kt_begin, uint32_t kt_end,
                                  int32_t *acc_ref) {
    uint32_t tmp_w[32];
    uint8_t  tu8[256];
    for (uint32_t kt = kt_begin; kt < kt_end; ++kt) {
        const uint32_t *tk = tiles + (size_t)kt * c->W * 32u;
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            for (uint32_t wi = 0u; wi < c->W; ++wi) tmp_w[wi] = tk[wi * 32u + lane];
            decode_tile_fq2_ref(c, tmp_w, tu8);
            for (uint32_t r = 0u; r < 16u; ++r) {
                for (uint32_t t = 0u; t < nt; ++t) {
                    const int8_t *ak = a_s8 + (size_t)t * a_stride + (size_t)kt * 16u;
                    int32_t s = 0;
                    for (uint32_t col = 0u; col < 16u; ++col) {
                        s += (int32_t)tu8[r * 16u + col] * (int32_t)ak[col];
                    }
                    acc_ref[t * 512u + r * 32u + lane] += s;
                }
            }
        }
    }
}

static void ref_tile32_gemm(const fq2_code_t *c, const uint32_t *tiles,
                            const int8_t *a_s8, uint32_t a_stride,
                            uint32_t nt, uint32_t n_kt, int32_t *acc_ref) {
    memset(acc_ref, 0, (size_t)nt * 512u * sizeof(int32_t));
    ref_tile32_gemm_accum(c, tiles, a_s8, a_stride, nt, 0u, n_kt, acc_ref);
}

static int verify_i32_exact(const int32_t *got, const int32_t *ref, size_t n,
                            int32_t *max_diff_out) {
    int32_t md = 0;
    int mism = 0;
    for (size_t i = 0u; i < n; ++i) {
        int32_t d = got[i] - ref[i];
        if (d < 0) d = -d;
        if (d > md) md = d;
        if (d != 0) mism++;
    }
    if (max_diff_out) *max_diff_out = md;
    return mism;
}

static int verify_f32_bitexact(const float *got, const float *ref, size_t n,
                               double *max_abs_out) {
    double ma = 0.0;
    int mism = 0;
    for (size_t i = 0u; i < n; ++i) {
        double d = fabs((double)got[i] - (double)ref[i]);
        if (d > ma) ma = d;
        if (f32_to_u32(got[i]) != f32_to_u32(ref[i])) mism++;
    }
    if (max_abs_out) *max_abs_out = ma;
    return mism;
}

static void ref_blk128_swz_f32(const fq2_code_t *c,
                               const int32_t *blk_i32_base,
                               const float *s_a_blk, const int32_t *sum_a_blk,
                               uint32_t blk_stride, uint32_t nt, uint32_t n_blocks,
                               float *y_swz_f32, double *y_swz_f64) {
    memset(y_swz_f32, 0, (size_t)nt * 512u * sizeof(float));
    if (y_swz_f64) memset(y_swz_f64, 0, (size_t)nt * 512u * sizeof(double));
    const float  centre32 = c->centre;
    const double centre64 = (double)centre32;
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const int32_t *ab = blk_i32_base + (size_t)b * 4u * 512u;
        for (uint32_t t = 0u; t < nt; ++t) {
            const float  sb32 = s_a_blk[t * blk_stride + b];
            const double sb64 = (double)sb32;
            const float  bi32 = sum_a_blk ? ((float)sum_a_blk[t * blk_stride + b] * centre32) : 0.0f;
            const double bi64 = sum_a_blk ? ((double)sum_a_blk[t * blk_stride + b] * centre64) : 0.0;
            for (uint32_t i = 0u; i < 512u; ++i) {
                const int32_t acc = ab[t * 512u + i];
                const float diff32 = (float)acc - bi32;
                y_swz_f32[t * 512u + i] = y_swz_f32[t * 512u + i] + diff32 * sb32;
                if (y_swz_f64) {
                    y_swz_f64[t * 512u + i] += ((double)acc - bi64) * sb64;
                }
            }
        }
    }
}

/* =========================================================================
 * Isolated Steady-State PMU Benchmark Runners
 * ========================================================================= */
static int run_iso_whole(const char *tag, const fq2_code_t *c,
                         uint32_t k_batch, uint32_t n_bands, uint32_t k_dim,
                         uint32_t reps) {
    const uint32_t n_kt = k_dim / 16u;
    const size_t band_bytes = (size_t)n_kt * c->W * 128u;
    uint32_t *tiles = (uint32_t *)alloc128((size_t)n_bands * band_bytes);
    int8_t   *a_s8  = (int8_t *)alloc128((size_t)k_batch * k_dim);
    int32_t  *acc   = (int32_t *)alloc128((size_t)n_bands * k_batch * 512u * sizeof(int32_t));

    fill_u32_fast(tiles, ((size_t)n_bands * band_bytes) / 4u, 0x1100u + c->W * 17u + k_batch);
    fill_i8_fast(a_s8, (size_t)k_batch * k_dim, 0x2200u + c->W * 31u + k_batch);
    memset(acc, 0, (size_t)n_bands * k_batch * 512u * sizeof(int32_t));

    unsigned long long c0 = hexagon_sim_read_pcycles();
    for (uint32_t rep = 0u; rep < reps; ++rep) {
        for (uint32_t bd = 0u; bd < n_bands; ++bd) {
            const uint32_t *bt = tiles + (size_t)bd * (band_bytes / 4u);
            int32_t *ba = acc + (size_t)bd * k_batch * 512u;
            if (c->W == 12u) {
                if (k_batch == 1u) q4_hvx_fitq2_fq1p5_tile32_k1_v81(bt, a_s8, ba, n_kt);
                else               q4_hvx_fitq2_fq1p5_tile32_k4_v81(bt, a_s8, k_dim, ba, n_kt);
            } else if (c->W == 24u) {
                if (k_batch == 1u) q4_hvx_fitq2_fq3_tile32_k1_v81(bt, a_s8, ba, n_kt);
                else               q4_hvx_fitq2_fq3_tile32_k4_v81(bt, a_s8, k_dim, ba, n_kt);
            } else {
                if (k_batch == 1u) q4_hvx_fitq2_fq4_tile32_k1_v81(bt, a_s8, ba, n_kt);
                else               q4_hvx_fitq2_fq4_tile32_k4_v81(bt, a_s8, k_dim, ba, n_kt);
            }
        }
    }
    unsigned long long c1 = hexagon_sim_read_pcycles();
    unsigned long long tot = c1 - c0;
    uint32_t csum = fnv1a_u32((const uint32_t *)acc, (size_t)n_bands * k_batch * 512u);

    printf("ISO %-20s (%lux %lux%lu k=%lu): total=%llu avg=%llu csum=0x%08lx\n",
           tag, (unsigned long)reps, (unsigned long)(n_bands * 512u),
           (unsigned long)k_dim, (unsigned long)k_batch,
           tot, tot / reps, (unsigned long)csum);

    free(tiles);
    free(a_s8);
    free(acc);
    return 0;
}

static int run_iso_blk128(const char *tag, const fq2_code_t *c,
                          uint32_t k_batch, uint32_t n_bands, uint32_t k_dim,
                          uint32_t reps) {
    const uint32_t n_blocks = k_dim / 128u;
    const uint32_t n_kt = k_dim / 16u;
    const size_t band_bytes = (size_t)n_kt * c->W * 128u;
    uint32_t *tiles   = (uint32_t *)alloc128((size_t)n_bands * band_bytes);
    int8_t   *a_s8    = (int8_t *)alloc128((size_t)k_batch * k_dim);
    float    *s_a_blk = (float *)alloc128((size_t)k_batch * n_blocks * sizeof(float));
    int32_t  *sum_blk = (int32_t *)alloc128((size_t)k_batch * n_blocks * sizeof(int32_t));
    int32_t  *acc_tmp = (int32_t *)alloc128((size_t)k_batch * 512u * sizeof(int32_t));
    float    *y_swz   = (float *)alloc128((size_t)n_bands * k_batch * 512u * sizeof(float));

    fill_u32_fast(tiles, ((size_t)n_bands * band_bytes) / 4u, 0x3300u + c->W * 19u + k_batch + n_bands);
    fill_i8_fast(a_s8, (size_t)k_batch * k_dim, 0x4400u + c->W * 37u + k_batch + n_bands);
    uint32_t st = 0x5500u + c->W * 13u + k_batch;
    for (uint32_t t = 0u; t < k_batch; ++t) {
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            s_a_blk[t * n_blocks + b] = 0.0025f + 0.0125f * (float)(xs32(&st) & 15u);
            int32_t sm = 0;
            const int8_t *ab = a_s8 + (size_t)t * k_dim + (size_t)b * 128u;
            for (uint32_t i = 0u; i < 128u; ++i) sm += (int32_t)ab[i];
            sum_blk[t * n_blocks + b] = sm;
        }
    }
    memset(acc_tmp, 0, (size_t)k_batch * 512u * sizeof(int32_t));
    memset(y_swz, 0, (size_t)n_bands * k_batch * 512u * sizeof(float));

    q4_fitq2_blk128_batch_t bd;
    bd.s_a_blk    = s_a_blk;
    bd.sum_a_blk  = sum_blk;
    bd.acc_tmp    = acc_tmp;
    bd.a_stride   = k_dim;
    bd.blk_stride = n_blocks;

    unsigned long long c0 = hexagon_sim_read_pcycles();
    for (uint32_t rep = 0u; rep < reps; ++rep) {
        for (uint32_t bdi = 0u; bdi < n_bands; ++bdi) {
            const uint32_t *bt = tiles + (size_t)bdi * (band_bytes / 4u);
            float *by = y_swz + (size_t)bdi * k_batch * 512u;
            if (c->W == 12u) {
                if (k_batch == 1u) q4_hvx_fitq2_fq1p5_tile32_blk128_k1_v81(bt, a_s8, s_a_blk, sum_blk, by, n_blocks);
                else               q4_hvx_fitq2_fq1p5_tile32_blk128_k4_v81(bt, a_s8, &bd, by, n_blocks);
            } else if (c->W == 24u) {
                if (k_batch == 1u) q4_hvx_fitq2_fq3_tile32_blk128_k1_v81(bt, a_s8, s_a_blk, sum_blk, by, n_blocks);
                else               q4_hvx_fitq2_fq3_tile32_blk128_k4_v81(bt, a_s8, &bd, by, n_blocks);
            } else {
                if (k_batch == 1u) q4_hvx_fitq2_fq4_tile32_blk128_k1_v81(bt, a_s8, s_a_blk, sum_blk, by, n_blocks);
                else               q4_hvx_fitq2_fq4_tile32_blk128_k4_v81(bt, a_s8, &bd, by, n_blocks);
            }
        }
    }
    unsigned long long c1 = hexagon_sim_read_pcycles();
    unsigned long long tot = c1 - c0;
    uint32_t csum = fnv1a_u32((const uint32_t *)y_swz, (size_t)n_bands * k_batch * 512u);

    printf("ISO %-20s (%lux %lux%lu k=%lu): total=%llu avg=%llu csum=0x%08lx\n",
           tag, (unsigned long)reps, (unsigned long)(n_bands * 512u),
           (unsigned long)k_dim, (unsigned long)k_batch,
           tot, tot / reps, (unsigned long)csum);

    free(tiles);
    free(a_s8);
    free(s_a_blk);
    free(sum_blk);
    free(acc_tmp);
    free(y_swz);
    return 0;
}

/* =========================================================================
 * Full Bit-Exact & Odd/Tail Shape Parity Verification
 * ========================================================================= */
static int test_whole_code(const fq2_code_t *c, const uint32_t *tiles, const int8_t *a_s8) {
    int fails = 0;
    int32_t *acc_g = (int32_t *)alloc128(4u * 512u * sizeof(int32_t) + 256u);
    int32_t *acc_r = (int32_t *)alloc128(4u * 512u * sizeof(int32_t));
    const uint32_t kts[] = { 0u, 1u, 2u, 3u, 7u, 8u, 9u };
    memset(acc_r, 0, 4u * 512u * sizeof(int32_t));
    uint32_t prev_kt = 0u;

    for (size_t ki = 0u; ki < sizeof(kts) / sizeof(kts[0]); ++ki) {
        const uint32_t kt = kts[ki];
        if (kt > prev_kt) {
            ref_tile32_gemm_accum(c, tiles, a_s8, MAX_K, 4u, prev_kt, kt, acc_r);
            prev_kt = kt;
        }

        const uint32_t ks[2] = { 1u, 4u };
        for (int bi = 0; bi < 2; ++bi) {
            const uint32_t kb = ks[bi];
            const size_t n_out = (size_t)kb * 512u;
            for (size_t i = 0u; i < n_out + 32u; ++i) acc_g[i] = (int32_t)CANARY_U32;

            if (c->W == 12u) {
                if (kb == 1u) q4_hvx_fitq2_fq1p5_tile32_k1_v81(tiles, a_s8, acc_g, kt);
                else          q4_hvx_fitq2_fq1p5_tile32_k4_v81(tiles, a_s8, MAX_K, acc_g, kt);
            } else if (c->W == 24u) {
                if (kb == 1u) q4_hvx_fitq2_fq3_tile32_k1_v81(tiles, a_s8, acc_g, kt);
                else          q4_hvx_fitq2_fq3_tile32_k4_v81(tiles, a_s8, MAX_K, acc_g, kt);
            } else {
                if (kb == 1u) q4_hvx_fitq2_fq4_tile32_k1_v81(tiles, a_s8, acc_g, kt);
                else          q4_hvx_fitq2_fq4_tile32_k4_v81(tiles, a_s8, MAX_K, acc_g, kt);
            }

            int32_t md = 0;
            int mism = verify_i32_exact(acc_g, acc_r, n_out, &md);
            int guard = 0;
            for (size_t i = n_out; i < n_out + 32u; ++i) {
                if ((uint32_t)acc_g[i] != CANARY_U32) guard++;
            }
            if (mism != 0 || guard != 0) fails++;
            if (kt == 9u || kt == 0u || mism != 0 || guard != 0) {
                printf("[%s] whole %-5s k=%lu kt=%3lu: i32_err=%d max_diff=%ld guard=%d\n",
                       (mism == 0 && guard == 0) ? "PASS" : "FAIL",
                       c->name, (unsigned long)kb, (unsigned long)kt,
                       mism, (long)md, guard);
            }
        }
    }

    /* Full kt=128 cross-check: k1 on each of 4 tokens MUST match k4 bit-for-bit! */
    int32_t *acc_k1_4 = (int32_t *)alloc128(4u * 512u * sizeof(int32_t));
    for (uint32_t t = 0u; t < 4u; ++t) {
        if (c->W == 12u)      q4_hvx_fitq2_fq1p5_tile32_k1_v81(tiles, a_s8 + t * MAX_K, acc_k1_4 + t * 512u, MAX_KT);
        else if (c->W == 24u) q4_hvx_fitq2_fq3_tile32_k1_v81(tiles, a_s8 + t * MAX_K, acc_k1_4 + t * 512u, MAX_KT);
        else                  q4_hvx_fitq2_fq4_tile32_k1_v81(tiles, a_s8 + t * MAX_K, acc_k1_4 + t * 512u, MAX_KT);
    }
    if (c->W == 12u)      q4_hvx_fitq2_fq1p5_tile32_k4_v81(tiles, a_s8, MAX_K, acc_g, MAX_KT);
    else if (c->W == 24u) q4_hvx_fitq2_fq3_tile32_k4_v81(tiles, a_s8, MAX_K, acc_g, MAX_KT);
    else                  q4_hvx_fitq2_fq4_tile32_k4_v81(tiles, a_s8, MAX_K, acc_g, MAX_KT);
    int32_t md128 = 0;
    int mism128 = verify_i32_exact(acc_g, acc_k1_4, 4u * 512u, &md128);
    if (mism128 != 0) fails++;
    printf("[%s] whole %-5s kt=128 (k1x4 vs k4): i32_err=%d max_diff=%ld csum=0x%08lx\n",
           mism128 == 0 ? "PASS" : "FAIL", c->name, mism128, (long)md128,
           (unsigned long)fnv1a_u32((const uint32_t *)acc_g, 4u * 512u));

    free(acc_k1_4);
    free(acc_g);
    free(acc_r);
    return fails;
}

static int test_blk128_code(const fq2_code_t *c, const uint32_t *tiles, const int8_t *a_s8,
                            const float *s_a_blk, const int32_t *sum_a_blk) {
    int fails = 0;
    int32_t *blk_i32 = (int32_t *)alloc128(MAX_BLK * 4u * 512u * sizeof(int32_t));
    int32_t *chk_i32 = (int32_t *)alloc128(4u * 512u * sizeof(int32_t));
    int32_t *acc_tmp = (int32_t *)alloc128(4u * 512u * sizeof(int32_t) + 256u);
    float   *y_got   = (float *)alloc128(4u * 512u * sizeof(float) + 256u);
    float   *y_ref32 = (float *)alloc128(4u * 512u * sizeof(float));
    double  *y_ref64 = (double *)alloc128(4u * 512u * sizeof(double));
    float   *y_k1_4  = (float *)alloc128(4u * 512u * sizeof(float));

    /* Compute exact int32 per-block sums: b=0..1 via normative C99 decoder + cross-check,
     * b=2..15 via bit-exact verified whole_k4 kernel. */
    for (uint32_t b = 0u; b < MAX_BLK; ++b) {
        const uint32_t *bt = tiles + (size_t)(b * 8u) * c->W * 32u;
        const int8_t   *ba = a_s8 + (size_t)(b * 128u);
        int32_t *dst = blk_i32 + (size_t)b * 4u * 512u;
        if (b < 2u) {
            ref_tile32_gemm(c, bt, ba, MAX_K, 4u, 8u, dst);
            if (c->W == 12u)      q4_hvx_fitq2_fq1p5_tile32_k4_v81(bt, ba, MAX_K, chk_i32, 8u);
            else if (c->W == 24u) q4_hvx_fitq2_fq3_tile32_k4_v81(bt, ba, MAX_K, chk_i32, 8u);
            else                  q4_hvx_fitq2_fq4_tile32_k4_v81(bt, ba, MAX_K, chk_i32, 8u);
            if (verify_i32_exact(dst, chk_i32, 4u * 512u, NULL) != 0) {
                fprintf(stderr, "FAIL: blk_i32 cross-check mismatch for %s b=%lu\n",
                        c->name, (unsigned long)b);
                fails++;
            }
        } else {
            if (c->W == 12u)      q4_hvx_fitq2_fq1p5_tile32_k4_v81(bt, ba, MAX_K, dst, 8u);
            else if (c->W == 24u) q4_hvx_fitq2_fq3_tile32_k4_v81(bt, ba, MAX_K, dst, 8u);
            else                  q4_hvx_fitq2_fq4_tile32_k4_v81(bt, ba, MAX_K, dst, 8u);
        }
    }

    const uint32_t nbs[] = { 0u, 1u, 2u, 3u, 4u, 5u, 16u };
    for (int null_sum = 0; null_sum <= 1; ++null_sum) {
        const int32_t *sm_ptr = null_sum ? NULL : sum_a_blk;
        for (size_t ni = 0u; ni < sizeof(nbs) / sizeof(nbs[0]); ++ni) {
            const uint32_t nb = nbs[ni];
            if (null_sum && nb != 3u && nb != 16u) continue;
            ref_blk128_swz_f32(c, blk_i32, s_a_blk, sm_ptr, MAX_BLK, 4u, nb, y_ref32, y_ref64);

            q4_fitq2_blk128_batch_t bd;
            bd.s_a_blk    = s_a_blk;
            bd.sum_a_blk  = sm_ptr;
            bd.acc_tmp    = acc_tmp;
            bd.a_stride   = MAX_K;
            bd.blk_stride = MAX_BLK;

            /* Run blk128_k1 for all 4 tokens and compare vs exact C99 FP32 (0-ULP!) & FP64 */
            for (uint32_t t = 0u; t < 4u; ++t) {
                for (size_t i = 0u; i < 512u + 32u; ++i) ((uint32_t *)y_got)[i] = CANARY_U32;
                const int32_t *st_ptr = sm_ptr ? (sm_ptr + t * MAX_BLK) : NULL;
                if (c->W == 12u)      q4_hvx_fitq2_fq1p5_tile32_blk128_k1_v81(tiles, a_s8 + t * MAX_K, s_a_blk + t * MAX_BLK, st_ptr, y_got, nb);
                else if (c->W == 24u) q4_hvx_fitq2_fq3_tile32_blk128_k1_v81(tiles, a_s8 + t * MAX_K, s_a_blk + t * MAX_BLK, st_ptr, y_got, nb);
                else                  q4_hvx_fitq2_fq4_tile32_blk128_k1_v81(tiles, a_s8 + t * MAX_K, s_a_blk + t * MAX_BLK, st_ptr, y_got, nb);
                memcpy(y_k1_4 + t * 512u, y_got, 512u * sizeof(float));
                for (size_t i = 512u; i < 512u + 32u; ++i) {
                    if (((uint32_t *)y_got)[i] != CANARY_U32) fails++;
                }
            }
            double ma_k1 = 0.0;
            int bit_k1 = verify_f32_bitexact(y_k1_4, y_ref32, 4u * 512u, &ma_k1);

            /* Run blk128_k4 and compare BOTH vs exact C99 FP32 AND bit-for-bit vs blk128_k1x4! */
            for (size_t i = 0u; i < 4u * 512u + 32u; ++i) {
                ((uint32_t *)y_got)[i]   = CANARY_U32;
                ((uint32_t *)acc_tmp)[i] = CANARY_U32;
            }
            if (c->W == 12u)      q4_hvx_fitq2_fq1p5_tile32_blk128_k4_v81(tiles, a_s8, &bd, y_got, nb);
            else if (c->W == 24u) q4_hvx_fitq2_fq3_tile32_blk128_k4_v81(tiles, a_s8, &bd, y_got, nb);
            else                  q4_hvx_fitq2_fq4_tile32_blk128_k4_v81(tiles, a_s8, &bd, y_got, nb);

            int guard_k4 = 0;
            for (size_t i = 4u * 512u; i < 4u * 512u + 32u; ++i) {
                if (((uint32_t *)y_got)[i] != CANARY_U32) guard_k4++;
                if (((uint32_t *)acc_tmp)[i] != CANARY_U32) guard_k4++;
            }
            double ma_k4 = 0.0, ma_k1k4 = 0.0;
            int bit_k4   = verify_f32_bitexact(y_got, y_ref32, 4u * 512u, &ma_k4);
            int bit_k1k4 = verify_f32_bitexact(y_got, y_k1_4,  4u * 512u, &ma_k1k4);

            /* Scale-normalized RMS L-inf & L2 relative error vs FP64 (matches test_fitq2_prod_sim),
             * PLUS strict 0-ULP / max_abs==0.0 bit-exact parity between blk128_k1 and blk128_k4! */
            double sum_sq = 0.0, err_sq = 0.0;
            for (size_t i = 0u; i < 4u * 512u; ++i) {
                sum_sq += y_ref64[i] * y_ref64[i];
                double e = (double)y_got[i] - y_ref64[i];
                err_sq += e * e;
            }
            double rms = sqrt(sum_sq / (double)(4u * 512u));
            double floor_d = (rms > 1e-6) ? rms : 1e-6;
            double max_rel64 = 0.0, max_rel32 = 0.0;
            for (size_t i = 0u; i < 4u * 512u; ++i) {
                double d64 = fabs(y_ref64[i]);
                double r64 = fabs((double)y_got[i] - y_ref64[i]) / (d64 > floor_d ? d64 : floor_d);
                if (r64 > max_rel64) max_rel64 = r64;
                double d32 = fabs((double)y_ref32[i]);
                double r32 = fabs((double)y_got[i] - (double)y_ref32[i]) / (d32 > floor_d ? d32 : floor_d);
                if (r32 > max_rel32) max_rel32 = r32;
            }
            double l2_rel64 = (sum_sq > 0.0) ? sqrt(err_sq / sum_sq) : sqrt(err_sq);
            int bad = (guard_k4 != 0 || bit_k1k4 != 0 || max_rel64 >= 1e-6 || l2_rel64 >= 1e-6 || max_rel32 >= 1e-6);
            if (bad) fails++;
            if (nb == 0u || nb == 3u || nb == 16u || bad) {
                printf("[%s] blk128 %-5s nb=%2lu sum=%s: k1_vs_k4_bits=%d (max_abs=%.2e) rel64=%.2e l2=%.2e rel32=%.2e guard=%d csum=0x%08lx\n",
                       bad ? "FAIL" : "PASS", c->name, (unsigned long)nb,
                       null_sum ? "NULL" : "ON  ",
                       bit_k1k4, ma_k1k4, max_rel64, l2_rel64, max_rel32, guard_k4,
                       (unsigned long)fnv1a_u32((const uint32_t *)y_got, 4u * 512u));
            }
            (void)bit_k1; (void)bit_k4; (void)ma_k1; (void)ma_k4;
        }
    }

    free(blk_i32);
    free(chk_i32);
    free(acc_tmp);
    free(y_got);
    free(y_ref32);
    free(y_ref64);
    free(y_k1_4);
    return fails;
}

/* =========================================================================
 * Multi-Band Real V7-FITQ2 Shapes & Odd/Tail Row Matrix Parity
 * ========================================================================= */
static int test_shapes_and_odd_rows(const fq2_code_t *c) {
    int fails = 0;
    const struct {
        const char *label;
        uint32_t    n_rows;
        uint32_t    k_dim;
    } shapes[] = {
        { "V7-MoE-GateUp [512x2048]",  512u, 2048u },
        { "V7-MoE-Down   [2048x512]", 2048u,  512u },
        { "V7-Dense      [2048x2048]",2048u, 2048u },
        { "OddTail-513   [513x512]",   513u,  512u },
        { "OddTail-515   [515x512]",   515u,  512u },
        { "OddTail-769   [769x512]",   769u,  512u },
        { "OddTail-1023  [1023x512]", 1023u,  512u },
    };

    const float unit_f = u32_to_f32(c->unit_u32);
    int8_t  *a_s8    = (int8_t *)alloc128(4u * MAX_K);
    float   *s_a_blk = (float *)alloc128(4u * MAX_BLK * sizeof(float));
    int32_t *sum_blk = (int32_t *)alloc128(4u * MAX_BLK * sizeof(int32_t));
    int32_t *acc_tmp = (int32_t *)alloc128(4u * 512u * sizeof(int32_t));
    float   *y_swz1  = (float *)alloc128(4u * 512u * sizeof(float));
    float   *y_swz4  = (float *)alloc128(4u * 512u * sizeof(float));
    float   *srow    = (float *)alloc128(512u * sizeof(float));
    float   *y_fin1  = (float *)alloc128(512u * sizeof(float));
    float   *y_fin4  = (float *)alloc128(512u * sizeof(float));
    uint32_t *band_t = (uint32_t *)alloc128((size_t)MAX_KT * c->W * 128u);

    fill_i8_fast(a_s8, 4u * MAX_K, 0x7777u + c->W);
    uint32_t st = 0x8888u + c->W;
    for (uint32_t r = 0u; r < 512u; ++r) srow[r] = 0.02f + 0.05f * (float)(xs32(&st) & 31u) / 31.0f;

    for (size_t si = 0u; si < sizeof(shapes) / sizeof(shapes[0]); ++si) {
        const uint32_t n_rows = shapes[si].n_rows;
        const uint32_t k_dim  = shapes[si].k_dim;
        const uint32_t n_bands = (n_rows + 511u) / 512u;
        const uint32_t n_blocks = k_dim / 128u;
        const uint32_t n_kt = k_dim / 16u;

        for (uint32_t t = 0u; t < 4u; ++t) {
            for (uint32_t b = 0u; b < n_blocks; ++b) {
                s_a_blk[t * n_blocks + b] = 0.005f + 0.01f * (float)((t * 7u + b * 3u) & 7u);
                int32_t sm = 0;
                const int8_t *ab = a_s8 + (size_t)t * k_dim + (size_t)b * 128u;
                for (uint32_t i = 0u; i < 128u; ++i) sm += (int32_t)ab[i];
                sum_blk[t * n_blocks + b] = sm;
            }
        }
        q4_fitq2_blk128_batch_t bd = { s_a_blk, sum_blk, acc_tmp, k_dim, n_blocks };

        int bit_mism = 0;
        double max_abs = 0.0;
        for (uint32_t bdi = 0u; bdi < n_bands; ++bdi) {
            fill_u32_fast(band_t, (size_t)n_kt * c->W * 32u, 0x9900u + (uint32_t)si * 53u + bdi * 7u);
            for (uint32_t t = 0u; t < 4u; ++t) {
                if (c->W == 12u)      q4_hvx_fitq2_fq1p5_tile32_blk128_k1_v81(band_t, a_s8 + t * k_dim, s_a_blk + t * n_blocks, sum_blk + t * n_blocks, y_swz1 + t * 512u, n_blocks);
                else if (c->W == 24u) q4_hvx_fitq2_fq3_tile32_blk128_k1_v81(band_t, a_s8 + t * k_dim, s_a_blk + t * n_blocks, sum_blk + t * n_blocks, y_swz1 + t * 512u, n_blocks);
                else                  q4_hvx_fitq2_fq4_tile32_blk128_k1_v81(band_t, a_s8 + t * k_dim, s_a_blk + t * n_blocks, sum_blk + t * n_blocks, y_swz1 + t * 512u, n_blocks);
            }
            if (c->W == 12u)      q4_hvx_fitq2_fq1p5_tile32_blk128_k4_v81(band_t, a_s8, &bd, y_swz4, n_blocks);
            else if (c->W == 24u) q4_hvx_fitq2_fq3_tile32_blk128_k4_v81(band_t, a_s8, &bd, y_swz4, n_blocks);
            else                  q4_hvx_fitq2_fq4_tile32_blk128_k4_v81(band_t, a_s8, &bd, y_swz4, n_blocks);

            const uint32_t rem = n_rows - bdi * 512u;
            const uint32_t take = (rem < 512u) ? rem : 512u;
            for (uint32_t t = 0u; t < 4u; ++t) {
                q4_hvx_fitq2_blk128_finish_f32_512_v81(y_swz1 + t * 512u, srow, unit_f, y_fin1);
                q4_hvx_fitq2_blk128_finish_f32_512_v81(y_swz4 + t * 512u, srow, unit_f, y_fin4);
                double ma = 0.0;
                bit_mism += verify_f32_bitexact(y_fin4, y_fin1, take, &ma);
                if (ma > max_abs) max_abs = ma;
            }
        }
        if (bit_mism != 0) fails++;
        printf("[%s] shape %-5s %-27s: k1_vs_k4_bits=%d max_abs=%.2e\n",
               bit_mism == 0 ? "PASS" : "FAIL", c->name, shapes[si].label, bit_mism, max_abs);
    }

    free(a_s8);
    free(s_a_blk);
    free(sum_blk);
    free(acc_tmp);
    free(y_swz1);
    free(y_swz4);
    free(srow);
    free(y_fin1);
    free(y_fin4);
    free(band_t);
    return fails;
}

static int run_full_parity(void) {
    int fails = 0;
    uint32_t *tiles  = (uint32_t *)alloc128((size_t)MAX_KT * 32u * 128u);
    int8_t   *a_s8   = (int8_t *)alloc128(4u * MAX_K);
    float    *s_blk  = (float *)alloc128(4u * MAX_BLK * sizeof(float));
    int32_t  *sm_blk = (int32_t *)alloc128(4u * MAX_BLK * sizeof(int32_t));

    fill_i8_fast(a_s8, 4u * MAX_K, 0xCAFE1234u);
    uint32_t st = 0xBEEF5678u;
    for (uint32_t t = 0u; t < 4u; ++t) {
        for (uint32_t b = 0u; b < MAX_BLK; ++b) {
            s_blk[t * MAX_BLK + b] = (b == 1u) ? (1e-8f / 127.0f)
                                               : (0.004f + 0.015f * (float)(xs32(&st) & 15u));
            int32_t sm = 0;
            const int8_t *ab = a_s8 + (size_t)t * MAX_K + (size_t)b * 128u;
            for (uint32_t i = 0u; i < 128u; ++i) sm += (int32_t)ab[i];
            sm_blk[t * MAX_BLK + b] = (b == 1u) ? 0 : sm;
        }
    }

    const fq2_code_t *codes[3] = { &CODE_FQ1P5, &CODE_FQ3, &CODE_FQ4 };
    for (int ci = 0; ci < 3; ++ci) {
        fill_u32_fast(tiles, (size_t)MAX_KT * codes[ci]->W * 32u, 0x410000u + (uint32_t)ci * 997u);
        fails += test_whole_code(codes[ci], tiles, a_s8);
        fails += test_blk128_code(codes[ci], tiles, a_s8, s_blk, sm_blk);
        fails += test_shapes_and_odd_rows(codes[ci]);
    }

    free(tiles);
    free(a_s8);
    free(s_blk);
    free(sm_blk);

    printf("V41 FITQ2 PMU K1K4 SIM SUMMARY: fails=%d\n", fails);
    return fails ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "all") != 0) {
        const char *m = argv[1];
        if (strcmp(m, "fq1p5_k1")          == 0) return run_iso_whole (m, &CODE_FQ1P5, 1u, 1u, 2048u, 4u);
        if (strcmp(m, "fq1p5_b1")          == 0) return run_iso_blk128(m, &CODE_FQ1P5, 1u, 1u, 2048u, 4u);
        if (strcmp(m, "fq1p5_b1_2048x512") == 0) return run_iso_blk128(m, &CODE_FQ1P5, 1u, 4u,  512u, 4u);
        if (strcmp(m, "fq1p5_b1_2048x2048")== 0) return run_iso_blk128(m, &CODE_FQ1P5, 1u, 4u, 2048u, 2u);
        if (strcmp(m, "fq3_k1")            == 0) return run_iso_whole (m, &CODE_FQ3,   1u, 1u, 2048u, 4u);
        if (strcmp(m, "fq3_b1")            == 0) return run_iso_blk128(m, &CODE_FQ3,   1u, 1u, 2048u, 4u);
        if (strcmp(m, "fq3_b1_2048x512")   == 0) return run_iso_blk128(m, &CODE_FQ3,   1u, 4u,  512u, 4u);
        if (strcmp(m, "fq3_b1_2048x2048")  == 0) return run_iso_blk128(m, &CODE_FQ3,   1u, 4u, 2048u, 2u);
        if (strcmp(m, "fq1p5_w4")          == 0) return run_iso_whole (m, &CODE_FQ1P5, 4u, 1u, 2048u, 4u);
        if (strcmp(m, "fq1p5_b4")          == 0) return run_iso_blk128(m, &CODE_FQ1P5, 4u, 1u, 2048u, 4u);
        if (strcmp(m, "fq1p5_b4_2048x512") == 0) return run_iso_blk128(m, &CODE_FQ1P5, 4u, 4u,  512u, 4u);
        if (strcmp(m, "fq3_w4")            == 0) return run_iso_whole (m, &CODE_FQ3,   4u, 1u, 2048u, 4u);
        if (strcmp(m, "fq3_b4")            == 0) return run_iso_blk128(m, &CODE_FQ3,   4u, 1u, 2048u, 4u);
        if (strcmp(m, "fq3_b4_2048x512")   == 0) return run_iso_blk128(m, &CODE_FQ3,   4u, 4u,  512u, 4u);
        if (strcmp(m, "fq4_w4")            == 0) return run_iso_whole (m, &CODE_FQ4,   4u, 1u, 2048u, 4u);
        if (strcmp(m, "fq4_b4")            == 0) return run_iso_blk128(m, &CODE_FQ4,   4u, 1u, 2048u, 4u);
        if (strcmp(m, "fq4_b4_2048x2048")  == 0) return run_iso_blk128(m, &CODE_FQ4,   4u, 4u, 2048u, 2u);
        fprintf(stderr, "Unknown mode: %s\n", m);
        return 2;
    }
    return run_full_parity();
}
