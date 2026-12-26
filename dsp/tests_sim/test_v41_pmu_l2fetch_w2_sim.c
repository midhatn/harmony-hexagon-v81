/*
 * test_v41_pmu_l2fetch_w2_sim.c — Dedicated Hexagon v81 simulator parity &
 * isolated PMU benchmark suite for Harmony v4.1 Gate B P1-C:
 *   1. Legacy NG-HW-08 l2fetch removal across dsp/asm/hvx_fitq_v81.S
 *      (t2, t2p5, t3, t4 across k1, k2, k4 + t4 k6/k8 sanity).
 *   2. Compact 10-pkt/group inner loop for q4_hvx_lmhead_w2_tile128_k1_v81
 *      in dsp/asm/hvx_lmhead_w2_v81.S.
 *
 * Modes:
 *   (no args | "all")  Full 0-ULP / err=0 bit-exact parity across all kernels
 *                      and edge cases (kt=0,1,2,128; K=0,16,32,128,512,528,2048
 *                      + all-255 uint16 wrap stress).
 *   "<mode>"           Isolated single-kernel 4x steady-state run for clean
 *                      `hexagon-sim --mv81 --timing --pmu_statsfile=...` A/B:
 *                      t2_k1, t2_k2, t2_k4, t2p5_k1, t2p5_k2, t2p5_k4,
 *                      t3_k1, t3_k2, t3_k4, t4_k1, t4_k2, t4_k4, lmw2_k1.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_sim_timer.h>

#include "q4_fitq_v81.h"
#include "q4_lmhead_w2.h"
#include "fitq_ref.h"

#define BENCH_K     2048u
#define BENCH_KT    (BENCH_K / 16u) /* 128 k-tiles = 512 x 2048 band */
#define BENCH_REPS  4u

static uint32_t g_rng = 0x41B1C202u;

static uint32_t xs32(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}

static void *alloc128(size_t nbytes) {
    size_t sz = (nbytes + 127u) & ~(size_t)127u;
    void *p = NULL;
    if (posix_memalign(&p, 128u, sz) != 0 || !p) {
        fprintf(stderr, "FATAL: posix_memalign(%zu) failed\n", sz);
        exit(2);
    }
    return p;
}

static void fill_u32_rand(uint32_t *dst, size_t n_u32, uint32_t seed) {
    g_rng = seed;
    for (size_t i = 0u; i < n_u32; ++i) dst[i] = xs32();
}

static void fill_i8_rand(int8_t *dst, size_t n_i8, uint32_t seed) {
    g_rng = seed;
    for (size_t i = 0u; i < n_i8; ++i) {
        dst[i] = (int8_t)((int32_t)(xs32() % 255u) - 127);
    }
}

static void fill_u8_rand(uint8_t *dst, size_t n_u8, uint32_t seed) {
    g_rng = seed;
    for (size_t i = 0u; i < n_u8; ++i) dst[i] = (uint8_t)(xs32() >> 24);
}

static void fitq_ref_band(const uint32_t *tiles, const int8_t *a_s8,
                          uint32_t a_stride, uint32_t n_toks,
                          uint32_t n_kt, int code_id, int32_t *acc_ref) {
    const uint32_t nw = fitq_tile_words(code_id);
    uint8_t tu8[256];
    memset(acc_ref, 0, (size_t)n_toks * 512u * sizeof(int32_t));
    for (uint32_t k = 0u; k < n_kt; ++k) {
        const uint32_t *tk = tiles + (size_t)k * nw * 32u;
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            fitq_decode_tile32_lane(tk, lane, code_id, tu8, NULL);
            for (uint32_t r = 0u; r < 16u; ++r) {
                for (uint32_t t = 0u; t < n_toks; ++t) {
                    const int8_t *ak = a_s8 + (size_t)t * a_stride + (size_t)k * 16u;
                    int32_t s = 0;
                    for (uint32_t c = 0u; c < 16u; ++c) {
                        s += (int32_t)tu8[r * 16u + c] * (int32_t)ak[c];
                    }
                    acc_ref[(size_t)t * 512u + r * 32u + lane] += s;
                }
            }
        }
    }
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

static int run_isolated_fitq(const char *tag, int code_id, uint32_t k_batch) {
    const uint32_t nw = fitq_tile_words(code_id);
    const size_t tile_bytes = (size_t)BENCH_KT * nw * 128u;
    uint32_t *tiles = (uint32_t *)alloc128(tile_bytes);
    int8_t   *a_s8  = (int8_t *)alloc128((size_t)k_batch * BENCH_K);
    int32_t  *acc   = (int32_t *)alloc128((size_t)k_batch * 512u * sizeof(int32_t));

    fill_u32_rand(tiles, tile_bytes / 4u, 0x1000u + (uint32_t)code_id * 17u + k_batch);
    fill_i8_rand(a_s8, (size_t)k_batch * BENCH_K, 0x2000u + (uint32_t)code_id * 31u + k_batch);
    memset(acc, 0, (size_t)k_batch * 512u * sizeof(int32_t));

    unsigned long long c0 = hexagon_sim_read_pcycles();
    for (uint32_t rep = 0u; rep < BENCH_REPS; ++rep) {
        if (code_id == FITQ_CODE_T2) {
            if (k_batch == 1u)      q4_hvx_fitq_t2_tile32_k1_v81(tiles, a_s8, acc, BENCH_KT);
            else if (k_batch == 2u) q4_hvx_fitq_t2_tile32_k2_v81(tiles, a_s8, BENCH_K, acc, BENCH_KT);
            else                    q4_hvx_fitq_t2_tile32_k4_v81(tiles, a_s8, BENCH_K, acc, BENCH_KT);
        } else if (code_id == FITQ_CODE_T2P5) {
            if (k_batch == 1u)      q4_hvx_fitq_t2p5_tile32_k1_v81(tiles, a_s8, acc, BENCH_KT);
            else if (k_batch == 2u) q4_hvx_fitq_t2p5_tile32_k2_v81(tiles, a_s8, BENCH_K, acc, BENCH_KT);
            else                    q4_hvx_fitq_t2p5_tile32_k4_v81(tiles, a_s8, BENCH_K, acc, BENCH_KT);
        } else if (code_id == FITQ_CODE_T3) {
            if (k_batch == 1u)      q4_hvx_fitq_t3_tile32_k1_v81(tiles, a_s8, acc, BENCH_KT);
            else if (k_batch == 2u) q4_hvx_fitq_t3_tile32_k2_v81(tiles, a_s8, BENCH_K, acc, BENCH_KT);
            else                    q4_hvx_fitq_t3_tile32_k4_v81(tiles, a_s8, BENCH_K, acc, BENCH_KT);
        } else {
            if (k_batch == 1u)      q4_hvx_fitq_t4_tile32_k1_v81(tiles, a_s8, acc, BENCH_KT);
            else if (k_batch == 2u) q4_hvx_fitq_t4_tile32_k2_v81(tiles, a_s8, BENCH_K, acc, BENCH_KT);
            else                    q4_hvx_fitq_t4_tile32_k4_v81(tiles, a_s8, BENCH_K, acc, BENCH_KT);
        }
    }
    unsigned long long c1 = hexagon_sim_read_pcycles();
    unsigned long long tot = c1 - c0;

    uint32_t csum = 0u;
    for (size_t i = 0u; i < (size_t)k_batch * 512u; ++i) {
        csum = csum * 16777619u ^ (uint32_t)acc[i];
    }
    printf("ISO %-8s (4x 512x2048): total=%llu avg=%llu csum=0x%08lx\n",
           tag, tot, tot / BENCH_REPS, (unsigned long)csum);

    free(tiles);
    free(a_s8);
    free(acc);
    return 0;
}

static int run_isolated_lmw2(void) {
    const size_t tile_bytes = 128u * (BENCH_K / 4u); /* 65,536 B per 128-row tile */
    const size_t lut_bytes  = (BENCH_K / 16u) * 128u; /* 16,384 B */
    uint8_t *w2_tiles = (uint8_t *)alloc128(4u * tile_bytes);
    uint8_t *w2_lut   = (uint8_t *)alloc128(lut_bytes);
    int32_t *acc      = (int32_t *)alloc128(512u * sizeof(int32_t));

    fill_u8_rand(w2_tiles, 4u * tile_bytes, 0x77112233u);
    fill_u8_rand(w2_lut, lut_bytes, 0x88445566u);
    memset(acc, 0, 512u * sizeof(int32_t));

    unsigned long long c0 = hexagon_sim_read_pcycles();
    for (uint32_t rep = 0u; rep < BENCH_REPS; ++rep) {
        for (uint32_t ti = 0u; ti < 4u; ++ti) {
            q4_hvx_lmhead_w2_tile128_k1_v81(w2_tiles + (size_t)ti * tile_bytes,
                                            w2_lut, BENCH_K, acc + ti * 128u);
        }
    }
    unsigned long long c1 = hexagon_sim_read_pcycles();
    unsigned long long tot = c1 - c0;

    uint32_t csum = 0u;
    for (size_t i = 0u; i < 512u; ++i) {
        csum = csum * 16777619u ^ (uint32_t)acc[i];
    }
    printf("ISO %-8s (4x 512x2048): total=%llu avg=%llu csum=0x%08lx\n",
           "lmw2_k1", tot, tot / BENCH_REPS, (unsigned long)csum);

    free(w2_tiles);
    free(w2_lut);
    free(acc);
    return 0;
}

static int run_full_parity(void) {
    int fails = 0;

    /* ---------------------------------------------------------------------
     * Part 1: Full 0-ULP / err=0 parity for all hvx_fitq_v81.S kernels
     *         (t2, t2p5, t3, t4 x k1, k2, k4 + t4 k6/k8) across kt={0,1,2,128}
     * --------------------------------------------------------------------- */
    const int codes[4] = { FITQ_CODE_T2, FITQ_CODE_T2P5, FITQ_CODE_T3, FITQ_CODE_T4 };
    const char *cnames[4] = { "t2", "t2p5", "t3", "t4" };
    const uint32_t kts[4] = { 0u, 1u, 2u, BENCH_KT };

    uint32_t *tiles  = (uint32_t *)alloc128((size_t)BENCH_KT * 32u * 128u);
    int8_t   *a_s8   = (int8_t *)alloc128(8u * BENCH_K);
    int32_t  *acc_g  = (int32_t *)alloc128(8u * 512u * sizeof(int32_t) + 256u);
    int32_t  *acc_r  = (int32_t *)alloc128(8u * 512u * sizeof(int32_t));
    fill_i8_rand(a_s8, 8u * BENCH_K, 0xCAFEBABEu);

    for (int ci = 0; ci < 4; ++ci) {
        const int cid = codes[ci];
        const uint32_t nw = fitq_tile_words(cid);
        fill_u32_rand(tiles, (size_t)BENCH_KT * nw * 32u, 0x3000u + (uint32_t)ci * 97u);

        for (uint32_t ki = 0u; ki < 4u; ++ki) {
            const uint32_t kt = kts[ki];
            const uint32_t max_toks = (cid == FITQ_CODE_T4) ? 8u : 4u;
            fitq_ref_band(tiles, a_s8, BENCH_K, max_toks, kt, cid, acc_r);

            const uint32_t batches[5] = { 1u, 2u, 4u, 6u, 8u };
            const uint32_t n_b = (cid == FITQ_CODE_T4) ? 5u : 3u;
            for (uint32_t bi = 0u; bi < n_b; ++bi) {
                const uint32_t kb = batches[bi];
                const size_t n_out = (size_t)kb * 512u;
                for (size_t i = 0u; i < n_out + 32u; ++i) acc_g[i] = 0x5A5A5A5A;

                unsigned long long c0 = hexagon_sim_read_pcycles();
                if (cid == FITQ_CODE_T2) {
                    if (kb == 1u)      q4_hvx_fitq_t2_tile32_k1_v81(tiles, a_s8, acc_g, kt);
                    else if (kb == 2u) q4_hvx_fitq_t2_tile32_k2_v81(tiles, a_s8, BENCH_K, acc_g, kt);
                    else               q4_hvx_fitq_t2_tile32_k4_v81(tiles, a_s8, BENCH_K, acc_g, kt);
                } else if (cid == FITQ_CODE_T2P5) {
                    if (kb == 1u)      q4_hvx_fitq_t2p5_tile32_k1_v81(tiles, a_s8, acc_g, kt);
                    else if (kb == 2u) q4_hvx_fitq_t2p5_tile32_k2_v81(tiles, a_s8, BENCH_K, acc_g, kt);
                    else               q4_hvx_fitq_t2p5_tile32_k4_v81(tiles, a_s8, BENCH_K, acc_g, kt);
                } else if (cid == FITQ_CODE_T3) {
                    if (kb == 1u)      q4_hvx_fitq_t3_tile32_k1_v81(tiles, a_s8, acc_g, kt);
                    else if (kb == 2u) q4_hvx_fitq_t3_tile32_k2_v81(tiles, a_s8, BENCH_K, acc_g, kt);
                    else               q4_hvx_fitq_t3_tile32_k4_v81(tiles, a_s8, BENCH_K, acc_g, kt);
                } else {
                    if (kb == 1u)      q4_hvx_fitq_t4_tile32_k1_v81(tiles, a_s8, acc_g, kt);
                    else if (kb == 2u) q4_hvx_fitq_t4_tile32_k2_v81(tiles, a_s8, BENCH_K, acc_g, kt);
                    else if (kb == 4u) q4_hvx_fitq_t4_tile32_k4_v81(tiles, a_s8, BENCH_K, acc_g, kt);
                    else if (kb == 6u) q4_hvx_fitq_t4_tile32_k6_v81(tiles, a_s8, BENCH_K, acc_g, kt);
                    else               q4_hvx_fitq_t4_tile32_k8_v81(tiles, a_s8, BENCH_K, acc_g, kt);
                }
                unsigned long long c1 = hexagon_sim_read_pcycles();

                int32_t md = 0;
                int mism = verify_i32_exact(acc_g, acc_r, n_out, &md);
                int guard_mism = 0;
                for (size_t i = n_out; i < n_out + 32u; ++i) {
                    if (acc_g[i] != 0x5A5A5A5A) guard_mism++;
                }
                if (mism != 0 || guard_mism != 0) fails++;
                if (kt == BENCH_KT || mism != 0 || guard_mism != 0) {
                    printf("[%s] fitq_%s_k%lu kt=%lu: err=%d max_diff=%ld guard=%d pcyc=%llu\n",
                           (mism == 0 && guard_mism == 0) ? "PASS" : "FAIL",
                           cnames[ci], (unsigned long)kb, (unsigned long)kt,
                           mism, (long)md, guard_mism, c1 - c0);
                }
            }
        }
    }
    free(tiles);
    free(a_s8);
    free(acc_g);
    free(acc_r);

    /* ---------------------------------------------------------------------
     * Part 2: Full bit-exact parity for q4_hvx_lmhead_w2_tile128_k1_v81
     *         across K={0, 16, 32, 128, 512, 528, 640, 2048} + all-255 wrap
     * --------------------------------------------------------------------- */
    const size_t max_tile_bytes = 128u * (BENCH_K / 4u);
    const size_t max_lut_bytes  = (BENCH_K / 16u) * 128u;
    uint8_t *w2_tile = (uint8_t *)alloc128(max_tile_bytes);
    uint8_t *w2_lut  = (uint8_t *)alloc128(max_lut_bytes);
    int32_t *w2_got  = (int32_t *)alloc128(128u * sizeof(int32_t) + 128u);
    int32_t *w2_ref  = (int32_t *)alloc128(128u * sizeof(int32_t));
    fill_u8_rand(w2_tile, max_tile_bytes, 0xA1B2C3D4u);
    fill_u8_rand(w2_lut,  max_lut_bytes,  0x55667788u);

    const uint32_t ks[] = { 0u, 16u, 32u, 128u, 512u, 528u, 640u, 2048u };
    for (size_t ki = 0u; ki < sizeof(ks) / sizeof(ks[0]); ++ki) {
        const uint32_t K = ks[ki];
        for (size_t i = 0u; i < 160u; ++i) w2_got[i] = 0x5A5A5A5A;
        if (K == 0u) {
            q4_hvx_lmhead_w2_tile128_k1_v81(w2_tile, w2_lut, 0u, w2_got);
            int mism = 0;
            for (size_t i = 0u; i < 160u; ++i) {
                if (w2_got[i] != 0x5A5A5A5A) mism++;
            }
            if (mism != 0) fails++;
            printf("[%s] lmhead_w2_tile128_k1 K=0 (early-ret): err=%d\n",
                   mism == 0 ? "PASS" : "FAIL", mism);
            continue;
        }
        q4_w2_lmhead_tile128_k1_ref(w2_tile, w2_lut, K, w2_ref);
        unsigned long long c0 = hexagon_sim_read_pcycles();
        q4_hvx_lmhead_w2_tile128_k1_v81(w2_tile, w2_lut, K, w2_got);
        unsigned long long c1 = hexagon_sim_read_pcycles();
        int32_t md = 0;
        int mism = verify_i32_exact(w2_got, w2_ref, 128u, &md);
        int guard_mism = 0;
        for (size_t i = 128u; i < 160u; ++i) {
            if (w2_got[i] != 0x5A5A5A5A) guard_mism++;
        }
        if (mism != 0 || guard_mism != 0) fails++;
        printf("[%s] lmhead_w2_tile128_k1 K=%4lu: err=%d max_diff=%ld guard=%d pcyc=%llu\n",
               (mism == 0 && guard_mism == 0) ? "PASS" : "FAIL",
               (unsigned long)K, mism, (long)md, guard_mism, c1 - c0);
    }

    /* All-255 wrap stress (32 groups x 8 pairs x 255 = 65,280 <= 65,535 uint16 max) */
    memset(w2_lut, 255, max_lut_bytes);
    for (size_t i = 0u; i < 160u; ++i) w2_got[i] = 0x5A5A5A5A;
    q4_w2_lmhead_tile128_k1_ref(w2_tile, w2_lut, BENCH_K, w2_ref);
    q4_hvx_lmhead_w2_tile128_k1_v81(w2_tile, w2_lut, BENCH_K, w2_got);
    int32_t wrap_md = 0;
    int wrap_mism = verify_i32_exact(w2_got, w2_ref, 128u, &wrap_md);
    for (size_t i = 0u; i < 128u; ++i) {
        if (w2_got[i] != (int32_t)((BENCH_K / 2u) * 127u)) wrap_mism++;
    }
    if (wrap_mism != 0) fails++;
    printf("[%s] lmhead_w2_tile128_k1 K=2048 all-255 wrap stress: err=%d max_diff=%ld\n",
           wrap_mism == 0 ? "PASS" : "FAIL", wrap_mism, (long)wrap_md);

    /* Also verify all-0 LUT extreme (negative bias -(K/2)*128) */
    memset(w2_lut, 0, max_lut_bytes);
    q4_w2_lmhead_tile128_k1_ref(w2_tile, w2_lut, BENCH_K, w2_ref);
    q4_hvx_lmhead_w2_tile128_k1_v81(w2_tile, w2_lut, BENCH_K, w2_got);
    int32_t zero_md = 0;
    int zero_mism = verify_i32_exact(w2_got, w2_ref, 128u, &zero_md);
    for (size_t i = 0u; i < 128u; ++i) {
        if (w2_got[i] != -(int32_t)((BENCH_K / 2u) * 128u)) zero_mism++;
    }
    if (zero_mism != 0) fails++;
    printf("[%s] lmhead_w2_tile128_k1 K=2048 all-0 bias stress: err=%d max_diff=%ld\n",
           zero_mism == 0 ? "PASS" : "FAIL", zero_mism, (long)zero_md);

    free(w2_tile);
    free(w2_lut);
    free(w2_got);
    free(w2_ref);

    printf("V41 PMU L2FETCH W2 SIM SUMMARY: fails=%d\n", fails);
    return fails ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "all") != 0) {
        const char *m = argv[1];
        if (strcmp(m, "t2_k1")   == 0) return run_isolated_fitq(m, FITQ_CODE_T2,   1u);
        if (strcmp(m, "t2_k2")   == 0) return run_isolated_fitq(m, FITQ_CODE_T2,   2u);
        if (strcmp(m, "t2_k4")   == 0) return run_isolated_fitq(m, FITQ_CODE_T2,   4u);
        if (strcmp(m, "t2p5_k1") == 0) return run_isolated_fitq(m, FITQ_CODE_T2P5, 1u);
        if (strcmp(m, "t2p5_k2") == 0) return run_isolated_fitq(m, FITQ_CODE_T2P5, 2u);
        if (strcmp(m, "t2p5_k4") == 0) return run_isolated_fitq(m, FITQ_CODE_T2P5, 4u);
        if (strcmp(m, "t3_k1")   == 0) return run_isolated_fitq(m, FITQ_CODE_T3,   1u);
        if (strcmp(m, "t3_k2")   == 0) return run_isolated_fitq(m, FITQ_CODE_T3,   2u);
        if (strcmp(m, "t3_k4")   == 0) return run_isolated_fitq(m, FITQ_CODE_T3,   4u);
        if (strcmp(m, "t4_k1")   == 0) return run_isolated_fitq(m, FITQ_CODE_T4,   1u);
        if (strcmp(m, "t4_k2")   == 0) return run_isolated_fitq(m, FITQ_CODE_T4,   2u);
        if (strcmp(m, "t4_k4")   == 0) return run_isolated_fitq(m, FITQ_CODE_T4,   4u);
        if (strcmp(m, "lmw2_k1") == 0) return run_isolated_lmw2();
        fprintf(stderr, "Unknown mode: %s\n", m);
        return 2;
    }
    return run_full_parity();
}
