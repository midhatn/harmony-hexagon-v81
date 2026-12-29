/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * src/q4_kv_aead.c - Ephemeral ARMv8 AES-256-GCM AEAD + 0 ms Crypto-Shredding
 *
 * Clean-room ISO C11 implementation:
 *   - Constant-time table-free GF(2^8) algebraic AES-256 S-box (0 lookup tables)
 *   - Constant-time bit-level GF(2^128) GHASH (0 secret-dependent branches/tables)
 *   - Runtime-dispatched ARMv8 Crypto Extensions (AESE/AESMC + PMULL) on AArch64
 *   - OS CSPRNG ephemeral key in page-aligned mlock()'d / MADV_DONTDUMP memory
 *   - Instantaneous 0 ms crypto-shredding + atomic Q4AE v1 file persistence
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif

#include "q4_kv_aead.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__linux__) || defined(__ANDROID__)
#include <sys/syscall.h>
#endif

#if defined(__aarch64__) && !defined(Q4_NO_ASM)
#include <arm_neon.h>
#if defined(__linux__) || defined(__ANDROID__)
#include <sys/auxv.h>
#ifndef HWCAP_AES
#define HWCAP_AES   (1UL << 3)
#endif
#ifndef HWCAP_PMULL
#define HWCAP_PMULL (1UL << 4)
#endif
#endif
#define Q4_AEAD_CAN_ARMV8_CRYPTO 1
#else
#define Q4_AEAD_CAN_ARMV8_CRYPTO 0
#endif

#ifndef O_NOFOLLOW
#define O_NOFOLLOW 0
#endif
#ifndef O_CLOEXEC
#define O_CLOEXEC 0
#endif

/* =========================================================================
 * 1. Constant-Time Memory & Endianness Primitives
 * ========================================================================= */

void q4_kv_aead_secure_zero(void *ptr, size_t len) {
    if (!ptr || len == 0u) return;
    volatile uint8_t *p = (volatile uint8_t *)ptr;
    for (size_t i = 0u; i < len; ++i) {
        p[i] = 0u;
    }
#if defined(__GNUC__) || defined(__clang__)
    __asm__ __volatile__("" : : "r"(ptr) : "memory");
#endif
}

bool q4_kv_aead_ct_memeq(const uint8_t *a, const uint8_t *b, size_t len) {
    if (len == 0u) return true;
    if (!a || !b) return false;
    volatile uint8_t diff = 0u;
    for (size_t i = 0u; i < len; ++i) {
        diff = (uint8_t)(diff | (uint8_t)(a[i] ^ b[i]));
    }
    return diff == 0u;
}

static inline uint32_t aead_rd_be32(const uint8_t p[4]) {
    return ((uint32_t)p[0] << 24u) |
           ((uint32_t)p[1] << 16u) |
           ((uint32_t)p[2] << 8u)  |
           (uint32_t)p[3];
}

static inline void aead_wr_be32(uint8_t p[4], uint32_t v) {
    p[0] = (uint8_t)((v >> 24u) & 0xFFu);
    p[1] = (uint8_t)((v >> 16u) & 0xFFu);
    p[2] = (uint8_t)((v >> 8u)  & 0xFFu);
    p[3] = (uint8_t)(v & 0xFFu);
}

static inline uint64_t aead_rd_be64(const uint8_t p[8]) {
    return ((uint64_t)p[0] << 56u) |
           ((uint64_t)p[1] << 48u) |
           ((uint64_t)p[2] << 40u) |
           ((uint64_t)p[3] << 32u) |
           ((uint64_t)p[4] << 24u) |
           ((uint64_t)p[5] << 16u) |
           ((uint64_t)p[6] << 8u)  |
           (uint64_t)p[7];
}

static inline void aead_wr_be64(uint8_t p[8], uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        p[i] = (uint8_t)((v >> (uint32_t)((7 - i) * 8)) & 0xFFu);
    }
}

static inline uint16_t aead_rd_le16(const uint8_t p[2]) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8u));
}

static inline uint32_t aead_rd_le32(const uint8_t p[4]) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8u) |
           ((uint32_t)p[2] << 16u) |
           ((uint32_t)p[3] << 24u);
}

static inline uint64_t aead_rd_le64(const uint8_t p[8]) {
    uint64_t v = 0ULL;
    for (int i = 0; i < 8; ++i) {
        v |= ((uint64_t)p[i]) << (uint32_t)(i * 8);
    }
    return v;
}

static inline void aead_wr_le16(uint8_t p[2], uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8u) & 0xFFu);
}

static inline void aead_wr_le32(uint8_t p[4], uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8u) & 0xFFu);
    p[2] = (uint8_t)((v >> 16u) & 0xFFu);
    p[3] = (uint8_t)((v >> 24u) & 0xFFu);
}

static inline void aead_wr_le64(uint8_t p[8], uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        p[i] = (uint8_t)((v >> (uint32_t)(i * 8)) & 0xFFu);
    }
}

static uint64_t aead_now_ns(void) {
    struct timespec ts;
    memset(&ts, 0, sizeof(ts));
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0ULL;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* =========================================================================
 * 2. OS CSPRNG (Fail-Closed: getrandom -> /dev/urandom)
 * ========================================================================= */

int q4_kv_aead_os_random(uint8_t *out, size_t len) {
    if (len == 0u) return Q4_AEAD_OK;
    if (!out) return Q4_AEAD_ERR_INVALID_ARG;

    size_t done = 0u;
#if (defined(__linux__) || defined(__ANDROID__)) && defined(SYS_getrandom)
    while (done < len) {
        long r = syscall(SYS_getrandom, out + done, len - done, 0u);
        if (r > 0) {
            done += (size_t)r;
            continue;
        }
        if (r < 0 && errno == EINTR) continue;
        break; /* Fall through to /dev/urandom if ENOSYS */
    }
    if (done == len) return Q4_AEAD_OK;
#endif

    int fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        q4_kv_aead_secure_zero(out, len);
        return Q4_AEAD_ERR_ENTROPY;
    }
    while (done < len) {
        ssize_t r = read(fd, out + done, len - done);
        if (r > 0) {
            done += (size_t)r;
            continue;
        }
        if (r < 0 && errno == EINTR) continue;
        close(fd);
        q4_kv_aead_secure_zero(out, len);
        return Q4_AEAD_ERR_ENTROPY;
    }
    close(fd);
    return Q4_AEAD_OK;
}

/* =========================================================================
 * 3. Runtime ARMv8 Crypto Feature Detection (Zero SIGILL Guarantee)
 * ========================================================================= */

static _Atomic int g_aead_hw_probed = 0; /* 0=unprobed, 1=sw, 2=aes, 3=pmull, 4=aes+pmull */

static void aead_probe_hw_caps(bool *out_aes, bool *out_pmull) {
    int st = atomic_load_explicit(&g_aead_hw_probed, memory_order_acquire);
    if (st == 0) {
        int val = 1;
#if Q4_AEAD_CAN_ARMV8_CRYPTO
#if defined(__linux__) || defined(__ANDROID__)
        unsigned long hc = getauxval(AT_HWCAP);
        bool has_aes   = (hc & HWCAP_AES) != 0UL;
        bool has_pmull = (hc & HWCAP_PMULL) != 0UL;
        if (has_aes && has_pmull) val = 4;
        else if (has_pmull)       val = 3;
        else if (has_aes)         val = 2;
#elif defined(__ARM_FEATURE_CRYPTO)
        val = 4;
#endif
#endif
        atomic_store_explicit(&g_aead_hw_probed, val, memory_order_release);
        st = val;
    }
    if (out_aes)   *out_aes   = (st == 2 || st == 4);
    if (out_pmull) *out_pmull = (st == 3 || st == 4);
}

bool q4_kv_aead_hw_crypto_available(void) {
    bool has_aes = false, has_pmull = false;
    aead_probe_hw_caps(&has_aes, &has_pmull);
    return has_aes && has_pmull;
}

q4_aead_backend_t q4_kv_aead_default_backend(void) {
    return q4_kv_aead_hw_crypto_available()
         ? Q4_AEAD_BACKEND_ARMV8_CRYPT
         : Q4_AEAD_BACKEND_C11_CT;
}

/* =========================================================================
 * 4. Constant-Time Table-Free AES-256 (FIPS 197)
 * ========================================================================= */

/* Constant-time GF(2^8) multiplication modulo x^8 + x^4 + x^3 + x + 1 (0x11b). */
static inline uint8_t aes_gf256_mul(uint8_t a, uint8_t b) {
    uint8_t p = 0u;
    for (int i = 0; i < 8; ++i) {
        uint8_t mask = (uint8_t)-(int8_t)(b & 1u);
        p ^= (uint8_t)(a & mask);
        uint8_t hi = (uint8_t)-(int8_t)((a >> 7u) & 1u);
        a = (uint8_t)((a << 1u) ^ (0x1Bu & hi));
        b >>= 1u;
    }
    return p;
}

/* Constant-time xtime(x) = 2 * x in GF(2^8). */
static inline uint8_t aes_xtime(uint8_t x) {
    uint8_t hi = (uint8_t)-(int8_t)((x >> 7u) & 1u);
    return (uint8_t)((x << 1u) ^ (0x1Bu & hi));
}

static inline uint8_t aes_rotl8(uint8_t x, uint32_t s) {
    return (uint8_t)((x << s) | (x >> (8u - s)));
}

/* Constant-time algebraic FIPS 197 S-box: x^(-1) = x^254 in GF(2^8) + affine map.
 * ZERO lookup tables -> ZERO cache-timing side channel! */
static uint8_t aes_sbox_ct(uint8_t x) {
    uint8_t x2   = aes_gf256_mul(x, x);
    uint8_t x3   = aes_gf256_mul(x2, x);
    uint8_t x6   = aes_gf256_mul(x3, x3);
    uint8_t x12  = aes_gf256_mul(x6, x6);
    uint8_t x14  = aes_gf256_mul(x12, x2);
    uint8_t x15  = aes_gf256_mul(x14, x);
    uint8_t x30  = aes_gf256_mul(x15, x15);
    uint8_t x60  = aes_gf256_mul(x30, x30);
    uint8_t x120 = aes_gf256_mul(x60, x60);
    uint8_t x240 = aes_gf256_mul(x120, x120);
    uint8_t inv  = aes_gf256_mul(x240, x14);

    return (uint8_t)(inv ^
                     aes_rotl8(inv, 1u) ^
                     aes_rotl8(inv, 2u) ^
                     aes_rotl8(inv, 3u) ^
                     aes_rotl8(inv, 4u) ^
                     0x63u);
}

static uint32_t aes_sub_word_ct(uint32_t w) {
    return ((uint32_t)aes_sbox_ct((uint8_t)((w >> 24u) & 0xFFu)) << 24u) |
           ((uint32_t)aes_sbox_ct((uint8_t)((w >> 16u) & 0xFFu)) << 16u) |
           ((uint32_t)aes_sbox_ct((uint8_t)((w >> 8u)  & 0xFFu)) << 8u)  |
           (uint32_t)aes_sbox_ct((uint8_t)(w & 0xFFu));
}

static inline uint32_t aes_rot_word(uint32_t w) {
    return (w << 8u) | (w >> 24u);
}

/* FIPS 197 AES-256 key schedule -> 15 round keys of 16 bytes each (240 bytes). */
static void aes256_key_expand(const uint8_t key[Q4_AEAD_KEY_BYTES],
                              uint8_t rk[15][16]) {
    static const uint32_t rcon[7] = {
        0x01000000u, 0x02000000u, 0x04000000u, 0x08000000u,
        0x10000000u, 0x20000000u, 0x40000000u
    };
    uint32_t w[60];
    for (uint32_t i = 0u; i < 8u; ++i) {
        w[i] = aead_rd_be32(key + (size_t)i * 4u);
    }
    for (uint32_t i = 8u; i < 60u; ++i) {
        uint32_t t = w[i - 1u];
        if ((i & 7u) == 0u) {
            t = aes_sub_word_ct(aes_rot_word(t)) ^ rcon[(i >> 3u) - 1u];
        } else if ((i & 7u) == 4u) {
            t = aes_sub_word_ct(t);
        }
        w[i] = w[i - 8u] ^ t;
    }
    for (uint32_t r = 0u; r < 15u; ++r) {
        for (uint32_t c = 0u; c < 4u; ++c) {
            aead_wr_be32(rk[r] + (size_t)c * 4u, w[r * 4u + c]);
        }
    }
    q4_kv_aead_secure_zero(w, sizeof(w));
}

static void aes256_encrypt_block_c11(const uint8_t rk[15][16],
                                     const uint8_t in[16],
                                     uint8_t out[16]) {
    uint8_t s[16];
    for (int i = 0; i < 16; ++i) s[i] = (uint8_t)(in[i] ^ rk[0][i]);

    for (uint32_t r = 1u; r <= 14u; ++r) {
        /* SubBytes */
        for (int i = 0; i < 16; ++i) s[i] = aes_sbox_ct(s[i]);

        /* ShiftRows (column-major layout: row = i % 4, col = i / 4) */
        uint8_t t;
        t = s[1];  s[1]  = s[5];  s[5]  = s[9];  s[9]  = s[13]; s[13] = t;
        t = s[2];  s[2]  = s[10]; s[10] = t;
        t = s[6];  s[6]  = s[14]; s[14] = t;
        t = s[15]; s[15] = s[11]; s[11] = s[7];  s[7]  = s[3];  s[3]  = t;

        /* MixColumns on rounds 1..13 */
        if (r < 14u) {
            for (int c = 0; c < 4; ++c) {
                int o = c * 4;
                uint8_t a0 = s[o + 0];
                uint8_t a1 = s[o + 1];
                uint8_t a2 = s[o + 2];
                uint8_t a3 = s[o + 3];
                uint8_t xr = (uint8_t)(a0 ^ a1 ^ a2 ^ a3);
                s[o + 0] = (uint8_t)(a0 ^ xr ^ aes_xtime((uint8_t)(a0 ^ a1)));
                s[o + 1] = (uint8_t)(a1 ^ xr ^ aes_xtime((uint8_t)(a1 ^ a2)));
                s[o + 2] = (uint8_t)(a2 ^ xr ^ aes_xtime((uint8_t)(a2 ^ a3)));
                s[o + 3] = (uint8_t)(a3 ^ xr ^ aes_xtime((uint8_t)(a3 ^ a0)));
            }
        }

        /* AddRoundKey */
        for (int i = 0; i < 16; ++i) s[i] ^= rk[r][i];
    }

    memcpy(out, s, 16u);
    q4_kv_aead_secure_zero(s, sizeof(s));
}

#if Q4_AEAD_CAN_ARMV8_CRYPTO
__attribute__((target("+crypto"), noinline))
static void aes256_encrypt_block_armv8(const uint8_t rk[15][16],
                                       const uint8_t in[16],
                                       uint8_t out[16]) {
    uint8x16_t s = vld1q_u8(in);
    for (uint32_t r = 0u; r < 13u; ++r) {
        s = vaesmcq_u8(vaeseq_u8(s, vld1q_u8(rk[r])));
    }
    s = vaeseq_u8(s, vld1q_u8(rk[13]));
    s = veorq_u8(s, vld1q_u8(rk[14]));
    vst1q_u8(out, s);
}
#endif

static inline void aes256_encrypt_block_dispatch(const uint8_t rk[15][16],
                                                 const uint8_t in[16],
                                                 uint8_t out[16],
                                                 bool use_hw_aes) {
#if Q4_AEAD_CAN_ARMV8_CRYPTO
    if (use_hw_aes) {
        aes256_encrypt_block_armv8(rk, in, out);
        return;
    }
#else
    (void)use_hw_aes;
#endif
    aes256_encrypt_block_c11(rk, in, out);
}

/* =========================================================================
 * 5. Constant-Time GF(2^128) GHASH (C11 Fallback + ARMv8 PMULL Fast Path)
 * ========================================================================= */

/* NIST SP 800-38D Algorithm 1: Z = X * Y in GF(2^128), constant-time C11. */
static void ghash_mul_c11(uint8_t x[16], const uint8_t h[16]) {
    uint64_t x_hi = aead_rd_be64(x);
    uint64_t x_lo = aead_rd_be64(x + 8);
    uint64_t v_hi = aead_rd_be64(h);
    uint64_t v_lo = aead_rd_be64(h + 8);
    uint64_t z_hi = 0ULL;
    uint64_t z_lo = 0ULL;

    for (int i = 0; i < 64; ++i) {
        uint64_t mask = (uint64_t)-(int64_t)((x_hi >> (uint32_t)(63 - i)) & 1ULL);
        z_hi ^= (v_hi & mask);
        z_lo ^= (v_lo & mask);
        uint64_t lsb = (uint64_t)-(int64_t)(v_lo & 1ULL);
        v_lo = (v_lo >> 1u) | (v_hi << 63u);
        v_hi = (v_hi >> 1u) ^ (0xE100000000000000ULL & lsb);
    }
    for (int i = 0; i < 64; ++i) {
        uint64_t mask = (uint64_t)-(int64_t)((x_lo >> (uint32_t)(63 - i)) & 1ULL);
        z_hi ^= (v_hi & mask);
        z_lo ^= (v_lo & mask);
        uint64_t lsb = (uint64_t)-(int64_t)(v_lo & 1ULL);
        v_lo = (v_lo >> 1u) | (v_hi << 63u);
        v_hi = (v_hi >> 1u) ^ (0xE100000000000000ULL & lsb);
    }

    aead_wr_be64(x, z_hi);
    aead_wr_be64(x + 8, z_lo);
}

#if Q4_AEAD_CAN_ARMV8_CRYPTO
/* ARMv8 PMULL carry-less GF(2^128) multiplication (vrbitq_u8 maps GCM MSB-first
 * degree k directly to little-endian bit position k, then exact Karatsuba +
 * modulo t^128 + t^7 + t^2 + t + 1 reduction). */
__attribute__((target("+crypto"), noinline))
static void ghash_mul_pmull_armv8(uint8_t x[16], const uint8_t h[16]) {
    uint8x16_t xv = vrbitq_u8(vld1q_u8(x));
    uint8x16_t hv = vrbitq_u8(vld1q_u8(h));

    uint64x2_t x64 = vreinterpretq_u64_u8(xv);
    uint64x2_t h64 = vreinterpretq_u64_u8(hv);

    poly64_t x_lo = (poly64_t)vgetq_lane_u64(x64, 0);
    poly64_t x_hi = (poly64_t)vgetq_lane_u64(x64, 1);
    poly64_t h_lo = (poly64_t)vgetq_lane_u64(h64, 0);
    poly64_t h_hi = (poly64_t)vgetq_lane_u64(h64, 1);

    poly128_t d0 = vmull_p64(x_lo, h_lo);
    poly128_t d2 = vmull_p64(x_hi, h_hi);
    poly128_t dm = vmull_p64((poly64_t)((uint64_t)x_lo ^ (uint64_t)x_hi),
                             (poly64_t)((uint64_t)h_lo ^ (uint64_t)h_hi));

    uint64x2_t u0 = vreinterpretq_u64_p128(d0);
    uint64x2_t u2 = vreinterpretq_u64_p128(d2);
    uint64x2_t u1 = veorq_u64(veorq_u64(vreinterpretq_u64_p128(dm), u0), u2);

    uint64_t l0 = vgetq_lane_u64(u0, 0);
    uint64_t l1 = vgetq_lane_u64(u0, 1) ^ vgetq_lane_u64(u1, 0);
    uint64_t h0 = vgetq_lane_u64(u2, 0) ^ vgetq_lane_u64(u1, 1);
    uint64_t h1 = vgetq_lane_u64(u2, 1);

    /* Exact reduction modulo t^128 + t^7 + t^2 + t + 1 (0x87) */
    uint64_t h0_eff = h0 ^ (h1 >> 63u) ^ (h1 >> 62u) ^ (h1 >> 57u);
    uint64_t r0 = l0 ^ h0_eff ^ (h0_eff << 1u) ^ (h0_eff << 2u) ^ (h0_eff << 7u);
    uint64_t r1 = l1 ^ h1 ^ (h1 << 1u) ^ (h1 << 2u) ^ (h1 << 7u)
                ^ (h0_eff >> 63u) ^ (h0_eff >> 62u) ^ (h0_eff >> 57u);

    uint64x2_t res64 = vcombine_u64(vcreate_u64(r0), vcreate_u64(r1));
    vst1q_u8(x, vrbitq_u8(vreinterpretq_u8_u64(res64)));
}
#endif

static inline void ghash_mul_dispatch(uint8_t x[16], const uint8_t h[16], bool use_hw_pmull) {
#if Q4_AEAD_CAN_ARMV8_CRYPTO
    if (use_hw_pmull) {
        ghash_mul_pmull_armv8(x, h);
        return;
    }
#else
    (void)use_hw_pmull;
#endif
    ghash_mul_c11(x, h);
}

static void ghash_update(uint8_t acc[16],
                         const uint8_t h[16],
                         const uint8_t *data,
                         size_t len,
                         bool use_hw_pmull) {
    size_t off = 0u;
    while (off + 16u <= len) {
        for (int i = 0; i < 16; ++i) acc[i] ^= data[off + (size_t)i];
        ghash_mul_dispatch(acc, h, use_hw_pmull);
        off += 16u;
    }
    if (off < len) {
        size_t rem = len - off;
        for (size_t i = 0u; i < rem; ++i) acc[i] ^= data[off + i];
        ghash_mul_dispatch(acc, h, use_hw_pmull);
    }
}

static void ghash_finish_lengths(uint8_t acc[16],
                                 const uint8_t h[16],
                                 uint64_t aad_bytes,
                                 uint64_t ct_bytes,
                                 bool use_hw_pmull) {
    uint8_t len_blk[16];
    aead_wr_be64(len_blk, aad_bytes * 8ULL);
    aead_wr_be64(len_blk + 8, ct_bytes * 8ULL);
    for (int i = 0; i < 16; ++i) acc[i] ^= len_blk[i];
    ghash_mul_dispatch(acc, h, use_hw_pmull);
}

static void gcm_gctr(const uint8_t rk[15][16],
                     const uint8_t j0[16],
                     const uint8_t *in,
                     size_t len,
                     uint8_t *out,
                     bool use_hw_aes) {
    if (len == 0u) return;
    uint8_t cb[16];
    memcpy(cb, j0, 16u);
    uint32_t ctr = aead_rd_be32(cb + 12);

    uint8_t ks[16];
    size_t off = 0u;
    while (off < len) {
        ctr = (uint32_t)(ctr + 1u); /* inc_32 per NIST SP 800-38D */
        aead_wr_be32(cb + 12, ctr);
        aes256_encrypt_block_dispatch(rk, cb, ks, use_hw_aes);
        size_t take = (len - off >= 16u) ? 16u : (len - off);
        for (size_t i = 0u; i < take; ++i) {
            out[off + i] = (uint8_t)(in[off + i] ^ ks[i]);
        }
        off += take;
    }
    q4_kv_aead_secure_zero(ks, sizeof(ks));
    q4_kv_aead_secure_zero(cb, sizeof(cb));
}

/* Core GCM seal using pre-expanded round keys and GHASH subkey H. */
static void aes256_gcm_seal_expanded(const uint8_t rk[15][16],
                                     const uint8_t h[16],
                                     const uint8_t nonce[Q4_AEAD_NONCE_BYTES],
                                     const uint8_t *aad,
                                     size_t aad_len,
                                     const uint8_t *pt,
                                     size_t len,
                                     uint8_t *ct,
                                     uint8_t out_tag[Q4_AEAD_TAG_BYTES],
                                     bool use_hw_aes,
                                     bool use_hw_pmull) {
    uint8_t j0[16];
    memcpy(j0, nonce, 12u);
    j0[12] = 0u; j0[13] = 0u; j0[14] = 0u; j0[15] = 1u;

    gcm_gctr(rk, j0, pt, len, ct, use_hw_aes);

    uint8_t s[16];
    memset(s, 0, sizeof(s));
    if (aad_len > 0u) ghash_update(s, h, aad, aad_len, use_hw_pmull);
    if (len > 0u)     ghash_update(s, h, ct, len, use_hw_pmull);
    ghash_finish_lengths(s, h, (uint64_t)aad_len, (uint64_t)len, use_hw_pmull);

    uint8_t e_j0[16];
    aes256_encrypt_block_dispatch(rk, j0, e_j0, use_hw_aes);
    for (int i = 0; i < 16; ++i) out_tag[i] = (uint8_t)(s[i] ^ e_j0[i]);

    q4_kv_aead_secure_zero(j0, sizeof(j0));
    q4_kv_aead_secure_zero(s, sizeof(s));
    q4_kv_aead_secure_zero(e_j0, sizeof(e_j0));
}

/* Core GCM open using pre-expanded round keys and GHASH subkey H.
 * Verifies authentication tag BEFORE decrypting ciphertext (fail-closed!). */
static int aes256_gcm_open_expanded(const uint8_t rk[15][16],
                                    const uint8_t h[16],
                                    const uint8_t nonce[Q4_AEAD_NONCE_BYTES],
                                    const uint8_t *aad,
                                    size_t aad_len,
                                    const uint8_t *ct,
                                    size_t len,
                                    const uint8_t tag[Q4_AEAD_TAG_BYTES],
                                    uint8_t *out_pt,
                                    bool use_hw_aes,
                                    bool use_hw_pmull) {
    uint8_t j0[16];
    memcpy(j0, nonce, 12u);
    j0[12] = 0u; j0[13] = 0u; j0[14] = 0u; j0[15] = 1u;

    uint8_t s[16];
    memset(s, 0, sizeof(s));
    if (aad_len > 0u) ghash_update(s, h, aad, aad_len, use_hw_pmull);
    if (len > 0u)     ghash_update(s, h, ct, len, use_hw_pmull);
    ghash_finish_lengths(s, h, (uint64_t)aad_len, (uint64_t)len, use_hw_pmull);

    uint8_t e_j0[16];
    aes256_encrypt_block_dispatch(rk, j0, e_j0, use_hw_aes);
    uint8_t expected_tag[16];
    for (int i = 0; i < 16; ++i) expected_tag[i] = (uint8_t)(s[i] ^ e_j0[i]);

    bool ok = q4_kv_aead_ct_memeq(expected_tag, tag, 16u);
    q4_kv_aead_secure_zero(s, sizeof(s));
    q4_kv_aead_secure_zero(e_j0, sizeof(e_j0));
    q4_kv_aead_secure_zero(expected_tag, sizeof(expected_tag));

    if (!ok) {
        q4_kv_aead_secure_zero(j0, sizeof(j0));
        if (out_pt && len > 0u) q4_kv_aead_secure_zero(out_pt, len);
        return Q4_AEAD_ERR_AUTH_FAILED;
    }

    gcm_gctr(rk, j0, ct, len, out_pt, use_hw_aes);
    q4_kv_aead_secure_zero(j0, sizeof(j0));
    return Q4_AEAD_OK;
}

int q4_aes256_gcm_seal_raw(const uint8_t key[Q4_AEAD_KEY_BYTES],
                           const uint8_t nonce[Q4_AEAD_NONCE_BYTES],
                           const uint8_t *aad,
                           size_t aad_len,
                           const uint8_t *pt,
                           size_t len,
                           uint8_t *ct,
                           uint8_t out_tag[Q4_AEAD_TAG_BYTES],
                           bool force_c11) {
    if (!key || !nonce || !out_tag) return Q4_AEAD_ERR_INVALID_ARG;
    if (aad_len > 0u && !aad) return Q4_AEAD_ERR_INVALID_ARG;
    if (len > 0u && (!pt || !ct)) return Q4_AEAD_ERR_INVALID_ARG;
    if ((uint64_t)len > Q4_AEAD_MAX_MSG_BYTES) return Q4_AEAD_ERR_OVERFLOW;

    bool use_aes = false, use_pmull = false;
    if (!force_c11) aead_probe_hw_caps(&use_aes, &use_pmull);

    uint8_t rk[15][16];
    uint8_t zero_blk[16];
    uint8_t h[16];
    memset(zero_blk, 0, sizeof(zero_blk));
    aes256_key_expand(key, rk);
    aes256_encrypt_block_dispatch(rk, zero_blk, h, use_aes);

    aes256_gcm_seal_expanded(rk, h, nonce, aad, aad_len, pt, len, ct, out_tag,
                             use_aes, use_pmull);

    q4_kv_aead_secure_zero(rk, sizeof(rk));
    q4_kv_aead_secure_zero(h, sizeof(h));
    return Q4_AEAD_OK;
}

int q4_aes256_gcm_open_raw(const uint8_t key[Q4_AEAD_KEY_BYTES],
                           const uint8_t nonce[Q4_AEAD_NONCE_BYTES],
                           const uint8_t *aad,
                           size_t aad_len,
                           const uint8_t *ct,
                           size_t len,
                           const uint8_t tag[Q4_AEAD_TAG_BYTES],
                           uint8_t *out_pt,
                           bool force_c11) {
    if (!key || !nonce || !tag) return Q4_AEAD_ERR_INVALID_ARG;
    if (aad_len > 0u && !aad) return Q4_AEAD_ERR_INVALID_ARG;
    if (len > 0u && (!ct || !out_pt)) return Q4_AEAD_ERR_INVALID_ARG;
    if ((uint64_t)len > Q4_AEAD_MAX_MSG_BYTES) return Q4_AEAD_ERR_OVERFLOW;

    bool use_aes = false, use_pmull = false;
    if (!force_c11) aead_probe_hw_caps(&use_aes, &use_pmull);

    uint8_t rk[15][16];
    uint8_t zero_blk[16];
    uint8_t h[16];
    memset(zero_blk, 0, sizeof(zero_blk));
    aes256_key_expand(key, rk);
    aes256_encrypt_block_dispatch(rk, zero_blk, h, use_aes);

    int rc = aes256_gcm_open_expanded(rk, h, nonce, aad, aad_len, ct, len, tag, out_pt,
                                      use_aes, use_pmull);

    q4_kv_aead_secure_zero(rk, sizeof(rk));
    q4_kv_aead_secure_zero(h, sizeof(h));
    return rc;
}

/* =========================================================================
 * 6. Ephemeral Session State & 0 ms Crypto-Shredding
 * ========================================================================= */

typedef struct aead_key_slab_s {
    uint8_t master_key[Q4_AEAD_KEY_BYTES];
    uint8_t rk[15][16];
    uint8_t ghash_h[16];
    uint8_t nonce_salt[4];
} aead_key_slab_t;

struct q4_kv_aead_session {
    aead_key_slab_t   *slab;          /* Page-aligned mlock()'d sensitive key material */
    size_t             slab_alloc_sz;
    bool               key_mlocked;
    bool               use_hw_aes;
    bool               use_hw_pmull;
    bool               hw_aes_avail;
    bool               hw_pmull_avail;
    bool               shredded;
    uint32_t           session_epoch;
    uint64_t           nonce_counter;
    uint64_t           seals;
    uint64_t           opens_ok;
    uint64_t           opens_auth_failed;
    uint64_t           bytes_sealed;
    uint64_t           bytes_opened;
    uint64_t           shred_elapsed_ns;
    _Atomic uint32_t   refcnt;
    _Atomic uint64_t   tmp_seq;
    pthread_mutex_t    mu;
};

#ifdef Q4_ENABLE_TEST_MOCKS
static _Atomic bool g_aead_mock_create_fail = false;
void q4_kv_aead_set_mock_create_fail(bool fail) {
    atomic_store_explicit(&g_aead_mock_create_fail, fail, memory_order_release);
}
#endif

static void aead_session_retain(q4_kv_aead_session_t *sess) {
    if (!sess) return;
    atomic_fetch_add_explicit(&sess->refcnt, 1u, memory_order_relaxed);
}

static void aead_session_release(q4_kv_aead_session_t *sess) {
    if (!sess) return;
    if (atomic_fetch_sub_explicit(&sess->refcnt, 1u, memory_order_acq_rel) == 1u) {
        (void)q4_kv_aead_session_shred(sess);
        pthread_mutex_destroy(&sess->mu);
        if (sess->slab) {
            q4_kv_aead_secure_zero(sess->slab, sess->slab_alloc_sz);
            free(sess->slab);
            sess->slab = NULL;
        }
        free(sess);
    }
}

static q4_kv_aead_session_t *aead_session_alloc_init(const uint8_t key_32[Q4_AEAD_KEY_BYTES],
                                                     const uint8_t salt_4[4],
                                                     uint32_t epoch,
                                                     bool force_c11) {
    q4_kv_aead_session_t *sess = (q4_kv_aead_session_t *)calloc(1u, sizeof(*sess));
    if (!sess) return NULL;

    long pg = sysconf(_SC_PAGESIZE);
    size_t page_sz = (pg > 0 && (pg & (pg - 1)) == 0) ? (size_t)pg : 4096u;
    size_t alloc_sz = (sizeof(aead_key_slab_t) + page_sz - 1u) & ~(page_sz - 1u);

    void *mem = NULL;
    if (posix_memalign(&mem, page_sz, alloc_sz) != 0 || !mem) {
        free(sess);
        return NULL;
    }
    memset(mem, 0, alloc_sz);
    sess->slab          = (aead_key_slab_t *)mem;
    sess->slab_alloc_sz = alloc_sz;

#if defined(MADV_DONTDUMP)
    (void)madvise(sess->slab, sess->slab_alloc_sz, MADV_DONTDUMP);
#endif
    if (mlock(sess->slab, sess->slab_alloc_sz) == 0) {
        sess->key_mlocked = true;
    }

    if (pthread_mutex_init(&sess->mu, NULL) != 0) {
        q4_kv_aead_secure_zero(sess->slab, sess->slab_alloc_sz);
        if (sess->key_mlocked) (void)munlock(sess->slab, sess->slab_alloc_sz);
        free(sess->slab);
        free(sess);
        return NULL;
    }

    aead_probe_hw_caps(&sess->hw_aes_avail, &sess->hw_pmull_avail);
    sess->use_hw_aes   = (!force_c11) && sess->hw_aes_avail;
    sess->use_hw_pmull = (!force_c11) && sess->hw_pmull_avail;

    memcpy(sess->slab->master_key, key_32, Q4_AEAD_KEY_BYTES);
    memcpy(sess->slab->nonce_salt, salt_4, 4u);
    aes256_key_expand(sess->slab->master_key, sess->slab->rk);

    uint8_t zero_blk[16];
    memset(zero_blk, 0, sizeof(zero_blk));
    aes256_encrypt_block_dispatch(sess->slab->rk, zero_blk, sess->slab->ghash_h, sess->use_hw_aes);

    sess->session_epoch = (epoch != 0u) ? epoch : 1u;
    sess->nonce_counter = 1ULL;
    sess->shredded      = false;
    atomic_init(&sess->refcnt, 1u);
    atomic_init(&sess->tmp_seq, 0ULL);
    return sess;
}

q4_kv_aead_session_t *q4_kv_aead_session_create(void) {
#ifdef Q4_ENABLE_TEST_MOCKS
    if (atomic_load_explicit(&g_aead_mock_create_fail, memory_order_acquire)) {
        return NULL;
    }
#endif
    uint8_t rnd[Q4_AEAD_KEY_BYTES + 8u];
    if (q4_kv_aead_os_random(rnd, sizeof(rnd)) != Q4_AEAD_OK) {
        return NULL;
    }
    uint32_t epoch = aead_rd_le32(rnd + Q4_AEAD_KEY_BYTES + 4u);
    if (epoch == 0u) epoch = 0x51344145u;
    q4_kv_aead_session_t *sess = aead_session_alloc_init(rnd, rnd + Q4_AEAD_KEY_BYTES,
                                                         epoch, false);
    q4_kv_aead_secure_zero(rnd, sizeof(rnd));
    return sess;
}

q4_kv_aead_session_t *q4_kv_aead_session_create_with_key(const uint8_t key_32[Q4_AEAD_KEY_BYTES],
                                                         const uint8_t salt_4[4],
                                                         bool force_c11) {
    if (!key_32 || !salt_4) return NULL;
    uint32_t epoch = aead_rd_le32(salt_4) ^ 0xA55A5AA5u;
    if (epoch == 0u) epoch = 1u;
    return aead_session_alloc_init(key_32, salt_4, epoch, force_c11);
}

int q4_kv_aead_session_shred(q4_kv_aead_session_t *sess) {
    if (!sess) return Q4_AEAD_ERR_INVALID_ARG;
    pthread_mutex_lock(&sess->mu);
    if (!sess->shredded) {
        uint64_t t0 = aead_now_ns();
        if (sess->slab) {
            q4_kv_aead_secure_zero(sess->slab, sess->slab_alloc_sz);
            if (sess->key_mlocked) {
                (void)munlock(sess->slab, sess->slab_alloc_sz);
                sess->key_mlocked = false;
            }
        }
        sess->shredded      = true;
        sess->nonce_counter = Q4_AEAD_MAX_NONCE_COUNT;
        uint64_t t1 = aead_now_ns();
        sess->shred_elapsed_ns = (t1 >= t0) ? (t1 - t0) : 0ULL;
    }
    pthread_mutex_unlock(&sess->mu);
    return Q4_AEAD_OK;
}

void q4_kv_aead_session_destroy(q4_kv_aead_session_t *sess) {
    if (!sess) return;
    (void)q4_kv_aead_session_shred(sess);
    aead_session_release(sess);
}

bool q4_kv_aead_session_is_shredded(const q4_kv_aead_session_t *sess) {
    if (!sess) return true;
    q4_kv_aead_session_t *m = (q4_kv_aead_session_t *)sess;
    pthread_mutex_lock(&m->mu);
    bool sh = m->shredded;
    pthread_mutex_unlock(&m->mu);
    return sh;
}

void q4_kv_aead_session_get_stats(const q4_kv_aead_session_t *sess,
                                  q4_kv_aead_stats_t *out_stats) {
    if (!out_stats) return;
    memset(out_stats, 0, sizeof(*out_stats));
    if (!sess) return;
    q4_kv_aead_session_t *m = (q4_kv_aead_session_t *)sess;
    pthread_mutex_lock(&m->mu);
    out_stats->active_backend = (m->use_hw_aes && m->use_hw_pmull)
                              ? Q4_AEAD_BACKEND_ARMV8_CRYPT
                              : Q4_AEAD_BACKEND_C11_CT;
    out_stats->hw_aes_avail      = m->hw_aes_avail;
    out_stats->hw_pmull_avail    = m->hw_pmull_avail;
    out_stats->key_mlocked       = m->key_mlocked;
    out_stats->shredded          = m->shredded;
    out_stats->session_epoch     = m->session_epoch;
    out_stats->seals             = m->seals;
    out_stats->opens_ok          = m->opens_ok;
    out_stats->opens_auth_failed = m->opens_auth_failed;
    out_stats->bytes_sealed      = m->bytes_sealed;
    out_stats->bytes_opened      = m->bytes_opened;
    out_stats->nonce_counter     = m->nonce_counter;
    out_stats->shred_elapsed_ns  = m->shred_elapsed_ns;
    pthread_mutex_unlock(&m->mu);
}

/* =========================================================================
 * 7. Session Buffer, 4 KiB Page & At-Rest Q4AE File Envelope APIs
 * ========================================================================= */

int q4_kv_aead_seal_buf(q4_kv_aead_session_t *sess,
                        const uint8_t *aad,
                        size_t aad_len,
                        const uint8_t *pt,
                        size_t len,
                        uint8_t out_nonce[Q4_AEAD_NONCE_BYTES],
                        uint8_t *out_ct,
                        uint8_t out_tag[Q4_AEAD_TAG_BYTES]) {
    if (!sess || !out_nonce || !out_tag) return Q4_AEAD_ERR_INVALID_ARG;
    if (aad_len > 0u && !aad) return Q4_AEAD_ERR_INVALID_ARG;
    if (len > 0u && (!pt || !out_ct)) return Q4_AEAD_ERR_INVALID_ARG;
    if ((uint64_t)len > Q4_AEAD_MAX_MSG_BYTES) return Q4_AEAD_ERR_OVERFLOW;

    pthread_mutex_lock(&sess->mu);
    if (sess->shredded || !sess->slab) {
        pthread_mutex_unlock(&sess->mu);
        return Q4_AEAD_ERR_SHREDDED;
    }
    if (sess->nonce_counter >= Q4_AEAD_MAX_NONCE_COUNT) {
        pthread_mutex_unlock(&sess->mu);
        return Q4_AEAD_ERR_NONCE_LIMIT;
    }

    uint64_t ctr = sess->nonce_counter++;
    memcpy(out_nonce, sess->slab->nonce_salt, 4u);
    aead_wr_be64(out_nonce + 4, ctr);

    aes256_gcm_seal_expanded(sess->slab->rk, sess->slab->ghash_h,
                             out_nonce, aad, aad_len, pt, len, out_ct, out_tag,
                             sess->use_hw_aes, sess->use_hw_pmull);
    sess->seals++;
    sess->bytes_sealed += (uint64_t)len;
    pthread_mutex_unlock(&sess->mu);
    return Q4_AEAD_OK;
}

int q4_kv_aead_open_buf(q4_kv_aead_session_t *sess,
                        const uint8_t nonce[Q4_AEAD_NONCE_BYTES],
                        const uint8_t *aad,
                        size_t aad_len,
                        const uint8_t *ct,
                        size_t len,
                        const uint8_t tag[Q4_AEAD_TAG_BYTES],
                        uint8_t *out_pt) {
    if (!sess || !nonce || !tag) return Q4_AEAD_ERR_INVALID_ARG;
    if (aad_len > 0u && !aad) return Q4_AEAD_ERR_INVALID_ARG;
    if (len > 0u && (!ct || !out_pt)) return Q4_AEAD_ERR_INVALID_ARG;
    if ((uint64_t)len > Q4_AEAD_MAX_MSG_BYTES) return Q4_AEAD_ERR_OVERFLOW;

    pthread_mutex_lock(&sess->mu);
    if (sess->shredded || !sess->slab) {
        pthread_mutex_unlock(&sess->mu);
        if (out_pt && len > 0u) q4_kv_aead_secure_zero(out_pt, len);
        return Q4_AEAD_ERR_SHREDDED;
    }

    int rc = aes256_gcm_open_expanded(sess->slab->rk, sess->slab->ghash_h,
                                      nonce, aad, aad_len, ct, len, tag, out_pt,
                                      sess->use_hw_aes, sess->use_hw_pmull);
    if (rc == Q4_AEAD_OK) {
        sess->opens_ok++;
        sess->bytes_opened += (uint64_t)len;
    } else {
        sess->opens_auth_failed++;
    }
    pthread_mutex_unlock(&sess->mu);
    return rc;
}

static void aead_build_page4k_aad(uint16_t layer_slot,
                                  uint32_t page_id,
                                  uint64_t write_seq,
                                  uint64_t generation_id,
                                  uint8_t out_aad[28]) {
    out_aad[0] = 'Q'; out_aad[1] = '4'; out_aad[2] = 'P'; out_aad[3] = 'G';
    aead_wr_le16(out_aad + 4, layer_slot);
    aead_wr_le16(out_aad + 6, (uint16_t)Q4_AEAD_KIND_KV_PAGE);
    aead_wr_le32(out_aad + 8, page_id);
    aead_wr_le64(out_aad + 12, write_seq);
    aead_wr_le64(out_aad + 20, generation_id);
}

int q4_kv_aead_seal_page4k(q4_kv_aead_session_t *sess,
                           uint16_t layer_slot,
                           uint32_t page_id,
                           uint64_t write_seq,
                           uint64_t generation_id,
                           const uint8_t pt_4096[4096],
                           uint8_t out_nonce[Q4_AEAD_NONCE_BYTES],
                           uint8_t out_ct_4096[4096],
                           uint8_t out_tag[Q4_AEAD_TAG_BYTES]) {
    if (!sess || !pt_4096 || !out_nonce || !out_ct_4096 || !out_tag) {
        return Q4_AEAD_ERR_INVALID_ARG;
    }
    uint8_t aad[28];
    aead_build_page4k_aad(layer_slot, page_id, write_seq, generation_id, aad);
    return q4_kv_aead_seal_buf(sess, aad, sizeof(aad), pt_4096, 4096u,
                               out_nonce, out_ct_4096, out_tag);
}

int q4_kv_aead_open_page4k(q4_kv_aead_session_t *sess,
                           uint16_t layer_slot,
                           uint32_t page_id,
                           uint64_t write_seq,
                           uint64_t generation_id,
                           const uint8_t nonce[Q4_AEAD_NONCE_BYTES],
                           const uint8_t ct_4096[4096],
                           const uint8_t tag[Q4_AEAD_TAG_BYTES],
                           uint8_t out_pt_4096[4096]) {
    if (!sess || !nonce || !ct_4096 || !tag || !out_pt_4096) {
        return Q4_AEAD_ERR_INVALID_ARG;
    }
    uint8_t aad[28];
    aead_build_page4k_aad(layer_slot, page_id, write_seq, generation_id, aad);
    return q4_kv_aead_open_buf(sess, nonce, aad, sizeof(aad), ct_4096, 4096u,
                               tag, out_pt_4096);
}

static int aead_write_all(int fd, const uint8_t *buf, size_t len) {
    size_t done = 0u;
    while (done < len) {
        ssize_t w = write(fd, buf + done, len - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return Q4_AEAD_ERR_IO;
        }
        done += (size_t)w;
    }
    return Q4_AEAD_OK;
}

static int aead_read_all(int fd, uint8_t *buf, size_t len) {
    size_t done = 0u;
    while (done < len) {
        ssize_t r = read(fd, buf + done, len - done);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return Q4_AEAD_ERR_IO;
        }
        done += (size_t)r;
    }
    return Q4_AEAD_OK;
}

static void aead_fsync_parent_dir(const char *path) {
    const char *slash = strrchr(path, '/');
    char dir[512];
    if (!slash) {
        dir[0] = '.'; dir[1] = '\0';
    } else if (slash == path) {
        dir[0] = '/'; dir[1] = '\0';
    } else {
        size_t n = (size_t)(slash - path);
        if (n >= sizeof(dir)) return;
        memcpy(dir, path, n);
        dir[n] = '\0';
    }
    int dfd = open(dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd >= 0) {
        (void)fsync(dfd);
        close(dfd);
    }
}

static void aead_serialize_hdr(const q4_aead_file_hdr_t *h, uint8_t raw[64]) {
    aead_wr_le32(raw + 0,  h->magic);
    aead_wr_le16(raw + 4,  h->version);
    aead_wr_le16(raw + 6,  h->artifact_kind);
    aead_wr_le32(raw + 8,  h->flags);
    aead_wr_le32(raw + 12, h->aad_len);
    aead_wr_le64(raw + 16, h->generation_id);
    aead_wr_le64(raw + 24, h->plaintext_len);
    memcpy(raw + 32, h->nonce, 12u);
    aead_wr_le32(raw + 44, h->session_epoch);
    memcpy(raw + 48, h->tag, 16u);
}

static void aead_parse_hdr(const uint8_t raw[64], q4_aead_file_hdr_t *h) {
    h->magic         = aead_rd_le32(raw + 0);
    h->version       = aead_rd_le16(raw + 4);
    h->artifact_kind = aead_rd_le16(raw + 6);
    h->flags         = aead_rd_le32(raw + 8);
    h->aad_len       = aead_rd_le32(raw + 12);
    h->generation_id = aead_rd_le64(raw + 16);
    h->plaintext_len = aead_rd_le64(raw + 24);
    memcpy(h->nonce, raw + 32, 12u);
    h->session_epoch = aead_rd_le32(raw + 44);
    memcpy(h->tag, raw + 48, 16u);
}

int q4_kv_aead_seal_file_atomic(q4_kv_aead_session_t *sess,
                                const char *dst_path,
                                q4_aead_artifact_kind_t kind,
                                uint64_t generation_id,
                                const uint8_t *aad,
                                size_t aad_len,
                                const uint8_t *pt,
                                size_t pt_len,
                                uint64_t *out_file_bytes_opt) {
    if (out_file_bytes_opt) *out_file_bytes_opt = 0ULL;
    if (!sess || !dst_path || !dst_path[0]) return Q4_AEAD_ERR_INVALID_ARG;
    if (aad_len > Q4_AEAD_MAX_AAD_BYTES) return Q4_AEAD_ERR_INVALID_ARG;
    if (aad_len > 0u && !aad) return Q4_AEAD_ERR_INVALID_ARG;
    if (pt_len > 0u && !pt) return Q4_AEAD_ERR_INVALID_ARG;
    if ((uint64_t)pt_len > Q4_AEAD_MAX_MSG_BYTES) return Q4_AEAD_ERR_OVERFLOW;

    /* Reject symlink destination before doing any work */
    struct stat dst_st;
    if (lstat(dst_path, &dst_st) == 0 && S_ISLNK(dst_st.st_mode)) {
        return Q4_AEAD_ERR_IO;
    }

    /* Build combined AAD = header[0..47] || caller_aad */
    const size_t full_aad_len = 48u + aad_len;
    uint8_t *full_aad = (uint8_t *)malloc(full_aad_len);
    uint8_t *ct = (pt_len > 0u) ? (uint8_t *)malloc(pt_len) : NULL;
    if (!full_aad || (pt_len > 0u && !ct)) {
        free(full_aad);
        free(ct);
        return Q4_AEAD_ERR_OOM;
    }

    q4_aead_file_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic         = Q4_AEAD_FILE_MAGIC;
    hdr.version       = Q4_AEAD_FILE_VERSION;
    hdr.artifact_kind = (uint16_t)kind;
    hdr.flags         = 0u;
    hdr.aad_len       = (uint32_t)aad_len;
    hdr.generation_id = generation_id;
    hdr.plaintext_len = (uint64_t)pt_len;

    pthread_mutex_lock(&sess->mu);
    if (sess->shredded || !sess->slab) {
        pthread_mutex_unlock(&sess->mu);
        free(full_aad);
        free(ct);
        return Q4_AEAD_ERR_SHREDDED;
    }
    if (sess->nonce_counter >= Q4_AEAD_MAX_NONCE_COUNT) {
        pthread_mutex_unlock(&sess->mu);
        free(full_aad);
        free(ct);
        return Q4_AEAD_ERR_NONCE_LIMIT;
    }
    uint64_t ctr = sess->nonce_counter++;
    memcpy(hdr.nonce, sess->slab->nonce_salt, 4u);
    aead_wr_be64(hdr.nonce + 4, ctr);
    hdr.session_epoch = sess->session_epoch;

    uint8_t raw_hdr[64];
    aead_serialize_hdr(&hdr, raw_hdr);
    memcpy(full_aad, raw_hdr, 48u);
    if (aad_len > 0u) memcpy(full_aad + 48u, aad, aad_len);

    aes256_gcm_seal_expanded(sess->slab->rk, sess->slab->ghash_h,
                             hdr.nonce, full_aad, full_aad_len,
                             pt, pt_len, ct, hdr.tag,
                             sess->use_hw_aes, sess->use_hw_pmull);
    sess->seals++;
    sess->bytes_sealed += (uint64_t)pt_len;
    pthread_mutex_unlock(&sess->mu);

    aead_serialize_hdr(&hdr, raw_hdr);
    free(full_aad);

    char tmp_path[768];
    uint64_t seq = atomic_fetch_add_explicit(&sess->tmp_seq, 1ULL, memory_order_relaxed) + 1ULL;
    int pn = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d.%llu",
                      dst_path, (int)getpid(), (unsigned long long)seq);
    if (pn <= 0 || (size_t)pn >= sizeof(tmp_path)) {
        free(ct);
        return Q4_AEAD_ERR_INVALID_ARG;
    }

    int fd = open(tmp_path, O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
        free(ct);
        return Q4_AEAD_ERR_IO;
    }

    int rc = aead_write_all(fd, raw_hdr, sizeof(raw_hdr));
    if (rc == Q4_AEAD_OK && pt_len > 0u) {
        rc = aead_write_all(fd, ct, pt_len);
    }
    if (rc == Q4_AEAD_OK && fsync(fd) != 0) {
        rc = Q4_AEAD_ERR_IO;
    }
    if (close(fd) != 0 && rc == Q4_AEAD_OK) {
        rc = Q4_AEAD_ERR_IO;
    }
    free(ct);

    if (rc != Q4_AEAD_OK) {
        (void)unlink(tmp_path);
        return rc;
    }

    /* Re-verify destination is not a symlink right before rename */
    if (lstat(dst_path, &dst_st) == 0 && S_ISLNK(dst_st.st_mode)) {
        (void)unlink(tmp_path);
        return Q4_AEAD_ERR_IO;
    }
    if (rename(tmp_path, dst_path) != 0) {
        (void)unlink(tmp_path);
        return Q4_AEAD_ERR_IO;
    }
    aead_fsync_parent_dir(dst_path);

    if (out_file_bytes_opt) {
        *out_file_bytes_opt = (uint64_t)Q4_AEAD_FILE_HDR_BYTES + (uint64_t)pt_len;
    }
    return Q4_AEAD_OK;
}

int q4_kv_aead_open_file_verified(q4_kv_aead_session_t *sess,
                                  const char *src_path,
                                  q4_aead_artifact_kind_t expected_kind,
                                  uint64_t expected_generation_id,
                                  const uint8_t *expected_aad,
                                  size_t expected_aad_len,
                                  uint8_t **out_pt,
                                  size_t *out_pt_len) {
    if (out_pt) *out_pt = NULL;
    if (out_pt_len) *out_pt_len = 0u;
    if (!sess || !src_path || !src_path[0] || !out_pt || !out_pt_len) {
        return Q4_AEAD_ERR_INVALID_ARG;
    }
    if (expected_aad_len > Q4_AEAD_MAX_AAD_BYTES) return Q4_AEAD_ERR_INVALID_ARG;
    if (expected_aad_len > 0u && !expected_aad) return Q4_AEAD_ERR_INVALID_ARG;

    if (q4_kv_aead_session_is_shredded(sess)) {
        return Q4_AEAD_ERR_SHREDDED;
    }

    int fd = open(src_path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return Q4_AEAD_ERR_IO;

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < (off_t)Q4_AEAD_FILE_HDR_BYTES) {
        close(fd);
        return Q4_AEAD_ERR_FORMAT;
    }
    {
        int fl = fcntl(fd, F_GETFL);
        if (fl < 0 || fcntl(fd, F_SETFL, fl & ~O_NONBLOCK) != 0) {
            close(fd);
            return Q4_AEAD_ERR_IO;
        }
    }
    const uint64_t file_size = (uint64_t)st.st_size;

    uint8_t raw_hdr[64];
    if (aead_read_all(fd, raw_hdr, sizeof(raw_hdr)) != Q4_AEAD_OK) {
        close(fd);
        return Q4_AEAD_ERR_IO;
    }

    q4_aead_file_hdr_t hdr;
    aead_parse_hdr(raw_hdr, &hdr);
    if (hdr.magic != Q4_AEAD_FILE_MAGIC ||
        hdr.version != Q4_AEAD_FILE_VERSION ||
        hdr.flags != 0u ||
        hdr.artifact_kind != (uint16_t)expected_kind ||
        hdr.generation_id != expected_generation_id ||
        hdr.aad_len != (uint32_t)expected_aad_len ||
        hdr.plaintext_len > Q4_AEAD_MAX_MSG_BYTES) {
        close(fd);
        return Q4_AEAD_ERR_FORMAT;
    }
    if (hdr.plaintext_len > UINT64_MAX - (uint64_t)Q4_AEAD_FILE_HDR_BYTES ||
        file_size != (uint64_t)Q4_AEAD_FILE_HDR_BYTES + hdr.plaintext_len) {
        close(fd);
        return Q4_AEAD_ERR_FORMAT;
    }
    /* Fast-reject shredded session or mismatched session_epoch before allocating payload */
    pthread_mutex_lock(&sess->mu);
    if (sess->shredded || !sess->slab) {
        pthread_mutex_unlock(&sess->mu);
        close(fd);
        return Q4_AEAD_ERR_SHREDDED;
    }
    if (hdr.session_epoch != sess->session_epoch) {
        sess->opens_auth_failed++;
        pthread_mutex_unlock(&sess->mu);
        close(fd);
        return Q4_AEAD_ERR_AUTH_FAILED;
    }
    pthread_mutex_unlock(&sess->mu);
#if SIZE_MAX < UINT64_MAX
    if (hdr.plaintext_len > (uint64_t)SIZE_MAX) {
        close(fd);
        return Q4_AEAD_ERR_OVERFLOW;
    }
#endif

    const size_t pt_len = (size_t)hdr.plaintext_len;
    const size_t full_aad_len = 48u + expected_aad_len;
    uint8_t *full_aad = (uint8_t *)malloc(full_aad_len);
    uint8_t *ct = (pt_len > 0u) ? (uint8_t *)malloc(pt_len) : NULL;
    uint8_t *pt = (uint8_t *)malloc(pt_len > 0u ? pt_len : 1u);
    if (!full_aad || !pt || (pt_len > 0u && !ct)) {
        close(fd);
        free(full_aad);
        free(ct);
        free(pt);
        return Q4_AEAD_ERR_OOM;
    }

    if (pt_len > 0u) {
        int rrc = aead_read_all(fd, ct, pt_len);
        if (rrc != Q4_AEAD_OK) {
            close(fd);
            free(full_aad);
            free(ct);
            free(pt);
            return rrc;
        }
    }
    close(fd);

    memcpy(full_aad, raw_hdr, 48u);
    if (expected_aad_len > 0u) memcpy(full_aad + 48u, expected_aad, expected_aad_len);

    int orc = q4_kv_aead_open_buf(sess, hdr.nonce, full_aad, full_aad_len,
                                  ct, pt_len, hdr.tag, pt);
    free(full_aad);
    free(ct);
    if (orc != Q4_AEAD_OK) {
        q4_kv_aead_secure_zero(pt, pt_len > 0u ? pt_len : 1u);
        free(pt);
        return orc;
    }

    *out_pt     = pt;
    *out_pt_len = pt_len;
    return Q4_AEAD_OK;
}

/* =========================================================================
 * 8. Refcounted Thread-Safe Shared AEAD Box (Engine <-> HTTP <-> Disk)
 * ========================================================================= */

struct q4_kv_aead_box {
    pthread_mutex_t       mu;
    _Atomic uint32_t      refcnt;
    q4_kv_aead_session_t *sess;
    bool                  enabled;
    uint64_t              shred_events;
    uint64_t              last_shred_ns;
    char                  last_shred_reason[32];
    uint64_t              sealed_files;
    uint64_t              opened_files;
    uint64_t              shred_rejected_opens;
    uint64_t              sealed_pages;
    uint64_t              opened_pages;
};

static void aead_box_sanitize_reason(const char *raw, char out[32]) {
    size_t j = 0u;
    if (raw && raw[0]) {
        for (size_t i = 0u; raw[i] && j + 1u < 32u; ++i) {
            unsigned char c = (unsigned char)raw[i];
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                (c >= '0' && c <= '9') || c == '_' || c == '-') {
                out[j++] = (char)c;
            } else {
                out[j++] = '_';
            }
        }
    }
    if (j == 0u) {
        memcpy(out, "manual", 7u);
    } else {
        out[j] = '\0';
    }
}

q4_kv_aead_box_t *q4_kv_aead_box_create(bool enabled) {
    q4_kv_aead_box_t *box = (q4_kv_aead_box_t *)calloc(1u, sizeof(*box));
    if (!box) return NULL;
    if (pthread_mutex_init(&box->mu, NULL) != 0) {
        free(box);
        return NULL;
    }
    atomic_init(&box->refcnt, 1u);
    box->enabled = enabled;
    memcpy(box->last_shred_reason, "none", 5u);
    if (enabled) {
        box->sess = q4_kv_aead_session_create();
        if (!box->sess) {
            pthread_mutex_destroy(&box->mu);
            free(box);
            return NULL;
        }
    }
    return box;
}

q4_kv_aead_box_t *q4_kv_aead_box_retain(q4_kv_aead_box_t *box) {
    if (!box) return NULL;
    atomic_fetch_add_explicit(&box->refcnt, 1u, memory_order_relaxed);
    return box;
}

void q4_kv_aead_box_release(q4_kv_aead_box_t *box) {
    if (!box) return;
    if (atomic_fetch_sub_explicit(&box->refcnt, 1u, memory_order_acq_rel) == 1u) {
        pthread_mutex_lock(&box->mu);
        q4_kv_aead_session_t *s = box->sess;
        box->sess = NULL;
        pthread_mutex_unlock(&box->mu);
        if (s) {
            (void)q4_kv_aead_session_shred(s);
            aead_session_release(s);
        }
        pthread_mutex_destroy(&box->mu);
        free(box);
    }
}

int q4_kv_aead_box_set_enabled(q4_kv_aead_box_t *box, bool enabled) {
    if (!box) return Q4_AEAD_ERR_INVALID_ARG;
    q4_kv_aead_session_t *to_release = NULL;
    int rc = Q4_AEAD_OK;
    pthread_mutex_lock(&box->mu);
    box->enabled = enabled;
    if (enabled) {
        if (!box->sess || q4_kv_aead_session_is_shredded(box->sess)) {
            q4_kv_aead_session_t *fresh = q4_kv_aead_session_create();
            if (!fresh) {
                rc = Q4_AEAD_ERR_ENTROPY;
            } else {
                to_release = box->sess;
                box->sess  = fresh;
            }
        }
    } else if (box->sess) {
        (void)q4_kv_aead_session_shred(box->sess);
        to_release = box->sess;
        box->sess  = NULL;
    }
    pthread_mutex_unlock(&box->mu);
    if (to_release) aead_session_release(to_release);
    return rc;
}

bool q4_kv_aead_box_is_enabled(const q4_kv_aead_box_t *box) {
    if (!box) return false;
    q4_kv_aead_box_t *m = (q4_kv_aead_box_t *)box;
    pthread_mutex_lock(&m->mu);
    bool en = m->enabled;
    pthread_mutex_unlock(&m->mu);
    return en;
}

bool q4_kv_aead_box_is_active(const q4_kv_aead_box_t *box) {
    if (!box) return false;
    q4_kv_aead_box_t *m = (q4_kv_aead_box_t *)box;
    pthread_mutex_lock(&m->mu);
    bool active = m->enabled && m->sess != NULL && !q4_kv_aead_session_is_shredded(m->sess);
    pthread_mutex_unlock(&m->mu);
    return active;
}

int q4_kv_aead_box_shred(q4_kv_aead_box_t *box,
                         const char *reason,
                         bool rearm_fresh_session,
                         uint64_t *out_elapsed_ns_opt,
                         bool *out_did_shred_opt,
                         uint64_t *out_total_events_opt) {
    if (out_elapsed_ns_opt)   *out_elapsed_ns_opt   = 0ULL;
    if (out_did_shred_opt)    *out_did_shred_opt    = false;
    if (out_total_events_opt) *out_total_events_opt = 0ULL;
    if (!box) return Q4_AEAD_ERR_INVALID_ARG;

    char clean_reason[32];
    aead_box_sanitize_reason(reason, clean_reason);

    q4_kv_aead_session_t *to_release = NULL;
    uint64_t elapsed_ns   = 0ULL;
    bool     did_shred    = false;
    uint64_t total_events = 0ULL;
    int      rc           = Q4_AEAD_OK;

    pthread_mutex_lock(&box->mu);
    if (box->sess) {
        if (!q4_kv_aead_session_is_shredded(box->sess)) {
            int src = q4_kv_aead_session_shred(box->sess);
            q4_kv_aead_stats_t ast;
            q4_kv_aead_session_get_stats(box->sess, &ast);
            elapsed_ns = ast.shred_elapsed_ns;
            box->shred_events++;
            box->last_shred_ns = elapsed_ns;
            memcpy(box->last_shred_reason, clean_reason, sizeof(clean_reason));
            did_shred = true;
            if (src != Q4_AEAD_OK) rc = src;
        } else {
            elapsed_ns = box->last_shred_ns;
        }
        if (rearm_fresh_session && box->enabled) {
            to_release = box->sess;
            box->sess  = q4_kv_aead_session_create();
            if (!box->sess) {
                rc = Q4_AEAD_ERR_ENTROPY;
            }
        }
    } else if (rearm_fresh_session && box->enabled) {
        box->sess = q4_kv_aead_session_create();
        if (!box->sess) {
            rc = Q4_AEAD_ERR_ENTROPY;
        }
    }
    total_events = box->shred_events;
    pthread_mutex_unlock(&box->mu);

    if (to_release) aead_session_release(to_release);
    if (out_elapsed_ns_opt)   *out_elapsed_ns_opt   = elapsed_ns;
    if (out_did_shred_opt)    *out_did_shred_opt    = did_shred;
    if (out_total_events_opt) *out_total_events_opt = total_events;
    return rc;
}

void q4_kv_aead_box_get_snapshot(const q4_kv_aead_box_t *box,
                                 q4_kv_aead_box_snapshot_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->backend   = q4_kv_aead_default_backend();
    out->hw_crypto = q4_kv_aead_hw_crypto_available();
    out->shredded  = true;
    memcpy(out->last_shred_reason, "none", 5u);
    if (!box) return;

    q4_kv_aead_box_t *m = (q4_kv_aead_box_t *)box;
    pthread_mutex_lock(&m->mu);
    out->enabled              = m->enabled;
    out->shred_events         = m->shred_events;
    out->last_shred_ns        = m->last_shred_ns;
    memcpy(out->last_shred_reason, m->last_shred_reason, sizeof(out->last_shred_reason));
    out->sealed_files         = m->sealed_files;
    out->opened_files         = m->opened_files;
    out->shred_rejected_opens = m->shred_rejected_opens;
    out->sealed_pages         = m->sealed_pages;
    out->opened_pages         = m->opened_pages;
    if (m->sess) {
        q4_kv_aead_stats_t ast;
        q4_kv_aead_session_get_stats(m->sess, &ast);
        out->shredded      = ast.shredded;
        out->session_epoch = ast.session_epoch;
        out->backend       = ast.active_backend;
    } else {
        out->shredded = true;
    }
    pthread_mutex_unlock(&m->mu);
}

q4_kv_aead_session_t *q4_kv_aead_box_peek_session(q4_kv_aead_box_t *box) {
    if (!box) return NULL;
    pthread_mutex_lock(&box->mu);
    q4_kv_aead_session_t *s = box->sess;
    pthread_mutex_unlock(&box->mu);
    return s;
}

int q4_kv_aead_box_seal_file_atomic(q4_kv_aead_box_t *box,
                                    const char *dst_path,
                                    uint16_t artifact_kind,
                                    uint64_t generation_id,
                                    const uint8_t *aad,
                                    size_t aad_len,
                                    const uint8_t *pt,
                                    size_t pt_len,
                                    uint64_t *out_file_bytes_opt) {
    if (out_file_bytes_opt) *out_file_bytes_opt = 0ULL;
    if (!box) return Q4_AEAD_ERR_INVALID_ARG;

    pthread_mutex_lock(&box->mu);
    if (!box->enabled || !box->sess) {
        pthread_mutex_unlock(&box->mu);
        return Q4_AEAD_ERR_SHREDDED;
    }
    q4_kv_aead_session_t *s = box->sess;
    aead_session_retain(s);
    pthread_mutex_unlock(&box->mu);

    int rc = q4_kv_aead_seal_file_atomic(s, dst_path,
                                         (q4_aead_artifact_kind_t)artifact_kind,
                                         generation_id, aad, aad_len,
                                         pt, pt_len, out_file_bytes_opt);
    aead_session_release(s);
    if (rc == Q4_AEAD_OK) {
        pthread_mutex_lock(&box->mu);
        box->sealed_files++;
        pthread_mutex_unlock(&box->mu);
    }
    return rc;
}

int q4_kv_aead_box_open_file_verified(q4_kv_aead_box_t *box,
                                      const char *src_path,
                                      uint16_t expected_kind,
                                      uint64_t expected_generation_id,
                                      const uint8_t *expected_aad,
                                      size_t expected_aad_len,
                                      uint8_t **out_pt,
                                      size_t *out_pt_len) {
    if (out_pt) *out_pt = NULL;
    if (out_pt_len) *out_pt_len = 0u;
    if (!box) return Q4_AEAD_ERR_INVALID_ARG;

    pthread_mutex_lock(&box->mu);
    if (!box->sess) {
        box->shred_rejected_opens++;
        pthread_mutex_unlock(&box->mu);
        return Q4_AEAD_ERR_SHREDDED;
    }
    q4_kv_aead_session_t *s = box->sess;
    aead_session_retain(s);
    pthread_mutex_unlock(&box->mu);

    int rc = q4_kv_aead_open_file_verified(s, src_path,
                                           (q4_aead_artifact_kind_t)expected_kind,
                                           expected_generation_id,
                                           expected_aad, expected_aad_len,
                                           out_pt, out_pt_len);
    aead_session_release(s);
    pthread_mutex_lock(&box->mu);
    if (rc == Q4_AEAD_OK) {
        box->opened_files++;
    } else if (rc == Q4_AEAD_ERR_SHREDDED || rc == Q4_AEAD_ERR_AUTH_FAILED) {
        box->shred_rejected_opens++;
    }
    pthread_mutex_unlock(&box->mu);
    return rc;
}

int q4_kv_aead_box_seal_buf(q4_kv_aead_box_t *box,
                            const uint8_t *aad,
                            size_t aad_len,
                            const uint8_t *pt,
                            size_t len,
                            uint8_t out_nonce[Q4_AEAD_NONCE_BYTES],
                            uint8_t *out_ct,
                            uint8_t out_tag[Q4_AEAD_TAG_BYTES],
                            uint32_t *out_epoch_opt) {
    if (out_epoch_opt) *out_epoch_opt = 0u;
    if (!box) return Q4_AEAD_ERR_INVALID_ARG;

    pthread_mutex_lock(&box->mu);
    if (!box->enabled || !box->sess) {
        pthread_mutex_unlock(&box->mu);
        return Q4_AEAD_ERR_SHREDDED;
    }
    q4_kv_aead_session_t *s = box->sess;
    aead_session_retain(s);
    pthread_mutex_unlock(&box->mu);

    q4_kv_aead_stats_t ast;
    q4_kv_aead_session_get_stats(s, &ast);
    int rc = q4_kv_aead_seal_buf(s, aad, aad_len, pt, len, out_nonce, out_ct, out_tag);
    aead_session_release(s);
    if (rc == Q4_AEAD_OK) {
        if (out_epoch_opt) *out_epoch_opt = ast.session_epoch;
        pthread_mutex_lock(&box->mu);
        box->sealed_pages++;
        pthread_mutex_unlock(&box->mu);
    }
    return rc;
}

int q4_kv_aead_box_open_buf(q4_kv_aead_box_t *box,
                            uint32_t expected_epoch,
                            const uint8_t nonce[Q4_AEAD_NONCE_BYTES],
                            const uint8_t *aad,
                            size_t aad_len,
                            const uint8_t *ct,
                            size_t len,
                            const uint8_t tag[Q4_AEAD_TAG_BYTES],
                            uint8_t *out_pt) {
    if (!box) return Q4_AEAD_ERR_INVALID_ARG;

    pthread_mutex_lock(&box->mu);
    if (!box->sess) {
        box->shred_rejected_opens++;
        pthread_mutex_unlock(&box->mu);
        if (out_pt && len > 0u) q4_kv_aead_secure_zero(out_pt, len);
        return Q4_AEAD_ERR_SHREDDED;
    }
    q4_kv_aead_session_t *s = box->sess;
    aead_session_retain(s);
    pthread_mutex_unlock(&box->mu);

    q4_kv_aead_stats_t ast;
    q4_kv_aead_session_get_stats(s, &ast);
    int rc;
    if (ast.shredded) {
        if (out_pt && len > 0u) q4_kv_aead_secure_zero(out_pt, len);
        rc = Q4_AEAD_ERR_SHREDDED;
    } else if (expected_epoch != 0u && ast.session_epoch != expected_epoch) {
        if (out_pt && len > 0u) q4_kv_aead_secure_zero(out_pt, len);
        rc = Q4_AEAD_ERR_AUTH_FAILED;
    } else {
        rc = q4_kv_aead_open_buf(s, nonce, aad, aad_len, ct, len, tag, out_pt);
    }
    aead_session_release(s);
    pthread_mutex_lock(&box->mu);
    if (rc == Q4_AEAD_OK) {
        box->opened_pages++;
    } else if (rc == Q4_AEAD_ERR_SHREDDED || rc == Q4_AEAD_ERR_AUTH_FAILED) {
        box->shred_rejected_opens++;
    }
    pthread_mutex_unlock(&box->mu);
    return rc;
}
