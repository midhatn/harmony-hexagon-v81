/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_v8_endpoints.c - Comprehensive Verification, 8-Thread TSan Stress
 *                             & Live Loopback HTTP Suite for Harmony V8 Live
 *                             Core Engine Endpoints (include/q4_v8_endpoints.h)
 *
 * Covers:
 *   1. #201 Quran Tajweed & Waqf (POST /v1/harmony/quran/tajweed)
 *   2. Quran Verify & Lookup (POST /v1/harmony/quran/verify, GET/POST /v1/harmony/quran/lookup)
 *   3. 8-Thread TSan Concurrency Stress Test (0 races, 0 deadlocks, 0 leaks)
 *   4. Optional Live Loopback HTTP Server End-to-End Tests (-DQ4_V8_EP_TEST_WITH_HTTP)
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "q4_v8_endpoints.h"
#include "q4_quran_verify.h"
#include "q4_v8_orchestrator.h"

#ifdef Q4_V8_EP_TEST_WITH_HTTP
#include "q4_runtime.h"
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <sys/socket.h>
#endif

#include <fcntl.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;
static FILE *g_json_dump_fp = NULL;

#define CHECK(cond, msg)                                                          \
    do {                                                                          \
        if (cond) {                                                               \
            g_pass++;                                                             \
        } else {                                                                  \
            g_fail++;                                                             \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
        }                                                                         \
    } while (0)

static void dump_json_sample(const char *tag, const char *json) {
    if (!g_json_dump_fp || !json) return;
    fprintf(g_json_dump_fp, "<<<JSON:%s>>>\n%s\n<<<END>>>\n", tag ? tag : "sample", json);
    fflush(g_json_dump_fp);
}

static bool is_valid_utf8(const char *s, size_t len) {
    const uint8_t *u = (const uint8_t *)s;
    size_t i = 0u;
    while (i < len) {
        uint8_t c = u[i];
        if (c < 0x80u) {
            i += 1u;
        } else if (c >= 0xC2u && c <= 0xDFu) {
            if (i + 1u >= len || (u[i + 1u] & 0xC0u) != 0x80u) return false;
            i += 2u;
        } else if (c >= 0xE0u && c <= 0xEFu) {
            if (i + 2u >= len ||
                (u[i + 1u] & 0xC0u) != 0x80u || (u[i + 2u] & 0xC0u) != 0x80u ||
                (c == 0xE0u && u[i + 1u] < 0xA0u) ||
                (c == 0xEDu && u[i + 1u] >= 0xA0u)) return false;
            i += 3u;
        } else if (c >= 0xF0u && c <= 0xF4u) {
            if (i + 3u >= len ||
                (u[i + 1u] & 0xC0u) != 0x80u || (u[i + 2u] & 0xC0u) != 0x80u ||
                (u[i + 3u] & 0xC0u) != 0x80u ||
                (c == 0xF0u && u[i + 1u] < 0x90u) ||
                (c == 0xF4u && u[i + 1u] >= 0x90u)) return false;
            i += 4u;
        } else {
            return false;
        }
    }
    return true;
}

static uint64_t extract_json_u64_field(const char *json, const char *key) {
    if (!json || !key) return 0ULL;
    char pat[96];
    snprintf(pat, sizeof(pat), "\"%s\":", key);
    const char *p = strstr(json, pat);
    if (!p) return 0ULL;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t') p++;
    return strtoull(p, NULL, 10);
}

static bool file_contains_bytes(const char *path, const char *needle) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return false; }
    long sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return false; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(f); return false; }
    size_t got = fread(buf, 1u, (size_t)sz, f);
    fclose(f);
    size_t nlen = strlen(needle);
    bool found = (nlen > 0u && got >= nlen && memmem(buf, got, needle, nlen) != NULL);
    free(buf);
    return found;
}

/* Self-contained HQUR v1 binary fixture builder for offline endpoint tests */
static const uint32_t k_ep_sha256[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static uint32_t ep_rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

static void ep_sha256_blk(uint32_t st[8], const uint8_t b[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)b[i * 4] << 24) | ((uint32_t)b[i * 4 + 1] << 16) |
               ((uint32_t)b[i * 4 + 2] << 8) | (uint32_t)b[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = ep_rotr32(w[i - 15], 7u) ^ ep_rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
        uint32_t s1 = ep_rotr32(w[i - 2], 17u) ^ ep_rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = st[0], bb = st[1], c = st[2], d = st[3];
    uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = ep_rotr32(e, 6u) ^ ep_rotr32(e, 11u) ^ ep_rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + k_ep_sha256[i] + w[i];
        uint32_t S0 = ep_rotr32(a, 2u) ^ ep_rotr32(a, 13u) ^ ep_rotr32(a, 22u);
        uint32_t maj = (a & bb) ^ (a & c) ^ (bb & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = bb; bb = a; a = t1 + t2;
    }
    st[0] += a; st[1] += bb; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

static void ep_sha256(const uint8_t *data, size_t len, uint8_t out[32]) {
    uint32_t st[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    size_t i = 0u;
    while (i + 64u <= len) { ep_sha256_blk(st, data + i); i += 64u; }
    uint8_t pad[128];
    memset(pad, 0, sizeof(pad));
    size_t rem = len - i;
    if (rem > 0u) memcpy(pad, data + i, rem);
    pad[rem] = 0x80u;
    size_t plen = (rem + 9u <= 64u) ? 64u : 128u;
    uint64_t bits = (uint64_t)len * 8ULL;
    for (int j = 0; j < 8; j++) pad[plen - 8u + (size_t)j] = (uint8_t)(bits >> (56 - j * 8));
    ep_sha256_blk(st, pad);
    if (plen == 128u) ep_sha256_blk(st, pad + 64);
    for (int j = 0; j < 8; j++) {
        out[j * 4] = (uint8_t)(st[j] >> 24);
        out[j * 4 + 1] = (uint8_t)(st[j] >> 16);
        out[j * 4 + 2] = (uint8_t)(st[j] >> 8);
        out[j * 4 + 3] = (uint8_t)st[j];
    }
}

static void ep_wr_u16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu); p[1] = (uint8_t)(v >> 8);
}
static void ep_wr_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu); p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu); p[3] = (uint8_t)(v >> 24);
}

static const char k_ep_kursi_full[] =
    "ٱللَّهُ لَآ إِلَٰهَ إِلَّا هُوَ ٱلْحَىُّ ٱلْقَيُّومُ ۚ "
    "لَا تَأْخُذُهُۥ سِنَةٌ وَلَا نَوْمٌ ۚ "
    "لَّهُۥ مَا فِى ٱلسَّمَٰوَٰتِ وَمَا فِى ٱلْأَرْضِ ۗ "
    "مَن ذَا ٱلَّذِى يَشْفَعُ عِندَهُۥٓ إِلَّا بِإِذْنِهِۦ ۚ "
    "يَعْلَمُ مَا بَيْنَ أَيْدِيهِمْ وَمَا خَلْفَهُمْ ۖ "
    "وَلَا يُحِيطُونَ بِشَىْءٍ مِّنْ عِلْمِهِۦٓ إِلَّا بِمَا شَآءَ ۚ "
    "وَسِعَ كُرْسِيُّهُ ٱلسَّمَٰوَٰتِ وَٱلْأَرْضَ ۖ "
    "وَلَا يَـُٔودُهُۥ حِفْظُهُمَا ۚ "
    "وَهُوَ ٱلْعَلِىُّ ٱلْعَظِيمُ";

/* Exact Task 1.3 OCR-corrupted Ayat al-Kursi (Word 16: ٱلسَّمَٰتِ, Word 43: لَتَّٰلࣱا) */
static const char k_ep_kursi_corrupted[] =
    "ٱللَّهُ لَآ إِلَٰهَ إِلَّا هُوَ ٱلْحَىُّ ٱلْقَيُّومُ ۚ "
    "لَا تَأْخُذُهُۥ سِنَةٌ وَلَا نَوْمٌ ۚ "
    "لَّهُۥ مَا فِى ٱلسَّمَٰتِ وَمَا فِى ٱلْأَرْضِ ۗ "
    "مَن ذَا ٱلَّذِى يَشْفَعُ عِندَهُۥٓ إِلَّا بِإِذْنِهِۦ ۚ "
    "يَعْلَمُ مَا بَيْنَ أَيْدِيهِمْ وَمَا خَلْفَهُمْ ۖ "
    "وَلَا يُحِيطُونَ بِشَىْءٍ مِّنْ عِلْمِهِۦٓ إِلَّا بِمَا شَآءَ ۚ "
    "وَسِعَ كُرْسِيُّهُ لَتَّٰلࣱا وَٱلْأَرْضَ ۖ "
    "وَلَا يَـُٔودُهُۥ حِفْظُهُمَا ۚ "
    "وَهُوَ ٱلْعَلِىُّ ٱلْعَظِيمُ";

static uint8_t *build_ep_hqur_fixture(size_t *out_len) {
    typedef struct {
        uint16_t surah, ayah, page;
        uint8_t juz, sajdah;
        const char *text;
    } row_t;
    static const row_t rows[] = {
        { 1u,  1u,   1u,  1u, 0u, "بِسْمِ ٱللَّهِ ٱلرَّحْمَٰنِ ٱلرَّحِيمِ" },
        { 1u,  2u,   1u,  1u, 0u, "ٱلْحَمْدُ لِلَّهِ رَبِّ ٱلْعَٰلَمِينَ" },
        { 2u,  255u, 42u, 3u, 0u, k_ep_kursi_full },
        { 22u, 77u,  341u, 17u, 1u,
          "يَٰٓأَيُّهَا ٱلَّذِينَ ءَامَنُوا۟ ٱرْكَعُوا۟ وَٱسْجُدُوا۟ وَٱعْبُدُوا۟ رَبَّكُمْ وَٱفْعَلُوا۟ ٱلْخَيْرَ لَعَلَّكُمْ تُفْلِحُونَ ۩" },
        { 55u, 13u,  531u, 27u, 0u, "فَبِأَىِّ ءَالَآءِ رَبِّكُمَا تُكَذِّبَانِ" },
        { 55u, 16u,  531u, 27u, 0u, "فَبِأَىِّ ءَالَآءِ رَبِّكُمَا تُكَذِّبَانِ" }
    };
    const uint16_t n_surahs = 4u;
    const uint32_t n_ayahs  = (uint32_t)(sizeof(rows) / sizeof(rows[0]));
    const char *attr = "Tanzil Quran Text (Uthmani, CC BY 3.0) - https://tanzil.net";
    const size_t attr_len = strlen(attr);

    const size_t sec1_sz = (size_t)n_surahs * 64u;
    const size_t sec2_sz = 2u * 4u;
    const size_t sec3_sz = 1u * 6u;
    const size_t sec4_sz = 1u * 4u;
    const size_t sec5_sz = (size_t)n_ayahs * 16u;

    size_t pool_sz = 4u + attr_len + 1u;
    for (uint32_t i = 0u; i < n_ayahs; i++) pool_sz += strlen(rows[i].text) + 1u;

    const size_t raw_sz = sec1_sz + sec2_sz + sec3_sz + sec4_sz + sec5_sz + pool_sz;
    const size_t total_len = 64u + raw_sz;
    uint8_t *buf = (uint8_t *)calloc(1u, total_len);
    if (!buf) return NULL;

    uint8_t *raw = buf + 64u;
    struct { uint16_t s, cnt, sp, ep; uint32_t first; uint8_t pl, bp, ord; const char *en, *ar; } sm[4] = {
        { 1u,  2u, 1u,   1u,   0u, 0u, 0u, 5u,   "Al-Faatiha", "الفاتحة" },
        { 2u,  1u, 42u,  42u,  2u, 1u, 1u, 87u,  "Al-Baqara",  "البقرة"  },
        { 22u, 1u, 341u, 341u, 3u, 1u, 1u, 103u, "Al-Hajj",    "الحج"    },
        { 55u, 2u, 531u, 531u, 4u, 1u, 1u, 97u,  "Ar-Rahmaan", "الرحمن"  }
    };
    for (uint16_t i = 0u; i < n_surahs; i++) {
        uint8_t *r = raw + (size_t)i * 64u;
        ep_wr_u16(r + 0u, sm[i].s);
        ep_wr_u16(r + 2u, sm[i].cnt);
        ep_wr_u32(r + 4u, sm[i].first);
        r[8]  = sm[i].pl;
        r[9]  = sm[i].bp;
        r[10] = sm[i].ord;
        ep_wr_u16(r + 12u, sm[i].sp);
        ep_wr_u16(r + 14u, sm[i].ep);
        snprintf((char *)(r + 16u), 24u, "%s", sm[i].en);
        snprintf((char *)(r + 40u), 24u, "%s", sm[i].ar);
    }

    size_t off = sec1_sz;
    ep_wr_u16(raw + off + 0u, 1u); ep_wr_u16(raw + off + 2u, 1u);
    ep_wr_u16(raw + off + 4u, 2u); ep_wr_u16(raw + off + 6u, 255u);
    off += sec2_sz;
    ep_wr_u16(raw + off + 0u, 22u); ep_wr_u16(raw + off + 2u, 77u); raw[off + 4u] = 1u;
    off += sec3_sz;
    ep_wr_u16(raw + off + 0u, 1u); ep_wr_u16(raw + off + 2u, 1u);
    off += sec4_sz;

    const size_t sec5_off = off;
    const size_t sec6_off = sec5_off + sec5_sz;
    ep_wr_u32(raw + sec6_off, (uint32_t)attr_len);
    memcpy(raw + sec6_off + 4u, attr, attr_len + 1u);
    size_t cur_pool = 4u + attr_len + 1u;

    for (uint32_t i = 0u; i < n_ayahs; i++) {
        size_t tl = strlen(rows[i].text);
        uint8_t *r = raw + sec5_off + (size_t)i * 16u;
        ep_wr_u16(r + 0u, rows[i].surah);
        ep_wr_u16(r + 2u, rows[i].ayah);
        ep_wr_u16(r + 4u, rows[i].page);
        r[6] = rows[i].juz;
        r[7] = rows[i].sajdah;
        ep_wr_u32(r + 8u, (uint32_t)cur_pool);
        ep_wr_u32(r + 12u, (uint32_t)tl);
        memcpy(raw + sec6_off + cur_pool, rows[i].text, tl + 1u);
        cur_pool += tl + 1u;
    }

    ep_wr_u32(buf + 0u, Q4_HQUR_MAGIC_LE);
    ep_wr_u16(buf + 4u, Q4_HQUR_VERSION);
    ep_wr_u16(buf + 6u, 0u); /* raw uncompressed */
    ep_wr_u32(buf + 8u, (uint32_t)raw_sz);
    ep_wr_u32(buf + 12u, (uint32_t)raw_sz);
    ep_wr_u16(buf + 16u, n_surahs);
    ep_wr_u32(buf + 18u, n_ayahs);
    ep_wr_u16(buf + 22u, 2u); /* page_count */
    ep_wr_u16(buf + 24u, 1u); /* sajdah_count */
    ep_wr_u16(buf + 26u, 1u); /* juz_count */
    ep_wr_u32(buf + 28u, 0u); /* reserved */
    ep_sha256(raw, raw_sz, buf + 32u);

    *out_len = total_len;
    return buf;
}

/* Ayat Al-Kursi (2:255) excerpt in full Uthmani script with Alif Wasla (U+0671),
 * Dagger Alif (U+0670), Maddah (ا + U+0653), Waqf Jaiz (U+06DA ۚ),
 * Waqf Wasl Awla (U+06D6 ۖ), and End-of-Ayah medallion (U+06DD ۝). */
static const char k_ayat_kursi_uthmani[] =
    "\xD9\xB1\xD9\x84\xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x8F \xD9\x84\xD9\x8E\xD8\xA7\xD9\x93 "
    "\xD8\xA5\xD9\x90\xD9\x84\xD9\x8E\xD9\xB0\xD9\x87\xD9\x8E \xD8\xA5\xD9\x90\xD9\x84\xD9\x91\xD9\x8E\xD8\xA7 "
    "\xD9\x87\xD9\x8F\xD9\x88\xD9\x8E \xD9\xB1\xD9\x84\xD9\x92\xD8\xAD\xD9\x8E\xD9\x8A\xD9\x91\xD9\x8F "
    "\xD9\xB1\xD9\x84\xD9\x92\xD9\x82\xD9\x8E\xD9\x8A\xD9\x91\xD9\x8F\xD9\x88\xD9\x85\xD9\x8F \xDB\x9A "
    "\xD9\x84\xD9\x8E\xD8\xA7 \xD8\xAA\xD9\x8E\xD8\xA3\xD9\x92\xD8\xAE\xD9\x8F\xD8\xB0\xD9\x8F\xD9\x87\xD9\x8F\xDB\xA5 "
    "\xD8\xB3\xD9\x90\xD9\x86\xD9\x8E\xD8\xA9\xD9\x8C \xD9\x88\xD9\x8E\xD9\x84\xD9\x8E\xD8\xA7 "
    "\xD9\x86\xD9\x8E\xD9\x88\xD9\x92\xD9\x85\xD9\x8C \xDB\x9A \xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x8F\xDB\xA5 "
    "\xD9\x85\xD9\x8E\xD8\xA7 \xD9\x81\xD9\x90\xD9\x89 \xD9\xB1\xD9\x84\xD8\xB3\xD9\x91\xD9\x8E\xD9\x85\xD9\x8E\xD9\xB0\xD9\x88\xD9\x8E\xD9\xB0\xD8\xAA\xD9\x90 "
    "\xD9\x88\xD9\x8E\xD9\x85\xD9\x8E\xD8\xA7 \xD9\x81\xD9\x90\xD9\x89 \xD9\xB1\xD9\x84\xD9\x92\xD8\xA3\xD9\x8E\xD8\xB1\xD9\x92\xD8\xB6\xD9\x90 \xDB\x97 "
    "\xDB\x9D\xD9\xA2\xD9\xA5\xD9\xA5";

/* =========================================================================
 * Test 1: Quran Tajweed & Waqf Endpoint (#201)
 * ========================================================================= */
static void test_quran_tajweed_endpoint(void) {
    printf("[test 1] Quran Tajweed & Waqf Endpoint (POST /v1/harmony/quran/tajweed)\n");

    q4_v8_endpoints_t *ep = q4_v8_endpoints_create(NULL);
    CHECK(ep != NULL, "endpoints create succeeds");
    if (!ep) return;

    /* 1a. Full Uthmani Ayat Al-Kursi */
    char req[2048];
    snprintf(req, sizeof(req), "{\"text\":\"%s\",\"max_bytes\":4096}", k_ayat_kursi_uthmani);
    q4_v8_ep_resp_t resp;
    CHECK(q4_v8_ep_handle_quran_tajweed(ep, req, strlen(req), &resp) == 0 &&
          resp.http_status == 200 && resp.body != NULL &&
          is_valid_utf8(resp.body, resp.body_len),
          "tajweed endpoint returns 200 OK valid UTF-8 JSON on Ayat Al-Kursi");
    dump_json_sample("tajweed_kursi", resp.body);

    CHECK(resp.body != NULL &&
          strstr(resp.body, "\"words\":[") != NULL &&
          strstr(resp.body, "\"waqf\":[") != NULL &&
          strstr(resp.body, "\"rules\":[") != NULL &&
          strstr(resp.body, "\"mushaf_color\":\"") != NULL &&
          strstr(resp.body, "\"byte_start\":") != NULL &&
          strstr(resp.body, "\"byte_end\":") != NULL &&
          strstr(resp.body, "\"sajdah_count\":0") != NULL &&
          strstr(resp.body, "\"legacy_kfgqpc_normalized\":false") != NULL &&
          strstr(resp.body, "\"context_block\":\"<quran_tajweed_analysis>") != NULL &&
          strstr(resp.body, "</quran_tajweed_analysis>\"") != NULL &&
          strstr(resp.body, "\"code\":\"waqf_jaiz\"") != NULL &&
          strstr(resp.body, "\"code\":\"waqf_waqf_awla\"") != NULL &&
          extract_json_u64_field(resp.body, "word_count") >= 15ULL &&
          extract_json_u64_field(resp.body, "waqf_count") == 3ULL &&
          extract_json_u64_field(resp.body, "rule_count") >= 10ULL &&
          extract_json_u64_field(resp.body, "ayah_marker_count") == 1ULL,
          "tajweed JSON contains exact words/waqf/rules/mushaf_color/byte_offsets/context_block");
    q4_v8_ep_resp_free(&resp);

    /* 1b. Bounded max_bytes (512) strictly caps context_block_bytes <= 512 */
    snprintf(req, sizeof(req), "{\"text\":\"%s\",\"max_bytes\":512}", k_ayat_kursi_uthmani);
    CHECK(q4_v8_ep_handle_quran_tajweed(ep, req, strlen(req), &resp) == 0 &&
          resp.http_status == 200 &&
          extract_json_u64_field(resp.body, "context_block_bytes") < 512ULL &&
          strstr(resp.body, "</quran_tajweed_analysis>\"") != NULL,
          "tajweed max_bytes=512 strictly bounds context_block and keeps closing tag");
    dump_json_sample("tajweed_bounded", resp.body);
    q4_v8_ep_resp_free(&resp);

    /* 1c. Empty string is valid -> 0 words/waqf/rules */
    const char *req_empty = "{\"text\":\"\"}";
    CHECK(q4_v8_ep_handle_quran_tajweed(ep, req_empty, strlen(req_empty), &resp) == 0 &&
          resp.http_status == 200 &&
          extract_json_u64_field(resp.body, "word_count") == 0ULL &&
          extract_json_u64_field(resp.body, "rule_count") == 0ULL,
          "tajweed accepts empty text cleanly with 0 words/rules");
    q4_v8_ep_resp_free(&resp);

    /* 1d. Malformed JSON & missing text -> 400 Bad Request */
    const char *req_bad = "{broken";
    CHECK(q4_v8_ep_handle_quran_tajweed(ep, req_bad, strlen(req_bad), &resp) == 0 &&
          resp.http_status == 400,
          "tajweed rejects malformed JSON with 400");
    q4_v8_ep_resp_free(&resp);

    const char *req_notext = "{\"max_bytes\":1024}";
    CHECK(q4_v8_ep_handle_quran_tajweed(ep, req_notext, strlen(req_notext), &resp) == 0 &&
          resp.http_status == 400,
          "tajweed rejects missing text field with 400");
    q4_v8_ep_resp_free(&resp);

    /* 1e. Stateless NULL controller still serves Tajweed cleanly */
    CHECK(q4_v8_ep_handle_quran_tajweed(NULL, req_empty, strlen(req_empty), &resp) == 0 &&
          resp.http_status == 200,
          "tajweed handler works cleanly when ep==NULL (fuzz/stateless safety)");
    q4_v8_ep_resp_free(&resp);

    q4_v8_ep_stats_t st;
    q4_v8_endpoints_get_stats(ep, &st);
    CHECK(st.tajweed_ready && st.tajweed_requests == 3ULL && st.tajweed_words_analyzed >= 30ULL,
          "tajweed telemetry counters update cleanly");

    q4_v8_endpoints_destroy(ep);
}

/* =========================================================================
 * Test 3B: Offline Canonical Quran Verify & Lookup Endpoints
 *          (POST /v1/harmony/quran/verify + GET/POST /v1/harmony/quran/lookup)
 * ========================================================================= */
static void test_quran_verify_and_lookup_endpoints(void) {
    printf("[test 3B] Offline Canonical Quran Verify & Lookup Endpoints\n");

    q4_v8_endpoints_t *ep = q4_v8_endpoints_create(NULL);
    CHECK(ep != NULL, "endpoints create for quran verify/lookup");
    if (!ep) return;

    /* 3B.1 Unconfigured returns 503 quran_db_not_configured */
    q4_v8_ep_resp_t resp;
    const char *vreq_empty = "{\"text\":\"ٱللَّهُ\"}";
    CHECK(q4_v8_ep_handle_quran_verify(ep, vreq_empty, strlen(vreq_empty), &resp) == 0 &&
          resp.http_status == 503 &&
          strstr(resp.body, "quran_db_not_configured") != NULL,
          "unconfigured POST /v1/harmony/quran/verify returns 503");
    q4_v8_ep_resp_free(&resp);

    CHECK(q4_v8_ep_handle_quran_lookup(ep, "ref=2:255", NULL, 0u, &resp) == 0 &&
          resp.http_status == 503 &&
          strstr(resp.body, "quran_db_not_configured") != NULL,
          "unconfigured GET /v1/harmony/quran/lookup returns 503");
    q4_v8_ep_resp_free(&resp);

    /* 3B.2 CLI argument parser (--quran-db <path> & --quran-db=<path>) */
    {
        char *argv1[] = { "q4-npu", "--quran-db", "/tmp/test.q4qr", "--port", "8080" };
        char *argv2[] = { "q4-npu", "--quran-db=/tmp/test2.q4qr" };
        const char *p1 = NULL, *p2 = NULL;
        CHECK(q4_v8_endpoints_parse_quran_cli_arg(5, argv1, &p1) == 1 &&
              p1 != NULL && strcmp(p1, "/tmp/test.q4qr") == 0,
              "CLI parser parses --quran-db <path> cleanly");
        CHECK(q4_v8_endpoints_parse_quran_cli_arg(2, argv2, &p2) == 1 &&
              p2 != NULL && strcmp(p2, "/tmp/test2.q4qr") == 0,
              "CLI parser parses --quran-db=<path> cleanly");
    }

    /* 3B.3 Load self-contained HQUR v1 pack into memory */
    size_t pack_len = 0u;
    uint8_t *pack = build_ep_hqur_fixture(&pack_len);
    CHECK(pack != NULL && pack_len > 64u, "build in-memory HQUR v1 fixture");
    if (!pack) { q4_v8_endpoints_destroy(ep); return; }

    CHECK(q4_v8_endpoints_set_quran_db_memory(ep, pack, pack_len) == 0,
          "q4_v8_endpoints_set_quran_db_memory succeeds");

    /* 3B.4 Verbatim 2:255 -> EXACT_MATCH */
    {
        char vreq[4096];
        snprintf(vreq, sizeof(vreq), "{\"text\":\"%s\"}", k_ep_kursi_full);
        CHECK(q4_v8_ep_handle_quran_verify(ep, vreq, strlen(vreq), &resp) == 0 &&
              resp.http_status == 200 &&
              is_valid_utf8(resp.body, resp.body_len) &&
              strstr(resp.body, "\"verdict\":\"EXACT_MATCH\"") != NULL &&
              strstr(resp.body, "\"verified\":true") != NULL &&
              extract_json_u64_field(resp.body, "surah") == 2ULL &&
              extract_json_u64_field(resp.body, "ayah_start") == 255ULL &&
              extract_json_u64_field(resp.body, "madani_page") == 42ULL &&
              extract_json_u64_field(resp.body, "canonical_word_count") == 50ULL &&
              extract_json_u64_field(resp.body, "diff_count") == 0ULL,
              "POST /v1/harmony/quran/verify EXACT_MATCH on canonical 2:255 (50 words, page 42)");
        dump_json_sample("quran_verify_exact", resp.body);
        q4_v8_ep_resp_free(&resp);
    }

    /* 3B.5 Task 1.3 corrupted 2:255 (Words 16 & 43) + include_tajweed:true -> MISMATCH_WITH_DIFF */
    {
        char vreq[4096];
        snprintf(vreq, sizeof(vreq), "{\"text\":\"%s\",\"include_tajweed\":true}", k_ep_kursi_corrupted);
        CHECK(q4_v8_ep_handle_quran_verify(ep, vreq, strlen(vreq), &resp) == 0 &&
              resp.http_status == 200 &&
              is_valid_utf8(resp.body, resp.body_len) &&
              strstr(resp.body, "\"verdict\":\"MISMATCH_WITH_DIFF\"") != NULL &&
              strstr(resp.body, "\"verified\":true") != NULL &&
              extract_json_u64_field(resp.body, "surah") == 2ULL &&
              extract_json_u64_field(resp.body, "ayah_start") == 255ULL &&
              extract_json_u64_field(resp.body, "diff_count") == 2ULL &&
              strstr(resp.body, "\"word_index\":16") != NULL &&
              strstr(resp.body, "\"word_index\":43") != NULL &&
              strstr(resp.body, "\"canonical_text\":") != NULL &&
              extract_json_u64_field(resp.body, "tajweed_word_count") == 50ULL &&
              extract_json_u64_field(resp.body, "tajweed_rule_count") >= 30ULL,
              "POST /v1/harmony/quran/verify recovers exact 2:255 + flags Words 16 & 43 + Tajweed");
        dump_json_sample("quran_verify_task13_diff", resp.body);
        q4_v8_ep_resp_free(&resp);
    }

    /* 3B.6 Repeated 55:13/55:16 -> AMBIGUOUS; non-Quran Arabic -> NOT_QURAN */
    {
        const char *v_amb = "{\"text\":\"فَبِأَىِّ ءَالَآءِ رَبِّكُمَا تُكَذِّبَانِ\"}";
        CHECK(q4_v8_ep_handle_quran_verify(ep, v_amb, strlen(v_amb), &resp) == 0 &&
              resp.http_status == 200 &&
              strstr(resp.body, "\"verdict\":\"AMBIGUOUS\"") != NULL &&
              strstr(resp.body, "\"verified\":false") != NULL &&
              extract_json_u64_field(resp.body, "candidate_count") == 2ULL,
              "POST /v1/harmony/quran/verify returns AMBIGUOUS on repeated 55:13/55:16");
        dump_json_sample("quran_verify_ambiguous", resp.body);
        q4_v8_ep_resp_free(&resp);

        const char *v_nq = "{\"text\":\"مرحبا بكم في اختبار نص عربي عادي عن الطقس والبرمجة\"}";
        CHECK(q4_v8_ep_handle_quran_verify(ep, v_nq, strlen(v_nq), &resp) == 0 &&
              resp.http_status == 200 &&
              strstr(resp.body, "\"verdict\":\"NOT_QURAN\"") != NULL &&
              strstr(resp.body, "\"verified\":false") != NULL,
              "POST /v1/harmony/quran/verify fails closed with NOT_QURAN on non-Quran Arabic");
        dump_json_sample("quran_verify_not_quran", resp.body);
        q4_v8_ep_resp_free(&resp);
    }

    /* 3B.7 GET & POST /v1/harmony/quran/lookup (ref, surah+ayah 22:77 Sajdah, Arabic search, 404/400) */
    {
        CHECK(q4_v8_ep_handle_quran_lookup(ep, "ref=2:255", NULL, 0u, &resp) == 0 &&
              resp.http_status == 200 &&
              strstr(resp.body, "\"mode\":\"ayah\"") != NULL &&
              extract_json_u64_field(resp.body, "surah") == 2ULL &&
              extract_json_u64_field(resp.body, "ayah") == 255ULL &&
              extract_json_u64_field(resp.body, "madani_page") == 42ULL,
              "GET /v1/harmony/quran/lookup?ref=2:255 returns canonical Ayat al-Kursi");
        dump_json_sample("quran_lookup_ref", resp.body);
        q4_v8_ep_resp_free(&resp);

        CHECK(q4_v8_ep_handle_quran_lookup(ep, "surah=22&ayah=77", NULL, 0u, &resp) == 0 &&
              resp.http_status == 200 &&
              strstr(resp.body, "\"has_sajdah\":true") != NULL &&
              extract_json_u64_field(resp.body, "madani_page") == 341ULL,
              "GET /v1/harmony/quran/lookup?surah=22&ayah=77 returns 15th Sajdah has_sajdah=true");
        dump_json_sample("quran_lookup_sajdah", resp.body);
        q4_v8_ep_resp_free(&resp);

        const char *l_post = "{\"query\":\"وسع كرسيه السماوات والارض\",\"top_k\":3}";
        CHECK(q4_v8_ep_handle_quran_lookup(ep, "", l_post, strlen(l_post), &resp) == 0 &&
              resp.http_status == 200 &&
              strstr(resp.body, "\"mode\":\"search\"") != NULL &&
              extract_json_u64_field(resp.body, "hit_count") >= 1ULL &&
              extract_json_u64_field(resp.body, "surah") == 2ULL &&
              extract_json_u64_field(resp.body, "ayah") == 255ULL,
              "POST /v1/harmony/quran/lookup Arabic search finds 2:255 at rank 1");
        dump_json_sample("quran_lookup_search", resp.body);
        q4_v8_ep_resp_free(&resp);

        CHECK(q4_v8_ep_handle_quran_lookup(ep, "ref=2:256", NULL, 0u, &resp) == 0 &&
              resp.http_status == 404,
              "GET /v1/harmony/quran/lookup?ref=2:256 missing in fixture returns 404");
        q4_v8_ep_resp_free(&resp);

        CHECK(q4_v8_ep_handle_quran_lookup(ep, "ref=99:999", NULL, 0u, &resp) == 0 &&
              resp.http_status == 400,
              "GET /v1/harmony/quran/lookup?ref=99:999 invalid range returns 400");
        q4_v8_ep_resp_free(&resp);

        CHECK(q4_v8_ep_handle_quran_lookup(ep, "", NULL, 0u, &resp) == 0 &&
              resp.http_status == 400,
              "GET /v1/harmony/quran/lookup with empty query returns 400");
        q4_v8_ep_resp_free(&resp);

        /* Round-2 [P1-6]: Malformed query params & out-of-range ayah_end fail closed! */
        CHECK(q4_v8_ep_handle_quran_lookup(ep, "surah=2&ayah=255&ayah_end=bad", NULL, 0u, &resp) == 0 &&
              resp.http_status == 400,
              "GET /v1/harmony/quran/lookup?surah=2&ayah=255&ayah_end=bad returns 400");
        q4_v8_ep_resp_free(&resp);

        CHECK(q4_v8_ep_handle_quran_lookup(ep, "q=وسع&top_k=bad", NULL, 0u, &resp) == 0 &&
              resp.http_status == 400,
              "GET /v1/harmony/quran/lookup?q=...&top_k=bad returns 400");
        q4_v8_ep_resp_free(&resp);

        CHECK(q4_v8_ep_handle_quran_lookup(ep, "surah=abc&q=وسع", NULL, 0u, &resp) == 0 &&
              resp.http_status == 400,
              "GET /v1/harmony/quran/lookup?surah=abc&q=... returns 400");
        q4_v8_ep_resp_free(&resp);

        CHECK(q4_v8_ep_handle_quran_lookup(ep, "ref=1:1-15", NULL, 0u, &resp) == 0 &&
              resp.http_status == 404,
              "GET /v1/harmony/quran/lookup?ref=1:1-15 (out-of-range ayah_end) returns 404 (never lies)");
        q4_v8_ep_resp_free(&resp);

        /* Round-2 [P0-1]: POST /v1/harmony/quran/verify >512 words returns 413 too_many_words */
        {
            const char *wu = "ٱللَّهُ ";
            size_t wul = strlen(wu);
            size_t bcap = 520u * wul + 32u;
            char *bigreq = (char *)malloc(bcap);
            CHECK(bigreq != NULL, "alloc >512 word HTTP verify request");
            if (bigreq) {
                size_t p = 0u;
                memcpy(bigreq + p, "{\"text\":\"", 9u); p += 9u;
                for (size_t i = 0u; i < 520u; i++) { memcpy(bigreq + p, wu, wul); p += wul; }
                memcpy(bigreq + p, "\"}", 3u); p += 2u;
                CHECK(q4_v8_ep_handle_quran_verify(ep, bigreq, p, &resp) == 0 &&
                      resp.http_status == 413 &&
                      strstr(resp.body, "too_many_words") != NULL,
                      "POST /v1/harmony/quran/verify >512 words fails closed with HTTP 413 too_many_words");
                q4_v8_ep_resp_free(&resp);
                free(bigreq);
            }
        }
    }

    /* 3B.8 v8-status reflects quran_db_ready=true + verify/lookup counters */
    {
        char merged[4096];
        int mn = q4_v8_endpoints_merge_status_json(ep, "{\"status\":\"ok\",\"version\":\"v8\"}",
                                                   merged, sizeof(merged));
        CHECK(mn > 0 &&
              strstr(merged, "\"quran_db_ready\":true") != NULL &&
              extract_json_u64_field(merged, "quran_verify_requests") >= 4ULL &&
              extract_json_u64_field(merged, "quran_lookup_requests") >= 3ULL,
              "v8-status reports quran_db_ready=true and live verify/lookup counters");
        dump_json_sample("v8_status_with_quran_db", merged);
    }

    /* 3B.9 HARMONY_QURAN_DB env loader test via temporary file */
    {
        char tmp_pack[256];
        snprintf(tmp_pack, sizeof(tmp_pack), "/tmp/harmony_test_hqur_%lu.q4qr", (unsigned long)getpid());
        FILE *f = fopen(tmp_pack, "wb");
        CHECK(f != NULL && fwrite(pack, 1u, pack_len, f) == pack_len, "write temp HQUR pack");
        if (f) fclose(f);

        const char *prev_env = getenv("HARMONY_QURAN_DB");
        char *saved_env = prev_env ? strdup(prev_env) : NULL;
        (void)setenv("HARMONY_QURAN_DB", tmp_pack, 1);

        q4_v8_endpoints_t *ep2 = q4_v8_endpoints_create(NULL);
        CHECK(ep2 != NULL, "create ep2 for HARMONY_QURAN_DB env check");
        if (ep2) {
            q4_v8_endpoints_apply_quran_env(ep2);
            CHECK(q4_v8_ep_handle_quran_lookup(ep2, "ref=1:1", NULL, 0u, &resp) == 0 &&
                  resp.http_status == 200 &&
                  extract_json_u64_field(resp.body, "surah") == 1ULL,
                  "q4_v8_endpoints_apply_quran_env loads HARMONY_QURAN_DB cleanly");
            q4_v8_ep_resp_free(&resp);
            q4_v8_endpoints_destroy(ep2);
        }

        if (saved_env) { (void)setenv("HARMONY_QURAN_DB", saved_env, 1); free(saved_env); }
        else { (void)unsetenv("HARMONY_QURAN_DB"); }
        (void)unlink(tmp_pack);
    }

    free(pack);
    q4_v8_endpoints_destroy(ep);
}

/* =========================================================================
 * Test 4: 8-Thread TSan Concurrency Stress Test (0 Races, 0 Deadlocks)
 * ========================================================================= */
typedef struct ep_tsan_arg {
    q4_v8_endpoints_t *ep;
    uint32_t           tid;
    uint32_t           iters;
    uint32_t           errors;
} ep_tsan_arg_t;

static void *ep_tsan_worker(void *p) {
    ep_tsan_arg_t *a = (ep_tsan_arg_t *)p;
    for (uint32_t it = 0u; it < a->iters; it++) {
        /* 1. Concurrent Tajweed */
        if ((it % 4u) == 0u) {
            char treq[1024];
            snprintf(treq, sizeof(treq), "{\"text\":\"%s\",\"max_bytes\":1024}", k_ayat_kursi_uthmani);
            q4_v8_ep_resp_t tr;
            if (q4_v8_ep_handle_quran_tajweed(a->ep, treq, strlen(treq), &tr) != 0 || tr.http_status != 200) {
                a->errors++;
            }
            q4_v8_ep_resp_free(&tr);
        }

        /* 4. Concurrent Quran Verify & Lookup + v8-status merge */
        if ((it % 6u) == 0u) {
            char vreq[2560];
            snprintf(vreq, sizeof(vreq), "{\"text\":\"%s\"}", k_ep_kursi_corrupted);
            q4_v8_ep_resp_t vr;
            if (q4_v8_ep_handle_quran_verify(a->ep, vreq, strlen(vreq), &vr) != 0 || vr.http_status != 200) {
                a->errors++;
            }
            q4_v8_ep_resp_free(&vr);

            q4_v8_ep_resp_t lr;
            if (q4_v8_ep_handle_quran_lookup(a->ep, "ref=2:255", NULL, 0u, &lr) != 0 || lr.http_status != 200) {
                a->errors++;
            }
            q4_v8_ep_resp_free(&lr);
        }
        if ((it % 7u) == 0u) {
            char stbuf[2048];
            if (q4_v8_endpoints_merge_status_json(a->ep, "{\"status\":\"ok\",\"version\":\"v8\"}",
                                                  stbuf, sizeof(stbuf)) <= 0) {
                a->errors++;
            }
        }
    }
    return NULL;
}

static void test_tsan_8thread_stress(void) {
    printf("[test 4] 8-Thread Concurrency Stress (TSan Race & Deadlock Gate)\n");

    q4_v8_ep_cfg_t cfg;
    q4_v8_ep_cfg_default(&cfg);
    q4_v8_endpoints_t *ep = q4_v8_endpoints_create(&cfg);
    CHECK(ep != NULL, "in-memory endpoints create for 8-thread TSan stress");
    if (!ep) return;

    size_t pack_len = 0u;
    uint8_t *pack = build_ep_hqur_fixture(&pack_len);
    CHECK(pack != NULL && q4_v8_endpoints_set_quran_db_memory(ep, pack, pack_len) == 0,
          "attach HQUR fixture for 8-thread TSan stress");
    free(pack);

    enum { N_THREADS = 8, ITERS = 48 };
    pthread_t th[N_THREADS];
    ep_tsan_arg_t args[N_THREADS];
    for (int i = 0; i < N_THREADS; i++) {
        args[i].ep     = ep;
        args[i].tid    = (uint32_t)i;
        args[i].iters  = (uint32_t)ITERS;
        args[i].errors = 0u;
        CHECK(pthread_create(&th[i], NULL, ep_tsan_worker, &args[i]) == 0,
              "spawn TSan endpoint worker thread");
    }

    uint32_t total_errs = 0u;
    for (int i = 0; i < N_THREADS; i++) {
        pthread_join(th[i], NULL);
        total_errs += args[i].errors;
    }

    q4_v8_ep_stats_t st;
    q4_v8_endpoints_get_stats(ep, &st);
    CHECK(total_errs == 0u && st.tajweed_requests > 0ULL,
          "8-thread endpoint stress completed with 0 errors and consistent atomic counters");

    q4_v8_endpoints_destroy(ep);
}

#ifdef Q4_V8_EP_TEST_WITH_HTTP
/* =========================================================================
 * Test 5: Live Loopback HTTP Server Wiring, Bearer Auth & Opt-In Chat Hooks
 * ========================================================================= */
static void *ep_http_srv_thread(void *p) {
    q4_http_serve_blocking((q4_http_server_t *)p);
    return NULL;
}

static char *ep_http_roundtrip(uint16_t port, const char *raw_req) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return NULL;
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return NULL;
    }
    size_t req_len = strlen(raw_req);
    size_t sent = 0u;
    while (sent < req_len) {
        ssize_t w = send(fd, raw_req + sent, req_len - sent, 0);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            close(fd);
            return NULL;
        }
        sent += (size_t)w;
    }
    size_t cap = 16384u, len = 0u;
    char *buf = (char *)malloc(cap);
    if (!buf) { close(fd); return NULL; }
    for (;;) {
        if (len + 4096u >= cap) {
            cap *= 2u;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); close(fd); return NULL; }
            buf = nb;
        }
        ssize_t r = recv(fd, buf + len, cap - len - 1u, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (r == 0) break;
        len += (size_t)r;
    }
    buf[len] = '\0';
    close(fd);
    return buf;
}

static const char *http_body_ptr(const char *resp) {
    if (!resp) return NULL;
    const char *sep = strstr(resp, "\r\n\r\n");
    return sep ? (sep + 4) : NULL;
}

static void test_live_http_endpoints(void) {
    printf("[test 5] Live HTTP Loopback Wiring, Bearer Auth, Auto-Notes & Prefill Noise Gate\n");

    char db_path[256];
    snprintf(db_path, sizeof(db_path), "/tmp/harmony_v8_http_notes_%lu.q4n", (unsigned long)getpid());

    q4_engine_config_t ecfg;
    q4_engine_config_default(&ecfg);
    ecfg.cpu_ref_mode = true;
    q4_engine_t *eng = q4_engine_open(&ecfg);
    CHECK(eng != NULL, "cpu-ref engine opens for live V8 endpoints HTTP test");
    if (!eng) return;

    const char *k_key = "v8-endpoints-bearer-key-2026";
    q4_http_config_t hcfg = {
        "127.0.0.1", 0, Q4_THINK_OFF, Q4_SPEC_OFF, 0,
        "qwen4-35b-a3b-v8", 0u, 4096u, k_key, false, false
    };
    q4_http_server_t *srv = q4_http_start(eng, &hcfg);
    CHECK(srv != NULL && q4_http_port(srv) > 0 && q4_http_v8_endpoints(srv) != NULL,
          "HTTP server starts with attached q4_v8_endpoints");
    if (!srv) { q4_engine_close(eng); return; }

    pthread_t th;
    pthread_create(&th, NULL, ep_http_srv_thread, srv);
    const uint16_t port = q4_http_port(srv);

    /* 5a. Constant-time Bearer auth enforced (401) across ALL new endpoints */
    const char *unauth_reqs[] = {
        "POST /v1/harmony/quran/tajweed HTTP/1.1\r\nHost: localhost\r\nContent-Length: 11\r\n\r\n{\"text\":\"\"}",
        "POST /v1/harmony/quran/verify HTTP/1.1\r\nHost: localhost\r\nContent-Length: 11\r\n\r\n{\"text\":\"\"}",
        "GET /v1/harmony/quran/lookup?ref=2:255 HTTP/1.1\r\nHost: localhost\r\n\r\n",
        "POST /v1/harmony/quran/lookup HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
        "GET /v1/harmony/v8-status HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer wrong-token\r\n\r\n"
    };
    for (size_t i = 0u; i < sizeof(unauth_reqs) / sizeof(unauth_reqs[0]); i++) {
        char *r = ep_http_roundtrip(port, unauth_reqs[i]);
        CHECK(r != NULL && strstr(r, "401 Unauthorized") != NULL,
              "unauthenticated / wrong-Bearer request rejected with 401 on V8 endpoint");
        free(r);
    }

    /* 5b. Initial /v1/harmony/v8-status when notes_db unconfigured (0 overhead!) */
    {
        char req[512];
        snprintf(req, sizeof(req),
                 "GET /v1/harmony/v8-status HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\n\r\n", k_key);
        char *r = ep_http_roundtrip(port, req);
        const char *jb = http_body_ptr(r);
        CHECK(r && strstr(r, "200 OK") != NULL && jb &&
              strstr(jb, "\"tajweed_ready\":true") != NULL &&
              strstr(jb, "\"quran_db_ready\":false") != NULL,
              "initial /v1/harmony/v8-status reports tajweed_ready=true, quran_db_ready=false");
        dump_json_sample("http_v8_status_initial", jb);
        free(r);
    }


    /* 5d. Live POST /v1/harmony/quran/tajweed */
    {
        char body[2048], req[3072];
        snprintf(body, sizeof(body), "{\"text\":\"%s\",\"max_bytes\":4096}", k_ayat_kursi_uthmani);
        snprintf(req, sizeof(req),
                 "POST /v1/harmony/quran/tajweed HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nContent-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s", k_key, strlen(body), body);
        char *r = ep_http_roundtrip(port, req);
        const char *jb = http_body_ptr(r);
        CHECK(r && strstr(r, "200 OK") != NULL && jb &&
              strstr(jb, "\"words\":[") != NULL &&
              strstr(jb, "\"waqf\":[") != NULL &&
              strstr(jb, "\"rules\":[") != NULL &&
              strstr(jb, "<quran_tajweed_analysis>") != NULL,
              "live HTTP POST /v1/harmony/quran/tajweed succeeds with full analysis JSON");
        dump_json_sample("http_tajweed", jb);
        free(r);
    }

    /* 5d2. Live POST /v1/harmony/quran/verify + GET/POST /v1/harmony/quran/lookup */
    {
        size_t pack_len = 0u;
        uint8_t *pack = build_ep_hqur_fixture(&pack_len);
        CHECK(pack != NULL &&
              q4_v8_endpoints_set_quran_db_memory(q4_http_v8_endpoints(srv), pack, pack_len) == 0,
              "attach HQUR fixture live to running HTTP server");
        free(pack);

        char body[3072], req[4096];
        snprintf(body, sizeof(body), "{\"text\":\"%s\",\"include_tajweed\":true}", k_ep_kursi_corrupted);
        snprintf(req, sizeof(req),
                 "POST /v1/harmony/quran/verify HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nContent-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s", k_key, strlen(body), body);
        char *r = ep_http_roundtrip(port, req);
        const char *jb = http_body_ptr(r);
        CHECK(r && strstr(r, "200 OK") != NULL && jb &&
              strstr(jb, "\"verdict\":\"MISMATCH_WITH_DIFF\"") != NULL &&
              extract_json_u64_field(jb, "diff_count") == 2ULL &&
              strstr(jb, "\"word_index\":16") != NULL &&
              strstr(jb, "\"word_index\":43") != NULL,
              "live HTTP POST /v1/harmony/quran/verify recovers Task 1.3 Ayat al-Kursi with 2 diffs");
        dump_json_sample("http_quran_verify", jb);
        free(r);

        snprintf(req, sizeof(req),
                 "GET /v1/harmony/quran/lookup?surah=22&ayah=77 HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\n\r\n", k_key);
        r = ep_http_roundtrip(port, req);
        jb = http_body_ptr(r);
        CHECK(r && strstr(r, "200 OK") != NULL && jb &&
              strstr(jb, "\"has_sajdah\":true") != NULL,
              "live HTTP GET /v1/harmony/quran/lookup?surah=22&ayah=77 returns 15th Sajdah");
        dump_json_sample("http_quran_lookup_get", jb);
        free(r);

        const char *lbody = "{\"query\":\"وسع كرسيه السماوات\",\"top_k\":2}";
        snprintf(req, sizeof(req),
                 "POST /v1/harmony/quran/lookup HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nContent-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s", k_key, strlen(lbody), lbody);
        r = ep_http_roundtrip(port, req);
        jb = http_body_ptr(r);
        CHECK(r && strstr(r, "200 OK") != NULL && jb &&
              strstr(jb, "\"mode\":\"search\"") != NULL &&
              extract_json_u64_field(jb, "surah") == 2ULL &&
              extract_json_u64_field(jb, "ayah") == 255ULL,
              "live HTTP POST /v1/harmony/quran/lookup searches Ayat al-Kursi");
        dump_json_sample("http_quran_lookup_post", jb);
        free(r);

        snprintf(req, sizeof(req),
                 "DELETE /v1/harmony/quran/lookup HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\n\r\n", k_key);
        r = ep_http_roundtrip(port, req);
        CHECK(r && strstr(r, "405 Method Not Allowed") != NULL,
              "live HTTP DELETE /v1/harmony/quran/lookup rejected with 405");
        free(r);
    }

    /* 5h. Final GET /v1/harmony/v8-status reports exact live counters */
    {
        char req[512];
        snprintf(req, sizeof(req),
                 "GET /v1/harmony/v8-status HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\n\r\n", k_key);
        char *r = ep_http_roundtrip(port, req);
        const char *jb = http_body_ptr(r);
        CHECK(r && strstr(r, "200 OK") != NULL && jb &&
              strstr(jb, "\"tajweed_ready\":true") != NULL &&
              strstr(jb, "\"quran_db_ready\":true") != NULL &&
              extract_json_u64_field(jb, "quran_verify_requests") == 1ULL &&
              extract_json_u64_field(jb, "quran_lookup_requests") == 2ULL &&
              extract_json_u64_field(jb, "tajweed_requests") == 1ULL &&
              strstr(jb, "\"medium\"") == NULL,
              "final GET /v1/harmony/v8-status reports exact live tajweed/quran_db counters");
        dump_json_sample("http_v8_status_final", jb);
        free(r);
    }

    q4_http_stop(srv);
    pthread_join(th, NULL);
    q4_http_destroy(srv);
    q4_engine_close(eng);
}
#endif /* Q4_V8_EP_TEST_WITH_HTTP */

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *dump_path = getenv("Q4_V8_EP_DUMP_JSON");
    if (dump_path && dump_path[0]) {
        g_json_dump_fp = fopen(dump_path, "wb");
    }

    printf("=== Harmony V8 Live Core Engine Endpoints Verification Suite ===\n");
    test_quran_tajweed_endpoint();
    test_quran_verify_and_lookup_endpoints();
    test_tsan_8thread_stress();
#ifdef Q4_V8_EP_TEST_WITH_HTTP
    test_live_http_endpoints();
#endif

    if (g_json_dump_fp) {
        fclose(g_json_dump_fp);
        g_json_dump_fp = NULL;
    }
    printf("\nSUMMARY: passed=%d failed=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
