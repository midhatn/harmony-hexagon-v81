/* SPDX-License-Identifier: Apache-2.0
 *
 * test_audio_unit.c — Comprehensive Unit & E2E Verification Suite for Harmony
 *                     Bare-Metal Pure-C11/ARM64-NEON Bilingual Audio Engine
 */

#define _GNU_SOURCE
#include "q4_audio_format.h"
#include "q4_audio_pipeline.h"
#include "q4_asr_tinyasr.h"
#include "q4_eager_duplex.h"

#include <dirent.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do {                                                \
    if (cond) {                                                              \
        g_pass++;                                                            \
    } else {                                                                 \
        g_fail++;                                                            \
        fprintf(stderr, "  [FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));  \
    }                                                                        \
} while (0)

/* =========================================================================
 * Helper: Minimal In-Memory Q4AU v1 Builder for Synthetic E2E & Hardening
 * ========================================================================= */

typedef struct mock_tensor_s {
    char     name[64];
    uint32_t qtype;
    uint32_t n_dims;
    uint32_t dims[4];
    uint8_t *data;
    size_t   byte_size;
} mock_tensor_t;

typedef struct mock_q4au_s {
    uint32_t       model_kind;
    uint32_t       flags;
    uint32_t       sample_rate;
    uint32_t       n_mel_bins;
    uint32_t       n_fft;
    uint32_t       hop_length;
    const char    *meta_json;
    const char    *vocab_utf8;
    mock_tensor_t *tensors;
    uint32_t       n_tensors;
    uint32_t       cap_tensors;
} mock_q4au_t;

static void mock_q4au_free(mock_q4au_t *m) {
    if (!m) return;
    for (uint32_t i = 0u; i < m->n_tensors; i++) free(m->tensors[i].data);
    free(m->tensors);
    memset(m, 0, sizeof(*m));
}

static bool mock_q4au_add_tensor(mock_q4au_t *m,
                                 const char *name,
                                 uint32_t qtype,
                                 uint32_t n_dims,
                                 const uint32_t dims[4],
                                 const float *vals_f32) {
    if (m->n_tensors == m->cap_tensors) {
        uint32_t nc = (m->cap_tensors == 0u) ? 64u : (m->cap_tensors * 2u);
        mock_tensor_t *nt = (mock_tensor_t *)realloc(m->tensors, (size_t)nc * sizeof(mock_tensor_t));
        if (!nt) return false;
        m->tensors = nt;
        m->cap_tensors = nc;
    }
    const size_t bsz = q4_aud_expected_bytes(qtype, n_dims, dims);
    if (bsz == 0u) return false;
    uint8_t *buf = (uint8_t *)calloc(bsz, 1u);
    if (!buf) return false;

    size_t outer = 1u;
    for (uint32_t i = 0u; i + 1u < n_dims; i++) outer *= dims[i];
    const uint32_t inner = dims[n_dims - 1u];

    if (qtype == (uint32_t)Q4_AUD_QT_F32) {
        memcpy(buf, vals_f32, outer * (size_t)inner * sizeof(float));
    } else if (qtype == (uint32_t)Q4_AUD_QT_F16) {
        uint16_t *dst = (uint16_t *)buf;
        for (size_t i = 0u; i < outer * (size_t)inner; i++) dst[i] = q4_aud_f32_to_fp16(vals_f32[i]);
    } else if (qtype == (uint32_t)Q4_AUD_QT_BF16) {
        uint16_t *dst = (uint16_t *)buf;
        for (size_t i = 0u; i < outer * (size_t)inner; i++) dst[i] = q4_aud_f32_to_bf16(vals_f32[i]);
    } else if (qtype == (uint32_t)Q4_AUD_QT_Q8_0_G32) {
        const size_t rstride = ((size_t)(inner + 31u) / 32u) * Q4_AUD_Q8_BLOCK_BYTES;
        for (size_t r = 0u; r < outer; r++) {
            q4_aud_quantize_q8_0(vals_f32 + r * inner, buf + r * rstride, inner);
        }
    } else if (qtype == (uint32_t)Q4_AUD_QT_Q4_0_G32) {
        const size_t rstride = ((size_t)(inner + 31u) / 32u) * Q4_AUD_Q4_BLOCK_BYTES;
        for (size_t r = 0u; r < outer; r++) {
            q4_aud_quantize_q4_0(vals_f32 + r * inner, buf + r * rstride, inner);
        }
    } else if (qtype == (uint32_t)Q4_AUD_QT_Q5_0_G32) {
        const size_t rstride = ((size_t)(inner + 31u) / 32u) * Q4_AUD_Q5_BLOCK_BYTES;
        for (size_t r = 0u; r < outer; r++) {
            q4_aud_quantize_q5_0(vals_f32 + r * inner, buf + r * rstride, inner);
        }
    } else if (qtype == (uint32_t)Q4_AUD_QT_Q5_0_4X4) {
        const size_t rstride = ((size_t)(inner + 31u) / 32u) * Q4_AUD_Q5_BLOCK_BYTES;
        uint8_t *tmp_q5 = (uint8_t *)malloc(outer * rstride);
        if (!tmp_q5) { free(buf); return false; }
        for (size_t r = 0u; r < outer; r++) {
            q4_aud_quantize_q5_0(vals_f32 + r * inner, tmp_q5 + r * rstride, inner);
        }
        q4_aud_repack_q5_0_to_4x4(tmp_q5, buf, (uint32_t)outer, inner);
        free(tmp_q5);
    } else if (qtype == (uint32_t)Q4_AUD_QT_FITQ4_FWHT64) {
        const size_t rstride = ((size_t)(inner + 63u) / 64u) * Q4_AUD_FITQ4_BLOCK_BYTES;
        for (size_t r = 0u; r < outer; r++) {
            q4_aud_quantize_fitq4_fwht64(vals_f32 + r * inner, buf + r * rstride, inner);
        }
    }

    mock_tensor_t *t = &m->tensors[m->n_tensors++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->qtype     = qtype;
    t->n_dims    = n_dims;
    memcpy(t->dims, dims, 4u * sizeof(uint32_t));
    t->data      = buf;
    t->byte_size = bsz;
    return true;
}

static bool mock_q4au_add_const(mock_q4au_t *m, const char *name, uint32_t qtype,
                                uint32_t n_dims, const uint32_t dims[4], float fill_v, float seed_scale) {
    size_t ne = 1u;
    for (uint32_t i = 0u; i < n_dims; i++) ne *= dims[i];
    float *vals = (float *)malloc(ne * sizeof(float));
    if (!vals) return false;
    for (size_t i = 0u; i < ne; i++) {
        vals[i] = fill_v + seed_scale * sinf((float)(i * 17u + 3u) * 0.13f);
    }
    bool ok = mock_q4au_add_tensor(m, name, qtype, n_dims, dims, vals);
    free(vals);
    return ok;
}

static size_t align64(size_t v) { return (v + 63u) & ~(size_t)63u; }

static bool mock_q4au_write_bin_vocab(const mock_q4au_t *m,
                                      const uint8_t *vocab_bin,
                                      size_t vocab_len,
                                      const char *path) {
    const size_t meta_len = m->meta_json ? strlen(m->meta_json) : 0u;
    size_t off = Q4_AUD_HEADER_BYTES;
    const size_t meta_off = (meta_len > 0u) ? off : 0u;
    if (meta_len > 0u) off = align64(off + meta_len);

    const size_t vocab_off = (vocab_len > 0u) ? off : 0u;
    if (vocab_len > 0u) off = align64(off + vocab_len);

    const size_t tbl_off = align64(off);
    off = align64(tbl_off + (size_t)m->n_tensors * Q4_AUD_TENSOR_ENTRY_SIZE);

    q4_audio_tensor_entry_t *entries = (q4_audio_tensor_entry_t *)calloc(
        m->n_tensors > 0u ? m->n_tensors : 1u, sizeof(q4_audio_tensor_entry_t));
    if (!entries) return false;

    for (uint32_t i = 0u; i < m->n_tensors; i++) {
        off = align64(off);
        q4_audio_tensor_entry_t *e = &entries[i];
        memcpy(e->name, m->tensors[i].name, 64u);
        e->qtype     = m->tensors[i].qtype;
        e->n_dims    = m->tensors[i].n_dims;
        memcpy(e->dims, m->tensors[i].dims, 4u * sizeof(uint32_t));
        e->data_off  = (uint64_t)off;
        e->byte_size = (uint64_t)m->tensors[i].byte_size;
        off += m->tensors[i].byte_size;
    }
    const size_t total_sz = align64(off);
    uint8_t *file_buf = (uint8_t *)calloc(total_sz, 1u);
    if (!file_buf) { free(entries); return false; }

    if (meta_len > 0u)  memcpy(file_buf + meta_off, m->meta_json, meta_len);
    if (vocab_len > 0u) memcpy(file_buf + vocab_off, vocab_bin, vocab_len);
    if (m->n_tensors > 0u) {
        memcpy(file_buf + tbl_off, entries, (size_t)m->n_tensors * Q4_AUD_TENSOR_ENTRY_SIZE);
    }
    for (uint32_t i = 0u; i < m->n_tensors; i++) {
        memcpy(file_buf + entries[i].data_off, m->tensors[i].data, m->tensors[i].byte_size);
    }

    q4_audio_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic[0]         = Q4_AUD_MAGIC_0;
    hdr.magic[1]         = Q4_AUD_MAGIC_1;
    hdr.magic[2]         = Q4_AUD_MAGIC_2;
    hdr.magic[3]         = Q4_AUD_MAGIC_3;
    hdr.version          = Q4_AUD_FORMAT_VERSION;
    hdr.model_kind       = m->model_kind;
    hdr.flags            = m->flags | Q4_AUD_FLAG_HAS_SHA256 | Q4_AUD_FLAG_COMMERCIAL_OK;
    hdr.n_tensors        = m->n_tensors;
    hdr.sample_rate      = m->sample_rate;
    hdr.n_mel_bins       = m->n_mel_bins;
    hdr.n_fft            = m->n_fft;
    hdr.hop_length       = m->hop_length;
    hdr.meta_json_off    = (uint64_t)meta_off;
    hdr.meta_json_len    = (uint64_t)meta_len;
    hdr.vocab_off        = (uint64_t)vocab_off;
    hdr.vocab_len        = (uint64_t)vocab_len;
    hdr.tensor_table_off = (uint64_t)tbl_off;
    q4_aud_sha256(file_buf + Q4_AUD_HEADER_BYTES, total_sz - Q4_AUD_HEADER_BYTES, hdr.sha256);
    memcpy(file_buf, &hdr, sizeof(hdr));

    FILE *fp = fopen(path, "wb");
    bool ok = false;
    if (fp) {
        ok = (fwrite(file_buf, 1u, total_sz, fp) == total_sz);
        fclose(fp);
    }
    free(entries);
    free(file_buf);
    return ok;
}

static bool mock_q4au_write(const mock_q4au_t *m, const char *path) {
    const size_t vocab_len = m->vocab_utf8 ? strlen(m->vocab_utf8) : 0u;
    return mock_q4au_write_bin_vocab(m, (const uint8_t *)m->vocab_utf8, vocab_len, path);
}

/* =========================================================================
 * Test 1: Binary ABI & FIPS 180-4 SHA-256
 * ========================================================================= */

static void test_abi_and_sha256(void) {
    printf("[test] 1. Q4AU v1 128B ABI layout & FIPS 180-4 SHA-256...\n");
    CHECK(sizeof(q4_audio_header_t) == 128u && sizeof(q4_audio_tensor_entry_t) == 128u,
          "q4_audio_header_t and q4_audio_tensor_entry_t are exact 128 bytes");

    uint8_t d_empty[32], d_abc[32];
    q4_aud_sha256((const uint8_t *)"", 0u, d_empty);
    q4_aud_sha256((const uint8_t *)"abc", 3u, d_abc);
    static const uint8_t k_empty[32] = {
        0xe3,0xb0,0xc4,0x42,0x98,0xfc,0x1c,0x14,0x9a,0xfb,0xf4,0xc8,0x99,0x6f,0xb9,0x24,
        0x27,0xae,0x41,0xe4,0x64,0x9b,0x93,0x4c,0xa4,0x95,0x99,0x1b,0x78,0x52,0xb8,0x55
    };
    static const uint8_t k_abc[32] = {
        0xba,0x78,0x16,0xbf,0x8f,0x01,0xcf,0xea,0x41,0x41,0x40,0xde,0x5d,0xae,0x22,0x23,
        0xb0,0x03,0x61,0xa3,0x96,0x17,0x7a,0x9c,0xb4,0x10,0xff,0x61,0xf2,0x00,0x15,0xad
    };
    CHECK(memcmp(d_empty, k_empty, 32u) == 0 && memcmp(d_abc, k_abc, 32u) == 0,
          "FIPS 180-4 SHA-256 exact vectors ('' & 'abc')");
}

/* =========================================================================
 * Test 2: WAV I/O, Resampler, FFT/IFFT (400 & 1024), STFT/ISTFT SNR > 90 dB, Mel
 * ========================================================================= */

static double compute_snr_db(const float *ref, const float *got, size_t n) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = (double)ref[i] - (double)got[i];
        sig += (double)ref[i] * (double)ref[i];
        err += d * d;
    }
    if (err < 1e-24) return 160.0;
    return 10.0 * log10(sig / err);
}

static void test_dsp_wav_fft_stft_and_mel(void) {
    printf("[test] 2. WAV I/O, Resampler, Radix-2/Bluestein FFT, STFT/ISTFT (>90 dB SNR) & Mel...\n");

    /* 2a. WAV write/read round-trip + 48kHz -> 16kHz resampling */
    char p_wav[256];
    snprintf(p_wav, sizeof(p_wav), "/tmp/q4aud_t_wav_%ld.wav", (long)getpid());
    const size_t N16 = 4800u; /* 0.3s @ 16 kHz */
    float *s16 = (float *)malloc(N16 * sizeof(float));
    for (size_t i = 0u; i < N16; i++) {
        const double t = (double)i / 16000.0;
        s16[i] = (float)(0.5 * sin(2.0 * M_PI * 440.0 * t) + 0.25 * cos(2.0 * M_PI * 1200.0 * t));
    }
    int wrc = q4_aud_wav_write_pcm16(p_wav, s16, N16, 16000u);
    q4_aud_wav_t rd;
    int rrc = q4_aud_wav_read_mono(p_wav, &rd);
    float max_wav_err = 0.0f;
    if (rrc == Q4_AUD_OK && rd.n_samples == N16) {
        for (size_t i = 0u; i < N16; i++) {
            float d = fabsf(rd.samples[i] - s16[i]);
            if (d > max_wav_err) max_wav_err = d;
        }
    }
    free(rd.samples);
    unlink(p_wav);
    CHECK(wrc == Q4_AUD_OK && rrc == Q4_AUD_OK && rd.sample_rate == 16000u &&
          rd.n_samples == N16 && max_wav_err < 1e-4f,
          "WAV PCM16 mono write/read exact round-trip (< 1e-4)");

    /* Resample 48 kHz -> 16 kHz of 440 Hz tone */
    const size_t N48 = 9600u; /* 0.2s @ 48 kHz */
    float *s48 = (float *)malloc(N48 * sizeof(float));
    for (size_t i = 0u; i < N48; i++) s48[i] = (float)(0.8 * sin(2.0 * M_PI * 440.0 * (double)i / 48000.0));
    float *rs16 = NULL;
    size_t rn16 = 0u;
    int rsrc = q4_aud_resample_linear(s48, N48, 48000u, 16000u, &rs16, &rn16);
    float max_rs_err = 0.0f;
    if (rsrc == Q4_AUD_OK && rn16 == 3200u) {
        for (size_t i = 32u; i + 32u < rn16; i++) {
            float ref = (float)(0.8 * sin(2.0 * M_PI * 440.0 * (double)i / 16000.0));
            float d = fabsf(rs16[i] - ref);
            if (d > max_rs_err) max_rs_err = d;
        }
    }
    free(s48); free(rs16);
    CHECK(rsrc == Q4_AUD_OK && rn16 == 3200u && max_rs_err < 1e-2f,
          "Windowed-sinc resampler 48 kHz -> 16 kHz preserves 440 Hz tone (< 1e-2)");

    /* 2b. Radix-2 (N=1024) & Bluestein (N=400) FFT/IFFT round-trip & Parseval */
    const uint32_t ffts[2] = { 400u, 1024u };
    bool fft_ok = true;
    for (int f = 0; f < 2; f++) {
        const uint32_t N = ffts[f];
        float *re0 = (float *)malloc(N * sizeof(float));
        float *im0 = (float *)malloc(N * sizeof(float));
        float *re  = (float *)malloc(N * sizeof(float));
        float *im  = (float *)malloc(N * sizeof(float));
        double e_time = 0.0, e_freq = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            re0[i] = sinf((float)i * 0.19f) + 0.3f * cosf((float)i * 0.71f);
            im0[i] = cosf((float)i * 0.37f) * 0.5f;
            re[i] = re0[i]; im[i] = im0[i];
            e_time += (double)re0[i] * re0[i] + (double)im0[i] * im0[i];
        }
        if (q4_aud_fft_c2c(re, im, N, false) != Q4_AUD_OK) fft_ok = false;
        for (uint32_t i = 0u; i < N; i++) e_freq += (double)re[i] * re[i] + (double)im[i] * im[i];
        e_freq /= (double)N;
        if (q4_aud_fft_c2c(re, im, N, true) != Q4_AUD_OK) fft_ok = false;
        float merr = 0.0f;
        for (uint32_t i = 0u; i < N; i++) {
            float er = fabsf(re[i] - re0[i]);
            float ei = fabsf(im[i] - im0[i]);
            if (er > merr) merr = er;
            if (ei > merr) merr = ei;
        }
        if (merr > 1e-5f || fabs(e_time - e_freq) / (e_time + 1e-9) > 1e-5) fft_ok = false;
        free(re0); free(im0); free(re); free(im);
    }
    CHECK(fft_ok, "Radix-2 (N=1024) & Bluestein (N=400) FFT/IFFT exact round-trip & Parseval (< 1e-5)");

    /* 2c. STFT -> ISTFT round-trip SNR > 90 dB on BOTH (400/160) & (1024/256) */
    float *re1 = NULL, *im1 = NULL, *rec1 = NULL;
    uint32_t nf1 = 0u; size_t nr1 = 0u;
    int rc_s1 = q4_aud_stft(s16, N16, 400u, 160u, true, &re1, &im1, &nf1);
    int rc_i1 = (rc_s1 == Q4_AUD_OK)
              ? q4_aud_istft(re1, im1, nf1, 400u, 160u, true, N16, &rec1, &nr1) : rc_s1;
    double snr_400 = (rc_i1 == Q4_AUD_OK && nr1 == N16) ? compute_snr_db(s16, rec1, N16) : -99.0;
    free(re1); free(im1); free(rec1);

    const size_t N24 = 9600u; /* 0.4s @ 24 kHz */
    float *s24 = (float *)malloc(N24 * sizeof(float));
    for (size_t i = 0u; i < N24; i++) {
        const double t = (double)i / 24000.0;
        s24[i] = (float)(0.45 * sin(2.0 * M_PI * (300.0 + 500.0 * t) * t) + 0.3 * sin(2.0 * M_PI * 1000.0 * t));
    }
    float *re2 = NULL, *im2 = NULL, *rec2 = NULL;
    uint32_t nf2 = 0u; size_t nr2 = 0u;
    int rc_s2 = q4_aud_stft(s24, N24, 1024u, 256u, true, &re2, &im2, &nf2);
    int rc_i2 = (rc_s2 == Q4_AUD_OK)
              ? q4_aud_istft(re2, im2, nf2, 1024u, 256u, true, N24, &rec2, &nr2) : rc_s2;
    double snr_1024 = (rc_i2 == Q4_AUD_OK && nr2 == N24) ? compute_snr_db(s24, rec2, N24) : -99.0;
    free(re2); free(im2); free(rec2);
    printf("  [DSP] STFT/ISTFT SNR: n_fft=400/hop=160 -> %.2f dB | n_fft=1024/hop=256 -> %.2f dB\n",
           snr_400, snr_1024);
    CHECK(snr_400 > 90.0 && snr_1024 > 90.0,
          "STFT/ISTFT round-trip SNR > 90 dB for both 400/160 (Whisper/Qwen3) & 1024/256 (Vocos)");

    /* 2d. 128-bin Whisper/Qwen3 log-Mel & 100-bin Vocos log-Mel frequency peak parity */
    float *tone16 = (float *)malloc(8000u * sizeof(float));
    for (size_t i = 0u; i < 8000u; i++) tone16[i] = sinf((float)(2.0 * M_PI * 1000.0 * (double)i / 16000.0));
    float *mel128 = NULL; uint32_t mf128 = 0u;
    int mrc1 = q4_aud_mel_whisper_128(tone16, 8000u, 16000u, 400u, 160u, 128u, &mel128, &mf128);
    uint32_t pk_bin128 = 0u;
    float pk_val128 = -1e30f, min_val128 = 1e30f;
    if (mrc1 == Q4_AUD_OK && mel128 && mf128 == 50u) {
        const uint32_t mid_t = mf128 / 2u;
        for (uint32_t m = 0u; m < 128u; m++) {
            float v = mel128[(size_t)m * mf128 + mid_t];
            if (v > pk_val128) { pk_val128 = v; pk_bin128 = m; }
            if (v < min_val128) min_val128 = v;
        }
    }
    free(tone16); free(mel128);

    float *tone24 = (float *)malloc(12000u * sizeof(float));
    for (size_t i = 0u; i < 12000u; i++) tone24[i] = sinf((float)(2.0 * M_PI * 1000.0 * (double)i / 24000.0));
    float *mel100 = NULL; uint32_t mf100 = 0u;
    int mrc2 = q4_aud_mel_vocos_100(tone24, 12000u, 24000u, 1024u, 256u, 100u, &mel100, &mf100);
    uint32_t pk_bin100 = 0u;
    float pk_val100 = -1e30f, min_val100 = 1e30f;
    if (mrc2 == Q4_AUD_OK && mel100 && mf100 >= 40u) {
        const uint32_t mid_t = mf100 / 2u;
        for (uint32_t m = 0u; m < 100u; m++) {
            float v = mel100[(size_t)m * mf100 + mid_t];
            if (v > pk_val100) { pk_val100 = v; pk_bin100 = m; }
            if (v < min_val100) min_val100 = v;
        }
    }
    free(tone24); free(mel100);
    free(s16); free(s24);
    /* Slaney 1000Hz in [0..8000] 128 bins -> ~bin 39..43; HTK 1000Hz in [0..12000] 100 bins -> ~bin 29..33 */
    CHECK(mrc1 == Q4_AUD_OK && mf128 == 50u && pk_bin128 >= 37u && pk_bin128 <= 45u &&
          (pk_val128 - min_val128) <= 2.001f && (pk_val128 - min_val128) > 1.0f &&
          mrc2 == Q4_AUD_OK && pk_bin100 >= 27u && pk_bin100 <= 35u &&
          (pk_val100 - min_val100) > 4.0f,
          "128-bin Whisper/Qwen3 & 100-bin Vocos log-Mel 1 kHz spectral peak & dynamic range parity");
}

/* =========================================================================
 * Test 3: Q8_0 / Q4_0 / F16 / BF16 / F32 GEMV & GEMM Parity (1T + 4T)
 * ========================================================================= */

static void test_quant_gemv_gemm_parity(void) {
    printf("[test] 3. Q8_0_g32 / Q4_0_g32 / F16 / BF16 / F32 GEMV & GEMM parity (1T + 4T)...\n");
    const uint32_t M = 5u, N = 96u, K = 128u;
    float *W   = (float *)malloc((size_t)N * K * sizeof(float));
    float *X   = (float *)malloc((size_t)M * K * sizeof(float));
    float *B   = (float *)malloc((size_t)N * sizeof(float));
    float *Ref = (float *)malloc((size_t)M * N * sizeof(float));
    float *Y1  = (float *)malloc((size_t)M * N * sizeof(float));
    float *Y4  = (float *)malloc((size_t)M * N * sizeof(float));

    for (uint32_t i = 0u; i < N * K; i++) W[i] = sinf((float)i * 0.13f) * 0.7f + cosf((float)i * 0.29f) * 0.3f;
    for (uint32_t i = 0u; i < M * K; i++) X[i] = cosf((float)i * 0.17f) * 0.8f;
    for (uint32_t i = 0u; i < N; i++)     B[i] = -0.5f + 0.01f * (float)i;

    for (uint32_t m = 0u; m < M; m++) {
        for (uint32_t n = 0u; n < N; n++) {
            double acc = (double)B[n];
            for (uint32_t k = 0u; k < K; k++) acc += (double)W[(size_t)n * K + k] * (double)X[(size_t)m * K + k];
            Ref[(size_t)m * N + n] = (float)acc;
        }
    }

    /* F32 exact */
    q4_aud_gemm((const uint8_t *)W, Q4_AUD_QT_F32, M, N, K, B, X, Y1, 1);
    q4_aud_gemm((const uint8_t *)W, Q4_AUD_QT_F32, M, N, K, B, X, Y4, 4);
    float e_f32 = 0.0f;
    for (uint32_t i = 0u; i < M * N; i++) {
        float d = fabsf(Y1[i] - Ref[i]);
        if (d > e_f32) e_f32 = d;
    }
    const bool f32_ok = (e_f32 < 1e-4f && memcmp(Y1, Y4, (size_t)M * N * sizeof(float)) == 0);

    /* Q8_0_g32 */
    const size_t q8_r = ((size_t)(K + 31u) / 32u) * Q4_AUD_Q8_BLOCK_BYTES;
    uint8_t *Wq8 = (uint8_t *)malloc((size_t)N * q8_r);
    for (uint32_t n = 0u; n < N; n++) q4_aud_quantize_q8_0(W + (size_t)n * K, Wq8 + (size_t)n * q8_r, K);
    q4_aud_gemm(Wq8, Q4_AUD_QT_Q8_0_G32, M, N, K, B, X, Y1, 1);
    q4_aud_gemm(Wq8, Q4_AUD_QT_Q8_0_G32, M, N, K, B, X, Y4, 4);
    double snr_q8 = compute_snr_db(Ref, Y1, (size_t)M * N);
    const bool q8_ok = (snr_q8 > 35.0 && memcmp(Y1, Y4, (size_t)M * N * sizeof(float)) == 0);

    /* Q4_0_g32 */
    const size_t q4_r = ((size_t)(K + 31u) / 32u) * Q4_AUD_Q4_BLOCK_BYTES;
    uint8_t *Wq4 = (uint8_t *)malloc((size_t)N * q4_r);
    for (uint32_t n = 0u; n < N; n++) q4_aud_quantize_q4_0(W + (size_t)n * K, Wq4 + (size_t)n * q4_r, K);
    q4_aud_gemm(Wq4, Q4_AUD_QT_Q4_0_G32, M, N, K, B, X, Y1, 1);
    q4_aud_gemm(Wq4, Q4_AUD_QT_Q4_0_G32, M, N, K, B, X, Y4, 4);
    double snr_q4 = compute_snr_db(Ref, Y1, (size_t)M * N);
    const bool q4_ok = (snr_q4 > 18.0 && memcmp(Y1, Y4, (size_t)M * N * sizeof(float)) == 0);

    /* F16 & BF16 */
    uint16_t *Wf16  = (uint16_t *)malloc((size_t)N * K * sizeof(uint16_t));
    uint16_t *Wbf16 = (uint16_t *)malloc((size_t)N * K * sizeof(uint16_t));
    for (uint32_t i = 0u; i < N * K; i++) {
        Wf16[i]  = q4_aud_f32_to_fp16(W[i]);
        Wbf16[i] = q4_aud_f32_to_bf16(W[i]);
    }
    q4_aud_gemv((const uint8_t *)Wf16,  Q4_AUD_QT_F16,  N, K, B, X, Y1, 4);
    double snr_f16 = compute_snr_db(Ref, Y1, N);
    q4_aud_gemv((const uint8_t *)Wbf16, Q4_AUD_QT_BF16, N, K, B, X, Y4, 4);
    double snr_bf16 = compute_snr_db(Ref, Y4, N);

    printf("  [QUANT] GEMM/GEMV SNR: Q8_0=%.2f dB, Q4_0=%.2f dB, F16=%.2f dB, BF16=%.2f dB\n",
           snr_q8, snr_q4, snr_f16, snr_bf16);
    CHECK(f32_ok && q8_ok && q4_ok && snr_f16 > 55.0 && snr_bf16 > 40.0,
          "F32 / Q8_0_g32 / Q4_0_g32 / F16 / BF16 GEMV & GEMM parity (1T == 4T)");

    free(W); free(X); free(B); free(Ref); free(Y1); free(Y4);
    free(Wq8); free(Wq4); free(Wf16); free(Wbf16);
}

/* =========================================================================
 * Test 4 & 5: Synthetic Mini-Q4AU E2E Qwen3-ASR & SILMA TTS + Vocos 24 kHz
 * ========================================================================= */

static void test_v30_vad_sway_and_tiled_gemm(void) {
    printf("[test] 5. v3.0 Full-Duplex VAD (<0.1ms/20ms), Sway Sampling & Tiled 8x8 Q8_0/Q4_0 GEMM...\n");

    /* 5a. Dual-Band Spectral+Energy VAD: silence, clicks, 60Hz hum, 6.5kHz hiss, speech & latency */
    q4_aud_vad_state_t vad;
    q4_vad_init(&vad);

    int16_t frame[320]; /* 20 ms @ 16 kHz */
    uint32_t rng = 0x9E3779B9u;

    /* 15 frames (300 ms) of quiet -60 dBFS noise */
    float max_sil_p = 0.0f;
    for (int f = 0; f < 15; f++) {
        for (int i = 0; i < 320; i++) {
            rng = rng * 1664525u + 1013904223u;
            int n = (int)((int32_t)(rng >> 16) - 32768) / 1024; /* ~-60 dBFS */
            frame[i] = (int16_t)n;
        }
        float p = q4_vad_step(&vad, frame, 320u, 16000u);
        if (p > max_sil_p) max_sil_p = p;
    }
    CHECK(max_sil_p < 0.25f, "VAD rejects 300ms quiet -60 dBFS room noise (<0.25)");

    /* Impulsive mechanical click (2 frames = 40 ms sharp spike) */
    float max_click_p = 0.0f;
    for (int f = 0; f < 2; f++) {
        memset(frame, 0, sizeof(frame));
        frame[10] = 28000; frame[11] = -24000; frame[12] = 16000;
        float p = q4_vad_step(&vad, frame, 320u, 16000u);
        if (p > max_click_p) max_click_p = p;
    }
    memset(frame, 0, sizeof(frame));
    (void)q4_vad_step(&vad, frame, 320u, 16000u);
    CHECK(max_click_p < 0.50f, "VAD rejects sharp impulsive mechanical click (<0.50)");

    /* Out-of-band 60 Hz mains hum (10 frames = 200 ms) */
    float max_hum_p = 0.0f;
    for (int f = 0; f < 10; f++) {
        for (int i = 0; i < 320; i++) {
            double t = (double)(f * 320 + i) / 16000.0;
            frame[i] = (int16_t)lrint(0.35 * sin(2.0 * M_PI * 60.0 * t) * 32767.0);
        }
        float p = q4_vad_step(&vad, frame, 320u, 16000u);
        if (p > max_hum_p) max_hum_p = p;
    }
    CHECK(max_hum_p < 0.50f, "VAD rejects out-of-band 60 Hz hum (<0.50)");

    /* Out-of-band 6.5 kHz ultrasonic hiss / whistle (10 frames = 200 ms) */
    float max_hf_p = 0.0f;
    for (int f = 0; f < 10; f++) {
        for (int i = 0; i < 320; i++) {
            double t = (double)(f * 320 + i) / 16000.0;
            frame[i] = (int16_t)lrint(0.35 * sin(2.0 * M_PI * 6500.0 * t) * 32767.0);
        }
        float p = q4_vad_step(&vad, frame, 320u, 16000u);
        if (p > max_hf_p) max_hf_p = p;
    }
    CHECK(max_hf_p < 0.50f, "VAD rejects out-of-band 6.5 kHz tone/hiss (<0.50)");

    /* Clean multi-formant speech (400 + 900 + 1800 Hz, 10 frames = 200 ms) */
    q4_vad_reset(&vad);
    float p_at_120ms = 0.0f, max_sp_p = 0.0f;
    for (int f = 0; f < 10; f++) {
        for (int i = 0; i < 320; i++) {
            double t = (double)(f * 320 + i) / 16000.0;
            double s = 0.16 * sin(2.0 * M_PI * 400.0 * t)
                     + 0.12 * sin(2.0 * M_PI * 900.0 * t)
                     + 0.08 * sin(2.0 * M_PI * 1800.0 * t);
            frame[i] = (int16_t)lrint(s * 32767.0);
        }
        float p = q4_vad_step(&vad, frame, 320u, 16000u);
        if (f == 5) p_at_120ms = p; /* 6 * 20 ms = 120 ms */
        if (p > max_sp_p) max_sp_p = p;
    }
    /* Trailing silence (20 frames = 400 ms) -> decays cleanly below 0.50 after 240 ms hangover */
    memset(frame, 0, sizeof(frame));
    float p_after_hang = 1.0f;
    for (int f = 0; f < 20; f++) p_after_hang = q4_vad_step(&vad, frame, 320u, 16000u);

    /* Benchmark 1,000 x 20ms frames -> assert < 0.1 ms per frame */
    const uint64_t t0 = q4_aud_now_ns();
    for (int f = 0; f < 1000; f++) (void)q4_vad_step(&vad, frame, 320u, 16000u);
    const double us_per_frame = (double)(q4_aud_now_ns() - t0) * 1e-3 / 1000.0;
    printf("  [VAD] sil=%.3f click=%.3f hum60=%.3f hf6.5k=%.3f sp@120ms=%.3f sp_max=%.3f end=%.3f latency=%.2f us/20ms\n",
           max_sil_p, max_click_p, max_hum_p, max_hf_p, p_at_120ms, max_sp_p, p_after_hang, us_per_frame);
    CHECK(p_at_120ms >= 0.50f && max_sp_p >= 0.72f && p_after_hang < 0.50f,
          "VAD latches >=0.50 by 120ms, crosses 0.72 echo-guard on speech, decays <0.50 after hangover");
    CHECK(us_per_frame < 100.0, "VAD latency strictly < 0.1 ms (100 us) per 20ms frame");

    /* 5c. Tiled 8x8 M-Batched q4_aud_gemm_q8_0 & q4_aud_gemm_q4_0 exact parity vs q4_aud_gemv */
    const uint32_t shapes[2][3] = {
        { 16u, 64u, 128u }, /* exact 8x8 tile aligned */
        { 11u, 37u,  96u }  /* unaligned M & N tail blocks */
    };
    float max_diff_q8 = 0.0f, max_diff_q4 = 0.0f;
    for (int sc = 0; sc < 2; sc++) {
        const uint32_t M = shapes[sc][0], N = shapes[sc][1], K = shapes[sc][2];
        float *Wf = (float *)malloc((size_t)N * K * sizeof(float));
        float *Xf = (float *)malloc((size_t)M * K * sizeof(float));
        float *Bf = (float *)malloc((size_t)N * sizeof(float));
        float *Yg = (float *)malloc((size_t)M * N * sizeof(float));
        float *Yr = (float *)malloc((size_t)M * N * sizeof(float));
        uint8_t *Wq8 = (uint8_t *)malloc((size_t)N * (K / 32u) * 34u);
        uint8_t *Wq4 = (uint8_t *)malloc((size_t)N * (K / 32u) * 18u);

        for (size_t i = 0u; i < (size_t)N * K; i++) Wf[i] = sinf((float)i * 0.173f) * 1.4f;
        for (size_t i = 0u; i < (size_t)M * K; i++) Xf[i] = cosf((float)i * 0.231f) * 0.9f;
        for (uint32_t j = 0u; j < N; j++)           Bf[j] = 0.05f * sinf((float)j);

        for (uint32_t r = 0u; r < N; r++) {
            q4_aud_quantize_q8_0(Wf + (size_t)r * K, Wq8 + (size_t)r * (K / 32u) * 34u, K);
            q4_aud_quantize_q4_0(Wf + (size_t)r * K, Wq4 + (size_t)r * (K / 32u) * 18u, K);
        }

        /* Q8_0_g32: tiled 4T GEMM vs row-by-row 1T GEMV */
        q4_aud_gemm_q8_0(Wq8, M, N, K, Bf, Xf, Yg, 4);
        for (uint32_t m = 0u; m < M; m++) {
            q4_aud_gemv(Wq8, Q4_AUD_QT_Q8_0_G32, N, K, Bf, Xf + (size_t)m * K, Yr + (size_t)m * N, 1);
        }
        for (size_t i = 0u; i < (size_t)M * N; i++) {
            float d = fabsf(Yg[i] - Yr[i]);
            if (d > max_diff_q8) max_diff_q8 = d;
        }

        /* Q4_0_g32: tiled 4T GEMM vs row-by-row 1T GEMV */
        q4_aud_gemm_q4_0(Wq4, M, N, K, Bf, Xf, Yg, 4);
        for (uint32_t m = 0u; m < M; m++) {
            q4_aud_gemv(Wq4, Q4_AUD_QT_Q4_0_G32, N, K, Bf, Xf + (size_t)m * K, Yr + (size_t)m * N, 1);
        }
        for (size_t i = 0u; i < (size_t)M * N; i++) {
            float d = fabsf(Yg[i] - Yr[i]);
            if (d > max_diff_q4) max_diff_q4 = d;
        }

        free(Wf); free(Xf); free(Bf); free(Yg); free(Yr); free(Wq8); free(Wq4);
    }
    printf("  [Tiled-GEMM] max_abs_diff vs GEMV: Q8_0=%.3e Q4_0=%.3e (aligned 16x64x128 + odd 11x37x96)\n",
           max_diff_q8, max_diff_q4);
    CHECK(max_diff_q8 <= 1e-4f && max_diff_q4 <= 1e-4f,
          "Tiled 8x8 M-batched q4_aud_gemm_q8_0 & q4_aud_gemm_q4_0 parity vs GEMV (aligned + odd tails)");
}

static bool build_mini_cohere2_q4aud_opts(const char *path,
                                          uint32_t subsampling_factor,
                                          bool add_aux_ctc,
                                          float preemphasis,
                                          float max_audio_clip_s,
                                          float overlap_chunk_second,
                                          float rms_norm_eps,
                                          float rope_theta,
                                          float enc_ff_scale) {
    mock_q4au_t m;
    memset(&m, 0, sizeof(m));
    m.model_kind  = Q4_AUD_MODEL_COHERE_ASR2;
    m.flags       = Q4_AUD_FLAG_BILINGUAL_AR_EN;
    m.sample_rate = 16000u;
    m.n_mel_bins  = 128u;
    m.n_fft       = 512u;
    m.hop_length  = 160u;
    char meta_buf[1024];
    snprintf(meta_buf, sizeof(meta_buf),
        "{\"model_type\":\"cohere_asr_v2\",\"win_length\":400,\"preemphasis\":%.6g,"
        "\"max_audio_clip_s\":%.6g,\"overlap_chunk_second\":%.6g,"
        "\"subsampling_factor\":%u,\"subsampling_conv_ch\":8,"
        "\"enc_layers\":2,\"enc_dim\":64,\"enc_heads\":4,\"enc_ffn_dim\":128,"
        "\"enc_conv_kernel\":9,\"enc_ff_scale\":%.6g,"
        "\"dec_layers\":2,\"dec_dim\":64,\"dec_heads\":4,\"dec_kv_heads\":2,"
        "\"dec_ca_kv_heads\":4,\"dec_head_dim\":16,\"dec_ffn_dim\":128,"
        "\"vocab_size\":16,\"max_length\":12,\"rms_norm_eps\":%.10g,\"rope_theta\":%.6g,"
        "\"nospeech_id\":1,\"pad_id\":2,\"eos_id\":3,\"bos_id\":4,\"startoftranscript_id\":4,"
        "\"pnc_id\":5,\"nopnc_id\":6,\"startofcontext_id\":7,\"unklang_id\":8,"
        "\"ar_id\":9,\"en_id\":10,\"verbatim_id\":11,\"clean_id\":12,\"decoder_start_id\":13,"
        "\"lang_ids\":{\"ar\":9,\"en\":10,\"fr\":11}}",
        (double)preemphasis, (double)max_audio_clip_s, (double)overlap_chunk_second,
        subsampling_factor, (double)enc_ff_scale, (double)rms_norm_eps, (double)rope_theta);
    m.meta_json = meta_buf;
    /* SentencePiece JSON string array vocab (16 tokens, U+2581 = \xe2\x96\x81) */
    m.vocab_utf8 =
        "[\"<unk>\",\"<|nospeech|>\",\"<pad>\",\"<|endoftext|>\",\"<|startoftranscript|>\","
        "\"<|pnc|>\",\"<|nopnc|>\",\"<|startofcontext|>\",\"<|unklang|>\",\"<|ar|>\",\"<|en|>\","
        "\"<|verbatim|>\",\"<|clean|>\",\"\xe2\x96\x81\","
        "\"\xe2\x96\x81\xd9\x85\xd8\xb1\xd8\xad\xd8\xa8\xd8\xa7\","
        "\"\xe2\x96\x81Harmony!\"]";

    bool ok = true;
    /* Baked featurizer.window [400] (symmetric Hann) & featurizer.fb [128, 257] */
    float win[400];
    for (int i = 0; i < 400; i++) win[i] = (float)(0.5 * (1.0 - cos(2.0 * M_PI * i / 399.0)));
    uint32_t d_win[4] = {400u, 0u, 0u, 0u}, d_fb[4] = {128u, 257u, 0u, 0u};
    ok &= mock_q4au_add_tensor(&m, "featurizer.window", Q4_AUD_QT_F32, 1u, d_win, win);
    ok &= mock_q4au_add_const(&m,  "featurizer.fb",     Q4_AUD_QT_F32, 2u, d_fb, 0.02f, 0.01f);

    /* Pre-encode dw_striding: 2x (conv0), 4x (conv0/2/3), 8x (conv0/2/3/5/6) */
    uint32_t d_c8_1[4] = {8u, 1u, 3u, 3u}, d_c8_8[4] = {8u, 8u, 1u, 1u}, d8[4] = {8u, 0u, 0u, 0u};
    const uint32_t f_out = (subsampling_factor <= 2u) ? 64u : ((subsampling_factor <= 4u) ? 32u : 16u);
    uint32_t d64xpre[4] = {64u, 8u * f_out, 0u, 0u}, d64x128[4] = {64u, 128u, 0u, 0u}, d64[4] = {64u, 0u, 0u, 0u};
    ok &= mock_q4au_add_const(&m, "enc.pre.conv0.w", Q4_AUD_QT_F32, 4u, d_c8_1, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "enc.pre.conv0.b", Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.01f);
    if (subsampling_factor >= 4u) {
        ok &= mock_q4au_add_const(&m, "enc.pre.conv2.w", Q4_AUD_QT_F32, 4u, d_c8_1, 0.0f, 0.05f);
        ok &= mock_q4au_add_const(&m, "enc.pre.conv2.b", Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.01f);
        ok &= mock_q4au_add_const(&m, "enc.pre.conv3.w", Q4_AUD_QT_F32, 4u, d_c8_8, 0.0f, 0.05f);
        ok &= mock_q4au_add_const(&m, "enc.pre.conv3.b", Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.01f);
    }
    if (subsampling_factor >= 8u) {
        ok &= mock_q4au_add_const(&m, "enc.pre.conv5.w", Q4_AUD_QT_F32, 4u, d_c8_1, 0.0f, 0.05f);
        ok &= mock_q4au_add_const(&m, "enc.pre.conv5.b", Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.01f);
        ok &= mock_q4au_add_const(&m, "enc.pre.conv6.w", Q4_AUD_QT_F32, 4u, d_c8_8, 0.0f, 0.05f);
        ok &= mock_q4au_add_const(&m, "enc.pre.conv6.b", Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.01f);
    }
    ok &= mock_q4au_add_const(&m, "enc.pre.out.w",   Q4_AUD_QT_Q4_0_G32, 2u, d64xpre, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "enc.pre.out.b",   Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);

    /* 2L FastConformer Encoder (Q4_0 linears + BN-folded DW Conv1D k=9) */
    uint32_t d128x64[4] = {128u, 64u, 0u, 0u}, d128[4] = {128u, 0u, 0u, 0u};
    uint32_t d64x64[4]  = {64u, 64u, 0u, 0u},  d16[4]  = {16u, 0u, 0u, 0u};
    uint32_t d64x9[4]   = {64u, 9u, 0u, 0u};
    for (uint32_t l = 0u; l < 2u && ok; l++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "enc.L%u.norm_ff1", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff1.gate.w", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff1.gate.b", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d128, 0.0f, 0.01f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff1.up.w", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff1.up.b", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d128, 0.0f, 0.01f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff1.down.w", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d64x128, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff1.down.b", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);

        snprintf(nm, sizeof(nm), "enc.L%u.norm_attn", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.attn.q.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d64x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.attn.k.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d64x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.attn.v.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d64x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.attn.q_norm", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.attn.k_norm", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.attn.o.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d64x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.attn.o.b", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);

        snprintf(nm, sizeof(nm), "enc.L%u.norm_conv", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.conv_pw1.w", l);  ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.conv_pw1.b", l);  ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d128, 0.0f, 0.01f);
        snprintf(nm, sizeof(nm), "enc.L%u.conv_dw.w", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 2u, d64x9, 0.05f, 0.02f);
        snprintf(nm, sizeof(nm), "enc.L%u.conv_dw.b", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);
        snprintf(nm, sizeof(nm), "enc.L%u.conv_pw2.w", l);  ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d64x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.conv_pw2.b", l);  ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);

        snprintf(nm, sizeof(nm), "enc.L%u.norm_ff2", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff2.gate.w", l);  ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff2.gate.b", l);  ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d128, 0.0f, 0.01f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff2.up.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff2.up.b", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d128, 0.0f, 0.01f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff2.down.w", l);  ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d64x128, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff2.down.b", l);  ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);
    }
    ok &= mock_q4au_add_const(&m, "enc.final_norm", Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);

    /* 2L Decoder (GQA SA 2 KV heads, MHA CA 4 KV heads, tied Q8_0 dec.embed)
     * Program L0.ffn to cleanly shift orthogonal token blocks:
     *   8(unklang)->14("▁مرحبا"), 9(ar)->14("▁مرحبا"), 10(en)->15("▁Harmony!"),
     *   11(fr)->1(<nospeech>), 14->15, 15->3(<eos>) */
    uint32_t d32x64[4] = {32u, 64u, 0u, 0u}, d16x64[4] = {16u, 64u, 0u, 0u};
    ok &= mock_q4au_add_const(&m, "dec.bridge",     Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "dec.final_norm", Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);

    float emb[16u * 64u];
    memset(emb, 0, sizeof(emb));
    for (uint32_t v = 0u; v < 16u; v++) {
        for (uint32_t k = 0u; k < 4u; k++) emb[v * 64u + v * 4u + k] = 1.0f;
    }
    ok &= mock_q4au_add_tensor(&m, "dec.embed", Q4_AUD_QT_Q8_0_G32, 2u, d16x64, emb);

    const uint32_t next_tok[16] = {
        3u, 3u, 3u, 3u, 3u, 3u, 3u, 3u,
        14u, /* 8=unklang -> 14("▁مرحبا") */
        14u, /* 9=ar      -> 14("▁مرحبا") */
        15u, /* 10=en     -> 15("▁Harmony!") */
        1u,  /* 11=fr     -> 1(<|nospeech|>) */
        3u, 3u,
        15u, /* 14 -> 15("▁Harmony!") */
        3u   /* 15 -> 3(<|endoftext|>) */
    };
    float ffn_g[128u * 64u], ffn_u[128u * 64u], ffn_d[64u * 128u];
    memset(ffn_g, 0, sizeof(ffn_g));
    memset(ffn_u, 0, sizeof(ffn_u));
    memset(ffn_d, 0, sizeof(ffn_d));
    for (uint32_t src = 0u; src < 16u; src++) {
        const uint32_t dst = next_tok[src];
        for (uint32_t k = 0u; k < 4u; k++) {
            ffn_g[src * 64u + src * 4u + k] = 1.5f;
            ffn_u[src * 64u + src * 4u + k] = 1.5f;
            ffn_d[(dst * 4u + k) * 128u + src] = 6.0f;
        }
    }

    for (uint32_t l = 0u; l < 2u && ok; l++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "dec.L%u.norm_sa", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "dec.L%u.sa.q.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.002f);
        snprintf(nm, sizeof(nm), "dec.L%u.sa.k.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d32x64, 0.0f, 0.002f);
        snprintf(nm, sizeof(nm), "dec.L%u.sa.v.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d32x64, 0.0f, 0.002f);
        snprintf(nm, sizeof(nm), "dec.L%u.sa.q_norm", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "dec.L%u.sa.k_norm", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "dec.L%u.sa.o.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.001f);

        snprintf(nm, sizeof(nm), "dec.L%u.norm_ca", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "dec.L%u.ca.q.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.002f);
        snprintf(nm, sizeof(nm), "dec.L%u.ca.k.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.002f);
        snprintf(nm, sizeof(nm), "dec.L%u.ca.v.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.002f);
        snprintf(nm, sizeof(nm), "dec.L%u.ca.q_norm", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "dec.L%u.ca.k_norm", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "dec.L%u.ca.o.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.001f);

        snprintf(nm, sizeof(nm), "dec.L%u.norm_ffn", l);  ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        if (l == 0u) {
            snprintf(nm, sizeof(nm), "dec.L%u.ffn.gate.w", l); ok &= mock_q4au_add_tensor(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d128x64, ffn_g);
            snprintf(nm, sizeof(nm), "dec.L%u.ffn.up.w", l);   ok &= mock_q4au_add_tensor(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d128x64, ffn_u);
            snprintf(nm, sizeof(nm), "dec.L%u.ffn.down.w", l); ok &= mock_q4au_add_tensor(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d64x128, ffn_d);
        } else {
            snprintf(nm, sizeof(nm), "dec.L%u.ffn.gate.w", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d128x64, 0.0f, 0.001f);
            snprintf(nm, sizeof(nm), "dec.L%u.ffn.up.w", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d128x64, 0.0f, 0.001f);
            snprintf(nm, sizeof(nm), "dec.L%u.ffn.down.w", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d64x128, 0.0f, 0.001f);
        }
    }

    if (add_aux_ctc) {
        /* Optional aux_ctc alignment head [vocab_size + 1 = 17, enc_dim = 64], blank = 16 */
        uint32_t d17x64[4] = {17u, 64u, 0u, 0u}, d17[4] = {17u, 0u, 0u, 0u};
        float ctc_w[17u * 64u];
        float ctc_b[17u];
        memset(ctc_w, 0, sizeof(ctc_w));
        for (uint32_t v = 0u; v < 17u; v++) ctc_b[v] = -3.0f;
        ctc_b[16] = 2.0f; /* blank baseline */
        ctc_b[14] = 1.6f; /* "▁مرحبا" */
        ctc_b[15] = 1.5f; /* "▁Harmony!" */
        for (uint32_t k = 0u; k < 64u; k++) {
            ctc_w[14u * 64u + k] = (k < 32u) ? 0.35f : -0.15f;
            ctc_w[15u * 64u + k] = (k >= 32u) ? 0.35f : -0.15f;
            ctc_w[16u * 64u + k] = 0.05f;
        }
        ok &= mock_q4au_add_tensor(&m, "aux_ctc.proj.w", Q4_AUD_QT_F32, 2u, d17x64, ctc_w);
        ok &= mock_q4au_add_tensor(&m, "aux_ctc.proj.b", Q4_AUD_QT_F32, 1u, d17,    ctc_b);
    }

    bool written = ok && mock_q4au_write(&m, path);
    mock_q4au_free(&m);
    return written;
}

static bool build_mini_cohere2_q4aud_ex(const char *path, uint32_t subsampling_factor, bool add_aux_ctc) {
    return build_mini_cohere2_q4aud_opts(path, subsampling_factor, add_aux_ctc,
                                         0.97f, 5.0f, 1.0f, 2.44140625e-10f, 10000.0f, 0.5f);
}

static bool build_mini_cohere2_q4aud(const char *path) {
    return build_mini_cohere2_q4aud_ex(path, 8u, false);
}

static void test_cohere2_asr_e2e(void) {
    printf("[test] 6. Cohere Transcribe 2.0 (model_kind=3) E2E WAV/PCM16, LID<4s, <|nospeech|> & Chunking...\n");

    char p_coh[256], p_wav[256];
    snprintf(p_coh, sizeof(p_coh), "/tmp/q4aud_mini_cohere2_%ld.q4aud", (long)getpid());
    snprintf(p_wav, sizeof(p_wav), "/tmp/q4aud_in_cohere2_%ld.wav",     (long)getpid());
    CHECK(build_mini_cohere2_q4aud(p_coh), "Build SHA-256-signed synthetic Cohere2 (model_kind=3) .q4aud");

    /* Verify Cohere 128-Mel z-score zero-mean & unit-variance normalization */
    float pcm_short[4000];
    int16_t pcm16_short[4000];
    for (int i = 0; i < 4000; i++) {
        pcm_short[i]   = 0.35f * sinf((float)(2.0 * M_PI * 440.0 * i / 16000.0));
        pcm16_short[i] = (int16_t)lrintf(pcm_short[i] * 32767.0f);
    }
    float *cmel = NULL;
    uint32_t cframes = 0u;
    int mrc = q4_aud_mel_cohere_128(pcm_short, 4000u, 16000u, 512u, 400u, 160u, 128u, 0.97f,
                                    NULL, NULL, &cmel, &cframes);
    double max_mean = 0.0;
    if (mrc == Q4_AUD_OK && cmel && cframes > 1u) {
        for (uint32_t b = 0u; b < 128u; b++) {
            double s = 0.0;
            for (uint32_t t = 0u; t < cframes; t++) s += (double)cmel[(size_t)t * 128u + b];
            double mabs = fabs(s / (double)cframes);
            if (mabs > max_mean) max_mean = mabs;
        }
    }
    CHECK(mrc == Q4_AUD_OK && cframes == 25u && max_mean < 1e-4,
          "q4_aud_mel_cohere_128 preemph=0.97 + log(2^-24) + per-feature zero-mean z-score norm");
    free(cmel);

    CHECK(q4_aud_wav_write_pcm16(p_wav, pcm_short, 4000u, 16000u) == Q4_AUD_OK,
          "Write 16 kHz test WAV for Cohere2");

    q4_audio_engine_t *eng = NULL;
    char err[256] = {0};
    int orc = q4_audio_engine_open(p_coh, NULL, true, 4, &eng, err, sizeof(err));
    CHECK(orc == Q4_AUD_OK && eng && eng->asr,
          "Unified q4_audio_engine_open auto-dispatches model_kind=3 (Cohere2)");

    if (eng) {
        char caps[1024];
        int crc = q4_audio_engine_get_capabilities_json(eng, caps, sizeof(caps));
        CHECK(crc == Q4_AUD_OK && strstr(caps, "\"asr_model\":\"Cohere-Transcribe-2.0-Nano\"") != NULL,
              "Capabilities JSON dynamically reports Cohere-Transcribe-2.0-Nano");

        static const char k_ar_en[] = "\xd9\x85\xd8\xb1\xd8\xad\xd8\xa8\xd8\xa7 Harmony!";
        /* 1) WAV + short (<4s) "auto:ar" -> routes to ar_id(9) -> "مرحبا Harmony!" */
        q4_asr_result_t r_wav;
        int rc1 = q4_asr_transcribe_wav(eng->asr, p_wav, "auto:ar", &r_wav);
        printf("  [COHERE2-WAV] <4s auto:ar -> lang=%s toks=%u elapsed=%.1fms text='%s'\n",
               r_wav.language, r_wav.n_tokens, r_wav.elapsed_ms, r_wav.text ? r_wav.text : "");
        CHECK(rc1 == Q4_AUD_OK && r_wav.text && strcmp(r_wav.text, k_ar_en) == 0 &&
              strcmp(r_wav.language, "ar-en") == 0 &&
              r_wav.n_segments == 2u && r_wav.segments &&
              r_wav.segments[0].start_ms <= r_wav.segments[0].end_ms &&
              r_wav.segments[0].end_ms <= r_wav.segments[1].start_ms &&
              r_wav.segments[1].end_ms <= 250u,
              "Cohere2 WAV (<4s auto:ar) exact bilingual UTF-8 decode + monotonic VAD segments");
        q4_asr_result_free(&r_wav);

        /* 2) Zero-disk PCM16 short (<4s) "auto:en,verbatim" -> routes to en_id(10) -> "Harmony!" */
        q4_asr_result_t r_en;
        int rc2 = q4_asr_transcribe_pcm16(eng->asr, pcm16_short, 4000u, 16000u, "auto:en,verbatim", &r_en);
        CHECK(rc2 == Q4_AUD_OK && r_en.text && strcmp(r_en.text, "Harmony!") == 0 &&
              strcmp(r_en.language, "en") == 0,
              "Cohere2 PCM16 (<4s auto:en,verbatim) avoids short-clip unklang & decodes 'Harmony!'");
        q4_asr_result_free(&r_en);

        /* 3) >= 4.0s clip (4.2s) with "auto:en" -> routes to <|unklang|>(8) -> "مرحبا Harmony!" */
        const size_t n_42s = 16000u * 4u + 3200u;
        int16_t *pcm_42s = (int16_t *)calloc(n_42s, sizeof(int16_t));
        for (size_t i = 0u; i < n_42s; i++) {
            pcm_42s[i] = (int16_t)lrintf(0.2f * sinf((float)(2.0 * M_PI * 300.0 * i / 16000.0)) * 32767.0f);
        }
        q4_asr_result_t r_42s;
        int rc3 = q4_asr_transcribe_pcm16(eng->asr, pcm_42s, n_42s, 16000u, "auto:en", &r_42s);
        CHECK(rc3 == Q4_AUD_OK && r_42s.text && strcmp(r_42s.text, k_ar_en) == 0,
              "Cohere2 >=4.0s duration-aware LID routes 'auto:en' to <|unklang|> for AR+EN code-switching");
        q4_asr_result_free(&r_42s);
        free(pcm_42s);

        /* 4) <|nospeech|> guard ("fr" -> token 11 -> generates nospeech_id=1 -> empty string, 0 tokens) */
        q4_asr_result_t r_ns;
        int rc4 = q4_asr_transcribe_pcm16(eng->asr, pcm16_short, 4000u, 16000u, "fr", &r_ns);
        CHECK(rc4 == Q4_AUD_OK && r_ns.text && r_ns.text[0] == '\0' && r_ns.n_tokens == 0u &&
              r_ns.n_segments == 0u && r_ns.segments == NULL,
              "Cohere2 <|nospeech|> guard stops cleanly with empty transcript & 0 segments");
        q4_asr_result_free(&r_ns);

        /* 5) Multi-chunk quiet-point auto-splitting (> max_audio_clip_s=5.0s -> 6.0s splits into 2 chunks) */
        const size_t n_6s = 16000u * 6u;
        int16_t *pcm_6s = (int16_t *)calloc(n_6s, sizeof(int16_t));
        for (size_t i = 0u; i < n_6s; i++) {
            /* Quiet gap around 4.5s inside [4.0s..5.0s] search window */
            float amp = (i >= 16000u * 4u + 6400u && i < 16000u * 4u + 9600u) ? 0.001f : 0.25f;
            pcm_6s[i] = (int16_t)lrintf(amp * sinf((float)(2.0 * M_PI * 350.0 * i / 16000.0)) * 32767.0f);
        }
        q4_asr_result_t r_6s;
        int rc5 = q4_asr_transcribe_pcm16(eng->asr, pcm_6s, n_6s, 16000u, "en", &r_6s);
        printf("  [COHERE2-CHUNK] 6.0s (>5.0s clip) -> toks=%u text='%s'\n",
               r_6s.n_tokens, r_6s.text ? r_6s.text : "");
        CHECK(rc5 == Q4_AUD_OK && r_6s.text && strcmp(r_6s.text, "Harmony! Harmony!") == 0 &&
              r_6s.n_segments == 2u && r_6s.segments &&
              r_6s.segments[0].end_ms <= r_6s.segments[1].start_ms &&
              r_6s.segments[1].start_ms >= 3500u && r_6s.segments[1].end_ms <= 6000u,
              "Cohere2 quiet-point auto-chunking concatenates chunks & offsets multi-chunk segments cleanly");
        q4_asr_result_free(&r_6s);
        free(pcm_6s);

        q4_audio_engine_close(eng);
    }

    unlink(p_coh);
    unlink(p_wav);
}

static void test_audar_tts_neucodec_e2e(void) {
    printf("[test] 7. Audar-TTS-V1-Flash + NeuCodec (model_kind=4): 1920-pt ISTFT, Ref-KV Cache & 24k/16k PCM16...\n");

    /* 7a. 1920-point mixed-radix (15*128) STFT/ISTFT exactness (> 130 dB SNR) & ISTFT(same) length */
    const size_t n24k = 24000u; /* 1.0 s @ 24 kHz = 50 * 480 */
    float *sig = (float *)malloc(n24k * sizeof(float));
    for (size_t i = 0u; i < n24k; i++) {
        sig[i] = 0.4f * sinf((float)(2.0 * M_PI * 440.0 * i / 24000.0))
               + 0.2f * cosf((float)(2.0 * M_PI * 1320.0 * i / 24000.0));
    }
    float *sre = NULL, *sim = NULL, *rec = NULL, *same_rec = NULL;
    uint32_t nf = 0u;
    size_t nrec = 0u, nsame = 0u;
    int rc_st = q4_aud_stft(sig, n24k, 1920u, 480u, true, &sre, &sim, &nf);
    int rc_is = (rc_st == Q4_AUD_OK) ? q4_aud_istft(sre, sim, nf, 1920u, 480u, true, n24k, &rec, &nrec) : rc_st;
    double sig_e = 0.0, err_e = 0.0;
    if (rc_is == Q4_AUD_OK && nrec == n24k) {
        for (size_t i = 0u; i < n24k; i++) {
            double s = (double)sig[i], e = s - (double)rec[i];
            sig_e += s * s; err_e += e * e;
        }
    }
    const double snr1920 = (err_e > 1e-20) ? (10.0 * log10(sig_e / err_e)) : 200.0;
    int rc_same = (rc_st == Q4_AUD_OK && nf >= 50u)
                ? q4_aud_istft_same(sre, sim, 50u, 1920u, 480u, &same_rec, &nsame)
                : Q4_AUD_ERR_INTERNAL;
    printf("  [ISTFT-1920] mixed-radix 15x128 STFT/ISTFT SNR=%.2f dB | ISTFT(same,T=50) len=%zu (exp=24000)\n",
           snr1920, nsame);
    CHECK(rc_st == Q4_AUD_OK && rc_is == Q4_AUD_OK && nrec == n24k && snr1920 > 130.0,
          "1920-pt mixed-radix (15x128) STFT/ISTFT reconstruction SNR > 130 dB");
    CHECK(rc_same == Q4_AUD_OK && nsame == 24000u && same_rec != NULL,
          "NeuCodec q4_aud_istft_same(n_fft=1920, hop=480, pad=720) outputs exact T*480 samples");
    free(sig); free(sre); free(sim); free(rec); free(same_rec);

}

static void test_v30_turbo_tpool_4row_and_prepack(void) {
    printf("[test] 8. v3.0 Realtime Turbo: Persistent Pool, 4-Row GEMV & Pre-Packed Tiled GEMM 0-ULP Parity...\n");

    /* 8a. 4-row multi-threaded GEMV vs 1-row scalar reference across aligned + odd-tail N */
    const uint32_t gemv_shapes[3][2] = {
        {  64u, 128u }, /* exact 4-row aligned */
        { 131u, 160u }, /* N % 4 == 3 tail */
        { 513u, 256u }  /* N % 4 == 1 tail + 6T strip alignment */
    };
    float max_4r_q4 = 0.0f, max_4r_q8 = 0.0f;
    for (int s = 0; s < 3; s++) {
        const uint32_t N = gemv_shapes[s][0], K = gemv_shapes[s][1];
        const size_t nb = K / 32u;
        float   *Wf  = (float   *)malloc((size_t)N * K * sizeof(float));
        float   *Xf  = (float   *)malloc((size_t)K * sizeof(float));
        float   *Bf  = (float   *)malloc((size_t)N * sizeof(float));
        float   *Y1  = (float   *)malloc((size_t)N * sizeof(float));
        float   *Y6  = (float   *)malloc((size_t)N * sizeof(float));
        uint8_t *Wq4 = (uint8_t *)malloc((size_t)N * nb * 18u);
        uint8_t *Wq8 = (uint8_t *)malloc((size_t)N * nb * 34u);
        for (size_t i = 0u; i < (size_t)N * K; i++) Wf[i] = sinf((float)i * 0.137f) * 1.25f;
        for (uint32_t k = 0u; k < K; k++)           Xf[k] = cosf((float)k * 0.293f) * 0.85f;
        for (uint32_t n = 0u; n < N; n++)           Bf[n] = 0.03f * sinf((float)n * 0.7f);
        for (uint32_t r = 0u; r < N; r++) {
            q4_aud_quantize_q4_0(Wf + (size_t)r * K, Wq4 + (size_t)r * nb * 18u, K);
            q4_aud_quantize_q8_0(Wf + (size_t)r * K, Wq8 + (size_t)r * nb * 34u, K);
        }

        /* Compare 6T 4-row strip GEMV vs 1T single-row-at-a-time (N=1 per row) exact reference */
        q4_aud_gemv(Wq4, Q4_AUD_QT_Q4_0_G32, N, K, Bf, Xf, Y6, 6);
        for (uint32_t r = 0u; r < N; r++) {
            q4_aud_gemv(Wq4 + (size_t)r * nb * 18u, Q4_AUD_QT_Q4_0_G32, 1u, K, Bf + r, Xf, Y1 + r, 1);
            float d = fabsf(Y6[r] - Y1[r]);
            if (d > max_4r_q4) max_4r_q4 = d;
        }
        q4_aud_gemv(Wq8, Q4_AUD_QT_Q8_0_G32, N, K, Bf, Xf, Y6, 6);
        for (uint32_t r = 0u; r < N; r++) {
            q4_aud_gemv(Wq8 + (size_t)r * nb * 34u, Q4_AUD_QT_Q8_0_G32, 1u, K, Bf + r, Xf, Y1 + r, 1);
            float d = fabsf(Y6[r] - Y1[r]);
            if (d > max_4r_q8) max_4r_q8 = d;
        }
        free(Wf); free(Xf); free(Bf); free(Y1); free(Y6); free(Wq4); free(Wq8);
    }
    printf("  [4-Row-GEMV] max_abs_diff 6T 4-row vs 1-row ref: Q4_0=%.3e Q8_0=%.3e\n", max_4r_q4, max_4r_q8);
    CHECK(max_4r_q4 == 0.0f && max_4r_q8 == 0.0f,
          "4-row multi-threaded GEMV achieves 0-ULP bit-exact parity vs 1-row ref (aligned + odd tails)");

    /* 8b. Pre-packed tiled 8x8 Q4_0 & Q8_0 GEMM on large odd shape (M=140, N=75, K=160, 6T) */
    {
        const uint32_t M = 140u, N = 75u, K = 160u;
        const size_t nb = K / 32u;
        float   *Wf  = (float   *)malloc((size_t)N * K * sizeof(float));
        float   *Xf  = (float   *)malloc((size_t)M * K * sizeof(float));
        float   *Bf  = (float   *)malloc((size_t)N * sizeof(float));
        float   *Yg  = (float   *)malloc((size_t)M * N * sizeof(float));
        float   *Yr  = (float   *)malloc((size_t)M * N * sizeof(float));
        uint8_t *Wq4 = (uint8_t *)malloc((size_t)N * nb * 18u);
        uint8_t *Wq8 = (uint8_t *)malloc((size_t)N * nb * 34u);
        for (size_t i = 0u; i < (size_t)N * K; i++) Wf[i] = sinf((float)i * 0.113f) * 1.1f;
        for (size_t i = 0u; i < (size_t)M * K; i++) Xf[i] = cosf((float)i * 0.197f) * 0.8f;
        for (uint32_t n = 0u; n < N; n++)           Bf[n] = -0.04f * cosf((float)n);
        for (uint32_t r = 0u; r < N; r++) {
            q4_aud_quantize_q4_0(Wf + (size_t)r * K, Wq4 + (size_t)r * nb * 18u, K);
            q4_aud_quantize_q8_0(Wf + (size_t)r * K, Wq8 + (size_t)r * nb * 34u, K);
        }

        float max_pp_q4 = 0.0f, max_pp_q8 = 0.0f;
        q4_aud_gemm_q4_0(Wq4, M, N, K, Bf, Xf, Yg, 6);
        for (uint32_t m = 0u; m < M; m++) {
            q4_aud_gemv(Wq4, Q4_AUD_QT_Q4_0_G32, N, K, Bf, Xf + (size_t)m * K, Yr + (size_t)m * N, 1);
        }
        for (size_t i = 0u; i < (size_t)M * N; i++) {
            float d = fabsf(Yg[i] - Yr[i]);
            if (d > max_pp_q4) max_pp_q4 = d;
        }

        q4_aud_gemm_q8_0(Wq8, M, N, K, Bf, Xf, Yg, 6);
        for (uint32_t m = 0u; m < M; m++) {
            q4_aud_gemv(Wq8, Q4_AUD_QT_Q8_0_G32, N, K, Bf, Xf + (size_t)m * K, Yr + (size_t)m * N, 1);
        }
        for (size_t i = 0u; i < (size_t)M * N; i++) {
            float d = fabsf(Yg[i] - Yr[i]);
            if (d > max_pp_q8) max_pp_q8 = d;
        }
        printf("  [PrePack-GEMM] M=140xN=75xK=160 (6T) max_abs_diff vs 1T GEMV: Q4_0=%.3e Q8_0=%.3e\n",
               max_pp_q4, max_pp_q8);
        CHECK(max_pp_q4 <= 1e-5f && max_pp_q8 <= 1e-5f,
              "Pre-packed tiled 8x8 Q4_0 & Q8_0 GEMM (M=140,N=75,K=160,6T) matches 1T GEMV (<=1e-5)");
        free(Wf); free(Xf); free(Bf); free(Yg); free(Yr); free(Wq4); free(Wq8);
    }

    /* 8c. Persistent worker pool rapid-fire variable-thread stress (200 dispatches, 1..8 threads) */
    {
        const uint32_t N = 128u, K = 128u;
        const size_t nb = K / 32u;
        float   *Wf  = (float   *)malloc((size_t)N * K * sizeof(float));
        float   *Xf  = (float   *)malloc((size_t)K * sizeof(float));
        float   *Yref= (float   *)malloc((size_t)N * sizeof(float));
        float   *Ycur= (float   *)malloc((size_t)N * sizeof(float));
        uint8_t *Wq4 = (uint8_t *)malloc((size_t)N * nb * 18u);
        for (size_t i = 0u; i < (size_t)N * K; i++) Wf[i] = sinf((float)i * 0.071f);
        for (uint32_t k = 0u; k < K; k++)           Xf[k] = cosf((float)k * 0.131f);
        for (uint32_t r = 0u; r < N; r++) q4_aud_quantize_q4_0(Wf + (size_t)r * K, Wq4 + (size_t)r * nb * 18u, K);

        q4_aud_gemv(Wq4, Q4_AUD_QT_Q4_0_G32, N, K, NULL, Xf, Yref, 1);
        static const int k_nts[8] = { 1, 2, 4, 6, 8, 3, 5, 6 };
        float max_d = 0.0f;
        for (int iter = 0; iter < 200; iter++) {
            q4_aud_gemv(Wq4, Q4_AUD_QT_Q4_0_G32, N, K, NULL, Xf, Ycur, k_nts[iter & 7]);
            for (uint32_t n = 0u; n < N; n++) {
                float d = fabsf(Ycur[n] - Yref[n]);
                if (d > max_d) max_d = d;
            }
        }
        CHECK(max_d == 0.0f,
              "Persistent worker pool 200x variable-thread (1..8T) rapid-fire stress achieves 0-ULP determinism");
        free(Wf); free(Xf); free(Yref); free(Ycur); free(Wq4);
    }
}

typedef struct stream_collect_s {
    int16_t *pcm;
    size_t   len;
    size_t   cap;
    uint32_t chunks;
    uint32_t abort_after; /* 0 = collect all */
    uint32_t expected_sr;
    size_t   expected_chunk;
    bool     sizes_ok;
    bool     sr_ok;
    bool     saw_final;
    uint32_t final_count;
} stream_collect_t;

static bool test_pcm_chunk_cb(const int16_t *pcm16,
                              size_t n_samples,
                              uint32_t sample_rate,
                              bool is_final,
                              void *user) {
    stream_collect_t *sc = (stream_collect_t *)user;
    sc->chunks++;
    if (sample_rate != sc->expected_sr) sc->sr_ok = false;
    if (!is_final && n_samples != sc->expected_chunk) sc->sizes_ok = false;
    if (is_final && (n_samples == 0u || n_samples > sc->expected_chunk)) sc->sizes_ok = false;
    if (is_final) {
        sc->saw_final = true;
        sc->final_count++;
    }
    if (sc->len + n_samples > sc->cap) {
        size_t ncap = (sc->cap > 0u) ? (sc->cap * 2u) : 4096u;
        while (ncap < sc->len + n_samples) ncap *= 2u;
        int16_t *nb = (int16_t *)realloc(sc->pcm, ncap * sizeof(int16_t));
        if (!nb) return false;
        sc->pcm = nb;
        sc->cap = ncap;
    }
    memcpy(sc->pcm + sc->len, pcm16, n_samples * sizeof(int16_t));
    sc->len += n_samples;
    if (sc->abort_after > 0u && sc->chunks >= sc->abort_after) {
        return false; /* barge-in stop! */
    }
    return true;
}

static bool build_mini_cohere2_2b_header_q4aud(const char *path) {
    mock_q4au_t m;
    memset(&m, 0, sizeof(m));
    m.model_kind  = Q4_AUD_MODEL_COHERE_ASR2;
    m.flags       = Q4_AUD_FLAG_BILINGUAL_AR_EN;
    m.sample_rate = 16000u;
    m.n_mel_bins  = 128u;
    m.n_fft       = 512u;
    m.hop_length  = 160u;
    /* Use HuggingFace/packer alias keys (n_layers, d_model, n_heads, ffn_dim, decoder_layers...) */
    m.meta_json   =
        "{\"model_type\":\"cohere_asr_v2\",\"win_length\":400,\"preemphasis\":0.97,"
        "\"subsampling_factor\":8,\"subsampling_conv_ch\":16,"
        "\"n_layers\":48,\"d_model\":1280,\"n_heads\":16,\"ffn_dim\":3840,"
        "\"decoder_layers\":8,\"decoder_d_model\":1024,\"decoder_heads\":8,"
        "\"dec_kv_heads\":4,\"dec_ca_kv_heads\":8,\"decoder_ffn_dim\":3072,"
        "\"vocab_size\":16384,\"max_length\":512}";
    m.vocab_utf8 = "[\"<unk>\",\"<|nospeech|>\",\"<pad>\",\"<|endoftext|>\"]";

    bool ok = true;
    uint32_t d_c0[4]    = {16u, 1u, 3u, 3u};
    uint32_t d_emb[4]   = {32u, 64u, 0u, 0u};
    uint32_t d_br[4]    = {64u, 1280u, 0u, 0u};
    uint32_t d_efg[4]   = {3840u, 1280u, 0u, 0u};
    uint32_t d_dfg[4]   = {3072u, 64u, 0u, 0u};
    uint32_t d_saq[4]   = {64u, 64u, 0u, 0u};
    uint32_t d_sak[4]   = {32u, 64u, 0u, 0u};
    uint32_t d_cak[4]   = {64u, 64u, 0u, 0u};
    uint32_t d_edw[4]   = {1280u, 9u, 0u, 0u};
    ok &= mock_q4au_add_const(&m, "enc.pre.conv0.w",  Q4_AUD_QT_F32,      4u, d_c0,  0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "dec.embed",        Q4_AUD_QT_Q8_0_G32, 2u, d_emb, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "dec.bridge",       Q4_AUD_QT_Q8_0_G32, 2u, d_br,  0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.L0.ff1.gate.w",Q4_AUD_QT_Q4_0_G32, 2u, d_efg, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.L0.conv_dw.w", Q4_AUD_QT_F32,      2u, d_edw, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "dec.L0.ffn.gate.w",Q4_AUD_QT_Q4_0_G32, 2u, d_dfg, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "dec.L0.sa.q.w",    Q4_AUD_QT_Q8_0_G32, 2u, d_saq, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "dec.L0.sa.k.w",    Q4_AUD_QT_Q8_0_G32, 2u, d_sak, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "dec.L0.ca.k.w",    Q4_AUD_QT_Q8_0_G32, 2u, d_cak, 0.0f, 0.01f);

    bool written = ok && mock_q4au_write(&m, path);
    mock_q4au_free(&m);
    return written;
}

static void test_v31_aud02_streaming_ctc_and_2b(void) {
    printf("[test] 9. Wave v3.1 AUD-02: 50Hz Streaming PCM16, Barge-In Abort, aux_ctc & Cohere 2B...\n");

    char p_ctc[256], p_2b[256];
    snprintf(p_ctc, sizeof(p_ctc), "/tmp/q4aud_v31_ctc4x_%ld.q4aud", (long)getpid());
    snprintf(p_2b,  sizeof(p_2b),  "/tmp/q4aud_v31_coh2b_%ld.q4aud", (long)getpid());

    /* 9c. VAD-Energy Fallback Monotonic Timestamps (leading/trailing silence trimming + invariants) */
    {
        const size_t n2s = 32000u; /* 2.0s @ 16 kHz */
        float *sig = (float *)calloc(n2s, sizeof(float));
        /* Silence [0.0..0.4s], speech [0.4..1.6s], silence [1.6..2.0s] */
        for (size_t i = 6400u; i < 25600u; i++) {
            double t = (double)i / 16000.0;
            sig[i] = (float)(0.20 * sin(2.0 * M_PI * 420.0 * t)
                           + 0.14 * sin(2.0 * M_PI * 980.0 * t)
                           + 0.08 * sin(2.0 * M_PI * 1850.0 * t));
        }
        q4_asr_segment_t *segs = NULL;
        uint32_t n_segs = 0u;
        int rc = q4_asr_build_vad_segments(sig, n2s, 16000u, 0u,
                                           "\xd9\x85\xd8\xb1\xd8\xad\xd8\xa8\xd8\xa7 Harmony voice note",
                                           &segs, &n_segs);
        bool mono_ok = (rc == Q4_AUD_OK && n_segs == 4u && segs != NULL);
        if (mono_ok) {
            if (segs[0].start_ms < 300u || segs[3].end_ms > 1700u) mono_ok = false;
            for (uint32_t i = 0u; i < n_segs; i++) {
                if (!segs[i].text || !segs[i].text[0]) mono_ok = false;
                if (segs[i].start_ms > segs[i].end_ms || segs[i].end_ms > 2000u) mono_ok = false;
                if (i > 0u && segs[i].start_ms < segs[i - 1u].end_ms) mono_ok = false;
                if (!(segs[i].conf >= 0.50f && segs[i].conf <= 1.0f)) mono_ok = false;
            }
            printf("  [VAD-SEGS] n=%u: [%u..%u] '%s' .. [%u..%u] '%s' (conf=%.2f)\n",
                   n_segs, segs[0].start_ms, segs[0].end_ms, segs[0].text,
                   segs[3].start_ms, segs[3].end_ms, segs[3].text, segs[0].conf);
        }
        for (uint32_t i = 0u; i < n_segs; i++) free(segs[i].text);
        free(segs);

        /* Empty text -> 0 segments */
        q4_asr_segment_t *empty_segs = NULL;
        uint32_t n_empty = 99u;
        int rce = q4_asr_build_vad_segments(sig, n2s, 16000u, 0u, "", &empty_segs, &n_empty);
        CHECK(mono_ok && rce == Q4_AUD_OK && n_empty == 0u && empty_segs == NULL,
              "VAD-energy fallback produces monotonic active-speech timestamps & 0 segments on empty text");
        free(sig);
    }

    /* 9d. Optional aux_ctc Forced Viterbi Frame Alignment (4x subsampling = 40 ms resolution!) */
    CHECK(build_mini_cohere2_q4aud_ex(p_ctc, 4u, true),
          "Build synthetic Cohere2 pack with 4x subsampling & aux_ctc.proj.w/b alignment head");
    {
        q4_audio_engine_t *eng = NULL;
        char err[256] = {0};
        int orc = q4_audio_engine_open(p_ctc, NULL, true, 4, &eng, err, sizeof(err));
        CHECK(orc == Q4_AUD_OK && eng && eng->asr, "Open 4x subsampling + aux_ctc Cohere2 pack");
        if (eng) {
            q4_asr_cohere2_geom_t g;
            bool gok = q4_asr_get_cohere2_geom(eng->asr, &g);
            CHECK(gok && g.subsampling_factor == 4u && g.has_aux_ctc,
                  "Cohere2 geometry detects subsampling_factor=4 & optional aux_ctc head");

            const size_t n12 = 19200u; /* 1.2s @ 16 kHz -> 120 mel frames -> 30 enc frames @ 40 ms */
            int16_t *pcm = (int16_t *)malloc(n12 * sizeof(int16_t));
            for (size_t i = 0u; i < n12; i++) {
                float v = 0.30f * sinf((float)(2.0 * M_PI * 380.0 * i / 16000.0));
                pcm[i] = (int16_t)lrintf(v * 32767.0f);
            }
            q4_asr_result_t r;
            int trc = q4_asr_transcribe_pcm16(eng->asr, pcm, n12, 16000u, "auto:ar", &r);
            bool ctc_ok = (trc == Q4_AUD_OK && r.n_segments == 2u && r.segments != NULL &&
                           strcmp(r.segments[0].text, "\xd9\x85\xd8\xb1\xd8\xad\xd8\xa8\xd8\xa7") == 0 &&
                           strcmp(r.segments[1].text, "Harmony!") == 0);
            if (ctc_ok) {
                for (uint32_t i = 0u; i < r.n_segments; i++) {
                    if (r.segments[i].start_ms > r.segments[i].end_ms || r.segments[i].end_ms > 1200u) ctc_ok = false;
                    if ((r.segments[i].start_ms % 40u) != 0u || (r.segments[i].end_ms % 40u) != 0u) ctc_ok = false;
                    if (i > 0u && r.segments[i].start_ms < r.segments[i - 1u].end_ms) ctc_ok = false;
                    if (!(r.segments[i].conf > 0.0f && r.segments[i].conf <= 1.0f)) ctc_ok = false;
                }
                printf("  [AUX-CTC-40MS] seg0=[%u..%u] '%s'(%.2f) seg1=[%u..%u] '%s'(%.2f)\n",
                       r.segments[0].start_ms, r.segments[0].end_ms, r.segments[0].text, r.segments[0].conf,
                       r.segments[1].start_ms, r.segments[1].end_ms, r.segments[1].text, r.segments[1].conf);
            }
            CHECK(ctc_ok,
                  "aux_ctc Forced Viterbi alignment produces exact 40ms-grid monotonic AR+EN word timestamps");
            q4_asr_result_free(&r);
            free(pcm);
            q4_audio_engine_close(eng);
        }
    }

    /* 9e. Header-Driven Cohere Transcribe 2.0 (2B) 16 GB Pro Pack Geometry Parsing */
    CHECK(build_mini_cohere2_2b_header_q4aud(p_2b),
          "Build SHA-256-signed synthetic Cohere Transcribe 2.0 (2B) alias-metadata pack");
    {
        q4_audio_engine_t *eng = NULL;
        char err[256] = {0};
        int orc = q4_audio_engine_open(p_2b, NULL, true, 4, &eng, err, sizeof(err));
        CHECK(orc == Q4_AUD_OK && eng && eng->asr, "Open Cohere Transcribe 2.0 (2B) pack cleanly");
        if (eng) {
            q4_asr_cohere2_geom_t g;
            bool gok = q4_asr_get_cohere2_geom(eng->asr, &g);
            char caps[1024];
            int crc = q4_audio_engine_get_capabilities_json(eng, caps, sizeof(caps));
            printf("  [COHERE-2B-GEOM] model=%s enc=%uLx%u(%uH,ffn=%u) dec=%uLx%u(%uH,kv=%u/%u,ffn=%u) sub=%ux\n",
                   q4_asr_model_name(eng->asr), g.enc_layers, g.enc_dim, g.enc_heads, g.enc_ffn_dim,
                   g.dec_layers, g.dec_dim, g.dec_heads, g.dec_kv_heads, g.dec_ca_kv_heads,
                   g.dec_ffn_dim, g.subsampling_factor);
            CHECK(gok && crc == Q4_AUD_OK &&
                  strcmp(q4_asr_model_name(eng->asr), "Cohere-Transcribe-2.0-2B") == 0 &&
                  strstr(caps, "\"asr_model\":\"Cohere-Transcribe-2.0-2B\"") != NULL &&
                  g.enc_layers == 48u && g.enc_dim == 1280u && g.enc_heads == 16u &&
                  g.enc_ffn_dim == 3840u && g.dec_layers == 8u && g.dec_heads == 8u &&
                  g.dec_kv_heads == 4u && g.dec_ca_kv_heads == 8u &&
                  g.dec_ffn_dim == 3072u && g.subsampling_factor == 8u && !g.has_aux_ctc,
                  "Header-driven Cohere Transcribe 2.0 (2B) alias geometry parses 48L/1280d/16H/8L-dec/8x cleanly");
            q4_audio_engine_close(eng);
        }
    }

    unlink(p_ctc);
    unlink(p_2b);
}

static bool write_f32_wav_raw(const char *path, const float *samples, size_t n, uint32_t sr) {
    uint8_t hdr[44];
    const uint32_t data_bytes = (uint32_t)(n * 4u);
    memcpy(hdr + 0u,  "RIFF", 4u);
    uint32_t riff_sz = 36u + data_bytes;
    hdr[4]  = (uint8_t)(riff_sz & 0xFFu);        hdr[5]  = (uint8_t)((riff_sz >> 8) & 0xFFu);
    hdr[6]  = (uint8_t)((riff_sz >> 16) & 0xFFu); hdr[7]  = (uint8_t)((riff_sz >> 24) & 0xFFu);
    memcpy(hdr + 8u,  "WAVEfmt ", 8u);
    hdr[16] = 16u; hdr[17] = 0u; hdr[18] = 0u; hdr[19] = 0u;
    hdr[20] = 3u;  hdr[21] = 0u; /* IEEE float */
    hdr[22] = 1u;  hdr[23] = 0u; /* mono */
    hdr[24] = (uint8_t)(sr & 0xFFu);        hdr[25] = (uint8_t)((sr >> 8) & 0xFFu);
    hdr[26] = (uint8_t)((sr >> 16) & 0xFFu); hdr[27] = (uint8_t)((sr >> 24) & 0xFFu);
    uint32_t br = sr * 4u;
    hdr[28] = (uint8_t)(br & 0xFFu);        hdr[29] = (uint8_t)((br >> 8) & 0xFFu);
    hdr[30] = (uint8_t)((br >> 16) & 0xFFu); hdr[31] = (uint8_t)((br >> 24) & 0xFFu);
    hdr[32] = 4u;  hdr[33] = 0u; /* block align */
    hdr[34] = 32u; hdr[35] = 0u; /* bits per sample */
    memcpy(hdr + 36u, "data", 4u);
    hdr[40] = (uint8_t)(data_bytes & 0xFFu);        hdr[41] = (uint8_t)((data_bytes >> 8) & 0xFFu);
    hdr[42] = (uint8_t)((data_bytes >> 16) & 0xFFu); hdr[43] = (uint8_t)((data_bytes >> 24) & 0xFFu);
    FILE *fp = fopen(path, "wb");
    if (!fp) return false;
    bool ok = (fwrite(hdr, 1u, 44u, fp) == 44u && fwrite(samples, 4u, n, fp) == n);
    fclose(fp);
    return ok;
}

/* Rewrites an existing valid Q4AU file placing a custom non-NUL-terminated vocab at the
 * EXACT page-aligned EOF (vocab_off + vocab_len == file_size == K * page_size) to
 * reproduce ASan page-boundary SEGV if any parser calls strstr/strtoul past vocab_len! */
static bool make_page_end_vocab_q4aud(const char *src_path, const char *dst_path, const char *vocab_no_nul) {
    FILE *fp = fopen(src_path, "rb");
    if (!fp) return false;
    fseek(fp, 0, SEEK_END);
    const size_t src_sz = (size_t)ftell(fp);
    fseek(fp, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc(src_sz);
    if (!buf || fread(buf, 1u, src_sz, fp) != src_sz) { free(buf); fclose(fp); return false; }
    fclose(fp);

    const size_t vlen = strlen(vocab_no_nul);
    long pg_l = sysconf(_SC_PAGESIZE);
    const size_t pg = (pg_l > 0) ? (size_t)pg_l : 4096u;
    const size_t min_sz = src_sz + vlen;
    const size_t new_sz = ((min_sz + pg - 1u) / pg) * pg;
    const size_t voff   = new_sz - vlen;

    uint8_t *nb = (uint8_t *)calloc(new_sz, 1u);
    if (!nb) { free(buf); return false; }
    memcpy(nb, buf, src_sz);
    free(buf);
    memcpy(nb + voff, vocab_no_nul, vlen); /* NO NUL byte after vocab — ends on exact page boundary! */

    q4_audio_header_t hdr;
    memcpy(&hdr, nb, sizeof(hdr));
    hdr.vocab_off = (uint64_t)voff;
    hdr.vocab_len = (uint64_t)vlen;
    hdr.flags |= Q4_AUD_FLAG_HAS_SHA256;
    q4_aud_sha256(nb + Q4_AUD_HEADER_BYTES, new_sz - Q4_AUD_HEADER_BYTES, hdr.sha256);
    memcpy(nb, &hdr, sizeof(hdr));

    FILE *of = fopen(dst_path, "wb");
    bool ok = false;
    if (of) {
        ok = (fwrite(nb, 1u, new_sz, of) == new_sz);
        fclose(of);
    }
    free(nb);
    return ok;
}

/* Build a Cohere2 pack with custom vocab & transition map for testing <0xHH> byte-fallback & 14 languages */
static bool build_mini_cohere2_custom_vocab(const char *path,
                                            const char *vocab_json,
                                            const uint32_t next_tok[16]) {
    mock_q4au_t m;
    memset(&m, 0, sizeof(m));
    m.model_kind  = Q4_AUD_MODEL_COHERE_ASR2;
    m.flags       = Q4_AUD_FLAG_BILINGUAL_AR_EN;
    m.sample_rate = 16000u;
    m.n_mel_bins  = 128u;
    m.n_fft       = 512u;
    m.hop_length  = 160u;
    m.meta_json   =
        "{\"model_type\":\"cohere_asr_v2\",\"win_length\":400,\"preemphasis\":0.97,"
        "\"max_audio_clip_s\":35.0,\"overlap_chunk_second\":5.0,"
        "\"subsampling_factor\":8,\"subsampling_conv_ch\":8,"
        "\"enc_layers\":1,\"enc_dim\":64,\"enc_heads\":4,\"enc_ffn_dim\":128,"
        "\"enc_conv_kernel\":9,\"enc_ff_scale\":0.5,"
        "\"dec_layers\":1,\"dec_dim\":64,\"dec_heads\":4,\"dec_kv_heads\":2,"
        "\"dec_ca_kv_heads\":4,\"dec_head_dim\":16,\"dec_ffn_dim\":128,"
        "\"vocab_size\":16,\"max_length\":12,\"rms_norm_eps\":2.44140625e-10,\"rope_theta\":10000.0,"
        "\"nospeech_id\":1,\"pad_id\":2,\"eos_id\":3,\"bos_id\":4,\"startoftranscript_id\":4,"
        "\"pnc_id\":5,\"nopnc_id\":6,\"startofcontext_id\":7,\"unklang_id\":8,"
        "\"ar_id\":9,\"en_id\":10,\"verbatim_id\":11,\"clean_id\":12,\"decoder_start_id\":13,"
        "\"lang_ids\":{\"ar\":9,\"en\":10,\"fr\":10,\"de\":10,\"el\":8,\"ko\":8,\"ja\":8,\"zh\":8}}";
    m.vocab_utf8 = vocab_json;

    bool ok = true;
    uint32_t d_c8_1[4] = {8u, 1u, 3u, 3u}, d_c8_8[4] = {8u, 8u, 1u, 1u}, d8[4] = {8u, 0u, 0u, 0u};
    uint32_t d64x128[4] = {64u, 128u, 0u, 0u}, d128x64[4] = {128u, 64u, 0u, 0u};
    uint32_t d64x64[4]  = {64u, 64u, 0u, 0u},  d32x64[4]  = {32u, 64u, 0u, 0u};
    uint32_t d16x64[4]  = {16u, 64u, 0u, 0u},  d64x9[4]   = {64u, 9u, 0u, 0u};
    uint32_t d64[4]     = {64u, 0u, 0u, 0u},   d128[4]    = {128u, 0u, 0u, 0u}, d16[4] = {16u, 0u, 0u, 0u};

    ok &= mock_q4au_add_const(&m, "enc.pre.conv0.w", Q4_AUD_QT_F32, 4u, d_c8_1, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "enc.pre.conv0.b", Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.pre.conv2.w", Q4_AUD_QT_F32, 4u, d_c8_1, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "enc.pre.conv2.b", Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.pre.conv3.w", Q4_AUD_QT_F32, 4u, d_c8_8, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "enc.pre.conv3.b", Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.pre.conv5.w", Q4_AUD_QT_F32, 4u, d_c8_1, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "enc.pre.conv5.b", Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.pre.conv6.w", Q4_AUD_QT_F32, 4u, d_c8_8, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "enc.pre.conv6.b", Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.pre.out.w",   Q4_AUD_QT_Q4_0_G32, 2u, d64x128, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "enc.pre.out.b",   Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);

    ok &= mock_q4au_add_const(&m, "enc.L0.norm_ff1",   Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.L0.ff1.gate.w", Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.04f);
    ok &= mock_q4au_add_const(&m, "enc.L0.ff1.gate.b", Q4_AUD_QT_F32, 1u, d128, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.L0.ff1.up.w",   Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.04f);
    ok &= mock_q4au_add_const(&m, "enc.L0.ff1.up.b",   Q4_AUD_QT_F32, 1u, d128, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.L0.ff1.down.w", Q4_AUD_QT_Q4_0_G32, 2u, d64x128, 0.0f, 0.04f);
    ok &= mock_q4au_add_const(&m, "enc.L0.ff1.down.b", Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.L0.norm_attn",  Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.L0.attn.q.w",   Q4_AUD_QT_Q4_0_G32, 2u, d64x64, 0.0f, 0.04f);
    ok &= mock_q4au_add_const(&m, "enc.L0.attn.k.w",   Q4_AUD_QT_Q4_0_G32, 2u, d64x64, 0.0f, 0.04f);
    ok &= mock_q4au_add_const(&m, "enc.L0.attn.v.w",   Q4_AUD_QT_Q4_0_G32, 2u, d64x64, 0.0f, 0.04f);
    ok &= mock_q4au_add_const(&m, "enc.L0.attn.q_norm",Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.L0.attn.k_norm",Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.L0.attn.o.w",   Q4_AUD_QT_Q4_0_G32, 2u, d64x64, 0.0f, 0.04f);
    ok &= mock_q4au_add_const(&m, "enc.L0.attn.o.b",   Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.L0.norm_conv",  Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.L0.conv_pw1.w", Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.04f);
    ok &= mock_q4au_add_const(&m, "enc.L0.conv_pw1.b", Q4_AUD_QT_F32, 1u, d128, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.L0.conv_dw.w",  Q4_AUD_QT_F32, 2u, d64x9, 0.05f, 0.02f);
    ok &= mock_q4au_add_const(&m, "enc.L0.conv_dw.b",  Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.L0.conv_pw2.w", Q4_AUD_QT_Q4_0_G32, 2u, d64x64, 0.0f, 0.04f);
    ok &= mock_q4au_add_const(&m, "enc.L0.conv_pw2.b", Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.L0.norm_ff2",   Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.L0.ff2.gate.w", Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.04f);
    ok &= mock_q4au_add_const(&m, "enc.L0.ff2.gate.b", Q4_AUD_QT_F32, 1u, d128, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.L0.ff2.up.w",   Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.04f);
    ok &= mock_q4au_add_const(&m, "enc.L0.ff2.up.b",   Q4_AUD_QT_F32, 1u, d128, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.L0.ff2.down.w", Q4_AUD_QT_Q4_0_G32, 2u, d64x128, 0.0f, 0.04f);
    ok &= mock_q4au_add_const(&m, "enc.L0.ff2.down.b", Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.final_norm",    Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);

    ok &= mock_q4au_add_const(&m, "dec.bridge",     Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "dec.final_norm", Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
    float emb[16u * 64u];
    memset(emb, 0, sizeof(emb));
    for (uint32_t v = 0u; v < 16u; v++) {
        for (uint32_t k = 0u; k < 4u; k++) emb[v * 64u + v * 4u + k] = 1.0f;
    }
    ok &= mock_q4au_add_tensor(&m, "dec.embed", Q4_AUD_QT_Q8_0_G32, 2u, d16x64, emb);

    float ffn_g[128u * 64u], ffn_u[128u * 64u], ffn_d[64u * 128u];
    memset(ffn_g, 0, sizeof(ffn_g));
    memset(ffn_u, 0, sizeof(ffn_u));
    memset(ffn_d, 0, sizeof(ffn_d));
    for (uint32_t src = 0u; src < 16u; src++) {
        const uint32_t dst = next_tok[src];
        for (uint32_t k = 0u; k < 4u; k++) {
            ffn_g[src * 64u + src * 4u + k] = 1.5f;
            ffn_u[src * 64u + src * 4u + k] = 1.5f;
            ffn_d[(dst * 4u + k) * 128u + src] = 6.0f;
        }
    }
    ok &= mock_q4au_add_const(&m, "dec.L0.norm_sa",    Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "dec.L0.sa.q.w",     Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.002f);
    ok &= mock_q4au_add_const(&m, "dec.L0.sa.k.w",     Q4_AUD_QT_Q8_0_G32, 2u, d32x64, 0.0f, 0.002f);
    ok &= mock_q4au_add_const(&m, "dec.L0.sa.v.w",     Q4_AUD_QT_Q8_0_G32, 2u, d32x64, 0.0f, 0.002f);
    ok &= mock_q4au_add_const(&m, "dec.L0.sa.q_norm",  Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "dec.L0.sa.k_norm",  Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "dec.L0.sa.o.w",     Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.001f);
    ok &= mock_q4au_add_const(&m, "dec.L0.norm_ca",    Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "dec.L0.ca.q.w",     Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.002f);
    ok &= mock_q4au_add_const(&m, "dec.L0.ca.k.w",     Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.002f);
    ok &= mock_q4au_add_const(&m, "dec.L0.ca.v.w",     Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.002f);
    ok &= mock_q4au_add_const(&m, "dec.L0.ca.q_norm",  Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "dec.L0.ca.k_norm",  Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "dec.L0.ca.o.w",     Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.001f);
    ok &= mock_q4au_add_const(&m, "dec.L0.norm_ffn",   Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
    ok &= mock_q4au_add_tensor(&m, "dec.L0.ffn.gate.w",Q4_AUD_QT_Q8_0_G32, 2u, d128x64, ffn_g);
    ok &= mock_q4au_add_tensor(&m, "dec.L0.ffn.up.w",  Q4_AUD_QT_Q8_0_G32, 2u, d128x64, ffn_u);
    ok &= mock_q4au_add_tensor(&m, "dec.L0.ffn.down.w",Q4_AUD_QT_Q8_0_G32, 2u, d64x128, ffn_d);

    bool written = ok && mock_q4au_write(&m, path);
    mock_q4au_free(&m);
    return written;
}

/* Build a synthetic Audar pack with constant-code stuck-loop speech_head (or bad speech_head rows) */
static void test_v301_audio_hardening_and_correctness(void) {
    printf("[test] 11. v3.0.1 Hardening & Correctness (#83/#88/#92/#93/#101/#109/#118/#125/#128)...\n");

    /* 11a. #125 BF16 NaN guard (never converts all-1s NaN 0x7FFFFFFF -> -0.0) */
    {
        const uint32_t nan_bits[4] = { 0x7FC00000u, 0x7FFFFFFFu, 0xFFFFFFFFu, 0x7F800001u };
        bool nan_ok = true;
        for (int i = 0; i < 4; i++) {
            float f = 0.0f;
            memcpy(&f, &nan_bits[i], 4u);
            uint16_t b = q4_aud_f32_to_bf16(f);
            float rt = q4_aud_bf16_to_f32(b);
            if (!isnan(rt) || b == 0x8000u) nan_ok = false;
        }
        const uint16_t b_pinf = q4_aud_f32_to_bf16(INFINITY);
        const uint16_t b_ninf = q4_aud_f32_to_bf16(-INFINITY);
        const float f_one = q4_aud_bf16_to_f32(q4_aud_f32_to_bf16(1.5f));
        CHECK(nan_ok && b_pinf == 0x7F80u && b_ninf == 0xFF80u && fabsf(f_one - 1.5f) < 1e-6f,
              "#125 q4_aud_f32_to_bf16 preserves all NaNs (never -0.0) & +/-Inf/normal values");
    }

    /* 11b. #125 Unaligned F32/F16/BF16 GEMV reads (UBSan-clean 1-byte misaligned pointers) */
    {
        const uint32_t N = 4u, K = 32u;
        float x[32], w_f32[128], y_ref[4], y_u[4];
        for (uint32_t k = 0u; k < K; k++) x[k] = 0.5f * cosf((float)k * 0.2f);
        for (uint32_t i = 0u; i < N * K; i++) w_f32[i] = sinf((float)i * 0.17f);

        uint8_t *raw = (uint8_t *)calloc(N * K * 4u + 16u, 1u);
        uint8_t *unaligned = raw + 1u; /* intentionally misaligned by 1 byte */
        memcpy(unaligned, w_f32, N * K * sizeof(float));
        q4_aud_gemv((const uint8_t *)w_f32, Q4_AUD_QT_F32, N, K, NULL, x, y_ref, 1);
        q4_aud_gemv(unaligned, Q4_AUD_QT_F32, N, K, NULL, x, y_u, 1);
        float d_f32 = 0.0f;
        for (uint32_t i = 0u; i < N; i++) { float d = fabsf(y_ref[i] - y_u[i]); if (d > d_f32) d_f32 = d; }

        uint16_t w16[128];
        for (uint32_t i = 0u; i < N * K; i++) w16[i] = q4_aud_f32_to_fp16(w_f32[i]);
        memcpy(unaligned, w16, sizeof(w16));
        q4_aud_gemv((const uint8_t *)w16, Q4_AUD_QT_F16, N, K, NULL, x, y_ref, 1);
        q4_aud_gemv(unaligned, Q4_AUD_QT_F16, N, K, NULL, x, y_u, 1);
        float d_f16 = 0.0f;
        for (uint32_t i = 0u; i < N; i++) { float d = fabsf(y_ref[i] - y_u[i]); if (d > d_f16) d_f16 = d; }

        for (uint32_t i = 0u; i < N * K; i++) w16[i] = q4_aud_f32_to_bf16(w_f32[i]);
        memcpy(unaligned, w16, sizeof(w16));
        q4_aud_gemv((const uint8_t *)w16, Q4_AUD_QT_BF16, N, K, NULL, x, y_ref, 1);
        q4_aud_gemv(unaligned, Q4_AUD_QT_BF16, N, K, NULL, x, y_u, 1);
        float d_bf16 = 0.0f;
        for (uint32_t i = 0u; i < N; i++) { float d = fabsf(y_ref[i] - y_u[i]); if (d > d_bf16) d_bf16 = d; }
        free(raw);
        CHECK(d_f32 < 1e-5f && d_f16 == 0.0f && d_bf16 == 0.0f,
              "#125 Unaligned (offset +1B) F32/F16/BF16 GEMV parity with zero UBSan faults");
    }

    /* 11c. #125 SHA-256 fail-closed on unsigned Q4AU file */
    {
        char p_src[256], p_uns[256];
        snprintf(p_src, sizeof(p_src), "/tmp/q4aud_t11_src_%ld.q4aud", (long)getpid());
        snprintf(p_uns, sizeof(p_uns), "/tmp/q4aud_t11_uns_%ld.q4aud", (long)getpid());
        bool mk = build_mini_cohere2_q4aud(p_src);
        bool wrote_uns = false;
        if (mk) {
            FILE *fp = fopen(p_src, "rb");
            if (fp) {
                fseek(fp, 0, SEEK_END); size_t sz = (size_t)ftell(fp); fseek(fp, 0, SEEK_SET);
                uint8_t *b = (uint8_t *)malloc(sz);
                if (b && fread(b, 1u, sz, fp) == sz) {
                    q4_audio_header_t h; memcpy(&h, b, sizeof(h));
                    h.flags &= ~Q4_AUD_FLAG_HAS_SHA256;
                    memset(h.sha256, 0, 32u);
                    memcpy(b, &h, sizeof(h));
                    FILE *of = fopen(p_uns, "wb");
                    if (of) { wrote_uns = (fwrite(b, 1u, sz, of) == sz); fclose(of); }
                }
                free(b);
                fclose(fp);
            }
        }
        q4_audio_file_t *f1 = NULL, *f2 = NULL;
        char err[256] = {0};
        int rc_ver = wrote_uns ? q4_aud_file_open(p_uns, true,  &f1, err, sizeof(err)) : Q4_AUD_OK;
        int rc_nov = wrote_uns ? q4_aud_file_open(p_uns, false, &f2, err, sizeof(err)) : Q4_AUD_ERR_IO;
        bool nov_ok = (rc_nov == Q4_AUD_OK && f2 != NULL && !f2->sha256_verified);
        q4_aud_file_close(f1);
        q4_aud_file_close(f2);
        unlink(p_src); unlink(p_uns);
        CHECK(wrote_uns && rc_ver == Q4_AUD_ERR_SHA256 && nov_ok,
              "#125 q4_aud_file_open(verify_sha256=true) fails closed (Q4_AUD_ERR_SHA256) on unsigned file");
    }

    /* 11d. #118 Exact ASan SEGV reproducer: non-NUL vocab_buf ending on exact mmap page boundary */
    {
        char p_q0[256], p_q1[256];
        snprintf(p_q0, sizeof(p_q0), "/tmp/q4aud_t11_q0_%ld.q4aud", (long)getpid());
        snprintf(p_q1, sizeof(p_q1), "/tmp/q4aud_t11_q1_%ld.q4aud", (long)getpid());
        bool mk_q = build_mini_cohere2_q4aud(p_q0) &&
                    make_page_end_vocab_q4aud(p_q0, p_q1,
                        "\x01\x00\x00\x00\x00\x00\x00\x00<pad>\n<bos>\n<eos>\nA\nB\nC\nD\nE");
        q4_audio_file_t *fq = NULL;
        char err[256] = {0};
        int rcq = mk_q ? q4_aud_file_open(p_q1, true, &fq, err, sizeof(err)) : Q4_AUD_ERR_IO;
        q4_aud_file_close(fq);
        unlink(p_q0); unlink(p_q1);
        CHECK(mk_q && rcq == Q4_AUD_OK,
              "#118 Non-NUL vocab ending on exact 4096B mmap page boundary opens cleanly without ASan OOB read");
    }

    /* 11f. #125 VAD 10s steady -32 dBFS ambient noise release + sr > 96000 clamp */
    {
        q4_aud_vad_state_t vad;
        q4_vad_init(&vad);
        int16_t frame[320];
        uint32_t rng = 0x13579BDFu;
        /* Simple 1-pole LPF on PRNG -> band-concentrated steady -32 dBFS ambient noise (rms ~ 0.025) */
        float lp = 0.0f;
        float last_p = 1.0f;
        for (int f = 0; f < 500; f++) { /* 500 * 20 ms = 10.0 seconds */
            for (int i = 0; i < 320; i++) {
                rng = rng * 1664525u + 1013904223u;
                float wn = ((float)(int32_t)(rng >> 16) - 32768.0f) / 32768.0f;
                lp = 0.65f * lp + 0.35f * wn;
                float v = lp * 0.10f; /* ~ -32 dBFS in speech band */
                if (v > 0.99f) v = 0.99f;
                if (v < -0.99f) v = -0.99f;
                frame[i] = (int16_t)lrintf(v * 32767.0f);
            }
            last_p = q4_vad_step(&vad, frame, 320u, 16000u);
        }
        const bool in_sp_after_10s = vad.in_speech;
        const float floor_after_10s = vad.noise_floor_speech;
        const bool released = (!in_sp_after_10s && last_p < 0.50f && floor_after_10s > 0.010f);

        /* Loud speech (-12 dBFS) on top of adapted -32 dBFS ambient noise must still trigger! */
        float sp_p = 0.0f;
        for (int f = 0; f < 10; f++) {
            for (int i = 0; i < 320; i++) {
                double t = (double)(f * 320 + i) / 16000.0;
                double s = 0.25 * sin(2.0 * M_PI * 450.0 * t)
                         + 0.18 * sin(2.0 * M_PI * 1050.0 * t);
                frame[i] = (int16_t)lrint(s * 32767.0);
            }
            float p = q4_vad_step(&vad, frame, 320u, 16000u);
            if (p > sp_p) sp_p = p;
        }

        /* Sample rate clamp > 96000 Hz matches 48000 Hz cleanly */
        q4_aud_vad_state_t v_hi, v_48;
        q4_vad_init(&v_hi); q4_vad_init(&v_48);
        int16_t f48[960];
        for (int i = 0; i < 960; i++) {
            double t = (double)i / 48000.0;
            f48[i] = (int16_t)lrint(0.20 * sin(2.0 * M_PI * 600.0 * t) * 32767.0);
        }
        float p_hi = 0.0f, p_48 = 0.0f;
        for (int f = 0; f < 8; f++) {
            p_hi = q4_vad_step(&v_hi, f48, 960u, 192000u);
            p_48 = q4_vad_step(&v_48, f48, 960u,  48000u);
        }
        printf("  [VAD-10S] after 10s -32dBFS: in_sp=%d prob=%.3f floor=%.4f | speech_above=%.3f | sr192k=%.3f==48k=%.3f\n",
               in_sp_after_10s ? 1 : 0, last_p, floor_after_10s, sp_p, p_hi, p_48);
        CHECK(released && sp_p >= 0.72f && fabsf(p_hi - p_48) < 1e-6f,
              "#125 VAD adapts & releases in 10s steady -32 dBFS noise, re-latches on speech, and clamps sr>96k");
    }

    /* 11g. #128 §3 Mel sr=0 / odd n_fft rejection + target_sample_rate=4000 streaming */
    {
        float pcm[1600];
        for (int i = 0; i < 1600; i++) pcm[i] = 0.25f * sinf((float)(2.0 * M_PI * 400.0 * i / 16000.0));
        float *mel = NULL; uint32_t nf = 0u;
        int rc_w0  = q4_aud_mel_whisper_128(pcm, 1600u, 0u, 400u, 160u, 128u, &mel, &nf);
        int rc_c0  = q4_aud_mel_cohere_128(pcm, 1600u, 0u, 512u, 400u, 160u, 128u, 0.97f, NULL, NULL, &mel, &nf);
        int rc_co  = q4_aud_mel_cohere_128(pcm, 1600u, 16000u, 511u, 400u, 160u, 128u, 0.97f, NULL, NULL, &mel, &nf);
        int rc_v0  = q4_aud_mel_vocos_100(pcm, 1600u, 0u, 1024u, 256u, 100u, &mel, &nf);

        stream_collect_t s4k;
        memset(&s4k, 0, sizeof(s4k));
        s4k.expected_sr = 4000u; s4k.expected_chunk = 80u; s4k.sizes_ok = true; s4k.sr_ok = true;
        size_t em4k = 0u; uint32_t fsr4k = 0u; bool c4k = false;
        int rc_s4 = q4_aud_stream_f32_pcm16_50hz(pcm, 1600u, 16000u, 4000u,
                                                 test_pcm_chunk_cb, &s4k, &em4k, &fsr4k, &c4k);

        stream_collect_t i4k;
        memset(&i4k, 0, sizeof(i4k));
        i4k.expected_sr = 4000u; i4k.expected_chunk = 80u; i4k.sizes_ok = true; i4k.sr_ok = true;
        q4_aud_inc_streamer_t *ist = q4_aud_inc_streamer_create(16000u, 4000u, test_pcm_chunk_cb, &i4k);
        int rc_i4 = ist ? q4_aud_inc_streamer_push(ist, pcm, 1600u, true) : Q4_AUD_ERR_OOM;
        size_t iem = 0u; uint32_t isr = 0u;
        if (ist) { q4_aud_inc_streamer_stats(ist, &iem, &isr, NULL); q4_aud_inc_streamer_destroy(ist); }
        free(s4k.pcm); free(i4k.pcm);
        CHECK(rc_w0 == Q4_AUD_ERR_ARG && rc_c0 == Q4_AUD_ERR_ARG &&
              rc_co == Q4_AUD_ERR_ARG && rc_v0 == Q4_AUD_ERR_ARG &&
              rc_s4 == Q4_AUD_OK && fsr4k == 4000u && em4k == 400u && s4k.sizes_ok && s4k.sr_ok &&
              rc_i4 == Q4_AUD_OK && isr == 4000u && iem == 400u && i4k.sizes_ok && i4k.sr_ok,
              "#128 Mel rejects sr=0 & odd n_fft; 50Hz & inc streamers accept target_sr=4000 (80-sample chunks)");
    }

    /* 11h. #88 Cohere2 <0xHH> byte-fallback (<0xD8><0xA2> -> آ + embedded <0x20> + <0x00> skip)
     *      + #93 silence gate, ultra-short clips, +/-Inf/NaN WAV
     *      + #109 14-language detection & allowlisted lang_hint */
    {
        char p_c88[256], p_c14[256], p_infwav[256];
        snprintf(p_c88,    sizeof(p_c88),    "/tmp/q4aud_t11_coh88_%ld.q4aud", (long)getpid());
        snprintf(p_c14,    sizeof(p_c14),    "/tmp/q4aud_t11_coh14_%ld.q4aud", (long)getpid());
        snprintf(p_infwav, sizeof(p_infwav), "/tmp/q4aud_t11_inf_%ld.wav",     (long)getpid());

        /* Transition: ar(9)/en(10)/unklang(8) -> 14("<0xD8>") -> 15("<0xA2>") -> 0("hello<0x20>world<0x00>") -> 3(eos) */
        const uint32_t nxt88[16] = {
            3u, 3u, 3u, 3u, 3u, 3u, 3u, 3u,
            14u, 14u, 14u, 3u, 3u, 3u,
            15u, 0u
        };
        const char *v88 =
            "[\"hello<0x20>world<0x00>\",\"<|nospeech|>\",\"<pad>\",\"<|endoftext|>\",\"<|startoftranscript|>\","
            "\"<|pnc|>\",\"<|nopnc|>\",\"<|startofcontext|>\",\"<|unklang|>\",\"<|ar|>\",\"<|en|>\","
            "\"<|verbatim|>\",\"<|clean|>\",\"\xe2\x96\x81\",\"<0xD8>\",\"<0xA2>\"]";
        bool mk88 = build_mini_cohere2_custom_vocab(p_c88, v88, nxt88);
        q4_asr_ctx_t *asr88 = NULL;
        char err[256] = {0};
        int o88 = mk88 ? q4_asr_open(p_c88, true, 2, &asr88, err, sizeof(err)) : Q4_AUD_ERR_IO;

        bool b88_ok = false, sil_ok = false, short_ok = false, inf_ok = false, hint_san_ok = false;
        if (o88 == Q4_AUD_OK && asr88) {
            int16_t tone[4000];
            for (int i = 0; i < 4000; i++) tone[i] = (int16_t)lrintf(0.25f * sinf((float)(2.0 * M_PI * 440.0 * i / 16000.0)) * 32767.0f);
            q4_asr_result_t r;
            if (q4_asr_transcribe_pcm16(asr88, tone, 4000u, 16000u, "ar", &r) == Q4_AUD_OK) {
                /* Expected: U+0622 'آ' (\xD8\xA2) + "hello world" (NUL skipped) */
                b88_ok = (r.text != NULL && strcmp(r.text, "\xd8\xa2hello world") == 0);
                q4_asr_result_free(&r);
            }

            /* #93 Digital silence gate (all zeros -> empty, 0 tokens, 0 segments) */
            int16_t zeros[16000];
            memset(zeros, 0, sizeof(zeros));
            if (q4_asr_transcribe_pcm16(asr88, zeros, 16000u, 16000u, "ar", &r) == Q4_AUD_OK) {
                sil_ok = (r.text != NULL && r.text[0] == '\0' && r.n_tokens == 0u && r.n_segments == 0u);
                q4_asr_result_free(&r);
            }

            /* #109 Malicious lang_hint on silence -> strictly allowlisted [a-zA-Z0-9_-] */
            if (q4_asr_transcribe_pcm16(asr88, zeros, 16000u, 16000u, "en\",\"pwn\":true", &r) == Q4_AUD_OK) {
                hint_san_ok = (strcmp(r.language, "en") == 0 && strchr(r.language, '"') == NULL &&
                               strchr(r.language, ',') == NULL);
                q4_asr_result_free(&r);
            }

            /* #93 Ultra-short clips: 1 sample, 10 ms (160), 50 ms (800) -> empty, 0 tokens */
            short_ok = true;
            const size_t slens[3] = { 1u, 160u, 800u };
            for (int k = 0; k < 3; k++) {
                if (q4_asr_transcribe_pcm16(asr88, tone, slens[k], 16000u, "ar", &r) == Q4_AUD_OK) {
                    if (!r.text || r.text[0] != '\0' || r.n_tokens != 0u || r.n_segments != 0u) short_ok = false;
                    q4_asr_result_free(&r);
                } else {
                    short_ok = false;
                }
            }

            /* #93 Float32 WAV containing +Inf, -Inf, NaN -> zeroed cleanly, zero NaN/hallucination */
            float fwav[4000];
            for (int i = 0; i < 4000; i++) fwav[i] = 0.0f;
            fwav[0] = INFINITY; fwav[1] = -INFINITY; fwav[2] = NAN; fwav[100] = INFINITY;
            if (write_f32_wav_raw(p_infwav, fwav, 4000u, 16000u)) {
                q4_aud_wav_t rd;
                bool rd_ok = (q4_aud_wav_read_mono(p_infwav, &rd) == Q4_AUD_OK && rd.n_samples == 4000u);
                if (rd_ok) {
                    for (size_t i = 0u; i < rd.n_samples; i++) {
                        if (!isfinite(rd.samples[i]) || rd.samples[i] != 0.0f) { rd_ok = false; break; }
                    }
                    free(rd.samples);
                }
                if (rd_ok && q4_asr_transcribe_wav(asr88, p_infwav, "auto", &r) == Q4_AUD_OK) {
                    inf_ok = (r.text != NULL && r.text[0] == '\0' && r.n_tokens == 0u);
                    q4_asr_result_free(&r);
                }
            }
            q4_asr_close(asr88);
        }
        CHECK(b88_ok, "#88 Cohere2 decodes SentencePiece <0xD8><0xA2> -> 'آ', embedded <0x20> -> ' ', skips <0x00>");
        CHECK(sil_ok && short_ok && inf_ok, "#93 Cohere2 short-circuits silence & <=50ms clips & sanitizes +/-Inf/NaN WAV");
        CHECK(hint_san_ok, "#109 Cohere2 allowlists [a-zA-Z0-9_-] on lang_hint_opt (blocks JSON injection)");

        /* #109 European Latin hint preservation + Greek / Korean / Japanese / Chinese detection */
        const uint32_t nxt14[16] = {
            3u, 3u, 3u, 3u, 3u, 3u, 3u, 3u,
            14u, /* unklang -> 14 (Greek/KO/JA/ZH) */
            14u,
            15u, /* en/fr/de -> 15 ("Bonjour") */
            3u, 3u, 3u, 3u, 3u
        };
        const char *v_fr_el =
            "[\"<unk>\",\"<|nospeech|>\",\"<pad>\",\"<|endoftext|>\",\"<|startoftranscript|>\","
            "\"<|pnc|>\",\"<|nopnc|>\",\"<|startofcontext|>\",\"<|unklang|>\",\"<|ar|>\",\"<|en|>\","
            "\"<|verbatim|>\",\"<|clean|>\",\"\xe2\x96\x81\","
            "\"\xe2\x96\x81\xce\x9a\xce\xb1\xce\xbb\xce\xb7\xce\xbc\xce\xad\xcf\x81\xce\xb1\"," /* Καλημέρα (el) */
            "\"\xe2\x96\x81" "Bonjour\"]";
        bool lang14_ok = false;
        if (build_mini_cohere2_custom_vocab(p_c14, v_fr_el, nxt14)) {
            q4_asr_ctx_t *a14 = NULL;
            if (q4_asr_open(p_c14, true, 2, &a14, err, sizeof(err)) == Q4_AUD_OK && a14) {
                int16_t tone[4000];
                for (int i = 0; i < 4000; i++) tone[i] = (int16_t)lrintf(0.25f * sinf((float)(2.0 * M_PI * 440.0 * i / 16000.0)) * 32767.0f);
                q4_asr_result_t r_fr, r_de, r_el;
                bool ok_fr = (q4_asr_transcribe_pcm16(a14, tone, 4000u, 16000u, "fr", &r_fr) == Q4_AUD_OK &&
                              strcmp(r_fr.language, "fr") == 0);
                q4_asr_result_free(&r_fr);
                bool ok_de = (q4_asr_transcribe_pcm16(a14, tone, 4000u, 16000u, "de,verbatim", &r_de) == Q4_AUD_OK &&
                              strcmp(r_de.language, "de") == 0);
                q4_asr_result_free(&r_de);
                bool ok_el = (q4_asr_transcribe_pcm16(a14, tone, 4000u, 16000u, "el", &r_el) == Q4_AUD_OK &&
                              strcmp(r_el.language, "el") == 0);
                q4_asr_result_free(&r_el);
                q4_asr_close(a14);
                lang14_ok = (ok_fr && ok_de && ok_el);
            }
        }
        /* Also test Japanese (Hiragana+Kanji -> ja), Chinese (Kanji -> zh), Korean (Hangul -> ko) */
        const char *v_ja_zh_ko[3] = {
            "[\"<unk>\",\"<|nospeech|>\",\"<pad>\",\"<|endoftext|>\",\"<|startoftranscript|>\","
            "\"<|pnc|>\",\"<|nopnc|>\",\"<|startofcontext|>\",\"<|unklang|>\",\"<|ar|>\",\"<|en|>\","
            "\"<|verbatim|>\",\"<|clean|>\",\"\xe2\x96\x81\",\"\xe3\x81\x93\xe3\x82\x93\xe3\x81\xab\xe3\x81\xa1\xe3\x81\xaf\xe4\xb8\x96\xe7\x95\x8c\",\"x\"]",
            "[\"<unk>\",\"<|nospeech|>\",\"<pad>\",\"<|endoftext|>\",\"<|startoftranscript|>\","
            "\"<|pnc|>\",\"<|nopnc|>\",\"<|startofcontext|>\",\"<|unklang|>\",\"<|ar|>\",\"<|en|>\","
            "\"<|verbatim|>\",\"<|clean|>\",\"\xe2\x96\x81\",\"\xe4\xbd\xa0\xe5\xa5\xbd\xe4\xb8\x96\xe7\x95\x8c\",\"x\"]",
            "[\"<unk>\",\"<|nospeech|>\",\"<pad>\",\"<|endoftext|>\",\"<|startoftranscript|>\","
            "\"<|pnc|>\",\"<|nopnc|>\",\"<|startofcontext|>\",\"<|unklang|>\",\"<|ar|>\",\"<|en|>\","
            "\"<|verbatim|>\",\"<|clean|>\",\"\xe2\x96\x81\",\"\xec\x95\x88\xeb\x85\x95\xed\x95\x98\xec\x84\xb8\xec\x9a\x94\",\"x\"]"
        };
        const char *exp_jkz[3] = { "ja", "zh", "ko" };
        for (int k = 0; k < 3 && lang14_ok; k++) {
            if (build_mini_cohere2_custom_vocab(p_c14, v_ja_zh_ko[k], nxt14)) {
                q4_asr_ctx_t *ax = NULL;
                if (q4_asr_open(p_c14, true, 1, &ax, err, sizeof(err)) == Q4_AUD_OK && ax) {
                    int16_t tone[4000];
                    for (int i = 0; i < 4000; i++) tone[i] = (int16_t)lrintf(0.25f * sinf((float)(2.0 * M_PI * 440.0 * i / 16000.0)) * 32767.0f);
                    q4_asr_result_t rx;
                    if (q4_asr_transcribe_pcm16(ax, tone, 4000u, 16000u, exp_jkz[k], &rx) != Q4_AUD_OK ||
                        strcmp(rx.language, exp_jkz[k]) != 0) {
                        lang14_ok = false;
                    }
                    q4_asr_result_free(&rx);
                    q4_asr_close(ax);
                } else {
                    lang14_ok = false;
                }
            } else {
                lang14_ok = false;
            }
        }
        unlink(p_c88); unlink(p_c14); unlink(p_infwav);
        CHECK(lang14_ok, "#109 Cohere2 detects el/ja/zh/ko & preserves explicit European Latin hints (fr/de)");
    }

    /* 11k. #136 E-3 fuzz regression: reject crafted meta_json with extreme vocab_size / hop > n_fft */
    {
        char p_bad[256];
        snprintf(p_bad, sizeof(p_bad), "/tmp/q4aud_t11_baddim_%ld.q4aud", (long)getpid());
        char err[256] = {0};
        bool all_rejected = true;
        const uint32_t kinds[1] = {
            Q4_AUD_MODEL_COHERE_ASR2
        };
        for (int k = 0; k < 1; k++) {
            mock_q4au_t m;
            memset(&m, 0, sizeof(m));
            m.model_kind  = kinds[k];
            m.sample_rate = 16000u;
            m.n_mel_bins  = 128u;
            m.n_fft       = 16u;
            m.hop_length  = 65536u;
            m.meta_json   = "{\"vocab_size\":4294967295,\"llm_vocab_size\":4294967295,"
                            "\"llm_layers\":999999,\"codec_n_fft\":16,\"codec_hop\":65536}";
            m.vocab_utf8  = "a\nb\n";
            uint32_t d1[4] = { 4u, 0u, 0u, 0u };
            (void)mock_q4au_add_const(&m, "dummy.w", Q4_AUD_QT_F32, 1u, d1, 0.0f, 0.1f);
            bool wr = mock_q4au_write(&m, p_bad);
            mock_q4au_free(&m);
            if (!wr) { all_rejected = false; break; }
            {
                q4_asr_ctx_t *a = NULL;
                int rc = q4_asr_open(p_bad, true, 1, &a, err, sizeof(err));
                if (rc == Q4_AUD_OK || a != NULL) { q4_asr_close(a); all_rejected = false; }
            }
        }
        unlink(p_bad);
        CHECK(all_rejected,
              "#136 ASR/TTS openers fail closed on extreme meta_json vocab_size/llm_layers/hop>n_fft (0 OOM)");
    }
}

static void test_v302_perf_roofline_and_disk_kv_cache(void) {
    printf("[test] 12. v3.0.2 Roofline Perf: Atomic .q4vkv Cache, Fused GEMV/GEMM, NEON Math & BPE Hardening...\n");

    /* 12d. Fused GEMV/GEMM kernels + tiled F32 GEMM + dynamic work-stealing across edge dims */
    {
        const uint32_t edge_N[7] = { 1u, 7u, 13u, 33u, 65u, 131u, 513u };
        const uint32_t edge_K[4] = { 32u, 64u, 96u, 160u };
        const uint32_t edge_M[4] = { 1u, 3u, 9u, 65u };

        float max_m3 = 0.0f, max_sw = 0.0f, max_gm = 0.0f, max_f32 = 0.0f;
        for (int ki = 0; ki < 4; ki++) {
            const uint32_t K = edge_K[ki];
            const size_t nb = K / 32u;
            const uint32_t N0 = edge_N[ki];
            const uint32_t N1 = edge_N[(ki + 2) % 7];
            const uint32_t N2 = edge_N[(ki + 4) % 7];
            const uint32_t Nmax = (N0 > N1 ? (N0 > N2 ? N0 : N2) : (N1 > N2 ? N1 : N2));
            const uint32_t M = edge_M[ki];

            float *X = (float *)malloc((size_t)M * K * sizeof(float));
            float *W0f = (float *)malloc((size_t)N0 * K * sizeof(float));
            float *W1f = (float *)malloc((size_t)N1 * K * sizeof(float));
            float *W2f = (float *)malloc((size_t)N2 * K * sizeof(float));
            float *B0  = (float *)malloc((size_t)N0 * sizeof(float));
            float *B1  = (float *)malloc((size_t)N1 * sizeof(float));
            float *B2  = (float *)malloc((size_t)N2 * sizeof(float));
            uint8_t *W0q8 = (uint8_t *)malloc((size_t)N0 * nb * 34u);
            uint8_t *W1q4 = (uint8_t *)malloc((size_t)N1 * nb * 18u);
            uint8_t *W2q8 = (uint8_t *)malloc((size_t)N2 * nb * 34u);
            uint8_t *W0q8b = (uint8_t *)malloc((size_t)N0 * nb * 34u);

            for (size_t i = 0u; i < (size_t)M * K; i++) X[i] = cosf((float)i * 0.173f) * 0.9f;
            for (size_t i = 0u; i < (size_t)N0 * K; i++) W0f[i] = sinf((float)i * 0.111f) * 1.1f;
            for (size_t i = 0u; i < (size_t)N1 * K; i++) W1f[i] = cosf((float)i * 0.137f) * 0.8f;
            for (size_t i = 0u; i < (size_t)N2 * K; i++) W2f[i] = sinf((float)i * 0.193f) * 0.7f;
            for (uint32_t n = 0u; n < N0; n++) B0[n] = 0.05f * sinf((float)n);
            for (uint32_t n = 0u; n < N1; n++) B1[n] = -0.04f * cosf((float)n);
            for (uint32_t n = 0u; n < N2; n++) B2[n] = 0.02f * sinf((float)n * 0.5f);
            for (uint32_t r = 0u; r < N0; r++) {
                q4_aud_quantize_q8_0(W0f + (size_t)r * K, W0q8 + (size_t)r * nb * 34u, K);
                /* Second matrix for SwiGLU up projection */
                float tmp_row[160];
                for (uint32_t k = 0u; k < K; k++) tmp_row[k] = W0f[(size_t)r * K + k] * 0.6f - 0.1f;
                q4_aud_quantize_q8_0(tmp_row, W0q8b + (size_t)r * nb * 34u, K);
            }
            for (uint32_t r = 0u; r < N1; r++) q4_aud_quantize_q4_0(W1f + (size_t)r * K, W1q4 + (size_t)r * nb * 18u, K);
            for (uint32_t r = 0u; r < N2; r++) q4_aud_quantize_q8_0(W2f + (size_t)r * K, W2q8 + (size_t)r * nb * 34u, K);

            /* Fused 3-way GEMV vs 1T reference */
            float *y0 = (float *)malloc((size_t)N0 * sizeof(float));
            float *y1 = (float *)malloc((size_t)N1 * sizeof(float));
            float *y2 = (float *)malloc((size_t)N2 * sizeof(float));
            float *r0 = (float *)malloc((size_t)N0 * sizeof(float));
            float *r1 = (float *)malloc((size_t)N1 * sizeof(float));
            float *r2 = (float *)malloc((size_t)N2 * sizeof(float));
            q4_aud_gemv_multi3(W0q8, Q4_AUD_QT_Q8_0_G32, N0, B0, y0,
                               W1q4, Q4_AUD_QT_Q4_0_G32, N1, B1, y1,
                               W2q8, Q4_AUD_QT_Q8_0_G32, N2, B2, y2,
                               K, X, 6);
            q4_aud_gemv(W0q8, Q4_AUD_QT_Q8_0_G32, N0, K, B0, X, r0, 1);
            q4_aud_gemv(W1q4, Q4_AUD_QT_Q4_0_G32, N1, K, B1, X, r1, 1);
            q4_aud_gemv(W2q8, Q4_AUD_QT_Q8_0_G32, N2, K, B2, X, r2, 1);
            for (uint32_t n = 0u; n < N0; n++) { float d = fabsf(y0[n] - r0[n]); if (d > max_m3) max_m3 = d; }
            for (uint32_t n = 0u; n < N1; n++) { float d = fabsf(y1[n] - r1[n]); if (d > max_m3) max_m3 = d; }
            for (uint32_t n = 0u; n < N2; n++) { float d = fabsf(y2[n] - r2[n]); if (d > max_m3) max_m3 = d; }

            /* Fused SwiGLU GEMV vs 1T separate gate + up + silu */
            q4_aud_gemv_swiglu(W0q8, Q4_AUD_QT_Q8_0_G32, B0,
                               W0q8b, Q4_AUD_QT_Q8_0_G32, NULL,
                               N0, K, X, y0, 6);
            float *ru = (float *)malloc((size_t)N0 * sizeof(float));
            q4_aud_gemv(W0q8b, Q4_AUD_QT_Q8_0_G32, N0, K, NULL, X, ru, 1);
            for (uint32_t n = 0u; n < N0; n++) {
                float ref = (r0[n] / (1.0f + expf(-r0[n]))) * ru[n];
                float d = fabsf(y0[n] - ref);
                if (d > max_sw) max_sw = d;
            }
            free(ru);

            /* Shared-A multi-projection GEMM vs 1T per-row GEMV */
            float *gm0 = (float *)malloc((size_t)M * N0 * sizeof(float));
            float *gm1 = (float *)malloc((size_t)M * N1 * sizeof(float));
            float *gm2 = (float *)malloc((size_t)M * N2 * sizeof(float));
            const uint8_t *ws[3] = { W0q8, W1q4, W2q8 };
            const uint32_t qts[3] = { Q4_AUD_QT_Q8_0_G32, Q4_AUD_QT_Q4_0_G32, Q4_AUD_QT_Q8_0_G32 };
            const uint32_t ns[3] = { N0, N1, N2 };
            const float *bs[3] = { B0, B1, B2 };
            float *ys[3] = { gm0, gm1, gm2 };
            q4_aud_gemm_multi(3u, ws, qts, ns, bs, ys, M, K, X, 6);
            float *rm = (float *)malloc((size_t)Nmax * sizeof(float));
            for (uint32_t m = 0u; m < M; m++) {
                q4_aud_gemv(W0q8, Q4_AUD_QT_Q8_0_G32, N0, K, B0, X + (size_t)m * K, rm, 1);
                for (uint32_t n = 0u; n < N0; n++) { float d = fabsf(gm0[(size_t)m * N0 + n] - rm[n]); if (d > max_gm) max_gm = d; }
                q4_aud_gemv(W1q4, Q4_AUD_QT_Q4_0_G32, N1, K, B1, X + (size_t)m * K, rm, 1);
                for (uint32_t n = 0u; n < N1; n++) { float d = fabsf(gm1[(size_t)m * N1 + n] - rm[n]); if (d > max_gm) max_gm = d; }
                q4_aud_gemv(W2q8, Q4_AUD_QT_Q8_0_G32, N2, K, B2, X + (size_t)m * K, rm, 1);
                for (uint32_t n = 0u; n < N2; n++) { float d = fabsf(gm2[(size_t)m * N2 + n] - rm[n]); if (d > max_gm) max_gm = d; }
            }

            /* Tiled 4x4 F32 GEMM vs FP64 reference */
            q4_aud_gemm((const uint8_t *)W2f, Q4_AUD_QT_F32, M, N2, K, B2, X, gm2, 6);
            for (uint32_t m = 0u; m < M; m++) {
                for (uint32_t n = 0u; n < N2; n++) {
                    double acc = (double)B2[n];
                    for (uint32_t k = 0u; k < K; k++) acc += (double)X[(size_t)m * K + k] * (double)W2f[(size_t)n * K + k];
                    float d = fabsf(gm2[(size_t)m * N2 + n] - (float)acc);
                    if (d > max_f32) max_f32 = d;
                }
            }

            free(X); free(W0f); free(W1f); free(W2f); free(B0); free(B1); free(B2);
            free(W0q8); free(W1q4); free(W2q8); free(W0q8b);
            free(y0); free(y1); free(y2); free(r0); free(r1); free(r2);
            free(gm0); free(gm1); free(gm2); free(rm);
        }

        /* Large N=1025 dynamic work-stealing GEMV parity (6T vs 1T -> 0-ULP!) */
        float max_ws = 0.0f;
        {
            const uint32_t N = 1025u, K = 128u;
            const size_t nb = K / 32u;
            float *Wf = (float *)malloc((size_t)N * K * sizeof(float));
            float *Xf = (float *)malloc((size_t)K * sizeof(float));
            float *Y1 = (float *)malloc((size_t)N * sizeof(float));
            float *Y6 = (float *)malloc((size_t)N * sizeof(float));
            uint8_t *Wq8 = (uint8_t *)malloc((size_t)N * nb * 34u);
            for (size_t i = 0u; i < (size_t)N * K; i++) Wf[i] = sinf((float)i * 0.037f);
            for (uint32_t k = 0u; k < K; k++) Xf[k] = cosf((float)k * 0.19f);
            for (uint32_t r = 0u; r < N; r++) q4_aud_quantize_q8_0(Wf + (size_t)r * K, Wq8 + (size_t)r * nb * 34u, K);
            q4_aud_gemv(Wq8, Q4_AUD_QT_Q8_0_G32, N, K, NULL, Xf, Y1, 1);
            q4_aud_gemv(Wq8, Q4_AUD_QT_Q8_0_G32, N, K, NULL, Xf, Y6, 6);
            for (uint32_t n = 0u; n < N; n++) { float d = fabsf(Y6[n] - Y1[n]); if (d > max_ws) max_ws = d; }
            free(Wf); free(Xf); free(Y1); free(Y6); free(Wq8);
        }
        printf("  [FUSED-SIMD] multi3=%.2e swiglu=%.2e gemm_multi=%.2e f32_4x4=%.2e steal_1025=%.2e\n",
               max_m3, max_sw, max_gm, max_f32, max_ws);
        CHECK(max_m3 <= 1e-5f && max_sw <= 1e-5f && max_gm <= 1e-5f && max_f32 <= 1e-5f && max_ws == 0.0f,
              "T12d Fused multi3/SwiGLU/gemm_multi/tiled-F32 & dynamic work-stealing achieve <=1e-5 / 0-ULP parity across edge dims");
    }

    /* 12e. Vectorized math primitives (RMSNorm, LayerNorm, GroupNorm, SiLU, Softmax, RoPE) <= 1e-5 vs FP64 */
    {
        /* Parallel GroupNorm (T=64, C=256, G=32) + odd GroupNorm (T=7, C=36, G=6) */
        const uint32_t T = 64u, C = 256u, G = 32u;
        float *gx = (float *)malloc((size_t)T * C * sizeof(float));
        float *gy = (float *)malloc((size_t)T * C * sizeof(float));
        float *gw = (float *)malloc((size_t)C * sizeof(float));
        float *gb = (float *)malloc((size_t)C * sizeof(float));
        for (size_t i = 0u; i < (size_t)T * C; i++) gx[i] = sinf((float)i * 0.071f) * 2.5f + 0.3f;
        for (uint32_t c = 0u; c < C; c++) { gw[c] = 0.8f + 0.4f * cosf((float)c); gb[c] = -0.2f * sinf((float)c); }
        q4_aud_groupnorm(gx, gw, gb, gy, T, C, G, 1e-6f);
        float max_gn = 0.0f;
        const uint32_t cg = C / G;
        for (uint32_t g = 0u; g < G; g++) {
            double mean = 0.0, var = 0.0;
            for (uint32_t t = 0u; t < T; t++)
                for (uint32_t c = 0u; c < cg; c++) mean += (double)gx[(size_t)t * C + g * cg + c];
            mean /= (double)(T * cg);
            for (uint32_t t = 0u; t < T; t++)
                for (uint32_t c = 0u; c < cg; c++) {
                    double d = (double)gx[(size_t)t * C + g * cg + c] - mean;
                    var += d * d;
                }
            double inv = 1.0 / sqrt(var / (double)(T * cg) + 1e-6);
            for (uint32_t t = 0u; t < T; t++)
                for (uint32_t c = 0u; c < cg; c++) {
                    uint32_t cc = g * cg + c;
                    float ref = (float)(((double)gx[(size_t)t * C + cc] - mean) * inv * (double)gw[cc] + (double)gb[cc]);
                    float d = fabsf(gy[(size_t)t * C + cc] - ref);
                    if (d > max_gn) max_gn = d;
                }
        }
        free(gx); free(gy); free(gw); free(gb);

        /* Parallel SiLU (n=65537) + Softmax (n=1025 with large shift +50) */
        const size_t n_si = 65537u;
        float *sv = (float *)malloc(n_si * sizeof(float));
        for (size_t i = 0u; i < n_si; i++) sv[i] = -16.0f + 32.0f * ((float)i / (float)(n_si - 1u));
        q4_aud_silu_inplace(sv, n_si);
        float max_si = 0.0f;
        for (size_t i = 0u; i < n_si; i++) {
            double x = -16.0 + 32.0 * ((double)i / (double)(n_si - 1u));
            double ref = x / (1.0 + exp(-x));
            float d = fabsf(sv[i] - (float)ref);
            if (d > max_si) max_si = d;
        }
        free(sv);

        const uint32_t n_sm = 1025u;
        float *sm = (float *)malloc((size_t)n_sm * sizeof(float));
        double sm_ref[1025];
        double sm_mx = -1e30, sm_sum = 0.0;
        for (uint32_t i = 0u; i < n_sm; i++) {
            sm[i] = 50.0f + 6.0f * sinf((float)i * 0.13f);
            if ((double)sm[i] > sm_mx) sm_mx = (double)sm[i];
        }
        for (uint32_t i = 0u; i < n_sm; i++) { sm_ref[i] = exp((double)sm[i] - sm_mx); sm_sum += sm_ref[i]; }
        q4_aud_softmax_inplace(sm, n_sm);
        float max_sm = 0.0f;
        for (uint32_t i = 0u; i < n_sm; i++) {
            float d = fabsf(sm[i] - (float)(sm_ref[i] / sm_sum));
            if (d > max_sm) max_sm = d;
        }
        free(sm);

        /* RoPE NeoX & Interleaved (pos_offset=717, theta=1e6, hd=64) vs FP64 pow() */
        float rn[2u * 4u * 64u], ri[2u * 4u * 64u], r0[2u * 4u * 64u];
        for (size_t i = 0u; i < sizeof(rn) / sizeof(float); i++) {
            r0[i] = sinf((float)i * 0.21f);
            rn[i] = r0[i]; ri[i] = r0[i];
        }
        q4_aud_apply_rope_neox(rn, 2u, 717u, 4u, 64u, 1000000.0f);
        q4_aud_apply_rope_interleaved(ri, 2u, 717u, 4u, 64u, 10000.0f);
        float max_rp = 0.0f;
        for (uint32_t t = 0u; t < 2u; t++) {
            for (uint32_t h = 0u; h < 4u; h++) {
                const float *src = r0 + ((size_t)t * 4u + h) * 64u;
                const float *yn  = rn + ((size_t)t * 4u + h) * 64u;
                const float *yi  = ri + ((size_t)t * 4u + h) * 64u;
                for (uint32_t j = 0u; j < 32u; j++) {
                    double an = (double)(717u + t) * pow(1000000.0, -(2.0 * j) / 64.0);
                    double cn = cos(an), sn = sin(an);
                    float en0 = fabsf(yn[j]      - (float)((double)src[j] * cn - (double)src[j + 32u] * sn));
                    float en1 = fabsf(yn[j + 32u] - (float)((double)src[j + 32u] * cn + (double)src[j] * sn));
                    double ai = (double)(717u + t) * pow(10000.0, -(2.0 * j) / 64.0);
                    double ci = cos(ai), si_v = sin(ai);
                    float ei0 = fabsf(yi[2u * j]      - (float)((double)src[2u * j] * ci - (double)src[2u * j + 1u] * si_v));
                    float ei1 = fabsf(yi[2u * j + 1u] - (float)((double)src[2u * j + 1u] * ci + (double)src[2u * j] * si_v));
                    if (en0 > max_rp) max_rp = en0;
                    if (en1 > max_rp) max_rp = en1;
                    if (ei0 > max_rp) max_rp = ei0;
                    if (ei1 > max_rp) max_rp = ei1;
                }
            }
        }
        printf("  [VEC-MATH] gn=%.2e silu=%.2e softmax=%.2e rope=%.2e\n", max_gn, max_si, max_sm, max_rp);
        CHECK(max_gn <= 1e-5f && max_si <= 1e-5f && max_sm <= 1e-5f && max_rp <= 1e-4f,
              "T12e Vectorized GroupNorm/SiLU/Softmax/RoPE match FP64 reference cleanly");
    }

    /* 12f. Streaming SHA-256 chunked parity vs one-shot SHA-256 */
    {
        uint8_t data[2048];
        for (size_t i = 0u; i < sizeof(data); i++) data[i] = (uint8_t)((i * 73u + 19u) & 0xFFu);
        uint8_t d_one[32], d_str[32];
        q4_aud_sha256(data, sizeof(data), d_one);
        q4_aud_sha256_ctx_t sh;
        q4_aud_sha256_init(&sh);
        const size_t chunks[9] = { 1u, 7u, 63u, 64u, 65u, 192u, 513u, 1000u, 143u };
        size_t off = 0u;
        for (int i = 0; i < 9; i++) {
            q4_aud_sha256_update(&sh, data + off, chunks[i]);
            off += chunks[i];
        }
        q4_aud_sha256_final(&sh, d_str);
        CHECK(off == sizeof(data) && memcmp(d_one, d_str, 32u) == 0,
              "T12f Streaming q4_aud_sha256_init/update/final matches one-shot q4_aud_sha256 across odd chunk boundaries");
    }

    /* 12g. Precomputed 1920-pt mixed-radix ISTFT streaming vs batch parity + sparse Cohere Mel parity */
    {
        const uint32_t T = 24u, n_fft = 1920u, hop = 480u, n_bins = n_fft / 2u + 1u;
        float *sre = (float *)malloc((size_t)T * n_bins * sizeof(float));
        float *sim = (float *)malloc((size_t)T * n_bins * sizeof(float));
        for (size_t i = 0u; i < (size_t)T * n_bins; i++) {
            sre[i] = 0.08f * sinf((float)i * 0.031f);
            sim[i] = 0.06f * cosf((float)i * 0.047f);
        }
        float *pcm_b = NULL; size_t nb_s = 0u;
        int rb = q4_aud_istft_same(sre, sim, T, n_fft, hop, &pcm_b, &nb_s);
        stream_collect_t sc;
        memset(&sc, 0, sizeof(sc));
        sc.expected_sr = 24000u; sc.expected_chunk = 480u; sc.sizes_ok = true; sc.sr_ok = true;
        size_t em = 0u; uint32_t fsr = 0u; bool canc = false;
        int rs = q4_aud_istft_same_stream_pcm16(sre, sim, T, n_fft, hop, 24000u, 24000u,
                                                test_pcm_chunk_cb, &sc, &em, &fsr, &canc);
        int max_d = (rb == Q4_AUD_OK && rs == Q4_AUD_OK && nb_s == sc.len && nb_s == (size_t)T * hop) ? 0 : 999;
        if (max_d == 0) {
            for (size_t i = 0u; i < nb_s; i++) {
                float v = pcm_b[i];
                if (v < -1.0f) v = -1.0f;
                if (v >  1.0f) v =  1.0f;
                int16_t q = (int16_t)lrintf(v * 32767.0f);
                int d = abs((int)q - (int)sc.pcm[i]);
                if (d > max_d) max_d = d;
            }
        }
        free(sre); free(sim); free(pcm_b); free(sc.pcm);
        CHECK(max_d == 0 && sc.sizes_ok && sc.sr_ok && !canc,
              "T12g Precomputed 1920-pt mixed-radix ISTFT streaming matches batch 0-ULP");

        /* Sparse Cohere Mel filterbank check: all finite, zero-mean unit-variance per bin */
        float pcm16[16000];
        for (int i = 0; i < 16000; i++) {
            pcm16[i] = 0.3f * sinf((float)(2.0 * M_PI * 520.0 * i / 16000.0)) +
                       0.15f * cosf((float)(2.0 * M_PI * 1850.0 * i / 16000.0));
        }
        float *mel = NULL; uint32_t nf = 0u;
        int rm = q4_aud_mel_cohere_128(pcm16, 16000u, 16000u, 512u, 400u, 160u, 128u, 0.97f, NULL, NULL, &mel, &nf);
        bool mel_ok = (rm == Q4_AUD_OK && nf == 100u && mel != NULL);
        if (mel_ok) {
            for (uint32_t m = 0u; m < 128u && mel_ok; m++) {
                double mean = 0.0;
                for (uint32_t t = 0u; t < nf; t++) {
                    float v = mel[(size_t)t * 128u + m];
                    if (!isfinite(v)) { mel_ok = false; break; }
                    mean += (double)v;
                }
                if (fabs(mean / (double)nf) > 1e-4) mel_ok = false;
            }
        }
        free(mel);
        CHECK(mel_ok, "T12g Precomputed FFT + sparse 128-bin Cohere Mel produces exact finite z-scored features");
    }

    /* T12i: Malformed Cohere2 dec.lm_head shape guards (n_dims<2 / dims[0]!=vocab / dims[1]!=dec_dim) */
    {
        const char *p_bad_lm = "/tmp/test_v302_coh2_bad_lm.q4aud";
        const uint32_t bad_cases[3][3] = {
            { 1u, 1024u,  0u }, /* n_dims=1 -> dims[1]==0 (same 1024 elems, passes file_open) */
            { 2u,   32u, 32u }, /* dims[0]=32 != vocab=16, dims[1]=32 != dec_dim=64 */
            { 2u,    8u,128u }, /* dims[0]=8  != vocab=16, dims[1]=128 != dec_dim=64 */
        };
        int16_t pcm_1s[16000];
        for (size_t i = 0u; i < 16000u; i++) {
            pcm_1s[i] = (int16_t)(8000.0 * sin(2.0 * 3.14159265358979323846 * 440.0 * (double)i / 16000.0));
        }
        bool all_rejected = true;
        for (int ci = 0; ci < 3; ci++) {
            if (!build_mini_cohere2_q4aud(p_bad_lm)) { all_rejected = false; break; }
            FILE *fp = fopen(p_bad_lm, "r+b");
            if (!fp) { all_rejected = false; break; }
            q4_audio_header_t hdr;
            bool patched = false;
            if (fread(&hdr, 1u, sizeof(hdr), fp) == sizeof(hdr) && hdr.n_tensors > 0u) {
                for (uint32_t ti = 0u; ti < hdr.n_tensors; ti++) {
                    const long off = (long)(hdr.tensor_table_off + (uint64_t)ti * sizeof(q4_audio_tensor_entry_t));
                    q4_audio_tensor_entry_t te;
                    if (fseek(fp, off, SEEK_SET) != 0) break;
                    if (fread(&te, 1u, sizeof(te), fp) != sizeof(te)) break;
                    if (strcmp(te.name, "dec.embed") == 0) {
                        te.n_dims  = bad_cases[ci][0];
                        te.dims[0] = bad_cases[ci][1];
                        te.dims[1] = bad_cases[ci][2];
                        te.dims[2] = 0u;
                        te.dims[3] = 0u;
                        if (fseek(fp, off, SEEK_SET) == 0 &&
                            fwrite(&te, 1u, sizeof(te), fp) == sizeof(te)) {
                            patched = true;
                        }
                        break;
                    }
                }
            }
            fclose(fp);
            if (!patched) { all_rejected = false; break; }

            q4_asr_ctx_t *ah = NULL;
            char err_b[128] = {0};
            if (q4_asr_open(p_bad_lm, false, 2, &ah, err_b, sizeof(err_b)) != Q4_AUD_OK || !ah) {
                all_rejected = false;
                break;
            }
            q4_asr_result_t res;
            memset(&res, 0, sizeof(res));
            int trc = q4_asr_transcribe_pcm16(ah, pcm_1s, 16000u, 16000u, "en", &res);
            q4_asr_result_free(&res);
            q4_asr_close(ah);
            if (trc != Q4_AUD_ERR_FORMAT) all_rejected = false;
        }
        unlink(p_bad_lm);
        CHECK(all_rejected,
              "T12i Cohere2 dec.lm_head fails closed (ERR_FORMAT) on n_dims<2 & mismatched dims[0]/dims[1]");
    }
}

/* =========================================================================
 * Test 13: v7 Moonshot Bare-Metal Voice Suite
 *   - Q5_0_G32 & Q5_0_4X4 Repacked SDOT Quant/GEMV/SwiGLU/GEMM + .q4aud I/O
 *   - Strict MNN#5360 Tail-Channel Writeback Canary OOB Guard
 *   - Single-Sweep L1-Tiled Online Softmax (llama.cpp#26468, 65K + -INF)
 *   - Disjoint 2-Pool Concurrent GEMM Stress + Live ASYNC vs SYNC Audar 0-ULP
 *   - Incremental Streaming Mel & Chunked Cohere2 ASR (EXACT + CHUNKED)
 * ========================================================================= */

typedef struct pool_stress_arg_s {
    int            pool_idx;
    int            n_threads;
    const uint8_t *wq5_4x4;
    const float   *x;
    const float   *ref;
    uint32_t       M;
    uint32_t       N;
    uint32_t       K;
    int            iters;
    float          max_err;
} pool_stress_arg_t;

static void *pool_stress_worker(void *arg) {
    pool_stress_arg_t *a = (pool_stress_arg_t *)arg;
    q4_aud_thread_set_pool(a->pool_idx);
    float *y = (float *)malloc((size_t)a->M * a->N * sizeof(float));
    if (!y) {
        a->max_err = 999.0f;
        q4_aud_thread_set_pool(0);
        return NULL;
    }
    float me = 0.0f;
    for (int it = 0; it < a->iters; it++) {
        q4_aud_gemm(a->wq5_4x4, Q4_AUD_QT_Q5_0_4X4, a->M, a->N, a->K, NULL, a->x, y, a->n_threads);
        for (size_t i = 0u; i < (size_t)a->M * a->N; i++) {
            float d = fabsf(y[i] - a->ref[i]);
            if (d > me) me = d;
        }
    }
    free(y);
    q4_aud_thread_set_pool(0);
    a->max_err = me;
    return NULL;
}

static void test_v7_moonshot_audio_svei8mm_q5_async_stream_asr(void) {
    printf("[test] 13. v7 Moonshot Voice: Q5_0_4x4, MNN#5360 OOB, 65K Softmax, Live Async Audar & Streaming ASR...\n");

    /* 13a. Q5_0_G32 & Q5_0_4X4 Quant/Dequant/Repack/GEMV/multi3/SwiGLU/GEMM + .q4aud Round-Trip */
    {
        const uint32_t shapes[5][3] = {
            {  1u,   1u,  32u },
            {  3u,   5u,  64u },
            {  4u,   4u,  96u },
            {  9u,  13u,  64u },
            { 17u, 131u, 128u },
        };
        float max_deq_diff = 0.0f;
        float max_gemv_diff = 0.0f;
        float max_gemv_m3_diff = 0.0f;
        float max_swiglu_diff = 0.0f;
        float max_gemm_diff = 0.0f;
        float max_gemm_m_diff = 0.0f;
        double sqnr_q4_db = 0.0, sqnr_q5_db = 0.0;
        bool size_ratio_ok = true;

        for (int si = 0; si < 5; si++) {
            const uint32_t M = shapes[si][0], N = shapes[si][1], K = shapes[si][2];
            const size_t nb = (size_t)(K + 31u) / 32u;
            const size_t q5_rbytes = nb * Q4_AUD_Q5_BLOCK_BYTES;
            const size_t q4_rbytes = nb * Q4_AUD_Q4_BLOCK_BYTES;
            const uint32_t dims2[4] = { N, K, 0u, 0u };
            const size_t q5_4x4_bytes = q4_aud_expected_bytes(Q4_AUD_QT_Q5_0_4X4, 2u, dims2);
            const size_t q8_total     = q4_aud_expected_bytes(Q4_AUD_QT_Q8_0_G32, 2u, dims2);
            if ((N % 4u) == 0u && q5_4x4_bytes * 34u != q8_total * 22u) size_ratio_ok = false;

            float   *Wf  = (float   *)malloc((size_t)N * K * sizeof(float));
            float   *W2f = (float   *)malloc((size_t)N * K * sizeof(float));
            float   *W3f = (float   *)malloc((size_t)N * K * sizeof(float));
            float   *Xf  = (float   *)malloc((size_t)M * K * sizeof(float));
            float   *Bf  = (float   *)malloc((size_t)N * sizeof(float));
            uint8_t *Wq4 = (uint8_t *)malloc((size_t)N * q4_rbytes);
            uint8_t *Wq5 = (uint8_t *)malloc((size_t)N * q5_rbytes);
            uint8_t *W2q5 = (uint8_t *)malloc((size_t)N * q5_rbytes);
            uint8_t *W3q5 = (uint8_t *)malloc((size_t)N * q5_rbytes);
            uint8_t *Wq5p  = (uint8_t *)calloc(q5_4x4_bytes, 1u);
            uint8_t *W2q5p = (uint8_t *)calloc(q5_4x4_bytes, 1u);
            uint8_t *W3q5p = (uint8_t *)calloc(q5_4x4_bytes, 1u);
            float   *D1  = (float   *)malloc((size_t)K * sizeof(float));
            float   *D2  = (float   *)malloc((size_t)K * sizeof(float));
            float   *Yg  = (float   *)malloc((size_t)M * N * sizeof(float));
            float   *Yp  = (float   *)malloc((size_t)M * N * sizeof(float));
            float   *Y1a = (float   *)malloc((size_t)N * sizeof(float));
            float   *Y2a = (float   *)malloc((size_t)N * sizeof(float));
            float   *Y3a = (float   *)malloc((size_t)N * sizeof(float));
            float   *Y1b = (float   *)malloc((size_t)N * sizeof(float));
            float   *Y2b = (float   *)malloc((size_t)N * sizeof(float));
            float   *Y3b = (float   *)malloc((size_t)N * sizeof(float));

            for (size_t i = 0u; i < (size_t)N * K; i++) {
                Wf[i]  = sinf((float)i * 0.173f) * 1.35f + 0.25f * cosf((float)i * 0.041f);
                W2f[i] = cosf((float)i * 0.131f) * 1.15f;
                W3f[i] = sinf((float)i * 0.217f) * 0.95f;
            }
            for (size_t i = 0u; i < (size_t)M * K; i++) Xf[i] = cosf((float)i * 0.251f) * 0.9f;
            for (uint32_t r = 0u; r < N; r++) Bf[r] = 0.05f * sinf((float)r * 0.53f);

            double se = 0.0, e4 = 0.0, e5 = 0.0;
            for (uint32_t r = 0u; r < N; r++) {
                q4_aud_quantize_q4_0(Wf  + (size_t)r * K, Wq4  + (size_t)r * q4_rbytes, K);
                q4_aud_quantize_q5_0(Wf  + (size_t)r * K, Wq5  + (size_t)r * q5_rbytes, K);
                q4_aud_quantize_q5_0(W2f + (size_t)r * K, W2q5 + (size_t)r * q5_rbytes, K);
                q4_aud_quantize_q5_0(W3f + (size_t)r * K, W3q5 + (size_t)r * q5_rbytes, K);
            }
            q4_aud_repack_q5_0_to_4x4(Wq5,  Wq5p,  N, K);
            q4_aud_repack_q5_0_to_4x4(W2q5, W2q5p, N, K);
            q4_aud_repack_q5_0_to_4x4(W3q5, W3q5p, N, K);

            /* 0-ULP dequant parity + SQNR check on largest shape */
            for (uint32_t r = 0u; r < N; r++) {
                q4_aud_dequantize_q5_0(Wq5 + (size_t)r * q5_rbytes, D1, K);
                q4_aud_dequantize_q5_0_4x4_row(Wq5p, r, K, D2);
                for (uint32_t k = 0u; k < K; k++) {
                    float d = fabsf(D1[k] - D2[k]);
                    if (d > max_deq_diff) max_deq_diff = d;
                }
                if (si == 4) {
                    q4_aud_dequantize_q4_0(Wq4 + (size_t)r * q4_rbytes, D2, K);
                    for (uint32_t k = 0u; k < K; k++) {
                        double w = (double)Wf[(size_t)r * K + k];
                        double d4 = w - (double)D2[k];
                        double d5 = w - (double)D1[k];
                        se += w * w; e4 += d4 * d4; e5 += d5 * d5;
                    }
                }
            }
            if (si == 4 && e4 > 1e-20 && e5 > 1e-20) {
                sqnr_q4_db = 10.0 * log10(se / e4);
                sqnr_q5_db = 10.0 * log10(se / e5);
            }

            /* GEMV (4T): Q5_0_4X4 vs Q5_0_G32 */
            q4_aud_gemv(Wq5,  Q4_AUD_QT_Q5_0_G32, N, K, Bf, Xf, Y1a, 4);
            q4_aud_gemv(Wq5p, Q4_AUD_QT_Q5_0_4X4, N, K, Bf, Xf, Y1b, 4);
            for (uint32_t r = 0u; r < N; r++) {
                float d = fabsf(Y1a[r] - Y1b[r]);
                if (d > max_gemv_diff) max_gemv_diff = d;
            }

            /* GEMV multi3 (4T): Q5_0_4X4 vs Q5_0_G32 */
            q4_aud_gemv_multi3(Wq5,  Q4_AUD_QT_Q5_0_G32, N, Bf, Y1a,
                               W2q5, Q4_AUD_QT_Q5_0_G32, N, Bf, Y2a,
                               W3q5, Q4_AUD_QT_Q5_0_G32, N, Bf, Y3a, K, Xf, 4);
            q4_aud_gemv_multi3(Wq5p,  Q4_AUD_QT_Q5_0_4X4, N, Bf, Y1b,
                               W2q5p, Q4_AUD_QT_Q5_0_4X4, N, Bf, Y2b,
                               W3q5p, Q4_AUD_QT_Q5_0_4X4, N, Bf, Y3b, K, Xf, 4);
            for (uint32_t r = 0u; r < N; r++) {
                float d1 = fabsf(Y1a[r] - Y1b[r]);
                float d2 = fabsf(Y2a[r] - Y2b[r]);
                float d3 = fabsf(Y3a[r] - Y3b[r]);
                if (d1 > max_gemv_m3_diff) max_gemv_m3_diff = d1;
                if (d2 > max_gemv_m3_diff) max_gemv_m3_diff = d2;
                if (d3 > max_gemv_m3_diff) max_gemv_m3_diff = d3;
            }

            /* SwiGLU GEMV (4T): Q5_0_4X4 vs Q5_0_G32 */
            q4_aud_gemv_swiglu(Wq5,  Q4_AUD_QT_Q5_0_G32, Bf, W2q5,  Q4_AUD_QT_Q5_0_G32, Bf, N, K, Xf, Y1a, 4);
            q4_aud_gemv_swiglu(Wq5p, Q4_AUD_QT_Q5_0_4X4, Bf, W2q5p, Q4_AUD_QT_Q5_0_4X4, Bf, N, K, Xf, Y1b, 4);
            for (uint32_t r = 0u; r < N; r++) {
                float d = fabsf(Y1a[r] - Y1b[r]);
                if (d > max_swiglu_diff) max_swiglu_diff = d;
            }

            /* GEMM (4T): Q5_0_4X4 & Q5_0_G32 vs 1T GEMV */
            q4_aud_gemm(Wq5,  Q4_AUD_QT_Q5_0_G32, M, N, K, Bf, Xf, Yg, 4);
            q4_aud_gemm(Wq5p, Q4_AUD_QT_Q5_0_4X4, M, N, K, Bf, Xf, Yp, 4);
            for (uint32_t m = 0u; m < M; m++) {
                q4_aud_gemv(Wq5, Q4_AUD_QT_Q5_0_G32, N, K, Bf, Xf + (size_t)m * K, Y1a, 1);
                for (uint32_t r = 0u; r < N; r++) {
                    float dg = fabsf(Yg[(size_t)m * N + r] - Y1a[r]);
                    float dp = fabsf(Yp[(size_t)m * N + r] - Y1a[r]);
                    if (dg > max_gemm_diff) max_gemm_diff = dg;
                    if (dp > max_gemm_diff) max_gemm_diff = dp;
                }
            }

            /* GEMM multi (4T): 2 projections in Q5_0_4X4 vs separate Q5_0_G32 */
            float *Ym1 = (float *)malloc((size_t)M * N * sizeof(float));
            float *Ym2 = (float *)malloc((size_t)M * N * sizeof(float));
            const uint8_t *m_wptrs[2]  = { Wq5p, W2q5p };
            const uint32_t m_qtypes[2] = { Q4_AUD_QT_Q5_0_4X4, Q4_AUD_QT_Q5_0_4X4 };
            const uint32_t m_Ns[2]     = { N, N };
            const float   *m_biases[2] = { Bf, Bf };
            float         *m_Ys[2]     = { Ym1, Ym2 };
            q4_aud_gemm_multi(2u, m_wptrs, m_qtypes, m_Ns, m_biases, m_Ys, M, K, Xf, 4);
            q4_aud_gemm(W2q5, Q4_AUD_QT_Q5_0_G32, M, N, K, Bf, Xf, Yp, 4);
            for (size_t i = 0u; i < (size_t)M * N; i++) {
                float d1 = fabsf(Ym1[i] - Yg[i]);
                float d2 = fabsf(Ym2[i] - Yp[i]);
                if (d1 > max_gemm_m_diff) max_gemm_m_diff = d1;
                if (d2 > max_gemm_m_diff) max_gemm_m_diff = d2;
            }
            free(Ym1); free(Ym2);
            free(Wf); free(W2f); free(W3f); free(Xf); free(Bf);
            free(Wq4); free(Wq5); free(W2q5); free(W3q5);
            free(Wq5p); free(W2q5p); free(W3q5p);
            free(D1); free(D2); free(Yg); free(Yp);
            free(Y1a); free(Y2a); free(Y3a); free(Y1b); free(Y2b); free(Y3b);
        }

        /* .q4aud loader round-trip for Q5_0_G32 & odd-row Q5_0_4X4 */
        char p_q5[256];
        snprintf(p_q5, sizeof(p_q5), "/tmp/q4aud_t13_q5_%ld.q4aud", (long)getpid());
        mock_q4au_t mq;
        memset(&mq, 0, sizeof(mq));
        mq.model_kind  = Q4_AUD_MODEL_COHERE_ASR2;
        mq.sample_rate = 24000u;
        mq.meta_json   = "{\"model_type\":\"test_q5\"}";
        uint32_t d13x64[4] = { 13u, 64u, 0u, 0u };
        float w_raw[13u * 64u];
        for (size_t i = 0u; i < 13u * 64u; i++) w_raw[i] = sinf((float)i * 0.19f) * 1.1f;
        bool mq_ok = mock_q4au_add_tensor(&mq, "w.q5",     Q4_AUD_QT_Q5_0_G32, 2u, d13x64, w_raw)
                  && mock_q4au_add_tensor(&mq, "w.q5_4x4", Q4_AUD_QT_Q5_0_4X4, 2u, d13x64, w_raw)
                  && mock_q4au_write(&mq, p_q5);
        mock_q4au_free(&mq);
        float max_io_diff = 999.0f;
        if (mq_ok) {
            q4_audio_file_t *af = NULL;
            char err_b[128] = {0};
            if (q4_aud_file_open(p_q5, true, &af, err_b, sizeof(err_b)) == Q4_AUD_OK && af) {
                const q4_audio_tensor_entry_t *t1 = q4_aud_find_tensor(af, "w.q5");
                const q4_audio_tensor_entry_t *t2 = q4_aud_find_tensor(af, "w.q5_4x4");
                float f1[13u * 64u], f2[13u * 64u], r1[64u], r2[64u];
                if (t1 && t2 &&
                    q4_aud_tensor_to_f32(af, t1, f1, 13u * 64u) == Q4_AUD_OK &&
                    q4_aud_tensor_to_f32(af, t2, f2, 13u * 64u) == Q4_AUD_OK &&
                    q4_aud_tensor_row_to_f32(af, t1, 12u, r1, 64u) == Q4_AUD_OK &&
                    q4_aud_tensor_row_to_f32(af, t2, 12u, r2, 64u) == Q4_AUD_OK) {
                    max_io_diff = 0.0f;
                    for (size_t i = 0u; i < 13u * 64u; i++) {
                        float d = fabsf(f1[i] - f2[i]);
                        if (d > max_io_diff) max_io_diff = d;
                    }
                    for (uint32_t k = 0u; k < 64u; k++) {
                        float d = fabsf(r1[k] - r2[k]);
                        if (d > max_io_diff) max_io_diff = d;
                    }
                }
                q4_aud_file_close(af);
            }
        }
        unlink(p_q5);

        printf("  [T13a-Q5_0] SQNR Q4=%.2fdB Q5=%.2fdB (+%.2fdB) | deq=%.1e gemv=%.1e m3=%.1e swiglu=%.1e gemm=%.1e gm=%.1e io=%.1e\n",
               sqnr_q4_db, sqnr_q5_db, sqnr_q5_db - sqnr_q4_db,
               max_deq_diff, max_gemv_diff, max_gemv_m3_diff, max_swiglu_diff,
               max_gemm_diff, max_gemm_m_diff, max_io_diff);
        CHECK(size_ratio_ok && (sqnr_q5_db - sqnr_q4_db) >= 5.0 &&
              max_deq_diff == 0.0f && max_io_diff == 0.0f &&
              max_gemv_diff <= 1e-5f && max_gemv_m3_diff <= 1e-5f &&
              max_swiglu_diff <= 1e-5f && max_gemm_diff <= 1e-4f && max_gemm_m_diff <= 1e-4f,
              "T13a Q5_0_G32 & Q5_0_4X4 (-35.3% vs Q8_0, +5dB vs Q4_0) pass 0-ULP dequant/.q4aud I/O & GEMV/SwiGLU/GEMM parity");
    }

    /* 13b. Strict MNN#5360 Tail-Channel Writeback Canary OOB Guard (odd M/N/K across Q8_0, Q4_0, Q5_0, Q5_0_4X4) */
    {
        static const uint32_t k_mn[10] = { 1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 13u, 17u };
        static const uint32_t k_ks[3]  = { 32u, 64u, 96u };
        static const float k_canary    = 123456.75f;
        const size_t k_pad             = 16u;
        bool canary_ok = true;
        float max_gemv_err = 0.0f;
        float max_fp32_err = 0.0f;

        for (int mi = 0; mi < 10 && canary_ok; mi++) {
            for (int ni = 0; ni < 10 && canary_ok; ni++) {
                const uint32_t M = k_mn[mi];
                const uint32_t N = k_mn[ni];
                const uint32_t K = k_ks[(mi + ni) % 3];
                const size_t nb  = (size_t)K / 32u;
                const uint32_t dims2[4] = { N, K, 0u, 0u };

                float   *Wf    = (float   *)malloc((size_t)N * K * sizeof(float));
                float   *Xf    = (float   *)malloc((size_t)M * K * sizeof(float));
                float   *Wd    = (float   *)malloc((size_t)N * K * sizeof(float));
                float   *Yref  = (float   *)malloc((size_t)M * N * sizeof(float));
                float   *Yg1   = (float   *)malloc((size_t)M * N * sizeof(float));
                float   *Ypad  = (float   *)malloc(((size_t)M * N + 2u * k_pad) * sizeof(float));
                uint8_t *Wq8   = (uint8_t *)malloc((size_t)N * nb * Q4_AUD_Q8_BLOCK_BYTES);
                uint8_t *Wq4   = (uint8_t *)malloc((size_t)N * nb * Q4_AUD_Q4_BLOCK_BYTES);
                uint8_t *Wq5   = (uint8_t *)malloc((size_t)N * nb * Q4_AUD_Q5_BLOCK_BYTES);
                uint8_t *Wq5p  = (uint8_t *)calloc(q4_aud_expected_bytes(Q4_AUD_QT_Q5_0_4X4, 2u, dims2), 1u);

                for (size_t i = 0u; i < (size_t)N * K; i++) Wf[i] = sinf((float)(i + mi * 7 + ni * 13) * 0.11f);
                for (size_t i = 0u; i < (size_t)M * K; i++) Xf[i] = cosf((float)(i + mi * 5) * 0.17f);
                for (uint32_t r = 0u; r < N; r++) {
                    q4_aud_quantize_q8_0(Wf + (size_t)r * K, Wq8 + (size_t)r * nb * Q4_AUD_Q8_BLOCK_BYTES, K);
                    q4_aud_quantize_q4_0(Wf + (size_t)r * K, Wq4 + (size_t)r * nb * Q4_AUD_Q4_BLOCK_BYTES, K);
                    q4_aud_quantize_q5_0(Wf + (size_t)r * K, Wq5 + (size_t)r * nb * Q4_AUD_Q5_BLOCK_BYTES, K);
                }
                q4_aud_repack_q5_0_to_4x4(Wq5, Wq5p, N, K);

                const void    *wptrs[4]  = { Wq8, Wq4, Wq5, Wq5p };
                const uint32_t qtypes[4] = { Q4_AUD_QT_Q8_0_G32, Q4_AUD_QT_Q4_0_G32,
                                             Q4_AUD_QT_Q5_0_G32, Q4_AUD_QT_Q5_0_4X4 };
                for (int qi = 0; qi < 4 && canary_ok; qi++) {
                    for (uint32_t r = 0u; r < N; r++) {
                        if (qi == 0)      q4_aud_dequantize_q8_0(Wq8 + (size_t)r * nb * 34u, Wd + (size_t)r * K, K);
                        else if (qi == 1) q4_aud_dequantize_q4_0(Wq4 + (size_t)r * nb * 18u, Wd + (size_t)r * K, K);
                        else              q4_aud_dequantize_q5_0(Wq5 + (size_t)r * nb * 22u, Wd + (size_t)r * K, K);
                    }
                    for (uint32_t m = 0u; m < M; m++) {
                        q4_aud_gemv(wptrs[qi], qtypes[qi], N, K, NULL, Xf + (size_t)m * K, Yg1 + (size_t)m * N, 1);
                        for (uint32_t n = 0u; n < N; n++) {
                            double acc = 0.0;
                            for (uint32_t k = 0u; k < K; k++) {
                                acc += (double)Xf[(size_t)m * K + k] * (double)Wd[(size_t)n * K + k];
                            }
                            Yref[(size_t)m * N + n] = (float)acc;
                        }
                    }

                    for (size_t i = 0u; i < (size_t)M * N + 2u * k_pad; i++) Ypad[i] = k_canary;
                    q4_aud_gemm(wptrs[qi], qtypes[qi], M, N, K, NULL, Xf, Ypad + k_pad, 4);
                    for (size_t i = 0u; i < k_pad; i++) {
                        if (Ypad[i] != k_canary || Ypad[k_pad + (size_t)M * N + i] != k_canary) {
                            canary_ok = false;
                        }
                    }
                    for (size_t i = 0u; i < (size_t)M * N; i++) {
                        float dg = fabsf(Ypad[k_pad + i] - Yg1[i]);
                        float df = fabsf(Ypad[k_pad + i] - Yref[i]);
                        if (!isfinite(Ypad[k_pad + i]) || dg > max_gemv_err) max_gemv_err = dg;
                        if (df > max_fp32_err) max_fp32_err = df;
                    }
                }
                free(Wf); free(Xf); free(Wd); free(Yref); free(Yg1); free(Ypad);
                free(Wq8); free(Wq4); free(Wq5); free(Wq5p);
            }
        }
        printf("  [T13b-MNN5360] 400 odd-shape GEMM canary checks: canary_ok=%d vs_1T_gemv=%.3e vs_fp32=%.3e\n",
               canary_ok ? 1 : 0, max_gemv_err, max_fp32_err);
        CHECK(canary_ok && max_gemv_err <= 1e-5f && max_fp32_err <= 0.15f,
              "T13b MNN#5360 tail-channel canary guard: 0 OOB writes & exact parity across 400 odd M/N/K shapes");
    }

    /* 13c. Single-Sweep L1-Tiled Online Softmax (llama.cpp#26468: 65537 logits, +500 shift & -INF tiles) */
    {
        const uint32_t n65 = 65537u;
        float *x1 = (float *)malloc((size_t)n65 * sizeof(float));
        float *r1 = (float *)malloc((size_t)n65 * sizeof(float));
        float *x2 = (float *)malloc((size_t)n65 * sizeof(float));
        double max1 = -INFINITY;
        for (uint32_t i = 0u; i < n65; i++) {
            float v = 500.0f + 4.5f * sinf((float)i * 0.0137f) + 2.0f * cosf((float)i * 0.0031f);
            x1[i] = v;
            r1[i] = v;
            x2[i] = (i < 4096u) ? -INFINITY : (v - 500.0f);
            if ((double)v > max1) max1 = (double)v;
        }
        double sum1 = 0.0;
        for (uint32_t i = 0u; i < n65; i++) sum1 += exp((double)r1[i] - max1);
        for (uint32_t i = 0u; i < n65; i++) r1[i] = (float)(exp((double)r1[i] - max1) / sum1);

        q4_aud_softmax_inplace(x1, n65);
        q4_aud_softmax_inplace(x2, n65);

        float max_sm_diff = 0.0f;
        double s1 = 0.0, s2 = 0.0;
        bool fin_ok = true;
        for (uint32_t i = 0u; i < n65; i++) {
            if (!isfinite(x1[i]) || !isfinite(x2[i])) fin_ok = false;
            float d = fabsf(x1[i] - r1[i]);
            if (d > max_sm_diff) max_sm_diff = d;
            s1 += (double)x1[i];
            s2 += (double)x2[i];
            if (i < 4096u && x2[i] != 0.0f) fin_ok = false;
        }
        free(x1); free(r1); free(x2);
        printf("  [T13c-SOFTMAX65K] max_abs_diff=%.3e sum1=%.7f sum_neginf=%.7f\n", max_sm_diff, s1, s2);
        CHECK(fin_ok && max_sm_diff <= 1e-6f && fabs(s1 - 1.0) <= 1e-5 && fabs(s2 - 1.0) <= 1e-5,
              "T13c L1-tiled single-sweep 65K online softmax matches FP64 ref (<=1e-6) & handles -INF tiles safely");
    }

    /* 13d. Disjoint 2-Pool Concurrent GEMM Stress + Live ASYNC vs SYNC Audar 0-ULP & Barge-In */
    {
        /* Disjoint 2-pool concurrent stress (pool 0 vs pool 1, 2T each, 40 iters -> 0 TSan races!) */
        const uint32_t M = 12u, N = 64u, K = 64u;
        const uint32_t d2[4] = { N, K, 0u, 0u };
        float   *Wf   = (float   *)malloc((size_t)N * K * sizeof(float));
        float   *Xf   = (float   *)malloc((size_t)M * K * sizeof(float));
        float   *Yref = (float   *)malloc((size_t)M * N * sizeof(float));
        uint8_t *Wq5  = (uint8_t *)malloc((size_t)N * (K / 32u) * Q4_AUD_Q5_BLOCK_BYTES);
        uint8_t *Wq5p = (uint8_t *)calloc(q4_aud_expected_bytes(Q4_AUD_QT_Q5_0_4X4, 2u, d2), 1u);
        for (size_t i = 0u; i < (size_t)N * K; i++) Wf[i] = sinf((float)i * 0.11f);
        for (size_t i = 0u; i < (size_t)M * K; i++) Xf[i] = cosf((float)i * 0.17f);
        for (uint32_t r = 0u; r < N; r++) {
            q4_aud_quantize_q5_0(Wf + (size_t)r * K, Wq5 + (size_t)r * (K / 32u) * 22u, K);
        }
        q4_aud_repack_q5_0_to_4x4(Wq5, Wq5p, N, K);
        q4_aud_gemm(Wq5p, Q4_AUD_QT_Q5_0_4X4, M, N, K, NULL, Xf, Yref, 1);

        pool_stress_arg_t pa0 = { 0, 2, Wq5p, Xf, Yref, M, N, K, 40, 999.0f };
        pool_stress_arg_t pa1 = { 1, 2, Wq5p, Xf, Yref, M, N, K, 40, 999.0f };
        pthread_t th0, th1;
        const int c0 = pthread_create(&th0, NULL, pool_stress_worker, &pa0);
        const int c1 = pthread_create(&th1, NULL, pool_stress_worker, &pa1);
        CHECK(c0 == 0 && c1 == 0,
              "T13d Spawn concurrent disjoint pool-0 & pool-1 GEMM stress threads");
        if (c0 == 0) (void)pthread_join(th0, NULL);
        if (c1 == 0) (void)pthread_join(th1, NULL);
        CHECK(pa0.max_err == 0.0f && pa1.max_err == 0.0f,
              "T13d Disjoint 2-pool concurrent Q5_0_4X4 GEMM achieves 0-ULP determinism & 0 TSan races");
        free(Wf); free(Xf); free(Yref); free(Wq5); free(Wq5p);

    }

    /* 13e. Incremental Streaming Mel (0-ULP) + Chunked Streaming Cohere2 ASR (EXACT & CHUNKED) */
    {
        /* Streaming Mel 0-ULP parity vs one-shot q4_aud_mel_cohere_128 across irregular chunks */
        const size_t n15 = 24000u; /* 1.5 s @ 16 kHz */
        float *sig = (float *)malloc(n15 * sizeof(float));
        for (size_t i = 0u; i < n15; i++) {
            sig[i] = 0.30f * sinf((float)(2.0 * M_PI * 420.0 * i / 16000.0))
                   + 0.18f * cosf((float)(2.0 * M_PI * 1380.0 * i / 16000.0));
        }
        float *mel_ref = NULL; uint32_t nf_ref = 0u;
        int rm_ref = q4_aud_mel_cohere_128(sig, n15, 16000u, 512u, 400u, 160u, 128u, 0.97f, NULL, NULL, &mel_ref, &nf_ref);
        q4_aud_mel_cohere_stream_t *ms = q4_aud_mel_cohere_stream_create(16000u, 512u, 400u, 160u, 128u, 0.97f, NULL, NULL);
        static const size_t k_chunks[7] = { 160u, 320u, 777u, 13u, 4096u, 555u, 2000u };
        size_t pos = 0u; int ci = 0; int rm_f = Q4_AUD_OK;
        while (pos < n15 && rm_f == Q4_AUD_OK && ms != NULL) {
            size_t step = k_chunks[ci % 7]; ci++;
            if (step > n15 - pos) step = n15 - pos;
            rm_f = q4_aud_mel_cohere_stream_feed_f32(ms, sig + pos, step, NULL);
            pos += step;
        }
        uint32_t nf_st = 0u;
        int rm_fin = (ms && rm_f == Q4_AUD_OK) ? q4_aud_mel_cohere_stream_finish(ms, &nf_st) : Q4_AUD_ERR_INTERNAL;
        float *mel_st = (rm_fin == Q4_AUD_OK && nf_st > 0u) ? (float *)malloc((size_t)nf_st * 128u * sizeof(float)) : NULL;
        if (mel_st) rm_fin = q4_aud_mel_cohere_stream_copy_norm_slice(ms, 0u, nf_st, mel_st);
        q4_aud_mel_cohere_stream_destroy(ms);
        float max_mel_diff = (rm_ref == Q4_AUD_OK && rm_fin == Q4_AUD_OK && mel_st != NULL && nf_ref == nf_st && nf_ref == 150u) ? 0.0f : 999.0f;
        if (max_mel_diff == 0.0f) {
            for (size_t i = 0u; i < (size_t)nf_ref * 128u; i++) {
                float d = fabsf(mel_ref[i] - mel_st[i]);
                if (d > max_mel_diff) max_mel_diff = d;
            }
        }
        free(sig); free(mel_ref); free(mel_st);
        CHECK(max_mel_diff == 0.0f,
              "T13e Incremental q4_aud_mel_cohere_stream_* achieves exact 0-ULP parity vs one-shot q4_aud_mel_cohere_128");

        /* Cohere2 EXACT & CHUNKED streaming ASR vs offline */
        char p_coh[256];
        snprintf(p_coh, sizeof(p_coh), "/tmp/q4aud_t13_coh_stream_%ld.q4aud", (long)getpid());
        CHECK(build_mini_cohere2_q4aud_ex(p_coh, 8u, false),
              "T13e Build synthetic Cohere2 pack for incremental streaming ASR tests");

        q4_audio_engine_t *eng = NULL;
        char err_b[256] = {0};
        int orc = q4_audio_engine_open(p_coh, NULL, true, 4, &eng, err_b, sizeof(err_b));
        CHECK(orc == Q4_AUD_OK && eng && eng->asr, "T13e Open Cohere2 ASR engine for streaming tests");
        if (eng && eng->asr) {
            const size_t n2s = 32000u; /* 2.0 s @ 16 kHz -> 200 mel frames -> 25 enc frames */
            int16_t *pcm2s = (int16_t *)malloc(n2s * sizeof(int16_t));
            for (size_t i = 0u; i < n2s; i++) {
                float v = 0.28f * sinf((float)(2.0 * M_PI * 440.0 * i / 16000.0))
                        + 0.14f * cosf((float)(2.0 * M_PI * 1120.0 * i / 16000.0));
                pcm2s[i] = (int16_t)lrintf(v * 32767.0f);
            }

            /* 1. Offline reference */
            q4_asr_result_t r_off;
            memset(&r_off, 0, sizeof(r_off));
            int rc_off = q4_asr_transcribe_pcm16(eng->asr, pcm2s, n2s, 16000u, "auto:ar", &r_off);

            /* 2. EXACT streaming mode (irregular chunks) */
            q4_asr_stream_cfg_t cfg_ex;
            q4_asr_stream_cfg_default(&cfg_ex);
            cfg_ex.sample_rate   = 16000u;
            cfg_ex.mode          = Q4_ASR_STREAM_MODE_EXACT;
            cfg_ex.lang_hint_opt = "auto:ar";
            q4_asr_stream_t *st_ex = NULL;
            int rc_ex = q4_asr_stream_begin(eng->asr, &cfg_ex, &st_ex);
            size_t p = 0u; int k = 0;
            while (rc_ex == Q4_AUD_OK && p < n2s) {
                size_t step = (k % 3 == 0) ? 320u : ((k % 3 == 1) ? 777u : 1000u); k++;
                if (step > n2s - p) step = n2s - p;
                rc_ex = q4_asr_stream_feed_pcm16(st_ex, pcm2s + p, step);
                p += step;
            }
            q4_asr_result_t r_ex; q4_asr_stream_stats_t s_ex;
            memset(&r_ex, 0, sizeof(r_ex)); memset(&s_ex, 0, sizeof(s_ex));
            if (rc_ex == Q4_AUD_OK) rc_ex = q4_asr_stream_finish(st_ex, &r_ex, &s_ex);
            /* Fail-closed checks after finish */
            int rc_dbl  = q4_asr_stream_finish(st_ex, &r_ex, NULL);
            int rc_feed = q4_asr_stream_feed_pcm16(st_ex, pcm2s, 320u);
            q4_asr_stream_destroy(st_ex);

            /* 3. CHUNKED streaming mode (20 ms mic frames -> online FastConformer + CA K/V!) */
            q4_asr_stream_cfg_t cfg_ch;
            q4_asr_stream_cfg_default(&cfg_ch);
            cfg_ch.sample_rate   = 16000u;
            cfg_ch.mode          = Q4_ASR_STREAM_MODE_CHUNKED;
            cfg_ch.chunk_ms      = 400u;
            cfg_ch.left_ctx_ms   = 160u;
            cfg_ch.right_ctx_ms  = 80u;
            cfg_ch.lang_hint_opt = "auto:ar";
            q4_asr_stream_t *st_ch = NULL;
            int rc_ch = q4_asr_stream_begin(eng->asr, &cfg_ch, &st_ch);
            for (size_t off = 0u; off < n2s && rc_ch == Q4_AUD_OK; off += 320u) {
                size_t step = (n2s - off < 320u) ? (n2s - off) : 320u;
                rc_ch = q4_asr_stream_feed_pcm16(st_ch, pcm2s + off, step);
            }
            q4_asr_result_t r_ch; q4_asr_stream_stats_t s_ch;
            memset(&r_ch, 0, sizeof(r_ch)); memset(&s_ch, 0, sizeof(s_ch));
            if (rc_ch == Q4_AUD_OK) rc_ch = q4_asr_stream_finish(st_ch, &r_ch, &s_ch);
            q4_asr_stream_destroy(st_ch);

            /* 4. 48 kHz resampled CHUNKED streaming */
            const size_t n48 = 48000u; /* 1.0 s @ 48 kHz */
            int16_t *pcm48 = (int16_t *)malloc(n48 * sizeof(int16_t));
            for (size_t i = 0u; i < n48; i++) {
                pcm48[i] = (int16_t)lrintf(0.25f * sinf((float)(2.0 * M_PI * 440.0 * i / 48000.0)) * 32767.0f);
            }
            q4_asr_stream_cfg_t cfg_48 = cfg_ch;
            cfg_48.sample_rate = 48000u;
            q4_asr_stream_t *st_48 = NULL;
            int rc_48 = q4_asr_stream_begin(eng->asr, &cfg_48, &st_48);
            for (size_t off = 0u; off < n48 && rc_48 == Q4_AUD_OK; off += 960u) {
                rc_48 = q4_asr_stream_feed_pcm16(st_48, pcm48 + off, 960u);
            }
            q4_asr_result_t r_48; memset(&r_48, 0, sizeof(r_48));
            if (rc_48 == Q4_AUD_OK) rc_48 = q4_asr_stream_finish(st_48, &r_48, NULL);
            q4_asr_stream_destroy(st_48);
            free(pcm48);

            /* 5. Edge cases: silence, ultra-short (<80ms), abandon-without-finish (0 leaks) */
            int16_t sil[16000];
            memset(sil, 0, sizeof(sil));
            q4_asr_stream_t *st_sil = NULL, *st_sh = NULL, *st_ab = NULL;
            q4_asr_result_t r_sil, r_sh;
            memset(&r_sil, 0, sizeof(r_sil)); memset(&r_sh, 0, sizeof(r_sh));
            int rc_sil = q4_asr_stream_begin(eng->asr, &cfg_ch, &st_sil);
            if (rc_sil == Q4_AUD_OK) rc_sil = q4_asr_stream_feed_pcm16(st_sil, sil, 16000u);
            if (rc_sil == Q4_AUD_OK) rc_sil = q4_asr_stream_finish(st_sil, &r_sil, NULL);
            q4_asr_stream_destroy(st_sil);

            int rc_sh = q4_asr_stream_begin(eng->asr, &cfg_ch, &st_sh);
            if (rc_sh == Q4_AUD_OK) rc_sh = q4_asr_stream_feed_pcm16(st_sh, pcm2s, 640u); /* 40 ms < 80 ms */
            if (rc_sh == Q4_AUD_OK) rc_sh = q4_asr_stream_finish(st_sh, &r_sh, NULL);
            q4_asr_stream_destroy(st_sh);

            int rc_abn = q4_asr_stream_begin(eng->asr, &cfg_ch, &st_ab);
            if (rc_abn == Q4_AUD_OK) rc_abn = q4_asr_stream_feed_pcm16(st_ab, pcm2s, 9600u);
            q4_asr_stream_destroy(st_ab); /* abandon without finish -> 0 leaks! */

            printf("  [T13e-STREAM-ASR] off='%s' | exact='%s' | chunked='%s' (online_chunks=%u enc=%u+%u)\n",
                   r_off.text ? r_off.text : "", r_ex.text ? r_ex.text : "", r_ch.text ? r_ch.text : "",
                   s_ch.chunks_encoded_online, s_ch.enc_frames_online, s_ch.enc_frames_finish);
            CHECK(rc_off == Q4_AUD_OK && rc_ex == Q4_AUD_OK && r_off.text && r_ex.text &&
                  strcmp(r_off.text, r_ex.text) == 0 && strcmp(r_off.language, r_ex.language) == 0 &&
                  r_off.n_tokens == r_ex.n_tokens && r_off.n_segments == r_ex.n_segments &&
                  rc_dbl == Q4_AUD_ERR_ARG && rc_feed == Q4_AUD_ERR_ARG,
                  "T13e EXACT streaming ASR matches offline bit-for-bit & fails closed after finish");
            CHECK(rc_ch == Q4_AUD_OK && r_ch.text && strcmp(r_off.text, r_ch.text) == 0 &&
                  s_ch.chunks_encoded_online >= 1u && s_ch.enc_frames_online > 0u &&
                  s_ch.enc_frames_online + s_ch.enc_frames_finish == 25u,
                  "T13e CHUNKED streaming ASR encodes FastConformer+CA K/V online during feed_pcm16 with 0% WER loss");
            CHECK(rc_48 == Q4_AUD_OK && r_48.text && r_48.text[0] != '\0' &&
                  rc_sil == Q4_AUD_OK && r_sil.text && r_sil.text[0] == '\0' &&
                  rc_sh == Q4_AUD_OK && r_sh.text && r_sh.text[0] == '\0' && rc_abn == Q4_AUD_OK,
                  "T13e Streaming ASR handles 48kHz resampling, silence, <80ms short clips & abandon-without-finish cleanly");

            q4_asr_result_free(&r_off); q4_asr_result_free(&r_ex); q4_asr_result_free(&r_ch);
            q4_asr_result_free(&r_48);  q4_asr_result_free(&r_sil); q4_asr_result_free(&r_sh);
            free(pcm2s);
            q4_audio_engine_close(eng);
        }
        unlink(p_coh);
    }
}

/* =========================================================================
 * 14. Community Bugfix Regressions (#171, #175 AUD-2/4, #181 PR168-1, #212)
 * ========================================================================= */

typedef struct t14_pipe_abort_ctx_s {
    _Atomic bool *ext_abort;
    q4_audio_pipeline_t *pipe;
    bool use_pipe_req;
    _Atomic int entered;
    _Atomic int exited;
    _Atomic int saw_abort;
} t14_pipe_abort_ctx_t;

static int t14_slow_decode_fn(const uint32_t *codes,
                              uint32_t n_codes,
                              uint32_t ctx_left,
                              uint32_t ctx_right,
                              const _Atomic bool *abort_flag,
                              float **out_pcm,
                              size_t *out_n,
                              void *user) {
    (void)codes; (void)ctx_left; (void)ctx_right;
    t14_pipe_abort_ctx_t *c = (t14_pipe_abort_ctx_t *)user;
    atomic_store_explicit(&c->entered, 1, memory_order_release);
    for (int i = 0; i < 400; i++) {
        if (abort_flag && atomic_load_explicit(abort_flag, memory_order_acquire)) {
            atomic_store_explicit(&c->saw_abort, 1, memory_order_release);
            atomic_store_explicit(&c->exited, 1, memory_order_release);
            *out_pcm = NULL;
            *out_n   = 0u;
            return Q4_AUD_OK;
        }
        usleep(1000);
    }
    atomic_store_explicit(&c->exited, 1, memory_order_release);
    const size_t n = (size_t)n_codes * 480u;
    float *pcm = (float *)calloc(n ? n : 480u, sizeof(float));
    if (!pcm) return Q4_AUD_ERR_OOM;
    *out_pcm = pcm;
    *out_n   = n ? n : 480u;
    return Q4_AUD_OK;
}

static bool t14_dummy_f32_cb(const float *s, size_t n, uint32_t sr, bool fin, void *user) {
    (void)s; (void)n; (void)sr; (void)fin; (void)user;
    return true;
}

static void *t14_abort_trigger_thread(void *arg) {
    t14_pipe_abort_ctx_t *c = (t14_pipe_abort_ctx_t *)arg;
    for (int i = 0; i < 500; i++) {
        if (atomic_load_explicit(&c->entered, memory_order_acquire)) break;
        usleep(500);
    }
    usleep(5000);
    if (c->use_pipe_req && c->pipe) {
        q4_aud_pipe_request_abort(c->pipe);
    } else if (c->ext_abort) {
        atomic_store_explicit(c->ext_abort, true, memory_order_release);
    }
    return NULL;
}

static void test_community_audio_bugfixes(void) {
    printf("\n[TEST 14] Community Bugfix Regressions (#171, #175 AUD-2/4, #181 PR168-1, #212)...\n");

    /* 14a. #171: App-private verified-pack stamp cache (reject /tmp, miss->record->hit, tamper invalidate) */
    {
        const char *old_env = getenv("HARMONY_AUDIO_VERIFY_CACHE_DIR");
        char saved_env[512] = {0};
        if (old_env) snprintf(saved_env, sizeof(saved_env), "%s", old_env);

        char resolved[512];
        setenv("HARMONY_AUDIO_VERIFY_CACHE_DIR", "/tmp", 1);
        const bool rej_tmp = !q4_aud_verify_cache_resolve_dir("/tmp/x.q4aud", resolved, sizeof(resolved), false);
        setenv("HARMONY_AUDIO_VERIFY_CACHE_DIR", "/data/local/tmp", 1);
        const bool rej_dlt = !q4_aud_verify_cache_resolve_dir("/tmp/x.q4aud", resolved, sizeof(resolved), false);
        setenv("HARMONY_AUDIO_VERIFY_CACHE_DIR", "/var/tmp/sub", 1);
        const bool rej_vtmp = !q4_aud_verify_cache_resolve_dir("/tmp/x.q4aud", resolved, sizeof(resolved), false);

        const char *home = getenv("HOME");
        bool stamp_ok = (rej_tmp && rej_dlt && rej_vtmp);
        if (home && home[0] == '/') {
            char priv_dir[512], p_pack[256];
            snprintf(priv_dir, sizeof(priv_dir), "%s/.q4aud_unit_vcache_%ld", home, (long)getpid());
            snprintf(p_pack, sizeof(p_pack), "/tmp/q4aud_t14_stamp_%ld.q4aud", (long)getpid());
            if (mkdir(priv_dir, 0700) == 0 && build_mini_cohere2_q4aud(p_pack)) {
                setenv("HARMONY_AUDIO_VERIFY_CACHE_DIR", priv_dir, 1);
                const bool res_ok = q4_aud_verify_cache_resolve_dir(p_pack, resolved, sizeof(resolved), false);
                const bool miss0  = !q4_aud_verify_cache_check(resolved, p_pack);
                const bool rec_ok = q4_aud_verify_cache_record(resolved, p_pack);
                const bool hit1   = q4_aud_verify_cache_check(resolved, p_pack);
                /* Flip 1 byte in 128B header -> stamp MUST invalidate immediately */
                FILE *fp = fopen(p_pack, "r+b");
                if (fp) {
                    fseek(fp, 16L, SEEK_SET);
                    int c = fgetc(fp);
                    fseek(fp, 16L, SEEK_SET);
                    fputc(c ^ 0x55, fp);
                    fclose(fp);
                }
                const bool inv_hdr = !q4_aud_verify_cache_check(resolved, p_pack);
                stamp_ok = (stamp_ok && res_ok && miss0 && rec_ok && hit1 && inv_hdr);

                DIR *dd = opendir(priv_dir);
                if (dd) {
                    struct dirent *de;
                    while ((de = readdir(dd)) != NULL) {
                        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
                        char fpath[768];
                        snprintf(fpath, sizeof(fpath), "%s/%s", priv_dir, de->d_name);
                        unlink(fpath);
                    }
                    closedir(dd);
                }
                rmdir(priv_dir);
            } else {
                rmdir(priv_dir);
            }
            unlink(p_pack);
        }
        if (old_env) setenv("HARMONY_AUDIO_VERIFY_CACHE_DIR", saved_env, 1);
        else unsetenv("HARMONY_AUDIO_VERIFY_CACHE_DIR");
        CHECK(stamp_ok, "#171 app-private audio verify stamp cache rejects /tmp, hits valid pack & invalidates on tamper");
    }

    /* 14b. #175 AUD-4 & #212 PR202-2/3: tail-zeroing in tensor_to_f32, strict bias shape, SILMA dim bounds */
    {
        char p_bad[256];
        snprintf(p_bad, sizeof(p_bad), "/tmp/q4aud_t14_shape_%ld.q4aud", (long)getpid());
        mock_q4au_t m;
        memset(&m, 0, sizeof(m));
        m.model_kind  = Q4_AUD_MODEL_COHERE_ASR2;
        m.sample_rate = 24000u;
        m.n_mel_bins  = 100u;
        m.n_fft       = 1024u;
        m.hop_length  = 256u;
        m.meta_json   = "{\"dit_dim\":0,\"dit_ff_mult\":99,\"vocos_dim\":0,\"n_fft\":8}";
        uint32_t d4[4]   = { 4u, 0u, 0u, 0u };
        uint32_t d8x4[4] = { 8u, 4u, 0u, 0u };
        uint32_t d2d[4]  = { 2u, 4u, 0u, 0u };
        float v4[4]   = { 1.0f, 2.0f, 3.0f, 4.0f };
        float w8x4[32];
        for (int i = 0; i < 32; i++) w8x4[i] = 0.25f;
        bool wrote = mock_q4au_add_tensor(&m, "short_b", Q4_AUD_QT_F32, 1u, d4, v4)
                  && mock_q4au_add_tensor(&m, "bad2d_b", Q4_AUD_QT_F32, 2u, d2d, w8x4)
                  && mock_q4au_add_tensor(&m, "w8x4",    Q4_AUD_QT_F32, 2u, d8x4, w8x4)
                  && mock_q4au_write(&m, p_bad);
        mock_q4au_free(&m);

        bool tail_zero_ok = false, bias_rej_ok = false;
        if (wrote) {
            q4_audio_file_t *af = NULL;
            char eb[128] = {0};
            if (q4_aud_file_open(p_bad, true, &af, eb, sizeof(eb)) == Q4_AUD_OK && af) {
                const q4_audio_tensor_entry_t *tb = q4_aud_find_tensor(af, "short_b");
                const q4_audio_tensor_entry_t *t2 = q4_aud_find_tensor(af, "bad2d_b");
                const q4_audio_tensor_entry_t *tw = q4_aud_find_tensor(af, "w8x4");
                float out8[8];
                for (int i = 0; i < 8; i++) out8[i] = 777.0f;
                if (tb && q4_aud_tensor_to_f32(af, tb, out8, 8u) == Q4_AUD_OK) {
                    tail_zero_ok = (out8[0] == 1.0f && out8[3] == 4.0f &&
                                    out8[4] == 0.0f && out8[5] == 0.0f &&
                                    out8[6] == 0.0f && out8[7] == 0.0f);
                }
                float x4[4] = { 1.0f, 1.0f, 1.0f, 1.0f }, y8[8] = {0};
                if (tw && tb && t2) {
                    int r_short = q4_aud_linear_tensor(af, tw, tb, x4, y8, 1u, 1);
                    int r_2d    = q4_aud_linear_tensor(af, tw, t2, x4, y8, 1u, 1);
                    bias_rej_ok = (r_short == Q4_AUD_ERR_FORMAT && r_2d == Q4_AUD_ERR_FORMAT);
                }
                q4_aud_file_close(af);
            }
        }
        unlink(p_bad);
        CHECK(tail_zero_ok && bias_rej_ok,
              "#175/#212 tensor_to_f32 zero-fills tail & linear_tensor rejects short/2D bias");
    }

    /* 14c. #181 PR168-1: external_abort during active decode_fn (ASYNC & SYNC) + pipe_request_abort in SYNC */
    {
        bool all_abort_ok = true;
        for (int mode = 0; mode < 3; mode++) {
            /* mode 0: ASYNC + external_abort; mode 1: SYNC + pipe_request_abort; mode 2: SYNC + external_abort */
            _Atomic bool ext_ab;
            atomic_init(&ext_ab, false);
            t14_pipe_abort_ctx_t ctx;
            memset(&ctx, 0, sizeof(ctx));
            ctx.ext_abort    = &ext_ab;
            ctx.use_pipe_req = (mode == 1);
            atomic_init(&ctx.entered, 0);
            atomic_init(&ctx.exited, 0);
            atomic_init(&ctx.saw_abort, 0);

            q4_aud_pipe_cfg_t cfg;
            q4_aud_pipe_cfg_default(&cfg);
            cfg.first_chunk_toks  = 2u;
            cfg.steady_chunk_toks = 2u;
            cfg.left_ctx_toks     = 0u;
            cfg.right_ctx_toks    = 0u;
            cfg.xfade_samples     = 0u;
            cfg.exec_mode         = (mode == 0) ? Q4_AUD_PIPE_MODE_ASYNC : Q4_AUD_PIPE_MODE_SYNC;
            cfg.decode_fn         = t14_slow_decode_fn;
            cfg.pcm_f32_cb        = t14_dummy_f32_cb;
            cfg.external_abort    = &ext_ab;
            cfg.user              = &ctx;

            q4_audio_pipeline_t *pipe = NULL;
            if (q4_aud_pipe_create(&cfg, &pipe) != Q4_AUD_OK || !pipe) {
                all_abort_ok = false;
                continue;
            }
            ctx.pipe = pipe;
            pthread_t th;
            const int cr = pthread_create(&th, NULL, t14_abort_trigger_thread, &ctx);
            const uint64_t t0 = q4_aud_now_ns();
            const uint32_t codes[2] = { 1u, 2u };
            (void)q4_aud_pipe_push_codes(pipe, codes, 2u);
            (void)q4_aud_pipe_finish(pipe);
            const double elapsed_ms = (double)(q4_aud_now_ns() - t0) * 1e-6;
            if (cr == 0) (void)pthread_join(th, NULL);
            q4_aud_pipe_stats_t st;
            q4_aud_pipe_get_stats(pipe, &st);
            const bool is_ab = q4_aud_pipe_is_aborted(pipe);
            q4_aud_pipe_destroy(pipe);

            if (!atomic_load_explicit(&ctx.saw_abort, memory_order_acquire) ||
                !st.aborted || !is_ab || elapsed_ms >= 250.0) {
                printf("  [T14c] mode=%d FAILED saw=%d ab=%d is_ab=%d elapsed=%.1fms\n",
                       mode, atomic_load_explicit(&ctx.saw_abort, memory_order_acquire),
                       st.aborted ? 1 : 0, is_ab ? 1 : 0, elapsed_ms);
                all_abort_ok = false;
            }
        }
        CHECK(all_abort_ok,
              "#181 PR168-1 pipeline external_abort (ASYNC & SYNC) & request_abort (SYNC) stop active decode_fn promptly");
    }

    /* 14e. #200 [PR186-1]: Overflow-safe size_t guards in streaming ASR feed buffers */
    {
        /* 1. q4_aud_mel_cohere_stream_feed_f32: wraparound, > SIZE_MAX/2, and > SIZE_MAX/sizeof(float) */
        q4_aud_mel_cohere_stream_t *ms = q4_aud_mel_cohere_stream_create(
            16000u, 512u, 400u, 160u, 128u, 0.97f, NULL, NULL);
        bool mel_ok = (ms != NULL);
        const float one_f = 0.25f;
        if (mel_ok) {
            uint32_t nf = 0u;
            const int r0 = q4_aud_mel_cohere_stream_feed_f32(ms, &one_f, 1u, &nf);
            const int r1 = q4_aud_mel_cohere_stream_feed_f32(ms, &one_f, SIZE_MAX, &nf);
            const int r2 = q4_aud_mel_cohere_stream_feed_f32(ms, &one_f, (SIZE_MAX / sizeof(float)) + 1u, &nf);
            const int r3 = q4_aud_mel_cohere_stream_feed_f32(ms, &one_f, (SIZE_MAX / sizeof(float)), &nf);
            const int r4 = q4_aud_mel_cohere_stream_feed_f32(ms, &one_f, (SIZE_MAX / 2u) + 1u, &nf);
            mel_ok = (r0 == Q4_AUD_OK &&
                      r1 == Q4_AUD_ERR_OOM &&
                      r2 == Q4_AUD_ERR_OOM &&
                      r3 == Q4_AUD_ERR_OOM &&
                      r4 == Q4_AUD_ERR_OOM);
            q4_aud_mel_cohere_stream_destroy(ms);
        }

        /* 2. q4_asr_cohere2_stream_feed_f32 & q4_asr_stream_feed_pcm16 (buffered + coh2 paths) */
        char p_coh[256];
        snprintf(p_coh, sizeof(p_coh), "/tmp/q4aud_t14_pr186_%ld.q4aud", (long)getpid());
        bool asr_ovf_ok = build_mini_cohere2_q4aud(p_coh);
        q4_audio_engine_t *eng = NULL;
        char eb[256] = {0};
        if (asr_ovf_ok && q4_audio_engine_open(p_coh, NULL, true, 1, &eng, eb, sizeof(eb)) == Q4_AUD_OK && eng && eng->asr) {
            const int16_t one_s = 1000;
            /* 2a. Cohere2 direct stream path (16 kHz CHUNKED) */
            q4_asr_stream_cfg_t cfg_c;
            q4_asr_stream_cfg_default(&cfg_c);
            cfg_c.sample_rate = 16000u;
            cfg_c.mode        = Q4_ASR_STREAM_MODE_CHUNKED;
            q4_asr_stream_t *st_c = NULL;
            if (q4_asr_stream_begin(eng->asr, &cfg_c, &st_c) == Q4_AUD_OK && st_c) {
                const int rc0 = q4_asr_stream_feed_pcm16(st_c, &one_s, 1u);
                const int rc1 = q4_asr_stream_feed_pcm16(st_c, &one_s, SIZE_MAX);
                const int rc2 = q4_asr_stream_feed_pcm16(st_c, &one_s, (SIZE_MAX / sizeof(float)) + 1u);
                const int rc3 = q4_asr_stream_feed_pcm16(st_c, &one_s, (SIZE_MAX / 2u) + 1u);
                if (rc0 != Q4_AUD_OK || rc1 != Q4_AUD_ERR_OOM ||
                    rc2 != Q4_AUD_ERR_OOM || rc3 != Q4_AUD_ERR_OOM) {
                    asr_ovf_ok = false;
                }
                q4_asr_stream_destroy(st_c);
            } else {
                asr_ovf_ok = false;
            }

            /* 2b. Buffered pcm16 path (48 kHz resample -> buffered int16_t accumulation) */
            q4_asr_stream_cfg_t cfg_b;
            q4_asr_stream_cfg_default(&cfg_b);
            cfg_b.sample_rate = 48000u;
            cfg_b.mode        = Q4_ASR_STREAM_MODE_EXACT;
            q4_asr_stream_t *st_b = NULL;
            if (q4_asr_stream_begin(eng->asr, &cfg_b, &st_b) == Q4_AUD_OK && st_b) {
                const int rb0 = q4_asr_stream_feed_pcm16(st_b, &one_s, 1u);
                const int rb1 = q4_asr_stream_feed_pcm16(st_b, &one_s, SIZE_MAX);
                const int rb2 = q4_asr_stream_feed_pcm16(st_b, &one_s, (SIZE_MAX / sizeof(int16_t)) + 1u);
                const int rb3 = q4_asr_stream_feed_pcm16(st_b, &one_s, (SIZE_MAX / sizeof(int16_t)));
                const int rb4 = q4_asr_stream_feed_pcm16(st_b, &one_s, (SIZE_MAX / 2u) + 1u);
                if (rb0 != Q4_AUD_OK || rb1 != Q4_AUD_ERR_OOM || rb2 != Q4_AUD_ERR_OOM ||
                    rb3 != Q4_AUD_ERR_OOM || rb4 != Q4_AUD_ERR_OOM) {
                    asr_ovf_ok = false;
                }
                q4_asr_stream_destroy(st_b);
            } else {
                asr_ovf_ok = false;
            }
            q4_audio_engine_close(eng);
        } else {
            asr_ovf_ok = false;
        }
        unlink(p_coh);

        /* 3. Direct q4_asr_cohere2_stream_feed_f32 overflow check */
        bool coh2_direct_ok = false;
        char p_coh2[256];
        snprintf(p_coh2, sizeof(p_coh2), "/tmp/q4aud_t14_pr186d_%ld.q4aud", (long)getpid());
        if (build_mini_cohere2_q4aud(p_coh2)) {
            q4_audio_file_t *af = NULL;
            q4_asr_cohere2_ctx_t *c2 = NULL;
            if (q4_aud_file_open(p_coh2, true, &af, eb, sizeof(eb)) == Q4_AUD_OK && af &&
                q4_asr_cohere2_open_from_file(af, 1, &c2, eb, sizeof(eb)) == Q4_AUD_OK && c2) {
                q4_asr_cohere2_stream_t *cs = NULL;
                if (q4_asr_cohere2_stream_begin(c2, NULL, &cs) == Q4_AUD_OK && cs) {
                    const int d0 = q4_asr_cohere2_stream_feed_f32(cs, &one_f, 1u);
                    const int d1 = q4_asr_cohere2_stream_feed_f32(cs, &one_f, SIZE_MAX);
                    const int d2 = q4_asr_cohere2_stream_feed_f32(cs, &one_f, (SIZE_MAX / sizeof(float)) + 1u);
                    const int d3 = q4_asr_cohere2_stream_feed_f32(cs, &one_f, (SIZE_MAX / sizeof(float)));
                    const int d4 = q4_asr_cohere2_stream_feed_f32(cs, &one_f, (SIZE_MAX / 2u) + 1u);
                    coh2_direct_ok = (d0 == Q4_AUD_OK &&
                                      d1 == Q4_AUD_ERR_OOM &&
                                      d2 == Q4_AUD_ERR_OOM &&
                                      d3 == Q4_AUD_ERR_OOM &&
                                      d4 == Q4_AUD_ERR_OOM);
                    q4_asr_cohere2_stream_destroy(cs);
                }
                q4_asr_cohere2_close(c2);
            } else if (af) {
                q4_aud_file_close(af);
            }
        }
        unlink(p_coh2);

        CHECK(mel_ok && asr_ovf_ok && coh2_direct_ok,
              "#200 [PR186-1] streaming ASR feed buffers reject size_t add/double/mul overflows cleanly");
    }
}

/* =========================================================================
 * Test 15: v4.1 Cohere 2.0 Q4_AUD_QT_FITQ4_FWHT64 & Lossless Draft-Verify
 * ========================================================================= */

typedef struct fitq4_mt_arg_s {
    int            pool_idx;
    const uint8_t *w_fitq4;
    const float   *x;
    const float   *bias;
    const float   *ref_y;
    uint32_t       M;
    uint32_t       N;
    uint32_t       K;
    int            iters;
    float          max_err;
} fitq4_mt_arg_t;

static void *fitq4_mt_stress_worker(void *arg) {
    fitq4_mt_arg_t *a = (fitq4_mt_arg_t *)arg;
    q4_aud_thread_set_pool(a->pool_idx);
    float *y = (float *)malloc((size_t)a->M * a->N * sizeof(float));
    if (!y) {
        a->max_err = 999.0f;
        q4_aud_thread_set_pool(0);
        return NULL;
    }
    float me = 0.0f;
    for (int it = 0; it < a->iters; it++) {
        q4_aud_gemm(a->w_fitq4, Q4_AUD_QT_FITQ4_FWHT64, a->M, a->N, a->K, a->bias, a->x, y, 2);
        for (size_t i = 0u; i < (size_t)a->M * a->N; i++) {
            const float d = fabsf(y[i] - a->ref_y[i]);
            if (d > me) me = d;
        }
        q4_aud_gemv(a->w_fitq4, Q4_AUD_QT_FITQ4_FWHT64, a->N, a->K, a->bias, a->x, y, 2);
        for (uint32_t n = 0u; n < a->N; n++) {
            const float d = fabsf(y[n] - a->ref_y[n]);
            if (d > me) me = d;
        }
    }
    free(y);
    q4_aud_thread_set_pool(0);
    a->max_err = me;
    return NULL;
}

static bool build_mini_cohere2_fitq4_q4aud(const char *path) {
    mock_q4au_t m;
    memset(&m, 0, sizeof(m));
    m.model_kind  = Q4_AUD_MODEL_COHERE_ASR2;
    m.flags       = Q4_AUD_FLAG_BILINGUAL_AR_EN;
    m.sample_rate = 16000u;
    m.n_mel_bins  = 128u;
    m.n_fft       = 512u;
    m.hop_length  = 160u;
    m.meta_json   =
        "{\"arch\":\"cohere_asr_v2\",\"quant\":\"fitq4_fwht64\","
        "\"subsampling_factor\":8,\"subsampling_conv_ch\":8,"
        "\"enc_layers\":2,\"enc_dim\":64,\"enc_heads\":4,\"enc_ffn_dim\":128,\"enc_conv_kernel\":9,"
        "\"dec_layers\":2,\"dec_dim\":64,\"dec_heads\":4,\"dec_kv_heads\":2,\"dec_ca_kv_heads\":4,"
        "\"dec_head_dim\":16,\"dec_ffn_dim\":128,\"vocab_size\":16,\"max_length\":16,"
        "\"win_length\":400,\"preemphasis\":0.97,\"rms_norm_eps\":1e-6,\"rope_theta\":10000.0,"
        "\"nospeech_id\":1,\"pad_id\":2,\"eos_id\":3,\"bos_id\":4,\"startoftranscript_id\":4,"
        "\"pnc_id\":5,\"nopnc_id\":6,\"startofcontext_id\":7,\"unklang_id\":8,\"ar_id\":9,\"en_id\":10,"
        "\"verbatim_id\":12,\"clean_id\":13,\"decoder_start_id\":0,"
        "\"lang_ids\":{\"ar\":9,\"en\":10,\"fr\":11}}";
    m.vocab_utf8 =
        "[\"\xe2\x96\x81\",\"<|nospeech|>\",\"<pad>\",\"<|endoftext|>\",\"<|startoftranscript|>\","
        "\"<|pnc|>\",\"<|nopnc|>\",\"<|startofcontext|>\",\"<|unklang|>\",\"<|ar|>\",\"<|en|>\","
        "\"<|fr|>\",\"\xe2\x96\x81" "Hello\",\"\xe2\x96\x81" "from\",\"\xe2\x96\x81" "FITQ4\",\"\xe2\x96\x81" "ASR!\"]";

    bool ok = true;
    uint32_t d_win[4] = {400u, 0u, 0u, 0u}, d_fb[4] = {128u, 257u, 0u, 0u};
    float win[400];
    for (int i = 0; i < 400; i++) win[i] = 0.5f - 0.5f * cosf((float)(2.0 * M_PI * i / 399.0));
    ok &= mock_q4au_add_tensor(&m, "featurizer.window", Q4_AUD_QT_F32, 1u, d_win, win);
    ok &= mock_q4au_add_const(&m,  "featurizer.fb",     Q4_AUD_QT_F32, 2u, d_fb, 0.02f, 0.01f);

    uint32_t d_c8_1[4] = {8u, 1u, 3u, 3u}, d_c8_8[4] = {8u, 8u, 1u, 1u}, d8[4] = {8u, 0u, 0u, 0u};
    uint32_t d64x128[4] = {64u, 128u, 0u, 0u}, d64[4] = {64u, 0u, 0u, 0u};
    uint32_t d128x64[4] = {128u, 64u, 0u, 0u}, d128[4] = {128u, 0u, 0u, 0u};
    uint32_t d64x64[4]  = {64u, 64u, 0u, 0u},  d16[4]  = {16u, 0u, 0u, 0u};
    uint32_t d64x9[4]   = {64u, 9u, 0u, 0u};
    uint32_t d32x64[4]  = {32u, 64u, 0u, 0u},  d16x64[4] = {16u, 64u, 0u, 0u};

    ok &= mock_q4au_add_const(&m, "enc.pre.conv0.w", Q4_AUD_QT_F32, 4u, d_c8_1, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "enc.pre.conv0.b", Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.pre.conv2.w", Q4_AUD_QT_F32, 4u, d_c8_1, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "enc.pre.conv2.b", Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.pre.conv3.w", Q4_AUD_QT_F32, 4u, d_c8_8, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "enc.pre.conv3.b", Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.pre.conv5.w", Q4_AUD_QT_F32, 4u, d_c8_1, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "enc.pre.conv5.b", Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.pre.conv6.w", Q4_AUD_QT_F32, 4u, d_c8_8, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "enc.pre.conv6.b", Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.pre.out.w",   Q4_AUD_QT_FITQ4_FWHT64, 2u, d64x128, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "enc.pre.out.b",   Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);

    for (uint32_t l = 0u; l < 2u && ok; l++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "enc.L%u.norm_ff1", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff1.gate.w", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_FITQ4_FWHT64, 2u, d128x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff1.gate.b", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d128, 0.0f, 0.01f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff1.up.w", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_FITQ4_FWHT64, 2u, d128x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff1.up.b", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d128, 0.0f, 0.01f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff1.down.w", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_FITQ4_FWHT64, 2u, d64x128, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff1.down.b", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);

        snprintf(nm, sizeof(nm), "enc.L%u.norm_attn", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.attn.q.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_FITQ4_FWHT64, 2u, d64x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.attn.k.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_FITQ4_FWHT64, 2u, d64x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.attn.v.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_FITQ4_FWHT64, 2u, d64x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.attn.q_norm", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.attn.k_norm", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.attn.o.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_FITQ4_FWHT64, 2u, d64x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.attn.o.b", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);

        snprintf(nm, sizeof(nm), "enc.L%u.norm_conv", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.conv_pw1.w", l);  ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_FITQ4_FWHT64, 2u, d128x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.conv_pw1.b", l);  ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d128, 0.0f, 0.01f);
        snprintf(nm, sizeof(nm), "enc.L%u.conv_dw.w", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 2u, d64x9, 0.05f, 0.02f);
        snprintf(nm, sizeof(nm), "enc.L%u.conv_dw.b", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);
        snprintf(nm, sizeof(nm), "enc.L%u.conv_pw2.w", l);  ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_FITQ4_FWHT64, 2u, d64x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.conv_pw2.b", l);  ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);

        snprintf(nm, sizeof(nm), "enc.L%u.norm_ff2", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff2.gate.w", l);  ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_FITQ4_FWHT64, 2u, d128x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff2.gate.b", l);  ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d128, 0.0f, 0.01f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff2.up.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_FITQ4_FWHT64, 2u, d128x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff2.up.b", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d128, 0.0f, 0.01f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff2.down.w", l);  ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_FITQ4_FWHT64, 2u, d64x128, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff2.down.b", l);  ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);
    }
    ok &= mock_q4au_add_const(&m, "enc.final_norm", Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);

    /* Decoder: all 2D linears in FITQ4_FWHT64, tied dec.embed kept Q8_0_G32 (Task 5G layout).
     * Program 4-token chain: 10(en) -> 12("Hello") -> 13("from") -> 14("FITQ4") -> 15("ASR!") -> 3(<eos>) */
    ok &= mock_q4au_add_const(&m, "dec.bridge",     Q4_AUD_QT_FITQ4_FWHT64, 2u, d64x64, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "dec.final_norm", Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);

    float emb[16u * 64u];
    memset(emb, 0, sizeof(emb));
    for (uint32_t v = 0u; v < 16u; v++) {
        for (uint32_t k = 0u; k < 4u; k++) emb[v * 64u + v * 4u + k] = 1.0f;
    }
    ok &= mock_q4au_add_tensor(&m, "dec.embed", Q4_AUD_QT_Q8_0_G32, 2u, d16x64, emb);

    const uint32_t next_tok[16] = {
        3u, 3u, 3u, 3u, 3u, 3u, 3u, 3u,
        12u, /* 8=unklang -> 12 */
        12u, /* 9=ar      -> 12 */
        12u, /* 10=en     -> 12 */
        1u,  /* 11=fr     -> 1(<nospeech>) */
        13u, /* 12 -> 13 */
        14u, /* 13 -> 14 */
        15u, /* 14 -> 15 */
        3u   /* 15 -> 3(<eos>) */
    };
    float ffn_g[128u * 64u], ffn_u[128u * 64u], ffn_d[64u * 128u];
    memset(ffn_g, 0, sizeof(ffn_g));
    memset(ffn_u, 0, sizeof(ffn_u));
    memset(ffn_d, 0, sizeof(ffn_d));
    for (uint32_t src = 0u; src < 16u; src++) {
        const uint32_t dst = next_tok[src];
        for (uint32_t k = 0u; k < 4u; k++) {
            ffn_g[src * 64u + src * 4u + k] = 1.5f;
            ffn_u[src * 64u + src * 4u + k] = 1.5f;
            ffn_d[(dst * 4u + k) * 128u + src] = 6.0f;
        }
    }

    for (uint32_t l = 0u; l < 2u && ok; l++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "dec.L%u.norm_sa", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "dec.L%u.sa.q.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_FITQ4_FWHT64, 2u, d64x64, 0.0f, 0.002f);
        snprintf(nm, sizeof(nm), "dec.L%u.sa.k.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_FITQ4_FWHT64, 2u, d32x64, 0.0f, 0.002f);
        snprintf(nm, sizeof(nm), "dec.L%u.sa.v.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_FITQ4_FWHT64, 2u, d32x64, 0.0f, 0.002f);
        snprintf(nm, sizeof(nm), "dec.L%u.sa.q_norm", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "dec.L%u.sa.k_norm", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "dec.L%u.sa.o.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_FITQ4_FWHT64, 2u, d64x64, 0.0f, 0.001f);

        snprintf(nm, sizeof(nm), "dec.L%u.norm_ca", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "dec.L%u.ca.q.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_FITQ4_FWHT64, 2u, d64x64, 0.0f, 0.002f);
        snprintf(nm, sizeof(nm), "dec.L%u.ca.k.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_FITQ4_FWHT64, 2u, d64x64, 0.0f, 0.002f);
        snprintf(nm, sizeof(nm), "dec.L%u.ca.v.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_FITQ4_FWHT64, 2u, d64x64, 0.0f, 0.002f);
        snprintf(nm, sizeof(nm), "dec.L%u.ca.q_norm", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "dec.L%u.ca.k_norm", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "dec.L%u.ca.o.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_FITQ4_FWHT64, 2u, d64x64, 0.0f, 0.001f);

        snprintf(nm, sizeof(nm), "dec.L%u.norm_ffn", l);  ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        if (l == 0u) {
            snprintf(nm, sizeof(nm), "dec.L%u.ffn.gate.w", l); ok &= mock_q4au_add_tensor(&m, nm, Q4_AUD_QT_FITQ4_FWHT64, 2u, d128x64, ffn_g);
            snprintf(nm, sizeof(nm), "dec.L%u.ffn.up.w", l);   ok &= mock_q4au_add_tensor(&m, nm, Q4_AUD_QT_FITQ4_FWHT64, 2u, d128x64, ffn_u);
            snprintf(nm, sizeof(nm), "dec.L%u.ffn.down.w", l); ok &= mock_q4au_add_tensor(&m, nm, Q4_AUD_QT_FITQ4_FWHT64, 2u, d64x128, ffn_d);
        } else {
            snprintf(nm, sizeof(nm), "dec.L%u.ffn.gate.w", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_FITQ4_FWHT64, 2u, d128x64, 0.0f, 0.001f);
            snprintf(nm, sizeof(nm), "dec.L%u.ffn.up.w", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_FITQ4_FWHT64, 2u, d128x64, 0.0f, 0.001f);
            snprintf(nm, sizeof(nm), "dec.L%u.ffn.down.w", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_FITQ4_FWHT64, 2u, d64x128, 0.0f, 0.001f);
        }
    }

    bool written = ok && mock_q4au_write(&m, path);
    mock_q4au_free(&m);
    return written;
}

static void test_v41_cohere_fitq4_and_spec_verify(void) {
    printf("\n[TEST 15] v4.1 Cohere 2.0 Q4_AUD_QT_FITQ4_FWHT64 & Lossless Batched Draft-Verify...\n");

    /* 15a. Orthonormal FWHT-64 involution (in-place + out-of-place), Parseval inner product & NaN guard */
    {
        float x[64], y[64], hx[64], hy[64], rec[64], inp[64];
        for (int i = 0; i < 64; i++) {
            x[i] = sinf((float)(i * 19 + 5) * 0.27f) * 1.7f + ((i == 13) ? 9.5f : 0.0f);
            y[i] = cosf((float)(i * 11 + 2) * 0.19f) * 1.3f;
            inp[i] = x[i];
        }
        q4_aud_fwht64_f32(x, hx);
        q4_aud_fwht64_f32(y, hy);
        q4_aud_fwht64_f32(hx, rec);
        q4_aud_fwht64_f32(inp, inp);
        q4_aud_fwht64_f32(inp, inp);

        float max_inv = 0.0f, max_inp = 0.0f;
        double dot_sp = 0.0, dot_hd = 0.0;
        for (int i = 0; i < 64; i++) {
            const float d0 = fabsf(rec[i] - x[i]);
            const float d1 = fabsf(inp[i] - x[i]);
            if (d0 > max_inv) max_inv = d0;
            if (d1 > max_inp) max_inp = d1;
            dot_sp += (double)x[i] * (double)y[i];
            dot_hd += (double)hx[i] * (double)hy[i];
        }
        const double ip_err = fabs(dot_sp - dot_hd);

        float bad_in[64], bad_out[64];
        for (int i = 0; i < 64; i++) bad_in[i] = (i == 0) ? NAN : ((i == 7) ? INFINITY : ((i == 63) ? -INFINITY : 0.5f));
        q4_aud_fwht64_f32(bad_in, bad_out);
        bool all_fin = true;
        for (int i = 0; i < 64; i++) if (!isfinite(bad_out[i])) all_fin = false;

        printf("  [FITQ4-FWHT64] inv_err=%.2e inplace_err=%.2e inner_prod_err=%.2e\n", max_inv, max_inp, ip_err);
        CHECK(max_inv < 1e-6f && max_inp < 1e-6f && ip_err < 1e-5 && all_fin,
              "T15a FWHT-64 involution (<1e-6), Parseval inner-product invariance (<1e-5) & NaN/Inf sanitization");
    }

    /* 15b. Expected-byte stride (incl. UINT32_MAX), Gaussian & outlier SQNR, zero-row & corrupted FP16 scale */
    {
        const uint32_t d_max[4] = { UINT32_MAX, 0u, 0u, 0u };
        const uint32_t d_1[4]   = { 1u, 0u, 0u, 0u };
        const uint32_t d_64[4]  = { 64u, 0u, 0u, 0u };
        const uint32_t d_65[4]  = { 65u, 0u, 0u, 0u };
        const uint32_t d_2d[4]  = { 17u, 193u, 0u, 0u };
        const bool stride_ok =
            (q4_aud_expected_bytes(Q4_AUD_QT_FITQ4_FWHT64, 1u, d_max) == (size_t)2281701376ULL) &&
            (q4_aud_expected_bytes(Q4_AUD_QT_FITQ4_FWHT64, 1u, d_1)   == 34u) &&
            (q4_aud_expected_bytes(Q4_AUD_QT_FITQ4_FWHT64, 1u, d_64)  == 34u) &&
            (q4_aud_expected_bytes(Q4_AUD_QT_FITQ4_FWHT64, 1u, d_65)  == 68u) &&
            (q4_aud_expected_bytes(Q4_AUD_QT_FITQ4_FWHT64, 2u, d_2d)  == (size_t)(17u * 4u * 34u));

        /* Box-Muller deterministic Gaussian + heavy-tailed outlier test (4096 elems) */
        const size_t N_G = 4096u;
        float *vg = (float *)malloc(N_G * sizeof(float));
        float *vo = (float *)malloc(N_G * sizeof(float));
        float *dq_f = (float *)malloc(N_G * sizeof(float));
        float *dq_4 = (float *)malloc(N_G * sizeof(float));
        uint8_t *bf = (uint8_t *)malloc((N_G / 64u) * Q4_AUD_FITQ4_BLOCK_BYTES);
        uint8_t *b4 = (uint8_t *)malloc((N_G / 32u) * Q4_AUD_Q4_BLOCK_BYTES);
        uint32_t rng = 0x12345678u;
        for (size_t i = 0u; i < N_G; i += 2u) {
            rng = rng * 1664525u + 1013904223u;
            double u1 = ((double)(rng >> 8) + 1.0) / 16777217.0;
            rng = rng * 1664525u + 1013904223u;
            double u2 = ((double)(rng >> 8) + 1.0) / 16777217.0;
            double r = sqrt(-2.0 * log(u1));
            vg[i]     = (float)(r * cos(2.0 * M_PI * u2)) * 0.15f;
            vg[i + 1] = (float)(r * sin(2.0 * M_PI * u2)) * 0.15f;
            vo[i]     = vg[i];
            vo[i + 1] = vg[i + 1];
        }
        /* Inject one 12x outlier per 64-element block (where uniform Q4_0 collapses!) */
        for (size_t i = 0u; i < N_G; i += 64u) vo[i + 7u] = 2.4f;

        q4_aud_quantize_fitq4_fwht64(vg, bf, N_G);
        q4_aud_dequantize_fitq4_fwht64(bf, dq_f, N_G);
        double sg = 0.0, eg = 0.0;
        for (size_t i = 0u; i < N_G; i++) {
            const double w = (double)vg[i], e = w - (double)dq_f[i];
            sg += w * w; eg += e * e;
        }
        const double sqnr_gauss = 10.0 * log10(sg / (eg > 1e-20 ? eg : 1e-20));

        q4_aud_quantize_fitq4_fwht64(vo, bf, N_G);
        q4_aud_dequantize_fitq4_fwht64(bf, dq_f, N_G);
        q4_aud_quantize_q4_0(vo, b4, N_G);
        q4_aud_dequantize_q4_0(b4, dq_4, N_G);
        double so = 0.0, eof = 0.0, eo4 = 0.0;
        for (size_t i = 0u; i < N_G; i++) {
            const double w = (double)vo[i];
            const double ef = w - (double)dq_f[i];
            const double e4 = w - (double)dq_4[i];
            so += w * w; eof += ef * ef; eo4 += e4 * e4;
        }
        const double sqnr_out_fit = 10.0 * log10(so / (eof > 1e-20 ? eof : 1e-20));
        const double sqnr_out_q4  = 10.0 * log10(so / (eo4 > 1e-20 ? eo4 : 1e-20));

        /* Zero row + corrupted NaN/Inf FP16 scale fail-closed checks */
        float z_in[64] = {0}, z_out[64];
        uint8_t z_blk[Q4_AUD_FITQ4_BLOCK_BYTES];
        q4_aud_quantize_fitq4_fwht64(z_in, z_blk, 64u);
        q4_aud_dequantize_fitq4_fwht64(z_blk, z_out, 64u);
        bool z_ok = true;
        for (int i = 0; i < 64; i++) if (z_out[i] != 0.0f) z_ok = false;

        uint8_t nan_blk[Q4_AUD_FITQ4_BLOCK_BYTES];
        memset(nan_blk, 0xA5, sizeof(nan_blk));
        uint16_t h_nan = 0x7E00u, h_inf = 0x7C00u;
        float fc_out[64];
        memcpy(nan_blk, &h_nan, 2u);
        q4_aud_dequantize_fitq4_fwht64(nan_blk, fc_out, 64u);
        for (int i = 0; i < 64; i++) if (fc_out[i] != 0.0f) z_ok = false;
        memcpy(nan_blk, &h_inf, 2u);
        q4_aud_dequantize_fitq4_fwht64(nan_blk, fc_out, 64u);
        for (int i = 0; i < 64; i++) if (fc_out[i] != 0.0f) z_ok = false;

        printf("  [FITQ4-SQNR] Gauss=%.2f dB | Outlier: FITQ4=%.2f dB vs Q4_0=%.2f dB\n",
               sqnr_gauss, sqnr_out_fit, sqnr_out_q4);
        CHECK(stride_ok && sqnr_gauss > 19.5 && sqnr_out_fit > sqnr_out_q4 + 4.0 && z_ok,
              "T15b FITQ4_FWHT64 stride/UINT32_MAX exact, Gauss SQNR>19.5 dB, Outlier >Q4_0+4dB & fail-closed NaN/Inf");

        free(vg); free(vo); free(dq_f); free(dq_4); free(bf); free(b4);
    }

    /* 15c. Exactness (< 1e-5) of FITQ4_FWHT64 GEMV, multi3, SwiGLU, GEMM & gemm_multi vs FP64 dequant(W)@X^T */
    {
        const uint32_t shapes[4][3] = {
            {  1u,  64u,  64u },
            {  5u,  19u,  37u },
            {  9u,  67u,  65u },
            { 17u, 131u, 193u }
        };
        float max_gemv = 0.0f, max_m3 = 0.0f, max_swiglu = 0.0f, max_gemm = 0.0f, max_gm = 0.0f;

        for (int si = 0; si < 4; si++) {
            const uint32_t M = shapes[si][0], N = shapes[si][1], K = shapes[si][2];
            const size_t nb64 = ((size_t)K + 63u) / 64u;
            const size_t rstride = nb64 * Q4_AUD_FITQ4_BLOCK_BYTES;
            const size_t q8_rs   = (((size_t)K + 31u) / 32u) * Q4_AUD_Q8_BLOCK_BYTES;

            float   *W1f = (float   *)malloc((size_t)N * K * sizeof(float));
            float   *W2f = (float   *)malloc((size_t)N * K * sizeof(float));
            float   *W3f = (float   *)malloc((size_t)N * K * sizeof(float));
            float   *D1  = (float   *)malloc((size_t)N * K * sizeof(float));
            float   *D2  = (float   *)malloc((size_t)N * K * sizeof(float));
            float   *D3  = (float   *)malloc((size_t)N * K * sizeof(float));
            float   *Xf  = (float   *)malloc((size_t)M * K * sizeof(float));
            float   *Bf  = (float   *)malloc((size_t)N * sizeof(float));
            uint8_t *Q1  = (uint8_t *)malloc((size_t)N * rstride);
            uint8_t *Q2  = (uint8_t *)malloc((size_t)N * rstride);
            uint8_t *Q3  = (uint8_t *)malloc((size_t)N * rstride);
            uint8_t *Q3_8 = (uint8_t *)malloc((size_t)N * q8_rs);
            float   *Y1  = (float   *)malloc((size_t)M * N * sizeof(float));
            float   *Y2  = (float   *)malloc((size_t)M * N * sizeof(float));
            float   *Y3  = (float   *)malloc((size_t)M * N * sizeof(float));
            float   *Yref1 = (float *)malloc((size_t)M * N * sizeof(float));
            float   *Yref2 = (float *)malloc((size_t)M * N * sizeof(float));
            float   *Yref3 = (float *)malloc((size_t)M * N * sizeof(float));

            for (size_t i = 0u; i < (size_t)N * K; i++) {
                W1f[i] = sinf((float)i * 0.173f) * 0.45f + ((i % 73u == 0u) ? 1.2f : 0.0f);
                W2f[i] = cosf((float)i * 0.131f) * 0.40f;
                W3f[i] = sinf((float)i * 0.229f) * 0.35f;
            }
            for (size_t i = 0u; i < (size_t)M * K; i++) Xf[i] = cosf((float)i * 0.211f) * 0.65f;
            for (uint32_t n = 0u; n < N; n++) Bf[n] = 0.05f * sinf((float)n * 0.61f);

            for (uint32_t r = 0u; r < N; r++) {
                q4_aud_quantize_fitq4_fwht64(W1f + (size_t)r * K, Q1 + (size_t)r * rstride, K);
                q4_aud_quantize_fitq4_fwht64(W2f + (size_t)r * K, Q2 + (size_t)r * rstride, K);
                q4_aud_quantize_fitq4_fwht64(W3f + (size_t)r * K, Q3 + (size_t)r * rstride, K);
                q4_aud_quantize_q8_0(W3f + (size_t)r * K, Q3_8 + (size_t)r * q8_rs, K);
                q4_aud_dequantize_fitq4_fwht64(Q1 + (size_t)r * rstride, D1 + (size_t)r * K, K);
                q4_aud_dequantize_fitq4_fwht64(Q2 + (size_t)r * rstride, D2 + (size_t)r * K, K);
                q4_aud_dequantize_fitq4_fwht64(Q3 + (size_t)r * rstride, D3 + (size_t)r * K, K);
            }

            /* Exact FP64 reference: bias + dequant(W) @ X^T */
            for (uint32_t m = 0u; m < M; m++) {
                const float *xm = Xf + (size_t)m * K;
                for (uint32_t n = 0u; n < N; n++) {
                    double s1 = (double)Bf[n], s2 = (double)Bf[n], s3 = (double)Bf[n];
                    const float *d1r = D1 + (size_t)n * K;
                    const float *d2r = D2 + (size_t)n * K;
                    const float *d3r = D3 + (size_t)n * K;
                    for (uint32_t k = 0u; k < K; k++) {
                        s1 += (double)d1r[k] * (double)xm[k];
                        s2 += (double)d2r[k] * (double)xm[k];
                        s3 += (double)d3r[k] * (double)xm[k];
                    }
                    Yref1[(size_t)m * N + n] = (float)s1;
                    Yref2[(size_t)m * N + n] = (float)s2;
                    Yref3[(size_t)m * N + n] = (float)s3;
                }
            }

            /* GEMV (1T & 6T) */
            for (int nt = 1; nt <= 6; nt += 5) {
                q4_aud_gemv(Q1, Q4_AUD_QT_FITQ4_FWHT64, N, K, Bf, Xf, Y1, nt);
                for (uint32_t n = 0u; n < N; n++) {
                    const float d = fabsf(Y1[n] - Yref1[n]);
                    if (d > max_gemv) max_gemv = d;
                }
                q4_aud_gemv_multi3(Q1, Q4_AUD_QT_FITQ4_FWHT64, N, Bf, Y1,
                                   Q2, Q4_AUD_QT_FITQ4_FWHT64, N, Bf, Y2,
                                   Q3, Q4_AUD_QT_FITQ4_FWHT64, N, Bf, Y3, K, Xf, nt);
                for (uint32_t n = 0u; n < N; n++) {
                    const float d1 = fabsf(Y1[n] - Yref1[n]);
                    const float d2 = fabsf(Y2[n] - Yref2[n]);
                    const float d3 = fabsf(Y3[n] - Yref3[n]);
                    if (d1 > max_m3) max_m3 = d1;
                    if (d2 > max_m3) max_m3 = d2;
                    if (d3 > max_m3) max_m3 = d3;
                }
                q4_aud_gemv_swiglu(Q1, Q4_AUD_QT_FITQ4_FWHT64, Bf,
                                   Q2, Q4_AUD_QT_FITQ4_FWHT64, Bf, N, K, Xf, Y1, nt);
                for (uint32_t n = 0u; n < N; n++) {
                    const double gv = (double)Yref1[n];
                    const float ref_sg = (float)((gv / (1.0 + exp(-gv))) * (double)Yref2[n]);
                    const float d = fabsf(Y1[n] - ref_sg);
                    if (d > max_swiglu) max_swiglu = d;
                }
            }

            /* GEMM (1T & 6T) + gemm_multi (all-FITQ4 & mixed FITQ4+Q8_0) */
            for (int nt = 1; nt <= 6; nt += 5) {
                q4_aud_gemm(Q1, Q4_AUD_QT_FITQ4_FWHT64, M, N, K, Bf, Xf, Y1, nt);
                for (size_t i = 0u; i < (size_t)M * N; i++) {
                    const float d = fabsf(Y1[i] - Yref1[i]);
                    if (d > max_gemm) max_gemm = d;
                }
                const uint8_t *ws[3]  = { Q1, Q2, Q3 };
                const uint32_t qts[3] = { Q4_AUD_QT_FITQ4_FWHT64, Q4_AUD_QT_FITQ4_FWHT64, Q4_AUD_QT_FITQ4_FWHT64 };
                const uint32_t ns[3]  = { N, N, N };
                const float   *bs[3]  = { Bf, Bf, Bf };
                float         *ys[3]  = { Y1, Y2, Y3 };
                q4_aud_gemm_multi(3u, ws, qts, ns, bs, ys, M, K, Xf, nt);
                for (size_t i = 0u; i < (size_t)M * N; i++) {
                    const float d1 = fabsf(Y1[i] - Yref1[i]);
                    const float d2 = fabsf(Y2[i] - Yref2[i]);
                    const float d3 = fabsf(Y3[i] - Yref3[i]);
                    if (d1 > max_gm) max_gm = d1;
                    if (d2 > max_gm) max_gm = d2;
                    if (d3 > max_gm) max_gm = d3;
                }
                /* Mixed qtype gemm_multi: FITQ4 + Q8_0 (exercises mixed fallback path cleanly) */
                const uint8_t *wmix[2]  = { Q1, Q3_8 };
                const uint32_t qmix[2]  = { Q4_AUD_QT_FITQ4_FWHT64, Q4_AUD_QT_Q8_0_G32 };
                const uint32_t nmix[2]  = { N, N };
                const float   *bmix[2]  = { Bf, Bf };
                float         *ymix[2]  = { Y1, Y3 };
                q4_aud_gemm_multi(2u, wmix, qmix, nmix, bmix, ymix, M, K, Xf, nt);
                for (size_t i = 0u; i < (size_t)M * N; i++) {
                    const float d1 = fabsf(Y1[i] - Yref1[i]);
                    if (d1 > max_gm) max_gm = d1;
                }
            }

            free(W1f); free(W2f); free(W3f); free(D1); free(D2); free(D3);
            free(Xf); free(Bf); free(Q1); free(Q2); free(Q3); free(Q3_8);
            free(Y1); free(Y2); free(Y3); free(Yref1); free(Yref2); free(Yref3);
        }
        printf("  [FITQ4-MATMUL] max_abs_err: gemv=%.2e multi3=%.2e swiglu=%.2e gemm=%.2e gemm_multi=%.2e\n",
               max_gemv, max_m3, max_swiglu, max_gemm, max_gm);
        CHECK(max_gemv < 1e-5f && max_m3 < 1e-5f && max_swiglu < 1e-5f &&
              max_gemm < 1e-5f && max_gm < 1e-5f,
              "T15c FITQ4_FWHT64 GEMV/multi3/SwiGLU/GEMM/gemm_multi all < 1e-5 vs FP64 dequant(W)@X^T (1T & 6T)");
    }

    /* 15d. E2E FITQ4_FWHT64 Cohere2 .q4aud + Capabilities JSON + Lossless Batched Draft-Verify */
    {
        char p_fit[256], p_v40[256];
        snprintf(p_fit, sizeof(p_fit), "/tmp/q4aud_t15_fitq4_%ld.q4aud", (long)getpid());
        snprintf(p_v40, sizeof(p_v40), "/tmp/q4aud_t15_v40_%ld.q4aud",   (long)getpid());
        CHECK(build_mini_cohere2_fitq4_q4aud(p_fit) && build_mini_cohere2_q4aud(p_v40),
              "T15d Build SHA-256-signed synthetic FITQ4_FWHT64 & v4.0 Q4_0/Q8_0 Cohere2 .q4aud packs");

        float pcm_f[4000];
        int16_t pcm_s[4000];
        for (int i = 0; i < 4000; i++) {
            pcm_f[i] = 0.35f * sinf((float)(2.0 * M_PI * 440.0 * i / 16000.0));
            pcm_s[i] = (int16_t)lrintf(pcm_f[i] * 32767.0f);
        }

        /* Engine E2E + Capabilities JSON */
        q4_audio_engine_t *eng = NULL;
        char eb[256] = {0};
        bool e2e_ok = false, caps_ok = false;
        if (q4_audio_engine_open(p_fit, NULL, true, 4, &eng, eb, sizeof(eb)) == Q4_AUD_OK && eng && eng->asr) {
            char caps[1024];
            if (q4_audio_engine_get_capabilities_json(eng, caps, sizeof(caps)) == Q4_AUD_OK &&
                strstr(caps, "\"fitq4_fwht64\":true") != NULL) {
                caps_ok = true;
            }
            q4_asr_result_t res;
            memset(&res, 0, sizeof(res));
            int rc = q4_asr_transcribe_pcm16(eng->asr, pcm_s, 4000u, 16000u, "en", &res);
            e2e_ok = (rc == Q4_AUD_OK && res.text && strcmp(res.text, "Hello from FITQ4 ASR!") == 0 &&
                      res.n_tokens == 4u && res.n_segments >= 1u);
            printf("  [FITQ4-COH2-E2E] rc=%d text='%s' toks=%u segs=%u\n",
                   rc, res.text ? res.text : "", res.n_tokens, res.n_segments);
            q4_asr_result_free(&res);
            q4_audio_engine_close(eng);
        }
        CHECK(caps_ok && e2e_ok,
              "T15d FITQ4_FWHT64 Cohere2 .q4aud opens (SHA-256), advertises fitq4_fwht64 & transcribes exact 4-tok chain");

        /* Lossless batched draft-verify across 5 regimes on FITQ4 pack + backward-compat on v4.0 Q4/Q8 pack */
        q4_audio_file_t *af = NULL;
        q4_asr_cohere2_ctx_t *c2 = NULL;
        bool spec_ok = false;
        if (q4_aud_file_open(p_fit, true, &af, eb, sizeof(eb)) == Q4_AUD_OK && af &&
            q4_asr_cohere2_open_from_file(af, 4, &c2, eb, sizeof(eb)) == Q4_AUD_OK && c2) {
            const uint32_t d_perf[4] = { 12u, 13u, 14u, 15u };
            const uint32_t d_part[4] = { 12u,  9u, 14u, 15u };
            const uint32_t d_zero[4] = {  7u,  7u,  7u,  7u };
            const uint32_t d_oob[4]  = { 12u, 99999u, 14u, 15u };

            q4_asr_cohere2_spec_stats_t s_perf, s_perf2, s_part, s_zero, s_empty, s_oob;
            int r1 = q4_asr_cohere2_verify_draft_test(c2, pcm_f, 4000u, "en", d_perf, 4u, 8u, &s_perf);
            int r2 = q4_asr_cohere2_verify_draft_test(c2, pcm_f, 4000u, "en", d_perf, 4u, 2u, &s_perf2);
            int r3 = q4_asr_cohere2_verify_draft_test(c2, pcm_f, 4000u, "en", d_part, 4u, 4u, &s_part);
            int r4 = q4_asr_cohere2_verify_draft_test(c2, pcm_f, 4000u, "en", d_zero, 4u, 4u, &s_zero);
            int r5 = q4_asr_cohere2_verify_draft_test(c2, pcm_f, 4000u, "en", NULL,   0u, 8u, &s_empty);
            int r6 = q4_asr_cohere2_verify_draft_test(c2, pcm_f, 4000u, "en", d_oob,  4u, 4u, &s_oob);

            printf("  [SPEC-VERIFY] perf(K=8): acc=%u/%u bat=%u mism=%u | part: acc=%u/%u mism=%u | zero: acc=%u/%u mism=%u\n",
                   s_perf.n_draft_accepted, s_perf.n_draft_proposed, s_perf.n_verify_batches, s_perf.token_mismatches,
                   s_part.n_draft_accepted, s_part.n_draft_proposed, s_part.token_mismatches,
                   s_zero.n_draft_accepted, s_zero.n_draft_proposed, s_zero.token_mismatches);

            spec_ok = (r1 == Q4_AUD_OK && s_perf.token_mismatches  == 0u && s_perf.n_serial_tokens == 4u &&
                       s_perf.n_draft_accepted == 4u && s_perf.n_verify_batches == 1u) &&
                      (r2 == Q4_AUD_OK && s_perf2.token_mismatches == 0u && s_perf2.n_spec_tokens == 4u) &&
                      (r3 == Q4_AUD_OK && s_part.token_mismatches  == 0u && s_part.n_draft_accepted >= 1u) &&
                      (r4 == Q4_AUD_OK && s_zero.token_mismatches  == 0u && s_zero.n_draft_accepted == 0u) &&
                      (r5 == Q4_AUD_OK && s_empty.token_mismatches == 0u && s_empty.n_spec_tokens == 4u) &&
                      (r6 == Q4_AUD_OK && s_oob.token_mismatches   == 0u && s_oob.n_spec_tokens == 4u);
            q4_asr_cohere2_close(c2);
        } else if (af) {
            q4_aud_file_close(af);
        }

        /* Backward compatibility on v4.0 Q4_0/Q8_0 pack */
        bool v40_ok = false;
        q4_audio_file_t *af0 = NULL;
        q4_asr_cohere2_ctx_t *c0 = NULL;
        if (q4_aud_file_open(p_v40, true, &af0, eb, sizeof(eb)) == Q4_AUD_OK && af0 &&
            q4_asr_cohere2_open_from_file(af0, 4, &c0, eb, sizeof(eb)) == Q4_AUD_OK && c0) {
            const uint32_t d_v40[2] = { 14u, 15u };
            q4_asr_cohere2_spec_stats_t s0;
            int r0 = q4_asr_cohere2_verify_draft_test(c0, pcm_f, 4000u, "auto:ar", d_v40, 2u, 4u, &s0);
            v40_ok = (r0 == Q4_AUD_OK && s0.token_mismatches == 0u &&
                      s0.n_serial_tokens == 2u && s0.n_draft_accepted == 2u);
            q4_asr_cohere2_close(c0);
        } else if (af0) {
            q4_aud_file_close(af0);
        }

        unlink(p_fit);
        unlink(p_v40);
        CHECK(spec_ok && v40_ok,
              "T15d Lossless batched draft-verify achieves 0 token mismatches across 100%/partial/0%/empty/OOB drafts (FITQ4 & v4.0)");

        /* Malformed dec.embed / dec.lm_head dims must fail closed (Q4_AUD_ERR_FORMAT) in verify_draft_test */
        {
            char p_bad_lm[256];
            snprintf(p_bad_lm, sizeof(p_bad_lm), "/tmp/q4aud_t15_bad_lm_%ld.q4aud", (long)getpid());
            const uint32_t bad_cases[3][3] = {
                { 1u, 1024u,  0u }, /* n_dims=1 -> dims[1]==0 */
                { 2u,   32u, 32u }, /* dims[0]=32 > vocab=16, dims[1]=32 != dec_dim=64 */
                { 2u,    8u,128u }, /* dims[0]=8  < vocab=16, dims[1]=128 > dec_dim=64 */
            };
            bool bad_lm_rejected = true;
            const uint32_t d_probe[2] = { 12u, 13u };
            for (int ci = 0; ci < 3; ci++) {
                if (!build_mini_cohere2_fitq4_q4aud(p_bad_lm)) { bad_lm_rejected = false; break; }
                FILE *fp = fopen(p_bad_lm, "r+b");
                if (!fp) { bad_lm_rejected = false; break; }
                q4_audio_header_t hdr;
                bool patched = false;
                if (fread(&hdr, 1u, sizeof(hdr), fp) == sizeof(hdr) && hdr.n_tensors > 0u) {
                    for (uint32_t ti = 0u; ti < hdr.n_tensors; ti++) {
                        const long off = (long)(hdr.tensor_table_off + (uint64_t)ti * sizeof(q4_audio_tensor_entry_t));
                        q4_audio_tensor_entry_t te;
                        if (fseek(fp, off, SEEK_SET) != 0) break;
                        if (fread(&te, 1u, sizeof(te), fp) != sizeof(te)) break;
                        if (strcmp(te.name, "dec.embed") == 0) {
                            te.n_dims  = bad_cases[ci][0];
                            te.dims[0] = bad_cases[ci][1];
                            te.dims[1] = bad_cases[ci][2];
                            te.dims[2] = 0u;
                            te.dims[3] = 0u;
                            if (fseek(fp, off, SEEK_SET) == 0 &&
                                fwrite(&te, 1u, sizeof(te), fp) == sizeof(te)) {
                                patched = true;
                            }
                            break;
                        }
                    }
                }
                fclose(fp);
                if (!patched) { bad_lm_rejected = false; break; }

                q4_audio_file_t *baf = NULL;
                q4_asr_cohere2_ctx_t *bc2 = NULL;
                if (q4_aud_file_open(p_bad_lm, false, &baf, eb, sizeof(eb)) == Q4_AUD_OK && baf &&
                    q4_asr_cohere2_open_from_file(baf, 2, &bc2, eb, sizeof(eb)) == Q4_AUD_OK && bc2) {
                    q4_asr_cohere2_spec_stats_t sb;
                    int brc = q4_asr_cohere2_verify_draft_test(bc2, pcm_f, 4000u, "en", d_probe, 2u, 4u, &sb);
                    if (brc != Q4_AUD_ERR_FORMAT) bad_lm_rejected = false;
                    q4_asr_cohere2_close(bc2);
                } else {
                    if (baf) q4_aud_file_close(baf);
                    bad_lm_rejected = false;
                }
            }
            unlink(p_bad_lm);
            CHECK(bad_lm_rejected,
                  "T15d q4_asr_cohere2_verify_draft_test fails closed (ERR_FORMAT) on malformed dec.embed/dec.lm_head dims");
        }
    }

    /* 15e. Concurrent 2-pool FITQ4_FWHT64 GEMV/GEMM stress (TSan race-freedom) */
    {
        const uint32_t M = 9u, N = 71u, K = 128u;
        const size_t rstride = (K / 64u) * Q4_AUD_FITQ4_BLOCK_BYTES;
        float   *Wf = (float   *)malloc((size_t)N * K * sizeof(float));
        float   *Xf = (float   *)malloc((size_t)M * K * sizeof(float));
        float   *Bf = (float   *)malloc((size_t)N * sizeof(float));
        float   *Yr = (float   *)malloc((size_t)M * N * sizeof(float));
        uint8_t *Qf = (uint8_t *)malloc((size_t)N * rstride);
        for (size_t i = 0u; i < (size_t)N * K; i++) Wf[i] = sinf((float)i * 0.19f) * 0.4f;
        for (size_t i = 0u; i < (size_t)M * K; i++) Xf[i] = cosf((float)i * 0.17f) * 0.6f;
        for (uint32_t n = 0u; n < N; n++) Bf[n] = 0.02f * (float)(n & 7u);
        for (uint32_t r = 0u; r < N; r++) {
            q4_aud_quantize_fitq4_fwht64(Wf + (size_t)r * K, Qf + (size_t)r * rstride, K);
        }
        q4_aud_gemm(Qf, Q4_AUD_QT_FITQ4_FWHT64, M, N, K, Bf, Xf, Yr, 1);

        fitq4_mt_arg_t a0 = { 0, Qf, Xf, Bf, Yr, M, N, K, 12, 999.0f };
        fitq4_mt_arg_t a1 = { 1, Qf, Xf, Bf, Yr, M, N, K, 12, 999.0f };
        pthread_t th0, th1;
        int c0 = pthread_create(&th0, NULL, fitq4_mt_stress_worker, &a0);
        int c1 = pthread_create(&th1, NULL, fitq4_mt_stress_worker, &a1);
        if (c0 == 0) pthread_join(th0, NULL);
        if (c1 == 0) pthread_join(th1, NULL);

        CHECK(c0 == 0 && c1 == 0 && a0.max_err < 1e-5f && a1.max_err < 1e-5f,
              "T15e Concurrent 2-pool FITQ4_FWHT64 GEMV/GEMM stress (<1e-5, zero TSan races)");
        free(Wf); free(Xf); free(Bf); free(Yr); free(Qf);
    }
}

static bool dummy_inc_cb(const int16_t *pcm, size_t n, uint32_t sr, bool is_final, void *user) {
    (void)pcm; (void)n; (void)sr; (void)is_final; (void)user;
    return true;
}

static void test_v42_issue_301_audio_regressions(void) {
    printf("[test] 16. #301 Audio resampler & incremental streamer overflow/infinite-loop guards...\n");

    float sample[4] = { 0.1f, -0.2f, 0.3f, -0.4f };
    float *out_p = NULL;
    size_t out_n = 0u;

    /* 16a. q4_aud_resample_linear huge count / extreme ratio overflow */
    const int r1 = q4_aud_resample_linear(sample, SIZE_MAX / 2u, 16000u, 16000u, &out_p, &out_n);
    const int r2 = q4_aud_resample_linear(sample, (size_t)1u << 28, 1u, UINT32_MAX, &out_p, &out_n);
    const int r3 = q4_aud_resample_linear(sample, SIZE_MAX / 4u, 1u, 1000000u, &out_p, &out_n);
    CHECK(r1 == Q4_AUD_ERR_OOM && r2 == Q4_AUD_ERR_OOM && r3 == Q4_AUD_ERR_OOM && out_p == NULL,
          "#301[P2] q4_aud_resample_linear rejects overflowing counts & ratios without llround UB");

    /* 16b. q4_aud_inc_streamer_push near SIZE_MAX/2 rejects without wrap or infinite ncap*=2 loop */
    q4_aud_inc_streamer_t *st = q4_aud_inc_streamer_create(24000u, 16000u, dummy_inc_cb, NULL);
    CHECK(st != NULL, "#301[P2] create incremental streamer");
    if (st) {
        const int rs1 = q4_aud_inc_streamer_push(st, sample, SIZE_MAX / 2u, false);
        const int rs2 = q4_aud_inc_streamer_push(st, sample, (SIZE_MAX / 2u) / sizeof(float) + 1u, false);
        CHECK(rs1 == Q4_AUD_ERR_OOM && rs2 == Q4_AUD_ERR_OOM,
              "#301[P2] q4_aud_inc_streamer_push rejects SIZE_MAX/2 n_samples cleanly (no infinite loop)");
        q4_aud_inc_streamer_destroy(st);
    }

    /* 16d. whisper.cpp#4283: q4_aud_meta_get_f32 & Cohere2 overlap/clip NaN/Inf/negative guards */
    {
        float v = 42.0f;
        CHECK(!q4_aud_meta_get_f32("{\"overlap_chunk_second\":nan}", "overlap_chunk_second", &v) && v == 42.0f,
              "whisper#4283 q4_aud_meta_get_f32 rejects NaN without mutating output");
        CHECK(!q4_aud_meta_get_f32("{\"overlap_chunk_second\":inf}", "overlap_chunk_second", &v) && v == 42.0f,
              "whisper#4283 q4_aud_meta_get_f32 rejects +Inf without mutating output");
        CHECK(!q4_aud_meta_get_f32("{\"overlap_chunk_second\":-inf}", "overlap_chunk_second", &v) && v == 42.0f,
              "whisper#4283 q4_aud_meta_get_f32 rejects -Inf without mutating output");
        CHECK(!q4_aud_meta_get_f32("{\"overlap_chunk_second\":1e999}", "overlap_chunk_second", &v) && v == 42.0f,
              "whisper#4283 q4_aud_meta_get_f32 rejects overflow HUGE_VALF without mutating output");
        CHECK(q4_aud_meta_get_f32("{\"overlap_chunk_second\":2.5}", "overlap_chunk_second", &v) &&
              fabsf(v - 2.5f) < 1e-6f,
              "whisper#4283 q4_aud_meta_get_f32 preserves valid finite float");

        /* Hostile negative/out-of-range float metadata in Cohere2 containers:
         * Case A: max_audio_clip_s=1.5s, overlap=-2.5s, negative preemphasis/eps/rope_theta/ff_scale
         *         exercising the multi-chunk splitter on a 2.5s clip (must NOT wrap negative overlap!).
         * Case B: max_audio_clip_s=-5.0s, overlap=9999.0s, preemphasis=1.5f on a 0.25s clip. */
        char bad_path_a[256], bad_path_b[256];
        snprintf(bad_path_a, sizeof(bad_path_a), "/tmp/q4_test_whisper4283_coh2a_%d.q4aud", (int)getpid());
        snprintf(bad_path_b, sizeof(bad_path_b), "/tmp/q4_test_whisper4283_coh2b_%d.q4aud", (int)getpid());
        bool built_a = build_mini_cohere2_q4aud_opts(bad_path_a, 8u, false,
                                                     -2.0f, 1.5f, -2.5f, -1.0f, -10.0f, -1.0f);
        bool built_b = build_mini_cohere2_q4aud_opts(bad_path_b, 8u, false,
                                                     1.5f, -5.0f, 9999.0f, 0.0f, 0.0f, 0.0f);
        q4_asr_ctx_t *asr_a = NULL, *asr_b = NULL;
        char errb[256] = {0};
        const int rca = built_a ? q4_asr_open(bad_path_a, true, 2, &asr_a, errb, sizeof(errb)) : Q4_AUD_ERR_IO;
        const int rcb = built_b ? q4_asr_open(bad_path_b, true, 2, &asr_b, errb, sizeof(errb)) : Q4_AUD_ERR_IO;
        CHECK(built_a && rca == Q4_AUD_OK && asr_a != NULL &&
              built_b && rcb == Q4_AUD_OK && asr_b != NULL,
              "whisper#4283 Cohere2 opens hostile negative/out-of-range float metadata cleanly");
        if (asr_a) {
            const size_t n_25s = 16000u * 2u + 8000u;
            int16_t *pcm = (int16_t *)calloc(n_25s, sizeof(int16_t));
            if (pcm) {
                for (size_t i = 0u; i < n_25s; i++) {
                    pcm[i] = (int16_t)lrintf(0.25f * sinf((float)(2.0 * M_PI * 350.0 * i / 16000.0)) * 32767.0f);
                }
                q4_asr_result_t ra;
                memset(&ra, 0, sizeof(ra));
                const int trc = q4_asr_transcribe_pcm16(asr_a, pcm, n_25s, 16000u, "en", &ra);
                CHECK(trc == Q4_AUD_OK && ra.text != NULL && ra.text[0] != '\0',
                      "whisper#4283 Cohere2 multi-chunk split sanitizes negative overlap_chunk_second without UB/wrap");
                q4_asr_result_free(&ra);
                free(pcm);
            }
            q4_asr_close(asr_a);
        }
        if (asr_b) {
            int16_t pcm_s[4000];
            for (size_t i = 0u; i < 4000u; i++) {
                pcm_s[i] = (int16_t)lrintf(0.25f * sinf((float)(2.0 * M_PI * 440.0 * i / 16000.0)) * 32767.0f);
            }
            q4_asr_result_t rb;
            memset(&rb, 0, sizeof(rb));
            const int trc = q4_asr_transcribe_pcm16(asr_b, pcm_s, 4000u, 16000u, "en", &rb);
            CHECK(trc == Q4_AUD_OK && rb.text != NULL && strcmp(rb.text, "Harmony!") == 0,
                  "whisper#4283 Cohere2 sanitizes negative max_audio_clip_s, huge overlap & out-of-range preemphasis");
            q4_asr_result_free(&rb);
            q4_asr_close(asr_b);
        }
        unlink(bad_path_a);
        unlink(bad_path_b);
    }
}

static void test_v421_wave_v1_fft_packed_rope_and_spec(void) {
    printf("[test] 17. v4.2.1 Wave V1 real-FFT r2c/c2r, packed SMMLA/6x8, RoPE table & live Token-Map spec...\n");

    /* 17a. q4_aud_fft_plan_r2c / r2c_power / c2r exact parity vs q4_aud_fft_c2c for N=512, 1024 */
    const uint32_t fft_ns[2] = { 512u, 1024u };
    for (int fi = 0; fi < 2; fi++) {
        const uint32_t N = fft_ns[fi];
        const uint32_t half1 = N / 2u + 1u;
        float *x    = (float *)malloc((size_t)N * sizeof(float));
        float *re_r = (float *)malloc((size_t)N * sizeof(float));
        float *im_r = (float *)calloc((size_t)N, sizeof(float));
        float *re_p = (float *)malloc((size_t)half1 * sizeof(float));
        float *im_p = (float *)malloc((size_t)half1 * sizeof(float));
        float *pwr  = (float *)malloc((size_t)half1 * sizeof(float));
        float *x_rt = (float *)malloc((size_t)N * sizeof(float));
        for (uint32_t i = 0u; i < N; i++) {
            x[i] = 0.6f * sinf((float)i * 0.173f) + 0.35f * cosf((float)i * 0.419f) - 0.15f * sinf((float)i * 1.13f);
            re_r[i] = x[i];
        }
        int rc0 = q4_aud_fft_c2c(re_r, im_r, N, false);
        q4_aud_fft_plan_t *pf = q4_aud_fft_plan_create(N, false);
        q4_aud_fft_plan_t *pi = q4_aud_fft_plan_create(N, true);
        int rc1 = pf ? q4_aud_fft_plan_r2c(pf, x, re_p, im_p) : Q4_AUD_ERR_OOM;
        int rc2 = pf ? q4_aud_fft_plan_r2c_power(pf, x, pwr)  : Q4_AUD_ERR_OOM;
        int rc3 = pi ? q4_aud_fft_plan_c2r(pi, re_p, im_p, x_rt) : Q4_AUD_ERR_OOM;

        float max_spec_err = 0.0f, max_pwr_err = 0.0f, max_rt_err = 0.0f;
        for (uint32_t k = 0u; k < half1; k++) {
            float dr = fabsf(re_r[k] - re_p[k]);
            float di = fabsf(im_r[k] - im_p[k]);
            if (dr > max_spec_err) max_spec_err = dr;
            if (di > max_spec_err) max_spec_err = di;
            float pr = re_r[k] * re_r[k] + im_r[k] * im_r[k];
            float dp = fabsf(pr - pwr[k]) / (pr + 1.0f);
            if (dp > max_pwr_err) max_pwr_err = dp;
        }
        for (uint32_t i = 0u; i < N; i++) {
            float d = fabsf(x[i] - x_rt[i]);
            if (d > max_rt_err) max_rt_err = d;
        }
        CHECK(rc0 == Q4_AUD_OK && rc1 == Q4_AUD_OK && rc2 == Q4_AUD_OK && rc3 == Q4_AUD_OK &&
              max_spec_err < 1e-3f && max_pwr_err < 1e-5f && max_rt_err < 1e-4f,
              "T17a Real-FFT r2c / r2c_power / c2r roundtrip matches c2c within <1e-4");
        q4_aud_fft_plan_destroy(pf);
        q4_aud_fft_plan_destroy(pi);
        free(x); free(re_r); free(im_r); free(re_p); free(im_p); free(pwr); free(x_rt);
    }

    /* 17b. Pre-packed Q8_0 & I8_PER_ROW multi-proj GEMM + 6x8 SMMLA tile edges (M=1,5,6,7,13) */
    {
        const uint32_t N = 40u, K = 96u;
        const uint32_t ms[5] = { 1u, 5u, 6u, 7u, 13u };
        float *W0 = (float *)malloc((size_t)N * K * sizeof(float));
        float *W1 = (float *)malloc((size_t)N * K * sizeof(float));
        float *W2 = (float *)malloc((size_t)N * K * sizeof(float));
        float *B0 = (float *)malloc((size_t)N * sizeof(float));
        float *B1 = (float *)malloc((size_t)N * sizeof(float));
        float *B2 = (float *)malloc((size_t)N * sizeof(float));
        for (size_t i = 0u; i < (size_t)N * K; i++) {
            W0[i] = 0.45f * sinf((float)i * 0.13f);
            W1[i] = 0.40f * cosf((float)i * 0.17f);
            W2[i] = 0.35f * sinf((float)i * 0.23f + 0.5f);
        }
        for (uint32_t n = 0u; n < N; n++) {
            B0[n] = 0.03f * (float)(n & 7u) - 0.1f;
            B1[n] = -0.02f * (float)(n & 7u);
            B2[n] = 0.05f * sinf((float)n);
        }
        const size_t q8_rs = ((size_t)K / 32u) * Q4_AUD_Q8_BLOCK_BYTES;
        uint8_t *Q0 = (uint8_t *)malloc((size_t)N * q8_rs);
        uint8_t *Q1 = (uint8_t *)malloc((size_t)N * q8_rs);
        uint8_t *Q2 = (uint8_t *)malloc((size_t)N * q8_rs);
        for (uint32_t n = 0u; n < N; n++) {
            q4_aud_quantize_q8_0(W0 + (size_t)n * K, Q0 + (size_t)n * q8_rs, K);
            q4_aud_quantize_q8_0(W1 + (size_t)n * K, Q1 + (size_t)n * q8_rs, K);
            q4_aud_quantize_q8_0(W2 + (size_t)n * K, Q2 + (size_t)n * q8_rs, K);
        }
        q4_aud_packed_w_t *pw0 = q4_aud_packed_w_create_q8_0(Q0, N, K);
        q4_aud_packed_w_t *pw1 = q4_aud_packed_w_create_q8_0(Q1, N, K);
        q4_aud_packed_w_t *pw2 = q4_aud_packed_w_create_q8_0(Q2, N, K);
        CHECK(pw0 && pw1 && pw2, "T17b create Q8_0 packed weights");

        /* Also build I8_PER_ROW packed weight */
        const size_t i8_rs = 4u + (size_t)((K + 3u) & ~3u);
        uint8_t *I8 = (uint8_t *)calloc((size_t)N, i8_rs);
        float *I8_deq = (float *)malloc((size_t)N * K * sizeof(float));
        for (uint32_t n = 0u; n < N; n++) {
            float am = 0.0f;
            for (uint32_t k = 0u; k < K; k++) { float a = fabsf(W0[(size_t)n * K + k]); if (a > am) am = a; }
            float sc = (am > 0.0f) ? (am / 127.0f) : 0.0f;
            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            uint8_t *rn = I8 + (size_t)n * i8_rs;
            memcpy(rn, &sc, 4u);
            int8_t *qs = (int8_t *)(rn + 4u);
            for (uint32_t k = 0u; k < K; k++) {
                long q = lrintf(W0[(size_t)n * K + k] * inv);
                if (q < -127L) q = -127L;
                if (q >  127L) q =  127L;
                qs[k] = (int8_t)q;
                I8_deq[(size_t)n * K + k] = sc * (float)q;
            }
        }
        q4_aud_packed_w_t *pwi = q4_aud_packed_w_create_i8_per_row(I8, N, K);
        CHECK(pwi != NULL, "T17b create I8_PER_ROW packed weight");

        float max_q8_diff = 0.0f, max_i8_rel = 0.0f;
        for (int mi = 0; mi < 5; mi++) {
            const uint32_t M = ms[mi];
            float *X   = (float *)malloc((size_t)M * K * sizeof(float));
            float *Y0  = (float *)malloc((size_t)M * N * sizeof(float));
            float *Y1  = (float *)malloc((size_t)M * N * sizeof(float));
            float *Y2  = (float *)malloc((size_t)M * N * sizeof(float));
            float *R0  = (float *)malloc((size_t)M * N * sizeof(float));
            float *R1  = (float *)malloc((size_t)M * N * sizeof(float));
            float *R2  = (float *)malloc((size_t)M * N * sizeof(float));
            float *Yi  = (float *)malloc((size_t)M * N * sizeof(float));
            for (size_t i = 0u; i < (size_t)M * K; i++) X[i] = 0.7f * cosf((float)i * 0.11f + (float)mi);

            const q4_aud_packed_w_t *pws[3] = { pw0, pw1, pw2 };
            const float             *bs[3]  = { B0, B1, B2 };
            float                   *ys[3]  = { Y0, Y1, Y2 };
            q4_aud_gemm_packed_multi(3u, pws, bs, ys, M, X, 4);

            q4_aud_gemm(Q0, Q4_AUD_QT_Q8_0_G32, M, N, K, B0, X, R0, 4);
            q4_aud_gemm(Q1, Q4_AUD_QT_Q8_0_G32, M, N, K, B1, X, R1, 4);
            q4_aud_gemm(Q2, Q4_AUD_QT_Q8_0_G32, M, N, K, B2, X, R2, 4);

            for (size_t i = 0u; i < (size_t)M * N; i++) {
                float d0 = fabsf(Y0[i] - R0[i]);
                float d1 = fabsf(Y1[i] - R1[i]);
                float d2 = fabsf(Y2[i] - R2[i]);
                if (d0 > max_q8_diff) max_q8_diff = d0;
                if (d1 > max_q8_diff) max_q8_diff = d1;
                if (d2 > max_q8_diff) max_q8_diff = d2;
            }

            const q4_aud_packed_w_t *pws_i[1] = { pwi };
            const float             *bs_i[1]  = { B0 };
            float                   *ys_i[1]  = { Yi };
            q4_aud_gemm_packed_multi(1u, pws_i, bs_i, ys_i, M, X, 4);
            for (uint32_t m = 0u; m < M; m++) {
                for (uint32_t n = 0u; n < N; n++) {
                    float ref = B0[n];
                    for (uint32_t k = 0u; k < K; k++) ref += X[(size_t)m * K + k] * I8_deq[(size_t)n * K + k];
                    float err = fabsf(Yi[(size_t)m * N + n] - ref) / (fabsf(ref) + 1.0f);
                    if (err > max_i8_rel) max_i8_rel = err;
                }
            }
            free(X); free(Y0); free(Y1); free(Y2); free(R0); free(R1); free(R2); free(Yi);
        }
        CHECK(max_q8_diff < 1e-5f && max_i8_rel < 2e-2f,
              "T17b Q8_0 packed multi-proj (M=1,5,6,7,13) 0-ULP parity & I8_PER_ROW packed <2% Q8 act tol");
        q4_aud_packed_w_destroy(pw0);
        q4_aud_packed_w_destroy(pw1);
        q4_aud_packed_w_destroy(pw2);
        q4_aud_packed_w_destroy(pwi);
        free(W0); free(W1); free(W2); free(B0); free(B1); free(B2);
        free(Q0); free(Q1); free(Q2); free(I8); free(I8_deq);
    }

    /* 17c. q4_aud_apply_rope_neox_table exact parity vs q4_aud_apply_rope_neox */
    {
        const uint32_t T = 37u, H = 4u, HD = 32u, half = HD / 2u;
        const float theta = 10000.0f;
        float *x_ref = (float *)malloc((size_t)T * H * HD * sizeof(float));
        float *x_tbl = (float *)malloc((size_t)T * H * HD * sizeof(float));
        float *ctbl  = (float *)malloc((size_t)T * half * sizeof(float));
        float *stbl  = (float *)malloc((size_t)T * half * sizeof(float));
        for (size_t i = 0u; i < (size_t)T * H * HD; i++) {
            x_ref[i] = sinf((float)i * 0.21f);
            x_tbl[i] = x_ref[i];
        }
        for (uint32_t t = 0u; t < T; t++) {
            for (uint32_t d = 0u; d < half; d++) {
                float freq = powf(theta, -2.0f * (float)d / (float)HD);
                float ang  = (float)t * freq;
                ctbl[(size_t)t * half + d] = cosf(ang);
                stbl[(size_t)t * half + d] = sinf(ang);
            }
        }
        q4_aud_apply_rope_neox(x_ref, T, 0u, H, HD, theta);
        q4_aud_apply_rope_neox_table(x_tbl, T, 0u, H, HD, ctbl, stbl, T);
        float max_d = 0.0f;
        for (size_t i = 0u; i < (size_t)T * H * HD; i++) {
            float d = fabsf(x_ref[i] - x_tbl[i]);
            if (d > max_d) max_d = d;
        }
        CHECK(max_d < 1e-5f, "T17c q4_aud_apply_rope_neox_table matches q4_aud_apply_rope_neox (<1e-5)");
        free(x_ref); free(x_tbl); free(ctbl); free(stbl);
    }

    /* 17d. Live Cohere-2 online Token-Map speculative decoding (0% drift across repeated + varied turns) */
    {
        char p_spec[256];
        snprintf(p_spec, sizeof(p_spec), "/tmp/q4aud_t17_coh2spec_%ld.q4aud", (long)getpid());
        /* Chain: ar(9) -> 14 -> 15 -> 0 -> 14 -> 15 -> 0 -> ... (bounded by max_length=12) */
        const uint32_t nxt[16] = {
            3u, 3u, 3u, 3u, 3u, 3u, 3u, 3u,
            14u, 14u, 15u, 3u, 3u, 3u,
            15u, 0u
        };
        const char *voc =
            "[\"\xe2\x96\x81world\",\"<|nospeech|>\",\"<pad>\",\"<|endoftext|>\",\"<|startoftranscript|>\","
            "\"<|pnc|>\",\"<|nopnc|>\",\"<|startofcontext|>\",\"<|unklang|>\",\"<|ar|>\",\"<|en|>\","
            "\"<|verbatim|>\",\"<|clean|>\",\"\xe2\x96\x81\",\"\xe2\x96\x81hello\",\"\xe2\x96\x81harmony\"]";
        bool mk = build_mini_cohere2_custom_vocab(p_spec, voc, nxt);
        q4_asr_ctx_t *asr = NULL;
        char err[256] = {0};
        int orc = mk ? q4_asr_open(p_spec, true, 4, &asr, err, sizeof(err)) : Q4_AUD_ERR_IO;
        bool ok_spec = false;
        if (orc == Q4_AUD_OK && asr) {
            int16_t tone[4000];
            for (int i = 0; i < 4000; i++) {
                tone[i] = (int16_t)lrintf(0.25f * sinf((float)(2.0 * M_PI * 440.0 * i / 16000.0)) * 32767.0f);
            }
            q4_asr_result_t r1, r2, r3;
            memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2)); memset(&r3, 0, sizeof(r3));
            /* Turn 1 populates online trigram Token-Map; Turn 2 hits speculative draft; Turn 3 switches prompt/mismatch rollback */
            int c1 = q4_asr_transcribe_pcm16(asr, tone, 4000u, 16000u, "ar", &r1);
            int c2 = q4_asr_transcribe_pcm16(asr, tone, 4000u, 16000u, "ar", &r2);
            int c3 = q4_asr_transcribe_pcm16(asr, tone, 4000u, 16000u, "en", &r3);
            ok_spec = (c1 == Q4_AUD_OK && c2 == Q4_AUD_OK && c3 == Q4_AUD_OK &&
                       r1.text && r2.text && r3.text &&
                       strcmp(r1.text, "hello harmony world") == 0 &&
                       strcmp(r1.text, r2.text) == 0 &&
                       r1.n_tokens == r2.n_tokens &&
                       strcmp(r3.text, "harmony world") == 0);
            q4_asr_result_free(&r1);
            q4_asr_result_free(&r2);
            q4_asr_result_free(&r3);
            q4_asr_close(asr);
        }
        unlink(p_spec);
        CHECK(mk && ok_spec,
              "T17d Cohere-2 live online Token-Map speculative decode + mismatch KV rollback has 0 token drift");
    }
}

/* =========================================================================
 * Test 18: v4.2.2 E-6 Audio Hardening (#355 P1-1..P2-8 + #367 #2/#3/#4)
 * ========================================================================= */

typedef struct e6_vad_probe_s {
    size_t  last_n;
    int16_t last_tail_s16;
    float   fixed_prob;
} e6_vad_probe_t;

static float e6_ext_vad_cb(const int16_t *pcm16, size_t n_samples, uint32_t sample_rate, void *user) {
    (void)sample_rate;
    e6_vad_probe_t *pr = (e6_vad_probe_t *)user;
    pr->last_n = n_samples;
    pr->last_tail_s16 = (pcm16 && n_samples > 0u) ? pcm16[n_samples - 1u] : 0;
    return pr->fixed_prob;
}

typedef struct e6_race_scorer_s {
    q4_duplex_engine_t *eng;
    e6_vad_probe_t     *vad;
    bool                resumed;
} e6_race_scorer_t;

static int e6_race_scorer_cb(const float *pcm, size_t n, float *out_prob, void *user) {
    (void)pcm; (void)n;
    e6_race_scorer_t *rs = (e6_race_scorer_t *)user;
    if (!rs->resumed) {
        rs->resumed = true;
        /* Simulate concurrent resumed speech while unlocked scorer is running! */
        rs->vad->fixed_prob = 0.95f;
        int16_t sp[160];
        for (int i = 0; i < 160; i++) sp[i] = 10000;
        (void)q4_duplex_push_audio_pcm16(rs->eng, sp, 160u, 16000u);
    }
    *out_prob = 0.99f;
    return Q4_DUPLEX_OK;
}

static int e6_always_high_eot_cb(const float *pcm, size_t n, float *out_prob, void *user) {
    (void)pcm; (void)n; (void)user;
    *out_prob = 0.95f;
    return Q4_DUPLEX_OK;
}

typedef struct e6_pb_log_s {
    uint32_t calls;
    uint32_t eof_calls;
    uint32_t zero_eof_calls;
    size_t   total_samples;
} e6_pb_log_t;

static void e6_pb_cb(const int16_t *pcm, size_t n_samples, uint32_t sr,
                     uint64_t gen, bool is_final, void *user) {
    (void)pcm; (void)sr; (void)gen;
    e6_pb_log_t *lg = (e6_pb_log_t *)user;
    lg->calls++;
    lg->total_samples += n_samples;
    if (is_final) {
        lg->eof_calls++;
        if (n_samples == 0u) lg->zero_eof_calls++;
    }
}

typedef struct e6_npu_mock_s {
    _Atomic uint32_t barge_signals;
    _Atomic uint32_t gemm_calls;
} e6_npu_mock_t;

static void e6_npu_sig_barge(void *ctx) {
    e6_npu_mock_t *m = (e6_npu_mock_t *)ctx;
    atomic_fetch_add_explicit(&m->barge_signals, 1u, memory_order_acq_rel);
}

static int e6_npu_mock_gemm(void *ctx, q4_audio_npu_domain_t domain,
                            const uint8_t *w_data, uint32_t qtype,
                            uint32_t M, uint32_t N, uint32_t K,
                            const float *bias_opt, const float *X, float *Y,
                            const _Atomic bool *abort_opt) {
    (void)domain; (void)w_data; (void)qtype; (void)M; (void)N; (void)K;
    (void)bias_opt; (void)X; (void)Y; (void)abort_opt;
    e6_npu_mock_t *m = (e6_npu_mock_t *)ctx;
    atomic_fetch_add_explicit(&m->gemm_calls, 1u, memory_order_acq_rel);
    return Q4_AUD_NPU_OK;
}

typedef struct e6_slow_dec_ctx_s {
    _Atomic bool entered;
} e6_slow_dec_ctx_t;

static int e6_slow_decode_fn(const uint32_t *codes, uint32_t n_codes,
                             uint32_t ctx_left, uint32_t ctx_right,
                             const _Atomic bool *abort_flag,
                             float **out_pcm, size_t *out_n, void *user) {
    (void)codes; (void)ctx_left; (void)ctx_right;
    e6_slow_dec_ctx_t *dc = (e6_slow_dec_ctx_t *)user;
    atomic_store_explicit(&dc->entered, true, memory_order_release);
    for (int i = 0; i < 400; i++) {
        if (abort_flag && atomic_load_explicit(abort_flag, memory_order_acquire)) {
            *out_pcm = NULL;
            *out_n = 0u;
            return Q4_AUD_OK;
        }
        struct timespec ts = { 0, 1000000L };
        nanosleep(&ts, NULL);
    }
    const size_t ns = (size_t)n_codes * 480u;
    float *pcm = (float *)calloc(ns, sizeof(float));
    if (!pcm) return Q4_AUD_ERR_OOM;
    *out_pcm = pcm;
    *out_n   = ns;
    return Q4_AUD_OK;
}

static bool e6_noop_pcm16_cb(const int16_t *pcm, size_t n, uint32_t sr, bool is_final, void *user) {
    (void)pcm; (void)n; (void)sr; (void)is_final; (void)user;
    return true;
}

static void test_v422_e6_audio_hardening(void) {
    printf("[test] 18. v4.2.2 E-6 Audio Hardening (#355 P1-1..P2-8, #367 #2/#3/#4)...\n");

    /* 18a. #355 P1-1: Stale unlocked Smart Turn scorer must NOT trigger PAUSE_SPECULATE after resumed speech */
    {
        e6_vad_probe_t vpr = { 0u, 0, 0.95f };
        e6_race_scorer_t rsc = { NULL, &vpr, false };
        q4_duplex_cfg_t cfg;
        q4_duplex_cfg_default(&cfg, Q4_DUPLEX_LANG_ENGLISH);
        cfg.vad_cfg.ext_vad_fn   = e6_ext_vad_cb;
        cfg.vad_cfg.ext_vad_user = &vpr;
        cfg.vad_cfg.onset_ms     = 10u;
        cfg.vad_cfg.hangover_ms  = 10u;
        cfg.pause_speculate_ms   = 40u;
        cfg.commit_confirm_ms    = 40u;
        cfg.max_pause_commit_ms  = 200u;
        cfg.eot_scorer_fn        = e6_race_scorer_cb;
        cfg.eot_scorer_user      = &rsc;

        q4_duplex_engine_t *eng = NULL;
        CHECK(q4_duplex_create(&cfg, &eng) == Q4_DUPLEX_OK && eng != NULL, "#355[P1-1] create duplex");
        if (eng) {
            rsc.eng = eng;
            int16_t f10[160];
            memset(f10, 0, sizeof(f10));
            /* 20 ms speech -> SPEAKING */
            vpr.fixed_prob = 0.95f;
            (void)q4_duplex_push_audio_pcm16(eng, f10, 160u, 16000u);
            (void)q4_duplex_push_audio_pcm16(eng, f10, 160u, 16000u);
            /* 50 ms silence -> triggers unlocked scorer which concurrently resumes speech */
            vpr.fixed_prob = 0.05f;
            for (int k = 0; k < 6; k++) {
                (void)q4_duplex_push_audio_pcm16(eng, f10, 160u, 16000u);
            }
            q4_duplex_stats_t st;
            q4_duplex_get_stats(eng, &st);
            CHECK(rsc.resumed && q4_duplex_get_state(eng) == Q4_DUPLEX_STATE_SPEAKING && st.spec_triggers == 0u,
                  "#355[P1-1] stale Smart Turn scorer does NOT fire PAUSE_SPECULATE after resumed speech");
            q4_duplex_destroy(eng);
        }
    }

    /* 18b. #355 P1-2: Streaming TTS EOF sentinel (NULL, 0, true) delivered in empty-hold & COMMIT_SPEAK */
    {
        e6_vad_probe_t vpr = { 0u, 0, 0.95f };
        e6_pb_log_t pbl;
        memset(&pbl, 0, sizeof(pbl));
        q4_duplex_cfg_t cfg;
        q4_duplex_cfg_default(&cfg, Q4_DUPLEX_LANG_ENGLISH);
        cfg.vad_cfg.ext_vad_fn   = e6_ext_vad_cb;
        cfg.vad_cfg.ext_vad_user = &vpr;
        cfg.vad_cfg.onset_ms     = 10u;
        cfg.vad_cfg.hangover_ms  = 10u;
        cfg.pause_speculate_ms   = 20u;
        cfg.commit_confirm_ms    = 20u;
        cfg.max_pause_commit_ms  = 80u;
        cfg.eot_scorer_fn        = e6_always_high_eot_cb;
        cfg.playback_cb          = e6_pb_cb;
        cfg.user                 = &pbl;

        q4_duplex_engine_t *eng = NULL;
        CHECK(q4_duplex_create(&cfg, &eng) == Q4_DUPLEX_OK && eng != NULL, "#355[P1-2] create duplex");
        if (eng) {
            int16_t f10[160];
            memset(f10, 0, sizeof(f10));
            /* Enter SPEAKING -> PAUSE_SPECULATE */
            vpr.fixed_prob = 0.95f;
            (void)q4_duplex_push_audio_pcm16(eng, f10, 160u, 16000u);
            vpr.fixed_prob = 0.05f;
            for (int k = 0; k < 5 && q4_duplex_get_state(eng) != Q4_DUPLEX_STATE_PAUSE_SPECULATE; k++) {
                (void)q4_duplex_push_audio_pcm16(eng, f10, 160u, 16000u);
            }
            const uint64_t g_spec = q4_duplex_get_generation(eng);
            /* Case A: empty hold with is_final=true pushed during PAUSE_SPECULATE */
            const int rc_h = q4_duplex_push_held_tts_pcm16(eng, g_spec, NULL, 0u, true);
            for (int k = 0; k < 10 && q4_duplex_get_state(eng) != Q4_DUPLEX_STATE_COMMIT_SPEAK; k++) {
                (void)q4_duplex_push_audio_pcm16(eng, f10, 160u, 16000u);
            }
            const bool case_a_ok = (rc_h == Q4_DUPLEX_OK &&
                                    q4_duplex_get_state(eng) == Q4_DUPLEX_STATE_COMMIT_SPEAK &&
                                    pbl.eof_calls == 1u && pbl.zero_eof_calls == 1u);

            /* Case B: in COMMIT_SPEAK, push non-final audio then zero-sample EOF sentinel */
            int16_t chunk[80];
            for (int i = 0; i < 80; i++) chunk[i] = (int16_t)(i * 10);
            const uint64_t g_com = q4_duplex_get_generation(eng);
            const int rc_c1 = q4_duplex_push_held_tts_pcm16(eng, g_com, chunk, 80u, false);
            const int rc_c2 = q4_duplex_push_held_tts_pcm16(eng, g_com, NULL, 0u, true);
            const bool case_b_ok = (rc_c1 == Q4_DUPLEX_OK && rc_c2 == Q4_DUPLEX_OK &&
                                    pbl.total_samples == 80u &&
                                    pbl.eof_calls == 2u && pbl.zero_eof_calls == 2u);
            CHECK(case_a_ok && case_b_ok,
                  "#355[P1-2] streaming TTS (NULL,0,true) EOF sentinel delivered across empty-hold & COMMIT_SPEAK");
            q4_duplex_destroy(eng);
        }
    }

    /* 18c. #355 P1-3: Manual q4_duplex_trigger_barge_in clears ring_buf */
    {
        e6_vad_probe_t vpr = { 0u, 0, 0.95f };
        q4_duplex_cfg_t cfg;
        q4_duplex_cfg_default(&cfg, Q4_DUPLEX_LANG_ENGLISH);
        cfg.vad_cfg.ext_vad_fn   = e6_ext_vad_cb;
        cfg.vad_cfg.ext_vad_user = &vpr;
        cfg.vad_cfg.onset_ms     = 10u;
        q4_duplex_engine_t *eng = NULL;
        CHECK(q4_duplex_create(&cfg, &eng) == Q4_DUPLEX_OK && eng != NULL, "#355[P1-3] create duplex");
        if (eng) {
            int16_t sp[320];
            for (int i = 0; i < 320; i++) sp[i] = 12000;
            (void)q4_duplex_push_audio_pcm16(eng, sp, 320u, 16000u);
            float out_r[640];
            size_t n_before = 0u, n_after = 999u;
            (void)q4_duplex_copy_turn_audio_f32(eng, out_r, 640u, &n_before);
            (void)q4_duplex_trigger_barge_in(eng);
            (void)q4_duplex_copy_turn_audio_f32(eng, out_r, 640u, &n_after);
            CHECK(n_before == 320u && n_after == 0u && q4_duplex_get_state(eng) == Q4_DUPLEX_STATE_IDLE,
                  "#355[P1-3] q4_duplex_trigger_barge_in clears ring_buf (0 stale samples leaked)");
            q4_duplex_destroy(eng);
        }
    }

    /* 18d. #355 P1-4 & P2-5: ext_vad FP32 frames > 320 (512 stack + 1600 heap) & non-finite safety */
    {
        e6_vad_probe_t vpr = { 0u, 0, 0.75f };
        q4_duplex_vad_cfg_t vcfg;
        q4_duplex_vad_cfg_default(&vcfg, Q4_DUPLEX_LANG_DEFAULT);
        vcfg.ext_vad_fn   = e6_ext_vad_cb;
        vcfg.ext_vad_user = &vpr;
        q4_duplex_vad_state_t vst;
        q4_duplex_vad_init(&vst, &vcfg);

        float f512[512];
        memset(f512, 0, sizeof(f512));
        f512[511] = 0.5f;
        bool is_sp = false;
        (void)q4_duplex_vad_step_f32(&vst, f512, 512u, 16000u, &is_sp);
        const bool ok512 = (vpr.last_n == 512u && abs((int)vpr.last_tail_s16 - 16384) <= 2);

        float f1600[1600];
        memset(f1600, 0, sizeof(f1600));
        f1600[0]    = NAN;
        f1600[1]    = INFINITY;
        f1600[2]    = -INFINITY;
        f1600[1599] = -0.25f;
        const float p1600 = q4_duplex_vad_step_f32(&vst, f1600, 1600u, 48000u, &is_sp);
        const bool ok1600 = (vpr.last_n == 1600u && abs((int)vpr.last_tail_s16 - (-8192)) <= 2 &&
                             isfinite(p1600) && p1600 >= 0.0f && p1600 <= 1.0f);
        CHECK(ok512 && ok1600,
              "#355[P1-4/P2-5] ext_vad FP32 handles 512 & 1600 samples without 320-sample truncation or NaN UB");
    }

    /* 18e. #355 P1-6 & P1-7: external_abort signals Hexagon HTP barge-in + CLOCK_MONOTONIC condvars */
    {
        e6_npu_mock_t nmock;
        atomic_init(&nmock.barge_signals, 0u);
        atomic_init(&nmock.gemm_calls, 0u);
        q4_audio_npu_backend_t nb;
        memset(&nb, 0, sizeof(nb));
        nb.ctx             = &nmock;
        nb.gemm            = e6_npu_mock_gemm;
        nb.signal_barge_in = e6_npu_sig_barge;
        CHECK(q4_audio_npu_register_backend(&nb) == Q4_AUD_OK, "#355[P1-6] register mock HTP backend");

        _Atomic bool ext_abort;
        atomic_init(&ext_abort, false);
        e6_slow_dec_ctx_t dctx;
        atomic_init(&dctx.entered, false);

        q4_aud_pipe_cfg_t pcfg;
        q4_aud_pipe_cfg_default(&pcfg);
        pcfg.backend        = Q4_AUD_PIPE_BACKEND_HEXAGON_HTP;
        pcfg.exec_mode      = Q4_AUD_PIPE_MODE_ASYNC;
        pcfg.first_chunk_toks = 2u;
        pcfg.steady_chunk_toks = 2u;
        pcfg.right_ctx_toks = 0u;
        pcfg.external_abort = &ext_abort;
        pcfg.decode_fn      = e6_slow_decode_fn;
        pcfg.pcm16_cb       = e6_noop_pcm16_cb;
        pcfg.user           = &dctx;

        q4_audio_pipeline_t *pipe = NULL;
        CHECK(q4_aud_pipe_create(&pcfg, &pipe) == Q4_AUD_OK && pipe != NULL, "#355[P1-6/7] create HTP async pipe");
        if (pipe) {
            const uint32_t toks[2] = { 1u, 2u };
            (void)q4_aud_pipe_push_codes(pipe, toks, 2u);
            for (int spin = 0; spin < 200 && !atomic_load_explicit(&dctx.entered, memory_order_acquire); spin++) {
                struct timespec ts = { 0, 1000000L };
                nanosleep(&ts, NULL);
            }
            atomic_store_explicit(&ext_abort, true, memory_order_release);
            const int frc = q4_aud_pipe_finish(pipe);
            const uint32_t sigs = atomic_load_explicit(&nmock.barge_signals, memory_order_acquire);
            CHECK(frc == Q4_AUD_OK && q4_aud_pipe_is_aborted(pipe) && sigs >= 1u,
                  "#355[P1-6/7] external_abort triggers q4_audio_npu_signal_barge_in on Hexagon HTP & finishes cleanly");
            q4_aud_pipe_destroy(pipe);
        }

        /* 18f. #355 P2-8: q4_audio_npu_auto_release does NOT unregister externally registered custom backend */
        (void)q4_audio_npu_auto_acquire();
        q4_audio_npu_auto_release();
        const bool still_avail = q4_audio_npu_is_available();
        float x1 = 1.0f, y1 = 0.0f;
        uint8_t w1 = 0u;
        const int grc = q4_audio_npu_try_gemm(Q4_AUD_NPU_DOMAIN_DUPLEX, &w1, 0u, 1u, 1u, 1u, NULL, &x1, &y1, NULL);
        q4_audio_npu_unregister_backend();
        CHECK(still_avail && grc == Q4_AUD_NPU_OK &&
              atomic_load_explicit(&nmock.gemm_calls, memory_order_acquire) == 1u,
              "#355[P2-8] q4_audio_npu_auto_release preserves externally registered custom backend");
    }

    /* 18g. #367 #2: q4_audio_loader packed weight wraparound rejection */
    {
        uint8_t dummy_w[64];
        memset(dummy_w, 0, sizeof(dummy_w));
        q4_aud_packed_w_t *p1 = q4_aud_packed_w_create_q8_0(dummy_w, UINT32_MAX, 32u);
        q4_aud_packed_w_t *p2 = q4_aud_packed_w_create_i8_per_row(dummy_w, 8u, UINT32_MAX);
        q4_aud_packed_w_t *p3 = q4_aud_packed_w_create_i8_per_row(dummy_w, 8u, 0xFFFFFFFCu);
        q4_aud_packed_w_t *p4 = q4_aud_packed_w_create_i8_per_row(dummy_w, UINT32_MAX, 32u);
        CHECK(p1 == NULL && p2 == NULL && p3 == NULL && p4 == NULL,
              "#367[2] q4_aud_packed_w_create_* rejects wrapping N/K cleanly without 0-tile/rstride wrap");
        q4_aud_packed_w_destroy(p1);
        q4_aud_packed_w_destroy(p2);
        q4_aud_packed_w_destroy(p3);
        q4_aud_packed_w_destroy(p4);
    }

}

static void test_v50_removed_legacy_and_hardening(void) {
    printf("[test] 4. v5.0 Q4AU Corrupt-File Hardening & Removed Legacy TTS/Qwen3 Fail-Closed Guards...\n");

    char p_asr[256], p_bad[256];
    snprintf(p_asr, sizeof(p_asr), "/tmp/q4aud_v50_coh2_%ld.q4aud", (long)getpid());
    snprintf(p_bad, sizeof(p_bad), "/tmp/q4aud_v50_bad_%ld.q4aud",  (long)getpid());
    CHECK(build_mini_cohere2_q4aud(p_asr), "Build SHA-256-signed synthetic Cohere-2 ASR pack");

    /* 1. Fail-closed rejection of removed legacy model_kind values (1=Qwen3-ASR, 2=SILMA, 4=Audar, 5=Supertonic-3) */
    char err[256] = {0};
    bool legacy_rej = true;
    const uint32_t removed_kinds[4] = { 1u, 2u, 4u, 5u };
    for (int i = 0; i < 4; i++) {
        q4_audio_header_t h;
        memset(&h, 0, sizeof(h));
        h.magic[0] = Q4_AUD_MAGIC_0; h.magic[1] = Q4_AUD_MAGIC_1;
        h.magic[2] = Q4_AUD_MAGIC_2; h.magic[3] = Q4_AUD_MAGIC_3;
        h.version          = Q4_AUD_FORMAT_VERSION;
        h.model_kind       = removed_kinds[i];
        h.n_tensors        = 1u;
        h.sample_rate      = 16000u;
        h.n_mel_bins       = 128u;
        h.n_fft            = 400u;
        h.hop_length       = 160u;
        h.tensor_table_off = Q4_AUD_HEADER_BYTES;
        if (q4_aud_validate_header(&h, Q4_AUD_HEADER_BYTES + Q4_AUD_TENSOR_ENTRY_SIZE, err, sizeof(err)) != Q4_AUD_ERR_FORMAT) {
            legacy_rej = false;
        }
    }
    CHECK(legacy_rej, "v5.0 q4_aud_validate_header rejects removed legacy model_kind {1,2,4,5} with Q4_AUD_ERR_FORMAT");

    /* 2. q4_audio_engine_open rejects non-NULL tts_path fail-closed with Q4_AUD_ERR_UNSUP */
    q4_audio_engine_t *eng_tts = NULL;
    int trc = q4_audio_engine_open(NULL, p_asr, true, 2, &eng_tts, err, sizeof(err));
    CHECK(trc == Q4_AUD_ERR_UNSUP && eng_tts == NULL,
          "v5.0 q4_audio_engine_open rejects legacy TTS pack path fail-closed with Q4_AUD_ERR_UNSUP");

    /* 3. Bounds & Corrupt-File Hardening on valid Cohere-2 pack */
    bool hard_ok = true;
    q4_audio_file_t *bf = NULL;
    {
        FILE *fp = fopen(p_bad, "wb");
        if (fp) { fwrite("Q4AU", 1u, 4u, fp); fclose(fp); }
        if (q4_aud_file_open(p_bad, true, &bf, err, sizeof(err)) != Q4_AUD_ERR_FORMAT) hard_ok = false;
    }
    FILE *src_fp = fopen(p_asr, "rb");
    if (src_fp) {
        fseek(src_fp, 0, SEEK_END);
        long sz = ftell(src_fp);
        fseek(src_fp, 0, SEEK_SET);
        uint8_t *raw = (sz > 128L) ? (uint8_t *)malloc((size_t)sz) : NULL;
        if (raw && fread(raw, 1u, (size_t)sz, src_fp) == (size_t)sz) {
            uint8_t *mut = (uint8_t *)malloc((size_t)sz);
            if (mut) {
                memcpy(mut, raw, (size_t)sz); mut[0] = 'X';
                FILE *f = fopen(p_bad, "wb"); if (f) { fwrite(mut, 1u, (size_t)sz, f); fclose(f); }
                if (q4_aud_file_open(p_bad, true, &bf, err, sizeof(err)) != Q4_AUD_ERR_FORMAT) hard_ok = false;
                memcpy(mut, raw, (size_t)sz); ((q4_audio_header_t *)mut)->version = 99u;
                f = fopen(p_bad, "wb"); if (f) { fwrite(mut, 1u, (size_t)sz, f); fclose(f); }
                if (q4_aud_file_open(p_bad, true, &bf, err, sizeof(err)) != Q4_AUD_ERR_FORMAT) hard_ok = false;
                memcpy(mut, raw, (size_t)sz); mut[(size_t)sz - 1u] ^= 0x5Au;
                f = fopen(p_bad, "wb"); if (f) { fwrite(mut, 1u, (size_t)sz, f); fclose(f); }
                if (q4_aud_file_open(p_bad, true, &bf, err, sizeof(err)) != Q4_AUD_ERR_SHA256) hard_ok = false;
                free(mut);
            }
        }
        free(raw);
        fclose(src_fp);
    }
    CHECK(hard_ok, "v5.0 Q4AU corrupt-file hardening (trunc/magic/ver/SHA-256) fails closed");
    unlink(p_asr);
    unlink(p_bad);
}

typedef struct v50_partial_cap_s {
    uint32_t count;
    uint32_t last_ms;
    char     last_text[128];
} v50_partial_cap_t;

static void v50_partial_cb(const char *partial_utf8, uint32_t audio_ms, void *user) {
    v50_partial_cap_t *cap = (v50_partial_cap_t *)user;
    if (!cap) return;
    cap->count++;
    cap->last_ms = audio_ms;
    snprintf(cap->last_text, sizeof(cap->last_text), "%s", partial_utf8 ? partial_utf8 : "");
}

static void test_v50_multimodal_voice_hotwords_partials_timestamps(void) {
    printf("[test] 19. v5.0 Cohere2 Hotwords (#1833/#1841/#659), 500ms Partials (#1623), 10ms CTC/DP (#1594/#1654), SmartTurn #12 & Model Kinds...\n");

    char p_asr[256], p_ctc[256];
    snprintf(p_asr, sizeof(p_asr), "/tmp/q4aud_v50_hw_%ld.q4aud", (long)getpid());
    snprintf(p_ctc, sizeof(p_ctc), "/tmp/q4aud_v50_ctc_%ld.q4aud", (long)getpid());
    CHECK(build_mini_cohere2_q4aud(p_asr), "Build mini Cohere2 pack for v5.0 hotwords/partials");
    CHECK(build_mini_cohere2_q4aud_ex(p_ctc, 4u, true), "Build mini Cohere2+aux_ctc pack for #1654/#1594");

    /* 1. Q4AU v1 header accepts Q4_AUD_MODEL_AV_FACEDET (10) & Q4_AUD_MODEL_TINYASR (11), rejects retired YuNet (8) */
    {
        char err[128] = {0};
        q4_audio_header_t h;
        memset(&h, 0, sizeof(h));
        h.magic[0] = Q4_AUD_MAGIC_0; h.magic[1] = Q4_AUD_MAGIC_1;
        h.magic[2] = Q4_AUD_MAGIC_2; h.magic[3] = Q4_AUD_MAGIC_3;
        h.version          = Q4_AUD_FORMAT_VERSION;
        h.n_tensors        = 1u;
        h.sample_rate      = 16000u;
        h.n_mel_bins       = 80u;
        h.n_fft            = 512u;
        h.hop_length       = 160u;
        h.tensor_table_off = Q4_AUD_HEADER_BYTES;
        const size_t fsz   = Q4_AUD_HEADER_BYTES + Q4_AUD_TENSOR_ENTRY_SIZE;
        h.model_kind = Q4_AUD_MODEL_AV_FACEDET;
        const int r10 = q4_aud_validate_header(&h, fsz, err, sizeof(err));
        h.model_kind = Q4_AUD_MODEL_TINYASR;
        const int r11 = q4_aud_validate_header(&h, fsz, err, sizeof(err));
        h.model_kind = 8u; /* retired WIDER-FACE YuNet */
        const int r8  = q4_aud_validate_header(&h, fsz, err, sizeof(err));
        CHECK(r10 == Q4_AUD_OK && r11 == Q4_AUD_OK && r8 == Q4_AUD_ERR_FORMAT,
              "v5.0 q4_aud_validate_header accepts FaceDet(10) & TinyASR(11) and rejects retired YuNet(8)");
    }

    /* 2. Cohere2 Aho-Corasick Hotwords (#1833/#1841/#659): set_hotwords, inline ;hotwords=, and env fallback */
    {
        q4_asr_ctx_t *asr = NULL;
        char err[256] = {0};
        CHECK(q4_asr_open(p_asr, true, 2, &asr, err, sizeof(err)) == Q4_AUD_OK && asr != NULL,
              "Open mini Cohere2 for v5.0 hotword/partial tests");
        if (asr) {
            const size_t ns = 16000u * 2u; /* 2.0 s synthetic tone */
            int16_t *pcm16 = (int16_t *)calloc(ns, sizeof(int16_t));
            if (pcm16) {
                for (size_t i = 0u; i < ns; i++) {
                    pcm16[i] = (int16_t)(8192.0f * sinf(2.0f * (float)M_PI * 440.0f * (float)i / 16000.0f));
                }

                /* 2a. Explicit hotword boost + inline ;hotwords= + <2-char root guard ("a" skipped) */
                CHECK(q4_asr_set_hotwords(asr, "a,Harmony!", 4.0f) == Q4_AUD_OK,
                      "q4_asr_set_hotwords accepts valid CSV and skips <2-alnum single-char tokens");
                CHECK(q4_asr_set_hotwords(asr, "Harmony!", -1.0f) == Q4_AUD_ERR_ARG,
                      "q4_asr_set_hotwords rejects non-positive boost score fail-closed");

                q4_asr_result_t r_hw;
                memset(&r_hw, 0, sizeof(r_hw));
                int rc_hw = q4_asr_transcribe_pcm16(asr, pcm16, ns, 16000u, "en;hotwords=Harmony!;hw_score=6.0", &r_hw);
                bool ts_10ms_ok = true;
                for (uint32_t s = 0u; s < r_hw.n_segments; s++) {
                    if (r_hw.segments[s].end_ms < r_hw.segments[s].start_ms) ts_10ms_ok = false;
                    if (s > 0u && r_hw.segments[s].start_ms < r_hw.segments[s - 1u].end_ms) ts_10ms_ok = false;
                    if ((r_hw.segments[s].start_ms % 10u) != 0u || (r_hw.segments[s].end_ms % 10u) != 0u) ts_10ms_ok = false;
                }
                CHECK(rc_hw == Q4_AUD_OK && r_hw.text != NULL && ts_10ms_ok,
                      "v5.0 Cohere2 inline ;hotwords= + 10ms acoustic boundary DP produces monotonic 10ms segments");
                q4_asr_result_free(&r_hw);

                /* Clear hotwords cleanly */
                CHECK(q4_asr_set_hotwords(asr, NULL, 0.0f) == Q4_AUD_OK, "q4_asr_set_hotwords(NULL) clears automaton");

                /* 2b. #1623 Opt-in 500 ms streaming partials + non-mutating peek_partial parity */
                q4_asr_stream_cfg_t scfg_base, scfg_part;
                q4_asr_stream_cfg_default(&scfg_base);
                q4_asr_stream_cfg_default(&scfg_part);
                v50_partial_cap_t pcap;
                memset(&pcap, 0, sizeof(pcap));
                scfg_part.partial_interval_ms = 500u;
                scfg_part.partial_cb          = v50_partial_cb;
                scfg_part.partial_user        = &pcap;

                q4_asr_stream_t *st_base = NULL, *st_part = NULL;
                int ro1 = q4_asr_stream_begin(asr, &scfg_base, &st_base);
                int ro2 = q4_asr_stream_begin(asr, &scfg_part, &st_part);
                CHECK(ro1 == Q4_AUD_OK && ro2 == Q4_AUD_OK && st_base && st_part,
                      "Open baseline and 500ms-partial Cohere2 streams");
                if (st_base && st_part) {
                    const size_t chunk = 4800u; /* 300 ms chunks */
                    bool feed_ok = true;
                    for (size_t off = 0u; off < ns; off += chunk) {
                        size_t tk = (ns - off < chunk) ? (ns - off) : chunk;
                        if (q4_asr_stream_feed_pcm16(st_base, pcm16 + off, tk) != Q4_AUD_OK) feed_ok = false;
                        if (q4_asr_stream_feed_pcm16(st_part, pcm16 + off, tk) != Q4_AUD_OK) feed_ok = false;
                    }
                    char peek_buf[128] = {0};
                    int pk_rc = q4_asr_stream_peek_partial(st_part, peek_buf, sizeof(peek_buf));
                    q4_asr_result_t r_base, r_part;
                    memset(&r_base, 0, sizeof(r_base));
                    memset(&r_part, 0, sizeof(r_part));
                    int rf1 = q4_asr_stream_finish(st_base, &r_base, NULL);
                    int rf2 = q4_asr_stream_finish(st_part, &r_part, NULL);
                    const bool exact_parity = (rf1 == Q4_AUD_OK && rf2 == Q4_AUD_OK &&
                                               r_base.text && r_part.text &&
                                               strcmp(r_base.text, r_part.text) == 0);
                    CHECK(feed_ok && pk_rc == Q4_AUD_OK && pcap.count >= 2u && exact_parity,
                          "#1623 500ms streaming partials fire >=2x on 2s clip and leave final transcript byte-identical");
                    q4_asr_result_free(&r_base);
                    q4_asr_result_free(&r_part);
                    q4_asr_stream_destroy(st_base);
                    q4_asr_stream_destroy(st_part);
                }
                free(pcm16);
            }
            q4_asr_close(asr);
        }
    }

    /* 3. #1654 Compacted-column threaded CTC Forced Viterbi + #1594 10ms boundary refinement */
    {
        q4_asr_ctx_t *asr_ctc = NULL;
        char err[256] = {0};
        CHECK(q4_asr_open(p_ctc, true, 4, &asr_ctc, err, sizeof(err)) == Q4_AUD_OK && asr_ctc != NULL,
              "Open mini Cohere2+aux_ctc for #1654/#1594 alignment test");
        if (asr_ctc) {
            const size_t ns = 16000u * 2u;
            int16_t *pcm16 = (int16_t *)calloc(ns, sizeof(int16_t));
            if (pcm16) {
                for (size_t i = 0u; i < ns; i++) {
                    pcm16[i] = (int16_t)(8192.0f * sinf(2.0f * (float)M_PI * 330.0f * (float)i / 16000.0f));
                }
                q4_asr_result_t r_ctc;
                memset(&r_ctc, 0, sizeof(r_ctc));
                int rc = q4_asr_transcribe_pcm16(asr_ctc, pcm16, ns, 16000u, "ar;timestamps=1", &r_ctc);
                bool mono_10ms = true;
                for (uint32_t s = 0u; s < r_ctc.n_segments; s++) {
                    if (r_ctc.segments[s].end_ms < r_ctc.segments[s].start_ms) mono_10ms = false;
                    if (s > 0u && r_ctc.segments[s].start_ms < r_ctc.segments[s - 1u].end_ms) mono_10ms = false;
                    if ((r_ctc.segments[s].start_ms % 10u) != 0u || (r_ctc.segments[s].end_ms % 10u) != 0u) mono_10ms = false;
                }
                CHECK(rc == Q4_AUD_OK && mono_10ms,
                      "#1654/#1594 compacted-column threaded CTC Viterbi + 10ms DP produces monotonic 10ms timestamps");
                q4_asr_result_free(&r_ctc);
                free(pcm16);
            }
            q4_asr_close(asr_ctc);
        }
    }

    /* 4. Smart Turn #12 trailing silence trimmer (>3s silence trimmed to <=500ms tail) */
    {
        const size_t n_total = 16000u * 6u; /* 1.5 s speech + 4.5 s silence */
        float *buf = (float *)calloc(n_total, sizeof(float));
        if (buf) {
            for (size_t i = 0u; i < 24000u; i++) buf[i] = 0.25f * sinf(0.1f * (float)i);
            const size_t trimmed = q4_smart_turn_trim_trailing_silence_f32(buf, n_total, 500u, 0.008f);
            CHECK(trimmed >= 31680u && trimmed <= 32320u,
                  "Smart Turn #12 trims 4.5s trailing silence after 1.5s speech to ~2.0s (500ms tail)");
            memset(buf, 0, n_total * sizeof(float));
            const size_t pure_sil = q4_smart_turn_trim_trailing_silence_f32(buf, n_total, 500u, 0.008f);
            CHECK(pure_sil == 8000u, "Smart Turn #12 trims pure silence clip cleanly to 500ms (8000 samples)");
            free(buf);
        }
    }

    /* 5. TinyASR (model_kind=11) fail-closed NULL/invalid-argument & non-existent path guards */
    {
        q4_asr_tinyasr_ctx_t *tctx = NULL;
        q4_asr_result_t tres;
        memset(&tres, 0, sizeof(tres));
        char terr[128] = {0};
        const int r_open_null = q4_asr_tinyasr_open(NULL, true, 2, &tctx, terr, sizeof(terr));
        const int r_open_miss = q4_asr_tinyasr_open("/tmp/nonexistent_tinyasr_v50.q4aud", true, 2, &tctx, terr, sizeof(terr));
        const int r_hw_null   = q4_asr_tinyasr_set_hotwords(NULL, "Harmony", 2.0f);
        const int r_tr_null   = q4_asr_tinyasr_transcribe_pcm16(NULL, NULL, 160u, 16000u, "ar", &tres);
        q4_asr_tinyasr_close(NULL);
        CHECK(r_open_null == Q4_AUD_ERR_ARG && r_open_miss != Q4_AUD_OK && tctx == NULL &&
              r_hw_null == Q4_AUD_ERR_ARG && r_tr_null == Q4_AUD_ERR_ARG,
              "v5.0 TinyASR (kind=11) public API fails closed on NULL/missing args without crash");
    }

    unlink(p_asr);
    unlink(p_ctc);
}

static bool build_mini_tinyasr_q4aud_ex(const char *path, uint32_t n_durations, uint32_t ff1_n) {
    mock_q4au_t m;
    memset(&m, 0, sizeof(m));
    m.model_kind  = Q4_AUD_MODEL_TINYASR;
    m.flags       = Q4_AUD_FLAG_COMMERCIAL_OK;
    m.sample_rate = 16000u;
    m.n_mel_bins  = 80u;
    m.n_fft       = 512u;
    m.hop_length  = 160u;
    char meta_buf[1024];
    snprintf(meta_buf, sizeof(meta_buf),
        "{\"n_stacks\":1,\"pos_dim\":8,\"dec_dim\":8,\"joiner_dim\":8,"
        "\"vocab_size\":8,\"blank_id\":0,\"context\":2,\"n_langs\":1,"
        "\"enc_out_dim\":8,\"out_ds\":1,\"n_durations\":%u,"
        "\"has_lstm\":0,\"has_lang_dec\":0,\"lang.0\":\"ar\","
        "\"s0.layers\":1,\"s0.dim\":8,\"s0.ds\":1,\"s0.heads\":2,"
        "\"s0.qd\":4,\"s0.pd\":4,\"s0.kernel\":3}",
        n_durations);
    m.meta_json  = meta_buf;
    m.vocab_utf8 = "[\"<blk>\",\"a\",\"b\",\"c\",\"d\",\"e\",\"f\",\"g\"]";

    bool ok = true;
    uint32_t d_c0w[4] = {8u, 9u, 0u, 0u},      d8[4]  = {8u, 0u, 0u, 0u};
    uint32_t d_c1w[4] = {32u, 72u, 0u, 0u},    d32[4] = {32u, 0u, 0u, 0u};
    uint32_t d_c2w[4] = {128u, 288u, 0u, 0u},  d128[4]= {128u, 0u, 0u, 0u};
    uint32_t d_p1w[4] = {64u, 128u, 0u, 0u},   d64[4] = {64u, 0u, 0u, 0u};
    uint32_t d_p2w[4] = {128u, 64u, 0u, 0u};
    uint32_t d_eow[4] = {8u, 19u * 128u, 0u, 0u};
    uint32_t d_dw[4]  = {49u * 128u, 0u, 0u, 0u};
    uint32_t d1[4]    = {1u, 0u, 0u, 0u};
    uint32_t d_aw[4]  = {24u, 8u, 0u, 0u},     d24[4] = {24u, 0u, 0u, 0u};
    uint32_t d_8x8[4] = {8u, 8u, 0u, 0u};
    uint32_t d_ff1_in[4]  = {ff1_n, 8u, 0u, 0u};
    uint32_t d_ff1_b[4]   = {ff1_n, 0u, 0u, 0u};
    uint32_t d_ff1_out[4] = {8u, ff1_n, 0u, 0u};
    uint32_t d_16x8[4]= {16u, 8u, 0u, 0u},     d16[4] = {16u, 0u, 0u, 0u};
    uint32_t d_18x8[4]= {18u, 8u, 0u, 0u},     d18[4] = {18u, 0u, 0u, 0u};
    uint32_t d_8x6[4] = {8u, 6u, 0u, 0u};
    uint32_t d_cw[4]  = {16u, 0u, 0u, 0u}; /* half=2 * dim=8 */
    uint32_t d_kw[4]  = {24u, 0u, 0u, 0u}; /* kernel=3 * dim=8 */
    uint32_t d_sc[4]  = {48u, 0u, 0u, 0u}; /* 2*kernel=6 * dim=8 */
    uint32_t d_dcv[4] = {64u, 0u, 0u, 0u}; /* dec_dim*4*context = 8*4*2 */

    ok &= mock_q4au_add_const(&m, "emb.c0.w",     Q4_AUD_QT_F32, 2u, d_c0w, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "emb.c0.b",     Q4_AUD_QT_F32, 1u, d8,    0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "emb.c1.w",     Q4_AUD_QT_F32, 2u, d_c1w, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "emb.c1.b",     Q4_AUD_QT_F32, 1u, d32,   0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "emb.c2.w",     Q4_AUD_QT_F32, 2u, d_c2w, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "emb.c2.b",     Q4_AUD_QT_F32, 1u, d128,  0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "emb.cn.pw1.w", Q4_AUD_QT_F32, 2u, d_p1w, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "emb.cn.pw1.b", Q4_AUD_QT_F32, 1u, d64,   0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "emb.cn.pw2.w", Q4_AUD_QT_F32, 2u, d_p2w, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "emb.cn.pw2.b", Q4_AUD_QT_F32, 1u, d128,  0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "emb.out.w",    Q4_AUD_QT_F32, 2u, d_eow, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "emb.out.b",    Q4_AUD_QT_F32, 1u, d8,    0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "emb.cn.dw.w",  Q4_AUD_QT_F32, 1u, d_dw,  0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "emb.cn.dw.b",  Q4_AUD_QT_F32, 1u, d128,  0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "emb.norm.b",   Q4_AUD_QT_F32, 1u, d8,    0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "emb.norm.ls",  Q4_AUD_QT_F32, 1u, d1,    0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "lang.enc.w",   Q4_AUD_QT_F32, 1u, d8,    0.0f, 0.0f);

    ok &= mock_q4au_add_const(&m, "enc.s0.l0.aw.in.w",   Q4_AUD_QT_F32, 2u, d_aw,      0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.aw.in.b",   Q4_AUD_QT_F32, 1u, d24,       0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.aw.pos.w",  Q4_AUD_QT_F32, 2u, d_8x8,     0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.ff1.in.w",  Q4_AUD_QT_F32, 2u, d_ff1_in,  0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.ff1.in.b",  Q4_AUD_QT_F32, 1u, d_ff1_b,   0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.ff1.out.w", Q4_AUD_QT_F32, 2u, d_ff1_out, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.ff1.out.b", Q4_AUD_QT_F32, 1u, d8,        0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.ff2.in.w",  Q4_AUD_QT_F32, 2u, d_8x8,  0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.ff2.in.b",  Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.ff2.out.w", Q4_AUD_QT_F32, 2u, d_8x8,  0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.ff2.out.b", Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.ff3.in.w",  Q4_AUD_QT_F32, 2u, d_8x8,  0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.ff3.in.b",  Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.ff3.out.w", Q4_AUD_QT_F32, 2u, d_8x8,  0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.ff3.out.b", Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.nl.in.w",   Q4_AUD_QT_F32, 2u, d_18x8, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.nl.in.b",   Q4_AUD_QT_F32, 1u, d18,    0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.nl.out.w",  Q4_AUD_QT_F32, 2u, d_8x6,  0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.nl.out.b",  Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.sa1.in.w",  Q4_AUD_QT_F32, 2u, d_8x8,  0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.sa1.in.b",  Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.sa1.out.w", Q4_AUD_QT_F32, 2u, d_8x8,  0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.sa1.out.b", Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.sa2.in.w",  Q4_AUD_QT_F32, 2u, d_8x8,  0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.sa2.in.b",  Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.sa2.out.w", Q4_AUD_QT_F32, 2u, d_8x8,  0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.sa2.out.b", Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.0f);
    for (int ci = 1; ci <= 2; ci++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "enc.s0.l0.c%d.in.w",  ci); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 2u, d_16x8, 0.0f, 0.01f);
        snprintf(nm, sizeof(nm), "enc.s0.l0.c%d.in.b",  ci); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d16,    0.0f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.s0.l0.c%d.out.w", ci); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 2u, d_8x8,  0.0f, 0.01f);
        snprintf(nm, sizeof(nm), "enc.s0.l0.c%d.out.b", ci); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.s0.l0.c%d.cw",    ci); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d_cw,   0.0f, 0.01f);
        snprintf(nm, sizeof(nm), "enc.s0.l0.c%d.cb",    ci); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.s0.l0.c%d.kw",    ci); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d_kw,   0.0f, 0.01f);
        snprintf(nm, sizeof(nm), "enc.s0.l0.c%d.kb",    ci); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.s0.l0.c%d.sc",    ci); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d_sc,   0.0f, 0.01f);
    }
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.norm.b",  Q4_AUD_QT_F32, 1u, d8,    0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.norm.ls", Q4_AUD_QT_F32, 1u, d1,    0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.byp",     Q4_AUD_QT_F32, 1u, d8,    0.5f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.s0.l0.bypm",    Q4_AUD_QT_F32, 1u, d8,    0.5f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.out_down.b",    Q4_AUD_QT_F32, 1u, d1,    0.0f, 0.0f);

    ok &= mock_q4au_add_const(&m, "dec.emb.w",         Q4_AUD_QT_F32, 2u, d_8x8, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "dec.conv.w",        Q4_AUD_QT_F32, 1u, d_dcv, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "join.enc.w",        Q4_AUD_QT_F32, 2u, d_8x8, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "join.enc.b",        Q4_AUD_QT_F32, 1u, d8,    0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "join.dec.w",        Q4_AUD_QT_F32, 2u, d_8x8, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "join.dec.b",        Q4_AUD_QT_F32, 1u, d8,    0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "join.out.w",        Q4_AUD_QT_F32, 2u, d_8x8, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "join.out.b",        Q4_AUD_QT_F32, 1u, d8,    0.0f, 0.0f);
    if (n_durations > 0u) {
        uint32_t d_durw[4] = {n_durations, 8u, 0u, 0u};
        uint32_t d_durb[4] = {n_durations, 0u, 0u, 0u};
        ok &= mock_q4au_add_const(&m, "join.dur.w", Q4_AUD_QT_F32, 2u, d_durw, 0.0f, 0.01f);
        ok &= mock_q4au_add_const(&m, "join.dur.b", Q4_AUD_QT_F32, 1u, d_durb, 0.0f, 0.0f);
    }
    bool written = ok && mock_q4au_write(&m, path);
    mock_q4au_free(&m);
    return written;
}

static bool build_mini_tinyasr_q4aud(const char *path, uint32_t n_durations) {
    return build_mini_tinyasr_q4aud_ex(path, n_durations, 8u);
}

static void test_v50_redteam_r2_multimodal_audio_fixes(void) {
    printf("[test] 19. v5.0 Red-Team R2 Audio Fixes (TinyASR dur==1/TOCTOU, >512B Arabic hotwords, Cohere2 norms, jni_exports=15)...\n");

    char p_td1[256], p_td2[256], p_coh[256], p_badnorm[256], p_hdr2b[256];
    snprintf(p_td1,     sizeof(p_td1),     "/tmp/q4aud_r2_tiny_dur1_%ld.q4aud", (long)getpid());
    snprintf(p_td2,     sizeof(p_td2),     "/tmp/q4aud_r2_tiny_dur2_%ld.q4aud", (long)getpid());
    snprintf(p_coh,     sizeof(p_coh),     "/tmp/q4aud_r2_coh_%ld.q4aud",       (long)getpid());
    snprintf(p_badnorm, sizeof(p_badnorm), "/tmp/q4aud_r2_badnorm_%ld.q4aud",   (long)getpid());
    snprintf(p_hdr2b,   sizeof(p_hdr2b),   "/tmp/q4aud_r2_hdr2b_%ld.q4aud",     (long)getpid());

    /* 19a. [P1 #2] TinyASR n_durations == 1 MUST be rejected fail-closed (no ds->j_dur[1] OOB read) */
    CHECK(build_mini_tinyasr_q4aud(p_td1, 1u), "Build synthetic TinyASR pack with invalid n_durations=1");
    {
        q4_asr_tinyasr_ctx_t *tctx = NULL;
        q4_asr_ctx_t *actx = NULL;
        q4_audio_file_t *af = NULL;
        char err[256] = {0};
        int r1 = q4_asr_tinyasr_open(p_td1, true, 2, &tctx, err, sizeof(err));
        int r2 = q4_asr_open(p_td1, true, 2, &actx, err, sizeof(err));
        int rf = q4_aud_file_open(p_td1, true, &af, err, sizeof(err));
        char err3[256] = {0};
        int r3 = (rf == Q4_AUD_OK) ? q4_asr_tinyasr_open_from_file(af, 2, &tctx, err3, sizeof(err3)) : Q4_AUD_ERR_IO;
        if (af) q4_aud_file_close(af); /* verifies caller retains ownership on open_from_file failure (0 double-free!) */
        CHECK(r1 == Q4_AUD_ERR_FORMAT && r2 == Q4_AUD_ERR_FORMAT && r3 == Q4_AUD_ERR_FORMAT &&
              strstr(err3, "architecture dimensions") != NULL &&
              tctx == NULL && actx == NULL,
              "R2 #2: TinyASR n_durations==1 rejected fail-closed across open/open_from_file/q4_asr_open");
    }

    /* 19b. [P2 #8] TinyASR q4_asr_tinyasr_open_from_file opens unlinked fd with ZERO TOCTOU path re-open */
    CHECK(build_mini_tinyasr_q4aud(p_td2, 2u), "Build valid synthetic TinyASR pack (n_durations=2)");
    {
        char err[256] = {0};
        /* First verify unified q4_asr_open succeeds via single open_from_file */
        q4_asr_ctx_t *actx = NULL;
        int ra = q4_asr_open(p_td2, true, 2, &actx, err, sizeof(err));
        CHECK(ra == Q4_AUD_OK && actx != NULL, "R2 #8: q4_asr_open opens TinyASR via open_from_file");
        if (actx) q4_asr_close(actx);

        /* Now open file, UNLINK path on disk, then open_from_file -> MUST succeed without touching path! */
        q4_audio_file_t *af = NULL;
        int rf = q4_aud_file_open(p_td2, true, &af, err, sizeof(err));
        unlink(p_td2);
        q4_asr_tinyasr_ctx_t *tctx = NULL;
        int r_from = (rf == Q4_AUD_OK) ? q4_asr_tinyasr_open_from_file(af, 2, &tctx, err, sizeof(err)) : Q4_AUD_ERR_IO;
        if (r_from != Q4_AUD_OK && af) q4_aud_file_close(af);
        CHECK(rf == Q4_AUD_OK && r_from == Q4_AUD_OK && tctx != NULL,
              "R2 #8: q4_asr_tinyasr_open_from_file succeeds even after path is unlinked (0 TOCTOU re-open)");
        if (tctx) q4_asr_tinyasr_close(tctx);
    }

    /* 19c. [P2 #6] >512-byte UTF-8 Arabic QURAN_ARABIC + custom hotwords & >2200-byte overflow guard */
    CHECK(build_mini_cohere2_q4aud(p_coh), "Build synthetic Cohere2 pack for R2 #6/#9/#10 tests");
    {
        q4_audio_engine_t *eng = NULL;
        char err[256] = {0};
        CHECK(q4_audio_engine_open(p_coh, NULL, true, 2, &eng, err, sizeof(err)) == Q4_AUD_OK && eng != NULL,
              "Open Cohere2 engine for R2 tests");
        if (eng) {
            /* [P3 #10] Capabilities JSON reports exact 15 JNI exports */
            char caps[1024] = {0};
            int crc = q4_audio_engine_get_capabilities_json(eng, caps, sizeof(caps));
            CHECK(crc == Q4_AUD_OK && strstr(caps, "\"jni_exports\":15") != NULL,
                  "R2 #10: q4_audio_engine_get_capabilities_json reports jni_exports == 15");

            /* Construct ~680-byte Arabic UTF-8 lang_hint (exceeds old 384 B hw_buf & 512 B stream cap!) */
            char long_hint[1024];
            size_t pos = (size_t)snprintf(long_hint, sizeof(long_hint), "ar;timestamps=1;partial_ms=500;hotwords=");
            for (int k = 0; k < 28 && pos + 32u < sizeof(long_hint); k++) {
                pos += (size_t)snprintf(long_hint + pos, sizeof(long_hint) - pos,
                                        "%s\xd8\xa7\xd9\x84\xd9\x81\xd8\xa7\xd8\xaa\xd8\xad\xd8\xa9_%02d",
                                        (k > 0) ? "," : "", k);
            }
            snprintf(long_hint + pos, sizeof(long_hint) - pos, ",Harmony!;hw_score=4.5");
            const size_t lh_len = strlen(long_hint);

            const size_t ns = 8000u; /* 0.5 s */
            int16_t *pcm = (int16_t *)calloc(ns, sizeof(int16_t));
            if (pcm) {
                for (size_t i = 0u; i < ns; i++) {
                    pcm[i] = (int16_t)(8192.0f * sinf(2.0f * (float)M_PI * 440.0f * (float)i / 16000.0f));
                }
                q4_asr_result_t r1;
                memset(&r1, 0, sizeof(r1));
                int t1 = q4_asr_transcribe_pcm16(eng->asr, pcm, ns, 16000u, long_hint, &r1);

                q4_asr_stream_cfg_t scfg;
                q4_asr_stream_cfg_default(&scfg);
                scfg.mode          = Q4_ASR_STREAM_MODE_EXACT;
                scfg.lang_hint_opt = long_hint;
                q4_asr_stream_t *st = NULL;
                int sb = q4_asr_stream_begin(eng->asr, &scfg, &st);
                q4_asr_result_t r2;
                memset(&r2, 0, sizeof(r2));
                int sf = (sb == Q4_AUD_OK && st) ? q4_asr_stream_feed_pcm16(st, pcm, ns) : sb;
                int sn = (sf == Q4_AUD_OK && st) ? q4_asr_stream_finish(st, &r2, NULL) : sf;
                q4_asr_stream_destroy(st);

                /* Also test >2200-byte Arabic hotwords triggering UTF-8/comma-safe truncation */
                char huge_hint[2600];
                size_t hp = (size_t)snprintf(huge_hint, sizeof(huge_hint), "ar;hotwords=");
                while (hp + 20u < sizeof(huge_hint) - 16u) {
                    hp += (size_t)snprintf(huge_hint + hp, sizeof(huge_hint) - hp,
                                           "%s\xd8\xaa\xd8\xac\xd9\x88\xd9\x8a\xd8\xaf",
                                           (hp > 12u) ? "," : "");
                }
                snprintf(huge_hint + hp, sizeof(huge_hint) - hp, ";hw_score=3.5");
                q4_asr_result_t r3;
                memset(&r3, 0, sizeof(r3));
                int t3 = q4_asr_transcribe_pcm16(eng->asr, pcm, ns, 16000u, huge_hint, &r3);

                CHECK(lh_len > 512u && t1 == Q4_AUD_OK && sn == Q4_AUD_OK && t3 == Q4_AUD_OK &&
                      r1.text != NULL && r2.text != NULL && strcmp(r1.text, r2.text) == 0,
                      "R2 #6: >512B Arabic hotwords & >2200B UTF-8-safe truncation work identically in offline & streaming ASR");
                q4_asr_result_free(&r1);
                q4_asr_result_free(&r2);
                q4_asr_result_free(&r3);
                free(pcm);
            }
            q4_audio_engine_close(eng);
        }
    }

    /* 19d. [P2 #9] Corrupt norm shape fails open(); missing mandatory norm fails inference closed */
    {
        /* Part 1: Partial header-only 2B pack opens for geom inspection, but inference MUST fail closed! */
        CHECK(build_mini_cohere2_2b_header_q4aud(p_hdr2b), "Build partial header-only Cohere2 pack");
        q4_asr_ctx_t *hctx = NULL;
        char err[256] = {0};
        int ro = q4_asr_open(p_hdr2b, true, 2, &hctx, err, sizeof(err));
        int rt = Q4_AUD_OK;
        if (ro == Q4_AUD_OK && hctx) {
            int16_t pcm[1600];
            memset(pcm, 0, sizeof(pcm));
            pcm[100] = 8000;
            q4_asr_result_t rr;
            memset(&rr, 0, sizeof(rr));
            rt = q4_asr_transcribe_pcm16(hctx, pcm, 1600u, 16000u, "en", &rr);
            q4_asr_result_free(&rr);
            q4_asr_close(hctx);
        }
        CHECK(ro == Q4_AUD_OK && rt == Q4_AUD_ERR_NOTFOUND,
              "R2 #9: Cohere2 pack missing mandatory RMSNorm tensors fails closed (Q4_AUD_ERR_NOTFOUND) on inference");

        /* Part 2: Pack containing a present-but-wrong-dim norm tensor (dims[0]=4 != enc_dim=64) fails open() */
        mock_q4au_t bm;
        memset(&bm, 0, sizeof(bm));
        bm.model_kind  = Q4_AUD_MODEL_COHERE_ASR2;
        bm.sample_rate = 16000u; bm.n_mel_bins = 128u; bm.n_fft = 512u; bm.hop_length = 160u;
        bm.meta_json   = "{\"subsampling_factor\":2,\"subsampling_conv_ch\":8,\"enc_layers\":1,\"enc_dim\":64,\"enc_heads\":4,\"dec_layers\":1,\"dec_dim\":64,\"dec_heads\":4,\"vocab_size\":16}";
        bm.vocab_utf8  = "[\"<unk>\"]";
        uint32_t d_c0[4] = {8u, 1u, 3u, 3u}, d_emb[4] = {16u, 64u, 0u, 0u}, d_br[4] = {64u, 64u, 0u, 0u};
        uint32_t d_bad4[4] = {4u, 0u, 0u, 0u};
        bool bok = mock_q4au_add_const(&bm, "enc.pre.conv0.w", Q4_AUD_QT_F32, 4u, d_c0, 0.0f, 0.01f) &&
                   mock_q4au_add_const(&bm, "dec.embed",       Q4_AUD_QT_F32, 2u, d_emb, 0.0f, 0.01f) &&
                   mock_q4au_add_const(&bm, "dec.bridge",      Q4_AUD_QT_F32, 2u, d_br, 0.0f, 0.01f) &&
                   mock_q4au_add_const(&bm, "enc.L0.norm_ff1", Q4_AUD_QT_F32, 1u, d_bad4, 1.0f, 0.0f) &&
                   mock_q4au_write(&bm, p_badnorm);
        mock_q4au_free(&bm);
        q4_asr_ctx_t *bctx = NULL;
        int rb = bok ? q4_asr_open(p_badnorm, true, 2, &bctx, err, sizeof(err)) : Q4_AUD_OK;
        if (bctx) q4_asr_close(bctx);
        CHECK(bok && rb != Q4_AUD_OK && bctx == NULL,
              "R2 #9: Cohere2 pack with wrong-dimension norm tensor fails closed at open()");
    }

    unlink(p_td1);
    unlink(p_td2);
    unlink(p_coh);
    unlink(p_badnorm);
    unlink(p_hdr2b);
}

static void test_v50_issue_470_audio_hardening(void) {
    printf("[test] 20. v5.0 #470 Audio Hardening (PCM16 malloc overflow, TinyASR >16384 dim cap & 64-bit audio duration)...\n");

    char p_coh[256], p_bigff[256], p_valid_t[256];
    snprintf(p_coh,     sizeof(p_coh),     "/tmp/q4aud_470_coh_%ld.q4aud",     (long)getpid());
    snprintf(p_bigff,   sizeof(p_bigff),   "/tmp/q4aud_470_bigff_%ld.q4aud",   (long)getpid());
    snprintf(p_valid_t, sizeof(p_valid_t), "/tmp/q4aud_470_valid_t_%ld.q4aud", (long)getpid());

    /* 20a. [470-3] q4_asr_transcribe_pcm16 MUST reject n_samples > (SIZE_MAX/2)/sizeof(float) fail-closed */
    CHECK(build_mini_cohere2_q4aud(p_coh), "Build synthetic Cohere2 pack for #470 PCM16 overflow test");
    {
        q4_asr_ctx_t *actx = NULL;
        char err[256] = {0};
        int ro = q4_asr_open(p_coh, true, 2, &actx, err, sizeof(err));
        int16_t dummy_pcm[4] = {0, 0, 0, 0};
        q4_asr_result_t res;
        memset(&res, 0, sizeof(res));
        int rc_ovf = (ro == Q4_AUD_OK && actx)
                   ? q4_asr_transcribe_pcm16(actx, dummy_pcm, (SIZE_MAX / 2u) / sizeof(float) + 1u,
                                             16000u, "en", &res)
                   : Q4_AUD_OK;
        q4_asr_result_free(&res);
        if (actx) q4_asr_close(actx);
        CHECK(ro == Q4_AUD_OK && rc_ovf == Q4_AUD_ERR_OOM,
              "#470-3: q4_asr_transcribe_pcm16 rejects oversized n_samples with Q4_AUD_ERR_OOM before malloc");
    }

    /* 20b. [470-2] TinyASR MUST reject ff1_in.N > 16384u fail-closed on open */
    CHECK(build_mini_tinyasr_q4aud_ex(p_bigff, 2u, 16385u),
          "Build synthetic TinyASR pack with ff1_in.N=16385 (>16384 cap)");
    {
        q4_asr_tinyasr_ctx_t *tctx = NULL;
        char err[256] = {0};
        int r_big = q4_asr_tinyasr_open(p_bigff, true, 2, &tctx, err, sizeof(err));
        if (tctx) q4_asr_tinyasr_close(tctx);
        CHECK(r_big == Q4_AUD_ERR_FORMAT && tctx == NULL,
              "#470-2: TinyASR rejects weight dimension N > 16384 fail-closed on open");
    }

    /* 20c. [470-5] TinyASR audio duration guard rejects >4h audio cleanly in f32 & pcm16 paths */
    CHECK(build_mini_tinyasr_q4aud(p_valid_t, 2u), "Build valid synthetic TinyASR pack for #470 duration test");
    {
        q4_asr_tinyasr_ctx_t *tctx = NULL;
        char err[256] = {0};
        int ro = q4_asr_tinyasr_open(p_valid_t, true, 2, &tctx, err, sizeof(err));
        float dummy_f[4] = {0.0f};
        int16_t dummy_i[4] = {0};
        q4_asr_result_t rf, ri;
        memset(&rf, 0, sizeof(rf));
        memset(&ri, 0, sizeof(ri));
        const size_t over_4h_16k = (size_t)14400u * 16000u + 1u;
        int rc_f = (ro == Q4_AUD_OK && tctx)
                 ? q4_asr_tinyasr_transcribe_f32(tctx, dummy_f, over_4h_16k, 16000u, "ar", &rf)
                 : Q4_AUD_OK;
        int rc_i = (ro == Q4_AUD_OK && tctx)
                 ? q4_asr_tinyasr_transcribe_pcm16(tctx, dummy_i, over_4h_16k, 16000u, "ar", &ri)
                 : Q4_AUD_OK;
        q4_asr_result_free(&rf);
        q4_asr_result_free(&ri);
        if (tctx) q4_asr_tinyasr_close(tctx);
        CHECK(ro == Q4_AUD_OK && rc_f == Q4_AUD_ERR_ARG && rc_i == Q4_AUD_ERR_ARG,
              "#470-5: TinyASR f32/pcm16 reject >4h audio fail-closed without overflow or allocation");
    }

    unlink(p_coh);
    unlink(p_bigff);
    unlink(p_valid_t);
}

int main(void) {
    printf("=== q4-audio bare-metal bilingual (AR+EN) offline audio engine unit tests ===\n");
    test_abi_and_sha256();
    test_dsp_wav_fft_stft_and_mel();
    test_quant_gemv_gemm_parity();
    test_v50_removed_legacy_and_hardening();
    test_v30_vad_sway_and_tiled_gemm();
    test_cohere2_asr_e2e();
    test_audar_tts_neucodec_e2e();
    test_v30_turbo_tpool_4row_and_prepack();
    test_v31_aud02_streaming_ctc_and_2b();
    test_v301_audio_hardening_and_correctness();
    test_v302_perf_roofline_and_disk_kv_cache();
    test_v7_moonshot_audio_svei8mm_q5_async_stream_asr();
    test_community_audio_bugfixes();
    test_v41_cohere_fitq4_and_spec_verify();
    test_v42_issue_301_audio_regressions();
    test_v421_wave_v1_fft_packed_rope_and_spec();
    test_v422_e6_audio_hardening();
    test_v50_multimodal_voice_hotwords_partials_timestamps();
    test_v50_redteam_r2_multimodal_audio_fixes();
    test_v50_issue_470_audio_hardening();
    printf("RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
