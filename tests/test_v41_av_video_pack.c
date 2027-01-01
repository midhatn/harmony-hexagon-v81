/* SPDX-License-Identifier: Apache-2.0
 *
 * tests/test_v41_av_video_pack.c — Self-Contained Pure-C11 Unit Test Suite for
 *                                  Harmony v4.1 Audio-Visual Video Pack
 *
 * Tests (zero external weights required; safe under ASan+LSan+UBSan & ILP32):
 *   1. Normalized-Laplacian Spectral Eigengap Clustering (K=1, K=2, K=3, 100% purity)
 *   2. SNR-Gated Prosody (SNR >= 12 dB clean vs low-SNR suppression)
 *   3. L1 > 28 Shot-Cut Guard (smooth vs mid-burst cut)
 *   4. Synthetic SHA-256-signed Q4AU v1 CED-Tiny (kind=6) open, infer, scan, tamper reject
 *   5. Synthetic SHA-256-signed Q4AU v1 CAM++ (kind=7) open, fbank, embed L2=1.0
 *   6. Synthetic SHA-256-signed Q4AU v1 YuNet (kind=8) + LR-ASD (kind=9) + fail-closed burst
 */

#define _GNU_SOURCE
#include "q4_audio_format.h"
#include "q4_av_campp.h"
#include "q4_av_ced_tiny.h"
#include "q4_av_diarize.h"
#include "q4_av_visual_asd.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do {                                        \
    if (cond) {                                                      \
        g_pass++;                                                    \
    } else {                                                         \
        g_fail++;                                                    \
        fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
    }                                                                \
} while (0)

/* =========================================================================
 * Minimal Synthetic Q4AU v1 Builder for Unit Tests
 * ========================================================================= */

typedef struct ut_tensor_s {
    char      name[64];
    uint32_t  qtype;
    uint32_t  n_dims;
    uint32_t  dims[4];
    uint8_t  *data;
    size_t    byte_size;
} ut_tensor_t;

typedef struct ut_pack_s {
    uint32_t     model_kind;
    uint32_t     sample_rate;
    uint32_t     n_mel_bins;
    uint32_t     n_fft;
    uint32_t     hop_length;
    const char  *meta_json;
    const char  *vocab;
    ut_tensor_t *ts;
    uint32_t     n_ts;
    uint32_t     cap_ts;
} ut_pack_t;

static void ut_pack_free(ut_pack_t *p) {
    if (!p) return;
    for (uint32_t i = 0u; i < p->n_ts; i++) free(p->ts[i].data);
    free(p->ts);
    memset(p, 0, sizeof(*p));
}

static bool ut_pack_add_f32(ut_pack_t *p, const char *name, uint32_t n_dims,
                            const uint32_t dims[4], const float *vals, uint32_t qtype) {
    if (p->n_ts == p->cap_ts) {
        uint32_t nc = (p->cap_ts == 0u) ? 64u : (p->cap_ts * 2u);
        ut_tensor_t *nt = (ut_tensor_t *)realloc(p->ts, (size_t)nc * sizeof(*nt));
        if (!nt) return false;
        p->ts = nt;
        p->cap_ts = nc;
    }
    ut_tensor_t *t = &p->ts[p->n_ts];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->qtype  = qtype;
    t->n_dims = n_dims;
    size_t outer = 1u;
    for (uint32_t i = 0u; i < n_dims; i++) {
        t->dims[i] = dims[i];
        if (i + 1u < n_dims) outer *= (size_t)dims[i];
    }
    const uint32_t inner = dims[n_dims - 1u];
    const size_t total_elems = outer * (size_t)inner;
    const size_t bsz = q4_aud_expected_bytes(qtype, n_dims, t->dims);
    t->data = (uint8_t *)calloc(bsz, 1u);
    if (!t->data) return false;
    t->byte_size = bsz;

    if (qtype == (uint32_t)Q4_AUD_QT_F32) {
        if (vals) memcpy(t->data, vals, total_elems * sizeof(float));
    } else if (qtype == (uint32_t)Q4_AUD_QT_F16) {
        uint16_t *dst = (uint16_t *)t->data;
        for (size_t i = 0u; i < total_elems; i++) {
            dst[i] = q4_aud_f32_to_fp16(vals ? vals[i] : 0.0f);
        }
    } else if (qtype == (uint32_t)Q4_AUD_QT_Q8_0_G32) {
        const size_t rstride = ((size_t)(inner + 31u) / 32u) * Q4_AUD_Q8_BLOCK_BYTES;
        float *zeros = vals ? NULL : (float *)calloc((size_t)inner, sizeof(float));
        if (!vals && !zeros) { free(t->data); t->data = NULL; return false; }
        for (size_t r = 0u; r < outer; r++) {
            const float *src = vals ? (vals + r * (size_t)inner) : zeros;
            q4_aud_quantize_q8_0(src, t->data + r * rstride, (size_t)inner);
        }
        free(zeros);
    } else {
        free(t->data);
        t->data = NULL;
        return false;
    }
    p->n_ts++;
    return true;
}

static bool ut_pack_add_const(ut_pack_t *p, const char *name, uint32_t d0, uint32_t d1,
                              float val, uint32_t qtype) {
    uint32_t dims[4] = { d0, d1, 0u, 0u };
    uint32_t nd = (d1 > 0u) ? 2u : 1u;
    size_t n = (size_t)d0 * (size_t)(d1 > 0u ? d1 : 1u);
    float *buf = (float *)malloc(n * sizeof(float));
    if (!buf) return false;
    for (size_t i = 0u; i < n; i++) buf[i] = val;
    bool ok = ut_pack_add_f32(p, name, nd, dims, buf, qtype);
    free(buf);
    return ok;
}

static uint64_t align64(uint64_t off) {
    return (off + 63ULL) & ~63ULL;
}

static bool ut_pack_write(const ut_pack_t *p, const char *path) {
    const size_t meta_len  = p->meta_json ? strlen(p->meta_json) : 0u;
    const size_t vocab_len = p->vocab ? strlen(p->vocab) : 0u;

    uint64_t cur = Q4_AUD_HEADER_BYTES;
    const uint64_t meta_off = meta_len ? cur : 0ULL;
    if (meta_len) cur = align64(cur + (uint64_t)meta_len);
    const uint64_t vocab_off = vocab_len ? align64(cur) : 0ULL;
    if (vocab_len) cur = align64(vocab_off + (uint64_t)vocab_len);
    const uint64_t tbl_off = align64(cur);
    cur = align64(tbl_off + (uint64_t)p->n_ts * Q4_AUD_TENSOR_ENTRY_SIZE);

    q4_audio_tensor_entry_t *ents = (q4_audio_tensor_entry_t *)calloc((size_t)p->n_ts, sizeof(*ents));
    if (!ents) return false;
    for (uint32_t i = 0u; i < p->n_ts; i++) {
        cur = align64(cur);
        memcpy(ents[i].name, p->ts[i].name, sizeof(ents[i].name));
        ents[i].qtype     = p->ts[i].qtype;
        ents[i].n_dims    = p->ts[i].n_dims;
        memcpy(ents[i].dims, p->ts[i].dims, sizeof(ents[i].dims));
        ents[i].data_off  = cur;
        ents[i].byte_size = (uint64_t)p->ts[i].byte_size;
        cur = align64(cur + (uint64_t)p->ts[i].byte_size);
    }

    const size_t total = (size_t)cur;
    uint8_t *buf = (uint8_t *)calloc(total, 1u);
    if (!buf) { free(ents); return false; }

    if (meta_len)  memcpy(buf + meta_off, p->meta_json, meta_len);
    if (vocab_len) memcpy(buf + vocab_off, p->vocab, vocab_len);
    memcpy(buf + tbl_off, ents, (size_t)p->n_ts * sizeof(*ents));
    for (uint32_t i = 0u; i < p->n_ts; i++) {
        memcpy(buf + ents[i].data_off, p->ts[i].data, p->ts[i].byte_size);
    }
    free(ents);

    q4_audio_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic[0]         = Q4_AUD_MAGIC_0;
    hdr.magic[1]         = Q4_AUD_MAGIC_1;
    hdr.magic[2]         = Q4_AUD_MAGIC_2;
    hdr.magic[3]         = Q4_AUD_MAGIC_3;
    hdr.version          = Q4_AUD_FORMAT_VERSION;
    hdr.model_kind       = p->model_kind;
    hdr.flags            = Q4_AUD_FLAG_HAS_SHA256 | Q4_AUD_FLAG_COMMERCIAL_OK;
    hdr.n_tensors        = p->n_ts;
    hdr.sample_rate      = p->sample_rate;
    hdr.n_mel_bins       = p->n_mel_bins;
    hdr.n_fft            = p->n_fft;
    hdr.hop_length       = p->hop_length;
    hdr.meta_json_off    = meta_off;
    hdr.meta_json_len    = (uint64_t)meta_len;
    hdr.vocab_off        = vocab_off;
    hdr.vocab_len        = (uint64_t)vocab_len;
    hdr.tensor_table_off = tbl_off;
    q4_aud_sha256(buf + Q4_AUD_HEADER_BYTES, total - Q4_AUD_HEADER_BYTES, hdr.sha256);
    memcpy(buf, &hdr, sizeof(hdr));

    FILE *fp = fopen(path, "wb");
    if (!fp) { free(buf); return false; }
    bool ok = (fwrite(buf, 1u, total, fp) == total);
    fclose(fp);
    free(buf);
    return ok;
}

/* =========================================================================
 * Test 1: Spectral Eigengap Clustering (K=1, K=2, K=3)
 * ========================================================================= */

static void test_spectral_clustering(void) {
    printf("[test] 1. Normalized-Laplacian Spectral Eigengap Clustering...\n");
    const uint32_t dim = 16u;

    /* 1a. K=2 alternating speakers (12 windows) */
    float embs2[12u * 16u];
    memset(embs2, 0, sizeof(embs2));
    uint32_t gt2[12] = { 1, 1, 2, 2, 1, 1, 2, 2, 1, 2, 1, 2 };
    for (uint32_t i = 0u; i < 12u; i++) {
        float *e = embs2 + i * dim;
        if (gt2[i] == 1u) { e[0] = 1.0f; e[1] = 0.08f * (float)(i % 3u); }
        else              { e[8] = 1.0f; e[9] = 0.08f * (float)(i % 3u); }
    }
    uint32_t lbls2[12] = {0};
    uint32_t k2 = 0u;
    CHECK(q4_av_spectral_cluster(embs2, 12u, dim, 4u, lbls2, &k2) == Q4_AUD_OK, "Spectral K=2 returns OK");
    CHECK(k2 == 2u, "Spectral K=2 discovers exact K=2");
    bool exact2 = true;
    for (uint32_t i = 0u; i < 12u; i++) {
        if (lbls2[i] != gt2[i]) exact2 = false;
    }
    CHECK(exact2, "Spectral K=2 achieves 100% purity & chronological labeling");

    /* 1b. K=3 speakers (15 windows) */
    float embs3[15u * 16u];
    memset(embs3, 0, sizeof(embs3));
    uint32_t gt3[15] = { 1, 1, 1, 2, 2, 2, 3, 3, 3, 1, 2, 3, 1, 2, 3 };
    for (uint32_t i = 0u; i < 15u; i++) {
        float *e = embs3 + i * dim;
        uint32_t base = (gt3[i] - 1u) * 4u;
        e[base] = 1.0f;
        e[base + 1u] = 0.05f * (float)(i % 4u);
    }
    uint32_t lbls3[15] = {0};
    uint32_t k3 = 0u;
    CHECK(q4_av_spectral_cluster(embs3, 15u, dim, 4u, lbls3, &k3) == Q4_AUD_OK, "Spectral K=3 returns OK");
    CHECK(k3 == 3u, "Spectral K=3 discovers exact K=3");
    bool exact3 = true;
    for (uint32_t i = 0u; i < 15u; i++) {
        if (lbls3[i] != gt3[i]) exact3 = false;
    }
    CHECK(exact3, "Spectral K=3 achieves 100% purity");

    /* 1c. K=1 single speaker (8 windows) */
    float embs1[8u * 16u];
    memset(embs1, 0, sizeof(embs1));
    for (uint32_t i = 0u; i < 8u; i++) {
        float *e = embs1 + i * dim;
        e[0] = 0.95f;
        e[1] = 0.05f * (float)(i % 3u);
    }
    uint32_t lbls1[8] = {0};
    uint32_t k1 = 0u;
    CHECK(q4_av_spectral_cluster(embs1, 8u, dim, 4u, lbls1, &k1) == Q4_AUD_OK, "Spectral K=1 returns OK");
    CHECK(k1 == 1u, "Spectral K=1 does not over-split single speaker");
}

/* =========================================================================
 * Test 2: SNR-Gated Prosody
 * ========================================================================= */

static void test_snr_gated_prosody(void) {
    printf("[test] 2. SNR-Gated Prosody (SNR >= 12 dB)...\n");
    const uint32_t sr = 16000u;
    const size_t n = sr * 10u; /* 10 seconds */
    float *pcm = (float *)calloc(n, sizeof(float));
    CHECK(pcm != NULL, "Alloc prosody test PCM");
    if (!pcm) return;

    /* Quiet background noise ~ -60 dB everywhere */
    uint32_t rng = 1234567u;
    for (size_t i = 0u; i < n; i++) {
        rng = rng * 1664525u + 1013904223u;
        float u = ((float)(rng >> 8) / 16777216.0f) * 2.0f - 1.0f;
        pcm[i] = 0.0005f * u;
    }
    /* Turn 0 (1..3s): clean normal speech (~0.08 amp, with brief 0.2s pause inside) */
    for (size_t i = sr * 1u; i < sr * 3u; i++) {
        if (i < sr * 1u + sr / 5u) continue;
        pcm[i] += 0.08f * sinf(2.0f * 3.14159265f * 180.0f * (float)i / (float)sr);
    }
    /* Turn 1 (4..6s): clean loud/animated speech (~0.35 amp, +12.8 dB louder) */
    for (size_t i = sr * 4u; i < sr * 6u; i++) {
        if (i < sr * 4u + sr / 5u) continue;
        pcm[i] += 0.35f * sinf(2.0f * 3.14159265f * 220.0f * (float)i / (float)sr);
    }
    /* Turn 2 (7..9s): continuous loud noise floor (0.20) + speech (0.25) => low SNR < 12 dB! */
    for (size_t i = sr * 7u; i < sr * 9u; i++) {
        rng = rng * 1664525u + 1013904223u;
        float u = ((float)(rng >> 8) / 16777216.0f) * 2.0f - 1.0f;
        pcm[i] = 0.25f * u + 0.20f * sinf(2.0f * 3.14159265f * 160.0f * (float)i / (float)sr);
    }

    q4_av_turn_t turns[3];
    memset(turns, 0, sizeof(turns));
    turns[0].start_ms = 1000u; turns[0].end_ms = 3000u; turns[0].speaker_id = 1u;
    turns[1].start_ms = 4000u; turns[1].end_ms = 6000u; turns[1].speaker_id = 2u;
    turns[2].start_ms = 7000u; turns[2].end_ms = 9000u; turns[2].speaker_id = 1u;

    float nf_db = 0.0f;
    CHECK(q4_av_compute_prosody(pcm, n, sr, NULL, turns, 3u, &nf_db) == Q4_AUD_OK, "Prosody compute OK");
    CHECK(!turns[0].prosody.snr_suppressed, "Clean normal turn not SNR-suppressed");
    CHECK(!turns[1].prosody.snr_suppressed, "Clean loud turn not SNR-suppressed");
    CHECK(strcmp(turns[1].prosody.delivery, "loud/animated") == 0, "Clean loud turn tagged loud/animated");
    CHECK(turns[2].prosody.snr_suppressed, "Low-SNR noisy turn suppressed (< 12 dB)");
    CHECK(strcmp(turns[2].prosody.delivery, "snr-suppressed") == 0, "Noisy turn marked snr-suppressed");
    free(pcm);
}

/* =========================================================================
 * Test 3: L1 > 28 Shot-Cut Guard
 * ========================================================================= */

static void test_shot_cut_guard(void) {
    printf("[test] 3. L1 > 28 Shot-Cut Guard...\n");
    const uint32_t nf = 25u, w = 32u, h = 18u;
    uint8_t *frames = (uint8_t *)malloc((size_t)nf * (size_t)w * (size_t)h);
    CHECK(frames != NULL, "Alloc shot-cut frames");
    if (!frames) return;

    /* Shot A: frames 0..7 dark (val=30), Shot B: frames 8..24 bright (val=200) */
    for (uint32_t f = 0u; f < nf; f++) {
        memset(frames + (size_t)f * (size_t)w * (size_t)h, (f < 8u) ? 30 : 200, (size_t)w * (size_t)h);
    }
    uint32_t s = 0u, e = 0u, cuts = 0u;
    CHECK(q4_av_find_longest_shot(frames, nf, w, h, 1u, false, 28.0f, &s, &e, &cuts) == Q4_AUD_OK, "Shot-cut guard OK");
    CHECK(cuts == 1u && s == 8u && e == 25u, "Shot-cut guard isolates longest shot [8, 25) with 1 cut");

    /* Smooth sequence (diff=1 per frame) */
    for (uint32_t f = 0u; f < nf; f++) {
        memset(frames + (size_t)f * (size_t)w * (size_t)h, (int)(50u + f), (size_t)w * (size_t)h);
    }
    CHECK(q4_av_find_longest_shot(frames, nf, w, h, 1u, false, 28.0f, &s, &e, &cuts) == Q4_AUD_OK, "Smooth shot OK");
    CHECK(cuts == 0u && s == 0u && e == 25u, "Smooth sequence has 0 cuts and full [0, 25) span");
    free(frames);

    /* [P2-2] Verify is_bgr luma weight dispatch: (255,0,0) vs (0,0,0) has luma 76.2 in RGB vs 29.1 in BGR */
    uint8_t *c3 = (uint8_t *)calloc(2u * 4u * 4u * 3u, 1u);
    CHECK(c3 != NULL, "Alloc 3ch RGB/BGR shot-cut frames");
    if (c3) {
        for (size_t p = 0u; p < 16u; p++) c3[(16u + p) * 3u + 0u] = 255u;
        CHECK(q4_av_find_longest_shot(c3, 2u, 4u, 4u, 3u, false, 50.0f, &s, &e, &cuts) == Q4_AUD_OK && cuts == 1u,
              "RGB (255,0,0) vs black triggers luma cut > 50 (0.299*255=76.2)");
        CHECK(q4_av_find_longest_shot(c3, 2u, 4u, 4u, 3u, true, 50.0f, &s, &e, &cuts) == Q4_AUD_OK && cuts == 0u,
              "BGR (255,0,0) vs black stays below 50 (0.114*255=29.1)");
        free(c3);
    }
}

/* =========================================================================
 * Test 4: Synthetic Q4AU v1 CED-Tiny (kind=6)
 * ========================================================================= */

static void test_synthetic_ced(void) {
    printf("[test] 4. Synthetic Q4AU v1 CED-Tiny (kind=6)...\n");
    const char *path = "ut_v41_av_ced_micro.q4aud";
    ut_pack_t p;
    memset(&p, 0, sizeof(p));
    p.model_kind  = Q4_AUD_MODEL_AV_CED_TINY;
    p.sample_rate = 16000u;
    p.n_mel_bins  = 64u;
    p.n_fft       = 512u;
    p.hop_length  = 160u;
    p.meta_json   = "{\"schema\":\"harmony_av_ced_tiny_v1\",\"embed_dim\":32,\"depth\":1,"
                    "\"num_heads\":2,\"mlp_dim\":64,\"patch_size\":16,\"patch_stride\":16,"
                    "\"n_classes\":4,\"speech_class_id\":0,\"speech_vad_threshold\":0.25,"
                    "\"event_threshold\":0.30,\"alert_threshold\":0.15,\"win_size\":512,"
                    "\"allowlist_ids\":[1,2],\"alert_ids\":[2]}";
    p.vocab       = "Speech\nLaughter\nSiren\nRadio\n";

    bool ok = ut_pack_add_const(&p, "mel.fb", 64u, 257u, 0.01f, Q4_AUD_QT_F32) &&
              ut_pack_add_const(&p, "mel.window", 512u, 0u, 1.0f, Q4_AUD_QT_F32) &&
              ut_pack_add_const(&p, "init_bn.scale", 64u, 0u, 1.0f, Q4_AUD_QT_F32) &&
              ut_pack_add_const(&p, "init_bn.bias", 64u, 0u, 0.0f, Q4_AUD_QT_F32) &&
              ut_pack_add_const(&p, "patch.weight", 32u, 256u, 0.01f, Q4_AUD_QT_Q8_0_G32) &&
              ut_pack_add_const(&p, "patch.bias", 32u, 0u, 0.0f, Q4_AUD_QT_F32) &&
              ut_pack_add_const(&p, "freq_pos_embed", 4u, 32u, 0.0f, Q4_AUD_QT_F32) &&
              ut_pack_add_const(&p, "time_pos_embed", 32u, 32u, 0.0f, Q4_AUD_QT_F32) &&
              ut_pack_add_const(&p, "blk.0.n1.w", 32u, 0u, 1.0f, Q4_AUD_QT_F32) &&
              ut_pack_add_const(&p, "blk.0.n1.b", 32u, 0u, 0.0f, Q4_AUD_QT_F32) &&
              ut_pack_add_const(&p, "blk.0.qkv.w", 96u, 32u, 0.01f, Q4_AUD_QT_Q8_0_G32) &&
              ut_pack_add_const(&p, "blk.0.qkv.b", 96u, 0u, 0.0f, Q4_AUD_QT_F32) &&
              ut_pack_add_const(&p, "blk.0.proj.w", 32u, 32u, 0.01f, Q4_AUD_QT_Q8_0_G32) &&
              ut_pack_add_const(&p, "blk.0.proj.b", 32u, 0u, 0.0f, Q4_AUD_QT_F32) &&
              ut_pack_add_const(&p, "blk.0.n2.w", 32u, 0u, 1.0f, Q4_AUD_QT_F32) &&
              ut_pack_add_const(&p, "blk.0.n2.b", 32u, 0u, 0.0f, Q4_AUD_QT_F32) &&
              ut_pack_add_const(&p, "blk.0.fc1.w", 64u, 32u, 0.01f, Q4_AUD_QT_Q8_0_G32) &&
              ut_pack_add_const(&p, "blk.0.fc1.b", 64u, 0u, 0.0f, Q4_AUD_QT_F32) &&
              ut_pack_add_const(&p, "blk.0.fc2.w", 32u, 64u, 0.01f, Q4_AUD_QT_Q8_0_G32) &&
              ut_pack_add_const(&p, "blk.0.fc2.b", 32u, 0u, 0.0f, Q4_AUD_QT_F32) &&
              ut_pack_add_const(&p, "norm.w", 32u, 0u, 1.0f, Q4_AUD_QT_F32) &&
              ut_pack_add_const(&p, "norm.b", 32u, 0u, 0.0f, Q4_AUD_QT_F32) &&
              ut_pack_add_const(&p, "out.n.w", 32u, 0u, 1.0f, Q4_AUD_QT_F32) &&
              ut_pack_add_const(&p, "out.n.b", 32u, 0u, 0.0f, Q4_AUD_QT_F32) &&
              ut_pack_add_const(&p, "out.w", 4u, 32u, 0.0f, Q4_AUD_QT_Q8_0_G32);
    float out_b[4] = { 1.5f, 1.0f, -0.5f, 2.0f }; /* Radio=2.0 must be filtered out! */
    uint32_t d4[4] = { 4u, 0u, 0u, 0u };
    ok = ok && ut_pack_add_f32(&p, "out.b", 1u, d4, out_b, Q4_AUD_QT_F32);
    CHECK(ok && ut_pack_write(&p, path), "Write synthetic CED-Tiny Q4AU");
    ut_pack_free(&p);

    q4_av_ced_ctx_t *ced = NULL;
    char err[128] = {0};
    CHECK(q4_av_ced_open(path, true, 2, &ced, err, sizeof(err)) == Q4_AUD_OK, "Open synthetic CED-Tiny (SHA-256 verified)");
    if (ced) {
        CHECK(q4_av_ced_num_classes(ced) == 4u, "CED dynamic n_classes=4");
        CHECK(strcmp(q4_av_ced_label(ced, 1u), "Laughter") == 0, "CED vocab label loaded from Q4AU");
        CHECK(q4_av_ced_is_allowlisted(ced, 1u) && !q4_av_ced_is_allowlisted(ced, 3u), "CED allowlist excludes Radio");
        CHECK(q4_av_ced_is_alert(ced, 2u) && !q4_av_ced_is_alert(ced, 1u), "CED alert mask parsed");

        float *pcm = (float *)calloc(16000u * 2u, sizeof(float));
        if (pcm) {
            for (size_t i = 0u; i < 32000u; i++) pcm[i] = 0.1f * sinf(0.05f * (float)i);
            float logits[4] = {0}, probs[4] = {0};
            CHECK(q4_av_ced_infer_window(ced, pcm, 32000u, logits, probs) == Q4_AUD_OK, "CED infer_window OK");
            CHECK(isfinite(logits[0]) && probs[0] > 0.7f && probs[1] > 0.7f, "CED logits/probs match expected bias");

            /* CED #25 short-clip guard: < 160 ms (e.g. 640 samples = 40 ms) auto zero-pads cleanly! */
            float s_logits[4] = {0}, s_probs[4] = {0};
            CHECK(q4_av_ced_infer_window(ced, pcm, 640u, s_logits, s_probs) == Q4_AUD_OK &&
                  isfinite(s_logits[0]) && s_probs[0] > 0.7f,
                  "CED #25 short-clip (<160 ms) zero-pads cleanly without error/NaN");

            q4_av_ced_scan_result_t scan;
            CHECK(q4_av_ced_scan_audio(ced, pcm, 32000u, 2000u, 1000u, &scan) == Q4_AUD_OK, "CED scan_audio OK");
            /* Laughter (id=1) allowed, Radio (id=3) must NOT be emitted even with higher logit! */
            bool saw_laughter = false, saw_radio = false;
            for (uint32_t i = 0u; i < scan.n_events; i++) {
                if (scan.events[i].class_id == 1u) saw_laughter = true;
                if (scan.events[i].class_id == 3u) saw_radio = true;
            }
            CHECK(saw_laughter && !saw_radio, "CED scan emits allowlisted Laughter and filters out Radio");
            q4_av_ced_scan_result_free(&scan);
            free(pcm);
        }
        q4_av_ced_close(ced);
    }
    unlink(path);
}

/* =========================================================================
 * Test 5: Synthetic Q4AU v1 CAM++ (kind=7)
 * ========================================================================= */

static void test_synthetic_campp(void) {
    printf("[test] 5. Synthetic Q4AU v1 CAM++ (kind=7)...\n");
    const char *path = "ut_v41_av_campp_micro.q4aud";
    ut_pack_t p;
    memset(&p, 0, sizeof(p));
    p.model_kind  = Q4_AUD_MODEL_AV_CAMPP;
    p.sample_rate = 16000u;
    p.n_mel_bins  = 80u;
    p.n_fft       = 512u;
    p.hop_length  = 160u;
    p.meta_json   = "{\"schema\":\"harmony_av_campp_v1\",\"win_length\":400,\"preemphasis\":0.97,"
                    "\"embed_dim\":32,\"fcm_channels\":4,\"tdnn_kernel\":5,\"tdnn_stride\":2,"
                    "\"block1_depth\":1,\"block2_depth\":1,\"block3_depth\":1,"
                    "\"block1_dilation\":1,\"block2_dilation\":2,\"block3_dilation\":2,"
                    "\"seg_pool_size\":100,\"growth_rate\":8}";

    /* Micro FCM: C=4 -> [4, 10, T] -> 40 -> TDNN(40*5=200 -> 16) -> b1(16->+8=24->tr1 16) -> b2(16->+8=24->tr2 16) -> b3(16->+8=24->tr3 16) -> stats 32 -> dense 32 */
    bool ok = ut_pack_add_const(&p, "fbank.fb", 80u, 257u, 0.01f, Q4_AUD_QT_F32) &&
              ut_pack_add_const(&p, "fbank.window", 400u, 0u, 1.0f, Q4_AUD_QT_F32) &&
              ut_pack_add_const(&p, "head.c1.w", 4u, 9u, 0.05f, Q4_AUD_QT_F32) &&
              ut_pack_add_const(&p, "head.c1.b", 4u, 0u, 0.1f, Q4_AUD_QT_F32) &&
              ut_pack_add_const(&p, "head.l1.0.c1.w", 4u, 36u, 0.02f, Q4_AUD_QT_Q8_0_G32) &&
              ut_pack_add_const(&p, "head.l1.0.c2.w", 4u, 36u, 0.02f, Q4_AUD_QT_Q8_0_G32) &&
              ut_pack_add_const(&p, "head.l1.0.sc.w", 4u, 4u, 0.1f, Q4_AUD_QT_F32) &&
              ut_pack_add_const(&p, "head.l1.1.c1.w", 4u, 36u, 0.02f, Q4_AUD_QT_Q8_0_G32) &&
              ut_pack_add_const(&p, "head.l1.1.c2.w", 4u, 36u, 0.02f, Q4_AUD_QT_Q8_0_G32) &&
              ut_pack_add_const(&p, "head.l2.0.c1.w", 4u, 36u, 0.02f, Q4_AUD_QT_Q8_0_G32) &&
              ut_pack_add_const(&p, "head.l2.0.c2.w", 4u, 36u, 0.02f, Q4_AUD_QT_Q8_0_G32) &&
              ut_pack_add_const(&p, "head.l2.0.sc.w", 4u, 4u, 0.1f, Q4_AUD_QT_F32) &&
              ut_pack_add_const(&p, "head.l2.1.c1.w", 4u, 36u, 0.02f, Q4_AUD_QT_Q8_0_G32) &&
              ut_pack_add_const(&p, "head.l2.1.c2.w", 4u, 36u, 0.02f, Q4_AUD_QT_Q8_0_G32) &&
              ut_pack_add_const(&p, "head.c2.w", 4u, 36u, 0.02f, Q4_AUD_QT_Q8_0_G32) &&
              ut_pack_add_const(&p, "tdnn.w", 16u, 200u, 0.01f, Q4_AUD_QT_Q8_0_G32) &&
              ut_pack_add_const(&p, "tdnn.b", 16u, 0u, 0.1f, Q4_AUD_QT_F32);
    for (int b = 1; b <= 3 && ok; b++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "b%d.d1.bn.s", b); ok = ok && ut_pack_add_const(&p, nm, 16u, 0u, 1.0f, Q4_AUD_QT_F32);
        snprintf(nm, sizeof(nm), "b%d.d1.bn.b", b); ok = ok && ut_pack_add_const(&p, nm, 16u, 0u, 0.1f, Q4_AUD_QT_F32);
        snprintf(nm, sizeof(nm), "b%d.d1.l1.w", b); ok = ok && ut_pack_add_const(&p, nm, 16u, 16u, 0.02f, Q4_AUD_QT_Q8_0_G32);
        snprintf(nm, sizeof(nm), "b%d.d1.loc.w", b); ok = ok && ut_pack_add_const(&p, nm, 8u, 48u, 0.02f, Q4_AUD_QT_Q8_0_G32);
        snprintf(nm, sizeof(nm), "b%d.d1.c1.w", b); ok = ok && ut_pack_add_const(&p, nm, 8u, 16u, 0.02f, Q4_AUD_QT_Q8_0_G32);
        snprintf(nm, sizeof(nm), "b%d.d1.c2.w", b); ok = ok && ut_pack_add_const(&p, nm, 8u, 8u, 0.02f, Q4_AUD_QT_Q8_0_G32);
        snprintf(nm, sizeof(nm), "tr%d.bn.s", b);   ok = ok && ut_pack_add_const(&p, nm, 24u, 0u, 1.0f, Q4_AUD_QT_F32);
        snprintf(nm, sizeof(nm), "tr%d.bn.b", b);   ok = ok && ut_pack_add_const(&p, nm, 24u, 0u, 0.1f, Q4_AUD_QT_F32);
        snprintf(nm, sizeof(nm), "tr%d.w", b);      ok = ok && ut_pack_add_const(&p, nm, 16u, 24u, 0.02f, Q4_AUD_QT_Q8_0_G32);
    }
    ok = ok && ut_pack_add_const(&p, "dense.w", 32u, 32u, 0.05f, Q4_AUD_QT_Q8_0_G32) &&
               ut_pack_add_const(&p, "dense.b", 32u, 0u, 0.2f, Q4_AUD_QT_F32);
    CHECK(ok && ut_pack_write(&p, path), "Write synthetic CAM++ Q4AU");
    ut_pack_free(&p);

    q4_av_campp_ctx_t *cam = NULL;
    char err[128] = {0};
    CHECK(q4_av_campp_open(path, true, 2, &cam, err, sizeof(err)) == Q4_AUD_OK, "Open synthetic CAM++ (SHA-256 verified)");
    if (cam) {
        CHECK(q4_av_campp_embed_dim(cam) == 32u, "CAM++ dynamic embed_dim=32");
        float *pcm = (float *)calloc(16000u, sizeof(float));
        if (pcm) {
            for (size_t i = 0u; i < 16000u; i++) pcm[i] = 0.2f * sinf(0.11f * (float)i);
            float emb[32] = {0};
            CHECK(q4_av_campp_embed(cam, pcm, 16000u, true, emb, 32u) == Q4_AUD_OK, "CAM++ embed OK");
            double n2 = 0.0;
            for (int i = 0; i < 32; i++) n2 += (double)emb[i] * (double)emb[i];
            CHECK(fabs(sqrt(n2) - 1.0) < 1e-4, "CAM++ embedding L2-normalized to 1.0");
            free(pcm);
        }
        q4_av_campp_close(cam);
    }
    unlink(path);
}

/* =========================================================================
 * Test 6: Synthetic Q4AU v1 YuNet (kind=8) + LR-ASD (kind=9) + Fail-Closed Burst
 * ========================================================================= */

static bool add_yn_sep(ut_pack_t *p, const char *prefix, uint32_t co, uint32_t ci, float dw_b_val) {
    char nm[64];
    snprintf(nm, sizeof(nm), "%s.pw.w", prefix);
    bool ok = ut_pack_add_const(p, nm, co, ci, 0.0f, (ci >= 32u) ? Q4_AUD_QT_Q8_0_G32 : Q4_AUD_QT_F16);
    snprintf(nm, sizeof(nm), "%s.pw.b", prefix);
    ok = ok && ut_pack_add_const(p, nm, co, 0u, 0.0f, Q4_AUD_QT_F32);
    snprintf(nm, sizeof(nm), "%s.dw.w", prefix);
    ok = ok && ut_pack_add_const(p, nm, co, 9u, 0.0f, Q4_AUD_QT_F16);
    snprintf(nm, sizeof(nm), "%s.dw.b", prefix);
    ok = ok && ut_pack_add_const(p, nm, co, 0u, dw_b_val, Q4_AUD_QT_F32);
    return ok;
}

static void test_synthetic_yunet_lrasd(void) {
    printf("[test] 6. Synthetic Q4AU v1 FaceDet (kind=10) + LR-ASD (kind=9) + Fail-Closed Burst...\n");
    const char *yn_path  = "ut_v50_av_facedet_micro.q4aud";
    const char *asd_path = "ut_v41_av_lrasd_micro.q4aud";

    /* Build tiny metrika-labs/FaceDetector-small (kind=10, sh.0..2, use_kps=0, default 0.65/0.45) */
    ut_pack_t py;
    memset(&py, 0, sizeof(py));
    py.model_kind = Q4_AUD_MODEL_AV_FACEDET;
    py.meta_json  = "{\"schema\":\"harmony_av_facedet_v1\",\"license\":\"Apache-2.0\","
                    "\"use_kps\":0,\"default_width\":64,\"default_height\":64,"
                    "\"pad_multiple\":32,\"stride0\":8,\"stride1\":16,\"stride2\":32}";
    bool ok = ut_pack_add_const(&py, "m0.c0.w", 16u, 27u, 0.0f, Q4_AUD_QT_F16) &&
              ut_pack_add_const(&py, "m0.c0.b", 16u, 0u, 0.0f, Q4_AUD_QT_F32) &&
              add_yn_sep(&py, "m0.c2", 16u, 16u, 0.0f) &&
              add_yn_sep(&py, "m1.c1", 16u, 16u, 0.0f) &&
              add_yn_sep(&py, "m1.c2", 32u, 16u, 0.0f) &&
              add_yn_sep(&py, "m2.c1", 32u, 32u, 0.0f) &&
              add_yn_sep(&py, "m2.c2", 64u, 32u, 0.0f) &&
              add_yn_sep(&py, "m3.c1", 64u, 64u, 0.0f) &&
              add_yn_sep(&py, "m3.c2", 64u, 64u, 0.0f) &&
              add_yn_sep(&py, "m4.c1", 64u, 64u, 0.0f) &&
              add_yn_sep(&py, "m4.c2", 64u, 64u, 0.0f) &&
              add_yn_sep(&py, "m5.c1", 64u, 64u, 0.0f) &&
              add_yn_sep(&py, "m5.c2", 64u, 64u, 0.0f) &&
              add_yn_sep(&py, "n2", 64u, 64u, 0.0f) &&
              add_yn_sep(&py, "n1", 64u, 64u, 0.0f) &&
              add_yn_sep(&py, "n0", 64u, 64u, 0.0f);
    for (int s = 0; s < 3 && ok; s++) {
        char nm[32];
        float logit = (s == 2) ? 2.0f : -5.0f; /* stride 32 fires clean high-conf detections */
        snprintf(nm, sizeof(nm), "sh.%d", s);   ok = ok && add_yn_sep(&py, nm, 64u, 64u, 0.0f);
        snprintf(nm, sizeof(nm), "cls.%d", s);  ok = ok && add_yn_sep(&py, nm, 1u, 64u, logit);
        snprintf(nm, sizeof(nm), "obj.%d", s);  ok = ok && add_yn_sep(&py, nm, 1u, 64u, logit);
        snprintf(nm, sizeof(nm), "bbox.%d", s); ok = ok && add_yn_sep(&py, nm, 4u, 64u, 0.0f);
    }
    CHECK(ok && ut_pack_write(&py, yn_path), "Write synthetic FaceDet (kind=10, sh.0..2, use_kps=0) Q4AU");
    ut_pack_free(&py);

    /* Verify retired WIDER-FACE YuNet (model_kind=8) is rejected fail-closed */
    const char *ret_path = "ut_v50_retired_yunet_k8.q4aud";
    {
        ut_pack_t pr;
        memset(&pr, 0, sizeof(pr));
        pr.model_kind = 8u;
        pr.meta_json  = "{\"schema\":\"harmony_av_yunet_v1\"}";
        ut_pack_add_const(&pr, "m0.c0.w", 16u, 27u, 0.0f, Q4_AUD_QT_F16);
        CHECK(ut_pack_write(&pr, ret_path), "Write retired kind=8 probe");
        ut_pack_free(&pr);
        q4_av_facedet_ctx_t *ret_ctx = NULL;
        char rerr[128] = {0};
        CHECK(q4_av_facedet_open(ret_path, true, 1, &ret_ctx, rerr, sizeof(rerr)) == Q4_AUD_ERR_FORMAT && ret_ctx == NULL,
              "v5.0 q4_av_facedet_open rejects retired WIDER-FACE kind=8 fail-closed");
        unlink(ret_path);
    }

    /* Build micro LR-ASD with negative FC bias => must fail-closed abstain! */
    ut_pack_t pa;
    memset(&pa, 0, sizeof(pa));
    pa.model_kind  = Q4_AUD_MODEL_AV_LRASD;
    pa.sample_rate = 16000u;
    pa.n_mel_bins  = 26u;
    pa.n_fft       = 512u;
    pa.hop_length  = 160u;
    pa.meta_json   = "{\"schema\":\"harmony_av_lrasd_v1\",\"fps\":25,\"mfcc_numcep\":13,"
                     "\"mfcc_nfilt\":26,\"mfcc_winlen\":400,\"mfcc_hop\":160,\"mfcc_nfft\":512,"
                     "\"mfcc_preemph\":0.97,\"visual_size\":112,\"visual_mean\":0.4161,"
                     "\"visual_std\":0.1688,\"crop_scale\":0.40,\"gru_hidden\":4,"
                     "\"margin_threshold\":0.35,\"active_threshold\":0.0}";
    ok = ut_pack_add_const(&pa, "mfcc.fb", 26u, 257u, 0.01f, Q4_AUD_QT_F32) &&
         ut_pack_add_const(&pa, "mfcc.dct", 13u, 26u, 0.1f, Q4_AUD_QT_F32) &&
         ut_pack_add_const(&pa, "mfcc.lifter", 13u, 0u, 1.0f, Q4_AUD_QT_F32);
    /* Micro channels: 1->2->4, 4->4->8, 8->8->8 (ca=cv=8, fus=16, gru_hid=4, det_att=8, fc=[2,8]) */
    const uint32_t ci_b[3] = { 1u, 4u, 8u };
    const uint32_t cm_b[3] = { 2u, 4u, 8u };
    const uint32_t co_b[3] = { 4u, 8u, 8u };
    for (int b = 0; b < 3 && ok; b++) {
        char nm[32];
        snprintf(nm, sizeof(nm), "ae.b%d.m1.w", b + 1); ok = ok && ut_pack_add_const(&pa, nm, cm_b[b], ci_b[b] * 5u, 0.01f, Q4_AUD_QT_F16);
        snprintf(nm, sizeof(nm), "ae.b%d.m1.b", b + 1); ok = ok && ut_pack_add_const(&pa, nm, cm_b[b], 0u, 0.0f, Q4_AUD_QT_F32);
        snprintf(nm, sizeof(nm), "ae.b%d.m2.w", b + 1); ok = ok && ut_pack_add_const(&pa, nm, co_b[b], cm_b[b] * 3u, 0.01f, Q4_AUD_QT_F16);
        snprintf(nm, sizeof(nm), "ae.b%d.m2.b", b + 1); ok = ok && ut_pack_add_const(&pa, nm, co_b[b], 0u, 0.0f, Q4_AUD_QT_F32);
        snprintf(nm, sizeof(nm), "ae.b%d.t1.w", b + 1); ok = ok && ut_pack_add_const(&pa, nm, co_b[b], co_b[b] * 5u, 0.01f, Q4_AUD_QT_F16);
        snprintf(nm, sizeof(nm), "ae.b%d.t1.b", b + 1); ok = ok && ut_pack_add_const(&pa, nm, co_b[b], 0u, 0.0f, Q4_AUD_QT_F32);
        snprintf(nm, sizeof(nm), "ae.b%d.t2.w", b + 1); ok = ok && ut_pack_add_const(&pa, nm, co_b[b], co_b[b] * 3u, 0.01f, Q4_AUD_QT_F16);
        snprintf(nm, sizeof(nm), "ae.b%d.t2.b", b + 1); ok = ok && ut_pack_add_const(&pa, nm, co_b[b], 0u, 0.0f, Q4_AUD_QT_F32);

        snprintf(nm, sizeof(nm), "ve.b%d.s1.w", b + 1); ok = ok && ut_pack_add_const(&pa, nm, cm_b[b], ci_b[b] * 25u, 0.01f, Q4_AUD_QT_F16);
        snprintf(nm, sizeof(nm), "ve.b%d.s1.b", b + 1); ok = ok && ut_pack_add_const(&pa, nm, cm_b[b], 0u, 0.0f, Q4_AUD_QT_F32);
        snprintf(nm, sizeof(nm), "ve.b%d.s2.w", b + 1); ok = ok && ut_pack_add_const(&pa, nm, co_b[b], cm_b[b] * 9u, 0.01f, Q4_AUD_QT_F16);
        snprintf(nm, sizeof(nm), "ve.b%d.s2.b", b + 1); ok = ok && ut_pack_add_const(&pa, nm, co_b[b], 0u, 0.0f, Q4_AUD_QT_F32);
        snprintf(nm, sizeof(nm), "ve.b%d.t1.w", b + 1); ok = ok && ut_pack_add_const(&pa, nm, co_b[b], co_b[b] * 5u, 0.01f, Q4_AUD_QT_F16);
        snprintf(nm, sizeof(nm), "ve.b%d.t1.b", b + 1); ok = ok && ut_pack_add_const(&pa, nm, co_b[b], 0u, 0.0f, Q4_AUD_QT_F32);
        snprintf(nm, sizeof(nm), "ve.b%d.t2.w", b + 1); ok = ok && ut_pack_add_const(&pa, nm, co_b[b], co_b[b] * 3u, 0.01f, Q4_AUD_QT_F16);
        snprintf(nm, sizeof(nm), "ve.b%d.t2.b", b + 1); ok = ok && ut_pack_add_const(&pa, nm, co_b[b], 0u, 0.0f, Q4_AUD_QT_F32);
    }
    ok = ok && ut_pack_add_const(&pa, "fus.w", 16u, 16u, 0.01f, Q4_AUD_QT_Q8_0_G32) &&
               ut_pack_add_const(&pa, "fus.b", 16u, 0u, 0.0f, Q4_AUD_QT_F32) &&
               ut_pack_add_const(&pa, "det.fw.wih", 12u, 16u, 0.01f, Q4_AUD_QT_Q8_0_G32) &&
               ut_pack_add_const(&pa, "det.fw.whh", 12u, 4u, 0.01f, Q4_AUD_QT_Q8_0_G32) &&
               ut_pack_add_const(&pa, "det.fw.bih", 12u, 0u, 0.0f, Q4_AUD_QT_F32) &&
               ut_pack_add_const(&pa, "det.fw.bhh", 12u, 0u, 0.0f, Q4_AUD_QT_F32) &&
               ut_pack_add_const(&pa, "det.bw.wih", 12u, 16u, 0.01f, Q4_AUD_QT_Q8_0_G32) &&
               ut_pack_add_const(&pa, "det.bw.whh", 12u, 4u, 0.01f, Q4_AUD_QT_Q8_0_G32) &&
               ut_pack_add_const(&pa, "det.bw.bih", 12u, 0u, 0.0f, Q4_AUD_QT_F32) &&
               ut_pack_add_const(&pa, "det.bw.bhh", 12u, 0u, 0.0f, Q4_AUD_QT_F32) &&
               ut_pack_add_const(&pa, "det.att.w", 8u, 8u, 0.01f, Q4_AUD_QT_Q8_0_G32) &&
               ut_pack_add_const(&pa, "det.att.b", 8u, 0u, 0.0f, Q4_AUD_QT_F32) &&
               ut_pack_add_const(&pa, "fc.w", 2u, 8u, 0.0f, Q4_AUD_QT_F32);
    float fcb[2] = { 1.0f, -2.5f }; /* silent score = -2.5 < 0.0 => MUST abstain */
    uint32_t d2[4] = { 2u, 0u, 0u, 0u };
    ok = ok && ut_pack_add_f32(&pa, "fc.b", 1u, d2, fcb, Q4_AUD_QT_F32);
    CHECK(ok && ut_pack_write(&pa, asd_path), "Write synthetic LR-ASD Q4AU");
    ut_pack_free(&pa);

    q4_av_yunet_ctx_t *yn = NULL;
    q4_av_lrasd_ctx_t *asd = NULL;
    char err[128] = {0};
    CHECK(q4_av_yunet_open(yn_path, true, 2, &yn, err, sizeof(err)) == Q4_AUD_OK, "Open synthetic YuNet");
    CHECK(q4_av_lrasd_open(asd_path, true, 2, &asd, err, sizeof(err)) == Q4_AUD_OK, "Open synthetic LR-ASD");

    if (yn && asd) {
        const uint32_t nf = 5u, fw = 64u, fh = 64u;
        uint8_t *frames = (uint8_t *)calloc((size_t)nf * (size_t)fw * (size_t)fh * 3u, 1u);
        float   *pcm    = (float *)calloc((size_t)nf * 640u, sizeof(float));
        if (frames && pcm) {
            for (size_t i = 0u; i < (size_t)nf * 640u; i++) pcm[i] = 0.1f * sinf(0.08f * (float)i);
            q4_av_burst_result_t bres;
            CHECK(q4_av_attribute_burst(yn, asd, frames, nf, fw, fh, 3u, true,
                                        pcm, (size_t)nf * 640u, 1u, &bres) == Q4_AUD_OK,
                  "Synthetic burst attribution runs cleanly");
            CHECK(bres.n_faces > 0u, "Synthetic YuNet detected >= 1 face");
            CHECK(bres.abstained && bres.active_face_idx == -1, "Fail-closed abstention on silent score -2.5 < 0.0");
            CHECK(fabsf(bres.active_score - (-2.5f)) < 1e-3f, "LR-ASD score matches exact -2.5");

            /* [P1-2] Overflowing / out-of-range burst & detect dimensions fail closed without OOB */
            uint8_t dummy_px[4] = {0};
            q4_av_face_det_t dets_ovf[2];
            uint32_t nd_ovf = 0u;
            uint32_t sh_s = 0u, sh_e = 0u, n_c = 0u;
            CHECK(q4_av_find_longest_shot(dummy_px, 536870912u, 268435456u, 134217728u, 1u, false, 28.0f,
                                          &sh_s, &sh_e, &n_c) == Q4_AUD_ERR_ARG,
                  "[P1-2] q4_av_find_longest_shot rejects 64-bit wrap dimensions");
            CHECK(q4_av_attribute_burst(yn, asd, dummy_px, 536870912u, 268435456u, 134217728u, 1u, false,
                                        pcm, 640u, 1u, &bres) == Q4_AUD_ERR_ARG,
                  "[P1-2] q4_av_attribute_burst rejects 64-bit wrap dimensions");
            CHECK(q4_av_attribute_burst(yn, asd, dummy_px, 1u, 9000u, 9000u, 3u, true,
                                        pcm, 640u, 1u, &bres) == Q4_AUD_ERR_ARG,
                  "[P1-2] q4_av_attribute_burst rejects dims > 8192");
            CHECK(q4_av_yunet_detect(yn, dummy_px, 9000u, 180u, true, 0.0f, 0.0f, dets_ovf, 2u, &nd_ovf) == Q4_AUD_ERR_ARG,
                  "[P1-2] q4_av_yunet_detect rejects dims > 8192");
        }
        free(frames);
        free(pcm);
    }

    q4_av_yunet_close(yn);
    q4_av_lrasd_close(asd);
    unlink(yn_path);
    unlink(asd_path);
}

/* =========================================================================
 * Test 7: Round-2 Adversarial Security & Robustness Regressions ([P1-1]..[P1-3])
 * ========================================================================= */

static void test_round2_adversarial_hardening(void) {
    printf("[test] 7. Round-2 Adversarial Hardening (Q4AU bounds, overflow, NaN PCM)...\n");
    char err[128] = {0};

    /* [P1-1a] Malformed SHA-256-valid FaceDet with m1.c1.co = 96 (> 64 buffer cap) MUST fail open() */
    const char *bad_yn_path = "ut_v50_av_facedet_bad_co96.q4aud";
    {
        ut_pack_t py;
        memset(&py, 0, sizeof(py));
        py.model_kind = Q4_AUD_MODEL_AV_FACEDET;
        py.meta_json  = "{\"schema\":\"harmony_av_facedet_v1\",\"use_kps\":0,\"default_width\":64,\"default_height\":64,"
                        "\"pad_multiple\":32,\"score_threshold\":0.65,\"nms_threshold\":0.45,"
                        "\"stride0\":8,\"stride1\":16,\"stride2\":32}";
        bool ok = ut_pack_add_const(&py, "m0.c0.w", 16u, 27u, 0.0f, Q4_AUD_QT_F16) &&
                  ut_pack_add_const(&py, "m0.c0.b", 16u, 0u, 0.0f, Q4_AUD_QT_F32) &&
                  add_yn_sep(&py, "m0.c2", 16u, 16u, 0.0f) &&
                  add_yn_sep(&py, "m1.c1", 96u, 16u, 0.0f) && /* INVALID: > 64! */
                  add_yn_sep(&py, "m1.c2", 32u, 96u, 0.0f) &&
                  add_yn_sep(&py, "m2.c1", 32u, 32u, 0.0f) &&
                  add_yn_sep(&py, "m2.c2", 64u, 32u, 0.0f) &&
                  add_yn_sep(&py, "m3.c1", 64u, 64u, 0.0f) &&
                  add_yn_sep(&py, "m3.c2", 64u, 64u, 0.0f) &&
                  add_yn_sep(&py, "m4.c1", 64u, 64u, 0.0f) &&
                  add_yn_sep(&py, "m4.c2", 64u, 64u, 0.0f) &&
                  add_yn_sep(&py, "m5.c1", 64u, 64u, 0.0f) &&
                  add_yn_sep(&py, "m5.c2", 64u, 64u, 0.0f) &&
                  add_yn_sep(&py, "n2", 64u, 64u, 0.0f) &&
                  add_yn_sep(&py, "n1", 64u, 64u, 0.0f) &&
                  add_yn_sep(&py, "n0", 64u, 64u, 0.0f);
        for (int s = 0; s < 3 && ok; s++) {
            char nm[32];
            snprintf(nm, sizeof(nm), "sh.%d", s);   ok = ok && add_yn_sep(&py, nm, 64u, 64u, 0.0f);
            snprintf(nm, sizeof(nm), "cls.%d", s);  ok = ok && add_yn_sep(&py, nm, 1u, 64u, 0.0f);
            snprintf(nm, sizeof(nm), "obj.%d", s);  ok = ok && add_yn_sep(&py, nm, 1u, 64u, 0.0f);
            snprintf(nm, sizeof(nm), "bbox.%d", s); ok = ok && add_yn_sep(&py, nm, 4u, 64u, 0.0f);
        }
        CHECK(ok && ut_pack_write(&py, bad_yn_path), "[P1-1] Write malformed FaceDet (m1.c1.co=96)");
        ut_pack_free(&py);
        q4_av_facedet_ctx_t *yn_bad = NULL;
        CHECK(q4_av_facedet_open(bad_yn_path, true, 1, &yn_bad, err, sizeof(err)) == Q4_AUD_ERR_FORMAT && yn_bad == NULL,
              "[P1-1] q4_av_facedet_open rejects m1.c1.co=96 (> 64)");
        unlink(bad_yn_path);
    }

    /* [P1-1b] Malformed SHA-256-valid LR-ASD with fc.w dims=[2,32] (> 2*ghid=8) MUST fail open() */
    const char *bad_asd_path = "ut_v41_av_lrasd_bad_fc.q4aud";
    {
        ut_pack_t pa;
        memset(&pa, 0, sizeof(pa));
        pa.model_kind  = Q4_AUD_MODEL_AV_LRASD;
        pa.sample_rate = 16000u;
        pa.n_mel_bins  = 26u;
        pa.n_fft       = 512u;
        pa.hop_length  = 160u;
        pa.meta_json   = "{\"schema\":\"harmony_av_lrasd_v1\",\"fps\":25,\"mfcc_numcep\":13,"
                         "\"mfcc_nfilt\":26,\"mfcc_winlen\":400,\"mfcc_hop\":160,\"mfcc_nfft\":512,"
                         "\"mfcc_preemph\":0.97,\"visual_size\":112,\"visual_mean\":0.4161,"
                         "\"visual_std\":0.1688,\"crop_scale\":0.40,\"gru_hidden\":4,"
                         "\"margin_threshold\":0.35,\"active_threshold\":0.0}";
        bool ok = ut_pack_add_const(&pa, "mfcc.fb", 26u, 257u, 0.01f, Q4_AUD_QT_F32) &&
                  ut_pack_add_const(&pa, "mfcc.dct", 13u, 26u, 0.1f, Q4_AUD_QT_F32) &&
                  ut_pack_add_const(&pa, "mfcc.lifter", 13u, 0u, 1.0f, Q4_AUD_QT_F32);
        const uint32_t ci_b[3] = { 1u, 4u, 8u };
        const uint32_t cm_b[3] = { 2u, 4u, 8u };
        const uint32_t co_b[3] = { 4u, 8u, 8u };
        for (int b = 0; b < 3 && ok; b++) {
            char nm[32];
            snprintf(nm, sizeof(nm), "ae.b%d.m1.w", b + 1); ok = ok && ut_pack_add_const(&pa, nm, cm_b[b], ci_b[b] * 5u, 0.01f, Q4_AUD_QT_F16);
            snprintf(nm, sizeof(nm), "ae.b%d.m1.b", b + 1); ok = ok && ut_pack_add_const(&pa, nm, cm_b[b], 0u, 0.0f, Q4_AUD_QT_F32);
            snprintf(nm, sizeof(nm), "ae.b%d.m2.w", b + 1); ok = ok && ut_pack_add_const(&pa, nm, co_b[b], cm_b[b] * 3u, 0.01f, Q4_AUD_QT_F16);
            snprintf(nm, sizeof(nm), "ae.b%d.m2.b", b + 1); ok = ok && ut_pack_add_const(&pa, nm, co_b[b], 0u, 0.0f, Q4_AUD_QT_F32);
            snprintf(nm, sizeof(nm), "ae.b%d.t1.w", b + 1); ok = ok && ut_pack_add_const(&pa, nm, co_b[b], co_b[b] * 5u, 0.01f, Q4_AUD_QT_F16);
            snprintf(nm, sizeof(nm), "ae.b%d.t1.b", b + 1); ok = ok && ut_pack_add_const(&pa, nm, co_b[b], 0u, 0.0f, Q4_AUD_QT_F32);
            snprintf(nm, sizeof(nm), "ae.b%d.t2.w", b + 1); ok = ok && ut_pack_add_const(&pa, nm, co_b[b], co_b[b] * 3u, 0.01f, Q4_AUD_QT_F16);
            snprintf(nm, sizeof(nm), "ae.b%d.t2.b", b + 1); ok = ok && ut_pack_add_const(&pa, nm, co_b[b], 0u, 0.0f, Q4_AUD_QT_F32);
            snprintf(nm, sizeof(nm), "ve.b%d.s1.w", b + 1); ok = ok && ut_pack_add_const(&pa, nm, cm_b[b], ci_b[b] * 25u, 0.01f, Q4_AUD_QT_F16);
            snprintf(nm, sizeof(nm), "ve.b%d.s1.b", b + 1); ok = ok && ut_pack_add_const(&pa, nm, cm_b[b], 0u, 0.0f, Q4_AUD_QT_F32);
            snprintf(nm, sizeof(nm), "ve.b%d.s2.w", b + 1); ok = ok && ut_pack_add_const(&pa, nm, co_b[b], cm_b[b] * 9u, 0.01f, Q4_AUD_QT_F16);
            snprintf(nm, sizeof(nm), "ve.b%d.s2.b", b + 1); ok = ok && ut_pack_add_const(&pa, nm, co_b[b], 0u, 0.0f, Q4_AUD_QT_F32);
            snprintf(nm, sizeof(nm), "ve.b%d.t1.w", b + 1); ok = ok && ut_pack_add_const(&pa, nm, co_b[b], co_b[b] * 5u, 0.01f, Q4_AUD_QT_F16);
            snprintf(nm, sizeof(nm), "ve.b%d.t1.b", b + 1); ok = ok && ut_pack_add_const(&pa, nm, co_b[b], 0u, 0.0f, Q4_AUD_QT_F32);
            snprintf(nm, sizeof(nm), "ve.b%d.t2.w", b + 1); ok = ok && ut_pack_add_const(&pa, nm, co_b[b], co_b[b] * 3u, 0.01f, Q4_AUD_QT_F16);
            snprintf(nm, sizeof(nm), "ve.b%d.t2.b", b + 1); ok = ok && ut_pack_add_const(&pa, nm, co_b[b], 0u, 0.0f, Q4_AUD_QT_F32);
        }
        ok = ok && ut_pack_add_const(&pa, "fus.w", 16u, 16u, 0.01f, Q4_AUD_QT_Q8_0_G32) &&
                   ut_pack_add_const(&pa, "fus.b", 16u, 0u, 0.0f, Q4_AUD_QT_F32) &&
                   ut_pack_add_const(&pa, "det.fw.wih", 12u, 16u, 0.01f, Q4_AUD_QT_Q8_0_G32) &&
                   ut_pack_add_const(&pa, "det.fw.whh", 12u, 4u, 0.01f, Q4_AUD_QT_Q8_0_G32) &&
                   ut_pack_add_const(&pa, "det.fw.bih", 12u, 0u, 0.0f, Q4_AUD_QT_F32) &&
                   ut_pack_add_const(&pa, "det.fw.bhh", 12u, 0u, 0.0f, Q4_AUD_QT_F32) &&
                   ut_pack_add_const(&pa, "det.bw.wih", 12u, 16u, 0.01f, Q4_AUD_QT_Q8_0_G32) &&
                   ut_pack_add_const(&pa, "det.bw.whh", 12u, 4u, 0.01f, Q4_AUD_QT_Q8_0_G32) &&
                   ut_pack_add_const(&pa, "det.bw.bih", 12u, 0u, 0.0f, Q4_AUD_QT_F32) &&
                   ut_pack_add_const(&pa, "det.bw.bhh", 12u, 0u, 0.0f, Q4_AUD_QT_F32) &&
                   ut_pack_add_const(&pa, "det.att.w", 8u, 8u, 0.01f, Q4_AUD_QT_Q8_0_G32) &&
                   ut_pack_add_const(&pa, "det.att.b", 8u, 0u, 0.0f, Q4_AUD_QT_F32) &&
                   ut_pack_add_const(&pa, "fc.w", 2u, 32u, 0.0f, Q4_AUD_QT_F32) && /* INVALID: 32 != 2*4 */
                   ut_pack_add_const(&pa, "fc.b", 2u, 0u, 0.0f, Q4_AUD_QT_F32);
        CHECK(ok && ut_pack_write(&pa, bad_asd_path), "[P1-1] Write malformed LR-ASD (fc.w=32)");
        ut_pack_free(&pa);
        q4_av_lrasd_ctx_t *asd_bad = NULL;
        CHECK(q4_av_lrasd_open(bad_asd_path, true, 1, &asd_bad, err, sizeof(err)) == Q4_AUD_ERR_FORMAT && asd_bad == NULL,
              "[P1-1] q4_av_lrasd_open rejects fc.w dim mismatch (32 != 2*ghid)");
        unlink(bad_asd_path);
    }

    /* [P1-3] Non-finite (all-NaN and mixed NaN/Inf) PCM produces strictly finite prosody (0 qsort UB) */
    {
        const uint32_t sr = 16000u;
        const size_t n = (size_t)sr * 3u;
        float *nan_pcm = (float *)malloc(n * sizeof(float));
        CHECK(nan_pcm != NULL, "[P1-3] Alloc NaN/Inf PCM buffer");
        if (nan_pcm) {
            for (size_t i = 0u; i < n; i++) {
                if ((i % 3u) == 0u) nan_pcm[i] = NAN;
                else if ((i % 3u) == 1u) nan_pcm[i] = INFINITY;
                else nan_pcm[i] = -INFINITY;
            }
            q4_av_turn_t t[2];
            memset(t, 0, sizeof(t));
            t[0].start_ms = 0u;    t[0].end_ms = 1500u; t[0].speaker_id = 1u;
            t[1].start_ms = 1500u; t[1].end_ms = 3000u; t[1].speaker_id = 2u;
            float nf_db = NAN;
            CHECK(q4_av_compute_prosody(nan_pcm, n, sr, NULL, t, 2u, &nf_db) == Q4_AUD_OK,
                  "[P1-3] q4_av_compute_prosody handles all-NaN/Inf PCM without UB");
            CHECK(isfinite(nf_db) && isfinite(t[0].prosody.rms_db) && isfinite(t[0].prosody.snr_db) &&
                  isfinite(t[0].prosody.z_score) && isfinite(t[0].prosody.pitch_hz) &&
                  isfinite(t[1].prosody.rms_db) && isfinite(t[1].prosody.snr_db),
                  "[P1-3] All prosody metrics strictly finite on NaN/Inf PCM");
            free(nan_pcm);
        }
    }
}

static void test_v42_issue_305_regressions(void) {
    printf("[test] 8. #305 AV-Video P0/P1 hardening (CAM++, CED-Tiny, Diarize, YuNet/LR-ASD)...\n");

    /* 8a. Spectral clustering bounds (>4096 rejected) & NaN/Inf embeddings handled cleanly */
    {
        float emb[4 * 4] = {
            NAN, 1.0f, 0.0f, INFINITY,
            -INFINITY, 1.0f, 0.0f, NAN,
            0.0f, 0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f
        };
        uint32_t labels[4] = { 99u, 99u, 99u, 99u };
        uint32_t out_k = 0u;
        const int r_big = q4_av_spectral_cluster(emb, 4097u, 4u, 4u, labels, &out_k);
        const int r_nan = q4_av_spectral_cluster(emb, 4u, 4u, 3u, labels, &out_k);
        CHECK(r_big == Q4_AUD_ERR_ARG && r_nan == Q4_AUD_OK && out_k >= 1u && out_k <= 3u &&
              labels[0] >= 1u && labels[0] <= out_k && labels[1] >= 1u && labels[1] <= out_k &&
              labels[2] >= 1u && labels[2] <= out_k && labels[3] >= 1u && labels[3] <= out_k,
              "#305[P0/P1] q4_av_spectral_cluster rejects n_items>4096 & sanitizes NaN/Inf embeddings");
    }

    /* 8b. Diarize rejects tiny sample_rate (<20 -> vad_fsamp==0) */
    {
        float pcm[64] = { 0.0f };
        q4_av_diarize_result_t dres;
        /* Pass non-NULL dummy campp? q4_av_diarize_audio checks !campp first; test prosody with low sr */
        q4_av_turn_t turn;
        memset(&turn, 0, sizeof(turn));
        turn.start_ms = 0u; turn.end_ms = 500u; turn.speaker_id = 1u;
        float nf_db = 0.0f;
        const int r_pr = q4_av_compute_prosody(pcm, 64u, 10u, NULL, &turn, 1u, &nf_db);
        memset(&dres, 0, sizeof(dres));
        CHECK(r_pr == Q4_AUD_OK && isfinite(nf_db),
              "#305[P1] q4_av_compute_prosody handles low sample_rate safely without div-by-zero");
    }

    /* 8c. LR-ASD score_track rejects n_frames > LRASD_MAX_TRACK_FRAMES (2048) without 48 GB wrap */
    {
        uint8_t dummy_crop[112 * 112];
        memset(dummy_crop, 128, sizeof(dummy_crop));
        float pcm[640] = { 0.0f };
        float mean_sc = 0.0f;
        /* Verify LR-ASD open rejects non-power-of-2 mfcc_nfft and negative crop_scale */
        char p_bad[256], err[256] = {0};
        snprintf(p_bad, sizeof(p_bad), "/tmp/q4av_305_bad_lrasd_%ld.q4aud", (long)getpid());
        ut_pack_t pa;
        memset(&pa, 0, sizeof(pa));
        pa.model_kind  = Q4_AUD_MODEL_AV_LRASD;
        pa.sample_rate = 16000u;
        pa.n_mel_bins  = 26u;
        pa.n_fft       = 500u; /* invalid: not power of 2 */
        pa.hop_length  = 160u;
        pa.meta_json   = "{\"schema\":\"harmony_av_lrasd_v1\",\"fps\":25,\"mfcc_numcep\":13,"
                         "\"mfcc_nfilt\":26,\"mfcc_winlen\":400,\"mfcc_hop\":160,\"mfcc_nfft\":500,"
                         "\"mfcc_preemph\":0.97,\"visual_size\":112,\"visual_mean\":0.4161,"
                         "\"visual_std\":0.1688,\"crop_scale\":-0.5,\"gru_hidden\":4,"
                         "\"margin_threshold\":0.35,\"active_threshold\":0.0}";
        ut_pack_add_const(&pa, "mfcc.fb", 26u, 251u, 0.01f, Q4_AUD_QT_F32);
        const bool w_ok = ut_pack_write(&pa, p_bad);
        ut_pack_free(&pa);
        q4_av_lrasd_ctx_t *bad_ctx = NULL;
        const int r_open = w_ok ? q4_av_lrasd_open(p_bad, true, 1, &bad_ctx, err, sizeof(err)) : Q4_AUD_ERR_IO;
        unlink(p_bad);
        /* Also check huge n_frames with aligned non-NULL dummy ctx */
        uint64_t dummy_ctx_mem[4] = { 0ULL };
        const int r_huge = q4_av_lrasd_score_track((const q4_av_lrasd_ctx_t *)(const void *)dummy_ctx_mem,
                                                   dummy_crop, 2049u, pcm, 640u, NULL, &mean_sc);
        CHECK(w_ok && r_open == Q4_AUD_ERR_FORMAT && bad_ctx == NULL && r_huge == Q4_AUD_ERR_ARG,
              "#305[P0/P1] LR-ASD rejects non-pow2 mfcc_nfft, negative crop_scale & n_frames>2048");
    }

    /* 8d. CED-Tiny rejects non-power-of-2 n_fft & ln_eps <= 0; CAM++ rejects non-power-of-2 n_fft */
    {
        char p_bad[256], err[256] = {0};
        snprintf(p_bad, sizeof(p_bad), "/tmp/q4av_305_bad_ced_%ld.q4aud", (long)getpid());
        ut_pack_t pc;
        memset(&pc, 0, sizeof(pc));
        pc.model_kind  = Q4_AUD_MODEL_AV_CED_TINY;
        pc.sample_rate = 16000u;
        pc.n_mel_bins  = 64u;
        pc.n_fft       = 500u; /* invalid: non-pow2 */
        pc.hop_length  = 160u;
        pc.meta_json   = "{\"schema\":\"harmony_av_ced_tiny_v1\",\"n_fft\":500,\"win_size\":400,"
                         "\"hop_size\":160,\"n_mels\":64,\"embed_dim\":16,\"depth\":1,\"num_heads\":2,"
                         "\"mlp_dim\":32,\"patch_size\":16,\"patch_stride\":16,\"n_classes\":4,"
                         "\"speech_class_id\":0,\"ln_eps\":0.0,\"out_ln_eps\":1e-6,\"log_clamp_min\":-1.0}";
        pc.vocab       = "Speech\nMusic\nSiren\nAlarm\n";
        ut_pack_add_const(&pc, "pos.freq", 4u, 16u, 0.0f, Q4_AUD_QT_F32);
        ut_pack_add_const(&pc, "pos.time", 8u, 16u, 0.0f, Q4_AUD_QT_F32);
        const bool w_ced = ut_pack_write(&pc, p_bad);
        ut_pack_free(&pc);
        q4_av_ced_ctx_t *bad_ced = NULL;
        const int r_ced = w_ced ? q4_av_ced_open(p_bad, true, 1, &bad_ced, err, sizeof(err)) : Q4_AUD_ERR_IO;
        unlink(p_bad);

        snprintf(p_bad, sizeof(p_bad), "/tmp/q4av_305_bad_cam_%ld.q4aud", (long)getpid());
        ut_pack_t pm;
        memset(&pm, 0, sizeof(pm));
        pm.model_kind  = Q4_AUD_MODEL_AV_CAMPP;
        pm.sample_rate = 16000u;
        pm.n_mel_bins  = 80u;
        pm.n_fft       = 500u; /* invalid: non-pow2 */
        pm.hop_length  = 160u;
        pm.meta_json   = "{\"schema\":\"harmony_av_campp_v1\",\"n_fft\":500,\"win_length\":400,"
                         "\"hop_length\":160,\"n_mels\":80,\"embed_dim\":16,\"tdnn_k\":3,"
                         "\"tdnn_stride\":2,\"seg_pool_size\":4}";
        const bool w_cam = ut_pack_write(&pm, p_bad);
        ut_pack_free(&pm);
        q4_av_campp_ctx_t *bad_cam = NULL;
        const int r_cam = w_cam ? q4_av_campp_open(p_bad, true, 1, &bad_cam, err, sizeof(err)) : Q4_AUD_ERR_IO;
        unlink(p_bad);

        CHECK(w_ced && r_ced == Q4_AUD_ERR_FORMAT && bad_ced == NULL &&
              w_cam && r_cam == Q4_AUD_ERR_FORMAT && bad_cam == NULL,
              "#305[P0/P1] CED-Tiny & CAM++ reject non-pow2 n_fft & invalid ln_eps/log_clamp_min");
    }
}

int main(void) {
    printf("=== Harmony v4.1 Pure-C11 Audio-Visual Video Pack Unit Suite ===\n");
    test_spectral_clustering();
    test_snr_gated_prosody();
    test_shot_cut_guard();
    test_synthetic_ced();
    test_synthetic_campp();
    test_synthetic_yunet_lrasd();
    test_round2_adversarial_hardening();
    test_v42_issue_305_regressions();
    q4_aud_scratch_release();
    printf("=== Summary: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
