/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_av_video_cli.c — Standalone Pure-C11 CLI (`q4-av-video`) for Harmony v4.1
 *                     Audio-Visual Video Understanding Engine
 *
 * Modes:
 *   1. Full audio / audio-visual timeline:
 *        q4-av-video --wav <in.wav> [--ced <ced.q4aud>] --campp <campp.q4aud>
 *                    [--yunet <yunet.q4aud> --lrasd <lrasd.q4aud>
 *                     --burst <spk_id>:<t_ms>:<w>x<h>x<ch>:<raw_frames.bin> ...]
 *                    [--video-raw <w>x<h>x<ch>:<25fps_raw.bin>] [--bgr]
 *                    [--max-speakers 4] [--threads 4] [--json <out.json>]
 *   2. Direct component parity probes (for strict C11 vs PyTorch/ONNX verification):
 *        q4-av-video --probe-ced   --ced <ced.q4aud> --wav <in.wav> [--start-ms 0] [--dur-ms 4000] --dump-f32 <out.f32>
 *        q4-av-video --probe-campp --campp <campp.q4aud> --wav <in.wav> [--start-ms 0] [--dur-ms 3000] --dump-f32 <out.f32>
 *        q4-av-video --probe-yunet --yunet <yunet.q4aud> --frame <w>x<h>x3:<raw.bin> [--bgr]
 *        q4-av-video --probe-lrasd --lrasd <lrasd.q4aud> --wav <in.wav> --crops <n_frames>:<112x112_u8.bin> --dump-f32 <out.f32>
 *
 * Zero hardcoded paths, zero /tmp defaults, 0 MB idle RAM after close.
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

#define AV_CLI_MAX_DIM    8192u
#define AV_CLI_MAX_FRAMES 60000u

static inline float av_cli_json_f32(float v) {
    return isfinite(v) ? v : 0.0f;
}

static bool av_cli_mul_size_ok(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage:\n"
            "  %s --wav <in.wav> --campp <campp.q4aud> [options]\n"
            "Options:\n"
            "  --ced <path.q4aud>         CED-Tiny event tagger + speech-VAD gate\n"
            "  --campp <path.q4aud>       3D-Speaker CAM++ speaker embedder\n"
            "  --facedet <path.q4aud>     metrika-labs/FaceDetector-small Apache-2.0 (alias: --yunet)\n"
            "  --lrasd <path.q4aud>       LR-ASD active speaker scorer\n"
            "  --video-raw WxHxC:path     Raw 25 fps video frames for cluster-anchored 2x1.0s bursts\n"
            "  --burst SPK:TMS:WxHxC:path Explicit 1.0s burst raw frames (repeatable, max 16)\n"
            "  --bgr                      Raw frames are BGR (default: RGB)\n"
            "  --max-speakers N           Max spectral clusters (default: 4)\n"
            "  --threads N                Worker threads (default: 4)\n"
            "  --json <out.json>          Write JSON timeline to path (stdout if omitted)\n"
            "  --no-sha256                Skip full SHA-256 verification (testing only)\n"
            "Direct Parity Probes:\n"
            "  --probe-ced   --ced <p> --wav <w> [--start-ms M] [--dur-ms D] [--dump-f32 <out>]\n"
            "  --probe-campp --campp <p> --wav <w> [--start-ms M] [--dur-ms D] [--dump-f32 <out>]\n"
            "  --probe-yunet --yunet <p> --frame WxHx3:path [--bgr]\n"
            "  --probe-lrasd --lrasd <p> --wav <w> --crops N:path [--start-ms M] [--dump-f32 <out>]\n",
            prog ? prog : "q4-av-video");
}

static uint8_t *read_whole_file(const char *path, size_t *out_sz) {
    if (out_sz) *out_sz = 0u;
    if (!path || !path[0]) return NULL;
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz <= 0 || sz > 512L * 1024L * 1024L) { fclose(fp); return NULL; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return NULL; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(fp); return NULL; }
    if (fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) { free(buf); fclose(fp); return NULL; }
    fclose(fp);
    if (out_sz) *out_sz = (size_t)sz;
    return buf;
}

static bool write_f32_file(const char *path, const float *data, size_t n) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return false;
    const bool ok = (fwrite(data, sizeof(float), n, fp) == n);
    fclose(fp);
    return ok;
}

static bool load_wav_16k(const char *path, float **out_pcm, size_t *out_n) {
    q4_aud_wav_t wav;
    if (q4_aud_wav_read_mono(path, &wav) != Q4_AUD_OK) return false;
    if (wav.sample_rate == 16000u) {
        *out_pcm = wav.samples;
        *out_n   = wav.n_samples;
        return true;
    }
    float *res = NULL;
    size_t rn  = 0u;
    int rc = q4_aud_resample_linear(wav.samples, wav.n_samples, wav.sample_rate, 16000u, &res, &rn);
    free(wav.samples);
    if (rc != Q4_AUD_OK) return false;
    *out_pcm = res;
    *out_n   = rn;
    return true;
}

static void json_escape_print(FILE *fp, const char *s) {
    fputc('"', fp);
    if (s) {
        for (; *s; s++) {
            const unsigned char c = (unsigned char)*s;
            if (c == '"' || c == '\\') { fputc('\\', fp); fputc((int)c, fp); }
            else if (c == '\n') { fputs("\\n", fp); }
            else if (c == '\r') { fputs("\\r", fp); }
            else if (c == '\t') { fputs("\\t", fp); }
            else if (c >= 0x20u) { fputc((int)c, fp); }
        }
    }
    fputc('"', fp);
}

static void fmt_mmss(uint32_t ms, char out[16]) {
    const uint64_t sec = ((uint64_t)ms + 500ULL) / 1000ULL;
    snprintf(out, 16u, "%02llu:%02llu", (unsigned long long)(sec / 60ULL), (unsigned long long)(sec % 60ULL));
}

static size_t av_cli_ms_to_16k(uint32_t ms, size_t max_samples) {
    const uint64_t s = ((uint64_t)ms * 16000ULL) / 1000ULL;
    return (s >= (uint64_t)max_samples) ? max_samples : (size_t)s;
}

static bool parse_wxhxc_path(const char *spec, uint32_t *w, uint32_t *h, uint32_t *c, const char **out_path) {
    if (!spec) return false;
    const char *colon = strchr(spec, ':');
    if (!colon || colon[1] == '\0') return false;
    unsigned uw = 0u, uh = 0u, uc = 0u;
    if (sscanf(spec, "%ux%ux%u", &uw, &uh, &uc) != 3) return false;
    if (uw == 0u || uh == 0u || (uc != 1u && uc != 3u)) return false;
    *w = uw; *h = uh; *c = uc; *out_path = colon + 1;
    return true;
}

typedef struct burst_spec_s {
    uint32_t    speaker_id;
    uint32_t    t_ms;
    uint32_t    w, h, ch;
    const char *path;
} burst_spec_t;

static bool parse_burst_spec(const char *spec, burst_spec_t *out) {
    if (!spec || !out) return false;
    const char *c1 = strchr(spec, ':');
    if (!c1) return false;
    const char *c2 = strchr(c1 + 1, ':');
    if (!c2) return false;
    unsigned spk = 0u, tms = 0u;
    if (sscanf(spec, "%u:%u", &spk, &tms) != 2) return false;
    out->speaker_id = spk;
    out->t_ms       = tms;
    return parse_wxhxc_path(c2 + 1, &out->w, &out->h, &out->ch, &out->path);
}

int main(int argc, char **argv) {
    const char *wav_path      = NULL;
    const char *ced_path      = NULL;
    const char *campp_path    = NULL;
    const char *yunet_path    = NULL;
    const char *lrasd_path    = NULL;
    const char *json_out_path = NULL;
    const char *video_raw_arg = NULL;
    const char *frame_arg     = NULL;
    const char *crops_arg     = NULL;
    const char *dump_f32_path = NULL;
    bool verify_sha           = true;
    bool is_bgr               = false;
    bool probe_ced            = false;
    bool probe_campp          = false;
    bool probe_yunet          = false;
    bool probe_lrasd          = false;
    uint32_t max_speakers     = 4u;
    int      n_threads        = 4;
    uint32_t start_ms         = 0u;
    uint32_t dur_ms           = 0u;
    burst_spec_t bursts[16];
    uint32_t n_burst_specs    = 0u;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--wav") == 0 && i + 1 < argc) {
            wav_path = argv[++i];
        } else if (strcmp(argv[i], "--ced") == 0 && i + 1 < argc) {
            ced_path = argv[++i];
        } else if (strcmp(argv[i], "--campp") == 0 && i + 1 < argc) {
            campp_path = argv[++i];
        } else if ((strcmp(argv[i], "--facedet") == 0 || strcmp(argv[i], "--yunet") == 0) && i + 1 < argc) {
            yunet_path = argv[++i];
        } else if (strcmp(argv[i], "--lrasd") == 0 && i + 1 < argc) {
            lrasd_path = argv[++i];
        } else if (strcmp(argv[i], "--json") == 0 && i + 1 < argc) {
            json_out_path = argv[++i];
        } else if (strcmp(argv[i], "--video-raw") == 0 && i + 1 < argc) {
            video_raw_arg = argv[++i];
        } else if (strcmp(argv[i], "--burst") == 0 && i + 1 < argc) {
            if (n_burst_specs < 16u && parse_burst_spec(argv[++i], &bursts[n_burst_specs])) {
                n_burst_specs++;
            } else {
                fprintf(stderr, "Invalid --burst spec\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--frame") == 0 && i + 1 < argc) {
            frame_arg = argv[++i];
        } else if (strcmp(argv[i], "--crops") == 0 && i + 1 < argc) {
            crops_arg = argv[++i];
        } else if (strcmp(argv[i], "--dump-f32") == 0 && i + 1 < argc) {
            dump_f32_path = argv[++i];
        } else if (strcmp(argv[i], "--max-speakers") == 0 && i + 1 < argc) {
            max_speakers = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            n_threads = (int)strtol(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--start-ms") == 0 && i + 1 < argc) {
            start_ms = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--dur-ms") == 0 && i + 1 < argc) {
            dur_ms = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--bgr") == 0) {
            is_bgr = true;
        } else if (strcmp(argv[i], "--no-sha256") == 0) {
            verify_sha = false;
        } else if (strcmp(argv[i], "--probe-ced") == 0) {
            probe_ced = true;
        } else if (strcmp(argv[i], "--probe-campp") == 0) {
            probe_campp = true;
        } else if (strcmp(argv[i], "--probe-facedet") == 0 || strcmp(argv[i], "--probe-yunet") == 0) {
            probe_yunet = true;
        } else if (strcmp(argv[i], "--probe-lrasd") == 0) {
            probe_lrasd = true;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    char err[256] = {0};

    /* ---- Probe 1: CED-Tiny ---- */
    if (probe_ced) {
        if (!ced_path || !wav_path) { fprintf(stderr, "--probe-ced requires --ced and --wav\n"); return 2; }
        float *pcm = NULL; size_t n_pcm = 0u;
        if (!load_wav_16k(wav_path, &pcm, &n_pcm)) { fprintf(stderr, "Failed reading wav\n"); return 1; }
        size_t s0 = av_cli_ms_to_16k(start_ms, n_pcm);
        if (s0 >= n_pcm) s0 = 0u;
        size_t s1 = n_pcm;
        if (dur_ms > 0u) {
            const uint64_t span = ((uint64_t)dur_ms * 16000ULL) / 1000ULL;
            s1 = (span < (uint64_t)(n_pcm - s0)) ? (s0 + (size_t)span) : n_pcm;
        }
        q4_av_ced_ctx_t *ced = NULL;
        if (q4_av_ced_open(ced_path, verify_sha, n_threads, &ced, err, sizeof(err)) != Q4_AUD_OK) {
            fprintf(stderr, "CED open error: %s\n", err);
            free(pcm);
            return 1;
        }
        const uint32_t nc = q4_av_ced_num_classes(ced);
        if (nc == 0u || nc > 8192u) {
            fprintf(stderr, "Invalid CED class count: %u\n", nc);
            free(pcm);
            q4_av_ced_close(ced);
            return 1;
        }
        float *logits = (float *)calloc((size_t)nc, sizeof(float));
        float *probs  = (float *)calloc((size_t)nc, sizeof(float));
        int rc = (logits && probs) ? q4_av_ced_infer_window(ced, pcm + s0, s1 - s0, logits, probs) : Q4_AUD_ERR_OOM;
        if (rc == Q4_AUD_OK) {
            if (dump_f32_path && !write_f32_file(dump_f32_path, logits, nc)) {
                fprintf(stderr, "Failed writing %s\n", dump_f32_path);
                rc = Q4_AUD_ERR_IO;
            }
            /* Print top-5 classes */
            printf("{\"n_classes\":%u,\"top5\":[", nc);
            bool used[8192];
            memset(used, 0, sizeof(used));
            for (int k = 0; k < 5 && (uint32_t)k < nc; k++) {
                uint32_t bi = UINT32_MAX; float bp = -1.0f;
                for (uint32_t c = 0u; c < nc; c++) {
                    const float pc = av_cli_json_f32(probs[c]);
                    if (!used[c] && (bi == UINT32_MAX || pc > bp)) { bp = pc; bi = c; }
                }
                if (bi == UINT32_MAX) break;
                used[bi] = true;
                printf("%s{\"id\":%u,\"label\":", k ? "," : "", bi);
                json_escape_print(stdout, q4_av_ced_label(ced, bi));
                printf(",\"prob\":%.6f,\"logit\":%.6f}", av_cli_json_f32(probs[bi]), av_cli_json_f32(logits[bi]));
            }
            printf("]}\n");
        }
        free(logits); free(probs); free(pcm);
        q4_av_ced_close(ced);
        return (rc == Q4_AUD_OK) ? 0 : 1;
    }

    /* ---- Probe 2: CAM++ ---- */
    if (probe_campp) {
        if (!campp_path || !wav_path) { fprintf(stderr, "--probe-campp requires --campp and --wav\n"); return 2; }
        float *pcm = NULL; size_t n_pcm = 0u;
        if (!load_wav_16k(wav_path, &pcm, &n_pcm)) { fprintf(stderr, "Failed reading wav\n"); return 1; }
        size_t s0 = av_cli_ms_to_16k(start_ms, n_pcm);
        if (s0 >= n_pcm) s0 = 0u;
        size_t s1 = n_pcm;
        if (dur_ms > 0u) {
            const uint64_t span = ((uint64_t)dur_ms * 16000ULL) / 1000ULL;
            s1 = (span < (uint64_t)(n_pcm - s0)) ? (s0 + (size_t)span) : n_pcm;
        }
        q4_av_campp_ctx_t *cam = NULL;
        if (q4_av_campp_open(campp_path, verify_sha, n_threads, &cam, err, sizeof(err)) != Q4_AUD_OK) {
            fprintf(stderr, "CAM++ open error: %s\n", err);
            free(pcm);
            return 1;
        }
        const uint32_t dim = q4_av_campp_embed_dim(cam);
        if (dim == 0u) {
            fprintf(stderr, "Invalid CAM++ embed_dim: 0\n");
            free(pcm);
            q4_av_campp_close(cam);
            return 1;
        }
        float *emb = (float *)calloc((size_t)dim, sizeof(float));
        int rc = emb ? q4_av_campp_embed(cam, pcm + s0, s1 - s0, true, emb, dim) : Q4_AUD_ERR_OOM;
        if (rc == Q4_AUD_OK) {
            if (dump_f32_path && !write_f32_file(dump_f32_path, emb, dim)) rc = Q4_AUD_ERR_IO;
            printf("{\"embed_dim\":%u,\"first5\":[%.6f,%.6f,%.6f,%.6f,%.6f]}\n",
                   dim,
                   av_cli_json_f32(emb[0]),
                   dim > 1u ? av_cli_json_f32(emb[1]) : 0.0f,
                   dim > 2u ? av_cli_json_f32(emb[2]) : 0.0f,
                   dim > 3u ? av_cli_json_f32(emb[3]) : 0.0f,
                   dim > 4u ? av_cli_json_f32(emb[4]) : 0.0f);
        }
        free(emb); free(pcm);
        q4_av_campp_close(cam);
        return (rc == Q4_AUD_OK) ? 0 : 1;
    }

    /* ---- Probe 3: YuNet ---- */
    if (probe_yunet) {
        if (!yunet_path || !frame_arg) { fprintf(stderr, "--probe-yunet requires --yunet and --frame\n"); return 2; }
        uint32_t fw = 0u, fh = 0u, fc = 0u;
        const char *fpath = NULL;
        if (!parse_wxhxc_path(frame_arg, &fw, &fh, &fc, &fpath) ||
            fc != 3u || fw == 0u || fw > AV_CLI_MAX_DIM || fh == 0u || fh > AV_CLI_MAX_DIM) {
            fprintf(stderr, "Invalid --frame spec (need WxHx3:path)\n");
            return 2;
        }
        size_t fwh = 0u, need_f = 0u;
        if (!av_cli_mul_size_ok((size_t)fw, (size_t)fh, &fwh) ||
            !av_cli_mul_size_ok(fwh, 3u, &need_f)) {
            fprintf(stderr, "Frame dimensions overflow\n");
            return 2;
        }
        size_t fsz = 0u;
        uint8_t *raw = read_whole_file(fpath, &fsz);
        if (!raw || fsz < need_f) {
            free(raw);
            fprintf(stderr, "Failed reading frame %s\n", fpath);
            return 1;
        }
        q4_av_yunet_ctx_t *yn = NULL;
        if (q4_av_yunet_open(yunet_path, verify_sha, n_threads, &yn, err, sizeof(err)) != Q4_AUD_OK) {
            fprintf(stderr, "YuNet open error: %s\n", err);
            free(raw);
            return 1;
        }
        q4_av_face_det_t dets[32];
        uint32_t nd = 0u;
        int rc = q4_av_yunet_detect(yn, raw, fw, fh, is_bgr, 0.0f, 0.0f, dets, 32u, &nd);
        free(raw);
        if (rc == Q4_AUD_OK) {
            printf("{\"n_faces\":%u,\"faces\":[", nd);
            for (uint32_t i = 0u; i < nd; i++) {
                printf("%s{\"x\":%.4f,\"y\":%.4f,\"w\":%.4f,\"h\":%.4f,\"score\":%.6f,\"lm\":[%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f]}",
                       i ? "," : "",
                       av_cli_json_f32(dets[i].x), av_cli_json_f32(dets[i].y),
                       av_cli_json_f32(dets[i].w), av_cli_json_f32(dets[i].h),
                       av_cli_json_f32(dets[i].score),
                       av_cli_json_f32(dets[i].lm[0]), av_cli_json_f32(dets[i].lm[1]),
                       av_cli_json_f32(dets[i].lm[2]), av_cli_json_f32(dets[i].lm[3]),
                       av_cli_json_f32(dets[i].lm[4]), av_cli_json_f32(dets[i].lm[5]),
                       av_cli_json_f32(dets[i].lm[6]), av_cli_json_f32(dets[i].lm[7]),
                       av_cli_json_f32(dets[i].lm[8]), av_cli_json_f32(dets[i].lm[9]));
            }
            printf("]}\n");
        }
        q4_av_yunet_close(yn);
        return (rc == Q4_AUD_OK) ? 0 : 1;
    }

    /* ---- Probe 4: LR-ASD ---- */
    if (probe_lrasd) {
        if (!lrasd_path || !wav_path || !crops_arg) {
            fprintf(stderr, "--probe-lrasd requires --lrasd, --wav, and --crops N:path\n");
            return 2;
        }
        const char *colon = strchr(crops_arg, ':');
        if (!colon || colon[1] == '\0') { fprintf(stderr, "Invalid --crops spec\n"); return 2; }
        uint32_t nf = (uint32_t)strtoul(crops_arg, NULL, 10);
        size_t need_c = 0u;
        if (nf == 0u || nf > AV_CLI_MAX_FRAMES ||
            !av_cli_mul_size_ok((size_t)nf, 112u * 112u, &need_c)) {
            fprintf(stderr, "Invalid --crops frame count\n");
            return 2;
        }
        size_t csz = 0u;
        uint8_t *crops = read_whole_file(colon + 1, &csz);
        if (!crops || csz < need_c) {
            free(crops);
            fprintf(stderr, "Failed reading crops\n");
            return 1;
        }
        float *pcm = NULL; size_t n_pcm = 0u;
        if (!load_wav_16k(wav_path, &pcm, &n_pcm)) { free(crops); fprintf(stderr, "Failed reading wav\n"); return 1; }
        size_t s0 = av_cli_ms_to_16k(start_ms, n_pcm);
        if (s0 >= n_pcm) s0 = 0u;
        const uint64_t span = (uint64_t)nf * 640ULL;
        size_t s1 = (span < (uint64_t)(n_pcm - s0)) ? (s0 + (size_t)span) : n_pcm;

        q4_av_lrasd_ctx_t *asd = NULL;
        if (q4_av_lrasd_open(lrasd_path, verify_sha, n_threads, &asd, err, sizeof(err)) != Q4_AUD_OK) {
            fprintf(stderr, "LR-ASD open error: %s\n", err);
            free(crops); free(pcm);
            return 1;
        }
        float *fscores = (float *)calloc((size_t)nf, sizeof(float));
        float mean_sc = 0.0f;
        int rc = fscores ? q4_av_lrasd_score_track(asd, crops, nf, pcm + s0, s1 - s0, fscores, &mean_sc) : Q4_AUD_ERR_OOM;
        if (rc == Q4_AUD_OK) {
            if (dump_f32_path && !write_f32_file(dump_f32_path, fscores, nf)) rc = Q4_AUD_ERR_IO;
            printf("{\"n_frames\":%u,\"mean_score\":%.6f}\n", nf, av_cli_json_f32(mean_sc));
        }
        free(fscores); free(crops); free(pcm);
        q4_av_lrasd_close(asd);
        return (rc == Q4_AUD_OK) ? 0 : 1;
    }

    /* ---- Full Audio-Visual Pipeline ---- */
    if (!wav_path || !campp_path) {
        print_usage(argv[0]);
        return 2;
    }
    float *pcm = NULL;
    size_t n_pcm = 0u;
    if (!load_wav_16k(wav_path, &pcm, &n_pcm)) {
        fprintf(stderr, "Failed reading WAV: %s\n", wav_path);
        return 1;
    }

    q4_av_ced_ctx_t *ced = NULL;
    if (ced_path) {
        if (q4_av_ced_open(ced_path, verify_sha, n_threads, &ced, err, sizeof(err)) != Q4_AUD_OK) {
            fprintf(stderr, "CED open error: %s\n", err);
            free(pcm);
            return 1;
        }
    }
    q4_av_campp_ctx_t *campp = NULL;
    if (q4_av_campp_open(campp_path, verify_sha, n_threads, &campp, err, sizeof(err)) != Q4_AUD_OK) {
        fprintf(stderr, "CAM++ open error: %s\n", err);
        q4_av_ced_close(ced);
        free(pcm);
        return 1;
    }

    q4_av_diarize_cfg_t dcfg;
    q4_av_diarize_cfg_default(&dcfg);
    dcfg.max_speakers = max_speakers;
    if (ced) dcfg.speech_prob_thr = q4_av_ced_speech_vad_threshold(ced);

    q4_av_diarize_result_t dres;
    int rc = q4_av_diarize_audio(ced, campp, pcm, n_pcm, 16000u, &dcfg, &dres);
    /* Reclaim audio model mmaps before opening visual models (0 MB idle RAM) */
    q4_av_ced_close(ced);
    q4_av_campp_close(campp);
    if (rc != Q4_AUD_OK) {
        fprintf(stderr, "Diarization failed (rc=%d)\n", rc);
        free(pcm);
        return 1;
    }

    /* Optional Tier-1 YuNet + Tier-2 Cluster-Anchored 2x1.0s Micro-Burst LR-ASD */
    q4_av_burst_result_t burst_res[16];
    uint32_t n_burst_res = 0u;

    if (yunet_path && lrasd_path && (n_burst_specs > 0u || video_raw_arg != NULL)) {
        q4_av_yunet_ctx_t *yn = NULL;
        q4_av_lrasd_ctx_t *asd = NULL;
        if (q4_av_yunet_open(yunet_path, verify_sha, n_threads, &yn, err, sizeof(err)) != Q4_AUD_OK ||
            q4_av_lrasd_open(lrasd_path, verify_sha, n_threads, &asd, err, sizeof(err)) != Q4_AUD_OK) {
            fprintf(stderr, "Visual ASD open error: %s\n", err);
            q4_av_yunet_close(yn);
            q4_av_lrasd_close(asd);
            q4_av_diarize_result_free(&dres);
            free(pcm);
            return 1;
        }

        /* Explicit bursts */
        for (uint32_t bi = 0u; bi < n_burst_specs && n_burst_res < 16u; bi++) {
            size_t bwh = 0u, fbytes = 0u;
            if (bursts[bi].w == 0u || bursts[bi].w > AV_CLI_MAX_DIM ||
                bursts[bi].h == 0u || bursts[bi].h > AV_CLI_MAX_DIM ||
                (bursts[bi].ch != 1u && bursts[bi].ch != 3u) ||
                !av_cli_mul_size_ok((size_t)bursts[bi].w, (size_t)bursts[bi].h, &bwh) ||
                !av_cli_mul_size_ok(bwh, (size_t)bursts[bi].ch, &fbytes) || fbytes == 0u) {
                continue;
            }
            size_t bsz = 0u;
            uint8_t *raw = read_whole_file(bursts[bi].path, &bsz);
            if (!raw || bsz < fbytes) { free(raw); continue; }
            size_t nf_sz = bsz / fbytes;
            if (nf_sz > (size_t)AV_CLI_MAX_FRAMES) nf_sz = (size_t)AV_CLI_MAX_FRAMES;
            const uint32_t nf = (uint32_t)nf_sz;
            size_t a0 = av_cli_ms_to_16k(bursts[bi].t_ms, n_pcm);
            if (a0 >= n_pcm) a0 = 0u;
            const uint64_t bspan = (uint64_t)nf * 640ULL;
            size_t a1 = (bspan < (uint64_t)(n_pcm - a0)) ? (a0 + (size_t)bspan) : n_pcm;
            if (q4_av_attribute_burst(yn, asd, raw, nf, bursts[bi].w, bursts[bi].h, bursts[bi].ch, is_bgr,
                                      pcm + a0, a1 - a0, bursts[bi].speaker_id, &burst_res[n_burst_res]) == Q4_AUD_OK) {
                n_burst_res++;
            }
            free(raw);
        }

        /* Automatic Cluster-Anchored 2x1.0s Micro-Burst from full 25 fps raw video */
        if (video_raw_arg && n_burst_specs == 0u) {
            uint32_t vw = 0u, vh = 0u, vc = 0u;
            const char *vpath = NULL;
            size_t vwh = 0u, fbytes = 0u;
            if (parse_wxhxc_path(video_raw_arg, &vw, &vh, &vc, &vpath) &&
                vw > 0u && vw <= AV_CLI_MAX_DIM && vh > 0u && vh <= AV_CLI_MAX_DIM &&
                (vc == 1u || vc == 3u) &&
                av_cli_mul_size_ok((size_t)vw, (size_t)vh, &vwh) &&
                av_cli_mul_size_ok(vwh, (size_t)vc, &fbytes) && fbytes > 0u) {
                size_t vsz = 0u;
                uint8_t *vraw = read_whole_file(vpath, &vsz);
                size_t tf_sz = vraw ? (vsz / fbytes) : 0u;
                if (tf_sz > (size_t)AV_CLI_MAX_FRAMES) tf_sz = (size_t)AV_CLI_MAX_FRAMES;
                const uint32_t total_f = (uint32_t)tf_sz;
                if (vraw && total_f >= 25u) {
                    /* Pick the longest clean turn for each discovered speaker (up to 4 speakers) */
                    for (uint32_t spk = 1u; spk <= dres.n_speakers && n_burst_res < 16u; spk++) {
                        int32_t best_t = -1;
                        uint32_t best_dur = 0u;
                        for (uint32_t ti = 0u; ti < dres.n_turns; ti++) {
                            if (dres.turns[ti].speaker_id == spk) {
                                const uint32_t dur = dres.turns[ti].end_ms - dres.turns[ti].start_ms;
                                if (dur > best_dur) { best_dur = dur; best_t = (int32_t)ti; }
                            }
                        }
                        if (best_t < 0) continue;
                        const uint32_t mid_ms = dres.turns[best_t].start_ms + best_dur / 2u;
                        const uint32_t start_b_ms = (mid_ms > 500u) ? (mid_ms - 500u) : 0u;
                        uint32_t f0 = (uint32_t)(((uint64_t)start_b_ms * 25ULL) / 1000ULL);
                        if (f0 + 25u > total_f) f0 = total_f - 25u;
                        size_t a0 = (size_t)f0 * 640u;
                        size_t a1 = a0 + 25u * 640u;
                        if (a0 >= n_pcm) a0 = 0u;
                        if (a1 > n_pcm) a1 = n_pcm;
                        if (q4_av_attribute_burst(yn, asd, vraw + (size_t)f0 * fbytes, 25u,
                                                  vw, vh, vc, is_bgr,
                                                  pcm + a0, a1 - a0, spk, &burst_res[n_burst_res]) == Q4_AUD_OK) {
                            n_burst_res++;
                        }
                    }
                }
                free(vraw);
            }
        }

        q4_av_bind_turns_with_bursts(dres.turns, dres.n_turns, burst_res, n_burst_res);
        q4_av_yunet_close(yn);
        q4_av_lrasd_close(asd);
    }

    /* Emit clean JSON timeline + formatted human-readable lines */
    FILE *jfp = json_out_path ? fopen(json_out_path, "wb") : stdout;
    if (!jfp) {
        fprintf(stderr, "Failed opening JSON output %s\n", json_out_path);
        q4_av_diarize_result_free(&dres);
        free(pcm);
        return 1;
    }

    fprintf(jfp, "{\n");
    fprintf(jfp, "  \"duration_ms\": %llu,\n", (unsigned long long)((n_pcm * 1000ULL) / 16000ULL));
    fprintf(jfp, "  \"n_speakers\": %u,\n", dres.n_speakers);
    fprintf(jfp, "  \"noise_floor_db\": %.2f,\n", av_cli_json_f32(dres.noise_floor_db));
    fprintf(jfp, "  \"turns\": [\n");
    for (uint32_t i = 0u; i < dres.n_turns; i++) {
        const q4_av_turn_t *t = &dres.turns[i];
        char s_mm[16], e_mm[16];
        fmt_mmss(t->start_ms, s_mm);
        fmt_mmss(t->end_ms, e_mm);
        char line[320];
        size_t lp = 0u;
        int nw = snprintf(line, sizeof(line), "[%s-%s | Speaker %u", s_mm, e_mm, t->speaker_id);
        lp = (nw > 0 && (size_t)nw < sizeof(line)) ? (size_t)nw : sizeof(line);
        if (t->visual_pos[0] && t->visual_x_pct >= 0 && lp < sizeof(line)) {
            nw = snprintf(line + lp, sizeof(line) - lp, " (%s, x=%d%%)", t->visual_pos, t->visual_x_pct);
            lp = (nw > 0 && (size_t)nw < sizeof(line) - lp) ? (lp + (size_t)nw) : sizeof(line);
        }
        if (t->events[0] && lp < sizeof(line)) {
            nw = snprintf(line + lp, sizeof(line) - lp, " | event: %s", t->events);
            lp = (nw > 0 && (size_t)nw < sizeof(line) - lp) ? (lp + (size_t)nw) : sizeof(line);
        }
        if (t->prosody.delivery[0] && lp < sizeof(line)) {
            nw = snprintf(line + lp, sizeof(line) - lp, " | prosody: %s (%.1f dB)",
                          t->prosody.delivery, av_cli_json_f32(t->prosody.snr_db));
            lp = (nw > 0 && (size_t)nw < sizeof(line) - lp) ? (lp + (size_t)nw) : sizeof(line);
        }
        if (lp < sizeof(line)) (void)snprintf(line + lp, sizeof(line) - lp, "]");

        fprintf(jfp, "    {\"start_ms\":%u,\"end_ms\":%u,\"speaker_id\":%u,\"speech_prob\":%.4f,"
                     "\"rms_db\":%.2f,\"snr_db\":%.2f,\"z_score\":%.2f,\"snr_suppressed\":%s,"
                     "\"delivery\":",
                t->start_ms, t->end_ms, t->speaker_id, av_cli_json_f32(t->speech_prob),
                av_cli_json_f32(t->prosody.rms_db), av_cli_json_f32(t->prosody.snr_db),
                av_cli_json_f32(t->prosody.z_score),
                t->prosody.snr_suppressed ? "true" : "false");
        json_escape_print(jfp, t->prosody.delivery);
        fprintf(jfp, ",\"events\":");
        json_escape_print(jfp, t->events);
        fprintf(jfp, ",\"visual_pos\":");
        json_escape_print(jfp, t->visual_pos);
        fprintf(jfp, ",\"visual_x_pct\":%d,\"visual_margin\":%.3f,\"formatted\":",
                t->visual_x_pct, av_cli_json_f32(t->visual_margin));
        json_escape_print(jfp, line);
        fprintf(jfp, "}%s\n", (i + 1u < dres.n_turns) ? "," : "");
    }
    fprintf(jfp, "  ],\n  \"windows\": [\n");
    for (uint32_t i = 0u; i < dres.n_windows; i++) {
        fprintf(jfp, "    {\"start_ms\":%u,\"end_ms\":%u,\"speaker_id\":%u,\"speech_prob\":%.4f}%s\n",
                dres.windows[i].start_ms, dres.windows[i].end_ms,
                dres.windows[i].speaker_id, av_cli_json_f32(dres.windows[i].speech_prob),
                (i + 1u < dres.n_windows) ? "," : "");
    }
    fprintf(jfp, "  ],\n  \"events\": [\n");
    for (uint32_t i = 0u; i < dres.n_events; i++) {
        const q4_av_event_span_t *ev = &dres.events[i];
        fprintf(jfp, "    {\"start_ms\":%u,\"end_ms\":%u,\"class_id\":%u,\"label\":",
                ev->start_ms, ev->end_ms, ev->class_id);
        json_escape_print(jfp, ev->label);
        fprintf(jfp, ",\"score\":%.4f,\"is_alert\":%s}%s\n",
                av_cli_json_f32(ev->score), ev->is_alert ? "true" : "false",
                (i + 1u < dres.n_events) ? "," : "");
    }
    fprintf(jfp, "  ],\n  \"bursts\": [\n");
    for (uint32_t i = 0u; i < n_burst_res; i++) {
        const q4_av_burst_result_t *b = &burst_res[i];
        fprintf(jfp, "    {\"speaker_id\":%u,\"shot_start_frame\":%u,\"shot_end_frame\":%u,"
                     "\"n_shot_cuts\":%u,\"n_faces\":%u,\"active_face_idx\":%d,"
                     "\"active_score\":%.4f,\"margin\":%.4f,\"abstained\":%s,"
                     "\"position\":",
                b->speaker_id, b->shot_start_frame, b->shot_end_frame,
                b->n_shot_cuts, b->n_faces, b->active_face_idx,
                av_cli_json_f32(b->active_score), av_cli_json_f32(b->margin),
                b->abstained ? "true" : "false");
        json_escape_print(jfp, b->position);
        fprintf(jfp, ",\"x_pct\":%d,\"faces\":[", b->x_pct);
        for (uint32_t fi = 0u; fi < b->n_faces; fi++) {
            fprintf(jfp, "%s{\"x_pct\":%d,\"position\":", fi ? "," : "", b->faces[fi].x_pct);
            json_escape_print(jfp, b->faces[fi].position);
            fprintf(jfp, ",\"asd_score\":%.4f,\"bbox\":[%.2f,%.2f,%.2f,%.2f],\"det_score\":%.4f}",
                    av_cli_json_f32(b->faces[fi].asd_score),
                    av_cli_json_f32(b->faces[fi].det.x), av_cli_json_f32(b->faces[fi].det.y),
                    av_cli_json_f32(b->faces[fi].det.w), av_cli_json_f32(b->faces[fi].det.h),
                    av_cli_json_f32(b->faces[fi].det.score));
        }
        fprintf(jfp, "]}%s\n", (i + 1u < n_burst_res) ? "," : "");
    }
    fprintf(jfp, "  ]\n}\n");

    if (json_out_path) fclose(jfp);
    q4_av_diarize_result_free(&dres);
    free(pcm);
    q4_aud_scratch_release();
    return 0;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
