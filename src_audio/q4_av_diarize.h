/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_av_diarize.h — Pure-C11 Normalized-Laplacian Spectral Eigengap Clustering,
 *                   CED-Speech-Gated VAD Diarizer & SNR-Gated Prosody Engine
 *
 * Implements:
 *   - Exact symmetric Jacobi eigensolver + eigengap K selection (K in [1..max_k])
 *   - Deterministic multi-start k-means++ on L2-normalized top-K eigenvectors
 *   - CED-Tiny Speech-gated (p >= 0.25) speaker window extraction + CAM++ embeddings
 *   - SNR-Gated Prosody (SNR >= 12 dB, |z| >= 1.5 sigma, |dRMS| >= 4.0 dB fallback for n < 5)
 */

#ifndef Q4_AV_DIARIZE_H
#define Q4_AV_DIARIZE_H

#include "q4_av_campp.h"
#include "q4_av_ced_tiny.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct q4_av_prosody_s {
    float rms_db;
    float snr_db;
    float z_score;
    float pitch_hz;
    bool  snr_suppressed;
    char  delivery[32]; /* "", "loud/animated", "quiet/soft", or "snr-suppressed" */
} q4_av_prosody_t;

typedef struct q4_av_turn_s {
    uint32_t        start_ms;
    uint32_t        end_ms;
    uint32_t        speaker_id; /* 1-based chronological speaker ID */
    float           speech_prob;
    q4_av_prosody_t prosody;
    char            events[160];       /* comma-separated overlapping allowlisted events */
    char            visual_pos[16];    /* "", "left", "right", "center" */
    int32_t         visual_x_pct;      /* -1 if unbound, else 0..100 */
    float           visual_margin;     /* ASD margin (0.0f if unbound) */
} q4_av_turn_t;

typedef struct q4_av_diarize_cfg_s {
    uint32_t win_ms;              /* default 1500 ms */
    uint32_t hop_ms;              /* default 750 ms */
    uint32_t max_speakers;        /* default 4 (clamped to [1..8]) */
    uint32_t merge_gap_ms;        /* default 750 ms */
    float    speech_prob_thr;     /* default 0.25f (from CED-Tiny metadata) */
    float    energy_floor_db;     /* default -45.0f dBFS */
    float    prosody_min_snr_db;  /* default 12.0f dB */
    float    prosody_z_thr;       /* default 1.5f sigma */
    float    prosody_small_n_db;  /* default 4.0f dB when clean turns < 5 */
} q4_av_diarize_cfg_t;

typedef struct q4_av_diarize_window_s {
    uint32_t start_ms;
    uint32_t end_ms;
    uint32_t speaker_id; /* 1-based */
    float    speech_prob;
} q4_av_diarize_window_t;

typedef struct q4_av_diarize_result_s {
    uint32_t                n_speakers;
    q4_av_turn_t           *turns;
    uint32_t                n_turns;
    q4_av_diarize_window_t *windows;
    uint32_t                n_windows;
    q4_av_event_span_t     *events;
    uint32_t                n_events;
    float                   noise_floor_db;
} q4_av_diarize_result_t;

void q4_av_diarize_cfg_default(q4_av_diarize_cfg_t *cfg);

/* Pure-C11 Normalized-Laplacian Spectral Clustering with eigengap K selection.
 *   embeddings: [n_items, dim] L2-normalized FP32 vectors
 *   max_k:      maximum clusters to consider (e.g. 4)
 *   out_labels: caller array of length n_items, populated with 1-based chronological IDs
 *   out_k:      discovered speaker count K in [1..min(n_items, max_k)] */
int  q4_av_spectral_cluster(const float *embeddings,
                            uint32_t n_items,
                            uint32_t dim,
                            uint32_t max_k,
                            uint32_t *out_labels,
                            uint32_t *out_k);

/* Compute SNR-Gated Prosody across turns of a 16 kHz mono clip. */
int  q4_av_compute_prosody(const float *pcm_16k,
                           size_t n_samples,
                           uint32_t sample_rate,
                           const q4_av_diarize_cfg_t *cfg,
                           q4_av_turn_t *turns,
                           uint32_t n_turns,
                           float *out_noise_floor_db);

/* Full end-to-end audio diarization + acoustic event tagging + SNR-gated prosody.
 * ced_opt may be NULL (falls back to energy-only VAD without event tags). */
int  q4_av_diarize_audio(const q4_av_ced_ctx_t *ced_opt,
                         const q4_av_campp_ctx_t *campp,
                         const float *pcm_16k,
                         size_t n_samples,
                         uint32_t sample_rate,
                         const q4_av_diarize_cfg_t *cfg_opt,
                         q4_av_diarize_result_t *out_res);

void q4_av_diarize_result_free(q4_av_diarize_result_t *res);

#ifdef __cplusplus
}
#endif

#endif /* Q4_AV_DIARIZE_H */
