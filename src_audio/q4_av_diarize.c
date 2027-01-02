/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_av_diarize.c — Pure-C11 Normalized-Laplacian Spectral Eigengap Clustering,
 *                   CED-Speech-Gated VAD Diarizer & SNR-Gated Prosody Engine
 */

#define _GNU_SOURCE
#include "q4_av_diarize.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#define DIAR_MAX_CLUSTER_ITEMS 4096u

static bool diar_mul_size_ok(size_t a, size_t b, size_t *out) {
#if defined(__GNUC__) || defined(__clang__)
    return !__builtin_mul_overflow(a, b, out);
#else
    if (a != 0u && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
#endif
}

void q4_av_diarize_cfg_default(q4_av_diarize_cfg_t *cfg) {
    if (!cfg) return;
    cfg->win_ms             = 1500u;
    cfg->hop_ms             = 750u;
    cfg->max_speakers       = 4u;
    cfg->merge_gap_ms       = 750u;
    cfg->speech_prob_thr    = 0.25f;
    cfg->energy_floor_db    = -45.0f;
    cfg->prosody_min_snr_db = 12.0f;
    cfg->prosody_z_thr      = 1.5f;
    cfg->prosody_small_n_db = 4.0f;
}

/* =========================================================================
 * 1. Exact Symmetric Jacobi Eigensolver (double precision)
 * ========================================================================= */

static int jacobi_eigen_sym(double *A, double *V, uint32_t n, double *evals) {
    if (!A || !V || !evals || n == 0u) return Q4_AUD_ERR_ARG;

    /* Initialize V = I */
    memset(V, 0, (size_t)n * (size_t)n * sizeof(double));
    for (uint32_t i = 0u; i < n; i++) V[(size_t)i * (size_t)n + (size_t)i] = 1.0;

    const uint32_t max_sweeps = 64u;
    for (uint32_t sweep = 0u; sweep < max_sweeps; sweep++) {
        double max_off = 0.0;
        for (uint32_t p = 0u; p < n; p++) {
            for (uint32_t q = p + 1u; q < n; q++) {
                const double apq = fabs(A[(size_t)p * (size_t)n + (size_t)q]);
                if (apq > max_off) max_off = apq;
            }
        }
        if (max_off < 1e-12) break;

        for (uint32_t p = 0u; p < n; p++) {
            for (uint32_t q = p + 1u; q < n; q++) {
                const double apq = A[(size_t)p * (size_t)n + (size_t)q];
                if (!isfinite(apq)) return Q4_AUD_ERR_FORMAT;
                if (fabs(apq) <= 1e-14) continue;
                const double app = A[(size_t)p * (size_t)n + (size_t)p];
                const double aqq = A[(size_t)q * (size_t)n + (size_t)q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t   = (tau >= 0.0)
                                       ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                       : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                const double c = 1.0 / sqrt(1.0 + t * t);
                const double s = t * c;

                A[(size_t)p * (size_t)n + (size_t)p] = app - t * apq;
                A[(size_t)q * (size_t)n + (size_t)q] = aqq + t * apq;
                A[(size_t)p * (size_t)n + (size_t)q] = 0.0;
                A[(size_t)q * (size_t)n + (size_t)p] = 0.0;

                for (uint32_t r = 0u; r < n; r++) {
                    if (r == p || r == q) continue;
                    const double arp = A[(size_t)r * (size_t)n + (size_t)p];
                    const double arq = A[(size_t)r * (size_t)n + (size_t)q];
                    const double nrp = c * arp - s * arq;
                    const double nrq = s * arp + c * arq;
                    A[(size_t)r * (size_t)n + (size_t)p] = nrp;
                    A[(size_t)p * (size_t)n + (size_t)r] = nrp;
                    A[(size_t)r * (size_t)n + (size_t)q] = nrq;
                    A[(size_t)q * (size_t)n + (size_t)r] = nrq;
                }
                for (uint32_t r = 0u; r < n; r++) {
                    const double vrp = V[(size_t)r * (size_t)n + (size_t)p];
                    const double vrq = V[(size_t)r * (size_t)n + (size_t)q];
                    V[(size_t)r * (size_t)n + (size_t)p] = c * vrp - s * vrq;
                    V[(size_t)r * (size_t)n + (size_t)q] = s * vrp + c * vrq;
                }
            }
        }
    }

    for (uint32_t i = 0u; i < n; i++) evals[i] = A[(size_t)i * (size_t)n + (size_t)i];

    /* Sort eigenvalues & corresponding eigenvector columns ascending */
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t min_j = i;
        for (uint32_t j = i + 1u; j < n; j++) {
            if (evals[j] < evals[min_j]) min_j = j;
        }
        if (min_j != i) {
            const double tmp = evals[i];
            evals[i] = evals[min_j];
            evals[min_j] = tmp;
            for (uint32_t r = 0u; r < n; r++) {
                const double tv = V[(size_t)r * (size_t)n + (size_t)i];
                V[(size_t)r * (size_t)n + (size_t)i] = V[(size_t)r * (size_t)n + (size_t)min_j];
                V[(size_t)r * (size_t)n + (size_t)min_j] = tv;
            }
        }
    }
    return Q4_AUD_OK;
}

/* =========================================================================
 * 2. Deterministic Multi-Start k-means++ on Row-Normalized Eigenvectors
 * ========================================================================= */

static double sq_dist_d(const double *a, const double *b, uint32_t d) {
    double s = 0.0;
    for (uint32_t i = 0u; i < d; i++) {
        const double df = a[i] - b[i];
        s += df * df;
    }
    return s;
}

static int kmeans_rows(const double *U, uint32_t n, uint32_t k, uint32_t *best_assign) {
    double *centers = (double *)malloc((size_t)k * (size_t)k * sizeof(double));
    double *sums    = (double *)malloc((size_t)k * (size_t)k * sizeof(double));
    uint32_t *cnts  = (uint32_t *)malloc((size_t)k * sizeof(uint32_t));
    uint32_t *cur   = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    double *min_d2  = (double *)malloc((size_t)n * sizeof(double));
    if (!centers || !sums || !cnts || !cur || !min_d2) {
        free(centers); free(sums); free(cnts); free(cur); free(min_d2);
        return Q4_AUD_ERR_OOM;
    }

    memset(best_assign, 0, (size_t)n * sizeof(uint32_t));
    double best_inertia = DBL_MAX;
    const uint32_t n_starts = (n < 8u) ? n : 8u;

    for (uint32_t st = 0u; st < n_starts; st++) {
        /* Deterministic farthest-point k-means++ initialization from spaced seeds */
        const uint32_t seed0 = (st * n) / n_starts;
        memcpy(centers, U + (size_t)seed0 * (size_t)k, (size_t)k * sizeof(double));
        for (uint32_t i = 0u; i < n; i++) {
            min_d2[i] = sq_dist_d(U + (size_t)i * (size_t)k, centers, k);
        }
        for (uint32_t c = 1u; c < k; c++) {
            uint32_t far_i = 0u;
            double far_d = -1.0;
            for (uint32_t i = 0u; i < n; i++) {
                if (min_d2[i] > far_d) { far_d = min_d2[i]; far_i = i; }
            }
            memcpy(centers + (size_t)c * (size_t)k, U + (size_t)far_i * (size_t)k, (size_t)k * sizeof(double));
            for (uint32_t i = 0u; i < n; i++) {
                const double d2 = sq_dist_d(U + (size_t)i * (size_t)k, centers + (size_t)c * (size_t)k, k);
                if (d2 < min_d2[i]) min_d2[i] = d2;
            }
        }

        for (uint32_t i = 0u; i < n; i++) cur[i] = UINT32_MAX;
        for (uint32_t it = 0u; it < 50u; it++) {
            bool changed = false;
            for (uint32_t i = 0u; i < n; i++) {
                uint32_t best_c = 0u;
                double best_d = DBL_MAX;
                for (uint32_t c = 0u; c < k; c++) {
                    const double d2 = sq_dist_d(U + (size_t)i * (size_t)k, centers + (size_t)c * (size_t)k, k);
                    if (d2 < best_d) { best_d = d2; best_c = c; }
                }
                if (cur[i] != best_c) {
                    cur[i] = best_c;
                    changed = true;
                }
            }
            if (!changed) break;

            memset(sums, 0, (size_t)k * (size_t)k * sizeof(double));
            memset(cnts, 0, (size_t)k * sizeof(uint32_t));
            for (uint32_t i = 0u; i < n; i++) {
                const uint32_t c = cur[i];
                cnts[c]++;
                for (uint32_t j = 0u; j < k; j++) {
                    sums[(size_t)c * (size_t)k + (size_t)j] += U[(size_t)i * (size_t)k + (size_t)j];
                }
            }
            for (uint32_t c = 0u; c < k; c++) {
                if (cnts[c] > 0u) {
                    const double inv = 1.0 / (double)cnts[c];
                    for (uint32_t j = 0u; j < k; j++) {
                        centers[(size_t)c * (size_t)k + (size_t)j] = sums[(size_t)c * (size_t)k + (size_t)j] * inv;
                    }
                }
            }
        }

        double inertia = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            inertia += sq_dist_d(U + (size_t)i * (size_t)k, centers + (size_t)cur[i] * (size_t)k, k);
        }
        if (isfinite(inertia) && inertia < best_inertia) {
            best_inertia = inertia;
            memcpy(best_assign, cur, (size_t)n * sizeof(uint32_t));
        }
    }

    free(centers); free(sums); free(cnts); free(cur); free(min_d2);
    return Q4_AUD_OK;
}

int q4_av_spectral_cluster(const float *embeddings,
                           uint32_t n_items,
                           uint32_t dim,
                           uint32_t max_k,
                           uint32_t *out_labels,
                           uint32_t *out_k) {
    if (!embeddings || n_items == 0u || dim == 0u || !out_labels || !out_k) return Q4_AUD_ERR_ARG;
    if (max_k == 0u) max_k = 4u;
    if (max_k > 8u)  max_k = 8u;
    if (n_items == 1u || max_k == 1u) {
        for (uint32_t i = 0u; i < n_items; i++) out_labels[i] = 1u;
        *out_k = 1u;
        return Q4_AUD_OK;
    }
    if (max_k > n_items) max_k = n_items;
    if (n_items > DIAR_MAX_CLUSTER_ITEMS) return Q4_AUD_ERR_ARG;

    size_t nn = 0u, mat_bytes = 0u;
    if (!diar_mul_size_ok((size_t)n_items, (size_t)n_items, &nn) ||
        !diar_mul_size_ok(nn, sizeof(double), &mat_bytes)) {
        return Q4_AUD_ERR_OOM;
    }
    double *A     = (double *)calloc(nn, sizeof(double));
    double *L     = (double *)calloc(nn, sizeof(double));
    double *V     = (double *)calloc(nn, sizeof(double));
    double *deg   = (double *)calloc((size_t)n_items, sizeof(double));
    double *evals = (double *)calloc((size_t)n_items, sizeof(double));
    if (!A || !L || !V || !deg || !evals) {
        free(A); free(L); free(V); free(deg); free(evals);
        return Q4_AUD_ERR_OOM;
    }

    /* Build cosine affinity matrix A[i,j] = max(0, cos(e_i, e_j)) with zero diagonal.
     * Also track pairwise cosine statistics for robust K=1 vs K>=2 decision. */
    double cos_sum = 0.0;
    uint64_t cos_cnt = 0ULL;
    double cos_min = 1.0;
    for (uint32_t i = 0u; i < n_items; i++) {
        const float *ei = embeddings + (size_t)i * (size_t)dim;
        double ni = 0.0;
        for (uint32_t d = 0u; d < dim; d++) {
            const double vi = isfinite(ei[d]) ? (double)ei[d] : 0.0;
            ni += vi * vi;
        }
        ni = sqrt(ni);
        for (uint32_t j = i + 1u; j < n_items; j++) {
            const float *ej = embeddings + (size_t)j * (size_t)dim;
            double nj = 0.0, dot = 0.0;
            for (uint32_t d = 0u; d < dim; d++) {
                const double vi = isfinite(ei[d]) ? (double)ei[d] : 0.0;
                const double vj = isfinite(ej[d]) ? (double)ej[d] : 0.0;
                dot += vi * vj;
                nj  += vj * vj;
            }
            nj = sqrt(nj);
            const double c = (ni > 1e-12 && nj > 1e-12 && isfinite(dot)) ? (dot / (ni * nj)) : 0.0;
            cos_sum += c;
            cos_cnt++;
            if (c < cos_min) cos_min = c;
            /* Soft-thresholded non-negative cosine affinity (suppresses cross-speaker leakage) */
            const double aff = (c > 0.0) ? (c * c) : 0.0;
            A[(size_t)i * (size_t)n_items + (size_t)j] = aff;
            A[(size_t)j * (size_t)n_items + (size_t)i] = aff;
        }
    }
    const double cos_mean = (cos_cnt > 0ULL) ? (cos_sum / (double)cos_cnt) : 1.0;

    /* Normalized symmetric Laplacian: L_sym = I - D^{-1/2} A D^{-1/2} */
    for (uint32_t i = 0u; i < n_items; i++) {
        double dsum = 0.0;
        for (uint32_t j = 0u; j < n_items; j++) dsum += A[(size_t)i * (size_t)n_items + (size_t)j];
        deg[i] = (dsum > 1e-12) ? (1.0 / sqrt(dsum)) : 0.0;
    }
    for (uint32_t i = 0u; i < n_items; i++) {
        for (uint32_t j = 0u; j < n_items; j++) {
            const double id = (i == j) ? 1.0 : 0.0;
            L[(size_t)i * (size_t)n_items + (size_t)j] =
                id - deg[i] * A[(size_t)i * (size_t)n_items + (size_t)j] * deg[j];
        }
    }

    int jrc = jacobi_eigen_sym(L, V, n_items, evals);
    free(A); free(L); free(deg);
    if (jrc != Q4_AUD_OK) {
        free(V); free(evals);
        return jrc;
    }

    /* Eigengap K selection on L_sym eigenvalues (0 = lambda_0 <= lambda_1 <= ... <= 2).
     * Single-speaker fast check: high mean cosine AND large lambda_1 with no tighter multi-cluster gap. */
    uint32_t best_k = 1u;
    const uint32_t k_lim = (max_k < n_items) ? max_k : (n_items - 1u);
    if (cos_mean >= 0.62 && cos_min >= 0.30 && evals[1] >= 0.70) {
        best_k = 1u;
    } else if (k_lim >= 1u) {
        double best_gap = -1.0;
        for (uint32_t k = 1u; k <= k_lim; k++) {
            const double gap = evals[k] - evals[k - 1u];
            /* Prefer multi-speaker split when lambda_1 is clearly small (< 0.65) */
            const double score = (k == 1u && evals[1] < 0.65) ? (gap * 0.5) : gap;
            if (score > best_gap) {
                best_gap = score;
                best_k   = k;
            }
        }
    }

    if (best_k <= 1u) {
        for (uint32_t i = 0u; i < n_items; i++) out_labels[i] = 1u;
        *out_k = 1u;
        free(V); free(evals);
        return Q4_AUD_OK;
    }

    /* Extract top best_k eigenvectors and L2-normalize each row (Ng-Jordan-Weiss) */
    double *U = (double *)malloc((size_t)n_items * (size_t)best_k * sizeof(double));
    uint32_t *raw_lbl = (uint32_t *)calloc((size_t)n_items, sizeof(uint32_t));
    if (!U || !raw_lbl) {
        free(V); free(evals); free(U); free(raw_lbl);
        return Q4_AUD_ERR_OOM;
    }
    for (uint32_t i = 0u; i < n_items; i++) {
        double n2 = 0.0;
        for (uint32_t c = 0u; c < best_k; c++) {
            const double v = V[(size_t)i * (size_t)n_items + (size_t)c];
            U[(size_t)i * (size_t)best_k + (size_t)c] = v;
            n2 += v * v;
        }
        const double inv = (n2 > 1e-24) ? (1.0 / sqrt(n2)) : 0.0;
        for (uint32_t c = 0u; c < best_k; c++) U[(size_t)i * (size_t)best_k + (size_t)c] *= inv;
    }
    free(V);
    free(evals);

    int krc = kmeans_rows(U, n_items, best_k, raw_lbl);
    free(U);
    if (krc != Q4_AUD_OK) {
        free(raw_lbl);
        return krc;
    }

    /* Canonical chronological 1-based speaker ID relabeling */
    uint32_t map[16];
    for (uint32_t i = 0u; i < 16u; i++) map[i] = 0u;
    uint32_t next_id = 1u;
    for (uint32_t i = 0u; i < n_items; i++) {
        const uint32_t r = raw_lbl[i] & 15u;
        if (map[r] == 0u) map[r] = next_id++;
        out_labels[i] = map[r];
    }
    free(raw_lbl);
    *out_k = (next_id > 1u) ? (next_id - 1u) : 1u;
    return Q4_AUD_OK;
}

/* =========================================================================
 * 3. SNR-Gated Pure-C11 Prosody (SNR >= 12 dB, |z| >= 1.5 sigma)
 * ========================================================================= */

static inline double sanitize_pcm_sample(float x) {
    return isfinite(x) ? (double)x : 0.0;
}

static inline float finite_f32_or(float x, float fallback) {
    return isfinite(x) ? x : fallback;
}

static int cmp_float_asc(const void *a, const void *b) {
    const float fa = *(const float *)a;
    const float fb = *(const float *)b;
    const bool na = isnan(fa);
    const bool nb = isnan(fb);
    if (na && nb) return 0;
    if (na) return -1;
    if (nb) return 1;
    return (fa < fb) ? -1 : ((fa > fb) ? 1 : 0);
}

static float estimate_turn_pitch_hz(const float *pcm, size_t n, uint32_t sr) {
    if (!pcm || n < 512u || sr < 8000u) return 0.0f;
    const size_t win = (n < 2048u) ? n : 2048u;
    const size_t mid = (n > win) ? ((n - win) / 2u) : 0u;
    const float *x = pcm + mid;
    const size_t lag_min = (size_t)(sr / 360u);
    const size_t lag_max = (size_t)(sr / 70u);
    if (lag_max >= win) return 0.0f;

    double e0 = 0.0;
    for (size_t i = 0u; i < win; i++) {
        const double v = sanitize_pcm_sample(x[i]);
        e0 += v * v;
    }
    if (e0 < 1e-9) return 0.0f;

    double best_r = 0.0;
    size_t best_lag = 0u;
    for (size_t lag = lag_min; lag <= lag_max; lag++) {
        double num = 0.0, d1 = 0.0, d2 = 0.0;
        const size_t lim = win - lag;
        for (size_t i = 0u; i < lim; i++) {
            const double a = sanitize_pcm_sample(x[i]);
            const double b = sanitize_pcm_sample(x[i + lag]);
            num += a * b;
            d1  += a * a;
            d2  += b * b;
        }
        const double denom = sqrt(d1 * d2);
        const double r = (denom > 1e-12) ? (num / denom) : 0.0;
        if (r > best_r) {
            best_r = r;
            best_lag = lag;
        }
    }
    if (best_r < 0.35 || best_lag == 0u) return 0.0f;
    return (float)sr / (float)best_lag;
}

int q4_av_compute_prosody(const float *pcm_16k,
                          size_t n_samples,
                          uint32_t sample_rate,
                          const q4_av_diarize_cfg_t *cfg,
                          q4_av_turn_t *turns,
                          uint32_t n_turns,
                          float *out_noise_floor_db) {
    if (!pcm_16k || n_samples == 0u || sample_rate == 0u) return Q4_AUD_ERR_ARG;
    q4_av_diarize_cfg_t dcfg;
    if (!cfg) { q4_av_diarize_cfg_default(&dcfg); cfg = &dcfg; }

    /* Compute 20 ms frame RMS distribution across entire clip for 10th-percentile noise floor */
    const uint64_t f_samp64 = ((uint64_t)sample_rate * 20ULL) / 1000ULL;
    const size_t f_samp = (f_samp64 <= (uint64_t)SIZE_MAX) ? (size_t)f_samp64 : 0u;
    const size_t n_fr   = (f_samp > 0u && n_samples >= f_samp) ? (n_samples / f_samp) : 1u;
    size_t fr_bytes = 0u;
    if (!diar_mul_size_ok(n_fr, sizeof(float), &fr_bytes)) return Q4_AUD_ERR_OOM;
    float *fr_db = (float *)malloc(fr_bytes);
    if (!fr_db) return Q4_AUD_ERR_OOM;

    for (size_t i = 0u; i < n_fr; i++) {
        const size_t s0 = i * f_samp;
        size_t s1 = s0 + f_samp;
        if (s1 > n_samples) s1 = n_samples;
        double ss = 0.0;
        for (size_t k = s0; k < s1; k++) {
            const double v = sanitize_pcm_sample(pcm_16k[k]);
            ss += v * v;
        }
        const double rms = sqrt(ss / (double)((s1 > s0) ? (s1 - s0) : 1u));
        fr_db[i] = finite_f32_or((float)(20.0 * log10(rms + 1e-7)), -70.0f);
    }
    qsort(fr_db, n_fr, sizeof(float), cmp_float_asc);
    /* Global 10th-percentile clip noise floor (clamped at -70 dBFS to avoid digital-zero artifacts) */
    const size_t p10_idx = (n_fr > 10u) ? (n_fr / 10u) : 0u;
    float clip_noise_db = finite_f32_or(fr_db[p10_idx], -70.0f);
    if (clip_noise_db < -70.0f) clip_noise_db = -70.0f;
    free(fr_db);
    if (out_noise_floor_db) *out_noise_floor_db = clip_noise_db;

    if (!turns || n_turns == 0u) return Q4_AUD_OK;

    /* Per-turn active speech RMS & local 5th-percentile 20 ms frame noise floor -> conservative SNR */
    uint32_t n_clean = 0u;
    double clean_sum = 0.0;
    for (uint32_t ti = 0u; ti < n_turns; ti++) {
        size_t s0 = (size_t)(((uint64_t)turns[ti].start_ms * (uint64_t)sample_rate) / 1000ULL);
        size_t s1 = (size_t)(((uint64_t)turns[ti].end_ms * (uint64_t)sample_rate) / 1000ULL);
        if (s0 >= n_samples) s0 = n_samples - 1u;
        if (s1 > n_samples)  s1 = n_samples;
        if (s1 <= s0)        s1 = s0 + 1u;

        /* Active speech frames strictly inside [s0, s1) */
        const size_t in_fr = (f_samp > 0u && (s1 - s0) >= f_samp) ? ((s1 - s0) / f_samp) : 1u;
        float *in_db = (float *)malloc(in_fr * sizeof(float));
        if (!in_db) return Q4_AUD_ERR_OOM;
        for (size_t i = 0u; i < in_fr; i++) {
            const size_t a = s0 + i * f_samp;
            size_t b = a + f_samp;
            if (b > s1) b = s1;
            double ss = 0.0;
            for (size_t k = a; k < b; k++) {
                const double v = sanitize_pcm_sample(pcm_16k[k]);
                ss += v * v;
            }
            in_db[i] = finite_f32_or((float)(20.0 * log10(sqrt(ss / (double)((b > a) ? (b - a) : 1u)) + 1e-7)), -70.0f);
        }
        qsort(in_db, in_fr, sizeof(float), cmp_float_asc);
        const float active_p85 = finite_f32_or(in_db[(in_fr * 85u) / 100u], -70.0f);
        float local_p05        = finite_f32_or(in_db[(in_fr * 5u) / 100u], -70.0f);
        if (local_p05 < -70.0f) local_p05 = -70.0f;
        /* Active speech RMS: average of speech-bearing frames within 12 dB of p85 */
        double act_lin = 0.0;
        size_t act_cnt = 0u;
        for (size_t i = 0u; i < in_fr; i++) {
            if (in_db[i] >= active_p85 - 12.0f) {
                act_lin += pow(10.0, (double)in_db[i] / 10.0);
                act_cnt++;
            }
        }
        const float turn_rms_db = finite_f32_or(
            (act_cnt > 0u) ? (float)(10.0 * log10(act_lin / (double)act_cnt)) : active_p85,
            active_p85);
        free(in_db);

        const float eff_noise_db = (local_p05 > clip_noise_db) ? local_p05 : clip_noise_db;
        const float snr_db       = finite_f32_or(active_p85 - eff_noise_db, 0.0f);

        turns[ti].prosody.rms_db   = turn_rms_db;
        turns[ti].prosody.snr_db   = snr_db;
        turns[ti].prosody.z_score  = 0.0f;
        turns[ti].prosody.pitch_hz = estimate_turn_pitch_hz(pcm_16k + s0, s1 - s0, sample_rate);
        if (snr_db < cfg->prosody_min_snr_db) {
            turns[ti].prosody.snr_suppressed = true;
            snprintf(turns[ti].prosody.delivery, sizeof(turns[ti].prosody.delivery), "snr-suppressed");
        } else {
            turns[ti].prosody.snr_suppressed = false;
            turns[ti].prosody.delivery[0] = '\0';
            clean_sum += (double)turn_rms_db;
            n_clean++;
        }
    }

    if (n_clean >= 2u) {
        const double mean_db = clean_sum / (double)n_clean;
        double var = 0.0;
        for (uint32_t ti = 0u; ti < n_turns; ti++) {
            if (!turns[ti].prosody.snr_suppressed) {
                const double d = (double)turns[ti].prosody.rms_db - mean_db;
                var += d * d;
            }
        }
        const double std_db = sqrt(var / (double)(n_clean - 1u));
        for (uint32_t ti = 0u; ti < n_turns; ti++) {
            if (turns[ti].prosody.snr_suppressed) continue;
            const float delta = turns[ti].prosody.rms_db - (float)mean_db;
            const float z = (std_db > 1e-4) ? (delta / (float)std_db) : 0.0f;
            turns[ti].prosody.z_score = z;
            const bool loud = (z >= cfg->prosody_z_thr) ||
                              (n_clean < 5u && delta >= cfg->prosody_small_n_db);
            const bool quiet = (z <= -cfg->prosody_z_thr) ||
                               (n_clean < 5u && delta <= -cfg->prosody_small_n_db);
            if (loud) {
                snprintf(turns[ti].prosody.delivery, sizeof(turns[ti].prosody.delivery), "loud/animated");
            } else if (quiet) {
                snprintf(turns[ti].prosody.delivery, sizeof(turns[ti].prosody.delivery), "quiet/soft");
            }
        }
    }
    return Q4_AUD_OK;
}

/* =========================================================================
 * 4. Full Speech-Gated Diarization + Acoustic Events + Prosody Pipeline
 * ========================================================================= */

void q4_av_diarize_result_free(q4_av_diarize_result_t *res) {
    if (!res) return;
    free(res->turns);
    free(res->windows);
    free(res->events);
    memset(res, 0, sizeof(*res));
}

int q4_av_diarize_audio(const q4_av_ced_ctx_t *ced_opt,
                        const q4_av_campp_ctx_t *campp,
                        const float *pcm_16k,
                        size_t n_samples,
                        uint32_t sample_rate,
                        const q4_av_diarize_cfg_t *cfg_opt,
                        q4_av_diarize_result_t *out_res) {
    if (!campp || !pcm_16k || n_samples == 0u || sample_rate == 0u || !out_res) {
        return Q4_AUD_ERR_ARG;
    }
    memset(out_res, 0, sizeof(*out_res));

    q4_av_diarize_cfg_t cfg;
    if (cfg_opt) cfg = *cfg_opt;
    else q4_av_diarize_cfg_default(&cfg);

    /* 1. Optional CED-Tiny scan for acoustic events & Speech-VAD gate */
    q4_av_ced_scan_result_t ced_scan;
    memset(&ced_scan, 0, sizeof(ced_scan));
    if (ced_opt) {
        if (!cfg_opt) cfg.speech_prob_thr = q4_av_ced_speech_vad_threshold(ced_opt);
        int crc = q4_av_ced_scan_audio(ced_opt, pcm_16k, n_samples, 3000u, 1500u, &ced_scan);
        if (crc != Q4_AUD_OK) return crc;
    }

    /* 2. Energy-VAD speech island segmentation (50 ms frames, bridges <=300 ms gaps)
     *    so 1.5 s / 0.75 s-hop speaker windows never straddle inter-turn silence pauses,
     *    then direct CED-Tiny Speech-VAD gating (p >= speech_prob_thr) on each exact window! */
    const uint64_t win_samp64  = ((uint64_t)cfg.win_ms * (uint64_t)sample_rate) / 1000ULL;
    const uint64_t hop_samp64  = ((uint64_t)cfg.hop_ms * (uint64_t)sample_rate) / 1000ULL;
    const uint64_t vad_fsamp64 = ((uint64_t)sample_rate * 50ULL) / 1000ULL;
    const uint64_t min_seg64   = ((uint64_t)sample_rate * 45ULL) / 100ULL;
    if (win_samp64 == 0ULL || hop_samp64 == 0ULL || vad_fsamp64 == 0ULL ||
        win_samp64 > (uint64_t)SIZE_MAX || hop_samp64 > (uint64_t)SIZE_MAX ||
        vad_fsamp64 > (uint64_t)SIZE_MAX || min_seg64 > (uint64_t)SIZE_MAX) {
        q4_av_ced_scan_result_free(&ced_scan);
        return Q4_AUD_ERR_ARG;
    }
    const size_t win_samp  = (size_t)win_samp64;
    const size_t hop_samp  = (size_t)hop_samp64;
    const size_t vad_fsamp = (size_t)vad_fsamp64;
    const size_t min_seg_samp = (size_t)min_seg64;
    const size_t n_vfr     = (n_samples >= vad_fsamp) ? (n_samples / vad_fsamp) : 1u;
    size_t vfr_bytes = 0u;
    if (!diar_mul_size_ok(n_vfr, sizeof(float), &vfr_bytes)) {
        q4_av_ced_scan_result_free(&ced_scan);
        return Q4_AUD_ERR_OOM;
    }
    float *vfr_db  = (float *)malloc(vfr_bytes);
    float *vfr_srt = (float *)malloc(vfr_bytes);
    uint8_t *vact  = (uint8_t *)calloc(n_vfr, 1u);
    if (!vfr_db || !vfr_srt || !vact) {
        free(vfr_db); free(vfr_srt); free(vact);
        q4_av_ced_scan_result_free(&ced_scan);
        return Q4_AUD_ERR_OOM;
    }
    for (size_t i = 0u; i < n_vfr; i++) {
        const size_t a = i * vad_fsamp;
        size_t b = a + vad_fsamp;
        if (b > n_samples) b = n_samples;
        double ss = 0.0;
        for (size_t k = a; k < b; k++) {
            const double v = sanitize_pcm_sample(pcm_16k[k]);
            ss += v * v;
        }
        const float db = finite_f32_or((float)(20.0 * log10(sqrt(ss / (double)((b > a) ? (b - a) : 1u)) + 1e-7)), -70.0f);
        vfr_db[i]  = db;
        vfr_srt[i] = db;
    }
    qsort(vfr_srt, n_vfr, sizeof(float), cmp_float_asc);
    float vad_p15 = vfr_srt[(n_vfr * 15u) / 100u];
    const float vad_p85 = vfr_srt[(n_vfr * 85u) / 100u];
    if (vad_p15 < -70.0f) vad_p15 = -70.0f;
    free(vfr_srt);
    float vad_thr = vad_p15 + 0.25f * (vad_p85 - vad_p15);
    if (vad_thr < cfg.energy_floor_db) vad_thr = cfg.energy_floor_db;
    if (vad_thr > vad_p85 - 6.0f)      vad_thr = vad_p85 - 6.0f;

    for (size_t i = 0u; i < n_vfr; i++) vact[i] = (vfr_db[i] >= vad_thr) ? 1u : 0u;
    free(vfr_db);
    /* Bridge brief intra-word pauses <= 300 ms (6 frames) */
    for (size_t i = 0u; i < n_vfr; ) {
        if (vact[i]) { i++; continue; }
        size_t j = i;
        while (j < n_vfr && !vact[j]) j++;
        if (i > 0u && j < n_vfr && (j - i) <= 6u) {
            for (size_t k = i; k < j; k++) vact[k] = 1u;
        }
        i = j;
    }

    const uint32_t emb_dim = q4_av_campp_embed_dim(campp);
    if (emb_dim == 0u) {
        free(vact);
        q4_av_ced_scan_result_free(&ced_scan);
        return Q4_AUD_ERR_FORMAT;
    }
    const uint32_t ced_nc  = ced_opt ? q4_av_ced_num_classes(ced_opt) : 0u;
    const uint32_t ced_sid = ced_opt ? q4_av_ced_speech_class_id(ced_opt) : 0u;
    float *ced_probs = ced_opt ? (float *)malloc((size_t)ced_nc * sizeof(float)) : NULL;
    if (ced_opt && !ced_probs) {
        free(vact);
        q4_av_ced_scan_result_free(&ced_scan);
        return Q4_AUD_ERR_OOM;
    }

    q4_av_diarize_window_t *wins = NULL;
    float *embs = NULL;
    uint32_t n_act = 0u, cap_act = 0u;

    for (size_t i = 0u; i < n_vfr; ) {
        if (!vact[i]) { i++; continue; }
        size_t j = i;
        while (j < n_vfr && vact[j]) j++;
        const size_t seg_s0 = i * vad_fsamp;
        size_t seg_s1 = j * vad_fsamp;
        if (seg_s1 > n_samples) seg_s1 = n_samples;
        i = j;
        /* Skip very short non-speech bursts < 0.45 s */
        if (seg_s1 <= seg_s0 || (seg_s1 - seg_s0) < min_seg_samp) continue;

        /* Slide win_samp / hop_samp windows strictly inside [seg_s0, seg_s1) */
        for (size_t ws0 = seg_s0; ws0 < seg_s1; ) {
            size_t ws1 = (seg_s1 - ws0 > win_samp) ? (ws0 + win_samp) : seg_s1;
            bool last_in_seg = false;
            if (ws1 >= seg_s1) {
                ws1 = seg_s1;
                if (ws1 - ws0 < (win_samp * 2u) / 3u && ws0 > seg_s0 && (seg_s1 - seg_s0) >= win_samp) {
                    ws0 = seg_s1 - win_samp;
                }
                last_in_seg = true;
            }
            if (ws1 - ws0 >= min_seg_samp) {
                float sp_prob = 1.0f;
                if (ced_opt) {
                    int crc = q4_av_ced_infer_window(ced_opt, pcm_16k + ws0, ws1 - ws0, NULL, ced_probs);
                    if (crc != Q4_AUD_OK) {
                        free(vact); free(ced_probs); free(wins); free(embs);
                        q4_av_ced_scan_result_free(&ced_scan);
                        return crc;
                    }
                    sp_prob = ced_probs[ced_sid];
                }
                if (sp_prob >= cfg.speech_prob_thr) {
                    if (n_act >= DIAR_MAX_CLUSTER_ITEMS) {
                        break;
                    }
                    if (n_act == cap_act) {
                        uint32_t nc = (cap_act == 0u) ? 32u : (cap_act > DIAR_MAX_CLUSTER_ITEMS / 2u ? DIAR_MAX_CLUSTER_ITEMS : (cap_act * 2u));
                        size_t nw_bytes = 0u, emb_elems = 0u, ne_bytes = 0u;
                        if (nc <= cap_act ||
                            !diar_mul_size_ok((size_t)nc, sizeof(*wins), &nw_bytes) ||
                            !diar_mul_size_ok((size_t)nc, (size_t)emb_dim, &emb_elems) ||
                            !diar_mul_size_ok(emb_elems, sizeof(float), &ne_bytes)) {
                            free(wins); free(embs); free(vact); free(ced_probs);
                            q4_av_ced_scan_result_free(&ced_scan);
                            return Q4_AUD_ERR_OOM;
                        }
                        q4_av_diarize_window_t *nw = (q4_av_diarize_window_t *)realloc(wins, nw_bytes);
                        if (!nw) {
                            free(wins); free(embs); free(vact); free(ced_probs);
                            q4_av_ced_scan_result_free(&ced_scan);
                            return Q4_AUD_ERR_OOM;
                        }
                        wins = nw;
                        float *ne = (float *)realloc(embs, ne_bytes);
                        if (!ne) {
                            free(wins); free(embs); free(vact); free(ced_probs);
                            q4_av_ced_scan_result_free(&ced_scan);
                            return Q4_AUD_ERR_OOM;
                        }
                        embs = ne;
                        cap_act = nc;
                    }
                    int erc = q4_av_campp_embed(campp, pcm_16k + ws0, ws1 - ws0, true,
                                                embs + (size_t)n_act * (size_t)emb_dim, emb_dim);
                    if (erc != Q4_AUD_OK) {
                        free(vact); free(ced_probs); free(wins); free(embs);
                        q4_av_ced_scan_result_free(&ced_scan);
                        return erc;
                    }
                    wins[n_act].start_ms    = (uint32_t)(((uint64_t)ws0 * 1000ULL) / (uint64_t)sample_rate);
                    wins[n_act].end_ms      = (uint32_t)(((uint64_t)ws1 * 1000ULL) / (uint64_t)sample_rate);
                    wins[n_act].speaker_id  = 1u;
                    wins[n_act].speech_prob = sp_prob;
                    n_act++;
                }
            }
            if (last_in_seg) break;
            ws0 += hop_samp;
        }
    }
    free(vact);
    free(ced_probs);

    /* 3. Normalized-Laplacian Spectral Eigengap Clustering */
    uint32_t n_spk = 0u;
    if (n_act > 0u) {
        uint32_t *lbls = (uint32_t *)calloc((size_t)n_act, sizeof(uint32_t));
        if (!lbls) {
            free(wins); free(embs);
            q4_av_ced_scan_result_free(&ced_scan);
            return Q4_AUD_ERR_OOM;
        }
        int src = q4_av_spectral_cluster(embs, n_act, emb_dim, cfg.max_speakers, lbls, &n_spk);
        if (src != Q4_AUD_OK) {
            free(lbls); free(wins); free(embs);
            q4_av_ced_scan_result_free(&ced_scan);
            return src;
        }
        for (uint32_t i = 0u; i < n_act; i++) wins[i].speaker_id = lbls[i];
        free(lbls);
    }
    free(embs);

    /* 4. Merge contiguous same-speaker windows into clean chronological turns */
    q4_av_turn_t *turns = NULL;
    uint32_t n_turns = 0u;
    if (n_act > 0u) {
        turns = (q4_av_turn_t *)calloc((size_t)n_act, sizeof(*turns));
        if (!turns) {
            free(wins);
            q4_av_ced_scan_result_free(&ced_scan);
            return Q4_AUD_ERR_OOM;
        }
        for (uint32_t i = 0u; i < n_act; i++) {
            /* Midpoint-split overlapping windows of different speakers to avoid overlapping turn bounds */
            uint32_t w0 = wins[i].start_ms;
            uint32_t w1 = wins[i].end_ms;
            if (n_turns > 0u &&
                turns[n_turns - 1u].speaker_id == wins[i].speaker_id &&
                (w0 <= turns[n_turns - 1u].end_ms ||
                 (w0 - turns[n_turns - 1u].end_ms) <= cfg.merge_gap_ms)) {
                if (w1 > turns[n_turns - 1u].end_ms) turns[n_turns - 1u].end_ms = w1;
                if (wins[i].speech_prob > turns[n_turns - 1u].speech_prob) {
                    turns[n_turns - 1u].speech_prob = wins[i].speech_prob;
                }
            } else {
                if (n_turns > 0u && w0 < turns[n_turns - 1u].end_ms) {
                    const uint32_t mid = w0 + (turns[n_turns - 1u].end_ms - w0) / 2u;
                    turns[n_turns - 1u].end_ms = mid;
                    w0 = mid;
                }
                q4_av_turn_t *t = &turns[n_turns++];
                t->start_ms      = w0;
                t->end_ms        = w1;
                t->speaker_id    = wins[i].speaker_id;
                t->speech_prob   = wins[i].speech_prob;
                t->visual_x_pct  = -1;
                t->visual_margin = 0.0f;
            }
        }
    }

    /* 5. Attach overlapping allowlisted events to turns */
    for (uint32_t ti = 0u; ti < n_turns; ti++) {
        size_t pos = 0u;
        for (uint32_t ei = 0u; ei < ced_scan.n_events; ei++) {
            const q4_av_event_span_t *ev = &ced_scan.events[ei];
            if (ev->end_ms > turns[ti].start_ms && ev->start_ms < turns[ti].end_ms) {
                const size_t rem = sizeof(turns[ti].events) - pos;
                if (rem <= 1u) break;
                int w = snprintf(turns[ti].events + pos,
                                 rem,
                                 "%s%s (%.2f)",
                                 (pos > 0u) ? ", " : "",
                                 ev->label,
                                 ev->score);
                if (w < 0 || (size_t)w >= rem) {
                    break;
                }
                pos += (size_t)w;
            }
        }
    }

    /* 6. SNR-Gated Prosody */
    int prc = q4_av_compute_prosody(pcm_16k, n_samples, sample_rate, &cfg,
                                    turns, n_turns, &out_res->noise_floor_db);
    if (prc != Q4_AUD_OK) {
        free(turns); free(wins);
        q4_av_ced_scan_result_free(&ced_scan);
        return prc;
    }

    /* Transfer ownership of events from ced_scan to out_res */
    out_res->n_speakers = n_spk;
    out_res->turns      = turns;
    out_res->n_turns    = n_turns;
    out_res->windows    = wins;
    out_res->n_windows  = n_act;
    out_res->events     = ced_scan.events;
    out_res->n_events   = ced_scan.n_events;
    ced_scan.events     = NULL;
    ced_scan.n_events   = 0u;
    q4_av_ced_scan_result_free(&ced_scan);
    return Q4_AUD_OK;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
