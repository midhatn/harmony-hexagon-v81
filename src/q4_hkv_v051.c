/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * src/q4_hkv_v051.c - Clean-Room C11 Implementation of HorizonKV v0.2.1-v0.8.3
 *                     Enhancements (Staggered Refresh + PR #35 Phase Persistence,
 *                     Layerwise L4 Spill, Width-Debiased SBOX Stage-1a, Active
 *                     <think> Draft GC, 3-Tier Auto-Tiering, Append-Only .q4state
 *                     Delta Log, Bounded _L4FDPool EMFILE Guard, and PR #47
 *                     Zero-Read-Amplification Layerwise L4 Prefill)
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif

#include "q4_hkv_v051.h"

#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

Q4_HKV_STATIC_ASSERT(sizeof(off_t) >= 8u,
                     "q4_hkv_v051.c requires 64-bit off_t (_FILE_OFFSET_BITS=64)");

#ifndef O_NOFOLLOW
#define O_NOFOLLOW 0
#endif
#ifndef O_CLOEXEC
#define O_CLOEXEC 0
#endif

/* =========================================================================
 * 0. Internal Overflow-Safe & Little-Endian Helpers
 * ========================================================================= */

static inline bool hkv_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0ULL && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

static inline bool hkv_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return false;
    *out = a + b;
    return true;
}

static inline bool hkv_u64_fits_size(uint64_t v) {
#if SIZE_MAX < UINT64_MAX
    return v <= (uint64_t)SIZE_MAX;
#else
    (void)v;
    return true;
#endif
}

static inline bool hkv_f32_nonfinite(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    return ((u & 0x7F800000u) == 0x7F800000u);
}

static inline bool hkv_f64_nonfinite(double x) {
    uint64_t u = 0ULL;
    memcpy(&u, &x, sizeof(u));
    return ((u & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL);
}

static inline bool hkv_buf_nonfinite(const float *x, uint32_t n) {
    for (uint32_t i = 0u; i < n; ++i) {
        if (hkv_f32_nonfinite(x[i])) return true;
    }
    return false;
}

static inline uint16_t hkv_rd_le16(const uint8_t p[2]) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8u));
}

static inline uint32_t hkv_rd_le32(const uint8_t p[4]) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8u) |
           ((uint32_t)p[2] << 16u) |
           ((uint32_t)p[3] << 24u);
}

static inline uint64_t hkv_rd_le64(const uint8_t p[8]) {
    uint64_t v = 0ULL;
    for (int i = 0; i < 8; ++i) {
        v |= ((uint64_t)p[i]) << (uint32_t)(i * 8);
    }
    return v;
}

static inline void hkv_wr_le16(uint8_t p[2], uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8u) & 0xFFu);
}

static inline void hkv_wr_le32(uint8_t p[4], uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8u) & 0xFFu);
    p[2] = (uint8_t)((v >> 16u) & 0xFFu);
    p[3] = (uint8_t)((v >> 24u) & 0xFFu);
}

static inline void hkv_wr_le64(uint8_t p[8], uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        p[i] = (uint8_t)((v >> (uint32_t)(i * 8)) & 0xFFu);
    }
}

/* =========================================================================
 * 1. Enhancement 1: layer % R Staggered QSA Refresh + Guarded ri=16 Policy
 * ========================================================================= */

void q4_hkv_refresh_policy_default(q4_hkv_refresh_policy_t *out_policy) {
    if (!out_policy) return;
    memset(out_policy, 0, sizeof(*out_policy));
    out_policy->n_qsa_layers        = Q4_FA_QSA_LAYERS;
    out_policy->refresh_interval    = Q4_HKV051_REFRESH_DEFAULT; /* Conservative 8u */
    out_policy->drift_cos_tau       = Q4_HKV051_DRIFT_TAU_DEFAULT;
    out_policy->recent_seq_window   = Q4_FA_RECENT_TOKENS;
    out_policy->stagger_by_layer    = true;
    out_policy->has_drift_guard     = true;
    out_policy->allow_extended_ri16 = false; /* Opt-in only until Rule-1 confirms ri=16 */
}

int q4_hkv_refresh_policy_validate(const q4_hkv_refresh_policy_t *policy) {
    if (!policy) return Q4_HKV_ERR_INVALID_ARG;
    if (policy->n_qsa_layers == 0u || policy->n_qsa_layers > Q4_FA_MAX_QSA_LAYERS) {
        return Q4_HKV_ERR_INVALID_ARG;
    }
    if (policy->refresh_interval < Q4_HKV051_REFRESH_MIN ||
        policy->refresh_interval > Q4_HKV051_REFRESH_MAX) {
        return Q4_HKV_ERR_INVALID_ARG;
    }
    if (policy->refresh_interval > Q4_FA_HKV_REFRESH_MAX && !policy->allow_extended_ri16) {
        return Q4_HKV_ERR_INVALID_ARG;
    }
    if (policy->refresh_interval > Q4_HKV051_REFRESH_MIN) {
        if (!policy->has_drift_guard) return Q4_HKV_ERR_INVALID_ARG;
        if (hkv_f32_nonfinite(policy->drift_cos_tau) ||
            policy->drift_cos_tau < Q4_HKV051_DRIFT_TAU_MIN ||
            policy->drift_cos_tau >= 1.0f) {
            return Q4_HKV_ERR_INVALID_ARG;
        }
    }
    return Q4_HKV_OK;
}

uint32_t q4_hkv_stagger_max_concurrent_layers(uint32_t n_qsa_layers,
                                              uint32_t refresh_interval,
                                              bool stagger_by_layer) {
    if (n_qsa_layers == 0u) return 0u;
    if (!stagger_by_layer || refresh_interval <= 1u) return n_qsa_layers;
    return (n_qsa_layers + refresh_interval - 1u) / refresh_interval;
}

bool q4_hkv_stagger_phase_due(uint64_t decode_step,
                              uint32_t qsa_slot,
                              uint32_t n_qsa_layers,
                              uint32_t refresh_interval,
                              bool stagger_by_layer) {
    if (refresh_interval <= 1u) return true;
    uint64_t r = (uint64_t)refresh_interval;
    if (!stagger_by_layer) {
        return (decode_step % r) == 0ULL;
    }
    /* Evenly distribute layer phases across [0..R-1]: phase_j = (j * R) / L.
     * For L=10, R=16 this yields {0,1,3,4,6,8,9,11,12,14} (<=1 layer/step);
     * for L=10, R=8  this yields {0,0,1,2,3,4,4,5,6,7}   (<=2 layers/step). */
    uint64_t denom = (n_qsa_layers > 0u) ? (uint64_t)n_qsa_layers : r;
    uint64_t slot_phase = (((uint64_t)qsa_slot * r) / denom) % r;
    return (decode_step % r) == slot_phase;
}

static uint32_t stagger_compute_peak_from_phases(const q4_hkv_stagger_scheduler_t *sched) {
    const uint32_t L = sched->policy.n_qsa_layers;
    const uint32_t R = sched->policy.refresh_interval;
    if (L == 0u) return 0u;
    if (!sched->policy.stagger_by_layer || R <= 1u) return L;
    uint32_t counts[Q4_HKV051_REFRESH_MAX];
    memset(counts, 0, sizeof(counts));
    uint32_t peak = 0u;
    for (uint32_t j = 0u; j < L && j < Q4_FA_MAX_QSA_LAYERS; ++j) {
        uint32_t ph = sched->refresh_phase[j] % R;
        if (ph < Q4_HKV051_REFRESH_MAX) {
            counts[ph]++;
            if (counts[ph] > peak) peak = counts[ph];
        }
    }
    return peak;
}

static void stagger_init_default_phases(q4_hkv_stagger_scheduler_t *sched) {
    const uint32_t L = sched->policy.n_qsa_layers;
    const uint32_t R = sched->policy.refresh_interval;
    for (uint32_t j = 0u; j < Q4_FA_MAX_QSA_LAYERS; ++j) {
        sched->flush_phase[j] = j;
        if (j < L && R > 1u && sched->policy.stagger_by_layer) {
            sched->refresh_phase[j] =
                (uint32_t)((((uint64_t)j * (uint64_t)R) / (uint64_t)L) % (uint64_t)R);
        } else {
            sched->refresh_phase[j] = 0u;
        }
    }
    sched->has_custom_phases = false;
    sched->stats.theoretical_stagger_peak = stagger_compute_peak_from_phases(sched);
}

int q4_hkv_stagger_init(q4_hkv_stagger_scheduler_t *sched,
                        const q4_hkv_refresh_policy_t *policy) {
    if (!sched) return Q4_HKV_ERR_INVALID_ARG;
    q4_hkv_refresh_policy_t def;
    if (!policy) {
        q4_hkv_refresh_policy_default(&def);
        policy = &def;
    }
    int vrc = q4_hkv_refresh_policy_validate(policy);
    if (vrc != Q4_HKV_OK) return vrc;

    memset(sched, 0, sizeof(*sched));
    sched->policy = *policy;
    if (sched->policy.recent_seq_window == 0u) {
        sched->policy.recent_seq_window = Q4_FA_RECENT_TOKENS;
    }
    stagger_init_default_phases(sched);
    return Q4_HKV_OK;
}

void q4_hkv_stagger_reset(q4_hkv_stagger_scheduler_t *sched) {
    if (!sched) return;
    q4_hkv_refresh_policy_t saved_pol = sched->policy;
    uint32_t saved_flush[Q4_FA_MAX_QSA_LAYERS];
    uint32_t saved_refresh[Q4_FA_MAX_QSA_LAYERS];
    bool saved_custom = sched->has_custom_phases;
    memcpy(saved_flush, sched->flush_phase, sizeof(saved_flush));
    memcpy(saved_refresh, sched->refresh_phase, sizeof(saved_refresh));

    memset(sched, 0, sizeof(*sched));
    sched->policy            = saved_pol;
    sched->has_custom_phases = saved_custom;
    memcpy(sched->flush_phase, saved_flush, sizeof(saved_flush));
    memcpy(sched->refresh_phase, saved_refresh, sizeof(saved_refresh));
    sched->stats.theoretical_stagger_peak = stagger_compute_peak_from_phases(sched);
}

int q4_hkv_stagger_eval(q4_hkv_stagger_scheduler_t *sched,
                        uint32_t qsa_slot,
                        uint64_t decode_step,
                        uint32_t seq_len,
                        const float q_ix_512[Q4_FA_IDX_Q_FLOATS],
                        q4_hkv_refresh_decision_t *out_dec) {
    if (!sched || !q_ix_512 || !out_dec || qsa_slot >= sched->policy.n_qsa_layers) {
        return Q4_HKV_ERR_INVALID_ARG;
    }
    memset(out_dec, 0, sizeof(*out_dec));
    const uint32_t eff_r = sched->policy.refresh_interval;
    const uint32_t slot_phase = (sched->policy.stagger_by_layer && eff_r > 1u)
                              ? (sched->refresh_phase[qsa_slot] % eff_r)
                              : 0u;
    out_dec->stagger_phase = slot_phase;
    sched->stats.total_evals++;

    const q4_hkv_stagger_layer_t *ls = &sched->layers[qsa_slot];
    if (eff_r <= Q4_HKV051_REFRESH_MIN) {
        out_dec->should_refresh = true;
        out_dec->reason         = ls->valid ? Q4_HKV_REFRESH_SCHEDULED : Q4_HKV_REFRESH_COLD_INIT;
        out_dec->query_cosine   = ls->valid ? q4_fa_query_cosine_512(q_ix_512, ls->last_q_ix) : 1.0f;
        return Q4_HKV_OK;
    }
    if (!ls->valid) {
        out_dec->should_refresh = true;
        out_dec->reason         = Q4_HKV_REFRESH_COLD_INIT;
        out_dec->query_cosine   = 1.0f;
        return Q4_HKV_OK;
    }

    const float cos_val = q4_fa_query_cosine_512(q_ix_512, ls->last_q_ix);
    out_dec->query_cosine = cos_val;

    const uint64_t delta_steps = (decode_step >= ls->last_refresh_step)
                               ? (decode_step - ls->last_refresh_step)
                               : (uint64_t)eff_r;
    out_dec->steps_since_refresh = (delta_steps > (uint64_t)UINT32_MAX)
                                 ? UINT32_MAX : (uint32_t)delta_steps;

    /* 1. Mandatory query-drift safety guard (cos < 0.55 or non-finite -> immediate refresh!) */
    if (cos_val < sched->policy.drift_cos_tau) {
        out_dec->should_refresh = true;
        out_dec->reason         = Q4_HKV_REFRESH_DRIFT;
        return Q4_HKV_OK;
    }

    /* 2. Context-length jump past recent sidecar window */
    if (seq_len < ls->last_seq_len ||
        (seq_len - ls->last_seq_len) > sched->policy.recent_seq_window) {
        out_dec->should_refresh = true;
        out_dec->reason         = Q4_HKV_REFRESH_SEQ_JUMP;
        return Q4_HKV_OK;
    }

    /* 3. Per-slot (or custom PR #35 execution-rank) stagger phase OR hard period cap >= R */
    const bool due_by_phase = (delta_steps > 0ULL) &&
                              ((decode_step % (uint64_t)eff_r) == (uint64_t)slot_phase);
    const bool due_by_cap   = (delta_steps >= (uint64_t)eff_r);
    if (due_by_phase || due_by_cap) {
        out_dec->should_refresh = true;
        out_dec->reason         = Q4_HKV_REFRESH_SCHEDULED;
        return Q4_HKV_OK;
    }

    out_dec->should_refresh = false;
    out_dec->reason         = Q4_HKV_REFRESH_NONE;
    return Q4_HKV_OK;
}

int q4_hkv_stagger_commit_refresh(q4_hkv_stagger_scheduler_t *sched,
                                  uint32_t qsa_slot,
                                  uint64_t decode_step,
                                  uint32_t seq_len,
                                  const float q_ix_512[Q4_FA_IDX_Q_FLOATS],
                                  q4_hkv_refresh_reason_t reason) {
    if (!sched || !q_ix_512 || qsa_slot >= sched->policy.n_qsa_layers) {
        return Q4_HKV_ERR_INVALID_ARG;
    }
    if (hkv_buf_nonfinite(q_ix_512, Q4_FA_IDX_Q_FLOATS)) {
        return Q4_HKV_ERR_NONFINITE;
    }
    q4_hkv_stagger_layer_t *ls = &sched->layers[qsa_slot];
    ls->valid             = true;
    ls->last_refresh_step = decode_step;
    ls->last_seq_len      = seq_len;
    memcpy(ls->last_q_ix, q_ix_512, sizeof(ls->last_q_ix));

    switch (reason) {
        case Q4_HKV_REFRESH_COLD_INIT: sched->stats.cold_init_refreshes++; break;
        case Q4_HKV_REFRESH_DRIFT:     sched->stats.drift_refreshes++; break;
        case Q4_HKV_REFRESH_SEQ_JUMP:  sched->stats.seq_jump_refreshes++; break;
        default:                       sched->stats.scheduled_refreshes++; break;
    }

    if (reason != Q4_HKV_REFRESH_COLD_INIT && decode_step > 0ULL) {
        if (!sched->has_cur_step || sched->cur_step_tracked != decode_step) {
            sched->cur_step_tracked   = decode_step;
            sched->cur_step_refreshes = 1u;
            sched->has_cur_step       = true;
        } else {
            sched->cur_step_refreshes++;
        }
        if (sched->cur_step_refreshes > sched->stats.max_concurrent_steady_layers) {
            sched->stats.max_concurrent_steady_layers = sched->cur_step_refreshes;
        }
    }
    return Q4_HKV_OK;
}

int q4_hkv_stagger_commit_reuse(q4_hkv_stagger_scheduler_t *sched,
                                uint32_t qsa_slot) {
    if (!sched || qsa_slot >= sched->policy.n_qsa_layers) {
        return Q4_HKV_ERR_INVALID_ARG;
    }
    sched->stats.total_reuses++;
    return Q4_HKV_OK;
}

void q4_hkv_stagger_get_stats(const q4_hkv_stagger_scheduler_t *sched,
                              q4_hkv_stagger_stats_t *out_stats) {
    if (!out_stats) return;
    memset(out_stats, 0, sizeof(*out_stats));
    if (!sched) return;
    *out_stats = sched->stats;
}

int q4_hkv_stagger_set_phases(q4_hkv_stagger_scheduler_t *sched,
                              const uint32_t *flush_phase,
                              const uint32_t *refresh_phase_opt,
                              uint32_t n_layers) {
    if (!sched || !flush_phase) return Q4_HKV_ERR_INVALID_ARG;
    const uint32_t L = sched->policy.n_qsa_layers;
    const uint32_t R = sched->policy.refresh_interval;
    if (L == 0u || L > Q4_FA_MAX_QSA_LAYERS || n_layers != L || R == 0u) {
        return Q4_HKV_ERR_INVALID_ARG;
    }

    uint32_t new_flush[Q4_FA_MAX_QSA_LAYERS];
    uint32_t new_refresh[Q4_FA_MAX_QSA_LAYERS];
    memset(new_flush, 0, sizeof(new_flush));
    memset(new_refresh, 0, sizeof(new_refresh));

    for (uint32_t j = 0u; j < L; ++j) {
        if (flush_phase[j] >= L) return Q4_HKV_ERR_INVALID_ARG;
        new_flush[j] = flush_phase[j];
        if (refresh_phase_opt) {
            if (refresh_phase_opt[j] >= R) return Q4_HKV_ERR_INVALID_ARG;
            new_refresh[j] = refresh_phase_opt[j];
        } else if (R > 1u && sched->policy.stagger_by_layer) {
            new_refresh[j] =
                (uint32_t)((((uint64_t)flush_phase[j] * (uint64_t)R) / (uint64_t)L) % (uint64_t)R);
        } else {
            new_refresh[j] = 0u;
        }
    }

    memcpy(sched->flush_phase, new_flush, sizeof(new_flush));
    memcpy(sched->refresh_phase, new_refresh, sizeof(new_refresh));
    sched->has_custom_phases = true;
    sched->stats.theoretical_stagger_peak = stagger_compute_peak_from_phases(sched);
    return Q4_HKV_OK;
}

int q4_hkv_stagger_get_phases(const q4_hkv_stagger_scheduler_t *sched,
                              uint32_t *out_flush_phase_opt,
                              uint32_t *out_refresh_phase_opt,
                              uint32_t n_layers) {
    if (!sched) return Q4_HKV_ERR_INVALID_ARG;
    const uint32_t L = sched->policy.n_qsa_layers;
    if (L == 0u || L > Q4_FA_MAX_QSA_LAYERS || n_layers < L) {
        return Q4_HKV_ERR_INVALID_ARG;
    }
    for (uint32_t j = 0u; j < L; ++j) {
        if (out_flush_phase_opt)   out_flush_phase_opt[j]   = sched->flush_phase[j];
        if (out_refresh_phase_opt) out_refresh_phase_opt[j] = sched->refresh_phase[j];
    }
    return Q4_HKV_OK;
}

int q4_hkv_stagger_encode_phase_manifest(const q4_hkv_stagger_scheduler_t *sched,
                                         uint8_t out_buf[Q4_HKV_PHASE_MANIFEST_BYTES]) {
    if (!sched || !out_buf) return Q4_HKV_ERR_INVALID_ARG;
    const uint32_t L = sched->policy.n_qsa_layers;
    const uint32_t R = sched->policy.refresh_interval;
    if (L == 0u || L > Q4_FA_MAX_QSA_LAYERS ||
        R < Q4_HKV051_REFRESH_MIN || R > Q4_HKV051_REFRESH_MAX) {
        return Q4_HKV_ERR_INVALID_ARG;
    }

    memset(out_buf, 0, Q4_HKV_PHASE_MANIFEST_BYTES);
    hkv_wr_le32(out_buf + 0,  Q4_HKV_PHASE_MAGIC);
    hkv_wr_le16(out_buf + 4,  (uint16_t)Q4_HKV_PHASE_VER_CURRENT);
    hkv_wr_le16(out_buf + 6,  (uint16_t)(Q4_HKV_PHASE_FLAG_HAS_REFRESH | Q4_HKV_PHASE_FLAG_HAS_FLUSH));
    hkv_wr_le32(out_buf + 8,  L);
    hkv_wr_le32(out_buf + 12, R);
    for (uint32_t j = 0u; j < Q4_FA_MAX_QSA_LAYERS; ++j) {
        const uint32_t fl = (j < L) ? sched->flush_phase[j] : 0u;
        const uint32_t rf = (j < L) ? sched->refresh_phase[j] : 0u;
        hkv_wr_le32(out_buf + 16u + j * 4u, fl);
        hkv_wr_le32(out_buf + 60u + j * 4u, rf);
    }
    hkv_wr_le32(out_buf + 104, 0u);
    const uint32_t crc = q4_fa_crc32(out_buf, 108u);
    hkv_wr_le32(out_buf + 108, crc);
    return Q4_HKV_OK;
}

int q4_hkv_stagger_decode_phase_manifest(q4_hkv_stagger_scheduler_t *sched,
                                         const uint8_t buf[Q4_HKV_PHASE_MANIFEST_BYTES],
                                         uint32_t override_refresh_interval_or_0) {
    if (!sched || !buf) return Q4_HKV_ERR_INVALID_ARG;
    if (hkv_rd_le32(buf + 0) != Q4_HKV_PHASE_MAGIC) return Q4_HKV_ERR_CORRUPT;
    const uint16_t ver   = hkv_rd_le16(buf + 4);
    const uint16_t flags = hkv_rd_le16(buf + 6);
    if (ver != Q4_HKV_PHASE_VER_LEGACY && ver != Q4_HKV_PHASE_VER_CURRENT) {
        return Q4_HKV_ERR_CORRUPT;
    }
    if ((flags & ~(uint16_t)(Q4_HKV_PHASE_FLAG_HAS_REFRESH | Q4_HKV_PHASE_FLAG_HAS_FLUSH)) != 0u) {
        return Q4_HKV_ERR_CORRUPT;
    }
    const uint32_t exp_crc = hkv_rd_le32(buf + 108);
    if (q4_fa_crc32(buf, 108u) != exp_crc) return Q4_HKV_ERR_CORRUPT;

    const uint32_t L        = hkv_rd_le32(buf + 8);
    const uint32_t saved_ri = hkv_rd_le32(buf + 12);
    if (L == 0u || L > Q4_FA_MAX_QSA_LAYERS || L != sched->policy.n_qsa_layers) {
        return Q4_HKV_ERR_CORRUPT;
    }
    if (saved_ri < Q4_HKV051_REFRESH_MIN || saved_ri > Q4_HKV051_REFRESH_MAX) {
        return Q4_HKV_ERR_CORRUPT;
    }

    const uint32_t eff_ri = (override_refresh_interval_or_0 != 0u)
                          ? override_refresh_interval_or_0
                          : saved_ri;

    q4_hkv_refresh_policy_t check_pol = sched->policy;
    check_pol.refresh_interval = eff_ri;
    int vrc = q4_hkv_refresh_policy_validate(&check_pol);
    if (vrc != Q4_HKV_OK) return vrc;

    const bool has_flush   = (ver >= Q4_HKV_PHASE_VER_CURRENT) &&
                             ((flags & Q4_HKV_PHASE_FLAG_HAS_FLUSH) != 0u);
    const bool has_refresh = ((flags & Q4_HKV_PHASE_FLAG_HAS_REFRESH) != 0u);

    uint32_t new_flush[Q4_FA_MAX_QSA_LAYERS];
    uint32_t new_refresh[Q4_FA_MAX_QSA_LAYERS];
    memset(new_flush, 0, sizeof(new_flush));
    memset(new_refresh, 0, sizeof(new_refresh));

    for (uint32_t j = 0u; j < L; ++j) {
        if (has_flush) {
            uint32_t fl = hkv_rd_le32(buf + 16u + j * 4u);
            if (fl >= L) return Q4_HKV_ERR_CORRUPT;
            new_flush[j] = fl;
        } else {
            /* Legacy manifest fallback: sequential slot order */
            new_flush[j] = j;
        }

        if (override_refresh_interval_or_0 == 0u && has_refresh) {
            uint32_t rf = hkv_rd_le32(buf + 60u + j * 4u);
            if (rf >= eff_ri) return Q4_HKV_ERR_CORRUPT;
            new_refresh[j] = rf;
        } else if (eff_ri > 1u && check_pol.stagger_by_layer) {
            /* PR #35: Rescale refresh_phase using preserved execution rank flush_phase[j] */
            new_refresh[j] =
                (uint32_t)((((uint64_t)new_flush[j] * (uint64_t)eff_ri) / (uint64_t)L) % (uint64_t)eff_ri);
        } else {
            new_refresh[j] = 0u;
        }
    }

    sched->policy.refresh_interval = eff_ri;
    memcpy(sched->flush_phase, new_flush, sizeof(new_flush));
    memcpy(sched->refresh_phase, new_refresh, sizeof(new_refresh));
    sched->has_custom_phases = (has_flush || has_refresh);
    sched->stats.theoretical_stagger_peak = stagger_compute_peak_from_phases(sched);
    return Q4_HKV_OK;
}

int q4_hkv_stagger_save_phase_file(const q4_hkv_stagger_scheduler_t *sched,
                                   const char *path,
                                   q4_kv_aead_session_t *aead_or_null) {
    if (!sched || !path || path[0] == '\0' || strlen(path) >= 440u) {
        return Q4_HKV_ERR_INVALID_ARG;
    }
    uint8_t raw[Q4_HKV_PHASE_MANIFEST_BYTES];
    int erc = q4_hkv_stagger_encode_phase_manifest(sched, raw);
    if (erc != Q4_HKV_OK) return erc;

    static const uint8_t PHASE_AAD[7] = { 'Q', '4', 'P', 'H', '_', 'V', '2' };
    if (aead_or_null) {
        int arc = q4_kv_aead_seal_file_atomic(aead_or_null, path,
                                              Q4_AEAD_KIND_Q4STATE, 0ULL,
                                              PHASE_AAD, sizeof(PHASE_AAD),
                                              raw, sizeof(raw), NULL);
        if (arc != Q4_AEAD_OK) {
            return (arc == Q4_AEAD_ERR_IO) ? Q4_HKV_ERR_IO : Q4_HKV_ERR_CRYPTO;
        }
        return Q4_HKV_OK;
    }

    uint32_t rnd = 0u;
    (void)q4_kv_aead_os_random((uint8_t *)&rnd, sizeof(rnd));
    char tmp_path[512];
    int wn = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%lu.%08x",
                      path, (unsigned long)getpid(), (unsigned)rnd);
    if (wn <= 0 || (size_t)wn >= sizeof(tmp_path)) return Q4_HKV_ERR_INVALID_ARG;

    int fd = open(tmp_path, O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC | O_WRONLY, 0600);
    if (fd < 0) return Q4_HKV_ERR_IO;

    size_t done = 0u;
    while (done < sizeof(raw)) {
        ssize_t n = pwrite(fd, raw + done, sizeof(raw) - done, (off_t)done);
        if (n < 0) {
            if (errno == EINTR) continue;
            close(fd);
            unlink(tmp_path);
            return Q4_HKV_ERR_IO;
        }
        if (n == 0) {
            close(fd);
            unlink(tmp_path);
            return Q4_HKV_ERR_IO;
        }
        done += (size_t)n;
    }
    if (fsync(fd) != 0) {
        close(fd);
        unlink(tmp_path);
        return Q4_HKV_ERR_IO;
    }
    if (close(fd) != 0) {
        unlink(tmp_path);
        return Q4_HKV_ERR_IO;
    }
    if (rename(tmp_path, path) != 0) {
        unlink(tmp_path);
        return Q4_HKV_ERR_IO;
    }
    return Q4_HKV_OK;
}

int q4_hkv_stagger_load_phase_file(q4_hkv_stagger_scheduler_t *sched,
                                   const char *path,
                                   q4_kv_aead_session_t *aead_or_null,
                                   uint32_t override_refresh_interval_or_0) {
    if (!sched || !path || path[0] == '\0' || strlen(path) >= 440u) {
        return Q4_HKV_ERR_INVALID_ARG;
    }

    static const uint8_t PHASE_AAD[7] = { 'Q', '4', 'P', 'H', '_', 'V', '2' };
    if (aead_or_null) {
        uint8_t *pt = NULL;
        size_t pt_len = 0u;
        int arc = q4_kv_aead_open_file_verified(aead_or_null, path,
                                                Q4_AEAD_KIND_Q4STATE, 0ULL,
                                                PHASE_AAD, sizeof(PHASE_AAD),
                                                &pt, &pt_len);
        if (arc != Q4_AEAD_OK) {
            if (pt) {
                q4_kv_aead_secure_zero(pt, pt_len);
                free(pt);
            }
            return (arc == Q4_AEAD_ERR_IO) ? Q4_HKV_ERR_IO : Q4_HKV_ERR_CRYPTO;
        }
        if (!pt || pt_len != Q4_HKV_PHASE_MANIFEST_BYTES) {
            if (pt) {
                q4_kv_aead_secure_zero(pt, pt_len);
                free(pt);
            }
            return Q4_HKV_ERR_CORRUPT;
        }
        int drc = q4_hkv_stagger_decode_phase_manifest(sched, pt, override_refresh_interval_or_0);
        q4_kv_aead_secure_zero(pt, pt_len);
        free(pt);
        return drc;
    }

    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return Q4_HKV_ERR_IO;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size != (off_t)Q4_HKV_PHASE_MANIFEST_BYTES) {
        close(fd);
        return Q4_HKV_ERR_CORRUPT;
    }
    {
        int fl = fcntl(fd, F_GETFL);
        if (fl < 0 || fcntl(fd, F_SETFL, fl & ~O_NONBLOCK) != 0) {
            close(fd);
            return Q4_HKV_ERR_IO;
        }
    }

    uint8_t raw[Q4_HKV_PHASE_MANIFEST_BYTES];
    size_t done = 0u;
    while (done < sizeof(raw)) {
        ssize_t n = pread(fd, raw + done, sizeof(raw) - done, (off_t)done);
        if (n < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return Q4_HKV_ERR_IO;
        }
        if (n == 0) {
            close(fd);
            return Q4_HKV_ERR_CORRUPT;
        }
        done += (size_t)n;
    }
    close(fd);
    return q4_hkv_stagger_decode_phase_manifest(sched, raw, override_refresh_interval_or_0);
}

/* =========================================================================
 * 2. Enhancement 2: Layerwise Prefill L4 KV Spill Planner & Executor
 * ========================================================================= */

int q4_hkv_layerwise_plan_compute(uint32_t n_qsa_layers,
                                  uint32_t prefill_tokens,
                                  uint32_t kv_bytes_per_tok_layer,
                                  uint64_t ram_budget_bytes,
                                  q4_hkv_layerwise_plan_t *out_plan) {
    if (!out_plan) return Q4_HKV_ERR_INVALID_ARG;
    memset(out_plan, 0, sizeof(*out_plan));

    if (n_qsa_layers == 0u || n_qsa_layers > Q4_FA_MAX_QSA_LAYERS ||
        prefill_tokens == 0u || prefill_tokens > Q4_FA_MAX_CTX_TOKENS ||
        kv_bytes_per_tok_layer == 0u) {
        return Q4_HKV_ERR_INVALID_ARG;
    }

    uint64_t single_layer_b = 0ULL;
    uint64_t multi_layer_b  = 0ULL;
    if (!hkv_mul_u64((uint64_t)prefill_tokens, (uint64_t)kv_bytes_per_tok_layer, &single_layer_b) ||
        !hkv_mul_u64(single_layer_b, (uint64_t)n_qsa_layers, &multi_layer_b)) {
        return Q4_HKV_ERR_OVERFLOW;
    }

    const uint32_t pages_per_layer = (prefill_tokens + Q4_FA_TOKENS_PER_PAGE - 1u)
                                   / Q4_FA_TOKENS_PER_PAGE;
    uint64_t total_pages_u64 = 0ULL;
    uint64_t ufs_bytes = 0ULL;
    if (!hkv_mul_u64((uint64_t)pages_per_layer, (uint64_t)n_qsa_layers, &total_pages_u64) ||
        !hkv_mul_u64(total_pages_u64, (uint64_t)Q4_FA_PAGE_BYTES, &ufs_bytes)) {
        return Q4_HKV_ERR_OVERFLOW;
    }

    /* Compute chunk_tokens (multiple of 8 tokens/page) bounded by ram_budget_bytes */
    const uint64_t page_io_overhead = (uint64_t)Q4_FA_PAGE_BYTES * 2ULL; /* pack + optional AEAD */
    uint32_t chunk_toks = prefill_tokens;
    if (ram_budget_bytes > 0ULL && single_layer_b + page_io_overhead > ram_budget_bytes) {
        uint64_t avail = (ram_budget_bytes > page_io_overhead)
                       ? (ram_budget_bytes - page_io_overhead) : 0ULL;
        uint64_t max_toks = avail / (uint64_t)kv_bytes_per_tok_layer;
        max_toks = (max_toks / (uint64_t)Q4_FA_TOKENS_PER_PAGE) * (uint64_t)Q4_FA_TOKENS_PER_PAGE;
        if (max_toks < (uint64_t)Q4_FA_TOKENS_PER_PAGE) {
            max_toks = (uint64_t)Q4_FA_TOKENS_PER_PAGE;
        }
        if (max_toks < (uint64_t)chunk_toks) chunk_toks = (uint32_t)max_toks;
    }

    uint64_t chunk_bytes = 0ULL;
    uint64_t peak_ram    = 0ULL;
    if (!hkv_mul_u64((uint64_t)chunk_toks, (uint64_t)kv_bytes_per_tok_layer, &chunk_bytes) ||
        !hkv_add_u64(chunk_bytes, page_io_overhead, &peak_ram)) {
        return Q4_HKV_ERR_OVERFLOW;
    }

    out_plan->n_qsa_layers              = n_qsa_layers;
    out_plan->prefill_tokens            = prefill_tokens;
    out_plan->kv_bytes_per_tok_layer    = kv_bytes_per_tok_layer;
    out_plan->pages_per_layer           = pages_per_layer;
    out_plan->chunk_tokens              = chunk_toks;
    out_plan->chunks_per_layer          = (prefill_tokens + chunk_toks - 1u) / chunk_toks;
    out_plan->multilayer_buffered_bytes = multi_layer_b;
    out_plan->single_layer_full_bytes   = single_layer_b;
    out_plan->layerwise_peak_ram_bytes  = peak_ram;
    out_plan->ram_saved_bytes           = (multi_layer_b > peak_ram) ? (multi_layer_b - peak_ram) : 0ULL;
    out_plan->total_ufs_spill_bytes     = ufs_bytes;
    out_plan->multilayer_buffered_gib   = (double)multi_layer_b / (1024.0 * 1024.0 * 1024.0);
    out_plan->layerwise_peak_ram_mib    = (double)peak_ram / (1024.0 * 1024.0);
    out_plan->ram_saved_gib             = (double)out_plan->ram_saved_bytes / (1024.0 * 1024.0 * 1024.0);
    out_plan->within_ram_budget         = (ram_budget_bytes == 0ULL) || (peak_ram <= ram_budget_bytes);
    return Q4_HKV_OK;
}

typedef struct lw_stage_buf_s {
    float            k_page[Q4_FA_TOKENS_PER_PAGE * Q4_HKV_THINK_KV_FLOATS];
    float            v_page[Q4_FA_TOKENS_PER_PAGE * Q4_HKV_THINK_KV_FLOATS];
    q4_fa_ufs_page_t packed_page;
    uint8_t          aead_ct[Q4_FA_PAGE_BYTES];
    uint32_t         open_page_id;
    uint16_t         open_valid_toks;
    uint32_t         expected_next_pos;
} lw_stage_buf_t;

struct q4_hkv_layerwise_prefill {
    uint32_t                 n_qsa_layers;
    uint64_t                 generation_id;
    uint64_t                 next_write_seq;
    q4_flashadapter_kv_t    *fa;
    q4_kv_aead_session_t    *aead;
    q4_hkv_l4_page_sink_fn   sink_cb;
    void                    *sink_user;
    uint32_t                 active_layer;
    lw_stage_buf_t          *stage; /* Allocated ONLY while a layer is active -> 0 idle RAM! */
    q4_hkv_layerwise_stats_t stats;
};

q4_hkv_layerwise_prefill_t *q4_hkv_layerwise_prefill_create(uint32_t n_qsa_layers,
                                                            uint64_t generation_id,
                                                            q4_flashadapter_kv_t *fa_opt,
                                                            q4_kv_aead_session_t *aead_opt,
                                                            q4_hkv_l4_page_sink_fn sink_cb_opt,
                                                            void *sink_user_opt) {
    if (n_qsa_layers == 0u || n_qsa_layers > Q4_FA_MAX_QSA_LAYERS) return NULL;
    q4_hkv_layerwise_prefill_t *ctx = (q4_hkv_layerwise_prefill_t *)calloc(1u, sizeof(*ctx));
    if (!ctx) return NULL;
    ctx->n_qsa_layers            = n_qsa_layers;
    ctx->generation_id           = generation_id;
    ctx->next_write_seq          = 1ULL;
    ctx->fa                      = fa_opt;
    ctx->aead                    = aead_opt;
    ctx->sink_cb                 = sink_cb_opt;
    ctx->sink_user               = sink_user_opt;
    ctx->active_layer            = UINT32_MAX;
    ctx->stats.active_layer_slot = UINT32_MAX;
    return ctx;
}

void q4_hkv_layerwise_prefill_destroy(q4_hkv_layerwise_prefill_t *ctx) {
    if (!ctx) return;
    if (ctx->stage) {
        q4_kv_aead_secure_zero(ctx->stage, sizeof(*ctx->stage));
        free(ctx->stage);
        ctx->stage = NULL;
    }
    free(ctx);
}

static int lw_flush_open_page(q4_hkv_layerwise_prefill_t *ctx) {
    lw_stage_buf_t *st = ctx->stage;
    if (!st || st->open_valid_toks == 0u) return Q4_HKV_OK;

    const uint64_t wseq = ctx->next_write_seq++;
    int prc = q4_fa_pack_page4k_tq_k4v3((uint16_t)ctx->active_layer,
                                        st->open_page_id,
                                        wseq,
                                        st->k_page,
                                        st->v_page,
                                        st->open_valid_toks,
                                        &st->packed_page);
    if (prc != Q4_FA_OK) {
        return (prc == Q4_FA_ERR_NONFINITE) ? Q4_HKV_ERR_NONFINITE : Q4_HKV_ERR_INVALID_ARG;
    }

    uint8_t nonce[Q4_AEAD_NONCE_BYTES];
    uint8_t tag[Q4_AEAD_TAG_BYTES];
    const uint8_t *ct_ptr    = NULL;
    const uint8_t *nonce_ptr = NULL;
    const uint8_t *tag_ptr   = NULL;

    if (ctx->aead) {
        int arc = q4_kv_aead_seal_page4k(ctx->aead,
                                         (uint16_t)ctx->active_layer,
                                         st->open_page_id,
                                         wseq,
                                         ctx->generation_id,
                                         (const uint8_t *)&st->packed_page,
                                         nonce,
                                         st->aead_ct,
                                         tag);
        if (arc != Q4_AEAD_OK) return Q4_HKV_ERR_CRYPTO;
        ct_ptr    = st->aead_ct;
        nonce_ptr = nonce;
        tag_ptr   = tag;
        ctx->stats.aead_pages_sealed++;
    }

    if (ctx->sink_cb) {
        int src = ctx->sink_cb(ctx->sink_user, ctx->active_layer, st->open_page_id,
                               &st->packed_page, ct_ptr, nonce_ptr, tag_ptr);
        if (src != 0) return Q4_HKV_ERR_IO;
    }

    ctx->stats.pages_spilled++;
    ctx->stats.ufs_bytes_written += (uint64_t)Q4_FA_PAGE_BYTES;
    memset(st->k_page, 0, sizeof(st->k_page));
    memset(st->v_page, 0, sizeof(st->v_page));
    st->open_valid_toks = 0u;
    st->open_page_id    = UINT32_MAX;
    return Q4_HKV_OK;
}

int q4_hkv_layerwise_begin_layer(q4_hkv_layerwise_prefill_t *ctx, uint32_t qsa_slot) {
    if (!ctx || qsa_slot >= ctx->n_qsa_layers) return Q4_HKV_ERR_INVALID_ARG;
    if (ctx->active_layer != UINT32_MAX) return Q4_HKV_ERR_STATE;

    lw_stage_buf_t *st = (lw_stage_buf_t *)calloc(1u, sizeof(*st));
    if (!st) return Q4_HKV_ERR_OOM;
    st->open_page_id = UINT32_MAX;

    ctx->stage                       = st;
    ctx->active_layer                = qsa_slot;
    ctx->stats.active_layer_slot     = qsa_slot;
    ctx->stats.current_staging_bytes = (uint64_t)sizeof(*st);
    if (ctx->stats.current_staging_bytes > ctx->stats.peak_staging_bytes) {
        ctx->stats.peak_staging_bytes = ctx->stats.current_staging_bytes;
    }
    return Q4_HKV_OK;
}

int q4_hkv_layerwise_ingest(q4_hkv_layerwise_prefill_t *ctx,
                            uint32_t start_pos,
                            const float *k_post_rope_nx512,
                            const float *v_nx512,
                            const float *idx_k_nx128_opt,
                            uint32_t n_tokens) {
    if (!ctx || ctx->active_layer == UINT32_MAX || !ctx->stage) return Q4_HKV_ERR_STATE;
    if (n_tokens == 0u) return Q4_HKV_OK;
    if (!k_post_rope_nx512 || !v_nx512) return Q4_HKV_ERR_INVALID_ARG;
    if ((uint64_t)start_pos + (uint64_t)n_tokens > (uint64_t)Q4_FA_MAX_CTX_TOKENS) {
        return Q4_HKV_ERR_OVERFLOW;
    }

    lw_stage_buf_t *st = ctx->stage;
    if (start_pos < st->expected_next_pos) return Q4_HKV_ERR_INVALID_ARG;
    for (uint32_t i = 0u; i < n_tokens; ++i) {
        const uint32_t pos = start_pos + i;
        const uint32_t pid = pos / Q4_FA_TOKENS_PER_PAGE;
        const uint32_t off = pos % Q4_FA_TOKENS_PER_PAGE;
        const float *kt = k_post_rope_nx512 + (size_t)i * (size_t)Q4_HKV_THINK_KV_FLOATS;
        const float *vt = v_nx512 + (size_t)i * (size_t)Q4_HKV_THINK_KV_FLOATS;
        const float *ik = idx_k_nx128_opt
                        ? (idx_k_nx128_opt + (size_t)i * (size_t)Q4_FA_IDX_DIM) : NULL;

        if (ctx->fa) {
            int frc = q4_fa_ingest_token(ctx->fa, ctx->active_layer, pos, kt, vt, ik);
            if (frc != Q4_FA_OK) {
                return (frc == Q4_FA_ERR_NONFINITE) ? Q4_HKV_ERR_NONFINITE : Q4_HKV_ERR_IO;
            }
        }

        if (st->open_valid_toks > 0u && st->open_page_id != pid) {
            int fl = lw_flush_open_page(ctx);
            if (fl != Q4_HKV_OK) return fl;
        }
        if (st->open_valid_toks == 0u) {
            memset(st->k_page, 0, sizeof(st->k_page));
            memset(st->v_page, 0, sizeof(st->v_page));
        }
        st->open_page_id = pid;
        memcpy(st->k_page + (size_t)off * (size_t)Q4_HKV_THINK_KV_FLOATS,
               kt, (size_t)Q4_HKV_THINK_KV_FLOATS * sizeof(float));
        memcpy(st->v_page + (size_t)off * (size_t)Q4_HKV_THINK_KV_FLOATS,
               vt, (size_t)Q4_HKV_THINK_KV_FLOATS * sizeof(float));
        if ((uint16_t)(off + 1u) > st->open_valid_toks) {
            st->open_valid_toks = (uint16_t)(off + 1u);
        }
        st->expected_next_pos = pos + 1u;
        ctx->stats.tokens_ingested++;

        if (st->open_valid_toks == Q4_FA_TOKENS_PER_PAGE) {
            int fl = lw_flush_open_page(ctx);
            if (fl != Q4_HKV_OK) return fl;
        }
    }
    return Q4_HKV_OK;
}

int q4_hkv_layerwise_finish_layer(q4_hkv_layerwise_prefill_t *ctx) {
    if (!ctx || ctx->active_layer == UINT32_MAX || !ctx->stage) return Q4_HKV_ERR_STATE;
    int fl = lw_flush_open_page(ctx);
    /* Immediately reclaim transient staging slab regardless of flush result */
    q4_kv_aead_secure_zero(ctx->stage, sizeof(*ctx->stage));
    free(ctx->stage);
    ctx->stage                       = NULL;
    ctx->active_layer                = UINT32_MAX;
    ctx->stats.active_layer_slot     = UINT32_MAX;
    ctx->stats.current_staging_bytes = 0ULL;
    if (fl == Q4_HKV_OK) ctx->stats.layers_completed++;
    return fl;
}

void q4_hkv_layerwise_get_stats(const q4_hkv_layerwise_prefill_t *ctx,
                                q4_hkv_layerwise_stats_t *out_stats) {
    if (!out_stats) return;
    memset(out_stats, 0, sizeof(*out_stats));
    if (!ctx) return;
    *out_stats = ctx->stats;
}

/* =========================================================================
 * 3. Enhancement 3: Width-Debiased SBOX Upper-Bound Stage-1a Pruning
 * ========================================================================= */

static int sbox_build_common(uint32_t base_r4_blk,
                             const float *bk_f32_opt,
                             const uint16_t *bk_f16_opt,
                             uint32_t n_blocks,
                             q4_hkv_sbox_t *out_box) {
    if (!out_box || n_blocks == 0u || (!bk_f32_opt && !bk_f16_opt)) {
        return Q4_HKV_ERR_INVALID_ARG;
    }
    memset(out_box, 0, sizeof(*out_box));

    double lo_d[Q4_HKV_SBOX_IDX_DIM];
    double hi_d[Q4_HKV_SBOX_IDX_DIM];
    for (uint32_t d = 0u; d < Q4_HKV_SBOX_IDX_DIM; ++d) {
        lo_d[d] = DBL_MAX;
        hi_d[d] = -DBL_MAX;
    }

    double global_min = DBL_MAX;
    double global_max = -DBL_MAX;
    double max_kn2    = 0.0;

    for (uint32_t b = 0u; b < n_blocks; ++b) {
        double kn2 = 0.0;
        for (uint32_t d = 0u; d < Q4_HKV_SBOX_IDX_DIM; ++d) {
            float v = bk_f32_opt
                    ? bk_f32_opt[(size_t)b * (size_t)Q4_HKV_SBOX_IDX_DIM + d]
                    : q4_tq_f16_to_f32(bk_f16_opt[(size_t)b * (size_t)Q4_HKV_SBOX_IDX_DIM + d]);
            if (hkv_f32_nonfinite(v)) return Q4_HKV_ERR_NONFINITE;
            double dv = (double)v;
            if (dv < lo_d[d]) lo_d[d] = dv;
            if (dv > hi_d[d]) hi_d[d] = dv;
            if (dv < global_min) global_min = dv;
            if (dv > global_max) global_max = dv;
            kn2 += dv * dv;
        }
        if (kn2 > max_kn2) max_kn2 = kn2;
    }

    /* Conservative outward quantization so dequant(lo_q) <= exact_lo and dequant(hi_q) >= exact_hi */
    float min_f = (float)global_min;
    if ((double)min_f > global_min) min_f = nextafterf(min_f, -FLT_MAX);

    double span = global_max - (double)min_f;
    float scale_f = 0.0f;
    if (span > 0.0) {
        scale_f = (float)((span / 255.0) * (1.0 + 1e-6));
        if (hkv_f32_nonfinite(scale_f)) return Q4_HKV_ERR_NONFINITE;
        while ((double)min_f + 255.0 * (double)scale_f < global_max) {
            scale_f = nextafterf(scale_f, FLT_MAX);
            if (hkv_f32_nonfinite(scale_f)) return Q4_HKV_ERR_NONFINITE;
        }
    }

    double center_d[Q4_HKV_SBOX_IDX_DIM];
    double sum_r = 0.0;
    double l2_r2 = 0.0;

    for (uint32_t d = 0u; d < Q4_HKV_SBOX_IDX_DIM; ++d) {
        uint8_t lq = 0u;
        uint8_t hq = 0u;
        if (scale_f > 0.0f) {
            double fl = floor((lo_d[d] - (double)min_f) / (double)scale_f);
            double fh = ceil((hi_d[d] - (double)min_f) / (double)scale_f);
            if (fl < 0.0) fl = 0.0;
            if (fl > 255.0) fl = 255.0;
            if (fh < 0.0) fh = 0.0;
            if (fh > 255.0) fh = 255.0;
            lq = (uint8_t)fl;
            hq = (uint8_t)fh;
            /* Enforce strict outward rounding even under FP32 evaluation */
            while (lq > 0u && ((double)min_f + (double)scale_f * (double)lq) > lo_d[d]) {
                lq--;
            }
            while (hq < 255u && ((double)min_f + (double)scale_f * (double)hq) < hi_d[d]) {
                hq++;
            }
            if (hq < lq) hq = lq;
        }
        out_box->lo_q[d] = lq;
        out_box->hi_q[d] = hq;
        double dl = (double)min_f + (double)scale_f * (double)lq;
        double dh = (double)min_f + (double)scale_f * (double)hq;
        center_d[d] = 0.5 * (dl + dh);
        double rd   = 0.5 * (dh - dl);
        sum_r += rd;
        l2_r2 += rd * rd;
    }

    /* Compute exact max L2 deviation from the dequantized SBOX center */
    double max_dev2 = 0.0;
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        double dev2 = 0.0;
        for (uint32_t d = 0u; d < Q4_HKV_SBOX_IDX_DIM; ++d) {
            float v = bk_f32_opt
                    ? bk_f32_opt[(size_t)b * (size_t)Q4_HKV_SBOX_IDX_DIM + d]
                    : q4_tq_f16_to_f32(bk_f16_opt[(size_t)b * (size_t)Q4_HKV_SBOX_IDX_DIM + d]);
            double diff = (double)v - center_d[d];
            dev2 += diff * diff;
        }
        if (dev2 > max_dev2) max_dev2 = dev2;
    }

    out_box->base_r4_blk     = base_r4_blk;
    out_box->n_blocks        = n_blocks;
    out_box->min_val         = min_f;
    out_box->scale           = scale_f;
    out_box->max_dev_l2      = (float)(sqrt(max_dev2) * (1.0 + 1e-5) + 1e-6);
    out_box->max_key_l2      = (float)(sqrt(max_kn2) * (1.0 + 1e-5) + 1e-6);
    out_box->sum_half_widths = (float)sum_r;
    out_box->l2_half_widths  = (float)sqrt(l2_r2);
    return Q4_HKV_OK;
}

int q4_hkv_sbox_build_f32(uint32_t base_r4_blk,
                          const float *bk_f32_nx128,
                          uint32_t n_blocks,
                          q4_hkv_sbox_t *out_box) {
    return sbox_build_common(base_r4_blk, bk_f32_nx128, NULL, n_blocks, out_box);
}

int q4_hkv_sbox_build_f16(uint32_t base_r4_blk,
                          const uint16_t *bk_f16_nx128,
                          uint32_t n_blocks,
                          q4_hkv_sbox_t *out_box) {
    return sbox_build_common(base_r4_blk, NULL, bk_f16_nx128, n_blocks, out_box);
}

int q4_hkv_sbox_eval_4h(const q4_hkv_sbox_t *box,
                        const float q_ix_512[Q4_FA_IDX_Q_FLOATS],
                        float debias_alpha,
                        float *out_upper_bound,
                        float *out_mid_score_opt,
                        float *out_debiased_score) {
    if (!box || !q_ix_512 || !out_upper_bound || !out_debiased_score) {
        return Q4_HKV_ERR_INVALID_ARG;
    }
    if (hkv_f32_nonfinite(debias_alpha) || debias_alpha < 0.0f) {
        return Q4_HKV_ERR_INVALID_ARG;
    }
    if (hkv_buf_nonfinite(q_ix_512, Q4_FA_IDX_Q_FLOATS)) {
        return Q4_HKV_ERR_NONFINITE;
    }

    /* sqrt(2 / (pi * 128)) = E[|u_d|] for unit-sphere isotropic u in R^128 */
    static const double ISO_WIDTH_FACTOR = 0.07052369794346953588;

    const double min_v = (double)box->min_val;
    const double sc    = (double)box->scale;
    double c_vec[Q4_HKV_SBOX_IDX_DIM];
    double r_vec[Q4_HKV_SBOX_IDX_DIM];
    for (uint32_t d = 0u; d < Q4_HKV_SBOX_IDX_DIM; ++d) {
        double lo = min_v + sc * (double)box->lo_q[d];
        double hi = min_v + sc * (double)box->hi_q[d];
        c_vec[d] = 0.5 * (lo + hi);
        r_vec[d] = 0.5 * (hi - lo);
    }

    double ub_total  = 0.0;
    double mid_total = 0.0;
    double deb_total = 0.0;
    const double alpha = (double)debias_alpha;

    for (uint32_t h = 0u; h < Q4_HKV_SBOX_IDX_HEADS; ++h) {
        const float *qh = q_ix_512 + (size_t)h * (size_t)Q4_HKV_SBOX_IDX_DIM;
        double c_dot = 0.0;
        double r_dot = 0.0;
        double qn2   = 0.0;
        for (uint32_t d = 0u; d < Q4_HKV_SBOX_IDX_DIM; ++d) {
            double qv = (double)qh[d];
            c_dot += qv * c_vec[d];
            r_dot += fabs(qv) * r_vec[d];
            qn2   += qv * qv;
        }
        const double q_norm   = sqrt(qn2);
        const double u_aabb   = c_dot + r_dot;
        const double u_ball   = c_dot + q_norm * (double)box->max_dev_l2;
        const double u_norm   = q_norm * (double)box->max_key_l2;

        /* Tightest admissible upper bound across AABB, inscribed ball, and norm */
        double u_h = u_aabb;
        if (u_ball < u_h) u_h = u_ball;
        if (u_norm < u_h) u_h = u_norm;
        /* Tiny upward FP guard guarantees 0 false negatives against FP32 dot products */
        u_h += 1e-5 * (fabs(u_h) + q_norm + 1e-6);
        if (u_h > 0.0) ub_total += u_h;
        if (c_dot > 0.0) mid_total += c_dot;

        /* Width-debiased priority score strips random-query box-width inflation */
        const double tight_rad = (r_dot < q_norm * (double)box->max_dev_l2)
                               ? r_dot : (q_norm * (double)box->max_dev_l2);
        const double iso_bias  = q_norm * ISO_WIDTH_FACTOR * (double)box->sum_half_widths;
        double rad_adj = tight_rad - alpha * iso_bias;
        if (rad_adj < 0.0) rad_adj = 0.0;
        double d_h = c_dot + rad_adj;
        if (d_h > u_h) d_h = u_h;
        if (d_h > 0.0) deb_total += d_h;
    }

    *out_upper_bound = (float)ub_total;
    if (out_mid_score_opt) *out_mid_score_opt = (float)mid_total;
    *out_debiased_score = (float)deb_total;
    return Q4_HKV_OK;
}

int q4_hkv_sbox_eval_linear_1h(const q4_hkv_sbox_t *box,
                               const float q_128[Q4_HKV_SBOX_IDX_DIM],
                               float debias_alpha,
                               float *out_upper_bound,
                               float *out_debiased_score) {
    if (!box || !q_128 || !out_upper_bound || !out_debiased_score) {
        return Q4_HKV_ERR_INVALID_ARG;
    }
    if (hkv_f32_nonfinite(debias_alpha) || debias_alpha < 0.0f) {
        return Q4_HKV_ERR_INVALID_ARG;
    }
    if (hkv_buf_nonfinite(q_128, Q4_HKV_SBOX_IDX_DIM)) {
        return Q4_HKV_ERR_NONFINITE;
    }

    const double min_v = (double)box->min_val;
    const double sc    = (double)box->scale;
    const double mean_half_w = (double)box->sum_half_widths / (double)Q4_HKV_SBOX_IDX_DIM;

    double c_dot = 0.0;
    double r_dot = 0.0;
    double q_l1  = 0.0;
    double qn2   = 0.0;
    for (uint32_t d = 0u; d < Q4_HKV_SBOX_IDX_DIM; ++d) {
        double lo = min_v + sc * (double)box->lo_q[d];
        double hi = min_v + sc * (double)box->hi_q[d];
        double c  = 0.5 * (lo + hi);
        double r  = 0.5 * (hi - lo);
        double qv = (double)q_128[d];
        c_dot += qv * c;
        r_dot += fabs(qv) * r;
        q_l1  += fabs(qv);
        qn2   += qv * qv;
    }
    const double q_norm = sqrt(qn2);
    double u = c_dot + r_dot;
    double u_ball = c_dot + q_norm * (double)box->max_dev_l2;
    double u_norm = q_norm * (double)box->max_key_l2;
    if (u_ball < u) u = u_ball;
    if (u_norm < u) u = u_norm;
    u += 1e-5 * (fabs(u) + q_norm + 1e-6);

    /* Linear GQA/MLA width-debiased score: WDB = UB_aabb - alpha * ||q||_1 * mean_half_w */
    double wdb = (c_dot + r_dot) - (double)debias_alpha * q_l1 * mean_half_w;
    if (wdb > u) wdb = u;

    *out_upper_bound    = (float)u;
    *out_debiased_score = (float)wdb;
    return Q4_HKV_OK;
}

static int sbox_index_build_common(q4_hkv_sbox_index_t *idx,
                                   const float *bk_f32_opt,
                                   const uint16_t *bk_f16_opt,
                                   uint32_t n_r4_blocks,
                                   uint32_t sbox_width_blks) {
    if (!idx || (n_r4_blocks > 0u && !bk_f32_opt && !bk_f16_opt)) {
        return Q4_HKV_ERR_INVALID_ARG;
    }
    if (sbox_width_blks == 0u) sbox_width_blks = Q4_HKV_SBOX_DEFAULT_WIDTH;
    memset(idx, 0, sizeof(*idx));
    idx->sbox_width_blks  = sbox_width_blks;
    idx->total_r4_blocks  = n_r4_blocks;
    idx->extra_disk_bytes = 0ULL;
    if (n_r4_blocks == 0u) return Q4_HKV_OK;

    /* Cap n_r4_blocks to 16M tokens (4M R=4 blocks) & 256 MiB index cap so crafted
     * near-UINT32_MAX counts fail closed with Q4_HKV_ERR_OVERFLOW instead of wrapping
     * or requesting multi-GiB calloc() (#373 #9). */
    const uint32_t max_sbox_r4_blocks = (16u * 1024u * 1024u) / Q4_FA_IDX_R_BLOCK;
    if (n_r4_blocks > max_sbox_r4_blocks) {
        return Q4_HKV_ERR_OVERFLOW;
    }
    if (sbox_width_blks > n_r4_blocks) {
        sbox_width_blks = n_r4_blocks;
        idx->sbox_width_blks = sbox_width_blks;
    }
    const uint32_t n_boxes = ((n_r4_blocks - 1u) / sbox_width_blks) + 1u;
    uint64_t alloc_b = 0ULL;
    if (!hkv_mul_u64((uint64_t)n_boxes, (uint64_t)sizeof(q4_hkv_sbox_t), &alloc_b) ||
        !hkv_u64_fits_size(alloc_b) ||
        alloc_b > (256ULL * 1024ULL * 1024ULL)) {
        return Q4_HKV_ERR_OVERFLOW;
    }
    q4_hkv_sbox_t *boxes = (q4_hkv_sbox_t *)calloc(n_boxes, sizeof(q4_hkv_sbox_t));
    if (!boxes) return Q4_HKV_ERR_OOM;

    for (uint32_t bi = 0u; bi < n_boxes; ++bi) {
        const uint32_t base = bi * sbox_width_blks;
        const uint32_t rem  = n_r4_blocks - base;
        const uint32_t cnt  = (rem >= sbox_width_blks) ? sbox_width_blks : rem;
        const float *f32_ptr = bk_f32_opt
                             ? (bk_f32_opt + (size_t)base * (size_t)Q4_HKV_SBOX_IDX_DIM) : NULL;
        const uint16_t *f16_ptr = bk_f16_opt
                                ? (bk_f16_opt + (size_t)base * (size_t)Q4_HKV_SBOX_IDX_DIM) : NULL;
        int rc = sbox_build_common(base, f32_ptr, f16_ptr, cnt, &boxes[bi]);
        if (rc != Q4_HKV_OK) {
            free(boxes);
            return rc;
        }
    }

    idx->boxes            = boxes;
    idx->n_sboxes         = n_boxes;
    idx->cap_sboxes       = n_boxes;
    idx->ram_bytes        = alloc_b;
    idx->extra_disk_bytes = 0ULL;
    return Q4_HKV_OK;
}

int q4_hkv_sbox_index_build_f32(q4_hkv_sbox_index_t *idx,
                                const float *bk_f32_nx128,
                                uint32_t n_r4_blocks,
                                uint32_t sbox_width_blks) {
    return sbox_index_build_common(idx, bk_f32_nx128, NULL, n_r4_blocks, sbox_width_blks);
}

int q4_hkv_sbox_index_build_f16(q4_hkv_sbox_index_t *idx,
                                const uint16_t *bk_f16_nx128,
                                uint32_t n_r4_blocks,
                                uint32_t sbox_width_blks) {
    return sbox_index_build_common(idx, NULL, bk_f16_nx128, n_r4_blocks, sbox_width_blks);
}

void q4_hkv_sbox_index_destroy(q4_hkv_sbox_index_t *idx) {
    if (!idx) return;
    free(idx->boxes);
    memset(idx, 0, sizeof(*idx));
}

typedef struct sbox_cand_s {
    uint32_t sbox_id;
    float    upper_bound;
    float    priority;
} sbox_cand_t;

typedef struct blk_score_s {
    uint32_t blk_id;
    float    score;
} blk_score_t;

static int cmp_sbox_cand_desc(const void *a, const void *b) {
    const sbox_cand_t *ca = (const sbox_cand_t *)a;
    const sbox_cand_t *cb = (const sbox_cand_t *)b;
    if (ca->priority > cb->priority) return -1;
    if (ca->priority < cb->priority) return 1;
    if (ca->upper_bound > cb->upper_bound) return -1;
    if (ca->upper_bound < cb->upper_bound) return 1;
    return (ca->sbox_id < cb->sbox_id) ? -1 : ((ca->sbox_id > cb->sbox_id) ? 1 : 0);
}

static inline bool blk_worse(blk_score_t a, blk_score_t b) {
    /* Min-heap puts the WORST item at root (lowest score, or highest blk_id on tie). */
    if (a.score != b.score) return a.score < b.score;
    return a.blk_id > b.blk_id;
}

static void blk_heap_sift_up(blk_score_t *h, uint32_t idx) {
    while (idx > 0u) {
        uint32_t p = (idx - 1u) >> 1u;
        if (!blk_worse(h[idx], h[p])) break;
        blk_score_t tmp = h[p];
        h[p]   = h[idx];
        h[idx] = tmp;
        idx    = p;
    }
}

static void blk_heap_sift_down(blk_score_t *h, uint32_t sz, uint32_t idx) {
    for (;;) {
        uint32_t l = idx * 2u + 1u;
        uint32_t r = l + 1u;
        uint32_t w = idx;
        if (l < sz && blk_worse(h[l], h[w])) w = l;
        if (r < sz && blk_worse(h[r], h[w])) w = r;
        if (w == idx) break;
        blk_score_t tmp = h[idx];
        h[idx] = h[w];
        h[w]   = tmp;
        idx    = w;
    }
}

static int cmp_blk_desc(const void *a, const void *b) {
    const blk_score_t *ba = (const blk_score_t *)a;
    const blk_score_t *bb = (const blk_score_t *)b;
    if (ba->score > bb->score) return -1;
    if (ba->score < bb->score) return 1;
    return (ba->blk_id < bb->blk_id) ? -1 : ((ba->blk_id > bb->blk_id) ? 1 : 0);
}

int q4_hkv_sbox_stage1a_topk(const q4_hkv_sbox_index_t *idx,
                             const float q_ix_512[Q4_FA_IDX_Q_FLOATS],
                             uint32_t topk_blocks,
                             float debias_alpha,
                             q4_hkv_sbox_rank_mode_t rank_mode,
                             uint32_t max_sboxes_to_open,
                             q4_hkv_sbox_score_blocks_fn score_cb,
                             void *score_user,
                             uint32_t *out_blk_ids,
                             float *out_blk_scores_opt,
                             uint32_t *out_n_blocks,
                             q4_hkv_sbox_prune_stats_t *out_stats_opt) {
    if (out_n_blocks) *out_n_blocks = 0u;
    if (out_stats_opt) memset(out_stats_opt, 0, sizeof(*out_stats_opt));
    if (!idx || !q_ix_512 || !score_cb || !out_blk_ids || !out_n_blocks || topk_blocks == 0u) {
        return Q4_HKV_ERR_INVALID_ARG;
    }
    if (idx->n_sboxes == 0u || idx->total_r4_blocks == 0u) {
        return Q4_HKV_OK;
    }
    if (!idx->boxes) {
        return Q4_HKV_ERR_INVALID_ARG;
    }

    uint32_t max_box_blks = 0u;
    for (uint32_t bi = 0u; bi < idx->n_sboxes; ++bi) {
        if (idx->boxes[bi].n_blocks > max_box_blks) {
            max_box_blks = idx->boxes[bi].n_blocks;
        }
    }
    if (max_box_blks == 0u) {
        return Q4_HKV_OK;
    }

    const uint32_t k = (topk_blocks < idx->total_r4_blocks) ? topk_blocks : idx->total_r4_blocks;
    uint64_t cands_b = 0ULL, heap_b = 0ULL, bsc_b = 0ULL;
    if (!hkv_mul_u64((uint64_t)idx->n_sboxes, (uint64_t)sizeof(sbox_cand_t), &cands_b) ||
        !hkv_u64_fits_size(cands_b) ||
        !hkv_mul_u64((uint64_t)k, (uint64_t)sizeof(blk_score_t), &heap_b) ||
        !hkv_u64_fits_size(heap_b) ||
        !hkv_mul_u64((uint64_t)max_box_blks, (uint64_t)sizeof(float), &bsc_b) ||
        !hkv_u64_fits_size(bsc_b)) {
        return Q4_HKV_ERR_OVERFLOW;
    }
    sbox_cand_t *cands = (sbox_cand_t *)malloc((size_t)cands_b);
    blk_score_t *heap  = (blk_score_t *)malloc((size_t)heap_b);
    float       *b_sc  = (float *)malloc((size_t)bsc_b);
    if (!cands || !heap || !b_sc) {
        free(cands);
        free(heap);
        free(b_sc);
        return Q4_HKV_ERR_OOM;
    }

    for (uint32_t bi = 0u; bi < idx->n_sboxes; ++bi) {
        float ub = 0.0f, mid = 0.0f, deb = 0.0f;
        int erc = q4_hkv_sbox_eval_4h(&idx->boxes[bi], q_ix_512, debias_alpha, &ub, &mid, &deb);
        if (erc != Q4_HKV_OK) {
            free(cands);
            free(heap);
            free(b_sc);
            return erc;
        }
        cands[bi].sbox_id     = bi;
        cands[bi].upper_bound = ub;
        if (rank_mode == Q4_HKV_SBOX_RANK_DUAL_UB_MID) {
            /* Dual(UB+Mid): avoids pre-ReLU width clipping on Qwen4 QSA indexer */
            cands[bi].priority = 0.5f * (ub + mid);
        } else if (rank_mode == Q4_HKV_SBOX_RANK_DUAL_UB_WDB) {
            cands[bi].priority = deb;
        } else {
            cands[bi].priority = ub;
        }
    }

    qsort(cands, idx->n_sboxes, sizeof(sbox_cand_t), cmp_sbox_cand_desc);

    uint32_t heap_sz       = 0u;
    uint32_t sboxes_opened = 0u;
    uint32_t sboxes_pruned = 0u;
    uint32_t blocks_scored = 0u;
    uint32_t blocks_pruned = 0u;

    for (uint32_t ci = 0u; ci < idx->n_sboxes; ++ci) {
        const uint32_t bi = cands[ci].sbox_id;
        const q4_hkv_sbox_t *box = &idx->boxes[bi];

        /* Admissible exact pruning: if heap is full and upper_bound < current k-th score,
         * NO block in this SBOX can enter top-k! */
        if (heap_sz == k && cands[ci].upper_bound < heap[0].score) {
            sboxes_pruned++;
            blocks_pruned += box->n_blocks;
            continue;
        }
        if (max_sboxes_to_open > 0u && sboxes_opened >= max_sboxes_to_open) {
            sboxes_pruned++;
            blocks_pruned += box->n_blocks;
            continue;
        }

        int src = score_cb(score_user, bi, box->base_r4_blk, box->n_blocks, q_ix_512, b_sc);
        if (src != 0) {
            free(cands);
            free(heap);
            free(b_sc);
            return Q4_HKV_ERR_IO;
        }
        sboxes_opened++;
        blocks_scored += box->n_blocks;

        for (uint32_t j = 0u; j < box->n_blocks; ++j) {
            float sc = b_sc[j];
            if (hkv_f32_nonfinite(sc)) sc = 0.0f;
            blk_score_t item = { box->base_r4_blk + j, sc };
            if (heap_sz < k) {
                heap[heap_sz] = item;
                blk_heap_sift_up(heap, heap_sz);
                heap_sz++;
            } else if (blk_worse(heap[0], item)) {
                heap[0] = item;
                blk_heap_sift_down(heap, heap_sz, 0u);
            }
        }
    }

    if (heap_sz > 1u) {
        qsort(heap, heap_sz, sizeof(blk_score_t), cmp_blk_desc);
    }
    for (uint32_t i = 0u; i < heap_sz; ++i) {
        out_blk_ids[i] = heap[i].blk_id;
        if (out_blk_scores_opt) out_blk_scores_opt[i] = heap[i].score;
    }
    *out_n_blocks = heap_sz;

    if (out_stats_opt) {
        out_stats_opt->total_sboxes      = idx->n_sboxes;
        out_stats_opt->sboxes_opened     = sboxes_opened;
        out_stats_opt->sboxes_pruned     = sboxes_pruned;
        out_stats_opt->total_blocks      = idx->total_r4_blocks;
        out_stats_opt->blocks_scored     = blocks_scored;
        out_stats_opt->blocks_pruned     = blocks_pruned;
        out_stats_opt->sbox_prune_ratio  = (idx->n_sboxes > 0u)
                                         ? ((double)sboxes_pruned / (double)idx->n_sboxes) : 0.0;
        out_stats_opt->block_prune_ratio = (idx->total_r4_blocks > 0u)
                                         ? ((double)blocks_pruned / (double)idx->total_r4_blocks) : 0.0;
        out_stats_opt->extra_disk_bytes  = 0ULL;
    }

    free(cands);
    free(heap);
    free(b_sc);
    return Q4_HKV_OK;
}

/* =========================================================================
 * 4. Enhancement 4: Active <think> Draft-Page GC (Delta-Softmax +
 *                   Hole-Free Survival-Time RoPE Phase-Shift Compaction)
 * ========================================================================= */

int q4_hkv_rope_phase_shift_k(float k_post_rope_512[Q4_HKV_THINK_KV_FLOATS],
                              int32_t delta_pos,
                              uint32_t rotary_dim,
                              double rope_theta,
                              bool half_split_layout) {
    if (!k_post_rope_512) return Q4_HKV_ERR_INVALID_ARG;
    if (rotary_dim == 0u || (rotary_dim & 1u) != 0u || rotary_dim > Q4_FA_HEAD_DIM) {
        return Q4_HKV_ERR_INVALID_ARG;
    }
    if (hkv_f64_nonfinite(rope_theta) || !(rope_theta > 1.0)) {
        return Q4_HKV_ERR_INVALID_ARG;
    }
    if (hkv_buf_nonfinite(k_post_rope_512, Q4_HKV_THINK_KV_FLOATS)) {
        return Q4_HKV_ERR_NONFINITE;
    }
    if (delta_pos == 0) return Q4_HKV_OK;

    const uint32_t half = rotary_dim >> 1u;
    const double dp = (double)delta_pos;

    for (uint32_t m = 0u; m < half; ++m) {
        const double inv_freq = pow(rope_theta, -2.0 * (double)m / (double)rotary_dim);
        const double angle    = dp * inv_freq;
        const double cs       = cos(angle);
        const double sn       = sin(angle);
        const uint32_t i0     = half_split_layout ? m : (m * 2u);
        const uint32_t i1     = half_split_layout ? (m + half) : (m * 2u + 1u);

        for (uint32_t kh = 0u; kh < Q4_FA_KV_HEADS; ++kh) {
            float *head = k_post_rope_512 + (size_t)kh * (size_t)Q4_FA_HEAD_DIM;
            const double x0 = (double)head[i0];
            const double x1 = (double)head[i1];
            head[i0] = (float)(x0 * cs - x1 * sn);
            head[i1] = (float)(x0 * sn + x1 * cs);
        }
    }
    return Q4_HKV_OK;
}

typedef struct think_draft_page_s {
    uint32_t n_valid;
    uint32_t orig_pos[Q4_HKV_THINK_PAGE_TOKS];
    float    k[Q4_HKV_THINK_PAGE_TOKS][Q4_HKV_THINK_KV_FLOATS];
    float    v[Q4_HKV_THINK_PAGE_TOKS][Q4_HKV_THINK_KV_FLOATS];
    float    max_delta_softmax;
    uint32_t eval_count;
} think_draft_page_t;

typedef struct think_promoted_tok_s {
    uint32_t survival_pos;
    float    k[Q4_HKV_THINK_KV_FLOATS];
    float    v[Q4_HKV_THINK_KV_FLOATS];
} think_promoted_tok_t;

struct q4_hkv_think_gc {
    uint32_t              max_draft_pages;
    uint32_t              rotary_dim;
    double                rope_theta;
    bool                  half_split_layout;
    bool                  draft_active;
    uint32_t              committed_len;
    uint32_t              n_draft_pages;
    uint32_t              n_draft_tokens;
    think_draft_page_t   *draft_pages;
    think_promoted_tok_t *promoted;
    uint32_t              n_promoted;
    uint32_t              cap_promoted;
};

q4_hkv_think_gc_t *q4_hkv_think_gc_create(uint32_t max_draft_pages,
                                          uint32_t rotary_dim,
                                          double rope_theta,
                                          bool half_split_layout) {
    if (max_draft_pages == 0u || max_draft_pages > 16384u) return NULL;
    if (rotary_dim == 0u || (rotary_dim & 1u) != 0u || rotary_dim > Q4_FA_HEAD_DIM) return NULL;
    if (hkv_f64_nonfinite(rope_theta) || !(rope_theta > 1.0)) return NULL;

    q4_hkv_think_gc_t *gc = (q4_hkv_think_gc_t *)calloc(1u, sizeof(*gc));
    if (!gc) return NULL;
    gc->max_draft_pages   = max_draft_pages;
    gc->rotary_dim        = rotary_dim;
    gc->rope_theta        = rope_theta;
    gc->half_split_layout = half_split_layout;
    return gc;
}

void q4_hkv_think_gc_destroy(q4_hkv_think_gc_t *gc) {
    if (!gc) return;
    free(gc->draft_pages);
    free(gc->promoted);
    free(gc);
}

int q4_hkv_think_gc_begin_draft(q4_hkv_think_gc_t *gc, uint32_t committed_len) {
    if (!gc) return Q4_HKV_ERR_INVALID_ARG;
    if (gc->draft_active) return Q4_HKV_ERR_STATE;

    free(gc->draft_pages);
    gc->draft_pages = (think_draft_page_t *)calloc(gc->max_draft_pages, sizeof(think_draft_page_t));
    if (!gc->draft_pages) return Q4_HKV_ERR_OOM;

    free(gc->promoted);
    gc->promoted     = NULL;
    gc->n_promoted   = 0u;
    gc->cap_promoted = 0u;

    gc->committed_len  = committed_len;
    gc->n_draft_pages  = 0u;
    gc->n_draft_tokens = 0u;
    gc->draft_active   = true;
    return Q4_HKV_OK;
}

int q4_hkv_think_gc_append_token(q4_hkv_think_gc_t *gc,
                                 uint32_t orig_pos,
                                 const float k_post_rope_512[Q4_HKV_THINK_KV_FLOATS],
                                 const float v_512[Q4_HKV_THINK_KV_FLOATS]) {
    if (!gc || !k_post_rope_512 || !v_512) return Q4_HKV_ERR_INVALID_ARG;
    if (!gc->draft_active || !gc->draft_pages) return Q4_HKV_ERR_STATE;
    if (hkv_buf_nonfinite(k_post_rope_512, Q4_HKV_THINK_KV_FLOATS) ||
        hkv_buf_nonfinite(v_512, Q4_HKV_THINK_KV_FLOATS)) {
        return Q4_HKV_ERR_NONFINITE;
    }
    const uint32_t page_idx = gc->n_draft_tokens / Q4_HKV_THINK_PAGE_TOKS;
    const uint32_t tok_off  = gc->n_draft_tokens % Q4_HKV_THINK_PAGE_TOKS;
    if (page_idx >= gc->max_draft_pages) return Q4_HKV_ERR_BUDGET;

    think_draft_page_t *pg = &gc->draft_pages[page_idx];
    pg->orig_pos[tok_off] = orig_pos;
    memcpy(pg->k[tok_off], k_post_rope_512, sizeof(pg->k[tok_off]));
    memcpy(pg->v[tok_off], v_512, sizeof(pg->v[tok_off]));
    pg->n_valid = tok_off + 1u;

    gc->n_draft_tokens++;
    if (page_idx + 1u > gc->n_draft_pages) gc->n_draft_pages = page_idx + 1u;
    return Q4_HKV_OK;
}

int q4_hkv_think_gc_eval_delta_softmax(q4_hkv_think_gc_t *gc,
                                       const float *q_post_rope_16x256,
                                       float attn_scale,
                                       const float *ctx_lse_m_16_opt,
                                       const float *ctx_lse_l_16_opt,
                                       float *out_page_delta_opt,
                                       uint32_t out_page_cap,
                                       uint32_t *out_n_pages_opt) {
    if (out_n_pages_opt) *out_n_pages_opt = 0u;
    if (!gc || !q_post_rope_16x256) return Q4_HKV_ERR_INVALID_ARG;
    if (!gc->draft_active || !gc->draft_pages) return Q4_HKV_ERR_STATE;
    if (hkv_f32_nonfinite(attn_scale) || !(attn_scale > 0.0f)) return Q4_HKV_ERR_INVALID_ARG;
    if (hkv_buf_nonfinite(q_post_rope_16x256, Q4_FA_Q_HEADS * Q4_FA_HEAD_DIM)) {
        return Q4_HKV_ERR_NONFINITE;
    }

    const uint32_t np = gc->n_draft_pages;
    if (out_n_pages_opt) *out_n_pages_opt = np;
    if (np == 0u) return Q4_HKV_OK;
    if (out_page_delta_opt && out_page_cap < np) return Q4_HKV_ERR_INVALID_ARG;

    double *page_m = (double *)malloc((size_t)Q4_FA_Q_HEADS * (size_t)np * sizeof(double));
    double *page_l = (double *)malloc((size_t)Q4_FA_Q_HEADS * (size_t)np * sizeof(double));
    if (!page_m || !page_l) {
        free(page_m);
        free(page_l);
        return Q4_HKV_ERR_OOM;
    }

    double tot_m[Q4_FA_Q_HEADS];
    double tot_l[Q4_FA_Q_HEADS];
    for (uint32_t g = 0u; g < Q4_FA_Q_HEADS; ++g) {
        if (ctx_lse_m_16_opt && ctx_lse_l_16_opt &&
            !hkv_f32_nonfinite(ctx_lse_m_16_opt[g]) &&
            !hkv_f32_nonfinite(ctx_lse_l_16_opt[g]) &&
            ctx_lse_l_16_opt[g] > 0.0f) {
            tot_m[g] = (double)ctx_lse_m_16_opt[g];
            tot_l[g] = (double)ctx_lse_l_16_opt[g];
        } else {
            tot_m[g] = -DBL_MAX;
            tot_l[g] = 0.0;
        }
    }

    for (uint32_t p = 0u; p < np; ++p) {
        const think_draft_page_t *pg = &gc->draft_pages[p];
        for (uint32_t g = 0u; g < Q4_FA_Q_HEADS; ++g) {
            const uint32_t kh = g / 8u; /* GQA 8:1 */
            const float *qg = q_post_rope_16x256 + (size_t)g * (size_t)Q4_FA_HEAD_DIM;
            double pm = -DBL_MAX;
            double scores[Q4_HKV_THINK_PAGE_TOKS];
            for (uint32_t t = 0u; t < pg->n_valid; ++t) {
                const float *kt = pg->k[t] + (size_t)kh * (size_t)Q4_FA_HEAD_DIM;
                double dot = 0.0;
                for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) {
                    dot += (double)qg[d] * (double)kt[d];
                }
                double s = dot * (double)attn_scale;
                scores[t] = s;
                if (s > pm) pm = s;
            }
            double pl = 0.0;
            for (uint32_t t = 0u; t < pg->n_valid; ++t) {
                pl += exp(scores[t] - pm);
            }
            page_m[(size_t)g * np + p] = pm;
            page_l[(size_t)g * np + p] = pl;

            /* Merge page LSE into running total LSE for head g */
            if (tot_l[g] == 0.0) {
                tot_m[g] = pm;
                tot_l[g] = pl;
            } else if (pm > tot_m[g]) {
                tot_l[g] = tot_l[g] * exp(tot_m[g] - pm) + pl;
                tot_m[g] = pm;
            } else {
                tot_l[g] += pl * exp(pm - tot_m[g]);
            }
        }
    }

    for (uint32_t p = 0u; p < np; ++p) {
        double max_share = 0.0;
        for (uint32_t g = 0u; g < Q4_FA_Q_HEADS; ++g) {
            if (tot_l[g] <= 0.0) continue;
            double pm = page_m[(size_t)g * np + p];
            double pl = page_l[(size_t)g * np + p];
            double share = (pl * exp(pm - tot_m[g])) / tot_l[g];
            if (share > max_share) max_share = share;
        }
        float sh_f = (float)max_share;
        if (sh_f > gc->draft_pages[p].max_delta_softmax) {
            gc->draft_pages[p].max_delta_softmax = sh_f;
        }
        gc->draft_pages[p].eval_count++;
        if (out_page_delta_opt) out_page_delta_opt[p] = sh_f;
    }

    free(page_m);
    free(page_l);
    return Q4_HKV_OK;
}

int q4_hkv_think_gc_close_draft(q4_hkv_think_gc_t *gc,
                                q4_hkv_think_gc_mode_t mode,
                                float prune_tau,
                                q4_hkv_think_gc_result_t *out_res) {
    if (!gc || !out_res) return Q4_HKV_ERR_INVALID_ARG;
    if (!gc->draft_active || !gc->draft_pages) return Q4_HKV_ERR_STATE;
    if (mode == Q4_HKV_THINK_GC_DELTA_SOFTMAX &&
        (hkv_f32_nonfinite(prune_tau) || prune_tau < 0.0f || prune_tau > 1.0f)) {
        return Q4_HKV_ERR_INVALID_ARG;
    }

    memset(out_res, 0, sizeof(*out_res));
    out_res->draft_pages_total       = gc->n_draft_pages;
    out_res->ufs_bytes_written_draft = 0ULL;

    uint32_t kept_toks  = 0u;
    uint32_t kept_pages = 0u;
    if (mode == Q4_HKV_THINK_GC_DELTA_SOFTMAX) {
        for (uint32_t p = 0u; p < gc->n_draft_pages; ++p) {
            if (gc->draft_pages[p].max_delta_softmax >= prune_tau) {
                kept_pages++;
                kept_toks += gc->draft_pages[p].n_valid;
            }
        }
    }

    think_promoted_tok_t *prom = NULL;
    if (kept_toks > 0u) {
        prom = (think_promoted_tok_t *)calloc(kept_toks, sizeof(think_promoted_tok_t));
        if (!prom) return Q4_HKV_ERR_OOM;

        uint32_t out_idx = 0u;
        uint32_t surv_pos = gc->committed_len;
        for (uint32_t p = 0u; p < gc->n_draft_pages; ++p) {
            const think_draft_page_t *pg = &gc->draft_pages[p];
            if (pg->max_delta_softmax < prune_tau) continue;
            for (uint32_t t = 0u; t < pg->n_valid; ++t) {
                prom[out_idx].survival_pos = surv_pos;
                memcpy(prom[out_idx].k, pg->k[t], sizeof(prom[out_idx].k));
                memcpy(prom[out_idx].v, pg->v[t], sizeof(prom[out_idx].v));
                int64_t diff64 = (int64_t)surv_pos - (int64_t)pg->orig_pos[t];
                if (diff64 < (int64_t)INT32_MIN || diff64 > (int64_t)INT32_MAX) {
                    free(prom);
                    return Q4_HKV_ERR_OVERFLOW;
                }
                int rrc = q4_hkv_rope_phase_shift_k(prom[out_idx].k, (int32_t)diff64,
                                                    gc->rotary_dim, gc->rope_theta,
                                                    gc->half_split_layout);
                if (rrc != Q4_HKV_OK) {
                    free(prom);
                    return rrc;
                }
                out_idx++;
                surv_pos++;
            }
        }
    }

    const uint32_t reclaimed_pages = gc->n_draft_pages - kept_pages;
    const uint32_t reclaimed_toks  = gc->n_draft_tokens - kept_toks;
    const uint64_t slab_bytes      = (uint64_t)gc->max_draft_pages * (uint64_t)sizeof(think_draft_page_t);

    /* Free draft RAM staging slab immediately (0 B UFS write wear!) */
    q4_kv_aead_secure_zero(gc->draft_pages, (size_t)slab_bytes);
    free(gc->draft_pages);
    gc->draft_pages    = NULL;
    gc->draft_active   = false;
    gc->n_draft_pages  = 0u;
    gc->n_draft_tokens = 0u;

    free(gc->promoted);
    gc->promoted      = prom;
    gc->n_promoted    = kept_toks;
    gc->cap_promoted  = kept_toks;
    gc->committed_len += kept_toks;

    out_res->draft_pages_reclaimed   = reclaimed_pages;
    out_res->draft_pages_promoted    = kept_pages;
    out_res->draft_tokens_reclaimed  = reclaimed_toks;
    out_res->draft_tokens_promoted   = kept_toks;
    out_res->new_committed_len       = gc->committed_len;
    out_res->ram_bytes_reclaimed     = slab_bytes;
    out_res->ufs_bytes_avoided       = (uint64_t)reclaimed_pages * (uint64_t)Q4_FA_PAGE_BYTES;
    out_res->ufs_bytes_written_draft = 0ULL;
    return Q4_HKV_OK;
}

int q4_hkv_think_gc_abort_draft(q4_hkv_think_gc_t *gc,
                                q4_hkv_think_gc_result_t *out_res_opt) {
    if (!gc) return Q4_HKV_ERR_INVALID_ARG;
    q4_hkv_think_gc_result_t tmp;
    int rc = q4_hkv_think_gc_close_draft(gc, Q4_HKV_THINK_GC_DISCARD_ALL, 1.0f, &tmp);
    if (rc == Q4_HKV_OK && out_res_opt) *out_res_opt = tmp;
    return rc;
}

int q4_hkv_think_gc_get_promoted_token(const q4_hkv_think_gc_t *gc,
                                       uint32_t idx,
                                       uint32_t *out_survival_pos,
                                       float out_k_512[Q4_HKV_THINK_KV_FLOATS],
                                       float out_v_512[Q4_HKV_THINK_KV_FLOATS]) {
    if (!gc || idx >= gc->n_promoted || !gc->promoted) return Q4_HKV_ERR_NOT_FOUND;
    if (out_survival_pos) *out_survival_pos = gc->promoted[idx].survival_pos;
    if (out_k_512) memcpy(out_k_512, gc->promoted[idx].k, sizeof(gc->promoted[idx].k));
    if (out_v_512) memcpy(out_v_512, gc->promoted[idx].v, sizeof(gc->promoted[idx].v));
    return Q4_HKV_OK;
}

/* =========================================================================
 * 5. Enhancement 5: Adaptive 3-Tier Host-RAM / UFS Auto-Tiering Policy
 * ========================================================================= */

void q4_hkv_tier_controller_init(q4_hkv_tier_controller_t *ctrl) {
    if (!ctrl) return;
    memset(ctrl, 0, sizeof(*ctrl));
    ctrl->active_tier        = Q4_HKV_TIER_AUTO;
    ctrl->regrow_cooldown_ms = Q4_MEM_PRESSURE_COOLDOWN_MS;
    ctrl->rebound_avail_mb   = Q4_MEM_PRESSURE_REBOUND_AVAIL_MB;
}

static uint64_t tier_default_app_cap_bytes(double total_ram_mb) {
    /* Safe Android app RAM envelope leaving OS + foreground headroom */
    if (total_ram_mb >= 14500.0) return 10240ULL * 1024ULL * 1024ULL; /* 16 GB phone: 10 GiB cap */
    if (total_ram_mb >= 10500.0) return  6400ULL * 1024ULL * 1024ULL; /* 12 GB phone: 6.25 GiB cap */
    return 3200ULL * 1024ULL * 1024ULL;                               /*  8 GB phone: 3.125 GiB cap */
}

int q4_hkv_tier_evaluate(q4_hkv_tier_controller_t *ctrl,
                         const q4_hkv_tier_input_t *in,
                         uint64_t now_ns,
                         q4_hkv_tier_decision_t *out_dec) {
    if (!in || !out_dec) return Q4_HKV_ERR_INVALID_ARG;
    memset(out_dec, 0, sizeof(*out_dec));

    const uint32_t n_layers = (in->n_qsa_layers > 0u && in->n_qsa_layers <= Q4_FA_MAX_QSA_LAYERS)
                            ? in->n_qsa_layers : Q4_FA_QSA_LAYERS;
    const uint32_t ctx_toks = (in->context_len_toks > 0u && in->context_len_toks <= Q4_FA_MAX_CTX_TOKENS)
                            ? in->context_len_toks : Q4_FA_128K_CTX_TOKENS;
    const uint32_t sbox_w   = (in->sbox_width_blks > 0u) ? in->sbox_width_blks : Q4_HKV_SBOX_DEFAULT_WIDTH;

    const uint32_t total_r4_blks = (ctx_toks + Q4_FA_IDX_R_BLOCK - 1u) / Q4_FA_IDX_R_BLOCK;
    const uint32_t n_sboxes_per_l = ((total_r4_blks - 1u) / sbox_w) + 1u;
    const uint64_t full_sbox_bytes = (uint64_t)n_layers * (uint64_t)n_sboxes_per_l * (uint64_t)sizeof(q4_hkv_sbox_t);
    /* Exact FP16 cold index footprint in Host RAM vs 128K XNOR1B hot cap */
    const uint64_t full_fp16_idx_bytes = (uint64_t)n_layers * (uint64_t)total_r4_blks * (uint64_t)Q4_FA_IDX_SPILL_FP16_BYTES;
    const uint64_t hot_xnor_idx_bytes  = (uint64_t)n_layers
                                       * (uint64_t)((total_r4_blks < Q4_FA_IDX_SPILL_RAM_CAP_128K)
                                                    ? total_r4_blks : Q4_FA_IDX_SPILL_RAM_CAP_128K)
                                       * (uint64_t)Q4_FA_XNOR128_BLK_BYTES;
    const uint64_t app_cap = (in->total_app_cap_bytes > 0ULL)
                           ? in->total_app_cap_bytes
                           : tier_default_app_cap_bytes(in->total_device_ram_mb);

    /* Base target tier before pressure & unified budget checks */
    q4_hkv_tier_mode_t target = in->requested_mode;
    if (target == Q4_HKV_TIER_AUTO) {
        if (in->total_device_ram_mb >= 14500.0 && in->mem_avail_mb >= 3500.0) {
            target = Q4_HKV_TIER_HOST_RAM;
        } else if (in->total_device_ram_mb >= 10500.0 && in->mem_avail_mb >= 1800.0) {
            target = Q4_HKV_TIER_HYBRID;
        } else {
            target = Q4_HKV_TIER_UFS_DIRECT;
        }
    }

    /* Pressure override: immediately demote to O_DIRECT UFS on pressure >= LOW */
    if (in->pressure_level >= Q4_MEM_PRESSURE_LOW ||
        (in->mem_avail_mb > 0.0 && in->mem_avail_mb < Q4_MEM_PRESSURE_LOW_AVAIL_MB)) {
        target = Q4_HKV_TIER_UFS_DIRECT;
    }

    /* Unified MoE + Engram + KV memory cap check: step down tier if unified budget overflows */
    uint64_t base_other = in->moe_budget_bytes + in->engram_budget_bytes;
    if (base_other < in->moe_budget_bytes) return Q4_HKV_ERR_OVERFLOW;

    while (target < Q4_HKV_TIER_UFS_DIRECT) {
        uint64_t cand_kv = 0ULL;
        if (target == Q4_HKV_TIER_HOST_RAM) {
            uint64_t warm_kv = (uint64_t)n_layers * 512ULL * (uint64_t)Q4_FA_PAGE_BYTES; /* 20 MiB warm KV */
            cand_kv = full_sbox_bytes + full_fp16_idx_bytes + warm_kv;
        } else {
            uint64_t warm_kv = 2ULL * 384ULL * (uint64_t)Q4_FA_PAGE_BYTES; /* 3 MiB ring */
            cand_kv = full_sbox_bytes + hot_xnor_idx_bytes + warm_kv;
        }
        uint64_t total_cand = 0ULL;
        if (hkv_add_u64(base_other, cand_kv, &total_cand) && total_cand <= app_cap) break;
        target = (q4_hkv_tier_mode_t)((uint32_t)target + 1u);
    }

    /* Hysteresis & HyperOS no_regrow_churn sticky floor */
    if (ctrl) {
        if (ctrl->active_tier == Q4_HKV_TIER_AUTO) {
            ctrl->active_tier = target;
            if (target == Q4_HKV_TIER_UFS_DIRECT && in->pressure_level >= Q4_MEM_PRESSURE_LOW) {
                ctrl->last_demote_ns = now_ns;
                if (in->no_regrow_churn) ctrl->sticky_floor_latched = true;
            }
        } else if (target > ctrl->active_tier) {
            /* Demoting to lower-RAM tier: always immediate */
            ctrl->active_tier    = target;
            ctrl->last_demote_ns = now_ns;
            ctrl->demotions++;
            if (in->no_regrow_churn) ctrl->sticky_floor_latched = true;
        } else if (target < ctrl->active_tier) {
            /* Promoting to higher-RAM tier: guard against churn */
            uint64_t cool_ns = (uint64_t)ctrl->regrow_cooldown_ms * 1000000ULL;
            bool cool_ok = (now_ns >= ctrl->last_demote_ns) &&
                           ((now_ns - ctrl->last_demote_ns) >= cool_ns);
            bool avail_ok = (in->mem_avail_mb >= ctrl->rebound_avail_mb);
            bool swap_ok  = (in->swap_total_mb < Q4_MEM_PRESSURE_SWAP_MIN_TOTAL_MB) ||
                            (in->swap_free_mb >= Q4_MEM_PRESSURE_SWAP_REBOUND_MB);
            if (ctrl->sticky_floor_latched || !cool_ok || !avail_ok || !swap_ok) {
                ctrl->regrow_blocked++;
                target = ctrl->active_tier;
            } else {
                ctrl->active_tier = target;
                ctrl->promotions++;
            }
        }
        out_dec->sticky_demoted = ctrl->sticky_floor_latched;
    }

    out_dec->selected_tier           = target;
    out_dec->effective_app_cap_bytes = app_cap;

    if (target == Q4_HKV_TIER_HOST_RAM) {
        out_dec->sbox_in_host_ram           = true;
        out_dec->cold_idx_in_host_ram       = true;
        out_dec->kv_o_direct_spill          = (ctx_toks > 32768u);
        out_dec->idx_ram_cap_blks_per_layer = total_r4_blks;
        out_dec->warm_kv_cache_pages        = n_layers * 512u;
        out_dec->sbox_ram_bytes             = full_sbox_bytes;
        out_dec->cold_idx_ram_bytes         = full_fp16_idx_bytes;
        out_dec->kv_ring_ram_bytes          = (uint64_t)out_dec->warm_kv_cache_pages * (uint64_t)Q4_FA_PAGE_BYTES;
    } else if (target == Q4_HKV_TIER_HYBRID) {
        out_dec->sbox_in_host_ram           = true;
        out_dec->cold_idx_in_host_ram       = false;
        out_dec->kv_o_direct_spill          = true;
        out_dec->idx_ram_cap_blks_per_layer = Q4_FA_IDX_SPILL_RAM_CAP_128K;
        out_dec->warm_kv_cache_pages        = 2u * 384u;
        out_dec->sbox_ram_bytes             = full_sbox_bytes;
        out_dec->cold_idx_ram_bytes         = hot_xnor_idx_bytes;
        out_dec->kv_ring_ram_bytes          = (uint64_t)out_dec->warm_kv_cache_pages * (uint64_t)Q4_FA_PAGE_BYTES;
    } else {
        /* 8 GB / Pressure floor: 0 MiB extra cold index/SBOX in Host RAM, O_DIRECT UFS! */
        out_dec->sbox_in_host_ram           = false;
        out_dec->cold_idx_in_host_ram       = false;
        out_dec->kv_o_direct_spill          = true;
        out_dec->idx_ram_cap_blks_per_layer = (total_r4_blks < Q4_FA_IDX_SPILL_RAM_CAP_128K)
                                            ? total_r4_blks : Q4_FA_IDX_SPILL_RAM_CAP_128K;
        out_dec->warm_kv_cache_pages        = 2u * 320u;
        out_dec->sbox_ram_bytes             = 0ULL;
        out_dec->cold_idx_ram_bytes         = hot_xnor_idx_bytes;
        out_dec->kv_ring_ram_bytes          = (uint64_t)out_dec->warm_kv_cache_pages * (uint64_t)Q4_FA_PAGE_BYTES;
    }

    uint64_t kv_tot = 0ULL;
    uint64_t uni_tot = 0ULL;
    if (!hkv_add_u64(out_dec->sbox_ram_bytes, out_dec->cold_idx_ram_bytes, &kv_tot) ||
        !hkv_add_u64(kv_tot, out_dec->kv_ring_ram_bytes, &kv_tot) ||
        !hkv_add_u64(base_other, kv_tot, &uni_tot)) {
        return Q4_HKV_ERR_OVERFLOW;
    }
    out_dec->kv_total_ram_bytes      = kv_tot;
    out_dec->unified_total_ram_bytes = uni_tot;
    out_dec->within_unified_cap      = (out_dec->unified_total_ram_bytes <= app_cap);
    return Q4_HKV_OK;
}

int q4_hkv_tier_apply_to_fa_config(const q4_hkv_tier_decision_t *dec,
                                   q4_fa_config_t *fa_cfg) {
    if (!dec || !fa_cfg) return Q4_HKV_ERR_INVALID_ARG;
    fa_cfg->enable_spill               = true;
    fa_cfg->use_o_direct               = dec->kv_o_direct_spill;
    fa_cfg->enable_idx_spill           = !dec->cold_idx_in_host_ram;
    fa_cfg->idx_ram_cap_blks_per_layer = dec->idx_ram_cap_blks_per_layer;
    fa_cfg->cache_capacity_pages       = dec->warm_kv_cache_pages;
    if (dec->selected_tier == Q4_HKV_TIER_UFS_DIRECT) {
        fa_cfg->idx_mode = Q4_FA_IDX_MODE_XNOR1B; /* Minimal RAM footprint on 8 GB phones */
    }
    return Q4_HKV_OK;
}

/* =========================================================================
 * 6. Enhancement 7: Generation-Isolated Append-Only .q4state Delta Log
 * ========================================================================= */

typedef struct dlog_index_rec_s {
    uint64_t file_offset;
    uint64_t record_seq;
    uint64_t gen_id;
    uint64_t parent_gen_id;
    uint32_t branch_id;
    uint32_t base_token_pos;
    uint32_t n_delta_tokens;
    uint32_t n_kv_pages_delta;
    uint32_t gdn_patch_bytes;
    uint32_t aux_bytes;
    uint32_t stored_payload_bytes;
    uint16_t flags;
    uint32_t header_crc32;
    uint32_t payload_crc32;
    uint32_t chain_crc32;
} dlog_index_rec_t;

struct q4_hkv_dlog {
    char                  path[512];
    int                   fd;
    uint8_t               base_state_sha256[32];
    uint8_t               identity_fp[32];
    bool                  has_identity;
    uint64_t              base_state_bytes;
    q4_kv_aead_session_t *aead;
    uint64_t              committed_end_off;
    uint64_t              last_chain_crc32;
    uint64_t              next_record_seq;
    uint64_t              next_gen_id;
    uint32_t              next_branch_id;
    uint64_t              active_gen_id;
    uint64_t              recovered_torn_tail_bytes;
    dlog_index_rec_t     *recs;
    uint32_t              n_recs;
    uint32_t              cap_recs;
    uint32_t             *branch_ids;
    uint32_t              n_branches;
    uint32_t              cap_branches;
    pthread_mutex_t       mu;
};

static int dlog_pread_all(int fd, uint64_t off, uint8_t *buf, size_t len) {
    size_t done = 0u;
    while (done < len) {
        ssize_t r = pread(fd, buf + done, len - done, (off_t)(off + done));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return Q4_HKV_ERR_IO;
        }
        done += (size_t)r;
    }
    return Q4_HKV_OK;
}

static int dlog_pwrite_all(int fd, uint64_t off, const uint8_t *buf, size_t len) {
    size_t done = 0u;
    while (done < len) {
        ssize_t w = pwrite(fd, buf + done, len - done, (off_t)(off + done));
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return Q4_HKV_ERR_IO;
        }
        done += (size_t)w;
    }
    return Q4_HKV_OK;
}

static uint32_t dlog_chain_crc(uint32_t prev_chain, uint32_t hdr_crc, uint32_t pay_crc) {
    uint8_t buf[12];
    hkv_wr_le32(buf + 0, prev_chain);
    hkv_wr_le32(buf + 4, hdr_crc);
    hkv_wr_le32(buf + 8, pay_crc);
    return q4_fa_crc32(buf, sizeof(buf));
}

static void dlog_serialize_file_hdr(const q4_dlog_file_hdr_t *h, uint8_t raw[Q4_DLOG_HDR_BYTES]) {
    memset(raw, 0, Q4_DLOG_HDR_BYTES);
    hkv_wr_le32(raw + 0,  h->magic);
    hkv_wr_le16(raw + 4,  h->version);
    hkv_wr_le16(raw + 6,  h->flags);
    hkv_wr_le64(raw + 8,  h->created_ns);
    hkv_wr_le64(raw + 16, h->base_state_bytes);
    memcpy(raw + 24, h->base_state_sha256, 32u);
    memcpy(raw + 56, h->identity_fp, 32u);
    uint32_t crc = q4_fa_crc32(raw, 88u);
    hkv_wr_le32(raw + 88, crc);
}

static bool dlog_parse_verify_file_hdr(const uint8_t raw[Q4_DLOG_HDR_BYTES], q4_dlog_file_hdr_t *h) {
    h->magic            = hkv_rd_le32(raw + 0);
    h->version          = hkv_rd_le16(raw + 4);
    h->flags            = hkv_rd_le16(raw + 6);
    h->created_ns       = hkv_rd_le64(raw + 8);
    h->base_state_bytes = hkv_rd_le64(raw + 16);
    memcpy(h->base_state_sha256, raw + 24, 32u);
    memcpy(h->identity_fp, raw + 56, 32u);
    h->header_crc32     = hkv_rd_le32(raw + 88);
    if (h->magic != Q4_DLOG_HDR_MAGIC || h->version != Q4_DLOG_HDR_VERSION) return false;
    return q4_fa_crc32(raw, 88u) == h->header_crc32;
}

static void dlog_serialize_rec_hdr(const q4_dlog_rec_hdr_t *rh, uint8_t raw[Q4_DLOG_REC_HDR_BYTES]) {
    hkv_wr_le32(raw + 0,  rh->magic);
    hkv_wr_le16(raw + 4,  rh->version);
    hkv_wr_le16(raw + 6,  rh->flags);
    hkv_wr_le64(raw + 8,  rh->record_seq);
    hkv_wr_le64(raw + 16, rh->gen_id);
    hkv_wr_le64(raw + 24, rh->parent_gen_id);
    hkv_wr_le32(raw + 32, rh->branch_id);
    hkv_wr_le32(raw + 36, rh->base_token_pos);
    hkv_wr_le32(raw + 40, rh->n_delta_tokens);
    hkv_wr_le32(raw + 44, rh->n_kv_pages_delta);
    hkv_wr_le32(raw + 48, rh->gdn_patch_bytes);
    hkv_wr_le32(raw + 52, rh->aux_bytes);
    hkv_wr_le32(raw + 56, rh->stored_payload_bytes);
    uint32_t crc = q4_fa_crc32(raw, 60u);
    hkv_wr_le32(raw + 60, crc);
}

static bool dlog_parse_verify_rec_hdr(const uint8_t raw[Q4_DLOG_REC_HDR_BYTES], q4_dlog_rec_hdr_t *rh) {
    rh->magic                = hkv_rd_le32(raw + 0);
    rh->version              = hkv_rd_le16(raw + 4);
    rh->flags                = hkv_rd_le16(raw + 6);
    rh->record_seq           = hkv_rd_le64(raw + 8);
    rh->gen_id               = hkv_rd_le64(raw + 16);
    rh->parent_gen_id        = hkv_rd_le64(raw + 24);
    rh->branch_id            = hkv_rd_le32(raw + 32);
    rh->base_token_pos       = hkv_rd_le32(raw + 36);
    rh->n_delta_tokens       = hkv_rd_le32(raw + 40);
    rh->n_kv_pages_delta     = hkv_rd_le32(raw + 44);
    rh->gdn_patch_bytes      = hkv_rd_le32(raw + 48);
    rh->aux_bytes            = hkv_rd_le32(raw + 52);
    rh->stored_payload_bytes = hkv_rd_le32(raw + 56);
    rh->header_crc32         = hkv_rd_le32(raw + 60);
    if (rh->magic != Q4_DLOG_REC_MAGIC || rh->version != 1u) return false;
    if (rh->gen_id == 0ULL || rh->branch_id == 0u) return false;
    if ((uint64_t)rh->stored_payload_bytes > Q4_DLOG_MAX_REC_PAYLOAD_BYTES) return false;
    return q4_fa_crc32(raw, 60u) == rh->header_crc32;
}

static void dlog_serialize_trailer(const q4_dlog_rec_trailer_t *tr, uint8_t raw[Q4_DLOG_TRAILER_BYTES]) {
    hkv_wr_le32(raw + 0,  tr->magic);
    hkv_wr_le32(raw + 4,  tr->branch_id);
    hkv_wr_le64(raw + 8,  tr->gen_id);
    hkv_wr_le64(raw + 16, tr->record_total_bytes);
    hkv_wr_le32(raw + 24, tr->payload_crc32);
    hkv_wr_le32(raw + 28, tr->chain_crc32);
}

static void dlog_parse_trailer(const uint8_t raw[Q4_DLOG_TRAILER_BYTES], q4_dlog_rec_trailer_t *tr) {
    tr->magic              = hkv_rd_le32(raw + 0);
    tr->branch_id          = hkv_rd_le32(raw + 4);
    tr->gen_id             = hkv_rd_le64(raw + 8);
    tr->record_total_bytes = hkv_rd_le64(raw + 16);
    tr->payload_crc32      = hkv_rd_le32(raw + 24);
    tr->chain_crc32        = hkv_rd_le32(raw + 28);
}

static int dlog_track_branch_locked(q4_hkv_dlog_t *log, uint32_t branch_id) {
    for (uint32_t i = 0u; i < log->n_branches; ++i) {
        if (log->branch_ids[i] == branch_id) return Q4_HKV_OK;
    }
    if (log->n_branches >= log->cap_branches) {
        if (log->cap_branches > UINT32_MAX / 2u) return Q4_HKV_ERR_OVERFLOW;
        uint32_t nc = log->cap_branches ? (log->cap_branches * 2u) : 8u;
        const size_t nc_sz = (size_t)nc;
        if (nc < log->cap_branches || nc_sz > SIZE_MAX / sizeof(uint32_t)) {
            return Q4_HKV_ERR_OVERFLOW;
        }
        uint32_t *arr = (uint32_t *)realloc(log->branch_ids, nc_sz * sizeof(uint32_t));
        if (!arr) return Q4_HKV_ERR_OOM;
        log->branch_ids   = arr;
        log->cap_branches = nc;
    }
    log->branch_ids[log->n_branches++] = branch_id;
    if (log->next_branch_id != 0u && branch_id >= log->next_branch_id) {
        log->next_branch_id = (branch_id == UINT32_MAX) ? 0u : (branch_id + 1u);
    }
    return Q4_HKV_OK;
}

static int dlog_find_gen_locked(const q4_hkv_dlog_t *log, uint64_t gen_id) {
    for (uint32_t i = 0u; i < log->n_recs; ++i) {
        if (log->recs[i].gen_id == gen_id) return (int)i;
    }
    return -1;
}

static int dlog_push_index_locked(q4_hkv_dlog_t *log, const dlog_index_rec_t *ir) {
    if (log->n_recs >= log->cap_recs) {
        if (log->cap_recs > UINT32_MAX / 2u) return Q4_HKV_ERR_OVERFLOW;
        uint32_t nc = log->cap_recs ? (log->cap_recs * 2u) : 16u;
        const size_t nc_sz = (size_t)nc;
        if (nc < log->cap_recs || nc_sz > SIZE_MAX / sizeof(dlog_index_rec_t)) {
            return Q4_HKV_ERR_OVERFLOW;
        }
        dlog_index_rec_t *arr = (dlog_index_rec_t *)realloc(log->recs, nc_sz * sizeof(dlog_index_rec_t));
        if (!arr) return Q4_HKV_ERR_OOM;
        log->recs     = arr;
        log->cap_recs = nc;
    }
    /* Track branch BEFORE incrementing log->n_recs so branch OOM never leaves a phantom rec. */
    int brc = dlog_track_branch_locked(log, ir->branch_id);
    if (brc != Q4_HKV_OK) return brc;
    log->recs[log->n_recs++] = *ir;
    return Q4_HKV_OK;
}

static bool dlog_expected_plain_bytes(uint32_t n_tok,
                                      uint32_t n_kv,
                                      uint32_t gdn_b,
                                      uint32_t aux_b,
                                      uint64_t *out_plain) {
    uint64_t s = 0ULL;
    uint64_t t1 = (uint64_t)n_tok * (uint64_t)sizeof(int32_t);
    uint64_t t2 = (uint64_t)n_kv * (uint64_t)sizeof(uint32_t);
    if (!hkv_add_u64(t1, t2, &s) ||
        !hkv_add_u64(s, (uint64_t)gdn_b, &s) ||
        !hkv_add_u64(s, (uint64_t)aux_b, &s)) {
        return false;
    }
    if (s > Q4_DLOG_MAX_REC_PAYLOAD_BYTES) return false;
    *out_plain = s;
    return true;
}

int q4_hkv_dlog_open(const char *path,
                     const uint8_t base_state_sha256[32],
                     uint64_t base_state_bytes,
                     const q4_cache_identity_t *identity_or_null,
                     q4_kv_aead_session_t *aead_or_null,
                     bool create_if_missing,
                     q4_hkv_dlog_t **out_log) {
    if (out_log) *out_log = NULL;
    if (!path || !path[0] || !base_state_sha256 || !out_log) {
        return Q4_HKV_ERR_INVALID_ARG;
    }
    if (strlen(path) >= 512u) return Q4_HKV_ERR_INVALID_ARG;
    if (aead_or_null && q4_kv_aead_session_is_shredded(aead_or_null)) {
        return Q4_HKV_ERR_CRYPTO;
    }

    uint8_t id_fp[32];
    memset(id_fp, 0, sizeof(id_fp));
    if (identity_or_null) {
        if (q4_cache_identity_derive_fp(identity_or_null, id_fp) != 0) {
            return Q4_HKV_ERR_INVALID_ARG;
        }
    }

    int oflags = O_RDWR | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC;
    if (create_if_missing) oflags |= O_CREAT;
    int fd = open(path, oflags, 0600);
    if (fd < 0) return Q4_HKV_ERR_IO;

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd);
        return Q4_HKV_ERR_IO;
    }
    {
        int fl = fcntl(fd, F_GETFL);
        if (fl < 0 || fcntl(fd, F_SETFL, fl & ~O_NONBLOCK) != 0) {
            close(fd);
            return Q4_HKV_ERR_IO;
        }
    }

    q4_hkv_dlog_t *log = (q4_hkv_dlog_t *)calloc(1u, sizeof(*log));
    if (!log) {
        close(fd);
        return Q4_HKV_ERR_OOM;
    }
    if (pthread_mutex_init(&log->mu, NULL) != 0) {
        close(fd);
        free(log);
        return Q4_HKV_ERR_OOM;
    }
    snprintf(log->path, sizeof(log->path), "%s", path);
    log->fd               = fd;
    log->aead             = aead_or_null;
    log->has_identity     = (identity_or_null != NULL);
    log->base_state_bytes = (base_state_bytes > 0ULL) ? base_state_bytes : Q4_DLOG_BASE_GDN_STATE_BYTES;
    log->next_record_seq  = 1ULL;
    log->next_gen_id      = 1ULL;
    log->next_branch_id   = 1u;
    memcpy(log->base_state_sha256, base_state_sha256, 32u);
    memcpy(log->identity_fp, id_fp, 32u);

    uint64_t fsize = (uint64_t)st.st_size;
    if (fsize == 0ULL) {
        if (!create_if_missing) {
            q4_hkv_dlog_close(log);
            return Q4_HKV_ERR_CORRUPT;
        }
        q4_dlog_file_hdr_t fh;
        memset(&fh, 0, sizeof(fh));
        fh.magic            = Q4_DLOG_HDR_MAGIC;
        fh.version          = Q4_DLOG_HDR_VERSION;
        fh.flags            = (uint16_t)((aead_or_null ? Q4_DLOG_FLAG_AEAD : 0u) |
                                         (identity_or_null ? Q4_DLOG_FLAG_IDENTITY : 0u));
        fh.created_ns       = q4_now_ns();
        fh.base_state_bytes = log->base_state_bytes;
        memcpy(fh.base_state_sha256, base_state_sha256, 32u);
        memcpy(fh.identity_fp, id_fp, 32u);

        uint8_t raw_fh[Q4_DLOG_HDR_BYTES];
        dlog_serialize_file_hdr(&fh, raw_fh);
        if (dlog_pwrite_all(fd, 0ULL, raw_fh, sizeof(raw_fh)) != Q4_HKV_OK || fsync(fd) != 0) {
            q4_hkv_dlog_close(log);
            return Q4_HKV_ERR_IO;
        }
        log->committed_end_off = (uint64_t)Q4_DLOG_HDR_BYTES;
        log->last_chain_crc32  = hkv_rd_le32(raw_fh + 88);
        if (dlog_track_branch_locked(log, 1u) != Q4_HKV_OK) {
            q4_hkv_dlog_close(log);
            return Q4_HKV_ERR_OOM;
        }
        *out_log = log;
        return Q4_HKV_OK;
    }

    if (fsize < (uint64_t)Q4_DLOG_HDR_BYTES) {
        q4_hkv_dlog_close(log);
        return Q4_HKV_ERR_CORRUPT;
    }

    uint8_t raw_fh[Q4_DLOG_HDR_BYTES];
    if (dlog_pread_all(fd, 0ULL, raw_fh, sizeof(raw_fh)) != Q4_HKV_OK) {
        q4_hkv_dlog_close(log);
        return Q4_HKV_ERR_IO;
    }
    q4_dlog_file_hdr_t fh;
    if (!dlog_parse_verify_file_hdr(raw_fh, &fh)) {
        q4_hkv_dlog_close(log);
        return Q4_HKV_ERR_CORRUPT;
    }
    if (!q4_kv_aead_ct_memeq(fh.base_state_sha256, base_state_sha256, 32u)) {
        q4_hkv_dlog_close(log);
        return Q4_HKV_ERR_CORRUPT;
    }
    if ((fh.flags & ~(uint16_t)(Q4_DLOG_FLAG_AEAD | Q4_DLOG_FLAG_IDENTITY)) != 0u) {
        q4_hkv_dlog_close(log);
        return Q4_HKV_ERR_CORRUPT;
    }
    const bool file_has_id   = (fh.flags & Q4_DLOG_FLAG_IDENTITY) != 0u;
    const bool file_has_aead = (fh.flags & Q4_DLOG_FLAG_AEAD) != 0u;
    if (file_has_id != log->has_identity ||
        (file_has_id && !q4_kv_aead_ct_memeq(fh.identity_fp, id_fp, 32u))) {
        q4_hkv_dlog_close(log);
        return Q4_HKV_ERR_CORRUPT;
    }
    if (file_has_aead != (aead_or_null != NULL)) {
        q4_hkv_dlog_close(log);
        return Q4_HKV_ERR_CRYPTO;
    }

    log->base_state_bytes  = fh.base_state_bytes;
    log->committed_end_off = (uint64_t)Q4_DLOG_HDR_BYTES;
    log->last_chain_crc32  = fh.header_crc32;

    /* Sequential crash-safe scan with CRC32-chained trailer verification */
    uint64_t cur_off = (uint64_t)Q4_DLOG_HDR_BYTES;
    while (cur_off < fsize) {
        if (fsize - cur_off < (uint64_t)(Q4_DLOG_REC_HDR_BYTES + Q4_DLOG_TRAILER_BYTES)) {
            break; /* Torn tail */
        }
        uint8_t raw_rh[Q4_DLOG_REC_HDR_BYTES];
        if (dlog_pread_all(fd, cur_off, raw_rh, sizeof(raw_rh)) != Q4_HKV_OK) break;
        q4_dlog_rec_hdr_t rh;
        if (!dlog_parse_verify_rec_hdr(raw_rh, &rh)) break;
        if (log->next_record_seq == 0ULL || rh.record_seq != log->next_record_seq) break;
        if (rh.gen_id == 0ULL || rh.branch_id == 0u) break;
        if ((rh.flags & ~(uint16_t)Q4_DLOG_FLAG_AEAD) != 0u) break;

        uint64_t plain_b = 0ULL;
        if (!dlog_expected_plain_bytes(rh.n_delta_tokens, rh.n_kv_pages_delta,
                                       rh.gdn_patch_bytes, rh.aux_bytes, &plain_b)) {
            break;
        }
        const bool rec_aead = (rh.flags & Q4_DLOG_FLAG_AEAD) != 0u;
        if (rec_aead != file_has_aead) break; /* Reject AEAD downgrade / plaintext injection! */
        const uint64_t exp_stored = rec_aead
                                  ? (plain_b + (uint64_t)Q4_AEAD_NONCE_BYTES + (uint64_t)Q4_AEAD_TAG_BYTES)
                                  : plain_b;
        if ((uint64_t)rh.stored_payload_bytes != exp_stored) break;

        const uint64_t rec_total = (uint64_t)Q4_DLOG_REC_HDR_BYTES + exp_stored + (uint64_t)Q4_DLOG_TRAILER_BYTES;
        if (rec_total > fsize - cur_off) break; /* Torn payload/trailer */

        if (rh.parent_gen_id != 0ULL && dlog_find_gen_locked(log, rh.parent_gen_id) < 0) break;
        if (dlog_find_gen_locked(log, rh.gen_id) >= 0) break;

        uint8_t *pay = NULL;
        if (exp_stored > 0ULL) {
            if (!hkv_u64_fits_size(exp_stored)) break;
            pay = (uint8_t *)malloc((size_t)exp_stored);
            if (!pay) {
                q4_hkv_dlog_close(log);
                return Q4_HKV_ERR_OOM;
            }
            if (dlog_pread_all(fd, cur_off + Q4_DLOG_REC_HDR_BYTES, pay, (size_t)exp_stored) != Q4_HKV_OK) {
                free(pay);
                break;
            }
        }
        const uint32_t pay_crc = q4_fa_crc32(pay, (size_t)exp_stored);
        free(pay);

        uint8_t raw_tr[Q4_DLOG_TRAILER_BYTES];
        if (dlog_pread_all(fd, cur_off + Q4_DLOG_REC_HDR_BYTES + exp_stored,
                           raw_tr, sizeof(raw_tr)) != Q4_HKV_OK) {
            break;
        }
        q4_dlog_rec_trailer_t tr;
        dlog_parse_trailer(raw_tr, &tr);
        const uint32_t exp_chain = dlog_chain_crc((uint32_t)log->last_chain_crc32,
                                                  rh.header_crc32, pay_crc);
        if (tr.magic != Q4_DLOG_TRAILER_MAGIC ||
            tr.branch_id != rh.branch_id ||
            tr.gen_id != rh.gen_id ||
            tr.record_total_bytes != rec_total ||
            tr.payload_crc32 != pay_crc ||
            tr.chain_crc32 != exp_chain) {
            break; /* Torn/corrupt tail trailer */
        }

        dlog_index_rec_t ir;
        memset(&ir, 0, sizeof(ir));
        ir.file_offset          = cur_off;
        ir.record_seq           = rh.record_seq;
        ir.gen_id               = rh.gen_id;
        ir.parent_gen_id        = rh.parent_gen_id;
        ir.branch_id            = rh.branch_id;
        ir.base_token_pos       = rh.base_token_pos;
        ir.n_delta_tokens       = rh.n_delta_tokens;
        ir.n_kv_pages_delta     = rh.n_kv_pages_delta;
        ir.gdn_patch_bytes      = rh.gdn_patch_bytes;
        ir.aux_bytes            = rh.aux_bytes;
        ir.stored_payload_bytes = rh.stored_payload_bytes;
        ir.flags                = rh.flags;
        ir.header_crc32         = rh.header_crc32;
        ir.payload_crc32        = pay_crc;
        ir.chain_crc32          = tr.chain_crc32;

        if (dlog_push_index_locked(log, &ir) != Q4_HKV_OK) {
            q4_hkv_dlog_close(log);
            return Q4_HKV_ERR_OOM;
        }
        cur_off += rec_total;
        log->committed_end_off = cur_off;
        log->last_chain_crc32  = tr.chain_crc32;
        log->next_record_seq   = (rh.record_seq == UINT64_MAX) ? 0ULL : (rh.record_seq + 1ULL);
        if (log->next_gen_id != 0ULL && rh.gen_id >= log->next_gen_id) {
            log->next_gen_id = (rh.gen_id == UINT64_MAX) ? 0ULL : (rh.gen_id + 1ULL);
        }
        log->active_gen_id = rh.gen_id;
    }

    /* Crash-safe tail repair: truncate cleanly back to last committed trailer */
    if (log->committed_end_off < fsize) {
        log->recovered_torn_tail_bytes = fsize - log->committed_end_off;
        if (ftruncate(fd, (off_t)log->committed_end_off) != 0 || fsync(fd) != 0) {
            q4_hkv_dlog_close(log);
            return Q4_HKV_ERR_IO;
        }
    }
    if (log->n_branches == 0u) {
        if (dlog_track_branch_locked(log, 1u) != Q4_HKV_OK) {
            q4_hkv_dlog_close(log);
            return Q4_HKV_ERR_OOM;
        }
    }

    *out_log = log;
    return Q4_HKV_OK;
}

void q4_hkv_dlog_close(q4_hkv_dlog_t *log) {
    if (!log) return;
    if (log->fd >= 0) close(log->fd);
    pthread_mutex_destroy(&log->mu);
    free(log->recs);
    free(log->branch_ids);
    free(log);
}

int q4_hkv_dlog_fork_branch(q4_hkv_dlog_t *log,
                            uint64_t from_gen_id,
                            uint32_t *out_branch_id) {
    if (!log || !out_branch_id) return Q4_HKV_ERR_INVALID_ARG;
    pthread_mutex_lock(&log->mu);
    if (from_gen_id != 0ULL && dlog_find_gen_locked(log, from_gen_id) < 0) {
        pthread_mutex_unlock(&log->mu);
        return Q4_HKV_ERR_NOT_FOUND;
    }
    if (log->next_branch_id == 0u) {
        pthread_mutex_unlock(&log->mu);
        return Q4_HKV_ERR_OVERFLOW;
    }
    uint32_t nb = log->next_branch_id;
    log->next_branch_id = (nb == UINT32_MAX) ? 0u : (nb + 1u);
    int rc = dlog_track_branch_locked(log, nb);
    pthread_mutex_unlock(&log->mu);
    if (rc == Q4_HKV_OK) *out_branch_id = nb;
    return rc;
}

int q4_hkv_dlog_append_turn(q4_hkv_dlog_t *log,
                            uint32_t branch_id,
                            uint64_t parent_gen_id,
                            uint32_t base_token_pos,
                            const int32_t *delta_tokens,
                            uint32_t n_delta_tokens,
                            const uint32_t *kv_page_ids,
                            uint32_t n_kv_pages,
                            const uint8_t *gdn_patch,
                            uint32_t gdn_patch_bytes,
                            const uint8_t *aux_data,
                            uint32_t aux_bytes,
                            uint64_t *out_gen_id) {
    if (!log || branch_id == 0u) return Q4_HKV_ERR_INVALID_ARG;
    if (n_delta_tokens > 0u && !delta_tokens) return Q4_HKV_ERR_INVALID_ARG;
    if (n_kv_pages > 0u && !kv_page_ids) return Q4_HKV_ERR_INVALID_ARG;
    if (gdn_patch_bytes > 0u && !gdn_patch) return Q4_HKV_ERR_INVALID_ARG;
    if (aux_bytes > 0u && !aux_data) return Q4_HKV_ERR_INVALID_ARG;

    uint64_t plain_b = 0ULL;
    if (!dlog_expected_plain_bytes(n_delta_tokens, n_kv_pages, gdn_patch_bytes, aux_bytes, &plain_b) ||
        !hkv_u64_fits_size(plain_b)) {
        return Q4_HKV_ERR_OVERFLOW;
    }

    pthread_mutex_lock(&log->mu);
    if (log->next_record_seq == 0ULL || log->next_gen_id == 0ULL) {
        pthread_mutex_unlock(&log->mu);
        return Q4_HKV_ERR_OVERFLOW;
    }
    if (parent_gen_id != 0ULL && dlog_find_gen_locked(log, parent_gen_id) < 0) {
        pthread_mutex_unlock(&log->mu);
        return Q4_HKV_ERR_NOT_FOUND;
    }

    const bool use_aead = (log->aead != NULL);
    const uint64_t stored_b = use_aead
                            ? (plain_b + (uint64_t)Q4_AEAD_NONCE_BYTES + (uint64_t)Q4_AEAD_TAG_BYTES)
                            : plain_b;
    if (stored_b > Q4_DLOG_MAX_REC_PAYLOAD_BYTES || !hkv_u64_fits_size(stored_b)) {
        pthread_mutex_unlock(&log->mu);
        return Q4_HKV_ERR_OVERFLOW;
    }

    /* Pack canonical little-endian plaintext payload */
    uint8_t *plain_buf = (plain_b > 0ULL) ? (uint8_t *)malloc((size_t)plain_b) : NULL;
    if (plain_b > 0ULL && !plain_buf) {
        pthread_mutex_unlock(&log->mu);
        return Q4_HKV_ERR_OOM;
    }
    if (plain_buf) {
        uint8_t *wp = plain_buf;
        for (uint32_t i = 0u; i < n_delta_tokens; ++i) {
            hkv_wr_le32(wp, (uint32_t)delta_tokens[i]);
            wp += 4u;
        }
        for (uint32_t i = 0u; i < n_kv_pages; ++i) {
            hkv_wr_le32(wp, kv_page_ids[i]);
            wp += 4u;
        }
        if (gdn_patch_bytes > 0u) {
            memcpy(wp, gdn_patch, gdn_patch_bytes);
            wp += gdn_patch_bytes;
        }
        if (aux_bytes > 0u) {
            memcpy(wp, aux_data, aux_bytes);
        }
    }

    const uint64_t rec_seq = log->next_record_seq;
    const uint64_t gen_id  = log->next_gen_id;

    q4_dlog_rec_hdr_t rh;
    memset(&rh, 0, sizeof(rh));
    rh.magic                = Q4_DLOG_REC_MAGIC;
    rh.version              = 1u;
    rh.flags                = use_aead ? (uint16_t)Q4_DLOG_FLAG_AEAD : 0u;
    rh.record_seq           = rec_seq;
    rh.gen_id               = gen_id;
    rh.parent_gen_id        = parent_gen_id;
    rh.branch_id            = branch_id;
    rh.base_token_pos       = base_token_pos;
    rh.n_delta_tokens       = n_delta_tokens;
    rh.n_kv_pages_delta     = n_kv_pages;
    rh.gdn_patch_bytes      = gdn_patch_bytes;
    rh.aux_bytes            = aux_bytes;
    rh.stored_payload_bytes = (uint32_t)stored_b;

    uint8_t raw_rh[Q4_DLOG_REC_HDR_BYTES];
    dlog_serialize_rec_hdr(&rh, raw_rh);
    const uint32_t hdr_crc = hkv_rd_le32(raw_rh + 60);

    uint8_t *stored_buf = (stored_b > 0ULL) ? (uint8_t *)malloc((size_t)stored_b) : NULL;
    if (stored_b > 0ULL && !stored_buf) {
        free(plain_buf);
        pthread_mutex_unlock(&log->mu);
        return Q4_HKV_ERR_OOM;
    }

    if (use_aead) {
        uint8_t nonce[Q4_AEAD_NONCE_BYTES];
        uint8_t tag[Q4_AEAD_TAG_BYTES];
        uint8_t *ct_dst = (plain_b > 0ULL) ? (stored_buf + Q4_AEAD_NONCE_BYTES) : NULL;
        int arc = q4_kv_aead_seal_buf(log->aead, raw_rh, sizeof(raw_rh),
                                      plain_buf, (size_t)plain_b,
                                      nonce, ct_dst, tag);
        if (plain_buf) {
            q4_kv_aead_secure_zero(plain_buf, (size_t)plain_b);
            free(plain_buf);
        }
        if (arc != Q4_AEAD_OK) {
            free(stored_buf);
            pthread_mutex_unlock(&log->mu);
            return Q4_HKV_ERR_CRYPTO;
        }
        memcpy(stored_buf, nonce, Q4_AEAD_NONCE_BYTES);
        memcpy(stored_buf + Q4_AEAD_NONCE_BYTES + plain_b, tag, Q4_AEAD_TAG_BYTES);
    } else {
        if (plain_b > 0ULL && stored_buf && plain_buf) {
            memcpy(stored_buf, plain_buf, (size_t)plain_b);
        }
        free(plain_buf);
    }

    const uint32_t pay_crc   = q4_fa_crc32(stored_buf, (size_t)stored_b);
    const uint32_t chain_crc = dlog_chain_crc((uint32_t)log->last_chain_crc32, hdr_crc, pay_crc);
    const uint64_t rec_total = (uint64_t)Q4_DLOG_REC_HDR_BYTES + stored_b + (uint64_t)Q4_DLOG_TRAILER_BYTES;

    q4_dlog_rec_trailer_t tr;
    tr.magic              = Q4_DLOG_TRAILER_MAGIC;
    tr.branch_id          = branch_id;
    tr.gen_id             = gen_id;
    tr.record_total_bytes = rec_total;
    tr.payload_crc32      = pay_crc;
    tr.chain_crc32        = chain_crc;

    uint8_t raw_tr[Q4_DLOG_TRAILER_BYTES];
    dlog_serialize_trailer(&tr, raw_tr);

    const uint64_t rec_off = log->committed_end_off;
    int wrc = dlog_pwrite_all(log->fd, rec_off, raw_rh, sizeof(raw_rh));
    if (wrc == Q4_HKV_OK && stored_b > 0ULL) {
        wrc = dlog_pwrite_all(log->fd, rec_off + Q4_DLOG_REC_HDR_BYTES, stored_buf, (size_t)stored_b);
    }
    if (wrc == Q4_HKV_OK) {
        wrc = dlog_pwrite_all(log->fd, rec_off + Q4_DLOG_REC_HDR_BYTES + stored_b, raw_tr, sizeof(raw_tr));
    }
    free(stored_buf);
    if (wrc != Q4_HKV_OK || fsync(log->fd) != 0) {
        if (ftruncate(log->fd, (off_t)rec_off) != 0) {
            /* Best-effort truncation on write failure; next open repairs tail. */
        }
        pthread_mutex_unlock(&log->mu);
        return Q4_HKV_ERR_IO;
    }

    dlog_index_rec_t ir;
    memset(&ir, 0, sizeof(ir));
    ir.file_offset          = rec_off;
    ir.record_seq           = rec_seq;
    ir.gen_id               = gen_id;
    ir.parent_gen_id        = parent_gen_id;
    ir.branch_id            = branch_id;
    ir.base_token_pos       = base_token_pos;
    ir.n_delta_tokens       = n_delta_tokens;
    ir.n_kv_pages_delta     = n_kv_pages;
    ir.gdn_patch_bytes      = gdn_patch_bytes;
    ir.aux_bytes            = aux_bytes;
    ir.stored_payload_bytes = (uint32_t)stored_b;
    ir.flags                = rh.flags;
    ir.header_crc32         = hdr_crc;
    ir.payload_crc32        = pay_crc;
    ir.chain_crc32          = chain_crc;

    int irc = dlog_push_index_locked(log, &ir);
    if (irc != Q4_HKV_OK) {
        if (ftruncate(log->fd, (off_t)rec_off) == 0) {
            (void)fsync(log->fd);
        }
        pthread_mutex_unlock(&log->mu);
        return irc;
    }

    log->committed_end_off = rec_off + rec_total;
    log->last_chain_crc32  = chain_crc;
    log->next_record_seq   = (rec_seq == UINT64_MAX) ? 0ULL : (rec_seq + 1ULL);
    log->next_gen_id       = (gen_id == UINT64_MAX) ? 0ULL : (gen_id + 1ULL);
    log->active_gen_id     = gen_id;
    pthread_mutex_unlock(&log->mu);

    if (out_gen_id) *out_gen_id = gen_id;
    return Q4_HKV_OK;
}

int q4_hkv_dlog_rollback(q4_hkv_dlog_t *log, uint64_t target_gen_id) {
    if (!log) return Q4_HKV_ERR_INVALID_ARG;
    pthread_mutex_lock(&log->mu);
    if (target_gen_id != 0ULL && dlog_find_gen_locked(log, target_gen_id) < 0) {
        pthread_mutex_unlock(&log->mu);
        return Q4_HKV_ERR_NOT_FOUND;
    }
    log->active_gen_id = target_gen_id;
    pthread_mutex_unlock(&log->mu);
    return Q4_HKV_OK;
}

static int dlog_resolve_chain_locked(const q4_hkv_dlog_t *log,
                                     uint64_t target_gen_id,
                                     uint32_t *out_rec_indices,
                                     uint32_t cap,
                                     uint32_t *out_depth) {
    *out_depth = 0u;
    if (target_gen_id == 0ULL) return Q4_HKV_OK;

    uint32_t depth = 0u;
    uint64_t cur   = target_gen_id;
    while (cur != 0ULL) {
        if (depth > log->n_recs) return Q4_HKV_ERR_CORRUPT; /* Cycle guard */
        int idx = dlog_find_gen_locked(log, cur);
        if (idx < 0) return Q4_HKV_ERR_NOT_FOUND;
        if (out_rec_indices) {
            if (depth >= cap) return Q4_HKV_ERR_OVERFLOW;
            out_rec_indices[depth] = (uint32_t)idx;
        }
        depth++;
        cur = log->recs[idx].parent_gen_id;
    }
    if (out_rec_indices && depth > 1u) {
        /* Reverse into chronological base -> target order */
        for (uint32_t i = 0u; i < depth / 2u; ++i) {
            uint32_t tmp = out_rec_indices[i];
            out_rec_indices[i] = out_rec_indices[depth - 1u - i];
            out_rec_indices[depth - 1u - i] = tmp;
        }
    }
    *out_depth = depth;
    return Q4_HKV_OK;
}

int q4_hkv_dlog_resolve_chain(const q4_hkv_dlog_t *log,
                              uint64_t target_gen_id,
                              uint64_t *out_chain,
                              uint32_t chain_cap,
                              uint32_t *out_depth) {
    if (out_depth) *out_depth = 0u;
    if (!log || !out_depth || (chain_cap > 0u && !out_chain)) {
        return Q4_HKV_ERR_INVALID_ARG;
    }
    q4_hkv_dlog_t *m = (q4_hkv_dlog_t *)log;
    pthread_mutex_lock(&m->mu);

    uint32_t depth = 0u;
    int rc = dlog_resolve_chain_locked(log, target_gen_id, NULL, 0u, &depth);
    if (rc != Q4_HKV_OK) {
        pthread_mutex_unlock(&m->mu);
        return rc;
    }
    if (depth == 0u) {
        *out_depth = 0u;
        pthread_mutex_unlock(&m->mu);
        return Q4_HKV_OK;
    }
    if (depth > chain_cap) {
        pthread_mutex_unlock(&m->mu);
        return Q4_HKV_ERR_OVERFLOW;
    }

    uint32_t *idxs = (uint32_t *)malloc((size_t)depth * sizeof(uint32_t));
    if (!idxs) {
        pthread_mutex_unlock(&m->mu);
        return Q4_HKV_ERR_OOM;
    }
    rc = dlog_resolve_chain_locked(log, target_gen_id, idxs, depth, &depth);
    if (rc == Q4_HKV_OK) {
        for (uint32_t i = 0u; i < depth; ++i) out_chain[i] = log->recs[idxs[i]].gen_id;
        *out_depth = depth;
    }
    free(idxs);
    pthread_mutex_unlock(&m->mu);
    return rc;
}

void q4_hkv_dlog_lineage_free(q4_hkv_dlog_lineage_t *lin) {
    if (!lin) return;
    free(lin->tokens);
    free(lin->kv_page_ids);
    free(lin->latest_gdn_patch);
    free(lin->latest_aux);
    memset(lin, 0, sizeof(*lin));
}

int q4_hkv_dlog_materialize_lineage(q4_hkv_dlog_t *log,
                                    uint64_t target_gen_id,
                                    q4_hkv_dlog_lineage_t *out_lin) {
    if (!log || !out_lin) return Q4_HKV_ERR_INVALID_ARG;
    memset(out_lin, 0, sizeof(*out_lin));

    pthread_mutex_lock(&log->mu);
    if (target_gen_id == 0ULL) {
        pthread_mutex_unlock(&log->mu);
        return Q4_HKV_OK;
    }

    uint32_t depth = 0u;
    int rc = dlog_resolve_chain_locked(log, target_gen_id, NULL, 0u, &depth);
    if (rc != Q4_HKV_OK || depth == 0u) {
        pthread_mutex_unlock(&log->mu);
        return rc;
    }

    const uint32_t alloc_depth = depth;
    uint32_t *idxs = (uint32_t *)malloc((size_t)alloc_depth * sizeof(uint32_t));
    if (!idxs) {
        pthread_mutex_unlock(&log->mu);
        return Q4_HKV_ERR_OOM;
    }
    rc = dlog_resolve_chain_locked(log, target_gen_id, idxs, alloc_depth, &depth);
    if (rc != Q4_HKV_OK || depth == 0u || depth > alloc_depth) {
        free(idxs);
        pthread_mutex_unlock(&log->mu);
        return (rc != Q4_HKV_OK) ? rc : Q4_HKV_ERR_CORRUPT;
    }

    uint64_t total_toks = 0ULL;
    uint64_t total_kv   = 0ULL;
    for (uint32_t i = 0u; i < depth; ++i) {
        const dlog_index_rec_t *ir = &log->recs[idxs[i]];
        if (!hkv_add_u64(total_toks, (uint64_t)ir->n_delta_tokens, &total_toks) ||
            !hkv_add_u64(total_kv, (uint64_t)ir->n_kv_pages_delta, &total_kv)) {
            free(idxs);
            pthread_mutex_unlock(&log->mu);
            return Q4_HKV_ERR_OVERFLOW;
        }
    }
    if (total_toks > (uint64_t)UINT32_MAX || total_kv > (uint64_t)UINT32_MAX ||
        !hkv_u64_fits_size(total_toks * sizeof(int32_t)) ||
        !hkv_u64_fits_size(total_kv * sizeof(uint32_t))) {
        free(idxs);
        pthread_mutex_unlock(&log->mu);
        return Q4_HKV_ERR_OVERFLOW;
    }

    int32_t  *toks_out = (total_toks > 0ULL) ? (int32_t *)malloc((size_t)total_toks * sizeof(int32_t)) : NULL;
    uint32_t *kv_out   = (total_kv > 0ULL) ? (uint32_t *)malloc((size_t)total_kv * sizeof(uint32_t)) : NULL;
    if ((total_toks > 0ULL && !toks_out) || (total_kv > 0ULL && !kv_out)) {
        free(toks_out);
        free(kv_out);
        free(idxs);
        pthread_mutex_unlock(&log->mu);
        return Q4_HKV_ERR_OOM;
    }

    uint32_t tok_pos = 0u;
    uint32_t kv_pos  = 0u;
    uint8_t *latest_gdn = NULL;
    size_t   latest_gdn_sz = 0u;
    uint8_t *latest_aux = NULL;
    size_t   latest_aux_sz = 0u;

    for (uint32_t i = 0u; i < depth; ++i) {
        const dlog_index_rec_t *ir = &log->recs[idxs[i]];
        uint8_t raw_rh[Q4_DLOG_REC_HDR_BYTES];
        if (dlog_pread_all(log->fd, ir->file_offset, raw_rh, sizeof(raw_rh)) != Q4_HKV_OK) {
            rc = Q4_HKV_ERR_IO;
            break;
        }
        uint64_t plain_b = 0ULL;
        if (!dlog_expected_plain_bytes(ir->n_delta_tokens, ir->n_kv_pages_delta,
                                       ir->gdn_patch_bytes, ir->aux_bytes, &plain_b)) {
            rc = Q4_HKV_ERR_CORRUPT;
            break;
        }

        uint8_t *stored = (ir->stored_payload_bytes > 0u)
                        ? (uint8_t *)malloc((size_t)ir->stored_payload_bytes) : NULL;
        if (ir->stored_payload_bytes > 0u && !stored) {
            rc = Q4_HKV_ERR_OOM;
            break;
        }
        if (ir->stored_payload_bytes > 0u) {
            if (dlog_pread_all(log->fd, ir->file_offset + Q4_DLOG_REC_HDR_BYTES,
                               stored, (size_t)ir->stored_payload_bytes) != Q4_HKV_OK) {
                free(stored);
                rc = Q4_HKV_ERR_IO;
                break;
            }
        }
        if (q4_fa_crc32(stored, (size_t)ir->stored_payload_bytes) != ir->payload_crc32) {
            free(stored);
            rc = Q4_HKV_ERR_CORRUPT;
            break;
        }

        uint8_t *plain = (plain_b > 0ULL) ? (uint8_t *)malloc((size_t)plain_b) : NULL;
        if (plain_b > 0ULL && !plain) {
            free(stored);
            rc = Q4_HKV_ERR_OOM;
            break;
        }

        const bool rec_aead = (ir->flags & Q4_DLOG_FLAG_AEAD) != 0u;
        if ((ir->flags & ~(uint16_t)Q4_DLOG_FLAG_AEAD) != 0u ||
            rec_aead != (log->aead != NULL)) {
            free(stored);
            free(plain);
            rc = Q4_HKV_ERR_CRYPTO;
            break;
        }

        if (rec_aead) {
            if (!log->aead || !stored ||
                (uint64_t)ir->stored_payload_bytes != plain_b + (uint64_t)Q4_AEAD_NONCE_BYTES + (uint64_t)Q4_AEAD_TAG_BYTES) {
                free(stored);
                free(plain);
                rc = Q4_HKV_ERR_CRYPTO;
                break;
            }
            const uint8_t *nonce  = stored;
            const uint8_t *ct     = (plain_b > 0ULL) ? (stored + Q4_AEAD_NONCE_BYTES) : NULL;
            const uint8_t *tag    = stored + Q4_AEAD_NONCE_BYTES + plain_b;
            int orc = q4_kv_aead_open_buf(log->aead, nonce, raw_rh, sizeof(raw_rh),
                                          ct, (size_t)plain_b, tag, plain);
            if (orc != Q4_AEAD_OK) {
                free(stored);
                free(plain);
                rc = Q4_HKV_ERR_CRYPTO;
                break;
            }
        } else if (plain_b > 0ULL) {
            if (!stored || !plain || (uint64_t)ir->stored_payload_bytes < plain_b) {
                free(stored);
                free(plain);
                rc = Q4_HKV_ERR_CORRUPT;
                break;
            }
            memcpy(plain, stored, (size_t)plain_b);
        }
        free(stored);

        if (plain_b > 0ULL && plain) {
            const uint8_t *rp = plain;
            if (ir->n_delta_tokens > 0u) {
                if (!toks_out || (uint64_t)tok_pos + (uint64_t)ir->n_delta_tokens > total_toks) {
                    q4_kv_aead_secure_zero(plain, (size_t)plain_b);
                    free(plain);
                    rc = Q4_HKV_ERR_CORRUPT;
                    break;
                }
                for (uint32_t t = 0u; t < ir->n_delta_tokens; ++t) {
                    toks_out[tok_pos++] = (int32_t)hkv_rd_le32(rp);
                    rp += 4u;
                }
            }
            if (ir->n_kv_pages_delta > 0u) {
                if (!kv_out || (uint64_t)kv_pos + (uint64_t)ir->n_kv_pages_delta > total_kv) {
                    q4_kv_aead_secure_zero(plain, (size_t)plain_b);
                    free(plain);
                    rc = Q4_HKV_ERR_CORRUPT;
                    break;
                }
                for (uint32_t k = 0u; k < ir->n_kv_pages_delta; ++k) {
                    kv_out[kv_pos++] = hkv_rd_le32(rp);
                    rp += 4u;
                }
            }
            if (ir->gdn_patch_bytes > 0u) {
                uint8_t *nb = (uint8_t *)malloc(ir->gdn_patch_bytes);
                if (!nb) {
                    q4_kv_aead_secure_zero(plain, (size_t)plain_b);
                    free(plain);
                    rc = Q4_HKV_ERR_OOM;
                    break;
                }
                memcpy(nb, rp, ir->gdn_patch_bytes);
                free(latest_gdn);
                latest_gdn    = nb;
                latest_gdn_sz = ir->gdn_patch_bytes;
                rp += ir->gdn_patch_bytes;
            }
            if (ir->aux_bytes > 0u) {
                uint8_t *nb = (uint8_t *)malloc(ir->aux_bytes);
                if (!nb) {
                    q4_kv_aead_secure_zero(plain, (size_t)plain_b);
                    free(plain);
                    rc = Q4_HKV_ERR_OOM;
                    break;
                }
                memcpy(nb, rp, ir->aux_bytes);
                free(latest_aux);
                latest_aux    = nb;
                latest_aux_sz = ir->aux_bytes;
            }
            q4_kv_aead_secure_zero(plain, (size_t)plain_b);
            free(plain);
        } else {
            free(plain);
        }
    }

    if (rc != Q4_HKV_OK) {
        free(toks_out);
        free(kv_out);
        free(latest_gdn);
        free(latest_aux);
        free(idxs);
        pthread_mutex_unlock(&log->mu);
        return rc;
    }

    out_lin->tokens                 = toks_out;
    out_lin->n_tokens               = tok_pos;
    out_lin->kv_page_ids            = kv_out;
    out_lin->n_kv_pages             = kv_pos;
    out_lin->latest_gdn_patch       = latest_gdn;
    out_lin->latest_gdn_patch_bytes = latest_gdn_sz;
    out_lin->latest_aux             = latest_aux;
    out_lin->latest_aux_bytes       = latest_aux_sz;
    out_lin->depth                  = depth;
    out_lin->target_gen_id          = target_gen_id;
    out_lin->branch_id              = log->recs[idxs[depth - 1u]].branch_id;

    free(idxs);
    pthread_mutex_unlock(&log->mu);
    return Q4_HKV_OK;
}

void q4_hkv_dlog_get_stats(const q4_hkv_dlog_t *log,
                           q4_hkv_dlog_stats_t *out_stats) {
    if (!out_stats) return;
    memset(out_stats, 0, sizeof(*out_stats));
    if (!log) return;
    q4_hkv_dlog_t *m = (q4_hkv_dlog_t *)log;
    pthread_mutex_lock(&m->mu);
    out_stats->committed_records         = log->n_recs;
    out_stats->active_branches           = log->n_branches;
    out_stats->active_gen_id             = log->active_gen_id;
    out_stats->log_file_bytes            = log->committed_end_off;
    out_stats->base_state_bytes          = log->base_state_bytes;
    out_stats->base_state_rewrites       = 0ULL;
    out_stats->recovered_torn_tail_bytes = log->recovered_torn_tail_bytes;
    out_stats->aead_protected            = (log->aead != NULL);

    uint64_t full_rewrite_cost = 0ULL;
    if (hkv_mul_u64((uint64_t)log->n_recs, log->base_state_bytes, &full_rewrite_cost) &&
        full_rewrite_cost > log->committed_end_off) {
        out_stats->bytes_saved_vs_rewrites = full_rewrite_cost - log->committed_end_off;
    }
    pthread_mutex_unlock(&m->mu);
}

/* =========================================================================
 * 7. HKV v0.8.1-v0.8.3: Bounded Thread-Safe _L4FDPool (EMFILE Guard)
 * ========================================================================= */

typedef struct fdpool_entry_s {
    char     path[Q4_HKV_FDPOOL_PATH_MAX];
    int      fd;
    bool     writable;
    bool     retired;
    uint32_t pin_count;
    uint64_t lru_tick;
    uint64_t generation;
} fdpool_entry_t;

struct q4_hkv_fdpool {
    pthread_mutex_t        mu;
    bool                   mu_init;
    q4_hkv_fdpool_config_t cfg;
    bool                   has_root_dir;
    char                   root_dir[Q4_HKV_FDPOOL_PATH_MAX];
    uint32_t               max_open_fds;
    uint32_t               slot_cap;
    fdpool_entry_t        *slots;
    uint64_t               tick;
    uint64_t               next_gen;
    q4_hkv_fdpool_stats_t  stats;
};

void q4_hkv_fdpool_config_default(q4_hkv_fdpool_config_t *out_cfg) {
    if (!out_cfg) return;
    memset(out_cfg, 0, sizeof(*out_cfg));
    out_cfg->max_open_fds        = Q4_HKV_FDPOOL_DEFAULT_MAX_FDS;
    out_cfg->root_dir_opt        = NULL;
    out_cfg->allow_create        = true;
    out_cfg->enable_rlimit_clamp = true;
}

int q4_hkv_validate_xq_policy(uint32_t page_bytes,
                              uint64_t scratch_bytes,
                              uint32_t sbox_width_blks,
                              bool require_certified_xq) {
    if (page_bytes != Q4_FA_PAGE_BYTES) return Q4_HKV_ERR_INVALID_ARG;
    if (scratch_bytes > Q4_HKV_XQ_CERTIFIED_SCRATCH_BYTES) return Q4_HKV_ERR_BUDGET;
    if (sbox_width_blks == 0u) return Q4_HKV_ERR_INVALID_ARG;
    if (require_certified_xq && sbox_width_blks > Q4_HKV_SBOX_CERTIFIED_MAX_WIDTH) {
        /* HKV #24/#26/#49: SBOX-64 suffers up to 33% recall loss; cap <= 32 blks on certified .xq */
        return Q4_HKV_ERR_INVALID_ARG;
    }
    return Q4_HKV_OK;
}

static uint32_t fdpool_resolve_cap(uint32_t requested, bool enable_rlimit_clamp) {
    uint32_t cap = (requested == 0u) ? Q4_HKV_FDPOOL_DEFAULT_MAX_FDS : requested;
    if (cap < Q4_HKV_FDPOOL_MIN_FDS) cap = Q4_HKV_FDPOOL_MIN_FDS;
    if (cap > Q4_HKV_FDPOOL_MAX_FDS) cap = Q4_HKV_FDPOOL_MAX_FDS; /* Hard 256-FD EMFILE cap */

    if (enable_rlimit_clamp) {
        struct rlimit rl;
        if (getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY) {
            /* Reserve at least 3/4 of RLIMIT_NOFILE for runtime/sockets/stdin/out/err */
            uint64_t safe_budget = (uint64_t)rl.rlim_cur / 4ULL;
            if (safe_budget < (uint64_t)Q4_HKV_FDPOOL_MIN_FDS) {
                safe_budget = (uint64_t)Q4_HKV_FDPOOL_MIN_FDS;
            }
            if ((uint64_t)cap > safe_budget) {
                cap = (uint32_t)safe_budget;
            }
        }
    }
    return cap;
}

static int fdpool_normalize_and_check_path(const q4_hkv_fdpool_t *pool,
                                           const char *path,
                                           char out_norm[Q4_HKV_FDPOOL_PATH_MAX]) {
    if (!pool || !path || path[0] == '\0') return Q4_HKV_ERR_INVALID_ARG;
    const size_t plen = strlen(path);
    if (plen >= Q4_HKV_FDPOOL_PATH_MAX) return Q4_HKV_ERR_INVALID_ARG;

    if (!pool->has_root_dir) {
        memcpy(out_norm, path, plen + 1u);
        return Q4_HKV_OK;
    }

    /* Separate parent directory and basename; reject ".", "..", empty basename */
    const char *slash = strrchr(path, '/');
    char parent_raw[Q4_HKV_FDPOOL_PATH_MAX];
    const char *base = NULL;
    if (!slash) {
        parent_raw[0] = '.';
        parent_raw[1] = '\0';
        base = path;
    } else if (slash == path) {
        parent_raw[0] = '/';
        parent_raw[1] = '\0';
        base = slash + 1;
    } else {
        const size_t dlen = (size_t)(slash - path);
        if (dlen >= sizeof(parent_raw)) return Q4_HKV_ERR_INVALID_ARG;
        memcpy(parent_raw, path, dlen);
        parent_raw[dlen] = '\0';
        base = slash + 1;
    }

    if (!base || base[0] == '\0' || strcmp(base, ".") == 0 || strcmp(base, "..") == 0) {
        return Q4_HKV_ERR_INVALID_ARG;
    }

    char *canon_parent = realpath(parent_raw, NULL);
    if (!canon_parent) return Q4_HKV_ERR_IO;

    const size_t rlen = strlen(pool->root_dir);
    const size_t cplen = strlen(canon_parent);
    bool confined = false;
    if (rlen == 1u && pool->root_dir[0] == '/') {
        confined = (cplen >= 1u && canon_parent[0] == '/');
    } else if (cplen >= rlen && memcmp(canon_parent, pool->root_dir, rlen) == 0) {
        confined = (cplen == rlen || canon_parent[rlen] == '/');
    }
    if (!confined) {
        free(canon_parent);
        return Q4_HKV_ERR_INVALID_ARG;
    }

    int wn = (cplen == 1u && canon_parent[0] == '/')
           ? snprintf(out_norm, Q4_HKV_FDPOOL_PATH_MAX, "/%s", base)
           : snprintf(out_norm, Q4_HKV_FDPOOL_PATH_MAX, "%s/%s", canon_parent, base);
    free(canon_parent);
    if (wn <= 0 || (size_t)wn >= Q4_HKV_FDPOOL_PATH_MAX) {
        return Q4_HKV_ERR_INVALID_ARG;
    }
    return Q4_HKV_OK;
}

static int fdpool_open_file_raw(const char *path,
                                bool writable,
                                bool allow_create,
                                int *out_fd,
                                int *out_errno) {
    *out_fd    = -1;
    *out_errno = 0;
    int flags = (writable ? O_RDWR : O_RDONLY) | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC;
    if (writable && allow_create) flags |= O_CREAT;

    int fd = open(path, flags, 0600);
    if (fd < 0) {
        *out_errno = errno;
        return Q4_HKV_ERR_IO;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd);
        *out_errno = EINVAL;
        return Q4_HKV_ERR_IO;
    }
    {
        int fl = fcntl(fd, F_GETFL);
        if (fl < 0 || fcntl(fd, F_SETFL, fl & ~O_NONBLOCK) != 0) {
            *out_errno = errno;
            close(fd);
            return Q4_HKV_ERR_IO;
        }
    }
    *out_fd = fd;
    return Q4_HKV_OK;
}

static void fdpool_close_slot_locked(q4_hkv_fdpool_t *pool, fdpool_entry_t *e) {
    if (e->fd >= 0) {
        close(e->fd);
        e->fd = -1;
        if (pool->stats.current_open_fds > 0u) {
            pool->stats.current_open_fds--;
        }
    }
    e->path[0]    = '\0';
    e->writable   = false;
    e->retired    = false;
    e->pin_count  = 0u;
    e->lru_tick   = 0ULL;
    e->generation = 0ULL;
}

static bool fdpool_evict_one_lru_locked(q4_hkv_fdpool_t *pool) {
    uint32_t victim = UINT32_MAX;
    uint64_t best_tick = UINT64_MAX;
    for (uint32_t i = 0u; i < pool->slot_cap; ++i) {
        const fdpool_entry_t *e = &pool->slots[i];
        if (e->fd >= 0 && e->pin_count == 0u && e->lru_tick < best_tick) {
            best_tick = e->lru_tick;
            victim    = i;
        }
    }
    if (victim == UINT32_MAX) return false;
    fdpool_close_slot_locked(pool, &pool->slots[victim]);
    pool->stats.evictions++;
    return true;
}

static uint32_t fdpool_evict_idle_locked(q4_hkv_fdpool_t *pool, uint32_t max_close) {
    uint32_t closed = 0u;
    while (max_close == 0u || closed < max_close) {
        if (!fdpool_evict_one_lru_locked(pool)) break;
        closed++;
    }
    return closed;
}

static uint32_t fdpool_find_free_slot_locked(const q4_hkv_fdpool_t *pool) {
    for (uint32_t i = 0u; i < pool->slot_cap; ++i) {
        if (pool->slots[i].fd < 0 && pool->slots[i].pin_count == 0u) {
            return i;
        }
    }
    return UINT32_MAX;
}

q4_hkv_fdpool_t *q4_hkv_fdpool_create(const q4_hkv_fdpool_config_t *cfg_opt) {
    q4_hkv_fdpool_config_t cfg;
    if (cfg_opt) {
        cfg = *cfg_opt;
    } else {
        q4_hkv_fdpool_config_default(&cfg);
    }

    q4_hkv_fdpool_t *pool = (q4_hkv_fdpool_t *)calloc(1u, sizeof(*pool));
    if (!pool) return NULL;
    if (pthread_mutex_init(&pool->mu, NULL) != 0) {
        free(pool);
        return NULL;
    }
    pool->mu_init = true;
    pool->cfg     = cfg;

    if (cfg.root_dir_opt && cfg.root_dir_opt[0] != '\0') {
        struct stat st;
        if (stat(cfg.root_dir_opt, &st) != 0 || !S_ISDIR(st.st_mode)) {
            q4_hkv_fdpool_destroy(pool);
            return NULL;
        }
        char *canon = realpath(cfg.root_dir_opt, NULL);
        if (!canon) {
            q4_hkv_fdpool_destroy(pool);
            return NULL;
        }
        const size_t clen = strlen(canon);
        if (clen == 0u || clen >= sizeof(pool->root_dir)) {
            free(canon);
            q4_hkv_fdpool_destroy(pool);
            return NULL;
        }
        memcpy(pool->root_dir, canon, clen + 1u);
        free(canon);
        pool->has_root_dir = true;
    }

    pool->max_open_fds       = fdpool_resolve_cap(cfg.max_open_fds, cfg.enable_rlimit_clamp);
    pool->stats.max_open_fds = pool->max_open_fds;
    pool->slot_cap           = pool->max_open_fds * 2u;
    if (pool->slot_cap < 4u) pool->slot_cap = 4u;
    pool->slots = (fdpool_entry_t *)calloc(pool->slot_cap, sizeof(*pool->slots));
    if (!pool->slots) {
        q4_hkv_fdpool_destroy(pool);
        return NULL;
    }
    for (uint32_t i = 0u; i < pool->slot_cap; ++i) {
        pool->slots[i].fd = -1;
    }
    pool->next_gen = 1ULL;
    return pool;
}

void q4_hkv_fdpool_destroy(q4_hkv_fdpool_t *pool) {
    if (!pool) return;
    if (pool->mu_init) {
        pthread_mutex_lock(&pool->mu);
        if (pool->slots) {
            for (uint32_t i = 0u; i < pool->slot_cap; ++i) {
                if (pool->slots[i].fd >= 0) {
                    close(pool->slots[i].fd);
                    pool->slots[i].fd = -1;
                }
            }
            free(pool->slots);
            pool->slots = NULL;
        }
        pthread_mutex_unlock(&pool->mu);
        pthread_mutex_destroy(&pool->mu);
    } else if (pool->slots) {
        free(pool->slots);
    }
    free(pool);
}

int q4_hkv_fdpool_acquire(q4_hkv_fdpool_t *pool,
                          const char *path,
                          bool writable,
                          q4_hkv_fdpool_handle_t *out_handle) {
    if (!pool || !path || !out_handle) return Q4_HKV_ERR_INVALID_ARG;
    out_handle->slot_idx   = UINT32_MAX;
    out_handle->generation = 0ULL;
    out_handle->fd         = -1;

    char norm[Q4_HKV_FDPOOL_PATH_MAX];
    int prc = fdpool_normalize_and_check_path(pool, path, norm);
    if (prc != Q4_HKV_OK) return prc;

    pthread_mutex_lock(&pool->mu);

    /* 1. Lookup active (non-retired) cached descriptor */
    for (uint32_t i = 0u; i < pool->slot_cap; ++i) {
        fdpool_entry_t *e = &pool->slots[i];
        if (e->fd >= 0 && !e->retired && strcmp(e->path, norm) == 0) {
            if (!writable || e->writable) {
                /* Compatible hit! */
                e->lru_tick = ++pool->tick;
                if (e->pin_count == 0u) pool->stats.pinned_fds++;
                e->pin_count++;
                pool->stats.hits++;
                out_handle->slot_idx   = i;
                out_handle->generation = e->generation;
                out_handle->fd         = e->fd;
                pthread_mutex_unlock(&pool->mu);
                return Q4_HKV_OK;
            }
            /* Need RDWR upgrade from cached RDONLY */
            if (e->pin_count == 0u) {
                fdpool_close_slot_locked(pool, e);
            } else {
                e->retired = true;
            }
            break;
        }
    }

    pool->stats.misses++;

    /* 2. Enforce max_open_fds bound before opening */
    while (pool->stats.current_open_fds >= pool->max_open_fds) {
        if (!fdpool_evict_one_lru_locked(pool)) {
            pthread_mutex_unlock(&pool->mu);
            return Q4_HKV_ERR_BUDGET;
        }
    }

    uint32_t slot = fdpool_find_free_slot_locked(pool);
    if (slot == UINT32_MAX) {
        if (!fdpool_evict_one_lru_locked(pool)) {
            pthread_mutex_unlock(&pool->mu);
            return Q4_HKV_ERR_BUDGET;
        }
        slot = fdpool_find_free_slot_locked(pool);
        if (slot == UINT32_MAX) {
            pthread_mutex_unlock(&pool->mu);
            return Q4_HKV_ERR_BUDGET;
        }
    }

    /* 3. Open descriptor with automatic EMFILE / ENFILE emergency sweep & retry */
    int fd = -1;
    int open_err = 0;
    int orc = fdpool_open_file_raw(norm, writable, pool->cfg.allow_create, &fd, &open_err);
    if (orc != Q4_HKV_OK && (open_err == EMFILE || open_err == ENFILE)) {
        uint32_t swept = fdpool_evict_idle_locked(pool, 0u);
        if (swept > 0u) {
            orc = fdpool_open_file_raw(norm, writable, pool->cfg.allow_create, &fd, &open_err);
            if (orc == Q4_HKV_OK) {
                pool->stats.emfile_recoveries++;
            }
        }
        if (orc != Q4_HKV_OK) {
            pthread_mutex_unlock(&pool->mu);
            return (open_err == EMFILE || open_err == ENFILE) ? Q4_HKV_ERR_BUDGET : Q4_HKV_ERR_IO;
        }
    } else if (orc != Q4_HKV_OK) {
        pthread_mutex_unlock(&pool->mu);
        return orc;
    }

    fdpool_entry_t *dst = &pool->slots[slot];
    const size_t nlen = strlen(norm);
    memcpy(dst->path, norm, nlen + 1u);
    dst->fd         = fd;
    dst->writable   = writable;
    dst->retired    = false;
    dst->pin_count  = 1u;
    dst->lru_tick   = ++pool->tick;
    dst->generation = pool->next_gen++;

    pool->stats.current_open_fds++;
    pool->stats.pinned_fds++;
    if (pool->stats.current_open_fds > pool->stats.peak_open_fds) {
        pool->stats.peak_open_fds = pool->stats.current_open_fds;
    }

    out_handle->slot_idx   = slot;
    out_handle->generation = dst->generation;
    out_handle->fd         = fd;
    pthread_mutex_unlock(&pool->mu);
    return Q4_HKV_OK;
}

int q4_hkv_fdpool_release(q4_hkv_fdpool_t *pool,
                          q4_hkv_fdpool_handle_t *handle) {
    if (!pool || !handle) return Q4_HKV_ERR_INVALID_ARG;
    if (handle->slot_idx == UINT32_MAX || handle->fd < 0) return Q4_HKV_ERR_INVALID_ARG;

    pthread_mutex_lock(&pool->mu);
    if (handle->slot_idx >= pool->slot_cap) {
        pthread_mutex_unlock(&pool->mu);
        return Q4_HKV_ERR_INVALID_ARG;
    }
    fdpool_entry_t *e = &pool->slots[handle->slot_idx];
    if (e->fd < 0 || e->generation != handle->generation || e->pin_count == 0u) {
        pthread_mutex_unlock(&pool->mu);
        return Q4_HKV_ERR_STATE;
    }

    e->pin_count--;
    e->lru_tick = ++pool->tick;
    if (e->pin_count == 0u) {
        if (pool->stats.pinned_fds > 0u) pool->stats.pinned_fds--;
        if (e->retired) {
            fdpool_close_slot_locked(pool, e);
        }
    }
    handle->slot_idx   = UINT32_MAX;
    handle->generation = 0ULL;
    handle->fd         = -1;
    pthread_mutex_unlock(&pool->mu);
    return Q4_HKV_OK;
}

int q4_hkv_fdpool_retire(q4_hkv_fdpool_t *pool, const char *path) {
    if (!pool || !path) return Q4_HKV_ERR_INVALID_ARG;
    char norm[Q4_HKV_FDPOOL_PATH_MAX];
    int prc = fdpool_normalize_and_check_path(pool, path, norm);
    if (prc != Q4_HKV_OK) return prc;

    pthread_mutex_lock(&pool->mu);
    for (uint32_t i = 0u; i < pool->slot_cap; ++i) {
        fdpool_entry_t *e = &pool->slots[i];
        if (e->fd >= 0 && !e->retired && strcmp(e->path, norm) == 0) {
            pool->stats.retires++;
            if (e->pin_count == 0u) {
                fdpool_close_slot_locked(pool, e);
            } else {
                e->retired = true;
            }
        }
    }
    pthread_mutex_unlock(&pool->mu);
    return Q4_HKV_OK;
}

uint32_t q4_hkv_fdpool_evict_idle(q4_hkv_fdpool_t *pool,
                                  uint32_t max_to_close_or_0_all) {
    if (!pool) return 0u;
    pthread_mutex_lock(&pool->mu);
    uint32_t closed = fdpool_evict_idle_locked(pool, max_to_close_or_0_all);
    pthread_mutex_unlock(&pool->mu);
    return closed;
}

int q4_hkv_fdpool_pread_all(q4_hkv_fdpool_t *pool,
                            const char *path,
                            void *buf,
                            size_t len,
                            uint64_t offset) {
    if (!pool || !path || (len > 0u && !buf)) return Q4_HKV_ERR_INVALID_ARG;
    if (len == 0u) return Q4_HKV_OK;
    if (offset > (uint64_t)INT64_MAX || (uint64_t)len > (uint64_t)INT64_MAX - offset) {
        return Q4_HKV_ERR_OVERFLOW;
    }

    q4_hkv_fdpool_handle_t h;
    int arc = q4_hkv_fdpool_acquire(pool, path, false, &h);
    if (arc != Q4_HKV_OK) return arc;

    uint8_t *dst = (uint8_t *)buf;
    size_t done = 0u;
    int io_rc = Q4_HKV_OK;
    while (done < len) {
        ssize_t n = pread(h.fd, dst + done, len - done, (off_t)(offset + (uint64_t)done));
        if (n < 0) {
            if (errno == EINTR) continue;
            io_rc = Q4_HKV_ERR_IO;
            break;
        }
        if (n == 0) {
            io_rc = Q4_HKV_ERR_IO;
            break;
        }
        done += (size_t)n;
    }

    if (io_rc == Q4_HKV_OK) {
        pthread_mutex_lock(&pool->mu);
        pool->stats.bytes_read += (uint64_t)done;
        pthread_mutex_unlock(&pool->mu);
    }
    (void)q4_hkv_fdpool_release(pool, &h);
    return io_rc;
}

int q4_hkv_fdpool_pwrite_all(q4_hkv_fdpool_t *pool,
                             const char *path,
                             const void *buf,
                             size_t len,
                             uint64_t offset,
                             bool fsync_after) {
    if (!pool || !path || (len > 0u && !buf)) return Q4_HKV_ERR_INVALID_ARG;
    if (len == 0u) return Q4_HKV_OK;
    if (offset > (uint64_t)INT64_MAX || (uint64_t)len > (uint64_t)INT64_MAX - offset) {
        return Q4_HKV_ERR_OVERFLOW;
    }

    q4_hkv_fdpool_handle_t h;
    int arc = q4_hkv_fdpool_acquire(pool, path, true, &h);
    if (arc != Q4_HKV_OK) return arc;

    const uint8_t *src = (const uint8_t *)buf;
    size_t done = 0u;
    int io_rc = Q4_HKV_OK;
    while (done < len) {
        ssize_t n = pwrite(h.fd, src + done, len - done, (off_t)(offset + (uint64_t)done));
        if (n < 0) {
            if (errno == EINTR) continue;
            io_rc = Q4_HKV_ERR_IO;
            break;
        }
        if (n == 0) {
            io_rc = Q4_HKV_ERR_IO;
            break;
        }
        done += (size_t)n;
    }
    if (io_rc == Q4_HKV_OK && fsync_after && fsync(h.fd) != 0) {
        io_rc = Q4_HKV_ERR_IO;
    }

    if (io_rc == Q4_HKV_OK) {
        pthread_mutex_lock(&pool->mu);
        pool->stats.bytes_written += (uint64_t)done;
        pthread_mutex_unlock(&pool->mu);
    }
    (void)q4_hkv_fdpool_release(pool, &h);
    return io_rc;
}

void q4_hkv_fdpool_get_stats(q4_hkv_fdpool_t *pool,
                             q4_hkv_fdpool_stats_t *out_stats) {
    if (!out_stats) return;
    memset(out_stats, 0, sizeof(*out_stats));
    if (!pool) return;
    pthread_mutex_lock(&pool->mu);
    *out_stats = pool->stats;
    pthread_mutex_unlock(&pool->mu);
}

/* =========================================================================
 * 8. HKV v0.8.2-v0.8.3 PR #47: Zero-Read-Amplification Layerwise L4 Prefill
 * ========================================================================= */

/* Compute exact single-layer FP32 transient allocation bytes used by q4_hkv_zra_begin_layer(). */
static int zra_compute_transient_bytes(uint32_t prefill_tokens,
                                       bool track_idx_k,
                                       uint64_t *out_kv_bytes,
                                       uint64_t *out_ik_bytes,
                                       uint64_t *out_total_bytes) {
    uint64_t kv_floats = 0ULL;
    uint64_t kv_bytes  = 0ULL;
    if (!hkv_mul_u64((uint64_t)prefill_tokens, (uint64_t)Q4_HKV_THINK_KV_FLOATS, &kv_floats) ||
        !hkv_mul_u64(kv_floats, (uint64_t)sizeof(float), &kv_bytes)) {
        return Q4_HKV_ERR_OVERFLOW;
    }

    uint64_t ik_bytes = 0ULL;
    if (track_idx_k) {
        uint64_t ik_floats = 0ULL;
        if (!hkv_mul_u64((uint64_t)prefill_tokens, (uint64_t)Q4_FA_IDX_DIM, &ik_floats) ||
            !hkv_mul_u64(ik_floats, (uint64_t)sizeof(float), &ik_bytes)) {
            return Q4_HKV_ERR_OVERFLOW;
        }
    }

    uint64_t total_transient = 0ULL;
    if (!hkv_add_u64(kv_bytes, kv_bytes, &total_transient) ||
        !hkv_add_u64(total_transient, ik_bytes, &total_transient)) {
        return Q4_HKV_ERR_OVERFLOW;
    }
    if (out_kv_bytes)    *out_kv_bytes    = kv_bytes;
    if (out_ik_bytes)    *out_ik_bytes    = ik_bytes;
    if (out_total_bytes) *out_total_bytes = total_transient;
    return Q4_HKV_OK;
}

void q4_hkv_zra_config_default(q4_hkv_zra_config_t *out_cfg) {
    if (!out_cfg) return;
    memset(out_cfg, 0, sizeof(*out_cfg));
    out_cfg->mode                   = Q4_HKV_PREFILL_MODE_AUTO;
    out_cfg->n_qsa_layers           = Q4_FA_QSA_LAYERS;
    out_cfg->prefill_tokens         = 32768u;
    out_cfg->q_chunk                = Q4_HKV_ZRA_DEFAULT_Q_CHUNK;
    out_cfg->archive_chunk_tokens   = Q4_HKV_ZRA_DEFAULT_ARCHIVE_CHUNK;
    out_cfg->hot_window             = Q4_HKV_ZRA_DEFAULT_HOT_WINDOW;
    /* Exact FP32 single-layer K+V footprint (4096 B/tok); track_idx_k adds +512 B/tok in planner */
    out_cfg->kv_bytes_per_tok_layer = (uint32_t)(Q4_HKV_THINK_KV_FLOATS * 2u * sizeof(float));
    out_cfg->existing_cached_tokens = 0u;
    out_cfg->ram_budget_bytes       = 0ULL;
    out_cfg->generation_id          = 1ULL;
    out_cfg->track_idx_k            = false;
}

int q4_hkv_zra_plan_compute(const q4_hkv_zra_config_t *cfg,
                            q4_hkv_zra_plan_t *out_plan) {
    if (!cfg || !out_plan) return Q4_HKV_ERR_INVALID_ARG;
    memset(out_plan, 0, sizeof(*out_plan));

    if (cfg->mode > Q4_HKV_PREFILL_MODE_STREAMING) return Q4_HKV_ERR_INVALID_ARG;
    if (cfg->n_qsa_layers == 0u || cfg->n_qsa_layers > Q4_FA_MAX_QSA_LAYERS) {
        return Q4_HKV_ERR_INVALID_ARG;
    }
    if (cfg->prefill_tokens == 0u || cfg->prefill_tokens > Q4_FA_MAX_CTX_TOKENS) {
        return Q4_HKV_ERR_INVALID_ARG;
    }
    if (cfg->q_chunk == 0u || cfg->archive_chunk_tokens == 0u ||
        (cfg->archive_chunk_tokens % Q4_FA_TOKENS_PER_PAGE) != 0u) {
        return Q4_HKV_ERR_INVALID_ARG;
    }
    if (cfg->kv_bytes_per_tok_layer == 0u) return Q4_HKV_ERR_INVALID_ARG;

    /* Budget the true FP32 transient footprint allocated by q4_hkv_zra_begin_layer()
     * (4096 B/tok K+V + optional 512 B/tok idx_k_buf) so AUTO/LAYERWISE never disagree
     * with begin_layer()! Respect larger caller kv_bytes_per_tok_layer if explicitly set. */
    uint64_t actual_transient_b = 0ULL;
    int trc = zra_compute_transient_bytes(cfg->prefill_tokens, cfg->track_idx_k,
                                          NULL, NULL, &actual_transient_b);
    if (trc != Q4_HKV_OK) return trc;

    uint64_t cfg_layer_b = 0ULL;
    if (!hkv_mul_u64((uint64_t)cfg->prefill_tokens, (uint64_t)cfg->kv_bytes_per_tok_layer, &cfg_layer_b)) {
        return Q4_HKV_ERR_OVERFLOW;
    }
    const uint64_t single_layer_b = (cfg_layer_b > actual_transient_b) ? cfg_layer_b : actual_transient_b;
    uint64_t multi_layer_b = 0ULL;
    if (!hkv_mul_u64(single_layer_b, (uint64_t)cfg->n_qsa_layers, &multi_layer_b)) {
        return Q4_HKV_ERR_OVERFLOW;
    }

    const uint32_t cold_toks = (cfg->prefill_tokens > cfg->hot_window)
                             ? (cfg->prefill_tokens - cfg->hot_window) : 0u;
    const uint32_t hot_toks  = cfg->prefill_tokens - cold_toks;
    const uint32_t cold_pages = (cold_toks > 0u)
                              ? ((cold_toks + Q4_FA_TOKENS_PER_PAGE - 1u) / Q4_FA_TOKENS_PER_PAGE)
                              : 0u;

    uint64_t total_cold_pages = 0ULL;
    uint64_t archived_bytes   = 0ULL;
    if (!hkv_mul_u64((uint64_t)cold_pages, (uint64_t)cfg->n_qsa_layers, &total_cold_pages) ||
        !hkv_mul_u64(total_cold_pages, (uint64_t)Q4_FA_PAGE_BYTES, &archived_bytes)) {
        return Q4_HKV_ERR_OVERFLOW;
    }

    /* Exact O(T^2) streaming chunked prefill L4 read amplification baseline */
    uint64_t stream_pages_per_layer = 0ULL;
    const uint32_t n_chunks = (cfg->prefill_tokens + cfg->q_chunk - 1u) / cfg->q_chunk;
    for (uint32_t c = 0u; c < n_chunks; ++c) {
        const uint64_t prefix = (uint64_t)c * (uint64_t)cfg->q_chunk;
        if (prefix > (uint64_t)cfg->hot_window) {
            const uint64_t cold_seen = prefix - (uint64_t)cfg->hot_window;
            const uint64_t cp = (cold_seen + (uint64_t)Q4_FA_TOKENS_PER_PAGE - 1ULL)
                              / (uint64_t)Q4_FA_TOKENS_PER_PAGE;
            if (!hkv_add_u64(stream_pages_per_layer, cp, &stream_pages_per_layer)) {
                return Q4_HKV_ERR_OVERFLOW;
            }
        }
    }
    uint64_t stream_pages_all = 0ULL;
    uint64_t stream_read_bytes = 0ULL;
    if (!hkv_mul_u64(stream_pages_per_layer, (uint64_t)cfg->n_qsa_layers, &stream_pages_all) ||
        !hkv_mul_u64(stream_pages_all, (uint64_t)Q4_FA_PAGE_BYTES, &stream_read_bytes)) {
        return Q4_HKV_ERR_OVERFLOW;
    }

    const bool fits_budget = (cfg->ram_budget_bytes == 0ULL) ||
                             (single_layer_b <= cfg->ram_budget_bytes);

    q4_hkv_prefill_mode_t eff_mode = Q4_HKV_PREFILL_MODE_STREAMING;
    if (cfg->mode == Q4_HKV_PREFILL_MODE_LAYERWISE) {
        /* PR #47 non-empty cache validation guard: fresh layerwise requires empty cache! */
        if (cfg->existing_cached_tokens > 0u) return Q4_HKV_ERR_STATE;
        if (!fits_budget) return Q4_HKV_ERR_BUDGET;
        eff_mode = Q4_HKV_PREFILL_MODE_LAYERWISE;
    } else if (cfg->mode == Q4_HKV_PREFILL_MODE_STREAMING) {
        eff_mode = Q4_HKV_PREFILL_MODE_STREAMING;
    } else {
        /* AUTO: use zero-read-amp layerwise whenever cache is fresh and single-layer
         * transient KV fits the RAM budget (falls back to streaming on dirty cache or 1M/8GB). */
        if (cfg->existing_cached_tokens == 0u && fits_budget) {
            eff_mode = Q4_HKV_PREFILL_MODE_LAYERWISE;
        } else {
            eff_mode = Q4_HKV_PREFILL_MODE_STREAMING;
        }
    }

    out_plan->effective_mode                   = eff_mode;
    out_plan->n_qsa_layers                     = cfg->n_qsa_layers;
    out_plan->prefill_tokens                   = cfg->prefill_tokens;
    out_plan->q_chunk                          = cfg->q_chunk;
    out_plan->archive_chunk_tokens             = cfg->archive_chunk_tokens;
    out_plan->hot_window                       = cfg->hot_window;
    out_plan->cold_tokens_per_layer            = cold_toks;
    out_plan->cold_pages_per_layer             = cold_pages;
    out_plan->hot_tokens_per_layer             = hot_toks;
    out_plan->single_layer_transient_bytes     = single_layer_b;
    out_plan->multilayer_kv_bytes              = multi_layer_b;
    out_plan->archived_l4_bytes                = archived_bytes;
    out_plan->streaming_baseline_l4_read_bytes = stream_read_bytes;
    out_plan->effective_l4_read_bytes          = (eff_mode == Q4_HKV_PREFILL_MODE_LAYERWISE)
                                               ? 0ULL : stream_read_bytes;
    out_plan->streaming_read_amp_factor        = (archived_bytes > 0ULL)
                                               ? ((double)stream_read_bytes / (double)archived_bytes)
                                               : 0.0;
    const uint64_t saved_b = (multi_layer_b > single_layer_b) ? (multi_layer_b - single_layer_b) : 0ULL;
    out_plan->ram_saved_vs_multilayer_gib      = (double)saved_b / (1024.0 * 1024.0 * 1024.0);
    out_plan->within_ram_budget                = (eff_mode == Q4_HKV_PREFILL_MODE_STREAMING) || fits_budget;
    return Q4_HKV_OK;
}

typedef struct zra_archive_scratch_s {
    float            k_page[Q4_FA_TOKENS_PER_PAGE * Q4_HKV_THINK_KV_FLOATS];
    float            v_page[Q4_FA_TOKENS_PER_PAGE * Q4_HKV_THINK_KV_FLOATS];
    q4_fa_ufs_page_t packed_page;
    uint8_t          aead_rec[Q4_HKV_ZRA_AEAD_REC_BYTES];
} zra_archive_scratch_t;

struct q4_hkv_zra_prefill {
    q4_hkv_zra_config_t    cfg;
    q4_hkv_prefill_mode_t  effective_mode;
    q4_kv_aead_session_t  *aead;
    q4_hkv_fdpool_t       *fdpool;
    char                   spill_dir[Q4_HKV_FDPOOL_PATH_MAX];
    q4_hkv_l4_page_sink_fn sink_cb;
    void                  *sink_user;
    uint64_t               next_write_seq;
    uint32_t               active_layer;
    uint32_t               active_filled_tokens;
    bool                   layer_done[Q4_FA_MAX_QSA_LAYERS];
    uint32_t               layer_cold_pages[Q4_FA_MAX_QSA_LAYERS];
    float                 *k_buf;
    float                 *v_buf;
    float                 *idx_k_buf;
    size_t                 transient_kv_alloc_bytes;
    zra_archive_scratch_t *scratch;
    q4_hkv_zra_stats_t     stats;
};

static int zra_layer_file_path(const q4_hkv_zra_prefill_t *ctx,
                               uint32_t qsa_slot,
                               char out_path[Q4_HKV_FDPOOL_PATH_MAX]) {
    if (!ctx || ctx->spill_dir[0] == '\0') return Q4_HKV_ERR_INVALID_ARG;
    int wn = snprintf(out_path, Q4_HKV_FDPOOL_PATH_MAX, "%s/layer_%02u.q4ks",
                      ctx->spill_dir, (unsigned)qsa_slot);
    if (wn <= 0 || (size_t)wn >= Q4_HKV_FDPOOL_PATH_MAX) return Q4_HKV_ERR_INVALID_ARG;
    return Q4_HKV_OK;
}

static void zra_release_transient_buffers(q4_hkv_zra_prefill_t *ctx) {
    if (!ctx) return;
    const size_t kv_bytes = (size_t)ctx->cfg.prefill_tokens *
                            (size_t)Q4_HKV_THINK_KV_FLOATS * sizeof(float);
    const size_t ik_bytes = (size_t)ctx->cfg.prefill_tokens *
                            (size_t)Q4_FA_IDX_DIM * sizeof(float);
    if (ctx->k_buf) {
        q4_kv_aead_secure_zero(ctx->k_buf, kv_bytes);
        free(ctx->k_buf);
        ctx->k_buf = NULL;
    }
    if (ctx->v_buf) {
        q4_kv_aead_secure_zero(ctx->v_buf, kv_bytes);
        free(ctx->v_buf);
        ctx->v_buf = NULL;
    }
    if (ctx->idx_k_buf) {
        q4_kv_aead_secure_zero(ctx->idx_k_buf, ik_bytes);
        free(ctx->idx_k_buf);
        ctx->idx_k_buf = NULL;
    }
    ctx->transient_kv_alloc_bytes         = 0u;
    ctx->active_layer                     = UINT32_MAX;
    ctx->active_filled_tokens             = 0u;
    ctx->stats.active_layer_slot          = UINT32_MAX;
    ctx->stats.current_transient_kv_bytes = 0ULL;
}

q4_hkv_zra_prefill_t *q4_hkv_zra_prefill_create(const q4_hkv_zra_config_t *cfg,
                                                q4_kv_aead_session_t *aead_opt,
                                                q4_hkv_fdpool_t *fdpool_opt,
                                                const char *spill_dir_opt,
                                                q4_hkv_l4_page_sink_fn sink_cb_opt,
                                                void *sink_user_opt) {
    if (!cfg) return NULL;
    q4_hkv_zra_plan_t plan;
    if (q4_hkv_zra_plan_compute(cfg, &plan) != Q4_HKV_OK) return NULL;
    if (plan.effective_mode != Q4_HKV_PREFILL_MODE_LAYERWISE) {
        return NULL;
    }
    if (aead_opt && q4_kv_aead_session_is_shredded(aead_opt)) return NULL;
    if (spill_dir_opt && spill_dir_opt[0] != '\0') {
        if (!fdpool_opt || strlen(spill_dir_opt) >= Q4_HKV_FDPOOL_PATH_MAX - 24u) {
            return NULL;
        }
    }

    q4_hkv_zra_prefill_t *ctx = (q4_hkv_zra_prefill_t *)calloc(1u, sizeof(*ctx));
    if (!ctx) return NULL;
    ctx->scratch = (zra_archive_scratch_t *)calloc(1u, sizeof(*ctx->scratch));
    if (!ctx->scratch) {
        free(ctx);
        return NULL;
    }
    ctx->cfg                     = *cfg;
    ctx->effective_mode          = plan.effective_mode;
    ctx->aead                    = aead_opt;
    ctx->fdpool                  = fdpool_opt;
    ctx->sink_cb                 = sink_cb_opt;
    ctx->sink_user               = sink_user_opt;
    ctx->next_write_seq          = 1ULL;
    ctx->active_layer            = UINT32_MAX;
    ctx->stats.effective_mode    = plan.effective_mode;
    ctx->stats.active_layer_slot = UINT32_MAX;
    if (spill_dir_opt && spill_dir_opt[0] != '\0') {
        const size_t slen = strlen(spill_dir_opt);
        memcpy(ctx->spill_dir, spill_dir_opt, slen + 1u);
    }
    return ctx;
}

void q4_hkv_zra_prefill_destroy(q4_hkv_zra_prefill_t *ctx) {
    if (!ctx) return;
    zra_release_transient_buffers(ctx);
    if (ctx->scratch) {
        q4_kv_aead_secure_zero(ctx->scratch, sizeof(*ctx->scratch));
        free(ctx->scratch);
        ctx->scratch = NULL;
    }
    free(ctx);
}

int q4_hkv_zra_begin_layer(q4_hkv_zra_prefill_t *ctx, uint32_t qsa_slot) {
    if (!ctx || qsa_slot >= ctx->cfg.n_qsa_layers) return Q4_HKV_ERR_INVALID_ARG;
    if (ctx->active_layer != UINT32_MAX || ctx->layer_done[qsa_slot]) {
        return Q4_HKV_ERR_STATE;
    }

    uint64_t kv_bytes        = 0ULL;
    uint64_t ik_bytes        = 0ULL;
    uint64_t total_transient = 0ULL;
    int trc = zra_compute_transient_bytes(ctx->cfg.prefill_tokens, ctx->cfg.track_idx_k,
                                          &kv_bytes, &ik_bytes, &total_transient);
    if (trc != Q4_HKV_OK ||
        !hkv_u64_fits_size(kv_bytes) ||
        !hkv_u64_fits_size(ik_bytes) ||
        !hkv_u64_fits_size(total_transient)) {
        return Q4_HKV_ERR_OVERFLOW;
    }
    if (ctx->cfg.ram_budget_bytes > 0ULL && total_transient > ctx->cfg.ram_budget_bytes) {
        return Q4_HKV_ERR_BUDGET;
    }

    ctx->k_buf = (float *)calloc(1u, (size_t)kv_bytes);
    ctx->v_buf = (float *)calloc(1u, (size_t)kv_bytes);
    if (ctx->cfg.track_idx_k) {
        ctx->idx_k_buf = (float *)calloc(1u, (size_t)ik_bytes);
    }
    if (!ctx->k_buf || !ctx->v_buf || (ctx->cfg.track_idx_k && !ctx->idx_k_buf)) {
        zra_release_transient_buffers(ctx);
        return Q4_HKV_ERR_OOM;
    }

    ctx->transient_kv_alloc_bytes         = (size_t)total_transient;
    ctx->active_layer                     = qsa_slot;
    ctx->active_filled_tokens             = 0u;
    ctx->stats.active_layer_slot          = qsa_slot;
    ctx->stats.current_transient_kv_bytes = total_transient;
    if (total_transient > ctx->stats.peak_transient_kv_bytes) {
        ctx->stats.peak_transient_kv_bytes = total_transient;
    }
    return Q4_HKV_OK;
}

int q4_hkv_zra_append_qchunk(q4_hkv_zra_prefill_t *ctx,
                             uint32_t start_pos,
                             const float *k_post_rope_nx512,
                             const float *v_nx512,
                             const float *idx_k_nx128_opt,
                             uint32_t n_tokens) {
    if (!ctx || ctx->active_layer == UINT32_MAX || !ctx->k_buf || !ctx->v_buf) {
        return Q4_HKV_ERR_STATE;
    }
    if (n_tokens == 0u) return Q4_HKV_OK;
    if (!k_post_rope_nx512 || !v_nx512) return Q4_HKV_ERR_INVALID_ARG;
    if (start_pos != ctx->active_filled_tokens) return Q4_HKV_ERR_INVALID_ARG;
    if ((uint64_t)start_pos + (uint64_t)n_tokens > (uint64_t)ctx->cfg.prefill_tokens) {
        return Q4_HKV_ERR_OVERFLOW;
    }

    const uint64_t kv_cnt = (uint64_t)n_tokens * (uint64_t)Q4_HKV_THINK_KV_FLOATS;
    if (kv_cnt > (uint64_t)UINT32_MAX ||
        hkv_buf_nonfinite(k_post_rope_nx512, (uint32_t)kv_cnt) ||
        hkv_buf_nonfinite(v_nx512, (uint32_t)kv_cnt)) {
        return Q4_HKV_ERR_NONFINITE;
    }
    if (ctx->idx_k_buf && idx_k_nx128_opt) {
        const uint64_t ik_cnt = (uint64_t)n_tokens * (uint64_t)Q4_FA_IDX_DIM;
        if (ik_cnt > (uint64_t)UINT32_MAX ||
            hkv_buf_nonfinite(idx_k_nx128_opt, (uint32_t)ik_cnt)) {
            return Q4_HKV_ERR_NONFINITE;
        }
        memcpy(ctx->idx_k_buf + (size_t)start_pos * (size_t)Q4_FA_IDX_DIM,
               idx_k_nx128_opt,
               (size_t)ik_cnt * sizeof(float));
    }

    memcpy(ctx->k_buf + (size_t)start_pos * (size_t)Q4_HKV_THINK_KV_FLOATS,
           k_post_rope_nx512,
           (size_t)kv_cnt * sizeof(float));
    memcpy(ctx->v_buf + (size_t)start_pos * (size_t)Q4_HKV_THINK_KV_FLOATS,
           v_nx512,
           (size_t)kv_cnt * sizeof(float));

    ctx->active_filled_tokens += n_tokens;
    ctx->stats.tokens_prefilled += (uint64_t)n_tokens;
    return Q4_HKV_OK;
}

int q4_hkv_zra_attend_qchunk_gqa_ex(q4_hkv_zra_prefill_t *ctx,
                                    uint32_t q_start_pos,
                                    const float *q_post_rope_nxqhx256,
                                    uint32_t n_q_tokens,
                                    uint32_t q_heads,
                                    uint32_t kv_heads,
                                    float attn_scale,
                                    float *out_ctx_nxqhx256) {
    if (!ctx || ctx->active_layer == UINT32_MAX || !ctx->k_buf || !ctx->v_buf) {
        return Q4_HKV_ERR_STATE;
    }
    if (q_heads == 0u || kv_heads == 0u || kv_heads > Q4_FA_KV_HEADS ||
        (q_heads % kv_heads) != 0u || (q_heads / kv_heads) > 16u) {
        return Q4_HKV_ERR_INVALID_ARG;
    }
    if (n_q_tokens == 0u) return Q4_HKV_OK;
    if (!q_post_rope_nxqhx256 || !out_ctx_nxqhx256) return Q4_HKV_ERR_INVALID_ARG;
    if (hkv_f32_nonfinite(attn_scale) || attn_scale <= 0.0f) return Q4_HKV_ERR_INVALID_ARG;
    if ((uint64_t)q_start_pos + (uint64_t)n_q_tokens > (uint64_t)ctx->active_filled_tokens) {
        return Q4_HKV_ERR_INVALID_ARG;
    }

    const uint32_t q_per_kv = q_heads / kv_heads; /* Supports 8:1 and HKV #65 high-GQA 16:1 */
    const size_t   q_stride = (size_t)q_heads * (size_t)Q4_FA_HEAD_DIM;

    /* Zero L4 reads: attend strictly over transient in-memory single-layer KV [0..pos] */
    for (uint32_t qi = 0u; qi < n_q_tokens; ++qi) {
        const uint32_t pos = q_start_pos + qi;
        const float *q_tok = q_post_rope_nxqhx256 + (size_t)qi * q_stride;
        float       *o_tok = out_ctx_nxqhx256 + (size_t)qi * q_stride;
        if (hkv_buf_nonfinite(q_tok, (uint32_t)q_stride)) return Q4_HKV_ERR_NONFINITE;

        for (uint32_t qh = 0u; qh < q_heads; ++qh) {
            const uint32_t kvh = qh / q_per_kv;
            const float *qv = q_tok + (size_t)qh * (size_t)Q4_FA_HEAD_DIM;
            float       *ov = o_tok + (size_t)qh * (size_t)Q4_FA_HEAD_DIM;

            double m = -DBL_MAX;
            double l = 0.0;
            double acc[Q4_FA_HEAD_DIM];
            memset(acc, 0, sizeof(acc));

            for (uint32_t t = 0u; t <= pos; ++t) {
                const float *kt = ctx->k_buf + (size_t)t * (size_t)Q4_HKV_THINK_KV_FLOATS +
                                  (size_t)kvh * (size_t)Q4_FA_HEAD_DIM;
                const float *vt = ctx->v_buf + (size_t)t * (size_t)Q4_HKV_THINK_KV_FLOATS +
                                  (size_t)kvh * (size_t)Q4_FA_HEAD_DIM;
                double dot = 0.0;
                for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) {
                    dot += (double)qv[d] * (double)kt[d];
                }
                const double s = dot * (double)attn_scale;
                if (s > m) {
                    const double rescale = (l > 0.0) ? exp(m - s) : 0.0;
                    l = l * rescale + 1.0;
                    for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) {
                        acc[d] = acc[d] * rescale + (double)vt[d];
                    }
                    m = s;
                } else {
                    const double w = exp(s - m);
                    l += w;
                    for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) {
                        acc[d] += w * (double)vt[d];
                    }
                }
            }
            const double inv_l = (l > 0.0) ? (1.0 / l) : 0.0;
            for (uint32_t d = 0u; d < Q4_FA_HEAD_DIM; ++d) {
                ov[d] = (float)(acc[d] * inv_l);
            }
        }
    }

    ctx->stats.q_chunks_attended++;
    return Q4_HKV_OK;
}

int q4_hkv_zra_attend_qchunk_gqa(q4_hkv_zra_prefill_t *ctx,
                                 uint32_t q_start_pos,
                                 const float *q_post_rope_nx16x256,
                                 uint32_t n_q_tokens,
                                 float attn_scale,
                                 float *out_ctx_nx16x256) {
    return q4_hkv_zra_attend_qchunk_gqa_ex(ctx, q_start_pos, q_post_rope_nx16x256,
                                           n_q_tokens, 16u, Q4_FA_KV_HEADS,
                                           attn_scale, out_ctx_nx16x256);
}

int q4_hkv_zra_archive_and_release_layer(q4_hkv_zra_prefill_t *ctx,
                                         float *out_hot_k_opt,
                                         float *out_hot_v_opt,
                                         uint32_t hot_cap_toks,
                                         uint32_t *out_hot_n_toks_opt,
                                         q4_hkv_sbox_index_t *out_sbox_opt) {
    if (!ctx || ctx->active_layer == UINT32_MAX || !ctx->k_buf || !ctx->v_buf || !ctx->scratch) {
        return Q4_HKV_ERR_STATE;
    }

    const uint32_t slot   = ctx->active_layer;
    const uint32_t filled = ctx->active_filled_tokens;
    const uint32_t cold_toks = (filled > ctx->cfg.hot_window)
                             ? (filled - ctx->cfg.hot_window) : 0u;
    const uint32_t hot_toks  = filled - cold_toks;

    if ((out_hot_k_opt || out_hot_v_opt) && hot_cap_toks < hot_toks) {
        return Q4_HKV_ERR_INVALID_ARG;
    }

    char layer_path[Q4_HKV_FDPOOL_PATH_MAX];
    const bool write_to_fdpool = (ctx->fdpool != NULL && ctx->spill_dir[0] != '\0');
    if (write_to_fdpool) {
        int prc = zra_layer_file_path(ctx, slot, layer_path);
        if (prc != Q4_HKV_OK) {
            zra_release_transient_buffers(ctx);
            return prc;
        }
    }

    int rc = Q4_HKV_OK;
    uint32_t pages_archived = 0u;

    /* 1. Copy hot window [cold_toks .. filled - 1] for immediate post-prefill decode */
    if (hot_toks > 0u) {
        const size_t hot_bytes = (size_t)hot_toks * (size_t)Q4_HKV_THINK_KV_FLOATS * sizeof(float);
        if (out_hot_k_opt) {
            memcpy(out_hot_k_opt,
                   ctx->k_buf + (size_t)cold_toks * (size_t)Q4_HKV_THINK_KV_FLOATS,
                   hot_bytes);
        }
        if (out_hot_v_opt) {
            memcpy(out_hot_v_opt,
                   ctx->v_buf + (size_t)cold_toks * (size_t)Q4_HKV_THINK_KV_FLOATS,
                   hot_bytes);
        }
    }
    if (out_hot_n_toks_opt) *out_hot_n_toks_opt = hot_toks;

    /* 2. Sequentially archive cold tokens [0 .. cold_toks - 1] in archive_chunk_tokens strides */
    zra_archive_scratch_t *sc = ctx->scratch;
    const uint32_t stride = ctx->cfg.archive_chunk_tokens;
    for (uint32_t chunk_start = 0u; chunk_start < cold_toks && rc == Q4_HKV_OK; chunk_start += stride) {
        uint32_t chunk_end = chunk_start + stride;
        if (chunk_end > cold_toks) chunk_end = cold_toks;

        for (uint32_t p_start = chunk_start; p_start < chunk_end && rc == Q4_HKV_OK;
             p_start += Q4_FA_TOKENS_PER_PAGE) {
            const uint32_t pid = p_start / Q4_FA_TOKENS_PER_PAGE;
            uint32_t valid = chunk_end - p_start;
            if (valid > Q4_FA_TOKENS_PER_PAGE) valid = Q4_FA_TOKENS_PER_PAGE;

            memset(sc->k_page, 0, sizeof(sc->k_page));
            memset(sc->v_page, 0, sizeof(sc->v_page));
            const size_t copy_bytes = (size_t)valid * (size_t)Q4_HKV_THINK_KV_FLOATS * sizeof(float);
            memcpy(sc->k_page,
                   ctx->k_buf + (size_t)p_start * (size_t)Q4_HKV_THINK_KV_FLOATS,
                   copy_bytes);
            memcpy(sc->v_page,
                   ctx->v_buf + (size_t)p_start * (size_t)Q4_HKV_THINK_KV_FLOATS,
                   copy_bytes);

            const uint64_t wseq = ctx->next_write_seq++;
            int prc = q4_fa_pack_page4k_tq_k4v3((uint16_t)slot, pid, wseq,
                                                sc->k_page, sc->v_page,
                                                (uint16_t)valid, &sc->packed_page);
            if (prc != Q4_FA_OK) {
                rc = (prc == Q4_FA_ERR_NONFINITE) ? Q4_HKV_ERR_NONFINITE : Q4_HKV_ERR_INVALID_ARG;
                break;
            }

            const uint8_t *ct_ptr    = NULL;
            const uint8_t *nonce_ptr = NULL;
            const uint8_t *tag_ptr   = NULL;

            if (ctx->aead) {
                uint8_t *rec_wseq  = sc->aead_rec + 0u;
                uint8_t *rec_nonce = sc->aead_rec + 8u;
                uint8_t *rec_tag   = sc->aead_rec + 8u + Q4_AEAD_NONCE_BYTES;
                uint8_t *rec_ct    = sc->aead_rec + 8u + Q4_AEAD_NONCE_BYTES + Q4_AEAD_TAG_BYTES;
                hkv_wr_le64(rec_wseq, wseq);
                int arc = q4_kv_aead_seal_page4k(ctx->aead,
                                                 (uint16_t)slot, pid, wseq,
                                                 ctx->cfg.generation_id,
                                                 (const uint8_t *)&sc->packed_page,
                                                 rec_nonce, rec_ct, rec_tag);
                if (arc != Q4_AEAD_OK) {
                    rc = Q4_HKV_ERR_CRYPTO;
                    break;
                }
                ct_ptr    = rec_ct;
                nonce_ptr = rec_nonce;
                tag_ptr   = rec_tag;
                ctx->stats.aead_pages_sealed++;
            }

            if (write_to_fdpool) {
                const bool is_last_page = (p_start + valid >= cold_toks);
                if (ctx->aead) {
                    const uint64_t off = (uint64_t)pid * (uint64_t)Q4_HKV_ZRA_AEAD_REC_BYTES;
                    int wrc = q4_hkv_fdpool_pwrite_all(ctx->fdpool, layer_path,
                                                       sc->aead_rec, sizeof(sc->aead_rec),
                                                       off, is_last_page);
                    if (wrc != Q4_HKV_OK) {
                        rc = wrc;
                        break;
                    }
                    ctx->stats.l4_bytes_written += (uint64_t)sizeof(sc->aead_rec);
                } else {
                    const uint64_t off = (uint64_t)pid * (uint64_t)Q4_FA_PAGE_BYTES;
                    int wrc = q4_hkv_fdpool_pwrite_all(ctx->fdpool, layer_path,
                                                       &sc->packed_page, sizeof(sc->packed_page),
                                                       off, is_last_page);
                    if (wrc != Q4_HKV_OK) {
                        rc = wrc;
                        break;
                    }
                    ctx->stats.l4_bytes_written += (uint64_t)Q4_FA_PAGE_BYTES;
                }
            } else {
                ctx->stats.l4_bytes_written += (uint64_t)Q4_FA_PAGE_BYTES;
            }

            if (ctx->sink_cb) {
                int src = ctx->sink_cb(ctx->sink_user, slot, pid,
                                       &sc->packed_page, ct_ptr, nonce_ptr, tag_ptr);
                if (src != 0) {
                    rc = Q4_HKV_ERR_IO;
                    break;
                }
            }
            pages_archived++;
        }
    }

    /* 3. Optional zero-disk-byte cold SBOX index build over archived R=4 indexer blocks */
    if (rc == Q4_HKV_OK && out_sbox_opt) {
        memset(out_sbox_opt, 0, sizeof(*out_sbox_opt));
        if (ctx->idx_k_buf && cold_toks > 0u) {
            const uint32_t n_r4 = (cold_toks + 3u) / 4u;
            const size_t r4_bytes = (size_t)n_r4 * (size_t)Q4_FA_IDX_DIM * sizeof(float);
            float *r4_bk = (float *)calloc(1u, r4_bytes);
            if (!r4_bk) {
                rc = Q4_HKV_ERR_OOM;
            } else {
                for (uint32_t b = 0u; b < n_r4; ++b) {
                    float *dst_b = r4_bk + (size_t)b * (size_t)Q4_FA_IDX_DIM;
                    const uint32_t base_t = b * 4u;
                    const uint32_t rem_t  = cold_toks - base_t;
                    const uint32_t cnt    = (rem_t < 4u) ? rem_t : 4u;
                    const float    inv_c  = 1.0f / (float)cnt;
                    for (uint32_t t = 0u; t < cnt; ++t) {
                        const float *src_t = ctx->idx_k_buf +
                                             (size_t)(base_t + t) * (size_t)Q4_FA_IDX_DIM;
                        for (uint32_t d = 0u; d < Q4_FA_IDX_DIM; ++d) {
                            dst_b[d] += inv_c * src_t[d];
                        }
                    }
                }
                const uint32_t sbox_w = (n_r4 >= 16u) ? 16u : n_r4;
                rc = q4_hkv_sbox_index_build_f32(out_sbox_opt, r4_bk, n_r4, sbox_w);
                q4_kv_aead_secure_zero(r4_bk, r4_bytes);
                free(r4_bk);
            }
        }
    }

    /* 4. Unconditionally secure-zero and free transient single-layer KV RAM immediately! */
    zra_release_transient_buffers(ctx);

    if (rc == Q4_HKV_OK) {
        ctx->layer_done[slot]       = true;
        ctx->layer_cold_pages[slot] = pages_archived;
        ctx->stats.layers_completed++;
        ctx->stats.cold_pages_archived += (uint64_t)pages_archived;
        ctx->stats.hot_tokens_retained += (uint64_t)hot_toks;
    }
    return rc;
}

int q4_hkv_zra_readback_archived_page(q4_hkv_zra_prefill_t *ctx,
                                      uint32_t qsa_slot,
                                      uint32_t page_id,
                                      q4_fa_ufs_page_t *out_page) {
    if (!ctx || !out_page || qsa_slot >= ctx->cfg.n_qsa_layers) {
        return Q4_HKV_ERR_INVALID_ARG;
    }
    if (!ctx->layer_done[qsa_slot] || page_id >= ctx->layer_cold_pages[qsa_slot]) {
        return Q4_HKV_ERR_NOT_FOUND;
    }
    if (!ctx->fdpool || ctx->spill_dir[0] == '\0') {
        return Q4_HKV_ERR_STATE;
    }

    char layer_path[Q4_HKV_FDPOOL_PATH_MAX];
    int prc = zra_layer_file_path(ctx, qsa_slot, layer_path);
    if (prc != Q4_HKV_OK) return prc;

    if (ctx->aead) {
        uint8_t rec[Q4_HKV_ZRA_AEAD_REC_BYTES];
        const uint64_t off = (uint64_t)page_id * (uint64_t)Q4_HKV_ZRA_AEAD_REC_BYTES;
        int rrc = q4_hkv_fdpool_pread_all(ctx->fdpool, layer_path, rec, sizeof(rec), off);
        if (rrc != Q4_HKV_OK) return rrc;
        ctx->stats.post_prefill_readback_bytes += (uint64_t)sizeof(rec);

        const uint64_t wseq      = hkv_rd_le64(rec + 0u);
        const uint8_t *rec_nonce = rec + 8u;
        const uint8_t *rec_tag   = rec + 8u + Q4_AEAD_NONCE_BYTES;
        const uint8_t *rec_ct    = rec + 8u + Q4_AEAD_NONCE_BYTES + Q4_AEAD_TAG_BYTES;
        int arc = q4_kv_aead_open_page4k(ctx->aead,
                                         (uint16_t)qsa_slot, page_id, wseq,
                                         ctx->cfg.generation_id,
                                         rec_nonce, rec_ct, rec_tag,
                                         (uint8_t *)out_page);
        if (arc != Q4_AEAD_OK) {
            memset(out_page, 0, sizeof(*out_page));
            return Q4_HKV_ERR_CRYPTO;
        }
    } else {
        const uint64_t off = (uint64_t)page_id * (uint64_t)Q4_FA_PAGE_BYTES;
        int rrc = q4_hkv_fdpool_pread_all(ctx->fdpool, layer_path,
                                          out_page, sizeof(*out_page), off);
        if (rrc != Q4_HKV_OK) return rrc;
        ctx->stats.post_prefill_readback_bytes += (uint64_t)Q4_FA_PAGE_BYTES;
    }

    if (q4_fa_validate_page4k(out_page, (uint16_t)qsa_slot, page_id) != Q4_FA_OK) {
        memset(out_page, 0, sizeof(*out_page));
        return Q4_HKV_ERR_CORRUPT;
    }
    return Q4_HKV_OK;
}

void q4_hkv_zra_get_stats(const q4_hkv_zra_prefill_t *ctx,
                          q4_hkv_zra_stats_t *out_stats) {
    if (!out_stats) return;
    memset(out_stats, 0, sizeof(*out_stats));
    if (!ctx) return;
    *out_stats = ctx->stats;
}
