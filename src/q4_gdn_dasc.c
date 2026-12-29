/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * q4_gdn_dasc.c - Clean-room DASC (arXiv:2608.30386v3) + FP32-Scale S=c*U
 *                 (arXiv:2612.29580v1) + q8_0 Cold .q4state Compaction
 */
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64

#include "q4_gdn_dasc.h"
#include "q4_format.h"

#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__) && !defined(Q4_NO_ASM)
#include <arm_neon.h>
#endif

#ifndef O_NOFOLLOW
#define O_NOFOLLOW 0
#endif
#ifndef O_CLOEXEC
#define O_CLOEXEC 0
#endif
#ifndef O_NONBLOCK
#define O_NONBLOCK 0
#endif

_Static_assert(sizeof(off_t) >= 8, "q4_gdn_dasc.c requires 64-bit off_t for >2 GiB .q4rm seeks");

typedef struct q4_dasc_hdr {
    uint32_t magic;                   /* Q4_DASC_MAGIC ("Q4DS") */
    uint16_t version;                 /* Q4_DASC_VERSION (1) */
    uint8_t  codec;                   /* q4_dasc_codec_t */
    uint8_t  flags;                   /* Reserved (0) */
    uint32_t n_layers;                /* GDN layers */
    uint32_t n_heads;                 /* Value heads per layer */
    uint32_t head_dim;                /* Head state dim D (state = D*D floats) */
    uint32_t kept_heads;              /* fp16_heads + q8_heads */
    uint32_t fp16_heads;              /* Count of Q4_DASC_TIER_FP16_CU heads */
    uint32_t q8_heads;                /* Count of Q4_DASC_TIER_Q8_0_CU heads */
    uint32_t recommended_suffix_toks; /* Replay suffix tokens for pruned heads */
    uint32_t reserved0;
    uint64_t payload_bytes;           /* Bytes following the 64-byte header */
    uint32_t payload_crc32;           /* IEEE CRC32 over payload[0..payload_bytes) */
    uint32_t header_crc32;            /* IEEE CRC32 over bytes [0..52) */
    uint32_t reserved1[2];
} q4_dasc_hdr_t;

_Static_assert(sizeof(q4_dasc_hdr_t) == Q4_DASC_HDR_BYTES, "q4_dasc_hdr_t must be exactly 64 bytes");

/* Thread-safe table-free bitwise IEEE 802.3 CRC32 (zero static mutable LUTs!) */
static uint32_t dasc_crc32(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; i++) {
        crc ^= (uint32_t)p[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = (uint32_t)-(int32_t)(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

/* Portable IEEE-754 binary32 <-> binary16 (round-to-nearest-even, zero UB, NaN/Inf -> 0). */
static inline uint16_t dasc_f32_to_f16(float x) {
    if (!isfinite(x)) return 0u;
    uint32_t bits = 0u;
    memcpy(&bits, &x, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t  exp  = (int32_t)((bits >> 23) & 0xFFu) - 127;
    const uint32_t mant = bits & 0x007FFFFFu;

    if (exp > 15) {
        /* Clamp to max finite FP16 (65504.0f) rather than producing +-Inf */
        return (uint16_t)(sign | 0x7BFFu);
    }
    if (exp >= -14) {
        uint32_t h_exp = (uint32_t)(exp + 15);
        uint32_t round_bit = mant & 0x00001FFFu;
        uint32_t h_mant = mant >> 13;
        if (round_bit > 0x00001000u || (round_bit == 0x00001000u && (h_mant & 1u))) {
            h_mant++;
            if (h_mant == 0x0400u) {
                h_mant = 0u;
                h_exp++;
                if (h_exp >= 31u) return (uint16_t)(sign | 0x7BFFu);
            }
        }
        return (uint16_t)(sign | (h_exp << 10) | h_mant);
    }
    if (exp >= -24) {
        /* Subnormal FP16 */
        uint32_t full_m = 0x00800000u | mant;
        uint32_t shift  = (uint32_t)(-14 - exp) + 13u; /* in [14..24] */
        uint32_t half   = 1u << (shift - 1u);
        uint32_t rem    = full_m & ((1u << shift) - 1u);
        uint32_t h_mant = full_m >> shift;
        if (rem > half || (rem == half && (h_mant & 1u))) {
            h_mant++;
        }
        return (uint16_t)(sign | h_mant);
    }
    return (uint16_t)sign;
}

static inline float dasc_f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    const uint32_t exp  = (uint32_t)((h >> 10) & 0x1Fu);
    const uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t out_bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out_bits = sign;
        } else {
            /* Subnormal FP16 -> normal FP32 */
            uint32_t m = mant;
            int32_t  e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                e--;
            }
            m &= 0x03FFu;
            out_bits = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        /* Sanitize any corrupt Inf/NaN FP16 payload to 0.0f */
        out_bits = 0u;
    } else {
        out_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    memcpy(&f, &out_bits, sizeof(f));
    return f;
}

static inline float dasc_softplus(float x) {
    if (!isfinite(x)) return 0.69314718f; /* ln(2) */
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

static inline float dasc_safe_q8_scale(float amax) {
    if (!(amax > 0.0f) || !isfinite(amax)) return 0.0f;
    double s_d = (double)amax / 127.0;
    float s = (float)s_d;
    if (!isfinite(s) || !(s > 0.0f)) return 0.0f;
    if ((double)s * 127.0 > (double)FLT_MAX) {
        s = nextafterf(s, 0.0f);
    }
    return s;
}

void q4_dasc_cfg_default(q4_dasc_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->codec               = Q4_DASC_CODEC_Q8_0;
    cfg->suffix_refresh_toks = 64u;
    cfg->safety_gamma        = 4.0f;
    cfg->max_prune_tau       = 0.0f;
    cfg->long_tau_thresh     = 512.0f;
    cfg->min_keep_frac       = 0.45f;
    cfg->min_heads_per_layer = 2u;
    cfg->strict_no_prune     = false;
}

typedef struct dasc_sort_item {
    float    tau;
    uint32_t idx;
} dasc_sort_item_t;

static int cmp_dasc_sort_item(const void *a, const void *b) {
    const dasc_sort_item_t *ia = (const dasc_sort_item_t *)a;
    const dasc_sort_item_t *ib = (const dasc_sort_item_t *)b;
    if (ia->tau < ib->tau) return -1;
    if (ia->tau > ib->tau) return 1;
    return (ia->idx < ib->idx) ? -1 : ((ia->idx > ib->idx) ? 1 : 0);
}

int q4_dasc_profile_from_weights(const float *ssm_a,
                                 const float *dt_bias,
                                 bool is_prenegated_a,
                                 uint32_t n_layers,
                                 uint32_t n_heads,
                                 uint32_t head_dim,
                                 const q4_dasc_cfg_t *cfg_in,
                                 q4_dasc_profile_t *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!ssm_a || n_layers == 0u || n_layers > Q4_DASC_MAX_LAYERS ||
        n_heads == 0u || n_heads > Q4_DASC_MAX_HEADS ||
        head_dim == 0u || head_dim > 512u || (head_dim % 4u) != 0u) {
        return -1;
    }
    const uint32_t total = n_layers * n_heads;
    if (total == 0u || total > Q4_DASC_MAX_TOTAL_HEADS) return -1;

    q4_dasc_cfg_t cfg;
    if (cfg_in) cfg = *cfg_in;
    else        q4_dasc_cfg_default(&cfg);

    if (cfg.codec != Q4_DASC_CODEC_Q8_0 &&
        cfg.codec != Q4_DASC_CODEC_FP16_CU &&
        cfg.codec != Q4_DASC_CODEC_HYBRID_CU_Q8) {
        return -1;
    }
    if (!isfinite(cfg.safety_gamma) || cfg.safety_gamma <= 0.0f) cfg.safety_gamma = 4.0f;
    if (!isfinite(cfg.min_keep_frac) || cfg.min_keep_frac <= 0.0f) cfg.min_keep_frac = 0.45f;
    if (cfg.min_keep_frac > 1.0f) cfg.min_keep_frac = 1.0f;
    if (!isfinite(cfg.long_tau_thresh) || cfg.long_tau_thresh <= 0.0f) cfg.long_tau_thresh = 512.0f;

    out->n_layers    = n_layers;
    out->n_heads     = n_heads;
    out->head_dim    = head_dim;
    out->total_heads = total;

    dasc_sort_item_t *order = (dasc_sort_item_t *)malloc((size_t)total * sizeof(dasc_sort_item_t));
    if (!order) return -1;

    float tau_max = 0.0f;
    for (uint32_t i = 0u; i < total; i++) {
        float a_mag = 0.0f;
        const float a_raw = ssm_a[i];
        if (isfinite(a_raw)) {
            if (is_prenegated_a) {
                /* Q4_TID_SSM_A stores pre-negated -exp(A_log) <= 0 */
                a_mag = (a_raw < 0.0f) ? (-a_raw) : fabsf(a_raw);
            } else {
                float cl = a_raw;
                if (cl > 20.0f) cl = 20.0f;
                if (cl < -20.0f) cl = -20.0f;
                a_mag = expf(cl);
            }
        }
        const float dt0 = dt_bias ? dasc_softplus(dt_bias[i]) : 0.69314718f;
        const float rate = a_mag * dt0;
        float tau = 1.0e9f;
        if (isfinite(rate) && rate > 1.0e-9f) {
            tau = 1.0f / rate;
            if (!isfinite(tau) || tau > 1.0e9f) tau = 1.0e9f;
        }
        out->tau_toks[i] = tau;
        if (tau < 1.0e9f && tau > tau_max) tau_max = tau;
        order[i].tau = tau;
        order[i].idx = i;
    }

    qsort(order, total, sizeof(order[0]), cmp_dasc_sort_item);
    out->tau_p50 = order[total / 2u].tau;
    out->tau_max = tau_max;

    /* Determine effective prune cutoff tau_cut */
    float prune_tau = 0.0f;
    if (!cfg.strict_no_prune) {
        if (cfg.suffix_refresh_toks > 0u) {
            prune_tau = (float)cfg.suffix_refresh_toks / cfg.safety_gamma;
        }
        if (cfg.max_prune_tau > 0.0f && isfinite(cfg.max_prune_tau)) {
            if (prune_tau <= 0.0f || cfg.max_prune_tau < prune_tau) {
                prune_tau = cfg.max_prune_tau;
            }
        }
    }
    out->effective_prune_tau = prune_tau;

    /* Start with all heads kept in their codec-appropriate tier */
    uint32_t layer_kept[Q4_DASC_MAX_LAYERS];
    for (uint32_t l = 0u; l < n_layers; l++) layer_kept[l] = n_heads;

    for (uint32_t i = 0u; i < total; i++) {
        uint8_t tier = (uint8_t)Q4_DASC_TIER_Q8_0_CU;
        if (cfg.codec == Q4_DASC_CODEC_FP16_CU) {
            tier = (uint8_t)Q4_DASC_TIER_FP16_CU;
        } else if (cfg.codec == Q4_DASC_CODEC_HYBRID_CU_Q8) {
            tier = (out->tau_toks[i] >= cfg.long_tau_thresh)
                 ? (uint8_t)Q4_DASC_TIER_FP16_CU
                 : (uint8_t)Q4_DASC_TIER_Q8_0_CU;
        }
        out->head_tier[i] = tier;
    }

    /* Prune shortest-horizon heads while respecting global and per-layer safety floors */
    uint32_t min_keep_global = (uint32_t)ceil((double)total * (double)cfg.min_keep_frac);
    if (min_keep_global == 0u) min_keep_global = 1u;
    if (min_keep_global > total) min_keep_global = total;
    uint32_t min_per_layer = cfg.min_heads_per_layer;
    if (min_per_layer > n_heads) min_per_layer = n_heads;

    uint32_t kept = total;
    float max_pruned_tau = 0.0f;
    if (!cfg.strict_no_prune && prune_tau > 0.0f) {
        for (uint32_t k = 0u; k < total; k++) {
            if (kept <= min_keep_global) break;
            if (order[k].tau >= prune_tau) break;
            const uint32_t hidx = order[k].idx;
            const uint32_t li   = hidx / n_heads;
            if (layer_kept[li] <= min_per_layer) continue;
            out->head_tier[hidx] = (uint8_t)Q4_DASC_TIER_PRUNED;
            layer_kept[li]--;
            kept--;
            if (order[k].tau > max_pruned_tau) max_pruned_tau = order[k].tau;
        }
    }
    free(order);

    uint32_t n_fp16 = 0u, n_q8 = 0u, n_pruned = 0u;
    for (uint32_t i = 0u; i < total; i++) {
        if (out->head_tier[i] == (uint8_t)Q4_DASC_TIER_FP16_CU) n_fp16++;
        else if (out->head_tier[i] == (uint8_t)Q4_DASC_TIER_Q8_0_CU) n_q8++;
        else n_pruned++;
    }
    out->kept_heads   = n_fp16 + n_q8;
    out->fp16_heads   = n_fp16;
    out->q8_heads     = n_q8;
    out->pruned_heads = n_pruned;
    if (n_pruned > 0u) {
        double need = ceil((double)max_pruned_tau * (double)cfg.safety_gamma);
        if (need < 1.0) need = 1.0;
        if (need > 4096.0) need = 4096.0;
        out->recommended_suffix_toks = (uint32_t)need;
    } else {
        out->recommended_suffix_toks = 0u;
    }
    out->valid = true;
    return 0;
}

static int dasc_pread_exact(int fd, void *buf, size_t n, uint64_t off) {
    uint8_t *dst = (uint8_t *)buf;
    size_t done = 0u;
    while (done < n) {
        ssize_t r = pread(fd, dst + done, n - done, (off_t)(off + (uint64_t)done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

int q4_dasc_profile_from_q4rm_file(const char *q4rm_path,
                                   const q4_dasc_cfg_t *cfg,
                                   q4_dasc_profile_t *out) {
    if (!q4rm_path || !q4rm_path[0] || !out) return -1;
    memset(out, 0, sizeof(*out));

    int fd = open(q4rm_path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < (off_t)sizeof(q4_rm_header_t)) {
        close(fd);
        return -1;
    }
    const uint64_t fbytes = (uint64_t)st.st_size;

    q4_rm_header_t hdr;
    if (dasc_pread_exact(fd, &hdr, sizeof(hdr), 0ULL) != 0 ||
        hdr.magic != Q4_MAGIC_RM ||
        hdr.tensor_dir_off == 0ULL ||
        hdr.tensor_count == 0ULL ||
        hdr.tensor_count > 65536ULL ||
        hdr.n_layers == 0u || hdr.n_layers > 128u) {
        (void)q4_fadvise_dontneed(fd, 0ULL, 0ULL);
        close(fd);
        return -1;
    }
    const uint64_t dir_bytes = hdr.tensor_count * (uint64_t)sizeof(q4_tensor_desc_t);
    if (hdr.tensor_dir_off > fbytes || dir_bytes > fbytes - hdr.tensor_dir_off) {
        (void)q4_fadvise_dontneed(fd, 0ULL, 0ULL);
        close(fd);
        return -1;
    }

    q4_tensor_desc_t *tdir = (q4_tensor_desc_t *)malloc((size_t)dir_bytes);
    if (!tdir) {
        (void)q4_fadvise_dontneed(fd, 0ULL, 0ULL);
        close(fd);
        return -1;
    }
    if (dasc_pread_exact(fd, tdir, (size_t)dir_bytes, hdr.tensor_dir_off) != 0) {
        free(tdir);
        (void)q4_fadvise_dontneed(fd, 0ULL, 0ULL);
        close(fd);
        return -1;
    }

    /* Map each trunk layer containing Q4_TID_SSM_A to dense GDN index 0..gdn_layers-1
     * in strictly ascending layer_id order regardless of tdir entry ordering. */
    bool     layer_has_ssm_a[128];
    int32_t  gdn_idx_of_layer[128];
    uint32_t gdn_layers = 0u;
    uint32_t n_heads    = 0u;
    for (uint32_t i = 0u; i < 128u; i++) {
        layer_has_ssm_a[i]  = false;
        gdn_idx_of_layer[i] = -1;
    }

    for (uint64_t ti = 0ULL; ti < hdr.tensor_count; ti++) {
        const q4_tensor_desc_t *td = &tdir[ti];
        if (td->tensor_id != (uint16_t)Q4_TID_SSM_A) continue;
        if (td->layer_id >= 128u) continue;
        if (td->qtype != (uint16_t)Q4_QT_F32) continue;
        const uint32_t h = td->dims[0];
        if (h == 0u || h > Q4_DASC_MAX_HEADS) continue;
        const uint64_t vb = (uint64_t)h * (uint64_t)sizeof(float);
        if (td->byte_size < vb || td->file_offset > fbytes || vb > fbytes - td->file_offset) {
            free(tdir);
            (void)q4_fadvise_dontneed(fd, 0ULL, 0ULL);
            close(fd);
            return -1;
        }
        if (n_heads == 0u) n_heads = h;
        else if (n_heads != h) {
            free(tdir);
            (void)q4_fadvise_dontneed(fd, 0ULL, 0ULL);
            close(fd);
            return -1;
        }
        layer_has_ssm_a[td->layer_id] = true;
    }

    for (uint32_t l = 0u; l < 128u; l++) {
        if (!layer_has_ssm_a[l]) continue;
        if (gdn_layers >= Q4_DASC_MAX_LAYERS) {
            free(tdir);
            (void)q4_fadvise_dontneed(fd, 0ULL, 0ULL);
            close(fd);
            return -1;
        }
        gdn_idx_of_layer[l] = (int32_t)gdn_layers++;
    }

    if (gdn_layers == 0u || n_heads == 0u) {
        free(tdir);
        (void)q4_fadvise_dontneed(fd, 0ULL, 0ULL);
        close(fd);
        return -1;
    }

    const size_t tot = (size_t)gdn_layers * (size_t)n_heads;
    float *ssm_a   = (float *)calloc(tot, sizeof(float));
    float *dt_bias = (float *)calloc(tot, sizeof(float));
    if (!ssm_a || !dt_bias) {
        free(ssm_a);
        free(dt_bias);
        free(tdir);
        (void)q4_fadvise_dontneed(fd, 0ULL, 0ULL);
        close(fd);
        return -1;
    }

    bool layer_loaded[Q4_DASC_MAX_LAYERS];
    memset(layer_loaded, 0, sizeof(layer_loaded));
    bool has_any_dt = false;
    const uint64_t vec_bytes = (uint64_t)n_heads * (uint64_t)sizeof(float);
    for (uint64_t ti = 0ULL; ti < hdr.tensor_count; ti++) {
        const q4_tensor_desc_t *td = &tdir[ti];
        if (td->layer_id >= 128u) continue;
        int32_t gi = gdn_idx_of_layer[td->layer_id];
        if (gi < 0 || td->qtype != (uint16_t)Q4_QT_F32) continue;
        if (td->tensor_id != (uint16_t)Q4_TID_SSM_A &&
            td->tensor_id != (uint16_t)Q4_TID_SSM_DT_BIAS) {
            continue;
        }
        if (td->byte_size < vec_bytes || td->file_offset > fbytes ||
            vec_bytes > fbytes - td->file_offset) {
            free(ssm_a); free(dt_bias); free(tdir);
            (void)q4_fadvise_dontneed(fd, 0ULL, 0ULL);
            close(fd);
            return -1;
        }
        if (td->tensor_id == (uint16_t)Q4_TID_SSM_A) {
            if (dasc_pread_exact(fd, ssm_a + (size_t)gi * n_heads, (size_t)vec_bytes, td->file_offset) != 0) {
                free(ssm_a); free(dt_bias); free(tdir);
                (void)q4_fadvise_dontneed(fd, 0ULL, 0ULL);
                close(fd);
                return -1;
            }
            layer_loaded[gi] = true;
        } else if (td->tensor_id == (uint16_t)Q4_TID_SSM_DT_BIAS) {
            if (dasc_pread_exact(fd, dt_bias + (size_t)gi * n_heads, (size_t)vec_bytes, td->file_offset) != 0) {
                free(ssm_a); free(dt_bias); free(tdir);
                (void)q4_fadvise_dontneed(fd, 0ULL, 0ULL);
                close(fd);
                return -1;
            }
            has_any_dt = true;
        }
    }

    for (uint32_t gi = 0u; gi < gdn_layers; gi++) {
        if (!layer_loaded[gi]) {
            free(ssm_a); free(dt_bias); free(tdir);
            (void)q4_fadvise_dontneed(fd, 0ULL, 0ULL);
            close(fd);
            return -1;
        }
    }

    /* fitq#131: drop file page-cache pages immediately after metadata/decay read */
    (void)q4_fadvise_dontneed(fd, 0ULL, 0ULL);
    close(fd);
    free(tdir);

    const uint32_t head_dim = (hdr.gdn_head_dim > 0u) ? hdr.gdn_head_dim : Q4_GDN_HEAD_DIM;
    int rc = q4_dasc_profile_from_weights(ssm_a, has_any_dt ? dt_bias : NULL, true,
                                          gdn_layers, n_heads, head_dim, cfg, out);
    free(ssm_a);
    free(dt_bias);
    return rc;
}

static size_t dasc_head_q8_bytes(size_t head_elems) {
    if (head_elems == 0u) return 0u;
    const size_t n_blocks = ((head_elems - 1u) / (size_t)Q4_DASC_Q8_BLOCK_ELEMS) + 1u;
    if (n_blocks > SIZE_MAX / (size_t)Q4_DASC_Q8_BLOCK_BYTES) return 0u;
    return n_blocks * (size_t)Q4_DASC_Q8_BLOCK_BYTES;
}

static size_t dasc_compute_payload_bytes(uint32_t total_heads,
                                         uint32_t fp16_heads,
                                         uint32_t q8_heads,
                                         uint32_t head_dim) {
    if (total_heads == 0u || total_heads > Q4_DASC_MAX_TOTAL_HEADS ||
        head_dim == 0u || head_dim > 512u ||
        fp16_heads > total_heads || q8_heads > total_heads - fp16_heads) {
        return 0u;
    }
    const uint32_t kept = fp16_heads + q8_heads;
    const size_t head_elems = (size_t)head_dim * (size_t)head_dim;
    const size_t fp16_b = head_elems * sizeof(uint16_t);
    const size_t q8_b   = dasc_head_q8_bytes(head_elems);
    if (q8_b == 0u) return 0u;

    /* Layout: tier_map[total_heads] (padded to 4B) + head_scale_c[kept] (F32) + head payloads */
    const size_t map_aligned = (((size_t)total_heads + 3u) & ~(size_t)3u);
    const size_t scales_b    = (size_t)kept * sizeof(float);
    if ((size_t)fp16_heads > SIZE_MAX / fp16_b) return 0u;
    const size_t all_fp16 = (size_t)fp16_heads * fp16_b;
    if ((size_t)q8_heads > SIZE_MAX / q8_b) return 0u;
    const size_t all_q8 = (size_t)q8_heads * q8_b;

    size_t sum = map_aligned;
    if (scales_b > SIZE_MAX - sum) return 0u;
    sum += scales_b;
    if (all_fp16 > SIZE_MAX - sum) return 0u;
    sum += all_fp16;
    if (all_q8 > SIZE_MAX - sum) return 0u;
    sum += all_q8;
    return sum;
}

size_t q4_dasc_packed_bytes(const q4_dasc_profile_t *profile) {
    if (!profile || !profile->valid) return 0u;
    const size_t pay = dasc_compute_payload_bytes(profile->total_heads,
                                                  profile->fp16_heads,
                                                  profile->q8_heads,
                                                  profile->head_dim);
    if (pay == 0u || pay > SIZE_MAX - (size_t)Q4_DASC_HDR_BYTES) return 0u;
    return (size_t)Q4_DASC_HDR_BYTES + pay;
}

bool q4_dasc_is_blob(const uint8_t *src, size_t src_bytes) {
    if (!src || src_bytes < 4u) return false;
    uint32_t magic = 0u;
    memcpy(&magic, src, sizeof(magic));
    return magic == Q4_DASC_MAGIC;
}

int q4_dasc_peek_header(const uint8_t *src, size_t src_bytes, q4_dasc_peek_info_t *out) {
    if (out) memset(out, 0, sizeof(*out));
    if (!src || src_bytes < (size_t)Q4_DASC_HDR_BYTES) return -1;

    q4_dasc_hdr_t hdr;
    memcpy(&hdr, src, sizeof(hdr));
    if (hdr.magic != Q4_DASC_MAGIC || hdr.version != (uint16_t)Q4_DASC_VERSION) return -1;
    if (hdr.flags != 0u || hdr.reserved0 != 0u ||
        hdr.reserved1[0] != 0u || hdr.reserved1[1] != 0u) {
        return -1;
    }
    if (hdr.codec != (uint8_t)Q4_DASC_CODEC_Q8_0 &&
        hdr.codec != (uint8_t)Q4_DASC_CODEC_FP16_CU &&
        hdr.codec != (uint8_t)Q4_DASC_CODEC_HYBRID_CU_Q8) {
        return -1;
    }
    const uint32_t exp_hcrc = dasc_crc32(&hdr, offsetof(q4_dasc_hdr_t, header_crc32));
    if (hdr.header_crc32 != exp_hcrc) return -1;

    if (hdr.n_layers == 0u || hdr.n_layers > Q4_DASC_MAX_LAYERS ||
        hdr.n_heads == 0u || hdr.n_heads > Q4_DASC_MAX_HEADS ||
        hdr.head_dim == 0u || hdr.head_dim > 512u || (hdr.head_dim % 4u) != 0u) {
        return -1;
    }
    const uint32_t total = hdr.n_layers * hdr.n_heads;
    if (hdr.fp16_heads > total || hdr.q8_heads > total - hdr.fp16_heads ||
        hdr.kept_heads != hdr.fp16_heads + hdr.q8_heads) {
        return -1;
    }
    const size_t exp_pay = dasc_compute_payload_bytes(total, hdr.fp16_heads, hdr.q8_heads, hdr.head_dim);
    if (exp_pay == 0u || hdr.payload_bytes != (uint64_t)exp_pay) return -1;
    if (exp_pay > SIZE_MAX - (size_t)Q4_DASC_HDR_BYTES) return -1;
    if (src_bytes != (size_t)Q4_DASC_HDR_BYTES + exp_pay) return -1;

    if (out) {
        out->n_layers                = hdr.n_layers;
        out->n_heads                 = hdr.n_heads;
        out->head_dim                = hdr.head_dim;
        out->kept_heads              = hdr.kept_heads;
        out->fp16_heads              = hdr.fp16_heads;
        out->q8_heads                = hdr.q8_heads;
        out->recommended_suffix_toks = hdr.recommended_suffix_toks;
        out->codec                   = hdr.codec;
        out->raw_fp32_floats         = (uint64_t)total * (uint64_t)hdr.head_dim * (uint64_t)hdr.head_dim;
        out->payload_bytes           = hdr.payload_bytes;
    }
    return 0;
}

static float dasc_compute_head_amax(const float *h_src, size_t n_elems) {
    float amax = 0.0f;
#if defined(__aarch64__) && !defined(Q4_NO_ASM)
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    const float32x4_t vzero   = vdupq_n_f32(0.0f);
    float32x4_t vmax0 = vzero, vmax1 = vzero;
    size_t i = 0u;
    for (; i + 8u <= n_elems; i += 8u) {
        float32x4_t v0 = vld1q_f32(h_src + i);
        float32x4_t v1 = vld1q_f32(h_src + i + 4u);
        uint32x4_t nf0 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v0), exp_mask), exp_mask);
        uint32x4_t nf1 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v1), exp_mask), exp_mask);
        v0 = vbslq_f32(nf0, vzero, v0);
        v1 = vbslq_f32(nf1, vzero, v1);
        vmax0 = vmaxq_f32(vmax0, vabsq_f32(v0));
        vmax1 = vmaxq_f32(vmax1, vabsq_f32(v1));
    }
    amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
    for (; i < n_elems; i++) {
        float v = h_src[i];
        if (isfinite(v)) {
            float av = fabsf(v);
            if (av > amax) amax = av;
        }
    }
#else
    for (size_t i = 0u; i < n_elems; i++) {
        float v = h_src[i];
        if (isfinite(v)) {
            float av = fabsf(v);
            if (av > amax) amax = av;
        }
    }
#endif
    return amax;
}

static void dasc_pack_head_fp16_cu(const float *h_src, size_t n_elems,
                                   float *out_c, uint8_t *dst) {
    const float amax = dasc_compute_head_amax(h_src, n_elems);
    if (!(amax > 0.0f)) {
        *out_c = 0.0f;
        memset(dst, 0, n_elems * sizeof(uint16_t));
        return;
    }
    /* Factorize S = c * U with U in [-1.0, 1.0] (or scaled cleanly into normal FP16 range
     * [-16384.0, 16384.0] to maximize precision and avoid FP16 subnormals for tiny states!) */
    const double target_u_max = 16384.0;
    float c = (float)((double)amax / target_u_max);
    if (!isfinite(c) || !(c > 0.0f)) {
        /* Extreme subnormal amax: fall back to exact c = amax so U in [-1, 1] */
        c = amax;
    }
    if ((double)c * 65504.0 > (double)FLT_MAX) {
        c = (float)((double)FLT_MAX / 65504.0);
    }
    *out_c = c;
    const double inv_c = 1.0 / (double)c;
    for (size_t i = 0u; i < n_elems; i++) {
        float v = isfinite(h_src[i]) ? h_src[i] : 0.0f;
        float u = (float)((double)v * inv_c);
        uint16_t h16 = dasc_f32_to_f16(u);
        memcpy(dst + i * sizeof(uint16_t), &h16, sizeof(h16));
    }
}

static void dasc_unpack_head_fp16_cu(const uint8_t *src, size_t n_elems,
                                     float c_scale, float *dst) {
    if (!isfinite(c_scale) || !(c_scale > 0.0f)) {
        memset(dst, 0, n_elems * sizeof(float));
        return;
    }
    for (size_t i = 0u; i < n_elems; i++) {
        uint16_t h16 = 0u;
        memcpy(&h16, src + i * sizeof(uint16_t), sizeof(h16));
        float u = dasc_f16_to_f32(h16);
        float v = u * c_scale;
        dst[i] = isfinite(v) ? v : 0.0f;
    }
}

static void dasc_pack_head_q8_cu(const float *h_src, size_t n_elems,
                                 float *out_c, uint8_t *dst) {
    const float head_amax = dasc_compute_head_amax(h_src, n_elems);
    const size_t n_blocks = ((n_elems - 1u) / (size_t)Q4_DASC_Q8_BLOCK_ELEMS) + 1u;
    if (!(head_amax > 0.0f)) {
        *out_c = 0.0f;
        memset(dst, 0, n_blocks * (size_t)Q4_DASC_Q8_BLOCK_BYTES);
        return;
    }
    /* Factorize S_h = c_h * U_h (c_h = head_amax in exact FP32), keeping U_h in [-1, 1]
     * so even tiny subnormal-scale heads never suffer 1/scale overflow in FP32! */
    const float c_h = head_amax;
    *out_c = c_h;
    const double inv_c = 1.0 / (double)c_h;

    for (size_t b = 0u; b < n_blocks; b++) {
        const size_t off = b * (size_t)Q4_DASC_Q8_BLOCK_ELEMS;
        const size_t rem = n_elems - off;
        const size_t bn  = (rem >= (size_t)Q4_DASC_Q8_BLOCK_ELEMS) ? (size_t)Q4_DASC_Q8_BLOCK_ELEMS : rem;
        uint8_t *blk = dst + b * (size_t)Q4_DASC_Q8_BLOCK_BYTES;
        int8_t  *qdst = (int8_t *)(blk + 4u);

        float u_tmp[Q4_DASC_Q8_BLOCK_ELEMS];
        float b_amax = 0.0f;
        for (size_t k = 0u; k < bn; k++) {
            float v = isfinite(h_src[off + k]) ? h_src[off + k] : 0.0f;
            float u = (float)((double)v * inv_c);
            if (!isfinite(u)) u = 0.0f;
            u_tmp[k] = u;
            float au = fabsf(u);
            if (au > b_amax) b_amax = au;
        }
        float b_scale = dasc_safe_q8_scale(b_amax);
        if (!(b_scale > 0.0f)) {
            float z = 0.0f;
            memcpy(blk, &z, sizeof(z));
            memset(qdst, 0, Q4_DASC_Q8_BLOCK_ELEMS);
            continue;
        }
        memcpy(blk, &b_scale, sizeof(b_scale));
        const double inv_bs = 1.0 / (double)b_scale;
        for (size_t k = 0u; k < bn; k++) {
            double sc = (double)u_tmp[k] * inv_bs;
            if (sc > 127.0) sc = 127.0;
            else if (sc < -127.0) sc = -127.0;
            qdst[k] = (int8_t)(int)round(sc);
        }
        if (bn < (size_t)Q4_DASC_Q8_BLOCK_ELEMS) {
            memset(qdst + bn, 0, (size_t)Q4_DASC_Q8_BLOCK_ELEMS - bn);
        }
    }
}

static void dasc_unpack_head_q8_cu(const uint8_t *src, size_t n_elems,
                                   float c_scale, float *dst) {
    if (!isfinite(c_scale) || !(c_scale > 0.0f)) {
        memset(dst, 0, n_elems * sizeof(float));
        return;
    }
    const size_t n_blocks = ((n_elems - 1u) / (size_t)Q4_DASC_Q8_BLOCK_ELEMS) + 1u;
    for (size_t b = 0u; b < n_blocks; b++) {
        const size_t off = b * (size_t)Q4_DASC_Q8_BLOCK_ELEMS;
        const size_t rem = n_elems - off;
        const size_t bn  = (rem >= (size_t)Q4_DASC_Q8_BLOCK_ELEMS) ? (size_t)Q4_DASC_Q8_BLOCK_ELEMS : rem;
        const uint8_t *blk = src + b * (size_t)Q4_DASC_Q8_BLOCK_BYTES;
        float b_scale = 0.0f;
        memcpy(&b_scale, blk, sizeof(b_scale));
        if (!isfinite(b_scale) || !(b_scale > 0.0f)) {
            memset(dst + off, 0, bn * sizeof(float));
            continue;
        }
        const double eff_d = (double)c_scale * (double)b_scale;
        const float  eff   = (float)eff_d;
        if (!isfinite(eff) || !(eff > 0.0f)) {
            memset(dst + off, 0, bn * sizeof(float));
            continue;
        }
        const int8_t *qsrc = (const int8_t *)(blk + 4u);
#if defined(__aarch64__) && !defined(Q4_NO_ASM)
        if (bn == (size_t)Q4_DASC_Q8_BLOCK_ELEMS && (double)eff * 128.0 <= (double)FLT_MAX) {
            const float32x4_t vs   = vdupq_n_f32(eff);
            const int8x16_t   vmin = vdupq_n_s8(-127);
            for (size_t g = 0u; g < 64u; g += 16u) {
                int8x16_t q    = vmaxq_s8(vld1q_s8(qsrc + g), vmin);
                int16x8_t lo16 = vmovl_s8(vget_low_s8(q));
                int16x8_t hi16 = vmovl_s8(vget_high_s8(q));
                vst1q_f32(dst + off + g + 0u,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))),  vs));
                vst1q_f32(dst + off + g + 4u,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vs));
                vst1q_f32(dst + off + g + 8u,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))),  vs));
                vst1q_f32(dst + off + g + 12u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vs));
            }
            continue;
        }
#endif
        for (size_t k = 0u; k < bn; k++) {
            int qv = (int)qsrc[k];
            if (qv < -127) qv = -127;
            float v = (float)qv * eff;
            dst[off + k] = isfinite(v) ? v : 0.0f;
        }
    }
}

int q4_dasc_pack_fp32(const float *src_s,
                      size_t n_floats,
                      const q4_dasc_profile_t *profile,
                      uint8_t *dst,
                      size_t dst_cap,
                      size_t *out_bytes,
                      q4_dasc_stats_t *out_stats) {
    if (out_bytes) *out_bytes = 0u;
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!src_s || !profile || !profile->valid || !dst) return -1;

    const size_t head_elems = (size_t)profile->head_dim * (size_t)profile->head_dim;
    const size_t exp_floats = (size_t)profile->total_heads * head_elems;
    if (n_floats != exp_floats || exp_floats == 0u) return -1;

    const size_t need = q4_dasc_packed_bytes(profile);
    if (need == 0u || dst_cap < need) return -1;
    const size_t pay_bytes = need - (size_t)Q4_DASC_HDR_BYTES;

    uint8_t *pay = dst + (size_t)Q4_DASC_HDR_BYTES;
    const size_t map_aligned = (((size_t)profile->total_heads + 3u) & ~(size_t)3u);
    memset(pay, 0, map_aligned);
    memcpy(pay, profile->head_tier, profile->total_heads);

    uint8_t *scales_ptr = pay + map_aligned;
    uint8_t *body_ptr   = scales_ptr + (size_t)profile->kept_heads * sizeof(float);

    const size_t fp16_b = head_elems * sizeof(uint16_t);
    const size_t q8_b   = dasc_head_q8_bytes(head_elems);

    uint32_t kept_idx = 0u;
    uint8_t  codec    = (uint8_t)Q4_DASC_CODEC_Q8_0;
    if (profile->fp16_heads > 0u && profile->q8_heads > 0u) {
        codec = (uint8_t)Q4_DASC_CODEC_HYBRID_CU_Q8;
    } else if (profile->fp16_heads > 0u) {
        codec = (uint8_t)Q4_DASC_CODEC_FP16_CU;
    }

    for (uint32_t hi = 0u; hi < profile->total_heads; hi++) {
        const uint8_t tier = profile->head_tier[hi];
        if (tier == (uint8_t)Q4_DASC_TIER_PRUNED) continue;
        const float *h_src = src_s + (size_t)hi * head_elems;
        float c_scale = 0.0f;
        if (tier == (uint8_t)Q4_DASC_TIER_FP16_CU) {
            dasc_pack_head_fp16_cu(h_src, head_elems, &c_scale, body_ptr);
            body_ptr += fp16_b;
        } else if (tier == (uint8_t)Q4_DASC_TIER_Q8_0_CU) {
            dasc_pack_head_q8_cu(h_src, head_elems, &c_scale, body_ptr);
            body_ptr += q8_b;
        } else {
            return -1;
        }
        memcpy(scales_ptr + (size_t)kept_idx * sizeof(float), &c_scale, sizeof(float));
        kept_idx++;
    }
    if (kept_idx != profile->kept_heads || (size_t)(body_ptr - pay) != pay_bytes) {
        return -1;
    }

    q4_dasc_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic                   = Q4_DASC_MAGIC;
    hdr.version                 = (uint16_t)Q4_DASC_VERSION;
    hdr.codec                   = codec;
    hdr.n_layers                = profile->n_layers;
    hdr.n_heads                 = profile->n_heads;
    hdr.head_dim                = profile->head_dim;
    hdr.kept_heads              = profile->kept_heads;
    hdr.fp16_heads              = profile->fp16_heads;
    hdr.q8_heads                = profile->q8_heads;
    hdr.recommended_suffix_toks = profile->recommended_suffix_toks;
    hdr.payload_bytes           = (uint64_t)pay_bytes;
    hdr.payload_crc32           = dasc_crc32(pay, pay_bytes);
    hdr.header_crc32            = dasc_crc32(&hdr, offsetof(q4_dasc_hdr_t, header_crc32));
    memcpy(dst, &hdr, sizeof(hdr));

    if (out_bytes) *out_bytes = need;
    if (out_stats) {
        const uint64_t raw_b = (uint64_t)n_floats * (uint64_t)sizeof(float);
        out_stats->raw_fp32_bytes          = raw_b;
        out_stats->packed_bytes            = (uint64_t)need;
        out_stats->bytes_saved             = (raw_b > (uint64_t)need) ? (raw_b - (uint64_t)need) : 0ULL;
        out_stats->compression_ratio       = (need > 0u) ? ((double)raw_b / (double)need) : 1.0;
        out_stats->total_heads             = profile->total_heads;
        out_stats->kept_heads              = profile->kept_heads;
        out_stats->fp16_heads              = profile->fp16_heads;
        out_stats->q8_heads                = profile->q8_heads;
        out_stats->pruned_heads            = profile->pruned_heads;
        out_stats->recommended_suffix_toks = profile->recommended_suffix_toks;
        out_stats->codec                   = codec;
    }
    return 0;
}

int q4_dasc_unpack_fp32(const uint8_t *src,
                        size_t src_bytes,
                        float *dst_s,
                        size_t n_floats,
                        q4_dasc_stats_t *out_stats) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!src || !dst_s || n_floats == 0u) return -1;

    q4_dasc_peek_info_t info;
    if (q4_dasc_peek_header(src, src_bytes, &info) != 0) return -1;
    if (info.raw_fp32_floats != (uint64_t)n_floats) return -1;

    q4_dasc_hdr_t hdr;
    memcpy(&hdr, src, sizeof(hdr));
    const uint8_t *pay = src + (size_t)Q4_DASC_HDR_BYTES;
    const size_t pay_bytes = (size_t)info.payload_bytes;

    /* Fail-closed payload CRC32 check BEFORE mutating dst_s! */
    if (dasc_crc32(pay, pay_bytes) != hdr.payload_crc32) return -1;

    const uint32_t total = info.n_layers * info.n_heads;
    const size_t map_aligned = (((size_t)total + 3u) & ~(size_t)3u);
    const uint8_t *tier_map  = pay;

    /* Validate tier_map counts match header BEFORE writing dst_s */
    uint32_t c_fp16 = 0u, c_q8 = 0u;
    for (uint32_t hi = 0u; hi < total; hi++) {
        if (tier_map[hi] == (uint8_t)Q4_DASC_TIER_FP16_CU) c_fp16++;
        else if (tier_map[hi] == (uint8_t)Q4_DASC_TIER_Q8_0_CU) c_q8++;
        else if (tier_map[hi] != (uint8_t)Q4_DASC_TIER_PRUNED) return -1;
    }
    if (c_fp16 != info.fp16_heads || c_q8 != info.q8_heads) return -1;

    const uint8_t *scales_ptr = pay + map_aligned;
    const uint8_t *body_ptr   = scales_ptr + (size_t)info.kept_heads * sizeof(float);
    const size_t head_elems   = (size_t)info.head_dim * (size_t)info.head_dim;
    const size_t fp16_b       = head_elems * sizeof(uint16_t);
    const size_t q8_b         = dasc_head_q8_bytes(head_elems);

    uint32_t kept_idx = 0u;
    for (uint32_t hi = 0u; hi < total; hi++) {
        float *h_dst = dst_s + (size_t)hi * head_elems;
        const uint8_t tier = tier_map[hi];
        if (tier == (uint8_t)Q4_DASC_TIER_PRUNED) {
            memset(h_dst, 0, head_elems * sizeof(float));
            continue;
        }
        float c_scale = 0.0f;
        memcpy(&c_scale, scales_ptr + (size_t)kept_idx * sizeof(float), sizeof(float));
        kept_idx++;
        if (tier == (uint8_t)Q4_DASC_TIER_FP16_CU) {
            dasc_unpack_head_fp16_cu(body_ptr, head_elems, c_scale, h_dst);
            body_ptr += fp16_b;
        } else {
            dasc_unpack_head_q8_cu(body_ptr, head_elems, c_scale, h_dst);
            body_ptr += q8_b;
        }
    }

    if (out_stats) {
        const uint64_t raw_b = (uint64_t)n_floats * (uint64_t)sizeof(float);
        out_stats->raw_fp32_bytes          = raw_b;
        out_stats->packed_bytes            = (uint64_t)src_bytes;
        out_stats->bytes_saved             = (raw_b > (uint64_t)src_bytes) ? (raw_b - (uint64_t)src_bytes) : 0ULL;
        out_stats->compression_ratio       = (src_bytes > 0u) ? ((double)raw_b / (double)src_bytes) : 1.0;
        out_stats->total_heads             = total;
        out_stats->kept_heads              = info.kept_heads;
        out_stats->fp16_heads              = info.fp16_heads;
        out_stats->q8_heads                = info.q8_heads;
        out_stats->pruned_heads            = total - info.kept_heads;
        out_stats->recommended_suffix_toks = info.recommended_suffix_toks;
        out_stats->codec                   = info.codec;
    }
    return 0;
}

void q4_dasc_cu_apply_decay_step(float *c_inout,
                                 uint16_t *u_fp16,
                                 size_t n_elems,
                                 float g_decay) {
    if (!c_inout || !isfinite(*c_inout) || !isfinite(g_decay) || g_decay < 0.0f) return;
    /* Algorithm 1 (arXiv:2612.29580): absorb scalar decay g in exact FP32 into c!
     * For slow-decay heads (g = 0.99996), U is NOT touched at all -> ZERO ULP stall!
     * Let wide FP32 c carry exponential decay down to FLT_MIN (~1.17e-38) rather than
     * pushing dynamic range down into narrow FP16 U (which underflows below 2^-24). */
    float c_new = (*c_inout) * g_decay;
    if (!isfinite(c_new) || c_new <= 0.0f) {
        *c_inout = 0.0f;
        if (u_fp16 && n_elems > 0u) memset(u_fp16, 0, n_elems * sizeof(uint16_t));
        return;
    }
    /* Optional FP16-preserving upward renormalization ONLY when max(|U|) has shrunk
     * near FP16 subnormal range (< 1/256) while FP32 c_new has headroom above FLT_MIN:
     * rescale c /= scale, U *= scale so U stays well-conditioned in normal FP16. */
    if (u_fp16 && n_elems > 0u && c_new >= 256.0f * FLT_MIN) {
        float u_amax = 0.0f;
        for (size_t i = 0u; i < n_elems; i++) {
            float au = fabsf(dasc_f16_to_f32(u_fp16[i]));
            if (au > u_amax) u_amax = au;
        }
        if (u_amax > 0.0f && u_amax < (1.0f / 256.0f)) {
            float scale = 256.0f;
            if (u_amax * scale > 16384.0f) scale = 16384.0f / u_amax;
            if (scale > 1.0f && (c_new / scale) >= FLT_MIN) {
                c_new /= scale;
                for (size_t i = 0u; i < n_elems; i++) {
                    float u = dasc_f16_to_f32(u_fp16[i]) * scale;
                    u_fp16[i] = dasc_f32_to_f16(u);
                }
            }
        }
    }
    *c_inout = c_new;
}

int q4_dasc_compact_prefix_state(q4_prefix_state_t *st,
                                 const q4_dasc_profile_t *profile,
                                 q4_dasc_stats_t *out_stats) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!st || !profile || !profile->valid) return -1;
    if (st->gdn_state_dtype != Q4_GDN_STATE_DTYPE_FP32 ||
        !st->gdn_s_data || st->gdn_s_bytes == 0ULL) {
        return 0;
    }
    if ((st->gdn_s_bytes % (uint64_t)sizeof(float)) != 0ULL) return -1;
    const size_t n_floats = (size_t)(st->gdn_s_bytes / (uint64_t)sizeof(float));
    const size_t need = q4_dasc_packed_bytes(profile);
    if (need == 0u || (uint64_t)need >= st->gdn_s_bytes) return -1;

    uint8_t *buf = (uint8_t *)malloc(need);
    if (!buf) return -1;
    size_t written = 0u;
    if (q4_dasc_pack_fp32((const float *)(const void *)st->gdn_s_data,
                          n_floats, profile, buf, need, &written, out_stats) != 0) {
        free(buf);
        return -1;
    }
    free(st->gdn_s_data);
    st->gdn_s_data      = buf;
    st->gdn_s_bytes     = (uint64_t)written;
    st->gdn_state_dtype = Q4_GDN_STATE_DTYPE_DASC;
    return 0;
}

int q4_dasc_expand_prefix_state(q4_prefix_state_t *st,
                                q4_dasc_stats_t *out_stats) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!st) return -1;
    if (st->gdn_state_dtype == Q4_GDN_STATE_DTYPE_FP32) return 0;
    if (st->gdn_state_dtype != Q4_GDN_STATE_DTYPE_DASC ||
        !st->gdn_s_data || !q4_dasc_is_blob(st->gdn_s_data, (size_t)st->gdn_s_bytes)) {
        return -1;
    }
    q4_dasc_peek_info_t info;
    if (q4_dasc_peek_header(st->gdn_s_data, (size_t)st->gdn_s_bytes, &info) != 0) return -1;
    if (info.raw_fp32_floats == 0ULL || info.raw_fp32_floats > (uint64_t)(SIZE_MAX / sizeof(float))) {
        return -1;
    }
    const size_t n_floats = (size_t)info.raw_fp32_floats;
    const size_t fp32_b   = n_floats * sizeof(float);
    uint8_t *buf = (uint8_t *)malloc(fp32_b);
    if (!buf) return -1;
    if (q4_dasc_unpack_fp32(st->gdn_s_data, (size_t)st->gdn_s_bytes,
                            (float *)(void *)buf, n_floats, out_stats) != 0) {
        free(buf);
        return -1;
    }
    free(st->gdn_s_data);
    st->gdn_s_data      = buf;
    st->gdn_s_bytes     = (uint64_t)fp32_b;
    st->gdn_state_dtype = Q4_GDN_STATE_DTYPE_FP32;
    return 0;
}
