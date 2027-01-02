/* SPDX-License-Identifier: Apache-2.0 */
/* spec_draft.c - Full on-NPU / host-ref speculative drafters:
 *   1. Dec 7 2026 MTP (blk.40):
 *        - eh_proj [4096, 2048] column split (cols [0:2048] emb, [2048:4096] hid)
 *          OR pre-split EH_PROJ_E / EH_PROJ_H tensors
 *        - Flat 8192-dim nextn.hnorm default + per-stream 4x2048 toggle
 *          (Q4_MODEL_FLAG_MTP_HNORM_PER_STR | Q4_STEP_FLAG_MTP_HNORM_STREAM)
 *        - Full QSA (slot 10) + MoE (256 Q4_K experts) + nextn.hc_head + shared lm_head
 *   2. RadixArk DFlash2:
 *        - fc [10240, 2048] + hidden_norm -> 5-layer KV sliding ring (kRing=2064, W=2048)
 *        - 8-token bidirectional block forward (1 anchor + 7 masks)
 *        - Exact 2-sided GroupedDynamicCausalConv (K=2, G=16, groups=128, dyn_stride=512)
 *        - Full NeoX RoPE-128 (1M-safe Cody-Waite double modular reduction!)
 *        - Post-lm_head top-16 rank-256 CandidateSelector sequential Markov walk
 *          (supports both mapped codebooks and 0-RAM O_DIRECT host_row_fn callbacks!)
 */
#include "q4_dsp_internal.h"
#include "q4_act_l1d.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#ifdef __hexagon__
#include <hexagon_types.h>
#include <hexagon_protos.h>
#endif

/* Gate A.4 (v4.1): Additive ET_N/2=64 column-interleaved W_gate|W_up flags
 * (100% backward-compatible with shipped v4.0.0 / v8 non-interleaved .q4d packs;
 * bit 8 of q4_dflash2_header_t.flags & bit 12 of q4_tensor_desc_t.flags are free). */
#ifndef Q4_DF_FLAG_GATE_UP_INTERLEAVED_64
#define Q4_DF_FLAG_GATE_UP_INTERLEAVED_64   (1u << 8)
#endif
#ifndef Q4_TFLAG_GATE_UP_INTERLEAVED_64
#define Q4_TFLAG_GATE_UP_INTERLEAVED_64     (1u << 12)
#endif
/* Opt-in cmd->arg[7] bit 3: shrink DFlash2 block size B = ndraft + 1 when 1 <= ndraft < 7
 * (default OFF preserves 0-ULP bit-exact B=8 bidirectional block attention). */
#ifndef Q4_DF2_ARG7_SHRINK_B
#define Q4_DF2_ARG7_SHRINK_B                (1ULL << 3)
#endif

static inline uint32_t df_block_size_for_ndraft(uint32_t ndraft, int shrink_b) {
    if (shrink_b && ndraft >= 1u && ndraft < Q4_DF_MAX_DRAFT) {
        return ndraft + 1u;
    }
    return (ndraft <= Q4_DF_MAX_DRAFT) ? Q4_DF_BLOCK_SIZE : (ndraft + 1u);
}

/* Zero-copy view for 128B-aligned ROW_MAJOR FP32 DFlash2 weight vectors (norms / conv bases);
 * falls back to q4_tensor_load_f32(tv, dst, n_elems) for BF16/F16/quantized/unaligned/short tensors. */
static inline const float *df_load_or_view_f32(const q4_tensor_view_t *tv,
                                               float *dst, uint32_t n_elems) {
    if (tv && tv->data && tv->desc &&
        tv->qtype == Q4_QT_F32 &&
        tv->layout_mode == Q4_LAYOUT_ROW_MAJOR &&
        ((uintptr_t)tv->data & 127u) == 0u) {
        const q4_tensor_desc_t *d = tv->desc;
        uint64_t total = (d->dims[0] > 0u) ? (uint64_t)d->dims[0] : 1ULL;
        for (uint32_t i = 1u; i < d->n_dims && i < 4u; i++) {
            if (d->dims[i] > 0u) total *= (uint64_t)d->dims[i];
        }
        if (total >= (uint64_t)n_elems) {
            return (const float *)tv->data;
        }
    }
    q4_tensor_load_f32(tv, dst, n_elems);
    return dst;
}

static inline int df_is_gate_up_interleaved_64(const q4_engine_ctx_t *ctx,
                                               const q4_tensor_view_t *w_gate,
                                               uint32_t inter) {
    if (!w_gate || !w_gate->data || inter == 0u || (inter & 63u) != 0u) return 0;
    if (w_gate->n_rows != 2u * inter || w_gate->k_cols != Q4_HIDDEN_SIZE) return 0;
    const int hdr_flag = (ctx && ctx->df_hdr &&
                          (ctx->df_hdr->flags & Q4_DF_FLAG_GATE_UP_INTERLEAVED_64) != 0u) ? 1 : 0;
    const int t_flag   = ((w_gate->flags & Q4_TFLAG_GATE_UP_INTERLEAVED_64) != 0u) ? 1 : 0;
    return (hdr_flag || t_flag) ? 1 : 0;
}

#ifdef __hexagon__
static inline void *sp_alloc128(size_t bytes) {
    return memalign(128u, (bytes + 127u) & ~(size_t)127u);
}
#else
static inline void *sp_alloc128(size_t bytes) {
    return malloc(bytes);
}
#endif

static inline float sp_sigmoid(float x) {
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    float e = expf(x);
    return e / (1.0f + e);
}

static inline float sp_silu(float x) {
    return x * sp_sigmoid(x);
}

static int sp_load_embd_row(q4_engine_ctx_t *ctx, uint32_t tok_id, float *dst) {
    const q4_tensor_view_t *te = &ctx->global_t[Q4_TID_TOKEN_EMBD];
    if (te->data) {
        if (tok_id >= te->n_rows) return Q4_ERR_INVALID_ARG;
        return q4_dequant_row_ref(te->qtype, te->layout_mode, te->flags & Q4_QMODE_MASK,
                                  te->scale_exp_bias, te->data, te->plane_off,
                                  tok_id, Q4_HIDDEN_SIZE, dst);
    }
    if (ctx->host_row_fn) {
        return ctx->host_row_fn(ctx->host_row_user, Q4_TID_TOKEN_EMBD, tok_id, dst, Q4_HIDDEN_SIZE);
    }
    return Q4_ERR_NOT_INIT;
}

/* =========================================================================
 * 1. Dec 7 2026 Multi-Token Prediction — MTP (blk.40)
 * ========================================================================= */

static int sp_mtp_step_impl(q4_engine_ctx_t *ctx, const float *R_in, const float *embd_next,
                            uint32_t pos, const int32_t *pos_3d_1tok, uint32_t step_flags,
                            float *R_out, float *x_head_out, float *logits_out, q4_prof_t *prof) {
    if (!ctx || !ctx->ready || !R_in || !embd_next) return Q4_ERR_INVALID_ARG;
    const uint32_t L = Q4_MTP_LAYER_ID;
    const q4_tensor_view_t *w_enorm = &ctx->layer_t[L][Q4_TID_NEXTN_ENORM];
    const q4_tensor_view_t *w_hnorm = &ctx->layer_t[L][Q4_TID_NEXTN_HNORM];
    const q4_tensor_view_t *w_eh    = &ctx->layer_t[L][Q4_TID_NEXTN_EH_PROJ];
    const q4_tensor_view_t *w_ehe   = &ctx->layer_t[L][Q4_TID_NEXTN_EH_PROJ_E];
    const q4_tensor_view_t *w_ehh   = &ctx->layer_t[L][Q4_TID_NEXTN_EH_PROJ_H];
    if (!w_enorm->data || !w_hnorm->data || (!w_eh->data && (!w_ehe->data || !w_ehh->data))) {
        return Q4_ERR_NOT_INIT;
    }

    uint64_t c0 = q4_read_pcycles();
    const float eps     = ctx->rm_hdr ? ctx->rm_hdr->rms_norm_eps : 1e-6f;
    const int   use_ref = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    const int   p1_e    = ((w_enorm->flags & Q4_TFLAG_NORM_PLUS_ONE) ||
                           (ctx->rm_hdr && (ctx->rm_hdr->flags & Q4_MODEL_FLAG_NORM_PLUS_ONE))) ? 1 : 0;
    const int   p1_h    = ((w_hnorm->flags & Q4_TFLAG_NORM_PLUS_ONE) ||
                           (ctx->rm_hdr && (ctx->rm_hdr->flags & Q4_MODEL_FLAG_NORM_PLUS_ONE))) ? 1 : 0;
    const int   per_str = ((step_flags & Q4_STEP_FLAG_MTP_HNORM_STREAM) ||
                           (ctx->rm_hdr && (ctx->rm_hdr->flags & Q4_MODEL_FLAG_MTP_HNORM_PER_STR))) ? 1 : 0;

    float *mtp_arena = (float *)sp_alloc128((8192u + 8192u + 2048u + 2048u) * sizeof(float));
    if (!mtp_arena) return Q4_ERR_INTERNAL;
    float *r_m    = mtp_arena;
    float *h_norm = r_m    + 8192u;
    float *e_norm = h_norm + 8192u;
    float *e2     = e_norm + 2048u;

    const float *enw = (w_enorm->qtype == Q4_QT_F32) ? (const float *)w_enorm->data : NULL;
    const float *hnw = (w_hnorm->qtype == Q4_QT_F32) ? (const float *)w_hnorm->data : NULL;
    float *enw_tmp = NULL, *hnw_tmp = NULL;
    if (!enw) {
        enw_tmp = (float *)malloc(2048u * sizeof(float));
        if (!enw_tmp) {
            free(mtp_arena);
            return Q4_ERR_INTERNAL;
        }
        int lrc = q4_tensor_load_f32(w_enorm, enw_tmp, 2048u);
        if (lrc != Q4_OK) {
            free(enw_tmp);
            free(mtp_arena);
            return lrc;
        }
        enw = enw_tmp;
    }
    if (!hnw) {
        hnw_tmp = (float *)malloc(8192u * sizeof(float));
        if (!hnw_tmp) {
            free(enw_tmp);
            free(mtp_arena);
            return Q4_ERR_INTERNAL;
        }
        int lrc = q4_tensor_load_f32(w_hnorm, hnw_tmp, 8192u);
        if (lrc != Q4_OK) {
            free(hnw_tmp);
            free(enw_tmp);
            free(mtp_arena);
            return lrc;
        }
        hnw = hnw_tmp;
    }

    /* 1. Embedding branch: e_norm = rms_norm(emb, enorm, 2048), e2 = fc_emb @ e_norm */
    q4_rms_norm_f32(e_norm, embd_next, enw, 2048u, eps, p1_e, use_ref);

    /* 2. Hidden branch: flat 8192 RMSNorm (default) OR per-stream 4x2048 RMSNorm */
    if (per_str) {
        q4_grouped_rms_norm_f32(h_norm, R_in, hnw, 4u, 2048u, eps, p1_h, use_ref);
    } else {
        q4_rms_norm_f32(h_norm, R_in, hnw, 8192u, eps, p1_h, use_ref);
    }
    free(enw_tmp);
    free(hnw_tmp);

    if (w_ehe->data && w_ehh->data) {
        q4_linear_f32(ctx, w_ehe, e_norm, 1u, 0u, 2048u, step_flags, e2,  2048u);
        q4_linear_f32(ctx, w_ehh, h_norm, 4u, 0u, 2048u, step_flags, r_m, 2048u);
    } else {
        /* Fused [4096, 2048]: cols [0:2048] = fc_embedding, cols [2048:4096] = fc_hidden */
        q4_linear_col_slice_f32(ctx, w_eh, e_norm, 1u, 0u,    2048u, step_flags, e2,  0);
        q4_linear_col_slice_f32(ctx, w_eh, h_norm, 4u, 2048u, 2048u, step_flags, r_m, 0);
    }
    for (uint32_t c = 0u; c < 4u; c++) {
        float *rc = r_m + (size_t)c * 2048u;
#ifdef __hexagon__
        if (!use_ref) { q4_hvx_vec_add_f32_v81(rc, rc, e2, 2048u); continue; }
#endif
        for (uint32_t d = 0u; d < 2048u; d++) rc[d] += e2[d];
    }

    /* 3. Transformer layer (blk.40 QSA + blk.40 MoE) */
    uint32_t inner_flags = step_flags & ~Q4_STEP_FLAG_VERIFY_NOMUT;
    float inj[4];
    q4_hc_read(ctx, r_m, 1u,
               &ctx->layer_t[L][Q4_TID_HC_ATTN_NORM],
               &ctx->layer_t[L][Q4_TID_HC_ATTN_DOWN_INJECT],
               &ctx->layer_t[L][Q4_TID_HC_ATTN_DOWN],
               &ctx->layer_t[L][Q4_TID_HC_ATTN_INJECT],
               &ctx->layer_t[L][Q4_TID_HC_ATTN_UP],
               inner_flags, ctx->buf_mixed, inj);

    int rc = q4_qsa_layer_forward(ctx, L, ctx->buf_mixed, 1u, pos, pos_3d_1tok,
                                  inner_flags, ctx->buf_out, NULL);
    if (rc != Q4_OK) { free(mtp_arena); return rc; }
    q4_hc_write_ctx(ctx, r_m, ctx->buf_out, inj, 1u, use_ref);

    q4_hc_read(ctx, r_m, 1u,
               &ctx->layer_t[L][Q4_TID_HC_FFN_NORM],
               &ctx->layer_t[L][Q4_TID_HC_FFN_DOWN_INJECT],
               &ctx->layer_t[L][Q4_TID_HC_FFN_DOWN],
               &ctx->layer_t[L][Q4_TID_HC_FFN_INJECT],
               &ctx->layer_t[L][Q4_TID_HC_FFN_UP],
               inner_flags, ctx->buf_mixed, inj);

    rc = q4_moe_layer_forward(ctx, L, ctx->buf_mixed, 1u, inner_flags, ctx->buf_out, NULL);
    if (rc != Q4_OK) { free(mtp_arena); return rc; }
    q4_hc_write_ctx(ctx, r_m, ctx->buf_out, inj, 1u, use_ref);

    memcpy(ctx->buf_r_mtp, r_m, 8192u * sizeof(float));
    if (R_out) memcpy(R_out, r_m, 8192u * sizeof(float));

    /* 4. Final MTP hc_head (no inject!) -> x_head [2048] */
    if (x_head_out || logits_out) {
        float *xh = x_head_out ? x_head_out : ctx->buf_mixed;
        q4_hc_read(ctx, r_m, 1u,
                   &ctx->layer_t[L][Q4_TID_NEXTN_HC_HEAD_NORM],
                   NULL,
                   &ctx->layer_t[L][Q4_TID_NEXTN_HC_HEAD_DOWN],
                   NULL,
                   &ctx->layer_t[L][Q4_TID_NEXTN_HC_HEAD_UP],
                   inner_flags, xh, NULL);
        if (logits_out) {
            rc = q4_engine_lm_head(ctx, xh, 1u, inner_flags, logits_out, NULL, NULL, NULL, NULL);
            if (rc != Q4_OK) { free(mtp_arena); return rc; }
        }
    }

    free(mtp_arena);
    ctx->state->mtp_seq_len = pos + 1u;
    if (prof) prof->mtp_pcycles += q4_read_pcycles() - c0;
    return Q4_OK;
}

int q4_spec_mtp_step_ref(q4_engine_ctx_t *ctx, const float *R_in, const float *embd_next,
                         uint32_t pos, uint32_t step_flags, float *R_out,
                         float *x_head_out, float *logits_out, q4_prof_t *prof) {
    return sp_mtp_step_impl(ctx, R_in, embd_next, pos, NULL, step_flags,
                            R_out, x_head_out, logits_out, prof);
}

/* Wave-8 P0-1: Batched K<=64 MTP (blk.40) catchup — 161.3 GB -> 10.3 GB DDR (14-20x)! */
static int sp_mtp_catchup_batch(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd,
                                const float *R_seq, const uint32_t *toks,
                                const float *embs, int emb_bf16, int emb_f16,
                                const int32_t *pos_3d, q4_prof_t *prof) {
    const uint32_t K = cmd->batch_k;
    const uint32_t L = Q4_MTP_LAYER_ID;
    const q4_tensor_view_t *w_enorm = &ctx->layer_t[L][Q4_TID_NEXTN_ENORM];
    const q4_tensor_view_t *w_hnorm = &ctx->layer_t[L][Q4_TID_NEXTN_HNORM];
    const q4_tensor_view_t *w_eh    = &ctx->layer_t[L][Q4_TID_NEXTN_EH_PROJ];
    const q4_tensor_view_t *w_ehe   = &ctx->layer_t[L][Q4_TID_NEXTN_EH_PROJ_E];
    const q4_tensor_view_t *w_ehh   = &ctx->layer_t[L][Q4_TID_NEXTN_EH_PROJ_H];
    if (!w_enorm->data || !w_hnorm->data || (!w_eh->data && (!w_ehe->data || !w_ehh->data))) {
        return Q4_ERR_NOT_INIT;
    }

    const uint64_t c0 = q4_read_pcycles();
    const uint32_t step_flags  = cmd->flags;
    const uint32_t inner_flags = step_flags & ~Q4_STEP_FLAG_VERIFY_NOMUT;
    const float    eps     = ctx->rm_hdr ? ctx->rm_hdr->rms_norm_eps : 1e-6f;
    const int      use_ref = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    const int      p1_e    = ((w_enorm->flags & Q4_TFLAG_NORM_PLUS_ONE) ||
                              (ctx->rm_hdr && (ctx->rm_hdr->flags & Q4_MODEL_FLAG_NORM_PLUS_ONE))) ? 1 : 0;
    const int      p1_h    = ((w_hnorm->flags & Q4_TFLAG_NORM_PLUS_ONE) ||
                              (ctx->rm_hdr && (ctx->rm_hdr->flags & Q4_MODEL_FLAG_NORM_PLUS_ONE))) ? 1 : 0;
    const int      per_str = ((step_flags & Q4_STEP_FLAG_MTP_HNORM_STREAM) ||
                              (ctx->rm_hdr && (ctx->rm_hdr->flags & Q4_MODEL_FLAG_MTP_HNORM_PER_STR))) ? 1 : 0;

    uint32_t max_cb = (ctx->max_batch_k > 0u && ctx->max_batch_k <= Q4_MAX_BATCH_K)
                    ? ctx->max_batch_k : Q4_MAX_BATCH_K;
    if (max_cb > 64u) max_cb = 64u; /* Arm 28a (B6): buf_hn capped at 2 x 64; keeps MTP arena <= 3 MiB! */
    if (max_cb > K) max_cb = K;

    const uint32_t hn_cap = ctx->buf_hn_cap_k ? ctx->buf_hn_cap_k : 64u;
    const int reuse_hn = (ctx->buf_hn && max_cb <= hn_cap) ? 1 : 0;
    const size_t n_rm_el  = (size_t)max_cb * 8192u;
    const size_t n_hn_el  = reuse_hn ? 0u : ((size_t)max_cb * 8192u);
    const size_t n_en_el  = (size_t)max_cb * 2048u;
    const size_t n_e2_el  = (size_t)max_cb * 2048u;
    const size_t n_inj_el = ((size_t)max_cb * 4u + 31u) & ~(size_t)31u;
    const size_t n_er_el  = 2048u;
    float *arena = (float *)sp_alloc128((n_rm_el + n_hn_el + n_en_el + n_e2_el + n_inj_el + n_er_el) * sizeof(float));
    if (!arena) return Q4_ERR_INTERNAL;
    float *r_m     = arena;
    float *h_norm  = reuse_hn ? ctx->buf_hn : (r_m + n_rm_el);
    float *e_norm  = (reuse_hn ? (r_m + n_rm_el) : (h_norm + n_hn_el));
    float *e2      = e_norm + n_en_el;
    float *inj_buf = e2 + n_e2_el;
    float *emb_row = inj_buf + n_inj_el;

    const float *enw = (w_enorm->qtype == Q4_QT_F32) ? (const float *)w_enorm->data : NULL;
    const float *hnw = (w_hnorm->qtype == Q4_QT_F32) ? (const float *)w_hnorm->data : NULL;
    float *enw_tmp = NULL, *hnw_tmp = NULL;
    if (!enw) {
        enw_tmp = (float *)malloc(2048u * sizeof(float));
        if (!enw_tmp) { free(arena); return Q4_ERR_INTERNAL; }
        int lrc = q4_tensor_load_f32(w_enorm, enw_tmp, 2048u);
        if (lrc != Q4_OK) { free(enw_tmp); free(arena); return lrc; }
        enw = enw_tmp;
    }
    if (!hnw) {
        hnw_tmp = (float *)malloc(8192u * sizeof(float));
        if (!hnw_tmp) { free(enw_tmp); free(arena); return Q4_ERR_INTERNAL; }
        int lrc = q4_tensor_load_f32(w_hnorm, hnw_tmp, 8192u);
        if (lrc != Q4_OK) { free(hnw_tmp); free(enw_tmp); free(arena); return lrc; }
        hnw = hnw_tmp;
    }

    int rc = Q4_OK;
    for (uint32_t t0 = 0u; t0 < K; ) {
        const uint32_t cb = (K - t0 > max_cb) ? max_cb : (K - t0);

        /* 1. Norm embedding & trunk hidden streams for chunk [t0 .. t0+cb) */
        for (uint32_t t = 0u; t < cb; t++) {
            const uint32_t tg = t0 + t;
            const float *et = NULL;
            if (embs) {
                if (emb_f16) {
                    const uint16_t *h16 = (const uint16_t *)(uintptr_t)cmd->embd_in_vaddr + (size_t)tg * 2048u;
                    for (uint32_t d = 0u; d < 2048u; d++) emb_row[d] = q4_f16_to_f32_bits(h16[d]);
                    et = emb_row;
                } else if (emb_bf16) {
                    const uint16_t *b = (const uint16_t *)(uintptr_t)cmd->embd_in_vaddr + (size_t)tg * 2048u;
                    for (uint32_t d = 0u; d < 2048u; d++) emb_row[d] = q4_bf16_to_f32_bits(b[d]);
                    et = emb_row;
                } else {
                    et = embs + (size_t)tg * 2048u;
                }
            } else if (toks) {
                rc = sp_load_embd_row(ctx, toks[tg], emb_row);
                if (rc != Q4_OK) break;
                et = emb_row;
            } else {
                rc = Q4_ERR_INVALID_ARG;
                break;
            }
            q4_rms_norm_f32(e_norm + (size_t)t * 2048u, et, enw, 2048u, eps, p1_e, use_ref);
            const float *rt_in = R_seq + (size_t)tg * 8192u;
            float *ht_out = h_norm + (size_t)t * 8192u;
            if (per_str) {
                q4_grouped_rms_norm_f32(ht_out, rt_in, hnw, 4u, 2048u, eps, p1_h, use_ref);
            } else {
                q4_rms_norm_f32(ht_out, rt_in, hnw, 8192u, eps, p1_h, use_ref);
            }
        }
        if (rc != Q4_OK) break;

        /* 2. Batched eh_proj (e_norm [cb,2048] + h_norm [4*cb,2048] in <=max_cb strips) */
        if (w_ehe->data && w_ehh->data) {
            q4_linear_f32(ctx, w_ehe, e_norm, cb, 0u, 2048u, step_flags, e2, 2048u);
            for (uint32_t s = 0u; s < 4u * cb; ) {
                const uint32_t sc = (4u * cb - s > max_cb) ? max_cb : (4u * cb - s);
                q4_linear_f32(ctx, w_ehh, h_norm + (size_t)s * 2048u, sc, 0u, 2048u,
                              step_flags, r_m + (size_t)s * 2048u, 2048u);
                s += sc;
            }
        } else {
            q4_linear_col_slice_f32(ctx, w_eh, e_norm, cb, 0u, 2048u, step_flags, e2, 0);
            for (uint32_t s = 0u; s < 4u * cb; ) {
                const uint32_t sc = (4u * cb - s > max_cb) ? max_cb : (4u * cb - s);
                q4_linear_col_slice_f32(ctx, w_eh, h_norm + (size_t)s * 2048u, sc, 2048u, 2048u,
                                        step_flags, r_m + (size_t)s * 2048u, 0);
                s += sc;
            }
        }
        for (uint32_t t = 0u; t < cb; t++) {
            const float *e2t = e2 + (size_t)t * 2048u;
            for (uint32_t c = 0u; c < 4u; c++) {
                float *rc_p = r_m + ((size_t)t * 4u + c) * 2048u;
#ifdef __hexagon__
                if (!use_ref) { q4_hvx_vec_add_f32_v81(rc_p, rc_p, e2t, 2048u); continue; }
#endif
                for (uint32_t d = 0u; d < 2048u; d++) rc_p[d] += e2t[d];
            }
        }

        /* 3. Batched blk.40 QSA + MoE (reuses full batch_k<=64 HMX + FITQ k4 paths!) */
        q4_hc_read(ctx, r_m, cb,
                   &ctx->layer_t[L][Q4_TID_HC_ATTN_NORM],
                   &ctx->layer_t[L][Q4_TID_HC_ATTN_DOWN_INJECT],
                   &ctx->layer_t[L][Q4_TID_HC_ATTN_DOWN],
                   &ctx->layer_t[L][Q4_TID_HC_ATTN_INJECT],
                   &ctx->layer_t[L][Q4_TID_HC_ATTN_UP],
                   inner_flags, ctx->buf_mixed, inj_buf);

        rc = q4_qsa_layer_forward(ctx, L, ctx->buf_mixed, cb, cmd->pos_start + t0,
                                  pos_3d ? (pos_3d + (size_t)t0 * 3u) : NULL,
                                  inner_flags, ctx->buf_out, NULL);
        if (rc != Q4_OK) break;

        q4_hc_write_read_fused_ex(ctx, r_m, cb, ctx->buf_out, inj_buf,
                                  &ctx->layer_t[L][Q4_TID_HC_FFN_NORM],
                                  &ctx->layer_t[L][Q4_TID_HC_FFN_DOWN_INJECT],
                                  &ctx->layer_t[L][Q4_TID_HC_FFN_DOWN],
                                  &ctx->layer_t[L][Q4_TID_HC_FFN_INJECT],
                                  &ctx->layer_t[L][Q4_TID_HC_FFN_UP],
                                  NULL, 0u, inner_flags, ctx->buf_mixed, inj_buf);

        rc = q4_moe_layer_forward(ctx, L, ctx->buf_mixed, cb, inner_flags, ctx->buf_out, NULL);
        if (rc != Q4_OK) break;
        q4_hc_write_ctx(ctx, r_m, ctx->buf_out, inj_buf, cb, use_ref);

        ctx->state->mtp_seq_len = cmd->pos_start + t0 + cb;
        if (t0 + cb == K) {
            memcpy(ctx->buf_r_mtp, r_m + (size_t)(cb - 1u) * 8192u, 8192u * sizeof(float));
        }
        t0 += cb;
    }

    free(enw_tmp);
    free(hnw_tmp);
    free(arena);
    if (prof) prof->mtp_pcycles += q4_read_pcycles() - c0;
    return rc;
}

int q4_spec_mtp_catchup(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) {
    if (!ctx || !ctx->ready || !cmd) return Q4_ERR_NOT_INIT;
    const uint32_t K = cmd->batch_k;
    if (K == 0u) return Q4_OK;
    const float *R_seq = cmd->aux_vaddr
                       ? (const float *)(uintptr_t)cmd->aux_vaddr
                       : (const float *)(uintptr_t)ctx->state->r_trunk_save_vaddr;
    if (!R_seq) return Q4_ERR_INVALID_ARG;

    const uint32_t *toks = cmd->tokens_vaddr ? (const uint32_t *)(uintptr_t)cmd->tokens_vaddr : NULL;
    const uint32_t emb_mask = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_EMBD_OVERRIDE;
    const float    *embs = ((cmd->flags & emb_mask) && cmd->embd_in_vaddr)
                         ? (const float *)(uintptr_t)cmd->embd_in_vaddr : NULL;
    const int emb_bf16   = ((cmd->arg[7] & 1ULL) != 0ULL);
    const int emb_f16    = (((cmd->flags & Q4_STEP_FLAG_EMBD_OVERRIDE) != 0u) &&
                            ((cmd->arg[7] & 4ULL) != 0ULL));
    const int32_t *pos_3d = ((cmd->mrope_mode || (cmd->flags & Q4_STEP_FLAG_MROPE_3D)) &&
                             cmd->pos_3d_vaddr)
                          ? (const int32_t *)(uintptr_t)cmd->pos_3d_vaddr : NULL;

    if (K > 1u) {
        return sp_mtp_catchup_batch(ctx, cmd, R_seq, toks, embs, emb_bf16, emb_f16,
                                    pos_3d, cpl ? &cpl->prof : NULL);
    }

    float *emb_row = (float *)malloc(Q4_HIDDEN_SIZE * sizeof(float));
    if (!emb_row) return Q4_ERR_INTERNAL;
    const float *et = NULL;
    if (embs) {
        if (emb_f16) {
            const uint16_t *h16 = (const uint16_t *)(uintptr_t)cmd->embd_in_vaddr;
            for (uint32_t d = 0u; d < 2048u; d++) emb_row[d] = q4_f16_to_f32_bits(h16[d]);
            et = emb_row;
        } else if (emb_bf16) {
            const uint16_t *b = (const uint16_t *)(uintptr_t)cmd->embd_in_vaddr;
            for (uint32_t d = 0u; d < 2048u; d++) emb_row[d] = q4_bf16_to_f32_bits(b[d]);
            et = emb_row;
        } else {
            et = embs;
        }
    } else if (toks) {
        int rc = sp_load_embd_row(ctx, toks[0], emb_row);
        if (rc != Q4_OK) { free(emb_row); return rc; }
        et = emb_row;
    } else {
        free(emb_row);
        return Q4_ERR_INVALID_ARG;
    }
    int rc = sp_mtp_step_impl(ctx, R_seq, et, cmd->pos_start, pos_3d,
                              cmd->flags, NULL, NULL, NULL, cpl ? &cpl->prof : NULL);
    free(emb_row);
    return rc;
}

int q4_spec_mtp_draft(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) {
    if (!ctx || !ctx->ready || !cmd) return Q4_ERR_NOT_INIT;
    uint32_t steps = cmd->draft_steps ? cmd->draft_steps : 1u;
    if (steps > 8u) steps = 8u;

    /* aux_vaddr == 0xFFFFFFFFULL chains directly from ctx->buf_r_mtp (MTP-2/3 on live DSP!). */
    const float *r_cur = NULL;
    if (cmd->aux_vaddr == 0xFFFFFFFFULL) {
        r_cur = ctx->buf_r_mtp;
    } else if (cmd->aux_vaddr != 0ULL) {
        r_cur = (const float *)(uintptr_t)cmd->aux_vaddr;
    } else {
        r_cur = (const float *)(uintptr_t)ctx->state->r_trunk_save_vaddr;
    }
    if (!r_cur) return Q4_ERR_INVALID_ARG;

    const uint32_t V = ctx->global_t[Q4_TID_OUTPUT_LM_HEAD].n_rows;
    uint32_t *out_toks = cmd->out_tokens_vaddr ? (uint32_t *)(uintptr_t)cmd->out_tokens_vaddr : NULL;
    float *hidden_out  = cmd->hidden_out_vaddr ? (float *)(uintptr_t)cmd->hidden_out_vaddr : NULL;
    float *logits_out  = cmd->logits_out_vaddr ? (float *)(uintptr_t)cmd->logits_out_vaddr : NULL;
    float *logits_tmp  = NULL;
    if (!logits_out && V > 0u) {
        logits_tmp = (float *)malloc((size_t)V * sizeof(float));
        if (!logits_tmp) return Q4_ERR_INTERNAL;
    }

    float *ex_buf = (float *)malloc(2u * Q4_HIDDEN_SIZE * sizeof(float));
    if (!ex_buf) { free(logits_tmp); return Q4_ERR_INTERNAL; }
    float *emb_row = ex_buf;
    float *x_head  = ex_buf + Q4_HIDDEN_SIZE;
    uint32_t tok_cur = cmd->anchor_token_id;
    const int emb_bf16 = ((cmd->arg[7] & 1ULL) != 0ULL);
    const int emb_f16  = (((cmd->flags & Q4_STEP_FLAG_EMBD_OVERRIDE) != 0u) &&
                          ((cmd->arg[7] & 4ULL) != 0ULL));
    const uint32_t emb_mask = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_EMBD_OVERRIDE;
    const int32_t *pos_3d = ((cmd->mrope_mode || (cmd->flags & Q4_STEP_FLAG_MROPE_3D)) &&
                             cmd->pos_3d_vaddr)
                          ? (const int32_t *)(uintptr_t)cmd->pos_3d_vaddr : NULL;

    for (uint32_t s = 0u; s < steps; s++) {
        const float *et = emb_row;
        if (s == 0u && (cmd->flags & emb_mask) && cmd->embd_in_vaddr) {
            if (emb_f16) {
                const uint16_t *h16 = (const uint16_t *)(uintptr_t)cmd->embd_in_vaddr;
                for (uint32_t d = 0u; d < 2048u; d++) emb_row[d] = q4_f16_to_f32_bits(h16[d]);
            } else if (emb_bf16) {
                const uint16_t *b = (const uint16_t *)(uintptr_t)cmd->embd_in_vaddr;
                for (uint32_t d = 0u; d < 2048u; d++) emb_row[d] = q4_bf16_to_f32_bits(b[d]);
            } else {
                et = (const float *)(uintptr_t)cmd->embd_in_vaddr;
            }
        } else {
            int rc = sp_load_embd_row(ctx, tok_cur, emb_row);
            if (rc != Q4_OK) { free(ex_buf); free(logits_tmp); return rc; }
        }
        float *l_dst = logits_out ? (logits_out + (size_t)s * V) : logits_tmp;
        float *h_dst = hidden_out ? (hidden_out + (size_t)s * 2048u) : x_head;
        /* sp_mtp_step_impl writes post-MoE residual to ctx->buf_r_mtp after reading r_cur. */
        int rc = sp_mtp_step_impl(ctx, r_cur, et, cmd->pos_start + s,
                                  pos_3d ? (pos_3d + (size_t)s * 3u) : NULL, cmd->flags,
                                  NULL, h_dst,
                                  (cmd->accel_mask & Q4_ACCEL_GPU_LM_HEAD) ? NULL : l_dst,
                                  cpl ? &cpl->prof : NULL);
        if (rc != Q4_OK) { free(ex_buf); free(logits_tmp); return rc; }

        if (!(cmd->accel_mask & Q4_ACCEL_GPU_LM_HEAD) && l_dst && V > 0u) {
            float bv = -FLT_MAX;
            uint32_t bi = 0u;
            for (uint32_t v = 0u; v < V; v++) {
                if (l_dst[v] > bv) { bv = l_dst[v]; bi = v; }
            }
            tok_cur = bi;
            if (out_toks) out_toks[s] = bi;
        }
        r_cur = ctx->buf_r_mtp;
    }

    if ((cmd->flags & Q4_STEP_FLAG_SAVE_R_TRUNK) && ctx->state->r_trunk_save_vaddr != 0ULL) {
        void *dst = (void *)(uintptr_t)ctx->state->r_trunk_save_vaddr;
        memcpy(dst, ctx->buf_r_mtp, 8192u * sizeof(float));
        q4_dcache_clean(dst, 8192u * sizeof(float));
    }

    if (cpl) {
        cpl->n_out = steps;
        cpl->out_val[3] = tok_cur;
    }
    free(ex_buf);
    free(logits_tmp);
    return Q4_OK;
}

/* =========================================================================
 * 2. RadixArk DFlash2 Parallel Block-Diffusion Drafter
 * ========================================================================= */

static inline const q4_tensor_view_t *df_glob(const q4_engine_ctx_t *ctx, uint32_t tid) {
    return &ctx->df_global_t[tid - 100u];
}

static inline const q4_tensor_view_t *df_lay(const q4_engine_ctx_t *ctx, uint32_t l, uint32_t tid) {
    return &ctx->df_layer_t[l][tid - 100u];
}

/* Exact 2-sided GroupedDynamicCausalConv (K=2, G=16, groups=128, dyn_stride=512).
 * Zero-pads before row 0 of the 8-token block! */
static void df_conv2(const float *X, const float *dyn, uint32_t dyn_col_off,
                     const float *base_2x2048, const float *res, float *out, uint32_t blk_sz) {
    if (blk_sz == 0u) return; /* B3: safe for arbitrary short blocks L in [0..8] */
    for (uint32_t b = 0u; b < blk_sz; b++) {
        const float *db = dyn + (size_t)b * 512u + dyn_col_off;
        float *ob = out + (size_t)b * 2048u;
        const float *rb = res ? (res + (size_t)b * 2048u) : NULL;
        const float *x0 = X + (size_t)b * 2048u;
        const float *x1 = (b >= 1u) ? (X + (size_t)(b - 1u) * 2048u) : NULL;
        const float *b0 = base_2x2048;
        const float *b1 = base_2x2048 + 2048u;
        const float *d0 = db;
        const float *d1 = db + 128u;
        for (uint32_t c = 0u; c < 2048u; c++) {
            uint32_t g = c >> 4;
            float acc = (b0[c] + d0[g]) * x0[c];
            if (x1) acc += (b1[c] + d1[g]) * x1[c];
            ob[c] = rb ? (rb[c] + acc) : acc;
        }
    }
}

/* Ring layout: [5, 2 (0=K,1=V), ring_cap (def 2064, 8 GB 1040), 2 (kh), 128 (d)] FP16 */
static inline uint16_t *df_ring_ptr(const q4_state_desc_t *st, uint32_t l, uint32_t is_v,
                                    uint32_t slot, uint32_t kh) {
    const uint32_t cap = q4_df_state_ring_cap(st);
    uint64_t idx = ((((uint64_t)l * 2ULL + (uint64_t)is_v) * (uint64_t)cap + (uint64_t)slot)
                    * Q4_DF_HEADS_KV + (uint64_t)kh) * Q4_DF_HEAD_DIM;
    return (uint16_t *)(uintptr_t)st->df_kv_ring_vaddr + idx;
}

typedef struct {
    float       *dst;
    const float *src;
    const float *w;
    uint32_t     n_rows;
    uint32_t     d;
    float        eps;
    int          p1;
    int          use_r;
} df_rmsnorm_job_t;

static void df_rmsnorm_worker(void *arg, uint32_t wid, uint32_t nw) {
    const df_rmsnorm_job_t *j = (const df_rmsnorm_job_t *)arg;
    for (uint32_t b = wid; b < j->n_rows; b += nw) {
        q4_rms_norm_f32(j->dst + (size_t)b * j->d,
                        j->src + (size_t)b * j->d,
                        j->w, j->d, j->eps, j->p1, j->use_r);
    }
}

/* Wave 1K/150 D2b Part 1: Fused df_conv2_finish + residual add into H + next RMSNorm
 * per row b while H[b, 0..2047] (8 KiB) stays hot in L1D! Eliminates 10 pool barriers
 * and 10 [8x2048] DDR round-trips per 5-layer draft step (0-ULP bit-exact!). */
typedef struct {
    const float *X;
    const float *dyn;
    const float *base_w;
    float       *H;
    float       *norm_dst;    /* may alias H for final layer norm */
    const float *lnw;
    uint32_t     dyn_col_off;
    uint32_t     blk_sz;
    float        eps;
    int          p1;
    int          use_r;
} df_conv2_rmsnorm_job_t;

static void df_conv2_rmsnorm_worker(void *arg, uint32_t wid, uint32_t nw) {
    const df_conv2_rmsnorm_job_t *j = (const df_conv2_rmsnorm_job_t *)arg;
    for (uint32_t b = wid; b < j->blk_sz; b += nw) {
        const float *db = j->dyn + (size_t)b * 512u + j->dyn_col_off;
        float       *hb = j->H   + (size_t)b * 2048u;
        const float *x0 = j->X   + (size_t)b * 2048u;
        const float *x1 = (b >= 1u) ? (j->X + (size_t)(b - 1u) * 2048u) : NULL;
#ifdef __hexagon__
        if (!j->use_r) {
            const float *const ptrs[5] = { x0, x1, j->base_w, j->base_w + 2048u, hb };
            q4_hvx_df_conv2_f32_v81(hb, ptrs, db, db + 128u);
        } else
#endif
        {
            const float *b0 = j->base_w;
            const float *b1 = j->base_w + 2048u;
            const float *d0 = db;
            const float *d1 = db + 128u;
            for (uint32_t c = 0u; c < 2048u; c++) {
                uint32_t g = c >> 4;
                float acc = (b0[c] + d0[g]) * x0[c];
                if (x1) acc += (b1[c] + d1[g]) * x1[c];
                hb[c] += acc;
            }
        }
        q4_rms_norm_f32(j->norm_dst + (size_t)b * 2048u, hb, j->lnw, 2048u, j->eps, j->p1, j->use_r);
    }
}

static float *df_ensure_arena(q4_engine_ctx_t *ctx, size_t need_floats);
static inline size_t df_arena_floats_for_b(const q4_engine_ctx_t *ctx, uint32_t blk_sz);

#ifdef __hexagon__
static inline float df_exp2_neg(int8_t bias) {
    if (bias == 0) return 1.0f;
    int32_t e = 127 - (int32_t)bias;
    if (e < 1) e = 1;
    if (e > 254) e = 254;
    uint32_t u = (uint32_t)e << 23;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline int df_ptr_is_ddr(const q4_vtcm_arena_t *vtcm, const void *ptr) {
    if (!vtcm || !vtcm->base || vtcm->usable_size == 0u) return 1;
    const uintptr_t p  = (uintptr_t)ptr;
    const uintptr_t lo = (uintptr_t)vtcm->base;
    const uintptr_t hi = lo + (uintptr_t)vtcm->usable_size;
    return (p < lo || p >= hi) ? 1 : 0;
}

/* Exact mirror of q4_can_tile32_slice() in q4_matmul.c so pre-quantized TILE32 fast
 * paths NEVER invoke q4_linear_t32_prequant_f32(..., X=NULL) when want_t32 would be 0. */
static inline int df_can_tile32_full(const q4_tensor_view_t *w, uint32_t expected_k) {
    if (!w || w->layout_mode != Q4_LAYOUT_HVX_TILE32 || !w->data || expected_k == 0u ||
        w->k_cols != expected_k || expected_k > 12288u) {
        return 0;
    }
    if (((uintptr_t)w->data & 127u) != 0u) return 0;
    if (q4_tile32_bytes(w->qtype, expected_k) == 0u) return 0;
    if (w->qtype == Q4_QT_HVX_Q8_G64 || w->qtype == Q4_QT_HVX_W4_G64) {
        return ((expected_k & 255u) == 0u) ? 1 : 0;
    }
    return ((expected_k & 511u) == 0u) ? 1 : 0;
}

static inline int df_can_t32_w4q8_2048(const q4_tensor_view_t *w, uint32_t expected_rows) {
    if (!w || !w->data || w->layout_mode != Q4_LAYOUT_HVX_TILE32) return 0;
    if (w->k_cols != Q4_HIDDEN_SIZE || w->n_rows < expected_rows) return 0;
    if ((expected_rows & 31u) != 0u || ((uintptr_t)w->data & 127u) != 0u) return 0;
    if (w->scale_exp_bias < 0) return 0;
    if (w->qtype != Q4_QT_HVX_W4_G64 && w->qtype != Q4_QT_HVX_Q8_G64) return 0;
    if (w->fwht_block_size != 0u && w->fwht_block_size != 64u) return 0;
    return 1;
}

static inline int df_fwht_params_match(const q4_tensor_view_t *a, const q4_tensor_view_t *b) {
    if (!a || !b) return 0;
    const uint32_t fm = Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO;
    return (a->fwht_block_size == b->fwht_block_size &&
            a->fwht_seed == b->fwht_seed &&
            (a->flags & fm) == (b->flags & fm)) ? 1 : 0;
}

/* Zero-pad one extra compact L1D slab slot for (B mod 8) in {3, 5, 7} so lockstep
 * k4/k6/k8 kernels execute in 1x weight-read pass instead of 2x (0-ULP bit-exact!). */
static inline void df_act_l1d_pad_tail(uint8_t *act_l1d, uint32_t B) {
    const uint32_t rem = B & 7u;
    if (rem == 3u || rem == 5u || rem == 7u) {
        memset(act_l1d + (size_t)B * Q4_ACT_L1D_G64_K2048_STRIDE, 0,
               Q4_ACT_L1D_G64_K2048_STRIDE);
    }
}

/* Shared 1x-weight-read TILE32 (W4_G64 / Q8_G64, K=2048) 32-row tile evaluator using
 * compact L1D activation slabs (2,304 B/tok) + dots4 in worker_dq (0 large stack!). */
static __attribute__((noinline)) void df_t32_k2048_tile_eval(
    int32_t *dots4,
    const uint8_t *tile,
    const uint8_t *act_l1d,
    uint32_t B,
    int is_w4,
    float inv_sh,
    float *Y,
    uint32_t y_stride,
    uint32_t out_row_off) {
    const uint32_t bias_c = is_w4 ? 15u : 0u;
    const uint32_t xs     = Q4_ACT_L1D_G64_K2048_STRIDE;
    float out_m4[Q4_ACT_L1D_MAX_M * 4u];

    for (uint32_t t0 = 0u; t0 < B; t0 += 8u) {
        const uint32_t bm = (B - t0 > 8u) ? 8u : (B - t0);
        const uint8_t *slab_base = act_l1d + (size_t)t0 * xs;
        for (uint32_t tr = 0u; tr < 32u; tr += 4u) {
            const uint16_t *sr0 = is_w4
                ? (const uint16_t *)(tile + (size_t)16u * 2048u + (size_t)tr * 32u * 2u)
                : (const uint16_t *)(tile + (size_t)32u * 2048u + (size_t)tr * 32u * 2u);
            if (is_w4) {
                const uint8_t *qr0 = tile + (size_t)tr * 1024u;
                if (bm >= 7u) {
                    q4_hvx_dot_t32_w4_2048_2rows_k8_v81(qr0, 1024u, (const int8_t *)slab_base, xs, 1u, dots4);
                    q4_hvx_dot_t32_w4_2048_2rows_k8_v81(qr0 + 2048u, 1024u, (const int8_t *)slab_base, xs, 1u, dots4 + 64u);
                } else if (bm >= 5u) {
                    q4_hvx_dot_t32_w4_2048_2rows_k6_l1d_v81(qr0, 1024u, slab_base, xs, 1u, dots4);
                    q4_hvx_dot_t32_w4_2048_2rows_k6_l1d_v81(qr0 + 2048u, 1024u, slab_base, xs, 1u, dots4 + 64u);
                } else if (bm >= 3u) {
                    q4_hvx_dot_t32_w4_2048_2rows_k4_v81(qr0, 1024u, (const int8_t *)slab_base, xs, 1u, dots4);
                    q4_hvx_dot_t32_w4_2048_2rows_k4_v81(qr0 + 2048u, 1024u, (const int8_t *)slab_base, xs, 1u, dots4 + 64u);
                } else if (bm == 2u) {
                    q4_hvx_dot_t32_w4_2048_2rows_k2_v81(qr0, 1024u, (const int8_t *)slab_base, xs, 1u, dots4);
                    q4_hvx_dot_t32_w4_2048_2rows_k2_v81(qr0 + 2048u, 1024u, (const int8_t *)slab_base, xs, 1u, dots4 + 64u);
                } else {
                    q4_hvx_dot_t32_w4_2048_4rows_v81(qr0, 1024u, (const int8_t *)slab_base, 1u, dots4);
                }
                q4_hvx_scale_dot_g64_k2048_4rows_m_l1d_v81(
                    dots4, slab_base, sr0, (bm << 16) | bias_c, inv_sh, out_m4);
                for (uint32_t s = 0u; s < bm; s++) {
                    float *dy = Y + (size_t)(t0 + s) * y_stride + out_row_off + tr;
                    const float *o4 = out_m4 + (size_t)s * 4u;
                    dy[0] = o4[0]; dy[1] = o4[1]; dy[2] = o4[2]; dy[3] = o4[3];
                }
            } else {
                const int8_t *qr0 = (const int8_t *)(tile + (size_t)tr * 2048u);
                for (uint32_t s0 = 0u; s0 < bm; ) {
                    const uint32_t rem = bm - s0;
                    uint32_t m_use = rem;
                    const uint8_t *slab_s0 = slab_base + (size_t)s0 * xs;
                    if (rem >= 5u) {
                        m_use = (rem > 6u) ? 6u : rem;
                        q4_hvx_dot_t32_q8_2048_2rows_k6_l1d_v81(qr0, 2048u, slab_s0, xs, 1u, dots4);
                        q4_hvx_dot_t32_q8_2048_2rows_k6_l1d_v81(qr0 + 4096u, 2048u, slab_s0, xs, 1u, dots4 + 64u);
                    } else if (rem >= 3u) {
                        m_use = rem;
                        q4_hvx_dot_t32_q8_2048_2rows_k4_v81(qr0, 2048u, (const int8_t *)slab_s0, xs, 1u, dots4);
                        q4_hvx_dot_t32_q8_2048_2rows_k4_v81(qr0 + 4096u, 2048u, (const int8_t *)slab_s0, xs, 1u, dots4 + 64u);
                    } else if (rem == 2u) {
                        m_use = 2u;
                        q4_hvx_dot_t32_q8_2048_2rows_k2_v81(qr0, 2048u, (const int8_t *)slab_s0, xs, 1u, dots4);
                        q4_hvx_dot_t32_q8_2048_2rows_k2_v81(qr0 + 4096u, 2048u, (const int8_t *)slab_s0, xs, 1u, dots4 + 64u);
                    } else {
                        m_use = 1u;
                        q4_hvx_dot_t32_q8_2048_4rows_v81(qr0, 2048u, (const int8_t *)slab_s0, 1u, dots4);
                    }
                    q4_hvx_scale_dot_g64_k2048_4rows_m_l1d_v81(
                        dots4, slab_s0, sr0, (m_use << 16), inv_sh, out_m4);
                    for (uint32_t s = 0u; s < m_use; s++) {
                        float *dy = Y + (size_t)(t0 + s0 + s) * y_stride + out_row_off + tr;
                        const float *o4 = out_m4 + (size_t)s * 4u;
                        dy[0] = o4[0]; dy[1] = o4[1]; dy[2] = o4[2]; dy[3] = o4[3];
                    }
                    s0 += m_use;
                }
            }
        }
    }
}

/* Wave-2 W2-4B: Single-dispatch 5-layer DFlash2 context ingest sub-megakernel.
 * Fuses h_ctx RMSNorm + single FWHT-64/Q8_G64 L1D pack + all 5*16=80 K/V tiles +
 * all 5*n_toks K-norm/RoPE/HVX-f32_to_f16 KV-ring stores into 1 pool wakeup (was 21!). */
typedef struct __attribute__((aligned(64))) {
    q4_engine_ctx_t *ctx;
    q4_state_desc_t *state;
    float           *h_ctx;                    /* [n_toks, 2048] mutated in-place (dead after) */
    uint8_t         *act_l1d;                  /* [((n_toks+1)&~1), 2304 B] */
    float           *kc_all;                   /* [n_layers, n_toks, 256] */
    float           *vc_all;                   /* [n_layers, n_toks, 256] */
    const float     *hnw;                      /* [2048] */
    const float     *knw_p[Q4_DF_LAYERS];      /* [128] per layer */
    const uint8_t   *wk_base[Q4_DF_LAYERS];
    const uint8_t   *wv_base[Q4_DF_LAYERS];
    uint32_t         wk_tbytes[Q4_DF_LAYERS];
    uint32_t         wv_tbytes[Q4_DF_LAYERS];
    float            wk_inv_sh[Q4_DF_LAYERS];
    float            wv_inv_sh[Q4_DF_LAYERS];
    uint8_t          wk_is_w4[Q4_DF_LAYERS];
    uint8_t          wv_is_w4[Q4_DF_LAYERS];
    const float     *ic_all;
    const float     *is_all;
    const uint32_t  *positions;
    uint32_t         n_toks;
    uint32_t         n_layers;
    uint32_t         ring_cap;
    uint32_t         n_sinks;
    uint16_t         fwht_blk;
    uint16_t         slots_distinct;
    uint32_t         fwht_flags;
    uint32_t         fwht_seed;
    float            eps;
    int              p1;
    q4_submk_barrier_t bar;
} df_ingest_5l_submk_job_t;

static inline void df_ingest_kv_one(const df_ingest_5l_submk_job_t *j,
                                    uint32_t l, uint32_t r) {
    const uint32_t pos  = j->positions[r];
    const uint32_t slot = q4_df_ring_slot(pos, j->ring_cap, j->n_sinks);
    const size_t   n_kv = (size_t)j->n_toks * 256u;
    float       *krow   = j->kc_all + (size_t)l * n_kv + (size_t)r * 256u;
    const float *vrow   = j->vc_all + (size_t)l * n_kv + (size_t)r * 256u;
    const float *knw    = j->knw_p[l];
    for (uint32_t kh = 0u; kh < Q4_DF_HEADS_KV; kh++) {
        float *kr = krow + kh * 128u;
        q4_rms_norm_f32(kr, kr, knw, 128u, j->eps, j->p1, 0);
    }
    q4_rope_neox_apply_f32(krow, Q4_DF_HEADS_KV, 128u, Q4_DF_ROTARY_DIM,
                           j->ic_all + (size_t)r * 64u,
                           j->is_all + (size_t)r * 64u, 0);
    for (uint32_t kh = 0u; kh < Q4_DF_HEADS_KV; kh++) {
        const float *kr = krow + kh * 128u;
        const float *vr = vrow + kh * 128u;
        uint16_t *kd = df_ring_ptr(j->state, l, 0u, slot, kh);
        uint16_t *vd = df_ring_ptr(j->state, l, 1u, slot, kh);
        if ((((uintptr_t)kr | (uintptr_t)vr | (uintptr_t)kd | (uintptr_t)vd) & 127u) == 0u) {
            q4_hvx_f32_to_f16_v81(kr, kd, 128u);
            q4_hvx_f32_to_f16_v81(vr, vd, 128u);
        } else {
            for (uint32_t d = 0u; d < 128u; d++) {
                kd[d] = q4_f32_to_f16_bits(kr[d]);
                vd[d] = q4_f32_to_f16_bits(vr[d]);
            }
        }
    }
}

static void df_ingest_5l_submk_worker(void *arg, uint32_t wid, uint32_t nw) {
    df_ingest_5l_submk_job_t *j = (df_ingest_5l_submk_job_t *)arg;
    uint32_t seq = 0u;

    /* Stage 0: L1D-hot h_ctx RMSNorm + single FWHT-64 + compact L1D Q8_G64 pack! */
    for (uint32_t r = wid; r < j->n_toks; r += nw) {
        float *hr = j->h_ctx + (size_t)r * Q4_HIDDEN_SIZE;
        q4_rms_norm_f32(hr, hr, j->hnw, Q4_HIDDEN_SIZE, j->eps, j->p1, 0);
        if (j->fwht_blk == 64u) {
            q4_fwht64_apply_hvx(hr, Q4_HIDDEN_SIZE, j->fwht_flags, j->fwht_seed);
        }
        q4_hvx_quant_q8_g64_l1d_v81(hr, 1u, Q4_HIDDEN_SIZE,
                                    j->act_l1d + (size_t)r * Q4_ACT_L1D_G64_K2048_STRIDE);
    }
    if (wid == 0u) {
        df_act_l1d_pad_tail(j->act_l1d, j->n_toks);
    }
    if (nw > 1u && q4_submk_barrier(&j->bar, wid, nw - 1u, &seq) != Q4_OK) return;

    /* Stage 1: All n_layers * 16 K/V tiles across all 5 layers in parallel (80 tiles)! */
    int32_t *dots4 = (int32_t *)(j->ctx->worker_dq + (size_t)wid * 12288u);
    const uint32_t n_tot_tiles = j->n_layers * 16u;
    const size_t   n_kv        = (size_t)j->n_toks * 256u;
    for (uint32_t gi = wid; gi < n_tot_tiles; gi += nw) {
        const uint32_t ngi = gi + nw;
        if (ngi < n_tot_tiles) {
            const uint32_t nl = ngi >> 4;
            const uint32_t nt = ngi & 15u;
            const uint32_t ntb = (nt < 8u) ? j->wk_tbytes[nl] : j->wv_tbytes[nl];
            const uint8_t *nptr = (nt < 8u)
                ? (j->wk_base[nl] + (size_t)nt * ntb)
                : (j->wv_base[nl] + (size_t)(nt - 8u) * ntb);
            q4_dma_l2fetch_1d(nptr, (ntb > 65535u) ? 65535u : ntb);
        }
        const uint32_t l  = gi >> 4;
        const uint32_t ti = gi & 15u;
        if (ti < 8u) {
            df_t32_k2048_tile_eval(dots4,
                                   j->wk_base[l] + (size_t)ti * j->wk_tbytes[l],
                                   j->act_l1d, j->n_toks, (int)j->wk_is_w4[l],
                                   j->wk_inv_sh[l],
                                   j->kc_all + (size_t)l * n_kv, 256u, ti * 32u);
        } else {
            const uint32_t vi = ti - 8u;
            df_t32_k2048_tile_eval(dots4,
                                   j->wv_base[l] + (size_t)vi * j->wv_tbytes[l],
                                   j->act_l1d, j->n_toks, (int)j->wv_is_w4[l],
                                   j->wv_inv_sh[l],
                                   j->vc_all + (size_t)l * n_kv, 256u, vi * 32u);
        }
    }
    if (nw > 1u && q4_submk_barrier(&j->bar, wid, nw - 1u, &seq) != Q4_OK) return;

    /* Stage 2: Parallel K-norm + RoPE + HVX f32->f16 KV-ring store across all layers! */
    if (j->slots_distinct) {
        const uint32_t n_units = j->n_layers * j->n_toks;
        for (uint32_t u = wid; u < n_units; u += nw) {
            const uint32_t l = u / j->n_toks;
            const uint32_t r = u % j->n_toks;
            df_ingest_kv_one(j, l, r);
        }
    } else {
        for (uint32_t l = wid; l < j->n_layers; l += nw) {
            for (uint32_t r = 0u; r < j->n_toks; r++) {
                df_ingest_kv_one(j, l, r);
            }
        }
    }
}

static __attribute__((noinline)) int df_ingest_5l_submk_run(
    q4_engine_ctx_t *ctx, float *h_ctx, uint8_t *act_l1d,
    float *kc_all, float *vc_all, const float *hnw_p,
    float *knw_all, const float *ic_all, const float *is_all,
    const uint32_t *positions, uint32_t n_toks, uint32_t n_layers,
    uint32_t ring_cap, uint32_t n_sinks, int slots_distinct,
    float eps, int p1, uint32_t nw) {
    df_ingest_5l_submk_job_t job;
    memset(&job, 0, sizeof(job));
    const q4_tensor_view_t *wk0 = df_lay(ctx, 0u, Q4_TID_DF_K_PROJ);
    job.ctx            = ctx;
    job.state          = ctx->state;
    job.h_ctx          = h_ctx;
    job.act_l1d        = act_l1d;
    job.kc_all         = kc_all;
    job.vc_all         = vc_all;
    job.hnw            = hnw_p;
    job.ic_all         = ic_all;
    job.is_all         = is_all;
    job.positions      = positions;
    job.n_toks         = n_toks;
    job.n_layers       = n_layers;
    job.ring_cap       = ring_cap;
    job.n_sinks        = n_sinks;
    job.fwht_blk       = wk0->fwht_block_size;
    job.slots_distinct = slots_distinct ? 1u : 0u;
    job.fwht_flags     = wk0->flags;
    job.fwht_seed      = wk0->fwht_seed;
    job.eps            = eps;
    job.p1             = p1;
    q4_submk_barrier_init(&job.bar);

    for (uint32_t l = 0u; l < n_layers; l++) {
        const q4_tensor_view_t *wk = df_lay(ctx, l, Q4_TID_DF_K_PROJ);
        const q4_tensor_view_t *wv = df_lay(ctx, l, Q4_TID_DF_V_PROJ);
        job.knw_p[l]     = df_load_or_view_f32(df_lay(ctx, l, Q4_TID_DF_K_NORM),
                                               knw_all + (size_t)l * 128u, 128u);
        job.wk_base[l]   = wk->data;
        job.wv_base[l]   = wv->data;
        job.wk_tbytes[l] = (uint32_t)q4_tile32_bytes(wk->qtype, Q4_HIDDEN_SIZE);
        job.wv_tbytes[l] = (uint32_t)q4_tile32_bytes(wv->qtype, Q4_HIDDEN_SIZE);
        job.wk_inv_sh[l] = df_exp2_neg(wk->scale_exp_bias);
        job.wv_inv_sh[l] = df_exp2_neg(wv->scale_exp_bias);
        job.wk_is_w4[l]  = (wk->qtype == Q4_QT_HVX_W4_G64) ? 1u : 0u;
        job.wv_is_w4[l]  = (wv->qtype == Q4_QT_HVX_W4_G64) ? 1u : 0u;
    }

    if (nw > 1u) {
        q4_pool_dispatch(ctx->sess, df_ingest_5l_submk_worker, &job);
    } else {
        df_ingest_5l_submk_worker(&job, 0u, 1u);
    }
    return __atomic_load_n(&job.bar.err_code, __ATOMIC_ACQUIRE);
}
#endif

typedef struct {
    q4_state_desc_t *state;
    float           *kc;
    const float     *vc;
    const float     *knw;
    const float     *ic_all;
    const float     *is_all;
    const uint32_t  *positions;
    uint32_t         n_toks;
    uint32_t         layer;
    uint32_t         ring_cap;
    uint32_t         n_sinks;
    float            eps;
    int              p1;
    int              use_r;
} df_ingest_kv_job_t;

static void df_ingest_kv_worker(void *arg, uint32_t wid, uint32_t nw) {
    df_ingest_kv_job_t *j = (df_ingest_kv_job_t *)arg;
    for (uint32_t r = wid; r < j->n_toks; r += nw) {
        const uint32_t pos  = j->positions[r];
        const uint32_t slot = q4_df_ring_slot(pos, j->ring_cap, j->n_sinks);
        float *krow = j->kc + (size_t)r * 256u;
        for (uint32_t kh = 0u; kh < Q4_DF_HEADS_KV; kh++) {
            float *kr = krow + kh * 128u;
            q4_rms_norm_f32(kr, kr, j->knw, 128u, j->eps, j->p1, j->use_r);
        }
        q4_rope_neox_apply_f32(krow, Q4_DF_HEADS_KV, 128u, Q4_DF_ROTARY_DIM,
                               j->ic_all + (size_t)r * 64u,
                               j->is_all + (size_t)r * 64u, j->use_r);
        for (uint32_t kh = 0u; kh < Q4_DF_HEADS_KV; kh++) {
            const float *kr = krow + kh * 128u;
            const float *vr = j->vc + (size_t)r * 256u + kh * 128u;
            uint16_t *kd = df_ring_ptr(j->state, j->layer, 0u, slot, kh);
            uint16_t *vd = df_ring_ptr(j->state, j->layer, 1u, slot, kh);
#ifdef __hexagon__
            if (!j->use_r &&
                (((uintptr_t)kr | (uintptr_t)vr | (uintptr_t)kd | (uintptr_t)vd) & 127u) == 0u) {
                q4_hvx_f32_to_f16_v81(kr, kd, 128u);
                q4_hvx_f32_to_f16_v81(vr, vd, 128u);
                continue;
            }
#endif
            for (uint32_t d = 0u; d < 128u; d++) {
                kd[d] = q4_f32_to_f16_bits(kr[d]);
                vd[d] = q4_f32_to_f16_bits(vr[d]);
            }
        }
    }
}

/* Harmony v5.0 (Track 5.0-1C): Fail-closed DFlash-2 runtime contract check on DSP:
 *   - dflash#160: reject Q4_DF_FLAG_UNSAFE_W4A16_ACT (require Q8/BF16/F16/F32 activations)
 *   - RadixArk Disc #15 + dflash#156: enforce explicit ascending target_layer_ids on all real
 *     trunks where model_l can hold n_target_layers distinct taps (preserves 4-layer unit stubs)
 *   - colibri#3706: require >= 2K ring capacity by default (and reject any header < 2048);
 *     preserves explicit 8 GiB WIN_1024 / sim df_conv_state_vaddr overrides while rejecting < 32. */
static inline int df_v50_validate_runtime_contract(const q4_engine_ctx_t *ctx) {
    if (!ctx || !ctx->df_hdr || !ctx->state) return Q4_ERR_NOT_INIT;
    if ((ctx->df_hdr->flags & Q4_DF_FLAG_UNSAFE_W4A16_ACT) != 0u) {
        return Q4_ERR_INVALID_ARG;
    }
    const uint32_t model_l = (ctx->rm_hdr && ctx->rm_hdr->n_layers > 0u)
                           ? ctx->rm_hdr->n_layers : Q4_TRUNK_LAYERS;
    const uint32_t min_l_for_taps = ctx->df_hdr->n_target_layers +
        ((ctx->df_hdr->tap_style == Q4_DF_TAP_BLOCK_INPUT) ? 1u : 0u);
    if (ctx->df_hdr->n_target_layers > 0u && model_l >= min_l_for_taps) {
        if (q4_dflash2_validate_tap_layers(ctx->df_hdr, model_l) != 0) {
            return Q4_ERR_INVALID_ARG;
        }
    }
    if (ctx->df_hdr->ring_capacity > 0u && ctx->df_hdr->ring_capacity < 2048u) {
        return Q4_ERR_INVALID_ARG;
    }
    const uint32_t ring_cap = q4_df_state_ring_cap(ctx->state);
    const int has_explicit_cfg =
        ((uint32_t)(ctx->state->df_conv_state_vaddr >> 32) == Q4_DF_KV_CFG_MAGIC);
    if (ring_cap < 32u || (!has_explicit_cfg && ring_cap < 2048u)) {
        return Q4_ERR_INVALID_ARG;
    }
    return Q4_OK;
}

int q4_spec_dflash2_ingest_ref(q4_engine_ctx_t *ctx, const float *taps_flat,
                               const uint32_t *positions, uint32_t n_toks,
                               uint32_t step_flags) {
    if (!ctx || !ctx->ready || !ctx->df_hdr || !ctx->state->df_kv_ring_vaddr) {
        return Q4_ERR_NOT_INIT;
    }
    if (df_v50_validate_runtime_contract(ctx) != Q4_OK) {
        return Q4_ERR_INVALID_ARG;
    }
    if (!taps_flat || !positions || n_toks == 0u) return Q4_OK;

    const float eps   = (ctx->df_hdr->rms_norm_eps > 0.0f) ? ctx->df_hdr->rms_norm_eps : 1e-6f;
    const int   p1    = (ctx->df_hdr->flags & Q4_DF_FLAG_NORM_PLUS_ONE) ? 1 : 0;
    const int   use_r = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    const uint32_t n_layers = ctx->df_hdr->n_layers ? ctx->df_hdr->n_layers : Q4_DF_LAYERS;
    if (ctx->state->df_epoch == 0u) ctx->state->df_epoch = 1u;
    const uint64_t ep_hi = (uint64_t)ctx->state->df_epoch << 32;

    const size_t n_hctx = (size_t)n_toks * 2048u;
    const size_t n_kv   = (size_t)n_toks * 256u;
    const size_t n_sc   = (size_t)n_toks * 64u;
    const q4_tensor_view_t *w_tap_norms = df_glob(ctx, Q4_TID_DF_V8_TAP_NORMS);
    const q4_tensor_view_t *w_tap_gw    = df_glob(ctx, Q4_TID_DF_V8_TAP_GATE_W);
    const q4_tensor_view_t *w_tap_gb    = df_glob(ctx, Q4_TID_DF_V8_TAP_GATE_B);
    const q4_tensor_view_t *w_fgate     = df_glob(ctx, Q4_TID_DF_V8_FUSION_GATE_PROJ);
    const int use_v8_fusion = ((ctx->df_hdr->flags & Q4_DF_FLAG_EAGLE3_GATED_FUSION) != 0u &&
                               w_tap_norms->data != NULL &&
                               w_tap_gw->data != NULL &&
                               w_fgate->data != NULL) ? 1 : 0;
    if (use_v8_fusion) {
        const uint64_t tn_elems = (uint64_t)w_tap_norms->k_cols *
                                  (uint64_t)(w_tap_norms->n_rows ? w_tap_norms->n_rows : 1u);
        const uint64_t gb_elems = w_tap_gb->data
            ? ((uint64_t)w_tap_gb->k_cols * (uint64_t)(w_tap_gb->n_rows ? w_tap_gb->n_rows : 1u))
            : 5ULL;
        if (tn_elems < 10240ULL ||
            w_tap_gw->n_rows < 5u || w_tap_gw->k_cols != 10240u ||
            w_fgate->n_rows != 2048u || w_fgate->k_cols != 10240u ||
            gb_elems < 5ULL) {
            return Q4_ERR_INVALID_ARG;
        }
    }

    /* Wave-2 W2-4B: Check eligibility for single-dispatch 5-layer K/V ingest sub-MK. */
    int use_5l_submk = 0;
#ifdef __hexagon__
    if (!use_r && !ctx->dma_busy_moe && ctx->worker_dq &&
        n_layers >= 1u && n_layers <= Q4_DF_LAYERS &&
        n_toks <= Q4_DF_MAX_BLOCK_SIZE &&
        !(step_flags & Q4_STEP_FLAG_HMX_DENSE_LOW_M) &&
        (n_toks < 16u || !(step_flags & Q4_STEP_FLAG_USE_HMX))) {
        const q4_tensor_view_t *wk0 = df_lay(ctx, 0u, Q4_TID_DF_K_PROJ);
        use_5l_submk = 1;
        for (uint32_t l = 0u; l < n_layers; l++) {
            const q4_tensor_view_t *wk = df_lay(ctx, l, Q4_TID_DF_K_PROJ);
            const q4_tensor_view_t *wv = df_lay(ctx, l, Q4_TID_DF_V_PROJ);
            if (!df_can_t32_w4q8_2048(wk, 256u) || !df_can_t32_w4q8_2048(wv, 256u) ||
                !df_fwht_params_match(wk0, wk) || !df_fwht_params_match(wk0, wv)) {
                use_5l_submk = 0;
                break;
            }
        }
    }
#endif

    /* Reuse ctx->buf_df_arena for decode-sized batches (n_toks <= 16) when taps_flat does not
     * alias buf_df_arena, eliminating per-cycle heap alloc/free (+0 B extra RAM). */
    const size_t n_l1d_fl = use_5l_submk
        ? ((size_t)((n_toks + 1u) & ~1u) * (Q4_ACT_L1D_G64_K2048_STRIDE / sizeof(float)))
        : 0u;
    const size_t n_kv_tot = use_5l_submk ? ((size_t)n_layers * n_kv) : n_kv;
    const size_t n_knw_fl = use_5l_submk ? ((size_t)n_layers * 128u) : 0u;
    const size_t ing_fl   = n_hctx + 2u * n_kv_tot + n_l1d_fl + 2048u + n_knw_fl + 2u * n_sc;
    int ing_owned = 0;
    float *ing_arena = NULL;
    if (n_toks <= Q4_DF_MAX_BLOCK_SIZE) {
        int taps_aliases = 0;
        if (ctx->buf_df_arena && ctx->buf_df_arena_floats > 0u) {
            const uintptr_t a_lo = (uintptr_t)ctx->buf_df_arena;
            const uintptr_t a_hi = a_lo + ctx->buf_df_arena_floats * sizeof(float);
            const uintptr_t t_lo = (uintptr_t)taps_flat;
            const uintptr_t t_hi = t_lo + (size_t)n_toks * 10240u * sizeof(float);
            if (t_lo < a_hi && t_hi > a_lo) taps_aliases = 1;
        }
        if (!taps_aliases) {
            const size_t min_df = df_arena_floats_for_b(ctx, Q4_DF_BLOCK_SIZE);
            ing_arena = df_ensure_arena(ctx, (ing_fl > min_df) ? ing_fl : min_df);
        }
    }
    if (!ing_arena) {
        ing_arena = (float *)sp_alloc128(ing_fl * sizeof(float));
        if (!ing_arena) return Q4_ERR_INTERNAL;
        ing_owned = 1;
    }
    float   *h_ctx   = ing_arena;
    float   *kc      = h_ctx   + n_hctx;
    float   *vc      = kc      + n_kv_tot;
    uint8_t *ing_l1d = (uint8_t *)(vc + n_kv_tot);
    float   *hnw     = vc      + n_kv_tot + n_l1d_fl;
    float   *knw_all = hnw     + 2048u;
    float   *ic_all  = knw_all + n_knw_fl;
    float   *is_all  = ic_all  + n_sc;
    (void)ing_l1d;

    /* h_ctx = rms_norm(fc @ taps, hidden_norm, 2048, eps)
     * V8 Eagle3FiveTapFusion: per-tap RMSNorm -> 2*sigmoid(tap_gate) -> (fc @ x) * silu(gate_proj @ x) -> hidden_norm. */
    if (use_v8_fusion) {
        const size_t n_taps_fl = (size_t)n_toks * 10240u;
        const size_t v8_fl = n_taps_fl + n_hctx + 10240u + 10240u + 32u;
        float *v8_buf = (float *)sp_alloc128(v8_fl * sizeof(float));
        if (!v8_buf) {
            if (ing_owned) free(ing_arena);
            return Q4_ERR_INTERNAL;
        }
        float *taps_gated = v8_buf;
        float *h_gate     = taps_gated + n_taps_fl;
        float *tap_nw     = h_gate     + n_hctx;
        float *tg_row     = tap_nw     + 10240u;
        float *tap_gb     = tg_row     + 10240u;

        q4_tensor_load_f32(w_tap_norms, tap_nw, 10240u);
        memset(tap_gb, 0, 5u * sizeof(float));
        if (w_tap_gb->data != NULL) {
            q4_tensor_load_f32(w_tap_gb, tap_gb, 5u);
        }
        const int tg_is_f32 = (w_tap_gw->qtype == Q4_QT_F32 && w_tap_gw->layout_mode == Q4_LAYOUT_ROW_MAJOR) ? 1 : 0;
        const float *tg_f32 = tg_is_f32 ? (const float *)w_tap_gw->data : NULL;
        const uint32_t tg_qmode = w_tap_gw->flags & Q4_QMODE_MASK;

        for (uint32_t r = 0u; r < n_toks; r++) {
            float *xr = taps_gated + (size_t)r * 10240u;
            const float *tr = taps_flat + (size_t)r * 10240u;
            for (uint32_t ti = 0u; ti < 5u; ti++) {
                q4_rms_norm_f32(xr + (size_t)ti * 2048u, tr + (size_t)ti * 2048u,
                                tap_nw + (size_t)ti * 2048u, 2048u, eps, p1, use_r);
            }
            float tw[5];
            for (uint32_t ti = 0u; ti < 5u; ti++) {
                const float *gw_row = tg_f32 ? (tg_f32 + (size_t)ti * 10240u) : tg_row;
                if (!tg_f32) {
                    int rc_r = q4_dequant_row_ref(w_tap_gw->qtype, w_tap_gw->layout_mode, tg_qmode,
                                                  w_tap_gw->scale_exp_bias, w_tap_gw->data,
                                                  w_tap_gw->plane_off, ti, 10240u, tg_row);
                    if (rc_r != Q4_OK) {
                        free(v8_buf);
                        if (ing_owned) free(ing_arena);
                        return rc_r;
                    }
                }
                float dot = 0.0f;
#ifdef __hexagon__
                if (!use_r && (((uintptr_t)gw_row | (uintptr_t)xr) & 127u) == 0u) {
                    dot = q4_hvx_dot_f32_f32_v81(gw_row, xr, 10240u);
                } else
#endif
                {
                    for (uint32_t d = 0u; d < 10240u; d++) dot += gw_row[d] * xr[d];
                }
                tw[ti] = 2.0f * sp_sigmoid(dot + tap_gb[ti]);
            }
            for (uint32_t ti = 0u; ti < 5u; ti++) {
                float *xti = xr + (size_t)ti * 2048u;
                const float w_s = tw[ti];
#ifdef __hexagon__
                if (!use_r && ((uintptr_t)xti & 127u) == 0u) {
                    q4_hvx_vec_scale_f32_v81(xti, w_s, 2048u);
                } else
#endif
                {
                    for (uint32_t d = 0u; d < 2048u; d++) xti[d] *= w_s;
                }
            }
        }
        q4_linear_pair_shared_x(ctx,
                                df_glob(ctx, Q4_TID_DF_FC), 2048u, h_ctx,  2048u,
                                w_fgate,                    2048u, h_gate, 2048u,
                                taps_gated, n_toks, step_flags);
#ifdef __hexagon__
        if (!use_r && (n_hctx & 31u) == 0u &&
            (((uintptr_t)h_gate | (uintptr_t)h_ctx) & 127u) == 0u) {
            q4_hvx_silu_mul_f32_v81(h_gate, h_ctx, (uint32_t)n_hctx);
            memcpy(h_ctx, h_gate, n_hctx * sizeof(float));
        } else
#endif
        {
            for (size_t i = 0u; i < n_hctx; i++) h_ctx[i] *= sp_silu(h_gate[i]);
        }
        free(v8_buf);
    } else {
        q4_linear_f32(ctx, df_glob(ctx, Q4_TID_DF_FC), taps_flat, n_toks, 0u, 2048u,
                      step_flags, h_ctx, 2048u);
    }
    const uint32_t nw = q4_session_n_workers(ctx->sess);
    const float *hnw_p = df_load_or_view_f32(df_glob(ctx, Q4_TID_DF_HIDDEN_NORM), hnw, 2048u);

    /* Hoist RoPE sin/cos outside the 5-layer loop (5x fewer trig calls, 0-ULP bit-exact). */
    for (uint32_t r = 0u; r < n_toks; r++) {
        const int32_t pos = (int32_t)positions[r];
        q4_rope_neox_sincos_f32(Q4_DF_ROTARY_DIM, ctx->df_inv_freq,
                                pos, pos, pos, 0,
                                ic_all + (size_t)r * 64u,
                                is_all + (size_t)r * 64u, use_r);
    }

    const uint32_t ring_cap = q4_df_state_ring_cap(ctx->state);
    const uint32_t n_sinks  = q4_df_state_sink_tokens(ctx->state);

    /* Only parallelize K-norm/RoPE/ring store across r when all destination ring slots are strictly distinct. */
    int slots_distinct = (!use_r && n_toks > 1u && nw > 1u && n_toks <= Q4_MAX_BATCH_K) ? 1 : 0;
    if (slots_distinct) {
        for (uint32_t a = 0u; a < n_toks && slots_distinct; a++) {
            const uint32_t sa = q4_df_ring_slot(positions[a], ring_cap, n_sinks);
            for (uint32_t b = a + 1u; b < n_toks; b++) {
                if (sa == q4_df_ring_slot(positions[b], ring_cap, n_sinks)) {
                    slots_distinct = 0;
                    break;
                }
            }
        }
    }

#ifdef __hexagon__
    if (use_5l_submk) {
        int irc = df_ingest_5l_submk_run(ctx, h_ctx, ing_l1d, kc, vc, hnw_p, knw_all,
                                         ic_all, is_all, positions, n_toks, n_layers,
                                         ring_cap, n_sinks, slots_distinct, eps, p1, nw);
        if (irc != Q4_OK) {
            if (ing_owned) free(ing_arena);
            return irc;
        }
        for (uint32_t r = 0u; r < n_toks; r++) {
            const uint32_t pos  = positions[r];
            const uint32_t slot = q4_df_ring_slot(pos, ring_cap, n_sinks);
            ctx->df_ring_tags[slot] = ep_hi | (uint64_t)pos;
            if (pos + 1u > ctx->state->df_ctx_len) ctx->state->df_ctx_len = pos + 1u;
        }
        if (ing_owned) free(ing_arena);
        return Q4_OK;
    }
#endif

    if (!use_r && n_toks > 1u && nw > 1u) {
        df_rmsnorm_job_t nj = { h_ctx, h_ctx, hnw_p, n_toks, 2048u, eps, p1, 0 };
        q4_pool_dispatch(ctx->sess, df_rmsnorm_worker, &nj);
    } else {
        for (uint32_t r = 0u; r < n_toks; r++) {
            q4_rms_norm_f32(h_ctx + (size_t)r * 2048u, h_ctx + (size_t)r * 2048u,
                            hnw_p, 2048u, eps, p1, use_r);
        }
    }

    float knw[128] __attribute__((aligned(128)));
    for (uint32_t l = 0u; l < n_layers; l++) {
        q4_linear_pair_shared_x(ctx,
                                df_lay(ctx, l, Q4_TID_DF_K_PROJ), 256u, kc, 256u,
                                df_lay(ctx, l, Q4_TID_DF_V_PROJ), 256u, vc, 256u,
                                h_ctx, n_toks, step_flags);
        const float *knw_p = df_load_or_view_f32(df_lay(ctx, l, Q4_TID_DF_K_NORM), knw, 128u);
        df_ingest_kv_job_t kj = {
            ctx->state, kc, vc, knw_p, ic_all, is_all, positions,
            n_toks, l, ring_cap, n_sinks, eps, p1, use_r
        };
        if (slots_distinct) {
            q4_pool_dispatch(ctx->sess, df_ingest_kv_worker, &kj);
        } else {
            df_ingest_kv_worker(&kj, 0u, 1u);
        }
        if (l == 0u) {
            for (uint32_t r = 0u; r < n_toks; r++) {
                const uint32_t pos  = positions[r];
                const uint32_t slot = q4_df_ring_slot(pos, ring_cap, n_sinks);
                ctx->df_ring_tags[slot] = ep_hi | (uint64_t)pos;
                if (pos + 1u > ctx->state->df_ctx_len) ctx->state->df_ctx_len = pos + 1u;
            }
        }
    }

    if (ing_owned) free(ing_arena);
    return Q4_OK;
}

typedef struct {
    const float *df_c_all;
    const float *df_s_all;
    float       *q_blk;
    float       *k_blk;
    const float *qnw;
    const float *knw;
    uint32_t     B;
    float        eps;
    int          p1;
    int          use_r;
} df_qk_norm_rope_job_t;

static void df_qk_norm_rope_worker(void *arg, uint32_t wid, uint32_t nw) {
    const df_qk_norm_rope_job_t *j = (const df_qk_norm_rope_job_t *)arg;
    for (uint32_t b = wid; b < j->B; b += nw) {
        const float *df_c = j->df_c_all + (size_t)b * 64u;
        const float *df_s = j->df_s_all + (size_t)b * 64u;
        float *qb = j->q_blk + (size_t)b * 2048u;
        for (uint32_t h = 0u; h < Q4_DF_HEADS_Q; h++) {
            float *qh = qb + (size_t)h * 128u;
            q4_rms_norm_f32(qh, qh, j->qnw, 128u, j->eps, j->p1, j->use_r);
        }
        q4_rope_neox_apply_f32(qb, Q4_DF_HEADS_Q, 128u, Q4_DF_ROTARY_DIM, df_c, df_s, j->use_r);
        float *kb = j->k_blk + (size_t)b * 256u;
        for (uint32_t kh = 0u; kh < Q4_DF_HEADS_KV; kh++) {
            float *khp = kb + (size_t)kh * 128u;
            q4_rms_norm_f32(khp, khp, j->knw, 128u, j->eps, j->p1, j->use_r);
        }
        q4_rope_neox_apply_f32(kb, Q4_DF_HEADS_KV, 128u, Q4_DF_ROTARY_DIM, df_c, df_s, j->use_r);
    }
}

static float *df_ensure_arena(q4_engine_ctx_t *ctx, size_t need_floats) {
    if (ctx->buf_df_arena && ctx->buf_df_arena_floats >= need_floats) {
        return ctx->buf_df_arena;
    }
    free(ctx->buf_df_arena);
    ctx->buf_df_arena = (float *)sp_alloc128(need_floats * sizeof(float));
    if (ctx->buf_df_arena) memset(ctx->buf_df_arena, 0, need_floats * sizeof(float));
    ctx->buf_df_arena_floats = ctx->buf_df_arena ? need_floats : 0u;
    return ctx->buf_df_arena;
}

#ifdef __hexagon__
/* Arm 10: 8-thread parallel HVX DFlash2 helpers (conv2, SwiGLU, GQA-8 SWA attention). */
typedef struct {
    const float *X, *dyn, *base_w, *res;
    float       *out;
    uint32_t     dyn_col_off, blk_sz;
} df_conv2_job_t;

static void df_conv2_worker(void *arg, uint32_t wid, uint32_t nw) {
    const df_conv2_job_t *j = (const df_conv2_job_t *)arg;
    for (uint32_t b = wid; b < j->blk_sz; b += nw) {
        const float *db = j->dyn + (size_t)b * 512u + j->dyn_col_off;
        float *ob       = j->out + (size_t)b * 2048u;
        const float *rb = j->res ? (j->res + (size_t)b * 2048u) : NULL;
        const float *x0 = j->X + (size_t)b * 2048u;
        const float *x1 = (b >= 1u) ? (j->X + (size_t)(b - 1u) * 2048u) : NULL;
        const float *const ptrs[5] = { x0, x1, j->base_w, j->base_w + 2048u, rb };
        q4_hvx_df_conv2_f32_v81(ob, ptrs, db, db + 128u);
    }
}

typedef struct {
    float       *mg;
    const float *mu;
    uint32_t     n_elems;
} df_silu_job_t;

static void df_silu_mul_worker(void *arg, uint32_t wid, uint32_t nw) {
    const df_silu_job_t *j = (const df_silu_job_t *)arg;
    const uint32_t chunk = (((j->n_elems + nw - 1u) / nw) + 31u) & ~31u;
    const uint32_t i0 = wid * chunk;
    if (i0 >= j->n_elems) return;
    const uint32_t i1 = (i0 + chunk < j->n_elems) ? (i0 + chunk) : j->n_elems;
#ifdef __hexagon__
    uint32_t ia = (i0 + 31u) & ~31u;
    if (ia > i1) ia = i1;
    uint32_t ib = i1 & ~31u;
    if (ib < ia) ib = ia;
    for (uint32_t i = i0; i < ia; i++) j->mg[i] = sp_silu(j->mg[i]) * j->mu[i];
    if (ib > ia && ((uintptr_t)(j->mg + ia) & 127u) == 0u &&
        ((uintptr_t)(j->mu + ia) & 127u) == 0u) {
        q4_hvx_silu_mul_f32_v81(j->mg + ia, j->mu + ia, ib - ia);
    } else {
        for (uint32_t i = ia; i < ib; i++) j->mg[i] = sp_silu(j->mg[i]) * j->mu[i];
    }
    for (uint32_t i = ib; i < i1; i++) j->mg[i] = sp_silu(j->mg[i]) * j->mu[i];
#else
    for (uint32_t i = i0; i < i1; i++) j->mg[i] = sp_silu(j->mg[i]) * j->mu[i];
#endif
}

typedef struct {
    float       *mg;
    const float *mu;
    int8_t      *xq;
    float       *xd;
    int32_t     *xs;
    uint32_t     B;
    uint32_t     inter;
    uint32_t     fwht_blk;
    uint32_t     tflags;
    uint32_t     fwht_seed;
} df_swiglu_q8_job_t;

/* v4.1: Fused per-row SwiGLU + optional FWHT-64 + Q8_G64 directly into ctx->act_q8_buf
 * while each inter-dim row stays L1D-hot (eliminates 5 DDR round-trips + 5 pool barriers/draft!). */
static void df_swiglu_q8_worker(void *arg, uint32_t wid, uint32_t nw) {
    const df_swiglu_q8_job_t *j = (const df_swiglu_q8_job_t *)arg;
    const uint32_t inter = j->inter;
    const uint32_t ng    = inter >> 6;
    for (uint32_t b = wid; b < j->B; b += nw) {
        float       *gt = j->mg + (size_t)b * inter;
        const float *ut = j->mu + (size_t)b * inter;
        q4_hvx_silu_mul_f32_v81(gt, ut, inter);
        if (j->fwht_blk == 64u) {
            q4_fwht64_apply_hvx(gt, inter, j->tflags, j->fwht_seed);
        }
        q4_hvx_quant_q8_g64_v81(gt, inter,
                                j->xq + (size_t)b * inter,
                                j->xd + (size_t)b * ng,
                                j->xs + (size_t)b * ng);
    }
}

/* Gate A.4 (v4.1) + Wave-2 W2-4B: Unified Fused W_gate|W_up -> L1D SwiGLU -> FWHT-64
 * -> Q8_G64 directly into ctx->act_q8_buf/act_d_buf/act_sum_buf!
 * Handles BOTH ET_N/2=64 interleaved packs (w_up_base == NULL, 2-slot uDMA) AND shipped
 * non-interleaved packs (w_up_base != NULL, 4-slot uDMA 2+cur -> cur + exact w_dn preload
 * handoff), eliminating 100% of mg/mu DDR traffic (-3.84 MiB/draft) and 15 pool wakeups!
 * Zero-padded odd-B tail slabs eliminate 2x passes for B mod 8 in {3, 5, 7}. */
typedef struct __attribute__((aligned(64))) {
    q4_engine_ctx_t *ctx;
    q4_dma_ctx_t    *dma;
    const uint8_t   *w_base;         /* interleaved [2*inter, 2048] or w_gate [inter, 2048] */
    const uint8_t   *w_up_base;      /* NULL if interleaved, else separate w_up [inter, 2048] */
    const float     *xc;             /* [B, 2048] 128B aligned input activations */
    float           *x_rot;          /* [B, 2048] 128B aligned scratch (ao) for FWHT-64 */
    uint8_t         *act_l1d;        /* [((B+1)&~1), 2304 B] 128B aligned compact L1D slab (o_proj) */
    int8_t          *xq_out;         /* ctx->act_q8_buf  [B, inter] */
    float           *xd_out;         /* ctx->act_d_buf   [B, inter/64] */
    int32_t         *xs_out;         /* ctx->act_sum_buf [B, inter/64] */
    uint8_t         *vbuf[2];        /* vtcm->moe.expert_buf[0..1] when use_udma != 0 */
    const uint8_t   *chain_src;      /* optional w_dn chunk-0 preload on last chunk */
    uint32_t         chain_bytes;
    uint32_t         chain_vslot_out;
    uint32_t         B;
    uint32_t         inter;
    uint32_t         n_blk64;        /* inter / 64 */
    uint32_t         tbytes;         /* bytes per TILE32 (32 rows x K=2048) */
    uint32_t         blk_bytes;      /* 4 * tbytes (64 gate + 64 up rows) */
    uint32_t         chunk_blks;
    uint32_t         n_chunks;
    uint16_t         w_gu_qtype;     /* Q4_QT_HVX_W4_G64 or Q4_QT_HVX_Q8_G64 */
    uint16_t         w_gu_fwht;      /* 0 or 64 */
    uint32_t         w_gu_flags;
    uint32_t         w_gu_fwht_seed;
    uint16_t         w_dn_fwht;      /* 0 or 64 */
    uint16_t         use_udma;
    uint32_t         w_dn_flags;
    uint32_t         w_dn_fwht_seed;
    float            inv_sh;         /* gate scale shift */
    float            inv_sh_u;       /* up scale shift */
    q4_submk_barrier_t bar;
    uint32_t         ready_seq  __attribute__((aligned(64)));
    uint32_t         done_total __attribute__((aligned(64)));
} df_gu64_job_t;

static __attribute__((noinline)) void df_gu64_block_exec(const df_gu64_job_t *j,
                                                         uint32_t wid,
                                                         uint32_t g,
                                                         const uint8_t *gate_ptr,
                                                         const uint8_t *up_ptr) {
    /* All per-worker scratch stays < 10 KiB in L1D (0 large stack arrays, 128B aligned). */
    float   *wbase = j->ctx->worker_dq + (size_t)wid * 12288u;
    float   *g_loc = wbase +    0u;                   /* [10][64] = 2,560 B */
    float   *u_loc = wbase +  640u;                   /* [10][64] = 2,560 B */
    int32_t *dots4 = (int32_t *)(wbase + 1280u);      /* 8*4*32   = 4,096 B */
    int8_t  *q_tmp = (int8_t  *)(wbase + 2304u);      /* 10*64    =   640 B */
    float   *d_tmp = wbase + 2464u;                   /* 32 f32   =   128 B */
    int32_t *s_tmp = (int32_t *)(wbase + 2496u);      /* 32 i32   =   128 B */

    const int      is_w4  = (j->w_gu_qtype == Q4_QT_HVX_W4_G64) ? 1 : 0;
    const uint32_t bias_c = is_w4 ? 15u : 0u;
    const uint32_t tbytes = j->tbytes;
    const uint32_t xs     = Q4_ACT_L1D_G64_K2048_STRIDE;
    const uint32_t ng     = j->inter >> 6;
    float          out_m4[Q4_ACT_L1D_MAX_M * 4u];

    for (uint32_t t0 = 0u; t0 < j->B; t0 += 8u) {
        const uint32_t bm = (j->B - t0 > 8u) ? 8u : (j->B - t0);
        const uint8_t *slab_base = j->act_l1d + (size_t)t0 * xs;

        for (uint32_t half = 0u; half < 2u; half++) {
            float         *dst_loc  = (half == 0u) ? g_loc : u_loc;
            const uint8_t *half_ptr = (half == 0u) ? gate_ptr : up_ptr;
            const float    inv_sh   = (half == 0u) ? j->inv_sh : j->inv_sh_u;
            for (uint32_t ti = 0u; ti < 2u; ti++) {
                const uint8_t *tile    = half_ptr + (size_t)ti * tbytes;
                const uint32_t ch_base = ti * 32u;
                for (uint32_t tr = 0u; tr < 32u; tr += 4u) {
                    const uint16_t *sr0 = is_w4
                        ? (const uint16_t *)(tile + (size_t)16u * 2048u + (size_t)tr * 32u * 2u)
                        : (const uint16_t *)(tile + (size_t)32u * 2048u + (size_t)tr * 32u * 2u);
                    if (is_w4) {
                        /* Single weight-read pass for ALL bm in [1..8] via zero-padded tail row! */
                        const uint8_t *qr0 = tile + (size_t)tr * 1024u;
                        if (bm >= 7u) {
                            q4_hvx_dot_t32_w4_2048_2rows_k8_v81(qr0, 1024u, (const int8_t *)slab_base, xs, 1u, dots4);
                            q4_hvx_dot_t32_w4_2048_2rows_k8_v81(qr0 + 2048u, 1024u, (const int8_t *)slab_base, xs, 1u, dots4 + 64u);
                        } else if (bm >= 5u) {
                            q4_hvx_dot_t32_w4_2048_2rows_k6_l1d_v81(qr0, 1024u, slab_base, xs, 1u, dots4);
                            q4_hvx_dot_t32_w4_2048_2rows_k6_l1d_v81(qr0 + 2048u, 1024u, slab_base, xs, 1u, dots4 + 64u);
                        } else if (bm >= 3u) {
                            q4_hvx_dot_t32_w4_2048_2rows_k4_v81(qr0, 1024u, (const int8_t *)slab_base, xs, 1u, dots4);
                            q4_hvx_dot_t32_w4_2048_2rows_k4_v81(qr0 + 2048u, 1024u, (const int8_t *)slab_base, xs, 1u, dots4 + 64u);
                        } else if (bm == 2u) {
                            q4_hvx_dot_t32_w4_2048_2rows_k2_v81(qr0, 1024u, (const int8_t *)slab_base, xs, 1u, dots4);
                            q4_hvx_dot_t32_w4_2048_2rows_k2_v81(qr0 + 2048u, 1024u, (const int8_t *)slab_base, xs, 1u, dots4 + 64u);
                        } else {
                            q4_hvx_dot_t32_w4_2048_4rows_v81(qr0, 1024u, (const int8_t *)slab_base, 1u, dots4);
                        }
                        q4_hvx_scale_dot_g64_k2048_4rows_m_l1d_v81(
                            dots4, slab_base, sr0, (bm << 16) | bias_c, inv_sh, out_m4);
                        for (uint32_t s = 0u; s < bm; s++) {
                            float *dy = dst_loc + (size_t)s * 64u + ch_base + tr;
                            const float *o4 = out_m4 + (size_t)s * 4u;
                            dy[0] = o4[0]; dy[1] = o4[1]; dy[2] = o4[2]; dy[3] = o4[3];
                        }
                    } else {
                        const int8_t *qr0 = (const int8_t *)(tile + (size_t)tr * 2048u);
                        for (uint32_t s0 = 0u; s0 < bm; ) {
                            const uint32_t rem = bm - s0;
                            uint32_t m_use = rem;
                            const uint8_t *slab_s0 = slab_base + (size_t)s0 * xs;
                            if (rem >= 5u) {
                                m_use = (rem > 6u) ? 6u : rem;
                                q4_hvx_dot_t32_q8_2048_2rows_k6_l1d_v81(qr0, 2048u, slab_s0, xs, 1u, dots4);
                                q4_hvx_dot_t32_q8_2048_2rows_k6_l1d_v81(qr0 + 4096u, 2048u, slab_s0, xs, 1u, dots4 + 64u);
                            } else if (rem >= 3u) {
                                m_use = rem;
                                q4_hvx_dot_t32_q8_2048_2rows_k4_v81(qr0, 2048u, (const int8_t *)slab_s0, xs, 1u, dots4);
                                q4_hvx_dot_t32_q8_2048_2rows_k4_v81(qr0 + 4096u, 2048u, (const int8_t *)slab_s0, xs, 1u, dots4 + 64u);
                            } else if (rem == 2u) {
                                m_use = 2u;
                                q4_hvx_dot_t32_q8_2048_2rows_k2_v81(qr0, 2048u, (const int8_t *)slab_s0, xs, 1u, dots4);
                                q4_hvx_dot_t32_q8_2048_2rows_k2_v81(qr0 + 4096u, 2048u, (const int8_t *)slab_s0, xs, 1u, dots4 + 64u);
                            } else {
                                m_use = 1u;
                                q4_hvx_dot_t32_q8_2048_4rows_v81(qr0, 2048u, (const int8_t *)slab_s0, 1u, dots4);
                            }
                            q4_hvx_scale_dot_g64_k2048_4rows_m_l1d_v81(
                                dots4, slab_s0, sr0, (m_use << 16), inv_sh, out_m4);
                            for (uint32_t s = 0u; s < m_use; s++) {
                                float *dy = dst_loc + (size_t)(s0 + s) * 64u + ch_base + tr;
                                const float *o4 = out_m4 + (size_t)s * 4u;
                                dy[0] = o4[0]; dy[1] = o4[1]; dy[2] = o4[2]; dy[3] = o4[3];
                            }
                            s0 += m_use;
                        }
                    }
                }
            }
        }

        /* Fused L1D SwiGLU -> FWHT-64 -> Q8_G64 directly into act_q8_buf/d_buf/sum_buf! */
        if (bm & 1u) {
            memset(g_loc + (size_t)bm * 64u, 0, 64u * sizeof(float));
            memset(u_loc + (size_t)bm * 64u, 0, 64u * sizeof(float));
        }
        const uint32_t bm_pad = (bm + 1u) & ~1u;
        const uint32_t n_el   = bm_pad * 64u; /* always a multiple of 128! */
        q4_hvx_silu_mul_f32_v81(g_loc, u_loc, n_el);
        if (j->w_dn_fwht == 64u) {
            q4_fwht64_apply_hvx(g_loc, n_el, j->w_dn_flags, j->w_dn_fwht_seed);
        }
        q4_hvx_quant_q8_g64_v81(g_loc, n_el, q_tmp, d_tmp, s_tmp);
        for (uint32_t s = 0u; s < bm; s++) {
            const uint32_t tb = t0 + s;
            memcpy(j->xq_out + (size_t)tb * j->inter + (size_t)g * 64u,
                   q_tmp + (size_t)s * 64u, 64u);
            j->xd_out[(size_t)tb * ng + g] = d_tmp[s];
            j->xs_out[(size_t)tb * ng + g] = s_tmp[s];
        }
    }
}

static void df_gu64_swiglu_q8_worker(void *arg, uint32_t wid, uint32_t nw) {
    df_gu64_job_t *j = (df_gu64_job_t *)arg;
    uint32_t seq = 0u;
    const int      is_split = (j->w_up_base != NULL) ? 1 : 0;
    const uint32_t half_blk = 2u * j->tbytes;

    /* Phase 0: Parallel FWHT-64 (optional) + compact L1D Q8_G64 activation packing (overlaps uDMA chunk 0!). */
    for (uint32_t b = wid; b < j->B; b += nw) {
        const float *src_b = j->xc + (size_t)b * Q4_HIDDEN_SIZE;
        if (j->w_gu_fwht == 64u) {
            float *rot_b = j->x_rot + (size_t)b * Q4_HIDDEN_SIZE;
            memcpy(rot_b, src_b, (size_t)Q4_HIDDEN_SIZE * sizeof(float));
            q4_fwht64_apply_hvx(rot_b, Q4_HIDDEN_SIZE, j->w_gu_flags, j->w_gu_fwht_seed);
            src_b = rot_b;
        }
        q4_hvx_quant_q8_g64_l1d_v81(src_b, 1u, Q4_HIDDEN_SIZE,
                                    j->act_l1d + (size_t)b * Q4_ACT_L1D_G64_K2048_STRIDE);
    }
    if (wid == 0u) {
        df_act_l1d_pad_tail(j->act_l1d, j->B);
    }
    if (nw > 1u) {
        if (q4_submk_barrier(&j->bar, wid, nw - 1u, &seq) != Q4_OK) return;
    }

    if (!j->use_udma) {
        for (uint32_t g = wid; g < j->n_blk64; g += nw) {
            if (is_split) {
                df_gu64_block_exec(j, wid, g,
                                   j->w_base    + (size_t)g * half_blk,
                                   j->w_up_base + (size_t)g * half_blk);
            } else {
                const uint8_t *bp = j->w_base + (size_t)g * j->blk_bytes;
                df_gu64_block_exec(j, wid, g, bp, bp + half_blk);
            }
        }
        return;
    }

    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    for (uint32_t ci = 0u; ci < j->n_chunks; ci++) {
        const uint32_t cur      = ci & 1u;
        const uint32_t nxt      = cur ^ 1u;
        const uint32_t g0       = ci * j->chunk_blks;
        const uint32_t rem      = j->n_blk64 - g0;
        const uint32_t cur_blks = (rem < j->chunk_blks) ? rem : j->chunk_blks;
        const uint32_t cur_half = cur_blks * half_blk;

        if (wid == 0u) {
            if (ci > 0u && n_other > 0u) {
                const uint32_t need = ci * n_other;
                while (__atomic_load_n(&j->done_total, __ATOMIC_ACQUIRE) < need) {
                    __asm__ volatile("pause(#8)" ::: "memory");
                }
            }
            if (ci + 1u < j->n_chunks) {
                const uint32_t ng0   = g0 + j->chunk_blks;
                const uint32_t nrem  = j->n_blk64 - ng0;
                const uint32_t nblks = (nrem < j->chunk_blks) ? nrem : j->chunk_blks;
                if (is_split) {
                    const uint32_t nhalf  = nblks * half_blk;
                    const uint8_t *ng_src = j->w_base    + (size_t)ng0 * half_blk;
                    const uint8_t *nu_src = j->w_up_base + (size_t)ng0 * half_blk;
                    if (q4_dma_link_1d(j->dma, cur, 2u + nxt, j->vbuf[nxt], ng_src, nhalf, 1) != Q4_OK ||
                        q4_dma_link_1d(j->dma, 2u + nxt, nxt, j->vbuf[nxt] + nhalf, nu_src, nhalf, 1) != Q4_OK) {
                        (void)q4_dma_wait_all(j->dma);
                        memcpy(j->vbuf[nxt], ng_src, nhalf);
                        memcpy(j->vbuf[nxt] + nhalf, nu_src, nhalf);
                    }
                } else {
                    const uint32_t nbytes = nblks * j->blk_bytes;
                    const uint8_t *nsrc   = j->w_base + (size_t)ng0 * j->blk_bytes;
                    if (q4_dma_link_1d(j->dma, cur, nxt, j->vbuf[nxt], nsrc, nbytes, 1) != Q4_OK) {
                        (void)q4_dma_wait_all(j->dma);
                        memcpy(j->vbuf[nxt], nsrc, nbytes);
                    }
                }
            } else if (j->chain_src && j->chain_bytes > 0u) {
                if (q4_dma_link_1d(j->dma, cur, nxt, j->vbuf[nxt],
                                   j->chain_src, j->chain_bytes, 1) == Q4_OK) {
                    j->chain_vslot_out = nxt;
                }
            }
            (void)q4_dma_wait_slot(j->dma, cur);
            __atomic_store_n(&j->ready_seq, ci + 1u, __ATOMIC_RELEASE);
            for (uint32_t lg = 0u; lg < cur_blks; lg += nw) {
                if (is_split) {
                    df_gu64_block_exec(j, 0u, g0 + lg,
                                       j->vbuf[cur] + (size_t)lg * half_blk,
                                       j->vbuf[cur] + cur_half + (size_t)lg * half_blk);
                } else {
                    const uint8_t *bp = j->vbuf[cur] + (size_t)lg * j->blk_bytes;
                    df_gu64_block_exec(j, 0u, g0 + lg, bp, bp + half_blk);
                }
            }
        } else {
            const uint32_t want = ci + 1u;
            while (__atomic_load_n(&j->ready_seq, __ATOMIC_ACQUIRE) < want) {
                __asm__ volatile("pause(#8)" ::: "memory");
            }
            for (uint32_t lg = wid; lg < cur_blks; lg += nw) {
                if (is_split) {
                    df_gu64_block_exec(j, wid, g0 + lg,
                                       j->vbuf[cur] + (size_t)lg * half_blk,
                                       j->vbuf[cur] + cur_half + (size_t)lg * half_blk);
                } else {
                    const uint8_t *bp = j->vbuf[cur] + (size_t)lg * j->blk_bytes;
                    df_gu64_block_exec(j, wid, g0 + lg, bp, bp + half_blk);
                }
            }
            (void)__atomic_fetch_add(&j->done_total, 1u, __ATOMIC_RELEASE);
        }
    }
}

static __attribute__((noinline)) int df_gu64_swiglu_q8_run(q4_engine_ctx_t *ctx,
                                                           const q4_tensor_view_t *w_gate,
                                                           const q4_tensor_view_t *w_up_or_null,
                                                           const q4_tensor_view_t *w_dn,
                                                           const float *xc,
                                                           float *x_rot_scratch,
                                                           uint8_t *act_l1d_scratch,
                                                           uint32_t B,
                                                           uint32_t inter,
                                                           uint32_t step_flags,
                                                           uint32_t nw) {
    const uint32_t tbytes    = (uint32_t)q4_tile32_bytes(w_gate->qtype, Q4_HIDDEN_SIZE);
    const uint32_t blk_bytes = 4u * tbytes;
    const uint32_t n_blk64   = inter >> 6;
    const int      is_split  = (w_up_or_null != NULL) ? 1 : 0;

    df_gu64_job_t job;
    memset(&job, 0, sizeof(job));
    job.ctx             = ctx;
    job.w_base          = w_gate->data;
    job.w_up_base       = is_split ? w_up_or_null->data : NULL;
    job.xc              = xc;
    job.x_rot           = x_rot_scratch;
    job.act_l1d         = act_l1d_scratch;
    job.xq_out          = ctx->act_q8_buf;
    job.xd_out          = ctx->act_d_buf;
    job.xs_out          = ctx->act_sum_buf;
    job.chain_vslot_out = 0xFFFFFFFFu;
    job.B               = B;
    job.inter           = inter;
    job.n_blk64         = n_blk64;
    job.tbytes          = tbytes;
    job.blk_bytes       = blk_bytes;
    job.w_gu_qtype      = w_gate->qtype;
    job.w_gu_fwht       = w_gate->fwht_block_size;
    job.w_gu_flags      = w_gate->flags;
    job.w_gu_fwht_seed  = w_gate->fwht_seed;
    job.w_dn_fwht       = w_dn->fwht_block_size;
    job.w_dn_flags      = w_dn->flags;
    job.w_dn_fwht_seed  = w_dn->fwht_seed;
    job.inv_sh          = df_exp2_neg(w_gate->scale_exp_bias);
    job.inv_sh_u        = is_split ? df_exp2_neg(w_up_or_null->scale_exp_bias) : job.inv_sh;
    q4_submk_barrier_init(&job.bar);

    q4_vtcm_arena_t *vtcm = ctx->sess ? q4_session_vtcm(ctx->sess) : NULL;
    q4_dma_ctx_t    *dma  = ctx->sess ? q4_session_dma(ctx->sess)  : NULL;
    if (!ctx->dma_busy_moe && vtcm && dma && dma->udma_enabled &&
        (!is_split || dma->max_descs == 0u || dma->max_descs >= 4u) &&
        vtcm->moe.expert_buf[0] && vtcm->moe.expert_buf[1] &&
        ((uintptr_t)vtcm->moe.expert_buf[0] & 127u) == 0u &&
        ((uintptr_t)vtcm->moe.expert_buf[1] & 127u) == 0u &&
        df_ptr_is_ddr(vtcm, w_gate->data) &&
        (!is_split || df_ptr_is_ddr(vtcm, w_up_or_null->data))) {
        const uint32_t slot_cap = (vtcm->moe.expert_buf_bytes < 0x00FFFFFFu)
                                ? vtcm->moe.expert_buf_bytes : 0x00FFFFFFu;
        const uint32_t max_blks = slot_cap / blk_bytes;
        if (n_blk64 >= 2u && max_blks >= 1u) {
            uint32_t chunk_blks = (nw > 0u) ? nw : 1u;
            if (chunk_blks > max_blks) chunk_blks = max_blks;
            if (chunk_blks > (n_blk64 >> 1)) chunk_blks = n_blk64 >> 1;
            if (chunk_blks == 0u) chunk_blks = 1u;
            q4_vtcm_preload_drain(ctx);
            int c0_ok = 0;
            if (is_split) {
                const uint32_t c0_half = chunk_blks * 2u * tbytes;
                if (q4_dma_copy_async_1d(dma, 2u, vtcm->moe.expert_buf[0],
                                         w_gate->data, c0_half, 1) == Q4_OK) {
                    if (q4_dma_link_1d(dma, 2u, 0u, vtcm->moe.expert_buf[0] + c0_half,
                                       w_up_or_null->data, c0_half, 1) == Q4_OK) {
                        c0_ok = 1;
                    } else {
                        (void)q4_dma_wait_all(dma);
                    }
                }
            } else {
                const uint32_t c0_bytes = chunk_blks * blk_bytes;
                c0_ok = (q4_dma_copy_async_1d(dma, 0u, vtcm->moe.expert_buf[0],
                                              w_gate->data, c0_bytes, 1) == Q4_OK);
            }
            if (c0_ok) {
                job.dma        = dma;
                job.vbuf[0]    = vtcm->moe.expert_buf[0];
                job.vbuf[1]    = vtcm->moe.expert_buf[1];
                job.chunk_blks = chunk_blks;
                job.n_chunks   = (n_blk64 + chunk_blks - 1u) / chunk_blks;
                job.use_udma   = 1u;
                if (w_dn->data) {
                    const uint8_t *chain_src = NULL;
                    const uint32_t cb = q4_udma_first_chunk_ex(ctx, w_dn, Q4_HIDDEN_SIZE, B, step_flags, &chain_src);
                    if (cb > 0u && cb <= slot_cap && chain_src &&
                        ((uintptr_t)chain_src & 127u) == 0u && df_ptr_is_ddr(vtcm, chain_src)) {
                        job.chain_src   = chain_src;
                        job.chain_bytes = cb;
                    }
                }
            }
        }
    }

    if (nw > 1u) {
        q4_pool_dispatch(ctx->sess, df_gu64_swiglu_q8_worker, &job);
    } else {
        df_gu64_swiglu_q8_worker(&job, 0u, 1u);
    }
    const int berr = __atomic_load_n(&job.bar.err_code, __ATOMIC_ACQUIRE);
    if (job.use_udma) {
        if (berr == Q4_OK && job.chain_vslot_out <= 1u) {
            ctx->vtcm_preload.src_ptr   = job.chain_src;
            ctx->vtcm_preload.src_va64  = 0ULL;
            ctx->vtcm_preload.vslot_idx = job.chain_vslot_out;
            ctx->vtcm_preload.bytes     = job.chain_bytes;
            ctx->vtcm_preload.inflight  = 1u;
        } else {
            /* Always drain in-flight uDMA if barrier aborted or chained handoff did not occur (#303-6). */
            (void)q4_dma_wait_all(dma);
        }
    }
    return berr;
}

typedef struct {
    const q4_engine_ctx_t *ctx;
    uint32_t               layer;
    uint32_t               B;
    uint32_t               ring_cap;
    uint32_t               n_sinks;
    int64_t                s, j_lo, win;
    uint64_t               ep_hi;
    float                  scale;
    const float           *q_blk; /* [B, 2048] 128B aligned */
    const float           *k_blk; /* [B, 256]  128B aligned */
    const float           *v_blk; /* [B, 256]  128B aligned */
    float                 *ao;    /* [B, 2048] 128B aligned */
    q4_submk_barrier_t     bar;
} df_swa_job_t;

/* Wave 3A (P3) + v4.1 B<=16 + Sink16 KV Ring: Shared-KV across <=8-query chunks + 8T Flash-Decoding.
 * Loads every (kh, slot) K/V vector ONCE from DDR into L1D and reuses it across up to 8 queries
 * while keeping all 8 Hexagon threads 100% busy and staying strictly inside worker_dq[wid*12288] (34 KiB <= 48 KiB).
 * Preserves [0..n_sinks) BOS sink tokens across ring wraparound (0-ULP bit-exact when pos < W). */
static __attribute__((noinline)) void df_swa_gqa8_exec_body(
    const q4_engine_ctx_t *ctx,
    uint32_t layer, uint32_t B, uint32_t ring_cap, uint32_t n_sinks,
    int64_t s, int64_t j_lo, int64_t win, uint64_t ep_hi, float scale,
    const float *q_blk, const float *k_blk, const float *v_blk, float *ao,
    q4_submk_barrier_t *bar, uint32_t wid, uint32_t nw, uint32_t *seq_io) {
    const uint32_t B_tot = (B <= Q4_DF_MAX_BLOCK_SIZE) ? B : Q4_DF_MAX_BLOCK_SIZE;
    const int64_t  sink_end = (n_sinks > 0u && j_lo > 0)
                            ? ((j_lo < (int64_t)n_sinks) ? j_lo : (int64_t)n_sinks)
                            : 0;
    int64_t min_j_b[Q4_DF_MAX_BLOCK_SIZE];
    for (uint32_t b = 0u; b < B_tot; b++) {
        int64_t mj = s + (int64_t)b - win + 1;
        min_j_b[b] = (mj < j_lo) ? j_lo : mj;
    }

    if (nw < 2u) {
        /* 1T path: shares each (kh, jj) KV load across <=8-query chunk! */
        float *wbase  = ctx->worker_dq;
        float *acc    = wbase;
        float *mm_vec = wbase + 8192u;
        float *ls_vec = wbase + 8448u;
        for (uint32_t b0 = 0u; b0 < B_tot; b0 += 8u) {
            const uint32_t bc = (B_tot - b0 > 8u) ? 8u : (B_tot - b0);
            for (uint32_t kh = 0u; kh < Q4_DF_HEADS_KV; kh++) {
                for (uint32_t lb = 0u; lb < bc; lb++) {
                    float *mb  = mm_vec + (size_t)lb * 32u;
                    float *lbp = ls_vec + (size_t)lb * 32u;
                    for (uint32_t g = 0u; g < 32u; g++) { mb[g] = -FLT_MAX; lbp[g] = 0.0f; }
                }
                memset(acc, 0, (size_t)bc * 1024u * sizeof(float));
                for (int64_t jj = 0; jj < sink_end; jj++) {
                    const uint32_t slot = (uint32_t)jj;
                    if (ctx->df_ring_tags[slot] != (ep_hi | (uint64_t)jj)) continue;
                    const uint16_t *kp = df_ring_ptr(ctx->state, layer, 0u, slot, kh);
                    const uint16_t *vp = df_ring_ptr(ctx->state, layer, 1u, slot, kh);
                    for (uint32_t lb = 0u; lb < bc; lb++) {
                        const float *qb = q_blk + (size_t)(b0 + lb) * 2048u + (size_t)kh * 8u * 128u;
                        q4_hvx_gqa8_step_d128_f16kv_v81(qb, kp, vp, scale,
                                                        acc + (size_t)lb * 1024u,
                                                        mm_vec + (size_t)lb * 32u,
                                                        ls_vec + (size_t)lb * 32u);
                    }
                }
                for (int64_t jj = j_lo; jj < s; jj++) {
                    const uint32_t slot = q4_df_ring_slot((uint32_t)jj, ring_cap, n_sinks);
                    if (ctx->df_ring_tags[slot] != (ep_hi | (uint64_t)jj)) continue;
                    const uint16_t *kp = df_ring_ptr(ctx->state, layer, 0u, slot, kh);
                    const uint16_t *vp = df_ring_ptr(ctx->state, layer, 1u, slot, kh);
                    for (uint32_t lb = 0u; lb < bc; lb++) {
                        if (jj >= (int64_t)n_sinks && jj < min_j_b[b0 + lb]) break;
                        const float *qb = q_blk + (size_t)(b0 + lb) * 2048u + (size_t)kh * 8u * 128u;
                        q4_hvx_gqa8_step_d128_f16kv_v81(qb, kp, vp, scale,
                                                        acc + (size_t)lb * 1024u,
                                                        mm_vec + (size_t)lb * 32u,
                                                        ls_vec + (size_t)lb * 32u);
                    }
                }
                for (uint32_t bk = 0u; bk < B_tot; bk++) {
                    const float *kp = k_blk + (size_t)bk * 256u + kh * 128u;
                    const float *vp = v_blk + (size_t)bk * 256u + kh * 128u;
                    for (uint32_t lb = 0u; lb < bc; lb++) {
                        const float *qb = q_blk + (size_t)(b0 + lb) * 2048u + (size_t)kh * 8u * 128u;
                        q4_hvx_gqa8_step_d128_f32_v81(qb, kp, vp, scale,
                                                      acc + (size_t)lb * 1024u,
                                                      mm_vec + (size_t)lb * 32u,
                                                      ls_vec + (size_t)lb * 32u);
                    }
                }
                for (uint32_t lb = 0u; lb < bc; lb++) {
                    float *ab = ao + (size_t)(b0 + lb) * 2048u + (size_t)kh * 8u * 128u;
                    const float *lbp = ls_vec + (size_t)lb * 32u;
                    for (uint32_t g = 0u; g < 8u; g++) {
                        float ls = lbp[g];
                        float inv_l = (ls > 0.0f && isfinite(ls)) ? (1.0f / ls) : 0.0f;
                        float *ag = acc + (size_t)lb * 1024u + (size_t)g * 128u;
                        q4_hvx_vec_scale_f32_v81(ag, inv_l, 128u);
                        memcpy(ab + (size_t)g * 128u, ag, 128u * sizeof(float));
                    }
                }
            }
        }
        return;
    }

    /* Multi-thread path (nw >= 2): 2 KV heads x n_chunks time bands (8T -> 2 x 4 chunks). */
    const uint32_t n_chunks = nw >> 1; /* >= 1 */
    const uint32_t active_w = n_chunks << 1;

    for (uint32_t b0 = 0u; b0 < B_tot; b0 += 8u) {
        const uint32_t bc = (B_tot - b0 > 8u) ? 8u : (B_tot - b0);
        if (wid < active_w) {
            const uint32_t kh = wid & 1u;
            const uint32_t ci = wid >> 1;
            float *wbase  = ctx->worker_dq + (size_t)wid * 12288u;
            float *acc    = wbase;          /* [bc<=8][8][128] <= 32 KiB */
            float *mm_vec = wbase + 8192u;  /* [bc<=8][32]     <=  1 KiB */
            float *ls_vec = wbase + 8448u;  /* [bc<=8][32]     <=  1 KiB */
            for (uint32_t lb = 0u; lb < bc; lb++) {
                float *mb  = mm_vec + (size_t)lb * 32u;
                float *lbp = ls_vec + (size_t)lb * 32u;
                for (uint32_t g = 0u; g < 32u; g++) { mb[g] = -FLT_MAX; lbp[g] = 0.0f; }
            }
            memset(acc, 0, (size_t)bc * 1024u * sizeof(float));

            const uint64_t n_ctx = (s > j_lo) ? (uint64_t)(s - j_lo) : 0ULL;
            const uint64_t per   = (n_ctx + (uint64_t)n_chunks - 1ULL) / (uint64_t)n_chunks;
            int64_t c_lo = j_lo + (int64_t)((uint64_t)ci * per);
            int64_t c_hi = c_lo + (int64_t)per;
            if (c_lo > s) c_lo = s;
            if (c_hi > s) c_hi = s;

            if (ci == 0u) {
                for (int64_t jj = 0; jj < sink_end; jj++) {
                    const uint32_t slot = (uint32_t)jj;
                    if (ctx->df_ring_tags[slot] != (ep_hi | (uint64_t)jj)) continue;
                    const uint16_t *kp = df_ring_ptr(ctx->state, layer, 0u, slot, kh);
                    const uint16_t *vp = df_ring_ptr(ctx->state, layer, 1u, slot, kh);
                    for (uint32_t lb = 0u; lb < bc; lb++) {
                        const float *qb = q_blk + (size_t)(b0 + lb) * 2048u + (size_t)kh * 8u * 128u;
                        q4_hvx_gqa8_step_d128_f16kv_v81(qb, kp, vp, scale,
                                                        acc + (size_t)lb * 1024u,
                                                        mm_vec + (size_t)lb * 32u,
                                                        ls_vec + (size_t)lb * 32u);
                    }
                }
            }
            for (int64_t jj = c_lo; jj < c_hi; jj++) {
                const uint32_t slot = q4_df_ring_slot((uint32_t)jj, ring_cap, n_sinks);
                if (ctx->df_ring_tags[slot] != (ep_hi | (uint64_t)jj)) continue;
                const uint16_t *kp = df_ring_ptr(ctx->state, layer, 0u, slot, kh);
                const uint16_t *vp = df_ring_ptr(ctx->state, layer, 1u, slot, kh);
                for (uint32_t lb = 0u; lb < bc; lb++) {
                    if (jj >= (int64_t)n_sinks && jj < min_j_b[b0 + lb]) break;
                    const float *qb = q_blk + (size_t)(b0 + lb) * 2048u + (size_t)kh * 8u * 128u;
                    q4_hvx_gqa8_step_d128_f16kv_v81(qb, kp, vp, scale,
                                                    acc + (size_t)lb * 1024u,
                                                    mm_vec + (size_t)lb * 32u,
                                                    ls_vec + (size_t)lb * 32u);
                }
            }
            if (ci == 0u) {
                for (uint32_t bk = 0u; bk < B_tot; bk++) {
                    const float *kp = k_blk + (size_t)bk * 256u + kh * 128u;
                    const float *vp = v_blk + (size_t)bk * 256u + kh * 128u;
                    for (uint32_t lb = 0u; lb < bc; lb++) {
                        const float *qb = q_blk + (size_t)(b0 + lb) * 2048u + (size_t)kh * 8u * 128u;
                        q4_hvx_gqa8_step_d128_f32_v81(qb, kp, vp, scale,
                                                      acc + (size_t)lb * 1024u,
                                                      mm_vec + (size_t)lb * 32u,
                                                      ls_vec + (size_t)lb * 32u);
                    }
                }
            }
            if (n_chunks == 1u) {
                for (uint32_t lb = 0u; lb < bc; lb++) {
                    float *ab = ao + (size_t)(b0 + lb) * 2048u + (size_t)kh * 8u * 128u;
                    const float *lbp = ls_vec + (size_t)lb * 32u;
                    for (uint32_t g = 0u; g < 8u; g++) {
                        float ls = lbp[g];
                        float inv_l = (ls > 0.0f && isfinite(ls)) ? (1.0f / ls) : 0.0f;
                        float *ag = acc + (size_t)lb * 1024u + (size_t)g * 128u;
                        q4_hvx_vec_scale_f32_v81(ag, inv_l, 128u);
                        memcpy(ab + (size_t)g * 128u, ag, 128u * sizeof(float));
                    }
                }
                continue;
            }
        }
        if (n_chunks == 1u) continue;

        if (q4_submk_barrier(bar, wid, nw - 1u, seq_io) != Q4_OK) return;

        /* Phase 2: All nw workers merge the bc*2 (<= 16) (lb, kh) outputs across n_chunks partial states. */
        const uint32_t n_units = bc * Q4_DF_HEADS_KV;
        for (uint32_t u = wid; u < n_units; u += nw) {
            const uint32_t lb = u >> 1;
            const uint32_t kh = u & 1u;
            float *ab = ao + (size_t)(b0 + lb) * 2048u + (size_t)kh * 8u * 128u;
            for (uint32_t g = 0u; g < 8u; g++) {
                float m_tot = -FLT_MAX;
                for (uint32_t ci = 0u; ci < n_chunks; ci++) {
                    const uint32_t sw = (ci << 1) | kh;
                    const float *sw_base = ctx->worker_dq + (size_t)sw * 12288u;
                    float lc = sw_base[8448u + (size_t)lb * 32u + g];
                    if (lc > 0.0f) {
                        float mc = sw_base[8192u + (size_t)lb * 32u + g];
                        if (mc > m_tot) m_tot = mc;
                    }
                }
                float *dst = ab + (size_t)g * 128u;
                memset(dst, 0, 128u * sizeof(float));
                float l_tot = 0.0f;
                if (m_tot > -FLT_MAX) {
                    for (uint32_t ci = 0u; ci < n_chunks; ci++) {
                        const uint32_t sw = (ci << 1) | kh;
                        const float *sw_base = ctx->worker_dq + (size_t)sw * 12288u;
                        float lc = sw_base[8448u + (size_t)lb * 32u + g];
                        if (lc <= 0.0f) continue;
                        float mc = sw_base[8192u + (size_t)lb * 32u + g];
                        float wc = expf(mc - m_tot);
                        l_tot += lc * wc;
                        const float *src_acc = sw_base + (size_t)lb * 1024u + (size_t)g * 128u;
                        q4_hvx_vec_axpy_f32_v81(dst, src_acc, wc, 128u);
                    }
                }
                float inv_l = (l_tot > 0.0f && isfinite(l_tot)) ? (1.0f / l_tot) : 0.0f;
                q4_hvx_vec_scale_f32_v81(dst, inv_l, 128u);
            }
        }
        if (b0 + 8u < B_tot) {
            if (q4_submk_barrier(bar, wid, nw - 1u, seq_io) != Q4_OK) return;
        }
    }
}

static void df_swa_gqa8_worker(void *arg, uint32_t wid, uint32_t nw) {
    df_swa_job_t *j = (df_swa_job_t *)arg;
    uint32_t seq = 0u;
    df_swa_gqa8_exec_body(j->ctx, j->layer, j->B, j->ring_cap, j->n_sinks,
                          j->s, j->j_lo, j->win, j->ep_hi, j->scale,
                          j->q_blk, j->k_blk, j->v_blk, j->ao,
                          &j->bar, wid, nw, &seq);
}

/* Wave-2 W2-4B: Fused Attention Sub-Megakernel (1 pool wakeup/layer, down from 9!).
 * Fuses: [optional L0 input_ln OR deferred prev-layer mlp_conv_finish+H+input_ln]
 *        + quant(xn) + attn_conv_proj (16 tiles, k8) + L1D-hot conv2(attn)->FWHT64->quant(xc)
 *        + fused Q+K+V (80 tiles, k8) + qk_norm_rope (hoisted sin/cos) + df_swa_gqa8! */
#define DF_ATTN_PRE_NONE          0u
#define DF_ATTN_PRE_L0_NORM       1u
#define DF_ATTN_PRE_PREV_MLP_FIN  2u

static inline int df_layer_can_attn_submk(const q4_engine_ctx_t *ctx, uint32_t l,
                                          uint32_t B, int use_r, uint32_t step_flags) {
    if (use_r || ctx->dma_busy_moe || !ctx->worker_dq) return 0;
    if ((step_flags & Q4_STEP_FLAG_HMX_DENSE_LOW_M) != 0u) return 0;
    if (B >= 16u && (step_flags & Q4_STEP_FLAG_USE_HMX) != 0u) return 0;
    const q4_tensor_view_t *w_acp = df_lay(ctx, l, Q4_TID_DF_ATTN_CONV_PROJ);
    const q4_tensor_view_t *w_q   = df_lay(ctx, l, Q4_TID_DF_Q_PROJ);
    const q4_tensor_view_t *w_k   = df_lay(ctx, l, Q4_TID_DF_K_PROJ);
    const q4_tensor_view_t *w_v   = df_lay(ctx, l, Q4_TID_DF_V_PROJ);
    if (!df_can_t32_w4q8_2048(w_acp, 512u)) return 0;
    if (!df_can_t32_w4q8_2048(w_q,  2048u) ||
        !df_can_t32_w4q8_2048(w_k,   256u) ||
        !df_can_t32_w4q8_2048(w_v,   256u)) return 0;
    if (!df_fwht_params_match(w_q, w_k) || !df_fwht_params_match(w_q, w_v)) return 0;
    return 1;
}

typedef struct __attribute__((aligned(64))) {
    const q4_engine_ctx_t *ctx;
    float                 *H;              /* [B, 2048] */
    float                 *xn;             /* [B, 2048] */
    float                 *xc;             /* [B, 2048] */
    float                 *q_blk;          /* [B, 2048] */
    float                 *ao;             /* [B, 2048] x_rot before Stage 5, SWA output after */
    const float           *prev_o_proj;    /* [B, 2048] read in Stage 0 iff pre_mode == PREV_MLP_FIN */
    float                 *dyn;            /* [B, 512] */
    float                 *k_blk;          /* [B, 256] */
    float                 *v_blk;          /* [B, 256] */
    uint8_t               *act_l1d;        /* o_proj (pre_mode != PREV_MLP_FIN) or mg */
    const float           *lnw_cur;        /* [2048] input_ln for pre_mode != NONE */
    const float           *prev_mlp_fin;   /* [4096] mlp_base+4096 for pre_mode == PREV_MLP_FIN */
    const float           *attn_base;      /* [8192] */
    const float           *qnw;            /* [128] */
    const float           *knw;            /* [128] */
    const float           *df_c_all;       /* [B, 64] */
    const float           *df_s_all;       /* [B, 64] */
    const uint8_t         *w_acp_base;
    const uint8_t         *w_qkv_base[3];  /* 0=Q, 1=K, 2=V */
    uint32_t               w_acp_tbytes;
    uint32_t               w_qkv_tbytes[3];
    float                  w_acp_inv_sh;
    float                  w_qkv_inv_sh[3];
    uint8_t                w_acp_is_w4;
    uint8_t                w_qkv_is_w4[3];
    uint16_t               w_acp_fwht;
    uint16_t               w_qkv_fwht;
    uint32_t               w_acp_flags;
    uint32_t               w_acp_seed;
    uint32_t               w_qkv_flags;
    uint32_t               w_qkv_seed;
    uint32_t               layer;
    uint32_t               B;
    uint32_t               ring_cap;
    uint32_t               n_sinks;
    uint32_t               pre_mode;
    int64_t                s, j_lo, win;
    uint64_t               ep_hi;
    float                  eps;
    float                  scale;
    int                    p1;
    q4_submk_barrier_t     bar;
} df_attn_submk_job_t;

static void df_attn_submk_worker(void *arg, uint32_t wid, uint32_t nw) {
    df_attn_submk_job_t *j = (df_attn_submk_job_t *)arg;
    uint32_t seq = 0u;
    const uint32_t B = j->B;

    /* Stage 0: Optional L0 norm or prev-layer mlp_conv_finish+H+input_ln -> FWHT(xn) -> act_l1d! */
    for (uint32_t b = wid; b < B; b += nw) {
        float *xnb = j->xn + (size_t)b * 2048u;
        if (j->pre_mode == DF_ATTN_PRE_L0_NORM) {
            q4_rms_norm_f32(xnb, j->H + (size_t)b * 2048u, j->lnw_cur, 2048u, j->eps, j->p1, 0);
        } else if (j->pre_mode == DF_ATTN_PRE_PREV_MLP_FIN) {
            const float *db = j->dyn + (size_t)b * 512u + 256u;
            float       *hb = j->H + (size_t)b * 2048u;
            const float *x0 = j->prev_o_proj + (size_t)b * 2048u;
            const float *x1 = (b >= 1u) ? (j->prev_o_proj + (size_t)(b - 1u) * 2048u) : NULL;
            const float *const ptrs[5] = { x0, x1, j->prev_mlp_fin, j->prev_mlp_fin + 2048u, hb };
            q4_hvx_df_conv2_f32_v81(hb, ptrs, db, db + 128u);
            q4_rms_norm_f32(xnb, hb, j->lnw_cur, 2048u, j->eps, j->p1, 0);
        }
        const float *src_b = xnb;
        if (j->w_acp_fwht == 64u) {
            float *rot_b = j->ao + (size_t)b * 2048u;
            memcpy(rot_b, src_b, 2048u * sizeof(float));
            q4_fwht64_apply_hvx(rot_b, 2048u, j->w_acp_flags, j->w_acp_seed);
            src_b = rot_b;
        }
        q4_hvx_quant_q8_g64_l1d_v81(src_b, 1u, 2048u,
                                    j->act_l1d + (size_t)b * Q4_ACT_L1D_G64_K2048_STRIDE);
    }
    if (wid == 0u) {
        df_act_l1d_pad_tail(j->act_l1d, B);
    }
    if (nw > 1u && q4_submk_barrier(&j->bar, wid, nw - 1u, &seq) != Q4_OK) return;

    /* Stage 1: attn_conv_proj (16 tiles: 512 x 2048 -> dyn[B, 512]) */
    int32_t *dots4 = (int32_t *)(j->ctx->worker_dq + (size_t)wid * 12288u);
    const uint32_t acp_tb = j->w_acp_tbytes;
    for (uint32_t ti = wid; ti < 16u; ti += nw) {
        if (ti + nw < 16u) {
            q4_dma_l2fetch_1d(j->w_acp_base + (size_t)(ti + nw) * acp_tb,
                              (acp_tb > 65535u) ? 65535u : acp_tb);
        }
        df_t32_k2048_tile_eval(dots4, j->w_acp_base + (size_t)ti * acp_tb,
                               j->act_l1d, B, (int)j->w_acp_is_w4, j->w_acp_inv_sh,
                               j->dyn, 512u, ti * 32u);
    }
    if (nw > 1u && q4_submk_barrier(&j->bar, wid, nw - 1u, &seq) != Q4_OK) return;

    /* Stage 2: L1D-hot conv2(attn) -> in-place FWHT-64 on xc (dead after QKV!) -> act_l1d! */
    for (uint32_t b = wid; b < B; b += nw) {
        const float *db = j->dyn + (size_t)b * 512u;
        float       *ob = j->xc  + (size_t)b * 2048u;
        const float *x0 = j->xn  + (size_t)b * 2048u;
        const float *x1 = (b >= 1u) ? (j->xn + (size_t)(b - 1u) * 2048u) : NULL;
        const float *const ptrs[5] = { x0, x1, j->attn_base, j->attn_base + 2048u, NULL };
        q4_hvx_df_conv2_f32_v81(ob, ptrs, db, db + 128u);
        if (j->w_qkv_fwht == 64u) {
            q4_fwht64_apply_hvx(ob, 2048u, j->w_qkv_flags, j->w_qkv_seed);
        }
        q4_hvx_quant_q8_g64_l1d_v81(ob, 1u, 2048u,
                                    j->act_l1d + (size_t)b * Q4_ACT_L1D_G64_K2048_STRIDE);
    }
    if (wid == 0u) {
        df_act_l1d_pad_tail(j->act_l1d, B);
    }
    if (nw > 1u && q4_submk_barrier(&j->bar, wid, nw - 1u, &seq) != Q4_OK) return;

    /* Stage 3: Fused Q (64 tiles) + K (8 tiles) + V (8 tiles) = 80 tiles total! */
    for (uint32_t gi = wid; gi < 80u; gi += nw) {
        const uint32_t ngi = gi + nw;
        if (ngi < 80u) {
            uint32_t nidx, nlt;
            if (ngi < 64u)      { nidx = 0u; nlt = ngi; }
            else if (ngi < 72u) { nidx = 1u; nlt = ngi - 64u; }
            else                { nidx = 2u; nlt = ngi - 72u; }
            const uint32_t ntb = j->w_qkv_tbytes[nidx];
            q4_dma_l2fetch_1d(j->w_qkv_base[nidx] + (size_t)nlt * ntb,
                              (ntb > 65535u) ? 65535u : ntb);
        }
        if (gi < 64u) {
            df_t32_k2048_tile_eval(dots4,
                                   j->w_qkv_base[0] + (size_t)gi * j->w_qkv_tbytes[0],
                                   j->act_l1d, B, (int)j->w_qkv_is_w4[0], j->w_qkv_inv_sh[0],
                                   j->q_blk, 2048u, gi * 32u);
        } else if (gi < 72u) {
            const uint32_t ki = gi - 64u;
            df_t32_k2048_tile_eval(dots4,
                                   j->w_qkv_base[1] + (size_t)ki * j->w_qkv_tbytes[1],
                                   j->act_l1d, B, (int)j->w_qkv_is_w4[1], j->w_qkv_inv_sh[1],
                                   j->k_blk, 256u, ki * 32u);
        } else {
            const uint32_t vi = gi - 72u;
            df_t32_k2048_tile_eval(dots4,
                                   j->w_qkv_base[2] + (size_t)vi * j->w_qkv_tbytes[2],
                                   j->act_l1d, B, (int)j->w_qkv_is_w4[2], j->w_qkv_inv_sh[2],
                                   j->v_blk, 256u, vi * 32u);
        }
    }
    if (nw > 1u && q4_submk_barrier(&j->bar, wid, nw - 1u, &seq) != Q4_OK) return;

    /* Stage 4: QK RMSNorm + NeoX RoPE-128 using hoisted df_c_all / df_s_all (0 trig calls!). */
    for (uint32_t b = wid; b < B; b += nw) {
        const float *df_c = j->df_c_all + (size_t)b * 64u;
        const float *df_s = j->df_s_all + (size_t)b * 64u;
        float *qb = j->q_blk + (size_t)b * 2048u;
        for (uint32_t h = 0u; h < Q4_DF_HEADS_Q; h++) {
            float *qh = qb + (size_t)h * 128u;
            q4_rms_norm_f32(qh, qh, j->qnw, 128u, j->eps, j->p1, 0);
        }
        q4_rope_neox_apply_f32(qb, Q4_DF_HEADS_Q, 128u, Q4_DF_ROTARY_DIM, df_c, df_s, 0);
        float *kb = j->k_blk + (size_t)b * 256u;
        for (uint32_t kh = 0u; kh < Q4_DF_HEADS_KV; kh++) {
            float *khp = kb + (size_t)kh * 128u;
            q4_rms_norm_f32(khp, khp, j->knw, 128u, j->eps, j->p1, 0);
        }
        q4_rope_neox_apply_f32(kb, Q4_DF_HEADS_KV, 128u, Q4_DF_ROTARY_DIM, df_c, df_s, 0);
    }
    if (nw > 1u && q4_submk_barrier(&j->bar, wid, nw - 1u, &seq) != Q4_OK) return;

    /* Stage 5: Shared-KV + 8T Flash-Decoding GQA-8 SWA Attention -> ao! */
    df_swa_gqa8_exec_body(j->ctx, j->layer, B, j->ring_cap, j->n_sinks,
                          j->s, j->j_lo, j->win, j->ep_hi, j->scale,
                          j->q_blk, j->k_blk, j->v_blk, j->ao,
                          &j->bar, wid, nw, &seq);
}

static __attribute__((noinline)) int df_attn_submk_run(
    q4_engine_ctx_t *ctx, uint32_t l, uint32_t B,
    float *H, float *xn, float *xc, float *q_blk, float *ao,
    const float *prev_o_proj, float *dyn, float *k_blk, float *v_blk,
    uint8_t *act_l1d, uint32_t pre_mode, const float *lnw_cur,
    const float *prev_mlp_fin, const float *attn_base,
    const float *qnw, const float *knw,
    const float *df_c_all, const float *df_s_all,
    uint32_t ring_cap, uint32_t n_sinks, int64_t s, int64_t j_lo, int64_t win,
    uint64_t ep_hi, float eps, float scale, int p1, uint32_t nw) {
    const q4_tensor_view_t *w_acp = df_lay(ctx, l, Q4_TID_DF_ATTN_CONV_PROJ);
    const q4_tensor_view_t *w_q   = df_lay(ctx, l, Q4_TID_DF_Q_PROJ);
    const q4_tensor_view_t *w_k   = df_lay(ctx, l, Q4_TID_DF_K_PROJ);
    const q4_tensor_view_t *w_v   = df_lay(ctx, l, Q4_TID_DF_V_PROJ);

    df_attn_submk_job_t job;
    memset(&job, 0, sizeof(job));
    job.ctx           = ctx;
    job.H             = H;
    job.xn            = xn;
    job.xc            = xc;
    job.q_blk         = q_blk;
    job.ao            = ao;
    job.prev_o_proj   = prev_o_proj;
    job.dyn           = dyn;
    job.k_blk         = k_blk;
    job.v_blk         = v_blk;
    job.act_l1d       = act_l1d;
    job.lnw_cur       = lnw_cur;
    job.prev_mlp_fin  = prev_mlp_fin;
    job.attn_base     = attn_base;
    job.qnw           = qnw;
    job.knw           = knw;
    job.df_c_all      = df_c_all;
    job.df_s_all      = df_s_all;
    job.w_acp_base    = w_acp->data;
    job.w_acp_tbytes  = (uint32_t)q4_tile32_bytes(w_acp->qtype, Q4_HIDDEN_SIZE);
    job.w_acp_inv_sh  = df_exp2_neg(w_acp->scale_exp_bias);
    job.w_acp_is_w4   = (w_acp->qtype == Q4_QT_HVX_W4_G64) ? 1u : 0u;
    job.w_acp_fwht    = w_acp->fwht_block_size;
    job.w_acp_flags   = w_acp->flags;
    job.w_acp_seed    = w_acp->fwht_seed;
    job.w_qkv_base[0]   = w_q->data;
    job.w_qkv_base[1]   = w_k->data;
    job.w_qkv_base[2]   = w_v->data;
    job.w_qkv_tbytes[0] = (uint32_t)q4_tile32_bytes(w_q->qtype, Q4_HIDDEN_SIZE);
    job.w_qkv_tbytes[1] = (uint32_t)q4_tile32_bytes(w_k->qtype, Q4_HIDDEN_SIZE);
    job.w_qkv_tbytes[2] = (uint32_t)q4_tile32_bytes(w_v->qtype, Q4_HIDDEN_SIZE);
    job.w_qkv_inv_sh[0] = df_exp2_neg(w_q->scale_exp_bias);
    job.w_qkv_inv_sh[1] = df_exp2_neg(w_k->scale_exp_bias);
    job.w_qkv_inv_sh[2] = df_exp2_neg(w_v->scale_exp_bias);
    job.w_qkv_is_w4[0]  = (w_q->qtype == Q4_QT_HVX_W4_G64) ? 1u : 0u;
    job.w_qkv_is_w4[1]  = (w_k->qtype == Q4_QT_HVX_W4_G64) ? 1u : 0u;
    job.w_qkv_is_w4[2]  = (w_v->qtype == Q4_QT_HVX_W4_G64) ? 1u : 0u;
    job.w_qkv_fwht      = w_q->fwht_block_size;
    job.w_qkv_flags     = w_q->flags;
    job.w_qkv_seed      = w_q->fwht_seed;
    job.layer           = l;
    job.B               = B;
    job.ring_cap        = ring_cap;
    job.n_sinks         = n_sinks;
    job.pre_mode        = pre_mode;
    job.s               = s;
    job.j_lo            = j_lo;
    job.win             = win;
    job.ep_hi           = ep_hi;
    job.eps             = eps;
    job.scale           = scale;
    job.p1              = p1;
    q4_submk_barrier_init(&job.bar);

    if (nw > 1u) {
        q4_pool_dispatch(ctx->sess, df_attn_submk_worker, &job);
    } else {
        df_attn_submk_worker(&job, 0u, 1u);
    }
    return __atomic_load_n(&job.bar.err_code, __ATOMIC_ACQUIRE);
}

/* Wave-2 W2-4B: Fused Post-Attention Sub-Megakernel (1 pool wakeup/layer, down from 6!).
 * Fuses: quant(ao) + o_proj (64 tiles, k8) + L1D-hot conv2_rmsnorm(attn_finish+H+post_attn_ln)
 *        + FWHT64+quant(xn) + mlp_conv_proj (16 tiles, k8) + conv2(mlp -> xc)! */
static inline int df_layer_can_post_attn_submk(const q4_engine_ctx_t *ctx, uint32_t l,
                                               uint32_t B, int use_r, uint32_t step_flags) {
    if (use_r || ctx->dma_busy_moe || !ctx->worker_dq) return 0;
    if ((step_flags & Q4_STEP_FLAG_HMX_DENSE_LOW_M) != 0u) return 0;
    if (B >= 16u && (step_flags & Q4_STEP_FLAG_USE_HMX) != 0u) return 0;
    const q4_tensor_view_t *w_o   = df_lay(ctx, l, Q4_TID_DF_O_PROJ);
    const q4_tensor_view_t *w_mcp = df_lay(ctx, l, Q4_TID_DF_MLP_CONV_PROJ);
    return (df_can_t32_w4q8_2048(w_o, 2048u) && df_can_t32_w4q8_2048(w_mcp, 512u)) ? 1 : 0;
}

typedef struct __attribute__((aligned(64))) {
    const q4_engine_ctx_t *ctx;
    float                 *H;
    float                 *xn;
    float                 *xc;
    float                 *ao;             /* input to o_proj (mutated in-place), x_rot for w_mcp after Barrier 2 */
    float                 *o_proj;         /* [B, 2048] */
    float                 *dyn;            /* [B, 512] */
    uint8_t               *act_l1d;        /* dead q_blk [B * 8192 B] */
    const float           *attn_fin_base;  /* [4096] attn_base + 4096 */
    const float           *post_lnw;       /* [2048] */
    const float           *mlp_prep_base;  /* [4096] mlp_base + 0 */
    const uint8_t         *w_o_base;
    const uint8_t         *w_mcp_base;
    uint32_t               w_o_tbytes;
    uint32_t               w_mcp_tbytes;
    float                  w_o_inv_sh;
    float                  w_mcp_inv_sh;
    uint8_t                w_o_is_w4;
    uint8_t                w_mcp_is_w4;
    uint16_t               w_o_fwht;
    uint16_t               w_mcp_fwht;
    uint32_t               w_o_flags;
    uint32_t               w_o_seed;
    uint32_t               w_mcp_flags;
    uint32_t               w_mcp_seed;
    uint32_t               B;
    float                  eps;
    int                    p1;
    q4_submk_barrier_t     bar;
} df_post_attn_submk_job_t;

static void df_post_attn_submk_worker(void *arg, uint32_t wid, uint32_t nw) {
    df_post_attn_submk_job_t *j = (df_post_attn_submk_job_t *)arg;
    uint32_t seq = 0u;
    const uint32_t B = j->B;

    /* Stage 0: In-place FWHT-64 on ao (dead after o_proj!) -> act_l1d in dead q_blk! */
    for (uint32_t b = wid; b < B; b += nw) {
        float *aob = j->ao + (size_t)b * 2048u;
        if (j->w_o_fwht == 64u) {
            q4_fwht64_apply_hvx(aob, 2048u, j->w_o_flags, j->w_o_seed);
        }
        q4_hvx_quant_q8_g64_l1d_v81(aob, 1u, 2048u,
                                    j->act_l1d + (size_t)b * Q4_ACT_L1D_G64_K2048_STRIDE);
    }
    if (wid == 0u) {
        df_act_l1d_pad_tail(j->act_l1d, B);
    }
    if (nw > 1u && q4_submk_barrier(&j->bar, wid, nw - 1u, &seq) != Q4_OK) return;

    /* Stage 1: o_proj (64 tiles: 2048 x 2048 -> o_proj[B, 2048]) */
    int32_t *dots4 = (int32_t *)(j->ctx->worker_dq + (size_t)wid * 12288u);
    const uint32_t o_tb = j->w_o_tbytes;
    for (uint32_t ti = wid; ti < 64u; ti += nw) {
        if (ti + nw < 64u) {
            q4_dma_l2fetch_1d(j->w_o_base + (size_t)(ti + nw) * o_tb,
                              (o_tb > 65535u) ? 65535u : o_tb);
        }
        df_t32_k2048_tile_eval(dots4, j->w_o_base + (size_t)ti * o_tb,
                               j->act_l1d, B, (int)j->w_o_is_w4, j->w_o_inv_sh,
                               j->o_proj, 2048u, ti * 32u);
    }
    if (nw > 1u && q4_submk_barrier(&j->bar, wid, nw - 1u, &seq) != Q4_OK) return;

    /* Stage 2: L1D-hot conv2_rmsnorm(attn_finish + H + post_attn_ln -> xn) -> FWHT64(ao) -> act_l1d! */
    for (uint32_t b = wid; b < B; b += nw) {
        const float *db = j->dyn + (size_t)b * 512u + 256u;
        float       *hb = j->H   + (size_t)b * 2048u;
        const float *x0 = j->o_proj + (size_t)b * 2048u;
        const float *x1 = (b >= 1u) ? (j->o_proj + (size_t)(b - 1u) * 2048u) : NULL;
        const float *const ptrs[5] = { x0, x1, j->attn_fin_base, j->attn_fin_base + 2048u, hb };
        q4_hvx_df_conv2_f32_v81(hb, ptrs, db, db + 128u);
        float *xnb = j->xn + (size_t)b * 2048u;
        q4_rms_norm_f32(xnb, hb, j->post_lnw, 2048u, j->eps, j->p1, 0);
        const float *src_b = xnb;
        if (j->w_mcp_fwht == 64u) {
            float *rot_b = j->ao + (size_t)b * 2048u; /* dead after Barrier 2 */
            memcpy(rot_b, xnb, 2048u * sizeof(float));
            q4_fwht64_apply_hvx(rot_b, 2048u, j->w_mcp_flags, j->w_mcp_seed);
            src_b = rot_b;
        }
        q4_hvx_quant_q8_g64_l1d_v81(src_b, 1u, 2048u,
                                    j->act_l1d + (size_t)b * Q4_ACT_L1D_G64_K2048_STRIDE);
    }
    if (wid == 0u) {
        df_act_l1d_pad_tail(j->act_l1d, B);
    }
    if (nw > 1u && q4_submk_barrier(&j->bar, wid, nw - 1u, &seq) != Q4_OK) return;

    /* Stage 3: mlp_conv_proj (16 tiles: 512 x 2048 -> dyn[B, 512]) */
    const uint32_t mcp_tb = j->w_mcp_tbytes;
    for (uint32_t ti = wid; ti < 16u; ti += nw) {
        if (ti + nw < 16u) {
            q4_dma_l2fetch_1d(j->w_mcp_base + (size_t)(ti + nw) * mcp_tb,
                              (mcp_tb > 65535u) ? 65535u : mcp_tb);
        }
        df_t32_k2048_tile_eval(dots4, j->w_mcp_base + (size_t)ti * mcp_tb,
                               j->act_l1d, B, (int)j->w_mcp_is_w4, j->w_mcp_inv_sh,
                               j->dyn, 512u, ti * 32u);
    }
    if (nw > 1u && q4_submk_barrier(&j->bar, wid, nw - 1u, &seq) != Q4_OK) return;

    /* Stage 4: conv2(mlp) -> xc! */
    for (uint32_t b = wid; b < B; b += nw) {
        const float *db = j->dyn + (size_t)b * 512u;
        float       *ob = j->xc  + (size_t)b * 2048u;
        const float *x0 = j->xn  + (size_t)b * 2048u;
        const float *x1 = (b >= 1u) ? (j->xn + (size_t)(b - 1u) * 2048u) : NULL;
        const float *const ptrs[5] = { x0, x1, j->mlp_prep_base, j->mlp_prep_base + 2048u, NULL };
        q4_hvx_df_conv2_f32_v81(ob, ptrs, db, db + 128u);
    }
}

static __attribute__((noinline)) int df_post_attn_submk_run(
    q4_engine_ctx_t *ctx, uint32_t l, uint32_t B,
    float *H, float *xn, float *xc, float *ao, float *o_proj, float *dyn,
    uint8_t *act_l1d, const float *attn_fin_base, const float *post_lnw,
    const float *mlp_prep_base, float eps, int p1, uint32_t nw) {
    const q4_tensor_view_t *w_o   = df_lay(ctx, l, Q4_TID_DF_O_PROJ);
    const q4_tensor_view_t *w_mcp = df_lay(ctx, l, Q4_TID_DF_MLP_CONV_PROJ);

    df_post_attn_submk_job_t job;
    memset(&job, 0, sizeof(job));
    job.ctx           = ctx;
    job.H             = H;
    job.xn            = xn;
    job.xc            = xc;
    job.ao            = ao;
    job.o_proj        = o_proj;
    job.dyn           = dyn;
    job.act_l1d       = act_l1d;
    job.attn_fin_base = attn_fin_base;
    job.post_lnw      = post_lnw;
    job.mlp_prep_base = mlp_prep_base;
    job.w_o_base      = w_o->data;
    job.w_mcp_base    = w_mcp->data;
    job.w_o_tbytes    = (uint32_t)q4_tile32_bytes(w_o->qtype, Q4_HIDDEN_SIZE);
    job.w_mcp_tbytes  = (uint32_t)q4_tile32_bytes(w_mcp->qtype, Q4_HIDDEN_SIZE);
    job.w_o_inv_sh    = df_exp2_neg(w_o->scale_exp_bias);
    job.w_mcp_inv_sh  = df_exp2_neg(w_mcp->scale_exp_bias);
    job.w_o_is_w4     = (w_o->qtype == Q4_QT_HVX_W4_G64) ? 1u : 0u;
    job.w_mcp_is_w4   = (w_mcp->qtype == Q4_QT_HVX_W4_G64) ? 1u : 0u;
    job.w_o_fwht      = w_o->fwht_block_size;
    job.w_mcp_fwht    = w_mcp->fwht_block_size;
    job.w_o_flags     = w_o->flags;
    job.w_o_seed      = w_o->fwht_seed;
    job.w_mcp_flags   = w_mcp->flags;
    job.w_mcp_seed    = w_mcp->fwht_seed;
    job.B             = B;
    job.eps           = eps;
    job.p1            = p1;
    q4_submk_barrier_init(&job.bar);

    if (nw > 1u) {
        q4_pool_dispatch(ctx->sess, df_post_attn_submk_worker, &job);
    } else {
        df_post_attn_submk_worker(&job, 0u, 1u);
    }
    return __atomic_load_n(&job.bar.err_code, __ATOMIC_ACQUIRE);
}

/* Wave-2 W2-4B: Straight-line 8-vector (256 f32) HVX multiply (0 loops, 0 branches, 0 qf32 PHIs!). */
static __attribute__((noinline)) void df_hvx_mul_f32_256(float *dst_128b,
                                                         const float *a_128b,
                                                         const float *b_128b) {
    HVX_Vector       *vd = (HVX_Vector *)dst_128b;
    const HVX_Vector *va = (const HVX_Vector *)a_128b;
    const HVX_Vector *vb = (const HVX_Vector *)b_128b;
    vd[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(va[0], vb[0]));
    vd[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(va[1], vb[1]));
    vd[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(va[2], vb[2]));
    vd[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(va[3], vb[3]));
    vd[4] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(va[4], vb[4]));
    vd[5] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(va[5], vb[5]));
    vd[6] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(va[6], vb[6]));
    vd[7] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(va[7], vb[7]));
}

/* Wave-2 W2-4B: Exact 0-ULP HVX rank-256 CandidateSelector codebook row dequantizer.
 * Supports shipped TILE32 Q8_G64 & W4_G64, plus ROW_MAJOR F16/BF16/F32, with exact fallback. */
static __attribute__((noinline)) int df_dequant_cb_row_256_hvx(
    const q4_tensor_view_t *cb, uint32_t row_id,
    float *dst_256_128b, uint8_t *tmp_256u8_128b, int use_r) {
    if (!cb || !cb->data || row_id >= cb->n_rows) return Q4_ERR_INVALID_ARG;
    if (!use_r && cb->k_cols == Q4_DF_SEL_RANK &&
        ((uintptr_t)dst_256_128b & 127u) == 0u) {
        if (cb->layout_mode == Q4_LAYOUT_HVX_TILE32 && cb->qtype == Q4_QT_HVX_Q8_G64) {
            const uint8_t *tile = cb->data + (size_t)(row_id >> 5) * 8448u;
            const uint32_t r    = row_id & 31u;
            const int8_t  *qr   = (const int8_t *)(tile + (size_t)r * 256u);
            const uint16_t *sr  = (const uint16_t *)(tile + 8192u + (size_t)r * 8u);
            const float inv_sh  = df_exp2_neg(cb->scale_exp_bias);
            float sc4[4];
            for (uint32_t g = 0u; g < 4u; g++) sc4[g] = q4_f16_to_f32_bits(sr[g]) * inv_sh;
            q4_hvx_dequant_i8_g64_256_v81(qr, sc4, dst_256_128b);
            return Q4_OK;
        }
        if (cb->layout_mode == Q4_LAYOUT_HVX_TILE32 && cb->qtype == Q4_QT_HVX_W4_G64 &&
            tmp_256u8_128b != NULL &&
            (((uintptr_t)cb->data | (uintptr_t)tmp_256u8_128b) & 127u) == 0u) {
            const uint8_t *tile = cb->data + (size_t)(row_id >> 5) * 4352u;
            const uint32_t r    = row_id & 31u;
            const uint8_t *qr   = tile + (size_t)r * 128u;
            const uint16_t *sr  = (const uint16_t *)(tile + 4096u + (size_t)r * 8u);
            const float inv_sh  = df_exp2_neg(cb->scale_exp_bias);
            float sc4[4];
            for (uint32_t g = 0u; g < 4u; g++) sc4[g] = q4_f16_to_f32_bits(sr[g]) * inv_sh;
            q4_hvx_unpack_tile32_w4_u8_v81(tmp_256u8_128b, qr);
            q4_hvx_u8_to_sym_s8_v81((int8_t *)tmp_256u8_128b, tmp_256u8_128b, 15, 2u);
            q4_hvx_dequant_i8_g64_256_v81((const int8_t *)tmp_256u8_128b, sc4, dst_256_128b);
            return Q4_OK;
        }
        if (cb->layout_mode == Q4_LAYOUT_ROW_MAJOR && cb->scale_exp_bias == 0) {
            if (cb->qtype == Q4_QT_F16) {
                q4_hvx_f16_to_f32_v81((const uint16_t *)cb->data + (size_t)row_id * 256u,
                                      dst_256_128b, 256u);
                return Q4_OK;
            }
            if (cb->qtype == Q4_QT_BF16) {
                q4_hvx_bf16_to_f32_256_v81((const uint16_t *)cb->data + (size_t)row_id * 256u,
                                           dst_256_128b);
                return Q4_OK;
            }
            if (cb->qtype == Q4_QT_F32) {
                memcpy(dst_256_128b, (const float *)cb->data + (size_t)row_id * 256u,
                       256u * sizeof(float));
                return Q4_OK;
            }
        }
    }
    return q4_dequant_row_ref(cb->qtype, cb->layout_mode, cb->flags & Q4_QMODE_MASK,
                              cb->scale_exp_bias, cb->data, cb->plane_off,
                              row_id, Q4_DF_SEL_RANK, dst_256_128b);
}

/* Wave-2 W2-4B: Deduplicated Single-Dispatch HVX CandidateSelector + Bellman Transition Builder.
 * Phase 1: Parallel HVX dequant of ALL unique SUCC_CB (into xn+xc) + ALL unique PRED_CB (into ao+o_proj).
 * Phase 2: Parallel HVX transition matrix for ALL 1 + (ndraft-1)*16 tasks (HVX mul + HVX dot +
 *          q4_hvx_vit_exp_sub_max_32_v81 -> 0 scalar dequants, 0 scalar expf() calls, 1 pool wakeup!). */
typedef struct __attribute__((aligned(64))) {
    q4_engine_ctx_t        *ctx;
    const q4_tensor_view_t *cb_s;
    const q4_tensor_view_t *cb_p;
    float                  *fn_draft_mut;  /* optional H+2048 for fused w_hp (dead after) */
    uint8_t                *hp_act_l1d;    /* dead dyn+k_blk+v_blk for fused w_hp */
    const uint8_t          *w_hp_base;     /* NULL if hp already computed, else TILE32 W4/Q8 */
    uint32_t                w_hp_tbytes;
    float                   w_hp_inv_sh;
    uint8_t                 w_hp_is_w4;
    uint16_t                w_hp_fwht;
    uint32_t                w_hp_flags;
    uint32_t                w_hp_seed;
    const float            *t16_vals;
    float                  *hp;
    const uint32_t         *succ_uniq_ids;
    const uint32_t         *pred_uniq_ids;
    const uint16_t         *succ_map;
    const uint16_t         *pred_map;
    float                  *succ_uniq;     /* xn+xc (2 * n_b2k) */
    float                  *pred_uniq;     /* ao+o_proj (2 * n_b2k) */
    float                  *p_trans;       /* q_blk */
    uint32_t                n_succ_uniq;
    uint32_t                n_pred_uniq;
    uint32_t                ndraft;
    int32_t                 err;
    q4_submk_barrier_t      bar;
} df_bellman_fused_job_t;

static void df_bellman_fused_worker(void *arg, uint32_t wid, uint32_t nw) {
    df_bellman_fused_job_t *j = (df_bellman_fused_job_t *)arg;
    uint32_t seq = 0u;
    const uint32_t K = Q4_DF_SEL_TOP_K;
    float   *wbase  = j->ctx->worker_dq + (size_t)wid * 12288u;
    int32_t *dots4  = (int32_t *)(wbase + 1024u); /* 4,096 B, disjoint from tmp_u8/vp/sc32/p32 */
    uint8_t *tmp_u8 = (uint8_t *)(wbase +    0u); /* 256 B (64 floats), 128B aligned */
    float   *vp     = wbase +  64u;               /* 256 f32, 128B aligned */
    float   *sc32   = wbase + 320u;               /* 32 f32, 128B aligned */
    float   *p32    = wbase + 352u;               /* 32 f32, 128B aligned */

    /* Optional Phase 0: Fused fn_draft FWHT-64 + compact L1D Q8_G64 pack for w_hp (256x2048). */
    const uint32_t n_hp_tiles = j->w_hp_base ? 8u : 0u;
    if (n_hp_tiles > 0u) {
        for (uint32_t r = wid; r < j->ndraft; r += nw) {
            float *xr = j->fn_draft_mut + (size_t)r * Q4_HIDDEN_SIZE;
            if (j->w_hp_fwht == 64u) {
                q4_fwht64_apply_hvx(xr, Q4_HIDDEN_SIZE, j->w_hp_flags, j->w_hp_seed);
            }
            q4_hvx_quant_q8_g64_l1d_v81(xr, 1u, Q4_HIDDEN_SIZE,
                                        j->hp_act_l1d + (size_t)r * Q4_ACT_L1D_G64_K2048_STRIDE);
        }
        if (wid == 0u) {
            df_act_l1d_pad_tail(j->hp_act_l1d, j->ndraft);
        }
        if (nw > 1u && q4_submk_barrier(&j->bar, wid, nw - 1u, &seq) != Q4_OK) return;
    }

    /* Phase 1: Parallel w_hp (8 tiles) + HVX dequant of all unique SUCC_CB & PRED_CB rows.
     * NEVER return before Barrier 1 on error (break so all workers reach Barrier 1!). */
    const uint32_t n_tot = n_hp_tiles + j->n_succ_uniq + j->n_pred_uniq;
    for (uint32_t u = wid; u < n_tot; u += nw) {
        int rc = Q4_OK;
        if (u < n_hp_tiles) {
            df_t32_k2048_tile_eval(dots4,
                                   j->w_hp_base + (size_t)u * j->w_hp_tbytes,
                                   j->hp_act_l1d, j->ndraft, (int)j->w_hp_is_w4,
                                   j->w_hp_inv_sh, j->hp, Q4_DF_SEL_RANK, u * 32u);
        } else if (u < n_hp_tiles + j->n_succ_uniq) {
            const uint32_t su = u - n_hp_tiles;
            rc = df_dequant_cb_row_256_hvx(j->cb_s, j->succ_uniq_ids[su],
                                           j->succ_uniq + (size_t)su * Q4_DF_SEL_RANK,
                                           tmp_u8, 0);
        } else {
            const uint32_t pu = u - n_hp_tiles - j->n_succ_uniq;
            rc = df_dequant_cb_row_256_hvx(j->cb_p, j->pred_uniq_ids[pu],
                                           j->pred_uniq + (size_t)pu * Q4_DF_SEL_RANK,
                                           tmp_u8, 0);
        }
        if (rc != Q4_OK) {
            int32_t zero = 0;
            (void)__atomic_compare_exchange_n(&j->err, &zero, rc, 0,
                                              __ATOMIC_RELEASE, __ATOMIC_RELAXED);
            break;
        }
    }
    if (nw > 1u && q4_submk_barrier(&j->bar, wid, nw - 1u, &seq) != Q4_OK) return;
    if (__atomic_load_n(&j->err, __ATOMIC_ACQUIRE) != Q4_OK) return;

    /* Phase 2: All 1 + (ndraft - 1) * 16 Bellman transition rows in parallel (0 scalar expf!). */
    const uint32_t n_tasks = 1u + ((j->ndraft > 1u) ? ((j->ndraft - 1u) * K) : 0u);
    for (uint32_t task = wid; task < n_tasks; task += nw) {
        const uint32_t slot = (task == 0u) ? 0u : (1u + ((task - 1u) / K));
        const uint32_t p    = (task == 0u) ? 0u : ((task - 1u) % K);
        float *p_out = j->p_trans + ((size_t)slot * K + p) * K;
        const uint16_t pmap = j->pred_map[task];
        if (pmap == 0xFFFFu) {
            memset(p_out, 0, (size_t)K * sizeof(float));
            continue;
        }
        const float *prow = j->pred_uniq + (size_t)pmap * Q4_DF_SEL_RANK;
        const float *hps  = j->hp + (size_t)slot * Q4_DF_SEL_RANK;
        df_hvx_mul_f32_256(vp, prow, hps);

        uint8_t  valid[Q4_DF_SEL_TOP_K];
        float    max_sc = -FLT_MAX;
        uint32_t nv = 0u;
        for (uint32_t k = 0u; k < K; k++) {
            const uint32_t idx  = slot * K + k;
            const uint16_t smap = j->succ_map[idx];
            if (smap == 0xFFFFu) {
                valid[k] = 0u;
                sc32[k]  = 0.0f;
                p_out[k] = 0.0f;
                continue;
            }
            const float bi = (smap == 0xFFFEu)
                ? 0.0f
                : q4_hvx_dot_f32_f32_v81(j->succ_uniq + (size_t)smap * Q4_DF_SEL_RANK,
                                         vp, Q4_DF_SEL_RANK);
            const float sc = j->t16_vals[idx] + bi;
            sc32[k]  = sc;
            valid[k] = 1u;
            if (nv == 0u || sc > max_sc) max_sc = sc;
            nv++;
        }
        if (nv > 0u) {
            for (uint32_t k = 0u; k < K; k++) {
                if (!valid[k]) sc32[k] = max_sc;
            }
            for (uint32_t k = K; k < 32u; k++) sc32[k] = max_sc;
            q4_hvx_vit_exp_sub_max_32_v81(sc32, max_sc, p32);
            float z = 0.0f;
            for (uint32_t k = 0u; k < K; k++) {
                if (valid[k]) z += p32[k];
            }
            const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
            for (uint32_t k = 0u; k < K; k++) {
                p_out[k] = valid[k] ? (p32[k] * inv_z) : 0.0f;
            }
        }
    }
}

static __attribute__((noinline)) int df_bellman_fused_run(
    q4_engine_ctx_t *ctx, uint32_t anchor_tok, uint32_t ndraft, uint32_t V_lm,
    uint32_t nw, const q4_tensor_view_t *w_hp_or_null,
    float *fn_draft_mut, uint8_t *hp_act_l1d,
    const uint32_t *t16_ids, const float *t16_vals, float *hp,
    float *succ_uniq_buf, float *pred_uniq_buf, float *p_trans, float *v_dp,
    uint32_t *meta_buf) {
    const q4_tensor_view_t *cb_s = df_glob(ctx, Q4_TID_DF_SEL_SUCC_CB);
    const q4_tensor_view_t *cb_p = df_glob(ctx, Q4_TID_DF_SEL_PRED_CB);
    const uint32_t K       = Q4_DF_SEL_TOP_K;
    const uint32_t n_succ  = ndraft * K;
    const uint32_t n_tasks = 1u + ((ndraft > 1u) ? ((ndraft - 1u) * K) : 0u);

    if (anchor_tok >= cb_p->n_rows) return Q4_ERR_INVALID_ARG;

    /* Compact deduplication tables placed in dead tail of q_blk (+0 B stack / +0 B RAM!). */
    uint32_t *succ_uniq_ids = meta_buf;
    uint32_t *pred_uniq_ids = succ_uniq_ids + n_succ;
    uint16_t *succ_map      = (uint16_t *)(pred_uniq_ids + n_tasks);
    uint16_t *pred_map      = succ_map + n_succ;

    uint32_t n_succ_uniq = 0u;
    for (uint32_t i = 0u; i < n_succ; i++) {
        const uint32_t cid = t16_ids[i];
        if (cid >= V_lm || !isfinite(t16_vals[i]) || t16_vals[i] <= -FLT_MAX) {
            succ_map[i] = 0xFFFFu;
            continue;
        }
        if (cid >= cb_s->n_rows) {
            succ_map[i] = 0xFFFEu;
            continue;
        }
        uint32_t found = n_succ_uniq;
        for (uint32_t u = 0u; u < n_succ_uniq; u++) {
            if (succ_uniq_ids[u] == cid) { found = u; break; }
        }
        if (found == n_succ_uniq) succ_uniq_ids[n_succ_uniq++] = cid;
        succ_map[i] = (uint16_t)found;
    }

    uint32_t n_pred_uniq = 1u;
    pred_uniq_ids[0] = anchor_tok;
    pred_map[0]      = 0u;
    for (uint32_t task = 1u; task < n_tasks; task++) {
        const uint32_t prev_idx = task - 1u;
        const uint32_t ptok     = t16_ids[prev_idx];
        if (ptok >= V_lm || ptok >= cb_p->n_rows ||
            !isfinite(t16_vals[prev_idx]) || t16_vals[prev_idx] <= -FLT_MAX) {
            pred_map[task] = 0xFFFFu;
            continue;
        }
        uint32_t found = n_pred_uniq;
        for (uint32_t u = 0u; u < n_pred_uniq; u++) {
            if (pred_uniq_ids[u] == ptok) { found = u; break; }
        }
        if (found == n_pred_uniq) pred_uniq_ids[n_pred_uniq++] = ptok;
        pred_map[task] = (uint16_t)found;
    }

    df_bellman_fused_job_t bj;
    memset(&bj, 0, sizeof(bj));
    bj.ctx           = ctx;
    bj.cb_s          = cb_s;
    bj.cb_p          = cb_p;
    if (w_hp_or_null) {
        bj.fn_draft_mut = fn_draft_mut;
        bj.hp_act_l1d   = hp_act_l1d;
        bj.w_hp_base    = w_hp_or_null->data;
        bj.w_hp_tbytes  = (uint32_t)q4_tile32_bytes(w_hp_or_null->qtype, Q4_HIDDEN_SIZE);
        bj.w_hp_inv_sh  = df_exp2_neg(w_hp_or_null->scale_exp_bias);
        bj.w_hp_is_w4   = (w_hp_or_null->qtype == Q4_QT_HVX_W4_G64) ? 1u : 0u;
        bj.w_hp_fwht    = w_hp_or_null->fwht_block_size;
        bj.w_hp_flags   = w_hp_or_null->flags;
        bj.w_hp_seed    = w_hp_or_null->fwht_seed;
    }
    bj.t16_vals      = t16_vals;
    bj.hp            = hp;
    bj.succ_uniq_ids = succ_uniq_ids;
    bj.pred_uniq_ids = pred_uniq_ids;
    bj.succ_map      = succ_map;
    bj.pred_map      = pred_map;
    bj.succ_uniq     = succ_uniq_buf;
    bj.pred_uniq     = pred_uniq_buf;
    bj.p_trans       = p_trans;
    bj.n_succ_uniq   = n_succ_uniq;
    bj.n_pred_uniq   = n_pred_uniq;
    bj.ndraft        = ndraft;
    bj.err           = Q4_OK;
    q4_submk_barrier_init(&bj.bar);

    if (nw > 1u) {
        q4_pool_dispatch(ctx->sess, df_bellman_fused_worker, &bj);
    } else {
        df_bellman_fused_worker(&bj, 0u, 1u);
    }
    const int berr = __atomic_load_n(&bj.bar.err_code, __ATOMIC_ACQUIRE);
    if (berr != Q4_OK) return berr;
    if (bj.err != Q4_OK) return bj.err;

    q4_df2_bellman_dp_solve(p_trans, ndraft, v_dp);
    return Q4_OK;
}
#endif

typedef struct {
    const q4_tensor_view_t *cb_s;
    const uint32_t         *t16_ids;
    float                  *succ_all; /* [n_succ * Q4_DF_SEL_RANK] */
    uint32_t                n_succ;
    int32_t                 err;
} df_sel_succ_job_t;

/* Wave 3A (P3): 8T parallel CandidateSelector SUCC_CB dequant (0-ULP bit-exact!).
 * All ndraft * 16 <= 112 candidate IDs are known before the Markov loop starts. */
static void df_sel_succ_worker(void *arg, uint32_t wid, uint32_t nw) {
    df_sel_succ_job_t *j = (df_sel_succ_job_t *)arg;
    const q4_tensor_view_t *cb = j->cb_s;
    const uint32_t qmode = cb->flags & Q4_QMODE_MASK;
    for (uint32_t idx = wid; idx < j->n_succ; idx += nw) {
        const uint32_t cid = j->t16_ids[idx];
        if (cid >= cb->n_rows) {
            memset(j->succ_all + (size_t)idx * Q4_DF_SEL_RANK, 0,
                   (size_t)Q4_DF_SEL_RANK * sizeof(float));
            continue;
        }
        int rc = q4_dequant_row_ref(cb->qtype, cb->layout_mode, qmode,
                                    cb->scale_exp_bias, cb->data, cb->plane_off,
                                    cid, Q4_DF_SEL_RANK,
                                    j->succ_all + (size_t)idx * Q4_DF_SEL_RANK);
        if (rc != Q4_OK) {
            int32_t zero = 0;
            (void)__atomic_compare_exchange_n(&j->err, &zero, rc, 0,
                                              __ATOMIC_RELEASE, __ATOMIC_RELAXED);
            return;
        }
    }
}

static int df_load_codebook_row(q4_engine_ctx_t *ctx, uint32_t tid, uint32_t row_id, float *dst_256) {
    const q4_tensor_view_t *cb = df_glob(ctx, tid);
    if (cb->data) {
        if (row_id >= cb->n_rows) return Q4_ERR_INVALID_ARG;
        return q4_dequant_row_ref(cb->qtype, cb->layout_mode, cb->flags & Q4_QMODE_MASK,
                                  cb->scale_exp_bias, cb->data, cb->plane_off,
                                  row_id, Q4_DF_SEL_RANK, dst_256);
    }
    if (ctx->host_row_fn) {
        return ctx->host_row_fn(ctx->host_row_user, tid, row_id, dst_256, Q4_DF_SEL_RANK);
    }
    return Q4_ERR_NOT_INIT;
}

static inline size_t df_arena_floats_for_b(const q4_engine_ctx_t *ctx, uint32_t blk_sz) {
    const uint32_t B_use = (blk_sz < Q4_DF_BLOCK_SIZE) ? Q4_DF_BLOCK_SIZE
                         : ((blk_sz > Q4_DF_MAX_BLOCK_SIZE) ? Q4_DF_MAX_BLOCK_SIZE : blk_sz);
    const uint32_t inter = (ctx && ctx->df_hdr && ctx->df_hdr->intermediate_size)
                         ? ctx->df_hdr->intermediate_size : Q4_DF_INTER_SIZE;
    const size_t n_b2k   = (size_t)B_use * Q4_HIDDEN_SIZE;
    const size_t n_bint  = ((size_t)B_use * inter + 31u) & ~(size_t)31u;
    const size_t n_t16   = (B_use > Q4_DF_BLOCK_SIZE) ? 256u : 128u;
    const size_t n_hp    = (size_t)(B_use - 1u) * Q4_DF_SEL_RANK;
    const size_t n_rope  = 2u * (size_t)B_use * 64u; /* hoisted df_c_all + df_s_all */
    return 6u * n_b2k + (size_t)B_use * 512u
         + 2u * (size_t)B_use * 256u + 2u * n_bint + 8192u + 2048u
         + 256u + 2u * n_t16 + n_hp + 896u + n_rope + n_b2k;
}

/* Wave 1K/150 D4a (CHONK_DFLASH2_BELLMAN):
 * Exact backward Bellman DP over [ndraft][16][16] CandidateSelector transition table:
 *   V[ndraft][k] = 0.0f
 *   V[i][p]      = max_k P[i][p][k] * (1.0f + V[i + 1][k])   for i = ndraft-1 .. 1
 * Computes optimal expected future accepted draft tokens for every predecessor state
 * (~1,792 FMAs < 5 us for B=8, ~3,840 FMAs < 10 us for B=16, 0 B extra RAM, 0.0 TV distance). */
void q4_df2_bellman_dp_solve(const float *p_trans, uint32_t ndraft, float *v_dp) {
    const uint32_t K = Q4_DF_SEL_TOP_K;
    if (!p_trans || !v_dp || ndraft == 0u || ndraft > Q4_DF_MAX_DRAFT_B16) return;
    for (uint32_t k = 0u; k < K; k++) {
        v_dp[(size_t)ndraft * K + k] = 0.0f;
    }
    for (uint32_t step = ndraft; step > 1u; step--) {
        const uint32_t i = step - 1u; /* i = ndraft-1 .. 1 */
        const float *v_nxt = v_dp + (size_t)(i + 1u) * K;
        float       *v_cur = v_dp + (size_t)i * K;
        for (uint32_t p = 0u; p < K; p++) {
            const float *p_row = p_trans + ((size_t)i * K + p) * K;
            float best_q = 0.0f;
            for (uint32_t k = 0u; k < K; k++) {
                const float pk = p_row[k];
                if (pk > 0.0f) {
                    const float qv = pk * (1.0f + v_nxt[k]);
                    if (qv > best_q) best_q = qv;
                }
            }
            v_cur[p] = best_q;
        }
    }
}

static int df_bellman_row_prob(q4_engine_ctx_t *ctx, uint32_t slot, uint32_t prev_tok,
                               uint32_t V_lm, int has_cb, int use_r,
                               const uint32_t *t16_ids, const float *t16_vals,
                               const float *hp, const float *succ_all,
                               float *pred_row, float *succ_row, float *vp,
                               float *p_out_16) {
    const uint32_t K = Q4_DF_SEL_TOP_K;
    if (has_cb) {
        int rc;
#ifdef __hexagon__
        const q4_tensor_view_t *cb_p = df_glob(ctx, Q4_TID_DF_SEL_PRED_CB);
        if (!use_r && cb_p->data) {
            uint8_t tmp_u8[256] __attribute__((aligned(128)));
            rc = df_dequant_cb_row_256_hvx(cb_p, prev_tok, pred_row, tmp_u8, 0);
        } else
#endif
        {
            rc = df_load_codebook_row(ctx, Q4_TID_DF_SEL_PRED_CB, prev_tok, pred_row);
        }
        if (rc != Q4_OK) return rc;
        const float *hps = hp + (size_t)slot * Q4_DF_SEL_RANK;
#ifdef __hexagon__
        if (!use_r && (((uintptr_t)vp | (uintptr_t)pred_row | (uintptr_t)hps) & 127u) == 0u) {
            df_hvx_mul_f32_256(vp, pred_row, hps);
        } else
#endif
        {
            for (uint32_t r = 0u; r < Q4_DF_SEL_RANK; r++) vp[r] = pred_row[r] * hps[r];
        }
    }
    float sc[Q4_DF_SEL_TOP_K];
    uint8_t valid[Q4_DF_SEL_TOP_K];
    float max_sc = -FLT_MAX;
    uint32_t nv = 0u;
    for (uint32_t j = 0u; j < K; j++) {
        const uint32_t idx  = slot * K + j;
        const uint32_t cand = t16_ids[idx];
        if (cand >= V_lm || !isfinite(t16_vals[idx]) || t16_vals[idx] <= -FLT_MAX) {
            sc[j] = -FLT_MAX;
            valid[j] = 0u;
            p_out_16[j] = 0.0f;
            continue;
        }
        float bi = 0.0f;
        if (has_cb) {
            const float *srow;
            if (succ_all) {
                srow = succ_all + (size_t)idx * Q4_DF_SEL_RANK;
            } else {
                int rc;
#ifdef __hexagon__
                const q4_tensor_view_t *cb_s = df_glob(ctx, Q4_TID_DF_SEL_SUCC_CB);
                if (!use_r && cb_s->data) {
                    uint8_t tmp_u8[256] __attribute__((aligned(128)));
                    rc = df_dequant_cb_row_256_hvx(cb_s, cand, succ_row, tmp_u8, 0);
                } else
#endif
                {
                    rc = df_load_codebook_row(ctx, Q4_TID_DF_SEL_SUCC_CB, cand, succ_row);
                }
                if (rc != Q4_OK) return rc;
                srow = succ_row;
            }
#ifdef __hexagon__
            if (!use_r) {
                bi = q4_hvx_dot_f32_f32_v81(srow, vp, Q4_DF_SEL_RANK);
            } else
#endif
            {
                for (uint32_t r = 0u; r < Q4_DF_SEL_RANK; r++) bi += srow[r] * vp[r];
            }
        }
        sc[j] = t16_vals[idx] + bi;
        valid[j] = 1u;
        if (nv == 0u || sc[j] > max_sc) max_sc = sc[j];
        nv++;
    }
    if (nv > 0u) {
#ifdef __hexagon__
        if (!use_r) {
            float sc32[32] __attribute__((aligned(128)));
            float p32[32]  __attribute__((aligned(128)));
            for (uint32_t j = 0u; j < K; j++) sc32[j] = valid[j] ? sc[j] : max_sc;
            for (uint32_t j = K; j < 32u; j++) sc32[j] = max_sc;
            q4_hvx_vit_exp_sub_max_32_v81(sc32, max_sc, p32);
            float z = 0.0f;
            for (uint32_t j = 0u; j < K; j++) {
                if (valid[j]) z += p32[j];
            }
            const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
            for (uint32_t j = 0u; j < K; j++) {
                if (valid[j]) p_out_16[j] = p32[j] * inv_z;
            }
        } else
#endif
        {
            float z = 0.0f;
            for (uint32_t j = 0u; j < K; j++) {
                if (valid[j]) {
                    p_out_16[j] = expf(sc[j] - max_sc);
                    z += p_out_16[j];
                }
            }
            const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
            for (uint32_t j = 0u; j < K; j++) {
                if (valid[j]) p_out_16[j] *= inv_z;
            }
        }
    }
    return Q4_OK;
}

typedef struct {
    q4_engine_ctx_t        *ctx;
    const q4_tensor_view_t *cb_p;
    const uint32_t         *t16_ids;
    const float            *t16_vals;
    const float            *hp;
    const float            *succ_all;
    float                  *p_trans;
    uint32_t                ndraft;
    uint32_t                V_lm;
    int                     use_r;
    int32_t                 err;
} df_bellman_trans_job_t;

static void df_bellman_trans_worker(void *arg, uint32_t wid, uint32_t nw) {
    df_bellman_trans_job_t *j = (df_bellman_trans_job_t *)arg;
    const uint32_t K = Q4_DF_SEL_TOP_K;
    const uint32_t n_tasks = (j->ndraft > 1u) ? ((j->ndraft - 1u) * K) : 0u;
    float *wbase    = j->ctx->worker_dq + (size_t)wid * 12288u;
    float *pred_row = wbase;
    float *vp       = wbase + Q4_DF_SEL_RANK;
    const uint32_t qmode = j->cb_p->flags & Q4_QMODE_MASK;

    for (uint32_t task = wid; task < n_tasks; task += nw) {
        const uint32_t slot = 1u + (task / K);
        const uint32_t p    = task % K;
        float *p_out = j->p_trans + ((size_t)slot * K + p) * K;
        const uint32_t prev_idx = (slot - 1u) * K + p;
        const uint32_t prev_tok = j->t16_ids[prev_idx];
        if (!j->cb_p || !j->cb_p->data || prev_tok >= j->V_lm || prev_tok >= j->cb_p->n_rows ||
            !isfinite(j->t16_vals[prev_idx]) || j->t16_vals[prev_idx] <= -FLT_MAX) {
            memset(p_out, 0, (size_t)K * sizeof(float));
            continue;
        }
        int rc = q4_dequant_row_ref(j->cb_p->qtype, j->cb_p->layout_mode, qmode,
                                    j->cb_p->scale_exp_bias, j->cb_p->data, j->cb_p->plane_off,
                                    prev_tok, Q4_DF_SEL_RANK, pred_row);
        if (rc != Q4_OK) {
            int32_t zero = 0;
            (void)__atomic_compare_exchange_n(&j->err, &zero, rc, 0,
                                              __ATOMIC_RELEASE, __ATOMIC_RELAXED);
            return;
        }
        const float *hps = j->hp + (size_t)slot * Q4_DF_SEL_RANK;
        for (uint32_t r = 0u; r < Q4_DF_SEL_RANK; r++) vp[r] = pred_row[r] * hps[r];

        float sc[Q4_DF_SEL_TOP_K];
        uint8_t valid[Q4_DF_SEL_TOP_K];
        float max_sc = -FLT_MAX;
        uint32_t nv = 0u;
        for (uint32_t k = 0u; k < K; k++) {
            const uint32_t idx  = slot * K + k;
            const uint32_t cand = j->t16_ids[idx];
            if (cand >= j->V_lm || !isfinite(j->t16_vals[idx]) || j->t16_vals[idx] <= -FLT_MAX) {
                sc[k] = -FLT_MAX;
                valid[k] = 0u;
                p_out[k] = 0.0f;
                continue;
            }
            const float *srow = j->succ_all + (size_t)idx * Q4_DF_SEL_RANK;
            float bi;
#ifdef __hexagon__
            if (!j->use_r) {
                bi = q4_hvx_dot_f32_f32_v81(srow, vp, Q4_DF_SEL_RANK);
            } else
#endif
            {
                bi = 0.0f;
                for (uint32_t r = 0u; r < Q4_DF_SEL_RANK; r++) bi += srow[r] * vp[r];
            }
            sc[k] = j->t16_vals[idx] + bi;
            valid[k] = 1u;
            if (nv == 0u || sc[k] > max_sc) max_sc = sc[k];
            nv++;
        }
        if (nv > 0u) {
            float z = 0.0f;
            for (uint32_t k = 0u; k < K; k++) {
                if (valid[k]) {
                    p_out[k] = expf(sc[k] - max_sc);
                    z += p_out[k];
                }
            }
            const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
            for (uint32_t k = 0u; k < K; k++) {
                if (valid[k]) p_out[k] *= inv_z;
            }
        }
    }
}

static __attribute__((noinline)) int df_bellman_build_tables(
    q4_engine_ctx_t *ctx, uint32_t anchor_tok, uint32_t ndraft, uint32_t V_lm,
    int has_cb, int use_r, uint32_t nw,
    const uint32_t *t16_ids, const float *t16_vals,
    const float *hp, const float *succ_all,
    float *pred_row, float *succ_row, float *vp,
    float *p_trans, float *v_dp) {
    const uint32_t K = Q4_DF_SEL_TOP_K;
    if (ndraft == 0u) return Q4_OK;

    /* Slot 0: single predecessor p=0 (anchor_tok) */
    int rc = df_bellman_row_prob(ctx, 0u, anchor_tok, V_lm, has_cb, use_r,
                                 t16_ids, t16_vals, hp, succ_all,
                                 pred_row, succ_row, vp, p_trans);
    if (rc != Q4_OK) return rc;

    if (ndraft > 1u) {
        const q4_tensor_view_t *cb_p = df_glob(ctx, Q4_TID_DF_SEL_PRED_CB);
        if (!has_cb) {
            /* Unary-only: transition probs independent of predecessor p */
            for (uint32_t slot = 1u; slot < ndraft; slot++) {
                float row0[Q4_DF_SEL_TOP_K];
                memset(row0, 0, sizeof(row0));
                rc = df_bellman_row_prob(ctx, slot, 0u, V_lm, 0, use_r,
                                         t16_ids, t16_vals, hp, succ_all,
                                         pred_row, succ_row, vp, row0);
                if (rc != Q4_OK) return rc;
                for (uint32_t p = 0u; p < K; p++) {
                    const uint32_t pidx = (slot - 1u) * K + p;
                    float *dst = p_trans + ((size_t)slot * K + p) * K;
                    if (t16_ids[pidx] < V_lm && isfinite(t16_vals[pidx]) && t16_vals[pidx] > -FLT_MAX) {
                        memcpy(dst, row0, (size_t)K * sizeof(float));
                    } else {
                        memset(dst, 0, (size_t)K * sizeof(float));
                    }
                }
            }
        } else if (!use_r && nw > 1u && cb_p->data && succ_all && ctx->worker_dq) {
            df_bellman_trans_job_t tj;
            tj.ctx      = ctx;
            tj.cb_p     = cb_p;
            tj.t16_ids  = t16_ids;
            tj.t16_vals = t16_vals;
            tj.hp       = hp;
            tj.succ_all = succ_all;
            tj.p_trans  = p_trans;
            tj.ndraft   = ndraft;
            tj.V_lm     = V_lm;
            tj.use_r    = use_r;
            tj.err      = Q4_OK;
            q4_pool_dispatch(ctx->sess, df_bellman_trans_worker, &tj);
            if (tj.err != Q4_OK) return tj.err;
        } else {
            for (uint32_t slot = 1u; slot < ndraft; slot++) {
                for (uint32_t p = 0u; p < K; p++) {
                    const uint32_t pidx = (slot - 1u) * K + p;
                    const uint32_t ptok = t16_ids[pidx];
                    float *dst = p_trans + ((size_t)slot * K + p) * K;
                    if (ptok >= V_lm || !isfinite(t16_vals[pidx]) || t16_vals[pidx] <= -FLT_MAX) {
                        memset(dst, 0, (size_t)K * sizeof(float));
                        continue;
                    }
                    int reused = 0;
                    for (uint32_t p0 = 0u; p0 < p; p0++) {
                        const uint32_t pidx0 = (slot - 1u) * K + p0;
                        if (t16_ids[pidx0] == ptok && isfinite(t16_vals[pidx0]) && t16_vals[pidx0] > -FLT_MAX) {
                            memcpy(dst, p_trans + ((size_t)slot * K + p0) * K, (size_t)K * sizeof(float));
                            reused = 1;
                            break;
                        }
                    }
                    if (!reused) {
                        rc = df_bellman_row_prob(ctx, slot, ptok, V_lm, 1, use_r,
                                                 t16_ids, t16_vals, hp, succ_all,
                                                 pred_row, succ_row, vp, dst);
                        if (rc != Q4_OK) return rc;
                    }
                }
            }
        }
    }

    q4_df2_bellman_dp_solve(p_trans, ndraft, v_dp);
    return Q4_OK;
}

/* EG-B3 + Wave 1K/150 D4a: Exact ancestor-closed K<=8 Astra-Tree continuation-weighted
 * Bellman expansion: priority = reach_prob[u] * P(u->k) * (1 + V[d+1][k])!
 * Max expansions <= 7, max branch <= 8 -> <= 56 frontier entries (~1.5 KiB stack, 0 B heap). */
typedef struct {
    float    ev_score;
    float    reach_prob;
    float    edge_prob;
    uint32_t token_id;
    uint8_t  depth;
    uint8_t  parent_id;
    uint8_t  cand_rank;
    uint8_t  used;
} df_astra_cand_t;

static inline uint64_t df_pack_u8x8(const uint8_t v[8]) {
    uint64_t r = 0ULL;
    for (uint32_t i = 0u; i < 8u; i++) r |= ((uint64_t)v[i]) << (8u * i);
    return r;
}

static __attribute__((noinline)) int df_build_astra_tree(
    uint32_t anchor_tok, uint32_t ndraft, uint32_t V_lm,
    const uint32_t *t16_ids, const float *t16_vals,
    const float *p_trans, const float *v_dp,
    q4_df2_astra_tree_t *out) {
    memset(out, 0, sizeof(*out));
    for (uint32_t i = 0u; i < 8u; i++) out->parent[i] = 0xFFu;
    out->n_nodes       = 1u;
    out->token_id[0]   = anchor_tok;
    out->parent[0]     = 0xFFu;
    out->depth[0]      = 0u;
    out->reach_prob[0] = 1.0f;
    out->edge_prob[0]  = 1.0f;

    uint32_t k_lim = 1u + ndraft;
    if (k_lim > 8u) k_lim = 8u;
    if (ndraft == 0u || k_lim <= 1u) return Q4_OK;

    const uint32_t K = Q4_DF_SEL_TOP_K;
    const uint32_t b_lim = 8u; /* Matches max_branch=8 in build_astra_tree */
    df_astra_cand_t front[64];
    uint8_t node_cand[8];
    memset(node_cand, 0, sizeof(node_cand));
    uint32_t n_front = 0u;
    uint32_t expand_u = 0u;
    int need_expand = 1;

    while (1) {
        if (need_expand) {
            const uint32_t slot = (uint32_t)out->depth[expand_u];
            if (slot < ndraft) {
                const uint32_t p_idx = (slot == 0u) ? 0u : (uint32_t)node_cand[expand_u];
                const float *pr      = p_trans + ((size_t)slot * K + p_idx) * K;
                const float *v_nxt   = v_dp    + (size_t)(slot + 1u) * K;
                float   ev[Q4_DF_SEL_TOP_K];
                uint8_t ord[Q4_DF_SEL_TOP_K];
                uint32_t nv = 0u;
                for (uint32_t j = 0u; j < K; j++) {
                    const uint32_t idx  = slot * K + j;
                    const uint32_t cand = t16_ids[idx];
                    if (cand >= V_lm || !isfinite(t16_vals[idx]) || t16_vals[idx] <= -FLT_MAX) {
                        ev[j] = -1.0f;
                        continue;
                    }
                    ev[j] = out->reach_prob[expand_u] * pr[j] * (1.0f + v_nxt[j]);
                    ord[nv++] = (uint8_t)j;
                }
                if (nv > 0u) {
                    /* Stable descending sort by Bellman continuation EV (tie-break: pr[j], smaller j) */
                    for (uint32_t i = 1u; i < nv; i++) {
                        const uint8_t key = ord[i];
                        uint32_t pos = i;
                        while (pos > 0u &&
                               (ev[ord[pos - 1u]] < ev[key] ||
                                (ev[ord[pos - 1u]] == ev[key] && pr[ord[pos - 1u]] < pr[key]))) {
                            ord[pos] = ord[pos - 1u];
                            pos--;
                        }
                        ord[pos] = key;
                    }

                    uint32_t seen[8];
                    uint32_t n_seen = 0u;
                    const uint32_t lim = (nv < b_lim) ? nv : b_lim;
                    for (uint32_t oi = 0u; oi < lim && n_front < 64u; oi++) {
                        const uint32_t j   = (uint32_t)ord[oi];
                        const uint32_t tok = t16_ids[slot * K + j];
                        int dup = 0;
                        for (uint32_t si = 0u; si < n_seen; si++) {
                            if (seen[si] == tok) { dup = 1; break; }
                        }
                        if (dup) continue;
                        if (n_seen < 8u) seen[n_seen++] = tok;
                        df_astra_cand_t *fc = &front[n_front++];
                        fc->ev_score   = ev[j];
                        fc->edge_prob  = pr[j];
                        fc->reach_prob = out->reach_prob[expand_u] * pr[j];
                        fc->token_id   = tok;
                        fc->depth      = (uint8_t)(slot + 1u);
                        fc->parent_id  = (uint8_t)expand_u;
                        fc->cand_rank  = (uint8_t)j;
                        fc->used       = 0u;
                    }
                }
            }
            need_expand = 0;
        }

        if (out->n_nodes >= k_lim) break;

        /* Continuation-weighted best-first pop: key = (-ev_score, -reach_prob, depth, parent_id, cand_rank) */
        int best_i = -1;
        for (uint32_t fi = 0u; fi < n_front; fi++) {
            if (front[fi].used) continue;
            if (best_i < 0) {
                best_i = (int)fi;
            } else {
                const df_astra_cand_t *a = &front[fi];
                const df_astra_cand_t *b = &front[best_i];
                int better = 0;
                if (a->ev_score > b->ev_score) {
                    better = 1;
                } else if (a->ev_score == b->ev_score) {
                    if (a->reach_prob > b->reach_prob) {
                        better = 1;
                    } else if (a->reach_prob == b->reach_prob) {
                        if (a->depth < b->depth) better = 1;
                        else if (a->depth == b->depth) {
                            if (a->parent_id < b->parent_id) better = 1;
                            else if (a->parent_id == b->parent_id && a->cand_rank < b->cand_rank) better = 1;
                        }
                    }
                }
                if (better) best_i = (int)fi;
            }
        }
        if (best_i < 0) break;

        df_astra_cand_t *pick = &front[best_i];
        pick->used = 1u;
        const uint32_t nid = out->n_nodes++;
        out->token_id[nid]   = pick->token_id;
        out->parent[nid]     = pick->parent_id;
        out->depth[nid]      = pick->depth;
        out->reach_prob[nid] = pick->reach_prob;
        out->edge_prob[nid]  = pick->edge_prob;
        node_cand[nid]       = pick->cand_rank;

        if (out->n_nodes < k_lim && (uint32_t)pick->depth < ndraft) {
            expand_u    = nid;
            need_expand = 1;
        }
    }
    return Q4_OK;
}

static void sp_write_astra_outputs(const q4_cmd_t *cmd, q4_cpl_t *cpl,
                                   const q4_df2_astra_tree_t *astra, uint32_t ndraft) {
    const uint32_t k_tree = (astra->n_nodes >= 1u && astra->n_nodes <= 8u) ? astra->n_nodes : 1u;
    const uint32_t n_out  = k_tree - 1u;

    if (cmd->out_tokens_vaddr != 0ULL) {
        uint32_t *dst = (uint32_t *)(uintptr_t)cmd->out_tokens_vaddr;
        for (uint32_t i = 0u; i < ndraft; i++) {
            dst[i] = (i < n_out) ? astra->token_id[i + 1u] : 0u;
        }
    }
    if (cmd->top16_vals_vaddr != 0ULL) {
        float *dst = (float *)(uintptr_t)cmd->top16_vals_vaddr;
        for (uint32_t i = 0u; i < ndraft; i++) {
            dst[i] = (i < n_out) ? astra->reach_prob[i + 1u] : 0.0f;
        }
    }
    if (cmd->aux_vaddr != 0ULL) {
        q4_io_ctrl_slab_t *ioc = (q4_io_ctrl_slab_t *)(uintptr_t)cmd->aux_vaddr;
        ioc->hdr.flags      |= Q4_IO_CTRL_FLAG_ASTRA_TREE;
        ioc->hdr.draft_n_out = k_tree;
        for (uint32_t i = 0u; i < 8u; i++) {
            if (i < k_tree) {
                ioc->hdr.tree_parent[i] = astra->parent[i];
                ioc->hdr.tree_depth[i]  = astra->depth[i];
                ioc->tokens_in[i]       = astra->token_id[i];
                ioc->draft_toks_top1[i] = astra->token_id[i];
                ioc->draft_toks_top2[i] = 0u;
                ioc->draft_p1_f16[i]    = q4_f32_to_f16_bits(astra->reach_prob[i]);
                ioc->draft_p2_f16[i]    = q4_f32_to_f16_bits(astra->edge_prob[i]);
            } else {
                ioc->hdr.tree_parent[i] = 0xFFu;
                ioc->hdr.tree_depth[i]  = 0u;
                ioc->tokens_in[i]       = 0u;
                ioc->draft_toks_top1[i] = 0u;
                ioc->draft_toks_top2[i] = 0u;
                ioc->draft_p1_f16[i]    = 0u;
                ioc->draft_p2_f16[i]    = 0u;
            }
        }
    }
    if (cpl) {
        cpl->n_out       = n_out;
        cpl->flags      |= Q4_CPL_FLAG_GREEDY_INLINE | Q4_CPL_FLAG_ASTRA_TREE;
        cpl->out_val[0]  = df_pack_u8x8(astra->parent);
        cpl->out_val[1]  = df_pack_u8x8(astra->depth);
        cpl->out_val[2]  = (uint64_t)k_tree;
        cpl->out_val[3]  = (n_out > 0u) ? (uint64_t)astra->token_id[n_out]
                                        : (uint64_t)astra->token_id[0];
        for (uint32_t i = 0u; i < 8u; i++) {
            if (i < n_out) {
                cpl->greedy_toks[i]     = astra->token_id[i + 1u];
                cpl->greedy_top1_f16[i] = q4_f32_to_f16_bits(astra->reach_prob[i + 1u]);
            } else {
                cpl->greedy_toks[i]     = 0u;
                cpl->greedy_top1_f16[i] = 0u;
            }
        }
    }
}

int q4_spec_dflash2_dspark_conf(q4_engine_ctx_t *ctx, const float *fn_draft,
                                uint32_t ndraft, uint32_t step_flags,
                                float *conf_logits_out, float *conf_probs_out) {
    if (!ctx || !ctx->ready || !ctx->df_hdr || !fn_draft ||
        ndraft == 0u || ndraft > Q4_DF_MAX_DRAFT_B16) {
        return Q4_ERR_INVALID_ARG;
    }
    const q4_tensor_view_t *w_norm  = df_glob(ctx, Q4_TID_DF_V8_CONF_NORM);
    const q4_tensor_view_t *w_in_w  = df_glob(ctx, Q4_TID_DF_V8_CONF_IN_W);
    const q4_tensor_view_t *w_in_b  = df_glob(ctx, Q4_TID_DF_V8_CONF_IN_B);
    const q4_tensor_view_t *w_out_w = df_glob(ctx, Q4_TID_DF_V8_CONF_OUT_W);
    const q4_tensor_view_t *w_out_b = df_glob(ctx, Q4_TID_DF_V8_CONF_OUT_B);
    const q4_tensor_view_t *w_ctemp = df_glob(ctx, Q4_TID_DF_V8_CONF_CAL_TEMP);
    const q4_tensor_view_t *w_cbias = df_glob(ctx, Q4_TID_DF_V8_CONF_CAL_BIAS);
    if (!w_norm->data || !w_in_w->data || !w_out_w->data) {
        return Q4_ERR_NOT_INIT;
    }
    const uint32_t hc = w_in_w->n_rows;
    const uint64_t norm_elems = (uint64_t)w_norm->k_cols * (uint64_t)(w_norm->n_rows ? w_norm->n_rows : 1u);
    const uint64_t outw_elems = (uint64_t)w_out_w->k_cols * (uint64_t)(w_out_w->n_rows ? w_out_w->n_rows : 1u);
    const uint64_t inb_elems  = w_in_b->data
        ? ((uint64_t)w_in_b->k_cols * (uint64_t)(w_in_b->n_rows ? w_in_b->n_rows : 1u))
        : (uint64_t)hc;
    if (hc == 0u || hc > 1024u || w_in_w->k_cols != Q4_HIDDEN_SIZE ||
        norm_elems < (uint64_t)Q4_HIDDEN_SIZE || outw_elems < (uint64_t)hc ||
        inb_elems < (uint64_t)hc) {
        return Q4_ERR_INVALID_ARG;
    }

    const float eps   = (ctx->df_hdr->rms_norm_eps > 0.0f) ? ctx->df_hdr->rms_norm_eps : 1e-6f;
    const int   p1    = (ctx->df_hdr->flags & Q4_DF_FLAG_NORM_PLUS_ONE) ? 1 : 0;
    const int   use_r = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;

    float cal_log_temp = 0.0f;
    float cal_bias     = 0.0f;
    float out_bias     = 0.0f;
    if (w_ctemp->data) q4_tensor_load_f32(w_ctemp, &cal_log_temp, 1u);
    if (w_cbias->data) q4_tensor_load_f32(w_cbias, &cal_bias, 1u);
    if (w_out_b->data) q4_tensor_load_f32(w_out_b, &out_bias, 1u);
    if (cal_log_temp < -2.0f) cal_log_temp = -2.0f;
    if (cal_log_temp >  2.0f) cal_log_temp =  2.0f;
    const float inv_cal_temp = 1.0f / expf(cal_log_temp);

    const size_t scratch_fl = 3u * Q4_HIDDEN_SIZE + 3u * (size_t)hc;
    float *scratch = (float *)sp_alloc128(scratch_fl * sizeof(float));
    if (!scratch) return Q4_ERR_INTERNAL;
    float *cnw    = scratch;
    float *xn     = cnw    + Q4_HIDDEN_SIZE;
    float *in_row = xn     + Q4_HIDDEN_SIZE;
    float *in_b   = in_row + Q4_HIDDEN_SIZE;
    float *out_w  = in_b   + hc;
    float *hid    = out_w  + hc;

    q4_tensor_load_f32(w_norm, cnw, Q4_HIDDEN_SIZE);
    memset(in_b, 0, (size_t)hc * sizeof(float));
    if (w_in_b->data) q4_tensor_load_f32(w_in_b, in_b, hc);
    q4_tensor_load_f32(w_out_w, out_w, hc);

    const int in_is_f32 = (w_in_w->qtype == Q4_QT_F32 && w_in_w->layout_mode == Q4_LAYOUT_ROW_MAJOR) ? 1 : 0;
    const float *in_f32 = in_is_f32 ? (const float *)w_in_w->data : NULL;
    const uint32_t in_qmode = w_in_w->flags & Q4_QMODE_MASK;

    for (uint32_t i = 0u; i < ndraft; i++) {
        q4_rms_norm_f32(xn, fn_draft + (size_t)i * Q4_HIDDEN_SIZE, cnw,
                        Q4_HIDDEN_SIZE, eps, p1, use_r);
        for (uint32_t j = 0u; j < hc; j++) {
            const float *rw = in_f32 ? (in_f32 + (size_t)j * Q4_HIDDEN_SIZE) : in_row;
            if (!in_f32) {
                int rc_r = q4_dequant_row_ref(w_in_w->qtype, w_in_w->layout_mode, in_qmode,
                                              w_in_w->scale_exp_bias, w_in_w->data,
                                              w_in_w->plane_off, j, Q4_HIDDEN_SIZE, in_row);
                if (rc_r != Q4_OK) {
                    free(scratch);
                    return rc_r;
                }
            }
            float dot = 0.0f;
#ifdef __hexagon__
            if (!use_r && (((uintptr_t)rw | (uintptr_t)xn) & 127u) == 0u) {
                dot = q4_hvx_dot_f32_f32_v81(rw, xn, Q4_HIDDEN_SIZE);
            } else
#endif
            {
                for (uint32_t d = 0u; d < Q4_HIDDEN_SIZE; d++) dot += rw[d] * xn[d];
            }
            hid[j] = sp_silu(dot + in_b[j]);
        }
        float raw = out_bias;
        for (uint32_t j = 0u; j < hc; j++) raw += out_w[j] * hid[j];
        const float logit = raw * inv_cal_temp + cal_bias;
        if (conf_logits_out) conf_logits_out[i] = logit;
        if (conf_probs_out)  conf_probs_out[i]  = sp_sigmoid(logit);
    }

    free(scratch);
    return Q4_OK;
}

static int df_block_ref_impl(q4_engine_ctx_t *ctx, const float *blk_embd,
                             uint32_t anchor_pos, uint32_t anchor_tok,
                             uint32_t ndraft, uint32_t step_flags,
                             float *fn_out, uint32_t *draft_toks_out,
                             float *draft_probs_out, q4_df2_top2_out_t *top2_out,
                             q4_df2_astra_tree_t *astra_out,
                             float *unary_logits_out, int shrink_b) {
    if (!ctx || !ctx->ready || !ctx->df_hdr || !ctx->state->df_kv_ring_vaddr || !blk_embd) {
        return Q4_ERR_NOT_INIT;
    }
    if (df_v50_validate_runtime_contract(ctx) != Q4_OK) {
        return Q4_ERR_INVALID_ARG;
    }
    if (ndraft == 0u) ndraft = Q4_DF_MAX_DRAFT;
    if (ndraft > Q4_DF_MAX_DRAFT_B16) ndraft = Q4_DF_MAX_DRAFT_B16;
    const uint32_t B = df_block_size_for_ndraft(ndraft, shrink_b);

    const float eps   = (ctx->df_hdr->rms_norm_eps > 0.0f) ? ctx->df_hdr->rms_norm_eps : 1e-6f;
    const float scale = (ctx->df_hdr->attn_scale > 0.0f) ? ctx->df_hdr->attn_scale : 0.08838834764831845f;
    const float omul  = (ctx->df_hdr->output_multiplier > 0.0f) ? ctx->df_hdr->output_multiplier : 1.0f;
    const int   p1    = (ctx->df_hdr->flags & Q4_DF_FLAG_NORM_PLUS_ONE) ? 1 : 0;
    const int   use_r = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    const uint32_t n_layers = ctx->df_hdr->n_layers ? ctx->df_hdr->n_layers : Q4_DF_LAYERS;
    const uint32_t inter    = ctx->df_hdr->intermediate_size ? ctx->df_hdr->intermediate_size : Q4_DF_INTER_SIZE;
    const uint32_t ring_cap = q4_df_state_ring_cap(ctx->state);
    const uint32_t n_sinks  = q4_df_state_sink_tokens(ctx->state);
    const int64_t  win      = (int64_t)q4_df_state_sliding_window(ctx->state, ctx->df_hdr->sliding_window);
    const uint64_t ep_hi    = (uint64_t)ctx->state->df_epoch << 32;

    /* Arm 21b + v4.1 B<=16: Single reusable 128B-aligned arena in ctx->buf_df_arena
     * (0 B extra RAM for B=8, grows dynamically to B<=16 only when ndraft > 7!). */
    const size_t n_b2k   = (size_t)B * 2048u;
    const size_t n_b512  = (size_t)B * 512u;
    const size_t n_b256  = (size_t)B * 256u;
    const size_t n_bint  = ((size_t)B * inter + 31u) & ~(size_t)31u;
    const size_t n_t16   = (B > Q4_DF_BLOCK_SIZE) ? 256u : 128u;
    const size_t n_hp    = (size_t)(B - 1u) * Q4_DF_SEL_RANK;
    const size_t tot_fl  = df_arena_floats_for_b(ctx, B);
    float *df_arena = df_ensure_arena(ctx, tot_fl);
    if (!df_arena) return Q4_ERR_INTERNAL;
    float    *H        = df_arena;
    float    *xn       = H        + n_b2k;
    float    *xc       = xn       + n_b2k;
    float    *q_blk    = xc       + n_b2k;
    float    *ao       = q_blk    + n_b2k;
    float    *o_proj   = ao       + n_b2k;
    float    *dyn      = o_proj   + n_b2k;
    float    *k_blk    = dyn      + n_b512;
    float    *v_blk    = k_blk    + n_b256;
    float    *mg       = v_blk    + n_b256;
    float    *mu       = mg       + n_bint;
    float    *base_w   = mu       + n_bint;
    float    *lnw      = base_w   + 8192u;
    float    *qnw      = lnw      + 2048u;
    float    *knw      = qnw      + 128u;
    uint32_t *t16_ids  = (uint32_t *)(knw + 128u);
    float    *t16_vals = (float *)(t16_ids + n_t16);
    float    *hp       = t16_vals + n_t16;
    float    *pred_row = hp       + n_hp;
    float    *succ_row = pred_row + 256u;
    float    *vp       = succ_row + 256u;
    float    *acc_ref  = vp       + 256u;
    float    *df_c_all = acc_ref  + 128u;
    float    *df_s_all = df_c_all + (size_t)B * 64u;

    if (H != blk_embd) {
        memmove(H, blk_embd, (size_t)B * 2048u * sizeof(float));
    }

    const uint32_t nw = q4_session_n_workers(ctx->sess);
    const int64_t s = (int64_t)anchor_pos;
    const int64_t j_lo = (s - (win - 1) > 0) ? (s - (win - 1)) : 0;

    /* Wave-2 W2-4B: Hoist RoPE sin/cos outside the 5-layer loop (5x fewer trig calls, 0-ULP!). */
    if (n_layers > 0u) {
        for (uint32_t b = 0u; b < B; b++) {
            const int32_t bp = (int32_t)(anchor_pos + b);
            q4_rope_neox_sincos_f32(Q4_DF_ROTARY_DIM, ctx->df_inv_freq, bp, bp, bp, 0,
                                    df_c_all + (size_t)b * 64u,
                                    df_s_all + (size_t)b * 64u, use_r);
        }
    }

    /* Layer 0 input_layernorm (fused into layer 0 df_attn_submk when eligible, else standalone!) */
    uint32_t pending_pre_mode = 0u;
    const float *pending_mlp_fin = NULL;
    if (n_layers > 0u) {
#ifdef __hexagon__
        if (df_layer_can_attn_submk(ctx, 0u, B, use_r, step_flags)) {
            pending_pre_mode = DF_ATTN_PRE_L0_NORM;
        } else
#endif
        {
            const float *lnw0_p = df_load_or_view_f32(df_lay(ctx, 0u, Q4_TID_DF_INPUT_LN), lnw, 2048u);
            if (!use_r && nw > 1u) {
                df_rmsnorm_job_t nj = { xn, H, lnw0_p, B, 2048u, eps, p1, 0 };
                q4_pool_dispatch(ctx->sess, df_rmsnorm_worker, &nj);
            } else {
                for (uint32_t b = 0u; b < B; b++) {
                    q4_rms_norm_f32(xn + (size_t)b * 2048u, H + (size_t)b * 2048u, lnw0_p, 2048u, eps, p1, use_r);
                }
            }
        }
    }

    for (uint32_t l = 0u; l < n_layers; l++) {
        const float *attn_base_p = df_load_or_view_f32(df_lay(ctx, l, Q4_TID_DF_ATTN_CONV_BASE), base_w, 8192u);
        const float *qnw_p       = df_load_or_view_f32(df_lay(ctx, l, Q4_TID_DF_Q_NORM), qnw, 128u);
        const float *knw_p       = df_load_or_view_f32(df_lay(ctx, l, Q4_TID_DF_K_NORM), knw, 128u);
        int attn_submk_done = 0;

#ifdef __hexagon__
        if (df_layer_can_attn_submk(ctx, l, B, use_r, step_flags)) {
            const float *lnw_cur_p = (pending_pre_mode != DF_ATTN_PRE_NONE)
                ? df_load_or_view_f32(df_lay(ctx, l, Q4_TID_DF_INPUT_LN), lnw, 2048u)
                : NULL;
            uint8_t *attn_l1d = (pending_pre_mode == DF_ATTN_PRE_PREV_MLP_FIN)
                ? (uint8_t *)mg
                : (uint8_t *)o_proj;
            int arc = df_attn_submk_run(ctx, l, B, H, xn, xc, q_blk, ao, o_proj, dyn,
                                        k_blk, v_blk, attn_l1d, pending_pre_mode, lnw_cur_p,
                                        pending_mlp_fin, attn_base_p, qnw_p, knw_p,
                                        df_c_all, df_s_all, ring_cap, n_sinks,
                                        s, j_lo, win, ep_hi, eps, scale, p1, nw);
            if (arc != Q4_OK) return arc;
            pending_pre_mode = DF_ATTN_PRE_NONE;
            pending_mlp_fin  = NULL;
            attn_submk_done  = 1;
        }
#endif
        if (!attn_submk_done) {
            (void)pending_pre_mode;
            (void)pending_mlp_fin;
            /* 2. attention_conv prepare */
            q4_linear_f32(ctx, df_lay(ctx, l, Q4_TID_DF_ATTN_CONV_PROJ), xn, B, 0u, 512u, step_flags, dyn, 512u);
#ifdef __hexagon__
            if (!use_r) {
                df_conv2_job_t cj = { xn, dyn, attn_base_p, NULL, xc, 0u, B };
                if (nw > 1u) {
                    q4_pool_dispatch(ctx->sess, df_conv2_worker, &cj);
                } else {
                    df_conv2_worker(&cj, 0u, 1u);
                }
            } else
#endif
            {
                df_conv2(xn, dyn, 0u, attn_base_p, NULL, xc, B);
            }

            /* 3. Q, K, V projections (shared FWHT-64 + single Q8_G64 quant across Q+K+V!) + QK norm + full RoPE-128 */
            const q4_tensor_view_t *w_q = df_lay(ctx, l, Q4_TID_DF_Q_PROJ);
            const q4_tensor_view_t *w_k = df_lay(ctx, l, Q4_TID_DF_K_PROJ);
            const q4_tensor_view_t *w_v = df_lay(ctx, l, Q4_TID_DF_V_PROJ);
#ifdef __hexagon__
            if (!use_r && !ctx->dma_busy_moe && B <= ctx->act_q8_cap_k &&
                ctx->act_q8_buf && ctx->act_d_buf && ctx->act_sum_buf &&
                df_can_tile32_full(w_q, 2048u) &&
                df_can_tile32_full(w_k, 2048u) &&
                df_can_tile32_full(w_v, 2048u) &&
                df_fwht_params_match(w_q, w_k) &&
                df_fwht_params_match(w_q, w_v)) {
                const int8_t *xq = NULL; const float *xd = NULL; const int32_t *xs = NULL;
                q4_prepare_act_t32_g64(ctx, w_q, xc, B, step_flags, &xq, &xd, &xs, 0);
                if (xq && xd && xs) {
                    q4_linear_t32_prequant_f32(ctx, w_q, 0u, 2048u, xq, xd, xs, B, step_flags, q_blk, 2048u);
                    q4_linear_t32_prequant_f32(ctx, w_k, 0u, 256u,  xq, xd, xs, B, step_flags, k_blk, 256u);
                    q4_linear_t32_prequant_f32(ctx, w_v, 0u, 256u,  xq, xd, xs, B, step_flags, v_blk, 256u);
                } else {
                    q4_linear_f32(ctx, w_q, xc, B, 0u, 2048u, step_flags, q_blk, 2048u);
                    q4_linear_pair_shared_x(ctx,
                                            w_k, 256u, k_blk, 256u,
                                            w_v, 256u, v_blk, 256u,
                                            xc, B, step_flags);
                }
            } else
#endif
            {
                q4_linear_f32(ctx, w_q, xc, B, 0u, 2048u, step_flags, q_blk, 2048u);
                q4_linear_pair_shared_x(ctx,
                                        w_k, 256u, k_blk, 256u,
                                        w_v, 256u, v_blk, 256u,
                                        xc, B, step_flags);
            }

            if (!use_r && nw > 1u) {
                df_qk_norm_rope_job_t qrj = { df_c_all, df_s_all, q_blk, k_blk, qnw_p, knw_p, B, eps, p1, 0 };
                q4_pool_dispatch(ctx->sess, df_qk_norm_rope_worker, &qrj);
            } else {
                df_qk_norm_rope_job_t qrj = { df_c_all, df_s_all, q_blk, k_blk, qnw_p, knw_p, B, eps, p1, use_r };
                df_qk_norm_rope_worker(&qrj, 0u, 1u);
            }

            /* 4. Sliding-window context + pinned BOS sinks + bidirectional block attention (online softmax) */
#ifdef __hexagon__
            if (!use_r && ctx->worker_dq) {
                df_swa_job_t swj;
                swj.ctx      = ctx;
                swj.layer    = l;
                swj.B        = B;
                swj.ring_cap = ring_cap;
                swj.n_sinks  = n_sinks;
                swj.s        = s;
                swj.j_lo     = j_lo;
                swj.win      = win;
                swj.ep_hi    = ep_hi;
                swj.scale    = scale;
                swj.q_blk    = q_blk;
                swj.k_blk    = k_blk;
                swj.v_blk    = v_blk;
                swj.ao       = ao;
                q4_submk_barrier_init(&swj.bar);
                q4_pool_dispatch(ctx->sess, df_swa_gqa8_worker, &swj);
                {
                    const int berr = __atomic_load_n(&swj.bar.err_code, __ATOMIC_ACQUIRE);
                    if (berr != Q4_OK) return berr;
                }
            } else
#endif
            for (uint32_t b = 0u; b < B; b++) {
                int64_t min_j = s + (int64_t)b - win + 1; /* strictly j > s + b - win */
                if (min_j < j_lo) min_j = j_lo;
                const int64_t sink_end = (n_sinks > 0u && min_j > 0)
                                       ? ((min_j < (int64_t)n_sinks) ? min_j : (int64_t)n_sinks)
                                       : 0;
                for (uint32_t h = 0u; h < Q4_DF_HEADS_Q; h++) {
                    uint32_t kh = h >> 3;
                    const float *qh = q_blk + (size_t)b * 2048u + h * 128u;
                    float m_max = -FLT_MAX, l_sum = 0.0f;
                    memset(acc_ref, 0, 128u * sizeof(float));

                    /* Pinned BOS sink keys j in [0 .. min(min_j, n_sinks) - 1] (empty when pos < win) */
                    for (int64_t j = 0; j < sink_end; j++) {
                        const uint32_t slot = (uint32_t)j;
                        if (ctx->df_ring_tags[slot] != (ep_hi | (uint64_t)j)) continue;
                        const uint16_t *kp = df_ring_ptr(ctx->state, l, 0u, slot, kh);
                        const uint16_t *vp_kv = df_ring_ptr(ctx->state, l, 1u, slot, kh);
                        float dot = 0.0f;
                        for (uint32_t d = 0u; d < 128u; d++) dot += qh[d] * q4_f16_to_f32_bits(kp[d]);
                        float sc = dot * scale;
                        if (sc > m_max) {
                            float ep = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - sc);
                            l_sum = l_sum * ep + 1.0f;
                            for (uint32_t d = 0u; d < 128u; d++) {
                                acc_ref[d] = acc_ref[d] * ep + q4_f16_to_f32_bits(vp_kv[d]);
                            }
                            m_max = sc;
                        } else {
                            float p = expf(sc - m_max);
                            l_sum += p;
                            for (uint32_t d = 0u; d < 128u; d++) {
                                acc_ref[d] += p * q4_f16_to_f32_bits(vp_kv[d]);
                            }
                        }
                    }
                    /* Valid sliding-window context keys j in [min_j .. s-1] */
                    for (int64_t j = min_j; j < s; j++) {
                        const uint32_t slot = q4_df_ring_slot((uint32_t)j, ring_cap, n_sinks);
                        if (ctx->df_ring_tags[slot] != (ep_hi | (uint64_t)j)) continue;
                        const uint16_t *kp = df_ring_ptr(ctx->state, l, 0u, slot, kh);
                        const uint16_t *vp_kv = df_ring_ptr(ctx->state, l, 1u, slot, kh);
                        float dot = 0.0f;
                        for (uint32_t d = 0u; d < 128u; d++) dot += qh[d] * q4_f16_to_f32_bits(kp[d]);
                        float sc = dot * scale;
                        if (sc > m_max) {
                            float ep = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - sc);
                            l_sum = l_sum * ep + 1.0f;
                            for (uint32_t d = 0u; d < 128u; d++) {
                                acc_ref[d] = acc_ref[d] * ep + q4_f16_to_f32_bits(vp_kv[d]);
                            }
                            m_max = sc;
                        } else {
                            float p = expf(sc - m_max);
                            l_sum += p;
                            for (uint32_t d = 0u; d < 128u; d++) {
                                acc_ref[d] += p * q4_f16_to_f32_bits(vp_kv[d]);
                            }
                        }
                    }
                    /* All B block keys (bidirectional!) */
                    for (uint32_t bk = 0u; bk < B; bk++) {
                        const float *kp = k_blk + (size_t)bk * 256u + kh * 128u;
                        const float *vp_kv = v_blk + (size_t)bk * 256u + kh * 128u;
                        float dot = 0.0f;
                        for (uint32_t d = 0u; d < 128u; d++) dot += qh[d] * kp[d];
                        float sc = dot * scale;
                        if (sc > m_max) {
                            float ep = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - sc);
                            l_sum = l_sum * ep + 1.0f;
                            for (uint32_t d = 0u; d < 128u; d++) acc_ref[d] = acc_ref[d] * ep + vp_kv[d];
                            m_max = sc;
                        } else {
                            float p = expf(sc - m_max);
                            l_sum += p;
                            for (uint32_t d = 0u; d < 128u; d++) acc_ref[d] += p * vp_kv[d];
                        }
                    }
                    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
                    float *dst = ao + (size_t)b * 2048u + h * 128u;
                    for (uint32_t d = 0u; d < 128u; d++) dst[d] = acc_ref[d] * inv_l;
                }
            }
        }

        /* 5+6. Wave-2 W2-4B: Fused Post-Attention Sub-MK (o_proj + conv2_rmsnorm + mlp_conv_proj + conv2(mlp))! */
        const float *post_lnw_p = df_load_or_view_f32(df_lay(ctx, l, Q4_TID_DF_POST_ATTN_LN), lnw, 2048u);
        const float *mlp_base_p = NULL;
        int post_attn_submk_done = 0;
#ifdef __hexagon__
        if (df_layer_can_post_attn_submk(ctx, l, B, use_r, step_flags)) {
            /* If attn_base_p lived in base_w (non-F32 conv weights), preserve attn_fin_base
             * in dead mu (4096 f32 <= n_bint) before loading mlp_base_p into base_w! */
            const float *attn_fin_p = attn_base_p + 4096u;
            const q4_tensor_view_t *tv_mlp_base = df_lay(ctx, l, Q4_TID_DF_MLP_CONV_BASE);
            if (attn_base_p == base_w && n_bint >= 4096u) {
                memcpy(mu, attn_fin_p, 4096u * sizeof(float));
                attn_fin_p = mu;
                mlp_base_p = df_load_or_view_f32(tv_mlp_base, base_w, 8192u);
            } else if (attn_base_p != base_w) {
                mlp_base_p = df_load_or_view_f32(tv_mlp_base, base_w, 8192u);
            }
            if (mlp_base_p != NULL) {
                int prc = df_post_attn_submk_run(ctx, l, B, H, xn, xc, ao, o_proj, dyn,
                                                 (uint8_t *)q_blk, attn_fin_p, post_lnw_p,
                                                 mlp_base_p, eps, p1, nw);
                if (prc != Q4_OK) return prc;
                post_attn_submk_done = 1;
            }
        }
#endif
        if (!post_attn_submk_done) {
            q4_linear_f32(ctx, df_lay(ctx, l, Q4_TID_DF_O_PROJ), ao, B, 0u, 2048u, step_flags, o_proj, 2048u);
            {
                df_conv2_rmsnorm_job_t fj = { o_proj, dyn, attn_base_p + 4096u, H, xn, post_lnw_p, 256u, B, eps, p1, use_r };
                if (!use_r && nw > 1u) {
                    q4_pool_dispatch(ctx->sess, df_conv2_rmsnorm_worker, &fj);
                } else {
                    df_conv2_rmsnorm_worker(&fj, 0u, 1u);
                }
            }
            q4_linear_f32(ctx, df_lay(ctx, l, Q4_TID_DF_MLP_CONV_PROJ), xn, B, 0u, 512u, step_flags, dyn, 512u);
            mlp_base_p = df_load_or_view_f32(df_lay(ctx, l, Q4_TID_DF_MLP_CONV_BASE), base_w, 8192u);
#ifdef __hexagon__
            if (!use_r) {
                df_conv2_job_t cj = { xn, dyn, mlp_base_p, NULL, xc, 0u, B };
                if (nw > 1u) {
                    q4_pool_dispatch(ctx->sess, df_conv2_worker, &cj);
                } else {
                    df_conv2_worker(&cj, 0u, 1u);
                }
            } else
#endif
            {
                df_conv2(xn, dyn, 0u, mlp_base_p, NULL, xc, B);
            }
        }

        /* 7. SwiGLU MLP:
         *    - Gate A.4 (v4.1) + Wave-2 W2-4B: Unified single-pass k8 HVX fused SwiGLU+FWHT64+Q8_G64
         *      handles BOTH ET_N/2=64 interleaved packs (gu_il64 == 1) AND shipped non-interleaved
         *      packs (gu_il64 == 0, separate w_gate + w_up via 4-slot uDMA 2+cur->cur), eliminating
         *      100% of mg/mu DDR traffic (-3.84 MiB/draft) and 15 pool wakeups/draft! */
        {
            const q4_tensor_view_t *w_gate = df_lay(ctx, l, Q4_TID_DF_GATE_PROJ);
            const q4_tensor_view_t *w_up   = df_lay(ctx, l, Q4_TID_DF_UP_PROJ);
            const q4_tensor_view_t *w_dn   = df_lay(ctx, l, Q4_TID_DF_DOWN_PROJ);
            const int gu_il64 = df_is_gate_up_interleaved_64(ctx, w_gate, inter);
            int fused_gu64_done = 0;

#ifdef __hexagon__
            const int can_gu_il = gu_il64 && df_can_t32_w4q8_2048(w_gate, 2u * inter);
            const int can_gu_sp = !gu_il64 &&
                                  df_can_t32_w4q8_2048(w_gate, inter) &&
                                  df_can_t32_w4q8_2048(w_up,   inter) &&
                                  w_gate->qtype == w_up->qtype &&
                                  df_fwht_params_match(w_gate, w_up);
            if ((can_gu_il || can_gu_sp) && !use_r && !ctx->dma_busy_moe &&
                !(step_flags & Q4_STEP_FLAG_HMX_DENSE_LOW_M) &&
                (B < 16u || !(step_flags & Q4_STEP_FLAG_USE_HMX)) &&
                ctx->worker_dq && ctx->act_q8_buf && ctx->act_d_buf && ctx->act_sum_buf &&
                B <= ctx->act_q8_cap_k && inter <= 12288u && (inter & 63u) == 0u &&
                df_can_tile32_full(w_dn, inter) &&
                (w_dn->fwht_block_size == 0u || w_dn->fwht_block_size == 64u)) {
                /* ao & o_proj are 128B-aligned and completely dead during Step 7! */
                int grc = df_gu64_swiglu_q8_run(ctx, w_gate, can_gu_sp ? w_up : NULL, w_dn,
                                                xc, ao, (uint8_t *)o_proj,
                                                B, inter, step_flags, nw);
                if (grc != Q4_OK) return grc;
                q4_linear_t32_prequant_f32(ctx, w_dn, 0u, 2048u,
                                           ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf,
                                           B, step_flags, o_proj, 2048u);
                fused_gu64_done = 1;
            }
#endif
            if (!fused_gu64_done) {
                if (gu_il64) {
                    /* Portable C11 / host-ref / non-W4Q8 fallback for ET_N/2=64 interleaved packs. */
                    const uint32_t n_blk64 = inter >> 6;
                    for (uint32_t g = 0u; g < n_blk64; g++) {
                        q4_linear_f32(ctx, w_gate, xc, B, g * 128u,       64u, step_flags,
                                      mg + (size_t)g * 64u, inter);
                        q4_linear_f32(ctx, w_gate, xc, B, g * 128u + 64u, 64u, step_flags,
                                      mu + (size_t)g * 64u, inter);
                    }
                } else {
                    q4_linear_pair_shared_x(ctx,
                                            w_gate, inter, mg, inter,
                                            w_up,   inter, mu, inter,
                                            xc, B, step_flags);
                }
#ifdef __hexagon__
                if (!use_r && !ctx->dma_busy_moe &&
                    ctx->act_q8_buf && ctx->act_d_buf && ctx->act_sum_buf &&
                    B <= ctx->act_q8_cap_k &&
                    df_can_tile32_full(w_dn, inter) &&
                    (w_dn->fwht_block_size == 0u || w_dn->fwht_block_size == 64u) &&
                    (((uintptr_t)mg | (uintptr_t)mu) & 127u) == 0u) {
                    df_swiglu_q8_job_t sj = {
                        mg, mu, ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf,
                        B, inter, w_dn->fwht_block_size, w_dn->flags, w_dn->fwht_seed
                    };
                    if (B >= 2u && nw > 1u) {
                        q4_pool_dispatch(ctx->sess, df_swiglu_q8_worker, &sj);
                    } else {
                        df_swiglu_q8_worker(&sj, 0u, 1u);
                    }
                    q4_linear_t32_prequant_f32(ctx, w_dn, 0u, 2048u,
                                               ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf,
                                               B, step_flags, o_proj, 2048u);
                } else
#endif
                {
#ifdef __hexagon__
                    if (!use_r && nw > 1u) {
                        df_silu_job_t sj = { mg, mu, B * inter };
                        q4_pool_dispatch(ctx->sess, df_silu_mul_worker, &sj);
                    } else if (!use_r && ((B * inter) & 31u) == 0u &&
                               ((uintptr_t)mg & 127u) == 0u && ((uintptr_t)mu & 127u) == 0u) {
                        q4_hvx_silu_mul_f32_v81(mg, mu, B * inter);
                    } else
#endif
                    {
                        for (size_t i = 0; i < (size_t)B * inter; i++) mg[i] = sp_silu(mg[i]) * mu[i];
                    }
                    q4_linear_f32(ctx, w_dn, mg, B, 0u, 2048u, step_flags, o_proj, 2048u);
                }
            }
        }
        /* Wave 1K/150 D2b + Wave-2 W2-4B: FUSED (mlp_conv finish + residual H + next input_layernorm / final DF_NORM)!
         * When next layer qualifies for df_attn_submk and mlp_base_p is zero-copy (!= base_w),
         * defer directly into layer (l+1)'s df_attn_submk Stage 0 (-4 wakeups & -4 xn DDR bounces!). */
        {
            const int is_last_layer = (l + 1u == n_layers) ? 1 : 0;
            int deferred_to_next = 0;
#ifdef __hexagon__
            if (!is_last_layer && mlp_base_p != base_w &&
                n_bint * sizeof(float) >= (size_t)((B + 1u) & ~1u) * Q4_ACT_L1D_G64_K2048_STRIDE &&
                df_layer_can_attn_submk(ctx, l + 1u, B, use_r, step_flags)) {
                pending_pre_mode = DF_ATTN_PRE_PREV_MLP_FIN;
                pending_mlp_fin  = mlp_base_p + 4096u;
                deferred_to_next = 1;
            }
#endif
            if (!deferred_to_next) {
                const float *nxt_lnw_p = df_load_or_view_f32(
                    is_last_layer ? df_glob(ctx, Q4_TID_DF_NORM)
                                  : df_lay(ctx, l + 1u, Q4_TID_DF_INPUT_LN),
                    lnw, 2048u);
                df_conv2_rmsnorm_job_t fj = {
                    o_proj, dyn, mlp_base_p + 4096u, H, is_last_layer ? H : xn,
                    nxt_lnw_p, 256u, B, eps, p1, use_r
                };
                if (!use_r && nw > 1u) {
                    q4_pool_dispatch(ctx->sess, df_conv2_rmsnorm_worker, &fj);
                } else {
                    df_conv2_rmsnorm_worker(&fj, 0u, 1u);
                }
            }
        }
    }
    if (n_layers == 0u) {
        const float *fn_lnw_p = df_load_or_view_f32(df_glob(ctx, Q4_TID_DF_NORM), lnw, 2048u);
        for (uint32_t b = 0u; b < B; b++) {
            q4_rms_norm_f32(H + (size_t)b * 2048u, H + (size_t)b * 2048u, fn_lnw_p, 2048u, eps, p1, use_r);
        }
    }
    if (fn_out) memcpy(fn_out, H, (size_t)B * 2048u * sizeof(float));
    q4_dbg_emit(ctx, Q4_DBG_DFLASH2_HIDDEN, Q4_LAYER_GLOBAL, "dflash2_hidden",
                H, (size_t)B * 2048u * sizeof(float));

    /* Post-lm_head top-16 + rank-256 CandidateSelector sequential Markov walk.
     * Arm 21b (qwenling LmMode::Q1) + Arm 22a (Strata Df2VocabBand [0,131072) U [248044,V)):
     * auto-enable 1-bit shortlist + banded W1 scan (-47.1% W1 DDR) with 100% automatic
     * full-vocab fallback whenever any mid-band token [131072, 248044) is seen! */
    int rc = Q4_OK;
    q4_df2_observe_tok(ctx, anchor_tok);
    if (draft_toks_out || astra_out || unary_logits_out) {
        const float *fn_draft = H + 2048u; /* rows 1..ndraft */
        uint32_t lm_flags = step_flags;
        if (!unary_logits_out && !use_r &&
            (ctx->global_t[Q4_TID_LM_HEAD_2BIT].data != NULL ||
             ctx->global_t[Q4_TID_LM_HEAD_1BIT].data != NULL)) {
            lm_flags |= Q4_STEP_FLAG_LM_HEAD_SHORTLIST;
        }
        /* Wave 3A (P3): Draft-only top_m=128 (use_vband=1: vband+top128, use_vband=2: full-vocab+top128).
         * Target model verification calls q4_engine_lm_head (use_df2_vband=0) and ALWAYS keeps full 512/1024/248K! */
        const int use_vband = (!unary_logits_out && !use_r)
                            ? (ctx->df2_mid_vocab_seen ? 2 : 1)
                            : 0;
        rc = q4_engine_lm_head_ex(ctx, fn_draft, ndraft, lm_flags,
                                  unary_logits_out, NULL, t16_ids, t16_vals, NULL, use_vband);
        const uint32_t V_lm = ctx->global_t[Q4_TID_OUTPUT_LM_HEAD].n_rows;
        if (rc == Q4_OK && omul != 1.0f) {
            for (uint32_t i = 0u; i < ndraft * Q4_DF_SEL_TOP_K; i++) {
                if (t16_ids[i] < V_lm && isfinite(t16_vals[i])) t16_vals[i] *= omul;
            }
            if (unary_logits_out) {
                for (size_t i = 0; i < (size_t)ndraft * V_lm; i++) {
                    if (isfinite(unary_logits_out[i])) unary_logits_out[i] *= omul;
                }
            }
        }
        if (rc == Q4_OK && (draft_toks_out || astra_out)) {
            const q4_tensor_view_t *w_hp = df_glob(ctx, Q4_TID_DF_SEL_HIDDEN_PROJ);
            const q4_tensor_view_t *cb_p = df_glob(ctx, Q4_TID_DF_SEL_PRED_CB);
            const q4_tensor_view_t *cb_s = df_glob(ctx, Q4_TID_DF_SEL_SUCC_CB);
            const int has_cb = (w_hp->data && ((cb_p->data && cb_s->data) || ctx->host_row_fn)) ? 1 : 0;
            float *succ_all = NULL;
            /* Wave 1K/150 D4a + v4.1 B<=16: Place P[ndraft][16][16] (<=3,840f) + V[ndraft+1][16] (<=256f)
             * inside dead q_blk region of df_arena (>=16,384f, disjoint from xn+xc & ao+o_proj -> 0 B RAM/stack!). */
            float *p_trans = q_blk;
            float *v_dp    = q_blk + (size_t)ndraft * Q4_DF_SEL_TOP_K * Q4_DF_SEL_TOP_K;
            int bellman_fused_done = 0;

#ifdef __hexagon__
            if (has_cb && !use_r && cb_p->data && cb_s->data && ctx->worker_dq &&
                (size_t)ndraft * Q4_DF_SEL_TOP_K * Q4_DF_SEL_RANK <= 2u * n_b2k) {
                const int can_fuse_whp = (df_can_t32_w4q8_2048(w_hp, Q4_DF_SEL_RANK) &&
                                          !ctx->dma_busy_moe &&
                                          !(step_flags & Q4_STEP_FLAG_HMX_DENSE_LOW_M) &&
                                          (ndraft < 16u || !(step_flags & Q4_STEP_FLAG_USE_HMX))) ? 1 : 0;
                if (!can_fuse_whp) {
                    q4_linear_f32(ctx, w_hp, fn_draft, ndraft, 0u, Q4_DF_SEL_RANK,
                                  step_flags, hp, Q4_DF_SEL_RANK);
                }
                uint32_t *meta_buf = (uint32_t *)(v_dp + (size_t)(ndraft + 1u) * Q4_DF_SEL_TOP_K);
                rc = df_bellman_fused_run(ctx, anchor_tok, ndraft, V_lm, nw,
                                          can_fuse_whp ? w_hp : NULL,
                                          H + 2048u, (uint8_t *)dyn,
                                          t16_ids, t16_vals, hp,
                                          xn, ao, p_trans, v_dp, meta_buf);
                bellman_fused_done = 1;
            }
#endif
            if (!bellman_fused_done) {
                if (has_cb) {
                    q4_linear_f32(ctx, w_hp, fn_draft, ndraft, 0u, Q4_DF_SEL_RANK,
                                  step_flags, hp, Q4_DF_SEL_RANK);
                    /* Wave 3A (P3) + D4a: Pre-dequant all ndraft*16 <= 112 SUCC_CB rows into dead
                     * xn+xc region of df_arena (32,768 floats >= 28,672 needed, 128B aligned, 0 aliasing!). */
                    const uint32_t n_succ = ndraft * Q4_DF_SEL_TOP_K;
                    if (cb_s->data && (size_t)n_succ * Q4_DF_SEL_RANK <= 2u * n_b2k) {
                        df_sel_succ_job_t sj = { cb_s, t16_ids, xn, n_succ, Q4_OK };
                        if (!use_r && nw > 1u) {
                            q4_pool_dispatch(ctx->sess, df_sel_succ_worker, &sj);
                        } else {
                            df_sel_succ_worker(&sj, 0u, 1u);
                        }
                        if (sj.err != Q4_OK) {
                            rc = sj.err;
                        } else {
                            succ_all = xn;
                        }
                    }
                }
                if (rc == Q4_OK && (astra_out != NULL || has_cb)) {
                    rc = df_bellman_build_tables(ctx, anchor_tok, ndraft, V_lm, has_cb, use_r, nw,
                                                 t16_ids, t16_vals, hp, succ_all,
                                                 pred_row, succ_row, vp, p_trans, v_dp);
                }
            }
            if (rc == Q4_OK && astra_out != NULL) {
                rc = df_build_astra_tree(anchor_tok, ndraft, V_lm,
                                         t16_ids, t16_vals, p_trans, v_dp, astra_out);
                if (rc == Q4_OK) {
                    const uint32_t n_out = (astra_out->n_nodes > 0u) ? (astra_out->n_nodes - 1u) : 0u;
                    if (draft_toks_out) {
                        for (uint32_t i = 0u; i < ndraft; i++) {
                            draft_toks_out[i] = (i < n_out) ? astra_out->token_id[i + 1u] : 0u;
                        }
                    }
                    if (draft_probs_out) {
                        for (uint32_t i = 0u; i < ndraft; i++) {
                            draft_probs_out[i] = (i < n_out) ? astra_out->reach_prob[i + 1u] : 0.0f;
                        }
                    }
                    if (q4_df2_should_observe(ctx)) {
                        for (uint32_t i = 0u; i < n_out; i++) {
                            q4_df2_observe_tok(ctx, astra_out->token_id[i + 1u]);
                            if (!q4_df2_should_observe(ctx)) break;
                        }
                    }
                }
            } else if (rc == Q4_OK && draft_toks_out && has_cb) {
                const uint32_t K = Q4_DF_SEL_TOP_K;
                uint32_t p_idx = 0u;
                int prev_fallback_zero = 0;
                for (uint32_t i = 0u; rc == Q4_OK && i < ndraft; i++) {
                    float fb_row[Q4_DF_SEL_TOP_K];
                    const float *p_row;
                    if (prev_fallback_zero) {
                        memset(fb_row, 0, sizeof(fb_row));
                        rc = df_bellman_row_prob(ctx, i, 0u, V_lm, 1, use_r,
                                                 t16_ids, t16_vals, hp, succ_all,
                                                 pred_row, succ_row, vp, fb_row);
                        if (rc != Q4_OK) break;
                        p_row = fb_row;
                    } else {
                        p_row = p_trans + ((size_t)i * K + p_idx) * K;
                    }
                    const float *v_nxt = v_dp + (size_t)(i + 1u) * K;
                    float best_ev = -1.0f;
                    float best_p  = -1.0f;
                    uint32_t best_j = 0u;
                    int has_valid = 0;
                    for (uint32_t j = 0u; j < K; j++) {
                        const uint32_t idx  = i * K + j;
                        const uint32_t cand = t16_ids[idx];
                        if (cand >= V_lm || !isfinite(t16_vals[idx]) || t16_vals[idx] <= -FLT_MAX) {
                            continue;
                        }
                        const float pj = p_row[j];
                        const float ev = pj * (1.0f + v_nxt[j]);
                        if (!has_valid || ev > best_ev || (ev == best_ev && pj > best_p)) {
                            best_ev = ev;
                            best_p  = pj;
                            best_j  = j;
                            has_valid = 1;
                        }
                    }
                    if (!has_valid) {
                        /* All-zero grammar mask fail-safe: never emit 0xFFFFFFFFu or OOB token ID. */
                        draft_toks_out[i] = 0u;
                        if (draft_probs_out) draft_probs_out[i] = 0.0f;
                        if (top2_out) { top2_out->tok2[i] = 0u; top2_out->p2[i] = 0.0f; }
                        prev_fallback_zero = 1;
                        continue;
                    }
                    prev_fallback_zero = 0;
                    uint32_t sec_j = best_j;
                    float sec_ev = -1.0f;
                    float sec_p  = -1.0f;
                    int has_sec = 0;
                    if (top2_out) {
                        for (uint32_t j = 0u; j < K; j++) {
                            const uint32_t idx = i * K + j;
                            if (j != best_j && t16_ids[idx] < V_lm && isfinite(t16_vals[idx]) &&
                                t16_vals[idx] > -FLT_MAX) {
                                const float pj = p_row[j];
                                const float ev = pj * (1.0f + v_nxt[j]);
                                if (!has_sec || ev > sec_ev || (ev == sec_ev && pj > sec_p)) {
                                    sec_ev = ev;
                                    sec_p  = pj;
                                    sec_j  = j;
                                    has_sec = 1;
                                }
                            }
                        }
                    }
                    draft_toks_out[i] = t16_ids[i * K + best_j];
                    if (draft_probs_out) draft_probs_out[i] = p_row[best_j];
                    if (top2_out) {
                        top2_out->tok2[i] = has_sec ? t16_ids[i * K + sec_j] : draft_toks_out[i];
                        top2_out->p2[i]   = has_sec ? p_row[sec_j] : 0.0f;
                    }
                    p_idx = best_j;
                }
            } else if (rc == Q4_OK && draft_toks_out) {
                /* Fallback if codebooks absent: pure unary argmax (+ optional V8 DSpark calibrated confidence) */
                const int use_dspark = (draft_probs_out != NULL &&
                                        (ctx->df_hdr->flags & Q4_DF_FLAG_DSPARK_CONF_HEAD) != 0u &&
                                        df_glob(ctx, Q4_TID_DF_V8_CONF_NORM)->data != NULL &&
                                        df_glob(ctx, Q4_TID_DF_V8_CONF_IN_W)->data != NULL &&
                                        df_glob(ctx, Q4_TID_DF_V8_CONF_OUT_W)->data != NULL) ? 1 : 0;
                for (uint32_t i = 0u; i < ndraft; i++) {
                    const uint32_t id0 = t16_ids[i * Q4_DF_SEL_TOP_K];
                    if (id0 >= V_lm) {
                        draft_toks_out[i] = 0u;
                        if (draft_probs_out) draft_probs_out[i] = 0.0f;
                        if (top2_out) { top2_out->tok2[i] = 0u; top2_out->p2[i] = 0.0f; }
                        continue;
                    }
                    draft_toks_out[i] = id0;
                    if (draft_probs_out) draft_probs_out[i] = 1.0f;
                    if (top2_out) {
                        const uint32_t id1 = t16_ids[i * Q4_DF_SEL_TOP_K + 1u];
                        const float v0 = t16_vals[i * Q4_DF_SEL_TOP_K];
                        const float v1 = t16_vals[i * Q4_DF_SEL_TOP_K + 1u];
                        float z  = 0.0f;
                        for (uint32_t j = 0u; j < Q4_DF_SEL_TOP_K; j++) {
                            if (t16_ids[i * Q4_DF_SEL_TOP_K + j] < V_lm &&
                                isfinite(t16_vals[i * Q4_DF_SEL_TOP_K + j]) &&
                                t16_vals[i * Q4_DF_SEL_TOP_K + j] > -FLT_MAX) {
                                z += expf(t16_vals[i * Q4_DF_SEL_TOP_K + j] - v0);
                            }
                        }
                        if (id1 < V_lm && isfinite(v1) && v1 > -FLT_MAX) {
                            top2_out->tok2[i] = id1;
                            top2_out->p2[i]   = (z > 0.0f) ? (expf(v1 - v0) / z) : 0.0f;
                        } else {
                            top2_out->tok2[i] = id0;
                            top2_out->p2[i]   = 0.0f;
                        }
                    }
                }
                if (use_dspark) {
                    float dspark_p[Q4_DF_MAX_DRAFT_B16];
                    if (q4_spec_dflash2_dspark_conf(ctx, fn_draft, ndraft, step_flags,
                                                    NULL, dspark_p) == Q4_OK) {
                        for (uint32_t i = 0u; i < ndraft; i++) {
                            if (t16_ids[i * Q4_DF_SEL_TOP_K] < V_lm) {
                                draft_probs_out[i] = dspark_p[i];
                            }
                        }
                    }
                }
            }
            if (rc == Q4_OK && !astra_out && draft_toks_out && q4_df2_should_observe(ctx)) {
                for (uint32_t i = 0u; i < ndraft; i++) {
                    q4_df2_observe_tok(ctx, draft_toks_out[i]);
                    if (!q4_df2_should_observe(ctx)) break;
                }
            }
        }
    }

    return rc;
}

int q4_spec_dflash2_block_ref_ex2(q4_engine_ctx_t *ctx, const float *blk_embd,
                                  uint32_t anchor_pos, uint32_t anchor_tok,
                                  uint32_t ndraft, uint32_t step_flags,
                                  float *fn_out, uint32_t *draft_toks_out,
                                  float *draft_probs_out, q4_df2_top2_out_t *top2_out,
                                  q4_df2_astra_tree_t *astra_out,
                                  float *unary_logits_out) {
    return df_block_ref_impl(ctx, blk_embd, anchor_pos, anchor_tok, ndraft, step_flags,
                             fn_out, draft_toks_out, draft_probs_out, top2_out,
                             astra_out, unary_logits_out, 0);
}

int q4_spec_dflash2_block_ref_ex(q4_engine_ctx_t *ctx, const float *blk_embd,
                                 uint32_t anchor_pos, uint32_t anchor_tok,
                                 uint32_t ndraft, uint32_t step_flags,
                                 float *fn_out, uint32_t *draft_toks_out,
                                 float *draft_probs_out, q4_df2_top2_out_t *top2_out,
                                 float *unary_logits_out) {
    return q4_spec_dflash2_block_ref_ex2(ctx, blk_embd, anchor_pos, anchor_tok,
                                         ndraft, step_flags, fn_out, draft_toks_out,
                                         draft_probs_out, top2_out, NULL, unary_logits_out);
}

int q4_spec_dflash2_block_ref(q4_engine_ctx_t *ctx, const float *blk_embd,
                              uint32_t anchor_pos, uint32_t anchor_tok,
                              uint32_t ndraft, uint32_t step_flags,
                              float *fn_out, uint32_t *draft_toks_out,
                              float *draft_probs_out, float *unary_logits_out) {
    return q4_spec_dflash2_block_ref_ex(ctx, blk_embd, anchor_pos, anchor_tok,
                                        ndraft, step_flags, fn_out, draft_toks_out,
                                        draft_probs_out, NULL, unary_logits_out);
}

int q4_spec_dflash2_context(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) {
    if (!ctx || !ctx->ready || !cmd) return Q4_ERR_NOT_INIT;
    uint64_t c0 = q4_read_pcycles();
    const uint32_t K = cmd->batch_k;
    if (K == 0u || K > Q4_MAX_BATCH_K) return Q4_ERR_INVALID_ARG;
    const float *taps = cmd->aux_vaddr
                      ? (const float *)(uintptr_t)cmd->aux_vaddr
                      : (const float *)(uintptr_t)ctx->state->df_taps_vaddr;
    if (!taps) return Q4_ERR_INVALID_ARG;
    uint32_t positions[Q4_MAX_BATCH_K];
    for (uint32_t i = 0u; i < K; i++) positions[i] = cmd->pos_start + i;
    int rc = q4_spec_dflash2_ingest_ref(ctx, taps, positions, K, cmd->flags);
    if (cpl) cpl->prof.dflash2_pcycles += q4_read_pcycles() - c0;
    return rc;
}

static int sp_ensure_mask_embd(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd);

int q4_spec_dflash2_draft(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) {
    if (!ctx || !ctx->ready || !cmd) return Q4_ERR_NOT_INIT;
    uint64_t c0 = q4_read_pcycles();
    uint32_t ndraft = cmd->draft_steps ? cmd->draft_steps : Q4_DF_MAX_DRAFT;
    if (ndraft > Q4_DF_MAX_DRAFT_B16) ndraft = Q4_DF_MAX_DRAFT_B16;
    const int      shrink_b = ((cmd->arg[7] & Q4_DF2_ARG7_SHRINK_B) != 0ULL) ? 1 : 0;
    const uint32_t B        = df_block_size_for_ndraft(ndraft, shrink_b);

    const size_t n_b2k   = (size_t)B * Q4_HIDDEN_SIZE;
    const size_t need_fl = df_arena_floats_for_b(ctx, B);
    float *arena = df_ensure_arena(ctx, need_fl);
    if (!arena) return Q4_ERR_INTERNAL;
    float *blk_embd = arena + (need_fl - n_b2k);
    const size_t blk_bytes = n_b2k * sizeof(float);
    const int gpu_lm     = ((cmd->accel_mask & Q4_ACCEL_GPU_LM_HEAD) != 0u);
    const int want_astra = (!gpu_lm && ((cmd->arg[7] & Q4_DF2_ARG7_ASTRA_TREE_K8) != 0ULL));
    const int want_top2  = (!gpu_lm && !want_astra && (cmd->flags & Q4_STEP_FLAG_TOP16_LOGITS) &&
                            cmd->aux_vaddr != 0ULL);
    const int single_row = (want_top2 || (want_astra && cmd->arg[1] != 0ULL));

    if (single_row) {
        /* Wave-14C-2 / EG-B3 standalone draft via 128 KiB Q4_RGN_IO_CTRL (1 anchor row + mask row). */
        if ((cmd->flags & (Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_EMBD_OVERRIDE)) &&
            cmd->embd_in_vaddr != 0ULL) {
            if ((cmd->arg[7] & 1ULL) != 0ULL) {
                const uint16_t *src = (const uint16_t *)(uintptr_t)cmd->embd_in_vaddr;
                for (uint32_t d = 0u; d < Q4_HIDDEN_SIZE; d++) {
                    blk_embd[d] = q4_bf16_to_f32_bits(src[d]);
                }
            } else {
                memcpy(blk_embd, (const void *)(uintptr_t)cmd->embd_in_vaddr,
                       (size_t)Q4_HIDDEN_SIZE * sizeof(float));
            }
        } else {
            int rc_a = sp_load_embd_row(ctx, cmd->anchor_token_id, blk_embd);
            if (rc_a != Q4_OK) return rc_a;
        }
        int rc_m = sp_ensure_mask_embd(ctx, cmd);
        if (rc_m != Q4_OK) return rc_m;
        for (uint32_t b = 1u; b < B; b++) {
            memcpy(blk_embd + (size_t)b * Q4_HIDDEN_SIZE,
                   ctx->df_mask_embd_f32, (size_t)Q4_HIDDEN_SIZE * sizeof(float));
        }
    } else if ((cmd->flags & (Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_EMBD_OVERRIDE)) && cmd->embd_in_vaddr) {
        if ((cmd->arg[7] & 1ULL) != 0ULL) {
            const uint16_t *src = (const uint16_t *)(uintptr_t)cmd->embd_in_vaddr;
            for (size_t i = 0; i < (size_t)B * Q4_HIDDEN_SIZE; i++) {
                blk_embd[i] = q4_bf16_to_f32_bits(src[i]);
            }
        } else {
            memcpy(blk_embd, (const void *)(uintptr_t)cmd->embd_in_vaddr, blk_bytes);
        }
    } else {
        uint32_t mask_id = (ctx->df_hdr && ctx->df_hdr->mask_token_id)
                         ? ctx->df_hdr->mask_token_id : Q4_TOK_DFLASH_MASK;
        int rc = sp_load_embd_row(ctx, cmd->anchor_token_id, blk_embd);
        if (rc != Q4_OK) return rc;
        rc = sp_load_embd_row(ctx, mask_id, blk_embd + Q4_HIDDEN_SIZE);
        if (rc != Q4_OK) return rc;
        for (uint32_t b = 2u; b < B; b++) {
            memcpy(blk_embd + (size_t)b * Q4_HIDDEN_SIZE,
                   blk_embd + Q4_HIDDEN_SIZE, Q4_HIDDEN_SIZE * sizeof(float));
        }
    }

    float    *fn_out   = cmd->hidden_out_vaddr ? (float *)(uintptr_t)cmd->hidden_out_vaddr : NULL;
    float    *logits   = gpu_lm ? NULL
                       : (cmd->logits_out_vaddr ? (float *)(uintptr_t)cmd->logits_out_vaddr : NULL);
    uint32_t  draft_toks[Q4_DF_MAX_DRAFT_B16];
    float     draft_p1[Q4_DF_MAX_DRAFT_B16];
    q4_df2_top2_out_t   top2;
    q4_df2_astra_tree_t astra;
    memset(draft_toks, 0, sizeof(draft_toks));
    memset(draft_p1, 0, sizeof(draft_p1));
    memset(&top2, 0, sizeof(top2));
    memset(&astra, 0, sizeof(astra));

    uint32_t *tok_dst = gpu_lm ? NULL
                      : ((want_top2 || want_astra) ? draft_toks
                                                   : (cmd->out_tokens_vaddr ? (uint32_t *)(uintptr_t)cmd->out_tokens_vaddr : NULL));
    float    *p1_dst  = gpu_lm ? NULL
                      : ((want_top2 || want_astra) ? draft_p1
                                                   : (cmd->top16_vals_vaddr ? (float *)(uintptr_t)cmd->top16_vals_vaddr : NULL));

    const uint64_t *prev_gmask = ctx->active_grammar_mask;
    const uint8_t   prev_gpos0 = ctx->active_grammar_mask_pos0_only;
    ctx->active_grammar_mask = (!gpu_lm && cmd->grammar_mask_vaddr != 0ULL)
                             ? (const uint64_t *)(uintptr_t)cmd->grammar_mask_vaddr : NULL;
    ctx->active_grammar_mask_pos0_only = ((cmd->arg[7] & Q4_DF2_ARG7_GMASK_POS0_ONLY) != 0ULL) ? 1u : 0u;
    int rc = df_block_ref_impl(ctx, blk_embd, cmd->pos_start, cmd->anchor_token_id,
                               ndraft, cmd->flags, fn_out, tok_dst, p1_dst,
                               want_top2 ? &top2 : NULL,
                               want_astra ? &astra : NULL, logits, shrink_b);
    ctx->active_grammar_mask           = prev_gmask;
    ctx->active_grammar_mask_pos0_only = prev_gpos0;
    if (rc != Q4_OK) return rc;

    if (want_astra) {
        sp_write_astra_outputs(cmd, cpl, &astra, ndraft);
        if (cpl) cpl->prof.dflash2_pcycles += q4_read_pcycles() - c0;
        return Q4_OK;
    }

    const uint32_t n_inline = (ndraft < 8u) ? ndraft : 8u;
    if (want_top2) {
        if (cmd->out_tokens_vaddr != 0ULL) {
            memcpy((void *)(uintptr_t)cmd->out_tokens_vaddr, draft_toks,
                   (size_t)ndraft * sizeof(uint32_t));
        }
        if (cmd->top16_vals_vaddr != 0ULL) {
            memcpy((void *)(uintptr_t)cmd->top16_vals_vaddr, draft_p1,
                   (size_t)ndraft * sizeof(float));
        }
        q4_io_ctrl_slab_t *ioc = (q4_io_ctrl_slab_t *)(uintptr_t)cmd->aux_vaddr;
        for (uint32_t i = 0u; i < n_inline; i++) {
            ioc->draft_toks_top1[i] = draft_toks[i];
            ioc->draft_toks_top2[i] = top2.tok2[i];
            ioc->draft_p1_f16[i]    = q4_f32_to_f16_bits(draft_p1[i]);
            ioc->draft_p2_f16[i]    = q4_f32_to_f16_bits(top2.p2[i]);
        }
        for (uint32_t i = n_inline; i < 8u; i++) {
            ioc->draft_toks_top1[i] = 0u;
            ioc->draft_toks_top2[i] = 0u;
            ioc->draft_p1_f16[i]    = 0u;
            ioc->draft_p2_f16[i]    = 0u;
        }
    }
    if (cpl) {
        cpl->n_out = ndraft;
        if (want_top2) {
            cpl->flags     |= Q4_CPL_FLAG_GREEDY_INLINE | Q4_CPL_FLAG_DRAFT_TOP2;
            cpl->out_val[3] = draft_toks[ndraft - 1u];
            for (uint32_t i = 0u; i < n_inline; i++) {
                cpl->greedy_toks[i]     = draft_toks[i];
                cpl->greedy_top1_f16[i] = q4_f32_to_f16_bits(draft_p1[i]);
            }
        }
        cpl->prof.dflash2_pcycles += q4_read_pcycles() - c0;
    }
    return Q4_OK;
}

static inline int sp_abort_requested(const q4_engine_ctx_t *ctx) {
    if (!ctx) return 0;
#ifndef __hexagon__
    if (__atomic_load_n(&ctx->host_abort_req, __ATOMIC_ACQUIRE)) return 1;
#endif
    return q4_session_abort_requested(ctx->sess);
}

static int sp_ensure_mask_embd(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd) {
    if (!ctx->df_mask_embd_f32) {
        ctx->df_mask_embd_f32 = (float *)sp_alloc128((size_t)Q4_HIDDEN_SIZE * sizeof(float));
        if (!ctx->df_mask_embd_f32) return Q4_ERR_INTERNAL;
        ctx->df_mask_embd_valid = 0u;
    }
    const int is_bf16 = ((cmd->arg[7] & 1ULL) != 0ULL);
    if (cmd->arg[1] != 0ULL) {
        const uint8_t want_mode = is_bf16 ? 2u : 1u;
        if (ctx->df_mask_embd_valid != want_mode || ctx->df_mask_embd_va != cmd->arg[1]) {
            if (is_bf16) {
                const uint16_t *src = (const uint16_t *)(uintptr_t)cmd->arg[1];
                for (uint32_t d = 0u; d < Q4_HIDDEN_SIZE; d++) {
                    ctx->df_mask_embd_f32[d] = q4_bf16_to_f32_bits(src[d]);
                }
            } else {
                memcpy(ctx->df_mask_embd_f32, (const void *)(uintptr_t)cmd->arg[1],
                       (size_t)Q4_HIDDEN_SIZE * sizeof(float));
            }
            ctx->df_mask_embd_va    = cmd->arg[1];
            ctx->df_mask_embd_valid = want_mode;
        }
        return Q4_OK;
    }
    if (ctx->df_mask_embd_valid != 0u) {
        if (ctx->df_mask_embd_valid != 3u) return Q4_OK;
        uint32_t mask_id = (ctx->df_hdr && ctx->df_hdr->mask_token_id)
                         ? ctx->df_hdr->mask_token_id : Q4_TOK_DFLASH_MASK;
        if (ctx->df_mask_embd_id == mask_id) return Q4_OK;
    }
    uint32_t mask_id = (ctx->df_hdr && ctx->df_hdr->mask_token_id)
                     ? ctx->df_hdr->mask_token_id : Q4_TOK_DFLASH_MASK;
    int rc = sp_load_embd_row(ctx, mask_id, ctx->df_mask_embd_f32);
    if (rc != Q4_OK) return rc;
    ctx->df_mask_embd_va    = 0ULL;
    ctx->df_mask_embd_id    = mask_id;
    ctx->df_mask_embd_valid = 3u;
    return Q4_OK;
}

/* Wave-15A-2 + Wave-14C-2: Fused COMMIT_STATE (+ optional tree compaction) + DFLASH2_CONTEXT + DFLASH2_DRAFT (1 FastRPC RTT!). */
int q4_engine_spec_commit_and_draft(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) {
    if (!ctx || !ctx->ready || !ctx->state || !cmd) return Q4_ERR_NOT_INIT;
    if (!ctx->df_hdr || !ctx->state->df_kv_ring_vaddr) return Q4_ERR_NOT_INIT;
    if (cmd->n_keep > Q4_MAX_BATCH_K || cmd->draft_steps > Q4_DF_MAX_DRAFT_B16) {
        return Q4_ERR_INVALID_ARG;
    }
    if (!ctx->shadow.active || cmd->n_keep > ctx->shadow.batch_k) {
        return Q4_ERR_INVALID_ARG;
    }
    if (cmd->n_keep > 0u && ctx->state->df_taps_vaddr == 0ULL) {
        return Q4_ERR_INVALID_ARG;
    }

    const int is_tree = (cmd->flags & Q4_STEP_FLAG_TREE_VERIFY) ? 1 : 0;
    uint8_t win_path[8];
    memset(win_path, 0, sizeof(win_path));
    if (is_tree) {
        int wrc = q4_tree_validate_win_path(ctx, cmd->n_keep, cmd->arg[0], win_path);
        if (wrc != Q4_OK) return wrc;
    }
    const uint8_t had_cap_taps = ctx->shadow.captured_taps;

    const uint64_t c_cmt0 = q4_read_pcycles();

    /* 1. Commit verified tokens (+ in-place QSA KV / taps compaction if tree; fail-closed!).
     *    Harmony v5.0 (qsa-hisparse #13 + dflash#172/#183): enforce GDN handoff flush guard
     *    and validate runtime DFlash-2 contract before mutating committed state! */
    if (df_v50_validate_runtime_contract(ctx) != Q4_OK) return Q4_ERR_INVALID_ARG;
    int hrc = q4_deltanet_guard_handoff_flush(ctx, Q4_GDN_HANDOFF_FLUSH_DEFERRED);
    if (hrc != Q4_OK) return hrc;
    int rc = q4_engine_commit_state_ex(ctx, cmd->n_keep, is_tree ? win_path : NULL);
    if (rc != Q4_OK) return rc;
    const uint64_t c0      = q4_read_pcycles();
    const uint64_t cmt_cyc = c0 - c_cmt0;

    /* 2. DFlash2 context ingest for [pos_start .. pos_start + n_keep - 1]. */
    if (cmd->n_keep > 0u) {
        float *taps_mut = (float *)(uintptr_t)ctx->state->df_taps_vaddr;
        if (is_tree && !had_cap_taps) {
            /* Defensive compaction if caller populated df_taps externally without CAPTURE_TAPS. */
            for (uint32_t i = 0u; i < cmd->n_keep; i++) {
                const uint32_t src = (uint32_t)win_path[i];
                if (src != i) {
                    memcpy(taps_mut + (size_t)i * 10240u,
                           taps_mut + (size_t)src * 10240u,
                           10240u * sizeof(float));
                }
            }
        }
        uint32_t positions[Q4_MAX_BATCH_K];
        for (uint32_t i = 0u; i < cmd->n_keep; i++) {
            positions[i] = cmd->pos_start + i;
        }
        rc = q4_spec_dflash2_ingest_ref(ctx, taps_mut, positions, cmd->n_keep, cmd->flags);
        if (rc != Q4_OK) return rc;
    }

    /* 3. Graceful mid-op abort check or commit+ingest-only request (draft_steps == 0). */
    if (cmd->draft_steps == 0u || sp_abort_requested(ctx)) {
        if (cpl) {
            cpl->n_out           = 0u;
            cpl->out_seq_len     = ctx->state->seq_len;
            cpl->out_mtp_seq_len = ctx->state->mtp_seq_len;
            cpl->out_df_ctx_len  = ctx->state->df_ctx_len;
            cpl->prof.gdn_rec_pcycles += cmt_cyc;
            cpl->prof.dflash2_pcycles += q4_read_pcycles() - c0;
        }
        return Q4_OK;
    }

    /* 4. DFlash2 parallel block draft at draft_pos = pos_start + n_keep. */
    const uint32_t ndraft    = cmd->draft_steps;
    const int      shrink_b  = ((cmd->arg[7] & Q4_DF2_ARG7_SHRINK_B) != 0ULL) ? 1 : 0;
    const uint32_t B         = df_block_size_for_ndraft(ndraft, shrink_b);
    const uint32_t draft_pos = cmd->pos_start + cmd->n_keep;
    const size_t   n_b2k     = (size_t)B * Q4_HIDDEN_SIZE;
    const size_t   need_fl   = df_arena_floats_for_b(ctx, B);
    float *arena = df_ensure_arena(ctx, need_fl);
    if (!arena) return Q4_ERR_INTERNAL;
    float *blk_embd = arena + (need_fl - n_b2k);

    if (cmd->embd_in_vaddr != 0ULL) {
        if ((cmd->arg[7] & 1ULL) != 0ULL) {
            const uint16_t *src = (const uint16_t *)(uintptr_t)cmd->embd_in_vaddr;
            for (uint32_t d = 0u; d < Q4_HIDDEN_SIZE; d++) {
                blk_embd[d] = q4_bf16_to_f32_bits(src[d]);
            }
        } else {
            memcpy(blk_embd, (const void *)(uintptr_t)cmd->embd_in_vaddr,
                   (size_t)Q4_HIDDEN_SIZE * sizeof(float));
        }
    } else {
        rc = sp_load_embd_row(ctx, cmd->anchor_token_id, blk_embd);
        if (rc != Q4_OK) return rc;
    }

    rc = sp_ensure_mask_embd(ctx, cmd);
    if (rc != Q4_OK) return rc;
    for (uint32_t b = 1u; b < B; b++) {
        memcpy(blk_embd + (size_t)b * Q4_HIDDEN_SIZE,
               ctx->df_mask_embd_f32, (size_t)Q4_HIDDEN_SIZE * sizeof(float));
    }

    float    *fn_out = cmd->hidden_out_vaddr ? (float *)(uintptr_t)cmd->hidden_out_vaddr : NULL;
    float    *logits = (cmd->accel_mask & Q4_ACCEL_GPU_LM_HEAD) ? NULL
                     : (cmd->logits_out_vaddr ? (float *)(uintptr_t)cmd->logits_out_vaddr : NULL);
    const int gpu_lm     = ((cmd->accel_mask & Q4_ACCEL_GPU_LM_HEAD) != 0u);
    const int want_astra = (!gpu_lm && ((cmd->arg[7] & Q4_DF2_ARG7_ASTRA_TREE_K8) != 0ULL));
    const int want_top2  = (!gpu_lm && !want_astra && (cmd->flags & Q4_STEP_FLAG_TOP16_LOGITS) &&
                            cmd->aux_vaddr != 0ULL);

    uint32_t            draft_toks[Q4_DF_MAX_DRAFT_B16];
    float               draft_p1[Q4_DF_MAX_DRAFT_B16];
    q4_df2_top2_out_t   top2;
    q4_df2_astra_tree_t astra;
    memset(draft_toks, 0, sizeof(draft_toks));
    memset(draft_p1, 0, sizeof(draft_p1));
    memset(&top2, 0, sizeof(top2));
    memset(&astra, 0, sizeof(astra));

    const uint64_t *prev_gmask = ctx->active_grammar_mask;
    const uint8_t   prev_gpos0 = ctx->active_grammar_mask_pos0_only;
    ctx->active_grammar_mask = (!gpu_lm && cmd->grammar_mask_vaddr != 0ULL)
                             ? (const uint64_t *)(uintptr_t)cmd->grammar_mask_vaddr : NULL;
    ctx->active_grammar_mask_pos0_only = ((cmd->arg[7] & Q4_DF2_ARG7_GMASK_POS0_ONLY) != 0ULL) ? 1u : 0u;
    rc = df_block_ref_impl(ctx, blk_embd, draft_pos, cmd->anchor_token_id,
                           ndraft, cmd->flags, fn_out,
                           gpu_lm ? NULL : draft_toks,
                           gpu_lm ? NULL : draft_p1,
                           want_top2 ? &top2 : NULL,
                           want_astra ? &astra : NULL,
                           logits, shrink_b);
    ctx->active_grammar_mask           = prev_gmask;
    ctx->active_grammar_mask_pos0_only = prev_gpos0;
    if (rc != Q4_OK) return rc;

    if (want_astra) {
        sp_write_astra_outputs(cmd, cpl, &astra, ndraft);
        if (cpl) {
            cpl->out_seq_len     = ctx->state->seq_len;
            cpl->out_mtp_seq_len = ctx->state->mtp_seq_len;
            cpl->out_df_ctx_len  = ctx->state->df_ctx_len;
            cpl->prof.gdn_rec_pcycles += cmt_cyc;
            cpl->prof.dflash2_pcycles += q4_read_pcycles() - c0;
        }
        return Q4_OK;
    }

    const uint32_t n_inline = (ndraft < 8u) ? ndraft : 8u;
    if (!gpu_lm) {
        if (cmd->out_tokens_vaddr != 0ULL) {
            memcpy((void *)(uintptr_t)cmd->out_tokens_vaddr, draft_toks,
                   (size_t)ndraft * sizeof(uint32_t));
        }
        if (cmd->top16_vals_vaddr != 0ULL) {
            memcpy((void *)(uintptr_t)cmd->top16_vals_vaddr, draft_p1,
                   (size_t)ndraft * sizeof(float));
        }
        if (want_top2) {
            q4_io_ctrl_slab_t *ioc = (q4_io_ctrl_slab_t *)(uintptr_t)cmd->aux_vaddr;
            for (uint32_t i = 0u; i < n_inline; i++) {
                ioc->draft_toks_top1[i] = draft_toks[i];
                ioc->draft_toks_top2[i] = top2.tok2[i];
                ioc->draft_p1_f16[i]    = q4_f32_to_f16_bits(draft_p1[i]);
                ioc->draft_p2_f16[i]    = q4_f32_to_f16_bits(top2.p2[i]);
            }
            for (uint32_t i = n_inline; i < 8u; i++) {
                ioc->draft_toks_top1[i] = 0u;
                ioc->draft_toks_top2[i] = 0u;
                ioc->draft_p1_f16[i]    = 0u;
                ioc->draft_p2_f16[i]    = 0u;
            }
        }
    }

    if (cpl) {
        cpl->n_out           = ndraft;
        cpl->out_seq_len     = ctx->state->seq_len;
        cpl->out_mtp_seq_len = ctx->state->mtp_seq_len;
        cpl->out_df_ctx_len  = ctx->state->df_ctx_len;
        if (!gpu_lm) {
            cpl->flags     |= Q4_CPL_FLAG_GREEDY_INLINE;
            cpl->out_val[3] = draft_toks[ndraft - 1u];
            for (uint32_t i = 0u; i < n_inline; i++) {
                cpl->greedy_toks[i]     = draft_toks[i];
                cpl->greedy_top1_f16[i] = q4_f32_to_f16_bits(draft_p1[i]);
            }
            if (want_top2) {
                cpl->flags |= Q4_CPL_FLAG_DRAFT_TOP2;
            }
        }
        cpl->prof.gdn_rec_pcycles += cmt_cyc;
        cpl->prof.dflash2_pcycles += q4_read_pcycles() - c0;
    }
    return Q4_OK;
}
