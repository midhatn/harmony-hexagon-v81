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
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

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

int q4_spec_mtp_step_ref(q4_engine_ctx_t *ctx, const float *R_in, const float *embd_next,
                         uint32_t pos, uint32_t step_flags, float *R_out,
                         float *x_head_out, float *logits_out, q4_prof_t *prof) {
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

    float *r_m    = (float *)malloc(8192u * sizeof(float));
    float *h_norm = (float *)malloc(8192u * sizeof(float));
    float *e_norm = (float *)malloc(2048u * sizeof(float));
    float *e2     = (float *)malloc(2048u * sizeof(float));
    if (!r_m || !h_norm || !e_norm || !e2) {
        free(r_m); free(h_norm); free(e_norm); free(e2);
        return Q4_ERR_INTERNAL;
    }

    const float *enw = (w_enorm->qtype == Q4_QT_F32) ? (const float *)w_enorm->data : NULL;
    const float *hnw = (w_hnorm->qtype == Q4_QT_F32) ? (const float *)w_hnorm->data : NULL;
    float *enw_tmp = NULL, *hnw_tmp = NULL;
    if (!enw) {
        enw_tmp = (float *)malloc(2048u * sizeof(float));
        q4_tensor_load_f32(w_enorm, enw_tmp, 2048u);
        enw = enw_tmp;
    }
    if (!hnw) {
        hnw_tmp = (float *)malloc(8192u * sizeof(float));
        q4_tensor_load_f32(w_hnorm, hnw_tmp, 8192u);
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
        for (uint32_t d = 0u; d < 2048u; d++) rc[d] += e2[d];
    }
    free(h_norm);
    free(e_norm);
    free(e2);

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

    int rc = q4_qsa_layer_forward(ctx, L, ctx->buf_mixed, 1u, pos, NULL,
                                  inner_flags, ctx->buf_out, NULL);
    if (rc != Q4_OK) { free(r_m); return rc; }
    q4_hc_write(r_m, ctx->buf_out, inj, 1u);

    q4_hc_read(ctx, r_m, 1u,
               &ctx->layer_t[L][Q4_TID_HC_FFN_NORM],
               &ctx->layer_t[L][Q4_TID_HC_FFN_DOWN_INJECT],
               &ctx->layer_t[L][Q4_TID_HC_FFN_DOWN],
               &ctx->layer_t[L][Q4_TID_HC_FFN_INJECT],
               &ctx->layer_t[L][Q4_TID_HC_FFN_UP],
               inner_flags, ctx->buf_mixed, inj);

    rc = q4_moe_layer_forward(ctx, L, ctx->buf_mixed, 1u, inner_flags, ctx->buf_out, NULL);
    if (rc != Q4_OK) { free(r_m); return rc; }
    q4_hc_write(r_m, ctx->buf_out, inj, 1u);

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
            if (rc != Q4_OK) { free(r_m); return rc; }
        }
    }

    free(r_m);
    ctx->state->mtp_seq_len = pos + 1u;
    if (prof) prof->mtp_pcycles += q4_read_pcycles() - c0;
    return Q4_OK;
}

int q4_spec_mtp_catchup(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) {
    if (!ctx || !ctx->ready || !cmd) return Q4_ERR_NOT_INIT;
    const uint32_t K = cmd->batch_k;
    if (K == 0u) return Q4_OK;
    const float *R_seq = cmd->aux_vaddr
                       ? (const float *)(uintptr_t)cmd->aux_vaddr
                       : (const float *)(uintptr_t)ctx->state->r_trunk_save_vaddr;
    if (!R_seq) return Q4_ERR_INVALID_ARG;

    float *emb_row = (float *)malloc(Q4_HIDDEN_SIZE * sizeof(float));
    if (!emb_row) return Q4_ERR_INTERNAL;
    const uint32_t *toks = cmd->tokens_vaddr ? (const uint32_t *)(uintptr_t)cmd->tokens_vaddr : NULL;
    const float    *embs = ((cmd->flags & Q4_STEP_FLAG_HAS_EMBD_IN) && cmd->embd_in_vaddr)
                         ? (const float *)(uintptr_t)cmd->embd_in_vaddr : NULL;
    const int emb_bf16   = ((cmd->arg[7] & 1ULL) != 0ULL);

    for (uint32_t t = 0u; t < K; t++) {
        const float *et = NULL;
        if (embs) {
            if (emb_bf16) {
                const uint16_t *b = (const uint16_t *)(uintptr_t)cmd->embd_in_vaddr + (size_t)t * 2048u;
                for (uint32_t d = 0u; d < 2048u; d++) emb_row[d] = q4_bf16_to_f32_bits(b[d]);
                et = emb_row;
            } else {
                et = embs + (size_t)t * 2048u;
            }
        } else if (toks) {
            int rc = sp_load_embd_row(ctx, toks[t], emb_row);
            if (rc != Q4_OK) { free(emb_row); return rc; }
            et = emb_row;
        } else {
            free(emb_row);
            return Q4_ERR_INVALID_ARG;
        }
        int rc = q4_spec_mtp_step_ref(ctx, R_seq + (size_t)t * 8192u, et,
                                      cmd->pos_start + t, cmd->flags,
                                      NULL, NULL, NULL, cpl ? &cpl->prof : NULL);
        if (rc != Q4_OK) { free(emb_row); return rc; }
    }
    free(emb_row);
    return Q4_OK;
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

    for (uint32_t s = 0u; s < steps; s++) {
        const float *et = emb_row;
        if (s == 0u && (cmd->flags & Q4_STEP_FLAG_HAS_EMBD_IN) && cmd->embd_in_vaddr) {
            if (emb_bf16) {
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
        /* q4_spec_mtp_step_ref writes post-MoE residual to ctx->buf_r_mtp after reading r_cur. */
        int rc = q4_spec_mtp_step_ref(ctx, r_cur, et, cmd->pos_start + s, cmd->flags,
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

/* Ring layout: [5, 2 (0=K,1=V), 2064 (slot), 2 (kh), 128 (d)] FP16 */
static inline uint16_t *df_ring_ptr(const q4_state_desc_t *st, uint32_t l, uint32_t is_v,
                                    uint32_t slot, uint32_t kh) {
    uint64_t idx = ((((uint64_t)l * 2ULL + (uint64_t)is_v) * Q4_DF_RING_SIZE + (uint64_t)slot)
                    * Q4_DF_HEADS_KV + (uint64_t)kh) * Q4_DF_HEAD_DIM;
    return (uint16_t *)(uintptr_t)st->df_kv_ring_vaddr + idx;
}

int q4_spec_dflash2_ingest_ref(q4_engine_ctx_t *ctx, const float *taps_flat,
                               const uint32_t *positions, uint32_t n_toks,
                               uint32_t step_flags) {
    if (!ctx || !ctx->ready || !ctx->df_hdr || !ctx->state->df_kv_ring_vaddr) {
        return Q4_ERR_NOT_INIT;
    }
    if (!taps_flat || !positions || n_toks == 0u) return Q4_OK;

    const float eps   = (ctx->df_hdr->rms_norm_eps > 0.0f) ? ctx->df_hdr->rms_norm_eps : 1e-6f;
    const int   p1    = (ctx->df_hdr->flags & Q4_DF_FLAG_NORM_PLUS_ONE) ? 1 : 0;
    const int   use_r = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    const uint32_t n_layers = ctx->df_hdr->n_layers ? ctx->df_hdr->n_layers : Q4_DF_LAYERS;
    if (ctx->state->df_epoch == 0u) ctx->state->df_epoch = 1u;
    const uint64_t ep_hi = (uint64_t)ctx->state->df_epoch << 32;

    float *h_ctx = (float *)malloc((size_t)n_toks * 2048u * sizeof(float));
    float *kc    = (float *)malloc((size_t)n_toks * 256u  * sizeof(float));
    float *vc    = (float *)malloc((size_t)n_toks * 256u  * sizeof(float));
    float *hnw   = (float *)malloc(2048u * sizeof(float));
    if (!h_ctx || !kc || !vc || !hnw) { free(h_ctx); free(kc); free(vc); free(hnw); return Q4_ERR_INTERNAL; }

    /* h_ctx = rms_norm(fc @ taps, hidden_norm, 2048, eps) */
    q4_linear_f32(ctx, df_glob(ctx, Q4_TID_DF_FC), taps_flat, n_toks, 0u, 2048u,
                  step_flags, h_ctx, 2048u);
    q4_tensor_load_f32(df_glob(ctx, Q4_TID_DF_HIDDEN_NORM), hnw, 2048u);
    for (uint32_t r = 0u; r < n_toks; r++) {
        q4_rms_norm_f32(h_ctx + (size_t)r * 2048u, h_ctx + (size_t)r * 2048u,
                        hnw, 2048u, eps, p1, use_r);
    }
    free(hnw);

    float knw[128];
    for (uint32_t l = 0u; l < n_layers; l++) {
        q4_linear_f32(ctx, df_lay(ctx, l, Q4_TID_DF_K_PROJ), h_ctx, n_toks, 0u, 256u, step_flags, kc, 256u);
        q4_linear_f32(ctx, df_lay(ctx, l, Q4_TID_DF_V_PROJ), h_ctx, n_toks, 0u, 256u, step_flags, vc, 256u);
        q4_tensor_load_f32(df_lay(ctx, l, Q4_TID_DF_K_NORM), knw, 128u);

        for (uint32_t r = 0u; r < n_toks; r++) {
            uint32_t pos  = positions[r];
            uint32_t slot = pos % Q4_DF_RING_SIZE;
            for (uint32_t kh = 0u; kh < Q4_DF_HEADS_KV; kh++) {
                float *kr = kc + (size_t)r * 256u + kh * 128u;
                const float *vr = vc + (size_t)r * 256u + kh * 128u;
                q4_rms_norm_f32(kr, kr, knw, 128u, eps, p1, use_r);
                q4_rope_neox_f32(kr, Q4_DF_ROTARY_DIM, ctx->df_inv_freq,
                                 (int32_t)pos, (int32_t)pos, (int32_t)pos, 0);
                uint16_t *kd = df_ring_ptr(ctx->state, l, 0u, slot, kh);
                uint16_t *vd = df_ring_ptr(ctx->state, l, 1u, slot, kh);
                for (uint32_t d = 0u; d < 128u; d++) {
                    kd[d] = q4_f32_to_f16_bits(kr[d]);
                    vd[d] = q4_f32_to_f16_bits(vr[d]);
                }
            }
            if (l == 0u) {
                ctx->df_ring_tags[slot] = ep_hi | (uint64_t)pos;
                if (pos + 1u > ctx->state->df_ctx_len) ctx->state->df_ctx_len = pos + 1u;
            }
        }
    }

    free(h_ctx);
    free(kc);
    free(vc);
    return Q4_OK;
}

static int df_load_codebook_row(q4_engine_ctx_t *ctx, uint32_t tid, uint32_t row_id, float *dst_256) {
    const q4_tensor_view_t *cb = df_glob(ctx, tid);
    if (cb->data) {
        return q4_dequant_row_ref(cb->qtype, cb->layout_mode, cb->flags & Q4_QMODE_MASK,
                                  cb->scale_exp_bias, cb->data, cb->plane_off,
                                  row_id, Q4_DF_SEL_RANK, dst_256);
    }
    if (ctx->host_row_fn) {
        return ctx->host_row_fn(ctx->host_row_user, tid, row_id, dst_256, Q4_DF_SEL_RANK);
    }
    return Q4_ERR_NOT_INIT;
}

int q4_spec_dflash2_block_ref(q4_engine_ctx_t *ctx, const float *blk_embd,
                              uint32_t anchor_pos, uint32_t anchor_tok,
                              uint32_t ndraft, uint32_t step_flags,
                              float *fn_out, uint32_t *draft_toks_out,
                              float *draft_probs_out, float *unary_logits_out) {
    if (!ctx || !ctx->ready || !ctx->df_hdr || !ctx->state->df_kv_ring_vaddr || !blk_embd) {
        return Q4_ERR_NOT_INIT;
    }
    const uint32_t B = Q4_DF_BLOCK_SIZE; /* 8 */
    if (ndraft == 0u) ndraft = Q4_DF_MAX_DRAFT;
    if (ndraft > Q4_DF_MAX_DRAFT) ndraft = Q4_DF_MAX_DRAFT;

    const float eps   = (ctx->df_hdr->rms_norm_eps > 0.0f) ? ctx->df_hdr->rms_norm_eps : 1e-6f;
    const float scale = (ctx->df_hdr->attn_scale > 0.0f) ? ctx->df_hdr->attn_scale : 0.08838834764831845f;
    const float omul  = (ctx->df_hdr->output_multiplier > 0.0f) ? ctx->df_hdr->output_multiplier : 1.0f;
    const int   p1    = (ctx->df_hdr->flags & Q4_DF_FLAG_NORM_PLUS_ONE) ? 1 : 0;
    const int   use_r = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    const uint32_t n_layers = ctx->df_hdr->n_layers ? ctx->df_hdr->n_layers : Q4_DF_LAYERS;
    const uint32_t inter    = ctx->df_hdr->intermediate_size ? ctx->df_hdr->intermediate_size : Q4_DF_INTER_SIZE;
    const int64_t  win      = (int64_t)(ctx->df_hdr->sliding_window ? ctx->df_hdr->sliding_window : Q4_DF_SLIDING_WINDOW);
    const uint64_t ep_hi    = (uint64_t)ctx->state->df_epoch << 32;

    float *H      = (float *)malloc((size_t)B * 2048u * sizeof(float));
    float *xn     = (float *)malloc((size_t)B * 2048u * sizeof(float));
    float *xc     = (float *)malloc((size_t)B * 2048u * sizeof(float));
    float *dyn    = (float *)malloc((size_t)B * 512u  * sizeof(float));
    float *q_blk  = (float *)malloc((size_t)B * 2048u * sizeof(float));
    float *k_blk  = (float *)malloc((size_t)B * 256u  * sizeof(float));
    float *v_blk  = (float *)malloc((size_t)B * 256u  * sizeof(float));
    float *ao     = (float *)malloc((size_t)B * 2048u * sizeof(float));
    float *o_proj = (float *)malloc((size_t)B * 2048u * sizeof(float));
    float *mg     = (float *)malloc((size_t)B * inter * sizeof(float));
    float *mu     = (float *)malloc((size_t)B * inter * sizeof(float));
    float *base_w = (float *)malloc((size_t)2u * 2u * 2048u * sizeof(float));
    float *lnw    = (float *)malloc(2048u * sizeof(float));
    if (!H || !xn || !xc || !dyn || !q_blk || !k_blk || !v_blk || !ao || !o_proj || !mg || !mu || !base_w || !lnw) {
        free(H); free(xn); free(xc); free(dyn); free(q_blk); free(k_blk);
        free(v_blk); free(ao); free(o_proj); free(mg); free(mu); free(base_w); free(lnw);
        return Q4_ERR_INTERNAL;
    }

    memcpy(H, blk_embd, (size_t)B * 2048u * sizeof(float));

    float qnw[128], knw[128];
    const int64_t s = (int64_t)anchor_pos;
    const int64_t j_lo = (s - (win - 1) > 0) ? (s - (win - 1)) : 0;

    for (uint32_t l = 0u; l < n_layers; l++) {
        /* 1. input_layernorm */
        q4_tensor_load_f32(df_lay(ctx, l, Q4_TID_DF_INPUT_LN), lnw, 2048u);
        for (uint32_t b = 0u; b < B; b++) {
            q4_rms_norm_f32(xn + (size_t)b * 2048u, H + (size_t)b * 2048u, lnw, 2048u, eps, p1, use_r);
        }

        /* 2. attention_conv prepare */
        q4_linear_f32(ctx, df_lay(ctx, l, Q4_TID_DF_ATTN_CONV_PROJ), xn, B, 0u, 512u, step_flags, dyn, 512u);
        q4_tensor_load_f32(df_lay(ctx, l, Q4_TID_DF_ATTN_CONV_BASE), base_w, 8192u);
        df_conv2(xn, dyn, 0u, base_w, NULL, xc, B);

        /* 3. Q, K, V projections + QK norm + full RoPE-128 */
        q4_linear_f32(ctx, df_lay(ctx, l, Q4_TID_DF_Q_PROJ), xc, B, 0u, 2048u, step_flags, q_blk, 2048u);
        q4_linear_f32(ctx, df_lay(ctx, l, Q4_TID_DF_K_PROJ), xc, B, 0u, 256u,  step_flags, k_blk, 256u);
        q4_linear_f32(ctx, df_lay(ctx, l, Q4_TID_DF_V_PROJ), xc, B, 0u, 256u,  step_flags, v_blk, 256u);
        q4_tensor_load_f32(df_lay(ctx, l, Q4_TID_DF_Q_NORM), qnw, 128u);
        q4_tensor_load_f32(df_lay(ctx, l, Q4_TID_DF_K_NORM), knw, 128u);

        for (uint32_t b = 0u; b < B; b++) {
            int32_t bp = (int32_t)(anchor_pos + b);
            for (uint32_t h = 0u; h < Q4_DF_HEADS_Q; h++) {
                float *qh = q_blk + (size_t)b * 2048u + h * 128u;
                q4_rms_norm_f32(qh, qh, qnw, 128u, eps, p1, use_r);
                q4_rope_neox_f32(qh, Q4_DF_ROTARY_DIM, ctx->df_inv_freq, bp, bp, bp, 0);
            }
            for (uint32_t kh = 0u; kh < Q4_DF_HEADS_KV; kh++) {
                float *khp = k_blk + (size_t)b * 256u + kh * 128u;
                q4_rms_norm_f32(khp, khp, knw, 128u, eps, p1, use_r);
                q4_rope_neox_f32(khp, Q4_DF_ROTARY_DIM, ctx->df_inv_freq, bp, bp, bp, 0);
            }
        }

        /* 4. Sliding-window context + bidirectional 8-row block attention (online softmax) */
        for (uint32_t b = 0u; b < B; b++) {
            int64_t min_j = s + (int64_t)b - win + 1; /* strictly j > s + b - 2048 */
            if (min_j < j_lo) min_j = j_lo;
            for (uint32_t h = 0u; h < Q4_DF_HEADS_Q; h++) {
                uint32_t kh = h >> 3;
                const float *qh = q_blk + (size_t)b * 2048u + h * 128u;
                float m_max = -FLT_MAX, l_sum = 0.0f;
                float acc[128];
                memset(acc, 0, sizeof(acc));

                /* Valid context keys j in [min_j .. s-1] */
                for (int64_t j = min_j; j < s; j++) {
                    uint32_t slot = (uint32_t)((uint64_t)j % Q4_DF_RING_SIZE);
                    if (ctx->df_ring_tags[slot] != (ep_hi | (uint64_t)j)) continue;
                    const uint16_t *kp = df_ring_ptr(ctx->state, l, 0u, slot, kh);
                    const uint16_t *vp = df_ring_ptr(ctx->state, l, 1u, slot, kh);
                    float dot = 0.0f;
                    for (uint32_t d = 0u; d < 128u; d++) dot += qh[d] * q4_f16_to_f32_bits(kp[d]);
                    float sc = dot * scale;
                    if (sc > m_max) {
                        float ep = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - sc);
                        l_sum = l_sum * ep + 1.0f;
                        for (uint32_t d = 0u; d < 128u; d++) {
                            acc[d] = acc[d] * ep + q4_f16_to_f32_bits(vp[d]);
                        }
                        m_max = sc;
                    } else {
                        float p = expf(sc - m_max);
                        l_sum += p;
                        for (uint32_t d = 0u; d < 128u; d++) {
                            acc[d] += p * q4_f16_to_f32_bits(vp[d]);
                        }
                    }
                }
                /* All 8 block keys (bidirectional!) */
                for (uint32_t bk = 0u; bk < B; bk++) {
                    const float *kp = k_blk + (size_t)bk * 256u + kh * 128u;
                    const float *vp = v_blk + (size_t)bk * 256u + kh * 128u;
                    float dot = 0.0f;
                    for (uint32_t d = 0u; d < 128u; d++) dot += qh[d] * kp[d];
                    float sc = dot * scale;
                    if (sc > m_max) {
                        float ep = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - sc);
                        l_sum = l_sum * ep + 1.0f;
                        for (uint32_t d = 0u; d < 128u; d++) acc[d] = acc[d] * ep + vp[d];
                        m_max = sc;
                    } else {
                        float p = expf(sc - m_max);
                        l_sum += p;
                        for (uint32_t d = 0u; d < 128u; d++) acc[d] += p * vp[d];
                    }
                }
                float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
                float *dst = ao + (size_t)b * 2048u + h * 128u;
                for (uint32_t d = 0u; d < 128u; d++) dst[d] = acc[d] * inv_l;
            }
        }

        /* 5. o_proj + attention_conv finish (residual add into H!) */
        q4_linear_f32(ctx, df_lay(ctx, l, Q4_TID_DF_O_PROJ), ao, B, 0u, 2048u, step_flags, o_proj, 2048u);
        df_conv2(o_proj, dyn, 256u, base_w + 4096u, H, H, B);

        /* 6. post_attention_layernorm + mlp_conv prepare */
        q4_tensor_load_f32(df_lay(ctx, l, Q4_TID_DF_POST_ATTN_LN), lnw, 2048u);
        for (uint32_t b = 0u; b < B; b++) {
            q4_rms_norm_f32(xn + (size_t)b * 2048u, H + (size_t)b * 2048u, lnw, 2048u, eps, p1, use_r);
        }
        q4_linear_f32(ctx, df_lay(ctx, l, Q4_TID_DF_MLP_CONV_PROJ), xn, B, 0u, 512u, step_flags, dyn, 512u);
        q4_tensor_load_f32(df_lay(ctx, l, Q4_TID_DF_MLP_CONV_BASE), base_w, 8192u);
        df_conv2(xn, dyn, 0u, base_w, NULL, xc, B);

        /* 7. SwiGLU MLP + mlp_conv finish (residual add into H!) */
        q4_linear_f32(ctx, df_lay(ctx, l, Q4_TID_DF_GATE_PROJ), xc, B, 0u, inter, step_flags, mg, inter);
        q4_linear_f32(ctx, df_lay(ctx, l, Q4_TID_DF_UP_PROJ),   xc, B, 0u, inter, step_flags, mu, inter);
        for (size_t i = 0; i < (size_t)B * inter; i++) mg[i] = sp_silu(mg[i]) * mu[i];
        q4_linear_f32(ctx, df_lay(ctx, l, Q4_TID_DF_DOWN_PROJ), mg, B, 0u, 2048u, step_flags, o_proj, 2048u);
        df_conv2(o_proj, dyn, 256u, base_w + 4096u, H, H, B);
    }

    /* Final norm across all 8 rows (fn[0..7], draft rows are fn[1..ndraft]) */
    q4_tensor_load_f32(df_glob(ctx, Q4_TID_DF_NORM), lnw, 2048u);
    for (uint32_t b = 0u; b < B; b++) {
        q4_rms_norm_f32(H + (size_t)b * 2048u, H + (size_t)b * 2048u, lnw, 2048u, eps, p1, use_r);
    }
    if (fn_out) memcpy(fn_out, H, (size_t)B * 2048u * sizeof(float));
    q4_dbg_emit(ctx, Q4_DBG_DFLASH2_HIDDEN, Q4_LAYER_GLOBAL, "dflash2_hidden",
                H, (size_t)B * 2048u * sizeof(float));

    free(xn); free(xc); free(dyn); free(q_blk); free(k_blk);
    free(v_blk); free(ao); free(o_proj); free(mg); free(mu); free(base_w); free(lnw);

    /* Post-lm_head top-16 + rank-256 CandidateSelector sequential Markov walk */
    int rc = Q4_OK;
    if (draft_toks_out || unary_logits_out) {
        const float *fn_draft = H + 2048u; /* rows 1..ndraft */
        uint32_t t16_ids[Q4_DF_MAX_DRAFT * Q4_DF_SEL_TOP_K];
        float    t16_vals[Q4_DF_MAX_DRAFT * Q4_DF_SEL_TOP_K];
        rc = q4_engine_lm_head(ctx, fn_draft, ndraft, step_flags,
                               unary_logits_out, NULL, t16_ids, t16_vals, NULL);
        if (rc == Q4_OK && omul != 1.0f) {
            for (uint32_t i = 0u; i < ndraft * Q4_DF_SEL_TOP_K; i++) t16_vals[i] *= omul;
            if (unary_logits_out) {
                const uint32_t V = ctx->global_t[Q4_TID_OUTPUT_LM_HEAD].n_rows;
                for (size_t i = 0; i < (size_t)ndraft * V; i++) unary_logits_out[i] *= omul;
            }
        }
        if (rc == Q4_OK && draft_toks_out) {
            const q4_tensor_view_t *w_hp = df_glob(ctx, Q4_TID_DF_SEL_HIDDEN_PROJ);
            const q4_tensor_view_t *cb_p = df_glob(ctx, Q4_TID_DF_SEL_PRED_CB);
            const q4_tensor_view_t *cb_s = df_glob(ctx, Q4_TID_DF_SEL_SUCC_CB);
            if (w_hp->data && ((cb_p->data && cb_s->data) || ctx->host_row_fn)) {
                float *hp = (float *)malloc((size_t)(Q4_DF_MAX_DRAFT * Q4_DF_SEL_RANK) * sizeof(float));
                if (!hp) { free(H); return Q4_ERR_INTERNAL; }
                q4_linear_f32(ctx, w_hp, fn_draft, ndraft, 0u, Q4_DF_SEL_RANK,
                              step_flags, hp, Q4_DF_SEL_RANK);
                float pred_row[Q4_DF_SEL_RANK], succ_row[Q4_DF_SEL_RANK], vp[Q4_DF_SEL_RANK];
                uint32_t prev = anchor_tok;
                for (uint32_t i = 0u; i < ndraft; i++) {
                    rc = df_load_codebook_row(ctx, Q4_TID_DF_SEL_PRED_CB, prev, pred_row);
                    if (rc != Q4_OK) break;
                    const float *hpi = hp + (size_t)i * Q4_DF_SEL_RANK;
                    for (uint32_t r = 0u; r < Q4_DF_SEL_RANK; r++) vp[r] = pred_row[r] * hpi[r];

                    float sc[Q4_DF_SEL_TOP_K];
                    float best_v = -FLT_MAX;
                    uint32_t best_j = 0u;
                    for (uint32_t j = 0u; j < Q4_DF_SEL_TOP_K; j++) {
                        uint32_t cand = t16_ids[i * Q4_DF_SEL_TOP_K + j];
                        rc = df_load_codebook_row(ctx, Q4_TID_DF_SEL_SUCC_CB, cand, succ_row);
                        if (rc != Q4_OK) break;
                        float bi = 0.0f;
                        for (uint32_t r = 0u; r < Q4_DF_SEL_RANK; r++) bi += succ_row[r] * vp[r];
                        sc[j] = t16_vals[i * Q4_DF_SEL_TOP_K + j] + bi;
                        if (sc[j] > best_v) { best_v = sc[j]; best_j = j; }
                    }
                    if (rc != Q4_OK) break;
                    float z = 0.0f;
                    for (uint32_t j = 0u; j < Q4_DF_SEL_TOP_K; j++) z += expf(sc[j] - best_v);
                    draft_toks_out[i] = t16_ids[i * Q4_DF_SEL_TOP_K + best_j];
                    if (draft_probs_out) draft_probs_out[i] = (z > 0.0f) ? (1.0f / z) : 1.0f;
                    prev = draft_toks_out[i];
                }
                free(hp);
            } else {
                /* Fallback if codebooks absent: pure unary argmax */
                for (uint32_t i = 0u; i < ndraft; i++) {
                    draft_toks_out[i] = t16_ids[i * Q4_DF_SEL_TOP_K];
                    if (draft_probs_out) draft_probs_out[i] = 1.0f;
                }
            }
        }
    }

    free(H);
    return rc;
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

int q4_spec_dflash2_draft(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) {
    if (!ctx || !ctx->ready || !cmd) return Q4_ERR_NOT_INIT;
    uint64_t c0 = q4_read_pcycles();
    uint32_t ndraft = cmd->draft_steps ? cmd->draft_steps : Q4_DF_MAX_DRAFT;
    if (ndraft > Q4_DF_MAX_DRAFT) ndraft = Q4_DF_MAX_DRAFT;

    const size_t blk_bytes = (size_t)(Q4_DF_BLOCK_SIZE * Q4_HIDDEN_SIZE) * sizeof(float);
    float *blk_embd = (float *)malloc(blk_bytes);
    if (!blk_embd) return Q4_ERR_INTERNAL;
    if ((cmd->flags & Q4_STEP_FLAG_HAS_EMBD_IN) && cmd->embd_in_vaddr) {
        if ((cmd->arg[7] & 1ULL) != 0ULL) {
            const uint16_t *src = (const uint16_t *)(uintptr_t)cmd->embd_in_vaddr;
            for (size_t i = 0; i < Q4_DF_BLOCK_SIZE * Q4_HIDDEN_SIZE; i++) {
                blk_embd[i] = q4_bf16_to_f32_bits(src[i]);
            }
        } else {
            memcpy(blk_embd, (const void *)(uintptr_t)cmd->embd_in_vaddr, blk_bytes);
        }
    } else {
        uint32_t mask_id = (ctx->df_hdr && ctx->df_hdr->mask_token_id)
                         ? ctx->df_hdr->mask_token_id : Q4_TOK_DFLASH_MASK;
        int rc = sp_load_embd_row(ctx, cmd->anchor_token_id, blk_embd);
        if (rc != Q4_OK) { free(blk_embd); return rc; }
        rc = sp_load_embd_row(ctx, mask_id, blk_embd + Q4_HIDDEN_SIZE);
        if (rc != Q4_OK) { free(blk_embd); return rc; }
        for (uint32_t b = 2u; b < Q4_DF_BLOCK_SIZE; b++) {
            memcpy(blk_embd + (size_t)b * Q4_HIDDEN_SIZE,
                   blk_embd + Q4_HIDDEN_SIZE, Q4_HIDDEN_SIZE * sizeof(float));
        }
    }

    float    *fn_out   = cmd->hidden_out_vaddr ? (float *)(uintptr_t)cmd->hidden_out_vaddr : NULL;
    uint32_t *out_toks = (cmd->accel_mask & Q4_ACCEL_GPU_LM_HEAD) ? NULL
                       : (cmd->out_tokens_vaddr ? (uint32_t *)(uintptr_t)cmd->out_tokens_vaddr : NULL);
    float    *out_prob = cmd->top16_vals_vaddr ? (float *)(uintptr_t)cmd->top16_vals_vaddr : NULL;
    float    *logits   = (cmd->accel_mask & Q4_ACCEL_GPU_LM_HEAD) ? NULL
                       : (cmd->logits_out_vaddr ? (float *)(uintptr_t)cmd->logits_out_vaddr : NULL);

    int rc = q4_spec_dflash2_block_ref(ctx, blk_embd, cmd->pos_start, cmd->anchor_token_id,
                                       ndraft, cmd->flags, fn_out, out_toks, out_prob, logits);
    free(blk_embd);
    if (cpl) {
        cpl->n_out = ndraft;
        cpl->prof.dflash2_pcycles += q4_read_pcycles() - c0;
    }
    return rc;
}
