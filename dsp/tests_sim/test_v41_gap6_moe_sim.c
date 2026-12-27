/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * dsp/tests_sim/test_v41_gap6_moe_sim.c - Hexagon v81 Simulator Verification for
 *   Live GAP-6 CECAR + PD-LRU + ACE Eq. 4 inside dsp/moe_fused.c
 *
 * Proves on Hexagon ISA (hexagon-sim --mv81):
 *   1. Disabled (Q4_MOE_POLICY_CECAR_OFF, ACE OFF) -> exact 0-ULP memcmp==0 vs baseline.
 *   2. 16 GB full-resident (all_slots_pinned) -> exact 0-ULP memcmp==0 & 0 evals/skips.
 *   3. Live CECAR_FIXED -> converts cold misses to RAM hits while strictly keeping COLD top-1.
 *   4. Live CECAR_PD_LRU -> online dual price pi[0] adapts upward on high miss & stays bounded.
 *   5. Live ACE Eq. 4 + real CRC32-verified Q4AC blob -> prunes cold tail experts (<= 3),
 *      exact cold-load conservation, exact chdr->reserved[16..55] mirror parity,
 *      high-entropy & NO_SKIP guards preserve 0-ULP exact baseline.
 *   6. Fail-closed Q4AC & policy descriptor validation (bad magic, prot_r<4, corrupt CRC32).
 */
#include "q4_dsp_internal.h"
#include "q4_ipc.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Standalone Hexagon-sim runtime stubs for session / VTCM / uDMA ---- */
struct q4_dsp_session {
    q4_vtcm_arena_t vtcm;
    q4_dma_ctx_t    dma;
    uint32_t        n_workers;
    int             hmx_avail;
    uint32_t        flags;
};

void q4_dcache_invalidate(const void *p, size_t n) { (void)p; (void)n; }
void q4_dcache_clean(const void *p, size_t n)      { (void)p; (void)n; }
void q4_dcache_flush_inv(const void *p, size_t n)  { (void)p; (void)n; }
void q4_dma_l2fetch_1d(const void *p, uint32_t n)  { (void)p; (void)n; }
void q4_dma_l2fetch_2d(const void *p, uint32_t w, uint32_t h, uint32_t s) {
    (void)p; (void)w; (void)h; (void)s;
}
int q4_dma_copy_async_1d(q4_dma_ctx_t *d, uint32_t s, void *dst, const void *src, uint32_t n, int sb) {
    (void)d; (void)s; (void)sb;
    memcpy(dst, src, n);
    return Q4_OK;
}
int q4_dma_link_1d(q4_dma_ctx_t *d, uint32_t p, uint32_t n, void *dst, const void *src, uint32_t bytes, int sb) {
    (void)p;
    return q4_dma_copy_async_1d(d, n, dst, src, bytes, sb);
}
int q4_dma_copy_async_1d_va64(q4_dma_ctx_t *d, uint32_t s, void *dst, uint64_t src, uint32_t n, int sb) {
    return q4_dma_copy_async_1d(d, s, dst, (const void *)(uintptr_t)src, n, sb);
}
int q4_dma_link_1d_va64(q4_dma_ctx_t *d, uint32_t p, uint32_t s, void *dst, uint64_t src, uint32_t n, int sb) {
    (void)p;
    return q4_dma_copy_async_1d(d, s, dst, (const void *)(uintptr_t)src, n, sb);
}
int q4_dma_store_async_1d_va64(q4_dma_ctx_t *d, uint32_t s, uint64_t dst, const void *src, uint32_t n, int sb) {
    (void)d; (void)s; (void)sb;
    memcpy((void *)(uintptr_t)dst, src, n);
    return Q4_OK;
}
int q4_dma_copy_async_2d_va64(q4_dma_ctx_t *d, uint32_t s, void *dst, uint64_t src,
                              uint32_t w, uint32_t h, uint32_t ss, uint32_t ds, int sb) {
    (void)d; (void)s; (void)sb;
    const uint8_t *sp = (const uint8_t *)(uintptr_t)src;
    uint8_t *dp = (uint8_t *)dst;
    for (uint32_t r = 0u; r < h; ++r) memcpy(dp + (size_t)r * ds, sp + (size_t)r * ss, w);
    return Q4_OK;
}
uint32_t q4_dma_wait_slot(q4_dma_ctx_t *d, uint32_t slot) { (void)d; (void)slot; return 0u; }
uint32_t q4_dma_wait_all(q4_dma_ctx_t *d) { (void)d; return 0u; }
void q4_pool_dispatch(q4_dsp_session_t *sess, q4_work_fn_t fn, void *arg) {
    uint32_t nw = sess ? sess->n_workers : 1u;
    if (nw == 0u) nw = 1u;
    for (uint32_t w = 0u; w < nw; ++w) fn(arg, w, nw);
}
uint32_t q4_session_n_workers(const q4_dsp_session_t *s) { return s ? s->n_workers : 1u; }
uint32_t q4_session_flags(const q4_dsp_session_t *s)     { return s ? s->flags : 0u; }
uint64_t q4_session_watchdog_limit(const q4_dsp_session_t *s) { (void)s; return 0ULL; }
q4_vtcm_arena_t *q4_session_vtcm(q4_dsp_session_t *s) { return s ? &s->vtcm : NULL; }
q4_dma_ctx_t    *q4_session_dma(q4_dsp_session_t *s)  { return s ? &s->dma  : NULL; }
int  q4_session_lock_hmx(q4_dsp_session_t *s) { return (s && s->hmx_avail) ? Q4_OK : Q4_ERR_HMX_LOCK; }
void q4_session_unlock_hmx(q4_dsp_session_t *s) { (void)s; }
int  q4_session_hmx_available(const q4_dsp_session_t *s) { return (s && s->hmx_avail) ? 1 : 0; }
int  q4_session_hmx_submit(q4_dsp_session_t *s, q4_hmx_job_fn_t fn, void *arg) {
    (void)s; (void)fn; (void)arg;
    return Q4_ERR_HMX_LOCK;
}
int  q4_session_hmx_wait(q4_dsp_session_t *s) { (void)s; return Q4_OK; }
int  q4_session_abort_requested(const q4_dsp_session_t *s) { (void)s; return 0; }
void q4_session_set_diag_stage(q4_dsp_session_t *s, uint32_t st) { (void)s; (void)st; }

const uint16_t q4_fnt_bmask_64[64] __attribute__((aligned(128))) = {
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u
};
void q4_hmx_fill_bias_scale(uint32_t *dst_256b, uint16_t scale_fp16, uint16_t bias_fp16) {
    uint32_t packed = ((uint32_t)bias_fp16 << 16) | (uint32_t)scale_fp16;
    for (uint32_t c = 0u; c < 32u; c++) dst_256b[c] = packed;
    for (uint32_t c = 32u; c < 64u; c++) dst_256b[c] = 0u;
}
void q4_hmx_fill_bias_per_ch(uint32_t *dst_256b, const uint16_t *scale_32, const uint16_t *bias_32) {
    for (uint32_t c = 0u; c < 32u; c++) {
        uint16_t s = scale_32 ? scale_32[c] : 0x3C00u;
        uint16_t b = bias_32  ? bias_32[c]  : 0x0000u;
        dst_256b[c] = ((uint32_t)b << 16) | (uint32_t)s;
    }
    for (uint32_t c = 32u; c < 64u; c++) dst_256b[c] = 0u;
}

static int g_pass = 0;
static int g_fail = 0;

#define SIM_CHECK(cond, msg) do {                                            \
    if (cond) {                                                              \
        g_pass++;                                                            \
    } else {                                                                 \
        g_fail++;                                                            \
        printf("  [FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));           \
    }                                                                        \
} while (0)

typedef struct sim_exp_cb {
    const uint8_t *payload;
    uint32_t       bytes;
    uint64_t       cold_loads;
} sim_exp_cb_t;

static const uint8_t *sim_load_exp(void *user, uint32_t layer_id, uint32_t expert_id,
                                   const q4_expert_desc_t *ed, uint8_t *scratch,
                                   size_t scratch_cap) {
    (void)layer_id; (void)expert_id; (void)ed; (void)scratch; (void)scratch_cap;
    sim_exp_cb_t *c = (sim_exp_cb_t *)user;
    if (!c || !c->payload) return NULL;
    c->cold_loads++;
    return c->payload;
}

static uint32_t sim_crc32_ieee(const uint8_t *data, size_t len) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; ++i) {
        c ^= (uint32_t)data[i];
        for (uint32_t b = 0u; b < 8u; ++b) {
            c = (c >> 1) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(c & 1u)));
        }
    }
    return ~c;
}

static void sim_wr_u16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static uint16_t sim_f32_to_fp16(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static void sim_build_q4ac_blob(uint8_t out[Q4_ACE_FILE_BYTES]) {
    memset(out, 0, Q4_ACE_FILE_BYTES);
    q4_ace_file_hdr_t h;
    memset(&h, 0, sizeof(h));
    h.magic                 = Q4_MAGIC_ACE;
    h.version               = Q4_ACE_VERSION_V1;
    h.header_bytes          = Q4_ACE_HEADER_BYTES;
    h.flags                 = Q4_ACE_FLAG_HAS_CRC32 |
                              Q4_ACE_FLAG_HAS_LAYER_THRESH |
                              Q4_ACE_FLAG_GSP_FP16;
    h.n_layers              = Q4_ACE_NUM_LAYERS;
    h.n_experts             = Q4_ACE_NUM_EXPERTS;
    h.gsp_encoding          = Q4_ACE_ENC_FP16;
    h.protected_top_r       = 4u;
    h.max_skips_per_layer   = 3u;
    h.payload_bytes         = Q4_ACE_GSP_PAYLOAD_BYTES;
    h.default_score_thresh  = 0.702448f;
    h.entropy_guard_thresh  = 1.98f;
    h.min_kept_mass_ratio   = 0.85f;
    h.target_cold_skip_frac = 0.35f;
    h.gsp_q16_scale         = 1.0f;
    h.top4_mass_guard_min   = 0.65f;
    for (uint32_t l = 0u; l < Q4_ACE_NUM_LAYERS; ++l) {
        h.layer_thresh[l] = 0.702448f;
    }
    uint8_t *pay = out + Q4_ACE_HEADER_BYTES;
    for (uint32_t l = 0u; l < Q4_ACE_NUM_LAYERS; ++l) {
        for (uint32_t e = 0u; e < Q4_ACE_NUM_EXPERTS; ++e) {
            float g = (e < 16u) ? 4.0f : 0.40f;
            sim_wr_u16(pay + ((size_t)l * Q4_ACE_NUM_EXPERTS + e) * 2u, sim_f32_to_fp16(g));
        }
    }
    h.payload_crc32 = sim_crc32_ieee(pay, Q4_ACE_GSP_PAYLOAD_BYTES);
    h.header_crc32  = 0u;
    memcpy(out, &h, sizeof(h));
    h.header_crc32  = sim_crc32_ieee(out, Q4_ACE_HEADER_BYTES);
    memcpy(out, &h, sizeof(h));
}

static void sim_fill_policy_defaults(q4_moe_policy_desc_t *d) {
    memset(d, 0, sizeof(*d));
    d->magic                = Q4_MOE_POLICY_MAGIC;
    d->version              = Q4_MOE_POLICY_VERSION;
    d->cecar_mode           = Q4_MOE_POLICY_CECAR_OFF;
    d->cecar_beta           = 0.10f;
    d->cecar_kappa          = 2.5f;
    d->cecar_eta            = 0.015f;
    d->cecar_ell0           = 0.25f;
    d->cecar_pi_max         = 4.0f;
    d->ace_protected_top_r  = 4u;
    d->ace_max_skips        = 3u;
    d->ace_default_thresh   = 0.702448f;
    d->ace_entropy_guard    = 1.98f;
    d->ace_entropy_tight    = 1.50f;
    d->ace_top4_mass_min    = 0.65f;
    d->ace_min_kept_mass    = 0.85f;
    d->ace_arabic_ent_scale = 0.85f;
}

int main(void) {
    printf("=== Hexagon GAP-6 Live CECAR + PD-LRU + ACE Eq. 4 Sim Suite ===\n");
    const uint32_t inter = 8u;
    q4_rm_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic             = Q4_MAGIC_RM;
    hdr.n_layers          = 1u;
    hdr.hidden_size       = 2048u;
    hdr.n_experts         = 256u;
    hdr.n_experts_used    = 8u;
    hdr.expert_inter_size = inter;
    hdr.shared_inter_size = inter;
    hdr.router_scale      = 1.0f;

    const size_t g_b   = (size_t)inter * 2048u * sizeof(float);
    const size_t d_b   = (size_t)2048u * inter * sizeof(float);
    const size_t exp_b = g_b * 2u + d_b;
    uint8_t *exp_hot   = (uint8_t *)calloc(1u, exp_b);
    uint8_t *exp_cold  = (uint8_t *)calloc(1u, exp_b);
    SIM_CHECK(exp_hot && exp_cold, "alloc synthetic F32 expert payloads");
    for (size_t i = 0u; i < exp_b / sizeof(float); ++i) {
        ((float *)exp_hot)[i]  = sinf((float)(i * 11u + 3u) * 0.01f) * 0.05f;
        ((float *)exp_cold)[i] = cosf((float)(i * 13u + 7u) * 0.01f) * 0.03f;
    }

    q4_expert_desc_t *edir = (q4_expert_desc_t *)calloc(256u, sizeof(q4_expert_desc_t));
    for (uint32_t e = 0u; e < 256u; ++e) {
        edir[e].total_bytes = (uint32_t)exp_b;
        edir[e].gate_off    = 0u;
        edir[e].gate_bytes  = (uint32_t)g_b;
        edir[e].up_off      = (uint32_t)g_b;
        edir[e].up_bytes    = (uint32_t)g_b;
        edir[e].down_off    = (uint32_t)(2u * g_b);
        edir[e].down_bytes  = (uint32_t)d_b;
        edir[e].gate_qtype  = Q4_QT_F32;
        edir[e].up_qtype    = Q4_QT_F32;
        edir[e].down_qtype  = Q4_QT_F32;
        edir[e].layout_mode = Q4_LAYOUT_ROW_MAJOR;
    }

    float *w_router = (float *)calloc(256u * 2048u, sizeof(float));
    SIM_CHECK(w_router != NULL, "alloc router");
    for (uint32_t e = 0u; e < 256u; ++e) {
        w_router[(size_t)e * 2048u + 0u] = -4.0f;
        w_router[(size_t)e * 2048u + 1u] = -8.0f;
        w_router[(size_t)e * 2048u + 2u] = -8.0f;
    }
    /* x[0]=1 -> CECAR test: COLD top-1 e=0, resident e={1,2,3,8,9,10,11}, cold e={4,5,6,7} */
    w_router[0u  * 2048u] = 5.20f;
    w_router[1u  * 2048u] = 4.40f;
    w_router[2u  * 2048u] = 4.10f;
    w_router[3u  * 2048u] = 3.90f;
    w_router[4u  * 2048u] = 3.10f;
    w_router[5u  * 2048u] = 3.05f;
    w_router[6u  * 2048u] = 3.02f;
    w_router[7u  * 2048u] = 3.00f;
    w_router[8u  * 2048u] = 2.97f;
    w_router[9u  * 2048u] = 2.96f;
    w_router[10u * 2048u] = 2.95f;
    w_router[11u * 2048u] = 2.94f;
    /* x[1]=1 -> ACE test: sharp resident top-4 {1,2,3,8} + cold low-GSP tail {40,41,42,43} */
    w_router[1u  * 2048u + 1u] = 6.20f;
    w_router[2u  * 2048u + 1u] = 5.40f;
    w_router[3u  * 2048u + 1u] = 4.80f;
    w_router[8u  * 2048u + 1u] = 4.50f;
    w_router[40u * 2048u + 1u] = 2.40f;
    w_router[41u * 2048u + 1u] = 2.20f;
    w_router[42u * 2048u + 1u] = 2.00f;
    w_router[43u * 2048u + 1u] = 1.80f;
    /* x[2]=1 -> High-entropy guard test */
    w_router[1u  * 2048u + 2u] = 3.04f;
    w_router[2u  * 2048u + 2u] = 3.03f;
    w_router[3u  * 2048u + 2u] = 3.02f;
    w_router[8u  * 2048u + 2u] = 3.01f;
    w_router[40u * 2048u + 2u] = 3.00f;
    w_router[41u * 2048u + 2u] = 2.99f;
    w_router[42u * 2048u + 2u] = 2.98f;
    w_router[43u * 2048u + 2u] = 2.97f;

    q4_tensor_desc_t rdesc;
    memset(&rdesc, 0, sizeof(rdesc));
    rdesc.dims[0] = 2048u; rdesc.dims[1] = 256u; rdesc.n_dims = 2u;
    rdesc.qtype = Q4_QT_F32; rdesc.layout_mode = Q4_LAYOUT_ROW_MAJOR;
    rdesc.tensor_id = Q4_TID_FFN_GATE_INP; rdesc.layer_id = 0u;

    const uint32_t res_eids[7] = { 1u, 2u, 3u, 8u, 9u, 10u, 11u };
    const size_t tbl_sz = sizeof(q4_exp_cache_hdr_t) + 256u * sizeof(uint32_t) + 7u * sizeof(q4_exp_slot_t);
    uint8_t *tbl = (uint8_t *)aligned_alloc(128u, (tbl_sz + 127u) & ~127u);
    SIM_CHECK(tbl != NULL, "alloc aligned chdr table");
    memset(tbl, 0, (tbl_sz + 127u) & ~127u);
    q4_exp_cache_hdr_t *ch = (q4_exp_cache_hdr_t *)tbl;
    ch->magic               = 0x43584534u;
    ch->max_slots           = 7u;
    ch->n_pinned_slots      = 7u;
    ch->n_layers_indexed    = 1u;
    ch->n_experts_per_layer = 256u;
    ch->lookup_table_off    = sizeof(q4_exp_cache_hdr_t);
    ch->slots_off           = ch->lookup_table_off + 256u * sizeof(uint32_t);
    uint32_t *lu = (uint32_t *)(tbl + ch->lookup_table_off);
    for (uint32_t e = 0u; e < 256u; ++e) lu[e] = Q4_SLOT_INVALID;
    q4_exp_slot_t *sl = (q4_exp_slot_t *)(tbl + ch->slots_off);
    for (uint32_t i = 0u; i < 7u; ++i) {
        lu[res_eids[i]]  = i;
        sl[i].packed_key = q4_pack_expert_key(0u, (uint16_t)res_eids[i]);
        sl[i].state      = Q4_SLOT_PINNED;
        sl[i].dsp_vaddr  = (uint64_t)(uintptr_t)exp_hot;
    }

    q4_state_desc_t st;
    memset(&st, 0, sizeof(st));
    st.rm_header_vaddr     = (uint64_t)(uintptr_t)&hdr;
    st.expert_dir_vaddr    = (uint64_t)(uintptr_t)edir;
    st.exp_cache_hdr_vaddr = (uint64_t)(uintptr_t)ch;

    q4_engine_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    SIM_CHECK(q4_engine_init(&ctx, NULL, NULL, &st, NULL, 8u) == Q4_OK, "q4_engine_init ok");
    ctx.layer_t[0][Q4_TID_FFN_GATE_INP] = (q4_tensor_view_t){
        .data = (const uint8_t *)w_router, .desc = &rdesc,
        .k_cols = 2048u, .n_rows = 256u, .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR
    };
    sim_exp_cb_t cb = { exp_cold, (uint32_t)exp_b, 0ULL };
    ctx.host_exp_fn   = sim_load_exp;
    ctx.host_exp_user = &cb;

    float *x_cecar = (float *)calloc(2048u, sizeof(float));
    float *x_ace   = (float *)calloc(2048u, sizeof(float));
    float *x_hent  = (float *)calloc(2048u, sizeof(float));
    float *y_base  = (float *)calloc(2048u, sizeof(float));
    float *y_cur   = (float *)calloc(2048u, sizeof(float));
    float *y_ace_b = (float *)calloc(2048u, sizeof(float));
    float *y_hent_b = (float *)calloc(2048u, sizeof(float));
    x_cecar[0] = 1.0f;
    x_ace[1]   = 1.0f;
    x_hent[2]  = 1.0f;

    /* 1. Baseline OFF -> 0-ULP bit-identical */
    cb.cold_loads = 0ULL;
    SIM_CHECK(q4_moe_layer_forward(&ctx, 0u, x_cecar, 1u, Q4_STEP_FLAG_REF_C_KERNELS, y_base, NULL) == Q4_OK,
              "baseline forward ok");
    SIM_CHECK(cb.cold_loads == 5ULL, "baseline incurs 5 cold misses");

    SIM_CHECK(q4_moe_layer_forward(&ctx, 0u, x_cecar, 1u, Q4_STEP_FLAG_REF_C_KERNELS, y_cur, NULL) == Q4_OK &&
              memcmp(y_base, y_cur, 2048u * sizeof(float)) == 0,
              "disabled policy exact 0-ULP bit-identical");

    /* 2. 16 GB all_slots_pinned bypass -> 0-ULP exact */
    q4_moe_policy_desc_t desc;
    sim_fill_policy_defaults(&desc);
    desc.cecar_mode = Q4_MOE_POLICY_CECAR_FIXED;
    desc.cecar_beta = 0.20f;
    SIM_CHECK(q4_engine_set_moe_policy(&ctx, &desc, NULL, 0u) == Q4_OK, "set CECAR_FIXED ok");
    ch->n_pinned_slots = 256u;
    cb.cold_loads = 0ULL;
    SIM_CHECK(q4_moe_layer_forward(&ctx, 0u, x_cecar, 1u, Q4_STEP_FLAG_REF_C_KERNELS, y_cur, NULL) == Q4_OK &&
              memcmp(y_base, y_cur, 2048u * sizeof(float)) == 0 &&
              ctx.moe_policy.cecar_evals == 0ULL,
              "16 GB all_slots_pinned exact 0-ULP bypass");
    ch->n_pinned_slots = 7u;

    /* 3. Live CECAR_FIXED -> 5 -> 1 cold misses, COLD top-1 preserved */
    cb.cold_loads = 0ULL;
    SIM_CHECK(q4_moe_layer_forward(&ctx, 0u, x_cecar, 1u, Q4_STEP_FLAG_REF_C_KERNELS, y_cur, NULL) == Q4_OK,
              "CECAR_FIXED forward ok");
    q4_moe_policy_stats_t mpst;
    q4_engine_get_moe_policy_stats(&ctx, &mpst);
    const q4_exp_cache_policy_shm_t *pshm =
        (const q4_exp_cache_policy_shm_t *)(const void *)(ch->reserved + Q4_EXP_CACHE_POLICY_SHM_OFF);
    SIM_CHECK(cb.cold_loads == 1ULL && mpst.cecar_hits == 4ULL &&
              mpst.cecar_misses_unbiased == 5ULL && mpst.cecar_misses_selected == 1ULL,
              "CECAR_FIXED cuts cold misses 5 -> 1 while keeping COLD top-1");
    SIM_CHECK(pshm->magic == Q4_MOE_POLICY_MAGIC && pshm->dsp_cecar_hits == 4ULL,
              "chdr mirror reports live dsp_cecar_hits=4");

    /* 4. Live PD-LRU dual price adaptation */
    w_router[4u * 2048u] = 3.12f;
    w_router[5u * 2048u] = 3.10f;
    w_router[6u * 2048u] = 3.08f;
    w_router[7u * 2048u] = 3.06f;
    sim_fill_policy_defaults(&desc);
    desc.cecar_mode  = Q4_MOE_POLICY_CECAR_PD_LRU;
    desc.cecar_beta  = 0.05f;
    desc.cecar_kappa = 2.5f;
    SIM_CHECK(q4_engine_set_moe_policy(&ctx, &desc, NULL, 0u) == Q4_OK, "set PD-LRU ok");
    for (int i = 0; i < 30; ++i) {
        (void)q4_moe_layer_forward(&ctx, 0u, x_cecar, 1u, Q4_STEP_FLAG_REF_C_KERNELS, y_cur, NULL);
    }
    q4_engine_get_moe_policy_stats(&ctx, &mpst);
    SIM_CHECK(mpst.cecar_hits > 0ULL && mpst.pdlru_pi_max > 0.0f && mpst.pdlru_pi_max <= 4.0001f,
              "PD-LRU adapts pi[0] and achieves live cecar_hits > 0");

    /* 5. Live ACE Eq. 4 + CRC32-verified Q4AC blob */
    q4_engine_disable_moe_policy(&ctx);
    cb.cold_loads = 0ULL;
    SIM_CHECK(q4_moe_layer_forward(&ctx, 0u, x_ace, 1u, Q4_STEP_FLAG_REF_C_KERNELS, y_ace_b, NULL) == Q4_OK &&
              cb.cold_loads == 4ULL, "ACE baseline incurs 4 cold tail loads");
    SIM_CHECK(q4_moe_layer_forward(&ctx, 0u, x_hent, 1u, Q4_STEP_FLAG_REF_C_KERNELS, y_hent_b, NULL) == Q4_OK,
              "high-entropy baseline ok");

    uint8_t *q4ac = (uint8_t *)calloc(1u, Q4_ACE_FILE_BYTES);
    SIM_CHECK(q4ac != NULL, "alloc Q4AC blob");
    sim_build_q4ac_blob(q4ac);
    sim_fill_policy_defaults(&desc);
    desc.flags          = Q4_MOE_POLICY_FLAG_ACE_ENABLE |
                          Q4_MOE_POLICY_FLAG_ACE_EQ4_VAR |
                          Q4_MOE_POLICY_FLAG_ACE_HAS_Q4AC;
    desc.ace_q4ac_bytes = Q4_ACE_FILE_BYTES;
    SIM_CHECK(q4_engine_set_moe_policy(&ctx, &desc, q4ac, Q4_ACE_FILE_BYTES) == Q4_OK,
              "load CRC32-verified Q4AC into DSP ctx");

    cb.cold_loads = 0ULL;
    SIM_CHECK(q4_moe_layer_forward(&ctx, 0u, x_ace, 1u, Q4_STEP_FLAG_REF_C_KERNELS, y_cur, NULL) == Q4_OK,
              "live ACE Eq. 4 forward ok");
    q4_engine_get_moe_policy_stats(&ctx, &mpst);
    SIM_CHECK(mpst.ace_experts_skipped > 0ULL && mpst.ace_experts_skipped <= 3ULL &&
              cb.cold_loads + mpst.ace_experts_skipped == 4ULL &&
              mpst.ace_ufs_bytes_saved == mpst.ace_experts_skipped * (uint64_t)exp_b,
              "live ACE Eq. 4 skips 1..3 cold tail experts with exact UFS savings");
    SIM_CHECK(pshm->dsp_ace_skipped == mpst.ace_experts_skipped,
              "chdr mirror reports live dsp_ace_skipped");

    const uint64_t sk0 = mpst.ace_experts_skipped;
    SIM_CHECK(q4_moe_layer_forward(&ctx, 0u, x_hent, 1u, Q4_STEP_FLAG_REF_C_KERNELS, y_cur, NULL) == Q4_OK &&
              memcmp(y_cur, y_hent_b, 2048u * sizeof(float)) == 0,
              "high-entropy guard blocks skipping with 0-ULP exact output");
    q4_engine_get_moe_policy_stats(&ctx, &mpst);
    SIM_CHECK(mpst.ace_experts_skipped == sk0 && mpst.ace_guard_overrides > 0ULL,
              "high-entropy guard recorded override & 0 skips");

    /* 5b. Sacred Arabic/Quran Zero-Logit-Shift Guard on BOTH CECAR (FIXED & PD-LRU) AND ACE:
     *     Even with pre-warmed pdlru_pi[0] > 0, cecar_beta > 0, AND ACE enabled, setting
     *     Q4_MOE_POLICY_FLAG_ACE_AR_HARD + Q4_ACE_TOK_FLAG_ARABIC_PROTECT MUST produce
     *     cecar_rerouted==0, ace_skips==0, and 0-ULP bit-exact baseline output on BOTH
     *     REF_C and native Hexagon HVX router paths! */
    {
        float *y_hvx_base_cecar = (float *)calloc(2048u, sizeof(float));
        float *y_hvx_base_ace   = (float *)calloc(2048u, sizeof(float));
        SIM_CHECK(y_hvx_base_cecar && y_hvx_base_ace, "alloc HVX baseline buffers");

        /* Restore clean x_cecar logits (step 4 bumped e=4..7 slightly) */
        w_router[4u * 2048u] = 3.10f;
        w_router[5u * 2048u] = 3.05f;
        w_router[6u * 2048u] = 3.02f;
        w_router[7u * 2048u] = 3.00f;

        q4_engine_disable_moe_policy(&ctx);
        SIM_CHECK(q4_moe_layer_forward(&ctx, 0u, x_cecar, 1u, Q4_STEP_FLAG_REF_C_KERNELS, y_base, NULL) == Q4_OK,
                  "ar-guard REF_C cecar baseline ok");
        SIM_CHECK(q4_moe_layer_forward(&ctx, 0u, x_cecar, 1u, 0u, y_hvx_base_cecar, NULL) == Q4_OK,
                  "ar-guard HVX cecar baseline ok");
        SIM_CHECK(q4_moe_layer_forward(&ctx, 0u, x_ace, 1u, 0u, y_hvx_base_ace, NULL) == Q4_OK,
                  "ar-guard HVX ace baseline ok");

        /* First warm PD-LRU pi[0] > 0 on a non-Arabic turn so pi > 0 is actively non-zero! */
        sim_fill_policy_defaults(&desc);
        desc.cecar_mode     = Q4_MOE_POLICY_CECAR_PD_LRU;
        desc.cecar_beta     = 0.20f;
        desc.cecar_kappa    = 0.50f;
        desc.flags          = Q4_MOE_POLICY_FLAG_ACE_ENABLE |
                              Q4_MOE_POLICY_FLAG_ACE_EQ4_VAR |
                              Q4_MOE_POLICY_FLAG_ACE_AR_HARD |
                              Q4_MOE_POLICY_FLAG_ACE_HAS_Q4AC;
        desc.ace_q4ac_bytes = Q4_ACE_FILE_BYTES;
        desc.ace_token_flags = 0u;
        q4_engine_reset_moe_policy(&ctx);
        SIM_CHECK(q4_engine_set_moe_policy(&ctx, &desc, q4ac, Q4_ACE_FILE_BYTES) == Q4_OK,
                  "set PD-LRU + ACE + AR_HARD ok");
        for (int i = 0; i < 10; ++i) {
            (void)q4_moe_layer_forward(&ctx, 0u, x_cecar, 1u, Q4_STEP_FLAG_REF_C_KERNELS, y_cur, NULL);
        }
        q4_engine_get_moe_policy_stats(&ctx, &mpst);
        SIM_CHECK(mpst.cecar_rerouted_slots > 0ULL && mpst.pdlru_pi_max > 0.0f,
                  "non-Arabic PD-LRU warms pi[0] > 0 and reroutes normally");

        /* Now activate Q4_ACE_TOK_FLAG_ARABIC_PROTECT with ace_ar_hard=1 */
        desc.ace_token_flags = Q4_ACE_TOK_FLAG_ARABIC_PROTECT;
        SIM_CHECK(q4_engine_set_moe_policy(&ctx, &desc, q4ac, Q4_ACE_FILE_BYTES) == Q4_OK,
                  "latch ARABIC_PROTECT on live PD-LRU + ACE policy");
        q4_engine_get_moe_policy_stats(&ctx, &mpst);
        const uint64_t rr0 = mpst.cecar_rerouted_slots;
        const uint64_t ch0 = mpst.cecar_hits;
        const uint64_t as0 = mpst.ace_experts_skipped;

        /* PD-LRU + ACE on x_cecar (REF_C + HVX) -> 0 reroutes, 0 skips, 0-ULP bit-exact! */
        cb.cold_loads = 0ULL;
        SIM_CHECK(q4_moe_layer_forward(&ctx, 0u, x_cecar, 1u, Q4_STEP_FLAG_REF_C_KERNELS, y_cur, NULL) == Q4_OK &&
                  memcmp(y_cur, y_base, 2048u * sizeof(float)) == 0 && cb.cold_loads == 5ULL,
                  "ARABIC_PROTECT + AR_HARD forces 0-ULP exact PD-LRU routing on REF_C (5 cold loads)");
        cb.cold_loads = 0ULL;
        SIM_CHECK(q4_moe_layer_forward(&ctx, 0u, x_cecar, 1u, 0u, y_cur, NULL) == Q4_OK &&
                  memcmp(y_cur, y_hvx_base_cecar, 2048u * sizeof(float)) == 0 && cb.cold_loads == 5ULL,
                  "ARABIC_PROTECT + AR_HARD forces 0-ULP exact PD-LRU routing on Hexagon HVX");
        /* PD-LRU + ACE on x_ace (REF_C + HVX) -> 0 reroutes, 0 skips, 0-ULP bit-exact! */
        cb.cold_loads = 0ULL;
        SIM_CHECK(q4_moe_layer_forward(&ctx, 0u, x_ace, 1u, Q4_STEP_FLAG_REF_C_KERNELS, y_cur, NULL) == Q4_OK &&
                  memcmp(y_cur, y_ace_b, 2048u * sizeof(float)) == 0 && cb.cold_loads == 4ULL,
                  "ARABIC_PROTECT + AR_HARD blocks ACE skip & CECAR nudge on x_ace REF_C");
        cb.cold_loads = 0ULL;
        SIM_CHECK(q4_moe_layer_forward(&ctx, 0u, x_ace, 1u, 0u, y_cur, NULL) == Q4_OK &&
                  memcmp(y_cur, y_hvx_base_ace, 2048u * sizeof(float)) == 0 && cb.cold_loads == 4ULL,
                  "ARABIC_PROTECT + AR_HARD blocks ACE skip & CECAR nudge on x_ace Hexagon HVX");

        /* Also verify CECAR_FIXED mode under ARABIC_PROTECT + AR_HARD -> 0 reroutes, 0-ULP exact! */
        desc.cecar_mode = Q4_MOE_POLICY_CECAR_FIXED;
        desc.cecar_beta = 0.50f;
        SIM_CHECK(q4_engine_set_moe_policy(&ctx, &desc, q4ac, Q4_ACE_FILE_BYTES) == Q4_OK,
                  "switch to CECAR_FIXED under ARABIC_PROTECT + AR_HARD");
        SIM_CHECK(q4_moe_layer_forward(&ctx, 0u, x_cecar, 1u, Q4_STEP_FLAG_REF_C_KERNELS, y_cur, NULL) == Q4_OK &&
                  memcmp(y_cur, y_base, 2048u * sizeof(float)) == 0,
                  "ARABIC_PROTECT + AR_HARD forces 0-ULP exact CECAR_FIXED routing");

        q4_engine_get_moe_policy_stats(&ctx, &mpst);
        SIM_CHECK(mpst.cecar_rerouted_slots == rr0 &&
                  mpst.cecar_hits == ch0 &&
                  mpst.ace_experts_skipped == as0 &&
                  mpst.cecar_mode == Q4_MOE_POLICY_CECAR_FIXED,
                  "Sacred Arabic guard enforces cecar_reroutes==0 & ace_skips==0 while policy stays armed");

        /* Restore ACE-only desc for Section 6 negative tests */
        sim_fill_policy_defaults(&desc);
        desc.flags          = Q4_MOE_POLICY_FLAG_ACE_ENABLE |
                              Q4_MOE_POLICY_FLAG_ACE_EQ4_VAR |
                              Q4_MOE_POLICY_FLAG_ACE_HAS_Q4AC;
        desc.ace_q4ac_bytes = Q4_ACE_FILE_BYTES;
        free(y_hvx_base_cecar);
        free(y_hvx_base_ace);
    }

    /* 6. Fail-closed Q4AC corrupt CRC32 + bad bounds */
    q4ac[Q4_ACE_HEADER_BYTES + 11u] ^= 0x55u;
    SIM_CHECK(q4_engine_set_moe_policy(&ctx, &desc, q4ac, Q4_ACE_FILE_BYTES) == Q4_ERR_BAD_MAGIC,
              "reject corrupt Q4AC CRC32 fail-closed");
    desc.flags = Q4_MOE_POLICY_FLAG_ACE_ENABLE;
    desc.ace_q4ac_bytes = 0u;
    desc.ace_protected_top_r = 2u;
    SIM_CHECK(q4_engine_set_moe_policy(&ctx, &desc, NULL, 0u) == Q4_ERR_INVALID_ARG,
              "reject ace_protected_top_r < 4 fail-closed");

    q4_engine_destroy(&ctx);
    free(q4ac);
    free(x_cecar); free(x_ace); free(x_hent);
    free(y_base); free(y_cur); free(y_ace_b); free(y_hent_b);
    free(tbl); free(w_router); free(edir);
    free(exp_hot); free(exp_cold);

    printf("GAP6 MOE SIM SUMMARY: pass=%d fails=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
