/*
 * q4_vtcm_layout.h — Portable 4 MiB / 8 MiB (v79/v81) / 12 MiB (v85 SM8975)
 * VTCM Overlay Layout Planner
 *
 * Shared verbatim by dsp/vtcm_mgr.c (Hexagon cDSP) and host-ref unit tests
 * (dsp/tests_sim/test_golden_host.c) so every tier's alignment, non-overlap,
 * budget compliance, deeper prefetch ring, and lowered HMX overlap threshold
 * are deterministically verified on both host and DSP.
 *
 * Clean-room Apache-2.0, portable ISO C11.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef Q4_VTCM_LAYOUT_H
#define Q4_VTCM_LAYOUT_H

#include "q4_dsp_internal.h"
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_VTCM_TIER_12MB_OVERLAY_MIN (12000u * 1024u) /* >= 12 MiB VTCM (Hexagon v85 / SM8975) */
#define Q4_VTCM_TIER_8MB_OVERLAY_MIN  (8096u  * 1024u) /* >=  8 MiB VTCM (Mode A2/D exact 8,096 KiB) */
#define Q4_VTCM_EXPERT_SLOT_12MB      (3072u  * 1024u) /* 2 x 3,072 KiB ping-pong on 12 MiB     */
#define Q4_VTCM_TLB_PAGE_BYTES        (4u * 1024u * 1024u) /* Hexagon HMX 4 MiB VTCM TLB page   */
#define Q4_VTCM_HMX_TAIL_GUARD        (8u * 1024u)         /* :deep +0x7C hardware tail guard   */

/* Return 1 iff [ptr, ptr + bytes + 8 KiB) lies strictly inside a single 4 MiB VTCM TLB page. */
static inline int q4_vtcm_hmx_range_safe(const uint8_t *ptr, size_t bytes) {
    if (!ptr || bytes == 0u) return 0;
    if (bytes > (size_t)(Q4_VTCM_TLB_PAGE_BYTES - Q4_VTCM_HMX_TAIL_GUARD)) return 0;
    const uintptr_t va      = (uintptr_t)ptr;
    const uintptr_t in_page = va & ((uintptr_t)Q4_VTCM_TLB_PAGE_BYTES - 1u);
    return (in_page + bytes + (size_t)Q4_VTCM_HMX_TAIL_GUARD <= (size_t)Q4_VTCM_TLB_PAGE_BYTES)
               ? 1 : 0;
}

/* 4 MiB VTCM TLB page-aware bump helper (matching qsa_hmx_vtcm_sec_off_ex in qsa_attn.c):
 * advances p to the next 4 MiB page boundary whenever [p, p + bytes + 8 KiB) would cross
 * a 4 MiB TLB page relative to actual VA (p % 4 MiB). Returns NULL if out of [p, ov_end]. */
static inline uint8_t *q4_vtcm_bump_hmx(uint8_t *p, const uint8_t *ov_end,
                                        size_t bytes, size_t align) {
    if (!p || !ov_end || p > ov_end || align == 0u || bytes == 0u) return NULL;
    if (bytes > (size_t)(Q4_VTCM_TLB_PAGE_BYTES - Q4_VTCM_HMX_TAIL_GUARD)) return NULL;
    uintptr_t va = ((uintptr_t)p + (align - 1u)) & ~(align - 1u);
    if (va < (uintptr_t)p) return NULL;
    const uintptr_t in_page = va & ((uintptr_t)Q4_VTCM_TLB_PAGE_BYTES - 1u);
    if (in_page + bytes + (size_t)Q4_VTCM_HMX_TAIL_GUARD > (size_t)Q4_VTCM_TLB_PAGE_BYTES) {
        const uintptr_t next_p = (va + ((uintptr_t)Q4_VTCM_TLB_PAGE_BYTES - 1u)) &
                                 ~((uintptr_t)Q4_VTCM_TLB_PAGE_BYTES - 1u);
        if (next_p < va) return NULL;
        va = next_p;
    }
    if ((const uint8_t *)va > ov_end || (size_t)(ov_end - (const uint8_t *)va) < bytes) {
        return NULL;
    }
    return (uint8_t *)va;
}

/* Carve one 4 MiB-page-safe HMX crouton buffer + one disjoint non-HMX HVX scratch buffer
 * inside a raw VTCM slot [buf, buf + buf_bytes). Returns 1 on success, 0 if impossible. */
static inline int q4_vtcm_pick_hmx_and_scratch(uint8_t *buf, size_t buf_bytes,
                                               size_t hmx_bytes, size_t scratch_bytes,
                                               uint8_t **out_hmx, uint8_t **out_scratch) {
    if (!buf || !out_hmx || !out_scratch || buf_bytes < hmx_bytes + scratch_bytes) return 0;
    uint8_t *buf_end = buf + buf_bytes;
    uint8_t *h = q4_vtcm_bump_hmx(buf, buf_end, hmx_bytes, Q4_HMX_CROUTON_BYTES);
    if (!h) return 0;
    uint8_t *after = (uint8_t *)(((uintptr_t)(h + hmx_bytes) + 127u) & ~(uintptr_t)127u);
    if (after >= h + hmx_bytes && after <= buf_end &&
        (size_t)(buf_end - after) >= scratch_bytes) {
        *out_hmx     = h;
        *out_scratch = after;
        return 1;
    }
    if ((size_t)(h - buf) >= scratch_bytes) {
        *out_hmx     = h;
        *out_scratch = buf;
        return 1;
    }
    return 0;
}

/* Greedy 4 MiB-page-aware placer for an array of HMX buffers within [start, limit):
 * fills pre-boundary gaps with smaller HMX buffers before advancing to the next 4 MiB page.
 * Returns 1 iff all n buffers were placed strictly inside [start, limit) with 0 crossings. */
static inline int q4_vtcm_pack_hmx_set(uint8_t *start, const uint8_t *limit,
                                       const size_t *sizes, uint8_t **outs,
                                       uint32_t n) {
    if (!start || !limit || start > limit || n > 16u) return 0;
    const uintptr_t p_va = ((uintptr_t)start + ((uintptr_t)Q4_HMX_CROUTON_BYTES - 1u)) &
                           ~((uintptr_t)Q4_HMX_CROUTON_BYTES - 1u);
    if (p_va < (uintptr_t)start || (const uint8_t *)p_va > limit) return 0;
    uint8_t placed[16];
    memset(placed, 0, sizeof(placed));
    uint8_t *p = (uint8_t *)p_va;
    for (uint32_t done = 0u; done < n; ) {
        const uintptr_t in_page = (uintptr_t)p & ((uintptr_t)Q4_VTCM_TLB_PAGE_BYTES - 1u);
        const size_t page_rem   = (size_t)Q4_VTCM_TLB_PAGE_BYTES - (size_t)in_page;
        int picked = -1;
        for (uint32_t i = 0u; i < n; ++i) {
            if (placed[i]) continue;
            if (sizes[i] == 0u) return 0;
            if (sizes[i] + (size_t)Q4_VTCM_HMX_TAIL_GUARD <= page_rem &&
                (size_t)(limit - p) >= sizes[i]) {
                picked = (int)i;
                break;
            }
        }
        if (picked >= 0) {
            outs[picked]   = p;
            placed[picked] = 1u;
            p             += sizes[picked];
            done++;
        } else {
            /* Advance to next 4 MiB TLB page boundary for the first remaining unplaced buffer. */
            int first = -1;
            for (uint32_t i = 0u; i < n; ++i) {
                if (!placed[i]) { first = (int)i; break; }
            }
            if (first < 0) break;
            uint8_t *np = q4_vtcm_bump_hmx(p, limit, sizes[first], Q4_HMX_CROUTON_BYTES);
            if (!np) return 0;
            outs[first]   = np;
            placed[first] = 1u;
            p             = np + sizes[first];
            done++;
        }
    }
    return 1;
}

static inline void q4_vtcm_layout_overlays_impl(q4_vtcm_arena_t *a) {
    if (!a) return;
    uint8_t *ov = a->overlay_base;
    uint32_t sz = a->overlay_bytes;
    const int is_12mb = (sz >= Q4_VTCM_TIER_12MB_OVERLAY_MIN) ? 1 : 0;

    a->is_v85_12mb         = (uint8_t)is_12mb;
    a->prefetch_ring_slots = is_12mb ? 32u : 16u;
    a->hmx_overlap_min_k   = is_12mb ? 2048u : 4096u;

    /* ---- Mode A: Fused Routed MoE ---- */
    memset(&a->moe, 0, sizeof(a->moe));
    if (is_12mb) {
        /* Native 12 MiB VTCM (v85 / SM8975): 2 x 3,072 KiB whole-expert ping-pong + 2x act/scratch */
        const uint32_t slot = Q4_VTCM_EXPERT_SLOT_12MB; /* 3,072 KiB */
        a->moe.expert_buf[0]     = ov;
        a->moe.expert_buf[1]     = ov + slot;
        a->moe.expert_buf_bytes  = slot;
        a->moe.whole_expert_mode = 1;
        uint8_t *p = ov + 2u * slot; /* +6,144 KiB */
        a->moe.x_moe             = p; p += 1024u * 1024u; a->moe.x_moe_bytes = 1024u * 1024u;
        a->moe.y_moe             = p; p += 1024u * 1024u; a->moe.y_moe_bytes = 1024u * 1024u;
        a->moe.inter             = p; p +=  768u * 1024u; a->moe.inter_bytes =  768u * 1024u;
        a->moe.hmx_act           = p; p +=  512u * 1024u;
        a->moe.hmx_wgt           = p; p += 1024u * 1024u;
        a->moe.hmx_out           = p; p +=   64u * 1024u;
        a->moe.worker_scratch    = p;                     /* +10,560 KiB */
        a->moe.worker_stride     = 64u   * 1024u;         /* 12 * 64 KiB = 768 KiB -> 11,328 KiB <= 12,000 KiB */
    } else if (sz >= Q4_VTCM_TIER_8MB_OVERLAY_MIN) {
        /* Full 8 MB VTCM layout matching HEXAGON_V81_HMX_NOTES.md Sec. 7.2 */
        uint32_t slot = Q4_VTCM_EXPERT_SLOT_FULL; /* 2,176 KiB */
        a->moe.expert_buf[0]     = ov;
        a->moe.expert_buf[1]     = ov + slot;
        a->moe.expert_buf_bytes  = slot;
        a->moe.whole_expert_mode = 1;
        uint8_t *p = ov + 2u * slot;
        a->moe.x_moe             = p; p += 512u * 1024u; a->moe.x_moe_bytes = 512u * 1024u;
        a->moe.y_moe             = p; p += 512u * 1024u; a->moe.y_moe_bytes = 512u * 1024u;
        a->moe.inter             = p; p += 384u * 1024u; a->moe.inter_bytes = 384u * 1024u;
        a->moe.hmx_act           = p; p += 256u * 1024u;
        a->moe.hmx_wgt           = p; p += 512u * 1024u;
        a->moe.hmx_out           = p; p += 16u  * 1024u;
        a->moe.worker_scratch    = p;
        a->moe.worker_stride     = 20u  * 1024u; /* 12 * 20 KiB = 240 KiB <= 256 KiB */
    } else {
        /* Graceful fallback for < 8 MB VTCM (e.g. 4 MB -> per-matrix ping-pong) */
        uint32_t slot = (sz / 4u) & ~(Q4_HMX_CROUTON_BYTES - 1u);
        a->moe.expert_buf[0]     = ov;
        a->moe.expert_buf[1]     = ov + slot;
        a->moe.expert_buf_bytes  = slot;
        a->moe.whole_expert_mode = (slot >= 1728u * 1024u) ? 1 : 0;
        uint8_t *p = ov + 2u * slot;
        uint32_t rem = (sz > 2u * slot) ? (sz - 2u * slot) : 0u;
        uint32_t act_sz = (rem / 4u) & ~(Q4_HMX_CROUTON_BYTES - 1u);
        a->moe.x_moe             = p; p += act_sz; a->moe.x_moe_bytes = act_sz;
        a->moe.y_moe             = p; p += act_sz; a->moe.y_moe_bytes = act_sz;
        a->moe.inter             = p; a->moe.inter_bytes = act_sz / 2u;
        a->moe.worker_scratch    = a->pinned_scratch;
        a->moe.worker_stride     = a->pinned_stride;
    }

    /* ---- Mode B: Gated DeltaNet + Dense Projections ---- */
    memset(&a->gdn, 0, sizeof(a->gdn));
    if (is_12mb) {
        uint8_t *p = ov;
        a->gdn.s_tile         = p; p += 2048u * 1024u; a->gdn.s_tile_bytes  = 2048u * 1024u;
        a->gdn.heads_per_tile = 32u;
        a->gdn.wy_scratch     = p; p += 2048u * 1024u; a->gdn.wy_bytes      = 2048u * 1024u;
        a->gdn.wgt_buf[0]     = p; p += 2048u * 1024u;
        a->gdn.wgt_buf[1]     = p; p += 2048u * 1024u; a->gdn.wgt_buf_bytes = 2048u * 1024u;
        a->gdn.act_scratch    = p; p += 2048u * 1024u; a->gdn.act_bytes     = 2048u * 1024u;
        a->gdn.hmx_crotons    = p; p += 1536u * 1024u;
        a->gdn.conv_hist      = p;                     /* +11,776 KiB -> >= 224 KiB conv_hist */
    } else if (sz >= Q4_VTCM_TIER_8MB_OVERLAY_MIN) {
        uint8_t *p = ov;
        a->gdn.s_tile         = p; p += 2048u * 1024u; a->gdn.s_tile_bytes = 2048u * 1024u;
        a->gdn.heads_per_tile = 32u;
        a->gdn.wy_scratch     = p; p += 1024u * 1024u; a->gdn.wy_bytes = 1024u * 1024u;
        a->gdn.wgt_buf[0]     = p; p += 1024u * 1024u;
        a->gdn.wgt_buf[1]     = p; p += 1024u * 1024u; a->gdn.wgt_buf_bytes = 1024u * 1024u;
        a->gdn.act_scratch    = p; p += 1024u * 1024u; a->gdn.act_bytes = 1024u * 1024u;
        a->gdn.hmx_crotons    = p; p += 784u  * 1024u;
        a->gdn.conv_hist      = p;
    } else {
        uint32_t q = (sz / 4u) & ~(Q4_HMX_CROUTON_BYTES - 1u);
        a->gdn.s_tile         = ov;
        a->gdn.s_tile_bytes   = (q >= 512u * 1024u) ? (512u * 1024u) : q;
        a->gdn.heads_per_tile = (a->gdn.s_tile_bytes >= 512u * 1024u) ? 4u : 2u;
        a->gdn.wgt_buf[0]     = ov + q;
        a->gdn.wgt_buf[1]     = ov + 2u * q;
        a->gdn.wgt_buf_bytes  = q;
        a->gdn.act_scratch    = ov + 3u * q;
        a->gdn.act_bytes      = sz - 3u * q;
    }

    /* ---- Mode C: QSA Sparse Attention ---- */
    memset(&a->qsa, 0, sizeof(a->qsa));
    if (is_12mb) {
        uint8_t *p = ov;
        a->qsa.kv_buf[0]     = p; p += 2048u * 1024u;
        a->qsa.kv_buf[1]     = p; p += 2048u * 1024u; a->qsa.kv_buf_bytes  = 2048u * 1024u;
        a->qsa.idx_scratch   = p; p += 1024u * 1024u; a->qsa.idx_bytes     = 1024u * 1024u;
        a->qsa.wgt_buf[0]    = p; p += 2048u * 1024u;
        a->qsa.wgt_buf[1]    = p; p += 2048u * 1024u; a->qsa.wgt_buf_bytes = 2048u * 1024u;
        a->qsa.q_flash       = p; p += 2048u * 1024u; a->qsa.q_flash_bytes = 2048u * 1024u;
        a->qsa.hmx_crotons   = p;                     /* +11,264 KiB -> >= 736 KiB crotons */
    } else if (sz >= Q4_VTCM_TIER_8MB_OVERLAY_MIN) {
        uint8_t *p = ov;
        a->qsa.kv_buf[0]     = p; p += 1024u * 1024u;
        a->qsa.kv_buf[1]     = p; p += 1024u * 1024u; a->qsa.kv_buf_bytes = 1024u * 1024u;
        a->qsa.idx_scratch   = p; p += 512u  * 1024u; a->qsa.idx_bytes = 512u * 1024u;
        a->qsa.wgt_buf[0]    = p; p += 1024u * 1024u;
        a->qsa.wgt_buf[1]    = p; p += 1024u * 1024u; a->qsa.wgt_buf_bytes = 1024u * 1024u;
        a->qsa.q_flash       = p; p += 1024u * 1024u; a->qsa.q_flash_bytes = 1024u * 1024u;
        a->qsa.hmx_crotons   = p;
    } else {
        uint32_t q = (sz / 4u) & ~(Q4_HMX_CROUTON_BYTES - 1u);
        a->qsa.kv_buf[0]     = ov;
        a->qsa.kv_buf[1]     = ov + q; a->qsa.kv_buf_bytes = q;
        a->qsa.wgt_buf[0]    = ov + 2u * q;
        a->qsa.wgt_buf[1]    = ov + 3u * q; a->qsa.wgt_buf_bytes = q;
    }

    /* ---- Map 5.2A — Mode A2: INT8 Deep-HMX Prefill ----
     * 4 MiB VTCM TLB page-safe layout (zero HMX buffers cross a 4 MiB page boundary,
     * every HMX buffer keeps >= 8 KiB :deep +0x7C tail guard; wgt_raw[0..1] stay aliased
     * with moe.expert_buf[0..1] as non-HMX uDMA raw staging). */
    memset(&a->hmx_a2, 0, sizeof(a->hmx_a2));
    {
        uint8_t *ov_end     = ov + sz;
        uint8_t *hmx_ov_end = (sz > (size_t)Q4_VTCM_HMX_TAIL_GUARD)
                            ? (ov_end - Q4_VTCM_HMX_TAIL_GUARD) : ov;
        if (is_12mb) {
            /* 12 MiB v85: wgt_raw[0..1] = 2x3072 KiB (non-HMX, aliases moe.expert_buf).
             * Keep out_crot[0..1] as ONE contiguous 512 KiB single-page HMX block (four
             * HMX matmul pipelines write up to 512 KiB starting at out_crot[0]).
             * Primary: act_crot[0] (1024K) + epilogue_f32 (512K) in Page 1 -> non-HMX
             * worker_scratch (576K) bridging the 8 MiB TLB boundary -> remaining 5 HMX
             * blocks (3712K incl. contiguous 512K out_crot[0..1]) packed in Page 2.
             * Fallback: pin worker_scratch at tail and pack all 7 atomic HMX blocks. */
            uint8_t *rem_start = ov + 6144u * 1024u;
            uint8_t *ac0 = NULL, *ac1 = NULL, *wc0 = NULL, *wc1 = NULL;
            uint8_t *epi = NULL, *outp = NULL, *bias = NULL, *ws_ptr = NULL;

            uint8_t *p_ac0 = q4_vtcm_bump_hmx(rem_start, ov_end,
                                              1024u * 1024u, Q4_HMX_CROUTON_BYTES);
            uint8_t *p_epi = p_ac0 ? q4_vtcm_bump_hmx(p_ac0 + 1024u * 1024u, ov_end,
                                                      512u * 1024u, Q4_HMX_CROUTON_BYTES) : NULL;
            if (p_epi && (size_t)(ov_end - (p_epi + 512u * 1024u)) >= 576u * 1024u) {
                uint8_t *p_ws = p_epi + 512u * 1024u;
                const size_t p2_sz[5] = {
                    1024u * 1024u, /* 0: act_crot[1] */
                    1024u * 1024u, /* 1: wgt_crot[0] */
                    1024u * 1024u, /* 2: wgt_crot[1] */
                     512u * 1024u, /* 3: out_crot[0..1] contiguous 512 KiB */
                     128u * 1024u  /* 4: bias_banks  */
                };
                uint8_t *p2_out[5] = { NULL };
                if (q4_vtcm_pack_hmx_set(p_ws + 576u * 1024u, hmx_ov_end, p2_sz, p2_out, 5u)) {
                    ac0 = p_ac0; epi = p_epi; ws_ptr = p_ws;
                    ac1 = p2_out[0]; wc0 = p2_out[1]; wc1 = p2_out[2];
                    outp = p2_out[3]; bias = p2_out[4];
                }
            }
            if (!outp && rem_start <= ov_end &&
                (size_t)(ov_end - rem_start) >= 576u * 1024u) {
                uint8_t *fb_ws = ov_end - 576u * 1024u;
                const size_t fb_sz[7] = {
                    1024u * 1024u, /* 0: act_crot[0] */
                    1024u * 1024u, /* 1: act_crot[1] */
                    1024u * 1024u, /* 2: wgt_crot[0] */
                    1024u * 1024u, /* 3: wgt_crot[1] */
                     512u * 1024u, /* 4: epilogue_f32 (also used as HMX out_crot[1]) */
                     512u * 1024u, /* 5: out_crot[0..1] contiguous 512 KiB */
                     128u * 1024u  /* 6: bias_banks  */
                };
                uint8_t *fb_out[7] = { NULL };
                if (q4_vtcm_pack_hmx_set(rem_start, fb_ws, fb_sz, fb_out, 7u)) {
                    ac0 = fb_out[0]; ac1 = fb_out[1]; wc0 = fb_out[2]; wc1 = fb_out[3];
                    epi = fb_out[4]; outp = fb_out[5]; bias = fb_out[6]; ws_ptr = fb_ws;
                }
            }
            if (ac0 && ac1 && wc0 && wc1 && epi && outp && bias && ws_ptr) {
                a->hmx_a2.wgt_raw[0]         = ov;
                a->hmx_a2.wgt_raw[1]         = ov + 3072u * 1024u;
                a->hmx_a2.wgt_raw_bytes      = 3072u * 1024u;
                a->hmx_a2.act_crot[0]        = ac0;
                a->hmx_a2.act_crot[1]        = ac1;
                a->hmx_a2.act_crot_bytes     = 1024u * 1024u;
                a->hmx_a2.wgt_crot[0]        = wc0;
                a->hmx_a2.wgt_crot[1]        = wc1;
                a->hmx_a2.wgt_crot_bytes     = 1024u * 1024u;
                a->hmx_a2.epilogue_f32       = epi;
                a->hmx_a2.epilogue_f32_bytes =  512u * 1024u;
                a->hmx_a2.out_crot[0]        = outp;
                a->hmx_a2.out_crot[1]        = outp + 256u * 1024u;
                a->hmx_a2.out_crot_bytes     =  256u * 1024u;
                a->hmx_a2.bias_banks         = bias;
                a->hmx_a2.bias_banks_bytes   =  128u * 1024u;
                a->hmx_a2.worker_scratch     = ws_ptr;
                a->hmx_a2.worker_stride      =   48u * 1024u;
                a->hmx_a2.ready              = 1;
            }
        } else if (sz >= Q4_VTCM_TIER_8MB_OVERLAY_MIN) {
            /* 8 MiB v81: wgt_raw[0..1] = 2x2176 KiB (non-HMX, aliases moe.expert_buf),
             * worker_scratch = 8x76 = 608 KiB at tail, 6 atomic HMX blocks (3136 KiB)
             * packed page-safely into [ov + 4352 KiB, worker_scratch) so BOTH
             * wgt_crot[0..1] (1024 KiB) and out_crot[0..1] (512 KiB) stay contiguous
             * and strictly single-page. */
            uint8_t *ws_ptr = ov_end - 608u * 1024u;
            const size_t hmx_sz[6] = {
                 512u * 1024u, /* 0: act_crot[0]  */
                 512u * 1024u, /* 1: act_crot[1]  */
                1024u * 1024u, /* 2: wgt_crot[0..1] contiguous 1024 KiB */
                 512u * 1024u, /* 3: out_crot[0..1] contiguous  512 KiB */
                  64u * 1024u, /* 4: bias_banks   */
                 512u * 1024u  /* 5: epilogue_f32 (also used as HMX out_crot[1]) */
            };
            uint8_t *hmx_out[6] = { NULL };
            if (q4_vtcm_pack_hmx_set(ov + 4352u * 1024u, ws_ptr, hmx_sz, hmx_out, 6u) &&
                hmx_out[2] && hmx_out[3]) {
                a->hmx_a2.wgt_raw[0]         = ov;
                a->hmx_a2.wgt_raw[1]         = ov + 2176u * 1024u;
                a->hmx_a2.wgt_raw_bytes      = 2176u * 1024u;
                a->hmx_a2.act_crot[0]        = hmx_out[0];
                a->hmx_a2.act_crot[1]        = hmx_out[1];
                a->hmx_a2.act_crot_bytes     =  512u * 1024u;
                a->hmx_a2.wgt_crot[0]        = hmx_out[2];
                a->hmx_a2.wgt_crot[1]        = hmx_out[2] + 512u * 1024u;
                a->hmx_a2.wgt_crot_bytes     =  512u * 1024u;
                a->hmx_a2.out_crot[0]        = hmx_out[3];
                a->hmx_a2.out_crot[1]        = hmx_out[3] + 256u * 1024u;
                a->hmx_a2.out_crot_bytes     =  256u * 1024u;
                a->hmx_a2.bias_banks         = hmx_out[4];
                a->hmx_a2.bias_banks_bytes   =   64u * 1024u;
                a->hmx_a2.epilogue_f32       = hmx_out[5];
                a->hmx_a2.epilogue_f32_bytes =  512u * 1024u;
                a->hmx_a2.worker_scratch     = ws_ptr;
                a->hmx_a2.worker_stride      =   76u * 1024u;
                a->hmx_a2.ready              = 1;
            }
        }

        /* ---- Map 5.2B — Mode D: 27L Q8_0 Vision ViT ----
         * Place HMX wgt_crot[0..1] in page 0 BEFORE non-HMX wgt_raw[0..1] (which safely
         * straddle the 4 MiB boundary), and on 12 MiB place non-HMX attn_tile between
         * act_crot (1,920 KiB) and out_f32 (2,048 KiB) to bridge the 8 MiB boundary while
         * keeping all 4 post-weight dynamic regions contiguous (4,000 KiB 8 MiB / 5,824 KiB 12 MiB)! */
        memset(&a->vis, 0, sizeof(a->vis));
        if (is_12mb) {
            uint8_t *p = ov;
            uint8_t *wc0 = q4_vtcm_bump_hmx(p, ov_end, 1024u * 1024u, Q4_HMX_CROUTON_BYTES);
            uint8_t *wc1 = wc0 ? q4_vtcm_bump_hmx(wc0 + 1024u * 1024u, ov_end,
                                                  1024u * 1024u, Q4_HMX_CROUTON_BYTES) : NULL;
            if (wc1 && (size_t)(ov_end - (wc1 + 1024u * 1024u)) >= 4096u * 1024u) {
                uint8_t *wr0 = wc1 + 1024u * 1024u;
                uint8_t *wr1 = wr0 + 2048u * 1024u;
                uint8_t *post_w = wr1 + 2048u * 1024u;
                uint8_t *ac = NULL, *at = NULL, *of = NULL, *ms = NULL;
                /* Primary 12 MiB order: act_crot -> attn_tile (bridges 8 MiB) -> out_f32 -> misc */
                uint8_t *ac1 = q4_vtcm_bump_hmx(post_w, ov_end,
                                                1920u * 1024u, Q4_HMX_CROUTON_BYTES);
                if (ac1 && (size_t)(ov_end - (ac1 + 1920u * 1024u)) >= 1088u * 1024u) {
                    uint8_t *at1 = ac1 + 1920u * 1024u;
                    uint8_t *of1 = q4_vtcm_bump_hmx(at1 + 1088u * 1024u, ov_end,
                                                    2048u * 1024u, Q4_HMX_CROUTON_BYTES);
                    if (of1 && (size_t)(ov_end - (of1 + 2048u * 1024u)) >= 768u * 1024u) {
                        ac = ac1; at = at1; of = of1; ms = of1 + 2048u * 1024u;
                    }
                }
                /* Fallback for shifted VTCM base (e.g. ov % 4 MiB > 120 KiB): place non-HMX
                 * attn_tile + misc before the 8 MiB boundary, then HMX act_crot + out_f32! */
                if (!ac && (size_t)(ov_end - post_w) >= (1088u + 768u) * 1024u) {
                    uint8_t *at2 = post_w;
                    uint8_t *ms2 = at2 + 1088u * 1024u;
                    uint8_t *ac2 = q4_vtcm_bump_hmx(ms2 + 768u * 1024u, hmx_ov_end,
                                                    1920u * 1024u, Q4_HMX_CROUTON_BYTES);
                    uint8_t *of2 = ac2 ? q4_vtcm_bump_hmx(ac2 + 1920u * 1024u, hmx_ov_end,
                                                          2048u * 1024u, Q4_HMX_CROUTON_BYTES) : NULL;
                    if (of2) {
                        at = at2; ms = ms2; ac = ac2; of = of2;
                    }
                }
                if (ac && at && of && ms) {
                    a->vis.wgt_crot[0]     = wc0;
                    a->vis.wgt_crot[1]     = wc1; a->vis.wgt_crot_bytes  = 1024u * 1024u;
                    a->vis.wgt_raw[0]      = wr0;
                    a->vis.wgt_raw[1]      = wr1; a->vis.wgt_raw_bytes   = 2048u * 1024u;
                    a->vis.act_crot        = ac;  a->vis.act_crot_bytes  = 1920u * 1024u;
                    a->vis.attn_tile       = at;  a->vis.attn_tile_bytes = 1088u * 1024u;
                    a->vis.out_f32         = of;  a->vis.out_f32_bytes   = 2048u * 1024u;
                    a->vis.misc            = ms;  a->vis.misc_bytes      =  768u * 1024u;
                    a->vis.ready           = 1;
                }
            }
        } else if (sz >= Q4_VTCM_TIER_8MB_OVERLAY_MIN) {
            uint8_t *p = ov;
            uint8_t *wc0 = q4_vtcm_bump_hmx(p, ov_end, 512u * 1024u, Q4_HMX_CROUTON_BYTES);
            uint8_t *wc1 = wc0 ? q4_vtcm_bump_hmx(wc0 + 512u * 1024u, ov_end,
                                                  512u * 1024u, Q4_HMX_CROUTON_BYTES) : NULL;
            if (wc1 && (size_t)(ov_end - (wc1 + 512u * 1024u)) >= 3072u * 1024u) {
                uint8_t *wr0 = wc1 + 512u * 1024u;
                uint8_t *wr1 = wr0 + 1536u * 1024u;
                uint8_t *ac  = q4_vtcm_bump_hmx(wr1 + 1536u * 1024u, ov_end,
                                                1152u * 1024u, Q4_HMX_CROUTON_BYTES);
                uint8_t *of  = ac ? q4_vtcm_bump_hmx(ac + 1152u * 1024u, ov_end,
                                                     1152u * 1024u, Q4_HMX_CROUTON_BYTES) : NULL;
                if (of && (size_t)(ov_end - (of + 1152u * 1024u)) >= (1088u + 608u) * 1024u) {
                    uint8_t *at = of + 1152u * 1024u;
                    uint8_t *ms = at + 1088u * 1024u;
                    a->vis.wgt_crot[0]     = wc0;
                    a->vis.wgt_crot[1]     = wc1; a->vis.wgt_crot_bytes  =  512u * 1024u;
                    a->vis.wgt_raw[0]      = wr0;
                    a->vis.wgt_raw[1]      = wr1; a->vis.wgt_raw_bytes   = 1536u * 1024u;
                    a->vis.act_crot        = ac;  a->vis.act_crot_bytes  = 1152u * 1024u;
                    a->vis.out_f32         = of;  a->vis.out_f32_bytes   = 1152u * 1024u;
                    a->vis.attn_tile       = at;  a->vis.attn_tile_bytes = 1088u * 1024u;
                    a->vis.misc            = ms;  a->vis.misc_bytes      =  608u * 1024u;
                    a->vis.ready           = 1;
                }
            }
        }
    }
}

#ifdef __cplusplus
}
#endif

#endif /* Q4_VTCM_LAYOUT_H */
