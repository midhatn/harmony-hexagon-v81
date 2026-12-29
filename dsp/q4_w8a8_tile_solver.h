/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * q4_w8a8_tile_solver.h — Clean-Room DDR & Output-Burst Cost Model for Hexagon
 * W8A8 2D HMX Tile Selection (`llama.cpp#36059` + `MobiInfer#639` v85 12 MiB Tuning)
 *
 * Portable ISO C11 header shared verbatim by `dsp/q4_matmul.c` (Hexagon v79/v81/v85)
 * and dual-target host/sim verification (`dsp/tests_sim/test_v42_kv_slab_tile_sim.c`).
 *
 * Mathematical Cost Model (0 B extra RAM, 0 ABI changes, 100% v4.1.0 weight compatible):
 *   1. Exact total DDR byte cost per 2D tile `(m_tile, n_tile)` (multiples of 32):
 *        w_bytes = ceil(M / m_tile) * (glu_mult * weight_total_bytes)
 *        a_bytes = ceil(N / n_tile) * act_total_bytes
 *        o_bytes = M * N * out_es + strided_output_burst_penalty(...)
 *   2. `<512 B` strided output-burst penalty (`llama.cpp#36059`):
 *      When total output span `M * N * out_es > 4 MiB` AND contiguous output store
 *      width `burst_b = n_tile * out_es < 512 B`, narrow AXI write bursts stall the
 *      LPDDR5X write buffer; apply a bounded per-row penalty up to
 *      `burst_pen_max = 96 * out_es` scaled linearly by `(512 - burst_b) / 512`,
 *      multiplied by total strided output writes `M * ceil(N / n_tile)`.
 *   3. Odd-32-col `nc` strip guard:
 *      Reject odd multiples of 32 (`(n_tile & 63u) != 0u`) except `n_tile == 96`
 *      when `out_span <= 4 MiB` and `!is_glu` (keeps stores 256B/512B AXI-aligned).
 *   4. Small-M VTCM budget cap & `K >= 4096` `nc0 = 128` prologue bootstrap
 *      (`MobiInfer#639`):
 *      For `M <= 32, N <= 16384, K >= 2048` on >= 8 MiB / 12 MiB VTCM, cap the
 *      tile solver's effective VTCM budget (`3.5 MiB` on <=8 MiB, `6 MiB` on 12 MiB)
 *      to avoid over-allocating weight staging chunks and preserve inter-op VTCM
 *      pinning headroom.
 */
#ifndef Q4_W8A8_TILE_SOLVER_H
#define Q4_W8A8_TILE_SOLVER_H

#include "q4_dsp_internal.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_W8A8_OUT_SPAN_LARGE_BYTES (4u * 1024u * 1024u) /* 4 MiB strided output threshold */
#define Q4_W8A8_MIN_AXI_BURST_BYTES  512u                 /* 512 B LPDDR5X burst threshold  */
#define Q4_W8A8_BURST_PEN_MAX_ELEMS  96u                  /* burst_pen_max = 96 * out_es    */

typedef struct {
    uint32_t m_rows;             /* Total token rows M (e.g. 16..4096)                  */
    uint32_t n_rows;             /* Total output cols N (e.g. 2048..10240)              */
    uint32_t k_cols;             /* Inner reduction dim K (e.g. 256..8192)              */
    uint32_t out_elem_bytes;     /* Output element width in bytes (2=FP16, 4=FP32)      */
    uint32_t w_bytes_per_row;    /* Packed/compressed DDR bytes per output row (N-row)  */
    uint32_t a_bytes_per_row;    /* Activation DDR bytes per token row (M-row), or 0    */
    size_t   vtcm_budget_bytes;  /* Available VTCM overlay bytes (4M / 8M / 12M)        */
    uint32_t is_glu;             /* 1 if fused gate+up GLU (2x weight traffic weight)   */
    uint32_t is_v85_12mb;        /* 1 if 12 MiB Hexagon v85 VTCM tier                   */
    uint32_t act_reloads_per_n;  /* 1 if activations reload per N-band (weight-stat.)   */
    uint32_t wgt_reloads_per_m;  /* 1 if weights reload per M-tile (act-stationary)     */
} q4_w8a8_tile_query_t;

typedef struct {
    uint32_t m_tile;             /* Chosen M tile rows (multiple of 32)                 */
    uint32_t n_tile;             /* Chosen N tile cols (multiple of 32 or 64)           */
    uint32_t k_tile;             /* Chosen K tile width (<= 2048)                       */
    uint32_t nc0_bootstrap;      /* Prologue first-tile nc width (128 on K>=4096)       */
    uint32_t n_barriers;         /* Estimated HMX sync count: ceil(M/mt) * ceil(N/nt)   */
    size_t   eff_vtcm_budget;    /* Effective VTCM budget after small-M MobiInfer#639   */
    uint64_t w_bytes;            /* Modeled DDR weight read bytes                       */
    uint64_t a_bytes;            /* Modeled DDR activation read bytes                   */
    uint64_t o_bytes;            /* Modeled DDR output write bytes (incl. burst pen.)   */
    uint64_t burst_pen_bytes;    /* Strided `<512 B` output-burst penalty component     */
    uint64_t total_cost_bytes;   /* w_bytes + a_bytes + o_bytes                         */
    int      valid;              /* 1 if feasible layout found                          */
} q4_w8a8_tile_plan_t;

/* MobiInfer#639: Right-size effective VTCM budget on small-M shapes (m<=32, N<=16384, K>=2048)
 * so weight chunking does not over-allocate VTCM & preserves inter-op VTCM pinning headroom. */
static inline size_t q4_w8a8_effective_vtcm_budget(const q4_w8a8_tile_query_t *q) {
    if (!q) return 0u;
    size_t b = q->vtcm_budget_bytes;
    if (q->m_rows <= 32u && q->n_rows <= 16384u && q->k_cols >= 2048u) {
        const size_t cap = q->is_v85_12mb ? (6u * 1024u * 1024u)
                                          : (3584u * 1024u); /* 3.5 MiB on <= 8 MiB */
        if (b > cap) b = cap;
    }
    return b;
}

/* MobiInfer#639: Prologue nc0 bootstrap width for K >= 4096 (starts at 128 cols to hide
 * first-chunk uDMA latency before scaling to full steady-state n_tile). */
static inline uint32_t q4_w8a8_nc0_bootstrap(uint32_t k_cols, uint32_t n_tile) {
    if (k_cols >= 4096u && n_tile > 128u) return 128u;
    return n_tile;
}

/* llama.cpp#36059: Odd-32-col strip guard (reject odd multiples of 32 except nc=96
 * on small <= 4 MiB non-GLU output spans). */
static inline int q4_w8a8_nc_strip_allowed(uint32_t n_tile, uint64_t out_span_bytes,
                                           uint32_t is_glu) {
    if (n_tile == 0u || (n_tile & 31u) != 0u) return 0;
    if ((n_tile & 63u) == 0u) return 1; /* Even multiple of 32 (64, 128, 192, 256, ...) */
    if (n_tile == 96u && !is_glu && out_span_bytes <= (uint64_t)Q4_W8A8_OUT_SPAN_LARGE_BYTES) {
        return 1;
    }
    return 0;
}

/* Compute exact DDR + strided output-burst cost model for a candidate (m_tile, n_tile). */
static inline uint64_t q4_w8a8_eval_tile_cost(const q4_w8a8_tile_query_t *q,
                                              uint32_t m_tile, uint32_t n_tile,
                                              int use_udma,
                                              uint64_t *out_w_bytes,
                                              uint64_t *out_a_bytes,
                                              uint64_t *out_o_bytes,
                                              uint64_t *out_burst_pen,
                                              uint32_t *out_barriers) {
    if (!q || q->m_rows == 0u || q->n_rows == 0u || m_tile == 0u || n_tile == 0u) {
        if (out_w_bytes)   *out_w_bytes   = 0ULL;
        if (out_a_bytes)   *out_a_bytes   = 0ULL;
        if (out_o_bytes)   *out_o_bytes   = 0ULL;
        if (out_burst_pen) *out_burst_pen = 0ULL;
        if (out_barriers)  *out_barriers  = 0u;
        return UINT64_MAX;
    }
    const uint32_t out_es = (q->out_elem_bytes > 0u) ? q->out_elem_bytes : 4u;
    const uint32_t n_m_tiles = (q->m_rows + m_tile - 1u) / m_tile;
    const uint32_t n_n_tiles = (q->n_rows + n_tile - 1u) / n_tile;

    /* 1. Weight DDR read traffic (2x multiplier for fused GLU gate+up projections). */
    const uint64_t w_row_b   = (q->w_bytes_per_row > 0u)
                             ? (uint64_t)q->w_bytes_per_row
                             : (uint64_t)q->k_cols;
    const uint64_t w_total_b = (uint64_t)q->n_rows * w_row_b;
    const uint64_t glu_mult  = q->is_glu ? 2ULL : 1ULL;
    const uint64_t w_passes  = q->wgt_reloads_per_m ? (uint64_t)n_m_tiles : 1ULL;
    uint64_t w_bytes         = w_total_b * w_passes * glu_mult;
    /* Without uDMA double-buffering, cached DDR reads suffer ~25% effective BW penalty. */
    if (!use_udma) w_bytes += (w_bytes >> 2);

    /* 2. Activation DDR read traffic (reloaded per N-band in weight-stationary flows). */
    const uint64_t a_row_b   = (q->a_bytes_per_row > 0u)
                             ? (uint64_t)q->a_bytes_per_row
                             : (uint64_t)q->k_cols;
    const uint64_t a_passes  = q->act_reloads_per_n ? (uint64_t)n_n_tiles : 1ULL;
    const uint64_t a_bytes   = (uint64_t)q->m_rows * a_row_b * a_passes;

    /* 3. Output DDR write traffic + <512 B strided burst penalty on >4 MiB output spans. */
    const uint64_t out_span_b = (uint64_t)q->m_rows * (uint64_t)q->n_rows * (uint64_t)out_es;
    const uint64_t eff_nt     = (n_tile < q->n_rows) ? (uint64_t)n_tile : (uint64_t)q->n_rows;
    const uint64_t burst_b    = eff_nt * (uint64_t)out_es;
    uint64_t burst_pen        = 0ULL;
    if (out_span_b > (uint64_t)Q4_W8A8_OUT_SPAN_LARGE_BYTES &&
        burst_b < (uint64_t)Q4_W8A8_MIN_AXI_BURST_BYTES) {
        const uint64_t pen_max_row = (uint64_t)Q4_W8A8_BURST_PEN_MAX_ELEMS * (uint64_t)out_es;
        const uint64_t deficit     = (uint64_t)Q4_W8A8_MIN_AXI_BURST_BYTES - burst_b;
        const uint64_t pen_per_row = (pen_max_row * deficit) / (uint64_t)Q4_W8A8_MIN_AXI_BURST_BYTES;
        burst_pen = pen_per_row * (uint64_t)q->m_rows * (uint64_t)n_n_tiles;
    }
    const uint64_t o_bytes = out_span_b + burst_pen;

    /* Guard against uint64 overflow on extreme synthetic queries. */
    uint64_t total = w_bytes;
    total = (UINT64_MAX - total < a_bytes) ? UINT64_MAX : (total + a_bytes);
    total = (UINT64_MAX - total < o_bytes) ? UINT64_MAX : (total + o_bytes);

    if (out_w_bytes)   *out_w_bytes   = w_bytes;
    if (out_a_bytes)   *out_a_bytes   = a_bytes;
    if (out_o_bytes)   *out_o_bytes   = o_bytes;
    if (out_burst_pen) *out_burst_pen = burst_pen;
    if (out_barriers)  *out_barriers  = n_m_tiles * n_n_tiles;
    return total;
}

/* Tie-breaking comparator: returns 1 if candidate A is strictly better than incumbent B. */
static inline int q4_w8a8_plan_is_better(uint64_t cost_a, uint32_t bar_a,
                                         uint32_t nt_a, uint32_t mt_a,
                                         uint64_t cost_b, uint32_t bar_b,
                                         uint32_t nt_b, uint32_t mt_b) {
    if (cost_a != cost_b) return (cost_a < cost_b) ? 1 : 0;
    if (bar_a  != bar_b)  return (bar_a  < bar_b)  ? 1 : 0;
    if (nt_a   != nt_b)   return (nt_a   > nt_b)   ? 1 : 0;
    return (mt_a > mt_b) ? 1 : 0;
}

/* Full standalone 2D (m_tile, n_tile) W8A8 HMX solver across 4M / 8M / 12M VTCM budgets.
 * Checks double-buffered HMX VTCM footprint:
 *   2 * (m_tile * k_tile) [act ping-pong]
 * + 2 * (n_tile * k_tile) [wgt ping-pong]
 * + 2 * (m_tile * n_tile * out_es) [out ping-pong]
 * + 2 * (n_tile * 16 B)   [hi/lo bias ping-pong]
 * <= eff_vtcm_budget (with 128 KiB safety reserve for 4 MiB TLB alignment guards). */
static inline int q4_w8a8_solve_2d_tile(const q4_w8a8_tile_query_t *q,
                                        q4_w8a8_tile_plan_t *out) {
    if (!q || !out || q->m_rows == 0u || q->n_rows == 0u || q->k_cols == 0u ||
        q->vtcm_budget_bytes < 512u * 1024u) {
        if (out) memset(out, 0, sizeof(*out));
        return 0;
    }
    memset(out, 0, sizeof(*out));
    const size_t   eff_vtcm  = q4_w8a8_effective_vtcm_budget(q);
    const size_t   usable_b  = (eff_vtcm > 128u * 1024u) ? (eff_vtcm - 128u * 1024u) : eff_vtcm;
    const uint32_t k_tile    = (q->k_cols > 2048u) ? 2048u : ((q->k_cols + 127u) & ~127u);
    const uint32_t out_es    = (q->out_elem_bytes > 0u) ? q->out_elem_bytes : 4u;
    const uint64_t out_span  = (uint64_t)q->m_rows * (uint64_t)q->n_rows * (uint64_t)out_es;

    static const uint32_t m_cands[6]  = { 32u, 64u, 96u, 128u, 192u, 256u };
    static const uint32_t n_cands[10] = { 64u, 96u, 128u, 192u, 256u, 384u, 512u, 768u, 1024u, 2048u };

    q4_w8a8_tile_plan_t best;
    memset(&best, 0, sizeof(best));
    best.total_cost_bytes = UINT64_MAX;
    best.n_barriers       = UINT32_MAX;

    for (uint32_t mi = 0u; mi < 6u; ++mi) {
        const uint32_t mt = m_cands[mi];
        if (mt > 32u && mt > ((q->m_rows + 31u) & ~31u)) continue;
        const size_t act_2x = (size_t)2u * (size_t)mt * (size_t)k_tile;
        if (act_2x >= usable_b) continue;

        for (uint32_t ni = 0u; ni < 10u; ++ni) {
            const uint32_t nt = n_cands[ni];
            if (nt > 64u && nt > ((q->n_rows + 63u) & ~63u)) continue;
            if (!q4_w8a8_nc_strip_allowed(nt, out_span, q->is_glu)) continue;

            const size_t wgt_2x  = (size_t)2u * (size_t)nt * (size_t)k_tile;
            const size_t out_2x  = (size_t)2u * (size_t)mt * (size_t)nt * (size_t)out_es;
            const size_t bias_2x = (size_t)2u * (size_t)nt * 16u;
            /* Enforce <= 2 MiB per single HMX bank so every bank fits cleanly inside a 4 MiB TLB page. */
            if ((wgt_2x >> 1) > 2048u * 1024u || (out_2x >> 1) > 1024u * 1024u) continue;
            if (act_2x + wgt_2x + out_2x + bias_2x > usable_b) continue;

            uint64_t wb = 0ULL, ab = 0ULL, ob = 0ULL, bp = 0ULL;
            uint32_t bar = 0u;
            const uint64_t cost = q4_w8a8_eval_tile_cost(q, mt, nt, 1, &wb, &ab, &ob, &bp, &bar);
            if (!best.valid || q4_w8a8_plan_is_better(cost, bar, nt, mt,
                                                      best.total_cost_bytes, best.n_barriers,
                                                      best.n_tile, best.m_tile)) {
                best.m_tile           = mt;
                best.n_tile           = nt;
                best.k_tile           = k_tile;
                best.nc0_bootstrap    = q4_w8a8_nc0_bootstrap(q->k_cols, nt);
                best.n_barriers       = bar;
                best.eff_vtcm_budget  = eff_vtcm;
                best.w_bytes          = wb;
                best.a_bytes          = ab;
                best.o_bytes          = ob;
                best.burst_pen_bytes  = bp;
                best.total_cost_bytes = cost;
                best.valid            = 1;
            }
        }
    }

    *out = best;
    return best.valid;
}

/* Extended 4 MiB TLB page-safe VTCM planner for WS W8A8 64xK TILE32 slab (`dsp/q4_matmul.c`):
 * evaluates ALL feasible p_blk candidates via `q4_w8a8_eval_tile_cost` instead of stopping
 * greedily at the first fitting p_blk. */
int q4_t32_ws_u8_plan_vtcm_ex(q4_t32_ws_u8_vtcm_layout_t *L, uintptr_t base_va,
                              size_t budget_bytes, uint32_t k_tile, uint32_t n_pairs,
                              size_t pair_bytes, int want_udma,
                              uint32_t m_rows, uint32_t out_elem_bytes, int is_glu);

#ifdef __cplusplus
}
#endif

#endif /* Q4_W8A8_TILE_SOLVER_H */
