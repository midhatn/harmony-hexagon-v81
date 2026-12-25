/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * src/kv_spill.h - Additive FlashAdapter-KV 4 KiB TQ-K4V3 8-Token UFS Spill
 *                  & Async Prefetch Hook Interface for src/kv_spill.c
 *
 * Keeps src/q4_runtime.h and all legacy V6/V7 KV formats (FP16, INT8_SYM,
 * BF16, K8V4_G64) 100% untouched while exposing:
 *   - Q4_KV_FMT_TQ_K4V3 (4u): 472 B/tok*L (8 tokens = 3,776 B <= 4,096 B UFS page)
 *   - Direct 4 KiB O_DIRECT aligned 8-token TQ-K4V3 page write & read with
 *     64-bit file offsets (zero 32-bit overflow past 4 GiB)
 *   - Optional non-owning FlashAdapter-KV prefetch/verify hook attachment
 */
#ifndef Q4_KV_SPILL_H
#define Q4_KV_SPILL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct q4_kv_cache;

/* Additive V8 KV cache format ID (legacy 0..3 remain 100% unchanged). */
#ifndef Q4_KV_FMT_TQ_K4V3
#define Q4_KV_FMT_TQ_K4V3 4u /* #217 TQ-K4V3: 2*136 K4 + 2*100 V3 = 472 B/tok*L */
#endif

#define Q4_KV_TQ_PAGE8_TOKENS 8u    /* 8 tokens per 4 KiB O_DIRECT UFS 4.0 page */
#define Q4_KV_TQ_PAGE8_BYTES  4096u /* Exact 4 KiB sector alignment (92.2% fill) */

/* Optional non-owning FlashAdapter-KV callbacks attached to q4_kv_cache_t
 * (zero reverse link dependency from src/kv_spill.c -> src/q4_flashadapter_kv.c). */
typedef struct q4_kv_fa_hooks_s {
    void *user;
    int (*on_premoe_prefetch)(void *user,
                              uint32_t qsa_slot,
                              const uint32_t *page8_ids,
                              uint32_t n_pages);
    int (*on_fetch_page4k)(void *user,
                           uint32_t qsa_slot,
                           uint32_t page8_id,
                           void *out_page_4k);
} q4_kv_fa_hooks_t;

/* Attach (or detach with NULL) optional FlashAdapter-KV hooks on kv (0 B when NULL). */
void q4_kv_attach_flashadapter_hooks(struct q4_kv_cache *kv,
                                     const q4_kv_fa_hooks_t *hooks);

/* Write one exact 4,096-byte 4 KiB-aligned TQ-K4V3 8-token page for (layer, page8_id)
 * directly to the 64-bit UFS O_DIRECT backing spill file. Fails closed on NULL,
 * misaligned pointer (when O_DIRECT active), OOB layer/page8_id, or I/O error. */
int q4_kv_spill_write_page4k_tq(struct q4_kv_cache *kv,
                                uint32_t layer,
                                uint32_t page8_id,
                                const void *page_4k_aligned);

/* Read one exact 4,096-byte 4 KiB-aligned TQ-K4V3 8-token page for (layer, page8_id)
 * from the 64-bit UFS O_DIRECT backing spill file. Fails closed if not spilled,
 * misaligned pointer (when O_DIRECT active), OOB, or short/error read. */
int q4_kv_spill_read_page4k_tq(struct q4_kv_cache *kv,
                               uint32_t layer,
                               uint32_t page8_id,
                               void *out_page_4k_aligned);

/* Query whether (layer, page8_id) has been spilled via q4_kv_spill_write_page4k_tq. */
bool q4_kv_spill_has_page8_tq(const struct q4_kv_cache *kv,
                              uint32_t layer,
                              uint32_t page8_id);

/* Dispatch an advisory pre-MoE prefetch hint through attached FlashAdapter hooks.
 * Returns 0 if dispatched or hooks unset (no-op), negative on hook error. */
int q4_kv_dispatch_flashadapter_prefetch(struct q4_kv_cache *kv,
                                         uint32_t qsa_slot,
                                         const uint32_t *page8_ids,
                                         uint32_t n_pages);

#ifdef __cplusplus
}
#endif

#endif /* Q4_KV_SPILL_H */
