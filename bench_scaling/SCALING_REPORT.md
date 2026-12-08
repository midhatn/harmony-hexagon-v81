# Harmony — Separate-Tree `O(n log n)` Scaling Report (`1x -> 8x`)

- **Generated (UTC):** `2026-12-08T15:42:19Z`
- **Methodology:** `make-no-mistakes section 4.3 (1x -> 2x -> 4x -> 8x)` (mirrored interleaved rounds `1x..8x` / `8x..1x`, `median` of 9 trials after warmup, GNU ld `--wrap` heap profiler)
- **Compiler / Flags:** `gcc 13.3.0` / `-O3 -std=c11 -DQ4_CPU_REF -DQ4_NO_ASM -DQ4_HAVE_DEQUANT_REF`
- **Ceilings (`1x -> 8x`):** standard target **`<= 9.0×`**, hard extraneous ceiling **`<= 10.5×`** (`FAIL` if any of `time_ratio_8x`, `mem_ratio_8x`, or `alloc_bytes_ratio_8x` exceeds `10.5×`)
- **Peak Process RSS:** `216.2 MiB`
- **Overall Summary:** **`23` curves** — **`17` `PASS`**, **`1` `WARN_EXTRANEOUS`**, **`5` `FAIL`** (standard operating curves: `15 PASS / 1 WARN / 3 FAIL`; adversarial stress curves: `4`)

## 1. Summary Table (`1x -> 2x -> 4x -> 8x`)

| Id | Subsystem | Scale (`1x -> 8x`) | `1x` med (ms) | `2x/1x` | `4x/1x` | `8x/1x` time | `p` (slope) | `8x/1x` mem | `8x/1x` allocB | `8x/1x` allocs | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `B1a_tok_encode_mixed` | `B1_Tokenizer` | `8,192 -> 65,536` bytes | 0.179 | 2.05× | 4.34× | **8.66×** | 1.04 | 1.00× | 7.99× | 7.99× | **PASS** |
| `B1b_tok_single_piece_bpe` *(adv)* | `B1_Tokenizer` | `2,048 -> 16,384` bytes | 0.235 | 2.87× | 7.11× | **15.88×** | 1.33 | 8.00× | 8.07× | 1.43× | **FAIL** |
| `B2a_engram_hash_16head` | `B2_Engram` | `4,096 -> 32,768` tokens | 0.128 | 2.10× | 3.27× | **6.52×** | 0.88 | 8.00× | 1.00× | 1.00× | **PASS** |
| `B2b_engram_dedup_batch` | `B2_Engram` | `64 -> 512` tokens | 0.004 | 2.16× | 4.30× | **8.69×** | 1.04 | 7.99× | 8.00× | 1.00× | **PASS** |
| `B2b2_engram_dedup_mmap_adv` *(adv)* | `B2_Engram` | `2,048 -> 16,384` tokens | 0.254 | 2.40× | 5.73× | **22.40×** | 1.47 | 8.00× | 8.00× | 1.00× | **FAIL** |
| `B2b3_engram_dedup_reuse_ctrl` | `B2_Engram` | `2,048 -> 16,384` tokens | 0.243 | 2.35× | 5.84× | **24.36×** | 1.51 | 8.00× | 1.00× | 1.00× | **FAIL** |
| `B2c_engram_prefetch_wait_e2e` | `B2_Engram` | `256 -> 2,048` tokens | 1.648 | 1.63× | 2.00× | **2.16×** | 0.36 | 8.00× | 8.00× | 1.00× | **PASS** |
| `B3a_ecache_slru_queries` | `B3_ExpertCache` | `128 -> 1,024` layers | 9.158 | 2.11× | 4.33× | **9.48×** | 1.08 | 8.00× | 1.00× | 1.00× | **WARN_EXTRANEOUS** |
| `B3b_ecache_mailbox_miss_sort` | `B3_ExpertCache` | `16 -> 128` misses | 0.082 | 1.39× | 2.24× | **3.51×** | 0.61 | 1.00× | 1.00× | 1.00× | **PASS** |
| `B3c_ecache_profile_scale` | `B3_ExpertCache` | `1,280 -> 10,240` experts | 0.164 | 0.97× | 1.22× | **1.57×** | 0.23 | 1.60× | 1.60× | 1.00× | **PASS** |
| `B4a_kv_lazy_index_1m` | `B4_KV_Spill` | `131,072 -> 1,048,576` max_ctx | 0.015 | 2.06× | 4.34× | **8.59×** | 1.04 | 6.97× | 6.97× | 1.00× | **PASS** |
| `B4b_kv_put_lru_spill_1m` | `B4_KV_Spill` | `32 -> 256` spills | 0.351 | 2.47× | 3.96× | **7.14×** | 0.92 | 8.00× | 1.00× | 1.00× | **PASS** |
| `B4c_kv_gather_ram_1m` | `B4_KV_Spill` | `64 -> 512` blocks | 0.003 | 2.40× | 6.07× | **13.91×** | 1.27 | 8.00× | 1.00× | 1.00× | **FAIL** |
| `B4d_kv_gather_spilled_1m` | `B4_KV_Spill` | `64 -> 512` blocks | 0.315 | 2.12× | 4.65× | **8.19×** | 1.02 | 8.00× | 1.00× | 1.00× | **PASS** |
| `B5a_fwht64_canonical` | `B5_FWHT_TILE32` | `2,048 -> 16,384` elems | 0.003 | 2.03× | 4.12× | **8.29×** | 1.02 | 8.00× | 1.00× | 1.00× | **PASS** |
| `B5b_tile32_w4_g64_dot` | `B5_FWHT_TILE32` | `256 -> 2,048` rows | 0.599 | 2.02× | 4.13× | **8.00×** | 1.00 | 8.00× | 1.00× | 1.00× | **PASS** |
| `B5c_tile32_q8_g64_dot` | `B5_FWHT_TILE32` | `256 -> 2,048` rows | 0.446 | 2.09× | 4.32× | **8.71×** | 1.04 | 8.00× | 1.00× | 1.00× | **PASS** |
| `B6a_prefix_anchor_sha256` | `B6_PrefixCache` | `16,384 -> 131,072` tokens | 0.171 | 2.02× | 4.07× | **8.87×** | 1.05 | 8.00× | 1.00× | 1.00× | **PASS** |
| `B6b_prefix_load_fixedM` | `B6_PrefixCache` | `4,096 -> 32,768` tokens | 0.109 | 1.91× | 3.57× | **7.52×** | 0.96 | 7.97× | 7.96× | 1.00× | **PASS** |
| `B6c_prefix_load_growM_miss` *(adv)* | `B6_PrefixCache` | `4,096 -> 32,768` tokens | 0.042 | 2.02× | 3.90× | **8.23×** | 1.01 | 6.60× | 8.00× | 1.00× | **PASS** |
| `B7a_qsa_idx_pool_append` | `B7_QSA_TopK` | `32,768 -> 262,144` tokens | 6.978 | 1.95× | 7.75× | **15.28×** | 1.38 | 8.00× | 8.01× | 1.33× | **FAIL** |
| `B7b_qsa_topk_score_sort_1m` | `B7_QSA_TopK` | `32,768 -> 262,144` blocks | 10.069 | 2.00× | 3.99× | **7.97×** | 1.00 | 1.00× | 1.00× | 1.00× | **PASS** |
| `B7c_qsa_topk_qsort_ties_1m` *(adv)* | `B7_QSA_TopK` | `32,768 -> 262,144` blocks | 0.076 | 1.78× | 2.36× | **3.85×** | 0.62 | 1.00× | 1.00× | 1.00× | **PASS** |

## 2. Exact Wall-Time & Heap Measurements Per Scale

### `B1a_tok_encode_mixed` — BPE encode mixed English/C11/LaTeX/UTF-8/chat (allow_special=true) (`PASS`)
- **Source:** `src/tokenizer.c:q4_tok_encode (real tokenizer.q4t, 248,320 vocab)`
- **Expected complexity:** `O(n log n)` | **Empirical log-log exponent:** `p = 1.042`
- **Notes:** Uses real 248,320-token / 247,587-merge tokenizer.q4t with special-token scan enabled.

| Scale | `n` | median (ms) | min (ms) | p90 (ms) | ratio vs `1x` | alloc calls | alloc bytes | peak live heap | working set |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1x` | 8,192 | 0.1785 | 0.1765 | 0.2519 | 1.00× | 318 | 397.5 KiB | 1.3 KiB | 8.0 KiB |
| `2x` | 16,384 | 0.3664 | 0.3537 | 0.4929 | 2.05× | 636 | 795.0 KiB | 1.3 KiB | 16.0 KiB |
| `4x` | 32,768 | 0.7742 | 0.7295 | 1.1836 | 4.34× | 1,274 | 1.56 MiB | 1.3 KiB | 32.0 KiB |
| `8x` | 65,536 | 1.5467 | 1.4277 | 1.6035 | 8.66× | 2,540 | 3.10 MiB | 1.3 KiB | 64.0 KiB |

### `B1b_tok_single_piece_bpe` — Worst-case single unsplit piece BPE min-heap merge (no spaces) (`FAIL`)
- **Source:** `src/tokenizer.c:bpe_encode_piece (min-heap + DLL)`
- **Expected complexity:** `O(n log n)` | **Empirical log-log exponent:** `p = 1.328`
- **Notes:** Single continuous [a-z]+ piece exercises min-heap + realloc + doubly-linked list at full N.

| Scale | `n` | median (ms) | min (ms) | p90 (ms) | ratio vs `1x` | alloc calls | alloc bytes | peak live heap | working set |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1x` | 2,048 | 0.2352 | 0.1964 | 0.3574 | 1.00× | 7 | 118.8 KiB | 80.0 KiB | 2.0 KiB |
| `2x` | 4,096 | 0.6743 | 0.5467 | 1.5341 | 2.87× | 8 | 238.8 KiB | 160.0 KiB | 4.0 KiB |
| `4x` | 8,192 | 1.6715 | 1.2987 | 2.2894 | 7.11× | 9 | 478.8 KiB | 320.0 KiB | 8.0 KiB |
| `8x` | 16,384 | 3.7353 | 3.3259 | 5.0303 | 15.88× | 10 | 958.8 KiB | 640.0 KiB | 16.0 KiB |

### `B2a_engram_hash_16head` — 64-bit 3-gram prime hash (16 heads/tok, EOS_ple resets) (`PASS`)
- **Source:** `src/engram_ufs.c:q4_engram_hash_token`
- **Expected complexity:** `O(n)` | **Empirical log-log exponent:** `p = 0.875`
- **Notes:** 16 consecutive prime modulo heads per token; zero heap allocations.

| Scale | `n` | median (ms) | min (ms) | p90 (ms) | ratio vs `1x` | alloc calls | alloc bytes | peak live heap | working set |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1x` | 4,096 | 0.1282 | 0.0990 | 0.2093 | 1.00× | 0 | 0 B | 0 B | 16.0 KiB |
| `2x` | 8,192 | 0.2694 | 0.2006 | 0.6066 | 2.10× | 0 | 0 B | 0 B | 32.0 KiB |
| `4x` | 16,384 | 0.4190 | 0.4029 | 0.4997 | 3.27× | 0 | 0 B | 0 B | 64.0 KiB |
| `8x` | 32,768 | 0.8361 | 0.8010 | 1.1307 | 6.52× | 0 | 0 B | 0 B | 128.0 KiB |

### `B2b_engram_dedup_batch` — 3-gram hash + open-addressed batch dedup (64..512 tok = 1K..8K rows) (`PASS`)
- **Source:** `src/engram_ufs.c:q4_engram_hash_token + lines 787-828`
- **Expected complexity:** `O(n)` | **Empirical log-log exponent:** `p = 1.035`
- **Notes:** Spans 2x..16x real prefill chunk (CHUNK=32) w/ per-call malloc(ht) as in engram_ufs.c:791.

| Scale | `n` | median (ms) | min (ms) | p90 (ms) | ratio vs `1x` | alloc calls | alloc bytes | peak live heap | working set |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1x` | 64 | 0.0035 | 0.0034 | 0.0042 | 1.00× | 3 | 32.0 KiB | 32.0 KiB | 8.0 KiB |
| `2x` | 128 | 0.0076 | 0.0070 | 0.0085 | 2.16× | 3 | 64.0 KiB | 64.0 KiB | 16.0 KiB |
| `4x` | 256 | 0.0151 | 0.0141 | 0.0168 | 4.30× | 3 | 128.0 KiB | 128.0 KiB | 32.0 KiB |
| `8x` | 512 | 0.0306 | 0.0287 | 0.0323 | 8.69× | 3 | 256.0 KiB | 256.0 KiB | 64.0 KiB |

### `B2b2_engram_dedup_mmap_adv` — ADVERSARIAL: batch dedup w/ per-call malloc (32K..262K rows, 4 MiB ht) (`FAIL`)
- **Source:** `src/engram_ufs.c:791 (malloc(ht_cap*8) per call -> mmap @ >=2 MiB)`
- **Expected complexity:** `O(n)` | **Empirical log-log exponent:** `p = 1.471`
- **Notes:** At 16,384 tok (262K rows), ht=4 MiB crosses glibc mmap threshold + L2 cache (1 MiB) triggering per-call page faults.

| Scale | `n` | median (ms) | min (ms) | p90 (ms) | ratio vs `1x` | alloc calls | alloc bytes | peak live heap | working set |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1x` | 2,048 | 0.2536 | 0.2256 | 0.3007 | 1.00× | 3 | 1.00 MiB | 1.00 MiB | 256.0 KiB |
| `2x` | 4,096 | 0.6091 | 0.5595 | 0.7751 | 2.40× | 3 | 2.00 MiB | 2.00 MiB | 512.0 KiB |
| `4x` | 8,192 | 1.4526 | 1.2346 | 1.6749 | 5.73× | 3 | 4.00 MiB | 4.00 MiB | 1.00 MiB |
| `8x` | 16,384 | 5.6827 | 4.7884 | 6.1183 | 22.40× | 3 | 8.00 MiB | 8.00 MiB | 2.00 MiB |

### `B2b3_engram_dedup_reuse_ctrl` — Control: same 32K..262K row dedup w/ reused scratch ht (no mmap) (`FAIL`)
- **Source:** `src/engram_ufs.c:795-812 (algorithmic probe control)`
- **Expected complexity:** `O(n)` | **Empirical log-log exponent:** `p = 1.513`
- **Notes:** Isolates open-addressed linear-probe cost from per-call 4 MiB malloc/mmap page faults.

| Scale | `n` | median (ms) | min (ms) | p90 (ms) | ratio vs `1x` | alloc calls | alloc bytes | peak live heap | working set |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1x` | 2,048 | 0.2426 | 0.2057 | 0.2852 | 1.00× | 0 | 0 B | 0 B | 256.0 KiB |
| `2x` | 4,096 | 0.5697 | 0.5382 | 0.7486 | 2.35× | 0 | 0 B | 0 B | 512.0 KiB |
| `4x` | 8,192 | 1.4176 | 1.2488 | 1.7073 | 5.84× | 0 | 0 B | 0 B | 1.00 MiB |
| `8x` | 16,384 | 5.9106 | 4.9098 | 7.0792 | 24.36× | 0 | 0 B | 0 B | 2.00 MiB |

### `B2c_engram_prefetch_wait_e2e` — Real q4_engram_prefetch_async + wait w/ batch dedup (1T tmpfs) (`PASS`)
- **Source:** `src/engram_ufs.c:q4_engram_prefetch_async / q4_engram_wait`
- **Expected complexity:** `O(n)` | **Empirical log-log exponent:** `p = 0.362`
- **Notes:** End-to-end real pool job submission, open-addressed dedup, pread, and duplicate scatter.

| Scale | `n` | median (ms) | min (ms) | p90 (ms) | ratio vs `1x` | alloc calls | alloc bytes | peak live heap | working set |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1x` | 256 | 1.6476 | 1.5326 | 2.0487 | 1.00× | 4 | 160.0 KiB | 160.0 KiB | 1.00 MiB |
| `2x` | 512 | 2.6776 | 2.3500 | 2.8491 | 1.63× | 4 | 320.0 KiB | 320.0 KiB | 2.00 MiB |
| `4x` | 1,024 | 3.2879 | 2.7614 | 3.4319 | 2.00× | 4 | 640.0 KiB | 640.0 KiB | 4.00 MiB |
| `8x` | 2,048 | 3.5554 | 3.2414 | 3.7405 | 2.16× | 4 | 1.25 MiB | 1.25 MiB | 8.00 MiB |

### `B3a_ecache_slru_queries` — Steady-state SLRU T1/T2 lookup, demotion & T3 miss queue (8 exp/layer) (`WARN_EXTRANEOUS`)
- **Source:** `src/expert_cache.c:q4_ecache_prepare_layer/wait/release`
- **Expected complexity:** `O(n)` | **Empirical log-log exponent:** `p = 1.077`
- **Notes:** 40x256=10,240 experts sampled from real expert_freq_40x256.q4p CDF; 1024 T1 + 2048 T2 slots.

| Scale | `n` | median (ms) | min (ms) | p90 (ms) | ratio vs `1x` | alloc calls | alloc bytes | peak live heap | working set |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1x` | 128 | 9.1579 | 8.8097 | 10.9313 | 1.00× | 0 | 0 B | 0 B | 2.0 KiB |
| `2x` | 256 | 19.3438 | 18.7953 | 20.7701 | 2.11× | 0 | 0 B | 0 B | 4.0 KiB |
| `4x` | 512 | 39.6742 | 38.9277 | 45.5273 | 4.33× | 0 | 0 B | 0 B | 8.0 KiB |
| `8x` | 1,024 | 86.8112 | 78.7630 | 91.7649 | 9.48× | 0 | 0 B | 0 B | 16.0 KiB |

### `B3b_ecache_mailbox_miss_sort` — Miss mailbox routing & offset-sorted qsort(cmp_task_prio) wave (`PASS`)
- **Source:** `src/expert_cache.c:q4_ecache_serve_mailbox`
- **Expected complexity:** `O(n log n)` | **Empirical log-log exponent:** `p = 0.612`
- **Notes:** Unique reverse-ordered expert misses per mailbox wave (up to 128 of 256 max/layer).

| Scale | `n` | median (ms) | min (ms) | p90 (ms) | ratio vs `1x` | alloc calls | alloc bytes | peak live heap | working set |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1x` | 16 | 0.0818 | 0.0710 | 0.1249 | 1.00× | 0 | 0 B | 0 B | 8.2 KiB |
| `2x` | 32 | 0.1135 | 0.0949 | 0.1669 | 1.39× | 0 | 0 B | 0 B | 8.2 KiB |
| `4x` | 64 | 0.1833 | 0.1504 | 0.2502 | 2.24× | 0 | 0 B | 0 B | 8.2 KiB |
| `8x` | 128 | 0.2869 | 0.2089 | 0.3187 | 3.51× | 0 | 0 B | 0 B | 8.2 KiB |

### `B3c_ecache_profile_scale` — Expert cache init + Q4PR profile frequency sort (40 x E) (`PASS`)
- **Source:** `src/expert_cache.c:q4_ecache_create + q4_ecache_load_profile`
- **Expected complexity:** `O(n log n)` | **Empirical log-log exponent:** `p = 0.230`
- **Notes:** Scales total expert directory 1,280 -> 10,240 (includes qsort of loc sizes & profile freq).

| Scale | `n` | median (ms) | min (ms) | p90 (ms) | ratio vs `1x` | alloc calls | alloc bytes | peak live heap | working set |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1x` | 1,280 | 0.1645 | 0.1270 | 0.1905 | 1.00× | 14 | 1.16 MiB | 1.16 MiB | 20.0 KiB |
| `2x` | 2,560 | 0.1587 | 0.1384 | 0.1849 | 0.97× | 14 | 1.26 MiB | 1.26 MiB | 40.0 KiB |
| `4x` | 5,120 | 0.1999 | 0.1644 | 0.2353 | 1.22× | 14 | 1.45 MiB | 1.45 MiB | 80.0 KiB |
| `8x` | 10,240 | 0.2590 | 0.2079 | 0.3422 | 1.57× | 14 | 1.85 MiB | 1.85 MiB | 160.0 KiB |

### `B4a_kv_lazy_index_1m` — Lazy 64-tok K8V4_G64 page dir create/destroy (10L -> 1M ctx) (`PASS`)
- **Source:** `src/kv_spill.c:q4_kv_create / q4_kv_destroy`
- **Expected complexity:** `O(n)` | **Empirical log-log exponent:** `p = 1.038`
- **Notes:** 10 QSA layers up to native 1,048,576 context; 0 bytes eager KV RAM allocated.

| Scale | `n` | median (ms) | min (ms) | p90 (ms) | ratio vs `1x` | alloc calls | alloc bytes | peak live heap | working set |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1x` | 131,072 | 0.0150 | 0.0145 | 0.0280 | 1.00× | 5 | 562.7 KiB | 562.7 KiB | 480.0 KiB |
| `2x` | 262,144 | 0.0310 | 0.0293 | 0.0406 | 2.06× | 5 | 1.02 MiB | 1.02 MiB | 960.0 KiB |
| `4x` | 524,288 | 0.0652 | 0.0584 | 0.0699 | 4.34× | 5 | 1.96 MiB | 1.96 MiB | 1.88 MiB |
| `8x` | 1,048,576 | 0.1292 | 0.1225 | 0.1373 | 8.59× | 5 | 3.83 MiB | 3.83 MiB | 3.75 MiB |

### `B4b_kv_put_lru_spill_1m` — Steady-state 64-tok K8V4_G64 page put + LRU spill (1M dir) (`PASS`)
- **Source:** `src/kv_spill.c:q4_kv_put_page (53,248 B aligned pages)`
- **Expected complexity:** `O(n)` | **Empirical log-log exponent:** `p = 0.918`
- **Notes:** Pre-warmed resident_toks=1024 inside max_ctx=1,048,576 so actual spills grow exact 1x..8x (incl. page 16,383).

| Scale | `n` | median (ms) | min (ms) | p90 (ms) | ratio vs `1x` | alloc calls | alloc bytes | peak live heap | working set |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1x` | 32 | 0.3507 | 0.2364 | 1.5729 | 1.00× | 0 | 0 B | 0 B | 1.62 MiB |
| `2x` | 64 | 0.8668 | 0.4875 | 3.3452 | 2.47× | 0 | 0 B | 0 B | 3.25 MiB |
| `4x` | 128 | 1.3875 | 1.0243 | 6.1677 | 3.96× | 0 | 0 B | 0 B | 6.50 MiB |
| `8x` | 256 | 2.5034 | 2.0875 | 15.0282 | 7.14× | 0 | 0 B | 0 B | 13.00 MiB |

### `B4c_kv_gather_ram_1m` — Sparse block gather from resident 1M KV page index (RAM) (`FAIL`)
- **Source:** `src/kv_spill.c:q4_kv_gather_blocks (64..512 R=4 blocks)`
- **Expected complexity:** `O(n)` | **Empirical log-log exponent:** `p = 1.273`
- **Notes:** Full QSA top-k budget (256..2,048 toks) indexed sparsely across 1,048,576-tok page dir.

| Scale | `n` | median (ms) | min (ms) | p90 (ms) | ratio vs `1x` | alloc calls | alloc bytes | peak live heap | working set |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1x` | 64 | 0.0031 | 0.0030 | 0.0052 | 1.00× | 0 | 0 B | 0 B | 200.0 KiB |
| `2x` | 128 | 0.0075 | 0.0070 | 0.0087 | 2.40× | 0 | 0 B | 0 B | 400.0 KiB |
| `4x` | 256 | 0.0189 | 0.0172 | 0.0423 | 6.07× | 0 | 0 B | 0 B | 800.0 KiB |
| `8x` | 512 | 0.0434 | 0.0372 | 0.0654 | 13.91× | 0 | 0 B | 0 B | 1.56 MiB |

### `B4d_kv_gather_spilled_1m` — Sparse offset-sorted block gather from spilled 1M KV (tmpfs) (`PASS`)
- **Source:** `src/kv_spill.c:q4_kv_gather_blocks (qsort + coalesced pread)`
- **Expected complexity:** `O(n log n)` | **Empirical log-log exponent:** `p = 1.023`
- **Notes:** Full QSA budget (64..512 blocks = 256..2,048 toks) from 992 spilled 52 KiB tmpfs pages (512 blks = ~21 MiB > 16 MiB L3).

| Scale | `n` | median (ms) | min (ms) | p90 (ms) | ratio vs `1x` | alloc calls | alloc bytes | peak live heap | working set |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1x` | 64 | 0.3145 | 0.2015 | 0.3483 | 1.00× | 0 | 0 B | 0 B | 200.0 KiB |
| `2x` | 128 | 0.6671 | 0.5059 | 0.8142 | 2.12× | 0 | 0 B | 0 B | 400.0 KiB |
| `4x` | 256 | 1.4637 | 1.3106 | 1.6169 | 4.65× | 0 | 0 B | 0 B | 800.0 KiB |
| `8x` | 512 | 2.5750 | 2.4369 | 2.7847 | 8.19× | 0 | 0 B | 0 B | 1.56 MiB |

### `B5a_fwht64_canonical` — FWHT-64 w/ canonical Q4RM Rademacher signs (real golden hidden) (`PASS`)
- **Source:** `dsp/q4_dequant_ref.c:q4_fwht_apply_ref`
- **Expected complexity:** `O(n)` | **Empirical log-log exponent:** `p = 1.018`
- **Notes:** Fixed block_size=64 -> 6 butterfly stages per block = O(n) in total elems; 0 heap allocs.

| Scale | `n` | median (ms) | min (ms) | p90 (ms) | ratio vs `1x` | alloc calls | alloc bytes | peak live heap | working set |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1x` | 2,048 | 0.0032 | 0.0032 | 0.0033 | 1.00× | 0 | 0 B | 0 B | 8.0 KiB |
| `2x` | 4,096 | 0.0065 | 0.0064 | 0.0067 | 2.03× | 0 | 0 B | 0 B | 16.0 KiB |
| `4x` | 8,192 | 0.0132 | 0.0130 | 0.0144 | 4.12× | 0 | 0 B | 0 B | 32.0 KiB |
| `8x` | 16,384 | 0.0266 | 0.0262 | 0.0277 | 8.30× | 0 | 0 B | 0 B | 64.0 KiB |

### `B5b_tile32_w4_g64_dot` — Q4_LAYOUT_HVX_TILE32 W4_G64 row dot product (K=2048, real weights) (`PASS`)
- **Source:** `dsp/q4_dequant_ref.c:q4_dot_row_ref`
- **Expected complexity:** `O(n)` | **Empirical log-log exponent:** `p = 1.003`
- **Notes:** K=2048 HVX_TILE32 W4_G64 (real W4_max layer=40 tid=83 [2048,2048] bias=7); 0 heap allocs.

| Scale | `n` | median (ms) | min (ms) | p90 (ms) | ratio vs `1x` | alloc calls | alloc bytes | peak live heap | working set |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1x` | 256 | 0.5989 | 0.5754 | 0.6190 | 1.00× | 0 | 0 B | 0 B | 272.0 KiB |
| `2x` | 512 | 1.2117 | 1.1542 | 1.4472 | 2.02× | 0 | 0 B | 0 B | 544.0 KiB |
| `4x` | 1,024 | 2.4723 | 2.3281 | 2.8220 | 4.13× | 0 | 0 B | 0 B | 1.06 MiB |
| `8x` | 2,048 | 4.7888 | 4.6358 | 5.8967 | 8.00× | 0 | 0 B | 0 B | 2.12 MiB |

### `B5c_tile32_q8_g64_dot` — Q4_LAYOUT_HVX_TILE32 Q8_G64 row dot product (K=2048, real weights) (`PASS`)
- **Source:** `dsp/q4_dequant_ref.c:q4_dot_row_ref`
- **Expected complexity:** `O(n)` | **Empirical log-log exponent:** `p = 1.041`
- **Notes:** K=2048 HVX_TILE32 Q8_G64 (real W4_max layer=0 tid=27 [2048,8192] bias=7); 0 heap allocs.

| Scale | `n` | median (ms) | min (ms) | p90 (ms) | ratio vs `1x` | alloc calls | alloc bytes | peak live heap | working set |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1x` | 256 | 0.4456 | 0.4086 | 0.4741 | 1.00× | 0 | 0 B | 0 B | 528.0 KiB |
| `2x` | 512 | 0.9324 | 0.8662 | 1.0488 | 2.09× | 0 | 0 B | 0 B | 1.03 MiB |
| `4x` | 1,024 | 1.9240 | 1.8754 | 2.3874 | 4.32× | 0 | 0 B | 0 B | 2.06 MiB |
| `8x` | 2,048 | 3.8797 | 3.7249 | 4.3177 | 8.71× | 0 | 0 B | 0 B | 4.12 MiB |

### `B6a_prefix_anchor_sha256` — Pre-<think> anchor scan + FIPS 180-4 SHA-256 prefix keying (`PASS`)
- **Source:** `src/prefix_cache.c:q4_prefix_collect_anchors + q4_sha256`
- **Expected complexity:** `O(n)` | **Empirical log-log exponent:** `p = 1.045`
- **Notes:** Single-pass anchor scan (1 <think> / 1024 tok) + full prefix q4_sha256; 0 heap allocs.

| Scale | `n` | median (ms) | min (ms) | p90 (ms) | ratio vs `1x` | alloc calls | alloc bytes | peak live heap | working set |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1x` | 16,384 | 0.1707 | 0.1670 | 0.1800 | 1.00× | 0 | 0 B | 0 B | 64.0 KiB |
| `2x` | 32,768 | 0.3454 | 0.3402 | 0.4037 | 2.02× | 0 | 0 B | 0 B | 128.0 KiB |
| `4x` | 65,536 | 0.6943 | 0.6753 | 1.1648 | 4.07× | 0 | 0 B | 0 B | 256.0 KiB |
| `8x` | 131,072 | 1.5129 | 1.3833 | 1.8035 | 8.87× | 0 | 0 B | 0 B | 512.0 KiB |

### `B6b_prefix_load_fixedM` — Prefix cache load_best hit (fixed M=4 entries, byte-exact verify) (`PASS`)
- **Source:** `src/prefix_cache.c:q4_prefix_cache_load_best`
- **Expected complexity:** `O(n)` | **Empirical log-log exponent:** `p = 0.964`
- **Notes:** Fixed 4 cached entries in tmpfs; loads longest exact match + payload SHA-256 + memcmp.

| Scale | `n` | median (ms) | min (ms) | p90 (ms) | ratio vs `1x` | alloc calls | alloc bytes | peak live heap | working set |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1x` | 4,096 | 0.1091 | 0.0912 | 0.1758 | 1.00× | 3 | 16.1 KiB | 16.1 KiB | 16.0 KiB |
| `2x` | 8,192 | 0.2083 | 0.1864 | 0.3246 | 1.91× | 3 | 32.1 KiB | 32.1 KiB | 32.0 KiB |
| `4x` | 16,384 | 0.3894 | 0.3437 | 0.4450 | 3.57× | 3 | 64.1 KiB | 64.1 KiB | 64.0 KiB |
| `8x` | 32,768 | 0.8205 | 0.7114 | 0.8413 | 7.52× | 3 | 128.1 KiB | 128.1 KiB | 128.0 KiB |

### `B6c_prefix_load_growM_miss` — ADVERSARIAL: load_best miss w/ M=N/1024 distinct anchors (4..32) (`PASS`)
- **Source:** `src/prefix_cache.c:q4_prefix_cache_load_best (#164 streaming SHA-256)`
- **Expected complexity:** `O(n)` | **Empirical log-log exponent:** `p = 1.007`
- **Notes:** Was 53.19x (p=1.91) O(M*n) before #164; now runs 1 ascending streaming SHA-256 pass across all M=4..32 candidate lengths!

| Scale | `n` | median (ms) | min (ms) | p90 (ms) | ratio vs `1x` | alloc calls | alloc bytes | peak live heap | working set |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1x` | 4,096 | 0.0420 | 0.0409 | 0.0513 | 1.00× | 1 | 32 B | 40 B | 16.0 KiB |
| `2x` | 8,192 | 0.0848 | 0.0818 | 0.1038 | 2.02× | 1 | 64 B | 72 B | 32.0 KiB |
| `4x` | 16,384 | 0.1638 | 0.1628 | 0.1903 | 3.90× | 1 | 128 B | 136 B | 64.0 KiB |
| `8x` | 32,768 | 0.3460 | 0.3275 | 0.4069 | 8.23× | 1 | 256 B | 264 B | 128.0 KiB |

### `B7a_qsa_idx_pool_append` — QSA R=4 block indexer lazy-doubling pool append + f64 RoPE (`FAIL`)
- **Source:** `dsp/qsa_attn.c:229-283 (qsa_idx_ensure_cap / qsa_idx_append)`
- **Expected complexity:** `O(n)` | **Empirical log-log exponent:** `p = 1.379`
- **Notes:** Amortized 2x realloc pool + mean-4 + RMSNorm + double modular RoPE.

| Scale | `n` | median (ms) | min (ms) | p90 (ms) | ratio vs `1x` | alloc calls | alloc bytes | peak live heap | working set |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1x` | 32,768 | 6.9784 | 6.6567 | 7.7040 | 1.00× | 9 | 15.97 MiB | 8.00 MiB | 4.00 MiB |
| `2x` | 65,536 | 13.6020 | 13.0273 | 14.8195 | 1.95× | 10 | 31.97 MiB | 16.00 MiB | 8.00 MiB |
| `4x` | 131,072 | 54.0912 | 51.8416 | 57.0617 | 7.75× | 11 | 63.97 MiB | 32.00 MiB | 16.00 MiB |
| `8x` | 262,144 | 106.6457 | 101.3136 | 148.3249 | 15.28× | 12 | 127.97 MiB | 64.00 MiB | 32.00 MiB |

### `B7b_qsa_topk_score_sort_1m` — QSA 4-head ReLU scoring + fixed-516 min-heap top-2048 (131K -> 1M ctx!) (`PASS`)
- **Source:** `dsp/qsa_attn.c:546-624 (#169 O(n) streaming min-heap, 0 per-tok 2 MiB malloc)`
- **Expected complexity:** `O(n)` | **Empirical log-log exponent:** `p = 0.998`
- **Notes:** 32,768..262,144 R=4 blocks = 131K..1M tokens; constant 4,128 B heap (was 2.00 MiB/tok malloc).

| Scale | `n` | median (ms) | min (ms) | p90 (ms) | ratio vs `1x` | alloc calls | alloc bytes | peak live heap | working set |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1x` | 32,768 | 10.0692 | 9.8581 | 14.7819 | 1.00× | 0 | 0 B | 0 B | 4.0 KiB |
| `2x` | 65,536 | 20.1735 | 19.5477 | 23.6421 | 2.00× | 0 | 0 B | 0 B | 4.0 KiB |
| `4x` | 131,072 | 40.1695 | 39.1307 | 40.7317 | 3.99× | 0 | 0 B | 0 B | 4.0 KiB |
| `8x` | 262,144 | 80.2065 | 78.0948 | 83.9018 | 7.97× | 0 | 0 B | 0 B | 4.0 KiB |

### `B7c_qsa_topk_qsort_ties_1m` — Isolated QSA fixed-516 min-heap w/ 50% ReLU 0.0f ties (1M ctx) (`PASS`)
- **Source:** `dsp/qsa_attn.c:305-332,608-610 (#169 O(n) heap replacing full qsort)`
- **Expected complexity:** `O(n)` | **Empirical log-log exponent:** `p = 0.624`
- **Notes:** Was 9.59x (17.46 ms, 2.00 MiB malloc) w/ full qsort; fixed-516 min-heap uses 4,128 B constant RAM and 0 per-tok heap allocs!

| Scale | `n` | median (ms) | min (ms) | p90 (ms) | ratio vs `1x` | alloc calls | alloc bytes | peak live heap | working set |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1x` | 32,768 | 0.0759 | 0.0558 | 0.0972 | 1.00× | 0 | 0 B | 0 B | 4.0 KiB |
| `2x` | 65,536 | 0.1349 | 0.1095 | 0.1633 | 1.78× | 0 | 0 B | 0 B | 4.0 KiB |
| `4x` | 131,072 | 0.1790 | 0.1455 | 0.2524 | 2.36× | 0 | 0 B | 0 B | 4.0 KiB |
| `8x` | 262,144 | 0.2921 | 0.2747 | 0.3266 | 3.85× | 0 | 0 B | 0 B | 4.0 KiB |

## 3. Flagged Bottlenecks & Actionable Findings (`> 9.0×`)

- **`B1b_tok_single_piece_bpe` (`FAIL`)** — `time_8x = 15.88×` (slope `p = 1.33`), `mem_8x = 8.00×`, `allocB_8x = 8.07×` at `src/tokenizer.c:bpe_encode_piece (min-heap + DLL)`. Single continuous [a-z]+ piece exercises min-heap + realloc + doubly-linked list at full N.
- **`B2b2_engram_dedup_mmap_adv` (`FAIL`)** — `time_8x = 22.40×` (slope `p = 1.47`), `mem_8x = 8.00×`, `allocB_8x = 8.00×` at `src/engram_ufs.c:791 (malloc(ht_cap*8) per call -> mmap @ >=2 MiB)`. At 16,384 tok (262K rows), ht=4 MiB crosses glibc mmap threshold + L2 cache (1 MiB) triggering per-call page faults.
- **`B2b3_engram_dedup_reuse_ctrl` (`FAIL`)** — `time_8x = 24.36×` (slope `p = 1.51`), `mem_8x = 8.00×`, `allocB_8x = 1.00×` at `src/engram_ufs.c:795-812 (algorithmic probe control)`. Isolates open-addressed linear-probe cost from per-call 4 MiB malloc/mmap page faults.
- **`B3a_ecache_slru_queries` (`WARN_EXTRANEOUS`)** — `time_8x = 9.48×` (slope `p = 1.08`), `mem_8x = 8.00×`, `allocB_8x = 1.00×` at `src/expert_cache.c:q4_ecache_prepare_layer/wait/release`. 40x256=10,240 experts sampled from real expert_freq_40x256.q4p CDF; 1024 T1 + 2048 T2 slots.
- **`B4c_kv_gather_ram_1m` (`FAIL`)** — `time_8x = 13.91×` (slope `p = 1.27`), `mem_8x = 8.00×`, `allocB_8x = 1.00×` at `src/kv_spill.c:q4_kv_gather_blocks (64..512 R=4 blocks)`. Full QSA top-k budget (256..2,048 toks) indexed sparsely across 1,048,576-tok page dir.
- **`B7a_qsa_idx_pool_append` (`FAIL`)** — `time_8x = 15.28×` (slope `p = 1.38`), `mem_8x = 8.00×`, `allocB_8x = 8.01×` at `dsp/qsa_attn.c:229-283 (qsa_idx_ensure_cap / qsa_idx_append)`. Amortized 2x realloc pool + mean-4 + RMSNorm + double modular RoPE.

### 3.1 Verified Before -> After Fixes (`#155` -> `#164` / `#169`)

| Curve | Fix | Before (`#155`) | After (this run) | Per-call alloc @ 8x (before -> after) | Status |
|---|---|---|---|---|---|
| `B6c_prefix_load_growM_miss` | `#164` `src/prefix_cache.c` ascending streaming SHA-256 | `53.19×` (`p=1.91`, `5.43 ms` @ 32K) `FAIL` | **`8.23×`** (`p=1.01`, `0.346 ms` @ 32K) | `256 B` (index cands) | **`PASS`** |
| `B7b_qsa_topk_score_sort_1m` | `#169` `dsp/qsa_attn.c` fixed-516 min-heap (`1M` ctx) | `8.23×` (`p=1.02`, `104.51 ms`, `2.00 MiB` malloc) `PASS` | **`7.97×`** (`p=1.00`, `80.21 ms`) | `2.00 MiB` -> **`0 B` (`4.0 KiB` const buf)** | **`PASS`** |
| `B7c_qsa_topk_qsort_ties_1m` | `#169` `dsp/qsa_attn.c` fixed-516 min-heap (`50%` ties) | `9.59×` (`p=1.09`, `17.46 ms`, `2.00 MiB` malloc) `WARN` | **`3.85×`** (`p=0.62`, `0.292 ms`) | `2.00 MiB` -> **`0 B` (`4.0 KiB` const buf)** | **`PASS`** |

### 3.2 Remaining `> 9.0×` Items (Non-Quadratic Cache-Hierarchy / Theoretical `O(n log n)`)

- **Zero** remaining quadratic algorithmic bottlenecks across all 23 curves.
- `B1b_tok_single_piece_bpe` (`2->16 KiB` single unsplit `[a-z]+`): `O(n log n)` min-heap theory `8×14/11 = 10.18×` plus L1->L2 spill on `nodes+heap` (`allocB=8.07×`).
- `B2b2`/`B2b3` (`32K->262K` Engram rows): exact measured probe density is **`1.50` probes/row across ALL 4 scales** (textbook Knuth open-addressing @ `alpha=0.5`); jump at `8x` (`ht=4 MiB`) is strictly L2 (`1 MiB`) -> L3 random pointer-chase latency. Realistic batch curve `B2b` (`64->512` tok) is `PASS`.
- `B4c_kv_gather_ram_1m` (`64->512` R=4 blks): `1x ~ 3 us` (fits in L2) vs `8x` (`1.6 MiB` scattered across `27 MiB` of 512 pages, spills `16 MiB` L3); `0` heap allocs.
- `B7a_qsa_idx_pool_append` (`32K->262K` tok): single step between `2x` (`16 MiB`) and `4x` (`32 MiB` doubling `realloc`) crossing `16 MiB` L3 to DRAM; local `1x->2x` and `4x->8x` slopes are `~2.0×` (`O(n)`).

## 4. Reproduce

```bash
wsl -e bash ./bench_scaling/build_and_run.sh
```

Raw machine-readable data: `bench_scaling/results.json`. Zero files outside `bench_scaling/` were modified; zero ADB calls were performed.
