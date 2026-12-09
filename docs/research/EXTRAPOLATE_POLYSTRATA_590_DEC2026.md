# PolyStrata `#590` (`Qwen4-35B-A3B` Low-RAM UMA) Deep Audit, 7-Repo License Matrix & Harmony `SM8850` Extrapolation (Dec 2026)

> **Date:** 2026-12-09 | **Target Hardware:** Redmagic 11 Pro (`SM8850` / Snapdragon 8 Elite Gen 5: Hexagon `v81` `8×` HVX + HMX + `8 MiB` VTCM + `62.5 GB/s` 40-bit `dma40` + `75.4 GB/s` 32-bit `uDMA`; Adreno `840v2` `18 MB` HPM + `cl_qcom_recordable_queues`; Oryon `v3` `6T` + `24 MB` L2; `16 GB` LPDDR5X; UFS 4.1 `3.55 GB/s` `O_DIRECT`).
> **Target Workload:** `Qwen/Qwen4-35B-A3B` (`Apache-2.0`, 40L × 256E top-8 MoE, 30 GDN + 10 QSA + `40.96 GB` exact BF16 Engram `PLE` at `blk.1` + native MTP `blk.40` + 27L ViT Vision) running Harmony `FNT-i8` `TRELLIS32` + `DFlash2` + `SAM` + Vision.
> **Method:** 100% live primary-source inspection via GitHub API, GitHub raw contents, and Hugging Face API on 2026-12-09 (`simplexai-labs/PolyStrata#590`, merged companion `PR #593`, `bartowski` HF Discussion `#1`, `PolyStrata` docs & C++/HIP source headers, plus direct `LICENSE` / metadata audits across all 7 target repositories). **Zero ADB calls, zero code edits.**

---

## Executive TL;DR

**Why `simplexai-labs/PolyStrata#590` matters directly to Harmony:** Issue `#590` (archived in merged [`PR #593`](https://github.com/simplexai-labs/PolyStrata/pull/593)) is a real-world field benchmark of **`Qwen4-35B-A3B` (`IQ4_XS`, `32.23 GB`) on a tight-RAM, ~60–80 GB/s unified-memory iGPU** (AMD Radeon 780M `gfx1103` / 32 GB DDR5 UMA — an almost exact memory-bandwidth analog of `SM8850`'s `62.5–75.4 GB/s` LPDDR5X!). On `PolyStrata v0.2.20-poly.12` (`MIT`), it achieved **`336.2 pp` / `25.58 tg` @ 8K**, **`327.8 pp` / `20.46 tg` @ 32K**, **`191.5 pp` / `12.73 tg` @ 261,888 tokens**, **`3/3` exact needle retrieval at `250,149` tokens**, and **`27.11 tok/s` (`88.3%` MTP acceptance, `8/8` independent grader PASS, `20/20` unit tests)** on a live Codex CLI coding task — with **`0.0–0.2 ms/tok` CPU expert wait** despite `21–32%` cold-tier expert misses!

**Top 6 Concrete Extrapolations for Harmony on `SM8850` (Ranked by ROI & Real-Data Ceiling First):**

| # | Mechanism Extracted from `PolyStrata#590` / `strata-poly` (`MIT`) | Verified Primary-Source Number | Harmony `SM8850` Mapping & Expected Impact | Verdict |
| :-: | :--- | :--- | :--- | :---: |
| **1** | **`--ple-direct` User-Space Row Cache (`~100 MB`) + Speculative Read-Ahead (`STRATA_QWEN4_PLE_AHEAD`)** | **`95.45%` hit @ 32K (`503,352 / 527,360` rows)** and **`99.38%` hit @ 256K (`4,166,280 / 4,192,256` rows)** → only `18,020` SSD reads (`75 MB`, `284 ms`) across 262K tokens! Lifted UMA decode **`+28.0%`** @ 32K (`15.98→20.46`) & **`+32.1%`** @ 256K (`9.64→12.73`); read-ahead added **`+3.8%` tg / `+4.6%` pp** bit-exact. | Add **`64–96 MiB` user-space LRU/S3-FIFO row cache** in host RAM (strictly bounded outside `dma40` pool, keeping `O_DIRECT` zero page-cache pollution!) + issue draft-window PLE reads *while* drafting (`kPleAhead=8`) & prefill chunks `1,024–4,096` tok ahead. Slashes `40.96 GB` BF16 Engram UFS I/O & flash battery draw **`20–160×`**! | **GO (P0, Lossless)** |
| **2** | **`STRATA_GDN_PAIR` (`2` state cols/wave) + `GDN_CONVL2` + `GDN_NOY` + `STRATA_QFUSE` (producer-written `Q8`) + `STRATA_PLE_BATCH`** | `GDN_PAIR`: **`769 → 386 ms` (`2.0×`)** GDN prefill scan on RX 5700 XT (bit-exact!). `QFUSE` + `Q8_PACKED` + `TSUM` + `LFUSE`: `+13–15%` pp / `+3.2%` tg exact on 780M. | Walk `2` GDN state columns per HVX worker sharing `q`/`k` regs; fuse `conv1d + q/k L2 norm` w/ `GDN_NOY` (drop dead FP32 store); emit `Q8` directly from RMSNorm/SwiGLU/HC producers into VTCM; batch `m` verify tokens' `ple_key`/`ple_value` projections. | **GO (P0, Lossless)** |
| **3** | **`--kv q4_0` (`576 B/row`) + `BasinKV` (`--basinkv-qsa`) + Tiled `32×64` QSA Indexer (`STRATA_QSA_TILED`)** | `q4_0` KV (`5.76 KB/tok` across 10 QSA layers = `1.44 GiB` @ 256K) passed **`3/3` @ 250K** in `#590`. `BasinKV` kept VRAM flat at **`62–204 MiB`** @ `128K–256K` (**100% NIAH `8K–505K`** on 8–16 GB GPUs!). `STRATA_QSA_TILED` cut 158K indexer **`104.3 → 30.4 s` (`3.43×`)** bit-exact! | **`2,048`-tok `Q4_0` `BasinKV-QSA` hot slab across ALL 10 QSA layers is ONLY `11.8 MB` total** — fits **100% inside Adreno `840v2` `18 MB` HPM SRAM** (or `1.18 MB`/layer inside `8 MiB` VTCM!), unlocking `128K–256K` context on `16 GB` RM11 Pro with `0` expert eviction! | **GO (P1, Long-Ctx)** |
| **4** | **Static Zipf Expert Pinning (`--expert-profile --expert-swaps 0`) + Double-Buffered Prefill Staging (`--stage-ring 1 --stage-next 1`)** | `7,293/10,496` static pinned experts + `0` swaps hit `79–89%` @ 8K–32K with zero eviction thrash. `--stage-ring 1 --stage-next 1` lifted 2K prefill **`1,040 → 1,225 tok/s` (`+17.8%`)** bit-exact. | Validate static-pin (`swaps=0`) vs dynamic LRU on `V35_zipf_12g` (`92.2%` Zipf) & `V3_iq_13g`; double-buffer layer `L+1` cold-expert UFS staging during `pp128`/`pp512` (`UFS_TO_T2`). | **GO (P1, Lossless)** |
| **5** | **Async Cross-Layer Expert Deferral (`--defer-rank 4`, `engine.hpp:L171-174`)** | Cuts cold-tier CPU expert stall to **`0.0–0.2 ms/tok`** at `68–79%` hit rate; passed `8/8` Codex checks, `20/20` tests, `3/3` 250K retrieval, `88.3%` MTP acc. *(Explicitly **non-byte-identical / slightly lossy** — delays ranks `4..7` residual to next MoE step!)* | On `V3_iq_13g` (`KLD 0.111`) / `V3_max_17g` (`KLD 0.054`), run missed ranks `4..7` on Oryon `6T` (`i8mm`) or async UFS while Hexagon runs `L+1` HC+GDN/QSA, merging before `L+1` MoE. **Must pass KLD gate first!** | **TEST-CEILING-FIRST (Opt-In Lossy)** |
| **6** | **Curated `106,299` EN+CJK `draft_vocab.bin` + Planar `Q4_0` (`116.8 MiB`) / `2-bit` Full-Vocab (`152 MiB`) Draft Head** | Cut `DFlash2` round **`-17–19%`**, lifted EN `DF2` `+6.0%`, ZH `MTP` `+4.0%`, Code `MTP` `+4.2%` (**`256/256` bit-exact**; avoided naive `65K` prefix CJK crash `249→183 t/s`!). | Harmony's `64.1 MB` 1-bit `W1_SIGN` is already `2×` smaller & covers all `248K` tokens; **only** test 2-bit (`128 MB`) / curated `106K` `Q4_0` if live `arm10` shows `W1_SIGN` `K=512` recall drops on CJK/code! | **TEST-CEILING-FIRST** |

---

## 1. Consolidated Primary-Source License & Metadata Audit (All 7 Target Links)

Every row below was verified directly on **2026-12-09** via GitHub REST API (`repos/{owner}/{repo}`, `/license`, raw `LICENSE` / `pyproject.toml`) and Hugging Face Model API (`/api/models/...` + raw `README.md`):

| # | Repository / Model | Stars / DL | Last Push / Mod | Primary Lang | Verified License (Primary Source) | Clean-Room / Code-Reuse Status |
| :-: | :--- | ---: | :---: | :---: | :--- | :--- |
| **1** | [`latrixlabs/flash-hadamard`](https://github.com/latrixlabs/flash-hadamard) | `19★` / `2` forks | `2026-12-09` | CUDA / C++20 | **`Apache-2.0`** (`LICENSE`, `11,371 B`, verified full Apache 2.0 header) | **PERMISSIVE — Direct reuse / clean-room safe** (same license as Harmony). |
| **2** | [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) | `48★` / `6` forks | `2026-12-09` | Python / CUDA | **`Apache-2.0`** (`LICENSE`, `11,341 B`, verified full Apache 2.0 header) | **PERMISSIVE — Direct reuse / clean-room safe**. |
| **3** | [`Mia-AiLab/Qwen4-35B-A3B-EXL3-2.0bpw`](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-2.0bpw) | `446 dl` / `11` likes | `2026-12-05` | EXL3 Weights | **`Apache-2.0`** (`cardData.license: apache-2.0`, base `Qwen/Qwen4-35B-A3B`) | **PERMISSIVE — Weights & recipe fully Apache-2.0 compatible**. |
| **4** | [`catonooka/nefon`](https://github.com/catonooka/nefon) | `24★` / `4` forks | `2026-12-07` | CUDA / C++20 | **`MIT`** (`LICENSE`, `1,066 B`, `Copyright (c) 2026 catonooka`) | **PERMISSIVE — Apache-2.0 compatible** (preserve copyright notice if porting code). |
| **5** | [`Anemll/Anemll`](https://github.com/Anemll/Anemll) | `1,713★` / `90` forks | `2026-10-31` | Python / CoreML | **`MIT` via `pyproject.toml` ONLY — ⚠️ NO root `LICENSE` file (`spdx=None`)!** (`pyproject.toml`: `license = {text = "MIT"}`, classifier `MIT License`) | **CAUTION — Clean-room math/ideas safe; do NOT vendor verbatim source files without upstream `LICENSE` file clarification.** |
| **6** | [`Anemll/anemll-forge`](https://github.com/Anemll/anemll-forge/tree/continous-batching) (`continous-batching`, head `7d29d9366856`) | `75★` / `8` forks | `2026-12-07` | Python | **`MIT`** (`LICENSE`, `1,076 B` on **both** `main` and `continous-batching`, `Copyright (c) 2026 ANEMLL contributors`) | **PERMISSIVE — Apache-2.0 compatible** (preserve notice if porting code). |
| **7** | [`simplexai-labs/PolyStrata`](https://github.com/simplexai-labs/PolyStrata) (Issue `#590` & `PR #593`) | `2,394★` / `325` forks | `2026-12-09` | C++ / CUDA / HIP / MSL | **`MIT`** (`LICENSE`, `1,151 B`, `Copyright (c) 2026 Niko1221 and the Strata contributors; Copyright (c) 2026 VecSzn and the PolyStrata contributors`) | **PERMISSIVE — Apache-2.0 compatible** (note model-card license caveats for *third-party weights* like `LFM2.5` do not apply to `Qwen4-35B-A3B` which is `Apache-2.0`). |

> **Zero GPL / AGPL / CC-BY-NC / proprietary blockers found** across all 7 target links! The **only** licensing nuance is item `#5` (`Anemll/Anemll` missing a standalone `LICENSE` file despite declaring `MIT` in `pyproject.toml`).

---

## 2. Full Primary-Source Dissection of `simplexai-labs/PolyStrata#590` & `PR #593`

### 2.1 Exact Hardware, Software & Provenance
- **Primary Issue:** [`simplexai-labs/PolyStrata#590`](https://github.com/simplexai-labs/PolyStrata/issues/590) (*"[Benchmark] Radeon 780M / 32 GB DDR5 — Qwen4 35B-A3B IQ4_XS on poly.12 HIP, 256K capacity and retrieval"*, opened `2026-12-08T12:43:11Z` by `blazar-source`, 1 maintainer reply by `VecSzn` at `16:18:29Z`).
- **Merged Companion Archive:** [`simplexai-labs/PolyStrata#593`](https://github.com/simplexai-labs/PolyStrata/pull/593) (merged `2026-12-08T18:33:03Z`, commit `3649b66fa5ac447fc996ffabb2acd4f620c513a4`, 22 files under `docs/bench-results/2026-12-08-community-radeon-780m/`).
- **Full Field Discussion:** [`bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-GGUF` Discussion `#1`](https://huggingface.co/bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-GGUF/discussions/1) (author `gbugrov10`, `2026-12-08T12:42:30Z`).
- **Testbed:** AMD Ryzen 7 255 (8C/16T), integrated **Radeon 780M (`gfx1103`, 12 RDNA3 CUs)**, **32 GB shared DDR5 UMA** (`6 GiB` BIOS UMA reservation, `~24 GiB` Linux-visible RAM, `18 GiB` GTT limit, `4 GiB` swap, NVMe SSD), Ubuntu `26.04.1 LTS` (Linux `7.0.0-44-generic`), boot params `ttm.pages_limit=4718592 amdgpu.cwsr_enable=0`.
- **Engine & Weights:**
  - `PolyStrata v0.2.20-poly.12` (`strata-poly` engine `0.1.66`, source `12b1aa6eb62bc3af`, ROCm `10.2.0a20260930`, hipBLASLt `100500`).
  - Target: `OpenUncensored_Qwen4-35B-A3B-Uncensored-IQ4_XS.gguf` (`32,227,349,376 B`, SHA-256 `487379b7...`, `11.52 GB` `IQ4_NL` PLE shard included).
  - External Draft: Unsloth Dec 7 [`MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf) (`1,578,429,920 B`, SHA-256 `7f8c0bb4...`).
  - Placement: **`7,293 / 10,496`** routed experts (`69.5%`) pinned in `11.4 GiB` GPU UMA via pre-learned `--expert-profile`, **`--expert-swaps 0`**, `--vram-reserve-mib 3072`, `--ram-experts-mib 1024`, `--kv q4_0` (`576 B/row = 288 K + 288 V`), `--max-context 262144`, `--window 4`, `--defer-rank 4`, `--ple-direct`, `--threads 6`, systemd `MemoryHigh=17–18G / MemoryMax=19G / MemorySwapMax=0`.

### 2.2 Complete Measured Results Table (`#590` & `PR #593`)

#### A. Synthetic Capacity & `--ple-direct` A/B Ladder (`logs/cli-timings.txt`)

| Actual Input | `PLE Direct` | Out Tok | Runs | Prefill (tok/s) | Decode (tok/s) | VRAM Exp Hit% | CPU Exp Wait | Router Wait | PLE Cache Hit% (SSD Reads / MB / Wait) | Min `MemAvail` |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **8,192** | off | 384 | 1 | `307.4` | **`28.72`** | `89.1%` | `0.4 ms/t` | `3.4 ms/t` | *(OS page cache)* | `4.80 GiB` |
| **8,192** | **on** | 384 | 1 | **`336.2`** (`+9.4%`) | `25.58` (`−10.9%`) | `88.8%` | `0.7 ms/t` | `3.3 ms/t` | **`86.81%`** (`119,112/137,216`; `11,557` reads / `48.1 MB` / `150.8 ms`) | `4.72 GiB` |
| **32,768** | off | 192 | 3 | `325.8` (`323.1–326.0`) | `14.34` med (`15.98` mean; `14.25–19.35`) | `79.1–79.3%` | `0.2–0.3 ms/t` | `2.9–3.0 ms/t` | *(OS page cache thrash!)* | `3.66–4.22 GiB` |
| **32,768** | **on** | 192 | 2 | **`327.8`** (`325.0–330.6`) | **`20.46`** (`20.45–20.47`, **`+28.0%`** mean!) | `79.2%` | **`0.1–0.2 ms/t`** | `2.9–3.0 ms/t` | **`95.45%`** (`503,352/527,360`; `16,645` reads / `69.2 MB` / `242.0 ms`) | `3.57–3.75 GiB` |
| **131,072** | off | 128 | 1 | `253.5` | `14.48` | `74.0%` | `0.0 ms/t` | `3.8 ms/t` | *(OS page cache)* | `2.90 GiB` |
| **131,072** | **on** | 128 | 1 | **`258.9`** | **`15.26`** (`+5.4%`) | `74.2%` | **`0.0 ms/t`** | `3.7 ms/t` | **`98.76%`** (`2,073,240/2,099,216`; `18,020` reads / `75.0 MB` / `284.3 ms`) | `2.89 GiB` |
| **261,888** | off | 128 | 1 | `193.9` | `9.64` | `68.2%` | `0.0 ms/t` | `5.0 ms/t` | *(OS page cache)* | `2.81 GiB` |
| **261,888** | **on** | 128 | 1 | `191.5` | **`12.73`** (**`+32.1%`**!) | `68.2%` | **`0.0 ms/t`** | `5.1 ms/t` | **`99.38%`** (`4,166,280/4,192,256`; `18,020` reads / `75.0 MB` / `283.9 ms`) | `2.61 GiB` |

#### B. Real End-to-End Agentic Coding & 250K Retrieval (`logs/coding-timings.txt`, `HF Discussion #1`)
- **Real Codex CLI task** (Python stdlib JSONL log analyzer `logscope.py` + `README.md` + `test_logscope.py`, `temp=0.7, top_p=0.95, top_k=40, seed=42`):
  - **Elapsed:** `281.5 s` across 6 API turns (`6,419` generated tokens, peak context `17,015`, prefix reuse `95–99%` on turns 2–6).
  - **Throughput:** **`27.11 tok/s`** token-weighted decode (peak `27.7 tok/s`), **`253.35 tok/s`** new-token prefill.
  - **Speculative acceptance:** **`88.3%`** (`4,451` accepted of `5,041` drafted with Dec 7 `MTP-Q4_K`, `--window 4`). Earlier greedy `IQ4_XS` run without these tuning levers took `579 s` (`14.71 tok/s`); earlier aggressive `poly.11` memory config hit **`30.03 tok/s`** (`240.9 s`).
  - **Quality:** **`8/8`** independent grader checks PASS + **`20/20`** unit tests PASS; min `MemAvailable = 4.24 GiB`.
- **250K Needle-in-a-Haystack Retrieval:**
  - `250,149` API input tokens (3 synthetic identifiers at `5% / 50% / 95%`), `44` output tokens, `1,290.1 s` total, `194.6 tok/s` prefill, `10.0 tok/s` decode, `MTP 32/33`, **`3/3` exact JSON PASS**, zero GPU resets/OOM.
  - **Honest Memory Gate FAIL:** `MemAvailable` dipped to **`1.37 GiB`** (`< 2.0 GiB` gate; swap down to `8 KiB`) while a concurrent desktop agent ran — demonstrating why Harmony's hard `2.0 GiB` guard (`#208`) is essential!
- **Negative Screening Result (Critical!):** **External `DFlash2` lost to the Dec 7 `MTP` (`--window 4`)** in AMD 780M screening (and note `docs/RADEON_780M.md` §6 also found `--spec 2` beat `--spec 4` and `--spec 6` on `Qwen3.8-Flash-Next`: `15.65` vs `14.18` vs `11.16 tok/s` when expert fan-out bites!).

---

## 3. Deep Technical Mechanisms Behind `#590` (Verified Directly in `PolyStrata` MIT Source)

### 3.1 `--ple-direct` + `~100 MB` Row Cache + `STRATA_QWEN4_PLE_AHEAD` (`engine/src/poly/qwen4.hpp`)
- **Problem on Unified Memory:** `Qwen4-35B-A3B`'s `PLE` (Engram) n-gram table is `11.52 GB` (`IQ4_NL`) to `40.96 GB` (`BF16`). When `mmap`'d on a tight UMA host, reading PLE rows during `32K–256K` prompts floods the OS page cache, silently evicting hot MoE expert pages and spiking decode variance (`14.25–19.35 tok/s` erratic swings at 32K!).
- **Solution (`qwen4.hpp:L6-8, L302-312, L389-400`):**
  1. Open the PLE file with **unbuffered direct I/O** (`O_DIRECT`) + an explicit **`~100 MB` user-space row cache** (so OS page cache footprint = **`0 B`**).
  2. **Extreme Zipf Locality Proven by `#590`:** Even at **`261,888` tokens** (`4,192,256` n-gram row lookups!), **only `18,020` distinct SSD reads (`75.0 MB` total)** miss the `~100 MB` row cache (**`99.38%` hit rate**!). Notice `128K` and `256K` both issued the *exact* same `18,020` SSD reads — the working vocabulary of 2/3-gram hashes saturates completely!
  3. **Speculative PLE Read-Ahead (`ple_read_ahead()` & `ple_prompt_issue()`):**
     - *Decode/verify:* While MTP/DFlash2 drafts the next verify window (`kPleAhead = 8`), an I/O thread pool (`STRATA_IO_THREADS`) asynchronously prefetches the verify tokens' PLE rows into the row cache so `prepare_ple()` hits RAM before `blk.0` even starts!
     - *Prefill:* Issues PLE reads in `1,024`-token chunks up to `4,096` tokens ahead of the active prefill batch (`+4.6%` prefill & `+3.8%` decode bit-exact on RTX 4060 Laptop!).

### 3.2 Expert Deferral (`--defer-rank 4`, `engine/src/poly/engine.hpp:L171-174, L1509-1513`)
- **Exact mechanism (read verbatim from MIT `engine.hpp`):**
  - During MoE routing at layer `L` (`decode`/`verify`, never on the final layer `blk.39`), experts are sorted by router probability (`rank 0` highest → `rank 7` lowest).
  - Any **missed** (non-VRAM) expert whose minimum rank across the active verify batch is `>= defer_rank` (`4`) is dispatched asynchronously to the CPU thread pool using ping-pong pinned buffers (`h_x_def_[2]`, `h_cpu_def_[2]`).
  - The accelerator **does NOT stall** waiting for ranks `4..7`; it immediately continues through layer `L`'s remaining work and layer `L+1`'s attention/GDN, then **merges the deferred CPU residual at the next MoE step**!
- **Why it crushed `#590`:** Even at `68.2%` VRAM hit rate (`31.8%` misses at 256K!), logged `CPU experts` blocking wait fell to **`0.0 ms/token`**!
- **Accuracy Accounting (Critical!):** `engine.hpp:L174` explicitly warns `-1: off, byte-identical` — deferring ranks `4..7` by one token-mixer block is **slightly lossy** (though far gentler than `--tail-skip 4`, which drops them completely, because all 8 experts' norms/directions still enter the residual stream 1 sub-layer later!).

### 3.3 `BasinKV` + `Q4_0` KV (`576 B/row`) + Tiled `32×64` QSA Indexer (`docs/BASINKV.md`, `qwen4.hpp`)
- **`--kv q4_0`:** `576 B/row` (`288 B` K + `288 B` V per QSA layer × `10` QSA layers = `5.76 KB/tok`). At `256K`, full KV is only **`1.44 GiB`** (vs `5.5 GiB` FP16) — and `#590` verified **`3/3` exact retrieval at `250,149` tokens**!
- **`BasinKV` (`docs/BASINKV.md`):**
  - Fixed contiguous **zero-hole** hot slab (`W = 2,048` tokens, `B = 16` tokens/block = `4` sink + `112` dynamic sparse + `12` local ring + open tail) → existing attention kernels run unmodified without masks!
  - Cold blocks live in compressed host RAM (`int8` or **`wht_int4`** = randomized Walsh-Hadamard + symmetric INT4, `2×` smaller!).
  - Compact block index selects up to `--basinkv-cap 8` cold blocks/head/step using **1-hop successor co-fetch** (`score'[b+1] = max(score[b+1], nextafter(score[b], -inf))`), supporting 3 indexers: `quest` (INT8 shrunk-box `alpha=0.25` for partial-RoPE `d=256`), `sphere` (WHT-INT4 centroid + `(r_rope, r_nope)` radii), or **`--basinkv-qsa` (reusing Qwen4's own trained QSA indexer!)**.
  - **Measured proof (`docs/BASINKV.md` & `qwen4.md`):** On RTX 4090 D (`UD-IQ2_XS`), `sphere + wht_int4` used **`41.6–84.1 MiB` GPU / `1.32 GiB` host RAM at `256K`** with **`128.44 tok/s`** decode and **100% NIAH (`8K–256K`)**! On RX 9070 XT 16 GB (`UD-IQ4_XS`), **`8/8` exact NIAH `8K–505K`** at **`83.2 tok/s`** decode and flat **`13.69–14.28 GB`** VRAM!
- **Tiled QSA Indexer (`STRATA_QSA_TILED`):** Scores `32` prompt queries × `64` pooled 4-token blocks in shared SRAM with coalesced top-512 block selection — bit-identical (`qsa_score_bits`, `qsa_topk_bits`), slashing 158K prefill indexer time **`104.3 s → 30.4 s` (`3.43×`)** on RX 5700 XT (`+27.4%` E2E prefill) and `42.7 → 18.1 s` on RTX 4060 (`+20.6%` E2E).

### 3.4 All 18 `STRATA_*` Kernel Switches Used in `#590` (`engine/src/core/arch_defaults.cpp`)
Decoded verbatim from MIT source (`arch_defaults.cpp:L68-90` & `docs/RADEON_780M.md`), all **bit-exact**:
- **GDN Prefill & Decode (`STRATA_GDN_HEAD`, `GDN_PP=2`, `GDN_CONVL2`, `GDN_NOY`, `GDN_SPLIT`, `GDN_PAIR`):** Walk **2 state columns per lane/wave** sharing `q`/`k` loads (`GDN_PAIR`: `769 → 386 ms` = **`2.0×`** on 6K prefill!), fuse `conv1d + q/k L2 norm` (`GDN_CONVL2`), omit dead FP32 store of intermediate norm (`GDN_NOY`), split GDN decode over 4 blocks/head (`GDN_SPLIT`).
- **Producer-Side Fusion (`STRATA_QFUSE`, `STRATA_LFUSE`, `STRATA_CVEC_FUSE`, `STRATA_TSUM`):** RMSNorm / SwiGLU / Attention-Gate / Hyper-Connection producers write **`Q8_1` activation images directly**, eliminating redundant FP32 round-trips & re-quantization passes; butterfly warp sums (`TSUM`); fewer launches around shared expert & KV append (`LFUSE`).
- **Batched PLE & Shared Stream (`STRATA_PLE_BATCH`, `STRATA_SH_STREAM`):** Batch all `m` verify-window tokens' `ple_key`/`ple_value` GEMMs into one call (`PLE_BATCH`); run shared expert on an overlapping stream (`SH_STREAM`: `+1.8%` to `+6.7%` on Linux, though note Windows gfx1151 *regressed* `−6.9%` due to stream contention — always A/B on target OS!).
- **Decode Layouts & Speculative Draft Heads (`STRATA_Q8_PACKED`, `Q6_PACKED`, `MMVF_ROWS`, `ATTN_LANECELL`, `EXPERT_V2`, `draft_vocab.bin` + `--draft-head-q4` / `STRATA_QWEN4_DRAFT_HEAD2=1`):** Curated `106,299`-token EN+CJK draft vocab (retaining all `55,328` Han tokens in `99K–151K+` + control tokens `>= 248000`) + planar `Q4_0` (`116.8 MiB`) cuts DFlash2 round time **`−17–19%`** (`+4.0–6.0%` E2E, `256/256` bit-exact!), while `STRATA_QWEN4_DRAFT_HEAD2=1` keeps a `152 MiB` 2-bit copy of all `248,320` rows + exact top-k rescore.

---

## 4. Concrete Clean-Room Extrapolations for Harmony on Redmagic 11 Pro (`SM8850`)

Mapping every `#590` lesson onto Harmony's exact hardware constraints (`8 MiB` VTCM, `62.5 GB/s` `dma40`, `75.4 GB/s` 32b `uDMA`, `18 MB` Adreno `840v2` HPM, `24 MB` Oryon L2, `3.55 GB/s` UFS 4.1, `~9.5–10.5 GiB` usable post-trim RAM, `40.96 GB` exact BF16 Engram, `V3_bal_11g` / `V35_zipf_12g` / `V3_iq_13g` / `V3_max_17g`, `arm11_vision.so`):

### 4.1 `GO` — Immediate High-Leverage Clean-Room Wins (100% Lossless)

1. **User-Space Bounded `PLE` (Engram) Row Cache (`64 MiB`) + Async `ple_read_ahead` (`GO — P0`):**
   - **Why Harmony gets an even bigger win than `#590`:** Harmony serves the **full `40.96 GB` exact BF16 Engram** from UFS 4.1 via `O_DIRECT` (`0.12 ms/tok` at QD16). Today every token issues `16` UFS page reads with zero cross-token deduplication across prefill chunks or repeated decode n-grams.
   - **Exact sizing math:** Each `Qwen4` BF16 Engram head row is `512 B` (`256` BF16 values) inside a `4 KiB` UFS page. A **`64 MiB` user-space hash/S3-FIFO row cache** in Oryon host RAM (allocated *only* from non-`dma40` headroom, leaving `0 B` in Android OS page cache!) holds **`~131,072` individual `512 B` BF16 rows** (or `16,384` raw `4 KiB` pages — already matching `#590`'s `16.6K–18.0K` unique working set across **32K–256K** tokens!).
   - **Expected gain:** **`95–99%` UFS read elimination** during `pp128`/`pp512`/long-context prefill and multi-turn decode (`0.12 ms/tok → ~0.005 ms/tok` mean PLE latency, **`>20×` lower UFS thermal/battery draw**), plus **zero-stall verify PLE** by issuing `kPleAhead = 8` reads on Oryon cores `[0,1]` *while* Hexagon/MTP/DFlash2 drafts!
   - **Rule #1 Guardrail:** Size cache dynamically (`0 MiB` if `MemAvailable` tight, `32–64 MiB` default) so it **never** shrinks `dma40` MoE slots (avoiding `#590`'s 8K regression!).

2. **GDN Dual-Column State Walk (`GDN_PAIR`) + Fused `conv1d + q/k L2` (`GDN_CONVL2`, `GDN_NOY`) + Producer-Written `Q8` (`QFUSE`) + `PLE_BATCH` (`GO — P0`):**
   - Directly complements [`SM8850_TRI_ENGINE_ASM_DEC2026.md`](SM8850_TRI_ENGINE_ASM_DEC2026.md) (`#207`):
     - In `dsp/deltanet_hmx.c`, pairing `2` state columns per HVX worker amortizes `q`/`k` VTCM loads by `2×` (matching `#590`'s **`769 → 386 ms` bit-exact `2.0×` speedup** on GDN prefill!) while `GDN_CONVL2` + `GDN_NOY` eliminates an entire VTCM/DDR pass over `q/k` norms.
     - Have RMSNorm, Hyper-Connection read, SwiGLU, and Attention-Gate write **`Q8` + `g64` scales directly into VTCM** (`QFUSE`), eliminating redundant `q4_quantize_q8` passes on `qsa` (`5×`), `gdn` (`4×`), and `shared` (`3×`).
     - Batch `ple_key`/`ple_value` projections across all `m` verify tokens (`PLE_BATCH`) in one `Deep-HMX 64C` / HVX tiled call instead of `m` scalar/vector calls.

3. **Harmony v4 Long-Context Architecture: `Q4_0` KV (`576 B/row`) + `BasinKV-QSA` in Adreno `18 MB` HPM / VTCM + Tiled `32×64` QSA Indexer (`GO — P1`):**
   - Look at the astonishing SRAM fit on `SM8850`:
     - **`2,048`-token `BasinKV-QSA` hot slab (`Q4_0` KV, `576 B/row/layer`) × `10` QSA layers = `11.80 MB` TOTAL!** That fits **`100%` inside Adreno `840v2`'s `18 MB` HPM SRAM** (and a single layer's `1.18 MB` fits inside `15%` of Hexagon's `8 MiB` VTCM!), leaving `> 9.0 GiB` of LPDDR5X untouched for MoE experts even at **`128K–256K` context**!
     - Cold KV history (`128K` = `720 MiB`, `256K` = `1.44 GiB` in `Q4_0` / `WHT-INT4`) lives in compressed host RAM or paged UFS 4.1 (`8` blocks × `16` rows × `576 B` = **`73.7 KB/step`** prefetch = `0.02 ms` on UFS 4.1!), indexed natively by **Qwen4's own QSA indexer (`--basinkv-qsa`)** + `1`-hop successor co-fetch!
     - Tiling the QSA indexer (`32` queries × `64` blocks in VTCM, `STRATA_QSA_TILED`) prevents quadratic indexer blow-up past `2K` context (`3.43×` speedup proven in `docs/models/qwen4.md`!).
   - **Rule #2 Hardware Check:** For short contexts (`<= 4K`, `19.7 MB` total QSA KV), keep `BasinKV` OFF (linear contiguous KV is bit-exact and faster); engage `BasinKV-QSA` automatically past `8K–16K`!

4. **Static Zipf Expert Pinning (`--expert-swaps 0` option) + Double-Buffered Prefill Expert Staging (`--stage-ring 1 --stage-next 1`) (`GO — P1`):**
   - `#590` proves static Zipf placement (`--expert-swaps 0`) delivers rock-steady `79–89%` hit rates with zero thrash when hot-set fits `~70%` of experts — directly testable against Harmony's dynamic cache on `V35_zipf_12g` (`92.2%` Zipf) and `V3_iq_13g`!
   - During `pp128`/`pp512` prefill on partially-offloaded packs (`V3_iq_13g` / `V3_max_17g`), split `UFS_TO_T2` staging into a 2-layer ping-pong ring so layer `L+1` cold experts stream from UFS 4.1 (`3.55 GB/s`) while layer `L` runs on `Deep-HMX 64C` (`+17.8%` proven in `docs/models/qwen4.md`!).

5. **Confirm `--spec auto --hybrid-spec` Switching Between `MTP` (`k=2..3`) and `DFlash2` (`GO — P0 Validation`):**
   - `#590` provides independent real-world confirmation of our [`BEYOND_DDR_DECODING_DEC2026.md`](BEYOND_DDR_DECODING_DEC2026.md) math: on `60–80 GB/s` UMA with partial expert offloading, **`MTP` (`--window 4`, `88.3%` acceptance) beats `DFlash2`** because `m=8` verify multiplies cold-tier misses (`u(8) ≈ 30–38` vs `u(4) ≈ 18–22`). Therefore Harmony **MUST** keep `MTP` (`k=2..3`) as the active fallback on partially-offloaded `V3_iq_13g`/`V3_max_17g` and prose, reserving `DFlash2` for zero-miss `V3_res_9g`/`V3_bal_11g` + high-`AL` code/math!

### 4.2 `TEST-CEILING-FIRST` — Must Pass Real-Data Gate Before Implementation

1. **Opt-In Cross-Layer Expert Deferral (`--defer-rank 4`) for `V3_iq_13g` / `V3_max_17g` (`TEST-CEILING-FIRST` — Lossy!):**
   - **Why test:** Could hide virtually 100% of remaining Tier-2 NEON / UFS miss stalls for ranks `4..7` on `V3_iq_13g` (`KLD 0.111`) and `V3_max_17g` (`KLD 0.054`), mirroring `#590`'s `0.0–0.2 ms/tok` CPU expert wait.
   - **Mandatory Rule #1 Gate:** Simulate 1-sublayer deferral of ranks `4..7` on `Qwen4-35B-A3B`'s `4`-stream Hyper-Connections (`hc_count=4`) in Python (`host-ref` / PyTorch) on `64` real coding/chat prompts FIRST and measure exact **KLD delta** and **HumanEval/MBPP pass delta**. Only wire into `dsp/moe_fused.c` (strictly opt-in, default OFF!) if `ΔKLD <= +0.015` AND live `V3_iq_13g`/`V3_max_17g` miss time actually exceeds `15%` of step time (zero benefit on 100%-resident `V3_res_9g`!).

2. **2-Bit Full-Vocab (`128 MB`) vs Curated `106K` `Q4_0` (`116.8 MiB`) Draft Head Upgrade (`TEST-CEILING-FIRST`):**
   - Harmony's existing `64.07 MB` 1-bit FWHT `W1_SIGN` (`+1.08 MB` `K=512` exact rerank) is **half the bandwidth** of `PolyStrata`'s `116.8 MiB` (`Q4_0`) / `152 MiB` (`2-bit`) draft heads while retaining full `248,320`-token coverage (no CJK truncation!).
   - **Rule #1 Gate:** Check live `arm10` (`#271`) acceptance rate of `W1_SIGN` `K=512` vs exact full `lm_head` across EN, code, and CJK. Only test a `2-bit` full-vocab shortlist (`128 MB`) if `W1_SIGN` loses **`> 3%`** acceptance rate!

3. **27L ViT Vision (`qwen4_vision_q8.q4v`) Interaction Check:**
   - `#590` did not test vision (`strata-poly` uses `902.8 MB` `mmproj-BF16.gguf` on GPU at `>= 15.5 GB` VRAM and CPU below). Harmony's `arm11_vision.so` (`qwen4_vision_q8.q4v` on Oryon `6T` / Adreno `840v2` OpenCL) is already far leaner (`~450 MB` Q8, zero RAM overhead on text-only). **Cross-check:** Ensure vision encoding releases its transient buffers before `BasinKV` / `PLE` row-cache allocation so `MemAvailable >= 2.0 GiB` holds on multimodal prompts too!

### 4.3 `NO-GO` — Explicitly Rejected for Harmony `SM8850`

| Rejected Idea from `PolyStrata` | Why `NO-GO` on Redmagic 11 Pro (`SM8850`) |
| :--- | :--- |
| **`--tail-skip 4` / `--route-top` / `--skip-weight` (hard expert dropping)** | Permanently drops low-rank experts; unnecessary when `FNT-i8` `V3_res_9g`/`V35_zipf_12g` achieves `92–100%` RAM fit without corrupting target routing. |
| **`--cold-q2-lut` runtime cold-expert requantization** | Superseded by Harmony's offline `BlockLDLQ` + Viterbi **`FNT-i8` `TRELLIS32`** (`V35_zipf_12g` / `V3_bal_11g`, `0` runtime requant overhead, superior KLD). |
| **OS `mmap` for `40.96 GB` BF16 Engram (`--ple-direct` OFF)** | `#590` proves OS page-cache thrashing cuts 32K–256K UMA decode by `28–32%` even on a *smaller* `11.52 GB` `IQ4_NL` PLE shard; on Android 16 (`16 GB` RAM + `lmkd`), `mmap`'ing a `40.96 GB` table causes catastrophic OOM kills. Keep `O_DIRECT` + add the bounded `64 MiB` user-space row cache! |
| **Naive `--draft-vocab 65536` prefix truncation** | `docs/models/qwen4.md` proved naive `65K` prefix collapses Chinese MTP acceptance to `25.9%` (`249.1 → 183.4 tok/s`) because Qwen4's `55,328` Han tokens sit in `99K–151K+`. Never truncate by raw prefix! |
| **`STRATA_SH_STREAM=1` blind multi-stream fork on shared DDR** | `arch_defaults.cpp:L91-97` caught a **`−6.9%` regression** on Windows Strix Halo UMA (`48.3 → 43.6 tok/s`) from shared-bus contention — exactly matching `SM8850`'s `70.2 GB/s` concurrent NoC cap (`#25/#147`). Always keep shared expert inside the cDSP `uDMA` schedule unless measured A/B positive! |

---

## 5. Verified Canonical Source Index (2026-12-09)

- **PolyStrata Issue `#590`:** https://github.com/simplexai-labs/PolyStrata/issues/590
- **PolyStrata Merged Benchmark `PR #593` (`3649b66f...`):** https://github.com/simplexai-labs/PolyStrata/pull/593
- **PolyStrata Community Report Dir:** https://github.com/simplexai-labs/PolyStrata/tree/main/docs/bench-results/2026-12-08-community-radeon-780m
- **Bartowski HF Discussion `#1` (`gbugrov10`):** https://huggingface.co/bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-GGUF/discussions/1
- **Unsloth Pinned Dec 7 MTP Draft:** https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf
- **PolyStrata Docs & MIT Source:**
  - https://github.com/simplexai-labs/PolyStrata/blob/main/LICENSE
  - https://github.com/simplexai-labs/PolyStrata/blob/main/docs/models/qwen4.md
  - https://github.com/simplexai-labs/PolyStrata/blob/main/docs/RADEON_780M.md
  - https://github.com/simplexai-labs/PolyStrata/blob/main/docs/BASINKV.md
  - https://github.com/simplexai-labs/PolyStrata/blob/main/engine/src/poly/engine.hpp
  - https://github.com/simplexai-labs/PolyStrata/blob/main/engine/src/poly/qwen4.hpp
  - https://github.com/simplexai-labs/PolyStrata/blob/main/engine/src/core/arch_defaults.cpp
- **Other 6 Audited Target Links (Licenses Verified Live):**
  - https://github.com/latrixlabs/flash-hadamard (`Apache-2.0`)
  - https://github.com/Morrowmake/fitq (`Apache-2.0`)
  - https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-2.0bpw (`Apache-2.0`)
  - https://github.com/catonooka/nefon (`MIT`)
  - https://github.com/Anemll/Anemll (`MIT` in `pyproject.toml`; no root `LICENSE` file)
  - https://github.com/Anemll/anemll-forge/tree/continous-batching (`MIT`)
