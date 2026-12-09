# Primary-Source Audit & Harmony `SM8850` Extrapolation — 5 Additional Edge `Qwen4-35B-A3B` Links

- **Audit Date:** `2026-12-09`
- **All-5 License Matrix:**
  | Source | License | Pushed / Updated | Policy |
  |---|---|---|---|
  | `ThinkOffApp/tensorfold-iphone` (iOS app/UI/voice, 85★) | **`AGPL-3.0`** | `2026-12-09T15:54Z` | **⚠️ EXCLUDED — DO NOT copy any app code** (high-level UX ideas only) |
  | `ThinkOffApp/TensorFold` (`phone-preview/docs/ios-phone.md`) | **`Apache-2.0`** | `2026-12-09` | Clean-room / attribution safe |
  | `apirathaiya/aiistream-q4` (10★) | **`Apache-2.0`** | `2026-12-08T07:53Z` | Clean-room / attribution safe |
  | `Corvelis/Qwen4-iPhone` (6★) | **`Apache-2.0`** (`llama.cpp` `MIT`) | `2026-12-06T08:17Z` | Clean-room / attribution safe |
  | `hf.co/litert-community/Qwen4-35B-A3B` (`20,362` dl) | **`Apache-2.0`** | `2026-12-06T20:41Z` | Reference baseline (desktop/laptop 24–36 GB RAM tier) |

## 1. Key Primary-Source Verified Numbers
- **`ThinkOffApp/TensorFold` (`phone-preview`, iPhone 16 Pro Max 8 GB, `RadixArk/Qwen4-35B-A3B-NVFP4` `46.9 GB`, `1,536 MB` expert cache, `~4.3 GiB` peak RAM):**
  - Decode: **`5.9–6.1 tok/s`** short cool replies (`4.2–5.8 tok/s` sustained spoken chat); cold model load **`13.1s → 4.5–4.8s` (`2.9×`)** with pre-baked `tf-resident-q8.bin` (`2.3 GB`).
  - **Whole-Prompt Layer-Major Prefill (`TF_QWEN4_PREFILL_LAYER_MAJOR=1`):** Runs each layer **once over the entire prompt** (blocks up to `512` tok) instead of `16`-tok windows — deduplicating flash reads token-for-token losslessly: `163`-tok prompt jumped **`6.7 → 11.9 tok/s` (`+77.6%`)** while slashing flash reads **`24.1 GB → 8.3 GB` (`147.7 → 51.0 MB/tok`, `−65.6%`!)**.
  - **`TF_QWEN4_PREFILL_WARM_ROWS=1`:** After layer-major prefill finishes, warms the trailing prompt token's routed experts in every layer so the first generated token hits RAM immediately.
  - Decode switches: `TF_QWEN4_EXPERT_FORECAST=2` (next-layer read-ahead capped at `<=2` predicted experts, explicitly **OFF** during layer-major prefill), `TF_QWEN4_GPU_WARM=1`, `TF_QWEN4_PREFILL_STATS=1`.
- **`apirathaiya/aiistream-q4` (MacBook Air M5 16 GB, `<8 GB` model RAM, `mlx-community` 4-bit `~32 GB`):**
  - Decode: **`22.7 tok/s` peak**, **`15.7–16.9 tok/s` sustained** (3 min thermal-limited), **`+94.5%` vs plain on-demand streaming** (`14.1` vs `7.2 tok/s`, 6/6 prompts faster even w/ `5.3 GB` swap!).
  - Long-prompt prefill: **layer-pipelined bulk sequential reads** (reads layer `L+1`'s experts in large pieces while layer `L` computes) cut TTFT **`−34% to −43%`** (`4,096` tok: `16.7 → 10.1 s` = **`405 tok/s`!**).
  - Exactness bar: **byte-identical SHA-256 of all ~250K log-probabilities** at every step (greedy & seeded, prompts `7..2,874` tok), zero routing changes, zero training, `−20%` GPU energy/tok.
- **`Corvelis/Qwen4-iPhone`:** Thin Swift/Flutter wrapper over `llama.cpp` `Metal 4.0` (`31–37 GB` Unsloth GGUF + `0.9 GB` `mmproj`, requires paid `increased-memory-limit` entitlement on iPhone 17 Pro, `tokens128K` 8-bit KV, explicit `prepare()` / `release()` session lifecycle).
- **`litert-community/Qwen4-35B-A3B` (Google LiteRT-LM, single `.litertlm` file):** Requires **36 GB Mac / 24 GB RTX VRAM / 32 GB CPU RAM** (`256K` default, `1M` max ctx, `--backend` + `--vision-backend` switches, OpenAI server w/ parallel tool calling) — confirms mobile 16 GB bare-metal execution like Harmony fills a tier official LiteRT-LM does not cover yet.

## 2. Concrete Clean-Room Extrapolations for Harmony (`SM8850`)
1. **`P0 GO` (Highest Immediate Prefill Win — Independently Proven 3×!) — `LAYER_MAJOR` Whole-Prompt Prefill (`blocks <= 512`) + Layer `L+1` Bulk Overlap + `PREFILL_WARM_ROWS=1` (`ThinkOffApp/TensorFold` + `aiistream-q4`):**
   - Harmony's live `arm10` `pp=512 c64` log **just confirmed `46,403.5 MB` UFS read (`47.66 s` in `moe_miss` out of `76.32 s` = `62.5%` of total prefill time!)** because `8 × 64`-tok windows re-read every cold expert `8×`!
   - Changing the host loop to **layer-major order** (run layer `L` across all `512` prompt tokens using our ALREADY-SHIPPED `Q4_STEP_FLAG_LAYER_RANGE`, deduplicating layer `L`'s cold experts so each cold expert is read **EXACTLY ONCE** sequentially from UFS 4.1 while prefetching layer `L+1`'s cold experts concurrently!) cuts `pp=512` UFS read from **`46.4 GB` → `~3.0–8.5 GB` (`−82% to −93%`!)** — slashing `moe_miss` from `47.7 s` → **`~1.0–2.5 s`** and jumping `pp=512` from **`7.0 tok/s` straight into `40–100+ tok/s` token-for-token losslessly** (even higher once paired with `GDN_FAST` + `GDN_PAIR`!).
   - Follow immediately with `PREFILL_WARM_ROWS=1` (pin the final prompt token's 8 routed experts per layer) so token 1 hits RAM (`0` cold spike) + pair with `BigMoeOnEdge-Snap`'s `prefill_cold_admit` so the rest of the hot decode core stays intact!
2. **`P0 GO` — Zero-Copy Direct-Into-Slot Parallel UFS Worker Reads (`aiistream-q4`):**
   - Audit `src/expert_cache.c` so `O_DIRECT` `pread` threads land cold experts straight into the target `dma40` / aligned staging slot (`0` extra `memcpy`, except where `NG-ODIR-DMABUF` requires the Android 16 aligned bounce slice).
3. **`P1 GO` — Full `248,320`-Logit SHA-256 Identity Gate (`verify_identity.py`, `aiistream-q4`):**
   - Add a `--dump-logit-sha` verification flag guaranteeing `LAYER_MAJOR` prefill, `PLE` `64 MiB` cache, and `H=8` eviction remain **bit-for-bit identical** across all `248,320` logits.
4. **`P1 TEST-CEILING-FIRST` — `EXPERT_FORECAST=2` (Decode Only, OFF on Prefill) (`ThinkOffApp/TensorFold`):**
   - Only read ahead top-2 predicted `L+1` cold experts during `T=1` decode (capped strictly at 2 so UFS queue isn't flooded; disabled during `LAYER_MAJOR` prefill). Gate on measured UFS byte inflation `< 10%` and net decode `tok/s` gain.
5. **`P1 GO` (Telemetry & UX) — `--prefill-stats` Breakdown (`unique_experts`, `misses`, `MB/tok`, `dsp_ms`, `ufs_ms`) + `prepare()`/`release()` HTTP Control Endpoint.** (Already beat `tf-resident-q8.bin` cold-load trick via our pre-baked `.q4rm` layout.)
6. **Strict Exclusion:** Copy **zero** code from `ThinkOffApp/tensorfold-iphone` (`AGPL-3.0`).
