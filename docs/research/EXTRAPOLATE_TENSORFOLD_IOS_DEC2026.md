# Primary-Source Audit & Harmony `SM8850` Extrapolation — `BobClawblaw/tensorfold-qwen4-ios`

- **Audit Date:** `2026-12-09` (pushed `2026-12-09T19:34:42Z`)
- **Primary Sources:**
  - `https://github.com/BobClawblaw/tensorfold-qwen4-ios` (`main`, `LICENSE`: **`MIT`**)
  - Engine reference: `https://github.com/BobClawblaw/TensorFold/tree/feat/qwen4-ios-metal4` (`c1cf22e70c`, **`Apache-2.0`**, pushed `2026-12-09T19:52:07Z`)
  - Weights reference: `https://huggingface.co/BobClawblaw/Qwen4-35B-A3B-Abliterated-v1-EXL3-2p5bpw-iOS` (`31.66 GiB`, 57 files)

## 1. Verified Hardware Numbers (Standalone, Zero Server Offload, `ctx=2048`)
Pack: `31.66 GiB` (`1.25 GiB` MLX `Q4 g64` + BF16 text backbone, `0.95 GiB` BF16 `embed_tokens` @ `0 GiB` RAM via `pread()`, `19.07 GiB` FP8 E4M3 PLE @ `0 GiB` RAM via `pread()`, `9.53 GiB` EXL3 `2.5 bpw` `mul1` routed experts, `0.83 GiB` BF16 vision tower block-streamed via `~61 MiB` double buffer, `~0.40–0.55 GiB` KV/GDN scratch).

| Device | RAM Ceiling | Workload | Before (Scalar) | After (Metal 4 NAX `c1cf22e70c`) | Speedup | Telemetry |
|---|---:|---|---|---|---|---|
| **M5 iPad Pro 13"** (`applegpu_g17g`) | `4.99 GiB` | Text `189p / 260g` | `7.4 pp / 4.9 tg` | **`72.1 pp / 21.3 tg`** | **`9.7× / 4.3×`** | `83.1%` hit (`2,475` slots), `4.04 GiB` Metal |
| **M5 iPad Pro 13"** | `4.99 GiB` | Photo `139p / 38g` | `7.4 pp / 4.8 tg` | **`76.0 pp / 18.7 tg`** | **`10.3× / 3.9×`** | `63.7%` hit (LRU stayed warm!), `4.05 GiB` Metal |
| **iPhone 17 Pro Max** (`applegpu_g18p`) | `3.29 GiB` | Text `189p / 115g` | — | **`44.6 pp / 13.3 tg`** | — | `924` slots, `2.59 GiB` Metal |
| **iPhone 17 Pro Max** | `3.29 GiB` | Text `27p / 442g` | — | **`28.2 pp / 12.7 tg`** | — | `924/924` warm, `2.60 GiB` Metal |
| **iPhone 17 Pro Max** | `3.29 GiB` | Photo multimodal | — | **`52.2 pp / 12.0 tg`** | — | `2.61 GiB` Metal (`3.29 GiB` ceiling) |

## 2. Five Core Innovations & Concrete Clean-Room Extrapolations for Harmony (`SM8850`)

1. **`P0 GO` — Shrink Resident Text Backbone (`3.99 GB → ~1.5–1.8 GiB`) + Reclaim `+2.2–2.5 GiB` for Hot `dma40` MoE Experts:**
   - Harmony's `W4_max_v2` base currently pins **`3.99 GB`** of all-`Q8` dense backbone + `0.95 GiB` `embed_tokens`. TensorFold trims the backbone to **`1.25 GiB`** (`Q4 g64`) and keeps `embed_tokens` at `0 GiB` RAM via Zero-VA `pread()`.
   - Combined with `Mia-AiLab/EXL3-2.0bpw` (`#276`) quality findings, keep `HC=8b` (`353 MB`), move `GDN/QSA/shared/PLE-proj/indexer/lm_head` to `W6`/`Q4_g64`, and quantize `embed_tokens` to `int8row` (`-507 MB`) or async-overlap its `4 KiB` `O_DIRECT` `pread()` alongside our Engram `O_DIRECT` `QD16` batch (`-973 MiB`, hiding the `7.7 µs` UFS latency that slowed `BigMoeOnEdge-Snap`'s synchronous CPU `RowStream` by `-16%`).
   - **Impact:** Expands our hot `dma40` expert pool from `7.1–9.5 GiB` to **`9.3–11.8 GiB`**, enabling **100% RAM-resident `V4_fitq_ram10g` (`9.17 GiB`)** and **`V4_fitq_11g_asym` (`10.48 GiB`)**, and fitting `~92–100%` of `V35_zipf_12g`'s `10.25 GB` experts with near-zero UFS misses!
2. **`P0 GO` — Direct Tensor-Core (`HMX 27.41 TFLOPS`) Tiled Trellis Prefill (`p32`/`p64`/`p128`) + Fused `gate+up`:**
   - Switching from scalar dequant GEMM to coalesced direct tensor-core tiled trellis prefill (`p32`/`p64`) + fused `gate+up` drove TensorFold's **`9.7×`–`10.3×` prefill leap** (`7.4 → 72.1–76.0 tok/s`).
   - Maps directly onto Hexagon v81's `27.41 TFLOPS` FP16/INT8 HMX: unpack each `FNT-i8` (or `FITQ` v4) tile directly into a `32×32` VTCM HMX staging tile once for all `p=64..512` routed tokens (`expert-major` loop from `#279`) with fused `gate+up`.
3. **`P0 GO` — Block-Streamed 27L ViT (`~61 MiB` Double Buffer) + Photo Vision Token Presets (`64t / 128t / 192t / 256t`):**
   - Harmony's `src/vision_enc.c` (`#266`) already frees `.q4v` weights after each image turn (`MADV_DONTNEED` + `munmap`). Adding a fixed `~61 MiB` ping-pong block staging buffer (`~30.5 MiB`/block across 27 layers) guarantees **zero `dma40` MoE expert cache eviction** on multimodal turns (just like M5 iPad Pro keeping `2,475/2,475` warm!).
   - Expose **`64t / 128t / 192t / 256t`** presets (mapping straight onto existing `--vision-max-pixels`) in the embedded `:8080` mobile web UI for `2–4×` faster photo TTFT.
4. **`P1 TEST-CEILING-FIRST` — `6–8` Worker Parallel Cold-Miss `O_DIRECT` `pread()` Pool + Optional `FP8 E4M3` Engram (`19.07 GiB`):**
   - TensorFold's 6-worker concurrent NVMe `pread()` saturates mobile flash queue depth (`83.1%` hit, `21.3 tg` / `72.1 pp`). Verify Harmony's cold-miss reader hits full `3,551.4 MB/s` (`QD8`).
   - Optional `FP8 E4M3` Engram (`19.07 GiB` vs `40.96 GB` BF16, saving `~21.9 GB` storage) only as an opt-in low-storage profile after verifying `ΔKLD <= +0.002` — keep exact BF16 default for intelligence leadership.
5. **`P1 GO` (UX) — Incremental `<tool_call>` Loop Inside Live KV Cache + Budget-Aware Auto-Pool Sizing (`MemAvailable`) + On-Demand Cache Suspend on `LOW_MEMORY`.**
6. **`NO-GO` — `mmap`-Backed `20 GiB` Virtual Address Space & Runtime `EXL3 mul1` on Hexagon HVX:**
   - Harmony already uses Zero-VA `O_DIRECT` `pread()` (`0` VA bloat). Keep zero-LUT `FNT-i8` / `FITQ SyAv` (`6–9` HVX ops/128w) instead of runtime `EXL3` FP16 decode (`~22` HVX ops/128w, `#276`).
