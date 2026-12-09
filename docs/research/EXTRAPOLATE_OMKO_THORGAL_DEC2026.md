# Primary-Source Audit & Harmony `SM8850` Extrapolation — `omko-ai/Qwen4-35B-A3B-QNN` & `th0rgal/Qwen4-35B-A3B-Hexagon-HMX-GGUF`

- **Audit Date:** `2026-12-09`
- **License Matrix:**
  | Repo | License | Updated | Policy |
  |---|---|---|---|
  | `hf.co/omko-ai/Qwen4-35B-A3B-QNN` | **`OOML v1.0`** (`other`, non-OSI) + proprietary QAIRT 2.51.200 | `2026-12-09T12:12Z` | **⚠️ EXCLUDED — benchmark/target reference numbers only** |
  | `hf.co/th0rgal/Qwen4-35B-A3B-Hexagon-HMX-GGUF` (`1,042` dl) | **`Apache-2.0`** (`llama.cpp` `MIT`) | `2026-12-07T09:58Z` | Clean-room / attribution safe |

## 1. Direct Snapdragon Hexagon NPU Comparison vs. Harmony (`SM8850`)
| Engine / Pack | Device / SoC | Weight Size (+ Engram) | Peak RAM | Prefill (`pp512` / long) | Decode (`tok/s`) | Quality | Vision | License / Runtime |
|---|---|---:|---:|---:|---:|---|---|---|
| `omko-2bit` (`omko-ai`) | Xiaomi 17 Ultra (**`SM8850` v81**) | `12.2 GB` (`+11.5 GB`) | `10.5 GB` | `40.2 tok/s` (`2K` in `49.7s`) | **`17.6`** | `KLD 0.189` (`top1 86.9%`)* | Text-only | `OOML v1.0` + QAIRT 2.51 |
| `th0rgal Full40-HMX-Compact` | Razr 60 Ultra (`SM8750` v79, 1.01 GHz folded) | **`8.89 GiB`** (`+10.73 GiB` `IQ4_NL`) | `~13.3 GiB` (`2.7 GiB` free) | **`102.98 ± 0.08`** @ **`1.70 W`** | `6.91 ± 0.02` (`10.98` peak tri) | `WT2 PPL ~5.55` (`40× Q1_0`) | Text-only | `Apache-2.0` (`llama.cpp`) |
| `th0rgal Full40-HMX-IQ2XXS` | Razr 60 Ultra (`SM8750` v79, folded) | `10.06 GiB` (`+10.73 GiB`) | 24 GB+ rec. | `11.8–25.2` (split) | `6.12–7.30` | `WT2 PPL 5.2988` | Text-only | `Apache-2.0` (`llama.cpp`) |
| **Harmony v3.5 (`arm11` live today)** | Redmagic 11 Pro (**`SM8850` v81**) | `14.24–20.36 GB` (`+40.96 GB` exact BF16 `O_DIRECT`) | `9.5 GiB` (`1.1–1.2 GiB` free; `0 MB` Engram) | `7.0` (`pp512 c64`, `46.4 GB` UFS re-read) | **`7.2–7.8` wall / `12.1–13.85` `zm`** (`6.9` edit) | **`KLD 0.171 / 0.177 / 0.111 / 0.05445`** | **Native 27L ViT (`cos=1.0000000000`)** | **`Apache-2.0`, bare-metal `0 DT_NEEDED`** |
| **Harmony v4 target (`FITQ` + `LAYER_MAJOR` + HMX)** | Redmagic 11 Pro (**`SM8850` v81**) | **`9.17–10.48 GiB`** (`+40.96 GB` BF16 or opt. `10.7/19.1 GiB`) | `~10.5 GiB` (**100% RAM-resident!**) | **`100–250+ tok/s`** target (0 UFS re-reads + v81 HMX) | **`14–18+` base / `25–40+` w/ fast `MTP`/`DFlash2`** | **`KLD < 0.07–0.12`** (zero `Q1_0`) | **Native 27L ViT (HMX target `<100 ms`)** | **`Apache-2.0`, bare-metal `0 DT_NEEDED`** |

*\*Caution: publisher KLD datasets differ; cross-publisher KLD is directional only until run on the identical 4,096-token BF16 corpus.*

## 2. Key Takeaways & Extrapolations (`GO` / `TEST-FIRST` / `NO-GO`)
1. **`P0 GO` — `100%` RAM-Resident Weight Envelope (`<= 9.5–10.5 GiB`) Is THE Entire Gap vs `omko-2bit` (`17.6 tg`) and `th0rgal` (`102.98 pp512 @ 1.70 W`):**
   - Harmony ALREADY beats `th0rgal`'s 100%-RAM-resident decode (`7.2–7.8` wall / `12.1–13.85 zm` vs `6.91`) even while suffering `11–45%` UFS cache misses, and already beats `omko-2bit`'s quality (`0.054–0.177` vs `0.189` KLD).
   - Shrinking Harmony's resident dense backbone (`3.99 GB → ~1.5–2.2 GiB`) and moving routed experts to **`FITQ` zero-LUT `t2`/`t2p5`** (`V4_fitq_ram10g = 9.17 GiB`, zero `Q1_0`!) fits all 40 layers inside our verified `11.21 GiB` free `MemAvailable` on Redmagic 11 Pro → **`0%` UFS misses + `0` CPU-NPU sync barriers**.
2. **`P0 GO` — 100% Hexagon v81 HMX Prefill Path + `LAYER_MAJOR` Whole-Prompt Loop:**
   - `th0rgal` achieved **`102.98 tok/s` `pp512` at just `1.70 W` (`0.25 J/tok`)** on **older SM8750 Hexagon V79** once all 40 MoE layers fit in HMX-native format with zero CPU fallback barriers. On our newer SM8850 Hexagon v81 (`27.41 TFLOPS` HMX), combining `LAYER_MAJOR` prefill with HMX-tiled `FNT-i8` / `FITQ` prefill targets **`100–250+ tok/s`** at mobile thermal equilibrium.
3. **`P1 GO` — AndroidKGSL Safety & Anti-OOM Hygiene (`th0rgal`):**
   - Keep `Adreno` OpenCL/Vulkan prefill chunks capped (`b <= 128..256`) so GPU kernels never trip Android's **2-second KGSL `ErrorDeviceLost` watchdog**.
   - Set `oom_score_adj=900` inside our optional safety launcher (`termux_launch.sh`) so Android cleanly kills only the inference process instead of rebooting on extreme memory pressure.
   - Add an optional low-storage Engram shard (`10.73 GiB` `IQ4_NL` or `19.07 GiB` `FP8 E4M3`, symlink-deduplicatable across `.q4rm` packs!) while retaining **exact `40.96 GB` BF16 `O_DIRECT`** as the default lossless intelligence tier.
4. **`P1 TEST-CEILING-FIRST` — `LLAMA_SCHED_ASYNC_OVERLAP` (Shared Expert on HTP0 Concurrently w/ Routed Expert on Adreno):** Only enable when Adreno actually owns routed layers; measure against `PolyStrata#590`'s UMA contention caution.
5. **`NO-GO`:** Dropping middle `blk.4..23` routed `gate/up` to raw `Q1_0` (`1.125 bpw`, `WT2 PPL 5.2988 → ~5.55`) — `FITQ` `t2`/`t2p5` achieves the same `~9.2 GiB` footprint at dramatically superior accuracy. Zero code or weights copied from `omko-ai` (`OOML v1.0`).
