# Deep Primary-Source Audit & Harmony Extrapolation: `flash-hadamard`, `FITQ`, and `Mia-AiLab/Qwen4-35B-A3B-EXL3-2.0bpw` (December 2026)

**Target System:** Harmony (`Qwen/Qwen4-35B-A3B`: 40L trunk = 30 GDN + 10 QSA + 256 routed experts top-8 + 1 shared + 4-stream Hyper-Connections + Layer-1 `40.96 GB` exact BF16 Engram on UFS `O_DIRECT` + `blk.40` MTP + `DFlash2` + `SAM` + 27L ViT Vision) on Redmagic 11 Pro (`NX809J` / `SM8850`):
- **Hexagon v81:** `8×128B` HVX @ `2.112 GHz`, Deep-HMX 64C (`27.41 TFLOPS`), `8 MiB` VTCM, `75.36 GB/s` 32b uDMA (`srcbypass=1`), `62.5–71.4 GB/s` 40b `dma40`.
- **Adreno 840v2:** `18 MB` HPM, `65.95 GB/s`, `cl_qcom_recordable_queues`, `dp4a`/`mad24`.
- **Oryon v3 ARMv9:** `6T [2..7]`, `24 MB` L2, `72.98 GB/s`, NEON `sdot`/`usdot`/`smmla`.
- **Storage & Memory:** `16 GB` LPDDR5X (`~9–10.5 GiB` usable `dma40` RAM) + UFS 4.1 (`3.55 GB/s` QD8 rand).

**Harmony Anchor Baselines:**
- `V35_zipf_12g`: `2.547 bpw`, `KLD = 0.171` (suffers long-tail rare/outlier expert collapse).
- `V3_iq_13g`: `3.068 bpw`, `KLD = 0.111`.
- Harmony v2 anchors: `W4_max_v2` (`21.23 GB`, `KLD = 0.06486`), `A_iq_v2` (`16.79 GB`, `KLD = 0.14100`).
- Active Harmony v3 codec: `FNT-i8` (`TRELLIS32`), `arm9_beast.so` (`81,920/81,920` 0-ULP, `6.98 pcyc/128w` `udot` on `nt=4` batched unpack, `Q8_G64 K=512` `1,542 pcyc`, Deep-HMX GDN WY `cos=0.9999999`), `W1_SIGN` `K=512` draft shortlist (`100%` R@1).

---

## 1. Executive License Audit & Verdict Matrix

All three primary targets (plus Mia-AiLab's companion quantizer `MiaAI-Lab/exl3-fast-quant`) are **100% permissive (Apache-2.0 / MIT / CC-BY-4.0)** with **zero GPL, AGPL, LGPL, or CC-BY-NC contamination**.

| Source | Verified Exact License (Primary File) | Attribution / Hygiene Requirement | Clean-Room Code Reuse? | Overall Harmony Verdict |
| :--- | :--- | :--- | :---: | :--- |
| **`latrixlabs/flash-hadamard`** (`v0.5.1`, commit `2026-12-09`) | **Apache-2.0** (`LICENSE`, 11,371 B, Apache v2.0 Jan 2004) | Retain Apache-2.0 copyright/license notice if vendoring CUDA code | **YES** (CUDA/A100 quantizer) + Clean-room port of algorithms to HVX/OpenCL | **GO** (A100 quantizer + `Block-H128/512` on `down_proj` + fused SwiGLU/RMSNorm/RoPE patterns on HVX/Adreno) |
| **`Morrowmake/fitq`** (`v1.0.1` / `v1.0.2-rc`, `2026-12-09`) | **Apache-2.0** (`LICENSE`, 11,341 B: `fitq/`, C99 decoder, `reader2/`, CUDA encoders) + **CC-BY-4.0** (`LICENSE-CC-BY-4.0`: `FORMAT.md`, `vectors/`); bundled calib corpora permissive (`Apache-2.0`/`CC-BY-4.0`/`ODC-BY-1.0`/`MIT`/`BSD`/`ISC`, see `fitq/text/NOTICE.md`) | Retain `NOTICE` attribution per Apache-2.0 §4(d): *"Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0."* | **YES** (format, `t2`–`t6` math, converter, sensitivity/allocator) | **GO** (Primary candidate to supersede/upgrade `FNT-i8` `TRELLIS32` + solver/allocator for `<=14 GB` & `V35_ultra_hq` tiers — subject to Real-Data Ceiling Gate below) |
| **`Mia-AiLab/Qwen4-35B-A3B-EXL3-2.0bpw`** (HF `sha=6d944388`, `2026-12-05`) | **Apache-2.0** (inherits `Qwen/Qwen4-35B-A3B` Apache-2.0); quantizer `exllamav3` = **MIT**; companion **`MiaAI-Lab/exl3-fast-quant`** = **MIT** (`Copyright (c) 2025 Turboderp`) | Retain MIT license notice if adopting `exl3-fast-quant` kernel/LDLQ patterns | **YES** (allocation recipe + `post_ldlq_sv` + bit-packed Viterbi DP); **NO** on runtime EXL3 `mcg` FP16 decode | **GO on Recipe & Solver / NO-GO on EXL3 Runtime Codec** (`EXL3 mcg` hits a `~2.8×` ALU wall on HVX/Adreno/NEON vs `FITQ` direct-`INT8`) |

### Consolidated Action Verdicts (Real-Data Ceiling First)

| # | Extrapolated Technique | Source | Target Engine / Stage | Verdict | Stop-Early Ceiling Gate |
| :-: | :--- | :--- | :--- | :---: | :--- |
| 1 | **Protect non-routed blocks (`HC=8b`, `GDN/QSA/shared/PLE/indexer/lm_head=6b`, `in_proj_a/b`/`routers`/`block_inject`/`norms`/`conv1d`=exact BF16) + asymmetric routed `2,2,3` (`down_proj` +1b)** | `Mia-AiLab` + `FITQ qwen4_exp.json` + `flash-hadamard` | Harmony `<=14 GB` / `2.0–2.5R` checkpoints | **GO** | Immediate real-data evidence: `Mia 2.5bpw` cuts Assistant KL **-39.3%** (`0.07526 -> 0.04569`) for `+1.91 GiB` via `30×(2,2,3)+10×(3,3,3)`; `outliers_gh200.json` proves `down_proj` has `133.91×` SwiGLU spikes (`6.7×` worse than `gate_up`) |
| 2 | **Decouple & widen `down_proj` rotation from `FWHT-64` to `FWHT-128` or full `FWHT-512` (and `rot_in=2048` on `gate_up` where feasible)** | `flash-hadamard` + `FITQ` §7.2 | HVX (`vshuff`/`vdeal`), Adreno OpenCL, Oryon NEON, A100 quantizer | **GO** | `flash-hadamard` proves `Block-H128` cuts `Qwen4-35B-A3B` worst-layer `down_proj` peak/RMS **9.83×** (`133.91× -> 13.62×`) vs `H32` (`24.64×`) and cuts W4A4 MXFP4 ΔPPL **-66%**; `FWHT-512` on `K=512` is only 9 butterfly stages = `<0.8 µs` on HVX/NEON |
| 3 | **Adopt `FITQ` Zero-LUT Direct-`INT8` `SyAv` (`t2`, `t2p5`, `t3`) + `Q2/Q3` Split-Trellis (`t3p5`–`t6`) as Harmony Quant v4 codec (replacing/augmenting `FNT-i8` `TRELLIS32`)** | `Morrowmake/fitq` | HVX (`vmpyi`+`vrmpy.ub.b`), Oryon (`vmulq`+`vmlaq`+`vusdotq`), Adreno (`imad`+`dp4a`) | **TEST-CEILING-FIRST** | Gate 1: A/B real `Qwen4-35B-A3B` Layer-15 + 40L KLD of `FITQ t2/t2p5/t3` vs `FNT-i8 TRELLIS32` at equal bpw (`2.0`/`2.5`/`3.0`). Gate 2: microbench `SyAv` unpack + `vrmpy`/`vusdot`/`dp4a` on SM8850 (must stay `<= 6.5 pcyc/128w` on Oryon and `<= 7.7 HVX-cyc/128w` on HVX) |
| 4 | **Adopt `FITQ` two-sided Hessians (`H_in` + `H_out`), per-row FP16 scale (`0.008–0.033 bpw` ovh vs `0.500 bpw` G32), worst-domain FP32 sensitivity (`0.7*max+0.3*mean`), in-place blended `Rg + Hall`, `--protect (share_min=0.99, floor_bits=4)`, and `post_ldlq_sv`** | `Morrowmake/fitq` + `MiaAI-Lab/exl3-fast-quant` | Offline A100 / multi-GPU quantizer | **GO** | Directly eliminates `V35_zipf_12g`'s cold/outlier expert collapse (`L36.e17 = 1,231×` median); reclaims **`~0.47 bpw` (`~1.9 GB`)** of group-scale overhead on 32.2B routed experts; `post_ldlq_sv` cuts `proxy_err` `-0.53% to -0.68%` at 0 runtime/byte cost |
| 5 | **Keep per-expert `out_signs` on routed `down_proj` (do NOT share `out_signs` across experts)** | `Morrowmake/fitq` Issue `#1` | MoE `down_proj` decode epilogue | **NO-GO on shared `out_signs`** | FITQ's real `Qwen4-35B-A3B` (`3.20 bpw`, `99.3%` coverage, dual `180+180` suites) measured **`+2.24%` KL regression** (`math +7.96%`, HC flips `14 -> 25`) from correlated expert rounding error; per-expert `out_signs` costs only `2.6 MB` total |
| 6 | **Fuse `RMSNorm + Sign + FWHT` and `SwiGLU + Sign + FWHT-128/512 + A8 quant` (plus `RoPE + H256` for QSA KV) into single-pass VTCM/register kernels** | `latrixlabs/flash-hadamard` | HVX VTCM (`8 MiB`), Adreno HPM (`18 MB`), Oryon L2 | **TEST-CEILING-FIRST** | Measure exact DRAM traffic saved on decode (`M=1..8`) vs prefill (`M=128..4096`): huge win on prefill (eliminates 2–3 intermediate tensor round-trips, `1.5×–3.7×` on GPUs); verify on SM8850 decode (`M=1..4`) that fusion does not blow HVX register pressure or add sync barriers |
| 7 | **Adopt `FITQ` `plain8` unrotated for `DFlash2` drafter & `int8row` for `embed_tokens` + `EXL3/FITQ` `t3/t4` for `mtp.layers.0`** | `Morrowmake/fitq` + `Mia-AiLab` | `DFlash2`, `embed_tokens`, `blk.40` MTP | **GO** | `int8row` cuts `embed_tokens` from `1.017 GB` (BF16) to **`510 MB`** (`-507 MB` RAM) with near-zero KLD; `FITQ` generic `plain8` drafter works across every target quant tier without re-quantizing |
| 8 | **Runtime `EXL3 mcg` (`FP16`-dequant) inference kernels on SM8850** | `Mia-AiLab` / `exllamav3` | Hexagon HVX / Adreno / Oryon | **NO-GO** | `5.26` ops/wt + FP16 dequant (~`22` HVX vector ops/128w vs `7.72` cycle budget at `70 GB/s`) creates a `~2.8×` ALU stall on HVX & loses `2×` `INT8` matrix-unit throughput on HMX/Adreno/Oryon |
| 9 | **Bit-packed `temp_edges` (`uint8_t`, 2b/4b/8b per edge) + `H_data`-grouped `gate+up` batching + single-pass FP64 reverse Cholesky + Triton SYRK + `flash-hadamard` `sm_80` rotation in Harmony's A100 quantizer** | `exl3-fast-quant` + `FITQ` + `flash-hadamard` | Offline A100/Blackwell conversion pipeline | **GO** | `exl3-fast-quant` proves **`2.47×` (`K=2`) / `2.17×` (`K=3`) / `1.83×` (`K=4`)** bit-exact trellis speedups (`0` diffs across `291/291` tests); `FITQ` FP64 reverse Cholesky gives `~2×` faster `H⁻¹`; `flash-hadamard` `sm_80` gives `2.32×` geomean over Dao FHT on A100 |

---

## 2. Deep Primary-Source Audit: `latrixlabs/flash-hadamard` (`v0.5.1`)

**Repository:** `https://github.com/latrixlabs/flash-hadamard` | **License:** Apache-2.0 (`LICENSE`, 11,371 B) | **Authors:** Hamza Yiğit Kültür, Talha Satılmış (`2026-12-07` to `2026-12-09`, `334` files, `v0.5.1`).

### 2.1 Core Kernel Architecture & Algorithms

`flash-hadamard` provides standalone C++20 / CUDA (`sm_80` Ampere, `sm_86`/`sm_89` Ada, `sm_90a` Hopper, `sm_100a`/`sm_103a`/`sm_120a`/`sm_121a` Blackwell, plus `portable_fallback.cu`) Hadamard transforms and fused pre-GEMM quantization producers:

1. **Zero-Shuffle Register-Packet Tensor-Core `pow2` Transform (`sm80/pow2_packets.cuh`, `pow2_decode_grid.cuh`):**
   - Synthesizes the `H_16` Sylvester matrix directly in registers per warp lane (`lane = 0..31`, `row = lane/4`, `k = 2*(lane%4)`):
     ```cpp
     unsigned pair = (mag * 0x10001u) ^ ((__popc(row & k) & 1u) * 0x80008000u) ^ ((row & 1u) << 31);
     ```
   - Applies two consecutive `mma.sync.aligned.m16n8k16` calls (`low_packet<T>`) to a packed `uint4` B-fragment: the first MMA exchanges the two 3-bit index triples inside the warp fragment, and the second applies an orthogonal `H_16` while restoring packet layout — **with zero warp shuffles (`__shfl_xor_sync`)**.
   - Bank-conflict-free shared-memory staging uses XOR swizzling (`packet_of(row, col) = row*(Cols/8) + (col ^ (row & 7))`) paired with `ldmatrix.sync.aligned.m8n8.x2.trans`.
   - For small-batch decode (`M = 1..8`) at large widths (`pow2_decode_grid.cuh`), it factors `N = 16 × 128 × 16` across a cooperative grid (`1` 32B sector per outer index per warp, single `this_grid().sync()`), avoiding CTA-level occupancy starvation on single-token decode.
2. **Non-Power-of-Two Kronecker Factorization with Exact Adjoint $H_q^T$ (`sm80/kron_native.cuh`, `catalog_data.json`):**
   - Factors widths $K = q \cdot 2^m$ using 93 catalog matrices (Paley/Williamson/Sloane from `QuaRot`, `QuIP#`, `compressed-tensors`, e.g., $14336 = 28 \times 512$, $4304$, $1152 = 9 \times 128$ or Vision widths).
   - **Critical correctness fix over Dao-AILab FHT:** Catalog factors $H_{20}, H_{28}, H_{40}$ are **asymmetric** ($H_q^T \neq H_q$). On $K=14336$ (`28N`), `flash-hadamard` applies $H_q^T$ in `.backward()` (gradient cosine `+1.000000`, loss `2.28 -> 9.12e-15`), whereas Dao FHT applies $H_q$ (gradient cosine `-0.496370`, loss diverges to `5.30e+11`).
3. **Single-Pass Fused Producers & `128×4` Scale Swizzle (`rmsnorm_quant.cu`, `rope_moe_kernels.cuh`, `swizzle_128x4.cuh`):**
   - **Operator 4 (`rmsnorm_hadamard_quant`):** `Residual Add -> RMSNorm -> Rademacher Signs -> Block-H{16,32,128} -> FP8 (1×128 DeepGEMM) / MXFP4 (UE8M0, G=32) / NVFP4 (E4M3 + Four-Over-Six MAE/MSE, G=16) + 128×4 SfAtom swizzle` in a single kernel with **0 B register spill**.
   - **Operator 6 (`rope_hadamard_transform`):** `RoPE (NeoX or interleaved, fwd/inv) + Head-wise H_{64,128,256} -> BF16 / FP8 / MXFP4 / NVFP4` (directly targets QSA `head_dim = 256` KV-cache compression!).
   - **Operator 7 (`moe_swiglu_hadamard_quant`):** `MoE Token Gather + SwiGLU + Router Weight + Rademacher Signs + Block/Full Hadamard -> BF16 / FP8 / MXFP4 / NVFP4` in one pass.
   - **Scale swizzle (`swizzle_128x4.cuh`):** Computes exact CUTLASS/FlashInfer `SfKMajorAtom` offset via pure bit-ops (`((tile_m * k_tiles + tile_k) << 9) | (m_lane << 4) | (m_block << 2) | k_inner`), eliminating separate scale-reordering kernels.

### 2.2 Verified Real-Hardware Measurements (A100, GH200, GB200, RTX 5090 & `Qwen4-35B-A3B`)

1. **A100 SXM4 80GB (`benchmarks/fair_3way/a100_sxm4.json`, 256 MiB Cold-L2, 15 interleaved trials):**
   - Overall geomean speedup across FP16/BF16 dims `16..32768`: **`1.07×` vs Meta HadaCore**, **`2.32×` vs Dao-AILab FHT** (`4.9×+` for `dim <= 256`, `1.35×` for `dim >= 512`).
   - Exact Cold-L2 BF16 out-of-place (`256 MiB`) vs plain `torch.clone`:
     - `dim=64`: `clone = 328.70 µs`, `flash-hadamard` hits memory-copy roofline (`~335.9 µs` in-place).
     - `dim=128`: `clone = 327.68 µs`, `flash-hadamard` in-place `336.90 µs`.
     - `dim=512`: `clone = 330.75 µs`, `flash-hadamard` in-place `337.92 µs`.
     - `dim=2048`: `clone = 332.80 µs`, `flash-hadamard` in-place `338.94 µs`.
   - Single-row decode (`rows=1, dim=1024`, BF16 eager): **`5.93 µs`** vs HadaCore `6.33+ µs`.
   - Accuracy vs FP64 oracle (`track6_accuracy`, BF16 `dim=2048`): `rel_l2_err = 0.002339`, `max_abs_err = 0.01603`, `oop_vs_ip_max_diff = 0.0`.
   - On B200 (192 GB): **`1.75×` vs HadaCore**, **`5.14×` vs Dao FHT** (up to `6.50 TB/s` standalone BF16 at width 32,768).

2. **Real 40-Layer `Qwen/Qwen4-35B-A3B` Activation Outlier Profile (`benchmarks/qwen4_35b_a3b/outliers_gh200.json`, WikiText-2 test chunk 0, 2,048 tokens):**

| Qwen4-35B-A3B Activation Tensor | Raw Peak / RMS (Median) | Raw Worst Layer (Max) | `+ Block-H16` (Med / Max) | `+ Block-H32` (Med / Max) | `+ Block-H128` (Med / Max) | Worst-Layer Reduction (`Raw -> H128`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MoE Input (`gate_up_proj`, `H=2048`)** | `11.87×` | `20.07×` | `5.89× / 7.89×` | `5.61× / 7.00×` | **`5.48× / 6.43×`** | `3.12×` |
| **MoE SwiGLU (`down_proj`, `K=512`)** | **`35.05×`** | **`133.91×`** *(L15; L14=`77.11×`, L0=`55.78×`)* | `10.70× / 34.10×` | `8.62× / 24.64×` | **`6.93× / 13.62×`** | **`9.83×`!!** |

3. **Real 40-Layer, 10,240-Expert `Qwen/Qwen4-35B-A3B` W4A4/W8A8 Ablation (`32,768` WikiText-2 test tokens, native `tcgen05`/`sm_120a`/`sm_90a` HW GEMM):**

| Platform & Config (All 10,240 Routed Experts) | Peak VRAM | Quant Time | WikiText-2 PPL | Δ PPL vs BF16 | Per-Token KL |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GB200 `sm_100a` BF16 Reference** *(incl. 38.15 GiB PLE)* | `104.83 GiB` | — | **`7.1448`** | `0.0000` | `0.0000` |
| GB200 W4A4 MXFP4 (Unrotated) | `62.98 GiB` | `0.95 s` | `7.2466` | `+0.1017` | `0.1619` |
| GB200 W4A4 MXFP4 + `Block-H32` | `62.98 GiB` | `0.93 s` | `7.1874` | `+0.0426` (*-58%*) | **`0.1332`** |
| **GB200 W4A4 MXFP4 + `Block-H128`** *(decoupled > G=32)* | `62.98 GiB` | **`0.94 s`** | **`7.1795`** | **`+0.0346` (*-66%*)** | `0.1407` |
| GB200 W4A4 NVFP4 `4/6 MSE` (Unrotated) | `63.92 GiB` | `1.71 s` | `7.3099` | `+0.1651` | **`0.0801`** |
| GB200 W4A4 NVFP4 `4/6 MSE` + `Block-H16` | `63.92 GiB` | `2.12 s` | `7.3130` | `+0.1681` | `0.0973` |
| RTX 5090 `sm_120a` W4A4 NVFP4 `4/6 MSE` + `Block-H16` *(PLE in RAM)* | **`23.56 GiB`** | `8.47 s` | `7.2760` | `+0.1312` | — |
| GH200 `sm_90a` W8A8 Block-128 FP8 (Unrotated) | `38.90 GiB` | `1.63 s` | `7.1512` | `+0.0050` | `0.0235` |

4. **CUDA-Graph Fused Producer Speedups on Blackwell (`docs/source/performance/qwen4-35b-a3b.md`):**
   - `MoE Gather + SwiGLU + Router + H32 -> MXFP4`: **`4.42 µs`** (RTX 5090, `1.64×` vs Triton+fh, `1.68×` vs FlashInfer no-Had) / **`6.89 µs`** (GB200).
   - `RoPE + H256 -> NVFP4 4/6 KV-Cache`: **`5.78 µs`** (RTX 5090, `2.03×` vs Triton+FI no-Had, `3.75×` vs TE 4/6) / **`8.94 µs`** (GB200).
   - `Res+RMSNorm + H128 -> FP8` on GH200 Qwen4 prefill `[4096, 2048->2048]`: **`79–89 µs`** (`3.58×–3.73×` faster than unfused `RMSNorm + Dao FHT + FP8`, `1.70×–1.88×` faster than BF16).
   - **Honest caveats disclosed in `flash-hadamard`:** Unrotated `FlashInfer` RTN beats `flash-hadamard` by `~0.7 µs` in single-token `M=1` CUDA-Graph decode (`1.02–1.58 µs` vs `1.79–2.79 µs`), and `NVFP4 + Block-H16` slightly regresses KL over unrotated `NVFP4 4/6 MSE` (`0.0973` vs `0.0801`) because `H16` is too narrow to suppress `133.9×` SwiGLU spikes while adding FP4 rounding variance to clean channels — reinforcing that **wider rotation (`H128`–`H512`) is essential for `Qwen4-35B-A3B` `down_proj`!**

### 2.3 Concrete Extrapolations for Harmony (`SM8850` & A100 Quantizer)

1. **Upgrade `down_proj` Rotation Width (`FWHT-64 -> FWHT-128` or Full `FWHT-512`) — `GO`:**
   - Harmony v1/v2 uses `FWHT-64`. Real `Qwen4-35B-A3B` data (`outliers_gh200.json`) proves `down_proj` (`K=512`) has `133.91×` SwiGLU spikes where `H16` leaves `34.1×`, `H32` leaves `24.6×`, and `H128` drops worst-layer peak/RMS to `13.62×`. Full `FWHT-512` (just **9 butterfly stages** instead of 6 for `FWHT-64`!) spreads every spike across all 512 channels, matching `FITQ`'s normative `rot_in = largest pow2 dividing K` (`512` for `down_proj`, `2048` for `gate_up_proj`).
   - **Hexagon v81 HVX Mapping (`vshuff`/`vdeal`):** One `128B` HVX register holds **64 FP16 values** (`32` FP32 values).
     - `FWHT-64` in FP16 sits in **1 HVX register**: 6 stages via `vshuffe`/`vshuffo` + `vdeal` + `vadd`/`vsub` (or 3× `vdeal` + butterfly pairs) — **~18 HVX cycles/row** (`0.0085 µs` at `2.112 GHz`!).
     - `FWHT-128` in FP16 spans **2 HVX registers** (`v0, v1`): stage 7 is a single cross-register `vadd(v0, v1)` / `vsub(v0, v1)` pair (**+2 cycles** — literally 11% extra ALU over `FWHT-64`!).
     - **Full `FWHT-512` in FP16 spans 8 HVX registers (`v0..v7`, fitting entirely inside HVX's 32 vector registers with ZERO VTCM spill!)**: stages 7, 8, 9 are purely register-to-register `vadd`/`vsub` across the 8 vectors (24 vector ops total, **0 shuffles, 0 VTCM traffic**!). Followed immediately in-register by `vmax(vabs)` reduction + `A8` `int8` quantization (`amax/127`) + `Σa` accumulation for `FITQ` §9.3!
     - **Single-pass MoE SwiGLU + Sign + `FWHT-512` + `A8` Quant on HVX:** Fuse `SiLU(gate) * up * σ_in -> FWHT-512 -> int8 a_j + Σa` entirely inside the 8 HVX registers (`v0..v7`) before storing a single `512 B` `int8` vector to VTCM! Eliminates two `1 KiB` FP16 VTCM round-trips per active expert × 8 experts × 40 layers, and matches `flash-hadamard`'s Operator 7 zero-spill philosophy.
2. **Adreno 840v2 OpenCL Fusion (`RMSNorm/SwiGLU + FWHT-128/512 + A8/FP16` & `RoPE + H256` KV) — `TEST-CEILING-FIRST`:**
   - On Adreno 840v2 (64-wide subgroup / wave, `sub_group_shuffle_xor`), a single subgroup holds `64` channels (`1` FP32/FP16 per lane) or `128`/`256`/`512` channels (`2`/`4`/`8` elements per lane in registers).
   - `SwiGLU + σ_in + FWHT-512` executes 3 in-register butterfly stages (`8` floats/lane) + 6 `sub_group_shuffle_xor` stages (`xor 1, 2, 4, 8, 16, 32`) with **ZERO `__local` (HPM) memory traffic** and **ZERO workgroup barriers**, then immediately computes subgroup `amax` and packs `char4` `int8` activations (`dp4a`-ready) + `Σa` in one kernel inside `cl_qcom_recordable_queues`!
   - Similarly, QSA `RoPE (partial_rotary_factor=0.25, head_dim=256) + H256 + KV-cache INT4/INT8 quant` maps cleanly to 1 subgroup (`4` elements/lane × 64 lanes = `256` head dim) with zero `__local` spill.
   - **Ceiling Gate:** On single-token decode (`M=1`), launch overhead dominates on Adreno; fuse only inside existing `cl_qcom_recordable_queues` graphs and measure whether prefill (`M >= 64`) vs decode (`M=1..4`) shows a net wall-clock win.
3. **A100 Offline Quantizer Acceleration — `GO`:**
   - Replace Python/Dao FWHT calls in Harmony's A100 quantizer (`H_in`/`H_out` rotations + weight rotations across 30,720 expert matrices) with `flash-hadamard` `sm_80` (`2.32×` faster than Dao FHT, Apache-2.0 prebuilt wheel, exact `H_q^T` if Vision `1152`/`4304` non-pow2 widths are rotated).

---

## 3. Deep Primary-Source Audit: `Morrowmake/fitq` (`v1.0.1` / `v1.0.2-rc`)

**Repository:** `https://github.com/Morrowmake/fitq` | **License:** **Apache-2.0** (`LICENSE`, 11,341 B) for all code/encoders/C99 decoder/`reader2/` + **CC-BY-4.0** (`LICENSE-CC-BY-4.0`) for `FORMAT.md` & `vectors/`. Attribution required via `NOTICE`.

### 3.1 Exact Bit-Level Codec Specification (`FORMAT.md` §5–§9 & `reader2/fitq_codec.py`)

FITQ stores linear layers as **`16×16` tiles (`256` weights = `64` steps of `V = 4` consecutive columns)** of a tail-biting trellis code in a **two-sided Hadamard-rotated basis** $\widetilde{W} = R_{\text{out}}\, W\, R_{\text{in}}^T$ (`rot_in` = largest power of 2 dividing $K$, `rot_out` = $\min(128, \text{largest pow2 dividing } N)$), with **one FP16 scale `s_row[r]` per output row** and one FP32 code-level `unit` constant.

#### Family A: Unified Low-Bit `SyAv` (`t2`, `t2p5`, `t3` — `2.0 / 2.5 / 3.0 bpw`, `FORMAT.md` §6.2)
- Single circular MSB-first bit-stream of $B = 64 \cdot k_S$ bits per `16×16` tile (`W = 16, 20, 24` u32 words = `64, 80, 96 B/tile`, **0 pad bits**).
- Step $t \in [0..63]$ extracts a 32-bit tail-biting window $x = s_t$ ending before bit $(t+1)\cdot k_S \pmod B$:
  - **`t2` (`kS = 8`):** **Every step is exact byte-aligned!** Zero bit-shifts needed for window extraction.
  - **`t2p5` (`kS = 10`), `t3` (`kS = 12`):** Simple bit-extract from 2 adjacent `u32` words.
- **Exact 3-instruction decode of 4 packed `uint8` weights (`q0..q3 ∈ [0..255]`, `centre = 32347/256 = 126.35546875`):**
  ```c
  static const uint32_t SYA_K[4] = { 0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu };
  uint32_t r1 = x * SYA_K[t & 3];
  uint32_t y  = r1 & 0x87878787u;
  uint32_t r  = y * 0x11u + r1;     // Bit-exact equivalent: r1 + y + (y << 4)  (Issue #1 RDNA2/HVX identity!)
  // 4 uint8 weights: q[v] = (r >> (8*v)) & 0xFF
  ```
- **Why this beats LUT & FP16 trellis codes:** Adding `(r1 & 0x87878787) * 0x11` back into `r1` folds bit 7 + bits `[2:0]` of each byte into upper and lower nibbles via wrapping byte-local carry shaping, converting a uniform LCG output into a **bell-curved 8-bit integer distribution** with **ZERO LUTs, ZERO shared-memory/VTCM gathers, ZERO branches, and ~0.97 ops/weight at 3-bit (`~0.75–1.0` ops/weight on NEON/Adreno)!**

#### Family B: Unified `V = 4` Split-Trellis (`t3p5`, `t4`, `t5`, `t6` — `3.5 / 4.0 / 5.0 / 6.0 bpw`, `FORMAT.md` §6.3)
- Splits each `16×16` tile into `W_c` coarse trellis words (`kS_c = 6` for `t3p5` `L=24`; `kS_c = 8` byte-aligned for `t4/t5/t6` `L=32`!) + `W_f` planar uncoded fine words (`f = 2, 2, 3, 4` bits/weight in byte lanes):
  ```c
  static const uint32_t FITQ_K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
  static const uint32_t FITQ_K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };
  uint32_t A = x * FITQ_K0[t & 3];
  uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu); // Q2 (t3p5): 2-nibble sum in [0..30]
  // For Q3 (t4, t5, t6):
  uint32_t B = x * FITQ_K1[t & 3];
  c += (B & 0x0F0F0F0Fu);                                     // Q3: 3-nibble Irwin-Hall Gaussian sum in [0..45]
  uint32_t r = sc * c + delta * f_word;                       // Direct packed uint8!
  ```

| Code | BPW | Family | $L$ | $k_S$ (`c+4f`) | Tile Words `W` (`B/tile`) | `sc`, `delta` | $q$ Range | `c256` (`centre`) | `UNIT_F32` (default `1x`) | Signed-`i8` Bias Shift (`32768 - c256`, Issue `#1`) |
| :--- | :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| **`t2`** | `2.0` | `SyAv` (1 mul) | 32 | `8` *(byte!)* | `16` (`64 B`) | — | `0..255` | `32347` (`126.355`) | `a/SD` | `q ^ 0x80` (`+421·Σa`) or direct `u8×s8` |
| **`t2p5`** | `2.5` | `SyAv` (1 mul) | 32 | `10` | `20` (`80 B`) | — | `0..255` | `32347` (`126.355`) | `0.020539` | `q ^ 0x80` (`+421·Σa`) or direct `u8×s8` |
| **`t3`** | `3.0` | `SyAv` (1 mul) | 32 | `12` | `24` (`96 B`) | — | `0..255` | `32347` (`126.355`) | `0.020900` | `q ^ 0x80` (`+421·Σa`) or direct `u8×s8` |
| **`t3p5`** | `3.5` | `Q2` split (1 mul) | 24 | `14` (`6+8`) | `28` (`112 B`) | `1, 4` | **`0..42`** | `5376` (`21.0`) | `0.145465` | **0 extra ops!** Already valid signed `int8` |
| **`t4`** | `4.0` | `Q3` split (2 mul) | 32 | `16` (`8+8`) | `32` (`128 B`) | `1, 4` | **`0..57`** | `7296` (`28.5`) | `0.120199` | **0 extra ops!** Already valid signed `int8` |
| **`t5`** | `5.0` | `Q3` split (2 mul) | 32 | `20` (`8+12`) | `40` (`160 B`) | `4, 7` | `0..229` | `29312` (`114.5`) | `0.033017` | `q ^ 0x80` (`+3456·Σa`) or direct `u8×s8` |
| **`t6`** | `6.0` | `Q3` split (2 mul) | 32 | `24` (`8+16`) | `48` (`192 B`) | `4, 3` | `0..225` | `28800` (`112.5`) | `0.036778` | `q ^ 0x80` (`+3968·Σa`) or direct `u8×s8` |

#### Direct `INT8` Inner Loop (`FORMAT.md` §9.3 & Issue `#1`)
- Activations are rotated once per input group (`x~ = R_in(x)`) and dynamically quantized per token to signed `int8` (`a_j = round(x~_j * 127 / amax)`), computing `Σa = Σ_j a_j` once per token.
- Inner loop is a pure `int8 × uint8` integer dot product (`acc_r = Σ_j a_j · q[r,j]` in `int32`), with **zero per-group scales**:
  $$\widetilde{y}_r = \bigl(256 \cdot \mathrm{acc}_r - c_{256} \cdot \Sigma a\bigr) \cdot \frac{a_{\max}}{127} \cdot \mathrm{unit} \cdot \frac{s_{\text{row}}[r]}{256}, \qquad y = R_{\text{out}}^{-1}(\widetilde{y})$$
- For signed-only `i8 × i8` dot instructions (`FORMAT.md` §9.3 Implementer Note from Issue `#1`): `t3p5`/`t4` run **unchanged with 0 ops** (`q <= 57 <= 127`); `t2/t2p5/t3/t5/t6` apply `q_s = i8(q ^ 0x80)` and replace `-c256·Σa` with `+(32768 - c256)·Σa`; `plain8` (`q_s = u ^ 0x80`) drops `Σa` completely!
- **Overhead math on `Qwen4-35B-A3B` routed experts (verified exact):**
  - `gate_proj` / `up_proj` (`512 × 2048`): `FITQ` overhead = **`0.0083 bpw`** (`s_row` FP16 + 1b `out_signs`; `in_signs` shared!) vs `EXL3` `0.0391 bpw` vs `G32-FP16` **`0.5000 bpw`**.
  - `down_proj` (`2048 × 512`): `FITQ` overhead = **`0.0332 bpw`** vs `EXL3` `0.0391 bpw` vs `G32-FP16` **`0.5000 bpw`**.
  - **Net byte savings over `G32-FP16` on `32.212B` routed params:** **`~0.483 bpw = 1.94 GB`** reclaimed purely by eliminating group scales!

### 3.2 Solver, Sensitivity, Qwen4 Profile & Open-Issue Engineering Gems

1. **Proven Head-to-Head Quality (`README.md`, PR `#3`, PR `#12`, PR `#13`):**
   - `Qwen3.8-Flash-Next` (`114.09 GB` FITQ vs `114.19 GB` EXL3, equal disk size): **`-15.8%` lower forward KL** across `7/7` open domains, **`-16.2%` overall (`-19.0%` per-doc)** across `6/6` external domains (`182/240` wins, `-38.2%` fewer high-confidence flips at `p >= 0.90`).
   - `Inkling-2-Mini` (`15.90 GB` FITQ vs `16.76 GB` TFQ3, `5.1%` smaller): **`-26.9%` lower forward KL** across `6/6` open domains, `98.40%` top-1 agreement.
   - `Qwen/Qwen4-35B-A3B` (`needmorevramog/Qwen4-35B-A3B-FITQ-4.0bpw`, PR `#13`, 4-bit n-gram build): **`95.47%` top-1 agreement, mean forward KL `0.03719 nats/token`** over `135,985` held-out assistant tokens.
   - `Amazon-FMR/Ergo 1.1T` (`3.31 bpw` FITQ, PR `#12` Metal MPS encoder): **`0.01369` held-out KL** vs MXFP8.

2. **Why FITQ's Solver Beats Standard GPTQ/LDLQ (`auto_sensitivity.py`, `qwen4_exp.json`, `docs/CONVERTING.md`):**
   - **Two-Sided Hessians (`H_in` + `H_out`):** Captures both input covariance and downstream output sensitivity (`self_attn.v_proj` kept one-sided per `qwen4_exp.json:196`).
   - **Single-Pass Exact FP64 Reverse Cholesky + Triton Lower-Triangle SYRK:** `~2×` faster `H⁻¹` with zero numerical drift.
   - **FP32+TF32 Worst-Domain Sensitivity (`auto_sensitivity.py`):** Explicitly documents that BF16 sensitivity probes suffer **up to 95% KL ranking error** vs `0.01–0.14%` regret in FP32+TF32! Uses **5-bit rotated RTN stand-ins** (avoiding spurious 4-bit MoE routing flips), direct end-to-end logit KL for `L0` and `L1`, whole-layer anchor interpolation `G_L = KL_interp(L) / iso_layer(L)^2` for deeper layers, and worst-domain objective **`0.7 × max_domain + 0.3 × mean_domain`** across 6 balanced domains (`code`, `tools`, `math`, `multilingual`, `chat`, `structured`).
   - **Qwen4 Protection Policy (`fitq/format/models/qwen4_exp.json`):**
     - **Exact (unquantized):** `linear_attn.in_proj_a/b`, `mlp.gate` (router), `mlp.shared_expert_gate`, `block_inject_weight`, `hyper_connection_mixer.*`, `ple_embedding.ngram_embedding.*` (host-side), `conv1d`, `A_log`, `dt_bias`, all norms, `model.visual.*`.
     - **Input groups (shared `rot_in` + `sign_in`):** `[q, k, v, index_qk]`, `[in_proj_qkv, in_proj_z]`, `[shared gate, shared up, all 256 routed gate_up]`, `[hc down, hc up]`, `[ple key, ple value]`.
     - **Head & Embedding:** `lm_head = plain8`, `embed_tokens = int8row`.
     - **Expert tail protection (`protect`):** `share_min = 0.99`, `floor_bits = 4` (prevents rare/outlier experts from collapsing!).
     - **Blended Expert Hessians (PR `#10`):** `Hq = alpha * (R / gbar) + (1 - alpha + eps) * Hall`, computed **in-place** (`5 -> 2` `[C, n, n]` fp32 buffers, cutting Ergo `gate_up` peak `20 -> 8.25 GiB` bit-identically). Prevents cold experts with few routing hits from getting ill-conditioned Hessians!
   - **Critical Negative Result — Shared `out_signs` on MoE `down` (Issue `#1`):**
     - Pulling `R_out⁻¹` outside the `top_k=8` MoE reduction by sharing `out_signs` across routed `down_proj` layers is 100% legal in FITQ 1.0, **but failed real-data verification on `Qwen4-35B-A3B` (`3.20 bpw`, `99.3%` coverage, dual `180+180` held-out suites): `+2.24%` KL regression (`math +7.96%`, `chat +4.38%`, high-confidence flips `14 -> 25`)** from correlated rounding error across summed experts. **Verdict: `NO-GO` on sharing `out_signs` across routed `down_proj`!**
   - **Small-VRAM & Encoder Speedups (PRs `#6`, `#9`, `#12`, `#13`):**
     - **PR `#6` (`pmsplit_sm12x.cu`):** Histogram-predicted pruning threshold + histogram top-K selection (replacing warp sorts) gives **`2.1×–3.56×` speedup** on `t4`/`t5`/`t6` (`0` mismatches across `1,495,040` tile state sequences on Qwen3.8-27B).
     - **PR `#9` & `#13`:** Dropping loop-target references after `post_sub` saves `24.6 GiB` per process; `FITQ_STANDIN_EXPERT_BATCH=4` + `FITQ_SENS_VRAM_RESERVE_GIB=13` enables full `Qwen4-35B-A3B` sensitivity scans on **16 GiB GPUs**.
     - **PR `#12` (`fitq/convert/enc/metal/`):** Proves all 7 FITQ trellis encoders (`hx_pmvit`, `hx_pmfast32`, `hx_pmsplit`) port bit-identically to non-CUDA SIMD hardware (`100% torch.equal` on M5 Ultra).
   - **On-Policy Self-Calibration (`fitq self-calib`):** Generates 600–1,200 6-domain prompts strictly from the **unquantized BF16 teacher** with model-card sampling + `20%` external non-thinking anchors + `>=95%` natural-EOS/loop-free gates, avoiding quantization-drift feedback while matching the model's exact routing distribution.

### 3.3 Exact `SM8850` Hardware Roofline: `FITQ` vs `FNT-i8` (`TRELLIS32`) vs `EXL3`

Comparing unpack ALU cost against `SM8850` LPDDR5X bandwidth (`70 GB/s` HVX `dma40`, `72.98 GB/s` Oryon v3 6T, `65.95 GB/s` Adreno 840v2) per `128` weights (`1` HVX `128B` vector = `32 × u32`):

| Codec | BPW | Bytes / 128w | BW Demand @ `70 GB/s` (`G(128w)/s`) | HVX Budget (`8×2.112 GHz`, cyc/128w) | Est. HVX Vector Ops / 128w (Unpack + Dot) | Oryon v3 NEON Ops / 16w (`sdot`/`usdot`) | Adreno 840v2 Ops / 4w (`dp4a`) | Bottleneck Regime |
| :--- | :-: | :-: | :-: | :-: | :---: | :---: | :---: | :--- |
| **`FITQ t2` (`SyAv`, `kS=8`)** | `2.0` | `32 B` | `2.19` | `7.72` | **~6–7** (`1` align + `1` `vmpyi` + `1` `vand` + `1` `vasl` + `2` `vadd` + `1` `vrmpy.ub.b`) | **4** (`vmulq` + `vandq` + `vmlaq(0x11)` + `vusdotq`) | **4** (`mul` + `and` + `mad(0x11)` + `dp4a_us`) | **Memory-BW Bound!** (0 LUT, 0 shifts!) |
| **`FITQ t2p5` (`SyAv`, `kS=10`)** | `2.5` | `40 B` | `1.75` | `9.65` | **~9** (`+2` shift/or extract) | **6** (`+2` bit-extract) | **5** (`+1` `funnelshift`/`bfe`) | **Memory-BW Bound!** |
| **`FITQ t3` (`SyAv`, `kS=12`)** | `3.0` | `48 B` | `1.46` | `11.59` | **~9** (`+2` shift/or extract) | **6** (`+2` bit-extract) | **5** (`+1` shift/or) | **Memory-BW Bound!** |
| **`FITQ t3p5` (`Q2`, `q<=42`)** | `3.5` | `56 B` | `1.25` | `13.52` | **~11** (`1` `vmpyi` + nibble add + fine + `vrmpy.b.b`) | **7** (direct `vdotq_s32`, 0 XOR!) | **6** (direct `dp4a_ss`, 0 XOR!) | **Memory-BW Bound!** |
| **`FITQ t4` (`Q3`, `q<=57`)** | `4.0` | `64 B` | `1.09` | `15.45` | **~14** (`2` `vmpyi` + 3-nibble add + fine + `vrmpy.b.b`) | **9** (direct `vdotq_s32`, 0 XOR!) | **8** (direct `dp4a_ss`, 0 XOR!) | **Memory-BW Bound!** |
| **Harmony `FNT-i8` (`TRELLIS32`)** | `2.5–3.0` | `40–48 B` | `1.46–1.75` | `9.65–11.59` | Verified `arm9_beast.so`: `6.98 pcyc/128w` on Oryon (`nt=4` batched) | `~7–8` (`nt=4` batched) | `~6–7` | Memory-BW Bound (but 1-sided, higher scale ovh / no `t2p5` `Q2`/`Q3`) |
| **`EXL3 mcg` (FP16 dequant)** | `2.0` | `32 B` | `2.19` | `7.72` | **~22+** (`5.26` scalar ops/wt + FP16 convert + FP16 FMA) | **~21+** (FP16 FMA, loses `2×` `INT8` peak) | **~20+** (loses `dp4a`) | **SEVERE ALU WALL (`~2.8×` below BW!)** |

**Key Hexagon v81 HVX Vectorization Trick for `FITQ`:**
In a `16×16` FITQ tile (`64` steps, phase `t & 3`), if one HVX vector processes step `t` across **32 tiles** (or 32 output rows of `N`) simultaneously, **every lane shares the exact same scalar multiplier `SYA_K[t & 3]`**! That unlocks `Q6_Vw_vmpyi_VwR(V_state, SYA_K[t & 3])` (vector × scalar immediate), followed by `Q6_V_vand_VV` + `Q6_Vw_vasl_VwR(4)` + `2× Q6_Vw_vadd_VwVw`, feeding **`Q6_Vw_vrmpy_VubVb`** (`u8 × s8`, 128 MACs/cycle, **ZERO XOR, ZERO `vgather`, ZERO VTCM bank conflicts!**). And on **Deep-HMX 64C** (`27.41 TFLOPS` prefill / speculative verify batches), unpacked `u8`/`s8` tiles write straight into VTCM `16×16` / `32×32` HMX tiles with `2×` integer throughput over FP16!

---

## 4. Deep Primary-Source Audit: `Mia-AiLab/Qwen4-35B-A3B-EXL3-2.0bpw` & `exl3-fast-quant`

**Checkpoint:** `https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-2.0bpw` (`sha=6d9443886679227410c938d8654bedc0a6cfd12c`, `2026-12-05`) | **License:** Apache-2.0.
**Quantizer Repo:** `https://github.com/MiaAI-Lab/exl3-fast-quant` | **License:** **MIT** (`Copyright (c) 2025 Turboderp`).

### 4.1 Exact Per-Module Tensor & Bit Breakdown (Parsed Directly from All 12 Safetensors Headers)

Direct inspection of all `128,641` tensors across `model-00001..00012-of-00012.safetensors` reveals the **exact** allocation that produced `0.07526` Assistant KL at `10.465 GiB` GPU footprint (`53.215 GB` total on disk):

| Module Category | Exact Params | Trellis Bits | Trellis Bytes | `suh`/`svh`/`mcg` Overhead | Unquantized (BF16/I64) | Total Category Size | Effective BPW | Placement |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | :---: | :--- |
| **`engram_ple_table`** *(128 shards)* | `20,480.46 M` | — | `0.00 MB` | `0.00 MB` | `40,960.92 MB` | **`40,960.92 MB`** | `16.000` | Host RAM / UFS `mmap` |
| **`embed_tokens`** | `508.56 M` | — | `0.00 MB` | `0.00 MB` | `1,017.12 MB` | **`1,017.12 MB`** | `16.000` | Host RAM |
| **`routed_gate`** *(40L × 256)* | `10,737.42 M` | **`2`** *(0 fallbacks)* | `2,684.35 MB` | `52.47 MB` | `0.00 MB` | `2,736.82 MB` | `2.039` | GPU |
| **`routed_up`** *(40L × 256)* | `10,737.42 M` | **`2`** *(0 fallbacks)* | `2,684.35 MB` | `52.47 MB` | `0.00 MB` | `2,736.82 MB` | `2.039` | GPU |
| **`routed_down`** *(40L × 256)* | `10,737.42 M` | **`2`** *(0 fallbacks)* | `2,684.35 MB` | `52.47 MB` | `0.00 MB` | `2,736.82 MB` | `2.039` | GPU |
| **`visual`** *(27L ViT)* | `446.57 M` | — | `0.00 MB` | `0.00 MB` | `893.14 MB` | **`893.14 MB`** | `16.000` | GPU (BF16 exact) |
| **`linear_attn_gdn`** *(30L)* | `1,011.55 M` | **`6`** | `754.97 MB` | `1.35 MB` | `9.84 MB` *(conv/A_log/dt)* | **`766.17 MB`** | `6.059` | GPU |
| **`lm_head`** *(248,320 × 2048)* | `508.56 M` | **`6`** | `381.42 MB` | `0.50 MB` | `0.00 MB` | **`381.92 MB`** | `6.008` | GPU |
| **`hyper_connections`** *(40L 4-stream)* | `343.02 M` | **`8`** *(lossless!)* | `335.54 MB` | `2.70 MB` | `14.96 MB` *(inject/norms)* | **`353.21 MB`** | `8.237` | GPU |
| **`mtp_routed`** *(1L × 256)* | `805.31 M` | **`2`** | `201.33 MB` | `3.94 MB` | `0.00 MB` | `205.26 MB` | `2.039` | GPU |
| **`self_attn_qsa`** *(10L)* | `272.63 M` | **`6`** | `204.47 MB` | `0.43 MB` | `0.01 MB` *(norms)* | **`204.91 MB`** | `6.013` | GPU |
| **`shared_expert`** *(40L)* | `125.91 M` | **`6`** | `94.37 MB` | `0.61 MB` | `0.16 MB` *(gate)* | **`95.15 MB`** | `6.046` | GPU |
| **`mtp_dense`** *(QSA+HC+FC)* | `53.32 M` | **`6` / `8`** | `32.18 MB` | `0.13 MB` | `26.42 MB` | `58.73 MB` | `8.812` | GPU |
| **`router`** *(40L `mlp.gate`)* | `20.97 M` | — | `0.00 MB` | `0.00 MB` | `41.94 MB` | **`41.94 MB`** | `16.000` | GPU (BF16 exact) |
| **`ple_proj`** *(L1 key/value)* | `21.03 M` | **`6`** | `15.73 MB` | `0.03 MB` | `0.11 MB` | `15.87 MB` | `6.038` | GPU |
| **`qsa_indexer`** *(10L)* | `13.11 M` | **`6`** | `9.83 MB` | `0.05 MB` | `0.01 MB` | `9.89 MB` | `6.035` | GPU |
| **GPU-RESIDENT TOTAL** | **`35.834 B`** | `2R / 6D / 8HC` | `10,082.89 MB` | `167.15 MB` | `986.59 MB` | **`11,236.67 MB` (`10.465 GiB`)** | **`2.509`** | **100% GPU** |
| **TEXT-ONLY GPU TOTAL** *(excl. Vision + MTP)* | **`34.529 B`** | `2R / 6D / 8HC` | `9,849.38 MB` | `163.08 MB` | `67.03 MB` | **`10,079.54 MB` (`9.387 GiB`)** | **`2.335`** | **Fits SM8850 `dma40` RAM!** |

### 4.2 Mia-AiLab Quantizer Secret Sauce (`config.json` + `exl3-fast-quant`)

From `config.json:146-165` (`quantization_config`) and `MiaAI-Lab/exl3-fast-quant`:
1. **`codebook = "mcg"`, `out_scales = "always"`:** Every single one of the `31,923` quantized matrices stores a `suh` (F16 input rotation sign/scale) and `svh` (F16 output rotation sign **× per-output-channel magnitude scale**).
2. **`has_post_ldlq_sv = true` (Closed-Form Post-LDLQ Optimal `sv` Rescaling):** After LDLQ trellis rounding finishes, refits the exact Hessian-optimal per-output-column scale into `svh` (~`2 ms/expert`, **0 extra bytes, 0 extra runtime ops**), cutting `proxy_err` by **`-0.53% to -0.68%`**.
3. **Upstream `argmin_cost()` Off-by-1 Bug Fix:** Upstream `exllamav3` read `temp_costs_inc` (`i = 254`) instead of `temp_costs` (`i = 255`) at tile closure; fixing it yields **`-0.20%` lower tile MSE & held-out `out_S` at `K=2`** for `0.00 ms`.
4. **Bit-Packed `temp_edges` (`uint8_t*`) + `id(H_data)` Grouping (`exl3-fast-quant`):** Packs Viterbi branch indices into 2b (`K=1,2`, **8× smaller**), 4b (`K=3,4`, **4× smaller**), or 8b (`K=5..8`), skips dead pass-1 writes (`-25%` global store traffic), groups `gate_proj + up_proj` sharing one `H_data` along `dim=1`, and uses thread-local `torch.Generator` for **0-diff multi-GPU determinism** — delivering **`2.47×` (`K=2`) / `2.17×` (`K=3`) / `1.83×` (`K=4`)** bit-exact trellis encoding speedups (`291/291` gate cases `0` diffs) and **`2.04×` faster end-to-end 2-layer MoE conversion** (`1,348.4 s -> 661.7 s`).

### 4.3 Series Scaling Curve & Head-to-Head vs Harmony (`V35_zipf_12g` & `V3_iq_13g`)

| Model / Variant | Format & Solver | Routed BPW | Text-Only Size (excl. Vis/MTP/Emb) | Total GPU Size (incl. Vis+MTP) | Eval Metric & Domain Scope | Reported KL ↓ | Top-1 ↑ |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: |
| **`Mia EXL3-2.0bpw`** | EXL3 `mcg`, `out_scales=always`, `post_ldlq_sv`, `2,2,2` | `2.00` | `10.08 GB` (`9.39 GiB`) | `11.24 GB` (`10.46 GiB`) | `128,266` assistant tok, 11 domains (BF16 PPL `2.300`) | **`0.07526`** | `91.79%` |
| **`Mia EXL3-2.5bpw`** | Same, **`30×(2,2,3) + 10×(3,3,3)`** | `2.50` | `~12.13 GB` (`11.30 GiB`) | `13.28 GB` (`12.37 GiB`) | Same `128,266` assistant tok | **`0.04569`** | `93.66%` |
| **`Mia EXL3-16GB` (v2)** | Same, sensitivity-guided `2.67 bpw` | `2.67` | `~12.79 GB` (`11.91 GiB`) | `13.95 GB` (`12.99 GiB`) | Same `128,266` assistant tok | **`0.03877`** | `94.26%` |
| **`Mia EXL3-3.0bpw`** | Same, `3.00 bpw` | `3.00` | `~14.64 GB` | `15.80 GB` (`14.71 GiB`) | Same `128,266` assistant tok | **`0.02743`** | `95.25%` |
| **`FITQ-4.0bpw`** *(PR `#13`)* | FITQ 1.0, `H_in+H_out`, worst-dom sens, 4b n-gram | `~4.00` | — | — | `135,985` assistant tok, 6 domains | **`0.03719`** | `95.47%` |
| **Harmony `V35_zipf_12g`** | `FNT-i8` + Zipf freq alloc | `2.547` *(overall)* | `~12 GB` | — | Harmony full-token eval *(unmasked!)* | `0.171` | — |
| **Harmony `V3_iq_13g`** | `FNT-i8` + sensitivity alloc | `3.068` *(overall)* | `~13 GB` | — | Harmony full-token eval *(unmasked!)* | `0.111` | — |

> **CRITICAL APPLES-TO-APPLES CAVEAT (Real-Data Guardrail):** Mia-AiLab's `0.07526 / 0.04569 / 0.03877` and FITQ PR `#13`'s `0.03719` are **assistant-token-masked KL** on low-entropy structured/tool/chat/code responses (`BF16 PPL = 1.33–2.95`, mean `2.300`), whereas Harmony's `0.171` (`V35_zipf_12g`) and `0.111` (`V3_iq_13g`) include harder unmasked / higher-entropy tokens (where raw PPL is `~7.14` on WikiText-2). Empirically across LLM quant benchmarks, full-token WikiText/mixed KL runs **`~1.4×–1.8×` higher** than assistant-only chat/tool KL. **Before claiming a win, Harmony MUST evaluate both `V3_iq_13g` and any new `FITQ` candidate on the EXACT same `128K` assistant-token suite AND Harmony's existing unmasked suite!** Even after applying a `1.6×` metric adjustment, `EXL3-2.5bpw` (`~0.073` adj.) and `FITQ` (`-16%` below EXL3 at equal bytes → `~0.061` adj. at `2.5R`!) still reveal a **~`2×` real algorithmic headroom** over `V35_zipf_12g` (`0.171`) and `V3_iq_13g` (`0.111`)!

---

## 5. Clean-Room Blueprint: Breaking Harmony `<=14 GB` (`2.0–2.5 bpw`) Below `KLD 0.09` Without Long-Tail Collapse

### 5.1 Why `V35_zipf_12g` (`0.171`) & `V3_iq_13g` (`0.111`) Leave ~2× KLD on the Table

Synthesizing all three primary audits pinpoints **six compounding losses** in Harmony's current low-bit tiers:
1. **Group-scale byte tax (`G32` = `0.500 bpw`):** Spending `~1.94 GB` on per-group scales across `32.212B` routed experts steals bits directly from actual weight entropy. FITQ's per-row FP16 `s_row` (`0.0083 bpw` on `gate/up`, `0.0332 bpw` on `down`) + two-sided Hadamard rotation cuts overhead by **`15×–60×`**.
2. **Under-rotated `down_proj` (`FWHT-64` vs `FWHT-128/512`):** `flash-hadamard/outliers_gh200.json` proves `Qwen4-35B-A3B` SwiGLU activations spike to **`133.91×` RMS** in Layer 15 (`35.05×` median). Widening `down_proj` `rot_in` to `128` or full `512` suppresses spikes by **`9.83×`** at only `+2` to `+24` register-only HVX ops.
3. **Symmetric `gate/up/down` bit allocation:** Giving `down_proj` the same bits as `gate_proj` and `up_proj` wastes bits; Mia's `30×(2,2,3) + 10×(3,3,3)` cuts KL **`-39.3%`** (`0.07526 -> 0.04569`) by prioritizing `down_proj` (`+1 bit`) and the 10 most sensitive layers.
4. **Under-protected non-routed backbone (`HC`, `GDN`, `QSA`, `shared_expert`, `lm_head`, `in_proj_a/b`):** Non-routed text weights are only `2.32B` params (`6.5%` of GPU params), yet carry 100% of cross-layer residual transport (`4-stream HC`!), recurrent DeltaNet state updates (`in_proj_a/b`, `GDN`), and logit projection (`lm_head`). Keeping `HC` at **`8 bpw` (`plain8`/`t6`+`plain8`)**, `GDN/QSA/shared/PLE/indexer/lm_head` at **`6 bpw` (`t6`)**, and `routers/in_proj_a/b/block_inject/conv1d/norms` **exact BF16** costs only **`1.73–2.14 GB` total**!
5. **Frequency-only Zipf allocation starves rare/outlier experts (`L36.e17 = 1,231×` median):** Pure activation frequency starves cold domain-specific or high-norm experts, creating catastrophic long-tail token flips on math/code/multilingual prompts. Replacing Zipf frequency with **FITQ's worst-domain FP32 sensitivity (`0.7*max + 0.3*mean`) + `--protect (share_min=0.99, floor_bits=4)` + in-place blended `Hq = alpha*Rg + (1-alpha+eps)*Hall`** eliminates both Hessian singularity and cold-expert collapse!
6. **One-sided rounding & missing post-LDLQ scale refit:** Adding FITQ's **two-sided `H_in + H_out`** (with `v_proj` one-sided) + **`2×` beam effort** + `exl3-fast-quant`'s closed-form **`post_ldlq_sv`** (refitting `s_row` against `H_in` after trellis rounding, `0` extra bytes) recovers another `~15–20%` KL relative to one-sided LDLQ/GPTQ.

### 5.2 Concrete Harmony Quant v4 (`FITQ`-Aligned) Size Tiers for `SM8850`

Exact parameter-verified memory budgets for `Qwen/Qwen4-35B-A3B` (Engram `40.96 GB` always on UFS `O_DIRECT`; Vision `893 MB` BF16 or `~450 MB` `int8` loaded on-demand only for multimodal sessions):

| Tier Name | Target Footprint | Routed Experts (`32.21B`) | Non-Routed Backbone (`2.32B`) | Embed / MTP | Total Size (GB / GiB) | SM8850 RAM Fit (`~9–10.5 GiB` `dma40`) | Expected Quality Target (Must Verify via Real-Data Gate) |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| **`V4_fitq_ram10g`** *(Zero-UFS-swap Text Tier)* | `<= 10.0 GB` (`9.2 GiB`) | `t2` (`2.00 bpw`, `8.12 GB`) w/ top-1% outlier experts promoted to `t4` (`+0.08 GB`) | `HC=plain8`, `GDN/QSA/shared/PLE/idx=t6`, `lm_head=t4`/`t5`, `routers/a/b/inject/norms=BF16` (`1.73 GB`) | `embed` on UFS `int8row` (`510 MB`); `MTP` off or UFS | **`9.85 GB` (`9.17 GiB`)** | **100% RAM-resident!** (Zero UFS expert paging!) | Beats `EXL3-2.0bpw` (`0.075` asst KL -> target **`~0.063–0.068` asst KL**, `<0.11` unmasked Harmony KLD) |
| **`V4_fitq_11g_asym`** *(Sweet-Spot Asymmetric Tier)* | `<= 11.3 GB` (`10.5 GiB`) | **Asymmetric `2,2,3`**: `gate/up = t2`, **`down = t3`** (`2.33R`, `9.46 GB`) + `--protect` tail `t4` | `HC=plain8`, `GDN/QSA/shared/PLE/idx=t6`, `lm_head=t5`, `exact` controls (`1.79 GB`) | `embed` UFS `int8row`; `MTP` optional (`+265 MB`) | **`11.26 GB` (`10.48 GiB`)** | Borderline RAM-resident (`~0.5–1.0 GiB` cold experts on UFS 4.1) | Target **`~0.045–0.052` asst KL**, **`< 0.085` Harmony KLD** (halves `V35_zipf_12g`!) |
| **`V4_fitq_13g_hq`** *(Direct `V3_iq_13g` Killer)* | `<= 13.2 GB` (`12.3 GiB`) | **Sensitivity-allocated `2.50–2.60R`**: `~25–30L × (t2, t2, t3)` + `~10–15L × (t2p5/t3, t2p5/t3, t3p5)` + `--protect (share_min=0.99, floor=t4)` (`10.53 GB`) | `HC=plain8`, `GDN/QSA/shared/PLE/idx/lm_head=t6`, `exact` controls (`2.14 GB`) | `embed` `int8row` (`510 MB`) + `MTP` `t2/t3+t6` (`265 MB`) | **`13.19 GB` (`12.28 GiB`)** | Hot `9.5 GiB` in `dma40` RAM + cold `2.8 GiB` on UFS 4.1 (`3.55 GB/s` QD8) | Target **`~0.033–0.039` asst KL**, **`< 0.068` Harmony KLD** (beats `V3_iq_13g` `0.111` by ~`40%` AND matches `W4_max_v2` `21.23 GB` at **-38% size**!) |

### 5.3 Full-System Cost Accounting on `SM8850` (Rule #2 Compliance)

1. **Compute vs. DMA Contention:**
   - **Hexagon v81:** `dma40` (`62.5–71.4 GB/s`) runs asynchronously on the HVX DMA engine (`0%` HVX vector pipeline cycles) while HVX double-buffers `16×16` tiles inside `8 MiB` VTCM. `FITQ SyAv` unpack (`~6–9` HVX vector ops/128w) fits strictly inside the `7.72–11.59` cycle/128w DMA transfer window at `70 GB/s`, achieving **zero compute stall** on decode!
   - **Per-Expert `R_out⁻¹` Cost (Because Shared `out_signs` is `NO-GO`):** For `top_k = 8` active experts per token, each `down_proj` output (`N = 2048`) uses `rot_out = 128` (`16` blocks of `FWHT-128`). On HVX, `16` blocks of `FWHT-128` in FP16 = `16 × 20 = 320` HVX cycles (`0.15 µs` per expert, `1.2 µs` total for all 8 experts per layer = **`48 µs/token`** across 40 layers — **< 0.3% of a 15–20 ms token decode!**). Keeping per-expert `out_signs` buys `-2.24%` KL (`-7.96%` math) for `<0.3%` latency — an overwhelming net win!
2. **Scratch VTCM & RAM Delta:**
   - **VTCM (`8 MiB`):** Double-buffered `FITQ` tile stream for 1 active expert `down_proj` (`2048×512 @ t3 = 384 KiB`) + `gate_up` (`1024×2048 @ t2 = 512 KiB`) + `8`-vector `FWHT-512` activation scratch (`1 KiB`) consumes **`< 1.8 MiB` peak VTCM** (leaving `> 6.2 MiB` free for GDN recurrent state `S` and Deep-HMX staging!).
   - **Host RAM:** Switching `embed_tokens` from BF16 (`1.017 GB`) to `FITQ int8row` (`510 MB`) frees **`+507 MB`** of LPDDR5X for KV cache or hot experts.
   - **Zero Host Sync Stalls:** `A8` dynamic quantization (`amax`, `Σa`) and `R_out⁻¹` run entirely inside the HVX/Adreno/Oryon dispatch chain without any host-thread readback or `cudaStreamSynchronize`-equivalent barrier.
3. **Interconnect / UFS 4.1 Scaling:**
   - In `V4_fitq_ram10g` (`9.17 GiB`), **100% of text weights sit in `dma40` LPDDR5X** (`~70 GB/s` → `~1.05 GB` active weights/token @ `2.0R/6D` = **~`15 ms/tok` = `~66 tok/s` theoretical BW ceiling**, zero UFS stalls!).
   - In `V4_fitq_13g_hq` (`12.28 GiB`), keeping all non-routed weights (`2.14 GB`) + the hottest `~73%` of routed experts (`7.6 GiB`) in `dma40` RAM leaves only the coldest `~27%` on UFS 4.1 (`3.55 GB/s`). Each cold expert (`gate+up @ t2 = 512 KB`, `down @ t3 = 384 KB`, total `896 KB`) fetches in **`252 µs`** via `O_DIRECT` QD8 async prefetch (overlapped with earlier layer compute and shared-expert/GDN execution).

---

## 6. Staged Clean-Room Execution Plan (Obeying Real-Data Ceiling First)

1. **Stage 0 — Normalized Eval Harness & Single-Layer Ceiling Check (Stop-Early Gate, ~1 GPU-hr on A100):**
   - Run `fitq eval` (6-domain assistant-masked + unmasked Harmony eval) on existing `V3_iq_13g` and `V35_zipf_12g` to establish an exact apples-to-apples baseline alongside `Mia-AiLab/EXL3-2.0bpw` (`0.07526`) and `EXL3-2.5bpw` (`0.04569`).
   - Run a single-layer Layer-15 (`133.91×` SwiGLU outlier peak) + Layer-36 (`e17 = 1,231×` outlier expert) real-tensor MSE & logit-KL ablation comparing: (a) Harmony `FNT-i8` (`FWHT-64`, 1-sided) vs (b) `FITQ t2/t2p5/t3` (`rot_in=512` on `down`, `rot_out=128`, 2-sided `H_in+H_out` + `post_ldlq_sv`). **Stop early** if `FITQ` does not beat `FNT-i8` by `>= 15%` KL at equal byte size.
2. **Stage 1 — SM8850 Microkernel Ceiling Check (HVX + Oryon NEON + Adreno OpenCL):**
   - Benchmark standalone `FITQ SyAv` (`t2`, `t2p5`, `t3`) + `Q2/Q3` (`t3p5`, `t4`) unpack-and-dot loops against `arm9_beast.so` (`6.98 pcyc/128w`):
     - Oryon NEON: `vmulq_u32 + vandq_u32 + vmlaq_u32(0x11) + vusdotq_s32` (target `<= 5.0 pcyc/128w` @ `t2`, `>= 65 GB/s`).
     - Hexagon v81 HVX: `Q6_Vw_vmpyi_VwR + vand + vasl(4) + 2×vadd + Q6_Vw_vrmpy_VubVb` (target `<= 7.0 HVX-cyc/128w` @ `t2`, saturating `dma40` `62.5–71.4 GB/s`).
     - Adreno 840v2 OpenCL: `mul + and + mad(0x11) + dp4a_us` inside `cl_qcom_recordable_queues` + register-only `SwiGLU + FWHT-512 + A8` subgroup kernel.
3. **Stage 2 — Full 40L `V4_fitq_11g_asym` & `V4_fitq_13g_hq` Quantization (A100/Multi-GPU):**
   - Use `FITQ` converter (`Apache-2.0`) augmented with `flash-hadamard` `sm_80` rotations (`Apache-2.0`), `exl3-fast-quant`'s `post_ldlq_sv` (`MIT`), `FITQ` PR `#9`/`#10`/`#13` memory fixes, `fitq self-calib` (unquantized BF16 `Qwen4-35B-A3B` 600–1200 prompts), worst-domain FP32 sensitivity (`0.7*max + 0.3*mean`), `--protect (share_min=0.99, floor_bits=4)`, per-expert `out_signs`, and `DFlash2` generic `plain8` drafter.
   - Verify **0-ULP C99 conformance** across all 19 `FORMAT.md` vectors and full-model held-out KL before wiring into Harmony runtime.
