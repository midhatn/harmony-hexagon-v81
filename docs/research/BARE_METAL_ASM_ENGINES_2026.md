# Bare-Metal & Hand-Written Assembly LLM Inference Engines Survey (December 2026)

> **Date:** `2026-12-08` · **Target Silicon:** Qualcomm Snapdragon 8 Elite Gen 5 (`SM8850`, Hexagon `v81` cDSP, Adreno `840v2`, Oryon Gen 3 ARM64 CPU, `16 GB` LPDDR5X / `~9.15 GiB` `MemAvailable`, UFS 4.1, Android 16) · **Target Model:** `Qwen/Qwen4-35B-A3B` (`Apache-2.0`, 40L × 256E top-8 MoE + 20B Engram `PLE` at `blk.1` + MTP `blk.40` = 55.48–56.8B params).
> **Scope:** Exhaustive primary-source survey of **24 repositories**, **40+ PRs/issues**, and **3 peer-reviewed/preprint papers** covering Qualcomm Hexagon DSP assembly, CPU/GPU bare-metal ASM engines, cross-IC shared-memory tricks, and exact SPDX license compatibility for a clean-room **`Apache-2.0`** release.
> **Companion docs:** `docs/ONLINE_RESEARCH_2026.md`, `docs/PRIOR_WORK_DIAMOND_ASM.md`, `docs/HEXAGON_V81_QUANT_SURVEY.md`, `docs/HYPER_INFERENCE_RESEARCH_2026.md`.
> **Evidence discipline:** Every code macro, PR delta, star count, commit date, and license below was verified directly against raw GitHub source files, GitHub API metadata, arXiv HTML, or our own live SM8850 probes (`#25`, `#62`, `#97`, `#104`, `#107`). Unverified third-party claims (e.g., closed-source social posts) are labeled explicitly.

---

## Executive TL;DR & Live SM8850 Anchor

Across the December 2026 bare-metal inference landscape, **five high-leverage findings** directly upgrade Harmony's SM8850 engine:

1. **40-bit Hexagon `v81` User-DMA (`desc_type = 10`) breaks the `3.50 GiB` 32-bit DSP VA wall in pure upstream code:** Verified verbatim in `ggml-hexagon` (`htp/dma-queue.h` + `htp/main.c`): combining `HAP_mem_request(HAP_MEM_MAP, HAP_MEM_FLAGS_EXTENDED_MAP)` with `dma_descriptor_2d` fields `src_upper:8` / `dst_upper:8` + `desc_type = 10` (`2D 40-bit mode`, even for contiguous 1D copies via `nrows = 1`) addresses up to **1 TiB (`40-bit`)** directly from uDMA with `release(%0):at` preceding `dmstart`/`dmlink`. Note `1D` descriptors (`desc_size = 0`) remain 32-bit-only.
2. **Online Rudin-Shapiro-32 FWHT + `Deep-HMX 64C` INT8 (`U8×S8`) is now the proven Hexagon `v81` prefill workhorse:** `llama.cpp#32582` (`ggml-hexagon 2.0`, merged `2026-11-26`) boosted Galaxy S26+ (`SM8850` / `v81`) Gemma-4-E2B `Q4_0` prefill **`+47.5%`** (`5,614 → 8,279 tok/s`) and decode **`+10.5%`** (`35.19 → 38.89 tok/s`). Adding online Rudin-Shapiro-32 FWHT (`llama.cpp#33347`, merged `2026-11-30`, made default for `Q6_K`/`Q8_0`/`F8_E4M3` in `#33581`) cuts real WikiText-2 KLD by **`3.2×–3.9×`** (`+1.6%` to `+5.2%` top-1 agreement) while avoiding the FP16 HMX `±65504` overflow bug (`#32198`) and matching Qualcomm `MixFold`'s **`−42%` to `−62%` SoC energy reduction** for tiled INT vs FP16 MMA.
3. **16-copy skewed VTCM LUT (`516 B` stride = `4 B` bank skew, `~8.3 KB`) heals legacy `vgather` stalls without changing Harmony's native zero-LUT path:** `llama.cpp#33407` (merged `2026-12-01`) drops colliding HVX `vgather` lanes from `~48 → ~3`, adding **`+9.1%` to `+17.2%` 1-core TG** on `IQ2_XXS` models. **Applies directly to legacy `IQ3_XXS` vectorization** (`#103`), while Harmony's native planar `HVX_W4_G64` (`320.0 GB/s`) and `HVX_W3_G64` (`163.1 GB/s`) remain **zero-LUT** (`7–14×` faster than single-copy `22.7 GB/s` `vgather`).
4. **Google `XNNPACK` (`BSD-3-Clause`) now ships open-source Hexagon HMX + HVX GEMM microkernels** (`XNN_ENABLE_HMX` + `XNN_ENABLE_HVX` in `src/configs/gemm-config.c:411`), alongside `qp8_f32_qc2w` (2-bit), `qp8_f32_qc4w`, `qp8_f32_qb4w`, and KleidiAI dispatch; meanwhile **`qualcomm/QHLHub`** (`BSD-3-Clause`) and **`qualcomm/hexagon-mlir`** (`BSD-3-Clause`, Triton→HVX/HexKL) are officially open-sourced, while **`haozixu/htp-ops-lib`** has **no license file** (`lic=None` — clean-room reference only) and **`Pixfanthav/Kengine`** is **`GPL-3.0`** (strictly excluded).
5. **Cross-IC coordination primitives are now validated end-to-end on live SM8850 silicon:** `HEX_L2_LINE_SIZE = 128` separation on all producer/consumer indices (`idx_write`/`seqn` vs `idx_done`/`barrier`), Hexagon `pause(#255)` + `qurt_hvx_unlock()` before `qurt_futex_wait()`, `DMA_PROXY_POLL_COUNT = 2000` on `v81+` (vs `1` on `≤ v79`), `64 B` cache-flush stride (not `128 B`!) for `Q6_dccleaninva_A`, Oryon `6T [2..7]` static/steal pool (avoiding the `8T` spin cliff `72.98 → 31.8 GB/s`), and Harmony's newly proven **`NG-FASTRPC-10S-WDOG` `4.0 s` cooperative slice re-entry** (`~25 µs` every 4 s = `0.0006%` overhead).

### Anchor Table: Harmony's Verified Live SM8850 Measurements (Redmagic 11 Pro `NX809J`)

Every trade-off and expected speedup in Section 4 is anchored to these real-silicon measurements (not synthetic roof guesses):

| Source | Metric / Configuration | Measured Value (SM8850 `v81`, `2,112 MHz` cDSP, `1,785 MHz` HMX) | Notes |
|---|---|---|---|
| `#25` | Solo `uDMA` (`src_bypass=1`, DDR → VTCM) | **`75.36 GB/s`** (`0%` HVX cycles) | `71.66–72.78 GB/s` sustained ABBA (`#62`) |
| `#25` | Peak HMX compute | **`27.41 TFLOPS`** | `8 MiB` VTCM; `8× 128 B` HVX units |
| `#25` | 32-bit DSP VA limit (`HAP_mmap2`) | **`3.50 GiB`** | Bypassed via `HAP_MEM_FLAGS_EXTENDED_MAP` + 40-bit uDMA (`desc_type=10`) |
| `#25` | HVX `vgather.w` single-copy LUT | **`22.7 GB/s`** (`16.6 GB/s` FP16) | 3.3–4.5× slower than uDMA — banned for native Harmony codecs |
| `#25` | HVX planar zero-LUT unpack (`W4_G64→i8` / `W3_G64→i8` / `W4_G64→FP16`) | **`320.0` / `163.1` / `75.4 GB/s`** | Zero bank conflicts; `unpack_tile32_w4_f16 = 40.4 pcyc` (**`19.1 ns`**, `#97`) |
| `#25` | Oryon Gen 3 ARM SME (FP16) | **`0.34 TFLOPS`** | **80× slower than HMX** — skip SME GEMM offload! |
| `#25` | UFS 4.1 `O_DIRECT` seq (`1.18 MB` QD8) / Engram (`16×4 KB` QD16) | **`3,551.4 MB/s`** / **`0.12 ms/tok`** (`528.9 MB/s`) | Per expert: `W4=470.6 µs`, `W3=359.8 µs`, `W2=249.1 µs` |
| `#62` | `DCVS_v3 MAX` (`CENG_bus MAX`) solo CPU `6T [2..7]` NEON | **`69.72–72.98 GB/s`** (up from `53.9–58.5`) | **`8T` spin-contention collapses to `31.8 GB/s`!** |
| `#62` | Adreno `840v2` OpenCL `DP4A-COL` vs `convert_half4` | **`59.07 GB/s`** vs **`3.69–4.06 GB/s`** | **`16.0×` cliff**; `100.6 µs` noop RTT; `5.0 GiB` zero-copy ION (`0x40A8/0x40A9`) |
| `#62` | Concurrent ABBA: `uDMA + CPU 6T W4` (Path 3 winner) | **`58.13 + 12.05 = 70.19 GB/s`** | Cuts `K=1` MoE (`176` T1 + `144` T2 `W4_G64`) **`14.16 → 7.73 ms`** |
| `#62` | Concurrent ABBA: `uDMA + GPU DP4A-COL` / `Trio` | `55.94+13.10=69.04` / `45.26+9.93+13.07=68.26 GB/s` | Shared LPDDR5X NoC ceiling `~68–73 GB/s` |
| `#97` | Live HVX ASM microkernel speedups vs scalar C | `dot_i8 = 988×`, `dot_u8_i8 = 1,003×` | `55.48B` `IQ3_XXS` `tok1` `cos=1.000000000`, `KL=1.830e-09` |
| `#104` | `seq4` (`K=4`) live Path-3 Hybrid Tier-2 A/B (`IQ3_XXS`) | **`6.136 s`** vs `9.836 s` (`copy`, **`1.60×`**) / `9.020 s` (`ref-c`, **`1.47×`**) | Real-silicon full 40L + `lm_head`; `cos=0.999999997` |
| `#104` | `NG-FASTRPC-10S-WDOG` (SM8850 Android 16 CDSP) | Single FastRPC killed at **exact `10.0 s`** (`0x8000040d`) | Fixed via `4.0 s` cooperative slice re-entry (`~25 µs` = `0.0006%`) |
| `#107` | Live silicon vs x86_64 `host-ref` across all 3 heads | `tok1 final/mtp cos=1.000000000`, `dflash2 7/7 exact`, `seq4 mtp 0.999999999` | Zero silicon numerical error |

---

## 1. Qualcomm Hexagon DSP Bare-Metal & Assembly Engines / Toolchains

### 1.1 Paolo Rosson (`@redp314` / `paolorosson.com` / `pangoleen`)

* **Canonical links:** [`github.com/pangoleen`](https://github.com/pangoleen) · [`paolorosson.com/notes`](https://paolorosson.com/notes)
* **Verification status (as of `2026-12-08`):** **Closed-source / no write-up published yet.** Direct fetch of `paolorosson.com/notes` shows only 3 earlier notes (`2026-09-09` Qwen3.8-Flash-Next 125B on DGX Spark `33 → 52 tok/s`, `2026-09-02` Qwen3.8-27B on DGX Spark `387 tok/s` across 32 streams with SGLang+NVFP4+DFlash2, `2026-08-04` EvenMic for Even Realities G2 glasses). GitHub `github.com/pangoleen` has no Qwen4/Hexagon repository pushed yet.
* **Reported demo claims (secondary tech press summary of Dec 7, 2026 X post — *unverified by source inspection*):**
  * **Hardware:** Samsung Galaxy Z Fold 8 (Snapdragon w/ **Hexagon `v81`** NPU).
  * **Stack:** Custom pure-C bare-metal engine inside **Termux**, bypassing `llama.cpp` and Qualcomm QNN.
  * **Headline techniques:** Fusing MoE execution inside Hexagon `v81`'s `8 MiB` VTCM scratchpad + streaming the 20B Engram (`PLE`) n-gram table on demand from UFS flash. Note: references to `Deep-HMX 64C` map directly to the verified `v81` dual-`:deep` `U8×S8` HMX instruction (`activation.ub = mxmem(...):deep` + `weight.b = mxmem(...):deep`, see Sec. 1.5).
  * **Reported numbers (unverified):** `~520 tok/s` prefill, `~22 tok/s` decode, `~6 GB` RAM footprint.
  * **Unknowns (do not assume):** Exact weight bpw/quant format, active cold-expert cache miss rate, and MTP-1 acceptance rate are **not** publicly disclosed. On SM8850's `~72–75 GB/s` sustained LPDDR5X ceiling, `22 tok/s` decode corresponds to `≤ 3.3–3.4 GB/tok` total read bandwidth (achievable with `W2/W3` active experts + MTP-1 `AL ≈ 1.6–1.9` or hot-expert caching, NOT with unpruned `Q8_0` dense + `W4` cold UFS misses).

### 1.2 `ggml-org/llama.cpp` `ggml-hexagon` (`v69`–`v85`) PR Catalog & Primary Source Audit

* **Repo:** [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (`MIT`) — primary maintainer `@max-krasnyansky`.
* **Architecture (`ggml/src/ggml-hexagon/htp/CMakeLists.txt`):** Compiles target-specific skeletons `libggml-htp-v{73,75,79,81,85}.so` (with post-build `htp-swiv.py` SWIV ELF section injection). Contains **44 C source units** including dedicated **`lightning-indexer-ops.c`** (`85.2 KB`, HMX-accelerated sparse attention indexer), **`dsv4-hc-ops.c`** (`84.2 KB`, fused Hyper-Connection mixers with magic-add `1.5×2^23` HVX fast sigmoid), **`gated-delta-net-ops.c`**, **`flash-attn-ops.c`**, **`matmul-hmx-w8a8.c`**, **`matmul-hmx-f16.c`**, **`matmul-hvx.c`**, **`dma-queue.c`**, **`dma-proxy.c`**, **`hmx-queue.c`**, and **`work-queue.c`**.
* **Historical origin of FP16 HMX macros:** `htp/hmx-utils.h:2` explicitly credits [`haozixu/htp-ops-lib`](https://github.com/haozixu/htp-ops-lib) (`★79`, paper [`arXiv:2509.23324`](https://arxiv.org/abs/2509.23324), companion fork [`haozixu/llama.cpp-npu`](https://github.com/haozixu/llama.cpp-npu)), whose FP16 HMX Crouton inline ASM was derived from the removed `qhl_hmx` sample in Hexagon SDK 5.x. *(License caution: `haozixu/htp-ops-lib` itself has **no `LICENSE` file** on GitHub; use MIT-licensed `llama.cpp` or clean-room documentation only.)*

#### Comprehensive `ggml-hexagon` PR & Issue Catalog (Nov–Dec 2026)

| PR / Issue | Status & Date | Author | Diff Size | Technical Summary & Verified Measured Impact | Link |
|---|---|---|---|---|---|
| **`#34082`** | Open `2026-12-08` | community | — | Adds Hexagon `v69` (SM8450 / 8 Gen 1) backend support with FP16 HMX | [PR #34082](https://github.com/ggml-org/llama.cpp/pull/34082) |
| **`#34064`** | Open `2026-12-08` | community | — | Allows 16-aligned 2D float weights on tiled HMX FP16 | [PR #34064](https://github.com/ggml-org/llama.cpp/pull/34064) |
| **`#34016`** | **Merged `2026-12-08`** | community | — | **Critical compiler bugfix:** `HEXAGON_Tools 21.0.04` (`SDK 6.7`) miscompiles `qf32` PHI across `if (nloe >= 32)` in `hvx_copy_f32_f16_loop_body`, emitting `vadd(.sf,.sf)` on raw `qf32` bits (`~1e31`/`NaN` on tails `n % 64 != 0`). On `Qwen4-35B-A3B-mmproj-F16` (`320×320`), fixed `2,625 NaNs, cos 0.16 → 0 NaNs, cos 0.996676`. Fix: convert `v_lo`/`v_hi` `qf32 → sf` unconditionally before branch! | [PR #34016](https://github.com/ggml-org/llama.cpp/pull/34016) |
| **`#33861`** | **Merged `2026-12-06`** | `max-krasnyansky` | `+282/-131` (6f) | Mixed quant types in fused `MUL_MAT_NX` (back-to-back `MUL_MAT` sharing activation input across different weight types — e.g., `Q4_0` + `Q2_0` or `gate`+`up` mixed precisions) across HMX-FP16, HMX-W8A8, and HVX paths. | [PR #33861](https://github.com/ggml-org/llama.cpp/pull/33861) |
| **`#33831`** | **Merged `2026-12-06`** | `max-krasnyansky` | — | **Chunked HMX Gated DeltaNet (GDN) prefill** + per-HVX DDR scratchpad (keeps worker stacks small) + GDN replay DMA FIFO bugfix + ubatch-1 `SSM_CONV+CONCAT+CPY+SILU` fusion fix + 8/4-row batched FP16 RMSNorm (4-way `f32` sum-of-squares) + uber-fused `HTP_OP_RMS_NORM_MUL_GLU` (5 GLU variants). **Measured:** Qwen3.5-4B `Q4_0` 4K prefill **`4,324 → 5,161.7 tok/s` (`+19.4%` on `v85`)**; Qwen3.5-2B dual-`v73` `4,702 → 4,905 tok/s`. | [PR #33831](https://github.com/ggml-org/llama.cpp/pull/33831) |
| **`#33828`** | Open issue `2026-12-05` | community | — | Documents that tiled Hexagon matmul supports `IQ2_XXS`, `Q2_K`, `Q4_K` (plus `Q1_0`, `Q2_0`, `IQ4_NL`, `MXFP4`), **NOT `IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`**. Running `Qwen3.8-27B-GSQ-RCO-IQ2_S` on SM8850 `v81` splits the graph into **262 fragments** due to CPU fallbacks. | [Issue #33828](https://github.com/ggml-org/llama.cpp/issues/33828) |
| **`#33604`** | Closed `2026-12-05` | community | — | **Zero-cycle FP16 subnormal guard:** When `vtcm_scale[0] < 0.01`, boost weight scale `256×` (`2^8`) before FP16 dequant and set HMX hardware column scale to `0x1c00` (`1/256`) via `hmx_init_column_scales`. **Measured on SC8480XP (`v81`):** Inkling 2 Mini NVFP4 `blk.12` RMS error **`6.6% → 0.38%` (`17×` drop, 0 extra DSP cycles!)**. | [PR #33604](https://github.com/ggml-org/llama.cpp/pull/33604) |
| **`#33741`** | **Merged `2026-12-04`** | `max-krasnyansky` | `+1732/-714` (7f) | FlashAttention overhaul: parallel mask scan + 32-bit `cmask` (`Bc=1024`) skipping fully-masked KV tiles before HMX; 4-row-quad softmax in L1D; fused `Q8_0` KV dequant+interleave; **removed HVX→scalar `vextract` roundtrips & software divs** → **`1.1×–1.9×` faster prefill FA (`v85`), `1.1×–1.5×` (`v75`)**. Adds vectorized HVX range check falling back to FP32 epilogue on inf/overflowing `F8_E4M3`/`NVFP4` scales. | [PR #33741](https://github.com/ggml-org/llama.cpp/pull/33741) |
| **`#33581`** | **Merged `2026-12-04`** | `max-krasnyansky` | `+646/-366` (13f) | Microkernel optimizations for fused GLU + W8A8 weight rescale; reduced worker thread stack; promotes **`GGML_HEXAGON_MM_FWHT=1` (auto) to default** for `Q6_K`, `Q8_0`, and `F8_E4M3`. | [PR #33581](https://github.com/ggml-org/llama.cpp/pull/33581) |
| **`#33565`** | **Merged `2026-12-04`** | `tboinovski1` | `+753/-18` (6f) | Adds `DSV4_HC_COMB` fused Hyper-Connection combine op on Hexagon HTP. | [PR #33565](https://github.com/ggml-org/llama.cpp/pull/33565) |
| **`#33497`** | **Merged `2026-12-02`** | `max-krasnyansky` | — | Fixes `F8_E4M3` quant scale handling on Hexagon HTP. | [PR #33497](https://github.com/ggml-org/llama.cpp/pull/33497) |
| **`#33407`** | **Merged `2026-12-01`** | `ebateni` | `+37/-7` (4f) | **16-copy skewed VTCM LUT for `IQ2_XXS` `vgather`:** Replicates `512 B` grid `16×` spaced **`516 B` apart (`4 B` skew → different VTCM banks, `~8.3 KB` total)**; lane `h` reads copy `h % 16`. Colliding lanes drop `~48 → ~3`. **Measured 1-core TG:** Nemotron-3.5-Bolt-74B **`6.81 → 7.71` (`+13.2%`)**, Qwen3.5-35B-A3B **`19.02 → 20.75` (`+9.1%`)**, Qwen3.5-4B **`17.75 → 20.81` (`+17.2%`)** (`4`-core: `+10.5%` / `+1.3%` / `+13.1%`). Prefill flat. | [PR #33407](https://github.com/ggml-org/llama.cpp/pull/33407) |
| **`#33347`** | **Merged `2026-11-30`** | `max-krasnyansky` | `+13576/-8799` (72f) | **Online Rudin-Shapiro-32 FWHT** (`max \|H_32(D)\| = 8` vs `32`) for W8A8 HMX `MUL_MAT`/`MUL_MAT_ID` + Quant Scales (`#28898`). **Measured `v81` WikiText-2 KLD drop (`3.2×–3.9×`!):** see table below. | [PR #33347](https://github.com/ggml-org/llama.cpp/pull/33347) |
| **`#33166`** | **Merged `2026-11-27`** | `max-krasnyansky` | — | Correctness fixes for INT HMX dynamic quantization / rescaling. | [PR #33166](https://github.com/ggml-org/llama.cpp/pull/33166) |
| **`#32582`** | **Merged `2026-11-26`** | `max-krasnyansky` | `+36683/-13892` (111f) | **`ggml-hexagon 2.0`:** INT HMX (`w8a8` w/ `2K` kgroup dynamic quant), automatic `f32→f16` graph lowering, all ops converted to generic DMA pipelines (eliminates manual dirty-range tracking). **Galaxy S26+ (`SM8850`/`v81`) Gemma-4-E2B `Q4_0`:** `pp3912` **`5,614.1 → 8,279.4 tok/s` (`+47.5%`)**, `tg127` **`35.19 → 38.89 tok/s` (`+10.5%`)**. **QRD `v85` sweep:** `pp1024` **`+30.4% to +67.5%`**, `pp4096` **`+27.2% to +64.3%`**, `tg128` **`+9.9% to +30.2%`**. | [PR #32582](https://github.com/ggml-org/llama.cpp/pull/32582) |
| **`#32994`** | Open issue `2026-11-25` | community | — | `GGML_HEXAGON_HOSTBUF=1` garbage output on Qwen3.5 `v75`/`v81` (S26 Ultra `SM8850`, DMA64 on): Q/K RMSNorm reads stale host buffer; `HOSTBUF=0` fixes it. | [Issue #32994](https://github.com/ggml-org/llama.cpp/issues/32994) |
| **`#31277`** | **Merged `2026-11-25`** | `max-krasnyansky` | — | Improves DDR bandwidth utilization in transposed `CONCAT` on Hexagon. | [PR #31277](https://github.com/ggml-org/llama.cpp/pull/31277) |
| **`#32198`** | Open issue `2026-11-13` | community | — | FP16 HMX `MUL_MAT_ID` returns `inf`/`NaN` on `v81` when activations or outputs exceed `±65504` (`gemma-4-26B` `±1e5` → `NMSE = 0.12`, 4 non-finite outputs, clamped to `6.45e4`). Direct argument for INT8/FP32 epilogue or dynamic rescaling. | [Issue #32198](https://github.com/ggml-org/llama.cpp/issues/32198) |
| **`#32992`** | Open `2026-12-01` | community | — | Releases Linux page cache copy of each tensor after buffered read (`posix_fadvise` — prevents Android `lmkd` kill during loading). | [PR #32992](https://github.com/ggml-org/llama.cpp/pull/32992) |

**Verified `v81` WikiText-2 KLD Table from `llama.cpp#33347` (`MMSEL=3` W8A8 vs `MMSEL=2` FP16 HMX ref, `c=2048`):**

| Model (`v81` `HTP0`) | FP16 PPL | `FWHT=0` KLD | `FWHT=1` KLD | KLD Drop | `FWHT=0` RMS `dp` | `FWHT=1` RMS `dp` | Top-1 Agree (`0 → 1`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-4B-Q4_0` | 14.91 | 0.012358 | **0.003843** | **3.2×** | 2.583% | 1.375% | 94.92% → **96.53%** |
| `Qwen3.8-4B-Q4_K_M` | 14.14 | 0.008830 | **0.002676** | **3.3×** | 2.118% | 1.167% | 94.82% → **96.87%** |
| `Qwen3-4B-Q4_0` | 23.65 | 0.024310 | **0.006259** | **3.9×** | 4.235% | 1.994% | 92.72% → **96.77%** |
| `LFM2.5-2.6B-Q8_0` | 44.88 | 0.042660 | **0.012874** | **3.3×** | 4.865% | 2.482% | 90.52% → **93.89%** |
| `gemma-4-E2B-it-Q4_0` | 269.24 | 0.069587 | **0.019214** | **3.6×** | 4.956% | 2.761% | 88.76% → **93.99%** |

* **Related Qwen4 Hexagon benchmark (`th0rgal/Qwen4-35B-A3B-Hexagon-HMX-GGUF`, `Apache-2.0`):** On a **16 GB Motorola Razr 60 Ultra** (SM8750, Hexagon `v79`, Adreno 830, folded `1.01 GHz` CPU), splicing out the 72 non-HMX routed MoE tensors (`IQ1_S`/`IQ1_M`/`IQ2_XS`) to `IQ2_XXS`/`Q2_K`/`Q1_0` eliminated **80 FastRPC sync barriers/step** and lifted `pp512` from **`6.90 → 102.98 tok/s`** at **`~1.70 W` (`0.25 J/tok`)**, decode **`6.53–7.25 tok/s`** (peak `10.98`), PPL **`5.2988`** (`Full40-HMX-IQ2XXS` vs `5.3945` `UD-IQ1_S`). Ships `tri-v2.patch` with `LLAMA_MMAP_RANDOM=1` (`POSIX_FADV_RANDOM` avoids 256 KiB read-ahead thrashing on the 10.73 GiB Engram file!) and `LLAMA_SCHED_ASYNC_OVERLAP=1` (shared expert on `HTP0` overlapping routed experts on `Vulkan0`/CPU). Also documents Android's **2-second KGSL GPU watchdog** (`ErrorDeviceLost` if Vulkan prefill `-ub` > `128–256`).
* **Other Hexagon community engine note:** [`Pixfanthav/Kengine`](https://github.com/Pixfanthav/Kengine) (`★2`, pushed `2026-12-07`) targets Snapdragon Hexagon NPU text/diffusion inference, but is **`GPL-3.0`** — strictly excluded from clean-room `Apache-2.0` inspection/reuse.

### 1.3 `tinygrad` Qualcomm DSP (`DSP=1`) & Adreno (`QCOM=1` HCQ)

* **Repo:** [`tinygrad/tinygrad`](https://github.com/tinygrad/tinygrad) (`★34,168`, `MIT`, pushed `2026-12-08`).
* **Hexagon DSP backend (`tinygrad/runtime/ops_dsp.py`, `18.3 KB`):**
  * Zero-SDK raw FastRPC ioctl runtime + upstream LLVM Clang compilation: `--target=hexagon -mcpu=hexagonv65 -fuse-ld=lld -nostdlib -mhvx=v65 -mhvx-length=128b -O2 -fno-stack-protector -fPIC` with a custom linker script **aligning all used sections to 4 KB** (fixes FastRPC invoke faults).
  * Pointer decoration: `restrict __attribute__((align_value(128)))` on every kernel buffer so Clang emits aligned `vmem` loads.
  * Inline DCVS v2 TURBO power vote (`type=7, dcvs_enable=0, set_latency=1, latency=100, target_corner=6 /* TURBO */`) directly via `HAP_power_set` inside `entry()`, bypassing heavy QNN runtime wrappers.
  * **Limitations vs Harmony:** Currently targets `hexagonv65` scalar/HVX C-codegen only (**no `v81`, no HMX, no `uDMA`, no 40-bit VA, no FP8/BF16**). Recent PRs (`#19442` closed, `#19475` closed, `#19528` open `2026-11-26`) focus on MobileNet / openpilot DM bring-up rather than LLM MoE inference.
* **Adreno GPU backend (`tinygrad/runtime/ops_qcom.py`, `28.5 KB`):**
  * **Hardware Command Queue (`HCQ` / `hcq2`)** emitting raw Adreno **`CP_TYPE7_PKT`** (`pkt7_hdr` w/ odd-parity bits `[15]` and `[23]`) and **`CP_TYPE4_PKT`** (`pkt4_hdr`) PM4 register packets straight to Linux `kgsl` (`/dev/kgsl-3d0`) or `msm_drm`, paired with `QCOMCLRenderer` or Mesa `IR3Renderer` (bypassing OpenCL/Vulkan userspace runtime dispatch overhead!).
  * Emits explicit ARM64 `dc cvac, %0` (64 B loop) + `dsb sy` (`dcache_flush()`) when non-coherent allocations are used — reinforcing our `#62` finding that `CL_MEM_HOST_IOCOHERENT_QCOM (0x40A9)` avoids expensive software cache flushes on SM8850.

### 1.4 Qualcomm Official OSS Libraries, `Halide`, `Apache TVM` & `XNNPACK`

| Project | Stars / Date | License | Hexagon Targets & Verified Low-Level Capabilities | Gaps / Takeaway for Harmony |
|---|---|---|---|---|
| **[`qualcomm/QHLHub`](https://github.com/qualcomm/QHLHub)** | Official Qualcomm (`main`) | **`BSD-3-Clause`** (`LICENSE.txt`) | Consolidated scalar + **HVX** C/ASM library (`v68+`): `qhmath_hvx_*` (exp, sigmoid, rsqrt, `ab_convert_aqf16/32`), `qhblas_hvx_*`, `qhdsp_hvx_*` (`r2dfft`). Replaces legacy `qhl` repo (404). | **Clean reference** for HVX polynomial `exp`/`sigmoid`/`rsqrt` (`qf32`/`hf`) accuracy; no HMX matmul (`qhl_hmx` was removed after Hexagon SDK 5.x). |
| **[`qualcomm/hexagon-mlir`](https://github.com/qualcomm/hexagon-mlir)** | `★294` · `2026-12-04` | **`BSD-3-Clause`** (`LICENSE.txt`) | Compiles **Triton kernels**, PyTorch, & StableHLO→Linalg to Hexagon NPU: multi-threading, HVX codegen, TCM scratchpad, DMA optimization, and experimental **HexKL** (Hexagon Kernel Library) matrix multiplication lowering. | `HexKL` itself is delivered separately via Qualcomm SDK/developer channels (proprietary SDK license) rather than standalone OSS source. Worth watching for Triton prototyping, not a replacement for hand-scheduled `v81` ASM. |
| **[`qualcomm/toolchain_for_hexagon`](https://github.com/qualcomm/toolchain_for_hexagon)** | Official Qualcomm (`main`) | **`BSD-3-Clause`** | Reproducible recipes building upstream `llvm-project` + `musl` + `eld` Hexagon cross-toolchains (PIC/dylib). | Useful for CI / open LLVM testing, though `v81` proprietary HMX encodings still rely on Hexagon SDK 6.7 (`HEXAGON_Tools 21.0.04`). |
| **[`halide/Halide`](https://github.com/halide/Halide)** (`src/CodeGen_Hexagon.cpp`, `101 KB`) | `★6,648` · `2026-12-08` | **`MIT`** (`LICENSE.txt`) | Auto-vectorizes to 128 B HVX intrinsics (`vasruhubrndsat`, `vavguwrnd`, `vscatter`/`vgather` lowering before `optimize_hexagon_shuffles`). | Caps at **`HVX_v68`** (`mcpu_target()` line 1813 — **no `v73/v79/v81`, no HMX, no FP16/QF32 LLM matmul**). |
| **[`apache/tvm`](https://github.com/apache/tvm)** (`tag v0.19.0`, `src/runtime/hexagon/`) | `★13,942` · `2026-12-08` | **`Apache-2.0`** | **Note:** `src/runtime/hexagon/` was removed from `main` by late 2026, preserved in **`v0.19.0`**. Verbatim `hexagon_user_dma_instructions.h` exposes full 10-opcode inline ASM (`dmpause`, `dmstart`, `dmlink`, `dmpoll`, `dmwait`, `dmresume`, `dmsyncht`, `dmtlbsynch`, `dmcfgrd`, `dmcfgwr`); `hexagon_vtcm_pool.cc` uses `HAP_compute_res_attr_set_vtcm_param_v2` (**warns: non-zero `timeout` hangs simulator & hardware — always pass `timeout = 0`!**). | Cleanest canonical `Apache-2.0` uDMA reference, though `v0.19.0` only implements 32-bit `src`/`dst` (`DESC_SRC_MASK = 0xFFFFFFFF`), `order = 1`, and `DESC_COMP_DLBC` stub. Upgrade to `v81` 40-bit `desc_type = 10` per `ggml-hexagon`! |
| **[`google/XNNPACK`](https://github.com/google/XNNPACK)** | `★2,524` · `2026-12-08` | **`BSD-3-Clause`** (`LICENSE`) | **`XNN_ENABLE_HVX` + `XNN_ENABLE_HMX`** (`CMakeLists.txt:386–387`, `src/configs/gemm-config.c:411`!) — **surprise discovery**: open-source BSD-3-Clause Hexagon HMX+HVX GEMM dispatch alongside ARM64 `qp8_f32_qc2w`/`qc4w`/`qb4w` + KleidiAI + SME2! | Inspect `XNNPACK`'s HMX microkernels for clean BSD-3 tile scheduling idioms (`xnn_arch_hmx`). |

### 1.5 Hexagon `v81` VLIW Packet-Scheduling, Thread Interleaving, `uDMA` & HMX Inline ASM Reference

Verified verbatim against `ggml-hexagon/htp/{dma-queue.h,hex-utils.h,hvx-base.h,hmx-utils.h,hmx-w8a8-utils.h,work-queue.c}` and `tvm/v0.19.0`:

* **4-slot VLIW packet rules & hardware multithreading (SMT):**
  * Hexagon executes statically scheduled 4-slot scalar packets (`{ ... }`) coupled to HVX (`128 B` vector coprocessor) and HMX (matrix coprocessor). Hardware multithreading (4–6 SMT threads per cDSP; `8× 128 B` HVX units on SM8850 `v81`) interleaves thread packets cycle-by-cycle to hide memory and multi-cycle arithmetic latency.
  * **Packet legality constraints** (enforce in `check_asm.py`): max 1 `vmem` load + 1 `vmem` store per packet; `vextract` (HVX→scalar) must not sit in inner loops (`llama.cpp#33741` got `1.1×–1.9×` removing `vextract` + software divides); HMX `activation` and `weight` loads **must** be co-packetized inside `{ ... }`.
  * **Hardware loops (`loop0` / `sp*loop0`):** Zero branch overhead; zero inner-loop stack spills.
* **Non-temporal & temporary vector memory:**
  * Non-temporal store (`hvx-base.h:16`): `asm("vmem(%1+#0):nt = %2" : "=m"(*(HVX_Vector *)dst) : "r"(dst), "v"(v));` — bypasses L2 allocation for write-only streaming outputs.
  * Temporary vector load (`Vd.tmp = vmem(Rt)`): passes a 128 B load straight into a co-packetized HVX consumer without permanently dirtying a physical vector register (`V0–V31`) — reduces register pressure by 1–2 regs in heavy unrolled unpack loops (e.g., `W3` `lo2+hi1` + `vrmpy`).
  * Async `vscatter`/`vgather` release (`hvx-base.h:520`): **`vmem(%0+#0):scatter_release`** is **mandatory** before DMA, HMX, or scalar access reads a VTCM tile populated by `Q6_vscatter_*` / `Q6_vgather_*`.
* **Software prefetch (`l2fetch` & `dcfetch`):**
  * `hex_l2fetch(p, width, stride, height)` (`hex-utils.h:583`): packs 2D control word `Q6_P_combine_RR(stride, Q6_R_combine_RlRl(width, height))` into `Q6_l2fetch_AP(p, control)`. Default block prefetch uses `16,384 B` rows. Do **not** mix `l2fetch` and uDMA `src_bypass=1` on the same cold tensor (wasted DDR traffic + L2 thrash!). Use `l2fetch` for L2-cached small metadata/norms/activations, and `uDMA` with `src_bypass=1` for streaming weights (`75.36 GB/s` solo!).
* **User-DMA (`uDMA`) 40-bit descriptor chaining on `v81` (`__HVX_ARCH__ > 79`):**
  ```c
  // Verbatim field additions in dma_descriptor_2d (32 B, >= 16 B aligned):
  uint32_t desc_type:8;   // 9 = 2D 24-bit (32-bit VA), 10 = 2D 40-bit extended VA (v81+)
  uint32_t src_upper:8;   // bits [39:32] of 40-bit DSP VA from HAP_MEM_FLAGS_EXTENDED_MAP
  uint32_t dst_upper:8;   // bits [39:32] of destination VA
  uint32_t allocation:2;  // cache allocation hint (0 = default)
  uint32_t reserved0:2;
  uint32_t transform:4;   // HW transform mode (0 = none)
  // Always set src_bypass=1, dst_bypass=1, order=0 (relaxed within ring), desc_size=1 (2D).
  // Use row_size=size, nrows=1 for contiguous transfers > 32-bit VA (max chunk 15 MiB = 0x00F00000)!
  // Critical ordering barrier before issuing to HW DMA engine:
  asm volatile(" release(%0):at" : : "r"(next));
  asm volatile(" dmlink(%0, %1)" : : "r"(cur), "r"(next)); // or dmstart(next) for head
  // Poll completion without starving sibling SMT threads:
  while (!desc->done) { asm volatile(" %0 = dmpoll" : "=r"(ret) : : "memory"); }
  ```
  *Note:* For **`__HVX_ARCH__ >= 79`**, Hexagon also exposes zero-syscall user-mode PMU reads (`%0 = upmucnt0..7`), cycle counter (`%0 = c15:14`), and packet counter (`%0 = c19:18`) (`hex-utils.h:545–570`).
* **HMX inline ASM primitives (`hmx-utils.h:342–426`):**
  * **FP16 (`32×32` Crouton = `2,048 B`):** `mxclracc.hf`, `{ activation.hf = mxmem(act, rng)[:deep]; weight.hf = mxmem(wt, rng) }`, `bias = mxmem2(scales)`, `mxmem(out, scale_reg):after.hf = acc`.
  * **INT8 `U8×S8` (`v73+`, `Deep-HMX 64C`):** `mxclracc`, `mxswapacc` (overlaps accumulator drain with next K-tile MPY!), `{ activation.ub = mxmem(act, a_rt):deep[:cm]; weight.b = mxmem(wt, w_rt):deep }` (`SM_64C` vs `CM_64C` column-mode), `cvt.ub = acc(ctrl)` or `cvt.uh = acc(ctrl):2x1`, `mxmem(out, rng)[:cm] = cvt`.
  * **5-stage zero-scatter `vshuff` transpose (`hmx-utils.h:42–150`):** Stages `(-4, -8, -16)` mix 8-row groups; stages `(-32, -64)` finish in-place across two `32×32` FP16 tiles (`128 B`-aligned, `src_stride % 64 == 0`) with **zero `vscatter` bank conflicts and zero stack scratch**.
  * **Dynamic per-row power-of-2 shift for W8A8 (`hmx-w8a8-utils.h:18–69`):** Computes `p = max(0, 17 - cl0(l1_w << 7))` (`<< 8` for `zp=0`) and half-ULP bias `ib = (32768 << p) + (1 << (p-1)) - (sum_w << 7)` so `|Σ(a−128)w| ≤ 127·l1_w` **never overflows 16-bit signed accumulator output** while eliminating negative truncation bias. On `v81`, `hmx_pack_hf_quad_to_u8_cm_pair` packs 4 FP16 vectors via `Q6_Vh_equals_Vhf_rnd` + `Q6_W_vdeal_VVR(..., -32)` + `xor 0x80` + **`vmax_u8(..., 1)`** (clamps `-128 → -127` for symmetry!).

---

## 2. CPU & GPU Bare-Metal Assembly Engines & PRs

### Master Comparison Table (20 Verified Repositories, as of `2026-12-08`)

| Repository | Stars | Last Push | Verified License | ISA / Hardware Targets | Key Quant Formats | Packing / Blocking | Threading / Async | Clean-Room `Apache-2.0` OK? |
|---|---:|---|---|---|---|---|---|---|
| [`Niko1221/Strata`](https://github.com/Niko1221/Strata) | **57,268** | `2026-12-08` | `MIT` | CUDA, HIP, SYCL, Metal, CPU | `Q2_0`, `IQ2_XS`, `IQ3_XXS`, `IQ3_S`, `UD-*`, Strata packs | MoE 3-tier VRAM/RAM/NVMe slab | Async expert prefetch + UI/server | **YES** |
| [`tinygrad/tinygrad`](https://github.com/tinygrad/tinygrad) | **34,168** | `2026-12-08` | `MIT` | CUDA, AMD, Metal, `QCOM` Adreno HCQ, `DSP` Hexagon `v65` | F32/F16/INT8 (no FP8/BF16 on DSP) | UOp loop tiling + PM4 HCQ | Async HW queues (`hcq2`) | **YES** |
| [`modular/modular`](https://github.com/modular/modular) | **30,262** | `2026-12-08` | **Dual:** `Apache-2.0 LLVM-exc` (Mojo) + **MAX License** | NVIDIA, AMD, Apple GPU, x86/ARM CPU | FP16/BF16/FP8/INT4 (Mojo kernels) | Parametric compile-time SIMD/tile | MLRT async graph runtime | **Mojo YES / MAX NO** |
| [`mozilla-ai/llamafile`](https://github.com/mozilla-ai/llamafile) | **26,810** | `2026-12-08` | `Apache-2.0` | x86 AVX→AVX-512 (`Zen4`), ARMv8.0/v8.2 (`dotprod`+`fp16`), CUDA (`tinyBLAS`) | `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0/1`, `Q4_K–Q6_K` | `tinyBLAS` register-tiled microkernels + `iqk` MoE | Caller-striped `(ith, nth)` | **YES** |
| [`karpathy/llama2.c`](https://github.com/karpathy/llama2.c) | **20,528** | `2024-08-06` | `MIT` | Portable pure C (OpenMP) | `F32`, `Q8_0` (`runq.c`) | Flat row-major `mmap` | `#pragma omp parallel for` | **YES** |
| [`kvcache-ai/ktransformers`](https://github.com/kvcache-ai/ktransformers) | **19,745** | `2026-12-07` | `Apache-2.0` | x86 AMX/AVX-512/AVX2/BLIS + CUDA SM80–90 / ROCm / XPU / Ascend | `RAWINT4`, `MXFP4`, `FP8`, `BF16`, `INT8`, GGUF `IQ1_S` | NUMA-local tiled AMX/AVX expert blocks | Async CPU-GPU hybrid scheduler | **YES** |
| [`apache/tvm`](https://github.com/apache/tvm) | **13,942** | `2026-12-08` | `Apache-2.0` | Multi-target (`Hexagon` in `v0.19.0`) | INT8/INT4/FP16 | TIR schedule + VTCM multi-buf (`2×–16×`) | uDMA descriptor ring (`dmlink`) | **YES** |
| [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm) | **6,671** | `2026-12-06` | `MIT` | Bare-metal UEFI Ring-0 x86-64 NASM + SM86/SM70/SM120 SASS + AVX-512 VNNI | `Q4_0`, `Q8_0`, `IQ*`, `Q8_R` | Hardware-aligned bare-metal VRAM/RAM | Dynamic chunk pool + unscheduled latch (`#153`) | **YES** |
| [`halide/Halide`](https://github.com/halide/Halide) | **6,648** | `2026-12-08` | `MIT` | x86, ARM, Hexagon (`HVX_v65–v68`), GPU | INT8/INT16/FP32 | Decoupled algorithm/schedule | Thread pool + vectorize/unroll | **YES** |
| [`zml/zml`](https://github.com/zml/zml) | **4,527** | `2026-12-08` | `Apache-2.0` | NVIDIA, AMD, Intel, TPU, Trainium (via OpenXLA/PJRT) | FP16/BF16/FP8/INT4 | StableHLO/MLIR layout propagation | Zig async + PJRT buffers | **YES** |
| [`ikawrakow/ik_llama.cpp`](https://github.com/ikawrakow/ik_llama.cpp) | **3,494** | `2026-12-07` | `MIT` | CPU (`AVX2`/`AVX-512`/`NEON`), CUDA (`SM75+`, limited `SM60/70`) | `IQ1–4_KT`, `IQ2–5_KS`, `IQ4_KSS`, `Q2_0`, `NVFP4_KS`, `*_R4`/`*_R16` | Row-interleaved `R4`/`R16` (`-rtr`), `k_x_step=64` | Graph-parallel split + GPU/CPU MoE overlap (`#3060`) | **YES** |
| [`flame/blis`](https://github.com/flame/blis) | **2,715** | `2026-12-04` | `BSD-3-Clause` | x86 AVX2/AVX-512, ARMv8 NEON/SVE, RVV | `F32`, `F64`, complex | Canonical GotoBLAS 5-loop (`MC/KC/NC/MR/NR`) | Multi-loop IC/JR/IR OpenMP/pthreads | **YES** |
| [`google/XNNPACK`](https://github.com/google/XNNPACK) | **2,524** | `2026-12-08` | `BSD-3-Clause` | ARM64 (`sdot`/`i8mm`/`SME`/`SME2.1`), x86, RVV, Wasm, **Hexagon (`HVX`+`HMX`)** | `qp8`/`qd8`/`qdu8` × `qc2w`/`qc4w`/`qb4w`/`qc8w`, FP16 | `xngen` generated ASM microkernels + KleidiAI | `pthreadpool` work-stealing | **YES** |
| [`google/gemmlowp`](https://github.com/google/gemmlowp) | **1,846** | `2024-01-29` | `Apache-2.0` | ARMv7/ARM64 NEON, x86 SSE4.1 (maintenance mode) | Asymmetric `uint8 × uint8 → int32` | Precomputed row/col offset sums | `WorkersPool` pthreads | **YES** |
| [`zeux/calm`](https://github.com/zeux/calm) | **644** | `2025-05-29` | `MIT` | CUDA, Metal (minimalist `llama2.c` descendant) | `F16`, `FP8`, `GF4` (4-bit group) | Single-GPU B=1 warp-cooperative | Zero-dep single-stream launch | **YES** |
| [`google/ruy`](https://github.com/google/ruy) | **327** | `2026-11-27` | `Apache-2.0` | ARM64 NEON `sdot`/`i8mm`, x86 AVX2/AVX-512 | `int8`/`uint8`, `F32` (small/rect shapes!) | Online LHS/RHS packing + `prepack` cache | Custom low-latency spin+futex pool | **YES** |
| [`qualcomm/hexagon-mlir`](https://github.com/qualcomm/hexagon-mlir) | **294** | `2026-12-04` | `BSD-3-Clause` | Qualcomm Hexagon NPU (HVX + HexKL) | FP16/FP32/INT8 | Triton / StableHLO → Linalg → TCM | Hexagon multi-thread runtime | **YES** *(excl. closed HexKL)* |
| [`ARM-software/kleidiai`](https://github.com/ARM-software/kleidiai) | **215** | `2026-12-07` | `Apache-2.0` | ARM64 (`FEAT_DotProd`, `I8MM`, `SME`, `SME2`) | `qsi4c32p`, `qai4c32p`, `qau4c32p`, `qsu2cxp`, `qsi8cxp`, `bf16` | Stateless packed LHS (`qai8dxp`/`qsi8d32p`) & RHS | Zero-scheduler caller-tiled ukernel API | **YES** |
| [`haozixu/htp-ops-lib`](https://github.com/haozixu/htp-ops-lib) | **79** | `2025-09-30` | **`None` (NO LICENSE)** | Hexagon `v73+` FP16 HMX + HVX | `F16`, `Q4_0`, `Q8_0` | `32×32` FP16 Crouton tiles | FastRPC stub/skel + QuRT | **NO (cite only)** |
| [`midhatn/voltasm`](https://github.com/midhatn/voltasm) | **1** | `2026-12-08` | `MIT` | Pure x86-64 NASM + NVIDIA Volta `SM70` SASS (204 kernels) | `VFP6`, `I3G128_RD32`, `I4G64`, `I8G64`, `K8V4`, 1-bit FWHT | Hardware-aligned `[32×256]` `RD32` | Direct QMD ring + async `NVC3B5` | **YES** |

---

### 2.1 `mozilla-ai/llamafile` (`tinyBLAS` & `sgemm.cpp`)

* **Org note:** Relocated from `Mozilla-Ocho/llamafile` → [`mozilla-ai/llamafile`](https://github.com/mozilla-ai/llamafile) (`★26,810`, `Apache-2.0`).
* **Primary-source dispatch (`llamafile/sgemm.cpp`):** Runtime CPUID/`getauxval(AT_HWCAP)` selects among compiled microkernel translation units:
  * **x86-64:** `amd_zen4` (`AVX512F+VL+BW+DQ+VNNI+BF16`) → `amd_avx512f` → `amd_avxvnni` → `amd_avx2` → `amd_fma` → `amd_avx`.
  * **ARM64 (`sgemm.cpp:1214`):** Checks `HWCAP_FPHP | HWCAP_ASIMDHP | HWCAP_ASIMDDP` → dispatches `llamafile_sgemm_arm82`, `llamafile_mixmul_arm82` (dedicated MoE path), and `iqk_mul_mat_moe_arm82` (borrowing Iwan Kawrakow's `iqk` kernels for `Q4_K`/`Q5_K`/`Q6_K`). **Notably lacks `HWCAP2_I8MM` / `SME` dispatch** inside `sgemm.cpp` itself!
* **Key engineering lesson:** Eliminated GGML's per-dot-product overhead during prefill (`M > 1`) via template-specialized register-blocked `C = Aᵀ·B` microkernels with **zero external library dependencies** (also provides `tinyblas.cu` as a clean `Apache-2.0` cuBLAS drop-in). On Harmony's Oryon CPU `K=4..8` Tier-2 MoE path (`#62`/`#104`), keeping `K` contiguous and accumulating **4–8 tokens simultaneously against one unpacked weight row** (exact same reuse principle as `llamafile_sgemm_arm82` and `iqk`) cuts weight-unpack ALU work by `4–8×` during speculative verify (`K=2..8`)!

### 2.2 `ARM-software/kleidiai` & `llama.cpp` ARM64 `SME`/`SVE`/`i8mm` PRs

* **Repo:** [`ARM-software/kleidiai`](https://github.com/ARM-software/kleidiai) (read-only mirror of `gitlab.arm.com/kleidi/kleidiai`, `★215`, `Apache-2.0`).
* **Design philosophy (verified from `README.md`):** Pure **stateless, dependency-free, zero-malloc, zero-scheduler** `.c`/`.h` micro-kernels (`ukernels`) operating on caller-sliced output rectangles — ideal for dropping a single microkernel directly into Harmony's `src/` without adopting a framework!
* **Verified `kai/ukernels/matmul/` families (35+ directories):**
  * **Block-32 4-bit (closest to Harmony's `W4_G64`):** `matmul_clamp_f32_qai8dxp_qsi4c32p` (dynamic per-row asymmetric `int8` × symmetric `int4` block-32), `matmul_clamp_f32_qsi8d32p_qsi4c32p` (symmetric `int8` block-32 × `int4` block-32 — matches `Q4_0 × Q8_0`!), `matmul_clamp_bf16_qai8dxp_qsi4c32p`, `matmul_clamp_f16_qsi8d32p_qai4c32p`.
  * **2-bit weights (new in 2026!):** `matmul_clamp_f32_qai8dxp_qsu2cxp` and `matmul_clamp_qai8_qai8p_qsu2cxp` (unsigned 2-bit per-channel!).
  * **Indirect matmul (`imatmul_*`):** Pointer-table indirection (`conv`/expert routing without tensor copies).
* **Active `llama.cpp` ARM64 PRs (Nov–Dec 2026):**
  * KleidiAI: `#26898` (KleidiAI weight cache), `#29394` (SME2 CPU FlashAttention), **`#19357` (`int2` quant + KleidiAI SME2 GEMM/GEMV)**, `#32605` (merged `2026-11-23`, vendored KleidiAI).
  * Native `ggml-cpu` ARM64: **`#33872`** (`open 2026-12-06`, ARM `i8mm` `2×2` tiles in `MUL_MAT_ID` + `Q5_K`!), **`#33541`** (`merged 2026-12-08`, round chunk size up to even when `MUL_MAT nrc=2`), **`#27589`** (`TQ2_0` `8×8` blocked GEMM with `i8mm` `SMMLA`), **`#33837`** (`vbfdotq_f32` BF16 dot), **`#31736`** (`merged 2026-12-05`, SVE `Q5_K` `8×8`).
* **CRITICAL Snapdragon Oryon Gen 3 (`SM8850`) nuance:** On Arm Neoverse/Cortex-X925/C1-Ultra cores, SME2 delivers multi-TFLOPS gains. On **our SM8850 Oryon Gen 3**, live probe `#25` measured ARM SME FP16 at only **`0.34 TFLOPS` (`80×` slower than Hexagon `v81` HMX's `27.41 TFLOPS`!)**, whereas NEON **`vdotq_s32` (`FEAT_DotProd`)** already hits **`67.37 GB/s` burst / `56.83 GB/s` ABBA** (`92%` of the `72.98 GB/s` DRAM ceiling!) on single-token Tier-2 `W4_G64` (`#62`). For **`K=4..8` speculative verify** on Tier-2 CPU experts, **`FEAT_I8MM` (`smmla` `2×8 × 8×2 → 2×2`)** doubles MACs/instruction vs `sdot` without SME streaming-mode (`smstart`/`smstop`) transition tax!

### 2.3 `ikawrakow/ik_llama.cpp`

* **Repo:** [`ikawrakow/ik_llama.cpp`](https://github.com/ikawrakow/ik_llama.cpp) (`★3,494`, `MIT`, pushed `2026-12-07`; diverged from upstream `llama.cpp` Aug 2024; 1,408+ PRs!).
* **Core `iqk` philosophy (`ggml/src/iqk/iqk_mul_mat.cpp:1043–1070`, verified verbatim):** Unpacking quantized weights and scales dominates CPU `QX × Q8_X` prompt processing. By amortizing one unpacked block over **`ny = 16`** (`func16`) or `IQK_MAX_NY` activation columns with `k_x_step = 64` outer tiling, `iqk` delivers **`150–350%` faster CPU prefill** than baseline `llama.cpp` on AVX2/AVX-512 and `ARM_NEON`.
* **2026 quant types & repacking:**
  * **Trellis quants:** `IQ1_KT`, `IQ2_KT`, `IQ3_KT`, `IQ4_KT` (`PR #113`, `#453`, `#2724`).
  * **Row-interleaved (`-rtr`):** `*_R4` (4-row interleaved for NEON/AVX2, `PR #426/#493`) and **`*_R16` (16-row interleaved for AVX-512)**: `IQ4_KS_R16` (`#2480/#2526`), `IQ3_KS_R16` (`#2622`), `IQ5_KS_R16` (`#2703/#2731`), `Q8_K_R16` (`#2764`), extended to `Q4_0/Q5_0/Q6_0/IQ4_NL/MXFP4` (`#2807`).
  * **Zero-LUT & NVFP4:** `Q2_0` & `PQ2_0` (`#2691/#2747`), `NVFP4_KS` (36 B E2M1 + UE4M3 block + per-row FP32 scale, matching our Harmony super-scale idea!), `IQ4_KSS` (pruning during quant, `#2834`).
  * **`-rtr` hybrid hazard (README warning):** Globally repacking RAM tensors to `R4`/`R16` forces fallbacks on accelerators lacking matching interleaved kernels — **same law applies on SM8850**: Harmony's `W4_G64` Tier-2 CPU experts (`#62`) intentionally use the **exact same `1×` DRAM layout** as Hexagon `v81` (zero transpose, zero duplicate RAM copy!).
* **High-signal Dec 2026 `qwen4exp` PRs directly transferable to Harmony:**
  * **`#3109` (merged `2026-12-07`):** Fuses Qwen4 Hyper-Connection **`down` (`256`) + `inject` (`4`) = `260` rows into a single matmul product** (halves input activation read bandwidth on `hc_dim=8192`!).
  * **`#3107` (merged `2026-12-06`):** **Do NOT repack `qwen4exp` `ple_conv1d` with `-rtr`** (guard our `.q4rm` packer against swizzling Engram `conv1d` weights!).
  * **`#3060` (merged `2026-12-05`):** MoE cache **overlaps GPU and CPU experts of share-split layers** (exact desktop counterpart of Harmony's Path-3 concurrent `uDMA` + CPU `6T` Tier-2 split!).
  * **`#3103` (merged `2026-12-07`):** `qwen4` DFlash2 speculative decoding.
  * **`#2913` (`2026-11-14`):** `qwen4exp` tiled delta-net prompt kernel + single-upload F16 QSA bias.
  * **`#2784` / `#2767` / `#2768` / `#2738` (Oct 2026):** Fused QSA indexer score kernel, **radix-select indexer top-`k` (`k=2048`)**, fused grouped RMSNorm, and sparse FA prefill for `qwen4exp`.

### 2.4 `kvcache-ai/ktransformers` (`kt-kernel`)

* **Repo:** [`kvcache-ai/ktransformers`](https://github.com/kvcache-ai/ktransformers) (`★19,745`, `Apache-2.0`, pushed `2026-12-07`; SOSP 2025 paper `10.1145/3731569.3764843`, `KT-FT` preprint Oct 2026).
* **`kt-kernel` low-level engine (`v0.7.0`, `kt-kernel/README.md`):**
  * Modular CPU MoE kernel library (integrated into SGLang): **Intel AMX** (`INT4`/`INT8`/`BF16`), **AVX-512** (`Base`/`VNNI`/`VBMI`/`BF16` native `FP8`/`BF16`/`RAWINT4`/`MXFP4`), **AVX2**, **AMD BLIS** (`INT8`), and universal **`llamafile` fallback**.
  * NUMA-aware worker thread pool pinned per socket + **CPU-GPU expert scheduling** (hot experts resident on GPU, cold experts computed asynchronously on CPU while GPU runs attention/shared/hot experts — exact architecture validated by our `#62` Path-3 ABBA probe!).
  * Verified headline: `DeepSeek-R1-0528` FP8 on `8×L20 + Xeon Gold 6454S` = **`227.85 tok/s` total / `87.58 tok/s` output** (8-way concurrency).
  * **Platform gap:** Linux **x86-64 only** (`manylinux_2_17`); no ARM64 or Hexagon kernels.

### 2.5 `alesha-pro/llm.asm`

* **Repo:** [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm) (`★6,671`, `MIT`, pushed `2026-12-06`). Bare-metal UEFI Ring-0 x86-64 NASM + hand-assembled GPU SASS AI OS (`150 tok/s` Qwen4-35B-A3B on RTX 3090, `64K` ctx in `22 GB` VRAM).
* **Fresh PR audit (`#136–#178`, incl. `2026-12-08`!):**
  * **`#178` (open `2026-12-08`):** `fix(tiny-c): zero omitted local array initializer elements` (good reminder for freestanding DSP code).
  * **`#176` (open `2026-12-08`):** `fix(export): reject duplicate tensor names before publishing a merge` (add to `tools/pack_q4rm.py`!).
  * **`#171` (open `2026-12-07`):** `test_q8r: include -128 weights on the 15/16/17 edges` — **directly guards `hmx-w8a8-utils.h`'s `vmax_u8(..., 1)` (`-128 → -127`) boundary!**
  * **`#167` / `#155` (open `2026-12-06`):** `audit_sass.py --sm120` checks 13-cycle predicate→guard hazard, `ATOMG`, loop-carried reuse, unknown operands — model for Harmony's `check_asm.py` Hexagon packet & `qf32` PHI auditor!
  * **`#153` (merged `2026-12-06`):** **Dynamic-chunk thread pool where the contention latch counts *only unscheduled workers*** (eliminates spurious atomic bounces when work items `< n_threads` — directly applicable to Harmony's `K=1` `N=4` Tier-2 CPU `6T` dispatch!).
  * **`#137` / `#154` (merged `2026-12-05/06`):** AVX-512 VNNI batched prefill keeping identical weight bytes (`same bytes` rule).
  * **`#144` (merged `2026-12-05`) & `#143/#145/#151/#161/#169`:** Volta `SM70` ISA extension + pure-SASS engine (`+31.7%` decode, up to `441 tok/s` DFlash2).

### 2.6 `midhatn/voltasm` (Diamond `v1 → v3`, PRs `#29–#60`)

* **Repo:** [`midhatn/voltasm`](https://github.com/midhatn/voltasm) (`MIT`, pushed `2026-12-08`; **204 hand-assembled `SM70` SASS kernels**; see full 18-row distillation in `docs/PRIOR_WORK_DIAMOND_ASM.md`).
* **Updates beyond `#58` (all merged `2026-12-08`):** `#58` (`DIAMOND_V1_TO_V3_MANUAL.md`, now merged!), `#59` (syncs 204-kernel count & `v2/v3` positioning), `#60` (32K agent context compaction docs).
* **Top bare-metal ASM transfers into Harmony:**
  1. **Planar zero-LUT bitplanes (`#52/#55/#56`, `QT_I3G128_RD32` = `97.1 tok/s` B=1, `2.0×` short TTFT):** Directly became Harmony's `HVX_W3_G64` (`lo2+hi1`, `163.1 GB/s`) and `HVX_W4_G64` (`320.0 GB/s`).
  2. **Magic-bias FP16 unpack + `2^7` scale shift (`#48` `0x4800 / -9.0h`, `−40%` PPL gap, 0 extra insts) + `ScaleAuditStats` (`#52`, caught 973 real subnormal scales in Qwen3.8-27B):** Maps 1:1 to Adreno `half` unpack & Hexagon HMX `2^8` hardware column-scale boost (`llama.cpp#33604`).
  3. **Multilingual lossless 1-bit block-FWHT `lm_head` shortlist (`#53/#54`, `609 → 237 µs`, `−61.1%`):** On Qwen4's **`248,320`-vocab `lm_head`**, a **`63.6 MB` binary FWHT index** scanned with HVX `Q6_Vh_vpopcount_Vh` + exact `1,024`-row rerank (`~2 MB`) cuts draft `lm_head` DRAM traffic **`508 MB → 65.6 MB` (`7.7×` reduction, saving `~5–6 ms/draft step`!)** with zero multilingual degradation.
  4. **`K8V4` KV cache + `kv_v_center` (`#51`, `20 KiB` sidecar for Qwen4's 10 QSA layers × 2 KV heads, `KL=0.000105`):** Respects exact `RoPE[0..63]` / `NoPE[64..255]` boundary (`64K` ctx in `532 MB`, `128K` in `1.04 GB`).
  5. **1-pass fused GDN micro-megakernel (`#43`, `768 → 48` QMDs), `SYS_fadvise64` shard eviction (`#41`), and `0xfff`-masked spin watchdog (`#46`, `−0.02%` vs `−3.73%` at `0xff`).**
  6. **5-layer verification pyramid (zero allowlists):** Stdlib subnormal reference → independent disassembler static audit → cycle-accurate sim → full-barrier silicon serialization perturbation check → paired idle ABBA real-model + multilingual gate.

### 2.7 `zml/zml` & `modular/modular` (MAX & Mojo)

* **[`zml/zml`](https://github.com/zml/zml) (`★4,527`, `Apache-2.0`, pushed `2026-12-08`):** Production inference stack written in **Zig + MLIR/OpenXLA (PJRT) + Bazel**. Supports Llama 3.1/3.2, Qwen 3.5, LFM 2.5 across NVIDIA, AMD, Intel, TPU, and AWS Trainium. **Takeaway:** Compiles via StableHLO/PJRT rather than hand-written ASM; **no Android/Hexagon DSP or Adreno PJRT plugin exists.** Useful only as a reference for strict Zig compile-time tensor-axis safety and direct sharded Safetensors loading.
* **[`modular/modular`](https://github.com/modular/modular) (`★30,262`, pushed `2026-12-08`):** Unified MAX + Mojo monorepo. Open-sourced milestones (verified in `README.md`): Mojo stdlib (Mar 2024), MAX GPU abstractions & `/max/kernels` (May 2025), MAX Python framework (Nov 2025), **Mojo compiler `/Mojo` (Aug 2026)**. Mojo expresses register-level SIMD/warp/tensor-core tiling parametrically without C++ template explosion. **CRITICAL license split (`LICENSE` verbatim):** Mojo compiler/stdlib are **`Apache-2.0 WITH LLVM-exception`**, while **portions of MAX source & binaries remain under the proprietary MAX License**. **No Qualcomm Hexagon `v81` target** in `/max/kernels`.

### 2.8 `karpathy/llama2.c` & Minimalist Bare-Metal Forks

* **[`karpathy/llama2.c`](https://github.com/karpathy/llama2.c) (`★20,528`, `MIT`, last pushed `2024-08-06`):** Reference single-file zero-dependency C transformer (`run.c` `F32`, `runq.c` `Q8_0` symmetric group quant + `mmap`). Established the zero-framework minimalist blueprint (exact flat memory-mapped binary + static activation arena — same spirit as Harmony's `.q4rm` format!).
* **[`zeux/calm`](https://github.com/zeux/calm) (`★644`, `MIT`, by Arseny Kapoulkine, pushed `2025-05-29`):** Minimalist zero-dependency `llama2.c` descendant targeting maximum single-GPU `B=1` bandwidth utilization on **CUDA and Metal** (`F16`/`FP8`/`GF4` group-4, supports GQA, partial RoPE, and MoE top-k). Demonstrates that minimalist engines routinely hit `>90%` peak memory bandwidth by eliminating graph-scheduler allocations, framework dispatch layers, and unaligned padding — directly validating Harmony's persistent DSP ring buffer design.

### 2.9 Classic Low-Level GEMM Libraries (`BLIS`, `gemmlowp`, `ruy`, `XNNPACK`)

* **[`flame/blis`](https://github.com/flame/blis) (`★2,715`, `BSD-3-Clause`, pushed `2026-12-04`):** Decomposes GotoBLAS's **5-loop cache blocking** (`JC[NC] → PC[KC] → IC[MC] → JR[NR] → IR[MR]`) so porting to any new ISA requires writing **only ONE `MR × NR` register-resident microkernel** plus `packA`/`packB`!
  * **Direct mapping to Hexagon `v81` `8 MiB` VTCM:** Instead of L3/L2/L1 implicit caches, map **`NC`** to the `8 MiB` VTCM weight bank (`~2× 1.7 MiB` double-buffered expert slabs), **`KC`** to the `2K`-element W8A8 dynamic-quant superblock (`ggml-hexagon 2.0`), **`MC`** to token batch tile (`32` rows for HMX), and **`MR × NR`** to the **`32 × 32` (`FP16`) / `32 × 64` (`Deep-HMX 64C`)** accumulator!
* **[`google/gemmlowp`](https://github.com/google/gemmlowp) (`★1,846`, `Apache-2.0`, last pushed `2024-01-29`, superseded by `ruy`):** Pioneered **rank-1 offset (zero-point) folding** for asymmetric `uint8 × uint8 → int32`: factoring `(A − z_a)(B − z_b) = AB − z_a·ΣB − z_b·ΣA + K·z_a·z_b` out of the `O(MNK)` inner loop into `O(MK + NK)` packing-time row/col sums. **Note:** `ggml-hexagon`'s `hmx-w8a8-utils.h:31` (`-(sum_w << 7)`) and Qualcomm `MixFold`'s `W2-SEQ` row-sum fold (`R_m = Σ X_k^q`) are the exact mathematical descendants of `gemmlowp`'s trick!
* **[`google/ruy`](https://github.com/google/ruy) (`★327`, `Apache-2.0`, pushed `2026-11-27`):** TFLite's default ARM64 GEMM library, **specifically tuned for small and rectangular shapes** (e.g., `M = 1..8`, `50×50`, `100×100` — just like Qwen4's `hc_lr=256`, `ssm_beta_alpha=64`, `router=256×2048`, and `M=1..8` MoE decode!). Avoids expensive full-matrix blocking overhead on tiny `M`, supports offline/cached RHS `prepack`, and uses a low-latency **spin-then-futex** thread pool (`sdot`/`i8mm` hand-written AArch64 inline ASM).
* **[`google/XNNPACK`](https://github.com/google/XNNPACK) (`★2,524`, `BSD-3-Clause`, pushed `2026-12-08`):** Powers LiteRT, ExecuTorch, ONNX Runtime, and PyTorch mobile. Uses **`xngen`** Python template generators to emit hundreds of hand-scheduled AArch64/x86/RVV/Hexagon ASM microkernels. Key 2026 capabilities verified in `CMakeLists.txt` & `src/configs/gemm-config.c`:
  * **Dynamic quantized LLM GEMM configs:** `qp8_f32_qc2w` (**2-bit!**), `qp8_f32_qc4w`, `qp8_f32_qb4w` (blockwise 4-bit), `qp8_f32_qc8w`, `qd8_f16_qc4w`, `qdu8_f16_qc4w`, plus KleidiAI microkernel delegation (`XNNPACK_ENABLE_KLEIDIAI=ON`).
  * **ARM64 ISA gates:** `I8MM`, `SME`, `SME2` (including `SME2.1` runtime dispatch).
  * **Hexagon `HVX` + `HMX` backend (`gemm-config.c:411`):** Both `XNNPACK_ENABLE_HVX` and `XNNPACK_ENABLE_HMX` are **enabled by default** — rare BSD-3-Clause open-source HMX microkernel corpus.

### 2.10 `Niko1221/Strata`

* **Repo:** [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`★57,268`, `MIT`, pushed `2026-12-08`; v0.2.29 / engine v0.1.74).
* **Primary-source architecture (`AGENTS.md` + `README.md`):** Three-layer desktop/CLI MoE streaming engine:
  * **Native engine:** **C++ / CUDA / HIP / SYCL / Metal** (`src/`, `include/`, `metal/`, `sycl/`) — *not* Rust at the compute core (Rust/Tauri is only the desktop shell `app/desktop`, Node in `app/host`, Python server in `serve/`).
  * **3-tier MoE streaming:** Hot experts in VRAM, warm in host RAM, cold streamed asynchronously from NVMe (`io_uring` on Linux) with lightweight predictive prefetching.
  * **Official `Qwen4-35B-A3B` packs** ([`strata-engine/Qwen4-35B-A3B-Strata`](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)): **Strata Compact `11.49 GB`** (12 GiB GPU), **Balanced `22.64 GB`** (24 GiB GPU), **Ultra `28.08 GB`** (32 GiB GPU). Defaults explicitly recommend **ISTA-DASLab `GSQ-RCO` first (`Q2_0`, `IQ2_XS`, `IQ3_XXS`, `IQ3_S`)**, then Unsloth (`UD-Q4_K_XL`, `UD-IQ4_XS`, `UD-IQ3_XXS`).
  * **Takeaway:** No Android/Hexagon backend; confirms `Q2_0` + `ISTA-DASLab` mixed non-uniform sensitivity curve and 3-tier coarse expert slab streaming as industry consensus for consumer MoE.

---

## 3. Cross-IC Shared-Memory Assembly Tricks (`SM8850`: Oryon + Hexagon `v81` + Adreno `840v2`)

### 3.1 Non-Temporal Loads & Stores (Bypassing Caches on Cold Weights)

| Processor | Non-Temporal Load | Non-Temporal Store | When to Use vs Avoid on SM8850 |
|---|---|---|---|
| **Oryon Gen 3 ARM64 CPU** | `ldnp q0, q1, [x0, #0]` | `stnp q0, q1, [x0, #0]` | **USE** when streaming Tier-2 `W4_G64` cold experts (`1.67 MB` each, > per-core L1D, single-use during `K=1..2` decode) to avoid evicting shared activations, router weights, and hot KV from L1D/L2. **CAVEAT:** ARM64 `ldnp` relaxes read-after-read address dependency ordering (`dmb ld` if pointer chasing); test paired ABBA on Oryon since microarchitectures vary on whether `ldnp` suppresses HW stride prefetcher! |
| **Hexagon `v81` HVX** | `Vd.tmp = vmem(Rt)` *(register-temp)* / `vmem(Rt):nt` | **`vmem(Rt+#0):nt = Vs`** (`hvx-base.h:16`) | **USE `:nt` stores** for large write-only DDR outputs (prefill KV writes, logits) so they don't pollute L2. **USE `.tmp` loads** inside unrolled unpack packets to save 1–2 vector registers (`V0–V31`). |
| **Hexagon `v81` User-DMA** | `desc->src_bypass = 1` | `desc->dst_bypass = 1` | **ALWAYS ON for DDR↔VTCM weight slabs** (`75.36 GB/s` solo, `#25`, matching `ggml-hexagon` `dma-queue.h:200–201`). Keeps cDSP L2 clean for scalar metadata, descriptors, and `work_queue` atomics! Turn `src_bypass = 0` *only* for tiny hot tensors already resident in L2 (`< 64 KB`). |

### 3.2 Hardware Prefetch Tuning

* **Oryon ARM64 (`src/` Tier-2 `W4_G64` `6T` NEON):**
  * Stream cold expert weight rows with **`prfm pldl1strm, [x_wt, #512]`** (and `#1024` / `#2048` L2 lookahead `prfm pldl2strm`), **not** `pldl1keep` (which allocates into MRU way and evicts the `x_q8` activation vector!).
  * Keep the `2048 B` (`H=2048` `int8`) activation vector warm with **`prfm pldl1keep`** before entering the `N`-row loop (it fits entirely inside `32` `64 B` cache lines!).
  * Tune prefetch distance to cover SM8850 LPDDR5X latency (`~90–120 ns` × `11.5 GB/s/core` ≈ `1.0–1.4 KB` ahead per core).
* **Hexagon `v81` (`dsp/`):**
  * **2D strided L2 prefetch:** `Q6_l2fetch_AP(addr, Q6_P_combine_RR(stride, Q6_R_combine_RlRl(width, height)))` (`hex-utils.h:583`, default `16 KB` row width). Issues **only 1 instruction** to background-fetch an entire 2D tile into L2 — strictly prefer over `dcfetch` loops for non-uDMA rows (e.g., RMSNorm / GDN state vectors / router weights).
  * **Single-line L1D prefetch:** `dcfetch(ptr)` (`64 B` line on `v73+`) 2–4 loop iterations ahead for scalar metadata / GGUF block scales.
  * **Rule:** Never place `l2fetch` in the same VLIW packet as `vmem`, and never `l2fetch` data being pulled by `uDMA src_bypass=1`.

### 3.3 Cacheline Bouncing, False Sharing & Cross-IC Coherency

1. **Strict `128 B` separation (`HEX_L2_LINE_SIZE = 128`, verified in `hex-common.h:318`):**
   * Separate every producer-written atomic (`dsp_req_seq`, `idx_write`, `seqn`) from every consumer-written atomic (`host_ack_seq`, `idx_done`, `idx_read`, `barrier`) by **`__attribute__((aligned(128)))`** (verified verbatim in `dma-proxy.h:400`, `hmx-queue.h:489`, `work-queue.c:426`). Matches both Hexagon's `128 B` L2 line and ARM64 big.LITTLE coherence pair stride (`2 × 64 B`).
2. **Acquire / Release memory ordering (zero heavyweight `dsb sy` in hot spin loops!):**
   * **ARM64 host:** Publish ring payload → `stlr` (`atomic_store_explicit(..., memory_order_release)`); poll completion → `ldar` (`memory_order_acquire`) or `relaxed` spin + single trailing `atomic_thread_fence(memory_order_acquire)` (`work-queue.c:500–504`).
   * **Hexagon `v81` DSP:** Before `dmstart`/`dmlink`, issue **`release(%0):at`** on the descriptor address (`dma-queue.h:117,122`). After VTCM `vscatter`/`vgather`, issue **`vmem(%0+#0):scatter_release`** (`hvx-base.h:520`). Use `syncht` only after explicit cache maintenance (`hex_l2flush`).
3. **CRITICAL `64 B` cache-flush stride trap (`hex-utils.h:598`):**
   * Even though `HEX_L2_LINE_SIZE = 128`, **L1D line size on Hexagon `v73+` is `64 B`**! Stepping `Q6_dccleaninva_A` by `128 B` **silently skips every odd L1D line** — always step by `64 B` whenever explicit flushing is required.
4. **SM8850 hardware IO-coherency (verified in `#62`):**
   * CPU ↔ cDSP via `fastrpc_mmap` is **hardware-coherent** (no `dc cvac` needed!).
   * CPU ↔ Adreno `840v2` binds **`10 × 512 MiB = 5.0 GiB` zero-copy** via `CL_MEM_ION_HOST_PTR_QCOM (0x40A8) | CL_MEM_HOST_IOCOHERENT_QCOM (0x40A9)`.
   * *Caution (`llama.cpp#32994`):* If host buffers (`GGML_HEXAGON_HOSTBUF`) bypass DMA mapping on non-coherent paths, stale reads occur — always verify with SHA-256 parity test (`host-ref` vs silicon, per `#107`).
5. **SM8850 Android 16 FastRPC 10.0-second watchdog (`NG-FASTRPC-10S-WDOG`, verified live in `#104`):**
   * Any single FastRPC call exceeding **`10.0 s`** (busy OR idle `qurt_sleep`!) is force-killed by the CDSP kernel with `AEE_ECONNRESET = 0x8000040d` (0 tombstones, 0 SSR).
   * **Design law:** Return `AEE_SUCCESS` cooperatively from `q4_dsp_run_ring_loop` every **`4.0 s`** (`(HAP_perf_get_time_us() - loop_t0_us) >= 4000000ULL`, keeping `dsp_state = Q4_DSP_IDLE`), check timer/abort only every **`4,096` polls (`& 0xfff`, `−0.02%` overhead per `voltasm#46`)**, and park host worker thread on `pthread_cond_wait` when idle. Overhead = **1 RPC re-entry `~25 µs` per `4.0 s` (`0.0006%`)**.

### 3.4 Work-Stealing vs Static Pinned Thread Pools

* **Oryon Gen 3 ARM64 (`2P + 6p` = 8 cores):**
  * **Static affinity **`6T [2..7]` (`2P + 4p`)** is mandatory** (`#62`): saturates LPDDR5X at **`69.72–72.98 GB/s`** while leaving `cpu0..1` free for Android OS interrupts, FastRPC kernel thread, and UFS 4.1 IRQ/NVMe completion. Spawning **`8T` triggers spin-contention collapse (`72.98 → 31.8 GB/s`, `−56%`!)**.
  * **Hybrid scheduling:** Static row-split wins when `N` is tiny & uniform (`K=1`, `N=4` experts → `41.2 µs/layer`); **atomic work-stealing** wins when `N` is large or heterogeneous across `2P` (faster prime) + `4p` (efficiency) cores (`K=8`, `N=19` unique experts → **`27.1 µs/expert`**, `#62`!).
  * **Low-contention latch (`llm.asm#153`):** Count **only unscheduled/participating workers** in the barrier latch (unlike `work-queue.c:492` which wakes all `n_workers`).
  * **Idle wait instruction:** Prefer **`sevl; wfe` (event-stream wait on cacheline monitor)** over bare `yield` (often a NOP on ARM64 out-of-order cores!) or tight spin when waiting `> 2 µs` for a DSP mailbox release — cuts core power and L2 snoop traffic while waking in `< 100 ns` on store to the watched line.
* **Hexagon `v81` QuRT Workers (`work-queue.c`, `dma-proxy.h`, `hmx-queue.h`):**
  * Hot spin uses **`pause(#255)`** (`hex-utils.h:608`) — yields SMT pipeline slots cleanly to active compute threads.
  * Adaptive poll counts on `v81+` (`__HVX_ARCH__ > 79`): **`DMA_PROXY_POLL_COUNT = 2000`** and **`HMX_QUEUE_POLL_COUNT = 2000`** (vs `1` on `≤ v79`) before sleeping on `qurt_futex_wait`.
  * **CRITICAL:** Always call **`qurt_hvx_unlock()` before `qurt_futex_wait()`** (`work-queue.c:452–453`) so sleeping workers never pin HVX hardware contexts away from active threads or camera/ISP services!

### 3.5 DMA Ring Ping-Pong (Triple-Buffered VTCM Pipeline)

Inside Hexagon `v81`'s **`8 MiB` VTCM** (`~6.5–7.0 MiB` practical after persistent activation/LUT/descriptor reservations):

```text
Time slot t:
  [uDMA HW Engine]  DDR (40-bit VA, src_bypass=1) ──► VTCM Raw Slab[(t+1) % 2]   (0% HVX cycles, 75.36 GB/s)
  [HVX 4–6 Threads] VTCM Raw Slab[t % 2] ──► unpack planar W{2,3,4} + FWHT-32 ──► VTCM Tile[t % 2] (163–320 GB/s)
  [HMX Dedicated Q] VTCM Tile[(t-1) % 2] × Act Tile ──► mxswapacc / acc drain    (27.41 TFLOPS)
```

* **Double vs Triple buffering:**
  * For **`K=1` decode** (100% memory-bound: `uDMA` = `22.2 µs` for `1.67 MB` `W4_G64` vs HVX unpack `5.2 µs` at `320 GB/s`): **2-stage ping-pong** (`2 × 1.67 MB = 3.34 MB` expert slabs, or **2 × 128 KB K/N-tile micro-ring** for fused `gate+up+SwiGLU+down`!) completely hides unpack + compute with **`> 4.5 MiB` VTCM headroom left over**!
  * For **`K ≥ 16` prefill** (HMX-heavy): **3-stage ring** (`uDMA` ∥ `HVX unpack+rescale` ∥ `HMX Deep-64C` via dedicated `hmx-queue` thread + `mxswapacc`) prevents HMX from ever stalling on HVX tile prep.
* **Tile sizing:** Reuse **`shared_banks`** across all 40 layers (`volta-moe-lab` Idea 3: `21.5×` scratch reduction) and keep **two fallback descriptor rings** (`ring0` active + `ring1` 16-entry overflow, `dma-queue.h:333–334`) so `dma_ring_push` never deadlocks on deep batch queues.

### 3.6 Hexagon `v81` HMX Microkernel Trade-Off Matrix

Synthesized verbatim from `ggml-hexagon` (`hmx-utils.h`, `hmx-w8a8-utils.h`, `#32582`, `#33347`, `#33604`, `#32198`) and Qualcomm **`MixFold`** (`arXiv:2611.26976v3`, measured on `SM8850` `v81`):

| HMX Mode / Encoding | ASM Instruction / Path | Tile Size (Act × Wt) | VTCM Bytes / Tile | Native `v81` HMX? | `M=1` Eff. BW (`MixFold` / `#25`) | `K=N=2048` SoC Energy (`MixFold` Table 1) | Overflow / Accuracy Catch | Best Role in Harmony (`Qwen4-35B-A3B`) |
|---|---|---|---:|---|---|---|---|---|
| **FP16 HMX** (`hf × hf` / `:deep`) | `activation.hf = mxmem(...):deep` + `weight.hf = mxmem(...)` | `32×32` Crouton | `2,048 B` | **Yes (public SDK)** | `67.2 GB/s` (`80%` of `84.1` ceiling for `Q4_0`) | `0.378 mJ` (`M=32`) / `2.248 mJ` (`M=512`) | **`±65504` overflow (`#32198`)**; subnormals `< 0.01` need `256×` boost + col-scale `0x1c00` (`#33604`) | QSA FlashAttention prefill, GDN chunked prefill, Stage-1 reference parity |
| **INT8 `Deep-HMX 64C`** (`ub:deep × b:deep`) | `activation.ub = mxmem(...):deep[:cm]` + `weight.b = mxmem(...):deep` | `32×64` deep pair | `2,048 B` act / `4,096 B` wt pair | **Yes (public SDK, `v73+`)** | ~`75 GB/s` (uDMA-bound w/ `320 GB/s` HVX unpack) | **`~0.14–0.16 mJ`** *(INT class)* | Dynamic power-of-2 shift `p = max(0, 17-cl0(l1_w<<7))` prevents 16-bit wrap; **clamp `u8 ≥ 1` (`-128→-127`)**; **use Rudin-Shapiro-32 FWHT (`3.2–3.9×` KLD drop!)** | **Primary prefill & verify GEMM (`K ≥ 8`)** for `W4_G64`, `W3_G64`, `W2_G64`, `Q8_0` |
| **Native INT4 HMX** (`ub × n` / `.n:2x`) | Internal HTP / QNN tiled `W4A16` or `W4A8` | `32×64` / `32×128` | `1,024 B` wt | **Probe required** *(private HMX encoding on `v81`)* | **`76.4 GB/s` (`91%` of `84.1` ceiling!)** (`79.2` excl. HMX) | **`0.144 mJ` (`−62%` vs FP16, `M=32`) / `1.303 mJ` (`−42%`, `M=512`)** | Per-channel / LPBQ integer scales; skips HVX weight unpack entirely | **TEST** if `.n` opcode assembles & passes `v81` silicon probe; else unpack `W4_G64→i8` @ `320 GB/s` into `Deep-HMX 64C` |
| **Native FP8 HMX** (`f8 × f8`) | `v81` `.f8` E4M3 *(probe required)* | `32×64` | `2,048 B` | **Probe required** | uDMA-bound (`~75 GB/s`) | Between INT8 and FP16 | Scale overflow requires vectorized HVX range check + FP32 epilogue (`#33741`) | **Ideal for `hc_*` Hyper-Connection mixers** (4-stream dynamic range) & optional `128 B` = 1-HVX-vec Engram rows |
| **`W2-SEQ` Row-Sum Fold** (`MixFold` Sec 3.1) | `W̃2 = 2·W2 + 1` → `2·P2 + R_m`, `R_m = Σ X_k^q` | Native signed `W2 ∈ {-2,-1,0,1}` | `512 B` wt | **Internal HTP ISA** *(via HVX→`Deep-HMX 64C` otherwise)* | Memory-bound (`2 bpw`!) | Sub-`0.14 mJ` class (half bytes of `W4`) | Converts asymmetric `{-2..1}` to symmetric **`{-3,-1,+1,+3}`** with 1-bit shift + activation row-sum bias; odd `(R_m - R_c)/2` truncation only | **ADOPT algebra** for Harmony `HVX_W2_G64` (`{-3,-1,+1,+3} × d/2` symmetric grid — zero extra ops!) |
| **`W3` Bit-Plane Fold** (`MixFold` Sec 3.2) | `W3 = 2·W2 + W1` (`⌊W3/2⌋` + LSB) + activation-fold `⌊X_k^q/2⌋` | `W2` + `W1` planes back-to-back | `768 B` wt (`3 bpw` exact) | Non-native (`2` native plane MMAs into **1** accumulator!) | Memory-bound (`3 bpw`) | Avoids double requant/saturation | Avoids `W3→FP16` unpack on HVX when native `W2`/`W1` HMX exists; on public SDK, Harmony's planar `lo2+hi1` HVX unpack already hits **`163.1 GB/s`** (`>2.1×` uDMA!) | **KEEP** planar `lo2+hi1` (`HVX_W3_G64`, `163.1 GB/s`); bit-plane HMX fold only if native `W2`/`W1` opcode unlocked |
| **HVX `vrmpy(b,b)`** *(decode `M=1..4`)* | `Q6_Vw_vrmpyacc_VwVbVb` (`128` MACs/cycle/HVX) | `1×128` vector | `128 B` | **Yes (`v65+`)** | **`72–75 GB/s` (100% uDMA-limited!)** | Lowest at `M=1` (no HMX tile padding waste!) | Exact `int32` accumulation — zero FP16 overflow; multiply scale once per `g=64` group | **Primary `K=1..4` decode GEMV** (`dot_i8 = 988×`, `dot_u8_i8 = 1,003×`, `#97`) |

*(Note: `T-MAN INT4` HVX LUT reached `71.0 GB/s` / `84%` in `MixFold` Table 2, beating `llama.cpp Q4_0` `67.2 GB/s`, but leaving HMX idle during decode/prefill; Harmony's zero-LUT `W4_G64` hits `320 GB/s` unpack + uses `vrmpy`/`Deep-HMX 64C`.)*

---

## 4. Actionable Harmony ASM Upgrade Matrix

All verdicts follow the project's clean-room **`Apache-2.0`** policy and real-data ceiling guardrail (`#25`, `#62`, `#97`, `#104`, `#107`):

| # | Technique / Idea | Primary Source & URL | Verified Measured Gain | Expected SM8850 Harmony Impact | Target Module | Numerical / Intel Risk | License Verdict | Status |
|---:|---|---|---|---|---|---|---|---|
| **1** | **40-bit `uDMA` `desc_type=10` + `HAP_MEM_FLAGS_EXTENDED_MAP`** | [`llama.cpp` `dma-queue.h`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/dma-queue.h), [`main.c`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/main.c) | Bypasses `3.50 GiB` 32-bit VA wall (enables DMA64 on S26 Ultra `v81`) | Maps **full `6–8 GiB` resident T1+T2 weights** directly to cDSP uDMA — eliminates Tier-2 copy/windowing overhead | `dsp/vtcm_mgr.c`, `dsp/q4_dsp_main.c` | Zero (bit-exact) | `MIT` (clean-room OK) | **ADOPT (P0)** |
| **2** | **`NG-FASTRPC-10S-WDOG` `4.0 s` cooperative slice + `0xfff` poll** | Live SM8850 `#104` + [`voltasm#46`](https://github.com/midhatn/voltasm/pull/46) | Fixes 100% fatal `10.0 s` kill (`0x8000040d`); `0xfff` poll = `−0.02%` | Enables indefinite `--serve` & long legacy prefills at **`0.0006%` RPC overhead** (`25 µs / 4 s`) | `dsp/q4_dsp_main.c`, `src/fastrpc_bridge.c` | Zero | `MIT` (in-flight `#105`) | **ADOPT (P0)** |
| **3** | **Online Rudin-Shapiro-32 FWHT + `Deep-HMX 64C` (`U8×S8`)** | [`llama.cpp#32582`](https://github.com/ggml-org/llama.cpp/pull/32582), [`#33347`](https://github.com/ggml-org/llama.cpp/pull/33347), [`#33581`](https://github.com/ggml-org/llama.cpp/pull/33581) | **`+47.5%` `pp` / `+10.5%` `tg`** on SM8850 S26+; **`3.2–3.9×` KLD drop** | Doubles prefill/verify HMX throughput vs FP16, cuts energy `~42–62%`, avoids `#32198` `±65504` NaN | `dsp/asm/`, `dsp/hmx_mm.c` | Positive (**improves** top-1 `+1.6–5.2%`!) | `MIT` (clean-room OK) | **ADOPT (P0)** |
| **4** | **`qf32` unconditional conversion before branch (`HEXAGON_Tools 21.0.04` bug)** | [`llama.cpp#34016`](https://github.com/ggml-org/llama.cpp/pull/34016) | `2,625 NaNs, cos 0.16 → 0 NaNs, cos 0.9967` on Qwen4 ViT | Prevents silent tail corruption whenever `n % 64 != 0` — enforce inside `check_asm.py`! | `dsp/*.c`, `tools/check_asm.py` | **Critical safety fix** | `MIT` (clean-room OK) | **ADOPT (P0)** |
| **5** | **16-copy skewed VTCM LUT (`516 B` stride, `4 B` skew) for *legacy* `IQ3_XXS`** | [`llama.cpp#33407`](https://github.com/ggml-org/llama.cpp/pull/33407) | **`+9.1% to +17.2%` 1-core TG** (`48 → 3` colliding lanes) | Speeds up legacy `IQ3_XXS` baseline vectorization (`#103`) for only `~8–16 KB` VTCM (keep native Harmony codecs zero-LUT!) | `dsp/legacy_quant.c` | Zero (bit-exact) | `MIT` (clean-room OK) | **ADOPT (P0 for legacy)** |
| **6** | **Multilingual lossless 1-bit block-FWHT `lm_head` shortlist (`63.6 MB`)** | [`voltasm#53`](https://github.com/midhatn/voltasm/pull/53), [`#54`](https://github.com/midhatn/voltasm/pull/54) | **`−61.1%` `lm_head_B7`** (`609→237 µs`), `+21.7–42.1%` non-EN vs FR-Spec | Cuts Qwen4 248K draft `lm_head` read **`508 → 65.6 MB` (`7.7×`!)** via HVX `vpopcount` + `1,024`-row rerank (**`~5–6 ms/draft step` saved**) | `dsp/lm_head_shortlist.c`, `tools/pack_q4rm.py` | Lossless across all languages | `MIT` (author's own) | **ADOPT (P0)** |
| **7** | **`release(%0):at` before `dmstart`/`dmlink` + `scatter_release` after `vscatter`** | [`llama.cpp` `dma-queue.h`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/dma-queue.h), [`hvx-base.h`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/hvx-base.h) | Prevents silent out-of-order DMA/VTCM data races | Mandatory memory-ordering hygiene for triple-buffered VTCM ring | `dsp/vtcm_mgr.c`, `dsp/asm/` | Critical correctness fix | `MIT` (clean-room OK) | **ADOPT (P0)** |
| **8** | **`128 B` `aligned` producer/consumer split + `pause(#255)` + `qurt_hvx_unlock()`** | [`llama.cpp` `work-queue.c`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/work-queue.c), [`dma-proxy.h`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/dma-proxy.h) | Eliminates false sharing & HVX starvation when sleeping | Keeps all `6` SMT DSP threads & `2000`-iter `v81` proxy polls glitch-free | `dsp/q4_dsp_main.c`, `src/fastrpc_bridge.c` | Zero | `MIT` (clean-room OK) | **ADOPT (P0)** |
| **9** | **`64 B` stride in `Q6_dccleaninva_A` cache flushes** | [`llama.cpp` `hex-utils.h:598`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/hex-utils.h) | Prevents skipping odd `64 B` L1D lines on `v73+` | Eliminates subtle half-line cache-flush corruption | `dsp/q4_dsp_main.c` | Critical correctness fix | `MIT` (clean-room OK) | **ADOPT (P0)** |
| **10** | **`POSIX_FADV_RANDOM` on Engram + `POSIX_FADV_DONTNEED` on shard loader** | [`th0rgal` `tri-v2.patch`](https://huggingface.co/th0rgal/Qwen4-35B-A3B-Hexagon-HMX-GGUF), [`voltasm#41`](https://github.com/midhatn/voltasm/pull/41), [`llama.cpp#32992`](https://github.com/ggml-org/llama.cpp/pull/32992) | Avoids 256 KiB read-ahead bloat & Android `lmkd` kills | Preserves `~9.15 GiB` `MemAvailable` on 16 GB Android 16 | `src/engram_io.c`, `src/loader.c` | Zero | `Apache-2.0` / `MIT` | **ADOPT (P0)** |
| **11** | **`256×` scale boost + HMX col-scale `0x1c00` (subnormal guard) + `ScaleAuditStats`** | [`llama.cpp#33604`](https://github.com/ggml-org/llama.cpp/pull/33604), [`voltasm#48/#52`](https://github.com/midhatn/voltasm/pull/48) | **`17×` lower RMS error** (`6.6%→0.38%`), **0 extra DSP cycles** | Protects quiet FP16 HMX / Adreno groups from subnormal underflow | `dsp/hmx_mm.c`, `tools/pack_q4rm.py` | Positive (major tail gain) | `MIT` (clean-room OK) | **ADOPT (P0)** |
| **12** | **Fused `hc_down (256) + hc_inject (4) = 260` single matmul + don't repack `ple_conv1d`** | [`ik_llama.cpp#3109`](https://github.com/ikawrakow/ik_llama.cpp/pull/3109), [`#3107`](https://github.com/ikawrakow/ik_llama.cpp/pull/3107) | Halves `8192`-dim HC input read; avoids `conv1d` corruption | Shaves 80 redundant `8192`-dim activation loads/token across 40L | `dsp/hc_ops.c`, `tools/pack_q4rm.py` | Zero (bit-exact) | `MIT` (clean-room OK) | **ADOPT (P1)** |
| **13** | **Chunked HMX GDN prefill + remove `vextract`/divs in FA + 32-bit `cmask` skip** | [`llama.cpp#33831`](https://github.com/ggml-org/llama.cpp/pull/33831), [`#33741`](https://github.com/ggml-org/llama.cpp/pull/33741) | **`+19.4%` 4K prefill** (`GDN`); **`1.1–1.9×` FA prefill** | Major `pp512/pp4096` TTFT gain across 30 GDN + 10 QSA layers | `dsp/gdn_ops.c`, `dsp/qsa_fa.c` | Zero | `MIT` (clean-room OK) | **ADOPT (P1)** |
| **14** | **5-stage in-place `vshuff` transpose (`-4,-8,-16,-32,-64`)** | [`llama.cpp` `hmx-utils.h:42`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/hmx-utils.h) | Zero `vscatter` bank conflicts, 0 B stack scratch | Speeds up dynamic runtime activation tile packing for HMX | `dsp/hmx_pack.c` | Zero | `MIT` (clean-room OK) | **ADOPT (P1)** |
| **15** | **Unscheduled-only barrier latch + duplicate-tensor export guard + `−128` edge test** | [`llm.asm#153`](https://github.com/alesha-pro/llm.asm/pull/153), [`#176`](https://github.com/alesha-pro/llm.asm/pull/176), [`#171`](https://github.com/alesha-pro/llm.asm/pull/171) | Cuts barrier contention when `jobs < n_threads` | Faster `K=1` (`N=4` experts on `6T` Oryon); catches `u8 >= 1` `-128` boundary bugs | `src/cpu_pool.c`, `tests/` | Positive (bug prevention) | `MIT` (clean-room OK) | **ADOPT (P1)** |
| **16** | **Mixed-quant fused `MUL_MAT_NX` + symmetric `W2-SEQ` `{-3,-1,+1,+3}` grid** | [`llama.cpp#33861`](https://github.com/ggml-org/llama.cpp/pull/33861), [`MixFold` `2611.26976`](https://arxiv.org/abs/2611.26976) | Eliminates double activation read on mixed `gate`/`up` quants | Enables mixed `W2`/`W3`/`W4` fused `gate+up+SwiGLU` in one VTCM pass | `dsp/moe_ops.c`, `tools/pack_q4rm.py` | Positive (`W2-SEQ` beats asymmetric `W2`) | `MIT` / math formula only *(note `MixFold` text is `CC-BY-NC-ND`!)* | **ADOPT (P1)** |
| **17** | **Zero-syscall `upmucnt0..7` + `c15:14` / `c19:18` HW profiling** | [`llama.cpp` `hex-utils.h:545`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/hex-utils.h) | Avoids `qurt_pmu_get` trap latency on `v79+` | Pinpoints exact HVX stall vs uDMA wait cycles in `--profile` mode | `dsp/q4_dsp_perf.h` | Zero | `MIT` (clean-room OK) | **ADOPT (P1)** |
| **18** | **Oryon ARM64 `FEAT_I8MM` (`smmla` `2×2`) for `K=4..8` Tier-2 CPU verify** | [`ARM-software/kleidiai`](https://github.com/ARM-software/kleidiai), [`llama.cpp#33872`](https://github.com/ggml-org/llama.cpp/pull/33872) | `2×` MACs/inst vs `sdot` on `M ≥ 2` | Amortizes Tier-2 `W4_G64` unpack over `K=4..8` verify tokens (like `iqk` `func16`!) | `src/cpu_moe_neon.c` | Zero (exact `int32`) | `Apache-2.0` / `MIT` | **TEST (ABBA)** |
| **19** | **ARM64 `ldnp` non-temporal loads + `sevl; wfe` idle wait + `prfm pldl1strm`** | ARMv8-A ISA / `google/ruy` | Saves L1D/L2 thrash & snoop power on cold slabs | May lift `6T [2..7]` concurrent `uDMA+CPU` ABBA beyond `70.19 GB/s` — **must A/B** in case Oryon disables HW prefetcher on `ldnp`! | `src/cpu_moe_neon.c`, `src/cpu_pool.c` | Zero | Clean-room ISA | **TEST (ABBA)** |
| **20** | **Probe `v81` native HMX `.n` (INT4) & `.f8` (FP8) + `XNNPACK` HMX kernels** | [`MixFold` `2611.26976`](https://arxiv.org/abs/2611.26976), [`XNNPACK`](https://github.com/google/XNNPACK/blob/master/src/configs/gemm-config.c) | **`76.4 GB/s` (`91%`) & `−62%` energy** for native `W4` MMA | If public SDK assembler emits `.n`/`.f8` cleanly on `v81`, saves HVX unpack power for `W4_G64` & `hc_*` | `dsp/probes/` | Low (verify vs `host-ref`) | `BSD-3-Clause` (`XNNPACK`) | **TEST (probe)** |
| **21** | **Adreno `840v2` raw `kgsl` PM4 HCQ (`tinygrad` style)** | [`tinygrad` `ops_qcom.py`](https://github.com/tinygrad/tinygrad/blob/master/tinygrad/runtime/ops_qcom.py) | Removes `~100.6 µs` OpenCL RTT (`#62`) | Revisit *only* if GPU Tier-2 beats CPU `6T` (`#62` showed `uDMA+CPU 6T = 70.19` > `uDMA+GPU = 69.04 GB/s` & `Trio = 68.26 GB/s`) | — | High (Android 16 SELinux / driver fragility) | `MIT` | **SKIP-WITH-REASON** |
| **22** | **Oryon ARM SME / SME2 GEMM offload (`KleidiAI SME2`)** | Live SM8850 `#25` vs [`llama.cpp#19357/#29394`](https://github.com/ggml-org/llama.cpp/pull/29394) | **Negative on SM8850:** `0.34 TFLOPS` FP16 (**`80×` slower** than HMX `27.41 TFLOPS`!) | Worse latency + `smstart`/`smstop` penalty; keep `NEON sdot`/`i8mm` on CPU and matrix math on HMX | — | None | `Apache-2.0` | **SKIP-WITH-REASON** |
| **23** | **Global `-rtr` CPU row-interleaving on shared RAM experts** | [`ik_llama.cpp` README](https://github.com/ikawrakow/ik_llama.cpp) | Forces CPU-only execution / `2×` RAM duplication | Breaks our `1×` zero-transpose shared `W4_G64` buffer between cDSP uDMA and Oryon `6T` (`~9.15 GiB` RAM cap!) | — | None | `MIT` | **SKIP-WITH-REASON** |
| **24** | **Code reuse from `GPL-3.0` (`Kengine`), unlicensed `htp-ops-lib`, or `MAX License`** | [`Kengine`](https://github.com/Pixfanthav/Kengine), [`htp-ops-lib`](https://github.com/haozixu/htp-ops-lib), [`modular/LICENSE`](https://github.com/modular/modular/blob/main/LICENSE) | N/A (legal) | **Hard exclusion:** incompatible with Harmony's clean-room **`Apache-2.0`** public release (same for `QTIP`/`QuIP#` `GPL-3.0` & `SpinQuant` `CC-BY-NC-4.0`) | All files | Legal contamination | **INCOMPATIBLE** | **SKIP-WITH-REASON** |

*(Also skipped for tooling scope: **`Halide`** caps at `HVX_v68` with no HMX; **`zml/zml`** relies on desktop PJRT plugins with no Hexagon/Adreno target; **`ktransformers` `kt-kernel`** is x86-64 Linux only; **`tinygrad` `DSP=1`** caps at `hexagonv65` with no HMX/uDMA; **`Strata`** targets desktop CUDA/HIP/SYCL/Metal.)*

---

## 5. Verified Canonical Source Index

### Qualcomm Hexagon DSP & Mobile NPU
* `ggml-org/llama.cpp` Hexagon HTP backend (`MIT`): https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-hexagon/htp
  * `dma-queue.h`: https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/dma-queue.h
  * `dma-proxy.h`: https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/dma-proxy.h
  * `hmx-queue.h`: https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/hmx-queue.h
  * `work-queue.c`: https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/work-queue.c
  * `hex-utils.h`: https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/hex-utils.h
  * `hex-common.h`: https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/hex-common.h
  * `hvx-base.h`: https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/hvx-base.h
  * `hmx-utils.h`: https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/hmx-utils.h
  * `hmx-w8a8-utils.h`: https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/hmx-w8a8-utils.h
  * `hmx-mm-w8a8-kernels.h`: https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/hmx-mm-w8a8-kernels.h
  * `dsv4-hc-ops.c`: https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/dsv4-hc-ops.c
  * `lightning-indexer-ops.c`: https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hexagon/htp/lightning-indexer-ops.c
* Paolo Rosson (`@redp314`): https://github.com/pangoleen · https://paolorosson.com/notes
* `th0rgal/Qwen4-35B-A3B-Hexagon-HMX-GGUF` (`Apache-2.0`): https://huggingface.co/th0rgal/Qwen4-35B-A3B-Hexagon-HMX-GGUF
* `qualcomm/QHLHub` (`BSD-3-Clause`): https://github.com/qualcomm/QHLHub
* `qualcomm/hexagon-mlir` (`BSD-3-Clause`): https://github.com/qualcomm/hexagon-mlir
* `qualcomm/toolchain_for_hexagon` (`BSD-3-Clause`): https://github.com/qualcomm/toolchain_for_hexagon
* `tinygrad/tinygrad` (`MIT`): https://github.com/tinygrad/tinygrad · `ops_dsp.py`: https://github.com/tinygrad/tinygrad/blob/master/tinygrad/runtime/ops_dsp.py · `ops_qcom.py`: https://github.com/tinygrad/tinygrad/blob/master/tinygrad/runtime/ops_qcom.py
* `halide/Halide` (`MIT`): https://github.com/halide/Halide/blob/main/src/CodeGen_Hexagon.cpp
* `apache/tvm` `v0.19.0` Hexagon runtime (`Apache-2.0`): https://github.com/apache/tvm/tree/v0.19.0/src/runtime/hexagon
* `haozixu/htp-ops-lib` *(no license — reference only)*: https://github.com/haozixu/htp-ops-lib · `arXiv:2509.23324`: https://arxiv.org/abs/2509.23324
* `Pixfanthav/Kengine` *(`GPL-3.0` — excluded)*: https://github.com/Pixfanthav/Kengine
* `MixFold` (Kim et al., Qualcomm, Nov 2026, paper text `CC-BY-NC-ND 4.0`): https://arxiv.org/abs/2611.26976

### CPU / GPU Bare-Metal Assembly Engines & GEMM Libraries
* `mozilla-ai/llamafile` (`Apache-2.0`): https://github.com/mozilla-ai/llamafile · `sgemm.cpp`: https://github.com/mozilla-ai/llamafile/blob/main/llamafile/sgemm.cpp
* `ARM-software/kleidiai` (`Apache-2.0`): https://github.com/ARM-software/kleidiai · upstream: https://gitlab.arm.com/kleidi/kleidiai
* `ikawrakow/ik_llama.cpp` (`MIT`): https://github.com/ikawrakow/ik_llama.cpp · `iqk_mul_mat.cpp`: https://github.com/ikawrakow/ik_llama.cpp/blob/main/ggml/src/iqk/iqk_mul_mat.cpp
* `kvcache-ai/ktransformers` (`Apache-2.0`): https://github.com/kvcache-ai/ktransformers · `kt-kernel`: https://github.com/kvcache-ai/ktransformers/tree/main/kt-kernel
* `alesha-pro/llm.asm` (`MIT`): https://github.com/alesha-pro/llm.asm
* `midhatn/voltasm` (`MIT`): https://github.com/midhatn/voltasm · PR `#58`: https://github.com/midhatn/voltasm/pull/58
* `zml/zml` (`Apache-2.0`): https://github.com/zml/zml
* `modular/modular` (`Apache-2.0 LLVM-exc` + `MAX License`): https://github.com/modular/modular
* `karpathy/llama2.c` (`MIT`): https://github.com/karpathy/llama2.c
* `zeux/calm` (`MIT`): https://github.com/zeux/calm
* `flame/blis` (`BSD-3-Clause`): https://github.com/flame/blis
* `google/gemmlowp` (`Apache-2.0`): https://github.com/google/gemmlowp
* `google/ruy` (`Apache-2.0`): https://github.com/google/ruy
* `google/XNNPACK` (`BSD-3-Clause`): https://github.com/google/XNNPACK · `gemm-config.c`: https://github.com/google/XNNPACK/blob/master/src/configs/gemm-config.c
* `Niko1221/Strata` (`MIT`): https://github.com/Niko1221/Strata · Qwen4 packs: https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata
