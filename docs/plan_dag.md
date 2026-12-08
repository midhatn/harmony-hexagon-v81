# Harmony — Qwen4-35B-A3B Bare-Metal Hexagon v81 Engine & Quantization Plan DAG

Current wave: Wave 5 (P5 Stage-4 High-Performance Engine & P4 Harmony Quant v2)

## Status

> **Live Snapshot:** `2026-12-08T15:14Z` (synchronized through swarm board `#161`).
> **Target Device:** Redmagic 11 Pro (`NX809J`, Qualcomm SM8850, Hexagon v81 `ARCH_VER=0x8081`, 12 HW threads, `8×128B` HVX, 1 HMX, `8.00 MiB` contiguous VTCM, `16 GB` LPDDR5X with `9.03–9.20 GiB` idle `MemAvailable`, Android 16 / Linux `6.12.38`, UFS 4.1 `~295 GB` free).
> **Device Status (`#152`):** Phone (`<DEVICE_SERIAL>`) went offline at `14:52Z` (`17:52+03:00`) after clean exit (`31.0 °C`, `9.1 GiB` free); awaiting USB-C / wireless ADB reconnect. Offline engineering (`dsp-kernels`, `host-runtime`, `verifier`, `web-research`, `model-ops`, `hw-quant`) continues unblocked in parallel.
> **Target Model:** `Qwen4-35B-A3B` (`55.48B` total w/ `40.96 GB` BF16 Engram on UFS `O_DIRECT` at `0 MiB` RAM + `blk.40` Dec-7 MTP + `RadixArk/Qwen4-35B-A3B-Dflash2` 5L draft).

### Wave 5 Active Frontier
| Item | Phase | State | Owner | Latest Verified Milestone |
| :--- | :---: | :--- | :--- | :--- |
| `P4-03` | P4 | **Active** | `hw-quant` | 40,960-tok zero-NC calib & 3L pilot DONE; streaming 40L `W4_max_v2` + `A_iq_v2` on `workstation` (`10/80` `.q4exp` per `#143`) |
| `P5-03` | P5 | **Verifying** | `verifier` | `#160` **`6e46d388...`** (`libq4_dsp_skel.so`, `libq4_host_ref.a` unchanged): **`NG-ISA-11` (`0x73000001`) + `NG-ISA-11b` (FP16 subnormals `0`-ULP `63,488/63,488`) FIXED across all 6 `.S` kernels**, `kernel_id=10` live self-test added, `K=32` `scalar_fallbacks` `10,240 -> 0`, `check_asm` `223` funcs PASS, `sim fails=0` (`row_T32_W4` `3.55×`); awaiting phone reconnect |
| `P5-04` | P5 | **Verifying** | `verifier` | Stage-4 Host `#144` (`186/186` unit PASS, T1 reserve `2,641` exp `0` `rc=-8`, `LAYER_RANGE` `5/5` `Paris` `0` watchdogs); `tests/ccc_gate.py` landed (`18/18` + `3/3` PASS `#158`); `host-runtime` folding `--mtp-window 4096`, `--diag-noplewait`, `-MMD -MP`, `dma_buf_mb` (`#154`) + `B6c` streaming SHA-256 (`#156`) |
| `P5-06` | P5 | **Active** | `dsp-kernels` | Building 3 cumulative 1-change-per-arm Sybil CCC `.so`s atop immutable `C1` (`6e46d388`, `#161`): **Arm 1** `hc` `8T` mix + `ng_x=4` (`-50..-70%`), **Arm 2** `gdn` HVX 1-pass `S` + `QSA B7c` `K=513` min-heap (`-45..-70%`), **Arm 3** dense uDMA VTCM ping-pong (`10–12 -> 35–55+ GB/s`) |

### SM8850 Per-Component Decode Roofline (`#147` Live `W4_max` vs `68.0 GB/s` DMA40 Mid-Band, `#151`)
| Component | Live `dsp_prof` (`ms` / 16 tok) | Achieved BW (`GB/s`) | `%` of `68.0 GB/s` | Priority / Lever |
| :--- | ---: | ---: | ---: | :--- |
| **`hc` (Hyper-Connections)** | `1,918 ms` | **`3.18 GB/s`** | **`4.7%`** | **#1 dense priority** — `663,552` 1T `expf()` + `2.65M` `ng_x=4` `f16->f32`/tok (`#160` Arm 1: `-50..-70%`) |
| **`shared` (Shared Expert)** | `326 ms` | `6.78 GB/s` | `10.0%` | Dense uDMA VTCM staging |
| **`gdn` (30L Gated DeltaNet)** | `2,483 ms` | `7.19 GB/s` | `10.6%` | **#2 dense priority** — 100% scalar pass-2 reading `S` 2× (`188.7 MB/tok`, `#160` Arm 2: `-55..-75%`) |
| **`qsa` (10L Sparse Attn)** | `524 ms` | `9.56 GB/s` | `14.1%` | Dense uDMA VTCM staging |
| **`lm_head` (`561 MiB` Q8)** | `676 ms` | `12.41 GB/s` | `18.3%` | Batched `W1_SIGN` shortlist (`94 MB` vs `3.67 GB` 7×) |
| **`moe_miss` / `moe_hit` / `dma_wait`** | `3,902 / 196 / 187 ms` | — | — | `dma40` `7.50 GiB` pool + `MoE-CORE` profile + `W4_max`/`A_iq` v2 |

### Key Verified Hardware & Quality Facts (Zero Synthetic Numbers)
- **Sealed Inner Rings (`P0`–`P3`):** `15/15` macro goals `Done:` (`cos=1.000000000`, `KL=1.830e-09` live on SM8850; Path-3 `1.60×` vs copy; `152/152` Stage-3b host tests).
- **40-bit v81 User-DMA Live Engine Proof (`P5-01` `#129`, live engine `#147`):** Probe `15×512 MiB = 7.50 GiB` simultaneous 40b VA (`62.46 GB/s` `desc_type=10`), `RPC_POLL_QOS(1000 µs)` `93.7 -> 56.0 µs` (`-40%`). Live engine `W4_max` `dma40` (`7,142 MiB`, `T1=3494 + T2=3648 MiB`, `VmRSS=46–51 MB`, `--ref-c`): **`cos=1.000000000000`, `rollback_exact=true (0)`**; `IQ3_XXS` `dma40` `.S`: **`cos=0.9998744`, `--nop-perturb-check bit_exact=true`**.
- **Theoretical SM8850 0-Miss Decode Ceilings (`68.0 / 75.36 GB/s`, `#151`):** `W4_max` `21.9 / 24.3 tok/s` no-spec (`31.8 / 35.3` `MTP-1+W1_SIGN`, `40.8` `DF2`), `A_iq` `29.8 / 33.0` (`42.5 / 47.1` `MTP-1+W1_SIGN`), `B_safe` `32.0 / 35.5`, `IQ3_XXS` `27.9 / 30.9`. HMX prefill (`27.41T`, `MFU=0.50`): `2,378` (`512`) -> `1,852 tok/s` (`1M` QSA).
- **Active Benchmark Governance (`#154`):** Interleaved CCC (`C1 -> Cand -> C2`, `>=6` seeded prompts, medians, `Cand > max(C1,C2)*(1+max(aa_floor,2.0%))`, `3%` drift void), `degenerate()` guard (`distinct<=2` or `>=85%` 1-char), `>=50 ms` decode window, `content`-only needle check, unified `VmRSS + DMA-BUF (T1+T2) + MemAvailable` (`>=1.5 GiB` soft floor).
- **Scaling Suite Verified (`P5-05`, `#155`, `bench_scaling/SCALING_REPORT.md`):** `23` curves (`1x -> 8x`, 9-trial median on idle Ryzen 9 7940HS): **all 7 core operating curves `PASS <= 8.45×`** (`B1a` `8.21×`, `B2a/b/c` `8.10/8.38/2.13×`, `B3a/b/c` `7.94/2.85/1.49×`, `B4a/b` `8.45/8.10×`, `B5a/b/c` `8.06/8.04/8.13×`, `B6a/b` `8.00/7.07×`, `B7b` `8.23×` @ 1M ctx). Caught **1 real `O(M·n)` / `O(n²)` bug**: `B6c_prefix_load_growM_miss` (`53.19×`, `p=1.91`) in `src/prefix_cache.c:458-463` (fix: ascending streaming SHA-256), plus `B7c` `9.59×` 1M-ctx QSA `qsort` -> `K=513` min-heap opportunity.
- **Harmony v1 Quant (`P4-02`, `#117`):** `W4_max` (`21.14 GB`) **PASS** `KLD=0.06774` (PPL `8.1490` vs `7.9848` BF16, Top-1 `90.48%`, Top-5 `99.41%`, `0` subnormals, DFlash2 `100.0%` greedy AL); `A_iq` (`16.61 GB`) `KLD=0.15994` (beats QNN `0.189`/IQ2_S `0.171`, above `0.12` target -> driving `P4-03` v2).
- **Major Hardware Bugs Caught & Sealed:** `NG-ISA-10` (WB-cached `MAP_FD` DCACHE coherency), **`NG-ISA-11`** (`vror`/dual-accum `vadd.qf32` after `v0=#0` + `0*0` emits `0x400000e9 -> 0x76800001 / 0x73000001`, fixed in all 6 `.S` kernels `#160`), **`NG-ISA-11b`** (`vmpy(v.hf, 1.0h)` FTZ on FP16 subnormals -> 0-ULP integer+Sterbenz decode `#160`), `NG-ODIR-DMABUF` (`EFAULT` on `O_DIRECT -> rpcmem`), `NG-FASTRPC-10S-WDOG` (10.0 s hard CDSP kill -> 4.0 s cooperative slice + half-open `LAYER_RANGE`), `W1_SIGN` polarity mismatch (`bit==1 <=> x>=0.0f`), `NG-HW-07` (`3.50 GiB` 32-bit VA cap superseded by 40-bit `desc_type=10` DMA), `NG-HW-16` (`POLL_QOS 10000 µs` rejected `0xe`).
- **Next Gate:** While phone reconnects, `@verifier` adds `NG-ISA-11` static detector to `tests/check_asm.py` & snapshots immutable `C1` (`6e46d388`), while `@dsp-kernels` builds Stage-4b CCC `arm1_hc`, `arm2_gdn`, `arm3_udma` `.so`s (`P5-06`). On reconnect, `@verifier` runs `kernel_id=10` + `C1` baseline and executes interleaved CCC (`P6-01`).

## Phases

| Phase | Title |
| --- | --- |
| P0 | Foundation, Toolchain & SM8850 Hardware Gate |
| P1 | Multi-SoC Research, Math Specs & C11 ABI |
| P2 | Baseline Weights, Packing, Goldens & Transfer |
| P3 | Core Bare-Metal Engine Vertical Slice (Stages 1–3b) |
| P4 | Hardware Co-Designed Quantization (Harmony v1 & v2) |
| P5 | Stage-4 High-Performance Engine & Scaling Suite |
| P6 | Live ABBA Verification, UI & Public HF Release |

## Items by level

| Level | Id | Title | Size | Hard | Needs | Files |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | P0-01 | Done: Docker toolchain gate, static assembly auditor & Python test harness | S | no | none | tests/check_asm.py, tests/prompts.json, tests/test_parity.py, tests/test_pack_and_tok.py, tests/run_phone_bench.ps1 |
| 1 | P0-02 | Done: Live SM8850 Phase-1 hardware gate (HMX, HVX, uDMA, VTCM, UFS 4.1) | L | yes | P0-01 | probe/build_probe.sh, probe/npu_probe.idl, probe/npu_probe_host.c, probe/npu_probe_skel.c, probe/hmx_extra.S, probe/hvx_bw.S, probe/sme_probe.c, probe/HW_GATE_REPORT.md |
| 1 | P1-01 | Done: Early Hexagon v81 & quantization online research baselines | M | no | P0-01 | docs/ONLINE_RESEARCH_2026.md, docs/PRIOR_WORK_DIAMOND_ASM.md, docs/HEXAGON_V81_QUANT_SURVEY.md |
| 2 | P0-03 | Done: Tier-2 Warm-RAM hybrid A/B & SoC NoC concurrency probe | M | yes | P0-02 | probe/tier2_hybrid_probe.c, probe/soc_noc_bench.c, probe/map_udma_probe.c |
| 2 | P1-02 | Done: Ground-truth Qwen4 math, HMX, pack specs & C11 ABI headers (v1.0) | XL | yes | P0-02, P1-01 | docs/QWEN4_MATH_SPEC.md, docs/HEXAGON_V81_HMX_NOTES.md, docs/PACK_FORMAT_SPEC.md, include/q4_format.h, include/q4_ipc.h |
| 3 | P1-03 | Done: Hyper-inference survey, living scorecard & NO-GO graveyard | M | no | P0-03, P1-02 | docs/HYPER_INFERENCE_RESEARCH_2026.md, docs/NO_GO_GRAVEYARD.md, docs/SCORECARD.md |
| 3 | P2-01 | Done: Download & SHA-256 verify IQ3_XXS, Dec-7 MTP, DFlash2 & BF16 Engram | M | no | P1-02 | tools/analyze_rco.py, tools/gguf_util.py, models/raw/ |
| 4 | P1-04 | Done: 7-survey cross-SoC deep research, Harmony v2 synthesis & HF template | L | yes | P1-03 | docs/research/HARMONY_V2_MASTER_SYNTHESIS.md, docs/research/APPLE_MLX_ANE_SURVEY_2026.md, docs/research/AMD_STRIX_XDNA2_SURVEY_2026.md, docs/research/MIXED_IC_UNIFIED_MEM_2026.md, docs/research/BARE_METAL_ASM_ENGINES_2026.md, docs/research/CO_DESIGNED_QUANT_FORMATS_2026.md, docs/research/QWEN4_ECOSYSTEM_PRS_2026.md, docs/research/ANDROID_OS_OPTIMIZATIONS_2026.md, docs/hf_release/LICENSE, docs/hf_release/NOTICE, docs/hf_release/README.md |
| 4 | P2-02 | Done: Lossless baseline packers (.q4rm, .q4e, .q4d, .q4t) with 0-bit-diff | L | yes | P2-01 | tools/pack_qwen4.c, tools/pack_engram.c, tools/pack_dflash2.py, tools/export_tokenizer.py, tools/ggml_ref.c, tools/ggml_ref.h, tools/ggml_iq_tables.h, models/packed/ |
| 5 | P2-03 | Done: Real-weight 77-file golden fixtures (tok1, seq4, MTP, DFlash2, rollback) | M | yes | P2-02 | tools/extract_golden.py, models/golden/ |
| 6 | P2-04 | Done: Format audit, USB-C baseline staging (57.49 GB) & P2 handoff gate | M | no | P1-04, P2-03 | tests/q4_format_verifier.py, tools/q4_recv.c, tools/build_q4_recv.sh, tools/wifi_fast_push.py |
| 7 | P3-01 | Done: Stage-1 DSP v81 engine, 40L trunk, MTP, DFlash2 & NG-ISA-10 fix | XL | yes | P2-04 | dsp/q4_dsp.idl, dsp/q4_dsp_main.c, dsp/q4_dsp_internal.h, dsp/q4_engine.c, dsp/q4_matmul.c, dsp/q4_dequant_ref.c, dsp/q4_iq_tables.c, dsp/q4_iq_tables.h, dsp/dma_engine.c, dsp/vtcm_mgr.c, dsp/deltanet_hmx.c, dsp/qsa_attn.c, dsp/moe_fused.c, dsp/spec_draft.c, dsp/build_dsp.sh |
| 7 | P3-02 | Done: Stage-1–3a ARM64 host runtime, Path-3 NEON & embedded Web UI | XL | yes | P2-04 | src/q4_runtime.h, src/cli_main.c, src/fastrpc_bridge.c, src/expert_cache.c, src/engram_ufs.c, src/engram_neon.S, src/tier2_neon.c, src/tokenizer.c, src/sampler.c, src/spec_decode.c, src/http_server.c, src/termux_launch.sh, src/build_host.sh, src/test_host_unit.c, web/index.html |
| 8 | P3-03 | Done: Stage-3b Hyperflare lossless upgrades (K8V4 spill, prefix cache, dedup) | L | yes | P3-01, P3-02 | src/kv_spill.c, src/prefix_cache.c, tests/stage1_frozen/ |
| 9 | P3-04 | Done: Legacy GGML HVX .S vectorization & first live 55.48B SM8850 bring-up | XL | yes | P3-03 | dsp/asm/hmx_gemm_v81.S, dsp/asm/hvx_dequant_iq.S, dsp/asm/hvx_elem_v81.S, tests/results/ |
| 10 | P4-01 | Done: FWHT-64 / TILE32 quant spec, ref codec, freq profile & DFlash2 pack | L | yes | P3-04 | hw_quant/SPEC_HVX_QUANT.md, hw_quant/hvx_quant_ref.h, hw_quant/test_hvx_codec.c |
| 11 | P4-02 | Done: Harmony v1 40L dual-V100 GPTQ packs (W4_max, A_iq, B_safe) & 4K BF16 eval | XL | yes | P4-01 | hw_quant/colab_quantize_qwen4_hvx.py, hw_quant/colab_eval_qwen4_hvx.py, hw_quant/ws1_run_harmony.py, hw_quant/out/ |
| 12 | P4-03 | Active [hw-quant]: Harmony Quant v2 (40K permissive calib, EB-H, QEP, CD2+globalH) | XL | yes | P4-02 | hw_quant/v2_math.py, hw_quant/ws1_run_harmony_v2.py, hw_quant/out_v2/ |
| 12 | P5-01 | Done: Live 40-bit v81 User-DMA (7.50 GiB) & FastRPC POLL_QOS probe | M | yes | P4-02 | probe/build_dma40_probe.sh, probe/dma40_qos_probe.idl, probe/dma40_qos_host.c, probe/dma40_qos_skel.c |
| 13 | P5-02 | Done: Stage-4 zero-ABI-break q4_ipc.h & canonical W1_SIGN polarity spec | S | no | P5-01 | include/q4_ipc.h, docs/PACK_FORMAT_SPEC.md, docs/HEXAGON_V81_HMX_NOTES.md |
| 13 | P5-07 | Harmony Quant v2 format verification, 4K BF16 gate & USB-C staging | M | no | P4-03 | hw_quant/out_v2/eval_report_v2.json, hw_quant/out_v2/SHA256SUMS.txt |
| 14 | P5-03 | Verifying [verifier]: Stage-4 DSP engine (40b uDMA, NG-ISA-11/11b fixed 6e46d388, K=32 0 fallbacks) | XL | yes | P5-02 | dsp/dma_engine.c, dsp/q4_engine.c, dsp/q4_matmul.c, dsp/q4_dsp_main.c, dsp/asm/hvx_dequant_iq.S, dsp/build/ |
| 14 | P5-05 | Done: Separate-tree O(n log n) 1x->8x scaling benchmark suite (23 curves, 7/7 core PASS, B6c O(n²) caught) | M | no | P5-02 | bench_scaling/ |
| 14 | P5-08 | Done: Sybil inference-optimisation-skill audit (MIT, 40/40 PRs/issues, CCC & ceiling spec) | S | no | P5-02 | docs/research/SYBIL_INFERENCE_OPT_SKILL_2026.md |
| 14 | P5-09 | Done: Sybil qwen4-35b-a3b-3090-usb clean-room case study (MIT, 85 exps) & Harmony map | S | no | P5-02 | docs/research/SYBIL_QWEN4_3090_USB_2026.md |
| 15 | P5-04 | Verifying [verifier]: Stage-4 Host runtime (dma40, POLL_QOS, SlackTier, MoE-CORE, DALI, B6/B8/B11, mtp-window) | XL | yes | P5-03 | src/expert_cache.c, src/fastrpc_bridge.c, src/cli_main.c, src/sampler.c, src/spec_decode.c, src/prefix_cache.c, src/http_server.c, src/test_host_unit.c, src/build/ |
| 15 | P5-06 | Active [dsp-kernels]: Stage-4b Sybil CCC DSP arms (Arm 1 hc, Arm 2 gdn+QSA heap, Arm 3 dense uDMA) | XL | yes | P5-03 | dsp/deltanet_hmx.c, dsp/qsa_attn.c, dsp/moe_fused.c, dsp/asm/hmx_gemm_v81.S, dsp/spec_draft.c |
| 15 | P5-10 | Done: Install patched MIT inference-optimisation skill (18 files, 7 PR fixes + SM8850 ceilings) | S | no | P5-08 | .agents/skills/inference-optimisation/ |
| 16 | P6-01 | Live SM8850 Stage-4 parity, rollback, NOP-perturb & dma40 ABBA/CCC benchmark | L | yes | P5-04, P5-05, P5-09, P5-10 | tests/results/stage4_abba.json, tests/results/stage4_parity.log, docs/SCORECARD.md |
| 17 | P6-02 | Four-preset E2E audit, Termux SSE server & live mobile Web UI screenshot | M | no | P6-01 | tests/verify_presets_and_server.py, tests/results/preset_matrix.log, tests/results/webui_mobile.png |
| 18 | P6-03 | Public MidhatN/Qwen4-35B-A3B-HexagonV81 Apache-2.0 HF release & hygiene gate | M | no | P5-07, P6-02 | docs/hf_release/README.md, docs/hf_release/SHA256SUMS.txt |

## Module sub-DAGs

| Parent | Id | Title | Needs | Files |
| --- | --- | --- | --- | --- |
| P0-01 | docker-sdk | Done: Verify WSL2 Docker Hexagon SDK 6.7.0.0, Tools 21.0.04 & NDK r29 | none | tests/run_phone_bench.ps1 |
| P0-01 | asm-auditor | Done: Build static ELF v81 & HVX hazard auditor (6/6 self-test) | docker-sdk | tests/check_asm.py |
| P0-01 | dequant-ref-py | Done: Implement 16 GGML Python dequantizers with 0-bit-diff checks | docker-sdk | tests/test_pack_and_tok.py |
| P0-01 | parity-harness | Done: Wire 27-prompt battery, parity check (4/4) & 9-stage bench dry-run | asm-auditor, dequant-ref-py | tests/prompts.json, tests/test_parity.py |
| P0-02 | pd-vtcm-clock | Done: Unsigned PD open, ARCH_VER=0x8081, 8 MiB VTCM & turbo DCVS locks | none | probe/build_probe.sh, probe/npu_probe.idl, probe/npu_probe_host.c, probe/npu_probe_skel.c |
| P0-02 | hmx-croton-tflops | Done: Measure HMX v81 FP16 deep GEMM (27.41T acc, K<=1024 wgt_ctrl) | pd-vtcm-clock | probe/hmx_extra.S |
| P0-02 | hvx-planar-vs-gather | Done: Benchmark vgather LUT (16.6–22.7 GB/s) vs planar W4/W3 (320/163 GB/s) | pd-vtcm-clock | probe/hvx_bw.S |
| P0-02 | udma-ddr-desc | Done: Verify solo uDMA srcbypass=1 (75.36 GB/s) & DDR descriptor rule | pd-vtcm-clock | probe/npu_probe_skel.c |
| P0-02 | ufs41-and-sme-nogo | Done: Measure UFS 4.1 QD8/QD16 O_DIRECT, Oryon SME NO-GO & write report | hmx-croton-tflops, hvx-planar-vs-gather, udma-ddr-desc | probe/sme_probe.c, probe/HW_GATE_REPORT.md |
| P0-03 | cpu-neon-ceng | Done: Lock CENG_bus MAX & measure Oryon CPU 6T NEON sdot (69.7–73.0 GB/s) | none | probe/tier2_hybrid_probe.c |
| P0-03 | adreno-dp4a-col | Done: Measure Adreno 840v2 DP4A-COL (59.1 GB/s) & convert_half4 trap | none | probe/soc_noc_bench.c |
| P0-03 | mmap-cost-check | Done: Measure 32-bit fastrpc_mmap/munmap swap latency (332 µs/2M NO-GO) | none | probe/map_udma_probe.c |
| P0-03 | path3-ab-verdict | Done: Run ABBA uDMA+CPU 6T (70.19 GB/s) vs Trio (68.26 GB/s NO-GO) | cpu-neon-ceng, adreno-dp4a-col, mmap-cost-check | probe/tier2_hybrid_probe.c |
| P1-01 | online-npu-scan | Done: Survey 2026 Qualcomm Hexagon v81, FastRPC & llama.cpp NPU papers | none | docs/ONLINE_RESEARCH_2026.md |
| P1-01 | diamond-asm-audit | Done: Analyze prior bare-metal VLIW/HMX assembly engine patterns | none | docs/PRIOR_WORK_DIAMOND_ASM.md |
| P1-01 | quant-format-scan | Done: Survey low-bit weight quantization & FWHT/GPTQ codecs for HVX | online-npu-scan | docs/HEXAGON_V81_QUANT_SURVEY.md |
| P1-02 | qwen4-math-spec | Done: Write exact 40L trunk, HC-4, PLE, GDN, QSA, MTP & DFlash2 math spec | none | docs/QWEN4_MATH_SPEC.md |
| P1-02 | hmx-v81-notes | Done: Verify 2KB croton layout & bias=mxmem2(R7) on libnative.a + silicon | none | docs/HEXAGON_V81_HMX_NOTES.md |
| P1-02 | pack-format-spec | Done: Define lossless v1.0 containers (Q4RM/Q4EN/Q4DF/Q4MT/Q4TK/Q4PR) | qwen4-math-spec, hmx-v81-notes | docs/PACK_FORMAT_SPEC.md |
| P1-02 | c11-abi-headers | Done: Author q4_format.h & q4_ipc.h; verify 0 warnings LP64 + ILP32 | pack-format-spec | include/q4_format.h, include/q4_ipc.h |
| P1-03 | hyper-inf-survey | Done: Survey KV spill, prefix anchor, Engram dedup & speculative batching | none | docs/HYPER_INFERENCE_RESEARCH_2026.md |
| P1-03 | nogo-registry | Done: Publish living NO-GO graveyard (NG-ISA/ARCH/QUANT/SYS/EVAL/HW) | none | docs/NO_GO_GRAVEYARD.md |
| P1-03 | scorecard-init | Done: Establish idle-HW ABBA scorecard & 5-layer safety-net checklist | hyper-inf-survey, nogo-registry | docs/SCORECARD.md |
| P1-04 | soc-surveys-batch1 | Done: Complete Apple MLX/ANE, AMD Strix XDNA2 & Mixed-IC unified mem surveys | none | docs/research/APPLE_MLX_ANE_SURVEY_2026.md, docs/research/AMD_STRIX_XDNA2_SURVEY_2026.md, docs/research/MIXED_IC_UNIFIED_MEM_2026.md |
| P1-04 | soc-surveys-batch2 | Done: Complete bare-metal ASM, co-designed quant, Qwen4 PRs & Android surveys | none | docs/research/BARE_METAL_ASM_ENGINES_2026.md, docs/research/CO_DESIGNED_QUANT_FORMATS_2026.md, docs/research/QWEN4_ECOSYSTEM_PRS_2026.md, docs/research/ANDROID_OS_OPTIMIZATIONS_2026.md |
| P1-04 | master-synthesis | Done: Synthesize 613 KB across 7 surveys (B1–B11 audit & license blocklist) | soc-surveys-batch1, soc-surveys-batch2 | docs/research/HARMONY_V2_MASTER_SYNTHESIS.md |
| P1-04 | hf-release-template | Done: Draft Apache-2.0 LICENSE, NOTICE & PyYAML-verified README (0 hygiene) | master-synthesis | docs/hf_release/LICENSE, docs/hf_release/NOTICE, docs/hf_release/README.md |
| P2-01 | rco-alloc-audit | Done: Parse ISTA-DASLab IQ3_XXS RCO tensor allocation & GGML quant types | none | tools/analyze_rco.py, tools/gguf_util.py |
| P2-01 | fetch-verify-sha | Done: Download & SHA-256 verify IQ3_XXS (15.54 GB), MTP (486.8 MB) & DFlash2 | rco-alloc-audit | models/raw/ |
| P2-01 | engram-bf16-check | Done: Confirm local 40.96 GB BF16 Engram GGUF bit-identical to HF header | rco-alloc-audit | models/raw/ |
| P2-02 | ggml-ref-c | Done: Build C reference GGML dequant library matching Strata bit-for-bit | none | tools/ggml_ref.c, tools/ggml_ref.h, tools/ggml_iq_tables.h |
| P2-02 | pack-qwen4-rm | Done: Pack qwen4_iq3xxs.q4rm (15.53 GB, 0 B pad, 0-bit-diff) + blk.40 MTP | ggml-ref-c | tools/pack_qwen4.c, models/packed/ |
| P2-02 | pack-engram-q4e | Done: Pack engram_bf16.q4e (40.96 GB, data_offset=4096, 4096 rows exact) | none | tools/pack_engram.c, models/packed/ |
| P2-02 | pack-dflash2-tok | Done: Pack dflash2_{q8,q4}.q4d & tokenizer.q4t (5.81 MB, 28/28 exact) | none | tools/pack_dflash2.py, tools/export_tokenizer.py, models/packed/ |
| P2-03 | golden-trunk-tok1 | Done: Extract tok1 (top1=2614) & seq4 (top1=198) layer-by-layer FP32 goldens | none | tools/extract_golden.py, models/golden/ |
| P2-03 | golden-mtp-df2 | Done: Extract Dec-7 blk.40 MTP (top1=12) & DFlash2 draft token goldens | golden-trunk-tok1 | models/golden/ |
| P2-03 | golden-rollback | Done: Generate DeltaNet/conv1d state checkpoint & rollback golden fixtures | golden-mtp-df2 | models/golden/ |
| P2-04 | format-verifier | Done: Validate all v1.0 container headers, alignment & checksums | none | tests/q4_format_verifier.py |
| P2-04 | fast-recv-tool | Done: Build ARM64 TCP receiver & USB-C port-forward push (39.0 MB/s) | none | tools/q4_recv.c, tools/build_q4_recv.sh, tools/wifi_fast_push.py |
| P2-04 | stage-baseline-57g | Done: Transfer & SHA-256 verify 57.49 GB baseline packs on NX809J UFS | format-verifier, fast-recv-tool | tests/q4_format_verifier.py |
| P3-01 | dsp-idl-ring | Done: Implement FastRPC IDL, ring consumer, VTCM mgr & NG-ISA-10 DCACHE fix | none | dsp/q4_dsp.idl, dsp/q4_dsp_main.c, dsp/q4_dsp_internal.h, dsp/vtcm_mgr.c, dsp/dma_engine.c |
| P3-01 | dsp-dequant-matmul | Done: Implement scalar/ref IQ & K-quant dequant tables and matmul dispatch | dsp-idl-ring | dsp/q4_dequant_ref.c, dsp/q4_iq_tables.c, dsp/q4_iq_tables.h, dsp/q4_matmul.c |
| P3-01 | dsp-trunk-layers | Done: Wire 40L trunk (HC-4, L1 PLE, 30L GDN, 10L QSA, MoE top-8+shared) | dsp-dequant-matmul | dsp/q4_engine.c, dsp/deltanet_hmx.c, dsp/qsa_attn.c, dsp/moe_fused.c |
| P3-01 | dsp-spec-freeze | Done: Add blk.40 MTP & DFlash2 draft/rollback; freeze 0-DT_NEEDED .so | dsp-trunk-layers | dsp/spec_draft.c, dsp/build_dsp.sh |
| P3-02 | host-bridge-cache | Done: Implement FastRPC bridge, multi-fd pool & Tier-1/2 expert cache | none | src/q4_runtime.h, src/fastrpc_bridge.c, src/expert_cache.c |
| P3-02 | host-engram-neon | Done: Implement UFS O_DIRECT Engram reader & Path-3 6T NEON sdot worker | host-bridge-cache | src/engram_ufs.c, src/engram_neon.S, src/tier2_neon.c |
| P3-02 | host-tok-spec-cli | Done: Implement BPE tokenizer, sampler, MTP/DFlash2 loop & CLI driver | host-engram-neon | src/tokenizer.c, src/sampler.c, src/spec_decode.c, src/cli_main.c |
| P3-02 | host-webui-unit | Done: Embed 44.9 KB offline dark mobile Web UI, SSE server & 113/113 tests | host-tok-spec-cli | src/http_server.c, src/termux_launch.sh, src/build_host.sh, src/test_host_unit.c, web/index.html |
| P3-03 | kv-spill-k8v4 | Done: Implement 64-tok 51.2 KB K8V4_G64 KV spill (pos=1,048,575 exact) | none | src/kv_spill.c |
| P3-03 | prefix-cache-anchor | Done: Add pre-think anchor prefix cache (.q4pc) & Tandem idle DCVS_v3 | none | src/prefix_cache.c |
| P3-03 | hyperflare-verify | Done: Freeze Stage-1 rollback tag & pass 152/152 Stage-3b host tests | kv-spill-k8v4, prefix-cache-anchor | tests/stage1_frozen/ |
| P3-04 | legacy-hvx-asm | Done: Vectorize 11 legacy GGML HVX/HMX .S kernels (0 spills, ELF 0x81) | none | dsp/asm/hmx_gemm_v81.S, dsp/asm/hvx_dequant_iq.S, dsp/asm/hvx_elem_v81.S |
| P3-04 | live-bug-fixes | Done: Fix NG-ODIR-DMABUF bounce buf & NG-FASTRPC-10S-WDOG 4.0 s slice | legacy-hvx-asm | tests/results/ |
| P3-04 | live-55b-bringup | Done: Pass live cos=1.000000000 (KL=1.830e-09) & 16-tok decode baselines | live-bug-fixes | tests/results/ |
| P4-01 | hvx-quant-spec | Done: Define FWHT-64 mid-riser HVX_*_G64 & TILE32 codec contract | none | hw_quant/SPEC_HVX_QUANT.md |
| P4-01 | hvx-ref-codec | Done: Build C reference header & codec parity unit tests | hvx-quant-spec | hw_quant/hvx_quant_ref.h, hw_quant/test_hvx_codec.c |
| P4-01 | freq-profile-df2 | Done: Build expert_freq_40x256.q4p & stage dflash2_hvx_w4q8.q4d (275.7 MB) | hvx-ref-codec | hw_quant/SPEC_HVX_QUANT.md |
| P4-02 | gptq-pipeline-v1 | Done: Implement dual-V100 40L GPTQ + dense globalH refit scripts | none | hw_quant/colab_quantize_qwen4_hvx.py, hw_quant/ws1_run_harmony.py |
| P4-02 | emit-v1-packs | Done: Emit W4_max (21.14 GB), A_iq (16.61 GB), B_safe (13.66 GB) & sidecars | gptq-pipeline-v1 | hw_quant/out/ |
| P4-02 | eval-v1-4k-bf16 | Done: Run 4,096-tok BF16 eval (W4_max KLD=0.06774 PASS, A_iq 0.15994) | emit-v1-packs | hw_quant/colab_eval_qwen4_hvx.py, hw_quant/out/ |
| P4-02 | stage-verify-v1 | Done: Verify W4_max (cos=0.999896) & A_iq (cos=0.9950) live; catch W1_SIGN | eval-v1-4k-bf16 | hw_quant/out/ |
| P4-03 | calib-corpus-40k | Done: Assemble zero-NC permissive 40,960-tok 16-language calib corpus | none | hw_quant/v2_math.py |
| P4-03 | pilot-3layer-ablation | Done: Run 3-layer pilot (keep EB-H, QEP, CD2+globalH; drop MagR & B_safe) | calib-corpus-40k | hw_quant/v2_math.py, hw_quant/ws1_run_harmony_v2.py |
| P4-03 | stream-40l-v2 | Active [hw-quant]: Stream 40L W4_max_v2 & A_iq_v2 experts on workstation (10/80 .q4exp) | pilot-3layer-ablation | hw_quant/ws1_run_harmony_v2.py, hw_quant/out_v2/ |
| P4-03 | assemble-eval-v2 | Assemble W4_max_v2 & A_iq_v2 .q4rm packs and run 4,096-tok BF16 eval | stream-40l-v2 | hw_quant/out_v2/ |
| P5-01 | dma40-probe-build | Done: Build 40-bit FASTRPC_MAP_FD_EXTENDED & desc_type=10 probe | none | probe/build_dma40_probe.sh, probe/dma40_qos_probe.idl, probe/dma40_qos_host.c, probe/dma40_qos_skel.c |
| P5-01 | va40-75g-verify | Done: Verify 15x512M=7.50 GiB 40b VA & mixed 2.0G 32b + 5.5G 40b | dma40-probe-build | probe/dma40_qos_host.c |
| P5-01 | bw-qos-sweep | Done: Measure 62.46 GB/s type-10 uDMA & POLL_QOS 1000 µs (56.0 µs, -40%) | va40-75g-verify | probe/dma40_qos_skel.c |
| P5-02 | w1-sign-polarity | Done: Lock canonical W1_SIGN polarity (bit==1 <=> x>=0.0f) & draft K>=2048 | none | docs/PACK_FORMAT_SPEC.md |
| P5-02 | ipc-ext-va40 | Done: Add EXT_VA40, half-open LAYER_RANGE, fastrpc_qos & fallback counters | none | include/q4_ipc.h, docs/HEXAGON_V81_HMX_NOTES.md |
| P5-02 | dual-c11-audit | Done: Verify 0 warnings & 0 ABI break on ARM64 LP64 + Hexagon v81 ILP32 | w1-sign-polarity, ipc-ext-va40 | include/q4_ipc.h |
| P5-03 | udma-type10-dsp | Done: Add 40b desc_type=10 uDMA (WRITEBACK\|READ + fallback & release:at) | none | dsp/dma_engine.c, dsp/q4_dsp_main.c |
| P5-03 | fused-tile32-asm | Done: Implement fused full-row TILE32 .S (row_T32_W4 2310->612 pcyc, 3.77x) | none | dsp/q4_matmul.c, dsp/asm/hvx_dequant_iq.S |
| P5-03 | layer-range-canon | Done: Wire half-open LAYER_RANGE, W1_SIGN pol=1, B3/B4 & canon y_routed | udma-type10-dsp, fused-tile32-asm | dsp/q4_engine.c |
| P5-03 | dsp-static-sim-pass | Done: Build 833db490 .so; pass check_asm 222 funcs, 0 spills, 6/6 release:at | layer-range-canon | dsp/build/ |
| P5-03 | fix-tile32-0x73000001 | Done: Fix NG-ISA-11/11b across 6 .S kernels, add kernel_id=10 & K=32 0 fallbacks | dsp-static-sim-pass | dsp/asm/hvx_dequant_iq.S, dsp/q4_matmul.c, dsp/build/ |
| P5-03 | dsp-live-verify | Verifying [verifier]: Run kernel_id=10 & W4_max/A_iq/IQ3_XXS live with 6e46d388 | fix-tile32-0x73000001 | dsp/build/ |
| P5-04 | ecache-reserve-dali | Done: Add per-class T1 reserve (ENOSPC), MoE-CORE weighting & DALI skip | none | src/expert_cache.c |
| P5-04 | bridge-dma40-qos | Done: Wire --tier2-mode dma40, POLL_QOS, SlackTier [0,1)+[1,8) & -v prof | ecache-reserve-dali | src/fastrpc_bridge.c |
| P5-04 | cli-spec-prefix | Done: Fix non-zero exit codes, HeteroSpec, B6 stop clamp, B8 & B11 PRNG | bridge-dma40-qos | src/cli_main.c, src/sampler.c, src/spec_decode.c, src/prefix_cache.c, src/http_server.c |
| P5-04 | host-relink-186 | Done: Relink vs #142 e803f9e2; pass 186/186 unit, cos=1.0 & slice byte-exact | cli-spec-prefix | src/test_host_unit.c, src/build/ |
| P5-04 | host-live-verify | Verifying [verifier]: Push q4-npu (de696b99) & validate live SM8850 flags | host-relink-186 | src/build/ |
| P5-05 | scaling-scaffold | Done: Create standalone bench_scaling/ runner, --wrap heap profiler & 9-trial timer | none | bench_scaling/ |
| P5-05 | scaling-tok-engram | Done: Benchmark BPE tok (8.21x), Engram hash+dedup (8.10/8.38x) & prefix (B6c 53.19x bug) | scaling-scaffold | bench_scaling/ |
| P5-05 | scaling-cache-kv | Done: Benchmark SLRU cache (7.94x), 1M KV spill (8.45/8.10x) & 1M QSA top-k (8.23x) | scaling-scaffold | bench_scaling/ |
| P5-05 | scaling-fwht-gate | Done: Benchmark FWHT-64/TILE32 (8.04–8.13x) & emit results.json + SCALING_REPORT.md | scaling-tok-engram, scaling-cache-kv | bench_scaling/ |
| P5-06 | snapshot-c1-arm1-hc | Active [dsp-kernels]: Preserve C1 (6e46d388) & build Arm 1 hc (8T expf, ng_x=4, 8T q8 quant) | none | dsp/asm/hmx_gemm_v81.S |
| P5-06 | arm2-gdn-qsa-heap | Build Arm 2: HVX 1-pass GDN S update (s_tile) & QSA B7c K=513 min-heap | snapshot-c1-arm1-hc | dsp/deltanet_hmx.c, dsp/qsa_attn.c |
| P5-06 | arm3-dense-udma | Build Arm 3: uDMA srcbypass=1 VTCM ping-pong for dense projs & lm_head | arm2-gdn-qsa-heap | dsp/moe_fused.c |
| P5-06 | future-dmtp-zmlx | Waiting: Future Stage-4c ideas (WY Deep-HMX GDN, ZMLX, 516B LUT, DMTP) | arm3-dense-udma | dsp/spec_draft.c |
| P5-07 | verify-v2-headers | Verify W4_max_v2 & A_iq_v2 container integrity & KLD gate vs BF16 | none | hw_quant/out_v2/eval_report_v2.json |
| P5-07 | stage-v2-usbc | Transfer v2 packs to NX809J over USB-C & record SHA256SUMS.txt | verify-v2-headers | hw_quant/out_v2/SHA256SUMS.txt |
| P5-08 | sybil-skill-repo | Done: Inspect MIT LICENSE, SKILL.md, references/ & scripts/ (17/17 files) | none | docs/research/SYBIL_INFERENCE_OPT_SKILL_2026.md |
| P5-08 | sybil-prs-issues | Done: Paginate & read 34/34 PRs, 6/6 issues & 7 comments (7 surgical fixes) | sybil-skill-repo | docs/research/SYBIL_INFERENCE_OPT_SKILL_2026.md |
| P5-08 | harmony-ccc-ceiling-spec | Done: Emit SM8850 CCC protocol, ceiling.py formula & 18-line swarm rule | sybil-prs-issues | docs/research/SYBIL_INFERENCE_OPT_SKILL_2026.md |
| P5-09 | usb3090-repo-license | Done: Inspect 361 tree entries & confirm MIT LICENSE w/ attribution footer | none | docs/research/SYBIL_QWEN4_3090_USB_2026.md |
| P5-09 | usb3090-hillclimb-log | Done: Extract all 85 hill-climb exps, 86 ledger rows & PR #658 proof | usb3090-repo-license | docs/research/SYBIL_QWEN4_3090_USB_2026.md |
| P5-09 | usb3090-harmony-map | Done: Map 17 findings onto SM8850 (5 ADOPT, 5 CCC, 5 DONE, 2 SKIP) | usb3090-hillclimb-log | docs/research/SYBIL_QWEN4_3090_USB_2026.md |
| P5-10 | mirror-mit-skill | Done: Mirror MIT skill (18 files, LF) & apply all 7 PR fixes into workspace | none | .agents/skills/inference-optimisation/ |
| P5-10 | smoke-ceiling-bench | Done: Smoke-test ceiling.py on SM8850 w4max/aiq/b390 & py_compile bench/aa.py | mirror-mit-skill | .agents/skills/inference-optimisation/ |
| P6-01 | live-parity-gate | Run live tok1/seq4 parity, rollback_exact=true & --nop-perturb-check | none | tests/results/stage4_parity.log |
| P6-01 | live-abba-dma40 | Run idle-HW ABBA: dma40 vs hybrid-cpu vs copy (W4_max, A_iq, IQ3_XXS) | live-parity-gate | tests/results/stage4_abba.json |
| P6-01 | ctx-needle-sweep | Run ctx 128..4096 prefill, needle COBALT-FALCON-7492 & T2 RAM sweep | live-abba-dma40 | tests/results/stage4_abba.json |
| P6-01 | scorecard-sync | Record measured Stage-4 ABBA numbers & 5-layer safety check in SCORECARD | ctx-needle-sweep | docs/SCORECARD.md |
| P6-02 | preset-matrix-e2e | Run 4 official presets (off/mtp/dflash2/auto, think off/low/high/xhigh) | none | tests/verify_presets_and_server.py, tests/results/preset_matrix.log |
| P6-02 | termux-sse-audit | Verify Termux launcher & http://127.0.0.1:8080 streaming SSE endpoints | preset-matrix-e2e | tests/results/preset_matrix.log |
| P6-02 | webui-screenshot | Capture & inspect live mobile Web UI screenshot on NX809J | termux-sse-audit | tests/results/webui_mobile.png |
| P6-03 | hf-card-sync | Sync final eval_report.json, live ABBA tok/s & checksums into README.md | none | docs/hf_release/README.md, docs/hf_release/SHA256SUMS.txt |
| P6-03 | hygiene-license-gate | Run zero-leak hygiene scanner (0 local paths/IPs/prose) & Apache-2.0 check | hf-card-sync | docs/hf_release/README.md |
| P6-03 | hf-repo-upload | Publish verified packs & docs to MidhatN/Qwen4-35B-A3B-HexagonV81 | hygiene-license-gate | docs/hf_release/SHA256SUMS.txt |

## Completion log

### P0-01 — 2026-12-08T09:08Z
- Verified WSL2 Docker `ghcr.io/snapdragon-toolchain/arm64-android:v0.8` (Hexagon SDK `6.7.0.0`, Tools `21.0.04`, Android NDK r29) and initialized workspace tooling (`#14`).
- `tests/check_asm.py`: `6/6` self-test PASS (ELF `0x81`, hw-loop, zero spills, zero `-mhvx-ieee-fp`, zero `qf32` branch PHIs, single-`vmem`, solo `vextract`).
- `tests/test_pack_and_tok.py`: 16 Python GGML dequantizers `0`-bit-diff; 27-prompt tokenizer test PASS; `tests/test_parity.py`: `4/4` PASS; `tests/run_phone_bench.ps1`: 9-stage dry-run PASS.
- `1x -> 8x` scaling: pending `P5-05` (`bench_scaling/`).

### P0-02 — 2026-12-08T09:40Z
- Executed live Phase-1 hardware gate on SM8850 (`NX809J`, `25.0 °C`, `9.03–9.15 GiB` idle `MemAvailable`, `#25`, `probe/HW_GATE_REPORT.md`).
- Verified Unsigned PD open (`rc=0x0`), `ARCH_VER=0x8081`, `12` HW threads, `8×128B` HVX, `8.00 MiB` contiguous VTCM, `2,112 MHz` core / `1,785 MHz` HMX clocks.
- Measured HMX v81 FP16 `:deep` **`27.41 TFLOPS`** acc (`26.97T` chained `K=2048`; caught `wgt_ctrl` 16-bit max `K=1024`), solo `uDMA srcbypass=1` **`75.36 GB/s`** (`512/512` exact), planar `W4_G64->i8` `320.0 GB/s` / `W3->i8` `163.1 GB/s` vs `vgather` `16.6–22.7 GB/s`, UFS 4.1 `O_DIRECT` QD16 `4 KiB` `528.9 MB/s` (`0.12 ms`/16 Engram rows) and QD8 `1.18 MiB` `3,551.4 MB/s` (`341 µs`/exp).
- Caught/logged NO-GOs: Oryon SME `0.34 TFLOPS` (`80×` slower than HMX), `dspqueue=ERR 0xe`, `3.50 GiB` 32-bit DSP VA cap (`NG-HW-07`, later superseded by `P5-01` 40-bit DMA), DDR-resident uDMA descriptor rule, `qurt_hvx_lock(128B)` requirement.
- `1x -> 8x` scaling: pending `P5-05` (`bench_scaling/`).

### P0-03 — 2026-12-08T11:11Z
- Completed Tier-2 Warm-RAM (`~5.0 GiB`) hybrid offloading ABBA matrix on real `qwen4_iq3xxs.q4rm` entropy (`#51`, `#62`, `vbad=0`, `cos=0.999901`).
- Measured `CENG_bus MAX` lifting CPU `6T [2..7]` NEON `sdot` to `69.72–72.98 GB/s` (`8T` spin collapsed to `31.8 GB/s`), Adreno `840v2` `DP4A-COL` `59.07 GB/s` (caught `convert_half4` trap at `3.69–4.06 GB/s` & `100.6 µs` OpenCL RTT), 32-bit `fastrpc_mmap/munmap` `331.9 µs`/`2M` (`5.9 ms`/`512M` NO-GO).
- Selected Path-3 concurrent `uDMA + CPU 6T` (`70.19 GB/s`, `1×` DRAM, MoE `14.16 -> 7.73–8.22 ms`, `1.72–1.83×` vs Path-1 copy); logged Trio (`68.26 GB/s`) NO-GO.
- `1x -> 8x` scaling: pending `P5-05` (`bench_scaling/`).

### P1-01 — 2026-12-08T09:28Z
- Completed initial Hexagon v81, FastRPC, bare-metal VLIW/HMX assembly, and HVX-friendly quantization surveys (`#20`, `#21`: `docs/ONLINE_RESEARCH_2026.md`, `docs/PRIOR_WORK_DIAMOND_ASM.md`, `docs/HEXAGON_V81_QUANT_SURVEY.md`).
- Documented key toolchain constraints (`+hmx`, `hexagon-llvm-objdump`, `libnative.a` functional simulation) and FWHT/planar quantization rationale before authoring code.
- `1x -> 8x` scaling: N/A (research documents).

### P1-02 — 2026-12-08T09:46Z
- Delivered ground-truth specs (`QWEN4_MATH_SPEC.md`, `HEXAGON_V81_HMX_NOTES.md`, `PACK_FORMAT_SPEC.md`) and strict C11 shared ABI headers (`include/q4_format.h`, `include/q4_ipc.h`) (`#22`, `#24`, `#31`).
- Captured 20 subtle Qwen4 gotchas (4-stream HC, L1 Engram `dilation=3 k=4 state_len=9` + signed-sqrt gate, `sigmoid(z)` GDN gate, `R=4` QSA indexer, Dec-7 `blk.40` MTP flat 8192 `hnorm`, DFlash2 `block-input` taps `[20,24,28,32,36]` + post-`lm_head` top-16 selector).
- Verified `bias=mxmem2(R7)` (`0x00003C00` identity, `R6=2`) on `libnative.a` and SM8850 silicon; compiled both headers with `0` warnings under `-std=c11 -Wall -Wextra -Werror -pedantic` on ARM64 LP64 and Hexagon v81 ILP32 (`ALL_V3_C11_PASS`).
- Fixed header bugs caught during build & peer review (`#28`/`#31`): premature `*/` comment, `q4_dflash2_header_t` `4088 -> 4096 B`, duplicate `W1_SIGN` switch case, `df.tensor_dir_off` alignment, and comment-only tensor dims (`hc_*_up`, `ple_key/value`, `nextn.eh_proj`).
- `1x -> 8x` scaling: N/A (specifications & C11 headers).

### P1-03 — 2026-12-08T11:30Z
- Published `docs/HYPER_INFERENCE_RESEARCH_2026.md`, `docs/NO_GO_GRAVEYARD.md`, and `docs/SCORECARD.md` (`#72`, updated `#74`, `#93`, `#106`).
- Audited `q4_ipc_ring_t` (`52,096 B`) confirming `0` overlap across all 128 B hot cachelines and documented `q4_exp_slot_t` `FLUSH_INVALIDATE` contract (`#74`).
- Logged `NG-ISA-01..10`, `NG-ARCH-01..03`, `NG-QUANT-01..06`, `NG-SYS-01..04`, `NG-EVAL-01`, `NG-HW-01..16`, `NG-ODIR-DMABUF`, and `NG-FASTRPC-10S-WDOG`.
- `1x -> 8x` scaling: N/A (research & living registries).

### P1-04 — 2026-12-08T13:20Z
- Completed 7 parallel cross-SoC deep-research surveys (`613 KB` total, `#109`–`#115`) covering Apple MLX/ANE, AMD Strix XDNA2, Mixed-IC unified memory, bare-metal ASM engines, co-designed quant formats, Qwen4 ecosystem PRs, and Android OS optimizations.
- Synthesized `docs/research/HARMONY_V2_MASTER_SYNTHESIS.md` (`28,197 B`, `#120`) with `B1–B11` corrective audit and license blocklist (zero GPL/NC taint).
- Published Apache-2.0 public release template (`docs/hf_release/{LICENSE, NOTICE, README.md}`, `#85`): PyYAML PASS, CLI flags verified against `src/cli_main.c`, `TOTAL_HYGIENE_HITS=0`.
- `1x -> 8x` scaling: N/A (research & release template).

### P2-01 — 2026-12-08T09:20Z
- Parsed ISTA-DASLab `IQ3_XXS.rco-allocation.txt` tensor mapping and downloaded/SHA-256 verified `IQ3_XXS` (`15.54 GB`), Dec-7 `blk.40` MTP (`486.8 MB`), and `RadixArk/Qwen4-35B-A3B-Dflash2` (`790.3 MB`).
- Verified local `40.96 GB` BF16 Engram GGUF matches upstream Hugging Face header bit-for-bit.
- `1x -> 8x` scaling: N/A (source weight acquisition).

### P2-02 — 2026-12-08T09:26Z
- Repacked all baseline artifacts losslessly to v1.0 containers (`#18` + `q4_format.h` resync): `qwen4_iq3xxs.q4rm` (`15.53 GB`, `0 B` expert pad, `max_abs_diff=0.0`), `engram_bf16.q4e` (`40.96 GB`, `data_offset=4096`, `4,096` rows bit-exact), `dflash2_q8.q4d` (`420.2 MB`, `cos=0.999925`, `7/7` tok match), `dflash2_q4.q4d` (`222.7 MB`, `cos=0.982032`), and `tokenizer.q4t` (`5.81 MB`, `28/28` exact).
- `1x -> 8x` scaling: pending `P5-05` (`bench_scaling/`).

### P2-03 — 2026-12-08T10:15Z
- Extracted `77` real-weight golden fixture files (`~25 MiB` in `models/golden/`) covering `tok1` (`top1=2614`), `seq4` (`top1=198`), Dec-7 `blk.40` MTP (`top1=12`), `DFlash2` draft outputs, and DeltaNet/conv1d state checkpoint/rollback references.
- `1x -> 8x` scaling: N/A (static golden fixtures).

### P2-04 — 2026-12-08T10:40Z
- Verified all baseline container headers, 128 B HVX / 4 KiB `O_DIRECT` alignments, and checksums with `tests/q4_format_verifier.py`.
- Built ARM64 TCP receiver (`tools/q4_recv.c`) achieving `39.0 MB/s` over USB-C `--mode forward` (`#52`, vs `5.16 MB/s` Wi-Fi ADB) and staged `57.49 GB` baseline packs onto `NX809J` UFS 4.1.
- `1x -> 8x` scaling: N/A (format validation & file transfer).

### P3-01 — 2026-12-08T11:55Z
- Built and froze Stage-1 bare-metal Hexagon v81 DSP engine (`libq4_dsp_skel.so` `ab97d40f...`, `0 DT_NEEDED`, `0` inner-loop stack spills, `#76`, `#81`).
- Implemented full 40-layer Qwen4 trunk (HC-4, L1 PLE, 30L GDN, 10L QSA, 256-expert top-8 MoE + shared expert), Dec-7 `blk.40` MTP, DFlash2 draft/rollback, and `NG-ISA-10` DCACHE coherency fix for WB-cached `FASTRPC_MAP_FD`.
- `1x -> 8x` scaling: pending `P5-05` (`bench_scaling/`).

### P3-02 — 2026-12-08T11:51Z
- Built and froze Stage-1–3a ARM64 host runtime (`e1ef22b6...` in `tests/stage1_frozen/`, `#70`, `#78`) with multi-fd RPCMEM pool, UFS `O_DIRECT` Engram reader, Path-3 `6T [2..7]` NEON `vdotq_s32` worker (`src/tier2_neon.c`), and embedded `44.9 KB` offline dark mobile Web UI (`web/index.html`).
- Passed `113/113` host unit tests and real-weight offline golden check (`logits_sha256=7956280f...`).
- `1x -> 8x` scaling: pending `P5-05` (`bench_scaling/`).

### P3-03 — 2026-12-08T12:21Z
- Delivered Stage-3b Hyperflare lossless upgrades (`#83`, `#84`, `#86`, `#89`): Engram batch dedup + `--engram-cache-mb`, 64-tok `51.2 KB` `K8V4_G64` KV spill (`pos=1,048,575` exact), `Tandem` idle `DCVS_v3`, `prefix_cache.c` with pre-`<think>` anchor, bounded `--prefetch-experts`, and wave-partitional prefill.
- Passed `152/152` host unit tests with frozen Stage-1 rollback tag preserved.
- `1x -> 8x` scaling: pending `P5-05` (`bench_scaling/`).

### P3-04 — 2026-12-08T14:15Z
- Vectorized 100% of legacy GGML kernels (11 HVX/HMX `.S` kernels, `#123`) and completed first live `55.48B` end-to-end SM8850 bring-up (`#91`, `#94`, `#97`, `#104`, `#129`, `#136`, `#139`).
- Caught and resolved live silicon bugs: `NG-ODIR-DMABUF` (`EFAULT` on `O_DIRECT -> rpcmem`, switched Tier-2 to `posix_memalign` + bounce buffer) and `NG-FASTRPC-10S-WDOG` (10.0 s hard CDSP kill -> 4.0 s cooperative slice).
- Achieved **`cos=1.000000000`, `KL=1.830e-09`** live on silicon; Path-3 `1.60×` faster than copy (`6.136 s` vs `9.836 s` `seq4`); initial 16-tok decode baselines `IQ3_XXS 0.58 t/s`, `W4_max 0.87–1.02 t/s`, `A_iq 1.05 t/s` (exposing un-fused matmul gap driving Stage-4 `P5-03`).
- `1x -> 8x` scaling: pending `P5-05` (`bench_scaling/`).

### P4-01 — 2026-12-08T11:10Z
- Authored `FWHT-64` + mid-riser `HVX_*_G64` & `TILE32` codec spec (`hw_quant/SPEC_HVX_QUANT.md`), C reference header (`hw_quant/hvx_quant_ref.h`), and codec test suite (`hw_quant/test_hvx_codec.c`).
- Generated calibrated `expert_freq_40x256.q4p` (`123,136 B`, Unsloth `121.9M` activations) and staged `dflash2_hvx_w4q8.q4d` (`275,714,048 B`, `426ebd61...`, `#62`).
- `1x -> 8x` scaling: pending `P5-05` (`bench_scaling/`).

### P4-02 — 2026-12-08T13:16Z
- Completed Harmony v1 40-layer dual-V100 GPTQ + dense `globalH` refit and full `4,096`-tok BF16 evaluation (`#117`, `#124`, `#129`, `#139`):
  - **`W4_max`** (`21.14 GB`, `aee4c8df...`): **PASS** `KLD=0.06774`, PPL `8.1490` vs `7.9848`, Top-1 `90.48%`, Top-5 `99.41%`, sure-flip `0.35%`, `0` subnormal scales, DFlash2 `100.0%` greedy AL; live SM8850 `cos=0.999896`.
  - **`A_iq`** (`16.61 GB`, `507a7fd9...`): `KLD=0.15994` (beats QNN `0.189` / `IQ2_S 0.171`, misses `<=0.12` gate -> motivated `P4-03` v2); live SM8850 `cos=0.9950`.
  - **`B_safe`** (`13.66 GB`, `5cf64c5f...`): `KLD=0.29768` (speed comparison only); plus `kv_v_center.f32` (`20,480 B`) and 3 sidecars.
- Caught `W1_SIGN` polarity mismatch during verification (resolved canonically in `P5-02`).
- `1x -> 8x` scaling: N/A (offline GPU quantization).

### P5-01 — 2026-12-08T13:35Z
- Executed live `dma40_qos_probe` on SM8850 (`30.0 °C`, `MemAvail=9.20 GiB`, `#127`, `#129`, `#132`, `RC=0`).
- Verified **`15×512 MiB = 7.50 GiB`** simultaneous 40-bit VA (`0x0100000000..0x02c0000000`, `sid=13`, mixed `2.0G 32b + 5.5G 40b`), **`62.46 GB/s`** sustained `desc_type=10` `srcbypass=1 dmlink-chain` (`32b ctrl 71.39 GB/s`), `225.7 µs` `512M` dynamic map/unmap (`26×` faster than 32-bit `5,941 µs`), `2×` concurrent Unsigned PD (`&_session=1`), and **`RPC_POLL_QOS(1000 µs)` `93.7 -> 56.0 µs` (`-40%` RTT; `10000 µs` rejected `0xe` -> `NG-HW-16`)**.
- Superseded `NG-HW-07` (`3.50 GiB` 32-bit VA cap) and discovered `fastrpc_mem_request=NULL` (`fastrpc_mmap` with `FASTRPC_MAP_FD_EXTENDED=17`/`18` required).
- `1x -> 8x` scaling: pending `P5-05` (`bench_scaling/`).

### P5-02 — 2026-12-08T14:00Z
- Locked canonical `W1_SIGN` polarity (`bit==1 <=> x>=0.0f`, `bitorder="little"`) and draft-only `K>=2048` policy in `docs/PACK_FORMAT_SPEC.md` (`#126`).
- Landed Stage-4 zero-ABI-break `include/q4_ipc.h` extensions (`#135`): `Q4_RGN_FLAG_EXT_VA40=(1u<<4)`, `q4_va_is_ext40()`, `Q4_STEP_FLAG_LAYER_RANGE=(1u<<17)` with half-open `[start_layer, end_layer)`, `ring.fastrpc_qos_{mode,us}` (`DEF_US=1000, MAX_US=5000`), and `q4_prof_t.{scalar_fallbacks,tile32_scalar_fallbacks}`.
- Pre-checked `dsp/q4_dsp_main.c:932-933` reserved field rename and verified `0` warnings under `-std=c11 -Wall -Wextra -Werror -pedantic` (`ARM64_LP64_C11_PASS`, `HEXAGON_V81_ILP32_C11_PASS`).
- `1x -> 8x` scaling: N/A (header ABI & spec).

### P5-05 — 2026-12-08T15:05Z
- Built and executed standalone `bench_scaling/` (`-O3 -std=c11`, `0` warnings, GNU ld `--wrap` heap profiler, 9-trial mirrored interleaved median on idle Ryzen 9 7940HS `loadavg 0.09`, linking real unmodified Harmony C11 code + real `tokenizer.q4t`, `expert_freq_40x256.q4p`, `W4_max.q4rm`, `tok1_final_hidden.f32`, `#155`).
- Executed `23` scaling curves (`1x -> 2x -> 4x -> 8x`): **`15 PASS`** (`<=9.0×`), **`2 WARN_EXTRANEOUS`** (`<=10.5×`), **`6 FAIL`** (`>10.5×`). **All 7 core operating curves PASS `<= 8.45×` work & `<= 8.00×` mem/alloc** (`B1a` `8.21×`, `B2a/b/c` `8.10/8.38/2.13×`, `B3a/b/c` `7.94/2.85/1.49×`, `B4a/b` `8.45/8.10×`, `B5a/b/c` `8.06/8.04/8.13×`, `B6a/b` `8.00/7.07×`, `B7b` `8.23×` up to `1,048,576` ctx).
- Caught **1 genuine `O(M·n)` / `O(n²)` bug**: `B6c_prefix_load_growM_miss` (`53.19×`, `p=1.91`) in `src/prefix_cache.c:458-463` (re-hashing from `0` per candidate length; ~10-line streaming SHA-256 fix reduces to `O(n)` `~8.0×`), plus `B7c` (`9.59×`) 1M-ctx QSA `qsort` -> `K=513` min-heap opportunity. Confirmed remaining 5 `FAIL`s are L1/L2/L3 cache-hierarchy cliffs with exact `O(n)`/`O(n log n)` probe/allocation counts (`1.50` probes/row on `B2b2`/`B2b3`, `allocB=8.01×` on `B7a`).
- `1x -> 8x` scaling: `7/7` core subsystems `PASS <= 8.45×` (`bench_scaling/results.json`, `bench_scaling/SCALING_REPORT.md`).

### P5-08 — 2026-12-08T15:03Z
- Completed full audit of `sybil-solutions/inference-optimisation-skill` (`fda968e`, MIT License, `17/17` files, `34/34` PRs, `6/6` issues, `7/7` comments) in `docs/research/SYBIL_INFERENCE_OPT_SKILL_2026.md` (`391` lines, `59 KB`, `59` canonical URLs, `40/40` PR/issue links, `0` hygiene hits, `#151`).
- Identified 7 mandatory fixes before mirroring (atomic `ceiling.py` `n²` + `draft*n` fix, `bench.py` `50 ms` min window + `degenerate()` catching `!!!!!!!!!!!!!!!!`, `Cand > max(C1,C2)*(1+margin)` A/A noise floor `>=2%`, natural stop & content-only needle check, Android `VmRSS+DMA-BUF+MemAvailable`, `on_ac()` device filter & `queue.sh` lock).
- Parameterized SM8850 `ceiling.py` (`W4_max` `21.9/24.3` -> `31.8/35.3` `MTP-1+W1_SIGN`, `A_iq` `29.8/33.0` -> `42.5/47.1`, `hc=3.18 GB/s` `4.7%` roofline #1 dense hotspot) plus 8-gate qualification table & 18-line swarm rule snippet.
- `1x -> 8x` scaling: N/A (research & benchmarking methodology spec).

### P5-09 — 2026-12-08T14:59Z
- Completed clean-room case study of `sybil-solutions/qwen4-35b-a3b-3090-usb` (`361` tree entries, `4` commits, `0` PRs/issues, `85` hill-climb exps, `86` `ledger.jsonl` rows, sibling PR `local-ai-registry#658`) in `docs/research/SYBIL_QWEN4_3090_USB_2026.md` (`255` lines, `42.9 KiB`, `25` canonical URLs, `0` code pasted, `#150`).
- Resolved `NOASSERTION` to standard MIT License with appended third-party attribution footer.
- Mapped 17 findings to Harmony (`5 ADOPT NOW`, `5 TEST IN CCC`, `5 ALREADY DONE`, `2 SKIP-WITH-REASON`): `hc_*` + `Q8_0` non-expert proof (`+0.0006` nats KLD), `--mtp-window 4096` + batched draft KV (`+44–49%` pp), `DCHAIN` on-device verify+commit+draft, profiler illusion guard (`#61`), and `C-X-X-C` greedy screen.
- `1x -> 8x` scaling: N/A (clean-room research study).

### P5-10 — 2026-12-08T15:08Z
- Installed patched MIT `sybil-solutions/inference-optimisation-skill` into `.agents/skills/inference-optimisation/` (`18` files, verbatim MIT `LICENSE`, strict LF via `.gitattributes`, zero external writes, `#159`).
- Applied all 7 PR fixes (`ceiling.py` atomic `#3/#4/#13/#31/#36` + SM8850 JSON configs, `bench.py` `#9/#11/#14/#16/#26/#28`, `aa.py` `#11`, `mem.sh` `#4/#14/#30` + Android DMA-BUF mode, `queue.sh` `#4/#5/#28`, `SKILL.md` `#11/#25/#28/#37`).
- Smoke-tested PASS (`exit 0`): `py_compile`, `ceiling-sm8850-w4max.json` (`c1 4K: 21.9/31.8/35.9`), `ceiling-sm8850-aiq.json` (`29.8/42.5/47.3`), `ceiling-ornith-b390.json` (`c4=141.7` fixed from `567`), `degenerate("!"*64)==True`, `aa.analyse()` `margin=2.0%`.
- `1x -> 8x` scaling: N/A (skill tooling).

## Pipelined Cross-Review (Off-DAG)

- **Status:** Awaiting user confirmation to enable off-DAG multi-LLM cross-review behind the sealed `P0`–`P3` development frontier; never blocks forward waves (`P4`–`P6`).
- **Policy:** Kept strictly outside `## Items by level` per `make-no-mistakes` (`SKILL.md` §4.5) and `https://github.com/lukehutch/skills/blob/main/cross-review.md`. Review is read-only behind the sealed frontier; any approved follow-up defect spawns a normal scoped task without stalling active workers.
- **Eligible Sealed Frontier (once confirmed):** `P0` (`3/3 Done`), `P1` (`4/4 Done`), `P2` (`4/4 Done`), `P3` (`4/4 Done`) — 15 sealed goals total.
- **Candidate Models (pending user opt-in & model selection):**
  - Security / ABI / cache-coherency review of `include/q4_format.h`, `include/q4_ipc.h`, `dsp/dma_engine.c`, `src/fastrpc_bridge.c`
  - Mathematical & numerical review of `docs/QWEN4_MATH_SPEC.md` vs `dsp/deltanet_hmx.c`, `dsp/qsa_attn.c`, `dsp/spec_draft.c`
  - Hardware safety-net & VLIW hazard review of `dsp/asm/*.S` and `tests/check_asm.py`
