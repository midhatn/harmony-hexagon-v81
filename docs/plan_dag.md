# Harmony — Qwen4-35B-A3B Bare-Metal Hexagon v81 Engine & Quantization Plan DAG

Current wave: Wave 6 (Harmony v3 Complete — HF Upload Held Pending Final Sign-Off)

## Status

> **Live Snapshot:** `2026-12-09T01:18Z` (synchronized through swarm board `#242`).
> **Public GitHub Repo:** [`https://github.com/midhatn/harmony-hexagon-v81`](https://github.com/midhatn/harmony-hexagon-v81) (initial commit `69aab697`; v3 update staged locally, **HOLDING `git push`** for coordinator's 2nd privacy scan).
> **Hugging Face (`MidhatN/Qwen4-35B-A3B-HexagonV81`):** Harmony v2 & v3 packs verified; **public HF upload HELD per user directive (`#204`/`#242`).**
> **Target Device:** Redmagic 11 Pro (`NX809J`, `SM8850`, Hexagon v81 `2.112 GHz` ref, `8.00 MiB` VTCM, `16 GB` LPDDR5X, Android 16). **Active promoted binaries: `arm8_fnti8_fast.so` (`766c15fa`) + `q4-npu` v3.2 (`e8a528b6`). Ending battery `43%` (`41.0 °C`), `PROCS=0`, `157G` free (`V3_bal_11g.q4rm` kept), sole ADB lock RELEASED (`#241`).**

### Wave 6 Frontier (`32 / 33` Macro Goals `Done:`!)
| Item | Phase | State | Owner | Latest Verified Milestone |
| :--- | :---: | :--- | :--- | :--- |
| `P6-03` | P6 | **Deferred** | — | Public HF upload (`MidhatN/Qwen4-35B-A3B-HexagonV81`) & GitHub push — **HELD per user (`#204`/`#242`)**; v3 GitHub refresh staged locally pending 2nd privacy scan |

### Harmony v3 (`FNT-i8` `TRELLIS32`) True-BF16 Eval (`A100-80GB`, `4,096` tok, Exact BF16 Engram)
| Profile | Size (`GB`) | Exp BPW | SHA-256 (prefix) | PPL (`BF16=7.9848`) | Mean KLD (`Δ` vs v2/v1) | Top-1 | Top-5 | Sure Flip (`n=1,437`) | Gate (`≤ 0.12`) |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`V3_max_17g` ★★★** | `20.361` | `4.066` | `93680151` | `8.1227` | **`0.05445` (`−16.0%` vs `W4_max_v2`)** | **`90.58%`** | **`99.61%`** | **`0.21%` (`3`)** | **PASS** |
| **`V3_iq_13g` ★★** | `16.339` | `3.068` | `d48d653e` | `8.1640` | **`0.11105` (`−21.2%` vs `A_iq_v2`)** | `86.77%` | `98.83%` | `0.84%` (`12`) | **PASS** |
| **`V3_bal_11g` ★** | `14.290` | `2.559` | `1750174e` | `8.2822` | `0.17727` (`−40.5%` vs `B_safe`) | `84.06%` | `98.24%` | `0.84%` (`12`) | Compact (`>0.12`) |

*(`V3_max_17g` `dense=bf16` ablation: `KLD=0.05243, PPL=8.0532` -> `Q8_G64` dense adds only `+0.00202` KLD! `code KLD=0.01139 [98.05%, 0/383]`, `math KLD=0.02512 [95.12%, 0/275]`; `V3_iq_13g`: `0/801` code+gen+math flips!)*

### Verified Live `arm8_fnti8_fast.so` (`766c15fa`) + `q4-npu` v3.2 (`e8a528b6`) Highlights (`#241`, `2.112 GHz`)
| Run (`V3_bal_11g` / `W4_max_v2`, `0-RAM` BF16 Engram) | `read` | `write` (`w/GHz`) | `zm` | Key Hardware Proof (`#241`) |
| :--- | ---: | ---: | ---: | :--- |
| **`V3_bal_11g dma40 9.5G unp`** (`85.5%` hit) | `4.32` | **`4.93` (`2.33`, `428M`)** | `6.49` | **NEW ALL-TIME `pp4 tg16` WRITE RECORD (`3.45×` vs `arm7`!)** |
| **`V3_bal_11g pp=128 c64` (`7G`, `151` tok)** | `4.7` | **`5.1` (`2.41`)** | **`9.5`** | **FIRST `>5 tok/s` DECODE (`3.19×` w, UFS `−48%`)** |
| **`V3_bal_11g` Edit `mtp1+ngram` (`351` tok)** | `5.6` | **`4.5`** | `8.6` | **`AL=4.36 (76%)`, UFS `−72.5%` (`18.97` vs `69.0 GB`), byte-exact vs `W4_max_v2`!** |
| `V3_bal_11g dma40 9.5G -v` | `4.19` | `3.36` | `5.24` | `moe_hit 704.8→139.5 ms (5.05×!)`, `moe_miss 4919→969 ms (5.08×!)` |
| `W4_max_v2` `dsp_prof` (`arm4 → arm8`) | — | — | — | **`hc 1223→244.5 ms (5.00×!)`**, **`lm_head 136.7 ms (61.4 GB/s)`**, `gdn 440.2 ms` |

*(Tri-engine `V3_bal_11g` parity `rb=0`: `HVX↔NEON 0.9999646`, `HVX↔CL 0.9999707`, `NEON↔CL 0.9999752`, `5/5` exact! NEON `2.24×`, Adreno OpenCL `2.49×` vs `arm7`. Live `:8080` dynamic `/v1/models` `check-server RC=0`. Note `arm4→arm8→arm4` wall CCC logged `VOID` due to screen-off battery Doze; re-run plugged in for formal `ACCEPT` stamp.)*

### Key Verified Hardware & Quality Facts (Zero Synthetic Numbers)
- **Sealed Rings (`P0`–`P5` + `P6-01/02/04`):** **`32/33` macro goals `Done:`** (`118/121` sub-tasks `Done:`).
- **Scaling Suite (`P5-05` `Done:`, `#171`):** `17 PASS / 1 WARN / 5 non-quadratic cache-hierarchy FAIL` — **0 quadratic bugs remaining**.
- **NO-GOs Sealed (`docs/NO_GO_GRAVEYARD.md`):** `NG-ISA-01..12`, `NG-QUANT-01..07`, `NG-ODIR-DMABUF`, `NG-FASTRPC-10S-WDOG`, `NG-PERF-UDMA-SMALL`, `NG-PERF-TRIO-K1`, **`NG-HW-VTCM-SCALAR`** (`#237`/`#241`).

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
| 12 | P4-03 | Done: Harmony Quant v2 (W4_max_v2 KLD 0.06486 PASS, A_iq_v2 0.14100, 0-NC calib, 12/12 SHA) | XL | yes | P4-02 | hw_quant/v2_math.py, hw_quant/ws1_run_harmony_v2.py, hw_quant/out_v2/ |
| 12 | P5-01 | Done: Live 40-bit v81 User-DMA (7.50 GiB) & FastRPC POLL_QOS probe | M | yes | P4-02 | probe/build_dma40_probe.sh, probe/dma40_qos_probe.idl, probe/dma40_qos_host.c, probe/dma40_qos_skel.c |
| 13 | P5-02 | Done: Stage-4 zero-ABI-break q4_ipc.h & canonical W1_SIGN polarity spec | S | no | P5-01 | include/q4_ipc.h, docs/PACK_FORMAT_SPEC.md, docs/HEXAGON_V81_HMX_NOTES.md |
| 13 | P5-07 | Done: Harmony v2 offline audit, USB-C staging & live SM8850 parity (APPROVED, held for v3) | M | no | P4-03 | hw_quant/out_v2/eval_report_v2.json, hw_quant/out_v2/SHA256SUMS.txt |
| 14 | P5-03 | Done: Stage-4 DSP engine C1 (40b uDMA, NG-ISA-11/11b fixed 6e46d388, K=32 0 fallbacks) | XL | yes | P5-02 | dsp/dma_engine.c, dsp/q4_engine.c, dsp/q4_matmul.c, dsp/q4_dsp_main.c, dsp/asm/hvx_dequant_iq.S, dsp/build/ |
| 14 | P5-05 | Done: Separate-tree O(n log n) 1x->8x scaling suite (17 PASS, B6c 8.23x, B7c 3.85x, 0 O(n²)) | M | no | P5-02 | bench_scaling/ |
| 14 | P5-08 | Done: Sybil inference-optimisation-skill audit (MIT, 40/40 PRs/issues, CCC & ceiling spec) | S | no | P5-02 | docs/research/SYBIL_INFERENCE_OPT_SKILL_2026.md |
| 14 | P5-09 | Done: Sybil qwen4-35b-a3b-3090-usb clean-room case study (MIT, 85 exps) & Harmony map | S | no | P5-02 | docs/research/SYBIL_QWEN4_3090_USB_2026.md |
| 15 | P5-04 | Done: Stage-4 Host runtime (8552a24a, 197/197 PASS, B6c streaming SHA, mtp-window, dma_buf_mb) | XL | yes | P5-03 | src/expert_cache.c, src/fastrpc_bridge.c, src/cli_main.c, src/sampler.c, src/spec_decode.c, src/prefix_cache.c, src/http_server.c, src/test_host_unit.c, src/build/ |
| 15 | P5-06 | Done: Stage-4b Sybil CCC arms (arm4_dense_bw 9.86 zm WINNER, arm5 INT8 HMX 2.60x prefill) | XL | yes | P5-03 | dsp/deltanet_hmx.c, dsp/qsa_attn.c, dsp/moe_fused.c, dsp/asm/hmx_gemm_v81.S, dsp/spec_draft.c |
| 15 | P5-10 | Done: Install patched MIT inference-optimisation skill (18 files, 7 PR fixes + SM8850 ceilings) | S | no | P5-08 | .agents/skills/inference-optimisation/ |
| 16 | P5-11 | Done: Publish scrubbed public GitHub repo midhatn/harmony-hexagon-v81 (69aab697, 0 leaks) | M | no | P5-10 | README.md, BUGS_AND_SILICON_ERRATA.md |
| 16 | P6-01 | Done: Live SM8850 Stage-4/4b CCC, 9.5G high-RAM, needle_1780, trio & BENCHMARK_REPORT | L | yes | P5-04, P5-05, P5-09, P5-10 | tests/BENCHMARK_REPORT.md, tests/results/stage4_abba.json, tests/results/stage4_parity.log, docs/SCORECARD.md |
| 17 | P6-02 | Done: Four-preset audit, Termux check, live :8080 SSE & mobile Web UI screenshot | M | no | P6-01 | tests/verify_presets_and_server.py, tests/results/preset_matrix.log, tests/results/webui_mobile.png |
| 17 | P6-04 | Done: Harmony v3 (arm6/7/8 5.05x FNT-i8, host v3.2, V3_{bal,iq,max} A100 + live 4.93-5.1 t/s) | XL | yes | P5-06, P6-01 | hw_quant/v3/, src/tier2_gpu_cl.c, docs/research/TQLLM_TQT_FNT_ASSESSMENT_2026.md, docs/research/TRI_ENGINE_QUANT_V3_DEC2026.md, docs/research/SM8850_TRI_ENGINE_ASM_DEC2026.md, docs/research/BEYOND_DDR_DECODING_DEC2026.md |
| 18 | P6-03 | Waiting: Public MidhatN/Qwen4-35B-A3B-HexagonV81 HF release & GitHub refresh (HELD for v3) | M | no | P5-07, P5-11, P6-02, P6-04 | docs/hf_release/README.md, docs/hf_release/SHA256SUMS.txt |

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
| P4-03 | stream-40l-v2 | Done: Stream 40L W4_max_v2 & A_iq_v2 on dual-V100 (cusolver+LINALG_LOCK, 91.8m) | pilot-3layer-ablation | hw_quant/ws1_run_harmony_v2.py, hw_quant/out_v2/ |
| P4-03 | assemble-eval-v2 | Done: Assemble, 4K BF16 eval (0.06486 / 0.14100), 3-way verify & clean workstation | stream-40l-v2 | hw_quant/out_v2/ |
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
| P5-03 | dsp-live-verify | Done: Live SM8850 C1 PASS (kernel_id=10 rc=0, cos=0.9999763, 6/6 Paris, rb=0) | fix-tile32-0x73000001 | dsp/build/ |
| P5-04 | ecache-reserve-dali | Done: Add per-class T1 reserve (ENOSPC), MoE-CORE weighting & DALI skip | none | src/expert_cache.c |
| P5-04 | bridge-dma40-qos | Done: Wire --tier2-mode dma40, POLL_QOS, SlackTier [0,1)+[1,8) & -v prof | ecache-reserve-dali | src/fastrpc_bridge.c |
| P5-04 | cli-spec-prefix | Done: Non-zero exits, HeteroSpec, B6/B8/B11, mtp-window 4096 & B6c streaming SHA | bridge-dma40-qos | src/cli_main.c, src/sampler.c, src/spec_decode.c, src/prefix_cache.c, src/http_server.c |
| P5-04 | host-relink-186 | Done: Build 8552a24a (-MMD -MP, dma_buf_mb); pass 197/197 unit & slice byte-exact | cli-spec-prefix | src/test_host_unit.c, src/build/ |
| P5-04 | host-live-verify | Done: Live SM8850 6/6 Paris, 0 watchdogs, 0.00% CCC drift & ccc_gate 18/18 PASS | host-relink-186 | src/build/ |
| P5-05 | scaling-scaffold | Done: Create standalone bench_scaling/ runner, --wrap heap profiler & 9-trial timer | none | bench_scaling/ |
| P5-05 | scaling-tok-engram | Done: Benchmark BPE tok (8.21x), Engram hash+dedup (8.10/8.38x) & prefix (B6c 53.19x bug) | scaling-scaffold | bench_scaling/ |
| P5-05 | scaling-cache-kv | Done: Benchmark SLRU cache (7.94x), 1M KV spill (8.45/8.10x) & 1M QSA top-k (8.23x) | scaling-scaffold | bench_scaling/ |
| P5-05 | scaling-fwht-gate | Done: Benchmark FWHT-64/TILE32 (8.04–8.13x) & emit results.json + SCALING_REPORT.md | scaling-tok-engram, scaling-cache-kv | bench_scaling/ |
| P5-06 | snapshot-c1-arm1-hc | Done: Arm1_hc (1bfa161f) CCC ACCEPT: 1.98 w (+13.8%), 3.48 zm, hc -45.1% | none | dsp/asm/hmx_gemm_v81.S |
| P5-06 | arm2-gdn-qsa-heap | Done: Arm2_gdn (1041f990) WINNER: 2.19 w, 4.08 zm (3.07x v1), gdn -32.1%, B7c 3.85x | snapshot-c1-arm1-hc | dsp/deltanet_hmx.c, dsp/qsa_attn.c |
| P5-06 | arm3-dense-udma | Done: Arm3_udma (4fe3b2f6) CCC REJECT -> NG-PERF-UDMA-SMALL (read -5.7%, hc +202ms) | arm2-gdn-qsa-heap | dsp/moe_fused.c |
| P5-06 | arm3b-barrier-tile-udma | Done: Build arm3b_udma4m, arm3c_pool (0 futex) & arm3b_opt (209 pcyc/r, 235 fn) | arm3-dense-udma | dsp/moe_fused.c |
| P5-06 | arm3b-live-ccc | Done: arm3b_opt ACCEPT (8.39-9.04 zm, lm_head 58.9 GB/s) & arm4 ACCEPT (9.86 zm) | arm3b-barrier-tile-udma | dsp/moe_fused.c |
| P5-06 | future-dmtp-zmlx | Done: Build & verify arm5 INT8 Deep-HMX (k11=6.28, pp=128 2.60x to 4.4 t/s) | arm3b-live-ccc | dsp/spec_draft.c |
| P5-07 | verify-v2-headers | Done: Independent audit 12/12 SHA-256 (38.9 GB), q4_format_verifier & 0 leaks | none | hw_quant/out_v2/eval_report_v2.json |
| P5-07 | stage-v2-usbc | Done: Push & verify W4_max_v2 (cos=0.99908, 5/5 Paris) & A_iq_v2 live on SM8850 | verify-v2-headers | hw_quant/out_v2/SHA256SUMS.txt |
| P5-08 | sybil-skill-repo | Done: Inspect MIT LICENSE, SKILL.md, references/ & scripts/ (17/17 files) | none | docs/research/SYBIL_INFERENCE_OPT_SKILL_2026.md |
| P5-08 | sybil-prs-issues | Done: Paginate & read 34/34 PRs, 6/6 issues & 7 comments (7 surgical fixes) | sybil-skill-repo | docs/research/SYBIL_INFERENCE_OPT_SKILL_2026.md |
| P5-08 | harmony-ccc-ceiling-spec | Done: Emit SM8850 CCC protocol, ceiling.py formula & 18-line swarm rule | sybil-prs-issues | docs/research/SYBIL_INFERENCE_OPT_SKILL_2026.md |
| P5-09 | usb3090-repo-license | Done: Inspect 361 tree entries & confirm MIT LICENSE w/ attribution footer | none | docs/research/SYBIL_QWEN4_3090_USB_2026.md |
| P5-09 | usb3090-hillclimb-log | Done: Extract all 85 hill-climb exps, 86 ledger rows & PR #658 proof | usb3090-repo-license | docs/research/SYBIL_QWEN4_3090_USB_2026.md |
| P5-09 | usb3090-harmony-map | Done: Map 17 findings onto SM8850 (5 ADOPT, 5 CCC, 5 DONE, 2 SKIP) | usb3090-hillclimb-log | docs/research/SYBIL_QWEN4_3090_USB_2026.md |
| P5-10 | mirror-mit-skill | Done: Mirror MIT skill (18 files, LF) & apply all 7 PR fixes into workspace | none | .agents/skills/inference-optimisation/ |
| P5-10 | smoke-ceiling-bench | Done: Smoke-test ceiling.py on SM8850 w4max/aiq/b390 & py_compile bench/aa.py | mirror-mit-skill | .agents/skills/inference-optimisation/ |
| P5-11 | gh-stage-errata-docs | Done: Stage 235 scrubbed files + author flagship README & BUGS_AND_SILICON_ERRATA | none | README.md, BUGS_AND_SILICON_ERRATA.md |
| P5-11 | gh-dual-pii-push | Done: Pass dual independent PII scans (0 leaks) & publish 69aab697 to GitHub | gh-stage-errata-docs | README.md |
| P6-01 | live-parity-gate | Done: Live C1 + 4-arm CCC parity (cos=0.9999763, rb=0, nop bit_exact, 4/4 k10) | none | tests/results/stage4_parity.log |
| P6-01 | live-abba-dma40 | Done: Full CCC ladder (arm4 9.86 zm, trio REJECT -23%, 12.50x .S vs --ref-c) | live-parity-gate | tests/results/stage4_abba.json |
| P6-01 | ctx-needle-sweep | Done: pp=128/512, needle_1780 COBALT-FALCON-7492 PASS, 1M KV & 9.5G (3.91 w) | live-abba-dma40 | tests/results/stage4_abba.json |
| P6-01 | scorecard-sync | Done: Publish tests/BENCHMARK_REPORT.md (PRIVACY_HITS=0, ADB lock released) | ctx-needle-sweep | tests/BENCHMARK_REPORT.md, docs/SCORECARD.md |
| P6-02 | preset-matrix-e2e | Done: three_boxes & deltanet PASS; c11_ring_buffer 134L strict C11 (trunc@1024) | none | tests/verify_presets_and_server.py, tests/results/preset_matrix.log |
| P6-02 | termux-sse-audit | Done: Live :8080 SSE check-server PASS (broken_utf8=0, Tandem idle->turbo) | preset-matrix-e2e | tests/results/preset_matrix.log |
| P6-02 | webui-screenshot | Done: Capture redmagic11_live_ui.png on NX809J & release ADB lock | termux-sse-audit | tests/results/webui_mobile.png |
| P6-04 | v3-research-wave | Done: 4 May-Dec 2026 surveys (tqllm FNT, tri-engine quant/ASM, beyond-DDR) | none | docs/research/TQLLM_TQT_FNT_ASSESSMENT_2026.md, docs/research/TRI_ENGINE_QUANT_V3_DEC2026.md, docs/research/SM8850_TRI_ENGINE_ASM_DEC2026.md, docs/research/BEYOND_DDR_DECODING_DEC2026.md |
| P6-04 | v3-host-ngram-mtp7 | Done: Host v3 8eb2e8fe (227/227 PASS, rollback fix, K=64, --spec ngram, d1..d7) | v3-research-wave | src/tier2_gpu_cl.c |
| P6-04 | v3-fnt-i8-pilot | Done: Prepare Colab FNT-i8 pilot & 40L encoder (0 ULP, 5 MPY int8 ties FP16) | v3-research-wave | hw_quant/v3/ |
| P6-04 | v3-arm6-roofline | Done: arm6_roofline 3ab87a28 (hc 4.93x, lm_head 60.7 GB/s, zm 11.98, seq10 fix) | v3-host-ngram-mtp7, v3-fnt-i8-pilot | hw_quant/v3/ |
| P6-04 | v3-a100-packs-eval | Done: Encode & eval V3_{bal_11g,iq_13g,max_17g} on A100 (KLD 0.05445 / 0.11105) | v3-arm6-roofline | hw_quant/v3/ |
| P6-04 | v3-arm7-arm8-host32 | Done: arm7 -> arm8_fnti8_fast 766c15fa (5.05x FNT-i8) + host v3.2 e8a528b6 | v3-a100-packs-eval | src/tier2_gpu_cl.c |
| P6-04 | v3-live-showdown | Done: Live V3_bal_11g 4.93-5.1 t/s, tri-engine 0.99997, edit UFS -72.5% (#241) | v3-arm7-arm8-host32 | hw_quant/v3/ |
| P6-03 | hf-card-sync | Waiting: Sync final v3 eval_report, live CCC tok/s & checksums into README.md | none | docs/hf_release/README.md, docs/hf_release/SHA256SUMS.txt |
| P6-03 | hygiene-license-gate | Waiting: Run dual zero-leak privacy scan & Apache-2.0 verification | hf-card-sync | docs/hf_release/README.md |
| P6-03 | hf-repo-upload | Waiting: Publish packs to MidhatN/Qwen4-35B-A3B-HexagonV81 & refresh GitHub | hygiene-license-gate | docs/hf_release/SHA256SUMS.txt |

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

### P4-03 — 2026-12-08T16:46Z
- Completed **Harmony Quant v2** (`0` ABI break, `TILE32`, `bias=+7`, `1M` ctx, `STRICTLY_PERMISSIVE_NO_NC` 32K train + 4K val corpus across 16 langs / 11 scripts with `0` shared 16-grams vs eval, `32K`-tok `kv_v_center.f32`, Gram-calibrated Dec-7 `blk.40` MTP, `v1 hw_quant/out/` 100% immutable [`30` files], `#185`).
- Apples-to-apples true-BF16 eval (`4,096` tok, exact BF16 Engram, `5/5` domains improved KLD on BOTH profiles):
  - **`W4_max_v2`** (`21.23 GB`, `ce50b6f6...`): **PASS** **`KLD=0.06486`** (`−4.3%` vs v1 `0.06774`, `<` published `IQ4_XS 0.065`), **PPL `8.0711` (`+1.07%` vs `7.9848`, Δln cut `−47.5%`)**, Top-1 `89.67%`, **Top-5 `99.51%`**, sure-flip `0.49%` (`7/1437`), `multilingual 0.09750 (−13.1%)`, `DFlash2 AL(GT)=1.714 (100.0%) / AL(gr)=2.000 (100.0%)`.
  - **`A_iq_v2`** (`16.79 GB`, `8b085649...`, `max_exp 1,632 KiB`): **`KLD=0.14100`** (`−11.8%` vs v1 `0.15994`, beats QNN `0.189`/IQ2_S `0.171`; honestly labeled **`FAIL > 0.12`**), **PPL `8.2760` (`+3.58%`, Δln cut `−45.3%`)**, Top-1 `85.67%`, sure-flip `1.18%` (`17/1437`), `DFlash2 KLD=0.1333 (−12.4%)`.
- **3-way + independent offline verification PASS (`#185`/`#186`):** `validate_q4_container.exe` (17/17 `_Static_assert`), `tests/q4_format_verifier.py` (`RC=0`), C11 `hvx_quant_ref.h` `112`-tile spot-check (`u32_diff=0`), **`12/12` full-file SHA-256 (`38.9 GB`, `0` mismatches)**, `hf_stage_v2/` verbatim Apache-2.0 `LICENSE` & **`0` real privacy leaks**. Caught/fixed dual-GPU PyTorch MAGMA race at `L05` via `cusolver` + `LINALG_LOCK` (`NG-QUANT-07`, `91.8 min`); workstation cleaned (`0%` GPU, tmp & `lan_token_v2.txt` removed).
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

### P5-03 — 2026-12-08T15:43Z
- Delivered Stage-4 Hexagon v81 DSP engine `C1` (`libq4_dsp_skel.so` `328,632 B`, `6e46d388...`, `0 DT_NEEDED`, `223/223` ELF funcs PASS `check_asm.py --strict-needed --strict-qf32-phi --max-frame-bytes 16384`, `0` inner spills, `6/6` `release:at` barriers, `#142`/`#160`/`#162`/`#172`).
- Caught, reproduced bit-for-bit on `v79`/`v81`, and fixed **`NG-ISA-11`** (`vror`/dual-accum `vadd.qf32` on `0x400000e9` -> `0x76800001` / `0x73000001`) across all 6 `.S` kernels + **`NG-ISA-11b`** (`vmpy(v.hf,1.0h)` FTZ subnormals -> `0.0` ULP Sterbenz decode across all `63,488/63,488` finite FP16 values); added `NG-ISA-11` static detector in `tests/check_asm.py` (`12/12` PASS, caught `6/6` in `#142`) and on-device `kernel_id=10` self-test (**`rc=0 chk=0` on 4/4 live arms**, `#175`).
- Wired 40-bit `desc_type=10` uDMA (`7,142 MiB` live), canonical ascending-`expert_id` `y_routed` FP32 sum order, half-open `LAYER_RANGE`, `W1_SIGN` `pol=1`, and direct `BF16/F16/F32` slice transpose (`K=32` `scalar_fallbacks` `10,240 -> 0`).
- Live SM8850 `W4_max dma40` parity PASS: **`cos=0.999976318`** (`5/5` exact top-5, `rollback_exact=true (0)`, `--nop-perturb-check bit_exact=true`, `6/6` live `"Paris"` E2E, `1.79 t/s` write / `2.87 t/s` zm = `3.53×` faster than `IQ3_XXS`).
- `1x -> 8x` scaling: verified via `P5-05` (`#171`, `B5a/b/c` `<= 8.13×`, `B7b` `7.97×`, `B7c` `3.85×`).

### P5-04 — 2026-12-08T15:43Z
- Delivered Stage-4 ARM64 host runtime (`q4-npu` `350,200 B`, `8552a24a...`, `0` warnings across all 4 binaries, **`197/197` unit tests PASS**, `#144`/`#164`/`#165`/`#172`).
- Landed per-size-class Tier-1 pin reserve (`ENOSPC`, `2,641` warm experts, `0` `rc=-8`), `--tier2-mode dma40` (`7,142.2 MB` DMA-BUF), `RPC_POLL_QOS(1000 µs)`, `SlackTier` half-open `LAYER_RANGE`, `MoE-CORE` profile weighting, `DALI` skip, `HeteroSpec`, `B6`/`B8`/`B11`, non-zero CLI exit codes, `--mtp-window 4096` (`R=4` aligned), `--diag-noplewait`, unified `dma_buf_mb` (`T1+T2`) telemetry, strict `-MMD -MP` header deps, and `#164` ascending streaming SHA-256 fix for `B6c`.
- Verified live on SM8850 (`#172`/`#175`: `6/6` `"Paris"`, `0` watchdogs, `0.00%` CCC drift, `tests/ccc_gate.py` `18/18 PASS` + `3/3` preset integration).
- `1x -> 8x` scaling: verified via `P5-05` (`#171`, **`B6c` `53.19× -> 8.23×` PASS**).

### P5-05 — 2026-12-08T15:43Z
- Built and executed standalone `bench_scaling/` (`-O3 -std=c11`, `0` warnings, GNU ld `--wrap` heap profiler, 9-trial mirrored interleaved median on idle Ryzen 9 7940HS `loadavg 0.04`, linking real unmodified Harmony C11 code + real `tokenizer.q4t`, `expert_freq_40x256.q4p`, `W4_max.q4rm`, `#155`, re-run `#171`).
- Initial `#155` run caught real `O(M·n)` / `O(n²)` bug `B6c_prefix_load_growM_miss` (`53.19×`, `p=1.91`) in `src/prefix_cache.c:458-463` + `B7c` `9.59×` QSA `qsort` (`2.00 MiB/tok` `malloc` @ 1M ctx).
- Post-fix `#171` re-run verified **`17 PASS` (+2), `1 WARN_EXTRANEOUS` (`B3a` `9.48×`), `5` non-quadratic cache-hierarchy `FAIL`s — ZERO quadratic bugs remaining**: **`B6c` `53.19× -> 8.23×`** (`p=1.01`, `0.346 ms`, **`15.7×` faster**), **`B7b` `7.97×`** (`mem=1.00×`, `0 B` per-tok alloc @ 1M ctx), **`B7c` `9.59× -> 3.85×`** (`0.292 ms`, **`59.8×` faster**, `514/514` bit-exact), `B4d` `9.08× -> 8.19×`.
- `1x -> 8x` scaling: `bench_scaling/results.json`, `bench_scaling/SCALING_REPORT.md` (`17 PASS`, `0` quadratic bugs).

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

### P5-11 — 2026-12-08T15:55Z
- Published initial scrubbed standalone public GitHub repository **`https://github.com/midhatn/harmony-hexagon-v81`** (commit `69aab697`, `235` files, `6.10 MiB`, Apache-2.0 root `LICENSE`/`NOTICE` + verbatim MIT inside `.agents/skills/inference-optimisation/`, `#167`/`#168`/`#173`/`#177`).
- Authored flagship top-level `README.md` and `BUGS_AND_SILICON_ERRATA.md` (Sections A–D covering `NG-ISA-11/11b`, `NG-ISA-10`, Android 16 FastRPC/kernel rules, `C1–C13`, `D1–D10`, `#171` scaling re-run, `#172` live Stage-4 `C1`).
- Pruned third-party downloaded scrape files & ad-hoc LAN/SSH helpers; passed **dual independent PII/IP/MAC/hardware-ID/secret audits with `0` leaks** (`user.email=35053211+midhatn@users.noreply.github.com`, `0` files `> 2 MiB`, `0` binaries).
- `1x -> 8x` scaling: N/A (repository release).

### P5-06 — 2026-12-08T19:32Z
- Completed full Stage-4b cumulative Sybil CCC kernel ladder (`#169`, `#175`, `#181`, `#192`, `#194`, `#195`, `#197`, `#203`, `#211`, all `0 DT_NEEDED`, `0` spills, `0` `NG-ISA-11`):
  - `Arm1_hc` (`1bfa161f`): **ACCEPT** (`1.98 w / 3.48 zm`, `hc -45.1%`). `Arm2_gdn` (`1041f990`): **ACCEPT** (`2.19 w / 4.08 zm`, `gdn -32.1%`). `Arm3_udma` (`4fe3b2f6`): **REJECT** (`NG-PERF-UDMA-SMALL`).
  - `arm3b_opt` (`866f4821`): **ACCEPT** (`2.63–3.02 w / 8.39–9.04 zm`, `lm_head 4.79× = 58.9 GB/s` = `86.6%` of DMA40 roofline!).
  - **`arm4_dense_bw` ★ (`d9fb953b`)**: **ACCEPT WINNER** (`3.15 w / 9.86 zm / 4.06 r`, `214 M pcyc/tok`, `3.62×` w / `7.41×` zm vs v1, `cos=0.9999802`, `5/5`, `rb=0`, fixed `K=3` MTP verify `4.96×`).
  - `arm5_deephmx64c` (`c39937b6`): clean-room INT8 Deep-HMX (`U8×S8`, `SSR.XE2 = 1<<26`, `NG-ISA-12` fix), **`kernel_id=11` `rc=0 chk=6.28479` FIRST-TRY PASS**, **`pp=128` `2.60×` faster (`1.7 -> 4.4 tok/s`)**; `K=1` rejected (`-2.88%`) & `seq10 cos=0.98734` logged for `arm6_roofline`.
- `1x -> 8x` scaling: verified via `P5-05` (`#171`, `B7c` `3.85×`).

### P5-07 — 2026-12-08T19:32Z
- Independently verified `12/12` full-file SHA-256 (`38.9 GB`, `0` mismatches), `q4_format_verifier.py` (`RC=0`), `v1` immutability, and `0` PII/NC leaks (`#186`); staged over USB-C and passed live SM8850 verification (`#195`, `#211`): `W4_max_v2` (`ce50b6f6`, `cos=0.99908`, `5/5` exact, `rb=0`, `5/5` `"Paris"`, `3.37 w / 9.55 zm` [`10.23` hyb], `mtp K=1` `96% acc / AL=1.92`, **`6.13×` `IQ3_XXS`**) & `A_iq_v2` (`8b085649`, `cos=0.99520`, `rb=0`, `2/2` `"Paris"`).
- Technically **`APPROVED`** for HF upload; public release held pending Harmony v3 (`#204`).
- `1x -> 8x` scaling: N/A (pack audit & staging).

### P6-01 — 2026-12-08T19:32Z
- Published complete independent real-hardware report `tests/BENCHMARK_REPORT.md` (`PRIVACY_HITS=0`, stock `2.112 GHz` freq/temp-normalized metrics, `#211`).
- Verified `12.50×` real E2E `.S` vs `--ref-c` (`687.2` vs `8,592.6 ms`), `needle_1780` (`1,803` tok) **PASS** (`COBALT-FALCON-7492`, `Entry #409` in final `content`), `1M-ctx` lazy KV (`137.5 MiB`, `0` spill, bit-exact vs `32K`), `[T2] am kill-all` `9.5 GiB` high-RAM (`A_iq_v2` `5,681` exp = `62.2%` hit -> **`3.91 w / 5.57 r`**), and Adreno `840v2` OpenCL `trio` (`cos=0.9999768`, CCC **REJECT** `−23%` -> `NG-PERF-TRIO-K1`).
- `1x -> 8x` scaling: `P5-05` `17 PASS`, `0` quadratic bugs (`#171`).

### P6-02 — 2026-12-08T19:32Z
- Verified presets (`three_boxes` PASS, `deltanet_engram` `4/4` PASS, `needle_1780` PASS; `c11_ring_buffer` `134` lines clean strict C11 under NDK r29 `-std=c11 -Wall -Wextra`, truncated at `max_tokens=1024` logged in §8), `termux_launch.sh` `sh -n` OK, live `:8080` SSE `check-server` **PASS** (`broken_utf8_chars=0`, `spec_accept_pct=100.0%`, Tandem `turbo->idle->turbo`), and captured live phone UI screenshot (`redmagic11_live_ui.png`, `#211`).
- Cleaned device (`PROCS=0`, `0` `adb forward`s, `170G` free) and released sole ADB lock.
- `1x -> 8x` scaling: N/A (E2E server/UI check).

### P6-04 — 2026-12-09T01:17Z
- Completed full **Harmony v3 (`FNT-i8` `Q4_LAYOUT_HVX_TRELLIS32` + `arm6/arm7/arm8` + `q4-npu` v3.2)** engineering push (`#200`, `#204`–`#210`, `#213`, `#216`–`#218`, `#236`–`#241`):
  - **ABI (`#218`):** Added non-breaking `Q4_QT_FNT{4..8}_512=50..54`, `Q4_QT_HVX_FNTI8_{4..8}_512=55..59`, `Q4_LAYOUT_HVX_TRELLIS32=6` to `include/q4_format.h` (`ARM64_LP64_C11_PASS`, `HEXAGON_V81_ILP32_C11_PASS`, `0` struct delta).
  - **A100-SXM4-80GB 40L Encoding & 4,096-tok True-BF16 Eval (exact BF16 Engram, `q4_format_verifier` PASS):**
    - **`V3_max_17g` ★★★** (`20.361 GB`, `4.066 bpw`, `93680151...`): **PASS** **`KLD=0.05445`** (`−16.0%` vs `W4_max_v2 0.06486`, `−0.87 GB` smaller), `PPL=8.1227`, **`top1=90.58%`**, **`top5=99.61%`**, **`sure=0.21% (3/1437)`**, `code KLD=0.01139 (98.05%, 0/383)`, `math KLD=0.02512 (95.12%, 0/275)` (`dense=bf16` ablation `KLD=0.05243`).
    - **`V3_iq_13g` ★★** (`16.339 GB`, `3.068 bpw`, `d48d653e...`): **PASS** **`KLD=0.11105`** (`−21.2%` vs `A_iq_v2 0.14100`, `−0.45 GB` smaller), `PPL=8.1640`, `top1=86.77%`, `top5=98.83%`, `sure=0.84% (12/1437; 0/801 code+gen+math)`.
    - **`V3_bal_11g` ★** (`14.290 GB`, `2.559 bpw`, `1750174e...`): `KLD=0.17727` (`−40.5%` vs `B_safe 0.29768`, beats QNN `0.189`), `PPL=8.2822`, `sure=0.84% (12/1437)` (compact, honestly `>0.12`).
  - **Live SM8850 Showdown (`arm8_fnti8_fast.so` `766c15fa` `282` funcs PASS + `q4-npu` v3.2 `e8a528b6`, `#241`):** Caught/fixed **`NG-HW-VTCM-SCALAR`** (`arm7` scalar `memuh` -> pure-HVX `Q4_FNT_OR_HIBITS_4STEPS`): **`moe_hit 704.8→139.5 ms (5.05×)`**, **`moe_miss 4,919→969 ms (5.08×)`**, **`hc 1,223→244.5 ms (5.00×)`**, **`lm_head 136.7 ms (61.4 GB/s)`**; `V3_bal_11g dma40 9.5G` (`85.5%` hit) **`4.93 w` (`2.33/GHz`, `428M pcyc`, `3.45×` vs `arm7` — new `pp4 tg16` record)**; `pp=128 c64` **`5.1 w (9.5 zm) / 4.7 r`** (first `>5 tok/s` decode!); edit `mtp1+ngram` **`4.5 w (AL=4.36, UFS −72.5%, byte-exact SHA=f03993e55a16 vs W4_max_v2)`**; tri-engine parity `0.999965–0.999975 (5/5, rb=0)`; NEON `2.24×`, Adreno OpenCL `2.49×`; live `:8080` dynamic `/v1/models` `check-server RC=0`. Promoted to default; ADB lock released (`43%` batt, `157G` free).
- `1x -> 8x` scaling: verified via `P5-05` (`17 PASS`, `0` quadratic bugs, `#171`).

## Pipelined Cross-Review (Off-DAG)

- **Status:** Awaiting user confirmation to enable off-DAG multi-LLM cross-review behind the sealed `P0`–`P3` development frontier; never blocks forward waves (`P4`–`P6`).
- **Policy:** Kept strictly outside `## Items by level` per `make-no-mistakes` (`SKILL.md` §4.5) and `https://github.com/lukehutch/skills/blob/main/cross-review.md`. Review is read-only behind the sealed frontier; any approved follow-up defect spawns a normal scoped task without stalling active workers.
- **Eligible Sealed Frontier (once confirmed):** `P0` (`3/3 Done`), `P1` (`4/4 Done`), `P2` (`4/4 Done`), `P3` (`4/4 Done`) — 15 sealed goals total.
- **Candidate Models (pending user opt-in & model selection):**
  - Security / ABI / cache-coherency review of `include/q4_format.h`, `include/q4_ipc.h`, `dsp/dma_engine.c`, `src/fastrpc_bridge.c`
  - Mathematical & numerical review of `docs/QWEN4_MATH_SPEC.md` vs `dsp/deltanet_hmx.c`, `dsp/qsa_attn.c`, `dsp/spec_draft.c`
  - Hardware safety-net & VLIW hazard review of `dsp/asm/*.S` and `tests/check_asm.py`
