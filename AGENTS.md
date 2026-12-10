# AGENTS.md

Canonical engineering rules for **Harmony** (`midhatn/harmony-hexagon-v81`) — a clean-room, zero-middleware, bare-metal C11 + Qualcomm Hexagon v81 VLIW/HVX/HMX assembly inference engine and quantization toolchain for `Qwen/Qwen4-35B-A3B` (`Apache-2.0`).

This file is the **single source of truth** for all contributors — human engineers and AI coding agents from any provider (OpenAI Codex, Anthropic Claude Code, Google Gemini / Antigravity, GitHub Copilot, Cursor, etc.). Treat every other agent like an external open-source contributor coordinating strictly through GitHub branches, Issues, Pull Requests, and this repository.

## 1. Read Order Before Editing
1. `AGENTS.md` (this file — non-negotiable rules and commands)
2. `HANDOFF.md` (current verified state, open checkpoints, and pending priorities)
3. `ROADMAP.md` (phased continuation plan connecting completed repo work to all planned ideas and research docs)
4. `BUGS_AND_SILICON_ERRATA.md` (verified Hexagon v81 ISA/silicon/Android 16 traps — do not reintroduce fixed bugs)
5. `docs/NO_GO_GRAVEYARD.md` (measured negative results — do not retry without new empirical evidence)
6. `CONTRIBUTING.md` (cross-provider branch, claim-before-edit, review, license, and privacy protocol)
7. `docs/HUGGINGFACE_POLICY.md` (if working on quantization packs, eval cards, or `MidhatN/Qwen4-35B-A3B-HexagonV81`)

## 2. Exact Build, Audit & Verification Commands

Toolchain images/roots: Android NDK r29 + Hexagon SDK `6.7.0.0` (QuIC LLVM `21.0.04`) via `ghcr.io/snapdragon-toolchain/arm64-android:v0.8`, plus native Linux `gcc` / `clang` and Python 3.12.

- **Host CPU-ref build + unit tests (native Linux `gcc`):**
  ```bash
  ./src/build_host.sh cpu && ./src/build/test_host_unit
  ```
- **Host ARM64 Android 35 binary (inside toolchain Docker):**
  ```bash
  ./src/build_host.sh android
  llvm-readelf -d src/build/q4-npu | grep -E "NEEDED|RUNPATH|RPATH"
  # Required: RUNPATH=[/vendor/lib64] and EXACTLY 4 NEEDED:
  #   libcdsprpc.so, libdl.so, libm.so, libc.so
  ```
- **Hexagon v81 DSP skeleton (inside toolchain Docker):**
  ```bash
  ./dsp/build_dsp.sh all
  llvm-readelf -d dsp/build/libq4_dsp_skel.so | grep -E "SONAME|NEEDED"
  # Required: v81 (e_flags=0x81), 0 DT_NEEDED, 0 inner-loop spills across dsp/asm/*.S
  ```
- **Portable DSP `host-ref` library + unit tests (inside toolchain Docker or Linux `clang`):**
  ```bash
  ./dsp/build_dsp.sh host-ref && ./dsp/build/test_golden_host --unit-only
  ```
- **Hexagon assembly / spill / errata audit:**
  ```bash
  python3 tests/check_asm.py --docker --max-frame-bytes 16384 dsp/build/libq4_dsp_skel.so
  ```
- **Container format & Harmony v4 FITQ splicer verification:**
  ```bash
  python3 hw_quant/v4/merge_v4_fitq_q4rm.py --selftest
  python3 -m py_compile tests/q4_format_verifier.py hw_quant/v4/*.py
  ```
- **On-device Android runtime environment (ADB, unrooted `SM8850`):**
  ```sh
  export LD_LIBRARY_PATH=/vendor/lib64:/data/local/tmp/q4
  export ADSP_LIBRARY_PATH="/data/local/tmp/q4;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/dsp"
  # Always poll MemAvailable reclaim before back-to-back runs (deferred dma_buf free).
  # Always pass --tokenizer /data/local/tmp/q4/tokenizer.q4t for text benchmarks.
  ```

## 3. Three-Tier Boundaries

### Always
- **Preserve zero-middleware purity:** No `llama.cpp`, `QNN`, `SNPE`, `LiteRT`, Python runtime, or APK dependencies. Keep `libq4_dsp_skel.so` at **`0 DT_NEEDED`** and `q4-npu` at the **exact 4 `NEEDED`** libraries listed above.
- **Run a real-data ceiling check first:** Before writing custom kernels, codecs, or optimization PRs, measure the theoretical ceiling (entropy, bandwidth/compute roofline, real-weight SQNR) on real `Qwen4-35B-A3B` tensors or routing traces. Stop early on negative results and record them in `docs/NO_GO_GRAVEYARD.md`.
- **Report full-system cost accounting:** Alongside microbenchmark speed, report compute vs. DMA contention (HVX/SM vs. 0%-SM DMA), exact VRAM / host RAM / `dma_buf` / `VmRSS` delta, any blocking host sync stalls, and batch/interconnect scaling.
- **Normalize device benchmarks:** Lock stock clocks and idle hardware (`0%` competing util) first. Record `tok/s/GHz`, battery and SoC temperature deltas (`ΔT`), exact model pack, flags, and `MemAvailable` after deferred `dma_buf` reclaim.
- **Label evidence accurately:** Clearly distinguish (a) offline `hexagon-sim --mv81` `pcycles` from live silicon throughput, (b) replicated-layer timing harnesses from full-model benchmarks, and (c) hand-scheduled VLIW `.S` assembly from C11 driver code.
- **Keep ABI v1.0 additive:** Extensions to `include/q4_format.h` and `include/q4_ipc.h` must remain backward-compatible with existing verified v1/v2/v3 `.q4rm` containers.
- **Coordinate via GitHub:** Work on a fork or dedicated branch (`agent/<provider>-<slug>`, `feat/<slug>`, `fix/<slug>`, `perf/<slug>`, `quant/<slug>`). Claim scope in a GitHub Issue before editing; open a PR using `.github/pull_request_template.md`; disclose AI provider/model/role and include DCO `Signed-off-by:`.
- **Keep licensing and notices clean:** Add `SPDX-License-Identifier: Apache-2.0` to new source files and attribute reused permissive code/specs in `NOTICE`.
- **Verify against primary sources:** When introducing research optimizations, inspect the upstream paper, commit hash, release tag, and `LICENSE` file directly rather than guessing from memory.

### Ask First (Maintainer Approval Required)
- Merging or pushing directly to `main`.
- Publishing, modifying, or deleting artifacts on Hugging Face (`MidhatN/Qwen4-35B-A3B-HexagonV81`).
- Breaking `q4_format.h`, `q4_ipc.h`, or FastRPC IDL ABI compatibility.
- Adding any new linked library, build toolchain dependency, or third-party vendored file.
- Changing default clock/overclocking or thermal-ceiling policies.
- Re-opening an approach already archived in `docs/NO_GO_GRAVEYARD.md`.
- Deleting verified quantization checkpoints, baseline binary snapshots, or published eval logs.

### Never
- **Never copy code, kernels, or weights from incompatible or unlicensed sources.** Denylist includes GPL, AGPL, LGPL, OOML v1.0, CC-BY-NC, non-OSI licenses, and repos lacking a root license (see exact table in `CONTRIBUTING.md`).
- **Never double-quantize** from third-party quantized checkpoints; derive all weights from official Apache-2.0 BF16 `Qwen/Qwen4-35B-A3B`.
- **Never justify performance PRs with synthetic inputs alone** (synthetic vectors are for unit/edge-case parity only).
- **Never claim passing tests you did not execute**, fabricate metrics, hide regressions, or silently disable parity checks.
- **Never run `adb kill-server`** on shared development hosts (breaks persistent OpenScreen/wireless ADB servers).
- **Never commit secrets, binaries, weights, or machine-specific PII:** no `*.q4rm`/`*.pt`/`*.so`/`*.o`, no API keys, HF/GitHub tokens, JWTs, local filesystem paths, OS usernames, hostnames, device serial numbers, ADB mDNS identifiers, private LAN IPs, MAC addresses, SSH key names, or ephemeral cloud runtime URLs/IDs.
- **Never bypass** access controls, permission boundaries, credential checks, or CAPTCHAs.
- **Never push unrequested refactors** or enter circular style-rewriting loops against another contributor's PR (see `CONTRIBUTING.md` §4).

## 4. Critical Hardware & Quantization Invariants
- **`NG-ISA-11` / `NG-ISA-11b`:** Avoid unsafe `vror + vadd.qf32` chaining across Hexagon v79/v81 (convert `.qf32 → sf` safely) and preserve non-FTZ IEEE-754 binary16 subnormals and `±0`.
- **`NG-HW-VTCM-SCALAR`:** Never perform scalar loads/stores on VTCM-resident buffers; copy metadata/headers off VTCM with 128 B HVX vector `vmem` ops and keep scalar-touched scratch in 128 B-aligned L1D-cached DDR.
- **`DUAL_VMPYI_LEGAL = NO`:** On Hexagon v81, `vmpyi.h` consumes both `(mpy0, mpy1)`; for 32-bit `x * K mod 2^32`, use `vmpyieo(v.h, k.h)` + `vmpyieacc(v.w, k.uh)`.
- **FastRPC caller stack limit:** Keep Hexagon FastRPC ring-thread call frames small (`< 1 KiB` per FITQ helper); place multi-KiB scratch buffers in aligned heap/DDR state, not on the caller stack.
- **GDN recurrent state `S`:** Keep **FP32 (`60.0 MiB`)**; BF16 (`ΔKLD = 0.01553`) and FP16 (`ΔKLD = 0.00687`) both fail the `< 0.002` drift gate.
- **MoE `down_proj` signs (FITQ Issue `#1`):** Never share `out_signs` across routed `down_proj` experts; store strictly per-expert `out_signs`.
- **Precision floor & `0-RAM` tables:** No `Q1_0` routed experts anywhere (hard floor `>= 2.0 bpw`). Keep `40.96 GB` BF16 Engram and `embed_tokens` on UFS `O_DIRECT` (`0 MiB` RAM) unless explicitly testing a RAM-resident tier.
- **FITQ rotation convention (`manifest.json`):** `W_rot = (H_out @ diag(s_out)) @ W @ (diag(s_in) @ H_in)` with bit `(i & 7)` of byte `(i >> 3) == 1` denoting `-1.0f`; inference executes `x_rot = H_in @ (s_in * x)`, `y_rot = W_rot @ x_rot`, `y = s_out * (H_out @ y_rot)`.

## 5. Multi-Agent Handoff Summary
Before ending any work session or updating a PR, leave a concise, factual handoff recording: (1) completed items with commit/file refs, (2) exact commands run and pass/fail outputs, (3) **explicitly unverified items**, (4) active blockers or hardware traps discovered, and (5) the single cleanest next step. Update `HANDOFF.md` only in PRs that change project-wide milestones or priorities. Provider entry files (`CLAUDE.md`, `GEMINI.md`, `.github/copilot-instructions.md`) are intentionally thin pointers — edit only `AGENTS.md` when updating rules so providers never drift.
