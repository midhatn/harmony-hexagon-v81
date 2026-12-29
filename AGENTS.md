<!-- SPDX-License-Identifier: Apache-2.0 -->
# AGENTS.md

Canonical engineering and AI-agent rules for **Harmony Engine `v4.2.0`** (`midhatn/harmony-hexagon-v81`) — a clean-room, zero-middleware, bare-metal C11 + Qualcomm Hexagon `v85`/`v81`/`v79` VLIW/HVX/HMX + Adreno OpenCL/Vulkan + ARM64 `I8MM`/`SDOT` **6-pillar** mobile AI engine and quantization toolchain (`Apache-2.0`).

This file is the **single source of truth** for all contributors — human engineers and AI coding agents from any provider (OpenAI Codex, Anthropic Claude Code, Google Gemini / Antigravity, GitHub Copilot, Cursor, etc.). Provider stubs (`CLAUDE.md`, `GEMINI.md`, `.github/copilot-instructions.md`) are intentionally thin pointers; edit only this file when updating rules.

## 1. Read Order Before Editing
1. `AGENTS.md` (this file — non-negotiable rules, commands, and `v4.2.0` invariants)
2. `README.md` & `HANDOFF.md` (`v4.2.0` baseline across `6` native pillars and `6` Hexagon DSP skeletons)
3. `REPRODUCE.md` (end-to-end Docker, host, gate, and model-packing reproduction steps)
4. `TRUST.md` (mechanically verified gates, `CBMC 6.6.0` proofs, and TCB boundaries)
5. `BUGS_AND_SILICON_ERRATA.md` & `docs/NO_GO_GRAVEYARD.md` (verified `v85`/`v81`/`v79` traps & measured dead ends)
6. `CONTRIBUTING.md` (AI-agent PR policy, Issue claim-before-edit, license denylist, DCO, and privacy firewall)
7. `docs/HUGGINGFACE_POLICY.md` (if working on quantization packs, eval cards, or `MidhatN/Harmony-v4`)

## 2. Exact `v4.2.0` Build, Audit & Verification Commands

Toolchain container: `ghcr.io/snapdragon-toolchain/arm64-android:v0.8` (Android NDK `r29` + Hexagon SDK `6.7.0.0` / QuIC LLVM `21.0.04`), native Linux `clang` / `gcc`, `cbmc` `6.6.0`, and Python `3.12`. See [`REPRODUCE.md`](REPRODUCE.md).

- **All 6 Hexagon DSP skeletons (`dsp/` `v81`/`v79`/`v85` + `dsp_img/` `v81`/`v79`/`v85`, inside toolchain Docker):**
  ```bash
  for arch in v81 v79 v85; do HEXAGON_ARCH=$arch bash dsp/build_dsp.sh all; done
  for arch in v81 v79 v85; do HEXAGON_ARCH=$arch bash dsp_img/build_img_dsp.sh all; done
  # Required on all 6 ELFs: exact e_flags (0x81/0x79/0x85), 0 DT_NEEDED, 0 hazards, allocframe <= 4096 B
  ```
- **Hexagon static assembly, spill & 9-hazard errata audit (`v4.2.0` mandatory bar):**
  ```bash
  python3 -B tests/check_asm.py --self-test
  python3 -B tests/check_asm.py --docker --strict-needed --strict-qf32-phi --max-frame-bytes 4096 \
    --asm-dir dsp/asm dsp/build/libq4_dsp_skel.so
  ```
- **All 6 Play-compliant `16 KB` ARM64 JNI libs + 6 standalone CLIs (inside toolchain Docker):**
  ```bash
  for mode in android-jni android; do
    bash src/build_host.sh "$mode"          # libharmony_engine.so / q4-npu
    bash src_img/build_img_host.sh "$mode"  # libharmony_image_engine.so / q4-img
    bash src_ocr/build_ocr_host.sh "$mode"  # libharmony_ocr_engine.so / q4-ocr
    bash src_audio/build_audio.sh "$mode"   # libharmony_audio_engine.so / q4-audio + q4-av-video
    bash src_reflex/build_reflex_host.sh "$mode"  # libharmony_reflex_engine.so / q4-reflex
  done
  bash src_audio/build_audio.sh av-video-jni      # 6th JNI pillar: libharmony_av_video_engine.so
  # Play JNI .so required: 16 KB PT_LOAD (0x4000), 0 vendor DT_NEEDED, 0 RPATH/RUNPATH, verified JNI exports
  # Standalone q4-npu CLI required: RUNPATH=[/vendor/lib64] and exact 4 NEEDED (libcdsprpc, libdl, libm, libc)
  ```
- **All 6 pillar host C11 CPU unit suites + sharded DSP `host-ref` golden suite:**
  ```bash
  HOST_CC=clang bash dsp/build_dsp.sh host-ref
  ./dsp/build/test_golden_host --unit-only                 # or parallel shards: --unit-only --shard 1/4 .. 4/4
  bash src/build_host.sh cpu && ./src/build/test_host_unit
  bash src_img/build_img_host.sh cpu && ./src_img/build/test_img_host_unit
  bash src_ocr/build_ocr_host.sh cpu && ./src_ocr/build/test_ocr_unit
  bash src_audio/build_audio.sh cpu && ./src_audio/build/test_audio_unit && ./src_audio/build/test_v41_av_video_pack
  bash src_reflex/build_reflex_host.sh cpu && ./src_reflex/build/test_reflex_unit
  ```
- **`v4.2.0` perf-lint, JNI ABI parity, CI classifier, release gate, ASan/UBSan/Fuzz, CBMC, Ledger & Cross-Repo Truth:**
  ```bash
  python3 -B tests/check_harmony_perf_lint.py --self-test && python3 -B tests/check_harmony_perf_lint.py
  python3 -B tools/verify_v42_jni_abi_parity.py --self-test && python3 -B tools/verify_v42_jni_abi_parity.py --engine-root .
  python3 -B tests/ci_classify_changes.py --self-test
  python3 -B tests/run_v30_release_gate.py --fuzz-iters 2000 --run-golden-unit
  bash tests/run_asan_ubsan_gate.sh --suites all --fuzz-iters 2000
  bash tests/run_static_analysis_gate.sh
  python3 -B tests/check_numbers_ledger.py
  python3 -B tests/repetition_loop_guard.py --self-test
  python3 -B tests/verify_cross_repo_truth.py --self-test   # add --live --check-urls for live 4-repo audit
  ```

## 3. 2026 AI Coding Agent PR Rules (Mandatory)
1. **Human-in-the-Loop Accountability & Comprehension:** Every contributor using an AI agent owns **100%** of every submitted line and must be able to explain every change, invariant, and trade-off without asking an AI.
2. **No Unsupervised Autonomous Submissions:** AI agents must **NEVER** run `git push`, `gh pr create`, `gh issue create`, or post unsolicited PR reviews/comments without explicit human review and approval.
3. **Human-Only Legal DCO (`Signed-off-by:`) + Transparent Disclosure:** Only a human may certify DCO (`git commit -s`). Disclose AI participation via an `Assisted-by: <Tool / Model>` commit trailer and the PR template checkboxes — **never** add `Co-authored-by:` for AI models.
4. **Scope, Real-Data Ceiling & Verbatim Evidence Discipline:** One focused GitHub Issue per PR, zero drive-by refactors, mandatory real-data ceiling check before authoring kernels/codecs/perf PRs, never fabricate or extrapolate numbers, and paste exact verification commands run with verbatim pass/fail outputs.
5. **License & Privacy Firewall:** Add `SPDX-License-Identifier: Apache-2.0` on every new/edited file, keep LF-only (`CRLF = 0`), explicitly block **GPL, AGPL, LGPL, BUSL-1.1, MITNC-1.1, OOML, CC-BY-NC**, and revocable/proprietary/unlicensed code or weights, and commit **zero** binaries, weights, secrets, local paths, private IPs, or device serials.

## 4. Three-Tier Boundaries

### Always
- **Preserve zero-middleware purity:** No `llama.cpp`, `QNN`, `SNPE`, `LiteRT`, or embedded Python runtime in C/DSP targets. Keep all **6** DSP ELFs at `0 DT_NEEDED`, all **6** Play JNI `.so`s at `16 KB PT_LOAD`, `0` vendor `DT_NEEDED`, `0 RUNPATH`, and `q4-npu` at the exact `4 NEEDED` libraries.
- **Run a real-data ceiling check first:** Measure the theoretical ceiling (entropy, roofline, real-weight SQNR) on real model tensors/traces before writing kernels or codecs; stop early on negative results and log them in `docs/NO_GO_GRAVEYARD.md`.
- **Report full-system cost accounting & normalize silicon runs:** Report compute vs. DMA contention, VRAM/host RAM/`dma_buf`/`VmRSS` delta, sync stalls, and scaling. Lock stock clocks (`2,112 MHz` on `SM8850`) and idle hardware (`0%` util), poll `MemAvailable` after `dma_buf` reclaim, and record `tok/s/GHz`, `ΔT`, model pack, and flags (always pass `--tokenizer`).
- **Label evidence honestly:** Distinguish live `SM8850` silicon (`v81`) from offline `hexagon-sim` `pcycles`, Beta `v79`/`v85` ELFs, and replicated-layer harnesses. Keep ABI v1.0 (`include/q4_format.h`, `q4_img_format.h`, `q4_agent_pool.h`, `q4_ipc.h`) additive.
- **Verify against primary sources & coordinate via GitHub:** Inspect upstream papers, commits, tags, and root `LICENSE` files directly; claim scope in a GitHub Issue on a branch (`feat/`, `fix/`, `perf/`, `quant/`, `docs/`, `agent/<provider>-`) and fill `.github/pull_request_template.md`.

### Ask First (Maintainer Approval Required)
- Merging or pushing to `main`, or publishing/modifying/deleting artifacts on Hugging Face (`MidhatN/Harmony-v4` or legacy `MidhatN/Qwen4-35B-A3B-HexagonV81`) or GitHub Releases.
- Breaking `q4_format.h`, `q4_ipc.h`, JNI export tables, or FastRPC IDL ABI compatibility, or adding linked libraries / build dependencies / vendored files.
- Changing stock-clock/thermal policies, re-opening `docs/NO_GO_GRAVEYARD.md` dead ends, or deleting verified checkpoints/eval logs.

### Never
- **Never push, open PRs/Issues, or post PR reviews autonomously** without explicit human approval, and **never** use `Co-authored-by:` for AI models.
- **Never copy code, kernels, or weights** from **GPL, AGPL, LGPL, BUSL-1.1, MITNC-1.1, OOML, CC-BY-NC**, revocable/proprietary, or unlicensed repos (see `CONTRIBUTING.md` §7), and **never** double-quantize third-party quantized checkpoints.
- **Never** justify performance PRs with synthetic-only inputs, claim unrun tests, fabricate/extrapolate metrics, disable parity checks, run `adb kill-server` on shared hosts, bypass access/permission/CAPTCHA controls, or enter circular style-rewrite loops.
- **Never commit** tracked binaries/weights (`*.q4*`, `*.pt`, `*.so`, `*.o`), secrets/tokens, local filesystem paths, OS usernames, hostnames, MACs, private LAN IPs, device serials, ADB mDNS IDs, or cloud proxy URLs.

## 5. Critical Hardware & Quantization Invariants
- **`NG-ISA-11` / `NG-ISA-11b`:** Avoid unsafe `vror + vadd.qf32` chaining across `v79`/`v81`/`v85` (convert `.qf32 -> sf` safely) and preserve non-FTZ IEEE-754 binary16 subnormals and `±0`.
- **`NG-HW-VTCM-SCALAR` & `NG-QURT-DCINVA-FLUSH`:** Never perform scalar loads/stores on VTCM buffers (copy via 128 B HVX `vmem` to L1D-cached DDR); clean/invalidate cDSP cache on DMA-BUF handoffs (`qurt_mem_cache_clean` on `QURT_MEM_DCACHE`).
- **`DUAL_VMPYI_LEGAL = NO` & FastRPC stack cap:** Use `vmpyieo(v.h, k.h)` + `vmpyieacc(v.w, k.uh)` for 32-bit `x * K mod 2^32`; keep ring-thread frames `<= 4096 B` (`< 1 KiB` per FITQ helper).
- **Precision, GDN & FITQ invariants:** Keep active `B=1..3` GDN `S` exact FP32 (`60.0 MiB`, `< 0.002` KLD gate); never share `out_signs` across routed MoE `down_proj` experts; enforce `>= 2.0 bpw` routed-expert floor (no `Q1_0`); keep Engram & `embed_tokens` on UFS `O_DIRECT`; FITQ rotation is `W_rot = (H_out @ diag(s_out)) @ W @ (diag(s_in) @ H_in)` (bit `1` = `-1.0f`).

## 6. Session Handoff Summary
Before ending a session or updating a PR, record: (1) completed commits/files, (2) exact commands run and verbatim outputs, (3) **explicitly unverified items**, (4) hardware traps/blockers, and (5) the single cleanest next step. Update `HANDOFF.md` only for project-wide milestone changes.
