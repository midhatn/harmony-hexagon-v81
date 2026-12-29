<!-- SPDX-License-Identifier: Apache-2.0 -->
## Summary
<!-- What does this PR change, and why? Link the claimed GitHub Issue. -->
- Closes / Refs: #
- Scope: `feat` | `fix` | `perf` | `quant` | `docs` | `ci`
- Wiring status: <!-- Wired into live execution | Standalone / offline component | Docs / CI -->

## AI Assistance & Human Comprehension Attestation
<!-- All contributors (human or AI-assisted) share the same accountability standard (see AGENTS.md & CONTRIBUTING.md §2). -->
- [ ] **Human comprehension attestation:** I personally read, tested, and can explain every line, invariant, and trade-off in this PR without asking an AI.
- [ ] **Human-initiated submission:** This branch push and PR were explicitly reviewed and initiated by a human (not an unsupervised autonomous agent).
- [ ] Human contributor (`@handle` — role: )
- [ ] AI coding agent participated *(disclose below and via `Assisted-by: <Tool / Model>` commit trailer — **never** use `Co-authored-by:` for AI models)*:
  - Tool / Model: <!-- e.g., OpenAI Codex / gpt-5, Anthropic Claude Code / claude-..., Google Gemini / gemini-..., GitHub Copilot -->
  - Role(s): <!-- Planner | Author | Reviewer | Offline Test | Hardware Verification -->

## Verification Commands Run (Verbatim)
<!-- Paste exact commands executed and verbatim observed pass/fail outputs; explicitly list anything unverified in your environment. -->
```bash
# e.g., python3 -B tests/check_harmony_perf_lint.py
# e.g., python3 -B tools/verify_v42_jni_abi_parity.py --engine-root .
```
- **Explicitly unverified in this environment:**

## Cross-Provider Handoff Notes (if applicable)
<!-- Leave concise facts so another human or tool can review or continue cleanly without chat history. -->
- **Completed:**
- **Risks / dead ends encountered:**
- **Next step after merge:**

## Evidence & Full-System Cost Accounting
<!-- Required for perf, kernel, or codec PRs. Clearly label OFFLINE SIMULATOR vs. LIVE SILICON vs. REPLICATED HARNESS. Never use synthetic-only inputs as perf justification. -->
- **Real-data ceiling check:**
- **Metric A/B (idle hardware, stock clocks first, include `tok/s/GHz` & battery/SoC `ΔT`):**
- **Compute vs. DMA contention:**
- **Memory delta (`dma_buf` / VRAM / host RAM / `VmRSS`):**
- **Sync / blocking stalls introduced or removed:**
- **Batch / interconnect scaling notes:**
- **Quality / parity check (golden `cos`, `top1`, `top5`, `rollback_exact`, `KLD`, `max_abs`):**

## Verification Checklist
- [ ] Read [`AGENTS.md`](../AGENTS.md) and checked [`BUGS_AND_SILICON_ERRATA.md`](../BUGS_AND_SILICON_ERRATA.md) & [`docs/NO_GO_GRAVEYARD.md`](../docs/NO_GO_GRAVEYARD.md).
- [ ] Focused diff scoped strictly to one claimed Issue (no drive-by refactors or overwritten immutable baselines).
- [ ] Host CPU build & unit tests pass across touched pillars (`src/`, `src_img/`, `src_ocr/`, `src_audio/` incl. `av_video`, `src_reflex/`) — or N/A (`docs`).
- [ ] Static perf lint & JNI ABI parity pass (`python3 -B tests/check_harmony_perf_lint.py` and `python3 -B tools/verify_v42_jni_abi_parity.py --engine-root .`) — or N/A (`docs`).
- [ ] All 6 Android ARM64 Play JNI `.so` libraries (`libharmony_engine`, `libharmony_image_engine`, `libharmony_ocr_engine`, `libharmony_audio_engine`, `libharmony_av_video_engine`, `libharmony_reflex_engine`) have `0` warnings, `16 KB PT_LOAD` (`0x4000`), `0` vendor `DT_NEEDED`, `0 RPATH`/`RUNPATH`, and matching frozen JNI exports; standalone `q4-npu` CLI has exact `4 NEEDED` (`libcdsprpc.so`, `libdl.so`, `libm.so`, `libc.so`) — or N/A.
- [ ] All 6 Hexagon `v85`/`v81`/`v79` DSP skeletons (`dsp/` `v81`/`v79`/`v85` + `dsp_img/` `v81`/`v79`/`v85`) have `0` warnings, exact `e_flags`, `0 DT_NEEDED`, `0` hazards, `allocframe <= 4096 B` (`tests/check_asm.py --strict-needed --strict-qf32-phi --max-frame-bytes 4096`), and `test_golden_host --unit-only` passes — or N/A.
- [ ] Container/IPC ABI v1.0 remains backward-compatible (or breaking change was pre-approved by a maintainer).
- [ ] License & format clean: `SPDX-License-Identifier: Apache-2.0` on new/edited files, LF-only (`CRLF = 0`), `NOTICE` updated if reusing permissive code/specs, **zero** `GPL`, `AGPL`, `LGPL`, `BUSL-1.1`, `MITNC-1.1`, `OOML`, `CC-BY-NC`, revocable/proprietary, or unlicensed code or weights.
- [ ] Human-only DCO sign-off included on commits (`git commit -s` -> `Signed-off-by:`), plus `Assisted-by: <Tool / Model>` trailer if AI assisted (no `Co-authored-by:` for AI models).
- [ ] Pre-push privacy scan clean: zero binaries/weights, secrets/tokens, local absolute paths, OS usernames, hostnames, MACs, private LAN IPs, device serials, ADB mDNS IDs, or cloud proxy URLs/IDs.
- [ ] `HANDOFF.md` updated *only* if a project-wide milestone or baseline changed; provider stubs (`CLAUDE.md`, `GEMINI.md`, `.github/copilot-instructions.md`) kept thin (`<= 15` lines).
