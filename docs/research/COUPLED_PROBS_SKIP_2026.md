# Coupled-verify probability-scan dead-work elimination (Harmony v4.1, 2026-12-28)

## Scope
`src/spec_decode.c` only (free file; no open PR lock). The non-greedy, coupled-logits verify branch calls `q4_spec_coupled_verify_logits(target_logits, ...)` which consumes target logits directly via `q4_sample_token_coupled` -> `filter_candidates`. Before this PR the same loop unconditionally built two full-vocab probability arrays (`p_probs` from target row, `q_probs` from draft row) with `q4_build_probs_masked`, even though neither is read in that branch. The patch computes the coupled-logits eligibility once and builds probs only for the coupled_sample/reject_sample/single-token paths that actually consume them.

## Evidence (offline host microbench, synthetic V=248,320 logits)
`tests/test_v41_coupled_probs_skip.c` loops 32 steps x 7 draft rows with identical synthetic 248,320 logits and deterministic seeds:
- BEFORE pattern (p+q probs builds + coupled verify): 672 scans, 748.305 ms -> 23.384 ms/step
- AFTER pattern (coupled verify only): 224 scans, 392.929 ms -> 12.279 ms/step
- Saved: 355.376 ms / 32 steps = **11.1055 ms/step** host CPU; token parity FAIL=0 (same chosen tokens for all rows/seeds)
This is a synthetic host microbench for scan overhead only; NOT a live SM8850 silicon receipt. Live coupled decode wall A/B pending on-device.

## Exactness
No arithmetic order changes in coupled verify; only dead builds skipped. Deterministic coupled token sequence identical (existing E2E `test_host_unit` coupled T=0.8 deterministic test passes: 2703 passed, 0 failed). No DSP/ABI/IPC changes; `src/q4_runtime.h`, `src/q4_adaptive_spec.h`, `src/fastrpc_bridge.c`, `src/test_host_unit.c` (PR #283-locked) untouched.

## Verification executed locally
- `bash src/build_host.sh cpu` with GCC -Wall -Wextra -Werror: PASS
- `./src/build/test_host_unit`: RESULT: 2703 passed, 0 failed
- `./src/build/test_adaptive_spec`: RESULT: 211 passed, 0 failed
- `./src/build/test_spec_wave`: SPEC WAVE HOST SUMMARY: pass=170 fail=0
- New standalone host harness: GCC -O2 -Wall -Wextra -Werror PASS; parity fail=0; 748.305 -> 392.929 ms.
Caveat: DSP skeleton/golden host/ASan+TSan/CBMC/NDK CI gates run via GitHub Actions; live SM8850 silicon not verified offline.