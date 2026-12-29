<!-- SPDX-License-Identifier: Apache-2.0 -->
# GitHub Copilot Repository Instructions

The canonical instructions for this repository live in [`AGENTS.md`](../AGENTS.md).

Before writing code, opening a PR, or reviewing a diff:
1. Read [`AGENTS.md`](../AGENTS.md) in full (`v4.2.0` build/audit commands, 2026 AI Coding Agent PR Rules, `Always / Ask First / Never` boundaries, and Hexagon `v85`/`v81`/`v79` & quantization invariants).
2. Read [`HANDOFF.md`](../HANDOFF.md) for current verified baselines and pending checkpoints.
3. Follow [`CONTRIBUTING.md`](../CONTRIBUTING.md) for human comprehension & accountability, no autonomous push/PR/issue/review actions, human-only DCO (`Signed-off-by:`) + `Assisted-by:` disclosure, license denylists, and zero-PII checks.
4. For weight packs or companion Hugging Face changes (`MidhatN/Harmony-v4`), follow [`docs/HUGGINGFACE_POLICY.md`](../docs/HUGGINGFACE_POLICY.md).

Do not duplicate or diverge rules here — update `AGENTS.md` directly so every tool and provider shares a single contract.
