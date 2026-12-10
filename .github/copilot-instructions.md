# GitHub Copilot Repository Instructions

The canonical instructions for this repository live in [`AGENTS.md`](../AGENTS.md).

Before writing code, opening a PR, or reviewing a diff:
1. Read [`AGENTS.md`](../AGENTS.md) in full (exact build/audit commands, `Always / Ask First / Never` boundaries, and Hexagon v81 / quantization invariants).
2. Read [`HANDOFF.md`](../HANDOFF.md) for current verified baselines and pending checkpoints.
3. Follow [`CONTRIBUTING.md`](../CONTRIBUTING.md) for branch naming, Issue claims, cross-provider review standards, license denylists, DCO sign-off, and zero-PII/secret checks.
4. For weight packs or companion Hugging Face changes, follow [`docs/HUGGINGFACE_POLICY.md`](../docs/HUGGINGFACE_POLICY.md).

Do not duplicate or diverge rules here — update `AGENTS.md` directly so every tool and provider shares a single contract.
