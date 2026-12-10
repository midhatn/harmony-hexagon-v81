# Hugging Face Repository Policy & Release Gate

This document governs the companion Hugging Face weights repository:
**`https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81`**

Code, ABI specifications, quantization scripts, errata logs, and canonical agent rules live **exclusively** in GitHub (`https://github.com/midhatn/harmony-hexagon-v81`). The Hugging Face repository distributes verified binary artifacts, checksums, attribution files, manifests, and evaluation reports derived from that GitHub repository.

---

## 1. Publication Gate (Ask First)
- **Status:** Public weight uploads are **held** until explicit maintainer approval.
- **No automated agent from any provider** may upload, overwrite, rename, delete, or open visibility on the Hugging Face repository without direct maintainer confirmation for that exact release artifact.
- Every candidate weight pack (`.q4rm`, `.q4e`, `.q4d`, `.q4v`, `.q4sc`) must clear **all** checks before upload:
  1. **Direct BF16 provenance:** Quantized strictly from official `Apache-2.0` BF16 `Qwen/Qwen4-35B-A3B` (or `RadixArk/Qwen4-35B-A3B-Dflash2` for `.q4d`). Never double-quantize third-party quantized checkpoints.
  2. **Clean license chain:** Zero `GPL`, `AGPL`, `LGPL`, `OOML v1.0`, `CC-BY-NC`, non-OSI, or unlicensed source weights, Hessians, or calibration code (see `CONTRIBUTING.md` §6).
  3. **Container & scale integrity:** Structural verifier passes with zero errors; `ScaleAuditStats` reports `nan = 0`, `inf = 0`, `overflow = 0`; valid `.sha256` checksum generated and verified after upload.
  4. **Real-BF16 evaluation:** Complete `4,096`-token eval JSON (`16 × 256` across `code`, `general`, `math`, `multilingual`, `wikitext2`) against the BF16 oracle with BF16 Engram active. Label packs honestly:
     - **`PASS`** — Mean `KLD <= 0.12`
     - **`Compact`** — Mean `KLD > 0.12` (must clearly display exact KLD delta and trade-off; never label as lossless or passing)
     - **`Experimental`** — Incomplete eval or preview tier (never mark as default recommended download)
  5. **On-device smoke check:** Verified boot, exact golden/rollback check (`rollback_max_abs_diff = 0`, `nan = 0`, `inf = 0`), and coherent text (or vision) output on target `SM8850` hardware using a committed GitHub revision.

---

## 2. Required Files in the Hugging Face Repository
Every published revision of `MidhatN/Qwen4-35B-A3B-HexagonV81` must include:
- `README.md` — Model card with YAML frontmatter (`license: apache-2.0`, `base_model: Qwen/Qwen4-35B-A3B`), exact metric table, RAM/`dma_buf` requirements, minimum GitHub commit/binary compatibility, reproduction CLI, known limitations, and the **Contributor & Agent Rules** link block below.
- `LICENSE` — Verbatim Apache License 2.0.
- `NOTICE` — Merged third-party attribution file synced verbatim from GitHub `NOTICE`.
- `SHA256SUMS.txt` (and per-artifact `*.sha256`).
- Provenance manifests & eval JSONs (e.g., `manifest.json` with rotation/dequant formulas, `v3_eval_*.json`, `v4_eval_*.json`, upstream encoder commit hash).

---

## 3. Versioning & Immutability
- **Never silently overwrite** a released weight artifact in place. Publish new revisions under distinct versioned filenames or subdirectories (e.g., `v3/`, `v4/`) and tag immutable releases when announcing milestones.
- Do not host unverified scratch dumps, partial test harnesses (such as single-layer-replicated timing files), API tokens, or machine-specific paths in the Hugging Face repo.
- Never paste raw Hugging Face tokens into git commits, PR comments, shell logs, or model cards.

---

## 4. Hugging Face Community PRs & Discussions
Human contributors and external AI agents opening Pull Requests or Discussions on `MidhatN/Qwen4-35B-A3B-HexagonV81` must follow the exact same rules as GitHub (`AGENTS.md` and `CONTRIBUTING.md`):
- Disclose AI-assisted generation (provider, model, role).
- Cite primary-source commit hashes, licenses, and exact measurement conditions (`tok/s/GHz`, battery/SoC temp, stock vs. overclocked clocks, full model vs. replicated harness).
- Route engine source code, bug reports, ABI proposals, and agent-rule updates to GitHub Issues/PRs rather than duplicating them on Hugging Face.

---

## 5. Required Snippet for the Hugging Face `README.md` Model Card
Include the following block verbatim inside the Hugging Face repository's `README.md` whenever it is created or updated so visitors and AI agents discovering Hugging Face first are routed to the single source of truth:

```markdown
## Source Code, Errata & Contributor / AI Agent Rules

- **Engine, Quantizer & Specs:** https://github.com/midhatn/harmony-hexagon-v81
- **Canonical Agent & Contributor Rules (`AGENTS.md`):** https://github.com/midhatn/harmony-hexagon-v81/blob/main/AGENTS.md
- **Multi-Agent Contribution, License & Privacy Guide:** https://github.com/midhatn/harmony-hexagon-v81/blob/main/CONTRIBUTING.md
- **Current Project Handoff State:** https://github.com/midhatn/harmony-hexagon-v81/blob/main/HANDOFF.md
- **Silicon & ISA Errata Catalog:** https://github.com/midhatn/harmony-hexagon-v81/blob/main/BUGS_AND_SILICON_ERRATA.md
- **Hugging Face Release Policy:** https://github.com/midhatn/harmony-hexagon-v81/blob/main/docs/HUGGINGFACE_POLICY.md

All weights here are Apache-2.0 and derived directly from official BF16
`Qwen/Qwen4-35B-A3B` (zero double-quantization; zero GPL/AGPL/LGPL/OOML/CC-BY-NC
sources). Before opening a Hugging Face PR, please read `AGENTS.md`,
`CONTRIBUTING.md`, and `docs/HUGGINGFACE_POLICY.md`. Code changes, bug reports,
and quantization script updates belong on GitHub.
```
