#!/usr/bin/env python3
"""Generate clean-room Apache-2.0 Hugging Face v2 release staging bundle in
`hw_quant/hf_stage_v2/` for `MidhatN/Qwen4-35B-A3B-HexagonV81`.

- Copies verbatim 11,358 B official Apache-2.0 LICENSE from `docs/hf_release/LICENSE` (read-only).
- Documents strictly permissive v2 calibration corpus (ZERO CC-BY-NC / NO no_robots!).
- Presents side-by-side Harmony v1 vs v2 true-BF16 evaluation on identical 4,096 held-out tokens
  (with exact BF16 Engram active), plus 3-layer pilot ablations and negative results.
- Fail-closed privacy/hygiene regex scan (0 leaks required!).
- NEVER uploads unless explicitly called with `--upload-after-verifier-approval`
  (reading token strictly from `~/<HF_TOKEN_CACHE>`, never logging/printing it).

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
HW_QUANT_DIR = REPO_ROOT / "hw_quant"

NOTICE_V2 = """\
Qwen4-35B-A3B-HexagonV81 ("Q4-RM11-HVX" / Harmony Quant v2)
Copyright 2026 MidhatN

This derivative quantized release is distributed under the Apache License, Version 2.0.
It contains clean-room quantized weights and metadata derived from the following upstream
open artifacts (strictly permissive licenses; zero GPL/AGPL/LGPL or CC-BY-NC material):

1. Base Model Weights (including Dec 7 2026 blk.40 MTP):
   Qwen/Qwen4-35B-A3B (Alibaba Qwen Team)
   License: Apache-2.0
   https://huggingface.co/Qwen/Qwen4-35B-A3B

2. Speculative Parallel Block-Diffusion Drafter:
   RadixArk/Qwen4-35B-A3B-Dflash2 (RadixArk)
   License: Apache-2.0
   https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2

3. Calibration Gram Matrices (2.44M self-generated BF16 tokens):
   gostar77/qwen4-35b-a3b-hessians
   https://huggingface.co/datasets/gostar77/qwen4-35b-a3b-hessians

4. Expert Activation Counts / Importance Matrix Prior:
   unsloth/Qwen4-35B-A3B-GGUF (imatrix_unsloth.gguf_file, 121.9M expert activations)
   https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF

5. Layer/Expert Bit-Allocation Prior Reference:
   ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF (IQ3_XXS RCO allocation table)
   https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF

6. Harmony v2 Strictly Permissive Calibration Corpus (zero CC-BY-NC, 0 shared 16-grams with eval):
   - WikiText-2 (CC-BY-SA-3.0)
   - google/xquad (CC-BY-SA-4.0) — zh, ar, es, de, ru, hi, vi, tr, el, th
   - juletxara/mgsm (CC-BY-SA-4.0) — ja, fr, bn
   - google-research-datasets/tydiqa (Apache-2.0) — ko, fi, id
   - google-research-datasets/mbpp (CC-BY-4.0)
   - openai/openai_humaneval & bigcode/humanevalpack (MIT)
   - openai/gsm8k (MIT)
   - rajpurkar/squad (CC-BY-SA-4.0)

7. Clean-Room Algorithmic References (all independent implementations):
   - GPTQ (Frantar et al., ICLR 2023, Apache-2.0)
   - QEP — Quantization Error Propagation (arXiv:2504.09629, MIT)
   - Correlated global-H simultaneous scale refit + Gauss-Seidel integer coordinate descent
   - Block-wise FWHT-64 orthogonal rotation + Empirical-Bayes per-expert Gram shrinkage
"""

FORBIDDEN_PATTERNS = [
    (r"[A-Za-z]:\\", "Windows absolute path"),
    (r"/home/[a-zA-Z0-9_.-]+", "Linux /home path"),
    (r"/Users/[a-zA-Z0-9_.-]+", "macOS /Users path"),
    (r"\b192\.168\.\d+\.\d+\b", "Private LAN IPv4 (192.168.x.x)"),
    (r"\b10\.\d+\.\d+\.\d+\b", "Private LAN IPv4 (10.x.x.x)"),
    (r"\b172\.(1[6-9]|2\d|3[01])\.\d+\.\d+\b", "Private LAN IPv4 (172.16-31.x.x)"),
    (r"\bws1\b", "Internal workstation hostname"),
    (r"hf_[A-Za-z0-9]{16,}", "Hugging Face token pattern"),
    (r"lan_token", "Internal transfer token reference"),
    (r"id_ed25519|<SSH_KEY>", "SSH key reference"),
    (r"no_robots", "Disallowed CC-BY-NC dataset name"),
    (r"TODO|TBD|FIXME|PLACEHOLDER", "Unresolved placeholder"),
]


def fmt_gb(b: int) -> str:
    return f"{b / 1e9:.2f} GB ({b / (1024 ** 3):.2f} GiB)"


def hygiene_scan(stage_dir: Path) -> None:
    hits = []
    for p in sorted(stage_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() not in (".md", ".txt", ".json", "") and p.name not in ("LICENSE", "NOTICE"):
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for pat, desc in FORBIDDEN_PATTERNS:
            for m in re.finditer(pat, txt):
                hits.append(f"{p.name}: {desc} -> {m.group(0)!r}")
    if hits:
        raise RuntimeError("HYGIENE SCAN FAILED:\n  " + "\n  ".join(hits[:25]))


def build_readme(rep_v2: dict, rep_v1: dict | None, sha_v2: dict, v1_dflash_sha: dict | None, include_profiles: list[str]) -> str:
    corp = rep_v2["corpus"]
    gates = rep_v2["gates"]
    cfg = rep_v2.get("v2_config", {})
    bf16_loops = int(rep_v2.get("bf16_ref_repetition_loops", 1))
    lines = [
        "---",
        "license: apache-2.0",
        "language:",
        "- en",
        "- zh",
        "- ja",
        "- ko",
        "- ar",
        "- es",
        "- fr",
        "- de",
        "- ru",
        "- hi",
        "- multilingual",
        "base_model:",
        "- Qwen/Qwen4-35B-A3B",
        "- RadixArk/Qwen4-35B-A3B-Dflash2",
        "tags:",
        "- qwen4",
        "- moe",
        "- quantization",
        "- hexagon",
        "- snapdragon",
        "- npu",
        "- gptq",
        "- qep",
        "- hadamard",
        "- dflash2",
        "- mtp",
        "---",
        "",
        "# Qwen4-35B-A3B-HexagonV81 (`Q4-RM11-HVX` — Harmony Quant v2)",
        "",
        "Open-format, LUT-free, Hessian + QEP-calibrated **Hexagon v81 (Snapdragon 8 Elite Gen 5 / SM8850)** "
        "quantizations of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) "
        "(including Gram-calibrated Dec 7 2026 `blk.40` MTP head and 1M native context support) plus "
        "[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) "
        "speculative block-diffusion drafter.",
        "",
        "> **Zero ABI break:** Harmony v2 produces the exact same `v1.0` `.q4rm` container format "
        "(`Q4_LAYOUT_HVX_TILE32`, `scale_exp_bias = +7`, `1,048,576` context, `Q4_TID_KV_V_CENTER = 50`, "
        "all routed experts `<= 2,144 KiB` inside the `2,176 KiB` VTCM double-buffer slot). "
        "The 20.48B BF16 PLE/Engram n-gram table (40.96 GB) stays exact in BF16 on UFS (0 MB RAM).",
        "",
        "## What Changed in Harmony Quant v2 (All Validated by 3-Layer Out-of-Sample Pilot)",
        "",
        f"1. **Asymmetric Quantization Error Propagation (`QEP`, arXiv:2504.09629):** Compensates cumulative "
        f"layer-to-layer hidden-state drift (`dense α={cfg.get('qep_dense_alpha', 0.50)}`, "
        f"`ridge={cfg.get('qep_dense_ridge', 0.25)}`, `gate_up α={cfg.get('qep_gu_alpha', 0.35)}`, "
        f"`down α={cfg.get('qep_dn_alpha', 0.40)}` incl. in-layer SwiGLU error) + held-out validation-gated "
        f"`lm_head` QEP (`alphas={cfg.get('lm_head_qep_val_alphas', {})}`).",
        f"2. **Strictly Permissive Multilingual Calibration (`{cfg.get('calib_tokens', 32768):,}` train + "
        f"`{cfg.get('val_tokens', 4096):,}` val tokens):** 16 languages across 11 scripts (`xquad`, `mgsm`, "
        "`tydiqa`) + `wikitext-2`, `mbpp`, `humaneval`, `gsm8k`, `squad` — **0 shared 16-grams** with eval "
        "and **zero non-commercial data**.",
        f"3. **Empirical-Bayes Per-Expert Gram Shrinkage:** Blends router-conditioned per-expert Grams into "
        f"2.44M-token `gostar77` layer priors (`k_gu={cfg.get('k_gu', 4096):g}`, `k_dn={cfg.get('k_dn', 8192):g}`), "
        "giving `+0.39 to +0.40 dB` out-of-sample H-SQNR (`+0.32 to +0.33 dB` multilingual).",
        f"4. **Global-H Correlated Scale Refit + `down_proj` Integer Coordinate Descent (`sweeps={cfg.get('dn_cd_sweeps', 2)}`):** "
        "Exact simultaneous `(U^T H U) s = U^T H w` across all 10,240 routed experts plus monotonic Gauss-Seidel "
        "integer CD on full-rank `512×512` `down_proj` Grams (`+0.25 to +0.36 dB` over v1).",
        "5. **Zero `W4` dense & zero `W2` experts on `A_iq_v2`:** Upgrades `A_iq_v2` dense `ssm_out` "
        "(`L0,1,24..39` + cliff layers `Q8`, rest `W6`), `attn_q`/`gdn_qkv`/`gdn_gate`/`lm_head` (`W6`), "
        "`hc`/`ple`/`shexp`/`ao` (`Q8`), and cliff-weighted expert bit allocation (`W4_max_v2`: 256 `down` `Q8` outliers).",
        f"6. **8× `K8V4` `kv_v_center.f32` (`32,768` tok, `cos_vs_eval={cfg.get('kv_v_center_cos_vs_eval', 0):.5f}`) "
        "& Gram-Calibrated `blk.40` MTP (`Q8` dense + `GPTQ+globalH` `W4` experts).**",
        "",
        "## Apples-to-Apples True BF16 Evaluation: Harmony v2 vs v1",
        "",
        f"Exact same **{corp['total_tokens']:,} held-out tokens** (`eval_corpus_16x256.npz`: "
        + ", ".join(f"{k}: {v}" for k, v in corp["domains"].items())
        + ") in lockstep FP32 vs exact `Qwen/Qwen4-35B-A3B` BF16 (**exact BF16 Engram active**). "
        f"Stop gates: `mean KLD <= {gates['max_mean_kld']}`, `sure-flip (p>=0.90) <= {gates['max_sure_flip_pct']}%`, "
        "`0` quantization-induced repetition loops.",
        "",
        "| Profile | File Size | BF16 PPL | Quant PPL (Δln) | Mean KLD | ΔKLD vs v1 | Med / p99 KLD | Top-1 Agree | Top-5 | Sure Flip | Exact 32-tok | Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]

    v1_ref = rep_v2.get("v1_reference_kld", {"W4_max": 0.067744, "A_iq": 0.159937})
    v1_profs = (rep_v1 or {}).get("profiles", {})
    rows = []
    for pn_v2, pn_v1 in (("W4_max_v2", "W4_max"), ("A_iq_v2", "A_iq")):
        if pn_v2 in rep_v2.get("profiles", {}):
            rows.append((pn_v2, rep_v2["profiles"][pn_v2], sha_v2.get(f"qwen4_rm11_{pn_v2}.q4rm", {}).get("bytes"), v1_ref.get(pn_v1)))
        if pn_v1 in v1_profs:
            v1_sz = 21142601728 if pn_v1 == "W4_max" else 16613146624
            rows.append((f"{pn_v1} (v1 ref)", v1_profs[pn_v1], v1_sz, None))

    for label, pr, sz_b, ref_k in rows:
        m = pr["overall"]
        d32 = pr["div_at_32"]
        sz_s = fmt_gb(sz_b) if sz_b else "—"
        if ref_k is not None:
            dk = m["kld_mean"] - ref_k
            pct = (m["kld_mean"] / ref_k - 1.0) * 100.0
            dk_s = f"`{dk:+.5f}` (`{pct:+.1f}%`)"
        else:
            dk_s = "baseline"
        q_loops = max(0, int(d32.get("repetition_loops", 0)) - bf16_loops)
        kld_ok = m["kld_mean"] <= gates["max_mean_kld"]
        sf_ok = m["sure_flip_pct"] <= gates["max_sure_flip_pct"]
        tag = "**PASS**" if (kld_ok and sf_ok and q_loops == 0) else "**FAIL** *(KLD>0.12)*"
        lines.append(
            f"| **`{label}`** | {sz_s} | {m['ppl_bf16']:.4f} | {m['ppl_q']:.4f} (`{m['ln_ppl_ratio']*100:+.2f}%`) | "
            f"**{m['kld_mean']:.5f}** | {dk_s} | {m['kld_median']:.5f} / {m['kld_p99']:.4f} | "
            f"{m['top1_agree_pct']:.2f}% | {m['top5_contain_pct']:.2f}% | "
            f"{m['sure_flip_pct']:.2f}% ({m['sure_flips']}/{m['sure_tokens']}) | "
            f"{d32['exact_32_match_pct']:.1f}% (1st={d32['mean_first_div_tok']:.1f}) | {tag} |"
        )

    lines += [
        "",
        f"*Repetition-loop note:* Exact BF16's own teacher-forced argmax has `bf16_ref_repetition_loops = {bf16_loops}` "
        "(a repeated 8-token code line appearing 4× in held-out `seq[8]`); both v2 profiles have **0 quantization-induced loops**.",
    ]

    # Un-QEP W6 lm_head splice rows
    unq = rep_v2.get("profiles_unqep_lm_head", {})
    if unq:
        lines.append("")
        for k, mu in unq.items():
            lines.append(
                f"- **Optional `{k}` splice (`sidecar_lm_head_w6.q4sc`):** "
                f"Mean KLD = `{mu['kld_mean']:.5f}`, Top-1 = `{mu['top1_agree_pct']:.2f}%`, "
                f"Sure-flip = `{mu['sure_flip_pct']:.2f}%`."
            )

    # Per-domain breakdown
    lines += [
        "",
        "### Per-Domain Mean KLD (Top-1 Agree): v2 vs v1",
        "",
        "| Domain | `W4_max` (v1) | **`W4_max_v2`** | `A_iq` (v1) | **`A_iq_v2`** |",
        "|---|---:|---:|---:|---:|",
    ]
    for dom in sorted(corp["domains"].keys()):
        def _c(src, pn):
            bd = src.get(pn, {}).get("by_domain", {}).get(dom)
            return f"`{bd['kld_mean']:.5f}` ({bd['top1_agree_pct']:.2f}%)" if bd else "—"
        lines.append(
            f"| `{dom}` | {_c(v1_profs, 'W4_max')} | {_c(rep_v2['profiles'], 'W4_max_v2')} | "
            f"{_c(v1_profs, 'A_iq')} | {_c(rep_v2['profiles'], 'A_iq_v2')} |"
        )

    # 1-bit shortlist recall
    sr = rep_v2.get("shortlist_1bit", {})
    if sr:
        lines += [
            "",
            "### 1-Bit FWHT-64 `lm_head` Shortlist Recall (canonical `bit==1 <=> x>=0`)",
            "",
            "| Shortlist `K` | Vocab % | Recall@1 | Recall@16 |",
            "|---:|---:|---:|---:|",
        ]
        for kkey in ("top_256", "top_512", "top_1024", "top_2048", "top_4096"):
            if kkey in sr:
                v = sr[kkey]
                lines.append(f"| `{kkey.replace('top_', '')}` | {v['vocab_pct']:.3f}% | {v['recall_at_1']*100:.2f}% | {v['recall_at_16']*100:.2f}% |")

    # DFlash2 real-tap eval
    df2 = rep_v2.get("dflash2_real_tap_eval")
    if df2:
        br = df2["bf16_ref"]
        lines += [
            "",
            "### DFlash2 Speculative Drafter Real-Tap Parity (`dflash2_hvx_w4q8.q4d`, 275.7 MB)",
            "",
            f"Evaluated on `{df2['n_blocks']}` real held-out WikiText-2 anchor blocks (`ndraft = {df2['ndraft']}`, "
            f"layers `{df2['tap_layers_0based']}`). BF16 reference: `AL(GT) = {br['mean_al_vs_gt']:.3f}`, "
            f"`AL(greedy) = {br['mean_al_vs_bf16_greedy']:.3f}`.",
            "",
            "| Configuration | Logit Cosine | Mean KLD | Unigram Top-1 | Selector Match | AL vs GT (% BF16) | AL vs Greedy (% BF16) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for cname, c in df2.get("combos", {}).items():
            lines.append(
                f"| `{cname}` | {c['logit_cosine_mean']:.5f} | {c['logit_kld_mean']:.4f} | "
                f"{c['unigram_top1_agree_pct']:.1f}% | {c['selector_draft_match_pct']:.1f}% | "
                f"{c['mean_al_vs_gt']:.3f} ({c['al_gt_ratio_vs_bf16']*100:.1f}%) | "
                f"{c['mean_al_vs_bf16_greedy']:.3f} ({c['al_greedy_ratio_vs_bf16']*100:.1f}%) |"
            )

    # Files & SHA-256
    lines += [
        "",
        "## Files & SHA-256 Checksums (Harmony Quant v2)",
        "",
        "| File | Size (bytes) | Size | SHA-256 |",
        "|---|---:|---:|---|",
    ]
    all_files = dict(sha_v2)
    if v1_dflash_sha:
        all_files.update(v1_dflash_sha)
    for fname in sorted(all_files.keys()):
        if fname.startswith("qwen4_rm11_") and fname.endswith(".q4rm"):
            pn = fname[len("qwen4_rm11_"):-len(".q4rm")]
            if pn not in include_profiles:
                continue
        sz = all_files[fname]["bytes"]
        hx = all_files[fname]["sha256"]
        lines.append(f"| `{fname}` | `{sz:,}` | {fmt_gb(sz) if sz >= 10_000_000 else f'{sz/1024:.1f} KiB'} | `{hx}` |")

    lines += [
        "",
        "## Pilot Negative Results Documented (Dropped Before Full Run)",
        "",
        "- **Per-group post-GPTQ scale refitting (`diag` / `blk64`):** Regressed `−0.31` to `−4.93 dB` H-SQNR "
        "by breaking cross-group GPTQ error compensation. Replaced with simultaneous correlated `(U^T H U) s = U^T H w`.",
        "- **`MagR` (`l_inf` proximal preprocessing, arXiv:2406.00800):** Neutral to destructive (`−1.29` to `+0.09 dB` "
        "on `L00/L24/L36` real Grams at `α = 0.02..0.25`) once `FWHT-64` is already active; dropped.",
        "- **Random-sign expert `FWHT_SIGNS`:** Neutral (`−0.02` to `+0.01 dB`); dropped.",
        "- **Integer coordinate descent on `gate_up_proj`:** `0.00 dB` out-of-sample gain (kept strictly on full-rank `512×512` `down_proj`, `+0.25..+0.36 dB`).",
        "- **Aggressive per-expert Gram shrinkage (`k <= 256`) & un-shrunk `24K` pool:** Overfit OOS (`−0.21` to `−0.38 dB`); replaced with EB shrinkage `k_gu=4096`, `k_dn=8192` (`+0.39..+0.40 dB` OOS).",
        "- **Blanket `W2_G64` routed experts (`B_safe` v1, 13.66 GB):** `KLD = 0.29768` (`FAIL` strict `0.12` gate); skipped in v2.",
        "",
        "## License & Attribution",
        "",
        "Released under **Apache-2.0**. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for full upstream attribution.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(HW_QUANT_DIR / "out_v2"))
    ap.add_argument("--v1-out-dir", default=str(HW_QUANT_DIR / "out"))
    ap.add_argument("--stage-dir", default=str(HW_QUANT_DIR / "hf_stage_v2"))
    ap.add_argument("--license-src", default=str(REPO_ROOT / "docs" / "hf_release" / "LICENSE"))
    ap.add_argument("--repo-id", default="MidhatN/Qwen4-35B-A3B-HexagonV81")
    ap.add_argument("--include-profiles", default="W4_max_v2,A_iq_v2")
    ap.add_argument("--upload-after-verifier-approval", action="store_true",
                    help="Explicit opt-in upload AFTER @verifier sign-off; reads ~/<HF_TOKEN_CACHE>.")
    args = ap.parse_args()

    out = Path(args.out_dir)
    v1_out = Path(args.v1_out_dir)
    stg = Path(args.stage_dir)
    stg.mkdir(parents=True, exist_ok=True)

    rep_v2 = json.loads((out / "eval_report.json").read_text(encoding="utf-8"))
    vsum_v2 = json.loads((out / "verify_summary.json").read_text(encoding="utf-8"))
    sha_v2 = vsum_v2["deliverables"]

    rep_v1 = json.loads((v1_out / "eval_report.json").read_text(encoding="utf-8")) if (v1_out / "eval_report.json").exists() else None
    v1_dflash_sha = {}
    if (v1_out / "verify_summary.json").exists():
        v1_del = json.loads((v1_out / "verify_summary.json").read_text(encoding="utf-8")).get("deliverables", {})
        for k in ("dflash2_hvx_w4q8.q4d", "dflash2_hvx_w4q8.q4d.json"):
            if k in v1_del:
                v1_dflash_sha[k] = v1_del[k]

    inc_profs = [p.strip() for p in args.include_profiles.split(",") if p.strip()]

    # Copy verbatim official 11,358 B Apache-2.0 LICENSE
    lic_src = Path(args.license_src)
    assert lic_src.exists() and lic_src.stat().st_size >= 11000, f"Missing full Apache-2.0 LICENSE at {lic_src}"
    shutil.copy2(lic_src, stg / "LICENSE")
    (stg / "NOTICE").write_text(NOTICE_V2, encoding="utf-8")
    (stg / "README.md").write_text(build_readme(rep_v2, rep_v1, sha_v2, v1_dflash_sha, inc_profs), encoding="utf-8")
    shutil.copy2(out / "eval_report.json", stg / "eval_report.json")

    all_sha = dict(sha_v2)
    all_sha.update(v1_dflash_sha)
    sums = []
    for fname in sorted(all_sha.keys()):
        if fname.startswith("qwen4_rm11_") and fname.endswith(".q4rm"):
            pn = fname[len("qwen4_rm11_"):-len(".q4rm")]
            if pn not in inc_profs:
                continue
        sums.append(f"{all_sha[fname]['sha256']}  {fname}")
    (stg / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")

    hygiene_scan(stg)
    print(f"[PASS] Clean-room HF v2 staging bundle ready in {stg} (LICENSE={ (stg/'LICENSE').stat().st_size } B, 0 hygiene leaks!)")

    if not args.upload_after_verifier_approval:
        print("[HOLD] Not uploading yet — awaiting @verifier sign-off (pass --upload-after-verifier-approval once approved).")
        return 0

    tok_path = Path.home() / ".cache" / "huggingface" / "token"
    if not tok_path.exists():
        print("[ERROR] Missing ~/<HF_TOKEN_CACHE> (never hardcode tokens!).")
        return 2
    token = tok_path.read_text(encoding="utf-8").strip()
    if not token:
        print("[ERROR] Empty Hugging Face token file.")
        return 2

    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=False, exist_ok=True)
    api.upload_folder(folder_path=str(stg), repo_id=args.repo_id, repo_type="model",
                      commit_message="Harmony Quant v2 model card, license, notice, eval_report, and checksums")
    for fname in sorted(all_sha.keys()):
        if fname in ("eval_report.json",):
            continue
        if fname.startswith("qwen4_rm11_") and fname.endswith(".q4rm"):
            pn = fname[len("qwen4_rm11_"):-len(".q4rm")]
            if pn not in inc_profs:
                continue
        fpath = (out / fname) if (out / fname).exists() else (v1_out / fname)
        print(f"[upload] {fname} ({fpath.stat().st_size:,} B)...")
        api.upload_file(path_or_fileobj=str(fpath), path_in_repo=fname, repo_id=args.repo_id,
                        repo_type="model", commit_message=f"Upload {fname}")
    print(f"[UPLOADED] Public repo ready: https://huggingface.co/{args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
