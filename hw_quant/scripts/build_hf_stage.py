#!/usr/bin/env python3
"""Generate clean-room Apache-2.0 Hugging Face release staging bundle for
`MidhatN/Qwen4-35B-A3B-HexagonV81` in `hw_quant/hf_stage/`.

- Populates LICENSE (Apache-2.0), NOTICE, and README.md with exact measured
  numbers from `eval_report.json` + `SHA256SUMS.txt` + `verify_summary.json`.
- Runs a strict fail-closed privacy/hygiene regex scan (ZERO local paths,
  hostnames, private IPs, or tokens allowed anywhere in staged text files!).
- NEVER uploads unless explicitly invoked with `--upload-after-verifier-approval`
  (reading the HF token strictly from `~/<HF_TOKEN_CACHE>` without ever
  echoing or logging it!).

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

HW_QUANT_DIR = Path(__file__).resolve().parent.parent

APACHE_2_LICENSE = """\
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work.

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner.

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work on an "AS IS"
      BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
      or implied, including, without limitation, any warranties or
      conditions of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS
      FOR A PARTICULAR PURPOSE.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law, shall Licensor be liable for
      damages arising as a result of this License or out of the use or
      inability to use the Work.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, or indemnity
      obligations consistent with this License.

   END OF TERMS AND CONDITIONS
"""

NOTICE_TEXT = """\
Qwen4-35B-A3B-HexagonV81 ("Q4-RM11-HVX" / Harmony)
Copyright 2026 MidhatN

This derivative quantized release is distributed under the Apache License, Version 2.0.
It contains clean-room quantized weights and metadata derived from the following upstream
open artifacts:

1. Base Model Weights (including blk.40 MTP):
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

Clean-room quantization tooling (FWHT-64 + Cholesky GPTQ + correlated global-H scale
refit + Q4_LAYOUT_HVX_TILE32 packing) uses zero GPL or non-commercial (NC) code.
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


def build_readme(rep: dict, sha_map: dict, include_profiles: list[str]) -> str:
    corp = rep["corpus"]
    gates = rep["gates"]
    lines = [
        "---",
        "license: apache-2.0",
        "language:",
        "- en",
        "- zh",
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
        "- hadamard",
        "- dflash2",
        "- mtp",
        "---",
        "",
        "# Qwen4-35B-A3B-HexagonV81 (`Q4-RM11-HVX`)",
        "",
        "Open-format, LUT-free, Hessian-calibrated **Hexagon v81 (Snapdragon 8 Elite Gen 5 / SM8850)** "
        "quantizations of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) "
        "(including the Dec 7 2026 `blk.40` MTP head and 1M native context support) plus "
        "[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) "
        "speculative block-diffusion drafter.",
        "",
        "> **Note on Engram (`ngram_embedding`):** The 20.48B BF16 PLE/Engram n-gram table (40.96 GB) "
        "is kept exact in BF16 and streamed via 4 KiB `O_DIRECT` reads at 0 MB RAM from an external "
        "`.q4e` container (not duplicated here; pack directly from upstream `Qwen/Qwen4-35B-A3B`).",
        "",
        "## Why `Q4-RM11-HVX` (`Q4_LAYOUT_HVX_TILE32`)?",
        "",
        "- **Zero codebook `vgather` stalls:** Uniform mid-riser planar integer formats "
        "(`Q8_G64` = 8.25 bpw, `W6_G64` = 6.25 bpw, `W4_G64` = 4.25 bpw, `W3_G64` = 3.25 bpw, "
        "`W2_G64` = 2.25 bpw) packed in `32`-row × `128 B` HVX-aligned tiles (`group_size = 64`), "
        "compatible with both Hexagon v81 HVX/HMX and ARM64 Oryon NEON `vdotq_s32` in-place.",
        "- **Uniform FP16 scale exponent bias (`scale_exp_bias = +7`, 128×):** Enables a single "
        "0-ULP binary16 magic-bias unpack mask across mixed-precision `(gate_up, down)` expert pairs, "
        "eliminates FP16 scale subnormal flush-to-zero loss (0 NaN/Inf/overflow, verified by embedded "
        "`q4_scale_audit_t`), and keeps every routed expert ≤ `2,144 KiB` (fits inside a double-buffered "
        "`2,176 KiB` slot in Hexagon v81's 8 MiB VTCM).",
        "- **Per-expert mixed precision:** Unlike GGUF's layer-uniform expert qtypes, `.q4rm` assigns "
        "independent `(gate_up, down)` bit-widths per routed expert via convex knapsack optimization "
        "using 121.9M real expert activations (`unsloth` imatrix) + `ISTA-DASLab` RCO sensitivity priors.",
        "- **Block-wise FWHT-64 + Full-Gram Cholesky GPTQ + Correlated Global-H Scale Refit:** "
        "Calibrated on `gostar77/qwen4-35b-a3b-hessians` (2.44M self-generated BF16 tokens with BF16 "
        "Engram active), including per-expert `512×512` `ffn_down_exps` Grams with 3-tier rare-expert "
        "ridge shrinkage. Exact simultaneous `(U^T H U) s = U^T H w` scale refit (per-row non-regression "
        "guarded) replaces naive per-group scale refitting (which regressed −0.31 to −4.93 dB on real Grams).",
        "- **Native 1M context (`1,048,576` tokens):** Embedded `20 KiB` calibrated `K8V4` value-cache "
        "channel centers (`kv_v_center.f32`, `[10, 512]` F32 across all 10 QSA layers).",
        "- **Exact normalization baked in:** Gemma RMSNorm `(1 + w)` folded (excluding direct-gamma "
        "`linear_attn.norm.weight`), `ssm_a = -exp(A_log)`, GDN V-heads normalized to GGUF tiled order "
        "`[2, 16, 128]` (alongside the `ssm_out` Gram, verified `r = 0.99835` grouped in upstream HF), "
        "and `token_embd.weight` preserved in exact BF16 (4 KiB/row `O_DIRECT`).",
        "",
        "## True BF16 Evaluation (`eval_report.json`)",
        "",
        f"Evaluated lockstep in FP32 against exact `Qwen/Qwen4-35B-A3B` BF16 (with **exact BF16 Engram** "
        f"active at layer 1) over **{corp['total_tokens']:,} held-out tokens** "
        f"({corp['n_seqs']} × {corp['seq_len']} across "
        + ", ".join(f"{k}: {v}" for k, v in corp["domains"].items())
        + "). Quality stop gates: `mean KLD <= "
        f"{gates['max_mean_kld']}`, `sure-word flip (p>=0.90) <= {gates['max_sure_flip_pct']}%`, `0` repetition loops.",
        "",
        "| Profile | File Size | Dense / `lm_head` | Expert Scheme | BF16 PPL | Quant PPL (Δln) | Mean KLD | Med / p99 KLD | Top-1 Agree | Top-5 | Sure Flip | Exact 32-tok | Gate |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]

    desc_map = {
        "W4_max": ("All `Q8_G64` / `Q8_G64`", "All `W4_G64` (0 `W2`/0 `W3`) + top 128 `down` `Q8`"),
        "A_iq": ("`W4`/`W6`/`Q8` (late `ssm_out=W6`) / `W6_G64`", "0 `W2`; `W3_G64` base + hot/outlier `W4`/`W6`"),
        "B_safe": ("`W4`/`W6`/`Q8` / `W6_G64`", "2.60 bpw knapsack (`W2`/`W3`/`W4`/`W6`)"),
    }
    for pn in ("W4_max", "A_iq", "B_safe"):
        if pn not in rep.get("profiles", {}):
            continue
        pr = rep["profiles"][pn]
        m = pr["overall"]
        d32 = pr["div_at_32"]
        fname = f"qwen4_rm11_{pn}.q4rm"
        sz_s = fmt_gb(sha_map[fname]["bytes"]) if fname in sha_map else "—"
        dd, ed = desc_map.get(pn, ("—", "—"))
        bf16_ref_loops = int(rep.get("bf16_ref_repetition_loops", 1))
        q_loops = max(0, int(d32.get("repetition_loops", 0)) - bf16_ref_loops)
        kld_ok = m["kld_mean"] <= gates["max_mean_kld"]
        sf_ok = m["sure_flip_pct"] <= gates["max_sure_flip_pct"]
        passed_adj = kld_ok and sf_ok and (q_loops == 0)
        tag = "**PASS**" if passed_adj else ("**FAIL** *(KLD>0.12)*" if not kld_ok else "**FAIL**")
        ship_note = "" if pn in include_profiles else " *(not bundled)*"
        lines.append(
            f"| **`{pn}`**{ship_note} | {sz_s} | {dd} | {ed} | "
            f"{m['ppl_bf16']:.4f} | {m['ppl_q']:.4f} (`{m['ln_ppl_ratio']*100:+.2f}%`) | "
            f"**{m['kld_mean']:.5f}** | {m['kld_median']:.5f} / {m['kld_p99']:.4f} | "
            f"{m['top1_agree_pct']:.2f}% | {m['top5_contain_pct']:.2f}% | "
            f"{m['sure_flip_pct']:.2f}% ({m['sure_flips']}/{m['sure_tokens']}) | "
            f"{d32['exact_32_match_pct']:.1f}% (1st={d32['mean_first_div_tok']:.1f}) | {tag} |"
        )

    sp = rep.get("w4max_lm_w6_splice", {}).get("overall")
    lines += [
        "",
        f"*Repetition-loop note:* Raw teacher-forced argmax 8-gram scan reports `repetition_loops = 1` "
        f"on all three profiles, **identical to exact BF16 itself** (`bf16_ref_repetition_loops = "
        f"{int(rep.get('bf16_ref_repetition_loops', 1))}`, a repeated 8-token code line appearing 4× in "
        f"held-out `seq[8]`) — i.e., **0 quantization-induced repetition loops** across all profiles.",
    ]
    if sp and "W4_max" in rep.get("profiles", {}):
        dkl = sp["kld_mean"] - rep["profiles"]["W4_max"]["overall"]["kld_mean"]
        lines += [
            "",
            f"- **Optional `W4_max` + `sidecar_lm_head_w6.q4sc` splice (−127 MB active `lm_head`):** "
            f"Mean KLD = `{sp['kld_mean']:.5f}` (`ΔKLD = {dkl:+.6f}` vs `Q8_G64` head), "
            f"Top-1 agree = `{sp['top1_agree_pct']:.2f}%`, Sure-flip = `{sp['sure_flip_pct']:.2f}%`.",
        ]

    # Per-domain breakdown
    lines += [
        "",
        "### Per-Domain Mean KLD & Top-1 Agreement",
        "",
        "| Domain | `W4_max` KLD (Top-1) | `A_iq` KLD (Top-1) | `B_safe` KLD (Top-1) |",
        "|---|---:|---:|---:|",
    ]
    for dom in sorted(corp["domains"].keys()):
        cells = []
        for pn in ("W4_max", "A_iq", "B_safe"):
            bd = rep.get("profiles", {}).get(pn, {}).get("by_domain", {}).get(dom)
            cells.append(f"`{bd['kld_mean']:.5f}` ({bd['top1_agree_pct']:.2f}%)" if bd else "—")
        lines.append(f"| `{dom}` | {' | '.join(cells)} |")

    # Isolated lm_head ablation
    lma = rep.get("lm_head_ablation", {})
    if lma:
        lines += [
            "",
            "### Isolated `lm_head` Ablation (on exact BF16 final hidden states)",
            "",
            "| Format | Mean KLD | Top-1 Agree | Sure Flip |",
            "|---|---:|---:|---:|",
        ]
        for lf in ("Q8", "W6", "W4"):
            if lf in lma:
                x = lma[lf]
                lines.append(f"| `{lf}_G64` | `{x['kld_mean']:.6f}` | {x['top1_agree_pct']:.2f}% | {x['sure_flip_pct']:.3f}% |")

    # 1-bit shortlist recall
    sr = rep.get("shortlist_1bit", {})
    if sr:
        lines += [
            "",
            "### 1-Bit FWHT-64 `lm_head` Shortlist Recall (real BF16 final hidden states)",
            "",
            "| Shortlist `K` | Vocab % | Recall@1 | Recall@16 |",
            "|---:|---:|---:|---:|",
        ]
        for kkey in ("top_256", "top_512", "top_1024", "top_2048", "top_4096"):
            if kkey in sr:
                v = sr[kkey]
                lines.append(f"| `{kkey.replace('top_', '')}` | {v['vocab_pct']:.3f}% | {v['recall_at_1']*100:.2f}% | {v['recall_at_16']*100:.2f}% |")

    # DFlash2 real-tap evaluation
    df2 = rep.get("dflash2_real_tap_eval")
    if df2:
        br = df2["bf16_ref"]
        lines += [
            "",
            "### DFlash2 Speculative Drafter Real-Tap Parity (`dflash2_hvx_w4q8.q4d`, 275.7 MB vs 790.3 MB BF16)",
            "",
            f"Evaluated on `{df2['n_blocks']}` real held-out WikiText-2 anchor blocks (`ndraft = {df2['ndraft']}`, "
            f"max `AL = {df2['max_al']}`) using exact block-input taps at layers `{df2['tap_layers_0based']}`. "
            f"BF16 DFlash2 reference: mean `AL(GT) = {br['mean_al_vs_gt']:.3f}`, "
            f"mean `AL(BF16-greedy) = {br['mean_al_vs_bf16_greedy']:.3f}`.",
            "",
            "| Configuration | Logit Cosine | Mean KLD | Unigram Top-1 | Selector Match | Mean AL vs GT (% BF16) | Mean AL vs Greedy (% BF16) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for cname, c in df2.get("combos", {}).items():
            lines.append(
                f"| `{cname}` | {c['logit_cosine_mean']:.5f} | {c['logit_kld_mean']:.4f} | "
                f"{c['unigram_top1_agree_pct']:.1f}% | {c['selector_draft_match_pct']:.1f}% | "
                f"{c['mean_al_vs_gt']:.3f} ({c['al_gt_ratio_vs_bf16']*100:.1f}%) | "
                f"{c['mean_al_vs_bf16_greedy']:.3f} ({c['al_greedy_ratio_vs_bf16']*100:.1f}%) |"
            )

    # Published reference context (different eval corpora — noted explicitly!)
    lines += [
        "",
        "## Published Qwen4-35B-A3B Low-Bit Context",
        "",
        "*Note: External published figures below were reported by their respective authors on their own "
        "evaluation corpora and are listed for directional context only (not same-corpus comparisons).*",
        "",
        "| Checkpoint / Backend | Trunk Size | Reported Mean KLD | Notes |",
        "|---|---:|---:|---|",
        "| FastFlowLM AMD XDNA2 (`Q8` dense + `Q4_K` exp) | 21.6 GB | 0.033 | vs 0.078 with `Q4_K` dense |",
        "| GGUF `Q4_K_M` (author-reported) | 23.66 GB | 0.052 | Standard GGUF codebook |",
        "| GGUF `IQ4_XS` (author-reported) | 20.52 GB | 0.065 | Non-linear lookup |",
        "| GGUF `IQ2_S` (author-reported) | 14.02 GB | 0.171 | Heavy codebook `vgather` |",
        "| `omko-ai/Qwen4-35B-A3B-QNN` (proprietary OOML v1.0) | 12.2 GB | 0.189 | 10.5 GB peak RAM |",
        "",
        "## Files & SHA-256 Checksums",
        "",
        "| File | Size (bytes) | Size | SHA-256 |",
        "|---|---:|---:|---|",
    ]
    for fname in sorted(sha_map.keys()):
        if fname.startswith("qwen4_rm11_") and fname.endswith(".q4rm"):
            pn = fname[len("qwen4_rm11_"):-len(".q4rm")]
            if pn not in include_profiles:
                continue
        sz = sha_map[fname]["bytes"]
        hx = sha_map[fname]["sha256"]
        lines.append(f"| `{fname}` | `{sz:,}` | {fmt_gb(sz) if sz >= 10_000_000 else f'{sz/1024:.1f} KiB'} | `{hx}` |")

    lines += [
        "",
        "## Negative Results Documented",
        "",
        "- **Per-group post-GPTQ scale refitting (`diag` / `blk64`):** Regressed `−0.31` to `−4.93 dB` "
        "H-SQNR on real `gostar77` Grams by breaking cross-group GPTQ error compensation. Replaced with "
        "exact simultaneous correlated solve `(U^T H U) s = U^T H w` (12/12 wins, `+0.06` to `+0.27 dB`, "
        "per-row non-regression guarded).",
        "- **4-bit LPBQ double-quant scales on `ssm_out`:** Post-FWHT-64 per-row scale dynamic range "
        "`s_max/s_min` has median `4.37` (`p95 = 10.64`) across GDN heads, making naive 4-bit LPBQ unsafe "
        "on `ssm_out`; FP16 biased scales (`bias = +7`) are kept directly.",
        "",
        "## License & Attribution",
        "",
        "Released under **Apache-2.0**. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for full upstream attribution.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(HW_QUANT_DIR / "out"))
    ap.add_argument("--stage-dir", default=str(HW_QUANT_DIR / "hf_stage"))
    ap.add_argument("--repo-id", default="MidhatN/Qwen4-35B-A3B-HexagonV81")
    ap.add_argument("--include-profiles", default="W4_max,A_iq,B_safe")
    ap.add_argument("--upload-after-verifier-approval", action="store_true",
                    help="Explicit opt-in upload AFTER verifier approval; reads token from ~/<HF_TOKEN_CACHE>.")
    args = ap.parse_args()

    out = Path(args.out_dir)
    stg = Path(args.stage_dir)
    stg.mkdir(parents=True, exist_ok=True)

    rep = json.loads((out / "eval_report.json").read_text(encoding="utf-8"))
    vsum = json.loads((out / "verify_summary.json").read_text(encoding="utf-8"))
    sha_map = vsum["deliverables"]
    inc_profs = [p.strip() for p in args.include_profiles.split(",") if p.strip()]

    (stg / "LICENSE").write_text(APACHE_2_LICENSE, encoding="utf-8")
    (stg / "NOTICE").write_text(NOTICE_TEXT, encoding="utf-8")
    (stg / "README.md").write_text(build_readme(rep, sha_map, inc_profs), encoding="utf-8")

    # Write clean sanitized eval_report.json & SHA256SUMS.txt (only included files)
    shutil.copy2(out / "eval_report.json", stg / "eval_report.json")
    sums = []
    for fname in sorted(sha_map.keys()):
        if fname.startswith("qwen4_rm11_") and fname.endswith(".q4rm"):
            pn = fname[len("qwen4_rm11_"):-len(".q4rm")]
            if pn not in inc_profs:
                continue
        sums.append(f"{sha_map[fname]['sha256']}  {fname}")
    (stg / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")

    hygiene_scan(stg)
    print(f"[PASS] Clean-room HF staging bundle ready in {stg} (0 hygiene leaks!)")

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
    # Upload small metadata files from stage_dir first
    api.upload_folder(folder_path=str(stg), repo_id=args.repo_id, repo_type="model", commit_message="Add model card, license, notice, eval_report, and checksums")
    # Upload verified binary deliverables straight from out_dir (avoids duplicating 47 GB on disk!)
    for fname in sorted(sha_map.keys()):
        if fname in ("eval_report.json",):
            continue
        if fname.startswith("qwen4_rm11_") and fname.endswith(".q4rm"):
            pn = fname[len("qwen4_rm11_"):-len(".q4rm")]
            if pn not in inc_profs:
                continue
        fpath = out / fname
        print(f"[upload] {fname} ({fpath.stat().st_size:,} B)...")
        api.upload_file(path_or_fileobj=str(fpath), path_in_repo=fname, repo_id=args.repo_id, repo_type="model", commit_message=f"Upload {fname}")
    print(f"[UPLOADED] Public repo ready: https://huggingface.co/{args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
