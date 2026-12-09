#!/usr/bin/env python3
"""colab_v4_fitq_pilot.py — Rule #1 Real-Data Ceiling 5-Minute A100 Pilot for Harmony Quant v4.

Head-to-head comparison on REAL `Qwen/Qwen4-35B-A3B` BF16 layers:
  - `L00` (entry layer, raw down peak/RMS 55.78x)
  - `L15` (worst SwiGLU spike layer, raw down peak/RMS 133.91x per flash-hadamard outliers_gh200.json!)
  - `L24` (deep residual cosine trough)
  - `L36` (cliff outlier layer, explicitly pins expert `e=17`!)

Compares:
  - Baseline: Harmony v3 live `fnt_i8_4mpy` (`k=4` = 2.031 bpw, `k=5` = 2.531 bpw, `FWHT-64 q4rm`)
  - Candidate: Clean-room `FITQ SyAv` (`t2` = 2.008/2.033 bpw, `t2p5` = 2.508/2.533 bpw, `t3` = 3.008/3.033 bpw)
    and `FWHT-128` vs full `FWHT-512` (both right-only `rot_out=1` and two-sided `rot_out=128` with
    per-expert `out_signs` — NEVER shared per FITQ Issue #1!).
  - Metrics: `H_in` weighted proxy SQNR/MSE, two-sided `H_in + diag(H_out)` proxy SQNR/MSE (using
    diagonal downstream curvature estimated from next-norm / output row energy when `H_out` file absent),
    per-expert worst-tail objective `0.7 * max_mse + 0.3 * mean_mse`, and exact bpw incl. metadata.
  - Emits explicit `GO_FITQ_V4` / `GO_FWHT512_FNTI8_HYBRID` / `NO_GO_STAY_V3` verdict!

DO NOT run automatically from offline workers; dispatch on an idle A100 40/80GB with real HF access.
Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0.

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
import tarfile
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

THIS_DIR = Path(__file__).resolve().parent
V3_DIR = THIS_DIR.parent / "v3"
sys.path.insert(0, str(THIS_DIR))
if V3_DIR.exists():
    sys.path.insert(0, str(V3_DIR))

import fitq_syav_codecs as fq  # noqa: E402


def load_radgram2_bytes(raw: bytes, device: torch.device):
    """Self-contained loader for gostar77/qwen4-35b-a3b-hessians radgram2 `.bin` files."""
    if V3_DIR.exists():
        try:
            from colab_v3_pilot import load_radgram2_bytes as _v3_load
            return _v3_load(raw, device)
        except Exception:
            pass
    import struct
    magic = raw[:8]
    if magic.startswith(b"RADGRAM"):
        ver, dim, nrows = struct.unpack_from("<IIQ", raw, 8)
        mat = np.frombuffer(raw, dtype=np.float32, count=dim * dim, offset=24).reshape(dim, dim).copy()
        return torch.from_numpy(mat).to(device), int(nrows)
    raise ValueError(f"Unrecognized gram header: {magic!r}")


def worst_tail_obj(mses: List[float]) -> float:
    """FITQ-style worst-case-heavy aggregation: 0.7 * max + 0.3 * mean."""
    return 0.7 * float(max(mses)) + 0.3 * float(np.mean(mses))


def rel_mse(W: torch.Tensor, W_dq: torch.Tensor, H_in: torch.Tensor, h_out: Optional[torch.Tensor] = None) -> float:
    return 10.0 ** (-fq.h_sqnr_db(W, W_dq, H_in, h_out) / 10.0)


def main() -> int:
    ap = argparse.ArgumentParser(description="Harmony v4 FITQ SyAv vs FNT-i8 Rule #1 Real-Data Pilot")
    ap.add_argument("--layers", default="0,15,24,36", help="Comma-separated layers (default 0,15,24,36)")
    ap.add_argument("--n-experts", type=int, default=4, help="Experts per layer (pins e=17 on L36)")
    ap.add_argument("--codes", default="t2,t2p5,t3", help="FITQ codes to benchmark")
    ap.add_argument("--beam", type=int, default=32, help="Tail-biting beam width for FITQ")
    ap.add_argument("--warm-steps", type=int, default=16, help="Circular warmup steps before seam pin")
    ap.add_argument("--branch-cap", type=int, default=256, help="Branch cap per beam state (256=exact t2)")
    ap.add_argument("--fnt-n-scales", type=int, default=3, help="Scale grid size for fair FNT-i8 baseline")
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--damp-form", default="mean", choices=("mean", "median"))
    ap.add_argument("--blend-alpha", type=float, default=0.85, help="FITQ PR #10 Rg/Hall shrinkage weight")
    ap.add_argument("--model-repo", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--gram-repo", default="gostar77/qwen4-35b-a3b-hessians")
    ap.add_argument("--cache-dir", default="/tmp/harmony_v4_pilot")
    ap.add_argument("--out-json", default="/content/v4_fitq_pilot_report.json")
    ap.add_argument("--skip-fnt-baseline", action="store_true")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gname = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    codes = [x.strip() for x in args.codes.split(",") if x.strip()]
    os.makedirs(args.cache_dir, exist_ok=True)

    fnt = None
    if not args.skip_fnt_baseline:
        import fnt_codecs as _fc  # type: ignore
        _fc.try_load_cuda_viterbi(verbose=True)
        fnt = _fc

    print(f"=== HARMONY v4 RULE #1 PILOT | {gname} | layers={layers} | n_exp={args.n_experts} | "
          f"codes={codes} | beam={args.beam} | damp={args.damp}({args.damp_form}) ===", flush=True)

    idx_p = hf_hub_download(args.model_repo, "model.safetensors.index.json", local_dir=args.cache_dir)
    wmap: Dict[str, str] = json.load(open(idx_p))["weight_map"]

    configs_gu = [(c, ri, ro) for c in codes for (ri, ro) in ((128, 1), (512, 128))]
    configs_dn = [(c, ri, ro) for c in codes for (ri, ro) in ((128, 1), (512, 1), (512, 128))]

    agg: Dict[str, Dict[str, List[float]]] = {}
    per_layer: Dict[str, dict] = {}
    t_all = time.time()

    def rec_metric(tag: str, sq_in: float, mse_in: float, sq_2s: float, mse_2s: float) -> None:
        d = agg.setdefault(tag, {"sq_in": [], "mse_in": [], "sq_2s": [], "mse_2s": []})
        d["sq_in"].append(sq_in); d["mse_in"].append(mse_in)
        d["sq_2s"].append(sq_2s); d["mse_2s"].append(mse_2s)

    for l in layers:
        step = max(1, 256 // args.n_experts)
        exps = [i * step for i in range(args.n_experts)]
        if l == 36 and 17 not in exps:
            exps[-1] = 17
        k_gu = f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"
        k_dn = f"model.language_model.layers.{l}.mlp.experts.down_proj"
        sh_gu = hf_hub_download(args.model_repo, wmap[k_gu], local_dir=args.cache_dir)
        sh_dn = hf_hub_download(args.model_repo, wmap[k_dn], local_dir=args.cache_dir)
        g_gu_p = hf_hub_download(args.gram_repo, f"grams/gram.r0.blk.{l}.ffn_gate_up_exps.bin", repo_type="dataset", local_dir=args.cache_dir)
        g_dn_p = hf_hub_download(args.gram_repo, f"grams/gram.r0.blk.{l}.ffn_down_exps.bin", repo_type="dataset", local_dir=args.cache_dir)
        g_tar_p = hf_hub_download(args.gram_repo, f"grams/experts/blk.{l}.ffn_down_exps.tar", repo_type="dataset", local_dir=args.cache_dir)

        with safe_open(sh_gu, framework="pt", device="cpu") as sf:
            W_gu_all = sf.get_tensor(k_gu)
        with safe_open(sh_dn, framework="pt", device="cpu") as sf:
            W_dn_all = sf.get_tensor(k_dn)
        H_gu, _ = load_radgram2_bytes(open(g_gu_p, "rb").read(), dev)
        H_dn_pool, _ = load_radgram2_bytes(open(g_dn_p, "rb").read(), dev)
        pe_raw: Dict[int, bytes] = {}
        with tarfile.open(g_tar_p, "r") as tf:
            for mem in tf.getmembers():
                m_e = re.search(r"ffn_down_exps\.(\d+)\.bin$", mem.name)
                if m_e and int(m_e.group(1)) in exps:
                    pe_raw[int(m_e.group(1))] = tf.extractfile(mem).read()

        l_res: Dict[str, dict] = {"experts": exps, "gate_up": {}, "down": {}}
        in_sg_gu = fq.deterministic_rademacher(2048, f"L{l}:gu:in", dev)  # shared across gate_up group
        for e in exps:
            wgu = W_gu_all[e].float()
            wdn = W_dn_all[e].float()
            if wgu.shape == (2048, 1024):
                wgu = wgu.T.contiguous()
            if wdn.shape == (512, 2048):
                wdn = wdn.T.contiguous()
            wgu, wdn = wgu.to(dev), wdn.to(dev)

            He = H_dn_pool.clone()
            if e in pe_raw:
                Ht, nr = load_radgram2_bytes(pe_raw[e], dev)
                if nr >= 64:
                    alpha = args.blend_alpha * min(1.0, nr / 4096.0)
                    fq.blend_expert_hessian_inplace(Ht, H_dn_pool, alpha=alpha)
                    He = Ht

            # Output-channel curvature proxy H_out_diag for two-sided check:
            # For gate_up, row energy weighted by downstream down_proj H_in column trace;
            # For down_proj, variance-stabilized row L2 leverage (uniform fallback if exact grad H_out absent).
            ho_gu_half = torch.diagonal(He).float().clamp(min=1e-6)
            ho_gu = torch.cat([ho_gu_half, ho_gu_half], dim=0)
            ho_dn = wdn.pow(2).mean(dim=1).sqrt().clamp(min=1e-6)

            # Live v3 FNT-i8 baseline (k=4, 5, 6 w/ FWHT-64 q4rm)
            if fnt is not None:
                for k in (4, 5, 6):
                    _, _, dqg = fnt.quantize_matrix_fnt_ldlq(
                        wgu, H_gu, "fnt_i8_4mpy", k, fwht_size=64, sign_mode="q4rm",
                        damp=args.damp, damp_form=args.damp_form, n_scales=args.fnt_n_scales, warm_a=32, warm_b=32,
                    )
                    tag_g = f"gu:fnt_i8_k{k}_h64"
                    si, s2 = fq.h_sqnr_db(wgu, dqg, H_gu), fq.h_sqnr_db(wgu, dqg, H_gu, ho_gu)
                    rec_metric(tag_g, si, 10**(-si/10), s2, 10**(-s2/10))
                    l_res["gate_up"].setdefault(tag_g, []).append(round(si, 3))

                    _, _, dqd = fnt.quantize_matrix_fnt_ldlq(
                        wdn, He, "fnt_i8_4mpy", k, fwht_size=64, sign_mode="q4rm",
                        damp=args.damp, damp_form=args.damp_form, n_scales=args.fnt_n_scales, warm_a=32, warm_b=32,
                    )
                    tag_d = f"dn:fnt_i8_k{k}_h64"
                    si, s2 = fq.h_sqnr_db(wdn, dqd, He), fq.h_sqnr_db(wdn, dqd, He, ho_dn)
                    rec_metric(tag_d, si, 10**(-si/10), s2, 10**(-s2/10))
                    l_res["down"].setdefault(tag_d, []).append(round(si, 3))

                # Isolate FWHT-512 vs FWHT-64 rotation gain on down_proj inside FNT-i8 itself (k=4, 5)
                in_sg_512 = fq.deterministic_rademacher(512, f"L{l}:e{e}:dn:in512", dev)
                wdn_r = fq.apply_fwht_cols(wdn, 512, in_sg_512)
                He_r = fq.rotate_gram_cols(He, 512, in_sg_512)
                for k in (4, 5):
                    _, _, dqr = fnt.quantize_matrix_fnt_ldlq(
                        wdn_r, He_r, "fnt_i8_4mpy", k, fwht_size=0, sign_mode="none",
                        damp=args.damp, damp_form=args.damp_form, n_scales=args.fnt_n_scales, warm_a=32, warm_b=32,
                    )
                    dqd5 = fq.inv_fwht_cols(dqr, 512, in_sg_512)
                    tag_d = f"dn:fnt_i8_k{k}_h512"
                    si, s2 = fq.h_sqnr_db(wdn, dqd5, He), fq.h_sqnr_db(wdn, dqd5, He, ho_dn)
                    rec_metric(tag_d, si, 10**(-si/10), s2, 10**(-s2/10))
                    l_res["down"].setdefault(tag_d, []).append(round(si, 3))

            # FITQ SyAv candidates (per-expert out_signs — NEVER shared!)
            for c, ri, ro in configs_gu:
                rg = fq.fitq_quantize_matrix_ldlq(
                    wgu, H_gu, c, rot_in=ri, rot_out=ro, in_signs=in_sg_gu, h_out_diag=ho_gu,
                    damp=args.damp, damp_form=args.damp_form, beam=args.beam,
                    warm_steps=args.warm_steps, branch_cap=args.branch_cap, seed_tag=f"L{l}:e{e}:gu",
                )
                tag_g = f"gu:fitq_{c}_r{ri}x{ro}"
                si, s2 = fq.h_sqnr_db(wgu, rg["W_dq"], H_gu), fq.h_sqnr_db(wgu, rg["W_dq"], H_gu, ho_gu)
                rec_metric(tag_g, si, 10**(-si/10), s2, 10**(-s2/10))
                l_res["gate_up"].setdefault(tag_g, []).append(round(si, 3))

            for c, ri, ro in configs_dn:
                rd = fq.fitq_quantize_matrix_ldlq(
                    wdn, He, c, rot_in=ri, rot_out=ro, h_out_diag=ho_dn,
                    damp=args.damp, damp_form=args.damp_form, beam=args.beam,
                    warm_steps=args.warm_steps, branch_cap=args.branch_cap, seed_tag=f"L{l}:e{e}:dn",
                )
                tag_d = f"dn:fitq_{c}_r{ri}x{ro}"
                si, s2 = fq.h_sqnr_db(wdn, rd["W_dq"], He), fq.h_sqnr_db(wdn, rd["W_dq"], He, ho_dn)
                rec_metric(tag_d, si, 10**(-si/10), s2, 10**(-s2/10))
                l_res["down"].setdefault(tag_d, []).append(round(si, 3))

            del wgu, wdn, He
        per_layer[f"L{l:02d}"] = l_res
        print(f"[L{l:02d}] done (exps={exps}) in {time.time()-t_all:.1f}s elapsed", flush=True)
        for fp in (g_gu_p, g_dn_p, g_tar_p):
            if os.path.exists(fp):
                os.remove(fp)
        del W_gu_all, W_dn_all, H_gu, H_dn_pool, pe_raw
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    summary = {}
    print("\n=== AGGREGATE REAL-TENSOR PILOT RESULTS (L00, L15, L24, L36) ===")
    print(f"  {'Tag':24s} | {'EffBPW':>6s} | {'H_in dB':>7s} | {'2S dB':>7s} | {'0.7max+0.3mean MSE':>18s}")
    for tag in sorted(agg.keys()):
        d = agg[tag]
        is_dn = tag.startswith("dn:")
        if "fnt_i8_k" in tag:
            k = int(tag.split("fnt_i8_k")[1].split("_")[0])
            bpw = (k / 2.0) + (16.0 / 512.0)
        else:
            cname = tag.split("fitq_")[1].split("_")[0]
            ro = int(tag.split("x")[1])
            bpw = fq.CODE_SPECS[cname]["bpw"] + fq.overhead_bpw(2048 if is_dn else 512, 512 if is_dn else 2048,
                                                                shared_in_signs=not is_dn, include_out_signs=(ro > 1))
        m_in = float(np.mean(d["sq_in"]))
        m_2s = float(np.mean(d["sq_2s"]))
        wt = worst_tail_obj(d["mse_2s"])
        summary[tag] = {"eff_bpw": round(bpw, 4), "mean_hin_db": round(m_in, 3),
                        "mean_2s_db": round(m_2s, 3), "worst_tail_mse_2s": round(wt, 6)}
        print(f"  {tag:24s} | {bpw:6.4f} | {m_in:7.3f} | {m_2s:7.3f} | {wt:18.6f}")

    # Clear Rule #1 GO / NO-GO gate at 2.0 bpw (V4_fitq_ram10g operating point!)
    verdict = {"decision": "NO_BASELINE"}
    if "dn:fnt_i8_k4_h64" in summary and "dn:fitq_t2_r512x128" in summary:
        d_dn = summary["dn:fitq_t2_r512x128"]["mean_hin_db"] - summary["dn:fnt_i8_k4_h64"]["mean_hin_db"]
        d_gu = summary["gu:fitq_t2_r512x128"]["mean_hin_db"] - summary["gu:fnt_i8_k4_h64"]["mean_hin_db"]
        d_rot = summary["dn:fitq_t2_r512x128"]["mean_hin_db"] - summary["dn:fitq_t2_r128x1"]["mean_hin_db"]
        d_fnt_rot = summary["dn:fnt_i8_k4_h512"]["mean_hin_db"] - summary["dn:fnt_i8_k4_h64"]["mean_hin_db"]
        avg_gain = (2.0 * d_gu + d_dn) / 3.0
        # GO_FITQ_V4 if >= +0.35 dB equal-bpw over live FNT-i8 k=4 h64 (OR >= 0.0 dB w/ lower worst-tail MSE)
        wt_ratio = summary["dn:fitq_t2_r512x128"]["worst_tail_mse_2s"] / max(summary["dn:fnt_i8_k4_h64"]["worst_tail_mse_2s"], 1e-12)
        if avg_gain >= 0.35 or (avg_gain >= 0.0 and wt_ratio <= 0.85):
            dec = "GO_FITQ_V4"
        elif d_fnt_rot >= 0.35:
            dec = "GO_FWHT512_FNTI8_HYBRID"
        else:
            dec = "NO_GO_STAY_V3"
        verdict = {
            "decision": dec,
            "t2_vs_fnti8k4_gu_db": round(d_gu, 3),
            "t2_vs_fnti8k4_dn_db": round(d_dn, 3),
            "t2_vs_fnti8k4_weighted_db": round(avg_gain, 3),
            "dn_r512x128_vs_r128x1_db": round(d_rot, 3),
            "dn_fnti8_h512_vs_h64_db": round(d_fnt_rot, 3),
            "dn_worst_tail_mse_ratio": round(wt_ratio, 4),
            "gate_rule": "GO_FITQ_V4 iff weighted_gain >= +0.35 dB OR (gain >= 0.0 dB & worst_tail_mse_ratio <= 0.85)",
        }
    print(f"\n=== VERDICT: {json.dumps(verdict, indent=2)} ===", flush=True)
    report = {
        "version": "Harmony-v4-FITQ-Pilot",
        "device": gname,
        "args": vars(args),
        "elapsed_sec": round(time.time() - t_all, 1),
        "aggregate": summary,
        "verdict": verdict,
        "per_layer": per_layer,
    }
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[SAVED] {args.out_json} in {report['elapsed_sec']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
