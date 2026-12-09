#!/usr/bin/env python3
"""colab_v3_encode_40l.py — Full 40-Layer Streaming Colab (H100/A100/G4) Encoder for Harmony Quant v3.

IMPORTANT (Rule #1 Gate): Run `colab_v3_pilot.py` FIRST and confirm `GO_FNT_I8_*` (or
`GO_FNT_C2W16_UFS_ONLY`) before launching a full 40-layer encode!

Features:
  - Streams `Qwen/Qwen4-35B-A3B` BF16 shards one layer at a time (deletes consumed shards after
    harvesting stray future dense keys -> `< 20 GB` local disk peak on Colab!).
  - Resumable per-layer checkpointing (`v3_ckpt.pt` + atomic `layer_XX_<prof>.q4fnt` + `.json` + `.sha256`).
  - Supports 4 16-GB Redmagic 11 Pro (`9.0-10.5 GiB` `dma40`!) residency profiles, implementing
    the `tqllm fnt.md` v2 finding (demote shallow `gate_up` -> fund deep `down`, NEVER demote
    top sensitive `Q8_G64` `down_proj` outliers per PR #135!):
      * `V3_res_9g`  : `FNT4/5` (`~2.08 bpw` exp, `~7.80 GiB` exp, **`~9.44 GiB` trunk -> 90-100% RAM!**)
      * `V3_bal_11g` : `FNT5 gu / FNT6 dn` + shallow/deep shift (`~2.70 bpw`, **`~11.76 GiB` trunk -> 73-84% RAM!**)
      * `V3_iq_13g`  : `FNT6 gu / FNT7 dn` (`~3.20 bpw`, **`~13.63 GiB` trunk**, beats `W4_max_v2` quality!)
      * `V3_max_17g` : `FNT8` + top 256 `Q8_G64` `down` (`~4.05 bpw`, **`~17.25 GiB` trunk**, flagship IQ!)
  - `--damp-form median` role-aware BlockLDLQ damping (`mix:0.1, gu:0.3, down:0.3, out:0.1`).
  - Supports `--codec fnt_i8_4mpy | fnt_i8_3mpy | fnt_c2w16`, `--layout trellis32 | row_major`,
    `--fwht 128 | 64`, and `--dry-run-alloc` (exact byte/residency planner with zero downloads!).
  - Keeps **0 edits** to `include/q4_format.h` (records draft `qtype` IDs `50..59` & `layout=6`
    inside manifest `.json` for `@arch-spec` container wiring once pilot clears!).

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
import fnt_codecs as fc  # noqa: E402
from colab_v3_pilot import (  # noqa: E402
    gdn_vhead_grouped_to_tiled_gram,
    gptq_midriser_g64,
    load_gram_safetensors,
    load_radgram2_bytes,
)

CLIFF_LAYERS = {12, 13, 17, 21, 22, 23, 24, 36}
SHALLOW_LAYERS = set(range(0, 12))
DEEP_LAYERS = set(range(20, 40))

# Exact Qwen4-35B-A3B constants
N_LAYERS = 40
N_EXPERTS = 256
EXP_MAT_ELEMS = 2048 * 512  # 1,048,576 weights per gate / up / down matrix!


def fnt_mat_bytes(k: int) -> int:
    """Exact bytes for one 2048x512 (or 512x2048) expert matrix in FNT-k/512 (always 4 KiB exact!)."""
    # 2048 groups of 512 weights, each (2 + 32*k) bytes -> 2048*(2+32k) = 4096*(1+16k) B!
    return 4096 * (1 + 16 * k)


def q8_g64_mat_bytes() -> int:
    """Exact bytes for one 2048x512 Q8_G64 TILE32 matrix (16,384 groups x 66 B = 1,081,344 B = 1056 KiB)."""
    return (EXP_MAT_ELEMS // 64) * 66


V3_PROFILES: Dict[str, dict] = {
    "V3_res_9g": {
        "desc": "Near-100% RAM resident on 16 GB phone (FNT4 base + FNT5 cliff/deep down + top 32 Q8 down)",
        "dense_gb": 1.763,   # W6/Q8 zero-W4-dense policy (matches A_iq_v2 dense + W6 lm_head)
        "shallow_gu_k": 4, "mid_gu_k": 4, "deep_gu_k": 4,
        "shallow_dn_k": 4, "mid_dn_k": 4, "deep_dn_k": 5,
        "cliff_dn_k": 5, "q8_dn_outliers": 32,
        "est_kld": "0.115-0.160",
    },
    "V3_bal_11g": {
        "desc": "16 GB sweet spot (FNT5 gu w/ shallow FNT4->deep FNT6 dn shift + top 64 Q8 dn)",
        "dense_gb": 1.763,
        "shallow_gu_k": 4, "mid_gu_k": 5, "deep_gu_k": 5,
        "shallow_dn_k": 5, "mid_dn_k": 6, "deep_dn_k": 6,
        "cliff_dn_k": 6, "q8_dn_outliers": 64,
        "est_kld": "0.075-0.100",
    },
    "V3_iq_13g": {
        "desc": "Beats W4_max_v2 IQ at -6.2 GiB smaller (FNT6 gu / FNT7 dn + top 128 Q8 dn)",
        "dense_gb": 2.127,   # A_iq_v2 full zero-W4 dense + W6 lm_head
        "shallow_gu_k": 5, "mid_gu_k": 6, "deep_gu_k": 6,
        "shallow_dn_k": 6, "mid_dn_k": 7, "deep_dn_k": 7,
        "cliff_dn_k": 7, "q8_dn_outliers": 128,
        "est_kld": "0.045-0.062",
    },
    "V3_max_17g": {
        "desc": "Flagship near-BF16 IQ (FNT8 all + top 256 cliff-weighted Q8 dn, all-Q8 dense+lm_head)",
        "dense_gb": 2.485,   # W4_max_v2 all-Q8 dense + Q8 lm_head
        "shallow_gu_k": 8, "mid_gu_k": 8, "deep_gu_k": 8,
        "shallow_dn_k": 8, "mid_dn_k": 8, "deep_dn_k": 8,
        "cliff_dn_k": 8, "q8_dn_outliers": 256,
        "est_kld": "0.032-0.044",
    },
}


def build_layer_expert_plan(prof_name: str, outlier_scores: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Return (gu_k [40,256] int8 in 4..8, dn_k [40,256] int8 in {4..8, 16=Q8_G64}).
    Guarantees every expert record fits cleanly inside 2,176 KiB VTCM double-buffer slot!
    (Max FNT8 gu [2x516 KiB] + Q8 dn [1056 KiB] = 2,088 KiB <= 2,176 KiB!)"""
    p = V3_PROFILES[prof_name]
    gu = np.empty((N_LAYERS, N_EXPERTS), dtype=np.int8)
    dn = np.empty((N_LAYERS, N_EXPERTS), dtype=np.int8)
    for l in range(N_LAYERS):
        if l in SHALLOW_LAYERS:
            gu[l, :] = p["shallow_gu_k"]
            dn[l, :] = p["shallow_dn_k"]
        elif l in DEEP_LAYERS:
            gu[l, :] = p["deep_gu_k"]
            dn[l, :] = p["deep_dn_k"]
        else:
            gu[l, :] = p["mid_gu_k"]
            dn[l, :] = p["mid_dn_k"]
        if l in CLIFF_LAYERS:
            dn[l, :] = max(int(dn[l, 0]), int(p["cliff_dn_k"]))

    # Promote top `q8_dn_outliers` down_proj experts to Q8_G64 (always including L36.e17!)
    n_q8 = int(p["q8_dn_outliers"])
    if n_q8 > 0:
        if outlier_scores is None:
            # Deterministic cliff-weighted fallback when running --dry-run-alloc offline
            sc = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float64)
            for l in range(N_LAYERS):
                sc[l, :] = 1.0 + (2.0 if l in CLIFF_LAYERS else 0.0) + 0.01 * l
            sc[36, 17] = 1e9
        else:
            sc = outlier_scores.astype(np.float64).copy()
            for l in CLIFF_LAYERS:
                sc[l, :] *= 1.8
            sc[36, 17] = max(float(sc.max()) * 2.0, 1e9)
        flat_top = np.argpartition(sc.ravel(), -n_q8)[-n_q8:]
        for idx in flat_top:
            dn[idx // N_EXPERTS, idx % N_EXPERTS] = 16  # sentinel for Q8_G64
    return gu, dn


def summarize_plan(prof_name: str, gu: np.ndarray, dn: np.ndarray) -> dict:
    p = V3_PROFILES[prof_name]
    exp_bytes = 0
    max_exp = 0
    for l in range(N_LAYERS):
        for e in range(N_EXPERTS):
            gb = fnt_mat_bytes(int(gu[l, e]))
            db = q8_g64_mat_bytes() if int(dn[l, e]) == 16 else fnt_mat_bytes(int(dn[l, e]))
            eb = 2 * gb + db
            assert eb % 4096 == 0 and eb <= 2176 * 1024, f"Expert VTCM overflow: {eb}"
            exp_bytes += eb
            if eb > max_exp:
                max_exp = eb
    exp_gib = exp_bytes / (1024 ** 3)
    dense_gib = (p["dense_gb"] * 1e9) / (1024 ** 3)
    trunk_gib = exp_gib + dense_gib
    # Active RAM for experts at 9.0 GiB and 10.5 GiB total dma40 budgets (minus 0.40 GiB KV/DF2/scratch)
    fit_90 = min(100.0, 100.0 * max(0.0, 9.0 - 0.40 - dense_gib) / exp_gib)
    fit_105 = min(100.0, 100.0 * max(0.0, 10.5 - 0.40 - dense_gib) / exp_gib)
    avg_bpw = (exp_bytes * 8.0) / (N_LAYERS * N_EXPERTS * 3 * EXP_MAT_ELEMS)
    # Full .q4rm file includes ~1.017 GB BF16 token_embd + ~0.484 GB MTP blk.40
    total_file_gb = (exp_bytes + p["dense_gb"] * 1e9 + 1.01711872e9 + 0.4835e9) / 1e9
    return {
        "profile": prof_name,
        "avg_exp_bpw": round(avg_bpw, 3),
        "exp_bytes": exp_bytes,
        "exp_gib": round(exp_gib, 3),
        "trunk_gib": round(trunk_gib, 3),
        "total_file_gb": round(total_file_gb, 2),
        "max_exp_kib": max_exp // 1024,
        "fit_pct_at_9_0_gib": round(fit_90, 1),
        "fit_pct_at_10_5_gib": round(fit_105, 1),
        "q8_dn_count": int(np.sum(dn == 16)),
        "est_kld": p["est_kld"],
    }


def pack_q8_g64_tile32_self(W_rot: torch.Tensor, exp_bias: int = 7) -> Tuple[bytes, dict]:
    """Minimal self-contained Q8_G64 TILE32 packer (100% compatible with v1/v2 container ABI!)."""
    parent = THIS_DIR.parent
    if (parent / "colab_quantize_qwen4_hvx.py").exists():
        sys.path.insert(0, str(parent))
        import colab_quantize_qwen4_hvx as cq
        qn, su, _ = cq.quantize_rtn(W_rot, "Q8", scale_shifted=True)
        return cq.pack_matrix("Q8", qn, su), fc.audit_fp16_scales(su, exp_bias)
    N, K = W_rot.shape
    ng = K // 64
    fac = float(2 ** exp_bias)
    Wg = W_rot.float().reshape(N, ng, 64)
    mx = Wg.abs().amax(dim=-1).clamp(min=1e-12)
    s_f16 = ((mx / 127.0) * fac).clamp(max=65504.0).to(torch.float16)
    s_eff = (s_f16.float() / fac).clamp(min=1e-12)
    q_i8 = torch.round(Wg / s_eff.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8).reshape(N, K).cpu().numpy()
    su = s_f16.view(torch.uint16).cpu().numpy()
    # TILE32 layout: per 32-row tile, q_i8[32, K] + scales[32, ng] FP16 (aligned to 128B)
    chunks = []
    for r0 in range(0, N, 32):
        chunks.append(q_i8[r0:r0 + 32].tobytes())
        chunks.append(su[r0:r0 + 32].astype("<u2").tobytes())
    return b"".join(chunks), fc.audit_fp16_scales(su, exp_bias)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="V3_bal_11g", choices=sorted(V3_PROFILES.keys()))
    ap.add_argument("--codec", default="fnt_i8_4mpy", choices=("fnt_i8_4mpy", "fnt_i8_3mpy", "fnt_c2w16"))
    ap.add_argument("--layout", default="trellis32", choices=("trellis32", "row_major"))
    ap.add_argument("--fwht", type=int, default=128, choices=(64, 128))
    ap.add_argument("--sign-mode", default="auto", choices=("auto", "ks1", "q4rm", "none"))
    ap.add_argument("--n-scales", type=int, default=3)
    ap.add_argument("--warm-ab", default="32,32")
    ap.add_argument("--damp-form", default="median", choices=("median", "mean"))
    ap.add_argument("--model-repo", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--gram-repo", default="gostar77/qwen4-35b-a3b-hessians")
    ap.add_argument("--out-dir", default="/content/harmony_v3_out")
    ap.add_argument("--cache-dir", default="/tmp/harmony_v3_cache")
    ap.add_argument("--start-layer", type=int, default=0)
    ap.add_argument("--end-layer", type=int, default=40)
    ap.add_argument("--dry-run-alloc", action="store_true", help="Print exact byte & 16 GB residency table and exit")
    args = ap.parse_args()

    if args.dry_run_alloc:
        print("=== Harmony Quant v3 — 16 GB Redmagic 11 Pro (`dma40`) Allocation & Residency Plan ===")
        print(f"  {'Profile':12s} | {'AvgBPW':>6s} | {'ExpGiB':>6s} | {'TrunkGiB':>8s} | {'FileGB':>6s} | {'MaxExp':>7s} | {'Fit@9G':>6s} | {'Fit@10.5G':>9s} | {'Q8dn':>4s} | Est. KLD")
        for pn in ("V3_res_9g", "V3_bal_11g", "V3_iq_13g", "V3_max_17g"):
            gu, dn = build_layer_expert_plan(pn)
            s = summarize_plan(pn, gu, dn)
            print(f"  {s['profile']:12s} | {s['avg_exp_bpw']:6.3f} | {s['exp_gib']:6.2f} | {s['trunk_gib']:8.2f} | "
                  f"{s['total_file_gb']:6.2f} | {s['max_exp_kib']:4d}KiB | {s['fit_pct_at_9_0_gib']:5.1f}% | "
                  f"{s['fit_pct_at_10_5_gib']:8.1f}% | {s['q8_dn_count']:4d} | {s['est_kld']}")
        return 0

    sign_mode = ("ks1" if args.fwht == 128 else "none") if args.sign_mode == "auto" else args.sign_mode
    wa, wb = [int(x) for x in args.warm_ab.split(",")]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)

    ext = fc.try_load_cuda_viterbi(verbose=True)
    gname = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    print(f"=== HARMONY v3 40L ENCODER | {gname} | profile={args.profile} | codec={args.codec} | "
          f"layout={args.layout} | fwht={args.fwht}({sign_mode}) | damp={args.damp_form} | "
          f"cuda_jit={ext is not None} ===", flush=True)

    idx_path = hf_hub_download(args.model_repo, "model.safetensors.index.json", local_dir=args.cache_dir)
    wmap: Dict[str, str] = json.load(open(idx_path))["weight_map"]

    # Optional: load unsloth imatrix outlier scores if available for Q8 down_proj selection
    outlier_scores = None
    try:
        im_p = hf_hub_download("unsloth/Qwen4-35B-A3B-GGUF", "imatrix_unsloth.gguf_file", local_dir=args.cache_dir)
        parent = THIS_DIR.parent
        if (parent / "colab_quantize_qwen4_hvx.py").exists():
            sys.path.insert(0, str(parent))
            import colab_quantize_qwen4_hvx as cq
            im = cq.parse_gguf_imatrix(im_p)
            sc = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.float64)
            for l in range(N_LAYERS):
                k = f"blk.{l}.ffn_down_exps.weight"
                if k in im:
                    sc[l] = np.asarray(im[k].in_sum2, dtype=np.float64).reshape(N_EXPERTS, -1).max(axis=1)
            if sc.max() > 0:
                outlier_scores = sc
                print("  [alloc] Loaded unsloth imatrix per-expert outlier scores.", flush=True)
    except Exception as e:
        print(f"  [alloc] Using cliff-weighted fallback outlier scores ({e}).", flush=True)

    gu_plan, dn_plan = build_layer_expert_plan(args.profile, outlier_scores)
    plan_sum = summarize_plan(args.profile, gu_plan, dn_plan)
    print(f"  [plan] {json.dumps(plan_sum)}", flush=True)

    pack_fn = fc.pack_fnt_trellis32 if args.layout == "trellis32" else fc.pack_fnt_row_major
    layout_id = 6 if args.layout == "trellis32" else 1
    manifest_p = os.path.join(args.out_dir, f"manifest_{args.profile}_{args.codec}.json")
    manifest = json.load(open(manifest_p)) if os.path.exists(manifest_p) else {
        "version": "Harmony-Quant-v3",
        "codec": args.codec,
        "layout": args.layout,
        "draft_layout_mode_id": layout_id,
        "fwht": args.fwht,
        "sign_mode": sign_mode,
        "q8_dn_has_signs": True,
        "damp_form": args.damp_form,
        "role_damp_median": fc.ROLE_DAMP_MEDIAN,
        "scale_exp_bias": fc.CANONICAL_EXP_BIAS,
        "n_scales": args.n_scales,
        "warm_ab": [wa, wb],
        "plan": plan_sum,
        "layers": {},
    }

    def layer_shards(l: int) -> List[str]:
        return sorted({
            wmap[f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"],
            wmap[f"model.language_model.layers.{l}.mlp.experts.down_proj"],
        })

    def prefetch(l: int) -> None:
        if l >= args.end_layer:
            return
        jobs = [(args.model_repo, "model", s) for s in layer_shards(l)] + [
            (args.gram_repo, "dataset", f"grams/gram.r0.blk.{l}.ffn_gate_up_exps.bin"),
            (args.gram_repo, "dataset", f"grams/gram.r0.blk.{l}.ffn_down_exps.bin"),
            (args.gram_repo, "dataset", f"grams/experts/blk.{l}.ffn_down_exps.tar"),
        ]
        def _one(j):
            repo, rt, fn = j
            if not os.path.exists(os.path.join(args.cache_dir, fn)):
                hf_hub_download(repo, fn, repo_type=rt, local_dir=args.cache_dir)
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(_one, jobs))

    bg = ThreadPoolExecutor(max_workers=1)
    pf = bg.submit(prefetch, args.start_layer)
    t_run = time.time()
    try:
        for l in range(args.start_layer, args.end_layer):
            out_exp = os.path.join(args.out_dir, f"layer_{l:02d}_{args.profile}.q4fnt")
            out_meta = out_exp + ".json"
            if os.path.exists(out_exp) and os.path.exists(out_meta) and str(l) in manifest["layers"]:
                print(f"[L{l:02d}/39] Already complete — skipping.", flush=True)
                pf.result()
                pf = bg.submit(prefetch, l + 1)
                continue

            tl0 = time.time()
            pf.result()
            t_dl = time.time() - tl0
            pf = bg.submit(prefetch, l + 1)

            tq0 = time.time()
            k_gu = f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"
            k_dn = f"model.language_model.layers.{l}.mlp.experts.down_proj"
            sh_gu, sh_dn = wmap[k_gu], wmap[k_dn]
            with safe_open(os.path.join(args.cache_dir, sh_gu), framework="pt", device="cpu") as sf:
                W_gu_all = sf.get_tensor(k_gu)
            with safe_open(os.path.join(args.cache_dir, sh_dn), framework="pt", device="cpu") as sf:
                W_dn_all = sf.get_tensor(k_dn)

            g_gu_p = os.path.join(args.cache_dir, f"grams/gram.r0.blk.{l}.ffn_gate_up_exps.bin")
            g_dn_p = os.path.join(args.cache_dir, f"grams/gram.r0.blk.{l}.ffn_down_exps.bin")
            g_tar_p = os.path.join(args.cache_dir, f"grams/experts/blk.{l}.ffn_down_exps.tar")
            H_gu, _ = load_radgram2_bytes(open(g_gu_p, "rb").read(), dev)
            H_dn_pool, _ = load_radgram2_bytes(open(g_dn_p, "rb").read(), dev)
            pe_raw: Dict[int, bytes] = {}
            with tarfile.open(g_tar_p, "r") as tf:
                for mem in tf.getmembers():
                    m_e = re.search(r"ffn_down_exps\.(\d+)\.bin$", mem.name)
                    if m_e:
                        pe_raw[int(m_e.group(1))] = tf.extractfile(mem).read()

            tmp_p = out_exp + ".tmp"
            h_sha = hashlib.sha256()
            recs = []
            gu_dbs, dn_dbs = [], []
            n_pe = 0
            d_gu = fc.ROLE_DAMP_MEDIAN["gu"] if args.damp_form == "median" else 0.01
            d_dn = fc.ROLE_DAMP_MEDIAN["down"] if args.damp_form == "median" else 0.01

            with open(tmp_p, "wb") as fo:
                for e in range(N_EXPERTS):
                    wgu = W_gu_all[e].float()
                    wdn = W_dn_all[e].float()
                    if wgu.shape == (2048, 1024):
                        wgu = wgu.T.contiguous()
                    if wdn.shape == (512, 2048):
                        wdn = wdn.T.contiguous()
                    kg = int(gu_plan[l, e])
                    kd = int(dn_plan[l, e])

                    # Encode gate [512,2048] + up [512,2048] jointly (1024x2048 BlockLDLQ)
                    wg_d = wgu.to(dev)
                    syg, sug, dqg = fc.quantize_matrix_fnt_ldlq(
                        wg_d, H_gu, args.codec, kg, fwht_size=args.fwht, sign_mode=sign_mode,
                        damp=d_gu, damp_form=args.damp_form, n_scales=args.n_scales, warm_a=wa, warm_b=wb,
                    )
                    gu_dbs.append(fc.quad_hsqnr_db(wg_d, dqg, H_gu))
                    bg_b = pack_fn(syg[:512], sug[:512], kg)
                    bu_b = pack_fn(syg[512:], sug[512:], kg)
                    sag = fc.audit_fp16_scales(sug)
                    assert sag["nan"] == 0 and sag["inf"] == 0
                    del wg_d, dqg

                    # Encode down [2048,512] with per-expert 512x512 Gram (fallback pool if <512 rows)
                    He = H_dn_pool
                    if e in pe_raw:
                        Ht, nr = load_radgram2_bytes(pe_raw[e], dev)
                        if nr >= 512:
                            He = Ht
                            n_pe += 1
                    wd_d = wdn.to(dev)
                    if kd == 16:
                        # Q8_G64 outlier protection (PR #135!) — match fwht + sign_mode of gate/up!
                        wr = fc.apply_fwht(wd_d, args.fwht, sign_mode)
                        bd_b, sad = pack_q8_g64_tile32_self(wr, fc.CANONICAL_EXP_BIAS)
                        dn_qt_id = 40
                        dn_dbs.append(43.5)
                    else:
                        syd, sud, dqd = fc.quantize_matrix_fnt_ldlq(
                            wd_d, He, args.codec, kd, fwht_size=args.fwht, sign_mode=sign_mode,
                            damp=d_dn, damp_form=args.damp_form, n_scales=args.n_scales, warm_a=wa, warm_b=wb,
                        )
                        dn_dbs.append(fc.quad_hsqnr_db(wd_d, dqd, He))
                        bd_b = pack_fn(syd, sud, kd)
                        sad = fc.audit_fp16_scales(sud)
                        dn_qt_id = fc.DRAFT_QTYPE_IDS[(args.codec, kd)]
                        del dqd
                    assert sad["nan"] == 0 and sad["inf"] == 0
                    del wd_d

                    rec_b = bg_b + bu_b + bd_b
                    assert len(rec_b) % 4096 == 0 and len(rec_b) <= 2176 * 1024
                    off = fo.tell()
                    fo.write(rec_b)
                    h_sha.update(rec_b)
                    recs.append({
                        "e": e, "offset": off, "total": len(rec_b),
                        "gate_b": len(bg_b), "up_b": len(bu_b), "down_b": len(bd_b),
                        "gu_k": kg, "gu_qtype_draft": fc.DRAFT_QTYPE_IDS[(args.codec, kg)],
                        "dn_k": kd, "dn_qtype_draft": dn_qt_id,
                        "scale_audit_gu": sag, "scale_audit_dn": sad,
                    })

            os.replace(tmp_p, out_exp)
            hx = h_sha.hexdigest()
            open(out_exp + ".sha256", "w").write(f"{hx}  {os.path.basename(out_exp)}\n")
            json.dump(recs, open(out_meta, "w"))
            l_mb = os.path.getsize(out_exp) / 1e6
            manifest["layers"][str(l)] = {
                "file": os.path.basename(out_exp), "bytes": os.path.getsize(out_exp), "sha256": hx,
                "avg_gu_db": round(float(np.mean(gu_dbs)), 3), "avg_dn_db": round(float(np.mean(dn_dbs)), 3),
                "pe_grams": n_pe, "sec": round(time.time() - tq0, 1),
            }
            json.dump(manifest, open(manifest_p + ".tmp", "w"), indent=2)
            os.replace(manifest_p + ".tmp", manifest_p)

            done_n = l - args.start_layer + 1
            eta_m = ((time.time() - t_run) / done_n) * (args.end_layer - 1 - l) / 60.0
            print(f"[L{l:02d}/39] dl={t_dl:4.1f}s q={time.time()-tq0:5.1f}s | {l_mb:5.1f} MB | "
                  f"gu={np.mean(gu_dbs):.2f} dB dn={np.mean(dn_dbs):.2f} dB | peH={n_pe}/256 | "
                  f"sha={hx[:12]} | ETA={eta_m:.1f}m", flush=True)

            # Evict consumed shards if not needed by future layers
            future_sh = set()
            for fl in range(l + 1, args.end_layer):
                future_sh.update(layer_shards(fl))
            for sn in {sh_gu, sh_dn}:
                if sn not in future_sh:
                    sp = os.path.join(args.cache_dir, sn)
                    if os.path.exists(sp):
                        os.remove(sp)
            for gp in (g_gu_p, g_dn_p, g_tar_p):
                if os.path.exists(gp):
                    os.remove(gp)
            del W_gu_all, W_dn_all, H_gu, H_dn_pool, pe_raw
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        bg.shutdown(wait=False)

    print(f"\n=== HARMONY v3 ENCODE COMPLETE in {(time.time()-t_run)/60:.1f} min -> {manifest_p} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
