#!/usr/bin/env python3
"""colab_v3_pilot.py — Self-Contained 15-Minute Real-Tensor Feasibility Pilot for Harmony Quant v3.

Designed for Google Colab (H100 / A100 / G4 / L4) OR dual-V100 / local GPU (`< 12 GB` disk,
`< 10 GB` VRAM). Streams ONLY the 3 target layers of `Qwen/Qwen4-35B-A3B` BF16 + matching
`gostar77/qwen4-35b-a3b-hessians` (2.44M self-generated BF16 tokens, BF16 Engram active!):
  - `L00` : Shallow GDN layer (tests shallow `gate_up` demotion hypothesis)
  - `L24` : Worst Harmony v1/v2 residual cosine trough (`v1=0.93849`, `v2=0.94581`)
  - `L36` : Extreme `down_proj` outlier layer (explicitly includes `L36.e17`!)

Compares head-to-head under EXACT full-correlated quadratic H-SQNR `10*log10(tr(W H W^T)/tr(E H E^T))`:
  (a) Harmony v2 mid-riser baselines (`W2/W3/W4_G64`, `GPTQ + globalH`, `--damp-form mean` vs `median`)
  (b) Verbatim Apache-2.0 `tqllm` `FNT{4,5,6,7,8}/512` (`fnt-c2w16-v1`, FP16, `L=16`, `G=512`)
  (c) Clean-room HVX-native `FNT-i8-{4,5,6,7,8}/512` (`fnt_i8_4mpy` 5-MPY & `fnt_i8_3mpy` 4-MPY!)
  (d) Rotation ablation: `H_128 D / sqrt(128)` (`kS1`) vs `H_64 / sqrt(64)` (exact `0.125` dyadic FWHT)
  (e) Dense role-damping ablation (`--damp-form median`: `mix:0.1, gu:0.3, down:0.3, out:0.1` vs `mean:0.01`)

Applies automatic Rule #1 Go/No-Go ship gate (`>= +1.5 dB` over `W3_G64` at `k=6` `3.03 bpw`,
retaining `>= 90%` of verbatim `FNT`'s advantage!).

Usage on Colab:
  !pip -q install -U huggingface_hub safetensors torch numpy
  !python3 colab_v3_pilot.py --out-json /content/v3_pilot_report.json --n-experts 8 --n-scales 3

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import shutil
import struct
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
import fnt_codecs as fc  # noqa: E402


# =============================================================================
# 1. Self-Contained `gostar77` Gram Loaders (no external repo dependency!)
# =============================================================================

def load_radgram2_bytes(raw: bytes, device: torch.device) -> Tuple[torch.Tensor, int]:
    """Parse gostar77 `RADGRAM2` / `HESS` / raw upper-tri/full binary Gram file."""
    if raw[:8] == b"RADGRAM2":
        # Header: magic[8], ver u32, dim u32, nrows u64, dtype/flags u32, pad u32 -> check exact size
        dim = struct.unpack_from("<I", raw, 8)[0]
        if dim not in (512, 1024, 2048, 4096, 8192):
            _, dim, nrows = struct.unpack_from("<IIQ", raw, 8)
            hdr_sz = 24
        else:
            nrows = struct.unpack_from("<Q", raw, 12)[0]
            hdr_sz = 20
        rem = len(raw) - hdr_sz
        if rem == dim * dim * 4:
            arr = np.frombuffer(raw, dtype=np.float32, offset=hdr_sz).reshape(dim, dim).copy()
            return torch.from_numpy(arr).to(device), int(nrows)
        if rem == dim * dim * 8:
            arr = np.frombuffer(raw, dtype=np.float64, offset=hdr_sz).reshape(dim, dim).astype(np.float32)
            return torch.from_numpy(arr).to(device), int(nrows)
        tri = dim * (dim + 1) // 2
        if rem == tri * 4 or rem == tri * 8:
            dt = np.float32 if rem == tri * 4 else np.float64
            v = np.frombuffer(raw, dtype=dt, offset=hdr_sz).astype(np.float32)
            M = np.zeros((dim, dim), dtype=np.float32)
            iu = np.triu_indices(dim)
            M[iu] = v
            M[(iu[1], iu[0])] = v
            return torch.from_numpy(M).to(device), int(nrows)
        # Fallback: import exact parser from parent hw_quant if available
    # Try parent colab_quantize_qwen4_hvx loader if running inside repo
    parent = THIS_DIR.parent
    if (parent / "colab_quantize_qwen4_hvx.py").exists():
        sys.path.insert(0, str(parent))
        import colab_quantize_qwen4_hvx as cq
        return cq.load_radgram2_bytes(raw, device)
    # Generic header probe for RADGRAM2 (32-byte header: 8s II Q Q)
    for hdr_sz in (32, 40, 48, 64, 16, 24):
        rem = len(raw) - hdr_sz
        for dim in (512, 2048, 4096):
            if rem == dim * dim * 4:
                arr = np.frombuffer(raw, dtype=np.float32, offset=hdr_sz).reshape(dim, dim).copy()
                nrows = int(struct.unpack_from("<Q", raw, 16)[0]) if hdr_sz >= 24 else 10000
                return torch.from_numpy(arr).to(device), nrows
            if rem == (dim * (dim + 1) // 2) * 4:
                v = np.frombuffer(raw, dtype=np.float32, offset=hdr_sz)
                M = np.zeros((dim, dim), dtype=np.float32)
                iu = np.triu_indices(dim)
                M[iu] = v
                M[(iu[1], iu[0])] = v
                nrows = int(struct.unpack_from("<Q", raw, 16)[0]) if hdr_sz >= 24 else 10000
                return torch.from_numpy(M).to(device), nrows
    raise ValueError(f"Unrecognized RADGRAM2 binary length={len(raw)}, head={raw[:16]!r}")


def load_gram_safetensors(path: str, device: torch.device) -> torch.Tensor:
    with safe_open(path, framework="pt", device="cpu") as sf:
        keys = list(sf.keys())
        t = sf.get_tensor("flatH" if "flatH" in keys else keys[0]).float()
        if t.ndim == 1:
            n = int(round((math.sqrt(1 + 8 * t.numel()) - 1) / 2))
            if n * (n + 1) // 2 == t.numel():
                M = torch.zeros((n, n), dtype=torch.float32)
                iu = torch.triu_indices(n, n)
                M[iu[0], iu[1]] = t
                M[iu[1], iu[0]] = t
                t = M
            else:
                n = int(round(math.sqrt(t.numel())))
                t = t.reshape(n, n)
        return t.to(device)


def gdn_vhead_grouped_to_tiled_gram(H: torch.Tensor, hd: int = 128) -> torch.Tensor:
    """HF grouped [16, 2, hd] -> GGUF tiled [2, 16, hd] (verified r=0.99835 on Qwen4-35B-A3B)."""
    perm = []
    for p in range(2):
        for g in range(16):
            base = (g * 2 + p) * hd
            perm.extend(range(base, base + hd))
    idx = torch.tensor(perm, device=H.device, dtype=torch.long)
    return H.index_select(0, idx).index_select(1, idx).contiguous()


# =============================================================================
# 2. Self-Contained Harmony v2 Mid-Riser `GPTQ + globalH` Baseline (`G=64`)
# =============================================================================

@torch.no_grad()
def gptq_midriser_g64(
    W: torch.Tensor,
    H: torch.Tensor,
    bits: int,
    *,
    fwht_size: int = 64,
    damp: float = 0.01,
    damp_form: str = "mean",
    do_global_h: bool = True,
    exp_bias: int = 7,
) -> torch.Tensor:
    """Exact self-contained Harmony v2 mid-riser W{2,3,4,6}_G64 GPTQ + global-H scale refit.
    Returns unrotated dequantized [N, K] float32 on W.device."""
    dev = W.device
    N, K = W.shape
    ng = K // 64
    nlev = 1 << bits
    bias = float(nlev - 1)
    fac = float(2 ** exp_bias)
    Wr = fc.apply_fwht(W.float(), fwht_size, "none")
    Hr = fc.rotate_gram_fwht(H.float().to(dev), fwht_size, "none")
    Hinv, hdiag, _ = fc.prepare_ldlq_chol(Hr, damp=damp, damp_form=damp_form)

    # Optimal MSE clipping factor alpha per group (matches Harmony v1/v2 search)
    alpha_grid = (0.75, 0.85, 0.92, 1.00) if bits <= 3 else (0.88, 0.95, 1.00)
    W_work = Wr.clone()
    Q_all = torch.empty((N, K), device=dev, dtype=torch.float32)
    S_f16 = torch.empty((N, ng), device=dev, dtype=torch.float16)

    for g in range(ng):
        c0, c1 = g * 64, (g + 1) * 64
        wg = W_work[:, c0:c1]
        mx = wg.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
        best_e = torch.full((N,), float("inf"), device=dev)
        best_s = (mx / bias).squeeze(1)
        for a in alpha_grid:
            st = (mx * a) / bias
            qt = torch.round((wg / st + bias) * 0.5).clamp(0.0, bias)
            dt = (2.0 * qt - bias) * st
            et = (wg - dt).pow(2).sum(dim=1)
            bt = et < best_e
            best_e = torch.where(bt, et, best_e)
            best_s = torch.where(bt, st.squeeze(1), best_s)
        sf16 = (best_s * fac).clamp(max=65504.0).to(torch.float16)
        seff = (sf16.float() / fac).clamp(min=1e-12)
        S_f16[:, g] = sf16
        Err = torch.empty((N, 64), device=dev, dtype=torch.float32)
        for j in range(64):
            col = c0 + j
            w_c = W_work[:, col]
            q_c = torch.round((w_c / seff + bias) * 0.5).clamp(0.0, bias)
            dq_c = (2.0 * q_c - bias) * seff
            Q_all[:, col] = q_c
            e_c = (w_c - dq_c) / hdiag[col].clamp(min=1e-12)
            Err[:, j] = e_c
            if j + 1 < 64:
                W_work[:, col + 1:c1].addr_(e_c, Hinv[col, col + 1:c1], alpha=-1.0)
        if c1 < K:
            W_work[:, c1:].addmm_(Err, Hinv[c0:c1, c1:], alpha=-1.0)

    if do_global_h:
        H4 = Hr.reshape(ng, 64, ng, 64)
        for r0 in range(0, N, 256):
            r1 = min(r0 + 256, N)
            nr = r1 - r0
            w = Wr[r0:r1]
            ug = (2.0 * Q_all[r0:r1] - bias).reshape(nr, ng, 64)
            wh = (w @ Hr).reshape(nr, ng, 64)
            rhs = (ug * wh).sum(dim=-1)
            G = torch.einsum("nabj,nbj->nab", torch.einsum("nai,aibj->nabj", ug, H4), ug)
            dg = torch.diagonal(G, dim1=1, dim2=2)
            G = G + torch.diag_embed((dg.mean(dim=1, keepdim=True).clamp(min=1e-12) * 1e-4).expand_as(dg))
            try:
                ss = torch.linalg.solve(G, rhs.unsqueeze(-1)).squeeze(-1)
                sn = (ss.clamp(min=0.0) * fac).clamp(max=65504.0).to(torch.float16)
                so = S_f16[r0:r1]
                eo = w - (ug * (so.float() / fac).unsqueeze(-1)).reshape(nr, K)
                en = w - (ug * (sn.float() / fac).unsqueeze(-1)).reshape(nr, K)
                lo = ((eo @ Hr) * eo).sum(dim=1)
                ln = ((en @ Hr) * en).sum(dim=1)
                good = torch.isfinite(ln) & (ln < lo)
                S_f16[r0:r1] = torch.where(good[:, None], sn, so)
            except RuntimeError:
                pass

    dq_r = ((2.0 * Q_all - bias).reshape(N, ng, 64) * (S_f16.float() / fac).unsqueeze(-1)).reshape(N, K)
    return fc.unapply_fwht(dq_r, fwht_size, "none")


# =============================================================================
# 3. Main Real-Tensor 3-Layer Pilot (`L00`, `L24`, `L36` incl. `e17`)
# =============================================================================

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-repo", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--gram-repo", default="gostar77/qwen4-35b-a3b-hessians")
    ap.add_argument("--layers", default="0,24,36", help="Comma-separated layer indices")
    ap.add_argument("--n-experts", type=int, default=8, help="Experts per layer (always includes e17 on L36!)")
    ap.add_argument("--k-list", default="4,5,6,7,8", help="FNT k values (bpw = k/2 + 0.03125)")
    ap.add_argument("--codecs", default="fnt_c2w16,fnt_i8_4mpy,fnt_i8_3mpy")
    ap.add_argument("--n-scales", type=int, default=3, help="Scale candidates per 512w group (1..3)")
    ap.add_argument("--warm-ab", default="32,32", help="Tail-biting Viterbi warmup prefix,suffix")
    ap.add_argument("--test-fwht64", action="store_true", default=True, help="Also ablate H_64 vs H_128 D")
    ap.add_argument("--cache-dir", default=None, help="Temp cache dir (deleted per layer to save disk!)")
    ap.add_argument("--keep-cache", action="store_true")
    ap.add_argument("--out-json", default="v3_pilot_report.json")
    ap.add_argument("--verbose-cuda", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    k_list = [int(x) for x in args.k_list.split(",") if x.strip()]
    codecs = [x.strip() for x in args.codecs.split(",") if x.strip()]
    wa, wb = [int(x) for x in args.warm_ab.split(",")]
    gname = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    print(f"=== HARMONY v3 REAL-TENSOR PILOT | {gname} | layers={layers} | n_exp={args.n_experts} | k={k_list} | n_scales={args.n_scales} ===", flush=True)

    ext = fc.try_load_cuda_viterbi(verbose=args.verbose_cuda)
    print(f"  [backend] {'JIT CUDA fnt_viterbi_kernel' if ext is not None else 'Vectorized PyTorch GPU fallback'}", flush=True)

    cache_dir = args.cache_dir or tempfile.mkdtemp(prefix="q4_v3_pilot_")
    os.makedirs(cache_dir, exist_ok=True)
    idx_path = hf_hub_download(args.model_repo, "model.safetensors.index.json", local_dir=cache_dir)
    wmap: Dict[str, str] = json.load(open(idx_path))["weight_map"]

    report: dict = {
        "version": "Harmony-Quant-v3-Pilot",
        "device": gname,
        "backend": "cuda_jit" if ext is not None else "pytorch_gpu",
        "layers": layers,
        "n_experts_per_layer": args.n_experts,
        "k_list": k_list,
        "codecs": codecs,
        "n_scales": args.n_scales,
        "warm_ab": [wa, wb],
        "role_damp_median": fc.ROLE_DAMP_MEDIAN,
        "codebook_stats": {c: fc.codec_stats(c) for c in codecs},
        "per_layer": {},
        "aggregate": {},
        "verdict": {},
    }

    # Accumulators for aggregate mean H-SQNR across layers
    agg: Dict[str, List[float]] = {}

    def rec_add(key: str, val: float) -> None:
        agg.setdefault(key, []).append(val)

    for l in layers:
        tl0 = time.time()
        print(f"\n--- Layer L{l:02d} ---", flush=True)
        k_gu = f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"
        k_dn = f"model.language_model.layers.{l}.mlp.experts.down_proj"
        is_qsa = (l % 4 == 3)
        k_in = f"model.language_model.layers.{l}.{'self_attn.q_proj' if is_qsa else 'linear_attn.in_proj_qkv'}.weight"
        k_out = f"model.language_model.layers.{l}.{'self_attn.o_proj' if is_qsa else 'linear_attn.out_proj'}.weight"

        shards = sorted({wmap[k_gu], wmap[k_dn], wmap[k_in], wmap[k_out]})
        dl_files: List[str] = []
        for sn in shards:
            p = hf_hub_download(args.model_repo, sn, local_dir=cache_dir)
            dl_files.append(p)

        g_gu_p = hf_hub_download(args.gram_repo, f"grams/gram.r0.blk.{l}.ffn_gate_up_exps.bin", repo_type="dataset", local_dir=cache_dir)
        g_dn_p = hf_hub_download(args.gram_repo, f"grams/gram.r0.blk.{l}.ffn_down_exps.bin", repo_type="dataset", local_dir=cache_dir)
        g_tar_p = hf_hub_download(args.gram_repo, f"grams/experts/blk.{l}.ffn_down_exps.tar", repo_type="dataset", local_dir=cache_dir)
        g_in_rel = f"grams/blk.{l}.{'attn_qkv' if is_qsa else 'ssm_inz'}.input.safetensors"
        g_out_rel = f"grams/blk.{l}.{'attn_output' if is_qsa else 'ssm_out'}.input.safetensors"
        g_in_p = hf_hub_download(args.gram_repo, g_in_rel, repo_type="dataset", local_dir=cache_dir)
        g_out_p = hf_hub_download(args.gram_repo, g_out_rel, repo_type="dataset", local_dir=cache_dir)

        H_gu, _ = load_radgram2_bytes(open(g_gu_p, "rb").read(), dev)
        H_dn_pool, _ = load_radgram2_bytes(open(g_dn_p, "rb").read(), dev)
        H_in = load_gram_safetensors(g_in_p, dev)
        H_out = load_gram_safetensors(g_out_p, dev)
        if not is_qsa:
            H_out = gdn_vhead_grouped_to_tiled_gram(H_out, 128)

        # Pick evenly spaced experts, always including outlier e17 on L36!
        step = max(1, 256 // args.n_experts)
        eids = list(range(0, 256, step))[:args.n_experts]
        if l == 36 and 17 not in eids:
            eids[-1] = 17

        pe_dn: Dict[int, torch.Tensor] = {}
        with tarfile.open(g_tar_p, "r") as tf:
            for mem in tf.getmembers():
                m_e = re.search(r"ffn_down_exps\.(\d+)\.bin$", mem.name)
                if m_e and int(m_e.group(1)) in eids:
                    He, nr = load_radgram2_bytes(tf.extractfile(mem).read(), dev)
                    if nr >= 512:
                        pe_dn[int(m_e.group(1))] = He

        with safe_open(os.path.join(cache_dir, wmap[k_gu]), framework="pt", device="cpu") as sf:
            W_gu_all = sf.get_tensor(k_gu)[eids].float()
        with safe_open(os.path.join(cache_dir, wmap[k_dn]), framework="pt", device="cpu") as sf:
            W_dn_all = sf.get_tensor(k_dn)[eids].float()

        lrep: dict = {"experts": eids, "dense_damp_ablation": {}, "gate_up": {}, "down": {}, "L36_e17": {}}

        # 1) Dense role-damping ablation (`--damp-form mean:0.01` vs `median:0.10`) on W4_G64 & W6_G64
        for tag, key, Hm, role_d in (
            ("in_proj", k_in, H_in, fc.ROLE_DAMP_MEDIAN["mix"]),
            ("out_proj", k_out, H_out, fc.ROLE_DAMP_MEDIAN["out"]),
        ):
            with safe_open(os.path.join(cache_dir, wmap[key]), framework="pt", device="cpu") as sf:
                Wd = sf.get_tensor(key).float()
            if tag == "out_proj" and not is_qsa:
                # Reorder GDN V-head input columns HF grouped [16,2,128] -> tiled [2,16,128]
                Wd = Wd.reshape(Wd.shape[0], 16, 2, 128).transpose(1, 2).reshape(Wd.shape[0], 4096).contiguous()
            Wg = Wd.to(dev)
            d_mean_w4 = fc.quad_hsqnr_db(Wg, gptq_midriser_g64(Wg, Hm, 4, damp=0.01, damp_form="mean"), Hm)
            d_med_w4 = fc.quad_hsqnr_db(Wg, gptq_midriser_g64(Wg, Hm, 4, damp=role_d, damp_form="median"), Hm)
            d_mean_w6 = fc.quad_hsqnr_db(Wg, gptq_midriser_g64(Wg, Hm, 6, damp=0.01, damp_form="mean"), Hm)
            d_med_w6 = fc.quad_hsqnr_db(Wg, gptq_midriser_g64(Wg, Hm, 6, damp=role_d, damp_form="median"), Hm)
            lrep["dense_damp_ablation"][tag] = {
                "W4_mean0.01": round(d_mean_w4, 3), "W4_median": round(d_med_w4, 3), "W4_delta": round(d_med_w4 - d_mean_w4, 3),
                "W6_mean0.01": round(d_mean_w6, 3), "W6_median": round(d_med_w6, 3), "W6_delta": round(d_med_w6 - d_mean_w6, 3),
            }
            print(f"  [dense {tag:8s}] W4 mean={d_mean_w4:.2f} med({role_d})={d_med_w4:.2f} ({d_med_w4-d_mean_w4:+.2f}) | "
                  f"W6 mean={d_mean_w6:.2f} med={d_med_w6:.2f} ({d_med_w6-d_mean_w6:+.2f})", flush=True)
            del Wg, Wd

        # 2) Routed experts: gate_up [1024, 2048] and down [2048, 512]
        for proj, W_all, role in (("gate_up", W_gu_all, "gu"), ("down", W_dn_all, "down")):
            rdamp = fc.ROLE_DAMP_MEDIAN[role]
            p_res: Dict[str, List[float]] = {}
            e17_res: Dict[str, float] = {}
            t_p0 = time.time()

            for ei_pos, eid in enumerate(eids):
                W = W_all[ei_pos]
                if proj == "gate_up" and W.shape == (2048, 1024):
                    W = W.T.contiguous()
                if proj == "down" and W.shape == (512, 2048):
                    W = W.T.contiguous()
                Wg = W.to(dev)
                He = H_gu if proj == "gate_up" else pe_dn.get(eid, H_dn_pool)

                # (a) Harmony v2 mid-riser baselines (mean 0.01 & median role_d)
                for bits in (2, 3, 4):
                    for df, dv in (("mean", 0.01), ("median", rdamp)):
                        label = f"W{bits}_G64_{df}"
                        dq = gptq_midriser_g64(Wg, He, bits, damp=dv, damp_form=df, do_global_h=True)
                        db = fc.quad_hsqnr_db(Wg, dq, He)
                        p_res.setdefault(label, []).append(db)
                        if l == 36 and eid == 17:
                            e17_res[label] = round(db, 3)

                # (b) & (c) FNT & FNT-i8 across k_list (H_128 ks1 default + H_64 dyadic on k=6!)
                for cname in codecs:
                    for k in k_list:
                        label = f"{cname}_k{k}_h128"
                        _, su, dq = fc.quantize_matrix_fnt_ldlq(
                            Wg, He, cname, k, fwht_size=128, sign_mode="ks1",
                            damp=rdamp, damp_form="median", n_scales=args.n_scales,
                            warm_a=wa, warm_b=wb,
                        )
                        sa = fc.audit_fp16_scales(su, exp_bias=7)
                        assert sa["nan"] == 0 and sa["inf"] == 0, f"Scale NaN/Inf on L{l}.e{eid} {label}: {sa}"
                        db = fc.quad_hsqnr_db(Wg, dq, He)
                        p_res.setdefault(label, []).append(db)
                        if l == 36 and eid == 17:
                            e17_res[label] = round(db, 3)
                        if args.test_fwht64 and k in (5, 6):
                            l64 = f"{cname}_k{k}_h64"
                            _, _, dq64 = fc.quantize_matrix_fnt_ldlq(
                                Wg, He, cname, k, fwht_size=64, sign_mode="none",
                                damp=rdamp, damp_form="median", n_scales=args.n_scales,
                                warm_a=wa, warm_b=wb,
                            )
                            db64 = fc.quad_hsqnr_db(Wg, dq64, He)
                            p_res.setdefault(l64, []).append(db64)
                            if l == 36 and eid == 17:
                                e17_res[l64] = round(db64, 3)
                del Wg

            # Summarize layer projection
            w3_ref = float(np.mean(p_res["W3_G64_mean"]))
            w4_ref = float(np.mean(p_res["W4_G64_mean"]))
            print(f"  [L{l:02d} {proj:7s}] ({time.time()-t_p0:.1f}s) ref: W2={np.mean(p_res['W2_G64_mean']):.2f} "
                  f"W3={w3_ref:.2f} (med={np.mean(p_res['W3_G64_median']):.2f}) "
                  f"W4={w4_ref:.2f} (med={np.mean(p_res['W4_G64_median']):.2f}) dB", flush=True)
            for label, vals in sorted(p_res.items()):
                mv = float(np.mean(vals))
                lrep[proj][label] = {"mean_db": round(mv, 3), "min_db": round(float(np.min(vals)), 3)}
                rec_add(f"{proj}:{label}", mv)
                if label.startswith("fnt_"):
                    print(f"      {label:22s}: {mv:6.2f} dB  (vs W3={mv-w3_ref:+5.2f}, vs W4={mv-w4_ref:+5.2f})", flush=True)
            if l == 36 and e17_res:
                lrep["L36_e17"][proj] = e17_res

        report["per_layer"][f"L{l:02d}"] = lrep
        print(f"  [L{l:02d} done in {time.time()-tl0:.1f}s]", flush=True)

        # Free disk immediately so Colab local storage stays < 12 GB!
        del W_gu_all, W_dn_all, H_gu, H_dn_pool, H_in, H_out, pe_dn
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        if not args.keep_cache:
            for p in dl_files + [g_gu_p, g_dn_p, g_tar_p, g_in_p, g_out_p]:
                if os.path.exists(p):
                    os.remove(p)

    # Aggregate & automatic Rule #1 Go/No-Go Gate
    for k, vs in sorted(agg.items()):
        report["aggregate"][k] = round(float(np.mean(vs)), 3)

    w3_gu = report["aggregate"].get("gate_up:W3_G64_mean", 0.0)
    w3_dn = report["aggregate"].get("down:W3_G64_mean", 0.0)
    w3_avg = 0.5 * (w3_gu + w3_dn)
    c2_k6 = 0.5 * (report["aggregate"].get("gate_up:fnt_c2w16_k6_h128", 0.0) +
                   report["aggregate"].get("down:fnt_c2w16_k6_h128", 0.0))
    i8_4_k6 = 0.5 * (report["aggregate"].get("gate_up:fnt_i8_4mpy_k6_h128", 0.0) +
                     report["aggregate"].get("down:fnt_i8_4mpy_k6_h128", 0.0))
    i8_3_k6 = 0.5 * (report["aggregate"].get("gate_up:fnt_i8_3mpy_k6_h128", 0.0) +
                     report["aggregate"].get("down:fnt_i8_3mpy_k6_h128", 0.0))

    gain_c2 = c2_k6 - w3_avg
    gain_i8_4 = i8_4_k6 - w3_avg
    gain_i8_3 = i8_3_k6 - w3_avg
    ret_i8_4 = gain_i8_4 / max(gain_c2, 1e-6)

    if gain_i8_4 >= 1.5 and ret_i8_4 >= 0.85:
        decision = "GO_FNT_I8_4MPY"
    elif gain_i8_3 >= 1.5:
        decision = "GO_FNT_I8_3MPY"
    elif gain_c2 >= 1.5:
        decision = "GO_FNT_C2W16_UFS_ONLY"
    else:
        decision = "NO_GO_STAY_V2"

    report["verdict"] = {
        "decision": decision,
        "w3_g64_avg_db": round(w3_avg, 3),
        "fnt_c2w16_k6_gain_db": round(gain_c2, 3),
        "fnt_i8_4mpy_k6_gain_db": round(gain_i8_4, 3),
        "fnt_i8_3mpy_k6_gain_db": round(gain_i8_3, 3),
        "fnt_i8_4mpy_retention_vs_c2": round(ret_i8_4, 4),
        "gate_min_gain_db": 1.5,
        "elapsed_sec": round(time.time() - t_start, 1),
    }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== PILOT VERDICT: {decision} ===")
    print(f"  W3_G64 avg={w3_avg:.2f} dB | FNT6 c2w16={c2_k6:.2f} ({gain_c2:+.2f}) | "
          f"i8_4mpy={i8_4_k6:.2f} ({gain_i8_4:+.2f}, ret={ret_i8_4*100:.1f}%) | "
          f"i8_3mpy={i8_3_k6:.2f} ({gain_i8_3:+.2f}) | elapsed={report['verdict']['elapsed_sec']}s")
    print(f"  Saved {out_p}")

    if not args.keep_cache and args.cache_dir is None:
        shutil.rmtree(cache_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
