#!/usr/bin/env python3
"""
ws1_run_harmony_v2.py — Single-Pass Dual-V100 Harmony Quant v2 Driver (`W4_max_v2` + `A_iq_v2`).

Strictly keeps ZERO ABI break (exact Q4_LAYOUT_HVX_TILE32, scale_exp_bias=+7, 1M ctx,
Q4_TID_KV_V_CENTER=50, Dec 7 blk.40 MTP, BF16 token_embd) and includes ONLY the 4 levers
that strictly passed our 3-layer real-data out-of-sample pilot gate (`v2_pilot_gate.py`):
  - V2.1: Batched full-correlated `globalH` scale refit on ALL 10,240 routed experts
          (+0.05..+0.10 dB, 12/12 wins, strict per-row 0-regression guard, missed in v1!).
  - V2.2: Exact monotonic Gauss-Seidel quadratic integer coordinate descent `CD2 + globalH`
          on ALL `down_proj` (K=512, 2.44M-tok per-expert Gram: +0.22..+0.36 dB, 12/12 wins!).
          (Dropped on gate_up where OOS pilot showed 0.00 dB gain.)
  - V2.3: Router-conditioned g_{t,e}^2-weighted per-expert H_gu^(e) & H_dn^(e) gathered
          on-the-fly from strictly permissive `calib_corpus_v2_160x256.npz` (128x256 =
          32,768 real tokens, 16 languages, ZERO CC-BY-NC / NO no_robots, 0 shared 16-grams
          with held-out eval!), Empirical-Bayes blended (k_gu=4096, k_dn=8192) with
          `gostar77/qwen4-35b-a3b-hessians` (Apache-2.0, 2.44M tok): +0.39/+0.40 dB OOS!
  - V2.4: Closed-form asymmetric cross-layer `QEP` compensation (`arXiv:2504.09629`, MIT)
          separately tracked for `W4_max_v2` and `A_iq_v2` drifted residual streams
          (dense alpha=0.50 ridge=0.25 max_rel=0.06; routed gate_up alpha=0.35*n/(n+4096)
          ridge=0.50 max_rel=0.05; routed down alpha=0.40*n/(n+2048) ridge=0.40 max_rel=0.06
          — also compensates in-layer SwiGLU gate/up quant error!): +0.82..+1.10 dB OOS!
  - V2.5: Upgraded bit allocations (0 W2, 0 W4 dense in A_iq_v2, cliff-layer boosted
          L12,13,17,21-24,36; top-256 Q8 down outliers in W4_max_v2; max_exp <= 2144 KiB!).
  - V2.6: Calibrated `kv_v_center.f32` over all 32,768 permissive tokens (8x v1) AND
          Gram-calibrated Dec 7 `blk.40` MTP (instead of uncalibrated RTN in v1!).

Dropped per pilot negative results: MagR (-1.29..+0.09 dB), expert FWHT_SIGNS (-0.02..+0.01 dB),
gate_up CD (0.00 dB OOS), B_safe (blanket W2 KLD=0.298).

Evaluated lockstep in 100% EXACT FP32 on the EXACT SAME held-out 4,096-token
`eval_corpus_16x256.npz` as Harmony v1 for strict apples-to-apples comparison!

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import http.server
import json
import math
import os
import re
import secrets
import shutil
import socketserver
import sys
import tarfile
import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import colab_quantize_qwen4_hvx as cq
import colab_eval_qwen4_hvx as ce
import v2_math as vm

# Cliff layers identified in Harmony v1 eval_report.json (>60% of 40-layer cosine drop!)
CLIFF_LAYERS = {12, 13, 17, 21, 22, 23, 24, 36}

# Exact Harmony v1 per-layer cosines for live delta printout
V1_COS_W4 = [
    0.99973, 0.99970, 0.99954, 0.99928, 0.99914, 0.99900, 0.99885, 0.99870,
    0.99830, 0.99780, 0.99720, 0.99648, 0.99464, 0.99167, 0.99483, 0.99451,
    0.99298, 0.98757, 0.98858, 0.98784, 0.98630, 0.98078, 0.97553, 0.97033,
    0.97015, 0.97698, 0.97776, 0.97732, 0.97745, 0.98060, 0.98033, 0.97936,
    0.97863, 0.98525, 0.98460, 0.98410, 0.98087, 0.98105, 0.98063, 0.98026,
]
V1_COS_AIQ = [
    0.99919, 0.99907, 0.99852, 0.99780, 0.99733, 0.99686, 0.99648, 0.99601,
    0.99480, 0.99350, 0.99200, 0.99049, 0.98608, 0.97955, 0.98670, 0.98598,
    0.98260, 0.97185, 0.97350, 0.97199, 0.96889, 0.95775, 0.94786, 0.93890,
    0.93849, 0.95169, 0.95363, 0.95288, 0.95327, 0.95936, 0.95895, 0.95719,
    0.95592, 0.96879, 0.96754, 0.96654, 0.95981, 0.96015, 0.95902, 0.95816,
]

PROFILES_V2 = {
    "W4_max_v2": {
        "exp_target_gb": 17.27,   # all W4_G64 + top 256 cliff-weighted down_proj Q8_G64 (+67 MB vs v1)
        "min_exp_fmt": "W4",
        "hc_fmt": "Q8", "lm_fmt": "Q8", "ao_fmt": "Q8", "shexp_fmt": "Q8",
        "attn_q_fmt": "Q8", "dn_qkv_fmt": "Q8", "ssm_out_fmt": "Q8",
        "late_ssm_out_q8": True, "router_fmt": "BF16", "ple_fmt": "Q8",
        "q8_outliers": 256, "w6_outliers": 0, "hi_layers_q8": (0, 1, 38, 39),
        "pin_budget_gb": 4.90, "cliff_boost": 1.6,
    },
    "A_iq_v2": {
        "exp_target_gb": 13.16,   # ZERO W2! base W3_G64 (13.086G) + top 64 Q8 + 128 W6 + cliff W4
        "min_exp_fmt": "W3",
        "hc_fmt": "Q8", "lm_fmt": "W6", "ao_fmt": "Q8", "shexp_fmt": "Q8",
        "attn_q_fmt": "W6", "dn_qkv_fmt": "W6", "ssm_out_fmt": "W6",
        "late_ssm_out_q8": True,  # ssm_out=Q8 on L0,1,24..39, W6 (44.4 dB!) on L2..23 -> ZERO W4 dense!
        "router_fmt": "BF16", "ple_fmt": "Q8",
        "q8_outliers": 64, "w6_outliers": 128, "hi_layers_q8": (0, 1, 38, 39),
        "pin_budget_gb": 5.35, "cliff_boost": 2.0,
    },
}


def dense_policy_v2(tid: int, lid: int, prof: dict):
    """Same ABI mapping as cq.dense_policy, upgrading A_iq_v2 to ZERO W4 dense tensors!"""
    if tid in (
        cq.TID_HC_ATTN_NORM, cq.TID_HC_FFN_NORM, cq.TID_OUTPUT_HC_NORM,
        cq.TID_ATTN_Q_NORM, cq.TID_ATTN_K_NORM, cq.TID_SSM_NORM,
        cq.TID_SSM_A, cq.TID_SSM_DT_BIAS, cq.TID_SSM_CONV1D,
        cq.TID_PLE_NORM_KEY, cq.TID_PLE_NORM_QUERY, cq.TID_PLE_NORM_CONV, cq.TID_PLE_CONV1D,
        cq.TID_INDEXER_Q_NORM, cq.TID_INDEXER_K_NORM,
        cq.TID_NEXTN_ENORM, cq.TID_NEXTN_HNORM, cq.TID_NEXTN_HC_HEAD_NORM,
        cq.TID_FFN_GATE_INP_SHEXP,
    ):
        return ("F32", 0, False, None, False)
    if tid in (cq.TID_HC_ATTN_INJECT, cq.TID_HC_FFN_INJECT, cq.TID_SSM_BETA, cq.TID_SSM_ALPHA):
        return ("FP16", 0, False, None, False)
    if tid in (cq.TID_INDEXER_Q_PROJ, cq.TID_INDEXER_K_PROJ):
        return ("Q8", 64, False, f"grams/blk.{lid}.attn_qkv.input.safetensors" if lid < 40 else None, False)
    if lid == 40:
        if tid in (cq.TID_NEXTN_EH_PROJ_E, cq.TID_NEXTN_EH_PROJ_H,
                   cq.TID_NEXTN_HC_HEAD_DOWN, cq.TID_NEXTN_HC_HEAD_UP,
                   cq.TID_HC_ATTN_DOWN, cq.TID_HC_ATTN_UP, cq.TID_HC_FFN_DOWN, cq.TID_HC_FFN_UP,
                   cq.TID_ATTN_K, cq.TID_ATTN_V, cq.TID_ATTN_OUTPUT,
                   cq.TID_FFN_GATE_SHEXP, cq.TID_FFN_UP_SHEXP, cq.TID_FFN_DOWN_SHEXP):
            us = tid in (cq.TID_HC_ATTN_UP, cq.TID_HC_FFN_UP, cq.TID_NEXTN_HC_HEAD_UP)
            return ("Q8", 64, us, None, False)
        if tid == cq.TID_ATTN_Q:
            return ("Q8", 64, False, None, False)
        if tid == cq.TID_FFN_GATE_INP:
            return ("BF16", 0, False, None, False)
        return ("F32", 0, False, None, False)

    is_hi = lid in prof.get("hi_layers_q8", ())
    if tid == cq.TID_ATTN_Q:
        return ("Q8" if is_hi else prof["attn_q_fmt"], 64, False, f"grams/blk.{lid}.attn_qkv.input.safetensors", False)
    if tid in (cq.TID_ATTN_K, cq.TID_ATTN_V):
        return ("Q8", 64, False, f"grams/blk.{lid}.attn_qkv.input.safetensors", False)
    if tid == cq.TID_ATTN_OUTPUT:
        return ("Q8" if is_hi else prof["ao_fmt"], 64, False, f"grams/blk.{lid}.attn_output.input.safetensors", False)
    if tid in (cq.TID_GDN_QKV, cq.TID_GDN_GATE):
        return ("Q8" if is_hi else prof["dn_qkv_fmt"], 64, False, f"grams/blk.{lid}.ssm_inz.input.safetensors", False)
    if tid == cq.TID_SSM_OUT:
        if is_hi or (prof.get("late_ssm_out_q8", False) and (lid >= 24 or lid in CLIFF_LAYERS)):
            return ("Q8", 64, False, f"grams/blk.{lid}.ssm_out.input.safetensors", True)
        return (prof["ssm_out_fmt"], 64, False, f"grams/blk.{lid}.ssm_out.input.safetensors", True)
    if tid in (cq.TID_FFN_GATE_SHEXP, cq.TID_FFN_UP_SHEXP):
        return ("Q8" if is_hi else prof["shexp_fmt"], 64, False, f"grams/gram.r0.blk.{lid}.ffn_gate_up_shexp.bin", False)
    if tid == cq.TID_FFN_DOWN_SHEXP:
        return ("Q8" if is_hi else prof["shexp_fmt"], 64, False, None, False)
    if tid == cq.TID_FFN_GATE_INP:
        return ("BF16", 0, False, None, False)
    if tid in (cq.TID_HC_ATTN_DOWN, cq.TID_HC_FFN_DOWN):
        return (prof["hc_fmt"], 64, False, None, False)
    if tid in (cq.TID_HC_ATTN_UP, cq.TID_HC_FFN_UP):
        return (prof["hc_fmt"], 64, True, None, False)
    if tid in (cq.TID_PLE_KEY, cq.TID_PLE_VALUE):
        return (prof["ple_fmt"], 64, False, None, False)
    return ("F32", 0, False, None, False)


def solve_expert_alloc_v2(im: dict, rco_txt: str, pc: dict):
    """Boost sensitivity of verified v1 cliff layers (L12,13,17,21-24,36) cleanly via scaled copy of imatrix."""
    boost = float(pc.get("cliff_boost", 1.0))
    if boost != 1.0:
        im_b = {}
        for k, v in im.items():
            m = re.match(r"^blk\.(\d+)\.", k)
            if m and int(m.group(1)) in CLIFF_LAYERS and k.endswith(".in_sum2") and isinstance(v, np.ndarray):
                im_b[k] = v * boost
            else:
                im_b[k] = v
    else:
        im_b = im
    gi, di, probs_b, counts = cq.solve_expert_allocation(
        im_b, rco_txt, pc["exp_target_gb"], pc["q8_outliers"],
        min_exp_fmt=pc["min_exp_fmt"], w6_outliers=pc["w6_outliers"],
    )
    # Return true unboosted probs from im
    _, _, probs_true, counts_true = cq.solve_expert_allocation(
        im, rco_txt, pc["exp_target_gb"], 0, min_exp_fmt=pc["min_exp_fmt"], w6_outliers=0,
    )
    return gi, di, probs_true, counts_true


def start_lan_server(out_dir: str, port: int, token: str) -> threading.Thread:
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, fmt, *args): pass
        def _auth(self) -> bool:
            if not secrets.compare_digest(self.headers.get("X-Q4-Token", ""), token):
                self.send_response(403); self.send_header("Content-Length", "0"); self.end_headers()
                return False
            return True
        def _safe_path(self) -> Optional[str]:
            name = self.path.split("?", 1)[0].lstrip("/")
            if not name or "/" in name or "\\" in name or ".." in name:
                return None
            return os.path.join(out_dir, name)
        def do_GET(self):
            if not self._auth(): return
            if self.path == "/_list":
                items = [{"name": fn, "size": os.path.getsize(os.path.join(out_dir, fn))}
                         for fn in sorted(os.listdir(out_dir)) if os.path.isfile(os.path.join(out_dir, fn))]
                body = json.dumps({"files": items, "tmp_free_gb": round(shutil.disk_usage(out_dir).free / 1e9, 2)}).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
                return
            fp = self._safe_path()
            if not fp or not os.path.isfile(fp):
                self.send_response(404); self.send_header("Content-Length", "0"); self.end_headers(); return
            sz = os.path.getsize(fp)
            rng = self.headers.get("Range")
            start, end, status = 0, sz - 1, 200
            if rng and rng.startswith("bytes="):
                m = re.match(r"bytes=(\d+)-(\d*)", rng)
                if m:
                    start = int(m.group(1))
                    end = min(int(m.group(2)) if m.group(2) else (sz - 1), sz - 1)
                    status = 206
            length = max(0, end - start + 1) if sz > 0 else 0
            self.send_response(status); self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{sz}")
            self.end_headers()
            if length > 0:
                with open(fp, "rb") as f:
                    f.seek(start); rem = length
                    while rem > 0:
                        buf = f.read(min(rem, 4 * 1024 * 1024))
                        if not buf: break
                        self.wfile.write(buf); rem -= len(buf)
        def do_DELETE(self):
            if not self._auth(): return
            fp = self._safe_path()
            if fp and os.path.isfile(fp) and fp.endswith((".q4exp", ".q4exp.sha256", ".q4exp.json")):
                try: os.remove(fp)
                except OSError: pass
                self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"OK")
                return
            self.send_response(403); self.send_header("Content-Length", "0"); self.end_headers()

    class ThreadedTCP(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True; allow_reuse_address = True

    srv = ThreadedTCP(("0.0.0.0", port), Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return th


@torch.no_grad()
def gdn_pre_out(
    x: torch.Tensor,
    w_qkv: torch.Tensor, w_z: torch.Tensor, w_b: torch.Tensor, w_a: torch.Tensor,
    ssm_a: torch.Tensor, dt_bias: torch.Tensor, conv_w: torch.Tensor, ssm_norm: torch.Tensor,
    *, grouped_vheads: bool, hk: int = 16, hv: int = 32, hd: int = 128,
) -> torch.Tensor:
    """Exact FP32 Gated DeltaNet recurrence up to yn [B, T, 4096] BEFORE out_proj!
    Allows capturing exact out_proj input for QEP compensation."""
    B, T, _ = x.shape
    xf = x.float()
    qkv = F.linear(xf, w_qkv.float())
    z = F.linear(xf, w_z.float()).reshape(B, T, hv, hd)
    beta = torch.sigmoid(F.linear(xf, w_b.float()))
    alpha_raw = F.linear(xf, w_a.float())
    g = torch.exp(ssm_a.float().view(1, 1, hv) * F.softplus(alpha_raw + dt_bias.float().view(1, 1, hv)))
    # Depthwise causal conv1d k=4
    qkv_t = qkv.transpose(1, 2)
    qkv_pad = F.pad(qkv_t, (3, 0))
    h = F.silu(F.conv1d(qkv_pad, conv_w.float().unsqueeze(1), groups=qkv.shape[-1]).transpose(1, 2))
    q_dim = hk * hd
    q = ce.l2_norm(h[..., :q_dim].reshape(B, T, hk, hd))
    k = ce.l2_norm(h[..., q_dim:2 * q_dim].reshape(B, T, hk, hd))
    v = h[..., 2 * q_dim:].reshape(B, T, hv, hd)
    if grouped_vheads:
        q_exp = q.repeat_interleave(hv // hk, dim=2)
        k_exp = k.repeat_interleave(hv // hk, dim=2)
    else:
        q_exp = q.repeat(1, 1, hv // hk, 1)
        k_exp = k.repeat(1, 1, hv // hk, 1)
    S = torch.zeros((B, hv, hd, hd), dtype=torch.float32, device=x.device)
    o = torch.empty((B, T, hv, hd), dtype=torch.float32, device=x.device)
    inv_sqrt_hd = 1.0 / math.sqrt(float(hd))
    for t in range(T):
        kt = k_exp[:, t]; qt = q_exp[:, t]; vt = v[:, t]
        gt = g[:, t].unsqueeze(-1); bt = beta[:, t].unsqueeze(-1)
        kv = torch.einsum("bhrc,bhr->bhc", S, kt)
        delta = (vt - gt * kv) * bt
        S = S * gt.unsqueeze(-1) + torch.einsum("bhr,bhc->bhrc", kt, delta)
        o[:, t] = torch.einsum("bhrc,bhr->bhc", S, qt) * inv_sqrt_hd
    inv_rms = torch.rsqrt(o.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    return (o * inv_rms * ssm_norm.float().view(1, 1, 1, hd) * torch.sigmoid(z)).reshape(B, T, hv * hd)


@torch.no_grad()
def qsa_pre_out(
    x: torch.Tensor,
    w_q: torch.Tensor, w_k: torch.Tensor, w_v: torch.Tensor,
    qn: torch.Tensor, kn: torch.Tensor,
    *, nh: int = 16, nkv: int = 2, hd: int = 256, n_rot: int = 64,
    v_sum_out: Optional[List[torch.Tensor]] = None,
) -> torch.Tensor:
    """Exact QSA attention up to gated [B, T, 4096] BEFORE o_proj!"""
    B, T, _ = x.shape
    xf = x.float()
    qf = F.linear(xf, w_q.float()).reshape(B, T, nh, 2, hd)
    q_raw, q_gate = qf[:, :, :, 0, :], qf[:, :, :, 1, :]
    k_raw = F.linear(xf, w_k.float()).reshape(B, T, nkv, hd)
    v = F.linear(xf, w_v.float()).reshape(B, T, nkv, hd)
    if v_sum_out is not None:
        v_sum_out.append(v.reshape(B * T, nkv * hd).sum(dim=0, dtype=torch.float64).cpu())
    pos = torch.arange(T, device=x.device, dtype=torch.int64)
    q = ce.rope_neox_partial(ce.rms_norm(q_raw, qn), pos, n_rot)
    k = ce.rope_neox_partial(ce.rms_norm(k_raw, kn), pos, n_rot)
    attn = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.repeat_interleave(nh // nkv, dim=2).transpose(1, 2),
        v.repeat_interleave(nh // nkv, dim=2).transpose(1, 2),
        is_causal=True, scale=1.0 / math.sqrt(float(hd)),
    ).transpose(1, 2)
    return (attn * torch.sigmoid(q_gate)).reshape(B, T, nh * hd)


def safe_f16(t: torch.Tensor) -> torch.Tensor:
    """Clamp to safe IEEE-754 FP16 range (<=60000) so outlier experts like L36.e17 never Inf."""
    return t.float().clamp(-60000.0, 60000.0).to(torch.float16)


def f16_linear(x_f32: torch.Tensor, w_f32: torch.Tensor) -> torch.Tensor:
    """Fast Volta V100 FP16 TensorCore GEMM returning FP32 (overflow-safe fallback to FP32)."""
    if float(x_f32.abs().max().item()) > 4096.0:
        return F.linear(x_f32.float(), w_f32.float())
    return F.linear(x_f32.to(torch.float16), w_f32.to(torch.float16)).float()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles", default="W4_max_v2,A_iq_v2")
    ap.add_argument("--out-dir", default="/tmp/q4_harmony_v2/out")
    ap.add_argument("--persist-dir", default="<WORKSTATION_HOME>/q4_harmony_quant/v2_persist")
    ap.add_argument("--cache-dir", default="/tmp/q4_harmony_v2/cache")
    ap.add_argument("--eval-corpus", default="<WORKSTATION_HOME>/q4_harmony_quant/eval_corpus_16x256.npz")
    ap.add_argument("--calib-corpus", default="<WORKSTATION_HOME>/q4_harmony_quant/calib_corpus_v2_160x256.npz")
    ap.add_argument("--calib-seqs", type=int, default=128, help="128 x 256 = 32,768 permissive tokens")
    ap.add_argument("--val-seqs", type=int, default=16, help="Strictly separate calib-tail seqs for lm_head QEP check")
    ap.add_argument("--k-gu", type=float, default=4096.0, help="EB shrinkage prior weight for H_gu^(e) (pilot optimal=4096)")
    ap.add_argument("--k-dn", type=float, default=8192.0, help="EB shrinkage prior weight for H_dn^(e)")
    ap.add_argument("--qep-dense-alpha", type=float, default=0.50)
    ap.add_argument("--qep-dense-ridge", type=float, default=0.25)
    ap.add_argument("--qep-gu-alpha", type=float, default=0.35)
    ap.add_argument("--qep-dn-alpha", type=float, default=0.40)
    ap.add_argument("--dn-cd-sweeps", type=int, default=2)
    ap.add_argument("--model-repo", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--gram-repo", default="gostar77/qwen4-35b-a3b-hessians")
    ap.add_argument("--min-free-gb", type=float, default=14.0)
    ap.add_argument("--serve-port", type=int, default=18422)
    ap.add_argument("--token-file", default="/tmp/q4_harmony_v2/lan_token_v2.txt")
    ap.add_argument("--pack-mtp", action="store_true", default=True)
    ap.add_argument("--emit-sidecars", action="store_true", default=True)
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download
    from safetensors.torch import safe_open

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.persist_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)

    if os.path.exists(args.token_file):
        lan_tok = open(args.token_file).read().strip()
    else:
        lan_tok = secrets.token_hex(16)
        with open(args.token_file, "w") as tf:
            tf.write(lan_tok)
        os.chmod(args.token_file, 0o600)
    start_lan_server(args.out_dir, args.serve_port, lan_tok)
    print(f"[LAN-v2] Authenticated HTTP Range+DELETE server on :{args.serve_port} (out={args.out_dir})", flush=True)

    n_gpus = torch.cuda.device_count()
    assert n_gpus >= 1
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1") if n_gpus >= 2 else dev0
    prof_names = [p.strip() for p in args.profiles.split(",") if p.strip()]
    prof_cfgs = {pn: dict(PROFILES_V2[pn]) for pn in prof_names}
    try:
        torch.backends.cuda.preferred_linalg_library("cusolver")
    except Exception:
        pass
    cq.hadamard_matrix(64, dev0)
    if n_gpus >= 2:
        cq.hadamard_matrix(64, dev1)
    print(
        f"=== HARMONY QUANT v2 | GPUs={n_gpus} ({torch.cuda.get_device_name(0)}) | profiles={prof_names} ===\n"
        f"    calib={args.calib_seqs}x256 ({args.calib_seqs*256:,} tok) | k_gu={args.k_gu} k_dn={args.k_dn} "
        f"| qep(dense={args.qep_dense_alpha},gu={args.qep_gu_alpha},dn={args.qep_dn_alpha}) | dn_cd={args.dn_cd_sweeps}",
        flush=True,
    )

    idx_path = hf_hub_download(args.model_repo, "model.safetensors.index.json", local_dir=args.cache_dir)
    weight_map: Dict[str, str] = json.load(open(idx_path))["weight_map"]
    im_path = hf_hub_download("unsloth/Qwen4-35B-A3B-GGUF", "imatrix_unsloth.gguf_file", local_dir=args.cache_dir)
    rco_path = hf_hub_download(
        "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        "tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.rco-allocation.txt",
        local_dir=args.cache_dir,
    )
    im = cq.parse_gguf_imatrix(im_path)
    rco_txt = open(rco_path).read()
    allocs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    probs_ref = counts_ref = None
    for pn in prof_names:
        gi, di, probs, counts = solve_expert_alloc_v2(im, rco_txt, prof_cfgs[pn])
        allocs[pn] = (gi, di)
        probs_ref, counts_ref = probs, counts
        print(
            f"  [alloc {pn:9s}] gu={ {cq.LADDER[i]: int((gi==i).sum()) for i in range(5) if (gi==i).any()} } "
            f"dn={ {cq.LADDER[i]: int((di==i).sum()) for i in range(5) if (di==i).any()} }",
            flush=True,
        )
    np.save(os.path.join(args.persist_dir, "expert_probs_40x256.npy"), probs_ref.astype(np.float32))
    cq.write_profile_q4p(os.path.join(args.persist_dir, "expert_freq_40x256.q4p"), counts_ref, probs_ref)
    del im; gc.collect()

    # Load exact same held-out 16x256 eval corpus as v1!
    ev_corp = np.load(args.eval_corpus, allow_pickle=True)
    ev_tok_all = ev_corp["tok_all"].astype(np.int64)
    ev_domains = [str(x) for x in ev_corp["domains"].tolist()]
    ev_ple_cpu = torch.from_numpy((ev_corp["ple_emb_bf16"].astype(np.uint32) << 16).view(np.float32).copy())
    ev_inp = ev_tok_all[:, :-1]
    ev_tgt = ev_tok_all[:, 1:]
    Be_ev, Te_ev = ev_inp.shape

    # Load strictly permissive calibration corpus (zero overlap with eval!)
    cal_corp = np.load(args.calib_corpus, allow_pickle=True)
    cal_tot = min(args.calib_seqs + args.val_seqs, cal_corp["tok_all"].shape[0])
    Bc = min(args.calib_seqs, cal_tot)
    Bv = cal_tot - Bc
    cal_tok_all = cal_corp["tok_all"][:cal_tot].astype(np.int64)
    cal_inp = cal_tok_all[:, :-1]
    cal_ple_uniq = cal_corp["ple_uniq_u16"]                # [U, 128] uint16
    cal_ple_inv = cal_corp["ple_inv_u32"][:cal_tot]        # [cal_tot, 256, 16] uint32
    cal_doms = [str(x) for x in cal_corp["domains"][:Bc].tolist()]
    cal_sources = json.loads(str(cal_corp["sources_json"].item())) if "sources_json" in cal_corp.files else {}
    print(f"  [calib] {Bc}x256={Bc*256:,} train + {Bv}x256={Bv*256:,} val | domains={ {d: cal_doms.count(d) for d in sorted(set(cal_doms))} }", flush=True)

    def get_cal_ple_chunk(i0: int, i1: int, dev: torch.device) -> torch.Tensor:
        u16 = cal_ple_uniq[cal_ple_inv[i0:i1]].reshape(i1 - i0, 256, 2048)
        return torch.from_numpy((u16.astype(np.uint32) << 16).view(np.float32).copy()).to(dev)

    # Pin shards 00031..00033 in /tmp RAM tmpfs
    pinned_shards = {
        "model-00031-of-00033.safetensors",
        "model-00032-of-00033.safetensors",
        "model-00033-of-00033.safetensors",
    }
    print("[init] Pinning shards 00031..00033...", flush=True)
    with ThreadPoolExecutor(max_workers=3) as ep:
        list(ep.map(lambda sn: hf_hub_download(args.model_repo, sn, local_dir=args.cache_dir), sorted(pinned_shards)))
    print(f"[init] Pinned shards ready. /tmp free={shutil.disk_usage(args.out_dir).free/1e9:.1f} GB", flush=True)

    shard_dense_keys: Dict[str, List[str]] = {}
    for k, sn in weight_map.items():
        if not cq.should_skip_hf_key(k) and not k.startswith("mtp."):
            shard_dense_keys.setdefault(sn, []).append(k)

    def layer_exp_shards(l: int) -> List[str]:
        s1 = weight_map[f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"]
        s2 = weight_map[f"model.language_model.layers.{l}.mlp.experts.down_proj"]
        return [s1] if s1 == s2 else [s1, s2]

    def layer_dense_keys(l: int) -> List[str]:
        pfx = f"model.language_model.layers.{l}."
        return sorted(k for k in weight_map if k.startswith(pfx) and not cq.should_skip_hf_key(k))

    def layer_gram_rels(l: int) -> List[str]:
        out = [
            f"grams/gram.r0.blk.{l}.ffn_gate_up_exps.bin",
            f"grams/gram.r0.blk.{l}.ffn_down_exps.bin",
            f"grams/gram.r0.blk.{l}.ffn_gate_up_shexp.bin",
            f"grams/experts/blk.{l}.ffn_down_exps.tar",
        ]
        if l % 4 == 3:
            out += [f"grams/blk.{l}.attn_qkv.input.safetensors", f"grams/blk.{l}.attn_output.input.safetensors"]
        else:
            out += [f"grams/blk.{l}.ssm_inz.input.safetensors", f"grams/blk.{l}.ssm_out.input.safetensors"]
        return out

    stray_dir = os.path.join(args.persist_dir, "stray_dense")
    dense_part_dir = os.path.join(args.persist_dir, "dense_layers")
    os.makedirs(stray_dir, exist_ok=True)
    os.makedirs(dense_part_dir, exist_ok=True)

    def prefetch_layer(l: int) -> None:
        if l >= 40: return
        needed_sh = set(layer_exp_shards(l))
        for k in layer_dense_keys(l):
            sn = weight_map[k]
            if sn not in pinned_shards and not os.path.exists(os.path.join(stray_dir, k.replace("/", "_") + ".pt")):
                needed_sh.add(sn)
        jobs = [(args.model_repo, "model", sn) for sn in sorted(needed_sh)]
        jobs += [(args.gram_repo, "dataset", gr) for gr in layer_gram_rels(l)]
        def _dl(j):
            repo, rt, fn = j
            if not os.path.exists(os.path.join(args.cache_dir, fn)):
                hf_hub_download(repo, fn, repo_type=rt, local_dir=args.cache_dir)
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(_dl, jobs))

    def harvest_stray_dense(shard_name: str, cur_layer: int) -> None:
        if shard_name in pinned_shards: return
        sp = os.path.join(args.cache_dir, shard_name)
        todo = []
        for k in shard_dense_keys.get(shard_name, []):
            m = re.match(r"^model\.language_model\.layers\.(\d+)\.", k)
            if m and int(m.group(1)) > cur_layer:
                out_pt = os.path.join(stray_dir, k.replace("/", "_") + ".pt")
                if not os.path.exists(out_pt):
                    todo.append((k, out_pt))
        if todo and os.path.exists(sp):
            with safe_open(sp, framework="pt", device="cpu") as sf:
                for k, out_pt in todo:
                    torch.save(sf.get_tensor(k).clone(), out_pt)
            print(f"    [stray] Cached {len(todo)} future dense keys from {shard_name}", flush=True)

    def load_gram_local(rel_path: str, dev: torch.device, tile_gdn: bool = False) -> Optional[torch.Tensor]:
        gp = os.path.join(args.cache_dir, rel_path)
        if not os.path.exists(gp):
            try:
                gp = hf_hub_download(args.gram_repo, rel_path, repo_type="dataset", local_dir=args.cache_dir)
            except Exception:
                return None
        H = cq.load_gram_safetensors(gp, dev) if rel_path.endswith(".safetensors") else cq.load_radgram2_bytes(open(gp, "rb").read(), dev)[0]
        if tile_gdn:
            H = cq.gdn_vhead_grouped_to_tiled_gram(H, 128)
        return H

    eval_ckpt = os.path.join(args.persist_dir, "eval_ckpt_v2.pt")
    tap_layers = {20: 0, 24: 1, 28: 2, 32: 3, 36: 4}
    if os.path.exists(eval_ckpt):
        ck = torch.load(eval_ckpt, map_location="cpu", weights_only=False)
        start_layer = int(ck["next_layer"])
        R_ev_fp = ck["R_ev_fp"]; R_ev_q = ck["R_ev_q"]
        R_cal_fp = ck["R_cal_fp"]; R_cal_q = ck["R_cal_q"]
        taps_bf16 = ck["taps_bf16"]; taps_prof = ck["taps_prof"]
        qsa_v_means_cal = ck["qsa_v_means_cal"]; qsa_v_means_ev = ck["qsa_v_means_ev"]
        layer_cos = ck["layer_cos"]; router_agree = ck["router_agree"]
        qep_log = ck["qep_log"]; exp_reports = ck["exp_reports"]; norm_log = ck["norm_log"]
        print(f"[RESUME] Resuming Harmony v2 at layer L{start_layer:02d}", flush=True)
    else:
        with safe_open(os.path.join(args.cache_dir, weight_map["model.language_model.embed_tokens.weight"]), framework="pt", device="cpu") as sf:
            ew = sf.get_tensor("model.language_model.embed_tokens.weight")
            e_ev = ew[torch.from_numpy(ev_inp).long()].float()
            R_ev_fp = e_ev.unsqueeze(2).repeat(1, 1, 4, 1).reshape(Be_ev, Te_ev, 8192).contiguous()
            R_ev_q = {pn: R_ev_fp.clone() for pn in prof_names}
            # Calibration residual states stored in FP16 on host RAM (~600 MB each)
            e_cal = ew[torch.from_numpy(cal_inp).long()].to(torch.float16)
            R_cal_fp = e_cal.unsqueeze(2).repeat(1, 1, 4, 1).reshape(cal_tot, 256, 8192).contiguous()
            R_cal_q = {pn: R_cal_fp.clone() for pn in prof_names}
            del ew, e_ev, e_cal
        taps_bf16 = {}; taps_prof = {pn: {} for pn in prof_names}
        qsa_v_means_cal = {}; qsa_v_means_ev = {}
        layer_cos = {pn: [] for pn in prof_names}
        router_agree = {pn: [] for pn in prof_names}
        qep_log = {pn: [] for pn in prof_names}
        exp_reports = {pn: [] for pn in prof_names}
        norm_log = []
        start_layer = 0

    bg_exec = ThreadPoolExecutor(max_workers=1)
    pf_future = bg_exec.submit(prefetch_layer, start_layer) if start_layer < 40 else None
    t_run0 = time.time()

    try:
        for l in range(start_layer, 40):
            while shutil.disk_usage(args.out_dir).free < args.min_free_gb * 1e9:
                print(f"  [backpressure] /tmp free={shutil.disk_usage(args.out_dir).free/1e9:.1f}G; waiting...", flush=True)
                time.sleep(5.0)
            tl0 = time.time()
            if pf_future is not None:
                pf_future.result()
            t_dl = time.time() - tl0
            pf_future = bg_exec.submit(prefetch_layer, l + 1) if (l + 1) < 40 else None

            tq0 = time.time()
            is_qsa = (l % 4 == 3)
            pfx = f"model.language_model.layers.{l}."
            dkeys = layer_dense_keys(l)
            bf16_sd: Dict[str, torch.Tensor] = {}
            by_s: Dict[str, List[str]] = {}
            for k in dkeys:
                stp = os.path.join(stray_dir, k.replace("/", "_") + ".pt")
                if os.path.exists(stp):
                    bf16_sd[k] = torch.load(stp, map_location="cpu", weights_only=True)
                else:
                    by_s.setdefault(weight_map[k], []).append(k)
            for sn, ks in sorted(by_s.items()):
                sp = os.path.join(args.cache_dir, sn)
                if not os.path.exists(sp):
                    sp = hf_hub_download(args.model_repo, sn, local_dir=args.cache_dir)
                with safe_open(sp, framework="pt", device="cpu") as sf:
                    for k in ks:
                        bf16_sd[k] = sf.get_tensor(k)

            # Expand & normalize all dense BF16 tensors once into tid-keyed map
            norm_dense: Dict[int, tuple] = {}
            for k in dkeys:
                for item in cq.expand_and_normalize_hf_tensor(k, bf16_sd[k], norm_log):
                    norm_dense[item[1]] = item  # (lname, tid, lid, rh, tensor, is_prom)

            # Load routed experts BF16 on CPU
            k_gu = pfx + "mlp.experts.gate_up_proj"
            k_dn = pfx + "mlp.experts.down_proj"
            sh_gu, sh_dn = weight_map[k_gu], weight_map[k_dn]
            with safe_open(os.path.join(args.cache_dir, sh_gu), framework="pt", device="cpu") as sf:
                W_gu_all = sf.get_tensor(k_gu)
            with safe_open(os.path.join(args.cache_dir, sh_dn), framework="pt", device="cpu") as sf:
                W_dn_all = sf.get_tensor(k_dn)

            # Helper to fetch normalized BF16 tensor on dev0 (tiled V-head order!)
            def nb_t(tid: int, dev=dev0) -> torch.Tensor:
                return norm_dense[tid][4].to(dev, dtype=torch.float32)

            # -----------------------------------------------------------------
            # STEP 1: Exact BF16 Calibration Attn/GDN forward (Bc+Bv seqs, FP16 store)
            # -----------------------------------------------------------------
            xa_cal_fp = torch.empty((cal_tot * 256, 2048), dtype=torch.float16)
            yo_in_cal_fp = torch.empty((cal_tot * 256, 4096), dtype=torch.float16)  # tiled order!
            xf_cal_fp = torch.empty((cal_tot * 256, 2048), dtype=torch.float16)
            R_cal_mid_fp = torch.empty_like(R_cal_fp)
            iff_cal_fp = torch.empty((cal_tot, 256, 4), dtype=torch.float16)
            v_sums_cal: List[torch.Tensor] = []

            with torch.no_grad():
                hc_an, hc_ad, hc_au, hc_ai = nb_t(cq.TID_HC_ATTN_NORM), nb_t(cq.TID_HC_ATTN_DOWN), nb_t(cq.TID_HC_ATTN_UP), nb_t(cq.TID_HC_ATTN_INJECT)
                hc_fn, hc_fd, hc_fu, hc_fi = nb_t(cq.TID_HC_FFN_NORM), nb_t(cq.TID_HC_FFN_DOWN), nb_t(cq.TID_HC_FFN_UP), nb_t(cq.TID_HC_FFN_INJECT)
                if l == 1:
                    ple_t = (nb_t(cq.TID_PLE_KEY), nb_t(cq.TID_PLE_VALUE), nb_t(cq.TID_PLE_NORM_KEY),
                             nb_t(cq.TID_PLE_NORM_QUERY), nb_t(cq.TID_PLE_NORM_CONV), nb_t(cq.TID_PLE_CONV1D))
                if is_qsa:
                    wq_b, wk_b, wv_b, qn_b, kn_b, wo_b = nb_t(cq.TID_ATTN_Q), nb_t(cq.TID_ATTN_K), nb_t(cq.TID_ATTN_V), nb_t(cq.TID_ATTN_Q_NORM), nb_t(cq.TID_ATTN_K_NORM), nb_t(cq.TID_ATTN_OUTPUT)
                else:
                    gdn_b = (nb_t(cq.TID_GDN_QKV), nb_t(cq.TID_GDN_GATE), nb_t(cq.TID_SSM_BETA), nb_t(cq.TID_SSM_ALPHA),
                             nb_t(cq.TID_SSM_A), nb_t(cq.TID_SSM_DT_BIAS), nb_t(cq.TID_SSM_CONV1D), nb_t(cq.TID_SSM_NORM))
                    wo_b = nb_t(cq.TID_SSM_OUT)

                for i0 in range(0, cal_tot, 16):
                    i1 = min(i0 + 16, cal_tot)
                    Rb = R_cal_fp[i0:i1].to(dev0, dtype=torch.float32)
                    if l == 1:
                        Rb = ce.ple_block_forward(Rb, get_cal_ple_chunk(i0, i1, dev0), *ple_t)
                    xa, ia = ce.hc_read(Rb, hc_an, hc_ad, hc_au, hc_ai)
                    xa_cal_fp[i0 * 256:i1 * 256] = xa.reshape(-1, 2048).half().cpu()
                    if is_qsa:
                        # Accumulate kv_v_center ONLY on Bc train tokens (strictly 0 eval/val leakage!)
                        vs = v_sums_cal if i0 < Bc else None
                        if vs is not None and i1 > Bc:
                            yo1 = qsa_pre_out(xa[:Bc - i0], wq_b, wk_b, wv_b, qn_b, kn_b, v_sum_out=v_sums_cal)
                            yo2 = qsa_pre_out(xa[Bc - i0:], wq_b, wk_b, wv_b, qn_b, kn_b)
                            yo = torch.cat([yo1, yo2], 0)
                        else:
                            yo = qsa_pre_out(xa, wq_b, wk_b, wv_b, qn_b, kn_b, v_sum_out=vs)
                    else:
                        # Using normalized TILED tensors -> grouped_vheads=False matches exact HF BF16!
                        yos = []
                        for j0 in range(0, i1 - i0, 8):
                            yos.append(gdn_pre_out(xa[j0:j0 + 8], *gdn_b, grouped_vheads=False))
                        yo = torch.cat(yos, 0)
                    yo_in_cal_fp[i0 * 256:i1 * 256] = yo.reshape(-1, 4096).half().cpu()
                    ya = f16_linear(yo, wo_b)
                    Rb = ce.hc_write(Rb, ya, ia)
                    R_cal_mid_fp[i0:i1] = Rb.half().cpu()
                    xf, iff = ce.hc_read(Rb, hc_fn, hc_fd, hc_fu, hc_fi)
                    xf_cal_fp[i0 * 256:i1 * 256] = xf.reshape(-1, 2048).half().cpu()
                    iff_cal_fp[i0:i1] = iff.half().cpu()

                if is_qsa:
                    qsa_v_means_cal[l] = (torch.stack(v_sums_cal, 0).sum(dim=0) / float(Bc * 256)).float()

                # Precompute BF16 shared expert input/act for QEP on down_shexp + advance R_cal_fp MoE (2 GPUs!)
                sh_gi, sh_g, sh_u, sh_d = nb_t(cq.TID_FFN_GATE_INP_SHEXP).reshape(-1), nb_t(cq.TID_FFN_GATE_SHEXP), nb_t(cq.TID_FFN_UP_SHEXP), nb_t(cq.TID_FFN_DOWN_SHEXP)
                w_rtr = nb_t(cq.TID_FFN_GATE_INP)
                sh_act_fp = torch.empty((Bc * 256, sh_g.shape[0]), dtype=torch.float16)
                y_moe_fp = torch.empty((cal_tot * 256, 2048), dtype=torch.float32)
                ti_fp_l, tw_fp_l = [], []
                for i0 in range(0, cal_tot * 256, 4096):
                    i1 = min(i0 + 4096, cal_tot * 256)
                    xb = xf_cal_fp[i0:i1].to(dev0, dtype=torch.float32)
                    p = torch.softmax(F.linear(xb, w_rtr), dim=-1)
                    tw, ti = torch.topk(p, k=8, dim=-1, sorted=True)
                    tw = tw / tw.sum(dim=-1, keepdim=True).clamp(min=2.0 ** -14)
                    ti_fp_l.append(ti.cpu()); tw_fp_l.append(tw.cpu())
                    sg = torch.sigmoid(xb @ sh_gi).unsqueeze(-1)
                    ac = F.silu(f16_linear(xb, sh_g)) * f16_linear(xb, sh_u)
                    if i0 < Bc * 256:
                        sh_act_fp[i0:min(i1, Bc * 256)] = ac[:min(i1, Bc * 256) - i0].half().cpu()
                    y_moe_fp[i0:i1] = (sg * f16_linear(ac, sh_d)).cpu()
                ti_fp = torch.cat(ti_fp_l, 0).numpy()
                tw_fp = torch.cat(tw_fp_l, 0).numpy()

                def fwd_bf16_exp_slice(e0: int, e1: int, dev: torch.device) -> torch.Tensor:
                    acc = torch.zeros((cal_tot * 256, 2048), dtype=torch.float32)
                    # Build inverted token lists once via argsort (10x faster than np.where in loop!)
                    flat_e = ti_fp.reshape(-1)
                    m_sl = (flat_e >= e0) & (flat_e < e1)
                    pos_idx = np.nonzero(m_sl)[0]
                    if pos_idx.size == 0:
                        return acc
                    e_vals = flat_e[pos_idx]
                    order = np.argsort(e_vals, kind="stable")
                    pos_s = pos_idx[order]; e_s = e_vals[order]
                    tok_s = pos_s >> 3; sl_s = pos_s & 7
                    bounds = np.searchsorted(e_s, np.arange(e0, e1 + 1))
                    for e in range(e0, e1):
                        a, b = int(bounds[e - e0]), int(bounds[e - e0 + 1])
                        if a == b: continue
                        t_np = tok_s[a:b]
                        xe = xf_cal_fp[t_np].to(dev, dtype=torch.float16)
                        wg_all = W_gu_all[e].to(dev, dtype=torch.float16)
                        if wg_all.shape == (2048, 1024): wg_all = wg_all.T.contiguous()
                        wd = W_dn_all[e].to(dev, dtype=torch.float16)
                        if wd.shape == (512, 2048): wd = wd.T.contiguous()
                        gu = F.linear(xe, wg_all).float()
                        act = safe_f16(F.silu(gu[:, :512]) * gu[:, 512:])
                        ge = torch.from_numpy(tw_fp[t_np, sl_s[a:b]]).to(dev, dtype=torch.float32).unsqueeze(-1)
                        ye = (F.linear(act, wd).float() * ge).cpu()
                        acc.index_add_(0, torch.from_numpy(t_np).long(), ye)
                    return acc

                if n_gpus >= 2:
                    with ThreadPoolExecutor(max_workers=2) as pe:
                        fa = pe.submit(fwd_bf16_exp_slice, 0, 128, dev0)
                        fb = pe.submit(fwd_bf16_exp_slice, 128, 256, dev1)
                        y_moe_fp += fa.result() + fb.result()
                else:
                    y_moe_fp += fwd_bf16_exp_slice(0, 256, dev0)
                R_cal_fp = safe_f16(ce.hc_write(R_cal_mid_fp.float(), y_moe_fp.reshape(cal_tot, 256, 2048), iff_cal_fp.float()))
                del R_cal_mid_fp, iff_cal_fp, y_moe_fp, ti_fp, tw_fp

            # Load gostar77 layer dense & expert Grams once
            H_attn_in_g = load_gram_local(f"grams/blk.{l}.attn_qkv.input.safetensors" if is_qsa else f"grams/blk.{l}.ssm_inz.input.safetensors", dev0)
            H_attn_out_g = load_gram_local(f"grams/blk.{l}.attn_output.input.safetensors" if is_qsa else f"grams/blk.{l}.ssm_out.input.safetensors", dev0, tile_gdn=not is_qsa)
            H_sh_gu_g = load_gram_local(f"grams/gram.r0.blk.{l}.ffn_gate_up_shexp.bin", dev0)
            H_gu_gostar_0 = load_gram_local(f"grams/gram.r0.blk.{l}.ffn_gate_up_exps.bin", dev0)
            H_dn_pool_0 = load_gram_local(f"grams/gram.r0.blk.{l}.ffn_down_exps.bin", dev0)
            H_gu_gostar_1 = H_gu_gostar_0.to(dev1) if n_gpus >= 2 else H_gu_gostar_0
            H_dn_pool_1 = H_dn_pool_0.to(dev1) if n_gpus >= 2 else H_dn_pool_0
            tar_p = os.path.join(args.cache_dir, f"grams/experts/blk.{l}.ffn_down_exps.tar")
            per_exp_grams: Dict[int, bytes] = {}
            with tarfile.open(tar_p, "r") as tf:
                for mem in tf.getmembers():
                    m_e = re.search(r"ffn_down_exps\.(\d+)\.bin$", mem.name)
                    if m_e:
                        per_exp_grams[int(m_e.group(1))] = tf.extractfile(mem).read()

            # Optional W4 HC sidecar (shared, RTN same as v1)
            if args.emit_sidecars:
                hc_recs = []
                with open(os.path.join(dense_part_dir, f"hc4_{l:02d}.bin"), "wb") as hfp:
                    for htid in (cq.TID_HC_ATTN_DOWN, cq.TID_HC_ATTN_UP, cq.TID_HC_FFN_DOWN, cq.TID_HC_FFN_UP):
                        lname, tid, lid, rh, t, _ = norm_dense[htid]
                        us = htid in (cq.TID_HC_ATTN_UP, cq.TID_HC_FFN_UP)
                        Wg = cq.apply_fwht(t.float().to(dev0), 64, us)
                        qn, su, _ = cq.quantize_rtn(Wg, "W4", scale_shifted=True)
                        sa = cq.audit_fp16_scales(su, f"{lname}:W4", True, cq.CANONICAL_EXP_BIAS)
                        off, nb = cq.write_aligned(hfp, cq.pack_matrix("W4", qn, su), cq.Q4_ALIGN_HVX)
                        hc_recs.append({
                            "name": lname, "tid": tid, "layer": lid, "region_hint": rh,
                            "shape": list(t.shape), "ggml_dims": list(reversed(list(t.shape))),
                            "fmt": "W4", "fmt_id": cq.FMT_HVX_W4_G64, "layout_mode": cq.LAYOUT_HVX_TILE32,
                            "scale_exp_bias": cq.CANONICAL_EXP_BIAS, "fwht": 64,
                            "fwht_seed": cq.FWHT_SEED_CANONICAL if us else 0,
                            "flags": cq.TFLAG_FWHT_SIGNS if us else 0, "scale_audit": sa, "offset": off, "nbytes": nb,
                        })
                json.dump(hc_recs, open(os.path.join(dense_part_dir, f"hc4_{l:02d}.json"), "w"))

            # -----------------------------------------------------------------
            # STEP 2: Per-Profile Asymmetric QEP Dense + Router-Conditioned MoE!
            # -----------------------------------------------------------------
            q_dense_mem: Dict[str, Dict[int, torch.Tensor]] = {pn: {} for pn in prof_names}
            exp_metas: Dict[str, List[dict]] = {pn: [] for pn in prof_names}
            n_pe_last = 0
            M_tr = Bc * 256

            for pn in prof_names:
                pc = prof_cfgs[pn]
                qm = q_dense_mem[pn]
                d_recs: List[dict] = []
                dfp = open(os.path.join(dense_part_dir, f"dl_{l:02d}_{pn}.bin"), "wb")
                qep_rels = {}

                def emit_dense_tensor(
                    tid: int,
                    H_prior: Optional[torch.Tensor] = None,
                    H_emp: Optional[torch.Tensor] = None,
                    C_err: Optional[torch.Tensor] = None,
                    qep_alpha: float = 0.0,
                    qep_ridge: float = 0.25,
                    max_rel: float = 0.06,
                ) -> torch.Tensor:
                    lname, _, lid, rh, t, is_prom = norm_dense[tid]
                    ps = list(t.shape); gd = list(reversed(ps))
                    fmt, fwht, us, _, _ = dense_policy_v2(tid, lid, pc)
                    elig = (fmt in cq.FMT_META and t.ndim == 2 and ps[0] % 32 == 0 and
                            ps[1] % (512 if fmt in ("W2", "W3", "W6") else 256) == 0)
                    if not elig:
                        if fmt == "BF16":
                            u16 = t.to(torch.bfloat16).view(torch.uint16).numpy()
                            blob, fid = u16.tobytes(), cq.FMT_BF16
                            wdq = torch.from_numpy((u16.astype(np.uint32) << 16).view(np.float32).copy())
                        elif fmt == "FP16":
                            arr = t.float().numpy().astype(np.float16)
                            blob, fid = arr.tobytes(), cq.FMT_FP16
                            wdq = torch.from_numpy(arr.astype(np.float32).copy())
                        else:
                            arr = t.float().numpy().astype(np.float32)
                            blob, fid = arr.tobytes(), cq.FMT_F32
                            wdq = torch.from_numpy(arr.copy())
                        off, nb = cq.write_aligned(dfp, blob, cq.Q4_ALIGN_HVX)
                        d_recs.append({
                            "name": lname, "tid": tid, "layer": lid, "region_hint": rh,
                            "shape": ps, "ggml_dims": gd, "fmt": fmt, "fmt_id": fid,
                            "layout_mode": cq.LAYOUT_ROW_MAJOR, "scale_exp_bias": 0, "fwht": 0,
                            "fwht_seed": 0, "flags": cq.TFLAG_PROMOTED_F32 if (fid == cq.FMT_F32 and is_prom) else 0,
                            "method": "raw", "offset": off, "nbytes": nb,
                        })
                        qm[tid] = wdq
                        return wdq.to(dev0)

                    W_f = t.float().to(dev0)
                    rel_dw = 0.0
                    if qep_alpha > 0.0 and C_err is not None and H_emp is not None and l >= 1:
                        W_f, rel_dw = vm.qep_precompensate(W_f, C_err, H_emp, alpha=qep_alpha, ridge_frac=qep_ridge, max_rel_shift=max_rel)
                        qep_rels[tid] = round(rel_dw, 4)

                    Wr = cq.apply_fwht(W_f, fwht, us)
                    if H_prior is not None:
                        H_use = vm.blend_gram_eb(H_emp, float(M_tr), H_prior, k_shrink=float(M_tr) * 3.0) if H_emp is not None else H_prior
                    elif H_emp is not None:
                        H_use = H_emp
                    else:
                        H_use = None

                    if H_use is not None:
                        Hr = cq.rotate_gram_fwht(H_use, fwht, us)
                        hp = cq.prepare_hinv(Hr)
                        qn, su, dq_r = vm.quantize_v2_single(Wr, Hr, hp, fmt, do_global_h=(fmt != "Q8"), cd_sweeps=0)
                        db = vm.quad_hsqnr_db(Wr, dq_r, Hr)
                        meth = ("qep+" if rel_dw > 0 else "") + ("gptq+globalH" if fmt != "Q8" else "gptq")
                    else:
                        qn, su, dq_r = cq.quantize_rtn(Wr, fmt, scale_shifted=True)
                        db = 10.0 * math.log10((float(Wr.pow(2).sum()) + 1e-30) / (float((Wr - dq_r).pow(2).sum()) + 1e-30))
                        meth = "rtn"

                    sa = cq.audit_fp16_scales(su, f"{lname}:{fmt}", True, cq.CANONICAL_EXP_BIAS)
                    blob = cq.pack_matrix(fmt, qn, su)
                    off, nb = cq.write_aligned(dfp, blob, cq.Q4_ALIGN_HVX)
                    d_recs.append({
                        "name": lname, "tid": tid, "layer": lid, "region_hint": rh,
                        "shape": ps, "ggml_dims": gd, "fmt": fmt, "fmt_id": cq.FMT_META[fmt]["id"],
                        "layout_mode": cq.LAYOUT_HVX_TILE32, "scale_exp_bias": cq.CANONICAL_EXP_BIAS,
                        "fwht": fwht, "fwht_seed": cq.FWHT_SEED_CANONICAL if us else 0,
                        "flags": cq.TFLAG_FWHT_SIGNS if us else 0, "method": meth,
                        "sqnr_db": round(db, 3), "qep_rel_dw": round(rel_dw, 4),
                        "scale_audit": sa, "offset": off, "nbytes": nb,
                    })
                    # Exact unpacked weight for lockstep calib & eval
                    wd_g = cq.apply_fwht(dq_r, fwht, False) if fwht > 0 else dq_r
                    if fwht > 0 and us:
                        wd_g = (wd_g.reshape(-1, ps[1] // fwht, fwht) * cq.sign_vector(fwht, dev0)).reshape(ps)
                    qm[tid] = wd_g.cpu()
                    return wd_g

                try:
                    with torch.no_grad():
                        # PLE (l==1) + attn Hyper-Connection (no QEP on 8192-wide HC mixer!)
                        if l == 1:
                            q_ple = (emit_dense_tensor(cq.TID_PLE_KEY), emit_dense_tensor(cq.TID_PLE_VALUE),
                                     emit_dense_tensor(cq.TID_PLE_NORM_KEY), emit_dense_tensor(cq.TID_PLE_NORM_QUERY),
                                     emit_dense_tensor(cq.TID_PLE_NORM_CONV), emit_dense_tensor(cq.TID_PLE_CONV1D))
                        q_han = emit_dense_tensor(cq.TID_HC_ATTN_NORM)
                        q_had = emit_dense_tensor(cq.TID_HC_ATTN_DOWN)
                        q_hau = emit_dense_tensor(cq.TID_HC_ATTN_UP)
                        q_hai = emit_dense_tensor(cq.TID_HC_ATTN_INJECT)

                        # Compute drifted xa_q & accumulate (H_q_attn, C_err_attn) on Bc train tokens!
                        xa_q_all = torch.empty((cal_tot * 256, 2048), dtype=torch.float16)
                        ia_q_all = torch.empty((cal_tot, 256, 4), dtype=torch.float16)
                        R_work = R_cal_q[pn]  # [cal_tot, 256, 8192] FP16
                        H_q_a = torch.zeros((2048, 2048), dtype=torch.float32, device=dev0)
                        C_e_a = torch.zeros((2048, 2048), dtype=torch.float32, device=dev0)
                        for i0 in range(0, cal_tot, 16):
                            i1 = min(i0 + 16, cal_tot)
                            Rb = R_work[i0:i1].to(dev0, dtype=torch.float32)
                            if l == 1:
                                Rb = ce.ple_block_forward(Rb, get_cal_ple_chunk(i0, i1, dev0), *q_ple)
                                R_work[i0:i1] = Rb.half().cpu()
                            xa, ia = ce.hc_read(Rb, q_han, q_had, q_hau, q_hai)
                            xaf = xa.reshape(-1, 2048)
                            xa_q_all[i0 * 256:i1 * 256] = xaf.half().cpu()
                            ia_q_all[i0:i1] = ia.half().cpu()
                            if i0 < Bc:
                                n_tr_t = (min(i1, Bc) - i0) * 256
                                xq_t = xaf[:n_tr_t]
                                xf_t = xa_cal_fp[i0 * 256:i0 * 256 + n_tr_t].to(dev0, dtype=torch.float32)
                                H_q_a.addmm_(xq_t.T, xq_t)
                                C_e_a.addmm_((xf_t - xq_t).T, xq_t)

                        # Quantize attn/GDN input projections WITH QEP!
                        qa_d, qr_d = args.qep_dense_alpha, args.qep_dense_ridge
                        if is_qsa:
                            q_wq = emit_dense_tensor(cq.TID_ATTN_Q, H_attn_in_g, H_q_a, C_e_a, qa_d, qr_d)
                            q_wk = emit_dense_tensor(cq.TID_ATTN_K, H_attn_in_g, H_q_a, C_e_a, qa_d, qr_d)
                            q_wv = emit_dense_tensor(cq.TID_ATTN_V, H_attn_in_g, H_q_a, C_e_a, qa_d, qr_d)
                            q_qn = emit_dense_tensor(cq.TID_ATTN_Q_NORM)
                            q_kn = emit_dense_tensor(cq.TID_ATTN_K_NORM)
                            # Indexer projections (no QEP — sparse block selection)
                            for itid in (cq.TID_INDEXER_Q_PROJ, cq.TID_INDEXER_K_PROJ, cq.TID_INDEXER_Q_NORM, cq.TID_INDEXER_K_NORM):
                                if itid in norm_dense:
                                    emit_dense_tensor(itid, H_attn_in_g if itid in (cq.TID_INDEXER_Q_PROJ, cq.TID_INDEXER_K_PROJ) else None)
                        else:
                            q_qkv = emit_dense_tensor(cq.TID_GDN_QKV, H_attn_in_g, H_q_a, C_e_a, qa_d, qr_d)
                            q_z   = emit_dense_tensor(cq.TID_GDN_GATE, H_attn_in_g, H_q_a, C_e_a, qa_d, qr_d)
                            q_b   = emit_dense_tensor(cq.TID_SSM_BETA)
                            q_a   = emit_dense_tensor(cq.TID_SSM_ALPHA)
                            q_sa  = emit_dense_tensor(cq.TID_SSM_A)
                            q_dt  = emit_dense_tensor(cq.TID_SSM_DT_BIAS)
                            q_cw  = emit_dense_tensor(cq.TID_SSM_CONV1D)
                            q_sn  = emit_dense_tensor(cq.TID_SSM_NORM)
                        del H_q_a, C_e_a

                        # Run quantized attn/GDN pre-out -> accumulate (H_q_o, C_e_o) for o_proj / ssm_out QEP!
                        yo_q_all = torch.empty((cal_tot * 256, 4096), dtype=torch.float16)
                        H_q_o = torch.zeros((4096, 4096), dtype=torch.float32, device=dev0)
                        C_e_o = torch.zeros((4096, 4096), dtype=torch.float32, device=dev0)
                        for i0 in range(0, cal_tot, 16):
                            i1 = min(i0 + 16, cal_tot)
                            xab = xa_q_all[i0 * 256:i1 * 256].to(dev0, dtype=torch.float32).reshape(i1 - i0, 256, 2048)
                            if is_qsa:
                                yo = qsa_pre_out(xab, q_wq, q_wk, q_wv, q_qn, q_kn)
                            else:
                                yos = [gdn_pre_out(xab[j0:j0 + 8], q_qkv, q_z, q_b, q_a, q_sa, q_dt, q_cw, q_sn, grouped_vheads=False)
                                       for j0 in range(0, i1 - i0, 8)]
                                yo = torch.cat(yos, 0)
                            yof = yo.reshape(-1, 4096)
                            yo_q_all[i0 * 256:i1 * 256] = yof.half().cpu()
                            if i0 < Bc:
                                n_tr_t = (min(i1, Bc) - i0) * 256
                                yq_t = yof[:n_tr_t]
                                yf_t = yo_in_cal_fp[i0 * 256:i0 * 256 + n_tr_t].to(dev0, dtype=torch.float32)
                                H_q_o.addmm_(yq_t.T, yq_t)
                                C_e_o.addmm_((yf_t - yq_t).T, yq_t)
                        del xa_q_all

                        q_wo = emit_dense_tensor(cq.TID_ATTN_OUTPUT if is_qsa else cq.TID_SSM_OUT, H_attn_out_g, H_q_o, C_e_o, qa_d, qr_d)
                        del H_q_o, C_e_o

                        # FFN Hyper-Connection + drifted xf_q -> (H_q_f, C_e_f)
                        q_hfn = emit_dense_tensor(cq.TID_HC_FFN_NORM)
                        q_hfd = emit_dense_tensor(cq.TID_HC_FFN_DOWN)
                        q_hfu = emit_dense_tensor(cq.TID_HC_FFN_UP)
                        q_hfi = emit_dense_tensor(cq.TID_HC_FFN_INJECT)
                        xf_q_all = torch.empty((cal_tot * 256, 2048), dtype=torch.float16)
                        iff_q_all = torch.empty((cal_tot, 256, 4), dtype=torch.float16)
                        H_q_f = torch.zeros((2048, 2048), dtype=torch.float32, device=dev0)
                        C_e_f = torch.zeros((2048, 2048), dtype=torch.float32, device=dev0)
                        for i0 in range(0, cal_tot, 16):
                            i1 = min(i0 + 16, cal_tot)
                            ya = f16_linear(yo_q_all[i0 * 256:i1 * 256].to(dev0, dtype=torch.float32), q_wo).reshape(i1 - i0, 256, 2048)
                            Rb = ce.hc_write(R_work[i0:i1].to(dev0, dtype=torch.float32), ya, ia_q_all[i0:i1].to(dev0, dtype=torch.float32))
                            R_work[i0:i1] = Rb.half().cpu()
                            xf, iff = ce.hc_read(Rb, q_hfn, q_hfd, q_hfu, q_hfi)
                            xff = xf.reshape(-1, 2048)
                            xf_q_all[i0 * 256:i1 * 256] = xff.half().cpu()
                            iff_q_all[i0:i1] = iff.half().cpu()
                            if i0 < Bc:
                                n_tr_t = (min(i1, Bc) - i0) * 256
                                xq_t = xff[:n_tr_t]
                                xf_t = xf_cal_fp[i0 * 256:i0 * 256 + n_tr_t].to(dev0, dtype=torch.float32)
                                H_q_f.addmm_(xq_t.T, xq_t)
                                C_e_f.addmm_((xf_t - xq_t).T, xq_t)
                        del yo_q_all, ia_q_all

                        # Router + Shared Expert (WITH QEP on gate/up AND in-layer QEP on down_shexp!)
                        q_rtr = emit_dense_tensor(cq.TID_FFN_GATE_INP)
                        q_sgi = emit_dense_tensor(cq.TID_FFN_GATE_INP_SHEXP).reshape(-1)
                        q_shg = emit_dense_tensor(cq.TID_FFN_GATE_SHEXP, H_sh_gu_g, H_q_f, C_e_f, qa_d, qr_d)
                        q_shu = emit_dense_tensor(cq.TID_FFN_UP_SHEXP, H_sh_gu_g, H_q_f, C_e_f, qa_d, qr_d)
                        del H_q_f, C_e_f

                        Ish = q_shg.shape[0]
                        H_sh_d = torch.zeros((Ish, Ish), dtype=torch.float32, device=dev0)
                        C_sh_d = torch.zeros((Ish, Ish), dtype=torch.float32, device=dev0)
                        for i0 in range(0, M_tr, 4096):
                            i1 = min(i0 + 4096, M_tr)
                            xb = xf_q_all[i0:i1].to(dev0, dtype=torch.float32)
                            aq = F.silu(f16_linear(xb, q_shg)) * f16_linear(xb, q_shu)
                            af = sh_act_fp[i0:i1].to(dev0, dtype=torch.float32)
                            H_sh_d.addmm_(aq.T, aq)
                            C_sh_d.addmm_((af - aq).T, aq)
                        q_shd = emit_dense_tensor(cq.TID_FFN_DOWN_SHEXP, None, H_sh_d, C_sh_d, qa_d, qr_d)
                        del H_sh_d, C_sh_d

                        # Emit any remaining unexpected dense tids cleanly
                        for tid in sorted(norm_dense.keys()):
                            if tid not in qm:
                                emit_dense_tensor(tid)
                finally:
                    dfp.close()
                json.dump(d_recs, open(os.path.join(dense_part_dir, f"dl_{l:02d}_{pn}.json"), "w"))
                qep_log[pn].append({"layer": l, "dense_rel": qep_rels})

                # Route xf_q_all for all cal_tot tokens + compute shared expert output
                with torch.no_grad():
                    y_moe_q = torch.empty((cal_tot * 256, 2048), dtype=torch.float32)
                    ti_q_l, tw_q_l = [], []
                    for i0 in range(0, cal_tot * 256, 4096):
                        i1 = min(i0 + 4096, cal_tot * 256)
                        xb = xf_q_all[i0:i1].to(dev0, dtype=torch.float32)
                        p = torch.softmax(F.linear(xb, q_rtr), dim=-1)
                        tw, ti = torch.topk(p, k=8, dim=-1, sorted=True)
                        tw = tw / tw.sum(dim=-1, keepdim=True).clamp(min=2.0 ** -14)
                        ti_q_l.append(ti.cpu()); tw_q_l.append(tw.cpu())
                        sg = torch.sigmoid(xb @ q_sgi).unsqueeze(-1)
                        y_moe_q[i0:i1] = (sg * f16_linear(F.silu(f16_linear(xb, q_shg)) * f16_linear(xb, q_shu), q_shd)).cpu()
                    ti_q = torch.cat(ti_q_l, 0).numpy()
                    tw_q = torch.cat(tw_q_l, 0).numpy()

                # Pre-index inverted token lists for train [0..M_tr) and all [0..cal_tot*256)
                flat_all = ti_q.reshape(-1)
                ord_all = np.argsort(flat_all, kind="stable")
                es_all = flat_all[ord_all]; tok_all_idx = ord_all >> 3; sl_all_idx = ord_all & 7
                bnd_all = np.searchsorted(es_all, np.arange(257))

                # Dual-V100 parallel V2 expert quantization + immediate calib forward!
                exp_out_list: List[Optional[tuple]] = [None] * 256

                def quant_and_fwd_slice(e0: int, e1: int, dev: torch.device, H_gu_pr: torch.Tensor, H_dn_pr: torch.Tensor):
                    torch.cuda.set_device(dev)
                    y_acc = torch.zeros((cal_tot * 256, 2048), dtype=torch.float32)
                    n_pe = 0
                    gi_l, di_l = allocs[pn][0][l], allocs[pn][1][l]
                    # Process in chunks of Be=8 so [8, 2048, 2048] Hinv is only 128 MB VRAM!
                    for c0 in range(e0, e1, 8):
                        c1 = min(c0 + 8, e1)
                        # Group by gu_fmt inside chunk (nearly always uniform: W4 in W4_max_v2, W3 in A_iq_v2!)
                        gu_by_fmt: Dict[str, List[int]] = {}
                        for e in range(c0, c1):
                            gu_by_fmt.setdefault(cq.LADDER[int(gi_l[e])], []).append(e)

                        dq_gu_map: Dict[int, torch.Tensor] = {}
                        bf_gu_map: Dict[int, torch.Tensor] = {}
                        gu_pack_map: Dict[int, tuple] = {}
                        tok_cache: Dict[int, tuple] = {}

                        for fg, elist in gu_by_fmt.items():
                            Be_c = len(elist)
                            Wr_l, Hr_l, hi_l, hd_l, dd_l = [], [], [], [], []
                            for e in elist:
                                wgu = W_gu_all[e].float()
                                if wgu.shape == (2048, 1024): wgu = wgu.T.contiguous()
                                wgu_g = wgu.to(dev)
                                bf_gu_map[e] = wgu_g

                                a, b = int(bnd_all[e]), int(bnd_all[e + 1])
                                t_all = tok_all_idx[a:b]; s_all = sl_all_idx[a:b]
                                m_tr = t_all < M_tr
                                t_tr = t_all[m_tr]; s_tr = s_all[m_tr]
                                tok_cache[e] = (t_all, s_all, t_tr, s_tr)
                                ne = float(t_tr.size)
                                if ne > 0:
                                    xq = xf_q_all[t_tr].to(dev, dtype=torch.float32)
                                    gw = torch.from_numpy(tw_q[t_tr, s_tr]).to(dev, dtype=torch.float32).unsqueeze(-1)
                                    xqw = xq * gw
                                    H_emp = xqw.T @ xqw
                                    H_use = vm.blend_gram_eb(H_emp, ne, H_gu_pr, k_shrink=args.k_gu)
                                    if l >= 1 and args.qep_gu_alpha > 0.0 and ne >= 256.0:
                                        xf_e = xf_cal_fp[t_tr].to(dev, dtype=torch.float32)
                                        C_e = ((xf_e - xq) * gw).T @ xqw
                                        ae = args.qep_gu_alpha * (ne / (ne + args.k_gu))
                                        # Denominator stabilized with scaled H_use so rare experts never overfit!
                                        tr_e = torch.diagonal(H_emp).mean().clamp(min=1e-12)
                                        wgu_t, _ = vm.qep_precompensate(wgu_g, C_e, H_emp + 0.50 * tr_e * H_use, alpha=ae, ridge_frac=0.50, max_rel_shift=0.05)
                                    else:
                                        wgu_t = wgu_g
                                    del xq, gw, xqw, H_emp
                                else:
                                    H_use = vm.blend_gram_eb(None, 0.0, H_gu_pr, k_shrink=args.k_gu)
                                    wgu_t = wgu_g
                                Hr = cq.rotate_gram_fwht(H_use, 64, False)
                                with vm.LINALG_LOCK:
                                    with torch.cuda.device(dev):
                                        hi, hd, dd = cq.prepare_hinv(Hr)
                                        torch.cuda.current_stream(dev).synchronize()
                                Wr_l.append(cq.apply_fwht(wgu_t, 64, False))
                                Hr_l.append(Hr); hi_l.append(hi); hd_l.append(hd); dd_l.append(dd)

                            Wr_b = torch.stack(Wr_l, 0); Hr_b = torch.stack(Hr_l, 0)
                            qn_b, su_b, dq_r_b = vm.quantize_v2_batched(
                                Wr_b, Hr_b, torch.stack(hi_l, 0), torch.stack(hd_l, 0), torch.stack(dd_l, 0),
                                fg, do_global_h=True, cd_sweeps=0,
                            )
                            for bi, e in enumerate(elist):
                                db_g = vm.quad_hsqnr_db(Wr_b[bi], dq_r_b[bi], Hr_b[bi])
                                sag = cq.audit_fp16_scales(su_b[bi, :512], f"L{l}.e{e}.g", True, 7)
                                sau = cq.audit_fp16_scales(su_b[bi, 512:], f"L{l}.e{e}.u", True, 7)
                                bg = cq.pack_matrix(fg, qn_b[bi, :512], su_b[bi, :512])
                                bu = cq.pack_matrix(fg, qn_b[bi, 512:], su_b[bi, 512:])
                                gu_pack_map[e] = (fg, bg, bu, db_g, sag, sau)
                                dq_gu_map[e] = cq.apply_fwht(dq_r_b[bi], 64, False)
                            del Wr_b, Hr_b, dq_r_b, Wr_l, Hr_l, hi_l, hd_l, dd_l

                        # down_proj grouped by dn_fmt (with IN-LAYER SwiGLU QEP + CD2 + globalH!)
                        dn_by_fmt: Dict[str, List[int]] = {}
                        for e in range(c0, c1):
                            dn_by_fmt.setdefault(cq.LADDER[int(di_l[e])], []).append(e)

                        for fd, elist in dn_by_fmt.items():
                            Wr_l, Hr_l, hi_l, hd_l, dd_l = [], [], [], [], []
                            for e in elist:
                                wd = W_dn_all[e].float()
                                if wd.shape == (512, 2048): wd = wd.T.contiguous()
                                wd_g = wd.to(dev)
                                if e in per_exp_grams:
                                    He_g, nr_g = cq.load_radgram2_bytes(per_exp_grams[e], dev)
                                    if nr_g >= 512:
                                        H_d_base = He_g
                                        n_pe += 1
                                    else:
                                        H_d_base = H_dn_pr
                                else:
                                    H_d_base = H_dn_pr

                                t_all, s_all, t_tr, s_tr = tok_cache[e]
                                ne = float(t_tr.size)
                                if ne > 0:
                                    xq = xf_q_all[t_tr].to(dev, dtype=torch.float16)
                                    gw = torch.from_numpy(tw_q[t_tr, s_tr]).to(dev, dtype=torch.float32).unsqueeze(-1)
                                    gu_q = F.linear(xq, dq_gu_map[e].half()).float()
                                    aq = F.silu(gu_q[:, :512]) * gu_q[:, 512:]
                                    aqw = aq * gw
                                    H_d_emp = aqw.T @ aqw
                                    H_use = vm.blend_gram_eb(H_d_emp, ne, H_d_base, k_shrink=args.k_dn)
                                    if args.qep_dn_alpha > 0.0 and ne >= 128.0:
                                        xf_e = xf_cal_fp[t_tr].to(dev, dtype=torch.float16)
                                        gu_f = F.linear(xf_e, bf_gu_map[e].half()).float()
                                        af = F.silu(gu_f[:, :512]) * gu_f[:, 512:]
                                        C_d = ((af - aq) * gw).T @ aqw
                                        ad = args.qep_dn_alpha * (ne / (ne + 2048.0))
                                        tr_d = torch.diagonal(H_d_emp).mean().clamp(min=1e-12)
                                        wd_t, _ = vm.qep_precompensate(wd_g, C_d, H_d_emp + 0.40 * tr_d * H_use, alpha=ad, ridge_frac=0.40, max_rel_shift=0.06)
                                    else:
                                        wd_t = wd_g
                                    del xq, gw, gu_q, aq, aqw, H_d_emp
                                else:
                                    H_use = vm.blend_gram_eb(None, 0.0, H_d_base, k_shrink=args.k_dn)
                                    wd_t = wd_g
                                Hr = cq.rotate_gram_fwht(H_use, 64, False)
                                with vm.LINALG_LOCK:
                                    with torch.cuda.device(dev):
                                        hi, hd, dd = cq.prepare_hinv(Hr)
                                        torch.cuda.current_stream(dev).synchronize()
                                Wr_l.append(cq.apply_fwht(wd_t, 64, False))
                                Hr_l.append(Hr); hi_l.append(hi); hd_l.append(hd); dd_l.append(dd)

                            Wr_b = torch.stack(Wr_l, 0); Hr_b = torch.stack(Hr_l, 0)
                            qn_b, su_b, dq_r_b = vm.quantize_v2_batched(
                                Wr_b, Hr_b, torch.stack(hi_l, 0), torch.stack(hd_l, 0), torch.stack(dd_l, 0),
                                fd, do_global_h=True, cd_sweeps=(args.dn_cd_sweeps if fd != "Q8" else 0),
                            )
                            for bi, e in enumerate(elist):
                                db_d = vm.quad_hsqnr_db(Wr_b[bi], dq_r_b[bi], Hr_b[bi])
                                sad = cq.audit_fp16_scales(su_b[bi], f"L{l}.e{e}.d", True, 7)
                                bd = cq.pack_matrix(fd, qn_b[bi], su_b[bi])
                                fg, bg, bu, db_g, sag, sau = gu_pack_map[e]
                                exp_out_list[e] = (fg, fd, bg, bu, bd, db_g, db_d, sag, sau, sad)
                                # Immediate FP16-TC calib forward using in-VRAM dq weights (0 disk read!)
                                t_all, s_all, _, _ = tok_cache[e]
                                if t_all.size > 0:
                                    wd_dq = cq.apply_fwht(dq_r_b[bi], 64, False).half()
                                    xe_a = xf_q_all[t_all].to(dev, dtype=torch.float16)
                                    gu_a = F.linear(xe_a, dq_gu_map[e].half()).float()
                                    ac_a = safe_f16(F.silu(gu_a[:, :512]) * gu_a[:, 512:])
                                    ge_a = torch.from_numpy(tw_q[t_all, s_all]).to(dev, dtype=torch.float32).unsqueeze(-1)
                                    ye_a = (F.linear(ac_a, wd_dq).float() * ge_a).cpu()
                                    y_acc.index_add_(0, torch.from_numpy(t_all).long(), ye_a)
                            del Wr_b, Hr_b, dq_r_b, Wr_l, Hr_l, hi_l, hd_l, dd_l
                        dq_gu_map.clear(); bf_gu_map.clear(); gu_pack_map.clear(); tok_cache.clear()
                    return y_acc, n_pe

                with torch.no_grad():
                    if n_gpus >= 2:
                        with ThreadPoolExecutor(max_workers=2) as pe:
                            f0 = pe.submit(quant_and_fwd_slice, 0, 128, dev0, H_gu_gostar_0, H_dn_pool_0)
                            f1 = pe.submit(quant_and_fwd_slice, 128, 256, dev1, H_gu_gostar_1, H_dn_pool_1)
                            y0, np0 = f0.result(); y1, np1 = f1.result()
                            y_moe_q += y0 + y1; n_pe_last = np0 + np1
                    else:
                        y0, n_pe_last = quant_and_fwd_slice(0, 256, dev0, H_gu_gostar_0, H_dn_pool_0)
                        y_moe_q += y0
                    R_cal_q[pn] = safe_f16(ce.hc_write(R_cal_q[pn].float(), y_moe_q.reshape(cal_tot, 256, 2048), iff_q_all.float()))
                    del y_moe_q, xf_q_all, iff_q_all, ti_q, tw_q

                # Atomically write layer_XX_<pn>.q4exp + .json + .sha256 for LAN drain!
                tmp_lp = os.path.join(args.out_dir, f".tmp_layer_{l:02d}_{pn}.q4exp")
                final_lp = os.path.join(args.out_dir, f"layer_{l:02d}_{pn}.q4exp")
                h = hashlib.sha256()
                sq_gu = sq_dn = 0.0
                with open(tmp_lp, "wb") as fout:
                    for e in range(256):
                        fg, fd, bg, bu, bd, dbg, dbd, sag, sau, sad = exp_out_list[e]
                        rec_b = bg + bu + bd
                        assert len(rec_b) % 4096 == 0 and len(rec_b) <= cq.VTCM_MAX_EXPERT_BYTES
                        off = fout.tell(); fout.write(rec_b); h.update(rec_b)
                        ea = cq.ScaleAuditAccumulator(); ea.update(sag); ea.update(sau); ea.update(sad)
                        sq_gu += dbg; sq_dn += dbd
                        exp_metas[pn].append({
                            "e": e, "offset": off, "total": len(rec_b),
                            "gate_b": len(bg), "up_b": len(bu), "down_b": len(bd),
                            "gu_fmt": fg, "dn_fmt": fd, "fwht": 64,
                            "gu_db": round(dbg, 2), "dn_db": round(dbd, 2),
                            "scale_audit": ea.to_dict(),
                        })
                os.replace(tmp_lp, final_lp)
                json.dump(exp_metas[pn], open(final_lp + ".json", "w"))
                json.dump(exp_metas[pn], open(os.path.join(dense_part_dir, f"layer_{l:02d}_{pn}.q4exp.json"), "w"))
                open(final_lp + ".sha256", "w").write(f"{h.hexdigest()}  layer_{l:02d}_{pn}.q4exp\n")
                exp_reports[pn].append({
                    "layer": l, "mb": round(os.path.getsize(final_lp) / 1e6, 2),
                    "gu_db": round(sq_gu / 256, 2), "dn_db": round(sq_dn / 256, 2),
                    "per_exp_h": n_pe_last,
                })
                del exp_out_list

            del xa_cal_fp, yo_in_cal_fp, xf_cal_fp, sh_act_fp
            del H_attn_in_g, H_attn_out_g, H_sh_gu_g, H_gu_gostar_0, H_gu_gostar_1, H_dn_pool_0, H_dn_pool_1, per_exp_grams
            t_q = time.time() - tq0

            # -----------------------------------------------------------------
            # STEP 3: 100% EXACT FP32 LOCKSTEP HELD-OUT EVAL (16x256, identical to v1!)
            # -----------------------------------------------------------------
            te0 = time.time()
            with torch.no_grad():
                def g(s): return bf16_sd[pfx + s].to(dev0, dtype=torch.float32)
                def gn(s): return bf16_sd[pfx + s].to(dev0, dtype=torch.float32) + 1.0
                Rb = R_ev_fp.to(dev0)
                if l == 1:
                    cw = bf16_sd[pfx + "ple.conv1d.weight"]
                    cw = (cw.squeeze(1) if cw.ndim == 3 else cw).to(dev0, dtype=torch.float32)
                    Rb = ce.ple_block_forward(
                        Rb, ev_ple_cpu.to(dev0), g("ple.key_proj.weight"), g("ple.value_proj.weight"),
                        gn("ple.norm_key.weight"), gn("ple.norm_query.weight"), gn("ple.norm_conv.weight"), cw,
                    )
                xa, ia = ce.hc_read(Rb, gn("attn_hyper_connection.hc_norm.weight"),
                                    g("attn_hyper_connection.input_mix_weight_down.weight"),
                                    g("attn_hyper_connection.input_mix_weight_up.weight"),
                                    g("attn_hyper_connection.block_inject_weight.weight"))
                if l in tap_layers:
                    taps_bf16[tap_layers[l]] = xa[0].detach().cpu()
                if is_qsa:
                    vm_l = []
                    ya = ce.qsa_forward(xa, g("self_attn.q_proj.weight"), g("self_attn.k_proj.weight"),
                                        g("self_attn.v_proj.weight"), gn("self_attn.q_norm.weight"),
                                        gn("self_attn.k_norm.weight"), g("self_attn.o_proj.weight"), v_mean_out=vm_l)
                    qsa_v_means_ev[l] = vm_l[0]
                else:
                    cw = bf16_sd[pfx + "linear_attn.conv1d.weight"]
                    cw = (cw.squeeze(1) if cw.ndim == 3 else cw).to(dev0, dtype=torch.float32)
                    ya = torch.cat([ce.gdn_forward(
                        xa[b0:b0 + 8], g("linear_attn.in_proj_qkv.weight"), g("linear_attn.in_proj_z.weight"),
                        g("linear_attn.in_proj_b.weight"), g("linear_attn.in_proj_a.weight"),
                        -torch.exp(g("linear_attn.A_log").reshape(32)), g("linear_attn.dt_bias").reshape(32),
                        cw, g("linear_attn.norm.weight"), g("linear_attn.out_proj.weight"), grouped_vheads=True,
                    ) for b0 in range(0, Be_ev, 8)], 0)
                Rb = ce.hc_write(Rb, ya, ia)
                xf, iff = ce.hc_read(Rb, gn("mlp_hyper_connection.hc_norm.weight"),
                                     g("mlp_hyper_connection.input_mix_weight_down.weight"),
                                     g("mlp_hyper_connection.input_mix_weight_up.weight"),
                                     g("mlp_hyper_connection.block_inject_weight.weight"))
                yf, ti_ev_fp, _ = ce.moe_forward_bf16(
                    xf, g("mlp.gate.weight"), g("mlp.shared_expert_gate.weight"),
                    g("mlp.shared_expert.gate_proj.weight"), g("mlp.shared_expert.up_proj.weight"),
                    g("mlp.shared_expert.down_proj.weight"), W_gu_all, W_dn_all,
                )
                ti_ev_fp_np = ti_ev_fp.cpu().numpy()
                R_ev_fp = ce.hc_write(Rb, yf, iff).cpu()
                del Rb, xa, ia, ya, xf, iff, yf, bf16_sd, norm_dense, W_gu_all, W_dn_all

                c_msgs = []
                for pn in prof_names:
                    qm = q_dense_mem[pn]
                    def qg_t(tid): return qm[tid].to(dev0)
                    Rp = R_ev_q[pn].to(dev0)
                    if l == 1:
                        Rp = ce.ple_block_forward(
                            Rp, ev_ple_cpu.to(dev0), qg_t(cq.TID_PLE_KEY), qg_t(cq.TID_PLE_VALUE),
                            qg_t(cq.TID_PLE_NORM_KEY), qg_t(cq.TID_PLE_NORM_QUERY),
                            qg_t(cq.TID_PLE_NORM_CONV), qg_t(cq.TID_PLE_CONV1D),
                        )
                    xap, iap = ce.hc_read(Rp, qg_t(cq.TID_HC_ATTN_NORM), qg_t(cq.TID_HC_ATTN_DOWN),
                                          qg_t(cq.TID_HC_ATTN_UP), qg_t(cq.TID_HC_ATTN_INJECT))
                    if l in tap_layers:
                        taps_prof[pn][tap_layers[l]] = xap[0].detach().cpu()
                    if is_qsa:
                        yap = ce.qsa_forward(xap, qg_t(cq.TID_ATTN_Q), qg_t(cq.TID_ATTN_K), qg_t(cq.TID_ATTN_V),
                                             qg_t(cq.TID_ATTN_Q_NORM), qg_t(cq.TID_ATTN_K_NORM), qg_t(cq.TID_ATTN_OUTPUT))
                    else:
                        yap = torch.cat([ce.gdn_forward(
                            xap[b0:b0 + 8], qg_t(cq.TID_GDN_QKV), qg_t(cq.TID_GDN_GATE), qg_t(cq.TID_SSM_BETA),
                            qg_t(cq.TID_SSM_ALPHA), qg_t(cq.TID_SSM_A), qg_t(cq.TID_SSM_DT_BIAS),
                            qg_t(cq.TID_SSM_CONV1D), qg_t(cq.TID_SSM_NORM), qg_t(cq.TID_SSM_OUT), grouped_vheads=False,
                        ) for b0 in range(0, Be_ev, 8)], 0)
                    Rp = ce.hc_write(Rp, yap, iap)
                    xfp, ifp = ce.hc_read(Rp, qg_t(cq.TID_HC_FFN_NORM), qg_t(cq.TID_HC_FFN_DOWN),
                                          qg_t(cq.TID_HC_FFN_UP), qg_t(cq.TID_HC_FFN_INJECT))
                    # Measure top-8 router set overlap vs exact BF16!
                    rp_q = torch.topk(torch.softmax(F.linear(xfp.reshape(-1, 2048), qg_t(cq.TID_FFN_GATE_INP)), dim=-1), k=8, dim=-1).indices.cpu().numpy()
                    ov = float(np.mean([len(set(ti_ev_fp_np[i]).intersection(rp_q[i])) / 8.0 for i in range(rp_q.shape[0])]))
                    router_agree[pn].append(round(ov * 100.0, 2))
                    with open(os.path.join(args.out_dir, f"layer_{l:02d}_{pn}.q4exp"), "rb") as efp:
                        yfp = ce.moe_forward_q4exp(
                            xfp, qg_t(cq.TID_FFN_GATE_INP), qg_t(cq.TID_FFN_GATE_INP_SHEXP),
                            qg_t(cq.TID_FFN_GATE_SHEXP), qg_t(cq.TID_FFN_UP_SHEXP),
                            qg_t(cq.TID_FFN_DOWN_SHEXP), efp, exp_metas[pn],
                        )
                    Rp_c = ce.hc_write(Rp, yfp, ifp).cpu()
                    R_ev_q[pn] = Rp_c
                    cs = float(F.cosine_similarity(R_ev_fp.reshape(-1, 8192), Rp_c.reshape(-1, 8192), dim=-1).mean().item())
                    layer_cos[pn].append(round(cs, 6))
                    v1_ref = V1_COS_W4[l] if "W4_max" in pn else V1_COS_AIQ[l]
                    c_msgs.append(f"{pn}:{cs:.5f}({cs-v1_ref:+.5f},rtr={ov*100:.1f}%)")
                    del Rp, xap, iap, yap, xfp, ifp, yfp
                del q_dense_mem

            # Mark layer ready for PC LAN puller (ONLY after inline eval finished reading .q4exp!)
            open(os.path.join(args.out_dir, f"layer_{l:02d}.ready"), "w").write(json.dumps({"layer": l, "profiles": prof_names}) + "\n")

            # Clean finished non-pinned BF16 shards & Grams
            for gr in layer_gram_rels(l):
                gp = os.path.join(args.cache_dir, gr)
                if os.path.exists(gp): os.remove(gp)
            future_exp_sh = set()
            for fl in range(l + 1, 40):
                future_exp_sh.update(layer_exp_shards(fl))
            for sn in set((sh_gu, sh_dn)):
                if sn not in pinned_shards and sn not in future_exp_sh:
                    harvest_stray_dense(sn, l)
                    sp = os.path.join(args.cache_dir, sn)
                    if os.path.exists(sp): os.remove(sp)
            for k in dkeys:
                stp = os.path.join(stray_dir, k.replace("/", "_") + ".pt")
                if os.path.exists(stp): os.remove(stp)

            if (l % 4 == 3) or l == 39:
                torch.save({
                    "next_layer": l + 1, "R_ev_fp": R_ev_fp, "R_ev_q": R_ev_q,
                    "R_cal_fp": R_cal_fp, "R_cal_q": R_cal_q,
                    "taps_bf16": taps_bf16, "taps_prof": taps_prof,
                    "qsa_v_means_cal": qsa_v_means_cal, "qsa_v_means_ev": qsa_v_means_ev,
                    "layer_cos": layer_cos, "router_agree": router_agree,
                    "qep_log": qep_log, "exp_reports": exp_reports, "norm_log": norm_log,
                }, eval_ckpt + ".tmp")
                os.replace(eval_ckpt + ".tmp", eval_ckpt)

            t_ev = time.time() - te0
            eta_min = ((time.time() - t_run0) / max(l - start_layer + 1, 1)) * (39 - l) / 60.0
            print(
                f"[L{l:02d}/39] dl={t_dl:4.1f}s q={t_q:5.1f}s ev={t_ev:4.1f}s | {' | '.join(c_msgs)} "
                f"| peH={n_pe_last}/256 | tmp={shutil.disk_usage(args.out_dir).free/1e9:.1f}G | ETA={eta_min:.1f}m",
                flush=True,
            )
            gc.collect(); torch.cuda.empty_cache()
    finally:
        bg_exec.shutdown(wait=False)

    # =========================================================================
    # STAGE 3: output_hc_* + lm_head (w/ held-out calib-val gated QEP!) + Exact BF16 Eval
    # =========================================================================
    print("\n=== STAGE 3: output_hc_* + lm_head (GPTQ+globalH+QEP) + Full-Vocab True-BF16 Eval ===", flush=True)
    with safe_open(os.path.join(args.cache_dir, weight_map["lm_head.weight"]), framework="pt", device="cpu") as sf32:
        W_lm_bf16 = sf32.get_tensor("lm_head.weight")
    with safe_open(os.path.join(args.cache_dir, weight_map["model.language_model.hyper_connection_mixer.hc_norm.weight"]), framework="pt", device="cpu") as sf33:
        ohc_n = sf33.get_tensor("model.language_model.hyper_connection_mixer.hc_norm.weight")
        ohc_d = sf33.get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight")
        ohc_u = sf33.get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight")

    # Save exact 20 KiB K8V4 kv_v_center.f32 calibrated on 32,768 strictly permissive tokens!
    qsa_ls = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
    kvc_cal = torch.stack([qsa_v_means_cal[ql] for ql in qsa_ls], dim=0).numpy().astype(np.float32)
    kvc_ev  = torch.stack([qsa_v_means_ev[ql]  for ql in qsa_ls], dim=0).numpy().astype(np.float32)
    kvc_cos = float(np.dot(kvc_cal.ravel(), kvc_ev.ravel()) / (np.linalg.norm(kvc_cal) * np.linalg.norm(kvc_ev) + 1e-12))
    kvc_path = os.path.join(args.persist_dir, "kv_v_center.f32")
    kvc_cal.tofile(kvc_path)
    shutil.copy2(kvc_path, os.path.join(args.out_dir, "kv_v_center.f32"))
    print(f"  [K8V4] Saved 32K-tok kv_v_center.f32 ({kvc_cal.nbytes} B, max|mu|={np.abs(kvc_cal).max():.4f}, cos_vs_eval={kvc_cos:.5f})", flush=True)

    # Quantize output_hc_* (Q8 default, W4 sidecar)
    ohc_n_f = (ohc_n.float() + 1.0).numpy().astype(np.float32)
    ohc_d_r = cq.apply_fwht(ohc_d.float().to(dev0), 64, False)
    qd_8, sd_8, _ = cq.quantize_rtn(ohc_d_r, "Q8", scale_shifted=True)
    blob_od8 = cq.pack_matrix("Q8", qd_8, sd_8); sa_od8 = cq.audit_fp16_scales(sd_8, "ohc_d:Q8", True, 7)
    qd_4, sd_4, _ = cq.quantize_rtn(ohc_d_r, "W4", scale_shifted=True)
    blob_od4 = cq.pack_matrix("W4", qd_4, sd_4); sa_od4 = cq.audit_fp16_scales(sd_4, "ohc_d:W4", True, 7)
    ohc_u_r = cq.apply_fwht(ohc_u.float().to(dev0), 64, True)
    qu_8, su_8, _ = cq.quantize_rtn(ohc_u_r, "Q8", scale_shifted=True)
    blob_ou8 = cq.pack_matrix("Q8", qu_8, su_8); sa_ou8 = cq.audit_fp16_scales(su_8, "ohc_u:Q8", True, 7)
    qu_4, su_4, _ = cq.quantize_rtn(ohc_u_r, "W4", scale_shifted=True)
    blob_ou4 = cq.pack_matrix("W4", qu_4, su_4); sa_ou4 = cq.audit_fp16_scales(su_4, "ohc_u:W4", True, 7)
    del ohc_d_r, ohc_u_r

    od8_w = cq.apply_fwht(torch.from_numpy(cq.dequant_matrix_py("Q8", blob_od8, 256, 8192, exp_bias=7)).to(dev0), 64, False)
    ou8_w = (cq.apply_fwht(torch.from_numpy(cq.dequant_matrix_py("Q8", blob_ou8, 8192, 256, exp_bias=7)).to(dev0), 64, False).reshape(-1, 4, 64) * cq.sign_vector(64, dev0)).reshape(8192, 256)
    on_w = torch.from_numpy(ohc_n_f).to(dev0)

    # Select optimal lm_head QEP alpha per profile strictly on the separate Bv calib-val slice (NO eval peeking!)
    with torch.no_grad():
        def read_ohc_all(R_h: torch.Tensor, n_w, d_w, u_w) -> torch.Tensor:
            out = torch.empty((R_h.shape[0] * 256, 2048), dtype=torch.float32)
            for i0 in range(0, R_h.shape[0], 16):
                i1 = min(i0 + 16, R_h.shape[0])
                xp, _ = ce.hc_read(R_h[i0:i1].to(dev0, dtype=torch.float32), n_w, d_w, u_w)
                out[i0 * 256:i1 * 256] = xp.reshape(-1, 2048).cpu()
            return out

        xf_c_fp = read_ohc_all(R_cal_fp, ohc_n.to(dev0, dtype=torch.float32) + 1.0, ohc_d.to(dev0, dtype=torch.float32), ohc_u.to(dev0, dtype=torch.float32))
        M_tr = Bc * 256
        lm_P_map: Dict[str, Tuple[Optional[torch.Tensor], float]] = {}
        H_lm_gostar = load_gram_local("grams/output.input.safetensors", dev0)
        for pn in prof_names:
            xf_c_q = read_ohc_all(R_cal_q[pn], on_w, od8_w, ou8_w)
            H_q_lm = torch.zeros((2048, 2048), dtype=torch.float32, device=dev0)
            C_e_lm = torch.zeros((2048, 2048), dtype=torch.float32, device=dev0)
            for i0 in range(0, M_tr, 4096):
                i1 = min(i0 + 4096, M_tr)
                xq = xf_c_q[i0:i1].to(dev0); xf = xf_c_fp[i0:i1].to(dev0)
                H_q_lm.addmm_(xq.T, xq); C_e_lm.addmm_((xf - xq).T, xq)
            # Pick alpha in {0.0, 0.2, 0.4, 0.6, 0.8} minimizing hidden reconstruction error on Bv val slice!
            if Bv > 0:
                xv_q = xf_c_q[M_tr:].to(dev0); xv_f = xf_c_fp[M_tr:].to(dev0)
                mean_d = torch.diagonal(H_q_lm).mean().clamp(min=1e-12)
                H_r = H_q_lm.clone(); H_r.diagonal().add_(0.25 * mean_d)
                P_base = torch.cholesky_solve(C_e_lm.T, torch.linalg.cholesky(H_r)).T  # [2048,2048]: x_q @ P^T ~ x_fp - x_q
                best_a, best_mse = 0.0, float((xv_f - xv_q).pow(2).mean().item())
                for a in (0.15, 0.30, 0.50, 0.70, 0.90):
                    xp_hat = xv_q + a * (xv_q @ P_base.T)
                    ms = float((xv_f - xp_hat).pow(2).mean().item())
                    if ms < best_mse:
                        best_mse, best_a = ms, a
                print(f"  [lm_head QEP val {pn}] best_alpha={best_a:.2f} (val hidden MSE {float((xv_f-xv_q).pow(2).mean()):.4e} -> {best_mse:.4e})", flush=True)
                lm_P_map[pn] = (P_base if best_a > 0 else None, best_a)
            else:
                lm_P_map[pn] = (None, 0.0)
            del xf_c_q

    W_lm_f = W_lm_bf16.float()

    def quant_lm_head_variant(W_src_cpu: torch.Tensor, lfmt: str, H_g: torch.Tensor) -> Tuple[bytes, dict, float, bytes, bytes]:
        Hr = cq.rotate_gram_fwht(H_g, 64, False)
        hp = cq.prepare_hinv(Hr)
        Wr = torch.empty_like(W_src_cpu)
        b1 = np.empty((248320, 256), dtype=np.uint8)
        rn = np.empty((248320,), dtype=np.float16)
        for r0 in range(0, 248320, 16384):
            r1 = min(r0 + 16384, 248320)
            wrr = cq.apply_fwht(W_src_cpu[r0:r1].to(dev0), 64, False)
            Wr[r0:r1] = wrr.cpu()
            rn[r0:r1] = wrr.norm(dim=1).to(torch.float16).cpu().numpy()
            b1[r0:r1] = np.packbits((wrr >= 0).to(torch.uint8).cpu().numpy(), axis=1, bitorder="little")
        ql, sl, sig, nse = cq.quantize_gptq(Wr, *hp, lfmt, row_chunk=16384, scale_shifted=True)
        if lfmt != "Q8":
            sl = cq.refit_scales_global_h(Wr, ql, sl, Hr, lfmt, row_chunk=256, scale_shifted=True)
        sa = cq.audit_fp16_scales(sl, f"lm_head:{lfmt}", True, 7)
        db = round(10.0 * math.log10((sig + 1e-30) / (nse + 1e-30)), 3)
        blob = cq.pack_matrix(lfmt, ql, sl)
        del Wr, Hr, hp
        return blob, sa, db, b1.tobytes(), rn.tobytes()

    # Build base (un-QEP) W6/W4 sidecars + per-profile QEP-compensated lm_head!
    lm_prof_blobs = {}
    lm_prof_unqep_blobs = {}
    base_b1 = base_rn = None
    for pn in prof_names:
        lfmt = prof_cfgs[pn]["lm_fmt"]
        P_m, ba = lm_P_map[pn]
        if P_m is not None and ba > 0.0:
            W_adj = torch.empty_like(W_lm_f)
            Pt = (ba * P_m).contiguous()
            for r0 in range(0, 248320, 16384):
                r1 = min(r0 + 16384, 248320)
                wg = W_lm_f[r0:r1].to(dev0)
                W_adj[r0:r1] = (wg + wg @ Pt).cpu()
            lm_prof_blobs[pn] = quant_lm_head_variant(W_adj, lfmt, H_lm_gostar)
            del W_adj
        else:
            lm_prof_blobs[pn] = quant_lm_head_variant(W_lm_f, lfmt, H_lm_gostar)
        print(f"  [lm_head {pn} ({lfmt}, qep_a={ba:.2f})] {len(lm_prof_blobs[pn][0])/1e6:.2f} MB | H-SQNR={lm_prof_blobs[pn][2]:.2f} dB", flush=True)

    # Also build un-QEP Q8/W6/W4 sidecars (and check un-QEP vs QEP lm_head cleanly!)
    sc_blobs = {}
    for lfmt in ("W6", "W4"):
        bl, sa, db, b1b, rnb = quant_lm_head_variant(W_lm_f, lfmt, H_lm_gostar)
        sc_blobs[lfmt] = (bl, sa, db)
        if lfmt == "W6":
            base_b1, base_rn = b1b, rnb
    del H_lm_gostar; torch.cuda.empty_cache()

    # Merge per-layer dense parts into dense_<pn>.q4part
    for pn in prof_names:
        dp_path = os.path.join(args.persist_dir, f"dense_{pn}.q4part")
        all_recs = []
        lfmt = prof_cfgs[pn]["lm_fmt"]
        lm_bl, lm_sa, lm_db, b1_raw, rn_raw = lm_prof_blobs[pn]
        with open(dp_path, "wb") as fout:
            for l in range(40):
                sb = os.path.join(dense_part_dir, f"dl_{l:02d}_{pn}.bin")
                sj = json.load(open(os.path.join(dense_part_dir, f"dl_{l:02d}_{pn}.json")))
                with open(sb, "rb") as fin:
                    for r in sj:
                        fin.seek(int(r["offset"]))
                        off, nb = cq.write_aligned(fout, fin.read(int(r["nbytes"])), cq.Q4_ALIGN_HVX)
                        all_recs.append(dict(r, offset=off, nbytes=nb))
            o_n, n_n = cq.write_aligned(fout, ohc_n_f.tobytes(), cq.Q4_ALIGN_HVX)
            all_recs.append({"name": "model.language_model.hyper_connection_mixer.hc_norm.weight",
                             "tid": cq.TID_OUTPUT_HC_NORM, "layer": cq.Q4_LAYER_GLOBAL, "region_hint": cq.MHINT_DENSE,
                             "shape": [8192], "ggml_dims": [8192], "fmt": "F32", "fmt_id": cq.FMT_F32,
                             "layout_mode": cq.LAYOUT_ROW_MAJOR, "scale_exp_bias": 0, "fwht": 0, "fwht_seed": 0,
                             "flags": cq.TFLAG_PROMOTED_F32, "method": "raw", "offset": o_n, "nbytes": n_n})
            o_d, n_d = cq.write_aligned(fout, blob_od8, cq.Q4_ALIGN_HVX)
            all_recs.append({"name": "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
                             "tid": cq.TID_OUTPUT_HC_DOWN, "layer": cq.Q4_LAYER_GLOBAL, "region_hint": cq.MHINT_DENSE,
                             "shape": [256, 8192], "ggml_dims": [8192, 256], "fmt": "Q8", "fmt_id": cq.FMT_HVX_Q8_G64,
                             "layout_mode": cq.LAYOUT_HVX_TILE32, "scale_exp_bias": 7, "fwht": 64, "fwht_seed": 0,
                             "flags": 0, "method": "rtn", "scale_audit": sa_od8, "offset": o_d, "nbytes": n_d})
            o_u, n_u = cq.write_aligned(fout, blob_ou8, cq.Q4_ALIGN_HVX)
            all_recs.append({"name": "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
                             "tid": cq.TID_OUTPUT_HC_UP, "layer": cq.Q4_LAYER_GLOBAL, "region_hint": cq.MHINT_DENSE,
                             "shape": [8192, 256], "ggml_dims": [256, 8192], "fmt": "Q8", "fmt_id": cq.FMT_HVX_Q8_G64,
                             "layout_mode": cq.LAYOUT_HVX_TILE32, "scale_exp_bias": 7, "fwht": 64,
                             "fwht_seed": cq.FWHT_SEED_CANONICAL, "flags": cq.TFLAG_FWHT_SIGNS,
                             "method": "rtn", "scale_audit": sa_ou8, "offset": o_u, "nbytes": n_u})
            o_l, n_l = cq.write_aligned(fout, lm_bl, cq.Q4_ALIGN_PAGE)
            all_recs.append({"name": "lm_head.weight", "tid": cq.TID_OUTPUT_LM_HEAD, "layer": cq.Q4_LAYER_GLOBAL,
                             "region_hint": cq.MHINT_LM_HEAD, "shape": [248320, 2048], "ggml_dims": [2048, 248320],
                             "fmt": lfmt, "fmt_id": cq.FMT_META[lfmt]["id"], "layout_mode": cq.LAYOUT_HVX_TILE32,
                             "scale_exp_bias": 7, "fwht": 64, "fwht_seed": 0, "flags": cq.TFLAG_PAGE_ALIGNED,
                             "method": f"qep({lm_P_map[pn][1]:.2f})+gptq+globalH", "sqnr_db": lm_db,
                             "scale_audit": lm_sa, "offset": o_l, "nbytes": n_l})
            o_1, n_1 = cq.write_aligned(fout, b1_raw, cq.Q4_ALIGN_PAGE)
            o_r, n_r = cq.write_aligned(fout, rn_raw, cq.Q4_ALIGN_PAGE)
            all_recs.append({"name": "lm_head.shortlist_1bit", "tid": cq.TID_LM_HEAD_1BIT, "layer": cq.Q4_LAYER_GLOBAL,
                             "region_hint": cq.MHINT_LM_HEAD, "shape": [248320, 2048], "ggml_dims": [2048, 248320],
                             "fmt": "W1_SIGN", "fmt_id": cq.FMT_HVX_W1_SIGN, "layout_mode": cq.LAYOUT_ROW_MAJOR,
                             "scale_exp_bias": 0, "fwht": 64, "fwht_seed": 0, "flags": cq.TFLAG_PAGE_ALIGNED,
                             "offset": o_1, "nbytes": n_1})
            all_recs.append({"name": "lm_head.shortlist_rnorm", "tid": cq.TID_LM_HEAD_RNORM, "layer": cq.Q4_LAYER_GLOBAL,
                             "region_hint": cq.MHINT_LM_HEAD, "shape": [248320], "ggml_dims": [248320],
                             "fmt": "FP16", "fmt_id": cq.FMT_FP16, "layout_mode": cq.LAYOUT_ROW_MAJOR,
                             "scale_exp_bias": 0, "fwht": 0, "fwht_seed": 0, "flags": cq.TFLAG_PAGE_ALIGNED,
                             "offset": o_r, "nbytes": n_r})
        json.dump(all_recs, open(dp_path + ".json", "w"))
        for l in range(40):
            sb = os.path.join(dense_part_dir, f"dl_{l:02d}_{pn}.bin")
            if os.path.exists(sb): os.remove(sb)
        print(f"  [merged] dense_{pn}.q4part: {len(all_recs)} tensors, {os.path.getsize(dp_path)/1e6:.1f} MB", flush=True)

    # Sidecars (lm_head W6/W4 + hc W4)
    if args.emit_sidecars:
        for lfmt in ("W6", "W4"):
            bl, sa, db = sc_blobs[lfmt]
            scp = os.path.join(args.persist_dir, f"sidecar_lm_head_{lfmt.lower()}.q4sc")
            open(scp, "wb").write(bl)
            json.dump([{"name": "lm_head.weight", "tid": cq.TID_OUTPUT_LM_HEAD, "layer": cq.Q4_LAYER_GLOBAL,
                        "region_hint": cq.MHINT_LM_HEAD, "shape": [248320, 2048], "ggml_dims": [2048, 248320],
                        "fmt": lfmt, "fmt_id": cq.FMT_META[lfmt]["id"], "layout_mode": cq.LAYOUT_HVX_TILE32,
                        "scale_exp_bias": 7, "fwht": 64, "fwht_seed": 0, "flags": cq.TFLAG_PAGE_ALIGNED,
                        "method": "gptq+globalH", "sqnr_db": db, "scale_audit": sa, "offset": 0, "nbytes": len(bl)}],
                      open(scp + ".json", "w"))
        hcp = os.path.join(args.persist_dir, "sidecar_hc_w4.q4sc")
        hcr = []
        with open(hcp, "wb") as fs:
            for l in range(40):
                sb = os.path.join(dense_part_dir, f"hc4_{l:02d}.bin")
                sj = json.load(open(os.path.join(dense_part_dir, f"hc4_{l:02d}.json")))
                with open(sb, "rb") as fi:
                    for r in sj:
                        fi.seek(int(r["offset"]))
                        off, nb = cq.write_aligned(fs, fi.read(int(r["nbytes"])), cq.Q4_ALIGN_HVX)
                        hcr.append(dict(r, offset=off, nbytes=nb))
                os.remove(sb)
            od, nd = cq.write_aligned(fs, blob_od4, cq.Q4_ALIGN_HVX)
            hcr.append({"name": "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
                        "tid": cq.TID_OUTPUT_HC_DOWN, "layer": cq.Q4_LAYER_GLOBAL, "region_hint": cq.MHINT_DENSE,
                        "shape": [256, 8192], "ggml_dims": [8192, 256], "fmt": "W4", "fmt_id": cq.FMT_HVX_W4_G64,
                        "layout_mode": cq.LAYOUT_HVX_TILE32, "scale_exp_bias": 7, "fwht": 64, "fwht_seed": 0,
                        "flags": 0, "scale_audit": sa_od4, "offset": od, "nbytes": nd})
            ou, nu = cq.write_aligned(fs, blob_ou4, cq.Q4_ALIGN_HVX)
            hcr.append({"name": "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
                        "tid": cq.TID_OUTPUT_HC_UP, "layer": cq.Q4_LAYER_GLOBAL, "region_hint": cq.MHINT_DENSE,
                        "shape": [8192, 256], "ggml_dims": [256, 8192], "fmt": "W4", "fmt_id": cq.FMT_HVX_W4_G64,
                        "layout_mode": cq.LAYOUT_HVX_TILE32, "scale_exp_bias": 7, "fwht": 64,
                        "fwht_seed": cq.FWHT_SEED_CANONICAL, "flags": cq.TFLAG_FWHT_SIGNS,
                        "scale_audit": sa_ou4, "offset": ou, "nbytes": nu})
        json.dump(hcr, open(hcp + ".json", "w"))

    # Full-vocab 248,320 EXACT FP32 Eval on held-out eval_corpus_16x256.npz!
    with torch.no_grad():
        xf_bf16, _ = ce.hc_read(R_ev_fp.to(dev0), ohc_n.to(dev0, dtype=torch.float32) + 1.0,
                                ohc_d.to(dev0, dtype=torch.float32), ohc_u.to(dev0, dtype=torch.float32))
        xf_b_flat = xf_bf16.reshape(-1, 2048).cpu()

        def proj_lm_fp32(x_cpu: torch.Tensor, W_cpu_f32: torch.Tensor) -> torch.Tensor:
            W_g = W_cpu_f32.to(dev0, dtype=torch.float32)
            out = torch.empty((x_cpu.shape[0], W_g.shape[0]), dtype=torch.float32, device="cpu")
            for i0 in range(0, x_cpu.shape[0], 256):
                out[i0:i0 + 256] = F.linear(x_cpu[i0:i0 + 256].to(dev0), W_g).cpu()
            del W_g; torch.cuda.empty_cache()
            return out

        def unpack_lm_blob(lfmt: str, blob: bytes) -> torch.Tensor:
            w = torch.from_numpy(cq.dequant_matrix_py(lfmt, blob, 248320, 2048, exp_bias=7))
            for r0 in range(0, 248320, 16384):
                w[r0:r0 + 16384] = cq.apply_fwht(w[r0:r0 + 16384].to(dev0), 64, False).cpu()
            return w

        logits_bf16 = proj_lm_fp32(xf_b_flat, W_lm_f)
        tgt_flat = torch.from_numpy(ev_tgt.reshape(-1)).long()
        ref_t1_2d = torch.argmax(logits_bf16.reshape(Be_ev, Te_ev, -1), dim=-1)
        bf16_loop_seqs = [bi for bi in range(Be_ev) if ce.detect_repetition_loop(ref_t1_2d[bi].tolist())]
        lp_r = F.log_softmax(logits_bf16, dim=-1)
        nll_r = -lp_r.gather(-1, tgt_flat.unsqueeze(-1)).squeeze(-1).numpy()
        np.savez(os.path.join(args.persist_dir, "bf16_eval_ref.npz"),
                 ref_top1=ref_t1_2d.numpy().astype(np.int32), nll_bf16=nll_r.astype(np.float32),
                 seq0_greedy=ref_t1_2d[0].numpy().astype(np.int32))
        del lp_r

        taps_save = {"bf16": torch.cat([taps_bf16[i] for i in range(5)], dim=-1).numpy().astype(np.float16)}
        for pn in prof_names:
            taps_save[pn] = torch.cat([taps_prof[pn][i] for i in range(5)], dim=-1).numpy().astype(np.float16)
        np.savez(os.path.join(args.persist_dir, "dflash2_eval_taps.npz"), **taps_save)

        eval_rep = {
            "version": "Harmony-Quant-v2",
            "v2_config": {
                "calib_tokens": Bc * 256, "val_tokens": Bv * 256,
                "calib_sources": cal_sources, "calib_license_audit": "STRICTLY_PERMISSIVE_NO_NC",
                "k_gu": args.k_gu, "k_dn": args.k_dn,
                "qep_dense_alpha": args.qep_dense_alpha, "qep_dense_ridge": args.qep_dense_ridge,
                "qep_gu_alpha": args.qep_gu_alpha, "qep_dn_alpha": args.qep_dn_alpha,
                "dn_cd_sweeps": args.dn_cd_sweeps, "global_h_experts": True,
                "dropped_by_pilot": ["magr", "expert_fwht_signs", "gate_up_cd", "B_safe"],
                "lm_head_qep_val_alphas": {pn: lm_P_map[pn][1] for pn in prof_names},
                "kv_v_center_cos_vs_eval": round(kvc_cos, 6),
            },
            "v1_reference_kld": {"W4_max": 0.067744, "A_iq": 0.159937, "B_safe": 0.297683},
            "corpus": {"n_seqs": Be_ev, "seq_len": Te_ev, "total_tokens": Be_ev * Te_ev,
                       "domains": {d: ev_domains.count(d) for d in sorted(set(ev_domains))},
                       "engram_mode": "exact_bf16_q4e"},
            "gates": {"max_mean_kld": ce.GATE_MAX_MEAN_KLD, "max_sure_flip_pct": ce.GATE_MAX_SURE_FLIP_PCT,
                      "min_shortlist_r1_top1024": ce.GATE_MIN_SHORTLIST_R1},
            "bf16_ref_repetition_loops": len(bf16_loop_seqs),
            "bf16_ref_loop_seqs": bf16_loop_seqs,
            "profiles": {}, "profiles_unqep_lm_head": {}, "w4max_lm_w6_splice": {},
            "shortlist_1bit": {}, "layer_cosine": layer_cos, "router_top8_agree_pct": router_agree,
            "experts_summary": {pn: {"total_mb": round(sum(x["mb"] for x in exp_reports[pn]), 1),
                                     "avg_gu_db": round(float(np.mean([x["gu_db"] for x in exp_reports[pn]])), 2),
                                     "avg_dn_db": round(float(np.mean([x["dn_db"] for x in exp_reports[pn]])), 2)}
                                for pn in prof_names},
        }

        nsub = min(512, xf_b_flat.shape[0])
        b1_arr = np.frombuffer(base_b1, dtype=np.uint8).reshape(248320, 256)
        rn_arr = np.frombuffer(base_rn, dtype=np.float16).reshape(248320)
        eval_rep["shortlist_1bit"] = ce.eval_1bit_shortlist_recall(xf_b_flat[:nsub].to(dev0), logits_bf16[:nsub].to(dev0), b1_arr, rn_arr)

        def eval_and_div32(lq: torch.Tensor):
            m_all = ce.compute_logit_metrics(logits_bf16, lq, tgt_flat)
            by_d = {}
            for d in sorted(set(ev_domains)):
                idxs = [i for i, dm in enumerate(ev_domains) if dm == d]
                by_d[d] = ce.compute_logit_metrics(
                    logits_bf16.reshape(Be_ev, Te_ev, -1)[idxs].reshape(-1, 248320),
                    lq.reshape(Be_ev, Te_ev, -1)[idxs].reshape(-1, 248320),
                    torch.from_numpy(ev_tgt[idxs].reshape(-1)).long(),
                )
            qt1 = torch.argmax(lq.reshape(Be_ev, Te_ev, -1), dim=-1)
            fdivs, ex32, nw = [], 0, 0
            for bi in range(Be_ev):
                for s0 in range(0, Te_ev - 32 + 1, 32):
                    eq = (ref_t1_2d[bi, s0:s0 + 32] == qt1[bi, s0:s0 + 32]).tolist()
                    nw += 1
                    if all(eq): ex32 += 1; fdivs.append(32)
                    else: fdivs.append(eq.index(False))
            loops = sum(int(ce.detect_repetition_loop(qt1[bi].tolist())) for bi in range(Be_ev))
            d32 = {"n_windows": nw, "exact_32_match_pct": round(100.0 * ex32 / nw, 2),
                   "mean_first_div_tok": round(float(np.mean(fdivs)), 2),
                   "median_first_div_tok": round(float(np.median(fdivs)), 2), "repetition_loops": loops}
            return m_all, by_d, d32

        W_w6_unqep = unpack_lm_blob("W6", sc_blobs["W6"][0])
        for pn in prof_names:
            xp, _ = ce.hc_read(R_ev_q[pn].to(dev0), on_w, od8_w, ou8_w)
            xp_f = xp.reshape(-1, 2048).cpu()
            lfmt = prof_cfgs[pn]["lm_fmt"]
            Wq_lm = unpack_lm_blob(lfmt, lm_prof_blobs[pn][0])
            lq = proj_lm_fp32(xp_f, Wq_lm)
            m_all, by_d, d32 = eval_and_div32(lq)
            q_loops = max(0, d32["repetition_loops"] - len(bf16_loop_seqs))
            p_raw = (m_all["kld_mean"] <= ce.GATE_MAX_MEAN_KLD and m_all["sure_flip_pct"] <= ce.GATE_MAX_SURE_FLIP_PCT and d32["repetition_loops"] == 0)
            p_adj = (m_all["kld_mean"] <= ce.GATE_MAX_MEAN_KLD and m_all["sure_flip_pct"] <= ce.GATE_MAX_SURE_FLIP_PCT and q_loops == 0)
            eval_rep["profiles"][pn] = {
                "overall": m_all, "by_domain": by_d, "div_at_32": d32,
                "quant_induced_loops": q_loops, "PASS": p_raw, "PASS_baseline_adjusted": p_adj,
            }
            v1k = 0.067744 if "W4_max" in pn else 0.159937
            print(
                f"  [EVAL {pn:9s}] PPL {m_all['ppl_bf16']:.4f}->{m_all['ppl_q']:.4f} ({m_all['ln_ppl_ratio']*100:+.2f}%) | "
                f"KLD={m_all['kld_mean']:.5f} (vs v1 {v1k:.5f}: {m_all['kld_mean']-v1k:+.5f} = {(m_all['kld_mean']/v1k-1)*100:+.1f}%) | "
                f"med={m_all['kld_median']:.5f} p99={m_all['kld_p99']:.4f} | top1={m_all['top1_agree_pct']:.2f}% "
                f"top5={m_all['top5_contain_pct']:.2f}% | sure={m_all['sure_flip_pct']:.2f}% ({m_all['sure_flips']}/{m_all['sure_tokens']}) "
                f"| q_loops={q_loops} | {'PASS' if p_adj else 'FAIL'}",
                flush=True,
            )
            for dm, dv in sorted(by_d.items()):
                print(f"      {dm:13s}: KLD={dv['kld_mean']:.5f} top1={dv['top1_agree_pct']:.2f}% sure={dv['sure_flips']}/{dv['sure_tokens']}", flush=True)
            del lq, Wq_lm
            # Also log un-QEP W6 lm_head splice metric
            lq_u = proj_lm_fp32(xp_f, W_w6_unqep)
            mu = ce.compute_logit_metrics(logits_bf16, lq_u, tgt_flat)
            if "W4_max" in pn:
                eval_rep["w4max_lm_w6_splice"] = {"overall": mu}
            eval_rep["profiles_unqep_lm_head"][pn + "+W6_unqep"] = mu
            print(f"      [splice un-QEP W6 head] KLD={mu['kld_mean']:.5f} top1={mu['top1_agree_pct']:.2f}%", flush=True)
            del lq_u
        del W_w6_unqep, logits_bf16, W_lm_f; gc.collect(); torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 4: Gram-Calibrated Dec 7 2026 blk.40 MTP (upgraded over v1 RTN!)
    # =========================================================================
    if args.pack_mtp:
        print("\n=== STAGE 4: Packing Gram-Calibrated Dec 7 2026 blk.40 MTP ===", flush=True)
        mtp_keys = sorted(k for k in weight_map if k.startswith("mtp.") and ".experts." not in k)
        mtp_sd = {}
        by_s = {}
        for k in mtp_keys: by_s.setdefault(weight_map[k], []).append(k)
        for sn, ks in sorted(by_s.items()):
            with safe_open(os.path.join(args.cache_dir, sn), framework="pt", device="cpu") as sf:
                for k in ks: mtp_sd[k] = sf.get_tensor(k)
        # Compute real blk.40 MoE input Gram H_mtp_gu using calibrated R_cal_fp[:64] (16,384 tok)!
        with torch.no_grad():
            Bm = min(64, Bc)
            with safe_open(os.path.join(args.cache_dir, weight_map["model.language_model.embed_tokens.weight"]), framework="pt", device="cpu") as sf:
                ew = sf.get_tensor("model.language_model.embed_tokens.weight")
                en_tok = ew[torch.from_numpy(cal_tok_all[:Bm, 1:]).long()].float()
                del ew
            enorm = mtp_sd["mtp.pre_fc_norm_embedding.weight"].to(dev0, dtype=torch.float32) + 1.0
            hnorm = mtp_sd["mtp.pre_fc_norm_hidden.weight"].to(dev0, dtype=torch.float32) + 1.0
            fce = mtp_sd["mtp.fc_embedding.weight"].to(dev0, dtype=torch.float32)
            fch = mtp_sd["mtp.fc_hidden.weight"].to(dev0, dtype=torch.float32)
            H_mtp_gu = torch.zeros((2048, 2048), dtype=torch.float32, device=dev0)
            p0 = "mtp.layers.0."
            def gm(s): return mtp_sd[p0 + s].to(dev0, dtype=torch.float32)
            def gmn(s): return mtp_sd[p0 + s].to(dev0, dtype=torch.float32) + 1.0
            for i0 in range(0, Bm, 16):
                i1 = min(i0 + 16, Bm)
                e2 = F.linear(ce.rms_norm(en_tok[i0:i1].to(dev0), enorm), fce)
                hn = ce.rms_norm(R_cal_fp[i0:i1].to(dev0, dtype=torch.float32), hnorm).reshape(i1 - i0, 256, 4, 2048)
                Rm = (F.linear(hn, fch) + e2.unsqueeze(2)).reshape(i1 - i0, 256, 8192)
                xa, ia = ce.hc_read(Rm, gmn("attn_hyper_connection.hc_norm.weight"),
                                    gm("attn_hyper_connection.input_mix_weight_down.weight"),
                                    gm("attn_hyper_connection.input_mix_weight_up.weight"),
                                    gm("attn_hyper_connection.block_inject_weight.weight"))
                ya = ce.qsa_forward(xa, gm("self_attn.q_proj.weight"), gm("self_attn.k_proj.weight"),
                                    gm("self_attn.v_proj.weight"), gmn("self_attn.q_norm.weight"),
                                    gmn("self_attn.k_norm.weight"), gm("self_attn.o_proj.weight"))
                Rm = ce.hc_write(Rm, ya, ia)
                xf, _ = ce.hc_read(Rm, gmn("mlp_hyper_connection.hc_norm.weight"),
                                   gm("mlp_hyper_connection.input_mix_weight_down.weight"),
                                   gm("mlp_hyper_connection.input_mix_weight_up.weight"),
                                   gm("mlp_hyper_connection.block_inject_weight.weight"))
                xff = xf.reshape(-1, 2048)
                H_mtp_gu.addmm_(xff.T, xff)
            Hr_mtp_gu = cq.rotate_gram_fwht(H_mtp_gu, 64, False)
            hp_mtp_gu = cq.prepare_hinv(Hr_mtp_gu)

        mtp_b = os.path.join(args.persist_dir, "mtp_blk40.q4part")
        mrecs = []
        with open(mtp_b, "wb") as fm:
            for k in mtp_keys:
                for lname, tid, lid, rh, t, is_prom in cq.expand_and_normalize_hf_tensor(k, mtp_sd[k], norm_log):
                    ps = list(t.shape); gd = list(reversed(ps))
                    fmt, fwht, us, _, _ = dense_policy_v2(tid, 40, prof_cfgs[prof_names[0]])
                    if fmt in cq.FMT_META and t.ndim == 2 and ps[0] % 32 == 0 and ps[1] % 256 == 0:
                        Wg = cq.apply_fwht(t.float().to(dev0), fwht, us)
                        qn, su, _ = cq.quantize_rtn(Wg, fmt, scale_shifted=True)
                        sa = cq.audit_fp16_scales(su, lname, True, 7)
                        off, nb = cq.write_aligned(fm, cq.pack_matrix(fmt, qn, su), cq.Q4_ALIGN_HVX)
                        mrecs.append({"name": lname, "tid": tid, "layer": 40, "region_hint": rh,
                                      "shape": ps, "ggml_dims": gd, "fmt": fmt, "fmt_id": cq.FMT_META[fmt]["id"],
                                      "layout_mode": cq.LAYOUT_HVX_TILE32, "scale_exp_bias": 7, "fwht": fwht,
                                      "fwht_seed": cq.FWHT_SEED_CANONICAL if us else 0,
                                      "flags": cq.TFLAG_FWHT_SIGNS if us else 0, "scale_audit": sa, "offset": off, "nbytes": nb})
                    else:
                        if fmt == "BF16": bl, fid = t.to(torch.bfloat16).view(torch.uint16).numpy().tobytes(), cq.FMT_BF16
                        elif fmt == "FP16": bl, fid = t.float().numpy().astype(np.float16).tobytes(), cq.FMT_FP16
                        else: bl, fid = t.float().numpy().astype(np.float32).tobytes(), cq.FMT_F32
                        off, nb = cq.write_aligned(fm, bl, cq.Q4_ALIGN_HVX)
                        mrecs.append({"name": lname, "tid": tid, "layer": 40, "region_hint": rh,
                                      "shape": ps, "ggml_dims": gd, "fmt": fmt, "fmt_id": fid,
                                      "layout_mode": cq.LAYOUT_ROW_MAJOR, "scale_exp_bias": 0, "fwht": 0, "fwht_seed": 0,
                                      "flags": cq.TFLAG_PROMOTED_F32 if (fid == cq.FMT_F32 and is_prom) else 0, "offset": off, "nbytes": nb})
        json.dump(mrecs, open(mtp_b + ".json", "w"))

        me_p = os.path.join(args.persist_dir, "layer_40_mtp.q4exp")
        with safe_open(os.path.join(args.cache_dir, weight_map["mtp.layers.0.mlp.experts.gate_up_proj"]), framework="pt", device="cpu") as sf:
            Mgu = sf.get_tensor("mtp.layers.0.mlp.experts.gate_up_proj")
            Mdn = sf.get_tensor("mtp.layers.0.mlp.experts.down_proj")
        m_meta = []
        with open(me_p, "wb") as fo:
            for e in range(256):
                wgu = Mgu[e].float(); wd = Mdn[e].float()
                if wgu.shape == (2048, 1024): wgu = wgu.T.contiguous()
                if wd.shape == (512, 2048): wd = wd.T.contiguous()
                wg_r = cq.apply_fwht(wgu.to(dev0), 64, False)
                qgu, sgu, _ = vm.quantize_v2_single(wg_r, Hr_mtp_gu, hp_mtp_gu, "W4", do_global_h=True, cd_sweeps=0)
                qd, sdu, _ = cq.quantize_rtn(cq.apply_fwht(wd.to(dev0), 64, False), "W4", scale_shifted=True)
                ea = cq.ScaleAuditAccumulator()
                ea.update(cq.audit_fp16_scales(sgu[:512], f"L40.e{e}.g", True, 7))
                ea.update(cq.audit_fp16_scales(sgu[512:], f"L40.e{e}.u", True, 7))
                ea.update(cq.audit_fp16_scales(sdu, f"L40.e{e}.d", True, 7))
                bg = cq.pack_matrix("W4", qgu[:512], sgu[:512])
                bu = cq.pack_matrix("W4", qgu[512:], sgu[512:])
                bd = cq.pack_matrix("W4", qd, sdu)
                off, tot = cq.write_aligned(fo, bg + bu + bd, cq.Q4_ALIGN_PAGE)
                m_meta.append({"e": e, "offset": off, "total": tot, "gate_b": len(bg), "up_b": len(bu), "down_b": len(bd),
                               "gu_fmt": "W4", "dn_fmt": "W4", "fwht": 64, "scale_audit": ea.to_dict()})
        json.dump(m_meta, open(me_p + ".json", "w"))
        print(f"  [MTP blk.40 GPTQ+globalH] dense={os.path.getsize(mtp_b)/1e6:.1f} MB, experts={os.path.getsize(me_p)/1e6:.1f} MB", flush=True)
        del Mgu, Mdn, H_mtp_gu, Hr_mtp_gu, hp_mtp_gu

    eval_rep["elapsed_sec"] = round(time.time() - t_run0, 1)
    rep_p = os.path.join(args.persist_dir, "eval_report.json")
    json.dump(eval_rep, open(rep_p, "w"), indent=2)
    json.dump(eval_rep, open(os.path.join(args.out_dir, "eval_report.json"), "w"), indent=2)
    open(os.path.join(args.out_dir, "ALL_DONE.ready"), "w").write(json.dumps({"elapsed_sec": eval_rep["elapsed_sec"], "profiles": prof_names}) + "\n")
    print(f"\n=== HARMONY v2 ALL DONE in {eval_rep['elapsed_sec']/60:.1f} min! Saved {rep_p} ===", flush=True)
    t_wait = time.time()
    while time.time() - t_wait < 2400:
        if not [fn for fn in os.listdir(args.out_dir) if fn.endswith(".q4exp")]:
            print("[LAN-v2] All .q4exp drained cleanly! Exiting.", flush=True)
            break
        time.sleep(5.0)


if __name__ == "__main__":
    main()
