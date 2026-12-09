#!/usr/bin/env python3
"""colab_v3_eval_kld.py — Fast Self-Contained A100-80GB True-BF16 KLD & PPL Evaluator for Harmony v3.

Runs lockstep FP32 evaluation of `/content/harmony_v3_out/manifest_*.json` (`layer_XX_*.q4fnt`)
directly against exact `Qwen/Qwen4-35B-A3B` BF16 **BEFORE downloading the 9.60 GiB pack**!

- Apples-to-apples corpus: pass `eval_corpus_16x256.npz` (exact 4,096 held-out tokens + exact BF16
  Engram `ple_emb_bf16` used for Harmony v1 `W4_max=0.06774` and v2 `W4_max_v2=0.06486`,
  `A_iq_v2=0.14100`!). If `--eval-corpus` is omitted or missing, `--auto-wt2` builds a 16x256
  WikiText-2 held-out corpus on the fly (note: zero-Engram if `.q4e` absent — clearly labeled!).
- Dense precision modes:
    * `q8`   (default): Simulates splicing v3 experts into `W4_max_v2.q4rm` (`Q8_G64` FWHT-64 dense
                        & `lm_head`, 44.6 dB near-lossless!).
    * `bf16`          : Exact BF16 dense & `lm_head` to isolate pure routed-expert trellis KLD.
- Correctly unpacks BOTH `trellis32` (`Q4_LAYOUT_HVX_TRELLIS32`) and `row_major` `FNT-k/512`,
  handles `Q8_G64` outlier `down_proj` (`dn_k==16`, auto-detecting `q8_dn_has_signs`!), and
  deletes each consumed BF16 shard immediately to stay `< 18 GB` Colab disk!

Usage on Colab A100:
  python3 -u /content/v3/colab_v3_eval_kld.py \
    --v3-dir /content/harmony_v3_out \
    --eval-corpus /content/eval_corpus_16x256.npz \
    --dense-mode q8 \
    --out-json /content/harmony_v3_out/v3_eval_report.json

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
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
import fnt_codecs as fc  # noqa: E402

GATE_MAX_MEAN_KLD = 0.12
GATE_MAX_SURE_FLIP_PCT = 2.0


# =============================================================================
# 1. Fast Vectorized Unpackers (`TRELLIS32` & Row-Major `FNT-k/512` & `Q8_G64`)
# =============================================================================

@torch.no_grad()
def unpack_fnt_matrix_gpu(
    buf: bytes,
    N: int,
    K: int,
    k: int,
    codec: str,
    layout: str,
    exp_bias: int,
    fwht_size: int,
    sign_mode: str,
    device: torch.device,
) -> torch.Tensor:
    """Fast GPU unpack matching `fnt_ref.h` bit-for-bit -> unrotated [N, K] float32."""
    ng = K // 512
    bsz = 2 + 32 * k
    assert len(buf) == N * ng * bsz, f"Bad FNT blob len {len(buf)} != {N*ng*bsz}"
    raw = np.frombuffer(buf, dtype=np.uint8)

    if layout == "trellis32":
        nt = N // 32
        tb = 32 * bsz
        hb = 512 * k
        tiles = raw.reshape(nt, ng, tb)
        syms = np.empty((nt, ng, 32, 4, 64), dtype=np.uint8)
        for h in range(2):
            hp = tiles[:, :, h * hb:(h + 1) * hb]
            lo_p = hp[:, :, :2048].reshape(nt, ng, 64, 32)
            sl = np.empty((nt, ng, 64, 64), dtype=np.uint8)
            sl[:, :, :, 0::2] = lo_p & 0xF
            sl[:, :, :, 1::2] = lo_p >> 4
            for b in range(k - 4):
                off = 2048 + b * 512
                bp = hp[:, :, off:off + 512].reshape(nt, ng, 64, 8)
                ub = np.unpackbits(bp, axis=-1, bitorder="little")  # [nt, ng, 64, 64]
                sl |= (ub << (4 + b)).astype(np.uint8)
            # Transpose [steps=64, lanes=64] -> [lanes=64, steps=64] -> [r=32, st=2, 64]
            syms[:, :, :, h * 2:h * 2 + 2, :] = np.swapaxes(sl, -1, -2).reshape(nt, ng, 32, 2, 64)
        syms = syms.transpose(0, 2, 1, 3, 4).reshape(N, ng, 4, 64)
        su = np.ascontiguousarray(tiles[:, :, 2 * hb:]).view(np.uint16).reshape(nt, ng, 32).transpose(0, 2, 1).reshape(N, ng)
    else:
        blks = raw.reshape(N * ng, bsz)
        su = np.ascontiguousarray(blks[:, :2]).view(np.uint16).reshape(N, ng)
        st_b = blks[:, 2:].reshape(N * ng * 4, 8 * k)
        bits = np.unpackbits(st_b, axis=-1, bitorder="little").reshape(N * ng * 4, 64, k)
        syms_f = np.zeros((N * ng * 4, 64), dtype=np.uint8)
        for b in range(k):
            syms_f |= (bits[:, :, b] << b).astype(np.uint8)
        syms = syms_f.reshape(N, ng, 4, 64)

    cb = fc.get_codebook_torch(codec, device)
    s_t = torch.from_numpy(su.view(np.float16).copy()).to(device=device, dtype=torch.float32) * math.ldexp(1.0, -exp_bias)
    u = fc.decode_syms_torch(torch.from_numpy(syms).to(device), cb, k).reshape(N, ng, 512)
    wr = (u * s_t.unsqueeze(-1)).reshape(N, K)
    return fc.unapply_fwht(wr, fwht_size, sign_mode)


@torch.no_grad()
def unpack_q8_g64_tile32_gpu(
    buf: bytes, N: int, K: int, exp_bias: int, fwht_size: int, sign_mode: str, device: torch.device
) -> torch.Tensor:
    nt = N // 32
    ng = K // 64
    raw = np.frombuffer(buf, dtype=np.uint8).reshape(nt, 33 * K)
    q = torch.from_numpy(raw[:, :32 * K].view(np.int8).reshape(N, ng, 64).copy()).to(device=device, dtype=torch.float32)
    s = torch.from_numpy(raw[:, 32 * K:].view(np.uint16).view(np.float16).reshape(N, ng).copy()).to(device=device, dtype=torch.float32)
    wr = (q * (s * math.ldexp(1.0, -exp_bias)).unsqueeze(-1)).reshape(N, K)
    return fc.unapply_fwht(wr, fwht_size, sign_mode)


@torch.no_grad()
def sim_q8_g64_rtn(W: torch.Tensor, fwht: int = 64, sign_mode: str = "none", exp_bias: int = 7) -> torch.Tensor:
    """Simulated Q8_G64 TILE32 (44.6 dB) matching W4_max_v2 resident dense weights."""
    N, K = W.shape
    if W.ndim != 2 or N % 32 != 0 or K % 256 != 0:
        return W.float()
    Wr = fc.apply_fwht(W.float(), fwht, sign_mode).reshape(N, K // 64, 64)
    fac = float(2 ** exp_bias)
    mx = Wr.abs().amax(dim=-1).clamp(min=1e-12)
    sf = ((mx / 127.0) * fac).clamp(max=65504.0).to(torch.float16).float() / fac
    q = torch.round(Wr / sf.unsqueeze(-1).clamp(min=1e-12)).clamp(-127.0, 127.0)
    return fc.unapply_fwht((q * sf.unsqueeze(-1)).reshape(N, K), fwht, sign_mode)


# =============================================================================
# 2. Exact Self-Contained Qwen4-35B-A3B Block Forward (FP32, HF weight order)
# =============================================================================

def rms_norm(x: torch.Tensor, gamma: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * gamma.float()


def grouped_rms_norm(x: torch.Tensor, gamma: torch.Tensor, hc: int = 4, d: int = 2048, eps: float = 1e-6) -> torch.Tensor:
    orig = x.shape
    xg = x.float().reshape(*orig[:-1], hc, d)
    gg = gamma.float().reshape(hc, d)
    inv = torch.rsqrt(xg.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xg * inv * gg).reshape(orig)


def l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).sum(dim=-1, keepdim=True) + eps)


def rope_neox_partial(x: torch.Tensor, pos: torch.Tensor, n_rot: int = 64, theta: float = 10000000.0) -> torch.Tensor:
    half = n_rot // 2
    inv_f = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float64) * 2.0 / float(n_rot)))
    ang = pos.to(torch.float64)[:, None] * inv_f[None, :]
    cs = torch.cos(ang).float()[None, :, None, :]
    sn = torch.sin(ang).float()[None, :, None, :]
    x1, x2, xr = x[..., :half], x[..., half:n_rot], x[..., n_rot:]
    return torch.cat([x1 * cs - x2 * sn, x2 * cs + x1 * sn, xr], dim=-1)


def hc_read(
    R: torch.Tensor, w_norm: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor,
    w_inj: Optional[torch.Tensor] = None, hc: int = 4, d: int = 2048,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    B, T, _ = R.shape
    hn = grouped_rms_norm(R, w_norm, hc, d)
    lo = F.silu(F.linear(hn, w_down.float()) * (1.0 / hc))
    u = F.linear(lo, w_up.float()).reshape(B, T, hc, d)
    mixed = (torch.sigmoid(u) * hn.reshape(B, T, hc, d)).mean(dim=2)
    inj = F.linear(hn, w_inj.float()) if w_inj is not None else None
    return mixed, inj


def hc_write(R: torch.Tensor, y: torch.Tensor, inj: torch.Tensor, hc: int = 4, d: int = 2048) -> torch.Tensor:
    B, T, _ = R.shape
    g = 2.0 * torch.sigmoid(inj.float() * (1.0 / hc))
    return (R.float().reshape(B, T, hc, d) + y.float().unsqueeze(2) * g.unsqueeze(-1)).reshape(B, T, hc * d)


def ple_forward(R: torch.Tensor, ple_emb: torch.Tensor, wk, wv, nk, nq, nc, cw) -> torch.Tensor:
    """Exact Qwen4-35B-A3B layer-1 PLE / Engram gated dilated-conv block."""
    B, T, _ = R.shape
    k_raw = F.linear(ple_emb.float(), wk.float())
    val = F.linear(ple_emb.float(), wv.float())
    key = grouped_rms_norm(k_raw, nk, 4, 2048).reshape(B, T, 4, 2048)
    qry = grouped_rms_norm(R, nq, 4, 2048).reshape(B, T, 4, 2048)
    s = (key * qry).sum(dim=-1) / math.sqrt(2048.0)
    gate = torch.sigmoid(torch.sign(s) * torch.sqrt(torch.clamp(s.abs(), min=1e-6)))
    gated = (val.unsqueeze(2) * gate.unsqueeze(-1)).reshape(B, T, 8192)
    normd = grouped_rms_norm(gated, nc, 4, 2048)
    x_c = F.pad(normd.transpose(1, 2), (9, 0))
    w_c = cw.float().reshape(8192, 1, 4)
    conv_out = F.silu(F.conv1d(x_c, w_c, dilation=3, groups=8192)).transpose(1, 2)
    return R.float() + gated + conv_out


def qsa_forward(x: torch.Tensor, wq, wk, wv, qn, kn, wo, *, nh: int = 16, nkv: int = 2, hd: int = 256, n_rot: int = 64) -> torch.Tensor:
    """Exact Qwen4-35B-A3B QSA attention w/ interleaved sigmoid(q_gate) (exact for T <= 2048)."""
    B, T, _ = x.shape
    xf = x.float()
    qf = F.linear(xf, wq.float()).reshape(B, T, nh, 2, hd)
    q_raw, q_gate = qf[:, :, :, 0, :], qf[:, :, :, 1, :]
    k_raw = F.linear(xf, wk.float()).reshape(B, T, nkv, hd)
    v = F.linear(xf, wv.float()).reshape(B, T, nkv, hd)
    pos = torch.arange(T, device=x.device, dtype=torch.int64)
    q = rope_neox_partial(rms_norm(q_raw, qn), pos, n_rot)
    k = rope_neox_partial(rms_norm(k_raw, kn), pos, n_rot)
    k_exp = k.repeat_interleave(nh // nkv, dim=2)
    v_exp = v.repeat_interleave(nh // nkv, dim=2)
    attn = F.scaled_dot_product_attention(
        q.transpose(1, 2), k_exp.transpose(1, 2), v_exp.transpose(1, 2),
        is_causal=True, scale=1.0 / math.sqrt(float(hd)),
    ).transpose(1, 2)
    gated = (attn * torch.sigmoid(q_gate)).reshape(B, T, nh * hd)
    return F.linear(gated, wo.float())


def gdn_forward(x: torch.Tensor, w_qkv, w_z, w_b, w_a, ssm_a, dt_b, cw, sn, wo, *, hk: int = 16, hv: int = 32, hd: int = 128) -> torch.Tensor:
    """Exact HF grouped V-head [16, 2, 128] Gated DeltaNet forward (sigmoid(z), L2 Q/K norm)."""
    B, T, _ = x.shape
    xf = x.float()
    qkv = F.linear(xf, w_qkv.float())
    z = F.linear(xf, w_z.float()).reshape(B, T, hv, hd)
    beta = torch.sigmoid(F.linear(xf, w_b.float()))
    alpha = F.linear(xf, w_a.float())
    gate = ssm_a.float().view(1, 1, hv) * F.softplus(alpha + dt_b.float().view(1, 1, hv))
    g = torch.exp(gate)
    c_dim = (2 * hk + hv) * hd
    x_c = F.pad(qkv.transpose(1, 2), (3, 0))
    h = F.silu(F.conv1d(x_c, cw.float().reshape(c_dim, 1, 4), groups=c_dim)).transpose(1, 2)
    q_dim = hk * hd
    q = l2_norm(h[..., :q_dim].reshape(B, T, hk, hd)).repeat_interleave(hv // hk, dim=2)
    k = l2_norm(h[..., q_dim:2 * q_dim].reshape(B, T, hk, hd)).repeat_interleave(hv // hk, dim=2)
    v = h[..., 2 * q_dim:].reshape(B, T, hv, hd)
    S = torch.zeros((B, hv, hd, hd), dtype=torch.float32, device=x.device)
    o = torch.empty((B, T, hv, hd), dtype=torch.float32, device=x.device)
    inv_sqrt_hd = 1.0 / math.sqrt(float(hd))
    for t in range(T):
        kt, qt, vt = k[:, t], q[:, t], v[:, t]
        gt = g[:, t].unsqueeze(-1)
        bt = beta[:, t].unsqueeze(-1)
        kv = torch.einsum("bhrc,bhr->bhc", S, kt)
        delta = (vt - gt * kv) * bt
        S = S * gt.unsqueeze(-1) + torch.einsum("bhr,bhc->bhrc", kt, delta)
        o[:, t] = torch.einsum("bhrc,bhr->bhc", S, qt) * inv_sqrt_hd
    inv_rms = torch.rsqrt(o.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    yn = (o * inv_rms * sn.float().view(1, 1, 1, hd) * torch.sigmoid(z)).reshape(B, T, hv * hd)
    return F.linear(yn, wo.float())


def detect_rep_loop(toks: List[int], n: int = 8, reps: int = 4) -> bool:
    seen: Dict[tuple, int] = {}
    for i in range(len(toks) - n + 1):
        g = tuple(toks[i:i + n])
        seen[g] = seen.get(g, 0) + 1
        if seen[g] >= reps:
            return True
    return False


def compute_metrics(lr: torch.Tensor, lq: torch.Tensor, tgt: torch.Tensor) -> dict:
    lpr = F.log_softmax(lr, dim=-1)
    lpq = F.log_softmax(lq, dim=-1)
    pr = torch.exp(lpr)
    kld = (pr * (lpr - lpq)).sum(dim=-1).clamp(min=0.0)
    nr = float((-lpr.gather(-1, tgt[:, None]).squeeze(-1)).mean().item())
    nq = float((-lpq.gather(-1, tgt[:, None]).squeeze(-1)).mean().item())
    t1r = torch.argmax(lr, dim=-1)
    t1q = torch.argmax(lq, dim=-1)
    t5q = torch.topk(lq, 5, dim=-1).indices
    t5_hit = (t5q == t1r[:, None]).any(dim=-1).float().mean().item() * 100.0
    pmax = pr.gather(-1, t1r[:, None]).squeeze(-1)
    sure = pmax >= 0.90
    s_tot = int(sure.sum().item())
    s_flp = int((sure & (t1r != t1q)).sum().item())
    kv = kld.cpu().numpy()
    return {
        "n_tokens": int(tgt.numel()),
        "ppl_bf16": float(math.exp(nr)), "ppl_q": float(math.exp(nq)),
        "ln_ppl_ratio": float(nq - nr),
        "kld_mean": float(kv.mean()), "kld_median": float(np.median(kv)),
        "kld_p95": float(np.percentile(kv, 95)), "kld_p99": float(np.percentile(kv, 99)),
        "kld_max": float(kv.max()),
        "top1_agree_pct": float((t1r == t1q).float().mean().item() * 100.0),
        "top5_contain_pct": float(t5_hit),
        "sure_tokens": s_tot, "sure_flips": s_flp,
        "sure_flip_pct": float(100.0 * s_flp / max(s_tot, 1)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3-dir", default="/content/harmony_v3_out")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--eval-corpus", default="/content/eval_corpus_16x256.npz")
    ap.add_argument("--auto-wt2", action="store_true", help="Fallback: build 16x256 WikiText-2 tokens if npz absent")
    ap.add_argument("--dense-mode", default="q8", choices=("q8", "bf16"),
                    help="q8=simulate W4_max_v2 Q8_G64 dense+lm_head; bf16=isolate pure expert trellis error")
    ap.add_argument("--model-repo", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--cache-dir", default="/tmp/harmony_v3_eval_cache")
    ap.add_argument("--out-json", default="/content/harmony_v3_out/v3_eval_report.json")
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v3_d = Path(args.v3_dir)
    mf_p = Path(args.manifest) if args.manifest else sorted(v3_d.glob("manifest_*.json"))[0]
    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    codec = mf["codec"]
    layout = mf.get("layout", "trellis32")
    fwht_bs = int(mf.get("fwht", 64))
    sign_mode = str(mf.get("sign_mode", "q4rm"))
    exp_bias = int(mf.get("scale_exp_bias", 7))
    q8_sign = sign_mode if mf.get("q8_dn_has_signs", False) else "none"
    q8_fwht = fwht_bs if mf.get("q8_dn_has_signs", False) else 64
    prof = mf["plan"]["profile"]
    print(f"=== HARMONY v3 TRUE-BF16 EVAL | {prof} ({codec}, {layout}, fwht={fwht_bs}/{sign_mode}) | dense={args.dense_mode} ===", flush=True)

    # Load eval corpus (prefer exact same eval_corpus_16x256.npz as v1/v2!)
    if os.path.exists(args.eval_corpus):
        ec = np.load(args.eval_corpus, allow_pickle=True)
        tok_all = ec["tok_all"].astype(np.int64)
        domains = [str(x) for x in ec["domains"].tolist()]
        has_engram = "ple_emb_bf16" in ec.files
        ple_cpu = torch.from_numpy((ec["ple_emb_bf16"].astype(np.uint32) << 16).view(np.float32).copy()) if has_engram else None
        engram_mode = "exact_bf16_q4e" if has_engram else "none"
    elif args.auto_wt2:
        from datasets import load_dataset
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model_repo, trust_remote_code=True)
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        ids = tok.encode("\n\n".join(x["text"] for x in ds if len(x["text"].strip()) > 60), add_special_tokens=False)
        tok_all = np.array([ids[i * 257:(i + 1) * 257] for i in range(16)], dtype=np.int64)
        domains = ["wikitext2"] * 16
        ple_cpu = None
        engram_mode = "zero_fallback_no_q4e"
        print("[WARN] Using zero-Engram WikiText-2 fallback (NOT apples-to-apples w/ v1/v2 eval_corpus_16x256.npz!).", flush=True)
    else:
        raise FileNotFoundError(f"Missing {args.eval_corpus}; upload hw_quant/calib/eval_corpus_16x256.npz or pass --auto-wt2.")

    ev_inp, ev_tgt = tok_all[:, :-1], tok_all[:, 1:]
    B, T = ev_inp.shape
    os.makedirs(args.cache_dir, exist_ok=True)
    idx_p = hf_hub_download(args.model_repo, "model.safetensors.index.json", local_dir=args.cache_dir)
    wmap: Dict[str, str] = json.load(open(idx_p))["weight_map"]
    pinned = {wmap["model.language_model.embed_tokens.weight"], wmap["lm_head.weight"],
              wmap["model.language_model.hyper_connection_mixer.hc_norm.weight"]}
    for sn in sorted(pinned):
        hf_hub_download(args.model_repo, sn, local_dir=args.cache_dir)

    with safe_open(os.path.join(args.cache_dir, wmap["model.language_model.embed_tokens.weight"]), framework="pt", device="cpu") as sf:
        ew = sf.get_tensor("model.language_model.embed_tokens.weight")
        e0 = ew[torch.from_numpy(ev_inp).long()].float()
        R_fp = e0.unsqueeze(2).repeat(1, 1, 4, 1).reshape(B, T, 8192).contiguous()
        R_q = R_fp.clone()
        del ew, e0

    def layer_keys(l: int) -> List[str]:
        p = f"model.language_model.layers.{l}."
        return sorted(
            k for k in wmap
            if k.startswith(p) and "visual." not in k and ".ple_embedding." not in k and ".indexer." not in k
        )

    def layer_shards(l: int) -> List[str]:
        return sorted({wmap[k] for k in layer_keys(l)})

    def prefetch(l: int) -> None:
        if l >= 40:
            return
        need = {
            wmap[k] for k in layer_keys(l)
            if wmap[k] not in pinned and not os.path.exists(os.path.join(stray_dir, k.replace("/", "_") + ".pt"))
        }
        for sn in sorted(need):
            if not os.path.exists(os.path.join(args.cache_dir, sn)):
                hf_hub_download(args.model_repo, sn, local_dir=args.cache_dir)

    def dq_dense(w: torch.Tensor, us: bool = False) -> torch.Tensor:
        if args.dense_mode == "bf16":
            return w
        return sim_q8_g64_rtn(w, 64, "q4rm" if us else "none", 7)

    # Try reusing exact repo colab_eval_qwen4_hvx if running locally for 100% identical norm/HC math
    stray_dir = os.path.join(args.cache_dir, "_stray")
    os.makedirs(stray_dir, exist_ok=True)
    bg = ThreadPoolExecutor(max_workers=1)
    pf = bg.submit(prefetch, 0)
    layer_cos, rtr_agree = [], []

    try:
        for l in range(40):
            tl0 = time.time()
            pf.result()
            pf = bg.submit(prefetch, l + 1)

            pfx = f"model.language_model.layers.{l}."
            sd: Dict[str, torch.Tensor] = {}
            by_s: Dict[str, List[str]] = {}
            for k in layer_keys(l):
                sp_t = os.path.join(stray_dir, k.replace("/", "_") + ".pt")
                if os.path.exists(sp_t):
                    sd[k] = torch.load(sp_t, map_location="cpu", weights_only=True)
                else:
                    by_s.setdefault(wmap[k], []).append(k)
            for sn, ks in by_s.items():
                with safe_open(os.path.join(args.cache_dir, sn), framework="pt", device="cpu") as sf:
                    for k in ks:
                        sd[k] = sf.get_tensor(k)

            # Open v3 layer pack
            l_fn = mf["layers"][str(l)]["file"]
            lp = v3_d / l_fn
            l_recs = json.loads(Path(str(lp) + ".json").read_text(encoding="utf-8"))

            def g(s: str) -> torch.Tensor:
                return sd[pfx + s].to(dev, dtype=torch.float32)

            def gn(s: str) -> torch.Tensor:
                return sd[pfx + s].to(dev, dtype=torch.float32) + 1.0

            is_qsa = (l % 4 == 3)
            with torch.no_grad():
                Rf = R_fp.to(dev)
                Rq = R_q.to(dev)
                if l == 1 and ple_cpu is not None:
                    pg = ple_cpu.to(dev)
                    pk, pv = g("ple.key_proj.weight"), g("ple.value_proj.weight")
                    pnk, pnq, pnc = gn("ple.norm_key.weight"), gn("ple.norm_query.weight"), gn("ple.norm_conv.weight")
                    pcw = g("ple.conv1d.weight")
                    Rf = ple_forward(Rf, pg, pk, pv, pnk, pnq, pnc, pcw)
                    Rq = ple_forward(Rq, pg, dq_dense(pk), dq_dense(pv), pnk, pnq, pnc, pcw)
                    del pg, pk, pv

                # Attention / GDN block
                han = gn("attn_hyper_connection.hc_norm.weight")
                had = g("attn_hyper_connection.input_mix_weight_down.weight")
                hau = g("attn_hyper_connection.input_mix_weight_up.weight")
                hai = g("attn_hyper_connection.block_inject_weight.weight")
                xaf, iaf = hc_read(Rf, han, had, hau, hai)
                xaq, iaq = hc_read(Rq, han, dq_dense(had), dq_dense(hau, True), hai)
                if is_qsa:
                    wq, wk, wv, wo = g("self_attn.q_proj.weight"), g("self_attn.k_proj.weight"), g("self_attn.v_proj.weight"), g("self_attn.o_proj.weight")
                    qn, kn = gn("self_attn.q_norm.weight"), gn("self_attn.k_norm.weight")
                    Rf = hc_write(Rf, qsa_forward(xaf, wq, wk, wv, qn, kn, wo), iaf)
                    Rq = hc_write(Rq, qsa_forward(xaq, dq_dense(wq), dq_dense(wk), dq_dense(wv), qn, kn, dq_dense(wo)), iaq)
                else:
                    wqkv, wz = g("linear_attn.in_proj_qkv.weight"), g("linear_attn.in_proj_z.weight")
                    wb, wa_w = g("linear_attn.in_proj_b.weight"), g("linear_attn.in_proj_a.weight")
                    sa = -torch.exp(g("linear_attn.A_log"))
                    dtb, cw = g("linear_attn.dt_bias"), g("linear_attn.conv1d.weight")
                    sn_w, wo = g("linear_attn.norm.weight"), g("linear_attn.out_proj.weight")  # direct gamma!
                    Rf = hc_write(Rf, gdn_forward(xaf, wqkv, wz, wb, wa_w, sa, dtb, cw, sn_w, wo), iaf)
                    Rq = hc_write(Rq, gdn_forward(xaq, dq_dense(wqkv), dq_dense(wz), wb, wa_w, sa, dtb, cw, sn_w, dq_dense(wo)), iaq)

                # MoE block (shared + routed)
                hfn = gn("mlp_hyper_connection.hc_norm.weight")
                hfd = g("mlp_hyper_connection.input_mix_weight_down.weight")
                hfu = g("mlp_hyper_connection.input_mix_weight_up.weight")
                hfi = g("mlp_hyper_connection.block_inject_weight.weight")
                xff, iff = hc_read(Rf, hfn, hfd, hfu, hfi)
                xfq, ifq = hc_read(Rq, hfn, dq_dense(hfd), dq_dense(hfu, True), hfi)
                xff_f = xff.reshape(-1, 2048)
                xfq_f = xfq.reshape(-1, 2048)

                w_sg = g("mlp.shared_expert.gate_proj.weight")
                w_su = g("mlp.shared_expert.up_proj.weight")
                w_sd = g("mlp.shared_expert.down_proj.weight")
                w_sgi = g("mlp.shared_expert_gate.weight").reshape(-1)
                ymf = torch.sigmoid(xff_f @ w_sgi).unsqueeze(-1) * F.linear(F.silu(F.linear(xff_f, w_sg)) * F.linear(xff_f, w_su), w_sd)
                ymq = torch.sigmoid(xfq_f @ w_sgi).unsqueeze(-1) * F.linear(F.silu(F.linear(xfq_f, dq_dense(w_sg))) * F.linear(xfq_f, dq_dense(w_su)), dq_dense(w_sd))

                w_rtr = g("mlp.gate.weight")
                pf_r = F.softmax(F.linear(xff_f, w_rtr), dim=-1)
                twf, tif = torch.topk(pf_r, 8, dim=-1); twf = twf / twf.sum(dim=-1, keepdim=True)
                pq_r = F.softmax(F.linear(xfq_f, w_rtr), dim=-1)
                twq, tiq = torch.topk(pq_r, 8, dim=-1); twq = twq / twq.sum(dim=-1, keepdim=True)
                # Top-8 set overlap %
                ov = sum(len(set(a) & set(b)) for a, b in zip(tif.cpu().tolist(), tiq.cpu().tolist()))
                ra = 100.0 * ov / (B * T * 8)
                rtr_agree.append(round(ra, 2))

                W_gu_cpu = sd[pfx + "mlp.experts.gate_up_proj"]
                W_dn_cpu = sd[pfx + "mlp.experts.down_proj"]
                tif_np = tif.cpu().numpy(); tiq_np = tiq.cpu().numpy()
                with open(lp, "rb") as fl:
                    for e in range(256):
                        tf_pos, sf_pos = np.where(tif_np == e)
                        if tf_pos.size > 0:
                            wgu = W_gu_cpu[e].float().to(dev)
                            wdn = W_dn_cpu[e].float().to(dev)
                            if wgu.shape == (2048, 1024): wgu = wgu.T
                            if wdn.shape == (512, 2048): wdn = wdn.T
                            ti_t = torch.from_numpy(tf_pos).to(dev)
                            gu = F.linear(xff_f[ti_t], wgu)
                            ye = F.linear(F.silu(gu[:, :512]) * gu[:, 512:], wdn) * twf[ti_t, torch.from_numpy(sf_pos).to(dev)].unsqueeze(-1)
                            ymf.index_add_(0, ti_t, ye)
                        tq_pos, sq_pos = np.where(tiq_np == e)
                        if tq_pos.size > 0:
                            r = l_recs[e]
                            gb, ub, db = int(r["gate_b"]), int(r["up_b"]), int(r["down_b"])
                            kg, kd = int(r["gu_k"]), int(r["dn_k"])
                            fl.seek(int(r["offset"]))
                            raw_e = fl.read(gb + ub + db)
                            wg_q = unpack_fnt_matrix_gpu(raw_e[:gb], 512, 2048, kg, codec, layout, exp_bias, fwht_bs, sign_mode, dev)
                            wu_q = unpack_fnt_matrix_gpu(raw_e[gb:gb + ub], 512, 2048, kg, codec, layout, exp_bias, fwht_bs, sign_mode, dev)
                            if kd == 16:
                                wd_q = unpack_q8_g64_tile32_gpu(raw_e[gb + ub:], 2048, 512, exp_bias, q8_fwht, q8_sign, dev)
                            else:
                                wd_q = unpack_fnt_matrix_gpu(raw_e[gb + ub:], 2048, 512, kd, codec, layout, exp_bias, fwht_bs, sign_mode, dev)
                            ti_t = torch.from_numpy(tq_pos).to(dev)
                            xq_e = xfq_f[ti_t]
                            ye = F.linear(F.silu(F.linear(xq_e, wg_q)) * F.linear(xq_e, wu_q), wd_q) * twq[ti_t, torch.from_numpy(sq_pos).to(dev)].unsqueeze(-1)
                            ymq.index_add_(0, ti_t, ye)

                Rf = hc_write(Rf, ymf.reshape(B, T, 2048), iff)
                Rq = hc_write(Rq, ymq.reshape(B, T, 2048), ifq)
                cs = float(F.cosine_similarity(Rf.reshape(-1, 8192), Rq.reshape(-1, 8192), dim=-1).mean().item())
                layer_cos.append(round(cs, 6))
                R_fp, R_q = Rf.cpu(), Rq.cpu()
                print(f"[L{l:02d}/39] {time.time()-tl0:5.1f}s | cos={cs:.5f} | rtr_top8={ra:.1f}%", flush=True)

            # Harvest future stray dense keys & delete consumed BF16 shards (0 re-download!)
            fut = set()
            for fl_i in range(l + 1, 40):
                fut.update(wmap[k] for k in layer_keys(fl_i) if ".experts." in k)
            for sn in layer_shards(l):
                if sn not in pinned and sn not in fut:
                    sp = os.path.join(args.cache_dir, sn)
                    if os.path.exists(sp):
                        stray_ks = [
                            k for k, s in wmap.items()
                            if s == sn and ".experts." not in k and ".ple_embedding." not in k and ".indexer." not in k
                            and re.match(r"^model\.language_model\.layers\.(\d+)\.", k)
                            and int(re.match(r"^model\.language_model\.layers\.(\d+)\.", k).group(1)) > l
                        ]
                        if stray_ks:
                            with safe_open(sp, framework="pt", device="cpu") as sf:
                                for sk in stray_ks:
                                    out_st = os.path.join(stray_dir, sk.replace("/", "_") + ".pt")
                                    if not os.path.exists(out_st):
                                        torch.save(sf.get_tensor(sk).clone(), out_st)
                        os.remove(sp)
            for k in layer_keys(l):
                sp_t = os.path.join(stray_dir, k.replace("/", "_") + ".pt")
                if os.path.exists(sp_t):
                    os.remove(sp_t)
            del sd; gc.collect(); torch.cuda.empty_cache()
    finally:
        bg.shutdown(wait=False)

    # Final output_hc + full 248,320-vocab FP32 eval
    with safe_open(os.path.join(args.cache_dir, wmap["model.language_model.hyper_connection_mixer.hc_norm.weight"]), framework="pt", device="cpu") as sf:
        on = sf.get_tensor("model.language_model.hyper_connection_mixer.hc_norm.weight").to(dev, dtype=torch.float32) + 1.0
        od = sf.get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight").to(dev, dtype=torch.float32)
        ou = sf.get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight").to(dev, dtype=torch.float32)
    with safe_open(os.path.join(args.cache_dir, wmap["lm_head.weight"]), framework="pt", device="cpu") as sf:
        W_lm = sf.get_tensor("lm_head.weight").float()

    with torch.no_grad():
        xff, _ = hc_read(R_fp.to(dev), on, od, ou)
        xfq, _ = hc_read(R_q.to(dev), on, dq_dense(od), dq_dense(ou, True))
        xff_c = xff.reshape(-1, 2048); xfq_c = xfq.reshape(-1, 2048)
        Wg = W_lm.to(dev)
        lr = torch.cat([F.linear(xff_c[i:i + 256], Wg).cpu() for i in range(0, B * T, 256)], dim=0)
        W_lm_q = Wg if args.dense_mode == "bf16" else sim_q8_g64_rtn(Wg, 64, "none", 7)
        lq = torch.cat([F.linear(xfq_c[i:i + 256], W_lm_q).cpu() for i in range(0, B * T, 256)], dim=0)
        del Wg, W_lm_q

        tgt = torch.from_numpy(ev_tgt.reshape(-1)).long()
        overall = compute_metrics(lr, lq, tgt)
        by_dom = {}
        for dm in sorted(set(domains)):
            ix = [i for i, d in enumerate(domains) if d == dm]
            by_dom[dm] = compute_metrics(
                lr.reshape(B, T, -1)[ix].reshape(-1, 248320),
                lq.reshape(B, T, -1)[ix].reshape(-1, 248320),
                torch.from_numpy(ev_tgt[ix].reshape(-1)).long(),
            )
        rt1 = torch.argmax(lr.reshape(B, T, -1), dim=-1)
        qt1 = torch.argmax(lq.reshape(B, T, -1), dim=-1)
        r_loops = sum(int(detect_rep_loop(rt1[i].tolist())) for i in range(B))
        q_loops_raw = sum(int(detect_rep_loop(qt1[i].tolist())) for i in range(B))
        q_loops = max(0, q_loops_raw - r_loops)
        pass_adj = (overall["kld_mean"] <= GATE_MAX_MEAN_KLD and overall["sure_flip_pct"] <= GATE_MAX_SURE_FLIP_PCT and q_loops == 0)

    rep = {
        "version": "Harmony-Quant-v3",
        "profile": prof, "codec": codec, "layout": layout, "fwht": fwht_bs, "sign_mode": sign_mode,
        "dense_mode": args.dense_mode, "engram_mode": engram_mode,
        "reference_kld": {"W4_max_v1": 0.067744, "W4_max_v2": 0.064858, "A_iq_v1": 0.159937, "A_iq_v2": 0.141002},
        "overall": overall, "by_domain": by_dom,
        "bf16_ref_repetition_loops": r_loops, "quant_repetition_loops_raw": q_loops_raw,
        "quant_induced_loops": q_loops, "PASS_baseline_adjusted": pass_adj,
        "layer_cosine": layer_cos, "router_top8_agree_pct": rtr_agree,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\n=== V3 EVAL [{prof} | {codec} | dense={args.dense_mode} | engram={engram_mode}] ===")
    print(f"  PPL {overall['ppl_bf16']:.4f} -> {overall['ppl_q']:.4f} ({overall['ln_ppl_ratio']*100:+.2f}%) | "
          f"KLD={overall['kld_mean']:.5f} (med={overall['kld_median']:.5f} p99={overall['kld_p99']:.4f}) | "
          f"top1={overall['top1_agree_pct']:.2f}% top5={overall['top5_contain_pct']:.2f}% | "
          f"sure={overall['sure_flip_pct']:.2f}% ({overall['sure_flips']}/{overall['sure_tokens']}) | "
          f"q_loops={q_loops} | {'PASS' if pass_adj else 'FAIL'}")
    print(f"  vs W4_max_v2 (0.06486): {overall['kld_mean']-0.064858:+.5f} | vs A_iq_v2 (0.14100): {overall['kld_mean']-0.141002:+.5f}")
    for dm, dv in sorted(by_dom.items()):
        print(f"    {dm:13s}: KLD={dv['kld_mean']:.5f} top1={dv['top1_agree_pct']:.2f}% sure={dv['sure_flips']}/{dv['sure_tokens']}")
    print(f"  Saved {args.out_json} in {rep['elapsed_sec']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
