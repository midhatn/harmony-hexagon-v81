#!/usr/bin/env python3
"""
colab_eval_qwen4_hvx.py (v1.0) — Real-Data BF16 vs Q4-RM11-HVX Quality & Spec-Decode Gate
for Google Colab A100 HIGHMEM (80 GB VRAM, ~167 GB RAM; also streams on 40 GB VRAM).

Implements the exact Qwen4-35B-A3B forward pass (docs/QWEN4_MATH_SPEC.md, zero synthetic perf claims):
  - Layer-1 20.48B BF16 PLE / Engram (exact 64-bit hash, EOS=248044 reset, dilated d=3 k=4 conv1d,
    signed-sqrt gate; supports --engram-mode stream|q4e|skip)
  - 4-stream GatedResidual Hyper-Connections (silu(down/4), mean, 2*sigmoid(inject/4))
  - 30 Gated DeltaNet layers (sigmoid(z) gate, L2 Q/K norm, 1/sqrt(128) o scale, grouped vs tiled check)
  - 10 QSA Sparse Attention layers (interleaved [16,2,256] Q|gate, partial NeoX RoPE-64 theta=10M,
    ReLU block-4 indexer + +1e9 tail dead-key)
  - 256 routed top-8 SwiGLU MoE + gated shared expert
  - Final output_hc_* (no output_norm!) -> untied 248,320 lm_head
  - DFlash2 block-input taps [20, 24, 28, 32, 36] + 2-sided dynamic conv2 + CandidateSelector top-16

Real-Data Metrics & Hard Gates (eval_report.json):
  1. Perplexity (PPL) & ln(PPL_q / PPL_bf16) overall + per-domain (WikiText-2, Code, Math, Multiling)
  2. Full-vocab (248,320) FP32 KL(P_bf16 || P_q): mean, median, p95, p99, max (GATE: mean <= 0.12)
  3. Top-1 agreement %, Top-5 containment %, Sure-word flip % (p_bf16 >= 0.90; GATE: <= 2.0%)
  4. Real-hidden-state 1-bit FWHT-64 lm_head shortlist recall@1 & recall@16 (K=256..4096)
  5. Isolated lm_head KL ablation (Q8 vs W6 vs W4 on identical BF16 final hidden states)
  6. DFlash2 dflash2_hvx_w4q8.q4d vs exact BF16 logit cosine & greedy block acceptance length (AL)
  7. Optional greedy rollout coherence & repetition-loop check (--check-loops, exact chat template)

Self-contained (uses sibling colab_quantize_qwen4_hvx.py for TILE32 dequant / FWHT-64).
Usage:
  python colab_eval_qwen4_hvx.py --selftest
  python colab_eval_qwen4_hvx.py --q4-dir /content/q4_out --profiles B_safe,B_turbo,A_cons \\
      --sidecar-lm-w4 /content/q4_out/sidecar_lm_head_w4.q4sc \\
      --dflash2-q4d /content/q4_out/dflash2_hvx_w4q8.q4d \\
      --seq-len 256 --n-seqs 8 --engram-mode stream --out /content/q4_out/eval_report.json

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import struct
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import colab_quantize_qwen4_hvx as cq

# =============================================================================
# Hard Real-Data Quality Gates (#23 5-Pillar Law #4 & #5)
# =============================================================================
GATE_MAX_MEAN_KLD       = 0.12
GATE_MAX_SURE_FLIP_PCT  = 2.0
GATE_MIN_SHORTLIST_R1   = 0.990   # top-1024 recall@1 on real BF16 final hidden states
GATE_MIN_DF2_AL_RATIO   = 0.95    # HVX DFlash2 AL / BF16 DFlash2 AL

# Bundled real multi-domain held-out evaluation passages (zero synthetic noise!)
BUILTIN_DOMAINS: Dict[str, List[str]] = {
    "code": [
        (
            "/* Lock-free single-producer single-consumer ring buffer in ISO C11 */\n"
            "#include <stdatomic.h>\n#include <stdint.h>\n#include <stdbool.h>\n\n"
            "typedef struct { uint32_t mask; _Atomic uint32_t head; _Atomic uint32_t tail; uint64_t *buf; } spsc_t;\n\n"
            "static inline bool spsc_push(spsc_t *q, uint64_t val) {\n"
            "    uint32_t h = atomic_load_explicit(&q->head, memory_order_relaxed);\n"
            "    uint32_t t = atomic_load_explicit(&q->tail, memory_order_acquire);\n"
            "    if ((h - t) > q->mask) return false;\n"
            "    q->buf[h & q->mask] = val;\n"
            "    atomic_store_explicit(&q->head, h + 1u, memory_order_release);\n"
            "    return true;\n"
            "}\n\n"
            "static inline bool spsc_pop(spsc_t *q, uint64_t *out) {\n"
            "    uint32_t t = atomic_load_explicit(&q->tail, memory_order_relaxed);\n"
            "    uint32_t h = atomic_load_explicit(&q->head, memory_order_acquire);\n"
            "    if (h == t) return false;\n"
            "    *out = q->buf[t & q->mask];\n"
            "    atomic_store_explicit(&q->tail, t + 1u, memory_order_release);\n"
            "    return true;\n"
            "}\n"
            "// Compute IEEE-754 half-precision round-to-nearest-even without flush-to-zero:\n"
            "def cholesky_solve(L, b):\n"
            "    import numpy as np\n"
            "    n = L.shape[0]\n"
            "    y = np.zeros(n, dtype=np.float64)\n"
            "    for i in range(n):\n"
            "        y[i] = (b[i] - np.dot(L[i, :i], y[:i])) / L[i, i]\n"
            "    x = np.zeros(n, dtype=np.float64)\n"
            "    for i in range(n - 1, -1, -1):\n"
            "        x[i] = (y[i] - np.dot(L[i + 1:, i], x[i + 1:])) / L[i, i]\n"
            "    return x\n"
        ),
        (
            "from collections import defaultdict\nimport heapq\n\n"
            "def dijkstra(edges, src, dst):\n"
            "    adj = defaultdict(list)\n"
            "    for u, v, w in edges:\n"
            "        if w < 0:\n"
            "            raise ValueError('negative weight edge not supported')\n"
            "        adj[u].append((v, w))\n"
            "    dist = {src: 0.0}\n"
            "    pq = [(0.0, src)]\n"
            "    while pq:\n"
            "        d, u = heapq.heappop(pq)\n"
            "        if d > dist.get(u, float('inf')):\n"
            "            continue\n"
            "        if u == dst:\n"
            "            return d\n"
            "        for v, w in adj[u]:\n"
            "            nd = d + w\n"
            "            if nd < dist.get(v, float('inf')):\n"
            "                dist[v] = nd\n"
            "                heapq.heappush(pq, (nd, v))\n"
            "    return float('inf')\n\n"
            "def tarjan_scc(n, adj):\n"
            "    idx, low, on_st, st, sccs = [-1]*n, [0]*n, [False]*n, [], []\n"
            "    cur = 0\n"
            "    for s in range(n):\n"
            "        if idx[s] != -1: continue\n"
            "        call = [(s, 0)]\n"
            "        idx[s] = low[s] = cur; cur += 1\n"
            "        st.append(s); on_st[s] = True\n"
            "        while call:\n"
            "            u, k = call[-1]\n"
            "            if k < len(adj[u]):\n"
            "                call[-1] = (u, k + 1)\n"
            "                v = adj[u][k]\n"
            "                if idx[v] == -1:\n"
            "                    idx[v] = low[v] = cur; cur += 1\n"
            "                    st.append(v); on_st[v] = True\n"
            "                    call.append((v, 0))\n"
            "                elif on_st[v]:\n"
            "                    low[u] = min(low[u], idx[v])\n"
            "            else:\n"
            "                call.pop()\n"
            "                if call: low[call[-1][0]] = min(low[call[-1][0]], low[u])\n"
            "                if low[u] == idx[u]:\n"
            "                    comp = []\n"
            "                    while True:\n"
            "                        w = st.pop(); on_st[w] = False; comp.append(w)\n"
            "                        if w == u: break\n"
            "                    sccs.append(comp)\n"
            "    return sccs\n"
        ),
    ],
    "math": [
        (
            "Problem: Let p be an odd prime and let a be an integer not divisible by p. "
            "By Fermat's Little Theorem, a^(p-1) = 1 (mod p). Prove that the number of "
            "solutions to x^2 + y^2 = 1 (mod p) equals p - (-1)^((p-1)/2).\n"
            "Solution: Parametrize the unit circle using rational slopes through (-1, 0). "
            "For any t in F_p, the line y = t(x + 1) intersects x^2 + y^2 = 1 at x = (1 - t^2)/(1 + t^2) "
            "and y = 2t/(1 + t^2), provided 1 + t^2 != 0 (mod p). Every point on the circle except (-1, 0) "
            "corresponds uniquely to the slope t = y / (x + 1). If p = 3 (mod 4), then -1 is a quadratic "
            "non-residue mod p, so 1 + t^2 never vanishes; all p values of t give valid points, plus (-1, 0), "
            "yielding p + 1 solutions. If p = 1 (mod 4), then -1 has two distinct square roots +/- i in F_p, "
            "leaving p - 2 valid slopes, plus (-1, 0), giving p - 1 solutions. Combining both cases with "
            "the Legendre symbol (-1/p) = (-1)^((p-1)/2), the total count is exactly p - (-1)^((p-1)/2).\n\n"
            "Problem: Evaluate the definite integral I = integral from 0 to pi/2 of ln(sin(x)) dx.\n"
            "Solution: Substitute u = pi/2 - x to get I = integral ln(cos(x)) dx. Adding both gives "
            "2I = integral ln(sin(x)cos(x)) dx = integral ln(sin(2x)/2) dx = (1/2) integral_0^pi ln(sin(v)) dv - (pi/2) ln(2). "
            "By symmetry of sin(v) around pi/2, the first term equals I, hence 2I = I - (pi/2) ln(2), so I = -(pi/2) ln(2).\n"
        ),
        (
            "A train leaves Station A at 08:15 traveling east at 84 km/h. Another train leaves Station B, "
            "located 462 km east of Station A, at 09:00 traveling west at 96 km/h. At what exact time do they meet, "
            "and how far are they from Station A?\n"
            "Step 1: During the 45 minutes (0.75 hours) from 08:15 to 09:00, the eastbound train covers "
            "84 * 0.75 = 63 km. Remaining separation at 09:00 is 462 - 63 = 399 km.\n"
            "Step 2: Combined closing speed is 84 + 96 = 180 km/h. Time to meet after 09:00 is "
            "399 / 180 = 133 / 60 hours = 2 hours and 13 minutes, so they meet at 11:13.\n"
            "Step 3: Distance from Station A is 63 + 84 * (133/60) = 63 + 186.2 = 249.2 km. "
            "Check from Station B: 96 * (133/60) = 212.8 km, and 249.2 + 212.8 = 462.0 km.\n\n"
            "Theorem (Sylvester Hadamard orthogonality): Define H_1 = [1] and H_{2n} = [[H_n, H_n], [H_n, -H_n]]. "
            "By induction, H_B^T H_B = B * I_B. For B = 64, sqrt(64) = 8 = 2^3, so scaling by 1/8 = 0.125 is exact "
            "in IEEE-754 floating point arithmetic with zero mantissa rounding error. For any diagonal sign matrix D "
            "with entries in {-1, +1}, (D H_B / 8)^T (D H_B / 8) = I_64, preserving Euclidean inner products exactly.\n"
        ),
    ],
    "multilingual": [
        (
            "La mécanique quantique décrit le comportement de la matière et de la lumière à l'échelle atomique "
            "et subatomique. En 1926, Erwin Schrödinger formula l'équation d'onde fondamentale permettant de "
            "calculer l'évolution temporelle d'un système quantique isolé.\n"
            "Die Allgemeine Relativitätstheorie von Albert Einstein beschreibt die Gravitation als geometrische "
            "Eigenschaft der gekrümmten vierdimensionalen Raumzeit.\n"
            "تُعدّ خوارزمية تحويل والـش-هادامارد السريع أداة رياضية فعّالة في معالجة الإشارات وضغط الأوزان "
            "في الشبكات العصبية العميقة، لأنها تعتمد فقط على عمليتي الجمع والطرح دون ضرب.\n"
            "高速ウォルシュ・アダマール変換は、乗算を用いずに加算と減算のみで直交変換を実現するため、"
            "モバイル向けDSPやNPUにおける低ビット量子化の外れ値抑制に非常に有効である。\n"
            "混合专家模型（MoE）通过在每个词元推理时仅激活少数专家子网络，在保持大容量知识的同时显著降低计算量。"
            "结合高效缓存策略与硬件原生位平面格式，可以在移动设备内存限制下实现流畅的本地推理。\n"
            "En ingeniería de compiladores, la planificación de instrucciones VLIW agrupa operaciones independientes "
            "en paquetes paralelos para maximizar el aprovechamiento de las unidades funcionales sin hardware dinámico.\n"
        ),
    ],
    "general": [
        (
            "The history of low-power digital signal processors illustrates a recurring trade-off between "
            "programmability and memory bandwidth efficiency. Unlike desktop graphics processors equipped with "
            "high-bandwidth stacked memory exceeding several terabytes per second, smartphone system-on-chip "
            "packages rely on unified LPDDR5X channels shared simultaneously across CPU clusters, display "
            "pipelines, neural accelerators, and camera image processors. Consequently, single-batch autoregressive "
            "decoding of large mixture-of-experts language models is tightly constrained by two ceilings: physical "
            "memory transfer bandwidth and the vector unpack instruction issue rate required to transform compact "
            "quantized weights into multiply-accumulate operands. Eliminating table-lookup gather stalls inside "
            "the inner loop shifts execution directly back onto the flat memory-bandwidth roofline, allowing "
            "smaller bit widths to translate linearly into higher sustained token generation speed.\n"
            "In addition, modern flash storage such as UFS 4.1 provides sequential and queued random read throughput "
            "above three gigabytes per second under direct I/O. When paired with an asymmetric multi-tier expert "
            "cache ranked by real routing frequencies, cold experts accessed rarely during generation can reside "
            "on flash storage while hot high-sensitivity experts remain pinned in fast memory.\n"
        ),
    ],
}


# =============================================================================
# Exact Qwen4-35B-A3B Math Operators (docs/QWEN4_MATH_SPEC.md)
# =============================================================================

def rms_norm(x: torch.Tensor, gamma: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xf * inv * gamma.float()


def grouped_rms_norm(x: torch.Tensor, gamma: torch.Tensor, hc: int = 4, d: int = 2048, eps: float = 1e-6) -> torch.Tensor:
    # x: [..., hc * d], gamma: [hc * d]
    orig = x.shape
    xg = x.float().reshape(*orig[:-1], hc, d)
    gg = gamma.float().reshape(hc, d)
    inv = torch.rsqrt(xg.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xg * inv * gg).reshape(orig)


def l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).sum(dim=-1, keepdim=True) + eps)


def rope_neox_partial(x: torch.Tensor, pos: torch.Tensor, n_rot: int, theta: float = 10000000.0) -> torch.Tensor:
    """x: [B, T, H, D], pos: [T] int64. Full 1M-ctx safe float64 modular reduction before cos/sin (#41)."""
    half = n_rot // 2
    p = torch.arange(half, dtype=torch.float64, device=x.device)
    inv_freq = theta ** (-2.0 * p / float(n_rot))
    ang = torch.remainder(pos.to(torch.float64).unsqueeze(1) * inv_freq.unsqueeze(0), 2.0 * math.pi)
    c = torch.cos(ang).float().view(1, -1, 1, half)
    s = torch.sin(ang).float().view(1, -1, 1, half)
    a = x[..., :half].float()
    b = x[..., half:n_rot].float()
    y0 = a * c - b * s
    y1 = a * s + b * c
    if n_rot < x.shape[-1]:
        return torch.cat([y0, y1, x[..., n_rot:].float()], dim=-1)
    return torch.cat([y0, y1], dim=-1)


def compute_ple_row_ids(toks_2d: np.ndarray) -> np.ndarray:
    """Exact 64-bit Qwen4 PLE/Engram n-gram hash (EOS=248044 resets; 248046 does NOT).
    toks_2d: int64[B, T] -> uint32[B, T, 16]."""
    B, T = toks_2d.shape
    out = np.empty((B, T, 16), dtype=np.uint32)
    m0, m1, m2 = cq.PLE_MULTIPLIERS[0], cq.PLE_MULTIPLIERS[1], cq.PLE_MULTIPLIERS[2]
    voc = cq.PLE_HEAD_VOCAB
    off = cq.PLE_HEAD_OFFSETS
    EOS = 248044
    for b in range(B):
        hist = [EOS, EOS] + [int(v) for v in toks_2d[b]]
        for i in range(T):
            p = i + 2
            sh0 = hist[p]
            sh1 = EOS if hist[p - 1] == EOS else hist[p - 1]
            sh2 = EOS if (hist[p - 1] == EOS or hist[p - 2] == EOS) else hist[p - 2]
            mix2 = (sh0 * m0) ^ (sh1 * m1)
            mix3 = mix2 ^ (sh2 * m2)
            for hh in range(8):
                out[b, i, hh] = (mix2 % voc[hh]) + off[hh]
                out[b, i, 8 + hh] = (mix3 % voc[8 + hh]) + off[8 + hh]
    return out


def fetch_ple_embeddings(
    row_ids: np.ndarray,
    mode: str,
    *,
    model_repo: str = "Qwen/Qwen4-35B-A3B",
    weight_map: Optional[Dict[str, str]] = None,
    cache_dir: str = "/tmp/q4_hf_cache",
    q4e_path: Optional[str] = None,
    keep_shards: bool = False,
) -> torch.Tensor:
    """Returns float32[B, T, 2048] concatenated 16x128 Engram embeddings."""
    B, T, _ = row_ids.shape
    if mode == "skip":
        print("  [PLE WARNING] --engram-mode skip: Layer-1 Engram embeddings zeroed (diagnostic only!)")
        return torch.zeros((B, T, 2048), dtype=torch.float32)

    uniq, inv = np.unique(row_ids.reshape(-1), return_inverse=True)
    emb_uniq = np.zeros((len(uniq), 128), dtype=np.uint16)

    if mode == "q4e":
        assert q4e_path and os.path.exists(q4e_path), f"Missing --q4e {q4e_path}"
        with open(q4e_path, "rb") as f:
            hdr = f.read(4096)
            data_off = struct.unpack_from("<Q", hdr, 32)[0]
            for i, rid in enumerate(uniq):
                f.seek(data_off + int(rid) * 256)
                emb_uniq[i] = np.frombuffer(f.read(256), dtype=np.uint16)
    elif mode == "stream":
        from huggingface_hub import hf_hub_download
        from safetensors.torch import safe_open
        assert weight_map is not None
        ekeys = [k for k in weight_map if "ngram_embedding.shard_" in k]
        ekeys.sort(key=lambda s: int(re.search(r"shard_(\d+)\.", s).group(1)))
        by_file: Dict[str, List[str]] = {}
        for k in ekeys:
            by_file.setdefault(weight_map[k], []).append(k)
        # Process files in shard-index order so prefix sum matches global row_id
        ordered_files = sorted(
            by_file.keys(),
            key=lambda fn: min(int(re.search(r"shard_(\d+)\.", k).group(1)) for k in by_file[fn]),
        )
        t0 = time.time()
        row_cursor = 0
        hits = 0
        for fn in ordered_files:
            sp = hf_hub_download(model_repo, fn, local_dir=cache_dir)
            with safe_open(sp, framework="pt", device="cpu") as sf:
                for k in sorted(by_file[fn], key=lambda s: int(re.search(r"shard_(\d+)\.", s).group(1))):
                    sl = sf.get_slice(k)
                    nrows_k = sl.get_shape()[0]
                    lo = int(np.searchsorted(uniq, row_cursor, side="left"))
                    hi = int(np.searchsorted(uniq, row_cursor + nrows_k, side="left"))
                    if hi > lo:
                        t_sh = sf.get_tensor(k).view(torch.uint16).numpy()
                        local_idx = uniq[lo:hi] - row_cursor
                        emb_uniq[lo:hi] = t_sh[local_idx]
                        hits += (hi - lo)
                        del t_sh
                    row_cursor += nrows_k
            if not keep_shards and fn != "model-00011-of-00033.safetensors" and os.path.exists(sp):
                os.remove(sp)
        print(f"  [PLE] Streamed {hits}/{len(uniq)} unique BF16 Engram rows (total_rows={row_cursor:,}) in {time.time()-t0:.1f}s")
    else:
        raise ValueError(f"Unknown engram mode: {mode}")

    # BF16 uint16 -> float32
    f32_uniq = (emb_uniq.astype(np.uint32) << 16).view(np.float32)
    return torch.from_numpy(f32_uniq[inv].reshape(B, T, 16 * 128).copy())


def ple_block_forward(
    R: torch.Tensor, emb: torch.Tensor,
    w_key: torch.Tensor, w_val: torch.Tensor,
    n_key: torch.Tensor, n_qry: torch.Tensor, n_conv: torch.Tensor,
    conv_w: torch.Tensor,
) -> torch.Tensor:
    """R: [B, T, 8192], emb: [B, T, 2048], conv_w: [8192, 4] (k=0 oldest, k=3 current)."""
    B, T, _ = R.shape
    k_raw = F.linear(emb.float(), w_key.float())     # [B, T, 8192]
    val = F.linear(emb.float(), w_val.float())       # [B, T, 2048]
    key = grouped_rms_norm(k_raw, n_key, 4, 2048).reshape(B, T, 4, 2048)
    qry = grouped_rms_norm(R, n_qry, 4, 2048).reshape(B, T, 4, 2048)
    s = (key * qry).sum(dim=-1) / math.sqrt(2048.0)  # [B, T, 4]
    gate = torch.sigmoid(torch.sign(s) * torch.sqrt(torch.clamp(s.abs(), min=1e-6)))
    gated = (val.unsqueeze(2) * gate.unsqueeze(-1)).reshape(B, T, 8192)
    normd = grouped_rms_norm(gated, n_conv, 4, 2048)  # [B, T, 8192]
    # Causal dilated depthwise conv1d (kernel=4, dilation=3, left pad = 9)
    x_c = F.pad(normd.transpose(1, 2), (9, 0))       # [B, 8192, T+9]
    w_c = conv_w.float().unsqueeze(1)                # [8192, 1, 4]
    conv_out = F.silu(F.conv1d(x_c, w_c, dilation=3, groups=8192)).transpose(1, 2)
    return R.float() + gated + conv_out


def hc_read(
    R: torch.Tensor, w_norm: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor,
    w_inject: Optional[torch.Tensor] = None, hc: int = 4, d: int = 2048
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    B, T, _ = R.shape
    hn = grouped_rms_norm(R, w_norm, hc, d)
    lo = F.silu(F.linear(hn, w_down.float()) * (1.0 / hc))
    u = F.linear(lo, w_up.float()).reshape(B, T, hc, d)
    mixed = (torch.sigmoid(u) * hn.reshape(B, T, hc, d)).mean(dim=2)
    inj = F.linear(hn, w_inject.float()) if w_inject is not None else None
    return mixed, inj


def hc_write(R: torch.Tensor, block_out: torch.Tensor, inj: torch.Tensor, hc: int = 4, d: int = 2048) -> torch.Tensor:
    B, T, _ = R.shape
    g = 2.0 * torch.sigmoid(inj.float() * (1.0 / hc))  # [B, T, hc]
    return (R.float().reshape(B, T, hc, d) + block_out.float().unsqueeze(2) * g.unsqueeze(-1)).reshape(B, T, hc * d)


def gdn_forward(
    x: torch.Tensor,
    w_qkv: torch.Tensor, w_z: torch.Tensor, w_b: torch.Tensor, w_a: torch.Tensor,
    ssm_a: torch.Tensor, dt_bias: torch.Tensor, conv_w: torch.Tensor, ssm_norm: torch.Tensor,
    w_out: torch.Tensor, *, grouped_vheads: bool = False,
    hk: int = 16, hv: int = 32, hd: int = 128
) -> torch.Tensor:
    """Exact Gated DeltaNet forward (sigmoid(z) gate, L2 Q/K norm, 1/sqrt(hd) o scale)."""
    B, T, _ = x.shape
    xf = x.float()
    qkv = F.linear(xf, w_qkv.float())
    z = F.linear(xf, w_z.float()).reshape(B, T, hv, hd)
    beta = torch.sigmoid(F.linear(xf, w_b.float()))                                 # [B, T, hv]
    alpha = F.linear(xf, w_a.float())
    gate = ssm_a.float().view(1, 1, hv) * F.softplus(alpha + dt_bias.float().view(1, 1, hv))
    g = torch.exp(gate)                                                             # [B, T, hv]
    c_dim = (2 * hk + hv) * hd
    x_c = F.pad(qkv.transpose(1, 2), (3, 0))
    h = F.silu(F.conv1d(x_c, conv_w.float().unsqueeze(1), groups=c_dim)).transpose(1, 2)
    q_dim = hk * hd
    q = l2_norm(h[..., :q_dim].reshape(B, T, hk, hd))
    k = l2_norm(h[..., q_dim:2 * q_dim].reshape(B, T, hk, hd))
    v = h[..., 2 * q_dim:].reshape(B, T, hv, hd)
    if grouped_vheads:
        q_exp = q.repeat_interleave(hv // hk, dim=2)  # vh // 2
        k_exp = k.repeat_interleave(hv // hk, dim=2)
    else:
        q_exp = q.repeat(1, 1, hv // hk, 1)           # vh % 16 (tiled GGUF default!)
        k_exp = k.repeat(1, 1, hv // hk, 1)
    S = torch.zeros((B, hv, hd, hd), dtype=torch.float32, device=x.device)
    o = torch.empty((B, T, hv, hd), dtype=torch.float32, device=x.device)
    inv_sqrt_hd = 1.0 / math.sqrt(float(hd))
    for t in range(T):
        kt = k_exp[:, t]       # [B, hv, hd]
        qt = q_exp[:, t]
        vt = v[:, t]
        gt = g[:, t].unsqueeze(-1)       # [B, hv, 1]
        bt = beta[:, t].unsqueeze(-1)
        kv = torch.einsum("bhrc,bhr->bhc", S, kt)
        delta = (vt - gt * kv) * bt
        S = S * gt.unsqueeze(-1) + torch.einsum("bhr,bhc->bhrc", kt, delta)
        o[:, t] = torch.einsum("bhrc,bhr->bhc", S, qt) * inv_sqrt_hd
    # RMSNormGated with sigmoid(z)!
    inv_rms = torch.rsqrt(o.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    yn = (o * inv_rms * ssm_norm.float().view(1, 1, 1, hd) * torch.sigmoid(z)).reshape(B, T, hv * hd)
    return F.linear(yn, w_out.float())


def qsa_forward(
    x: torch.Tensor,
    w_q: torch.Tensor, w_k: torch.Tensor, w_v: torch.Tensor,
    qn: torch.Tensor, kn: torch.Tensor, w_o: torch.Tensor,
    *, nh: int = 16, nkv: int = 2, hd: int = 256, n_rot: int = 64,
    v_mean_out: Optional[List[torch.Tensor]] = None,
) -> torch.Tensor:
    """Exact QSA attention (for T <= 2048 indexer selects ALL causal tokens — exact!)."""
    B, T, _ = x.shape
    assert T <= 2048, "For T > 2048 sparse indexer selection is needed"
    xf = x.float()
    qf = F.linear(xf, w_q.float()).reshape(B, T, nh, 2, hd)
    q_raw, q_gate = qf[:, :, :, 0, :], qf[:, :, :, 1, :]
    k_raw = F.linear(xf, w_k.float()).reshape(B, T, nkv, hd)
    v = F.linear(xf, w_v.float()).reshape(B, T, nkv, hd)
    if v_mean_out is not None:
        v_mean_out.append(v.reshape(B * T, nkv * hd).mean(dim=0).detach().cpu())
    pos = torch.arange(T, device=x.device, dtype=torch.int64)
    q = rope_neox_partial(rms_norm(q_raw, qn), pos, n_rot)
    k = rope_neox_partial(rms_norm(k_raw, kn), pos, n_rot)
    k_exp = k.repeat_interleave(nh // nkv, dim=2)
    v_exp = v.repeat_interleave(nh // nkv, dim=2)
    # [B, nh, T, hd]
    attn = F.scaled_dot_product_attention(
        q.transpose(1, 2), k_exp.transpose(1, 2), v_exp.transpose(1, 2),
        is_causal=True, scale=1.0 / math.sqrt(float(hd)),
    ).transpose(1, 2)
    gated = (attn * torch.sigmoid(q_gate)).reshape(B, T, nh * hd)
    return F.linear(gated, w_o.float())


def moe_forward_bf16(
    x: torch.Tensor,
    w_router: torch.Tensor, w_sh_gate_inp: torch.Tensor,
    w_sh_g: torch.Tensor, w_sh_u: torch.Tensor, w_sh_d: torch.Tensor,
    W_gu_all: torch.Tensor, W_dn_all: torch.Tensor, top_k: int = 8
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """x: [B, T, D]. Computes shared + active routed experts only (streaming W_gu/dn from CPU!)."""
    orig = x.shape
    xf = x.float().reshape(-1, orig[-1])  # [M, D]
    r_logits = F.linear(xf, w_router.float())
    r_probs = torch.softmax(r_logits, dim=-1)
    tw, ti = torch.topk(r_probs, k=top_k, dim=-1, sorted=True)
    tw = tw / torch.clamp(tw.sum(dim=-1, keepdim=True), min=2.0 ** -14)

    sg = torch.sigmoid(xf @ w_sh_gate_inp.float().reshape(-1)).unsqueeze(-1)
    y = sg * F.linear(F.silu(F.linear(xf, w_sh_g.float())) * F.linear(xf, w_sh_u.float()), w_sh_d.float())

    ti_cpu = ti.cpu().numpy()
    active = np.unique(ti_cpu)
    for e in active:
        tok_idx, slot_idx = np.where(ti_cpu == e)
        t_idx = torch.from_numpy(tok_idx).to(x.device, dtype=torch.long)
        w_e = tw[t_idx, torch.from_numpy(slot_idx).to(x.device, dtype=torch.long)].unsqueeze(-1)
        xe = xf[t_idx]
        wgu = W_gu_all[e].to(x.device, dtype=torch.float32)
        if wgu.shape[0] == orig[-1]:
            wgu = wgu.T
        inter = wgu.shape[0] // 2
        act = F.silu(F.linear(xe, wgu[:inter])) * F.linear(xe, wgu[inter:])
        wd = W_dn_all[e].to(x.device, dtype=torch.float32)
        if wd.shape[0] == inter:
            wd = wd.T
        ye = F.linear(act, wd)
        y.index_add_(0, t_idx, ye * w_e)
    return y.reshape(orig), ti, tw


def moe_forward_q4exp(
    x: torch.Tensor,
    w_router: torch.Tensor, w_sh_gate_inp: torch.Tensor,
    w_sh_g: torch.Tensor, w_sh_u: torch.Tensor, w_sh_d: torch.Tensor,
    exp_fp, exp_meta: List[dict], top_k: int = 8
) -> torch.Tensor:
    """Exact unpacked Q4-RM11-HVX (TILE32 + FWHT-64 + bias=+7) MoE forward over active experts only!"""
    orig = x.shape
    xf = x.float().reshape(-1, orig[-1])
    r_probs = torch.softmax(F.linear(xf, w_router.float()), dim=-1)
    tw, ti = torch.topk(r_probs, k=top_k, dim=-1, sorted=True)
    tw = tw / torch.clamp(tw.sum(dim=-1, keepdim=True), min=2.0 ** -14)

    sg = torch.sigmoid(xf @ w_sh_gate_inp.float().reshape(-1)).unsqueeze(-1)
    y = sg * F.linear(F.silu(F.linear(xf, w_sh_g.float())) * F.linear(xf, w_sh_u.float()), w_sh_d.float())

    # Apply FWHT-64 once to input x for all routed gate/up matmuls!
    xf_rot = cq.apply_fwht(xf, 64, False)
    ti_cpu = ti.cpu().numpy()
    for e in np.unique(ti_cpu):
        em = exp_meta[int(e)]
        exp_fp.seek(int(em["offset"]))
        blob = exp_fp.read(int(em["total"]))
        gb, ub, db = int(em["gate_b"]), int(em["up_b"]), int(em["down_b"])
        fg, fd = em["gu_fmt"], em["dn_fmt"]
        wg = torch.from_numpy(cq.dequant_matrix_py(fg, blob[:gb], 512, 2048, exp_bias=cq.CANONICAL_EXP_BIAS)).to(x.device)
        wu = torch.from_numpy(cq.dequant_matrix_py(fg, blob[gb:gb + ub], 512, 2048, exp_bias=cq.CANONICAL_EXP_BIAS)).to(x.device)
        wd = torch.from_numpy(cq.dequant_matrix_py(fd, blob[gb + ub:gb + ub + db], 2048, 512, exp_bias=cq.CANONICAL_EXP_BIAS)).to(x.device)
        tok_idx, slot_idx = np.where(ti_cpu == e)
        t_idx = torch.from_numpy(tok_idx).to(x.device, dtype=torch.long)
        w_e = tw[t_idx, torch.from_numpy(slot_idx).to(x.device, dtype=torch.long)].unsqueeze(-1)
        xer = xf_rot[t_idx]
        act = F.silu(F.linear(xer, wg)) * F.linear(xer, wu)
        act_rot = cq.apply_fwht(act, 64, False)
        y.index_add_(0, t_idx, F.linear(act_rot, wd) * w_e)
    return y.reshape(orig)


# =============================================================================
# Staging Reader for Dense Parts (+ Optional Sidecars)
# =============================================================================

class DensePartReader:
    def __init__(self, part_path: str, sidecar_paths: Sequence[str] = ()) -> None:
        self.fp = open(part_path, "rb")
        self.by_key: Dict[Tuple[int, int], Tuple[object, dict]] = {}
        for r in json.load(open(part_path + ".json")):
            self.by_key[(int(r["tid"]), int(r["layer"]))] = (self.fp, r)
        self.sc_fps = []
        for scp in sidecar_paths:
            if scp and os.path.exists(scp + ".json"):
                sfp = open(scp, "rb")
                self.sc_fps.append(sfp)
                for r in json.load(open(scp + ".json")):
                    self.by_key[(int(r["tid"]), int(r["layer"]))] = (sfp, r)

    def load_tensor(self, tid: int, layer: int, device: torch.device, unrotate_fwht: bool = True) -> torch.Tensor:
        fp, r = self.by_key[(tid, layer)]
        fp.seek(int(r["offset"]))
        raw = fp.read(int(r["nbytes"]))
        fid = int(r["fmt_id"])
        pt_shape = tuple(int(v) for v in r["shape"])
        if fid == cq.FMT_F32:
            return torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy().reshape(pt_shape)).to(device)
        if fid == cq.FMT_FP16:
            return torch.from_numpy(np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(pt_shape)).to(device)
        if fid == cq.FMT_BF16:
            u16 = np.frombuffer(raw, dtype=np.uint16).copy()
            return torch.from_numpy((u16.astype(np.uint32) << 16).view(np.float32).reshape(pt_shape)).to(device)
        if fid == cq.FMT_HVX_W1_SIGN:
            return torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy().reshape(pt_shape[0], pt_shape[1] // 8))
        fmt_name = {40: "Q8", 41: "W6", 42: "W4", 43: "W3", 44: "W2"}[fid]
        eb = int(r.get("scale_exp_bias", cq.CANONICAL_EXP_BIAS))
        arr = cq.dequant_matrix_py(fmt_name, raw, pt_shape[0], pt_shape[1], exp_bias=eb)
        W = torch.from_numpy(arr).to(device)
        fw = int(r.get("fwht", 0))
        if unrotate_fwht and fw > 0:
            # Inverse of (x * s) @ H is (y @ H) * s since H^T = H!
            use_sign = bool(int(r.get("flags", 0)) & cq.TFLAG_FWHT_SIGNS)
            Y = cq.apply_fwht(W, fw, False)
            if use_sign:
                X = Y.reshape(-1, pt_shape[1] // fw, fw) * cq.sign_vector(fw, device)
                W = X.reshape(pt_shape)
            else:
                W = Y
        return W

    def close(self) -> None:
        self.fp.close()
        for sfp in self.sc_fps:
            sfp.close()


# =============================================================================
# DFlash2 Exact Reference & Q4DF Unpacker (real-tap AL parity)
# =============================================================================

def df2_conv2(X: torch.Tensor, dyn: torch.Tensor, base: torch.Tensor, res: Optional[torch.Tensor]) -> torch.Tensor:
    """X: [8, 2048], dyn: [8, 256], base: [2, 2048]. Exact match to QWEN4_MATH_SPEC Sec 9.4."""
    B, D = X.shape
    out = torch.zeros_like(X)
    for o in range(2):
        # dyn[:, o*128:(o+1)*128] repeat_interleave 16 -> [8, 2048]
        k = base[o].unsqueeze(0) + dyn[:, o * 128:(o + 1) * 128].repeat_interleave(16, dim=-1)
        if o == 0:
            out = out + k * X
        else:
            out[1:] = out[1:] + k[1:] * X[:-1]
    return out if res is None else (res + out)


def load_q4d_weights(q4d_path: str, device: torch.device) -> Dict[str, torch.Tensor]:
    man = json.load(open(q4d_path + ".json"))
    out = {}
    with open(q4d_path, "rb") as f:
        for r in man["tensors"]:
            f.seek(int(r["offset"]))
            pt_shape = tuple(int(v) for v in r["shape"])
            fid = int(r["fmt_id"])
            if fid == cq.FMT_F32:
                ne = 1
                for v in pt_shape: ne *= v
                raw = f.read(ne * 4)
                out[r["name"]] = torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy().reshape(pt_shape)).to(device)
            else:
                fmt = {40: "Q8", 41: "W6", 42: "W4", 43: "W3", 44: "W2"}[fid]
                raw = f.read(int(r["nbytes"]))
                exact_b = (pt_shape[0] // 32) * {40: 33, 41: 25, 42: 17, 43: 13, 44: 9}[fid] * pt_shape[1]
                W = torch.from_numpy(
                    cq.dequant_matrix_py(fmt, raw[:exact_b], pt_shape[0], pt_shape[1], exp_bias=int(r.get("scale_exp_bias", 7)))
                )
                fw = int(r.get("fwht", 0))
                if fw > 0:
                    W = cq.apply_fwht(W.to(device), fw, False)
                else:
                    W = W.to("cpu" if "codebook" in r["name"] else device)
                out[r["name"]] = W
    return out


def run_dflash2_block(
    w: Dict[str, torch.Tensor],
    ctx_taps: torch.Tensor,     # [P, 10240] committed positions 0..P-1
    anchor_tok: int,
    anchor_pos: int,
    embed_fn,                   # callable(list[int]) -> [K, 2048] float32 on device
    lm_head_w: torch.Tensor,    # [V, 2048] float32 (or chunked callable)
    ndraft: int = 7,
) -> Tuple[List[int], torch.Tensor]:
    """Exact 8-token DFlash2 block forward + rank-256 top-16 CandidateSelector walk."""
    dev = ctx_taps.device
    h_ctx = rms_norm(F.linear(ctx_taps.float(), w["fc.weight"].float()), w["hidden_norm.weight"])
    pos_ctx = torch.arange(ctx_taps.shape[0], device=dev, dtype=torch.int64)
    blk_toks = [anchor_tok] + [248077] * 7
    H = embed_fn(blk_toks).float()  # [8, 2048]
    pos_blk = torch.arange(anchor_pos, anchor_pos + 8, device=dev, dtype=torch.int64)
    for l in range(5):
        p = f"layers.{l}."
        kc = F.linear(h_ctx, w[p + "self_attn.k_proj.weight"].float()).reshape(1, -1, 2, 128)
        vc = F.linear(h_ctx, w[p + "self_attn.v_proj.weight"].float()).reshape(1, -1, 2, 128)
        kc = rope_neox_partial(rms_norm(kc, w[p + "self_attn.k_norm.weight"]), pos_ctx, 128)

        xn = rms_norm(H, w[p + "input_layernorm.weight"])
        da = F.linear(xn, w[p + "attention_conv.kernel_projection.weight"].float())
        ba = w[p + "attention_conv.base_kernel"].float()
        xc = df2_conv2(xn, da[:, :256], ba[0], None)
        q = F.linear(xc, w[p + "self_attn.q_proj.weight"].float()).reshape(1, 8, 16, 128)
        kb = F.linear(xc, w[p + "self_attn.k_proj.weight"].float()).reshape(1, 8, 2, 128)
        vb = F.linear(xc, w[p + "self_attn.v_proj.weight"].float()).reshape(1, 8, 2, 128)
        q = rope_neox_partial(rms_norm(q, w[p + "self_attn.q_norm.weight"]), pos_blk, 128)
        kb = rope_neox_partial(rms_norm(kb, w[p + "self_attn.k_norm.weight"]), pos_blk, 128)
        K_cat = torch.cat([kc, kb], dim=1).repeat_interleave(8, dim=2)  # bidirectional over all 8 blk keys!
        V_cat = torch.cat([vc, vb], dim=1).repeat_interleave(8, dim=2)
        ao = F.scaled_dot_product_attention(
            q.transpose(1, 2), K_cat.transpose(1, 2), V_cat.transpose(1, 2),
            is_causal=False, scale=1.0 / math.sqrt(128.0),
        ).transpose(1, 2).reshape(8, 2048)
        o = F.linear(ao, w[p + "self_attn.o_proj.weight"].float())
        H = df2_conv2(o, da[:, 256:512], ba[1], H)

        xn = rms_norm(H, w[p + "post_attention_layernorm.weight"])
        dm = F.linear(xn, w[p + "mlp_conv.kernel_projection.weight"].float())
        bm = w[p + "mlp_conv.base_kernel"].float()
        xc = df2_conv2(xn, dm[:, :256], bm[0], None)
        mlp = F.linear(
            F.silu(F.linear(xc, w[p + "mlp.gate_proj.weight"].float())) *
            F.linear(xc, w[p + "mlp.up_proj.weight"].float()),
            w[p + "mlp.down_proj.weight"].float(),
        )
        H = df2_conv2(mlp, dm[:, 256:512], bm[1], H)

    fn = rms_norm(H[1:1 + ndraft], w["norm.weight"])  # [ndraft, 2048]
    logits = lm_head_w(fn) if callable(lm_head_w) else F.linear(fn, lm_head_w.float())
    u_val, u_tok = torch.topk(logits, k=16, dim=-1, sorted=True)
    hp = F.linear(fn, w["candidate_selector.hidden_projection.weight"].float()).cpu()
    pred_cb = w["candidate_selector.predecessor_codebook"]
    succ_cb = w["candidate_selector.successor_codebook"]
    prev = int(anchor_tok)
    draft_toks = []
    for i in range(ndraft):
        vp = pred_cb[prev].float().cpu() * hp[i]
        cands = u_tok[i].cpu().tolist()
        s_rows = succ_cb[cands].float().cpu()
        bi = s_rows @ vp
        sc = u_val[i].cpu() + bi
        best_j = int(torch.argmax(sc).item())
        prev = int(cands[best_j])
        draft_toks.append(prev)
    return draft_toks, logits


# =============================================================================
# Metric Helpers (Full-Vocab FP32 KLD, PPL, Sure-Word Flip, 1-Bit Shortlist, Loops)
# =============================================================================

def compute_logit_metrics(
    logits_ref: torch.Tensor, logits_q: torch.Tensor, targets: torch.Tensor
) -> dict:
    """logits_ref, logits_q: [M, V] float32; targets: [M] int64."""
    logp_r = F.log_softmax(logits_ref.float(), dim=-1)
    logp_q = F.log_softmax(logits_q.float(), dim=-1)
    p_r = torch.exp(logp_r)
    kld = (p_r * (logp_r - logp_q)).sum(dim=-1).clamp(min=0.0)  # [M]
    nll_r = -logp_r.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    nll_q = -logp_q.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    top1_r = torch.argmax(logits_ref, dim=-1)
    top1_q = torch.argmax(logits_q, dim=-1)
    top5_q = torch.topk(logits_q, k=5, dim=-1).indices
    top5_hit = (top5_q == top1_r.unsqueeze(-1)).any(dim=-1)
    pmax_r = p_r.gather(-1, top1_r.unsqueeze(-1)).squeeze(-1)
    sure = pmax_r >= 0.90
    sure_flips = int((sure & (top1_r != top1_q)).sum().item())
    n_sure = int(sure.sum().item())
    kld_np = kld.cpu().numpy()
    return {
        "n_tokens": int(logits_ref.shape[0]),
        "nll_bf16": float(nll_r.mean().item()),
        "nll_q": float(nll_q.mean().item()),
        "ppl_bf16": float(math.exp(min(float(nll_r.mean().item()), 50.0))),
        "ppl_q": float(math.exp(min(float(nll_q.mean().item()), 50.0))),
        "ln_ppl_ratio": float((nll_q.mean() - nll_r.mean()).item()),
        "kld_mean": float(kld_np.mean()),
        "kld_median": float(np.median(kld_np)),
        "kld_p95": float(np.percentile(kld_np, 95)),
        "kld_p99": float(np.percentile(kld_np, 99)),
        "kld_max": float(kld_np.max()),
        "top1_agree_pct": float((top1_r == top1_q).float().mean().item() * 100.0),
        "top5_contain_pct": float(top5_hit.float().mean().item() * 100.0),
        "sure_tokens": n_sure,
        "sure_flips": sure_flips,
        "sure_flip_pct": float(100.0 * sure_flips / max(n_sure, 1)),
    }


def eval_1bit_shortlist_recall(
    x_final: torch.Tensor, logits_ref: torch.Tensor, bits_1b: np.ndarray, rnorms_f16: np.ndarray,
    ks: Sequence[int] = (256, 512, 1024, 2048, 4096)
) -> Dict[str, dict]:
    """Measure exact recall@1 and recall@16 of Q4_QT_HVX_W1_SIGN FWHT-64 shortlist on REAL hidden states."""
    dev = x_final.device
    M, K = x_final.shape
    V = bits_1b.shape[0]
    xr_sgn = (cq.apply_fwht(x_final.float(), 64, False) >= 0).float() * 2.0 - 1.0  # [M, K] in {-1,+1}
    rn = torch.from_numpy(rnorms_f16.astype(np.float32)).to(dev)
    approx = torch.empty((M, V), dtype=torch.float32, device=dev)
    for r0 in range(0, V, 32768):
        r1 = min(r0 + 32768, V)
        unp = np.unpackbits(bits_1b[r0:r1], axis=1, bitorder="little")[:, :K]
        ws = torch.from_numpy(unp).to(dev, dtype=torch.float32) * 2.0 - 1.0
        approx[:, r0:r1] = (xr_sgn @ ws.T) * rn[r0:r1].unsqueeze(0)
    ref_t1 = torch.argmax(logits_ref, dim=-1, keepdim=True)     # [M, 1]
    ref_t16 = torch.topk(logits_ref, k=16, dim=-1).indices      # [M, 16]
    max_k = max(ks)
    cand_all = torch.topk(approx, k=max_k, dim=-1, sorted=True).indices  # [M, max_k]
    res = {}
    for kk in ks:
        ck = cand_all[:, :kk]
        r1 = (ck == ref_t1).any(dim=-1).float().mean().item()
        # recall@16: fraction of ref top-16 present in candidate set ck
        hits16 = (ck.unsqueeze(1) == ref_t16.unsqueeze(2)).any(dim=-1).float().mean().item()
        res[f"top_{kk}"] = {"recall_at_1": round(r1, 5), "recall_at_16": round(hits16, 5), "vocab_pct": round(100.0 * kk / V, 3)}
    return res


def detect_repetition_loop(tokens: Sequence[int], ngram: int = 8, min_reps: int = 3) -> bool:
    if len(tokens) < ngram * min_reps:
        return False
    seen: Dict[tuple, int] = {}
    for i in range(len(tokens) - ngram + 1):
        g = tuple(tokens[i:i + ngram])
        seen[g] = seen.get(g, 0) + 1
        if seen[g] >= min_reps:
            return True
    return False


# =============================================================================
# Built-in Self-Test (no network, ~1s)
# =============================================================================

def run_selftest() -> None:
    torch.manual_seed(42)
    # 1. Verify PLE 64-bit hash EOS reset (248044 resets, 248046 does NOT)
    t_eos = np.array([[100, 200, 248044, 300, 400]], dtype=np.int64)
    t_rst = np.array([[999, 888, 248044, 300, 400]], dtype=np.int64)
    t_ime1 = np.array([[100, 200, 248046, 300, 400]], dtype=np.int64)
    t_ime2 = np.array([[999, 888, 248046, 300, 400]], dtype=np.int64)
    h1, h2 = compute_ple_row_ids(t_eos), compute_ple_row_ids(t_rst)
    assert np.array_equal(h1[0, 3:], h2[0, 3:]), "EOS 248044 must reset PLE context!"
    assert not np.array_equal(compute_ple_row_ids(t_ime1)[0, 3], compute_ple_row_ids(t_ime2)[0, 3]), "IM_END 248046 must NOT reset!"
    assert int(h1.max()) < 160003086
    print("  [PASS] PLE 64-bit n-gram hash (EOS=248044 resets, IM_END=248046 does NOT)")

    # 2. Verify GDN grouped vs tiled exact equivalence after V-head permutation
    B, T, D = 1, 5, 64
    hk, hv, hd = 2, 4, 8
    x = torch.randn(B, T, D)
    wqkv = torch.randn((2 * hk + hv) * hd, D) * 0.1
    wz = torch.randn(hv * hd, D) * 0.1
    wb = torch.randn(hv, D) * 0.1
    wa = torch.randn(hv, D) * 0.1
    sa = -torch.exp(torch.randn(hv) * 0.3)
    dt = torch.randn(hv) * 0.1
    cw = torch.randn((2 * hk + hv) * hd, 4) * 0.1
    sn = torch.ones(hd) + torch.randn(hd) * 0.1
    wo = torch.randn(D, hv * hd) * 0.1
    y_grp = gdn_forward(x, wqkv, wz, wb, wa, sa, dt, cw, sn, wo, grouped_vheads=True, hk=hk, hv=hv, hd=hd)
    def p0(t, hdim): return t.reshape(hk, hv // hk, hdim, *t.shape[1:]).transpose(0, 1).reshape(hv * hdim, *t.shape[1:])
    wqkv_t = wqkv.clone(); wqkv_t[2 * hk * hd:] = p0(wqkv_t[2 * hk * hd:], hd)
    cw_t = cw.clone(); cw_t[2 * hk * hd:] = p0(cw_t[2 * hk * hd:], hd)
    wo_t = wo.reshape(D, hk, hv // hk, hd).transpose(1, 2).reshape(D, hv * hd)
    y_til = gdn_forward(x, wqkv_t, p0(wz, hd), p0(wb, 1), p0(wa, 1), p0(sa, 1), p0(dt, 1), cw_t, sn, wo_t,
                        grouped_vheads=False, hk=hk, hv=hv, hd=hd)
    assert float((y_grp - y_til).abs().max()) < 1e-5
    print("  [PASS] GDN grouped vs tiled exact forward equivalence (max_diff < 1e-5)")

    # 3. Verify KL / PPL / shortlist / loop metrics
    M, K, V = 16, 256, 4096
    xf = torch.randn(M, K)
    W = torch.randn(V, K) * 0.2
    lr = xf @ W.T
    lq = lr + torch.randn_like(lr) * 0.05
    tg = torch.argmax(lr, dim=-1)
    m = compute_logit_metrics(lr, lq, tg)
    assert m["kld_mean"] >= 0.0 and m["kld_mean"] < 0.1
    Wr = cq.apply_fwht(W, 64, False)
    b1 = np.packbits((Wr >= 0).numpy().astype(np.uint8), axis=1, bitorder="little")
    rn = Wr.norm(dim=1).numpy().astype(np.float16)
    sr = eval_1bit_shortlist_recall(xf, lr, b1, rn, ks=(256, 1024))
    assert sr["top_1024"]["recall_at_1"] >= 0.9
    assert detect_repetition_loop([1, 2, 3, 4, 5, 6, 7, 8] * 3)
    assert not detect_repetition_loop(list(range(64)))
    print(f"  [PASS] Metrics & 1-bit shortlist self-test (kld={m['kld_mean']:.5f}, r1@1024={sr['top_1024']['recall_at_1']:.3f})")
    print("EVAL SELFTEST ALL PASS!")


# =============================================================================
# Build Real Held-Out Token Batches
# =============================================================================

def build_eval_batches(
    model_repo: str, seq_len: int, n_seqs: int, text_file: Optional[str] = None
) -> Tuple[np.ndarray, List[str]]:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_repo)
    seqs: List[List[int]] = []
    domains: List[str] = []

    if text_file and os.path.exists(text_file):
        ids = tok.encode(open(text_file, encoding="utf-8").read(), add_special_tokens=False)
        for s in range(0, len(ids) - seq_len - 1, seq_len):
            if len(seqs) >= n_seqs: break
            seqs.append(ids[s:s + seq_len + 1])
            domains.append("custom")

    # Try fetching held-out WikiText-2 test split (~300 KB) for standard PPL comparability
    if len(seqs) < max(1, n_seqs // 2):
        try:
            from datasets import load_dataset
            ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
            wt_text = "\n".join(x["text"] for x in ds if len(x["text"].strip()) > 40)
            wt_ids = tok.encode(wt_text, add_special_tokens=False)
            want_wt = max(1, n_seqs // 2)
            for s in range(0, len(wt_ids) - seq_len - 1, seq_len * 2):
                if len(seqs) >= want_wt: break
                seqs.append(wt_ids[s:s + seq_len + 1])
                domains.append("wikitext2")
        except Exception as e:
            print(f"  [info] WikiText-2 unavailable ({e}); using bundled real multi-domain corpus")

    # Fill remaining slots evenly from real code, math, multilingual, general passages
    dom_order = ["code", "math", "multilingual", "general"]
    pool = []
    for d in dom_order:
        joined = "\n\n".join(BUILTIN_DOMAINS[d])
        ids = tok.encode(joined, add_special_tokens=False)
        while len(ids) < seq_len + 1:
            ids = ids + [248044] + ids  # EOS separator resets PLE context cleanly
        pool.append((d, ids))
    cursor = [0] * len(pool)
    pi = 0
    while len(seqs) < n_seqs:
        d, ids = pool[pi % len(pool)]
        c = cursor[pi % len(pool)]
        if c + seq_len + 1 > len(ids):
            c = 0
        seqs.append(ids[c:c + seq_len + 1])
        domains.append(d)
        cursor[pi % len(pool)] = c + seq_len // 2
        pi += 1
    return np.array(seqs[:n_seqs], dtype=np.int64), domains[:n_seqs]


# =============================================================================
# Main Layer-by-Layer Exact BF16 vs Q4-RM11-HVX Evaluator
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Real-data BF16 vs Q4-RM11-HVX KL/PPL/Shortlist/DFlash2 gate")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--q4-dir", default="/content/q4_out", help="Directory containing dense_*.q4part + layer_*.q4exp")
    ap.add_argument("--profiles", default="W4_max,A_iq,B_safe", help="Comma-separated profiles to evaluate against BF16")
    ap.add_argument("--sidecar-lm-w6", default=None, help="Optional sidecar_lm_head_w6.q4sc for isolated lm_head W6 KL")
    ap.add_argument("--sidecar-lm-w4", default=None, help="Optional sidecar_lm_head_w4.q4sc for isolated lm_head W4 KL")
    ap.add_argument("--export-kv-v-center", default=None, help="Save 20 KiB [10,512] F32 real BF16 QSA V-cache mean for K8V4 (#41)")
    ap.add_argument("--div300-windows", type=int, default=8, help="Number of 32-token teacher-forced vs contiguous streak checks (Divergence-300@32 proxy)")
    ap.add_argument("--dflash2-q4d", default=None, help="Optional dflash2_hvx_w4q8.q4d for real-tap AL parity")
    ap.add_argument("--model-repo", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--cache-dir", default="/tmp/q4_hf_cache")
    ap.add_argument("--engram-mode", choices=["stream", "q4e", "skip"], default="stream")
    ap.add_argument("--q4e-path", default=None)
    ap.add_argument("--text-file", default=None)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--n-seqs", type=int, default=8)
    ap.add_argument("--keep-shards", action="store_true")
    ap.add_argument("--out", default="/content/q4_out/eval_report.json")
    args = ap.parse_args()

    if args.selftest:
        run_selftest()
        return

    from huggingface_hub import hf_hub_download
    from safetensors.torch import safe_open

    t_start = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prof_names = [p.strip() for p in args.profiles.split(",") if p.strip()]
    os.makedirs(args.cache_dir, exist_ok=True)
    print(f"=== Q4-RM11-HVX Real-Data BF16 Eval | profiles={prof_names} | {args.n_seqs}x{args.seq_len} tok | engram={args.engram_mode} ===")

    tok_all, domains = build_eval_batches(args.model_repo, args.seq_len, args.n_seqs, args.text_file)
    inp_ids = tok_all[:, :-1]   # [B, T]
    tgt_ids = tok_all[:, 1:]    # [B, T]
    B, T = inp_ids.shape
    print(f"  [corpus] {B} seqs x {T} tok = {B*T} eval predictions | domains={ {d: domains.count(d) for d in set(domains)} }")

    idx_path = hf_hub_download(args.model_repo, "model.safetensors.index.json", local_dir=args.cache_dir)
    weight_map = json.load(open(idx_path))["weight_map"]

    # Helper: cache open shard path downloads with bounded disk
    downloaded_shards: Dict[str, str] = {}
    def load_bf16_keys(keys: Sequence[str]) -> Dict[str, torch.Tensor]:
        by_sh: Dict[str, List[str]] = {}
        for k in keys:
            by_sh.setdefault(weight_map[k], []).append(k)
        out = {}
        for sn, ks in by_sh.items():
            if sn not in downloaded_shards or not os.path.exists(downloaded_shards[sn]):
                downloaded_shards[sn] = hf_hub_download(args.model_repo, sn, local_dir=args.cache_dir)
            with safe_open(downloaded_shards[sn], framework="pt", device="cpu") as sf:
                for k in ks:
                    out[k] = sf.get_tensor(k)
        return out

    # Step 1: Token embeddings + Layer-1 PLE embeddings
    emb_sd = load_bf16_keys(["model.language_model.embed_tokens.weight"])
    emb_w_cpu = emb_sd["model.language_model.embed_tokens.weight"]  # [248320, 2048] BF16 on CPU
    e0 = emb_w_cpu[torch.from_numpy(inp_ids).long()].float()       # [B, T, 2048]
    R_bf16 = e0.unsqueeze(2).repeat(1, 1, 4, 1).reshape(B, T, 8192).to(dev)
    R_prof = {pn: R_bf16.clone() for pn in prof_names}
    del e0

    ple_rids = compute_ple_row_ids(inp_ids)
    ple_emb = fetch_ple_embeddings(
        ple_rids, args.engram_mode, model_repo=args.model_repo, weight_map=weight_map,
        cache_dir=args.cache_dir, q4e_path=args.q4e_path, keep_shards=args.keep_shards,
    )

    readers = {pn: DensePartReader(os.path.join(args.q4_dir, f"dense_{pn}.q4part")) for pn in prof_names}
    # Preload dense BF16 shards (00031, 00032, 00033) once? They're ~10 GB total -> keep until end of eval!
    dense_keep = {weight_map["lm_head.weight"], "model-00032-of-00033.safetensors", "model-00033-of-00033.safetensors"}

    tap_layers = {20: 0, 24: 1, 28: 2, 32: 3, 36: 4}
    taps_bf16: Dict[int, torch.Tensor] = {}
    taps_prof: Dict[str, Dict[int, torch.Tensor]] = {pn: {} for pn in prof_names}
    layer_cos: Dict[str, List[float]] = {pn: [] for pn in prof_names}
    qsa_v_means: List[torch.Tensor] = []

    # Step 2: Stream 40 trunk layers (BF16 + all profiles in lockstep!)
    with torch.no_grad():
        for l in range(40):
            tl0 = time.time()
            is_qsa = (l % 4 == 3)
            pfx = f"model.language_model.layers.{l}."
            keys = [
                pfx + "attn_hyper_connection.hc_norm.weight",
                pfx + "attn_hyper_connection.input_mix_weight_down.weight",
                pfx + "attn_hyper_connection.block_inject_weight.weight",
                pfx + "attn_hyper_connection.input_mix_weight_up.weight",
                pfx + "mlp_hyper_connection.hc_norm.weight",
                pfx + "mlp_hyper_connection.input_mix_weight_down.weight",
                pfx + "mlp_hyper_connection.block_inject_weight.weight",
                pfx + "mlp_hyper_connection.input_mix_weight_up.weight",
                pfx + "mlp.gate.weight",
                pfx + "mlp.shared_expert_gate.weight",
                pfx + "mlp.shared_expert.gate_proj.weight",
                pfx + "mlp.shared_expert.up_proj.weight",
                pfx + "mlp.shared_expert.down_proj.weight",
                pfx + "mlp.experts.gate_up_proj",
                pfx + "mlp.experts.down_proj",
            ]
            if l == 1:
                keys += [
                    pfx + "ple.key_proj.weight", pfx + "ple.value_proj.weight",
                    pfx + "ple.norm_key.weight", pfx + "ple.norm_query.weight",
                    pfx + "ple.norm_conv.weight", pfx + "ple.conv1d.weight",
                ]
            if is_qsa:
                keys += [
                    pfx + "self_attn.q_proj.weight", pfx + "self_attn.k_proj.weight",
                    pfx + "self_attn.v_proj.weight", pfx + "self_attn.o_proj.weight",
                    pfx + "self_attn.q_norm.weight", pfx + "self_attn.k_norm.weight",
                ]
            else:
                keys += [
                    pfx + "linear_attn.in_proj_qkv.weight", pfx + "linear_attn.in_proj_z.weight",
                    pfx + "linear_attn.in_proj_b.weight", pfx + "linear_attn.in_proj_a.weight",
                    pfx + "linear_attn.A_log", pfx + "linear_attn.dt_bias",
                    pfx + "linear_attn.conv1d.weight", pfx + "linear_attn.norm.weight",
                    pfx + "linear_attn.out_proj.weight",
                ]
            sd = load_bf16_keys(keys)
            W_gu_all = sd.pop(pfx + "mlp.experts.gate_up_proj")
            W_dn_all = sd.pop(pfx + "mlp.experts.down_proj")

            # --- BF16 forward (raw HF grouped V-heads + (1+w) Gemma norms except linear_attn.norm!) ---
            def g(s): return sd[pfx + s].to(dev, dtype=torch.float32)
            def gn(s): return sd[pfx + s].to(dev, dtype=torch.float32) + 1.0

            if l == 1:
                cw = sd[pfx + "ple.conv1d.weight"]
                cw = (cw.squeeze(1) if cw.ndim == 3 else cw).to(dev, dtype=torch.float32)
                R_bf16 = ple_block_forward(R_bf16, ple_emb.to(dev), g("ple.key_proj.weight"), g("ple.value_proj.weight"),
                                           gn("ple.norm_key.weight"), gn("ple.norm_query.weight"), gn("ple.norm_conv.weight"), cw)
            xa, ia = hc_read(R_bf16, gn("attn_hyper_connection.hc_norm.weight"),
                             g("attn_hyper_connection.input_mix_weight_down.weight"),
                             g("attn_hyper_connection.input_mix_weight_up.weight"),
                             g("attn_hyper_connection.block_inject_weight.weight"))
            if l in tap_layers:
                taps_bf16[tap_layers[l]] = xa[0].detach().cpu()  # seq 0 for DFlash2 AL eval
            if is_qsa:
                ya = qsa_forward(xa, g("self_attn.q_proj.weight"), g("self_attn.k_proj.weight"),
                                 g("self_attn.v_proj.weight"), gn("self_attn.q_norm.weight"),
                                 gn("self_attn.k_norm.weight"), g("self_attn.o_proj.weight"),
                                 v_mean_out=qsa_v_means)
            else:
                cw = sd[pfx + "linear_attn.conv1d.weight"]
                cw = (cw.squeeze(1) if cw.ndim == 3 else cw).to(dev, dtype=torch.float32)
                ya = gdn_forward(xa, g("linear_attn.in_proj_qkv.weight"), g("linear_attn.in_proj_z.weight"),
                                 g("linear_attn.in_proj_b.weight"), g("linear_attn.in_proj_a.weight"),
                                 -torch.exp(g("linear_attn.A_log").reshape(32)), g("linear_attn.dt_bias").reshape(32),
                                 cw, g("linear_attn.norm.weight"), g("linear_attn.out_proj.weight"),
                                 grouped_vheads=True)
            R_bf16 = hc_write(R_bf16, ya, ia)
            xf, iff = hc_read(R_bf16, gn("mlp_hyper_connection.hc_norm.weight"),
                              g("mlp_hyper_connection.input_mix_weight_down.weight"),
                              g("mlp_hyper_connection.input_mix_weight_up.weight"),
                              g("mlp_hyper_connection.block_inject_weight.weight"))
            yf, _, _ = moe_forward_bf16(
                xf, g("mlp.gate.weight"), g("mlp.shared_expert_gate.weight"),
                g("mlp.shared_expert.gate_proj.weight"), g("mlp.shared_expert.up_proj.weight"),
                g("mlp.shared_expert.down_proj.weight"), W_gu_all, W_dn_all,
            )
            R_bf16 = hc_write(R_bf16, yf, iff)
            del sd, W_gu_all, W_dn_all

            # --- Quantized Q4-RM11-HVX profiles (already tiled V-heads + folded norms!) ---
            c_msg = []
            for pn in prof_names:
                rd = readers[pn]
                Rp = R_prof[pn]
                if l == 1:
                    Rp = ple_block_forward(
                        Rp, ple_emb.to(dev),
                        rd.load_tensor(cq.TID_PLE_KEY, 1, dev), rd.load_tensor(cq.TID_PLE_VALUE, 1, dev),
                        rd.load_tensor(cq.TID_PLE_NORM_KEY, 1, dev), rd.load_tensor(cq.TID_PLE_NORM_QUERY, 1, dev),
                        rd.load_tensor(cq.TID_PLE_NORM_CONV, 1, dev), rd.load_tensor(cq.TID_PLE_CONV1D, 1, dev),
                    )
                xap, iap = hc_read(
                    Rp, rd.load_tensor(cq.TID_HC_ATTN_NORM, l, dev),
                    rd.load_tensor(cq.TID_HC_ATTN_DOWN, l, dev),
                    rd.load_tensor(cq.TID_HC_ATTN_UP, l, dev),
                    rd.load_tensor(cq.TID_HC_ATTN_INJECT, l, dev),
                )
                if l in tap_layers:
                    taps_prof[pn][tap_layers[l]] = xap[0].detach().cpu()
                if is_qsa:
                    yap = qsa_forward(
                        xap, rd.load_tensor(cq.TID_ATTN_Q, l, dev), rd.load_tensor(cq.TID_ATTN_K, l, dev),
                        rd.load_tensor(cq.TID_ATTN_V, l, dev), rd.load_tensor(cq.TID_ATTN_Q_NORM, l, dev),
                        rd.load_tensor(cq.TID_ATTN_K_NORM, l, dev), rd.load_tensor(cq.TID_ATTN_OUTPUT, l, dev),
                    )
                else:
                    yap = gdn_forward(
                        xap, rd.load_tensor(cq.TID_GDN_QKV, l, dev), rd.load_tensor(cq.TID_GDN_GATE, l, dev),
                        rd.load_tensor(cq.TID_SSM_BETA, l, dev), rd.load_tensor(cq.TID_SSM_ALPHA, l, dev),
                        rd.load_tensor(cq.TID_SSM_A, l, dev), rd.load_tensor(cq.TID_SSM_DT_BIAS, l, dev),
                        rd.load_tensor(cq.TID_SSM_CONV1D, l, dev), rd.load_tensor(cq.TID_SSM_NORM, l, dev),
                        rd.load_tensor(cq.TID_SSM_OUT, l, dev), grouped_vheads=False,
                    )
                Rp = hc_write(Rp, yap, iap)
                xfp, ifp = hc_read(
                    Rp, rd.load_tensor(cq.TID_HC_FFN_NORM, l, dev),
                    rd.load_tensor(cq.TID_HC_FFN_DOWN, l, dev),
                    rd.load_tensor(cq.TID_HC_FFN_UP, l, dev),
                    rd.load_tensor(cq.TID_HC_FFN_INJECT, l, dev),
                )
                lp = os.path.join(args.q4_dir, f"layer_{l:02d}_{pn}.q4exp")
                em = json.load(open(lp + ".json"))
                with open(lp, "rb") as efp:
                    yfp = moe_forward_q4exp(
                        xfp, rd.load_tensor(cq.TID_FFN_GATE_INP, l, dev),
                        rd.load_tensor(cq.TID_FFN_GATE_INP_SHEXP, l, dev),
                        rd.load_tensor(cq.TID_FFN_GATE_SHEXP, l, dev),
                        rd.load_tensor(cq.TID_FFN_UP_SHEXP, l, dev),
                        rd.load_tensor(cq.TID_FFN_DOWN_SHEXP, l, dev),
                        efp, em,
                    )
                Rp = hc_write(Rp, yfp, ifp)
                R_prof[pn] = Rp
                cs = float(F.cosine_similarity(R_bf16.reshape(-1, 8192), Rp.reshape(-1, 8192), dim=-1).mean().item())
                layer_cos[pn].append(round(cs, 6))
                c_msg.append(f"{pn}:{cs:.5f}")

            # Delete finished expert shards to stay lean on disk
            if not args.keep_shards:
                future = set(dense_keep)
                for fl in range(l + 1, 40):
                    future.add(weight_map[f"model.language_model.layers.{fl}.mlp.experts.gate_up_proj"])
                    future.add(weight_map[f"model.language_model.layers.{fl}.mlp.experts.down_proj"])
                for sn in list(downloaded_shards.keys()):
                    if sn not in future and os.path.exists(downloaded_shards[sn]):
                        os.remove(downloaded_shards.pop(sn))
            if l in (0, 1, 3, 19, 39) or (l % 8 == 0):
                print(f"  [L{l:02d}] cos(R_bf16, R_q): {' | '.join(c_msg)} | {time.time()-tl0:.1f}s")
            torch.cuda.empty_cache()

        # Step 3: Final output_hc_* + full-vocab 248,320 FP32 logits (chunked over tokens to bound VRAM)
        out_sd = load_bf16_keys([
            "model.language_model.hyper_connection_mixer.hc_norm.weight",
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
            "lm_head.weight",
        ])
        xf_bf16, _ = hc_read(
            R_bf16,
            out_sd["model.language_model.hyper_connection_mixer.hc_norm.weight"].to(dev, dtype=torch.float32) + 1.0,
            out_sd["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"].to(dev, dtype=torch.float32),
            out_sd["model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"].to(dev, dtype=torch.float32),
        )
        xf_bf16_flat = xf_bf16.reshape(-1, 2048)
        tgt_flat = torch.from_numpy(tgt_ids.reshape(-1)).to(dev, dtype=torch.long)
        W_lm_bf16 = out_sd["lm_head.weight"].to(dev, dtype=torch.bfloat16)

        def proj_lm(x_flat: torch.Tensor, W_mat: torch.Tensor) -> torch.Tensor:
            out_l = torch.empty((x_flat.shape[0], W_mat.shape[0]), dtype=torch.float32, device="cpu")
            for i0 in range(0, x_flat.shape[0], 256):
                i1 = min(i0 + 256, x_flat.shape[0])
                out_l[i0:i1] = F.linear(x_flat[i0:i1].float(), W_mat.float()).cpu()
            return out_l

        logits_bf16 = proj_lm(xf_bf16_flat, W_lm_bf16)

        results = {
            "corpus": {"n_seqs": B, "seq_len": T, "total_tokens": B * T, "domains": domains, "engram_mode": args.engram_mode},
            "gates": {"max_mean_kld": GATE_MAX_MEAN_KLD, "max_sure_flip_pct": GATE_MAX_SURE_FLIP_PCT,
                      "min_shortlist_r1_top1024": GATE_MIN_SHORTLIST_R1, "min_df2_al_ratio": GATE_MIN_DF2_AL_RATIO},
            "profiles": {},
            "lm_head_ablation": {},
            "shortlist_1bit": {},
            "dflash2": {},
            "layer_cosine": layer_cos,
        }

        for pn in prof_names:
            rd = readers[pn]
            xf_p, _ = hc_read(
                R_prof[pn],
                rd.load_tensor(cq.TID_OUTPUT_HC_NORM, cq.Q4_LAYER_GLOBAL, dev),
                rd.load_tensor(cq.TID_OUTPUT_HC_DOWN, cq.Q4_LAYER_GLOBAL, dev),
                rd.load_tensor(cq.TID_OUTPUT_HC_UP, cq.Q4_LAYER_GLOBAL, dev),
            )
            W_lm_q = rd.load_tensor(cq.TID_OUTPUT_LM_HEAD, cq.Q4_LAYER_GLOBAL, dev)
            logits_q = proj_lm(xf_p.reshape(-1, 2048), W_lm_q)
            m_all = compute_logit_metrics(logits_bf16, logits_q, tgt_flat.cpu())
            by_dom = {}
            for d in sorted(set(domains)):
                idxs = [i for i, dm in enumerate(domains) if dm == d]
                sl_r = logits_bf16.reshape(B, T, -1)[idxs].reshape(-1, 248320)
                sl_q = logits_q.reshape(B, T, -1)[idxs].reshape(-1, 248320)
                sl_t = torch.from_numpy(tgt_ids[idxs].reshape(-1)).long()
                by_dom[d] = compute_logit_metrics(sl_r, sl_q, sl_t)
            passed = (m_all["kld_mean"] <= GATE_MAX_MEAN_KLD and m_all["sure_flip_pct"] <= GATE_MAX_SURE_FLIP_PCT)
            results["profiles"][pn] = {"overall": m_all, "by_domain": by_dom, "PASS": passed}
            print(
                f"  [EVAL {pn:7s}] PPL {m_all['ppl_bf16']:.3f} -> {m_all['ppl_q']:.3f} "
                f"(+{m_all['ln_ppl_ratio']*100:.2f}%) | KLD mean={m_all['kld_mean']:.5f} p99={m_all['kld_p99']:.4f} | "
                f"top1={m_all['top1_agree_pct']:.2f}% | sure_flip={m_all['sure_flip_pct']:.2f}% | "
                f"{'PASS' if passed else 'FAIL'}"
            )
            # Isolated lm_head KL ablation on true BF16 final hidden state
            fmt_lm = rd.by_key[(cq.TID_OUTPUT_LM_HEAD, cq.Q4_LAYER_GLOBAL)][1]["fmt"]
            if fmt_lm not in results["lm_head_ablation"]:
                lq_iso = proj_lm(xf_bf16_flat, W_lm_q)
                results["lm_head_ablation"][fmt_lm] = compute_logit_metrics(logits_bf16, lq_iso, tgt_flat.cpu())
            # 1-bit FWHT-64 shortlist recall on REAL BF16 hidden states (sample up to 256 tokens)
            if not results["shortlist_1bit"] and (cq.TID_LM_HEAD_1BIT, cq.Q4_LAYER_GLOBAL) in rd.by_key:
                b1 = rd.load_tensor(cq.TID_LM_HEAD_1BIT, cq.Q4_LAYER_GLOBAL, dev).numpy()
                rn = rd.load_tensor(cq.TID_LM_HEAD_RNORM, cq.Q4_LAYER_GLOBAL, dev).cpu().numpy().astype(np.float16)
                nsub = min(256, xf_bf16_flat.shape[0])
                sr = eval_1bit_shortlist_recall(xf_bf16_flat[:nsub], logits_bf16[:nsub].to(dev), b1, rn)
                results["shortlist_1bit"] = sr
                print(f"  [1bit shortlist real x_final] top-1024: R@1={sr['top_1024']['recall_at_1']:.4f}, R@16={sr['top_1024']['recall_at_16']:.4f}")
            del W_lm_q, logits_q
            torch.cuda.empty_cache()

        # Save calibrated 20 KiB K8V4 kv_v_center [10, 512] F32 from real BF16 tokens (#41)
        if args.export_kv_v_center and len(qsa_v_means) == 10:
            kvc_arr = torch.stack(qsa_v_means, dim=0).numpy().astype(np.float32)
            assert kvc_arr.shape == (10, 512) and not np.isnan(kvc_arr).any()
            kvc_arr.tofile(args.export_kv_v_center)
            print(f"  [K8V4] Exported real BF16 kv_v_center -> {args.export_kv_v_center} ({kvc_arr.nbytes} B = 20.0 KiB, max|mu|={np.abs(kvc_arr).max():.4f})")

        # Optional isolated lm_head W6 & W4 sidecar KL ablations on true BF16 final hidden states
        for sc_lbl, sc_p in (("W6", args.sidecar_lm_w6), ("W4", args.sidecar_lm_w4)):
            if sc_p and os.path.exists(sc_p + ".json") and sc_lbl not in results["lm_head_ablation"]:
                sc_rd = DensePartReader(os.path.join(args.q4_dir, f"dense_{prof_names[0]}.q4part"), [sc_p])
                W_lm_sc = sc_rd.load_tensor(cq.TID_OUTPUT_LM_HEAD, cq.Q4_LAYER_GLOBAL, dev)
                lq_sc = proj_lm(xf_bf16_flat, W_lm_sc)
                results["lm_head_ablation"][sc_lbl] = compute_logit_metrics(logits_bf16, lq_sc, tgt_flat.cpu())
                print(f"  [lm_head {sc_lbl} iso] KLD={results['lm_head_ablation'][sc_lbl]['kld_mean']:.5f}, sure_flip={results['lm_head_ablation'][sc_lbl]['sure_flip_pct']:.2f}%")
                sc_rd.close()
                del W_lm_sc, lq_sc

        # Contiguous 32-token greedy argmax exact-match streak & first-divergence across held-out windows
        # (fast exact metric measuring expected greedy match run before first token divergence;
        # full autoregressive Divergence-300@32 also runs via --run-div300 when weights stay cached!)
        ref_t1_2d = torch.argmax(logits_bf16.reshape(B, T, -1), dim=-1)
        results["reference_baselines"] = {
            "GSQ_RCO_IQ3_XXS_trunk_gb": 14.02,
            "GSQ_RCO_IQ3_XXS_note": "100.2% ISTA-DASLab recovery, ~22.8 SLRU tok/s on SM8850 (vgather bottlenecked)",
            "UD_Q6_K_XL_trunk_gb": 28.9,
            "UD_Q6_K_XL_note": "Local ultra-fidelity Q6_K/Q8_0 GGUF option supported natively by .q4rm engine",
        }
        if args.export_kv_v_center and len(qsa_v_means) == 10:
            results["kv_v_center_path"] = args.export_kv_v_center
        for pn in prof_names:
            # Measure consecutive top-1 match streak length over 32-token windows from cached stats
            rd = readers[pn]
            xf_p, _ = hc_read(
                R_prof[pn],
                rd.load_tensor(cq.TID_OUTPUT_HC_NORM, cq.Q4_LAYER_GLOBAL, dev),
                rd.load_tensor(cq.TID_OUTPUT_HC_DOWN, cq.Q4_LAYER_GLOBAL, dev),
                rd.load_tensor(cq.TID_OUTPUT_HC_UP, cq.Q4_LAYER_GLOBAL, dev),
            )
            W_lm_q = rd.load_tensor(cq.TID_OUTPUT_LM_HEAD, cq.Q4_LAYER_GLOBAL, dev)
            q_t1 = torch.empty((B * T,), dtype=torch.long)
            xf_pf = xf_p.reshape(-1, 2048)
            for i0 in range(0, B * T, 256):
                i1 = min(i0 + 256, B * T)
                q_t1[i0:i1] = torch.argmax(F.linear(xf_pf[i0:i1].float(), W_lm_q.float()), dim=-1).cpu()
            q_t1_2d = q_t1.reshape(B, T)
            first_divs = []
            exact32 = 0
            n_win = 0
            for bi in range(B):
                for s0 in range(0, T - 32 + 1, max(32, T // max(1, args.div300_windows))):
                    eq = (ref_t1_2d[bi, s0:s0 + 32] == q_t1_2d[bi, s0:s0 + 32]).tolist()
                    n_win += 1
                    if all(eq):
                        exact32 += 1
                        first_divs.append(32)
                    else:
                        first_divs.append(eq.index(False))
            loop_cnt = sum(int(detect_repetition_loop(q_t1_2d[bi].tolist())) for bi in range(B))
            results["profiles"][pn]["div_at_32"] = {
                "n_windows": n_win,
                "exact_32_match_pct": round(100.0 * exact32 / max(n_win, 1), 2),
                "mean_first_div_tok": round(float(np.mean(first_divs)) if first_divs else 0.0, 2),
                "median_first_div_tok": round(float(np.median(first_divs)) if first_divs else 0.0, 2),
                "repetition_loops": loop_cnt,
            }
            del W_lm_q
            torch.cuda.empty_cache()

        # Step 4: DFlash2 real-tap greedy acceptance length (AL) & logit cosine vs BF16
        if args.dflash2_q4d and os.path.exists(args.dflash2_q4d + ".json"):
            from safetensors.torch import load_file
            df_bf16_path = hf_hub_download("RadixArk/Qwen4-35B-A3B-Dflash2", "model.safetensors", local_dir=args.cache_dir)
            df_bf16 = {k: (v if "codebook" in k else v.to(dev)) for k, v in load_file(df_bf16_path, device="cpu").items()}
            df_hvx = load_q4d_weights(args.dflash2_q4d, dev)
            cat_bf16 = torch.cat([taps_bf16[i] for i in range(5)], dim=-1).to(dev)  # [T, 10240]
            ref_greedy_seq0 = torch.argmax(logits_bf16[:T], dim=-1).tolist()
            def emb_fn(ids): return emb_w_cpu[torch.tensor(ids, dtype=torch.long)].to(dev, dtype=torch.float32)
            def lm_fn(x_): return F.linear(x_.float(), W_lm_bf16.float())
            al_bf16, al_hvx, cos_list = [], [], []
            for p_idx in range(32, T - 9, 16):
                d_b, l_b = run_dflash2_block(df_bf16, cat_bf16[:p_idx], int(inp_ids[0, p_idx]), p_idx, emb_fn, lm_fn)
                d_h, l_h = run_dflash2_block(df_hvx, cat_bf16[:p_idx], int(inp_ids[0, p_idx]), p_idx, emb_fn, lm_fn)
                cs = float(F.cosine_similarity(l_b, l_h, dim=-1).mean().item())
                cos_list.append(cs)
                # Greedy acceptance length against true BF16 argmax targets (+1 bonus token)
                ab = 0
                for j in range(7):
                    if d_b[j] == ref_greedy_seq0[p_idx + j]: ab += 1
                    else: break
                ah = 0
                for j in range(7):
                    if d_h[j] == ref_greedy_seq0[p_idx + j]: ah += 1
                    else: break
                al_bf16.append(ab + 1)
                al_hvx.append(ah + 1)
            results["dflash2"] = {
                "n_blocks": len(al_bf16),
                "mean_al_bf16": round(float(np.mean(al_bf16)), 3),
                "mean_al_hvx_w4q8": round(float(np.mean(al_hvx)), 3),
                "al_ratio": round(float(np.mean(al_hvx) / max(np.mean(al_bf16), 1e-6)), 4),
                "mean_draft_logit_cos": round(float(np.mean(cos_list)), 6),
                "PASS": float(np.mean(al_hvx) / max(np.mean(al_bf16), 1e-6)) >= GATE_MIN_DF2_AL_RATIO,
            }
            print(f"  [DFlash2 real-tap] BF16 AL={results['dflash2']['mean_al_bf16']:.2f} vs HVX W4/Q8 AL={results['dflash2']['mean_al_hvx_w4q8']:.2f} (cos={results['dflash2']['mean_draft_logit_cos']:.5f})")

    for rd in readers.values():
        rd.close()
    results["elapsed_sec"] = round(time.time() - t_start, 1)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[SAVED] {args.out} ({results['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
