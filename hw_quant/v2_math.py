#!/usr/bin/env python3
"""v2_math.py — Clean-Room Apache-2.0 / MIT / BSD-3 Math Primitives for Harmony Quant v2.

Zero GPL / AGPL / LGPL / CC-BY-NC / no-LICENSE source code used; every solver is a
direct clean-room PyTorch implementation of closed-form published optimization math:
  1. `refit_scales_global_h_batched`: Exact simultaneous (U^T H U) s = U^T H w solve
     across B_e experts with per-row strict non-regression guard under full correlated H.
  2. `cd_refine_batched`: Exact monotonic Gauss-Seidel integer coordinate descent under
     full correlated quadratic loss L(u) = (u - w)^T H (u - w) (guaranteed L_new <= L_old!).
  3. `magr_preprocess_gram_batched`: Gram-only per-group l_inf proximal preprocessing
     via exact Moreau / Duchi L1-ball projection + FISTA (`MagR`, arXiv:2406.00800, MIT).
  4. `qep_precompensate`: Closed-form asymmetric cross-layer error propagation
     W*(alpha) = W + alpha W [(X_fp - X_q)^T X_q] (X_q^T X_q + lambda I)^{-1}
     (`QEP`, arXiv:2504.09629, MIT), with relative Frobenius safety clamp.
  5. `blend_gram_eb`: Trace-matched Empirical Bayes shrinkage blending router-conditioned
     g_{t,e}^2-weighted per-expert Gram H_e with high-count pooled Gram H_pool.

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import math
import threading
from typing import Optional, Tuple

import numpy as np
import torch

import colab_quantize_qwen4_hvx as cq

# PyTorch MAGMA batched LU/Cholesky uses non-thread-safe global device state across
# concurrent Python threads hitting different CUDA devices (cudaErrorIllegalAddress 700).
# Serialize GPU linalg solves with explicit device context + stream sync (~0.2 ms/call).
LINALG_LOCK = threading.Lock()


def _safe_linalg_solve(G: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    if G.is_cuda:
        dev = G.device
        with LINALG_LOCK:
            with torch.cuda.device(dev):
                out = torch.linalg.solve(G, rhs)
                torch.cuda.current_stream(dev).synchronize()
                return out
    return torch.linalg.solve(G, rhs)


# =============================================================================
# 1. Exact Quadratic Loss & H-SQNR Helper
# =============================================================================

@torch.no_grad()
def quad_hsqnr_db(W_ref: torch.Tensor, W_hat: torch.Tensor, H: torch.Tensor) -> float:
    """Exact full-correlated H-SQNR = 10 log10(tr(W H W^T) / tr((W-Wh) H (W-Wh)^T)).
    Works for [N, K] with [K, K], or batched [B, N, K] with [B, K, K]."""
    Wf = W_ref.float()
    Ef = Wf - W_hat.float()
    Hf = H.float()
    if Wf.ndim == 2:
        sig = float(((Wf @ Hf) * Wf).sum().item())
        nse = float(((Ef @ Hf) * Ef).sum().item())
    else:
        sig = float((torch.bmm(Wf, Hf) * Wf).sum().item())
        nse = float((torch.bmm(Ef, Hf) * Ef).sum().item())
    return 10.0 * math.log10((sig + 1e-30) / (nse + 1e-30))


# =============================================================================
# 2. Exact Moreau / Duchi L1-Ball Projection & Gram-Only MagR (arXiv:2406.00800)
# =============================================================================

@torch.no_grad()
def prox_linf_group(v: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """Exact prox_{tau ||.||_inf}(v) along last dim (G=64) via Moreau decomposition:
    prox_{tau ||.||_inf}(v) = v - proj_{||.||_1 <= tau}(v).
    v: [..., G], tau: broadcastable nonnegative tensor [..., 1]."""
    G = v.shape[-1]
    av = v.abs()
    l1 = av.sum(dim=-1, keepdim=True)
    need = (l1 > tau) & (tau > 0)
    if not need.any():
        return torch.where(tau > 0, torch.zeros_like(v), v)
    u, _ = torch.sort(av, dim=-1, descending=True)
    cssv = torch.cumsum(u, dim=-1) - tau
    ind = torch.arange(1, G + 1, device=v.device, dtype=v.dtype)
    cond = u > (cssv / ind)
    rho = cond.sum(dim=-1, keepdim=True).clamp(min=1)
    theta = cssv.gather(-1, rho - 1) / rho.to(v.dtype)
    # When l1 > tau, v - sign(v)*max(|v|-theta, 0) == clamp(v, -theta, +theta)
    clipped = v.clamp(min=-theta, max=theta)
    return torch.where(tau <= 0, v, torch.where(l1 <= tau, torch.zeros_like(v), clipped))


@torch.no_grad()
def _power_iter_lmax(H: torch.Tensor, n_iter: int = 16) -> torch.Tensor:
    """Estimate largest eigenvalue of SPD matrix [K, K] or batched [B, K, K]."""
    if H.ndim == 2:
        K = H.shape[0]
        v = torch.ones((K, 1), device=H.device, dtype=torch.float32) / math.sqrt(K)
        for _ in range(n_iter):
            Hv = H @ v
            nrm = Hv.norm().clamp(min=1e-12)
            v = Hv / nrm
        return ((v.T @ (H @ v)).squeeze().clamp(min=1e-12)) * 1.05
    B, K, _ = H.shape
    v = torch.ones((B, K, 1), device=H.device, dtype=torch.float32) / math.sqrt(K)
    for _ in range(n_iter):
        Hv = torch.bmm(H, v)
        nrm = Hv.norm(dim=1, keepdim=True).clamp(min=1e-12)
        v = Hv / nrm
    return (torch.bmm(v.transpose(1, 2), torch.bmm(H, v)).squeeze(-1).squeeze(-1).clamp(min=1e-12)) * 1.05


@torch.no_grad()
def magr_preprocess_gram(
    W_rot: torch.Tensor,
    H_rot: torch.Tensor,
    alpha_rel: float = 0.0,
    n_steps: int = 20,
    group_size: int = 64,
) -> torch.Tensor:
    """Gram-only per-group l_inf shrinkage (MagR, arXiv:2406.00800, MIT):
        min_W  0.5 tr((W - W0) H_rot (W - W0)^T) + alpha sum_{i,g} ||w_{i,g}||_inf
    Scale-invariant alpha: tau_per_group = eta * alpha_rel * mean(diag(H)) * amax(W0_{i,g}).
    Supports W_rot [N, K] with H_rot [K, K], OR batched [B, N, K] with [B, K, K]."""
    if alpha_rel <= 0.0 or n_steps <= 0:
        return W_rot
    W0 = W_rot.float()
    Hf = H_rot.float()
    batched = (W0.ndim == 3)
    if not batched:
        W0 = W0.unsqueeze(0)
        Hf = Hf.unsqueeze(0)
    B, N, K = W0.shape
    ng = K // group_size
    lmax = _power_iter_lmax(Hf, n_iter=16)             # [B]
    eta = (0.90 / lmax).view(B, 1, 1)                  # [B, 1, 1]
    mean_d = torch.diagonal(Hf, dim1=1, dim2=2).mean(dim=1).clamp(min=1e-12)  # [B]
    g_amax = W0.reshape(B, N, ng, group_size).abs().amax(dim=-1, keepdim=True)  # [B, N, ng, 1]
    tau = (eta.view(B, 1, 1, 1) * float(alpha_rel) * mean_d.view(B, 1, 1, 1)) * g_amax

    W = W0.clone()
    Y = W0.clone()
    t_f = 1.0
    for _ in range(n_steps):
        grad = torch.bmm(Y - W0, Hf)
        Z = (Y - eta * grad).reshape(B, N, ng, group_size)
        W_next = prox_linf_group(Z, tau).reshape(B, N, K)
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_f * t_f))
        Y = W_next + ((t_f - 1.0) / t_next) * (W_next - W)
        W = W_next
        t_f = t_next
    return W if batched else W.squeeze(0)


# =============================================================================
# 3. Batched Exact Full-Correlated globalH Scale Refit (0-Regression Guarded)
# =============================================================================

@torch.no_grad()
def refit_scales_global_h_gpu(
    W_orig: torch.Tensor,
    q_gpu: torch.Tensor,
    s_init_f16: torch.Tensor,
    H_rot: torch.Tensor,
    fmt_name: str,
    scale_shifted: bool = True,
    row_chunk: int = 256,
) -> torch.Tensor:
    """Fast GPU-resident simultaneous (U^T H U) s = U^T H w refit for one [N, K] matrix.
    Guarantees strict per-row non-regression in full quadratic loss (W-dq) H (W-dq)^T."""
    if fmt_name == "Q8":
        return s_init_f16
    N, K = W_orig.shape
    ng = K // 64
    bits = cq.FMT_META[fmt_name]["bits"]
    bias = float((1 << bits) - 1)
    shift = cq.FMT_META[fmt_name]["shift"] if scale_shifted else 1.0
    inv_sh = 1.0 / shift
    Hf = H_rot.float()
    H4 = Hf.reshape(ng, 64, ng, 64)
    out_s = torch.empty_like(s_init_f16)
    for r0 in range(0, N, row_chunk):
        r1 = min(r0 + row_chunk, N)
        nr = r1 - r0
        w = W_orig[r0:r1].float()
        ug = (2.0 * q_gpu[r0:r1].float() - bias).reshape(nr, ng, 64)
        wh = (w @ Hf).reshape(nr, ng, 64)
        rhs = (ug * wh).sum(dim=-1)
        uH = torch.einsum("nai,aibj->nabj", ug, H4)
        G = torch.einsum("nabj,nbj->nab", uH, ug)
        dg = torch.diagonal(G, dim1=1, dim2=2)
        eps = dg.mean(dim=1, keepdim=True).clamp(min=1e-12) * 1e-4
        G = G + torch.diag_embed(eps.expand_as(dg))
        try:
            s_star = _safe_linalg_solve(G, rhs.unsqueeze(-1)).squeeze(-1)
        except RuntimeError:
            out_s[r0:r1] = s_init_f16[r0:r1]
            continue
        sh_new = (s_star.clamp(min=0.0) * shift).clamp(max=65500.0).to(torch.float16)
        sh_old = s_init_f16[r0:r1]
        dq_old = (ug * (sh_old.float().unsqueeze(-1) * inv_sh)).reshape(nr, K)
        dq_new = (ug * (sh_new.float().unsqueeze(-1) * inv_sh)).reshape(nr, K)
        eo = w - dq_old
        en = w - dq_new
        lo = ((eo @ Hf) * eo).sum(dim=1)
        ln = ((en @ Hf) * en).sum(dim=1)
        bad = (~torch.isfinite(ln)) | (ln >= lo) | (~torch.isfinite(sh_new.float()).all(dim=1))
        out_s[r0:r1] = torch.where(bad.unsqueeze(1), sh_old, sh_new)
    return out_s


@torch.no_grad()
def refit_scales_global_h_batched(
    W_orig_b: torch.Tensor,
    q_b: torch.Tensor,
    s_init_f16_b: torch.Tensor,
    H_rot_b: torch.Tensor,
    fmt_name: str,
    scale_shifted: bool = True,
) -> torch.Tensor:
    """Batched exact globalH refit across [Be, N, K] with DISTINCT [Be, K, K] Hessians!
    Automatically chunks memory safely for V100 16 GB (< 250 MB transient scratch)."""
    if fmt_name == "Q8":
        return s_init_f16_b
    Be, N, K = W_orig_b.shape
    ng = K // 64
    bits = cq.FMT_META[fmt_name]["bits"]
    bias = float((1 << bits) - 1)
    shift = cq.FMT_META[fmt_name]["shift"] if scale_shifted else 1.0
    inv_sh = 1.0 / shift
    out_b = torch.empty_like(s_init_f16_b)

    if ng <= 8:
        # down_proj (K=512, ng=8): batch ALL Be experts together in row chunks of 512!
        H4 = H_rot_b.float().reshape(Be, ng, 64, ng, 64)
        r_step = 512 if Be <= 16 else 256
        for r0 in range(0, N, r_step):
            r1 = min(r0 + r_step, N)
            nr = r1 - r0
            w = W_orig_b[:, r0:r1, :].float()
            ug = (2.0 * q_b[:, r0:r1, :].float() - bias).reshape(Be, nr, ng, 64)
            wh = torch.bmm(w, H_rot_b.float()).reshape(Be, nr, ng, 64)
            rhs = (ug * wh).sum(dim=-1)  # [Be, nr, 8]
            uH = torch.einsum("enai,eaibj->enabj", ug, H4)
            G = torch.einsum("enabj,enbj->enab", uH, ug)
            dg = torch.diagonal(G, dim1=2, dim2=3)
            eps = dg.mean(dim=2, keepdim=True).clamp(min=1e-12) * 1e-4
            G = G + torch.diag_embed(eps.expand_as(dg))
            try:
                s_star = _safe_linalg_solve(G, rhs.unsqueeze(-1)).squeeze(-1)
            except RuntimeError:
                out_b[:, r0:r1, :] = s_init_f16_b[:, r0:r1, :]
                continue
            sh_new = (s_star.clamp(min=0.0) * shift).clamp(max=65500.0).to(torch.float16)
            sh_old = s_init_f16_b[:, r0:r1, :]
            eo = w - (ug * (sh_old.float().unsqueeze(-1) * inv_sh)).reshape(Be, nr, K)
            en = w - (ug * (sh_new.float().unsqueeze(-1) * inv_sh)).reshape(Be, nr, K)
            lo = (torch.bmm(eo, H_rot_b.float()) * eo).sum(dim=2)
            ln = (torch.bmm(en, H_rot_b.float()) * en).sum(dim=2)
            bad = (~torch.isfinite(ln)) | (ln >= lo) | (~torch.isfinite(sh_new.float()).all(dim=2))
            out_b[:, r0:r1, :] = torch.where(bad.unsqueeze(2), sh_old, sh_new)
        return out_b

    # gate_up (K=2048, ng=32): per-expert call with row_chunk=256 (< 70 MB VRAM)
    for b in range(Be):
        out_b[b] = refit_scales_global_h_gpu(
            W_orig_b[b], q_b[b], s_init_f16_b[b], H_rot_b[b],
            fmt_name, scale_shifted=scale_shifted, row_chunk=256,
        )
    return out_b


# =============================================================================
# 4. Exact Monotonic Quadratic Integer Coordinate Descent (CDQ / Clean-Room GSQ Alt)
# =============================================================================

@torch.no_grad()
def cd_refine_batched(
    W_orig_b: torch.Tensor,
    q_b: torch.Tensor,
    s_f16_b: torch.Tensor,
    H_rot_b: torch.Tensor,
    fmt_name: str,
    n_sweeps: int = 1,
    scale_shifted: bool = True,
) -> torch.Tensor:
    """Exact Gauss-Seidel integer coordinate descent minimizing
        L(q) = tr((dq(q, s) - W_orig) H_rot (dq(q, s) - W_orig)^T)
    with fixed FP16 scales s. Every single column update is guaranteed monotonically
    non-increasing (L_new <= L_old) for EVERY row when H_rot is PSD!
    W_orig_b: [Be, N, K] or [N, K]; H_rot_b: [Be, K, K] or [K, K]."""
    if n_sweeps <= 0 or fmt_name == "Q8":
        return q_b
    batched = (W_orig_b.ndim == 3)
    if not batched:
        W_orig_b = W_orig_b.unsqueeze(0)
        q_b = q_b.unsqueeze(0)
        s_f16_b = s_f16_b.unsqueeze(0)
        H_rot_b = H_rot_b.unsqueeze(0)
    Be, N, K = W_orig_b.shape
    ng = K // 64
    bits = cq.FMT_META[fmt_name]["bits"]
    nlev = 1 << bits
    bias = float(nlev - 1)
    shift = cq.FMT_META[fmt_name]["shift"] if scale_shifted else 1.0
    inv_sh = 1.0 / shift

    Hf = H_rot_b.float()
    hdiag = torch.diagonal(Hf, dim1=1, dim2=2).clamp(min=1e-12)   # [Be, K]
    s_val = s_f16_b.float() * inv_sh                              # [Be, N, ng]
    q_f = q_b.float().clone()
    dq = ((2.0 * q_f - bias).reshape(Be, N, ng, 64) * s_val.unsqueeze(-1)).reshape(Be, N, K)
    # r_H = (dq - W_orig) @ H_rot  [Be, N, K]
    r_H = torch.bmm(dq - W_orig_b.float(), Hf)
    step2 = (2.0 * s_val).clamp(min=0.0)                          # [Be, N, ng]
    nz_s = step2 > 0

    for sw in range(n_sweeps):
        # Alternate forward and backward sweeps for faster convergence!
        cols = range(K) if (sw % 2 == 0) else range(K - 1, -1, -1)
        for j in cols:
            g = j >> 6
            st = step2[:, :, g]                                   # [Be, N]
            denom = (st * hdiag[:, j].unsqueeze(1)).clamp(min=1e-30)
            m = torch.round(-r_H[:, :, j] / denom)
            qj = q_f[:, :, j]
            q_new = torch.where(nz_s[:, :, g], (qj + m).clamp(0.0, float(nlev - 1)), qj)
            dm = q_new - qj
            delta = dm * st                                       # [Be, N] (0 when unchanged)
            q_f[:, :, j] = q_new
            # Exact quadratic residual update without blocking CPU-GPU sync:
            # r_H += delta[:, :, None] * Hf[:, j:j+1, :]
            r_H.baddbmm_(delta.unsqueeze(2), Hf[:, j:j + 1, :])

    out_q = q_f.to(torch.uint8)
    return out_q if batched else out_q.squeeze(0)


@torch.no_grad()
def dequant_from_qs_gpu(
    q_t: torch.Tensor, s_f16: torch.Tensor, fmt_name: str, scale_shifted: bool = True
) -> torch.Tensor:
    """Fast GPU dequantization directly from (q, s_f16) matching pack_matrix/dequant_matrix_py."""
    shift = cq.FMT_META[fmt_name]["shift"] if scale_shifted else 1.0
    inv_sh = 1.0 / shift
    orig = q_t.shape
    K = orig[-1]
    ng = K // 64
    s = (s_f16.float() * inv_sh).unsqueeze(-1)
    if fmt_name == "Q8":
        return (q_t.float().reshape(*orig[:-1], ng, 64) * s).reshape(orig)
    bias = float((1 << cq.FMT_META[fmt_name]["bits"]) - 1)
    return ((2.0 * q_t.float() - bias).reshape(*orig[:-1], ng, 64) * s).reshape(orig)


# =============================================================================
# 5. Full v2 Batched Quantizer (MagR -> GPTQ -> globalH -> CD -> globalH)
# =============================================================================

@torch.no_grad()
def quantize_v2_single(
    W_orig_rot: torch.Tensor,
    H_rot: torch.Tensor,
    Hinv_tup: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    fmt_name: str,
    *,
    magr_alpha: float = 0.0,
    magr_steps: int = 20,
    do_global_h: bool = True,
    cd_sweeps: int = 0,
    scale_shifted: bool = True,
    row_chunk: int = 8192,
) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Single-matrix [N, K] Harmony v2 quantizer returning (q_np, s_u16_np, W_dq_gpu)."""
    Hinv, hdiag, dead = Hinv_tup
    W_in = magr_preprocess_gram(W_orig_rot, H_rot, magr_alpha, magr_steps) if (magr_alpha > 0 and fmt_name != "Q8") else W_orig_rot
    q_np, s_u16, _, _ = cq.quantize_gptq(W_in, Hinv, hdiag, dead, fmt_name, row_chunk=row_chunk, scale_shifted=scale_shifted)
    if fmt_name == "Q8" or (not do_global_h and cd_sweeps <= 0):
        q_g = torch.from_numpy(q_np).to(H_rot.device)
        s_g = torch.from_numpy(s_u16.view(np.float16).copy()).to(H_rot.device)
        return q_np, s_u16, dequant_from_qs_gpu(q_g, s_g, fmt_name, scale_shifted)

    dev = H_rot.device
    q_g = torch.from_numpy(q_np).to(dev)
    s_g = torch.from_numpy(s_u16.view(np.float16).copy()).to(dev)
    W_ref = W_orig_rot.to(dev, dtype=torch.float32)
    if do_global_h:
        s_g = refit_scales_global_h_gpu(W_ref, q_g, s_g, H_rot, fmt_name, scale_shifted=scale_shifted)
    if cd_sweeps > 0:
        for _ in range(cd_sweeps):
            q_g = cd_refine_batched(W_ref, q_g, s_g, H_rot, fmt_name, n_sweeps=1, scale_shifted=scale_shifted)
            if do_global_h:
                s_g = refit_scales_global_h_gpu(W_ref, q_g, s_g, H_rot, fmt_name, scale_shifted=scale_shifted)
    dq = dequant_from_qs_gpu(q_g, s_g, fmt_name, scale_shifted)
    return q_g.cpu().numpy(), s_g.view(torch.uint16).cpu().numpy(), dq


@torch.no_grad()
def quantize_v2_batched(
    W_orig_rot_b: torch.Tensor,
    H_rot_b: torch.Tensor,
    Hinv_b: torch.Tensor,
    hdiag_b: torch.Tensor,
    dead_b: torch.Tensor,
    fmt_name: str,
    *,
    magr_alpha: float = 0.0,
    magr_steps: int = 20,
    do_global_h: bool = True,
    cd_sweeps: int = 0,
    scale_shifted: bool = True,
) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Batched [Be, N, K] Harmony v2 quantizer with DISTINCT per-expert [Be, K, K] Grams!
    Returns (q_np [Be,N,K], s_u16_np [Be,N,ng], dq_gpu [Be,N,K])."""
    dev = H_rot_b.device
    W_ref = W_orig_rot_b.to(dev, dtype=torch.float32)
    W_in = magr_preprocess_gram(W_ref, H_rot_b, magr_alpha, magr_steps) if (magr_alpha > 0 and fmt_name != "Q8") else W_ref
    q_np, s_u16, _, _ = cq.quantize_gptq_batched_bmm(W_in, Hinv_b, hdiag_b, dead_b, fmt_name, scale_shifted=scale_shifted)
    q_g = torch.from_numpy(q_np).to(dev)
    s_g = torch.from_numpy(s_u16.view(np.float16).copy()).to(dev)
    if fmt_name != "Q8":
        if do_global_h:
            s_g = refit_scales_global_h_batched(W_ref, q_g, s_g, H_rot_b, fmt_name, scale_shifted=scale_shifted)
        if cd_sweeps > 0:
            for _ in range(cd_sweeps):
                q_g = cd_refine_batched(W_ref, q_g, s_g, H_rot_b, fmt_name, n_sweeps=1, scale_shifted=scale_shifted)
                if do_global_h:
                    s_g = refit_scales_global_h_batched(W_ref, q_g, s_g, H_rot_b, fmt_name, scale_shifted=scale_shifted)
    dq = dequant_from_qs_gpu(q_g, s_g, fmt_name, scale_shifted)
    return q_g.cpu().numpy(), s_g.view(torch.uint16).cpu().numpy(), dq


# =============================================================================
# 6. Empirical Bayes Gram Shrinkage & QEP Pre-Compensation (arXiv:2504.09629)
# =============================================================================

@torch.no_grad()
def blend_gram_eb(
    H_emp: Optional[torch.Tensor],
    n_emp: float,
    H_prior: torch.Tensor,
    k_shrink: float = 1024.0,
) -> torch.Tensor:
    """Trace-matched Empirical Bayes shrinkage:
        H_out = (1 - w) * H_prior_norm + w * H_emp_norm,  w = n_emp / (n_emp + k_shrink)
    Both normalized to mean(diag) == 1.0 so ridge damping and trace scale stay uniform!"""
    K = H_prior.shape[0]
    hp = H_prior.float()
    tp = torch.diagonal(hp).mean().clamp(min=1e-12)
    hp_n = hp / tp
    if H_emp is None or n_emp <= 0.0 or not math.isfinite(k_shrink):
        return hp_n
    he = H_emp.float()
    te = torch.diagonal(he).mean()
    if float(te.item()) <= 1e-12 or not torch.isfinite(he).all():
        return hp_n
    he_n = he / te
    w = 1.0 if k_shrink <= 0.0 else (float(n_emp) / (float(n_emp) + float(k_shrink)))
    return ((1.0 - w) * hp_n + w * he_n).contiguous()


@torch.no_grad()
def qep_precompensate(
    W: torch.Tensor,
    C_err: torch.Tensor,
    H_q: torch.Tensor,
    alpha: float = 0.5,
    ridge_frac: float = 0.05,
    max_rel_shift: float = 0.15,
) -> Tuple[torch.Tensor, float]:
    """Closed-form QEP asymmetric cross-layer pre-compensation (arXiv:2504.09629, MIT):
        Given F.linear(x, W) = x W^T, E_x = X_fp - X_q, C_err = E_x^T X_q [K, K],
        H_q = X_q^T X_q [K, K]:
            W*(alpha) = W + alpha * W @ C_err @ (H_q + lambda I)^{-1}
    Works identically in unrotated OR orthogonal FWHT-64 rotated coordinates!
    Returns (W_star, rel_frob_shift)."""
    if alpha <= 0.0:
        return W, 0.0
    K = H_q.shape[0]
    Hf = H_q.float().clone()
    mean_d = torch.diagonal(Hf).mean().clamp(min=1e-12)
    idx = torch.arange(K, device=Hf.device)
    Hf[idx, idx] += float(ridge_frac) * mean_d
    # Solve (H_q + lam I) M = C_err^T  =>  M^T = C_err (H_q + lam I)^{-1}
    try:
        if Hf.is_cuda:
            dev = Hf.device
            with LINALG_LOCK:
                with torch.cuda.device(dev):
                    L = torch.linalg.cholesky(Hf)
                    M = torch.cholesky_solve(C_err.float().T, L)
                    torch.cuda.current_stream(dev).synchronize()
        else:
            L = torch.linalg.cholesky(Hf)
            M = torch.cholesky_solve(C_err.float().T, L)
        P = M.T  # [K, K]
    except RuntimeError:
        return W, 0.0
    if not torch.isfinite(P).all():
        return W, 0.0
    Wf = W.float()
    dW = float(alpha) * (Wf @ P)
    w_nrm = float(Wf.norm().item())
    dw_nrm = float(dW.norm().item())
    rel = dw_nrm / max(w_nrm, 1e-12)
    if not math.isfinite(rel):
        return W, 0.0
    if rel > max_rel_shift:
        dW = dW * (max_rel_shift / rel)
        rel = max_rel_shift
    return Wf + dW, rel


def run_selftest() -> None:
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 1. prox_linf_group exact Moreau check (l1-proj residual <= tau)
    v = torch.randn(32, 64, device=dev)
    tau = torch.full((32, 1), 3.5, device=dev)
    px = prox_linf_group(v, tau)
    l1_res = (v - px).abs().sum(dim=-1)
    assert float((l1_res - 3.5).clamp(min=0).max().item()) < 1e-4, l1_res.max()
    # 2. Correlated H: verify globalH & CD monotonically improve H-SQNR on W3 & W4
    X = torch.randn(512, 512, device=dev)
    X[:, :16] *= 5.0
    H = (X.T @ X) / 512.0
    W = torch.randn(128, 512, device=dev) * 0.05
    W[:, :8] *= 4.0
    Wr = cq.apply_fwht(W, 64, False)
    Hr = cq.rotate_gram_fwht(H, 64, False)
    hp = cq.prepare_hinv(Hr)
    for fmt in ("W4", "W3"):
        _, _, dq0 = quantize_v2_single(Wr, Hr, hp, fmt, do_global_h=False, cd_sweeps=0)
        _, _, dq1 = quantize_v2_single(Wr, Hr, hp, fmt, do_global_h=True, cd_sweeps=0)
        _, _, dq2 = quantize_v2_single(Wr, Hr, hp, fmt, do_global_h=True, cd_sweeps=1)
        _, _, dq3 = quantize_v2_single(Wr, Hr, hp, fmt, do_global_h=True, cd_sweeps=2)
        d0, d1, d2, d3 = [quad_hsqnr_db(Wr, d, Hr) for d in (dq0, dq1, dq2, dq3)]
        print(f"  [selftest {fmt}] GPTQ={d0:.3f} -> +globalH={d1:.3f} -> +CD1={d2:.3f} -> +CD2={d3:.3f} dB")
        assert d1 >= d0 - 1e-4 and d2 >= d1 - 1e-4 and d3 >= d2 - 1e-4
    # 3. Verify batched matches single
    Wb = Wr.unsqueeze(0).repeat(2, 1, 1)
    Hb = Hr.unsqueeze(0).repeat(2, 1, 1)
    qb, sb, dqb = quantize_v2_batched(
        Wb, Hb, hp[0].unsqueeze(0).repeat(2, 1, 1),
        hp[1].unsqueeze(0).repeat(2, 1), hp[2].unsqueeze(0).repeat(2, 1),
        "W3", do_global_h=True, cd_sweeps=1,
    )
    assert abs(quad_hsqnr_db(Wr, dqb[0], Hr) - quad_hsqnr_db(Wr, dq2, Hr)) < 0.02
    # 4. QEP exact recovery on linear shift X_q = X_fp @ A
    X_fp = torch.randn(1024, 128, device=dev)
    A = torch.eye(128, device=dev) + 0.05 * torch.randn(128, 128, device=dev)
    X_q = X_fp @ A
    Wq = torch.randn(64, 128, device=dev)
    C_err = (X_fp - X_q).T @ X_q
    H_q = X_q.T @ X_q
    W_star, rel = qep_precompensate(Wq, C_err, H_q, alpha=1.0, ridge_frac=1e-4, max_rel_shift=1.0)
    err_before = (X_q @ Wq.T - X_fp @ Wq.T).pow(2).mean().item()
    err_after = (X_q @ W_star.T - X_fp @ Wq.T).pow(2).mean().item()
    print(f"  [selftest QEP] rel={rel:.3f} err {err_before:.4e} -> {err_after:.4e} ({err_before/err_after:.0f}x drop!)")
    assert err_after < err_before * 1e-3
    print("[PASS] v2_math.py self-test OK!")


if __name__ == "__main__":
    run_selftest()
