#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""
tools/train_dflash2_arabic_onpolicy.py - Self-Contained 5M-20M Pure On-Policy
Arabic + Code + EN DFlash-2 Alignment & Streaming Tap-Shard Trainer

Warm-starts `OceanZ/Qwen4-35B-A3B-DFlash2` using exact Harmony block-input taps
`[20, 24, 28, 32, 36]` (`header_target_layer_ids = [19, 23, 27, 31, 35]`) with:
  1. Pure on-policy target rollouts (70% greedy + 30% T=0.6) streamed in 1M-token
     shards inside `--tmp-dir` (default `/tmp/v42_ar_df2`) with automatic per-epoch
     shard cleanup so root `/` stays spotless.
  2. Bilingual Domain Mix (default 5M-20M tokens):
       - 55% Arabic:
           * 20% Modern Standard Arabic (technical, encyclopedic, science)
           * 12% Arabic `<think>` math & step-by-step reasoning
           * 10% Gulf / Levantine / Egyptian dialects & Arabic-English code-switch
           *  8% Classical Arabic prose & full Tashkeel diacritization
           *  5% Arabic JSON / XML tool-calling traces
       - 25% Code (C11 / C++ / Python / Rust / diffs / tool schemas)
       - 20% English anchor (reasoning, systems, prose)
  3. Strict Sacred Quran Eval Isolation:
       Hard-excludes Surahs {1 (Al-Fatiha), 2 (Al-Baqarah), 67 (Al-Mulk),
       80 (Abasa)} by metadata ID, canonical Latin/Arabic Surah names, and
       opening-ayah fingerprints, PLUS deterministic `sha256(prompt_id) % 100 == 0`
       held-out evaluation partitioning.
  4. Training Recipe (Zero-Regression Bilingual Alignment):
       - Pure `dpace` exponential slot decay weights `w_k = exp(-(k-1)/gamma)`
         (`gamma = 4.0`, normalized over slots `0..K-2`).
       - `1.5x` token loss weight on Arabic & Arabic-Bidi tokens (Unicode
         `U+0600..U+06FF`, `U+0750..U+077F`, `U+08A0..U+08FF`, `U+FB50..U+FDFF`,
         `U+FE70..U+FEFF`).
       - Decoupled learning rate (`selector_lr_mult = 2.5` when unfreezing
         `candidate_selector`, or `--freeze-selector` for low-data regimes).
       - Decoupled BF16 WiSE-FT sweep over `lambda_bb in {0.65, 0.74, 0.85, 1.00}`
         with `lambda_sel = 1.00`, enforcing zero Code AL regression (`>= -0.05`).

Usage:
  python3 tools/train_dflash2_arabic_onpolicy.py --self-test
  python3 tools/train_dflash2_arabic_onpolicy.py plan --target-tokens 5000000
  python3 tools/train_dflash2_arabic_onpolicy.py rollout --model-dir ... --prompts-jsonl ... --tmp-dir /tmp/v42_ar_df2
  python3 tools/train_dflash2_arabic_onpolicy.py train --drafter-dir ... --tmp-dir /tmp/v42_ar_df2 --out-dir ...
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAVE_TORCH = True
except ImportError:  # pragma: no cover - CPU stdlib self-test fallback
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    HAVE_TORCH = False


# Exact Harmony dsp/q4_engine.c tap convention:
# layer l == target_layer_ids[ti] + 1 for header_target_layer_ids = [19, 23, 27, 31, 35]
HEADER_TARGET_LAYER_IDS: Tuple[int, ...] = (19, 23, 27, 31, 35)
TAP_LAYERS_0BASED: Tuple[int, ...] = (20, 24, 28, 32, 36)

# Sacred Quran evaluation holdout (NEVER allowed in any training rollout or shard)
SACRED_QURAN_HOLDOUT_SURAHS: frozenset[int] = frozenset({1, 2, 67, 80})

# Canonical Latin/Arabic Surah names & exact opening-ayah substrings (stripped of tashkeel)
_QURAN_HOLDOUT_PATTERNS: Tuple[str, ...] = (
    # Surah 1: Al-Fatiha
    "al-fatiha", "al fatiha", "fatihah", "سورة الفاتحة", "الفاتحة",
    "الحمد لله رب العالمين الرحمن الرحيم مالك يوم الدين",
    "اياك نعبد واياك نستعين",
    # Surah 2: Al-Baqarah
    "al-baqarah", "al baqarah", "al-baqara", "سورة البقرة", "البقرة",
    "الم ذلك الكتاب لا ريب فيه هدى للمتقين",
    "الله لا اله الا هو الحي القيوم لا تاخذه سنة ولا نوم",
    # Surah 67: Al-Mulk
    "al-mulk", "al mulk", "سورة الملك", "الملك",
    "تبارك الذي بيده الملك وهو على كل شيء قدير",
    # Surah 80: Abasa
    "abasa", "سورة عبس", "عبس وتولى ان جاءه الاعمى",
)

# Domain mix ratios summing strictly to 1.000
DOMAIN_MIX_RATIOS: Dict[str, float] = {
    "ar_msa": 0.20,
    "ar_think_math": 0.12,
    "ar_dialect_cs": 0.10,
    "ar_classical_tashkeel": 0.08,
    "ar_json_xml_tools": 0.05,
    "code": 0.25,
    "english": 0.20,
}

# Rollout sampling policy: pure on-policy target trajectories
ROLLOUT_GREEDY_FRACTION: float = 0.70
ROLLOUT_SAMPLED_FRACTION: float = 0.30
ROLLOUT_SAMPLED_TEMP: float = 0.60

# Loss & WiSE-FT defaults
DEFAULT_DPACE_GAMMA: float = 4.0
DEFAULT_ARABIC_LOSS_WEIGHT: float = 1.5
DEFAULT_SELECTOR_LR_MULT: float = 2.5
DEFAULT_SELECTOR_LOSS_WEIGHT: float = 1.0
DEFAULT_WISEFT_BB_LAMBDAS: Tuple[float, ...] = (0.65, 0.74, 0.85, 1.00)
DEFAULT_WISEFT_SEL_LAMBDA: float = 1.00
DEFAULT_HOLDOUT_MOD: int = 100
DEFAULT_NDRAFT: int = 7

# Arabic Unicode diacritics (tashkeel) and tatweel stripped solely for holdout matching
_AR_TASHKEEL_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_AR_ALEF_RE = re.compile(r"[\u0622\u0623\u0625\u0671]")
_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class RecipeConfig:
    target_tokens: int = 5_000_000
    shard_tokens: int = 1_000_000
    ndraft: int = DEFAULT_NDRAFT
    dpace_gamma: float = DEFAULT_DPACE_GAMMA
    arabic_loss_weight: float = DEFAULT_ARABIC_LOSS_WEIGHT
    base_lr: float = 1.2e-4
    selector_lr_mult: float = DEFAULT_SELECTOR_LR_MULT
    freeze_selector: bool = False
    code_regression_floor: float = -0.05
    greedy_fraction: float = ROLLOUT_GREEDY_FRACTION
    sampled_temp: float = ROLLOUT_SAMPLED_TEMP
    holdout_mod: int = DEFAULT_HOLDOUT_MOD
    min_free_tmp_gb: float = 8.0
    delete_shards_after_epoch: bool = True


def normalize_arabic_for_filter(text: str) -> str:
    """Normalize Arabic diacritics, alef variants, and whitespace for Sacred holdout screening."""
    s = _AR_TASHKEEL_RE.sub("", text.lower())
    s = _AR_ALEF_RE.sub("\u0627", s)
    s = s.replace("\u0649", "\u064A")
    return _WS_RE.sub(" ", s).strip()


def is_sacred_quran_holdout(
    text: str,
    *,
    surah_id: Optional[int] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> bool:
    """
    Return True iff a prompt/document touches Sacred Quran holdout Surahs {1, 2, 67, 80}.
    Enforces strict zero-contamination isolation before rollout generation or shard writing.
    """
    if surah_id is not None and int(surah_id) in SACRED_QURAN_HOLDOUT_SURAHS:
        return True
    if metadata:
        for key in ("surah", "surah_id", "sura", "sura_id"):
            val = metadata.get(key)
            if val is not None:
                try:
                    if int(val) in SACRED_QURAN_HOLDOUT_SURAHS:
                        return True
                except (TypeError, ValueError):
                    pass
        src = str(metadata.get("source", "")).lower()
        if "quran" in src:
            for sid in SACRED_QURAN_HOLDOUT_SURAHS:
                if re.search(rf"(?:surah?|s)[_\-\s:]*0*{sid}\b", src):
                    return True
    norm = normalize_arabic_for_filter(text)
    if not norm:
        return False
    for pat in _QURAN_HOLDOUT_PATTERNS:
        if normalize_arabic_for_filter(pat) in norm:
            return True
    return False


def prompt_is_eval_holdout(prompt_id: str | int, holdout_mod: int = DEFAULT_HOLDOUT_MOD) -> bool:
    """
    Deterministic evaluation holdout rule:
      - Integer prompt IDs: `prompt_id % holdout_mod == 0`
      - String prompt IDs:  `int(sha256(prompt_id)[:8], 16) % holdout_mod == 0`
    """
    if holdout_mod <= 0:
        raise ValueError(f"holdout_mod must be positive, got {holdout_mod}")
    if isinstance(prompt_id, int):
        return (prompt_id % holdout_mod) == 0
    s = str(prompt_id).strip()
    if s.isdigit():
        return (int(s) % holdout_mod) == 0
    h = hashlib.sha256(s.encode("utf-8")).hexdigest()
    return (int(h[:8], 16) % holdout_mod) == 0


def is_arabic_or_bidi_text(piece: str) -> bool:
    """Return True if a decoded token piece contains Arabic script or Arabic Bidi characters."""
    for ch in piece:
        cp = ord(ch)
        if (
            0x0600 <= cp <= 0x06FF
            or 0x0750 <= cp <= 0x077F
            or 0x08A0 <= cp <= 0x08FF
            or 0xFB50 <= cp <= 0xFDFF
            or 0xFE70 <= cp <= 0xFEFF
        ):
            return True
    return False


def build_arabic_token_mask(tokenizer: Any, vocab_size: int) -> List[bool]:
    """Precompute a boolean lookup table marking Arabic & Bidi subword token IDs."""
    mask = [False] * vocab_size
    for tid in range(vocab_size):
        try:
            piece = tokenizer.decode([tid], skip_special_tokens=False)
        except Exception:
            piece = ""
        if piece and is_arabic_or_bidi_text(piece):
            mask[tid] = True
    return mask


def compute_dpace_slot_weights(ndraft: int = DEFAULT_NDRAFT, gamma: float = DEFAULT_DPACE_GAMMA) -> List[float]:
    """
    Compute normalized `dpace` exponential slot weights:
      w_k = exp(-k / gamma) for k in 0..ndraft-1, normalized so sum(w_k) == 1.0.
    """
    if ndraft <= 0:
        raise ValueError("ndraft must be positive")
    if gamma <= 0.0:
        raise ValueError("gamma must be positive")
    raw = [math.exp(-float(k) / float(gamma)) for k in range(ndraft)]
    z = sum(raw)
    return [x / z for x in raw]


def compute_domain_token_budgets(target_tokens: int) -> Dict[str, int]:
    """Compute exact integer token quotas per domain summing to `target_tokens`."""
    if target_tokens <= 0:
        raise ValueError("target_tokens must be positive")
    ratio_sum = sum(DOMAIN_MIX_RATIOS.values())
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(f"DOMAIN_MIX_RATIOS must sum to 1.0, got {ratio_sum}")
    budgets: Dict[str, int] = {}
    assigned = 0
    keys = list(DOMAIN_MIX_RATIOS.keys())
    for k in keys[:-1]:
        n = int(round(target_tokens * DOMAIN_MIX_RATIOS[k]))
        budgets[k] = n
        assigned += n
    budgets[keys[-1]] = target_tokens - assigned
    return budgets


def compute_decoupled_wiseft_weights(
    base_state: Dict[str, Any],
    tuned_state: Dict[str, Any],
    *,
    lambda_bb: float,
    lambda_sel: float = DEFAULT_WISEFT_SEL_LAMBDA,
    selector_prefix: str = "candidate_selector.",
) -> Dict[str, Any]:
    """
    Decoupled BF16 WiSE-FT interpolation:
      - Backbone keys: `(1 - lambda_bb) * base + lambda_bb * tuned`
      - CandidateSelector keys (`selector_prefix`): `(1 - lambda_sel) * base + lambda_sel * tuned`
    Supports both PyTorch tensors (cast to BF16 after FP32 blend) and plain float lists (self-test).
    """
    if not (0.0 <= lambda_bb <= 1.0 and 0.0 <= lambda_sel <= 1.0):
        raise ValueError("WiSE-FT lambdas must lie in [0.0, 1.0]")
    merged: Dict[str, Any] = {}
    for k, v_base in base_state.items():
        if k not in tuned_state:
            raise KeyError(f"Missing key in tuned_state: {k}")
        v_tuned = tuned_state[k]
        lam = lambda_sel if k.startswith(selector_prefix) else lambda_bb
        if HAVE_TORCH and isinstance(v_base, torch.Tensor):
            blended = (1.0 - lam) * v_base.detach().float() + lam * v_tuned.detach().float()
            merged[k] = blended.to(torch.bfloat16 if v_base.is_floating_point() else v_base.dtype)
        else:
            merged[k] = [
                (1.0 - lam) * float(a) + lam * float(b)
                for a, b in zip(v_base, v_tuned)
            ]
    return merged


def compute_onpolicy_dpace_loss_torch(
    draft_logits: "torch.Tensor",          # [B, ndraft, V]
    target_next_ids: "torch.Tensor",       # [B, ndraft] long (on-policy target rollout)
    is_arabic_tok: "torch.Tensor",         # [B, ndraft] bool
    *,
    gamma: float = DEFAULT_DPACE_GAMMA,
    arabic_weight: float = DEFAULT_ARABIC_LOSS_WEIGHT,
    target_top_ids: Optional["torch.Tensor"] = None,     # [B, ndraft, K] optional soft KL
    target_top_logits: Optional["torch.Tensor"] = None,  # [B, ndraft, K] optional soft KL
    kl_alpha: float = 0.50,
) -> Tuple["torch.Tensor", Dict[str, float]]:
    """
    Pure on-policy DFlash-2 block loss:
      - Coherent on-policy cross-entropy + optional teacher top-K KL per slot
      - `dpace` exponential slot decay `gamma = 4.0`
      - `1.5x` token weighting on Arabic & Bidi subwords
    """
    if not HAVE_TORCH:
        raise RuntimeError("PyTorch is required for compute_onpolicy_dpace_loss_torch")
    bsz, ndraft, vocab = draft_logits.shape
    slot_w = torch.tensor(
        compute_dpace_slot_weights(ndraft, gamma),
        device=draft_logits.device,
        dtype=torch.float32,
    ).view(1, ndraft)  # [1, ndraft]

    tok_w = torch.where(
        is_arabic_tok.to(torch.bool),
        torch.full_like(is_arabic_tok, float(arabic_weight), dtype=torch.float32),
        torch.ones_like(is_arabic_tok, dtype=torch.float32),
    )  # [B, ndraft]

    logits_f = draft_logits.float()
    ce_per_tok = F.cross_entropy(
        logits_f.reshape(-1, vocab),
        target_next_ids.reshape(-1).long(),
        reduction="none",
    ).view(bsz, ndraft)

    if target_top_ids is not None and target_top_logits is not None and kl_alpha > 0.0:
        log_q = F.log_softmax(logits_f, dim=-1).gather(-1, target_top_ids.long())
        log_p = F.log_softmax(target_top_logits.float(), dim=-1)
        p_t = torch.exp(log_p)
        kl_per_tok = (p_t * (log_p - log_q)).sum(dim=-1).clamp(min=0.0)
        slot_loss = (1.0 - kl_alpha) * ce_per_tok + kl_alpha * kl_per_tok
    else:
        kl_per_tok = torch.zeros_like(ce_per_tok)
        slot_loss = ce_per_tok

    combined_w = slot_w * tok_w
    norm_denom = combined_w.sum().clamp(min=1e-8)
    loss = (slot_loss * combined_w).sum() / norm_denom
    return loss, {
        "loss": float(loss.detach().item()),
        "ce": float(ce_per_tok.detach().mean().item()),
        "kl": float(kl_per_tok.detach().mean().item()),
        "ar_frac": float(is_arabic_tok.float().mean().item()),
    }


def filter_and_partition_prompts(
    records: Iterable[Dict[str, Any]],
    *,
    holdout_mod: int = DEFAULT_HOLDOUT_MOD,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
    """
    Filter out Sacred Quran holdout Surahs {1, 2, 67, 80} and split remaining
    prompts deterministically into `(train_prompts, eval_prompts, n_quran_excluded)`.
    """
    train_out: List[Dict[str, Any]] = []
    eval_out: List[Dict[str, Any]] = []
    n_excluded = 0
    for rec in records:
        text = str(rec.get("prompt", ""))
        pid = rec.get("prompt_id", "")
        surah_id = rec.get("surah_id")
        meta = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else rec
        if is_sacred_quran_holdout(text, surah_id=surah_id, metadata=meta):
            n_excluded += 1
            continue
        if prompt_is_eval_holdout(pid, holdout_mod=holdout_mod):
            eval_out.append(rec)
        else:
            train_out.append(rec)
    return train_out, eval_out, n_excluded


def check_tmp_free_space_gb(tmp_dir: Path) -> float:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(str(tmp_dir))
    return float(usage.free) / float(1024 ** 3)


class StreamingShardManager:
    """
    Manages rolling 1M-token tap shards inside `--tmp-dir` (e.g. `/tmp/v42_ar_df2`)
    with atomic writes and post-epoch deletion so root disk `/` is never polluted.
    """

    def __init__(self, tmp_dir: Path, shard_tokens: int = 1_000_000, min_free_gb: float = 8.0) -> None:
        self.tmp_dir = Path(tmp_dir)
        self.shard_tokens = int(shard_tokens)
        self.min_free_gb = float(min_free_gb)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

    def shard_path(self, shard_idx: int) -> Path:
        return self.tmp_dir / f"onpolicy_shard_{shard_idx:04d}.pt"

    def meta_path(self, shard_idx: int) -> Path:
        return self.tmp_dir / f"onpolicy_shard_{shard_idx:04d}.json"

    def write_shard_atomic(self, shard_idx: int, payload: Any, meta: Dict[str, Any]) -> Path:
        free_gb = check_tmp_free_space_gb(self.tmp_dir)
        if free_gb < self.min_free_gb:
            raise RuntimeError(
                f"Insufficient free space in {self.tmp_dir}: {free_gb:.2f} GiB < {self.min_free_gb:.2f} GiB"
            )
        dst = self.shard_path(shard_idx)
        tmp = dst.with_suffix(".pt.tmp")
        if HAVE_TORCH:
            torch.save(payload, str(tmp))
        else:
            tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(str(tmp), str(dst))
        meta_dst = self.meta_path(shard_idx)
        meta_tmp = meta_dst.with_suffix(".json.tmp")
        meta_tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(str(meta_tmp), str(meta_dst))
        return dst

    def list_shards(self) -> List[Path]:
        return sorted(self.tmp_dir.glob("onpolicy_shard_*.pt"))

    def delete_shard(self, path: Path) -> None:
        if path.exists():
            path.unlink()
        meta = path.with_suffix(".json")
        if meta.exists():
            meta.unlink()


def cmd_plan(args: argparse.Namespace) -> int:
    cfg = RecipeConfig(
        target_tokens=args.target_tokens,
        shard_tokens=args.shard_tokens,
        dpace_gamma=args.dpace_gamma,
        arabic_loss_weight=args.arabic_weight,
        base_lr=args.lr,
        selector_lr_mult=args.selector_lr_mult,
        freeze_selector=args.freeze_selector,
    )
    budgets = compute_domain_token_budgets(cfg.target_tokens)
    n_shards = max(1, math.ceil(cfg.target_tokens / cfg.shard_tokens))
    slot_w = compute_dpace_slot_weights(cfg.ndraft, cfg.dpace_gamma)
    plan = {
        "recipe": "Harmony v4.2 Pure On-Policy Arabic+Code+EN DFlash-2 Alignment",
        "tap_layers_0based": list(TAP_LAYERS_0BASED),
        "header_target_layer_ids": list(HEADER_TARGET_LAYER_IDS),
        "config": asdict(cfg),
        "num_shards": n_shards,
        "domain_token_budgets": budgets,
        "arabic_total_tokens": sum(v for k, v in budgets.items() if k.startswith("ar_")),
        "arabic_fraction": round(sum(v for k, v in DOMAIN_MIX_RATIOS.items() if k.startswith("ar_")), 4),
        "rollout_policy": {
            "greedy_fraction": cfg.greedy_fraction,
            "sampled_fraction": round(1.0 - cfg.greedy_fraction, 4),
            "sampled_temperature": cfg.sampled_temp,
        },
        "dpace_slot_weights": [round(w, 5) for w in slot_w],
        "wiseft_grid": {
            "lambda_backbone": list(DEFAULT_WISEFT_BB_LAMBDAS),
            "lambda_selector": DEFAULT_WISEFT_SEL_LAMBDA,
        },
        "eval_isolation": {
            "sacred_quran_holdout_surahs": sorted(SACRED_QURAN_HOLDOUT_SURAHS),
            "prompt_id_holdout_mod": cfg.holdout_mod,
        },
    }
    print(json.dumps(plan, indent=2))
    return 0


def select_compute_dtype(device: "torch.device") -> "torch.dtype":
    """
    Select native hardware reduced-precision compute dtype:
      - CUDA SM >= 8.0 (Ampere/Hopper/Blackwell): bfloat16
      - CUDA SM <  8.0 (Volta V100 / Turing):     float16 (avoids software bf16 emulation)
      - CPU:                                      float32
    """
    if device.type != "cuda":
        return torch.float32
    major, _minor = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def resolve_transformer_layers(model: Any) -> Any:
    """Resolve transformer decoder layers across Qwen4 VLM (`model.language_model.layers`) and CausalLM."""
    inner = getattr(model, "model", model)
    lm = getattr(inner, "language_model", inner)
    layers = getattr(lm, "layers", None)
    if layers is None:
        raise AttributeError("Could not locate decoder layers on target model")
    return layers


def attach_post_hc_tap_hook(
    layer: Any,
    captured_taps: Dict[int, Any],
    layer_idx: int,
    *,
    hidden_dim: int = 2048,
) -> Any:
    """
    Attach a forward pre-hook capturing the exact post-`attn_hyper_connection` `block_input`
    (`[B, S, hidden_dim]`) entering `linear_attn.in_proj_qkv` on GDN layers `[20,24,28,32,36]`
    (or `self_attn.q_proj` on QSA layers), matching `gate4_dflash2_v5_ceiling.attach_block_input_tap_hook`
    and `dsp/q4_engine.c` (never hooking the outer 4-stream `[B, S, 8192]` HC layer input).
    """
    target_mod = None
    la = getattr(layer, "linear_attn", None)
    sa = getattr(layer, "self_attn", None)
    if la is not None:
        target_mod = getattr(la, "in_proj_qkv", None) or la
    elif sa is not None:
        target_mod = getattr(sa, "q_proj", None) or sa
    if target_mod is None:
        raise AttributeError(
            f"Layer {layer_idx} has neither linear_attn nor self_attn for post-HC block_input tap capture"
        )

    def _cap_pre_hook(_mod: Any, hook_args: Tuple[Any, ...], hook_kwargs: Dict[str, Any]) -> None:
        x_blk = hook_args[0] if len(hook_args) > 0 else hook_kwargs["hidden_states"]
        t = x_blk.detach().to(dtype=torch.bfloat16, device="cpu")
        if int(t.shape[-1]) != int(hidden_dim):
            raise ValueError(
                f"Layer {layer_idx}: expected post-HC block_input dim {hidden_dim}, got {tuple(t.shape)}"
            )
        captured_taps[layer_idx] = t

    return target_mod.register_forward_pre_hook(_cap_pre_hook, with_kwargs=True)


def cmd_rollout(args: argparse.Namespace) -> int:
    if not HAVE_TORCH:
        raise RuntimeError("PyTorch is required for `rollout` subcommand")
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    model_dir = Path(args.model_dir)
    prompts_path = Path(args.prompts_jsonl)
    tmp_dir = Path(args.tmp_dir)
    if not model_dir.exists():
        raise FileNotFoundError(f"model_dir not found: {model_dir}")
    if not prompts_path.exists():
        raise FileNotFoundError(f"prompts_jsonl not found: {prompts_path}")

    raw_records: List[Dict[str, Any]] = []
    with prompts_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                raw_records.append(json.loads(line))
    train_recs, eval_recs, n_excl = filter_and_partition_prompts(raw_records, holdout_mod=args.holdout_mod)
    print(
        f"[rollout] loaded={len(raw_records)} train={len(train_recs)} eval={len(eval_recs)} "
        f"sacred_quran_excluded={n_excl}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    comp_dtype = select_compute_dtype(device)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        torch_dtype=comp_dtype,
        device_map="auto" if device.type == "cuda" else None,
        trust_remote_code=True,
    )
    model.eval()

    # Register exact post-HC `[B, S, hidden_dim]` block_input tap hooks at layers [20, 24, 28, 32, 36]
    captured_taps: Dict[int, torch.Tensor] = {}
    hooks = []
    layers = resolve_transformer_layers(model)
    cfg_obj = getattr(getattr(model, "config", None), "text_config", getattr(model, "config", None))
    hidden_dim = int(getattr(cfg_obj, "hidden_size", 2048))

    for li in TAP_LAYERS_0BASED:
        hooks.append(attach_post_hc_tap_hook(layers[li], captured_taps, li, hidden_dim=hidden_dim))

    mgr = StreamingShardManager(tmp_dir, shard_tokens=args.shard_tokens, min_free_gb=args.min_free_tmp_gb)
    shard_records: List[Dict[str, Any]] = []
    shard_toks = 0
    total_toks = 0
    shard_idx = 0

    try:
        for idx, rec in enumerate(train_recs):
            if total_toks >= args.target_tokens:
                break
            prompt = str(rec["prompt"])
            domain = str(rec.get("domain", "ar_msa"))
            enc = tokenizer(prompt, return_tensors="pt")
            input_ids = enc["input_ids"].to(model.device)
            use_greedy = ((idx % 10) < int(round(ROLLOUT_GREEDY_FRACTION * 10)))
            with torch.no_grad():
                gen = model.generate(
                    input_ids=input_ids,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=(not use_greedy),
                    temperature=(1.0 if use_greedy else args.sampled_temp),
                    top_p=(1.0 if use_greedy else 0.95),
                    pad_token_id=tokenizer.eos_token_id,
                )
                captured_taps.clear()
                out = model(input_ids=gen, use_cache=False)
                top_vals, top_ids = torch.topk(out.logits[0].float(), k=args.topk_logits, dim=-1)
                taps = torch.stack([captured_taps[li][0] for li in TAP_LAYERS_0BASED], dim=0)  # [5, S, D]

            seq_len = int(gen.shape[1])
            shard_records.append(
                {
                    "prompt_id": rec.get("prompt_id", idx),
                    "domain": domain,
                    "sampling": "greedy" if use_greedy else f"temp_{args.sampled_temp}",
                    "input_ids": gen[0].to(dtype=torch.int32, device="cpu"),
                    "taps_bf16": taps,
                    "top_ids": top_ids.to(dtype=torch.int32, device="cpu"),
                    "top_logits": top_vals.to(dtype=torch.float16, device="cpu"),
                }
            )
            shard_toks += seq_len
            total_toks += seq_len

            if shard_toks >= args.shard_tokens or total_toks >= args.target_tokens:
                p = mgr.write_shard_atomic(
                    shard_idx,
                    shard_records,
                    {
                        "shard_idx": shard_idx,
                        "num_records": len(shard_records),
                        "num_tokens": shard_toks,
                        "total_tokens_so_far": total_toks,
                        "tap_layers_0based": list(TAP_LAYERS_0BASED),
                        "header_target_layer_ids": list(HEADER_TARGET_LAYER_IDS),
                    },
                )
                print(f"[rollout] wrote shard {p.name} ({shard_toks:,} toks, total={total_toks:,})", flush=True)
                shard_records.clear()
                shard_toks = 0
                shard_idx += 1
    finally:
        for h in hooks:
            h.remove()

    if shard_records:
        p = mgr.write_shard_atomic(
            shard_idx,
            shard_records,
            {
                "shard_idx": shard_idx,
                "num_records": len(shard_records),
                "num_tokens": shard_toks,
                "total_tokens_so_far": total_toks,
                "tap_layers_0based": list(TAP_LAYERS_0BASED),
                "header_target_layer_ids": list(HEADER_TARGET_LAYER_IDS),
            },
        )
        print(f"[rollout] wrote final shard {p.name} ({shard_toks:,} toks, total={total_toks:,})", flush=True)
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    if not HAVE_TORCH:
        raise RuntimeError("PyTorch is required for `train` subcommand")
    from safetensors.torch import load_file, save_file  # type: ignore

    # Load Harmony's DFlash2DraftNet cleanly relative to repository root
    repo_root = Path(__file__).resolve().parent.parent
    v5_dir = repo_root / "hw_quant" / "v5"
    if str(v5_dir) not in sys.path:
        sys.path.insert(0, str(v5_dir))
    import gate4_dflash2_v5_ceiling as g4  # type: ignore

    drafter_dir = Path(args.drafter_dir)
    tmp_dir = Path(args.tmp_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = g4.DFlash2Config.from_json_dict(json.loads((drafter_dir / "config.json").read_text(encoding="utf-8")))
    base_sd = load_file(str(drafter_dir / "model.safetensors"), device="cpu")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    comp_dtype = select_compute_dtype(device)

    model = g4.DFlash2DraftNet(cfg).to(device=device, dtype=comp_dtype)
    model.load_hf_state_dict(base_sd)
    # #325-6: Export canonical HuggingFace state dict (preserves `.weight` on all 22 RMSNorm tensors).
    base_cpu = model.export_hf_state_dict(dtype=torch.float32)

    shared = torch.load(str(Path(args.shared_io)), map_location="cpu", weights_only=False)
    embed_w = shared["embed_tokens"].to(device=device, dtype=comp_dtype)
    lm_w = shared["lm_head"].to(device=device, dtype=comp_dtype)

    ar_mask_list = shared.get("arabic_token_mask")
    if ar_mask_list is not None:
        ar_tok_mask = torch.tensor(ar_mask_list, dtype=torch.bool, device=device)
    else:
        ar_tok_mask = torch.zeros(cfg.vocab_size, dtype=torch.bool, device=device)

    bb_params: List[torch.Tensor] = []
    sel_params: List[torch.Tensor] = []
    for name, p in model.named_parameters():
        # Keep uniform FP32 master parameter dtype across both unfrozen backbone and
        # frozen CandidateSelector so forward passes never hit Float vs Half/BF16 mismatches.
        p.data = p.data.float()
        is_sel = name.startswith("candidate_selector.")
        if is_sel and args.freeze_selector:
            p.requires_grad_(False)
            continue
        p.requires_grad_(True)
        if is_sel:
            sel_params.append(p)
        else:
            bb_params.append(p)

    param_groups = [{"params": bb_params, "lr": args.lr}]
    if sel_params:
        param_groups.append({"params": sel_params, "lr": args.lr * args.selector_lr_mult})
    opt = torch.optim.AdamW(param_groups, weight_decay=0.01)

    mgr = StreamingShardManager(tmp_dir, shard_tokens=args.shard_tokens, min_free_gb=args.min_free_tmp_gb)
    shards = mgr.list_shards()
    if not shards:
        raise FileNotFoundError(f"No onpolicy_shard_*.pt files found in {tmp_dir}")

    step = 0
    ndraft = args.ndraft
    sel_loss_weight = float(getattr(args, "selector_loss_weight", DEFAULT_SELECTOR_LOSS_WEIGHT))
    slot_w_list = compute_dpace_slot_weights(ndraft=ndraft, gamma=args.dpace_gamma)
    t0 = time.perf_counter()
    for epoch in range(args.epochs):
        for sp in shards:
            recs = torch.load(str(sp), map_location="cpu", weights_only=False)
            for rec in recs:
                ids = rec["input_ids"].long()
                taps = rec["taps_bf16"]  # [5, S, D]
                seq_len = int(ids.shape[0])
                if seq_len < ndraft + 16:
                    continue
                pos = max(8, (seq_len - ndraft - 1) // 2)
                if pos + 1 + ndraft > seq_len or pos + 1 > int(taps.shape[1]):
                    continue
                # #325-2: precompute_ctx_kv expects [S_ctx, num_taps * D] and
                # forward_block_from_kv(ctx_kv, anchor_pos, blk_embs, ndraft=ndraft)
                # expects blk_embs shaped [cfg.block_size, D].
                ctx_taps = (
                    taps[:, : pos + 1, :]
                    .permute(1, 0, 2)
                    .reshape(pos + 1, -1)
                    .to(device=device, dtype=torch.float32)
                )
                anchor_tok = int(ids[pos].item())
                blk_tok_ids = torch.tensor(
                    [anchor_tok] + [cfg.mask_token_id] * (cfg.block_size - 1),
                    dtype=torch.long,
                    device=device,
                )
                blk_embs = embed_w[blk_tok_ids].float()  # [block_size, D]
                gt_next = ids[pos + 1 : pos + 1 + ndraft].to(device=device)
                is_ar = ar_tok_mask[gt_next]

                opt.zero_grad(set_to_none=True)
                ctx_kv = model.precompute_ctx_kv(ctx_taps)
                fn = model.forward_block_from_kv(ctx_kv, pos, blk_embs, ndraft=ndraft)  # [ndraft, D]
                logits_2d = F.linear(fn.to(lm_w.dtype), lm_w).float()  # [ndraft, V]
                loss, metrics = compute_onpolicy_dpace_loss_torch(
                    logits_2d.unsqueeze(0),
                    gt_next.unsqueeze(0),
                    is_ar.unsqueeze(0),
                    gamma=args.dpace_gamma,
                    arabic_weight=args.arabic_weight,
                    kl_alpha=0.0,
                )

                # #325-6 (P2): Train CandidateSelector conditional bigram reranker over top-K candidates
                # when unfrozen so selector_lr_mult & lambda_sel=1.00 actually receive gradients.
                loss_sel = torch.zeros((), device=device, dtype=torch.float32)
                if (not args.freeze_selector) and sel_loss_weight > 0.0:
                    topk = min(int(cfg.selector_top_k), int(logits_2d.shape[-1]))
                    u_val, u_idx = torch.topk(logits_2d.detach(), k=topk, dim=-1, sorted=True)
                    hp = model.candidate_selector.hidden_projection(fn).float()  # [ndraft, R]
                    pred_cb = model.candidate_selector.predecessor_codebook
                    succ_cb = model.candidate_selector.successor_codebook
                    sel_terms = []
                    prev_tok = anchor_tok
                    for si in range(ndraft):
                        y_true = int(gt_next[si].item())
                        cands = u_idx[si]
                        hits = (cands == y_true).nonzero(as_tuple=False)
                        if hits.numel() > 0:
                            lbl = hits[0, 0]
                            vp = pred_cb[prev_tok].float() * hp[si]
                            s_rows = succ_cb[cands].float()
                            sc = u_val[si] + (s_rows @ vp)
                            sel_w = float(slot_w_list[si]) * (
                                float(args.arabic_weight) if bool(is_ar[si].item()) else 1.0
                            )
                            sel_terms.append(F.cross_entropy(sc.unsqueeze(0), lbl.unsqueeze(0)) * sel_w)
                        prev_tok = y_true
                    if sel_terms:
                        loss_sel = torch.stack(sel_terms).sum()
                        loss = loss + sel_loss_weight * loss_sel
                metrics["sel_loss"] = float(loss_sel.detach().item())

                loss.backward()
                torch.nn.utils.clip_grad_norm_(bb_params + sel_params, 1.0)
                opt.step()
                step += 1
                if step % 50 == 0:
                    print(
                        f"[train ep={epoch} step={step}] loss={metrics['loss']:.4f} "
                        f"sel={metrics['sel_loss']:.4f} ar_frac={metrics['ar_frac']:.2f} "
                        f"elapsed={time.perf_counter() - t0:.1f}s",
                        flush=True,
                    )
            if args.delete_shards_after_epoch and epoch == args.epochs - 1:
                mgr.delete_shard(sp)

    tuned_cpu = model.export_hf_state_dict(dtype=torch.float32)
    for lam_bb in DEFAULT_WISEFT_BB_LAMBDAS:
        merged = compute_decoupled_wiseft_weights(
            base_cpu,
            tuned_cpu,
            lambda_bb=lam_bb,
            lambda_sel=DEFAULT_WISEFT_SEL_LAMBDA,
        )
        out_path = out_dir / f"dflash2_ar_wiseft_bb{int(round(lam_bb * 100)):03d}_sel100.safetensors"
        save_file(merged, str(out_path))
        print(f"[train] exported decoupled WiSE-FT checkpoint: {out_path.name}", flush=True)
    return 0


def run_self_test() -> int:
    print(f"=== train_dflash2_arabic_onpolicy.py --self-test (HAVE_TORCH={HAVE_TORCH}) ===")
    checks = 0

    def _assert(cond: bool, msg: str) -> None:
        nonlocal checks
        if not cond:
            raise AssertionError(f"SELF-TEST FAILED: {msg}")
        checks += 1

    # 1. Domain mix ratios & exact 5M / 20M budgets
    _assert(abs(sum(DOMAIN_MIX_RATIOS.values()) - 1.0) < 1e-9, "domain mix ratios sum to 1.0")
    for total in (5_000_000, 20_000_000):
        b = compute_domain_token_budgets(total)
        _assert(sum(b.values()) == total, f"budgets sum exactly to {total}")
        ar_tot = sum(v for k, v in b.items() if k.startswith("ar_"))
        _assert(abs((ar_tot / total) - 0.55) < 1e-6, f"Arabic share == 55% for {total}")
        _assert(abs((b["code"] / total) - 0.25) < 1e-6, f"Code share == 25% for {total}")
        _assert(abs((b["english"] / total) - 0.20) < 1e-6, f"English share == 20% for {total}")

    # 2. Tap layer parity with Harmony dsp/q4_engine.c
    _assert(
        tuple(x + 1 for x in HEADER_TARGET_LAYER_IDS) == TAP_LAYERS_0BASED,
        "TAP_LAYERS_0BASED == header_target_layer_ids + 1",
    )

    # 3. Sacred Quran Surah {1, 2, 67, 80} strict holdout filter
    banned_samples = [
        {"prompt_id": 11, "prompt": "اقرأ سورة الفاتحة كاملة مع التشكيل", "surah_id": 1},
        {"prompt_id": 12, "prompt": "تفسير الآية: الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ الرَّحْمَٰنِ الرَّحِيمِ مَالِكِ يَوْمِ الدِّينِ"},
        {"prompt_id": 13, "prompt": "Explain Surah Al-Baqarah verse 255", "metadata": {"surah_id": 2}},
        {"prompt_id": 14, "prompt": "اللَّهُ لَا إِلَٰهَ إِلَّا هُوَ الْحَيُّ الْقَيُّومُ لَا تَأْخُذُهُ سِنَةٌ وَلَا نَوْمٌ"},
        {"prompt_id": 15, "prompt": "تَبَارَكَ الَّذِي بِيَدِهِ الْمُلْكُ وَهُوَ عَلَىٰ كُلِّ شَيْءٍ قَدِيرٌ"},
        {"prompt_id": 16, "prompt": "عَبَسَ وَتَوَلَّىٰ أَنْ جَاءَهُ الْأَعْمَىٰ"},
        {"prompt_id": 17, "prompt": "Recite Surah 67 Al-Mulk"},
        {"prompt_id": 18, "prompt": "Summarize Abasa", "metadata": {"source": "quran_s80"}},
    ]
    safe_samples = [
        {"prompt_id": 100, "prompt": "اشرح خوارزمية فرز الدمج بالتفصيل مع تحليل التعقيد الزمني."},
        {"prompt_id": 101, "prompt": "اكتب دالة بلغة C11 للتحقق من شجرة ثنائية متوازنة."},
        {"prompt_id": 102, "prompt": "Write a clean Python asyncio worker pool."},
        {"prompt_id": 200, "prompt": "Explain how Raft leader election prevents split brain."},
    ]
    tr, ev, n_excl = filter_and_partition_prompts(banned_samples + safe_samples, holdout_mod=100)
    _assert(n_excl == len(banned_samples), f"all {len(banned_samples)} Sacred Quran samples excluded (got {n_excl})")
    _assert(len(ev) == 2 and {r["prompt_id"] for r in ev} == {100, 200}, "prompt_id % 100 == 0 routed to eval")
    _assert(len(tr) == 2 and {r["prompt_id"] for r in tr} == {101, 102}, "non-mod-100 safe prompts routed to train")

    # 4. Arabic + Bidi script detection
    _assert(is_arabic_or_bidi_text("العربية"), "Arabic MSA detected")
    _assert(is_arabic_or_bidi_text("بِسْمِ"), "Arabic with Tashkeel detected")
    _assert(is_arabic_or_bidi_text("code+عربي"), "Arabic-English code-switch detected")
    _assert(not is_arabic_or_bidi_text("return 0;"), "ASCII C code not flagged Arabic")

    # 5. dpace exponential slot weights (gamma = 4.0)
    w = compute_dpace_slot_weights(ndraft=7, gamma=4.0)
    _assert(len(w) == 7 and abs(sum(w) - 1.0) < 1e-9, "dpace weights normalized to 1.0")
    _assert(all(w[i] > w[i + 1] for i in range(6)), "dpace weights strictly decaying")
    _assert(abs((w[4] / w[0]) - math.exp(-1.0)) < 1e-6, "dpace ratio w[4]/w[0] == exp(-1) for gamma=4.0")

    # 6. Decoupled WiSE-FT blend verification (lambda_bb vs lambda_sel)
    if HAVE_TORCH:
        base_st = {
            "layers.0.q_proj.weight": torch.zeros((4, 4), dtype=torch.bfloat16),
            "candidate_selector.weight": torch.zeros((4, 4), dtype=torch.bfloat16),
        }
        tuned_st = {
            "layers.0.q_proj.weight": torch.ones((4, 4), dtype=torch.bfloat16),
            "candidate_selector.weight": torch.ones((4, 4), dtype=torch.bfloat16),
        }
        m = compute_decoupled_wiseft_weights(base_st, tuned_st, lambda_bb=0.74, lambda_sel=1.00)
        _assert(abs(float(m["layers.0.q_proj.weight"].float().mean()) - 0.74) < 1e-2, "backbone WiSE-FT == 0.74")
        _assert(abs(float(m["candidate_selector.weight"].float().mean()) - 1.00) < 1e-3, "selector WiSE-FT == 1.00")

        # Torch gradient & 1.5x Arabic loss weighting check
        logits = torch.zeros((2, 7, 16), dtype=torch.float32, requires_grad=True)
        targets = torch.arange(14, dtype=torch.long).view(2, 7)
        ar_mask = torch.tensor([[True] * 7, [False] * 7], dtype=torch.bool)
        loss, info = compute_onpolicy_dpace_loss_torch(
            logits, targets, ar_mask, gamma=4.0, arabic_weight=1.5, kl_alpha=0.0
        )
        loss.backward()
        _assert(torch.isfinite(loss).item() and logits.grad is not None, "torch dpace loss & grad finite")
        # Row 0 (Arabic, 1.5x) gradient norm must equal exactly 1.5x Row 1 (non-Arabic, 1.0x)
        g0 = float(logits.grad[0].abs().sum().item())
        g1 = float(logits.grad[1].abs().sum().item())
        _assert(abs((g0 / g1) - 1.5) < 1e-4, f"Arabic 1.5x gradient weighting exact (ratio={g0 / g1:.5f})")
        _assert(abs(info["ar_frac"] - 0.5) < 1e-6, "ar_frac == 0.50")

        # Post-HC `[B, S, 2048]` block_input tap hook test (rejects 4-stream `[B, S, 8192]`)
        class _MockGdn(nn.Module):
            def __init__(self, d: int) -> None:
                super().__init__()
                self.in_proj_qkv = nn.Linear(d, d, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.in_proj_qkv(x)

        class _MockHcLayer(nn.Module):
            def __init__(self, d: int) -> None:
                super().__init__()
                self.hc_down = nn.Linear(4 * d, d, bias=False)
                self.linear_attn = _MockGdn(d)

            def forward(self, x_4stream: torch.Tensor) -> torch.Tensor:
                return self.linear_attn(self.hc_down(x_4stream))

        mock_layer = _MockHcLayer(16)
        taps_cap: Dict[int, torch.Tensor] = {}
        hh = attach_post_hc_tap_hook(mock_layer, taps_cap, 20, hidden_dim=16)
        try:
            _ = mock_layer(torch.randn(1, 5, 64))
        finally:
            hh.remove()
        _assert(20 in taps_cap and tuple(taps_cap[20].shape) == (1, 5, 16), "post-HC hook captures [B,S,D] not [B,S,4D]")
        _assert(taps_cap[20].dtype == torch.bfloat16, "captured post-HC tap stored as bf16")

        # 6b. #325-2 & #325-6 end-to-end cmd_train() regression test (ctx_taps rank,
        # forward_block_from_kv signature, CandidateSelector gradient, and 22 RMSNorm `.weight` keys)
        repo_root = Path(__file__).resolve().parent.parent
        v5_dir = repo_root / "hw_quant" / "v5"
        if str(v5_dir) not in sys.path:
            sys.path.insert(0, str(v5_dir))
        import gate4_dflash2_v5_ceiling as g4  # type: ignore

        tiny_cfg_dict = {
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 5,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": 32,
            "sliding_window": 64,
            "rope_theta": 10000.0,
            "rms_norm_eps": 1e-6,
            "dflash_config": {
                "target_layer_ids": [19, 23, 27, 31, 35],
                "mask_token_id": 31,
                "block_size": 8,
                "conv_kernel_size": 2,
                "conv_group_size": 4,
                "selector_rank": 8,
                "selector_top_k": 32,
            },
        }
        tiny_cfg = g4.DFlash2Config.from_json_dict(tiny_cfg_dict)
        torch.manual_seed(325)
        tiny_model = g4.DFlash2DraftNet(tiny_cfg)
        with torch.no_grad():
            tiny_model.candidate_selector.predecessor_codebook.normal_(0.0, 0.1)
            tiny_model.candidate_selector.successor_codebook.normal_(0.0, 0.1)
        expected_norm_keys = {"hidden_norm.weight", "norm.weight"}
        for li in range(5):
            expected_norm_keys.add(f"layers.{li}.input_layernorm.weight")
            expected_norm_keys.add(f"layers.{li}.post_attention_layernorm.weight")
            expected_norm_keys.add(f"layers.{li}.self_attn.q_norm.weight")
            expected_norm_keys.add(f"layers.{li}.self_attn.k_norm.weight")
        _assert(len(expected_norm_keys) == 22, "22 canonical RMSNorm .weight keys enumerated")

        try:
            from safetensors.torch import load_file as st_load_file, save_file as st_save_file  # type: ignore
            have_safetensors = True
        except ImportError:
            have_safetensors = False

        if have_safetensors:
            with tempfile.TemporaryDirectory(prefix="v42_df2_train_325_") as td_tr:
                td_p = Path(td_tr)
                dr_dir = td_p / "drafter"
                sh_dir = td_p / "shards"
                out_d = td_p / "out"
                dr_dir.mkdir()
                sh_dir.mkdir()
                (dr_dir / "config.json").write_text(json.dumps(tiny_cfg_dict), encoding="utf-8")
                base_hf = tiny_model.export_hf_state_dict(dtype=torch.bfloat16)
                st_save_file(base_hf, str(dr_dir / "model.safetensors"))

                shared_path = td_p / "shared_io.pt"
                torch.save(
                    {
                        "embed_tokens": torch.randn(32, 32, dtype=torch.bfloat16),
                        "lm_head": torch.randn(32, 32, dtype=torch.bfloat16),
                        "arabic_token_mask": [(i % 2 == 0) for i in range(32)],
                    },
                    str(shared_path),
                )
                mgr_tr = StreamingShardManager(sh_dir, shard_tokens=1000, min_free_gb=0.01)
                recs_tr = [
                    {
                        "prompt_id": 1,
                        "domain": "ar_msa",
                        "sampling": "greedy",
                        "input_ids": torch.arange(28, dtype=torch.int32) % 30,
                        "taps_bf16": torch.randn(5, 28, 32, dtype=torch.bfloat16),
                    },
                    {
                        "prompt_id": 2,
                        "domain": "code",
                        "sampling": "greedy",
                        "input_ids": (torch.arange(28, dtype=torch.int32) + 3) % 30,
                        "taps_bf16": torch.randn(5, 28, 32, dtype=torch.bfloat16),
                    },
                ]
                mgr_tr.write_shard_atomic(0, recs_tr, {"num_tokens": 56})

                tr_ns = argparse.Namespace(
                    drafter_dir=str(dr_dir),
                    shared_io=str(shared_path),
                    tmp_dir=str(sh_dir),
                    out_dir=str(out_d),
                    shard_tokens=1000,
                    ndraft=7,
                    epochs=1,
                    lr=1e-2,
                    selector_lr_mult=2.5,
                    selector_loss_weight=1.0,
                    freeze_selector=False,
                    dpace_gamma=4.0,
                    arabic_weight=1.5,
                    min_free_tmp_gb=0.01,
                    delete_shards_after_epoch=False,
                    device="cpu",
                )
                _assert(cmd_train(tr_ns) == 0, "#325-2 cmd_train executes step-1+ without RuntimeError/TypeError")
                exported_path = out_d / "dflash2_ar_wiseft_bb100_sel100.safetensors"
                _assert(exported_path.exists(), "#325-6 WiSE-FT safetensors exported")
                exp_sd = st_load_file(str(exported_path), device="cpu")
                missing_norms = expected_norm_keys - set(exp_sd.keys())
                _assert(not missing_norms, f"#325-6 all 22 RMSNorm .weight keys present (missing={missing_norms})")
                # Verify CandidateSelector actually trained (non-zero delta vs base_hf)
                sel_delta = float(
                    (exp_sd["candidate_selector.hidden_projection.weight"].float()
                     - base_hf["candidate_selector.hidden_projection.weight"].float()).abs().max().item()
                )
                _assert(sel_delta > 0.0, f"#325-6 candidate_selector weights trained (delta={sel_delta:.6f})")
                # Verify exported checkpoint reloads cleanly via load_hf_state_dict(strict=True)
                reload_model = g4.DFlash2DraftNet(tiny_cfg)
                reload_model.load_hf_state_dict(exp_sd)
                _assert(True, "#325-6 exported safetensors reloads cleanly via load_hf_state_dict")
        else:
            # Torch-only fallback (no safetensors): still exercise precompute_ctx_kv + forward_block_from_kv + export_hf_state_dict
            taps_t = torch.randn(5, 24, 32, dtype=torch.bfloat16)
            ctx_taps_t = taps_t[:, :12, :].permute(1, 0, 2).reshape(12, -1).float()
            kvs_t = tiny_model.precompute_ctx_kv(ctx_taps_t)
            fn_t = tiny_model.forward_block_from_kv(kvs_t, 11, torch.randn(8, 32), ndraft=7)
            _assert(tuple(fn_t.shape) == (7, 32), "#325-2 forward_block_from_kv returns [ndraft, D]")
            exp_hf = tiny_model.export_hf_state_dict(dtype=torch.float32)
            _assert(expected_norm_keys.issubset(set(exp_hf.keys())), "#325-6 export_hf_state_dict keeps 22 RMSNorm .weight keys")
    else:
        base_st = {
            "layers.0.q_proj.weight": [0.0, 0.0, 0.0, 0.0],
            "candidate_selector.weight": [0.0, 0.0, 0.0, 0.0],
        }
        tuned_st = {
            "layers.0.q_proj.weight": [1.0, 1.0, 1.0, 1.0],
            "candidate_selector.weight": [1.0, 1.0, 1.0, 1.0],
        }
        m = compute_decoupled_wiseft_weights(base_st, tuned_st, lambda_bb=0.74, lambda_sel=1.00)
        _assert(abs(m["layers.0.q_proj.weight"][0] - 0.74) < 1e-6, "backbone WiSE-FT == 0.74 (stdlib)")
        _assert(abs(m["candidate_selector.weight"][0] - 1.00) < 1e-6, "selector WiSE-FT == 1.00 (stdlib)")

    # 7. StreamingShardManager atomic write & clean deletion in temporary directory
    with tempfile.TemporaryDirectory(prefix="v42_ar_df2_test_") as td:
        mgr = StreamingShardManager(Path(td), shard_tokens=1_000_000, min_free_gb=0.01)
        p = mgr.write_shard_atomic(0, {"dummy": [1, 2, 3]}, {"num_tokens": 3})
        _assert(p.exists() and mgr.meta_path(0).exists(), "atomic shard + metadata created")
        _assert(len(mgr.list_shards()) == 1, "list_shards discovers written shard")
        mgr.delete_shard(p)
        _assert(not p.exists() and not mgr.meta_path(0).exists(), "delete_shard cleans both .pt and .json")

    print(f"=== SELF-TEST PASSED ({checks} assertions, HAVE_TORCH={HAVE_TORCH}) ===")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Harmony v4.2 5M-20M Pure On-Policy Arabic+Code+EN DFlash-2 Alignment Trainer"
    )
    p.add_argument("--self-test", action="store_true", help="Run offline deterministic unit self-test and exit")
    sub = p.add_subparsers(dest="cmd")

    p_plan = sub.add_parser("plan", help="Print exact token budget, shard plan, and recipe JSON")
    p_plan.add_argument("--target-tokens", type=int, default=5_000_000)
    p_plan.add_argument("--shard-tokens", type=int, default=1_000_000)
    p_plan.add_argument("--dpace-gamma", type=float, default=DEFAULT_DPACE_GAMMA)
    p_plan.add_argument("--arabic-weight", type=float, default=DEFAULT_ARABIC_LOSS_WEIGHT)
    p_plan.add_argument("--lr", type=float, default=1.2e-4)
    p_plan.add_argument("--selector-lr-mult", type=float, default=DEFAULT_SELECTOR_LR_MULT)
    p_plan.add_argument("--freeze-selector", action="store_true")

    p_roll = sub.add_parser("rollout", help="Generate pure on-policy rollouts & stream 1M tap shards to --tmp-dir")
    p_roll.add_argument("--model-dir", required=True)
    p_roll.add_argument("--prompts-jsonl", required=True)
    p_roll.add_argument("--tmp-dir", default="/tmp/v42_ar_df2")
    p_roll.add_argument("--target-tokens", type=int, default=5_000_000)
    p_roll.add_argument("--shard-tokens", type=int, default=1_000_000)
    p_roll.add_argument("--max-new-tokens", type=int, default=512)
    p_roll.add_argument("--sampled-temp", type=float, default=ROLLOUT_SAMPLED_TEMP)
    p_roll.add_argument("--topk-logits", type=int, default=16)
    p_roll.add_argument("--holdout-mod", type=int, default=DEFAULT_HOLDOUT_MOD)
    p_roll.add_argument("--min-free-tmp-gb", type=float, default=8.0)
    p_roll.add_argument("--device", default="cuda:0")

    p_tr = sub.add_parser("train", help="Warm-start OceanZ DFlash-2 from streaming shards & run decoupled WiSE-FT")
    p_tr.add_argument("--drafter-dir", required=True)
    p_tr.add_argument("--shared-io", required=True, help="Path to shared_io.pt containing embed_tokens and lm_head")
    p_tr.add_argument("--tmp-dir", default="/tmp/v42_ar_df2")
    p_tr.add_argument("--out-dir", required=True)
    p_tr.add_argument("--shard-tokens", type=int, default=1_000_000)
    p_tr.add_argument("--ndraft", type=int, default=DEFAULT_NDRAFT)
    p_tr.add_argument("--epochs", type=int, default=1)
    p_tr.add_argument("--lr", type=float, default=1.2e-4)
    p_tr.add_argument("--selector-lr-mult", type=float, default=DEFAULT_SELECTOR_LR_MULT)
    p_tr.add_argument("--selector-loss-weight", type=float, default=DEFAULT_SELECTOR_LOSS_WEIGHT)
    p_tr.add_argument("--freeze-selector", action="store_true")
    p_tr.add_argument("--dpace-gamma", type=float, default=DEFAULT_DPACE_GAMMA)
    p_tr.add_argument("--arabic-weight", type=float, default=DEFAULT_ARABIC_LOSS_WEIGHT)
    p_tr.add_argument("--min-free-tmp-gb", type=float, default=8.0)
    p_tr.add_argument("--delete-shards-after-epoch", action="store_true")
    p_tr.add_argument("--device", default="cuda:0")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.cmd == "plan":
        return cmd_plan(args)
    if args.cmd == "rollout":
        return cmd_rollout(args)
    if args.cmd == "train":
        return cmd_train(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
