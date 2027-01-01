#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Project Contributors
"""
hw_quant/audio/convert_tinyasr_q4aud.py
=======================================

Offline Apache-2.0 converter packing `TelegramMessenger/TinyASR`
(`dkaraush/tinyasr`, Zipformer2-TDT, 12 Arabic dialects) FP32 safetensors
checkpoints into the canonical Harmony `Q4AU` v1 binary container
(`model_kind = 11`, `Q4_AUD_MODEL_TINYASR`) matching
`src_audio/q4_audio_format.h` and `src_audio/q4_asr_tinyasr.c` byte-for-byte.

Key Pack-Time Transformations:
  1. **Zero-Runtime-Cost Weight Layout Pre-Packing:**
     - `encoder_embed.conv.{0,4,7}.weight` (`[cout, cin, 3, 3]`) -> tap-major
       `[cout, 9 * cin]` (`(a * 3 + b) * cin + ci`) so im2col reads contiguous
       channels per tap.
     - `encoder_embed.convnext.depthwise_conv.weight` (`[128, 1, 7, 7]`) ->
       tap-major `[49, 128]` (`(dt * 7 + df, c)`).
     - `encoder_embed.out.weight` (`[d0, 19 * 128]`) -> permuted from PyTorch
       `(c, f)` to channels-last `(f, c)` (`f * 128 + c`).
     - Per-layer depthwise convs (`causal_conv.weight`, `chunkwise_conv.weight`,
       `chunkwise_conv_scale`) -> tap-major `[half, dim]`, `[kernel, dim]`,
       `[2, kernel, dim]` for contiguous SIMD channel sweeps.
     - `decoder.lstm.bias_ih_l0 + decoder.lstm.bias_hh_l0` -> folded in FP64
       into a single `dec.lstm.b` (`[4 * hidden]`, `F32`).
     - Unused training-only `*.layers.*.bypass_scale` (distinct from active
       `bypass.bypass_scale` and `bypass_mid.bypass_scale`) are dropped cleanly.
  2. **Mixed-Precision Quantization (~41 MiB total for 60.9M Arabic Zipformer2-TDT):**
     - Bulky 2D encoder FFN / attn-weights / nonlin-attn / conv-module projections:
       `Q4_0_g32` (default `--enc-qtype q4_0`).
     - Sensitive / small 2D projections (`emb.cn.pw1/2`, `emb.out`, `aw.pos`,
       `sa1/2.{in,out}`, `dec.emb`, `dec.lstm.{ih,hh,proj}`,
       `join.{enc,dec,out,dur}`): `Q8_0_g32` (default `--dec-qtype q8_0`).
     - All 1D norms/biases/bypass scales, small 3x3 front-end convs, depthwise
       convs, chunkwise edge scales, `dec.conv`, `lang.{enc,dec}`: lossless `F32`.
  3. **Self-Test & Synthetic Pack:**
     - `--self-test`: builds a compact 2-stack synthetic Zipformer2-TDT model,
       packs to Q4AU v1, verifies SHA-256 + tamper rejection + round-trip
       dequantization + pure-NumPy forward pass finiteness.
     - `--synthetic-test-out <path.q4aud>`: writes a compact 2-stack Q4AU v1
       pack for pure-C11 unit tests and ASan/UBSan verification.

Usage:
  python3 hw_quant/audio/convert_tinyasr_q4aud.py --self-test
  python3 hw_quant/audio/convert_tinyasr_q4aud.py --synthetic-test-out tinyasr_mini.q4aud
  python3 hw_quant/audio/convert_tinyasr_q4aud.py \\
      --ckpt-dir path/to/tinyasr_ar_fp32 \\
      --out tinyasr_ar_q8.q4aud
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import q4aud_io as qio  # noqa: E402

QTYPE_BY_NAME: Dict[str, int] = {
    "q4_0": qio.QT_Q4_0_G32,
    "q5_0": qio.QT_Q5_0_G32,
    "q8_0": qio.QT_Q8_0_G32,
    "f16": qio.QT_F16,
    "f32": qio.QT_F32,
}

TINYASR_SAMPLE_RATE = 16000
TINYASR_N_MEL_BINS = 80
TINYASR_N_FFT = 512
TINYASR_WIN_LENGTH = 400
TINYASR_HOP_LENGTH = 160
TINYASR_PREEMPH = 0.97
TINYASR_LOW_FREQ = 20.0
TINYASR_HIGH_FREQ = 7600.0
TINYASR_FW = 19
TINYASR_C3 = 128

DEFAULT_AR_LANGS: Tuple[str, ...] = (
    "ar",
    "ar-EG",
    "ar-Levantine",
    "ar-Gulf",
    "ar-IQ",
    "ar-MA",
    "ar-DZ",
    "ar-TN",
    "ar-LY",
    "ar-SD",
    "ar-YE",
    "ar-MR",
)


def _as_f32(arr: np.ndarray, name: str) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"Tensor {name!r} contains non-finite values")
    return a


def _scalar_1d(arr: np.ndarray, name: str) -> np.ndarray:
    a = _as_f32(arr, name).reshape(-1)
    if a.size != 1:
        raise ValueError(f"Expected scalar tensor for {name!r}, got shape {arr.shape}")
    return a


def _permute_conv3x3_tap_major(w: np.ndarray, cout: int, cin: int, name: str) -> np.ndarray:
    """Convert PyTorch [cout, cin, 3, 3] -> tap-major [cout, 9 * cin] ((a*3+b)*cin + ci)."""
    a = _as_f32(w, name)
    if a.shape != (cout, cin, 3, 3):
        raise ValueError(f"{name}: expected ({cout}, {cin}, 3, 3), got {a.shape}")
    # [cout, cin, 3, 3] -> [cout, 3, 3, cin] -> [cout, 9 * cin]
    return np.ascontiguousarray(np.transpose(a, (0, 2, 3, 1)).reshape(cout, 9 * cin), dtype=np.float32)


def _permute_embed_out(w: np.ndarray, d0: int, fw: int, c3: int, name: str) -> np.ndarray:
    """Convert PyTorch encoder_embed.out.weight [d0, c3 * fw] -> channels-last [d0, fw * c3]."""
    a = _as_f32(w, name)
    if a.shape != (d0, c3 * fw):
        raise ValueError(f"{name}: expected ({d0}, {c3 * fw}), got {a.shape}")
    # PyTorch column is c * fw + f -> reshape (d0, c3, fw) -> transpose (0, 2, 1) -> (d0, fw * c3)
    return np.ascontiguousarray(
        np.transpose(a.reshape(d0, c3, fw), (0, 2, 1)).reshape(d0, fw * c3),
        dtype=np.float32,
    )


def _load_safetensors_dir(ckpt_dir: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, Any], List[str]]:
    ckpt_dir = Path(ckpt_dir)
    st_path = ckpt_dir / "model.dequantized.safetensors"
    if not st_path.is_file():
        cands = sorted(ckpt_dir.glob("*.safetensors"))
        if not cands:
            raise FileNotFoundError(f"No .safetensors found in {ckpt_dir}")
        st_path = cands[0]

    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {ckpt_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    tok_path = ckpt_dir / "tokens.json"
    if tok_path.is_file():
        tokens = json.loads(tok_path.read_text(encoding="utf-8"))
    else:
        rc_path = ckpt_dir / "runtime_config.json"
        if not rc_path.is_file():
            raise FileNotFoundError(f"Missing tokens.json and runtime_config.json in {ckpt_dir}")
        tokens = json.loads(rc_path.read_text(encoding="utf-8"))["tokens"]

    from safetensors import safe_open

    sd: Dict[str, np.ndarray] = {}
    with safe_open(str(st_path), framework="numpy") as f:
        for k in f.keys():
            sd[k] = np.array(f.get_tensor(k), dtype=np.float32, copy=True)
    return sd, cfg, list(tokens)


def parse_tinyasr_config(cfg: Mapping[str, Any], sd: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    rc = cfg.get("runtime_config", cfg)
    tc = cfg.get("text_config", {})

    n_stacks = int(rc["n_stacks"])
    pos_dim = int(rc["pos_dim"])
    dec_dim = int(rc["decoder_dim"])
    joiner_dim = int(rc["joiner_dim"])
    context = int(rc["context"])
    blank_id = int(rc.get("blank", 0))
    n_langs = int(rc["n_langs"])

    stack_layers: List[int] = []
    stack_dims: List[int] = []
    stack_ds: List[int] = []
    stack_heads: List[int] = []
    stack_qd: List[int] = []
    stack_vd: List[int] = []
    stack_pd: List[int] = []
    stack_kernel: List[int] = []
    for s in range(n_stacks):
        stack_layers.append(int(rc[f"num_encoder_layers.{s}"]))
        stack_dims.append(int(rc[f"encoder_dim.{s}"]))
        stack_ds.append(int(rc[f"downsampling_factor.{s}"]))
        stack_heads.append(int(rc[f"num_heads.{s}"]))
        stack_qd.append(int(rc[f"query_head_dim.{s}"]))
        stack_vd.append(int(rc.get(f"value_head_dim.{s}", 12)))
        stack_pd.append(int(rc[f"pos_head_dim.{s}"]))
        stack_kernel.append(int(rc[f"cnn_module_kernel.{s}"]))

    langs: List[str] = []
    for k in range(n_langs):
        code = str(tc.get(f"lang.{k}", DEFAULT_AR_LANGS[k] if k < len(DEFAULT_AR_LANGS) else f"lang{k}"))
        langs.append(code)

    vocab_size = int(sd["joiner.output_linear.weight"].shape[0])
    dec_vocab = int(sd["decoder.embedding.weight"].shape[0])
    if vocab_size != dec_vocab:
        raise ValueError(f"joiner vocab {vocab_size} != decoder.embedding vocab {dec_vocab}")

    has_lstm = 1 if "decoder.lstm.weight_ih_l0" in sd else 0
    lstm_hidden = int(sd["decoder.lstm.bias_hh_l0"].shape[0] // 4) if has_lstm else 0
    has_lang_dec = 1 if "lang_dec.weight" in sd else 0
    n_durations = int(sd["joiner.duration_linear.weight"].shape[0]) if "joiner.duration_linear.weight" in sd else 0
    enc_out_dim = max(stack_dims)
    out_ds = int(sd["encoder.downsample_output.bias"].shape[0])

    meta: Dict[str, Any] = {
        "model_type": "tinyasr_zipformer2_tdt",
        "model_id": "TelegramMessenger/TinyASR",
        "license": "Apache-2.0",
        "sample_rate": TINYASR_SAMPLE_RATE,
        "n_mel_bins": TINYASR_N_MEL_BINS,
        "n_fft": TINYASR_N_FFT,
        "win_length": TINYASR_WIN_LENGTH,
        "hop_length": TINYASR_HOP_LENGTH,
        "preemphasis": TINYASR_PREEMPH,
        "low_freq": TINYASR_LOW_FREQ,
        "high_freq": TINYASR_HIGH_FREQ,
        "n_stacks": n_stacks,
        "pos_dim": pos_dim,
        "dec_dim": dec_dim,
        "joiner_dim": joiner_dim,
        "vocab_size": vocab_size,
        "context": context,
        "blank_id": blank_id,
        "n_durations": n_durations,
        "has_lstm": has_lstm,
        "lstm_hidden": lstm_hidden,
        "has_lang_dec": has_lang_dec,
        "n_langs": n_langs,
        "enc_out_dim": enc_out_dim,
        "out_ds": out_ds,
        "vad_on": float(tc.get("vad_on", 0.10)),
        "vad_off": float(tc.get("vad_off", 0.06)),
        "langs": langs,
        "stack_layers": stack_layers,
        "stack_dims": stack_dims,
        "stack_ds": stack_ds,
        "stack_heads": stack_heads,
        "stack_qd": stack_qd,
        "stack_vd": stack_vd,
        "stack_pd": stack_pd,
        "stack_kernel": stack_kernel,
    }
    # Flat scalar keys for direct zero-dep C11 lookup via q4_aud_meta_get_u32 / q4_aud_meta_get_str
    for s in range(n_stacks):
        meta[f"s{s}.layers"] = stack_layers[s]
        meta[f"s{s}.dim"] = stack_dims[s]
        meta[f"s{s}.ds"] = stack_ds[s]
        meta[f"s{s}.heads"] = stack_heads[s]
        meta[f"s{s}.qd"] = stack_qd[s]
        meta[f"s{s}.vd"] = stack_vd[s]
        meta[f"s{s}.pd"] = stack_pd[s]
        meta[f"s{s}.kernel"] = stack_kernel[s]
    for k, code in enumerate(langs):
        meta[f"lang.{k}"] = code
    return meta


def convert_tinyasr_state_dict(
    sd: Mapping[str, np.ndarray],
    out_path: Path,
    *,
    meta: Mapping[str, Any],
    tokens: Sequence[str],
    enc_qtype: int = qio.QT_Q4_0_G32,
    dec_qtype: int = qio.QT_Q8_0_G32,
    small_attn_qtype: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Pack a Zipformer2-TDT TinyASR state dict into canonical Q4AU v1 (`model_kind = 11`).
    """
    if small_attn_qtype is None:
        small_attn_qtype = dec_qtype

    m = dict(meta)
    n_stacks = int(m["n_stacks"])
    pos_dim = int(m["pos_dim"])
    dec_dim = int(m["dec_dim"])
    joiner_dim = int(m["joiner_dim"])
    vocab_size = int(m["vocab_size"])
    context = int(m["context"])
    n_langs = int(m["n_langs"])
    enc_out_dim = int(m["enc_out_dim"])
    out_ds = int(m["out_ds"])
    has_lstm = int(m["has_lstm"]) != 0
    lstm_hidden = int(m["lstm_hidden"])
    has_lang_dec = int(m["has_lang_dec"]) != 0
    n_durations = int(m["n_durations"])
    d0 = int(m["s0.dim"])

    if len(tokens) < vocab_size:
        raise ValueError(f"tokens length {len(tokens)} < vocab_size {vocab_size}")
    vocab_list = [str(t) for t in tokens[:vocab_size]]
    vocab_bytes = json.dumps(vocab_list, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    m["enc_qtype"] = qio.QT_NAMES[enc_qtype]
    m["dec_qtype"] = qio.QT_NAMES[dec_qtype]
    m["small_attn_qtype"] = qio.QT_NAMES[small_attn_qtype]

    packed: List[Tuple[str, np.ndarray, int]] = []

    def add(name: str, arr: np.ndarray, qt: int) -> None:
        a = _as_f32(arr, name)
        if a.ndim == 0:
            a = a.reshape(1)
        packed.append((name, a, qt))

    def get(key: str) -> np.ndarray:
        if key not in sd:
            raise KeyError(f"Missing required TinyASR tensor: {key!r}")
        return _as_f32(sd[key], key)

    # ------------------------------------------------------------------
    # 1. Front-end Conv2dSubsampling + ConvNeXt + lang_embed
    # ------------------------------------------------------------------
    c0_w = get("encoder_embed.conv.0.weight")
    c0_out = int(c0_w.shape[0])
    c1_w = get("encoder_embed.conv.4.weight")
    c1_out = int(c1_w.shape[0])
    c2_w = get("encoder_embed.conv.7.weight")
    c2_out = int(c2_w.shape[0])
    if c0_out != 8 or c1_out != 32 or c2_out != TINYASR_C3:
        raise ValueError(f"Unexpected front-end conv channels: ({c0_out}, {c1_out}, {c2_out})")

    add("emb.c0.w", _permute_conv3x3_tap_major(c0_w, 8, 1, "encoder_embed.conv.0.weight"), qio.QT_F32)
    add("emb.c0.b", get("encoder_embed.conv.0.bias").reshape(8), qio.QT_F32)
    add("emb.c1.w", _permute_conv3x3_tap_major(c1_w, 32, 8, "encoder_embed.conv.4.weight"), qio.QT_F32)
    add("emb.c1.b", get("encoder_embed.conv.4.bias").reshape(32), qio.QT_F32)
    add("emb.c2.w", _permute_conv3x3_tap_major(c2_w, TINYASR_C3, 32, "encoder_embed.conv.7.weight"), qio.QT_F32)
    add("emb.c2.b", get("encoder_embed.conv.7.bias").reshape(TINYASR_C3), qio.QT_F32)

    cn_dw = get("encoder_embed.convnext.depthwise_conv.weight")
    if cn_dw.shape != (TINYASR_C3, 1, 7, 7):
        raise ValueError(f"Bad convnext dw shape: {cn_dw.shape}")
    # [128, 1, 7, 7] -> [49, 128] tap-major
    cn_dw_tm = np.ascontiguousarray(cn_dw.reshape(TINYASR_C3, 49).T, dtype=np.float32)
    add("emb.cn.dw.w", cn_dw_tm, qio.QT_F32)
    add("emb.cn.dw.b", get("encoder_embed.convnext.depthwise_conv.bias").reshape(TINYASR_C3), qio.QT_F32)

    cn_pw1 = get("encoder_embed.convnext.pointwise_conv1.weight")
    cn_pw1_2d = cn_pw1.reshape(cn_pw1.shape[0], cn_pw1.shape[1])
    add("emb.cn.pw1.w", cn_pw1_2d, dec_qtype)
    add("emb.cn.pw1.b", get("encoder_embed.convnext.pointwise_conv1.bias").reshape(cn_pw1_2d.shape[0]), qio.QT_F32)

    cn_pw2 = get("encoder_embed.convnext.pointwise_conv2.weight")
    cn_pw2_2d = cn_pw2.reshape(cn_pw2.shape[0], cn_pw2.shape[1])
    add("emb.cn.pw2.w", cn_pw2_2d, dec_qtype)
    add("emb.cn.pw2.b", get("encoder_embed.convnext.pointwise_conv2.bias").reshape(TINYASR_C3), qio.QT_F32)

    emb_out_w = _permute_embed_out(
        get("encoder_embed.out.weight"), d0, TINYASR_FW, TINYASR_C3, "encoder_embed.out.weight"
    )
    add("emb.out.w", emb_out_w, dec_qtype)
    add("emb.out.b", get("encoder_embed.out.bias").reshape(d0), qio.QT_F32)
    add("emb.norm.b", get("encoder_embed.out_norm.bias").reshape(d0), qio.QT_F32)
    add("emb.norm.ls", _scalar_1d(get("encoder_embed.out_norm.log_scale"), "encoder_embed.out_norm.log_scale"), qio.QT_F32)

    lang_enc = get("lang_embed.weight")
    if lang_enc.ndim != 2 or lang_enc.shape[0] < n_langs or lang_enc.shape[1] != d0:
        raise ValueError(f"Bad lang_embed.weight shape: {lang_enc.shape}, need >= ({n_langs}, {d0})")
    add("lang.enc.w", np.ascontiguousarray(lang_enc[:n_langs, :d0], dtype=np.float32), qio.QT_F32)

    # ------------------------------------------------------------------
    # 2. Zipformer2 Stacks & Layers
    # ------------------------------------------------------------------
    for s in range(n_stacks):
        nl = int(m[f"s{s}.layers"])
        dim = int(m[f"s{s}.dim"])
        ds = int(m[f"s{s}.ds"])
        heads = int(m[f"s{s}.heads"])
        qd = int(m[f"s{s}.qd"])
        pd = int(m[f"s{s}.pd"])
        kernel = int(m[f"s{s}.kernel"])
        half = kernel // 2 + 1
        hid = (3 * dim) // 4

        base = f"encoder.encoders.{s}" if ds == 1 else f"encoder.encoders.{s}.encoder"
        if ds > 1:
            add(f"enc.s{s}.down.b", get(f"encoder.encoders.{s}.downsample.bias").reshape(ds), qio.QT_F32)
            add(f"enc.s{s}.comb", get(f"encoder.encoders.{s}.out_combiner.bypass_scale").reshape(dim), qio.QT_F32)

        for li in range(nl):
            src_p = f"{base}.layers.{li}"
            dst_p = f"enc.s{s}.l{li}"

            # self_attn_weights
            aw_in_w = get(f"{src_p}.self_attn_weights.in_proj.weight")
            exp_aw = 2 * heads * qd + heads * pd
            if aw_in_w.shape != (exp_aw, dim):
                raise ValueError(f"{src_p}.self_attn_weights.in_proj.weight: {aw_in_w.shape} != ({exp_aw}, {dim})")
            add(f"{dst_p}.aw.in.w", aw_in_w, enc_qtype)
            add(f"{dst_p}.aw.in.b", get(f"{src_p}.self_attn_weights.in_proj.bias").reshape(exp_aw), qio.QT_F32)

            aw_pos_w = get(f"{src_p}.self_attn_weights.linear_pos.weight")
            if aw_pos_w.shape != (heads * pd, pos_dim):
                raise ValueError(f"{src_p}.self_attn_weights.linear_pos.weight: {aw_pos_w.shape}")
            add(f"{dst_p}.aw.pos.w", aw_pos_w, small_attn_qtype)

            # feed_forward1/2/3
            for ff_idx in (1, 2, 3):
                ff_in_w = get(f"{src_p}.feed_forward{ff_idx}.in_proj.weight")
                ff_h = int(ff_in_w.shape[0])
                if ff_in_w.shape != (ff_h, dim):
                    raise ValueError(f"{src_p}.feed_forward{ff_idx}.in_proj.weight: {ff_in_w.shape}")
                ff_out_w = get(f"{src_p}.feed_forward{ff_idx}.out_proj.weight")
                if ff_out_w.shape != (dim, ff_h):
                    raise ValueError(f"{src_p}.feed_forward{ff_idx}.out_proj.weight: {ff_out_w.shape}")
                add(f"{dst_p}.ff{ff_idx}.in.w", ff_in_w, enc_qtype)
                add(f"{dst_p}.ff{ff_idx}.in.b", get(f"{src_p}.feed_forward{ff_idx}.in_proj.bias").reshape(ff_h), qio.QT_F32)
                add(f"{dst_p}.ff{ff_idx}.out.w", ff_out_w, enc_qtype)
                add(f"{dst_p}.ff{ff_idx}.out.b", get(f"{src_p}.feed_forward{ff_idx}.out_proj.bias").reshape(dim), qio.QT_F32)

            # nonlin_attention
            nl_in_w = get(f"{src_p}.nonlin_attention.in_proj.weight")
            nl_out_w = get(f"{src_p}.nonlin_attention.out_proj.weight")
            if nl_in_w.shape != (3 * hid, dim) or nl_out_w.shape != (dim, hid):
                raise ValueError(f"{src_p}.nonlin_attention shapes: {nl_in_w.shape}, {nl_out_w.shape}")
            add(f"{dst_p}.nl.in.w", nl_in_w, enc_qtype)
            add(f"{dst_p}.nl.in.b", get(f"{src_p}.nonlin_attention.in_proj.bias").reshape(3 * hid), qio.QT_F32)
            add(f"{dst_p}.nl.out.w", nl_out_w, enc_qtype)
            add(f"{dst_p}.nl.out.b", get(f"{src_p}.nonlin_attention.out_proj.bias").reshape(dim), qio.QT_F32)

            # self_attn1/2
            for sa_idx in (1, 2):
                sa_in_w = get(f"{src_p}.self_attn{sa_idx}.in_proj.weight")
                v_tot = int(sa_in_w.shape[0])
                if sa_in_w.shape != (v_tot, dim) or v_tot % heads != 0:
                    raise ValueError(f"{src_p}.self_attn{sa_idx}.in_proj.weight: {sa_in_w.shape}")
                sa_out_w = get(f"{src_p}.self_attn{sa_idx}.out_proj.weight")
                if sa_out_w.shape != (dim, v_tot):
                    raise ValueError(f"{src_p}.self_attn{sa_idx}.out_proj.weight: {sa_out_w.shape}")
                add(f"{dst_p}.sa{sa_idx}.in.w", sa_in_w, small_attn_qtype)
                add(f"{dst_p}.sa{sa_idx}.in.b", get(f"{src_p}.self_attn{sa_idx}.in_proj.bias").reshape(v_tot), qio.QT_F32)
                add(f"{dst_p}.sa{sa_idx}.out.w", sa_out_w, small_attn_qtype)
                add(f"{dst_p}.sa{sa_idx}.out.b", get(f"{src_p}.self_attn{sa_idx}.out_proj.bias").reshape(dim), qio.QT_F32)

            # conv_module1/2 (tap-major depthwise weights & scales -> F32 lossless)
            for cm_idx in (1, 2):
                cp = f"{src_p}.conv_module{cm_idx}"
                dp = f"{dst_p}.c{cm_idx}"
                cm_in_w = get(f"{cp}.in_proj.weight")
                cm_out_w = get(f"{cp}.out_proj.weight")
                if cm_in_w.shape != (2 * dim, dim) or cm_out_w.shape != (dim, dim):
                    raise ValueError(f"{cp} in/out shapes: {cm_in_w.shape}, {cm_out_w.shape}")
                add(f"{dp}.in.w", cm_in_w, enc_qtype)
                add(f"{dp}.in.b", get(f"{cp}.in_proj.bias").reshape(2 * dim), qio.QT_F32)
                add(f"{dp}.out.w", cm_out_w, enc_qtype)
                add(f"{dp}.out.b", get(f"{cp}.out_proj.bias").reshape(dim), qio.QT_F32)

                cw = get(f"{cp}.depthwise_conv.causal_conv.weight").reshape(dim, half)
                cb = get(f"{cp}.depthwise_conv.causal_conv.bias").reshape(dim)
                kw = get(f"{cp}.depthwise_conv.chunkwise_conv.weight").reshape(dim, kernel)
                kb = get(f"{cp}.depthwise_conv.chunkwise_conv.bias").reshape(dim)
                sc = get(f"{cp}.depthwise_conv.chunkwise_conv_scale").reshape(2, dim, kernel)
                add(f"{dp}.cw", np.ascontiguousarray(cw.T, dtype=np.float32), qio.QT_F32)
                add(f"{dp}.cb", cb, qio.QT_F32)
                add(f"{dp}.kw", np.ascontiguousarray(kw.T, dtype=np.float32), qio.QT_F32)
                add(f"{dp}.kb", kb, qio.QT_F32)
                add(f"{dp}.sc", np.ascontiguousarray(np.transpose(sc, (0, 2, 1)), dtype=np.float32), qio.QT_F32)

            # norm & bypass scales
            add(f"{dst_p}.norm.b", get(f"{src_p}.norm.bias").reshape(dim), qio.QT_F32)
            add(f"{dst_p}.norm.ls", _scalar_1d(get(f"{src_p}.norm.log_scale"), f"{src_p}.norm.log_scale"), qio.QT_F32)
            add(f"{dst_p}.byp", get(f"{src_p}.bypass.bypass_scale").reshape(dim), qio.QT_F32)
            add(f"{dst_p}.bypm", get(f"{src_p}.bypass_mid.bypass_scale").reshape(dim), qio.QT_F32)

    add("enc.out_down.b", get("encoder.downsample_output.bias").reshape(out_ds), qio.QT_F32)

    # ------------------------------------------------------------------
    # 3. Hybrid Stateless Conv(k=2) + LSTM(512) + lang_dec Decoder
    # ------------------------------------------------------------------
    dec_emb = get("decoder.embedding.weight")
    if dec_emb.shape != (vocab_size, dec_dim):
        raise ValueError(f"decoder.embedding.weight: {dec_emb.shape} != ({vocab_size}, {dec_dim})")
    add("dec.emb.w", dec_emb, dec_qtype)

    dec_conv = get("decoder.conv.weight")
    if dec_conv.shape != (dec_dim, 4, context):
        raise ValueError(f"decoder.conv.weight: {dec_conv.shape} != ({dec_dim}, 4, {context})")
    add("dec.conv.w", dec_conv, qio.QT_F32)

    if has_lstm:
        w_ih = get("decoder.lstm.weight_ih_l0")
        w_hh = get("decoder.lstm.weight_hh_l0")
        b_ih = get("decoder.lstm.bias_ih_l0").reshape(4 * lstm_hidden)
        b_hh = get("decoder.lstm.bias_hh_l0").reshape(4 * lstm_hidden)
        w_proj = get("decoder.lstm_proj.weight")
        gate = _scalar_1d(get("decoder.lstm_gate_m.g"), "decoder.lstm_gate_m.g")
        if w_ih.shape != (4 * lstm_hidden, dec_dim) or w_hh.shape != (4 * lstm_hidden, lstm_hidden):
            raise ValueError(f"LSTM weight shapes: ih={w_ih.shape}, hh={w_hh.shape}")
        if w_proj.shape != (dec_dim, lstm_hidden):
            raise ValueError(f"decoder.lstm_proj.weight: {w_proj.shape}")
        b_sum = (b_ih.astype(np.float64) + b_hh.astype(np.float64)).astype(np.float32)
        add("dec.lstm.ih.w", w_ih, dec_qtype)
        add("dec.lstm.hh.w", w_hh, dec_qtype)
        add("dec.lstm.b", b_sum, qio.QT_F32)
        add("dec.lstm.proj.w", w_proj, dec_qtype)
        add("dec.lstm.gate", gate, qio.QT_F32)

    if has_lang_dec:
        ld = get("lang_dec.weight")
        if ld.ndim != 2 or ld.shape[0] < n_langs or ld.shape[1] != dec_dim:
            raise ValueError(f"lang_dec.weight: {ld.shape}")
        add("lang.dec.w", np.ascontiguousarray(ld[:n_langs, :dec_dim], dtype=np.float32), qio.QT_F32)

    # ------------------------------------------------------------------
    # 4. TDT Joiner
    # ------------------------------------------------------------------
    j_enc_w = get("joiner.encoder_proj.weight")
    j_dec_w = get("joiner.decoder_proj.weight")
    j_out_w = get("joiner.output_linear.weight")
    if j_enc_w.shape != (joiner_dim, enc_out_dim):
        raise ValueError(f"joiner.encoder_proj.weight: {j_enc_w.shape} != ({joiner_dim}, {enc_out_dim})")
    if j_dec_w.shape != (joiner_dim, dec_dim):
        raise ValueError(f"joiner.decoder_proj.weight: {j_dec_w.shape} != ({joiner_dim}, {dec_dim})")
    if j_out_w.shape != (vocab_size, joiner_dim):
        raise ValueError(f"joiner.output_linear.weight: {j_out_w.shape} != ({vocab_size}, {joiner_dim})")

    add("join.enc.w", j_enc_w, dec_qtype)
    add("join.enc.b", get("joiner.encoder_proj.bias").reshape(joiner_dim), qio.QT_F32)
    add("join.dec.w", j_dec_w, dec_qtype)
    add("join.dec.b", get("joiner.decoder_proj.bias").reshape(joiner_dim), qio.QT_F32)
    add("join.out.w", j_out_w, dec_qtype)
    add("join.out.b", get("joiner.output_linear.bias").reshape(vocab_size), qio.QT_F32)

    if n_durations > 0:
        j_dur_w = get("joiner.duration_linear.weight")
        if j_dur_w.shape != (n_durations, joiner_dim):
            raise ValueError(f"joiner.duration_linear.weight: {j_dur_w.shape}")
        add("join.dur.w", j_dur_w, dec_qtype)
        add("join.dur.b", get("joiner.duration_linear.bias").reshape(n_durations), qio.QT_F32)

    rep = qio.write_q4aud(
        Path(out_path),
        model_kind=qio.MODEL_KIND_TINYASR,
        sample_rate=TINYASR_SAMPLE_RATE,
        n_mel_bins=TINYASR_N_MEL_BINS,
        n_fft=TINYASR_N_FFT,
        hop_length=TINYASR_HOP_LENGTH,
        tensors=packed,
        meta_dict=m,
        vocab_bytes=vocab_bytes,
        flags=qio.FLAG_HAS_SHA256 | qio.FLAG_COMMERCIAL_OK | qio.FLAG_BILINGUAL_AR_EN,
    )
    return rep


# =============================================================================
# Synthetic Mini Zipformer2-TDT Builder (for --synthetic-test-out & --self-test)
# =============================================================================

def build_synthetic_mini_tinyasr(
    seed: int = 20260501,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any], List[str]]:
    """Build a compact 2-stack [1, 1] Zipformer2-TDT model matching the real schema."""
    rng = np.random.default_rng(seed)

    def rn(shape: Tuple[int, ...], scale: float = 0.06) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    n_stacks = 2
    dims = [32, 48]
    layers_per_stack = [1, 1]
    ds_factors = [1, 2]
    heads = [2, 2]
    qds = [8, 8]
    vds = [8, 8]
    pds = [4, 4]
    kernels = [7, 7]
    pos_dim = 16
    dec_dim = 32
    lstm_h = 32
    jdim = 32
    vocab_size = 64
    context = 2
    n_dur = 5
    langs = ["ar", "ar-EG", "ar-Gulf"]
    n_langs = len(langs)

    cfg: Dict[str, Any] = {
        "format": "TZF7",
        "architecture": "zipformer",
        "runtime_config": {
            "n_stacks": n_stacks,
            "pos_dim": pos_dim,
            "decoder_dim": dec_dim,
            "joiner_dim": jdim,
            "context": context,
            "blank": 0,
            "n_langs": n_langs,
            "vocab": vocab_size,
        },
        "text_config": {
            "vad_on": "0.10",
            "vad_off": "0.06",
        },
    }
    for s in range(n_stacks):
        cfg["runtime_config"][f"num_encoder_layers.{s}"] = layers_per_stack[s]
        cfg["runtime_config"][f"encoder_dim.{s}"] = dims[s]
        cfg["runtime_config"][f"downsampling_factor.{s}"] = ds_factors[s]
        cfg["runtime_config"][f"num_heads.{s}"] = heads[s]
        cfg["runtime_config"][f"query_head_dim.{s}"] = qds[s]
        cfg["runtime_config"][f"value_head_dim.{s}"] = vds[s]
        cfg["runtime_config"][f"pos_head_dim.{s}"] = pds[s]
        cfg["runtime_config"][f"cnn_module_kernel.{s}"] = kernels[s]
    for k, code in enumerate(langs):
        cfg["text_config"][f"lang.{k}"] = code

    d0 = dims[0]
    enc_out_dim = max(dims)

    sd: Dict[str, np.ndarray] = {
        "encoder_embed.conv.0.weight": rn((8, 1, 3, 3)),
        "encoder_embed.conv.0.bias": rn((8,), 0.01),
        "encoder_embed.conv.4.weight": rn((32, 8, 3, 3)),
        "encoder_embed.conv.4.bias": rn((32,), 0.01),
        "encoder_embed.conv.7.weight": rn((TINYASR_C3, 32, 3, 3)),
        "encoder_embed.conv.7.bias": rn((TINYASR_C3,), 0.01),
        "encoder_embed.convnext.depthwise_conv.weight": rn((TINYASR_C3, 1, 7, 7)),
        "encoder_embed.convnext.depthwise_conv.bias": rn((TINYASR_C3,), 0.01),
        "encoder_embed.convnext.pointwise_conv1.weight": rn((192, TINYASR_C3, 1, 1)),
        "encoder_embed.convnext.pointwise_conv1.bias": rn((192,), 0.01),
        "encoder_embed.convnext.pointwise_conv2.weight": rn((TINYASR_C3, 192, 1, 1)),
        "encoder_embed.convnext.pointwise_conv2.bias": rn((TINYASR_C3,), 0.01),
        "encoder_embed.out.weight": rn((d0, TINYASR_C3 * TINYASR_FW)),
        "encoder_embed.out.bias": rn((d0,), 0.01),
        "encoder_embed.out_norm.bias": rn((d0,), 0.05),
        "encoder_embed.out_norm.log_scale": np.array(0.0, dtype=np.float32),
        "lang_embed.weight": rn((n_langs, d0), 0.05),
        "encoder.downsample_output.bias": rn((2,), 0.05),
        "decoder.embedding.weight": rn((vocab_size, dec_dim), 0.1),
        "decoder.conv.weight": rn((dec_dim, 4, context), 0.08),
        "decoder.lstm.weight_ih_l0": rn((4 * lstm_h, dec_dim)),
        "decoder.lstm.weight_hh_l0": rn((4 * lstm_h, lstm_h)),
        "decoder.lstm.bias_ih_l0": rn((4 * lstm_h,), 0.01),
        "decoder.lstm.bias_hh_l0": rn((4 * lstm_h,), 0.01),
        "decoder.lstm_proj.weight": rn((dec_dim, lstm_h)),
        "decoder.lstm_gate_m.g": np.array(0.25, dtype=np.float32),
        "lang_dec.weight": rn((n_langs, dec_dim), 0.05),
        "joiner.encoder_proj.weight": rn((jdim, enc_out_dim)),
        "joiner.encoder_proj.bias": rn((jdim,), 0.01),
        "joiner.decoder_proj.weight": rn((jdim, dec_dim)),
        "joiner.decoder_proj.bias": rn((jdim,), 0.01),
        "joiner.output_linear.weight": rn((vocab_size, jdim), 0.15),
        "joiner.output_linear.bias": rn((vocab_size,), 0.02),
        "joiner.duration_linear.weight": rn((n_dur, jdim), 0.1),
        "joiner.duration_linear.bias": np.array([-0.5, 0.4, 0.2, 0.0, -0.2], dtype=np.float32),
    }
    # Make a couple Arabic word tokens cleanly reachable on synthetic signals
    sd["joiner.output_linear.bias"][0] = 0.05
    sd["joiner.output_linear.bias"][32] = 0.12
    sd["joiner.output_linear.bias"][33] = 0.10

    for s in range(n_stacks):
        dim = dims[s]
        ds = ds_factors[s]
        h = heads[s]
        qd = qds[s]
        vd = vds[s]
        pd = pds[s]
        kern = kernels[s]
        half = kern // 2 + 1
        hid = (3 * dim) // 4
        base = f"encoder.encoders.{s}" if ds == 1 else f"encoder.encoders.{s}.encoder"
        if ds > 1:
            sd[f"encoder.encoders.{s}.downsample.bias"] = rn((ds,), 0.05)
            sd[f"encoder.encoders.{s}.out_combiner.bypass_scale"] = rng.uniform(0.3, 0.9, size=(dim,)).astype(np.float32)

        for li in range(layers_per_stack[s]):
            p = f"{base}.layers.{li}"
            sd[f"{p}.self_attn_weights.in_proj.weight"] = rn((2 * h * qd + h * pd, dim))
            sd[f"{p}.self_attn_weights.in_proj.bias"] = rn((2 * h * qd + h * pd,), 0.01)
            sd[f"{p}.self_attn_weights.linear_pos.weight"] = rn((h * pd, pos_dim))
            for ff_idx, mult in ((1, 2), (2, 2), (3, 3)):
                ff_h = dim * mult
                sd[f"{p}.feed_forward{ff_idx}.in_proj.weight"] = rn((ff_h, dim))
                sd[f"{p}.feed_forward{ff_idx}.in_proj.bias"] = rn((ff_h,), 0.01)
                sd[f"{p}.feed_forward{ff_idx}.out_proj.weight"] = rn((dim, ff_h))
                sd[f"{p}.feed_forward{ff_idx}.out_proj.bias"] = rn((dim,), 0.01)
            sd[f"{p}.nonlin_attention.in_proj.weight"] = rn((3 * hid, dim))
            sd[f"{p}.nonlin_attention.in_proj.bias"] = rn((3 * hid,), 0.01)
            sd[f"{p}.nonlin_attention.out_proj.weight"] = rn((dim, hid))
            sd[f"{p}.nonlin_attention.out_proj.bias"] = rn((dim,), 0.01)
            for sa_idx in (1, 2):
                sd[f"{p}.self_attn{sa_idx}.in_proj.weight"] = rn((h * vd, dim))
                sd[f"{p}.self_attn{sa_idx}.in_proj.bias"] = rn((h * vd,), 0.01)
                sd[f"{p}.self_attn{sa_idx}.out_proj.weight"] = rn((dim, h * vd))
                sd[f"{p}.self_attn{sa_idx}.out_proj.bias"] = rn((dim,), 0.01)
            for cm_idx in (1, 2):
                cp = f"{p}.conv_module{cm_idx}"
                sd[f"{cp}.in_proj.weight"] = rn((2 * dim, dim))
                sd[f"{cp}.in_proj.bias"] = rn((2 * dim,), 0.01)
                sd[f"{cp}.out_proj.weight"] = rn((dim, dim))
                sd[f"{cp}.out_proj.bias"] = rn((dim,), 0.01)
                sd[f"{cp}.depthwise_conv.causal_conv.weight"] = rn((dim, 1, half))
                sd[f"{cp}.depthwise_conv.causal_conv.bias"] = rn((dim,), 0.01)
                sd[f"{cp}.depthwise_conv.chunkwise_conv.weight"] = rn((dim, 1, kern))
                sd[f"{cp}.depthwise_conv.chunkwise_conv.bias"] = rn((dim,), 0.01)
                sd[f"{cp}.depthwise_conv.chunkwise_conv_scale"] = rn((2, dim, kern), 0.05)
            sd[f"{p}.norm.bias"] = rn((dim,), 0.05)
            sd[f"{p}.norm.log_scale"] = np.array(0.0, dtype=np.float32)
            sd[f"{p}.bypass.bypass_scale"] = rng.uniform(0.3, 0.9, size=(dim,)).astype(np.float32)
            sd[f"{p}.bypass_mid.bypass_scale"] = rng.uniform(0.3, 0.9, size=(dim,)).astype(np.float32)
            # Also include unused training-only bypass_scale to test stripping
            sd[f"{p}.bypass_scale"] = np.full((dim,), 0.5, dtype=np.float32)

    tokens = [f"▁tok{i}" for i in range(vocab_size)]
    tokens[0] = "<blk>"
    tokens[1] = "<sos/eos>"
    tokens[2] = "<unk>"
    tokens[3] = "▁"
    tokens[4] = ","
    tokens[5] = "."
    tokens[32] = "▁مرحبا"
    tokens[33] = "▁هارموني"
    tokens[34] = "▁تلاوة"
    tokens[35] = "▁ال"
    tokens[36] = "قرآن"
    tokens[37] = "▁السلام"
    tokens[38] = "▁عليكم"

    meta = parse_tinyasr_config(cfg, sd)
    return sd, meta, tokens


# =============================================================================
# Pure-NumPy Reference Forward Pass (for --self-test & C11 Numerical Parity)
# =============================================================================

def _kaldi_povey_fbank(pcm: np.ndarray) -> np.ndarray:
    """Exact mirror of dkaraush/tinyasr/src/fbank.rs (80-bin Kaldi Povey log-Mel)."""
    x = np.asarray(pcm, dtype=np.float32)
    n = int(x.size)
    if n == 0:
        return np.zeros((0, TINYASR_N_MEL_BINS), dtype=np.float32)
    nf = (n + TINYASR_HOP_LENGTH // 2) // TINYASR_HOP_LENGTH
    win = np.power(
        0.5 - 0.5 * np.cos(2.0 * math.pi * np.arange(TINYASR_WIN_LENGTH, dtype=np.float64) / (TINYASR_WIN_LENGTH - 1)),
        0.85,
    ).astype(np.float32)

    def mel_scale(f: np.ndarray | float) -> np.ndarray | float:
        return 1127.0 * np.log(1.0 + np.asarray(f, dtype=np.float64) / 700.0)

    lo = float(mel_scale(TINYASR_LOW_FREQ))
    hi = float(mel_scale(TINYASR_HIGH_FREQ))
    delta = (hi - lo) / (TINYASR_N_MEL_BINS + 1)
    freqs = np.arange(TINYASR_N_FFT // 2, dtype=np.float64) * (TINYASR_SAMPLE_RATE / TINYASR_N_FFT)
    mels = np.asarray(mel_scale(freqs), dtype=np.float64)
    fb = np.zeros((TINYASR_N_MEL_BINS, TINYASR_N_FFT // 2), dtype=np.float32)
    for b in range(TINYASR_N_MEL_BINS):
        l_m = lo + b * delta
        c_m = lo + (b + 1) * delta
        r_m = lo + (b + 2) * delta
        up = (mels - l_m) / (c_m - l_m)
        dn = (r_m - mels) / (r_m - c_m)
        w = np.where((mels > l_m) & (mels < r_m), np.where(mels <= c_m, up, dn), 0.0)
        fb[b] = w.astype(np.float32)

    out = np.empty((nf, TINYASR_N_MEL_BINS), dtype=np.float32)
    eps = np.float32(np.finfo(np.float32).eps)
    for i in range(nf):
        start = i * TINYASR_HOP_LENGTH + (TINYASR_HOP_LENGTH // 2) - (TINYASR_WIN_LENGTH // 2)
        if start >= 0 and start + TINYASR_WIN_LENGTH <= n:
            w = x[start : start + TINYASR_WIN_LENGTH].copy()
        else:
            w = np.empty(TINYASR_WIN_LENGTH, dtype=np.float32)
            for j in range(TINYASR_WIN_LENGTH):
                s = start + j
                while s < 0 or s >= n:
                    s = -s - 1 if s < 0 else 2 * n - 1 - s
                w[j] = x[s]
        w -= np.mean(w, dtype=np.float32)
        w[1:] -= np.float32(TINYASR_PREEMPH) * w[:-1]
        w[0] -= np.float32(TINYASR_PREEMPH) * w[0]
        buf = np.zeros(TINYASR_N_FFT, dtype=np.float32)
        buf[:TINYASR_WIN_LENGTH] = w * win
        spec = np.fft.rfft(buf)[: TINYASR_N_FFT // 2]
        pw = (spec.real.astype(np.float32) ** 2 + spec.imag.astype(np.float32) ** 2)
        e = fb @ pw
        out[i] = np.log(np.maximum(e, eps))
    return out


def _swoosh(x: np.ndarray, shift: float, c: float) -> np.ndarray:
    v = x - np.float32(shift)
    sp = np.maximum(v, np.float32(0.0)) + np.log1p(np.exp(-np.abs(v)))
    return (sp - np.float32(0.08) * x - np.float32(c)).astype(np.float32)


def _bias_norm(x: np.ndarray, bias: np.ndarray, log_scale: float) -> np.ndarray:
    ms = np.mean((x - bias) ** 2, axis=-1, keepdims=True)
    denom = np.sqrt(np.maximum(ms, np.float32(1e-24)))
    return (x * (math.exp(log_scale) / denom)).astype(np.float32)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return (e / np.sum(e, axis=axis, keepdims=True)).astype(np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))).astype(np.float32)


def _rel_pe(t: int, pos_dim: int) -> np.ndarray:
    np_len = 2 * t - 1
    vs = np.arange(np_len, dtype=np.float32) - np.float32(t - 1)
    cl = math.sqrt(float(pos_dim))
    sign = np.where(vs < 0.0, -1.0, 1.0).astype(np.float32)
    xc = np.float32(cl) * sign * (np.log(np.abs(vs) + np.float32(cl)) - np.float32(math.log(cl)))
    ls = float(pos_dim) / (2.0 * math.pi)
    a = np.arctan(xc / np.float32(ls))
    out = np.empty((np_len, pos_dim), dtype=np.float32)
    for f in range(pos_dim // 2):
        ang = a * np.float32(f + 1)
        out[:, 2 * f] = np.cos(ang)
        out[:, 2 * f + 1] = np.sin(ang)
    out[:, pos_dim - 1] = 1.0
    return out


def numpy_forward_q4aud(pack_path: Path, pcm: np.ndarray, lang_idx: int = 0) -> Dict[str, Any]:
    """Full reference forward pass directly from a packed `.q4aud` file (greedy TDT)."""
    hdr, meta, vocab_bytes, specs = qio.read_and_verify_q4aud(pack_path, verify_sha256=True)
    assert meta is not None
    vocab = json.loads(vocab_bytes.decode("utf-8"))

    def load(name: str) -> np.ndarray:
        return qio.load_q4aud_tensor(pack_path, specs[name])

    def linear(x: np.ndarray, w_name: str, b_name: Optional[str] = None) -> np.ndarray:
        w = load(w_name)
        y = x @ w.T
        if b_name is not None:
            y = y + load(b_name)
        return y.astype(np.float32)

    feats = _kaldi_povey_fbank(pcm)
    t_f = int(feats.shape[0])
    if t_f < 16:
        return {"n_frames": 0, "tokens": [], "enc_out": np.zeros((0, int(meta["enc_out_dim"])), dtype=np.float32)}

    def conv3(x: np.ndarray, w_name: str, b_name: str, st: int, sf: int, pf: int, pad: int) -> np.ndarray:
        t_in, f_in, cin = x.shape
        to = (t_in - 3) // st + 1
        fo = (f_in + 2 * pf - 3) // sf + 1
        if pf > 0:
            xp = np.pad(x, ((0, 0), (pf, pf), (0, 0)))
        else:
            xp = x
        col = np.empty((to, fo, 9 * cin), dtype=np.float32)
        for a in range(3):
            for b in range(3):
                sl = xp[a : a + to * st : st, b : b + fo * sf : sf, :]
                col[:, :, (a * 3 + b) * cin : (a * 3 + b + 1) * cin] = sl
        y = linear(col.reshape(to * fo, 9 * cin), w_name, b_name)
        y = _swoosh(y, 1.0, 0.3132617).reshape(to, fo, -1)
        if pad > 0:
            y = np.pad(y, ((pad, pad), (0, 0), (0, 0)))
        return y

    x0 = conv3(feats[:, :, None], "emb.c0.w", "emb.c0.b", 1, 1, 1, 0)
    x1 = conv3(x0, "emb.c1.w", "emb.c1.b", 2, 2, 0, 0)
    rows = conv3(x1, "emb.c2.w", "emb.c2.b", 1, 2, 0, 3)  # [tc+6, 19, 128]
    tc = rows.shape[0] - 6

    dw_w = load("emb.cn.dw.w").reshape(7, 7, TINYASR_C3)
    dw_b = load("emb.cn.dw.b")
    rows_fp = np.pad(rows, ((0, 0), (3, 3), (0, 0)))
    cn_y = np.broadcast_to(dw_b, (tc, TINYASR_FW, TINYASR_C3)).copy()
    for dt in range(7):
        for df in range(7):
            cn_y += rows_fp[dt : dt + tc, df : df + TINYASR_FW, :] * dw_w[dt, df]
    cn_h = _swoosh(linear(cn_y.reshape(tc * TINYASR_FW, TINYASR_C3), "emb.cn.pw1.w", "emb.cn.pw1.b"), 4.0, 0.035)
    cn_o = linear(cn_h, "emb.cn.pw2.w", "emb.cn.pw2.b").reshape(tc, TINYASR_FW, TINYASR_C3) + rows[3 : 3 + tc]

    cur = linear(cn_o.reshape(tc, TINYASR_FW * TINYASR_C3), "emb.out.w", "emb.out.b")
    cur = _bias_norm(cur, load("emb.norm.b"), float(load("emb.norm.ls")[0]))
    cur = cur + load("lang.enc.w")[lang_idx]

    n_stacks = int(meta["n_stacks"])
    pos_dim = int(meta["pos_dim"])

    def downsample(arr: np.ndarray, w_prob: np.ndarray) -> np.ndarray:
        t_len, dim = arr.shape
        ds = int(w_prob.size)
        dt = (t_len + ds - 1) // ds
        out = np.zeros((dt, dim), dtype=np.float32)
        for i in range(dt):
            for k in range(ds):
                s_idx = min(i * ds + k, t_len - 1)
                out[i] += w_prob[k] * arr[s_idx]
        return out

    def run_layer(x: np.ndarray, p: str, heads: int, qd: int, pd: int, kernel: int, pe: np.ndarray) -> np.ndarray:
        t_l, dim = x.shape
        orig = x.copy()
        y_aw = linear(x, f"{p}.aw.in.w", f"{p}.aw.in.b")
        qdim = heads * qd
        q = y_aw[:, :qdim].reshape(t_l, heads, qd)
        k = y_aw[:, qdim : 2 * qdim].reshape(t_l, heads, qd)
        pq = y_aw[:, 2 * qdim :].reshape(t_l, heads, pd)
        pp = linear(pe, f"{p}.aw.pos.w", None).reshape(2 * t_l - 1, heads, pd)
        wts = np.empty((heads, t_l, t_l), dtype=np.float32)
        for hh in range(heads):
            sc = q[:, hh, :] @ k[:, hh, :].T
            for i in range(t_l):
                n0 = t_l - 1 - i
                sc[i] += pq[i, hh, :] @ pp[n0 : n0 + t_l, hh, :].T
            wts[hh] = _softmax(sc, axis=-1)

        def add_ff(arr: np.ndarray, idx: int) -> np.ndarray:
            h_ff = _swoosh(linear(arr, f"{p}.ff{idx}.in.w", f"{p}.ff{idx}.in.b"), 4.0, 0.035)
            return arr + linear(h_ff, f"{p}.ff{idx}.out.w", f"{p}.ff{idx}.out.b")

        def add_sa(arr: np.ndarray, idx: int) -> np.ndarray:
            v = linear(arr, f"{p}.sa{idx}.in.w", f"{p}.sa{idx}.in.b")
            vd = v.shape[1] // heads
            v = v.reshape(t_l, heads, vd)
            o = np.empty_like(v)
            for hh in range(heads):
                o[:, hh, :] = wts[hh] @ v[:, hh, :]
            return arr + linear(o.reshape(t_l, heads * vd), f"{p}.sa{idx}.out.w", f"{p}.sa{idx}.out.b")

        def add_conv(arr: np.ndarray, idx: int) -> np.ndarray:
            cp = f"{p}.c{idx}"
            z = linear(arr, f"{cp}.in.w", f"{cp}.in.b")
            g = z[:, :dim] * _sigmoid(z[:, dim:])
            lp = kernel // 2
            half = lp + 1
            cw = load(f"{cp}.cw")
            cb = load(f"{cp}.cb")
            kw = load(f"{cp}.kw")
            kb = load(f"{cp}.kb")
            sc = load(f"{cp}.sc")
            g_pad = np.pad(g, ((lp, 0), (0, 0)))
            yo = np.empty((t_l, dim), dtype=np.float32)
            for i in range(t_l):
                a_v = cb.copy()
                for u in range(half):
                    a_v += cw[u] * g_pad[i + u]
                b_v = kb.copy()
                u0 = max(0, lp - i)
                u1 = min(kernel, t_l + lp - i)
                for u in range(u0, u1):
                    b_v += kw[u] * g[i + u - lp]
                mult = np.ones((dim,), dtype=np.float32)
                if t_l < kernel:
                    mult += sc[0, i] + sc[1, kernel - t_l + i]
                else:
                    if i < kernel:
                        mult += sc[0, i]
                    if i >= t_l - kernel:
                        mult += sc[1, i - (t_l - kernel)]
                yo[i] = a_v + b_v * mult
            yo = _swoosh(yo, 1.0, 0.3132617)
            return arr + linear(yo, f"{cp}.out.w", f"{cp}.out.b")

        x = add_ff(x, 1)
        # nonlin_attention
        hid = (3 * dim) // 4
        zn = linear(x, f"{p}.nl.in.w", f"{p}.nl.in.b")
        xs = zn[:, hid : 2 * hid] * np.tanh(zn[:, :hid])
        on = (wts[0] @ xs) * zn[:, 2 * hid :]
        x = x + linear(on, f"{p}.nl.out.w", f"{p}.nl.out.b")

        x = add_sa(x, 1)
        x = add_conv(x, 1)
        x = add_ff(x, 2)
        bypm = load(f"{p}.bypm")
        x = orig + (x - orig) * bypm
        x = add_sa(x, 2)
        x = add_conv(x, 2)
        x = add_ff(x, 3)
        x = _bias_norm(x, load(f"{p}.norm.b"), float(load(f"{p}.norm.ls")[0]))
        byp = load(f"{p}.byp")
        x = orig + (x - orig) * byp
        return x.astype(np.float32)

    outs: List[np.ndarray] = []
    cd = int(meta["s0.dim"])
    for s in range(n_stacks):
        dim = int(meta[f"s{s}.dim"])
        nl = int(meta[f"s{s}.layers"])
        ds = int(meta[f"s{s}.ds"])
        heads = int(meta[f"s{s}.heads"])
        qd = int(meta[f"s{s}.qd"])
        pd = int(meta[f"s{s}.pd"])
        kernel = int(meta[f"s{s}.kernel"])
        if dim != cd:
            nxt = np.zeros((tc, dim), dtype=np.float32)
            m_d = min(dim, cd)
            nxt[:, :m_d] = cur[:, :m_d]
            cur = nxt
            cd = dim
        if ds == 1:
            pe = _rel_pe(tc, pos_dim)
            for li in range(nl):
                cur = run_layer(cur, f"enc.s{s}.l{li}", heads, qd, pd, kernel, pe)
        else:
            orig_s = cur.copy()
            y_s = downsample(cur, _softmax(load(f"enc.s{s}.down.b")))
            pe = _rel_pe(y_s.shape[0], pos_dim)
            for li in range(nl):
                y_s = run_layer(y_s, f"enc.s{s}.l{li}", heads, qd, pd, kernel, pe)
            up = y_s[np.arange(tc) // ds]
            cur = orig_s + (up - orig_s) * load(f"enc.s{s}.comb")
        outs.append(cur.copy())

    pieces_idx: List[Tuple[int, int, int]] = [(n_stacks - 1, 0, int(meta[f"s{n_stacks - 1}.dim"]))]
    od = int(meta[f"s{n_stacks - 1}.dim"])
    for s in range(n_stacks - 2, -1, -1):
        sd_dim = int(meta[f"s{s}.dim"])
        if sd_dim > od:
            pieces_idx.append((s, od, sd_dim))
            od = sd_dim
    full = np.concatenate([outs[s][:, a:b] for (s, a, b) in pieces_idx], axis=1)
    enc_out = downsample(full, _softmax(load("enc.out_down.b")))
    te = int(enc_out.shape[0])

    # Decoder + Greedy TDT Joiner
    dec_emb = load("dec.emb.w")
    dec_conv = load("dec.conv.w")
    dec_dim = int(meta["dec_dim"])
    ctx_len = int(meta["context"])
    has_lstm = int(meta["has_lstm"]) != 0
    lstm_h = int(meta["lstm_hidden"])
    has_ld = int(meta["has_lang_dec"]) != 0
    lang_dec = load("lang.dec.w")[lang_idx] if has_ld else None

    if has_lstm:
        w_ih = load("dec.lstm.ih.w")
        w_hh = load("dec.lstm.hh.w")
        b_l = load("dec.lstm.b")
        w_proj = load("dec.lstm.proj.w")
        l_gate = float(load("dec.lstm.gate")[0])
        h_s = np.zeros((lstm_h,), dtype=np.float32)
        c_s = np.zeros((lstm_h,), dtype=np.float32)

        def lstm_step(x_in: np.ndarray) -> None:
            nonlocal h_s, c_s
            g = x_in @ w_ih.T + h_s @ w_hh.T + b_l
            ig = _sigmoid(g[:lstm_h])
            fg = _sigmoid(g[lstm_h : 2 * lstm_h])
            gg = np.tanh(g[2 * lstm_h : 3 * lstm_h])
            og = _sigmoid(g[3 * lstm_h :])
            c_s = fg * c_s + ig * gg
            h_s = og * np.tanh(c_s)

        lstm_step(dec_emb[0])

    def decoder_out(ctx: List[int]) -> np.ndarray:
        rows_e = np.zeros((ctx_len, dec_dim), dtype=np.float32)
        for k_i, tid in enumerate(ctx[-ctx_len:]):
            if tid >= 0:
                rows_e[k_i] = dec_emb[tid]
        y = np.zeros((dec_dim,), dtype=np.float32)
        for o in range(dec_dim):
            g = o // 4
            acc = 0.0
            for ch in range(4):
                for k_i in range(ctx_len):
                    acc += float(dec_conv[o, ch, k_i]) * float(rows_e[k_i, g * 4 + ch])
            y[o] = max(0.0, acc)
        if has_lstm:
            y = y + np.float32(l_gate) * (h_s @ w_proj.T)
        if lang_dec is not None:
            y = y + lang_dec
        return linear(y[None, :], "join.dec.w", "join.dec.b")[0]

    ep = linear(enc_out, "join.enc.w", "join.enc.b")
    ctx_toks = [-1] * (ctx_len - 1) + [0]
    dec_o = decoder_out(ctx_toks)
    toks: List[Tuple[int, int]] = []
    i = 0
    run = 0
    while i < te:
        jh = np.tanh(ep[i] + dec_o)
        logit = linear(jh[None, :], "join.out.w", "join.out.b")[0]
        dl = linear(jh[None, :], "join.dur.w", "join.dur.b")[0]
        tid = int(np.argmax(logit))
        if tid == 0:
            d_step = 1 + int(np.argmax(dl[1:]))
            run = 0
        else:
            d_step = int(np.argmax(dl))
            toks.append((tid, i))
            ctx_toks.append(tid)
            if has_lstm:
                lstm_step(dec_emb[tid])
            dec_o = decoder_out(ctx_toks)
            run = run + 1 if d_step == 0 else 0
            if run >= 3:
                d_step = 1
                run = 0
        i += d_step

    pieces_out = [vocab[t] for (t, _) in toks]
    return {
        "n_frames": te,
        "enc_out": enc_out,
        "tokens": toks,
        "pieces": pieces_out,
    }


# =============================================================================
# Built-In Self-Test
# =============================================================================

def run_self_test() -> None:
    sd, meta, tokens = build_synthetic_mini_tinyasr()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "tinyasr_mini.q4aud"
        rep = convert_tinyasr_state_dict(
            sd,
            p,
            meta=meta,
            tokens=tokens,
            enc_qtype=qio.QT_Q4_0_G32,
            dec_qtype=qio.QT_Q8_0_G32,
        )
        hdr, r_meta, r_vocab, specs = qio.read_and_verify_q4aud(p, verify_sha256=True)
        assert hdr.model_kind == qio.MODEL_KIND_TINYASR, f"bad model_kind {hdr.model_kind}"
        assert hdr.sample_rate == 16000 and hdr.n_mel_bins == 80 and hdr.n_fft == 512 and hdr.hop_length == 160
        assert (hdr.flags & qio.FLAG_HAS_SHA256) != 0
        assert (hdr.flags & qio.FLAG_COMMERCIAL_OK) != 0
        assert (hdr.flags & qio.FLAG_BILINGUAL_AR_EN) != 0
        assert r_meta is not None and int(r_meta["n_stacks"]) == 2 and int(r_meta["vocab_size"]) == 64
        vocab_loaded = json.loads(r_vocab.decode("utf-8"))
        assert len(vocab_loaded) == 64 and vocab_loaded[32] == "▁مرحبا"
        assert "enc.s0.l0.byp" in specs and "enc.s0.l0.bypass_scale" not in specs

        # Verify pure-NumPy forward pass on 1.0 s synthetic speech-like waveform
        t_axis = np.arange(16000, dtype=np.float32) / np.float32(16000.0)
        pcm = (0.2 * np.sin(2.0 * math.pi * 220.0 * t_axis) + 0.1 * np.sin(2.0 * math.pi * 660.0 * t_axis)).astype(np.float32)
        fwd = numpy_forward_q4aud(p, pcm, lang_idx=0)
        assert fwd["n_frames"] > 0, "expected non-empty encoder frames"
        assert np.all(np.isfinite(fwd["enc_out"])), "non-finite encoder output"

        # Verify tamper rejection
        tampered = Path(td) / "tampered.q4aud"
        raw = bytearray(p.read_bytes())
        raw[-17] ^= 0x5A
        tampered.write_bytes(bytes(raw))
        tamper_rejected = False
        try:
            qio.read_and_verify_q4aud(tampered, verify_sha256=True)
        except ValueError:
            tamper_rejected = True
        assert tamper_rejected, "SHA-256 tamper check failed to reject corrupted file"

        print(
            f"[convert_tinyasr_q4aud --self-test] PASS | "
            f"bytes={rep['total_bytes']} | tensors={rep['n_tensors']} | "
            f"enc_frames={fwd['n_frames']} | enc_rms={float(np.sqrt(np.mean(fwd['enc_out']**2))):.4f} | "
            f"tamper_reject=OK"
        )


# =============================================================================
# CLI
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Pack TelegramMessenger/TinyASR (Zipformer2-TDT, 12 Arabic dialects) into Q4AU v1 (model_kind=11)."
    )
    ap.add_argument("--self-test", action="store_true", help="Run built-in pack/verify/tamper/forward self-test.")
    ap.add_argument("--ckpt-dir", type=Path, default=None, help="Directory with model.dequantized.safetensors, config.json, tokens.json.")
    ap.add_argument("--out", type=Path, default=None, help="Output .q4aud path.")
    ap.add_argument("--synthetic-test-out", type=Path, default=None, help="Write a compact 2-stack synthetic test .q4aud.")
    ap.add_argument("--enc-qtype", choices=tuple(QTYPE_BY_NAME.keys()), default="q4_0", help="Encoder 2D linear qtype (default: q4_0).")
    ap.add_argument("--dec-qtype", choices=tuple(QTYPE_BY_NAME.keys()), default="q8_0", help="Decoder/joiner/small-proj qtype (default: q8_0).")
    ap.add_argument("--out-manifest", type=Path, default=None, help="Optional LF-only JSON manifest output.")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        run_self_test()
        return 0

    enc_qt = QTYPE_BY_NAME[args.enc_qtype]
    dec_qt = QTYPE_BY_NAME[args.dec_qtype]

    if args.synthetic_test_out is not None:
        sd, meta, tokens = build_synthetic_mini_tinyasr()
        rep = convert_tinyasr_state_dict(
            sd,
            args.synthetic_test_out,
            meta=meta,
            tokens=tokens,
            enc_qtype=enc_qt,
            dec_qtype=dec_qt,
        )
    elif args.ckpt_dir is not None and args.out is not None:
        sd, cfg, tokens = _load_safetensors_dir(args.ckpt_dir)
        meta = parse_tinyasr_config(cfg, sd)
        rep = convert_tinyasr_state_dict(
            sd,
            args.out,
            meta=meta,
            tokens=tokens,
            enc_qtype=enc_qt,
            dec_qtype=dec_qt,
        )
    else:
        raise SystemExit("Provide --self-test, --synthetic-test-out <path>, or --ckpt-dir <dir> --out <path>.")

    if args.out_manifest is not None:
        args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.out_manifest.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    summary = {k: v for k, v in rep.items() if k != "tensors"}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
