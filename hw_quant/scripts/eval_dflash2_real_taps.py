#!/usr/bin/env python3
"""Evaluate exact BF16 DFlash2 vs quantized dflash2_hvx_w4q8.q4d (TILE32 W4/Q8, bias=+7)
on REAL Qwen4-35B-A3B block-input taps [L20, L24, L28, L32, L36] saved during workstation eval.

Measures (across 14 real seq-0 anchors pos=32,48,...,240, ndraft=7):
  1. Pure DFlash2 quant parity on BF16 taps (draft-logit cosine, top-1 agree %, exact
     draft-token match %, mean greedy acceptance length AL vs BF16 target greedy & GT).
  2. Paired end-to-end AL when feeding quantized target taps (W4_max, A_iq, B_safe)
     into dflash2_hvx_w4q8.q4d (plus lm_head Q8 vs W6 parity).

Merges results under `dflash2_real_tap_eval` inside `eval_report.json`.
SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

HW_QUANT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HW_QUANT_DIR))
import colab_quantize_qwen4_hvx as cq
import colab_eval_qwen4_hvx as ce


class BF16EmbedReader:
    """Zero-RAM O(1) row reader for BF16 token_embd.weight [248320, 2048]."""

    def __init__(self, embed_bin: str | None = None, q4rm_path: str | None = None) -> None:
        if embed_bin and os.path.exists(embed_bin):
            self.fp = open(embed_bin, "rb")
            self.base_off = 0
        elif q4rm_path and os.path.exists(q4rm_path):
            self.fp = open(q4rm_path, "rb")
            self.fp.seek(0)
            hdr = self.fp.read(4096)
            # In q4_rm_header_t, offset 192 begins 16 uint64 segment offsets:
            # [0]=tensor_dir_off, [1]=tensor_count, [2]=expert_dir_off, [3]=expert_count,
            # [4]=meta_off, [5]=meta_bytes, [6]=dense_off, [7]=dense_bytes,
            # [8]=lm_off, [9]=lm_bytes, [10]=embd_off, [11]=embd_bytes
            segs = struct.unpack_from("<16Q", hdr, 192)
            assert segs[11] == 248320 * 2048 * 2, f"No BF16 token_embd in {q4rm_path} (bytes={segs[11]})"
            self.base_off = int(segs[10])
        else:
            raise FileNotFoundError("Provide --embed-bin or --q4rm-embed")
        self.row_bytes = 2048 * 2

    def fetch(self, tok_ids: List[int], device: torch.device) -> torch.Tensor:
        rows = np.empty((len(tok_ids), 2048), dtype=np.uint16)
        for i, tid in enumerate(tok_ids):
            assert 0 <= tid < 248320, f"Invalid token id {tid}"
            self.fp.seek(self.base_off + int(tid) * self.row_bytes)
            rows[i] = np.frombuffer(self.fp.read(self.row_bytes), dtype=np.uint16)
        f32 = (rows.astype(np.uint32) << 16).view(np.float32)
        return torch.from_numpy(f32).to(device)

    def close(self) -> None:
        self.fp.close()


def make_chunked_lm_head(W_cpu: torch.Tensor, device: torch.device, row_chunk: int = 32768):
    """Low-VRAM (<0.6 GB) exact FP32 lm_head projection fn(x [M,2048]) -> [M,248320] on CPU."""
    V = W_cpu.shape[0]

    def _proj(x: torch.Tensor) -> torch.Tensor:
        xf = x.to(device, dtype=torch.float32)
        out = torch.empty((xf.shape[0], V), dtype=torch.float32, device="cpu")
        for r0 in range(0, V, row_chunk):
            r1 = min(r0 + row_chunk, V)
            wg = W_cpu[r0:r1].to(device, dtype=torch.float32)
            out[:, r0:r1] = F.linear(xf, wg).cpu()
            del wg
        return out

    return _proj


def acceptance_len(draft: List[int], target_next: List[int]) -> int:
    """Standard greedy speculative acceptance length in [1, len(draft)+1] (1 bonus token)."""
    k = 0
    for d, t in zip(draft, target_next):
        if int(d) == int(t):
            k += 1
        else:
            break
    return 1 + k


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging-dir", default=r"hw_quant\staging")
    ap.add_argument("--out-dir", default=r"hw_quant\out")
    ap.add_argument("--corpus", default=r"hw_quant\calib\eval_corpus_16x256.npz")
    ap.add_argument("--dflash-bf16", default=r"models\dflash2\model.safetensors")
    ap.add_argument("--dflash-q4d", default=r"hw_quant\out\dflash2_hvx_w4q8.q4d")
    ap.add_argument("--q4rm-embed", default=r"models\packed\qwen4_iq3xxs.q4rm")
    ap.add_argument("--eval-report", default=None, help="Optional eval_report.json to merge into")
    ap.add_argument("--anchors", default="32,48,64,80,96,112,128,144,160,176,192,208,224,240")
    ap.add_argument("--ndraft", type=int, default=7)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device(args.device)
    print(f"[DFlash2-eval] device={dev}, ndraft={args.ndraft}")

    taps_npz = np.load(os.path.join(args.staging_dir, "dflash2_eval_taps.npz"))
    ref_npz = np.load(os.path.join(args.staging_dir, "bf16_eval_ref.npz"))
    corp_npz = np.load(args.corpus)

    tok0 = corp_npz["tok_all"][0].astype(np.int64)           # [257]
    seq0_in = tok0[:-1]                                      # [256]
    seq0_tgt = tok0[1:]                                      # [256] (shifted by +1)
    seq0_greedy = ref_npz["seq0_greedy"].astype(np.int64)    # [256] BF16 argmax at each input pos
    anchors = [int(x) for x in args.anchors.split(",") if int(x) + args.ndraft < len(seq0_in)]

    emb_bin = os.path.join(args.staging_dir, "token_embd_bf16.bin")
    emb_reader = BF16EmbedReader(embed_bin=emb_bin if os.path.exists(emb_bin) else None, q4rm_path=args.q4rm_embed)

    # Load Q8_G64 lm_head (44.6 dB near-lossless proxy for shared target head) and W6_G64 sidecar
    dpr_q8 = ce.DensePartReader(os.path.join(args.staging_dir, "dense_W4_max.q4part"))
    print("[DFlash2-eval] Unpacking shared lm_head Q8_G64 (CPU host)...")
    W_lm_q8 = dpr_q8.load_tensor(cq.TID_OUTPUT_LM_HEAD, cq.Q4_LAYER_GLOBAL, dev, unrotate_fwht=True).cpu()
    dpr_q8.close()
    lm_q8_fn = make_chunked_lm_head(W_lm_q8, dev)

    sc_w6 = os.path.join(args.staging_dir, "sidecar_lm_head_w6.q4sc")
    W_lm_w6 = None
    lm_w6_fn = None
    if os.path.exists(sc_w6) and os.path.exists(sc_w6 + ".json"):
        print("[DFlash2-eval] Unpacking sidecar lm_head W6_G64 (CPU host)...")
        dpr_w6 = ce.DensePartReader(os.path.join(args.staging_dir, "dense_W4_max.q4part"), sidecar_paths=[sc_w6])
        W_lm_w6 = dpr_w6.load_tensor(cq.TID_OUTPUT_LM_HEAD, cq.Q4_LAYER_GLOBAL, dev, unrotate_fwht=True).cpu()
        dpr_w6.close()
        lm_w6_fn = make_chunked_lm_head(W_lm_w6, dev)

    # 1) BF16 DFlash2 reference on BF16 taps
    print(f"[DFlash2-eval] Loading BF16 DFlash2: {args.dflash_bf16}")
    sd_bf16_raw = load_file(args.dflash_bf16, device="cpu")
    w_bf16 = {
        k: (v.float() if "codebook" in k else v.to(dev, dtype=torch.float32))
        for k, v in sd_bf16_raw.items()
    }
    del sd_bf16_raw

    bf16_taps = torch.from_numpy(taps_npz["bf16"].astype(np.float32)).to(dev)
    ref_drafts: Dict[int, List[int]] = {}
    ref_logits: Dict[int, torch.Tensor] = {}
    al_bf16_gt: List[int] = []
    al_bf16_gr: List[int] = []

    with torch.no_grad():
        for pos in anchors:
            # Committed context = positions [0..pos-1]; anchor token at `pos` is seq0_in[pos]
            ctx = bf16_taps[:pos]
            anchor_tok = int(seq0_in[pos])
            dr, lg = ce.run_dflash2_block(
                w_bf16, ctx, anchor_tok, pos,
                lambda ids: emb_reader.fetch(ids, dev),
                lm_q8_fn, ndraft=args.ndraft,
            )
            ref_drafts[pos] = dr
            ref_logits[pos] = lg  # [7, V] CPU f32
            al_bf16_gt.append(acceptance_len(dr, seq0_in[pos + 1:pos + 1 + args.ndraft].tolist()))
            al_bf16_gr.append(acceptance_len(dr, seq0_greedy[pos:pos + args.ndraft].tolist()))

    del w_bf16
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"  [BF16 DF2 + BF16 taps + Q8 head] mean AL vs GT={np.mean(al_bf16_gt):.3f} | "
        f"vs target-greedy={np.mean(al_bf16_gr):.3f} (n={len(anchors)} blocks x {args.ndraft})"
    )

    # 2) Quantized dflash2_hvx_w4q8.q4d across BF16, W4_max, A_iq, B_safe taps
    print(f"[DFlash2-eval] Loading Q4DF: {args.dflash_q4d}")
    w_q4d = ce.load_q4d_weights(args.dflash_q4d, dev)

    def eval_combo(tap_key: str, head_label: str, lm_fn) -> dict:
        taps_t = torch.from_numpy(taps_npz[tap_key].astype(np.float32)).to(dev)
        cos_l, t1_agree, tok_match, al_gt, al_gr, kld_l = [], [], [], [], [], []
        with torch.no_grad():
            for pos in anchors:
                dr, lg = ce.run_dflash2_block(
                    w_q4d, taps_t[:pos], int(seq0_in[pos]), pos,
                    lambda ids: emb_reader.fetch(ids, dev),
                    lm_fn, ndraft=args.ndraft,
                )
                lr = ref_logits[pos]
                cos_l.extend(F.cosine_similarity(lr, lg, dim=-1).tolist())
                t1_agree.extend((torch.argmax(lr, dim=-1) == torch.argmax(lg, dim=-1)).float().tolist())
                tok_match.extend([1.0 if a == b else 0.0 for a, b in zip(ref_drafts[pos], dr)])
                lpr = F.log_softmax(lr, dim=-1)
                lpq = F.log_softmax(lg, dim=-1)
                kld_l.extend((torch.exp(lpr) * (lpr - lpq)).sum(dim=-1).clamp(min=0.0).tolist())
                al_gt.append(acceptance_len(dr, seq0_in[pos + 1:pos + 1 + args.ndraft].tolist()))
                al_gr.append(acceptance_len(dr, seq0_greedy[pos:pos + args.ndraft].tolist()))
        rec = {
            "tap_source": tap_key,
            "lm_head": head_label,
            "n_blocks": len(anchors),
            "ndraft": args.ndraft,
            "logit_cosine_mean": round(float(np.mean(cos_l)), 6),
            "logit_kld_mean": round(float(np.mean(kld_l)), 5),
            "unigram_top1_agree_pct": round(float(np.mean(t1_agree) * 100.0), 2),
            "selector_draft_match_pct": round(float(np.mean(tok_match) * 100.0), 2),
            "mean_al_vs_gt": round(float(np.mean(al_gt)), 3),
            "al_gt_ratio_vs_bf16": round(float(np.mean(al_gt) / max(np.mean(al_bf16_gt), 1e-6)), 4),
            "mean_al_vs_bf16_greedy": round(float(np.mean(al_gr)), 3),
            "al_greedy_ratio_vs_bf16": round(float(np.mean(al_gr) / max(np.mean(al_bf16_gr), 1e-6)), 4),
        }
        print(
            f"  [Q4DF + {tap_key:6s} taps + {head_label:2s} head] cos={rec['logit_cosine_mean']:.5f} "
            f"KLD={rec['logit_kld_mean']:.4f} | top1={rec['unigram_top1_agree_pct']:.1f}% "
            f"sel_match={rec['selector_draft_match_pct']:.1f}% | AL(GT)={rec['mean_al_vs_gt']:.3f} "
            f"({rec['al_gt_ratio_vs_bf16']*100:.1f}%) | AL(greedy)={rec['mean_al_vs_bf16_greedy']:.3f} "
            f"({rec['al_greedy_ratio_vs_bf16']*100:.1f}%)"
        )
        return rec

    results = {
        "n_blocks": len(anchors),
        "anchors": anchors,
        "ndraft": args.ndraft,
        "max_al": args.ndraft + 1,
        "tap_layers_0based": [20, 24, 28, 32, 36],
        "note": "Exact block-input taps from eval_corpus_16x256 seq0 (WikiText-2 held-out), Q8_G64 shared head proxy (44.6 dB).",
        "bf16_ref": {
            "mean_al_vs_gt": round(float(np.mean(al_bf16_gt)), 3),
            "mean_al_vs_bf16_greedy": round(float(np.mean(al_bf16_gr)), 3),
            "al_gt_per_block": al_bf16_gt,
            "al_greedy_per_block": al_bf16_gr,
        },
        "combos": {},
        "elapsed_sec": 0.0,
    }

    results["combos"]["q4df_on_bf16_q8"] = eval_combo("bf16", "Q8", lm_q8_fn)
    if "W4_max" in taps_npz.files:
        results["combos"]["q4df_on_W4_max_q8"] = eval_combo("W4_max", "Q8", lm_q8_fn)
    if "A_iq" in taps_npz.files:
        results["combos"]["q4df_on_A_iq_w6"] = eval_combo("A_iq", "W6" if lm_w6_fn else "Q8", lm_w6_fn or lm_q8_fn)
    if "B_safe" in taps_npz.files:
        results["combos"]["q4df_on_B_safe_w6"] = eval_combo("B_safe", "W6" if lm_w6_fn else "Q8", lm_w6_fn or lm_q8_fn)
    if lm_w6_fn is not None and "W4_max" in taps_npz.files:
        results["combos"]["q4df_on_W4_max_w6"] = eval_combo("W4_max", "W6", lm_w6_fn)

    results["elapsed_sec"] = round(time.time() - t0, 2)
    emb_reader.close()

    os.makedirs(args.out_dir, exist_ok=True)
    df_out = os.path.join(args.out_dir, "dflash2_real_tap_eval.json")
    with open(df_out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[DFlash2-eval] Saved {df_out} in {results['elapsed_sec']}s")

    rep_path = args.eval_report or os.path.join(args.out_dir, "eval_report.json")
    if os.path.exists(rep_path):
        rep = json.load(open(rep_path, encoding="utf-8"))
        rep["dflash2_real_tap_eval"] = results
        with open(rep_path, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)
        print(f"[DFlash2-eval] Merged into {rep_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
