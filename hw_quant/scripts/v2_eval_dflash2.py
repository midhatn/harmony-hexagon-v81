#!/usr/bin/env python3
"""Evaluate exact BF16 DFlash2 vs quantized dflash2_hvx_w4q8.q4d (read-only from v1 out/)
on REAL Harmony Quant v2 block-input taps [L20, L24, L28, L32, L36] saved in staging_v2/.

Reuses exact BF16 token_embd_bf16.bin read-only from hw_quant/staging/.
Writes strictly to hw_quant/out_v2/ (and merges into staging_v2/eval_report.json).
Never modifies hw_quant/out/ (v1 immutable fallback).
SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

HW_QUANT_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(HW_QUANT_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))
import colab_quantize_qwen4_hvx as cq
import colab_eval_qwen4_hvx as ce
from eval_dflash2_real_taps import BF16EmbedReader, make_chunked_lm_head, acceptance_len


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging-dir", default=str(HW_QUANT_DIR / "staging_v2"))
    ap.add_argument("--out-dir", default=str(HW_QUANT_DIR / "out_v2"))
    ap.add_argument("--embed-bin", default=str(HW_QUANT_DIR / "staging" / "token_embd_bf16.bin"))
    ap.add_argument("--corpus", default=str(HW_QUANT_DIR / "calib" / "eval_corpus_16x256.npz"))
    ap.add_argument("--dflash-bf16", default=r"models\dflash2\model.safetensors")
    ap.add_argument("--dflash-q4d", default=str(HW_QUANT_DIR / "out" / "dflash2_hvx_w4q8.q4d"))
    ap.add_argument("--v1-q8-dense", default=str(HW_QUANT_DIR / "staging" / "dense_W4_max.q4part"),
                    help="Un-QEP Q8_G64 lm_head proxy (44.6 dB) for BF16 DFlash2 reference")
    ap.add_argument("--anchors", default="32,48,64,80,96,112,128,144,160,176,192,208,224,240")
    ap.add_argument("--ndraft", type=int, default=7)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device(args.device)
    print(f"[DFlash2-v2] device={dev}, ndraft={args.ndraft}")

    taps_npz = np.load(os.path.join(args.staging_dir, "dflash2_eval_taps.npz"))
    ref_npz = np.load(os.path.join(args.staging_dir, "bf16_eval_ref.npz"))
    corp_npz = np.load(args.corpus)

    tok0 = corp_npz["tok_all"][0].astype(np.int64)
    seq0_in = tok0[:-1]
    seq0_greedy = ref_npz["seq0_greedy"].astype(np.int64)
    anchors = [int(x) for x in args.anchors.split(",") if int(x) + args.ndraft < len(seq0_in)]

    emb_reader = BF16EmbedReader(embed_bin=args.embed_bin)

    def load_lm(part_path: str, sidecar: str | None = None):
        dpr = ce.DensePartReader(part_path, sidecar_paths=[sidecar] if sidecar else None)
        w = dpr.load_tensor(cq.TID_OUTPUT_LM_HEAD, cq.Q4_LAYER_GLOBAL, dev, unrotate_fwht=True).cpu()
        dpr.close()
        return make_chunked_lm_head(w, dev)

    print("[DFlash2-v2] Unpacking lm_head matrices (CPU host)...")
    v2_w4_part = os.path.join(args.staging_dir, "dense_W4_max_v2.q4part")
    v2_aiq_part = os.path.join(args.staging_dir, "dense_A_iq_v2.q4part")
    sc_w6 = os.path.join(args.staging_dir, "sidecar_lm_head_w6.q4sc")

    # Un-QEP Q8 proxy for apples-to-apples BF16 DFlash2 reference (falls back to v2 W4_max_v2 Q8 if absent)
    ref_part = args.v1_q8_dense if os.path.exists(args.v1_q8_dense) else v2_w4_part
    lm_ref_q8 = load_lm(ref_part)
    lm_w4v2_q8 = load_lm(v2_w4_part)
    lm_aiqv2_w6 = load_lm(v2_aiq_part) if os.path.exists(v2_aiq_part) else None
    lm_unqep_w6 = load_lm(v2_w4_part, sc_w6) if os.path.exists(sc_w6) and os.path.exists(sc_w6 + ".json") else None

    print(f"[DFlash2-v2] Loading BF16 DFlash2: {args.dflash_bf16}")
    sd_raw = load_file(args.dflash_bf16, device="cpu")
    w_bf16 = {k: (v.float() if "codebook" in k else v.to(dev, dtype=torch.float32)) for k, v in sd_raw.items()}
    del sd_raw

    bf16_taps = torch.from_numpy(taps_npz["bf16"].astype(np.float32)).to(dev)
    ref_drafts: Dict[int, List[int]] = {}
    ref_logits: Dict[int, torch.Tensor] = {}
    al_bf16_gt: List[int] = []
    al_bf16_gr: List[int] = []
    with torch.no_grad():
        for pos in anchors:
            dr, lg = ce.run_dflash2_block(
                w_bf16, bf16_taps[:pos], int(seq0_in[pos]), pos,
                lambda ids: emb_reader.fetch(ids, dev), lm_ref_q8, ndraft=args.ndraft,
            )
            ref_drafts[pos] = dr
            ref_logits[pos] = lg
            al_bf16_gt.append(acceptance_len(dr, seq0_in[pos + 1:pos + 1 + args.ndraft].tolist()))
            al_bf16_gr.append(acceptance_len(dr, seq0_greedy[pos:pos + args.ndraft].tolist()))
    del w_bf16
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"  [BF16 DF2 + BF16 taps + Q8 ref] AL(GT)={np.mean(al_bf16_gt):.3f} | "
        f"AL(greedy)={np.mean(al_bf16_gr):.3f} (n={len(anchors)}x{args.ndraft})"
    )

    print(f"[DFlash2-v2] Loading Q4DF (read-only): {args.dflash_q4d}")
    w_q4d = ce.load_q4d_weights(args.dflash_q4d, dev)

    def eval_combo(tap_key: str, head_label: str, lm_fn) -> dict:
        taps_t = torch.from_numpy(taps_npz[tap_key].astype(np.float32)).to(dev)
        cos_l, t1_agree, tok_match, al_gt, al_gr, kld_l = [], [], [], [], [], []
        with torch.no_grad():
            for pos in anchors:
                dr, lg = ce.run_dflash2_block(
                    w_q4d, taps_t[:pos], int(seq0_in[pos]), pos,
                    lambda ids: emb_reader.fetch(ids, dev), lm_fn, ndraft=args.ndraft,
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
            f"  [Q4DF + {tap_key:9s} + {head_label:9s}] cos={rec['logit_cosine_mean']:.5f} "
            f"KLD={rec['logit_kld_mean']:.4f} | top1={rec['unigram_top1_agree_pct']:.1f}% "
            f"sel={rec['selector_draft_match_pct']:.1f}% | AL(GT)={rec['mean_al_vs_gt']:.3f} "
            f"({rec['al_gt_ratio_vs_bf16']*100:.1f}%) | AL(gr)={rec['mean_al_vs_bf16_greedy']:.3f} "
            f"({rec['al_greedy_ratio_vs_bf16']*100:.1f}%)"
        )
        return rec

    results = {
        "n_blocks": len(anchors),
        "anchors": anchors,
        "ndraft": args.ndraft,
        "max_al": args.ndraft + 1,
        "tap_layers_0based": [20, 24, 28, 32, 36],
        "note": "Exact block-input taps from eval_corpus_16x256 seq0 (WikiText-2 held-out); BF16 reference uses un-QEP Q8_G64 head proxy (44.6 dB).",
        "bf16_ref": {
            "mean_al_vs_gt": round(float(np.mean(al_bf16_gt)), 3),
            "mean_al_vs_bf16_greedy": round(float(np.mean(al_bf16_gr)), 3),
            "al_gt_per_block": al_bf16_gt,
            "al_greedy_per_block": al_bf16_gr,
        },
        "combos": {},
        "elapsed_sec": 0.0,
    }

    results["combos"]["q4df_on_bf16_q8"] = eval_combo("bf16", "Q8_unqep", lm_ref_q8)
    if "W4_max_v2" in taps_npz.files:
        results["combos"]["q4df_on_W4_max_v2_q8"] = eval_combo("W4_max_v2", "Q8_native", lm_w4v2_q8)
        if lm_unqep_w6 is not None:
            results["combos"]["q4df_on_W4_max_v2_w6_unqep"] = eval_combo("W4_max_v2", "W6_unqep", lm_unqep_w6)
    if "A_iq_v2" in taps_npz.files:
        if lm_aiqv2_w6 is not None:
            results["combos"]["q4df_on_A_iq_v2_w6"] = eval_combo("A_iq_v2", "W6_native", lm_aiqv2_w6)
        if lm_unqep_w6 is not None:
            results["combos"]["q4df_on_A_iq_v2_w6_unqep"] = eval_combo("A_iq_v2", "W6_unqep", lm_unqep_w6)

    results["elapsed_sec"] = round(time.time() - t0, 2)
    emb_reader.close()

    os.makedirs(args.out_dir, exist_ok=True)
    df_out = os.path.join(args.out_dir, "dflash2_real_tap_eval.json")
    with open(df_out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[DFlash2-v2] Saved {df_out} in {results['elapsed_sec']}s")

    for rep_p in (
        os.path.join(args.staging_dir, "eval_report.json"),
        os.path.join(args.out_dir, "eval_report.json"),
    ):
        if os.path.exists(rep_p):
            rep = json.load(open(rep_p, encoding="utf-8"))
            rep["dflash2_real_tap_eval"] = results
            with open(rep_p, "w", encoding="utf-8") as f:
                json.dump(rep, f, indent=2)
            print(f"[DFlash2-v2] Merged into {rep_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
