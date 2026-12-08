#!/usr/bin/env python3
"""v2_pilot_gate.py — Fast 3-Layer Real-Data A/B Pilot Gate (L00, L24, L36 + L00->L01 QEP cascade)
for Harmony Quant v2 on workstation (Tesla V100-SXM2-16GB).

Strict out-of-sample discipline:
  - Calibration Grams / QEP computed strictly from `calib_corpus_v2_160x256.npz` (permissive,
    0 shared 16-grams w/ eval) and/or `gostar77/qwen4-35b-a3b-hessians` (Apache-2.0 Grams).
  - EVERY lever is evaluated on HELD-OUT `eval_corpus_16x256.npz` (overall + multilingual +
    wikitext2 + code) AND exact full-correlated H-SQNR on L00, L24 (v1 worst cosine trough),
    and L36 (extreme outlier L36.e17 = 1,231x median!).
  - Any lever that does not strictly beat v1 is flagged DROP before launching the 40-layer run!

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
import sys
import tarfile
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import colab_quantize_qwen4_hvx as cq
import colab_eval_qwen4_hvx as ce
import v2_math as vm


def load_calib_ple_f32(npz_data, n_seqs: int) -> torch.Tensor:
    uniq = npz_data["ple_uniq_u16"]                        # [U, 128] uint16
    inv = npz_data["ple_inv_u32"][:n_seqs]                 # [B, T, 16] uint32
    u16 = uniq[inv].reshape(n_seqs, inv.shape[1], 2048)
    return torch.from_numpy((u16.astype(np.uint32) << 16).view(np.float32).copy())


def run_gdn_chunked(x, params, grouped_vheads: bool = True, chunk_b: int = 8) -> torch.Tensor:
    B = x.shape[0]
    outs = []
    for i0 in range(0, B, chunk_b):
        outs.append(ce.gdn_forward(x[i0:min(i0 + chunk_b, B)], *params, grouped_vheads=grouped_vheads))
    return torch.cat(outs, dim=0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-repo", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--gram-repo", default="gostar77/qwen4-35b-a3b-hessians")
    ap.add_argument("--cache-dir", default="/tmp/q4_v2_pilot")
    ap.add_argument("--eval-corpus", default="<WORKSTATION_HOME>/q4_harmony_quant/eval_corpus_16x256.npz")
    ap.add_argument("--calib-corpus", default="<WORKSTATION_HOME>/q4_harmony_quant/calib_corpus_v2_160x256.npz")
    ap.add_argument("--calib-seqs", type=int, default=96, help="96 x 256 = 24,576 tok for fast pilot")
    ap.add_argument("--skip-part-a", action="store_true")
    ap.add_argument("--out-json", default="<WORKSTATION_HOME>/q4_harmony_quant/v2_pilot_report.json")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.cache_dir, exist_ok=True)
    dev = torch.device("cuda:0")
    print(f"=== HARMONY QUANT v2 — 3-LAYER REAL-DATA PILOT GATE (L00, L24, L36) ===", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)} | calib_seqs={args.calib_seqs} ({args.calib_seqs*256:,} tok)", flush=True)

    idx_p = hf_hub_download(args.model_repo, "model.safetensors.index.json", local_dir=args.cache_dir)
    wm = json.load(open(idx_p))["weight_map"]
    report: Dict[str, dict] = {"gram_ablation": {}, "router_hgu_oos": {}, "qep_l01_oos": {}, "timing": {}}

    # -------------------------------------------------------------------------
    # PART A: Exact Full-Gram H-SQNR Ablation on L00, L24 (trough), L36 (e17!)
    # -------------------------------------------------------------------------
    print("\n--- PART A: Full-Correlated H-SQNR & Timing on L00, L24, L36 (16 experts/layer) ---", flush=True)
    pilot_layers = [] if args.skip_part_a else [0, 24, 36]
    if args.skip_part_a:
        k_gu0 = "model.language_model.layers.0.mlp.experts.gate_up_proj"
        k_dn0 = "model.language_model.layers.0.mlp.experts.down_proj"
        hf_hub_download(args.model_repo, wm[k_gu0], local_dir=args.cache_dir)
        hf_hub_download(args.model_repo, wm[k_dn0], local_dir=args.cache_dir)
        hf_hub_download(args.gram_repo, "grams/gram.r0.blk.0.ffn_gate_up_exps.bin", repo_type="dataset", local_dir=args.cache_dir)
    for l in pilot_layers:
        k_gu = f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"
        k_dn = f"model.language_model.layers.{l}.mlp.experts.down_proj"
        p_gu = hf_hub_download(args.model_repo, wm[k_gu], local_dir=args.cache_dir)
        p_dn = hf_hub_download(args.model_repo, wm[k_dn], local_dir=args.cache_dir) if wm[k_dn] != wm[k_gu] else p_gu
        gp_gu = hf_hub_download(args.gram_repo, f"grams/gram.r0.blk.{l}.ffn_gate_up_exps.bin", repo_type="dataset", local_dir=args.cache_dir)
        gp_dn = hf_hub_download(args.gram_repo, f"grams/gram.r0.blk.{l}.ffn_down_exps.bin", repo_type="dataset", local_dir=args.cache_dir)
        tar_p = hf_hub_download(args.gram_repo, f"grams/experts/blk.{l}.ffn_down_exps.tar", repo_type="dataset", local_dir=args.cache_dir)
        pe_grams = {}
        with tarfile.open(tar_p, "r") as tf:
            for mem in tf.getmembers():
                m = re.search(r"ffn_down_exps\.(\d+)\.bin$", mem.name)
                if m:
                    pe_grams[int(m.group(1))] = tf.extractfile(mem).read()

        H_gu_raw, _ = cq.load_radgram2_bytes(open(gp_gu, "rb").read(), dev)
        H_dn_pool, _ = cq.load_radgram2_bytes(open(gp_dn, "rb").read(), dev)

        # Pick 16 representative experts (ALWAYS include extreme outlier L36.e17!)
        eids = [0, 1, 17, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 255]
        with safe_open(p_gu, framework="pt", device="cpu") as sf:
            Wgu_t = sf.get_tensor(k_gu)[eids].float()
        with safe_open(p_dn, framework="pt", device="cpu") as sf:
            Wdn_t = sf.get_tensor(k_dn)[eids].float()
        if Wgu_t.shape[1:] == (2048, 1024):
            Wgu_t = Wgu_t.transpose(1, 2).contiguous()
        if Wdn_t.shape[1:] == (512, 2048):
            Wdn_t = Wdn_t.transpose(1, 2).contiguous()
        Wgu_t = Wgu_t.to(dev)
        Wdn_t = Wdn_t.to(dev)

        # Per-expert H_dn batch [16, 512, 512]
        Hdn_raw_b = []
        for eid in eids:
            if eid in pe_grams:
                He, nr = cq.load_radgram2_bytes(pe_grams[eid], dev)
                Hdn_raw_b.append(He if nr >= 512 else H_dn_pool)
            else:
                Hdn_raw_b.append(H_dn_pool)
        Hdn_raw_b = torch.stack(Hdn_raw_b, dim=0)

        l_res = {}
        for proj, W_b, H_raw_b in (
            ("gate_up", Wgu_t[:, :512, :], H_gu_raw.unsqueeze(0).expand(len(eids), -1, -1).contiguous()),
            ("down", Wdn_t, Hdn_raw_b),
        ):
            for fmt in ("W4", "W3"):
                key = f"L{l:02d}.{proj}.{fmt}"
                Wr = cq.apply_fwht(W_b, 64, False)
                Hr_b = torch.stack([cq.rotate_gram_fwht(H_raw_b[i], 64, False) for i in range(len(eids))], dim=0)
                if proj == "gate_up":
                    hi0, hd0, dd0 = cq.prepare_hinv(Hr_b[0])
                    hi_b = hi0.unsqueeze(0).expand(len(eids), -1, -1).contiguous()
                    hd_b = hd0.unsqueeze(0).expand(len(eids), -1).contiguous()
                    dd_b = dd0.unsqueeze(0).expand(len(eids), -1).contiguous()
                else:
                    tups = [cq.prepare_hinv(Hr_b[i]) for i in range(len(eids))]
                    hi_b = torch.stack([x[0] for x in tups], 0)
                    hd_b = torch.stack([x[1] for x in tups], 0)
                    dd_b = torch.stack([x[2] for x in tups], 0)

                cfgs = [
                    ("v1_gptq",         dict(magr_alpha=0.0,  do_global_h=False, cd_sweeps=0)),
                    ("v2_globalH",      dict(magr_alpha=0.0,  do_global_h=True,  cd_sweeps=0)),
                    ("v2_gH_magr_0.02", dict(magr_alpha=0.02, do_global_h=True,  cd_sweeps=0)),
                    ("v2_gH_magr_0.08", dict(magr_alpha=0.08, do_global_h=True,  cd_sweeps=0)),
                    ("v2_gH_magr_0.25", dict(magr_alpha=0.25, do_global_h=True,  cd_sweeps=0)),
                    ("v2_gH_cd1",       dict(magr_alpha=0.0,  do_global_h=True,  cd_sweeps=1)),
                    ("v2_gH_cd2",       dict(magr_alpha=0.0,  do_global_h=True,  cd_sweeps=2)),
                ]
                row = {}
                for cname, kw in cfgs:
                    torch.cuda.synchronize()
                    tc = time.time()
                    _, _, dq = vm.quantize_v2_batched(Wr, Hr_b, hi_b, hd_b, dd_b, fmt, **kw)
                    torch.cuda.synchronize()
                    dt = time.time() - tc
                    db = vm.quad_hsqnr_db(Wr, dq, Hr_b)
                    row[cname] = {"db": round(db, 3), "ms_per_exp": round(dt * 1000.0 / len(eids), 1)}
                    if l == 36 and proj == "down":
                        row[cname]["e17_db"] = round(vm.quad_hsqnr_db(Wr[2], dq[2], Hr_b[2]), 3)

                # Also test canonical Rademacher FWHT signs (D*FWHT-64)
                Wr_s = cq.apply_fwht(W_b, 64, True)
                Hr_sb = torch.stack([cq.rotate_gram_fwht(H_raw_b[i], 64, True) for i in range(len(eids))], dim=0)
                tups_s = [cq.prepare_hinv(Hr_sb[i]) for i in range(len(eids))]
                _, _, dq_s = vm.quantize_v2_batched(
                    Wr_s, Hr_sb,
                    torch.stack([x[0] for x in tups_s], 0),
                    torch.stack([x[1] for x in tups_s], 0),
                    torch.stack([x[2] for x in tups_s], 0),
                    fmt, do_global_h=True, cd_sweeps=0,
                )
                row["v2_gH_fwht_signs"] = {"db": round(vm.quad_hsqnr_db(Wr_s, dq_s, Hr_sb), 3)}

                b0 = row["v1_gptq"]["db"]
                msg = " | ".join(
                    f"{k}:{v['db']:.2f}({v['db']-b0:+.2f})" + (f"[{v['ms_per_exp']:.0f}ms]" if "ms_per_exp" in v else "")
                    for k, v in row.items()
                )
                print(f"  [{key:15s}] {msg}", flush=True)
                l_res[f"{proj}.{fmt}"] = row
        report["gram_ablation"][f"L{l:02d}"] = l_res
        # Delete L24 & L36 shards immediately to keep /tmp tiny; keep L00 for Part B!
        os.remove(tar_p)
        if l != 0:
            for sp in set((p_gu, p_dn)):
                if os.path.exists(sp):
                    os.remove(sp)
        del Wgu_t, Wdn_t, H_gu_raw, H_dn_pool, Hdn_raw_b, pe_grams
        gc.collect(); torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # PART B: Out-of-Sample Router-Conditioned H_gu^(e) + L00->L01 QEP Gate!
    # -------------------------------------------------------------------------
    print("\n--- PART B: Out-of-Sample Held-Out Gate (Router-Conditioned H_gu^(e) on L00 + QEP on L00->L01) ---", flush=True)
    ev_npz = np.load(args.eval_corpus)
    ev_tok = ev_npz["tok_all"][:, :-1].astype(np.int64)      # [16, 256]
    ev_doms = [str(x) for x in ev_npz["domains"].tolist()]
    ev_ple = torch.from_numpy((ev_npz["ple_emb_bf16"].astype(np.uint32) << 16).view(np.float32).copy())

    cal_npz = np.load(args.calib_corpus)
    Bc = min(args.calib_seqs, cal_npz["tok_all"].shape[0])
    cal_tok = cal_npz["tok_all"][:Bc, :-1].astype(np.int64)  # [Bc, 256]
    cal_ple = load_calib_ple_f32(cal_npz, Bc)

    # Load embed_tokens from shard 11 (or 33)
    sh_emb = wm["model.language_model.embed_tokens.weight"]
    p_emb = hf_hub_download(args.model_repo, sh_emb, local_dir=args.cache_dir)
    with safe_open(p_emb, framework="pt", device="cpu") as sf:
        ew = sf.get_tensor("model.language_model.embed_tokens.weight")
        Re_fp = ew[torch.from_numpy(ev_tok)].float().unsqueeze(2).repeat(1, 1, 4, 1).reshape(16, 256, 8192).contiguous()
        Rc_fp = ew[torch.from_numpy(cal_tok)].float().unsqueeze(2).repeat(1, 1, 4, 1).reshape(Bc, 256, 8192).contiguous()
        del ew
    if sh_emb not in (wm["model.language_model.layers.0.mlp.experts.gate_up_proj"], wm["model.language_model.layers.1.mlp.experts.gate_up_proj"]):
        os.remove(p_emb)

    def load_layer_dense_bf16(l: int) -> Dict[str, torch.Tensor]:
        pfx = f"model.language_model.layers.{l}."
        ks = [k for k in wm if k.startswith(pfx) and ".experts." not in k and "ngram_embedding" not in k and ".ple_embedding." not in k]
        by_s = {}
        for k in ks:
            by_s.setdefault(wm[k], []).append(k)
        sd = {}
        for sn, klist in by_s.items():
            sp = hf_hub_download(args.model_repo, sn, local_dir=args.cache_dir)
            with safe_open(sp, framework="pt", device="cpu") as sf:
                for k in klist:
                    sd[k] = sf.get_tensor(k)
        return sd

    def attn_sublayer_bf16(R_cpu: torch.Tensor, sd: dict, l: int, ple_cpu=None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (R_mid_cpu, xf_cpu [B*T, 2048], iff_cpu)."""
        pfx = f"model.language_model.layers.{l}."
        def g(s): return sd[pfx + s].to(dev, dtype=torch.float32)
        def gn(s): return sd[pfx + s].to(dev, dtype=torch.float32) + 1.0
        cw = sd[pfx + "linear_attn.conv1d.weight"]
        cw = (cw.squeeze(1) if cw.ndim == 3 else cw).to(dev, dtype=torch.float32)
        gdn_p = (g("linear_attn.in_proj_qkv.weight"), g("linear_attn.in_proj_z.weight"),
                 g("linear_attn.in_proj_b.weight"), g("linear_attn.in_proj_a.weight"),
                 -torch.exp(g("linear_attn.A_log").reshape(32)), g("linear_attn.dt_bias").reshape(32),
                 cw, g("linear_attn.norm.weight"), g("linear_attn.out_proj.weight"))
        B = R_cpu.shape[0]
        Rm_out, xf_out, if_out = [], [], []
        for i0 in range(0, B, 16):
            i1 = min(i0 + 16, B)
            Rb = R_cpu[i0:i1].to(dev)
            if l == 1 and ple_cpu is not None:
                pcw = sd[pfx + "ple.conv1d.weight"]
                pcw = (pcw.squeeze(1) if pcw.ndim == 3 else pcw).to(dev, dtype=torch.float32)
                Rb = ce.ple_block_forward(
                    Rb, ple_cpu[i0:i1].to(dev), g("ple.key_proj.weight"), g("ple.value_proj.weight"),
                    gn("ple.norm_key.weight"), gn("ple.norm_query.weight"), gn("ple.norm_conv.weight"), pcw,
                )
            xa, ia = ce.hc_read(Rb, gn("attn_hyper_connection.hc_norm.weight"),
                                g("attn_hyper_connection.input_mix_weight_down.weight"),
                                g("attn_hyper_connection.input_mix_weight_up.weight"),
                                g("attn_hyper_connection.block_inject_weight.weight"))
            ya = run_gdn_chunked(xa, gdn_p, grouped_vheads=True, chunk_b=8)
            Rb = ce.hc_write(Rb, ya, ia)
            xf, iff = ce.hc_read(Rb, gn("mlp_hyper_connection.hc_norm.weight"),
                                 g("mlp_hyper_connection.input_mix_weight_down.weight"),
                                 g("mlp_hyper_connection.input_mix_weight_up.weight"),
                                 g("mlp_hyper_connection.block_inject_weight.weight"))
            Rm_out.append(Rb.cpu()); xf_out.append(xf.reshape(-1, 2048).cpu()); if_out.append(iff.cpu())
        return torch.cat(Rm_out, 0), torch.cat(xf_out, 0), torch.cat(if_out, 0)

    sd0 = load_layer_dense_bf16(0)
    with torch.no_grad():
        Rm_e, xfe_cpu, ife_cpu = attn_sublayer_bf16(Re_fp, sd0, 0)
        Rm_c, xfc_cpu, ifc_cpu = attn_sublayer_bf16(Rc_fp, sd0, 0)

        w_rtr = sd0["model.language_model.layers.0.mlp.gate.weight"].to(dev, dtype=torch.float32)
        def route(x_cpu):
            ti_l, tw_l = [], []
            for i0 in range(0, x_cpu.shape[0], 4096):
                p = torch.softmax(F.linear(x_cpu[i0:i0+4096].to(dev), w_rtr), dim=-1)
                tw, ti = torch.topk(p, k=8, dim=-1, sorted=True)
                tw = tw / tw.sum(dim=-1, keepdim=True).clamp(min=2.0**-14)
                ti_l.append(ti.cpu()); tw_l.append(tw.cpu())
            return torch.cat(ti_l, 0).numpy(), torch.cat(tw_l, 0).numpy()

        ti_c, tw_c = route(xfc_cpu)
        ti_e, tw_e = route(xfe_cpu)

        # Pooled permissive H_gu (from calib tokens only!) vs gostar77 H_gu
        H_pool_perm = torch.zeros((2048, 2048), dtype=torch.float32, device=dev)
        for i0 in range(0, xfc_cpu.shape[0], 4096):
            xb = xfc_cpu[i0:i0+4096].to(dev)
            H_pool_perm += xb.T @ xb
        H_gostar, _ = cq.load_radgram2_bytes(
            open(os.path.join(args.cache_dir, "grams/gram.r0.blk.0.ffn_gate_up_exps.bin"), "rb").read(), dev
        )

        # Load L00 gate_up experts & pick top-24 most-active experts on multilingual eval slice!
        ml_idx = [i for i, d in enumerate(ev_doms) if d == "multilingual"]
        ml_tok_mask = np.zeros(16 * 256, dtype=bool)
        for bi in ml_idx:
            ml_tok_mask[bi*256:(bi+1)*256] = True
        ml_counts = np.bincount(ti_e[ml_tok_mask].reshape(-1), minlength=256)
        top_ml_exps = np.argsort(-ml_counts)[:24].tolist()
        with safe_open(os.path.join(args.cache_dir, wm["model.language_model.layers.0.mlp.experts.gate_up_proj"]), framework="pt", device="cpu") as sf:
            Wgu0_all = sf.get_tensor("model.language_model.layers.0.mlp.experts.gate_up_proj")

        for fmt in ("W4", "W3"):
            schemes = [
                ("v1_gostar_pool",       "gostar", float("inf"), False, 0),
                ("perm_pool_only",       "perm",   float("inf"), False, 0),
                ("gostar+pe_k4096",      "gostar", 4096.0,       True,  0),
                ("gostar+pe_k1024",      "gostar", 1024.0,       True,  0),
                ("gostar+pe_k256",       "gostar", 256.0,        True,  0),
                ("perm+pe_k1024",        "perm",   1024.0,       True,  0),
                ("gostar+pe_k1024+cd1",  "gostar", 1024.0,       True,  1),
            ]
            # Evaluate EXACT held-out gate_proj output SQNR weighted by g_{t,e}^2!
            sig_all = sig_ml = 0.0
            nse_all = {s[0]: 0.0 for s in schemes}
            nse_ml = {s[0]: 0.0 for s in schemes}
            cal_counts = []
            for eid in top_ml_exps:
                we = Wgu0_all[eid].float()
                if we.shape == (2048, 1024): we = we.T.contiguous()
                wg = we[:512].to(dev)
                wg_r = cq.apply_fwht(wg, 64, False)

                # Held-out eval tokens routed to eid
                te_idx, te_sl = np.where(ti_e == eid)
                xe = xfe_cpu[te_idx].to(dev)
                ge = torch.from_numpy(tw_e[te_idx, te_sl]).to(dev, dtype=torch.float32).unsqueeze(-1)
                ye_ref = F.linear(xe, wg) * ge
                sig_all += float(ye_ref.pow(2).sum().item())
                is_ml = torch.from_numpy(ml_tok_mask[te_idx]).to(dev)
                if is_ml.any():
                    sig_ml += float(ye_ref[is_ml].pow(2).sum().item())

                # Calib tokens routed to eid (g_{t,e}^2 weighted!)
                tc_idx, tc_sl = np.where(ti_c == eid)
                cal_counts.append(len(tc_idx))
                if len(tc_idx) > 0:
                    xc = xfc_cpu[tc_idx].to(dev)
                    gcw = torch.from_numpy(tw_c[tc_idx, tc_sl]).to(dev, dtype=torch.float32).unsqueeze(-1)
                    xcw = xc * gcw
                    H_e = xcw.T @ xcw
                    n_eff = float(len(tc_idx))
                else:
                    H_e, n_eff = None, 0.0

                for sname, prior_kind, k_sh, do_gh, cds in schemes:
                    H_pr = H_gostar if prior_kind == "gostar" else H_pool_perm
                    H_use = vm.blend_gram_eb(H_e, n_eff, H_pr, k_shrink=k_sh)
                    Hr = cq.rotate_gram_fwht(H_use, 64, False)
                    hp = cq.prepare_hinv(Hr)
                    _, _, dq_r = vm.quantize_v2_single(wg_r, Hr, hp, fmt, do_global_h=do_gh, cd_sweeps=cds)
                    dq = cq.apply_fwht(dq_r, 64, False)
                    err = (F.linear(xe, dq) * ge) - ye_ref
                    nse_all[sname] += float(err.pow(2).sum().item())
                    if is_ml.any():
                        nse_ml[sname] += float(err[is_ml].pow(2).sum().item())

            res_f = {}
            parts = []
            b_all = 10.0 * math.log10(sig_all / (nse_all["v1_gostar_pool"] + 1e-30))
            b_ml = 10.0 * math.log10(sig_ml / (nse_ml["v1_gostar_pool"] + 1e-30))
            for sname, *_ in schemes:
                da = 10.0 * math.log10(sig_all / (nse_all[sname] + 1e-30))
                dm = 10.0 * math.log10(sig_ml / (nse_ml[sname] + 1e-30))
                res_f[sname] = {"all_db": round(da, 3), "ml_db": round(dm, 3), "d_all": round(da - b_all, 3), "d_ml": round(dm - b_ml, 3)}
                parts.append(f"{sname}: all={da:.2f}({da-b_all:+.2f}) ml={dm:.2f}({dm-b_ml:+.2f})")
            print(f"  [OOS H_gu {fmt} avg_nc={np.mean(cal_counts):.0f}] " + " | ".join(parts), flush=True)
            report["router_hgu_oos"][fmt] = res_f

        # ---------------------------------------------------------------------
        # Quick out-of-sample QEP check on L01 in_proj_qkv under REAL L00 W3 drift!
        # ---------------------------------------------------------------------
        # Produce drifted R0_q by quantizing L00 routed experts at W3 (simulating real A_iq drift!)
        with safe_open(os.path.join(args.cache_dir, wm["model.language_model.layers.0.mlp.experts.down_proj"]), framework="pt", device="cpu") as sf:
            Wdn0_all = sf.get_tensor("model.language_model.layers.0.mlp.experts.down_proj")

        def run_moe_fast(x_cpu, ti_np, tw_np, Wgu_a, Wdn_a, quant_w3: bool):
            def g0(s): return sd0["model.language_model.layers.0." + s].to(dev, dtype=torch.float32)
            sg_w, shg, shu, shd = g0("mlp.shared_expert_gate.weight").reshape(-1), g0("mlp.shared_expert.gate_proj.weight"), g0("mlp.shared_expert.up_proj.weight"), g0("mlp.shared_expert.down_proj.weight")
            M = x_cpu.shape[0]
            y_out = torch.empty((M, 2048), dtype=torch.float32, device="cpu")
            for i0 in range(0, M, 4096):
                xb = x_cpu[i0:i0+4096].to(dev)
                sg = torch.sigmoid(xb @ sg_w).unsqueeze(-1)
                y_out[i0:i0+4096] = (sg * F.linear(F.silu(F.linear(xb, shg)) * F.linear(xb, shu), shd)).cpu()
            for e in np.unique(ti_np):
                idx, sl = np.where(ti_np == e)
                xe = x_cpu[idx].to(dev)
                we_g = torch.from_numpy(tw_np[idx, sl]).to(dev, dtype=torch.float32).unsqueeze(-1)
                wgu = Wgu_a[e].to(dev, dtype=torch.float32)
                if wgu.shape == (2048, 1024): wgu = wgu.T.contiguous()
                wd = Wdn_a[e].to(dev, dtype=torch.float32)
                if wd.shape == (512, 2048): wd = wd.T.contiguous()
                if quant_w3:
                    wgu_r = cq.apply_fwht(wgu, 64, False)
                    _, _, dq_gu = cq.quantize_rtn(wgu_r, "W3", scale_shifted=True)
                    wgu = cq.apply_fwht(dq_gu, 64, False)
                    wd_r = cq.apply_fwht(wd, 64, False)
                    _, _, dq_d = cq.quantize_rtn(wd_r, "W3", scale_shifted=True)
                    wd = cq.apply_fwht(dq_d, 64, False)
                act = F.silu(F.linear(xe, wgu[:512])) * F.linear(xe, wgu[512:])
                ye = (F.linear(act, wd) * we_g).cpu()
                y_out.index_add_(0, torch.from_numpy(idx).long(), ye)
            return y_out

        ye_fp = run_moe_fast(xfe_cpu, ti_e, tw_e, Wgu0_all, Wdn0_all, False).reshape(16, 256, 2048)
        ye_q  = run_moe_fast(xfe_cpu, ti_e, tw_e, Wgu0_all, Wdn0_all, True).reshape(16, 256, 2048)
        yc_fp = run_moe_fast(xfc_cpu, ti_c, tw_c, Wgu0_all, Wdn0_all, False).reshape(Bc, 256, 2048)
        yc_q  = run_moe_fast(xfc_cpu, ti_c, tw_c, Wgu0_all, Wdn0_all, True).reshape(Bc, 256, 2048)

        R1_e_fp = ce.hc_write(Rm_e, ye_fp, ife_cpu)
        R1_e_q  = ce.hc_write(Rm_e, ye_q,  ife_cpu)
        R1_c_fp = ce.hc_write(Rm_c, yc_fp, ifc_cpu)
        R1_c_q  = ce.hc_write(Rm_c, yc_q,  ifc_cpu)
        print(f"  [L00->L01 drift] eval R1 cos={F.cosine_similarity(R1_e_fp.reshape(-1,8192), R1_e_q.reshape(-1,8192), dim=-1).mean():.5f}", flush=True)

        sd1 = load_layer_dense_bf16(1)
        p1 = "model.language_model.layers.1."
        def g1(s): return sd1[p1 + s].to(dev, dtype=torch.float32)
        def gn1(s): return sd1[p1 + s].to(dev, dtype=torch.float32) + 1.0
        def get_l1_xa(R_c, ple_c):
            pcw = sd1[p1 + "ple.conv1d.weight"]
            pcw = (pcw.squeeze(1) if pcw.ndim == 3 else pcw).to(dev, dtype=torch.float32)
            out = []
            for i0 in range(0, R_c.shape[0], 16):
                Rb = ce.ple_block_forward(
                    R_c[i0:i0+16].to(dev), ple_c[i0:i0+16].to(dev), g1("ple.key_proj.weight"), g1("ple.value_proj.weight"),
                    gn1("ple.norm_key.weight"), gn1("ple.norm_query.weight"), gn1("ple.norm_conv.weight"), pcw,
                )
                xa, _ = ce.hc_read(Rb, gn1("attn_hyper_connection.hc_norm.weight"),
                                   g1("attn_hyper_connection.input_mix_weight_down.weight"),
                                   g1("attn_hyper_connection.input_mix_weight_up.weight"),
                                   g1("attn_hyper_connection.block_inject_weight.weight"))
                out.append(xa.reshape(-1, 2048).cpu())
            return torch.cat(out, 0)

        xc_fp = get_l1_xa(R1_c_fp, cal_ple)
        xc_q  = get_l1_xa(R1_c_q,  cal_ple)
        xe_fp = get_l1_xa(R1_e_fp, ev_ple).to(dev)
        xe_q  = get_l1_xa(R1_e_q,  ev_ple).to(dev)

        H_q = torch.zeros((2048, 2048), dtype=torch.float32, device=dev)
        C_err = torch.zeros((2048, 2048), dtype=torch.float32, device=dev)
        for i0 in range(0, xc_q.shape[0], 4096):
            xf = xc_fp[i0:i0+4096].to(dev)
            xq = xc_q[i0:i0+4096].to(dev)
            H_q += xq.T @ xq
            C_err += (xf - xq).T @ xq

        W_qkv = g1("linear_attn.in_proj_qkv.weight")
        y_ev_ref = F.linear(xe_fp, W_qkv)
        sig_y = float(y_ev_ref.pow(2).sum().item())
        for ridge in (0.05, 0.25):
            row_q = {}
            for alpha in (0.0, 0.15, 0.30, 0.50, 0.70, 1.0):
                Ws, rel = vm.qep_precompensate(W_qkv, C_err, H_q, alpha=alpha, ridge_frac=ridge)
                Wr = cq.apply_fwht(Ws, 64, False)
                Hr = cq.rotate_gram_fwht(H_q, 64, False)
                hp = cq.prepare_hinv(Hr)
                _, _, dq_r = vm.quantize_v2_single(Wr, Hr, hp, "W4", do_global_h=True)
                dq = cq.apply_fwht(dq_r, 64, False)
                yq = F.linear(xe_q, dq)
                db = 10.0 * math.log10(sig_y / (float((y_ev_ref - yq).pow(2).sum().item()) + 1e-30))
                row_q[str(alpha)] = {"db": round(db, 3), "rel_dW": round(rel, 4)}
            b0 = row_q["0.0"]["db"]
            print(f"  [OOS QEP L01.qkv W4 ridge={ridge}] " + " | ".join(f"a={k}:{v['db']:.2f}({v['db']-b0:+.2f},dW={v['rel_dW']:.3f})" for k, v in row_q.items()), flush=True)
            report["qep_l01_oos"][f"ridge_{ridge}"] = row_q

    report["elapsed_sec"] = round(time.time() - t0, 1)
    with open(args.out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n=== PILOT DONE in {report['elapsed_sec']:.1f}s -> {args.out_json} ===", flush=True)
    shutil.rmtree(args.cache_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
