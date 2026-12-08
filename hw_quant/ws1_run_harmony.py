#!/usr/bin/env python3
"""
ws1_run_harmony.py — Single-Pass Dual-V100 (sm_70) Harmony Quantizer + Inline Exact BF16 Eval.

Zero double-downloading across ALL 23 non-Engram HF BF16 shards (00011..00033):
  - Pre-built eval_corpus_16x256.npz supplies 4,096 real held-out token predictions + exact
    BF16 PLE/Engram rows (extracted from local engram_bf16.q4e -> saves 40.96 GB download!).
  - Pins shards 00031..00033 (~11 GB in /tmp RAM tmpfs); streams shards 00011..00030 ONCE
    with background ThreadPoolExecutor prefetch of layer L+1 shard + Grams!
  - Eagerly caches any stray future-layer dense tensors when an expert shard opens so every
    3.8 GB shard is deleted immediately after its expert layers finish (peak /tmp < 22 GB!).
  - Uses BOTH Tesla V100-SXM2-16GB GPUs concurrently (experts 0..127 on cuda:0, 128..255 on
    cuda:1; 100% FP32 Cholesky GPTQ + FP32 forward — zero Volta sm_70 BF16 GEMM bugs!).
  - Advances exact FP32 BF16 hidden state R_bf16[16,256,8192] AND unpacked TILE32+FWHT-64
    R_prof[pn] for W4_max, A_iq, B_safe in lockstep on every layer L=0..39!
  - Writes .ready + SHA-256 marker after each layer so the PC LAN puller drains finished
    layer_XX_*.q4exp (~1.03 GB/layer) straight to 2.3 TB D:\\ with /tmp free-space backpressure!
  - Full checkpoint/resume per layer (eval_ckpt.pt + stray_dense cache + per-layer dense parts).
  - Exports eval_report.json (PPL, full-vocab FP32 KLD, top-1/5, sure-flip, div_at_32,
    isolated lm_head Q8/W6/W4 KLD, W4_max+lm_W6 delta-KL, 1-bit shortlist recall on real
    BF16 x_final), 20 KiB K8V4 kv_v_center.f32, and dflash2_eval_taps.npz + bf16_eval_ref.npz!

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
import struct
import sys
import tarfile
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import colab_quantize_qwen4_hvx as cq
import colab_eval_qwen4_hvx as ce


def sha256_path(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


def start_lan_server(out_dir: str, port: int, token: str) -> threading.Thread:
    """Tiny authenticated HTTP/1.1 Range + DELETE server so the PC puller can drain
    finished layer_XX_*.q4exp files out of workstation /tmp tmpfs at full LAN speed."""
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _auth(self) -> bool:
            got = self.headers.get("X-Q4-Token", "")
            if not secrets.compare_digest(got, token):
                self.send_response(403)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return False
            return True

        def _safe_path(self) -> Optional[str]:
            name = self.path.split("?", 1)[0].lstrip("/")
            if not name or "/" in name or "\\" in name or ".." in name:
                return None
            return os.path.join(out_dir, name)

        def do_GET(self):
            if not self._auth():
                return
            if self.path == "/_list":
                items = []
                for fn in sorted(os.listdir(out_dir)):
                    fp = os.path.join(out_dir, fn)
                    if os.path.isfile(fp):
                        items.append({"name": fn, "size": os.path.getsize(fp)})
                body = json.dumps({"files": items, "tmp_free_gb": round(shutil.disk_usage(out_dir).free / 1e9, 2)}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            fp = self._safe_path()
            if not fp or not os.path.isfile(fp):
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            sz = os.path.getsize(fp)
            rng = self.headers.get("Range")
            start, end = 0, sz - 1
            status = 200
            if rng and rng.startswith("bytes="):
                m = re.match(r"bytes=(\d+)-(\d*)", rng)
                if m:
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else (sz - 1)
                    end = min(end, sz - 1)
                    status = 206
            length = max(0, end - start + 1) if sz > 0 else 0
            self.send_response(status)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{sz}")
            self.end_headers()
            if length > 0:
                with open(fp, "rb") as f:
                    f.seek(start)
                    rem = length
                    while rem > 0:
                        buf = f.read(min(rem, 4 * 1024 * 1024))
                        if not buf:
                            break
                        self.wfile.write(buf)
                        rem -= len(buf)

        def do_DELETE(self):
            if not self._auth():
                return
            fp = self._safe_path()
            if fp and os.path.isfile(fp) and fp.endswith((".q4exp", ".q4exp.sha256", ".q4exp.json")):
                try:
                    os.remove(fp)
                except OSError:
                    pass
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"OK")
                return
            self.send_response(403)
            self.send_header("Content-Length", "0")
            self.end_headers()

    class ThreadedTCP(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    srv = ThreadedTCP(("0.0.0.0", port), Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return th


def run_layer_gdn_chunked(
    x: torch.Tensor, args_t: tuple, *, grouped_vheads: bool, chunk_b: int = 8
) -> torch.Tensor:
    outs = []
    for b0 in range(0, x.shape[0], chunk_b):
        outs.append(ce.gdn_forward(x[b0:b0 + chunk_b], *args_t, grouped_vheads=grouped_vheads))
    return torch.cat(outs, dim=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles", default="W4_max,A_iq,B_safe")
    ap.add_argument("--out-dir", default="/tmp/q4_harmony/out")
    ap.add_argument("--persist-dir", default="<WORKSTATION_HOME>/q4_harmony_quant/persist")
    ap.add_argument("--cache-dir", default="/tmp/q4_harmony/cache")
    ap.add_argument("--corpus", default="/tmp/q4_harmony/eval_corpus_16x256.npz")
    ap.add_argument("--model-repo", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--gram-repo", default="gostar77/qwen4-35b-a3b-hessians")
    ap.add_argument("--min-free-gb", type=float, default=14.0, help="Pause before next layer if /tmp free < N GB")
    ap.add_argument("--serve-port", type=int, default=18421)
    ap.add_argument("--token-file", default="/tmp/q4_harmony/lan_token.txt")
    ap.add_argument("--pack-mtp", action="store_true", default=True)
    ap.add_argument("--emit-sidecars", action="store_true", default=True)
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download
    from safetensors.torch import safe_open

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.persist_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)

    # Start authenticated LAN drain server
    if os.path.exists(args.token_file):
        lan_tok = open(args.token_file).read().strip()
    else:
        lan_tok = secrets.token_hex(16)
        with open(args.token_file, "w") as tf:
            os.chmod(args.token_file, 0o600) if hasattr(os, "chmod") else None
            tf.write(lan_tok)
    start_lan_server(args.out_dir, args.serve_port, lan_tok)
    print(f"[LAN] Authenticated HTTP Range+DELETE server listening on :{args.serve_port} (out={args.out_dir})", flush=True)

    n_gpus = torch.cuda.device_count()
    assert n_gpus >= 1, "No CUDA GPU detected!"
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1") if n_gpus >= 2 else dev0
    print(f"=== Harmony Single-Pass Quant+Eval | GPUs={n_gpus} ({torch.cuda.get_device_name(0)}) | profiles={args.profiles} ===", flush=True)
    print(f"Free: /tmp={shutil.disk_usage(args.out_dir).free/1e9:.1f} GB, persist={shutil.disk_usage(args.persist_dir).free/1e9:.1f} GB", flush=True)

    prof_names = [p.strip() for p in args.profiles.split(",") if p.strip()]
    prof_cfgs = {pn: dict(cq.PROFILES[pn]) for pn in prof_names}

    # Index, local imatrix & RCO prior
    idx_path = hf_hub_download(args.model_repo, "model.safetensors.index.json", local_dir=args.cache_dir)
    weight_map: Dict[str, str] = json.load(open(idx_path))["weight_map"]
    im_path = os.path.join(args.cache_dir, "imatrix_unsloth.gguf_file")
    if not os.path.exists(im_path):
        im_path = hf_hub_download("unsloth/Qwen4-35B-A3B-GGUF", "imatrix_unsloth.gguf_file", local_dir=args.cache_dir)
    rco_path = os.path.join(args.cache_dir, "gsq_iq3_xxs.rco.txt")
    if not os.path.exists(rco_path):
        rco_path = hf_hub_download("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
                                   "tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.rco-allocation.txt",
                                   local_dir=args.cache_dir)
    im = cq.parse_gguf_imatrix(im_path)
    rco_txt = open(rco_path).read()

    allocs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    probs_ref = counts_ref = None
    for pn in prof_names:
        pc = prof_cfgs[pn]
        gi, di, probs, counts = cq.solve_expert_allocation(
            im, rco_txt, pc["exp_target_gb"], pc["q8_outliers"],
            min_exp_fmt=pc["min_exp_fmt"], w6_outliers=pc["w6_outliers"],
        )
        allocs[pn] = (gi, di)
        probs_ref, counts_ref = probs, counts
        print(
            f"  [alloc {pn:7s}] gu={ {cq.LADDER[i]: int((gi==i).sum()) for i in range(len(cq.LADDER)) if (gi==i).any()} } "
            f"dn={ {cq.LADDER[i]: int((di==i).sum()) for i in range(len(cq.LADDER)) if (di==i).any()} }",
            flush=True,
        )
    np.save(os.path.join(args.persist_dir, "expert_probs_40x256.npy"), probs_ref.astype(np.float32))
    cq.write_profile_q4p(os.path.join(args.persist_dir, "expert_freq_40x256.q4p"), counts_ref, probs_ref)
    del im
    gc.collect()

    # Load pre-extracted real held-out 16x256 corpus + exact BF16 PLE embeddings (16.8 MB!)
    corp = np.load(args.corpus, allow_pickle=True)
    tok_all = corp["tok_all"].astype(np.int64)      # [16, 257]
    domains = [str(x) for x in corp["domains"].tolist()]
    ple_bf16 = corp["ple_emb_bf16"]                 # [16, 256, 2048] uint16
    ple_emb_cpu = torch.from_numpy((ple_bf16.astype(np.uint32) << 16).view(np.float32).copy())
    inp_ids = tok_all[:, :-1]                       # [16, 256]
    tgt_ids = tok_all[:, 1:]                        # [16, 256]
    B, T = inp_ids.shape
    print(f"  [corpus] {B}x{T} = {B*T} real tokens + exact BF16 PLE loaded | domains={ {d: domains.count(d) for d in sorted(set(domains))} }", flush=True)

    # Pin shards 00031, 00032, 00033 in /tmp cache (hold ~98% of dense + lm_head + embed + MTP)
    pinned_shards = {
        "model-00031-of-00033.safetensors",
        "model-00032-of-00033.safetensors",
        "model-00033-of-00033.safetensors",
    }
    print("[init] Ensuring pinned shards 00031..00033 are ready...", flush=True)
    for sn in sorted(pinned_shards):
        hf_hub_download(args.model_repo, sn, local_dir=args.cache_dir)
    print(f"[init] Pinned shards ready. /tmp free={shutil.disk_usage(args.out_dir).free/1e9:.1f} GB", flush=True)

    # Check PLE 64-bit metadata tensors inside shard 33
    with safe_open(os.path.join(args.cache_dir, "model-00033-of-00033.safetensors"), framework="pt", device="cpu") as sf33:
        sk = set(sf33.keys())
        for pk in (
            "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets",
        ):
            if pk in sk:
                vals = sf33.get_tensor(pk).reshape(-1).tolist()
                print(f"  [PLE meta] {pk.split('.')[-1]} len={len(vals)} first3={vals[:3]}", flush=True)

    # Map every shard -> all non-expert text keys inside it (for eager stray-dense caching)
    shard_dense_keys: Dict[str, List[str]] = {}
    for k, sn in weight_map.items():
        if not cq.should_skip_hf_key(k) and not k.startswith("mtp."):
            shard_dense_keys.setdefault(sn, []).append(k)

    # Precompute which shards hold experts for each layer
    def layer_exp_shards(l: int) -> List[str]:
        s1 = weight_map[f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"]
        s2 = weight_map[f"model.language_model.layers.{l}.mlp.experts.down_proj"]
        return [s1] if s1 == s2 else [s1, s2]

    def layer_dense_keys(l: int) -> List[str]:
        pfx = f"model.language_model.layers.{l}."
        return sorted(k for k in weight_map if k.startswith(pfx) and not cq.should_skip_hf_key(k))

    def layer_gram_rels(l: int) -> List[str]:
        is_qsa = (l % 4 == 3)
        out = [
            f"grams/gram.r0.blk.{l}.ffn_gate_up_exps.bin",
            f"grams/gram.r0.blk.{l}.ffn_down_exps.bin",
            f"grams/gram.r0.blk.{l}.ffn_gate_up_shexp.bin",
            f"grams/experts/blk.{l}.ffn_down_exps.tar",
        ]
        if is_qsa:
            out += [f"grams/blk.{l}.attn_qkv.input.safetensors", f"grams/blk.{l}.attn_output.input.safetensors"]
        else:
            out += [f"grams/blk.{l}.ssm_inz.input.safetensors", f"grams/blk.{l}.ssm_out.input.safetensors"]
        return out

    def prefetch_layer(l: int) -> None:
        if l >= 40:
            return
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

    stray_dir = os.path.join(args.persist_dir, "stray_dense")
    os.makedirs(stray_dir, exist_ok=True)
    eval_ckpt = os.path.join(args.persist_dir, "eval_ckpt.pt")

    # Initialize or resume hidden states R_bf16 & R_prof[pn] on CPU RAM (134 MB each)
    if os.path.exists(eval_ckpt):
        ck = torch.load(eval_ckpt, map_location="cpu", weights_only=False)
        start_layer = int(ck["next_layer"])
        R_bf16_cpu = ck["R_bf16"]
        R_prof_cpu = ck["R_prof"]
        taps_bf16 = ck["taps_bf16"]
        taps_prof = ck["taps_prof"]
        qsa_v_means = ck["qsa_v_means"]
        layer_cos = ck["layer_cos"]
        norm_log = ck["norm_log"]
        ablations = ck["ablations"]
        exp_reports = ck["exp_reports"]
        print(f"[RESUME] Resuming lockstep quant+eval at layer L{start_layer:02d}", flush=True)
    else:
        with safe_open(os.path.join(args.cache_dir, weight_map["model.language_model.embed_tokens.weight"]), framework="pt", device="cpu") as sf:
            ew = sf.get_tensor("model.language_model.embed_tokens.weight")
            e0 = ew[torch.from_numpy(inp_ids).long()].float()  # [B, T, 2048]
            # Save minimal embeddings for DFlash2 eval (seq 0 tokens + mask 248077)
            df_u = np.unique(np.concatenate([tok_all[0], np.array([248077], dtype=np.int64)]))
            df_e = ew[torch.from_numpy(df_u).long()].to(torch.bfloat16).view(torch.uint16).numpy()
            np.savez(os.path.join(args.persist_dir, "dflash2_tok_emb_bf16.npz"), ids=df_u, emb_u16=df_e)
            del ew
        R_bf16_cpu = e0.unsqueeze(2).repeat(1, 1, 4, 1).reshape(B, T, 8192).contiguous()
        R_prof_cpu = {pn: R_bf16_cpu.clone() for pn in prof_names}
        taps_bf16 = {}
        taps_prof = {pn: {} for pn in prof_names}
        qsa_v_means = {}
        layer_cos = {pn: [] for pn in prof_names}
        norm_log = []
        ablations = {}
        exp_reports = {pn: [] for pn in prof_names}
        start_layer = 0
        del e0

    # Persistent append-safe dense output files (live on persist_dir NVMe ~5.7 GB total, pulled at end)
    dense_part_dir = os.path.join(args.persist_dir, "dense_layers")
    os.makedirs(dense_part_dir, exist_ok=True)
    tap_layers = {20: 0, 24: 1, 28: 2, 32: 3, 36: 4}

    def load_gram_local(rel_path: str, dev: torch.device, tile_gdn: bool = False) -> Optional[torch.Tensor]:
        gp = os.path.join(args.cache_dir, rel_path)
        if not os.path.exists(gp):
            try:
                gp = hf_hub_download(args.gram_repo, rel_path, repo_type="dataset", local_dir=args.cache_dir)
            except Exception as e:
                print(f"  [warn] Gram miss {rel_path}: {e}", flush=True)
                return None
        H = cq.load_gram_safetensors(gp, dev) if rel_path.endswith(".safetensors") else cq.load_radgram2_bytes(open(gp, "rb").read(), dev)[0]
        if tile_gdn:
            H = cq.gdn_vhead_grouped_to_tiled_gram(H, 128)
        return H

    def wait_for_tmp_space() -> None:
        while shutil.disk_usage(args.out_dir).free < args.min_free_gb * 1e9:
            free_gb = shutil.disk_usage(args.out_dir).free / 1e9
            print(f"  [backpressure] /tmp free={free_gb:.1f} GB < {args.min_free_gb:.1f} GB; waiting for PC LAN puller...", flush=True)
            time.sleep(5.0)

    def harvest_stray_dense(shard_name: str, cur_layer: int) -> None:
        if shard_name in pinned_shards:
            return
        sp = os.path.join(args.cache_dir, shard_name)
        keys = shard_dense_keys.get(shard_name, [])
        todo_k = []
        for k in keys:
            m = re.match(r"^model\.language_model\.layers\.(\d+)\.", k)
            if m and int(m.group(1)) > cur_layer:
                out_pt = os.path.join(stray_dir, k.replace("/", "_") + ".pt")
                if not os.path.exists(out_pt):
                    todo_k.append((k, out_pt))
        if todo_k and os.path.exists(sp):
            with safe_open(sp, framework="pt", device="cpu") as sf:
                for k, out_pt in todo_k:
                    torch.save(sf.get_tensor(k).clone(), out_pt)
            print(f"    [stray] Cached {len(todo_k)} future dense keys from {shard_name}", flush=True)

    # Background prefetcher for layer L+1
    bg_exec = ThreadPoolExecutor(max_workers=1)
    pf_future = bg_exec.submit(prefetch_layer, start_layer) if start_layer < 40 else None
    t_run0 = time.time()

    try:
        for l in range(start_layer, 40):
            wait_for_tmp_space()
            tl0 = time.time()
            if pf_future is not None:
                pf_future.result()
            t_dl = time.time() - tl0
            # Start prefetching L+1 asynchronously while both V100s crunch layer L!
            pf_future = bg_exec.submit(prefetch_layer, l + 1) if (l + 1) < 40 else None

            tq0 = time.time()
            is_qsa = (l % 4 == 3)

            # 1) Load layer L BF16 dense weights (from pinned 00031..00033, stray cache, or layer shard)
            dkeys = layer_dense_keys(l)
            bf16_sd: Dict[str, torch.Tensor] = {}
            by_sh: Dict[str, List[str]] = {}
            for k in dkeys:
                stray_p = os.path.join(stray_dir, k.replace("/", "_") + ".pt")
                if os.path.exists(stray_p):
                    bf16_sd[k] = torch.load(stray_p, map_location="cpu", weights_only=True)
                else:
                    by_sh.setdefault(weight_map[k], []).append(k)
            for sn, ks in by_sh.items():
                sp = os.path.join(args.cache_dir, sn)
                if not os.path.exists(sp):
                    sp = hf_hub_download(args.model_repo, sn, local_dir=args.cache_dir)
                with safe_open(sp, framework="pt", device="cpu") as sf:
                    for k in ks:
                        bf16_sd[k] = sf.get_tensor(k)

            # 2) Quantize layer L dense tensors (dedup across W4_max, A_iq, B_safe + hc_w4 sidecar)
            # Caches (Hinv, hdiag, dead, H_rot) for exact globalH closed-form scale refit (#61)!
            gcache: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            def get_hinv_l(grel: str, fwht: int, sign: bool, tile_gdn: bool):
                ck = f"{grel}:{fwht}:{int(sign)}:{int(tile_gdn)}"
                if ck not in gcache:
                    H = load_gram_local(grel, dev0, tile_gdn=tile_gdn)
                    if H is None:
                        return None
                    Hr = cq.rotate_gram_fwht(H, fwht, sign)
                    del H
                    hinv, hd, dead = cq.prepare_hinv(Hr)
                    gcache[ck] = (hinv, hd, dead, Hr)
                return gcache[ck]

            # Store unpacked FP32 weights per profile in-memory for instant lockstep eval!
            q_dense_mem: Dict[str, Dict[int, torch.Tensor]] = {pn: {} for pn in prof_names}
            dfps = {pn: open(os.path.join(dense_part_dir, f"dl_{l:02d}_{pn}.bin"), "wb") for pn in prof_names}
            drecs: Dict[str, List[dict]] = {pn: [] for pn in prof_names}
            hc_fp = open(os.path.join(dense_part_dir, f"hc4_{l:02d}.bin"), "wb") if args.emit_sidecars else None
            hc_recs: List[dict] = []

            try:
                for k in dkeys:
                    for lname, tid, lid, rh, t, is_prom in cq.expand_and_normalize_hf_tensor(k, bf16_sd[k], norm_log):
                        pt_shape = list(t.shape)
                        ggml_dims = list(reversed(pt_shape))
                        needed: Dict[tuple, None] = {}
                        pps = {}
                        for pn in prof_names:
                            spc = cq.dense_policy(tid, lid, prof_cfgs[pn])
                            pps[pn] = spc
                            needed[spc] = None
                        want_hc = args.emit_sidecars and tid in (
                            cq.TID_HC_ATTN_DOWN, cq.TID_HC_ATTN_UP, cq.TID_HC_FFN_DOWN, cq.TID_HC_FFN_UP
                        )
                        hc_spc = ("W4", 64, tid in (cq.TID_HC_ATTN_UP, cq.TID_HC_FFN_UP), None, False)
                        if want_hc:
                            needed[hc_spc] = None

                        # H-SQNR ablation on L0 qkv, L0 hc_attn_up, L19 q_proj
                        if lname in (
                            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                            "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
                            "model.language_model.layers.19.self_attn.q_proj.weight",
                        ):
                            _, _, sg_a, gr_a, tg_a = next(iter(needed.keys()))
                            Wsub = t.float().to(dev0)
                            ab = {}
                            for afmt in ("W3", "W4", "W6", "Q8"):
                                if pt_shape[1] % 512 != 0 and afmt in ("W3", "W6"):
                                    continue
                                Wr_a = cq.apply_fwht(Wsub, 64, sg_a)
                                hp_a = get_hinv_l(gr_a, 64, sg_a, tg_a) if gr_a else None
                                if hp_a is not None:
                                    hinv_a, hd_a, dead_a, Hr_a = hp_a
                                    qa, sa_u, _, _ = cq.quantize_gptq(Wr_a, hinv_a, hd_a, dead_a, afmt, scale_shifted=True)
                                    sa_u = cq.refit_scales_global_h(Wr_a, qa, sa_u, Hr_a, afmt, scale_shifted=True)
                                    dq_a = torch.from_numpy(cq.dequant_matrix_py(afmt, cq.pack_matrix(afmt, qa, sa_u), pt_shape[0], pt_shape[1], exp_bias=7)).to(dev0)
                                    ea_m = Wr_a - dq_a
                                    s_a = float(((Wr_a @ Hr_a) * Wr_a).sum().item())
                                    n_a = float(((ea_m @ Hr_a) * ea_m).sum().item())
                                else:
                                    _, _, dq_a = cq.quantize_rtn(Wr_a, afmt, scale_shifted=True)
                                    s_a, n_a = float(Wr_a.pow(2).sum()), float((Wr_a - dq_a).pow(2).sum())
                                ab[afmt] = round(10.0 * math.log10((s_a + 1e-30) / (n_a + 1e-30)), 2)
                            ablations[lname] = ab
                            print(f"    [ablate] {lname}: {ab}", flush=True)
                            del Wsub

                        built = {}
                        for spc in needed:
                            fmt, fwht, use_sign, grel, tile_gdn = spc
                            elig = (fmt in cq.FMT_META and t.ndim == 2 and pt_shape[0] % 32 == 0 and
                                    pt_shape[1] % (512 if fmt in ("W2", "W3", "W6") else 256) == 0)
                            if elig:
                                Wg = cq.apply_fwht(t.float().to(dev0), fwht, use_sign)
                                hp = get_hinv_l(grel, fwht, use_sign, tile_gdn) if grel else None
                                if hp is not None:
                                    hinv_d, hd_d, dead_d, Hr_d = hp
                                    q_np, s_u16, sig, nse = cq.quantize_gptq(Wg, hinv_d, hd_d, dead_d, fmt, scale_shifted=True)
                                    if fmt != "Q8":
                                        s_u16 = cq.refit_scales_global_h(Wg, q_np, s_u16, Hr_d, fmt, scale_shifted=True)
                                    meth = "gptq+globalH" if fmt != "Q8" else "gptq"
                                else:
                                    q_np, s_u16, dq = cq.quantize_rtn(Wg, fmt, scale_shifted=True)
                                    sig, nse = float(Wg.pow(2).sum()), float((Wg - dq).pow(2).sum())
                                    meth = "rtn"
                                    del dq
                                sv_r = s_u16.view(np.float16).astype(np.float32)
                                s_rat = sv_r.max(axis=1) / np.maximum(sv_r.min(axis=1), 1e-12)
                                if l in (0, 3, 19, 39) and fmt in ("W4", "W6"):
                                    ablations[f"lpbq_sratio:{lname}:{fmt}"] = {"med": round(float(np.median(s_rat)), 2), "p95": round(float(np.percentile(s_rat, 95)), 2)}
                                del Wg
                                sa = cq.audit_fp16_scales(s_u16, f"{lname}:{fmt}", True, cq.CANONICAL_EXP_BIAS)
                                db = 10.0 * math.log10((sig + 1e-30) / (nse + 1e-30))
                                blob = cq.pack_matrix(fmt, q_np, s_u16)
                                # Exact round-trip dequant -> unrotate for lockstep eval!
                                w_dq = torch.from_numpy(cq.dequant_matrix_py(fmt, blob, pt_shape[0], pt_shape[1], exp_bias=cq.CANONICAL_EXP_BIAS))
                                if fwht > 0:
                                    wd_g = cq.apply_fwht(w_dq.to(dev0), fwht, False)
                                    if use_sign:
                                        wd_g = (wd_g.reshape(-1, pt_shape[1] // fwht, fwht) * cq.sign_vector(fwht, dev0)).reshape(pt_shape)
                                    w_dq = wd_g.cpu()
                                    del wd_g
                                mb = {
                                    "name": lname, "tid": tid, "layer": lid, "region_hint": rh,
                                    "shape": pt_shape, "ggml_dims": ggml_dims,
                                    "fmt": fmt, "fmt_id": cq.FMT_META[fmt]["id"],
                                    "layout_mode": cq.LAYOUT_HVX_TILE32, "scale_exp_bias": cq.CANONICAL_EXP_BIAS,
                                    "fwht": fwht, "fwht_seed": cq.FWHT_SEED_CANONICAL if use_sign else 0,
                                    "flags": cq.TFLAG_FWHT_SIGNS if use_sign else 0,
                                    "method": meth, "sqnr_db": round(db, 3), "scale_audit": sa,
                                }
                                built[spc] = (blob, mb, w_dq)
                            else:
                                if fmt == "BF16":
                                    u16 = t.to(torch.bfloat16).view(torch.uint16).numpy()
                                    blob, fid = u16.tobytes(), cq.FMT_BF16
                                    w_dq = torch.from_numpy((u16.astype(np.uint32) << 16).view(np.float32).copy())
                                elif fmt == "FP16":
                                    f16 = t.float().numpy().astype(np.float16)
                                    blob, fid = f16.tobytes(), cq.FMT_FP16
                                    w_dq = torch.from_numpy(f16.astype(np.float32))
                                else:
                                    f32 = t.float().numpy().astype(np.float32)
                                    blob, fid = f32.tobytes(), cq.FMT_F32
                                    w_dq = torch.from_numpy(f32.copy())
                                mb = {
                                    "name": lname, "tid": tid, "layer": lid, "region_hint": rh,
                                    "shape": pt_shape, "ggml_dims": ggml_dims,
                                    "fmt": fmt, "fmt_id": fid, "layout_mode": cq.LAYOUT_ROW_MAJOR,
                                    "scale_exp_bias": 0, "fwht": 0, "fwht_seed": 0,
                                    "flags": cq.TFLAG_PROMOTED_F32 if (fid == cq.FMT_F32 and is_prom) else 0,
                                    "method": "raw",
                                }
                                built[spc] = (blob, mb, w_dq)

                        for pn in prof_names:
                            blob, mb, w_dq = built[pps[pn]]
                            off, nb = cq.write_aligned(dfps[pn], blob, cq.Q4_ALIGN_HVX)
                            drecs[pn].append(dict(mb, offset=off, nbytes=nb))
                            q_dense_mem[pn][tid] = w_dq
                        if want_hc:
                            blob, mb, _ = built[hc_spc]
                            off, nb = cq.write_aligned(hc_fp, blob, cq.Q4_ALIGN_HVX)
                            hc_recs.append(dict(mb, offset=off, nbytes=nb))
            finally:
                for fp in dfps.values():
                    fp.close()
                if hc_fp:
                    hc_fp.close()
            for pn in prof_names:
                with open(os.path.join(dense_part_dir, f"dl_{l:02d}_{pn}.json"), "w") as jf:
                    json.dump(drecs[pn], jf)
            if args.emit_sidecars:
                with open(os.path.join(dense_part_dir, f"hc4_{l:02d}.json"), "w") as jf:
                    json.dump(hc_recs, jf)
            gcache.clear()

            # 3) Dual-V100 parallel routed-expert GPTQ (e=0..127 on cuda:0, e=128..255 on cuda:1!)
            k_gu = f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"
            k_dn = f"model.language_model.layers.{l}.mlp.experts.down_proj"
            sh_gu, sh_dn = weight_map[k_gu], weight_map[k_dn]
            p_gu = os.path.join(args.cache_dir, sh_gu)
            p_dn = os.path.join(args.cache_dir, sh_dn)
            with safe_open(p_gu, framework="pt", device="cpu") as sf:
                W_gu_all = sf.get_tensor(k_gu)
            with safe_open(p_dn, framework="pt", device="cpu") as sf:
                W_dn_all = sf.get_tensor(k_dn)

            H_gu = load_gram_local(f"grams/gram.r0.blk.{l}.ffn_gate_up_exps.bin", dev0)
            hp_gu_0 = cq.prepare_hinv(cq.rotate_gram_fwht(H_gu, 64, False)) if H_gu is not None else None
            hp_gu_1 = tuple(x.to(dev1) for x in hp_gu_0) if (hp_gu_0 is not None and dev1 != dev0) else hp_gu_0
            del H_gu

            H_dn_p = load_gram_local(f"grams/gram.r0.blk.{l}.ffn_down_exps.bin", dev0)
            hp_dn_0 = cq.prepare_hinv(cq.rotate_gram_fwht(H_dn_p, 64, False)) if H_dn_p is not None else None
            hp_dn_1 = tuple(x.to(dev1) for x in hp_dn_0) if (hp_dn_0 is not None and dev1 != dev0) else hp_dn_0
            del H_dn_p

            tar_p = os.path.join(args.cache_dir, f"grams/experts/blk.{l}.ffn_down_exps.tar")
            per_exp_grams: Dict[int, bytes] = {}
            with tarfile.open(tar_p, "r") as tf:
                for mem in tf.getmembers():
                    m_e = re.search(r"ffn_down_exps\.(\d+)\.bin$", mem.name)
                    if m_e:
                        per_exp_grams[int(m_e.group(1))] = tf.extractfile(mem).read()

            exp_results: List[dict] = [{"gu": {}, "dn": {}} for _ in range(256)]

            def quant_expert_slice_batched(e_lo: int, e_hi: int, dev: torch.device, hp_gu, hp_dn_pool) -> int:
                """40x faster batched GPU GPTQ (bit-exact math vs scalar per-expert loop!):
                - gate_up shares ONE pooled Hinv -> stack 32 experts [32768, 2048] per GPTQ call!
                - down_proj has per-expert 512x512 Hinv -> torch.bmm batch of 16 experts [16, 2048, 512]!"""
                used_pe = 0
                with torch.no_grad():
                    # A) Batched gate_up grouped by unique format fg
                    by_fg: Dict[str, List[int]] = {}
                    for e in range(e_lo, e_hi):
                        for fg in set(cq.LADDER[int(allocs[pn][0][l, e])] for pn in prof_names):
                            by_fg.setdefault(fg, []).append(e)
                    for fg, elist in sorted(by_fg.items()):
                        for c0 in range(0, len(elist), 16):
                            sub = elist[c0:c0 + 16]
                            ws = []
                            for e in sub:
                                wgu = W_gu_all[e].float()
                                if wgu.shape == (2048, 1024):
                                    wgu = wgu.T.contiguous()
                                ws.append(wgu)
                            W_stk = cq.apply_fwht(torch.cat(ws, dim=0).to(dev), 64, False)  # [16*1024, 2048]
                            if hp_gu is not None:
                                q_all, s_all, _, _ = cq.quantize_gptq(W_stk, *hp_gu, fg, row_chunk=16384, scale_shifted=True)
                                hdg = hp_gu[1].cpu().numpy()
                            else:
                                q_all, s_all, _ = cq.quantize_rtn(W_stk, fg, scale_shifted=True)
                                hdg = None
                            W_cpu = W_stk.cpu().numpy()
                            del W_stk
                            for idx_i, e in enumerate(sub):
                                r0 = idx_i * 1024
                                qg, sg = q_all[r0:r0 + 512], s_all[r0:r0 + 512]
                                qu, su = q_all[r0 + 512:r0 + 1024], s_all[r0 + 512:r0 + 1024]
                                bg, bu = cq.pack_matrix(fg, qg, sg), cq.pack_matrix(fg, qu, su)
                                dqg = cq.dequant_matrix_py(fg, bg, 512, 2048, exp_bias=cq.CANONICAL_EXP_BIAS)
                                dqu = cq.dequant_matrix_py(fg, bu, 512, 2048, exp_bias=cq.CANONICAL_EXP_BIAS)
                                wg_c, wu_c = W_cpu[r0:r0 + 512], W_cpu[r0 + 512:r0 + 1024]
                                if hdg is not None:
                                    s1 = float(((wg_c ** 2) * hdg).sum() + ((wu_c ** 2) * hdg).sum())
                                    n1 = float((((wg_c - dqg) ** 2) * hdg).sum() + (((wu_c - dqu) ** 2) * hdg).sum())
                                else:
                                    s1 = float((wg_c ** 2).sum() + (wu_c ** 2).sum())
                                    n1 = float(((wg_c - dqg) ** 2).sum() + ((wu_c - dqu) ** 2).sum())
                                exp_results[e]["gu"][fg] = (
                                    bg, bu, 10.0 * math.log10((s1 + 1e-30) / (n1 + 1e-30)),
                                    cq.audit_fp16_scales(sg, f"L{l}.e{e}.g.{fg}", True, cq.CANONICAL_EXP_BIAS),
                                    cq.audit_fp16_scales(su, f"L{l}.e{e}.u.{fg}", True, cq.CANONICAL_EXP_BIAS),
                                )

                    # B) Precompute per-expert 512x512 Hinv ONCE for [e_lo, e_hi) on CPU/GPU
                    hinv_map = {}
                    for e in range(e_lo, e_hi):
                        hpd = hp_dn_pool
                        if e in per_exp_grams:
                            He, nrows = cq.load_radgram2_bytes(per_exp_grams[e], dev)
                            if nrows >= 2048:
                                hpd = cq.prepare_hinv(cq.rotate_gram_fwht(He, 64, False), damp_frac=0.01)
                                used_pe += 1
                            elif nrows >= 512:
                                hpd = cq.prepare_hinv(cq.rotate_gram_fwht(He, 64, False), nrows=nrows, full_rank_ref=2048)
                                used_pe += 1
                            del He
                        hinv_map[e] = tuple(t.cpu() for t in hpd) if hpd is not None else None

                    # C) Batched down_proj GPTQ via torch.bmm (16 experts simultaneously!)
                    by_fd: Dict[str, List[int]] = {}
                    for e in range(e_lo, e_hi):
                        for fd in set(cq.LADDER[int(allocs[pn][1][l, e])] for pn in prof_names):
                            by_fd.setdefault(fd, []).append(e)
                    for fd, elist in sorted(by_fd.items()):
                        for c0 in range(0, len(elist), 16):
                            sub = elist[c0:c0 + 16]
                            wds = []
                            for e in sub:
                                wd = W_dn_all[e].float()
                                if wd.shape == (512, 2048):
                                    wd = wd.T.contiguous()
                                wds.append(wd)
                            Wb = cq.apply_fwht(torch.stack(wds, dim=0).to(dev), 64, False)  # [Be, 2048, 512]
                            if hinv_map[sub[0]] is not None:
                                Hi_b = torch.stack([hinv_map[e][0] for e in sub], dim=0).to(dev)
                                hd_b = torch.stack([hinv_map[e][1] for e in sub], dim=0).to(dev)
                                dd_b = torch.stack([hinv_map[e][2] for e in sub], dim=0).to(dev)
                                qb, sb, sigs, nses = cq.quantize_gptq_batched_bmm(Wb, Hi_b, hd_b, dd_b, fd, scale_shifted=True)
                                del Hi_b, hd_b, dd_b
                            else:
                                qb = np.empty((len(sub), 2048, 512), dtype=np.int8 if fd == "Q8" else np.uint8)
                                sb = np.empty((len(sub), 2048, 8), dtype=np.uint16)
                                sigs, nses = [], []
                                for ii in range(len(sub)):
                                    qi, si, dqi = cq.quantize_rtn(Wb[ii], fd, scale_shifted=True)
                                    qb[ii], sb[ii] = qi, si
                                    sigs.append(float(Wb[ii].pow(2).sum()))
                                    nses.append(float((Wb[ii] - dqi).pow(2).sum()))
                            del Wb
                            for ii, e in enumerate(sub):
                                exp_results[e]["dn"][fd] = (
                                    cq.pack_matrix(fd, qb[ii], sb[ii]),
                                    10.0 * math.log10((sigs[ii] + 1e-30) / (nses[ii] + 1e-30)),
                                    cq.audit_fp16_scales(sb[ii], f"L{l}.e{e}.d.{fd}", True, cq.CANONICAL_EXP_BIAS),
                                )
                    hinv_map.clear()
                return used_pe

            if n_gpus >= 2:
                with ThreadPoolExecutor(max_workers=2) as gp:
                    f0 = gp.submit(quant_expert_slice_batched, 0, 128, dev0, hp_gu_0, hp_dn_0)
                    f1 = gp.submit(quant_expert_slice_batched, 128, 256, dev1, hp_gu_1, hp_dn_1)
                    n_pe = f0.result() + f1.result()
            else:
                n_pe = quant_expert_slice_batched(0, 256, dev0, hp_gu_0, hp_dn_0)
            del hp_gu_0, hp_gu_1, hp_dn_0, hp_dn_1, per_exp_grams

            # Write layer_XX_<pn>.q4exp + .json (tmp files, renamed atomically after .sha256!)
            exp_metas: Dict[str, List[dict]] = {pn: [] for pn in prof_names}
            sq_gu = {pn: 0.0 for pn in prof_names}
            sq_dn = {pn: 0.0 for pn in prof_names}
            for pn in prof_names:
                tmp_lp = os.path.join(args.out_dir, f".tmp_layer_{l:02d}_{pn}.q4exp")
                final_lp = os.path.join(args.out_dir, f"layer_{l:02d}_{pn}.q4exp")
                h = hashlib.sha256()
                with open(tmp_lp, "wb") as fout:
                    for e in range(256):
                        fg = cq.LADDER[int(allocs[pn][0][l, e])]
                        fd = cq.LADDER[int(allocs[pn][1][l, e])]
                        bg, bu, dbg, sag, sau = exp_results[e]["gu"][fg]
                        bd, dbd, sad = exp_results[e]["dn"][fd]
                        rec_b = bg + bu + bd
                        assert len(rec_b) % 4096 == 0 and len(rec_b) <= cq.VTCM_MAX_EXPERT_BYTES
                        off = fout.tell()
                        fout.write(rec_b)
                        h.update(rec_b)
                        ea = cq.ScaleAuditAccumulator()
                        ea.update(sag); ea.update(sau); ea.update(sad)
                        sq_gu[pn] += dbg
                        sq_dn[pn] += dbd
                        exp_metas[pn].append({
                            "e": e, "offset": off, "total": len(rec_b),
                            "gate_b": len(bg), "up_b": len(bu), "down_b": len(bd),
                            "gu_fmt": fg, "dn_fmt": fd, "fwht": 64,
                            "gu_db": round(dbg, 2), "dn_db": round(dbd, 2),
                            "scale_audit": ea.to_dict(),
                        })
                os.replace(tmp_lp, final_lp)
                with open(final_lp + ".json", "w") as jf:
                    json.dump(exp_metas[pn], jf)
                # Keep JSON metadata copy on persist_dir too in case out_dir copy is drained
                with open(os.path.join(dense_part_dir, f"layer_{l:02d}_{pn}.q4exp.json"), "w") as jf:
                    json.dump(exp_metas[pn], jf)
                with open(final_lp + ".sha256", "w") as sf:
                    sf.write(f"{h.hexdigest()}  layer_{l:02d}_{pn}.q4exp\n")
                exp_reports[pn].append({
                    "layer": l, "mb": round(os.path.getsize(final_lp) / 1e6, 2),
                    "gu_db": round(sq_gu[pn] / 256, 2), "dn_db": round(sq_dn[pn] / 256, 2),
                    "per_exp_h": n_pe,
                })
            del exp_results
            t_q = time.time() - tq0

            # 4) INLINE LOCKSTEP EXACT BF16 vs W4_max / A_iq / B_safe EVAL (4,096 real tokens!)
            te0 = time.time()
            with torch.no_grad():
                pfx = f"model.language_model.layers.{l}."
                def g(s): return bf16_sd[pfx + s].to(dev0, dtype=torch.float32)
                def gn(s): return bf16_sd[pfx + s].to(dev0, dtype=torch.float32) + 1.0
                Rb = R_bf16_cpu.to(dev0)
                if l == 1:
                    cw = bf16_sd[pfx + "ple.conv1d.weight"]
                    cw = (cw.squeeze(1) if cw.ndim == 3 else cw).to(dev0, dtype=torch.float32)
                    Rb = ce.ple_block_forward(
                        Rb, ple_emb_cpu.to(dev0), g("ple.key_proj.weight"), g("ple.value_proj.weight"),
                        gn("ple.norm_key.weight"), gn("ple.norm_query.weight"), gn("ple.norm_conv.weight"), cw,
                    )
                xa, ia = ce.hc_read(
                    Rb, gn("attn_hyper_connection.hc_norm.weight"),
                    g("attn_hyper_connection.input_mix_weight_down.weight"),
                    g("attn_hyper_connection.input_mix_weight_up.weight"),
                    g("attn_hyper_connection.block_inject_weight.weight"),
                )
                if l in tap_layers:
                    taps_bf16[tap_layers[l]] = xa[0].detach().cpu()
                if is_qsa:
                    vm_l = []
                    ya = ce.qsa_forward(
                        xa, g("self_attn.q_proj.weight"), g("self_attn.k_proj.weight"),
                        g("self_attn.v_proj.weight"), gn("self_attn.q_norm.weight"),
                        gn("self_attn.k_norm.weight"), g("self_attn.o_proj.weight"),
                        v_mean_out=vm_l,
                    )
                    qsa_v_means[l] = vm_l[0]
                else:
                    cw = bf16_sd[pfx + "linear_attn.conv1d.weight"]
                    cw = (cw.squeeze(1) if cw.ndim == 3 else cw).to(dev0, dtype=torch.float32)
                    ya = run_layer_gdn_chunked(
                        xa, (
                            g("linear_attn.in_proj_qkv.weight"), g("linear_attn.in_proj_z.weight"),
                            g("linear_attn.in_proj_b.weight"), g("linear_attn.in_proj_a.weight"),
                            -torch.exp(g("linear_attn.A_log").reshape(32)), g("linear_attn.dt_bias").reshape(32),
                            cw, g("linear_attn.norm.weight"), g("linear_attn.out_proj.weight"),
                        ), grouped_vheads=True, chunk_b=8,
                    )
                Rb = ce.hc_write(Rb, ya, ia)
                xf, iff = ce.hc_read(
                    Rb, gn("mlp_hyper_connection.hc_norm.weight"),
                    g("mlp_hyper_connection.input_mix_weight_down.weight"),
                    g("mlp_hyper_connection.input_mix_weight_up.weight"),
                    g("mlp_hyper_connection.block_inject_weight.weight"),
                )
                yf, _, _ = ce.moe_forward_bf16(
                    xf, g("mlp.gate.weight"), g("mlp.shared_expert_gate.weight"),
                    g("mlp.shared_expert.gate_proj.weight"), g("mlp.shared_expert.up_proj.weight"),
                    g("mlp.shared_expert.down_proj.weight"), W_gu_all, W_dn_all,
                )
                Rb = ce.hc_write(Rb, yf, iff)
                R_bf16_cpu = Rb.cpu()
                del Rb, xa, ia, ya, xf, iff, yf, bf16_sd, W_gu_all, W_dn_all

                c_msgs = []
                for pn in prof_names:
                    qm = q_dense_mem[pn]
                    def qg_t(tid): return qm[tid].to(dev0)
                    Rp = R_prof_cpu[pn].to(dev0)
                    if l == 1:
                        Rp = ce.ple_block_forward(
                            Rp, ple_emb_cpu.to(dev0), qg_t(cq.TID_PLE_KEY), qg_t(cq.TID_PLE_VALUE),
                            qg_t(cq.TID_PLE_NORM_KEY), qg_t(cq.TID_PLE_NORM_QUERY),
                            qg_t(cq.TID_PLE_NORM_CONV), qg_t(cq.TID_PLE_CONV1D),
                        )
                    xap, iap = ce.hc_read(
                        Rp, qg_t(cq.TID_HC_ATTN_NORM), qg_t(cq.TID_HC_ATTN_DOWN),
                        qg_t(cq.TID_HC_ATTN_UP), qg_t(cq.TID_HC_ATTN_INJECT),
                    )
                    if l in tap_layers:
                        taps_prof[pn][tap_layers[l]] = xap[0].detach().cpu()
                    if is_qsa:
                        yap = ce.qsa_forward(
                            xap, qg_t(cq.TID_ATTN_Q), qg_t(cq.TID_ATTN_K), qg_t(cq.TID_ATTN_V),
                            qg_t(cq.TID_ATTN_Q_NORM), qg_t(cq.TID_ATTN_K_NORM), qg_t(cq.TID_ATTN_OUTPUT),
                        )
                    else:
                        yap = run_layer_gdn_chunked(
                            xap, (
                                qg_t(cq.TID_GDN_QKV), qg_t(cq.TID_GDN_GATE), qg_t(cq.TID_SSM_BETA),
                                qg_t(cq.TID_SSM_ALPHA), qg_t(cq.TID_SSM_A), qg_t(cq.TID_SSM_DT_BIAS),
                                qg_t(cq.TID_SSM_CONV1D), qg_t(cq.TID_SSM_NORM), qg_t(cq.TID_SSM_OUT),
                            ), grouped_vheads=False, chunk_b=8,
                        )
                    Rp = ce.hc_write(Rp, yap, iap)
                    xfp, ifp = ce.hc_read(
                        Rp, qg_t(cq.TID_HC_FFN_NORM), qg_t(cq.TID_HC_FFN_DOWN),
                        qg_t(cq.TID_HC_FFN_UP), qg_t(cq.TID_HC_FFN_INJECT),
                    )
                    lp_path = os.path.join(args.out_dir, f"layer_{l:02d}_{pn}.q4exp")
                    with open(lp_path, "rb") as efp:
                        yfp = ce.moe_forward_q4exp(
                            xfp, qg_t(cq.TID_FFN_GATE_INP), qg_t(cq.TID_FFN_GATE_INP_SHEXP),
                            qg_t(cq.TID_FFN_GATE_SHEXP), qg_t(cq.TID_FFN_UP_SHEXP),
                            qg_t(cq.TID_FFN_DOWN_SHEXP), efp, exp_metas[pn],
                        )
                    Rp = ce.hc_write(Rp, yfp, ifp)
                    Rp_c = Rp.cpu()
                    R_prof_cpu[pn] = Rp_c
                    cs = float(F.cosine_similarity(R_bf16_cpu.reshape(-1, 8192), Rp_c.reshape(-1, 8192), dim=-1).mean().item())
                    layer_cos[pn].append(round(cs, 6))
                    c_msgs.append(f"{pn}:{cs:.5f}")
                    del Rp, xap, iap, yap, xfp, ifp, yfp
                del q_dense_mem

            # Mark layer ready for PC LAN puller (ONLY after inline eval finished reading .q4exp!)
            with open(os.path.join(args.out_dir, f"layer_{l:02d}.ready"), "w") as rf:
                rf.write(json.dumps({"layer": l, "profiles": prof_names}) + "\n")

            # Clean up finished non-pinned BF16 shards & layer Grams immediately!
            for gr in layer_gram_rels(l):
                gp = os.path.join(args.cache_dir, gr)
                if os.path.exists(gp):
                    os.remove(gp)
            future_exp_sh = set()
            for fl in range(l + 1, 40):
                future_exp_sh.update(layer_exp_shards(fl))
            for sn in set((sh_gu, sh_dn)):
                if sn not in pinned_shards and sn not in future_exp_sh:
                    harvest_stray_dense(sn, l)
                    sp = os.path.join(args.cache_dir, sn)
                    if os.path.exists(sp):
                        os.remove(sp)
            # Remove already-consumed stray files for layer l
            for k in dkeys:
                sp_st = os.path.join(stray_dir, k.replace("/", "_") + ".pt")
                if os.path.exists(sp_st):
                    os.remove(sp_st)

            # Save resume checkpoint every 4 layers (and at L39)
            if (l % 4 == 3) or l == 39:
                torch.save({
                    "next_layer": l + 1, "R_bf16": R_bf16_cpu, "R_prof": R_prof_cpu,
                    "taps_bf16": taps_bf16, "taps_prof": taps_prof, "qsa_v_means": qsa_v_means,
                    "layer_cos": layer_cos, "norm_log": norm_log, "ablations": ablations,
                    "exp_reports": exp_reports,
                }, eval_ckpt + ".tmp")
                os.replace(eval_ckpt + ".tmp", eval_ckpt)

            t_ev = time.time() - te0
            free_gb = shutil.disk_usage(args.out_dir).free / 1e9
            eta_min = ((time.time() - t_run0) / max(l - start_layer + 1, 1)) * (39 - l) / 60.0
            print(
                f"[L{l:02d}/39] dl={t_dl:4.1f}s q={t_q:4.1f}s ev={t_ev:4.1f}s | cos: {' '.join(c_msgs)} "
                f"| peH={n_pe}/256 | tmp_free={free_gb:.1f}G | ETA={eta_min:.1f}m",
                flush=True,
            )
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        bg_exec.shutdown(wait=False)

    # =========================================================================
    # STAGE 3: Global output_hc_* + lm_head (Q8, W6, W4 + 1-bit shortlist) + MTP blk.40
    # =========================================================================
    print("\n=== STAGE 3: output_hc_* + lm_head (GPTQ + 1-bit shortlist) + Full-Vocab BF16 Eval ===", flush=True)
    with safe_open(os.path.join(args.cache_dir, weight_map["lm_head.weight"]), framework="pt", device="cpu") as sf32:
        W_lm_bf16 = sf32.get_tensor("lm_head.weight")
    with safe_open(os.path.join(args.cache_dir, weight_map["model.language_model.hyper_connection_mixer.hc_norm.weight"]), framework="pt", device="cpu") as sf33:
        ohc_n = sf33.get_tensor("model.language_model.hyper_connection_mixer.hc_norm.weight")
        ohc_d = sf33.get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight")
        ohc_u = sf33.get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight")

    # Save exact 20 KiB K8V4 kv_v_center.f32
    qsa_ls = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
    kvc = torch.stack([qsa_v_means[ql] for ql in qsa_ls], dim=0).numpy().astype(np.float32)
    kvc_path = os.path.join(args.persist_dir, "kv_v_center.f32")
    kvc.tofile(kvc_path)
    shutil.copy2(kvc_path, os.path.join(args.out_dir, "kv_v_center.f32"))
    print(f"  [K8V4] Saved calibrated kv_v_center.f32 ({kvc.nbytes} B, max|mu|={np.abs(kvc).max():.4f})", flush=True)

    # Quantize output_hc_* (Q8 for all 3 profiles, + W4 for hc_w4 sidecar)
    ohc_n_f = (ohc_n.float() + 1.0).numpy().astype(np.float32)
    ohc_d_r = cq.apply_fwht(ohc_d.float().to(dev0), 64, False)
    qd_8, sd_8, _ = cq.quantize_rtn(ohc_d_r, "Q8", scale_shifted=True)
    blob_od8 = cq.pack_matrix("Q8", qd_8, sd_8)
    sa_od8 = cq.audit_fp16_scales(sd_8, "output_hc_down:Q8", True, cq.CANONICAL_EXP_BIAS)
    qd_4, sd_4, _ = cq.quantize_rtn(ohc_d_r, "W4", scale_shifted=True)
    blob_od4 = cq.pack_matrix("W4", qd_4, sd_4)
    sa_od4 = cq.audit_fp16_scales(sd_4, "output_hc_down:W4", True, cq.CANONICAL_EXP_BIAS)
    ohc_u_r = cq.apply_fwht(ohc_u.float().to(dev0), 64, True)
    qu_8, su_8, _ = cq.quantize_rtn(ohc_u_r, "Q8", scale_shifted=True)
    blob_ou8 = cq.pack_matrix("Q8", qu_8, su_8)
    sa_ou8 = cq.audit_fp16_scales(su_8, "output_hc_up:Q8", True, cq.CANONICAL_EXP_BIAS)
    qu_4, su_4, _ = cq.quantize_rtn(ohc_u_r, "W4", scale_shifted=True)
    blob_ou4 = cq.pack_matrix("W4", qu_4, su_4)
    sa_ou4 = cq.audit_fp16_scales(su_4, "output_hc_up:W4", True, cq.CANONICAL_EXP_BIAS)
    del ohc_d_r, ohc_u_r

    # Quantize lm_head with gostar77 full-Gram GPTQ + globalH scale refit in Q8, W6, W4!
    H_lm = load_gram_local("grams/output.input.safetensors", dev0)
    Hr_lm = cq.rotate_gram_fwht(H_lm, 64, False)
    hp_lm = cq.prepare_hinv(Hr_lm)
    del H_lm
    W_lm_f = W_lm_bf16.float()
    Wr_lm = torch.empty_like(W_lm_f)
    bits_1b = np.empty((248320, 2048 // 8), dtype=np.uint8)
    rnorms_f16 = np.empty((248320,), dtype=np.float16)
    for r0 in range(0, 248320, 16384):
        r1 = min(r0 + 16384, 248320)
        wrr = cq.apply_fwht(W_lm_f[r0:r1].to(dev0), 64, False)
        Wr_lm[r0:r1] = wrr.cpu()
        rnorms_f16[r0:r1] = wrr.norm(dim=1).to(torch.float16).cpu().numpy()
        bits_1b[r0:r1] = np.packbits((wrr >= 0).to(torch.uint8).cpu().numpy(), axis=1, bitorder="little")
    b1_raw, rn_raw = bits_1b.tobytes(), rnorms_f16.tobytes()

    lm_blobs, lm_audits, lm_dbs = {}, {}, {}
    for lfmt in ("Q8", "W6", "W4"):
        t_l0 = time.time()
        ql, sl, sig, nse = cq.quantize_gptq(Wr_lm, *hp_lm, lfmt, row_chunk=16384, scale_shifted=True)
        if lfmt != "Q8":
            sl = cq.refit_scales_global_h(Wr_lm, ql, sl, Hr_lm, lfmt, row_chunk=256, scale_shifted=True)
        lm_audits[lfmt] = cq.audit_fp16_scales(sl, f"lm_head:{lfmt}", True, cq.CANONICAL_EXP_BIAS)
        lm_dbs[lfmt] = round(10.0 * math.log10((sig + 1e-30) / (nse + 1e-30)), 3)
        lm_blobs[lfmt] = cq.pack_matrix(lfmt, ql, sl)
        print(f"  [lm_head {lfmt}] {len(lm_blobs[lfmt])/1e6:.2f} MB | H-SQNR={lm_dbs[lfmt]:.2f} dB | {time.time()-t_l0:.1f}s", flush=True)
    del Wr_lm, hp_lm, Hr_lm
    torch.cuda.empty_cache()
    ablations["lm_head.weight"] = dict(lm_dbs)

    # Merge per-layer dense parts into single dense_<pn>.q4part + sidecars (.q4sc) in persist_dir
    for pn in prof_names:
        dp_path = os.path.join(args.persist_dir, f"dense_{pn}.q4part")
        all_recs = []
        with open(dp_path, "wb") as fout:
            for l in range(40):
                src_b = os.path.join(dense_part_dir, f"dl_{l:02d}_{pn}.bin")
                src_j = json.load(open(os.path.join(dense_part_dir, f"dl_{l:02d}_{pn}.json")))
                with open(src_b, "rb") as fin:
                    for r in src_j:
                        fin.seek(int(r["offset"]))
                        data = fin.read(int(r["nbytes"]))
                        off, nb = cq.write_aligned(fout, data, cq.Q4_ALIGN_HVX)
                        all_recs.append(dict(r, offset=off, nbytes=nb))
            # Global output_hc_*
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
                             "layout_mode": cq.LAYOUT_HVX_TILE32, "scale_exp_bias": cq.CANONICAL_EXP_BIAS,
                             "fwht": 64, "fwht_seed": 0, "flags": 0, "method": "rtn", "scale_audit": sa_od8,
                             "offset": o_d, "nbytes": n_d})
            o_u, n_u = cq.write_aligned(fout, blob_ou8, cq.Q4_ALIGN_HVX)
            all_recs.append({"name": "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
                             "tid": cq.TID_OUTPUT_HC_UP, "layer": cq.Q4_LAYER_GLOBAL, "region_hint": cq.MHINT_DENSE,
                             "shape": [8192, 256], "ggml_dims": [256, 8192], "fmt": "Q8", "fmt_id": cq.FMT_HVX_Q8_G64,
                             "layout_mode": cq.LAYOUT_HVX_TILE32, "scale_exp_bias": cq.CANONICAL_EXP_BIAS,
                             "fwht": 64, "fwht_seed": cq.FWHT_SEED_CANONICAL, "flags": cq.TFLAG_FWHT_SIGNS,
                             "method": "rtn", "scale_audit": sa_ou8, "offset": o_u, "nbytes": n_u})
            # lm_head + 1-bit shortlist + FP16 rnorm
            lfmt = prof_cfgs[pn]["lm_fmt"]
            o_l, n_l = cq.write_aligned(fout, lm_blobs[lfmt], cq.Q4_ALIGN_PAGE)
            all_recs.append({"name": "lm_head.weight", "tid": cq.TID_OUTPUT_LM_HEAD, "layer": cq.Q4_LAYER_GLOBAL,
                             "region_hint": cq.MHINT_LM_HEAD, "shape": [248320, 2048], "ggml_dims": [2048, 248320],
                             "fmt": lfmt, "fmt_id": cq.FMT_META[lfmt]["id"], "layout_mode": cq.LAYOUT_HVX_TILE32,
                             "scale_exp_bias": cq.CANONICAL_EXP_BIAS, "fwht": 64, "fwht_seed": 0,
                             "flags": cq.TFLAG_PAGE_ALIGNED, "method": "gptq", "sqnr_db": lm_dbs[lfmt],
                             "scale_audit": lm_audits[lfmt], "offset": o_l, "nbytes": n_l})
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
        with open(dp_path + ".json", "w") as jf:
            json.dump(all_recs, jf)
        for l in range(40):
            sb = os.path.join(dense_part_dir, f"dl_{l:02d}_{pn}.bin")
            if os.path.exists(sb):
                os.remove(sb)
        print(f"  [merged] dense_{pn}.q4part: {len(all_recs)} tensors, {os.path.getsize(dp_path)/1e6:.1f} MB", flush=True)

    # Save sidecars (lm_head W6, lm_head W4, hc W4)
    if args.emit_sidecars:
        for lfmt in ("W6", "W4"):
            scp = os.path.join(args.persist_dir, f"sidecar_lm_head_{lfmt.lower()}.q4sc")
            with open(scp, "wb") as fs:
                fs.write(lm_blobs[lfmt])
            with open(scp + ".json", "w") as fj:
                json.dump([{"name": "lm_head.weight", "tid": cq.TID_OUTPUT_LM_HEAD, "layer": cq.Q4_LAYER_GLOBAL,
                            "region_hint": cq.MHINT_LM_HEAD, "shape": [248320, 2048], "ggml_dims": [2048, 248320],
                            "fmt": lfmt, "fmt_id": cq.FMT_META[lfmt]["id"], "layout_mode": cq.LAYOUT_HVX_TILE32,
                            "scale_exp_bias": cq.CANONICAL_EXP_BIAS, "fwht": 64, "fwht_seed": 0,
                            "flags": cq.TFLAG_PAGE_ALIGNED, "method": "gptq", "sqnr_db": lm_dbs[lfmt],
                            "scale_audit": lm_audits[lfmt], "offset": 0, "nbytes": len(lm_blobs[lfmt])}], fj)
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
            od, nd = cq.write_aligned(fs, blob_od4, cq.Q4_ALIGN_HVX)
            hcr.append({"name": "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
                        "tid": cq.TID_OUTPUT_HC_DOWN, "layer": cq.Q4_LAYER_GLOBAL, "region_hint": cq.MHINT_DENSE,
                        "shape": [256, 8192], "ggml_dims": [8192, 256], "fmt": "W4", "fmt_id": cq.FMT_HVX_W4_G64,
                        "layout_mode": cq.LAYOUT_HVX_TILE32, "scale_exp_bias": cq.CANONICAL_EXP_BIAS,
                        "fwht": 64, "fwht_seed": 0, "flags": 0, "scale_audit": sa_od4, "offset": od, "nbytes": nd})
            ou, nu = cq.write_aligned(fs, blob_ou4, cq.Q4_ALIGN_HVX)
            hcr.append({"name": "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
                        "tid": cq.TID_OUTPUT_HC_UP, "layer": cq.Q4_LAYER_GLOBAL, "region_hint": cq.MHINT_DENSE,
                        "shape": [8192, 256], "ggml_dims": [256, 8192], "fmt": "W4", "fmt_id": cq.FMT_HVX_W4_G64,
                        "layout_mode": cq.LAYOUT_HVX_TILE32, "scale_exp_bias": cq.CANONICAL_EXP_BIAS,
                        "fwht": 64, "fwht_seed": cq.FWHT_SEED_CANONICAL, "flags": cq.TFLAG_FWHT_SIGNS,
                        "scale_audit": sa_ou4, "offset": ou, "nbytes": nu})
        with open(hcp + ".json", "w") as fj:
            json.dump(hcr, fj)

    # Full-vocab 248,320 FP32 logits & metrics (100% FP32 on V100 — zero sm_70 BF16 GEMMs!)
    with torch.no_grad():
        xf_bf16, _ = ce.hc_read(
            R_bf16_cpu.to(dev0), ohc_n.to(dev0, dtype=torch.float32) + 1.0,
            ohc_d.to(dev0, dtype=torch.float32), ohc_u.to(dev0, dtype=torch.float32),
        )
        xf_b_flat = xf_bf16.reshape(-1, 2048).cpu()

        def proj_lm_fp32(x_cpu: torch.Tensor, W_cpu_f32: torch.Tensor) -> torch.Tensor:
            """Row-chunked GPU FP32 matmul so peak VRAM < 2.5 GB on 16 GB V100!"""
            W_g = W_cpu_f32.to(dev0, dtype=torch.float32)
            out = torch.empty((x_cpu.shape[0], W_g.shape[0]), dtype=torch.float32, device="cpu")
            for i0 in range(0, x_cpu.shape[0], 256):
                i1 = min(i0 + 256, x_cpu.shape[0])
                out[i0:i1] = F.linear(x_cpu[i0:i1].to(dev0), W_g).cpu()
            del W_g
            torch.cuda.empty_cache()
            return out

        logits_bf16 = proj_lm_fp32(xf_b_flat, W_lm_f)
        tgt_flat = torch.from_numpy(tgt_ids.reshape(-1)).long()
        ref_t1_2d = torch.argmax(logits_bf16.reshape(B, T, -1), dim=-1)

        # Save compact BF16 reference (top-1, seq0 greedy, per-token NLL) for local IQ3_XXS comparison!
        lp_r = F.log_softmax(logits_bf16, dim=-1)
        nll_r = -lp_r.gather(-1, tgt_flat.unsqueeze(-1)).squeeze(-1).numpy()
        np.savez(
            os.path.join(args.persist_dir, "bf16_eval_ref.npz"),
            ref_top1=ref_t1_2d.numpy().astype(np.int32),
            nll_bf16=nll_r.astype(np.float32),
            seq0_greedy=ref_t1_2d[0].numpy().astype(np.int32),
        )
        del lp_r

        # Save real block-input taps [20,24,28,32,36] for DFlash2 AL eval (BF16 + profiles)
        taps_save = {"bf16": torch.cat([taps_bf16[i] for i in range(5)], dim=-1).numpy().astype(np.float16)}
        for pn in prof_names:
            taps_save[pn] = torch.cat([taps_prof[pn][i] for i in range(5)], dim=-1).numpy().astype(np.float16)
        np.savez(os.path.join(args.persist_dir, "dflash2_eval_taps.npz"), **taps_save)

        # Unrotate dequantized lm_head matrices (reuse across isolated + end-to-end eval)
        def unpack_lm(lfmt: str) -> torch.Tensor:
            w = torch.from_numpy(cq.dequant_matrix_py(lfmt, lm_blobs[lfmt], 248320, 2048, exp_bias=cq.CANONICAL_EXP_BIAS))
            for r0 in range(0, 248320, 16384):
                r1 = min(r0 + 16384, 248320)
                w[r0:r1] = cq.apply_fwht(w[r0:r1].to(dev0), 64, False).cpu()
            return w

        eval_rep = {
            "corpus": {"n_seqs": B, "seq_len": T, "total_tokens": B * T,
                       "domains": {d: domains.count(d) for d in sorted(set(domains))},
                       "engram_mode": "exact_bf16_q4e"},
            "gates": {"max_mean_kld": ce.GATE_MAX_MEAN_KLD, "max_sure_flip_pct": ce.GATE_MAX_SURE_FLIP_PCT,
                      "min_shortlist_r1_top1024": ce.GATE_MIN_SHORTLIST_R1},
            "profiles": {}, "lm_head_ablation": {}, "w4max_lm_w6_splice": {},
            "shortlist_1bit": {}, "ablations_hsqnr_db": ablations,
            "layer_cosine": layer_cos, "norm_sanity_log": norm_log[:24],
            "experts_summary": {pn: {"total_mb": round(sum(x["mb"] for x in exp_reports[pn]), 1),
                                     "avg_gu_db": round(float(np.mean([x["gu_db"] for x in exp_reports[pn]])), 2),
                                     "avg_dn_db": round(float(np.mean([x["dn_db"] for x in exp_reports[pn]])), 2)}
                                for pn in prof_names},
        }

        # 1-bit shortlist recall on 512 real BF16 final hidden states
        nsub = min(512, xf_b_flat.shape[0])
        sr = ce.eval_1bit_shortlist_recall(xf_b_flat[:nsub].to(dev0), logits_bf16[:nsub].to(dev0), bits_1b, rnorms_f16)
        eval_rep["shortlist_1bit"] = sr
        print(f"  [1-bit shortlist real x_final (n={nsub})] top-1024: R@1={sr['top_1024']['recall_at_1']:.4f}, R@16={sr['top_1024']['recall_at_16']:.4f} | top-2048: R@1={sr['top_2048']['recall_at_1']:.4f}", flush=True)

        # Unpack output_hc Q8 for quantized profile final read
        od8_w = cq.apply_fwht(torch.from_numpy(cq.dequant_matrix_py("Q8", blob_od8, 256, 8192, exp_bias=7)).to(dev0), 64, False)
        ou8_w = (cq.apply_fwht(torch.from_numpy(cq.dequant_matrix_py("Q8", blob_ou8, 8192, 256, exp_bias=7)).to(dev0), 64, False).reshape(-1, 4, 64) * cq.sign_vector(64, dev0)).reshape(8192, 256)
        on_w = torch.from_numpy(ohc_n_f).to(dev0)

        xf_p_map = {}
        for pn in prof_names:
            xp, _ = ce.hc_read(R_prof_cpu[pn].to(dev0), on_w, od8_w, ou8_w)
            xf_p_map[pn] = xp.reshape(-1, 2048).cpu()

        def eval_and_div32(lq: torch.Tensor) -> Tuple[dict, dict, dict]:
            m_all = ce.compute_logit_metrics(logits_bf16, lq, tgt_flat)
            by_d = {}
            for d in sorted(set(domains)):
                idxs = [i for i, dm in enumerate(domains) if dm == d]
                by_d[d] = ce.compute_logit_metrics(
                    logits_bf16.reshape(B, T, -1)[idxs].reshape(-1, 248320),
                    lq.reshape(B, T, -1)[idxs].reshape(-1, 248320),
                    torch.from_numpy(tgt_ids[idxs].reshape(-1)).long(),
                )
            qt1 = torch.argmax(lq.reshape(B, T, -1), dim=-1)
            fdivs, ex32, nw = [], 0, 0
            for bi in range(B):
                for s0 in range(0, T - 32 + 1, 32):
                    eq = (ref_t1_2d[bi, s0:s0 + 32] == qt1[bi, s0:s0 + 32]).tolist()
                    nw += 1
                    if all(eq):
                        ex32 += 1; fdivs.append(32)
                    else:
                        fdivs.append(eq.index(False))
            loops = sum(int(ce.detect_repetition_loop(qt1[bi].tolist())) for bi in range(B))
            d32 = {"n_windows": nw, "exact_32_match_pct": round(100.0 * ex32 / nw, 2),
                   "mean_first_div_tok": round(float(np.mean(fdivs)), 2),
                   "median_first_div_tok": round(float(np.median(fdivs)), 2), "repetition_loops": loops}
            return m_all, by_d, d32

        for lfmt in ("Q8", "W6", "W4"):
            W_q = unpack_lm(lfmt)
            lq_iso = proj_lm_fp32(xf_b_flat, W_q)
            eval_rep["lm_head_ablation"][lfmt] = ce.compute_logit_metrics(logits_bf16, lq_iso, tgt_flat)
            print(f"  [lm_head {lfmt} iso] KLD={eval_rep['lm_head_ablation'][lfmt]['kld_mean']:.6f} | top1={eval_rep['lm_head_ablation'][lfmt]['top1_agree_pct']:.2f}% | sure_flip={eval_rep['lm_head_ablation'][lfmt]['sure_flip_pct']:.3f}%", flush=True)
            del lq_iso
            for pn in prof_names:
                if prof_cfgs[pn]["lm_fmt"] == lfmt:
                    lq = proj_lm_fp32(xf_p_map[pn], W_q)
                    m_all, by_d, d32 = eval_and_div32(lq)
                    passed = (m_all["kld_mean"] <= ce.GATE_MAX_MEAN_KLD and m_all["sure_flip_pct"] <= ce.GATE_MAX_SURE_FLIP_PCT and d32["repetition_loops"] == 0)
                    eval_rep["profiles"][pn] = {"overall": m_all, "by_domain": by_d, "div_at_32": d32, "PASS": passed}
                    print(
                        f"  [EVAL {pn:7s}] PPL {m_all['ppl_bf16']:.4f}->{m_all['ppl_q']:.4f} (+{m_all['ln_ppl_ratio']*100:.2f}%) | "
                        f"KLD mean={m_all['kld_mean']:.5f} med={m_all['kld_median']:.5f} p99={m_all['kld_p99']:.4f} | "
                        f"top1={m_all['top1_agree_pct']:.2f}% | sure_flip={m_all['sure_flip_pct']:.2f}% | "
                        f"div@32={d32['exact_32_match_pct']:.1f}% (1st={d32['mean_first_div_tok']:.1f}) | {'PASS' if passed else 'FAIL'}",
                        flush=True,
                    )
                    del lq
            if lfmt == "W6" and "W4_max" in xf_p_map:
                lq_sp = proj_lm_fp32(xf_p_map["W4_max"], W_q)
                ms, _, ds = eval_and_div32(lq_sp)
                eval_rep["w4max_lm_w6_splice"] = {"overall": ms, "div_at_32": ds}
                print(f"  [SPLICE W4_max+lm_W6] KLD mean={ms['kld_mean']:.5f} (dKL vs Q8 = {ms['kld_mean']-eval_rep['profiles']['W4_max']['overall']['kld_mean']:+.6f})", flush=True)
                del lq_sp
            del W_q
            gc.collect()
            torch.cuda.empty_cache()

    # Optional blk.40 MTP pack (all keys live inside already-pinned shards 00031..00033!)
    if args.pack_mtp:
        print("\n=== STAGE 4: Packing Dec 7 2026 blk.40 MTP (dense + 256 W4_G64 experts) ===", flush=True)
        mtp_keys = sorted(k for k in weight_map if k.startswith("mtp.") and ".experts." not in k)
        mtp_b = os.path.join(args.persist_dir, "mtp_blk40.q4part")
        mrecs = []
        with open(mtp_b, "wb") as fm:
            by_s = {}
            for k in mtp_keys:
                by_s.setdefault(weight_map[k], []).append(k)
            for sn, ks in sorted(by_s.items()):
                with safe_open(os.path.join(args.cache_dir, sn), framework="pt", device="cpu") as sf:
                    for k in ks:
                        for lname, tid, lid, rh, t, is_prom in cq.expand_and_normalize_hf_tensor(k, sf.get_tensor(k), norm_log):
                            ps = list(t.shape); gd = list(reversed(ps))
                            fmt, fwht, us, _, _ = cq.dense_policy(tid, 40, prof_cfgs[prof_names[0]])
                            if fmt in cq.FMT_META and t.ndim == 2 and ps[0] % 32 == 0 and ps[1] % 256 == 0:
                                Wg = cq.apply_fwht(t.float().to(dev0), fwht, us)
                                qn, su, _ = cq.quantize_rtn(Wg, fmt, scale_shifted=True)
                                sa = cq.audit_fp16_scales(su, lname, True, cq.CANONICAL_EXP_BIAS)
                                off, nb = cq.write_aligned(fm, cq.pack_matrix(fmt, qn, su), cq.Q4_ALIGN_HVX)
                                mrecs.append({"name": lname, "tid": tid, "layer": 40, "region_hint": rh,
                                              "shape": ps, "ggml_dims": gd, "fmt": fmt, "fmt_id": cq.FMT_META[fmt]["id"],
                                              "layout_mode": cq.LAYOUT_HVX_TILE32, "scale_exp_bias": cq.CANONICAL_EXP_BIAS,
                                              "fwht": fwht, "fwht_seed": cq.FWHT_SEED_CANONICAL if us else 0,
                                              "flags": cq.TFLAG_FWHT_SIGNS if us else 0, "scale_audit": sa, "offset": off, "nbytes": nb})
                            else:
                                if fmt == "BF16": bl, fid = t.to(torch.bfloat16).view(torch.uint16).numpy().tobytes(), cq.FMT_BF16
                                elif fmt == "FP16": bl, fid = t.float().numpy().astype(np.float16).tobytes(), cq.FMT_FP16
                                else: bl, fid = t.float().numpy().astype(np.float32).tobytes(), cq.FMT_F32
                                off, nb = cq.write_aligned(fm, bl, cq.Q4_ALIGN_HVX)
                                mrecs.append({"name": lname, "tid": tid, "layer": 40, "region_hint": rh,
                                              "shape": ps, "ggml_dims": gd, "fmt": fmt, "fmt_id": fid,
                                              "layout_mode": cq.LAYOUT_ROW_MAJOR, "scale_exp_bias": 0, "fwht": 0, "fwht_seed": 0,
                                              "flags": cq.TFLAG_PROMOTED_F32 if (fid == cq.FMT_F32 and is_prom) else 0,
                                              "offset": off, "nbytes": nb})
        with open(mtp_b + ".json", "w") as fj:
            json.dump(mrecs, fj)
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
                qg, sg, _ = cq.quantize_rtn(cq.apply_fwht(wgu[:512].to(dev0), 64, False), "W4", scale_shifted=True)
                qu, su, _ = cq.quantize_rtn(cq.apply_fwht(wgu[512:].to(dev0), 64, False), "W4", scale_shifted=True)
                qd, sdu, _ = cq.quantize_rtn(cq.apply_fwht(wd.to(dev0), 64, False), "W4", scale_shifted=True)
                ea = cq.ScaleAuditAccumulator()
                ea.update(cq.audit_fp16_scales(sg, f"L40.e{e}.g", True, 7))
                ea.update(cq.audit_fp16_scales(su, f"L40.e{e}.u", True, 7))
                ea.update(cq.audit_fp16_scales(sdu, f"L40.e{e}.d", True, 7))
                bg, bu, bd = cq.pack_matrix("W4", qg, sg), cq.pack_matrix("W4", qu, su), cq.pack_matrix("W4", qd, sdu)
                off, tot = cq.write_aligned(fo, bg + bu + bd, cq.Q4_ALIGN_PAGE)
                m_meta.append({"e": e, "offset": off, "total": tot, "gate_b": len(bg), "up_b": len(bu), "down_b": len(bd),
                               "gu_fmt": "W4", "dn_fmt": "W4", "fwht": 64, "scale_audit": ea.to_dict()})
        with open(me_p + ".json", "w") as fj:
            json.dump(m_meta, fj)
        print(f"  [MTP blk.40] dense={os.path.getsize(mtp_b)/1e6:.1f} MB, experts={os.path.getsize(me_p)/1e6:.1f} MB", flush=True)
        del Mgu, Mdn

    eval_rep["elapsed_sec"] = round(time.time() - t_run0, 1)
    rep_p = os.path.join(args.persist_dir, "eval_report.json")
    with open(rep_p, "w") as f:
        json.dump(eval_rep, f, indent=2)
    with open(os.path.join(args.out_dir, "eval_report.json"), "w") as f:
        json.dump(eval_rep, f, indent=2)
    with open(os.path.join(args.out_dir, "ALL_DONE.ready"), "w") as f:
        f.write(json.dumps({"elapsed_sec": eval_rep["elapsed_sec"], "profiles": prof_names}) + "\n")
    print(f"\n=== ALL DONE in {eval_rep['elapsed_sec']/60:.1f} min! Saved {rep_p} ===", flush=True)
    # Keep LAN server alive briefly so puller finishes draining final layers!
    print("[LAN] Keeping drain server alive until all .q4exp files are pulled (max 30 min)...", flush=True)
    t_wait = time.time()
    while time.time() - t_wait < 1800:
        rem = [fn for fn in os.listdir(args.out_dir) if fn.endswith(".q4exp")]
        if not rem:
            print("[LAN] All .q4exp files drained cleanly! Exiting.", flush=True)
            break
        time.sleep(5.0)


if __name__ == "__main__":
    main()
