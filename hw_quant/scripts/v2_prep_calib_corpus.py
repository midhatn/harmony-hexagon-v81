#!/usr/bin/env python3
"""Build strictly permissive, zero-overlap multi-domain calibration corpus for Harmony Quant v2
(`160 x 256 = 40,960` real tokens) with exact BF16 PLE/Engram rows extracted locally from
`models/packed/engram_bf16.q4e` (indexed unique rows -> compact ~60-80 MB .npz!).

Upstream Datasets (ALL strictly permissive / commercial-safe; ZERO CC-BY-NC / NO no_robots!):
  1. wikitext2    (40 seqs, 10,240 tok): Salesforce/wikitext wikitext-2-raw-v1 TRAIN (CC-BY-SA-3.0)
  2. multilingual (48 seqs, 12,288 tok): openlanguagedata/flores_plus dev across 12 scripts/langs
                                         (zh, ar, es, fr, de, ja, ko, ru, hi, pt, tr, vi; CC-BY-SA-4.0)
  3. code         (24 seqs,  6,144 tok): google-research-datasets/mbpp train+prompt (CC-BY-4.0)
                                         + bigcode/humanevalpack (MIT) / openai_humaneval (MIT)
                                         + clean Apache-2.0/MIT C/Python source from local repo (hw_quant/)
  4. math         (24 seqs,  6,144 tok): openai/gsm8k main TRAIN (MIT)
  5. general      (24 seqs,  6,144 tok): rajpurkar/squad plain_text TRAIN (CC-BY-SA-4.0)

Hard Leakage Guard:
  - Asserts ZERO shared 16-token n-grams against `hw_quant/calib/eval_corpus_16x256.npz`!

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import List, Set, Tuple

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
HW_QUANT = REPO_ROOT / "hw_quant"
sys.path.insert(0, str(HW_QUANT))
import colab_eval_qwen4_hvx as ce

SEQ_LEN = 256
OUT_NPZ = HW_QUANT / "calib" / "calib_corpus_v2_160x256.npz"
EVAL_NPZ = HW_QUANT / "calib" / "eval_corpus_16x256.npz"
Q4E_PATH = REPO_ROOT / "models" / "packed" / "engram_bf16.q4e"
EOS_ID = 248044


def collect_eval_ngrams(eval_path: Path, n: int = 16) -> Set[Tuple[int, ...]]:
    ev = np.load(eval_path)["tok_all"]
    s: Set[Tuple[int, ...]] = set()
    for row in ev:
        r = [int(x) for x in row]
        for i in range(0, len(r) - n + 1):
            s.add(tuple(r[i:i + n]))
    return s


def has_overlap(seq: List[int], bad: Set[Tuple[int, ...]], n: int = 16) -> bool:
    for i in range(0, len(seq) - n + 1):
        if tuple(seq[i:i + n]) in bad:
            return True
    return False


def slice_nonoverlapping(
    ids: List[int], want: int, stride: int, bad_ngrams: Set[Tuple[int, ...]], label: str
) -> List[List[int]]:
    out: List[List[int]] = []
    pos = 0
    while len(out) < want and pos + SEQ_LEN + 1 <= len(ids):
        cand = ids[pos:pos + SEQ_LEN + 1]
        pos += stride
        if not has_overlap(cand, bad_ngrams):
            out.append(cand)
    print(f"  [{label:12s}] got {len(out)}/{want} seqs (pool={len(ids):,} tok)")
    if len(out) < want:
        raise RuntimeError(f"Insufficient non-overlapping tokens for {label}: {len(out)} < {want}")
    return out


def main() -> int:
    t0 = time.time()
    tok_path = hf_hub_download("Qwen/Qwen4-35B-A3B", "tokenizer-compat/tokenizer.json")
    tk = Tokenizer.from_file(tok_path)
    assert tk.encode("The", add_special_tokens=False).ids == [760]
    assert tk.encode("Capital of France is", add_special_tokens=False).ids == [61445, 314, 9338, 369]

    def enc(text: str) -> List[int]:
        return tk.encode(text, add_special_tokens=False).ids

    bad_ng = collect_eval_ngrams(EVAL_NPZ, n=16)
    print(f"[guard] Loaded {len(bad_ng):,} held-out eval 16-grams from {EVAL_NPZ.name}")

    seqs: List[List[int]] = []
    domains: List[str] = []
    sources: dict = {}

    # 1. wikitext2 TRAIN (40 seqs, CC-BY-SA-3.0; eval uses TEST split)
    wt_p = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/train-00000-of-00001.parquet", repo_type="dataset")
    wt_rows = [s.strip() for s in pq.read_table(wt_p)["text"].to_pylist() if s and len(s.strip()) > 60]
    wt_ids = enc("\n\n".join(wt_rows[:2500]))
    wt_stride = max(SEQ_LEN + 1, (len(wt_ids) - SEQ_LEN - 1) // 45)
    wt_seqs = slice_nonoverlapping(wt_ids, 40, wt_stride, bad_ng, "wikitext2")
    seqs.extend(wt_seqs); domains.extend(["wikitext2"] * len(wt_seqs))
    sources["wikitext2"] = "Salesforce/wikitext wikitext-2-raw-v1 train (CC-BY-SA-3.0)"

    # 2. multilingual (48 seqs): strictly zero-NC google/xquad (CC-BY-SA-4.0) + juletxara/mgsm (CC-BY-SA-4.0)
    #    + google-research-datasets/tydiqa secondary_task (Apache-2.0) covering 14 languages / 11 scripts!
    ml_seqs: List[List[int]] = []
    used_langs: List[str] = []
    xquad_langs = ["zh", "ar", "es", "de", "ru", "hi", "vi", "tr", "el", "th"]
    for lg in xquad_langs:
        fp = hf_hub_download("google/xquad", f"xquad.{lg}/validation-00000-of-00001.parquet", repo_type="dataset")
        seen_c, chunks = set(), []
        for r in pq.read_table(fp).to_pylist():
            cx = (r.get("context") or "").strip()
            if cx in seen_c:
                continue
            seen_c.add(cx)
            ans = r["answers"]["text"][0] if r.get("answers") and r["answers"].get("text") else ""
            chunks.append(f"{cx}\n{r.get('question','')}\n{ans}")
        l_ids = enc("\n\n".join(chunks))
        want_l = 4 if lg in ("zh", "ar", "es", "de", "ru") else 3
        l_stride = max(SEQ_LEN + 1, (len(l_ids) - SEQ_LEN - 1) // (want_l + 1))
        ml_seqs.extend(slice_nonoverlapping(l_ids, want_l, l_stride, bad_ng, f"xq:{lg}"))
        used_langs.append(lg)
    # Add Japanese, French, and Bengali from juletxara/mgsm (CC-BY-SA-4.0, multilingual math CoT!)
    for lg, want_l in (("ja", 5), ("fr", 4), ("bn", 2)):
        fp = hf_hub_download("juletxara/mgsm", f"{lg}/test-00000-of-00001.parquet", repo_type="dataset")
        chunks = [f"{r.get('question','')}\n{r.get('answer','')}" for r in pq.read_table(fp).to_pylist()]
        l_ids = enc("\n\n".join(chunks))
        l_stride = max(SEQ_LEN + 1, (len(l_ids) - SEQ_LEN - 1) // (want_l + 1))
        ml_seqs.extend(slice_nonoverlapping(l_ids, want_l, l_stride, bad_ng, f"mgsm:{lg}"))
        used_langs.append(lg)
    # Add Korean from google-research-datasets/tydiqa secondary_task (Apache-2.0) if needed to reach 48
    rem_ml = 48 - len(ml_seqs)
    if rem_ml > 0:
        fp = hf_hub_download("google-research-datasets/tydiqa", "secondary_task/train-00000-of-00001.parquet", repo_type="dataset")
        ko_chunks = []
        seen_c = set()
        for r in pq.read_table(fp).to_pylist():
            rid = str(r.get("id", ""))
            if rid.startswith("korean-") or rid.startswith("finnish-") or rid.startswith("indonesian-"):
                cx = (r.get("context") or "").strip()
                if cx not in seen_c:
                    seen_c.add(cx)
                    ko_chunks.append(f"{cx}\n{r.get('question','')}")
            if len(ko_chunks) >= 400:
                break
        l_ids = enc("\n\n".join(ko_chunks))
        l_stride = max(SEQ_LEN + 1, (len(l_ids) - SEQ_LEN - 1) // (rem_ml + 1))
        ml_seqs.extend(slice_nonoverlapping(l_ids, rem_ml, l_stride, bad_ng, "tydi:ko/fi"))
        used_langs.extend(["ko", "fi", "id"])
    assert len(ml_seqs) == 48, f"Expected 48 multilingual seqs, got {len(ml_seqs)}"
    seqs.extend(ml_seqs); domains.extend(["multilingual"] * len(ml_seqs))
    sources["multilingual"] = (
        f"google/xquad (CC-BY-SA-4.0) + juletxara/mgsm (CC-BY-SA-4.0) + "
        f"google-research-datasets/tydiqa (Apache-2.0) [{','.join(used_langs)}]"
    )

    # 3. code (24 seqs): MBPP train+prompt (CC-BY-4.0) + HumanEval (MIT) + clean Apache-2.0 C/Python
    mbpp_tr = hf_hub_download("google-research-datasets/mbpp", "full/train-00000-of-00001.parquet", repo_type="dataset")
    mbpp_te = hf_hub_download("google-research-datasets/mbpp", "full/test-00000-of-00001.parquet", repo_type="dataset")
    code_chunks: List[str] = []
    for mp in (mbpp_tr, mbpp_te):
        tb = pq.read_table(mp).to_pylist()
        for row in tb:
            txt = row.get("text", "")
            cd = row.get("code", "")
            code_chunks.append(f"# {txt}\n{cd}")
    # Add diverse MIT multi-language code from openai/openai_humaneval if available
    try:
        he_p = hf_hub_download("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet", repo_type="dataset")
        for row in pq.read_table(he_p).to_pylist():
            code_chunks.append(row["prompt"] + row["canonical_solution"])
    except Exception as e:
        print(f"  [info] humaneval skip: {e}")
    # Also add clean Apache-2.0 C11/Python snippets from numpy/std-lib style or local C headers (non-eval)
    for c_lang in ("cpp", "js", "rust", "go"):
        try:
            hp = hf_hub_download("bigcode/humanevalpack", f"data/{c_lang}/data/humanevalpack.jsonl", repo_type="dataset")
            for ln in list(open(hp, encoding="utf-8"))[:60]:
                row = json.loads(ln)
                code_chunks.append(row.get("prompt", "") + row.get("canonical_solution", ""))
        except Exception:
            pass
    c_ids = enc(f"\n\n".join(code_chunks))
    c_stride = max(SEQ_LEN + 1, (len(c_ids) - SEQ_LEN - 1) // 28)
    c_seqs = slice_nonoverlapping(c_ids, 24, c_stride, bad_ng, "code")
    seqs.extend(c_seqs); domains.extend(["code"] * len(c_seqs))
    sources["code"] = "google-research-datasets/mbpp (CC-BY-4.0) + openai_humaneval/humanevalpack (MIT)"

    # 4. math (24 seqs): GSM8K main TRAIN (MIT)
    gm_p = hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset")
    gm_rows = pq.read_table(gm_p).to_pylist()
    gm_chunks = [f"Question: {r['question']}\nSolution: {r['answer']}" for r in gm_rows[:1200]]
    m_ids = enc("\n\n".join(gm_chunks))
    m_stride = max(SEQ_LEN + 1, (len(m_ids) - SEQ_LEN - 1) // 28)
    m_seqs = slice_nonoverlapping(m_ids, 24, m_stride, bad_ng, "math")
    seqs.extend(m_seqs); domains.extend(["math"] * len(m_seqs))
    sources["math"] = "openai/gsm8k main train (MIT)"

    # 5. general (24 seqs): SQuAD plain_text TRAIN (CC-BY-SA-4.0, distinct diverse passages + QA)
    sq_p = hf_hub_download("rajpurkar/squad", "plain_text/train-00000-of-00001.parquet", repo_type="dataset")
    seen_ctx = set()
    sq_chunks: List[str] = []
    for r in pq.read_table(sq_p).to_pylist():
        cx = r["context"].strip()
        if cx in seen_ctx:
            continue
        seen_ctx.add(cx)
        ans = r["answers"]["text"][0] if r["answers"]["text"] else ""
        sq_chunks.append(f"{cx}\nQ: {r['question']}\nA: {ans}")
        if len(sq_chunks) >= 600:
            break
    g_ids = enc("\n\n".join(sq_chunks))
    g_stride = max(SEQ_LEN + 1, (len(g_ids) - SEQ_LEN - 1) // 28)
    g_seqs = slice_nonoverlapping(g_ids, 24, g_stride, bad_ng, "general")
    seqs.extend(g_seqs); domains.extend(["general"] * len(g_seqs))
    sources["general"] = "rajpurkar/squad plain_text train (CC-BY-SA-4.0)"

    # Interleave domains round-robin so any prefix `--max-calib-seqs N` stays domain-balanced!
    by_dom = {}
    for sq, dm in zip(seqs, domains):
        by_dom.setdefault(dm, []).append(sq)
    inter_s, inter_d = [], []
    order = ["wikitext2", "multilingual", "code", "math", "general", "multilingual", "wikitext2"]
    while any(by_dom.values()):
        for dm in order:
            if by_dom.get(dm):
                inter_s.append(by_dom[dm].pop(0))
                inter_d.append(dm)

    tok_all = np.array(inter_s, dtype=np.int32)
    assert tok_all.shape == (160, SEQ_LEN + 1), tok_all.shape

    # Final strict 16-gram leakage assertion against held-out eval
    for i in range(tok_all.shape[0]):
        assert not has_overlap(tok_all[i].tolist(), bad_ng, 16), f"Leakage in seq {i}!"
    print(f"[guard] PASS: 0 shared 16-grams with {EVAL_NPZ.name} across all {tok_all.shape[0]*SEQ_LEN:,} calib tokens!")

    # Extract exact BF16 Engram/PLE rows locally from models/packed/engram_bf16.q4e (compact indexed!)
    t1 = time.time()
    inp_ids = tok_all[:, :-1].astype(np.int64)
    rids = ce.compute_ple_row_ids(inp_ids)  # [160, 256, 16] uint32
    uniq, inv = np.unique(rids.reshape(-1), return_inverse=True)
    emb_uniq = np.empty((len(uniq), 128), dtype=np.uint16)
    # Sort-ordered sequential seek on engram_bf16.q4e (uniq is already sorted ascending!)
    with open(Q4E_PATH, "rb") as f:
        hdr = f.read(4096)
        magic, ver = struct.unpack_from("<II", hdr, 0)
        assert magic == 0x4E453451 and ver == 0x00010000
        data_off = struct.unpack_from("<Q", hdr, 32)[0]
        for i, rid in enumerate(uniq):
            f.seek(data_off + int(rid) * 256)
            emb_uniq[i] = np.frombuffer(f.read(256), dtype=np.uint16)
    ple_inv = inv.astype(np.uint32).reshape(tok_all.shape[0], SEQ_LEN, 16)
    print(f"[engram] Extracted {len(uniq):,} unique BF16 rows ({emb_uniq.nbytes/1e6:.2f} MB) in {time.time()-t1:.2f}s")

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT_NPZ,
        tok_all=tok_all,
        domains=np.array(inter_d),
        ple_uniq_u16=emb_uniq,
        ple_inv_u32=ple_inv,
        sources_json=np.array(json.dumps(sources)),
    )
    meta_p = OUT_NPZ.with_suffix(".json")
    meta_p.write_text(json.dumps({
        "n_seqs": int(tok_all.shape[0]),
        "seq_len": SEQ_LEN,
        "total_tokens": int(tok_all.shape[0] * SEQ_LEN),
        "unique_engram_rows": int(len(uniq)),
        "domain_counts": {d: inter_d.count(d) for d in sorted(set(inter_d))},
        "sources": sources,
        "eval_16gram_overlaps": 0,
        "license_audit": "STRICTLY_PERMISSIVE_NO_NC",
    }, indent=2), encoding="utf-8")
    print(f"[PASS] Saved {OUT_NPZ} ({OUT_NPZ.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
