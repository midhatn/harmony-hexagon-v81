#!/usr/bin/env python3
"""Sybil Inference-Optimisation verification guards & CCC verdict gate for Harmony (SM8850).

SPDX-License-Identifier: Apache-2.0

Implements the `#151` / `#154` acceptance guards:
  1. `strip_think()` & `check_needle_content_only()` — needles count ONLY in final `content`,
     never inside `<think>...</think>` reasoning blocks (or unclosed `<think>`).
  2. `is_degenerate()` — rejects `distinct <= 2` or dominant char `>= 85%` (catches `!!!!`
     from `#147` which whitespace-based `looping()` misses) plus repeated n-gram loops.
  3. `check_decode_timing()` — enforces `MIN_DECODE_WINDOW = 50.0 ms` (`COALESCED` guard)
     and `IMPLAUSIBLE` ceiling check (`> 1.05x` SM8850 roofline).
  4. `parse_unified_memory()` — extracts `VmRSS + rpcmem DMA-BUF (T1+T2) + MemAvailable`
     from `q4-npu` logs and checks `MemAvailable` soft (`1.5 GiB`) / hard (`1.0 GiB`) floors.
  5. `evaluate_ccc()` — Control-Candidate-Control (`C1 -> Cand -> C2`) verdict with A/A
     noise margin `max(aa_floor, 2.0%)`, secondary regression guard (`<= 3.0%`), drift
     void (`> 3.0%`), and battery thermal void (`|dT_batt| > 4.0 C`).
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

MIN_DECODE_WINDOW_MS = 50.0
SOFT_MEM_AVAIL_MIB = 1536.0
HARD_MEM_AVAIL_MIB = 1024.0

# SM8850 no-spec / spec ceilings (tok/s) from #151 ceiling-sm8850 (68 GB/s DMA40 / 75.36 uDMA32)
SM8850_CEILINGS_TOK_S: Dict[str, float] = {
    "W4_max:off": 24.3,
    "W4_max:mtp": 35.3,
    "W4_max:dflash2": 53.1,
    "A_iq:off": 33.0,
    "A_iq:mtp": 47.1,
    "A_iq:dflash2": 69.8,
    "B_safe:off": 35.5,
    "B_safe:mtp": 51.7,
    "IQ3_XXS:off": 30.9,
    "IQ3_XXS:mtp": 40.3,
    "IQ3_XXS:dflash2": 58.0,
}


def strip_think(text: str) -> str:
    """Return final visible `content` only, removing `<think>...</think>` and unclosed `<think>`."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    # If reasoning was truncated before `</think>`, drop everything from `<think>` onward.
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def is_degenerate(text: str, min_len: int = 8) -> Tuple[bool, str]:
    """Detect degenerate / looping outputs (Sybil PR #9 + Harmony #147 guard).

    Flags:
      - EMPTY: empty visible content
      - DEGENERATE_DISTINCT: len >= min_len and <= 2 distinct non-whitespace characters
      - DEGENERATE_DOMINANT: len >= min_len and single char >= 85% of non-whitespace chars
      - LOOP_NGRAM: repeated 8-word sequence occurring >= 4 times
    """
    content = strip_think(text)
    if not content:
        return True, "EMPTY"

    compact = re.sub(r"\s+", "", content)
    if len(compact) >= min_len:
        counts = collections.Counter(compact)
        n_distinct = len(counts)
        top_ch, top_cnt = counts.most_common(1)[0]
        top_frac = top_cnt / float(len(compact))
        if n_distinct <= 2:
            return True, f"DEGENERATE_DISTINCT(distinct={n_distinct}, len={len(compact)}, top={top_ch!r})"
        if top_frac >= 0.85:
            return True, f"DEGENERATE_DOMINANT(char={top_ch!r}, frac={top_frac:.3f}, len={len(compact)})"

    words = re.findall(r"\S+", content.lower())
    if len(words) >= 32:
        ngrams = collections.Counter(tuple(words[i : i + 8]) for i in range(len(words) - 7))
        ng, cnt = ngrams.most_common(1)[0]
        if cnt >= 4:
            return True, f"LOOP_NGRAM(count={cnt}, sample={' '.join(ng[:4])!r})"

    return False, "OK"


def check_needle_content_only(response_text: str, needle_code: str) -> Dict[str, Any]:
    """Verify exact needle recall strictly in final `content` (never `<think>`)."""
    content = strip_think(response_text)
    pat = re.compile(re.escape(needle_code))
    in_content = bool(pat.search(content))
    in_raw = bool(pat.search(response_text))
    degen, degen_reason = is_degenerate(response_text)
    passed = in_content and not degen
    return {
        "passed": passed,
        "in_content": in_content,
        "in_think_only": (in_raw and not in_content),
        "degenerate": degen,
        "degenerate_reason": degen_reason,
        "expected": needle_code,
        "content_chars": len(content),
    }


def check_decode_timing(
    gen_tokens: int,
    decode_ms: float,
    ceiling_tok_s: Optional[float] = None,
    min_window_ms: float = MIN_DECODE_WINDOW_MS,
) -> Dict[str, Any]:
    """Validate decode timing window against `COALESCED` (<50 ms) and `IMPLAUSIBLE` (>1.05x ceiling)."""
    if gen_tokens <= 0:
        return {"ok": False, "flag": "ZERO_TOKENS", "tok_s": 0.0, "decode_ms": decode_ms}
    if decode_ms < min_window_ms:
        return {
            "ok": False,
            "flag": "COALESCED",
            "tok_s": round(gen_tokens / max(decode_ms / 1000.0, 1e-9), 2),
            "decode_ms": round(decode_ms, 3),
            "min_window_ms": min_window_ms,
        }
    tok_s = gen_tokens / (decode_ms / 1000.0)
    if ceiling_tok_s is not None and tok_s > 1.05 * ceiling_tok_s:
        return {
            "ok": False,
            "flag": "IMPLAUSIBLE",
            "tok_s": round(tok_s, 3),
            "ceiling_tok_s": ceiling_tok_s,
            "ratio_vs_ceiling": round(tok_s / ceiling_tok_s, 3),
            "decode_ms": round(decode_ms, 3),
        }
    return {
        "ok": True,
        "flag": "OK",
        "tok_s": round(tok_s, 3),
        "ceiling_tok_s": ceiling_tok_s,
        "pct_ceiling": round(100.0 * tok_s / ceiling_tok_s, 2) if ceiling_tok_s else None,
        "decode_ms": round(decode_ms, 3),
    }


def parse_unified_memory(log_text: str) -> Dict[str, Any]:
    """Extract true unified SM8850 memory accounting (`VmRSS + rpcmem DMA-BUF + MemAvailable`).

    Handles both current `q4-npu` logs (`budget=... T1=... T2=... (heap=X, dma40=Y)`,
    `VmRSS: N MB`, `vm_rss_mb`, `mem_avail_after_mb`, `MemAvailable: N kB`) and explicit
    `dma_buf_mb` fields added in Stage-4 host telemetry.
    """
    t1_mib: Optional[float] = None
    t2_mib: Optional[float] = None
    t2_heap_slabs = 0
    t2_dma40_slabs = 0
    explicit_dma_buf_mb: Optional[float] = None
    vm_rss_mb: Optional[float] = None
    mem_avail_mb: Optional[float] = None

    m_bud = re.search(
        r"T1=([0-9.]+)\s*MiB.*?T2=([0-9.]+)\s*MiB\s*\(heap=(\d+),\s*(?:dma40|dmabuf)=(\d+)\)",
        log_text,
    )
    if m_bud:
        t1_mib = float(m_bud.group(1))
        t2_mib = float(m_bud.group(2))
        t2_heap_slabs = int(m_bud.group(3))
        t2_dma40_slabs = int(m_bud.group(4))

    m_db = re.search(r'"dma_buf_mb"\s*:\s*([0-9.]+)|dma_buf_mb=([0-9.]+)', log_text)
    if m_db:
        explicit_dma_buf_mb = float(m_db.group(1) or m_db.group(2))

    m_rss = re.search(r'"vm_rss_mb"\s*:\s*([0-9.]+)|VmRSS:\s*([0-9.]+)\s*MB', log_text)
    if m_rss:
        vm_rss_mb = float(m_rss.group(1) or m_rss.group(2))

    m_ma = re.search(r'"mem_avail_after_mb"\s*:\s*([0-9.]+)', log_text)
    if m_ma:
        mem_avail_mb = float(m_ma.group(1))
    else:
        matches = re.findall(r"MemAvailable:\s*(\d+)\s*kB", log_text)
        if matches:
            mem_avail_mb = int(matches[-1]) / 1024.0

    dma_buf_mib: Optional[float] = explicit_dma_buf_mb
    if dma_buf_mib is None and t1_mib is not None:
        dma_buf_mib = t1_mib + ((t2_mib or 0.0) if t2_dma40_slabs > 0 else 0.0)

    unified_mb: Optional[float] = None
    if vm_rss_mb is not None and dma_buf_mib is not None:
        unified_mb = round(vm_rss_mb + dma_buf_mib, 1)

    mem_status = "UNKNOWN"
    if mem_avail_mb is not None:
        if mem_avail_mb < HARD_MEM_AVAIL_MIB:
            mem_status = "HARD_BREACH"
        elif mem_avail_mb < SOFT_MEM_AVAIL_MIB:
            mem_status = "SOFT_WARN"
        else:
            mem_status = "OK"

    return {
        "vm_rss_mb": round(vm_rss_mb, 1) if vm_rss_mb is not None else None,
        "t1_dmabuf_mib": round(t1_mib, 1) if t1_mib is not None else None,
        "t2_mib": round(t2_mib, 1) if t2_mib is not None else None,
        "t2_heap_slabs": t2_heap_slabs,
        "t2_dma40_slabs": t2_dma40_slabs,
        "dma_buf_mib": round(dma_buf_mib, 1) if dma_buf_mib is not None else None,
        "unified_rss_plus_dmabuf_mib": unified_mb,
        "mem_avail_mib": round(mem_avail_mb, 1) if mem_avail_mb is not None else None,
        "mem_status": mem_status,
        "ok": mem_status != "HARD_BREACH",
    }


def evaluate_ccc(
    c1: float,
    cand: float,
    c2: float,
    *,
    higher_is_better: bool = True,
    aa_floor: float = 0.02,
    secondary_regress_max: float = 0.03,
    drift_void_max: float = 0.03,
    thermal_void_max_c: float = 4.0,
    parity_ok: bool = True,
    c1_temp: Optional[float] = None,
    cand_temp: Optional[float] = None,
    c2_temp: Optional[float] = None,
    secondary_pairs: Optional[Sequence[Tuple[str, float, float, bool]]] = None,
) -> Dict[str, Any]:
    """Evaluate Control-Candidate-Control (`C1 -> Cand -> C2`) per Sybil PR #11 & Harmony `#154`.

    Args:
      c1, cand, c2: primary metric medians (e.g. decode tok/s).
      higher_is_better: True for throughput (tok/s), False for latency (ms).
      aa_floor: empirical A/A noise floor fraction; effective margin = max(aa_floor, 0.02).
      secondary_regress_max: max allowed regression fraction on any secondary metric (default 3%).
      drift_void_max: max allowed control drift `|c2 - c1| / min(c1, c2)` before VOID (default 3%).
      thermal_void_max_c: max allowed battery temperature span before VOID (default 4.0 C).
      parity_ok: must be True to ACCEPT.
      secondary_pairs: list of `(name, ctrl_val, cand_val, higher_is_better)`.
    """
    eff_margin = max(aa_floor, 0.02)
    ctrl_min = min(c1, c2)
    ctrl_max = max(c1, c2)
    ctrl_mid = 0.5 * (c1 + c2)
    drift = abs(c2 - c1) / max(ctrl_min, 1e-9)

    out: Dict[str, Any] = {
        "c1": c1,
        "cand": cand,
        "c2": c2,
        "ctrl_mid": round(ctrl_mid, 4),
        "drift_pct": round(100.0 * drift, 3),
        "eff_margin_pct": round(100.0 * eff_margin, 3),
        "delta_vs_mid_pct": round(100.0 * ((cand - ctrl_mid) / max(ctrl_mid, 1e-9)), 3),
        "verdict": "REJECT",
        "reason": "",
    }

    if not parity_ok:
        out["verdict"] = "REJECT"
        out["reason"] = "PARITY_FAIL"
        return out

    if drift > drift_void_max:
        out["verdict"] = "VOID"
        out["reason"] = f"CONTROL_DRIFT({100.0*drift:.2f}% > {100.0*drift_void_max:.1f}%)"
        return out

    temps = [t for t in (c1_temp, cand_temp, c2_temp) if t is not None]
    if len(temps) >= 2:
        dt = max(temps) - min(temps)
        out["thermal_span_c"] = round(dt, 2)
        if dt > thermal_void_max_c:
            out["verdict"] = "VOID"
            out["reason"] = f"THERMAL_DRIFT({dt:.2f}C > {thermal_void_max_c:.1f}C)"
            return out

    if secondary_pairs:
        for name, base_v, cand_v, hib in secondary_pairs:
            if base_v <= 0:
                continue
            reg = ((base_v - cand_v) / base_v) if hib else ((cand_v - base_v) / base_v)
            if reg > secondary_regress_max:
                out["verdict"] = "REJECT"
                out["reason"] = (
                    f"SECONDARY_REGRESS({name}: {cand_v} vs {base_v}, "
                    f"-{100.0*reg:.2f}% > {100.0*secondary_regress_max:.1f}%)"
                )
                return out

    if higher_is_better:
        threshold = ctrl_max * (1.0 + eff_margin)
        out["threshold"] = round(threshold, 4)
        if cand > threshold:
            out["verdict"] = "ACCEPT"
            out["reason"] = f"BEATS_CTRL_PLUS_MARGIN({cand:.4f} > {threshold:.4f})"
        else:
            out["verdict"] = "REJECT"
            out["reason"] = f"INSIDE_NOISE_OR_SLOWER({cand:.4f} <= {threshold:.4f})"
    else:
        threshold = ctrl_min * (1.0 - eff_margin)
        out["threshold"] = round(threshold, 4)
        if cand < threshold:
            out["verdict"] = "ACCEPT"
            out["reason"] = f"BEATS_CTRL_PLUS_MARGIN({cand:.4f} < {threshold:.4f})"
        else:
            out["verdict"] = "REJECT"
            out["reason"] = f"INSIDE_NOISE_OR_SLOWER({cand:.4f} >= {threshold:.4f})"

    return out


def run_self_test() -> int:
    fails: List[str] = []

    def expect(cond: bool, msg: str) -> None:
        if not cond:
            fails.append(msg)

    # 1. Degenerate catches `#147` `!!!!!!!!!!!!!!!!` & dominant char & loop & empty
    d1, r1 = is_degenerate("!!!!!!!!!!!!!!!!")
    expect(d1 and "DEGENERATE_DISTINCT" in r1, f"failed to catch !!!!: {(d1, r1)}")
    d2, r2 = is_degenerate("aaaaaaaaaaaaaaab")
    expect(d2 and ("DEGENERATE_DISTINCT" in r2 or "DEGENERATE_DOMINANT" in r2), f"failed dominant: {(d2, r2)}")
    d3, r3 = is_degenerate("Paris")
    expect(not d3, f"false positive on 'Paris': {(d3, r3)}")
    d4, r4 = is_degenerate(" ".join(["the quick brown fox jumps over the lazy"] * 5))
    expect(d4 and "LOOP_NGRAM" in r4, f"failed loop ngram: {(d4, r4)}")
    d5, r5 = is_degenerate("<think>only reasoning</think>")
    expect(d5 and r5 == "EMPTY", f"failed think-only empty: {(d5, r5)}")

    # 2. Content-only needle regex (rejects needle only inside <think>, accepts in content)
    n1 = check_needle_content_only(
        "<think>The passcode is COBALT-FALCON-7492, wait let me check.</think>I do not know.",
        "COBALT-FALCON-7492",
    )
    expect((not n1["passed"]) and n1["in_think_only"], f"think-only needle must fail: {n1}")
    n2 = check_needle_content_only(
        "<think>Checking Entry #409...</think>The passcode is COBALT-FALCON-7492.",
        "COBALT-FALCON-7492",
    )
    expect(n2["passed"] and n2["in_content"] and not n2["in_think_only"], f"content needle must pass: {n2}")
    n3 = check_needle_content_only("<think>unclosed COBALT-FALCON-7492", "COBALT-FALCON-7492")
    expect(not n3["passed"], f"unclosed think needle must fail: {n3}")

    # 3. MIN_DECODE_WINDOW = 50 ms & IMPLAUSIBLE > 1.05x ceiling
    t1 = check_decode_timing(16, 0.0185, ceiling_tok_s=24.3)
    expect((not t1["ok"]) and t1["flag"] == "COALESCED", f"failed coalesced guard: {t1}")
    t2 = check_decode_timing(64, 2000.0, ceiling_tok_s=24.3)
    expect((not t2["ok"]) and t2["flag"] == "IMPLAUSIBLE", f"failed implausible guard: {t2}")
    t3 = check_decode_timing(16, 1000.0, ceiling_tok_s=24.3)
    expect(t3["ok"] and t3["flag"] == "OK" and t3["tok_s"] == 16.0, f"failed valid timing: {t3}")

    # 4. Unified memory parser (real `#147` dma40 log format + soft/hard floors)
    sample_log = (
        "[q4-npu] budget=7168.0 MiB: T1=3494.2 MiB (cap=3520.0), T2=3648.0 MiB (heap=0, dma40=8)\n"
        '{"vm_rss_mb":51.1,"mem_avail_after_mb":1612.8}\n'
    )
    m1 = parse_unified_memory(sample_log)
    expect(
        m1["ok"]
        and m1["vm_rss_mb"] == 51.1
        and m1["dma_buf_mib"] == 7142.2
        and m1["unified_rss_plus_dmabuf_mib"] == 7193.3
        and m1["mem_status"] == "OK",
        f"failed dma40 unified mem parse: {m1}",
    )
    m2 = parse_unified_memory(
        "[q4-npu] budget=7168.0 MiB: T1=3494.2 MiB (cap=3520.0), T2=3648.0 MiB (heap=15, dma40=0)\n"
        '{"vm_rss_mb":3692.8,"mem_avail_after_mb":950.0}\n'
    )
    expect(
        (not m2["ok"])
        and m2["dma_buf_mib"] == 3494.2
        and m2["mem_status"] == "HARD_BREACH",
        f"failed hard breach check: {m2}",
    )

    # 5. CCC verdict helper (ACCEPT / REJECT noise / REJECT secondary / VOID drift / VOID thermal)
    v_acc = evaluate_ccc(2.00, 2.15, 2.02, aa_floor=0.02, c1_temp=30.0, cand_temp=31.0, c2_temp=32.0)
    expect(v_acc["verdict"] == "ACCEPT", f"expected ACCEPT: {v_acc}")
    v_noise = evaluate_ccc(2.00, 2.03, 2.01, aa_floor=0.02)
    expect(v_noise["verdict"] == "REJECT" and "INSIDE_NOISE" in v_noise["reason"], f"expected noise REJECT: {v_noise}")
    v_sec = evaluate_ccc(
        2.00, 2.20, 2.01, secondary_pairs=[("prefill_tok_s", 100.0, 95.0, True)]
    )
    expect(v_sec["verdict"] == "REJECT" and "SECONDARY_REGRESS" in v_sec["reason"], f"expected secondary REJECT: {v_sec}")
    v_drift = evaluate_ccc(2.00, 2.20, 2.10)
    expect(v_drift["verdict"] == "VOID" and "CONTROL_DRIFT" in v_drift["reason"], f"expected drift VOID: {v_drift}")
    v_therm = evaluate_ccc(2.00, 2.20, 2.01, c1_temp=29.0, cand_temp=32.0, c2_temp=34.5)
    expect(v_therm["verdict"] == "VOID" and "THERMAL_DRIFT" in v_therm["reason"], f"expected thermal VOID: {v_therm}")

    if fails:
        for f in fails:
            print(f"[FAIL] {f}", file=sys.stderr)
        print(f"ccc_gate self-test: FAILED ({len(fails)} failures)")
        return 1
    print("ccc_gate self-test: PASS (18/18 checks)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Sybil/Harmony CCC & output guard verifier.")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit self-test suite")
    sub = ap.add_subparsers(dest="cmd")

    p_ccc = sub.add_parser("ccc", help="Evaluate C1 -> Cand -> C2 verdict")
    p_ccc.add_argument("--c1", type=float, required=True)
    p_ccc.add_argument("--cand", type=float, required=True)
    p_ccc.add_argument("--c2", type=float, required=True)
    p_ccc.add_argument("--aa-floor", type=float, default=0.02)
    p_ccc.add_argument("--c1-temp", type=float, default=None)
    p_ccc.add_argument("--cand-temp", type=float, default=None)
    p_ccc.add_argument("--c2-temp", type=float, default=None)
    p_ccc.add_argument("--lower-is-better", action="store_true")

    p_mem = sub.add_parser("parse-mem", help="Parse unified memory from q4-npu log file")
    p_mem.add_argument("--log", type=Path, required=True)

    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    if args.cmd == "ccc":
        res = evaluate_ccc(
            args.c1,
            args.cand,
            args.c2,
            higher_is_better=not args.lower_is_better,
            aa_floor=args.aa_floor,
            c1_temp=args.c1_temp,
            cand_temp=args.cand_temp,
            c2_temp=args.c2_temp,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["verdict"] == "ACCEPT" else 1
    if args.cmd == "parse-mem":
        res = parse_unified_memory(args.log.read_text(encoding="utf-8", errors="replace"))
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
