#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""Clean-room hard-cap zero-swap memory & DMA-BUF leak scorecard for Harmony.

Track 4.2-9D: Executes repeat runs of Harmony engine workloads across all five
pillars — LLM (`q4-npu`), Image (`q4-img` / FLUX.2), Voice (`q4-audio` /
Cohere + Supertonic-3), OCR (`q4-ocr` / Nuqta & Waraqa), and AV Video
(`q4-av-video`) — on either a local Linux host or an ADB-connected Android
device (`--adb-serial <DEVICE_SERIAL>`).

Samples per iteration:
  - `/proc/<pid>/status` (`VmHWM`, `VmRSS`, `VmSwap`, `RssAnon`, `RssFile`,
    `RssShmem`, `Threads`) across the target process tree
  - `/proc/<pid>/io` (`read_bytes`, `write_bytes`) for UFS / disk I/O accounting
  - `/proc/meminfo` (`MemTotal`, `MemAvailable`, `SwapTotal`, `SwapFree`)
  - DMA-BUF memory via `/sys/kernel/dmabuf/buffers` (sysfs per-inode or debug
    table) with automatic Android `dumpsys meminfo` & `/proc/meminfo` fallback
    and post-exit deferred `dma_buf` reclaim settling
  - Residual scratch/spill bytes in `/data/local/tmp` (ADB) or `--tmp-dir`
    (local) via exact per-file before/after byte diff (so unrelated deletions
    never mask leaked files)
  - OOM / `lmkd` kill detection (exit code 137 / -9 and runtime OOM markers)

Emits machine-readable JSON (`--json-out`) and Markdown (`--md-out` / stdout)
pass/fail scorecards proving 0 B DMA-BUF leaks, 0 MiB swap, 0 B residual tmp
leaks, and strict 8 GB / 12 GB / 16 GB hard RAM cap compliance.

Python 3.10+ standard library only. Zero hardcoded paths, IPs, or serials.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence


SCHEMA_VERSION = "harmony_mem_scorecard_v1"

VALID_MODALITIES: tuple[str, ...] = (
    "llm",
    "image",
    "voice",
    "ocr",
    "av_video",
    "reflex",
    "custom",
)

# Harmony hard peak VmHWM caps (MiB) grounded in 8 GB / 12 GB / 16 GB mobile
# Android LMKD budgets (accounting for Android OS reserve).
RAM_CAP_PROFILES: dict[str, dict[str, Any]] = {
    "8gb": {
        "label": "8 GB Hard-Cap (LMKD-Safe Streaming)",
        "device_ram_mb": 8192.0,
        "min_mem_avail_mb": 512.0,
        "caps_mb": {
            "llm": 4500.0,
            "image": 2560.0,
            "voice": 1536.0,
            "ocr": 1536.0,
            "av_video": 1024.0,
            "reflex": 768.0,
            "custom": 4500.0,
        },
    },
    "12gb": {
        "label": "12 GB Hard-Cap (Compact Flagship)",
        "device_ram_mb": 12288.0,
        "min_mem_avail_mb": 1024.0,
        "caps_mb": {
            "llm": 7680.0,
            "image": 4608.0,
            "voice": 2048.0,
            "ocr": 2048.0,
            "av_video": 1536.0,
            "reflex": 1024.0,
            "custom": 7680.0,
        },
    },
    "16gb": {
        "label": "16 GB Flagship (Full-Resident)",
        "device_ram_mb": 16384.0,
        "min_mem_avail_mb": 1536.0,
        "caps_mb": {
            "llm": 11264.0,
            "image": 6144.0,
            "voice": 2560.0,
            "ocr": 2560.0,
            "av_video": 2048.0,
            "reflex": 1024.0,
            "custom": 11264.0,
        },
    },
}

# Harness temporary filename prefix excluded from residual /tmp leak diffs.
HARNESS_TMP_PREFIX = "_q4mem_"

# Runtime / kernel OOM & Android lmkd signatures.
_OOM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("linux_oom", re.compile(r"\bOut of memory\b", re.IGNORECASE)),
    ("android_lmkd", re.compile(r"\blmkd\b.*\bkill(?:ed|ing)\b|\blowmemorykiller\b", re.IGNORECASE)),
    ("q4_err_oom", re.compile(r"\bQ4(?:_IMG|_OCR|_AUD|_VLOCR|_RF)?_ERR_OOM\b")),
    ("java_oom", re.compile(r"\bOutOfMemoryError\b")),
    ("cpp_bad_alloc", re.compile(r"\bstd::bad_alloc\b")),
    ("enomem", re.compile(r"\bCannot allocate memory\b", re.IGNORECASE)),
    ("rpcmem_oom", re.compile(r"\brpcmem_alloc(?:2)?\s+failed\b", re.IGNORECASE)),
    ("sigkill_msg", re.compile(r"(?:^|\s)Killed(?:\s|$)")),
)


# ============================================================================
# 1. Data Structures
# ============================================================================

@dataclass
class ProcStatusSample:
    vm_hwm_kb: int = 0
    vm_rss_kb: int = 0
    vm_swap_kb: int = 0
    rss_anon_kb: int = 0
    rss_file_kb: int = 0
    rss_shmem_kb: int = 0
    vm_size_kb: int = 0
    threads: int = 0


@dataclass
class MemInfoSample:
    mem_total_kb: int = 0
    mem_free_kb: int = 0
    mem_avail_kb: int = 0
    swap_total_kb: int = 0
    swap_free_kb: int = 0
    swap_cached_kb: int = 0
    dmabuf_kb: int = -1
    ion_kb: int = -1
    sunreclaim_kb: int = 0

    @property
    def swap_used_kb(self) -> int:
        if self.swap_total_kb <= 0:
            return 0
        return max(0, self.swap_total_kb - self.swap_free_kb)


@dataclass
class ProcIoSample:
    rchar: int = 0
    wchar: int = 0
    read_bytes: int = 0
    write_bytes: int = 0
    syscr: int = 0
    syscw: int = 0


@dataclass
class DmaBufSnapshot:
    total_bytes: int = 0
    buffer_count: int = 0
    by_exporter: dict[str, int] = field(default_factory=dict)
    source: str = "unavailable"
    observable: bool = False


@dataclass
class DumpsysMeminfoSample:
    total_ram_kb: int = 0
    free_ram_kb: int = 0
    used_ram_kb: int = 0
    lost_ram_kb: int = 0
    dmabuf_kb: int = -1
    dmabuf_heap_kb: int = -1
    ion_kb: int = -1
    zram_physical_kb: int = -1
    zram_swap_kb: int = -1
    total_pss_kb: int = -1
    total_rss_kb: int = -1
    total_swap_pss_kb: int = -1


@dataclass
class TmpDiff:
    pre_file_count: int = 0
    post_file_count: int = 0
    pre_total_bytes: int = 0
    post_total_bytes: int = 0
    added_files: dict[str, int] = field(default_factory=dict)
    grown_files: dict[str, int] = field(default_factory=dict)
    removed_files: dict[str, int] = field(default_factory=dict)
    leak_bytes: int = 0
    reclaimed_bytes: int = 0


@dataclass
class PolicyThresholds:
    repeat: int = 2
    forbid_nonzero: bool = True
    forbid_oom: bool = True
    max_swap_mb: float = 0.0
    max_dmabuf_leak_mb: float = 0.0
    max_tmp_leak_bytes: int = 0
    ram_profile: str = "8gb"
    ram_cap_gb: Optional[float] = None
    max_hwm_mb: Optional[float] = None
    max_rss_mb: Optional[float] = None
    min_mem_avail_mb: Optional[float] = None
    require_dmabuf_source: bool = False
    max_system_swap_mb: Optional[float] = None


@dataclass
class WorkloadSpec:
    label: str
    modality: str
    cmd: Any  # str or list[str]
    max_hwm_mb: Optional[float] = None
    max_rss_mb: Optional[float] = None
    cwd: Optional[str] = None
    env: dict[str, str] = field(default_factory=dict)
    timeout_sec: float = 600.0


@dataclass
class IterationResult:
    iteration: int
    exit_code: int
    wall_ms: float
    timed_out: bool = False
    oom_detected: bool = False
    oom_reasons: list[str] = field(default_factory=list)
    peak_vm_hwm_mb: float = 0.0
    peak_vm_rss_mb: float = 0.0
    peak_vm_swap_mb: float = 0.0
    peak_rss_anon_mb: float = 0.0
    peak_rss_file_mb: float = 0.0
    peak_pss_mb: Optional[float] = None
    peak_swap_pss_mb: Optional[float] = None
    peak_threads: int = 0
    pre_mem_avail_mb: float = 0.0
    min_mem_avail_mb: float = 0.0
    post_mem_avail_mb: float = 0.0
    system_swap_delta_mb: float = 0.0
    pre_dmabuf_mb: float = 0.0
    post_dmabuf_mb: float = 0.0
    dmabuf_leak_mb: float = 0.0
    dmabuf_pre_count: int = 0
    dmabuf_post_count: int = 0
    dmabuf_source: str = "unavailable"
    dmabuf_observable: bool = False
    dmabuf_reclaim_wait_ms: float = 0.0
    tmp_dir: Optional[str] = None
    tmp_leak_bytes: int = 0
    tmp_leaked_files: dict[str, int] = field(default_factory=dict)
    io_read_mb: float = 0.0
    io_write_mb: float = 0.0
    sample_count: int = 0
    cgroup_memory_max_mb: Optional[float] = None
    cgroup_peak_mb: Optional[float] = None
    passed: bool = True
    violations: list[str] = field(default_factory=list)
    stdout_tail: str = ""
    stderr_tail: str = ""


@dataclass
class WorkloadReport:
    label: str
    modality: str
    cmd_display: str
    ram_cap_mb: float
    repeat: int
    iterations: list[IterationResult] = field(default_factory=list)
    peak_vm_hwm_mb: float = 0.0
    peak_vm_rss_mb: float = 0.0
    peak_vm_swap_mb: float = 0.0
    max_system_swap_delta_mb: float = 0.0
    max_dmabuf_leak_mb: float = 0.0
    cumulative_dmabuf_drift_mb: float = 0.0
    dmabuf_source: str = "unavailable"
    dmabuf_observable: bool = False
    max_tmp_leak_bytes: int = 0
    cumulative_tmp_leak_bytes: int = 0
    min_mem_avail_mb: float = 0.0
    total_io_read_mb: float = 0.0
    total_io_write_mb: float = 0.0
    any_oom: bool = False
    any_nonzero: bool = False
    passed: bool = True
    violations: list[str] = field(default_factory=list)


# ============================================================================
# 2. Pure Linux / Android Telemetry Parsers
# ============================================================================

def _to_kb(value: int, unit: str) -> int:
    u = unit.strip().lower()
    if u in ("kb", "k", "kib"):
        return value
    if u in ("mb", "m", "mib"):
        return value * 1024
    if u in ("gb", "g", "gib"):
        return value * 1024 * 1024
    if u in ("b", "bytes"):
        return value // 1024
    return value


def _kb_to_mb(kb: float) -> float:
    return round(kb / 1024.0, 4)


def _bytes_to_mb(nbytes: float) -> float:
    return round(nbytes / (1024.0 * 1024.0), 4)


def parse_proc_status(text: str) -> ProcStatusSample:
    """Parse `/proc/<pid>/status` extracting VmHWM, VmRSS, VmSwap, RSS splits, Threads."""
    sample = ProcStatusSample()
    key_map = {
        "VmHWM": "vm_hwm_kb",
        "VmRSS": "vm_rss_kb",
        "VmSwap": "vm_swap_kb",
        "RssAnon": "rss_anon_kb",
        "RssFile": "rss_file_kb",
        "RssShmem": "rss_shmem_kb",
        "VmSize": "vm_size_kb",
    }
    for raw_line in text.splitlines():
        if ":" not in raw_line:
            continue
        key, rest = raw_line.split(":", 1)
        key = key.strip()
        parts = rest.strip().split()
        if not parts:
            continue
        if key == "Threads":
            try:
                sample.threads = int(parts[0])
            except ValueError:
                pass
            continue
        attr = key_map.get(key)
        if attr is None:
            continue
        try:
            val = int(parts[0])
        except ValueError:
            continue
        unit = parts[1] if len(parts) >= 2 else "kB"
        setattr(sample, attr, max(0, _to_kb(val, unit)))
    return sample


def merge_proc_status_tree(samples: Sequence[ProcStatusSample]) -> ProcStatusSample:
    """Aggregate `/proc/<pid>/status` across a parent + live child process tree."""
    if not samples:
        return ProcStatusSample()
    return ProcStatusSample(
        vm_hwm_kb=sum(s.vm_hwm_kb for s in samples),
        vm_rss_kb=sum(s.vm_rss_kb for s in samples),
        vm_swap_kb=sum(s.vm_swap_kb for s in samples),
        rss_anon_kb=sum(s.rss_anon_kb for s in samples),
        rss_file_kb=sum(s.rss_file_kb for s in samples),
        rss_shmem_kb=sum(s.rss_shmem_kb for s in samples),
        vm_size_kb=sum(s.vm_size_kb for s in samples),
        threads=sum(s.threads for s in samples),
    )


def parse_proc_meminfo(text: str) -> MemInfoSample:
    """Parse `/proc/meminfo` for RAM, swap, and optional kernel DMA-BUF/ION counters."""
    info = MemInfoSample()
    key_map = {
        "MemTotal": "mem_total_kb",
        "MemFree": "mem_free_kb",
        "MemAvailable": "mem_avail_kb",
        "SwapTotal": "swap_total_kb",
        "SwapFree": "swap_free_kb",
        "SwapCached": "swap_cached_kb",
        "SUnreclaim": "sunreclaim_kb",
        "Dmabuf": "dmabuf_kb",
        "DmaBuf": "dmabuf_kb",
        "ION": "ion_kb",
        "IonTotal": "ion_kb",
    }
    for raw_line in text.splitlines():
        if ":" not in raw_line:
            continue
        key, rest = raw_line.split(":", 1)
        attr = key_map.get(key.strip())
        if attr is None:
            continue
        parts = rest.strip().split()
        if not parts:
            continue
        try:
            val = int(parts[0])
        except ValueError:
            continue
        unit = parts[1] if len(parts) >= 2 else "kB"
        setattr(info, attr, max(0, _to_kb(val, unit)))
    return info


def parse_proc_io(text: str) -> ProcIoSample:
    """Parse `/proc/<pid>/io` read/write byte & syscall counters."""
    io = ProcIoSample()
    valid = {"rchar", "wchar", "read_bytes", "write_bytes", "syscr", "syscw"}
    for raw_line in text.splitlines():
        if ":" not in raw_line:
            continue
        key, rest = raw_line.split(":", 1)
        k = key.strip()
        if k not in valid:
            continue
        try:
            setattr(io, k, max(0, int(rest.strip().split()[0])))
        except (ValueError, IndexError):
            continue
    return io


def parse_dmabuf_buffers(text: str, source: str = "sysfs_dmabuf_buffers") -> DmaBufSnapshot:
    """Parse Linux/Android DMA-BUF buffer tables or sysfs per-inode exports.

    Supports:
      1. Sysfs collector lines: `DMABUF_SYSFS_ENTRY <ino> <size_bytes> <exporter>`
      2. Debugfs/sysfs table (`size flags mode count exp_name ino name`) where
         size is decimal (`%08zu`) or explicit `0x...` hex.
      3. Summary line: `Total <N> objects, <M> bytes`
    """
    total_bytes = 0
    count = 0
    by_exporter: dict[str, int] = {}
    parsed_any = False

    re_total = re.compile(r"Total\s+(\d+)\s+objects?,\s+(\d+)\s+bytes", re.IGNORECASE)

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("DMABUF_SYSFS_UNREADABLE"):
            return DmaBufSnapshot(total_bytes=0, buffer_count=0, by_exporter={}, source="unavailable", observable=False)
        if line.startswith("DMABUF_SYSFS_EMPTY"):
            return DmaBufSnapshot(total_bytes=0, buffer_count=0, by_exporter={}, source=source, observable=True)
        if line.startswith("DMABUF_SYSFS_ENTRY"):
            parts = line.split(None, 3)
            if len(parts) >= 3:
                try:
                    sz = int(parts[2], 0)
                except ValueError:
                    continue
                exp = parts[3].strip() if len(parts) >= 4 and parts[3].strip() else "unknown"
                if sz >= 0:
                    total_bytes += sz
                    count += 1
                    by_exporter[exp] = by_exporter.get(exp, 0) + sz
                    parsed_any = True
            continue

        m_tot = re_total.search(line)
        if m_tot:
            if not parsed_any:
                count = int(m_tot.group(1))
                total_bytes = int(m_tot.group(2))
                parsed_any = True
            continue

        low = line.lower()
        if low.startswith("size") and ("exp_name" in low or "flags" in low):
            parsed_any = True
            continue
        if low.startswith("dma-buf") or low.startswith("attached devices") or low.startswith("total"):
            continue

        parts = line.split()
        # Standard kernel dma_buf_debug_show row:
        # size(dec) flags(hex) mode(hex) count(dec) exp_name ino [name...]
        if len(parts) >= 6:
            sz_tok = parts[0]
            try:
                if sz_tok.lower().startswith("0x"):
                    sz = int(sz_tok, 16)
                elif sz_tok.isdigit():
                    sz = int(sz_tok, 10)
                else:
                    continue
                # Sanity check flags/mode look hex and count looks decimal
                int(parts[1], 16)
                int(parts[2], 16)
                int(parts[3], 10)
            except ValueError:
                continue
            exp = parts[4]
            total_bytes += max(0, sz)
            count += 1
            by_exporter[exp] = by_exporter.get(exp, 0) + max(0, sz)
            parsed_any = True

    return DmaBufSnapshot(
        total_bytes=total_bytes,
        buffer_count=count,
        by_exporter=by_exporter,
        source=source if parsed_any else "unavailable",
        observable=parsed_any,
    )


def _parse_dumpsys_kb(num_str: str, unit_str: str = "K") -> int:
    val = int(num_str.replace(",", "").strip())
    return max(0, _to_kb(val, unit_str or "K"))


def parse_dumpsys_meminfo(text: str) -> DumpsysMeminfoSample:
    """Parse Android `dumpsys meminfo` (both system-wide and per-PID formats)."""
    out = DumpsysMeminfoSample()

    re_total_ram = re.compile(r"Total RAM:\s*([\d,]+)\s*([KMG]?B?)", re.IGNORECASE)
    re_free_ram = re.compile(r"Free RAM:\s*([\d,]+)\s*([KMG]?B?)", re.IGNORECASE)
    re_used_ram = re.compile(r"Used RAM:\s*([\d,]+)\s*([KMG]?B?)", re.IGNORECASE)
    re_lost_ram = re.compile(r"Lost RAM:\s*([\d,]+)\s*([KMG]?B?)", re.IGNORECASE)
    re_dmabuf_heap = re.compile(r"DMA-BUF\s+Heaps?:\s*([\d,]+)\s*([KMG]?B?)", re.IGNORECASE)
    re_dmabuf = re.compile(r"(?:^|\s)DMA-BUF:\s*([\d,]+)\s*([KMG]?B?)", re.IGNORECASE)
    re_ion = re.compile(r"(?:^|\s)ION:\s*([\d,]+)\s*([KMG]?B?)", re.IGNORECASE)
    re_zram = re.compile(
        r"ZRAM:\s*([\d,]+)\s*([KMG]?B?)\s+physical\s+used\s+for\s+([\d,]+)\s*([KMG]?B?)\s+in\s+swap",
        re.IGNORECASE,
    )
    re_pid_total_pss = re.compile(
        r"TOTAL\s+PSS:\s*([\d,]+)(?:\s+TOTAL\s+RSS:\s*([\d,]+))?(?:\s+TOTAL\s+SWAP\s+(?:PSS)?:\s*([\d,]+))?",
        re.IGNORECASE,
    )
    re_pid_table_total = re.compile(
        r"^\s*TOTAL\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)",
        re.IGNORECASE,
    )

    for line in text.splitlines():
        m = re_total_ram.search(line)
        if m:
            out.total_ram_kb = _parse_dumpsys_kb(m.group(1), m.group(2))
        m = re_free_ram.search(line)
        if m:
            out.free_ram_kb = _parse_dumpsys_kb(m.group(1), m.group(2))
        m = re_used_ram.search(line)
        if m:
            out.used_ram_kb = _parse_dumpsys_kb(m.group(1), m.group(2))
        m = re_lost_ram.search(line)
        if m:
            out.lost_ram_kb = _parse_dumpsys_kb(m.group(1), m.group(2))
        m = re_dmabuf_heap.search(line)
        if m:
            out.dmabuf_heap_kb = _parse_dumpsys_kb(m.group(1), m.group(2))
        elif (m := re_dmabuf.search(line)) is not None:
            out.dmabuf_kb = _parse_dumpsys_kb(m.group(1), m.group(2))
        m = re_ion.search(line)
        if m:
            out.ion_kb = _parse_dumpsys_kb(m.group(1), m.group(2))
        m = re_zram.search(line)
        if m:
            out.zram_physical_kb = _parse_dumpsys_kb(m.group(1), m.group(2))
            out.zram_swap_kb = _parse_dumpsys_kb(m.group(3), m.group(4))
        m = re_pid_total_pss.search(line)
        if m:
            out.total_pss_kb = _parse_dumpsys_kb(m.group(1), "K")
            if m.group(2):
                out.total_rss_kb = _parse_dumpsys_kb(m.group(2), "K")
            if m.group(3):
                out.total_swap_pss_kb = _parse_dumpsys_kb(m.group(3), "K")
        elif (m := re_pid_table_total.match(line)) is not None:
            # Columns: Pss Total | Private Dirty | Private Clean | SwapPss Dirty | Rss Total | Heap Size | Heap Alloc
            if out.total_pss_kb < 0:
                out.total_pss_kb = _parse_dumpsys_kb(m.group(1), "K")
            if out.total_swap_pss_kb < 0:
                out.total_swap_pss_kb = _parse_dumpsys_kb(m.group(4), "K")
            if out.total_rss_kb < 0:
                out.total_rss_kb = _parse_dumpsys_kb(m.group(5), "K")

    return out


def dmabuf_from_sources(
    sysfs_text: str = "",
    dumpsys_text: str = "",
    meminfo: Optional[MemInfoSample] = None,
) -> DmaBufSnapshot:
    """Resolve best available DMA-BUF snapshot across sysfs -> dumpsys -> meminfo."""
    if sysfs_text.strip():
        snap = parse_dmabuf_buffers(sysfs_text, source="sysfs_dmabuf_buffers")
        if snap.observable:
            return snap

    if dumpsys_text.strip():
        ds = parse_dumpsys_meminfo(dumpsys_text)
        # Prefer explicit DMA-BUF total, then DMA-BUF Heap, then ION.
        for label, val_kb in (
            ("dumpsys_meminfo_dmabuf", ds.dmabuf_kb),
            ("dumpsys_meminfo_dmabuf_heap", ds.dmabuf_heap_kb),
            ("dumpsys_meminfo_ion", ds.ion_kb),
        ):
            if val_kb >= 0:
                return DmaBufSnapshot(
                    total_bytes=val_kb * 1024,
                    buffer_count=0,
                    by_exporter={label: val_kb * 1024},
                    source=label,
                    observable=True,
                )

    if meminfo is not None:
        if meminfo.dmabuf_kb >= 0:
            return DmaBufSnapshot(
                total_bytes=meminfo.dmabuf_kb * 1024,
                buffer_count=0,
                by_exporter={"proc_meminfo_dmabuf": meminfo.dmabuf_kb * 1024},
                source="proc_meminfo_dmabuf",
                observable=True,
            )
        if meminfo.ion_kb >= 0:
            return DmaBufSnapshot(
                total_bytes=meminfo.ion_kb * 1024,
                buffer_count=0,
                by_exporter={"proc_meminfo_ion": meminfo.ion_kb * 1024},
                source="proc_meminfo_ion",
                observable=True,
            )

    return DmaBufSnapshot(total_bytes=0, buffer_count=0, by_exporter={}, source="unavailable", observable=False)


def parse_tmp_inventory(text: str, exclude_prefix: str = HARNESS_TMP_PREFIX) -> dict[str, int]:
    """Parse `<size_bytes> <path>` lines into a mapping of path -> byte size."""
    inv: dict[str, int] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        try:
            sz = int(parts[0])
        except ValueError:
            continue
        path = parts[1].strip()
        base = os.path.basename(path)
        if exclude_prefix and base.startswith(exclude_prefix):
            continue
        inv[path] = max(0, sz)
    return inv


def scan_local_tmp_inventory(tmp_dir: Path, exclude_prefix: str = HARNESS_TMP_PREFIX) -> dict[str, int]:
    """Recursively snapshot file byte sizes under a local directory."""
    inv: dict[str, int] = {}
    if not tmp_dir.exists():
        return inv
    for root, _dirs, files in os.walk(tmp_dir):
        for name in files:
            if exclude_prefix and name.startswith(exclude_prefix):
                continue
            full = Path(root) / name
            try:
                st = full.lstat()
                rel = full.relative_to(tmp_dir).as_posix()
                inv[rel] = max(0, int(st.st_size))
            except OSError:
                continue
    return inv


def compute_tmp_diff(pre: dict[str, int], post: dict[str, int]) -> TmpDiff:
    """Compute exact per-file residual leak bytes between pre and post snapshots."""
    added: dict[str, int] = {}
    grown: dict[str, int] = {}
    removed: dict[str, int] = {}
    reclaimed = 0

    for path, post_sz in post.items():
        if path not in pre:
            added[path] = post_sz
        elif post_sz > pre[path]:
            grown[path] = post_sz - pre[path]
        elif post_sz < pre[path]:
            reclaimed += pre[path] - post_sz

    for path, pre_sz in pre.items():
        if path not in post:
            removed[path] = pre_sz
            reclaimed += pre_sz

    leak_bytes = sum(added.values()) + sum(grown.values())
    return TmpDiff(
        pre_file_count=len(pre),
        post_file_count=len(post),
        pre_total_bytes=sum(pre.values()),
        post_total_bytes=sum(post.values()),
        added_files=added,
        grown_files=grown,
        removed_files=removed,
        leak_bytes=leak_bytes,
        reclaimed_bytes=reclaimed,
    )


def detect_oom(
    exit_code: int,
    stdout: str = "",
    stderr: str = "",
    extra_log: str = "",
) -> tuple[bool, list[str]]:
    """Detect process OOM / Android lmkd SIGKILL from exit code and runtime output."""
    reasons: list[str] = []
    if exit_code in (137, -9):
        reasons.append(f"exit_code={exit_code} (SIGKILL/OOM/lmkd)")
    combined = "\n".join(part for part in (stdout, stderr, extra_log) if part)
    for tag, rx in _OOM_PATTERNS:
        if rx.search(combined):
            reasons.append(f"marker={tag}")
    return (len(reasons) > 0), reasons


def read_local_dmabuf_snapshot() -> DmaBufSnapshot:
    """Read local Linux DMA-BUF accounting from `/sys/kernel/dmabuf/buffers` or `/proc/meminfo`."""
    sysfs_root = Path("/sys/kernel/dmabuf/buffers")
    if sysfs_root.is_dir():
        lines: list[str] = []
        unreadable = False
        try:
            entries = sorted(sysfs_root.iterdir())
        except OSError:
            entries = []
            unreadable = True
        if not unreadable:
            for entry in entries:
                if not entry.is_dir():
                    continue
                sz_p = entry / "size"
                exp_p = entry / "exporter_name"
                try:
                    sz_txt = sz_p.read_text(encoding="utf-8", errors="replace").strip()
                    exp_txt = (
                        exp_p.read_text(encoding="utf-8", errors="replace").strip()
                        if exp_p.is_file()
                        else "unknown"
                    )
                    lines.append(f"DMABUF_SYSFS_ENTRY {entry.name} {sz_txt} {exp_txt}")
                except OSError:
                    unreadable = True
                    continue
            if lines:
                return parse_dmabuf_buffers("\n".join(lines), source="sysfs_dmabuf_buffers")
            if not unreadable:
                return DmaBufSnapshot(total_bytes=0, buffer_count=0, source="sysfs_dmabuf_buffers", observable=True)

    for table_path in (Path("/sys/kernel/dmabuf/buffers"), Path("/sys/kernel/debug/dma_buf/bufinfo")):
        if table_path.is_file():
            try:
                txt = table_path.read_text(encoding="utf-8", errors="replace")
                snap = parse_dmabuf_buffers(txt, source=str(table_path))
                if snap.observable:
                    return snap
            except OSError:
                continue

    meminfo_path = Path("/proc/meminfo")
    if meminfo_path.is_file():
        try:
            mi = parse_proc_meminfo(meminfo_path.read_text(encoding="utf-8", errors="replace"))
            return dmabuf_from_sources(meminfo=mi)
        except OSError:
            pass

    return DmaBufSnapshot()


def read_local_cgroup_limits() -> tuple[Optional[float], Optional[float]]:
    """Return `(memory_max_mb, memory_peak_mb)` on Linux cgroup v2/v1 if readable."""
    if os.name != "posix":
        return None, None
    cg_file = Path("/proc/self/cgroup")
    if not cg_file.is_file():
        return None, None
    try:
        lines = cg_file.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None, None

    mem_max_mb: Optional[float] = None
    mem_peak_mb: Optional[float] = None
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        hier, ctrl, rel = parts
        rel = rel.lstrip("/")
        if hier == "0" and ctrl == "":
            base = Path("/sys/fs/cgroup") / rel if rel else Path("/sys/fs/cgroup")
            for fname, is_peak in (("memory.max", False), ("memory.peak", True)):
                p = base / fname
                if p.is_file():
                    try:
                        val = p.read_text(encoding="utf-8").strip()
                        if val.isdigit():
                            mb = _bytes_to_mb(int(val))
                            if is_peak:
                                mem_peak_mb = mb
                            else:
                                mem_max_mb = mb
                    except OSError:
                        pass
            break
    return mem_max_mb, mem_peak_mb


# ============================================================================
# 3. Hard RAM Cap Policy Resolution & Evaluation Engine
# ============================================================================

def resolve_ram_cap_mb(
    modality: str,
    policy: PolicyThresholds,
    workload_override_mb: Optional[float] = None,
) -> float:
    """Resolve effective peak VmHWM cap (MiB) for a modality and RAM profile."""
    if workload_override_mb is not None and workload_override_mb > 0.0:
        return float(workload_override_mb)
    if policy.max_hwm_mb is not None and policy.max_hwm_mb > 0.0:
        return float(policy.max_hwm_mb)

    profile_key = policy.ram_profile.lower()
    if policy.ram_cap_gb is not None and policy.ram_cap_gb > 0.0:
        gb = float(policy.ram_cap_gb)
        if abs(gb - 8.0) < 0.25:
            profile_key = "8gb"
        elif abs(gb - 12.0) < 0.25:
            profile_key = "12gb"
        elif abs(gb - 16.0) < 0.25:
            profile_key = "16gb"
        else:
            # Custom GB cap: scale conservatively against 8 GB usable headroom.
            base_8g = RAM_CAP_PROFILES["8gb"]["caps_mb"].get(modality, 4500.0)
            ratio = gb / 8.0
            return round(min(gb * 1024.0 * 0.72, base_8g * ratio), 2)

    prof = RAM_CAP_PROFILES.get(profile_key, RAM_CAP_PROFILES["8gb"])
    return float(prof["caps_mb"].get(modality, prof["caps_mb"]["custom"]))


def evaluate_iteration(
    it: IterationResult,
    policy: PolicyThresholds,
    ram_cap_mb: float,
    workload_max_rss_mb: Optional[float] = None,
) -> IterationResult:
    """Apply hard-cap zero-swap / zero-leak / zero-OOM rules to one iteration."""
    violations: list[str] = []

    if it.timed_out:
        violations.append(f"iter {it.iteration}: command timed out")

    if policy.forbid_nonzero and it.exit_code != 0:
        violations.append(f"iter {it.iteration}: non-zero exit_code={it.exit_code}")

    if policy.forbid_oom and it.oom_detected:
        reasons_s = ", ".join(it.oom_reasons) if it.oom_reasons else "oom"
        violations.append(f"iter {it.iteration}: OOM detected ({reasons_s})")

    if policy.max_swap_mb >= 0.0:
        if it.peak_vm_swap_mb > policy.max_swap_mb + 1e-6:
            violations.append(
                f"iter {it.iteration}: peak VmSwap {it.peak_vm_swap_mb:.2f} MiB "
                f"> max_swap_mb {policy.max_swap_mb:.2f} MiB"
            )
        if it.peak_swap_pss_mb is not None and it.peak_swap_pss_mb > policy.max_swap_mb + 1e-6:
            violations.append(
                f"iter {it.iteration}: peak SwapPSS {it.peak_swap_pss_mb:.2f} MiB "
                f"> max_swap_mb {policy.max_swap_mb:.2f} MiB"
            )

    if policy.max_system_swap_mb is not None and policy.max_system_swap_mb >= 0.0:
        if it.system_swap_delta_mb > policy.max_system_swap_mb + 1e-6:
            violations.append(
                f"iter {it.iteration}: system swap delta {it.system_swap_delta_mb:.2f} MiB "
                f"> max_system_swap_mb {policy.max_system_swap_mb:.2f} MiB"
            )

    if policy.max_dmabuf_leak_mb >= 0.0:
        if policy.require_dmabuf_source and not it.dmabuf_observable:
            violations.append(
                f"iter {it.iteration}: DMA-BUF telemetry unavailable (--require-dmabuf-source)"
            )
        if it.dmabuf_observable and it.dmabuf_leak_mb > policy.max_dmabuf_leak_mb + 1e-6:
            violations.append(
                f"iter {it.iteration}: DMA-BUF leak {it.dmabuf_leak_mb:.3f} MiB "
                f"> max_dmabuf_leak_mb {policy.max_dmabuf_leak_mb:.3f} MiB "
                f"(source={it.dmabuf_source})"
            )

    if policy.max_tmp_leak_bytes >= 0 and it.tmp_leak_bytes > policy.max_tmp_leak_bytes:
        leaked_names = ", ".join(sorted(it.tmp_leaked_files.keys())[:5])
        suffix = f" ({leaked_names})" if leaked_names else ""
        violations.append(
            f"iter {it.iteration}: residual tmp leak {it.tmp_leak_bytes} B "
            f"> max_tmp_leak_bytes {policy.max_tmp_leak_bytes} B{suffix}"
        )

    if ram_cap_mb > 0.0 and it.peak_vm_hwm_mb > ram_cap_mb + 1e-6:
        violations.append(
            f"iter {it.iteration}: peak VmHWM {it.peak_vm_hwm_mb:.2f} MiB "
            f"> RAM cap {ram_cap_mb:.2f} MiB"
        )

    eff_max_rss = workload_max_rss_mb if (workload_max_rss_mb and workload_max_rss_mb > 0.0) else policy.max_rss_mb
    if eff_max_rss is not None and eff_max_rss > 0.0 and it.peak_vm_rss_mb > eff_max_rss + 1e-6:
        violations.append(
            f"iter {it.iteration}: peak VmRSS {it.peak_vm_rss_mb:.2f} MiB "
            f"> max_rss_mb {eff_max_rss:.2f} MiB"
        )

    if (
        policy.min_mem_avail_mb is not None
        and policy.min_mem_avail_mb > 0.0
        and it.min_mem_avail_mb > 0.0
        and it.min_mem_avail_mb < policy.min_mem_avail_mb
    ):
        violations.append(
            f"iter {it.iteration}: min MemAvailable {it.min_mem_avail_mb:.2f} MiB "
            f"< min_mem_avail_mb {policy.min_mem_avail_mb:.2f} MiB"
        )

    it.violations = violations
    it.passed = len(violations) == 0
    return it


def evaluate_workload(
    spec: WorkloadSpec,
    iterations: list[IterationResult],
    policy: PolicyThresholds,
) -> WorkloadReport:
    """Aggregate repeat iterations for one workload and evaluate cross-repeat drift."""
    ram_cap_mb = resolve_ram_cap_mb(spec.modality, policy, spec.max_hwm_mb)
    evaluated = [evaluate_iteration(it, policy, ram_cap_mb, spec.max_rss_mb) for it in iterations]

    cmd_display = spec.cmd if isinstance(spec.cmd, str) else " ".join(shlex.quote(str(x)) for x in spec.cmd)

    violations: list[str] = []
    for it in evaluated:
        violations.extend(it.violations)

    obs_iters = [it for it in evaluated if it.dmabuf_observable]
    cum_dmabuf_drift = 0.0
    if obs_iters:
        cum_dmabuf_drift = round(obs_iters[-1].post_dmabuf_mb - obs_iters[0].pre_dmabuf_mb, 4)
        if policy.max_dmabuf_leak_mb >= 0.0 and cum_dmabuf_drift > policy.max_dmabuf_leak_mb + 1e-6:
            violations.append(
                f"cumulative repeat DMA-BUF drift {cum_dmabuf_drift:.3f} MiB "
                f"> max_dmabuf_leak_mb {policy.max_dmabuf_leak_mb:.3f} MiB "
                f"across {len(obs_iters)} iterations"
            )

    cum_tmp_leak = sum(max(0, it.tmp_leak_bytes) for it in evaluated)
    if policy.max_tmp_leak_bytes >= 0 and cum_tmp_leak > policy.max_tmp_leak_bytes:
        msg = (
            f"cumulative repeat tmp leak {cum_tmp_leak} B "
            f"> max_tmp_leak_bytes {policy.max_tmp_leak_bytes} B"
        )
        if not any("residual tmp leak" in v for v in violations):
            violations.append(msg)

    avail_vals = [it.min_mem_avail_mb for it in evaluated if it.min_mem_avail_mb > 0.0]

    return WorkloadReport(
        label=spec.label,
        modality=spec.modality,
        cmd_display=cmd_display,
        ram_cap_mb=round(ram_cap_mb, 2),
        repeat=len(evaluated),
        iterations=evaluated,
        peak_vm_hwm_mb=round(max((it.peak_vm_hwm_mb for it in evaluated), default=0.0), 3),
        peak_vm_rss_mb=round(max((it.peak_vm_rss_mb for it in evaluated), default=0.0), 3),
        peak_vm_swap_mb=round(max((it.peak_vm_swap_mb for it in evaluated), default=0.0), 3),
        max_system_swap_delta_mb=round(max((it.system_swap_delta_mb for it in evaluated), default=0.0), 3),
        max_dmabuf_leak_mb=round(max((it.dmabuf_leak_mb for it in evaluated), default=0.0), 4),
        cumulative_dmabuf_drift_mb=cum_dmabuf_drift,
        dmabuf_source=obs_iters[-1].dmabuf_source if obs_iters else "unavailable",
        dmabuf_observable=bool(obs_iters),
        max_tmp_leak_bytes=max((it.tmp_leak_bytes for it in evaluated), default=0),
        cumulative_tmp_leak_bytes=cum_tmp_leak,
        min_mem_avail_mb=round(min(avail_vals), 2) if avail_vals else 0.0,
        total_io_read_mb=round(sum(it.io_read_mb for it in evaluated), 3),
        total_io_write_mb=round(sum(it.io_write_mb for it in evaluated), 3),
        any_oom=any(it.oom_detected for it in evaluated),
        any_nonzero=any(it.exit_code != 0 for it in evaluated),
        passed=len(violations) == 0,
        violations=violations,
    )


def build_scorecard(
    workloads: Sequence[WorkloadReport],
    policy: PolicyThresholds,
    target_info: dict[str, Any],
) -> dict[str, Any]:
    """Assemble machine-readable pass/fail scorecard dictionary."""
    all_violations: list[str] = []
    for w in workloads:
        for v in w.violations:
            all_violations.append(f"[{w.modality}:{w.label}] {v}")

    overall_passed = bool(workloads) and all(w.passed for w in workloads)
    return {
        "schema_version": SCHEMA_VERSION,
        "passed": overall_passed,
        "target": target_info,
        "policy": dataclasses.asdict(policy),
        "summary": {
            "workloads_total": len(workloads),
            "workloads_passed": sum(1 for w in workloads if w.passed),
            "workloads_failed": sum(1 for w in workloads if not w.passed),
            "max_peak_vm_hwm_mb": round(max((w.peak_vm_hwm_mb for w in workloads), default=0.0), 3),
            "max_peak_vm_rss_mb": round(max((w.peak_vm_rss_mb for w in workloads), default=0.0), 3),
            "max_peak_vm_swap_mb": round(max((w.peak_vm_swap_mb for w in workloads), default=0.0), 3),
            "max_dmabuf_leak_mb": round(max((w.max_dmabuf_leak_mb for w in workloads), default=0.0), 4),
            "max_cumulative_dmabuf_drift_mb": round(
                max((w.cumulative_dmabuf_drift_mb for w in workloads), default=0.0), 4
            ),
            "max_tmp_leak_bytes": max((w.max_tmp_leak_bytes for w in workloads), default=0),
            "any_oom": any(w.any_oom for w in workloads),
            "any_nonzero": any(w.any_nonzero for w in workloads),
        },
        "workloads": [dataclasses.asdict(w) for w in workloads],
        "violations": all_violations,
    }


def render_markdown_scorecard(scorecard: dict[str, Any]) -> str:
    """Render clean GitHub-Flavored Markdown pass/fail scorecard."""
    passed = bool(scorecard.get("passed"))
    verdict = "PASS" if passed else "FAIL"
    target = scorecard.get("target", {})
    pol = scorecard.get("policy", {})
    summ = scorecard.get("summary", {})
    ram_label = (
        f"{pol['ram_cap_gb']:.1f} GB"
        if pol.get("ram_cap_gb")
        else str(pol.get("ram_profile", "8gb")).upper()
    )

    lines: list[str] = [
        f"# Harmony Memory & DMA-BUF Leak Scorecard — `{verdict}`",
        "",
        f"- **Target:** `{target.get('mode', 'unknown')}`"
        + (f" (`{target.get('device_model')}`)" if target.get("device_model") else "")
        + (f" · OS `{target.get('os_info')}`" if target.get("os_info") else ""),
        f"- **RAM Cap Profile:** `{ram_label}` · **Repeat:** `{pol.get('repeat', 2)}x`",
        f"- **Hard Gates:** `forbid_nonzero={pol.get('forbid_nonzero')}` · "
        f"`forbid_oom={pol.get('forbid_oom')}` · "
        f"`max_swap_mb={pol.get('max_swap_mb')} MiB` · "
        f"`max_dmabuf_leak_mb={pol.get('max_dmabuf_leak_mb')} MiB` · "
        f"`max_tmp_leak_bytes={pol.get('max_tmp_leak_bytes')} B`",
        f"- **Workloads Passed:** `{summ.get('workloads_passed', 0)}/{summ.get('workloads_total', 0)}`",
        "",
        "## Modality Scorecard Summary",
        "",
        "| Modality | Workload | Cap (MiB) | Peak VmHWM (MiB) | Peak VmRSS (MiB) | Peak VmSwap (MiB) "
        "| Sys Swap Δ (MiB) | DMA-BUF Leak / Drift (MiB) | Tmp Leak (B) | IO Read (MiB) | OOM | Exit | Status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|",
    ]

    for w in scorecard.get("workloads", []):
        dmabuf_cell = (
            f"{w['max_dmabuf_leak_mb']:.3f} / {w['cumulative_dmabuf_drift_mb']:.3f}"
            if w.get("dmabuf_observable")
            else "n/a"
        )
        oom_cell = "YES" if w.get("any_oom") else "0"
        exit_cell = "NONZERO" if w.get("any_nonzero") else "0"
        st_cell = "**PASS**" if w.get("passed") else "**FAIL**"
        lines.append(
            f"| `{w['modality']}` | `{w['label']}` | {w['ram_cap_mb']:.1f} | "
            f"{w['peak_vm_hwm_mb']:.2f} | {w['peak_vm_rss_mb']:.2f} | "
            f"{w['peak_vm_swap_mb']:.2f} | {w['max_system_swap_delta_mb']:.2f} | "
            f"{dmabuf_cell} | {w['max_tmp_leak_bytes']} | {w['total_io_read_mb']:.2f} | "
            f"{oom_cell} | {exit_cell} | {st_cell} |"
        )

    lines.extend([
        "",
        "## Per-Iteration Breakdown",
        "",
        "| Workload | Iter | Exit | Wall (ms) | Peak VmHWM (MiB) | Peak VmRSS (MiB) | VmSwap (MiB) "
        "| DMA-BUF Δ (MiB) | DMA-BUF Source | Min MemAvail (MiB) | Tmp Leak (B) | Verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|:---:|",
    ])
    for w in scorecard.get("workloads", []):
        for it in w.get("iterations", []):
            d_cell = f"{it['dmabuf_leak_mb']:+.3f}" if it.get("dmabuf_observable") else "n/a"
            ma_cell = f"{it['min_mem_avail_mb']:.1f}" if it.get("min_mem_avail_mb", 0.0) > 0 else "n/a"
            lines.append(
                f"| `{w['label']}` | {it['iteration']} | {it['exit_code']} | {it['wall_ms']:.1f} | "
                f"{it['peak_vm_hwm_mb']:.2f} | {it['peak_vm_rss_mb']:.2f} | {it['peak_vm_swap_mb']:.2f} | "
                f"{d_cell} | `{it['dmabuf_source']}` | {ma_cell} | {it['tmp_leak_bytes']} | "
                f"{'PASS' if it.get('passed') else 'FAIL'} |"
            )

    viols = scorecard.get("violations") or []
    if viols:
        lines.extend(["", "## Policy Violations", ""])
        for v in viols:
            lines.append(f"- {v}")

    return "\n".join(lines) + "\n"


# ============================================================================
# 4. Local Linux Host Runner
# ============================================================================

def _collect_local_tree_pids(root_pid: int) -> list[int]:
    """Collect root_pid plus live descendant PIDs on Linux `/proc`."""
    pids = [root_pid]
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return pids

    ppid_map: dict[int, list[int]] = {}
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return pids

    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        stat_p = entry / "stat"
        try:
            txt = stat_p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        rp = txt.rfind(")")
        if rp < 0:
            continue
        rest = txt[rp + 1 :].split()
        if len(rest) >= 2 and rest[1].isdigit():
            ppid_map.setdefault(int(rest[1]), []).append(pid)

    queue = [root_pid]
    seen = {root_pid}
    while queue:
        cur = queue.pop(0)
        for child in ppid_map.get(cur, ()):
            if child not in seen:
                seen.add(child)
                pids.append(child)
                queue.append(child)
    return pids


def _sample_local_proc_tree(root_pid: int) -> tuple[ProcStatusSample, ProcIoSample]:
    """Read aggregated `/proc/<pid>/status` and `/proc/<pid>/io` for a process tree."""
    statuses: list[ProcStatusSample] = []
    tot_io = ProcIoSample()
    for pid in _collect_local_tree_pids(root_pid):
        st_p = Path(f"/proc/{pid}/status")
        if st_p.is_file():
            try:
                statuses.append(parse_proc_status(st_p.read_text(encoding="utf-8", errors="replace")))
            except OSError:
                pass
        io_p = Path(f"/proc/{pid}/io")
        if io_p.is_file():
            try:
                pio = parse_proc_io(io_p.read_text(encoding="utf-8", errors="replace"))
                tot_io.rchar += pio.rchar
                tot_io.wchar += pio.wchar
                tot_io.read_bytes += pio.read_bytes
                tot_io.write_bytes += pio.write_bytes
                tot_io.syscr += pio.syscr
                tot_io.syscw += pio.syscw
            except OSError:
                pass
    return merge_proc_status_tree(statuses), tot_io


def run_local_iteration(
    spec: WorkloadSpec,
    iteration: int,
    *,
    sample_interval_s: float = 0.1,
    tmp_dir: Optional[Path] = None,
    dmabuf_reclaim_wait_sec: float = 0.5,
    max_dmabuf_leak_mb: float = 0.0,
) -> IterationResult:
    """Execute one iteration locally on Linux (with graceful non-Linux fallback)."""
    meminfo_path = Path("/proc/meminfo")
    pre_mem = (
        parse_proc_meminfo(meminfo_path.read_text(encoding="utf-8", errors="replace"))
        if meminfo_path.is_file()
        else MemInfoSample()
    )
    pre_dmabuf = read_local_dmabuf_snapshot()
    pre_tmp = scan_local_tmp_inventory(tmp_dir) if tmp_dir is not None else {}
    cg_max_mb, _ = read_local_cgroup_limits()

    env = os.environ.copy()
    env.update({str(k): str(v) for k, v in spec.env.items()})

    use_shell = isinstance(spec.cmd, str)
    t0 = time.monotonic()
    timed_out = False
    peak_hwm_kb = 0
    peak_rss_kb = 0
    peak_swap_kb = 0
    peak_anon_kb = 0
    peak_file_kb = 0
    peak_threads = 0
    min_mem_avail_kb = pre_mem.mem_avail_kb
    max_io_read = 0
    max_io_write = 0
    sample_count = 0

    with tempfile.TemporaryFile(mode="w+b") as out_f, tempfile.TemporaryFile(mode="w+b") as err_f:
        proc = subprocess.Popen(
            spec.cmd,
            shell=use_shell,
            cwd=spec.cwd,
            env=env,
            stdout=out_f,
            stderr=err_f,
        )
        deadline = t0 + max(1.0, spec.timeout_sec)
        while True:
            rc = proc.poll()
            if os.name == "posix" and Path(f"/proc/{proc.pid}/status").is_file():
                st, pio = _sample_local_proc_tree(proc.pid)
                peak_hwm_kb = max(peak_hwm_kb, st.vm_hwm_kb, st.vm_rss_kb)
                peak_rss_kb = max(peak_rss_kb, st.vm_rss_kb)
                peak_swap_kb = max(peak_swap_kb, st.vm_swap_kb)
                peak_anon_kb = max(peak_anon_kb, st.rss_anon_kb)
                peak_file_kb = max(peak_file_kb, st.rss_file_kb)
                peak_threads = max(peak_threads, st.threads)
                max_io_read = max(max_io_read, pio.read_bytes)
                max_io_write = max(max_io_write, pio.write_bytes)
                sample_count += 1
            if meminfo_path.is_file():
                try:
                    mi = parse_proc_meminfo(meminfo_path.read_text(encoding="utf-8", errors="replace"))
                    if mi.mem_avail_kb > 0:
                        min_mem_avail_kb = (
                            mi.mem_avail_kb
                            if min_mem_avail_kb <= 0
                            else min(min_mem_avail_kb, mi.mem_avail_kb)
                        )
                except OSError:
                    pass
            if rc is not None:
                exit_code = int(rc)
                break
            if time.monotonic() >= deadline:
                timed_out = True
                proc.kill()
                try:
                    exit_code = int(proc.wait(timeout=5.0))
                except subprocess.TimeoutExpired:
                    exit_code = 124
                break
            time.sleep(max(0.02, sample_interval_s))

        wall_ms = (time.monotonic() - t0) * 1000.0
        out_f.seek(0)
        err_f.seek(0)
        stdout_txt = out_f.read().decode("utf-8", errors="replace")
        stderr_txt = err_f.read().decode("utf-8", errors="replace")

    # Deferred DMA-BUF reclaim settle window
    reclaim_t0 = time.monotonic()
    post_dmabuf = read_local_dmabuf_snapshot()
    if pre_dmabuf.observable and post_dmabuf.observable and dmabuf_reclaim_wait_sec > 0.0:
        allowed_bytes = int(max(0.0, max_dmabuf_leak_mb) * 1024.0 * 1024.0)
        settle_deadline = reclaim_t0 + dmabuf_reclaim_wait_sec
        while (post_dmabuf.total_bytes - pre_dmabuf.total_bytes) > allowed_bytes and time.monotonic() < settle_deadline:
            time.sleep(0.1)
            post_dmabuf = read_local_dmabuf_snapshot()
    reclaim_wait_ms = (time.monotonic() - reclaim_t0) * 1000.0

    post_mem = (
        parse_proc_meminfo(meminfo_path.read_text(encoding="utf-8", errors="replace"))
        if meminfo_path.is_file()
        else MemInfoSample()
    )
    _, cg_peak_mb = read_local_cgroup_limits()

    tmp_diff = (
        compute_tmp_diff(pre_tmp, scan_local_tmp_inventory(tmp_dir))
        if tmp_dir is not None
        else TmpDiff()
    )

    oom_detected, oom_reasons = detect_oom(exit_code, stdout_txt, stderr_txt)
    sys_swap_delta_kb = max(0, post_mem.swap_used_kb - pre_mem.swap_used_kb)
    dmabuf_obs = pre_dmabuf.observable and post_dmabuf.observable
    dmabuf_leak_mb = (
        _bytes_to_mb(post_dmabuf.total_bytes - pre_dmabuf.total_bytes)
        if dmabuf_obs
        else 0.0
    )

    leaked_map = dict(tmp_diff.added_files)
    for k, v in tmp_diff.grown_files.items():
        leaked_map[k] = leaked_map.get(k, 0) + v

    return IterationResult(
        iteration=iteration,
        exit_code=exit_code,
        wall_ms=round(wall_ms, 2),
        timed_out=timed_out,
        oom_detected=oom_detected,
        oom_reasons=oom_reasons,
        peak_vm_hwm_mb=_kb_to_mb(peak_hwm_kb),
        peak_vm_rss_mb=_kb_to_mb(peak_rss_kb),
        peak_vm_swap_mb=_kb_to_mb(peak_swap_kb),
        peak_rss_anon_mb=_kb_to_mb(peak_anon_kb),
        peak_rss_file_mb=_kb_to_mb(peak_file_kb),
        peak_threads=peak_threads,
        pre_mem_avail_mb=_kb_to_mb(pre_mem.mem_avail_kb),
        min_mem_avail_mb=_kb_to_mb(min_mem_avail_kb),
        post_mem_avail_mb=_kb_to_mb(post_mem.mem_avail_kb),
        system_swap_delta_mb=_kb_to_mb(sys_swap_delta_kb),
        pre_dmabuf_mb=_bytes_to_mb(pre_dmabuf.total_bytes) if dmabuf_obs else 0.0,
        post_dmabuf_mb=_bytes_to_mb(post_dmabuf.total_bytes) if dmabuf_obs else 0.0,
        dmabuf_leak_mb=dmabuf_leak_mb,
        dmabuf_pre_count=pre_dmabuf.buffer_count,
        dmabuf_post_count=post_dmabuf.buffer_count,
        dmabuf_source=post_dmabuf.source if dmabuf_obs else "unavailable",
        dmabuf_observable=dmabuf_obs,
        dmabuf_reclaim_wait_ms=round(reclaim_wait_ms, 2),
        tmp_dir=str(tmp_dir) if tmp_dir is not None else None,
        tmp_leak_bytes=tmp_diff.leak_bytes,
        tmp_leaked_files=leaked_map,
        io_read_mb=_bytes_to_mb(max_io_read),
        io_write_mb=_bytes_to_mb(max_io_write),
        sample_count=sample_count,
        cgroup_memory_max_mb=cg_max_mb,
        cgroup_peak_mb=cg_peak_mb,
        stdout_tail="\n".join(stdout_txt.strip().splitlines()[-6:]),
        stderr_tail="\n".join(stderr_txt.strip().splitlines()[-6:]),
    )


# ============================================================================
# 5. ADB Android Target Runner (Zero `adb kill-server`, Unrooted Android 14-17)
# ============================================================================

def find_adb(explicit: Optional[str]) -> str:
    """Locate adb executable without hardcoding host paths."""
    if explicit:
        return explicit
    for candidate in ("adb", "adb.exe"):
        found = shutil.which(candidate)
        if found:
            return found
    return "adb"


def build_adb_base_cmd(adb: str, serial: Optional[str]) -> list[str]:
    return [adb] + (["-s", serial] if serial else [])


def run_adb_script(
    adb: str,
    serial: Optional[str],
    script_body: str,
    timeout_sec: float = 600.0,
    cleanup_glob: Optional[str] = None,
) -> subprocess.CompletedProcess[str]:
    """Push a temporary POSIX sh script to Android, run it, and remove it cleanly."""
    base = build_adb_base_cmd(adb, serial)
    lf_body = script_body.replace("\r\n", "\n")
    if not lf_body.endswith("\n"):
        lf_body += "\n"
    nonce = f"{os.getpid()}_{int(time.time() * 1000) & 0xFFFFF}"
    remote_sh = f"/data/local/tmp/{HARNESS_TMP_PREFIX}s_{nonce}.sh"
    fd, local_sh = tempfile.mkstemp(prefix="q4mem_", suffix=".sh")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(lf_body.encode("utf-8"))
        subprocess.run(
            base + ["push", local_sh, remote_sh],
            text=True,
            capture_output=True,
            timeout=30.0,
            check=True,
        )
        try:
            return subprocess.run(
                base + ["shell", f"sh {remote_sh}; _rc=$?; rm -f {remote_sh}; exit $_rc"],
                text=True,
                capture_output=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            rm_targets = [shlex.quote(remote_sh)]
            if cleanup_glob:
                rm_targets.append(cleanup_glob)
            try:
                subprocess.run(
                    base + ["shell", f"rm -f {' '.join(rm_targets)}"],
                    text=True,
                    capture_output=True,
                    timeout=15.0,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                pass
            raise
    finally:
        try:
            os.unlink(local_sh)
        except OSError:
            pass


_ADB_REMOTE_HELPERS = r"""
emit_dmabuf() {
  if [ -d /sys/kernel/dmabuf/buffers ]; then
    if ! ls /sys/kernel/dmabuf/buffers >/dev/null 2>&1; then
      echo "DMABUF_SYSFS_UNREADABLE"
      return 0
    fi
    _cnt=0
    _unreadable=0
    for _d in /sys/kernel/dmabuf/buffers/*; do
      [ -d "$_d" ] || continue
      _ino="${_d##*/}"
      if [ ! -r "$_d/size" ]; then
        _unreadable=1
        continue
      fi
      _sz=$(cat "$_d/size" 2>/dev/null)
      if [ -z "$_sz" ]; then
        _unreadable=1
        continue
      fi
      _exp=$(cat "$_d/exporter_name" 2>/dev/null || echo unknown)
      echo "DMABUF_SYSFS_ENTRY $_ino $_sz $_exp"
      _cnt=$(( _cnt + 1 ))
    done
    if [ "$_cnt" -eq 0 ]; then
      if [ "$_unreadable" -ne 0 ]; then
        echo "DMABUF_SYSFS_UNREADABLE"
      else
        echo "DMABUF_SYSFS_EMPTY"
      fi
    fi
  elif [ -r /sys/kernel/dmabuf/buffers ]; then
    cat /sys/kernel/dmabuf/buffers 2>/dev/null || echo "DMABUF_SYSFS_UNREADABLE"
  elif [ -r /sys/kernel/debug/dma_buf/bufinfo ]; then
    cat /sys/kernel/debug/dma_buf/bufinfo 2>/dev/null || echo "DMABUF_SYSFS_UNREADABLE"
  fi
}

emit_dumpsys_sys() {
  dumpsys meminfo 2>/dev/null | grep -E "Total RAM:|Free RAM:|Used RAM:|Lost RAM:|DMA-BUF|ION:|ZRAM:" || true
}

emit_tmp_inv() {
  _dir="$1"
  [ -d "$_dir" ] || return 0
  if command -v stat >/dev/null 2>&1; then
    find "$_dir" -type f -exec stat -c '%s %n' {} + 2>/dev/null || \
      find "$_dir" -type f 2>/dev/null | while IFS= read -r _f; do
        _b="${_f##*/}"
        case "$_b" in
          _q4mem_*) continue ;;
        esac
        _sz=$(stat -c '%s' "$_f" 2>/dev/null || wc -c < "$_f" 2>/dev/null || echo 0)
        echo "$_sz $_f"
      done
  else
    find "$_dir" -type f 2>/dev/null | while IFS= read -r _f; do
      _b="${_f##*/}"
      case "$_b" in
        _q4mem_*) continue ;;
      esac
      _sz=$(wc -c < "$_f" 2>/dev/null || echo 0)
      echo "$_sz $_f"
    done
  fi
}

emit_proc_tree_tick() {
  _root="$1"
  _ts=$(date +%s%3N 2>/dev/null || echo 0)
  echo "===Q4MEM_TICK $_ts==="
  echo "---MEMINFO---"
  grep -E "^(MemTotal|MemFree|MemAvailable|SwapTotal|SwapFree|SwapCached|Dmabuf|ION|IonTotal|SUnreclaim):" /proc/meminfo 2>/dev/null || true
  if [ "$_root" -gt 0 ]; then
    _pids=$( (ps -A -o pid,ppid 2>/dev/null || ps -eo pid,ppid 2>/dev/null) | awk -v root="$_root" '
      $1 ~ /^[0-9]+$/ && $2 ~ /^[0-9]+$/ { pp[$1] = $2 }
      END {
        in_tree[root] = 1
        changed = 1
        while (changed) {
          changed = 0
          for (p in pp) {
            if (!(p in in_tree) && (pp[p] in in_tree)) {
              in_tree[p] = 1
              changed = 1
            }
          }
        }
        for (p in in_tree) printf "%s ", p
      }')
    [ -n "$_pids" ] || _pids="$_root"
    for _pid in $_pids; do
      if [ -r "/proc/$_pid/status" ]; then
        echo "---PROC_STATUS $_pid---"
        grep -E "^(VmHWM|VmRSS|VmSwap|RssAnon|RssFile|RssShmem|VmSize|Threads):" "/proc/$_pid/status" 2>/dev/null || true
      fi
      if [ -r "/proc/$_pid/io" ]; then
        echo "---PROC_IO $_pid---"
        cat "/proc/$_pid/io" 2>/dev/null || true
      fi
    done
  fi
  echo "===Q4MEM_ENDTICK==="
}
"""


def build_adb_iteration_script(
    cmd_str: str,
    *,
    sample_interval_s: float = 0.1,
    tmp_dir: str = "/data/local/tmp",
    dmabuf_reclaim_wait_sec: float = 3.0,
    env: Optional[dict[str, str]] = None,
    tag: Optional[str] = None,
) -> str:
    """Build self-cleaning Android Toybox POSIX `sh` script for one profiled run."""
    eff_tag = tag or f"{HARNESS_TMP_PREFIX}{os.getpid()}_{int(time.time() * 1000) & 0xFFFFF}"
    out_file = f"/data/local/tmp/{eff_tag}.out"
    err_file = f"/data/local/tmp/{eff_tag}.err"
    tel_file = f"/data/local/tmp/{eff_tag}.tel"
    meta_file = f"/data/local/tmp/{eff_tag}.meta"
    done_file = f"/data/local/tmp/{eff_tag}.done"

    env_exports = ""
    if env:
        lines = []
        for k, v in env.items():
            if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", str(k)):
                lines.append(f"export {k}={shlex.quote(str(v))}")
        if lines:
            env_exports = "\n".join(lines) + "\n"

    inner_cmd = (
        f"{env_exports}"
        f"_CT0=$(date +%s%N 2>/dev/null || echo 0)\n"
        f"(\n{cmd_str}\n) > {shlex.quote(out_file)} 2> {shlex.quote(err_file)}\n"
        f"_R=$?\n"
        f"_CT1=$(date +%s%N 2>/dev/null || echo 0)\n"
        f"echo \"CHILD_RC=$_R CHILD_T0=$_CT0 CHILD_T1=$_CT1\" > {shlex.quote(meta_file)}\n"
        f"touch {shlex.quote(done_file)}\n"
        f"exit $_R"
    )
    reclaim_steps = max(0, int(round(dmabuf_reclaim_wait_sec / 0.5)))

    return (
        _ADB_REMOTE_HELPERS
        + f"""
_OUT={shlex.quote(out_file)}
_ERR={shlex.quote(err_file)}
_TEL={shlex.quote(tel_file)}
_META={shlex.quote(meta_file)}
_DONE={shlex.quote(done_file)}
_TMPDIR={shlex.quote(tmp_dir)}
rm -f "$_OUT" "$_ERR" "$_TEL" "$_META" "$_DONE"

echo "===Q4MEM_PRE_MEMINFO==="
grep -E "^(MemTotal|MemFree|MemAvailable|SwapTotal|SwapFree|SwapCached|Dmabuf|ION|IonTotal|SUnreclaim):" /proc/meminfo 2>/dev/null || true
echo "===Q4MEM_PRE_DMABUF_SYSFS==="
emit_dmabuf
echo "===Q4MEM_PRE_DUMPSYS==="
emit_dumpsys_sys
echo "===Q4MEM_PRE_TMP==="
emit_tmp_inv "$_TMPDIR"

_T0=$(date +%s%N 2>/dev/null || echo 0)
sh -c {shlex.quote(inner_cmd)} &
_TPID=$!
: > "$_TEL"
while [ ! -f "$_DONE" ] && kill -0 "$_TPID" 2>/dev/null; do
  emit_proc_tree_tick "$_TPID" >> "$_TEL"
  sleep {max(0.05, sample_interval_s):.3f}
done
wait "$_TPID"
_RC=$?
_T1=$(date +%s%N 2>/dev/null || echo 0)

echo "===Q4MEM_META rc=${{_RC}} t0=${{_T0}} t1=${{_T1}}==="
cat "$_META" 2>/dev/null || true
echo "===Q4MEM_STDOUT_START==="
cat "$_OUT" 2>/dev/null || true
echo ""
echo "===Q4MEM_STDOUT_END==="
echo "===Q4MEM_STDERR_START==="
cat "$_ERR" 2>/dev/null || true
echo ""
echo "===Q4MEM_STDERR_END==="
echo "===Q4MEM_TICKS_START==="
cat "$_TEL" 2>/dev/null || true
echo "===Q4MEM_TICKS_END==="

rm -f "$_OUT" "$_ERR" "$_TEL" "$_META" "$_DONE"

_RI=0
while [ "$_RI" -lt {reclaim_steps} ]; do
  sleep 0.5
  _RI=$(( _RI + 1 ))
done

echo "===Q4MEM_POST_MEMINFO==="
grep -E "^(MemTotal|MemFree|MemAvailable|SwapTotal|SwapFree|SwapCached|Dmabuf|ION|IonTotal|SUnreclaim):" /proc/meminfo 2>/dev/null || true
echo "===Q4MEM_POST_DMABUF_SYSFS==="
emit_dmabuf
echo "===Q4MEM_POST_DUMPSYS==="
emit_dumpsys_sys
echo "===Q4MEM_POST_TMP==="
emit_tmp_inv "$_TMPDIR"
echo "===Q4MEM_DONE==="
"""
    )


def _extract_section(blob: str, start_marker: str, end_marker: str) -> str:
    idx = blob.find(start_marker)
    if idx < 0:
        return ""
    start = idx + len(start_marker)
    end = blob.find(end_marker, start)
    if end < 0:
        return blob[start:].strip("\r\n")
    return blob[start:end].strip("\r\n")


def parse_adb_iteration_output(
    raw_output: str,
    iteration: int,
    *,
    tmp_dir: str = "/data/local/tmp",
    fallback_wall_ms: float = 0.0,
    fallback_rc: int = 1,
    reclaim_wait_ms: float = 0.0,
) -> IterationResult:
    """Parse structured output emitted by `build_adb_iteration_script`."""
    text = raw_output.replace("\r\n", "\n")

    pre_mem_txt = _extract_section(text, "===Q4MEM_PRE_MEMINFO===", "===Q4MEM_PRE_DMABUF_SYSFS===")
    pre_dma_txt = _extract_section(text, "===Q4MEM_PRE_DMABUF_SYSFS===", "===Q4MEM_PRE_DUMPSYS===")
    pre_ds_txt = _extract_section(text, "===Q4MEM_PRE_DUMPSYS===", "===Q4MEM_PRE_TMP===")
    pre_tmp_txt = _extract_section(text, "===Q4MEM_PRE_TMP===", "===Q4MEM_META ")

    post_mem_txt = _extract_section(text, "===Q4MEM_POST_MEMINFO===", "===Q4MEM_POST_DMABUF_SYSFS===")
    post_dma_txt = _extract_section(text, "===Q4MEM_POST_DMABUF_SYSFS===", "===Q4MEM_POST_DUMPSYS===")
    post_ds_txt = _extract_section(text, "===Q4MEM_POST_DUMPSYS===", "===Q4MEM_POST_TMP===")
    post_tmp_txt = _extract_section(text, "===Q4MEM_POST_TMP===", "===Q4MEM_DONE===")

    stdout_txt = _extract_section(text, "===Q4MEM_STDOUT_START===", "===Q4MEM_STDOUT_END===")
    stderr_txt = _extract_section(text, "===Q4MEM_STDERR_START===", "===Q4MEM_STDERR_END===")
    ticks_txt = _extract_section(text, "===Q4MEM_TICKS_START===", "===Q4MEM_TICKS_END===")

    m_meta = re.search(r"===Q4MEM_META rc=(-?\d+) t0=([^\s=]+) t1=([^\s=]+)===", text)
    m_child = re.search(r"^CHILD_RC=(-?\d+)\s+CHILD_T0=([^\s]+)\s+CHILD_T1=([^\s]+)", text, re.MULTILINE)
    if m_child:
        exit_code = int(m_child.group(1))
        ct0_s, ct1_s = m_child.group(2), m_child.group(3)
        if ct0_s.isdigit() and ct1_s.isdigit() and int(ct0_s) > 0 and int(ct1_s) > int(ct0_s):
            wall_ms = (int(ct1_s) - int(ct0_s)) / 1_000_000.0
        elif m_meta and m_meta.group(2).isdigit() and m_meta.group(3).isdigit() and int(m_meta.group(3)) > int(m_meta.group(2)) > 0:
            wall_ms = (int(m_meta.group(3)) - int(m_meta.group(2))) / 1_000_000.0
        else:
            wall_ms = fallback_wall_ms
    elif m_meta:
        exit_code = int(m_meta.group(1))
        t0_s, t1_s = m_meta.group(2), m_meta.group(3)
        if t0_s.isdigit() and t1_s.isdigit():
            t0, t1 = int(t0_s), int(t1_s)
            wall_ms = (t1 - t0) / 1_000_000.0 if (t0 > 0 and t1 > t0) else fallback_wall_ms
        else:
            wall_ms = fallback_wall_ms
    else:
        exit_code = fallback_rc
        wall_ms = fallback_wall_ms

    pre_mem = parse_proc_meminfo(pre_mem_txt)
    post_mem = parse_proc_meminfo(post_mem_txt)
    pre_dmabuf = dmabuf_from_sources(pre_dma_txt, pre_ds_txt, pre_mem)
    post_dmabuf = dmabuf_from_sources(post_dma_txt, post_ds_txt, post_mem)
    pre_tmp = parse_tmp_inventory(pre_tmp_txt)
    post_tmp = parse_tmp_inventory(post_tmp_txt)
    tmp_diff = compute_tmp_diff(pre_tmp, post_tmp)

    peak_hwm_kb = 0
    peak_rss_kb = 0
    peak_swap_kb = 0
    peak_anon_kb = 0
    peak_file_kb = 0
    peak_threads = 0
    min_mem_avail_kb = pre_mem.mem_avail_kb
    max_io_read = 0
    max_io_write = 0
    sample_count = 0

    for tick_block in ticks_txt.split("===Q4MEM_TICK "):
        if "===Q4MEM_ENDTICK===" not in tick_block:
            continue
        body = tick_block.split("===Q4MEM_ENDTICK===", 1)[0]
        sample_count += 1
        sections = re.split(r"^---(MEMINFO|PROC_STATUS \d+|PROC_IO \d+)---\s*$", body, flags=re.MULTILINE)
        tick_statuses: list[ProcStatusSample] = []
        tick_io_read = 0
        tick_io_write = 0
        for idx in range(1, len(sections) - 1, 2):
            hdr = sections[idx]
            val = sections[idx + 1]
            if hdr == "MEMINFO":
                mi = parse_proc_meminfo(val)
                if mi.mem_avail_kb > 0:
                    min_mem_avail_kb = (
                        mi.mem_avail_kb
                        if min_mem_avail_kb <= 0
                        else min(min_mem_avail_kb, mi.mem_avail_kb)
                    )
            elif hdr.startswith("PROC_STATUS "):
                tick_statuses.append(parse_proc_status(val))
            elif hdr.startswith("PROC_IO "):
                pio = parse_proc_io(val)
                tick_io_read += pio.read_bytes
                tick_io_write += pio.write_bytes
        if tick_statuses:
            agg = merge_proc_status_tree(tick_statuses)
            peak_hwm_kb = max(peak_hwm_kb, agg.vm_hwm_kb, agg.vm_rss_kb)
            peak_rss_kb = max(peak_rss_kb, agg.vm_rss_kb)
            peak_swap_kb = max(peak_swap_kb, agg.vm_swap_kb)
            peak_anon_kb = max(peak_anon_kb, agg.rss_anon_kb)
            peak_file_kb = max(peak_file_kb, agg.rss_file_kb)
            peak_threads = max(peak_threads, agg.threads)
        max_io_read = max(max_io_read, tick_io_read)
        max_io_write = max(max_io_write, tick_io_write)

    if post_mem.mem_avail_kb > 0:
        min_mem_avail_kb = (
            post_mem.mem_avail_kb
            if min_mem_avail_kb <= 0
            else min(min_mem_avail_kb, post_mem.mem_avail_kb)
        )

    oom_detected, oom_reasons = detect_oom(exit_code, stdout_txt, stderr_txt)
    sys_swap_delta_kb = max(0, post_mem.swap_used_kb - pre_mem.swap_used_kb)
    dmabuf_obs = pre_dmabuf.observable and post_dmabuf.observable
    dmabuf_leak_mb = (
        _bytes_to_mb(post_dmabuf.total_bytes - pre_dmabuf.total_bytes)
        if dmabuf_obs
        else 0.0
    )

    leaked_map = dict(tmp_diff.added_files)
    for k, v in tmp_diff.grown_files.items():
        leaked_map[k] = leaked_map.get(k, 0) + v

    return IterationResult(
        iteration=iteration,
        exit_code=exit_code,
        wall_ms=round(wall_ms, 2),
        oom_detected=oom_detected,
        oom_reasons=oom_reasons,
        peak_vm_hwm_mb=_kb_to_mb(peak_hwm_kb),
        peak_vm_rss_mb=_kb_to_mb(peak_rss_kb),
        peak_vm_swap_mb=_kb_to_mb(peak_swap_kb),
        peak_rss_anon_mb=_kb_to_mb(peak_anon_kb),
        peak_rss_file_mb=_kb_to_mb(peak_file_kb),
        peak_threads=peak_threads,
        pre_mem_avail_mb=_kb_to_mb(pre_mem.mem_avail_kb),
        min_mem_avail_mb=_kb_to_mb(min_mem_avail_kb),
        post_mem_avail_mb=_kb_to_mb(post_mem.mem_avail_kb),
        system_swap_delta_mb=_kb_to_mb(sys_swap_delta_kb),
        pre_dmabuf_mb=_bytes_to_mb(pre_dmabuf.total_bytes) if dmabuf_obs else 0.0,
        post_dmabuf_mb=_bytes_to_mb(post_dmabuf.total_bytes) if dmabuf_obs else 0.0,
        dmabuf_leak_mb=dmabuf_leak_mb,
        dmabuf_pre_count=pre_dmabuf.buffer_count,
        dmabuf_post_count=post_dmabuf.buffer_count,
        dmabuf_source=post_dmabuf.source if dmabuf_obs else "unavailable",
        dmabuf_observable=dmabuf_obs,
        dmabuf_reclaim_wait_ms=round(reclaim_wait_ms, 2),
        tmp_dir=tmp_dir,
        tmp_leak_bytes=tmp_diff.leak_bytes,
        tmp_leaked_files=leaked_map,
        io_read_mb=_bytes_to_mb(max_io_read),
        io_write_mb=_bytes_to_mb(max_io_write),
        sample_count=sample_count,
        stdout_tail="\n".join(stdout_txt.strip().splitlines()[-6:]),
        stderr_tail="\n".join(stderr_txt.strip().splitlines()[-6:]),
    )


def run_adb_iteration(
    adb: str,
    serial: Optional[str],
    spec: WorkloadSpec,
    iteration: int,
    *,
    sample_interval_s: float = 0.1,
    tmp_dir: str = "/data/local/tmp",
    dmabuf_reclaim_wait_sec: float = 3.0,
) -> IterationResult:
    """Execute one iteration on an ADB Android target."""
    cmd_str = spec.cmd if isinstance(spec.cmd, str) else " ".join(shlex.quote(str(x)) for x in spec.cmd)
    run_tag = f"{HARNESS_TMP_PREFIX}{os.getpid()}_{int(time.time() * 1000) & 0xFFFFF}_{iteration}"
    script = build_adb_iteration_script(
        cmd_str,
        sample_interval_s=sample_interval_s,
        tmp_dir=tmp_dir,
        dmabuf_reclaim_wait_sec=dmabuf_reclaim_wait_sec,
        env=spec.env,
        tag=run_tag,
    )
    t0 = time.monotonic()
    try:
        cp = run_adb_script(
            adb,
            serial,
            script,
            timeout_sec=spec.timeout_sec + dmabuf_reclaim_wait_sec + 30.0,
            cleanup_glob=f"/data/local/tmp/{run_tag}.*",
        )
        wall_ms = (time.monotonic() - t0) * 1000.0
        return parse_adb_iteration_output(
            cp.stdout,
            iteration,
            tmp_dir=tmp_dir,
            fallback_wall_ms=wall_ms,
            fallback_rc=cp.returncode if cp.returncode != 0 else 1,
            reclaim_wait_ms=dmabuf_reclaim_wait_sec * 1000.0,
        )
    except subprocess.TimeoutExpired:
        wall_ms = (time.monotonic() - t0) * 1000.0
        return IterationResult(
            iteration=iteration,
            exit_code=124,
            wall_ms=round(wall_ms, 2),
            timed_out=True,
            tmp_dir=tmp_dir,
            stderr_tail=f"ADB execution timed out after {spec.timeout_sec:.0f}s",
        )


def probe_adb_device_metadata(adb: str, serial: Optional[str]) -> dict[str, Any]:
    """Collect sanitized Android device metadata (never stores raw serial in reports)."""
    base = build_adb_base_cmd(adb, serial)
    cmd = (
        "echo MODEL=$(getprop ro.product.model 2>/dev/null); "
        "echo RELEASE=$(getprop ro.build.version.release 2>/dev/null); "
        "echo SOC=$(getprop ro.soc.model 2>/dev/null); "
        "echo ABI=$(getprop ro.product.cpu.abi 2>/dev/null); "
        "grep -E '^MemTotal:' /proc/meminfo 2>/dev/null || true"
    )
    meta: dict[str, Any] = {"mode": "adb"}
    try:
        cp = subprocess.run(base + ["shell", cmd], text=True, capture_output=True, timeout=15.0, check=False)
        for line in (cp.stdout or "").splitlines():
            if line.startswith("MODEL="):
                meta["device_model"] = line.split("=", 1)[1].strip()
            elif line.startswith("RELEASE="):
                meta["os_info"] = f"Android {line.split('=', 1)[1].strip()}"
            elif line.startswith("SOC="):
                soc = line.split("=", 1)[1].strip()
                if soc:
                    meta["soc_model"] = soc
            elif line.startswith("ABI="):
                meta["abi"] = line.split("=", 1)[1].strip()
            elif line.startswith("MemTotal:"):
                mi = parse_proc_meminfo(line)
                if mi.mem_total_kb > 0:
                    meta["mem_total_mb"] = _kb_to_mb(mi.mem_total_kb)
    except (OSError, subprocess.SubprocessError):
        pass
    return meta


# ============================================================================
# 6. Five-Pillar Modality Presets & Suite Loader
# ============================================================================

def build_modality_presets(
    *,
    bin_dir: str,
    model_dir: str,
    assets_dir: str,
    out_dir: str,
    ram_profile: str = "8gb",
    adb_target: bool = False,
) -> dict[str, list[WorkloadSpec]]:
    """Construct clean, parameterized 5-pillar Harmony CLI workload specs."""
    ram_budget_mb = 4096 if ram_profile == "8gb" else (7200 if ram_profile == "12gb" else 10240)
    dit_cache_mb = 256 if ram_profile == "8gb" else (1024 if ram_profile == "12gb" else 2048)

    env: dict[str, str] = {}
    if adb_target:
        env = {
            "LD_LIBRARY_PATH": f"/vendor/lib64:{bin_dir}",
            "ADSP_LIBRARY_PATH": f"{bin_dir};/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/dsp",
            "CDSP_LIBRARY_PATH": f"{bin_dir};/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp",
        }

    q4_npu = f"{bin_dir}/q4-npu"
    q4_img = f"{bin_dir}/q4-img"
    q4_audio = f"{bin_dir}/q4-audio"
    q4_ocr = f"{bin_dir}/q4-ocr"
    q4_av = f"{bin_dir}/q4-av-video"

    return {
        "llm": [
            WorkloadSpec(
                label="llm_qwen4_decode",
                modality="llm",
                cmd=(
                    f"{shlex.quote(q4_npu)} "
                    f"--model {shlex.quote(model_dir + '/qwen4.q4rm')} "
                    f"--engram {shlex.quote(model_dir + '/engram.q4e2')} "
                    f"--tokenizer {shlex.quote(model_dir + '/tokenizer.q4t')} "
                    f"--ram-budget-mb {ram_budget_mb} "
                    f"--prompt 'Summarize the water cycle in two concise sentences.' "
                    f"--temp 0 --think off"
                ),
                env=dict(env),
            ),
        ],
        "image": [
            WorkloadSpec(
                label="image_flux2_512",
                modality="image",
                cmd=(
                    f"{shlex.quote(q4_img)} "
                    f"--dit {shlex.quote(model_dir + '/flux2_dit.q4img')} "
                    f"--te {shlex.quote(model_dir + '/flux2_te.q4img')} "
                    f"--vae {shlex.quote(model_dir + '/flux2_vae.q4img')} "
                    f"--tokenizer {shlex.quote(model_dir + '/flux2_tokenizer.json')} "
                    f"--width 512 --height 512 --steps 4 --seed 42 "
                    f"--dit-cache-mb {dit_cache_mb} "
                    f"--prompt 'A sunlit ceramic coffee cup on a wooden desk' "
                    f"--out {shlex.quote(out_dir + '/flux2_scorecard.png')} "
                    f"&& rm -f {shlex.quote(out_dir + '/flux2_scorecard.png')}"
                ),
                env=dict(env),
            ),
        ],
        "voice": [
            WorkloadSpec(
                label="voice_cohere_asr",
                modality="voice",
                cmd=(
                    f"{shlex.quote(q4_audio)} "
                    f"--asr {shlex.quote(model_dir + '/cohere_transcribe_2.q4aud')} "
                    f"--wav {shlex.quote(assets_dir + '/sample_bilingual.wav')} "
                    f"--lang auto --threads 6"
                ),
                env=dict(env),
            ),
            WorkloadSpec(
                label="voice_supertonic3_tts",
                modality="voice",
                cmd=(
                    f"{shlex.quote(q4_audio)} "
                    f"--tts {shlex.quote(model_dir + '/supertonic3.q4aud')} "
                    f"--text 'Harmony offline speech synthesis test.' "
                    f"--tts-lang en --tts-speed 1.0 "
                    f"--out-wav {shlex.quote(out_dir + '/st3_scorecard.wav')} "
                    f"--threads 6 "
                    f"&& rm -f {shlex.quote(out_dir + '/st3_scorecard.wav')}"
                ),
                env=dict(env),
            ),
        ],
        "ocr": [
            WorkloadSpec(
                label="ocr_nuqta_waraqa",
                modality="ocr",
                cmd=(
                    f"{shlex.quote(q4_ocr)} "
                    f"--model {shlex.quote(model_dir + '/nuqta_0.8b.q4vlocr')} "
                    f"--image {shlex.quote(assets_dir + '/sample_page.png')} "
                    f"--threads 4 --json"
                ),
                env=dict(env),
            ),
        ],
        "av_video": [
            WorkloadSpec(
                label="av_video_2spk",
                modality="av_video",
                cmd=(
                    f"{shlex.quote(q4_av)} "
                    f"--wav {shlex.quote(assets_dir + '/bilingual_2spk.wav')} "
                    f"--ced {shlex.quote(model_dir + '/ced_tiny.q4aud')} "
                    f"--campp {shlex.quote(model_dir + '/campp.q4aud')} "
                    f"--max-speakers 4 --threads 4 "
                    f"--json {shlex.quote(out_dir + '/av_timeline.json')} "
                    f"&& rm -f {shlex.quote(out_dir + '/av_timeline.json')}"
                ),
                env=dict(env),
            ),
        ],
    }


def load_suite_json(path: Path) -> list[WorkloadSpec]:
    """Load custom workload suite definition from JSON file."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw.get("workloads", raw) if isinstance(raw, dict) else raw
    if not isinstance(items, list) or not items:
        raise ValueError(f"Suite JSON {path} must contain a non-empty 'workloads' list")
    specs: list[WorkloadSpec] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict) or "cmd" not in item:
            raise ValueError(f"Workload #{idx} in {path} missing required 'cmd' field")
        mod = str(item.get("modality", "custom")).lower()
        if mod not in VALID_MODALITIES:
            raise ValueError(f"Workload #{idx} has invalid modality {mod!r} (valid: {VALID_MODALITIES})")
        specs.append(
            WorkloadSpec(
                label=str(item.get("label") or f"{mod}_{idx}"),
                modality=mod,
                cmd=item["cmd"],
                max_hwm_mb=float(item["max_hwm_mb"]) if item.get("max_hwm_mb") is not None else None,
                max_rss_mb=float(item["max_rss_mb"]) if item.get("max_rss_mb") is not None else None,
                cwd=str(item["cwd"]) if item.get("cwd") else None,
                env={str(k): str(v) for k, v in (item.get("env") or {}).items()},
                timeout_sec=float(item.get("timeout_sec", 600.0)),
            )
        )
    return specs


def reevaluate_scorecard_json(path: Path, policy: PolicyThresholds) -> dict[str, Any]:
    """Re-evaluate an existing scorecard JSON offline under updated thresholds."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    rebuilt: list[WorkloadReport] = []
    for w in raw.get("workloads", []):
        spec = WorkloadSpec(
            label=str(w["label"]),
            modality=str(w["modality"]),
            cmd=str(w.get("cmd_display", "")),
        )
        iters: list[IterationResult] = []
        for it_d in w.get("iterations", []):
            valid_fields = {f.name for f in dataclasses.fields(IterationResult)}
            filtered = {k: v for k, v in it_d.items() if k in valid_fields}
            iters.append(IterationResult(**filtered))
        rebuilt.append(evaluate_workload(spec, iters, policy))
    return build_scorecard(rebuilt, policy, raw.get("target", {"mode": "offline"}))


# ============================================================================
# 7. Built-In Self-Test (--selftest)
# ============================================================================

def run_selftest() -> int:
    """Execute self-contained parser, leak-detector, and scorecard assertions."""
    checks = 0

    def expect(cond: bool, msg: str) -> None:
        nonlocal checks
        if not cond:
            raise AssertionError(f"profile_harmony_mem selftest failed: {msg}")
        checks += 1

    # 1. /proc/<pid>/status parser
    st = parse_proc_status("VmHWM:\t 102400 kB\nVmRSS:\t 81920 kB\nVmSwap:\t 0 kB\nThreads:\t 8\n")
    expect(st.vm_hwm_kb == 102400 and st.vm_rss_kb == 81920 and st.vm_swap_kb == 0 and st.threads == 8, "proc status")

    # 2. DMA-BUF sysfs & dumpsys meminfo parsers
    dma = parse_dmabuf_buffers(
        "DMABUF_SYSFS_ENTRY 101 1048576 qcom,system\nDMABUF_SYSFS_ENTRY 102 2097152 qcom,system\n"
    )
    expect(dma.observable and dma.total_bytes == 3145728 and dma.buffer_count == 2, "dmabuf sysfs")

    ds = parse_dumpsys_meminfo(
        "Total RAM: 8,192,000K\nFree RAM: 2,500,000K\nDMA-BUF: 131,072K\nZRAM: 0K physical used for 0K in swap\n"
    )
    expect(ds.total_ram_kb == 8192000 and ds.dmabuf_kb == 131072, "dumpsys meminfo")

    # 3. Per-file tmp leak detection (deletion elsewhere must NOT mask a new leaked file)
    diff = compute_tmp_diff(
        {"/data/local/tmp/old.bin": 4096},
        {"/data/local/tmp/leaked.q4ks": 1024},
    )
    expect(diff.leak_bytes == 1024 and diff.reclaimed_bytes == 4096, "tmp per-file leak diff")

    # 4. Pass vs Fail scorecard gate
    pol = PolicyThresholds(
        repeat=2,
        forbid_nonzero=True,
        forbid_oom=True,
        max_swap_mb=0.0,
        max_dmabuf_leak_mb=0.0,
        max_tmp_leak_bytes=0,
        ram_profile="8gb",
    )
    spec = WorkloadSpec(label="llm_smoke", modality="llm", cmd="q4-npu --bench")
    clean_iters = [
        IterationResult(
            iteration=i,
            exit_code=0,
            wall_ms=1000.0,
            peak_vm_hwm_mb=3200.0,
            peak_vm_rss_mb=3100.0,
            peak_vm_swap_mb=0.0,
            pre_dmabuf_mb=64.0,
            post_dmabuf_mb=64.0,
            dmabuf_leak_mb=0.0,
            dmabuf_source="dumpsys_meminfo_dmabuf",
            dmabuf_observable=True,
            tmp_leak_bytes=0,
        )
        for i in (1, 2)
    ]
    wr_pass = evaluate_workload(spec, clean_iters, pol)
    expect(wr_pass.passed and not wr_pass.violations, "clean 8GB pass")

    leaky_iter = dataclasses.replace(clean_iters[1], post_dmabuf_mb=80.0, dmabuf_leak_mb=16.0)
    wr_fail = evaluate_workload(spec, [clean_iters[0], leaky_iter], pol)
    expect(not wr_fail.passed and any("DMA-BUF" in v for v in wr_fail.violations), "DMA-BUF leak caught")

    sc = build_scorecard([wr_pass], pol, {"mode": "selftest"})
    md = render_markdown_scorecard(sc)
    expect("PASS" in md and "llm_smoke" in md, "markdown render")

    print(f"profile_harmony_mem SELFTEST PASS: {checks}/{checks} checks passed.")
    return 0


# ============================================================================
# 8. CLI Entrypoint
# ============================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Clean-room Harmony hard-cap zero-swap memory & DMA-BUF leak scorecard profiler.",
    )
    ap.add_argument("--selftest", action="store_true", help="Run built-in unit self-test and exit")
    ap.add_argument("--adb-serial", default=None, help="ADB Android device serial (enables ADB target mode)")
    ap.add_argument("--adb", default=None, help="Path to adb / adb.exe binary (default: auto from PATH)")
    ap.add_argument(
        "--target",
        choices=("auto", "local", "adb"),
        default="auto",
        help="Execution target (auto -> adb when --adb-serial is set, else local Linux)",
    )
    ap.add_argument("--cmd", default=None, help="Single shell command to profile")
    ap.add_argument(
        "--modality",
        choices=VALID_MODALITIES,
        default="custom",
        help="Modality bucket for --cmd (selects hard RAM cap from profile)",
    )
    ap.add_argument("--label", default=None, help="Display label for --cmd workload")
    ap.add_argument("--suite-json", default=None, help="Path to JSON file listing workloads to profile")
    ap.add_argument(
        "--preset",
        choices=("all", "llm", "image", "voice", "ocr", "av_video"),
        default=None,
        help="Built-in 5-pillar Harmony CLI workload preset(s)",
    )
    ap.add_argument("--emit-preset-json", default=None, help="Write preset suite template JSON and exit")
    ap.add_argument("--bin-dir", default="/data/local/tmp/q4", help="Harmony CLI binary directory for presets")
    ap.add_argument("--model-dir", default="/data/local/tmp/q4/models", help="Model pack directory for presets")
    ap.add_argument("--assets-dir", default="/data/local/tmp/q4/assets", help="Test media assets dir for presets")
    ap.add_argument("--out-dir", default="/data/local/tmp/q4/out", help="Ephemeral output dir for presets")
    ap.add_argument("--from-json", default=None, help="Re-evaluate an existing scorecard JSON offline")

    # Core Track 4.2-9D gating flags
    ap.add_argument("--repeat", type=int, default=2, help="Repeat iterations per workload (default: 2)")
    ap.add_argument(
        "--forbid-nonzero",
        dest="forbid_nonzero",
        action="store_true",
        default=True,
        help="Fail scorecard on any non-zero exit code (default: enabled)",
    )
    ap.add_argument(
        "--allow-nonzero",
        dest="forbid_nonzero",
        action="store_false",
        help="Allow non-zero exit codes (negative testing only)",
    )
    ap.add_argument(
        "--forbid-oom",
        dest="forbid_oom",
        action="store_true",
        default=True,
        help="Fail scorecard on any OOM / lmkd kill (default: enabled)",
    )
    ap.add_argument(
        "--allow-oom",
        dest="forbid_oom",
        action="store_false",
        help="Allow OOM markers (negative testing only)",
    )
    ap.add_argument(
        "--max-swap-mb",
        type=float,
        default=0.0,
        help="Maximum allowed target process-tree VmSwap/SwapPSS in MiB (default: 0; <0 disables)",
    )
    ap.add_argument(
        "--max-system-swap-mb",
        type=float,
        default=None,
        help="Optional cap on global /proc/meminfo SwapFree delta in MiB (default: informational only)",
    )
    ap.add_argument(
        "--forbid-system-swap",
        action="store_true",
        help="Alias for --max-system-swap-mb 0 (gate on global Android/Linux swap growth)",
    )
    ap.add_argument(
        "--max-dmabuf-leak-mb",
        type=float,
        default=0.0,
        help="Maximum allowed DMA-BUF leak/drift in MiB (default: 0; <0 disables)",
    )
    ap.add_argument(
        "--max-tmp-leak-bytes",
        type=int,
        default=0,
        help="Maximum allowed residual bytes in tmp-dir (default: 0; <0 disables)",
    )
    ap.add_argument(
        "--require-dmabuf-source",
        action="store_true",
        help="Fail closed if DMA-BUF counters are unavailable on the target",
    )

    # Hard RAM cap controls
    ap.add_argument(
        "--ram-profile",
        choices=("8gb", "12gb", "16gb"),
        default="8gb",
        help="Target mobile RAM cap profile (default: 8gb)",
    )
    ap.add_argument(
        "--ram-cap-gb",
        type=float,
        default=None,
        help="Optional explicit device RAM cap in GB (e.g. 8, 12, 16)",
    )
    ap.add_argument("--max-hwm-mb", type=float, default=None, help="Override hard VmHWM cap (MiB)")
    ap.add_argument("--max-rss-mb", type=float, default=None, help="Optional explicit peak VmRSS cap (MiB)")
    ap.add_argument("--min-mem-avail-mb", type=float, default=None, help="Optional MemAvailable floor (MiB)")

    # Sampling & runtime controls
    ap.add_argument("--sample-ms", type=int, default=100, help="ProcFS sampling interval in ms (default: 100)")
    ap.add_argument("--timeout-sec", type=float, default=600.0, help="Per-iteration timeout in seconds (default: 600)")
    ap.add_argument(
        "--dmabuf-reclaim-wait-sec",
        type=float,
        default=None,
        help="Post-exit deferred dma_buf reclaim wait seconds (def: 3.0 ADB, 0.5 local)",
    )
    ap.add_argument(
        "--tmp-dir",
        default=None,
        help="Directory monitored for residual file byte leaks (def: /data/local/tmp on ADB)",
    )
    ap.add_argument("--cooldown-sec", type=float, default=0.5, help="Pause between repeat iterations (default: 0.5)")
    ap.add_argument("--json-out", default=None, help="Write machine-readable JSON scorecard to path")
    ap.add_argument("--md-out", default=None, help="Write Markdown scorecard to path")
    ap.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Optional direct command argv after '--' (alternative to --cmd)",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.selftest:
        return run_selftest()

    if args.repeat < 1:
        print("[profile_harmony_mem] ERROR: --repeat must be >= 1", file=sys.stderr)
        return 2

    policy = PolicyThresholds(
        repeat=args.repeat,
        forbid_nonzero=args.forbid_nonzero,
        forbid_oom=args.forbid_oom,
        max_swap_mb=args.max_swap_mb,
        max_dmabuf_leak_mb=args.max_dmabuf_leak_mb,
        max_tmp_leak_bytes=args.max_tmp_leak_bytes,
        ram_profile=args.ram_profile,
        ram_cap_gb=args.ram_cap_gb,
        max_hwm_mb=args.max_hwm_mb,
        max_rss_mb=args.max_rss_mb,
        min_mem_avail_mb=args.min_mem_avail_mb,
        require_dmabuf_source=args.require_dmabuf_source,
        max_system_swap_mb=(0.0 if args.forbid_system_swap else args.max_system_swap_mb),
    )

    use_adb = (args.target == "adb") or (args.target == "auto" and bool(args.adb_serial))

    if args.emit_preset_json:
        presets = build_modality_presets(
            bin_dir=args.bin_dir,
            model_dir=args.model_dir,
            assets_dir=args.assets_dir,
            out_dir=args.out_dir,
            ram_profile=args.ram_profile,
            adb_target=use_adb,
        )
        all_specs = [s for mod in ("llm", "image", "voice", "ocr", "av_video") for s in presets[mod]]
        out_p = Path(args.emit_preset_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"workloads": [dataclasses.asdict(s) for s in all_specs]}
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"Wrote 5-pillar preset template ({len(all_specs)} workloads) to {out_p}")
        return 0

    if args.from_json:
        scorecard = reevaluate_scorecard_json(Path(args.from_json), policy)
    else:
        workloads: list[WorkloadSpec] = []
        if args.suite_json:
            workloads.extend(load_suite_json(Path(args.suite_json)))
        if args.preset:
            presets = build_modality_presets(
                bin_dir=args.bin_dir,
                model_dir=args.model_dir,
                assets_dir=args.assets_dir,
                out_dir=args.out_dir,
                ram_profile=args.ram_profile,
                adb_target=use_adb,
            )
            if args.preset == "all":
                for mod in ("llm", "image", "voice", "ocr", "av_video"):
                    workloads.extend(presets[mod])
            else:
                workloads.extend(presets[args.preset])
        if args.cmd:
            workloads.append(
                WorkloadSpec(
                    label=args.label or f"{args.modality}_cmd",
                    modality=args.modality,
                    cmd=args.cmd,
                    max_hwm_mb=args.max_hwm_mb,
                    max_rss_mb=args.max_rss_mb,
                    timeout_sec=args.timeout_sec,
                )
            )
        if args.command:
            rem = list(args.command)
            if rem and rem[0] == "--":
                rem = rem[1:]
            if rem:
                workloads.append(
                    WorkloadSpec(
                        label=args.label or f"{args.modality}_{Path(rem[0]).name}",
                        modality=args.modality,
                        cmd=rem,
                        max_hwm_mb=args.max_hwm_mb,
                        max_rss_mb=args.max_rss_mb,
                        timeout_sec=args.timeout_sec,
                    )
                )

        if not workloads:
            print(
                "[profile_harmony_mem] ERROR: specify --cmd, --suite-json, --preset, --from-json, or --selftest",
                file=sys.stderr,
            )
            return 2

        sample_interval_s = max(0.02, args.sample_ms / 1000.0)
        reclaim_wait = (
            args.dmabuf_reclaim_wait_sec
            if args.dmabuf_reclaim_wait_sec is not None
            else (3.0 if use_adb else 0.5)
        )

        if use_adb:
            adb = find_adb(args.adb)
            target_info = probe_adb_device_metadata(adb, args.adb_serial)
            adb_tmp_dir = args.tmp_dir or "/data/local/tmp"
            reports: list[WorkloadReport] = []
            for spec in workloads:
                iters: list[IterationResult] = []
                for rep_idx in range(1, args.repeat + 1):
                    if rep_idx > 1 and args.cooldown_sec > 0.0:
                        time.sleep(args.cooldown_sec)
                    iters.append(
                        run_adb_iteration(
                            adb,
                            args.adb_serial,
                            spec,
                            rep_idx,
                            sample_interval_s=sample_interval_s,
                            tmp_dir=adb_tmp_dir,
                            dmabuf_reclaim_wait_sec=reclaim_wait,
                        )
                    )
                reports.append(evaluate_workload(spec, iters, policy))
        else:
            target_info = {
                "mode": "local",
                "os_info": f"{sys.platform}",
            }
            local_tmp = Path(args.tmp_dir) if args.tmp_dir else None
            reports = []
            for spec in workloads:
                iters = []
                for rep_idx in range(1, args.repeat + 1):
                    if rep_idx > 1 and args.cooldown_sec > 0.0:
                        time.sleep(args.cooldown_sec)
                    iters.append(
                        run_local_iteration(
                            spec,
                            rep_idx,
                            sample_interval_s=sample_interval_s,
                            tmp_dir=local_tmp,
                            dmabuf_reclaim_wait_sec=reclaim_wait,
                            max_dmabuf_leak_mb=args.max_dmabuf_leak_mb,
                        )
                    )
                reports.append(evaluate_workload(spec, iters, policy))

        scorecard = build_scorecard(reports, policy, target_info)

    md = render_markdown_scorecard(scorecard)
    print(md)
    if args.json_out:
        jp = Path(args.json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(scorecard, indent=2) + "\n", encoding="utf-8", newline="\n")
    if args.md_out:
        mp = Path(args.md_out)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(md, encoding="utf-8", newline="\n")

    return 0 if scorecard["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
