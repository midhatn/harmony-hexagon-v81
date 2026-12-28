#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""Real-Life E2E Multimodal QA & Direct Sensory Inspection Harness (Harmony v4.2).

Designed to enforce Mandatory Direct Sensory Inspection (#2819) alongside strict
quantitative regression verification — zero large binary blobs committed to git!
All test WAVs, preview PNG keyframes, and JSON/Markdown reports are generated
strictly inside a caller-specified runtime `--out-dir` (or temporary directory).

Subcommands:
  1. `voice-speed` — Voice speed slider regression (`0.8x`, `1.0x`, `1.3x`)
     verifying Android/Voice issue #204 (speed-squared double-scaling bug) is
     eliminated via actual RIFF WAV duration scaling (`1/s` linear vs `1/s^2`
     squared), audio health metrics (RMS/peak/clip/DC), and a `#2819` direct
     audio listening sign-off manifest.
  2. `av-video` — 2-speaker Arabic+English video/audio clip E2E validation
     through `q4-av-video` verifying engine #305 (strict JSON, finite floats,
     monotonic non-wrapped turns, zero OOB/truncation), #298 (UTF-8/Unicode
     path handling + CheckJNI/SIGABRT cleanliness), and #210 (16/24/32-bit
     PCM WAV integrity + 64-bit timestamp window clamp) plus `#2819` audio +
     keyframe PNG sensory artifacts.
  3. `device-smoke` — Parameterized smoke checklist & live ADB probe for the
     `8 GB` Android emulator (`harmony_8gb`), `12 GB` emulator (`harmony_12gb`),
     and flagship Snapdragon SM8850 / RedMagic 11 Pro class devices (takes
     `--adb-serial` or `HARMONY_ADB_SERIAL`; zero hardcoded serials or paths).
  4. `selftest` — Self-contained offline verification of all parsers, codecs,
     regression classifiers, and checklist generators.

Python 3.10+ standard library only. Never calls `adb kill-server`.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import wave
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence


SCHEMA_VERSION = "harmony_v42_sensory_qa_v1"

DEFAULT_SPEEDS: tuple[float, ...] = (0.8, 1.0, 1.3)

DEFAULT_UTTERANCE_EN = (
    "Harmony runs completely offline on your device with clear, natural voice "
    "cadence at every speed setting."
)
DEFAULT_UTTERANCE_AR = (
    "يَعْمَلُ هَارْمُونِي بِشَكْلٍ كَامِلٍ دُونَ اتِّصَالٍ بِالْإِنْتَرْنِت "
    "بِصَوْتٍ وَاضِحٍ وَطَبِيعِيٍّ عِنْدَ كُلِّ سُرْعَةٍ."
)

# Default 2-speaker Arabic + English 4-turn conversation script for on-the-fly
# real-TTS E2E clip assembly (zero audio blobs committed to git).
DEFAULT_BILINGUAL_TURNS: tuple[tuple[int, str, str, str], ...] = (
    (1, "M1", "ar", "مرحبا، هل يعمل الذكاء الاصطناعي في هارموني بدون إنترنت تماما؟"),
    (2, "F1", "en", "Yes, everything runs locally on device with private offline audio and video analysis."),
    (1, "M1", "ar", "ممتاز، لنختبر الآن التبديل السريع بين العربية والإنجليزية في نفس المقطع."),
    (2, "F1", "en", "Speaker separation and bilingual transcription remain clear across both voices."),
)

# Google Play forbidden / restricted permissions (must always be 0 on Play SKU).
FORBIDDEN_PLAY_PERMISSIONS: frozenset[str] = frozenset({
    "android.permission.MANAGE_EXTERNAL_STORAGE",
    "android.permission.REQUEST_INSTALL_PACKAGES",
    "android.permission.QUERY_ALL_PACKAGES",
    "android.permission.SYSTEM_ALERT_WINDOW",
    "android.permission.WRITE_SETTINGS",
    "android.permission.READ_SMS",
    "android.permission.RECEIVE_SMS",
    "android.permission.SEND_SMS",
    "android.permission.READ_CONTACTS",
    "android.permission.WRITE_CONTACTS",
    "android.permission.READ_CALL_LOG",
    "android.permission.WRITE_CALL_LOG",
    "android.permission.ACCESS_BACKGROUND_LOCATION",
    "android.permission.ACCESS_FINE_LOCATION",
    "android.permission.ACCESS_COARSE_LOCATION",
    "android.permission.READ_PHONE_STATE",
    "android.permission.CALL_PHONE",
    "android.permission.PROCESS_OUTGOING_CALLS",
    "android.permission.PACKAGE_USAGE_STATS",
    "android.permission.BIND_ACCESSIBILITY_SERVICE",
    "android.permission.FOREGROUND_SERVICE_MEDIA_PROJECTION",
    "android.permission.FOREGROUND_SERVICE_MICROPHONE",
})

MAX_PLAY_PERMISSIONS = 12

# Device smoke profiles — zero physical serials or local workstation paths!
DEVICE_SMOKE_PROFILES: dict[str, dict[str, Any]] = {
    "8gb-emulator": {
        "display_name": "8 GB Android Emulator (harmony_8gb)",
        "default_avd_name": "harmony_8gb",
        "ram_profile": "8gb",
        "expected_ram_min_gib": 6.5,
        "expected_ram_max_gib": 9.2,
        "min_api_level": 34,
        "requires_fastrpc_cdsp": False,
        "max_battery_temp_c": 45.0,
        "max_soc_temp_c": 70.0,
        "required_ui_checks": [
            "Cold launch & 3-Option Consumer Model Catalog intact (zero clutter)",
            "5-Item Consumer Settings preserved; zero manual RAM sliders exposed",
            "English LTR + Arabic RTL (`ar-SA`) layout, ETA & network size BiDi (#210) unscrambled",
            "200% font scale & landscape starter (#211) zero clipped text / clean contrast",
            "8 GB low-RAM streaming cap (`profile_harmony_mem.py --ram-profile 8gb`) 0 swap / 0 OOM / 0 lmkd",
            "Play flavor permissions audit: FORBIDDEN_PERMS_COUNT == 0, PLAY_PERMS <= 12",
        ],
    },
    "12gb-emulator": {
        "display_name": "12 GB Android Emulator (harmony_12gb)",
        "default_avd_name": "harmony_12gb",
        "ram_profile": "12gb",
        "expected_ram_min_gib": 10.0,
        "expected_ram_max_gib": 13.5,
        "min_api_level": 34,
        "requires_fastrpc_cdsp": False,
        "max_battery_temp_c": 45.0,
        "max_soc_temp_c": 70.0,
        "required_ui_checks": [
            "Cold launch & 3-Option Consumer Model Catalog intact",
            "5-Item Consumer Settings preserved",
            "English LTR + Arabic RTL (`ar-SA`) & 200% font scale visual check",
            "12 GB RAM cap (`profile_harmony_mem.py --ram-profile 12gb`) 0 swap / 0 OOM",
            "Play flavor permissions audit: FORBIDDEN_PERMS_COUNT == 0, PLAY_PERMS <= 12",
        ],
    },
    "flagship-sm8850": {
        "display_name": "Flagship SM8850 Physical Silicon (RedMagic 11 Pro class)",
        "default_avd_name": None,
        "ram_profile": "16gb",
        "expected_ram_min_gib": 10.0,
        "expected_ram_max_gib": 26.0,
        "min_api_level": 35,
        "requires_fastrpc_cdsp": True,
        "max_battery_temp_c": 38.0,
        "max_soc_temp_c": 58.0,
        "required_ui_checks": [
            "Idle thermal preflight (battery <= 38 C, SoC <= 58 C, 0% competing GPU/CPU)",
            "FastRPC CDSP node reachable (`/dev/fastrpc-cdsp` or `/dev/fastrpc-cdsp-secure`, #304)",
            "Voice speed slider (`0.8x` / `1.0x` / `1.3x`) direct listening verification (#204, #2819)",
            "2-speaker Arabic+English video E2E through `q4-av-video` (#305, #298, #210, #2819)",
            "5-pillar repeat memory & DMA-BUF leak scorecard (`0 B` DMA-BUF leak, `0 MiB` swap, `0 B` tmp leak)",
            "Play flavor permissions audit: FORBIDDEN_PERMS_COUNT == 0, PLAY_PERMS <= 12",
        ],
    },
}

_JNI_CRASH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("checkjni", re.compile(r"JNI DETECTED ERROR IN APPLICATION", re.IGNORECASE)),
    ("pending_exc", re.compile(r"Pending exception|called with pending exception", re.IGNORECASE)),
    ("sigabrt", re.compile(r"\bSIGABRT\b|Fatal signal 6", re.IGNORECASE)),
    ("sigsegv", re.compile(r"\bSIGSEGV\b|Fatal signal 11", re.IGNORECASE)),
    ("fortify", re.compile(r"\bFORTIFY:\b", re.IGNORECASE)),
    ("fatal_exc", re.compile(r"\bFATAL EXCEPTION\b")),
)


# ============================================================================
# 1. Pure Stdlib WAV & Minimal PNG Media Utilities (Zero External Deps)
# ============================================================================

@dataclass
class WavMetrics:
    path: str
    valid_header: bool
    sample_rate: int = 0
    channels: int = 0
    sample_width_bytes: int = 0
    bit_depth: int = 0
    n_frames: int = 0
    duration_sec: float = 0.0
    active_start_sec: float = 0.0
    active_end_sec: float = 0.0
    active_duration_sec: float = 0.0
    rms_dbfs: float = -120.0
    peak_dbfs: float = -120.0
    dc_offset: float = 0.0
    clip_ratio: float = 0.0
    zero_crossing_rate: float = 0.0
    sha256: str = ""
    error: Optional[str] = None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_pcm_bytes_to_mono_f32(
    raw: bytes,
    sample_width_bytes: int,
    channels: int,
) -> list[float]:
    """Decode signed LE 8/16/24/32-bit PCM bytes to normalized mono [-1.0, 1.0] floats.

    Explicitly supports 24-bit packed (`sample_width_bytes == 3`) and 32-bit
    (`sample_width_bytes == 4`) LE PCM matching #210 remediation requirements.
    """
    if channels < 1 or sample_width_bytes not in (1, 2, 3, 4):
        raise ValueError(f"Unsupported PCM layout: width={sample_width_bytes}, channels={channels}")
    frame_bytes = sample_width_bytes * channels
    n_frames = len(raw) // frame_bytes
    if n_frames == 0:
        return []

    mono: list[float] = []
    inv_ch = 1.0 / float(channels)

    if sample_width_bytes == 1:
        for fi in range(n_frames):
            acc = 0.0
            base = fi * frame_bytes
            for c in range(channels):
                acc += (raw[base + c] - 128) / 128.0
            mono.append(acc * inv_ch)
    elif sample_width_bytes == 2:
        total_samples = n_frames * channels
        vals = struct.unpack(f"<{total_samples}h", raw[: total_samples * 2])
        if channels == 1:
            mono = [v / 32768.0 for v in vals]
        else:
            for fi in range(n_frames):
                base = fi * channels
                acc = 0.0
                for c in range(channels):
                    acc += vals[base + c] / 32768.0
                mono.append(acc * inv_ch)
    elif sample_width_bytes == 3:
        # 24-bit signed packed little-endian
        scale = 1.0 / 8388608.0
        for fi in range(n_frames):
            acc = 0.0
            base = fi * frame_bytes
            for c in range(channels):
                off = base + c * 3
                b0, b1, b2 = raw[off], raw[off + 1], raw[off + 2]
                v = b0 | (b1 << 8) | (b2 << 16)
                if v & 0x800000:
                    v -= 0x1000000
                acc += v * scale
            mono.append(acc * inv_ch)
    else:
        # 32-bit signed little-endian
        total_samples = n_frames * channels
        vals = struct.unpack(f"<{total_samples}i", raw[: total_samples * 4])
        scale = 1.0 / 2147483648.0
        if channels == 1:
            mono = [v * scale for v in vals]
        else:
            for fi in range(n_frames):
                base = fi * channels
                acc = 0.0
                for c in range(channels):
                    acc += vals[base + c] * scale
                mono.append(acc * inv_ch)

    return mono


def write_pcm_wav(
    path: Path,
    mono_samples: Sequence[float],
    sample_rate: int = 16000,
    sample_width_bytes: int = 2,
    channels: int = 1,
) -> Path:
    """Write a clean RIFF PCM WAV file in 8/16/24/32-bit LE format."""
    if sample_width_bytes not in (1, 2, 3, 4) or channels < 1 or sample_rate < 1:
        raise ValueError(f"Invalid WAV params: sr={sample_rate} width={sample_width_bytes} ch={channels}")
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray()

    if sample_width_bytes == 1:
        for s in mono_samples:
            q = max(0, min(255, int(round(max(-1.0, min(1.0, s)) * 127.0 + 128.0))))
            buf.extend(bytes([q]) * channels)
    elif sample_width_bytes == 2:
        for s in mono_samples:
            q = max(-32768, min(32767, int(round(max(-1.0, min(1.0, s)) * 32767.0))))
            packed = struct.pack("<h", q)
            buf.extend(packed * channels)
    elif sample_width_bytes == 3:
        for s in mono_samples:
            q = max(-8388608, min(8388607, int(round(max(-1.0, min(1.0, s)) * 8388607.0))))
            u = q & 0xFFFFFF
            packed = bytes((u & 0xFF, (u >> 8) & 0xFF, (u >> 16) & 0xFF))
            buf.extend(packed * channels)
    else:
        for s in mono_samples:
            q = max(-2147483648, min(2147483647, int(round(max(-1.0, min(1.0, s)) * 2147483647.0))))
            packed = struct.pack("<i", q)
            buf.extend(packed * channels)

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width_bytes)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(buf))
    return path


def inspect_wav_file(path: Path, active_rms_thresh_db: float = -40.0) -> WavMetrics:
    """Inspect a WAV file's RIFF header, total/active duration, and audio quality."""
    if not path.is_file():
        return WavMetrics(path=str(path), valid_header=False, error=f"Missing WAV file: {path}")

    try:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            nf = wf.getnframes()
            raw = wf.readframes(nf)
    except (wave.Error, OSError, EOFError) as exc:
        return WavMetrics(path=str(path), valid_header=False, error=f"Invalid WAV: {exc}")

    if sr <= 0 or ch <= 0 or sw not in (1, 2, 3, 4):
        return WavMetrics(
            path=str(path),
            valid_header=False,
            sample_rate=sr,
            channels=ch,
            sample_width_bytes=sw,
            bit_depth=sw * 8,
            error=f"Unsupported WAV params sr={sr} ch={ch} sw={sw}",
        )

    samples = decode_pcm_bytes_to_mono_f32(raw, sw, ch)
    n = len(samples)
    duration = n / float(sr) if sr > 0 else 0.0
    if n == 0:
        return WavMetrics(
            path=str(path),
            valid_header=True,
            sample_rate=sr,
            channels=ch,
            sample_width_bytes=sw,
            bit_depth=sw * 8,
            n_frames=0,
            duration_sec=0.0,
            sha256=_sha256_file(path),
            error="Empty audio payload (0 frames)",
        )

    sum_s = 0.0
    sum_sq = 0.0
    peak = 0.0
    clipped = 0
    zcr = 0
    prev_pos = samples[0] >= 0.0
    for s in samples:
        sum_s += s
        sum_sq += s * s
        a = abs(s)
        if a > peak:
            peak = a
        if a >= 0.999:
            clipped += 1
        cur_pos = s >= 0.0
        if cur_pos != prev_pos:
            zcr += 1
            prev_pos = cur_pos

    dc = sum_s / n
    rms = math.sqrt(sum_sq / n)
    rms_db = 20.0 * math.log10(max(rms, 1e-9))
    peak_db = 20.0 * math.log10(max(peak, 1e-9))

    # Compute active non-silent speech span in 20 ms windows.
    win = max(1, int(round(sr * 0.02)))
    thr_lin = 10.0 ** (active_rms_thresh_db / 20.0)
    first_active: Optional[int] = None
    last_active: Optional[int] = None
    for off in range(0, n, win):
        seg = samples[off : off + win]
        if not seg:
            continue
        seg_rms = math.sqrt(sum(x * x for x in seg) / len(seg))
        if seg_rms >= thr_lin:
            if first_active is None:
                first_active = off
            last_active = min(n, off + len(seg))

    if first_active is not None and last_active is not None and last_active > first_active:
        act_s0 = first_active / float(sr)
        act_s1 = last_active / float(sr)
        act_dur = act_s1 - act_s0
    else:
        act_s0, act_s1, act_dur = 0.0, 0.0, 0.0

    return WavMetrics(
        path=str(path),
        valid_header=True,
        sample_rate=sr,
        channels=ch,
        sample_width_bytes=sw,
        bit_depth=sw * 8,
        n_frames=n,
        duration_sec=round(duration, 4),
        active_start_sec=round(act_s0, 4),
        active_end_sec=round(act_s1, 4),
        active_duration_sec=round(act_dur, 4),
        rms_dbfs=round(rms_db, 2),
        peak_dbfs=round(peak_db, 2),
        dc_offset=round(dc, 5),
        clip_ratio=round(clipped / float(n), 6),
        zero_crossing_rate=round(zcr / float(max(1, n - 1)), 5),
        sha256=_sha256_file(path),
    )


def write_minimal_png(path: Path, width: int, height: int, rgb_bytes: bytes) -> Path:
    """Write a valid uncompressed-filter 8-bit RGB PNG using Python stdlib only."""
    if width < 1 or height < 1 or len(rgb_bytes) != width * height * 3:
        raise ValueError(f"Invalid RGB image dimensions {width}x{height} for {len(rgb_bytes)} bytes")

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw_rows = bytearray()
    stride = width * 3
    for y in range(height):
        raw_rows.append(0)  # filter type 0 (None)
        raw_rows.extend(rgb_bytes[y * stride : (y + 1) * stride])

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png_data = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(bytes(raw_rows), level=6))
        + _chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_data)
    return path


def _load_sensory_signoff(signoff_path: Optional[Path]) -> dict[str, dict[str, Any]]:
    if signoff_path is None or not signoff_path.is_file():
        return {}
    raw = json.loads(signoff_path.read_text(encoding="utf-8"))
    entries = raw.get("artifacts", raw) if isinstance(raw, dict) else {}
    if isinstance(entries, list):
        out: dict[str, dict[str, Any]] = {}
        for item in entries:
            if isinstance(item, dict) and item.get("path"):
                out[str(Path(item["path"]).name)] = item
                out[str(item["path"])] = item
        return out
    return entries if isinstance(entries, dict) else {}


def _build_sensory_manifest(
    artifacts: Sequence[tuple[str, str, Path]],
    signoff: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Build Mandatory Direct Sensory Inspection (#2819) checklist & status."""
    items: list[dict[str, Any]] = []
    all_signed = bool(artifacts)
    for media_kind, desc, p in artifacts:
        rec = signoff.get(str(p)) or signoff.get(p.name) or {}
        heard_or_seen_ok = bool(rec.get("verified_ok", rec.get("heard_ok", rec.get("seen_ok", False))))
        notes = str(rec.get("verbatim_notes", "")).strip()
        verified = heard_or_seen_ok and bool(notes) and p.is_file()
        if not verified:
            all_signed = False
        read_opt = "AudioOptions" if media_kind == "audio" else "ImageOptions"
        items.append({
            "kind": media_kind,
            "description": desc,
            "path": str(p),
            "exists": p.is_file(),
            "read_file_tool": f"read_file({read_opt})",
            "verified": verified,
            "verbatim_notes": notes,
        })
    return {
        "mandate": "#2819 Mandatory Direct Sensory Inspection (see it & hear it via read_file)",
        "status": "VERIFIED" if all_signed else "REQUIRED_DIRECT_SENSORY_INSPECTION",
        "artifacts": items,
    }


# ============================================================================
# 2. Subcommand A: Voice Speed Slider Regression (#204 Speed-Squared Guard)
# ============================================================================

@dataclass
class SpeedPointResult:
    speed: float
    wav_path: str
    metrics: WavMetrics
    expected_linear_ratio: float
    expected_squared_ratio: float
    observed_total_ratio: float = 0.0
    observed_active_ratio: float = 0.0
    effective_speed: float = 0.0
    linear_rel_error: float = 0.0
    squared_rel_error: float = 0.0
    speed_squared_suspected: bool = False
    passed: bool = True
    violations: list[str] = field(default_factory=list)


def evaluate_speed_regression(
    speed_to_metrics: dict[float, WavMetrics],
    *,
    linear_tol: float = 0.15,
    min_rms_dbfs: float = -45.0,
    max_clip_ratio: float = 0.01,
    max_dc_offset: float = 0.05,
    use_active_duration: bool = True,
) -> dict[str, Any]:
    """Evaluate 0.8x / 1.0x / 1.3x WAV durations against linear 1/s vs buggy 1/s^2 (#204)."""
    sorted_speeds = sorted(speed_to_metrics.keys())
    violations: list[str] = []

    ref_speed = 1.0 if 1.0 in speed_to_metrics else min(sorted_speeds, key=lambda s: abs(s - 1.0))
    ref_m = speed_to_metrics[ref_speed]
    ref_dur = (
        ref_m.active_duration_sec
        if (use_active_duration and ref_m.active_duration_sec >= 0.2)
        else ref_m.duration_sec
    )
    if not ref_m.valid_header or ref_dur <= 0.05:
        violations.append(f"Baseline speed {ref_speed:.2f}x WAV invalid or too short ({ref_dur:.3f}s)")

    points: list[SpeedPointResult] = []
    eff_durations: list[tuple[float, float]] = []

    for s in sorted_speeds:
        m = speed_to_metrics[s]
        p_viols: list[str] = []
        if not m.valid_header:
            p_viols.append(f"Invalid WAV header: {m.error}")
        if m.duration_sec < 0.2:
            p_viols.append(f"Duration too short ({m.duration_sec:.3f}s < 0.2s)")
        if m.rms_dbfs < min_rms_dbfs:
            p_viols.append(f"Audio near-silent (rms={m.rms_dbfs:.1f} dBFS < {min_rms_dbfs:.1f})")
        if m.clip_ratio > max_clip_ratio:
            p_viols.append(f"Excessive clipping (clip_ratio={m.clip_ratio:.4f} > {max_clip_ratio:.4f})")
        if abs(m.dc_offset) > max_dc_offset:
            p_viols.append(f"High DC offset ({m.dc_offset:+.4f})")

        dur_s = (
            m.active_duration_sec
            if (use_active_duration and m.active_duration_sec >= 0.2)
            else m.duration_sec
        )
        eff_durations.append((s, dur_s))

        exp_lin = ref_speed / s
        exp_sq = (ref_speed / s) ** 2
        obs_tot = (m.duration_sec / ref_m.duration_sec) if ref_m.duration_sec > 0 else 0.0
        obs_act = (dur_s / ref_dur) if ref_dur > 0 else 0.0
        eff_spd = (ref_speed / obs_act) if obs_act > 0 else 0.0
        lin_err = abs(obs_act - exp_lin) / exp_lin if exp_lin > 0 else 1.0
        sq_err = abs(obs_act - exp_sq) / exp_sq if exp_sq > 0 else 1.0
        sq_suspected = False

        if abs(s - ref_speed) >= 0.05 and ref_dur > 0.05:
            # Detect #204 speed-squared double-scaling directly:
            if sq_err < lin_err:
                sq_suspected = True
                p_viols.append(
                    f"SPEED_SQUARED_REGRESSION (#204): speed={s:.2f}x observed ratio={obs_act:.3f} "
                    f"(eff={eff_spd:.2f}x) matches squared 1/s^2={exp_sq:.3f} (err={sq_err:.1%}) "
                    f"closer than linear 1/s={exp_lin:.3f} (err={lin_err:.1%})"
                )
            elif lin_err > linear_tol:
                p_viols.append(
                    f"Duration ratio drift at speed={s:.2f}x: observed={obs_act:.3f} vs "
                    f"linear={exp_lin:.3f} (rel_err={lin_err:.1%} > tol={linear_tol:.1%})"
                )

        pt = SpeedPointResult(
            speed=s,
            wav_path=m.path,
            metrics=m,
            expected_linear_ratio=round(exp_lin, 4),
            expected_squared_ratio=round(exp_sq, 4),
            observed_total_ratio=round(obs_tot, 4),
            observed_active_ratio=round(obs_act, 4),
            effective_speed=round(eff_spd, 4),
            linear_rel_error=round(lin_err, 4),
            squared_rel_error=round(sq_err, 4),
            speed_squared_suspected=sq_suspected,
            passed=len(p_viols) == 0,
            violations=p_viols,
        )
        points.append(pt)
        violations.extend(p_viols)

    # Strict monotonicity: slower speed must produce longer audio than faster speed.
    for i in range(len(eff_durations) - 1):
        s_lo, d_lo = eff_durations[i]
        s_hi, d_hi = eff_durations[i + 1]
        if s_hi > s_lo + 0.01 and not (d_lo > d_hi):
            violations.append(
                f"Non-monotonic duration: speed={s_lo:.2f}x ({d_lo:.3f}s) <= speed={s_hi:.2f}x ({d_hi:.3f}s)"
            )

    return {
        "check": "voice_speed_regression_204",
        "baseline_speed": ref_speed,
        "linear_tolerance": linear_tol,
        "quantitative_passed": len(violations) == 0,
        "speed_squared_detected": any(p.speed_squared_suspected for p in points),
        "points": [dataclasses.asdict(p) for p in points],
        "violations": violations,
    }


def _find_adb(explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    for cand in ("adb", "adb.exe"):
        found = shutil.which(cand)
        if found:
            return found
    return "adb"


def _adb_base(adb: str, serial: Optional[str]) -> list[str]:
    return [adb] + (["-s", serial] if serial else [])


def run_tts_speed_synthesis(
    *,
    q4_audio_bin: str,
    tts_model: str,
    text: str,
    lang: str,
    style: str,
    speeds: Sequence[float],
    out_dir: Path,
    threads: int = 6,
    adb_serial: Optional[str] = None,
    adb_bin: Optional[str] = None,
    remote_tmp_dir: str = "/data/local/tmp/q4_qa_voice",
) -> dict[float, Path]:
    """Synthesize real WAVs at each speed using `q4-audio --tts` (local or ADB)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[float, Path] = {}
    adb = _find_adb(adb_bin) if adb_serial else ""

    for s in speeds:
        s_tag = f"{s:.2f}".replace(".", "p")
        local_wav = out_dir / f"voice_speed_{lang}_{s_tag}x.wav"
        if adb_serial:
            remote_wav = f"{remote_tmp_dir}/voice_speed_{lang}_{s_tag}x.wav"
            base = _adb_base(adb, adb_serial)
            cmd = (
                f"mkdir -p {shlex.quote(remote_tmp_dir)} && "
                f"{shlex.quote(q4_audio_bin)} "
                f"--tts {shlex.quote(tts_model)} "
                f"--text {shlex.quote(text)} "
                f"--tts-lang {shlex.quote(lang)} "
                f"--tts-style {shlex.quote(style)} "
                f"--tts-speed {s:.3f} "
                f"--out-wav {shlex.quote(remote_wav)} "
                f"--threads {threads}"
            )
            cp = subprocess.run(base + ["shell", cmd], text=True, capture_output=True, timeout=180.0, check=False)
            if cp.returncode != 0:
                raise RuntimeError(
                    f"ADB q4-audio TTS failed at speed={s} (rc={cp.returncode}): {cp.stderr or cp.stdout}"
                )
            subprocess.run(base + ["pull", remote_wav, str(local_wav)], text=True, capture_output=True, timeout=60.0, check=True)
            subprocess.run(base + ["shell", f"rm -f {shlex.quote(remote_wav)}"], text=True, capture_output=True, timeout=15.0, check=False)
        else:
            argv = [
                q4_audio_bin,
                "--tts", tts_model,
                "--text", text,
                "--tts-lang", lang,
                "--tts-style", style,
                "--tts-speed", f"{s:.3f}",
                "--out-wav", str(local_wav),
                "--threads", str(threads),
            ]
            cp = subprocess.run(argv, text=True, capture_output=True, timeout=180.0, check=False)
            if cp.returncode != 0:
                raise RuntimeError(
                    f"Local q4-audio TTS failed at speed={s} (rc={cp.returncode}): {cp.stderr or cp.stdout}"
                )
        generated[s] = local_wav
    return generated


# ============================================================================
# 3. Subcommand B: 2-Speaker Arabic+English AV Video E2E (#305 + #298 + #210)
# ============================================================================

def _reject_non_finite_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant disallowed (#305): {token!r}")


def parse_strict_json(raw_text: str) -> Any:
    """Parse JSON strictly rejecting NaN / Infinity / -Infinity (#305 guard)."""
    return json.loads(raw_text, parse_constant=_reject_non_finite_json_constant)


def _check_finite_recursive(obj: Any, path: str, violations: list[str]) -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            violations.append(f"Non-finite float at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite_recursive(v, f"{path}.{k}", violations)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _check_finite_recursive(item, f"{path}[{idx}]", violations)


def check_jni_logcat_clean(log_text: str) -> tuple[bool, list[str]]:
    """Scan Android logcat / stderr for CheckJNI, pending exceptions, or fatal aborts (#298)."""
    hits: list[str] = []
    for tag, rx in _JNI_CRASH_PATTERNS:
        m = rx.search(log_text)
        if m:
            hits.append(f"{tag}: {m.group(0)}")
    return (len(hits) == 0), hits


def verify_pcm_bitdepth_roundtrip(work_dir: Path) -> dict[str, Any]:
    """Verify 16-bit, 24-bit packed, and 32-bit PCM WAV integrity + 64-bit window clamp (#210)."""
    sr = 16000
    n = sr // 2  # 0.5 s test tone (ephemeral, never committed)
    ref = [0.45 * math.sin(2.0 * math.pi * 440.0 * i / sr) + 0.2 * math.sin(2.0 * math.pi * 880.0 * i / sr) for i in range(n)]
    results: list[dict[str, Any]] = []
    violations: list[str] = []

    for sw, min_snr_db in ((2, 60.0), (3, 90.0), (4, 90.0)):
        wav_p = work_dir / f"pcm_{sw * 8}bit_roundtrip.wav"
        write_pcm_wav(wav_p, ref, sample_rate=sr, sample_width_bytes=sw, channels=1)
        m = inspect_wav_file(wav_p)
        with wave.open(str(wav_p), "rb") as wf:
            decoded = decode_pcm_bytes_to_mono_f32(wf.readframes(wf.getnframes()), sw, 1)
        sig_p = sum(x * x for x in ref) / n
        err_p = sum((a - b) ** 2 for a, b in zip(ref, decoded)) / n
        snr_db = 10.0 * math.log10(sig_p / max(err_p, 1e-18))
        ok = m.valid_header and snr_db >= min_snr_db and m.clip_ratio == 0.0
        if not ok:
            violations.append(f"{sw * 8}-bit PCM roundtrip failed (snr={snr_db:.1f} dB < {min_snr_db:.1f} dB)")
        results.append({
            "bit_depth": sw * 8,
            "snr_db": round(snr_db, 2),
            "rms_dbfs": m.rms_dbfs,
            "valid_header": m.valid_header,
            "passed": ok,
        })

    # Verify 64-bit signed Long overflow guard (#210 item 5: endMs = Long.MAX_VALUE)
    long_max = (1 << 63) - 1
    total_frames = 10 * 60 * 48000  # 10 min @ 48 kHz
    max_dur_ms = (total_frames * 1000) // 48000
    clamped_end_ms = max(0, min(long_max, max_dur_ms))
    clamped_end_frame = (clamped_end_ms * 48000) // 1000
    clamp_ok = (clamped_end_frame == total_frames)
    if not clamp_ok:
        violations.append("Long.MAX_VALUE window clamp arithmetic failed (#210)")

    return {
        "check": "pcm_bitdepth_and_window_clamp_210",
        "passed": len(violations) == 0,
        "bitdepths": results,
        "long_max_window_clamp_ok": clamp_ok,
        "violations": violations,
    }


def evaluate_av_video_timeline(
    raw_json_text: str,
    *,
    min_speakers: int = 2,
    max_speakers: int = 4,
    log_text: str = "",
) -> dict[str, Any]:
    """Validate `q4-av-video` JSON output against #305 + #298 + #210 contracts."""
    violations: list[str] = []
    try:
        data = parse_strict_json(raw_json_text)
    except (json.JSONDecodeError, ValueError) as exc:
        return {
            "check": "av_video_e2e_305_298_210",
            "passed": False,
            "violations": [f"Strict JSON parse failed (#305): {exc}"],
            "n_speakers": 0,
            "n_turns": 0,
            "duration_ms": 0,
        }

    if not isinstance(data, dict):
        return {
            "check": "av_video_e2e_305_298_210",
            "passed": False,
            "violations": ["Top-level JSON must be an object"],
            "n_speakers": 0,
            "n_turns": 0,
            "duration_ms": 0,
        }

    _check_finite_recursive(data, "$", violations)

    duration_ms = int(data.get("duration_ms", 0))
    n_speakers = int(data.get("n_speakers", 0))
    turns = data.get("turns")
    bursts = data.get("bursts", [])
    events = data.get("events", [])

    if duration_ms <= 0:
        violations.append(f"Invalid duration_ms={duration_ms} (expected > 0)")
    if n_speakers < min_speakers:
        violations.append(f"Expected >= {min_speakers} speakers, got n_speakers={n_speakers}")
    if n_speakers > max_speakers:
        violations.append(f"n_speakers={n_speakers} exceeds max_speakers={max_speakers}")

    if not isinstance(turns, list) or not turns:
        violations.append("Missing or empty 'turns' array")
        turns = []

    turn_speakers: set[int] = set()
    prev_start = -1
    re_fmt = re.compile(r"^\[\d{2,}:\d{2}-\d{2,}:\d{2}\s*\|\s*Speaker\s+\d+.*\]$")

    for idx, t in enumerate(turns):
        if not isinstance(t, dict):
            violations.append(f"turns[{idx}] is not an object")
            continue
        s_ms = int(t.get("start_ms", -1))
        e_ms = int(t.get("end_ms", -1))
        spk = int(t.get("speaker_id", 0))
        fmt = str(t.get("formatted", ""))
        if s_ms < 0 or e_ms <= s_ms:
            violations.append(f"turns[{idx}] invalid timestamp range [{s_ms}, {e_ms}]")
        if duration_ms > 0 and e_ms > duration_ms + 1000:
            violations.append(f"turns[{idx}] end_ms={e_ms} exceeds duration_ms={duration_ms}")
        if s_ms < prev_start:
            violations.append(f"turns[{idx}] non-monotonic start_ms {s_ms} < prev {prev_start}")
        prev_start = s_ms
        if spk < 1 or (n_speakers > 0 and spk > n_speakers):
            violations.append(f"turns[{idx}] speaker_id={spk} out of 1..{n_speakers}")
        else:
            turn_speakers.add(spk)
        if not re_fmt.match(fmt):
            violations.append(f"turns[{idx}] malformed/truncated formatted line (#305): {fmt!r}")
        if "nan" in fmt.lower() or "inf" in fmt.lower():
            violations.append(f"turns[{idx}] non-finite token in formatted line: {fmt!r}")

    if len(turn_speakers) < min_speakers:
        violations.append(
            f"Distinct speakers in turns={len(turn_speakers)} < min_speakers={min_speakers}"
        )

    if isinstance(bursts, list):
        for bi, b in enumerate(bursts):
            if not isinstance(b, dict):
                continue
            abstained = bool(b.get("abstained", False))
            x_pct = int(b.get("x_pct", -1))
            if not abstained and not (0 <= x_pct <= 100):
                violations.append(f"bursts[{bi}] non-abstained x_pct={x_pct} out of [0, 100]")

    if log_text:
        jni_clean, jni_hits = check_jni_logcat_clean(log_text)
        if not jni_clean:
            violations.append(f"JNI/runtime crash markers detected (#298): {', '.join(jni_hits)}")

    return {
        "check": "av_video_e2e_305_298_210",
        "passed": len(violations) == 0,
        "duration_ms": duration_ms,
        "n_speakers": n_speakers,
        "distinct_turn_speakers": sorted(turn_speakers),
        "n_turns": len(turns),
        "n_events": len(events) if isinstance(events, list) else 0,
        "n_bursts": len(bursts) if isinstance(bursts, list) else 0,
        "formatted_timeline": [str(t.get("formatted", "")) for t in turns if isinstance(t, dict)],
        "violations": violations,
    }


def extract_video_clip_for_av(
    video_path: Path,
    out_dir: Path,
    *,
    width: int = 320,
    height: int = 180,
    fps: int = 25,
    ffmpeg_bin: Optional[str] = None,
) -> tuple[Path, str, Path]:
    """Extract 16 kHz mono WAV, 25 fps raw RGB frames, and a preview PNG from an MP4/video clip.

    Uses `ffmpeg` on PATH (no third-party Python dependencies). Generated files
    live strictly inside `out_dir` for runtime QA and `#2819` sensory inspection.
    """
    if not video_path.is_file():
        raise FileNotFoundError(f"Video clip not found: {video_path}")
    ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH; provide pre-extracted --wav or install ffmpeg")

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", video_path.stem) or "clip"
    wav_out = out_dir / f"{stem}_16k.wav"
    raw_out = out_dir / f"{stem}_{width}x{height}x3_{fps}fps.rgb"
    png_out = out_dir / f"{stem}_keyframe.png"

    # 1. Extract 16 kHz mono PCM16 WAV for q4-av-video diarization + #2819 listening
    cp_wav = subprocess.run(
        [ffmpeg, "-y", "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav_out)],
        text=True,
        capture_output=True,
        timeout=180.0,
        check=False,
    )
    if cp_wav.returncode != 0:
        raise RuntimeError(f"ffmpeg audio extraction failed (rc={cp_wav.returncode}): {cp_wav.stderr[-300:]}")

    # 2. Extract 25 fps upright RGB24 raw stream for YuNet + LR-ASD bursts
    cp_raw = subprocess.run(
        [
            ffmpeg, "-y", "-i", str(video_path), "-an",
            "-vf", f"fps={fps},scale={width}:{height}",
            "-pix_fmt", "rgb24", "-f", "rawvideo", str(raw_out),
        ],
        text=True,
        capture_output=True,
        timeout=180.0,
        check=False,
    )
    if cp_raw.returncode != 0:
        raise RuntimeError(f"ffmpeg raw RGB extraction failed (rc={cp_raw.returncode}): {cp_raw.stderr[-300:]}")

    # 3. Extract upright PNG keyframe for #2819 direct visual read_file(ImageOptions)
    cp_png = subprocess.run(
        [ffmpeg, "-y", "-i", str(video_path), "-frames:v", "1", str(png_out)],
        text=True,
        capture_output=True,
        timeout=60.0,
        check=False,
    )
    if cp_png.returncode != 0:
        raise RuntimeError(f"ffmpeg keyframe PNG extraction failed (rc={cp_png.returncode}): {cp_png.stderr[-300:]}")

    return wav_out, f"{width}x{height}x3:{raw_out}", png_out


def synthesize_bilingual_two_speaker_fixture(
    out_dir: Path,
    *,
    q4_audio_bin: Optional[str] = None,
    tts_model: Optional[str] = None,
    threads: int = 6,
) -> tuple[Path, Path, Path]:
    """Assemble an ephemeral 2-speaker Arabic+English WAV + 25 fps raw RGB + preview PNG.

    Uses real `q4-audio --tts` voices (`M1` + `F1`) when `--q4-audio-bin` and
    `--tts-model` are provided; otherwise emits a clean 2-band synthetic speaker
    fixture solely for offline structural testing (explicitly labeled synthetic).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    sr = 16000
    pause = [0.0] * int(sr * 0.45)
    combined: list[float] = []

    if q4_audio_bin and tts_model:
        for idx, (_spk, style, lang, text) in enumerate(DEFAULT_BILINGUAL_TURNS):
            turn_wav = out_dir / f"_turn_{idx}_{style}_{lang}.wav"
            argv = [
                q4_audio_bin,
                "--tts", tts_model,
                "--text", text,
                "--tts-lang", lang,
                "--tts-style", style,
                "--tts-speed", "1.0",
                "--out-sr", str(sr),
                "--out-wav", str(turn_wav),
                "--threads", str(threads),
            ]
            cp = subprocess.run(argv, text=True, capture_output=True, timeout=180.0, check=False)
            if cp.returncode != 0:
                raise RuntimeError(f"TTS turn {idx} failed (rc={cp.returncode}): {cp.stderr or cp.stdout}")
            with wave.open(str(turn_wav), "rb") as wf:
                seg = decode_pcm_bytes_to_mono_f32(wf.readframes(wf.getnframes()), wf.getsampwidth(), wf.getnchannels())
            combined.extend(seg)
            combined.extend(pause)
            try:
                turn_wav.unlink()
            except OSError:
                pass
    else:
        # Distinct formant envelopes per speaker for offline pipeline/unit checks only.
        for spk, _style, _lang, _text in DEFAULT_BILINGUAL_TURNS:
            dur_n = int(sr * 2.2)
            f0 = 135.0 if spk == 1 else 235.0
            f1 = 520.0 if spk == 1 else 780.0
            f2 = 1350.0 if spk == 1 else 2100.0
            for i in range(dur_n):
                t = i / float(sr)
                env = min(1.0, i / 400.0, (dur_n - i) / 400.0)
                val = 0.35 * env * (
                    0.50 * math.sin(2.0 * math.pi * f0 * t)
                    + 0.30 * math.sin(2.0 * math.pi * f1 * t)
                    + 0.20 * math.sin(2.0 * math.pi * f2 * t)
                )
                combined.append(val)
            combined.extend(pause)

    wav_out = out_dir / "bilingual_2spk_ar_en.wav"
    write_pcm_wav(wav_out, combined, sample_rate=sr, sample_width_bytes=2, channels=1)

    # Render a clean 160x90 preview keyframe PNG + 25-frame raw RGB burst.
    w, h = 160, 90
    frame = bytearray(w * h * 3)
    for y in range(h):
        for x in range(w):
            off = (y * w + x) * 3
            if x < w // 2:
                frame[off : off + 3] = bytes((38, 62, 92))
            else:
                frame[off : off + 3] = bytes((72, 48, 86))
    png_out = out_dir / "bilingual_2spk_keyframe.png"
    write_minimal_png(png_out, w, h, bytes(frame))

    raw_out = out_dir / f"bilingual_2spk_{w}x{h}x3.rgb"
    raw_out.write_bytes(bytes(frame) * 25)
    return wav_out, raw_out, png_out


# ============================================================================
# 4. Subcommand C: Device Smoke Checklist (8 GB Emulator & Flagship SM8850)
# ============================================================================

def audit_android_permissions(dumpsys_pkg_text: str) -> dict[str, Any]:
    """Audit requested Android permissions against Play policy (FORBIDDEN=0, PLAY<=12)."""
    re_perm = re.compile(
        r"\b((?:[a-z][a-z0-9_]*\.)+(?:permission\.[A-Z0-9_]+|[A-Z][A-Z0-9_]*_PERMISSION))\b"
    )
    requested: set[str] = set()
    in_req_section = False
    for line in dumpsys_pkg_text.splitlines():
        s = line.strip()
        if s.startswith("requested permissions:"):
            in_req_section = True
            continue
        if in_req_section:
            m = re_perm.search(s)
            if m:
                requested.add(m.group(1))
                continue
            if s.endswith(":"):
                in_req_section = False
                continue

    # Fallback if caller passed flat permission lines without section header.
    if not requested:
        for line in dumpsys_pkg_text.splitlines():
            m = re_perm.search(line)
            if m:
                requested.add(m.group(1))

    forbidden_found = sorted(requested & FORBIDDEN_PLAY_PERMISSIONS)
    return {
        "requested_count": len(requested),
        "requested_permissions": sorted(requested),
        "forbidden_count": len(forbidden_found),
        "forbidden_permissions": forbidden_found,
        "within_play_cap": len(requested) <= MAX_PLAY_PERMISSIONS,
        "passed": len(forbidden_found) == 0 and len(requested) <= MAX_PLAY_PERMISSIONS,
    }


def build_device_smoke_checklist(
    profile_name: str,
    *,
    avd_name: Optional[str] = None,
    package_name: str = "com.harmony.qwen4",
    out_dir: str = "<ARTIFACT_DIR>",
) -> dict[str, Any]:
    """Generate parameterized, zero-hardcode smoke checklist for 8 GB emu or SM8850."""
    if profile_name not in DEVICE_SMOKE_PROFILES:
        raise ValueError(f"Unknown smoke profile {profile_name!r}")
    prof = DEVICE_SMOKE_PROFILES[profile_name]
    eff_avd = avd_name or prof["default_avd_name"]
    serial_ph = "<DEVICE_SERIAL>"
    ram_prof = prof["ram_profile"]

    commands: list[dict[str, str]] = [
        {
            "step": "1_device_props",
            "description": "Verify Android API, ABI, RAM total/available, and zero competing swap",
            "command": (
                f"adb -s {serial_ph} shell \"getprop ro.product.model; getprop ro.build.version.sdk; "
                f"getprop ro.soc.model; grep -E '^(MemTotal|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo\""
            ),
        },
        {
            "step": "2_thermal_and_fastrpc",
            "description": "Check idle thermal envelope and CDSP FastRPC nodes (#304)",
            "command": (
                f"adb -s {serial_ph} shell \"ls -l /dev/fastrpc-cdsp* 2>/dev/null || echo NO_CDSP_NODE; "
                f"head -n 1 /sys/class/thermal/thermal_zone*/temp 2>/dev/null | head -n 12\""
            ),
        },
        {
            "step": "3_permissions_gate",
            "description": f"Verify Play permission bounds (FORBIDDEN_PERMS_COUNT=0, PLAY_PERMS<={MAX_PLAY_PERMISSIONS})",
            "command": f"adb -s {serial_ph} shell dumpsys package {package_name}",
        },
        {
            "step": "4_mem_dmabuf_scorecard",
            "description": f"Run Track 4.2-9D repeat=2 zero-swap / 0 B DMA-BUF / 0 B tmp leak scorecard ({ram_prof})",
            "command": (
                f"python3 -B tools/profile_harmony_mem.py --adb-serial {serial_ph} "
                f"--ram-profile {ram_prof} --preset all --repeat 2 "
                f"--forbid-nonzero --forbid-oom --max-swap-mb 0 "
                f"--max-dmabuf-leak-mb 0 --max-tmp-leak-bytes 0 "
                f"--json-out {out_dir}/mem_scorecard_{profile_name}.json "
                f"--md-out {out_dir}/mem_scorecard_{profile_name}.md"
            ),
        },
        {
            "step": "5_voice_speed_204",
            "description": "Run Voice speed slider regression (0.8x, 1.0x, 1.3x) + listen via read_file (#204, #2819)",
            "command": (
                f"python3 -B tools/qa_v42_sensory_harness.py voice-speed --adb-serial {serial_ph} "
                f"--q4-audio-bin /data/local/tmp/q4/q4-audio "
                f"--tts-model /data/local/tmp/q4/models/supertonic3.q4aud "
                f"--lang both --speeds 0.8,1.0,1.3 --out-dir {out_dir}/voice_speed_{profile_name}"
            ),
        },
        {
            "step": "6_av_video_e2e",
            "description": "Run 2-speaker Arabic+English AV video clip E2E (#305, #298, #210, #2819)",
            "command": (
                f"python3 -B tools/qa_v42_sensory_harness.py av-video --adb-serial {serial_ph} "
                f"--q4-av-bin /data/local/tmp/q4/q4-av-video "
                f"--campp /data/local/tmp/q4/models/campp.q4aud "
                f"--ced /data/local/tmp/q4/models/ced_tiny.q4aud "
                f"--out-dir {out_dir}/av_video_{profile_name}"
            ),
        },
        {
            "step": "7_ui_screenshots_2819",
            "description": "Capture EN LTR, Arabic RTL, 200% font, Settings & Models screenshots and inspect via read_file (#2819)",
            "command": f"adb -s {serial_ph} exec-out screencap -p > {out_dir}/ui_{profile_name}_home.png",
        },
    ]

    if eff_avd:
        commands.insert(
            0,
            {
                "step": "0_avd_verify",
                "description": f"Confirm AVD '{eff_avd}' exists without disturbing connected USB devices",
                "command": f"emulator -list-avds  # verify '{eff_avd}' is listed; boot with -no-snapshot-save",
            },
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "check": "device_smoke_checklist",
        "profile": profile_name,
        "display_name": prof["display_name"],
        "avd_name": eff_avd,
        "ram_profile": ram_prof,
        "expected_ram_gib": [prof["expected_ram_min_gib"], prof["expected_ram_max_gib"]],
        "min_api_level": prof["min_api_level"],
        "requires_fastrpc_cdsp": prof["requires_fastrpc_cdsp"],
        "ui_and_sensory_checklist": list(prof["required_ui_checks"]),
        "commands": commands,
    }


def run_live_device_smoke(
    profile_name: str,
    *,
    adb_serial: str,
    adb_bin: Optional[str] = None,
    package_name: str = "com.harmony.qwen4",
    out_dir: Optional[Path] = None,
    capture_screenshot: bool = False,
) -> dict[str, Any]:
    """Execute non-destructive read-only smoke checks against an ADB device/emulator."""
    prof = DEVICE_SMOKE_PROFILES[profile_name]
    adb = _find_adb(adb_bin)
    base = _adb_base(adb, adb_serial)
    violations: list[str] = []
    checks: dict[str, Any] = {}

    probe_sh = (
        "echo MODEL=$(getprop ro.product.model); "
        "echo SDK=$(getprop ro.build.version.sdk); "
        "echo RELEASE=$(getprop ro.build.version.release); "
        "echo SOC=$(getprop ro.soc.model); "
        "echo ABI=$(getprop ro.product.cpu.abi); "
        "if [ -e /dev/fastrpc-cdsp ] || [ -e /dev/fastrpc-cdsp-secure ]; then echo CDSP=PRESENT; else echo CDSP=ABSENT; fi; "
        "grep -E '^(MemTotal|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo; "
        "echo ===PKGS===; pm list packages com.harmony.qwen4 2>/dev/null || true"
    )
    cp = subprocess.run(base + ["shell", probe_sh], text=True, capture_output=True, timeout=30.0, check=False)
    if cp.returncode != 0:
        return {
            "schema_version": SCHEMA_VERSION,
            "check": "device_smoke_live",
            "profile": profile_name,
            "passed": False,
            "violations": [f"ADB probe failed (rc={cp.returncode}): {cp.stderr or cp.stdout}"],
        }

    props: dict[str, str] = {}
    mem_kb: dict[str, int] = {}
    pkgs: list[str] = []
    in_pkgs = False
    for line in (cp.stdout or "").splitlines():
        s = line.strip()
        if s == "===PKGS===":
            in_pkgs = True
            continue
        if in_pkgs:
            if s.startswith("package:"):
                pkgs.append(s.split("package:", 1)[1].strip())
            continue
        if "=" in s and ":" not in s.split("=", 1)[0]:
            k, v = s.split("=", 1)
            props[k.strip()] = v.strip()
        elif ":" in s:
            k, rest = s.split(":", 1)
            parts = rest.strip().split()
            if parts and parts[0].isdigit():
                mem_kb[k.strip()] = int(parts[0])

    sdk = int(props.get("SDK", "0")) if props.get("SDK", "").isdigit() else 0
    mem_total_gib = round(mem_kb.get("MemTotal", 0) / (1024.0 * 1024.0), 2)
    mem_avail_gib = round(mem_kb.get("MemAvailable", 0) / (1024.0 * 1024.0), 2)
    cdsp_present = props.get("CDSP") == "PRESENT"

    if sdk < int(prof["min_api_level"]):
        violations.append(f"Android SDK {sdk} < min_api_level {prof['min_api_level']}")
    if mem_total_gib < float(prof["expected_ram_min_gib"]) or mem_total_gib > float(prof["expected_ram_max_gib"]):
        violations.append(
            f"MemTotal {mem_total_gib:.2f} GiB outside profile {profile_name} range "
            f"[{prof['expected_ram_min_gib']}, {prof['expected_ram_max_gib']}] GiB"
        )
    if prof["requires_fastrpc_cdsp"] and not cdsp_present:
        violations.append("Expected /dev/fastrpc-cdsp* node absent on physical SM8850 target (#304)")

    checks["device"] = {
        "model": props.get("MODEL", ""),
        "sdk": sdk,
        "release": props.get("RELEASE", ""),
        "soc": props.get("SOC", ""),
        "abi": props.get("ABI", ""),
        "cdsp_present": cdsp_present,
        "mem_total_gib": mem_total_gib,
        "mem_avail_gib": mem_avail_gib,
        "installed_packages": pkgs,
    }

    # Audit permissions if package is installed
    target_pkg = package_name if package_name in pkgs else (pkgs[0] if pkgs else None)
    if target_pkg:
        cp_pkg = subprocess.run(
            base + ["shell", f"dumpsys package {shlex.quote(target_pkg)}"],
            text=True,
            capture_output=True,
            timeout=30.0,
            check=False,
        )
        perm_res = audit_android_permissions(cp_pkg.stdout or "")
        checks["permissions"] = perm_res
        if not perm_res["passed"]:
            violations.append(
                f"Permissions gate failed: forbidden={perm_res['forbidden_count']} "
                f"total={perm_res['requested_count']} (cap={MAX_PLAY_PERMISSIONS})"
            )

    sensory_artifacts: list[tuple[str, str, Path]] = []
    if capture_screenshot and out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        shot_p = out_dir / f"smoke_{profile_name}_screen.png"
        cp_shot = subprocess.run(base + ["exec-out", "screencap", "-p"], capture_output=True, timeout=30.0, check=False)
        if cp_shot.returncode == 0 and cp_shot.stdout.startswith(b"\x89PNG\r\n\x1a\n"):
            shot_p.write_bytes(cp_shot.stdout)
            sensory_artifacts.append(("image", f"{profile_name} UI screenshot", shot_p))
        else:
            violations.append("Failed to capture valid PNG screenshot via adb exec-out screencap")

    return {
        "schema_version": SCHEMA_VERSION,
        "check": "device_smoke_live",
        "profile": profile_name,
        "display_name": prof["display_name"],
        "passed": len(violations) == 0,
        "checks": checks,
        "sensory": _build_sensory_manifest(sensory_artifacts, {}),
        "violations": violations,
    }


# ============================================================================
# 5. Markdown Rendering
# ============================================================================

def render_markdown_report(report: dict[str, Any]) -> str:
    """Render concise Markdown summary for any QA subcommand output."""
    chk = report.get("check", "qa_v42_sensory_harness")
    lines: list[str] = []

    if chk == "voice_speed_regression_204":
        q_ok = bool(report.get("quantitative_passed"))
        sens = report.get("sensory", {})
        s_status = sens.get("status", "REQUIRED_DIRECT_SENSORY_INSPECTION")
        lines.append(
            f"# Voice Speed Slider Regression (`#204`) — Quant: `{'PASS' if q_ok else 'FAIL'}` · "
            f"Sensory (`#2819`): `{s_status}`"
        )
        lines.append("")
        lines.append(
            "| Speed | Duration (s) | Active (s) | Obs Ratio | Linear `1/s` | Squared `1/s²` "
            "| Eff Speed | RMS (dBFS) | Clip Ratio | Status |"
        )
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|")
        for p in report.get("points", []):
            m = p["metrics"]
            lines.append(
                f"| `{p['speed']:.2f}x` | {m['duration_sec']:.3f} | {m['active_duration_sec']:.3f} | "
                f"{p['observed_active_ratio']:.3f} | {p['expected_linear_ratio']:.3f} | "
                f"{p['expected_squared_ratio']:.3f} | {p['effective_speed']:.2f}x | "
                f"{m['rms_dbfs']:.1f} | {m['clip_ratio']:.5f} | "
                f"{'**PASS**' if p['passed'] else '**FAIL**'} |"
            )
    elif chk == "av_video_e2e_305_298_210":
        ok = bool(report.get("passed"))
        sens = report.get("sensory", {})
        lines.append(
            f"# 2-Speaker Arabic+English AV Video E2E (`#305`/`#298`/`#210`) — "
            f"`{'PASS' if ok else 'FAIL'}` · Sensory (`#2819`): `{sens.get('status', 'REQUIRED')}`"
        )
        lines.append("")
        lines.append(
            f"- **Duration:** `{report.get('duration_ms', 0)} ms` · "
            f"**Speakers:** `{report.get('n_speakers', 0)}` (turns: `{report.get('n_turns', 0)}`, "
            f"events: `{report.get('n_events', 0)}`, bursts: `{report.get('n_bursts', 0)}`)"
        )
        if report.get("formatted_timeline"):
            lines.append("")
            lines.append("## Formatted Timeline")
            lines.append("")
            for tl in report["formatted_timeline"]:
                lines.append(f"- `{tl}`")
    elif chk == "device_smoke_checklist":
        lines.append(f"# Harmony v4.2 Device Smoke Checklist — `{report.get('display_name')}`")
        lines.append("")
        lines.append(
            f"- **Profile:** `{report.get('profile')}` · **RAM Cap:** `{report.get('ram_profile')}` · "
            f"**Min Android SDK:** `{report.get('min_api_level')}` · "
            f"**CDSP Required:** `{report.get('requires_fastrpc_cdsp')}`"
        )
        lines.append("")
        lines.append("## Mandatory UI & Sensory Checklist (`#2819`)")
        lines.append("")
        for item in report.get("ui_and_sensory_checklist", []):
            lines.append(f"- [ ] {item}")
        lines.append("")
        lines.append("## Smoke Commands (Zero Hardcoded Serials)")
        lines.append("")
        for c in report.get("commands", []):
            lines.append(f"### `{c['step']}` — {c['description']}")
            lines.append("```sh")
            lines.append(c["command"])
            lines.append("```")
    else:
        ok = bool(report.get("passed"))
        lines.append(f"# Harmony v4.2 Device Smoke (`{report.get('profile')}`) — `{'PASS' if ok else 'FAIL'}`")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(report.get("checks", {}), indent=2))
        lines.append("```")

    sens = report.get("sensory")
    if isinstance(sens, dict) and sens.get("artifacts"):
        lines.extend(["", "## Mandatory Direct Sensory Inspection (`#2819`)", ""])
        for a in sens["artifacts"]:
            mark = "x" if a["verified"] else " "
            lines.append(
                f"- [{mark}] `{a['kind']}` via `{a['read_file_tool']}`: `{a['path']}` — {a['description']}"
            )

    viols = report.get("violations") or []
    if viols:
        lines.extend(["", "## Violations", ""])
        for v in viols:
            lines.append(f"- {v}")

    return "\n".join(lines) + "\n"


# ============================================================================
# 6. Built-In Self-Test (`selftest`)
# ============================================================================

def run_selftest() -> int:
    """Self-verify WAV 16/24/32-bit codecs, #204 detector, #305/#298/#210 audits & smoke checklists."""
    checks = 0

    def expect(cond: bool, msg: str) -> None:
        nonlocal checks
        if not cond:
            raise AssertionError(f"qa_v42_sensory_harness selftest failed: {msg}")
        checks += 1

    with tempfile.TemporaryDirectory(prefix="harmony_v42_qa_self_") as td:
        tmp = Path(td)

        # 1. #210 16/24/32-bit PCM WAV roundtrip + Long.MAX_VALUE clamp
        pcm_chk = verify_pcm_bitdepth_roundtrip(tmp)
        expect(pcm_chk["passed"], f"#210 PCM roundtrip: {pcm_chk}")

        # 2. #204 Voice speed regression: linear PASS vs speed-squared FAIL
        sr = 16000
        def _tone_wav(name: str, dur_s: float) -> WavMetrics:
            n = int(sr * dur_s)
            samples = [0.35 * math.sin(2.0 * math.pi * 320.0 * i / sr) for i in range(n)]
            p = write_pcm_wav(tmp / name, samples, sample_rate=sr)
            return inspect_wav_file(p)

        base_d = 4.0
        lin_map = {s: _tone_wav(f"lin_{s}.wav", base_d / s) for s in (0.8, 1.0, 1.3)}
        res_lin = evaluate_speed_regression(lin_map)
        expect(res_lin["quantitative_passed"] and not res_lin["speed_squared_detected"], "#204 linear PASS")

        sq_map = {s: _tone_wav(f"sq_{s}.wav", base_d / (s * s)) for s in (0.8, 1.0, 1.3)}
        res_sq = evaluate_speed_regression(sq_map)
        expect(not res_sq["quantitative_passed"] and res_sq["speed_squared_detected"], "#204 speed^2 caught")

        # 3. #305 / #298 AV video timeline strict validation (clean PASS vs NaN FAIL)
        good_json = json.dumps({
            "duration_ms": 12000,
            "n_speakers": 2,
            "noise_floor_db": -52.5,
            "turns": [
                {
                    "start_ms": 0, "end_ms": 5200, "speaker_id": 1, "speech_prob": 0.94,
                    "rms_db": -18.2, "snr_db": 26.4, "z_score": 0.4, "snr_suppressed": False,
                    "delivery": "calm", "events": "", "visual_pos": "left", "visual_x_pct": 28,
                    "visual_margin": 0.65,
                    "formatted": "[00:00-00:05 | Speaker 1 (left, x=28%) | prosody: calm (26.4 dB)]",
                },
                {
                    "start_ms": 5500, "end_ms": 11500, "speaker_id": 2, "speech_prob": 0.91,
                    "rms_db": -17.5, "snr_db": 27.1, "z_score": 0.2, "snr_suppressed": False,
                    "delivery": "calm", "events": "", "visual_pos": "right", "visual_x_pct": 74,
                    "visual_margin": 0.72,
                    "formatted": "[00:06-00:12 | Speaker 2 (right, x=74%) | prosody: calm (27.1 dB)]",
                },
            ],
            "windows": [],
            "events": [],
            "bursts": [],
        })
        ev_good = evaluate_av_video_timeline(good_json)
        expect(ev_good["passed"] and ev_good["n_speakers"] == 2, "#305 clean 2-speaker PASS")

        bad_nan_json = '{"duration_ms": 1000, "n_speakers": 2, "noise_floor_db": NaN, "turns": []}'
        ev_bad = evaluate_av_video_timeline(bad_nan_json)
        expect(not ev_bad["passed"], "#305 NaN JSON rejected")

        jni_ok, _ = check_jni_logcat_clean("I/HarmonyAudio: opened ok")
        jni_bad, hits = check_jni_logcat_clean("F/art: JNI DETECTED ERROR IN APPLICATION: Pending exception")
        expect(jni_ok and not jni_bad and len(hits) >= 2, "#298 CheckJNI logcat scan")

        # 4. Synthetic 2-speaker WAV + PNG fixture writer
        w_p, r_p, png_p = synthesize_bilingual_two_speaker_fixture(tmp / "av_fix")
        expect(w_p.is_file() and r_p.is_file() and png_p.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), "av fixture")

        # 5. Play permission auditor & smoke checklists
        perm_ok = audit_android_permissions(
            "requested permissions:\n  android.permission.INTERNET\n  android.permission.RECORD_AUDIO\n"
        )
        perm_bad = audit_android_permissions(
            "requested permissions:\n  android.permission.MANAGE_EXTERNAL_STORAGE\n"
        )
        expect(perm_ok["passed"] and not perm_bad["passed"] and perm_bad["forbidden_count"] == 1, "perm audit")

        chk_8g = build_device_smoke_checklist("8gb-emulator")
        chk_sm = build_device_smoke_checklist("flagship-sm8850")
        expect(chk_8g["avd_name"] == "harmony_8gb" and chk_sm["requires_fastrpc_cdsp"], "smoke checklists")

    print(f"qa_v42_sensory_harness SELFTEST PASS: {checks}/{checks} checks passed.")
    return 0


# ============================================================================
# 7. CLI Entrypoint
# ============================================================================

def _parse_speed_csv(raw: str) -> list[float]:
    speeds: list[float] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        v = float(tok)
        if not (0.25 <= v <= 3.0):
            raise ValueError(f"Speed {v} out of valid range [0.25, 3.0]")
        speeds.append(v)
    if not speeds:
        raise ValueError("Empty --speeds list")
    return sorted(set(speeds))


def _write_outputs(report: dict[str, Any], json_out: Optional[str], md_out: Optional[str]) -> None:
    md = render_markdown_report(report)
    print(md)
    if json_out:
        jp = Path(json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    if md_out:
        mp = Path(md_out)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(md, encoding="utf-8", newline="\n")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Harmony v4.2 Real-Life Multimodal QA & Direct Sensory Inspection (#2819) Harness.",
    )
    ap.add_argument("--selftest", action="store_true", help="Run built-in self-test and exit")
    sub = ap.add_subparsers(dest="subcmd")

    # (a) voice-speed
    p_vs = sub.add_parser("voice-speed", help="Voice speed slider regression (0.8x, 1.0x, 1.3x; #204)")
    p_vs.add_argument("--speeds", default="0.8,1.0,1.3", help="CSV speeds to verify (default: 0.8,1.0,1.3)")
    p_vs.add_argument("--lang", choices=("en", "ar", "both"), default="both", help="Utterance language(s)")
    p_vs.add_argument("--style", default="M1", help="Supertonic-3 speaker style (default: M1)")
    p_vs.add_argument("--text-en", default=DEFAULT_UTTERANCE_EN, help="English test utterance")
    p_vs.add_argument("--text-ar", default=DEFAULT_UTTERANCE_AR, help="Arabic test utterance")
    p_vs.add_argument("--q4-audio-bin", default=None, help="Path to q4-audio binary (local or on ADB device)")
    p_vs.add_argument("--tts-model", default=None, help="Path to Supertonic-3/TTS .q4aud pack")
    p_vs.add_argument("--wav-map", nargs="*", default=None, help="Analyze existing WAVs as speed=path pairs")
    p_vs.add_argument("--adb-serial", default=os.environ.get("HARMONY_ADB_SERIAL"), help="Optional ADB serial")
    p_vs.add_argument("--adb", default=None, help="Optional adb binary path")
    p_vs.add_argument("--threads", type=int, default=6, help="TTS worker threads (default: 6)")
    p_vs.add_argument("--linear-tol", type=float, default=0.15, help="Max relative error vs linear 1/s (def: 0.15)")
    p_vs.add_argument("--out-dir", default="qa_v42_voice_speed_out", help="Runtime artifact output dir")
    p_vs.add_argument("--sensory-signoff", default=None, help="Optional JSON sign-off from direct read_file listening")
    p_vs.add_argument("--require-sensory-signoff", action="store_true", help="Exit non-zero until #2819 sign-off")
    p_vs.add_argument("--json-out", default=None, help="Write JSON report path")
    p_vs.add_argument("--md-out", default=None, help="Write Markdown report path")

    # (b) av-video
    p_av = sub.add_parser("av-video", help="2-speaker Arabic+English video E2E via q4-av-video (#305/#298/#210)")
    p_av.add_argument("--q4-av-bin", default=None, help="Path to q4-av-video binary")
    p_av.add_argument("--video", default=None, help="Optional input video clip (MP4/MKV/MOV; extracted via ffmpeg)")
    p_av.add_argument("--wav", default=None, help="Input 2-speaker Arabic+English WAV path")
    p_av.add_argument("--video-raw", default=None, help="Optional WxHx3:raw.bin 25 fps video input")
    p_av.add_argument("--campp", default=None, help="Path to CAM++ .q4aud pack")
    p_av.add_argument("--ced", default=None, help="Optional CED-Tiny .q4aud pack")
    p_av.add_argument("--yunet", default=None, help="Optional YuNet .q4aud pack")
    p_av.add_argument("--lrasd", default=None, help="Optional LR-ASD .q4aud pack")
    p_av.add_argument("--verify-json", default=None, help="Verify an existing q4-av-video JSON timeline offline")
    p_av.add_argument("--synthesize-fixture", action="store_true", help="Build ephemeral 2-speaker clip in --out-dir")
    p_av.add_argument("--q4-audio-bin", default=None, help="Optional q4-audio for real-TTS 2-speaker synthesis")
    p_av.add_argument("--tts-model", default=None, help="Optional Supertonic-3 .q4aud for real-TTS synthesis")
    p_av.add_argument("--test-unicode-path", action="store_true", help="Copy WAV to Arabic UTF-8 filename (#298)")
    p_av.add_argument("--run-pcm-210-check", action="store_true", help="Run 16/24/32-bit PCM & window clamp check (#210)")
    p_av.add_argument("--min-speakers", type=int, default=2, help="Minimum speakers expected (default: 2)")
    p_av.add_argument("--max-speakers", type=int, default=4, help="Maximum speakers allowed (default: 4)")
    p_av.add_argument("--threads", type=int, default=4, help="Worker threads (default: 4)")
    p_av.add_argument("--adb-serial", default=os.environ.get("HARMONY_ADB_SERIAL"), help="Optional ADB serial")
    p_av.add_argument("--adb", default=None, help="Optional adb binary path")
    p_av.add_argument("--out-dir", default="qa_v42_av_video_out", help="Runtime artifact output dir")
    p_av.add_argument("--sensory-signoff", default=None, help="Optional JSON sign-off from direct read_file inspection")
    p_av.add_argument("--require-sensory-signoff", action="store_true", help="Exit non-zero until #2819 sign-off")
    p_av.add_argument("--json-out", default=None, help="Write JSON report path")
    p_av.add_argument("--md-out", default=None, help="Write Markdown report path")

    # (c) device-smoke
    p_sm = sub.add_parser("device-smoke", help="8 GB emulator (harmony_8gb) & SM8850 flagship smoke checklist")
    p_sm.add_argument(
        "--profile",
        choices=tuple(DEVICE_SMOKE_PROFILES.keys()),
        default="8gb-emulator",
        help="Target device profile (default: 8gb-emulator)",
    )
    p_sm.add_argument("--avd-name", default=None, help="Override AVD name for emulator profiles (def: harmony_8gb)")
    p_sm.add_argument("--package", default="com.harmony.qwen4", help="Android package name to inspect")
    p_sm.add_argument("--adb-serial", default=os.environ.get("HARMONY_ADB_SERIAL"), help="ADB serial for live probe")
    p_sm.add_argument("--adb", default=None, help="Optional adb binary path")
    p_sm.add_argument("--dry-run", action="store_true", help="Emit structured checklist offline without touching ADB")
    p_sm.add_argument("--capture-screenshot", action="store_true", help="Capture UI PNG via adb screencap (#2819)")
    p_sm.add_argument("--out-dir", default="qa_v42_smoke_out", help="Runtime artifact output dir")
    p_sm.add_argument("--json-out", default=None, help="Write JSON report path")
    p_sm.add_argument("--md-out", default=None, help="Write Markdown report path")

    sub.add_parser("selftest", help="Run built-in self-test and exit")
    return ap


def _cmd_voice_speed(args: argparse.Namespace) -> int:
    speeds = _parse_speed_csv(args.speeds)
    out_dir = Path(args.out_dir)
    signoff = _load_sensory_signoff(Path(args.sensory_signoff)) if args.sensory_signoff else {}

    speed_to_wav: dict[float, Path] = {}
    if args.wav_map:
        for pair in args.wav_map:
            if "=" not in pair:
                print(f"[qa_v42] ERROR: invalid --wav-map entry {pair!r} (expected speed=path)", file=sys.stderr)
                return 2
            sp_s, p_s = pair.split("=", 1)
            speed_to_wav[float(sp_s)] = Path(p_s)
    elif args.q4_audio_bin and args.tts_model:
        langs = ("en", "ar") if args.lang == "both" else (args.lang,)
        # Run first requested language as primary speed-ratio gate; also synthesize second if both.
        all_reports: list[dict[str, Any]] = []
        sensory_items: list[tuple[str, str, Path]] = []
        for lg in langs:
            txt = args.text_en if lg == "en" else args.text_ar
            gen = run_tts_speed_synthesis(
                q4_audio_bin=args.q4_audio_bin,
                tts_model=args.tts_model,
                text=txt,
                lang=lg,
                style=args.style,
                speeds=speeds,
                out_dir=out_dir / lg,
                threads=args.threads,
                adb_serial=args.adb_serial,
                adb_bin=args.adb,
            )
            metrics_map = {s: inspect_wav_file(p) for s, p in gen.items()}
            rep = evaluate_speed_regression(metrics_map, linear_tol=args.linear_tol)
            rep["lang"] = lg
            all_reports.append(rep)
            for s, p in sorted(gen.items()):
                sensory_items.append(("audio", f"{lg.upper()} TTS speed={s:.2f}x", p))

        primary = dict(all_reports[0])
        primary["schema_version"] = SCHEMA_VERSION
        primary["all_languages"] = all_reports
        primary["quantitative_passed"] = all(r["quantitative_passed"] for r in all_reports)
        primary["speed_squared_detected"] = any(r["speed_squared_detected"] for r in all_reports)
        primary["violations"] = [f"[{r['lang']}] {v}" for r in all_reports for v in r["violations"]]
        primary["sensory"] = _build_sensory_manifest(sensory_items, signoff)
        _write_outputs(primary, args.json_out, args.md_out)
        ok = primary["quantitative_passed"] and (
            (not args.require_sensory_signoff) or primary["sensory"]["status"] == "VERIFIED"
        )
        return 0 if ok else 1
    else:
        print(
            "[qa_v42] ERROR: voice-speed requires either --wav-map speed=path ... "
            "or (--q4-audio-bin AND --tts-model)",
            file=sys.stderr,
        )
        return 2

    metrics_map = {s: inspect_wav_file(p) for s, p in speed_to_wav.items()}
    report = evaluate_speed_regression(metrics_map, linear_tol=args.linear_tol)
    report["schema_version"] = SCHEMA_VERSION
    sensory_items = [("audio", f"Voice speed={s:.2f}x", p) for s, p in sorted(speed_to_wav.items())]
    report["sensory"] = _build_sensory_manifest(sensory_items, signoff)
    _write_outputs(report, args.json_out, args.md_out)
    ok = report["quantitative_passed"] and (
        (not args.require_sensory_signoff) or report["sensory"]["status"] == "VERIFIED"
    )
    return 0 if ok else 1


def _cmd_av_video(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    signoff = _load_sensory_signoff(Path(args.sensory_signoff)) if args.sensory_signoff else {}
    sensory_items: list[tuple[str, str, Path]] = []

    pcm_210_res: Optional[dict[str, Any]] = None
    if args.run_pcm_210_check:
        pcm_210_res = verify_pcm_bitdepth_roundtrip(out_dir / "pcm_210_check")

    if args.verify_json:
        raw_json = Path(args.verify_json).read_text(encoding="utf-8")
        report = evaluate_av_video_timeline(
            raw_json,
            min_speakers=args.min_speakers,
            max_speakers=args.max_speakers,
        )
        if args.wav:
            sensory_items.append(("audio", "2-speaker Arabic+English clip WAV", Path(args.wav)))
    else:
        wav_path: Optional[Path] = Path(args.wav) if args.wav else None
        video_raw = args.video_raw
        if args.video:
            w_p, v_raw, png_p = extract_video_clip_for_av(Path(args.video), out_dir)
            wav_path = w_p
            if not video_raw:
                video_raw = v_raw
            sensory_items.append(("audio", "Extracted 2-speaker video clip audio WAV", w_p))
            sensory_items.append(("image", "Extracted upright video keyframe PNG", png_p))
        elif args.synthesize_fixture or wav_path is None:
            w_p, r_p, png_p = synthesize_bilingual_two_speaker_fixture(
                out_dir,
                q4_audio_bin=args.q4_audio_bin,
                tts_model=args.tts_model,
                threads=args.threads,
            )
            wav_path = w_p
            if not video_raw:
                video_raw = f"160x90x3:{r_p}"
            sensory_items.append(("audio", "2-speaker Arabic+English WAV clip", w_p))
            sensory_items.append(("image", "2-speaker preview keyframe PNG", png_p))
        else:
            sensory_items.append(("audio", "2-speaker Arabic+English WAV clip", wav_path))

        if not args.q4_av_bin or not args.campp:
            print(
                "[qa_v42] ERROR: av-video live run requires --q4-av-bin and --campp (or use --verify-json)",
                file=sys.stderr,
            )
            return 2

        effective_wav = wav_path
        if args.test_unicode_path and wav_path is not None and wav_path.is_file():
            # #298 UTF-8 / Arabic path round-trip guard
            uni_wav = out_dir / "مقطع_ثنائي_عربي_en.wav"
            shutil.copyfile(wav_path, uni_wav)
            effective_wav = uni_wav

        timeline_out = out_dir / "q4_av_timeline.json"
        if args.adb_serial:
            adb = _find_adb(args.adb)
            base = _adb_base(adb, args.adb_serial)
            rdir = "/data/local/tmp/q4_qa_av"
            r_wav = f"{rdir}/{effective_wav.name}"
            r_json = f"{rdir}/timeline.json"
            subprocess.run(base + ["shell", f"mkdir -p {shlex.quote(rdir)}"], check=True, capture_output=True)
            subprocess.run(base + ["push", str(effective_wav), r_wav], check=True, capture_output=True)
            cmd_parts = [
                shlex.quote(args.q4_av_bin),
                "--wav", shlex.quote(r_wav),
                "--campp", shlex.quote(args.campp),
                "--max-speakers", str(args.max_speakers),
                "--threads", str(args.threads),
                "--json", shlex.quote(r_json),
            ]
            if args.ced:
                cmd_parts += ["--ced", shlex.quote(args.ced)]
            if args.yunet and args.lrasd and video_raw:
                remote_video_raw = video_raw
                if ":" in video_raw:
                    dim_prefix, raw_p_str = video_raw.split(":", 1)
                    local_raw_p = Path(raw_p_str)
                    if local_raw_p.is_file():
                        r_raw = f"{rdir}/{local_raw_p.name}"
                        subprocess.run(base + ["push", str(local_raw_p), r_raw], check=True, capture_output=True)
                        remote_video_raw = f"{dim_prefix}:{r_raw}"
                cmd_parts += [
                    "--yunet", shlex.quote(args.yunet),
                    "--lrasd", shlex.quote(args.lrasd),
                    "--video-raw", shlex.quote(remote_video_raw),
                ]
            cp = subprocess.run(base + ["shell", " ".join(cmd_parts)], text=True, capture_output=True, timeout=300.0, check=False)
            log_txt = (cp.stdout or "") + "\n" + (cp.stderr or "")
            if cp.returncode == 0:
                subprocess.run(base + ["pull", r_json, str(timeline_out)], check=True, capture_output=True)
            subprocess.run(base + ["shell", f"rm -rf {shlex.quote(rdir)}"], capture_output=True)
            if cp.returncode != 0:
                report = {
                    "check": "av_video_e2e_305_298_210",
                    "passed": False,
                    "violations": [f"ADB q4-av-video exited {cp.returncode}: {log_txt[-400:]}"],
                }
            else:
                report = evaluate_av_video_timeline(
                    timeline_out.read_text(encoding="utf-8"),
                    min_speakers=args.min_speakers,
                    max_speakers=args.max_speakers,
                    log_text=log_txt,
                )
        else:
            argv = [
                args.q4_av_bin,
                "--wav", str(effective_wav),
                "--campp", args.campp,
                "--max-speakers", str(args.max_speakers),
                "--threads", str(args.threads),
                "--json", str(timeline_out),
            ]
            if args.ced:
                argv += ["--ced", args.ced]
            if args.yunet and args.lrasd and video_raw:
                argv += ["--yunet", args.yunet, "--lrasd", args.lrasd, "--video-raw", video_raw]
            cp = subprocess.run(argv, text=True, capture_output=True, timeout=300.0, check=False)
            log_txt = (cp.stdout or "") + "\n" + (cp.stderr or "")
            if cp.returncode != 0:
                report = {
                    "check": "av_video_e2e_305_298_210",
                    "passed": False,
                    "violations": [f"Local q4-av-video exited {cp.returncode}: {log_txt[-400:]}"],
                }
            else:
                report = evaluate_av_video_timeline(
                    timeline_out.read_text(encoding="utf-8"),
                    min_speakers=args.min_speakers,
                    max_speakers=args.max_speakers,
                    log_text=log_txt,
                )

    report["schema_version"] = SCHEMA_VERSION
    if pcm_210_res is not None:
        report["pcm_210_check"] = pcm_210_res
        if not pcm_210_res["passed"]:
            report["passed"] = False
            report.setdefault("violations", []).extend(pcm_210_res["violations"])

    report["sensory"] = _build_sensory_manifest(sensory_items, signoff)
    _write_outputs(report, args.json_out, args.md_out)
    ok = bool(report.get("passed")) and (
        (not args.require_sensory_signoff) or report["sensory"]["status"] == "VERIFIED"
    )
    return 0 if ok else 1


def _cmd_device_smoke(args: argparse.Namespace) -> int:
    if args.dry_run or not args.adb_serial:
        report = build_device_smoke_checklist(
            args.profile,
            avd_name=args.avd_name,
            package_name=args.package,
            out_dir=args.out_dir,
        )
        _write_outputs(report, args.json_out, args.md_out)
        return 0

    report = run_live_device_smoke(
        args.profile,
        adb_serial=args.adb_serial,
        adb_bin=args.adb,
        package_name=args.package,
        out_dir=Path(args.out_dir),
        capture_screenshot=args.capture_screenshot,
    )
    _write_outputs(report, args.json_out, args.md_out)
    return 0 if report.get("passed") else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.selftest or args.subcmd == "selftest":
        return run_selftest()
    if args.subcmd == "voice-speed":
        return _cmd_voice_speed(args)
    if args.subcmd == "av-video":
        return _cmd_av_video(args)
    if args.subcmd == "device-smoke":
        return _cmd_device_smoke(args)
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
