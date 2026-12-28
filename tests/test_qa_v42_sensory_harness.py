#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""Unit tests for tools/qa_v42_sensory_harness.py (Harmony v4.2 E2E QA & #2819)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import qa_v42_sensory_harness as qa  # noqa: E402


def _make_speech_like_wav(
    path: Path,
    active_sec: float,
    *,
    pad_sec: float = 0.25,
    sr: int = 16000,
    amp: float = 0.35,
    sw: int = 2,
    channels: int = 1,
) -> Path:
    n_pad = int(sr * pad_sec)
    n_act = int(sr * active_sec)
    samples = [0.0] * n_pad
    for i in range(n_act):
        t = i / float(sr)
        samples.append(amp * (0.6 * math.sin(2.0 * math.pi * 260.0 * t) + 0.4 * math.sin(2.0 * math.pi * 780.0 * t)))
    samples.extend([0.0] * n_pad)
    return qa.write_pcm_wav(path, samples, sample_rate=sr, sample_width_bytes=sw, channels=channels)


class TestVoiceSpeedRegression204(unittest.TestCase):
    def test_linear_scaling_passes_and_speed_squared_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            base_active = 4.0

            # Linear 1/s scaling (with fixed 0.25s leading/trailing silence padding!)
            lin_map = {
                s: qa.inspect_wav_file(_make_speech_like_wav(tmp / f"lin_{s}.wav", base_active / s, pad_sec=0.25))
                for s in (0.8, 1.0, 1.3)
            }
            res_lin = qa.evaluate_speed_regression(lin_map)
            self.assertTrue(res_lin["quantitative_passed"], res_lin["violations"])
            self.assertFalse(res_lin["speed_squared_detected"])

            # Buggy #204 speed-squared 1/s^2 scaling -> MUST fail and flag speed^2!
            sq_map = {
                s: qa.inspect_wav_file(_make_speech_like_wav(tmp / f"sq_{s}.wav", base_active / (s * s), pad_sec=0.25))
                for s in (0.8, 1.0, 1.3)
            }
            res_sq = qa.evaluate_speed_regression(sq_map)
            self.assertFalse(res_sq["quantitative_passed"])
            self.assertTrue(res_sq["speed_squared_detected"])
            self.assertTrue(any("SPEED_SQUARED_REGRESSION (#204)" in v for v in res_sq["violations"]))

    def test_voice_speed_cli_and_sensory_signoff_gate_2819(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            w08 = _make_speech_like_wav(tmp / "s08.wav", 5.0)
            w10 = _make_speech_like_wav(tmp / "s10.wav", 4.0)
            w13 = _make_speech_like_wav(tmp / "s13.wav", 4.0 / 1.3)
            j_out = tmp / "vs.json"

            # Without --require-sensory-signoff -> quant PASS (rc=0), sensory REQUIRED
            rc = qa.main([
                "voice-speed",
                "--wav-map", f"0.8={w08}", f"1.0={w10}", f"1.3={w13}",
                "--json-out", str(j_out),
            ])
            self.assertEqual(rc, 0)
            rep = json.loads(j_out.read_text(encoding="utf-8"))
            self.assertEqual(rep["sensory"]["status"], "REQUIRED_DIRECT_SENSORY_INSPECTION")

            # With --require-sensory-signoff and NO signoff file -> rc=1 (enforces #2819!)
            rc_req = qa.main([
                "voice-speed",
                "--wav-map", f"0.8={w08}", f"1.0={w10}", f"1.3={w13}",
                "--require-sensory-signoff",
            ])
            self.assertEqual(rc_req, 1)

            # With explicit #2819 listening signoff -> rc=0 and status == VERIFIED
            signoff_p = tmp / "signoff.json"
            signoff_p.write_text(
                json.dumps({
                    "artifacts": [
                        {"path": str(w08), "heard_ok": True, "verbatim_notes": "Clear natural 0.8x pace, zero artifacts"},
                        {"path": str(w10), "heard_ok": True, "verbatim_notes": "Clear natural 1.0x baseline"},
                        {"path": str(w13), "heard_ok": True, "verbatim_notes": "Brisk natural 1.3x, not chipmunk 1.69x"},
                    ]
                }),
                encoding="utf-8",
            )
            rc_signed = qa.main([
                "voice-speed",
                "--wav-map", f"0.8={w08}", f"1.0={w10}", f"1.3={w13}",
                "--sensory-signoff", str(signoff_p),
                "--require-sensory-signoff",
                "--json-out", str(j_out),
            ])
            self.assertEqual(rc_signed, 0)
            rep2 = json.loads(j_out.read_text(encoding="utf-8"))
            self.assertEqual(rep2["sensory"]["status"], "VERIFIED")


class TestAvVideoAndPcm210(unittest.TestCase):
    def test_pcm_16_24_32bit_mono_and_stereo_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            res = qa.verify_pcm_bitdepth_roundtrip(tmp)
            self.assertTrue(res["passed"], res["violations"])
            self.assertTrue(res["long_max_window_clamp_ok"])
            self.assertEqual([b["bit_depth"] for b in res["bitdepths"]], [16, 24, 32])

            # Also verify 24-bit stereo downmix
            st_wav = _make_speech_like_wav(tmp / "stereo24.wav", 0.5, pad_sec=0.0, sw=3, channels=2)
            m = qa.inspect_wav_file(st_wav)
            self.assertTrue(m.valid_header)
            self.assertEqual(m.bit_depth, 24)
            self.assertEqual(m.channels, 2)
            self.assertGreater(m.rms_dbfs, -25.0)

    def test_av_video_timeline_305_and_298_checks(self) -> None:
        good = {
            "duration_ms": 14000,
            "n_speakers": 2,
            "noise_floor_db": -50.2,
            "turns": [
                {
                    "start_ms": 0, "end_ms": 3400, "speaker_id": 1, "speech_prob": 0.95,
                    "rms_db": -16.1, "snr_db": 28.0, "z_score": 0.3, "snr_suppressed": False,
                    "delivery": "normal", "events": "", "visual_pos": "left", "visual_x_pct": 25,
                    "visual_margin": 0.81,
                    "formatted": "[00:00-00:03 | Speaker 1 (left, x=25%) | prosody: normal (28.0 dB)]",
                },
                {
                    "start_ms": 3800, "end_ms": 8200, "speaker_id": 2, "speech_prob": 0.93,
                    "rms_db": -17.0, "snr_db": 27.2, "z_score": 0.1, "snr_suppressed": False,
                    "delivery": "normal", "events": "", "visual_pos": "right", "visual_x_pct": 75,
                    "visual_margin": 0.77,
                    "formatted": "[00:04-00:08 | Speaker 2 (right, x=75%) | prosody: normal (27.2 dB)]",
                },
            ],
            "windows": [],
            "events": [{"start_ms": 1000, "end_ms": 2000, "class_id": 0, "label": "Speech", "score": 0.96, "is_alert": False}],
            "bursts": [{"speaker_id": 1, "abstained": False, "x_pct": 25, "active_score": 0.85, "margin": 0.6}],
        }
        ev = qa.evaluate_av_video_timeline(json.dumps(good), log_text="I/q4_av_video: done")
        self.assertTrue(ev["passed"], ev["violations"])
        self.assertEqual(ev["distinct_turn_speakers"], [1, 2])

        # #305 raw NaN JSON rejected
        self.assertFalse(qa.evaluate_av_video_timeline('{"duration_ms": 1000, "n_speakers": 2, "noise_floor_db": NaN, "turns": []}')["passed"])

        # #305 truncated formatted string caught
        bad_fmt = json.loads(json.dumps(good))
        bad_fmt["turns"][0]["formatted"] = "[00:00-00:03 | Speaker 1 (trun"
        self.assertFalse(qa.evaluate_av_video_timeline(json.dumps(bad_fmt))["passed"])

        # #298 CheckJNI / SIGABRT logcat caught
        ev_jni = qa.evaluate_av_video_timeline(
            json.dumps(good),
            log_text="F/libc: Fatal signal 6 (SIGABRT)\nJNI DETECTED ERROR IN APPLICATION",
        )
        self.assertFalse(ev_jni["passed"])
        self.assertTrue(any("#298" in v for v in ev_jni["violations"]))

    def test_av_video_cli_verify_json_with_pcm210(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            tl_p = tmp / "timeline.json"
            tl_p.write_text(
                json.dumps({
                    "duration_ms": 8000,
                    "n_speakers": 2,
                    "noise_floor_db": -48.0,
                    "turns": [
                        {"start_ms": 0, "end_ms": 3500, "speaker_id": 1, "formatted": "[00:00-00:04 | Speaker 1]"},
                        {"start_ms": 4000, "end_ms": 7800, "speaker_id": 2, "formatted": "[00:04-00:08 | Speaker 2]"},
                    ],
                }),
                encoding="utf-8",
            )
            rc = qa.main([
                "av-video",
                "--verify-json", str(tl_p),
                "--run-pcm-210-check",
                "--out-dir", str(tmp / "out"),
            ])
            self.assertEqual(rc, 0)

    def test_extract_video_clip_ffmpeg_mock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fake_mp4 = tmp / "bilingual_2spk.mp4"
            fake_mp4.write_bytes(b"ftypmp42")

            def fake_ffmpeg(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
                out_p = Path(cmd[-1])
                if out_p.suffix == ".wav":
                    _make_speech_like_wav(out_p, 0.5)
                elif out_p.suffix == ".png":
                    qa.write_minimal_png(out_p, 4, 4, bytes(4 * 4 * 3))
                else:
                    out_p.write_bytes(bytes(16 * 16 * 3 * 25))
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with mock.patch.object(subprocess, "run", side_effect=fake_ffmpeg):
                wav_p, raw_spec, png_p = qa.extract_video_clip_for_av(
                    fake_mp4, tmp / "ex", width=16, height=16, fps=25, ffmpeg_bin="ffmpeg"
                )
            self.assertTrue(wav_p.is_file())
            self.assertTrue(raw_spec.startswith("16x16x3:"))
            self.assertTrue(png_p.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))


class TestDeviceSmokeChecklists(unittest.TestCase):
    def test_dry_run_checklists_have_zero_hardcoded_serials(self) -> None:
        for prof in ("8gb-emulator", "12gb-emulator", "flagship-sm8850"):
            chk = qa.build_device_smoke_checklist(prof)
            md = qa.render_markdown_report(chk)
            self.assertIn("<DEVICE_SERIAL>", md)
            self.assertIn("profile_harmony_mem.py", md)
            self.assertIn("#2819", md)
            if prof == "8gb-emulator":
                self.assertEqual(chk["avd_name"], "harmony_8gb")
                self.assertFalse(chk["requires_fastrpc_cdsp"])
            if prof == "flagship-sm8850":
                self.assertTrue(chk["requires_fastrpc_cdsp"])

    def test_permission_audit_and_mocked_live_smoke(self) -> None:
        good_perms = (
            "requested permissions:\n"
            "  android.permission.INTERNET\n"
            "  android.permission.RECORD_AUDIO\n"
            "  android.permission.FOREGROUND_SERVICE\n"
            "  com.android.alarm.permission.SET_ALARM\n"
            "  com.harmony.qwen4.DYNAMIC_RECEIVER_NOT_EXPORTED_PERMISSION\n"
            "install permissions:\n"
        )
        pa = qa.audit_android_permissions(good_perms)
        self.assertTrue(pa["passed"])
        self.assertEqual(pa["forbidden_count"], 0)
        self.assertEqual(pa["requested_count"], 5)
        self.assertIn("com.android.alarm.permission.SET_ALARM", pa["requested_permissions"])
        self.assertIn(
            "com.harmony.qwen4.DYNAMIC_RECEIVER_NOT_EXPORTED_PERMISSION",
            pa["requested_permissions"],
        )

        bad_perms = (
            "requested permissions:\n"
            "  android.permission.MANAGE_EXTERNAL_STORAGE\n"
            "  android.permission.FOREGROUND_SERVICE_MEDIA_PROJECTION\n"
            "  android.permission.FOREGROUND_SERVICE_MICROPHONE\n"
        )
        pb = qa.audit_android_permissions(bad_perms)
        self.assertFalse(pb["passed"])
        self.assertEqual(pb["forbidden_count"], 3)

        def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[Any]:
            joined = " ".join(cmd)
            if "dumpsys package" in joined:
                return subprocess.CompletedProcess(cmd, 0, good_perms, "")
            return subprocess.CompletedProcess(
                cmd,
                0,
                "MODEL=sdk_gphone64_x86_64\nSDK=36\nRELEASE=16\nSOC=\nABI=x86_64\n"
                "CDSP=ABSENT\nMemTotal: 8000000 kB\nMemAvailable: 5400000 kB\n"
                "SwapTotal: 0 kB\nSwapFree: 0 kB\n===PKGS===\npackage:com.harmony.qwen4\n",
                "",
            )

        with mock.patch.object(subprocess, "run", side_effect=fake_run):
            live_ok = qa.run_live_device_smoke("8gb-emulator", adb_serial="emulator-5558")
            self.assertTrue(live_ok["passed"], live_ok["violations"])

            # Running flagship-sm8850 profile against an emulator lacking CDSP + <10 GiB RAM MUST fail!
            live_fail = qa.run_live_device_smoke("flagship-sm8850", adb_serial="emulator-5558")
            self.assertFalse(live_fail["passed"])
            self.assertTrue(any("fastrpc-cdsp" in v for v in live_fail["violations"]))

    def test_selftest_passes(self) -> None:
        self.assertEqual(qa.main(["selftest"]), 0)


if __name__ == "__main__":
    unittest.main()
