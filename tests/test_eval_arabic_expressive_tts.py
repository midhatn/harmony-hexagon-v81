#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""Unit tests for tools/eval_arabic_expressive_tts.py (zero external dependencies)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "tools"))

import eval_arabic_expressive_tts as ev  # noqa: E402


class TestEvalArabicExpressiveTts(unittest.TestCase):
    def test_selftest_passes(self) -> None:
        self.assertEqual(ev.run_selftest(), 0)

    def test_three_axis_canonical_ordering_and_inline_tag_isolation(self) -> None:
        raw = "<|ar_e:elation|><|ar_s:num|><|ar_d:gulf|>هلا والله <laugh> رمز التحقق 482910"
        parsed, formatted = ev.parse_and_format_ctrl(raw)
        self.assertFalse(parsed["sacred_quran_bypass"])
        self.assertEqual(parsed["dialect"], "gulf")
        self.assertTrue(parsed["careful_num"])
        self.assertEqual(parsed["emotion"], "elation")
        self.assertIn("<laugh>", parsed["body"])
        self.assertEqual(
            formatted,
            "<|ar_d:gulf|><|ar_s:num|><|ar_e:elation|>هلا والله <laugh> رمز التحقق 482910",
        )

    def test_sacred_quran_hard_bypass(self) -> None:
        cases = [
            "<|ar_d:egy|><|ar_e:anger|>بِسْمِ ٱللَّهِ ٱلرَّحْمَٰنِ ٱلرَّحِيمِ",
            "<|ar_d:gulf|><|ar_s:num|><|ar_e:surprise|>﴿قُلْ هُوَ اللَّهُ أَحَدٌ﴾",
            "<|ar_d:mag|><|ar_e:sadness|>قال تعالى في سورة الإخلاص",
        ]
        for raw in cases:
            parsed, formatted = ev.parse_and_format_ctrl(raw)
            self.assertTrue(parsed["sacred_quran_bypass"], raw)
            self.assertNotIn("<|ar_", formatted)
            self.assertEqual(formatted, parsed["body"])

    def test_arabic_wer_cer_normalization(self) -> None:
        we, rw, ce, rc = ev.compute_wer_cer(
            "مَرْحَبًا بِكُمْ، السَّاعَةُ ١٤:٣٥.",
            "مرحبا بكم الساعه 14:35",
        )
        self.assertEqual(we, 0)
        self.assertEqual(ce, 0)
        self.assertGreater(rw, 0)
        self.assertGreater(rc, 0)

    def test_wav_hygiene_detects_clipping_and_passes_clean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clean = Path(tmp) / "clean.wav"
            clipped = Path(tmp) / "clipped.wav"
            ev._write_synthetic_test_wav(clean, amp=0.25)
            ev._write_synthetic_test_wav(clipped, amp=1.35)
            hm_clean = ev.inspect_wav_hygiene(clean)
            hm_clip = ev.inspect_wav_hygiene(clipped)
            self.assertTrue(hm_clean.passed, hm_clean.issues)
            self.assertEqual(hm_clean.clipped_samples, 0)
            self.assertFalse(hm_clip.passed)
            self.assertGreater(hm_clip.clipped_samples, 0)

    def test_prompt_suite_coverage(self) -> None:
        prompts = ev.build_clean_room_prompt_suite()
        dialects_seen = {p["dialect"] for p in prompts if p["pillar"] == "intelligibility"}
        self.assertEqual(dialects_seen, set(ev.DIALECTS))
        num_cats_seen = {p["category"] for p in prompts if p["pillar"] == "careful_number"}
        self.assertEqual(num_cats_seen, set(ev.NUM_CATEGORIES))
        emotions_seen = {p["pair_a"] for p in prompts if p["pillar"] == "emotion_swap"}
        self.assertEqual(emotions_seen, set(ev.EMOTIONS[1:]))
        sensory_count = sum(1 for p in prompts if p.get("sensory_qa"))
        self.assertGreaterEqual(sensory_count, ev.GATE_MIN_SENSORY_CLIPS)


if __name__ == "__main__":
    unittest.main()
