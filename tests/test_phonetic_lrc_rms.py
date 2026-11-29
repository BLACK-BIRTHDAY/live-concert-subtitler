# -*- coding: utf-8 -*-
"""Unit tests for scripts/lib_phonetic.py, scripts/lib_lrc.py, and scripts/lib_rms.py."""

from __future__ import annotations

import contextlib
import io
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import lib_lrc
import lib_phonetic
import lib_rms


class TestLibPhonetic(unittest.TestCase):
    def test_sudachi_romaji_furigana_and_particles(self) -> None:
        self.assertEqual(lib_phonetic.simplify_romaji("Shi-chi-tsu-fu!"), "sitituhu")
        # Furigana override replaces kanji base with reading
        self.assertEqual(lib_phonetic.text_to_phonetic("運命(さだめ)"), "sadame")
        self.assertEqual(lib_phonetic.text_to_phonetic("嗚呼"), "a")
        # Sudachi particle readings: は -> wa, へ -> e, を -> o
        ph = lib_phonetic.text_to_phonetic("空は青く海へ手を伸ばす")
        self.assertIn("sorawa", ph)
        self.assertIn("umie", ph)
        self.assertIn("teo", ph)

    def test_digit_preservation(self) -> None:
        p123 = lib_phonetic.text_to_phonetic("1, 2, 3")
        self.assertTrue(len(p123) > 0, f"Expected non-empty phonetic for '1, 2, 3', got {p123!r}")
        self.assertEqual(p123, "itinisan")

        p365 = lib_phonetic.text_to_phonetic("365日")
        self.assertTrue(len(p365) > 0, f"Expected non-empty phonetic for '365日', got {p365!r}")
        self.assertIn("san", p365)

    def test_tokenize_segment_phonetics_dicts_and_objects(self) -> None:
        words_dict = [
            {"word": "空は", "start": 1.0, "end": 1.6, "probability": 0.9},
            {"word": "123", "start": 1.6, "end": 2.2, "prob": 0.8},
        ]
        chars = lib_phonetic.tokenize_segment_phonetics("空は123", words_dict, time_offset=10.0)
        self.assertTrue(len(chars) > 0)
        joined = "".join(c.char for c in chars)
        self.assertIn("sorawa", joined)
        self.assertIn("itinisan", joined)
        self.assertGreaterEqual(chars[0].start, 11.0 - 1e-6)
        self.assertLessEqual(chars[-1].end, 12.2 + 1e-6)

        # Also accepts faster-whisper-like Word objects & respects max_t
        words_obj = [
            SimpleNamespace(word="音楽", start=0.5, end=1.0, probability=0.95),
            SimpleNamespace(word="未来", start=5.0, end=6.0, probability=0.95),
        ]
        clipped = lib_phonetic.tokenize_segment_phonetics("音楽未来", words_obj, max_t=2.0)
        self.assertEqual("".join(c.char for c in clipped), "ongaku")
        self.assertTrue(all(c.end <= 2.0 + 1e-6 for c in clipped))

    def test_anchored_is_hallucination_blocks_noise_and_protects_real_speech(self) -> None:
        # Must block noise tags and outro hallucinations
        for bad in (
            "[拍手]",
            "（音楽）",
            "(laughter)",
            "ご視聴ありがとうございました",
            "Subtitles by Amara.org",
            "MBC News",
            "MBCニュース",
            "ありがとうございました。",
            "お疲れ様でした！",
        ):
            self.assertTrue(lib_phonetic.is_hallucination(bad), f"Should block {bad!r}")

        # Latin words containing MBC must remain safe (ASCII word boundaries)
        for safe_latin in ("AMBC", "MBCD"):
            self.assertFalse(lib_phonetic.is_hallucination(safe_latin), f"Should protect {safe_latin!r}")

        # Must PROTECT real concert speech containing anchored keywords
        for real in (
            "私たちの音楽を聴いてください",
            "本日はお疲れ様でした",
            "拍手が鳴り止まないね",
            "ありがとう、みんな！",
        ):
            self.assertFalse(lib_phonetic.is_hallucination(real), f"Should protect {real!r}")

        # Allowed phrases protect genuine lyric lines (e.g. アーメン)
        self.assertTrue(lib_phonetic.is_hallucination("アーメン"))
        self.assertFalse(lib_phonetic.is_hallucination("アーメン", allowed_phrases=["アーメン"]))

        # Repetitive garbage vs protected target song chants (e.g. "ラララ..." / "ナナナ...")
        chant = "ララ" * 18
        self.assertTrue(lib_phonetic.is_hallucination(chant))
        self.assertFalse(
            lib_phonetic.is_hallucination(chant, target_phonetics=[lib_phonetic.text_to_phonetic("ララララララ")])
        )


class TestLibLrc(unittest.TestCase):
    def test_parse_lrc_multi_timestamp_offset_bom_blanks_and_bilingual_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.lrc"
            content = (
                "\ufeff[offset:+500]\n"
                "[00:01.00]最初の行\n"
                "[00:01.00]第一行翻译\n"
                "[00:05.50][00:25.500]サビのフレーズ\n"
                "[00:10:50]\n"
                "[00:15.00]Hello World\n"
                "[00:15.005]你好世界\n"
                "[00:20.00]明日世界\n"
                "[00:20.00]明日的世界\n"
            )
            p.write_text(content, encoding="utf-8")

            # Default: dedup bilingual, drop blank markers, shift earlier by 0.5s
            entries = lib_lrc.parse_lrc(p)
            self.assertEqual(
                entries,
                [
                    (0.5, "最初の行"),
                    (5.0, "サビのフレーズ"),
                    (14.5, "Hello World"),
                    (19.5, "明日世界"),
                    (25.0, "サビのフレーズ"),
                ],
            )

            # With keep_blank_markers=True: blank marker at 10.5 - 0.5 = 10.0 preserved
            with_blanks = lib_lrc.parse_lrc(p, keep_blank_markers=True)
            self.assertIn((10.0, ""), with_blanks)

            # Negative offset shifts later
            p_neg = Path(td) / "neg.lrc"
            p_neg.write_text("[offset:-500]\n[00:02.00]テスト\n", encoding="utf-8")
            self.assertEqual(lib_lrc.parse_lrc(p_neg), [(2.5, "テスト")])

            # Clamp negative adjusted timestamp to 0.0
            p_clamp = Path(td) / "clamp.lrc"
            p_clamp.write_text("[offset:+5000]\n[00:01.00]早い\n", encoding="utf-8")
            self.assertEqual(lib_lrc.parse_lrc(p_clamp), [(0.0, "早い")])

    def test_resolve_lrc_path_slug_empty_and_lrc_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            concert = Path(td) / "live"
            day1 = concert / "day1"
            (day1 / "research" / "lrc").mkdir(parents=True)
            (concert / "research" / "lrc").mkdir(parents=True)

            # slug="" still finds {ch_id}.lrc
            ch_lrc = day1 / "research" / "lrc" / "ch03.lrc"
            ch_lrc.write_text("[00:01.00]Test\n", encoding="utf-8")
            found = lib_lrc.resolve_lrc_path(day1, "CH3", ch_meta={}, slug="")
            self.assertEqual(found, ch_lrc.resolve())

            # Explicit lrc_file takes precedence over {ch_id}.lrc
            custom = concert / "research" / "lrc" / "explicit_song.lrc"
            custom.write_text("[00:01.00]Explicit\n", encoding="utf-8")
            found2 = lib_lrc.resolve_lrc_path(
                day1, "ch03", ch_meta={"lrc_file": "explicit_song.lrc"}, slug=""
            )
            self.assertEqual(found2, custom.resolve())

            # Zero-byte file is ignored
            empty_lrc = day1 / "research" / "lrc" / "ch04.lrc"
            empty_lrc.write_text("", encoding="utf-8")
            self.assertIsNone(lib_lrc.resolve_lrc_path(day1, "ch04", ch_meta={}, slug=""))


class TestLibRms(unittest.TestCase):
    def test_load_mono_16k_stereo_48k_resample_and_reject(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wav_48k = Path(td) / "stereo_48k.wav"
            sr = 48000
            t = np.arange(sr, dtype=np.float32) / sr
            left = 0.4 * np.sin(2.0 * math.pi * 440.0 * t)
            right = 0.2 * np.sin(2.0 * math.pi * 440.0 * t)
            stereo = np.stack([left, right], axis=1)
            sf.write(str(wav_48k), stereo, sr)

            with self.assertRaises(ValueError):
                lib_rms.load_mono_16k(wav_48k, allow_resample=False)

            with contextlib.redirect_stderr(io.StringIO()):
                y, out_sr = lib_rms.load_mono_16k(wav_48k, allow_resample=True)
            self.assertEqual(out_sr, 16000)
            self.assertEqual(y.ndim, 1)
            self.assertEqual(y.dtype, np.float32)
            self.assertAlmostEqual(len(y), 16000, delta=4)
            # Mono average peak ~0.3
            self.assertAlmostEqual(float(np.max(np.abs(y))), 0.3, delta=0.05)

    def test_frame_at_centered_alignment_zero_shift(self) -> None:
        sr = 16000
        y = np.zeros(sr * 2, dtype=np.float32)
        times, rms_db = lib_rms.compute_rms_envelope(y, sr=sr, hop_sec=0.02, win_sec=0.04)
        self.assertEqual(len(times), len(rms_db))
        self.assertAlmostEqual(float(times[0]), 0.02, places=5)
        for k in range(len(times)):
            self.assertEqual(
                lib_rms.frame_at(float(times[k]), len(times), hop_sec=0.02, win_sec=0.04),
                k,
            )

    def test_compute_bleed_mask_and_span_silence_metrics(self) -> None:
        # 50 frames = 1.0s at 20ms hop
        times = (np.arange(50, dtype=np.float32) * 0.02 + 0.02)
        # Raw mix loud (-10 dB) throughout; vocal stem has bleed (-28 dB -> diff -18 < -14)
        # in first 25 frames, real vocal (-12 dB -> diff -2) in last 25 frames
        raw_db = np.full(50, -10.0, dtype=np.float32)
        voc_db = np.concatenate([np.full(25, -28.0), np.full(25, -12.0)]).astype(np.float32)

        bleed = lib_rms.compute_bleed_mask(voc_db, raw_db)
        self.assertTrue(np.all(bleed[:25]))
        self.assertFalse(np.any(bleed[25:]))

        # Without bleed mask, [0.02, 0.48] looks active (-28 >= -40)
        m_no_bleed = lib_rms.span_silence_metrics(voc_db, times, 0.02, 0.48, db_thresh=-40.0)
        self.assertEqual(m_no_bleed["silent_ratio"], 0.0)

        # With bleed mask, guitar-bleed region is treated as silent & floored to SILENCE_FLOOR_DB
        m_bleed = lib_rms.span_silence_metrics(
            voc_db, times, 0.02, 0.48, db_thresh=-40.0, bleed_mask=bleed
        )
        self.assertEqual(m_bleed["silent_ratio"], 1.0)
        self.assertEqual(m_bleed["p90_db"], lib_rms.SILENCE_FLOOR_DB)

        # Internal gap detection: active [0..10), silent [10..20), active [20..30)
        rms_gap = np.full(30, -15.0, dtype=np.float32)
        rms_gap[10:20] = -60.0
        m_gap = lib_rms.span_silence_metrics(rms_gap, times[:30], 0.02, 0.60, db_thresh=-40.0)
        self.assertAlmostEqual(m_gap["max_internal_gap"], 0.20, places=3)

    def test_split_spans_at_valleys_and_invalid_max_span(self) -> None:
        times = (np.arange(1000, dtype=np.float32) * 0.02 + 0.02)
        rms_db = np.full(1000, -15.0, dtype=np.float32)
        # Carve a clear quiet valley at t=8.0s (frame 399) inside [0, 16]
        rms_db[395:405] = -65.0

        parts = lib_rms.split_spans_at_valleys(
            [(0.0, 16.0)], rms_db, times, max_span=10.0, overlap=0.0
        )
        self.assertEqual(len(parts), 2)
        self.assertAlmostEqual(parts[0][1], 8.0, delta=0.12)
        self.assertAlmostEqual(parts[1][0], parts[0][1], places=5)
        self.assertTrue(all((b - a) <= 10.0 + 1e-6 for a, b in parts))

        # Invalid max_span or negative overlap raises ValueError
        with self.assertRaises(ValueError):
            lib_rms.split_spans_at_valleys([(0.0, 16.0)], rms_db, times, max_span=1.5, overlap=0.15)
        with self.assertRaises(ValueError):
            lib_rms.split_spans_at_valleys([(0.0, 16.0)], rms_db, times, max_span=2.0, overlap=0.5)
        with self.assertRaises(ValueError):
            lib_rms.split_spans_at_valleys([(0.0, 16.0)], rms_db, times, max_span=5.0, overlap=-0.1)


if __name__ == "__main__":
    unittest.main()
