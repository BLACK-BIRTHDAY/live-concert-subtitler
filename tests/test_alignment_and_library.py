# -*- coding: utf-8 -*-
"""Unit tests for fast_lrc_check, align_lyrics, align_mc, and library_manager."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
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

import align_lyrics
import align_mc
import fast_lrc_check
import lcs_common
import library_manager


def _write_tone_wav(path: Path, dur_sec: float, active_spans: list[tuple[float, float]], sr: int = 16000, amp: float = 0.25) -> None:
    n = int(round(dur_sec * sr))
    y = np.zeros(n, dtype=np.float32)
    t = np.arange(n, dtype=np.float32) / float(sr)
    tone = (amp * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    for a, b in active_spans:
        i0 = max(0, int(round(a * sr)))
        i1 = min(n, int(round(b * sr)))
        y[i0:i1] = tone[i0:i1]
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y, sr)


class _MockProbeWhisper:
    """Deterministic mock Faster-Whisper model emitting scheduled lyrics within requested slice."""

    def __init__(self, scheduled: list[tuple[float, float, str]]) -> None:
        self._scheduled = scheduled
        self.calls: list[tuple[int, float]] = []

    def transcribe(self, audio: np.ndarray, **kwargs):
        # Match audio length to reconstruct slice? Wait: transcribe_probe_slice passes y[i0:i1].
        # We embed a tiny tag or infer slice? Even simpler: match via call order or sample fingerprint!
        dur = len(audio) / 16000.0
        self.calls.append((len(audio), dur))
        # Use DC offset encoded in sample 0 (impossible in real audio, clean here) to locate exact t0!
        # Fallback: 0.0 if not encoded.
        raise NotImplementedError


class TestFastLrcCheck(unittest.TestCase):
    def test_empty_and_header_only_lrc_no_index_error(self) -> None:
        y = np.zeros(16000 * 30, dtype=np.float32)
        res_empty = fast_lrc_check.evaluate_chapter(
            None, "ch01", "empty_song", y, 16000, [], using_vocals_wav=True, live_dur=30.0
        )
        self.assertFalse(res_empty["fast_lrc_eligible"])
        self.assertEqual(res_empty["reason"], "too_few_lrc_lines")

        header_only = [(5.0, ""), (10.0, "   ")]
        res_hdr = fast_lrc_check.evaluate_chapter(
            None, "ch01", "hdr_only", y, 16000, header_only, using_vocals_wav=True, live_dur=30.0
        )
        self.assertFalse(res_hdr["fast_lrc_eligible"])
        self.assertEqual(res_hdr["reason"], "too_few_lrc_lines")

    def test_contract_4a_missing_vocals_wav_rejected(self) -> None:
        y = np.zeros(16000 * 40, dtype=np.float32)
        entries = [(float(i * 4 + 2), f"テスト歌詞{i}番目") for i in range(8)]
        res = fast_lrc_check.evaluate_chapter(
            None, "ch02", "no_voc", y, 16000, entries, using_vocals_wav=False, live_dur=40.0
        )
        self.assertFalse(res["fast_lrc_eligible"])
        self.assertEqual(res["reason"], "missing_vocals_wav")
        self.assertFalse(res["rms_gate_applied"])
        self.assertFalse(res["rms_gate_passed"])

    def test_eff_dur_truncates_post_song_mc(self) -> None:
        sr = 16000
        # 60s audio total, but live_dur=30.0s; song vocals in [2..27s], loud post-song MC in [34..56s]
        entries = [
            (2.0, "あおいそらへむかって"),
            (6.0, "ひかりのなかかけだす"),
            (10.0, "こころのおとひびかせ"),
            (14.0, "みらいのドアをあける"),
            (18.0, "きみとふたりあるこう"),
            (22.0, "なみだふいてわらおう"),
            (25.0, "ずっとそばにいるから"),
        ]
        n = sr * 60
        t = np.arange(n, dtype=np.float32) / float(sr)
        y = np.zeros(n, dtype=np.float32)
        tone = (0.3 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
        for ts, _ in entries:
            y[int(ts * sr) : int((ts + 2.8) * sr)] = tone[int(ts * sr) : int((ts + 2.8) * sr)]
        # Huge 22s post-song MC outside LRC span: would FAIL Gate 4 if NOT truncated to live_dur=30.0!
        y[int(34.0 * sr) : int(56.0 * sr)] = tone[int(34.0 * sr) : int(56.0 * sr)]

        orig_transcribe = fast_lrc_check.transcribe_probe_slice

        def fake_transcribe(model, y_in, sr_in, live_center, to_ph=fast_lrc_check._lib_to_ph, win_sec=15.0, **kw):
            # Confirm evaluate_chapter truncated y_in to live_dur=30.0s!
            self.assertLessEqual(len(y_in), int(30.0 * sr_in) + 1)
            t0 = max(0.0, live_center - win_sec * 0.5)
            t1 = min(len(y_in) / float(sr_in), live_center + win_sec * 0.5)
            chars, times = [], []
            for ts, txt in entries:
                if t0 - 0.5 <= ts <= t1:
                    ph = to_ph(txt)
                    for ci, ch in enumerate(ph):
                        chars.append(ch)
                        times.append(ts + ci * 0.12)
            return t0, t1, "".join(chars), times

        fast_lrc_check.transcribe_probe_slice = fake_transcribe
        try:
            res = fast_lrc_check.evaluate_chapter(
                None, "ch03", "trunc_mc", y, sr, entries, using_vocals_wav=True, live_dur=30.0, studio_dur=30.0
            )
            self.assertTrue(res["fast_lrc_eligible"], f"Expected eligible after eff_dur truncation, got {res}")
            self.assertTrue(res["rms_gate_passed"])
            self.assertAlmostEqual(res["median_offset_sec"], 0.0, delta=0.15)
        finally:
            fast_lrc_check.transcribe_probe_slice = orig_transcribe

    def test_best_subseq_match_onset_extrapolation_and_stale_best_t_guard(self) -> None:
        # Query has 4-char prefix "abcd" missed in ASR target; target starts at "efghijkl" @ t=10.4s (0.1s/char)
        query = "abcdefghijkl"
        target_chars = "xxxxefghijklzzzz"
        target_times = [10.0 + 0.1 * i for i in range(len(target_chars))]
        sim, est_t = fast_lrc_check.best_subseq_match(query, target_chars, target_times)
        self.assertGreater(sim, 0.55)
        self.assertIsNotNone(est_t)
        # idx_first = 4 -> t_first = 10.4; first_b.a = 4; sec_per_char = 0.1 -> est_t = 10.0
        self.assertAlmostEqual(est_t, 10.0, delta=0.05)

        # Stale best_t guard: no matching block of size >= 2 -> must return (0.0, None)
        sim_bad, t_bad = fast_lrc_check.best_subseq_match("acegikmo", "axcxexgxixkxmxox", [float(i) for i in range(16)])
        self.assertEqual(sim_bad, 0.0)
        self.assertIsNone(t_bad)

    def test_fft_negative_lag_no_circular_aliasing(self) -> None:
        hop = 0.02
        live_dur = 26.0
        n_frames = int(live_dur / hop)
        # LRC starts at 2.0s; true_off = -2.6s -> true lag = 2.0 + (-2.6) = -0.6s (genuinely negative lag!)
        # Include blank phrase-end markers so sub_mask spans match exact active durations.
        entries = [
            (2.0, "line_one_vocal"),
            (3.8, ""),
            (6.0, "line_two_vocal"),
            (7.8, ""),
            (10.0, "line_three_voc"),
            (11.8, ""),
            (14.0, "line_four_voca"),
            (15.8, ""),
            (18.0, "line_five_voca"),
            (19.8, ""),
            (22.0, "line_six_vocal"),
            (23.8, ""),
        ]
        true_off = -2.6
        active = np.zeros(n_frames, dtype=bool)
        for i in range(0, len(entries), 2):
            ts, te = entries[i][0] + true_off, entries[i + 1][0] + true_off
            f0 = max(0, int(round(ts / hop)))
            f1 = min(n_frames, int(round(te / hop)))
            if f1 > f0:
                active[f0:f1] = True
        peaks = fast_lrc_check.fft_estimate_offsets(active, hop, entries, live_dur, top_k=3)
        self.assertTrue(len(peaks) >= 1)
        self.assertAlmostEqual(peaks[0][0], true_off, delta=0.15)


class TestAlignLyrics(unittest.TestCase):
    def test_enforce_monotonic_bounds_near_max_t_and_k0(self) -> None:
        # Case 1: Single cue k==0 degenerate at max_t
        single = [[10.0004, 10.0004, 0.9, "m"]]
        align_lyrics._enforce_monotonic_bounds(single, max_t=10.0004)
        self.assertGreater(single[0][1], single[0][0])
        self.assertLessEqual(single[0][1], 10.0)

        # Case 2: Multiple cues packed past max_t trigger integer-ms tail back-shift
        packed = [
            [9.95, 10.20, 0.9, "m"],
            [9.98, 10.30, 0.9, "m"],
            [10.00, 10.40, 0.9, "m"],
            [10.01, 10.50, 0.9, "m"],
        ]
        align_lyrics._enforce_monotonic_bounds(packed, max_t=10.0009)
        for k, row in enumerate(packed):
            self.assertGreaterEqual(row[0], 0.0)
            self.assertGreater(row[1], row[0])
            self.assertLessEqual(row[1], 10.0)
            if k > 0:
                self.assertGreaterEqual(row[0], packed[k - 1][1])

    def test_bleed_mask_and_silence_thresh_active_in_rms_refinement(self) -> None:
        n = 500  # 10.0s at 20ms hop
        times = (np.arange(n, dtype=np.float32) * 0.02 + 0.02)
        rms_db = np.full(n, -60.0, dtype=np.float32)
        # Vocal active [1.0, 2.5], then guitar bleed [2.5, 5.5] at -24 dB
        rms_db[50:125] = -14.0
        rms_db[125:275] = -24.0

        bleed_true = np.zeros(n, dtype=bool)
        bleed_true[125:275] = True

        env_with_bleed = align_lyrics.VocalEnvelope(
            times=times,
            rms_db=rms_db,
            duration=10.0,
            hop_sec=0.02,
            p95_db=-14.0,
            active_thresh=-29.0,
            onset_thresh=-32.0,
            silence_thresh=-32.0,
            bleed_mask=bleed_true,
        )
        env_no_bleed = align_lyrics.VocalEnvelope(
            times=times,
            rms_db=rms_db,
            duration=10.0,
            hop_sec=0.02,
            p95_db=-14.0,
            active_thresh=-29.0,
            onset_thresh=-32.0,
            silence_thresh=-32.0,
            bleed_mask=np.zeros(n, dtype=bool),
        )
        # Span ends right at 2.5s while bleed continues to 5.5s
        r_bleed = align_lyrics.refine_boundaries_with_rms([(1.0, 2.5, 0.9, "asr")], env_with_bleed, 10.0)
        r_no_bleed = align_lyrics.refine_boundaries_with_rms([(1.0, 2.5, 0.9, "asr")], env_no_bleed, 10.0)
        # With bleed_mask active, vocal hold does NOT extend into guitar bleed
        self.assertLess(r_bleed[0][1], 2.85)
        # Without bleed_mask, -24 dB looks like active vocal and extends past 3.5s
        self.assertGreater(r_no_bleed[0][1], 3.5)

    def test_align_song_chapter_sfx_short_gap_live_omitted_and_raw_asr_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            (proj / "audio" / "vocals_16k").mkdir(parents=True)
            (proj / "audio" / "chapters_16k").mkdir(parents=True)
            (proj / "align" / "asr").mkdir(parents=True)
            (proj / "translations").mkdir(parents=True)

            # 12s vocals & raw WAV: line 0 at [1.0, 3.0], gap [3.0, 3.32] (0.32s -> i1-i0 <= win!), line 2 at [3.32, 5.5], whisper raw at [7.5, 9.0]
            _write_tone_wav(
                proj / "audio" / "vocals_16k" / "ch01_vocals.wav",
                12.0,
                [(1.0, 2.9), (3.4, 5.5)],
            )
            _write_tone_wav(
                proj / "audio" / "chapters_16k" / "ch01.wav",
                12.0,
                [(1.0, 2.9), (3.4, 5.5), (7.5, 9.0)],
            )

            # Bilingual JSON with 4 lines: idx 1 is live_omitted; sfx_event sits between idx 0 and idx 2
            bilingual = {
                "chapter": "ch01",
                "slug": "test_song",
                "title_ja": "テスト曲",
                "title_zh": "测试曲",
                "lines": [
                    {"idx": 0, "ja": "あおいそらへ", "zh": "向着蓝天"},
                    {"idx": 1, "ja": "しょうりゃくされたぎょう", "zh": "被省略的行"},
                    {"idx": 2, "ja": "ひかりのなかへ", "zh": "向着光中"},
                    {"idx": 3, "ja": "ささやきのこえ", "zh": "低语之声"},
                ],
                "sfx_events": [
                    {"after_idx": 0, "before_idx": 2, "label": "clink"}
                ],
            }
            lcs_common.atomic_write_json(proj / "translations" / "ch01_bilingual.json", bilingual)

            # Vocal ASR has line 0, short 0.5s vocal segment [2.0, 2.5], and line 2
            asr_data = {
                "segments": [
                    {
                        "start": 1.0,
                        "end": 2.9,
                        "text": "あおいそらへ",
                        "avg_logprob": -0.2,
                        "words": [{"word": "あおいそらへ", "start": 1.0, "end": 2.9, "probability": 0.95}],
                    },
                    {
                        "start": 2.0,
                        "end": 2.5,
                        "text": "え",
                        "avg_logprob": -0.2,
                        "words": [{"word": "え", "start": 2.0, "end": 2.5, "probability": 0.9}],
                    },
                    {
                        "start": 3.4,
                        "end": 5.5,
                        "text": "ひかりのなかへ",
                        "avg_logprob": -0.2,
                        "words": [{"word": "ひかりのなかへ", "start": 3.4, "end": 5.5, "probability": 0.95}],
                    },
                ]
            }
            lcs_common.atomic_write_json(proj / "align" / "asr" / "ch01_asr.json", asr_data)

            # Raw ASR has: (a) duplicate overlapping the 0.5s vocal seg [2.0, 2.5] -> MUST be filtered out!
            #              (b) quiet non-overlapping whisper at [7.5, 9.0] -> MUST be admitted & match idx 3!
            raw_asr_data = {
                "segments": [
                    {
                        "start": 2.05,
                        "end": 2.45,
                        "text": "ちょうふくノイズてきすと",
                        "avg_logprob": -0.2,
                        "words": [{"word": "ちょうふくノイズてきすと", "start": 2.05, "end": 2.45, "probability": 0.9}],
                    },
                    {
                        "start": 7.5,
                        "end": 9.0,
                        "text": "ささやきのこえ",
                        "avg_logprob": -0.2,
                        "words": [{"word": "ささやきのこえ", "start": 7.5, "end": 9.0, "probability": 0.92}],
                    },
                ]
            }
            lcs_common.atomic_write_json(proj / "align" / "asr" / "ch01_raw_asr.json", raw_asr_data)

            manifest = {
                "chapters": [
                    {"chapter_id": "ch01", "type": "song", "slug": "test_song", "start_sec": 0.0, "duration_sec": 12.0}
                ]
            }
            lcs_common.atomic_write_json(proj / "audio" / "manifest.json", manifest)

            align_lyrics.configure_project(proj)
            # Force idx 0 end=3.00 and idx 2 start=3.32 via span_overrides so t_b - t_a = 0.32 (>0.3),
            # while (t_b - 0.15) - (t_a + 0.15) = 0.02s <= win (0.05s) -> tests P0 short-gap SFX guard!
            overrides = {
                "ch01": {
                    "live_omitted": [1],
                    "span_overrides": {
                        "0": {"rel_start": 1.0, "rel_end": 3.0},
                        "2": {"rel_start": 3.32, "rel_end": 5.5},
                    },
                }
            }
            rep = align_lyrics.align_song_chapter(manifest["chapters"][0], overrides)
            out = lcs_common.read_json(proj / "align" / "ch01_aligned.json")

            # live_omitted line excluded pre-DP and marked cleanly
            by_idx = {ln["idx"]: ln for ln in out["lines"]}
            self.assertTrue(by_idx[1].get("live_omitted"))
            self.assertIsNone(by_idx[1]["rel_start"])
            self.assertEqual(by_idx[1]["method"], "live_omitted")

            # Short-gap SFX event completed without np.argmax ValueError
            self.assertEqual(len(out["sfx_events"]), 1)
            self.assertEqual(out["sfx_events"][0]["method"], "sfx_acoustic_transient")

            # Non-overlapping raw ASR matched line 3 around [7.5, 9.0]; overlapping <1s raw seg filtered out
            self.assertIsNotNone(by_idx[3]["rel_start"])
            self.assertAlmostEqual(by_idx[3]["rel_start"], 7.5, delta=0.5)
            unclaimed_texts = [u["text"] for u in rep["unclaimed_asr"]]
            self.assertNotIn("ちょうふくノイズてきすと", unclaimed_texts)


class TestAlignMc(unittest.TestCase):
    def test_load_mc_whisper_words_precedence_and_ch_start_offset(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            (proj / "audio" / "mc_asr").mkdir(parents=True)
            (proj / "mc_asr").mkdir(parents=True)
            lcs_common.atomic_write_json(proj / "audio" / "manifest.json", {"chapters": []})

            # Write both <proj>/mc_asr and <proj>/audio/mc_asr -> <proj>/mc_asr MUST win!
            lcs_common.atomic_write_json(
                proj / "audio" / "mc_asr" / "MC1_whisper_mc.json",
                {"segments": [{"words": [{"start": 1.0, "end": 2.0, "word": "old"}]}]},
            )
            lcs_common.atomic_write_json(
                proj / "mc_asr" / "MC1_whisper_mc.json",
                {"segments": [{"words": [{"start": 1.0, "end": 2.0, "word": "canonical"}]}]},
            )
            align_mc.configure_mc_project(proj)
            ch_map = {"ch05": {"start_sec": 500.0}}

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                words, loaded_p = align_mc.load_mc_whisper_words(
                    {"mc_id": "MC1", "chapter_id": "ch05", "abs_start_sec": 530.0},
                    ch_map,
                )
            self.assertEqual(loaded_p, (proj / "mc_asr" / "MC1_whisper_mc.json").resolve())
            self.assertEqual(words[0][2], "canonical")
            self.assertAlmostEqual(words[0][0], 531.0, places=3)

            # Chapter-relative {ch_id}_whisper_mc.json MUST use chapters[] start_sec (500.0), NOT seg abs_start (530.0)!
            lcs_common.atomic_write_json(
                proj / "mc_asr" / "ch05_whisper_mc.json",
                {"segments": [{"words": [{"start": 35.0, "end": 36.0, "word": "ch_rel"}]}]},
            )
            with contextlib.redirect_stdout(buf):
                words_ch, loaded_ch = align_mc.load_mc_whisper_words(
                    {"mc_id": "MC2", "chapter_id": "ch05", "abs_start_sec": 530.0},
                    ch_map,
                )
            self.assertEqual(loaded_ch, (proj / "mc_asr" / "ch05_whisper_mc.json").resolve())
            self.assertAlmostEqual(words_ch[0][0], 535.0, places=3)

    def test_enforce_global_mc_bounds_near_master_max_cs(self) -> None:
        orig_max = align_mc.MASTER_MAX_CS
        align_mc.MASTER_MAX_CS = 100.0
        try:
            # Multi-cue finale packed against MASTER_MAX_CS
            rows = [
                {"abs_start": 99.80, "abs_end": 100.50, "_win_start": 90.0, "_win_end": 100.0},
                {"abs_start": 99.90, "abs_end": 100.60, "_win_start": 90.0, "_win_end": 100.0},
                {"abs_start": 99.99, "abs_end": 100.80, "_win_start": 90.0, "_win_end": 100.0},
            ]
            align_mc._enforce_global_mc_bounds(rows)
            for i, r in enumerate(rows):
                self.assertGreater(r["abs_end"], r["abs_start"])
                self.assertLessEqual(r["abs_end"], 100.0)
                if i > 0:
                    self.assertGreaterEqual(r["abs_start"], rows[i - 1]["abs_end"])

            # Single cue j==0 at MASTER_MAX_CS
            one = [{"abs_start": 100.0, "abs_end": 100.2, "_win_start": 95.0, "_win_end": 100.0}]
            align_mc._enforce_global_mc_bounds(one)
            self.assertGreater(one[0]["abs_end"], one[0]["abs_start"])
            self.assertLessEqual(one[0]["abs_end"], 100.0)
        finally:
            align_mc.MASTER_MAX_CS = orig_max

    def test_resolve_mc_audio_mc1_vs_mc10_boundary_and_keyed_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            clips = proj / "audio" / "mc_clips"
            clips.mkdir(parents=True)
            lcs_common.atomic_write_json(proj / "audio" / "manifest.json", {"chapters": []})
            _write_tone_wav(clips / "mc10.wav", 1.0, [(0.0, 0.5)])

            align_mc.configure_mc_project(proj)
            wav_p, _ = align_mc.resolve_mc_audio({"mc_id": "MC1", "abs_start_sec": 10.0}, {})
            self.assertIsNone(wav_p, "MC1 must NEVER match mc10.wav")

            _write_tone_wav(clips / "mc1.wav", 1.0, [(0.0, 0.5)])
            wav_p2, _ = align_mc.resolve_mc_audio({"mc_id": "MC1", "abs_start_sec": 10.0}, {})
            self.assertEqual(wav_p2, (clips / "mc1.wav").resolve())

        # Keyed (mc_id, idx) overrides
        sk, sb, spk, spb = align_mc._parse_mc_overrides(
            {
                "skip": ["MC2:3", ["MC1", 1], {"mc_id": "mc3", "idx": 5}],
                "span_overrides": {"MC2:4": {"abs_start": 10.0, "abs_end": 12.0}},
                "by_mc": {"MC1": {"skip": [9], "span_overrides": {"2": {"abs_start": 1.0, "abs_end": 2.0}}}},
            },
            has_idx_collision=True,
        )
        self.assertEqual(sk, {("MC2", 3), ("MC1", 1), ("MC3", 5), ("MC1", 9)})
        self.assertEqual(sb, set())
        self.assertIn(("MC2", 4), spk)
        self.assertIn(("MC1", 2), spk)
        self.assertEqual(spb, {})


class TestLibraryManager(unittest.TestCase):
    def test_non_destructive_archive_export_nfkc_lookup_empty_and_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lib_root = root / "lib"
            proj1 = root / "concert1"
            proj2 = root / "concert2"
            out_proj = root / "export_proj"

            # Concert 1: rich metadata + reading + 3 lines (including 1 sfx) + LRC
            lcs_common.atomic_write_json(
                proj1 / "research" / "setlist.json",
                {
                    "concert": {"title": "RAS Live 1"},
                    "songs": [
                        {
                            "chapter_id": "ch01",
                            "slug": "riot",
                            "title_official": "R・I・O・T",
                            "title_en": "RIOT",
                            "lyricist": "織田あすか",
                            "composer": "菊田大介",
                            "lrc_file": "riot.lrc",
                        }
                    ],
                },
            )
            (proj1 / "research" / "lrc").mkdir(parents=True, exist_ok=True)
            (proj1 / "research" / "lrc" / "riot.lrc").write_text("[00:01.00]行こう\n", encoding="utf-8")
            lcs_common.atomic_write_json(
                proj1 / "translations" / "ch01_bilingual.json",
                {
                    "slug": "riot",
                    "title_ja": "R・I・O・T",
                    "title_zh": "暴动",
                    "reading": "らいおっと",
                    "lines": [
                        {"idx": 0, "ja": "行こう", "zh": "出发吧"},
                        {"idx": 1, "ja": "(クラップ)", "zh": "(拍手)", "type": "sfx"},
                        {"idx": 2, "ja": "叫べ", "zh": "呐喊吧"},
                    ],
                },
            )

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc1 = library_manager.cmd_archive(
                    argparse.Namespace(lib_root=lib_root, proj_dir=proj1, band="raise_a_suilen", force=False)
                )
            self.assertEqual(rc1, 0)

            # Concert 2: sparser metadata (no reading, no lyricist, only 1 line) -> MUST preserve richer existing record!
            lcs_common.atomic_write_json(
                proj2 / "research" / "setlist.json",
                {
                    "concert": {"title": "RAS Live 2"},
                    "songs": [{"chapter_id": "ch02", "slug": "riot", "title_official": "R・I・O・T"}],
                },
            )
            lcs_common.atomic_write_json(
                proj2 / "translations" / "ch02_bilingual.json",
                {"slug": "riot", "lines": [{"idx": 0, "ja": "行こう", "zh": "出发吧"}]},
            )
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                rc2 = library_manager.cmd_archive(
                    argparse.Namespace(lib_root=lib_root, proj_dir=proj2, band="raise_a_suilen", force=False)
                )
            self.assertEqual(rc2, 0)

            archived = lcs_common.read_json(lib_root / "songs" / "raise_a_suilen" / "riot.json")
            self.assertEqual(archived["reading"], "らいおっと")
            self.assertEqual(archived["lyricist"], "織田あすか")
            self.assertEqual(archived["title_en"], "RIOT")
            self.assertEqual(len(archived["lines"]), 3)
            self.assertEqual(archived["source_concerts"], ["RAS Live 1", "RAS Live 2"])

            # Export preserves reading and skips type == "sfx" in align_ja
            with contextlib.redirect_stdout(buf):
                rc_exp = library_manager.cmd_export(
                    argparse.Namespace(
                        lib_root=lib_root,
                        band="raise_a_suilen",
                        slug="riot",
                        chapter="ch05",
                        proj_dir=out_proj,
                    )
                )
            self.assertEqual(rc_exp, 0)
            exported_bi = lcs_common.read_json(out_proj / "translations" / "ch05_bilingual.json")
            self.assertEqual(exported_bi["reading"], "らいおっと")
            align_ja_lines = (out_proj / "translations" / "align_ja" / "ch05.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(align_ja_lines, ["行こう", "叫べ"])

            # NFKC lookup matches fullwidth "Ｒ・Ｉ・Ｏ・Ｔ"
            out_lookup = io.StringIO()
            with contextlib.redirect_stdout(out_lookup):
                rc_lk = library_manager.cmd_lookup(
                    argparse.Namespace(lib_root=lib_root, band=None, title="Ｒ・Ｉ・Ｏ・Ｔ", slug=None, list=False)
                )
            self.assertEqual(rc_lk, 0)
            hits = json.loads(out_lookup.getvalue())
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["slug"], "riot")

            # Empty / symbol-only query exits 2
            with contextlib.redirect_stderr(io.StringIO()):
                rc_empty = library_manager.cmd_lookup(
                    argparse.Namespace(lib_root=lib_root, band=None, title="!!!", slug=None, list=False)
                )
            self.assertEqual(rc_empty, 2)

            # Path traversal rejected
            for bad_band, bad_slug, bad_ch in (
                ("../escape", "riot", "ch01"),
                ("raise_a_suilen", "../../pwn", "ch01"),
                ("raise_a_suilen", "riot", "../ch01"),
            ):
                with self.assertRaises(ValueError):
                    library_manager.cmd_export(
                        argparse.Namespace(
                            lib_root=lib_root,
                            band=bad_band,
                            slug=bad_slug,
                            chapter=bad_ch,
                            proj_dir=out_proj,
                        )
                    )

    def test_doctor_runs_cleanly_on_real_library(self) -> None:
        buf = io.StringIO()
        has_rocm = (lcs_common.TOOL_ROOT / "venv_rocm").exists()
        with contextlib.redirect_stdout(buf):
            rc = library_manager.cmd_doctor(
                argparse.Namespace(lib_root=lcs_common.LIB_ROOT, strict=has_rocm)
            )
        self.assertEqual(rc, 0, f"library_manager doctor failed:\n{buf.getvalue()}")
        self.assertIn("zh.text_gate", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
