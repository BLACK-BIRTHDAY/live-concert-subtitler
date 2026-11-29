# -*- coding: utf-8 -*-
"""Unit tests for transcribe_mc_local, recover_asr_gaps, voiceprint_manager,
diarize_contact_sheet, colab_async_runner, init_manifest, and draft_mc_bilingual.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import soundfile as sf

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import colab_async_runner
import diarize_contact_sheet
import draft_mc_bilingual
import init_manifest
import lcs_common
import recover_asr_gaps
import transcribe_mc_local
import voiceprint_manager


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


class TestIngestMcAndGapRecovery(unittest.TestCase):
    def test_transcribe_mc_local_haas_batching_alignment_review_hall_and_noisy_routing(self) -> None:
        # 1) Haas argv batching: <=24 files AND <12KB argv chars
        short_files = [f"D:/proj/s{i:03d}.wav" for i in range(60)]
        batches = transcribe_mc_local._batch_haas_wav_files(short_files, base_argv_chars=200)
        self.assertEqual([len(b) for b in batches], [24, 24, 12])

        long_files = [f"D:/{'a' * 900}/slice_{i:02d}.wav" for i in range(20)]
        batches_len = transcribe_mc_local._batch_haas_wav_files(long_files, base_argv_chars=1000)
        self.assertTrue(len(batches_len) >= 2)
        for b in batches_len:
            self.assertLessEqual(len(b), 24)
            total_chars = 1000 + sum(len(x) + 3 for x in b)
            self.assertLessEqual(total_chars, transcribe_mc_local.MAX_HAAS_ARGV_CHARS)

        # 2) File-field 1:1 alignment (reorders out-of-order outputs & rejects drift)
        batch = ["D:/slices/a.wav", "D:/slices/b.wav"]
        out_objs = [{"file": "D:/slices/b.wav", "text": "B"}, {"file": "D:/slices/a.wav", "text": "A"}]
        aligned = transcribe_mc_local._align_haas_batch_outputs(batch, out_objs)
        self.assertEqual([o["text"] for o in aligned], ["A", "B"])
        with self.assertRaises(RuntimeError):
            transcribe_mc_local._align_haas_batch_outputs(batch, [out_objs[0]])
        with self.assertRaises(RuntimeError):
            transcribe_mc_local._align_haas_batch_outputs(
                batch, [{"file": "D:/slices/a.wav"}, {"file": "D:/slices/WRONG.wav"}]
            )

        # 3) NO_CONF & P1_P2_DIFF in rebuild_merged_outputs
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            lcs_common.atomic_write_json(
                out_dir / "MC1_whisper_mc.json",
                {
                    "model": "Haas-616M-ja-v1.0",
                    "abs_start_sec": 100.0,
                    "segments": [
                        {
                            "start": 1.0,
                            "end": 3.0,
                            "text": "こんにちは武道館",
                            "pass1_text": "こんにちはぶどうかん",
                            "avg_logprob": None,
                        }
                    ],
                },
            )
            trap_re = transcribe_mc_local.build_trap_regex(None)
            flagged, rev_p = transcribe_mc_local.rebuild_merged_outputs(
                [{"mc_id": "MC1", "abs_start_sec": 100.0}], out_dir, trap_re, glossary_loaded=False
            )
            self.assertEqual(flagged, 1)
            rev_txt = rev_p.read_text(encoding="utf-8")
            self.assertIn("[NO_CONF MC1]", rev_txt)
            self.assertIn("P1_P2_DIFF", rev_txt)
            self.assertIn("NO_CONF", rev_txt)
            summary = lcs_common.read_json(out_dir / "local_mc_summary.json")
            self.assertEqual(summary["mcs"][0]["missing_confidence_segs"], 1)
            self.assertEqual(summary["mcs"][0]["p1_p2_diff_segs"], 1)

        # 4) HALL_RE & _is_mc_hallucination protect real speech
        self.assertIsNone(transcribe_mc_local.HALL_RE.search("私たちの音楽"))
        self.assertIsNone(transcribe_mc_local.HALL_RE.search("本日はお疲れ様でした"))
        self.assertFalse(transcribe_mc_local._is_mc_hallucination("私たちの音楽"))
        self.assertFalse(transcribe_mc_local._is_mc_hallucination("本日はお疲れ様でした"))
        self.assertTrue(transcribe_mc_local._is_mc_hallucination("[拍手]"))
        self.assertTrue(transcribe_mc_local._is_mc_hallucination("ご視聴ありがとうございました"))

        # 5) Noisy-MC vocals routing
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            raw_wav = proj / "audio" / "chapters_16k" / "mc1.wav"
            voc_wav = proj / "audio" / "vocals_16k" / "mc1_vocals.wav"
            _write_tone_wav(raw_wav, 1.0, [(0.0, 0.5)])
            _write_tone_wav(voc_wav, 1.0, [(0.0, 0.5)])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                p_noisy = transcribe_mc_local._resolve_mc_wav_path(proj, {"mc_id": "mc1", "noisy": True}, "mc1")
                p_clean = transcribe_mc_local._resolve_mc_wav_path(proj, {"mc_id": "mc1", "noisy": False}, "mc1")
            self.assertEqual(p_noisy, voc_wav)
            self.assertEqual(p_clean, raw_wav)

    def test_recover_asr_gaps_schema_half_open_dedup_and_force_idempotency(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) List-JSON schema rejection
            bad_json = root / "list_asr.json"
            bad_json.write_text("[1, 2, 3]", encoding="utf-8")
            with self.assertRaises(ValueError):
                recover_asr_gaps._load_asr_dict(bad_json)

            # 2) Half-open dedup across valley-split island (>26s) + --force idempotency
            # 34s WAV with active vocals [1..16.8] and [17.2..33.0] (0.4s valley <= 1.2s bridge -> 32s island > 26s!)
            wav_p = root / "ch01_vocals.wav"
            _write_tone_wav(wav_p, 34.0, [(1.0, 16.8), (17.2, 33.0)])
            asr_p = root / "ch01_asr.json"
            lcs_common.atomic_write_json(asr_p, {"segments": []})

            # Track split boundaries so our mock emits a word right on the shared split cut AND interior words
            call_idx = 0

            class _FakeWhisper:
                def transcribe(self, clip, **kw):
                    nonlocal call_idx
                    dur_c = len(clip) / 16000.0
                    call_idx += 1
                    # Emit one interior word and one boundary word near the right edge of slice 1 / left edge of slice 2
                    if call_idx % 2 == 1:
                        seg1 = SimpleNamespace(
                            text="前半の言葉",
                            avg_logprob=-0.2,
                            no_speech_prob=0.05,
                            words=[SimpleNamespace(start=2.0, end=3.0, word="前半の言葉", probability=0.9)],
                        )
                        # Word right at the right split cut (pad_end = g1 + 0.4 -> g1 is at dur_c - 0.4)
                        cut_rel = max(0.5, dur_c - 0.4)
                        seg_edge = SimpleNamespace(
                            text="境界ワード",
                            avg_logprob=-0.2,
                            no_speech_prob=0.05,
                            words=[SimpleNamespace(start=cut_rel - 0.05, end=cut_rel + 0.05, word="境界ワード", probability=0.9)],
                        )
                        return [seg1, seg_edge], None
                    else:
                        # On right half, pad_start = g0 - 0.4 -> g0 is at 0.4s in clip
                        seg_edge = SimpleNamespace(
                            text="境界ワード",
                            avg_logprob=-0.2,
                            no_speech_prob=0.05,
                            words=[SimpleNamespace(start=0.35, end=0.45, word="境界ワード", probability=0.9)],
                        )
                        seg2 = SimpleNamespace(
                            text="後半の言葉",
                            avg_logprob=-0.2,
                            no_speech_prob=0.05,
                            words=[SimpleNamespace(start=2.0, end=3.0, word="後半の言葉", probability=0.9)],
                        )
                        return [seg_edge, seg2], None

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                r1 = recover_asr_gaps.process_chapter_paths(_FakeWhisper(), "ch01", wav_p, asr_p, force=False)
            data1 = lcs_common.read_json(asr_p)
            self.assertGreaterEqual(r1["islands"], 2)
            # Half-open [g0, g1) ensures "境界ワード" at exact split point appears AT MOST ONCE!
            edge_hits = [s for s in data1["segments"] if s["text"] == "境界ワード"]
            self.assertEqual(len(edge_hits), 1, f"Half-open dedup failed: {data1['segments']}")

            # Running --force strips prior recovered_gap segments and stays idempotent (exact same count!)
            call_idx = 0
            with contextlib.redirect_stdout(buf):
                recover_asr_gaps.process_chapter_paths(_FakeWhisper(), "ch01", wav_p, asr_p, force=True)
            data2 = lcs_common.read_json(asr_p)
            self.assertEqual(len(data2["segments"]), len(data1["segments"]))
            self.assertEqual([s["text"] for s in data2["segments"]], [s["text"] for s in data1["segments"]])


class TestVoiceprintManager(unittest.TestCase):
    def test_loco_and_contiguous_block_oof_cv(self) -> None:
        rng = np.random.default_rng(42)
        roster = [
            {"va_id": "va_a", "speaker_id": "a", "va_name_zh": "甲", "character_zh": "角色甲"},
            {"va_id": "va_b", "speaker_id": "b", "va_name_zh": "乙", "character_zh": "角色乙"},
        ]

        def _make_store(concerts_per_va: list[str]) -> dict[str, dict]:
            store = {}
            for k, vid in enumerate(["va_a", "va_b"]):
                base = np.zeros(8, dtype=np.float32)
                base[k] = 1.0
                embs = base[None, :] + 0.1 * rng.normal(size=(len(concerts_per_va), 8)).astype(np.float32)
                embs /= np.linalg.norm(embs, axis=1, keepdims=True)
                cent = embs.mean(axis=0)
                cent /= np.linalg.norm(cent)
                store[vid] = {
                    "embeddings": embs,
                    "centroid": cent,
                    "durations": np.full(len(concerts_per_va), 2.0, dtype=np.float32),
                    "sources": [f"{c}:ch01:{i}" for i, c in enumerate(concerts_per_va)],
                }
            return store

        # 1) Multi-concert -> LOCO folds (each fold holds out one full concert)
        store_loco = _make_store(["c1", "c1", "c1", "c2", "c2", "c2", "c3", "c3", "c3"])
        orig_score = voiceprint_manager._score_matrix
        seen_splits: list[tuple[int, int]] = []

        def spy_score(X_tr, yi, X_te, num_classes, *a, **kw):
            seen_splits.append((len(X_tr), len(X_te)))
            return orig_score(X_tr, yi, X_te, num_classes, *a, **kw)

        with mock.patch.object(voiceprint_manager, "_score_matrix", side_effect=spy_score):
            clf_loco = voiceprint_manager.ClosedSetClassifier(roster, store_loco)
        self.assertEqual(len(seen_splits), 3)
        # Each LOCO fold holds out 6 samples (3 per VA from 1 concert) and trains on 12
        self.assertTrue(all(tr == 12 and te == 6 for tr, te in seen_splits))
        self.assertTrue(math.isfinite(clf_loco.temperature))

        # 2) Single-concert -> contiguous chronological blocks per VA (never interleaved modulo!)
        store_single = _make_store(["c1"] * 10)
        # Encode utterance index into column 7 before normalization? Better: verify via exact row lookup!
        all_rows_a = store_single["va_a"]["embeddings"]
        te_index_sets: list[list[int]] = []

        def spy_single(X_tr, yi, X_te, num_classes, *a, **kw):
            # Find which original va_a indices appear in X_te
            matched_a = []
            for row in X_te:
                dists = np.linalg.norm(all_rows_a - row[None, :], axis=1)
                idx = int(np.argmin(dists))
                if dists[idx] < 1e-6:
                    matched_a.append(idx)
            te_index_sets.append(sorted(matched_a))
            return orig_score(X_tr, yi, X_te, num_classes, *a, **kw)

        with mock.patch.object(voiceprint_manager, "_score_matrix", side_effect=spy_single):
            voiceprint_manager.ClosedSetClassifier(roster, store_single)
        self.assertEqual(len(te_index_sets), 5)
        # Every fold's va_a indices must be contiguous [0,1], [2,3], [4,5], [6,7], [8,9] (NOT modulo [0,5]!)
        for grp in te_index_sets:
            self.assertEqual(grp, list(range(grp[0], grp[-1] + 1)), f"Non-contiguous OOF fold: {grp}")

    def test_nonfinite_rejection_atomic_empty_srcs_mkv_fallback_and_cjk_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            va_dir = Path(td)
            # Mix of valid, NaN, Inf, and zero-norm rows with empty sources=[]
            embs = np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [np.nan, 1.0, 0.0, 0.0],
                    [np.inf, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 2.0, 0.0, 0.0],
                ],
                dtype=np.float32,
            )
            durs = np.array([2.0, 2.0, 2.0, 2.0, 3.0], dtype=np.float32)
            with contextlib.redirect_stderr(io.StringIO()):
                p = voiceprint_manager.save_va_voiceprint(va_dir, "test_va", "eres2netv2", embs, durs, sources=[])
            self.assertTrue(p.exists())
            self.assertEqual([f for f in va_dir.iterdir() if f.name.endswith(".tmp.npz")], [])

            loaded = voiceprint_manager.load_va_voiceprint(va_dir, "test_va")
            self.assertEqual(loaded["embeddings"].shape, (2, 4))
            self.assertEqual(loaded["sources"], [])

            # All non-finite -> raises ValueError
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(ValueError):
                voiceprint_manager.save_va_voiceprint(
                    va_dir, "bad_va", "eres2netv2", np.array([[np.nan, 0.0]], dtype=np.float32), np.array([1.0]), []
                )

        # --mkv abs_start enroll fallback when --manifest/--wav-dir omitted
        cues = [
            {"chapter_id": "ch02", "rel_start": 5.0, "rel_end": 7.0, "abs_start": 105.0, "abs_end": 107.0},
            {"chapter_id": "ch02", "rel_start": 10.0, "rel_end": 12.0, "abs_start": 110.0, "abs_end": 112.0},
        ]
        mkv_calls: list[tuple[float | None, float | None]] = []

        def fake_load(path, start_sec=None, dur_sec=None, sr=16000):
            mkv_calls.append((start_sec, dur_sec))
            return np.ones(int(round((dur_sec or 1.0) * sr)), dtype=np.float32)

        with mock.patch.object(voiceprint_manager, "load_audio_mono_16k", side_effect=fake_load):
            out = voiceprint_manager._extract_cues_audio_blocks(
                cues, mkv_path=Path("fake_concert.mkv"), manifest_path=None, wav_dir=None
            )
        self.assertEqual(len(out), 2)
        self.assertEqual(len(mkv_calls), 1)
        # Clustered block covers [104.0, 113.0] -> dur=9.0s
        self.assertAlmostEqual(mkv_calls[0][0], 104.0, places=2)
        self.assertAlmostEqual(mkv_calls[0][1], 9.0, places=2)
        self.assertEqual(len(out[0][1]), 32000)

        # CJK _OVERLAP_RE rejects multi-speaker CJK labels while matching solo speaker
        roster = [{"va_id": "yomiya_hina", "speaker_id": "tomori", "character_zh": "高松灯", "aliases": ["灯"]}]
        self.assertEqual(voiceprint_manager.map_label_to_va("高松灯", roster), "yomiya_hina")
        for ov_lbl in ("灯・爱音", "灯、爱音", "灯＆爱音", "灯＋爱音", "灯／爱音", "灯,爱音"):
            self.assertIsNone(voiceprint_manager.map_label_to_va(ov_lbl, roster), f"Should treat {ov_lbl!r} as overlap")


class TestDiarizeContactSheet(unittest.TestCase):
    def test_select_voiceprint_frames_nemotron_deferred_grab_and_stem_boundary(self) -> None:
        # 1) select_voiceprint_frames keeps review & OVERLAP cues alongside auto_accepted
        utts = [
            {"idx": 0, "start": 1.0, "end": 3.0, "speaker_va": "va_a", "character_zh": "甲", "top1_prob": 0.96, "margin": 0.8, "overlap": False, "auto_accepted": True},
            {"idx": 1, "start": 2.1, "end": 2.9, "speaker_va": "va_b", "character_zh": "乙", "top1_prob": 0.62, "margin": 0.1, "overlap": False, "auto_accepted": False},
            {"idx": 2, "start": 2.4, "end": 3.0, "speaker_va": "va_a", "character_zh": "甲", "top1_prob": 0.70, "margin": 0.2, "overlap": True, "auto_accepted": False},
        ]
        picks = diarize_contact_sheet.select_voiceprint_frames(utts, dur=20.0, min_gap_sec=2.5, all_frames=True)
        badges = [p["badge"] for p in picks]
        self.assertIn("accepted", badges)
        self.assertIn("review", badges)
        self.assertIn("overlap", badges)

        # 2) Pure-Nemotron deferred turn grab
        segs = [
            {"start": 0.0, "end": 2.0, "speaker": 0},
            {"start": 2.0, "end": 8.0, "speaker": 1},  # starts 1.65s after spk 0 grab (0.35s) -> deferred to 3.35s!
        ]
        npicks = diarize_contact_sheet.select_contact_sheet_frames(segs, dur=10.0, min_gap_sec=3.0, grab_offset_sec=0.35)
        self.assertEqual([p["speaker"] for p in npicks], [0, 1])
        self.assertAlmostEqual(npicks[0]["rel_sec"], 0.35, places=2)
        self.assertAlmostEqual(npicks[1]["rel_sec"], 3.35, places=2)

        # 3) ch1 vs ch10 stem boundary
        self.assertTrue(diarize_contact_sheet._stem_matches_id("ch1_whisper_mc", "ch1"))
        self.assertFalse(diarize_contact_sheet._stem_matches_id("ch10_whisper_mc", "ch1"))
        with tempfile.TemporaryDirectory() as td:
            f10 = Path(td) / "ch10_whisper_mc.json"
            f10.write_text("{}", encoding="utf-8")
            self.assertIsNone(
                diarize_contact_sheet.resolve_asr_json(f10, None, mc_id="ch1", chapter_id="ch1", num_jobs=2)
            )
            self.assertEqual(
                diarize_contact_sheet.resolve_asr_json(f10, None, mc_id="ch10", chapter_id="ch10", num_jobs=2),
                f10.resolve(),
            )


class TestColabAsyncRunner(unittest.TestCase):
    def test_tricky_filename_ast_dead_script_auth_re_and_scratch_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            home = root / "colab_home"
            work = root / "work"
            r1 = colab_async_runner.ColabRunner(Path("colab.exe"), work, "sess_alpha", colab_home=home)
            r2 = colab_async_runner.ColabRunner(Path("colab.exe"), work, "sess_beta", colab_home=home)

            # Per-session scratch isolation while sharing colab_home
            self.assertEqual(r1.cfg, r2.cfg)
            self.assertNotEqual(r1.scratch_dir, r2.scratch_dir)
            self.assertEqual(r1.env["TEMP"], str(r1.scratch_dir))
            self.assertEqual(r2.env["TEMP"], str(r2.scratch_dir))

            # 1) Tricky filename with apostrophe & braces -> all exec_py snippets must be AST-valid!
            tricky_local = root / "It's MyGO!!!!! {Live}.flac"
            payload = b"dummy audio bytes"
            tricky_local.write_bytes(payload)
            sha = hashlib.sha256(payload).hexdigest()
            remote_path = "/content/work/It's MyGO!!!!! {Live}.flac"

            captured_code: list[str] = []

            def fake_exec(code: str, **kw):
                ast.parse(code)
                captured_code.append(code)
                if "UPLOAD_VERIFIED" in code:
                    return subprocess.CompletedProcess([], 0, f"UPLOAD_VERIFIED {sha[:12]}\n", "")
                if "DL_META" in code:
                    return subprocess.CompletedProcess(
                        [], 0, f'DL_META {json.dumps({"size": len(payload), "sha256": sha})}\n', ""
                    )
                return subprocess.CompletedProcess([], 0, "", "")

            def fake_cli(*args, **kw):
                if args and args[0] == "download":
                    Path(args[-1]).write_bytes(payload)
                return subprocess.CompletedProcess([], 0, "", "")

            with mock.patch.object(r1, "exec_py", side_effect=fake_exec), mock.patch.object(
                r1, "cli", side_effect=fake_cli
            ):
                r1.upload_file(tricky_local, remote_path)
                dst_dl = root / "dl_out" / "It's MyGO!!!!! {Live}.flac"
                r1.download_file(remote_path, dst_dl)
            self.assertEqual(dst_dl.read_bytes(), payload)
            self.assertGreaterEqual(len(captured_code), 3)

            # 2) Dead script (alive=False, status=None) -> returns failed exit_code=1
            poll_seq = iter([
                subprocess.CompletedProcess([], 0, "LAUNCHED_PID 4321\n", ""),
                subprocess.CompletedProcess([], 0, 'POLL_JSON {"alive": false, "status": null, "log": "", "off": 0}\n', ""),
                subprocess.CompletedProcess([], 0, 'DRAIN_JSON {"status": null, "log": "", "off": 0}\n', ""),
            ])
            with mock.patch.object(r1, "exec_py", side_effect=lambda code, **kw: next(poll_seq)), mock.patch.object(
                colab_async_runner.time, "sleep", return_value=None
            ), contextlib.redirect_stdout(io.StringIO()):
                st = r1.launch_and_poll(["python", "job.py"], "/content/s.json", "/content/l.txt", poll_sec=0.01, max_job_sec=10.0)
            self.assertEqual(st["state"], "failed")
            self.assertEqual(st["exit_code"], 1)

        # 3) Anchored AUTH_ERR_RE ignores session ID 40123, matches real auth errors
        self.assertIsNone(colab_async_runner.AUTH_ERR_RE.search("session_id=40123 port=4030 ok"))
        for err_s in ("HTTP 401", "403 Forbidden", "invalid_grant", "Please authorize colab-cli"):
            self.assertIsNotNone(colab_async_runner.AUTH_ERR_RE.search(err_s), f"Should match {err_s!r}")


class TestGlueScripts(unittest.TestCase):
    def test_init_manifest_end_to_end_validate_and_bad_tail_trim(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "concert_glue"
            (proj / "audio").mkdir(parents=True)
            (proj / "research").mkdir(parents=True)

            probe = {
                "format": {"duration": "300.0"},
                "chapters": [
                    {"id": 0, "start_time": "0.0", "end_time": "180.0", "tags": {"title": "Song 1"}},
                    {"id": 1, "start_time": "180.0", "end_time": "300.0", "tags": {"title": "MC 1"}},
                ],
            }
            struct = {
                "chapters": [
                    {"chapter_id": "ch01", "music_ratio": 0.92, "speech_ratio": 0.05},
                    {"chapter_id": "ch02", "music_ratio": 0.05, "speech_ratio": 0.85},
                ]
            }
            setlist = {
                "concert": {"title": "Test Live"},
                "chapters": [
                    {"chapter_id": "ch01", "type": "song", "title": "迷星叫", "slug": "mayoiuta", "tail_trim_sec": 175.0},
                    {"chapter_id": "ch02", "type": "mc", "title": "MC1"},
                ],
            }
            lcs_common.atomic_write_json(proj / "audio" / "probe.json", probe)
            lcs_common.atomic_write_json(proj / "audio" / "chapter_audio_structure.json", struct)
            lcs_common.atomic_write_json(proj / "research" / "setlist.json", setlist)

            buf = io.StringIO()
            saved_env = os.environ.copy()
            try:
                with contextlib.redirect_stdout(buf):
                    rc = init_manifest.main(["--proj-dir", str(proj), "--band", "mygo"])
                self.assertEqual(rc, 0)
                man_p = proj / "audio" / "manifest.json"
                self.assertTrue(man_p.exists())
                man = lcs_common.read_json(man_p)
                self.assertEqual(len(man["chapters"]), 2)
                self.assertEqual(len(man["mc_segments"]), 1)

                # --validate-only passes
                with contextlib.redirect_stdout(buf):
                    rc_val = init_manifest.main(["--proj-dir", str(proj), "--validate-only"])
                self.assertEqual(rc_val, 0)

                # Bad tail_trim_sec (> duration_sec) exits 1
                man["chapters"][0]["tail_trim_sec"] = 999.0
                lcs_common.atomic_write_json(man_p, man)
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                    rc_bad = init_manifest.main(["--proj-dir", str(proj), "--validate-only"])
                self.assertEqual(rc_bad, 1)
            finally:
                os.environ.clear()
                os.environ.update(saved_env)

    def test_draft_mc_bilingual_auto_lock_and_zh_overwrite_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "mc_draft_proj"
            (proj / "audio").mkdir(parents=True)
            (proj / "mc_asr").mkdir(parents=True)
            (proj / "preview" / "mc_contact_sheets").mkdir(parents=True)

            manifest = {
                "chapters": [{"chapter_id": "ch02", "type": "mc", "start_sec": 100.0, "end_sec": 160.0, "duration_sec": 60.0}],
                "mc_segments": [{"mc_id": "ch02", "chapter_id": "ch02", "abs_start_sec": 100.0, "duration_sec": 60.0}],
            }
            lcs_common.atomic_write_json(proj / "audio" / "manifest.json", manifest)
            lcs_common.atomic_write_json(
                proj / "mc_asr" / "ch02_whisper_mc.json",
                {
                    "segments": [
                        {"start": 1.0, "end": 4.0, "text": "こんばんは！", "avg_logprob": -0.2},
                        {"start": 5.0, "end": 8.0, "text": "ありがとう！", "avg_logprob": -0.8, "pass1_text": "ありがとー"},
                    ]
                },
            )
            lcs_common.atomic_write_json(
                proj / "preview" / "mc_contact_sheets" / "ch02_speakers.json",
                {
                    "utterances": [
                        {
                            "idx": 0, "start": 1.0, "end": 4.0,
                            "speaker_va": "yomiya_hina", "character_zh": "高松灯",
                            "top1_prob": 0.95, "margin": 0.60, "overlap": False, "auto_accepted": True,
                        },
                        {
                            "idx": 1, "start": 5.0, "end": 8.0,
                            "speaker_va": "tateishi_rin", "character_zh": "千早爱音",
                            "top1_prob": 0.65, "margin": 0.15, "overlap": True, "auto_accepted": False,
                        },
                    ]
                },
            )

            buf = io.StringIO()
            saved_env = os.environ.copy()
            try:
                with contextlib.redirect_stdout(buf):
                    rc = draft_mc_bilingual.main(["--proj-dir", str(proj)])
                self.assertEqual(rc, 0)

                out_p = proj / "translations" / "mc_bilingual.json"
                draft = lcs_common.read_json(out_p)
                segs = draft["segments"]
                self.assertEqual(len(segs), 2)
                # Cue 0: non-overlap auto_accepted -> speaker auto-locked!
                self.assertEqual(segs[0]["speaker"], "高松灯")
                self.assertTrue(segs[0]["speaker_locked"])
                self.assertFalse(segs[0]["needs_speaker_review"])
                # Cue 1: overlap / low-prob -> speaker NOT locked, review flags populated
                self.assertEqual(segs[1]["speaker"], "")
                self.assertFalse(segs[1]["speaker_locked"])
                self.assertTrue(segs[1]["needs_speaker_review"])
                self.assertTrue(segs[1]["needs_text_review"])
                self.assertEqual(segs[1].get("pass1_text"), "ありがとー")

                # Add a non-empty zh translation -> overwrite MUST be refused without --force!
                draft["segments"][0]["zh"] = "大家晚上好！"
                lcs_common.atomic_write_json(out_p, draft)
                with contextlib.redirect_stderr(buf):
                    rc_refuse = draft_mc_bilingual.main(["--proj-dir", str(proj)])
                self.assertEqual(rc_refuse, 1)
                self.assertEqual(lcs_common.read_json(out_p)["segments"][0]["zh"], "大家晚上好！")

                # With --force -> succeeds and resets draft
                with contextlib.redirect_stdout(buf):
                    rc_force = draft_mc_bilingual.main(["--proj-dir", str(proj), "--force"])
                self.assertEqual(rc_force, 0)
                self.assertEqual(lcs_common.read_json(out_p)["segments"][0]["zh"], "")
            finally:
                os.environ.clear()
                os.environ.update(saved_env)


if __name__ == "__main__":
    unittest.main()
