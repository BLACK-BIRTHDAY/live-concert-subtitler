# -*- coding: utf-8 -*-
"""Unit tests for ass_core, build_ass_unified, embed_fonts_ass, and verify_ass_gates."""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import ass_core
import build_ass_unified
import embed_fonts_ass
import lcs_common
import verify_ass_gates


def _build_minimal_ttf(path: Path, family: str, subfamily: str, chars: str, bold: bool = False) -> bytes:
    """Create a tiny valid static TTF with exact family/subfamily/cmap for multi-face tests."""
    cps = sorted({ord(c) for c in chars} | {0x20})
    glyph_order = [".notdef"] + [f"u{cp:04X}" for cp in cps]
    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder(glyph_order)
    fb.setupCharacterMap({cp: f"u{cp:04X}" for cp in cps})
    pen = TTGlyphPen(None)
    pen.moveTo((0, 0))
    pen.lineTo((0, 500))
    pen.lineTo((500, 500))
    pen.lineTo((500, 0))
    pen.closePath()
    g = pen.glyph()
    fb.setupGlyf({gn: g for gn in glyph_order})
    fb.setupHorizontalMetrics({gn: (600, 0) for gn in glyph_order})
    fb.setupHorizontalHeader(ascent=800, descent=-200)
    fb.setupNameTable({"familyName": family, "styleName": subfamily})
    fb.setupOS2(fsSelection=(0x20 if bold else 0x40), usWeightClass=(700 if bold else 400))
    fb.setupPost()
    fb.setupHead(unitsPerEm=1000, macStyle=(0x01 if bold else 0x00), created=3700000000, modified=3700000000)
    fb.save(str(path))
    return path.read_bytes()


def _write_wav(path: Path, dur_sec: float, amp: float, sr: int = 16000) -> None:
    n = int(round(dur_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    y = (amp * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32) if amp > 0 else np.zeros(n, dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y, sr)


class TestAssCore(unittest.TestCase):
    def test_escape_ass_text_zero_u200b_and_mygo_roselia_cmap(self) -> None:
        raw = r"Hello \N world \n hard \h {brace}"
        esc = ass_core.escape_ass_text(raw)
        self.assertNotIn("\u200b", esc)
        self.assertIn(r"\{}N", esc)
        self.assertIn(r"\{}n", esc)
        self.assertIn(r"\{}h", esc)
        self.assertIn("\uff5bbrace\uff5d", esc)

        # Confirm escaped text passes MyGO & Roselia FontRegistry cmap_safe_span cleanly
        with tempfile.TemporaryDirectory() as td:
            for band in ("mygo", "roselia"):
                theme = ass_core.load_theme(band)
                freg = ass_core.FontRegistry(theme, Path(td) / f"fonts_{band}")
                jp_fam, jp_ttf, jp_b = freg.role_font("jp")
                spanned = freg.cmap_safe_span(esc, jp_ttf, f"\\fn{jp_fam}{jp_b}")
                self.assertNotIn("\u200b", spanned)
                self.assertIn(r"\{}N", spanned)

    def test_check_zh_simplified_text_opencc_and_kana(self) -> None:
        for ok_name in ("白金燐子", "祐天寺若麦", "远藤祐里香", "凪都", "鳰原令王那"):
            self.assertEqual(
                ass_core.check_zh_simplified_text(ok_name), [], f"Should pass: {ok_name}"
            )
        for bad_text in ("東京", "樂", "ページ", "ー"):
            hits = ass_core.check_zh_simplified_text(bad_text)
            self.assertTrue(len(hits) > 0, f"Should fail: {bad_text}")

    def test_discover_theme_aliases_synthetic_sixth_band(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            p6 = tdir / "poppin_party.json"
            lcs_common.atomic_write_json(
                p6,
                {"band": "poppin_party", "aliases": ["ppp", "popipa", "ポピパ"]},
            )
            aliases = ass_core.discover_theme_aliases(tdir)
            self.assertEqual(aliases["poppin_party"], p6)
            self.assertEqual(aliases["ppp"], p6)
            self.assertEqual(aliases["popipa"], p6)
            self.assertEqual(ass_core.resolve_theme_path("PPP", themes_dir=tdir), p6)
            self.assertEqual(ass_core.resolve_theme_path("ポピパ", themes_dir=tdir), p6)

    def test_audit_vector_zero_origin_edge_cases(self) -> None:
        ass_sample = "\n".join([
            "[Script Info]",
            "PlayResX: 1920",
            "PlayResY: 1080",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
            "Style: VecAn5,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1",
            "Style: VecAn7,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
            # 1) Non-terminal \p4 before \an5 -> MUST catch non-zero origin (10, 20)
            "Dialogue: 0,0:00:01.00,0:00:02.00,VecAn7,,0,0,0,,{\\p4\\an5\\pos(960,540)}m 10 20 l 40 50",
            # 2) Trailing {\p0} with text after -> MUST catch (5, 5) and ignore trailing text
            "Dialogue: 0,0:00:02.00,0:00:03.00,VecAn7,,0,0,0,,{\\an5\\p1}m 5 5 l 20 20{\\p0}100 200",
            # 3) 1-number drawing guard -> must NOT crash
            "Dialogue: 0,0:00:03.00,0:00:04.00,VecAn5,,0,0,0,,{\\p1}m 10",
            # 4) Style Alignment=5 fallback (no \an tag in Dialogue) -> MUST catch (3, 4)
            "Dialogue: 0,0:00:04.00,0:00:05.00,VecAn5,,0,0,0,,{\\p1}m 3 4 l 10 10",
            # 5) Style Alignment=7 fallback -> non-zero origin allowed for \an7
            "Dialogue: 0,0:00:05.00,0:00:06.00,VecAn7,,0,0,0,,{\\p1}m 100 100 l 200 200",
            # 6) Valid normalized \an5 vector -> PASS
            "Dialogue: 0,0:00:06.00,0:00:07.00,VecAn5,,0,0,0,,{\\p1}m 0 0 l 20 20",
        ])
        total, non_an7, bad = ass_core.audit_vector_zero_origin(ass_sample)
        self.assertEqual(total, 6)
        self.assertEqual(non_an7, 5)
        self.assertEqual(len(bad), 3)
        self.assertEqual([(b["min_x"], b["min_y"]) for b in bad], [(10, 20), (5, 5), (3, 4)])

    def test_find_furigana_violations_and_resolve_member(self) -> None:
        hits = ass_core.find_furigana_violations("星(ほ)と運命（さだめ）の光(ひかり)")
        self.assertEqual(hits, ["星(ほ)", "命（さだめ）", "光(ひかり)"])
        # Chorus echo exemption preserved
        self.assertEqual(ass_core.find_furigana_violations("歌(それでも)"), [])

        theme = {
            "members_config": {"default_text_bgr": "&HFFFFFF&", "default_bar_bgr": "&HAAAAAA&"},
            "members": {
                "an": {"display_zh": "安", "display_en": "An", "text_bgr": "&H111111&", "bar_bgr": "&H111111&", "aliases": ["an", "安"]},
                "tomori": {"display_zh": "高松灯", "display_en": "Tomori", "text_bgr": "&H222222&", "bar_bgr": "&H222222&", "aliases": ["高松灯", "灯"]},
                "anon": {"display_zh": "千早爱音", "display_en": "Anon", "text_bgr": "&H333333&", "bar_bgr": "&H333333&", "aliases": ["千早爱音", "爱音"]},
            },
        }
        # Word-boundary ASCII: "an" must NOT match inside "BanG Dream" or "piano"
        cid_ban, _, _, _, _ = ass_core.resolve_member("BanG Dream", theme)
        self.assertEqual(cid_ban, "other")
        cid_an, zh_an, _, _, _ = ass_core.resolve_member("An", theme)
        self.assertEqual(cid_an, "an")
        self.assertEqual(zh_an, "安")

        # Multi-speaker splitting (ASCII and fullwidth)
        for sep_str in ("高松灯 / 千早爱音", "高松灯／千早爱音"):
            cid, zh, en, _, _ = ass_core.resolve_member(sep_str, theme)
            self.assertEqual(cid, "tomori")
            self.assertEqual(zh, "高松灯 · 千早爱音")
            self.assertEqual(en, "Tomori & Anon")


class TestBuildAssUnified(unittest.TestCase):
    def test_hygiene_near_max_dur_and_lossless_bilingual_split(self) -> None:
        cues = [
            ass_core.TimedCue("ch01", 0, "lyric", 950, 995, "A", "甲", track_slot="bottom"),
            ass_core.TimedCue("ch01", 1, "lyric", 980, 1020, "B", "乙", track_slot="bottom"),
            ass_core.TimedCue("ch01", 2, "lyric", 990, 1030, "C", "丙", track_slot="bottom"),
        ]
        diag = {"overlaps_trimmed": 0, "short_durations_extended": 0}
        build_ass_unified.enforce_track_hygiene(cues, max_dur_cs=1000, diagnostics=diag)
        cues.sort(key=lambda c: c.start_cs)
        for i, c in enumerate(cues):
            self.assertGreaterEqual(c.start_cs, 0)
            self.assertLessEqual(c.end_cs, 1000)
            self.assertGreaterEqual(c.end_cs - c.start_cs, build_ass_unified.MIN_DURATION_CS)
            if i > 0:
                self.assertGreaterEqual(c.start_cs, cues[i - 1].end_cs)

        # Lossless ZH clause split when only second_part_zh is missing
        ja1, zh1, ja2, zh2 = build_ass_unified.split_bilingual_clauses(
            "青い空へ 駆け出そう",
            "向着蓝天，全力奔跑吧",
            {"first_part_ja": "青い空へ", "second_part_ja": "駆け出そう", "first_part_zh": "向着蓝天"},
        )
        self.assertEqual((ja1, ja2), ("青い空へ", "駆け出そう"))
        self.assertEqual(zh1, "向着蓝天")
        self.assertEqual(zh2, "全力奔跑吧")

    def test_resolve_cue_cfg_narration_top_bottom_fallback(self) -> None:
        theme_no_top = {
            "cues": {
                "lyric": {
                    "an": 2,
                    "y_jp": 920,
                    "y_jp_solo": 950,
                    "y_zh": 1000,
                    "divider": "gothic_filigree",
                }
            }
        }
        cfg = build_ass_unified._resolve_cue_cfg("narration_top", theme_no_top)
        self.assertEqual(cfg["an"], 8)
        self.assertLess(cfg["y_jp"], 300)
        self.assertLess(cfg["y_zh"], 300)
        self.assertEqual(cfg["y_jp"], 42)
        self.assertEqual(cfg["y_zh"], 88)
        self.assertIsNone(cfg.get("divider"))

    def test_plugin_registries_external_dropin_and_custom_vector_rule10(self) -> None:
        for req_div in ("gothic_filigree", "soundwave_eq", "seam_stitch", "rose_thorn", "thorn_slash", "custom_vector"):
            self.assertIn(req_div, build_ass_unified.DIVIDER_PLUGINS)
        for req_b in ("opera_crest", "cyber_pill", "mini_eq", "punk_tape", "member_stitch", "rose_crest", "custom_vector"):
            self.assertIn(req_b, build_ass_unified.SPEAKER_BADGE_PLUGINS)
        for req_c in ("baroque_opera", "cyber_hud", "seam_poetry", "rose_opera", "punk_thorn", "custom_vector"):
            self.assertIn(req_c, build_ass_unified.TITLE_CARD_PLUGINS)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # External drop-in @register_divider plugin loaded via theme.plugins.custom_module
            plug_py = td_p / "test_dropin_fx.py"
            plug_py.write_text(
                "from ass_core import AssEvent\n"
                "from build_ass_unified import register_divider\n"
                "@register_divider('ut_dropin_div')\n"
                "def _ut_div(out, s_cs, e_cs, jp_raw, zh_raw, y, mode, fi, fo, theme, freg, accent_bgr=''):\n"
                "    out.append(AssEvent(2, s_cs, e_cs, 'FX_Draw', 'ut_dropin', '{\\\\an5\\\\pos(960,960)\\\\p1}m 0 0 l 20 0 l 20 10 l 0 10', 20))\n",
                encoding="utf-8",
            )
            theme = ass_core.load_theme("ave_mujica")
            theme = json.loads(json.dumps(theme))
            theme["plugins"] = {"custom_module": str(plug_py)}
            theme["vector_specs"] = {
                "divider": {
                    "an": 5,
                    "p_scale": 1,
                    # Deliberately NON-zero-origin coordinates -> MUST be auto-normalized to (0, 0) for Rule #10!
                    "paths": [
                        {"path": "m 50 30 l 250 30 l 250 80 l 50 80", "layer": 2, "color": "&HFFFFFF&"}
                    ],
                }
            }
            freg = ass_core.FontRegistry(theme, td_p / "fonts")

            try:
                loaded = build_ass_unified.load_external_plugins(theme)
                self.assertTrue(len(loaded) >= 1)
                self.assertIn("ut_dropin_div", build_ass_unified.DIVIDER_PLUGINS)

                evs_ext: list[ass_core.AssEvent] = []
                build_ass_unified.render_divider(
                    evs_ext, "ut_dropin_div", 100, 300, "テスト", "测试", 960, "regular", 150, 150, theme, freg
                )
                self.assertEqual(len(evs_ext), 1)
                self.assertEqual(evs_ext[0].name, "ut_dropin")

                # Declarative custom_vector Rule #10 auto-normalization check
                evs_cv: list[ass_core.AssEvent] = []
                build_ass_unified.render_divider(
                    evs_cv, "custom_vector", 100, 300, "テスト", "测试", 960, "regular", 150, 150, theme, freg
                )
                self.assertEqual(len(evs_cv), 1)
                ev0 = evs_cv[0]
                dlg_line = (
                    f"Dialogue: {ev0.layer},{ass_core.cs_to_ass_time(ev0.start_cs)},"
                    f"{ass_core.cs_to_ass_time(ev0.end_cs)},{ev0.style},{ev0.name},0,0,0,,{ev0.text}"
                )
                ass_check = (
                    "[V4+ Styles]\n"
                    "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
                    "Style: FX_Draw,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1\n"
                    "[Events]\n"
                    "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
                    f"{dlg_line}\n"
                )
                _, non_an7, bad = ass_core.audit_vector_zero_origin(ass_check)
                self.assertEqual(non_an7, 1)
                self.assertEqual(bad, [], f"custom_vector failed Rule #10 auto-normalization: {bad}")
                self.assertIn("m 0 0 l 200 0 l 200 50 l 0 50", evs_cv[0].text)
            finally:
                build_ass_unified.DIVIDER_PLUGINS.pop("ut_dropin_div", None)
                build_ass_unified._LOADED_PLUGIN_FILES.discard(str(plug_py.resolve()).lower())

    def test_end_to_end_baroque_opera_songs_narration_relay_and_verify_gates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "ave_test_proj"
            (proj / "audio" / "vocals_16k").mkdir(parents=True)
            (proj / "translations" / "songs").mkdir(parents=True)
            (proj / "align").mkdir(parents=True)

            # Manifest with song_plus_solo, encore_song, mc, narration, relay
            manifest = {
                "master_duration_sec": 60.0,
                "chapters": [
                    {"chapter_id": "ch01", "type": "song_plus_solo", "start_sec": 0.0, "end_sec": 15.0, "duration_sec": 15.0},
                    {"chapter_id": "ch02", "type": "mc", "start_sec": 15.0, "end_sec": 25.0, "duration_sec": 10.0},
                    {"chapter_id": "ch03", "type": "narration", "start_sec": 25.0, "end_sec": 35.0, "duration_sec": 10.0},
                    {"chapter_id": "ch04", "type": "relay", "start_sec": 35.0, "end_sec": 45.0, "duration_sec": 10.0},
                    {"chapter_id": "ch05", "type": "encore_song", "start_sec": 45.0, "end_sec": 60.0, "duration_sec": 15.0},
                ],
            }
            lcs_common.atomic_write_json(proj / "audio" / "manifest.json", manifest)

            for cid, t0 in (("ch01", 0.0), ("ch05", 45.0)):
                lcs_common.atomic_write_json(
                    proj / "translations" / "songs" / f"{cid}_bilingual.json",
                    {"lines": [{"idx": 0, "ja": "光の中へ", "zh": "步入光芒之中"}]},
                )
                lcs_common.atomic_write_json(
                    proj / "align" / f"{cid}_aligned.json",
                    {"lines": [{"idx": 0, "ja": "光の中へ", "zh": "步入光芒之中", "rel_start": 2.0, "rel_end": 5.0, "abs_start": t0 + 2.0, "abs_end": t0 + 5.0}]},
                )
                _write_wav(proj / "audio" / "vocals_16k" / f"{cid}_vocals.wav", 15.0, amp=0.25)

            # mc_aligned.json + standalone narration & relay files -> ALL 3 must be ingested!
            lcs_common.atomic_write_json(
                proj / "align" / "mc_aligned.json",
                {"segments": [{"chapter_id": "ch02", "idx": 0, "speaker": "祥子", "ja": "こんばんは", "zh": "晚上好", "abs_start": 16.0, "abs_end": 19.0}]},
            )
            lcs_common.atomic_write_json(
                proj / "align" / "narration_ch03_aligned.json",
                {"segments": [{"chapter_id": "ch03", "idx": 0, "kind": "narration", "ja": "静かな夜", "zh": "寂静之夜", "abs_start": 26.0, "abs_end": 29.0}]},
            )
            lcs_common.atomic_write_json(
                proj / "align" / "relay_ch04_aligned.json",
                {"segments": [{"chapter_id": "ch04", "idx": 0, "kind": "relay", "speaker": "初华", "ja": "次へ繋ぐ", "zh": "传递向下一刻", "abs_start": 36.0, "abs_end": 39.0}]},
            )

            # baroque_opera card with 「Exitus」 & subtitle_jp at exact chapter boundary 0.0s
            lcs_common.atomic_write_json(
                proj / "translations" / "title_cards.json",
                {
                    "cards": [
                        {
                            "id": "open",
                            "kind": "opening",
                            "chapter_id": "ch01",
                            "timestamp_sec": 0.0,
                            "title_jp": "Ave Mujica 「Exitus」",
                            "title_zh": "演出开幕",
                            "subtitle_jp": "第五回単独公演",
                            "venue_zh": "东京花园剧场",
                        }
                    ]
                },
            )

            raw_ass = proj / "raw.ass"
            build_rep = proj / "build_report.json"
            buf = io.StringIO()
            saved_env = os.environ.copy()
            try:
                with mock.patch.object(
                    sys,
                    "argv",
                    [
                        "build_ass_unified.py",
                        "--band", "ave_mujica",
                        "--proj-dir", str(proj),
                        "--out-ass", str(raw_ass),
                        "--out-report", str(build_rep),
                    ],
                ), contextlib.redirect_stdout(buf):
                    rc = build_ass_unified.main()
                self.assertEqual(rc, 0)

                rep = lcs_common.read_json(build_rep)
                self.assertEqual(rep["diagnostics"]["songs_loaded"], ["ch01", "ch05"])
                ns_loaded = set(rep["diagnostics"]["non_song_sources_loaded"])
                self.assertEqual(
                    ns_loaded,
                    {"mc_aligned.json", "narration_ch03_aligned.json", "relay_ch04_aligned.json"},
                )
                self.assertTrue(rep["hard_gate_audit"]["passed"])

                raw_text = raw_ass.read_text(encoding="utf-8-sig")
                self.assertIn("Style: Title_Sub_JP,", raw_text)
                # Verify baroque_opera card aligned <0.01s at 0:00:00.00 (no implicit +1..2s shift!)
                title_lines = [ln for ln in raw_text.splitlines() if ln.startswith("Dialogue:") and ",Title_Main," in ln]
                self.assertTrue(len(title_lines) >= 1)
                self.assertEqual(title_lines[0].split(",", 9)[1].strip(), "0:00:00.00")

                # Embed fonts with explicit --theme
                emb_ass = proj / "embedded.ass"
                with mock.patch.object(
                    sys,
                    "argv",
                    [
                        "embed_fonts_ass.py",
                        "--src-ass", str(raw_ass),
                        "--out-ass", str(emb_ass),
                        "--theme", "ave_mujica",
                    ],
                ), contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                    rc_emb = embed_fonts_ass.main()
                self.assertEqual(rc_emb, 0)
                self.assertIn("[Fonts]", emb_ass.read_text(encoding="utf-8-sig"))

                # verify_ass_gates Fail-Closed: omitting --proj-dir / --vocals-dir / --max-dur -> exit 1!
                with mock.patch.object(
                    sys,
                    "argv",
                    ["verify_ass_gates.py", "--ass", str(emb_ass)],
                ), contextlib.redirect_stdout(buf):
                    rc_fc = verify_ass_gates.main()
                self.assertEqual(rc_fc, 1, "Fail-Closed must exit 1 when vocals-dir/max-dur omitted")

                # With --allow-skip -> exit 0!
                with mock.patch.object(
                    sys,
                    "argv",
                    ["verify_ass_gates.py", "--ass", str(emb_ass), "--allow-skip"],
                ), contextlib.redirect_stdout(buf):
                    rc_skip = verify_ass_gates.main()
                self.assertEqual(rc_skip, 0, f"Expected exit 0 with --allow-skip; log:\n{buf.getvalue()}")
            finally:
                os.environ.clear()
                os.environ.update(saved_env)


class TestEmbedFontsAndVerifyGatesUnits(unittest.TestCase):
    def test_embed_fonts_guards_bold_preserve_nbsp_and_fn_scope(self) -> None:
        # 1) Reject already-embedded [Fonts]
        with self.assertRaises(ValueError):
            embed_fonts_ass.assert_not_already_embedded("[Events]\n[Fonts]\nfontname: x.ttf\n")

        # 2) CLI requires explicit --theme or --preset
        with mock.patch.object(
            sys,
            "argv",
            ["embed_fonts_ass.py", "--src-ass", "in.ass", "--out-ass", "out.ass"],
        ), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                embed_fonts_ass.main()
            self.assertNotEqual(cm.exception.code, 0)

        # 3) Bold \b1 preserved across fallback wrapping + \h collects U+00A0
        specs = [
            {"orig_family": "Georgia", "ttf_name": "g_b.ttf", "bold_tag": "\\b1", "is_bold": True, "is_italic": False, "primary_for_family": True},
            {"orig_family": "FallbackJP", "ttf_name": "fb.ttf", "bold_tag": "\\b0", "is_bold": False, "is_italic": False, "primary_for_family": True},
        ]
        ttf_cmaps = {
            "g_b.ttf": {ord(c) for c in "AB "} | {0x00A0},
            "fb.ttf": {ord("光"), 0x20},
        }
        ass_in = (
            "[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
            "Style: Main,Georgia,40,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,0,0,2,0,0,0,1\n"
            "[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
            "Dialogue: 0,0:00:01.00,0:00:03.00,Main,,0,0,0,,A\\h光B\n"
        )
        wrapped, used, auto_w = embed_fonts_ass.auto_wrap_and_collect_glyphs(ass_in, specs, ttf_cmaps)
        self.assertEqual(len(auto_w), 1)
        self.assertIn(0x00A0, used["Georgia"])
        # After fallback glyph '光', restores \fnGeorgia\b1\i0!
        self.assertIn(r"{\fnFallbackJP\b0\i0}光{\fnGeorgia\b1\i0}B", wrapped)

        # 4) \fn rewrite scoped strictly to Style Fontname col and {...}; ",Georgia," in dialogue survives!
        ass_dlg = (
            "[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize\n"
            "Style: Main,Georgia,40\n"
            "[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
            "Dialogue: 0,0:00:01.00,0:00:02.00,Main,,0,0,0,,{\\fnGeorgia}Hello,Georgia,world\n"
        )
        rewritten = embed_fonts_ass.rewrite_ass_font_names(ass_dlg, {"Georgia": "AM_Serif"})
        self.assertIn("Style: Main,AM_Serif,40", rewritten)
        self.assertIn("{\\fnAM_Serif}Hello,Georgia,world", rewritten)
        self.assertEqual(embed_fonts_ass.verify_no_leftover_orig_fonts(rewritten, {"Georgia"}), [])

    def test_verify_ass_gates_overlap_rms_uu_section_and_multiface_cmap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1) §5.1 same-track overlap detection
            ov_ass = root / "overlap.ass"
            ov_text = (
                "\ufeff[Script Info]\r\n"
                "PlayResX: 1920\r\nPlayResY: 1080\r\n"
                "YCbCr Matrix: TV.709\r\nScaledBorderAndShadow: yes\r\n"
                "[V4+ Styles]\r\n"
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\r\n"
                "Style: Lyric_JP,Arial,40,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,2,0,0,0,1\r\n"
                "[Events]\r\n"
                "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\r\n"
                "Dialogue: 0,0:00:01.00,0:00:04.00,Lyric_JP,,0,0,0,,Line one\r\n"
                "Dialogue: 0,0:00:03.00,0:00:06.00,Lyric_JP,,0,0,0,,Line two\r\n"
            )
            ov_ass.write_bytes(ov_text.encode("utf-8"))
            s51 = verify_ass_gates.audit_section_5_1_and_rule10(ov_ass, max_dur=10.0)
            self.assertGreater(s51["same_track_overlaps"], 0)
            self.assertFalse(s51["core_passed"])

            # 2) §5.2 20ms vocal RMS catches silent hallucination WAV & passes voiced WAV
            voc_dir_sil = root / "voc_silent"
            voc_dir_vox = root / "voc_voiced"
            _write_wav(voc_dir_sil / "ch01_vocals.wav", 10.0, amp=0.0)
            _write_wav(voc_dir_vox / "ch01_vocals.wav", 10.0, amp=0.25)
            manifest = {"chapters": [{"chapter_id": "ch01", "type": "song", "start_sec": 0.0, "end_sec": 10.0}]}
            single_cue_ass = (
                "[Events]\n"
                "Dialogue: 0,0:00:02.00,0:00:05.00,Lyric_JP,,0,0,0,,歌っている\n"
            )
            s52_sil = verify_ass_gates.audit_section_5_2_vocal_rms(single_cue_ass, manifest, voc_dir_sil)
            self.assertEqual(s52_sil["status"], "FAIL")
            self.assertGreater(s52_sil["silent_hallucinations_count"], 0)

            s52_vox = verify_ass_gates.audit_section_5_2_vocal_rms(single_cue_ass, manifest, voc_dir_vox)
            self.assertEqual(s52_vox["status"], "PASS")

            # 3) Strict SECTION_HDR_RE: UUencode line "[ABC123]" inside [Fonts] must NOT truncate payload!
            b_bracket = ass_core.ass_uu_decode(["[ABC123]"])
            uu_br = ass_core.ass_uu_encode(b_bracket)
            self.assertEqual(uu_br, ["[ABC123]"])
            fake_fonts_ass = "[Fonts]\nfontname: trick.ttf\n[ABC123]\n[Events]\n"
            extracted = verify_ass_gates.extract_embedded_fonts(fake_fonts_ass)
            self.assertEqual(extracted["trick.ttf"], b_bracket)

            # 4) Multi-face cmap not overwritten: Regular has 'A', Bold has 'B' under same family "DualFam"
            reg_bytes = _build_minimal_ttf(root / "reg.ttf", "DualFam", "Regular", "A", bold=False)
            bld_bytes = _build_minimal_ttf(root / "bld.ttf", "DualFam", "Bold", "B", bold=True)
            mf_ass = "\n".join([
                "[V4+ Styles]",
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
                "Style: Reg,DualFam,40,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,2,0,0,0,1",
                "Style: Bld,DualFam,40,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,0,0,2,0,0,0,1",
                "[Events]",
                "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
                "Dialogue: 0,0:00:01.00,0:00:02.00,Reg,,0,0,0,,A",
                "Dialogue: 0,0:00:02.00,0:00:03.00,Bld,,0,0,0,,B",
                "[Fonts]",
                "fontname: DualFam_Reg.ttf",
                *ass_core.ass_uu_encode(reg_bytes),
                "fontname: DualFam_Bld.ttf",
                *ass_core.ass_uu_encode(bld_bytes),
            ])
            dec1 = root / "dec"
            dec2 = root / "dec2"
            dec1.mkdir()
            dec2.mkdir()
            s54 = verify_ass_gates.audit_embedded_fonts_and_cmap(mf_ass, dec1)
            self.assertTrue(s54["passed"], f"Multi-face cmap should pass independently: {s54}")
            self.assertEqual(s54["missing_glyphs_count"], 0)
            # And if Reg tries to render 'B' (which only Bold has), it MUST catch the missing glyph!
            mf_bad = mf_ass.replace(",Reg,,0,0,0,,A", ",Reg,,0,0,0,,B")
            s54_bad = verify_ass_gates.audit_embedded_fonts_and_cmap(mf_bad, dec2)
            self.assertFalse(s54_bad["passed"])
            self.assertEqual(s54_bad["missing_glyphs_count"], 1)


if __name__ == "__main__":
    unittest.main()
