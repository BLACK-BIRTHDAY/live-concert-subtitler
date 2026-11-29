# -*- coding: utf-8 -*-
"""Unit tests for scripts/lcs_common.py."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import lcs_common


class TestToolRootAndEnv(unittest.TestCase):
    def test_default_tool_root_points_to_repo(self) -> None:
        expected = Path(__file__).resolve().parent.parent
        self.assertEqual(lcs_common.TOOL_ROOT.resolve(), expected.resolve())
        self.assertEqual(lcs_common.LIB_ROOT.resolve(), (expected / "library").resolve())

    def test_lcs_tool_root_override_and_zero_import_side_effects(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_root = Path(td) / "custom_root"
            fake_root.mkdir()
            env = os.environ.copy()
            env["LCS_TOOL_ROOT"] = str(fake_root)
            env["TEMP"] = r"C:\SentinelOriginalTemp"
            env["TMP"] = r"C:\SentinelOriginalTmp"
            code = (
                f"import os, sys, json; sys.path.insert(0, {str(SCRIPTS_DIR)!r}); "
                "import lcs_common; "
                "print(json.dumps({"
                "'tool_root': str(lcs_common.TOOL_ROOT), "
                "'lib_root': str(lcs_common.LIB_ROOT), "
                "'temp': os.environ.get('TEMP'), "
                "'tmp': os.environ.get('TMP')"
                "}))"
            )
            proc = subprocess.run(
                [sys.executable, "-B", "-c", code],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            data = json.loads(proc.stdout.strip())
            self.assertEqual(Path(data["tool_root"]).resolve(), fake_root.resolve())
            self.assertEqual(Path(data["lib_root"]).resolve(), (fake_root / "library").resolve())
            # Zero import-time env mutation.
            self.assertEqual(data["temp"], r"C:\SentinelOriginalTemp")
            self.assertEqual(data["tmp"], r"C:\SentinelOriginalTmp")

    def test_setup_d_drive_env_force_overwrites_temp_and_tmp(self) -> None:
        keys = [
            "TEMP", "TMP", "TMPDIR", "HF_HOME", "UV_CACHE_DIR",
            "UV_PYTHON_INSTALL_DIR", "MIOPEN_USER_DB_PATH",
            "MIOPEN_CUSTOM_CACHE_DIR", "PIP_CACHE_DIR", "TORCH_HOME",
            "XDG_CACHE_HOME", "NUMBA_CACHE_DIR", "POOCH_BASE_DIR",
            "HF_HUB_DISABLE_SYMLINKS_WARNING", "LCS_EXTRA_TEST_KEY",
        ]
        saved = {k: os.environ.get(k) for k in keys}
        try:
            with tempfile.TemporaryDirectory() as td:
                proj = Path(td) / "proj_env"
                proj.mkdir()
                os.environ["TEMP"] = r"C:\Users\fake\AppData\Local\Temp"
                os.environ["TMP"] = r"C:\Users\fake\AppData\Local\Temp"
                os.environ["TMPDIR"] = r"C:\Users\fake\AppData\Local\Temp"

                applied = lcs_common.setup_d_drive_env(
                    proj, extra={"LCS_EXTRA_TEST_KEY": "ok123"}
                )
                expected_tmp = str((proj.resolve() / "tmp"))
                self.assertEqual(os.environ["TEMP"], expected_tmp)
                self.assertEqual(os.environ["TMP"], expected_tmp)
                self.assertEqual(os.environ["TMPDIR"], expected_tmp)
                self.assertEqual(applied["TEMP"], expected_tmp)
                self.assertEqual(os.environ["LCS_EXTRA_TEST_KEY"], "ok123")
                self.assertTrue((proj / "tmp").is_dir())
                self.assertTrue((proj / "cache" / "pip").is_dir())
                self.assertEqual(os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"], "1")
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


class TestChapterAndManifestHelpers(unittest.TestCase):
    def test_normalize_chapter_id(self) -> None:
        self.assertEqual(lcs_common.normalize_chapter_id(2), "ch02")
        self.assertEqual(lcs_common.normalize_chapter_id("2"), "ch02")
        self.assertEqual(lcs_common.normalize_chapter_id("ch2"), "ch02")
        self.assertEqual(lcs_common.normalize_chapter_id("CH05"), "ch05")
        self.assertEqual(lcs_common.normalize_chapter_id("ch05_a"), "ch05_a")
        self.assertEqual(lcs_common.normalize_chapter_id("CH5_A"), "ch05_a")
        self.assertEqual(lcs_common.normalize_chapter_id("ch2b"), "ch02b")
        self.assertEqual(lcs_common.normalize_chapter_id("MC1"), "mc1")
        self.assertEqual(lcs_common.normalize_chapter_id(None), "")
        self.assertEqual(lcs_common.normalize_chapter_id(""), "")
        self.assertEqual(lcs_common.normalize_chapter_id(True), "")
        self.assertEqual(lcs_common.normalize_chapter_id(False), "")

    def test_chapter_num_from_id(self) -> None:
        self.assertEqual(lcs_common.chapter_num_from_id(7), 7)
        self.assertEqual(lcs_common.chapter_num_from_id("ch05_a"), 5)
        self.assertEqual(lcs_common.chapter_num_from_id("mc12"), 12)
        self.assertIsNone(lcs_common.chapter_num_from_id("opening_se"))
        self.assertIsNone(lcs_common.chapter_num_from_id(None))
        self.assertIsNone(lcs_common.chapter_num_from_id(True))

    def test_find_manifest_path_precedence_and_load(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            # Neither exists -> defaults to audio/manifest.json
            self.assertEqual(
                lcs_common.find_manifest_path(proj), proj / "audio" / "manifest.json"
            )
            with self.assertRaises(FileNotFoundError):
                lcs_common.load_manifest(proj)

            # Root manifest exists -> returns root manifest
            root_m = proj / "manifest.json"
            root_m.write_text('{"source": "root"}', encoding="utf-8-sig")
            self.assertEqual(lcs_common.find_manifest_path(proj), root_m)

            # Canonical audio/manifest.json overrides root manifest
            audio_m = proj / "audio" / "manifest.json"
            audio_m.parent.mkdir(parents=True, exist_ok=True)
            audio_m.write_text('\ufeff{"source": "audio"}', encoding="utf-8")
            self.assertEqual(lcs_common.find_manifest_path(proj), audio_m)
            data, used_path = lcs_common.load_manifest(proj)
            self.assertEqual(used_path, audio_m)
            self.assertEqual(data["source"], "audio")

            # Explicit override beats both
            custom_m = proj / "custom.json"
            custom_m.write_text('{"source": "explicit"}', encoding="utf-8")
            data2, used2 = lcs_common.load_manifest(proj, explicit=custom_m)
            self.assertEqual(used2, custom_m)
            self.assertEqual(data2["source"], "explicit")

            # Non-dict JSON rejected
            bad_m = proj / "bad.json"
            bad_m.write_text("[1, 2, 3]", encoding="utf-8")
            with self.assertRaises(ValueError):
                lcs_common.load_manifest(proj, explicit=bad_m)

    def test_is_song_chapter(self) -> None:
        self.assertTrue(lcs_common.is_song_chapter({"type": "song"}))
        self.assertTrue(lcs_common.is_song_chapter({"type": "song_plus_solo"}))
        self.assertTrue(lcs_common.is_song_chapter({"type": "encore_song"}))
        self.assertTrue(lcs_common.is_song_chapter({"type": "song_plus_mc"}))
        self.assertTrue(lcs_common.is_song_chapter({"type": "custom", "is_song": True}))
        self.assertTrue(lcs_common.is_song_chapter({"type": "custom", "is_song": "true"}))
        # Explicit is_song: False overrides song type
        self.assertFalse(lcs_common.is_song_chapter({"type": "song", "is_song": False}))
        self.assertFalse(lcs_common.is_song_chapter({"type": "encore_song", "is_song": "false"}))
        # Non-song types
        for non_song in ("mc", "solo", "opening_se", "curtain_call", "narration", "relay", "non_song"):
            self.assertFalse(lcs_common.is_song_chapter({"type": non_song}), non_song)
        self.assertFalse(lcs_common.is_song_chapter({}))

    def test_meta_abs_start_and_duration(self) -> None:
        self.assertEqual(lcs_common.meta_abs_start({"abs_start_sec": 12.5, "start_sec": 99.0}), 12.5)
        self.assertEqual(lcs_common.meta_abs_start({"abs_start": 34.0, "start_sec": 99.0}), 34.0)
        self.assertEqual(lcs_common.meta_abs_start({"start_sec": 56.25}), 56.25)
        ch_map = {"ch03": {"start_sec": 120.5}}
        self.assertEqual(lcs_common.meta_abs_start({"chapter_id": "CH3"}, ch_map=ch_map), 120.5)
        self.assertIsNone(lcs_common.meta_abs_start_opt({"chapter_id": "ch99"}, ch_map=ch_map))
        self.assertEqual(lcs_common.meta_abs_start({"chapter_id": "ch99"}, ch_map=ch_map), 0.0)
        self.assertEqual(lcs_common.meta_duration({"duration_sec": 45.0}), 45.0)
        self.assertEqual(lcs_common.meta_duration({"start_sec": 10.0, "end_sec": 35.5}), 25.5)


class TestAtomicIOAndSecurity(unittest.TestCase):
    def test_atomic_write_json_and_copy_same_file_safe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / "sub" / "data.json"
            payload = {"title": "迷星叫", "nums": [1, 2, 3]}
            lcs_common.atomic_write_json(p, payload)
            self.assertEqual(lcs_common.read_json(p), payload)
            # Ensure no leftover temp siblings
            leftovers = [f for f in p.parent.iterdir() if f.name.endswith(".tmp")]
            self.assertEqual(leftovers, [])

            # atomic_copy onto itself must not raise SameFileError
            lcs_common.atomic_copy(p, p)
            self.assertEqual(lcs_common.read_json(p), payload)

            # atomic_copy to a new destination
            dst = root / "copy" / "data_copy.json"
            lcs_common.atomic_copy(p, dst)
            self.assertEqual(lcs_common.read_json(dst), payload)

            with self.assertRaises(FileNotFoundError):
                lcs_common.atomic_copy(root / "missing.json", dst)

    def test_validate_safe_slug_and_ensure_within(self) -> None:
        self.assertEqual(lcs_common.validate_safe_slug("ave_mujica"), "ave_mujica")
        self.assertEqual(lcs_common.validate_safe_slug("symbol_i_delta-2.0"), "symbol_i_delta-2.0")
        for bad in (
            "",
            "   ",
            "../secret",
            "a/b",
            r"a\b",
            "foo..bar",
            "trailing.",
            "CON",
            "nul.json",
            "bad:name",
        ):
            with self.assertRaises(ValueError, msg=f"Should reject {bad!r}"):
                lcs_common.validate_safe_slug(bad)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "sandbox"
            root.mkdir()
            inside = lcs_common.ensure_within(root / "a" / "b.json", root)
            self.assertTrue(inside.is_relative_to(root.resolve()))
            with self.assertRaises(ValueError):
                lcs_common.ensure_within(root / ".." / "outside.json", root)

    def test_resolve_dual_day_candidates_and_find_first(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            concert = Path(td) / "concert"
            day1 = concert / "day1"
            day1.mkdir(parents=True)
            cands = lcs_common.resolve_dual_day_candidates(
                day1, ["translations/songs/s1.json"]
            )
            # Day-local precedes shared parent, and includes translations/s1.json variant
            self.assertEqual(cands[0], (day1 / "translations" / "songs" / "s1.json").resolve())
            self.assertIn((day1 / "translations" / "s1.json").resolve(), cands)
            self.assertIn((concert / "translations" / "songs" / "s1.json").resolve(), cands)
            self.assertIn((concert / "translations" / "s1.json").resolve(), cands)
            self.assertLess(
                cands.index((day1 / "translations" / "songs" / "s1.json").resolve()),
                cands.index((concert / "translations" / "songs" / "s1.json").resolve()),
            )

            shared_file = concert / "translations" / "s1.json"
            shared_file.parent.mkdir(parents=True, exist_ok=True)
            shared_file.write_text("{}", encoding="utf-8")
            self.assertEqual(lcs_common.find_first_existing(cands), shared_file.resolve())


if __name__ == "__main__":
    unittest.main()
