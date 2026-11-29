# -*- coding: utf-8 -*-
"""Deterministic unit tests covering all 8 Live Concert Subtitler workflow optimizations:
  1. Colab Opt A: bootstrap || encode/upload + streaming .ready queue
  2. Colab Opt B: --task warmup + --reuse-session + warm_session.json discovery
  3. Colab Opt 4: --proj-dirs multi-project batching + per-project landing & fallback
  4. MC Opt 1   : slice-level Haas + lazy CPU Whisper hybrid fallback & [HYBRID_WHISPER]
  5. Opt 2      : preview_theme_frames.py timestamp selection (style & verify)
  6. Opt 3      : run_pipeline.py status dashboard & idempotent stage command builder
  7. Opt 5      : library_manager.py fetch-lrc candidate picker & prepare-song CLI e2e
  8. Opt 6      : draft_mc_bilingual.py contextual speaker soft suggestions
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import colab_async_runner
import draft_mc_bilingual
import lcs_common
import library_manager
import preview_theme_frames
import run_pipeline
import transcribe_mc_local


def _make_sine(freq_hz: float, dur_sec: float, sr: int = 16000, amp: float = 0.20) -> np.ndarray:
    n = int(round(dur_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)


def _seed_song_project(proj: Path, chapters: list[str]) -> None:
    (proj / "audio" / "chapters_flac").mkdir(parents=True, exist_ok=True)
    ch_rows = []
    t_cur = 0.0
    for idx, ch in enumerate(chapters, 1):
        ch_rows.append(
            {
                "chapter": idx,
                "chapter_id": ch,
                "id": ch,
                "title": f"Song {ch}",
                "type": "song",
                "is_song": True,
                "start_sec": t_cur,
                "end_sec": t_cur + 200.0,
                "duration_sec": 200.0,
            }
        )
        t_cur += 200.0
        (proj / "audio" / "chapters_flac" / f"{ch}.flac").write_bytes(b"FAKE_FLAC_" + ch.encode("ascii"))
    lcs_common.atomic_write_json(
        proj / "audio" / "manifest.json",
        {
            "schema_version": 1,
            "band": "mygo",
            "concert_title": proj.name,
            "master_duration_sec": t_cur,
            "chapters": ch_rows,
            "mc_segments": [],
        },
    )


class TestColabOptimizations(unittest.TestCase):
    def test_opt_a_remote_workers_ast_and_upload_ready_marker(self) -> None:
        # All remote worker payloads must be syntactically valid Python
        for name in (
            "REMOTE_BOOTSTRAP_WORKER",
            "REMOTE_IDLE_WATCHDOG",
            "REMOTE_SEP_WORKER",
            "REMOTE_SONGPACK_WORKER",
        ):
            src = getattr(colab_async_runner, name)
            ast.parse(src, filename=f"<{name}>")

        # Verify upload_file(..., ready_marker=...) generates valid AST & atomically writes .ready
        # for BOTH single-shot (<= CHUNK_BYTES) and chunked (> CHUNK_BYTES) paths.
        for chunk_limit, payload in ((1024 * 1024, b"single_shot_flac_bytes"), (12, b"chunked_upload_payload_0123456789")):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                local_src = root / "ch02.flac"
                local_src.write_bytes(payload)
                rem_dst = root / "remote_in" / "ch02.flac"
                rem_ready = root / "remote_in" / "ch02.flac.ready"
                parts_store: dict[str, bytes] = {}
                runner = colab_async_runner.ColabRunner(
                    colab_exe=root / "colab.exe",
                    work_dir=root / "work",
                    session="s-ready-test",
                    colab_home=root / "home",
                )
                captured_verify: list[str] = []

                def fake_cli_retry(*args: str, **_kw):
                    # upload -s <sess> <local_part> <remote_rel>
                    if args and args[0] == "upload":
                        loc_p = Path(args[3])
                        rem_rel = args[4]
                        if "/p" in rem_rel:
                            parts_store[rem_rel.rsplit("/", 1)[-1]] = loc_p.read_bytes()
                        else:
                            rem_dst.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(loc_p, rem_dst)
                    return subprocess.CompletedProcess(list(args), 0, "ok", "")

                def fake_exec_py(code: str, **_kw):
                    ast.parse(code)
                    if "UPLOAD_VERIFIED" in code:
                        captured_verify.append(code)
                        if "glob.glob" in code:
                            # Materialize fake chunk parts into a local dir and execute the merge+verify script
                            pdir_local = root / "fake_parts"
                            pdir_local.mkdir(parents=True, exist_ok=True)
                            for pname, pbytes in parts_store.items():
                                (pdir_local / pname).write_bytes(pbytes)
                            rem_dst.parent.mkdir(parents=True, exist_ok=True)
                            adapted = code.replace(
                                code.split("pdir = ", 1)[1].splitlines()[0],
                                repr(str(pdir_local)),
                            )
                            buf = io.StringIO()
                            with contextlib.redirect_stdout(buf):
                                exec(compile(adapted, "<merge_verify>", "exec"), {})
                            return subprocess.CompletedProcess([], 0, buf.getvalue(), "")
                        buf = io.StringIO()
                        with contextlib.redirect_stdout(buf):
                            exec(compile(code, "<single_verify>", "exec"), {})
                        return subprocess.CompletedProcess([], 0, buf.getvalue(), "")
                    return subprocess.CompletedProcess([], 0, "OK", "")

                with (
                    mock.patch.object(colab_async_runner, "CHUNK_BYTES", chunk_limit),
                    mock.patch.object(runner, "_cli_with_retry", side_effect=fake_cli_retry),
                    mock.patch.object(runner, "exec_py", side_effect=fake_exec_py),
                ):
                    with contextlib.redirect_stdout(io.StringIO()):
                        runner.upload_file(local_src, str(rem_dst), ready_marker=str(rem_ready))

                self.assertEqual(len(captured_verify), 1)
                self.assertIn("os.replace(rtmp, rm)", captured_verify[0])
                self.assertTrue(rem_ready.is_file())
                self.assertEqual(rem_ready.read_text(encoding="utf-8"), "ok")
                self.assertEqual(rem_dst.read_bytes(), payload)

    def test_opt_a_songpack_bootstrap_before_encode_and_streaming_queue(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proj = root / "concert_day1"
            _seed_song_project(proj, ["ch02"])
            work_dir = root / "work"
            home_dir = root / "home"
            events: list[str] = []
            ready_markers_seen: list[str | None] = []
            flags_written: list[str] = []
            cfg_snapshot: dict = {}

            def fake_prepare_flac(src: Path, dst: Path, trim_sec=None) -> Path:
                events.append(f"encode:{dst.stem}")
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(b"PRE_ENCODED_FLAC")
                return dst

            def fake_decode_flac(flac_path: Path, wav_path: Path) -> None:
                wav_path.parent.mkdir(parents=True, exist_ok=True)
                wav_path.write_bytes(b"RIFF" + b"\x00" * 2048)
                flac_path.unlink(missing_ok=True)

            def fake_ensure_boot(self, **_kw):
                events.append("bootstrap")
                return 101, False

            def fake_launch_bg(self, cmd_list, status_remote, log_remote, **_kw):
                events.append(f"launch:{Path(cmd_list[2]).name}")
                return 202

            def fake_upload(self, local_p: Path, remote_p: str, ready_marker: str | None = None) -> None:
                if remote_p.endswith("songpack_cfg.json"):
                    cfg_snapshot.update(json.loads(local_p.read_text(encoding="utf-8")))
                if remote_p.startswith("/content/work/in/"):
                    events.append(f"upload:{Path(remote_p).name}")
                    ready_markers_seen.append(ready_marker)

            def fake_write_flag(self, remote_p: str, payload=None) -> None:
                events.append(f"flag:{Path(remote_p).name}")
                flags_written.append(remote_p)

            def fake_download(self, remote_p: str, local_p: Path, **_kw) -> None:
                local_p.parent.mkdir(parents=True, exist_ok=True)
                if remote_p.endswith("_asr.json"):
                    lcs_common.atomic_write_json(local_p, {"segments": [], "gap_recovery_applied": True})
                else:
                    local_p.write_bytes(b"FAKE_VOCALS_FLAC")

            def fake_poll(self, pid, status_remote, log_remote, poll_sec, max_job_sec, on_poll=None, **_kw):
                st = {"state": "done", "completed": ["ch02"], "raw_completed": []}
                if on_poll:
                    on_poll(st)
                return st

            with (
                mock.patch.object(colab_async_runner, "prepare_upload_flac", side_effect=fake_prepare_flac),
                mock.patch.object(colab_async_runner, "decode_vocals_flac_to_wav", side_effect=fake_decode_flac),
                mock.patch.object(colab_async_runner.ColabRunner, "acquire_session", return_value=(True, "ok", "L4", False)),
                mock.patch.object(colab_async_runner.ColabRunner, "touch_active_job_lock", return_value=True),
                mock.patch.object(colab_async_runner.ColabRunner, "prepare_run_workspace", return_value=None),
                mock.patch.object(colab_async_runner.ColabRunner, "ensure_remote_bootstrap", autospec=True, side_effect=fake_ensure_boot),
                mock.patch.object(colab_async_runner.ColabRunner, "upload_file", autospec=True, side_effect=fake_upload),
                mock.patch.object(colab_async_runner.ColabRunner, "launch_background", autospec=True, side_effect=fake_launch_bg),
                mock.patch.object(colab_async_runner.ColabRunner, "write_remote_flag", autospec=True, side_effect=fake_write_flag),
                mock.patch.object(colab_async_runner.ColabRunner, "download_file", autospec=True, side_effect=fake_download),
                mock.patch.object(colab_async_runner.ColabRunner, "poll_remote_job", autospec=True, side_effect=fake_poll),
                mock.patch.object(colab_async_runner.ColabRunner, "stop", return_value=None),
                mock.patch.object(colab_async_runner.ColabRunner, "check_orphan_assignments", return_value=None),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = colab_async_runner.main(
                    [
                        "--task", "song-pack",
                        "--proj-dir", str(proj),
                        "--work-dir", str(work_dir),
                        "--colab-home", str(home_dir),
                        "--session", "s-opt-a",
                    ]
                )

            self.assertEqual(rc, 0)
            self.assertLess(events.index("bootstrap"), events.index("encode:ch02"))
            self.assertLess(events.index("launch:songpack_worker.py"), events.index("encode:ch02"))
            self.assertLess(events.index("upload:ch02.flac"), events.index("flag:_upload_done.flag"))
            self.assertEqual(ready_markers_seen, ["/content/work/in/ch02.flac.ready"])
            self.assertIn(colab_async_runner.REMOTE_UPLOAD_DONE, flags_written)
            self.assertTrue(cfg_snapshot.get("queue_mode"))
            self.assertEqual(cfg_snapshot.get("upload_done_file"), colab_async_runner.REMOTE_UPLOAD_DONE)
            self.assertTrue((proj / "align" / "asr" / "ch02_asr.json").is_file())
            self.assertTrue((proj / "audio" / "vocals_16k" / "ch02_vocals.wav").is_file())

    def test_opt_b_warmup_reuse_session_ping_fallback_and_warm_json_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runner = colab_async_runner.ColabRunner(
                colab_exe=root / "colab.exe",
                work_dir=root / "work",
                session="lcs-warm-01",
                colab_home=root / "home",
            )

            # 1) Live ping -> reuses session without calling provision_chain()
            with (
                mock.patch.object(runner, "ping_session", return_value=(True, "COLAB_PING_OK")) as m_ping,
                mock.patch.object(runner, "provision_chain", return_value=(True, "fresh", "L4")) as m_prov,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                ok, _msg, gpu, reused = runner.acquire_session(["L4", "A100"], False, 180.0, reuse_session=True)
            self.assertTrue(ok)
            self.assertEqual(gpu, "REUSED")
            self.assertTrue(reused)
            m_ping.assert_called_once()
            m_prov.assert_not_called()

            # 2) Failed ping -> cleanly falls back to provision_chain()
            with (
                mock.patch.object(runner, "ping_session", return_value=(False, "Session gone")) as m_ping2,
                mock.patch.object(runner, "provision_chain", return_value=(True, "fresh", "A100")) as m_prov2,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                ok2, _msg2, gpu2, reused2 = runner.acquire_session(["L4", "A100"], False, 180.0, reuse_session=True)
            self.assertTrue(ok2)
            self.assertEqual(gpu2, "A100")
            self.assertFalse(reused2)
            m_ping2.assert_called_once()
            m_prov2.assert_called_once()

            # 3) Skip redundant bootstrap when bootstrap_ready.json state == "ready" for matching models
            ready_status = {
                "state": "ready",
                "alive": False,
                "pid": None,
                "data": {
                    "state": "ready",
                    "model": "mel_band_roformer_kim_ft2_bleedless_unwa.ckpt",
                    "include_whisper": True,
                    "whisper_model": "large-v3-turbo",
                },
            }
            with (
                mock.patch.object(runner, "check_bootstrap_status", return_value=ready_status),
                mock.patch.object(runner, "upload_file") as m_up,
                mock.patch.object(runner, "launch_background") as m_bg,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                bpid, already_ready = runner.ensure_remote_bootstrap(
                    model="mel_band_roformer_kim_ft2_bleedless_unwa.ckpt",
                    overlap=2,
                    whisper_model="large-v3-turbo",
                    include_whisper=True,
                )
            self.assertIsNone(bpid)
            self.assertTrue(already_ready)
            m_up.assert_not_called()
            m_bg.assert_not_called()

            # 4) --task warmup writes warm_session.json -> subsequent --reuse-session discovers it automatically
            proj = root / "concert_warm"
            _seed_song_project(proj, ["ch02"])
            work_dir = root / "work_e2e"
            home_dir = root / "home_e2e"

            with (
                mock.patch.object(colab_async_runner.ColabRunner, "acquire_session", return_value=(True, "ok", "L4", False)),
                mock.patch.object(colab_async_runner.ColabRunner, "clear_active_job_lock", return_value=None) as m_clr,
                mock.patch.object(colab_async_runner.ColabRunner, "ensure_remote_bootstrap", return_value=(555, False)),
                mock.patch.object(colab_async_runner.ColabRunner, "launch_idle_watchdog", return_value=666) as m_wd,
                mock.patch.object(colab_async_runner.ColabRunner, "stop") as m_stop,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc_warm = colab_async_runner.main(
                    [
                        "--task", "warmup",
                        "--gpu-chain", "L4,A100",
                        "--idle-timeout-sec", "600",
                        "--session", "lcs-warm-auto",
                        "--work-dir", str(work_dir),
                        "--colab-home", str(home_dir),
                    ]
                )
            self.assertEqual(rc_warm, 0)
            m_clr.assert_called_once()
            m_wd.assert_called_once_with(600.0, bootstrap_pid=555)
            m_stop.assert_not_called()
            warm_json_p = work_dir / "warm_session.json"
            self.assertTrue(warm_json_p.is_file())
            self.assertEqual(lcs_common.read_json(warm_json_p)["session"], "lcs-warm-auto")

            seen_sessions: list[str] = []
            lock_tags: list[str] = []

            def spy_acquire(self, gpus, high_mem, timeout_sec, *, reuse_session=False):
                seen_sessions.append(f"{self.session}:reuse={reuse_session}")
                return True, "COLAB_PING_OK", "REUSED", True

            def spy_lock(self, job_tag=""):
                lock_tags.append(job_tag)
                return True

            def fake_prepare_flac(src: Path, dst: Path, trim_sec=None) -> Path:
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(b"FLAC")
                return dst

            def fake_decode_flac(flac_path: Path, wav_path: Path) -> None:
                wav_path.parent.mkdir(parents=True, exist_ok=True)
                wav_path.write_bytes(b"RIFF" + b"\x00" * 2048)
                flac_path.unlink(missing_ok=True)

            def fake_dl(self, remote_p: str, local_p: Path, **_kw) -> None:
                local_p.parent.mkdir(parents=True, exist_ok=True)
                if remote_p.endswith("_asr.json"):
                    lcs_common.atomic_write_json(local_p, {"segments": [], "gap_recovery_applied": True})
                else:
                    local_p.write_bytes(b"VOC_FLAC")

            def fake_poll(self, pid, status_remote, log_remote, poll_sec, max_job_sec, on_poll=None, **_kw):
                st = {"state": "done", "completed": ["ch02"], "raw_completed": []}
                if on_poll:
                    on_poll(st)
                return st

            with (
                mock.patch.object(colab_async_runner, "prepare_upload_flac", side_effect=fake_prepare_flac),
                mock.patch.object(colab_async_runner, "decode_vocals_flac_to_wav", side_effect=fake_decode_flac),
                mock.patch.object(colab_async_runner.ColabRunner, "acquire_session", autospec=True, side_effect=spy_acquire),
                mock.patch.object(colab_async_runner.ColabRunner, "touch_active_job_lock", autospec=True, side_effect=spy_lock),
                mock.patch.object(colab_async_runner.ColabRunner, "prepare_run_workspace", return_value=None),
                mock.patch.object(colab_async_runner.ColabRunner, "check_bootstrap_status", return_value=ready_status),
                mock.patch.object(colab_async_runner.ColabRunner, "upload_file", return_value=None) as m_up_reuse,
                mock.patch.object(colab_async_runner.ColabRunner, "launch_background", return_value=777) as m_bg_reuse,
                mock.patch.object(colab_async_runner.ColabRunner, "write_remote_flag", return_value=None),
                mock.patch.object(colab_async_runner.ColabRunner, "download_file", autospec=True, side_effect=fake_dl),
                mock.patch.object(colab_async_runner.ColabRunner, "poll_remote_job", autospec=True, side_effect=fake_poll),
                mock.patch.object(colab_async_runner.ColabRunner, "stop", return_value=None),
                mock.patch.object(colab_async_runner.ColabRunner, "check_orphan_assignments", return_value=None),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc_sp = colab_async_runner.main(
                    [
                        "--task", "song-pack",
                        "--proj-dir", str(proj),
                        "--reuse-session",
                        "--work-dir", str(work_dir),
                        "--colab-home", str(home_dir),
                    ]
                )
            self.assertEqual(rc_sp, 0)
            self.assertEqual(seen_sessions, ["lcs-warm-auto:reuse=True"])
            self.assertEqual(lock_tags, ["song-pack"])
            # Bootstrap worker must NOT be launched again when bootstrap_ready.json is already "ready"
            self.assertEqual(m_bg_reuse.call_count, 1)
            uploaded_remotes = [call.args[1] for call in m_up_reuse.call_args_list]
            self.assertNotIn("/content/work/bootstrap_worker.py", uploaded_remotes)

    def test_opt_4_multi_project_batching_keys_landing_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            day1 = root / "day1"
            day2 = root / "day2"
            _seed_song_project(day1, ["ch02"])
            _seed_song_project(day2, ["ch02", "ch03"])

            resolved = colab_async_runner.resolve_project_dirs(day1, [day2, day1])
            self.assertEqual(resolved, [day1.resolve(), day2.resolve()])

            single_jobs, single_total = colab_async_runner.collect_project_jobs([day1.resolve()], "song-pack")
            self.assertEqual(single_total, 1)
            self.assertEqual([j["key"] for j in single_jobs], ["ch02"])

            multi_jobs, multi_total = colab_async_runner.collect_project_jobs(
                [day1.resolve(), day2.resolve()], "song-pack"
            )
            self.assertEqual(multi_total, 3)
            self.assertEqual([j["key"] for j in multi_jobs], ["p0_ch02", "p1_ch02", "p1_ch03"])
            self.assertEqual(multi_jobs[0]["proj_dir"], day1.resolve())
            self.assertEqual(multi_jobs[1]["proj_dir"], day2.resolve())

            # End-to-end mocked multi-project song-pack landing routes p0_ch02 -> day1 and p1_ch02/p1_ch03 -> day2
            def fake_prepare_flac(src: Path, dst: Path, trim_sec=None) -> Path:
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(b"FLAC")
                return dst

            def fake_decode_flac(flac_path: Path, wav_path: Path) -> None:
                wav_path.parent.mkdir(parents=True, exist_ok=True)
                wav_path.write_bytes(b"RIFF_" + flac_path.stem.encode("ascii") + b"\x00" * 2048)
                flac_path.unlink(missing_ok=True)

            def fake_dl(self, remote_p: str, local_p: Path, **_kw) -> None:
                local_p.parent.mkdir(parents=True, exist_ok=True)
                if remote_p.endswith("_asr.json"):
                    key_tag = Path(remote_p).name.replace("_asr.json", "")
                    lcs_common.atomic_write_json(local_p, {"tag": key_tag, "segments": [], "gap_recovery_applied": True})
                else:
                    local_p.write_bytes(b"VOC_FLAC")

            def fake_poll(self, pid, status_remote, log_remote, poll_sec, max_job_sec, on_poll=None, **_kw):
                st = {"state": "done", "completed": ["p0_ch02", "p1_ch02", "p1_ch03"], "raw_completed": []}
                if on_poll:
                    on_poll(st)
                return st

            with (
                mock.patch.object(colab_async_runner, "prepare_upload_flac", side_effect=fake_prepare_flac),
                mock.patch.object(colab_async_runner, "decode_vocals_flac_to_wav", side_effect=fake_decode_flac),
                mock.patch.object(colab_async_runner.ColabRunner, "acquire_session", return_value=(True, "ok", "A100", False)),
                mock.patch.object(colab_async_runner.ColabRunner, "touch_active_job_lock", return_value=True),
                mock.patch.object(colab_async_runner.ColabRunner, "prepare_run_workspace", return_value=None),
                mock.patch.object(colab_async_runner.ColabRunner, "ensure_remote_bootstrap", return_value=(111, False)),
                mock.patch.object(colab_async_runner.ColabRunner, "upload_file", return_value=None),
                mock.patch.object(colab_async_runner.ColabRunner, "launch_background", return_value=222),
                mock.patch.object(colab_async_runner.ColabRunner, "write_remote_flag", return_value=None),
                mock.patch.object(colab_async_runner.ColabRunner, "download_file", autospec=True, side_effect=fake_dl),
                mock.patch.object(colab_async_runner.ColabRunner, "poll_remote_job", autospec=True, side_effect=fake_poll),
                mock.patch.object(colab_async_runner.ColabRunner, "stop", return_value=None),
                mock.patch.object(colab_async_runner.ColabRunner, "check_orphan_assignments", return_value=None),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = colab_async_runner.main(
                    [
                        "--task", "song-pack",
                        "--proj-dirs", str(day1), str(day2),
                        "--gpu-chain", "A100,L4",
                        "--work-dir", str(root / "work"),
                        "--colab-home", str(root / "home"),
                        "--session", "s-multi",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(lcs_common.read_json(day1 / "align" / "asr" / "ch02_asr.json")["tag"], "p0_ch02")
            self.assertEqual(lcs_common.read_json(day2 / "align" / "asr" / "ch02_asr.json")["tag"], "p1_ch02")
            self.assertEqual(lcs_common.read_json(day2 / "align" / "asr" / "ch03_asr.json")["tag"], "p1_ch03")
            self.assertTrue((day1 / "audio" / "vocals_16k" / "ch02_vocals.wav").is_file())
            self.assertTrue((day2 / "audio" / "vocals_16k" / "ch02_vocals.wav").is_file())
            self.assertTrue((day2 / "audio" / "vocals_16k" / "ch03_vocals.wav").is_file())

            # Per-project fallback dispatch
            fb_calls: list[tuple[Path, list[str], Path, Path]] = []

            def fake_local_fb(args, remaining, raw_chapters, vocals_dir, asr_dir, *, proj_dir=None):
                fb_calls.append((proj_dir, list(remaining), vocals_dir, asr_dir))
                return 0

            ns = SimpleNamespace(proj_dir=None, force=False)
            with mock.patch.object(colab_async_runner, "run_local_songpack_fallback", side_effect=fake_local_fb):
                rc_fb = colab_async_runner.run_multi_project_fallback(ns, multi_jobs, "song-pack")
            self.assertEqual(rc_fb, 0)
            self.assertEqual(len(fb_calls), 2)
            self.assertEqual(fb_calls[0][0], day1.resolve())
            self.assertEqual(fb_calls[0][1], ["ch02"])
            self.assertEqual(fb_calls[1][0], day2.resolve())
            self.assertEqual(fb_calls[1][1], ["ch02", "ch03"])


class TestMcHybridFallback(unittest.TestCase):
    def test_opt_1_vocal_band_rms_anomaly_detection_lazy_whisper_and_review_tag(self) -> None:
        # 1) Vocal-band (300-3400Hz) RMS discriminates 1kHz speech vs 80Hz rumble vs silence
        speech_1k = _make_sine(1000.0, 2.0, amp=0.20)
        rumble_80 = _make_sine(80.0, 2.0, amp=0.20)
        silence = np.zeros(16000 * 2, dtype=np.float32)

        db_speech = transcribe_mc_local.compute_vocal_band_rms_db(speech_1k, sr=16000)
        db_rumble = transcribe_mc_local.compute_vocal_band_rms_db(rumble_80, sr=16000)
        db_silence = transcribe_mc_local.compute_vocal_band_rms_db(silence, sr=16000)
        self.assertGreater(db_speech, -22.0)
        self.assertLess(db_rumble, -45.0)
        self.assertEqual(db_silence, -120.0)

        # 2) detect_haas_anomalous_slices
        speech_5s = _make_sine(1000.0, 5.0, amp=0.20)
        speech_2s = _make_sine(1000.0, 2.0, amp=0.20)
        silence_5s = np.zeros(16000 * 5, dtype=np.float32)

        records = [
            {"idx": 0, "start": 0.0, "end": 5.0, "haas_text": "", "clip": speech_5s},
            {"idx": 1, "start": 5.0, "end": 10.0, "haas_text": "あ", "clip": speech_5s},
            {"idx": 2, "start": 10.0, "end": 15.0, "haas_text": "皆さんこんばんは本当にありがとう", "clip": speech_5s},
            {"idx": 3, "start": 15.0, "end": 17.0, "haas_text": "", "clip": speech_2s},
            {"idx": 4, "start": 17.0, "end": 22.0, "haas_text": "", "clip": silence_5s},
        ]
        anoms = transcribe_mc_local.detect_haas_anomalous_slices(records)
        self.assertEqual([a["idx"] for a in anoms], [0, 1])
        self.assertEqual(anoms[0]["anomaly_reason"], "empty")
        self.assertEqual(anoms[1]["anomaly_reason"], "sparse")

        # Quiet master adaptive threshold lowers threshold so -34 dBFS speech slice is still caught
        quiet_anoms = transcribe_mc_local.detect_haas_anomalous_slices(
            [{"idx": 9, "start": 0.0, "end": 4.0, "haas_text": "", "vocal_rms_db": -34.0}],
            chapter_p95_db=-24.0,
            speech_db=-28.0,
        )
        self.assertEqual(len(quiet_anoms), 1)
        self.assertEqual(quiet_anoms[0]["idx"], 9)

        # 3) apply_hybrid_whisper_fallback: lazy factory NOT called when 0 anomalies
        factory_calls = 0

        class _FakeHybridWhisper:
            def __init__(self) -> None:
                self.calls = 0

            def transcribe(self, clip, **kw):
                self.calls += 1
                if self.calls == 1:
                    seg = SimpleNamespace(
                        start=0.5,
                        end=3.5,
                        text="今日は本当にありがとう！",
                        avg_logprob=-0.18,
                        no_speech_prob=0.04,
                        words=[
                            SimpleNamespace(start=0.5, end=1.8, word="今日は本当に", probability=0.92),
                            SimpleNamespace(start=1.8, end=3.5, word="ありがとう！", probability=0.95),
                        ],
                    )
                    return [seg], None
                # Second call returns a known Whisper hallucination -> must be rejected
                hall = SimpleNamespace(
                    start=0.5,
                    end=3.0,
                    text="ご視聴ありがとうございました",
                    avg_logprob=-0.25,
                    no_speech_prob=0.10,
                    words=[SimpleNamespace(start=0.5, end=3.0, word="ご視聴ありがとうございました", probability=0.80)],
                )
                return [hall], None

        fake_model = _FakeHybridWhisper()

        def factory():
            nonlocal factory_calls
            factory_calls += 1
            return fake_model

        reps0, cnt0 = transcribe_mc_local.apply_hybrid_whisper_fallback([], model_factory=factory)
        self.assertEqual(reps0, {})
        self.assertEqual(cnt0, 0)
        self.assertEqual(factory_calls, 0)

        # Called ONCE when anomalies exist; replaces richer slice and rejects hallucination
        reps, cnt = transcribe_mc_local.apply_hybrid_whisper_fallback(anoms, model_factory=factory, dur=25.0)
        self.assertEqual(factory_calls, 1)
        self.assertEqual(cnt, 1)
        self.assertIn(0, reps)
        self.assertNotIn(1, reps)
        seg0 = reps[0][0]
        self.assertEqual(seg0["engine_fallback"], "whisper_hybrid")
        self.assertEqual(seg0["text"], "今日は本当にありがとう！")
        self.assertAlmostEqual(seg0["avg_logprob"], -0.18, places=3)

        # 4) [HYBRID_WHISPER] tag in mc_review_list.txt + hybrid_whisper_segs in local_mc_summary.json
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            lcs_common.atomic_write_json(
                out_dir / "ch04_whisper_mc.json",
                {
                    "model": "haas-ja-v1.0-q8_0-vulkan0-2pass",
                    "abs_start_sec": 600.0,
                    "segments": [
                        {
                            "start": 10.0,
                            "end": 14.0,
                            "text": "今日は本当にありがとう！",
                            "avg_logprob": -0.18,
                            "engine_fallback": "whisper_hybrid",
                        }
                    ],
                },
            )
            trap_re = transcribe_mc_local.build_trap_regex(None)
            flagged, rev_p = transcribe_mc_local.rebuild_merged_outputs(
                [{"mc_id": "ch04", "abs_start_sec": 600.0}], out_dir, trap_re, glossary_loaded=False
            )
            self.assertEqual(flagged, 1)
            rev_txt = rev_p.read_text(encoding="utf-8")
            self.assertIn("[HYBRID_WHISPER]", rev_txt)
            self.assertIn("今日は本当にありがとう！", rev_txt)
            summary = lcs_common.read_json(out_dir / "local_mc_summary.json")
            self.assertEqual(summary["mcs"][0]["hybrid_whisper_segs"], 1)


class TestPreviewAndPipelineOrchestrator(unittest.TestCase):
    def test_opt_2_preview_theme_frames_timestamp_pickers(self) -> None:
        # 1) pick_style_timestamps with probe chapters (brief <45s ch01 -> uses ch02; titled MC chapter)
        probe = {
            "format": {"duration": "1800.0"},
            "chapters": [
                {"start_time": "0.0", "end_time": "30.0", "tags": {"title": "Opening SE"}},
                {"start_time": "30.0", "end_time": "230.0", "tags": {"title": "Song 1"}},
                {"start_time": "230.0", "end_time": "1000.0", "tags": {"title": "Song 2"}},
                {"start_time": "1000.0", "end_time": "1400.0", "tags": {"title": "MC 1"}},
                {"start_time": "1400.0", "end_time": "1800.0", "tags": {"title": "Song 3"}},
            ],
        }
        ts = preview_theme_frames.pick_style_timestamps(probe)
        self.assertEqual(len(ts), 3)
        self.assertAlmostEqual(ts[0], 50.0, places=2)  # 30 + 10% of 200s
        self.assertAlmostEqual(ts[1], 499.5, places=2)  # 230 + 35% of 770s
        self.assertAlmostEqual(ts[2], 1200.0, places=2)  # midpoint of MC 1

        # With untitled chapters, falls back to ~70% late chapter
        probe_no_mc_title = {
            "format": {"duration": "1800.0"},
            "chapters": [
                {"start_time": "0.0", "end_time": "300.0"},
                {"start_time": "300.0", "end_time": "1000.0"},
                {"start_time": "1000.0", "end_time": "1800.0"},
            ],
        }
        ts_no_title = preview_theme_frames.pick_style_timestamps(probe_no_mc_title)
        self.assertEqual(ts_no_title, [30.0, 545.0, 1400.0])

        # Fallback without chapters & short-video clamping
        self.assertEqual(preview_theme_frames.pick_style_timestamps(None, total_dur=3600.0), [60.0, 900.0, 2400.0])
        self.assertEqual(preview_theme_frames.pick_style_timestamps(None, total_dur=None), [60.0, 900.0, 2400.0])
        short_ts = preview_theme_frames.pick_style_timestamps(None, total_dur=120.0)
        self.assertEqual(short_ts, [12.0, 42.0, 84.0])
        self.assertTrue(all(t <= 119.0 for t in short_ts))

        # 2) pick_verify_timestamps_from_ass covers all 8 distinct categories and respects max_panels
        ass_lines = [
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
            "Dialogue: 2,0:00:10.00,0:00:18.00,Title_Main,ch01,0,0,0,,Opening Song",
            "Dialogue: 2,0:01:00.00,0:01:06.00,Lyric_JP,ch02,0,0,0,,通常の歌詞です",
            "Dialogue: 2,0:02:00.00,0:02:06.00,Lyric_JP,ch02,0,0,0,,{\\fscx108\\1c&HFFFFFF&}サビの高潮",
            "Dialogue: 2,0:03:00.00,0:03:06.00,Whisper_JP,ch03,0,0,0,,そっと囁く声",
            "Dialogue: 2,0:04:00.00,0:04:06.00,Narr_Top_JP,ch04,0,0,0,,{\\an8}幕間朗読の詩",
            "Dialogue: 2,0:05:00.00,0:05:04.00,SFX_JP,ch05,0,0,0,,（舌打ち）",
            "Dialogue: 2,0:06:00.00,0:06:06.00,MC_JP,ch06,0,0,0,,皆さんこんばんは！",
            "Dialogue: 2,0:08:00.00,0:08:06.00,Lyric_JP,ch07,0,0,0,,後半の通常歌詞",
            "Dialogue: 2,0:10:00.00,0:10:08.00,Title_Main,curtain_call,0,0,0,,Curtain Call",
        ]
        ass_text = "\n".join(ass_lines)
        picks9 = preview_theme_frames.pick_verify_timestamps_from_ass(ass_text, max_panels=9)
        self.assertLessEqual(len(picks9), 9)
        cats = {c for c, _ in picks9}
        for expected in (
            "Title Card",
            "Regular Lyric",
            "Climax/Chorus",
            "Whisper/Spoken",
            "Top Track/Narration",
            "SFX",
            "MC",
            "Curtain Call",
        ):
            self.assertIn(expected, cats)
        # Sorted chronologically
        self.assertEqual([t for _, t in picks9], sorted(t for _, t in picks9))
        picks4 = preview_theme_frames.pick_verify_timestamps_from_ass(ass_text, max_panels=4)
        self.assertEqual(len(picks4), 4)

    def test_opt_3_run_pipeline_status_and_stage_commands(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proj = root / "mygo_live"
            mkv = root / "concert.mkv"
            mkv.write_bytes(b"FAKE_MKV")

            # Seed partial project: probe + structure + manifest (2 songs + 1 MC), 3/3 flac & 16k, 1/2 vocals & asr
            for d in (
                proj / "audio" / "chapters_flac",
                proj / "audio" / "chapters_16k",
                proj / "audio" / "vocals_16k",
                proj / "align" / "asr",
            ):
                d.mkdir(parents=True, exist_ok=True)
            lcs_common.atomic_write_json(proj / "audio" / "probe.json", {"format": {"duration": "600.0"}})
            lcs_common.atomic_write_json(proj / "audio" / "chapter_audio_structure.json", {"chapters": []})
            lcs_common.atomic_write_json(
                proj / "audio" / "manifest.json",
                {
                    "schema_version": 1,
                    "band": "mygo",
                    "source_mkv": str(mkv),
                    "master_duration_sec": 600.0,
                    "chapters": [
                        {"chapter_id": "ch01", "type": "song", "is_song": True, "start_sec": 0.0, "end_sec": 200.0, "duration_sec": 200.0},
                        {"chapter_id": "ch02", "type": "mc", "is_song": False, "start_sec": 200.0, "end_sec": 400.0, "duration_sec": 200.0},
                        {"chapter_id": "ch03", "type": "song", "is_song": True, "start_sec": 400.0, "end_sec": 600.0, "duration_sec": 200.0},
                    ],
                    "mc_segments": [{"mc_id": "ch02", "chapter_id": "ch02", "abs_start_sec": 200.0, "abs_end_sec": 400.0}],
                },
            )
            for cid in ("ch01", "ch02", "ch03"):
                (proj / "audio" / "chapters_flac" / f"{cid}.flac").write_bytes(b"F")
                (proj / "audio" / "chapters_16k" / f"{cid}.wav").write_bytes(b"W")
            (proj / "audio" / "vocals_16k" / "ch01_vocals.wav").write_bytes(b"V")
            lcs_common.atomic_write_json(proj / "align" / "asr" / "ch01_asr.json", {"segments": []})

            st_partial = run_pipeline.collect_project_status(proj)
            self.assertEqual(st_partial["counts"]["chapters_flac"], 3)
            self.assertEqual(st_partial["counts"]["vocals_16k"], 1)
            self.assertEqual(st_partial["counts"]["song_asr"], 1)
            self.assertEqual(st_partial["counts"]["mc_asr"], 0)
            by_key = {it["key"]: it["status"] for it in st_partial["items"]}
            self.assertEqual(by_key["manifest"], "PASS")
            self.assertEqual(by_key["vocals_16k"], "TODO")
            self.assertEqual(by_key["mc_asr"], "MISSING")
            self.assertIn("--stage audio --mode colab", st_partial["next_command"])

            # Complete all remaining artifacts -> status recommends --stage archive
            (proj / "audio" / "vocals_16k" / "ch03_vocals.wav").write_bytes(b"V")
            lcs_common.atomic_write_json(proj / "align" / "asr" / "ch03_asr.json", {"segments": []})
            lcs_common.atomic_write_json(proj / "translations" / "ch01_bilingual.json", {"lines": []})
            lcs_common.atomic_write_json(proj / "translations" / "ch03_bilingual.json", {"lines": []})
            lcs_common.atomic_write_json(proj / "align" / "ch01_aligned.json", {"lines": []})
            lcs_common.atomic_write_json(proj / "align" / "ch03_aligned.json", {"lines": []})
            lcs_common.atomic_write_json(proj / "mc_asr" / "ch02_whisper_mc.json", {"segments": []})
            lcs_common.atomic_write_json(proj / "preview" / "mc_contact_sheets" / "ch02_speakers.json", {"utterances": []})
            lcs_common.atomic_write_json(
                proj / "translations" / "mc_bilingual.json",
                {"segments": [{"ja": "こんにちは", "zh": "大家好", "speaker": "高松灯", "speaker_locked": True}]},
            )
            lcs_common.atomic_write_json(proj / "align" / "mc_aligned.json", {"segments": []})
            (proj / "output").mkdir(parents=True, exist_ok=True)
            (proj / "output" / "concert.ass").write_text("[Script Info]\n", encoding="utf-8")
            lcs_common.atomic_write_json(proj / "output" / "verify_report.json", {"passed": True})

            st_full = run_pipeline.collect_project_status(proj)
            self.assertTrue(all(it["status"] == "PASS" for it in st_full["items"]))
            self.assertIn("--stage archive", st_full["next_command"])

            def _ns(**overrides):
                base = dict(
                    proj_dir=proj,
                    band="mygo",
                    mkv=mkv,
                    lineup=None,
                    mode="colab",
                    gpu_chain="L4,A100",
                    session=None,
                    stage="status",
                    out_ass=None,
                    allow_skip=False,
                    dry_run=False,
                    force=False,
                )
                base.update(overrides)
                return SimpleNamespace(**base)

            # ingest (chapters & manifest exist -> only init_manifest --validate-only unless --force)
            cmds_ingest = run_pipeline.build_stage_commands("ingest", _ns(), status=st_full)
            self.assertEqual(len(cmds_ingest), 1)
            self.assertIn("init_manifest.py", cmds_ingest[0][2])
            self.assertIn("--validate-only", cmds_ingest[0])

            cmds_ingest_force = run_pipeline.build_stage_commands("ingest", _ns(force=True), status=st_full)
            self.assertEqual(len(cmds_ingest_force), 2)
            self.assertIn("extract_and_analyze_chapters.py", cmds_ingest_force[0][2])

            # audio: colab with --session -> appends --reuse-session; local -> 4-step ROCm chain
            cmds_audio_colab = run_pipeline.build_stage_commands("audio", _ns(mode="colab", session="warm-42"), status=st_full)
            self.assertEqual(len(cmds_audio_colab), 1)
            self.assertIn("colab_async_runner.py", cmds_audio_colab[0][2])
            self.assertIn("--session", cmds_audio_colab[0])
            self.assertIn("warm-42", cmds_audio_colab[0])
            self.assertIn("--reuse-session", cmds_audio_colab[0])
            self.assertIn("--auto-fallback", cmds_audio_colab[0])

            cmds_audio_local = run_pipeline.build_stage_commands("audio", _ns(mode="local"), status=st_full)
            self.assertEqual([Path(c[2]).name for c in cmds_audio_local], [
                "separate_vocals_dml.py",
                "fast_lrc_check.py",
                "run_asr_batch.py",
                "recover_asr_gaps.py",
            ])

            # mc
            cmds_mc = run_pipeline.build_stage_commands("mc", _ns(lineup="current"), status=st_full)
            self.assertEqual([Path(c[2]).name for c in cmds_mc], [
                "transcribe_mc_local.py",
                "diarize_contact_sheet.py",
                "draft_mc_bilingual.py",
            ])
            self.assertIn("--lineup", cmds_mc[1])
            self.assertIn("--band", cmds_mc[2])

            # align
            cmds_align = run_pipeline.build_stage_commands("align", _ns(), status=st_full)
            self.assertEqual([Path(c[2]).name for c in cmds_align], ["align_lyrics.py", "align_mc.py"])

            # build-verify (with and without --allow-skip)
            cmds_bv = run_pipeline.build_stage_commands("build-verify", _ns(allow_skip=False), status=st_full)
            self.assertEqual([Path(c[2]).name for c in cmds_bv], [
                "build_ass_unified.py",
                "embed_fonts_ass.py",
                "verify_ass_gates.py",
            ])
            self.assertNotIn("--allow-skip", cmds_bv[2])
            cmds_bv_skip = run_pipeline.build_stage_commands("build-verify", _ns(allow_skip=True), status=st_full)
            self.assertIn("--allow-skip", cmds_bv_skip[2])

            # archive: auto-chains voiceprint_manager.py enroll --append when align/mc_aligned.json + audio exist
            cmds_arch = run_pipeline.build_stage_commands("archive", _ns(), status=st_full)
            self.assertEqual([Path(c[2]).name for c in cmds_arch], ["library_manager.py", "voiceprint_manager.py"])
            self.assertIn("enroll", cmds_arch[1])
            self.assertIn("--append", cmds_arch[1])

            # Without align/mc_aligned.json, archive runs only library_manager.py archive
            (proj / "align" / "mc_aligned.json").unlink()
            cmds_arch_nomc = run_pipeline.build_stage_commands("archive", _ns(), status=st_full)
            self.assertEqual([Path(c[2]).name for c in cmds_arch_nomc], ["library_manager.py"])


class TestLibraryHelpersAndMcContextSuggestions(unittest.TestCase):
    def test_opt_5_lrclib_candidate_picker_and_prepare_song_cli(self) -> None:
        # 1) pick_best_lrclib_candidate
        cands = [
            {"id": 1, "duration": 210.0, "plainLyrics": "plain only", "syncedLyrics": None},
            {"id": 2, "duration": 210.0, "syncedLyrics": "no timestamps at all"},
            {"id": 3, "duration": 222.0, "syncedLyrics": "[00:10.00] Line A\n[00:15.00] Line B"},
            {"id": 4, "duration": 212.0, "syncedLyrics": "[00:10.00] Line A\n[00:15.00] Line B"},
        ]
        best = library_manager.pick_best_lrclib_candidate(cands, target_dur=210.0, duration_tol=15.0)
        self.assertIsNotNone(best)
        self.assertEqual(best["id"], 4)

        # Outside tolerance -> returns None
        self.assertIsNone(library_manager.pick_best_lrclib_candidate(cands, target_dur=300.0, duration_tol=15.0))
        # Plain-only list -> returns None
        self.assertIsNone(library_manager.pick_best_lrclib_candidate(cands[:2], target_dur=210.0, duration_tol=15.0))

        # 2) prepare-song CLI end-to-end (subprocess with -B)
        lib_script = str(SCRIPTS_DIR / "library_manager.py")
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "concert_prep"
            ja_f = Path(td) / "ja.txt"
            zh_ok_f = Path(td) / "zh_ok.txt"
            zh_short_f = Path(td) / "zh_short.txt"
            zh_trad_f = Path(td) / "zh_trad.txt"

            ja_f.write_text("夜を越えて\n[sfx] 舌打ち\n光の先へ\n", encoding="utf-8")
            zh_ok_f.write_text("白金燐子跨越夜空\n（啧）\n祐天寺若麦奔向光芒\n", encoding="utf-8")
            zh_short_f.write_text("只有两行\n第二行\n", encoding="utf-8")
            zh_trad_f.write_text("東京的夜空\n（啧）\n奔向光芒\n", encoding="utf-8")

            # 2a) Strict pass with 1:1 match, SFX line, and exempt proper nouns (白金燐子 / 祐天寺若麦)
            r_ok = subprocess.run(
                [
                    sys.executable, "-B", lib_script, "prepare-song",
                    "--proj-dir", str(proj),
                    "--chapter", "ch02",
                    "--title", "迷路日々",
                    "--slug", "meiro_hibi",
                    "--band", "mygo",
                    "--lyrics-ja", str(ja_f),
                    "--lyrics-zh", str(zh_ok_f),
                    "--strict",
                ],
                capture_output=True, text=True, encoding="utf-8",
            )
            self.assertEqual(r_ok.returncode, 0, msg=r_ok.stderr)
            bi_p = proj / "translations" / "ch02_bilingual.json"
            align_p = proj / "align_ja" / "ch02.txt"
            self.assertTrue(bi_p.is_file())
            self.assertTrue(align_p.is_file())
            bi = lcs_common.read_json(bi_p)
            self.assertEqual([ln["idx"] for ln in bi["lines"]], [0, 1, 2])
            self.assertEqual(bi["lines"][1].get("type"), "sfx")
            self.assertEqual(bi["lines"][1]["ja"], "舌打ち")
            # align_ja skips type == "sfx"
            self.assertEqual(align_p.read_text(encoding="utf-8").splitlines(), ["夜を越えて", "光の先へ"])

            # 2b) Line-count mismatch -> exit non-zero
            r_mis = subprocess.run(
                [
                    sys.executable, "-B", lib_script, "prepare-song",
                    "--proj-dir", str(proj),
                    "--chapter", "ch03",
                    "--title", "Mismatch",
                    "--lyrics-ja", str(ja_f),
                    "--lyrics-zh", str(zh_short_f),
                ],
                capture_output=True, text=True, encoding="utf-8",
            )
            self.assertNotEqual(r_mis.returncode, 0)
            self.assertFalse((proj / "translations" / "ch03_bilingual.json").exists())

            # 2c) --strict catches Traditional Chinese (東京) -> exit non-zero
            r_trad = subprocess.run(
                [
                    sys.executable, "-B", lib_script, "prepare-song",
                    "--proj-dir", str(proj),
                    "--chapter", "ch04",
                    "--title", "TradTest",
                    "--lyrics-ja", str(ja_f),
                    "--lyrics-zh", str(zh_trad_f),
                    "--strict",
                ],
                capture_output=True, text=True, encoding="utf-8",
            )
            self.assertNotEqual(r_trad.returncode, 0)
            self.assertIn("trad", r_trad.stderr)
            self.assertFalse((proj / "translations" / "ch04_bilingual.json").exists())

            # 2d) --dual-day-songs routes bilingual JSON to translations/songs/
            r_dual = subprocess.run(
                [
                    sys.executable, "-B", lib_script, "prepare-song",
                    "--proj-dir", str(proj),
                    "--chapter", "ch05",
                    "--title", "DualDaySong",
                    "--lyrics-ja", str(ja_f),
                    "--lyrics-zh", str(zh_ok_f),
                    "--dual-day-songs",
                    "--strict",
                ],
                capture_output=True, text=True, encoding="utf-8",
            )
            self.assertEqual(r_dual.returncode, 0, msg=r_dual.stderr)
            self.assertTrue((proj / "translations" / "songs" / "ch05_bilingual.json").is_file())

    def test_opt_6_contextual_speaker_soft_suggestions(self) -> None:
        glossary = {
            "members": [
                {
                    "character_full_zh": "高松灯",
                    "character_full_jp": "高松燈",
                    "aliases": ["灯"],
                    "character_nicknames": ["ともりん"],
                    "role": "Vo.",
                },
                {
                    "character_full_zh": "千早爱音",
                    "character_full_jp": "千早愛音",
                    "character_nicknames": ["あのんちゃん"],
                    "role": "Gt.",
                },
                {
                    "character_full_zh": "椎名立希",
                    "character_full_jp": "椎名立希",
                    "character_nicknames": ["りっきー"],
                    "role": "Dr.",
                },
            ]
        }

        rows = [
            # 0: Locked voiceprint cue -> MUST NEVER BE MUTATED
            {
                "idx": 0,
                "mc_id": "ch04",
                "rel_start": 10.0,
                "rel_end": 14.0,
                "speaker": "高松灯",
                "speaker_locked": True,
                "needs_speaker_review": False,
                "top1_candidate": "高松灯",
                "top1_prob": 0.94,
                "overlap": False,
                "ja": "りっきーもありがとう",
            },
            # 1: Short-gap continuity (dur=1.5s <= 2.5s, gap=0.4s <= 1.0s, no overlap, same diar speaker)
            {
                "idx": 1,
                "mc_id": "ch04",
                "rel_start": 14.4,
                "rel_end": 15.9,
                "speaker": "",
                "speaker_locked": False,
                "needs_speaker_review": True,
                "top1_candidate": "",
                "top1_prob": 0.0,
                "overlap": False,
                "ja": "本当に嬉しいです",
            },
            # 2: Self-intro -> suggested_speaker = 椎名立希, reason = self_intro
            {
                "idx": 2,
                "mc_id": "ch04",
                "rel_start": 20.0,
                "rel_end": 23.0,
                "speaker": "",
                "speaker_locked": False,
                "needs_speaker_review": True,
                "top1_candidate": "千早爱音",
                "top1_prob": 0.60,
                "overlap": False,
                "ja": "ドラム担当の立希です！",
            },
            # 3: Direct address exclusion + top1->top2 promotion
            {
                "idx": 3,
                "mc_id": "ch04",
                "rel_start": 25.0,
                "rel_end": 28.5,
                "speaker": "",
                "speaker_locked": False,
                "needs_speaker_review": True,
                "top1_candidate": "椎名立希",
                "top1_prob": 0.72,
                "top2_candidate": "千早爱音",
                "top2_prob": 0.22,
                "overlap": False,
                "ja": "りっきー、次どうする？",
            },
            # 4: 1-kanji compound guard ("点灯" / "電燈" must NOT exclude 高松灯!)
            {
                "idx": 4,
                "mc_id": "ch04",
                "rel_start": 30.0,
                "rel_end": 33.0,
                "speaker": "",
                "speaker_locked": False,
                "needs_speaker_review": True,
                "top1_candidate": "高松灯",
                "top1_prob": 0.70,
                "top2_candidate": "千早爱音",
                "top2_prob": 0.20,
                "overlap": False,
                "ja": "ステージの点灯も電燈もきれいですね",
            },
            # 5: Locked anchor before blocked short-gap tests
            {
                "idx": 5,
                "mc_id": "ch04",
                "rel_start": 40.0,
                "rel_end": 44.0,
                "speaker": "高松灯",
                "speaker_locked": True,
                "needs_speaker_review": False,
                "top1_candidate": "高松灯",
                "top1_prob": 0.92,
                "overlap": False,
                "ja": "次の曲に行きます",
            },
            # 6: Short gap BUT overlap=True -> MUST NOT trigger short_gap_continuity
            {
                "idx": 6,
                "mc_id": "ch04",
                "rel_start": 44.3,
                "rel_end": 45.8,
                "speaker": "",
                "speaker_locked": False,
                "needs_speaker_review": True,
                "top1_candidate": "",
                "top1_prob": 0.0,
                "overlap": True,
                "ja": "いぇーい！",
            },
            # 7: Locked anchor before Nemotron turn-change block test
            {
                "idx": 7,
                "mc_id": "ch04",
                "rel_start": 50.0,
                "rel_end": 54.0,
                "speaker": "高松灯",
                "speaker_locked": True,
                "needs_speaker_review": False,
                "top1_candidate": "高松灯",
                "top1_prob": 0.92,
                "overlap": False,
                "ja": "ありがとう",
            },
            # 8: Short gap BUT Nemotron diar_turns changes SPK_0 -> SPK_1 -> MUST NOT trigger short_gap_continuity
            {
                "idx": 8,
                "mc_id": "ch04",
                "rel_start": 54.4,
                "rel_end": 55.8,
                "speaker": "",
                "speaker_locked": False,
                "needs_speaker_review": True,
                "top1_candidate": "",
                "top1_prob": 0.0,
                "overlap": False,
                "ja": "じゃあ次ね",
            },
            # 9: Explicit 1-kanji vocative ("ねえ灯、...") DOES exclude 高松灯 and promotes top2
            {
                "idx": 9,
                "mc_id": "ch04",
                "rel_start": 60.0,
                "rel_end": 63.0,
                "speaker": "",
                "speaker_locked": False,
                "needs_speaker_review": True,
                "top1_candidate": "高松灯",
                "top1_prob": 0.70,
                "top2_candidate": "千早爱音",
                "top2_prob": 0.25,
                "overlap": False,
                "ja": "ねえ灯、こっち見て",
            },
        ]

        diar_turns = {
            "ch04": [
                {"start": 10.0, "end": 16.5, "speaker": "SPK_0"},
                {"start": 50.0, "end": 54.1, "speaker": "SPK_0"},
                {"start": 54.2, "end": 56.5, "speaker": "SPK_1"},
            ]
        }

        out = draft_mc_bilingual.apply_contextual_speaker_suggestions(rows, glossary=glossary, diar_turns=diar_turns)

        # Invariant 1: Locked cues untouched
        self.assertTrue(out[0]["speaker_locked"])
        self.assertEqual(out[0]["speaker"], "高松灯")
        self.assertNotIn("suggested_speaker", out[0])

        # Invariant 2: Unlocked cues NEVER mutate speaker="" or speaker_locked=False or needs_speaker_review=True
        for i in (1, 2, 3, 4, 6, 8, 9):
            self.assertEqual(out[i]["speaker"], "")
            self.assertFalse(out[i]["speaker_locked"])
            self.assertTrue(out[i]["needs_speaker_review"])

        # Short-gap continuity allowed when no overlap & no diar speaker change
        self.assertEqual(out[1]["suggested_speaker"], "高松灯")
        self.assertEqual(out[1]["suggestion_reason"], "short_gap_continuity")

        # Self-intro
        self.assertEqual(out[2]["suggested_speaker"], "椎名立希")
        self.assertEqual(out[2]["suggestion_reason"], "self_intro")

        # Direct address exclusion + top1->top2 promotion
        self.assertIn("椎名立希", out[3]["excluded_speakers"])
        self.assertEqual(out[3]["suggested_speaker"], "千早爱音")
        self.assertEqual(out[3]["suggestion_reason"], "addressed:椎名立希->top2")

        # 1-kanji compound guard prevents false exclusion of 高松灯, while real vocative excludes it
        self.assertNotIn("高松灯", out[4]["excluded_speakers"])
        self.assertEqual(out[4]["suggested_speaker"], "高松灯")
        self.assertIn("高松灯", out[9]["excluded_speakers"])
        self.assertEqual(out[9]["suggested_speaker"], "千早爱音")
        self.assertEqual(out[9]["suggestion_reason"], "addressed:高松灯->top2")

        # Short-gap continuity blocked by overlap=True
        self.assertEqual(out[6]["suggested_speaker"], "")
        self.assertNotEqual(out[6]["suggestion_reason"], "short_gap_continuity")

        # Short-gap continuity blocked by Nemotron speaker turn change
        self.assertEqual(out[8]["suggested_speaker"], "")
        self.assertNotEqual(out[8]["suggestion_reason"], "short_gap_continuity")


if __name__ == "__main__":
    unittest.main()
